//! The pseudoterminal: spawn `$SHELL` on the slave side of a PTY and talk to it
//! over the master fd. `vt.rs` reads the child's output bytes and `input.rs` writes
//! the user's key bytes; this module is the pipe between them and the child process.
//!
//! ```text
//!   Pty::spawn ─▶ posix_openpt ─▶ fork ─┬─ child: signals, setsid, TIOCSCTTY, dup2,
//!                                        │         exec $SHELL
//!                                        └─ parent: master fd (non-blocking) ── read/write
//! ```
//!
//! # The fork/exec dance
//!
//! By the time we spawn, the Vulkan driver may have started threads, so between
//! `fork` and `exec` the child may touch only async-signal-safe calls: no heap,
//! no `Result`, no panic. Every buffer the child needs (the argv and environment
//! pointers, the slave path) is therefore built in the parent *before* the fork, and
//! the child branch calls nothing but raw syscalls and `_exit`.
//!
//! # Environment
//!
//! A local shell's variables (`TERM`, the shell-integration `ZDOTDIR`) belong to the
//! shell alone. A [`Launch`] carries them as changes, and [`Pty::spawn`] builds the
//! shell's whole environment in the parent, this process's with the changes on top, and
//! hands it to `execve`. The process environment is never written, so a link's opener,
//! which inherits it, starts with the user's own variables. A shell on the Flatpak host
//! inherits nothing from this process, so it gets them as `flatpak-spawn` arguments
//! instead (see [`crate::flatpak`]).

use std::ffi::{CStr, CString};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use core::ffi::{c_char, c_int, c_short, c_ulong};

use crate::error::{Error, Result};
use crate::platform::ffi;

/// The most bytes of a program's name the kernel keeps in `comm` (`TASK_COMM_LEN` less
/// its NUL), so the longest name [`Pty::foreground_program`] can return.
pub const PROGRAM_NAME_MAX: usize = 15;

/// One variable of the environment a shell starts with: set to `value`, or removed when
/// `value` is `None`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EnvVar {
    pub name: &'static str,
    pub value: Option<String>,
}

/// Where the shell a [`Launch`] starts ends up running.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// A child of this process, which claims the PTY as its controlling terminal.
    Local,
    /// On the host, started through `flatpak-spawn --host` from inside a Flatpak sandbox.
    /// The host side claims the PTY, so the child here leaves it unclaimed.
    FlatpakHost,
}

/// How every tab's shell is started: the whole argv, program first, where it runs, and
/// the changes its environment gets over this process's.
#[derive(Clone, Debug)]
pub struct Launch {
    argv: Vec<String>,
    target: Target,
    env: Vec<EnvVar>,
}

/// The terminal's side of every shell's environment: what it can do and what it is.
pub fn terminal_env() -> Vec<EnvVar> {
    let set = |name: &'static str, value: &str| EnvVar {
        name,
        value: Some(value.to_string()),
    };
    vec![
        set("TERM", "xterm-256color"),
        set("COLORTERM", "truecolor"),
        // Programs that read TERM_PROGRAM match it against a fixed list that does not
        // include bnkterm. It is still what a terminal is expected to set.
        set("TERM_PROGRAM", "bnkterm"),
        set("TERM_PROGRAM_VERSION", env!("CARGO_PKG_VERSION")),
        // Most JavaScript CLIs decide hyperlink support by terminal name, from a fixed
        // list, and OSC 8 has no capability query. FORCE_HYPERLINK overrides the list,
        // and bnkterm renders OSC 8.
        set("FORCE_HYPERLINK", "1"),
        // A token from the terminal this one runs in would sign reports to that one. A
        // shell whose tab keeps commands is given a token of its own.
        EnvVar {
            name: crate::program_resume::TOKEN_VAR,
            value: None,
        },
        // Likewise the id of the tab this one was started from.
        EnvVar {
            name: crate::saved_windows::TAB_ID_VAR,
            value: None,
        },
    ]
}

impl Launch {
    pub fn new(argv: Vec<String>, target: Target) -> Self {
        Self {
            argv,
            target,
            env: Vec::new(),
        }
    }

    /// The same launch with `env` set and removed in the shell's environment, and nowhere
    /// else. A later change to a name wins over an earlier one. For a local shell: one on
    /// the Flatpak host takes its variables as `flatpak-spawn` arguments in its argv.
    pub fn with_env(mut self, env: Vec<EnvVar>) -> Self {
        self.env = env;
        self
    }

    /// This launch with name set to value as well. For a local shell: on the Flatpak host
    /// the variables are already in the argv.
    pub fn with_var(&self, name: &'static str, value: &str) -> Self {
        let mut launch = self.clone();
        launch.env.push(EnvVar {
            name,
            value: Some(value.to_string()),
        });
        launch
    }

    pub fn target(&self) -> Target {
        self.target
    }
}

/// The outcome of a non-blocking read from the master fd.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadOutcome {
    /// `n` bytes were read into the caller's buffer.
    Data(usize),
    /// No data was ready (the child has produced nothing since the last read).
    WouldBlock,
    /// The child closed the slave (it exited); the terminal should shut down.
    Eof,
}

/// What the tty's line discipline is currently doing, decoded from the two
/// `c_lflag` bits that decide it. The child owns this state (it is the child that
/// calls `tcsetattr`); we only ever read it.
///
/// ```text
///   ICANON  ECHO   mode             who does this
///   ------  ----   --------------   ----------------------------------
///     1      1     Cooked           an ordinary shell prompt
///     1      0     PasswordPrompt   sudo / ssh / passwd reading a secret
///     0      *     Raw              vim / htop driving the screen itself
/// ```
///
/// `PasswordPrompt` is the interesting one, and it is why the pair is needed rather
/// than `ECHO` alone: a full-screen program *also* turns echo off, so echo-off on its
/// own cannot tell "hide what I type" from "I am painting the screen myself". Keeping
/// the line editor on (`ICANON`) while blinding it is the distinctive thing a password
/// prompt does, and it is the same test wezterm and ghostty make.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TtyMode {
    /// Canonical with echo: the kernel line-edits and prints what is typed.
    Cooked,
    /// Canonical without echo: the kernel line-edits but prints nothing, so the
    /// user is typing something they do not want on the screen.
    PasswordPrompt,
    /// Non-canonical: the program reads keys itself and owns the display.
    Raw,
}

/// A spawned child on the far side of a pseudoterminal, owning the master fd and
/// the child's pid. Dropping it closes the master, which sends the child SIGHUP;
/// reaping it is the owner's job, through [`Pty::into_zombie`].
pub struct Pty {
    master: OwnedFd,
    pid: i32,
    /// A pidfd for the child, readable once it exits; `None` on a kernel without
    /// `pidfd_open`, where the end of the PTY stream is the only exit signal.
    exited: Option<OwnedFd>,
    target: Target,
}

/// A child whose PTY master has been closed but whose process may not have exited
/// yet. The app keeps these lightweight pid handles and retries nonblocking reaps
/// between event-loop turns so a tab closed mid-session cannot remain a zombie.
pub struct ZombieChild {
    pid: i32,
}

impl Pty {
    /// Open a PTY, size it to `cols` x `rows`, and start `launch` on the slave. The master
    /// is non-blocking (so the event loop can drain it without stalling) and close-on-exec
    /// (so it is never inherited by another tab's shell). The shell starts with this
    /// process's environment and the launch's changes on top, built here rather than
    /// written into the process, which is multi-threaded by now.
    pub fn spawn(cols: usize, rows: usize, launch: &Launch) -> Result<Pty> {
        let argv: Vec<&str> = launch.argv.iter().map(String::as_str).collect();
        Self::spawn_on(cols, rows, &argv, launch.target, &launch.env, None)
    }

    /// Spawn as spawn does, with a local shell started in dir and PWD naming it.
    /// When dir cannot be entered (it went away since the caller looked), the shell starts
    /// in this process's directory. A shell on the Flatpak host starts where flatpak-spawn
    /// puts it: Pty::cwd never knows its directory, so there is none to give.
    pub fn spawn_in(cols: usize, rows: usize, launch: &Launch, dir: &Path) -> Result<Pty> {
        let argv: Vec<&str> = launch.argv.iter().map(String::as_str).collect();
        let dir = (launch.target == Target::Local).then_some(dir);
        Self::spawn_on(cols, rows, &argv, launch.target, &launch.env, dir)
    }

    /// The general form of [`spawn`](Self::spawn): fork `argv` (with `argv[0]` the
    /// program) on a fresh PTY slave instead of the shell. The live terminal wants
    /// the shell; the golden-fixture capture tool wants an arbitrary command, and
    /// both share this one fork/exec dance so the `unsafe` never leaves this module.
    /// Errors on an empty `argv` or an argument carrying an interior NUL.
    pub fn spawn_command(cols: usize, rows: usize, argv: &[&str]) -> Result<Pty> {
        Self::spawn_on(cols, rows, argv, Target::Local, &[], None)
    }

    /// Open the PTY and start argv on it with env over this process's environment, in
    /// dir when one is given, claiming the slave as the child's controlling terminal
    /// unless target leaves that to the host side of flatpak-spawn.
    fn spawn_on(
        cols: usize,
        rows: usize,
        argv: &[&str],
        target: Target,
        env: &[EnvVar],
        dir: Option<&Path>,
    ) -> Result<Pty> {
        if argv.is_empty() {
            return Err(Error::msg("spawn_command needs a program to run"));
        }
        // O_CLOEXEC is set atomically at open so a *later* tab's fork/exec cannot
        // leak this master into its shell. A leaked master keeps its slave's
        // hangup from firing, so closing this tab would never reap its child (see
        // the multi-tab teardown in `crate::app::tabs`). Doing it here, not with a
        // follow-up fcntl, closes the window where a concurrent fork could inherit
        // the fd before the flag is set.
        // SAFETY: posix_openpt with O_RDWR|O_NOCTTY|O_CLOEXEC returns a fresh master
        // fd or -1; we take ownership of a valid fd or map the error.
        let master_raw = unsafe { posix_openpt(O_RDWR | O_NOCTTY | ffi::O_CLOEXEC) };
        if master_raw < 0 {
            return Err(errno_error("posix_openpt"));
        }
        // SAFETY: master_raw is a fresh, owned fd from posix_openpt.
        let master = unsafe { OwnedFd::from_raw_fd(master_raw) };

        // SAFETY: master is a valid PTY master; grantpt/unlockpt only read it.
        if unsafe { grantpt(master.as_raw_fd()) } != 0 {
            return Err(errno_error("grantpt"));
        }
        if unsafe { unlockpt(master.as_raw_fd()) } != 0 {
            return Err(errno_error("unlockpt"));
        }

        let slave_path = ptsname(master.as_raw_fd())?;
        set_winsize(master.as_raw_fd(), cols, rows)?;
        ffi::set_nonblocking(master.as_raw_fd())?;
        // Mark tty input as UTF-8 (the child inherits it before the fork). The
        // output flags are left at the cooked default, so the pty still works if
        // this fails; it is not fatal.
        let _ = enable_iutf8(master.as_raw_fd());

        // Everything the child touches is built here, in the parent, where the
        // allocator is safe to use. The `CString`s own the bytes; `ptrs` is the
        // NUL-terminated argv (a trailing null past the arguments) the child execs.
        //
        // The `$PATH` search is part of "everything": the child runs `execve`, not
        // `execvp`, so a bare program name has to become a path *before* the fork. See
        // [`resolve_program`] and the note in [`fork_child_in_pty`].
        let program = resolve_program(argv.first().copied().unwrap_or_default());
        let cstrings: Vec<CString> = std::iter::once(program.as_str())
            .chain(argv.iter().skip(1).copied())
            .map(|arg| {
                CString::new(arg)
                    .map_err(|_| Error::msg("a command argument contains an interior NUL"))
            })
            .collect::<Result<_>>()?;
        let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();
        ptrs.push(core::ptr::null());
        // PWD is what a shell shows for its directory when it agrees with the real one, so
        // one inherited from this process must not name a directory the shell is not in. A
        // path that is not UTF-8 cannot be put in it, and the shell works its PWD out.
        let mut env = env.to_vec();
        if let Some(dir) = dir {
            env.push(EnvVar {
                name: "PWD",
                value: dir.to_str().map(str::to_string),
            });
        }
        // Pushed last, so a PWD naming dir is the environment's last entry.
        let pwd_last = dir.is_some_and(|dir| dir.to_str().is_some());
        let environment = child_environment(&env)?;
        let mut env_ptrs: Vec<*const c_char> = environment.iter().map(|c| c.as_ptr()).collect();
        env_ptrs.push(core::ptr::null());
        let dir = dir
            .map(|dir| {
                CString::new(dir.as_os_str().as_bytes())
                    .map_err(|_| Error::msg("a directory contains an interior NUL"))
            })
            .transpose()?;
        let start_in = dir.as_deref().map(|path| StartIn { path, pwd_last });

        // SAFETY: all pointers outlive the call; slave_path, the directory, the argv strings
        // and the environment entries are NUL-terminated and stay alive through the fork.
        // The child branch runs only async-signal-safe syscalls before exec (see the module
        // header).
        let pid = unsafe {
            fork_child_in_pty(
                slave_path.as_ptr(),
                start_in,
                &ptrs,
                &mut env_ptrs,
                target == Target::Local,
            )
        };
        if pid < 0 {
            return Err(errno_error("fork"));
        }
        Ok(Pty {
            master,
            pid,
            exited: ffi::pidfd_open(pid).ok(),
            target,
        })
    }

    /// Where the shell on this PTY runs.
    pub fn target(&self) -> Target {
        self.target
    }

    /// The child's pid.
    pub fn pid(&self) -> i32 {
        self.pid
    }

    /// The master fd, for the event loop to `poll` alongside the Wayland socket.
    pub fn fd(&self) -> RawFd {
        self.master.as_raw_fd()
    }

    /// A pidfd that becomes readable when the child exits, for the gather thread to
    /// end the stream on (see [`crate::gather`]); `None` without `pidfd_open`.
    pub fn exit_fd(&self) -> Option<RawFd> {
        self.exited.as_ref().map(AsRawFd::as_raw_fd)
    }

    /// Read whatever the child has produced into `buf`, non-blocking. `Eof` means
    /// the child exited; `WouldBlock` means nothing is ready yet.
    pub fn read(&self, buf: &mut [u8]) -> Result<ReadOutcome> {
        match ffi::read_some(self.master.as_raw_fd(), buf) {
            ffi::Read::Bytes(n) => Ok(ReadOutcome::Data(n)),
            ffi::Read::Eof => Ok(ReadOutcome::Eof),
            ffi::Read::WouldBlock => Ok(ReadOutcome::WouldBlock),
            ffi::Read::Err(e) => Err(Error::msg(format!("pty read failed: errno {e}"))),
        }
    }

    /// Write as much of `bytes` as the kernel will take right now, returning how many
    /// it took. `Ok(0)` means the child's input buffer is full and the caller must come
    /// back when the master reports `ffi::POLLOUT`; `EINTR` is retried in place.
    ///
    /// Deliberately partial. Looping here until everything is written means blocking the
    /// only thread there is, and the wait has no bound: the child decides when to read,
    /// and a child that is not reading (`sleep 60`, anything compute-bound, or `cat`
    /// pouring out a file) never will. The caller owns a queue and drains it from the
    /// event loop instead, so a full input buffer costs latency rather than the window.
    pub fn write_some(&self, bytes: &[u8]) -> Result<usize> {
        Ok(ffi::write_some(self.master.as_raw_fd(), bytes)?)
    }

    /// Tell the child the window is now `cols` x `rows` cells; the kernel raises
    /// SIGWINCH on the child so full-screen programs repaint at the new size.
    pub fn resize(&self, cols: usize, rows: usize) -> Result<()> {
        set_winsize(self.master.as_raw_fd(), cols, rows)
    }

    /// The child's working directory, resolved from its `/proc/<pid>/cwd` symlink.
    /// `None` if the child has exited or the link cannot be read (no `/proc`, a
    /// permission edge). This is how a tab labels itself with its shell's directory
    /// without depending on the shell emitting OSC 7; it is read only when a tab's
    /// output settles, never on the byte path, so a plain `read_link` is fine.
    ///
    /// `None` for a shell on the Flatpak host: this process's `/proc` sees `flatpak-spawn`
    /// there, not the shell.
    pub fn cwd(&self) -> Option<std::path::PathBuf> {
        if self.target != Target::Local {
            return None;
        }
        std::fs::read_link(format!("/proc/{}/cwd", self.pid)).ok()
    }

    /// The name (`comm`) of a foreground job. When the original shell owns the
    /// foreground, returns `None` so the tab shows its directory.
    /// Resolved from `/proc/<pid>/stat`'s `tpgid` field (the tty's foreground
    /// process group), then that leader's
    /// `/proc/<tpgid>/comm`. `None` if `/proc` is unavailable or the fields cannot be
    /// read. Like [`cwd`](Self::cwd) it is read only when a tab settles, never on the
    /// byte path, so plain file reads are fine. The tab uses this as a label fallback
    /// and to select configured directory prefixes without shell integration.
    ///
    /// `/proc/<pid>/stat` layout: field 2 (`comm`) is parenthesized and may itself
    /// contain spaces or `)`, so the fixed fields are parsed from *after the last*
    /// `)`. Counting from there: state, ppid, pgrp, session, tty_nr, tpgid — so
    /// `tpgid` is the sixth whitespace token.
    ///
    /// `None` for a shell on the Flatpak host, for the same reason as [`cwd`](Self::cwd).
    pub fn foreground_program(&self) -> Option<String> {
        if self.target != Target::Local {
            return None;
        }
        let stat = std::fs::read_to_string(format!("/proc/{}/stat", self.pid)).ok()?;
        let tpgid = parse_tpgid(&stat)?;
        if tpgid <= 0 || tpgid == self.pid {
            return None;
        }
        let comm = std::fs::read_to_string(format!("/proc/{tpgid}/comm")).ok()?;
        let name = comm.trim_end_matches('\n');
        (!name.is_empty()).then(|| name.to_string())
    }

    /// Whether the child itself holds the terminal, as a shell at its prompt does: its
    /// tty's foreground process group is its own, and no child of it is in that group. A
    /// job started with job control has a group of its own, and a program a startup file
    /// starts without it shares the shell's, so both checks are needed. False when /proc
    /// cannot tell. Read while a tab waits to offer a command, never on the byte path.
    pub fn holds_terminal(&self) -> bool {
        let stat = |pid: i32| std::fs::read_to_string(format!("/proc/{pid}/stat")).ok();
        if self.target != Target::Local
            || stat(self.pid).and_then(|stat| parse_tpgid(&stat)) != Some(self.pid)
        {
            return false;
        }
        let children = format!("/proc/{0}/task/{0}/children", self.pid);
        let Ok(children) = std::fs::read_to_string(children) else {
            return false;
        };
        children
            .split_ascii_whitespace()
            .filter_map(|pid| pid.parse().ok())
            .filter_map(|child: i32| parse_state_and_pgrp(&stat(child)?))
            .all(|(state, pgrp)| state == 'Z' || pgrp != self.pid)
    }

    /// What the line discipline is doing right now (see [`TtyMode`]), read straight
    /// from the kernel. `None` if the tty is gone, in which case the caller keeps
    /// whatever it last saw rather than inventing a mode.
    ///
    /// The master and the slave name the same line discipline, so a `tcsetattr` the
    /// *child* makes on its own tty is visible here without the child telling us
    /// anything: this is how a password prompt is noticed at all, since `sudo` prints
    /// no escape sequence to announce itself. It is one `TCGETS`, made once per batch of
    /// output rather than per read: the drain does ~950k reads over a 150 MB cat, and a
    /// syscall on each would be a tax on every byte.
    pub fn tty_mode(&self) -> Option<TtyMode> {
        // SAFETY: `t` is a live, correctly-typed local; tcgetattr either fills it for
        // a valid fd or returns nonzero, and we read it only on success.
        let mut t: Termios = unsafe { core::mem::zeroed() };
        if unsafe { tcgetattr(self.master.as_raw_fd(), &mut t) } != 0 {
            return None;
        }
        Some(match (t.c_lflag & ICANON != 0, t.c_lflag & ECHO != 0) {
            (true, true) => TtyMode::Cooked,
            (true, false) => TtyMode::PasswordPrompt,
            (false, _) => TtyMode::Raw,
        })
    }

    /// Do to this tty exactly what a password prompt does to its own: clear (or set)
    /// `ECHO` on the live line discipline. Test-only, and not a mock: it drives the
    /// same kernel object `sudo` drives, from the other end of the same pty (proved
    /// equivalent by `a_password_prompt_on_the_slave_side_is_visible_on_the_master`).
    /// It exists so the terminal's own tests can raise a real password prompt without
    /// an interactive shell, whose line editor moves the termios out from under them.
    #[cfg(test)]
    pub(crate) fn set_echo(&self, on: bool) {
        // SAFETY: `t` is a live, correctly-typed local, and the fd is this pty's own
        // master; tcgetattr fills `t` and tcsetattr applies it unchanged but for ECHO.
        let mut t: Termios = unsafe { core::mem::zeroed() };
        assert_eq!(unsafe { tcgetattr(self.master.as_raw_fd(), &mut t) }, 0);
        if on {
            t.c_lflag |= ECHO;
        } else {
            t.c_lflag &= !ECHO;
        }
        assert_eq!(
            unsafe { tcsetattr(self.master.as_raw_fd(), TCSANOW, &t) },
            0
        );
    }

    /// Close the master (hanging up the child's terminal session) and retain only
    /// the pid for later nonblocking reaping.
    pub fn into_zombie(self) -> ZombieChild {
        ZombieChild { pid: self.pid }
    }
}

impl ZombieChild {
    /// Try `waitpid(WNOHANG)`. Returns true once the child has been claimed (or is
    /// no longer waitable), at which point the caller should discard this handle.
    pub fn try_reap(&self) -> bool {
        let mut status: c_int = 0;
        // SAFETY: status is a live local and WNOHANG makes the wait nonblocking.
        let r = unsafe { waitpid(self.pid, &mut status, WNOHANG) };
        r == self.pid || (r < 0 && ffi::errno() == ECHILD)
    }
}

/// Extract the `tpgid` (the tty's foreground process group) from a `/proc/<pid>/stat`
/// line. Field 2, `comm`, is wrapped in parentheses and may itself contain spaces or
/// `)`, so the fixed numeric fields are read from *after the last* `)`. Counting from
/// there: state, ppid, pgrp, session, tty_nr, tpgid, so `tpgid` is the sixth token.
/// Returns `None` if the line is malformed.
fn parse_tpgid(stat: &str) -> Option<i32> {
    let after_comm = stat.rsplit_once(')')?.1;
    after_comm.split_whitespace().nth(5)?.parse().ok()
}

/// The state and the process group from a process's stat line in /proc, read from after the last
/// ")" as parse_tpgid reads: state, ppid, pgrp.
fn parse_state_and_pgrp(stat: &str) -> Option<(char, i32)> {
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    let state = fields.next()?.chars().next()?;
    let pgrp = fields.nth(1)?.parse().ok()?;
    Some((state, pgrp))
}

/// Resolve `program` to a path the child can `execve`, searching `$PATH` when it has no
/// `/` in it. Returns `program` unchanged when nothing matches, so the failure is the
/// child's `_exit(127)` rather than a different error here.
///
/// This is the `p` of `execvp`, done in the parent. The child cannot do it: `execvp` is
/// not on POSIX's async-signal-safe list precisely *because* it reads `$PATH` and may
/// allocate, and the child is a fork of a threaded process. Here there are no
/// restrictions at all.
///
/// A bare name is possible; the live terminal passes `$SHELL`, an absolute
/// path. The search is a plain first-match: no executability probe, because that would be
/// a TOCTOU check whose answer the exec re-derives anyway.
fn resolve_program(program: &str) -> String {
    if program.contains('/') {
        return program.to_string();
    }
    let Some(path) = std::env::var_os("PATH") else {
        return program.to_string();
    };
    std::env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
        .map_or_else(|| program.to_string(), |p| p.to_string_lossy().into_owned())
}

/// A reusable set of file descriptors waited on with `poll(2)`.
///
/// Callers clear and refill the set each loop turn. The backing vector keeps the
/// capacity grown so far, so the steady-state idle wait does not allocate even as
/// the registered descriptors change.
pub struct PollSet {
    fds: Vec<ffi::PollFd>,
}

impl PollSet {
    /// Make an empty poll set. Capacity grows only when [`Self::add`] takes the
    /// set above its previous high-water mark.
    pub fn new() -> Self {
        Self { fds: Vec::new() }
    }

    /// Remove every registered descriptor while retaining the backing capacity.
    pub fn clear(&mut self) {
        self.fds.clear();
    }

    /// Register `fd` for readable, hangup, and error notification, returning the
    /// stable slot used to inspect this wait's result with [`Self::readable`].
    pub fn add(&mut self, fd: RawFd) -> usize {
        self.push(fd, ffi::POLLIN)
    }

    /// Register `fd` for writability, so a wait ends when a child that was not reading
    /// makes room in its input buffer. Hangup and error arrive regardless of `events`,
    /// so a dead child wakes the loop here too.
    pub fn add_writable(&mut self, fd: RawFd) -> usize {
        self.push(fd, ffi::POLLOUT)
    }

    /// Register fd for hangup and error notification alone, which arrive whatever is
    /// asked for. For a descriptor whose pending data is being left unread: the slot
    /// reads as ready only once the other end is gone.
    pub fn add_hangup(&mut self, fd: RawFd) -> usize {
        self.push(fd, 0)
    }

    fn push(&mut self, fd: RawFd, events: c_short) -> usize {
        let slot = self.fds.len();
        self.fds.push(ffi::PollFd {
            fd,
            events,
            revents: 0,
        });
        slot
    }

    /// Block until a registered descriptor is ready or `timeout` elapses.
    /// `None` waits indefinitely, and so does a timeout too long to have a deadline.
    pub fn wait(&mut self, timeout: Option<Duration>) -> Result<()> {
        let deadline = timeout.and_then(|t| Instant::now().checked_add(t));
        ffi::poll_until(&mut self.fds, deadline)
            .map(drop)
            .map_err(|e| Error::msg(format!("poll failed: errno {e}")))
    }

    /// Whether `idx` was reported readable, hung up, or errored by the last wait.
    /// An out-of-range slot is never ready.
    pub fn readable(&self, idx: usize) -> bool {
        self.fds.get(idx).is_some_and(ffi::PollFd::readable)
    }
}

impl Default for PollSet {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// FFI. The generic fd calls (read, write, poll, ioctl, errno) and their shared
// constants are `platform::ffi`'s.
// ---------------------------------------------------------------------------

// open(2) / posix_openpt(3) flags (Linux generic ABI).
const O_RDWR: c_int = 0o2;
const O_NOCTTY: c_int = 0o400;
// tty ioctls (Linux).
const TIOCSCTTY: c_ulong = 0x540E;
const TIOCSWINSZ: c_ulong = 0x5414;
/// The highest signal number (`SIGRTMAX`), the `SIG_DFL` disposition, and the
/// `sigprocmask` "replace the whole mask" op. The child restores every disposition and the
/// mask before exec (see [`fork_child_in_pty`]); the numbers are the Linux generic ABI
/// and are pinned in the tests.
const SIGRTMAX: c_int = 64;
const SIG_DFL: usize = 0;
pub(crate) const SIG_SETMASK: c_int = 2;

/// `IUTF8` (`termios.h` `c_iflag`): marks tty input as UTF-8 so a cooked-mode ERASE
/// deletes a whole multibyte character rather than one byte (see [`enable_iutf8`]).
/// `TCSANOW` applies a `tcsetattr` immediately. `NCCS` is the control-char array
/// length in `struct termios`.
const IUTF8: u32 = 0o40000;
pub(crate) const TCSANOW: c_int = 0;
const NCCS: usize = 32;
/// `ICANON` and `ECHO` (`termios.h` `c_lflag`): the line editor and the echo of what
/// is typed. Read together they classify the tty (see [`TtyMode`]); their values are
/// pinned in the tests, since decoding a password prompt from the wrong bits would
/// silently show a lock at the wrong times.
const ICANON: u32 = 0o2;
const ECHO: u32 = 0o10;
// waitpid options.
const WNOHANG: c_int = 1;
// The errno the PTY branches on itself; the fd layer owns EINTR, poll's events and
// the read/write errnos.
const ECHILD: c_int = 10;

/// `struct winsize` (`sys/ioctl.h`): the cell dimensions a `TIOCSWINSZ` carries.
/// The pixel fields are left zero; programs that care read the cell counts.
#[repr(C)]
pub(crate) struct Winsize {
    pub(crate) ws_row: u16,
    pub(crate) ws_col: u16,
    pub(crate) ws_xpixel: u16,
    pub(crate) ws_ypixel: u16,
}

/// `sigset_t` (`signal.h`), Linux generic ABI: a flat 1024-bit mask, declared by the C
/// header as an array of `unsigned long`. Only the all-zero value is ever built here,
/// so no `sigemptyset` call is needed and the child stays free of anything that could
/// allocate. The size is pinned in the tests, because handing `sigprocmask` a mask
/// smaller than it expects would let it read past the end of ours.
#[repr(C)]
pub(crate) struct SigSet {
    pub(crate) words: [c_ulong; 16],
}

/// `struct termios` (`termios.h`), Linux generic ABI: four flag words, the line
/// discipline byte, the control-char array, and the two speeds. Mirrored field for
/// field only to read the current settings, set `IUTF8` in `c_iflag`, and write
/// them back; the size is pinned in the tests against the C ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; NCCS],
    c_ispeed: u32,
    c_ospeed: u32,
}

unsafe extern "C" {
    fn posix_openpt(flags: c_int) -> c_int;
    fn grantpt(fd: c_int) -> c_int;
    fn unlockpt(fd: c_int) -> c_int;
    fn ptsname_r(fd: c_int, buf: *mut c_char, buflen: usize) -> c_int;
    fn fork() -> c_int;
    pub(crate) fn setsid() -> c_int;
    fn signal(signum: c_int, handler: usize) -> usize;
    pub(crate) fn sigprocmask(how: c_int, set: *const SigSet, oldset: *mut SigSet) -> c_int;
    /// `execve`, not `execvp`: the `p` variant searches `$PATH` and may allocate, so it
    /// is not async-signal-safe and has no business in a post-fork child.
    /// [`resolve_program`] does the search in the parent instead.
    fn execve(path: *const c_char, argv: *const *const c_char, envp: *const *const c_char)
    -> c_int;
    fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn chdir(path: *const c_char) -> c_int;
    /// Variadic because POSIX says so: a third `mode_t` argument is read only when
    /// `flags` carries `O_CREAT` or `O_TMPFILE`. Declaring the two-argument form
    /// would be a different ABI than the `open` the C library exports.
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    #[cfg(test)]
    fn pipe(pipefd: *mut c_int) -> c_int;
    pub(crate) fn tcgetattr(fd: c_int, termios: *mut Termios) -> c_int;
    pub(crate) fn tcsetattr(fd: c_int, actions: c_int, termios: *const Termios) -> c_int;
    fn _exit(code: c_int) -> !;
}

/// The environment a child starts with: this process's, with `changes` set and removed
/// on top, as `NAME=VALUE` entries for `execve`. Built in the parent, before the fork,
/// because the child may not allocate. When a name is changed twice the later change
/// wins.
fn child_environment(changes: &[EnvVar]) -> Result<Vec<CString>> {
    use std::os::unix::ffi::OsStringExt;

    let entry = |name: Vec<u8>, value: Vec<u8>| {
        let mut entry = name;
        entry.push(b'=');
        entry.extend(value);
        CString::new(entry).map_err(|_| Error::msg("an environment variable contains a NUL"))
    };
    let mut out = std::env::vars_os()
        .filter(|(name, _)| !changes.iter().any(|change| name == change.name))
        .map(|(name, value)| entry(name.into_vec(), value.into_vec()))
        .collect::<Result<Vec<_>>>()?;
    for (at, change) in changes.iter().enumerate() {
        let overridden = changes
            .get(at + 1..)
            .is_some_and(|later| later.iter().any(|later| later.name == change.name));
        if let (Some(value), false) = (&change.value, overridden) {
            out.push(entry(change.name.into(), value.clone().into_bytes())?);
        }
    }
    Ok(out)
}

/// [`ffi::errno_error`] in this module's error type: the fd layer carries the
/// platform's, and the terminal core sees the crate's.
pub(crate) fn errno_error(what: &str) -> Error {
    ffi::errno_error(what).into()
}

/// The slave device path for `master`, resolved with the reentrant `ptsname_r`.
fn ptsname(master: RawFd) -> Result<CString> {
    let mut buf = [0u8; 128];
    // SAFETY: buf is a valid writable buffer of the given length.
    let rc = unsafe { ptsname_r(master, buf.as_mut_ptr() as *mut c_char, buf.len()) };
    if rc != 0 {
        return Err(Error::msg(format!("ptsname_r failed: errno {rc}")));
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    CString::new(&buf[..end]).map_err(|_| Error::msg("ptsname returned an embedded NUL"))
}

/// Set `IUTF8` on the tty so cooked-mode line editing treats input as UTF-8: an
/// ERASE (backspace) deletes a whole multibyte character rather than a single byte.
/// This is the one termios tweak mainstream terminals make;
/// the output flags (`OPOST`/`ONLCR`) are left at the kernel default, so programs
/// that rely on the tty mapping `\n` to `\r\n` still render correctly. Setting it on
/// the master before the fork means the child inherits it. Best-effort: on failure
/// the pty just runs without it.
fn enable_iutf8(master: RawFd) -> Result<()> {
    // SAFETY: `t` is a live, correctly-typed local; tcgetattr fills it for `master`.
    let mut t: Termios = unsafe { core::mem::zeroed() };
    if unsafe { tcgetattr(master, &mut t) } != 0 {
        return Err(errno_error("tcgetattr"));
    }
    t.c_iflag |= IUTF8;
    // SAFETY: tcsetattr reads the live `t` and applies it to `master`.
    if unsafe { tcsetattr(master, TCSANOW, &t) } != 0 {
        return Err(errno_error("tcsetattr"));
    }
    Ok(())
}

/// Push the current cell dimensions to the tty via `TIOCSWINSZ`.
fn set_winsize(master: RawFd, cols: usize, rows: usize) -> Result<()> {
    let ws = Winsize {
        ws_row: rows.min(u16::MAX as usize) as u16,
        ws_col: cols.min(u16::MAX as usize) as u16,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: TIOCSWINSZ reads a `struct winsize` through the pointer; ws is a
    // live, correctly-typed local for the duration of the call.
    if unsafe { ffi::ioctl(master, TIOCSWINSZ, &ws as *const Winsize) } < 0 {
        return Err(errno_error("ioctl(TIOCSWINSZ)"));
    }
    Ok(())
}

/// The directory a child starts in, and whether the PWD naming it is the last entry of
/// its environment.
#[derive(Clone, Copy)]
struct StartIn<'a> {
    path: &'a CStr,
    pwd_last: bool,
}

/// Fork, and in the child put the slave on stdio, claim it as the controlling terminal
/// when claim_tty, move into dir when one is given, and exec argv with the
/// environment envp. Returns the child pid to the parent, or -1 on a fork failure.
///
/// # Safety
///
/// The child branch runs between `fork` and `exec` in a possibly-threaded
/// process, so it calls only async-signal-safe syscalls and never allocates,
/// returns a `Result`, or panics; `slave_path`, `argv` and `envp` must be valid,
/// NUL-terminated (each array ending in a null pointer), and outlive the call (the
/// caller builds them before forking). `argv` must be non-empty (`argv[0]` is the
/// program), which the callers ensure.
unsafe fn fork_child_in_pty(
    slave_path: *const c_char,
    start_in: Option<StartIn<'_>>,
    argv: &[*const c_char],
    envp: &mut [*const c_char],
    claim_tty: bool,
) -> c_int {
    // SAFETY: the caller upholds the contract above, and every call below is an
    // async-signal-safe syscall on the arguments that contract covers.
    unsafe {
        let pid = fork();
        if pid != 0 {
            return pid; // parent (or -1); nothing else to do here
        }
        // --- child: async-signal-safe only, _exit on any failure ---
        //
        // Signals first, because `exec` will not undo either of these for us. It resets
        // *caught* dispositions to the default but deliberately preserves *ignored* ones,
        // and it does not touch the signal mask at all, so whatever we leave here is what
        // the shell and everything the shell ever runs inherits.
        //
        // So every disposition goes back to the default, not only the ones we set. The Rust
        // runtime ignores `SIGPIPE`, which the parent needs (serving a clipboard selection
        // wants `EPIPE` when the paster goes away, not death) and the child must not have:
        // `yes | head -1` would never get the signal that is supposed to stop it. And the
        // parent can inherit ignores of its own: `nohup` ignores `SIGHUP`, and a shell
        // starting us with `&` ignores `SIGINT` and `SIGQUIT`, after which `Ctrl+C` stops
        // nothing in any tab. `SIGKILL`, `SIGSTOP` and glibc's internal signals refuse the
        // change, which is harmless.
        for sig in 1..=SIGRTMAX {
            signal(sig, SIG_DFL);
        }
        let empty = SigSet { words: [0; 16] };
        sigprocmask(SIG_SETMASK, &empty as *const SigSet, core::ptr::null_mut());
        setsid();
        // Without O_NOCTTY a session leader opening a tty takes it as its controlling terminal,
        // which has to be left to the host side when that side is to claim it.
        let flags = if claim_tty { O_RDWR } else { O_RDWR | O_NOCTTY };
        let slave = open(slave_path, flags);
        if slave < 0 {
            _exit(127);
        }
        // Every one of these is checked, and the point is what an *unchecked* failure would
        // look like: a `TIOCSCTTY` that quietly fails hands the shell a session with no
        // controlling terminal, so job control does not work, `Ctrl+C` reaches nothing, and
        // no error is ever printed. Failing to `_exit(127)` here is the difference between a
        // tab that visibly refuses to open and one that opens subtly broken.
        if claim_tty && ffi::ioctl(slave, TIOCSCTTY, 0 as c_ulong) < 0 {
            _exit(127);
        }
        for fd in [0, 1, 2] {
            if dup2(slave, fd) < 0 {
                _exit(127);
            }
        }
        // The shell gets the terminal on 0-2 and nothing else. Every fd from 3 up closes: the
        // slave's own, and any opened without close-on-exec, such as the dmabufs and sync files
        // a GPU driver exports. Without `close_range` (before Linux 5.9) only the slave closes.
        if ffi::close_from(3) != 0 && slave > 2 {
            close(slave);
        }
        // A directory that cannot be entered (gone, or not searchable) leaves the shell
        // where this process is, which is where it would have started without one. PWD
        // names the directory it was to start in, so it is cut off the end of the child's
        // copy of the environment: the slot before the closing null.
        if let Some(dir) = start_in
            && chdir(dir.path.as_ptr()) != 0
            && dir.pwd_last
            && let Some(pwd) = envp.len().checked_sub(2).and_then(|at| envp.get_mut(at))
        {
            *pwd = core::ptr::null();
        }
        // `execve`, not `execvp`. POSIX's list of async-signal-safe functions has `execve` on
        // it and not `execvp`, and this is a post-`fork` child in a threaded process: `execvp`
        // walks `$PATH` and may allocate inside glibc, either of which can deadlock against a
        // lock another thread held at the moment of the fork. `resolve_program` does the
        // `$PATH` search up front, in the parent, where searching is allowed, and the
        // environment was built there too.
        execve(argv[0], argv.as_ptr(), envp.as_ptr());
        // Only reached if exec failed.
        _exit(127);
    }
}

#[cfg(test)]
mod tests {
    use crate::pty::*;

    #[test]
    fn a_bare_program_name_resolves_against_path_before_the_fork() {
        // The `p` of `execvp`, moved into the parent. The child cannot do it: `execvp` is
        // not on POSIX's async-signal-safe list precisely because it reads `$PATH` and may
        // allocate, and the child is a fork of a process the Vulkan driver has already put
        // threads in. Here there are no restrictions at all.
        //
        // `/bin/sh` exists on any machine that can run this suite (the module's own
        // fallback shell), so it is the fixture — no environment to set up, nothing
        // fetched.
        let resolved = resolve_program("sh");
        assert!(
            resolved.starts_with('/'),
            "a bare name became a path: {resolved}"
        );
        assert!(std::path::Path::new(&resolved).is_file());

        // A path is already a path, and is passed through untouched — which is the live
        // terminal's case, since `argv[0]` is `$SHELL`.
        assert_eq!(resolve_program("/bin/sh"), "/bin/sh");
        assert_eq!(resolve_program("./x"), "./x");
        assert_eq!(resolve_program("a/b/c"), "a/b/c");

        // Nothing on `$PATH` matches: hand back what was asked for, so the failure is the
        // child's `_exit(127)` — one way for an unrunnable program to fail, not two.
        let missing = "bnkterm-no-such-program-anywhere";
        assert_eq!(resolve_program(missing), missing);
    }

    #[test]
    fn winsize_and_sigset_match_the_c_abi() {
        // These mirror C structs the kernel writes/reads; pin their sizes. The
        // `pollfd` mirror is the fd layer's, pinned there.
        assert_eq!(std::mem::size_of::<Winsize>(), 8);
        // sigset_t is 1024 bits on Linux. Handing `sigprocmask` a smaller one would
        // have it read past the end of ours, and the compiler cannot catch that
        // through an `extern` declaration we wrote ourselves.
        assert_eq!(std::mem::size_of::<SigSet>(), 128);
    }

    /// The signal the Rust runtime ignores and the child must not.
    const SIGPIPE: c_int = 13;

    #[test]
    fn the_signal_numbers_match_the_c_abi() {
        // `SIGPIPE` is 13 and the Rust runtime ignores it: both read straight out of the
        // kernel's own view of this process, because the two facts together are the
        // entire premise of the child's restore. Read rather than probed with `signal`:
        // swapping the disposition and putting it back leaves a window in which a stray
        // EPIPE anywhere else in the parallel suite would kill the test binary.
        let status = std::fs::read_to_string("/proc/self/status").expect("procfs");
        let ignored = status_mask(&status, "SigIgn:").expect("SigIgn");
        assert_ne!(
            ignored & (1 << (SIGPIPE - 1)),
            0,
            "SIGPIPE is not {SIGPIPE}, or the Rust runtime no longer ignores it (SigIgn \
             {ignored:#x}); either way the child's restore is aimed at the wrong thing"
        );

        // The child's restore loop stops at SIGRTMAX, so it must be the real one: a lower
        // value would leave the top real-time signals as whatever the parent inherited.
        unsafe extern "C" {
            fn __libc_current_sigrtmax() -> c_int;
        }
        // SAFETY: a glibc query with no arguments and no preconditions.
        assert_eq!(unsafe { __libc_current_sigrtmax() }, SIGRTMAX);

        // SIG_SETMASK *replaces* the mask rather than adding to it, which is what the
        // child wants: it is starting a shell, not amending an inherited state. An empty
        // set cannot tell the three ops apart (all three are then no-ops), so prove it
        // with a real bit: block one signal, read it back, and clear it again.
        const SIGUSR1: c_int = 10;
        let mut one = SigSet { words: [0; 16] };
        one.words[0] = 1 << (SIGUSR1 - 1);
        let empty = SigSet { words: [0; 16] };
        let mut old = SigSet { words: [0; 16] };
        // SAFETY: every mask passed is a live, correctly-sized `SigSet` for the duration
        // of its call. This thread's mask is left exactly as found (empty).
        unsafe {
            assert_eq!(
                sigprocmask(SIG_SETMASK, &one as *const SigSet, core::ptr::null_mut()),
                0
            );
            assert_eq!(
                sigprocmask(
                    SIG_SETMASK,
                    &empty as *const SigSet,
                    &mut old as *mut SigSet
                ),
                0
            );
        }
        assert_eq!(
            old.words[0],
            1 << (SIGUSR1 - 1),
            "SIG_SETMASK did not install the mask it was given"
        );
        assert_eq!(old.words[1..], [0; 15], "and nothing else came with it");
    }

    #[test]
    fn tpgid_is_parsed_past_a_paren_or_space_in_comm() {
        // A normal line: comm "zsh", tpgid is the sixth field after ')'.
        // pid (comm) state ppid pgrp session tty_nr tpgid ...
        let stat = "1234 (zsh) S 1200 1234 1234 34816 5678 4194304 ...";
        assert_eq!(parse_tpgid(stat), Some(5678));

        // A hostile comm containing spaces and its own ')': the parse must key off
        // the *last* ')', so the fields still align and tpgid reads correctly.
        let nasty = "42 (weird ) name) R 1 42 42 0 -1 4194560 ...";
        assert_eq!(parse_tpgid(nasty), Some(-1));

        // At a prompt, the foreground belongs to the shell's own process group.
        // Parsing still succeeds; `foreground_program` excludes the shell's pid.
        let prompt = "9 (bash) S 1 9 9 34816 9 4194304";
        assert_eq!(parse_tpgid(prompt), Some(9));

        // Malformed input yields None, never a panic on attacker-adjacent data.
        assert_eq!(parse_tpgid("garbage with no paren"), None);
        assert_eq!(parse_tpgid("7 (sh) S 1 7"), None);
        assert_eq!(parse_state_and_pgrp(stat), Some(('S', 1234)));
        assert_eq!(parse_state_and_pgrp(nasty), Some(('R', 42)));
        assert_eq!(parse_state_and_pgrp("7 (sh) Z 1"), None);
    }

    #[test]
    fn termios_matches_the_c_abi() {
        // tcgetattr/tcsetattr read and write the whole struct, so its size must
        // match `struct termios` exactly: 4 flag words (16) + c_line (1) +
        // c_cc[32] (32), padded to align the two 4-byte speeds = 60 on Linux.
        assert_eq!(std::mem::size_of::<Termios>(), 60);
        assert_eq!(std::mem::align_of::<Termios>(), 4);
        // The c_lflag bits `tty_mode` decodes (asm-generic/termbits.h). Reading the
        // wrong bit would not fail loudly, it would just show a lock at the wrong
        // moments, so the values are pinned rather than trusted.
        assert_eq!(ICANON, 0x2);
        assert_eq!(ECHO, 0x8);
    }

    /// Flip one `c_lflag` bit on the live line discipline behind `fd`.
    fn set_lflag(fd: RawFd, bits: u32, on: bool) {
        let mut t: Termios = unsafe { core::mem::zeroed() };
        assert_eq!(unsafe { tcgetattr(fd, &mut t) }, 0, "tcgetattr");
        if on {
            t.c_lflag |= bits;
        } else {
            t.c_lflag &= !bits;
        }
        assert_eq!(unsafe { tcsetattr(fd, TCSANOW, &t) }, 0, "tcsetattr");
    }

    #[test]
    fn tty_mode_decodes_every_line_discipline_state() {
        // Against a real pty and the kernel's real line discipline (no mocks): drive
        // the two bits through all four combinations and check each classification.
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/cat"]) else {
            eprintln!("pty spawn unavailable in this environment; skipping");
            return;
        };
        let fd = pty.fd();

        // A tty comes up cooked: the kernel line-edits and echoes.
        assert_eq!(pty.tty_mode(), Some(TtyMode::Cooked));

        // Echo off, line editor on: sudo/ssh/passwd reading a secret.
        set_lflag(fd, ECHO, false);
        assert_eq!(pty.tty_mode(), Some(TtyMode::PasswordPrompt));

        // Restoring echo (what sudo does once it has the password) ends the prompt.
        set_lflag(fd, ECHO, true);
        assert_eq!(pty.tty_mode(), Some(TtyMode::Cooked));

        // Line editor off: a full-screen program reading keys itself. Echo is off here
        // too, which is exactly why ECHO alone cannot stand in for a password prompt.
        set_lflag(fd, ICANON, false);
        set_lflag(fd, ECHO, false);
        assert_eq!(pty.tty_mode(), Some(TtyMode::Raw));

        // Non-canonical but echoing is a rare, deliberate state; it is still the
        // program driving the tty, so it must not read as a prompt.
        set_lflag(fd, ECHO, true);
        assert_eq!(pty.tty_mode(), Some(TtyMode::Raw));
    }

    #[test]
    fn a_password_prompt_on_the_slave_side_is_visible_on_the_master() {
        // The premise the whole feature rests on: `sudo` announces nothing: it calls
        // tcsetattr on *its* end of the pty (the slave, which is its stdin). If that
        // were not the same line discipline the master reads, no amount of polling
        // would ever see a password prompt. Prove it by doing precisely what sudo does
        // -- open the slave and clear ECHO on it -- and reading the master.
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/cat"]) else {
            eprintln!("pty spawn unavailable in this environment; skipping");
            return;
        };
        assert_eq!(pty.tty_mode(), Some(TtyMode::Cooked));

        let slave_path = ptsname(pty.fd()).expect("the slave's path");
        // SAFETY: slave_path is a NUL-terminated path from ptsname_r. O_NOCTTY keeps
        // the test process from adopting the pty as its controlling terminal.
        let slave = unsafe { open(slave_path.as_ptr(), O_RDWR | O_NOCTTY) };
        assert!(slave >= 0, "open the slave: errno {}", ffi::errno());
        set_lflag(slave, ECHO, false);

        assert_eq!(pty.tty_mode(), Some(TtyMode::PasswordPrompt));

        // SAFETY: `slave` is the fd just opened above and is not used again.
        unsafe { close(slave) };
    }

    #[test]
    fn spawns_a_child_and_round_trips_bytes() {
        // End-to-end against a real child (no mocks): run `cat`, which echoes its
        // input back, and confirm the bytes make the round trip through the PTY.
        // Skipped where fork/exec is unavailable (a locked-down sandbox).
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/cat"]) else {
            eprintln!("pty spawn unavailable in this environment; skipping");
            return;
        };
        let line = b"hello pty\n";
        assert_eq!(
            pty.write_some(line).expect("write to the child"),
            line.len(),
            "a fresh tty takes a short line whole"
        );
        // Drain until the echo arrives (cat echoes line-buffered by the tty).
        let mut got = Vec::new();
        let mut buf = [0u8; 4096];
        let mut poll_set = PollSet::new();
        poll_set.add(pty.fd());
        for _ in 0..200 {
            match pty.read(&mut buf).expect("read from the child") {
                ReadOutcome::Data(n) => {
                    got.extend_from_slice(&buf[..n]);
                    if got.windows(9).any(|w| w == b"hello pty") {
                        return; // success
                    }
                }
                ReadOutcome::WouldBlock => {
                    let _ = poll_set.wait(Some(Duration::from_millis(50)));
                }
                ReadOutcome::Eof => break,
            }
        }
        panic!("the child never echoed the input back: got {got:?}");
    }

    /// Run `argv` on a real PTY and collect everything it writes before it exits.
    /// Returns `None` where fork/exec is unavailable (a locked-down sandbox), so the
    /// callers skip rather than fail. The child is expected to be short-lived; the
    /// deadline only stops a wedged one from hanging the suite.
    fn output_of(argv: &[&str]) -> Option<String> {
        Pty::spawn_command(80, 24, argv).ok().map(drain)
    }

    /// Everything `pty`'s child writes before it exits, within a deadline.
    fn drain(pty: Pty) -> String {
        let mut poll_set = PollSet::new();
        poll_set.add(pty.fd());
        let mut got = Vec::new();
        let mut buf = [0u8; 4096];
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            match pty.read(&mut buf).expect("read from the child") {
                ReadOutcome::Data(n) => got.extend_from_slice(&buf[..n]),
                ReadOutcome::WouldBlock => {
                    let _ = poll_set.wait(Some(Duration::from_millis(50)));
                }
                ReadOutcome::Eof => break,
            }
        }
        String::from_utf8_lossy(&got).into_owned()
    }

    #[test]
    fn only_a_local_child_claims_the_pty_as_its_controlling_terminal() {
        // A shell on the Flatpak host can take the PTY only if this side left it unclaimed.
        // Field 7 of /proc/<pid>/stat, `tty_nr`, is 0 for a process with none. `cat` is
        // exec'd directly because bash, started as a session leader with no controlling
        // terminal, claims its stdin's tty itself.
        let tty_nr = |target| {
            let argv = ["/bin/cat", "/proc/self/stat"].map(String::from).to_vec();
            let pty = Pty::spawn(80, 24, &Launch::new(argv, target)).ok()?;
            let stat = drain(pty);
            let (_, fields) = stat.rsplit_once(')')?;
            fields.split_whitespace().nth(4)?.parse::<i64>().ok()
        };
        let (Some(local), Some(host)) = (tty_nr(Target::Local), tty_nr(Target::FlatpakHost)) else {
            eprintln!("fork/exec unavailable; skipping");
            return;
        };
        assert_ne!(local, 0, "a local child owns its terminal");
        assert_eq!(host, 0, "the far side of flatpak-spawn is left to claim it");
    }

    #[test]
    fn a_child_inherits_only_its_terminal() {
        // An fd open without close-on-exec, as the dmabufs and sync files a GPU driver
        // exports can be. `ls` lists the fds it holds: stdio and the directory it reads.
        let (_read, _write) = test_pipe();
        let Some(listed) = output_of(&["/bin/ls", "-1", "/proc/self/fd"]) else {
            eprintln!("fork/exec unavailable; skipping");
            return;
        };
        let fds: Vec<&str> = listed.lines().map(str::trim).collect();
        assert_eq!(fds, ["0", "1", "2", "3"], "{listed:?}");
    }

    #[test]
    fn a_foreground_job_is_named_until_the_shell_takes_the_terminal_back() {
        // A real shell hands the terminal to cat twice, with no history or title
        // hooks. EOF ends each cat; the shell then owns the foreground again.
        let script = "set -m; printf 'ready\\n'; while IFS= read -r line; do /bin/cat; printf 'ready\\n'; done";
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/sh", "-c", script]) else {
            eprintln!("fork/exec unavailable; skipping");
            return;
        };
        let wait_ready = || {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            let mut poll_set = PollSet::new();
            poll_set.add(pty.fd());
            while std::time::Instant::now() < deadline {
                match pty.read(&mut buf).expect("read from the shell") {
                    ReadOutcome::Data(n) => {
                        got.extend_from_slice(&buf[..n]);
                        if got.windows(5).any(|w| w == b"ready") {
                            return;
                        }
                    }
                    ReadOutcome::WouldBlock => {
                        let _ = poll_set.wait(Some(Duration::from_millis(50)));
                    }
                    ReadOutcome::Eof => break,
                }
            }
            panic!("the shell never became ready: {got:?}");
        };
        wait_ready();
        assert_eq!(pty.foreground_program(), None, "the shell is not a job");
        for _ in 0..2 {
            assert_eq!(pty.write_some(b"\n").expect("start cat"), 1);
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while pty.foreground_program().as_deref() != Some("cat")
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(pty.foreground_program().as_deref(), Some("cat"));
            assert_eq!(pty.write_some(b"\x04").expect("EOF to cat"), 1);
            wait_ready();
            assert_eq!(pty.foreground_program(), None, "the job has ended");
        }
    }

    #[test]
    fn a_shell_on_the_flatpak_host_reports_no_local_process_state() {
        // This process's /proc describes flatpak-spawn there, not the shell, so the tab
        // falls back to what the shell itself reports rather than showing a wrong answer.
        let launch = Launch::new(vec!["/bin/cat".to_string()], Target::FlatpakHost);
        let Ok(pty) = Pty::spawn(80, 24, &launch) else {
            eprintln!("fork/exec unavailable; skipping");
            return;
        };
        assert_eq!(pty.cwd(), None);
        assert_eq!(pty.foreground_program(), None);
    }

    #[test]
    fn a_shell_started_in_a_directory_is_there_and_its_pwd_says_so() {
        let scratch = crate::testutil::ScratchDir::new("spawn-in");
        let run = |argv: &[&str], dir: &Path| {
            let launch = Launch::new(
                argv.iter().map(|arg| arg.to_string()).collect(),
                Target::Local,
            );
            Pty::spawn_in(80, 24, &launch, dir).map(drain)
        };
        let Ok(physical) = run(&["/bin/sh", "-c", "pwd -P"], scratch.path()) else {
            eprintln!("fork/exec unavailable; skipping");
            return;
        };
        let dir = scratch.path().display().to_string();
        assert_eq!(physical.trim_end(), dir);
        // A shell checks an inherited PWD against its directory; printenv takes it as it
        // is, as any program the shell setting names may.
        let pwd = run(&["/usr/bin/printenv", "PWD"], scratch.path()).expect("printenv");
        assert_eq!(pwd.trim_end(), dir, "PWD names the directory");

        // A directory removed since it was saved still opens the tab, where this process is.
        let gone = scratch.path().join("gone");
        let physical = run(&["/bin/sh", "-c", "pwd -P"], &gone).expect("spawn without it");
        let here = std::env::current_dir().expect("this process's directory");
        let here = std::fs::canonicalize(here).expect("canonical");
        assert_eq!(Path::new(physical.trim_end()), here);
        let pwd = run(&["/usr/bin/printenv", "PWD"], &gone).expect("printenv");
        assert_eq!(
            pwd.trim_end(),
            "",
            "and no PWD names the directory it could not enter"
        );
    }

    /// The value of a `/proc/<pid>/status` signal-mask line, as the 64-bit mask it
    /// spells in hex. `None` if the line is absent.
    fn status_mask(status: &str, field: &str) -> Option<u64> {
        let line = status.lines().find(|l| l.starts_with(field))?;
        let hex = line.split_whitespace().nth(1)?;
        u64::from_str_radix(hex, 16).ok()
    }

    #[test]
    fn the_child_starts_with_every_signal_at_its_default() {
        // `exec` preserves *ignored* dispositions where it would reset a caught one, so
        // whatever this process ignores, every shell the terminal runs ignores too. The
        // Rust runtime ignores SIGPIPE (pipelines would never stop), and a parent started
        // under `nohup` or with `&` also ignores SIGHUP, SIGINT or SIGQUIT (Ctrl+C would
        // stop nothing). SIGUSR2 stands in for those: nothing in the suite uses it, and
        // ignoring it is idempotent. Ask the kernel directly rather than inferring it.
        const SIGUSR2: c_int = 12;
        const SIG_IGN: usize = 1;
        // SAFETY: setting a disposition is always sound; nothing in this test binary
        // handles or raises SIGUSR2.
        unsafe { signal(SIGUSR2, SIG_IGN) };
        let Some(out) = output_of(&["/bin/sh", "-c", "cat /proc/self/status"]) else {
            eprintln!("pty spawn unavailable in this environment; skipping");
            return;
        };
        let Some(ignored) = status_mask(&out, "SigIgn:") else {
            eprintln!("no SigIgn in /proc/self/status; skipping");
            return;
        };
        assert_eq!(
            ignored, 0,
            "the child ignores signals (SigIgn {ignored:#x}; signal N is bit N-1)"
        );
        // The mask is empty in this process today, so this pins that it stays that way
        // through the fork rather than proving the sigprocmask did work.
        assert_eq!(
            status_mask(&out, "SigBlk:"),
            Some(0),
            "the child starts with signals blocked"
        );
    }

    #[test]
    fn a_pipeline_in_the_child_ends_without_a_write_error() {
        // The user-visible half of the same defect, through a real shell: `head` exits
        // after one line, `yes` writes into the closed pipe. With SIGPIPE defaulted it
        // dies silently, which is what every pipeline in the world assumes; with it
        // ignored the write returns EPIPE and `yes` complains to stderr instead.
        let Some(out) = output_of(&["/bin/sh", "-c", "yes | head -1"]) else {
            eprintln!("pty spawn unavailable in this environment; skipping");
            return;
        };
        if out.contains("not found") {
            eprintln!("yes/head unavailable in this environment; skipping");
            return;
        }
        assert!(out.contains('y'), "the pipeline produced nothing: {out:?}");
        assert!(
            !out.to_ascii_lowercase().contains("broken pipe"),
            "the child reported a write error instead of taking the signal: {out:?}"
        );
    }

    #[test]
    fn resize_after_spawn_is_accepted() {
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/cat"]) else {
            return; // sandbox without fork/exec
        };
        pty.resize(120, 40).expect("TIOCSWINSZ on a live pty");
    }

    #[test]
    fn into_zombie_eventually_reaps_after_hangup() {
        let Ok(pty) = Pty::spawn_command(80, 24, &["/bin/cat"]) else {
            return; // sandbox without fork/exec
        };
        let child = pty.into_zombie();
        let pid = child.pid;
        let mut reaped = false;
        for _ in 0..200 {
            if child.try_reap() {
                reaped = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(reaped, "hung-up child did not become waitable");

        let mut status = 0;
        // SAFETY: `pid` belonged to this test and was reaped above; this verifies
        // a second wait cannot claim it again.
        assert_eq!(unsafe { waitpid(pid, &mut status, WNOHANG) }, -1);
        assert_eq!(ffi::errno(), ECHILD);
    }

    fn test_pipe() -> (OwnedFd, OwnedFd) {
        let mut fds = [-1; 2];
        // SAFETY: `fds` has room for the two descriptors written by pipe(2). On
        // success both are fresh and transferred immediately into `OwnedFd`s.
        assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
    }

    fn write_byte(fd: RawFd) {
        assert_eq!(
            ffi::write_some(fd, b"x").expect("write to the test pipe"),
            1
        );
    }

    #[test]
    fn poll_set_maps_readiness_by_slot() {
        let (read_a, write_a) = test_pipe();
        let (read_b, write_b) = test_pipe();
        let mut set = PollSet::new();
        let a = set.add(read_a.as_raw_fd());
        let b = set.add(read_b.as_raw_fd());

        write_byte(write_b.as_raw_fd());
        set.wait(Some(Duration::from_millis(50)))
            .expect("poll the test pipes");

        assert!(!set.readable(a));
        assert!(set.readable(b));

        // Keep the write ends live until after poll so an idle read side is not
        // reported as a hangup.
        drop((write_a, write_b));
    }

    #[test]
    fn poll_set_timeout_waits_its_length_and_reports_nothing_readable() {
        let (read, write) = test_pipe();
        let mut set = PollSet::new();
        let slot = set.add(read.as_raw_fd());

        // A millisecond is the shortest wait the event loop asks for. Coming back early
        // spins the loop until the deadline it was waiting on.
        let start = Instant::now();
        set.wait(Some(Duration::from_millis(1)))
            .expect("poll timeout");
        let waited = start.elapsed();
        assert!(
            waited >= Duration::from_millis(1),
            "returned after {waited:?}"
        );

        assert!(!set.readable(slot));
        drop(write);
    }

    #[test]
    fn poll_set_clear_reuses_capacity() {
        let (read_a, write_a) = test_pipe();
        let (read_b, write_b) = test_pipe();
        let mut set = PollSet::new();
        set.add(read_a.as_raw_fd());
        set.add(read_b.as_raw_fd());
        let capacity = set.fds.capacity();

        set.clear();
        assert_eq!(set.add(read_b.as_raw_fd()), 0);
        assert_eq!(set.add(read_a.as_raw_fd()), 1);

        assert_eq!(set.fds.capacity(), capacity);
        drop((write_a, write_b));
    }
}
