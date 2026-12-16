//! One session: a shell on a PTY, and the screen that follows its output so the session
//! can be shown again from any point.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::Result;
use crate::grid::Screen;
use crate::pty::{EnvVar, Launch, PollSet, Pty, ReadOutcome, Target, ZombieChild, terminal_env};
use crate::server::wire::SessionInfo;
use crate::server::{SESSION_VAR, SessionName};
use crate::vt::Parser;

/// How many bytes may sit queued for a shell that is not reading before the session
/// takes no more. Checked before a message is queued, and a message is never cut, so
/// the queue holds at most this plus one message.
const INPUT_QUEUE_MAX: usize = 1024 * 1024;

/// The largest terminal a session is given. A size is whatever a client's terminal
/// reports, and a screen is allocated for every cell of it.
const COLS_MAX: u16 = 2048;
const ROWS_MAX: u16 = 1024;

/// How much written prefix the input queue lets build up before it reclaims it.
const INPUT_COMPACT_AT: usize = 64 * 1024;

/// Sets the mode under which a terminal reports its detach key to the client, which
/// is how a client learns that the user asked to detach.
pub(super) const DETACH_KEY_ON: &[u8] = b"\x1b[?4307h";

/// How every session's shell is started.
pub(super) struct ShellSetup {
    argv: Vec<String>,
    env: Vec<EnvVar>,
    /// The generated startup files, kept for as long as shells may start against them.
    _integration: Option<crate::shell_integration::Session>,
}

impl ShellSetup {
    /// Read the user's shell from the environment and generate its integration files
    /// under dir.
    pub(super) fn from_environment(dir: &Path) -> Self {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_string());
        let integration = crate::shell_integration::install(
            &shell,
            &|name| std::env::var_os(name),
            &[dir.to_path_buf()],
        );
        let mut env = terminal_env();
        let mut integration_args: &[String] = &[];
        if let Some(session) = &integration {
            integration_args = session.shell_args();
            env.extend_from_slice(session.env());
        }
        // The terminal the daemon was started from, which is not the session's and may
        // be long gone.
        env.push(EnvVar {
            name: "SSH_TTY",
            value: None,
        });
        Self {
            argv: login_argv(&shell, integration_args),
            env,
            _integration: integration,
        }
    }

    fn launch(&self, name: &SessionName) -> Launch {
        let mut env = self.env.clone();
        env.push(EnvVar {
            name: SESSION_VAR,
            value: Some(name.as_str().to_string()),
        });
        Launch::new(self.argv.clone(), Target::Local).with_env(env)
    }
}

/// The command line that starts shell as a login shell taking integration_args.
///
/// A session's shell is a login shell because the daemon's environment is whatever the
/// first attach had, and over ssh that is a bare one: the profile files are what put the
/// user's own programs on PATH. A shell this does not know starts plain.
///
/// bash reads its rcfile argument only when it is not a login shell, so with integration
/// it starts twice: a login shell that reads the profile files, then replaces itself
/// with the interactive one that takes the argument and inherits the environment.
fn login_argv(shell: &str, integration_args: &[String]) -> Vec<String> {
    let base = shell.rsplit('/').next().unwrap_or(shell);
    let mut argv = vec![shell.to_string()];
    match base {
        "bash" if !integration_args.is_empty() => {
            argv.extend(["-l", "-c", "exec \"$0\" \"$@\"", shell].map(str::to_string));
        }
        "bash" | "zsh" | "fish" | "sh" | "dash" | "ash" | "ksh" | "mksh" => {
            argv.push("-l".to_string());
        }
        _ => {}
    }
    argv.extend_from_slice(integration_args);
    argv
}

pub(super) struct Session {
    name: SessionName,
    pty: Pty,
    parser: Parser,
    screen: Screen,
    /// Bytes bound for the shell, from input_sent on.
    input: Vec<u8>,
    input_sent: usize,
    /// Where the shell's exit shows in the poll set the session was last added to.
    exit_slot: Option<usize>,
    started: SystemTime,
}

impl Session {
    /// Start a shell for a new session on a terminal of cols x rows.
    pub(super) fn start(
        name: SessionName,
        cols: u16,
        rows: u16,
        shell: &ShellSetup,
    ) -> Result<Self> {
        let (cols, rows) = bounded_size(cols, rows);
        let mut session = Self {
            pty: Pty::spawn(cols, rows, &shell.launch(&name))?,
            name,
            parser: Parser::new(),
            screen: Screen::new(cols, rows),
            input: Vec::new(),
            input_sent: 0,
            exit_slot: None,
            started: SystemTime::now(),
        };
        // Part of the screen from the start, so the first replay sets it too.
        session.keep_detach_key();
        Ok(session)
    }

    pub(super) fn name(&self) -> &SessionName {
        &self.name
    }

    /// Add what the session waits on to poll: the shell's output, room for queued
    /// input, and the shell's exit where the kernel can say.
    pub(super) fn watch(&mut self, poll: &mut PollSet) {
        poll.add(self.pty.fd());
        if self.has_input() {
            poll.add_writable(self.pty.fd());
        }
        self.exit_slot = self.pty.exit_fd().map(|fd| poll.add(fd));
    }

    /// Whether the wait the session was last watched in found its shell exited. The
    /// slot is the session's own, so sessions that start or end between the wait and
    /// this question do not change the answer.
    pub(super) fn exited(&self, poll: &PollSet) -> bool {
        self.exit_slot.is_some_and(|slot| poll.readable(slot))
    }

    /// Read what the shell has printed into buf, without blocking.
    pub(super) fn read(&self, buf: &mut [u8]) -> Result<ReadOutcome> {
        self.pty.read(buf)
    }

    /// Follow output on the session's own screen, and leave in replies what this
    /// screen answers to the queries in it. Whoever shows the output to a terminal
    /// decides whether that terminal answers them or these replies do; both would
    /// reach the program as stray input, and neither stalls it.
    pub(super) fn absorb(&mut self, output: &[u8], replies: &mut Vec<u8>) {
        self.parser.advance_bytes(&mut self.screen, output);
        replies.clear();
        replies.extend_from_slice(self.screen.responses());
        self.settle();
    }

    /// Whether the shell has printed the start of a sequence and not yet its end. A
    /// terminal put in step now would read the rest of it as something else.
    pub(super) fn mid_sequence(&self) -> bool {
        self.parser.mid_sequence()
    }

    /// Keep the session's screen asking for the detach key. A program can take the mode
    /// away, with a full reset or by resetting it, and the screen is then put back the
    /// first time the shell is between sequences. Returns the bytes that did it, which
    /// a terminal in step with the session has to be sent as well.
    pub(super) fn keep_detach_key(&mut self) -> Option<&'static [u8]> {
        if self.screen.detach_reports() || self.parser.mid_sequence() {
            return None;
        }
        self.parser.advance_bytes(&mut self.screen, DETACH_KEY_ON);
        Some(DETACH_KEY_ON)
    }

    /// A client's terminal of cols x rows now shows the session.
    pub(super) fn client_arrived(&mut self, cols: u16, rows: u16) {
        self.resize(cols, rows);
        self.report_focus(true);
    }

    /// The client showing the session is gone.
    pub(super) fn client_left(&mut self) {
        self.report_focus(false);
    }

    /// Tell a program that asked for focus events whether a terminal shows the session.
    fn report_focus(&mut self, focused: bool) {
        self.screen.report_focus(focused);
        if !self.input_full() {
            self.input.extend_from_slice(self.screen.responses());
        }
        self.settle();
    }

    /// The terminal showing the session is now cols x rows. A program that asked
    /// for size reports gets them from that terminal, which knows the mode is set.
    pub(super) fn resize(&mut self, cols: u16, rows: u16) {
        let (cols, rows) = bounded_size(cols, rows);
        if self.screen.dimensions() == (cols, rows) {
            return;
        }
        self.screen.resize(cols, rows);
        // Best-effort: a resize on a dead shell surfaces as the end of its output.
        let _ = self.pty.resize(cols, rows);
    }

    /// Clear what the screen collects for a window that is not here: replies already
    /// taken, the bell, and clipboard writes.
    fn settle(&mut self) {
        self.screen.clear_responses();
        self.screen.take_bell();
        drop(self.screen.take_clipboard_writes());
    }

    /// Queue bytes typed at the session. Nothing typed is dropped: whoever reads the
    /// typing stops reading while input_full says the shell is not keeping up.
    pub(super) fn queue_input(&mut self, bytes: &[u8]) {
        self.input.extend_from_slice(bytes);
    }

    /// Queue replies to a program's queries. Dropped when the program has stopped
    /// reading and the queue is full, since one that asks without reading would
    /// otherwise grow the queue without end.
    pub(super) fn queue_replies(&mut self, replies: &[u8]) {
        if !self.input_full() {
            self.input.extend_from_slice(replies);
        }
    }

    /// Whether the shell has fallen so far behind on its input that the session takes
    /// no more for now.
    pub(super) fn input_full(&self) -> bool {
        self.input.len().saturating_sub(self.input_sent) >= INPUT_QUEUE_MAX
    }

    pub(super) fn has_input(&self) -> bool {
        self.input_sent < self.input.len()
    }

    /// Write as much queued input as the shell will take now.
    pub(super) fn flush_input(&mut self) -> Result<()> {
        while let Some(pending) = self.input.get(self.input_sent..).filter(|p| !p.is_empty()) {
            let sent = self.pty.write_some(pending)?;
            if sent == 0 {
                break;
            }
            self.input_sent += sent;
        }
        if !self.has_input() {
            self.input.clear();
            self.input_sent = 0;
        } else if self.input_sent >= INPUT_COMPACT_AT {
            self.input.drain(..self.input_sent);
            self.input_sent = 0;
        }
        Ok(())
    }

    /// Append the bytes that rebuild the session's screen in a terminal.
    pub(super) fn write_replay(&self, out: &mut Vec<u8>) {
        self.screen.write_replay(out);
    }

    pub(super) fn info(&self, attached: bool) -> SessionInfo {
        let (cols, rows) = self.screen.dimensions();
        SessionInfo {
            name: self.name.as_str().to_string(),
            cols: cols.min(usize::from(u16::MAX)) as u16,
            rows: rows.min(usize::from(u16::MAX)) as u16,
            attached,
            started: self
                .started
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs()),
            program: self.pty.foreground_program().unwrap_or_default(),
            title: self.screen.title().to_string(),
        }
    }

    /// End the session: closing the PTY hangs up on the shell, and the handle returned
    /// is what is left to reap.
    pub(super) fn end(self) -> ZombieChild {
        self.pty.into_zombie()
    }
}

/// A reported terminal size as the size a session takes: at least one cell, and no
/// more than a screen is allocated for.
fn bounded_size(cols: u16, rows: u16) -> (usize, usize) {
    (
        usize::from(cols.clamp(1, COLS_MAX)),
        usize::from(rows.clamp(1, ROWS_MAX)),
    )
}

#[cfg(test)]
mod tests {
    use crate::server::session::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| arg.to_string()).collect()
    }

    #[test]
    fn known_shells_start_as_login_shells() {
        for shell in [
            "/usr/bin/zsh",
            "/usr/bin/fish",
            "/bin/sh",
            "/bin/dash",
            "bash",
        ] {
            assert_eq!(login_argv(shell, &[]), args(&[shell, "-l"]));
        }
    }

    #[test]
    fn bash_with_an_rcfile_logs_in_first_and_then_starts_over_with_it() {
        let rcfile = args(&["--rcfile", "/state/bashrc"]);
        assert_eq!(
            login_argv("/usr/bin/bash", &rcfile),
            args(&[
                "/usr/bin/bash",
                "-l",
                "-c",
                "exec \"$0\" \"$@\"",
                "/usr/bin/bash",
                "--rcfile",
                "/state/bashrc",
            ])
        );
    }

    #[test]
    fn an_unknown_shell_starts_plain() {
        assert_eq!(login_argv("/opt/bin/nu", &[]), args(&["/opt/bin/nu"]));
    }
}
