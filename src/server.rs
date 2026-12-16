//! Sessions that outlive the terminal showing them.
//!
//! A daemon owns each session: a shell on a PTY, and a screen of its own that follows
//! the shell's output. A client attaches from any terminal, over ssh or not, and relays
//! that terminal to the session. Closing the terminal detaches the client and nothing
//! else; the shell and whatever it runs carry on, and the next client to attach is first
//! sent a replay, the escape sequences that rebuild the screen, its history and its modes
//! in the terminal it runs in.
//!
//! ```text
//!   terminal ─ ssh ─ attach ══ unix socket ══ daemon ─ PTY ─ shell
//!                   (raw tty)    frames         │
//!                                               └─ vt::Parser ─▶ grid::Screen ─▶ replay
//! ```
//!
//! While a client is attached, the session's output reaches its terminal as the bytes
//! the program printed, so that terminal is the only one interpreting them and its own
//! scrollback, selection and links work as they do for a local shell. The daemon's
//! screen is read only to write a replay, and to answer a program's queries while no
//! terminal is there to answer them.
//!
//! The daemon starts with the first attach and exits when its last session ends. One
//! client shows a session at a time: attaching where another already is takes the
//! session over, which is how a terminal that died without closing its connection is
//! replaced.

mod client;
mod daemon;
mod session;
mod wire;

use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::error::{Error, Result};

/// The one-line usage printed for a command line the server does not take.
pub const USAGE: &str = "usage: bnkterm-server attach [NAME] | list | detach [NAME] | kill NAME";

/// Names the session a shell runs in, in that shell's environment.
pub const SESSION_VAR: &str = "BNKTERM_SESSION";

/// Names the directory holding the daemon's socket, in place of the default.
pub const DIR_VAR: &str = "BNKTERM_SERVER_DIR";

/// The longest a session's name may be.
const NAME_MAX: usize = 32;

/// A session's name: short, and made of characters that need no quoting in a shell.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SessionName(String);

impl SessionName {
    /// The session an attach with no name means.
    pub const DEFAULT: &str = "main";

    pub fn parse(name: &str) -> Result<Self> {
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
        if name.is_empty()
            || name.len() > NAME_MAX
            || name.starts_with('-')
            || !name.chars().all(plain)
        {
            // As much of the name as a name may hold: it is whatever was sent.
            let shown: String = name.chars().take(NAME_MAX).collect();
            return Err(Error::msg(format!(
                "{shown:?} is not a session name: use up to {NAME_MAX} letters, digits, \
                 dots, dashes or underscores, not starting with a dash"
            )));
        }
        Ok(Self(name.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a command line asked the server binary to do.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Command {
    /// Show a session on this terminal, starting it and the daemon as needed.
    Attach(SessionName),
    /// Print the sessions that exist.
    List,
    /// Detach whichever client shows a session.
    Detach(SessionName),
    /// End a session.
    Kill(SessionName),
    /// Be the daemon. Started by an attach, never typed.
    Daemon,
}

impl Command {
    /// Read args, the command line without the program name. inside is the session
    /// this process itself runs in, which is the one a bare detach means. The error is a
    /// line to print.
    pub fn parse(args: &[String], inside: Option<&str>) -> Result<Self> {
        let usage = || Error::msg(USAGE);
        let mut args = args.iter().map(String::as_str);
        let (command, name) = (args.next().ok_or_else(usage)?, args.next());
        if args.next().is_some() {
            return Err(usage());
        }
        let named =
            |fallback: Option<&str>| SessionName::parse(name.or(fallback).ok_or_else(usage)?);
        match command {
            "attach" => Ok(Self::Attach(named(Some(SessionName::DEFAULT))?)),
            "detach" => Ok(Self::Detach(named(inside.or(Some(SessionName::DEFAULT)))?)),
            "kill" => Ok(Self::Kill(named(None)?)),
            "list" if name.is_none() => Ok(Self::List),
            "daemon" if name.is_none() => Ok(Self::Daemon),
            _ => Err(usage()),
        }
    }
}

/// Run command to completion, returning the process's exit status.
pub fn run(command: Command) -> Result<ExitCode> {
    let dir = StateDir::from_environment()?;
    match command {
        Command::Attach(name) => client::attach(&dir, &name),
        Command::List => client::list(&dir),
        Command::Detach(name) => client::detach(&dir, &name),
        Command::Kill(name) => client::kill(&dir, &name),
        Command::Daemon => daemon::run(&dir).map(|()| ExitCode::SUCCESS),
    }
}

/// The directory the daemon keeps its socket, lock and log in.
///
/// Under the user's state directory, which outlives a login session. The runtime
/// directory does not: it is removed when the user's last login ends, which is exactly
/// when a session here has to keep going.
struct StateDir {
    path: PathBuf,
}

impl StateDir {
    fn from_environment() -> Result<Self> {
        let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
        let path = if let Some(dir) = var(DIR_VAR) {
            PathBuf::from(dir)
        } else if let Some(state) = var("XDG_STATE_HOME").filter(|s| Path::new(s).is_absolute()) {
            Path::new(&state).join("bnkterm/server")
        } else if let Some(home) = var("HOME") {
            Path::new(&home).join(".local/state/bnkterm/server")
        } else {
            return Err(Error::msg(format!(
                "no home directory to keep the server's socket under; set HOME or {DIR_VAR}"
            )));
        };
        // Absolute, because the daemon does not keep the directory it was started in.
        Ok(Self {
            path: std::path::absolute(path)?,
        })
    }

    /// Make the directory if it is missing, and keep it to this user either way: whoever
    /// can reach the socket can type into every session.
    fn create(&self) -> Result<()> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.path)?;
        std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o700))?;
        Ok(())
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn socket(&self) -> PathBuf {
        self.path.join("socket")
    }

    /// Held for as long as a daemon runs, so there is never more than one.
    fn lock(&self) -> PathBuf {
        self.path.join("lock")
    }

    /// Where the daemon's errors go, since it has no terminal to print them on.
    fn log(&self) -> PathBuf {
        self.path.join("log")
    }
}

#[cfg(test)]
mod tests {
    use crate::server::*;

    fn parse(args: &[&str], inside: Option<&str>) -> Result<Command> {
        let args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
        Command::parse(&args, inside)
    }

    fn name(name: &str) -> SessionName {
        SessionName::parse(name).expect("a valid name")
    }

    #[test]
    fn each_command_reads_with_and_without_a_name() {
        assert_eq!(
            parse(&["attach"], None).ok(),
            Some(Command::Attach(name("main")))
        );
        assert_eq!(
            parse(&["attach", "build"], None).ok(),
            Some(Command::Attach(name("build")))
        );
        assert_eq!(parse(&["list"], None).ok(), Some(Command::List));
        assert_eq!(
            parse(&["kill", "build"], None).ok(),
            Some(Command::Kill(name("build")))
        );
        assert_eq!(parse(&["daemon"], None).ok(), Some(Command::Daemon));
    }

    #[test]
    fn a_bare_detach_means_the_session_it_is_typed_in() {
        assert_eq!(
            parse(&["detach"], Some("build")).ok(),
            Some(Command::Detach(name("build")))
        );
        assert_eq!(
            parse(&["detach"], None).ok(),
            Some(Command::Detach(name("main")))
        );
        assert_eq!(
            parse(&["detach", "other"], Some("build")).ok(),
            Some(Command::Detach(name("other")))
        );
    }

    #[test]
    fn a_refused_name_is_quoted_only_as_far_as_a_name_goes() {
        // The name is whatever a client sent, and the refusal travels back in a frame.
        let error = SessionName::parse(&"x".repeat(1 << 20)).expect_err("far too long");
        let text = error.to_string();
        assert!(text.contains(&"x".repeat(NAME_MAX)), "{text}");
        assert!(text.len() < 200, "{} bytes", text.len());
    }

    #[test]
    fn anything_else_is_refused() {
        for args in [
            &[][..],
            &["kill"],
            &["list", "extra"],
            &["attach", "a", "b"],
            &["--help"],
            &["attach", "-x"],
            &["attach", "has space"],
            &["attach", "a/b"],
            &["attach", ""],
        ] {
            assert!(parse(args, None).is_err(), "{args:?} was taken");
        }
        let long = "x".repeat(NAME_MAX + 1);
        assert!(parse(&["attach", &long], None).is_err());
        assert!(parse(&["attach", &long[..NAME_MAX]], None).is_ok());
    }
}
