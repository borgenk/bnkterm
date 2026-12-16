//! The client side: the short-lived process that a command line runs. An attach relays
//! the terminal it was started in to a session for as long as that terminal stays; the
//! other commands ask the daemon one thing and print the answer.

use std::io::{ErrorKind, IsTerminal, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::process::{ExitCode, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::grid::DETACH_REPORT;
use crate::platform::ffi;
use crate::pty::PollSet;
use crate::server::wire::{DetachReason, FrameReader, REVISION, SessionInfo, ToClient, ToServer};
use crate::server::{SESSION_VAR, SessionName, StateDir};
use crate::tty::{RawMode, SignalWatch, Writer};

const STDIN: RawFd = 0;
const STDOUT: RawFd = 1;

/// How long an attach waits for a daemon it started to answer.
const START_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a failed connection waits before the next try, and how long a started
/// daemon is given before another is started in its place.
const CONNECT_RETRY: Duration = Duration::from_millis(20);
const RESTART_AFTER: Duration = Duration::from_secs(1);

/// The size of one read, from the terminal or the daemon.
const READ_CHUNK: usize = 64 * 1024;

/// The size a terminal that reports none is taken to have.
const FALLBACK_SIZE: (u16, u16) = (80, 24);

/// How much of a detach report has to end a read for it to be held back until the
/// next. A shorter start is also all of a key, Escape or Alt+[, which cannot wait.
const HELD_MIN: usize = 3;

/// The exit status of an attach that was asked to end: what a shell reports for a
/// program ended by SIGTERM, which is the signal that asks.
const ASKED_TO_END: u8 = 128 + 15;

/// How long a terminal that takes nothing is waited for once this process has been
/// asked to end.
const END_GRACE: Duration = Duration::from_secs(2);

/// Written to the terminal when an attach ends, so the shell it returns to finds none
/// of what the session's programs had set, nor the detach key the session asked for: a
/// sequence cut short, the alternate screen, the keyboard and mouse protocols, margins
/// and renditions, the cursor's shape, an open hyperlink, and the palette.
///
/// A terminal keeps the keyboard protocol's flags for each screen apart, so they are
/// taken back on the screen the attach ends on and again once the alternate screen is
/// left. The alternate screen is never entered: terminals differ in where that puts
/// the cursor.
const LEAVE: &[u8] = b"\x18\x1b[<99u\x1b[?1047l\x1b[<99u\x1b[>4;0m\
    \x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1004l\
    \x1b[?2004l\x1b[?2026l\x1b[?2027l\x1b[?2048l\x1b[?4307l\
    \x1b[!p\x1b[0 q\x1b]8;;\x1b\\\
    \x1b]104\x1b\\\x1b]110\x1b\\\x1b]111\x1b\\\x1b]112\x1b\\\
    \x1b[?25h\r\n";

/// A connection to the daemon, past the hello.
struct Connection {
    stream: UnixStream,
    reader: FrameReader,
    chunk: Vec<u8>,
    scratch: Vec<u8>,
    /// Frames the daemon's socket has not taken yet, from outbound_sent on. Used once
    /// the socket no longer blocks, while an attach relays.
    outbound: Vec<u8>,
    outbound_sent: usize,
}

impl Connection {
    /// Connect to the daemon serving dir. None when there is none to connect to,
    /// which includes one that went away mid-hello.
    fn open(dir: &StateDir) -> Result<Option<Self>> {
        let Ok(stream) = UnixStream::connect(dir.socket()) else {
            return Ok(None);
        };
        let mut connection = Self {
            stream,
            reader: FrameReader::default(),
            chunk: vec![0; READ_CHUNK],
            scratch: Vec::new(),
            outbound: Vec::new(),
            outbound_sent: 0,
        };
        if connection
            .send(&ToServer::Hello { revision: REVISION })
            .is_err()
        {
            return Ok(None);
        }
        match connection.receive() {
            Ok(Some(ToClient::Welcome { revision, .. })) if revision == REVISION => {}
            Ok(Some(ToClient::Welcome { revision, pid })) => {
                return Err(Error::msg(format!(
                    "the running server (pid {pid}) speaks revision {revision} and this \
                     program speaks revision {REVISION}; a server is replaced once its \
                     sessions have ended"
                )));
            }
            Ok(Some(other)) => {
                return Err(Error::msg(format!(
                    "the server answered a hello with {other:?}"
                )));
            }
            Ok(None) | Err(_) => return Ok(None),
        }
        Ok(Some(connection))
    }

    /// Connect to the daemon serving dir, starting one if none answers.
    fn open_or_start(dir: &StateDir) -> Result<Self> {
        dir.create()?;
        let deadline = Instant::now() + START_TIMEOUT;
        let mut started: Option<Instant> = None;
        loop {
            if let Some(connection) = Self::open(dir)? {
                return Ok(connection);
            }
            // A daemon that found another holding the lock exits at once, so starting
            // one too many costs nothing.
            if started.is_none_or(|at| at.elapsed() >= RESTART_AFTER) {
                start_daemon(dir)?;
                started = Some(Instant::now());
            }
            if Instant::now() >= deadline {
                return Err(Error::msg(format!(
                    "the server did not start; its errors are in {}",
                    dir.log().display()
                )));
            }
            std::thread::sleep(CONNECT_RETRY);
        }
    }

    fn fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }

    fn send(&mut self, message: &ToServer<'_>) -> Result<()> {
        self.scratch.clear();
        message.encode(&mut self.scratch);
        self.stream.write_all(&self.scratch)?;
        Ok(())
    }

    /// Read once from the daemon. false when it closed the connection. A socket that
    /// does not block and has nothing yet reads as still open.
    fn fill(&mut self) -> Result<bool> {
        loop {
            match self.stream.read(&mut self.chunk) {
                Ok(0) => return Ok(false),
                Ok(len) => {
                    self.reader.push(self.chunk.get(..len).unwrap_or_default());
                    return Ok(true);
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(true),
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// Queue a message for a daemon that may not be taking any right now.
    fn queue(&mut self, message: &ToServer<'_>) {
        message.encode(&mut self.outbound);
    }

    fn has_queued(&self) -> bool {
        self.outbound_sent < self.outbound.len()
    }

    /// Write as much of what is queued as the daemon takes without blocking. An error
    /// means the daemon has stopped taking anything.
    fn flush_queued(&mut self) -> std::io::Result<()> {
        while let Some(pending) = self
            .outbound
            .get(self.outbound_sent..)
            .filter(|pending| !pending.is_empty())
        {
            match self.stream.write(pending) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(sent) => self.outbound_sent += sent,
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        self.outbound.clear();
        self.outbound_sent = 0;
        Ok(())
    }

    /// The next message already read, if a whole one is there.
    fn buffered(&mut self) -> Result<Option<ToClient<'_>>> {
        match self.reader.next_frame()? {
            Some((kind, payload)) => ToClient::decode(kind, payload).map(Some),
            None => Ok(None),
        }
    }

    /// Wait for the next message. None when the daemon closed the connection first.
    fn receive(&mut self) -> Result<Option<ToClient<'_>>> {
        // Whether a whole frame is buffered is asked first and the frame taken after,
        // so the borrow of the one returned does not span the reads.
        while !self.reader.has_frame()? {
            if !self.fill()? {
                return Ok(None);
            }
        }
        self.buffered()
    }

    /// Send a request whose answer is a plain yes or no.
    fn request(&mut self, message: &ToServer<'_>) -> Result<()> {
        self.send(message)?;
        match self.receive()? {
            Some(ToClient::Done) => Ok(()),
            Some(ToClient::Refused(why)) => Err(Error::msg(why)),
            Some(other) => Err(Error::msg(format!("the server answered with {other:?}"))),
            None => Err(Error::msg("the server closed the connection")),
        }
    }
}

/// Start a daemon for dir, detached from this process's terminal, with its errors
/// appended to the log.
fn start_daemon(dir: &StateDir) -> Result<()> {
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(dir.log())?;
    let program = std::env::current_exe()?;
    std::process::Command::new(&program)
        .arg("daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log)
        .spawn()
        .map_err(|error| {
            Error::msg(format!(
                "could not start the server from {}: {error}",
                program.display()
            ))
        })?;
    Ok(())
}

/// Finds the terminal's detach report in what the terminal sends.
///
/// A terminal writes the report at once, so it arrives whole or cut by the end of a
/// read. The start of one that ends a read is held back until the next read shows
/// whether the rest follows, and only from a length no single key has. Separate keys
/// that spell such a start and arrive in one read wait for the next key with it.
#[derive(Default)]
struct DetachScan {
    /// The start of a report that ended the last read.
    held: Vec<u8>,
}

impl DetachScan {
    /// Append to input what of typed is for the session. true when the report was
    /// in it: the report and all that followed it are then left out, since whatever
    /// was typed after asking to detach was not meant for the session.
    fn feed(&mut self, typed: &[u8], input: &mut Vec<u8>) -> bool {
        let start = input.len();
        input.append(&mut self.held);
        input.extend_from_slice(typed);
        let fresh = input.get(start..).unwrap_or_default();
        if let Some(at) = fresh
            .windows(DETACH_REPORT.len())
            .position(|window| window == DETACH_REPORT)
        {
            input.truncate(start + at);
            return true;
        }
        let cut = (HELD_MIN..DETACH_REPORT.len()).rev().find(|&len| {
            DETACH_REPORT
                .get(..len)
                .is_some_and(|head| fresh.ends_with(head))
        });
        if let Some(len) = cut {
            let from = input.len().saturating_sub(len);
            self.held.extend(input.drain(from..));
        }
        false
    }
}

/// How an attach came to an end.
enum Leave {
    /// The session is gone.
    Ended,
    /// The daemon let go of this client.
    Detached(DetachReason),
    /// The terminal went away.
    Hangup,
    /// This process was asked to end.
    AskedToEnd,
    /// The daemon went away.
    Lost,
}

/// Show session name on this process's terminal until the session ends, the client
/// is detached, the terminal goes away, or this process is asked to end.
pub(super) fn attach(dir: &StateDir, name: &SessionName) -> Result<ExitCode> {
    // A session shown inside itself would be sent its own output, without end.
    if let Ok(inside) = std::env::var(SESSION_VAR) {
        return Err(Error::msg(format!(
            "this shell is already in session {inside}; detach first with: \
             bnkterm-server detach"
        )));
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(Error::msg(
            "attach needs a terminal; over ssh, ask for one with ssh -t",
        ));
    }
    let mut connection = Connection::open_or_start(dir)?;
    let (cols, rows) = terminal_size();
    connection.send(&ToServer::Attach {
        name: name.as_str(),
        cols,
        rows,
    })?;

    // The signals are blocked only now, so a daemon started above did not inherit
    // them blocked, and before raw mode, so no request to end finds the terminal raw
    // with nobody to put it back.
    let resized = SignalWatch::resized()?;
    let mut terminal = Terminal::new()?;
    let raw = RawMode::enter(STDIN)?;
    // From here nothing waits on the daemon alone: a daemon that is not taking input
    // must not stop the session's output from being shown.
    connection.stream.set_nonblocking(true)?;
    let outcome = relay(&mut connection, &mut terminal, &resized, name);
    // The terminal is put back however the relay ended, and before anything is said.
    terminal.say(LEAVE);

    // What is said goes out while the terminal is still raw, so a line is ended in
    // full.
    let name = name.as_str();
    let ended = match outcome {
        Ok(Leave::Ended) => {
            terminal.notice(&format!("[session {name} ended]"));
            Ok(ExitCode::SUCCESS)
        }
        Ok(Leave::Detached(DetachReason::Requested)) => {
            terminal.notice(&format!("[detached from {name}]"));
            Ok(ExitCode::SUCCESS)
        }
        Ok(Leave::Detached(DetachReason::TakenOver)) => {
            terminal.notice(&format!("[detached from {name}: attached from elsewhere]"));
            Ok(ExitCode::SUCCESS)
        }
        Ok(Leave::Hangup) => Ok(ExitCode::SUCCESS),
        // The connection closes with the process, which detaches the session as a
        // terminal going away does. Whether the session goes on is not known here, so
        // the notice says only why the attach ended.
        Ok(Leave::AskedToEnd) => {
            terminal.notice(&format!("[attach to {name} was asked to end]"));
            Ok(ExitCode::from(ASKED_TO_END))
        }
        Ok(Leave::Lost) => Err(Error::msg(format!(
            "the server went away, and session {name} with it"
        ))),
        Err(error) => Err(error),
    };
    // The settings are put back last, once all that was said is on the terminal or
    // the terminal's time is up.
    terminal.finish();
    drop(raw);
    // A terminal that was given up on is not written to again, as an error would be.
    if terminal.given_up {
        return Ok(ExitCode::from(ASKED_TO_END));
    }
    ended
}

/// What became of a write to the terminal.
enum Written {
    /// The terminal's writer took all of it.
    All,
    /// The write was given up partway: this process was asked to end while the
    /// terminal was behind, or the terminal stayed behind for as long as it had left.
    CutShort,
}

/// How a wait on the terminal's writer ended.
enum Waited {
    /// What was waited for may have come.
    Woken,
    /// This process was asked to end, which this wait was the first to see.
    AskedToEnd,
    /// The time the terminal had left is up.
    OutOfTime,
}

/// The terminal's output, and the request to end this process, which is listened for
/// in every wait on the terminal.
///
/// A thread writes to the terminal, and this feeds it. Until this process is asked to
/// end, a wait for a terminal that is behind lasts as long as the terminal takes. Once
/// it is asked, the session's output that the thread has not taken yet is dropped, and
/// the terminal has the grace in all to take what the thread is in the middle of
/// writing and whatever is still said to it, which is what puts it back. A terminal
/// that takes that in time is left as a shell expects it. One that does not is given
/// up on and left as it is.
struct Terminal {
    /// Where the writer is fed, until the last has been said.
    feed: Option<OwnedFd>,
    /// Reads as ended once the writer has written all it was fed.
    done: OwnedFd,
    /// Tells the writer how much of what it was fed to drop.
    drop_before: Arc<AtomicUsize>,
    /// How many bytes the writer has been fed.
    fed: usize,
    /// How many it had been fed when the last of the session's output went in.
    output_end: usize,
    asked_to_end: SignalWatch,
    /// When the terminal is given up on, once this process has been asked to end.
    give_up_at: Option<Instant>,
    /// The terminal ran out of time with something still to take.
    given_up: bool,
    grace: Duration,
    poll: PollSet,
}

impl Terminal {
    fn new() -> Result<Self> {
        let asked_to_end = SignalWatch::asked_to_end()?;
        let Writer {
            feed,
            done,
            drop_before,
        } = Writer::start(STDOUT)?;
        Ok(Self {
            feed: Some(feed),
            done,
            drop_before,
            fed: 0,
            output_end: 0,
            asked_to_end,
            give_up_at: None,
            given_up: false,
            grace: END_GRACE,
            poll: PollSet::new(),
        })
    }

    /// The descriptor that becomes readable when this process is asked to end.
    fn end_fd(&self) -> RawFd {
        self.asked_to_end.fd()
    }

    /// Whether this process has been asked to end. When the request is first seen
    /// here, the time the terminal has left starts, and the session's output still on
    /// its way to the terminal is dropped, which leaves what puts the terminal back
    /// behind no more than the writer is in the middle of writing.
    fn asked_to_end(&mut self) -> bool {
        if self.give_up_at.is_none() && self.asked_to_end.take() {
            self.give_up_at = Some(Instant::now() + self.grace);
            self.drop_before.store(self.output_end, Ordering::Relaxed);
        }
        self.give_up_at.is_some()
    }

    /// Show the session's output. Cut short when this process is asked to end while
    /// the terminal is behind.
    fn show(&mut self, bytes: &[u8]) -> Result<Written> {
        self.write(bytes, true)
    }

    /// Write what leaves the terminal as a shell expects it, or what whoever is at it
    /// is told. A request to end does not stop this: it starts the time the terminal
    /// has left. A terminal that is gone has nobody to read it, so a failed write is
    /// not an error.
    fn say(&mut self, bytes: &[u8]) {
        let _ = self.write(bytes, false);
    }

    /// Print a line for whoever is at the terminal, which is raw.
    fn notice(&mut self, line: &str) {
        self.say(line.as_bytes());
        self.say(b"\r\n");
    }

    /// Feed the writer bytes. The session's output is what a request to end cuts
    /// short and drops; anything else is fed for as long as the terminal has.
    fn write(&mut self, mut bytes: &[u8], output: bool) -> Result<Written> {
        let Some(feed) = self.feed.as_ref().map(AsRawFd::as_raw_fd) else {
            return Ok(Written::CutShort);
        };
        while !bytes.is_empty() {
            let sent = ffi::write_some(feed, bytes)?;
            bytes = bytes.get(sent..).unwrap_or_default();
            self.fed = self.fed.saturating_add(sent);
            if output {
                self.output_end = self.fed;
            }
            if sent > 0 {
                continue;
            }
            self.poll.clear();
            self.poll.add_writable(feed);
            match self.wait()? {
                Waited::AskedToEnd if output => return Ok(Written::CutShort),
                Waited::Woken | Waited::AskedToEnd => {}
                Waited::OutOfTime => return Ok(Written::CutShort),
            }
        }
        Ok(Written::All)
    }

    /// Feed the writer no more, and wait for it to have written what it was fed.
    fn finish(&mut self) {
        self.feed = None;
        loop {
            self.poll.clear();
            let done_slot = self.poll.add(self.done.as_raw_fd());
            match self.wait() {
                Ok(Waited::Woken | Waited::AskedToEnd) => {
                    if self.poll.readable(done_slot) {
                        return;
                    }
                }
                Ok(Waited::OutOfTime) | Err(_) => return,
            }
        }
    }

    /// Wait for what the caller put in the poll set. Until this process has been asked
    /// to end, the request is waited for with it, and the wait has no other end. After
    /// that the wait lasts no longer than the terminal has left.
    fn wait(&mut self) -> Result<Waited> {
        let Some(give_up_at) = self.give_up_at else {
            let end_slot = self.poll.add(self.asked_to_end.fd());
            self.poll.wait(None)?;
            if self.poll.readable(end_slot) && self.asked_to_end() {
                return Ok(Waited::AskedToEnd);
            }
            return Ok(Waited::Woken);
        };
        let left = give_up_at.saturating_duration_since(Instant::now());
        if left.is_zero() {
            self.given_up = true;
            return Ok(Waited::OutOfTime);
        }
        self.poll.wait(Some(left))?;
        Ok(Waited::Woken)
    }
}

/// Carry bytes between the terminal and the daemon until one side is done.
///
/// What is typed goes to the daemon as fast as the daemon takes it. While it takes
/// none, because the program in the session is not reading, no more is read from the
/// terminal: the rest waits there, and the session's output keeps being shown.
///
/// The terminal's detach report is not typing. It is answered by asking the daemon to
/// detach this session, behind what was typed before it, and from then on the
/// terminal is not read either: the daemon's answer ends the attach.
///
/// A request to end this process ends the relay too, which leaves its caller to put
/// the terminal back before the process goes. It is listened for in the relay's own
/// wait and in every wait for a terminal that is behind on the session's output.
fn relay(
    connection: &mut Connection,
    terminal: &mut Terminal,
    resized: &SignalWatch,
    name: &SessionName,
) -> Result<Leave> {
    let mut poll = PollSet::new();
    let mut typed = vec![0; READ_CHUNK];
    let mut input = Vec::new();
    let mut scan = DetachScan::default();
    // The terminal changed size and the daemon has not been told the new one.
    let mut resize_due = false;
    // The daemon has been asked to detach this session.
    let mut detaching = false;
    loop {
        poll.clear();
        let daemon_slot = poll.add(connection.fd());
        let resize_slot = poll.add(resized.fd());
        let end_slot = poll.add(terminal.end_fd());
        let stalled = connection.has_queued();
        if stalled {
            poll.add_writable(connection.fd());
        }
        // A terminal that is not read from is still watched for going away.
        let listening = !stalled && !detaching;
        let terminal_slot = if listening {
            poll.add(STDIN)
        } else {
            poll.add_hangup(STDIN)
        };
        poll.wait(None)?;

        // The daemon is heard first: when it says the attach is over, what was typed
        // or resized in the same moment has nowhere to go.
        if poll.readable(daemon_slot) {
            if !connection.fill().unwrap_or(false) {
                return Ok(Leave::Lost);
            }
            if let Some(leave) = deliver(connection, terminal)? {
                return Ok(leave);
            }
        }
        if poll.readable(end_slot) && terminal.asked_to_end() {
            return Ok(Leave::AskedToEnd);
        }
        if poll.readable(resize_slot) && resized.take() {
            resize_due = true;
        }
        if connection.flush_queued().is_err() {
            return last_words(connection, terminal);
        }
        // One size is sent however often it changed while the daemon was not taking any.
        if resize_due && !connection.has_queued() {
            let (cols, rows) = terminal_size();
            connection.queue(&ToServer::Resize { cols, rows });
            resize_due = false;
            if connection.flush_queued().is_err() {
                return last_words(connection, terminal);
            }
        }
        if !poll.readable(terminal_slot) {
            continue;
        }
        if !listening {
            // Watched for hanging up only, and it has.
            return Ok(Leave::Hangup);
        }
        if connection.has_queued() {
            continue;
        }
        match ffi::read_some(STDIN, &mut typed) {
            ffi::Read::Bytes(len) => {
                input.clear();
                detaching = scan.feed(typed.get(..len).unwrap_or_default(), &mut input);
                if !input.is_empty() {
                    connection.queue(&ToServer::Input(&input));
                }
                if detaching {
                    connection.queue(&ToServer::Detach {
                        name: name.as_str(),
                    });
                }
                if connection.flush_queued().is_err() {
                    return last_words(connection, terminal);
                }
            }
            ffi::Read::WouldBlock => {}
            ffi::Read::Eof | ffi::Read::Err(_) => return Ok(Leave::Hangup),
        }
    }
}

/// Act on every message already read from the daemon. Some when one of them ends the
/// attach.
fn deliver(connection: &mut Connection, terminal: &mut Terminal) -> Result<Option<Leave>> {
    while let Some(message) = connection.buffered()? {
        match message {
            ToClient::Output(bytes) => match terminal.show(bytes) {
                Ok(Written::All) => {}
                Ok(Written::CutShort) => return Ok(Some(Leave::AskedToEnd)),
                Err(_) => return Ok(Some(Leave::Hangup)),
            },
            ToClient::Ended => return Ok(Some(Leave::Ended)),
            ToClient::Detached(reason) => return Ok(Some(Leave::Detached(reason))),
            ToClient::Refused(why) => return Err(Error::msg(why)),
            ToClient::Welcome { .. } | ToClient::Sessions(_) | ToClient::Done => {}
        }
    }
    Ok(None)
}

/// How the attach ended, once the daemon has stopped taking what this client sends.
/// The daemon closes a connection right after saying why, so the reason is in what it
/// sent before: the session's last output and the message that ends the attach. Only a
/// daemon that closed without one went away.
fn last_words(connection: &mut Connection, terminal: &mut Terminal) -> Result<Leave> {
    // Each read waits for what the daemon sent or for the end of the connection.
    let _ = connection.stream.set_nonblocking(false);
    loop {
        if let Some(leave) = deliver(connection, terminal)? {
            return Ok(leave);
        }
        if !connection.fill().unwrap_or(false) {
            return Ok(Leave::Lost);
        }
    }
}

/// The terminal's size as (cols, rows), or the fallback when it reports none.
fn terminal_size() -> (u16, u16) {
    match crate::tty::size(STDIN) {
        Ok((cols, rows)) if cols > 0 && rows > 0 => (cols, rows),
        _ => FALLBACK_SIZE,
    }
}

/// Print the sessions that exist, one per line.
pub(super) fn list(dir: &StateDir) -> Result<ExitCode> {
    // No daemon means no sessions; listing does not start one.
    let Some(mut connection) = Connection::open(dir)? else {
        return Ok(ExitCode::SUCCESS);
    };
    connection.send(&ToServer::List)?;
    let sessions = match connection.receive()? {
        Some(ToClient::Sessions(sessions)) => sessions,
        Some(ToClient::Refused(why)) => return Err(Error::msg(why)),
        Some(other) => return Err(Error::msg(format!("the server answered with {other:?}"))),
        None => return Err(Error::msg("the server closed the connection")),
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let mut out = String::new();
    for session in &sessions {
        out.push_str(&describe(session, now));
        out.push('\n');
    }
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(out.as_bytes())?;
    stdout.flush()?;
    Ok(ExitCode::SUCCESS)
}

/// One session as a line of a listing: its name, size, whether a client shows it, how
/// long it has run, and what is in its foreground.
fn describe(session: &SessionInfo, now: u64) -> String {
    let state = if session.attached {
        "attached"
    } else {
        "detached"
    };
    let mut line = format!(
        "{}\t{}x{}\t{state}\t{}",
        session.name,
        session.cols,
        session.rows,
        age(now.saturating_sub(session.started)),
    );
    for detail in [&session.program, &session.title] {
        if !detail.is_empty() {
            line.push('\t');
            // A title is whatever a program set; nothing in it may reach the terminal
            // as more than text.
            line.extend(detail.chars().filter(|c| !c.is_control()));
        }
    }
    line
}

/// A duration in seconds as its largest whole unit.
fn age(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds}s"),
        60..3600 => format!("{}m", seconds / 60),
        3600..86_400 => format!("{}h", seconds / 3600),
        _ => format!("{}d", seconds / 86_400),
    }
}

/// Detach whichever client shows session name.
pub(super) fn detach(dir: &StateDir, name: &SessionName) -> Result<ExitCode> {
    request(
        dir,
        &ToServer::Detach {
            name: name.as_str(),
        },
    )
}

/// End session name.
pub(super) fn kill(dir: &StateDir, name: &SessionName) -> Result<ExitCode> {
    request(
        dir,
        &ToServer::Kill {
            name: name.as_str(),
        },
    )
}

fn request(dir: &StateDir, message: &ToServer<'_>) -> Result<ExitCode> {
    let Some(mut connection) = Connection::open(dir)? else {
        return Err(Error::msg("no server is running, so there are no sessions"));
    };
    connection.request(message)?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Sender, channel};
    use std::thread::JoinHandle;

    use crate::server::client::*;

    /// Feed reads one after the other. What was passed on as input, and whether the
    /// report was found.
    fn scanned(reads: &[&[u8]]) -> (Vec<u8>, bool) {
        let mut scan = DetachScan::default();
        let mut input = Vec::new();
        let found = reads.iter().any(|read| scan.feed(read, &mut input));
        (input, found)
    }

    #[test]
    fn the_detach_report_is_found_and_taken_out_of_what_is_typed() {
        assert_eq!(scanned(&[DETACH_REPORT]), (Vec::new(), true));

        // What was typed before it is still for the session, and what came after it
        // is not.
        let typed = [b"make\r".as_slice(), DETACH_REPORT, b"ls\r"].concat();
        assert_eq!(scanned(&[&typed]), (b"make\r".to_vec(), true));

        // Nothing else is touched, however much it looks like the report: this is the
        // terminal answering whether the mode is set.
        let answer = b"\x1b[?4307;1$y";
        assert_eq!(
            scanned(&[b"ab", answer, b"cd"]),
            ([b"ab".as_slice(), answer, b"cd"].concat(), false)
        );
    }

    #[test]
    fn a_report_cut_by_the_end_of_a_read_is_found_from_its_third_byte() {
        for cut in 1..DETACH_REPORT.len() {
            let (head, tail) = DETACH_REPORT.split_at(cut);
            let mut scan = DetachScan::default();
            let mut input = Vec::new();
            let found = scan.feed(head, &mut input);
            assert!(!found, "cut at {cut}");
            if cut < HELD_MIN {
                // Escape, or Alt+[: a key that is passed on at once, so the rest is
                // not seen as the end of a report.
                assert_eq!(input, head, "cut at {cut}");
                assert!(!scan.feed(tail, &mut input), "cut at {cut}");
                assert_eq!(input, DETACH_REPORT, "cut at {cut}");
            } else {
                assert!(input.is_empty(), "cut at {cut}: nothing passed on yet");
                assert!(scan.feed(tail, &mut input), "cut at {cut}");
                assert!(input.is_empty(), "cut at {cut}");
            }
        }
    }

    #[test]
    fn what_only_starts_like_a_report_is_passed_on_whole_and_in_order() {
        // Every split of a near miss, and of a report missing its last byte followed
        // by something else, comes out as it went in.
        let near_miss: &[u8] = b"x\x1b[?4307;1$y\x1b[?43\x1b[?4307;2n";
        for cut in 0..=near_miss.len() {
            let (head, tail) = near_miss.split_at(cut);
            assert_eq!(
                scanned(&[head, tail]),
                (near_miss.to_vec(), false),
                "cut at {cut}"
            );
        }
        // Held bytes go out ahead of what the next read brought, one byte at a time
        // too.
        let reads: Vec<&[u8]> = near_miss.chunks(1).collect();
        assert_eq!(scanned(&reads), (near_miss.to_vec(), false));
    }

    #[test]
    fn the_terminal_and_the_server_mean_the_same_bytes() {
        use crate::grid::Screen;
        use crate::server::session::DETACH_KEY_ON;
        use crate::vt::Parser;

        // What the server sets is the mode the terminal reports under, what the
        // terminal reports is what the client looks for, and leaving resets the mode.
        let mut parser = Parser::new();
        let mut screen = Screen::new(20, 4);
        parser.advance_bytes(&mut screen, DETACH_KEY_ON);
        screen.report_detach();
        assert_eq!(scanned(&[screen.responses()]), (Vec::new(), true));
        screen.clear_responses();

        parser.advance_bytes(&mut screen, LEAVE);
        assert!(!screen.detach_reports());
    }

    #[test]
    fn leaving_resets_the_keyboard_protocol_of_both_screens() {
        use crate::grid::Screen;
        use crate::input::KittyFlags;
        use crate::vt::Parser;

        // The attach ends under a program on the alternate screen that asked for the
        // keyboard protocol, in a shell that had asked for it too.
        let mut parser = Parser::new();
        let mut screen = Screen::new(20, 4);
        parser.advance_bytes(&mut screen, b"\x1b[>1u\x1b[?1049h\x1b[>3u");
        parser.advance_bytes(&mut screen, LEAVE);
        assert!(!screen.is_alt());
        assert_eq!(screen.kitty_flags(), KittyFlags::NONE);
        // The next full-screen program finds a keyboard nobody has spoken for.
        parser.advance_bytes(&mut screen, b"\x1b[?1049h");
        assert_eq!(screen.kitty_flags(), KittyFlags::NONE);
    }

    #[test]
    fn leaving_from_the_primary_screen_only_starts_a_new_line() {
        use crate::grid::Screen;
        use crate::vt::Parser;

        let mut parser = Parser::new();
        let mut screen = Screen::new(20, 4);
        parser.advance_bytes(&mut screen, b"one\r\ntwo");
        parser.advance_bytes(&mut screen, LEAVE);
        // What the shell had printed stays, and the notice goes on the line below it.
        assert!(!screen.is_alt());
        assert_eq!(screen.cursor(), (2, 0));
        assert_eq!(screen.row_string(0).trim_end(), "one");
        assert_eq!(screen.row_string(1).trim_end(), "two");
    }

    #[test]
    fn a_listing_line_names_what_runs_and_drops_control_characters() {
        let session = SessionInfo {
            name: "main".to_string(),
            cols: 120,
            rows: 40,
            attached: true,
            started: 1000,
            program: "vim".to_string(),
            title: "notes\x1b[31m\x07".to_string(),
        };
        assert_eq!(
            describe(&session, 1000 + 2 * 3600 + 5),
            "main\t120x40\tattached\t2h\tvim\tnotes[31m"
        );
        let idle = SessionInfo {
            attached: false,
            program: String::new(),
            title: String::new(),
            ..session
        };
        assert_eq!(describe(&idle, 1030), "main\t120x40\tdetached\t30s");
    }

    #[test]
    fn an_age_is_its_largest_whole_unit() {
        assert_eq!(age(0), "0s");
        assert_eq!(age(59), "59s");
        assert_eq!(age(60), "1m");
        assert_eq!(age(3599), "59m");
        assert_eq!(age(3600), "1h");
        assert_eq!(age(86_399), "23h");
        assert_eq!(age(86_400), "1d");
        assert_eq!(age(10 * 86_400), "10d");
    }

    /// A terminal whose writer is the test: what it is fed arrives at the first
    /// descriptor returned, and the second is let go of when all of it has been read.
    fn fed_terminal(grace: Duration) -> (Terminal, OwnedFd, OwnedFd) {
        let (fed, feed) = ffi::pipe().expect("pipe");
        ffi::set_nonblocking(feed.as_raw_fd()).expect("nonblocking");
        let (done, finished) = ffi::pipe().expect("pipe");
        let terminal = Terminal {
            feed: Some(feed),
            done,
            drop_before: Arc::new(AtomicUsize::new(0)),
            fed: 0,
            output_end: 0,
            asked_to_end: SignalWatch::asked_to_end().expect("signalfd"),
            give_up_at: None,
            given_up: false,
            grace,
            poll: PollSet::new(),
        };
        (terminal, fed, finished)
    }

    /// Stand in for the writer: read what is fed to its end, then say so. It starts
    /// once told to, or after a while untold, so that a wait that should have ended
    /// fails its test and does not hang it.
    fn writer(fed: OwnedFd, finished: OwnedFd) -> (Sender<()>, JoinHandle<Vec<u8>>) {
        let (go, told) = channel();
        let reading = std::thread::spawn(move || {
            let _ = told.recv_timeout(Duration::from_secs(5));
            let mut received = Vec::new();
            std::fs::File::from(fed)
                .read_to_end(&mut received)
                .expect("read");
            drop(finished);
            received
        });
        (go, reading)
    }

    /// Ask this process to end, as kill does. The request is raised at this thread,
    /// where the terminal's watch has it blocked.
    fn ask_to_end() {
        unsafe extern "C" {
            fn raise(sig: core::ffi::c_int) -> core::ffi::c_int;
        }
        // SAFETY: raise takes a signal number and touches no memory.
        assert_eq!(unsafe { raise(15) }, 0);
    }

    #[test]
    fn a_write_waits_for_a_terminal_that_is_behind_and_gets_everything_through() {
        // More than the feed holds: the write waits for the writer, and a full feed is
        // neither an error nor a reason to give up.
        let (mut terminal, fed, finished) = fed_terminal(END_GRACE);
        let (go, reading) = writer(fed, finished);
        go.send(()).expect("the writer");
        let sent: Vec<u8> = (0..300_000u32).map(|i| i as u8).collect();
        assert!(matches!(terminal.show(&sent), Ok(Written::All)));
        // Finishing waits for the writer to have it all.
        terminal.finish();
        let mut poll = PollSet::new();
        let done = poll.add(terminal.done.as_raw_fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(poll.readable(done), "the writer had not finished");
        assert_eq!(reading.join().expect("the writer"), sent);
    }

    #[test]
    fn a_request_to_end_cuts_short_what_the_terminal_is_not_taking() {
        // Time enough for what is said after the request to get through.
        let (mut terminal, fed, finished) = fed_terminal(Duration::from_secs(60));
        let (go, reading) = writer(fed, finished);
        ask_to_end();
        let flood = vec![b'y'; 300_000];
        let shown = terminal.show(&flood);
        // Read before anything is checked: a watch that ends with the request unread
        // hands it back to the process, which it would end.
        let asked = terminal.asked_to_end();
        assert!(matches!(shown, Ok(Written::CutShort)));
        assert!(asked);

        // The terminal reads on, and is told what there is left to tell it.
        go.send(()).expect("the writer");
        terminal.say(b"<leave>");
        terminal.notice("[bye]");
        terminal.finish();
        let received = reading.join().expect("the writer");
        assert!(received.len() < flood.len());
        assert!(received.ends_with(b"<leave>[bye]\r\n"));
        // The writer is told to drop the output it was fed, and none of what was said.
        let dropped = terminal.drop_before.load(Ordering::Relaxed);
        assert_eq!(dropped, received.len() - b"<leave>[bye]\r\n".len());
        assert!(!terminal.given_up);
    }

    #[test]
    fn a_request_to_end_does_not_stop_or_drop_what_puts_the_terminal_back() {
        let (mut terminal, fed, finished) = fed_terminal(Duration::from_secs(60));
        let (go, reading) = writer(fed, finished);
        assert!(matches!(terminal.show(b"shown"), Ok(Written::All)));
        ask_to_end();
        let later = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            go.send(()).expect("the writer");
        });
        // More than the feed holds, so part of it is in when the rest has to wait, and
        // the request is there to be seen by that wait.
        let leave = vec![b'l'; 300_000];
        terminal.say(&leave);
        let asked = terminal.asked_to_end();
        terminal.finish();
        later.join().expect("the delay");
        assert!(asked);
        // Only the session's output is dropped, however much had been said by then.
        assert_eq!(terminal.drop_before.load(Ordering::Relaxed), b"shown".len());
        let received = reading.join().expect("the writer");
        assert_eq!(received.len(), b"shown".len() + leave.len());
        assert!(!terminal.given_up);
    }

    #[test]
    fn a_terminal_that_stays_behind_is_given_up_on() {
        let (mut terminal, fed, finished) = fed_terminal(Duration::from_millis(50));
        // Never told to read.
        let (_go, _reading) = writer(fed, finished);
        ask_to_end();
        let shown = terminal.show(&vec![b'y'; 300_000]);
        let asked = terminal.asked_to_end();
        assert!(matches!(shown, Ok(Written::CutShort)));
        assert!(asked);
        assert!(!terminal.given_up);

        let started = Instant::now();
        terminal.say(LEAVE);
        terminal.finish();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "waited past the time the terminal had left"
        );
        assert!(terminal.given_up);
    }
}
