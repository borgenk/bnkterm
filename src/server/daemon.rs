//! The daemon: the one process that owns every session and outlives the clients.
//!
//! A single thread waits on the listening socket, every client and every session's PTY,
//! and nothing it does blocks: a client that stops reading costs that client its output,
//! never a session its progress.
//!
//! ```text
//!   PTY ─▶ read ─┬─▶ the session's screen           always, so a replay is current
//!                └─▶ the attached client's queue    while the client is in step
//!
//!   queue full ─▶ drop the output not yet sent ─▶ queue drained ─▶ send a replay
//! ```
//!
//! A replay is the whole state, so a client that fell behind loses nothing by the drop:
//! it skips to the present. A shell's output is read whether or not anyone is attached,
//! so a program never stalls on a terminal that went away.
//!
//! A client is in step from a replay taken between two sequences of the shell's output.
//! From there its terminal and the session's screen read the same bytes from the same
//! state, and the terminal answers the program's queries. Until then, and for output
//! the terminal never sees, the session's own screen answers.

use std::collections::VecDeque;
use std::fs::TryLockError;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::pty::{PollSet, ReadOutcome, ZombieChild};
use crate::server::session::{Session, ShellSetup};
use crate::server::wire::{DetachReason, FrameReader, PAYLOAD_MAX, REVISION, ToClient, ToServer};
use crate::server::{SessionName, StateDir};

/// How long a daemon with no session waits for the attach that started it.
const STARTUP_GRACE: Duration = Duration::from_secs(10);

/// How long a client being let go may take none of its last frames before the
/// connection closes under it. A terminal that is slow keeps being sent them; one that
/// has stopped reading is not waited for.
const CLOSE_GRACE: Duration = Duration::from_secs(2);

/// How often a shell that was hung up on is checked for having exited.
const REAP_INTERVAL: Duration = Duration::from_millis(100);

/// How much session output may sit queued for a client that is not keeping up, before
/// the output is dropped in favor of a replay.
const CLIENT_QUEUE_MAX: usize = 4 * 1024 * 1024;

/// The size of one read, from a PTY or a client.
const READ_CHUNK: usize = 64 * 1024;

/// How many reads one source gets per turn of the loop, so a flood from one session
/// does not starve the others or the clients.
const READS_PER_TURN: usize = 16;

/// How much output is still read from a PTY after its shell exited. A background job
/// that kept the terminal can print forever; the session ends regardless.
const READS_AFTER_EXIT: usize = 64;

/// The most sessions and connections held at once.
const SESSIONS_MAX: usize = 64;
const CLIENTS_MAX: usize = 256;

/// Cancels a sequence a terminal may be in the middle of, sent ahead of a replay.
const CAN: u8 = 0x18;

/// Be the daemon for the sessions under dir until the last one ends. Returns at once
/// when another daemon already serves the directory.
pub(super) fn run(dir: &StateDir) -> Result<()> {
    dir.create()?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.lock())?;
    // Held until this process exits, however it exits.
    match lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(()),
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    // Sessions outlive the terminal the daemon was started from, and the directory it
    // was started in is not theirs to hold. Both are best-effort.
    let _ = crate::tty::leave_terminal();
    if let Some(home) = std::env::var_os("HOME") {
        let _ = std::env::set_current_dir(home);
    }
    // Whatever is at the socket's path belonged to a daemon that no longer holds the lock.
    let socket = dir.socket();
    match std::fs::remove_file(&socket) {
        Err(error) if error.kind() != ErrorKind::NotFound => return Err(error.into()),
        _ => {}
    }
    let listener = UnixListener::bind(&socket)?;
    listener.set_nonblocking(true)?;

    let mut daemon = Daemon {
        listener,
        clients: Vec::new(),
        sessions: Vec::new(),
        zombies: Vec::new(),
        shell: ShellSetup::from_environment(dir.path()),
        next_client: 0,
        started: Instant::now(),
        had_session: false,
        chunk: vec![0; READ_CHUNK],
        replay: Vec::new(),
        replies: Vec::new(),
    };
    let mut poll = PollSet::new();
    let result = loop {
        if daemon.is_done() {
            break Ok(());
        }
        if let Err(error) = daemon.turn(&mut poll) {
            break Err(error);
        }
    };
    let _ = std::fs::remove_file(&socket);
    result
}

/// Queue the bytes that make client's terminal show session as it is now, wherever
/// the terminal was left: mid-sequence if output was dropped, or showing something else.
fn send_replay(client: &mut Client, session: &Session, scratch: &mut Vec<u8>) {
    scratch.clear();
    scratch.push(CAN);
    session.write_replay(scratch);
    for part in scratch.chunks(PAYLOAD_MAX) {
        client.send(&ToClient::Output(part));
    }
}

/// How much of the startup grace a daemon that has run for elapsed still has to wait
/// out. None once a session has existed or the grace has run out.
fn startup_left(had_session: bool, elapsed: Duration) -> Option<Duration> {
    if had_session {
        return None;
    }
    Some(STARTUP_GRACE.saturating_sub(elapsed)).filter(|left| !left.is_zero())
}

/// Whether client's session holds all the input it takes for now. Such a client is
/// not read from until the shell has caught up, so what is typed waits in the client's
/// socket, and from there in the terminal it is typed at, and none of it is lost.
fn holds_back(sessions: &[Session], client: &Client) -> bool {
    client
        .session()
        .and_then(|name| sessions.iter().find(|session| session.name() == name))
        .is_some_and(Session::input_full)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ClientId(u64);

struct Client {
    id: ClientId,
    stream: UnixStream,
    reader: FrameReader,
    queue: SendQueue,
    /// Whether the hello has been exchanged. Nothing else is taken before it.
    greeted: bool,
    /// The session this client shows, and how its terminal stands against it.
    showing: Option<Showing>,
    /// Set once the client is being let go: the connection closes when its queue has
    /// drained or at this time, whichever is first. Moved back whenever the client
    /// takes more of the queue.
    close_by: Option<Instant>,
    /// Where the connection's hangup shows in the current wait, for a client that is
    /// not being read from.
    hangup_slot: Option<usize>,
    /// The connection failed or the peer closed it.
    gone: bool,
}

struct Showing {
    session: SessionName,
    step: Step,
}

/// How a client's terminal stands against the session it shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    /// In step: the session's output is relayed as it is printed.
    In,
    /// Out of step, having just attached or had output dropped. A replay goes out once
    /// the client's queue has drained, and output is not relayed until then.
    Owed,
    /// Sent a replay while the shell was partway through printing a sequence. The
    /// terminal shows the session, but the rest of that sequence completes nothing it
    /// has seen the start of, so output stays unrelayed and another replay follows
    /// once the sequence has ended.
    Interim,
}

impl Client {
    fn new(id: ClientId, stream: UnixStream) -> Self {
        Self {
            id,
            stream,
            reader: FrameReader::default(),
            queue: SendQueue::default(),
            greeted: false,
            showing: None,
            close_by: None,
            hangup_slot: None,
            gone: false,
        }
    }

    fn session(&self) -> Option<&SessionName> {
        self.showing.as_ref().map(|showing| &showing.session)
    }

    fn shows(&self, name: &SessionName) -> bool {
        self.session() == Some(name)
    }

    /// Whether the session's output is being relayed to this client as it is printed.
    fn follows(&self) -> bool {
        let in_step = matches!(self.showing, Some(Showing { step: Step::In, .. }));
        in_step && self.close_by.is_none() && !self.gone
    }

    fn send(&mut self, message: &ToClient<'_>) {
        let mut frame = Vec::new();
        message.encode(&mut frame);
        self.queue.push(frame);
    }

    /// Queue a chunk of the session's output, or fall behind: when the queue is full the
    /// output not yet sent is dropped and a replay is owed in its place.
    ///
    /// replies holds what the session's own screen answers to the queries in output.
    /// They are kept with the output while the terminal is to see it and answer, and
    /// are left in replies, for the caller to send, when it is not: with a client that
    /// is not in step, and together with those of the output dropped here.
    fn relay(&mut self, output: &[u8], replies: &mut Vec<u8>) {
        if !self.follows() {
            return;
        }
        if self.queue.output_bytes + output.len() > CLIENT_QUEUE_MAX {
            let mut unanswered = self.queue.drop_unsent_output();
            unanswered.extend_from_slice(replies);
            *replies = unanswered;
            if let Some(showing) = self.showing.as_mut() {
                showing.step = Step::Owed;
            }
            return;
        }
        let mut frame = Vec::with_capacity(output.len() + 8);
        ToClient::Output(output).encode(&mut frame);
        self.queue.push_output(frame, std::mem::take(replies));
    }

    /// Send a last message, behind whatever is queued already, and close once it is out.
    ///
    /// Returns the session's own replies to the queries in the output still queued.
    /// The client may yet be shown that output, but nothing it sends from here on is
    /// taken, so whatever its terminal answers, these are the answers the program gets.
    fn let_go(&mut self, message: &ToClient<'_>) -> Vec<u8> {
        let unanswered = self.queue.take_replies();
        self.send(message);
        self.showing = None;
        self.close_by = Some(Instant::now() + CLOSE_GRACE);
        unanswered
    }
}

/// Frames waiting for a client's socket to take them.
#[derive(Default)]
struct SendQueue {
    frames: VecDeque<QueuedFrame>,
    /// How much of the front frame has been written.
    written: usize,
    /// The bytes of session output queued, which is the part that may be dropped.
    output_bytes: usize,
}

struct QueuedFrame {
    bytes: Vec<u8>,
    /// Session output, which a replay can stand in for. Replies and replays are not.
    output: bool,
    /// What the session's own screen answers to the queries in this output. The
    /// client's terminal answers them when it is shown the frame; these are for when
    /// it never is.
    replies: Vec<u8>,
}

impl SendQueue {
    fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Queue a frame that is always sent.
    fn push(&mut self, bytes: Vec<u8>) {
        self.frames.push_back(QueuedFrame {
            bytes,
            output: false,
            replies: Vec::new(),
        });
    }

    /// Queue a frame of session output, with the session's own replies to it.
    fn push_output(&mut self, bytes: Vec<u8>, replies: Vec<u8>) {
        self.output_bytes += bytes.len();
        self.frames.push_back(QueuedFrame {
            bytes,
            output: true,
            replies,
        });
    }

    /// Drop every output frame no byte of which has been written, and return the
    /// replies that went with them, oldest first. One partly written stays, since the
    /// client is owed the rest of it to stay in step.
    fn drop_unsent_output(&mut self) -> Vec<u8> {
        let partly_written = self.written > 0;
        let mut unanswered = Vec::new();
        let mut index = 0;
        self.frames.retain(|frame| {
            let keep = !frame.output || (index == 0 && partly_written);
            if !keep {
                unanswered.extend_from_slice(&frame.replies);
            }
            index += 1;
            keep
        });
        self.output_bytes = self
            .frames
            .iter()
            .filter(|frame| frame.output)
            .map(|frame| frame.bytes.len())
            .sum();
        unanswered
    }

    /// Take the replies out of every queued frame, oldest first. The frames stay, to be
    /// sent with no reply left to hand back.
    fn take_replies(&mut self) -> Vec<u8> {
        let mut unanswered = Vec::new();
        for frame in &mut self.frames {
            unanswered.append(&mut frame.replies);
        }
        unanswered
    }

    /// Write as much as stream takes without blocking, and return how much that was.
    fn flush(&mut self, mut stream: &UnixStream) -> std::io::Result<usize> {
        let mut taken = 0;
        while let Some(frame) = self.frames.front() {
            let pending = frame.bytes.get(self.written..).unwrap_or_default();
            if pending.is_empty() {
                if frame.output {
                    self.output_bytes = self.output_bytes.saturating_sub(frame.bytes.len());
                }
                self.frames.pop_front();
                self.written = 0;
                continue;
            }
            match stream.write(pending) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(sent) => {
                    self.written += sent;
                    taken += sent;
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(taken)
    }
}

struct Daemon {
    listener: UnixListener,
    clients: Vec<Client>,
    sessions: Vec<Session>,
    /// Shells that were hung up on and have not been reaped yet.
    zombies: Vec<ZombieChild>,
    shell: ShellSetup,
    next_client: u64,
    started: Instant,
    /// Whether a session has ever existed. Before the first, the daemon waits for the
    /// attach that started it; after the last, it is done.
    had_session: bool,
    /// The buffer every read lands in.
    chunk: Vec<u8>,
    /// The buffer a replay is written into before it is cut into frames.
    replay: Vec<u8>,
    /// The buffer a session's replies to one read of its output pass through.
    replies: Vec<u8>,
}

impl Daemon {
    fn is_done(&self) -> bool {
        self.sessions.is_empty()
            && self.clients.is_empty()
            && (self.had_session || self.started.elapsed() >= STARTUP_GRACE)
    }

    /// Wait for something to do, and do it.
    fn turn(&mut self, poll: &mut PollSet) -> Result<()> {
        poll.clear();
        let listener_slot = poll.add(self.listener.as_raw_fd());
        for client in &mut self.clients {
            // A client that is not read from is still watched for having gone.
            client.hangup_slot = None;
            if holds_back(&self.sessions, client) {
                client.hangup_slot = Some(poll.add_hangup(client.stream.as_raw_fd()));
            } else {
                poll.add(client.stream.as_raw_fd());
            }
            if !client.queue.is_empty() {
                poll.add_writable(client.stream.as_raw_fd());
            }
        }
        for session in &mut self.sessions {
            session.watch(poll);
        }
        poll.wait(self.wait_limit())?;

        if poll.readable(listener_slot) {
            self.accept();
        }
        for client in &mut self.clients {
            if client.hangup_slot.is_some_and(|slot| poll.readable(slot)) {
                client.gone = true;
            }
        }
        self.read_clients();
        let ended = self.pump_sessions(poll);
        self.flush();
        for name in ended {
            self.end_session(&name);
        }
        self.sweep();
        Ok(())
    }

    /// The longest the next wait may last: until a client's close is due, a hung-up
    /// shell is due another reap, or the startup grace runs out. Once the grace has
    /// run out it limits nothing: a daemon still up then is waiting on a connection.
    fn wait_limit(&self) -> Option<Duration> {
        let now = Instant::now();
        let closes = self
            .clients
            .iter()
            .filter_map(|client| client.close_by)
            .map(|at| at.saturating_duration_since(now));
        let reap = (!self.zombies.is_empty()).then_some(REAP_INTERVAL);
        let startup = startup_left(self.had_session, self.started.elapsed());
        closes.chain(reap).chain(startup).min()
    }

    fn accept(&mut self) {
        // Until the listener would block. An error other than that is one connection's,
        // and the next turn accepts the rest.
        while let Ok((stream, _)) = self.listener.accept() {
            if self.clients.len() >= CLIENTS_MAX || stream.set_nonblocking(true).is_err() {
                continue;
            }
            self.clients
                .push(Client::new(ClientId(self.next_client), stream));
            self.next_client += 1;
        }
    }

    fn read_clients(&mut self) {
        let ids: Vec<ClientId> = self.clients.iter().map(|client| client.id).collect();
        for id in ids {
            for _ in 0..READS_PER_TURN {
                let Some(mut stream) = self
                    .clients
                    .iter()
                    .find(|client| client.id == id && !client.gone)
                    .filter(|client| !holds_back(&self.sessions, client))
                    .map(|client| &client.stream)
                else {
                    break;
                };
                match stream.read(&mut self.chunk) {
                    Ok(0) => {
                        self.client_gone(id);
                        break;
                    }
                    Ok(len) => self.receive(id, len),
                    Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                    Err(error) if error.kind() == ErrorKind::Interrupted => {}
                    Err(_) => {
                        self.client_gone(id);
                        break;
                    }
                }
            }
        }
    }

    /// Take the first len bytes of the read buffer as bytes from client id, and act
    /// on every frame they complete.
    fn receive(&mut self, id: ClientId, len: usize) {
        let Some(client) = self.clients.iter_mut().find(|client| client.id == id) else {
            return;
        };
        // The reader is taken out while its frames are handled, since handling one
        // borrows the whole daemon.
        let mut reader = std::mem::take(&mut client.reader);
        reader.push(self.chunk.get(..len).unwrap_or_default());
        loop {
            let message = match reader.next_frame() {
                Ok(Some((kind, payload))) => ToServer::decode(kind, payload),
                Ok(None) => break,
                Err(error) => Err(error),
            };
            match message {
                Ok(message) => self.handle(id, message),
                Err(error) => {
                    // Out of step with the client; nothing after this can be trusted.
                    self.refuse(id, &error.to_string());
                    self.close(id);
                    break;
                }
            }
        }
        if let Some(client) = self.client_mut(id) {
            client.reader = reader;
        }
    }

    fn handle(&mut self, id: ClientId, message: ToServer<'_>) {
        let Some(client) = self.client_mut(id) else {
            return;
        };
        if client.close_by.is_some() {
            return;
        }
        if let ToServer::Hello { revision } = message {
            client.greeted = revision == REVISION;
            client.send(&ToClient::Welcome {
                revision: REVISION,
                pid: std::process::id(),
            });
            // The client reads the mismatch out of the welcome and says so itself.
            if revision != REVISION {
                self.close(id);
            }
            return;
        }
        if !client.greeted {
            self.refuse(id, "the first frame was not a hello");
            self.close(id);
            return;
        }
        match message {
            ToServer::Hello { .. } => {}
            ToServer::Attach { name, cols, rows } => {
                if let Err(error) = self.attach(id, name, cols, rows) {
                    self.refuse(id, &error.to_string());
                    self.close(id);
                }
            }
            ToServer::Input(bytes) => {
                if let Some(session) = self.session_of(id) {
                    session.queue_input(bytes);
                }
            }
            ToServer::Resize { cols, rows } => {
                if let Some(session) = self.session_of(id) {
                    session.resize(cols, rows);
                }
            }
            ToServer::List => {
                let sessions = self
                    .sessions
                    .iter()
                    .map(|session| session.info(self.shows(session.name()).is_some()))
                    .collect();
                self.reply(id, &ToClient::Sessions(sessions));
            }
            ToServer::Kill { name } => match self.named(name) {
                Ok(name) => {
                    self.end_session(&name);
                    self.reply(id, &ToClient::Done);
                }
                Err(error) => self.refuse(id, &error.to_string()),
            },
            ToServer::Detach { name } => match self.named(name) {
                Ok(name) => {
                    self.detach(&name, DetachReason::Requested);
                    self.reply(id, &ToClient::Done);
                }
                Err(error) => self.refuse(id, &error.to_string()),
            },
        }
    }

    /// Show session name to client id, starting the session if it does not exist
    /// and taking it from whichever client shows it now.
    fn attach(&mut self, id: ClientId, name: &str, cols: u16, rows: u16) -> Result<()> {
        let name = SessionName::parse(name)?;
        if self
            .client_mut(id)
            .is_some_and(|client| client.showing.is_some())
        {
            return Err(Error::msg("this connection already shows a session"));
        }
        self.detach(&name, DetachReason::TakenOver);
        match self
            .sessions
            .iter_mut()
            .find(|session| session.name() == &name)
        {
            Some(session) => session.client_arrived(cols, rows),
            None => {
                if self.sessions.len() >= SESSIONS_MAX {
                    return Err(Error::msg(format!(
                        "{SESSIONS_MAX} sessions exist already; end one first"
                    )));
                }
                let session = Session::start(name.clone(), cols, rows, &self.shell)
                    .map_err(|error| Error::msg(format!("the shell did not start: {error}")))?;
                self.sessions.push(session);
                self.had_session = true;
            }
        }
        if let Some(client) = self.client_mut(id) {
            client.showing = Some(Showing {
                session: name,
                step: Step::Owed,
            });
        }
        Ok(())
    }

    /// Let go of whichever client shows session name, which lives on.
    fn detach(&mut self, name: &SessionName, reason: DetachReason) {
        let Some(id) = self.shows(name) else {
            return;
        };
        let unanswered = self
            .client_mut(id)
            .map(|client| client.let_go(&ToClient::Detached(reason)))
            .unwrap_or_default();
        if let Some(session) = self.sessions.iter_mut().find(|s| s.name() == name) {
            session.queue_replies(&unanswered);
            session.client_left();
        }
    }

    /// End session name: tell the client showing it, hang up on its shell, and keep
    /// what is left of the shell to reap.
    fn end_session(&mut self, name: &SessionName) {
        let Some(index) = self.sessions.iter().position(|s| s.name() == name) else {
            return;
        };
        let session = self.sessions.remove(index);
        if let Some(client) = self.clients.iter_mut().find(|client| client.shows(name)) {
            // A terminal that is not in step is shown where the session ended up.
            if !client.follows() {
                send_replay(client, &session, &mut self.replay);
            }
            // The program that asked is gone with the session, so the replies are
            // nobody's.
            drop(client.let_go(&ToClient::Ended));
        }
        self.zombies.push(session.end());
    }

    /// Read each session's output onto its screen and into the queue of the client
    /// showing it. Returns the sessions that ended.
    fn pump_sessions(&mut self, poll: &PollSet) -> Vec<SessionName> {
        let Daemon {
            sessions,
            clients,
            chunk,
            replies,
            ..
        } = self;
        let mut ended = Vec::new();
        for session in sessions.iter_mut() {
            let exited = session.exited(poll);
            let mut client = clients
                .iter_mut()
                .find(|client| client.shows(session.name()));
            // What a shell printed before it exited is still read, to a limit.
            let reads = if exited {
                READS_AFTER_EXIT
            } else {
                READS_PER_TURN
            };
            let mut closed = false;
            for _ in 0..reads {
                match session.read(chunk) {
                    Ok(ReadOutcome::Data(len)) => {
                        let output = chunk.get(..len).unwrap_or_default();
                        session.absorb(output, replies);
                        // A terminal that is shown the output answers the queries in
                        // it, and what is left in replies is for the session to answer.
                        if let Some(client) = client.as_mut() {
                            client.relay(output, replies);
                        }
                        session.queue_replies(replies);
                        // Output that reset the terminal took the detach key with it.
                        if let Some(set) = session.keep_detach_key() {
                            replies.clear();
                            if let Some(client) = client.as_mut() {
                                client.relay(set, replies);
                            }
                            session.queue_replies(replies);
                        }
                    }
                    Ok(ReadOutcome::WouldBlock) => break,
                    Ok(ReadOutcome::Eof) | Err(_) => {
                        closed = true;
                        break;
                    }
                }
            }
            if exited || closed {
                ended.push(session.name().clone());
            }
        }
        ended
    }

    /// Write what is queued: input to the shells, frames to the clients, and a replay
    /// to each client that is out of step and has nothing else waiting.
    ///
    /// A replay taken between two sequences puts the client in step. One taken while
    /// the shell is partway through a sequence shows the session and no more, and the
    /// client stays out of step until a turn ends with that sequence finished.
    fn flush(&mut self) {
        let Daemon {
            sessions,
            clients,
            replay,
            ..
        } = self;
        for session in sessions.iter_mut() {
            // A shell that cannot be written to is on its way out, and the end of its
            // output is what ends the session.
            let _ = session.flush_input();
        }
        for client in clients.iter_mut().filter(|client| !client.gone) {
            loop {
                match client.queue.flush(&client.stream) {
                    Ok(0) => {}
                    // A client being let go that still takes its frames is slow, not
                    // gone, and is given until it stops taking them.
                    Ok(_) => {
                        if let Some(at) = client.close_by.as_mut() {
                            *at = Instant::now() + CLOSE_GRACE;
                        }
                    }
                    Err(_) => {
                        client.gone = true;
                        break;
                    }
                }
                if !client.queue.is_empty() {
                    break;
                }
                let Some(showing) = client.showing.as_mut() else {
                    break;
                };
                let Some(session) = sessions
                    .iter()
                    .find(|session| session.name() == &showing.session)
                else {
                    break;
                };
                let mid_sequence = session.mid_sequence();
                match showing.step {
                    Step::In => break,
                    Step::Interim if mid_sequence => break,
                    Step::Owed | Step::Interim => {}
                }
                showing.step = if mid_sequence {
                    Step::Interim
                } else {
                    Step::In
                };
                send_replay(client, session, replay);
            }
        }
        // A replay of a long history is large; the buffer does not keep that size.
        if replay.capacity() > 4 * READ_CHUNK {
            *replay = Vec::new();
        }
    }

    /// Drop the clients that are done, tell their sessions, and reap what can be.
    fn sweep(&mut self) {
        let now = Instant::now();
        let mut left = Vec::new();
        self.clients.retain_mut(|client| {
            let closed = client
                .close_by
                .is_some_and(|at| client.queue.is_empty() || at <= now);
            let done = client.gone || closed;
            if done && let Some(name) = client.session() {
                // Output still queued for a terminal that is gone is never shown, so
                // the queries in it are the session's to answer.
                left.push((name.clone(), client.queue.drop_unsent_output()));
            }
            !done
        });
        for (name, unanswered) in left {
            if let Some(session) = self.sessions.iter_mut().find(|s| s.name() == &name) {
                session.queue_replies(&unanswered);
                session.client_left();
            }
        }
        self.zombies.retain(|zombie| !zombie.try_reap());
    }

    fn client_mut(&mut self, id: ClientId) -> Option<&mut Client> {
        self.clients.iter_mut().find(|client| client.id == id)
    }

    fn client_gone(&mut self, id: ClientId) {
        if let Some(client) = self.client_mut(id) {
            client.gone = true;
        }
    }

    /// The client showing session name.
    fn shows(&self, name: &SessionName) -> Option<ClientId> {
        self.clients
            .iter()
            .find(|client| client.shows(name))
            .map(|client| client.id)
    }

    /// The session client id shows.
    fn session_of(&mut self, id: ClientId) -> Option<&mut Session> {
        let name = self
            .clients
            .iter()
            .find(|client| client.id == id)?
            .session()?;
        self.sessions
            .iter_mut()
            .find(|session| session.name() == name)
    }

    /// name as the name of a session that exists.
    fn named(&self, name: &str) -> Result<SessionName> {
        let name = SessionName::parse(name)?;
        if self.sessions.iter().any(|session| session.name() == &name) {
            Ok(name)
        } else {
            Err(Error::msg(format!("no session named {}", name.as_str())))
        }
    }

    fn reply(&mut self, id: ClientId, message: &ToClient<'_>) {
        if let Some(client) = self.client_mut(id) {
            client.send(message);
        }
    }

    fn refuse(&mut self, id: ClientId, why: &str) {
        self.reply(id, &ToClient::Refused(why));
    }

    /// Close client id's connection once what is queued for it is out.
    fn close(&mut self, id: ClientId) {
        if let Some(client) = self.client_mut(id) {
            client.close_by.get_or_insert(Instant::now() + CLOSE_GRACE);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::server::daemon::*;

    fn frame(len: usize, output: bool) -> (Vec<u8>, bool) {
        (vec![b'x'; len], output)
    }

    fn queue_of(frames: &[(Vec<u8>, bool)]) -> SendQueue {
        let mut queue = SendQueue::default();
        for (bytes, output) in frames {
            if *output {
                queue.push_output(bytes.clone(), Vec::new());
            } else {
                queue.push(bytes.clone());
            }
        }
        queue
    }

    fn lens(queue: &SendQueue) -> Vec<usize> {
        queue.frames.iter().map(|frame| frame.bytes.len()).collect()
    }

    #[test]
    fn the_startup_grace_bounds_a_wait_only_while_it_lasts() {
        let second = Duration::from_secs(1);
        assert_eq!(startup_left(false, second), Some(STARTUP_GRACE - second));
        // Past the grace there is nothing left to wait out. A zero here would make
        // every wait return at once for as long as a client stays connected.
        assert_eq!(startup_left(false, STARTUP_GRACE), None);
        assert_eq!(startup_left(false, STARTUP_GRACE + second), None);
        assert_eq!(startup_left(true, second), None);
    }

    #[test]
    fn dropping_output_keeps_replies_and_counts_what_is_left() {
        let mut queue = queue_of(&[frame(10, true), frame(3, false), frame(20, true)]);
        assert_eq!(queue.output_bytes, 30);
        queue.drop_unsent_output();
        assert_eq!(lens(&queue), [3]);
        assert_eq!(queue.output_bytes, 0);
    }

    #[test]
    fn an_output_frame_partly_written_is_finished() {
        // The client has the first half of the front frame; without the rest, every
        // frame after it would be read from the middle.
        let mut queue = queue_of(&[frame(10, true), frame(20, true), frame(3, false)]);
        queue.written = 4;
        queue.drop_unsent_output();
        assert_eq!(lens(&queue), [10, 3]);
        assert_eq!(queue.output_bytes, 10);
    }

    #[test]
    fn dropped_output_hands_back_the_replies_its_queries_are_owed() {
        // The terminal answers the queries in output it is shown. The first frame is
        // partly written, so it will be shown and its reply stays with it; the two
        // behind it never will be, and their replies come back oldest first.
        let mut queue = SendQueue::default();
        queue.push_output(vec![b'x'; 10], b"<first>".to_vec());
        queue.push_output(vec![b'x'; 10], b"<second>".to_vec());
        queue.push(vec![b'x'; 3]);
        queue.push_output(vec![b'x'; 10], b"<third>".to_vec());
        queue.written = 4;
        assert_eq!(queue.drop_unsent_output(), b"<second><third>");
        assert_eq!(lens(&queue), [10, 3]);
    }

    #[test]
    fn a_client_let_go_hands_back_the_replies_to_all_that_is_still_queued() {
        let (near, _far) = UnixStream::pair().expect("socketpair");
        let mut client = Client::new(ClientId(0), near);
        client.showing = Some(Showing {
            session: SessionName::parse("main").expect("a name"),
            step: Step::In,
        });
        for (output, reply) in [
            (b"one".as_slice(), b"<first>".as_slice()),
            (b"two", b"<second>"),
        ] {
            let mut replies = reply.to_vec();
            client.relay(output, &mut replies);
            assert!(replies.is_empty(), "kept for the terminal to answer");
        }
        // The socket has part of the first frame, so the terminal is shown it for sure.
        client.queue.written = 4;

        // What the terminal answers from here on is not taken, so every reply is the
        // session's to send, that frame's too.
        let unanswered = client.let_go(&ToClient::Detached(DetachReason::TakenOver));
        assert_eq!(unanswered, b"<first><second>");
        // The output is still sent, the last message behind it, and no reply is left
        // to be handed back a second time.
        assert_eq!(client.queue.frames.len(), 3);
        assert!(client.queue.drop_unsent_output().is_empty());
        assert!(client.showing.is_none() && client.close_by.is_some());
    }

    #[test]
    fn a_queue_flushes_through_a_socket_in_order_and_empties() {
        let (near, mut far) = UnixStream::pair().expect("socketpair");
        near.set_nonblocking(true).expect("nonblocking");
        let mut queue = SendQueue::default();
        queue.push_output(b"one ".to_vec(), Vec::new());
        queue.push(b"two ".to_vec());
        queue.push_output(b"three".to_vec(), Vec::new());
        queue.flush(&near).expect("flush");
        assert!(queue.is_empty());
        assert_eq!(queue.output_bytes, 0);
        drop(near);
        let mut received = String::new();
        far.read_to_string(&mut received).expect("read");
        assert_eq!(received, "one two three");
    }

    #[test]
    fn a_full_socket_leaves_the_rest_queued_without_blocking() {
        let (near, mut far) = UnixStream::pair().expect("socketpair");
        near.set_nonblocking(true).expect("nonblocking");
        let mut queue = SendQueue::default();
        // More than a socket buffer holds.
        for _ in 0..64 {
            queue.push_output(vec![b'x'; READ_CHUNK], Vec::new());
        }
        let total = queue.output_bytes;
        queue.flush(&near).expect("a full socket is not an error");
        assert!(!queue.is_empty());

        // The reader catches up and the remainder goes out whole.
        let reader = std::thread::spawn(move || {
            let mut received = Vec::new();
            far.read_to_end(&mut received).expect("read");
            received.len()
        });
        while !queue.is_empty() {
            queue.flush(&near).expect("flush");
            std::thread::yield_now();
        }
        drop(near);
        assert_eq!(reader.join().expect("reader"), total);
    }

    #[test]
    fn a_closed_peer_is_an_error() {
        let (near, far) = UnixStream::pair().expect("socketpair");
        near.set_nonblocking(true).expect("nonblocking");
        drop(far);
        let mut queue = SendQueue::default();
        queue.push_output(b"late".to_vec(), Vec::new());
        assert!(queue.flush(&near).is_err());
    }
}
