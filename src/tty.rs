//! The terminal this process runs in, for a program that relays it somewhere else: its
//! size, raw mode, a thread that writes to it, the signals that say its size changed or
//! that the program is to end, and leaving it behind.
//!
//! The far side of the pty module. There this process holds the master and a shell runs
//! on the slave; here this process is the one on a slave, and the terminal belongs to
//! whoever started it.

use core::ffi::{c_int, c_ulong};
use std::io::{ErrorKind, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{Error, Result};
use crate::platform::ffi;
use crate::pty::{
    PollSet, SIG_SETMASK, SigSet, TCSANOW, Termios, Winsize, errno_error, setsid, sigprocmask,
    tcgetattr, tcsetattr,
};

/// The ioctl that reads a terminal's winsize struct (Linux).
const TIOCGWINSZ: c_ulong = 0x5413;
/// The signal a terminal raises on its foreground job when its size changes.
const SIGWINCH: c_int = 28;
/// The signal that asks a process to end, which kill sends when it is named no other.
const SIGTERM: c_int = 15;
/// The sigprocmask operations that add to the mask and take away from it.
const SIG_BLOCK: c_int = 0;
const SIG_UNBLOCK: c_int = 1;
/// signalfd flags: reads never block, and the descriptor closes across exec.
const SFD_NONBLOCK: c_int = 0o4000;
const SFD_CLOEXEC: c_int = ffi::O_CLOEXEC;
/// The least a read of a signalfd takes: one signalfd_siginfo struct.
const SIGINFO_SIZE: usize = 128;
/// The most the writer takes from its pipe at a time, which is the most it is in the
/// middle of writing when it is told to drop the rest. With another program writing to
/// the same terminal, smaller chunks get the writer less of the terminal.
const WRITER_CHUNK: usize = 16 * 1024;

unsafe extern "C" {
    fn cfmakeraw(termios: *mut Termios);
    fn signalfd(fd: c_int, mask: *const SigSet, flags: c_int) -> c_int;
}

/// The size of the terminal on fd in cells, as (cols, rows).
pub fn size(fd: RawFd) -> Result<(u16, u16)> {
    let mut ws = Winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: TIOCGWINSZ writes one winsize struct through the pointer, and ws is a
    // live, correctly-typed local for the duration of the call.
    if unsafe { ffi::ioctl(fd, TIOCGWINSZ, &mut ws as *mut Winsize) } < 0 {
        return Err(errno_error("ioctl(TIOCGWINSZ)"));
    }
    Ok((ws.ws_col, ws.ws_row))
}

/// Raw mode on a terminal: every byte typed arrives as typed, unechoed, and every byte
/// written goes out untranslated. The settings found are put back on drop.
pub struct RawMode {
    fd: RawFd,
    saved: Termios,
}

impl RawMode {
    /// Put the terminal on fd in raw mode. fd must stay open for the life of the
    /// guard, which holds for the standard streams this is used on.
    pub fn enter(fd: RawFd) -> Result<Self> {
        // SAFETY: an all-zero Termios is a valid value of a plain-integer struct, and
        // tcgetattr fills the live local for fd.
        let mut saved: Termios = unsafe { core::mem::zeroed() };
        if unsafe { tcgetattr(fd, &mut saved) } != 0 {
            return Err(errno_error("tcgetattr"));
        }
        let mut raw = saved;
        // SAFETY: cfmakeraw edits the flag words of the live local and touches nothing
        // else; tcsetattr then reads it.
        unsafe { cfmakeraw(&mut raw) };
        if unsafe { tcsetattr(fd, TCSANOW, &raw) } != 0 {
            return Err(errno_error("tcsetattr"));
        }
        Ok(Self { fd, saved })
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        // Best-effort: a terminal that has gone away has no settings left to restore.
        // SAFETY: tcsetattr reads the live saved settings.
        unsafe { tcsetattr(self.fd, TCSANOW, &self.saved) };
    }
}

/// A thread that writes to a terminal what it is fed through a pipe.
///
/// A write to a terminal waits in the kernel for as long as the terminal takes nothing.
/// The thread does that waiting, so whoever feeds it can wait on other things at the
/// same time: no write to the pipe waits, and a full pipe says the terminal is behind.
/// What is fed reaches the terminal in order. What the thread still holds when the
/// process ends is lost with it.
///
/// The thread has every signal blocked from its start, so a signal this process reads
/// through a descriptor is never taken by it.
pub struct Writer {
    /// The pipe's write end. Closing it lets the thread finish.
    pub feed: OwnedFd,
    /// Reads as ended once the thread has written all it was fed, or can write to the
    /// terminal no more.
    pub done: OwnedFd,
    /// A count of bytes fed, from the first. The thread drops, unwritten, whatever it
    /// takes from the pipe that lies before this count. What it took earlier, at most
    /// one chunk, is still written.
    pub drop_before: Arc<AtomicUsize>,
}

impl Writer {
    /// Start writing to the terminal on fd, which must stay open for the life of the
    /// process, as the standard streams do.
    pub fn start(fd: RawFd) -> Result<Self> {
        let (fed, feed) = ffi::pipe()?;
        ffi::set_nonblocking(feed.as_raw_fd())?;
        let (done, finished) = ffi::pipe()?;
        let drop_before = Arc::new(AtomicUsize::new(0));
        let dropping = Arc::clone(&drop_before);

        // A thread starts with its maker's signal mask, so every signal is blocked
        // across the start and this thread's mask is put back after it.
        let everything = SigSet { words: [!0; 16] };
        let mut before = SigSet { words: [0; 16] };
        // SAFETY: both are live, correctly-sized SigSets for the call, which reads the
        // one and writes the other.
        if unsafe {
            sigprocmask(
                SIG_BLOCK,
                &everything as *const SigSet,
                &mut before as *mut SigSet,
            )
        } != 0
        {
            return Err(errno_error("sigprocmask"));
        }
        let started = std::thread::Builder::new()
            .name("terminal writer".to_string())
            .spawn(move || {
                // Closed as the thread ends, which is what the other end waits for.
                let _finished = finished;
                let mut fed = std::fs::File::from(fed);
                let mut chunk = vec![0; WRITER_CHUNK];
                // How much has been taken from the pipe, counted as it was fed.
                let mut taken: usize = 0;
                loop {
                    match fed.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(len) => {
                            let dropped = dropping
                                .load(Ordering::Relaxed)
                                .saturating_sub(taken)
                                .min(len);
                            taken = taken.saturating_add(len);
                            let kept = chunk.get(dropped..len).unwrap_or_default();
                            if write_all(fd, kept).is_err() {
                                break;
                            }
                        }
                        Err(error) if error.kind() == ErrorKind::Interrupted => {}
                        Err(_) => break,
                    }
                }
            });
        // SAFETY: the mask is the live, correctly-sized SigSet filled in above, and no
        // old mask is asked for.
        unsafe { sigprocmask(SIG_SETMASK, &before as *const SigSet, core::ptr::null_mut()) };
        started?;
        Ok(Self {
            feed,
            done,
            drop_before,
        })
    }
}

/// Write all of bytes to fd, waiting whenever it will not take more.
fn write_all(fd: RawFd, mut bytes: &[u8]) -> Result<()> {
    let mut poll = PollSet::new();
    while !bytes.is_empty() {
        let sent = ffi::write_some(fd, bytes)?;
        if sent == 0 {
            // A terminal left in non-blocking mode by whatever ran before.
            poll.clear();
            poll.add_writable(fd);
            poll.wait(None)?;
        }
        bytes = bytes.get(sent..).unwrap_or_default();
    }
    Ok(())
}

/// A descriptor that becomes readable when one signal has been raised on this process.
///
/// For as long as the watch lives the signal is blocked on the calling thread and read
/// through a signalfd, so it arrives in the same poll as everything else and no handler
/// runs. Any other thread of the process has to have the signal blocked as well, or
/// the signal is delivered to that thread and never read here. A process started while
/// the watch lives inherits the signal blocked.
pub struct SignalWatch {
    fd: OwnedFd,
    /// The signal's bit in the first word of a signal set.
    bit: c_ulong,
    /// The signal was blocked before the watch began, and stays blocked after it.
    was_blocked: bool,
}

impl SignalWatch {
    /// Watch for the terminal's size changing.
    pub fn resized() -> Result<Self> {
        Self::new(1 << (SIGWINCH - 1))
    }

    /// Watch for this process being asked to end. While the watch lives the signal
    /// does not end the process by itself: whoever watches for it has to.
    pub fn asked_to_end() -> Result<Self> {
        Self::new(1 << (SIGTERM - 1))
    }

    /// Watch for the signal whose bit in the first word of a signal set is given.
    fn new(bit: c_ulong) -> Result<Self> {
        let mask = Self::mask(bit);
        let mut before = SigSet { words: [0; 16] };
        // SAFETY: both are live, correctly-sized SigSets for the call, which reads the
        // one and writes the other.
        if unsafe {
            sigprocmask(
                SIG_BLOCK,
                &mask as *const SigSet,
                &mut before as *mut SigSet,
            )
        } != 0
        {
            return Err(errno_error("sigprocmask"));
        }
        let was_blocked = before.words[0] & bit != 0;
        // SAFETY: -1 asks for a new descriptor; the mask outlives the call.
        let fd = unsafe { signalfd(-1, &mask as *const SigSet, SFD_NONBLOCK | SFD_CLOEXEC) };
        if fd < 0 {
            let error = errno_error("signalfd");
            if !was_blocked {
                Self::unblock(bit);
            }
            return Err(error);
        }
        // SAFETY: fd is a fresh, owned descriptor returned by signalfd.
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
            bit,
            was_blocked,
        })
    }

    fn mask(bit: c_ulong) -> SigSet {
        let mut mask = SigSet { words: [0; 16] };
        mask.words[0] = bit;
        mask
    }

    fn unblock(bit: c_ulong) {
        let mask = Self::mask(bit);
        // SAFETY: the mask is a live, correctly-sized SigSet for the call, and no old
        // mask is asked for.
        unsafe { sigprocmask(SIG_UNBLOCK, &mask as *const SigSet, core::ptr::null_mut()) };
    }

    /// The descriptor to wait on.
    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Consume what was raised so far, returning whether anything was. A signal raised
    /// several times between two calls counts once, which is all a caller reading the
    /// current size needs.
    pub fn take(&self) -> bool {
        let mut info = [0u8; SIGINFO_SIZE];
        let mut any = false;
        while let ffi::Read::Bytes(_) = ffi::read_some(self.fd.as_raw_fd(), &mut info) {
            any = true;
        }
        any
    }
}

impl Drop for SignalWatch {
    /// The signal is the process's own again. One raised and not read is delivered as
    /// the watch ends, and does what it would have done unwatched.
    fn drop(&mut self) {
        if !self.was_blocked {
            Self::unblock(self.bit);
        }
    }
}

/// Start a session of this process's own, with no controlling terminal, so the hangup
/// of the terminal it was started from never reaches it. Fails for a process group
/// leader, which a freshly spawned child is not.
pub fn leave_terminal() -> Result<()> {
    // SAFETY: setsid takes no arguments and touches no memory.
    if unsafe { setsid() } < 0 {
        return Err(Error::msg(format!("setsid failed: errno {}", ffi::errno())));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::pty::{Pty, TtyMode};
    use crate::tty::*;

    fn cat() -> Pty {
        Pty::spawn_command(91, 37, &["/bin/cat"]).expect("spawn cat on a pty")
    }

    #[test]
    fn size_reads_what_the_terminal_was_set_to() {
        let pty = cat();
        assert_eq!(size(pty.fd()).expect("a pty has a size"), (91, 37));
        pty.resize(120, 40).expect("resize");
        assert_eq!(size(pty.fd()).expect("a pty has a size"), (120, 40));
    }

    #[test]
    fn size_refuses_what_is_not_a_terminal() {
        let file = std::fs::File::open("/dev/null").expect("open /dev/null");
        assert!(size(file.as_raw_fd()).is_err());
    }

    #[test]
    fn raw_mode_lasts_as_long_as_its_guard() {
        let pty = cat();
        assert_eq!(pty.tty_mode(), Some(TtyMode::Cooked));
        let raw = RawMode::enter(pty.fd()).expect("enter raw mode");
        assert_eq!(pty.tty_mode(), Some(TtyMode::Raw));
        drop(raw);
        assert_eq!(pty.tty_mode(), Some(TtyMode::Cooked));
    }

    #[test]
    fn a_resize_signal_is_read_once_however_often_it_was_raised() {
        unsafe extern "C" {
            fn raise(sig: c_int) -> c_int;
        }
        let signal = SignalWatch::resized().expect("signalfd");
        assert!(!signal.take(), "nothing has been raised yet");
        // Raised at this thread, where it is blocked, so it stays pending for the read
        // below however the rest of the suite's threads are masked.
        // SAFETY: raise takes a signal number and touches no memory.
        assert_eq!(unsafe { raise(SIGWINCH) }, 0);
        assert_eq!(unsafe { raise(SIGWINCH) }, 0);
        assert!(signal.take(), "the raised signal is there to read");
        assert!(!signal.take(), "and reading it consumed it");
    }

    #[test]
    fn a_request_to_end_is_read_and_does_not_end_the_process() {
        unsafe extern "C" {
            fn raise(sig: c_int) -> c_int;
        }
        let resized = SignalWatch::resized().expect("signalfd");
        let asked = SignalWatch::asked_to_end().expect("signalfd");
        assert!(!asked.take(), "nothing has been raised yet");
        // Raised at this thread, where it is blocked. Unblocked it would end the whole
        // test run, so reaching the next line is part of what is tested.
        // SAFETY: raise takes a signal number and touches no memory.
        assert_eq!(unsafe { raise(SIGTERM) }, 0);
        // Read before anything is checked: a watch that ends with the request unread
        // hands it back to the process, which it would end.
        let (other, first, second) = (resized.take(), asked.take(), asked.take());
        assert!(!other, "each watch reads its own signal");
        assert!(first, "the request is there to read");
        assert!(!second, "and reading it consumed it");
    }

    /// Whether the signal with this bit is blocked on the calling thread.
    fn blocked(bit: c_ulong) -> bool {
        let mut now = SigSet { words: [0; 16] };
        // SAFETY: with no set given the call changes nothing, and writes the mask in
        // force to the live local.
        let read = unsafe { sigprocmask(SIG_BLOCK, core::ptr::null(), &mut now as *mut SigSet) };
        assert_eq!(read, 0);
        now.words[0] & bit != 0
    }

    #[test]
    fn a_watch_holds_its_signal_only_while_it_lives() {
        let bit = 1 << (SIGWINCH - 1);
        let before = blocked(bit);
        let outer = SignalWatch::resized().expect("signalfd");
        let inner = SignalWatch::resized().expect("signalfd");
        assert!(blocked(bit));
        // Blocked before the inner watch began, so still blocked after it.
        drop(inner);
        assert!(blocked(bit));
        drop(outer);
        assert_eq!(blocked(bit), before);
    }

    /// Whether fd reads as ended within a while.
    fn ends(fd: &OwnedFd) -> bool {
        let mut poll = PollSet::new();
        let slot = poll.add(fd.as_raw_fd());
        poll.wait(Some(std::time::Duration::from_secs(5)))
            .expect("poll");
        poll.readable(slot)
    }

    #[test]
    fn a_writer_writes_what_it_is_fed_in_order_and_says_when_it_is_done() {
        // A pipe stands in for the terminal: it takes what a pipe holds, then waits.
        let (shown, terminal) = ffi::pipe().expect("pipe");
        let writer = Writer::start(terminal.as_raw_fd()).expect("start");
        let reading = std::thread::spawn(move || {
            let mut received = Vec::new();
            std::fs::File::from(shown)
                .read_to_end(&mut received)
                .expect("read");
            received
        });
        // More than both pipes hold, so the feed fills up and has to be waited for.
        let sent: Vec<u8> = (0..300_000u32).map(|i| i as u8).collect();
        write_all(writer.feed.as_raw_fd(), &sent).expect("feed");
        let Writer { feed, done, .. } = writer;
        drop(feed);
        assert!(ends(&done), "the writer finishes once it is fed no more");
        drop(terminal);
        assert_eq!(reading.join().expect("the reader"), sent);
    }

    #[test]
    fn a_writer_told_to_drops_what_it_has_not_taken_and_writes_what_follows() {
        // Nothing reads the terminal yet, so the writer gets as far as the terminal has
        // room for and waits there, with the rest of what it is fed still in its pipe.
        let (shown, terminal) = ffi::pipe().expect("pipe");
        let writer = Writer::start(terminal.as_raw_fd()).expect("start");
        let output = vec![b'o'; 100_000];
        write_all(writer.feed.as_raw_fd(), &output).expect("feed");
        writer.drop_before.store(output.len(), Ordering::Relaxed);
        write_all(writer.feed.as_raw_fd(), b"what follows").expect("feed");

        let Writer { feed, done, .. } = writer;
        drop(feed);
        let reading = std::thread::spawn(move || {
            let mut received = Vec::new();
            std::fs::File::from(shown)
                .read_to_end(&mut received)
                .expect("read");
            received
        });
        assert!(ends(&done), "the writer finishes once it is fed no more");
        drop(terminal);
        let received = reading.join().expect("the reader");

        // What it had taken before it was told is written, and nothing after that
        // which lies before the count. What follows the count is written whole.
        let kept = received.len() - b"what follows".len();
        assert!(kept < output.len(), "nothing was dropped");
        assert!(received.ends_with(b"what follows"));
        assert!(received.iter().take(kept).all(|&byte| byte == b'o'));
    }

    /// The blocked signals of every thread of this process that is a terminal writer.
    fn writer_masks() -> Vec<u64> {
        std::fs::read_dir("/proc/self/task")
            .expect("tasks")
            .filter_map(|task| {
                let task = task.expect("task").path();
                let name = std::fs::read_to_string(task.join("comm")).ok()?;
                if name.trim_end() != "terminal writer" {
                    return None;
                }
                let status = std::fs::read_to_string(task.join("status")).ok()?;
                let mask = status
                    .lines()
                    .find_map(|line| line.strip_prefix("SigBlk:"))
                    .expect("a mask");
                Some(u64::from_str_radix(mask.trim(), 16).expect("hex"))
            })
            .collect()
    }

    #[test]
    fn a_writer_has_the_watched_signals_blocked_whenever_it_is_started() {
        // Started by a thread that has neither signal blocked, as when a watch is made
        // only afterwards.
        let now = std::thread::spawn(|| {
            let (shown, terminal) = ffi::pipe().expect("pipe");
            let writer = Writer::start(terminal.as_raw_fd()).expect("start");
            // Written once the thread runs under the name it is found by.
            ffi::write_some(writer.feed.as_raw_fd(), b"up").expect("feed");
            let mut up = [0; 2];
            std::fs::File::from(shown)
                .read_exact(&mut up)
                .expect("read");
            writer_masks()
        })
        .join()
        .expect("the starter");
        let watched = (1 << (SIGTERM - 1)) | (1 << (SIGWINCH - 1));
        assert!(!now.is_empty());
        for mask in now {
            assert_eq!(mask & watched, watched, "blocked: {mask:#x}");
        }
    }

    #[test]
    fn a_writer_whose_terminal_is_gone_ends_and_takes_no_more() {
        let (shown, terminal) = ffi::pipe().expect("pipe");
        let writer = Writer::start(terminal.as_raw_fd()).expect("start");
        drop(shown);
        // The first write to the terminal fails, and the thread ends with it.
        ffi::write_some(writer.feed.as_raw_fd(), b"anyone?").expect("feed");
        assert!(ends(&writer.done));
        // Whoever feeds it is told by the next write.
        assert!(ffi::write_some(writer.feed.as_raw_fd(), b"hello?").is_err());
    }
}
