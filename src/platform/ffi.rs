//! The unsafe surface, kept in one module so every raw call is
//! in one place. std links libc, so these symbols resolve without a `#[link]`
//! attribute; we declare only the handful we need.
//!
//! Four jobs live here:
//!   1. mapping the keyboard keymap fd the compositor sends: `mmap`/`munmap`.
//!   2. fd-passing on the Wayland socket: `sendmsg`/`recvmsg` with SCM_RIGHTS
//!      ancillary data, which is how the compositor hands us the keyboard
//!      keymap fd (and how we pass dmabuf and syncobj fds back).
//!   3. runtime library loading (`dlopen`/`dlsym`) for the Vulkan loader, so a
//!      machine without Vulkan reports a clean error instead of failing to link
//!      (a `#[link]` would make the loader a hard startup dependency).
//!   4. the dma-buf sync-file ioctls, the implicit-sync bridge between the
//!      GPU backend's explicit fences and the fences other dmabuf users (the
//!      compositor) observe. Kernel dma-buf core, driver-independent.
//!
//! Struct layouts (`msghdr`, `iovec`, `cmsghdr`) mirror the Linux x86_64/arm64
//! ABI; this targets Linux/Wayland and nothing else.

use core::ffi::{CStr, c_char, c_int, c_long, c_short, c_uint, c_ulong, c_void};
use std::mem;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::time::{Duration, Instant};

use crate::platform::error::{Error, Result};

// ---------------------------------------------------------------------------
// Constants (Linux generic ABI).
// ---------------------------------------------------------------------------

const PROT_READ: c_int = 0x1;
const MAP_PRIVATE: c_int = 0x2;

/// `lseek` whence: from the end of the file, i.e. seek(0) yields its size.
const SEEK_END: c_int = 2;

const SOL_SOCKET: c_int = 1;
const SCM_RIGHTS: c_int = 1;
const MSG_NOSIGNAL: c_int = 0x4000;
const MSG_CMSG_CLOEXEC: c_int = 0x4000_0000;
/// Set in `msg_flags` by `recvmsg` when the control buffer was too small to hold
/// all the ancillary data, so some passed fds were dropped.
const MSG_CTRUNC: c_int = 0x8;

/// Close the fd across `exec`, set atomically at creation (`pipe2`, `posix_openpt`).
pub(crate) const O_CLOEXEC: c_int = 0x8_0000;

pub(crate) const EINTR: c_int = 4;
/// A timed-out or would-block read (EAGAIN == EWOULDBLOCK on Linux).
const EAGAIN: c_int = 11;
/// The kernel reports `EIO` on a PTY master once the slave is gone and its output is
/// drained, which is how a child's exit arrives on the read side.
const EIO: c_int = 5;

/// `poll(2)` events. Hangup and error arrive whether or not they were asked for.
pub(crate) const POLLIN: c_short = 0x001;
pub(crate) const POLLOUT: c_short = 0x004;
pub(crate) const POLLERR: c_short = 0x008;
pub(crate) const POLLHUP: c_short = 0x010;
/// `fcntl` commands and the flag they carry here, for putting a descriptor the
/// compositor handed us into non-blocking mode.
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const O_NONBLOCK: c_int = 0o4000;
/// `fcntl` command for a close-on-exec duplicate (`F_LINUX_SPECIFIC_BASE + 6`).
const F_DUPFD_CLOEXEC: c_int = 1030;

/// `eventfd2(2)` flags.
const EFD_CLOEXEC: c_int = 0o2000000;
const EFD_NONBLOCK: c_int = 0o4000;

/// Resolve all symbols at load time, so a broken library fails at `dlopen`
/// rather than at first call.
const RTLD_NOW: c_int = 2;

/// The ioctl or its flags are not supported (pre-6.0 kernel, or an exporter
/// without sync-file support); the sync bridge then degrades to CPU waits.
const ENOTTY: c_int = 25;
const EINVAL: c_int = 22;

/// `struct dma_buf_export_sync_file` / `struct dma_buf_import_sync_file`:
/// identical layout, flags plus a sync-file fd (out for export, in for import).
#[repr(C)]
struct DmaBufSyncFile {
    flags: u32,
    fd: c_int,
}

/// `DMA_BUF_SYNC_WRITE`: for export, "every fence a writer must wait on"
/// (readers and writers); for import, "this fence is a write" (readers and
/// writers must wait on it). The GPU backend is always the writer, so this is
/// the only flag it uses.
const DMA_BUF_SYNC_WRITE: u32 = 2;

/// `_IOWR('b', 2, struct dma_buf_export_sync_file)`.
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: c_ulong = 0xc008_6202;
/// `_IOW('b', 3, struct dma_buf_import_sync_file)`.
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: c_ulong = 0x4008_6203;

// ---------------------------------------------------------------------------
// C struct layouts.
// ---------------------------------------------------------------------------

#[repr(C)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[repr(C)]
struct MsgHdr {
    msg_name: *mut c_void,
    msg_namelen: c_uint,
    // repr(C) inserts 4 bytes of padding here to 8-align the pointer below,
    // matching the C layout.
    msg_iov: *mut IoVec,
    msg_iovlen: usize,
    msg_control: *mut c_void,
    msg_controllen: usize,
    msg_flags: c_int,
}

#[repr(C)]
struct CmsgHdr {
    cmsg_len: usize,
    cmsg_level: c_int,
    cmsg_type: c_int,
}

// ---------------------------------------------------------------------------
// FFI declarations.
// ---------------------------------------------------------------------------

/// One entry for [`poll_until`]: the fd to watch, the events wanted, the events that fired.
/// The crate's only `struct pollfd`; its size is pinned against the C ABI below.
#[repr(C)]
pub(crate) struct PollFd {
    pub(crate) fd: c_int,
    pub(crate) events: c_short,
    pub(crate) revents: c_short,
}

impl PollFd {
    /// Whether the last wait reported `fd` readable, hung up, or errored: each means a
    /// read now returns without blocking.
    pub(crate) fn readable(&self) -> bool {
        self.revents & (POLLIN | POLLHUP | POLLERR) != 0
    }
}

/// What one non-blocking read produced. `Err` carries the raw errno rather than a
/// message, because a caller distinguishes a child's exit from a real failure by the
/// number and reports it onward (see `gather::GatherEnd::ReadError`).
pub(crate) enum Read {
    Bytes(usize),
    Eof,
    WouldBlock,
    Err(c_int),
}

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn sendmsg(sockfd: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
    fn recvmsg(sockfd: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
    fn pipe2(pipefd: *mut c_int, flags: c_int) -> c_int;
    fn eventfd(initval: c_uint, flags: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn __errno_location() -> *mut c_int;
    // In libc proper since glibc 2.34 (earlier glibc kept them in libdl, which
    // this dependency-free build does not link; the target systems are newer).
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    pub(crate) fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn syscall(number: c_long, ...) -> c_long;
}

pub(crate) fn errno() -> c_int {
    // SAFETY: glibc/musl both expose a valid thread-local errno here.
    unsafe { *__errno_location() }
}

/// An error naming the failed call and the errno behind it, the shape every wrapper
/// here reports.
pub(crate) fn errno_error(what: &str) -> Error {
    Error::msg(format!("{what} failed: errno {}", errno()))
}

/// `Ok(())` when the syscall return `rc` is zero, else an error naming `what`
/// with the current errno. The shared success-or-errno tail of the ioctl
/// wrappers below (the FFI analogue of vulkan's `check`).
fn ok_or_errno(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::msg(format!("{what} failed: errno {}", errno())))
    }
}

// ---------------------------------------------------------------------------
// Memory mapping (the keyboard keymap fd).
// ---------------------------------------------------------------------------

/// Read `len` bytes a compositor sent over an fd (the keyboard keymap, the dmabuf
/// format table) into an owned `Vec`: map the fd read-only, copy the bytes out,
/// and release the mapping. The one region of `unsafe` needed to read a raw
/// mapping lives here, so callers deal only in `Vec<u8>`; `len` must be non-zero
/// (`mmap` rejects a zero length). Errors if the mapping fails.
///
/// `len` is always the *sender's* claim about a file we did not create, and mmap
/// will happily map past the end of a short one: the mapping succeeds, and the
/// first read of a page beyond the file's last raises SIGBUS, which no `Result`
/// can catch and no compositor is obliged to spare us. So the claim is measured
/// against the file before a byte of it is mapped.
pub fn read_mapped(fd: RawFd, len: usize) -> Result<Vec<u8>> {
    let size = file_size(fd)?;
    if len as u64 > size {
        return Err(Error::msg(format!(
            "sender claimed {len} bytes over an fd holding {size}"
        )));
    }
    let ptr = mmap_ro(fd, len)?;
    // SAFETY: mmap_ro returned a live mapping of `len` readable bytes; the slice
    // is copied into an owned Vec and the mapping is released before returning, so
    // the raw pointer never escapes this function.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec();
    // SAFETY: ptr/len came from mmap_ro just above and are not used again.
    unsafe { unmap(ptr, len) };
    Ok(bytes)
}

/// The size of the file behind `fd`, via a seek to its end. The fds this layer is
/// handed (memfds, shm segments) are seekable, and the offset is not used again:
/// [`mmap_ro`] maps from an explicit offset of 0.
fn file_size(fd: RawFd) -> Result<u64> {
    // SAFETY: `fd` is a live descriptor owned by the caller for this call; lseek
    // touches no memory.
    let end = unsafe { lseek(fd, 0, SEEK_END) };
    if end < 0 {
        return Err(Error::msg(format!("lseek failed: errno {}", errno())));
    }
    Ok(end as u64)
}

/// Map `len` bytes of `fd` private and read-only.
fn mmap_ro(fd: RawFd, len: usize) -> Result<*mut u8> {
    // SAFETY: a fresh anonymous read-only private mapping of a received fd is
    // sound; failure is checked below.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
    if p as isize == -1 {
        return Err(Error::msg(format!("mmap (ro) failed: errno {}", errno())));
    }
    Ok(p as *mut u8)
}

/// Unmap a mapping previously returned by [`mmap_ro`].
///
/// # Safety
/// `ptr`/`len` must come from a live mapping that is not used again afterwards.
unsafe fn unmap(ptr: *mut u8, len: usize) {
    // SAFETY: forwarded contract from the caller.
    unsafe {
        munmap(ptr as *mut c_void, len);
    }
}

// ---------------------------------------------------------------------------
// SCM_RIGHTS ancillary-data plumbing.
// ---------------------------------------------------------------------------

const CMSG_CAP: usize = 256;

/// A control-message buffer, over-aligned so a `cmsghdr` can be written at its
/// start. 256 bytes holds well over a dozen fds, far more than we ever pass.
#[repr(C, align(8))]
struct CmsgBuf([u8; CMSG_CAP]);

impl CmsgBuf {
    fn zeroed() -> Self {
        CmsgBuf([0; CMSG_CAP])
    }
}

const fn cmsg_align(len: usize) -> usize {
    let a = mem::size_of::<usize>();
    (len + a - 1) & !(a - 1)
}

const fn cmsg_space(data_len: usize) -> usize {
    cmsg_align(mem::size_of::<CmsgHdr>()) + cmsg_align(data_len)
}

const fn cmsg_len(data_len: usize) -> usize {
    cmsg_align(mem::size_of::<CmsgHdr>()) + data_len
}

/// Send `bytes` on `sock`, attaching `fds` as SCM_RIGHTS ancillary data on the
/// first segment. Handles short writes (the kernel may not take everything at
/// once) and EINTR. The fds ride only on the first `sendmsg`, which is where
/// the bytes that reference them begin.
pub fn send_with_fds(sock: RawFd, bytes: &[u8], fds: &[RawFd]) -> Result<()> {
    // The fds ride on the first segment's sendmsg; with no payload the send loop
    // below never runs and they would be dropped. Wayland always pairs an fd
    // with the (non-empty) request that references it, so assert rather than leak.
    debug_assert!(
        fds.is_empty() || !bytes.is_empty(),
        "send_with_fds called with fds but no bytes; the fds would be dropped"
    );
    let data_len = mem::size_of_val(fds);
    if cmsg_space(data_len) > CMSG_CAP {
        return Err(Error::msg("too many fds for one control message"));
    }

    let mut sent = 0usize;
    let mut first = true;
    while sent < bytes.len() {
        let iov = IoVec {
            iov_base: bytes[sent..].as_ptr() as *mut c_void,
            iov_len: bytes.len() - sent,
        };

        let mut cbuf = CmsgBuf::zeroed();
        let (control, controllen) = if first && !fds.is_empty() {
            let hdr = CmsgHdr {
                cmsg_len: cmsg_len(data_len),
                cmsg_level: SOL_SOCKET,
                cmsg_type: SCM_RIGHTS,
            };
            // SAFETY: cbuf is 8-aligned and large enough (checked above); we
            // write the header then each fd into the data area.
            unsafe {
                core::ptr::write(cbuf.0.as_mut_ptr() as *mut CmsgHdr, hdr);
                let data = cbuf
                    .0
                    .as_mut_ptr()
                    .add(cmsg_align(mem::size_of::<CmsgHdr>()));
                for (i, &fd) in fds.iter().enumerate() {
                    core::ptr::write_unaligned(
                        data.add(i * mem::size_of::<RawFd>()) as *mut RawFd,
                        fd,
                    );
                }
            }
            (cbuf.0.as_mut_ptr() as *mut c_void, cmsg_space(data_len))
        } else {
            (core::ptr::null_mut(), 0)
        };

        let msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            msg_iov: &iov as *const IoVec as *mut IoVec,
            msg_iovlen: 1,
            msg_control: control,
            msg_controllen: controllen,
            msg_flags: 0,
        };

        // SAFETY: msg points at a fully initialized header whose iov/control
        // buffers outlive the call.
        let n = unsafe { sendmsg(sock, &msg, MSG_NOSIGNAL) };
        if n < 0 {
            let e = errno();
            if e == EINTR {
                continue;
            }
            return Err(Error::msg(format!("sendmsg failed: errno {e}")));
        }
        sent += n as usize;
        first = false;
    }
    Ok(())
}

/// Receive into `buf`, appending any fds carried as SCM_RIGHTS ancillary data
/// to `out`. Returns `Some(n)` data bytes (0 means the peer closed), or `None`
/// if the socket's read timeout elapsed with no data (EAGAIN), which the caller
/// uses to drive key-repeat timing.
pub fn recv_with_fds(sock: RawFd, buf: &mut [u8], out: &mut Vec<OwnedFd>) -> Result<Option<usize>> {
    loop {
        let iov = IoVec {
            iov_base: buf.as_mut_ptr() as *mut c_void,
            iov_len: buf.len(),
        };
        let mut cbuf = CmsgBuf::zeroed();
        let mut msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            msg_iov: &iov as *const IoVec as *mut IoVec,
            msg_iovlen: 1,
            msg_control: cbuf.0.as_mut_ptr() as *mut c_void,
            msg_controllen: CMSG_CAP,
            msg_flags: 0,
        };

        // SAFETY: msg points at an initialized header with live iov/control
        // buffers; recvmsg fills them and updates msg_controllen.
        let n = unsafe { recvmsg(sock, &mut msg, MSG_CMSG_CLOEXEC) };
        if n < 0 {
            let e = errno();
            if e == EINTR {
                continue;
            }
            if e == EAGAIN {
                return Ok(None);
            }
            return Err(Error::msg(format!("recvmsg failed: errno {e}")));
        }
        // Whatever the kernel did put in the control buffer is collected first, and only
        // then is truncation reported. Erroring straight out would abandon the fds that
        // *did* arrive: nothing closes them, and `out` is the only record they exist.
        // Harmless today twice over — the error is fatal, and `CMSG_CAP` holds far more
        // than Wayland's one or two fds, so this is unreachable — but "we leak, and it is
        // fine because we are about to die" is a property of the caller, not of this
        // function.
        parse_cmsgs(&cbuf, msg.msg_controllen, out);
        if msg.msg_flags & MSG_CTRUNC != 0 {
            return Err(Error::msg(
                "recvmsg truncated ancillary data (too many fds)",
            ));
        }
        return Ok(Some(n as usize));
    }
}

/// Create a close-on-exec pipe, returning `(read_end, write_end)`. Used to
/// transfer clipboard data to and from the compositor.
pub fn pipe() -> Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as c_int; 2];
    // SAFETY: fds is a live 2-element array the call fills in.
    let rc = unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) };
    if rc < 0 {
        return Err(Error::msg(format!("pipe2 failed: errno {}", errno())));
    }
    // SAFETY: both fds are fresh and owned.
    let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_end, write_end))
}

/// Write what the kernel will take right now, returning how many bytes it took.
/// `Ok(0)` means the pipe is full (`EAGAIN`); `fd` must be non-blocking for that to be
/// reachable rather than a stall. `EINTR` is retried in place.
pub fn write_some(fd: RawFd, bytes: &[u8]) -> Result<usize> {
    loop {
        // SAFETY: bytes is a valid slice; write reads at most its len.
        let n = unsafe { write(fd, bytes.as_ptr() as *const c_void, bytes.len()) };
        if n >= 0 {
            return Ok(n as usize);
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e == EAGAIN {
            return Ok(0);
        }
        return Err(Error::msg(format!("write failed: errno {e}")));
    }
}

/// Read once into `buf` without blocking, retrying `EINTR` in place. A PTY master
/// reports `EIO` rather than end-of-file once the child is gone and its output is
/// drained, so both arrive here as [`Read::Eof`].
pub(crate) fn read_some(fd: RawFd, buf: &mut [u8]) -> Read {
    loop {
        // SAFETY: buf is a valid writable slice; read writes at most its len.
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n > 0 {
            return Read::Bytes(n as usize);
        }
        if n == 0 {
            return Read::Eof;
        }
        match errno() {
            EINTR => continue,
            EAGAIN => return Read::WouldBlock,
            EIO => return Read::Eof,
            e => return Read::Err(e),
        }
    }
}

/// Duplicate `fd` with `F_DUPFD_CLOEXEC`: the new fd shares the same open file
/// description (and its `O_NONBLOCK` flag), which is what a reader thread reads through
/// while the original stays the caller's control handle.
pub(crate) fn dup_cloexec(fd: RawFd) -> Result<OwnedFd> {
    // SAFETY: F_DUPFD_CLOEXEC takes an int minimum-fd arg; fd is a valid descriptor.
    let d = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 0) };
    if d < 0 {
        return Err(errno_error("fcntl(F_DUPFD_CLOEXEC)"));
    }
    // SAFETY: d is a fresh, owned descriptor returned by fcntl.
    Ok(unsafe { OwnedFd::from_raw_fd(d) })
}

/// A close-on-exec, nonblocking counter eventfd used purely as a wakeup.
pub(crate) fn make_eventfd() -> Result<OwnedFd> {
    // SAFETY: eventfd with valid flags returns a fresh fd or -1.
    let fd = unsafe { eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK) };
    if fd < 0 {
        return Err(errno_error("eventfd"));
    }
    // SAFETY: fd is a fresh, owned descriptor returned by eventfd.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// `pidfd_open(2)`'s syscall number, the same on x86_64 and arm64: syscalls added since
/// Linux 5.1 share one number across architectures.
const SYS_PIDFD_OPEN: c_long = 434;

/// A pidfd for `pid`: it becomes readable when the process exits, so a `poll` can wait
/// for a child's exit beside other fds. Close-on-exec, as every pidfd is. Needs Linux
/// 5.3; reached through `syscall` because glibc only wraps it from 2.36.
pub(crate) fn pidfd_open(pid: i32) -> Result<OwnedFd> {
    let flags: c_long = 0;
    // SAFETY: pidfd_open takes a pid and a flags word and returns a new fd or -1.
    let rc = unsafe { syscall(SYS_PIDFD_OPEN, c_long::from(pid), flags) };
    let fd = c_int::try_from(rc).unwrap_or(-1);
    if fd < 0 {
        return Err(errno_error("pidfd_open"));
    }
    // SAFETY: fd is a fresh, owned descriptor returned by pidfd_open.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// `close_range(2)`'s syscall number, shared across architectures like `pidfd_open`'s.
const SYS_CLOSE_RANGE: c_long = 436;

/// Close every fd from `first` up, in one syscall that neither allocates nor takes a lock,
/// so a child between `fork` and `exec` may call it. Returns 0, or -1 before Linux 5.9,
/// where nothing is closed.
///
/// # Safety
///
/// Nothing may use the closed fds afterwards: the caller must own every fd from `first`
/// up, as a child about to exec does.
pub(crate) unsafe fn close_from(first: c_uint) -> c_long {
    let flags: c_long = 0;
    // SAFETY: close_range takes two fd bounds and a flags word and touches no memory. The
    // caller vouches for the fds it closes.
    unsafe {
        syscall(
            SYS_CLOSE_RANGE,
            c_long::from(first),
            c_long::from(c_uint::MAX),
            flags,
        )
    }
}

/// close_range's flag that marks the fds close-on-exec and closes none (Linux 5.11).
const CLOSE_RANGE_CLOEXEC: c_long = 1 << 2;

/// Give a child started by command only the fds it is handed (its stdin, stdout and
/// stderr). Every other fd this process holds is closed at the child's exec, including
/// the ones a driver or library opened without close-on-exec, which a long-lived child
/// would otherwise keep alive (an exported GPU buffer, a sync file). Before Linux 5.11
/// the child inherits them as before.
pub(crate) fn inherit_only_stdio(command: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: the hook runs in the child between fork and exec, where only
    // async-signal-safe calls are allowed. It makes one raw syscall that neither
    // allocates nor takes a lock. Marking close-on-exec closes nothing before the exec, so
    // the fd std reports a failed exec through still works.
    unsafe {
        command.pre_exec(|| {
            let first: c_long = 3;
            syscall(
                SYS_CLOSE_RANGE,
                first,
                c_long::from(c_uint::MAX),
                CLOSE_RANGE_CLOEXEC,
            );
            Ok(())
        });
    }
}

/// The original, version-0 layout of `struct perf_event_attr` (linux/perf_event.h). The
/// kernel accepts this shorter struct and treats the later fields as zero.
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    /// The bitfield word: `exclude_kernel` is bit 5, `exclude_hv` bit 6.
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    config1: u64,
}

const PERF_ATTR_SIZE_VER0: u32 = 64;
const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
const PERF_ATTR_EXCLUDE_KERNEL: u64 = 1 << 5;
const PERF_ATTR_EXCLUDE_HV: u64 = 1 << 6;
const PERF_FLAG_FD_CLOEXEC: c_long = 8;
#[cfg(target_arch = "x86_64")]
const SYS_PERF_EVENT_OPEN: c_long = 298;
#[cfg(target_arch = "aarch64")]
const SYS_PERF_EVENT_OPEN: c_long = 241;

/// A counter of the user-space instructions the calling thread retires, read from the
/// fd as a native-endian `u64`. `pmu` names a core type's PMU on a hybrid CPU (its
/// `/sys/bus/event_source/devices/*/type`), which counts only on that type's cores;
/// `None` is the generic counter. Fails where the kernel refuses performance events.
pub(crate) fn instruction_counter(pmu: Option<u32>) -> Result<OwnedFd> {
    let attr = PerfEventAttr {
        kind: PERF_TYPE_HARDWARE,
        size: PERF_ATTR_SIZE_VER0,
        config: pmu.map_or(0, |kind| u64::from(kind) << 32) | PERF_COUNT_HW_INSTRUCTIONS,
        sample_period: 0,
        sample_type: 0,
        read_format: 0,
        flags: PERF_ATTR_EXCLUDE_KERNEL | PERF_ATTR_EXCLUDE_HV,
        wakeup_events: 0,
        bp_type: 0,
        config1: 0,
    };
    let (pid, cpu, group): (c_long, c_long, c_long) = (0, -1, -1);
    // SAFETY: attr is a complete version-0 perf_event_attr that outlives the call. Pid 0
    // with cpu -1 counts the calling thread on any CPU, and group -1 opens it alone.
    let rc = unsafe {
        syscall(
            SYS_PERF_EVENT_OPEN,
            &attr as *const PerfEventAttr,
            pid,
            cpu,
            group,
            PERF_FLAG_FD_CLOEXEC,
        )
    };
    let fd = c_int::try_from(rc).unwrap_or(-1);
    if fd < 0 {
        return Err(errno_error("perf_event_open"));
    }
    // SAFETY: fd is a fresh, owned descriptor returned by perf_event_open.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Add 1 to the eventfd's counter to wake a poller. The return is unchecked because
/// this write cannot meaningfully fail: an 8-byte write to a counter eventfd blocks
/// (or returns `EAGAIN`) only at `u64::MAX - 1`, which is unreachable when the
/// consumer zeroes the counter on every wake, and `EBADF` is impossible for an fd this
/// process owns for the waiter's whole life. Nothing else can go wrong, so there is
/// nothing to report; the poller waits with no timeout and has no other way to learn
/// the buffer is ready.
pub(crate) fn efd_signal(fd: RawFd) {
    let one: u64 = 1;
    // SAFETY: writing 8 bytes of a u64 is the eventfd contract; overflow at
    // u64::MAX is unreachable at these rates.
    unsafe { write(fd, &one as *const u64 as *const c_void, 8) };
}

/// Drain the eventfd's counter to zero. Nonblocking, so an already-clear fd just
/// returns `EAGAIN`, which is fine.
pub(crate) fn efd_clear(fd: RawFd) {
    let mut v: u64 = 0;
    loop {
        // SAFETY: reading 8 bytes into a u64 is the eventfd contract.
        let n = unsafe { read(fd, &mut v as *mut u64 as *mut c_void, 8) };
        if n < 0 && errno() == EINTR {
            continue;
        }
        return;
    }
}

/// Put `fd` in non-blocking mode, so a read or write on it can never stall the thread.
pub fn set_nonblocking(fd: RawFd) -> Result<()> {
    // SAFETY: F_GETFL takes no third argument and only reads the descriptor.
    let flags = unsafe { fcntl(fd, F_GETFL) };
    if flags < 0 {
        return Err(Error::msg(format!("fcntl(F_GETFL): errno {}", errno())));
    }
    // SAFETY: F_SETFL takes the new flag word; `fd` is valid for the call.
    if unsafe { fcntl(fd, F_SETFL, flags | O_NONBLOCK) } < 0 {
        return Err(Error::msg(format!("fcntl(F_SETFL): errno {}", errno())));
    }
    Ok(())
}

/// Wait until one of `fds` is ready or `deadline` passes, returning how many are ready; 0
/// means the deadline passed. `None` waits indefinitely. Every `poll(2)` in the crate is
/// this one.
///
/// `poll` counts whole milliseconds, so the time left rounds up: truncating it would end
/// every wait early, and a 1 ms wait measured a moment after its deadline was set would
/// not wait at all.
///
/// A signal interrupting the wait (`EINTR`) retries it against the same absolute deadline,
/// so a signal storm neither ends the wait early nor restarts its clock. A deadline that has
/// already passed still polls once without blocking, so the answer is always the fds' state
/// now rather than a guess. Any other failure is its errno.
pub(crate) fn poll_until(
    fds: &mut [PollFd],
    deadline: Option<Instant>,
) -> core::result::Result<usize, c_int> {
    loop {
        let timeout = match deadline {
            None => -1,
            Some(d) => c_int::try_from(
                d.saturating_duration_since(Instant::now())
                    .as_nanos()
                    .div_ceil(1_000_000),
            )
            .unwrap_or(c_int::MAX),
        };
        // SAFETY: `fds` is an exclusively borrowed slice of initialized `PollFd`s for the
        // length of the call; poll reads `fd` and `events` and writes `revents` only.
        let r = unsafe { poll(fds.as_mut_ptr(), fds.len() as c_ulong, timeout) };
        if let Ok(ready) = usize::try_from(r) {
            return Ok(ready);
        }
        let e = errno();
        if e != EINTR {
            return Err(e);
        }
    }
}

/// [`poll_until`] on one fd for `events`, returning the events that fired (none when the
/// deadline passed).
fn poll_one(
    fd: RawFd,
    events: c_short,
    deadline: Option<Instant>,
) -> core::result::Result<c_short, c_int> {
    let mut pfd = [PollFd {
        fd,
        events,
        revents: 0,
    }];
    poll_until(&mut pfd, deadline)?;
    Ok(pfd[0].revents)
}

/// Read `fd` to end-of-file, giving up after `budget` or once `max_bytes` have arrived.
/// Used to pull a paste payload out of the pipe the compositor writes into.
///
/// Both bounds are load-bearing, because the party on the other end is another
/// application and this runs on the thread that also renders, dispatches Wayland and
/// handles keys. A clipboard owner that accepts `wl_data_offer.receive` and then never
/// writes and never closes would otherwise hang every tab until SIGKILL — a
/// user-triggered, remotely-influenced freeze on an ordinary Ctrl+Shift+V. Failing the
/// paste is a far better outcome than losing the terminal, and a real transfer completes
/// in well under a millisecond, so the budget is never felt.
///
/// The deadline is absolute, so `EINTR` retries do not restart the clock (see
/// [`poll_until`]). `fd` is put in non-blocking mode here rather than trusted to arrive that
/// way.
pub fn read_to_end_bounded(fd: RawFd, budget: Duration, max_bytes: usize) -> Result<Vec<u8>> {
    set_nonblocking(fd)?;
    let deadline = Instant::now() + budget;
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        // SAFETY: buf is a live writable array of buf.len() bytes.
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n == 0 {
            return Ok(out); // EOF: the sender closed its end, so the payload is complete
        }
        if n > 0 {
            out.extend_from_slice(&buf[..n as usize]);
            if out.len() > max_bytes {
                return Err(Error::msg(format!(
                    "clipboard payload exceeded {max_bytes} bytes"
                )));
            }
            continue;
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e != EAGAIN {
            return Err(Error::msg(format!("read failed: errno {e}")));
        }
        match poll_one(fd, POLLIN, Some(deadline)) {
            Ok(0) => return Err(Error::msg("clipboard owner stopped sending")),
            Ok(_) => {}
            Err(e) => return Err(Error::msg(format!("poll failed: errno {e}"))),
        }
    }
}

// ---------------------------------------------------------------------------
// dma-buf sync-file bridging.
// ---------------------------------------------------------------------------

/// Export the fences a writer of `dmabuf` must wait on (the compositor's
/// in-flight reads and writes) as a sync file. `Ok(None)` means the kernel or
/// exporter does not support the ioctl, so the caller should wait on the CPU
/// instead. An already-idle dmabuf yields an already-signaled sync file, which
/// is fine to wait on.
pub fn dmabuf_export_sync_file(dmabuf: RawFd) -> Result<Option<OwnedFd>> {
    let mut arg = DmaBufSyncFile {
        flags: DMA_BUF_SYNC_WRITE,
        fd: -1,
    };
    loop {
        // SAFETY: arg is a live, correctly laid out dma_buf_export_sync_file;
        // the kernel fills in fd on success.
        let rc = unsafe { ioctl(dmabuf, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &mut arg) };
        if rc == 0 {
            // SAFETY: the kernel just returned a fresh sync-file fd we own.
            return Ok(Some(unsafe { OwnedFd::from_raw_fd(arg.fd) }));
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e == ENOTTY || e == EINVAL {
            return Ok(None);
        }
        return Err(Error::msg(format!(
            "DMA_BUF_IOCTL_EXPORT_SYNC_FILE failed: errno {e}"
        )));
    }
}

/// Attach `sync` (a sync-file fd) to `dmabuf` as a write fence, so every other
/// user of the dmabuf (the compositor) waits for it before reading. `Ok(false)`
/// means unsupported; the caller should fall back to a CPU wait before letting
/// anyone see the buffer.
pub fn dmabuf_import_sync_file(dmabuf: RawFd, sync: RawFd) -> Result<bool> {
    let arg = DmaBufSyncFile {
        flags: DMA_BUF_SYNC_WRITE,
        fd: sync,
    };
    loop {
        // SAFETY: arg is a live, correctly laid out dma_buf_import_sync_file
        // holding a valid sync-file fd; the kernel only reads it.
        let rc = unsafe { ioctl(dmabuf, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &arg) };
        if rc == 0 {
            return Ok(true);
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e == ENOTTY || e == EINVAL {
            return Ok(false);
        }
        return Err(Error::msg(format!(
            "DMA_BUF_IOCTL_IMPORT_SYNC_FILE failed: errno {e}"
        )));
    }
}

// ---------------------------------------------------------------------------
// DRM sync objects (explicit sync, wp_linux_drm_syncobj_v1).
// ---------------------------------------------------------------------------

/// `struct drm_syncobj_create`: the kernel writes `handle`.
#[repr(C)]
struct DrmSyncobjCreate {
    handle: u32,
    flags: u32,
}

/// struct drm_syncobj_destroy.
#[repr(C)]
struct DrmSyncobjDestroy {
    handle: u32,
    pad: u32,
}

/// `struct drm_syncobj_handle`: trades a syncobj `handle` for a shareable `fd`
/// (export) or the reverse. This machine's `drm.h` carries the timeline `point`
/// field, so the struct is 24 bytes, not the classic 16; [`drm_iowr`] takes the
/// size from here so the ioctl encoding can never drift from the ABI.
#[repr(C)]
struct DrmSyncobjHandle {
    handle: u32,
    flags: u32,
    fd: c_int,
    pad: u32,
    point: u64,
}

/// `struct drm_syncobj_transfer`: copy the fence at (`src_handle`, `src_point`)
/// to (`dst_handle`, `dst_point`), moving between timeline points and the
/// point-0 of a binary syncobj.
#[repr(C)]
struct DrmSyncobjTransfer {
    src_handle: u32,
    dst_handle: u32,
    src_point: u64,
    dst_point: u64,
    flags: u32,
    pad: u32,
}

/// `struct drm_syncobj_timeline_wait`: wait on the fence at `points[i]` of each
/// `handles[i]` until the absolute `CLOCK_MONOTONIC` time `timeout_nsec`. The
/// arrays are passed as user addresses.
#[repr(C)]
struct DrmSyncobjTimelineWait {
    handles: u64,
    points: u64,
    timeout_nsec: i64,
    count_handles: u32,
    flags: u32,
    first_signaled: u32,
    pad: u32,
    deadline_nsec: u64,
}

/// `struct drm_syncobj_eventfd`: have the kernel add 1 to eventfd `fd` once the
/// fence at (`handle`, `point`) signals, or with [`DRM_SYNCOBJ_WAIT_AVAILABLE`]
/// once one sits there at all.
#[repr(C)]
struct DrmSyncobjEventfd {
    handle: u32,
    flags: u32,
    point: u64,
    fd: c_int,
    pad: u32,
}

/// `DRM_SYNCOBJ_CREATE_SIGNALED`: start the object already signalled.
const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1;
/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT`: a point that has no fence yet is
/// waited for, where without it the wait fails with `EINVAL`.
const DRM_SYNCOBJ_WAIT_FOR_SUBMIT: u32 = 2;
/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE`: done once a fence sits at the point,
/// signalled or not.
const DRM_SYNCOBJ_WAIT_AVAILABLE: u32 = 4;
/// A wait that ran out of time.
const ETIME: c_int = 62;
/// The driver lacks a feature the ioctl needs (for the syncobj ioctls, timelines).
const EOPNOTSUPP: c_int = 95;
/// `DRM_SYNCOBJ_{HANDLE_TO_FD_FLAGS_EXPORT,FD_TO_HANDLE_FLAGS_IMPORT}_SYNC_FILE`:
/// read/write a sync file at the binary syncobj's point 0 rather than moving the
/// syncobj object itself. Both directions use the same flag value.
const DRM_SYNCOBJ_SYNC_FILE: u32 = 1;

/// `DRM_IOWR('d', nr, struct)`: the DRM ioctl request encoding. Deriving the
/// size from `size_of` means a struct edit updates the ioctl number with it.
const fn drm_iowr(nr: u32, size: usize) -> c_ulong {
    const DIR_READ_WRITE: c_ulong = 3 << 30;
    const DRM_TYPE: c_ulong = 0x64 << 8; // 'd'
    DIR_READ_WRITE | ((size as c_ulong) << 16) | DRM_TYPE | nr as c_ulong
}

const DRM_IOCTL_SYNCOBJ_CREATE: c_ulong = drm_iowr(0xBF, mem::size_of::<DrmSyncobjCreate>());
const DRM_IOCTL_SYNCOBJ_DESTROY: c_ulong = drm_iowr(0xC0, mem::size_of::<DrmSyncobjDestroy>());
const DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: c_ulong = drm_iowr(0xC1, mem::size_of::<DrmSyncobjHandle>());
const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: c_ulong = drm_iowr(0xC2, mem::size_of::<DrmSyncobjHandle>());
const DRM_IOCTL_SYNCOBJ_TRANSFER: c_ulong = drm_iowr(0xCC, mem::size_of::<DrmSyncobjTransfer>());
const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: c_ulong =
    drm_iowr(0xCA, mem::size_of::<DrmSyncobjTimelineWait>());
const DRM_IOCTL_SYNCOBJ_EVENTFD: c_ulong = drm_iowr(0xCF, mem::size_of::<DrmSyncobjEventfd>());

/// Open the GPU's DRM render node (`/dev/dri/renderD<minor>`) read-write, for
/// creating the sync objects that back explicit sync. Render nodes need no DRM
/// master, so a plain client can open one.
pub fn open_drm_render_node(minor: u32) -> Result<OwnedFd> {
    let path = format!("/dev/dri/renderD{minor}");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| Error::msg(format!("open {path}: {e}")))?;
    Ok(OwnedFd::from(file))
}

/// Create a DRM sync object on `drm` (a render-node fd); returns its handle.
/// `signaled` starts it already signalled.
pub fn drm_syncobj_create(drm: RawFd, signaled: bool) -> Result<u32> {
    let mut arg = DrmSyncobjCreate {
        handle: 0,
        flags: if signaled {
            DRM_SYNCOBJ_CREATE_SIGNALED
        } else {
            0
        },
    };
    // SAFETY: arg is a live, correctly laid out drm_syncobj_create; the kernel
    // writes handle on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_CREATE",
    )?;
    Ok(arg.handle)
}

/// Release this fd's handle to a DRM sync object. Another process that imported it
/// keeps its own.
pub fn drm_syncobj_destroy(drm: RawFd, handle: u32) -> Result<()> {
    let mut arg = DrmSyncobjDestroy { handle, pad: 0 };
    // SAFETY: arg is a live, correctly laid out drm_syncobj_destroy.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_DESTROY",
    )
}

/// Import `sync_file` as the fence at `handle`'s point 0 (a binary syncobj).
fn drm_syncobj_import_sync_file(drm: RawFd, handle: u32, sync_file: RawFd) -> Result<()> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: DRM_SYNCOBJ_SYNC_FILE,
        fd: sync_file,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live drm_syncobj_handle; the kernel reads handle and fd.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE (import sync file)",
    )
}

/// Export the fence at `handle`'s point 0 (a binary syncobj) as a sync file.
fn drm_syncobj_export_sync_file(drm: RawFd, handle: u32) -> Result<OwnedFd> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: DRM_SYNCOBJ_SYNC_FILE,
        fd: -1,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live drm_syncobj_handle; the kernel writes fd on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD (export sync file)",
    )?;
    // SAFETY: the kernel handed us ownership of this sync-file fd.
    Ok(unsafe { OwnedFd::from_raw_fd(arg.fd) })
}

/// Copy the fence at (`src`, `src_point`) to (`dst`, `dst_point`).
fn drm_syncobj_transfer(
    drm: RawFd,
    src: u32,
    src_point: u64,
    dst: u32,
    dst_point: u64,
) -> Result<()> {
    let mut arg = DrmSyncobjTransfer {
        src_handle: src,
        dst_handle: dst,
        src_point,
        dst_point,
        flags: 0,
        pad: 0,
    };
    // SAFETY: arg is a live drm_syncobj_transfer. The ioctl is read-write, so the
    // kernel copies the struct back into it.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_TRANSFER, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_TRANSFER",
    )
}

/// Whether a fence sits at timeline `point` of `timeline` yet, signalled or not.
/// It never blocks: the kernel treats a zero timeout as a poll, checking once
/// and reporting `ETIME` when there is no fence.
pub fn drm_syncobj_point_available(drm: RawFd, timeline: u32, point: u64) -> Result<bool> {
    let mut arg = DrmSyncobjTimelineWait {
        handles: &timeline as *const u32 as u64,
        points: &point as *const u64 as u64,
        timeout_nsec: 0,
        count_handles: 1,
        flags: DRM_SYNCOBJ_WAIT_FOR_SUBMIT | DRM_SYNCOBJ_WAIT_AVAILABLE,
        first_signaled: 0,
        pad: 0,
        deadline_nsec: 0,
    };
    // SAFETY: arg is a live drm_syncobj_timeline_wait whose `handles` and `points`
    // address one u32 and one u64 that outlive the call; the kernel reads those and
    // writes `first_signaled`.
    let rc = unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &mut arg) };
    match rc {
        0 => Ok(true),
        _ if errno() == ETIME => Ok(false),
        _ => Err(errno_error("DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT")),
    }
}

/// Have the kernel add 1 to `eventfd` once a fence sits at timeline `point` of
/// `timeline`, at once if one already does. Each call registers one wake, which
/// the kernel drops when it fires. Needs Linux 6.6.
pub fn drm_syncobj_eventfd_when_available(
    drm: RawFd,
    timeline: u32,
    point: u64,
    eventfd: RawFd,
) -> Result<()> {
    ok_or_errno(
        syncobj_eventfd(drm, timeline, point, eventfd),
        "DRM_IOCTL_SYNCOBJ_EVENTFD",
    )
}

/// Whether `drm` can signal an eventfd from a syncobj, which needs Linux 6.6 and a
/// driver with timeline syncobjs. It asks by registering `eventfd` on `signalled`,
/// a binary syncobj created signalled, so where it can the eventfd fires at once and
/// the caller clears it. An older kernel answers `EINVAL`, a driver without
/// timelines `EOPNOTSUPP`; anything else is an error.
pub fn drm_syncobj_eventfd_supported(drm: RawFd, signalled: u32, eventfd: RawFd) -> Result<bool> {
    match syncobj_eventfd(drm, signalled, 0, eventfd) {
        0 => Ok(true),
        _ if matches!(errno(), EINVAL | EOPNOTSUPP) => Ok(false),
        _ => Err(errno_error("DRM_IOCTL_SYNCOBJ_EVENTFD")),
    }
}

/// `DRM_IOCTL_SYNCOBJ_EVENTFD` with [`DRM_SYNCOBJ_WAIT_AVAILABLE`], returning the
/// ioctl's result so the caller reads `errno` straight after it.
fn syncobj_eventfd(drm: RawFd, handle: u32, point: u64, eventfd: RawFd) -> c_int {
    let mut arg = DrmSyncobjEventfd {
        handle,
        flags: DRM_SYNCOBJ_WAIT_AVAILABLE,
        point,
        fd: eventfd,
        pad: 0,
    };
    // SAFETY: arg is a live drm_syncobj_eventfd. The ioctl is read-write, so the
    // kernel copies the struct back into it, and it takes its own reference to the
    // eventfd.
    unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_EVENTFD, &mut arg) }
}

/// Export sync object `handle` as a shareable DRM syncobj fd (the object itself,
/// not a sync file), to hand a whole timeline to the compositor over
/// `wp_linux_drm_syncobj_manager_v1.import_timeline`.
pub fn drm_syncobj_export_fd(drm: RawFd, handle: u32) -> Result<OwnedFd> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: 0,
        fd: -1,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live, correctly laid out drm_syncobj_handle; the kernel
    // writes fd on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD",
    )?;
    // SAFETY: the kernel handed us ownership of this syncobj fd.
    Ok(unsafe { OwnedFd::from_raw_fd(arg.fd) })
}

/// Publish `sync_file` (a render-done fence) at timeline `point` of `timeline`,
/// via the caller-owned binary `scratch` syncobj: import into scratch point 0,
/// then transfer to the timeline point. The compositor then waits on this point
/// as the frame's acquire fence.
pub fn drm_syncobj_sync_file_to_point(
    drm: RawFd,
    sync_file: RawFd,
    timeline: u32,
    point: u64,
    scratch: u32,
) -> Result<()> {
    drm_syncobj_import_sync_file(drm, scratch, sync_file)?;
    drm_syncobj_transfer(drm, scratch, 0, timeline, point)
}

/// Put an already-signalled fence at timeline `point` of `timeline`, copied from
/// the caller-owned binary syncobj `signalled` (created signalled, never
/// re-armed). Publishes the acquire point of a frame the CPU has already waited
/// out, so the compositor reads it without waiting.
pub fn drm_syncobj_signal_point(
    drm: RawFd,
    timeline: u32,
    point: u64,
    signalled: u32,
) -> Result<()> {
    drm_syncobj_transfer(drm, signalled, 0, timeline, point)
}

/// Export timeline `point` of `timeline` as a sync file, via the caller-owned
/// binary `scratch` syncobj: transfer the point to scratch point 0, then export
/// it. Used to turn the compositor's release point into a fence the next render
/// into that buffer waits on.
pub fn drm_syncobj_point_to_sync_file(
    drm: RawFd,
    timeline: u32,
    point: u64,
    scratch: u32,
) -> Result<OwnedFd> {
    drm_syncobj_transfer(drm, timeline, point, scratch, 0)?;
    drm_syncobj_export_sync_file(drm, scratch)
}

/// Block until `fd` — a sync file — signals its fence, or `timeout_ms` elapses; returns
/// whether it signalled. `timeout_ms == 0` polls without waiting; a negative value blocks
/// indefinitely. A sync file becomes `POLLIN`-readable exactly when its fence has, so this is
/// how the CPU waits on a GPU fence. Its use is waiting for the compositor to release a buffer
/// before that buffer's image is freed under it, in [`crate::app`] — freeing an image the
/// compositor is still scanning out is a GPU use-after-free.
///
/// A signal delivered mid-wait interrupts `poll` with `EINTR`; this **retries** on it rather
/// than reporting "not signalled", so a `SIGWINCH` storm during the very resize that triggers
/// the wait cannot make it return a spurious false and free a buffer the compositor still
/// holds. The deadline is absolute, so the total wait stays bounded by `timeout_ms` (see
/// [`poll_until`]). A caller must still treat a `false` as "not known released" and defer the
/// free rather than force it.
pub fn wait_sync_file(fd: RawFd, timeout_ms: c_int) -> bool {
    wait_for(fd, POLLIN, timeout_ms)
}

/// Block until every fence on `dmabuf`, the compositor's reads and writes, has signalled, or
/// `timeout_ms` elapses; returns whether they did. A dmabuf polls `POLLOUT`-ready once it is
/// safe to write, which reaches the same fences [`dmabuf_export_sync_file`] would export, on
/// kernels that cannot export them (before Linux 6.0).
pub fn wait_dmabuf_writable(dmabuf: RawFd, timeout_ms: c_int) -> bool {
    wait_for(dmabuf, POLLOUT, timeout_ms)
}

/// Poll `fd` for `events` within `timeout_ms`, retrying on `EINTR` (see [`wait_sync_file`]).
fn wait_for(fd: RawFd, events: c_short, timeout_ms: c_int) -> bool {
    // A negative timeout is no deadline at all; zero is a deadline already here, which polls
    // once without waiting.
    let deadline = u64::try_from(timeout_ms)
        .ok()
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    // Any error other than `EINTR` (there is no real one for a valid fd) reports "not
    // signalled".
    poll_one(fd, events, deadline).is_ok_and(|revents| revents & events != 0)
}

// ---------------------------------------------------------------------------
// Runtime library loading.
// ---------------------------------------------------------------------------

/// A library opened with `dlopen`, closed on drop. Symbols looked up from it
/// are raw pointers; the caller owns the transmute into the right function
/// type and must not outlive the library.
pub struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    /// Open `name` (a soname like `libvulkan.so.1`), resolving all symbols now.
    /// A missing or unloadable library is a clean `Err`, which is how an
    /// optional backend discovers it is unavailable.
    pub fn open(name: &CStr) -> Result<Self> {
        // SAFETY: name is a valid NUL-terminated string; dlopen only reads it.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::msg(format!(
                "dlopen {} failed",
                name.to_string_lossy()
            )));
        }
        Ok(Self { handle })
    }

    /// Look up `symbol`, or `None` if the library does not export it.
    pub fn sym(&self, symbol: &CStr) -> Option<*mut c_void> {
        // SAFETY: handle is a live dlopen handle; symbol is NUL-terminated.
        let p = unsafe { dlsym(self.handle, symbol.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        // SAFETY: handle came from dlopen and is closed exactly once.
        unsafe { dlclose(self.handle) };
    }
}

/// Walk the control buffer and collect every fd from SCM_RIGHTS messages.
fn parse_cmsgs(cbuf: &CmsgBuf, controllen: usize, out: &mut Vec<OwnedFd>) {
    let hdr_sz = mem::size_of::<CmsgHdr>();
    let base = cbuf.0.as_ptr();
    let mut off = 0usize;
    while off + hdr_sz <= controllen {
        // SAFETY: off + hdr_sz is within the control buffer.
        let hdr: CmsgHdr = unsafe { core::ptr::read_unaligned(base.add(off) as *const CmsgHdr) };
        let len = hdr.cmsg_len;
        if len < hdr_sz || off + len > controllen {
            break;
        }
        if hdr.cmsg_level == SOL_SOCKET && hdr.cmsg_type == SCM_RIGHTS {
            let data_off = off + cmsg_align(hdr_sz);
            let data_len = len - cmsg_align(hdr_sz);
            for i in 0..(data_len / mem::size_of::<RawFd>()) {
                // SAFETY: data_off + i*4 stays within the cmsg data region.
                let fd = unsafe {
                    core::ptr::read_unaligned(
                        base.add(data_off + i * mem::size_of::<RawFd>()) as *const RawFd
                    )
                };
                // SAFETY: the kernel just handed us this fd via SCM_RIGHTS.
                out.push(unsafe { OwnedFd::from_raw_fd(fd) });
            }
        }
        let adv = cmsg_align(len);
        if adv == 0 {
            break;
        }
        off += adv;
    }
}

/// Open the first usable DRM render node, or `None` when the machine has none
/// (a GPU-less box, or a sandbox without `/dev/dri`), so a syncobj test skips
/// rather than fails. Drives the production `open_drm_render_node` on the way.
#[cfg(test)]
pub(crate) fn open_any_render_node() -> Option<OwnedFd> {
    for entry in std::fs::read_dir("/dev/dri").ok()?.flatten() {
        let minor = entry
            .file_name()
            .to_str()
            .and_then(|n| n.strip_prefix("renderD"))
            .and_then(|n| n.parse::<u32>().ok());
        if let Some(minor) = minor
            && let Ok(fd) = open_drm_render_node(minor)
        {
            return Some(fd);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::platform::ffi::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn a_child_started_with_only_stdio_holds_no_other_fd() {
        // A dup without close-on-exec stands in for an fd a driver opened. It is placed
        // high so a shell's own opens cannot land on its number.
        const F_DUPFD: c_int = 0;
        let (read_end, _write_end) = pipe().unwrap();
        let raw = unsafe { fcntl(read_end.as_raw_fd(), F_DUPFD, 200 as c_int) };
        assert!(raw >= 200, "dup failed");
        let leaked = unsafe { OwnedFd::from_raw_fd(raw) };
        let probe = format!("test -e /proc/self/fd/{raw} && echo held || echo shed");
        let held = |command: &mut std::process::Command| {
            let output = command.output().expect("sh runs");
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        let mut plain = std::process::Command::new("/bin/sh");
        plain.args(["-c", &probe]);
        assert_eq!(held(&mut plain), "held", "a plain child inherits it");
        let mut only_stdio = std::process::Command::new("/bin/sh");
        only_stdio.args(["-c", &probe]);
        inherit_only_stdio(&mut only_stdio);
        assert_eq!(held(&mut only_stdio), "shed");
        drop(leaked);
    }

    #[test]
    fn a_bounded_read_returns_everything_a_sender_writes_then_closes() {
        // The ordinary case, over a real pipe: the payload arrives whole, and EOF is what
        // ends the read rather than the deadline.
        let (read_end, write_end) = pipe().unwrap();
        let payload = vec![b'z'; 200_000]; // several pipe-fuls, so it takes many reads
        let writer = std::thread::spawn(move || {
            let mut sent = 0;
            while sent < payload.len() {
                // The write end is blocking, which is what a well-behaved clipboard owner
                // does; the reader draining it is what lets this finish.
                let n = unsafe {
                    write(
                        write_end.as_raw_fd(),
                        payload[sent..].as_ptr() as *const c_void,
                        payload.len() - sent,
                    )
                };
                assert!(n > 0);
                sent += n as usize;
            }
            drop(write_end); // EOF
        });
        let got =
            read_to_end_bounded(read_end.as_raw_fd(), Duration::from_secs(10), 1 << 20).unwrap();
        writer.join().unwrap();
        assert_eq!(got.len(), 200_000);
        assert!(got.iter().all(|&b| b == b'z'));
    }

    #[test]
    fn a_sender_that_never_writes_gives_up_instead_of_hanging() {
        // The freeze: a clipboard owner that accepts the transfer and then neither writes
        // nor closes. Without the deadline this blocks forever on the thread that also
        // renders and handles keys, so every tab is gone until SIGKILL. The write end is
        // held open for the whole call, which is precisely why no EOF ever arrives.
        let (read_end, write_end) = pipe().unwrap();
        let start = Instant::now();
        let err = read_to_end_bounded(read_end.as_raw_fd(), Duration::from_millis(80), 1 << 20)
            .expect_err("a silent sender must not read as an empty clipboard");
        let waited = start.elapsed();
        drop(write_end);
        assert!(waited >= Duration::from_millis(70), "it waited its budget");
        assert!(
            waited < Duration::from_secs(2),
            "and gave up, taking {waited:?}"
        );
        assert!(format!("{err}").contains("stopped sending"), "{err}");
    }

    #[test]
    fn a_bounded_read_refuses_a_payload_past_its_cap() {
        // A clipboard owner that streams without end is the other half of the same
        // problem: bounded in time is not bounded in memory.
        let (read_end, write_end) = pipe().unwrap();
        let fd = write_end.as_raw_fd();
        let writer = std::thread::spawn(move || {
            let chunk = vec![b'q'; 4096];
            // Runs until the reader gives up and closes, which makes this EPIPE.
            while unsafe { write(fd, chunk.as_ptr() as *const c_void, chunk.len()) } > 0 {}
            drop(write_end);
        });
        let err = read_to_end_bounded(read_end.as_raw_fd(), Duration::from_secs(10), 64 * 1024)
            .expect_err("an endless sender must be refused");
        drop(read_end);
        writer.join().unwrap();
        assert!(format!("{err}").contains("exceeded"), "{err}");
    }

    /// The buffer-release wait rides on this: a resize sends a `SIGWINCH` per step, during
    /// exactly the wait that decides whether a buffer the compositor may still hold can be
    /// freed. A signal must neither end the wait as "not signalled" nor start it over.
    #[test]
    fn a_signal_storm_neither_cuts_a_bounded_wait_short_nor_stretches_it() {
        use std::os::unix::thread::{JoinHandleExt, RawPthread};
        extern "C" fn interrupt(_: c_int) {}
        unsafe extern "C" {
            fn signal(signum: c_int, handler: usize) -> usize;
            fn pthread_kill(thread: RawPthread, sig: c_int) -> c_int;
        }
        // Ignored by default and sent by nothing else here. A handler, not `SIG_IGN`, is
        // what makes a signal interrupt `poll`.
        const SIGURG: c_int = 23;
        let handler: extern "C" fn(c_int) = interrupt;
        unsafe { signal(SIGURG, handler as usize) };

        let (read_end, write_end) = pipe().unwrap();
        let fd = read_end.as_raw_fd();
        let waiter = std::thread::spawn(move || {
            let start = Instant::now();
            (wait_sync_file(fd, 300), start.elapsed())
        });
        // Interrupt until the wait ends. One that restarted its clock on every signal would
        // never end while this runs, so the loop has a cap of its own.
        let cap = Instant::now() + Duration::from_secs(3);
        while !waiter.is_finished() && Instant::now() < cap {
            unsafe { pthread_kill(waiter.as_pthread_t(), SIGURG) };
            std::thread::sleep(Duration::from_millis(2));
        }
        let (signalled, waited) = waiter.join().unwrap();
        assert!(!signalled, "nothing was written");
        assert!(
            waited >= Duration::from_millis(290),
            "a signal is not a timeout: {waited:?}"
        );
        assert!(
            waited < Duration::from_secs(2),
            "nor a reason to start over: {waited:?}"
        );

        write_some(write_end.as_raw_fd(), b"x").unwrap();
        assert!(wait_sync_file(fd, 0), "a readable fd is a signalled one");
    }

    #[test]
    fn a_nonblocking_write_reports_a_full_pipe_rather_than_stalling() {
        // The property the selection serve rests on: with the pipe full and nobody
        // reading, the write returns 0 instead of parking the event loop. A blocking fd
        // here is what made a large copy into a lazy reader stop the window.
        let (read_end, write_end) = pipe().unwrap();
        set_nonblocking(write_end.as_raw_fd()).unwrap();
        let chunk = vec![b'w'; 64 * 1024];
        let mut total = 0usize;
        let start = Instant::now();
        loop {
            let n = write_some(write_end.as_raw_fd(), &chunk).unwrap();
            if n == 0 {
                break;
            }
            total += n;
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "a pipe nobody reads must fill"
            );
        }
        assert!(total > 0, "it accepted the first writes");
        // And it is a stall, not a failure: draining the reader makes room again.
        let mut sink = [0u8; 4096];
        let n = unsafe { read(read_end.as_raw_fd(), sink.as_mut_ptr() as *mut c_void, 4096) };
        assert!(n > 0);
        assert!(write_some(write_end.as_raw_fd(), &chunk[..4096]).unwrap() > 0);
    }

    #[test]
    fn cmsg_math_matches_one_fd() {
        // On a 64-bit ABI: aligned header is 16, CMSG_LEN(4)=20, CMSG_SPACE(4)=24.
        assert_eq!(cmsg_align(mem::size_of::<CmsgHdr>()), 16);
        assert_eq!(cmsg_len(4), 20);
        assert_eq!(cmsg_space(4), 24);
    }

    #[test]
    fn ok_or_errno_maps_zero_to_ok_and_nonzero_to_a_named_error() {
        assert!(ok_or_errno(0, "DRM_IOCTL_X").is_ok());
        let err = ok_or_errno(-1, "DRM_IOCTL_X").unwrap_err();
        assert!(err.to_string().contains("DRM_IOCTL_X failed: errno"));
    }

    /// The length handed to `read_mapped` is the compositor's claim about a file
    /// the compositor owns. A claim larger than the file must be refused: mapping
    /// it succeeds, and reading the bytes past the end raises SIGBUS, killing the
    /// process where no `Result` can intervene.
    #[test]
    fn read_mapped_refuses_a_length_past_the_end_of_the_file() {
        let path = std::env::temp_dir().join(format!("bnk-read-mapped-{}", std::process::id()));
        std::fs::write(&path, b"keymap").expect("write fixture");
        let file = std::fs::File::open(&path).expect("open fixture");
        let fd = file.as_raw_fd();

        assert_eq!(read_mapped(fd, 6).expect("exact length"), b"keymap");
        assert_eq!(read_mapped(fd, 3).expect("short length"), b"key");
        let err = read_mapped(fd, 4096).expect_err("a length past the end must be refused");
        assert!(err.to_string().contains("holding 6"), "got: {err}");

        std::fs::remove_file(&path).ok();
    }

    // The DRM syncobj ioctls talk straight to the kernel, so their request
    // numbers must match `DRM_IOWR(0xNN, struct)` exactly. These are computed
    // from the struct sizes; pin them against the values a C compiler emits
    // from this machine's `drm.h` (verified against /usr/include/drm/drm.h,
    // where drm_syncobj_handle carries the timeline `point` field = 24 bytes and
    // drm_syncobj_timeline_wait the `deadline_nsec` field = 48 bytes).
    #[test]
    fn drm_syncobj_ioctl_numbers_match_the_abi() {
        assert_eq!(mem::size_of::<DrmSyncobjCreate>(), 8);
        assert_eq!(mem::size_of::<DrmSyncobjDestroy>(), 8);
        assert_eq!(mem::size_of::<DrmSyncobjHandle>(), 24);
        assert_eq!(mem::size_of::<DrmSyncobjTransfer>(), 32);
        assert_eq!(mem::size_of::<DrmSyncobjTimelineWait>(), 48);
        assert_eq!(mem::offset_of!(DrmSyncobjTimelineWait, first_signaled), 32);
        assert_eq!(mem::size_of::<DrmSyncobjEventfd>(), 24);
        assert_eq!(mem::offset_of!(DrmSyncobjEventfd, fd), 16);
        assert_eq!(DRM_IOCTL_SYNCOBJ_CREATE, 0xC008_64BF);
        assert_eq!(DRM_IOCTL_SYNCOBJ_DESTROY, 0xC008_64C0);
        assert_eq!(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, 0xC018_64C1);
        assert_eq!(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, 0xC018_64C2);
        assert_eq!(DRM_IOCTL_SYNCOBJ_TRANSFER, 0xC020_64CC);
        assert_eq!(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, 0xC030_64CA);
        assert_eq!(DRM_IOCTL_SYNCOBJ_EVENTFD, 0xC018_64CF);
        // `struct pollfd` (poll.h): int + short + short.
        assert_eq!(mem::size_of::<PollFd>(), 8);
    }

    #[test]
    fn perf_event_attr_matches_the_abi() {
        assert_eq!(
            mem::size_of::<PerfEventAttr>(),
            usize::try_from(PERF_ATTR_SIZE_VER0).unwrap()
        );
        assert_eq!(mem::offset_of!(PerfEventAttr, config), 8);
        assert_eq!(mem::offset_of!(PerfEventAttr, read_format), 32);
        assert_eq!(mem::offset_of!(PerfEventAttr, flags), 40);
        assert_eq!(mem::offset_of!(PerfEventAttr, wakeup_events), 48);
        assert_eq!(mem::offset_of!(PerfEventAttr, config1), 56);
        assert_eq!(PERF_ATTR_EXCLUDE_KERNEL | PERF_ATTR_EXCLUDE_HV, 0x60);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(SYS_PERF_EVENT_OPEN, 298);
    }

    // A real round-trip against the kernel's DRM syncobj interface: push a
    // signalled fence into a timeline point and pull it back out, the exact
    // plumbing the present path uses to publish a frame's acquire fence and
    // later read a buffer's release fence. No compositor, no GPU submission.
    // Skips on a machine with no render node, where there is nothing to drive.
    #[test]
    fn drm_syncobj_round_trips_a_fence_through_a_timeline_point() {
        let Some(drm) = open_any_render_node() else {
            let app = env!("CARGO_PKG_NAME");
            eprintln!("{app}: no DRM render node; skipping syncobj round-trip");
            return;
        };
        let fd = drm.as_raw_fd();

        // A syncobj born signalled must export an already-signalled sync file;
        // this also covers create(signaled) and export_sync_file on their own.
        let src = drm_syncobj_create(fd, true).expect("create signaled syncobj");
        let signalled = drm_syncobj_export_sync_file(fd, src).expect("export sync file");
        assert!(
            wait_sync_file(signalled.as_raw_fd(), 0),
            "a syncobj created signalled must export a signalled fence",
        );
        // The bounded-wait path (positive timeout) must also see it at once, returning long
        // before the deadline since the fence is already signalled.
        assert!(
            wait_sync_file(signalled.as_raw_fd(), 100),
            "an already-signalled fence must return immediately from a bounded wait",
        );

        // Publish that fence at a timeline point, then read the point back as a
        // fresh sync file; it must survive both transfers still signalled. This
        // exercises import_sync_file, transfer both directions (binary point 0
        // to a timeline point and back), and export_sync_file.
        let timeline = drm_syncobj_create(fd, false).expect("create timeline syncobj");
        let scratch = drm_syncobj_create(fd, false).expect("create scratch syncobj");
        const POINT: u64 = 42;
        drm_syncobj_sync_file_to_point(fd, signalled.as_raw_fd(), timeline, POINT, scratch)
            .expect("publish fence to timeline point");
        let round_tripped = drm_syncobj_point_to_sync_file(fd, timeline, POINT, scratch)
            .expect("read timeline point back as a sync file");
        assert!(
            wait_sync_file(round_tripped.as_raw_fd(), 0),
            "the fence must stay signalled across the timeline round-trip",
        );

        // A point published from the signalled syncobj (a CPU-waited frame's
        // acquire point) reads back signalled, and publishing it again at a later
        // point still works, so the source is not consumed.
        for point in [POINT + 1, POINT + 2] {
            drm_syncobj_signal_point(fd, timeline, point, src).expect("signal point");
            let read = drm_syncobj_point_to_sync_file(fd, timeline, point, scratch)
                .expect("read signalled point back");
            assert!(
                wait_sync_file(read.as_raw_fd(), 0),
                "a point published from the signalled syncobj must read back signalled",
            );
        }
        // Dropping `drm` closes the render node, freeing every syncobj on it.
    }
}
