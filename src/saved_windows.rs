//! Saved windows: each window's tabs kept on disk, so a start after a reboot, a crash or a
//! quit reopens them, each tab in the directory its shell was in, with the command its
//! program said would start it again and, when screens are saved, showing what it last
//! showed.
//!
//! ```text
//!   $XDG_STATE_HOME/bnkterm/windows/    0700
//!     claim        locked while a process claims, creates or forgets a window
//!     3            window 3's tabs                                      0600
//!     3.lock       locked for as long as a process has window 3 open
//!     3.tab7       what tab 7 of window 3 showed                        0600
//! ```
//!
//! The kernel drops a process's locks however the process ends, so a saved window whose
//! lock is free belongs to no running bnkterm, and the next start reopens it. Every file is
//! written beside the old one, flushed to the disk and renamed over it, so a crash or a
//! power loss leaves one of the two whole.
//!
//! Both kinds of file are read whole and used where they lie. Every field sits at a fixed
//! offset or after lengths given up front, so reading a file is checking that the lengths
//! add up to its size, and a path or a screen is a slice of the bytes read. Integers are
//! little-endian.
//!
//! ```text
//!   window file                                  screen file
//!   0       "BNKW"                               0    "BNKS"
//!   4       u8   version, 3                      4    u8   version, 1
//!   5       u8   0                               5    u8   0
//!   6       u16  the tab showing                 6    u16  columns
//!   8       u16  tabs, n                         8    u16  rows
//!   10      n x (u32 screen,                     10   the rows, as the escape
//!                u16 path length,                     sequences that rebuild them
//!                u16 command length,
//!                u128 id)
//!   10+24n  each tab's path, then its command, back to back
//! ```
//!
//! A tab with an empty path is one whose directory was not known, one with an empty
//! command has none, screen 0 is no screen and id 0 no id. A command is laid out as
//! program_resume::Command keeps it. A window file of version 2 has no ids and one of
//! version 1 no command lengths either, and each is read as if they were 0. A file with
//! the right magic and a version this one does not read is left for the version that wrote
//! it. Any other file that does not read is removed.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::num::{NonZeroU32, NonZeroU128};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use crate::program_resume::{COMMAND_MAX, CommandRef};

const WINDOW_MAGIC: &[u8; 4] = b"BNKW";
const SCREEN_MAGIC: &[u8; 4] = b"BNKS";

/// The layout of the window file this version writes. A change takes a new number.
const WINDOW_VERSION: u8 = 3;

/// The window files of the versions before, which it still reads.
const WINDOW_VERSION_2: u8 = 2;
const WINDOW_VERSION_1: u8 = 1;

/// The layout of the screen file this version writes and reads. A change takes a new
/// number.
const SCREEN_VERSION: u8 = 1;

const WINDOW_HEADER: usize = 10;
const TAB_ENTRY: usize = 24;
const TAB_ENTRY_2: usize = 8;
const TAB_ENTRY_1: usize = 6;
const SCREEN_HEADER: usize = 10;

/// The most tabs a window file holds. Each is a shell started at once, so a damaged file
/// must not be able to start thousands of them at every login.
const TABS_MAX: usize = 128;

/// The longest path a tab keeps, which is the most the kernel reports for a working
/// directory.
const PATH_MAX: usize = 4096;

/// The largest window file read: every tab at the longest path and command.
const WINDOW_BYTES_MAX: usize = WINDOW_HEADER + TABS_MAX * (TAB_ENTRY + PATH_MAX + COMMAND_MAX);

/// The most cells a saved screen may have. A screen is rebuilt at its saved size before a
/// byte of it is read, so this bounds what a damaged file can make a start allocate. Far
/// past any display's grid.
const SCREEN_CELLS_MAX: usize = 1 << 20;

/// The widest saved screen. Its history is rebuilt at the saved width before it is
/// rewrapped, so the width bounds what a restore holds: a full scrollback of rows this
/// wide, as a window this wide holds. Wider than any display's grid.
const SCREEN_COLS_MAX: usize = 2048;

/// The largest screen file written or read. A full history of colored text is about a
/// megabyte.
const SCREEN_BYTES_MAX: usize = 64 << 20;

/// The lock taken while windows are claimed, created and forgotten.
const CLAIM_LOCK: &str = "claim";

/// Which saved window: a number unique among the windows of one state directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WindowId(u32);

impl WindowId {
    /// Read the form Display writes: decimal, with no sign and no
    /// leading zero, so one window has one file name.
    pub fn parse(text: &str) -> Option<Self> {
        let id: u32 = text.parse().ok()?;
        (id.to_string() == text).then_some(Self(id))
    }
}

impl fmt::Display for WindowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Which saved screen of a window. Unique among the window's tabs, and kept by a tab for as
/// long as it is open, so a screen file belongs to one tab however the tabs move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScreenKey(NonZeroU32);

impl ScreenKey {
    pub const FIRST: Self = Self(NonZeroU32::MIN);

    /// The key after this one, or None past the last.
    pub fn next(self) -> Option<Self> {
        self.0.checked_add(1).map(Self)
    }

    /// Read the form Display writes, as WindowId::parse does.
    fn parse(text: &str) -> Option<Self> {
        let key: NonZeroU32 = text.parse().ok()?;
        (key.to_string() == text).then_some(Self(key))
    }
}

impl fmt::Display for ScreenKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The variable a tab's shell finds its TabUid in, for as long as the tab is one that
/// comes back.
pub const TAB_ID_VAR: &str = "BNKTERM_TAB_ID";

/// Which tab, among all there have been: 128 random bits a tab is given when it first
/// opens and has again each time it is reopened, so what a shell keeps under it is found
/// by that tab and by no later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TabUid(NonZeroU128);

impl TabUid {
    /// An id no tab has had.
    pub fn generate() -> io::Result<Self> {
        let bits = u128::from_le_bytes(crate::shell_integration::random_bytes()?);
        NonZeroU128::new(bits)
            .map(Self)
            .ok_or_else(|| io::Error::other("the random source gave only zeros"))
    }
}

impl fmt::Display for TabUid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Why a saved file could not be used.
#[derive(Debug)]
pub enum Unreadable {
    /// Written by another version of bnkterm, which may still read it.
    OtherVersion,
    /// Not a file any version reads.
    Damaged,
    /// The file could not be read at all.
    Io(io::Error),
}

impl fmt::Display for Unreadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OtherVersion => f.write_str("saved by another version of bnkterm"),
            Self::Damaged => f.write_str("damaged"),
            Self::Io(error) => error.fmt(f),
        }
    }
}

/// One tab of a saved window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedTab<'a> {
    /// Which tab it is, if it was given an id.
    pub uid: Option<TabUid>,
    /// Its saved screen, if one was saved.
    pub screen: Option<ScreenKey>,
    /// The absolute directory its shell was in, or None when that was not known.
    pub dir: Option<&'a Path>,
    /// What its program said would start it again, if anything did.
    pub command: Option<CommandRef<'a>>,
}

impl<'a> SavedTab<'a> {
    /// Where to reopen the tab: its directory, or the nearest one above it that still
    /// exists. None when its directory was not known.
    pub fn dir_to_open(&self) -> Option<&'a Path> {
        self.dir?.ancestors().find(|dir| dir.is_dir())
    }
}

/// A window's tabs in order and the one that was showing, as its file holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedWindow {
    /// A whole window file, checked when it was made.
    bytes: Vec<u8>,
}

impl SavedWindow {
    /// The file for tabs with the one at active showing. Past the first TABS_MAX tabs none
    /// are kept, and a directory too long for the kernel to have reported is kept as not
    /// known. None when there is no tab.
    pub fn encode(active: usize, tabs: &[SavedTab<'_>]) -> Option<Self> {
        let tabs = tabs.get(..TABS_MAX).unwrap_or(tabs);
        let last = tabs.len().checked_sub(1)?;
        fn path<'a>(tab: &SavedTab<'a>) -> &'a [u8] {
            tab.dir
                .map(|dir| dir.as_os_str().as_bytes())
                .filter(|path| valid_path(path))
                .unwrap_or_default()
        }
        fn command<'a>(tab: &SavedTab<'a>) -> &'a [u8] {
            tab.command.map(CommandRef::bytes).unwrap_or_default()
        }
        let lengths: usize = tabs
            .iter()
            .map(|tab| path(tab).len() + command(tab).len())
            .sum();
        let mut bytes = Vec::with_capacity(WINDOW_HEADER + tabs.len() * TAB_ENTRY + lengths);
        bytes.extend_from_slice(WINDOW_MAGIC);
        bytes.extend_from_slice(&[WINDOW_VERSION, 0]);
        push_u16(&mut bytes, active.min(last));
        push_u16(&mut bytes, tabs.len());
        for tab in tabs {
            let screen = tab.screen.map_or(0, |key| key.0.get());
            bytes.extend_from_slice(&screen.to_le_bytes());
            push_u16(&mut bytes, path(tab).len());
            push_u16(&mut bytes, command(tab).len());
            let uid = tab.uid.map_or(0, |uid| uid.0.get());
            bytes.extend_from_slice(&uid.to_le_bytes());
        }
        for tab in tabs {
            bytes.extend_from_slice(path(tab));
            bytes.extend_from_slice(command(tab));
        }
        Some(Self { bytes })
    }

    /// The window bytes hold, checked whole: the lengths must add up to the size, every
    /// path must be absolute, every command must read, no two tabs may share a screen or
    /// an id, and the tab showing must be one of them.
    pub fn decode(bytes: Vec<u8>) -> Result<Self, Unreadable> {
        if bytes.get(..4) != Some(WINDOW_MAGIC) {
            return Err(Unreadable::Damaged);
        }
        let bytes = match bytes.get(4) {
            Some(&WINDOW_VERSION) => bytes,
            Some(&WINDOW_VERSION_2) => {
                from_older::<TAB_ENTRY_2>(&bytes).ok_or(Unreadable::Damaged)?
            }
            Some(&WINDOW_VERSION_1) => {
                from_older::<TAB_ENTRY_1>(&bytes).ok_or(Unreadable::Damaged)?
            }
            _ => return Err(Unreadable::OtherVersion),
        };
        let window = Self { bytes };
        window.check().ok_or(Unreadable::Damaged)?;
        Ok(window)
    }

    fn check(&self) -> Option<()> {
        let count = self.count()?;
        let table_end = WINDOW_HEADER.checked_add(count.checked_mul(TAB_ENTRY)?)?;
        let entries = self.bytes.get(WINDOW_HEADER..table_end)?;
        let lengths: usize = entries
            .as_chunks::<TAB_ENTRY>()
            .0
            .iter()
            .map(|entry| {
                let entry = tab_entry(entry);
                entry.path_len + entry.command_len
            })
            .sum();
        let well_formed = self.bytes.get(5) == Some(&0)
            && (1..=TABS_MAX).contains(&count)
            && self.active() < count
            && table_end + lengths == self.bytes.len();
        if !well_formed {
            return None;
        }
        let mut screens = HashSet::new();
        let mut uids = HashSet::new();
        let mut at = table_end;
        for entry in entries.as_chunks::<TAB_ENTRY>().0 {
            let TabEntry {
                screen,
                path_len,
                command_len,
                uid,
            } = tab_entry(entry);
            let path = self.bytes.get(at..at + path_len)?;
            let command = self.bytes.get(at + path_len..at + path_len + command_len)?;
            at += path_len + command_len;
            let path_ok = path.is_empty() || valid_path(path);
            let command_ok = command.is_empty() || CommandRef::new(command).is_some();
            let screen_ok = screen.is_none_or(|screen| screens.insert(screen));
            let uid_ok = uid.is_none_or(|uid| uids.insert(uid));
            if !path_ok || !command_ok || !screen_ok || !uid_ok {
                return None;
            }
        }
        Some(())
    }

    fn count(&self) -> Option<usize> {
        u16_at(&self.bytes, 8)
    }

    /// The index of the tab that was showing.
    pub fn active(&self) -> usize {
        u16_at(&self.bytes, 6).unwrap_or(0)
    }

    /// The tabs, in order.
    pub fn tabs(&self) -> impl Iterator<Item = SavedTab<'_>> {
        let count = self.count().unwrap_or(0);
        let table = self
            .bytes
            .get(WINDOW_HEADER..WINDOW_HEADER + count * TAB_ENTRY)
            .unwrap_or_default();
        let mut at = WINDOW_HEADER + count * TAB_ENTRY;
        table.as_chunks::<TAB_ENTRY>().0.iter().map(move |entry| {
            let TabEntry {
                screen,
                path_len,
                command_len,
                uid,
            } = tab_entry(entry);
            let path = self.bytes.get(at..at + path_len).unwrap_or_default();
            let command = self
                .bytes
                .get(at + path_len..at + path_len + command_len)
                .unwrap_or_default();
            at += path_len + command_len;
            SavedTab {
                uid,
                screen,
                dir: (!path.is_empty()).then(|| Path::new(std::ffi::OsStr::from_bytes(path))),
                command: CommandRef::new(command),
            }
        })
    }

    /// The screens the tabs name.
    fn screens(&self) -> HashSet<ScreenKey> {
        self.tabs().filter_map(|tab| tab.screen).collect()
    }
}

/// The little-endian u16 at a byte offset.
fn u16_at(bytes: &[u8], at: usize) -> Option<usize> {
    let field = bytes.get(at..)?.first_chunk::<2>()?;
    Some(usize::from(u16::from_le_bytes(*field)))
}

/// A tab's entry in the table, read.
struct TabEntry {
    screen: Option<ScreenKey>,
    path_len: usize,
    command_len: usize,
    uid: Option<TabUid>,
}

fn tab_entry(entry: &[u8; TAB_ENTRY]) -> TabEntry {
    let &[s0, s1, s2, s3, p0, p1, c0, c1, ref uid @ ..] = entry;
    TabEntry {
        screen: NonZeroU32::new(u32::from_le_bytes([s0, s1, s2, s3])).map(ScreenKey),
        path_len: usize::from(u16::from_le_bytes([p0, p1])),
        command_len: usize::from(u16::from_le_bytes([c0, c1])),
        uid: NonZeroU128::new(u128::from_le_bytes(*uid)).map(TabUid),
    }
}

/// A window file of an older version, whose entries are ENTRY bytes, laid out as this
/// version reads it. Each version added fields to the end of an entry, so the ones an
/// older file lacks are filled in as 0. None when its table does not fit in it.
fn from_older<const ENTRY: usize>(bytes: &[u8]) -> Option<Vec<u8>> {
    let count = u16_at(bytes, 8)?;
    let table_end = WINDOW_HEADER.checked_add(count.checked_mul(ENTRY)?)?;
    let table = bytes.get(WINDOW_HEADER..table_end)?;
    let missing = TAB_ENTRY.saturating_sub(ENTRY);
    let mut upgraded = Vec::with_capacity(bytes.len() + missing * count);
    upgraded.extend_from_slice(WINDOW_MAGIC);
    upgraded.push(WINDOW_VERSION);
    upgraded.extend_from_slice(bytes.get(5..WINDOW_HEADER)?);
    for entry in table.as_chunks::<ENTRY>().0 {
        upgraded.extend_from_slice(entry);
        upgraded.resize(upgraded.len() + missing, 0);
    }
    upgraded.extend_from_slice(bytes.get(table_end..)?);
    Some(upgraded)
}

/// A path a window file keeps: absolute, no longer than the kernel reports, and with no
/// NUL, which no path can hold.
fn valid_path(path: &[u8]) -> bool {
    path.first() == Some(&b'/') && path.len() <= PATH_MAX && !path.contains(&0)
}

fn push_u16(out: &mut Vec<u8>, value: usize) {
    let value = u16::try_from(value).unwrap_or(u16::MAX);
    out.extend_from_slice(&value.to_le_bytes());
}

/// What a tab showed, as its screen file holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedScreen {
    /// A whole screen file, checked when it was made.
    bytes: Vec<u8>,
}

impl SavedScreen {
    /// The file for a grid of cols by rows, with write appending its rows. None when write
    /// appends nothing, or when the grid or the file is past what a reader takes.
    pub fn encode(cols: usize, rows: usize, write: impl FnOnce(&mut Vec<u8>)) -> Option<Self> {
        let (cols16, rows16) = (u16::try_from(cols).ok()?, u16::try_from(rows).ok()?);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(SCREEN_MAGIC);
        bytes.extend_from_slice(&[SCREEN_VERSION, 0]);
        bytes.extend_from_slice(&cols16.to_le_bytes());
        bytes.extend_from_slice(&rows16.to_le_bytes());
        write(&mut bytes);
        let screen = Self { bytes };
        (screen.bytes.len() > SCREEN_HEADER && screen.check()).then_some(screen)
    }

    /// The screen bytes hold, with its grid size checked against the bounds.
    pub fn decode(bytes: Vec<u8>) -> Result<Self, Unreadable> {
        if bytes.get(..4) != Some(SCREEN_MAGIC) {
            return Err(Unreadable::Damaged);
        }
        if bytes.get(4) != Some(&SCREEN_VERSION) {
            return Err(Unreadable::OtherVersion);
        }
        let screen = Self { bytes };
        if screen.check() {
            Ok(screen)
        } else {
            Err(Unreadable::Damaged)
        }
    }

    fn check(&self) -> bool {
        let (cols, rows) = (self.cols(), self.rows());
        self.bytes.len() >= SCREEN_HEADER
            && self.bytes.len() <= SCREEN_BYTES_MAX
            && self.bytes.get(5) == Some(&0)
            && cols > 0
            && rows > 0
            && cols <= SCREEN_COLS_MAX
            && cols * rows <= SCREEN_CELLS_MAX
    }

    /// The grid's width when it was saved.
    pub fn cols(&self) -> usize {
        u16_at(&self.bytes, 6).unwrap_or(0)
    }

    /// The grid's height when it was saved.
    pub fn rows(&self) -> usize {
        u16_at(&self.bytes, 8).unwrap_or(0)
    }

    /// The rows, as the escape sequences that rebuild them.
    pub fn contents(&self) -> &[u8] {
        self.bytes.get(SCREEN_HEADER..).unwrap_or_default()
    }
}

/// Read the file at path whole, refusing one larger than max.
fn read_bounded(path: &Path, max: usize) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    if len > max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "too large"));
    }
    let mut bytes = Vec::with_capacity(len);
    file.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "too large"));
    }
    Ok(bytes)
}

/// The directory saved windows are kept in.
#[derive(Clone, Debug)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    /// The saved windows in dir, made when first claimed from.
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// This user's saved windows, under $XDG_STATE_HOME, or ~/.local/state without it.
    /// None when neither names an absolute directory.
    pub fn from_environment() -> Option<Self> {
        let var = |name| std::env::var_os(name).map(PathBuf::from);
        let state = var("XDG_STATE_HOME")
            .filter(|dir| dir.is_absolute())
            .or_else(|| {
                var("HOME")
                    .filter(|home| home.is_absolute())
                    .map(|home| home.join(".local/state"))
            })?;
        Some(Self::new(state.join("bnkterm/windows")))
    }

    /// The directory, for a message about it.
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Claim every saved window no running bnkterm has open, the most recently saved
    /// first, and at most limit of them.
    pub fn claim_saved(&self, limit: usize) -> io::Result<Vec<Claim>> {
        let _claiming = self.lock_claims()?;
        let mut saved: Vec<_> = fs::read_dir(&self.dir)?
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let id = WindowId::parse(entry.file_name().to_str()?)?;
                let meta = entry.metadata().ok()?;
                meta.is_file().then_some((meta.modified().ok()?, id))
            })
            .collect();
        saved.sort_by(|a, b| b.cmp(a));
        let mut claims = Vec::new();
        for (_, id) in saved {
            if claims.len() == limit {
                break;
            }
            claims.extend(self.try_claim(id)?);
        }
        Ok(claims)
    }

    /// Claim saved window id, or None when it is open elsewhere or not saved.
    pub fn claim(&self, id: WindowId) -> io::Result<Option<Claim>> {
        let _claiming = self.lock_claims()?;
        if !self.window(id).is_file() {
            return Ok(None);
        }
        self.try_claim(id)
    }

    /// claim, tried again for a while. A child a parallel test forks holds a copy of every
    /// lock this process has open until the child execs, so a window let go here can stay
    /// held for a moment.
    #[cfg(test)]
    pub(crate) fn claim_when_free(&self, id: WindowId) -> Option<Claim> {
        (0..2000).find_map(|_| {
            let claim = self.claim(id).ok().flatten();
            if claim.is_none() {
                thread::sleep(std::time::Duration::from_millis(1));
            }
            claim
        })
    }

    /// claim_saved, tried again for a while until it claims count windows, as
    /// claim_when_free is.
    #[cfg(test)]
    pub(crate) fn claim_saved_when_free(&self, limit: usize, count: usize) -> Vec<Claim> {
        let mut claims = Vec::new();
        for _ in 0..2000 {
            claims = self.claim_saved(limit).unwrap_or_default();
            if claims.len() == count {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(1));
        }
        claims
    }

    /// Claim a new window, saved from its first write on. It takes the lowest number no
    /// saved window and no open window has.
    pub fn create(&self) -> io::Result<Claim> {
        let _claiming = self.lock_claims()?;
        for id in (1..=u32::MAX).map(WindowId) {
            if self.window(id).exists() {
                continue;
            }
            if let Some(claim) = self.try_claim(id)? {
                return Ok(claim);
            }
        }
        Err(io::Error::other("every window number is taken"))
    }

    /// The lock on window id, taken without waiting. The lock file is made when it is
    /// missing, so a window that has never been written can be held too.
    fn try_claim(&self, id: WindowId) -> io::Result<Option<Claim>> {
        let lock = open_private(&self.lock_file(id))?;
        match lock.try_lock() {
            Ok(()) => Ok(Some(Claim {
                store: self.clone(),
                id,
                _lock: lock,
            })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error),
        }
    }

    /// Wait for and take the lock that orders claiming, creating and forgetting, making the
    /// directory first when it is missing.
    fn lock_claims(&self) -> io::Result<File> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.dir)?;
        fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700))?;
        let lock = open_private(&self.dir.join(CLAIM_LOCK))?;
        lock.lock()?;
        Ok(lock)
    }

    fn window(&self, id: WindowId) -> PathBuf {
        self.dir.join(id.to_string())
    }

    /// The tabs saved for window id, whoever holds it.
    pub(crate) fn read(&self, id: WindowId) -> Result<SavedWindow, Unreadable> {
        let bytes =
            read_bounded(&self.window(id), WINDOW_BYTES_MAX).map_err(|error| {
                match error.kind() {
                    io::ErrorKind::InvalidData => Unreadable::Damaged,
                    _ => Unreadable::Io(error),
                }
            })?;
        SavedWindow::decode(bytes)
    }

    fn lock_file(&self, id: WindowId) -> PathBuf {
        self.dir.join(format!("{id}.lock"))
    }

    fn screen(&self, id: WindowId, key: ScreenKey) -> PathBuf {
        self.dir.join(format!("{id}.tab{key}"))
    }

    /// Every screen file of window id with its key, and every file left half written
    /// beside it or beside the window's own file, with None.
    fn screen_files(&self, id: WindowId) -> io::Result<Vec<(Option<ScreenKey>, PathBuf)>> {
        let window = id.to_string();
        let mut files = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(rest) = name.to_str().and_then(|name| name.strip_prefix(&window)) else {
                continue;
            };
            let found = match rest.strip_suffix(".new") {
                Some("") => Some(None),
                Some(rest) => rest
                    .strip_prefix(".tab")
                    .and_then(ScreenKey::parse)
                    .map(|_| None),
                None => rest
                    .strip_prefix(".tab")
                    .and_then(ScreenKey::parse)
                    .map(Some),
            };
            if let Some(key) = found {
                files.push((key, entry.path()));
            }
        }
        Ok(files)
    }
}

/// A file only this user can read and write, made when missing.
fn open_private(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
}

fn remove_if_there(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// A window this process has open. It holds the window's lock until it is dropped, which
/// leaves the saved tabs for the next start, or forgotten, which removes them.
#[derive(Debug)]
pub struct Claim {
    store: Store,
    id: WindowId,
    _lock: File,
}

impl Claim {
    pub fn id(&self) -> WindowId {
        self.id
    }

    /// The tabs saved for this window.
    pub fn read(&self) -> Result<SavedWindow, Unreadable> {
        self.store.read(self.id)
    }

    /// Where this window's screens are read from.
    pub fn screens(&self) -> SavedScreens {
        SavedScreens {
            store: self.store.clone(),
            id: self.id,
        }
    }

    /// Write bytes over the file at path: beside it, flushed to the disk, then renamed
    /// over it.
    fn replace(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut new = path.as_os_str().to_owned();
        new.push(".new");
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&new)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&new, path)
    }

    /// Remove this window's screen files that keep does not name, and any file left half
    /// written.
    fn prune(&self, keep: &HashSet<ScreenKey>) -> io::Result<()> {
        for (key, path) in self.store.screen_files(self.id)? {
            if key.is_none_or(|key| !keep.contains(&key)) {
                remove_if_there(&path)?;
            }
        }
        Ok(())
    }

    /// Make the renames into the directory last through a power loss.
    fn sync_dir(&self) -> io::Result<()> {
        File::open(&self.store.dir)?.sync_all()
    }

    /// Remove this window's saved tabs and screens, so no later start reopens it. The
    /// screens go first: a crash partway leaves a window that reopens without them, never
    /// screens no window names.
    pub fn forget(self) -> io::Result<()> {
        let _claiming = self.store.lock_claims()?;
        self.prune(&HashSet::new())?;
        remove_if_there(&self.store.window(self.id))?;
        remove_if_there(&self.store.lock_file(self.id))
    }
}

/// Where a claimed window's screens are read from, while the claim itself is with its
/// Saver.
#[derive(Clone, Debug)]
pub struct SavedScreens {
    store: Store,
    id: WindowId,
}

impl SavedScreens {
    /// The screen saved under key, or None when there is none this version reads.
    pub fn read(&self, key: ScreenKey) -> Option<SavedScreen> {
        let bytes = read_bounded(&self.store.screen(self.id, key), SCREEN_BYTES_MAX).ok()?;
        SavedScreen::decode(bytes).ok()
    }
}

/// How a window's saving ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// The window's files stay for the next start.
    Keep,
    /// The window's files are removed.
    Forget,
}

/// A window's files, written on a thread of their own so a slow disk never holds up the
/// window. What is queued while a write is under way is written together after it, the
/// newest of each file only.
pub struct Saver {
    jobs: mpsc::Sender<Job>,
    thread: Option<thread::JoinHandle<()>>,
}

enum Job {
    Window(SavedWindow),
    Screen(ScreenKey, Option<SavedScreen>),
    End(Ending),
    #[cfg(test)]
    Wait(mpsc::Sender<()>),
}

impl Saver {
    /// Start saving the window claim holds, which the saving thread holds from here on.
    /// Screen files kept names the screens still wanted, or None for none: the others, and
    /// anything left half written, are removed first.
    pub fn start(claim: Claim, kept: Option<&SavedWindow>) -> io::Result<Self> {
        let keep = kept.map(SavedWindow::screens).unwrap_or_default();
        let (jobs, queue) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("bnkterm-save".into())
            .spawn(move || save(claim, keep, queue))?;
        Ok(Self {
            jobs,
            thread: Some(thread),
        })
    }

    /// Write the window's tabs, and remove the screens they no longer name.
    pub fn window(&self, window: SavedWindow) {
        let _ = self.jobs.send(Job::Window(window));
    }

    /// Write a screen, or with None remove it.
    pub fn screen(&self, key: ScreenKey, screen: Option<SavedScreen>) {
        let _ = self.jobs.send(Job::Screen(key, screen));
    }

    /// Wait until everything queued so far is written.
    #[cfg(test)]
    pub fn wait(&self) {
        let (done, written) = mpsc::channel();
        if self.jobs.send(Job::Wait(done)).is_ok() {
            let _ = written.recv();
        }
    }

    /// Write what is queued, then keep or forget the window, and wait for both.
    pub fn end(mut self, ending: Ending) {
        let _ = self.jobs.send(Job::End(ending));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The saving thread: each turn takes everything queued, newest file wins.
fn save(claim: Claim, keep: HashSet<ScreenKey>, queue: mpsc::Receiver<Job>) {
    let mut failing = false;
    let mut report = |what: &str, result: io::Result<()>| match result {
        Ok(()) => failing = false,
        Err(error) if !failing => {
            failing = true;
            eprintln!("bnkterm: cannot {what}: {error}");
        }
        Err(_) => {}
    };
    report("tidy this window's saved screens", claim.prune(&keep));
    while let Ok(first) = queue.recv() {
        let mut window = None;
        let mut screens: Vec<(ScreenKey, Option<SavedScreen>)> = Vec::new();
        // The screens queued after the newest window. A tab opened since is not in that
        // window yet, and its screen is kept for the window that names it.
        let mut newer = HashSet::new();
        let mut ending = None;
        #[cfg(test)]
        let mut waiting = Vec::new();
        for job in std::iter::once(first).chain(std::iter::from_fn(|| queue.try_recv().ok())) {
            match job {
                Job::Window(queued) => {
                    window = Some(queued);
                    newer.clear();
                }
                Job::Screen(key, screen) => {
                    screens.retain(|(queued, _)| *queued != key);
                    screens.push((key, screen));
                    newer.insert(key);
                }
                Job::End(end) => ending = Some(end),
                #[cfg(test)]
                Job::Wait(done) => waiting.push(done),
            }
        }
        if ending == Some(Ending::Forget) {
            report("forget this window's tabs", claim.forget());
            return;
        }
        report(
            "save this window's tabs",
            write(&claim, window, screens, newer),
        );
        #[cfg(test)]
        for done in waiting {
            let _ = done.send(());
        }
        if ending.is_some() {
            return;
        }
    }
}

/// Write the screens, then the window, then remove the screens the window names no
/// longer, except those in newer. A file that cannot be written (a full disk refusing a
/// long history) holds back none of the others; the first error is the one returned.
fn write(
    claim: &Claim,
    window: Option<SavedWindow>,
    screens: Vec<(ScreenKey, Option<SavedScreen>)>,
    newer: HashSet<ScreenKey>,
) -> io::Result<()> {
    if window.is_none() && screens.is_empty() {
        return Ok(());
    }
    let mut result = Ok(());
    for (key, screen) in screens {
        let path = claim.store.screen(claim.id, key);
        result = result.and(match screen {
            Some(screen) => claim.replace(&path, &screen.bytes),
            None => remove_if_there(&path),
        });
    }
    if let Some(window) = window {
        let mut keep = window.screens();
        keep.extend(newer);
        let written = claim.replace(&claim.store.window(claim.id), &window.bytes);
        result = result.and(written.and_then(|()| claim.prune(&keep)));
    }
    result.and(claim.sync_dir())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use crate::program_resume::Command;
    use crate::saved_windows::*;
    use crate::testutil::ScratchDir;

    fn store(scratch: &ScratchDir) -> Store {
        Store::new(scratch.path().join("windows"))
    }

    fn key(n: u32) -> ScreenKey {
        ScreenKey(NonZeroU32::new(n).expect("not zero"))
    }

    fn uid(n: u128) -> TabUid {
        TabUid(NonZeroU128::new(n).expect("not zero"))
    }

    fn window(dirs: &[Option<&str>], active: usize) -> SavedWindow {
        let tabs: Vec<_> = dirs
            .iter()
            .map(|dir| SavedTab {
                uid: None,
                screen: None,
                dir: dir.map(Path::new),
                command: None,
            })
            .collect();
        SavedWindow::encode(active, &tabs).expect("a tab")
    }

    fn dirs(window: &SavedWindow) -> Vec<Option<PathBuf>> {
        window
            .tabs()
            .map(|tab| tab.dir.map(Path::to_path_buf))
            .collect()
    }

    fn ids(claims: &[Claim]) -> Vec<String> {
        claims.iter().map(|claim| claim.id().to_string()).collect()
    }

    fn files(store: &Store) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(&store.dir)
            .expect("listed")
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .collect();
        names.sort();
        names
    }

    fn screen(text: &str) -> SavedScreen {
        SavedScreen::encode(80, 24, |out| out.extend_from_slice(text.as_bytes())).expect("fits")
    }

    /// A window of a tab per key, each saving its screen as that key.
    fn screened(keys: &[u32]) -> SavedWindow {
        let tabs: Vec<_> = keys
            .iter()
            .map(|&n| SavedTab {
                uid: None,
                screen: Some(key(n)),
                dir: None,
                command: None,
            })
            .collect();
        SavedWindow::encode(0, &tabs).expect("tabs")
    }

    /// One turn of the saving thread, run here: every job queued before it woke, then
    /// its end. It starts out keeping the screens keep names.
    fn one_turn(claim: Claim, keep: &[u32], jobs: Vec<Job>) {
        let (queue, queued) = std::sync::mpsc::channel();
        for job in jobs.into_iter().chain([Job::End(Ending::Keep)]) {
            queue.send(job).expect("queued");
        }
        save(claim, keep.iter().map(|&n| key(n)).collect(), queued);
    }

    /// Wait for the saving thread to write what was queued, by ending it.
    fn written(saver: Saver) {
        saver.end(Ending::Keep);
    }

    /// A new window in store, saved as window and let go.
    fn saved(store: &Store, window: SavedWindow) -> WindowId {
        let claim = store.create().expect("a window");
        let id = claim.id();
        let saver = Saver::start(claim, None).expect("saving");
        saver.window(window);
        written(saver);
        id
    }

    #[test]
    fn a_window_reads_back_as_it_was_written() {
        let odd =
            std::ffi::OsStr::from_bytes(b"/home/user/a b\n%41\t\x7f\xff/bl\xc3\xa5b\xc3\xa6r");
        let args = ["prog", "--resume", "it's a; $(b)"].map(str::to_string);
        let command = Command::new("/home/user/projects", &args).expect("a command");
        let tabs = [
            SavedTab {
                uid: Some(uid(1)),
                screen: Some(key(3)),
                dir: Some(Path::new("/home/user/projects")),
                command: None,
            },
            SavedTab {
                uid: None,
                screen: None,
                dir: Some(Path::new(odd)),
                command: None,
            },
            SavedTab {
                uid: Some(uid(u128::MAX)),
                screen: Some(key(9)),
                dir: None,
                command: Some(command.view()),
            },
        ];
        let saved = SavedWindow::encode(1, &tabs).expect("a window");
        let read = SavedWindow::decode(saved.bytes.clone()).expect("reads back");
        assert_eq!(read.active(), 1);
        assert_eq!(read.tabs().collect::<Vec<_>>(), tabs);
        let word = "blåbær".as_bytes();
        assert!(
            read.bytes.windows(word.len()).any(|w| w == word),
            "a path is kept as its bytes"
        );
    }

    #[test]
    fn a_window_is_written_within_what_a_reader_takes() {
        let long = format!("/{}", "a".repeat(PATH_MAX));
        let tabs = [
            SavedTab {
                uid: None,
                screen: None,
                dir: Some(Path::new(&long)),
                command: None,
            },
            SavedTab {
                uid: None,
                screen: None,
                dir: Some(Path::new("relative")),
                command: None,
            },
        ];
        let saved = SavedWindow::encode(5, &tabs).expect("a window");
        assert_eq!(
            dirs(&saved),
            [None, None],
            "a path no directory can have is kept as not known"
        );
        assert_eq!(saved.active(), 1, "the tab showing is one that exists");
        assert_eq!(SavedWindow::encode(0, &[]), None, "no tab is no window");

        let many = vec![SavedTab::default(); TABS_MAX + 10];
        let saved = SavedWindow::encode(0, &many).expect("a window");
        assert_eq!(saved.tabs().count(), TABS_MAX, "at most TABS_MAX tabs");
        assert!(SavedWindow::decode(saved.bytes).is_ok());
    }

    #[test]
    fn a_damaged_window_file_reads_as_damaged_and_another_version_as_that() {
        let good = SavedWindow::encode(
            0,
            &[SavedTab {
                uid: None,
                screen: Some(key(1)),
                dir: Some(Path::new("/a")),
                command: None,
            }],
        )
        .expect("a window")
        .bytes;
        let damaged =
            |bytes: Vec<u8>| matches!(SavedWindow::decode(bytes), Err(Unreadable::Damaged));
        let changed = |at: usize, value: u8| {
            let mut bytes = good.clone();
            bytes[at] = value;
            bytes
        };
        assert!(SavedWindow::decode(good.clone()).is_ok());
        assert!(matches!(
            SavedWindow::decode(changed(4, WINDOW_VERSION + 1)),
            Err(Unreadable::OtherVersion)
        ));
        assert!(
            damaged(b"bnkterm window 1\ntab /a\n".to_vec()),
            "not this format"
        );
        assert!(damaged(Vec::new()));
        assert!(damaged(good[..good.len() - 1].to_vec()), "cut short");
        assert!(damaged([good.as_slice(), b"x"].concat()), "a byte too many");
        assert!(damaged(changed(6, 1)), "showing a tab past the last");
        assert!(damaged(changed(8, 0)), "no tab");
        assert!(damaged(changed(14, 3)), "a path running past the end");
        assert!(
            damaged(changed(WINDOW_HEADER + TAB_ENTRY, b'a')),
            "a relative path"
        );
        let two = SavedWindow::encode(
            0,
            &[SavedTab {
                uid: None,
                screen: Some(key(4)),
                dir: None,
                command: None,
            }; 2],
        )
        .expect("two tabs");
        assert!(damaged(two.bytes), "two tabs sharing one screen");
        let two = SavedWindow::encode(
            0,
            &[SavedTab {
                uid: Some(uid(4)),
                ..SavedTab::default()
            }; 2],
        )
        .expect("two tabs");
        assert!(damaged(two.bytes), "two tabs sharing one id");

        let args = ["ls".to_string()];
        let command = Command::new("/", &args).expect("a command");
        let with_command = SavedWindow::encode(
            0,
            &[SavedTab {
                uid: None,
                screen: None,
                dir: None,
                command: Some(command.view()),
            }],
        )
        .expect("a window")
        .bytes;
        let mut relative = with_command.clone();
        let cwd_at = WINDOW_HEADER + TAB_ENTRY + 2;
        relative[cwd_at] = b'a';
        assert!(
            damaged(relative),
            "a command starting in a relative directory"
        );
    }

    #[test]
    fn a_window_saved_before_tabs_had_ids_reads_without_them() {
        // Version 2: no ids in the table.
        let args = ["ls".to_string()];
        let command = Command::new("/", &args).expect("a command");
        let command_bytes = command.view().bytes();
        let command_len = u16::try_from(command_bytes.len()).expect("short");
        let mut second = b"BNKW\x02\x00\x01\x00\x02\x00".to_vec();
        second.extend_from_slice(&[3, 0, 0, 0, 2, 0, 0, 0]);
        second.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        second.extend_from_slice(&command_len.to_le_bytes());
        second.extend_from_slice(b"/a");
        second.extend_from_slice(command_bytes);
        let read = SavedWindow::decode(second.clone()).expect("reads");
        assert_eq!(read.active(), 1);
        assert_eq!(
            read.tabs().collect::<Vec<_>>(),
            [
                SavedTab {
                    uid: None,
                    screen: Some(key(3)),
                    dir: Some(Path::new("/a")),
                    command: None,
                },
                SavedTab {
                    command: Some(command.view()),
                    ..SavedTab::default()
                },
            ]
        );
        assert!(
            matches!(
                SavedWindow::decode(second[..second.len() - 1].to_vec()),
                Err(Unreadable::Damaged)
            ),
            "cut short"
        );
    }

    #[test]
    fn a_window_saved_before_tabs_had_commands_reads_without_them() {
        // Version 1: no command lengths in the table.
        let mut first = b"BNKW\x01\x00\x01\x00\x02\x00".to_vec();
        first.extend_from_slice(&[3, 0, 0, 0, 2, 0]);
        first.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        first.extend_from_slice(b"/a");
        let read = SavedWindow::decode(first.clone()).expect("reads");
        assert_eq!(read.active(), 1);
        let tabs: Vec<_> = read.tabs().collect();
        assert_eq!(
            tabs,
            [
                SavedTab {
                    uid: None,
                    screen: Some(key(3)),
                    dir: Some(Path::new("/a")),
                    command: None,
                },
                SavedTab::default()
            ]
        );
        assert!(
            matches!(
                SavedWindow::decode(first[..first.len() - 1].to_vec()),
                Err(Unreadable::Damaged)
            ),
            "cut short"
        );
        assert!(matches!(
            SavedWindow::decode(first[..WINDOW_HEADER + 4].to_vec()),
            Err(Unreadable::Damaged)
        ));
    }

    #[test]
    fn a_screen_reads_back_as_it_was_written_within_its_bounds() {
        let saved = SavedScreen::encode(132, 43, |out| out.extend_from_slice(b"\x1b[1mhi\r\n"))
            .expect("fits");
        let read = SavedScreen::decode(saved.bytes.clone()).expect("reads back");
        assert_eq!((read.cols(), read.rows()), (132, 43));
        assert_eq!(read.contents(), b"\x1b[1mhi\r\n");

        assert_eq!(
            SavedScreen::encode(80, 24, |_| {}),
            None,
            "nothing to show is no screen"
        );
        assert_eq!(SavedScreen::encode(0, 24, |out| out.push(b'x')), None);
        assert_eq!(
            SavedScreen::encode(70_000, 1, |out| out.push(b'x')),
            None,
            "wider than the file can say"
        );
        assert_eq!(
            SavedScreen::encode(2048, 1024, |out| out.push(b'x')),
            None,
            "more cells than a reader rebuilds"
        );
        assert_eq!(
            SavedScreen::encode(4096, 16, |out| out.push(b'x')),
            None,
            "wider than a reader rebuilds a history at"
        );
        for (cols, rows) in [(u16::MAX, u16::MAX), (u16::MAX, 16)] {
            let mut huge = saved.bytes.clone();
            huge[6..8].copy_from_slice(&cols.to_le_bytes());
            huge[8..10].copy_from_slice(&rows.to_le_bytes());
            assert!(
                matches!(SavedScreen::decode(huge), Err(Unreadable::Damaged)),
                "a damaged size of {cols} by {rows} is not rebuilt"
            );
        }
    }

    #[test]
    fn a_tab_whose_directory_is_gone_reopens_in_the_nearest_one_left() {
        let scratch = ScratchDir::new("saved-nearest");
        let gone = scratch.path().join("gone/deeper");
        let tab = SavedTab {
            uid: None,
            screen: None,
            dir: Some(&gone),
            command: None,
        };
        assert_eq!(tab.dir_to_open(), Some(scratch.path()));
        assert_eq!(SavedTab::default().dir_to_open(), None);
    }

    #[test]
    fn a_window_open_in_a_running_process_is_not_reopened() {
        let scratch = ScratchDir::new("saved-claim");
        let store = store(&scratch);
        let id = saved(&store, window(&[Some("/a")], 0));
        let held = store.claim_when_free(id).expect("free");
        // A second process: a lock taken through another open file is refused the same way.
        let other = Store::new(store.dir.clone());
        assert!(other.claim_saved(16).expect("scan").is_empty());
        assert!(other.claim(id).expect("by id").is_none());
        assert_ne!(other.create().expect("a window of its own").id(), id);

        drop(held);
        let claims = other.claim_saved_when_free(16, 1);
        assert_eq!(
            ids(&claims),
            [id.to_string()],
            "a process that ended lets it go"
        );
        let read = claims[0].read().expect("reads");
        assert_eq!(dirs(&read), [Some(PathBuf::from("/a"))]);
    }

    #[test]
    fn saved_windows_are_reopened_newest_first_and_up_to_the_limit() {
        let scratch = ScratchDir::new("saved-order");
        let store = store(&scratch);
        let ages = [30, 10, 20];
        for age in ages {
            let id = saved(&store, window(&[Some("/a")], 0));
            let at = SystemTime::now() - Duration::from_secs(age);
            File::options()
                .write(true)
                .open(store.window(id))
                .and_then(|file| file.set_modified(at))
                .expect("dated");
        }
        fs::create_dir(store.dir.join("4")).expect("a directory where a window could be");
        assert_eq!(ids(&store.claim_saved_when_free(16, 3)), ["2", "3", "1"]);
        assert_eq!(ids(&store.claim_saved_when_free(2, 2)), ["2", "3"]);
    }

    #[test]
    fn a_screen_queued_after_its_window_waits_for_one_that_names_it() {
        let scratch = ScratchDir::new("saved-turn");
        let store = store(&scratch);
        let claim = store.create().expect("a window");
        let id = claim.id();
        // A tab opened after the window was queued, and its screen queued too, before the
        // saving thread got to either.
        let jobs = vec![
            Job::Window(screened(&[1])),
            Job::Screen(key(1), Some(screen("one"))),
            Job::Screen(key(2), Some(screen("two"))),
        ];
        one_turn(claim, &[], jobs);
        assert_eq!(
            files(&store),
            ["1", "1.lock", "1.tab1", "1.tab2", CLAIM_LOCK]
        );

        // A tab closed after its screen was queued.
        let claim = store.claim_when_free(id).expect("free again");
        let jobs = vec![
            Job::Screen(key(2), Some(screen("two"))),
            Job::Window(screened(&[1])),
        ];
        one_turn(claim, &[1, 2], jobs);
        assert_eq!(files(&store), ["1", "1.lock", "1.tab1", CLAIM_LOCK]);
    }

    #[test]
    fn a_screen_that_cannot_be_written_holds_back_nothing_else() {
        let scratch = ScratchDir::new("saved-partial");
        let store = store(&scratch);
        let claim = store.create().expect("a window");
        let (id, screens) = (claim.id(), claim.screens());
        // Where the first screen goes, a directory no file can be renamed over.
        fs::create_dir(store.screen(id, key(1))).expect("in the way");
        let tabs = [("/a", 1), ("/b", 2)].map(|(dir, n)| SavedTab {
            uid: None,
            screen: Some(key(n)),
            dir: Some(Path::new(dir)),
            command: None,
        });
        let jobs = vec![
            Job::Screen(key(1), Some(screen("one"))),
            Job::Screen(key(2), Some(screen("two"))),
            Job::Window(SavedWindow::encode(0, &tabs).expect("tabs")),
        ];
        one_turn(claim, &[1], jobs);
        assert_eq!(screens.read(key(2)), Some(screen("two")));
        let read = store.read(id).expect("the tabs, written all the same");
        assert_eq!(
            dirs(&read),
            [Some(PathBuf::from("/a")), Some(PathBuf::from("/b"))]
        );
    }

    #[test]
    fn screens_are_written_beside_their_window_and_go_when_no_tab_names_them() {
        let scratch = ScratchDir::new("saved-screens");
        let store = store(&scratch);
        let claim = store.create().expect("a window");
        let (id, screens) = (claim.id(), claim.screens());
        let saver = Saver::start(claim, None).expect("saving");
        saver.screen(key(1), Some(screen("one")));
        saver.screen(key(2), Some(screen("old")));
        saver.screen(key(2), Some(screen("two")));
        saver.window(screened(&[1, 2]));
        written(saver);
        assert_eq!(
            files(&store),
            ["1", "1.lock", "1.tab1", "1.tab2", CLAIM_LOCK]
        );
        assert_eq!(
            screens.read(key(2)),
            Some(screen("two")),
            "the newest one queued"
        );

        let claim = store.claim_when_free(id).expect("free again");
        let kept = claim.read().expect("reads");
        fs::write(store.dir.join("1.tab9.new"), b"half").expect("a write cut short");
        fs::write(
            store.dir.join("1.tab7"),
            b"a tab closed before its window was saved",
        )
        .expect("left over");
        let saver = Saver::start(claim, Some(&kept)).expect("saving");
        saver.screen(key(3), Some(screen("three")));
        written(saver);
        assert_eq!(
            files(&store),
            ["1", "1.lock", "1.tab1", "1.tab2", "1.tab3", CLAIM_LOCK],
            "what the window does not name is removed when it is reopened"
        );

        let claim = store.claim_when_free(id).expect("free again");
        let saver = Saver::start(claim, Some(&kept)).expect("saving");
        saver.screen(key(1), None);
        saver.window(screened(&[2]));
        written(saver);
        assert_eq!(files(&store), ["1", "1.lock", "1.tab2", CLAIM_LOCK]);
    }

    #[test]
    fn a_forgotten_window_is_gone_for_every_later_start() {
        let scratch = ScratchDir::new("saved-forget");
        let store = store(&scratch);
        let claim = store.create().expect("a window");
        let id = claim.id();
        let saver = Saver::start(claim, None).expect("saving");
        saver.screen(key(1), Some(screen("one")));
        saver.window(window(&[Some("/a")], 0));
        written(saver);
        let claim = store.claim_when_free(id).expect("free");
        let saver = Saver::start(claim, None).expect("saving");
        saver.end(Ending::Forget);
        assert!(store.claim_saved(16).expect("scan").is_empty());
        assert!(store.claim(id).expect("by id").is_none());
        assert_eq!(files(&store), [CLAIM_LOCK]);
    }

    #[test]
    fn saved_windows_are_private_to_the_user() {
        let scratch = ScratchDir::new("saved-private");
        let store = store(&scratch);
        let claim = store.create().expect("a window");
        let id = claim.id();
        let saver = Saver::start(claim, None).expect("saving");
        saver.screen(key(1), Some(screen("secret")));
        let tab = SavedTab {
            uid: None,
            screen: Some(key(1)),
            dir: None,
            command: None,
        };
        saver.window(SavedWindow::encode(0, &[tab]).expect("a window"));
        written(saver);
        let mode = |path: &Path| fs::metadata(path).expect("there").permissions().mode() & 0o777;
        assert_eq!(mode(&store.dir), 0o700);
        assert_eq!(mode(&store.window(id)), 0o600);
        assert_eq!(mode(&store.lock_file(id)), 0o600);
        assert_eq!(mode(&store.screen(id, key(1))), 0o600);
    }

    #[test]
    fn a_window_number_is_read_only_in_the_form_it_is_written() {
        assert_eq!(
            WindowId::parse("12").map(|id| id.to_string()),
            Some("12".into())
        );
        for text in ["", "012", "+1", "-1", "1.lock", "x"] {
            assert_eq!(WindowId::parse(text), None, "{text:?}");
        }
        assert_eq!(ScreenKey::parse("0"), None, "screen 0 is no screen");
        assert_eq!(ScreenKey::parse("7"), Some(key(7)));
    }
}
