//! Live terminal tabs between the Wayland window shell and per-tab cores.
//!
//! The main thread remains the sole owner of every parser and grid. Each core has
//! one gather thread and PTY, while this manager owns stable identities, active-tab
//! routing, a shared pump budget, and child teardown.
//!
//! ```text
//!                        Tabs (main thread)
//!                  active index / stable TabId
//!                    /          |          \
//!       TerminalCore(0) TerminalCore(1) TerminalCore(2)
//!          | gatherer       | gatherer       | gatherer
//!          v                v                v
//!        shell            shell            shell
//!
//!   input/frame/title -> active core only
//!   pump/resize/poll  -> every core
//! ```

use std::os::fd::RawFd;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use crate::app::layout::{TerminalGeometry, WindowLayout};
use crate::app::message::ToWindow;
use crate::app::terminal::{PumpOutcome, TerminalCore};
use crate::color::Theme;
use crate::config::{ShellStartupConfig, TabBarConfig};
use crate::error::Result;
use crate::gather::GatherEnd;
use crate::keymode::Dir;
use crate::notice::{Notice, Phase};
use crate::platform::freetype::Fonts;
use crate::platform::host::Hostname;
use crate::platform::verdict::Refusal;
use crate::program_resume::CommandPattern;
use crate::pty::{Launch, Target, ZombieChild};
use crate::render::display::DisplayList;
use crate::saved_windows::{
    SavedScreen, SavedScreens, SavedTab, SavedWindow, ScreenKey, TAB_ID_VAR, TabUid,
};
use crate::shell_integration::Shell;
use crate::tab_bar::{self, BarGeom, Lift, Marker, Slot, TabLabel};

/// One global gather budget per event-loop turn. Foreground output is parsed
/// first; background tabs rotate through whatever remains.
const GATHER_TIME_BUDGET: Duration = Duration::from_millis(2);
const GATHER_BYTE_BUDGET: usize = 1024 * 1024;

/// Stable identity for a tab across opens and closes. Indices may move;
/// identities do not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct TabId(u64);

/// One managed terminal and its stable identity.
struct TabEntry {
    id: TabId,
    core: TerminalCore,
    /// Which saved screen is this tab's, for as long as it is open.
    screen: ScreenKey,
    /// Which tab this is each time it is reopened, in a window that is saved.
    uid: Option<TabUid>,
}

/// What changed in the tabs as saved since the window last asked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SavedChanges {
    /// A tab opened, closed, moved or shown, a shell changed directory, a program
    /// reported how to start it again, or a reopened tab's offer was answered.
    pub(super) tabs: bool,
    /// A tab closed because its shell ended, or a program that reported how to start it
    /// again ended.
    pub(super) ended: bool,
    /// Output changed a tab's screen since the screen was last saved.
    pub(super) screens: bool,
}

/// A tab drag in progress. The tab is held by identity, not index, because a
/// background tab's shell can exit mid-drag and shift every index under us; an id is
/// immune (the dragged tab is always the active one, so the reorder keeps it active).
///
/// `press_x`, `grab_dx`, and `left` are all device pixels. `lifted` stays false until
/// the pointer has travelled past the lift threshold, so a press that never moves far
/// enough is a plain click, not a lift. `grab_dx` is where inside the block the tab
/// was grabbed; `left` is the block's current (clamped) floating left edge, valid once
/// `lifted`.
struct TabDrag {
    id: TabId,
    press_x: i32,
    grab_dx: i32,
    left: i32,
    lifted: bool,
}

/// The app-shell owner of terminal tabs.
pub(super) struct Tabs {
    entries: Vec<TabEntry>,
    active: usize,
    next_id: u64,
    /// Starting index for the background portion of the next pump turn.
    pump_cursor: usize,
    /// Closed PTY children that have not become waitable yet.
    reaping: Vec<ZombieChild>,
    /// A title, tab count, or selection change requires rebuilding the future bar.
    bar_dirty: bool,
    /// Cell-space layout shared by painting and pointer hit testing.
    bar_slots: Vec<Slot>,
    /// The strip's device-pixel geometry, set by the window each resize (`None`
    /// until the first one, which always precedes a paint that shows the bar).
    bar_geom: Option<BarGeom>,
    /// A mouse drag-to-reorder in flight, if any. Owns the whole gesture: the pointer
    /// only converts a surface coordinate to device x and hands it over.
    drag: Option<TabDrag>,
    /// Strip appearance and layout, the source of truth for `layout`/`fill_bar`.
    cfg: TabBarConfig,
    /// The configured grid colours.
    theme: Rc<Theme>,
    /// This machine's name, handed to every tab's grid for judging `file:` links.
    hostname: Hostname,
    /// How every shell this session spawns is started. Held here because a tab opened an
    /// hour in has to start the way the first one did, integration shims included.
    launch: Launch,
    /// When a shell's own startup is slow enough to say so. Held beside `launch` for the
    /// same reason: it is a property of the session, not of a tab.
    shell_startup: ShellStartupConfig,
    /// The transient corner notice, when one stands. Window-level rather than per-core
    /// because it is chrome over the window, and because the tab it speaks for is the
    /// one that just opened, which is the active one by the time it is raised.
    notice: Option<Notice>,
    /// Messages already translated from per-core facts into window actions.
    outbox: Vec<ToWindow>,
    /// What changed in the tabs as saved since the window last asked, but for screens
    /// and answered offers, which each core keeps for itself.
    saved_changes: SavedChanges,
    /// The saved screen the next tab opened takes.
    next_screen: ScreenKey,
    /// Whether every tab gets an id it is reopened with, as the tabs of a window that is
    /// saved do.
    lasting: bool,
    /// Whether every tab keeps what its programs report would start them again, as the
    /// tabs of a window that is saved do.
    keep_commands: bool,
    /// The shell a reopened tab's command is typed in for, when one it can be written for.
    shell: Option<Shell>,
    /// The commands a reopened tab runs without asking.
    unasked: Vec<CommandPattern>,
}

impl Tabs {
    /// Wrap the initial terminal core as tab zero, under the given strip config, with the
    /// launch every tab in this session starts its shell with and the budget a shell's own
    /// startup is held to.
    pub(super) fn new(
        mut core: TerminalCore,
        cfg: TabBarConfig,
        theme: Rc<Theme>,
        hostname: Hostname,
        launch: Launch,
        shell_startup: ShellStartupConfig,
    ) -> Self {
        let mut tabs = Self {
            entries: Vec::new(),
            active: 0,
            next_id: 0,
            pump_cursor: 0,
            reaping: Vec::new(),
            bar_dirty: false,
            bar_slots: Vec::new(),
            bar_geom: None,
            drag: None,
            cfg,
            theme,
            hostname,
            launch,
            shell_startup,
            notice: None,
            outbox: Vec::new(),
            saved_changes: SavedChanges::default(),
            next_screen: ScreenKey::FIRST,
            lasting: false,
            keep_commands: false,
            shell: None,
            unasked: Vec::new(),
        };
        core.set_hostname(tabs.hostname.clone());
        let id = tabs.allocate_id();
        let screen = tabs.allocate_screen();
        tabs.entries.push(TabEntry {
            id,
            core,
            screen,
            uid: None,
        });
        tabs
    }

    /// Give every tab whose shell starts from here on an id it is reopened with, told to
    /// its shell.
    pub(super) fn keep_ids(&mut self) {
        self.lasting = true;
    }

    /// The id of a tab whose shell is about to start: the one it was saved with, or a new
    /// one. None when tabs get none, whatever it was saved with.
    fn uid_or_new(&self, saved: Option<TabUid>) -> Option<TabUid> {
        if !self.lasting {
            return None;
        }
        saved.or_else(|| {
            TabUid::generate()
                .map_err(|error| eprintln!("bnkterm: a tab gets no id: {error}"))
                .ok()
        })
    }

    /// How a tab's shell starts: the session's launch, with the tab's id when it has one.
    /// A shell on the Flatpak host is not told it.
    fn launch_for(&self, uid: Option<TabUid>) -> Launch {
        match uid {
            Some(uid) if self.launch.target() == Target::Local => {
                self.launch.with_var(TAB_ID_VAR, &uid.to_string())
            }
            _ => self.launch.clone(),
        }
    }

    /// Keep what the programs in every tab opened from here on report would start them
    /// again, and type a reopened tab's command in written for shell: at once for one
    /// unasked matches, and once the user answers for any other. Nothing is kept without
    /// a shell.
    pub(super) fn keep_commands(&mut self, shell: Option<Shell>, unasked: Vec<CommandPattern>) {
        // A command is only ever offered written for a shell, so a tab whose shell has no
        // integration keeps none and gives its shell no token.
        self.keep_commands = shell.is_some();
        self.shell = shell;
        self.unasked = unasked;
    }

    /// Spawn the first tab's shell, once the window has its granted size, in dir when one
    /// is given. Later tabs get theirs from open; both go through the session's launch,
    /// which is why neither caller has to know them.
    pub(super) fn spawn_active_shell(&mut self, dir: Option<&Path>) -> Result<(usize, usize)> {
        let uid = self.uid_or_new(self.entries[self.active].uid);
        let launch = self.launch_for(uid);
        let entry = &mut self.entries[self.active];
        let dims = entry.core.spawn_shell(&launch, dir, self.keep_commands)?;
        entry.uid = uid;
        self.saved_changes.tabs = true;
        Ok(dims)
    }

    /// Reopen the saved window: the first tab's shell in this window's first tab, the rest
    /// in tabs opened beside it, each in its directory and, given screens, showing what it
    /// showed, and show the tab that was showing. A tab saved with a command starts in the
    /// command's directory and types the command in at its first prompt. Every tab keeps
    /// its saved screen and its id. A later tab whose shell cannot start is left out and
    /// said so; the first one's error is the window's, as for a window opened fresh.
    pub(super) fn reopen(
        &mut self,
        saved: &SavedWindow,
        screens: Option<&SavedScreens>,
        geom: TerminalGeometry,
        window_focused: bool,
    ) -> Result<(usize, usize)> {
        // A tab with no saved screen takes one past every saved one, so no two tabs
        // share one.
        if let Some(last) = saved.tabs().filter_map(|tab| tab.screen).max() {
            self.next_screen = last.next().unwrap_or(ScreenKey::FIRST);
        }
        let mut tabs = saved.tabs();
        let first = tabs.next().unwrap_or_default();
        let first_key = first.screen.unwrap_or_else(|| self.allocate_screen());
        let (dir, prepare) = self.reopening(&first, screens);
        if let Some(entry) = self.entries.get_mut(self.active) {
            entry.screen = first_key;
            entry.uid = first.uid;
            prepare(&mut entry.core);
        }
        let dims = self.spawn_active_shell(dir)?;
        let mut opened = vec![self.active_id()];
        for tab in tabs {
            let screen = tab.screen.unwrap_or_else(|| self.allocate_screen());
            let (dir, prepare) = self.reopening(&tab, screens);
            let id = self.open_as(geom, window_focused, dir, screen, tab.uid, prepare);
            if let Err(error) = &id {
                eprintln!("bnkterm: could not reopen a tab: {error}");
            }
            opened.push(id.ok());
        }
        if let Some(&Some(id)) = opened.get(saved.active()) {
            self.select(id, window_focused);
        }
        Ok(dims)
    }

    /// Where a saved tab's shell starts, and what its core is given before it does: the
    /// screen it showed, given screens, and its command, when it has one, it starts where
    /// the command does, and the tab keeps commands. A command whose directory is gone is
    /// not offered. A command runs without asking only when a pattern matches it and it
    /// starts where the tab's shell was: the report names its directory, and a forged one
    /// could pick a directory whose config the program then reads. Both paths are compared
    /// as saved, as /proc and the program resolved them, so a link is not followed.
    fn reopening<'a>(
        &self,
        tab: &SavedTab<'a>,
        screens: Option<&SavedScreens>,
    ) -> (Option<&'a Path>, impl FnOnce(&mut TerminalCore) + use<'a>) {
        let restored = tab.screen.and_then(|key| screens?.read(key));
        let offer = tab
            .command
            .filter(|command| self.keep_commands && command.cwd().is_dir())
            .zip(self.shell)
            .map(|(command, shell)| {
                let listed = self.unasked.iter().any(|p| p.matches(command.argv()));
                (command, shell, listed && tab.dir == Some(command.cwd()))
            });
        let shell_dir = tab.dir;
        let dir = match offer {
            Some((command, ..)) => Some(command.cwd()),
            None => tab.dir_to_open(),
        };
        let prepare = move |core: &mut TerminalCore| {
            if let Some(restored) = &restored {
                core.restore_screen(restored);
            }
            if let Some((command, shell, unasked)) = offer {
                core.offer(command.to_command(), shell, unasked, shell_dir);
            }
        };
        (dir, prepare)
    }

    /// The tabs as they are saved: each tab's id and its shell's directory in order, the
    /// tab showing, the command each tab's program reported, and with screens, the screen
    /// each tab's is saved as. None with no tab.
    pub(super) fn saved(&self, screens: bool) -> Option<SavedWindow> {
        let tabs: Vec<_> = self
            .entries
            .iter()
            .map(|entry| SavedTab {
                uid: entry.uid,
                screen: screens.then_some(entry.screen),
                dir: entry.core.saved_dir(),
                command: entry.core.saved_command(),
            })
            .collect();
        SavedWindow::encode(self.active, &tabs)
    }

    /// What changed in the tabs as saved since the last call.
    pub(super) fn take_saved_changes(&mut self) -> SavedChanges {
        let mut changes = std::mem::take(&mut self.saved_changes);
        for entry in &mut self.entries {
            changes.tabs |= entry.core.take_offer_change();
            changes.screens |= entry.core.has_unsaved_screen();
        }
        changes
    }

    /// Hand save every screen output has changed since it was last saved: its key, and
    /// what it shows, or None when nothing on it is kept.
    pub(super) fn save_screens(&mut self, mut save: impl FnMut(ScreenKey, Option<SavedScreen>)) {
        for entry in &mut self.entries {
            if entry.core.has_unsaved_screen() {
                save(entry.screen, entry.core.save_screen());
            }
        }
    }

    /// A screen no tab holds: the one after the last given out, from the first again past
    /// the largest.
    fn allocate_screen(&mut self) -> ScreenKey {
        let mut key = self.next_screen;
        while self.entries.iter().any(|entry| entry.screen == key) {
            key = key.next().unwrap_or(ScreenKey::FIRST);
        }
        self.next_screen = key.next().unwrap_or(ScreenKey::FIRST);
        key
    }

    /// Number of live tabs.
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no terminal remains (the window is shutting down).
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The one-row tab bar is hidden for the byte-identical single-tab path.
    pub(super) fn shows_bar(&self) -> bool {
        self.len() >= 2
    }

    /// The visible terminal core.
    pub(super) fn active(&self) -> &TerminalCore {
        &self.entries[self.active].core
    }

    /// The visible terminal core, mutably.
    pub(super) fn active_mut(&mut self) -> &mut TerminalCore {
        &mut self.entries[self.active].core
    }

    /// The visible tab's stable identity.
    pub(super) fn active_id(&self) -> Option<TabId> {
        self.entries.get(self.active).map(|entry| entry.id)
    }

    /// Open a live shell at the current geometry, in dir when one is given. Existing tabs
    /// are not touched until PTY and gatherer startup both succeed.
    pub(super) fn open(
        &mut self,
        geom: TerminalGeometry,
        window_focused: bool,
        dir: Option<&Path>,
    ) -> Result<TabId> {
        let screen = self.allocate_screen();
        self.open_as(geom, window_focused, dir, screen, None, |_| {})
    }

    /// Open, as the tab whose saved screen is screen and whose id is uid, or a new one when
    /// it has none, with its core given what prepare gives it before its shell starts.
    fn open_as(
        &mut self,
        geom: TerminalGeometry,
        window_focused: bool,
        dir: Option<&Path>,
        screen: ScreenKey,
        uid: Option<TabUid>,
        prepare: impl FnOnce(&mut TerminalCore),
    ) -> Result<TabId> {
        let mut core = TerminalCore::new(false, geom);
        core.set_theme(Rc::clone(&self.theme));
        core.set_hostname(self.hostname.clone());
        prepare(&mut core);
        let uid = self.uid_or_new(uid);
        if let Err(error) = core.spawn_shell(&self.launch_for(uid), dir, self.keep_commands) {
            if let Some(child) = core.into_child() {
                self.reaping.push(child);
            }
            return Err(error);
        }
        core.focus(window_focused)?;

        if !self.is_empty() {
            self.active_mut().focus(false)?;
            self.active_mut().drop_hover();
            self.active_mut().acknowledge_program_status();
        }
        let id = self.allocate_id();
        self.entries.push(TabEntry {
            id,
            core,
            screen,
            uid,
        });
        // A drag holds the active tab, which the new one replaces.
        self.drag = None;
        self.active = self.entries.len() - 1;
        self.saved_changes.tabs = true;
        self.bar_dirty = true;
        self.rebuild_bar();
        self.queue_active_title();
        Ok(id)
    }

    /// Add a tab on a static demo grid under `title`. Not [`open`](Self::open),
    /// which spawns a shell and would put the environment into the picture.
    #[cfg(test)]
    pub(super) fn push_demo_tab(&mut self, geom: TerminalGeometry, title: &str) {
        let mut core = TerminalCore::new(true, geom);
        core.set_theme(Rc::clone(&self.theme));
        core.set_hostname(self.hostname.clone());
        core.feed_test_bytes(format!("\x1b]2;{title}\x07").as_bytes());
        let id = self.allocate_id();
        let screen = self.allocate_screen();
        self.entries.push(TabEntry {
            id,
            core,
            screen,
            uid: None,
        });
        self.bar_dirty = true;
        self.rebuild_bar();
    }

    /// Close `id`, repairing the active index and handing its child to the zombie
    /// sweep. Returns true when this removed the last tab.
    pub(super) fn close(&mut self, id: TabId, window_focused: bool) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return self.entries.is_empty();
        };
        let was_active = index == self.active;
        let entry = self.entries.remove(index);
        if let Some(child) = entry.core.into_child() {
            self.reaping.push(child);
        }
        self.saved_changes.tabs = true;
        self.bar_dirty = true;
        // A drag cannot outlive its own tab, nor the bar itself once a single tab
        // remains and there is nowhere left to drop. A *background* close leaves the
        // drag alone: it holds an id, so it simply continues against the new run.
        if self.drag.as_ref().is_some_and(|drag| drag.id == id) || !self.shows_bar() {
            self.drag = None;
        }

        if self.is_empty() {
            self.active = 0;
            self.pump_cursor = 0;
            self.bar_slots.clear();
            self.outbox.push(ToWindow::Closed);
            return true;
        }

        if index < self.active {
            self.active -= 1;
        } else if was_active {
            // The old right neighbor shifted into `index`; if there was none, use
            // the new last entry.
            self.active = index.min(self.entries.len() - 1);
            let _ = self.active_mut().focus(window_focused);
            self.active_mut().acknowledge_program_status();
            self.active_mut().dirty = true;
            self.queue_active_title();
        }
        self.pump_cursor %= self.entries.len();
        self.rebuild_bar();
        false
    }

    /// Select a tab by stable identity. Returns whether the active tab changed.
    pub(super) fn select(&mut self, id: TabId, window_focused: bool) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        if index == self.active {
            return false;
        }
        let _ = self.active_mut().focus(false);
        // The pointer stays with the window, so a background tab has nothing under it.
        self.active_mut().drop_hover();
        // Whatever finished while this tab was on screen has been seen.
        self.active_mut().acknowledge_program_status();
        // A drag holds the active tab, which this one replaces.
        self.drag = None;
        self.active = index;
        let _ = self.active_mut().focus(window_focused);
        self.active_mut().acknowledge_program_status();
        self.active_mut().dirty = true;
        self.saved_changes.tabs = true;
        self.bar_dirty = true;
        self.rebuild_bar();
        self.queue_active_title();
        true
    }

    /// Select the tab one slot along, wrapping at both edges.
    pub(super) fn cycle(&mut self, dir: Dir, window_focused: bool) -> bool {
        if self.len() < 2 {
            return false;
        }
        let step = match dir {
            Dir::Prev => self.entries.len() - 1,
            Dir::Next => 1,
        };
        let index = (self.active + step) % self.entries.len();
        let id = self.entries[index].id;
        self.select(id, window_focused)
    }

    /// Move the active tab to `index` (clamped to the run), sliding the tabs in
    /// between over to fill the gap, and keep it active wherever it lands. Returns
    /// whether the order actually changed. This is the one reorder primitive: the
    /// keyboard's adjacent [`move_active`](Self::move_active) is a wrapper on it, and
    /// a mouse drag hands it an arbitrary landing slot. The tab's content is
    /// untouched; only the bar reflows.
    pub(super) fn move_active_to(&mut self, index: usize) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let target = index.min(self.entries.len() - 1);
        if target == self.active {
            return false;
        }
        // Remove-and-insert (not a swap): a non-adjacent move must preserve the
        // order of every tab it slides past. For an adjacent move it reduces to the
        // swap the keyboard reorder used to do.
        let entry = self.entries.remove(self.active);
        self.entries.insert(target, entry);
        self.active = target;
        self.saved_changes.tabs = true;
        self.bar_dirty = true;
        self.rebuild_bar();
        true
    }

    /// Reorder the active tab one slot along, keeping it the active tab. Unlike
    /// selection (which cycles), an edge move is a no-op. Returns whether the order
    /// changed. The tab's content is untouched; only the bar reflows.
    pub(super) fn move_active(&mut self, dir: Dir) -> bool {
        if self.len() < 2 {
            return false;
        }
        let target = match dir {
            Dir::Prev if self.active > 0 => self.active - 1,
            Dir::Next if self.active + 1 < self.entries.len() => self.active + 1,
            _ => return false,
        };
        self.move_active_to(target)
    }

    /// Arm a drag on tab `id`, pressed at device-x `x`. Selection has already made it
    /// the active tab (the pointer path selects on press); this only records where in
    /// the block the grab landed so the float can track the pointer. The tab does not
    /// lift until [`drag_to`](Self::drag_to) sees the pointer cross the threshold, so a
    /// press that never moves stays a plain click. A no-op before the first resize (no
    /// geometry) or for an unknown id.
    pub(super) fn begin_drag(&mut self, id: TabId, x: i32) {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return;
        };
        let Some(bar) = self.bar_geom else {
            return;
        };
        let Some(left) = self.bar_slots.get(index).map(|slot| bar.block_left(slot)) else {
            return;
        };
        self.drag = Some(TabDrag {
            id,
            press_x: x,
            grab_dx: x - left,
            left,
            lifted: false,
        });
    }

    /// Advance a live drag to device-x `x`: lift the tab once the pointer has passed
    /// the threshold, float its block under the grab point (clamped to the run), and
    /// reorder when the block's own centre crosses into a new slot. Geometry is read
    /// fresh each call, so a resize or a background tab exiting mid-drag is absorbed
    /// rather than remembered wrongly. A no-op with no drag armed or no geometry.
    pub(super) fn drag_to(&mut self, x: i32) {
        let Some(mut drag) = self.drag.take() else {
            return;
        };
        let Some(bar) = self.bar_geom else {
            return;
        };
        if !drag.lifted {
            // The threshold is half a cell: enough that a click's jitter never lifts
            // the tab, far below the half-block a reorder needs, so it can only gate
            // the lift, never the landing. `metrics.w` is device pixels and already
            // tracks DPI, so this is HiDPI-correct with no extra plumbing.
            let threshold = (bar.metrics.w / 2).max(1);
            if (x - drag.press_x).abs() <= threshold {
                self.drag = Some(drag);
                return;
            }
            drag.lifted = true;
        }
        let pitch = bar.pitch(&self.bar_slots).max(1);
        // A resize since the press can have shrunk the pitch below the grab offset;
        // keep the grip inside the block so the float cannot invert.
        let grab = drag.grab_dx.clamp(0, pitch - 1);
        let n = self.bar_slots.len() as i32;
        // Clamp the float to the run: the tab pins at the ends instead of sliding into
        // the slack, so it can never be dragged somewhere it cannot land.
        let max_left = bar.pad + (n - 1).max(0) * pitch;
        let left = (x - grab).clamp(bar.pad, max_left);
        if left != drag.left {
            drag.left = left;
            self.bar_dirty = true;
        }
        let want = tab_bar::drop_index(&self.bar_slots, &bar, left);
        self.drag = Some(drag);
        // The dragged tab is always the active one, so its current slot is `active`;
        // move only when its centre has crossed into a different block.
        if let Some(want) = want
            && want != self.active
        {
            self.move_active_to(want);
        }
    }

    /// End a drag, letting the tab settle from its float back into its block. Keyed by
    /// the caller off the pressed button, so a release anywhere (even dragged off the
    /// grid) ends it. A no-op when no drag was in flight.
    pub(super) fn end_drag(&mut self) {
        if self.drag.take().is_some() {
            self.bar_dirty = true;
        }
    }

    /// Whether a drag is in flight (armed or lifted), so the pointer routes motion here
    /// instead of to the grid beneath the strip.
    pub(super) fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Apply the window's current geometry eagerly to every tab so background
    /// output always wraps at the true width, and adopt the strip rectangle the
    /// window computed for this size and top/bottom placement.
    pub(super) fn resize_all(&mut self, layout: WindowLayout) {
        let grid = layout.terminal;
        for entry in &mut self.entries {
            entry.core.resize(grid);
            debug_assert_eq!(entry.core.dimensions(), (grid.cols, grid.rows));
        }
        self.bar_geom = Some(BarGeom {
            metrics: grid.metrics,
            label: layout.label_metrics,
            surface_width: grid.width as i32,
            pad: grid.pad,
            y: layout.bar_y,
            h: layout.bar_h,
        });
        self.rebuild_bar();
    }

    /// Every gatherer wake fd, in entry order, for the app's reusable poll set.
    pub(super) fn gather_fds(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.entries.iter().filter_map(|entry| entry.core.poll_fd())
    }

    /// The PTY master of every tab that still owes its child bytes, so the wait ends when
    /// one of them makes room. Empty in the steady state: a write that the kernel took in
    /// full leaves nothing queued, so this registers nothing and costs nothing.
    pub(super) fn write_fds(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.entries
            .iter()
            .filter_map(|entry| entry.core.write_fd())
    }

    /// Push each tab's queued output as far as its child will take it. Every tab, not
    /// just the visible one: a background shell waiting on a paste is owed those bytes
    /// whether or not it is on screen.
    pub(super) fn pump_writes(&mut self) -> Result<()> {
        for entry in &mut self.entries {
            if entry.core.wants_write() {
                entry.core.pump_writes()?;
            }
        }
        Ok(())
    }

    /// Pump the active tab first, then background tabs from a rotating cursor,
    /// sharing one byte/time budget across the whole turn.
    pub(super) fn pump_all(&mut self, window_focused: bool) -> Result<bool> {
        self.sweep_zombies();
        if self.is_empty() {
            return Ok(false);
        }

        let deadline = Instant::now() + GATHER_TIME_BUDGET;
        let mut remaining = GATHER_BYTE_BUDGET;
        let mut more = false;
        let mut ended = Vec::new();

        let active = self.active;
        let outcome = self.entries[active].core.pump(remaining, deadline)?;
        remaining = remaining.saturating_sub(outcome.bytes);
        more |= outcome.more;
        if let Some(end) = outcome.end {
            ended.push((self.entries[active].id, end));
        }
        self.note_settle(active, outcome.bytes, outcome.more)?;

        // Background tabs share whatever the foreground left of the turn's budget.
        // Under a sustained foreground flood the active tab can consume it all, so
        // hidden grids pause parsing until the flood eases or the user switches
        // (their per-tab gather pools keep draining and then backpressure the
        // child, so no output is lost — only its display is deferred). This is the
        // intended foreground-first bias, not a stall to fix.
        let len = self.entries.len();
        let start = self.pump_cursor % len;
        for offset in 0..len {
            if remaining == 0 || Instant::now() >= deadline {
                break;
            }
            let index = (start + offset) % len;
            if index == active {
                continue;
            }
            let PumpOutcome {
                bytes,
                more: tab_more,
                end,
            } = self.entries[index].core.pump(remaining, deadline)?;
            remaining = remaining.saturating_sub(bytes);
            more |= tab_more;
            self.note_settle(index, bytes, tab_more)?;
            if let Some(end) = end {
                ended.push((self.entries[index].id, end));
            }
        }
        self.pump_cursor = (self.pump_cursor + 1) % len;

        // Read the startup measurements while their cores are still here: a shell that
        // marks its prompt and exits in the same turn (a startup script, or `exit` typed
        // into a slow shell) is closed below, and taking this afterwards would lose it.
        self.raise_slow_startup_notice();
        // Preserve final title/selection messages before an ended core is removed.
        self.route_core_outboxes();
        for (id, end) in ended {
            if let GatherEnd::ReadError(errno) = end {
                eprintln!("bnkterm: tab PTY read failed: errno {errno}");
            }
            self.close(id, window_focused);
            self.saved_changes.ended = true;
        }
        self.sweep_zombies();

        more |= self.entries.iter().any(|entry| entry.core.has_pending());
        Ok(more)
    }

    /// Raise the corner notice for any tab whose shell has just reached its first prompt
    /// slower than the budget allows.
    ///
    /// Every core is asked, not only the active one: a tab opened and switched away from
    /// still answers, and its shell was still slow. The last one to answer in a turn wins
    /// the corner, which only arises when two tabs open in the same few milliseconds.
    fn raise_slow_startup_notice(&mut self) {
        for index in 0..self.entries.len() {
            let Some(took) = self.entries[index].core.take_startup_time() else {
                continue;
            };
            if let Some(notice) = Notice::shell_startup(took, &self.shell_startup) {
                self.notice = Some(notice);
                // Chrome draws over the active tab's frame, so that is the core whose
                // repaint puts it on screen — whichever tab's shell was the slow one.
                self.mark_dirty();
            }
        }
    }

    /// Advance the notice: repaint through its fade, and drop it once the fade is done.
    ///
    /// A standing notice needs nothing — its colours are the same as last frame's — so
    /// only the fade and its end mark the frame dirty. Without that, the hold would
    /// repaint every loop turn for no visible difference.
    fn tick_notice_if_due(&mut self, now: Instant) {
        let Some(phase) = self.notice.as_ref().map(|notice| notice.phase(now)) else {
            return;
        };
        match phase {
            Phase::Holding => return,
            Phase::Fading(_) => {}
            Phase::Gone => self.notice = None,
        }
        self.mark_dirty();
    }

    /// The notice the window should paint, if one stands.
    pub(super) fn notice(&self) -> Option<&Notice> {
        self.notice.as_ref()
    }

    /// A `file:` link judged on the Flatpak host was refused. Every tab's shell runs on
    /// that host, so every tab's anchors to it take the refusal, and the corner notice
    /// says why.
    pub(super) fn host_link_refused(&mut self, url: &str, refusal: Refusal) {
        for entry in &mut self.entries {
            entry.core.refuse_link(url, refusal);
        }
        self.notice = Some(Notice::link_refused(refusal, &self.shell_startup));
        self.mark_dirty();
    }

    /// Drain and route every core's outbound facts, then return the translated
    /// window actions accumulated so far. The buffer is handed out (leaving the outbox
    /// empty); the caller returns it via [`reclaim_outbox`](Self::reclaim_outbox) after
    /// acting on it, so its capacity is not thrown away each pump.
    pub(super) fn take_outbox(&mut self) -> Vec<ToWindow> {
        self.route_core_outboxes();
        std::mem::take(&mut self.outbox)
    }

    /// Take back the emptied outbox buffer after the caller has acted on it, keeping
    /// its capacity for the next pump. Nothing queues during the window-side drain, so
    /// the outbox is empty here and simply adopts the returned buffer; in the
    /// impossible case a message did arrive, it is kept and the spare buffer dropped.
    pub(super) fn reclaim_outbox(&mut self, drained: Vec<ToWindow>) {
        if self.outbox.is_empty() {
            self.outbox = drained;
        }
    }

    /// Whether the active grid or future tab bar needs a frame.
    pub(super) fn needs_frame(&self) -> bool {
        if self.is_empty() {
            return false;
        }
        // A child mid-frame under synchronized output holds the *whole* frame back, tab
        // strip included: the strip is composed over the same grid, so painting it would
        // put exactly the half-drawn screen on display that the child asked us to avoid.
        if self.active_holds_frame() {
            return false;
        }
        self.entries
            .get(self.active)
            .is_some_and(|entry| entry.core.dirty)
            || self.bar_dirty
    }

    /// Whether the visible child is mid-frame under `?2026`.
    fn active_holds_frame(&self) -> bool {
        self.entries
            .get(self.active)
            .is_some_and(|entry| entry.core.holds_frame())
    }

    /// Carry every timer to now: the visible tab's visual ones (blink, synchronized hold,
    /// bell, scrollbar) and the notice, then each tab's settled resize and the check of a
    /// command it waits to offer. Hidden tabs get only those two: their bars are frozen
    /// where they were and their holds are cleared on the turn that brings them back,
    /// before the next wait is computed.
    ///
    /// Pairs with [`Self::next_deadline`]. Keeping the two adjacent is the point: a
    /// deadline with no matching service clamps the event loop to 1 ms wakes.
    pub(super) fn service_due(&mut self, now: Instant) -> Result<()> {
        if let Some(entry) = self.entries.get_mut(self.active) {
            entry.core.service_due(now);
        }
        self.tick_notice_if_due(now);
        // Every tab, not just the visible one: a window resize reflowed all their grids,
        // so all of them owe their shell the debounced winsize (`TIOCSWINSZ`).
        for entry in &mut self.entries {
            entry.core.flush_winsize_if_due(now)?;
            entry.core.check_offer_if_due(now)?;
        }
        Ok(())
    }

    /// The soonest moment the event loop must wake for, or `None` when nothing is armed
    /// and it can block indefinitely. `frame_pending` says a compositor frame callback is
    /// outstanding, which carries both fades on its own.
    pub(super) fn next_deadline(&self, now: Instant, frame_pending: bool) -> Option<Instant> {
        let active = self.entries.get(self.active);
        // An outstanding frame callback already paces the two fades: the compositor
        // brings the loop back for the next step, and a wake of our own would only beat
        // it there and find a frame it may not paint.
        let paced = |at: Option<Instant>| at.filter(|_| !frame_pending);
        [
            active.and_then(|entry| entry.core.next_deadline()),
            paced(active.and_then(|entry| entry.core.scrollbar_retry_at())),
            paced(self.notice.as_ref().and_then(|notice| notice.retry_at(now))),
            self.entries
                .iter()
                .filter_map(|entry| entry.core.winsize_deadline())
                .min(),
            self.entries
                .iter()
                .filter_map(|entry| entry.core.offer_check_at())
                .min(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Mark the visible terminal for repaint.
    pub(super) fn mark_dirty(&mut self) {
        if let Some(entry) = self.entries.get_mut(self.active) {
            entry.core.dirty = true;
        }
    }

    /// Clear frame dirtiness after a successful present, and note what the frame showed.
    pub(super) fn clear_dirty(&mut self) {
        if let Some(entry) = self.entries.get_mut(self.active) {
            entry.core.dirty = false;
        }
        for (index, entry) in self.entries.iter_mut().enumerate() {
            entry.core.presented(index == self.active);
        }
        self.bar_dirty = false;
    }

    /// Compose the visible terminal's display list, then the tab strip over it. The
    /// strip's labels are the proportional interface font, so `fonts` is threaded to
    /// [`tab_bar::fill_bar`] to measure and fit them. `link_preview` shows the hovered
    /// link's preview.
    pub(super) fn fill_frame_list(
        &self,
        out: &mut DisplayList,
        strings: &mut Vec<String>,
        fonts: &Fonts,
        link_preview: bool,
    ) {
        self.active().fill_frame_list(out, strings, link_preview);
        if self.shows_bar()
            && let Some(bar) = &self.bar_geom
        {
            // A lifted drag resolves to the slot its id now sits in (a background
            // close may have shifted it) plus the block's floating left edge.
            let lift = self
                .drag
                .as_ref()
                .filter(|drag| drag.lifted)
                .and_then(|drag| {
                    let slot = self.entries.iter().position(|entry| entry.id == drag.id)?;
                    Some(Lift {
                        slot,
                        left: drag.left,
                    })
                });
            tab_bar::fill_bar(out, strings, &self.bar_slots, bar, &self.cfg, fonts, lift);
        }
    }

    /// Stable tab identity under a cell column in the bar.
    pub(super) fn tab_at_bar_col(&self, col: usize) -> Option<TabId> {
        let index = tab_bar::hit_test(&self.bar_slots, col)?;
        self.entries.get(index).map(|entry| entry.id)
    }

    /// Allocate a stable identity for a newly opened core.
    fn allocate_id(&mut self) -> TabId {
        let id = TabId(self.next_id);
        // A u64 counter cannot realistically be exhausted (2^64 opens), so wrap
        // instead of carrying a panic on an overflow that can never be reached.
        self.next_id = self.next_id.wrapping_add(1);
        id
    }

    /// Queue the active title after a switch/open/active close.
    fn queue_active_title(&mut self) {
        let title = self.active().title().to_string();
        self.outbox.push(ToWindow::Title(title));
    }

    /// Everything a tab has to re-derive from the world outside its byte stream, hung
    /// off the pump so a tab that says nothing costs nothing.
    ///
    /// The tty's mode is re-read on **every batch** that carried bytes. It is one
    /// `TCGETS` against a batch that just cost a parse of up to 1 MiB, and it cannot
    /// wait for the settle: `sudo` restores echo the instant it has the password, and
    /// its command then prints for as long as it likes, so a lock that only cleared on
    /// the settle would sit there for the whole run.
    ///
    /// The `/proc` reads wait for the settle (`!more`), where they are worth their
    /// cost. A core with nothing left pending has likely printed a fresh prompt, so
    /// its working directory may have moved (a bare `cd` reports nothing else) or a
    /// foreground program may have started or exited; when either changed and the bar
    /// is visible, rebuild and repaint it. Both are refreshed even for a lone tab so
    /// they are current the moment a second opens, while the bar work itself is
    /// skipped when there is nothing to draw. The shell's own directory is read here
    /// too, and a move is one more thing to save.
    fn note_settle(&mut self, index: usize, bytes: usize, more: bool) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let core = &mut self.entries[index].core;
        core.refresh_tty_mode();
        self.saved_changes.tabs |= core.read_resume_reports();
        if more {
            return Ok(());
        }
        self.saved_changes.tabs |= core.refresh_shell_dir();
        self.saved_changes.ended |= core.forget_ended_programs();
        core.make_offer(Instant::now())?;
        if core.refresh_process() && self.shows_bar() {
            self.bar_dirty = true;
            self.rebuild_bar();
        }
        Ok(())
    }

    /// Lay the bar out again, or empty it while it is hidden: nothing paints or hit
    /// tests a hidden bar, and the tab that brings it back calls this again.
    fn rebuild_bar(&mut self) {
        if !self.shows_bar() {
            self.bar_slots.clear();
            return;
        }
        let cols = self.active().dimensions().0;
        // A tab's label (its cwd, and any path prefix) is derived, not stored ready
        // to lend, so gather the owned strings first and let the borrowed
        // `TabLabel`s point into them.
        let titles: Vec<String> = self
            .entries
            .iter()
            .map(|entry| entry.core.tab_label(&self.cfg))
            .collect();
        let labels: Vec<_> = titles
            .iter()
            .zip(&self.entries)
            .enumerate()
            .map(|(index, (title, entry))| TabLabel {
                title,
                active: index == self.active,
                marker: self.marker(index),
                remote: entry.core.is_remote(&self.cfg),
            })
            .collect();
        self.bar_slots = tab_bar::layout(cols, &labels, &self.cfg);
    }

    /// Translate each core's outbox according to foreground/background routing.
    fn route_core_outboxes(&mut self) {
        let mut title_changed = false;
        let mut refused = None;
        for index in 0..self.entries.len() {
            for message in self.entries[index].core.drain_outbox() {
                match message {
                    ToWindow::Title(title) if index == self.active => {
                        title_changed = true;
                        self.outbox.push(ToWindow::Title(title));
                    }
                    ToWindow::Title(_) => {
                        title_changed = true;
                        self.bar_dirty = true;
                    }
                    // Child exit is observed by `pump` as a stream end, not an
                    // outbox message; the manager owns teardown, so a core never
                    // hands us `Closed` to act on here.
                    ToWindow::Closed => {}
                    ToWindow::LinkRefused(refusal) => refused = Some(refusal),
                    other => self.outbox.push(other),
                }
            }
        }
        if title_changed {
            self.rebuild_bar();
        }
        if let Some(refusal) = refused {
            self.notice = Some(Notice::link_refused(refusal, &self.shell_startup));
            self.mark_dirty();
        }
        self.refresh_markers();
    }

    /// The status marker tab `index` shows, none on the active tab.
    fn marker(&self, index: usize) -> Option<Marker> {
        if index == self.active {
            return None;
        }
        let state = self.entries.get(index)?.core.program_status()?;
        Marker::for_state(state, &self.theme)
    }

    /// Rebuild the bar when a tab's marker no longer matches the laid-out one.
    fn refresh_markers(&mut self) {
        if !self.shows_bar() {
            return;
        }
        let stale = (0..self.entries.len()).any(|index| {
            self.bar_slots.get(index).map(|slot| slot.marker) != Some(self.marker(index))
        });
        if stale {
            self.bar_dirty = true;
            self.rebuild_bar();
        }
    }

    /// Retry every child retained after a close, dropping handles that are reaped.
    fn sweep_zombies(&mut self) {
        self.reaping.retain(|child| !child.try_reap());
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    use crate::app::message::{PointerEvent, Side};
    use crate::app::tabs::*;
    use crate::app::terminal::Answer;
    use crate::input::{Key, KeyEvent, Mods};
    use crate::platform::geom::{Rect, Scale};
    use crate::platform::verdict::{Refusal, Verdict};
    use crate::program_resume::Command;
    use crate::program_status::State;
    use crate::pty::{Launch, PollSet, Target};
    use crate::render::display::DrawCmd;
    use crate::testutil::METRICS;

    /// A geometry on [`METRICS`] cells sized to fit them exactly, no padding, unity scale.
    fn geom(cols: usize, rows: usize) -> TerminalGeometry {
        TerminalGeometry {
            cols,
            rows,
            width: (cols as i32 * METRICS.w) as u32,
            height: (rows as i32 * METRICS.h) as u32,
            metrics: METRICS,
            pad: 0,
            origin_y: 0,
            pane: Rect {
                x: 0,
                y: 0,
                w: cols as i32 * METRICS.w,
                h: rows as i32 * METRICS.h,
            },
            scale: Scale::ONE,
        }
    }

    /// A layout with the strip along the top edge, so the grid starts one strip
    /// height down. Labels are measured on the grid's own cell box.
    fn layout(cols: usize, rows: usize, width: u32, height: u32) -> WindowLayout {
        WindowLayout {
            terminal: TerminalGeometry {
                width,
                height,
                origin_y: METRICS.h,
                pane: Rect {
                    x: 0,
                    y: METRICS.h,
                    w: width as i32,
                    h: height as i32 - METRICS.h,
                },
                ..geom(cols, rows)
            },
            label_metrics: METRICS,
            bar_y: 0,
            bar_h: METRICS.h,
        }
    }

    fn core(demo: bool, cols: usize, rows: usize) -> TerminalCore {
        TerminalCore::new(demo, geom(cols, rows))
    }

    /// A manager holding one live (non-demo) core, so a resize arms the debounced
    /// winsize the way a real tab's does.
    fn live_tabs() -> Tabs {
        Tabs::new(
            core(false, 80, 24),
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(Vec::new(), Target::Local),
            ShellStartupConfig::default(),
        )
    }

    #[test]
    fn a_deadline_that_fires_is_disarmed() {
        // The pairing `service_due`/`next_deadline` exists for this: a deadline that can
        // be waited on but never cleared pins the event loop to 1 ms wakes forever.
        let mut tabs = live_tabs();
        let now = Instant::now();
        assert_eq!(tabs.next_deadline(now, false), None, "idle: nothing armed");

        tabs.resize_all(layout(80, 23, 640, 384));
        let due = tabs
            .next_deadline(now, false)
            .expect("the settled winsize is owed to the child");
        assert!(due > now, "and it is ahead of us, not behind");

        tabs.service_due(due).expect("deliver it");
        assert_eq!(
            tabs.next_deadline(due, false),
            None,
            "delivering it takes the deadline back out of the wait"
        );
    }

    #[test]
    fn an_outstanding_frame_callback_paces_the_notice_fade() {
        // The fade's 16 ms cadence is the loop's own, for when no callback is in flight.
        // Waking for it while one is outstanding buys nothing: that turn may not paint.
        let mut tabs = live_tabs();
        assert_eq!(
            tabs.next_deadline(Instant::now(), true),
            None,
            "idle: the notice is the only thing armed below"
        );

        tabs.notice = Notice::shell_startup(
            Duration::from_millis(200),
            &ShellStartupConfig {
                warn_after: Some(Duration::ZERO),
                hold: Duration::ZERO,
                fade: Duration::from_millis(400),
            },
        );
        let now = Instant::now();
        assert!(
            tabs.notice
                .as_ref()
                .is_some_and(|notice| matches!(notice.phase(now), Phase::Fading(_))),
            "a zero hold raises it straight into its fade"
        );
        assert!(
            tabs.next_deadline(now, false).is_some(),
            "with no callback in flight the loop paces the fade itself"
        );
        assert_eq!(
            tabs.next_deadline(now, true),
            None,
            "with one outstanding the compositor paces it instead"
        );
    }

    fn demo_tabs(count: usize) -> Tabs {
        assert!(count > 0);
        let mut tabs = Tabs::new(
            core(true, 80, 24),
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(Vec::new(), Target::Local),
            ShellStartupConfig::default(),
        );
        for _ in 1..count {
            let id = tabs.allocate_id();
            let screen = tabs.allocate_screen();
            tabs.entries.push(TabEntry {
                id,
                core: core(true, 80, 24),
                screen,
                uid: None,
            });
        }
        tabs
    }

    #[test]
    fn close_repairs_active_index_and_ids_stay_stable() {
        let mut tabs = demo_tabs(3);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        assert!(tabs.select(ids[1], true));
        assert_eq!(tabs.active_id(), Some(ids[1]));
        assert!(!tabs.close(ids[1], true));
        assert_eq!(
            tabs.active_id(),
            Some(ids[2]),
            "the right neighbor becomes active"
        );

        assert!(!tabs.close(ids[0], true));
        assert_eq!(
            tabs.active_id(),
            Some(ids[2]),
            "closing left repairs the index without changing identity"
        );
        assert!(tabs.close(ids[2], true));
        assert!(tabs.is_empty());
        assert!(
            tabs.take_outbox()
                .into_iter()
                .any(|message| matches!(message, ToWindow::Closed))
        );
    }

    /// Drive `tabs` for up to `within` or until its notice is raised, answering whether
    /// one appeared. A real child on a real PTY marks the prompt, so this covers the whole
    /// chain the window relies on: fork → gather → parse → mark → raise.
    fn pump_for_notice(tabs: &mut Tabs, within: Duration) -> bool {
        let stop = Instant::now() + within;
        while Instant::now() < stop {
            let _ = tabs.pump_all(true);
            if tabs.notice().is_some() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    /// A core whose child marks one prompt and then stays up, as a shell sitting at its
    /// first prompt does. The sleep bounds it so no stray child can outlive the suite;
    /// hanging up the PTY at drop ends it sooner. `None` where fork/exec is unavailable.
    fn core_marking_a_prompt() -> Option<TerminalCore> {
        let mut core = core(false, 40, 10);
        core.spawn_program(&["/bin/sh", "-c", "printf '\\033]133;A\\007'; sleep 2"])
            .ok()?;
        Some(core)
    }

    #[test]
    fn a_shell_slower_than_the_budget_raises_the_corner_notice() {
        // Budget zero: every startup is over it, so this asserts the wiring rather than
        // the threshold (which `notice` tests directly). Without the `pump_all` hook the
        // measurement would be taken and never reach the window.
        let Some(core) = core_marking_a_prompt() else {
            eprintln!("fork/exec unavailable; skipping the slow-startup notice test");
            return;
        };
        let cfg = ShellStartupConfig {
            warn_after: Some(Duration::ZERO),
            ..ShellStartupConfig::default()
        };
        let mut tabs = Tabs::new(
            core,
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(Vec::new(), Target::Local),
            cfg,
        );
        assert!(
            pump_for_notice(&mut tabs, Duration::from_secs(5)),
            "a shell over the budget never raised its notice"
        );
        // Raising it dirties the visible frame, or the panel would wait for the next
        // unrelated repaint to appear.
        assert!(tabs.active().dirty, "the frame was marked for a rebuild");
    }

    #[test]
    fn a_disabled_budget_stays_silent_through_the_same_pump() {
        // The opt-out, driven through the identical path: same child, same marks, no
        // notice. A user who pays a startup cost on purpose is never told about it.
        let Some(core) = core_marking_a_prompt() else {
            eprintln!("fork/exec unavailable; skipping the disabled-budget test");
            return;
        };
        let cfg = ShellStartupConfig {
            warn_after: None,
            ..ShellStartupConfig::default()
        };
        let mut tabs = Tabs::new(
            core,
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(Vec::new(), Target::Local),
            cfg,
        );
        // A window far longer than the test above needs to see its notice, driving the
        // identical child through the identical path: silence here is the opt-out
        // working, not the prompt failing to arrive.
        assert!(
            !pump_for_notice(&mut tabs, Duration::from_millis(1_500)),
            "a disabled budget raised a notice anyway"
        );
    }

    /// Typing `exit` in the only tab ends its child, and the pump is where that is
    /// noticed. The pump must reap the tab and leave the list empty, because the event
    /// loop reads exactly that to end the turn before it sizes, shapes, or paints a
    /// window with no terminal left in it. A real child on a real PTY, no mocks; skipped
    /// where fork/exec is unavailable so it can never flake.
    #[test]
    fn the_last_child_exiting_empties_the_tabs_through_the_pump() {
        let mut core = core(false, 80, 24);
        // `/bin/true` by name, not through `$SHELL`: this is the one test in the suite
        // that wants a child which exits *immediately*, and routing that through a
        // process-global let any concurrently-spawning test substitute a `cat` that
        // never exits — whereupon this waited out its five-second deadline and failed.
        if core.spawn_program(&["/bin/true"]).is_err() {
            eprintln!("fork/exec unavailable here; skipping the child-exit pump test");
            return;
        }
        let mut tabs = Tabs::new(
            core,
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(Vec::new(), Target::Local),
            ShellStartupConfig::default(),
        );
        assert!(!tabs.is_empty());

        // The child exits at once, but the gather thread still has to see the EOF, so
        // pump until it lands rather than assuming a single turn catches it.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !tabs.is_empty() && Instant::now() < deadline {
            tabs.pump_all(true).expect("pump");
        }

        assert!(
            tabs.is_empty(),
            "the exited child's tab was never reaped by the pump"
        );
        assert!(
            tabs.take_outbox()
                .into_iter()
                .any(|message| matches!(message, ToWindow::Closed)),
            "emptying the tab list must signal the window closed"
        );
        // The loop calls these on its way out; none of them may touch the missing tab.
        assert!(!tabs.needs_frame());
        assert!(!tabs.shows_bar());
        assert_eq!(tabs.active_id(), None);
        assert!(tabs.gather_fds().next().is_none());
    }

    #[test]
    fn a_tab_sent_to_the_background_drops_its_hover() {
        // The pointer stays with the window. After a Ctrl+Tab away and back, a hover
        // kept from before would promise a link the pointer may no longer be over.
        let mut tabs = demo_tabs(2);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        tabs.active_mut()
            .feed_test_bytes(b"\x1b[2J\x1b[Hhttps://example.com/a");
        let motion = PointerEvent::Motion {
            col: 3,
            row: 0,
            side: Side::Left,
        };
        tabs.active_mut().pointer(motion, Mods::NONE).unwrap();
        assert_eq!(tabs.active_mut().hovered_link(), Some(Verdict::Open));

        assert!(tabs.select(ids[1], false));
        assert!(tabs.select(ids[0], false));
        assert_eq!(tabs.active_mut().hovered_link(), None);
    }

    #[test]
    fn next_and_previous_wrap() {
        let mut tabs = demo_tabs(3);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        assert!(tabs.cycle(Dir::Prev, false));
        assert_eq!(tabs.active_id(), Some(ids[2]));
        assert!(tabs.cycle(Dir::Next, false));
        assert_eq!(tabs.active_id(), Some(ids[0]));
    }

    #[test]
    fn reorder_moves_the_active_tab_and_does_not_wrap() {
        let mut tabs = demo_tabs(3);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        let order = |tabs: &Tabs| tabs.entries.iter().map(|e| e.id).collect::<Vec<_>>();

        // Active is the last tab (open makes the newest active; demo pushes tab 0
        // as active, so start by selecting the middle to reorder from the interior).
        assert!(tabs.select(ids[1], false));
        assert!(tabs.move_active(Dir::Next));
        assert_eq!(order(&tabs), vec![ids[0], ids[2], ids[1]]);
        assert_eq!(tabs.active_id(), Some(ids[1]), "identity follows the move");

        assert!(tabs.move_active(Dir::Prev));
        assert_eq!(order(&tabs), vec![ids[0], ids[1], ids[2]]);

        // At an edge the move is a no-op (no wrap), unlike selection.
        assert!(tabs.select(ids[0], false));
        assert!(!tabs.move_active(Dir::Prev));
        assert_eq!(order(&tabs), vec![ids[0], ids[1], ids[2]]);
        assert!(tabs.select(ids[2], false));
        assert!(!tabs.move_active(Dir::Next));
        assert_eq!(order(&tabs), vec![ids[0], ids[1], ids[2]]);

        // A single tab cannot reorder.
        let mut one = demo_tabs(1);
        assert!(!one.move_active(Dir::Next));
    }

    #[test]
    fn move_active_to_clamps_and_keeps_the_tab_active() {
        let mut tabs = demo_tabs(3);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        let order = |tabs: &Tabs| tabs.entries.iter().map(|e| e.id).collect::<Vec<_>>();

        // Active starts at tab 0. Move it to the last slot; the others slide left and
        // the identity follows the move.
        assert!(tabs.move_active_to(2));
        assert_eq!(order(&tabs), vec![ids[1], ids[2], ids[0]]);
        assert_eq!(tabs.active_id(), Some(ids[0]), "identity follows the move");

        // Landing on the current slot is a no-op.
        assert!(!tabs.move_active_to(2));

        // Back to the front, order fully restored.
        assert!(tabs.move_active_to(0));
        assert_eq!(order(&tabs), vec![ids[0], ids[1], ids[2]]);

        // An out-of-range index clamps to the last slot rather than trapping.
        assert!(tabs.move_active_to(99));
        assert_eq!(order(&tabs), vec![ids[1], ids[2], ids[0]]);
        assert_eq!(tabs.active, 2);

        // A single tab has nowhere to move, at any index.
        let mut one = demo_tabs(1);
        assert!(!one.move_active_to(0));
        assert!(!one.move_active_to(5));
    }

    /// A multi-tab manager with the strip laid out at the test metrics, so drags have
    /// real device-pixel geometry to work against. `count` equal blocks fill `cols`.
    fn dragging_tabs(count: usize, cols: usize) -> Tabs {
        let mut tabs = demo_tabs(count);
        tabs.resize_all(layout(cols, 10, (cols as i32 * METRICS.w) as u32, 176));
        tabs
    }

    #[test]
    fn a_drag_past_a_block_boundary_reorders_and_the_identity_follows() {
        let mut tabs = dragging_tabs(3, 30); // three equal 10-cell blocks
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        let pitch = 10 * METRICS.w;
        assert_eq!(tabs.active_id(), Some(ids[0]), "demo tab 0 starts active");

        // Grab tab 0 at its left edge and drag it fully to the right; its own centre
        // lands in the last slot.
        tabs.begin_drag(ids[0], 0);
        tabs.drag_to(2 * pitch + 5);

        assert_eq!(
            tabs.active_id(),
            Some(ids[0]),
            "the dragged tab stays active"
        );
        let order: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(
            order,
            vec![ids[1], ids[2], ids[0]],
            "it reordered to the end"
        );
        assert_eq!(tabs.active, 2);
        assert!(tabs.bar_slots[2].active, "its label is now the last block");

        tabs.end_drag();
        assert!(!tabs.dragging(), "the drag is done");
    }

    /// Ctrl+Tab in the middle of a mouse drag makes another tab active, and the dragged
    /// tab is always the active one (the strip paints it so), so the switch ends the
    /// drag: the held tab settles where it was, and later motion moves no tab.
    #[test]
    fn a_keyboard_switch_mid_drag_ends_the_drag() {
        let mut tabs = dragging_tabs(3, 30);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        let pitch = 10 * METRICS.w;

        tabs.begin_drag(ids[0], 0);
        tabs.drag_to(5); // lifted, still in slot 0
        assert!(tabs.cycle(Dir::Next, false), "Ctrl+Tab selects tab 1");
        tabs.drag_to(2 * pitch + 5);

        let order: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(
            order,
            vec![ids[0], ids[1], ids[2]],
            "later motion moves no tab"
        );
        assert_eq!(tabs.active_id(), Some(ids[1]), "the selected tab is active");
        assert!(!tabs.dragging(), "the switch ended the drag");
    }

    /// A new tab opened mid-drag (Ctrl+Shift+T) becomes the active tab, so it ends the
    /// drag the same way.
    #[test]
    fn opening_a_tab_mid_drag_ends_the_drag() {
        let mut tabs = dragging_tabs(2, 20);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        tabs.launch = Launch::new(vec!["/bin/cat".to_string()], Target::Local);

        tabs.begin_drag(ids[0], 0);
        tabs.drag_to(5); // lifted, still in slot 0
        if tabs.open(geom(40, 10), false, None).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        assert!(!tabs.dragging(), "the new tab ended the drag");
    }

    #[test]
    fn a_press_that_never_moves_selects_without_reordering() {
        let mut tabs = dragging_tabs(3, 30);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        // The pointer path selects on press, then arms the drag; a plain click never
        // calls drag_to, so nothing lifts and nothing reorders.
        assert!(tabs.select(ids[1], false));
        tabs.begin_drag(ids[1], 12 * METRICS.w); // inside block 1
        tabs.end_drag();

        assert_eq!(tabs.active_id(), Some(ids[1]), "the press still selected");
        let order: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(order, vec![ids[0], ids[1], ids[2]], "and never reordered");
    }

    #[test]
    fn a_drag_shorter_than_the_threshold_does_not_lift() {
        let mut tabs = dragging_tabs(2, 20);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        tabs.begin_drag(ids[0], 0);
        tabs.bar_dirty = false; // a clean slate to prove the nudge dirties nothing
        tabs.drag_to(1); // one device pixel, below the half-cell (4 px) threshold

        assert!(
            !tabs.bar_dirty,
            "a sub-threshold nudge lifts nothing and repaints nothing"
        );
        let order: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(order, vec![ids[0], ids[1]], "and reorders nothing");
        assert_eq!(tabs.active_id(), Some(ids[0]));
    }

    #[test]
    fn closing_the_dragged_tab_cancels_the_drag() {
        let mut tabs = dragging_tabs(3, 30);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        tabs.begin_drag(ids[0], 0);
        tabs.drag_to(2 * 10 * METRICS.w); // lift and drag it to the end
        assert!(tabs.dragging());

        // Its shell exits mid-drag: the drag cannot outlive its own tab.
        tabs.close(ids[0], false);
        assert!(!tabs.dragging(), "the drag is cancelled with its tab");
    }

    #[test]
    fn a_background_tab_closing_mid_drag_keeps_the_drag_on_its_own_tab() {
        let mut tabs = dragging_tabs(3, 30);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();

        // Drag tab 0; it lifts but stays in slot 0 for now.
        tabs.begin_drag(ids[0], 0);
        tabs.drag_to(5);
        assert!(tabs.dragging());
        assert_eq!(tabs.active_id(), Some(ids[0]));

        // A *background* tab's shell exits: every index shifts and the bar re-lays out
        // at a new pitch, but the drag holds an id, so it survives on tab 0.
        tabs.close(ids[2], false);
        assert!(
            tabs.dragging(),
            "a background close does not cancel the drag"
        );
        assert_eq!(tabs.active_id(), Some(ids[0]));

        // It continues against the new two-tab run and still moves tab 0.
        tabs.drag_to(10_000); // pinned to the far right of the new run
        assert_eq!(tabs.active_id(), Some(ids[0]));
        let order: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(order, vec![ids[1], ids[0]]);
    }

    #[test]
    fn background_title_is_swallowed_until_selection() {
        let mut tabs = demo_tabs(2);
        let background = tabs.entries[1].id;
        tabs.entries[1]
            .core
            .feed_test_bytes(b"\x1b]2;background job\x07");

        let routed = tabs.take_outbox();
        assert!(
            !routed
                .iter()
                .any(|message| matches!(message, ToWindow::Title(_)))
        );
        assert!(tabs.bar_dirty);

        assert!(tabs.select(background, false));
        assert!(
            tabs.take_outbox().into_iter().any(
                |message| matches!(message, ToWindow::Title(title) if title == "background job")
            )
        );
    }

    /// The marker each tab's slot carries, in bar order.
    fn markers(tabs: &Tabs) -> Vec<Option<Marker>> {
        tabs.bar_slots.iter().map(|slot| slot.marker).collect()
    }

    #[test]
    fn a_background_report_marks_its_tab_once_routed_and_the_active_tab_never() {
        let mut tabs = demo_tabs(2);
        let theme = Theme::default();
        let pill = Marker::for_state(State::Blocked, &theme);
        tabs.entries[0]
            .core
            .feed_test_bytes(b"\x1b]7501;state=blocked\x07");
        tabs.entries[1]
            .core
            .feed_test_bytes(b"\x1b]7501;state=working\x07\x1b]7501;state=blocked:id=sub\x07");
        tabs.bar_dirty = false;
        tabs.take_outbox();
        assert!(tabs.bar_dirty, "a marker change repaints the bar");
        assert_eq!(
            markers(&tabs),
            [None, pill],
            "the child's blocked outranks working"
        );

        // A report that changes no marker leaves the bar alone.
        tabs.bar_dirty = false;
        tabs.entries[1]
            .core
            .feed_test_bytes(b"\x1b]7501;state=idle\x07");
        tabs.take_outbox();
        assert!(!tabs.bar_dirty);
        assert_eq!(markers(&tabs), [None, pill]);
    }

    #[test]
    fn a_tab_acknowledges_its_results_on_screen_and_keeps_what_still_waits() {
        let mut tabs = demo_tabs(3);
        let theme = Theme::default();
        let [first, second, third] = [0, 1, 2].map(|index| tabs.entries[index].id);
        tabs.entries[1]
            .core
            .feed_test_bytes(b"\x1b]7501;state=done\x07");
        tabs.entries[2]
            .core
            .feed_test_bytes(b"\x1b]7501;state=blocked\x07");
        tabs.take_outbox();
        let dot = Marker::for_state(State::Done, &theme);
        let pill = Marker::for_state(State::Blocked, &theme);
        assert_eq!(markers(&tabs), [None, dot, pill]);

        // Visiting each tab clears the result and leaves the question standing.
        assert!(tabs.select(second, false));
        assert!(tabs.select(third, false));
        assert!(tabs.select(first, false));
        assert_eq!(markers(&tabs), [None, None, pill]);

        // A result that lands on the tab being looked at is seen there.
        tabs.entries[0]
            .core
            .feed_test_bytes(b"\x1b]7501;state=error\x07");
        tabs.take_outbox();
        assert!(tabs.select(second, false));
        assert_eq!(markers(&tabs), [None, None, pill]);
    }

    #[test]
    fn opening_a_tab_acknowledges_the_one_it_replaces() {
        let mut tabs = demo_tabs(2);
        tabs.launch = Launch::new(vec!["/bin/cat".to_string()], Target::Local);
        tabs.entries[0]
            .core
            .feed_test_bytes(b"\x1b]7501;state=done\x07");
        tabs.entries[1]
            .core
            .feed_test_bytes(b"\x1b]7501;state=done\x07");
        tabs.take_outbox();
        let dot = Marker::for_state(State::Done, &Theme::default());
        assert_eq!(markers(&tabs), [None, dot]);
        if tabs.open(geom(80, 24), false, None).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        assert_eq!(
            markers(&tabs),
            [None, dot, None],
            "the tab on screen saw its result; the background one did not"
        );
    }

    /// One tab hides the bar, so its title changes leave the bar alone. The tab that
    /// brings the bar back has to lay it out with the title set in the meantime.
    #[test]
    fn a_title_set_while_the_bar_is_hidden_shows_when_it_returns() {
        let mut tabs = Tabs::new(
            core(true, 40, 10),
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(vec!["/bin/cat".to_string()], Target::Local),
            ShellStartupConfig::default(),
        );
        tabs.active_mut().feed_test_bytes(b"\x1b]2;build\x07");
        tabs.take_outbox();
        if tabs.open(geom(40, 10), false, None).is_err() {
            eprintln!("second PTY unavailable; skipping");
            return;
        }
        let titles: Vec<_> = tabs
            .bar_slots
            .iter()
            .map(|slot| slot.title.as_str())
            .collect();
        assert_eq!(titles.first(), Some(&"build"));
        assert_eq!(titles.len(), 2);
    }

    /// Whether each tab's slot carries the remote icon, in bar order.
    fn remotes(tabs: &Tabs) -> Vec<bool> {
        tabs.bar_slots.iter().map(|slot| slot.remote).collect()
    }

    #[test]
    fn a_remote_program_marks_its_tab_while_it_holds_the_terminal() {
        // A shell with job control hands the terminal to `cat`, standing in for `ssh`.
        let script = "set -m; while IFS= read -r line; do /bin/cat; printf 'ready\\n'; done";
        let mut live = core(false, 80, 24);
        if live.spawn_program(&["/bin/sh", "-c", script]).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let mut tabs = demo_tabs(2);
        tabs.cfg.remote_programs = vec!["cat".to_string()];
        tabs.entries[0].core = live;
        tabs.rebuild_bar();
        assert_eq!(remotes(&tabs), [false, false], "the shell is not remote");

        // The bar follows the foreground job when output settles, and `cat` prints only
        // what it is fed, so keep feeding it until it holds the terminal.
        let core = tabs.active_mut();
        core.key(Key::Enter, Mods::NONE, KeyEvent::Press).unwrap();
        let stop = Instant::now() + Duration::from_secs(5);
        while remotes(&tabs) != [true, false] && Instant::now() < stop {
            tabs.active_mut().paste(b"x\n".to_vec()).unwrap();
            tabs.pump_all(true).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(remotes(&tabs), [true, false], "the active tab shows it too");

        // EOF ends `cat`, and the shell's next line takes the icon away.
        let core = tabs.active_mut();
        core.key(Key::plain('d'), Mods::CTRL, KeyEvent::Press)
            .unwrap();
        let stop = Instant::now() + Duration::from_secs(5);
        while remotes(&tabs) != [false, false] && Instant::now() < stop {
            tabs.pump_all(true).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(remotes(&tabs), [false, false]);
    }

    #[test]
    fn resize_updates_every_core() {
        let mut tabs = demo_tabs(3);
        tabs.resize_all(layout(100, 30, 800, 480));
        assert!(
            tabs.entries
                .iter()
                .all(|entry| entry.core.dimensions() == (100, 30))
        );
        assert!(tabs.entries.iter().all(|entry| entry.core.origin_y() == 16));
    }

    #[test]
    fn bar_hit_testing_maps_to_stable_ids() {
        let mut tabs = demo_tabs(2);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        tabs.resize_all(layout(20, 10, 160, 176));

        // Two tabs in 20 cols land at the floor width of 10 each: 0..10, 10..20.
        assert_eq!(tabs.tab_at_bar_col(2), Some(ids[0]));
        assert_eq!(tabs.tab_at_bar_col(12), Some(ids[1]));
        assert!(tabs.select(ids[1], false));
        assert_eq!(tabs.active_id(), Some(ids[1]));
        assert!(!tabs.close(ids[0], false));
        assert_eq!(tabs.active_id(), Some(ids[1]));
    }

    #[test]
    fn visible_bar_shifts_grid_down_exactly_one_cell() {
        let fonts = Fonts::new(&[METRICS.size]).expect("fonts");
        let one = demo_tabs(1);
        let mut one_list = Vec::new();
        let mut one_strings = Vec::new();
        one.fill_frame_list(&mut one_list, &mut one_strings, &fonts, false);
        let one_baseline = one_list.iter().find_map(|cmd| match cmd {
            DrawCmd::Cells { baseline, .. } => Some(*baseline),
            _ => None,
        });

        // A top-anchored one-cell strip: grid origin drops one cell, strip at y 0.
        let mut two = demo_tabs(2);
        two.resize_all(layout(80, 23, 640, 384));
        let mut two_list = Vec::new();
        let mut two_strings = Vec::new();
        two.fill_frame_list(&mut two_list, &mut two_strings, &fonts, false);
        let two_baseline = two_list.iter().find_map(|cmd| match cmd {
            DrawCmd::Cells { baseline, .. } => Some(*baseline),
            _ => None,
        });

        assert_eq!(one_baseline, Some(METRICS.ascent));
        assert_eq!(two_baseline, Some(METRICS.h + METRICS.ascent));
        // The tab strip paints its label (a proportional `Text` run) inside the top
        // row, above the shifted-down grid whose runs baseline at METRICS.h + ascent.
        assert!(
            two_list.iter().any(|cmd| {
                matches!(cmd, DrawCmd::Text { baseline, .. } if *baseline < METRICS.h)
            }),
            "the visible strip paints a label above the grid"
        );
    }

    #[test]
    fn every_tab_label_renders_without_a_recycled_prefix() {
        // Regression: a blank grid run returned its space-filled scratch buffer to
        // the pool uncleared, and the bar's next run appended its label to those
        // stale spaces, shoving the inactive tab's label off screen. Build the bar
        // over a populated grid (which produces blank runs to recycle) and assert
        // every label lands as its own clean run, never with recycled bytes glued in
        // front. The label is the proportional interface font, so it is a `Text` run.
        let fonts = Fonts::new(&[METRICS.size]).expect("fonts");
        let mut two = demo_tabs(2);
        let ids: Vec<_> = two.entries.iter().map(|entry| entry.id).collect();
        two.resize_all(layout(80, 23, 640, 384));
        // The runtime path makes the newly opened tab active and tab zero inactive.
        assert!(two.select(ids[1], false));

        let mut list = Vec::new();
        let mut strings = Vec::new();
        two.fill_frame_list(&mut list, &mut strings, &fonts, false);

        // Both no-PTY demo cores label their tab with the directory fallback "shell".
        // Each lands as its own clean `Text` run: exactly "shell", never " shell" or
        // a recycled prefix. (The demo grid content carries no such string, so a
        // match is unambiguously a bar label.)
        let labels: Vec<&str> = list
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCmd::Text { text, .. } if text.contains("shell") => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            labels,
            vec!["shell", "shell"],
            "each tab paints a clean \"shell\", got {labels:?}"
        );
    }

    #[test]
    fn a_link_refused_at_the_click_raises_the_corner_notice() {
        let mut tabs = demo_tabs(1);
        tabs.active_mut().feed_test_bytes(
            b"\x1b[2J\x1b[H\x1b]8;;file:///nonexistent/bnkterm/x\x1b\\missing\x1b]8;;\x1b\\",
        );
        let press = PointerEvent::Button {
            button: crate::mouse::MouseButton::Left,
            pressed: true,
            col: 2,
            row: 0,
            count: 1,
            side: Side::Left,
        };
        tabs.active_mut().pointer(press, Mods::CTRL).unwrap();
        assert!(
            tabs.notice().is_none(),
            "nothing until the outbox is routed"
        );
        let out = tabs.take_outbox();
        assert!(!out.iter().any(|m| matches!(m, ToWindow::OpenUrl(_))));
        assert!(
            tabs.notice().is_some(),
            "the refusal is stated in the corner"
        );
    }

    #[test]
    fn a_link_refused_on_the_host_shows_refused_in_every_tab_and_raises_the_notice() {
        let url = "file:///home/u/build.sh";
        let mut tabs = demo_tabs(2);
        let hovered = |tabs: &mut Tabs| -> Vec<Option<Verdict>> {
            tabs.entries
                .iter_mut()
                .map(|entry| {
                    let motion = PointerEvent::Motion {
                        col: 1,
                        row: 0,
                        side: Side::Left,
                    };
                    entry.core.pointer(motion, Mods::NONE).unwrap();
                    entry.core.hovered_link()
                })
                .collect()
        };
        for entry in &mut tabs.entries {
            entry.core.feed_test_bytes(
                format!("\x1b[2J\x1b[H\x1b]8;;{url}\x1b\\build\x1b]8;;\x1b\\").as_bytes(),
            );
        }

        tabs.host_link_refused(url, Refusal::Unreachable);
        assert!(
            tabs.notice().is_some(),
            "a check that could not run says so"
        );
        assert_eq!(
            hovered(&mut tabs),
            [Some(Verdict::Open); 2],
            "and the next click checks again"
        );

        tabs.notice = None;
        tabs.host_link_refused(url, Refusal::Executable);
        assert!(tabs.notice().is_some());
        assert_eq!(
            hovered(&mut tabs),
            [Some(Verdict::Refused(Refusal::Executable)); 2],
            "the host's file is the same file in every tab"
        );
    }

    #[test]
    fn every_tab_judges_file_links_against_this_machine() {
        let mut first = core(false, 40, 10);
        if first.spawn_program(&["/bin/cat"]).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let mut tabs = Tabs::new(
            first,
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::new("here"),
            Launch::new(vec!["/bin/cat".to_string()], Target::Local),
            ShellStartupConfig::default(),
        );
        if tabs.open(geom(40, 10), false, None).is_err() {
            eprintln!("second PTY unavailable; skipping");
            return;
        }
        for entry in &mut tabs.entries {
            let core = &mut entry.core;
            core.feed_test_bytes(
                b"\x1b]8;;file://here/a\x1b\\local\x1b]8;;\x1b\\ \x1b]8;;file://there/a\x1b\\remote\x1b]8;;\x1b\\",
            );
            let hover = |core: &mut TerminalCore, col| {
                let side = Side::Left;
                let motion = PointerEvent::Motion { col, row: 0, side };
                core.pointer(motion, Mods::NONE).unwrap();
                core.hovered_link()
            };
            assert_eq!(hover(core, 1), Some(Verdict::Open));
            assert_eq!(hover(core, 8), Some(Verdict::Refused(Refusal::ForeignHost)));
        }
    }

    #[test]
    fn two_live_pty_streams_land_on_their_own_grids() {
        let mut first = core(false, 40, 10);
        if first.spawn_program(&["/bin/cat"]).is_err() {
            eprintln!("fork/exec unavailable; skipping multi-tab PTY test");
            return;
        }
        let mut tabs = Tabs::new(
            first,
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(vec!["/bin/cat".to_string()], Target::Local),
            ShellStartupConfig::default(),
        );
        if tabs.open(geom(40, 10), false, None).is_err() {
            eprintln!("second PTY unavailable; skipping multi-tab PTY test");
            return;
        }

        tabs.entries[0]
            .core
            .key(Key::plain('a'), Mods::NONE, crate::input::KeyEvent::Press)
            .expect("write tab A");
        tabs.entries[1]
            .core
            .key(Key::plain('b'), Mods::NONE, crate::input::KeyEvent::Press)
            .expect("write tab B");

        let mut poll_set = PollSet::new();
        let mut landed = false;
        for _ in 0..100 {
            poll_set.clear();
            for fd in tabs.gather_fds() {
                poll_set.add(fd);
            }
            poll_set
                .wait(Some(Duration::from_millis(20)))
                .expect("wait for either gatherer");
            tabs.pump_all(false).expect("pump both tabs");
            landed = tabs.entries[0].core.row_string(0).contains('a')
                && tabs.entries[1].core.row_string(0).contains('b');
            if landed {
                break;
            }
        }
        assert!(landed, "each child's echo reaches only its own grid");

        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        for id in ids {
            tabs.close(id, false);
        }
        for _ in 0..100 {
            tabs.sweep_zombies();
            if tabs.reaping.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(tabs.reaping.is_empty(), "test children were reaped");
    }

    /// Tabs on a cols-wide grid whose every shell is /bin/sh -c script sh args..., with
    /// the first tab not yet spawned.
    fn tabs_running(cols: usize, script: &str, args: &[&str]) -> Tabs {
        let argv = ["/bin/sh", "-c", script, "sh"]
            .into_iter()
            .chain(args.iter().copied());
        Tabs::new(
            core(false, cols, 10),
            TabBarConfig::default(),
            Rc::new(Theme::default()),
            Hostname::default(),
            Launch::new(argv.map(|arg| arg.to_string()).collect(), Target::Local)
                .with_env(crate::pty::terminal_env()),
            ShellStartupConfig::default(),
        )
    }

    /// Pump tabs, and carry their timers, until done holds, for up to five seconds.
    fn pump_until(tabs: &mut Tabs, done: impl Fn(&Tabs) -> bool) -> bool {
        let stop = Instant::now() + Duration::from_secs(5);
        while Instant::now() < stop {
            let _ = tabs.pump_all(false);
            let _ = tabs.service_due(Instant::now());
            if done(tabs) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    /// The nth screen key.
    fn screen_key(n: usize) -> ScreenKey {
        let mut key = ScreenKey::FIRST;
        for _ in 1..n {
            key = key.next().expect("a key");
        }
        key
    }

    #[test]
    fn a_saved_window_reopens_each_tab_in_its_directory_showing_what_it_showed() {
        use crate::saved_windows::{Ending, Saver, Store};

        let scratch = crate::testutil::ScratchDir::new("tabs-reopen");
        let [a, b] = ["a", "b"].map(|name| {
            let dir = scratch.path().join(name);
            std::fs::create_dir(&dir).expect("a directory");
            dir
        });
        let gone = scratch.path().join("gone/x");
        // Wide enough for the paths, so each shell's report fits its row.
        let cols = 400;
        let store = Store::new(scratch.path().join("windows"));
        let claim = store.create().expect("a window");
        let id = claim.id();
        let saver = Saver::start(claim, None).expect("saving");
        let shown = |text: &str| {
            SavedScreen::encode(cols, 10, |out| out.extend_from_slice(text.as_bytes()))
        };
        saver.screen(screen_key(4), shown("earlier in a\r\n"));
        saver.screen(screen_key(2), shown("earlier in the gone one\r\n"));
        let tabs = [
            SavedTab {
                uid: None,
                screen: Some(screen_key(4)),
                dir: Some(&a),
                command: None,
            },
            SavedTab {
                uid: None,
                screen: None,
                dir: Some(&b),
                command: None,
            },
            SavedTab {
                uid: None,
                screen: Some(screen_key(2)),
                dir: Some(&gone),
                command: None,
            },
        ];
        saver.window(SavedWindow::encode(1, &tabs).expect("a window"));
        saver.end(Ending::Keep);
        let claim = store.claim_when_free(id).expect("free");
        let saved = claim.read().expect("reads");

        let mut tabs = tabs_running(cols, "pwd -P; exec sleep 10", &[]);
        if tabs
            .reopen(&saved, Some(&claim.screens()), geom(cols, 10), false)
            .is_err()
        {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        assert_eq!(ids.len(), 3);
        assert_eq!(
            tabs.active_id(),
            Some(ids[1]),
            "the tab that was showing shows"
        );

        let rows = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .map(|entry| {
                    let row = |n| entry.core.row_string(n).trim_end().to_string();
                    [row(0), row(1)]
                })
                .collect::<Vec<_>>()
        };
        let path = |dir: &Path| dir.display().to_string();
        let wanted = [
            ["earlier in a".to_string(), path(&a)],
            [path(&b), String::new()],
            ["earlier in the gone one".to_string(), path(scratch.path())],
        ];
        assert!(
            pump_until(&mut tabs, |tabs| rows(tabs) == wanted),
            "each shell runs where its tab was, a gone directory in the one above it, \
             below what the tab showed: {:?}",
            rows(&tabs)
        );
        let now = tabs.saved(true).expect("tabs");
        let tab = |n: usize| now.tabs().nth(n).expect("a tab");
        assert_eq!(now.active(), 1);
        assert_eq!(
            [tab(0).screen, tab(2).screen],
            [Some(screen_key(4)), Some(screen_key(2))],
            "a reopened tab keeps its screen"
        );
        assert_eq!(
            tab(1).screen,
            Some(screen_key(5)),
            "a tab with none takes one past every saved one"
        );
        assert_eq!(tab(2).dir, Some(scratch.path()));
        assert!(
            tabs.saved(false)
                .expect("tabs")
                .tabs()
                .all(|tab| tab.screen.is_none()),
            "no screen is named when screens are not saved"
        );
    }

    #[test]
    fn a_reopened_tabs_shell_is_told_the_id_it_had_and_a_new_one_another() {
        const SAY_ID: &str = r#"echo "id ${BNKTERM_TAB_ID-unset}"; exec sleep 10"#;
        const WIDTH: usize = 80;
        let told = |tabs: &mut Tabs| {
            let said = |entry: &TabEntry| {
                let row = entry.core.row_string(0);
                row.trim_end().strip_prefix("id ").map(str::to_string)
            };
            let all = |tabs: &Tabs| tabs.entries.iter().map(said).collect::<Option<Vec<_>>>();
            pump_until(tabs, |tabs| all(tabs).is_some());
            all(tabs).expect("every shell said its id")
        };
        let geom = || geom(WIDTH, 10);
        let start = || {
            let mut tabs = tabs_running(WIDTH, SAY_ID, &[]);
            tabs.keep_ids();
            tabs
        };

        let mut tabs = start();
        if tabs.spawn_active_shell(None).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        tabs.open(geom(), false, None).expect("a second tab");
        let first = told(&mut tabs);
        assert_ne!(first[0], first[1], "each tab has its own");
        assert!(
            first
                .iter()
                .all(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())),
            "an id that can name a file: {first:?}"
        );
        let saved = tabs.saved(false).expect("tabs");

        let mut tabs = start();
        tabs.reopen(&saved, None, geom(), false).expect("reopened");
        tabs.open(geom(), false, None).expect("a new tab");
        let again = told(&mut tabs);
        assert_eq!(again[..2], first, "each reopened tab has the id it had");
        assert!(!first.contains(&again[2]), "a new tab has none of theirs");

        // A window that is not saved: its tabs never come back, the reopened ones included.
        let mut tabs = tabs_running(WIDTH, SAY_ID, &[]);
        tabs.reopen(&saved, None, geom(), false).expect("reopened");
        assert_eq!(told(&mut tabs), ["unset", "unset"]);
    }

    #[test]
    fn showing_moving_and_closing_tabs_are_changes_to_save() {
        let mut tabs = demo_tabs(3);
        let ids: Vec<_> = tabs.entries.iter().map(|entry| entry.id).collect();
        let tabs_changed = |tabs: &mut Tabs| tabs.take_saved_changes().tabs;
        assert!(!tabs_changed(&mut tabs));
        assert!(tabs.select(ids[1], false));
        assert!(tabs_changed(&mut tabs), "showing another tab");
        assert!(!tabs_changed(&mut tabs), "a change is taken once");
        assert!(!tabs.select(ids[1], false));
        assert!(
            !tabs_changed(&mut tabs),
            "showing the tab that shows changes nothing"
        );
        assert!(tabs.move_active(Dir::Next));
        assert!(tabs_changed(&mut tabs), "moving a tab");
        assert!(!tabs.close(ids[0], false));
        let changes = tabs.take_saved_changes();
        assert!(changes.tabs && !changes.ended, "closing one");
    }

    #[test]
    fn a_shell_that_changes_directory_is_saved_there_once_it_settles() {
        let scratch = crate::testutil::ScratchDir::new("tabs-cd");
        let there = scratch.path().join("there");
        std::fs::create_dir(&there).expect("a directory");
        let script = r#"read -r _; cd "$1"; echo moved; read -r _; exit 0"#;
        let mut tabs = tabs_running(40, script, &[there.to_str().expect("a UTF-8 path")]);
        if tabs.spawn_active_shell(Some(scratch.path())).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let dir = |tabs: &Tabs| {
            let saved = tabs.saved(false).expect("a tab");
            saved
                .tabs()
                .next()
                .and_then(|tab| tab.dir.map(Path::to_path_buf))
        };
        assert!(tabs.take_saved_changes().tabs, "a shell started");
        assert_eq!(dir(&tabs).as_deref(), Some(scratch.path()));

        tabs.active_mut().paste(b"go\n".to_vec()).expect("typed");
        assert!(
            pump_until(&mut tabs, |tabs| dir(tabs).as_deref() == Some(&there)),
            "the shell's move is read when its output settles"
        );
        let changes = tabs.take_saved_changes();
        assert!(changes.tabs, "and is a change to save");
        assert!(changes.screens, "its output changed the screen");
        let mut screens = Vec::new();
        tabs.save_screens(|key, screen| screens.push((key, screen.is_some())));
        assert_eq!(screens, [(ScreenKey::FIRST, true)]);
        assert_eq!(
            tabs.take_saved_changes(),
            SavedChanges::default(),
            "a saved screen is not saved again until output changes it"
        );

        tabs.open(geom(40, 10), false, None).expect("a second tab");
        assert!(tabs.take_saved_changes().tabs, "opening a tab");
        let first = tabs.entries[0].id;
        assert!(tabs.select(first, false));
        tabs.active_mut().paste(b"done\n".to_vec()).expect("typed");
        assert!(
            pump_until(&mut tabs, |tabs| tabs.len() == 1),
            "the first shell ends"
        );
        assert!(
            tabs.take_saved_changes().ended,
            "a tab closed by its shell ending is told apart from one the user closed"
        );
    }

    /// A program that reports prog --resume "it's" in its directory, made with the
    /// token in its environment, then waits for a line.
    const REPORTER: &str = r#"
argv=$(printf %s prog | base64 -w0),$(printf %s --resume | base64 -w0)
argv=$argv,$(printf %s "it's" | base64 -w0)
body="pid=$$:time=$(date +%s):argv=$argv:cwd=$(printf %s "$PWD" | base64 -w0)"
mac=$(printf '%s:%s' "$body" "$OSC7577_TOKEN" | sha256sum | cut -d' ' -f1)
printf '\033]7577;%s:mac=%s\033\\' "$body" "$mac"
echo reported
read -r _
"#;

    fn saved_argv(tabs: &Tabs) -> Option<Vec<String>> {
        let saved = tabs.saved(false)?;
        let command = saved.tabs().next()?.command?;
        Some(command.argv().map(str::to_string).collect())
    }

    #[test]
    fn a_program_that_reports_how_to_start_it_again_is_saved_with_its_tab_until_it_ends() {
        let scratch = crate::testutil::ScratchDir::new("tabs-report");
        let reporter = scratch.path().join("report.sh");
        std::fs::write(&reporter, REPORTER).expect("written");
        let script = r#"sh "$1"; echo ended; read -r _"#;
        let mut tabs = tabs_running(80, script, &[reporter.to_str().expect("a UTF-8 path")]);
        tabs.keep_commands(Some(Shell::Bash), Vec::new());
        if tabs.spawn_active_shell(Some(scratch.path())).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        tabs.take_saved_changes();
        let wanted = ["prog", "--resume", "it's"].map(str::to_string).to_vec();
        assert!(
            pump_until(&mut tabs, |tabs| saved_argv(tabs).as_ref() == Some(&wanted)),
            "the report is kept: {:?}",
            saved_argv(&tabs)
        );
        let saved = tabs.saved(false).expect("a tab");
        let command = saved.tabs().next().and_then(|tab| tab.command);
        assert_eq!(command.map(|command| command.cwd()), Some(scratch.path()));
        assert!(
            tabs.take_saved_changes().tabs,
            "a report is a change to save"
        );

        tabs.active_mut().paste(b"\n".to_vec()).expect("typed");
        assert!(
            pump_until(&mut tabs, |tabs| saved_argv(tabs).is_none()),
            "the command goes when its program ends"
        );
        let changes = tabs.take_saved_changes();
        assert!(changes.ended, "and is held back as a shell ending is");
    }

    #[test]
    fn a_tab_that_keeps_no_commands_gives_its_shell_no_token() {
        let scratch = crate::testutil::ScratchDir::new("tabs-no-token");
        let reporter = scratch.path().join("report.sh");
        std::fs::write(&reporter, REPORTER).expect("written");
        let script = r#"echo "token ${OSC7577_TOKEN-unset}"; sh "$1""#;
        // Commands kept for no shell, as for a $SHELL with no integration, are kept for
        // none: one could only be offered written for a shell.
        for keep_for_no_shell in [false, true] {
            let mut tabs = tabs_running(80, script, &[reporter.to_str().expect("a UTF-8 path")]);
            if keep_for_no_shell {
                tabs.keep_commands(None, Vec::new());
            }
            if tabs.spawn_active_shell(None).is_err() {
                eprintln!("fork/exec unavailable; skipping");
                return;
            }
            assert!(
                pump_until(&mut tabs, |tabs| tabs
                    .active()
                    .row_string(1)
                    .starts_with("reported")),
                "the program ran"
            );
            assert_eq!(tabs.active().row_string(0).trim_end(), "token unset");
            assert_eq!(saved_argv(&tabs), None);
        }
    }

    #[test]
    fn a_reopened_tab_asks_once_its_line_editor_reads_and_e_types_the_command_in() {
        let scratch = crate::testutil::ScratchDir::new("tabs-offer");
        // The directories as /proc names them, so the shells' first settles find them
        // where they started and nothing but the offer is a change to save.
        let root = scratch.path().canonicalize().expect("a directory");
        let names = ["raw", "cooked", "job", "rc", "shell"];
        let [raw, cooked, job, rc, shell_dir] = names.map(|name| {
            let dir = root.join(name);
            std::fs::create_dir(&dir).expect("a directory");
            dir
        });
        let path = |dir: &Path| dir.to_str().expect("a UTF-8 path").to_string();
        let args = ["prog", "--resume", "it's"].map(str::to_string);
        let command = |dir: &Path| Command::new(&path(dir), &args).expect("a command");
        let commands = [
            command(&raw),
            command(&cooked),
            command(&job),
            command(&rc),
            command(&root.join("gone")),
        ];
        let tabs: Vec<_> = commands
            .iter()
            .map(|command| SavedTab {
                uid: None,
                screen: None,
                dir: Some(&shell_dir),
                command: Some(command.view()),
            })
            .collect();
        let saved = SavedWindow::encode(0, &tabs).expect("a window");

        // A shell in the raw directory reads the way a line editor does, out of canonical
        // mode and showing what it reads itself; the cooked ones stay in canonical mode,
        // as a shell whose editor has not started yet. The one in the job directory starts
        // a job that reads like a line editor at a prompt of its own, as ssh to a host
        // with a marked prompt does; the one in rc starts the same program without job
        // control, as a startup file does, so it shares the shell's process group.
        let script = r#"pwd -P
nested='stty -icanon -echo; printf "\033]133;A\007\$ "; exec cat'
case $PWD in
*/raw) stty -icanon -echo ;;
*/job) set -m; sh -c "$nested"; exit ;;
*/rc) sh -c "$nested"; exit ;;
esac
printf '\033]133;A\007$ '
exec cat"#;
        let mut tabs = tabs_running(80, script, &[]);
        tabs.keep_commands(Some(Shell::Bash), Vec::new());
        if tabs.reopen(&saved, None, geom(80, 10), false).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let saved_args = |tabs: &Tabs| -> Vec<Option<Vec<String>>> {
            tabs.saved(false)
                .expect("tabs")
                .tabs()
                .map(|tab| Some(tab.command?.argv().map(str::to_string).collect()))
                .collect()
        };
        let some = || Some(args.to_vec());
        assert_eq!(
            saved_args(&tabs),
            [some(), some(), some(), some(), None],
            "a command waiting for an answer is saved with its tab, and one whose \
             directory is gone is not offered"
        );
        tabs.take_saved_changes();

        let rows = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .map(|entry| {
                    let row = |n| entry.core.row_string(n).trim_end().to_string();
                    [row(0), row(1)]
                })
                .collect::<Vec<_>>()
        };
        let asked = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .map(|entry| entry.core.asked_command().map(str::to_string))
                .collect::<Vec<_>>()
        };
        let shown = Some(r"prog --resume 'it'\''s'".to_string());
        let prompts = [
            [path(&raw), "$".to_string()],
            [path(&cooked), "$".to_string()],
            [path(&job), "$".to_string()],
            [path(&rc), "$".to_string()],
            [path(&shell_dir), "$".to_string()],
        ];
        assert!(
            pump_until(&mut tabs, |tabs| rows(tabs) == prompts
                && asked(tabs) == [shown.clone(), None, None, None, None]),
            "each shell starts where its command does, the panel asks once the shell's \
             own line editor reads, and nothing is typed in while it does: {:?} {:?}",
            rows(&tabs),
            asked(&tabs)
        );
        assert!(
            !tabs.take_saved_changes().tabs,
            "asking changes nothing saved"
        );

        tabs.entries[0].core.presented(true);
        tabs.entries[0]
            .core
            .answer_offer(Answer::Edit)
            .expect("typed in");
        let mut typed = prompts.clone();
        typed[0][1] = r"$ command env -- 'prog' '--resume' 'it'\''s'".to_string();
        assert!(
            pump_until(&mut tabs, |tabs| rows(tabs) == typed),
            "e types the command in, and runs nothing: {:?}",
            rows(&tabs)
        );
        assert_eq!(
            asked(&tabs),
            [None, None, None, None, None],
            "the panel goes"
        );
        assert_eq!(
            saved_args(&tabs),
            [None, some(), some(), some(), None],
            "a command is offered once, and one not yet offered stays saved"
        );
        assert!(
            tabs.take_saved_changes().tabs,
            "answering changes what the tab is saved with"
        );

        tabs.entries[1]
            .core
            .key(Key::plain('l'), Mods::NONE, KeyEvent::Press)
            .expect("typed");
        assert_eq!(
            saved_args(&tabs),
            [None, None, some(), some(), None],
            "typing before the shell reads drops the offer, which would join the text"
        );
        assert!(tabs.take_saved_changes().tabs);
    }

    #[test]
    fn a_command_on_the_list_runs_at_once_and_one_off_it_waits_for_enter() {
        let scratch = crate::testutil::ScratchDir::new("tabs-unasked");
        let root = scratch.path().canonicalize().expect("a directory");
        let bin = root.join("bin");
        std::fs::create_dir(&bin).expect("a directory");
        let prog = bin.join("prog");
        std::fs::write(&prog, "#!/bin/sh\necho \"ran $*\"\n").expect("written");
        std::fs::set_permissions(&prog, std::fs::Permissions::from_mode(0o755))
            .expect("executable");
        let dir = root.to_str().expect("a UTF-8 path");
        let command = |args: &[&str]| {
            let argv: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
            Command::new(dir, &argv).expect("a command")
        };
        let commands = [
            command(&["prog", "--resume", "abc"]),
            command(&["prog", "--resume", "abc", "--config", "x"]),
            command(&["prog", "--resume", "abc", "--config", "x"]),
            command(&["prog", "--resume", "abc"]),
        ];
        // The last tab's shell was elsewhere when the program reported this directory.
        let dirs = [&root, &root, &root, &bin];
        let tabs: Vec<_> = commands
            .iter()
            .zip(dirs)
            .map(|(command, dir)| SavedTab {
                uid: None,
                screen: None,
                dir: Some(dir),
                command: Some(command.view()),
            })
            .collect();
        let saved = SavedWindow::encode(0, &tabs).expect("a window");

        // A shell that runs the one line it reads, with the fake prog first on PATH.
        let script = r#"PATH="$1:$PATH"
stty -icanon -echo
printf '\033]133;A\007$ '
IFS= read -r line
eval "$line"
read -r _"#;
        let mut tabs = tabs_running(80, script, &[bin.to_str().expect("a UTF-8 path")]);
        let pattern = CommandPattern::parse("prog --resume *").expect("a pattern");
        tabs.keep_commands(Some(Shell::Bash), vec![pattern]);
        if tabs.reopen(&saved, None, geom(80, 10), false).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let rows = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .map(|entry| entry.core.row_string(0).trim_end().to_string())
                .collect::<Vec<_>>()
        };
        let asking = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .map(|entry| entry.core.asked_command().is_some())
                .collect::<Vec<_>>()
        };
        assert!(
            pump_until(&mut tabs, |tabs| rows(tabs)[0] == "$ ran --resume abc"
                && asking(tabs) == [false, true, true, true]),
            "the command the pattern matches runs unasked where its shell was, and one \
             with an argument more, or in another directory, waits: {:?} {:?}",
            rows(&tabs),
            asking(&tabs)
        );
        tabs.take_saved_changes();

        for entry in &mut tabs.entries {
            entry.core.presented(true);
        }
        tabs.entries[1].core.answer_offer(Answer::Run).expect("run");
        tabs.entries[2]
            .core
            .answer_offer(Answer::Dismiss)
            .expect("dropped");
        assert!(
            pump_until(&mut tabs, |tabs| rows(tabs)[1]
                == "$ ran --resume abc --config x"),
            "enter runs it: {:?}",
            rows(&tabs)
        );
        assert_eq!(rows(&tabs)[2], "$", "escape runs nothing");
        let saved_commands = tabs.saved(false).expect("tabs");
        let offered: Vec<_> = saved_commands
            .tabs()
            .map(|tab| tab.command.is_some())
            .collect();
        assert_eq!(
            offered,
            [false, false, false, true],
            "every answered offer is gone, and none is offered again"
        );
        assert_eq!(
            saved_commands.tabs().nth(3).and_then(|tab| tab.dir),
            Some(bin.as_path()),
            "the tab still waiting is saved where its shell was, not where the report \
             started its new one, so the next start asks again"
        );
        assert!(tabs.take_saved_changes().tabs);
    }

    #[test]
    fn enter_at_a_panel_that_cuts_the_command_types_it_in_and_runs_nothing() {
        let scratch = crate::testutil::ScratchDir::new("tabs-cut");
        let dir = scratch.path().to_str().expect("a UTF-8 path");
        let command = |args: &[&str]| {
            let argv: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
            Command::new(dir, &argv).expect("a command")
        };
        let long = "x".repeat(250);
        let commands = [
            command(&["prog", "--resume", "abc"]),
            command(&["prog", "--resume", "abc", "--note", &long]),
        ];
        let tabs: Vec<_> = commands
            .iter()
            .map(|command| SavedTab {
                uid: None,
                screen: None,
                dir: None,
                command: Some(command.view()),
            })
            .collect();
        let saved = SavedWindow::encode(0, &tabs).expect("a window");
        // A line editor that shows every byte it reads, a carriage return as ^M.
        let script = r#"stty -icanon -echo -icrnl
printf '\033]133;A\007$ '
exec cat -v"#;
        let mut tabs = tabs_running(80, script, &[]);
        tabs.keep_commands(Some(Shell::Bash), Vec::new());
        if tabs.reopen(&saved, None, geom(80, 10), false).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let asking = |tabs: &Tabs| {
            tabs.entries
                .iter()
                .all(|e| e.core.asked_command().is_some())
        };
        assert!(pump_until(&mut tabs, asking), "both panels ask");
        for entry in &mut tabs.entries {
            entry.core.presented(true);
            entry.core.answer_offer(Answer::Run).expect("answered");
            // A key after the answer, so what the answer sent shows before it.
            let z = Key::plain('Z');
            entry
                .core
                .key(z, Mods::NONE, KeyEvent::Press)
                .expect("typed");
        }
        let screen = |entry: &TabEntry| {
            (0..10)
                .map(|row| entry.core.row_string(row))
                .collect::<String>()
        };
        assert!(
            pump_until(&mut tabs, |tabs| tabs
                .entries
                .iter()
                .all(|e| screen(e).contains('Z'))),
            "both shells read the answer"
        );
        assert!(
            screen(&tabs.entries[0]).contains("'abc'^MZ"),
            "a command the panel shows whole runs: {:?}",
            screen(&tabs.entries[0])
        );
        let cut = screen(&tabs.entries[1]);
        assert!(
            cut.contains("xxx'Z") && !cut.contains("^M"),
            "one it cuts is typed in, and nothing presses Enter: {cut:?}"
        );
    }

    /// Tabs reopened in a scratch directory with prog --resume abc to run without
    /// asking, whose shells run script with a fifo as $1, and the fifo. None where no
    /// child can be started.
    fn reopened_unasked(
        scratch: &crate::testutil::ScratchDir,
        script: &str,
        unasked: &str,
    ) -> Option<(Tabs, PathBuf)> {
        let root = scratch.path().canonicalize().expect("a directory");
        let fifo = root.join("go");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo runs");
        assert!(made.success());
        let dir = root.to_str().expect("a UTF-8 path");
        let argv = ["prog", "--resume", "abc"].map(str::to_string);
        let command = Command::new(dir, &argv).expect("a command");
        let tab = SavedTab {
            uid: None,
            screen: None,
            dir: Some(&root),
            command: Some(command.view()),
        };
        let saved = SavedWindow::encode(0, &[tab]).expect("a window");
        let mut tabs = tabs_running(80, script, &[fifo.to_str().expect("a UTF-8 path")]);
        let pattern = CommandPattern::parse(unasked).expect("a pattern");
        tabs.keep_commands(Some(Shell::Bash), vec![pattern]);
        if tabs.reopen(&saved, None, geom(80, 10), false).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return None;
        }
        Some((tabs, fifo))
    }

    #[test]
    fn a_command_run_without_asking_waits_for_the_shell_to_ask_for_bracketed_paste() {
        let scratch = crate::testutil::ScratchDir::new("tabs-bracketed");
        // A shell whose prompt is slow to expand: it marks the prompt, takes a while
        // before its line editor takes the terminal and prints it, then asks for
        // bracketed paste in a write of its own, each step once the test says so, and
        // shows the line it reads with its escapes made visible.
        let script = r#"printf '\033]133;A\007'
read -r _ < "$1"
stty -icanon -echo
printf '$ '
read -r _ < "$1"
printf '\033[?2004h'
IFS= read -r line
printf '%s\n' "$line" | cat -v
read -r _"#;
        let Some((mut tabs, fifo)) = reopened_unasked(&scratch, script, "prog --resume *") else {
            return;
        };
        let expanded = Instant::now() + Duration::from_millis(300);
        pump_until(&mut tabs, |_| Instant::now() >= expanded);
        std::fs::write(&fifo, "go\n").expect("the shell is told to go on");
        let prompted = |tabs: &Tabs| tabs.active().row_string(0).trim_end() == "$";
        assert!(pump_until(&mut tabs, prompted), "the prompt shows");
        std::fs::write(&fifo, "go\n").expect("the shell is told to go on");
        let line = "$ ^[[200~command env -- 'prog' '--resume' 'abc'^[[201~";
        let row = |tabs: &Tabs| tabs.active().row_string(0).trim_end().to_string();
        assert!(
            pump_until(&mut tabs, |tabs| row(tabs) == line),
            "the command is pasted bracketed, so no key binding reads it: {:?}",
            row(&tabs)
        );
    }

    #[test]
    fn a_shell_whose_line_editor_takes_the_terminal_silently_is_still_offered_the_command() {
        let scratch = crate::testutil::ScratchDir::new("tabs-silent");
        // The prompt is marked and printed in canonical mode, and the line editor then
        // takes the terminal without printing anything more.
        let script = r#"printf '\033]133;A\007$ '
read -r _ < "$1"
stty -icanon -echo
IFS= read -r line
printf 'read %s' "$line"
read -r _"#;
        let Some((mut tabs, fifo)) = reopened_unasked(&scratch, script, "htop") else {
            return;
        };
        let prompted = |tabs: &Tabs| tabs.active().row_string(0).trim_end() == "$";
        assert!(pump_until(&mut tabs, prompted), "the prompt shows");
        assert_eq!(tabs.active().asked_command(), None, "no editor reads yet");
        std::fs::write(&fifo, "go\n").expect("the shell is told to go on");
        assert!(
            pump_until(&mut tabs, |tabs| tabs.active().asked_command().is_some()),
            "the panel asks once the editor reads, though nothing more was printed"
        );
    }

    #[test]
    fn the_panel_goes_when_the_shell_leaves_its_prompt_and_stays_down_at_another() {
        let scratch = crate::testutil::ScratchDir::new("tabs-leaves");
        // A shell that starts a program at its prompt with no key pressed, as a timer or
        // a hook can, and the program marks a prompt of its own, as ssh to a host with
        // integration does. The exit after it keeps sh from running the program in its
        // own place.
        let script = r#"stty -icanon -echo
printf '\033]133;A\007$ '
read -r _ < "$1"
printf '\033]133;C\007'
sh -c 'printf "\033]133;A\007\$ "; read -r _'
exit"#;
        let Some((mut tabs, fifo)) = reopened_unasked(&scratch, script, "htop") else {
            return;
        };
        let asking = |tabs: &Tabs| tabs.active().asked_command().is_some();
        assert!(pump_until(&mut tabs, asking), "the panel asks");
        std::fs::write(&fifo, "go\n").expect("the shell is told to go on");
        let row = |tabs: &Tabs| tabs.active().row_string(0).trim_end().to_string();
        assert!(
            pump_until(&mut tabs, |tabs| row(tabs) == "$ $" && !asking(tabs)),
            "a key would reach the program, so no panel stands at its prompt: {:?}",
            row(&tabs)
        );
    }

    #[test]
    fn the_panel_goes_when_a_program_takes_the_alternate_screen_at_the_prompt() {
        let scratch = crate::testutil::ScratchDir::new("tabs-alt");
        // A hook at the prompt that opens a full-screen view without marking a command.
        let script = r#"stty -icanon -echo
printf '\033]133;A\007$ '
read -r _ < "$1"
printf '\033[?1049h'
read -r _"#;
        let Some((mut tabs, fifo)) = reopened_unasked(&scratch, script, "htop") else {
            return;
        };
        let asking = |tabs: &Tabs| tabs.active().asked_command().is_some();
        assert!(pump_until(&mut tabs, asking), "the panel asks");
        std::fs::write(&fifo, "go\n").expect("the shell is told to go on");
        assert!(
            pump_until(&mut tabs, |tabs| tabs
                .active()
                .row_string(0)
                .trim()
                .is_empty()
                && !asking(tabs)),
            "no panel over the full-screen view"
        );
    }
}
