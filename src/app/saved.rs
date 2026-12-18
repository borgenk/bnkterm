//! The window's place among the saved windows: what a start opens, the processes it starts
//! for the other saved windows, and keeping this window saved while it runs.
//!
//! ```text
//!   start ─▶ claim every saved window no bnkterm has open ─┬─ newest: reopened here
//!            (none: a new window)                          └─ each other: bnkterm --window ID
//!   a tab opened, closed, moved or shown, a shell's cd ─▶ tabs written SAVE_DELAY later
//!   a tab whose shell ended ─▶ tabs written no sooner than SAVE_DELAY after it
//!   output on a tab, screens saved ─▶ its screen written SCREEN_DELAY later
//!   closed by the compositor ─▶ written now, and kept
//!   its last tab ended ─▶ the window goes, its tabs are forgotten FORGET_GRACE later
//!   killed, crashed, or the compositor gone ─▶ kept as last written
//! ```
//!
//! The files are written on a thread of their own, so the window never waits on the disk.
//! Writing a screen out is the window's own work, though, about 8 ms for a full history of
//! colored text, so screens are written less often than tabs.

use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::app::tabs::SavedChanges;
use crate::app::{State, Verbosity};
use crate::cli::Restore;
use crate::platform::ffi;
use crate::saved_windows::{Claim, Ending, SavedWindow, Saver, Store, Unreadable};

/// How long after a change the tabs are written. Changes inside it share one write.
const SAVE_DELAY: Duration = Duration::from_secs(2);

/// How long after output changes a screen the changed screens are written. Output inside
/// it shares one write, so a tab printing without pause is written this often.
const SCREEN_DELAY: Duration = Duration::from_secs(10);

/// How long a window whose last tab ended waits, gone from the screen, before it forgets
/// its tabs. At a shutdown a shell can end just before bnkterm does, and the window's tabs
/// must still be there at the next start: bnkterm is ended within this time and the tabs
/// stand.
const FORGET_GRACE: Duration = Duration::from_secs(2);

/// The most saved windows one start reopens. Each is a process of its own, so a pile of
/// saved windows must not start dozens at once; the rest wait for the next start.
const WINDOWS_MAX: usize = 16;

/// What a start opens.
#[derive(Default)]
pub(super) struct Opening {
    /// The saved window this process holds while it runs. None for a window that is not
    /// saved.
    pub(super) claim: Option<Claim>,
    /// The tabs to reopen, when there are any.
    pub(super) saved: Option<SavedWindow>,
    /// The other saved windows, each held until a process of its own takes it over.
    pub(super) others: Vec<Claim>,
}

/// Decide what this start opens. None when it opens nothing: the window --window named is
/// open in another process, no longer saved, or not one this version reads. A problem with
/// the saved windows is said on stderr and opens a window that is not saved. Turned off in
/// the config, a plain start reopens nothing, while --window still reopens what it names.
pub(super) fn open(restore: Restore, enabled: bool) -> Option<Opening> {
    let window = match restore {
        Restore::Fresh => return Some(Opening::default()),
        Restore::Window(id) => Some(id),
        Restore::Saved if enabled => None,
        Restore::Saved => return Some(Opening::default()),
    };
    let Some(store) = Store::from_environment() else {
        eprintln!("bnkterm: neither XDG_STATE_HOME nor HOME is set, so no tabs are saved");
        return Some(Opening::default());
    };
    match window {
        Some(id) => open_window(&store, id),
        None => Some(open_saved(&store)),
    }
}

/// --window ID: that saved window, or nothing.
fn open_window(store: &Store, id: crate::saved_windows::WindowId) -> Option<Opening> {
    let claim = match store.claim(id) {
        Ok(Some(claim)) => claim,
        Ok(None) => {
            eprintln!("bnkterm: window {id} is open or no longer saved");
            return None;
        }
        Err(error) => {
            report(store, &error);
            return None;
        }
    };
    match claim.read() {
        Ok(saved) => Some(Opening {
            saved: Some(saved),
            claim: Some(claim),
            others: Vec::new(),
        }),
        Err(why) => {
            set_aside(store, claim, &why);
            None
        }
    }
}

/// A plain start: the newest saved window no bnkterm has open, with the others to reopen
/// beside it, or a new window when there is none.
fn open_saved(store: &Store) -> Opening {
    let claims = match store.claim_saved(WINDOWS_MAX) {
        Ok(claims) => claims,
        Err(error) => {
            report(store, &error);
            return Opening::default();
        }
    };
    let mut readable = Vec::new();
    for claim in claims {
        match claim.read() {
            Ok(saved) => readable.push((claim, saved)),
            Err(why) => set_aside(store, claim, &why),
        }
    }
    let mut readable = readable.into_iter();
    let (claim, saved) = match readable.next() {
        Some((claim, saved)) => (claim, Some(saved)),
        None => match store.create() {
            Ok(claim) => (claim, None),
            Err(error) => {
                report(store, &error);
                return Opening::default();
            }
        },
    };
    Opening {
        claim: Some(claim),
        saved,
        others: readable.map(|(claim, _)| claim).collect(),
    }
}

/// Leave a saved window that does not read unopened, and say why. One no version can read
/// is removed; one another version wrote is left for it.
fn set_aside(store: &Store, claim: Claim, why: &Unreadable) {
    let id = claim.id();
    if let Unreadable::Damaged = why {
        eprintln!("bnkterm: saved window {id} is damaged, and is removed");
        if let Err(error) = claim.forget() {
            report(store, &error);
        }
    } else {
        eprintln!("bnkterm: saved window {id} is not reopened: {why}");
    }
}

fn report(store: &Store, error: &std::io::Error) {
    eprintln!(
        "bnkterm: saved windows in {}: {error}",
        store.path().display()
    );
}

/// Start a bnkterm for each of others, each reopening that saved window in a process group
/// of its own, as a window started from a launcher is. Each one's end is waited for on a
/// thread, so none is left a zombie of this process.
pub(super) fn reopen_elsewhere(others: Vec<Claim>, verbosity: Verbosity) {
    if others.is_empty() {
        return;
    }
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("bnkterm: cannot reopen the other saved windows: {error}");
            return;
        }
    };
    let sandboxed = crate::flatpak::sandboxed();
    for claim in others {
        let id = claim.id();
        // Held until now, so a bnkterm started meanwhile cannot take it first.
        drop(claim);
        // A process left in a Flatpak sandbox is killed with the sandbox when this window
        // closes. Started through flatpak-spawn, it runs in a sandbox of its own.
        let mut command = if sandboxed {
            let mut command = Command::new("flatpak-spawn");
            command.arg(&exe);
            command
        } else {
            Command::new(&exe)
        };
        command
            .arg("--window")
            .arg(id.to_string())
            .stdin(Stdio::null())
            .process_group(0);
        ffi::inherit_only_stdio(&mut command);
        match verbosity {
            Verbosity::Quiet => {}
            Verbosity::Verbose => {
                command.arg("--verbose");
            }
            Verbosity::Stats => {
                command.arg("--stats");
            }
        }
        match command.spawn() {
            Ok(mut child) => {
                let _ = std::thread::Builder::new()
                    .name("bnkterm-reopened".into())
                    .spawn(move || child.wait());
            }
            Err(error) => eprintln!("bnkterm: cannot reopen window {id}: {error}"),
        }
    }
}

/// This window's saved tabs while it runs.
pub(super) struct WindowSave {
    saver: Saver,
    /// Whether what each tab shows is saved with it.
    screens: bool,
    /// When the tabs are next written. The first change after a write sets it, and later
    /// changes ride the same write.
    tabs_due: Option<Instant>,
    /// When the screens output has changed are next written, set the same way.
    screens_due: Option<Instant>,
    /// When a tab last closed because its shell ended, or a program that reported how
    /// to start it again ended.
    ended: Option<Instant>,
}

impl WindowSave {
    /// Keep the window claim holds saved, with what each tab shows when screens is set.
    /// kept is what was reopened from it. None when no thread can be started to write.
    pub(super) fn start(claim: Claim, kept: Option<&SavedWindow>, screens: bool) -> Option<Self> {
        match Saver::start(claim, kept) {
            Ok(saver) => Some(Self {
                saver,
                screens,
                tabs_due: None,
                screens_due: None,
                ended: None,
            }),
            Err(error) => {
                eprintln!("bnkterm: cannot save this window's tabs: {error}");
                None
            }
        }
    }

    /// Arm the writes changes call for.
    fn note(&mut self, changes: SavedChanges, now: Instant) {
        if changes.tabs && self.tabs_due.is_none() {
            self.tabs_due = Some(now + SAVE_DELAY);
        }
        if changes.ended {
            // A shutdown ends the shells, their programs and bnkterm together. A tab whose
            // shell ended, or a command whose program did, is written out of the window
            // only once bnkterm has outlived it by SAVE_DELAY.
            self.ended = Some(now);
            self.tabs_due = self.tabs_due.max(Some(now + SAVE_DELAY));
        }
        if changes.screens && self.screens && self.screens_due.is_none() {
            self.screens_due = Some(now + SCREEN_DELAY);
        }
    }

    /// What a window the compositor closed writes before it goes: the changed screens, and
    /// the tabs, unless a shell or a program ended within SAVE_DELAY of now.
    fn closing_writes(&self, now: Instant) -> (bool, bool) {
        let just_ended = self.ended.is_some_and(|at| now < at + SAVE_DELAY);
        (
            self.tabs_due.is_some() && !just_ended,
            self.screens_due.is_some(),
        )
    }
}

impl State {
    /// Arm the writes the changes to the tabs since the last turn call for.
    pub(super) fn note_saved_changes(&mut self, now: Instant) {
        let changes = self.tabs.take_saved_changes();
        if let Some(save) = &mut self.window_save {
            save.note(changes, now);
        }
    }

    /// When the next write is due, for the loop's wait.
    pub(super) fn save_due(&self) -> Option<Instant> {
        let save = self.window_save.as_ref()?;
        save.tabs_due.into_iter().chain(save.screens_due).min()
    }

    /// Write the tabs and the screens whose time has come.
    pub(super) fn save_if_due(&mut self, now: Instant) {
        let Some(save) = &self.window_save else {
            return;
        };
        let due = |at: Option<Instant>| at.is_some_and(|at| at <= now);
        let (tabs, screens) = (due(save.tabs_due), due(save.screens_due));
        if screens {
            self.save_screens();
        }
        if tabs {
            self.save_tabs();
        }
    }

    fn save_tabs(&mut self) {
        let Some(save) = &mut self.window_save else {
            return;
        };
        save.tabs_due = None;
        if let Some(window) = self.tabs.saved(save.screens) {
            save.saver.window(window);
        }
    }

    fn save_screens(&mut self) {
        let Some(save) = &mut self.window_save else {
            return;
        };
        save.screens_due = None;
        let saver = &save.saver;
        self.tabs
            .save_screens(|key, screen| saver.screen(key, screen));
    }
}

/// Settle the saved tabs of a window that closed, and wait for them to be written.
///
/// Closed by the compositor, it keeps them, with what changed since the last write written
/// now, except a tab list a shell or a program ended within SAVE_DELAY of: a compositor can
/// close its windows at a logout while the shells and their programs are ending, and that
/// list would be short of them.
/// With its last tab ended it is gone for good: the window leaves the screen at once, and
/// its tabs are forgotten after FORGET_GRACE.
pub(super) fn finish(mut state: State) {
    if state.tabs.is_empty() {
        let Some(save) = state.window_save.take() else {
            return;
        };
        drop(state);
        std::thread::sleep(FORGET_GRACE);
        save.saver.end(Ending::Forget);
        return;
    }
    let now = Instant::now();
    state.note_saved_changes(now);
    let Some((tabs, screens)) = state.window_save.as_ref().map(|s| s.closing_writes(now)) else {
        return;
    };
    if screens {
        state.save_screens();
    }
    if tabs {
        state.save_tabs();
    }
    if let Some(save) = state.window_save.take() {
        save.saver.end(Ending::Keep);
    }
}

#[cfg(test)]
mod tests {
    use crate::app::saved::*;
    use crate::app::tests::window;
    use crate::keymode::Dir;
    use crate::saved_windows::WindowId;
    use crate::testutil::ScratchDir;

    /// A window of demo tabs titled titles, saved in scratch, with screens when screens is
    /// set.
    fn saved_window(
        scratch: &ScratchDir,
        titles: &[&str],
        screens: bool,
    ) -> (State, Store, WindowId) {
        let (mut state, _compositor) = window(titles);
        let store = Store::new(scratch.path().to_path_buf());
        let claim = store.create().expect("a window");
        let id = claim.id();
        state.window_save = WindowSave::start(claim, None, screens);
        (state, store, id)
    }

    /// What the window's file holds once its saver has written what was queued.
    fn written(state: &State, store: &Store, id: WindowId) -> Option<SavedWindow> {
        state.window_save.as_ref()?.saver.wait();
        store.read(id).ok()
    }

    fn layout(window: &SavedWindow) -> (usize, usize) {
        (window.tabs().count(), window.active())
    }

    #[test]
    fn a_command_a_timer_runs_arms_the_save_on_its_turn() {
        use crate::program_resume::Command;
        use crate::shell_integration::Shell;

        let scratch = ScratchDir::new("saved-offer-timer");
        let (mut state, _store, _id) = saved_window(&scratch, &["one"], false);
        let core = state.tabs.active_mut();
        let argv = ["true"].map(str::to_string);
        core.offer(
            Command::new("/", &argv).expect("a command"),
            Shell::Bash,
            true,
            None,
        );
        // A line editor that never asks for bracketed paste, so the command runs when the
        // wait for it runs out, on a timer and not on output.
        let script = r#"stty -icanon -echo; printf '\033]133;A\007$ '; read -r _; read -r _"#;
        if core.spawn_program(&["/bin/sh", "-c", script]).is_err() {
            eprintln!("fork/exec unavailable; skipping");
            return;
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.tabs.active().offer_check_at().is_none() {
            assert!(
                Instant::now() < deadline,
                "the offer waits for bracketed paste"
            );
            let _ = state.tabs.pump_all(false);
            std::thread::sleep(Duration::from_millis(5));
        }
        let now = Instant::now();
        state.note_saved_changes(now);
        state.save_if_due(now + SAVE_DELAY);
        assert_eq!(state.save_due(), None, "nothing waits to be written");

        std::thread::sleep(Duration::from_millis(300));
        state.service_timers(Instant::now()).expect("serviced");
        assert_eq!(state.tabs.active().saved_command(), None, "the command ran");
        assert!(
            state.save_due().is_some(),
            "the save is armed on the turn the command ran, so a crash before the next \
             event cannot leave it saved to run again"
        );
    }

    #[test]
    fn changes_are_written_together_once_the_delay_is_up() {
        let scratch = ScratchDir::new("saved-delay");
        let (mut state, store, id) = saved_window(&scratch, &["one", "two"], false);
        let now = Instant::now();
        state.note_saved_changes(now);
        assert_eq!(state.save_due(), None, "nothing has changed");
        assert_eq!(state.next_wake(now, now), None, "and the loop may sleep");

        state.tabs.cycle(Dir::Next, false);
        state.note_saved_changes(now);
        assert_eq!(state.save_due(), Some(now + SAVE_DELAY));
        assert_eq!(
            state.next_wake(now, now),
            Some(SAVE_DELAY),
            "the loop wakes for it"
        );

        let later = now + SAVE_DELAY / 2;
        state.tabs.move_active(Dir::Prev);
        state.note_saved_changes(later);
        state.save_if_due(later);
        assert_eq!(
            state.save_due(),
            Some(now + SAVE_DELAY),
            "a second change rides the first's write"
        );
        assert_eq!(
            written(&state, &store, id),
            None,
            "not written before its time"
        );

        state.save_if_due(now + SAVE_DELAY);
        let saved = written(&state, &store, id).expect("written");
        assert_eq!(layout(&saved), (2, 0), "both changes in one write");
        assert!(
            saved.tabs().all(|tab| tab.screen.is_none()),
            "no screens asked for"
        );
        assert_eq!(state.save_due(), None);
        assert_eq!(
            state.next_wake(now + SAVE_DELAY, now + SAVE_DELAY),
            None,
            "a write disarms its wake, or the loop spins on it"
        );
    }

    #[test]
    fn a_shell_that_ends_holds_its_tab_list_back() {
        let scratch = ScratchDir::new("saved-ended");
        let claim = Store::new(scratch.path().to_path_buf())
            .create()
            .expect("a window");
        let mut save = WindowSave::start(claim, None, false).expect("saving");
        let now = Instant::now();
        let changed = SavedChanges {
            tabs: true,
            ..SavedChanges::default()
        };
        let ended = SavedChanges {
            tabs: true,
            ended: true,
            ..SavedChanges::default()
        };
        save.note(changed, now);
        let late = now + SAVE_DELAY - Duration::from_millis(50);
        save.note(ended, late);
        assert_eq!(
            save.tabs_due,
            Some(late + SAVE_DELAY),
            "an end just before a write due for another change moves the write"
        );
        assert_eq!(
            save.closing_writes(late + SAVE_DELAY / 2),
            (false, false),
            "a window closed while a shell has just ended keeps the list it last wrote"
        );
        assert_eq!(save.closing_writes(late + SAVE_DELAY), (true, false));
    }

    #[test]
    fn a_window_whose_last_tab_ended_is_forgotten() {
        let scratch = ScratchDir::new("saved-forget");
        let (mut state, store, id) = saved_window(&scratch, &["one", "two"], true);
        state.save_screens();
        state.save_tabs();
        assert!(
            written(&state, &store, id).is_some(),
            "saved before it ended"
        );
        while let Some(tab) = state.tabs.active_id() {
            state.tabs.close(tab, false);
        }
        finish(state);
        assert!(
            store.claim(id).expect("the store").is_none(),
            "no later start reopens it"
        );
        assert!(
            store
                .claim_saved(WINDOWS_MAX)
                .expect("the store")
                .is_empty()
        );
        let left: Vec<_> = std::fs::read_dir(store.path())
            .expect("listed")
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .collect();
        assert_eq!(left, ["claim"], "its screens go with it");
    }

    #[test]
    fn a_window_the_compositor_closes_keeps_its_tabs_with_the_last_change() {
        let scratch = ScratchDir::new("saved-close");
        let (mut state, store, id) = saved_window(&scratch, &["one", "two", "three"], false);
        state.tabs.cycle(Dir::Prev, false);
        // Closed before the delay is up: the change is written now, not lost.
        finish(state);
        let claim = store
            .claim_when_free(id)
            .expect("the window is kept, and free for the next start");
        assert_eq!(layout(&claim.read().expect("reads")), (3, 2));
    }

    #[test]
    fn with_screens_saved_each_tab_keeps_what_it_shows() {
        let scratch = ScratchDir::new("saved-screens");
        let (mut state, store, id) = saved_window(&scratch, &["one", "two"], true);
        let now = Instant::now();
        state.note_saved_changes(now);
        assert_eq!(
            state.save_due(),
            Some(now + SCREEN_DELAY),
            "output armed the screens' write"
        );
        state.save_if_due(now + SCREEN_DELAY);
        state.tabs.cycle(Dir::Next, false);
        finish(state);
        let claim = store.claim_when_free(id).expect("kept");
        let saved = claim.read().expect("reads");
        let screens = claim.screens();
        let shown: Vec<_> = saved
            .tabs()
            .map(|tab| {
                let screen = screens
                    .read(tab.screen.expect("a screen named"))
                    .expect("saved");
                screen.contents().len()
            })
            .collect();
        assert_eq!(shown.len(), 2);
        assert!(
            shown.iter().all(|&len| len > 0),
            "each tab's screen has its rows"
        );

        let scratch = ScratchDir::new("saved-no-screens");
        let (mut state, store, id) = saved_window(&scratch, &["one", "two"], false);
        let now = Instant::now();
        state.note_saved_changes(now);
        assert_eq!(state.save_due(), None, "output alone is nothing to save");
        state.tabs.cycle(Dir::Next, false);
        finish(state);
        let saved = store.read(id).expect("kept");
        assert!(saved.tabs().all(|tab| tab.screen.is_none()));
        let left = std::fs::read_dir(store.path()).expect("listed").count();
        assert_eq!(
            left, 3,
            "the window, its lock and the claim lock, and no screen"
        );
    }
}
