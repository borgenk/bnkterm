//! A tab's side of program resume. Its shell starts with a token, the reports its programs
//! make with it are kept, and the newest command is the one the tab is saved with.
//!
//! A tab reopened with a command offers it once its shell's line editor reads. A panel
//! under the prompt asks, and the answer runs it, types it in to edit, or drops it; typing
//! or pasting anything else, before the panel or at it, drops it too. A command the user
//! lets run without asking runs at once.
//!
//! ```text
//!   reopened ──▶ waiting ──the line editor reads──▶ asking ──enter──▶ typed in and run
//!                   │                                  ├──e──────▶ typed in
//!                   ├──any input──▶ dropped ◀──────────┴──esc, other input
//!                   └──the line editor reads, run without asking──▶ typed in and run
//! ```
//!
//! The shell is checked on each settle of its output, and on a timer for a while after
//! it marks a prompt, since a line editor can take the terminal without printing more.
//! The panel takes an answer only once a frame has shown it.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::app::terminal::{Answer, TerminalCore};
use crate::error::Result;
use crate::input::{Key, KeyEvent, Mods};
use crate::program_resume::{Command, CommandRef};
use crate::pty::{Pty, TtyMode};
use crate::shell_integration::Shell;
use crate::term_render::OfferLayout;

/// How often a waiting offer checks the shell after it marks a prompt, and for how long.
const CHECK_EVERY: Duration = Duration::from_millis(50);
const CHECK_FOR: Duration = Duration::from_secs(2);

/// How long after the line editor takes the terminal a command to run without asking
/// waits for the shell to ask for bracketed paste. An editor asks just after it takes the
/// terminal, which can be long after the prompt mark when the prompt is slow to expand, and
/// a command typed in before then is read as keystrokes, which key bindings can rewrite.
const PASTE_WAIT: Duration = Duration::from_millis(250);

/// A command offered at the shell's first prompt.
#[derive(Debug)]
pub(super) struct Offer {
    command: Command,
    /// The command as the shell reads it.
    line: String,
    /// The command as the panel shows it.
    shown: String,
    /// Runs as soon as the shell reads, with no panel.
    unasked: bool,
    /// The directory the tab's shell was in when it was saved. The tab is saved with it
    /// while the offer stands, since its new shell starts where the command does.
    shell_dir: Option<PathBuf>,
    /// When the shell marked the prompt the offer waits at, while it has not left it.
    prompted: Option<Instant>,
    /// When the offer first found the shell's line editor reading at that prompt.
    reading: Option<Instant>,
    /// When a waiting offer checks the shell next, without new output.
    check_at: Option<Instant>,
    /// The panel stands: the shell reads, and the user has not answered.
    asking: bool,
    /// Whether the last frame presented showed the panel, and if so whether it showed the
    /// whole command.
    drawn: Option<bool>,
}

impl TerminalCore {
    /// Offer command at the shell's first prompt, written for shell, asking first unless
    /// unasked. shell_dir is the directory the tab's shell was in when it was saved. For a
    /// core whose shell has not been spawned.
    pub(in crate::app) fn offer(
        &mut self,
        command: Command,
        shell: Shell,
        unasked: bool,
        shell_dir: Option<&Path>,
    ) {
        self.offer = Some(Offer {
            line: shell.command_line(command.view().argv()),
            shown: shown(command.view().argv()),
            command,
            unasked,
            shell_dir: shell_dir.map(Path::to_path_buf),
            prompted: None,
            reading: None,
            check_at: None,
            asking: false,
            drawn: None,
        });
    }

    /// Read the reports the tab's programs made since the last call. Whether the command
    /// the tab is saved with changed.
    pub(in crate::app) fn read_resume_reports(&mut self) -> bool {
        let reports = self.screen.take_resume_reports();
        let (Some(token), Some(shell)) = (&self.resume_token, self.pty.as_ref().map(Pty::pid))
        else {
            return false;
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        let mut changed = false;
        for body in reports {
            let report = crate::program_resume::read(&body, token, now);
            changed |= self.programs.apply(report, shell);
        }
        changed
    }

    /// Forget the commands of programs that ended. Whether the command the tab is saved
    /// with changed.
    pub(in crate::app) fn forget_ended_programs(&mut self) -> bool {
        self.programs.forget_ended()
    }

    /// The command the tab is saved with: the newest one a running program reported, or
    /// the one it offers until it has.
    pub(in crate::app) fn saved_command(&self) -> Option<CommandRef<'_>> {
        self.programs
            .newest()
            .or(self.offer.as_ref().map(|offer| &offer.command))
            .map(Command::view)
    }

    /// The directory the tab is saved with: the one its shell was in when it was saved
    /// while the offer stands, then the shell's own. A command runs without asking only
    /// where the tab's shell was, so the directory a report names must not become it.
    pub(in crate::app) fn saved_dir(&self) -> Option<&Path> {
        match &self.offer {
            Some(offer) => offer.shell_dir.as_deref(),
            None => self.shell_dir(),
        }
    }

    /// Whether the offer was answered or dropped since the last call, which changes the
    /// command the tab is saved with.
    pub(in crate::app) fn take_offer_change(&mut self) -> bool {
        std::mem::take(&mut self.offer_changed)
    }

    /// The command the panel asks about, as it shows it, while the panel stands: the user
    /// has not answered, the shell still reads at its prompt, and the grid holds the panel.
    pub(in crate::app) fn asked_command(&self) -> Option<&str> {
        self.asked_layout().map(|(shown, _)| shown)
    }

    fn asked_layout(&self) -> Option<(&str, OfferLayout)> {
        let offer = self.offer.as_ref().filter(|offer| offer.asking)?;
        if !(self.tty_mode == TtyMode::Raw && self.at_open_prompt()) {
            return None;
        }
        let (cols, rows) = self.screen.dimensions();
        let layout = OfferLayout::of(&offer.shown, cols, rows, self.geom.metrics)?;
        Some((&offer.shown, layout))
    }

    /// Whether the panel stands and the last frame presented showed it, so a key can
    /// answer it. Until then a key goes to the shell and drops the offer.
    pub(in crate::app) fn panel_on_screen(&self) -> bool {
        self.offer
            .as_ref()
            .is_some_and(|offer| offer.drawn.is_some())
            && self.asked_command().is_some()
    }

    /// Note that a frame was presented, showing this tab when shown.
    pub(in crate::app) fn presented(&mut self, shown: bool) {
        let drawn = self
            .asked_layout()
            .filter(|_| shown)
            .map(|(_, layout)| layout.whole());
        if let Some(offer) = &mut self.offer {
            offer.drawn = drawn;
        }
    }

    /// Whether the newest prompt the shell marked is one it has not left, on the main
    /// screen.
    fn at_open_prompt(&self) -> bool {
        !self.screen.is_alt()
            && self
                .screen
                .prompts()
                .last()
                .is_some_and(|prompt| prompt.output.is_none() && !prompt.ended)
    }

    /// Make the offer once the shell's line editor reads at a prompt of its own: one the
    /// shell marked and has run nothing at, with the terminal out of canonical mode and
    /// the shell itself holding it, so not a prompt of a program it started (ssh, a nested
    /// shell). The mark comes before the editor starts, and text typed in then is echoed
    /// by the kernel and read as keystrokes, unbracketed. A restored screen's prompts have
    /// all ended, so the first that counts is the new shell's. A command to run without
    /// asking runs once the shell asks for bracketed paste, or PASTE_WAIT after its editor
    /// reads for a shell that does not; any other raises the panel. Until then the offer
    /// checks again every CHECK_EVERY, for CHECK_FOR after the mark.
    ///
    /// A raised panel is checked the same way on each settle, and lowered when the shell
    /// no longer reads at its prompt, so a program started there with a prompt of its own
    /// is asked about afresh.
    pub(in crate::app) fn make_offer(&mut self, now: Instant) -> Result<()> {
        // Most tabs have no offer, and their settles read nothing from /proc.
        if self.offer.is_none() {
            return Ok(());
        }
        let open = self.at_open_prompt();
        let reads = open
            && self.tty_mode == TtyMode::Raw
            && self.pty.as_ref().is_some_and(Pty::holds_terminal);
        let Some(offer) = self.offer.as_mut() else {
            return Ok(());
        };
        offer.check_at = None;
        if offer.asking && reads {
            return Ok(());
        }
        if offer.asking {
            offer.asking = false;
            offer.drawn = None;
            self.dirty = true;
        }
        if !open {
            offer.prompted = None;
            offer.reading = None;
            return Ok(());
        }
        let prompted = *offer.prompted.get_or_insert(now);
        if !reads {
            offer.reading = None;
        } else if offer.unasked {
            let reading = *offer.reading.get_or_insert(now);
            if self.screen.bracketed_paste() || now >= reading + PASTE_WAIT {
                return self.close_offer(Answer::Run);
            }
        } else {
            offer.asking = true;
            self.dirty = true;
            return Ok(());
        }
        // A command waiting for bracketed paste is checked until PASTE_WAIT runs out,
        // whenever its editor started reading.
        let next = now + CHECK_EVERY;
        offer.check_at = (reads || next < prompted + CHECK_FOR).then_some(next);
        Ok(())
    }

    /// When a waiting offer checks the shell next, for the event loop to wake by.
    pub(in crate::app) fn offer_check_at(&self) -> Option<Instant> {
        self.offer.as_ref()?.check_at
    }

    /// Check the shell for a waiting offer whose time has come.
    pub(in crate::app) fn check_offer_if_due(&mut self, now: Instant) -> Result<()> {
        if self.offer_check_at().is_some_and(|at| at <= now) {
            self.refresh_tty_mode();
            self.make_offer(now)?;
        }
        Ok(())
    }

    /// Act on the user's answer to the panel on screen, which then goes. Run on a command
    /// the panel showed cut types it in, as Edit does: Enter runs only what the user could
    /// read. An answer to a panel not on screen does nothing.
    pub(in crate::app) fn answer_offer(&mut self, answer: Answer) -> Result<()> {
        if !self.panel_on_screen() {
            return Ok(());
        }
        let whole = self.offer.as_ref().and_then(|offer| offer.drawn) == Some(true);
        let answer = match answer {
            Answer::Run if !whole => Answer::Edit,
            answer => answer,
        };
        self.close_offer(answer)
    }

    /// Take the offer and act on answer. The command is typed in through the paste path,
    /// bracketed for a shell that asked, and Run presses Enter after it.
    fn close_offer(&mut self, answer: Answer) -> Result<()> {
        let Some(offer) = self.offer.take() else {
            return Ok(());
        };
        self.offer_changed = true;
        self.dirty = true;
        if answer == Answer::Dismiss {
            return Ok(());
        }
        self.paste(offer.line.into_bytes())?;
        if answer == Answer::Run {
            self.key(Key::Enter, Mods::NONE, KeyEvent::Press)?;
        }
        Ok(())
    }

    /// Drop the offer, asked or still waiting for the shell: input reached the shell, so
    /// the user is doing something else, and the command typed in after it would join
    /// their text.
    pub(super) fn drop_offer(&mut self) {
        if self.offer.take().is_some() {
            self.offer_changed = true;
            self.dirty = true;
        }
    }
}

/// argv as the panel shows it: the words apart by spaces, each one that would not read as
/// one word bare (empty, or holding a space or a quote) single-quoted.
fn shown<'a>(argv: impl Iterator<Item = &'a str>) -> String {
    let mut text = String::new();
    for word in argv {
        if !text.is_empty() {
            text.push(' ');
        }
        let bare = !(word.is_empty()
            || word.contains(|c: char| c.is_whitespace() || matches!(c, '\'' | '"' | '\\')));
        if bare {
            text.push_str(word);
        } else {
            text.push('\'');
            text.push_str(&word.replace('\'', r"'\''"));
            text.push('\'');
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use crate::app::terminal::resume::*;

    #[test]
    fn enter_runs_e_edits_and_escape_dismisses() {
        let e = |typed| Key::Char { typed, base: 'e' };
        for (key, mods, answer) in [
            (Key::Enter, Mods::NONE, Some(Answer::Run)),
            (Key::KeypadEnter, Mods::NONE, Some(Answer::Run)),
            (e('e'), Mods::NONE, Some(Answer::Edit)),
            (e('E'), Mods::SHIFT, Some(Answer::Edit)),
            (Key::Escape, Mods::NONE, Some(Answer::Dismiss)),
            // Anything else is the user typing at the shell: AltGr+E's euro sign and a
            // dead accent's é come from the e key too.
            (e('€'), Mods::NONE, None),
            (e('é'), Mods::NONE, None),
            (Key::Enter, Mods::SHIFT, None),
            (Key::Enter, Mods::ALT, None),
            (e('e'), Mods::CTRL, None),
            (Key::Escape, Mods::SHIFT, None),
            (Key::plain('y'), Mods::NONE, None),
            (Key::Up, Mods::NONE, None),
        ] {
            assert_eq!(Answer::of(key, mods), answer, "{key:?} with {mods:?}");
        }
    }

    #[test]
    fn the_panel_shows_each_argument_as_one_word() {
        let argv = ["prog", "--resume", "it's", "a b", "", "$HOME"];
        assert_eq!(
            shown(argv.into_iter()),
            r#"prog --resume 'it'\''s' 'a b' '' $HOME"#
        );
    }
}
