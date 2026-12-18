//! The panel a reopened tab asks with before it runs the command its program left: the
//! word Resume, the command dimmed beside it, and the keys that answer.
//!
//! ```text
//!   ~/projects $ █
//!   ┌──────────────────────────────────────────────┐
//!   │ Resume  prog --resume 4f9a1c2e-7b3d-4e8a-9c… │
//!   │         enter run   e edit   esc dismiss     │
//!   └──────────────────────────────────────────────┘
//! ```
//!
//! It sits under the cursor's row, the prompt the command would be typed at, or above it
//! when the grid has no room below. A long command wraps at spaces over at most three
//! lines, the last cut with an ellipsis. Enter runs only a command the panel shows whole:
//! for one it cuts, Enter types it in as e does, and the hint says so.

use crate::panel::Panel;
use crate::platform::freetype::FontStyle;
use crate::platform::geom::Rect;
use crate::platform::grapheme;
use crate::term_render::preview::fit_cells;
use crate::term_render::{CellMetrics, OfferLayout, Painter};
use crate::width;

const LABEL: &str = "Resume";

/// The cells before the command: the label and two spaces.
const INDENT: usize = 8;

/// The keys, for a command the panel shows whole and for one it cuts.
const HINT_RUN: &str = "enter run   e edit   esc dismiss";
const HINT_EDIT: &str = "enter edit   esc dismiss";

/// The most lines the command takes.
const COMMAND_LINES: usize = 3;

impl OfferLayout {
    /// The panel's layout for command on a grid cols by rows, or None when the grid is
    /// too narrow or too short to hold it.
    pub fn of(command: &str, cols: usize, rows: usize, m: CellMetrics) -> Option<Self> {
        if m.w <= 0 || m.h <= 0 {
            return None;
        }
        let panel = Panel::roomy(m);
        let room = usize::try_from(panel.cols_within(cols as i32 * m.w)).unwrap_or(0);
        let width = room.checked_sub(INDENT).filter(|&width| width > 0)?;
        let mut lines = 0;
        let mut whole = true;
        let mut widest = 0;
        for (line, cut) in command_lines(command, width) {
            lines += 1;
            whole &= !cut;
            widest = widest.max(width::text_cells(line) + usize::from(cut));
        }
        // A line holds one cluster at least, so a wide one on the narrowest panel is
        // wider than the room.
        let fits = widest <= width && panel.height(lines + 1) <= rows as i32 * m.h;
        fits.then_some(Self {
            width,
            lines,
            whole,
            widest,
        })
    }

    /// Whether the panel shows the whole command, which Enter then runs.
    pub fn whole(&self) -> bool {
        self.whole
    }
}

impl Painter<'_> {
    /// The panel asking whether to run command, under the cursor's row. A grid too
    /// narrow or too short to hold it shows none.
    pub(super) fn push_offer(&mut self, command: &str, cols: usize, rows: usize) {
        let m = self.metrics;
        let Some(layout) = OfferLayout::of(command, cols, rows, m) else {
            return;
        };
        let (width, lines) = (layout.width, layout.lines);
        let hint = if layout.whole { HINT_RUN } else { HINT_EDIT };
        let (hint, hint_cut) = fit_cells(hint, width);
        let widest = layout
            .widest
            .max(width::text_cells(hint) + usize::from(hint_cut));
        let panel = Panel::roomy(m);
        let panel_w = panel.width((INDENT + widest) as i32);
        let panel_h = panel.height(lines + 1);
        let (top, bottom) = (self.cell_y(0), self.cell_y(rows));
        let cursor_row = (self.screen.cursor().0)
            .checked_add(self.screen.view_offset())
            .filter(|&row| row < rows);
        let y = match cursor_row {
            Some(row) if self.cell_y(row + 1) + panel_h <= bottom => self.cell_y(row + 1),
            Some(row) if self.cell_y(row) - panel_h >= top => self.cell_y(row) - panel_h,
            _ => bottom - panel_h,
        };
        let rect = Rect {
            x: self.cell_x(0),
            y,
            w: panel_w,
            h: panel_h,
        };

        let fg = self.theme.fg;
        let plate = Panel::plate(self.theme);
        let dim = plate.mix(fg, 3, 5);
        let mut pen = panel.open(self.list, self.strings, rect, fg, plate);
        pen.write_styled(0, 0, LABEL, fg, FontStyle::Bold);
        let indent = INDENT as i32;
        let texts = command_lines(command, width).chain(std::iter::once((hint, hint_cut)));
        for (index, (text, cut)) in texts.enumerate() {
            let index = index as i32;
            pen.write_styled(index, indent, text, dim, FontStyle::Regular);
            if cut {
                let end = indent + width::text_cells(text) as i32;
                pen.write_styled(index, end, "…", dim, FontStyle::Regular);
            }
        }
    }
}

/// command in lines of at most width cells, and at most COMMAND_LINES of them, each with
/// whether it is cut short of the rest: only the last can be, with room left for an
/// ellipsis.
fn command_lines(command: &str, width: usize) -> impl Iterator<Item = (&str, bool)> {
    let mut rest = command;
    let mut count = 0;
    std::iter::from_fn(move || {
        if rest.is_empty() || count == COMMAND_LINES {
            return None;
        }
        count += 1;
        if count == COMMAND_LINES {
            return Some(fit_cells(std::mem::take(&mut rest), width));
        }
        let (line, next) = split_line(rest, width);
        rest = next;
        Some((line, false))
    })
}

/// The start of text that fits width cells, and what follows it. The break is at the last
/// space that fits, which neither side keeps, or with none, after the last cluster that
/// fits. A cluster wider than the line is a line of its own, so every line takes one.
fn split_line(text: &str, width: usize) -> (&str, &str) {
    let mut used = 0;
    let mut space = None;
    for (at, cluster) in grapheme::graphemes(text) {
        if cluster == " " && at > 0 {
            space = Some(at);
        }
        used += usize::from(width::cluster_width(cluster)).max(1);
        if used > width {
            let (end, next) = match space {
                Some(space) => (space, space + 1),
                None if at > 0 => (at, at),
                None => (cluster.len(), cluster.len()),
            };
            return (
                text.get(..end).unwrap_or_default(),
                text.get(next..).unwrap_or_default(),
            );
        }
    }
    (text, "")
}

#[cfg(test)]
mod tests {
    use crate::color::Theme;
    use crate::platform::freetype::{FaceKey, FontStyle};
    use crate::render::display::{DisplayList, DrawCmd};
    use crate::term_render::tests::*;
    use crate::term_render::*;
    use crate::testutil::feed;

    /// The frame of s asking about command.
    fn list_offering(s: &Screen, command: &str) -> DisplayList {
        build_display_list(&FrameInputs {
            offer: Some(command),
            ..inputs(s, &Theme::default())
        })
    }

    /// The panel's plate, and its lines of text as they sit in its cells.
    fn panel(list: &[DrawCmd]) -> (Rect, Vec<String>) {
        let at = list
            .iter()
            .rposition(|c| matches!(c, DrawCmd::RoundRect { .. }))
            .expect("a panel");
        let DrawCmd::RoundRect { rect, .. } = list[at] else {
            unreachable!()
        };
        let (left, top) = (rect.x + M.w, rect.y + M.h / 2 + M.baseline);
        let mut lines: Vec<Vec<char>> = Vec::new();
        for (x, baseline, text) in cells_runs(&list[at..]) {
            let (line, col) = ((baseline - top) / M.h, (x - left) / M.w);
            let line = usize::try_from(line).expect("on the plate");
            if lines.len() <= line {
                lines.resize(line + 1, Vec::new());
            }
            let col = usize::try_from(col).expect("on the plate");
            for (n, c) in text.chars().enumerate() {
                if lines[line].len() <= col + n {
                    lines[line].resize(col + n + 1, ' ');
                }
                lines[line][col + n] = c;
            }
        }
        (rect, lines.into_iter().map(String::from_iter).collect())
    }

    #[test]
    fn the_panel_asks_under_the_prompt_with_the_word_resume_standing_out() {
        let mut s = Screen::new(60, 10);
        feed(&mut s, b"$ ");
        let list = list_offering(&s, "prog --resume 4f9a1c2e");
        let (rect, lines) = panel(&list);
        assert_eq!((rect.x, rect.y), (0, M.h), "on the row under the prompt");
        assert_eq!(
            lines,
            [
                "Resume  prog --resume 4f9a1c2e",
                "        enter run   e edit   esc dismiss",
            ]
        );
        let ink = |wanted: &str| {
            list.iter().find_map(|c| match c {
                DrawCmd::Cells {
                    text, face, color, ..
                } if text.trim() == wanted => Some((*face, *color)),
                _ => None,
            })
        };
        let fg = Theme::default().fg.to_u32();
        let (label_face, label_color) = ink("Resume").expect("the label");
        assert!(
            matches!(
                label_face,
                FaceKey::Prose {
                    style: FontStyle::Bold,
                    ..
                }
            ) && label_color == fg,
            "the label is bold in the foreground"
        );
        let (_, command_color) = ink("prog --resume 4f9a1c2e").expect("the command");
        assert_ne!(command_color, fg, "the command is dimmed");
    }

    #[test]
    fn the_panel_rises_above_a_prompt_on_the_last_row() {
        let mut s = Screen::new(60, 6);
        feed(&mut s, b"\r\n\r\n\r\n\r\n\r\n$ ");
        let (rect, _) = panel(&list_offering(&s, "htop"));
        assert_eq!(rect.y + rect.h, 5 * M.h, "its foot on the prompt's row");
    }

    #[test]
    fn a_long_command_wraps_at_spaces_and_is_cut_on_its_third_line() {
        let s = Screen::new(30, 10);
        let command = "prog --resume 4f9a1c2e-7b3d-4e8a-9c5f-2d6b8e1a3f70 --theme dark";
        let (_, lines) = panel(&list_offering(&s, command));
        assert_eq!(
            lines,
            [
                "Resume  prog --resume",
                "        4f9a1c2e-7b3d-4e8a-9",
                "        c5f-2d6b8e1a3f70 --…",
                "        enter edit   esc di…",
            ],
            "twenty cells a line: a break at the last space, a word too long for a line \
             broken where it fills it, an ellipsis past the third, and no Enter to run \
             what does not show"
        );
    }

    #[test]
    fn the_layout_says_whether_the_command_shows_whole_and_whether_a_panel_fits() {
        let whole = |command: &str, cols, rows| {
            OfferLayout::of(command, cols, rows, M).map(|layout| layout.whole())
        };
        let command = "prog --resume 4f9a1c2e-7b3d-4e8a-9c5f-2d6b8e1a3f70";
        assert_eq!(whole(command, 80, 10), Some(true));
        assert_eq!(whole(command, 30, 10), Some(true), "three lines hold it");
        let longer = format!("{command} --theme dark");
        assert_eq!(whole(&longer, 30, 10), Some(false), "cut past three lines");
        assert_eq!(whole(command, 10, 10), None, "no room for the command");
        assert_eq!(whole("htop", 80, 2), None, "no room for two lines");
        assert_eq!(whole("ab", 11, 10), Some(true), "a cell a line");
        assert_eq!(whole("日本", 11, 10), None, "a wide cluster past the room");
        assert_eq!(whole("htop", 80, 3), Some(true));
    }
}
