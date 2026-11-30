//! Reading the grid: every question answered without changing anything.
//!
//! Three kinds of reader, and the distinction between the first two is load-bearing:
//!
//!   * **Display coordinates** — what is on screen *right now*, honouring how far the
//!     viewport is scrolled back ([`Screen::view_cell`], [`Screen::view_offset`]). The
//!     painter works here.
//!   * **Stream coordinates** — [`AbsRow`], naming a line of everything the child has
//!     ever printed, so a selection survives output scrolling under it
//!     ([`Screen::abs_row`], [`Screen::display_row`]). Anything stored across output
//!     works here.
//!   * **Derived spans** — the word, the logical line, the hyperlink under a cell, and
//!     the text a selection would copy.
//!
//! Mixing the first two is a bug with a name in this codebase: `abs_row` resolves a
//! *display* row, so handing it a live cursor row silently offsets the answer by the
//! scroll position (see [`Screen::cursor_abs_row`], which exists for exactly that).

// The grid's shared vocabulary: the types in `grid/mod.rs` and the imports it makes.
// `Screen`'s operations are split across these sibling modules, so each one works on
// the same definitions rather than re-importing them piecemeal.
use crate::grid::buffer::{Row, Scrolled};
use crate::grid::*;
use crate::platform::host::{self, Host};
use crate::platform::link;
use crate::platform::verdict::Refusal;

impl Screen {
    pub fn dimensions(&self) -> (usize, usize) {
        let b = self.active();
        (b.cols, b.rows)
    }

    pub fn is_alt(&self) -> bool {
        self.on_alt
    }

    /// The cursor position as `(row, col)`, 0-based.
    pub fn cursor(&self) -> (usize, usize) {
        let c = self.active().cursor;
        (c.row, c.col)
    }

    pub fn cursor_visible(&self) -> bool {
        self.cursor_visible
    }

    pub fn bracketed_paste(&self) -> bool {
        self.bracketed_paste
    }

    /// The mouse reporting the child asked for (off when it wants none).
    pub fn mouse_mode(&self) -> MouseMode {
        self.mouse
    }

    /// The cursor shape the child selected via `DECSCUSR` (default block).
    pub fn cursor_style(&self) -> CursorStyle {
        self.cursor_appearance.style
    }

    /// Whether the child asked the cursor to blink (default false; see
    /// [`CursorAppearance`]).
    pub fn cursor_blinks(&self) -> bool {
        self.cursor_appearance.blink
    }

    pub fn app_cursor_keys(&self) -> bool {
        self.app_cursor_keys
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    /// The cell at visible `(row, col)`; a blank cell if out of range.
    pub fn cell(&self, row: usize, col: usize) -> Cell {
        self.resolve(self.active().cell(row, col))
    }

    /// Combining marks attached to visible `(row, col)`, in arrival order; empty if
    /// none.
    pub fn marks_at(&self, row: usize, col: usize) -> impl Iterator<Item = char> + '_ {
        self.active()
            .line(row)
            .into_iter()
            .flat_map(move |r| r.marks(col))
    }

    /// How many lines the view is scrolled up into scrollback (0 = live bottom).
    /// Always 0 on the alt screen, which keeps no history.
    pub fn view_offset(&self) -> usize {
        if self.on_alt { 0 } else { self.view_offset }
    }

    /// Whether the view is currently showing history rather than the live bottom.
    pub fn is_scrolled(&self) -> bool {
        self.view_offset() > 0
    }

    /// How many lines of scrollback the primary screen holds.
    pub fn scrollback_len(&self) -> usize {
        self.primary.scrollback.len()
    }

    /// The heap this screen's **content** holds: both buffers' cells, combining side
    /// tables, row headers and ring capacity, tab stops, and the hyperlink table.
    ///
    /// This is the terminal's memory footprint in the only sense that scales with what
    /// the child prints, which is why it is measured structurally rather than sampled
    /// from the OS. It is computed from capacities, so it is *exact* and identical on
    /// every machine: a byte of growth is a real regression, never allocator noise. The
    /// perf gate holds it to that standard, and `/proc` sampling stays in the
    /// Tier 2 lab where fragmentation and allocator behaviour are the question.
    ///
    /// Deliberately excludes the fixed-size odds and ends — the title, the palette, the
    /// reply queue, the prompt and kitty stacks — which are bounded by construction and
    /// would only add a constant to every reading.
    pub fn storage_bytes(&self) -> usize {
        self.primary.storage_bytes()
            + self.alt.storage_bytes()
            + self.links.storage_bytes()
            + self.styles.storage_bytes()
    }

    /// Lines of history the *view* can scroll through: the primary's scrollback, or none
    /// at all on the alt screen, which does not show it (the history is still there
    /// behind it, which is why this is not [`Self::scrollback_len`]).
    ///
    /// Every scrollbar question is answered from here, so "the alt screen does not
    /// scroll" is stated once and the extent, the position, and a thumb drop cannot
    /// disagree about it.
    pub(super) fn scrollable_history(&self) -> i32 {
        if self.on_alt {
            0
        } else {
            self.scrollback_len() as i32
        }
    }

    /// What the scrollbar needs to size its thumb, in lines: how much content there is to
    /// scroll through (the history plus the screen), and how much of it is on screen.
    ///
    /// On the alt screen the content is exactly the viewport, so it reports as
    /// unscrollable — which is what hides the bar there, with no special case in the
    /// painter or the pointer.
    pub fn scroll_extent(&self) -> (i32, i32) {
        let rows = self.dimensions().1 as i32;
        (self.scrollable_history() + rows, rows)
    }

    /// How far down the whole history-plus-screen the view sits, in lines: 0 at the
    /// oldest line kept, the full history at the live bottom.
    ///
    /// This is [`Self::view_offset`] read the other way round. The offset counts lines
    /// *up* from the live bottom, because that is the direction the user scrolls back; a
    /// thumb travels *down* a track, so the scrollbar wants the complement.
    pub fn scroll_position(&self) -> i32 {
        self.scrollable_history() - self.view_offset() as i32
    }

    /// Put the view where a scrollbar thumb dropped it: `position` lines down the whole
    /// history-plus-screen, the inverse of [`Self::scroll_position`]. Clamped, so a drag
    /// flung past either end of the track rests at the oldest line or the live bottom.
    pub fn scroll_view_to(&mut self, position: i32) {
        let history = self.scrollable_history();
        self.view_offset = (history - position).clamp(0, history) as usize;
    }

    /// Scroll the view up into history by `n` lines, clamped to the top. A no-op on
    /// the alt screen.
    pub fn scroll_view_up(&mut self, n: usize) {
        if self.on_alt {
            return;
        }
        self.view_offset = (self.view_offset + n).min(self.primary.scrollback.len());
    }

    /// Scroll the view back down toward the live bottom by `n` lines.
    pub fn scroll_view_down(&mut self, n: usize) {
        self.view_offset = self.view_offset.saturating_sub(n);
    }

    /// Jump the view to the oldest scrollback line.
    pub fn scroll_view_to_top(&mut self) {
        if !self.on_alt {
            self.view_offset = self.primary.scrollback.len();
        }
    }

    /// Pin the view back to the live bottom (what fresh input does).
    pub fn scroll_view_to_bottom(&mut self) {
        self.view_offset = 0;
    }

    /// Keep a scrolled-back view anchored to the content it is showing after `pushed`
    /// rows left the screen for scrollback. The offset counts lines above the live
    /// bottom, so every row entering history moves the text under the user's eye one
    /// line further up; the offset has to grow with it or the view drifts. Output
    /// therefore never yanks the view back to the bottom: only the user does, by
    /// typing, pasting, or asking for the bottom.
    ///
    /// A view already at the live bottom stays there — `view_offset == 0` *is* what
    /// "follow the tail" means. The clamp to `scrollback.len()` is the full-ring case:
    /// history evicts from the front as fast as it grows, so a view parked at the very
    /// top holds while the oldest lines slide out from under it (as xterm does).
    pub(super) fn follow_history(&mut self, pushed: usize) {
        if pushed == 0 || self.view_offset == 0 {
            return;
        }
        self.view_offset = (self.view_offset + pushed).min(self.primary.scrollback.len());
    }

    /// Settle the two things a scroll leaves behind: the viewport follows the rows that
    /// retired into history, and a scroll that renumbered the stream ends the
    /// [`RowEpoch`] (see [`Scrolled`] for both, and for why a scroll can do both at once).
    ///
    /// Every scroll goes through here, so those two rules are stated once.
    pub(super) fn after_scroll(&mut self, scrolled: Scrolled) {
        self.follow_history(scrolled.pushed);
        if scrolled.renumbered {
            self.break_row_identity();
        }
    }

    /// The regime the grid's [`AbsRow`] ids currently belong to. A holder of row ids
    /// (the selection) keeps the epoch it minted them in and drops them when this
    /// changes, rather than resolving stale ids against a renumbered grid.
    pub fn row_epoch(&self) -> RowEpoch {
        self.epoch
    }

    /// End the current identity regime: the rows the outstanding ids named are gone or
    /// renumbered. See [`RowEpoch`] for the (short) list of things that do this.
    pub(super) fn break_row_identity(&mut self) {
        self.break_display_identity();
        // The marks hold row ids, and the ids no longer name the lines they named. Keeping
        // them would mean offering to jump to a prompt that is not there any more — the
        // same reason the selection is dropped here, and the same fix.
        //
        // *If* it was the primary stream that moved. Prompts name lines there — a shell
        // marks them, and a shell does not run on the alt screen — so an alt-screen scroll
        // or an `ED 2` inside `vim` renumbers nothing they point at. This is the same
        // over-broad clearing as the one `break_display_identity` exists for, one level
        // down: `vim` erasing its own screen would otherwise forget the whole session's
        // prompt history.
        if !self.on_alt {
            self.prompts.clear();
        }
    }

    /// End the regime for everything anchored to *what is on screen*, leaving the prompt
    /// marks alone.
    ///
    /// The alt-screen switch is why this is separate. Entering or leaving the alt screen
    /// shows a different set of cells, so a selection made over the old ones has to go —
    /// but the **primary buffer's rows are untouched**, and the prompts name lines in it,
    /// so those ids still resolve to exactly the lines they always did. Clearing them
    /// meant that running and quitting `vim` forgot every prompt older than the one the
    /// shell redraws on the way out, which is the entire history prompt-jump exists to
    /// walk.
    ///
    /// [`Self::break_row_identity`] is the stronger form, for when the stream itself has
    /// been renumbered.
    pub(super) fn break_display_identity(&mut self) {
        self.epoch = self.epoch.next();
    }

    /// The id of the line currently shown at display `row`.
    ///
    /// Display row 0 sits `view_offset` lines above the live screen, so it is that far
    /// back into history; add the rows already evicted off the front and the display row
    /// itself, and the result names a line rather than a position.
    pub fn abs_row(&self, row: usize) -> AbsRow {
        let b = self.active();
        let top = b.scrollback.len().saturating_sub(self.view_offset());
        b.abs_of(top + row)
    }

    /// The id of the line the cursor sits on, which is where the child is printing.
    ///
    /// Not the same question as [`Self::abs_row`], and the difference is the whole reason
    /// this exists: that one resolves a *display* row, which moves with the viewport, and
    /// this one resolves a *live* row, which does not. Output lands on the live screen
    /// whatever the user has scrolled to, so anything naming the row a byte was printed on
    /// (an OSC 133 mark) has to ask this. Asking the display instead puts the answer
    /// `view_offset` lines back in history the moment someone scrolls up to read.
    pub(super) fn cursor_abs_row(&self) -> AbsRow {
        let b = self.active();
        b.abs_of(b.scrollback.len() + b.cursor.row)
    }

    /// Where `abs` sits on screen right now, or `None` when it is not in the visible
    /// band — scrolled off above or below it, or aged out of history entirely. The
    /// painter uses the `None` to clip: a selection whose top has scrolled away still
    /// paints the part you can see.
    pub(super) fn display_row(&self, abs: AbsRow) -> Option<usize> {
        let b = self.active();
        let top = b.scrollback.len().saturating_sub(self.view_offset());
        let idx = b.stream_index(abs)?;
        let row = idx.checked_sub(top)?;
        (row < b.rows).then_some(row)
    }

    /// Whether `abs` still names a line that exists: not yet evicted off the front of
    /// history, not past the live bottom. (A row can exist without being on screen.)
    pub fn row_exists(&self, abs: AbsRow) -> bool {
        let b = self.active();
        abs >= b.abs_of(0) && abs < b.abs_end()
    }

    /// The cell at absolute `(row, col)`, blank when the row no longer exists. This is
    /// the selection's view of the grid: it reads the content the user picked, whatever
    /// the viewport has since done.
    pub(super) fn abs_cell(&self, row: AbsRow, col: usize) -> Cell {
        let packed = self
            .active()
            .abs_row(row)
            .and_then(|r| r.cells.get(col))
            .copied()
            .unwrap_or(PackedCell::BLANK);
        self.resolve(packed)
    }

    /// Combining marks at absolute `(row, col)`.
    pub(super) fn abs_marks(&self, row: AbsRow, col: usize) -> impl Iterator<Item = char> + '_ {
        self.active()
            .abs_row(row)
            .into_iter()
            .flat_map(move |r| r.marks(col))
    }

    /// The cell shown at display `(row, col)` honouring the scroll offset: the live
    /// cell when pinned to the bottom, else the scrollback row scrolled into view.
    pub fn view_cell(&self, row: usize, col: usize) -> Cell {
        let off = self.view_offset();
        let packed = if off == 0 {
            self.active().cell(row, col)
        } else {
            self.active()
                .view_row(row, off)
                .and_then(|r| r.cells.get(col))
                .copied()
                .unwrap_or(PackedCell::BLANK)
        };
        self.resolve(packed)
    }

    /// Combining marks at display `(row, col)` honouring the scroll offset, in
    /// arrival order; empty if none.
    pub fn view_marks(&self, row: usize, col: usize) -> impl Iterator<Item = char> + '_ {
        self.view_line(row)
            .into_iter()
            .flat_map(move |r| r.marks(col))
    }

    /// Whether display `(row, col)` carries any combining mark, honouring the scroll
    /// offset. The ink test uses this instead of `view_marks(..).next()` so a caller
    /// can ask the yes/no without starting an iterator it will not drain.
    pub fn view_has_marks(&self, row: usize, col: usize) -> bool {
        self.view_line(row).is_some_and(|r| r.has_marks(col))
    }

    /// The row shown at display `row` honouring the scroll offset: the live row when
    /// pinned to the bottom, else the scrollback row scrolled into view.
    pub(super) fn view_line(&self, row: usize) -> Option<&Row> {
        let off = self.view_offset();
        if off == 0 {
            self.active().line(row)
        } else {
            self.active().view_row(row, off)
        }
    }

    /// The text of a linear selection, `a`..`b` inclusive in absolute `(row, col)`
    /// cells (either order), **appended** to `out`. Rows join with `\n`, except a
    /// soft-wrapped row joins with nothing (the two rows are one logical line, so a
    /// selection across a wrap copies as unbroken text). Trailing blanks are dropped
    /// where a line or the selection ends. A row that joins the next keeps them, since
    /// a space in its last column is text, and drops only its wrap padding. Wide
    /// spacers are skipped, combining marks kept.
    ///
    /// Absolute rows, so it copies the lines the user picked no matter where the
    /// viewport has drifted to since — including lines that have scrolled out of sight
    /// entirely. Rows that have aged out of history read blank.
    ///
    /// Appends into a caller-owned buffer rather than returning a fresh `String`
    /// because the capture is re-taken on every cell a drag crosses; `TerminalCore`
    /// keeps one buffer for the life of the tab and this allocates nothing once it has
    /// grown. Trailing blanks are trimmed no further back than where each row began, so
    /// an existing prefix in `out` is never touched.
    pub fn selection_text_into(&self, a: (AbsRow, usize), b: (AbsRow, usize), out: &mut String) {
        let (start, end) = if a <= b { (a, b) } else { (b, a) };
        let cols = self.dimensions().0;
        let last_col = cols.saturating_sub(1);
        let buf = self.active();
        // Clip to the rows that still exist: the head of an old selection may have aged
        // out of history, and its tail cannot run past the live bottom.
        let start_row = start.0.max(buf.abs_of(0));
        let Some(end_row) = buf.abs_end().prev().map(|last| end.0.min(last)) else {
            return;
        };
        let mut row = start_row;
        while row <= end_row {
            let first = if row == start.0 { start.1 } else { 0 };
            let last = if row == end.0 { end.1 } else { last_col };
            // A soft wrap continues the same logical line: no newline.
            let joins = row != end_row && self.wraps(row);
            let padding = joins && self.ends_in_wrap_padding(row);
            // Append this row straight onto the shared buffer rather than into a fresh
            // per-row `String`, then, where the line ends, drop its trailing spaces in
            // place — no further back than where the row began, so an earlier row's
            // content is untouched.
            let row_start = out.len();
            for col in first..=last.min(last_col) {
                let cell = self.abs_cell(row, col);
                if cell.is_wide_spacer() || (padding && col == last_col) {
                    continue;
                }
                out.push(cell.rune);
                out.extend(self.abs_marks(row, col));
            }
            if !joins {
                while out.len() > row_start && out.ends_with(' ') {
                    out.pop();
                }
                if row != end_row {
                    out.push('\n');
                }
            }
            let Some(next) = row.next() else { break };
            row = next;
        }
    }

    /// The span `a`..`b` with each end widened to a whole wide character: an end on one
    /// half takes the other half too, so neither a highlight nor a copy can split a
    /// glyph. The two ends come back in the order they went in.
    pub fn whole_glyph_span(
        &self,
        a: (AbsRow, usize),
        b: (AbsRow, usize),
    ) -> ((AbsRow, usize), (AbsRow, usize)) {
        let last_col = self.dimensions().0.saturating_sub(1);
        let back = |(row, col): (AbsRow, usize)| match col.checked_sub(1) {
            Some(left) if self.abs_cell(row, col).is_wide_spacer() => (row, left),
            _ => (row, col),
        };
        let forward = |(row, col): (AbsRow, usize)| {
            if col < last_col && self.abs_cell(row, col).is_wide_leader() {
                (row, col + 1)
            } else {
                (row, col)
            }
        };
        if a <= b {
            (back(a), forward(b))
        } else {
            (forward(a), back(b))
        }
    }

    /// Whether absolute `row` soft-wrapped into the next one, so the two are one
    /// logical line. False for a row that has aged out of history.
    pub(super) fn wraps(&self, row: AbsRow) -> bool {
        self.active().abs_row(row).is_some_and(|r| r.wrapped)
    }

    /// Whether absolute `row` ends in wrap padding (see [`Row::ends_in_wrap_padding`]).
    fn ends_in_wrap_padding(&self, row: AbsRow) -> bool {
        let buf = self.active();
        let next = row.next().and_then(|n| buf.abs_row(n));
        buf.abs_row(row)
            .is_some_and(|r| r.ends_in_wrap_padding(next))
    }

    /// Whether the line on the live screen at display `row` soft-wrapped into the next.
    pub(super) fn row_wraps(&self, row: usize) -> bool {
        self.active().line(row).is_some_and(|r| r.wrapped)
    }

    /// The inclusive cell range of the word at display `(row, col)`, for a
    /// double-click selection. A word is a maximal run of non-boundary runes (see
    /// [`is_word_boundary`]); a wide glyph's spacer continues its leader's word.
    /// Clicking a boundary cell (whitespace, a bracket) selects just that cell.
    pub fn word_at(&self, row: AbsRow, col: usize) -> ((AbsRow, usize), (AbsRow, usize)) {
        let cols = self.dimensions().0;
        if col >= cols {
            return ((row, col), (row, col));
        }
        let is_word = |c: usize| {
            let cell = self.abs_cell(row, c);
            cell.is_wide_spacer() || !is_word_boundary(cell.rune)
        };
        if !is_word(col) {
            return ((row, col), (row, col));
        }
        let mut start = col;
        while start > 0 && is_word(start - 1) {
            start -= 1;
        }
        let mut end = col;
        while end + 1 < cols && is_word(end + 1) {
            end += 1;
        }
        ((row, start), (row, end))
    }

    /// The inclusive cell range of the whole logical line at absolute `row`, for a
    /// triple-click selection: it spans every row a soft wrap joined (a row's `wrapped`
    /// flag continues it into the next), edge to edge.
    ///
    /// The walk runs over the stream, not the visible band, so triple-clicking the first
    /// row on screen still takes the part of the line that wrapped in from above it.
    pub fn line_at(&self, row: AbsRow) -> ((AbsRow, usize), (AbsRow, usize)) {
        let cols = self.dimensions().0;
        let last_col = cols.saturating_sub(1);
        let b = self.active();
        let (first_row, end_row) = (b.abs_of(0), b.abs_end());
        let mut start = row;
        while let Some(above) = start.prev() {
            if start <= first_row || !self.wraps(above) {
                break;
            }
            start = above;
        }
        let mut end = row;
        while let Some(below) = end.next() {
            if below >= end_row || !self.wraps(end) {
                break;
            }
            end = below;
        }
        ((start, 0), (end, last_col))
    }

    /// The display rows the logical line at display row spans, clipped to the visible
    /// band, which is as far as an anchor's label is read. The clamps are safe because
    /// row is on screen and the line contains it: a bound that does not resolve is off
    /// the band on that side.
    pub(super) fn line_rows_on_screen(&self, row: usize) -> (usize, usize) {
        let rows = self.dimensions().1;
        let ((first, _), (last, _)) = self.line_at(self.abs_row(row));
        (
            self.display_row(first).unwrap_or(0),
            self.display_row(last).unwrap_or(rows.saturating_sub(1)),
        )
    }

    /// Whether display row ends in wrap padding, honoring the scroll offset.
    pub fn view_ends_in_wrap_padding(&self, row: usize) -> bool {
        self.ends_in_wrap_padding(self.abs_row(row))
    }

    /// The inclusive column span of display row belonging to an OSC 8 anchor id whose
    /// overall visible extent is start..=end. On multi-row anchors this returns only the
    /// anchor's own run on row, leaving leading indentation and trailing blank margins
    /// ununderlined.
    pub fn view_anchor_row_cols(
        &self,
        row: usize,
        start: (usize, usize),
        end: (usize, usize),
        id: LinkId,
    ) -> Option<(usize, usize)> {
        if row < start.0 || row > end.0 {
            return None;
        }
        let cols = self.dimensions().0;
        let last_col = cols.saturating_sub(1);
        if start.0 == end.0 {
            return Some((start.1.min(last_col), end.1.min(last_col)));
        }
        let line = self.view_line(row)?;
        if row == start.0 {
            let first = start.1.min(last_col);
            let mut last = first;
            while last + 1 < cols && line.cells.get(last + 1).is_some_and(|c| c.link == id) {
                last += 1;
            }
            Some((first, last))
        } else if row == end.0 {
            let last = end.1.min(last_col);
            let mut first = last;
            while first > 0 && line.cells.get(first - 1).is_some_and(|c| c.link == id) {
                first -= 1;
            }
            Some((first, last))
        } else {
            let first = self.first_non_gap(line, cols, id)?;
            if !line.cells.get(first).is_some_and(|c| c.link == id) {
                return None;
            }
            let mut last = first;
            while last + 1 < cols && line.cells.get(last + 1).is_some_and(|c| c.link == id) {
                last += 1;
            }
            Some((first, last))
        }
    }

    /// The hyperlink under display (row, col): the inclusive cell range its text
    /// occupies, in reading order, with the URL, the verdict on it and its anchor id left
    /// in probe. None when that cell is not inside one. A refused link is still a hit, so
    /// it can be shown as refused.
    ///
    /// For a bare URL the scan runs over the whole logical line, soft wraps joined and
    /// wrap padding dropped, because a URL printed near the right margin routinely
    /// continues on the next display row, and half a URL is not a URL. It reads rows
    /// above and below the viewport as far as the longest URL a link may hold, so a URL
    /// partly scrolled out of view still resolves whole, and the range returned is
    /// clipped to the viewport. That range is contiguous in reading order and may span
    /// rows: the first row from its start column to the right edge, then whole rows, then
    /// the last row to its end column.
    ///
    /// Wide glyphs are handled at both ends: probing a spacer probes its leader (the
    /// right half of a character is the character), and a range ending on a leader is
    /// widened over its spacer, so the underline never stops half a glyph short.
    ///
    /// An OSC 8 anchor short-circuits the scan. When the cell carries a LinkId, the child
    /// has said these cells are this link: the extent is what anchor_span joins, and the
    /// URL and verdict are the ones it interned. That holds for a refused anchor too, so
    /// a URL printed as its label is never offered in its place. The text scan is the
    /// fallback for every other cell, and judges what it finds by the same rules. It
    /// reads each anchored cell as a space, so a bare URL never runs into an anchor's
    /// text.
    pub fn link_at(
        &self,
        row: usize,
        col: usize,
        probe: &mut LinkProbe,
    ) -> Option<((usize, usize), (usize, usize))> {
        probe.text.clear();
        probe.runes.clear();
        probe.url.clear();
        probe.verdict = None;
        probe.anchor = LinkId::NONE;

        let (cols, rows) = self.dimensions();
        if col >= cols || row >= rows {
            return None;
        }
        let line = self.view_line(row)?;
        // The right half of a wide glyph belongs to the glyph on its left.
        let col = if line.cells.get(col).is_some_and(|c| c.is_wide_spacer()) {
            col.saturating_sub(1)
        } else {
            col
        };

        let id = line.cells.get(col).map_or(LinkId::NONE, |c| c.link);
        if let Some(target) = self.links.get(id) {
            let span = self.anchor_span(row, col, id);
            probe.url.push_str(&target.url);
            probe.anchor = id;
            probe.verdict = Some(match target.verdict {
                Verdict::Open if !self.label_agrees(span, id, probe) => {
                    Verdict::Refused(Refusal::LabelHost)
                }
                verdict => verdict,
            });
            return Some(span);
        }
        // Byte offset of the probed cell's rune, recorded as that rune is pushed.
        // Walk the logical line across soft wraps, including rows just off the top or
        // bottom of the viewport (bounded by LINK_URL_MAX) so a scrolled wrapped URL
        // still resolves whole.
        let mut at = None;
        let abs = self.abs_row(row);
        let ((line_first, _), (line_last, _)) = self.line_at(abs);
        let top_abs = self.abs_row(0);
        let bot_abs = self.abs_row(rows.saturating_sub(1));
        let extra = u64::try_from(LINK_URL_MAX / cols.max(1) + 2).unwrap_or(u64::MAX);
        let scan_first = line_first.max(AbsRow(top_abs.0.saturating_sub(extra)));
        let scan_last = line_last.min(AbsRow(bot_abs.0.saturating_add(extra)));
        let buf = self.active();
        let mut r_abs = scan_first;
        while r_abs <= scan_last {
            let Some(line) = buf.abs_row(r_abs) else {
                break;
            };
            let next_row = r_abs.next().filter(|&n| n <= scan_last);
            let padding = next_row.is_some_and(|n| line.ends_in_wrap_padding(buf.abs_row(n)));
            let limit = if padding {
                cols.saturating_sub(1)
            } else {
                cols
            };
            let has_marks = !line.combining.is_empty();
            for c in 0..limit {
                let Some(&cell) = line.cells.get(c) else {
                    break;
                };
                if cell.is_wide_spacer() {
                    continue;
                }
                if r_abs == abs && c == col {
                    at = Some(probe.text.len());
                }
                probe.runes.push((probe.text.len(), (r_abs, c)));
                if cell.link.is_set() {
                    probe.text.push(' ');
                    continue;
                }
                probe.text.push(cell.rune());
                if has_marks {
                    probe.text.extend(line.marks(c));
                }
            }
            let Some(next) = next_row else {
                break;
            };
            r_abs = next;
        }

        let found = crate::platform::link::find_at(&probe.text, at?)?;
        // found.end is exclusive, so the last rune inside the link is the one
        // covering the byte before it.
        let start_abs = probe.cell_at(found.start)?;
        let end_abs = probe.cell_at(found.end.checked_sub(1)?)?;
        probe.url.push_str(probe.text.get(found)?);
        probe.verdict = Some(verdict::judge(&probe.url, &self.hostname));
        let start = match self.display_row(start_abs.0) {
            Some(r) => (r, start_abs.1),
            None => (0, 0),
        };
        let mut end = match self.display_row(end_abs.0) {
            Some(r) => (r, end_abs.1),
            None => {
                let last_row = rows.saturating_sub(1);
                let last_col = if self.view_ends_in_wrap_padding(last_row) {
                    cols.saturating_sub(2)
                } else {
                    cols.saturating_sub(1)
                };
                (last_row, last_col)
            }
        };
        if self.view_cell(end.0, end.1).is_wide_leader() && end.1 + 1 < cols {
            end.1 += 1;
        }
        Some((start, end))
    }

    /// Whether the text of the anchor over span agrees with its target, already in
    /// probe's URL. The text is read as a reader sees it: in words that blank-looking
    /// cells end, the first running on from before the anchor and the last past it, with
    /// invisible marks dropped. A link may start a word or follow anything but an ASCII
    /// letter, so a quote, a bracket, a dash, a digit, a word in another script or
    /// "Visit:" in front of one does not hide it, while a scheme inside a longer word
    /// (xhttps://) is no link. Every link that starts by the anchor's end must name the
    /// target's host, and one whose host host::read refuses never agrees. Judged on
    /// every lookup rather than when the anchor is stored, because the text is printed
    /// after the sequence that opens it and can be overwritten.
    ///
    /// Only a word's first characters are read unless they begin a link, which is read
    /// as far as its host, so an ordinary label costs about one look at each cell. Kept
    /// out of line, so the lookup's other paths do not pay for its size.
    #[inline(never)]
    fn label_agrees(
        &self,
        (start, end): ((usize, usize), (usize, usize)),
        id: LinkId,
        probe: &mut LinkProbe,
    ) -> bool {
        let (cols, _) = self.dimensions();
        if cols == 0 {
            return true;
        }
        // Cover every soft-wrapped row from the anchor's opening row through its
        // closing row, including multi-row anchors across hard line breaks.
        let (first, last) = if start.0 == end.0 {
            self.line_rows_on_screen(start.0)
        } else {
            (
                self.line_rows_on_screen(start.0).0,
                self.line_rows_on_screen(end.0).1,
            )
        };
        let rows = (start.0, end.0);
        let cell = |n: usize| (first + n / cols, n % cols);
        let flat = |(r, c): (usize, usize)| r.saturating_sub(first) * cols + c;
        let total = (last.saturating_sub(first) + 1) * cols;
        let ink = |n: usize| self.ink_at(cell(n));

        // Back to the start of the word the anchor's text begins in.
        let mut n = flat(start);
        if !matches!(ink(n), Ink::Blank) {
            while n > 0 && !matches!(ink(n - 1), Ink::Blank) {
                n -= 1;
            }
        }
        let end = flat(end);
        let mut after_letter = false;
        while n <= end {
            match ink(n) {
                Ink::Blank => after_letter = false,
                Ink::Spacer => {}
                Ink::Rune(rune) => {
                    let folded = fold(rune);
                    // Every scheme reads_as_link accepts starts with one of these. A row's
                    // first cell starts a word to the eye, though a soft wrap runs the word
                    // on from the row above.
                    if matches!(folded, 'h' | 'f' | 'm')
                        && (!after_letter || n % cols == 0)
                        && let Some(link) = self.read_label_link(first, rows, id, n, total, probe)
                    {
                        if !link.agrees {
                            return false;
                        }
                        if link.crossed {
                            // The line the read ran on into reads on its own, so its words
                            // are read again from where the host ended.
                            n = link.stop;
                            after_letter = false;
                        } else {
                            // The rest of the word is the link's own.
                            n = self.next_blank(first, link.stop, end);
                        }
                        continue;
                    }
                    after_letter = folded.is_ascii_alphabetic();
                }
            }
            n += 1;
        }
        true
    }

    /// The first blank cell from flat cell from through end of the logical line starting
    /// at display row first, or end + 1. Walks a row at a time, since a long link's tail
    /// is most of what a lookup reads.
    fn next_blank(&self, first: usize, from: usize, end: usize) -> usize {
        let (cols, _) = self.dimensions();
        let mut n = from;
        while n <= end {
            let (r, c0) = (first + n / cols, n % cols);
            let Some(line) = self.view_line(r) else {
                return n;
            };
            let stop = (end - (n - c0)).min(cols.saturating_sub(1));
            for c in c0..=stop {
                if matches!(self.ink_in(line, c), Ink::Blank) {
                    return n - c0 + c;
                }
            }
            n += stop + 1 - c0;
        }
        n
    }

    /// Read label text from flat cell from of the logical line starting at display row
    /// first, as far as a link's host. rows is the first and last display row of anchor
    /// id, and the read crosses the margin where the anchor breaks across them, and runs
    /// on across a line break with no margin unless the next row opens with a link of its
    /// own. None when its first characters do not read as a link.
    fn read_label_link(
        &self,
        first: usize,
        rows: (usize, usize),
        id: LinkId,
        from: usize,
        total: usize,
        probe: &mut LinkProbe,
    ) -> Option<LabelLink> {
        let (cols, _) = self.dimensions();
        probe.text.clear();
        let mut scheme = ['\0'; SCHEME_READ];
        let mut read = 0;
        let mut in_authority = false;
        let mut ipv6_host = false;
        let mut crossed = false;
        let mut n = from;
        let mut at = (first + n / cols, n % cols);
        let mut row: Option<(usize, &Row)> = None;
        while n < total {
            let line = match row {
                Some((r, line)) if r == at.0 => line,
                _ => match self.view_line(at.0) {
                    Some(line) => {
                        row = Some((at.0, line));
                        line
                    }
                    None => break,
                },
            };
            match self.ink_in(line, at.1) {
                Ink::Blank => {
                    let Some(resume) = self.anchor_resumes(line, at, rows, id) else {
                        break;
                    };
                    at = resume;
                    n = at.0.saturating_sub(first) * cols + at.1;
                    crossed = true;
                    continue;
                }
                Ink::Spacer => {}
                Ink::Rune(rune) => {
                    if in_authority && ends_label_host(rune, &probe.text, ipv6_host) {
                        break;
                    }
                    if !in_authority && read >= SCHEME_READ {
                        break;
                    }
                    if let Some(slot) = scheme.get_mut(read) {
                        *slot = fold(rune);
                    }
                    read += 1;
                    probe.text.push(rune);
                    if line.has_marks(at.1) {
                        probe
                            .text
                            .extend(line.marks(at.1).filter(|&mark| !link::is_hidden(mark)));
                    }
                    ipv6_host |= in_authority && probe.text.ends_with("://[");
                    in_authority |= rune == '/' && probe.text.ends_with("://");
                }
            }
            n += 1;
            if at.1 + 1 < cols {
                at.1 += 1;
                continue;
            }
            at = (at.0 + 1, 0);
            if !line.wrapped {
                crossed = true;
                if self
                    .view_line(at.0)
                    .is_some_and(|below| self.begins_link(below, 0))
                {
                    break;
                }
            }
        }
        if !reads_as_link(scheme.get(..read.min(SCHEME_READ)).unwrap_or_default()) {
            return None;
        }
        if in_authority {
            let kept = probe
                .text
                .trim_end_matches(link::is_trailing_punctuation)
                .len();
            probe.text.truncate(kept);
        }
        let agrees = match (host::read(&probe.text), host::read(&probe.url)) {
            (Host::Name(label), Host::Name(target)) => label.eq_ignore_ascii_case(target),
            (Host::Absent, Host::Absent) => true,
            _ => false,
        };
        Some(LabelLink {
            agrees,
            stop: n,
            crossed,
        })
    }

    /// Where the text of anchor id resumes after the blank at at, when the anchor spans
    /// display rows top..=bottom and that blank is the margin where it breaks across
    /// lines: blanks from at to the end of a row the anchor continues from, then the next
    /// row's indentation, or the indentation of a row it continues onto, which a read
    /// reaches straight from the row above when the text there runs to the last column.
    /// None for a blank anywhere else, which ends the word as it does to the eye, and
    /// where the next line opens with a link of its own, which reads as a new link and
    /// is checked as one.
    fn anchor_resumes(
        &self,
        line: &Row,
        at: (usize, usize),
        (top, bottom): (usize, usize),
        id: LinkId,
    ) -> Option<(usize, usize)> {
        let cols = self.dimensions().0;
        let blank = |line: &Row, c: usize| self.shows_nothing(line, c);
        let (row, line) = if at.0 > top && at.0 <= bottom && (0..=at.1).all(|c| blank(line, c)) {
            (at.0, line)
        } else if at.0 < bottom && (at.1..cols).all(|c| blank(line, c)) {
            (at.0 + 1, self.view_line(at.0 + 1)?)
        } else {
            return None;
        };
        let col = (0..cols).find(|&c| !blank(line, c))?;
        let continues = line.cells.get(col).is_some_and(|cell| cell.link == id);
        (continues && !self.begins_link(line, col)).then_some((row, col))
    }

    /// Whether the text from cell col of line, as far as a blank, reads as a link.
    fn begins_link(&self, line: &Row, col: usize) -> bool {
        let mut scheme = ['\0'; SCHEME_READ];
        let mut read = 0;
        for c in col..self.dimensions().0 {
            if read >= SCHEME_READ {
                break;
            }
            match self.ink_in(line, c) {
                Ink::Blank => break,
                Ink::Spacer => {}
                Ink::Rune(rune) => {
                    if let Some(slot) = scheme.get_mut(read) {
                        *slot = fold(rune);
                    }
                    read += 1;
                }
            }
        }
        reads_as_link(scheme.get(..read).unwrap_or_default())
    }

    /// What display cell `at` shows a reader of a link's text. A space, a character that
    /// draws nothing, a braille blank and a concealed (SGR 8) cell all show a blank, so
    /// each ends a word, as it does to the eye.
    fn ink_at(&self, (r, c): (usize, usize)) -> Ink {
        match self.view_line(r) {
            Some(line) => self.ink_in(line, c),
            None => Ink::Blank,
        }
    }

    /// Whether cell c of line shows nothing, as ink_in reads it, and carries no mark that
    /// draws. The label read crosses only such cells at a margin.
    fn shows_nothing(&self, line: &Row, c: usize) -> bool {
        let Some(&cell) = line.cells.get(c) else {
            return false;
        };
        if !line.combining.is_empty() && !line.marks(c).all(link::is_hidden) {
            return false;
        }
        cell == PackedCell::BLANK || matches!(self.ink_in(line, c), Ink::Blank)
    }

    /// Whether cell c of line can sit in the margin between the lines of anchor id: a cell
    /// outside the anchor that shows nothing. Another anchor's blanks count, since they
    /// look the same as spaces.
    fn is_anchor_gap(&self, line: &Row, c: usize, id: LinkId) -> bool {
        line.cells.get(c).is_some_and(|cell| cell.link != id) && self.shows_nothing(line, c)
    }

    /// The first column of line that is not a gap of anchor id.
    fn first_non_gap(&self, line: &Row, cols: usize, id: LinkId) -> Option<usize> {
        (0..cols.min(line.cells.len())).find(|&c| !self.is_anchor_gap(line, c, id))
    }

    /// The last column of line that is not a gap of anchor id.
    fn last_non_gap(&self, line: &Row, cols: usize, id: LinkId) -> Option<usize> {
        (0..cols.min(line.cells.len()))
            .rev()
            .find(|&c| !self.is_anchor_gap(line, c, id))
    }

    /// ink_at for a row already in hand.
    fn ink_in(&self, line: &Row, c: usize) -> Ink {
        let Some(cell) = line.cells.get(c) else {
            return Ink::Blank;
        };
        if cell.is_wide_spacer() {
            return Ink::Spacer;
        }
        let rune = cell.rune();
        let concealed = self
            .styles
            .get(cell.style_id())
            .attrs
            .contains(Attrs::HIDDEN);
        if concealed || rune.is_whitespace() || rune == BRAILLE_BLANK || link::is_hidden(rune) {
            Ink::Blank
        } else {
            Ink::Rune(rune)
        }
    }

    /// The extent of the OSC 8 anchor id around (row, col): the contiguous run of cells
    /// carrying that id on row, extended across adjacent rows when only unlinked cells
    /// that show nothing separate the runs. That joins soft wraps (including
    /// wide-character wrap padding), hard newlines inside an open anchor, and indented
    /// wraps where a program closes and reopens the same URL across lines, while keeping
    /// separate anchors on the same row or separated by prose distinct. Anchors are
    /// interned by URL, so two anchors to one URL, the first ending its line and the
    /// second starting the next, join too: their cells are those of one anchor broken
    /// across the lines.
    ///
    /// Out of line so its loop layout stays independent of link_at.
    #[inline(never)]
    pub(super) fn anchor_span(
        &self,
        row: usize,
        col: usize,
        id: LinkId,
    ) -> ((usize, usize), (usize, usize)) {
        let (cols, rows) = self.dimensions();
        let Some(line) = self.view_line(row) else {
            return ((row, col), (row, col));
        };
        let mut start_row = row;
        let mut start_col = col;
        while start_col > 0
            && line
                .cells
                .get(start_col - 1)
                .is_some_and(|cell| cell.link == id)
        {
            start_col -= 1;
        }
        let mut end_row = row;
        let mut end_col = col;
        while end_col + 1 < cols
            && line
                .cells
                .get(end_col + 1)
                .is_some_and(|cell| cell.link == id)
        {
            end_col += 1;
        }

        let mut curr = line;
        while start_row > 0 {
            let Some(above) = self.view_line(start_row - 1) else {
                break;
            };
            if !above.has_link {
                break;
            }
            if !(0..start_col)
                .rev()
                .all(|c| self.is_anchor_gap(curr, c, id))
            {
                break;
            }
            let Some(prev_end) = self.last_non_gap(above, cols, id) else {
                break;
            };
            if !above
                .cells
                .get(prev_end)
                .is_some_and(|cell| cell.link == id)
            {
                break;
            }
            let mut prev_start = prev_end;
            while prev_start > 0
                && above
                    .cells
                    .get(prev_start - 1)
                    .is_some_and(|cell| cell.link == id)
            {
                prev_start -= 1;
            }
            start_row -= 1;
            start_col = prev_start;
            curr = above;
        }

        let mut curr = line;
        while end_row + 1 < rows {
            let Some(below) = self.view_line(end_row + 1) else {
                break;
            };
            if !below.has_link {
                break;
            }
            if !((end_col + 1)..cols).all(|c| self.is_anchor_gap(curr, c, id)) {
                break;
            }
            let Some(next_start) = self.first_non_gap(below, cols, id) else {
                break;
            };
            if !below
                .cells
                .get(next_start)
                .is_some_and(|cell| cell.link == id)
            {
                break;
            }
            let mut next_end = next_start;
            while next_end + 1 < cols
                && below
                    .cells
                    .get(next_end + 1)
                    .is_some_and(|cell| cell.link == id)
            {
                next_end += 1;
            }
            end_row += 1;
            end_col = next_end;
            curr = below;
        }

        ((start_row, start_col), (end_row, end_col))
    }

    /// A visible row as text: base runes with their combining marks, wide spacers
    /// skipped. For selection/copy later, and for readable test assertions.
    pub fn row_string(&self, row: usize) -> String {
        let b = self.active();
        let Some(r) = b.line(row) else {
            return String::new();
        };
        let mut s = String::new();
        for (col, cell) in r.cells.iter().enumerate() {
            if cell.is_wide_spacer() {
                continue;
            }
            s.push(cell.rune());
            s.extend(r.marks(col));
        }
        s
    }

    /// The whole visible screen as text, one row per line, trailing blanks
    /// trimmed. A debugging and golden-diff convenience.
    #[cfg(test)]
    pub fn dump(&self) -> String {
        let (_, rows) = self.dimensions();
        (0..rows)
            .map(|r| {
                let mut line = self.row_string(r);
                let trimmed = line.trim_end();
                line.truncate(trimmed.len());
                line
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A complete, human-diffable snapshot of the terminal state: dimensions,
    /// cursor, mode flags, the visible grid as text, and every non-default cell's
    /// colors and attributes. The golden-oracle tests assert this field-for-field,
    /// so a regression reads like a screenshot with a style key beneath it. A
    /// blank default cell is the omission: it shows as a space in `grid:` and
    /// carries no `style:` line.
    ///
    /// A row that soft-wrapped into the next is flagged `wrapped` beside its text.
    /// That is not cosmetic: the flag is what a copy across the wrap depends on, and
    /// it is invisible in the grid text (both a soft wrap and a hard newline just end
    /// the row), so without it a regression could not be seen here at all.
    pub fn snapshot(&self) -> String {
        use std::fmt::Write;
        let (cols, rows) = self.dimensions();
        let (cr, cc) = self.cursor();
        let mut out = String::new();
        let _ = writeln!(out, "size {cols}x{rows}");
        let _ = writeln!(out, "cursor {cr},{cc}");
        let _ = writeln!(
            out,
            "flags alt={} autowrap={} origin={} insert={} cursor_vis={} \
             bracketed={} appcursor={} keypad={}",
            self.on_alt,
            self.autowrap,
            self.origin_mode,
            self.insert_mode,
            self.cursor_visible,
            self.bracketed_paste,
            self.app_cursor_keys,
            self.keypad_app,
        );
        let _ = writeln!(out, "title {:?}", self.title);
        out.push_str("grid:\n");
        for r in 0..rows {
            let cont = if self.row_wraps(r) { " wrapped" } else { "" };
            let _ = writeln!(out, "|{}|{cont}", self.row_string(r));
        }
        out.push_str("style:\n");
        for r in 0..rows {
            for c in 0..cols {
                let cell = self.cell(r, c);
                // The wide-pair role is listed alongside the rendition even though it is
                // not part of one: it is invisible in the grid text above (a spacer is
                // skipped, a leader prints as its glyph), so without it a golden could
                // not tell a correctly paired wide glyph from an orphaned half.
                let plain = cell.fg == Color::Default
                    && cell.bg == Color::Default
                    && cell.attrs.is_empty()
                    && matches!(cell.width, CellWidth::Narrow);
                if !plain {
                    let _ = writeln!(
                        out,
                        "r{r}c{c} {:?} fg={:?} bg={:?} {:?} {:?}",
                        cell.rune, cell.fg, cell.bg, cell.attrs, cell.width
                    );
                }
            }
        }
        // What we said back. Half of what a terminal *does* is answer questions, and none
        // of it shows up on the grid — a wrong reply to `OSC 11` leaves the screen
        // pixel-identical and the editor's colours wrong. So a golden test that cannot
        // see the replies cannot see half the terminal. Only emitted when there are any,
        // so a fixture that asks nothing looks exactly as it did before.
        if !self.responses.is_empty() {
            out.push_str("replies:\n");
            for reply in split_replies(&self.responses) {
                let _ = writeln!(out, "{}", escape_reply(reply));
            }
        }
        out
    }
}

/// A link read_label_link found in an anchor's label: whether its host names the
/// target's, the flat cell the read stopped at, and whether the read crossed a line
/// break on the way.
struct LabelLink {
    agrees: bool,
    stop: usize,
    crossed: bool,
}

/// What a cell shows a reader of a link's text ([`Screen::ink_at`]).
enum Ink {
    /// Nothing: the word ends here.
    Blank,
    /// The right half of a wide glyph, which its leader already shows.
    Spacer,
    Rune(char),
}

/// U+2800 BRAILLE PATTERN BLANK, which draws as a space in every font that has it.
const BRAILLE_BLANK: char = '\u{2800}';

/// How many characters of a word decide whether it reads as a link: `https:/` and
/// `mailto:` are seven, and an eighth lets a `://` complete.
const SCHEME_READ: usize = 8;

/// Whether c ends the host of a link in label text that reads text so far: the
/// start of its path, query or fragment, a bracket, or anything that ends a URL. A
/// square bracket opens or closes an IPv6 host instead where one belongs.
fn ends_label_host(c: char, text: &str, ipv6_host: bool) -> bool {
    match c {
        c if c.is_ascii_alphanumeric() || matches!(c, '.' | '-') => false,
        '/' | '?' | '#' | '(' | ')' => true,
        '[' => !text.ends_with("://"),
        ']' => !ipv6_host,
        c => link::ends_url(c),
    }
}

/// Whether a word whose first characters, [`fold`]ed, are `scheme` reads as a link: an
/// allowed scheme and its colon, with a slash or backslash after it for the schemes that
/// take a host. A browser reads `https:\\host` and `https:/host` as `https://host`, so
/// a reader may too.
fn reads_as_link(scheme: &[char]) -> bool {
    const LINKS: [&str; 7] = [
        "https:/", "https:\\", "http:/", "http:\\", "file:/", "file:\\", "mailto:",
    ];
    LINKS.iter().any(|link| {
        let mut read = scheme.iter();
        link.chars().all(|want| read.next() == Some(&want))
    })
}

/// `c` as a reader takes it: fullwidth ASCII (`ｈ`) as ASCII, in lowercase.
fn fold(c: char) -> char {
    let ascii = match u32::from(c) {
        u @ 0xFF01..=0xFF5E => char::from_u32(u - 0xFEE0).unwrap_or(c),
        _ => c,
    };
    ascii.to_ascii_lowercase()
}

/// Whether a rune bounds a double-click word selection: whitespace, or one of the
/// brackets/quotes that fence a token. The set matches the common terminal default
/// (wezterm/xterm), so double-clicking selects a path or URL whole but stops at a
/// delimiter. A blank cell's rune is a space, so it bounds a word too.
pub(super) fn is_word_boundary(c: char) -> bool {
    c.is_whitespace() || matches!(c, '{' | '}' | '[' | ']' | '(' | ')' | '"' | '\'' | '`')
}

/// Split the reply buffer into individual replies, so a snapshot shows one per line.
///
/// Every reply we emit begins with `ESC`, which makes the boundary almost unambiguous —
/// the exception being the `ESC \` that *terminates* a DCS reply, which opens nothing and
/// belongs to the reply in front of it.
pub(super) fn split_replies(responses: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, &byte) in responses.iter().enumerate() {
        let terminator = responses.get(i + 1) == Some(&b'\\');
        if byte == 0x1b && i > start && !terminator {
            if let Some(reply) = responses.get(start..i) {
                out.push(reply);
            }
            start = i;
        }
    }
    if let Some(reply) = responses.get(start..)
        && !reply.is_empty()
    {
        out.push(reply);
    }
    out
}

/// One reply, readable: the control bytes named rather than printed, so a golden diff
/// reads like the sequence it is instead of a hex dump.
pub(super) fn escape_reply(reply: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for &byte in reply {
        match byte {
            0x1b => out.push_str("<ESC>"),
            0x07 => out.push_str("<BEL>"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => {
                let _ = write!(out, "<{byte:#04x}>");
            }
        }
    }
    out
}
