//! Replaying the grid: the bytes that rebuild this screen in a terminal of the same size.
//!
//! A terminal that attaches to a program already running has missed what the program
//! printed. The replay is that state written back out as escape sequences, so the
//! attaching terminal parses it like any other output and ends up holding the same
//! screen, history and modes.
//!
//! ```text
//!   RIS, colors, title, working directory
//!   primary rows, history first, prompt marks on their rows
//!   primary tab stops, margins, saved cursor, keyboard stack
//!   alt screen, when it is showing: the switch, then the same for its buffer
//!   cursor, character sets, pen, modes
//! ```
//!
//! Rows are printed in stream order from the home position, so history scrolls off the
//! top of the receiving screen the way it did here. A soft-wrapped row is printed
//! through its last column and left for the next glyph to wrap, which sets the wrap link
//! on the receiving side. Every other row ends in CR LF.
//!
//! A replay leaves out what belongs to the terminal showing the screen: the view's
//! scroll position, queued replies, clipboard writes and the bell. It also leaves out
//! program status records, and the alt buffer's cells while the primary is showing.
//!
//! A saved history is the rows alone, written the same way: what a tab showed, put back
//! above a new shell at the next start, with none of the modes the old programs left.

use crate::grid::buffer::{Buffer, Charsets, Cursor, Pen, Row, TAB_WIDTH, default_tabs};
use crate::grid::reply::push_sgr_params;
use crate::grid::*;
use crate::platform::bytes::{push_decimal, push_hex_nibble};

impl Screen {
    /// Append the bytes that rebuild this screen in a terminal of the same dimensions.
    ///
    /// The replay opens with a full reset, so the state the receiving terminal was in
    /// does not matter. It asks nothing the receiver would answer, with one exception:
    /// restoring in-band resize reports makes the receiver send its size.
    pub fn write_replay(&self, out: &mut Vec<u8>) {
        let mut replay = Replay {
            screen: self,
            out,
            style: Style::default(),
            link: LinkId::NONE,
            origin: false,
            charsets: Charsets::default(),
        };
        replay.out.extend_from_slice(b"\x1bc");
        replay.colors();
        replay.title();
        replay.cwd();
        replay.buffer(&self.primary, &self.prompts, &self.kitty_primary);
        if self.on_alt {
            // The primary keeps the cursor it had when the alt screen took over.
            let pen = Pen {
                fg: replay.style.fg,
                bg: replay.style.bg,
                attrs: replay.style.attrs,
                link: replay.link,
            };
            let charsets = replay.charsets;
            replay.place(&self.primary, self.primary.cursor, pen, false, charsets);
            // The switch that neither saves the cursor nor clears, so the primary's
            // saved cursor stays as it was just set.
            replay.out.extend_from_slice(b"\x1b[?47h");
            replay.buffer(&self.alt, &[], &self.kitty_alt);
        }
        let active = self.active();
        replay.place(
            active,
            active.cursor,
            self.pen,
            self.origin_mode,
            self.charsets,
        );
        replay.modes();
        // REP repeats the last character printed, which in the receiver is whichever
        // cell was painted last. A control ends that, and restating the shift already
        // in effect is a control that changes nothing.
        replay
            .out
            .push(if self.charsets.gl_is_g1 { 0x0e } else { 0x0f });
    }

    /// Append the primary screen's rows, history first, as the bytes that rebuild them on
    /// a screen of the same size, and leave that screen's cursor at the start of the line
    /// after them. The rows stop after the last one with anything on it, or where the
    /// shell's last prompt starts when no command was entered at it, so a new shell's
    /// prompt takes that one's place. Nothing else is written: no mode, title or color a
    /// program set, and nothing of the alt screen.
    pub fn write_history(&self, out: &mut Vec<u8>) {
        let buffer = &self.primary;
        let end = history_end(buffer, &self.prompts);
        if end == 0 {
            return;
        }
        let mut replay = Replay {
            screen: self,
            out,
            style: Style::default(),
            link: LinkId::NONE,
            origin: false,
            charsets: Charsets::default(),
        };
        let marks = prompt_marks(buffer, &self.prompts);
        let written = replay.rows(buffer, &marks, end);
        replay.set_style(Style::default());
        replay.set_link(LinkId::NONE);
        replay.out.extend_from_slice(b"\r\n");
        // A last command that printed nothing here (cd, or a program on the alt screen)
        // has its output and end marked on the row the cut prompt starts on, which is the
        // row the cursor is on now.
        let rest = marks.get(written..).unwrap_or_default();
        for &(_, mark) in rest
            .iter()
            .take_while(|(_, mark)| !matches!(mark, Mark::Start))
        {
            replay.mark(mark);
        }
    }

    /// Make this screen's primary rows the ones feed builds on a new screen of cols by
    /// rows, rewrapped to this screen's size. For a screen no output has reached yet.
    ///
    /// Only the rows, their history, their prompt marks and the cursor are taken from what
    /// feed builds. A mode, a title, a reply, a clipboard write or the alt screen in what
    /// it was fed goes with the screen it was fed to, so a damaged saved history cannot
    /// reach the shell that starts below it.
    pub fn restore_history(&mut self, cols: usize, rows: usize, feed: impl FnOnce(&mut Screen)) {
        let (keep_cols, keep_rows) = self.dimensions();
        let mut restored = Screen::new(cols, rows);
        restored.hostname = self.hostname.clone();
        feed(&mut restored);
        let mut primary = restored.primary;
        primary.saved = None;
        primary.scroll_top = 0;
        primary.scroll_bottom = primary.rows.saturating_sub(1);
        primary.tabs = default_tabs(primary.cols);
        primary.cursor.pending_wrap = false;
        self.alt = Buffer::new(primary.cols, primary.rows, 0);
        self.primary = primary;
        self.on_alt = false;
        self.styles = restored.styles;
        self.links = restored.links;
        // The shell that marked these is gone, so every command at them is over: no
        // status a new shell reports lands on one, and none is held back from a rewrap as
        // the prompt being typed at.
        self.prompts = restored.prompts;
        for prompt in &mut self.prompts {
            prompt.ended = true;
        }
        self.epoch = restored.epoch;
        self.pen = Pen::default();
        self.pen_style = (Style::default(), StyleId::DEFAULT);
        self.cluster_anchor = None;
        self.last_printed = None;
        self.view_offset = 0;
        self.resize(keep_cols, keep_rows);
    }
}

/// Where a saved history stops: after the last row with anything on it, or at the start of
/// the shell's last prompt while no command has been entered at it.
fn history_end(buffer: &Buffer, prompts: &[Prompt]) -> usize {
    let mut end = buffer.scrollback.len() + buffer.lines.len();
    let blank = |row: &Row| text_end(row, buffer.cols) == 0 && !row.wrapped;
    while end > 0 && buffer.stream_row(end - 1).is_some_and(blank) {
        end -= 1;
    }
    let waiting = prompts
        .last()
        .filter(|prompt| prompt.output.is_none())
        .and_then(|prompt| buffer.stream_index(prompt.row));
    waiting.map_or(end, |row| end.min(row))
}

/// A replay being written, with the receiving terminal's state as the bytes so far
/// leave it, so a rendition, link, origin mode or character set is sent only where it
/// changes.
struct Replay<'a> {
    screen: &'a Screen,
    out: &'a mut Vec<u8>,
    style: Style,
    /// The open hyperlink, as this screen's id for it.
    link: LinkId,
    origin: bool,
    charsets: Charsets,
}

impl Replay<'_> {
    /// The colors a program changed: each named color and palette entry that differs
    /// from the configured theme.
    fn colors(&mut self) {
        let (theme, base) = (&self.screen.theme, &self.screen.base_theme);
        let named = [
            (NamedColor::Foreground, theme.fg, base.fg),
            (NamedColor::Background, theme.bg, base.bg),
            (NamedColor::Cursor, theme.cursor, base.cursor),
        ];
        for (which, now, configured) in named {
            if now != configured {
                self.out.extend_from_slice(b"\x1b]");
                push_decimal(self.out, which as u32);
                self.out.push(b';');
                color::write_x11_color(now, self.out);
                self.out.extend_from_slice(b"\x1b\\");
            }
        }
        for index in 0..=u8::MAX {
            let now = theme.indexed(index);
            if now != base.indexed(index) {
                self.out.extend_from_slice(b"\x1b]4;");
                push_decimal(self.out, u32::from(index));
                self.out.push(b';');
                color::write_x11_color(now, self.out);
                self.out.extend_from_slice(b"\x1b\\");
            }
        }
    }

    /// The window title. Always sent, because a reset keeps the receiver's own.
    fn title(&mut self) {
        self.out.extend_from_slice(b"\x1b]2;");
        // The parser that stored the title ended it at any of these, so none is in it.
        // Checked anyway: one would end the sequence early and print the rest.
        let ends_osc = |byte: &u8| matches!(byte, 0x07 | 0x18 | 0x1a | 0x1b);
        let text = self.screen.title.bytes().filter(|byte| !ends_osc(byte));
        self.out.extend(text);
        self.out.extend_from_slice(b"\x1b\\");
    }

    /// The working directory the shell reported, percent-encoded as a file URL.
    fn cwd(&mut self) {
        let Some(path) = &self.screen.cwd else {
            return;
        };
        self.out.extend_from_slice(b"\x1b]7;file://");
        for byte in path.bytes() {
            if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
                self.out.push(byte);
            } else {
                self.out.push(b'%');
                push_hex_nibble(self.out, byte >> 4);
                push_hex_nibble(self.out, byte & 0x0f);
            }
        }
        self.out.extend_from_slice(b"\x1b\\");
    }

    /// One buffer: its rows, then the state that belongs to the buffer and can be set
    /// only while it is the active one.
    fn buffer(&mut self, buffer: &Buffer, prompts: &[Prompt], kitty: &[KittyFlags]) {
        self.set_origin(false);
        self.set_charsets(Charsets::default());
        self.out.extend_from_slice(b"\x1b[H");
        self.rows(
            buffer,
            &prompt_marks(buffer, prompts),
            buffer.scrollback.len() + buffer.lines.len(),
        );
        self.tab_stops(buffer);
        if buffer.scroll_top != 0 || buffer.scroll_bottom + 1 != buffer.rows {
            self.out.extend_from_slice(b"\x1b[");
            push_decimal(self.out, clamp_u32(buffer.scroll_top + 1));
            self.out.push(b';');
            push_decimal(self.out, clamp_u32(buffer.scroll_bottom + 1));
            self.out.push(b'r');
        }
        if let Some(saved) = buffer.saved {
            self.place(
                buffer,
                saved.cursor,
                saved.pen,
                saved.origin,
                saved.charsets,
            );
            self.out.extend_from_slice(b"\x1b7");
        }
        for flags in kitty {
            self.out.extend_from_slice(b"\x1b[>");
            push_decimal(self.out, flags.bits());
            self.out.push(b'u');
        }
    }

    /// The first count rows of a buffer, history first, printed from the home position,
    /// with the prompt marks on them. Returns how many of marks it wrote.
    fn rows(&mut self, buffer: &Buffer, marks: &[(usize, Mark)], count: usize) -> usize {
        let mut next_mark = 0;
        // Whether the row above wrapped into this one, in which case the cursor is
        // still on that row until this row's first cell prints.
        let mut continues = false;
        for index in 0..count {
            let Some(row) = buffer.stream_row(index) else {
                break;
            };
            let next = buffer.stream_row(index + 1).filter(|_| index + 1 < count);
            let cols = row.cells.len().min(buffer.cols);
            let wraps = row.wrapped && next.is_some();
            // A row that wraps is printed through its last column, so the glyph that
            // opens the next row is the one that wraps.
            let end = if wraps { cols } else { text_end(row, cols) };

            let mut col = 0;
            if continues {
                col = self.cell(row, 0, cols);
            }
            // The wrap that brought the cursor here may have scrolled, and a scroll
            // fills the new row with the pen's background.
            let filled = continues && self.style.bg != Color::Default;
            while let Some(&(_, mark)) = marks.get(next_mark).filter(|m| m.0 <= index) {
                self.mark(mark);
                next_mark += 1;
            }
            while col < end {
                col = self.cell(row, col, cols);
            }
            if filled && col < cols {
                self.set_style(Style::default());
                self.out.extend_from_slice(b"\x1b[K");
            }
            continues = wraps;
            if !wraps && index + 1 < count {
                // The line feed may scroll too.
                if self.style.bg != Color::Default {
                    self.set_style(Style {
                        bg: Color::Default,
                        ..self.style
                    });
                }
                self.out.extend_from_slice(b"\r\n");
            }
        }
        next_mark
    }

    /// Print the cell at a column and return the column after it, two on for a wide
    /// glyph.
    fn cell(&mut self, row: &Row, col: usize, cols: usize) -> usize {
        let Some(&cell) = row.cells.get(col) else {
            return col + 1;
        };
        self.set_style(self.screen.styles.get(cell.style_id()));
        self.set_link(cell.link);
        let rune = cell.rune();
        let wide = cell.is_wide_leader() && col + 1 < cols;
        // What would not land in exactly this cell prints as a blank: half of a wide
        // pair standing alone, a control character, and a rune whose width is not the
        // cell's, which is how a one-column screen stores a wide glyph.
        let narrow = !cell.is_wide_spacer() && !cell.is_wide_leader();
        let fits = wide || (narrow && !rune.is_control() && width(rune) == 1);
        if !fits {
            self.out.push(b' ');
            return col + 1;
        }
        // A cell built under grapheme clustering holds what the scalar rule would
        // spread over several cells, so it is printed under the mode. Switching the
        // mode off after each one also ends the cluster.
        let clustered = (wide && width(rune) < 2) || row.marks(col).any(|mark| width(mark) > 0);
        if clustered {
            self.out.extend_from_slice(b"\x1b[?2027h");
        }
        push_char(self.out, rune);
        for mark in row.marks(col) {
            push_char(self.out, mark);
        }
        if clustered {
            self.out.extend_from_slice(b"\x1b[?2027l");
        }
        if wide { col + 2 } else { col + 1 }
    }

    /// One shell integration mark, sent while the cursor is on the row it names.
    fn mark(&mut self, mark: Mark) {
        self.out.extend_from_slice(b"\x1b]133;");
        match mark {
            Mark::Start => self.out.push(b'A'),
            Mark::Output => self.out.push(b'C'),
            Mark::End(None) => self.out.push(b'D'),
            Mark::End(Some(code)) => {
                self.out.extend_from_slice(b"D;");
                if code < 0 {
                    self.out.push(b'-');
                }
                push_decimal(self.out, code.unsigned_abs());
            }
        }
        self.out.extend_from_slice(b"\x1b\\");
    }

    /// Tab stops, when they are not the default of one every eight columns: all
    /// cleared, then each set at its column.
    fn tab_stops(&mut self, buffer: &Buffer) {
        let stops = buffer.tabs.get(..buffer.cols).unwrap_or(&buffer.tabs);
        let is_default = |(col, &stop): (usize, &bool)| stop == (col % TAB_WIDTH == 0);
        if stops.iter().enumerate().all(is_default) {
            return;
        }
        self.out.extend_from_slice(b"\x1b[3g");
        for (col, _) in stops.iter().enumerate().filter(|(_, stop)| **stop) {
            self.out.extend_from_slice(b"\x1b[");
            push_decimal(self.out, clamp_u32(col + 1));
            self.out.extend_from_slice(b"G\x1bH");
        }
    }

    /// Put the receiving cursor where this one is, pending wrap included, with the
    /// origin mode, character sets and pen that go with it.
    fn place(
        &mut self,
        buffer: &Buffer,
        cursor: Cursor,
        pen: Pen,
        origin: bool,
        charsets: Charsets,
    ) {
        self.set_origin(origin);
        // Under origin mode a position counts from the top margin.
        let row = if origin {
            cursor.row.saturating_sub(buffer.scroll_top)
        } else {
            cursor.row
        };
        let last = buffer.cols.saturating_sub(1);
        // A wrap is pending only after a glyph lands in the last column, so the glyph
        // there is printed again. Not on a row that has since wrapped, where the print
        // would cut the wrap link.
        let reprint = buffer
            .lines
            .get(cursor.row)
            .filter(|line| cursor.pending_wrap && cursor.col == last && !line.wrapped);
        match reprint {
            Some(line) => {
                let spacer = line.cells.get(last).is_some_and(|c| c.is_wide_spacer());
                let start = if spacer { last.saturating_sub(1) } else { last };
                self.move_to(row, start);
                self.set_charsets(Charsets::default());
                self.cell(line, start, buffer.cols);
            }
            None => self.move_to(row, cursor.col),
        }
        self.set_charsets(charsets);
        self.set_style(pen.style());
        self.set_link(pen.link);
    }

    /// The modes that are not at their power-on setting. Sent last, because insert
    /// mode, autowrap and grapheme clustering change how the rows above would print.
    fn modes(&mut self) {
        let screen = self.screen;
        let private = [
            (1, screen.app_cursor_keys, false),
            (7, screen.autowrap, true),
            (25, screen.cursor_visible, true),
            (1000, screen.mouse.protocol == MouseProtocol::Press, false),
            (
                1002,
                screen.mouse.protocol == MouseProtocol::ButtonEvent,
                false,
            ),
            (
                1003,
                screen.mouse.protocol == MouseProtocol::AnyEvent,
                false,
            ),
            (1004, screen.focus_events, false),
            (1006, screen.mouse.sgr, false),
            (2004, screen.bracketed_paste, false),
            (2026, screen.synchronized, false),
            (2027, screen.grapheme_clustering, false),
            (2048, screen.in_band_resize, false),
            (DETACH_MODE.into(), screen.detach_reports, false),
        ];
        for (mode, on, power_on) in private {
            if on != power_on {
                self.out.extend_from_slice(b"\x1b[?");
                push_decimal(self.out, mode);
                self.out.push(if on { b'h' } else { b'l' });
            }
        }
        if screen.insert_mode {
            self.out.extend_from_slice(b"\x1b[4h");
        }
        if screen.keypad_app {
            self.out.extend_from_slice(b"\x1b=");
        }
        if screen.cursor_appearance != CursorAppearance::default() {
            // DECSCUSR numbers the shapes in pairs, the blinking one first.
            let shape = match screen.cursor_appearance.style {
                CursorStyle::Block => 1,
                CursorStyle::Underline => 3,
                CursorStyle::Bar => 5,
            };
            let steady = u32::from(!screen.cursor_appearance.blink);
            self.out.extend_from_slice(b"\x1b[");
            push_decimal(self.out, shape + steady);
            self.out.extend_from_slice(b" q");
        }
        let level = match screen.modify_other_keys {
            ModifyOtherKeys::Off => None,
            ModifyOtherKeys::Level1 => Some(b'1'),
            ModifyOtherKeys::Level2 => Some(b'2'),
        };
        if let Some(level) = level {
            self.out.extend_from_slice(b"\x1b[>4;");
            self.out.push(level);
            self.out.push(b'm');
        }
    }

    /// CUP to a 0-based position.
    fn move_to(&mut self, row: usize, col: usize) {
        self.out.extend_from_slice(b"\x1b[");
        push_decimal(self.out, clamp_u32(row + 1));
        self.out.push(b';');
        push_decimal(self.out, clamp_u32(col + 1));
        self.out.push(b'H');
    }

    fn set_style(&mut self, style: Style) {
        if style == self.style {
            return;
        }
        self.out.extend_from_slice(b"\x1b[");
        push_sgr_params(self.out, style);
        self.out.push(b'm');
        self.style = style;
    }

    fn set_link(&mut self, link: LinkId) {
        if link == self.link {
            return;
        }
        self.out.extend_from_slice(b"\x1b]8;;");
        if let Some(target) = self.screen.links.get(link) {
            self.out.extend_from_slice(target.url.as_bytes());
        }
        self.out.extend_from_slice(b"\x1b\\");
        self.link = link;
    }

    /// Origin mode. Setting it either way homes the receiving cursor.
    fn set_origin(&mut self, origin: bool) {
        if origin == self.origin {
            return;
        }
        self.out
            .extend_from_slice(if origin { b"\x1b[?6h" } else { b"\x1b[?6l" });
        self.origin = origin;
    }

    fn set_charsets(&mut self, charsets: Charsets) {
        let designation = |charset: Charset| match charset {
            Charset::Ascii => b'B',
            Charset::DecSpecialGraphics => b'0',
        };
        if charsets.g0 != self.charsets.g0 {
            self.out.extend_from_slice(b"\x1b(");
            self.out.push(designation(charsets.g0));
        }
        if charsets.g1 != self.charsets.g1 {
            self.out.extend_from_slice(b"\x1b)");
            self.out.push(designation(charsets.g1));
        }
        if charsets.gl_is_g1 != self.charsets.gl_is_g1 {
            // SO maps GL to G1, SI back to G0.
            self.out.push(if charsets.gl_is_g1 { 0x0e } else { 0x0f });
        }
        self.charsets = charsets;
    }
}

/// A shell integration mark to replay.
#[derive(Clone, Copy)]
enum Mark {
    Start,
    Output,
    End(Option<i32>),
}

/// The prompt marks to send, in order, each with the stream index of its row.
///
/// A mark records the row the cursor is on when it arrives, and an output or end mark
/// applies to the newest prompt. So the marks go out in list order, on rows that only
/// move down, which is the order prompts are in until a screen clear puts a newer one
/// above an older one. The older one is then left out, and an output row outside its
/// prompt's span is sent on the prompt's own row.
fn prompt_marks(buffer: &Buffer, prompts: &[Prompt]) -> Vec<(usize, Mark)> {
    let rows = buffer.scrollback.len() + buffer.lines.len();
    let index = |row: AbsRow| buffer.stream_index(row).filter(|&i| i < rows);
    // Newest first, keeping each prompt that is above every one kept so far.
    let mut kept: Vec<(usize, &Prompt)> = Vec::new();
    let mut ceiling = rows;
    for prompt in prompts.iter().rev() {
        if let Some(row) = index(prompt.row).filter(|&row| row < ceiling) {
            kept.push((row, prompt));
            ceiling = row;
        }
    }
    kept.reverse();

    let mut marks = Vec::with_capacity(kept.len() * 3);
    for (i, &(row, prompt)) in kept.iter().enumerate() {
        let below = kept.get(i + 1).map_or(usize::MAX, |next| next.0);
        marks.push((row, Mark::Start));
        let mut at = row;
        if let Some(output) = prompt.output {
            at = index(output)
                .filter(|o| (row..=below).contains(o))
                .unwrap_or(row);
            marks.push((at, Mark::Output));
        }
        if prompt.ended {
            marks.push((at, Mark::End(prompt.exit)));
        }
    }
    marks
}

/// One past the last column of a row that holds anything: a cell that is not the
/// default blank, or a combining mark.
fn text_end(row: &Row, cols: usize) -> usize {
    let cells = row.cells.get(..cols).unwrap_or(&row.cells);
    let cell_end = cells
        .iter()
        .rposition(|cell| *cell != PackedCell::BLANK)
        .map_or(0, |col| col + 1);
    let mark_end = row
        .combining
        .iter()
        .map(|mark| mark.col + 1)
        .max()
        .unwrap_or(0);
    cell_end.max(mark_end).min(cols)
}

fn push_char(out: &mut Vec<u8>, c: char) {
    let mut utf8 = [0u8; 4];
    out.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
}

/// A row or column number as an escape sequence parameter.
fn clamp_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}
