//! A replay rebuilds the screen it was written from: the rows and their history, the
//! cursor, and the modes a program left set.

use std::fmt::Write;

use crate::grid::buffer::{Buffer, Cursor, Pen};
use crate::grid::tests::anchor;
use crate::grid::*;
use crate::testutil::feed;

/// A fresh screen of the same size, fed the replay of s.
fn replayed(s: &Screen) -> Screen {
    let (cols, rows) = s.dimensions();
    let mut bytes = Vec::new();
    s.write_replay(&mut bytes);
    let mut copy = Screen::new(cols, rows);
    feed(&mut copy, &bytes);
    copy
}

fn pen_text(s: &Screen, pen: Pen) -> String {
    let link = s.links.get(pen.link).map(|target| target.url.as_str());
    format!(
        "fg={:?} bg={:?} {:?} link={link:?}",
        pen.fg, pen.bg, pen.attrs
    )
}

/// A cursor as a replay carries it. A pending wrap is restored by printing the last
/// column again, which a replay does not do on a row that wrapped after the cursor
/// stopped there: the print would cut the wrap link.
fn cursor_text(b: &Buffer, cursor: Cursor) -> String {
    let wrapped = b.lines.get(cursor.row).is_some_and(|row| row.wrapped);
    format!(
        "{},{} pending={}",
        cursor.row,
        cursor.col,
        cursor.pending_wrap && !wrapped
    )
}

fn buffer_text(s: &Screen, name: &str, b: &Buffer, kitty: &[KittyFlags], out: &mut String) {
    let _ = writeln!(
        out,
        "{name}: {}x{} cursor={} margins={}..={} kitty={kitty:?}",
        b.cols,
        b.rows,
        cursor_text(b, b.cursor),
        b.scroll_top,
        b.scroll_bottom
    );
    if let Some(saved) = b.saved {
        let _ = writeln!(
            out,
            "  saved {} origin={} {:?} {}",
            cursor_text(b, saved.cursor),
            saved.origin,
            saved.charsets,
            pen_text(s, saved.pen)
        );
    }
    let stops: Vec<usize> = (0..b.cols)
        .filter(|&col| b.tabs.get(col) == Some(&true))
        .collect();
    let _ = writeln!(out, "  tabs {stops:?}");
    for index in 0..b.scrollback.len() + b.lines.len() {
        let Some(row) = b.stream_row(index) else {
            continue;
        };
        let mut text = String::new();
        let mut styles = String::new();
        for (col, &packed) in row.cells.iter().enumerate() {
            let cell = s.resolve(packed);
            if !cell.is_wide_spacer() {
                text.push(cell.rune);
                text.extend(row.marks(col));
            }
            let plain = Cell {
                rune: cell.rune,
                ..Cell::BLANK
            };
            if cell != plain {
                let link = s.links.get(cell.link).map(|target| target.url.as_str());
                let _ = write!(
                    styles,
                    " [{col} {:?} {:?} {:?} {:?} {link:?}]",
                    cell.fg, cell.bg, cell.attrs, cell.width
                );
            }
        }
        // A wrap link on the last row leads nowhere, and a replay cannot set one
        // there without scrolling.
        let last = index + 1 == b.scrollback.len() + b.lines.len();
        let wrapped = if row.wrapped && !last { " wrapped" } else { "" };
        let _ = writeln!(out, "  {index:>3} |{text}|{wrapped}{styles}");
    }
}

/// Everything a replay carries, as text, so a difference reads as a diff.
fn state(s: &Screen) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "alt={} autowrap={} origin={} cursor_visible={} insert={} bracketed={} \
         app_cursor={} keypad={} focus={} sync={} clustering={} in_band={} detach={}",
        s.on_alt,
        s.autowrap,
        s.origin_mode,
        s.cursor_visible,
        s.insert_mode,
        s.bracketed_paste,
        s.app_cursor_keys,
        s.keypad_app,
        s.focus_events,
        s.synchronized,
        s.grapheme_clustering,
        s.in_band_resize,
        s.detach_reports,
    );
    let _ = writeln!(
        out,
        "mouse={:?} cursor={:?} modify_other_keys={:?} charsets={:?}",
        s.mouse, s.cursor_appearance, s.modify_other_keys, s.charsets
    );
    let _ = writeln!(out, "pen {}", pen_text(s, s.pen));
    let _ = writeln!(out, "title={:?} cwd={:?}", s.title, s.cwd);
    let _ = writeln!(
        out,
        "colors fg={:?} bg={:?} cursor={:?}",
        s.theme.fg, s.theme.bg, s.theme.cursor
    );
    for index in 0..=u8::MAX {
        if s.theme.indexed(index) != s.base_theme.indexed(index) {
            let _ = writeln!(out, "palette {index}={:?}", s.theme.indexed(index));
        }
    }
    for prompt in &s.prompts {
        let _ = writeln!(
            out,
            "prompt row={:?} output={:?} exit={:?} ended={}",
            s.primary.stream_index(prompt.row),
            prompt.output.and_then(|row| s.primary.stream_index(row)),
            prompt.exit,
            prompt.ended
        );
    }
    buffer_text(s, "primary", &s.primary, &s.kitty_primary, &mut out);
    if s.on_alt {
        buffer_text(s, "alt", &s.alt, &s.kitty_alt, &mut out);
    }
    out
}

/// Assert that the replay of s rebuilds it, and hand the rebuilt screen back.
#[track_caller]
fn assert_replays(s: &Screen) -> Screen {
    let copy = replayed(s);
    assert_eq!(state(&copy), state(s));
    copy
}

#[test]
fn history_and_the_screen_come_back_row_for_row() {
    let mut s = Screen::new(20, 4);
    for line in 0..30 {
        feed(&mut s, format!("line {line}\r\n").as_bytes());
    }
    feed(&mut s, b"$ ");
    assert_eq!(s.scrollback_len(), 27);
    let copy = assert_replays(&s);
    assert_eq!(copy.scrollback_len(), 27);
    assert_eq!(copy.cursor(), (3, 2));
}

#[test]
fn renditions_come_back_on_the_cells_that_had_them() {
    let mut s = Screen::new(40, 4);
    feed(&mut s, b"\x1b[1;31mbold red\x1b[0m plain ");
    feed(&mut s, b"\x1b[3;4:3;38;5;202;48;2;1;2;3mcurly\x1b[0m\r\n");
    feed(&mut s, b"\x1b[2;7;9;94;103mdim reverse strike\x1b[0m\r\n");
    feed(&mut s, b"\x1b[21;8mdouble hidden\x1b[0m\r\n");
    // An erase paints the rest of the row in the pen's background.
    feed(&mut s, b"\x1b[44mbar\x1b[K\x1b[0m");
    assert_replays(&s);
}

#[test]
fn a_soft_wrap_stays_a_soft_wrap_and_a_full_row_stays_a_hard_break() {
    let mut s = Screen::new(10, 6);
    // Twenty-five characters wrap twice.
    feed(&mut s, b"abcdefghijklmnopqrstuvwxy\r\n");
    // Exactly one row of text, then a hard newline: not a wrap.
    feed(&mut s, b"0123456789\r\nend");
    assert!(s.row_wraps(0) && s.row_wraps(1) && !s.row_wraps(3));
    assert_replays(&s);
}

#[test]
fn a_wide_glyph_that_wrapped_early_leaves_its_padding_column() {
    let mut s = Screen::new(5, 3);
    // Four narrow cells, then a wide glyph with one column left: it wraps and leaves
    // the last column blank.
    feed(&mut s, "abcd\u{4e16}\u{754c}x".as_bytes());
    assert!(s.row_wraps(0));
    assert_eq!(s.cell(0, 4), Cell::BLANK);
    assert_replays(&s);
}

#[test]
fn a_wrap_that_scrolls_in_the_replay_does_not_paint_the_new_row() {
    // The colored text wraps at the top of a screen with history above it. It did not
    // scroll there, but its rows are printed at the bottom of the receiving screen,
    // where the same wrap scrolls and a scroll fills the new row in the pen's color.
    let mut s = Screen::new(6, 3);
    for _ in 0..8 {
        feed(&mut s, b"n\r\n");
    }
    feed(&mut s, b"\x1b[H\x1b[41mabcdefgh\x1b[0m");
    assert!(s.row_wraps(0));
    assert_eq!(s.cell(1, 5), Cell::BLANK);
    let copy = assert_replays(&s);
    assert_eq!(copy.cell(1, 5), Cell::BLANK);
}

#[test]
fn wide_glyphs_and_combining_marks_keep_their_cells() {
    let mut s = Screen::new(12, 3);
    feed(&mut s, "e\u{301}a\u{308}\u{4e16}\u{754c}!\r\n".as_bytes());
    // Without clustering a joined emoji is two wide cells, the joiner riding the first.
    feed(&mut s, "\u{1f469}\u{200d}\u{1f680}".as_bytes());
    assert_replays(&s);
}

#[test]
fn a_clustered_cell_comes_back_as_one_cell() {
    let mut s = Screen::new(16, 3);
    feed(&mut s, b"\x1b[?2027h");
    // One cell each: a joined emoji, a sun widened by its presentation selector, two
    // flags side by side, and a keycap.
    feed(
        &mut s,
        "\u{1f469}\u{200d}\u{1f680}\u{2600}\u{fe0f}".as_bytes(),
    );
    feed(
        &mut s,
        "\u{1f1f3}\u{1f1f4}\u{1f1f8}\u{1f1ea}#\u{fe0f}\u{20e3}".as_bytes(),
    );
    feed(&mut s, b"\x1b[?2027l");
    // And beside them, the same joined emoji printed with the mode off.
    feed(&mut s, "\r\n\u{1f469}\u{200d}\u{1f680}".as_bytes());
    assert_eq!(s.cell(0, 2).rune, '\u{2600}');
    assert!(s.cell(0, 2).is_wide_leader());
    assert_replays(&s);
}

#[test]
fn hyperlinks_come_back_on_their_cells() {
    let mut s = Screen::new(12, 4);
    feed(&mut s, &anchor("https://example.com/a", "first"));
    feed(&mut s, b" gap ");
    // A label that wraps, and a second target.
    feed(&mut s, &anchor("https://example.com/b;c", "second label"));
    // An anchor left open, with nothing printed under it yet.
    feed(&mut s, b"\r\n\x1b]8;;https://example.com/open\x1b\\");
    let copy = assert_replays(&s);
    let mut probe = LinkProbe::default();
    let hit = copy.link_at(0, 0, &mut probe);
    assert!(hit.is_some(), "the first label is still a link");
}

#[test]
fn the_alt_screen_comes_back_over_an_intact_primary() {
    let mut s = Screen::new(20, 5);
    feed(&mut s, b"one\r\ntwo\r\n$ vim");
    // What a full-screen program does on entry: save, switch, clear, paint.
    feed(
        &mut s,
        b"\x1b[?1049h\x1b[H\x1b[7mstatus\x1b[0m\x1b[3;1Hbody\x1b[2;4H",
    );
    assert!(s.is_alt());
    let mut copy = assert_replays(&s);

    // Leaving must reveal the primary and restore the cursor on both.
    feed(&mut s, b"\x1b[?1049l");
    feed(&mut copy, b"\x1b[?1049l");
    assert!(!copy.is_alt());
    assert_eq!(copy.cursor(), (2, 5));
    assert_eq!(state(&copy), state(&s));
}

#[test]
fn the_modes_a_program_set_are_still_set() {
    let mut s = Screen::new(20, 6);
    feed(
        &mut s,
        b"\x1b[?1h\x1b[?25l\x1b[?1004h\x1b[?2004h\x1b[4h\x1b=",
    );
    feed(
        &mut s,
        b"\x1b[?1002h\x1b[?1006h\x1b[5 q\x1b[>4;2m\x1b[?4307h",
    );
    // Two levels of the keyboard stack: a shell's and a program's over it.
    feed(&mut s, b"\x1b[>1u\x1b[>3u");
    let copy = assert_replays(&s);
    assert!(copy.bracketed_paste() && copy.app_cursor_keys() && !copy.cursor_visible());
    assert!(copy.detach_reports());
    assert_eq!(copy.mouse_mode().protocol, MouseProtocol::ButtonEvent);
    assert_eq!(copy.cursor_style(), CursorStyle::Bar);
    assert_eq!(copy.modify_other_keys(), ModifyOtherKeys::Level2);
    assert_eq!(copy.kitty_stack().len(), 2);
    assert_eq!(copy.kitty_flags().bits(), 3);
}

#[test]
fn a_replay_asks_the_receiver_nothing() {
    // A reply would reach the program as input it never asked for.
    let mut s = Screen::new(20, 4);
    feed(
        &mut s,
        b"\x1b[c\x1b[6n\x1b]11;?\x07\x1b[?1004h\x1b[?2026h text",
    );
    let copy = replayed(&s);
    assert_eq!(copy.responses(), b"");
}

#[test]
fn margins_origin_mode_and_autowrap_survive() {
    let mut s = Screen::new(20, 8);
    feed(&mut s, b"a\r\nb\r\nc\r\nd\r\ne\r\nf");
    feed(&mut s, b"\x1b[3;6r\x1b[?6h\x1b[2;4H\x1b[?7l");
    assert_eq!(s.cursor(), (3, 3));
    let mut copy = assert_replays(&s);
    // The margins still bound a scroll.
    feed(&mut s, b"\x1b[4;1H\nnew");
    feed(&mut copy, b"\x1b[4;1H\nnew");
    assert_eq!(state(&copy), state(&s));
}

#[test]
fn a_pending_wrap_is_still_pending() {
    let mut s = Screen::new(5, 3);
    feed(&mut s, b"\x1b[32mabcde");
    assert!(s.primary.cursor.pending_wrap);
    let mut copy = assert_replays(&s);
    // The next glyph wraps instead of overwriting the last column.
    feed(&mut s, b"f");
    feed(&mut copy, b"f");
    assert_eq!(copy.row_string(0), "abcde");
    assert_eq!(state(&copy), state(&s));
}

#[test]
fn a_saved_cursor_restores_to_the_same_place() {
    let mut s = Screen::new(12, 4);
    feed(
        &mut s,
        b"text\x1b[2;3H\x1b[35m\x1b(0\x1b7\x1b(B\x1b[0m\x1b[4;1Hend",
    );
    let mut copy = assert_replays(&s);
    feed(&mut s, b"\x1b8q");
    feed(&mut copy, b"\x1b8q");
    // Restored with the line drawing set, so the q is a horizontal line.
    assert_eq!(copy.cell(1, 2).rune, '\u{2500}');
    assert_eq!(state(&copy), state(&s));
}

#[test]
fn the_line_drawing_set_stays_shifted_in() {
    let mut s = Screen::new(12, 3);
    feed(&mut s, b"\x1b)0\x0elqk");
    let mut copy = assert_replays(&s);
    assert_eq!(copy.row_string(0).trim_end(), "\u{250c}\u{2500}\u{2510}");
    feed(&mut copy, b"x");
    assert_eq!(copy.cell(0, 3).rune, '\u{2502}');
}

#[test]
fn prompt_marks_come_back_on_their_rows() {
    let mut s = Screen::new(20, 4);
    for (command, code) in [("ls", 0), ("false", 1), ("make", 2)] {
        feed(&mut s, format!("\x1b]133;A\x07$ {command}\r\n").as_bytes());
        feed(&mut s, b"\x1b]133;C\x07out\r\nmore\r\n");
        feed(&mut s, format!("\x1b]133;D;{code}\x07").as_bytes());
    }
    // The prompt the user is sitting at: marked, nothing run yet.
    feed(&mut s, b"\x1b]133;A\x07$ ");
    assert!(s.scrollback_len() > 0);
    let copy = assert_replays(&s);
    assert_eq!(copy.prompts().len(), 4);
    assert_eq!(copy.prompts().last().map(|p| p.output), Some(None));
}

#[test]
fn a_prompt_above_an_older_one_is_the_one_kept() {
    let mut s = Screen::new(20, 6);
    feed(&mut s, b"a\r\nb\r\nc\r\n\x1b]133;A\x07$ clear\r\n");
    // The screen is cleared and the next prompt lands above where the old one was.
    feed(&mut s, b"\x1b[H\x1b[2J\x1b]133;A\x07$ ");
    let copy = replayed(&s);
    let newest = copy
        .prompts()
        .last()
        .map(|p| copy.primary.stream_index(p.row));
    assert_eq!(newest, Some(Some(0)));
    assert_eq!(copy.prompts().len(), 1);
}

#[test]
fn the_title_directory_and_colors_come_back() {
    let mut s = Screen::new(20, 3);
    feed(&mut s, b"\x1b]2;build: 3 of 9\x07");
    feed(&mut s, b"\x1b]7;file://host/home/user/a%20b%3Bc\x07");
    feed(&mut s, b"\x1b]11;rgb:10/20/30\x07\x1b]4;1;rgb:aa/bb/cc\x07");
    let copy = assert_replays(&s);
    assert_eq!(copy.title(), "build: 3 of 9");
    assert_eq!(copy.reported_cwd(), Some("/home/user/a b;c"));
}

#[test]
fn a_title_the_program_cleared_replaces_the_receivers_own() {
    let s = Screen::new(10, 2);
    let mut receiver = Screen::new(10, 2);
    feed(&mut receiver, b"\x1b]2;left over\x07old text");
    let mut bytes = Vec::new();
    s.write_replay(&mut bytes);
    feed(&mut receiver, &bytes);
    assert_eq!(receiver.title(), "");
    assert_eq!(state(&receiver), state(&s));
}

#[test]
fn tab_stops_a_program_moved_stay_moved() {
    let mut s = Screen::new(30, 3);
    feed(&mut s, b"\x1b[3g\x1b[1;5H\x1bH\x1b[1;12H\x1bH\x1b[1;1H");
    let mut copy = assert_replays(&s);
    feed(&mut copy, b"\tx\ty");
    assert_eq!(copy.cell(0, 4).rune, 'x');
    assert_eq!(copy.cell(0, 11).rune, 'y');
}

#[test]
fn a_receiver_in_any_state_ends_up_the_same() {
    let mut s = Screen::new(20, 5);
    feed(&mut s, b"\x1b[31mhello\x1b[0m\r\nworld");
    // A receiver left mid-program: alt screen, margins, modes, a keyboard stack,
    // and history of its own.
    let mut receiver = Screen::new(20, 5);
    for line in 0..20 {
        feed(&mut receiver, format!("stale {line}\r\n").as_bytes());
    }
    feed(
        &mut receiver,
        b"\x1b[?1049h\x1b[2;4r\x1b[?6h\x1b[?2004h\x1b[>3u\x1b[4h\x1b(0\x1b[45m",
    );
    let mut bytes = Vec::new();
    s.write_replay(&mut bytes);
    feed(&mut receiver, &bytes);
    assert_eq!(state(&receiver), state(&s));
    assert_eq!(receiver.scrollback_len(), 0);
}

#[test]
fn real_program_output_replays() {
    let captures: [(&[u8], usize, usize); 4] = [
        (include_bytes!("../../../tests/fixtures/tui_ls.in"), 80, 24),
        (include_bytes!("../../../tests/fixtures/tui_vim.in"), 80, 24),
        (include_bytes!("../../../tests/fixtures/tui_ls.in"), 23, 7),
        (
            include_bytes!("../../../tests/fixtures/unicode_source.in"),
            40,
            10,
        ),
    ];
    for (bytes, cols, rows) in captures {
        let mut s = Screen::new(cols, rows);
        feed(&mut s, bytes);
        assert_replays(&s);
    }
}

/// How the replay of a screen fed bytes differs from it, or None.
fn replay_difference(bytes: &[u8], cols: usize, rows: usize) -> Option<String> {
    let mut s = Screen::new(cols, rows);
    feed(&mut s, bytes);
    let mut copy = replayed(&s);
    let (want, mut got) = (state(&s), state(&copy));
    if want == got {
        // The last cell a replay painted is not left for REP to repeat.
        feed(&mut copy, b"\x1b[2b");
        got = state(&copy);
    }
    if want == got {
        return None;
    }
    let mut difference = String::new();
    for (want, got) in want.lines().zip(got.lines()).filter(|(a, b)| a != b) {
        let _ = writeln!(difference, "  screen {want}\n  replay {got}");
    }
    let _ = writeln!(
        difference,
        "  ({} lines against {})",
        want.lines().count(),
        got.lines().count()
    );
    Some(difference)
}

#[test]
fn a_replay_leaves_rep_nothing_to_repeat() {
    // The source ended on a control, so REP prints nothing there, and the last cell
    // the replay painted must not stand in for a last print.
    let mut s = Screen::new(10, 2);
    feed(&mut s, b"ab\r\ncd\r");
    let mut copy = assert_replays(&s);
    feed(&mut s, b"\x1b[3b");
    feed(&mut copy, b"\x1b[3b");
    assert_eq!(state(&copy), state(&s));

    // A source that ended on a print would repeat it. The replay does not carry that,
    // and the receiver repeats nothing, which leaves a gap where a wrong character
    // would be worse.
    let mut s = Screen::new(10, 2);
    feed(&mut s, b"ab\r\ncd");
    let mut copy = assert_replays(&s);
    feed(&mut copy, b"\x1b[3b");
    assert_eq!(state(&copy), state(&s));
}

#[test]
fn generated_streams_replay() {
    // Small grids, so wraps, scrolls and margins are never far from the cursor, and the
    // narrowest put a wide glyph against the right edge constantly. Short streams leave
    // a screen mid-sequence, long ones fill the history.
    for (cols, rows) in [(24, 8), (5, 4), (2, 3)] {
        for (seeds, len) in [(300u64, 600), (30, 6000)] {
            for seed in 0..seeds {
                let bytes = crate::dev::fuzz::Stream::new(0x5EED_0000_0000_0000 + seed).bytes(len);
                if replay_difference(&bytes, cols, rows).is_none() {
                    continue;
                }
                let minimal = crate::dev::fuzz::shrink(&bytes, |b| {
                    replay_difference(b, cols, rows).is_some()
                });
                panic!(
                    "seed {seed}, {len} bytes: a replay did not rebuild its screen.\n\n    \
                     let mut s = Screen::new({cols}, {rows});\n    \
                     feed(&mut s, {});\n\n{}",
                    crate::dev::fuzz::as_byte_literal(&minimal),
                    replay_difference(&minimal, cols, rows).unwrap_or_default(),
                );
            }
        }
    }
}

/// The primary screen's rows, history first, each up to its last character.
fn lines(s: &Screen) -> Vec<String> {
    let b = &s.primary;
    (0..b.scrollback.len() + b.lines.len())
        .filter_map(|index| b.stream_row(index))
        .map(|row| {
            let text: String = row.cells.iter().map(|&cell| s.resolve(cell).rune).collect();
            text.trim_end().to_string()
        })
        .collect()
}

/// A screen of cols by rows given back what s saved.
fn restored(s: &Screen, cols: usize, rows: usize) -> Screen {
    let (saved_cols, saved_rows) = s.dimensions();
    let mut bytes = Vec::new();
    s.write_history(&mut bytes);
    let mut copy = Screen::new(cols, rows);
    copy.restore_history(saved_cols, saved_rows, |screen| feed(screen, &bytes));
    copy
}

#[test]
fn a_saved_history_comes_back_above_where_a_new_prompt_starts() {
    let mut s = Screen::with_scrollback(20, 4, 100);
    feed(&mut s, b"\x1b]133;A\x1b\\$ ls\r\n\x1b]133;C\x1b\\");
    feed(&mut s, b"\x1b[1;34mone\x1b[0m\r\ntwo\r\n\x1b]133;D;0\x1b\\");
    // The prompt the shell is waiting at, with a command typed but not entered.
    feed(&mut s, b"\x1b]133;A\x1b\\$ make inst");
    let copy = restored(&s, 20, 4);
    assert_eq!(lines(&copy), ["$ ls", "one", "two", ""]);
    assert_eq!(
        copy.cursor(),
        (3, 0),
        "the new shell starts on the line after"
    );
    let one = copy.resolve(copy.primary.stream_row(1).expect("a row").cells[0]);
    assert_eq!(
        one.fg,
        s.resolve(s.primary.stream_row(1).expect("a row").cells[0])
            .fg
    );
    let prompt = copy.prompts().first().expect("the finished prompt");
    assert_eq!((prompt.exit, prompt.ended), (Some(0), true));
    assert_eq!(
        copy.prompts().len(),
        1,
        "the waiting one is the new shell's to mark"
    );

    // Without shell marks, everything down to the last row with text on it is kept.
    let mut plain = Screen::new(20, 6);
    feed(&mut plain, b"first\r\nsecond\r\nuser@host $ ");
    assert_eq!(
        lines(&restored(&plain, 20, 6)),
        ["first", "second", "user@host $", "", "", ""]
    );
}

#[test]
fn a_saved_history_rewraps_to_the_size_it_comes_back_at() {
    let mut s = Screen::with_scrollback(10, 3, 100);
    feed(&mut s, b"abcdefghijklmno\r\nshort\r\nend");
    let wider = restored(&s, 20, 3);
    assert_eq!(lines(&wider), ["abcdefghijklmno", "short", "end", ""]);
    assert_eq!(wider.dimensions(), (20, 3));
    let narrower = restored(&s, 5, 3);
    assert_eq!(
        lines(&narrower),
        ["abcde", "fghij", "klmno", "short", "end", ""]
    );
    assert_eq!(narrower.dimensions(), (5, 3));
}

#[test]
fn a_saved_history_keeps_how_its_last_command_ended() {
    // Commands that print nothing on the primary screen: their output and end are marked
    // on the row the waiting prompt starts on.
    let mut s = Screen::with_scrollback(20, 6, 100);
    feed(
        &mut s,
        b"\x1b]133;A\x1b\\$ cd x\r\n\x1b]133;C\x1b\\\x1b]133;D;0\x1b\\",
    );
    feed(
        &mut s,
        b"\x1b]133;A\x1b\\$ false\r\n\x1b]133;C\x1b\\\x1b]133;D;1\x1b\\",
    );
    feed(&mut s, b"\x1b]133;A\x1b\\$ ");
    let mut copy = restored(&s, 20, 6);
    assert_eq!(lines(&copy)[..3], ["$ cd x", "$ false", ""]);
    // The new shell reports a status before its first prompt, as the zsh integration does.
    feed(&mut copy, b"\x1b]133;D;0\x1b\\\x1b]133;A\x1b\\$ ");
    let how: Vec<_> = copy
        .prompts()
        .iter()
        .map(|p| (p.output.is_some(), p.ended, p.exit))
        .collect();
    assert_eq!(
        how,
        [
            (true, true, Some(0)),
            (true, true, Some(1)),
            (false, false, None)
        ]
    );
}

#[test]
fn a_saved_history_rewraps_below_a_prompt_nothing_was_entered_at() {
    // Enter at an empty prompt, or Ctrl+C, sends no C, so that prompt never had output,
    // and fish sends no D for it either. It is over all the same, and it and what follows
    // it rewrap.
    let mut s = Screen::with_scrollback(20, 6, 100);
    feed(&mut s, b"\x1b]133;A\x1b\\$\r\n");
    feed(&mut s, b"\x1b]133;A\x1b\\$ cat\r\n\x1b]133;C\x1b\\");
    feed(&mut s, &[b'a'; 30]);
    feed(&mut s, b"\r\n\x1b]133;D;0\x1b\\\x1b]133;A\x1b\\$ ");
    feed(&mut s, &[b'b'; 25]);
    feed(&mut s, b"^C\r\n\x1b]133;A\x1b\\$ ");
    let narrower = restored(&s, 10, 6);
    assert_eq!(
        lines(&narrower)[..8],
        [
            "$",
            "$ cat",
            "aaaaaaaaaa",
            "aaaaaaaaaa",
            "aaaaaaaaaa",
            "$ bbbbbbbb",
            "bbbbbbbbbb",
            "bbbbbbb^C"
        ]
    );
}

#[test]
fn nothing_but_the_rows_survives_a_restore() {
    let mut copy = Screen::new(20, 4);
    // What a damaged file could hold: modes, a title, queries, a clipboard write, a
    // scroll region, and the alt screen.
    let hostile = b"kept\r\n\x1b[?1000h\x1b[?2004h\x1b[?1h\x1b]2;title\x07\x1b[c\x1b[6n\
        \x1b]52;c;aGk=\x07\x1b[2;3r\x1b[31m\x1b]8;;https://example.test\x1b\\\x1b[?1049hgone";
    copy.restore_history(20, 4, |screen| feed(screen, hostile));
    assert!(!copy.on_alt, "back on the primary");
    assert_eq!(lines(&copy)[0], "kept");
    assert!(copy.responses.is_empty(), "no reply reaches the new shell");
    assert!(copy.clipboard_writes.is_empty());
    assert_eq!(copy.title, "");
    assert!(!copy.bracketed_paste && !copy.app_cursor_keys);
    assert_eq!(copy.mouse, MouseMode::default());
    assert_eq!(
        (copy.primary.scroll_top, copy.primary.scroll_bottom),
        (0, 3)
    );
    assert_eq!(
        copy.pen,
        Pen::default(),
        "printing starts in the default rendition"
    );
}
