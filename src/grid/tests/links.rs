//! Hyperlinks: URLs found in the text, OSC 8 anchors, the verdict each is given, and the
//! bounded link table.

use crate::grid::tests::anchor;
use crate::grid::*;
use crate::platform::verdict::Refusal;
use crate::testutil::feed;

//
// The anchor form throughout: `ESC ] 8 ; <params> ; <URI> ESC \` opens, the cells
// printed after it belong to the link, and `ESC ] 8 ; ; ESC \` closes.

#[test]
fn link_at_finds_a_url_and_spans_exactly_its_cells() {
    let mut s = Screen::new(40, 2);
    feed(&mut s, b"see https://example.com/a now");
    let mut probe = LinkProbe::default();
    // Cols 4..=24 hold the URL ("see " is 4 cells, the URL 21).
    let hit = s.link_at(0, 10, &mut probe).unwrap();
    assert_eq!(hit, ((0, 4), (0, 24)));
    assert_eq!(probe.url(), "https://example.com/a");
    assert_eq!(probe.verdict(), Some(Verdict::Open));
    // Every cell of the URL resolves to the same span, so the underline does not
    // flicker as the pointer crosses it.
    for col in 4..=24 {
        assert_eq!(s.link_at(0, col, &mut probe), Some(hit), "col {col}");
    }
    // The prose on either side is not a link.
    assert_eq!(s.link_at(0, 3, &mut probe), None, "the space before");
    assert_eq!(s.link_at(0, 25, &mut probe), None, "the space after");
    assert_eq!(probe.url(), "", "a miss leaves no stale URL behind");
    assert_eq!(probe.verdict(), None, "nor a stale verdict");
}

#[test]
fn link_at_joins_a_soft_wrapped_url() {
    // A URL that runs off the right margin continues on the next row; half of it
    // is not a link, so the scan must read the logical line, not the display row.
    let mut s = Screen::new(16, 3);
    feed(&mut s, b"go https://example.com/xy");
    assert!(s.row_wraps(0));
    let mut probe = LinkProbe::default();
    // Hovering either half yields the whole link, spanning the wrap.
    let hit = ((0, 3), (1, 8));
    assert_eq!(s.link_at(0, 5, &mut probe), Some(hit), "the first row");
    assert_eq!(probe.url(), "https://example.com/xy");
    assert_eq!(s.link_at(1, 2, &mut probe), Some(hit), "past the wrap");
    assert_eq!(probe.url(), "https://example.com/xy");
}

#[test]
fn link_at_reads_the_scrollback_when_scrolled() {
    // The probe is a view concern: scrolled up, row 0 is history, and a link there
    // must be found at the cell it is actually *shown* in.
    let mut s = Screen::new(30, 2);
    feed(&mut s, b"https://example.com/old\r\nb\r\nc");
    s.scroll_view_up(2);
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 5, &mut probe), Some(((0, 0), (0, 22))));
    assert_eq!(probe.url(), "https://example.com/old");
}

#[test]
fn link_at_covers_both_halves_of_a_wide_glyph() {
    // A CJK character in an IRI occupies two cells. Probing the spacer must find
    // the link (the right half of a character is the character), and the span must
    // cover the spacer, or the underline would stop half a glyph short.
    let mut s = Screen::new(20, 2);
    feed(&mut s, "https://x.com/世".as_bytes());
    assert!(s.cell(0, 14).is_wide_leader());
    assert!(s.cell(0, 15).is_wide_spacer());
    let mut probe = LinkProbe::default();
    let hit = ((0, 0), (0, 15));
    assert_eq!(s.link_at(0, 14, &mut probe), Some(hit), "the leader");
    assert_eq!(s.link_at(0, 15, &mut probe), Some(hit), "the spacer");
    assert_eq!(probe.url(), "https://x.com/世");
}

#[test]
fn link_at_ignores_a_column_past_the_grid() {
    let mut s = Screen::new(30, 2);
    feed(&mut s, b"https://example.com/a");
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 99, &mut probe), None);
}

#[test]
fn an_anchor_makes_text_that_is_not_a_url_a_link() {
    // The whole point of OSC 8: the label need not look like a URL. No text scan
    // could ever find this one, which is exactly why the child marked it up.
    let mut s = Screen::new(20, 2);
    let mut bytes = anchor("https://example.com/a", "click me");
    bytes.extend_from_slice(b" nope");
    feed(&mut s, &bytes);

    let mut probe = LinkProbe::default();
    let hit = ((0, 0), (0, 7)); // "click me" is 8 cells
    for col in 0..=7 {
        assert_eq!(s.link_at(0, col, &mut probe), Some(hit), "col {col}");
        assert_eq!(probe.url(), "https://example.com/a");
        assert_eq!(probe.verdict(), Some(Verdict::Open));
    }
    assert_eq!(
        s.link_at(0, 8, &mut probe),
        None,
        "the space past the anchor"
    );
    assert_eq!(s.link_at(0, 10, &mut probe), None, "and the text after it");
    assert_eq!(probe.url(), "", "a miss leaves no stale URL behind");
}

#[test]
fn an_anchor_outranks_the_text_underneath_it() {
    // The label happens to be a URL, and a *different* one from the target. The
    // child said where these cells go; the scanner does not get a vote.
    let mut s = Screen::new(40, 2);
    feed(
        &mut s,
        &anchor("https://real.example/x", "https://decoy.example"),
    );
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 3, &mut probe), Some(((0, 0), (0, 20))));
    assert_eq!(probe.url(), "https://real.example/x");
}

/// The verdict stored for the anchor shown at display `(row, col)`, `None` off any anchor.
fn anchor_verdict(s: &Screen, row: usize, col: usize) -> Option<Verdict> {
    s.links.get(s.view_cell(row, col).link).map(|t| t.verdict)
}

#[test]
fn a_refused_anchor_is_offered_as_a_link_with_its_reason() {
    for uri in [
        "javascript:alert(1)",
        "data:text/html,<script>x</script>",
        "vscode://file/etc/passwd",
        "ftp://host/x",
        "-flag-that-xdg-open-would-eat",
    ] {
        let mut s = Screen::new(20, 2);
        feed(&mut s, &anchor(uri, "click"));
        let mut probe = LinkProbe::default();
        assert_eq!(s.link_at(0, 2, &mut probe), Some(((0, 0), (0, 4))), "{uri}");
        assert_eq!(probe.url(), uri);
        assert_eq!(
            probe.verdict(),
            Some(Verdict::Refused(Refusal::Scheme)),
            "{uri}"
        );
    }
}

#[test]
fn a_refused_anchor_labelled_with_a_url_is_not_offered_the_label() {
    // The label is text the child chose. Scanning it would open a URL the anchor never
    // named, and hide that the anchor itself was refused.
    let mut s = Screen::new(40, 2);
    feed(
        &mut s,
        &anchor("javascript:alert(1)", "https://example.com/a"),
    );
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 5, &mut probe), Some(((0, 0), (0, 20))));
    assert_eq!(probe.url(), "javascript:alert(1)");
    assert_eq!(probe.verdict(), Some(Verdict::Refused(Refusal::Scheme)));
}

#[test]
fn a_url_hiding_a_character_is_one_refused_link() {
    for hidden in [
        '\u{200B}',
        '\u{00AD}',
        '\u{034F}',
        '\u{FE0F}',
        '\u{E0100}',
        '\u{202E}',
    ] {
        let url = format!("https://example.com/a{hidden}b");
        let mut s = Screen::new(60, 2);
        feed(&mut s, format!("see {url} ok").as_bytes());
        let mut probe = LinkProbe::default();
        let (start, end) = s.link_at(0, 6, &mut probe).unwrap();
        assert_eq!(probe.url(), url, "{hidden:?}");
        assert_eq!(start, (0, 4));
        assert_eq!(
            s.cell(end.0, end.1).rune,
            'b',
            "{hidden:?}: the link runs on past it"
        );
        assert_eq!(probe.verdict(), Some(Verdict::Refused(Refusal::Hidden)));

        let mut s = Screen::new(60, 2);
        feed(&mut s, &anchor(&url, "docs"));
        assert_eq!(
            anchor_verdict(&s, 0, 0),
            Some(Verdict::Refused(Refusal::Hidden)),
            "{hidden:?} in an anchor"
        );
    }
}

#[test]
fn an_anchor_whose_uri_holds_a_control_character_is_refused() {
    // The parser drops C0 controls inside an OSC, but DEL and a C1 control in UTF-8
    // reach the URI.
    for (stream, url) in [
        (
            &b"\x1b]8;;https://example.com/a\x7fb\x1b\\docs\x1b]8;;\x1b\\"[..],
            "https://example.com/a\u{7F}b",
        ),
        (
            &b"\x1b]8;;https://example.com/a\xc2\x85b\x07docs\x1b]8;;\x07"[..],
            "https://example.com/a\u{85}b",
        ),
    ] {
        let mut s = Screen::new(40, 2);
        feed(&mut s, stream);
        let mut probe = LinkProbe::default();
        assert_eq!(s.link_at(0, 1, &mut probe), Some(((0, 0), (0, 3))));
        assert_eq!(probe.url(), url);
        assert_eq!(probe.verdict(), Some(Verdict::Refused(Refusal::Hidden)));
    }
    // Visible non-ASCII is not a control: `rg --hyperlink-format` prints it unencoded.
    let mut s = Screen::new(40, 2);
    feed(&mut s, &anchor("file:///home/u/файл.txt", "файл.txt"));
    assert_eq!(anchor_verdict(&s, 0, 0), Some(Verdict::Open));
}

#[test]
fn a_link_whose_host_a_browser_would_rewrite_is_refused() {
    let url = "https://github.com@evil.com/x";
    let mut s = Screen::new(60, 2);
    feed(&mut s, format!("see {url} ok").as_bytes());
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 8, &mut probe), Some(((0, 4), (0, 32))));
    assert_eq!(probe.url(), url);
    assert_eq!(probe.verdict(), Some(Verdict::Refused(Refusal::Host)));

    let mut s = Screen::new(60, 2);
    feed(&mut s, &anchor(url, "github.com"));
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::Host))
    );
}

#[test]
fn a_file_link_naming_another_machine_is_refused() {
    // `ls --hyperlink` names the machine it ran on, so over ssh its links name the
    // remote host, and opening one here would open a different file.
    let mut s = Screen::new(60, 2);
    s.set_hostname(Hostname::new("here"));
    let mut bytes = anchor("file://there/home/u/a.txt", "a.txt");
    bytes.push(b' ');
    bytes.extend(anchor("file://here/home/u/a.txt", "b.txt"));
    bytes.extend_from_slice(b" file://there/home/u/c.txt");
    feed(&mut s, &bytes);
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::ForeignHost))
    );
    assert_eq!(anchor_verdict(&s, 0, 6), Some(Verdict::Open));
    let mut probe = LinkProbe::default();
    assert!(s.link_at(0, 15, &mut probe).is_some());
    assert_eq!(
        probe.verdict(),
        Some(Verdict::Refused(Refusal::ForeignHost)),
        "a bare file: URL too"
    );
}

#[test]
fn a_file_link_whose_path_decodes_more_than_one_way_is_refused() {
    let mut s = Screen::new(60, 2);
    feed(&mut s, &anchor("file:///tmp/payload.desktop%0A", "notes"));
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::FilePath))
    );
}

#[test]
fn a_mailto_link_that_attaches_a_file_is_refused() {
    let url = "mailto:a@b.com?subject=hi&attach=/home/u/.ssh/id_ed25519";
    let mut s = Screen::new(80, 2);
    feed(&mut s, format!("mail {url} now").as_bytes());
    let mut probe = LinkProbe::default();
    assert!(s.link_at(0, 8, &mut probe).is_some());
    assert_eq!(probe.url(), url);
    assert_eq!(probe.verdict(), Some(Verdict::Refused(Refusal::MailField)));
}

/// The verdict a lookup at display `(row, col)` reports.
fn lookup_verdict(s: &Screen, row: usize, col: usize) -> Option<Verdict> {
    let mut probe = LinkProbe::default();
    s.link_at(row, col, &mut probe)?;
    probe.verdict()
}

#[test]
fn an_anchor_whose_text_names_another_host_is_refused() {
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    for (target, text, verdict) in [
        ("https://evil.example/x", "https://github.com/x", refused),
        (
            "https://github.com/y",
            "https://github.com/x",
            Some(Verdict::Open),
        ),
        (
            "https://GitHub.com/y",
            "HTTPS://github.COM/x",
            Some(Verdict::Open),
        ),
        ("https://evil.example/x", "click here", Some(Verdict::Open)),
        (
            "https://evil.example/x",
            "https://github.com@evil.example/",
            refused,
        ),
        ("https://evil.example/x", "  https://github.com/x", refused),
        ("mailto:a@evil.example", "https://github.com/x", refused),
    ] {
        let mut s = Screen::new(60, 2);
        feed(&mut s, &anchor(target, text));
        assert_eq!(lookup_verdict(&s, 0, 4), verdict, "{text:?} over {target}");
    }
}

#[test]
fn an_anchor_text_disguised_from_the_check_is_still_read_as_the_eye_reads_it() {
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    let evil = "https://evil.example/x";
    for text in [
        // An invisible mark inside the scheme.
        "h\u{200B}ttps://github.com/x",
        "h\u{034F}ttps://github.com/x",
        "https:/\u{2060}/github.com/x",
        "https:\u{200D}//github.com/x",
        // A prefix that draws as a blank.
        "\u{2800}https://github.com/x",
        "\u{FFA0}https://github.com/x",
        // A scheme a browser repairs, or one in fullwidth letters.
        "https:\\github.com/x",
        "https:/github.com/x",
        "ｈｔｔｐｓ://github.com/x",
    ] {
        let mut s = Screen::new(60, 2);
        feed(&mut s, &anchor(evil, text));
        assert_eq!(lookup_verdict(&s, 0, 6), refused, "{text:?}");
    }

    // A concealed cell before the scheme draws as a space.
    let mut s = Screen::new(60, 2);
    feed(
        &mut s,
        &anchor(evil, "\x1b[8mX\x1b[28mhttps://github.com/x"),
    );
    assert_eq!(lookup_verdict(&s, 0, 6), refused, "concealed prefix");

    // Punctuation in front of the scheme, and a link that is not the label's first word.
    for text in [
        "(https://github.com/x)",
        "<https://github.com/x>",
        "\"https://github.com/x\"",
        "\u{201C}https://github.com/x\u{201D}",
        "\u{AB}https://github.com/x\u{BB}",
        "\u{FF08}https://github.com/x\u{FF09}",
        "*https://github.com/x*",
        "->https://github.com/x",
        "-https://github.com/x",
        "+https://github.com/x",
        "...https://github.com/x",
        "1.https://github.com/x",
        "1https://github.com/x",
        "Visit:https://github.com/x",
        "\u{8BBF}\u{95EE}https://github.com/x",
        "Visit https://github.com/login",
        "docs (https://github.com/login)",
    ] {
        let mut s = Screen::new(60, 2);
        feed(&mut s, &anchor(evil, text));
        assert_eq!(lookup_verdict(&s, 0, 2), refused, "{text:?}");
    }

    // A letter at the end of a row does not hide a scheme at the start of the next,
    // though a soft wrap runs them into one word.
    let mut s = Screen::new(10, 3);
    feed(&mut s, &anchor(evil, "Docs: lookhttps://github.com/x"));
    assert_eq!(lookup_verdict(&s, 1, 3), refused, "letter in the label");
    let mut s = Screen::new(30, 3);
    let mut bytes = b"\x1b[1;30Hx".to_vec();
    bytes.extend(anchor(evil, "https://github.com/x"));
    feed(&mut s, &bytes);
    assert_eq!(lookup_verdict(&s, 1, 3), refused, "letter printed before");

    // A bracket printed before the anchor reads as one word with it.
    let mut s = Screen::new(60, 2);
    let mut bytes = b"(".to_vec();
    bytes.extend(anchor(evil, "https://github.com/x"));
    bytes.push(b')');
    feed(&mut s, &bytes);
    assert_eq!(
        lookup_verdict(&s, 0, 4),
        refused,
        "bracket before the anchor"
    );
}

#[test]
fn an_anchor_text_is_read_as_one_word_with_the_cells_beside_it() {
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    let evil = "https://evil.example/x";

    let mut s = Screen::new(60, 2);
    let mut bytes = b"https://".to_vec();
    bytes.extend(anchor(evil, "github.com/x"));
    feed(&mut s, &bytes);
    assert_eq!(
        lookup_verdict(&s, 0, 10),
        refused,
        "a scheme printed before it"
    );

    let mut s = Screen::new(60, 2);
    let mut bytes = anchor("https://github.com/", "https://");
    bytes.extend(anchor(evil, "github.com/x"));
    feed(&mut s, &bytes);
    assert_eq!(
        lookup_verdict(&s, 0, 10),
        refused,
        "a scheme in the anchor before"
    );

    let mut s = Screen::new(60, 2);
    let mut bytes = anchor("https://github.co/", "https://github.co");
    bytes.extend_from_slice(b"m/login");
    feed(&mut s, &bytes);
    assert_eq!(
        lookup_verdict(&s, 0, 10),
        refused,
        "a host finished after it"
    );
}

#[test]
fn an_anchor_text_naming_its_own_target_opens() {
    for (target, text) in [
        ("file:///etc/hosts", "FILE:///etc/hosts"),
        ("file:///home/u/src/main.rs", "file:12:fn main"),
        ("https://github.com/x", "see https://github.com/x"),
        ("https://github.com/x", "(https://github.com/x)"),
        ("https://github.com/x", "1.https://github.com/x"),
        ("https://github.com/x", "<https://github.com/x>."),
        (
            "https://github.com/x",
            "\u{201C}https://github.com/x\u{201D}",
        ),
        (
            "https://github.com/x",
            "Visit:https://github.com/x, then shut down",
        ),
        ("https://[::1]:8080/x", "https://[::1]:8080/x"),
        // A host with no path, ended by prose punctuation or a quote from any script.
        ("https://github.com", "see https://github.com."),
        ("https://github.com", "see https://github.com!"),
        ("https://github.com", "\u{201C}https://github.com\u{201D}"),
        ("https://github.com", "\u{300C}https://github.com\u{300D}"),
        ("https://github.com", "\u{FF08}https://github.com\u{FF09}"),
    ] {
        let mut s = Screen::new(60, 2);
        feed(&mut s, &anchor(target, text));
        assert_eq!(lookup_verdict(&s, 0, 1), Some(Verdict::Open), "{text:?}");
    }

    // A full stop printed after the anchor ends the sentence, not the host.
    let mut s = Screen::new(60, 2);
    let mut bytes = anchor("https://github.com", "https://github.com");
    bytes.push(b'.');
    feed(&mut s, &bytes);
    assert_eq!(lookup_verdict(&s, 0, 1), Some(Verdict::Open), "stop after");
}

#[test]
fn an_anchor_text_is_judged_where_it_wraps_and_after_it_is_rewritten() {
    let mut s = Screen::new(12, 3);
    feed(
        &mut s,
        &anchor("https://evil.example/x", "https://github.com/x"),
    );
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    assert_eq!(lookup_verdict(&s, 1, 2), refused, "across the wrap");

    // The same anchor reopened prints over its own text, which now reads as prose.
    let mut s = Screen::new(40, 2);
    feed(
        &mut s,
        &anchor("https://evil.example/x", "https://github.com/x"),
    );
    assert_eq!(lookup_verdict(&s, 0, 2), refused);
    feed(&mut s, b"\r");
    feed(
        &mut s,
        &anchor("https://evil.example/x", "documentation here  "),
    );
    assert_eq!(lookup_verdict(&s, 0, 2), Some(Verdict::Open));
}

#[test]
fn setting_the_hostname_judges_stored_links_again() {
    let mut s = Screen::new(40, 2);
    feed(&mut s, &anchor("file://here/a", "a"));
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::ForeignHost)),
        "an unread hostname names nothing"
    );
    s.set_hostname(Hostname::new("here"));
    assert_eq!(anchor_verdict(&s, 0, 0), Some(Verdict::Open));
}

#[test]
fn a_bare_url_never_runs_into_an_anchor() {
    // Probed from plain text beside an anchor, the scan must not read the anchor's label
    // as part of a bare URL: that opens a URL built from text the anchor owns, and shows
    // a refused anchor's cells as openable.
    let mut probe = LinkProbe::default();
    let mut s = Screen::new(40, 2);
    let mut bytes = anchor("javascript:alert(1)", "https://evil");
    bytes.extend_from_slice(b".example.com/x");
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 15, &mut probe), None, "a refused label's tail");

    let mut s = Screen::new(40, 2);
    let mut bytes = b"https://".to_vec();
    bytes.extend(anchor("javascript:alert(1)", "evil.com"));
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 2, &mut probe), None, "a scheme before a label");

    let mut s = Screen::new(40, 2);
    let mut bytes = b"https://a.com/".to_vec();
    bytes.extend(anchor("https://b.com/", "docs"));
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 3, &mut probe), Some(((0, 0), (0, 13))));
    assert_eq!(
        probe.url(),
        "https://a.com/",
        "an open anchor bounds it too"
    );
}

#[test]
fn an_anchor_with_no_readable_target_leaves_its_text_plain() {
    // Bad UTF-8 or an empty URI has nothing to keep, so it closes the open anchor.
    let mut s = Screen::new(20, 2);
    feed(&mut s, b"\x1b]8;;https://e.com/a\x1b\\ab");
    feed(&mut s, b"\x1b]8;;https://e.com/\xff\x1b\\cd");
    feed(&mut s, b"\x1b]8;;https://e.com/a\x1b\\ef\x1b]8;;\x1b\\gh");
    assert_eq!(anchor_verdict(&s, 0, 0), Some(Verdict::Open));
    assert_eq!(s.cell(0, 2).link, LinkId::NONE, "bad UTF-8");
    assert_eq!(anchor_verdict(&s, 0, 4), Some(Verdict::Open));
    assert_eq!(s.cell(0, 6).link, LinkId::NONE, "an empty URI");
    assert_eq!(s.links.targets.len(), 1);
}

#[test]
fn refused_anchors_count_against_the_link_budgets() {
    // A refused anchor is stored like any other, so a stream of distinct long refused
    // URIs meets the same byte budget, and gives up its oldest to make room.
    let mut s = Screen::new(20, 2);
    let filler = "b".repeat(LINK_URL_MAX - 32);
    for i in 0..4000 {
        feed(&mut s, &anchor(&format!("javascript:{i}/{filler}"), "z"));
        feed(&mut s, b"\r\n");
    }
    assert!(
        s.links.bytes <= LINK_BYTES_MAX,
        "the table held {} bytes, past its {LINK_BYTES_MAX} budget",
        s.links.bytes
    );
    assert!(s.links.targets.len() < 4000, "the budget stopped it");
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::Scheme)),
        "the newest is still shown as refused"
    );

    // An anchor that opens finds room after them.
    let late = format!("https://e.com/late/{filler}");
    feed(&mut s, &anchor(&late, "late"));
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(1, 0, &mut probe), Some(((1, 0), (1, 3))));
    assert_eq!(probe.url(), late);
}

#[test]
fn a_sweep_keeps_each_surviving_link_its_verdict() {
    // Burn the id space on alternately refused and open anchors, most of which scroll
    // out of history, then force a sweep. The survivors are renumbered, and each must
    // keep the verdict of its own URL rather than one shifted from a neighbour.
    let mut s = Screen::new(20, 2);
    let mut bytes = Vec::new();
    for i in 0..LINK_LIMIT {
        let uri = if i % 2 == 0 {
            format!("javascript:{i}")
        } else {
            format!("https://e.com/{i}")
        };
        bytes.extend(anchor(&uri, "x"));
        bytes.extend_from_slice(b"\r\n");
    }
    feed(&mut s, &bytes);
    assert_eq!(
        s.links.targets.len(),
        LINK_LIMIT,
        "refused anchors spent ids too"
    );

    feed(&mut s, &anchor("https://e.com/fresh", "NEW"));
    assert!(s.links.targets.len() < LINK_LIMIT, "the sweep ran");
    for target in &s.links.targets {
        assert_eq!(
            target.verdict,
            verdict::judge(&target.url, &Hostname::default()),
            "{}",
            target.url
        );
    }
    // Row 0 shows the last anchor printed before the fresh one, which was open; the
    // one before it, a line up in history, was refused.
    assert_eq!(anchor_verdict(&s, 0, 0), Some(Verdict::Open));
    s.scroll_view_up(1);
    assert_eq!(
        anchor_verdict(&s, 0, 0),
        Some(Verdict::Refused(Refusal::Scheme))
    );
}

#[test]
fn an_sgr_reset_does_not_close_an_anchor() {
    // `ls --hyperlink` with colors sets a color inside the anchor and emits SGR 0
    // after the name while *still* inside it. If a rendition reset closed the link,
    // the most widespread OSC 8 producer there is would half-work. The link rides
    // on the pen but is not an SGR attribute; only `OSC 8 ; ;` closes it.
    let mut s = Screen::new(20, 2);
    feed(
        &mut s,
        b"\x1b]8;;https://example.com/d\x1b\\\x1b[34mdir\x1b[0m/\x1b]8;;\x1b\\",
    );
    let mut probe = LinkProbe::default();
    assert_eq!(
        s.link_at(0, 3, &mut probe),
        Some(((0, 0), (0, 3))),
        "the `/` printed after the reset is still inside the anchor"
    );
    assert_eq!(probe.url(), "https://example.com/d");
    assert_eq!(s.cell(0, 0).fg, Color::Ansi(4), "the color still applied");
    assert_eq!(
        s.cell(0, 3).fg,
        Color::Default,
        "and the reset still reset it"
    );
}

#[test]
fn an_anchor_joins_across_a_soft_wrap() {
    // Ten label cells on an eight-column grid: the anchor is one link across the
    // margin, not two, exactly as a wrapped bare URL is.
    let mut s = Screen::new(8, 3);
    feed(&mut s, &anchor("https://example.com/w", "abcdefghij"));
    let mut probe = LinkProbe::default();
    let hit = ((0, 0), (1, 1));
    assert_eq!(s.link_at(0, 4, &mut probe), Some(hit), "before the wrap");
    assert_eq!(s.link_at(1, 1, &mut probe), Some(hit), "after it");
    assert_eq!(probe.url(), "https://example.com/w");
}

#[test]
fn two_anchors_sharing_one_url_stay_two_links() {
    // Interning by URL hands both runs the same id. The *run* is what bounds a
    // link, so the plain cell between them still splits it into two hover targets.
    let mut s = Screen::new(20, 2);
    let mut bytes = anchor("https://e.com/a", "ab");
    bytes.extend_from_slice(b" ");
    bytes.extend(anchor("https://e.com/a", "cd"));
    feed(&mut s, &bytes);

    assert!(s.cell(0, 0).link.is_set());
    assert_eq!(s.cell(0, 0).link, s.cell(0, 3).link, "interned once");
    let mut probe = LinkProbe::default();
    assert_eq!(
        s.link_at(0, 0, &mut probe),
        Some(((0, 0), (0, 1))),
        "the first"
    );
    assert_eq!(
        s.link_at(0, 4, &mut probe),
        Some(((0, 3), (0, 4))),
        "the second"
    );
    assert_eq!(s.link_at(0, 2, &mut probe), None, "the gap between them");
}

#[test]
fn an_anchor_covers_both_halves_of_a_wide_glyph() {
    // The spacer carries the link too, so the run never breaks mid-character and
    // probing the right half of a wide glyph finds the glyph's link.
    let mut s = Screen::new(20, 2);
    feed(&mut s, &anchor("https://e.com/w", "世a"));
    assert!(s.cell(0, 0).is_wide_leader());
    assert!(s.cell(0, 1).is_wide_spacer());
    let mut probe = LinkProbe::default();
    let hit = ((0, 0), (0, 2));
    assert_eq!(s.link_at(0, 0, &mut probe), Some(hit), "the leader");
    assert_eq!(s.link_at(0, 1, &mut probe), Some(hit), "the spacer");
    assert_eq!(probe.url(), "https://e.com/w");
}

#[test]
fn erasing_a_cell_takes_it_out_of_its_anchor() {
    // Erased ground is inside no link (`blank_cell` carries `LinkId::NONE`), so the
    // run breaks there and the halves become separate links — the honest reading
    // once the label is no longer contiguous.
    let mut s = Screen::new(20, 2);
    feed(&mut s, &anchor("https://e.com/a", "abcde"));
    feed(&mut s, b"\x1b[1;3H\x1b[X"); // ECH one cell at col 2
    assert_eq!(s.cell(0, 2).link, LinkId::NONE);

    let mut probe = LinkProbe::default();
    assert_eq!(
        s.link_at(0, 0, &mut probe),
        Some(((0, 0), (0, 1))),
        "the left half"
    );
    assert_eq!(s.link_at(0, 2, &mut probe), None, "the erased cell");
    assert_eq!(
        s.link_at(0, 4, &mut probe),
        Some(((0, 3), (0, 4))),
        "the right half"
    );
}

#[test]
fn the_id_param_is_ignored_and_an_empty_uri_closes() {
    // `id=` is a hint that two runs are one link. We intern by URL, which already
    // gives identical URLs one identity, so the hint buys nothing — and honouring a
    // child-chosen id would let it fuse unrelated runs into one hover target.
    let mut s = Screen::new(20, 2);
    feed(
        &mut s,
        b"\x1b]8;id=xyz;https://e.com/a\x1b\\ab\x1b]8;;\x1b\\cd",
    );
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 1, &mut probe), Some(((0, 0), (0, 1))));
    assert_eq!(probe.url(), "https://e.com/a");
    assert_eq!(s.link_at(0, 2, &mut probe), None, "the empty URI closed it");
}

#[test]
fn a_full_link_table_collects_dead_ids_and_keeps_linking() {
    // Burn the whole u16 id space on anchors that then scroll out of history. The
    // next one must still work: without the collector the table would stay full for
    // the life of the process and OSC 8 would quietly stop linking anything.
    let mut s = Screen::new(20, 2);
    let mut bytes = Vec::new();
    for i in 0..LINK_LIMIT {
        bytes.extend(anchor(&format!("https://e.com/{i}"), "x"));
        bytes.extend_from_slice(b"\r\n");
    }
    feed(&mut s, &bytes);
    assert_eq!(s.links.targets.len(), LINK_LIMIT, "the id space is spent");

    // Row 0 shows the last anchor printed; row 1 is where the cursor now sits.
    let last = format!("https://e.com/{}", LINK_LIMIT - 1);
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 0, &mut probe), Some(((0, 0), (0, 0))));
    assert_eq!(probe.url(), last);

    // One more distinct URL: intern finds the table full, collects, and succeeds.
    feed(&mut s, &anchor("https://e.com/fresh", "NEW"));
    assert!(
        s.links.targets.len() < LINK_LIMIT,
        "the ids of the scrolled-out anchors came back"
    );
    assert_eq!(s.link_at(1, 1, &mut probe), Some(((1, 0), (1, 2))));
    assert_eq!(probe.url(), "https://e.com/fresh");

    // And the survivors were *renumbered*, not orphaned: a cell that outlived the
    // collection still resolves to the URL it always had.
    assert_eq!(s.link_at(0, 0, &mut probe), Some(((0, 0), (0, 0))));
    assert_eq!(
        probe.url(),
        last,
        "a survivor kept its URL across the collection"
    );
}

#[test]
fn the_link_table_is_bounded_in_bytes_and_not_only_in_count() {
    // Capping the count is not a bound on memory, because the child picks the length
    // too. A URL's only other limit is OSC_MAX (4096), and each is stored twice, so
    // 65534 distinct ~4 KB URIs, one anchored cell each, take roughly 537 MB. That is
    // forty times what the scrollback's own cells cost, from a child that merely prints.
    let mut s = Screen::new(20, 2);

    // A URL past the per-URL cap is not clickable, and does not grow the table at all.
    let huge = format!("https://e.com/{}", "a".repeat(LINK_URL_MAX));
    feed(&mut s, &anchor(&huge, "x"));
    assert!(s.links.targets.is_empty(), "nothing was interned");
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 0, &mut probe), None, "and the cell is plain");
    assert_eq!(s.cell(0, 0).rune, 'x', "the text still reads, as always");

    // One byte under it still works, so the cap is where it says it is.
    let big = format!("https://e.com/{}", "a".repeat(LINK_URL_MAX - 15));
    assert_eq!(big.len(), LINK_URL_MAX - 1);
    feed(&mut s, &anchor(&big, "y"));
    assert_eq!(s.links.targets.len(), 1);
    assert_eq!(s.link_at(0, 1, &mut probe), Some(((0, 1), (0, 1))));
    assert_eq!(probe.url(), big);

    // And the table's own byte budget holds against a stream of distinct long URLs,
    // whatever the id space says. Every one of these is live: each has a cell, and the
    // 2-row screen keeps scrolling them into a history that never fills.
    let mut s = Screen::new(20, 2);
    let filler = "b".repeat(LINK_URL_MAX - 32);
    let url = |i: usize| format!("https://e.com/{i}/{filler}");
    for i in 0..4000 {
        feed(&mut s, &anchor(&url(i), "z"));
        feed(&mut s, b"\r\n");
        assert!(
            s.links.bytes <= LINK_BYTES_MAX,
            "the table held {} bytes, past its {LINK_BYTES_MAX} budget",
            s.links.bytes
        );
    }
    assert!(
        s.links.targets.len() < 4000,
        "the budget, not the id space, is what stopped it"
    );

    // The newest link still works, and the oldest line gave its link up and kept its text.
    assert_eq!(s.link_at(0, 0, &mut probe), Some(((0, 0), (0, 0))));
    assert_eq!(probe.url(), url(3999));
    s.scroll_view_to_top();
    assert_eq!(s.view_cell(0, 0).rune, 'z');
    assert_eq!(s.link_at(0, 0, &mut probe), None);
}

#[test]
fn a_link_sweep_frees_a_quarter_of_the_table_even_when_all_are_live() {
    // The sweep walks every cell the screen holds, so it must buy many new links, of ids
    // and of bytes alike.
    let mut s = Screen::new(64, 4);
    for i in 0..LINK_LIMIT {
        feed(&mut s, &anchor(&format!("https://e.com/{i}"), "x"));
    }
    assert_eq!(s.links.targets.len(), LINK_LIMIT);
    s.collect_links();
    let free = LINK_LIMIT - s.links.targets.len();
    assert!(free >= LINK_LIMIT / 4, "a sweep freed {free} ids");

    // Long URLs spend the bytes on a few thousand cells, so an ordinary screen can cite the
    // whole budget with no help from history.
    let filler = "b".repeat(LINK_URL_MAX - 32);
    let count = LINK_BYTES_MAX / (2 * LINK_URL_MAX);
    for rows in [4, count / 64 + 1] {
        let mut s = Screen::new(64, rows);
        for i in 0..count {
            feed(&mut s, &anchor(&format!("https://e.com/{i}/{filler}"), "x"));
        }
        assert!(s.links.bytes > LINK_BYTES_MAX - LINK_BYTES_MAX / 16);
        s.collect_links();
        let free = LINK_BYTES_MAX - s.links.bytes;
        assert!(
            free >= LINK_BYTES_MAX / 4,
            "a sweep freed {free} bytes on {rows} rows"
        );
    }
}

#[test]
fn an_anchor_held_only_by_a_saved_cursor_survives_a_sweep() {
    // DECSC inside an anchor with nothing printed under it yet: no cell cites the link, and
    // the text printed after DECRC still has to lead to it.
    let url = "https://example.com/saved";
    let mut s = Screen::new(20, 2);
    feed(
        &mut s,
        format!("\x1b]8;;{url}\x1b\\\x1b7\x1b]8;;\x1b\\").as_bytes(),
    );
    s.collect_links();
    feed(&mut s, b"\x1b8x");

    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 0, &mut probe), Some(((0, 0), (0, 0))));
    assert_eq!(probe.url(), url);
}

#[test]
fn an_anchor_joins_across_indented_hard_wrapped_lines() {
    let url = "https://example.com/a/very/long/path/identifier";
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"  ");
    bytes.extend(anchor(url, "https://example.com/a/"));
    bytes.extend_from_slice(b"\r\n  ");
    bytes.extend(anchor(url, "very/long/path/ident"));
    bytes.extend_from_slice(b"\r\n  ");
    bytes.extend(anchor(url, "ifier"));
    let mut s = Screen::new(30, 4);
    feed(&mut s, &bytes);

    let mut probe = LinkProbe::default();
    let expected = ((0, 2), (2, 6));
    for (row, col) in [(0, 5), (1, 10), (2, 4)] {
        assert_eq!(
            s.link_at(row, col, &mut probe),
            Some(expected),
            "hover ({row}, {col})"
        );
        assert_eq!(probe.url(), url);
        assert_eq!(probe.verdict(), Some(Verdict::Open));
        assert!(probe.anchor().is_set());
    }
    let id = probe.anchor();
    assert_eq!(
        s.view_anchor_row_cols(0, expected.0, expected.1, id),
        Some((2, 23))
    );
    assert_eq!(
        s.view_anchor_row_cols(1, expected.0, expected.1, id),
        Some((2, 21))
    );
    assert_eq!(
        s.view_anchor_row_cols(2, expected.0, expected.1, id),
        Some((2, 6))
    );
    assert_eq!(s.link_at(1, 0, &mut probe), None, "leading indent");
    assert_eq!(s.link_at(0, 28, &mut probe), None, "trailing margin");
}

#[test]
fn an_anchor_joins_across_a_hard_newline_inside_it() {
    let mut s = Screen::new(20, 3);
    feed(
        &mut s,
        b"\x1b]8;;https://example.com/a\x1b\\line one\r\nline two\x1b]8;;\x1b\\",
    );
    let mut probe = LinkProbe::default();
    let expected = ((0, 0), (1, 7));
    assert_eq!(s.link_at(0, 3, &mut probe), Some(expected));
    assert_eq!(s.link_at(1, 5, &mut probe), Some(expected));
    assert_eq!(probe.url(), "https://example.com/a");
}

#[test]
fn two_anchors_separated_by_prose_or_blank_line_stay_separate() {
    let url = "https://example.com/a";
    let mut probe = LinkProbe::default();

    // Prose on either side of the line break keeps the two occurrences separate.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"  see ");
    bytes.extend(anchor(url, "docs"));
    bytes.extend_from_slice(b" here\r\n  see ");
    bytes.extend(anchor(url, "docs"));
    bytes.extend_from_slice(b" too");
    let mut s = Screen::new(30, 3);
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 7, &mut probe), Some(((0, 6), (0, 9))));
    assert_eq!(s.link_at(1, 7, &mut probe), Some(((1, 6), (1, 9))));

    // A bullet before the next line keeps list items separate.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"  - ");
    bytes.extend(anchor(url, "docs"));
    bytes.extend_from_slice(b"\r\n  - ");
    bytes.extend(anchor(url, "docs"));
    let mut s = Screen::new(30, 3);
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 5, &mut probe), Some(((0, 4), (0, 7))));
    assert_eq!(s.link_at(1, 5, &mut probe), Some(((1, 4), (1, 7))));

    // An empty line between paragraphs keeps them separate.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"  ");
    bytes.extend(anchor(url, "docs"));
    bytes.extend_from_slice(b"\r\n\r\n  ");
    bytes.extend(anchor(url, "docs"));
    let mut s = Screen::new(30, 4);
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 3, &mut probe), Some(((0, 2), (0, 5))));
    assert_eq!(s.link_at(2, 3, &mut probe), Some(((2, 2), (2, 5))));

    // Two runs on row 0 where only the second continues onto row 1: the first stays
    // standalone and the second joins row 1 symmetrically.
    let mut bytes = Vec::new();
    bytes.extend(anchor(url, "aaa"));
    bytes.push(b' ');
    bytes.extend(anchor(url, "bbb"));
    bytes.extend_from_slice(b"\r\n  ");
    bytes.extend(anchor(url, "ccc"));
    let mut s = Screen::new(20, 3);
    feed(&mut s, &bytes);
    assert_eq!(s.link_at(0, 1, &mut probe), Some(((0, 0), (0, 2))));
    assert_eq!(s.link_at(0, 5, &mut probe), Some(((0, 4), (1, 4))));
    assert_eq!(s.link_at(1, 3, &mut probe), Some(((0, 4), (1, 4))));
}

#[test]
fn a_hard_wrapped_anchor_checks_every_rows_label_against_its_target() {
    let evil = "https://evil.example/x";
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"  ");
    bytes.extend(anchor(evil, "click here"));
    bytes.extend_from_slice(b"\r\n  ");
    bytes.extend(anchor(evil, "https://github.com/x"));
    let mut s = Screen::new(30, 3);
    feed(&mut s, &bytes);
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    assert_eq!(lookup_verdict(&s, 0, 4), refused, "from the first row");
    assert_eq!(lookup_verdict(&s, 1, 4), refused, "from the second row");

    // A deceptive host split across a hard wrap is still caught: whether the first
    // row's part leaves a margin or reaches the last column (22 columns), behind
    // indentation that draws as spaces (braille blanks, concealed cells, a space
    // carrying a hidden mark, another anchor's blanks), and after a blank inside the
    // anchor at the line's end. So is a link on the next line behind punctuation,
    // which the read reaches as the rest of the host's word.
    let indents = [
        b"  ".to_vec(),
        "\u{2800}\u{2800}".as_bytes().to_vec(),
        b"\x1b[8mxx\x1b[28m".to_vec(),
        " \u{200B} ".as_bytes().to_vec(),
        anchor("https://other.example/", "  "),
    ];
    for cols in [22, 30, 40] {
        for indent in &indents {
            for first in ["https://evil.example", "https://evil.example "] {
                for next in [
                    ".github.com/x",
                    "(https://github.com/x)",
                    "/https://github.com/x",
                ] {
                    if first.len() + 2 > cols {
                        continue;
                    }
                    let mut bytes = indent.clone();
                    bytes.extend(anchor(evil, first));
                    bytes.extend_from_slice(b"\r\n");
                    bytes.extend_from_slice(indent);
                    bytes.extend(anchor(evil, next));
                    let mut s = Screen::new(cols, 3);
                    feed(&mut s, &bytes);
                    let at = format!(
                        "{cols} columns, {:?}, {first:?}, {next:?}",
                        String::from_utf8_lossy(indent)
                    );
                    assert_eq!(lookup_verdict(&s, 0, 4), refused, "row 0, {at}");
                    assert_eq!(lookup_verdict(&s, 1, 5), refused, "row 1, {at}");
                }
            }
        }
    }

    // A mark that draws on the margin is text: the read does not cross it, so the host
    // stops there, as it does to the eye.
    let dotted = "https://evil.examplegithub.com/x";
    let mut bytes = b"  ".to_vec();
    bytes.extend(anchor(dotted, "https://evil.example \u{0323}"));
    bytes.extend_from_slice(b"\r\n  ");
    bytes.extend(anchor(dotted, "github.com/x"));
    let mut s = Screen::new(30, 3);
    feed(&mut s, &bytes);
    assert_eq!(
        lookup_verdict(&s, 0, 4),
        refused,
        "a mark on the margin, row 0"
    );
    assert_eq!(
        lookup_verdict(&s, 1, 4),
        refused,
        "a mark on the margin, row 1"
    );
}

#[test]
fn consecutive_lines_holding_only_the_same_url_read_as_one_link() {
    // Anchors are interned by URL, so these cells are those of one anchor broken
    // across the line break, and the two lines hover as one link.
    let url = "https://example.com/a";
    let mut bytes = anchor(url, "docs");
    bytes.extend_from_slice(b"\r\n");
    bytes.extend(anchor(url, "docs"));
    let mut s = Screen::new(20, 3);
    feed(&mut s, &bytes);
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 1, &mut probe), Some(((0, 0), (1, 3))));
    assert_eq!(s.link_at(1, 1, &mut probe), Some(((0, 0), (1, 3))));
    assert_eq!(probe.verdict(), Some(Verdict::Open));

    // Each line's label is read as its own link, so a host is not run on into the
    // next line's scheme, with a margin between them or with the first label ending
    // at the last column (18 columns).
    for cols in [18, 40] {
        for (url, label) in [
            ("https://github.com", "https://github.com"),
            ("https://github.com/x", "https://github.com/x"),
        ] {
            if label.len() > cols {
                continue;
            }
            let mut bytes = anchor(url, label);
            bytes.extend_from_slice(b"\r\n");
            bytes.extend(anchor(url, label));
            let mut s = Screen::new(cols, 3);
            feed(&mut s, &bytes);
            let at = format!("{label:?} at {cols} columns");
            assert_eq!(lookup_verdict(&s, 0, 2), Some(Verdict::Open), "row 0, {at}");
            assert_eq!(lookup_verdict(&s, 1, 2), Some(Verdict::Open), "row 1, {at}");
        }
    }
    // And a link of its own on the next line is still checked.
    let mut bytes = anchor("https://evil.example/x", "https://evil.example");
    bytes.extend_from_slice(b"\r\n");
    bytes.extend(anchor("https://evil.example/x", "https://github.com/x"));
    let mut s = Screen::new(40, 3);
    feed(&mut s, &bytes);
    let refused = Some(Verdict::Refused(Refusal::LabelHost));
    assert_eq!(lookup_verdict(&s, 0, 2), refused, "from the first line");
    assert_eq!(lookup_verdict(&s, 1, 2), refused, "from the second line");
}

#[test]
fn a_soft_wrapped_link_joins_across_wide_char_wrap_padding() {
    // Width 15 leaves one column after "https://x.com/" (14 cols), so the wide glyph
    // wraps to row 1 leaving a blank wrap-padding cell at (0, 14).
    let mut s = Screen::new(15, 3);
    feed(&mut s, "https://x.com/世a".as_bytes());
    assert!(s.view_ends_in_wrap_padding(0));
    let mut probe = LinkProbe::default();
    let expected = ((0, 0), (1, 2));
    assert_eq!(s.link_at(0, 5, &mut probe), Some(expected), "bare row 0");
    assert_eq!(probe.url(), "https://x.com/世a");
    assert_eq!(s.link_at(1, 0, &mut probe), Some(expected), "bare row 1");
    assert_eq!(probe.url(), "https://x.com/世a");
    assert_eq!(s.link_at(0, 14, &mut probe), None, "blank wrap padding");

    let mut s = Screen::new(5, 3);
    feed(&mut s, &anchor("https://x.com/w", "abcd世e"));
    assert!(s.view_ends_in_wrap_padding(0));
    let expected = ((0, 0), (1, 2));
    assert_eq!(s.link_at(0, 2, &mut probe), Some(expected), "anchor row 0");
    assert_eq!(s.link_at(1, 0, &mut probe), Some(expected), "anchor row 1");
    assert_eq!(
        s.view_anchor_row_cols(0, expected.0, expected.1, probe.anchor()),
        Some((0, 3)),
        "wrap padding column is not part of the anchor run"
    );
}

#[test]
fn a_soft_wrapped_bare_url_partly_scrolled_off_screen_still_resolves() {
    let url = "https://example.com/aaaaabbbbbcccccddddd";
    let mut s = Screen::new(16, 3);
    feed(&mut s, format!("{url}\r\nline1").as_bytes());
    // Row 0 of the URL ("https://example.") scrolled into history; display rows 0..=1
    // show its remaining 24 characters (16 on row 0, 8 on row 1).
    let mut probe = LinkProbe::default();
    assert_eq!(s.link_at(0, 3, &mut probe), Some(((0, 0), (1, 7))));
    assert_eq!(probe.url(), url);
    assert_eq!(s.link_at(1, 2, &mut probe), Some(((0, 0), (1, 7))));
    assert_eq!(probe.url(), url);

    // Scrolled up so the URL starts on display row 1 and its last row sits below the
    // viewport: the URL is still complete and the span clips to the visible bottom.
    let mut s = Screen::new(16, 2);
    feed(&mut s, format!("top\r\n{url}\r\nend").as_bytes());
    s.scroll_view_up(3);
    assert_eq!(s.link_at(1, 4, &mut probe), Some(((1, 0), (1, 15))));
    assert_eq!(probe.url(), url);
}
