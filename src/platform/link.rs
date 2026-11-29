//! Finding a URL inside a line of text.
//!
//! A URL usually arrives with no markup around it: a terminal's output prints one
//! (`git push` prints a pull-request URL, a dev server prints
//! `http://localhost:3000`). Nothing marks those as links, so
//! an app that wants them clickable has to *find* them in the text. That is this
//! module, and nothing else: a pure `&str -> Range` scan holding no buffer and no
//! parser state, so it is exhaustively testable without a window or a GPU.
//!
//! ```text
//!   "see (https://en.wikipedia.org/wiki/Cure_(album)) for more."
//!         ╰─┬──╯
//!           └─ initiation: a scheme we can open, at a token boundary
//!              termination then walks right, carrying
//!                last_safe  the last offset known to be *inside* the link
//!                stack      the brackets the URL itself opened
//!
//!   result:      https://en.wikipedia.org/wiki/Cure_(album)
//!                  the inner `(album)` is kept: its `)` closes a `(` the URL opened
//!                  the outer `)` is dropped: it closes nothing the URL opened
//!                  the trailing `.` is dropped: only punctuation follows it
//! ```
//!
//! Those two cases are the entire reason this is not a one-line regex, and both are
//! solved the way [UTS #58][uts58] specifies: one left-to-right pass with a backup
//! pointer and a bracket stack.
//!
//! - **Trailing punctuation.** A *hard* character (whitespace, a control, anything
//!   RFC 3986 forbids) always ends the link. A *soft* one (`.`, `,`, `!`, ...) is
//!   legal inside a URL yet is also how prose punctuates, so it may not *end* one.
//!   `last_safe` gets this for free: soft characters never advance it, so a run of
//!   them at the end is simply never reached. `example.com/a.b` keeps its dot;
//!   `see example.com/a.` gives it back to the sentence. Punctuation from other
//!   scripts follows the same split by its Unicode category: brackets and quotation
//!   marks (`「」`, `（）`, `“”`, `«»`) are hard, and the rest (`。`, `、`, `…`, `·`)
//!   is soft, so `ジョン・レノン` keeps its dot and `example.jp/a。` drops its stop.
//! - **Balanced brackets.** A closing bracket belongs to the URL only when the URL
//!   opened it, which is why `last_safe` advances only at nesting depth zero: while
//!   a bracket is open the link cannot end, and an unmatched closer ends it at once.
//!   `en.wikipedia.org/wiki/Cure_(album)` keeps its parentheses; `(see example.com/a)`
//!   gives its `)` back to the prose.
//!
//! We detect exactly the schemes [`browser::OPENABLE_SCHEMES`] lists, by scanning for
//! that same constant. The text being scanned may be hostile (a program can print
//! anything), so `javascript:` and `data:` in prose are never even
//! candidates, and other `word:` text is not a link at all.
//!
//! [uts58]: https://www.unicode.org/reports/tr58/

use std::cmp::Ordering;
use std::ops::Range;

use crate::platform::browser;

/// How deep a URL may nest brackets before we stop believing it is one. UTS #58
/// allows 125; a real URL never passes two or three, and a fixed array keeps the
/// scan allocation-free, which matters because it runs on pointer motion.
const MAX_NESTING: usize = 16;

/// The URLs in `text`, left to right and non-overlapping. A scheme *inside* an
/// already-yielded URL (the `http://` in a `?to=` query string) belongs to that URL
/// and is not reported again.
fn urls(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        while at < text.len() {
            match scheme_at(text, at).and_then(|len| extent(text, at, len)) {
                Some(range) => {
                    at = range.end;
                    return Some(range);
                }
                // Not a link here (or a scheme with no host, or mid-character): the
                // next byte is the next candidate.
                None => at += 1,
            }
        }
        None
    })
}

/// The byte range of the URL covering `at` in `text`, or `None` when that offset is
/// not inside one. `at` is a byte offset of the character being asked about (the cell
/// or glyph under the pointer, in the caller's case).
///
/// Candidates are examined left to right rather than searched outward from `at`,
/// because a URL's extent is a function of where it *starts*: only the scheme says
/// which characters are still part of it, so scanning backwards from a byte in the
/// middle could not tell `?` in a query string from `?` at the end of a question. The
/// first URL reaching past `at` therefore either covers it or begins after it, and in
/// the latter case nothing else can cover it.
pub fn find_at(text: &str, at: usize) -> Option<Range<usize>> {
    urls(text).find(|r| r.end > at).filter(|r| r.start <= at)
}

/// The length of the scheme starting exactly at `at`, or `None` when no scheme does.
///
/// The token-boundary check is what stops `xhttps://x` and `see-mailto:x` from reading
/// as links: a character that could *continue* a scheme (RFC 3986 §3.1's `ALPHA /
/// DIGIT / "+" / "-" / "."`) sitting immediately before means the match is the tail of
/// a longer word, not a scheme.
fn scheme_at(text: &str, at: usize) -> Option<usize> {
    let rest = text.get(at..)?;
    let scheme = browser::OPENABLE_SCHEMES
        .iter()
        .find(|scheme| rest.starts_with(**scheme))?;
    let preceded = text
        .get(..at)
        .and_then(|before| before.chars().next_back())
        .is_some_and(continues_scheme);
    (!preceded).then_some(scheme.len())
}

/// Walk right from the scheme at `start` to the end of the URL (the UTS #58
/// termination pass), or `None` when nothing survives past the scheme itself: a bare
/// `https://` has no host, so it is a word, not a link.
fn extent(text: &str, start: usize, scheme_len: usize) -> Option<Range<usize>> {
    let body = start + scheme_len;
    // The last offset known to be inside the link. It advances only at nesting depth
    // zero and only past a character that can legally *end* a URL, so a trailing run
    // of prose punctuation, or an unclosed bracket and everything after it, is simply
    // never reached and falls out of the range.
    let mut last_safe = body;
    let mut stack = ['\0'; MAX_NESTING];
    let mut depth = 0usize;
    for (offset, c) in text.get(body..)?.char_indices() {
        let next = body + offset + c.len_utf8();
        match classify(c) {
            Class::Hard => break,
            Class::Soft => {}
            Class::Open => {
                if depth == MAX_NESTING {
                    break;
                }
                stack[depth] = c;
                depth += 1;
            }
            Class::Close(opener) => {
                // A closer the URL never opened belongs to the text around it.
                if depth == 0 || stack[depth - 1] != opener {
                    break;
                }
                depth -= 1;
                if depth == 0 {
                    last_safe = next;
                }
            }
            Class::Url => {
                if depth == 0 {
                    last_safe = next;
                }
            }
        }
    }
    (last_safe > body).then_some(start..last_safe)
}

/// Whether c ends a URL wherever it falls: whitespace, a control, an ASCII character a
/// URL cannot hold, or a bracket or quotation mark outside ASCII.
pub(crate) fn ends_url(c: char) -> bool {
    matches!(classify(c), Class::Hard)
}

/// Whether c is prose punctuation that a URL may hold but does not end on.
pub(crate) fn is_trailing_punctuation(c: char) -> bool {
    matches!(classify(c), Class::Soft)
}

/// Whether c can continue a scheme, so a scheme right after it is the tail of a longer
/// word (RFC 3986's ALPHA, DIGIT, "+", "-" and ".").
fn continues_scheme(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')
}

/// What a character does to the URL being scanned.
enum Class {
    /// Ends the URL unconditionally: whitespace, a control, or an ASCII character
    /// RFC 3986 forbids in one.
    Hard,
    /// Legal inside a URL, but also how prose punctuates, so it may not end one.
    Soft,
    /// Opens a bracket pair the URL may go on to close.
    Open,
    /// Closes the pair opened by the character it carries.
    Close(char),
    /// An ordinary URL character, which may end one.
    Url,
}

/// Classify one character. The bracket and soft arms come first, so the RFC 3986
/// membership test below only has to speak for what is left. Inlined into the scan:
/// called out of line, it cost link_wrapped 9% more instructions (74,879 to 81,590).
#[inline(always)]
fn classify(c: char) -> Class {
    match c {
        // `[` and `]` are not decoration: they fence an IPv6 literal host
        // (`http://[::1]:8080/`), so the same stack that balances `(album)` balances
        // those too.
        '(' | '[' => Class::Open,
        ')' => Class::Close('('),
        ']' => Class::Close('['),
        // Sentence punctuation that is legal in a URL yet usually ends the sentence
        // rather than the path: the classic `see http://x.com/a.`
        '.' | ',' | ':' | ';' | '!' | '?' | '\'' => Class::Soft,
        c if c.is_whitespace() || c.is_control() => Class::Hard,
        c if c.is_ascii_alphanumeric() => Class::Url,
        // The rest of RFC 3986's ASCII: unreserved, gen-delims, sub-delims, and the
        // `%` of a percent-escape.
        '-' | '_' | '~' | '/' | '#' | '@' | '$' | '&' | '*' | '+' | '=' | '%' => Class::Url,
        // Every other ASCII character (`"`, `<`, `>`, `\`, `^`, backtick, `{`, `|`,
        // `}`) is illegal in a URL, so it ends one. This is what makes the common ways
        // of quoting a link — `<http://x>`, `"http://x"` — come out clean with no
        // special case for them.
        c if c.is_ascii() => Class::Hard,
        // A character that draws nothing carries the URL on, so the verdict refuses the
        // whole link rather than the underline stopping where nothing shows.
        c if is_hidden(c) => Class::Url,
        // Non-ASCII punctuation is the prose around a link in another script, and is
        // split the way the ASCII above is.
        c => match punctuation(c) {
            Some(Punct::Fence) => Class::Hard,
            Some(Punct::Prose) => Class::Soft,
            // Anything else an IRI may carry: an accented title, an en dash.
            None => Class::Url,
        },
    }
}

/// What a non-ASCII punctuation mark does to a URL, by its General_Category.
#[derive(Clone, Copy)]
enum Punct {
    /// `Ps`, `Pe`, `Pi`, `Pf`: a bracket or quotation mark, which ends a URL. A URL
    /// opens no bracket outside ASCII, so none can be its own to close.
    Fence,
    /// `Po`: sentence and clause punctuation, which may not end a URL.
    Prose,
}

/// The [`Punct`] of `c`, or `None` when it is not non-ASCII punctuation.
fn punctuation(c: char) -> Option<Punct> {
    let u = u32::from(c);
    let at = PUNCTUATION
        .binary_search_by(|&(lo, hi, _)| range_order(lo, hi, u))
        .ok()?;
    PUNCTUATION.get(at).map(|&(_, _, punct)| punct)
}

/// Whether `c` draws nothing: it has the `Default_Ignorable_Code_Point` property or is
/// a format character (category `Cf`). That covers zero-width spaces and joiners, bidi
/// controls, the soft hyphen, variation selectors and tag characters, so text carrying
/// one does not read as what it is.
pub(crate) fn is_hidden(c: char) -> bool {
    let u = u32::from(c);
    !c.is_ascii()
        && HIDDEN
            .binary_search_by(|&(lo, hi)| range_order(lo, hi, u))
            .is_ok()
}

/// Where the inclusive range `lo..=hi` sits relative to `u`, for a binary search over a
/// sorted table of ranges.
fn range_order(lo: u32, hi: u32, u: u32) -> Ordering {
    if u < lo {
        Ordering::Greater
    } else if u > hi {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

include!("link_tables.rs");

#[cfg(test)]
mod tests {
    use crate::platform::link::*;

    /// The URL covering the first byte of `needle` in `text`, as [`find_at`] sees it.
    /// Panics when `needle` is absent, so a typo in a case reads as a test bug.
    fn at_needle(text: &str, needle: &str) -> Option<String> {
        let at = text.find(needle).expect("needle not in text");
        find_at(text, at).map(|r| text[r].to_string())
    }

    /// The URL covering the offset of the first `|` in `marked`, which is removed
    /// before scanning. Lets a case point at the exact character being hovered.
    fn at_cursor(marked: &str) -> Option<String> {
        let at = marked.find('|').expect("no cursor in case");
        let text = marked.replace('|', "");
        find_at(&text, at).map(|r| text[r].to_string())
    }

    /// Every URL in `text`, as [`urls`] yields them.
    fn all(text: &str) -> Vec<&str> {
        urls(text).map(|r| &text[r]).collect()
    }

    #[test]
    fn a_bare_url_is_found_whole() {
        assert_eq!(
            at_needle("https://example.com/a/b", "https"),
            Some("https://example.com/a/b".into())
        );
    }

    #[test]
    fn a_url_is_found_from_any_byte_inside_it() {
        let text = "see https://example.com/path now";
        // Every offset from the scheme's `h` to the path's last character resolves to
        // the same link, so hovering anywhere along it decorates the whole thing. The
        // word after it resolves to nothing.
        for needle in ["https", "//", "example", "com", "/path", "now"] {
            let at = text.find(needle).expect("needle");
            let found = find_at(text, at).map(|r| &text[r]);
            let expected = (needle != "now").then_some("https://example.com/path");
            assert_eq!(found, expected, "at {needle:?}");
        }
    }

    #[test]
    fn an_offset_outside_every_url_finds_nothing() {
        let text = "see https://example.com now";
        assert_eq!(at_cursor("s|ee https://example.com now"), None);
        assert_eq!(find_at(text, text.len()), None);
        assert_eq!(find_at("no links here at all", 3), None);
        assert_eq!(find_at("", 0), None);
    }

    #[test]
    fn trailing_sentence_punctuation_is_left_to_the_sentence() {
        // Only punctuation follows, so none of it is part of the link.
        assert_eq!(
            at_needle("go to https://example.com/a.", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("https://example.com/a, and then", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("really? https://example.com/a?!", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("https://example.com/a...", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn closing_punctuation_from_any_script_is_left_to_the_prose() {
        for (text, url) in [
            ("see https://example.com/a” next", "https://example.com/a"),
            ("«https://example.fr/a» ok", "https://example.fr/a"),
            ("「https://example.jp/a」を参照", "https://example.jp/a"),
            ("（https://example.jp/a）", "https://example.jp/a"),
            ("https://example.jp/a（注）", "https://example.jp/a"),
            ("詳細: https://example.jp/a。", "https://example.jp/a"),
            ("https://example.com/a…", "https://example.com/a"),
            ("انظر https://example.com/a؟", "https://example.com/a"),
            ("देखें https://example.in/a।", "https://example.in/a"),
        ] {
            assert_eq!(at_needle(text, "https").as_deref(), Some(url), "{text}");
        }
    }

    #[test]
    fn punctuation_from_another_script_inside_a_url_is_kept() {
        for url in [
            "https://ja.wikipedia.org/wiki/ジョン・レノン",
            "https://ca.wikipedia.org/wiki/Paral·lel",
            "https://en.wikipedia.org/wiki/Spanish–American_War",
        ] {
            let text = format!("{url} ok");
            assert_eq!(at_needle(&text, "https").as_deref(), Some(url));
        }
    }

    /// Every `(code point, value)` a vendored UCD data file lists, its first field being
    /// the value: a property name or a general category.
    fn ucd_values(file: &str) -> Vec<(char, String)> {
        let path = format!("{}/ucd/{file}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(path).unwrap();
        let hex = |s: &str| u32::from_str_radix(s.trim(), 16).unwrap();
        let mut out = Vec::new();
        for line in text.lines() {
            let data = line.split('#').next().unwrap().trim();
            let Some((range, value)) = data.split_once(';') else {
                continue;
            };
            let (lo, hi) = match range.split_once("..") {
                Some((lo, hi)) => (hex(lo), hex(hi)),
                None => (hex(range), hex(range)),
            };
            let value = value.split(';').next().unwrap().trim();
            out.extend(
                (lo..=hi)
                    .filter_map(char::from_u32)
                    .map(|c| (c, value.to_string())),
            );
        }
        out
    }

    #[test]
    fn every_non_ascii_punctuation_mark_is_classified_by_its_category() {
        // The committed table against the vendored data, so a Unicode bump without
        // `make tables` cannot leave it stale.
        let mut checked = 0;
        for (c, category) in ucd_values("DerivedGeneralCategory.txt") {
            if c.is_ascii() {
                continue;
            }
            let class = classify(c);
            match category.as_str() {
                "Ps" | "Pe" | "Pi" | "Pf" => assert!(matches!(class, Class::Hard), "{c:?}"),
                "Po" => assert!(matches!(class, Class::Soft), "{c:?}"),
                _ => continue,
            }
            checked += 1;
        }
        assert!(checked > 500, "only {checked} marks checked");
    }

    #[test]
    fn exactly_the_default_ignorables_and_format_characters_are_hidden() {
        let mut hidden = std::collections::BTreeSet::new();
        for (c, category) in ucd_values("DerivedGeneralCategory.txt") {
            if category == "Cf" {
                hidden.insert(c);
            }
        }
        for (c, property) in ucd_values("DerivedCoreProperties.txt") {
            if property == "Default_Ignorable_Code_Point" {
                hidden.insert(c);
            }
        }
        assert!(hidden.len() > 4000, "only {} read", hidden.len());
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            assert_eq!(is_hidden(c), hidden.contains(&c), "{c:?}");
            if hidden.contains(&c) {
                assert!(matches!(classify(c), Class::Url), "{c:?} cut the URL");
            }
        }
    }

    #[test]
    fn a_hidden_character_does_not_end_a_url() {
        // The URL runs on through it, so the verdict sees it and refuses the whole link.
        assert_eq!(
            at_needle("https://example.com/a\u{200B}b ok", "https"),
            Some("https://example.com/a\u{200B}b".into())
        );
    }

    #[test]
    fn punctuation_inside_a_url_is_kept() {
        // The same characters, with something other than punctuation after them, are
        // ordinary URL bytes: a dotted path, a query string, a port, a fragment.
        assert_eq!(
            at_needle("https://example.com/a.b.c", "https"),
            Some("https://example.com/a.b.c".into())
        );
        assert_eq!(
            at_needle("https://example.com/s?q=a,b&n=1#top", "https"),
            Some("https://example.com/s?q=a,b&n=1#top".into())
        );
        // A dev server's URL has no dot in the host at all, which is why we never
        // require one.
        assert_eq!(
            at_needle("serving on http://localhost:3000/ ok", "http"),
            Some("http://localhost:3000/".into())
        );
    }

    #[test]
    fn a_url_closes_the_brackets_it_opened() {
        assert_eq!(
            at_needle("https://en.wikipedia.org/wiki/Cure_(album) rocks", "https"),
            Some("https://en.wikipedia.org/wiki/Cure_(album)".into())
        );
        // Nested, and with the sentence's own period after it.
        assert_eq!(
            at_needle("https://example.com/a(b(c)d)e.", "https"),
            Some("https://example.com/a(b(c)d)e".into())
        );
        // An IPv6 literal host is bracket-balanced by the same stack.
        assert_eq!(
            at_needle("http://[::1]:8080/x", "http"),
            Some("http://[::1]:8080/x".into())
        );
    }

    #[test]
    fn a_bracket_the_url_did_not_open_belongs_to_the_prose() {
        assert_eq!(
            at_needle("(see https://example.com/a)", "https"),
            Some("https://example.com/a".into())
        );
        // The parenthetical closes *and* the sentence ends.
        assert_eq!(
            at_needle("(https://example.com/a).", "https"),
            Some("https://example.com/a".into())
        );
        // A bracket the URL opened but never closed takes everything after it out of
        // the link: half a bracketed path is not a path.
        assert_eq!(
            at_needle("https://example.com/a(b c", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn the_usual_ways_of_quoting_a_link_come_out_clean() {
        // `<`, `>`, and `"` cannot appear in a URL, so they end one with no special
        // case: this is RFC 3986 doing the work. The `<https://x>` form is also how
        // markdown writes an autolink, so it falls out for free.
        assert_eq!(
            at_needle("<https://example.com/a>", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("\"https://example.com/a\"", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("'https://example.com/a'", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn a_scheme_must_start_a_token() {
        // The tail of a longer word only looks like a scheme.
        assert_eq!(at_needle("xhttps://example.com", "https"), None);
        assert_eq!(at_needle("not-a-mailto:x@y.com", "mailto"), None);
        assert_eq!(at_needle("1.https://example.com", "https"), None);
        // A delimiter before it is a boundary, so this one is real.
        assert_eq!(
            at_needle("url=https://example.com/a", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn only_schemes_we_can_open_are_detected() {
        // The detect set is the open set: never decorate what we would then refuse to
        // follow, and never make a hostile scheme reachable in the first place.
        assert_eq!(at_needle("javascript:alert(1)", "javascript"), None);
        assert_eq!(at_needle("data:text/html,<h1>x", "data"), None);
        assert_eq!(at_needle("ftp://example.com/a", "ftp"), None);
        assert_eq!(at_needle("see example.com/a", "example"), None);
        assert_eq!(
            at_needle("mail me at mailto:a@b.com ok", "mailto"),
            Some("mailto:a@b.com".into())
        );
        assert_eq!(
            at_needle("file:///etc/hosts", "file"),
            Some("file:///etc/hosts".into())
        );
        // Whatever we do detect, the browser will in fact launch.
        for url in all("https://a.com http://b.com file:///c mailto:d@e.com") {
            assert!(browser::can_open(url), "{url} is detected but not openable");
        }
    }

    #[test]
    fn a_scheme_with_no_host_is_not_a_link() {
        // `extent` collapses to the scheme itself, which covers no offset past it.
        assert_eq!(find_at("https://", 0), None);
        assert_eq!(find_at("say https:// then", 4), None);
        assert_eq!(find_at("mailto:", 0), None);
        assert!(all("https:// and mailto: alone").is_empty());
    }

    #[test]
    fn every_url_in_a_line_is_yielded_left_to_right() {
        assert_eq!(
            all("a https://one.com/x b http://two.com/y c"),
            ["https://one.com/x", "http://two.com/y"]
        );
        assert!(all("no links here at all").is_empty());
        // A scheme nested in a query string is swallowed by the URL that contains it,
        // not reported a second time on its own.
        assert_eq!(
            all("https://a.com/r?to=http://b.com/x"),
            ["https://a.com/r?to=http://b.com/x"]
        );
    }

    #[test]
    fn the_right_url_is_returned_when_a_line_holds_several() {
        let text = "a https://one.com/x b http://two.com/y c";
        assert_eq!(
            at_needle(text, "https"),
            Some("https://one.com/x".into()),
            "first"
        );
        assert_eq!(
            at_needle(text, "http://two"),
            Some("http://two.com/y".into()),
            "second"
        );
        // The gap between them belongs to neither.
        assert_eq!(at_cursor("a https://one.com/x |b http://two.com/y c"), None);
        assert_eq!(
            at_needle("https://a.com/r?to=http://b.com/x", "http://b"),
            Some("https://a.com/r?to=http://b.com/x".into())
        );
    }

    #[test]
    fn an_iri_keeps_its_non_ascii() {
        assert_eq!(
            at_needle("https://de.wikipedia.org/wiki/Grüße ok", "https"),
            Some("https://de.wikipedia.org/wiki/Grüße".into())
        );
        // A multi-byte character before a scheme is a boundary, and one that lands
        // mid-character never splits it.
        assert_eq!(
            at_needle("så https://example.com/a", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn a_url_at_either_edge_of_the_line_is_whole() {
        assert_eq!(
            at_needle("https://example.com/a and text", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("text and https://example.com/a", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn control_characters_end_a_url() {
        // Pasted or printed text can run a URL up against a control byte; it must
        // never be swallowed into the link.
        assert_eq!(
            at_needle("https://example.com/a\u{7}b", "https"),
            Some("https://example.com/a".into())
        );
        assert_eq!(
            at_needle("https://example.com/a\tb", "https"),
            Some("https://example.com/a".into())
        );
    }

    #[test]
    fn absurd_bracket_nesting_is_refused_rather_than_trusted() {
        // Past MAX_NESTING we stop believing this is a URL and keep only what was safe
        // before the nesting ran away. Bounded work on hostile input.
        let deep = format!("https://example.com/{}x", "(".repeat(MAX_NESTING + 4));
        assert_eq!(
            at_needle(&deep, "https"),
            Some("https://example.com/".into())
        );
    }
}
