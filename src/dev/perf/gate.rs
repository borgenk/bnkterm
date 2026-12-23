//! The --perf gate on speed and allocations. Each scenario is a hot-path microbenchmark:
//! its time is the best of GATE_ROUNDS rounds, and its allocations and instructions are
//! counted over COUNTED_OPS ops. Time and allocations are compared against
//! stats/baseline.txt and instructions against stats/instructions.txt. The run also
//! gates the grid's footprint.

use crate::color::Theme;
use crate::dev::perf::footprint::{gate_footprints, measure_footprints};
use crate::dev::perf::instructions::Counter;
use crate::dev::perf::{
    BENCH_COLS, BENCH_ROWS, METRICS, RENDER_FONT_PX, corpus, ensure_parent, parse_rows,
    plain_frame, ratio_pct, read_counts, read_if_present,
};
use crate::dev::{alloc, flags};
use crate::error::{Error, Result};
use crate::grid::{LinkId, LinkProbe, Screen};
use crate::platform::freetype::Fonts;
use crate::platform::geom::Rect;
use crate::platform::verdict::{Refusal, Verdict};
use crate::render::display::{DisplayListPool, damage_into};
use crate::render::gpu::{FrameData, GlyphCache, TextGamma, build_frame_into};
use crate::term_render::{CellMetrics, FrameInputs, build_display_list_into};
use crate::vt::Parser;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

const BASELINE_PATH: &str = "stats/baseline.txt";
/// The baseline of instructions per op. It is a file of its own because only a run the
/// kernel lets count can write it, and a run that counts and finds none writes one.
const INSTRUCTIONS_PATH: &str = "stats/instructions.txt";
const LATEST_PATH: &str = "data/latest.txt";

/// A scenario regresses on instructions when it retires at least this much more than the
/// baseline. One binary repeats its count within 0.2% on most scenarios and within 1.8%
/// on the link lookups, and an edit elsewhere in the program has moved a count 0.5%
/// through inlining alone. Three percent clears the two together.
const INSTRUCTION_RATIO: f64 = 1.03;

/// A scenario regresses on time when it is at least this much slower than the baseline.
/// Where its code lands in the binary has moved a scenario's time 12% to 16% while it
/// did the same work, and the clock speed of the core moves it another 4%, so a tighter
/// ratio fails builds that do no more work. Time is compared for what the count cannot
/// see: cache misses, mispredicted branches, time spent in the kernel, and a copy that
/// grows under one instruction.
const TIME_RATIO: f64 = 1.25;

/// Bytes per gate parse chunk (one "op").
const CHUNK: usize = 8 * 1024;
/// Timing rounds per gate scenario; the minimum of these is the least-noisy
/// estimate. Inner iterations per round are chosen per scenario.
///
/// Twenty rather than five because the noise is per-process, not per-round: whole runs
/// land slow together, and five rounds regularly put the minimum 10-17% above the floor
/// with no code change. More rounds give the minimum more chances at an uninterrupted
/// window, and twenty still runs the whole gate in about a second.
const GATE_ROUNDS: u32 = 20;

/// One measured gate scenario: its best per-op time and, when measured, the
/// allocations [`COUNTED_OPS`] ops make (0 with the counting allocator absent).
struct Sample {
    name: &'static str,
    ns: u64,
    allocs: u64,
    /// User-space instructions per op, where the kernel lets a process count them.
    instructions: Option<u64>,
}

/// A baseline entry: the recorded time per op and allocation count.
struct Base {
    ns: u64,
    allocs: u64,
}

/// Run the gate: measure speed and footprint, write `latest`, then compare each to
/// (or establish) its baseline. Returns an error when anything regressed and
/// `--save` was not given, so the exit code signals it to a script or CI.
pub fn run(args: impl IntoIterator<Item = impl AsRef<str>>) -> Result<()> {
    let mut save = false;
    for arg in args {
        match arg.as_ref() {
            "--save" => save = true,
            other => return Err(flags::unknown(other)),
        }
    }
    eprintln!("bnkterm perf: measuring (build --release for meaningful numbers)...");
    if !alloc::ENABLED {
        eprintln!("  allocations unmeasured; build --features perf-alloc (or `make perf`)");
    }
    if Counter::open().is_none() {
        eprintln!("  instructions unmeasured; the kernel refuses performance counters here");
    }
    let samples = measure()?;
    write_samples(LATEST_PATH, &samples)?;
    let Compared {
        mut regressed,
        on_instructions,
    } = gate_samples(&samples, save, BASELINE_PATH, INSTRUCTIONS_PATH)?;
    regressed.extend(gate_footprints(&measure_footprints()?, save)?);

    if save {
        println!("\nSaved the current numbers as the baselines under stats/.");
        return Ok(());
    }
    if regressed.is_empty() {
        println!(
            "\nNo regressions ({}). Latest written to {LATEST_PATH}.",
            rules_held(on_instructions)
        );
        Ok(())
    } else {
        Err(Error::msg(format!(
            "perf regression in: {}. Re-run with --save to accept, or fix the regression.",
            regressed.join(", ")
        )))
    }
}

/// The rules a passing run held to, for its closing line. Instructions are named only
/// when a scenario was compared on them, and allocations only in a build that counts
/// them.
fn rules_held(on_instructions: usize) -> String {
    let mut rules = Vec::new();
    if on_instructions > 0 {
        rules.push(format!(
            "instructions within {:.0}%",
            (INSTRUCTION_RATIO - 1.0) * 100.0
        ));
    }
    rules.push(format!("time within {:.0}%", (TIME_RATIO - 1.0) * 100.0));
    rules.push(if alloc::ENABLED {
        "allocations and footprint exact".to_string()
    } else {
        "footprint exact".to_string()
    });
    rules.join(", ")
}

/// What comparing the scenarios against their baselines found.
#[derive(Default)]
struct Compared {
    /// The scenarios that regressed on a compared number.
    regressed: Vec<&'static str>,
    /// How many scenarios were compared on instructions: the run counted them and the
    /// baseline holds a count.
    on_instructions: usize,
}

/// Print the scenarios against their baselines and return what the comparison found,
/// saving the new numbers when asked. Each of the two files stands alone: a run that
/// finds one missing compares against the other and writes the missing one, and
/// reports no regression on what it had nothing to compare with. The instruction file
/// is written only by a run that counted, so a run the kernel refuses leaves it as it
/// is.
fn gate_samples(
    samples: &[Sample],
    save: bool,
    baseline_path: &str,
    instructions_path: &str,
) -> Result<Compared> {
    let counted = samples.iter().any(|s| s.instructions.is_some());
    let baseline = load_baseline(baseline_path)?;
    let instructions = read_counts(instructions_path, "instruction")?;
    let (no_baseline, no_instructions) = (HashMap::new(), HashMap::new());
    let (table, compared) = render_table(
        samples,
        baseline.as_ref().unwrap_or(&no_baseline),
        instructions.as_ref().unwrap_or(&no_instructions),
        alloc::ENABLED,
    );
    print!("{table}");
    if save {
        save_baseline(baseline_path, samples)?;
        if counted {
            write_instructions(instructions_path, samples)?;
        } else {
            println!("\nInstructions were not counted, so {instructions_path} was not written.");
        }
        return Ok(Compared::default());
    }
    if baseline.is_none() {
        save_baseline(baseline_path, samples)?;
        println!("\nNo baseline existed; wrote {baseline_path}. Commit it to compare future runs.");
    }
    if instructions.is_none() && counted {
        write_instructions(instructions_path, samples)?;
        println!("\nNo instruction baseline existed; wrote {instructions_path}.");
    }
    Ok(compared)
}

/// Write the samples as the new baseline. Refused unless this run counted allocations:
/// the baseline would have no counts to compare against, and every later run would
/// leave allocations ungated.
fn save_baseline(path: &str, samples: &[Sample]) -> Result<()> {
    if !alloc::ENABLED {
        return Err(Error::msg(format!(
            "refusing to write {path} without allocation counts; \
             build with --features perf-alloc (`make perf-save` does)"
        )));
    }
    write_samples(path, samples)
}

/// Measure every gate scenario. Each drives a persistent, pre-warmed grid so
/// the numbers are steady state, not first-touch: the parse and print scenarios
/// then allocate nothing, which the allocation column records and gates.
fn measure() -> Result<Vec<Sample>> {
    let ascii = corpus("ascii", CHUNK)?;
    let unicode = corpus("unicode", CHUNK)?;
    let escape = corpus("escape_heavy", CHUNK)?;

    // A screenful of ASCII preceded by a home, so it overwrites in place without
    // scrolling: isolates the cell-write cost.
    let mut print_chunk = b"\x1b[H".to_vec();
    print_chunk.resize(3 + BENCH_COLS * BENCH_ROWS, b'x');
    // Short lines that force one scroll each: isolates the scroll cost.
    let scroll_chunk = b"line\n".repeat(512);
    // The same scroll on rows that are actually full. `scroll_chunk` writes four columns
    // of a hundred and twenty, so its rows are 3.3% occupied and any cost that scales
    // with how much of a row holds text is nearly invisible to it — a retiring row that
    // must be copied is exactly such a cost. Full lines also pay a screenful of cell
    // writes per scroll, so this is a mixture rather than a pure scroll probe;
    // `grid_print` beside it separates the write cost back out when the two disagree.
    let scroll_dense_chunk = repeated_lines("x", BENCH_COLS, 128);
    // Combining-mark and emoji scroll once the ring is full: the grid's combining side
    // table is the one warmed text path that used to allocate per marked cell. The lines
    // are fixed-shape, so after the warm-up cycles the ring each row's flattened table
    // settles to one capacity and a further identical line reallocates nothing, which is
    // what holds these at zero. The varied `combining` and `emoji` streams exercise the
    // capacity high-water instead.
    let combining_chunk = repeated_lines("a\u{0301}\u{0302}", 40, 24);
    let emoji_chunk = repeated_lines("🇳🇴", 40, 24);
    // A shell marking a prompt (`OSC 133;A`) on every line. Warmed past the number of marks
    // the grid remembers, so every mark here evicts old ones.
    let prompt_chunk = b"\x1b]133;A\x07\r\n".repeat(CHUNK / 10);
    // A Zalgo row: each cell's base followed by more marks than a cell keeps, overwritten
    // in place so the row stays at the cap, about 3,840 marks.
    let mut zalgo_chunk = b"\x1b[H".to_vec();
    let zalgo_cell: String = std::iter::once('a')
        .chain((0..40).filter_map(|i| char::from_u32(0x0300 + i)))
        .collect();
    zalgo_chunk.extend_from_slice(zalgo_cell.repeat(BENCH_COLS).as_bytes());
    // Newlines on a coloured background that walk down from the home row and never reach
    // the bottom margin, so none of them scrolls.
    let mut newline_bg_unit = b"\x1b[44m\x1b[H".to_vec();
    newline_bg_unit.resize(newline_bg_unit.len() + BENCH_ROWS - 1, b'\n');
    let newline_bg_chunk = newline_bg_unit.repeat(CHUNK / newline_bg_unit.len());

    let mut samples = vec![
        stream_scenario("parse_ascii", &ascii, 128),
        stream_scenario("parse_utf8", &unicode, 128),
        stream_scenario("parse_escape", &escape, 128),
        stream_scenario("grid_print", &print_chunk, 512),
        stream_scenario("grid_scroll", &scroll_chunk, 256),
        stream_scenario("grid_scroll_dense", &scroll_dense_chunk, 128),
        stream_scenario("grid_combining", &combining_chunk, 128),
        stream_scenario("grid_emoji", &emoji_chunk, 128),
        stream_scenario("grid_prompts", &prompt_chunk, 128),
        stream_scenario("grid_zalgo", &zalgo_chunk, 8),
        stream_scenario("grid_newline_bg", &newline_bg_chunk, 128),
        sweep_scenario("grid_style_sweep", |n| {
            let [_, r, g, b] = n.to_be_bytes();
            format!("\x1b[38;2;{r};{g};{b}mx")
        }),
        sweep_scenario("grid_link_sweep", |n| {
            format!("\x1b]8;;https://example.com/{n:06}\x1b\\x")
        }),
        frame_tabbar_scenario()?,
        frame_damage_scenario(),
        frame_damage_scroll_scenario(),
        frame_text_unicode_scenario()?,
        grid_reflow_scenario()?,
        link_preview_scenario()?,
    ];
    for fixture in link_fixtures() {
        samples.push(link_scenario(&fixture)?);
    }
    Ok(samples)
}

/// The display row each hyperlink scenario prints its line on.
const LINK_ROW: usize = 40;

/// A signed download URL, long enough to wrap across three rows of [`BENCH_COLS`].
const LINK_LONG_URL: &str = "https://example.com/releases/download/v0.3.0/\
    bnkterm-v0.3.0-x86_64-unknown-linux-gnu.tar.gz?X-Amz-Algorithm=AWS4-HMAC-SHA256\
    &X-Amz-Credential=EXAMPLE%2F20261010%2Fus-east-1%2Fs3%2Faws4_request\
    &X-Amz-Date=20261010T120000Z&X-Amz-Expires=300&X-Amz-SignedHeaders=host\
    &X-Amz-Signature=5f2b8c0e9a7d4e31b6c8f0a2d4e6b8c0e2f4a6b8d0c2e4f6a8b0c2d4e6f8a0b2";

/// One hyperlink lookup: the line printed at [`LINK_ROW`], the display cell the pointer
/// rests on, and what [`Screen::link_at`] must find there.
struct LinkFixture {
    name: &'static str,
    line: String,
    pointer: (usize, usize),
    url: &'static str,
    /// Whether the pointer's cell is inside an OSC 8 anchor rather than plain text.
    anchored: bool,
    verdict: Verdict,
    /// Display rows the found link spans.
    rows: usize,
    /// Timed lookups per round, sized so each round times about a millisecond.
    iters: u64,
}

/// One fixture per path through [`Screen::link_at`]: a bare URL the text scan finds, an
/// OSC 8 anchor read off its cells, a bare URL soft-wrapped across three rows, and a
/// refused anchor.
fn link_fixtures() -> [LinkFixture; 4] {
    const URL: &str = "https://example.com/docs/terminal/hyperlinks.html";
    const EDITOR: &str = "vscode://file/home/user/src/bnkterm/src/grid/view.rs:533:12";
    [
        LinkFixture {
            name: "link_bare",
            line: format!("  docs: see {URL} for the details"),
            pointer: (LINK_ROW, 30),
            url: URL,
            anchored: false,
            verdict: Verdict::Open,
            rows: 1,
            iters: 2048,
        },
        LinkFixture {
            name: "link_anchor",
            // Labelled with its own target, so the text under the anchor is a URL too.
            line: format!("  docs: see \x1b]8;;{URL}\x1b\\{URL}\x1b]8;;\x1b\\ for the details"),
            pointer: (LINK_ROW, 30),
            url: URL,
            anchored: true,
            verdict: Verdict::Open,
            rows: 1,
            iters: 8192,
        },
        LinkFixture {
            name: "link_wrapped",
            line: format!("  download: {LINK_LONG_URL}"),
            pointer: (LINK_ROW + 1, 60),
            url: LINK_LONG_URL,
            anchored: false,
            verdict: Verdict::Open,
            rows: 3,
            iters: 512,
        },
        LinkFixture {
            name: "link_refused",
            // An editor link, as `rg --hyperlink-format vscode` prints one.
            line: format!(
                "  \x1b]8;;{EDITOR}\x1b\\src/grid/view.rs:533:12\x1b]8;;\x1b\\: pub fn link_at("
            ),
            pointer: (LINK_ROW, 10),
            url: EDITOR,
            anchored: true,
            verdict: Verdict::Refused(Refusal::Scheme),
            rows: 1,
            iters: 8192,
        },
    ]
}

/// A grid holding `fixture`'s line at [`LINK_ROW`] and nothing else, since a lookup reads
/// only the logical line under the pointer.
fn link_screen(fixture: &LinkFixture) -> Screen {
    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let bytes = format!("\x1b[{};1H{}", LINK_ROW + 1, fixture.line);
    Parser::new().advance_bytes(&mut screen, bytes.as_bytes());
    screen
}

/// Look up the link under a resting pointer, which the window does on every cell the
/// pointer enters and after every output turn while it is parked over the grid. A warmed
/// probe reuses its buffers, so the lookup allocates nothing.
///
/// A fixture whose lookup misses its link, or finds it by the other path, is an error
/// rather than a sample, since it would time something else and read as a speedup.
fn link_scenario(fixture: &LinkFixture) -> Result<Sample> {
    let screen = link_screen(fixture);
    let mut probe = LinkProbe::default();
    let (row, col) = fixture.pointer;
    let anchored = screen.cell(row, col).link != LinkId::NONE;
    let rows = screen
        .link_at(row, col, &mut probe)
        .map(|((first, _), (last, _))| last - first + 1);
    if anchored != fixture.anchored
        || probe.url() != fixture.url
        || probe.verdict() != Some(fixture.verdict)
        || rows != Some(fixture.rows)
    {
        return Err(Error::msg(format!(
            "{}: expected {:?} ({:?}) over {} rows (anchored: {}), found {:?} ({:?}) over {rows:?} (anchored: {anchored})",
            fixture.name,
            fixture.url,
            fixture.verdict,
            fixture.rows,
            fixture.anchored,
            probe.url(),
            probe.verdict(),
        )));
    }
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, fixture.iters, || {
        screen.link_at(row, col, &mut probe)
    });
    Ok(Sample {
        name: fixture.name,
        ns,
        allocs,
        instructions,
    })
}

/// Ctrl held over a refused link: write its preview line, as a hover onto it does, then
/// build the 80x24 frame that shows it, with its hidden character escaped and the line
/// cut to the grid, through the window's pooled display-list path. Warm, it allocates
/// nothing: the line goes into a reused buffer and the frame's strings are recycled.
fn link_preview_scenario() -> Result<Sample> {
    use crate::term_render::{CellSpan, LinkHover};

    const COLS: usize = 80;
    const ROWS: usize = 24;
    let url = LINK_LONG_URL.replacen("download", "down\u{200B}load", 1);
    let mut screen = Screen::new(COLS, ROWS);
    Parser::new().advance_bytes(&mut screen, format!("\x1b[3Hsee {url} here").as_bytes());
    let mut probe = LinkProbe::default();
    let verdict = Verdict::Refused(Refusal::Hidden);
    let span = screen.link_at(2, 10, &mut probe);
    let Some((start, end)) =
        span.filter(|_| probe.url() == url && probe.verdict() == Some(verdict))
    else {
        return Err(Error::msg(format!(
            "link_preview: expected the long URL refused as hidden, found {:?} ({:?})",
            probe.url(),
            probe.verdict()
        )));
    };
    let hover = LinkHover {
        span: CellSpan { start, end },
        link: probe.anchor(),
        verdict,
    };

    let theme = Theme::default();
    let surface = (COLS as i32 * METRICS.w, ROWS as i32 * METRICS.h);
    let room = crate::term_render::preview_room(COLS, METRICS);
    let mut line = String::new();
    let mut lists = DisplayListPool::default();
    let mut build = || {
        crate::link_preview::write(&mut line, &url, verdict, room);
        let len = {
            let (out, strings) = lists.begin();
            build_display_list_into(
                out,
                strings,
                &FrameInputs {
                    hover: Some(hover),
                    preview: Some(&line),
                    ..plain_frame(&screen, &theme, METRICS, surface)
                },
            );
            out.len()
        };
        lists.commit();
        len
    };
    for _ in 0..4 {
        black_box(build());
    }
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 512, &mut build);
    Ok(Sample {
        name: "link_preview",
        ns,
        allocs,
        instructions,
    })
}

/// One column of an interactive width drag against a full scrollback ring: the grid
/// rewrap ([`Screen::resize`]) the window runs for every painted frame while a resize
/// handle is moving.
///
/// Every other scenario holds the width fixed, and this is the one grid operation whose
/// work is the whole ring rather than the screen: unwrapping and re-laying-out ten
/// thousand rows per configure. The allocation column carries the gate here. A row whose
/// text already fits the new width is handed over untouched, so a warmed drag step
/// allocates a handful of times in total, and a change that goes back to rebuilding rows
/// shows thousands before the timing moves.
///
/// One column, not ten: that is the step a drag delivers, and the shortcut it measures is
/// the one a wide swing cannot take.
fn grid_reflow_scenario() -> Result<Sample> {
    let chunk = corpus("ascii", CHUNK)?;
    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let mut parser = Parser::new();
    warm(&mut parser, &mut screen, &chunk);
    // Alternate between two adjacent widths so every timed op is a real reflow (a resize
    // to the width already in force returns without doing anything).
    let mut wide = false;
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 64, || {
        wide = !wide;
        screen.resize(BENCH_COLS - usize::from(wide), BENCH_ROWS);
        screen.cursor() // an observable result, so the work is not elided
    });
    Ok(Sample {
        name: "grid_reflow",
        ns,
        allocs,
        instructions,
    })
}

/// Diff two display lists differing by a handful of recolored fills, the small
/// changed-frame case the live loop runs every painted frame, through the pooled
/// reused rectangle buffer. Guards the invariant behind the render bench's zero: a warmed
/// damage diff reuses its rectangle buffer and allocates nothing.
fn frame_damage_scenario() -> Sample {
    use crate::render::display::DrawCmd;

    const CELL: i32 = 8;
    let (w, h) = (BENCH_COLS as i32 * CELL, BENCH_ROWS as i32 * 16);
    // One small fill per row, scattered across the width; the next frame recolors a
    // few, so the diff yields a few small rectangles (well under the full-surface
    // collapse threshold) rather than one big region.
    let old: Vec<DrawCmd> = (0..BENCH_ROWS as i32)
        .map(|r| DrawCmd::Fill {
            rect: Rect {
                x: (r % 40) * CELL,
                y: r * 16,
                w: CELL,
                h: 16,
            },
            color: 0x0011_1111,
        })
        .collect();
    let mut new = old.clone();
    for cmd in new.iter_mut().step_by(20) {
        if let DrawCmd::Fill { color, .. } = cmd {
            *color = 0x0022_2222;
        }
    }

    let mut scratch = Vec::new();
    let mut diff = || {
        damage_into(&old, &new, w, h, &mut scratch);
        scratch.len()
    };
    for _ in 0..4 {
        black_box(diff());
    }
    // A far larger inner count than the other scenarios, because the op is an order of
    // magnitude smaller (~200 ns against 4.5 us for the next smallest). At 512 iterations
    // a round timed a 0.1 ms window, too short to be reproducible; this puts it on the
    // same ~1.5 ms footing as the rest. The time is per op and the allocation count
    // does not depend on the inner count, so the baseline stays comparable either way.
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 8192, &mut diff);
    Sample {
        name: "frame_damage",
        ns,
        allocs,
        instructions,
    }
}

/// Diff two frames of a full-screen colour scroll: every cell in its own truecolour, as
/// `lolcat` paints, and the second frame one line further on. Each cell is its own run
/// and every run moves, so the diff hands the merge two overlapping rectangles per cell,
/// about 19k, which must still collapse to one full-surface repaint cheaply.
fn frame_damage_scroll_scenario() -> Sample {
    use crate::render::display::DisplayList;

    let surface = (BENCH_COLS as i32 * METRICS.w, BENCH_ROWS as i32 * METRICS.h);
    let theme = Theme::default();
    let frame = |screen: &Screen| {
        let mut out = DisplayList::new();
        build_display_list_into(
            &mut out,
            &mut Vec::new(),
            &plain_frame(screen, &theme, METRICS, surface),
        );
        out
    };
    // No cell shares its colour with its neighbours or the cells above and below it.
    let rainbow = |first: usize, lines: usize| {
        let mut out = Vec::new();
        for n in first..first + lines {
            for c in 0..BENCH_COLS {
                let (r, g, b) = ((n * 8 + c * 4) % 256, (n * 4 + c * 8) % 256, (c * 2) % 256);
                out.extend_from_slice(format!("\x1b[38;2;{r};{g};{b}m#").as_bytes());
            }
            out.extend_from_slice(b"\x1b[0m\r\n");
        }
        out
    };

    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let mut parser = Parser::new();
    parser.advance_bytes(&mut screen, &rainbow(0, BENCH_ROWS));
    let old = frame(&screen);
    parser.advance_bytes(&mut screen, &rainbow(BENCH_ROWS, 1));
    let new = frame(&screen);

    let mut scratch = Vec::new();
    let mut diff = || {
        damage_into(&old, &new, surface.0, surface.1, &mut scratch);
        scratch.len()
    };
    for _ in 0..4 {
        black_box(diff());
    }
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 32, &mut diff);
    Sample {
        name: "frame_damage_scroll",
        ns,
        allocs,
        instructions,
    }
}

/// A fixed-shape stream: `lines` identical rows, each `cells` copies of `cell`
/// followed by a newline. Every row needs the same combining capacity, so a warmed
/// feed against a cycled ring reallocates nothing, unlike the varied lab streams.
fn repeated_lines(cell: &str, cells: usize, lines: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((cell.len() * cells + 1) * lines);
    for _ in 0..lines {
        for _ in 0..cells {
            out.extend_from_slice(cell.as_bytes());
        }
        out.push(b'\n');
    }
    out
}

/// Build a populated 80x24 grid plus a four-tab bar through the window's pooled
/// display-list path. This guards both CPU cost and the stronger invariant: once
/// both list buffers and their strings are warm, one complete frame allocates
/// nothing.
fn frame_tabbar_scenario() -> Result<Sample> {
    use crate::config::TabBarConfig;
    use crate::tab_bar::{self, BarGeom, TabLabel};

    const COLS: usize = 80;
    const ROWS: usize = 24;

    let mut screen = Screen::new(COLS, ROWS);
    let mut parser = Parser::new();
    let mut content = b"\x1b[H".to_vec();
    for row in 0..ROWS {
        let line = format!("row {row:02} populated terminal text\r\n");
        content.extend_from_slice(line.as_bytes());
    }
    parser.advance_bytes(&mut screen, &content);

    let theme = Theme::default();
    let cfg = TabBarConfig::default();
    let surface = (COLS as i32 * METRICS.w, (ROWS as i32 + 1) * METRICS.h);
    let slots = tab_bar::layout(
        COLS,
        &[
            TabLabel {
                title: "edit",
                active: true,
                marker: None,
                remote: false,
            },
            TabLabel {
                title: "make",
                active: false,
                marker: None,
                remote: false,
            },
            TabLabel {
                title: "logs",
                active: false,
                marker: None,
                remote: false,
            },
            TabLabel {
                title: "term",
                active: false,
                marker: None,
                remote: false,
            },
        ],
        &cfg,
    );
    // The labels are the proportional interface font, so painting the bar needs the
    // fonts to measure advances. Load them once (outside the measured loop); a bar
    // repaint itself allocates nothing.
    let fonts = crate::platform::freetype::Fonts::new(&[METRICS.size])
        .map_err(|e| Error::msg(format!("frame_tabbar needs the default fonts: {e}")))?;
    let bar = BarGeom {
        metrics: METRICS,
        label: METRICS,
        surface_width: surface.0,
        pad: 0,
        y: ROWS as i32 * METRICS.h,
        h: METRICS.h,
    };
    let mut lists = DisplayListPool::default();
    let mut build = || {
        let len = {
            let (out, strings) = lists.begin();
            build_display_list_into(
                out,
                strings,
                &FrameInputs {
                    origin: (0, METRICS.h),
                    ..plain_frame(&screen, &theme, METRICS, surface)
                },
            );
            tab_bar::fill_bar(out, strings, &slots, &bar, &cfg, &fonts, None);
            out.len()
        };
        lists.commit();
        len
    };

    // Warm both alternating buffers and all recycled run strings before best_of's
    // own warm/allocation samples.
    for _ in 0..4 {
        black_box(build());
    }
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 512, &mut build);
    Ok(Sample {
        name: "frame_tabbar",
        ns,
        allocs,
        instructions,
    })
}

/// The vertices for a screen of non-ASCII text: box drawing as `tree` prints it beside
/// accented prose, on every row, so every run takes the segmented path. The display list
/// is built once; only the vertex build is timed.
fn frame_text_unicode_scenario() -> Result<Sample> {
    let fonts = Fonts::new(&[RENDER_FONT_PX])
        .map_err(|e| Error::msg(format!("frame_text_unicode needs the default fonts: {e}")))?;
    let metrics = CellMetrics::from_fonts(&fonts, RENDER_FONT_PX);
    let theme = Theme::default();
    let surface = (metrics.w * BENCH_COLS as i32, metrics.h * BENCH_ROWS as i32);

    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let mut parser = Parser::new();
    let line: String = "├── café/naïve_résumé.txt │ Ærøskøbing, Größe, façade "
        .chars()
        .cycle()
        .take(BENCH_COLS)
        .collect();
    for row in 1..=BENCH_ROWS {
        parser.advance_bytes(&mut screen, format!("\x1b[{row};1H{line}").as_bytes());
    }

    let mut lists = DisplayListPool::default();
    {
        let (out, strings) = lists.begin();
        build_display_list_into(
            out,
            strings,
            &plain_frame(&screen, &theme, metrics, surface),
        );
    }
    let list = lists.back();
    let mut cache = GlyphCache::default();
    let mut frame = FrameData::default();
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 16, || {
        build_frame_into(&fonts, list, &mut cache, TextGamma::default(), &mut frame);
        frame.vertices.len()
    });
    Ok(Sample {
        name: "frame_text_unicode",
        ns,
        allocs,
        instructions,
    })
}

/// Measure feeding `chunk` into a warmed grid. Warmup fills the scrollback ring
/// so a steady scroll recycles row storage (allocating nothing), then reaches a
/// stable state for this chunk; all of it is untimed.
fn stream_scenario(name: &'static str, chunk: &[u8], iters: u64) -> Sample {
    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let mut parser = Parser::new();
    warm(&mut parser, &mut screen, chunk);
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, iters, || {
        parser.advance_bytes(&mut screen, chunk);
        screen.cursor() // an observable result, so the work is not elided
    });
    Sample {
        name,
        ns,
        allocs,
        instructions,
    }
}

/// Lines one op of a sweep scenario prints, each a full row of new entries. The
/// COUNTED_OPS together print most of a table's worth, so they count several sweeps.
const SWEEP_LINES: usize = 8;

/// Print cells that each carry an entry of their own into a full intern table, with a full
/// scrollback behind it. The caller gives the bytes of cell n, which name a rendition or a
/// link no other n names. Every entry printed is live in history, so the table never
/// empties on its own, and a sweep walks the whole ring to make room.
///
/// The ops cycle through twice as many entries as a table holds, so an entry has left the
/// table by the time it comes around again. The counted ops start half a cycle in, past the
/// entries a table that never let go of its first ones would still hold.
fn sweep_scenario(name: &'static str, entry: impl Fn(u32) -> String) -> Sample {
    let per_op = BENCH_COLS * SWEEP_LINES;
    let ops = (2 * usize::from(u16::MAX)).div_ceil(per_op);
    let mut next = 0u32;
    let chunks: Vec<Vec<u8>> = (0..ops)
        .map(|_| {
            let mut chunk = Vec::new();
            for _ in 0..SWEEP_LINES {
                for _ in 0..BENCH_COLS {
                    chunk.extend_from_slice(entry(next).as_bytes());
                    next += 1;
                }
                chunk.extend_from_slice(b"\r\n");
            }
            chunk
        })
        .collect();

    let mut screen = Screen::new(BENCH_COLS, BENCH_ROWS);
    let mut parser = Parser::new();
    parser.advance_bytes(&mut screen, &b"\n".repeat(crate::grid::DEFAULT_SCROLLBACK));
    let mut stream = chunks.iter().cycle();
    for chunk in stream.by_ref().take(ops + ops / 2) {
        parser.advance_bytes(&mut screen, chunk);
    }
    let (ns, allocs, instructions) = best_of(GATE_ROUNDS, 64, || {
        if let Some(chunk) = stream.next() {
            parser.advance_bytes(&mut screen, chunk);
        }
        screen.cursor() // an observable result, so the work is not elided
    });
    Sample {
        name,
        ns,
        allocs,
        instructions,
    }
}

/// Drive the grid to steady state before timing: enough newlines to fill the
/// scrollback ring (so later scrolls recycle rather than grow), then enough chunk
/// feeds to cycle the whole ring with the chunk's own content.
///
/// The second pass matters for the combining/emoji chunks: a row's combining side
/// table grows the first time that row ever holds a mark, and `Row::reset` then
/// retains the capacity, so only a full pass over the ring reaches the true steady
/// state where a recycled row reallocates nothing. Sixteen feeds touch a fraction
/// of the ring and leave that first-touch growth leaking into the timed op.
fn warm(parser: &mut Parser, screen: &mut Screen, chunk: &[u8]) {
    let newlines = [b'\n'; 256];
    for _ in 0..128 {
        parser.advance_bytes(screen, &newlines); // ~32k newlines > scrollback cap
    }
    // Feed the chunk until it has scrolled past the ring several times over, plus a
    // few to settle. One pass leaves the rows recycled right at the wrap boundary
    // untouched, so a few first-touch growths leak into the timed op; three passes
    // clear that margin cheaply. A chunk that does not scroll (a homed screenful)
    // overwrites in place, so `checked_div` yields `None` and the plain 16 feeds
    // already reach its steady state.
    let lines = chunk.iter().filter(|&&b| b == b'\n').count();
    let feeds = match (3 * crate::grid::DEFAULT_SCROLLBACK).checked_div(lines) {
        Some(passes) => passes + 16,
        None => 16,
    };
    for _ in 0..feeds {
        parser.advance_bytes(screen, chunk);
    }
}

/// The operations each scenario's allocation count covers. Separate from the timing's
/// `rounds * inner`, so retuning a scenario's timing never moves its count. Even, so a
/// scenario that alternates two steps (`grid_reflow`) counts both alike, and long enough
/// that growth amortised over many ops, such as a buffer doubling now and then, shows.
const COUNTED_OPS: u64 = 64;

/// The best (minimum) ns per op over `rounds`, each timing `inner` ops, plus the
/// allocations [`COUNTED_OPS`] ops make in total and the instructions each takes on
/// average. The minimum is the least-noisy
/// estimator for a microbenchmark. The count is a total because a per-op average would
/// round an occasional allocation down to zero. It comes from an untimed pass after one
/// warm op, and the counter is per thread (see [`alloc`]), so a parallel sibling never
/// bleeds into it. Under `perf-alloc` the timed rounds still pay the counter on every
/// allocation they make, so an allocating scenario times a little slower there than in a
/// plain build. `black_box` stops the optimizer eliding the work.
fn best_of<T>(rounds: u32, inner: u64, mut f: impl FnMut() -> T) -> (u64, u64, Option<u64>) {
    black_box(f());
    let mut counter = Counter::open();
    alloc::reset();
    let start = counter.as_mut().and_then(Counter::read);
    for _ in 0..COUNTED_OPS {
        black_box(f());
    }
    let end = counter.as_mut().and_then(Counter::read);
    let allocs = alloc::snapshot().allocs;
    let instructions = start
        .zip(end)
        .map(|(start, end)| end.saturating_sub(start) / COUNTED_OPS);

    let mut best = u64::MAX;
    for _ in 0..rounds.max(1) {
        let start = Instant::now();
        for _ in 0..inner.max(1) {
            black_box(f());
        }
        best = best.min((start.elapsed().as_nanos() as u64) / inner.max(1));
    }
    (best, allocs, instructions)
}

/// How a measured number compares to its baseline; the one classification behind
/// the columns and the gate, so they agree by construction.
#[derive(Clone, Copy)]
enum Delta {
    Regressed,
    Improved,
    Flat,
}

impl Delta {
    /// A number that gates at a ratio: only a move of that ratio either way counts.
    fn of_ratio(current: u64, base: u64, ratio: f64) -> Delta {
        if current as f64 >= base.max(1) as f64 * ratio {
            Delta::Regressed
        } else if base as f64 / current.max(1) as f64 >= ratio {
            Delta::Improved
        } else {
            Delta::Flat
        }
    }

    /// A count: exact and the same on every run, so any change counts.
    fn of_count(current: u64, base: u64) -> Delta {
        match current.cmp(&base) {
            Ordering::Greater => Delta::Regressed,
            Ordering::Less => Delta::Improved,
            Ordering::Equal => Delta::Flat,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Delta::Regressed => "REGRESSION",
            Delta::Improved => "improved",
            Delta::Flat => "",
        }
    }

    fn regressed(self) -> bool {
        matches!(self, Delta::Regressed)
    }
}

/// One compared column of a scenario: how the number moved, and the text of its Δ cell.
struct Change {
    delta: Delta,
    text: String,
}

impl Change {
    /// A number that gates at a ratio: the signed percentage to the given decimals, then
    /// the label when it moved by the ratio.
    fn at_ratio(current: u64, base: u64, ratio: f64, decimals: usize) -> Change {
        let delta = Delta::of_ratio(current, base, ratio);
        let pct = ratio_pct(current, base);
        let text = match delta {
            Delta::Flat => format!("{pct:+.decimals$}%"),
            Delta::Regressed | Delta::Improved => {
                format!("{pct:+.decimals$}% {}", delta.label())
            }
        };
        Change { delta, text }
    }

    /// An exact count: the signed difference, since a percentage of a zero baseline says
    /// nothing, then the label. Blank when the count held.
    fn of_count(current: u64, base: u64) -> Change {
        let delta = Delta::of_count(current, base);
        let diff = current.abs_diff(base);
        let text = match delta {
            Delta::Regressed => format!("+{diff} {}", delta.label()),
            Delta::Improved => format!("-{diff} {}", delta.label()),
            Delta::Flat => String::new(),
        };
        Change { delta, text }
    }
}

/// The current-vs-baseline table, and what the comparison found. Time is always
/// compared. Allocations are compared only when counted says this run measured them, and
/// instructions only where the run counted them and their baseline holds the scenario,
/// so an unmeasured number never reads as an improvement to zero.
fn render_table(
    samples: &[Sample],
    baseline: &HashMap<String, Base>,
    instructions: &HashMap<String, u64>,
    counted: bool,
) -> (String, Compared) {
    let mut sorted: Vec<&Sample> = samples.iter().collect();
    sorted.sort_by_key(|s| s.name);
    let allocs = format!("allocs/{COUNTED_OPS}");
    let mut table = String::new();
    let _ = writeln!(
        table,
        "\n{:<20} {:>9} {:>9} {:>17}   {:>9} {:>6} {:>14}   {:>10} {:>10} {:>17}",
        "metric", "ns/op", "base", "Δ", allocs, "base", "Δ", "instr/op", "base", "Δ"
    );
    let mut compared = Compared::default();
    for s in sorted {
        let base = baseline.get(s.name);

        let time = base.map(|b| Change::at_ratio(s.ns, b.ns, TIME_RATIO, 1));
        let ns_base = base.map_or("(new)".to_string(), |b| b.ns.to_string());

        let alloc_change = base
            .filter(|_| counted)
            .map(|b| Change::of_count(s.allocs, b.allocs));
        let (alloc_cur, alloc_base) = if counted {
            (
                s.allocs.to_string(),
                base.map_or(String::new(), |b| b.allocs.to_string()),
            )
        } else {
            ("-".to_string(), "-".to_string())
        };

        let instr_base = instructions.get(s.name).copied();
        let instr_change = s
            .instructions
            .zip(instr_base)
            .map(|(current, base)| Change::at_ratio(current, base, INSTRUCTION_RATIO, 2));
        compared.on_instructions += usize::from(instr_change.is_some());

        let changes = [time, alloc_change, instr_change];
        if changes.iter().flatten().any(|c| c.delta.regressed()) {
            compared.regressed.push(s.name);
        }
        let [time, alloc_change, instr_change] =
            changes.map(|change| change.map_or(String::new(), |c| c.text));
        let row = format!(
            "{:<20} {:>9} {:>9} {:>17}   {:>9} {:>6} {:>14}   {:>10} {:>10} {:>17}",
            s.name,
            s.ns,
            ns_base,
            time,
            alloc_cur,
            alloc_base,
            alloc_change,
            s.instructions.map_or("-".to_string(), |n| n.to_string()),
            match (instr_base, s.instructions) {
                (Some(base), _) => base.to_string(),
                (None, Some(_)) => "(new)".to_string(),
                (None, None) => String::new(),
            },
            instr_change,
        );
        let _ = writeln!(table, "{}", row.trim_end());
    }
    (table, compared)
}

/// The instruction baseline for these samples, sorted by name for a stable diff. A
/// scenario the run could not count has no line.
fn render_instructions(samples: &[Sample]) -> String {
    let mut counts: Vec<(&str, u64)> = samples
        .iter()
        .filter_map(|s| Some((s.name, s.instructions?)))
        .collect();
    counts.sort_unstable();
    let mut text = String::from(
        "# bnkterm perf instructions: name, user-space instructions per op (lower is better)\n",
    );
    for (name, count) in counts {
        let _ = writeln!(text, "{name}\t{count}");
    }
    text
}

fn write_instructions(path: &str, samples: &[Sample]) -> Result<()> {
    ensure_parent(path)?;
    std::fs::write(path, render_instructions(samples))
        .map_err(|e| Error::msg(format!("write {path}: {e}")))
}

/// Write samples to `path`, sorted by name for a stable diff. The allocation
/// column is written only when this run measured it, so a non-`perf-alloc` run
/// never records zeros a later comparison would misread.
fn write_samples(path: &str, samples: &[Sample]) -> Result<()> {
    ensure_parent(path)?;
    let mut sorted: Vec<&Sample> = samples.iter().collect();
    sorted.sort_by_key(|s| s.name);
    let mut text = format!(
        "# bnkterm perf results: name, ns/op, allocations over {COUNTED_OPS} ops (lower is better)\n"
    );
    for s in sorted {
        if alloc::ENABLED {
            let _ = writeln!(text, "{}\t{}\t{}", s.name, s.ns, s.allocs);
        } else {
            let _ = writeln!(text, "{}\t{}", s.name, s.ns);
        }
    }
    std::fs::write(path, text).map_err(|e| Error::msg(format!("write {path}: {e}")))
}

/// Load a baseline into a name -> entry map, or `None` if it does not exist.
fn load_baseline(path: &str) -> Result<Option<HashMap<String, Base>>> {
    read_if_present(path)?
        .map(|text| parse_baseline(&text))
        .transpose()
}

/// Parse `name<ws>ns<ws>allocs`. Every entry needs its allocation count: a baseline
/// without one would leave allocations ungated, so it is malformed rather than read as
/// unmeasured.
fn parse_baseline(text: &str) -> Result<HashMap<String, Base>> {
    Ok(parse_rows::<2>(text, "perf")?
        .into_iter()
        .map(|(name, [ns, allocs])| (name, Base { ns, allocs }))
        .collect())
}

#[cfg(test)]
mod tests {
    use crate::dev::perf::gate::*;
    use crate::dev::perf::parse_counts;

    #[test]
    fn allocations_gate_at_equality_and_instructions_and_time_at_their_ratios() {
        let baseline = parse_baseline(
            "first_alloc\t100\t0\none_more\t100\t71\none_fewer\t100\t71\n\
             moved_in_the_binary\t100\t0\nslow\t100\t0\ncount_jitter\t100\t0\n\
             more_work\t100\t0\nno_count_saved\t100\t0\nnot_counted\t100\t0\n",
        )
        .unwrap();
        let instructions = parse_counts(
            "first_alloc\t1000\none_more\t1000\none_fewer\t1000\n\
             moved_in_the_binary\t1000\nslow\t1000\ncount_jitter\t1000\n\
             more_work\t1000\nnot_counted\t1000\n",
            "instruction",
        )
        .unwrap();
        let samples = [
            ("first_alloc", 100, 1, Some(1000)),
            ("one_more", 100, 72, Some(1000)),
            ("one_fewer", 100, 70, Some(1000)),
            ("moved_in_the_binary", 124, 0, Some(1000)),
            ("slow", 126, 0, Some(1000)),
            ("count_jitter", 100, 0, Some(1029)),
            ("more_work", 100, 0, Some(1031)),
            ("no_count_saved", 100, 0, Some(5000)),
            ("not_counted", 100, 0, None),
        ]
        .map(|(name, ns, allocs, instructions)| Sample {
            name,
            ns,
            allocs,
            instructions,
        });
        let (table, compared) = render_table(&samples, &baseline, &instructions, true);
        assert_eq!(
            compared.regressed,
            ["first_alloc", "more_work", "one_more", "slow"]
        );
        // A count on one side only is compared with nothing: it is neither counted as
        // compared nor shown as a move.
        assert_eq!(compared.on_instructions, 7);
        let row = |name: &str| table.lines().find(|l| l.starts_with(name)).unwrap();
        for uncompared in ["no_count_saved", "not_counted"] {
            let moves = row(uncompared).matches('%').count();
            assert_eq!(moves, 1, "only the time of {uncompared} moved");
        }
        let cells = |name: &str| {
            row(name)
                .split_whitespace()
                .rev()
                .take(2)
                .collect::<Vec<_>>()
        };
        assert_eq!(cells("no_count_saved"), ["(new)", "5000"]);
        assert_eq!(cells("not_counted"), ["1000", "-"]);
    }

    #[test]
    fn the_closing_line_names_instructions_only_when_some_were_compared() {
        assert!(rules_held(3).starts_with("instructions within 3%, time within 25%"));
        assert!(rules_held(0).starts_with("time within 25%"));
    }

    /// A directory for one test's baseline files, and the paths of the two in it.
    fn baseline_dir(test: &str) -> (std::path::PathBuf, String, String) {
        let dir = std::env::temp_dir().join(format!("bnkterm-gate-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |file: &str| dir.join(file).to_str().unwrap().to_string();
        (dir.clone(), path("baseline.txt"), path("instructions.txt"))
    }

    fn sample(instructions: Option<u64>) -> [Sample; 1] {
        [Sample {
            name: "scenario",
            ns: 100,
            allocs: 0,
            instructions,
        }]
    }

    #[test]
    fn a_run_that_cannot_count_leaves_the_instruction_baseline_as_it_is() {
        let (dir, baseline, instructions) = baseline_dir("uncounted");
        std::fs::write(&baseline, "scenario\t100\t0\n").unwrap();
        std::fs::write(&instructions, "scenario\t1000\n").unwrap();

        let compared = gate_samples(&sample(None), false, &baseline, &instructions).unwrap();
        assert_eq!(compared.on_instructions, 0);
        assert!(compared.regressed.is_empty());
        // A save needs a build that counts allocations, and neither outcome touches the
        // instruction file.
        let saved = gate_samples(&sample(None), true, &baseline, &instructions);
        assert_eq!(saved.is_ok(), alloc::ENABLED);
        assert_eq!(
            std::fs::read_to_string(&instructions).unwrap(),
            "scenario\t1000\n"
        );

        // With no instruction file, such a run does not start one either.
        std::fs::remove_file(&instructions).unwrap();
        gate_samples(&sample(None), false, &baseline, &instructions).unwrap();
        assert!(!std::path::Path::new(&instructions).exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_counted_run_starts_the_instruction_baseline_and_later_runs_compare_with_it() {
        let (dir, baseline, instructions) = baseline_dir("counted");
        std::fs::write(&baseline, "scenario\t100\t0\n").unwrap();
        let saved = || parse_counts(&std::fs::read_to_string(&instructions).unwrap(), "x").unwrap();

        let first = gate_samples(&sample(Some(1000)), false, &baseline, &instructions).unwrap();
        assert_eq!((first.on_instructions, first.regressed.len()), (0, 0));
        assert_eq!(saved()["scenario"], 1000);

        let more_work = gate_samples(&sample(Some(1031)), false, &baseline, &instructions).unwrap();
        assert_eq!(more_work.on_instructions, 1);
        assert_eq!(more_work.regressed, ["scenario"]);
        assert_eq!(
            saved()["scenario"],
            1000,
            "a comparison does not rewrite the file"
        );

        // A missing time baseline is written, and the counts are still compared, not
        // replaced. Writing a time baseline needs a build that counts allocations.
        if alloc::ENABLED {
            std::fs::remove_file(&baseline).unwrap();
            let again = gate_samples(&sample(Some(1031)), false, &baseline, &instructions).unwrap();
            assert_eq!(again.regressed, ["scenario"]);
            assert_eq!(saved()["scenario"], 1000);
            assert!(std::path::Path::new(&baseline).exists());

            gate_samples(&sample(Some(1031)), true, &baseline, &instructions).unwrap();
            assert_eq!(
                saved()["scenario"],
                1031,
                "a counted save accepts the new count"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saved_instruction_counts_read_back_without_the_scenarios_that_were_not_counted() {
        let samples =
            [("counted", Some(7281056)), ("not_counted", None)].map(|(name, instructions)| {
                Sample {
                    name,
                    ns: 4200,
                    allocs: 0,
                    instructions,
                }
            });
        let saved = parse_counts(&render_instructions(&samples), "instruction").unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved["counted"], 7281056);
        // A line that is not a name and one number is an error, never an empty baseline.
        for bad in ["counted\tmany", "counted", "counted\t1\t2"] {
            assert!(parse_counts(bad, "instruction").is_err(), "{bad:?} parsed");
        }
    }

    #[test]
    fn a_baseline_line_without_its_allocation_count_is_refused() {
        let baseline = parse_baseline("# header\n\ngrid_reflow\t610355\t71\n").unwrap();
        let reflow = &baseline["grid_reflow"];
        assert_eq!((reflow.ns, reflow.allocs), (610355, 71));
        for bad in [
            "grid_reflow\t610355",
            "grid_reflow\t610355\t71\t9",
            "grid_reflow\t610355\tx",
            "grid_reflow\tx\t71",
        ] {
            assert!(parse_baseline(bad).is_err(), "{bad:?} parsed");
        }
    }

    #[test]
    fn a_link_scenario_times_only_the_lookup_it_names() {
        for f in link_fixtures() {
            link_scenario(&LinkFixture { iters: 1, ..f }).unwrap();
        }
        let [bare, anchor, wrapped, refused] = link_fixtures();
        assert!(
            link_scenario(&LinkFixture {
                anchored: true,
                ..bare
            })
            .is_err()
        );
        assert!(
            link_scenario(&LinkFixture {
                url: "https://example.com/",
                ..anchor
            })
            .is_err()
        );
        assert!(link_scenario(&LinkFixture { rows: 2, ..wrapped }).is_err());
        assert!(
            link_scenario(&LinkFixture {
                verdict: Verdict::Open,
                ..refused
            })
            .is_err()
        );
    }

    #[test]
    fn instructions_per_op_follow_the_work_each_op_does() {
        let work = |n: u64| {
            move || {
                let mut sum = 0u64;
                for i in 0..n {
                    sum = black_box(sum.wrapping_add(i));
                }
                sum
            }
        };
        let (_, _, light) = best_of(1, 1, work(100));
        let (_, _, heavy) = best_of(1, 1, work(10_000));
        // Where the kernel refuses performance events there is nothing to count.
        let (Some(light), Some(heavy)) = (light, heavy) else {
            return;
        };
        assert!(heavy > 10_000, "at least one per iteration: {heavy}");
        assert!(heavy > light * 20, "{light} for 100, {heavy} for 10000");
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn an_allocation_every_few_ops_is_counted() {
        let mut calls = 0u64;
        let (_, allocs, _) = best_of(1, 1, || {
            calls += 1;
            if calls.is_multiple_of(8) {
                black_box(Vec::<u8>::with_capacity(16));
            }
        });
        assert_eq!(allocs, COUNTED_OPS / 8);
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn a_warmed_link_lookup_allocates_nothing() {
        for f in link_fixtures() {
            let s = link_scenario(&LinkFixture { iters: 8, ..f }).unwrap();
            assert_eq!(
                s.allocs, 0,
                "{} allocated {} over {COUNTED_OPS} lookups",
                s.name, s.allocs
            );
        }
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn steady_state_parse_and_print_allocate_nothing() {
        use crate::dev::stream;

        // Checkable only with the counting allocator on (`cargo test --features
        // perf-alloc`): after warmup, feeding a chunk costs zero allocations. Combining
        // and emoji hold at zero because the grid flattens its combining side table into
        // one retained per-row buffer. The counter is per thread (see `alloc`), so this
        // reads only its own op while sibling tests run in parallel.
        for (name, chunk) in [
            ("ascii", stream::generate("ascii", CHUNK).unwrap()),
            ("unicode", stream::generate("unicode", CHUNK).unwrap()),
            ("combining", repeated_lines("a\u{0301}\u{0302}", 40, 24)),
            ("emoji", repeated_lines("🇳🇴", 40, 24)),
        ] {
            let s = stream_scenario("t", &chunk, 8);
            assert_eq!(
                s.allocs, 0,
                "parse {name} allocated {} over {COUNTED_OPS} chunks",
                s.allocs
            );
        }
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn program_status_never_allocates() {
        use crate::program_status::Records;

        // New ids past the limit, updates with decoded text, then a table filled again
        // after each way records leave.
        let fill: Vec<Vec<u8>> = (0..100)
            .map(|n| format!("state=done:id=job/{n}").into_bytes())
            .collect();
        let updates = [
            &b"state=blocked:id=job/99:msg=QXBwcm92ZSB0aGUgZGVwbG95Pw:title=RVUgV2VzdA"[..],
            b"state=working:id=job/98",
        ];
        let leave = [
            &b"state=clear:id=job/97"[..],
            b"state=clear:id=job",
            b"state=clear",
        ];

        alloc::reset();
        let mut records = Records::default();
        let refill = |records: &mut Records| {
            for report in &fill {
                records.apply(report);
            }
            for report in updates {
                records.apply(report);
            }
        };
        refill(&mut records);
        records.prompt_started();
        records.acknowledge();
        for report in leave {
            refill(&mut records);
            records.apply(report);
        }
        assert_eq!(alloc::snapshot().allocs, 0);
    }
}
