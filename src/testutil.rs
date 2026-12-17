//! Fixtures the unit tests share: the cell metrics most of them lay text out on, the
//! parser run that turns bytes into a screen, and a scratch directory.

use std::path::{Path, PathBuf};

use crate::grid::Screen;
use crate::term_render::CellMetrics;
use crate::vt::Parser;

/// An 8x16 cell with the baseline at 12: the metrics most tests lay text out on.
pub(crate) const METRICS: CellMetrics = CellMetrics {
    size: 16,
    w: 8,
    h: 16,
    baseline: 12,
    ascent: 12,
    descent: 4,
    lock_glyph: true,
    remote_glyph: true,
};

/// Run `bytes` into `screen` through a fresh parser.
pub(crate) fn feed(screen: &mut Screen, bytes: &[u8]) {
    Parser::new().advance_bytes(screen, bytes);
}

/// A `cols` x `rows` screen after `bytes`.
pub(crate) fn screen_after(cols: usize, rows: usize, bytes: &[u8]) -> Screen {
    let mut screen = Screen::new(cols, rows);
    feed(&mut screen, bytes);
    screen
}

/// A new directory of a test's own, by its canonical path, removed with everything in it
/// when dropped. The name carries the process and the moment, and a directory is made only
/// where none was, so parallel tests and earlier runs never share one.
pub(crate) struct ScratchDir(PathBuf);

impl ScratchDir {
    pub(crate) fn new(name: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let pid = std::process::id();
        let base = format!("bnkterm-{name}-{pid}-{nanos}");
        let dir = (0..)
            .map(|n| std::env::temp_dir().join(format!("{base}-{n}")))
            .find(|dir| match std::fs::create_dir(dir) {
                Ok(()) => true,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => false,
                Err(error) => panic!("a scratch directory: {error}"),
            })
            .expect("a free name");
        Self(std::fs::canonicalize(dir).expect("its canonical path"))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
