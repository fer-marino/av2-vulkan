//! Parts of a frame that follow each other on the device, so that other frames can start
//! before all of it is complete.
use crate::{context::Point, Error, Result};
use av2_bitstream::{slice_rows, CodedFrame};
use std::{
    ops::Range,
    sync::{Condvar, Mutex, MutexGuard},
};

/// Rows of luma samples in each band but the last one, which can have more or less.
pub(crate) const BAND_HEIGHT: usize = 256;
/// The same in 4x4 units: a multiple of the rows of a slice.
const BAND_ROWS: usize = BAND_HEIGHT / 4;

/// How a frame is split. A band has the rows of one or more slices of motion vectors, and the
/// last one can have more.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bands {
    count: usize,
    slices: usize,
    /// Number of slices in each band but the last one
    in_band: usize,
}

impl Bands {
    /// One band for the whole frame.
    pub fn whole(frame: &CodedFrame) -> Self {
        let rows = slice_rows(&frame.header);
        let slices = (frame.header.mi_rows as usize).div_ceil(rows);
        Self { count: 1, slices, in_band: BAND_ROWS / rows }
    }

    pub fn of(frame: &CodedFrame) -> Self {
        let whole = Self::whole(frame);
        // Frames without references are slow to predict, and more parallel as a whole. The
        // copies within a frame can come from anywhere before the filters.
        let copies = frame.parsed.blocks.iter().any(|b| b.inter.intrabc.is_some());
        if frame.header.inter.is_none() || copies {
            return whole;
        }
        let rows = frame.header.mi_rows as usize;
        let rest = rows % BAND_ROWS;
        let is_short = rest > 0 && rest <= BAND_ROWS / 2;
        Self { count: (rows.div_ceil(BAND_ROWS) - usize::from(is_short)).max(1), ..whole }
    }

    pub fn count(self) -> usize {
        self.count
    }

    pub fn is_last(self, band: usize) -> bool {
        band + 1 == self.count
    }

    /// The band of a block that starts at a row of 4x4 units.
    pub fn at(self, mi_row: usize) -> usize {
        (mi_row / BAND_ROWS).min(self.count - 1)
    }

    /// The slices of motion vectors in a band.
    pub fn slices(self, band: usize) -> Range<usize> {
        let first = band * self.in_band;
        first..if self.is_last(band) { self.slices } else { first + self.in_band }
    }

    /// The slices whose refined motion vectors one submission computes with those of `slice`.
    /// Those of a frame with one band do not wait for the rest of it either.
    pub fn group(self, slice: usize) -> Range<usize> {
        let first = slice - slice % self.in_band;
        first..self.slices.min(first + self.in_band)
    }

    /// The luma rows of a band when a step can only handle those that are at least `margin`
    /// rows before the end of the known ones. The last band ends at `usize::MAX`.
    pub fn rows(self, band: usize, margin: usize) -> Range<usize> {
        let start = if band == 0 { 0 } else { band * BAND_HEIGHT - margin };
        let end = if self.is_last(band) { usize::MAX } else { (band + 1) * BAND_HEIGHT - margin };
        start..end
    }
}

#[derive(Default)]
struct Submitted {
    points: Vec<Point>,
    has_failed: bool,
}

/// When the device completes the bands of a picture.
pub(crate) struct Progress {
    /// The number of luma rows that are final after each band
    rows: Vec<usize>,
    submitted: Mutex<Submitted>,
    changed: Condvar,
}

impl Progress {
    pub fn new(rows: Vec<usize>) -> Self {
        Self { rows, submitted: Mutex::default(), changed: Condvar::new() }
    }

    /// For a picture that is submitted as a whole.
    pub fn complete(point: Point) -> Self {
        let submitted = Submitted { points: vec![point], has_failed: false };
        Self { rows: vec![usize::MAX], submitted: submitted.into(), changed: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, Submitted> {
        self.submitted.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds the end of the next band.
    pub fn push(&self, point: Point) {
        self.lock().points.push(point);
        self.changed.notify_all();
    }

    /// Tells those who wait that nothing more will come. This has no effect on a complete
    /// picture.
    pub fn fail(&self) {
        self.lock().has_failed = true;
        self.changed.notify_all();
    }

    /// The first band after which so many luma rows are final.
    fn band(&self, rows: usize) -> usize {
        let last = self.rows.len() - 1;
        self.rows.iter().position(|&end| end >= rows).unwrap_or(last)
    }

    /// Whether [`Progress::wait`] returns at once.
    pub fn is_submitted(&self, rows: usize) -> bool {
        let submitted = self.lock();
        submitted.has_failed || submitted.points.len() > self.band(rows)
    }

    /// Waits until the commands for the first luma rows are submitted.
    pub fn wait(&self, rows: usize) -> Result<Point> {
        let band = self.band(rows);
        let waits = |s: &mut Submitted| s.points.len() <= band && !s.has_failed;
        let submitted = self.changed.wait_while(self.lock(), waits);
        let submitted = submitted.unwrap_or_else(|e| e.into_inner());
        submitted.points.get(band).copied().ok_or(Error::Stopped)
    }

    /// Waits until everything is submitted.
    pub fn end(&self) -> Result<Point> {
        self.wait(usize::MAX)
    }
}
