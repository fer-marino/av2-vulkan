//! Chooses the blocks of each superblock and their modes.
use crate::motion::{self, Mv, ReferenceBits, Search, Vectors};
use crate::recon::{Levels, Quantizers};
use crate::threads::ANALYSIS;
use crate::transform::{satd, satd_between};
use crate::trial::Planned;
use crate::warp::{self, Fitted};
use crate::{Error, SUPERBLOCK};
use av2_bitstream::ref_frame::TIP;
use av2_bitstream::{
    Blend, BlockSize, Cfl, DEFAULT_WARP_PARAMS, Motion, MotionCandidates, Moved, Partition,
    UNSCALED, WarpChoice, WarpParams, interp_filter, likely_y_modes,
};
use av2_decoder::{block_flow, tip_flow, warp_limits};
use av2_dsp::cfl::{self, Alpha, MultiSource};
use av2_dsp::inter::{self, Bounds, Position, Precision, Warp};
use av2_dsp::intra::{self, Directional, Prediction, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::transform::TxSize;
use av2_gpu::Stored;
use rayon::{Scope, prelude::*};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

/// The modes of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Modes {
    pub y_mode: u8,
    /// -3 to 3
    pub angle_delta: i8,
    pub chroma: Chroma,
}

/// How the chroma planes of an intra block are predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Chroma {
    Mode(u8),
    FromLuma(Cfl),
}

/// How a block is predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Choice {
    Intra(Modes),
    Inter(Vectors, Motion),
}

/// A part of a superblock. Positions are in luma samples.
#[derive(Clone, Debug)]
pub enum Tree {
    Block {
        at: (usize, usize),
        size: BlockSize,
        choice: Choice,
        /// Of each plane
        levels: Arc<[Option<Levels>; 3]>,
    },
    /// An upper and a lower half, or a left and a right half
    Parts { size: BlockSize, partition: Partition, parts: Vec<Tree> },
}

pub fn is_smooth(mode: u8) -> bool {
    matches!(mode, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H)
}

/// Directions in the order of IntraJointMode, which has 7 angles for each
const DIRECTIONS: [u8; 8] =
    [mode::D45, mode::D67, mode::V, mode::D113, mode::D135, mode::D157, mode::H, mode::D203];

/// IntraJointMode
pub fn joint_mode(y_mode: u8, angle_delta: i8) -> u8 {
    let find = |list: &[u8]| list.iter().position(|&mode| mode == y_mode);
    match find(&DIRECTIONS) {
        Some(i) => 5 + 7 * i as u8 + (angle_delta + 3) as u8,
        None => find(&BASIC_MODES).expect("a luma mode") as u8,
    }
}

/// The counterpart of [`joint_mode`]
pub fn mode_and_angle(joint_mode: u8) -> (u8, i8) {
    match joint_mode.checked_sub(5) {
        Some(i) => (DIRECTIONS[usize::from(i / 7)], (i % 7) as i8 - 3),
        None => (BASIC_MODES[usize::from(joint_mode)], 0),
    }
}

/// Modes without an angle, in the order of IntraJointMode
const BASIC_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// The smallest width and height. The chroma blocks have at least 4x4 samples.
const MIN_BLOCK: usize = 8;

/// Blocks up to this size are not divided if their prediction needs no residual.
const LARGEST_FINAL_SKIP: usize = 32;

/// How many ways to code the vectors are tried for each reference or pair of them.
const OPTIONS: usize = 4;

/// The number of intra modes whose residual is coded to find the best one.
const INTRA_TRIALS: usize = 3;

/// The same for ways to predict a block from other pictures
const MOTION_TRIALS: usize = 4;
/// The same for fast encoding
const FAST_MOTION_TRIALS: usize = 3;

pub fn tx_size(site: &Site) -> TxSize {
    TxSize::all().find(|tx| tx.dims() == (site.w, site.h)).expect("4 to 64")
}

/// The transform size of a plane, for a block of this size in luma samples
pub fn tx_of((w, h): (usize, usize), chroma: bool) -> TxSize {
    let ss = usize::from(chroma);
    TxSize::all().find(|tx| tx.dims() == (w >> ss, h >> ss)).expect("4 to 64")
}

/// The position and the available surroundings of a block, in samples of the plane.
/// `is_coded` tells whether a 4x4 unit above or to the left, in the same superblock, comes
/// before the block.
pub fn site(
    plane: &Plane,
    chroma: bool,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    bit_depth: u32,
    is_coded: impl Fn((usize, usize)) -> bool,
) -> Site {
    // In 4x4 units
    let sb = (SUPERBLOCK / 4) >> usize::from(chroma);
    let (x4, y4, w4, h4) = (x / 4, y / 4, w / 4, h / 4);
    let (in_x, in_y) = (x4 % sb, y4 % sb);
    let above_right = |i: &usize| {
        let column = x4 + w4 + i;
        column < plane.width / 4 && (in_y == 0 || in_x + w4 + i < sb && is_coded((column, y4 - 1)))
    };
    let below_left = |i: &usize| {
        let row = y4 + h4 + i;
        in_y + h4 + i < sb && (in_x == 0 || is_coded((x4 - 1, row)))
    };
    Site {
        x,
        y,
        w,
        h,
        have_above: y > 0,
        have_left: x > 0,
        above_right: 4 * (0..w4).take_while(above_right).count(),
        below_left: 4 * (0..h4).take_while(below_left).count(),
        bit_depth,
    }
}

/// `smooth` tells whether the blocks above and to the left use a smooth mode.
pub fn prediction(
    site: &Site,
    chroma: bool,
    mode: u8,
    delta: i8,
    smooth: (bool, bool),
) -> Prediction {
    if !mode::is_directional(mode) {
        return Prediction::Basic { mode, ibp: true };
    }
    // Also for chroma, whose superblocks have only half of the rows
    let superblock_boundary = site.y.is_multiple_of(SUPERBLOCK);
    Prediction::Directional(Directional {
        mode,
        angle_delta: delta,
        luma: !chroma,
        mrl_index: 0,
        mrl_sec: false,
        superblock_boundary,
        ibp: true,
        edge_filter: true,
        smooth_above: smooth.0,
        smooth_left: smooth.1,
    })
}

fn luma_context(luma: &Plane, site: &Site) -> cfl::Context {
    cfl::Context {
        ss: (1, 1),
        filter: 0,
        superblock_top: site.y * 2 / SUPERBLOCK * SUPERBLOCK,
        tile_right: luma.width,
        tile_bottom: luma.height,
    }
}

/// Predicts one of the two chroma planes from the luma plane.
pub fn predict_from_luma(luma: &Plane, chroma: &mut Plane, plane: usize, site: &Site, choice: Cfl) {
    let context = luma_context(luma, site);
    let alpha = match choice {
        Cfl::Multi(direction) => {
            return cfl::predict_multi(luma, chroma, site, &context, direction);
        }
        Cfl::Derived => Alpha::Derived,
        Cfl::Explicit(u, v) => Alpha::Explicit(if plane == 1 { u } else { v }),
    };
    intra::predict(chroma, site, &Prediction::CflDc);
    cfl::predict(luma, chroma, site, &context, alpha);
}

/// The best explicit factor from luma to a chroma plane, in units of 1/8. This writes to the
/// area of the block in `chroma`.
fn luma_factor(source: &Plane, luma: &Plane, chroma: &mut Plane, plane: usize, site: &Site) -> i8 {
    predict_from_luma(luma, chroma, plane, site, Cfl::Explicit(0, 0));
    let without = residual(source, chroma, site);
    predict_from_luma(luma, chroma, plane, site, Cfl::Explicit(8, 8));
    let with = residual(source, chroma, site);
    let (mut product, mut square) = (0.0, 0.0);
    for (without, with) in without.into_iter().zip(with) {
        let detail = without - with;
        product += detail * without;
        square += detail * detail;
    }
    if square > 0.0 { (8.0 * product / square).round().clamp(-8.0, 8.0) as i8 } else { 0 }
}

/// Finds the best way to predict chroma from luma, and returns it with its cost. This writes
/// to the area of the block in the chroma planes, whose surroundings must be decoded.
pub fn best_from_luma(
    source: &[Plane; 3],
    planes: &mut [Plane; 3],
    quant: &Quantizers,
    size: BlockSize,
    site: &Site,
) -> (f32, Cfl) {
    let [luma, chroma @ ..] = planes;
    let [u, v] = [0, 1].map(|i| luma_factor(&source[i + 1], luma, &mut chroma[i], i + 1, site));
    let mut choices = vec![(Cfl::Derived, 1.5)];
    let mut multi = None;
    if (size.width(), size.height()) != (8, 8) {
        let context = luma_context(luma, site);
        multi = Some([0, 1].map(|i| MultiSource::new(luma, &chroma[i], site, &context)));
        choices.extend((0..3).map(|direction| (Cfl::Multi(direction), 2.5)));
    }
    if (u, v) != (0, 0) {
        let bits = [u, v].iter().filter(|&&alpha| alpha != 0).count() as f32;
        choices.push((Cfl::Explicit(u, v), 3.5 + 2.0 * bits));
    }
    let tx = tx_size(site);
    let cost = |(choice, bits): (Cfl, f32)| {
        let mut cost = quant.lambda * bits;
        for (i, chroma) in chroma.iter_mut().enumerate() {
            match (choice, &multi) {
                (Cfl::Multi(direction), Some(multi)) => multi[i].predict(chroma, site, direction),
                _ => predict_from_luma(luma, chroma, i + 1, site, choice),
            }
            cost += quant.code(i + 1, tx, &quant.residual(i + 1, &source[i + 1], chroma, site)).0;
        }
        (cost, choice)
    };
    choices.into_iter().map(cost).min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are choices")
}

/// About how many bits a luma mode takes. `likely` are the likely modes, the best first.
fn mode_bits(likely: &[u8], (mode, delta): (u8, i8)) -> f32 {
    match likely.iter().position(|&likely| likely == joint_mode(mode, delta)) {
        Some(0) => 2.5,
        Some(..7) => 3.8,
        Some(_) => 6.0,
        None => 7.0,
    }
}

/// The difference between the source and a prediction in `plane`.
pub fn residual(source: &Plane, plane: &Plane, site: &Site) -> Vec<f32> {
    let mut residual = Vec::with_capacity(site.w * site.h);
    for y in site.y..site.y + site.h {
        let row = |plane: &Plane| y * plane.stride + site.x;
        let source = &source.data[row(source)..][..site.w];
        let predicted = &plane.data[row(plane)..][..site.w];
        residual.extend(source.iter().zip(predicted).map(|(&a, &b)| f32::from(a) - f32::from(b)));
    }
    residual
}

/// The ways to divide a block, and about how many bits each takes
pub const PARTITIONS: [(Partition, f32); 8] = [
    (Partition::Horz, 2.0),
    (Partition::Vert, 2.0),
    (Partition::Horz3, 3.0),
    (Partition::Vert3, 3.0),
    (Partition::Horz4A, 5.0),
    (Partition::Horz4B, 5.0),
    (Partition::Vert4A, 5.0),
    (Partition::Vert4B, 5.0),
];

/// The parts of a block with their positions in it, if none is too small
pub fn parts(size: BlockSize, partition: Partition) -> Option<Vec<((usize, usize), BlockSize)>> {
    let (w, h) = (size.width(), size.height());
    if (w / h).max(h / w) == 8 {
        return None;
    }
    let is_allowed = |size: &BlockSize| {
        let (w, h) = (size.width(), size.height());
        w.min(h) >= MIN_BLOCK && (w / h).max(h / w) <= 8
    };
    partition.parts(size).filter(|parts| parts.iter().all(|(_, size)| is_allowed(size)))
}

/// How many bits more an intra block takes in an inter frame
const INTRA_BITS: f32 = 2.0;

/// A block with inter prediction
#[derive(Clone)]
struct Block {
    cost: f32,
    vectors: Vectors,
    motion: Motion,
    trial: Trial,
}

/// The levels of each plane, as far as a trial has found them
type Tried = [Option<Option<Levels>>; 3];

/// What a prediction from other frames leads to
#[derive(Clone)]
pub struct Trial {
    /// Of each plane
    levels: Arc<[Option<Levels>; 3]>,
    /// The samples of each plane, of chroma only if it is included
    predicted: Arc<[Vec<u16>; 3]>,
    /// Without the bits for the vectors
    cost: f32,
    /// Whether there are no coefficients
    skip: bool,
    /// Of the luma residual
    satd: f32,
    /// Whether it includes chroma
    is_whole: bool,
}

pub type Area = ((usize, usize), BlockSize);

/// The best tree of an area, with its cost and decoded samples
pub type Best = (f32, Tree, [Vec<u16>; 3]);

/// An area, a reference, and the candidates for the warp and the vector
pub type FitKey = (Area, usize, Vec<(Mv, WarpParams)>, Vec<[Mv; 2]>);

/// A fast hash for the maps of [`Known`]
#[derive(Default)]
pub struct Mixer(u64);

impl Hasher for Mixer {
    fn write(&mut self, bytes: &[u8]) {
        for bytes in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(value.into());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
}

pub type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Mixer>>;
pub type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<Mixer>>;

/// The best trees for blocks (`true`) and for squares that may be divided, by the blocks of the
/// superblock before them
type Cache = HashMap<(bool, Area, u64), Best>;

/// What is known about the areas of a superblock, which are reached in many ways
#[derive(Clone, Default)]
pub struct Known {
    /// The whole superblock, if few ways to code it are left to compare
    planned: Option<Planned>,
    /// The best trees for the blocks of the superblock before them as in [`Field::superblock`], with
    /// their cost and samples
    trees: HashMap<(Area, u64), Best>,
    /// How areas were divided when they were reached first
    pub plans: HashMap<Area, (Partition, f32)>,
    /// The ways to divide areas that are worth a trial, if not all are
    pub allowed: HashMap<Area, Vec<Partition>>,
    /// Which kinds of motion are worth a trial, if not all are: the best reference and the second
    /// one, the interpolation, a pair, and warps of the best and the second reference
    pub kinds: HashMap<Area, [bool; 6]>,
    /// Where intra modes are not worth a trial
    pub never_intra: HashSet<Area>,
    /// Whether fewer trials are enough
    pub is_fast: bool,
    /// Good warps for a reference
    pub warps: HashMap<(Area, usize), warp::Model>,
    /// The best vector for each reference, with its cost
    pub searches: HashMap<Area, Vec<(f32, Mv)>>,
    /// The vectors that searches begin with, for each reference and the interpolation. If they are
    /// empty, the searches have them.
    pub starts: Vec<[Mv; 2]>,
    pub pairs: HashMap<(Area, [i8; 2]), Vectors>,
    /// The best vector in the interpolation
    pub tips: HashMap<Area, Mv>,
    trials: HashMap<(Area, Vectors), Trial>,
    /// Sums of transformed luma differences
    rough: HashMap<(Area, Vectors), f32>,
    /// The warps that were fitted for a reference, by what they started from
    fits: HashMap<FitKey, Vec<Fitted>>,
}

impl Known {
    pub fn planned(planned: Planned) -> Self {
        Self { planned: Some(planned), ..Self::default() }
    }

    /// The same for each way to divide a superblock that is worth a trial, so that these can be
    /// tried at the same time
    fn ways(mut self, at: (usize, usize)) -> Vec<Self> {
        if let Some(planned) = self.planned {
            return match planned {
                Planned::Best(_, ways) => ways.into_iter().map(Self::planned).collect(),
                other => vec![Self::planned(other)],
            };
        }
        let area = (at, BlockSize::B64X64);
        let Some(allowed) = self.allowed.remove(&area) else { return vec![self] };
        let plan = |way: Partition| {
            let bits = PARTITIONS.iter().find(|(partition, _)| *partition == way);
            let mut known = self.clone();
            known.plans.insert(area, (way, bits.map_or(0.0, |(_, bits)| *bits)));
            known
        };
        allowed.into_iter().map(plan).collect()
    }
}

/// The block that covers an 8x8 area
#[derive(Clone, Copy, Default)]
struct Cell {
    /// A hash of its area, of how it is coded and of which cells of the superblock came before it,
    /// because intra prediction depends on these; 0 if there is none
    id: u64,
    /// Where it is in the list of choices
    choice: u32,
}

/// The blocks of a picture, as far as they are coded, for each 8x8 luma samples
#[derive(Clone)]
struct Field {
    columns: usize,
    cells: Vec<Cell>,
    /// How each block is or was coded
    choices: Vec<Choice>,
}

impl Field {
    fn new(plane: &Plane) -> Self {
        let columns = plane.width / 8;
        let cells = vec![Cell::default(); columns * (plane.height / 8)];
        Self { columns, cells, choices: Vec::new() }
    }

    fn fill(&mut self, at: (usize, usize), size: BlockSize, choice: Option<Choice>) {
        let cell = choice.map_or(Cell::default(), |choice| {
            let mut before = 0u64;
            self.cells_of(at).for_each(|cell| before = before << 1 | u64::from(cell.id != 0));
            let mut mixer = Mixer::default();
            (at, size, choice, before).hash(&mut mixer);
            self.choices.push(choice);
            Cell { id: mixer.finish().max(1), choice: self.choices.len() as u32 - 1 }
        });
        let rows = self.cells.chunks_mut(self.columns).skip(at.1 / 8);
        for row in rows.take(size.height() / 8) {
            row[at.0 / 8..][..size.width() / 8].fill(cell);
        }
    }

    /// The cells of the superblock around a position
    fn cells_of(&self, at: (usize, usize)) -> impl Iterator<Item = &Cell> {
        const CELLS: usize = SUPERBLOCK / 8;
        let [x, y] = [at.0, at.1].map(|v| v / SUPERBLOCK * CELLS);
        let rows = self.cells.chunks(self.columns).skip(y).take(CELLS);
        rows.flat_map(move |row| &row[x..x + CELLS])
    }

    /// A hash of all blocks of the superblock around a position
    fn superblock(&self, at: (usize, usize)) -> u64 {
        let mut mixer = Mixer::default();
        self.cells_of(at).for_each(|cell| mixer.write_u64(cell.id));
        mixer.finish()
    }

    /// The block that covers a luma position, if it lies in the picture and is coded
    fn at(&self, (x, y): (usize, usize)) -> Option<Choice> {
        let is_inside = x / 8 < self.columns && y / 8 < self.cells.len() / self.columns;
        if is_inside {
            let cell = self.cells[y / 8 * self.columns + x / 8];
            (cell.id != 0).then(|| self.choices[cell.choice as usize])
        } else {
            None
        }
    }

    /// Whether the blocks above and to the left of a luma position use a smooth mode
    fn smooth(&self, (x, y): (usize, usize), chroma: bool) -> (bool, bool) {
        let is_smooth = |at: (usize, usize)| match (self.at(at), chroma) {
            (Some(Choice::Intra(modes)), false) => is_smooth(modes.y_mode),
            (Some(Choice::Intra(Modes { chroma: Chroma::Mode(mode), .. })), true) => {
                is_smooth(mode)
            }
            _ => false,
        };
        (is_smooth((x, y.wrapping_sub(1))), is_smooth((x.wrapping_sub(1), y)))
    }

    /// IntraJointMode of the block that covers a luma position
    fn joint_mode(&self, at: (usize, usize)) -> u8 {
        match self.at(at) {
            Some(Choice::Intra(modes)) => joint_mode(modes.y_mode, modes.angle_delta),
            _ => 0,
        }
    }

    /// Tells for 4x4 units of a plane whether they are coded.
    fn is_coded(&self, chroma: bool) -> impl Fn((usize, usize)) -> bool {
        let unit = 4 << usize::from(chroma);
        move |(x4, y4)| self.at((x4 * unit, y4 * unit)).is_some()
    }
}

pub struct Analysis<'a, 'b> {
    source: &'a [Plane; 3],
    bit_depth: u32,
    quant: &'a Quantizers,
    /// For inter frames
    inter: Option<&'a Inter<'b>>,
    scratch: &'a Scratch,
}

/// Memory for decoded samples that no frame uses, of pictures with the same size
pub type Scratch = Mutex<Vec<[Plane; 3]>>;

/// A frame that blocks can refer to.
pub struct Source<'a> {
    pub search: Search<'a>,
    pub planes: &'a [Plane],
    /// Where the device keeps them
    pub stored: &'a Stored,
    /// How many pictures later than the reference this one is shown
    pub distance: i32,
}

/// What inter prediction needs.
pub struct Inter<'a> {
    /// In the order of the list of the frame
    pub sources: Vec<Source<'a>>,
    /// Without blocks
    pub candidates: MotionCandidates,
    /// The references that the interpolation (TIP) uses
    pub closest: [usize; 2],
    /// Whether blocks can use it
    pub has_tip: bool,
    /// How much later than both the picture is shown, if optical flow refines the interpolation
    pub flow: Option<[i32; 2]>,
    /// Whether blocks with two references from different sides in time can use optical flow
    pub has_flow: bool,
    /// The search in the interpolation of the whole frame, once there is one
    pub tip: OnceLock<Search<'a>>,
    /// The interpolation itself, once all planes are known
    pub tip_planes: &'a OnceLock<[Plane; 3]>,
    /// New vectors are multiples of this, in units of 1/8 sample.
    pub step: i32,
}

/// The size of the parts of an interpolation with a movement of their own, in luma samples. The
/// sequence allows to refine the interpolation, or else these would be larger in large blocks.
const TIP_PART: usize = 8;

impl Inter<'_> {
    /// The interpolation between the nearest references, for a block with the vector `mv`
    fn interpolation(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        mv: Mv,
    ) -> Vec<u16> {
        if let Some(planes) = self.tip_planes.get()
            && mv == [0; 2]
        {
            return crop(&planes[plane], at, size);
        }
        self.interpolate(plane, bit_depth, (at, size), mv)
    }

    fn interpolate(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        mv: Mv,
    ) -> Vec<u16> {
        let ss = usize::from(plane > 0);
        let part = TIP_PART >> ss;
        let max = (1 << bit_depth) - 1;
        let mut result = vec![0; size.0 * size.1];
        for y in (0..size.1).step_by(part) {
            for x in (0..size.0).step_by(part) {
                let at = (at.0 + x, at.1 + y);
                let mvs = self.candidates.tip_mvs((at.1 << ss >> 2, at.0 << ss >> 2), mv);
                let change = self.flow.map_or([[0; 2]; 2], |distances| {
                    let planes = self.closest.map(|source| &self.sources[source].planes[0]);
                    let at = (at.0 << ss, at.1 << ss);
                    tip_flow(planes, distances, bit_depth, at, mvs)
                });
                let area = (at, (part, part));
                let average = self.moved(plane, max, self.closest, area, mvs, change, true);
                for (row, samples) in average.chunks(part).enumerate() {
                    result[(y + row) * size.0 + x..][..part].copy_from_slice(samples);
                }
            }
        }
        result
    }

    /// A part of a block that optical flow moves: the average of two references with the vectors
    /// `mvs`, which change by units of 1/16 sample. If it `is_limited`, only the samples are read that
    /// the vectors need without this.
    #[allow(clippy::too_many_arguments)]
    fn moved(
        &self,
        plane: usize,
        max: i32,
        references: [usize; 2],
        (at, size): ((usize, usize), (usize, usize)),
        mvs: [Mv; 2],
        change: [Mv; 2],
        is_limited: bool,
    ) -> Vec<u16> {
        let ss = u32::from(plane > 0);
        let lists = [0, 1].map(|list| {
            let plane = &self.sources[references[list]].planes[plane];
            let mut bounds = Bounds::of(plane);
            if is_limited {
                let moved = inter::displacement(mvs[list], (ss, ss));
                bounds = bounds.around(&Position::new(at, moved, [UNSCALED; 2]), size);
            }
            let refined = [0, 1].map(|c| 2 * mvs[list][c] + change[list][c]);
            let moved = inter::displacement_16th(refined, (ss, ss));
            let position = Position::new(at, moved, [UNSCALED; 2]);
            let (filter, precision) = (interp_filter::SHARP, Precision::Compound);
            let samples = inter::translate(plane, &bounds, &position, size, filter, precision);
            (samples, inside(plane, &position, size))
        });
        average(lists, size.0, max)
    }

    /// The prediction of a block whose two vectors optical flow refines
    fn with_flow(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        vectors: &Vectors,
    ) -> Vec<u16> {
        let ss = usize::from(plane > 0);
        let references = vectors.refs.map(|reference| reference as usize);
        let planes = references.map(|source| &self.sources[source].planes[0]);
        let distances = references.map(|source| self.sources[source].distance);
        let luma = ((at.0 << ss, at.1 << ss), (size.0 << ss, size.1 << ss));
        let (n, flow) = block_flow(planes, distances, bit_depth, luma, vectors.mvs);
        let part = (n >> ss).max(4);
        let is_limited = plane > 0 || part == 8;
        let max = (1 << bit_depth) - 1;
        let mut result = vec![0; size.0 * size.1];
        for y in (0..size.1).step_by(part) {
            for x in (0..size.0).step_by(part) {
                let change = flow[(y << ss) / n * (luma.1.0 / n) + (x << ss) / n];
                let area = ((at.0 + x, at.1 + y), (part, part));
                let moved =
                    self.moved(plane, max, references, area, vectors.mvs, change, is_limited);
                for (row, samples) in moved.chunks(part).enumerate() {
                    result[(y + row) * size.0 + x..][..part].copy_from_slice(samples);
                }
            }
        }
        result
    }

    /// The movement to the two references of the interpolation, for each block of the size
    /// [`TIP_PART`]
    pub fn tip_vectors(&self, (width, height): (usize, usize)) -> Vec<[Mv; 2]> {
        let blocks =
            (0..height / TIP_PART).flat_map(|y| (0..width / TIP_PART).map(move |x| (y, x)));
        let unit = TIP_PART / 4;
        blocks.map(|(y, x)| self.candidates.tip_mvs((y * unit, x * unit), [0; 2])).collect()
    }

    /// The interpolation of a plane with the size of `like`. A device does the same.
    pub fn interpolated(&self, index: usize, like: &Plane, bit_depth: u32) -> Plane {
        let mut plane = Plane::new(like.width, like.height);
        let size = SUPERBLOCK >> usize::from(index > 0);
        let stride = plane.stride;
        plane.data.par_chunks_mut(size * stride).enumerate().for_each(|(i, rows)| {
            for x in (0..like.width).step_by(size) {
                let block = ((x, i * size), (size, size));
                let samples = self.interpolate(index, bit_depth, block, [0; 2]);
                for (row, samples) in rows.chunks_mut(stride).zip(samples.chunks(size)) {
                    row[x..x + size].copy_from_slice(samples);
                }
            }
        });
        plane
    }

    /// The samples of a block with a warp
    fn warped(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        reference: i8,
        params: WarpParams,
    ) -> Vec<u16> {
        let ss = u32::from(plane > 0);
        let planes = self.sources[reference as usize].planes;
        let units = |(x, y): (usize, usize)| (y << ss >> 2, x << ss >> 2);
        let picture = (planes[0].height / 4, planes[0].width / 4);
        let limits = warp_limits(units(at), units(size), picture);
        let precision = Precision::Single;
        let warp = Warp { plane: &planes[plane], params, ss: (ss, ss), precision };
        let max = (1 << bit_depth) - 1;
        let samples = av2_decoder::warped(&warp, (at, size), None, limits).into_iter();
        samples.map(|v| v.clamp(0, max) as u16).collect()
    }

    /// The predicted samples. The position and the size are in samples of the plane.
    pub fn prediction(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        vectors: &Vectors,
    ) -> Vec<u16> {
        let [first, second] = vectors.refs;
        if first == TIP {
            return self.interpolation(plane, bit_depth, (at, size), vectors.mvs[0]);
        }
        if let Some(params) = vectors.warp {
            return self.warped(plane, bit_depth, (at, size), first, params);
        }
        if vectors.blend == Blend::Flow {
            return self.with_flow(plane, bit_depth, (at, size), vectors);
        }
        if plane == 0 && second < 0 {
            let reference = self.sources[first as usize].search.reference;
            let mut scratch = motion::Scratch::default();
            let (samples, stride) = reference.block(at, vectors.mvs[0], size, &mut scratch);
            return samples
                .chunks(stride)
                .take(size.1)
                .flat_map(|row| &row[..size.0])
                .copied()
                .collect();
        }
        let ss = u32::from(plane > 0);
        let translate = |(source, mv): (usize, Mv), precision: Precision| {
            let plane = &self.sources[source].planes[plane];
            let position = Position::new(at, inter::displacement(mv, (ss, ss)), [UNSCALED; 2]);
            inter::translate(plane, &Bounds::of(plane), &position, size, 0, precision)
        };
        let max = (1 << bit_depth) - 1;
        let mut lists = vectors.iter();
        match (lists.next(), lists.next()) {
            (Some(a), Some(b)) => average(
                [a, b].map(|list| {
                    let plane = &self.sources[list.0].planes[plane];
                    let moved = inter::displacement(list.1, (ss, ss));
                    let position = Position::new(at, moved, [UNSCALED; 2]);
                    (translate(list, Precision::Compound), inside(plane, &position, size))
                }),
                size.0,
                max,
            ),
            (Some(a), None) => translate(a, Precision::Single)
                .into_iter()
                .map(|v| v.clamp(0, max) as u16)
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// What a block of `source` with `w` columns differs from other samples
fn difference(source: &Plane, (x, y): (usize, usize), samples: &[u16], w: usize) -> Vec<f32> {
    let rows = source.data[y * source.stride + x..].chunks(source.stride);
    let mut residual = Vec::with_capacity(samples.len());
    for (a, b) in rows.zip(samples.chunks_exact(w)) {
        residual.extend(a[..w].iter().zip(b).map(|(&a, &b)| f32::from(a) - f32::from(b)));
    }
    residual
}

/// The columns and rows of a block that come from the inside of a reference
fn inside(plane: &Plane, position: &Position, size: (usize, usize)) -> [Range<i32>; 2] {
    let [x, y] = position.sample();
    let range = |start: i32, size: usize, end: usize| {
        (-start).clamp(0, size as i32)..(end as i32 - start).clamp(0, size as i32)
    };
    [range(x, size.0, plane.width), range(y, size.1, plane.height)]
}

/// The average of two predictions, or only one of them where the other is from outside of its
/// reference. Each has the area that is not.
fn average(lists: [(Vec<i32>, [Range<i32>; 2]); 2], width: usize, max: i32) -> Vec<u16> {
    const SHIFT: u32 = inter::COMPOUND_BITS + 1;
    let [(a, inside_a), (b, inside_b)] = lists;
    let sum = |a: i32, b: i32| ((a + b + (1 << SHIFT >> 1)) >> SHIFT).clamp(0, max) as u16;
    if inside_a == inside_b {
        return a.into_iter().zip(b).map(|(a, b)| sum(a, b)).collect();
    }
    let is_in = |[columns, rows]: &[Range<i32>; 2], i: usize| {
        columns.contains(&((i % width) as i32)) && rows.contains(&((i / width) as i32))
    };
    let pairs = a.into_iter().zip(b).enumerate();
    pairs
        .map(|(i, (a, b))| match (is_in(&inside_a, i), is_in(&inside_b, i)) {
            (true, false) => sum(a, a),
            (false, true) => sum(b, b),
            _ => sum(a, b),
        })
        .collect()
}

/// What the blocks before the next one left
#[derive(Clone)]
struct State {
    /// Decoded samples, without filters, of the superblock and those next to it. Others are left
    /// from other tasks.
    planes: [Plane; 3],
    field: Field,
    candidates: Option<MotionCandidates>,
}

impl State {
    /// How many blocks it has, if it is for an inter frame
    fn count(&self) -> usize {
        self.candidates.as_ref().map_or(0, |candidates| candidates.count())
    }

    fn start_superblock(&mut self, at: (usize, usize)) {
        if let Some(candidates) = &mut self.candidates {
            candidates.start_superblock((at.1 / 4, at.0 / 4));
        }
    }

    /// Forgets the blocks in an area, but not the first `count` of the frame.
    fn forget(&mut self, count: usize, at: (usize, usize), size: BlockSize) {
        self.field.fill(at, size, None);
        if let Some(candidates) = &mut self.candidates {
            candidates.truncate(count, (at.1 / 4, at.0 / 4), size);
        }
    }

    /// Adds the blocks of a tree without their samples.
    fn store(&mut self, tree: &Tree) {
        match tree {
            Tree::Parts { parts, .. } => parts.iter().for_each(|part| self.store(part)),
            &Tree::Block { at, size, choice, .. } => {
                self.field.fill(at, size, Some(choice));
                if let Some(candidates) = &mut self.candidates {
                    let motion = match choice {
                        Choice::Inter(Vectors { refs, mvs, warp, .. }, _) => {
                            Some(Moved { refs, mvs, warp })
                        }
                        Choice::Intra(_) => None,
                    };
                    candidates.push((at.1 / 4, at.0 / 4), size, motion);
                }
            }
        }
    }
}

/// A coded superblock
struct Done {
    at: (usize, usize),
    tree: Tree,
    samples: [Vec<u16>; 3],
}

/// The best way to code a superblock so far
#[derive(Clone)]
struct BestWay {
    cost: f32,
    way: usize,
    done: Arc<Done>,
}

/// The position of a superblock, and the number and the plan of a way to code it
type Way = ((usize, usize), usize, Known);

/// How far the superblocks of a frame are
struct Progress {
    /// What is known about those that have not started
    waiting: Vec<Option<Known>>,
    /// By their order: those that most others wait for come first
    ready: BTreeMap<(usize, usize, usize), Way>,
    /// How many ways of each superblock are not tried yet, and the best one
    tried: Vec<(usize, Option<BestWay>)>,
    /// The ways that were chosen, by the position in the frame
    found: Vec<Option<Arc<Done>>>,
    /// The same in the order of time
    done: Vec<Arc<Done>>,
    /// States that no task uses, with how many of `done` they contain
    states: Vec<(State, usize)>,
}

impl Progress {
    /// Lets a superblock start if it exists, has not started, and those that it needs are done: the
    /// ones on the left, and above on the right. Returns how many ways to code it there are.
    fn start(&mut self, (column, row): (usize, usize), (columns, rows): (usize, usize)) -> usize {
        if column >= columns || row >= rows {
            return 0;
        }
        let index = row * columns + column;
        let above = || self.found[(row - 1) * columns + (column + 1).min(columns - 1)].is_some();
        if column > 0 && self.found[index - 1].is_none() || row > 0 && !above() {
            return 0;
        }
        let Some(known) = self.waiting[index].take() else { return 0 };
        let at = (column * SUPERBLOCK, row * SUPERBLOCK);
        let ways = known.ways(at);
        self.tried[index].0 = ways.len();
        for (way, known) in ways.into_iter().enumerate() {
            self.ready.insert((column + 2 * row, row, way), (at, way, known));
        }
        self.tried[index].0
    }
}

/// The samples of a block in all planes
fn copy(planes: &[Plane; 3], (x, y): (usize, usize), size: BlockSize) -> [Vec<u16>; 3] {
    std::array::from_fn(|i| {
        let ss = usize::from(i > 0);
        crop(&planes[i], (x >> ss, y >> ss), (size.width() >> ss, size.height() >> ss))
    })
}

/// The samples of a block
fn crop(plane: &Plane, (x, y): (usize, usize), (w, h): (usize, usize)) -> Vec<u16> {
    let mut result = Vec::with_capacity(w * h);
    for row in plane.data[y * plane.stride + x..].chunks(plane.stride).take(h) {
        result.extend_from_slice(&row[..w]);
    }
    result
}

/// The counterpart of [`copy`]
fn paste(
    planes: &mut [Plane; 3],
    (x, y): (usize, usize),
    size: BlockSize,
    samples: &[Vec<u16>; 3],
) {
    for (i, (plane, samples)) in planes.iter_mut().zip(samples).enumerate() {
        let ss = usize::from(i > 0);
        let width = size.width() >> ss;
        for (row, samples) in samples.chunks(width).enumerate() {
            plane.block_mut(x >> ss, (y >> ss) + row)[..width].copy_from_slice(samples);
        }
    }
}

/// How many of the last rows and columns of a superblock intra prediction can need next to it
const EDGE: usize = 16;

/// [`paste`] for a superblock, only with the samples that others can need
fn paste_edges(planes: &mut [Plane; 3], (x, y): (usize, usize), samples: &[Vec<u16>; 3]) {
    for (i, (plane, samples)) in planes.iter_mut().zip(samples).enumerate() {
        let (ss, side) = (usize::from(i > 0), SUPERBLOCK >> usize::from(i > 0));
        for (row, samples) in samples.chunks(side).enumerate() {
            let first = if row < side - EDGE { side - EDGE } else { 0 };
            let out = plane.block_mut((x >> ss) + first, (y >> ss) + row);
            out[..side - first].copy_from_slice(&samples[first..]);
        }
    }
}

/// Copies the area of a block from `source` to `scratch`.
fn restore(source: &Plane, scratch: &mut Plane, site: &Site) {
    for y in site.y..site.y + site.h {
        let row = y * source.stride + site.x..y * source.stride + site.x + site.w;
        scratch.data[row.clone()].copy_from_slice(&source.data[row]);
    }
}

impl<'a, 'b> Analysis<'a, 'b> {
    pub fn new(
        source: &'a [Plane; 3],
        bit_depth: u32,
        quant: &'a Quantizers,
        inter: Option<&'a Inter<'b>>,
        scratch: &'a Scratch,
    ) -> Self {
        Self { source, bit_depth, quant, inter, scratch }
    }

    /// Planes for a picture
    fn empty(&self) -> [Plane; 3] {
        self.source.each_ref().map(|plane| Plane::new(plane.width, plane.height))
    }

    /// Finds the best way to code all superblocks. Each starts as soon as those are done that it
    /// needs. Also returns the decoded samples without filters. `find` passes on what is known about
    /// each superblock, which can only start then.
    pub fn frame(
        &self,
        find: impl FnOnce(&dyn Fn(usize, Known)) -> Result<(), Error>,
    ) -> Result<(Vec<Tree>, [Plane; 3]), Error> {
        let (columns, rows) =
            (self.source[0].width / SUPERBLOCK, self.source[0].height / SUPERBLOCK);
        let first = State {
            planes: Default::default(),
            field: Field::new(&self.source[0]),
            candidates: self.inter.map(|inter| inter.candidates.clone()),
        };
        let progress = Mutex::new(Progress {
            waiting: (0..rows * columns).map(|_| None).collect(),
            ready: BTreeMap::new(),
            tried: vec![(0, None); rows * columns],
            found: vec![None; rows * columns],
            done: Vec::with_capacity(rows * columns),
            states: Vec::new(),
        });
        ANALYSIS.scope(|scope| {
            let start = |index: usize, known: Known| {
                let mut progress = progress.lock().unwrap_or_else(|e| e.into_inner());
                progress.waiting[index] = Some(known);
                let at = (index % columns, index / columns);
                progress.start(at, (columns, rows))
            };
            find(&|index, known| {
                for _ in 0..start(index, known) {
                    scope.spawn(|scope| self.next(scope, &progress, &first));
                }
            })
        })?;
        let mut progress = progress.into_inner().unwrap_or_else(|e| e.into_inner());
        let used = progress.states.drain(..).map(|(state, _)| state.planes);
        self.scratch.lock().unwrap_or_else(|e| e.into_inner()).extend(used);
        let mut planes = self.empty();
        progress.done.sort_by_key(|done| (done.at.1, done.at.0));
        for done in &progress.done {
            paste(&mut planes, done.at, BlockSize::B64X64, &done.samples);
        }
        Ok((progress.done.iter().map(|done| done.tree.clone()).collect(), planes))
    }

    /// Tries a way to code a superblock. The last one of a superblock starts others.
    fn next<'s>(&'s self, scope: &Scope<'s>, progress: &'s Mutex<Progress>, first: &'s State) {
        let lock = || progress.lock().unwrap_or_else(|e| e.into_inner());
        let (columns, rows) =
            (self.source[0].width / SUPERBLOCK, self.source[0].height / SUPERBLOCK);
        let (at, way, mut known, state, news, near) = {
            let mut progress = lock();
            let (_, (at, way, known)) = progress.ready.pop_first().expect("one for each task");
            // The state that was used last lacks the fewest superblocks.
            let state = progress.states.pop();
            let position = state.as_ref().map_or(0, |(_, position)| *position);
            let index = at.1 / SUPERBLOCK * columns + at.0 / SUPERBLOCK;
            let near = [1, columns - 1, columns, columns + 1];
            let near = near.map(|back| progress.found.get(index.checked_sub(back)?)?.clone());
            (at, way, known, state, progress.done[position..].to_vec(), near)
        };
        let (mut state, position) = state.unwrap_or_else(|| {
            let planes = self.scratch.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let planes = planes.unwrap_or_else(|| self.empty());
            (State { planes, ..first.clone() }, 0)
        });
        for done in near.iter().flatten() {
            paste_edges(&mut state.planes, done.at, &done.samples);
        }
        for done in &news {
            state.start_superblock(done.at);
            state.store(&done.tree);
            if let Some(candidates) = &mut state.candidates {
                candidates.finish_superblock((done.at.1 / 4, done.at.0 / 4));
            }
        }
        let count = state.count();
        state.start_superblock(at);
        let (cost, tree) = self.superblock(&mut state, &mut known, at);
        let samples = copy(&state.planes, at, BlockSize::B64X64);
        state.forget(count, at, BlockSize::B64X64);

        let count = {
            let mut progress = lock();
            progress.states.push((state, position + news.len()));
            let (column, row) = (at.0 / SUPERBLOCK, at.1 / SUPERBLOCK);
            let (left, best) = &mut progress.tried[row * columns + column];
            let is_better = |best: &BestWay| {
                cost.total_cmp(&best.cost).then(way.cmp(&best.way)) == Ordering::Less
            };
            if best.as_ref().is_none_or(is_better) {
                *best = Some(BestWay { cost, way, done: Arc::new(Done { at, tree, samples }) });
            }
            *left -= 1;
            match best.take_if(|_| *left == 0) {
                Some(best) => {
                    progress.found[row * columns + column] = Some(best.done.clone());
                    progress.done.push(best.done);
                    // These may have waited only for this one: on the right, and below on the left.
                    let mut count = progress.start((column + 1, row), (columns, rows));
                    if column > 0 {
                        count += progress.start((column - 1, row + 1), (columns, rows));
                    }
                    if column + 1 == columns {
                        count += progress.start((column, row + 1), (columns, rows));
                    }
                    count
                }
                None => 0,
            }
        };
        (0..count).for_each(|_| scope.spawn(move |scope| self.next(scope, progress, first)));
    }

    fn superblock(&self, state: &mut State, known: &mut Known, at: (usize, usize)) -> (f32, Tree) {
        if let Some(planned) = &known.planned {
            let found = self.planned(state, planned, &mut HashMap::default(), f32::INFINITY);
            return found.expect("there is no limit");
        }
        let count = self.inter.map_or(0, |inter| {
            if known.starts.is_empty() {
                let searches = inter.sources.iter().map(|source| &source.search);
                known.starts =
                    searches.chain(inter.tip.get()).map(|search| search.starts(at)).collect();
            }
            inter.sources.len()
        });
        let starts: Vec<Vec<Mv>> =
            known.starts.iter().take(count).map(|starts| starts.to_vec()).collect();
        self.tree(state, known, at, BlockSize::B64X64, &starts)
    }

    /// Codes a part of a superblock for which a few modes and divisions are left to compare. Also
    /// returns the cost, unless it is above a limit.
    fn planned(
        &self,
        state: &mut State,
        planned: &Planned,
        cache: &mut Cache,
        limit: f32,
    ) -> Option<(f32, Tree)> {
        let lambda = self.quant.lambda;
        let (is_block, (at, size)) = match planned {
            Planned::Block(area, ..) => (true, *area),
            Planned::Best(area, _) => (false, *area),
            Planned::Parts(size, partition, bits, parts) => {
                let (mut cost, mut trees) = (bits * lambda, Vec::new());
                for part in parts {
                    if cost >= limit {
                        return None;
                    }
                    let (more, tree) = self.planned(state, part, cache, limit - cost)?;
                    cost += more;
                    trees.push(tree);
                }
                return Some((
                    cost,
                    Tree::Parts { size: *size, partition: *partition, parts: trees },
                ));
            }
        };
        let key = (is_block, (at, size), state.field.superblock(at));
        if let Some((cost, tree, samples)) = cache.get(&key) {
            paste(&mut state.planes, at, size, samples);
            state.store(tree);
            return Some((*cost, tree.clone()));
        }
        let found = match planned {
            Planned::Best(_, ways) => {
                let mut best: Option<Best> = None;
                for way in ways {
                    state.field.fill(at, size, None);
                    let limit = best.as_ref().map_or(limit, |best| best.0);
                    let Some((cost, tree)) = self.planned(state, way, cache, limit) else {
                        continue;
                    };
                    if cost < limit {
                        best = Some((cost, tree, copy(&state.planes, at, size)));
                    }
                }
                let (cost, tree, samples) = best?;
                paste(&mut state.planes, at, size, &samples);
                state.field.fill(at, size, None);
                state.store(&tree);
                (cost, tree)
            }
            Planned::Block(_, y_modes, uv_modes) => {
                self.planned_block(state, (at, size), y_modes, uv_modes)
            }
            Planned::Parts(..) => unreachable!("parts are not kept"),
        };
        cache.insert(key, (found.0, found.1.clone(), copy(&state.planes, at, size)));
        Some(found)
    }

    /// Codes an intra block with the best of some modes. `None` is the mode of luma.
    fn planned_block(
        &self,
        state: &mut State,
        ((x, y), size): Area,
        y_modes: &[(u8, i8)],
        uv_modes: &[Option<Chroma>],
    ) -> (f32, Tree) {
        let (quant, lambda) = (self.quant, self.quant.lambda);
        let (w, h) = (size.width(), size.height());
        let State { planes, field, .. } = &mut *state;
        let [smooth, uv_smooth] = [false, true].map(|chroma| field.smooth((x, y), chroma));
        let near = [(x.wrapping_sub(1), y + h - 1), (x + w - 1, y.wrapping_sub(1))];
        let likely: Vec<u8> = likely_y_modes(size, near.map(|at| field.joint_mode(at))).collect();
        let luma =
            site(&self.source[0], false, (x, y), (w, h), self.bit_depth, field.is_coded(false));
        let tx = tx_size(&luma);
        let code = |&mode: &(u8, i8)| {
            let (cost, levels) =
                self.with_mode(&mut planes[0], 0, &luma, mode, smooth, |residual| {
                    quant.code_luma(tx, Some(mode), residual)
                });
            (cost + lambda * mode_bits(&likely, mode), mode, levels)
        };
        let tried = y_modes.iter().map(code).min_by(|a, b| a.0.total_cmp(&b.0));
        let (luma_cost, (y_mode, angle_delta), levels) = tried.expect("there are modes");
        let mut modes = Modes { y_mode, angle_delta, chroma: Chroma::Mode(y_mode) };
        let tried = [Some(levels), None, None];
        let choice = Choice::Intra(modes);
        let [luma, ..] = self.decode_planes(state, (x, y), size, choice, (tried, None), 0..1);

        let State { planes, field, .. } = &mut *state;
        let (at, half) = ((x / 2, y / 2), (w / 2, h / 2));
        let chroma = site(&self.source[1], true, at, half, self.bit_depth, field.is_coded(true));
        let tx = tx_size(&chroma);
        let code = |mode: Chroma| match mode {
            Chroma::Mode(mode) => {
                let delta = if mode == y_mode { angle_delta } else { 0 };
                let mut cost = lambda * if mode == y_mode { 2.5 } else { 5.4 };
                let [u, v] = [1, 2].map(|plane| {
                    let (scratch, mode) = (&mut planes[plane], (mode, delta));
                    let (more, levels) =
                        self.with_mode(scratch, plane, &chroma, mode, uv_smooth, |residual| {
                            quant.code(plane, tx, residual)
                        });
                    cost += more;
                    Some(levels)
                });
                (cost, Chroma::Mode(mode), [None, u, v])
            }
            Chroma::FromLuma(_) => {
                let (cost, choice) = best_from_luma(self.source, planes, quant, size, &chroma);
                (cost, Chroma::FromLuma(choice), Tried::default())
            }
        };
        // All ways to predict from luma are compared together.
        let from_luma = uv_modes.iter().flatten().find(|mode| matches!(mode, Chroma::FromLuma(_)));
        let others = uv_modes.iter().map(|mode| mode.unwrap_or(modes.chroma));
        let others = others.filter(|mode| matches!(mode, Chroma::Mode(_)));
        let tried = others.chain(from_luma.copied()).map(code);
        let (chroma_cost, chroma, tried) =
            tried.min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are modes");
        modes.chroma = chroma;
        let choice = Choice::Intra(modes);
        let [_, u, v] = self.decode_planes(state, (x, y), size, choice, (tried, None), 1..3);
        let levels = Arc::new([luma, u, v]);
        let tree = Tree::Block { at: (x, y), size, choice, levels };
        state.store(&tree);
        (luma_cost + chroma_cost + lambda, tree)
    }

    /// [`Self::search`], unless the result is known.
    fn tree(
        &self,
        state: &mut State,
        known: &mut Known,
        at: (usize, usize),
        size: BlockSize,
        starts: &[Vec<Mv>],
    ) -> (f32, Tree) {
        let count = state.count();
        state.forget(count, at, size);
        let key = ((at, size), state.field.superblock(at));
        if let Some((cost, tree, samples)) = known.trees.get(&key) {
            paste(&mut state.planes, at, size, samples);
            state.store(tree);
            return (*cost, tree.clone());
        }
        let (cost, tree) = self.search(state, known, at, size, starts);
        known.trees.insert(key, (cost, tree.clone(), copy(&state.planes, at, size)));
        (cost, tree)
    }

    /// Finds the best way to code an area, and its cost. This leaves the decoded samples and the
    /// vectors in `state`.
    fn search(
        &self,
        state: &mut State,
        known: &mut Known,
        (x, y): (usize, usize),
        size: BlockSize,
        starts: &[Vec<Mv>],
    ) -> (f32, Tree) {
        let count = state.count();
        // Other blocks around it seldom change how an area is best divided.
        let plan = known.plans.get(&((x, y), size)).copied();
        if let Some((plan, bits)) = plan.filter(|(plan, _)| *plan != Partition::None) {
            let starts = starts_of_parts(known, ((x, y), size), starts);
            let (mut cost, mut trees) = (bits * self.quant.lambda, Vec::new());
            for (offset, part) in parts(size, plan).expect("was possible before") {
                let at = (x + offset.0, y + offset.1);
                let (more, tree) = self.tree(state, known, at, part, &starts);
                cost += more;
                trees.push(tree);
            }
            return (cost, Tree::Parts { size, partition: plan, parts: trees });
        }
        let lambda = self.quant.lambda;
        let inter =
            self.inter.map(|inter| self.inter_block(inter, state, known, (x, y), size, starts));
        let of_inter = |block: &Block| {
            let levels = block.trial.levels.each_ref().map(|levels| Some(levels.clone()));
            (block.cost, Choice::Inter(block.vectors, block.motion), levels)
        };
        let (whole, choice, tried) = match &inter {
            // Nothing is left to code.
            Some(block) if block.trial.skip || known.never_intra.contains(&((x, y), size)) => {
                of_inter(block)
            }
            _ => {
                let limit = inter.as_ref().map_or([f32::INFINITY; 2], |inter| {
                    [inter.cost - INTRA_BITS * lambda, 1.3 * inter.trial.satd]
                });
                let (intra, modes, tried) = self.block(state, (x, y), size, limit);
                match &inter {
                    Some(inter) if inter.cost < intra + INTRA_BITS * lambda => of_inter(inter),
                    Some(_) => (intra + INTRA_BITS * lambda, Choice::Intra(modes), tried),
                    None => (intra, Choice::Intra(modes), tried),
                }
            }
        };
        let predicted = match (&choice, &inter) {
            (Choice::Inter(..), Some(block)) => Some(&*block.trial.predicted),
            _ => None,
        };
        let levels = self.decode_planes(state, (x, y), size, choice, (tried, predicted), 0..3);
        let levels = Arc::new(levels);
        let tree = Tree::Block { at: (x, y), size, choice, levels };
        state.store(&tree);
        let mut best = (whole + lambda, tree);
        let is_done = inter.is_some_and(|inter| inter.trial.skip)
            && size.width().max(size.height()) <= LARGEST_FINAL_SKIP;
        if is_done || plan.is_some() {
            return best;
        }
        let starts = starts_of_parts(known, ((x, y), size), starts);
        let mut best_samples = copy(&state.planes, (x, y), size);
        let mut is_best = true;
        let mut best_bits = 0.0;
        for (partition, bits) in PARTITIONS {
            // More than two parts seldom help where halves in the same direction do not.
            let is_half = matches!(partition, Partition::Horz | Partition::Vert);
            let helps = |tree: &Tree| match tree {
                Tree::Parts { partition: other, .. } => other.is_vert() == partition.is_vert(),
                Tree::Block { .. } => false,
            };
            let is_worth_it = match known.allowed.get(&((x, y), size)) {
                Some(allowed) => allowed.contains(&partition),
                None => is_half || helps(&best.1),
            };
            if !is_worth_it {
                continue;
            }
            let Some(divided) = parts(size, partition) else { continue };
            is_best = false;
            state.forget(count, (x, y), size);
            let (mut cost, mut trees) = (bits * lambda, Vec::new());
            for (offset, part) in divided {
                let at = (x + offset.0, y + offset.1);
                let (more, tree) = self.tree(state, known, at, part, &starts);
                cost += more;
                trees.push(tree);
                if cost >= best.0 {
                    break;
                }
            }
            if cost < best.0 {
                best = (cost, Tree::Parts { size, partition, parts: trees });
                best_bits = bits;
                best_samples = copy(&state.planes, (x, y), size);
                is_best = true;
            }
        }
        if !is_best {
            paste(&mut state.planes, (x, y), size, &best_samples);
            state.forget(count, (x, y), size);
            state.store(&best.1);
        }
        let plan = match best.1 {
            Tree::Block { .. } => Partition::None,
            Tree::Parts { partition, .. } => partition,
        };
        known.plans.insert(((x, y), size), (plan, best_bits));
        best
    }

    /// Leaves the decoded samples of a block in `state`, and returns the levels of some of the
    /// planes. Those in `tried` are not searched again, and the second part of it has the predictions
    /// from other frames.
    fn decode_planes(
        &self,
        State { planes, field, .. }: &mut State,
        (x, y): (usize, usize),
        size: BlockSize,
        choice: Choice,
        (mut tried, predicted): (Tried, Option<&[Vec<u16>; 3]>),
        which: Range<usize>,
    ) -> [Option<Levels>; 3] {
        let (w, h) = (size.width(), size.height());
        [0, 1, 2].map(|plane| {
            if !which.contains(&plane) {
                return None;
            }
            let smooth = field.smooth((x, y), plane > 0);
            let ss = usize::from(plane > 0);
            let ((x, y), (w, h)) = ((x >> ss, y >> ss), (w >> ss, h >> ss));
            let site = site(
                &self.source[plane],
                plane > 0,
                (x, y),
                (w, h),
                self.bit_depth,
                field.is_coded(plane > 0),
            );
            let mut luma_mode = None;
            match (choice, predicted) {
                (Choice::Inter(..), Some(predicted)) => {
                    let samples = &predicted[plane];
                    for (row, samples) in samples.chunks(w).enumerate() {
                        planes[plane].block_mut(x, y + row)[..w].copy_from_slice(samples);
                    }
                }
                (Choice::Intra(modes), _) => {
                    let mode = match modes.chroma {
                        _ if plane == 0 => modes.y_mode,
                        Chroma::Mode(mode) => mode,
                        Chroma::FromLuma(cfl) => {
                            let [luma, chroma @ ..] = &mut *planes;
                            predict_from_luma(luma, &mut chroma[plane - 1], plane, &site, cfl);
                            mode::DC
                        }
                    };
                    if plane == 0 {
                        luma_mode = Some((modes.y_mode, modes.angle_delta));
                    }
                    if plane == 0 || matches!(modes.chroma, Chroma::Mode(_)) {
                        let delta = if mode == modes.y_mode { modes.angle_delta } else { 0 };
                        let prediction = prediction(&site, plane > 0, mode, delta, smooth);
                        intra::predict(&mut planes[plane], &site, &prediction);
                    }
                }
                (Choice::Inter(..), None) => unreachable!("motion without a prediction"),
            }
            let tx = tx_size(&site);
            let mut levels = tried[plane].take().unwrap_or_else(|| {
                let residual =
                    self.quant.residual(plane, &self.source[plane], &planes[plane], &site);
                match plane {
                    0 => self.quant.code_luma(tx, luma_mode, &residual).1,
                    _ => self.quant.code(plane, tx, &residual).1,
                }
            });
            if plane == 0 {
                self.quant.finish(tx, luma_mode.is_some(), &mut levels);
            }
            self.quant.add_residual(&mut planes[plane], plane, (x, y), tx, &levels);
            levels
        })
    }

    /// The best prediction of a block from other frames
    fn inter_block(
        &self,
        inter: &Inter,
        state: &State,
        known: &mut Known,
        at: (usize, usize),
        size: BlockSize,
        starts: &[Vec<Mv>],
    ) -> Block {
        let dims = (size.width(), size.height());
        let lambda = self.quant.lambda.sqrt();
        let count = inter.sources.len();
        let candidates = state.candidates.as_ref().expect("an inter frame");
        let around =
            [(at.0.wrapping_sub(1), at.1 + dims.1 - 1), (at.0 + dims.0 - 1, at.1.wrapping_sub(1))];
        let around = around.map(|at| match state.field.at(at) {
            Some(Choice::Inter(vectors, _)) => vectors.refs,
            _ => [-1; 2],
        });
        let is_past = |reference: usize| inter.sources[reference].distance > 0;
        let has_both = (1..count).any(|reference| is_past(reference) != is_past(0));
        let reference_bits = ReferenceBits::new(around, count, has_both, inter.has_tip);
        let find = |refs: [i8; 2]| candidates.find((at.1 / 4, at.0 / 4), size, refs);
        let tip_starts = known.starts.last().copied().unwrap_or_default();
        let most = if known.is_fast { FAST_MOTION_TRIALS } else { MOTION_TRIALS };
        let Known { searches, pairs, tips, trials, rough, fits, kinds, warps: models, .. } = known;
        let kinds = kinds.get(&(at, size)).copied().unwrap_or([true; 6]);
        let coarse = |mv: Mv| mv.map(|v| v / inter.step * inter.step);
        let near: Vec<[Mv; 2]> = (0..count as i8)
            .map(|reference| {
                let found = find([reference, -1]);
                [0, 1].map(|i| coarse(found[i][0]))
            })
            .collect();
        let searches = searches.entry((at, size)).or_insert_with(|| {
            let search = |(reference, source): (usize, &Source)| {
                let near = near[reference].into_iter();
                let starts: Vec<Mv> = near.chain(starts[reference].iter().copied()).collect();
                let (cost, mv) = source.search.block(at, dims, &starts);
                (cost + lambda * reference_bits.single(reference), mv)
            };
            inter.sources.iter().enumerate().map(search).collect()
        });
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| searches[a].0.total_cmp(&searches[b].0));

        // Ways to code it, with their bits
        let mut found: Vec<(Vectors, Motion, f32)> = Vec::new();
        let mut consider = |wanted: Vectors, base: f32, limit: usize| {
            let mut options = motion::options(&wanted, inter.step, find);
            options.sort_by(|a, b| a.2.total_cmp(&b.2));
            for (i, (motion, vectors, bits)) in options.into_iter().enumerate() {
                if i < limit || vectors == wanted {
                    found.push((vectors, motion, base + bits));
                }
            }
        };
        for (&reference, _) in order.iter().zip(&kinds[..2]).filter(|(_, kind)| **kind) {
            let base = reference_bits.single(reference);
            consider(Vectors::single(reference, searches[reference].1), base, OPTIONS);
        }
        if let Some(search) = inter.tip.get().filter(|_| kinds[2]) {
            let mv = *tips.entry((at, size)).or_insert_with(|| {
                let near = find([TIP, -1]).into_iter().take(2).map(|found| coarse(found[0]));
                search.block(at, dims, &near.chain(tip_starts).collect::<Vec<_>>()).1
            });
            let wanted =
                Vectors { refs: [TIP, -1], mvs: [mv, [0; 2]], warp: None, blend: Blend::Average };
            consider(wanted, reference_bits.tip(), OPTIONS);
        }
        // The best one with the best one from the other side in time
        let other = order[1..].iter().find(|&&other| is_past(other) != is_past(order[0]));
        // The syntax has no pairs that begin with later references.
        if let Some(&other) = other.filter(|&&other| other.min(order[0]) < 3 && kinds[3]) {
            let pair = [other.min(order[0]), other.max(order[0])];
            let refs = pair.map(|reference| reference as i8);
            let vectors = *pairs.entry(((at, size), refs)).or_insert_with(|| {
                let mut mvs = pair.map(|reference| searches[reference].1);
                for list in [1, 0] {
                    let other = Vectors::single(pair[1 - list], mvs[1 - list]);
                    let other = inter.prediction(0, self.bit_depth, (at, dims), &other);
                    let search = &inter.sources[pair[list]].search;
                    mvs[list] = search.with_other(at, dims, &other, &near[pair[list]], mvs[list]);
                }
                Vectors { refs, mvs, warp: None, blend: Blend::Average }
            });
            consider(vectors, reference_bits.pair(pair), OPTIONS);
            if inter.has_flow {
                let vectors = Vectors { blend: Blend::Flow, ..vectors };
                consider(vectors, reference_bits.pair(pair), OPTIONS);
            }
        }
        let first_warp = found.len();
        for (&reference, _) in order.iter().zip(&kinds[4..]).filter(|(_, kind)| **kind) {
            let base = reference_bits.single(reference);
            let warps = candidates.warps((at.1 / 4, at.0 / 4), size, reference as i8);
            let model = models.get(&((at, size), reference)).copied();
            let target = warp::Target {
                inter,
                source: self.source,
                quant: self.quant,
                bit_depth: self.bit_depth,
                at,
                size,
                reference,
                lambda,
                // Luma is enough to improve a model that is good already.
                planes: if model.is_some() { 1 } else { 3 },
            };
            let refs = [reference as i8, -1];
            let key = ((at, size), reference, warps.clone(), find(refs));
            let fitted = fits.entry(key).or_insert_with_key(|(_, _, warps, near)| {
                target.fit(warps, near, searches[reference].1, model)
            });
            for fitted in fitted {
                let vectors = fitted.vectors;
                rough.insert(((at, size), vectors), fitted.satd);
                let bits = base + motion::NEW_WARP_BITS + fitted.bits;
                let motion = Motion {
                    refs,
                    candidates: [fitted.candidate, 0],
                    differences: [Some(fitted.difference), None],
                    warp: Some(WarpChoice::Difference(fitted.delta)),
                    blend: Blend::Average,
                };
                found.push((vectors, motion, bits));
            }
            for (i, (mv, params)) in warps.into_iter().enumerate() {
                // The others are no better than vectors.
                let is_warp = params[2..] != DEFAULT_WARP_PARAMS[2..];
                let vectors =
                    Vectors { refs, mvs: [mv, [0; 2]], warp: Some(params), blend: Blend::Average };
                if !is_warp || found[first_warp..].iter().any(|known| known.0 == vectors) {
                    continue;
                }
                let motion = Motion {
                    refs,
                    candidates: [0; 2],
                    differences: [None; 2],
                    warp: Some(WarpChoice::Inherited(i as u8)),
                    blend: Blend::Average,
                };
                found.push((vectors, motion, base + motion::WARP_BITS[i]));
            }
        }
        // Only the best by a rough estimate are worth a trial.
        let mut order: Vec<(f32, usize)> = Vec::with_capacity(found.len());
        let mut predictions = vec![None; found.len()];
        let source = &self.source[0];
        let own = (&source.data[at.1 * source.stride + at.0..], source.stride);
        for (i, (vectors, _, bits)) in found.iter().enumerate() {
            let estimate = *rough.entry(((at, size), *vectors)).or_insert_with(|| {
                let predicted = inter.prediction(0, self.bit_depth, (at, dims), vectors);
                let predicted = predictions[i].insert(predicted);
                if self.quant.is_hidden((at.0 + dims.0, at.1 + dims.1)) {
                    satd(&self.difference(0, at, predicted, dims.0), dims.0)
                } else {
                    satd_between(own, (predicted, dims.0), dims)
                }
            });
            order.push((estimate + lambda * bits, i));
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<Block> = None;
        for (_, i) in order.into_iter().take(most) {
            let (vectors, motion, bits) = found[i];
            let bits = self.quant.lambda * bits;
            let limit = best.as_ref().map_or(f32::INFINITY, |best| best.cost - bits);
            let key = ((at, size), vectors);
            let trial = match trials.get(&key) {
                Some(trial) if trial.is_whole || trial.cost >= limit => trial.clone(),
                known => {
                    let luma = known.cloned().unwrap_or_else(|| {
                        self.luma_trial(inter, (at, size), &vectors, predictions[i].take())
                    });
                    let new = self.whole_trial(inter, (at, size), &vectors, luma, limit);
                    trials.insert(key, new.clone());
                    new
                }
            };
            if trial.cost < limit {
                best = Some(Block { cost: trial.cost + bits, vectors, motion, trial });
            }
        }
        best.expect("there is a reference")
    }

    /// What a block of the source with `w` columns differs from other samples
    fn difference(&self, plane: usize, at: (usize, usize), samples: &[u16], w: usize) -> Vec<f32> {
        let mut residual = difference(&self.source[plane], at, samples, w);
        self.quant.hide(plane, at, w, &mut residual);
        residual
    }

    /// Codes the luma of a block with inter prediction. `predicted` has the samples if they are
    /// known.
    fn luma_trial(
        &self,
        inter: &Inter,
        (at, size): Area,
        vectors: &Vectors,
        predicted: Option<Vec<u16>>,
    ) -> Trial {
        let dims = (size.width(), size.height());
        let predicted =
            predicted.unwrap_or_else(|| inter.prediction(0, self.bit_depth, (at, dims), vectors));
        let residual = self.difference(0, at, &predicted, dims.0);
        let satd = satd(&residual, dims.0);
        let (cost, levels) = self.quant.code_luma(tx_of(dims, false), None, &residual);
        let skip = levels.is_none();
        let (levels, predicted) =
            (Arc::new([levels, None, None]), Arc::new([predicted, Vec::new(), Vec::new()]));
        Trial { levels, predicted, cost, skip, satd, is_whole: false }
    }

    /// Adds chroma to the trial of luma, unless that costs as much as `limit`.
    fn whole_trial(
        &self,
        inter: &Inter,
        (at, size): Area,
        vectors: &Vectors,
        mut trial: Trial,
        limit: f32,
    ) -> Trial {
        if trial.cost >= limit {
            return trial;
        }
        let dims = (size.width(), size.height());
        let (at, half) = ((at.0 / 2, at.1 / 2), (dims.0 / 2, dims.1 / 2));
        let (levels, predicted) =
            (Arc::make_mut(&mut trial.levels), Arc::make_mut(&mut trial.predicted));
        for plane in 1..3 {
            predicted[plane] = inter.prediction(plane, self.bit_depth, (at, half), vectors);
            let residual = self.difference(plane, at, &predicted[plane], half.0);
            let (more, of_plane) = self.quant.code(plane, tx_of(dims, true), &residual);
            trial.cost += more;
            trial.skip &= of_plane.is_none();
            levels[plane] = of_plane;
        }
        trial.is_whole = true;
        trial
    }

    /// Calls `f` with the residual of a mode.
    fn with_mode<T>(
        &self,
        scratch: &mut Plane,
        plane: usize,
        site: &Site,
        (mode, delta): (u8, i8),
        smooth: (bool, bool),
        f: impl FnOnce(&[f32]) -> T,
    ) -> T {
        let source = &self.source[plane];
        let prediction = prediction(site, plane > 0, mode, delta, smooth);
        intra::predict(scratch, site, &prediction);
        let result = f(&self.quant.residual(plane, source, scratch, site));
        restore(source, scratch, site);
        result
    }

    /// The best modes of a block, and the cost with them. If it or the
    /// sum of transformed differences exceeds its limit, the modes are not good.
    fn block(
        &self,
        State { planes: scratch, field, .. }: &mut State,
        (x, y): (usize, usize),
        size: BlockSize,
        limit: [f32; 2],
    ) -> (f32, Modes, Tried) {
        let quant = self.quant;
        let (w, h) = (size.width(), size.height());
        let [smooth, uv_smooth] = [false, true].map(|chroma| field.smooth((x, y), chroma));
        let luma =
            site(&self.source[0], false, (x, y), (w, h), self.bit_depth, field.is_coded(false));
        let near = [(x.wrapping_sub(1), y + h - 1), (x + w - 1, y.wrapping_sub(1))];
        let likely: Vec<u8> = likely_y_modes(size, near.map(|at| field.joint_mode(at))).collect();
        let mut candidates: Vec<(f32, (u8, i8))> = Vec::new();
        let consider = |scratch: &mut Plane, candidates: &mut Vec<_>, mode: (u8, i8)| {
            if candidates.iter().any(|(_, known)| *known == mode) {
                return;
            }
            let satd =
                self.with_mode(scratch, 0, &luma, mode, smooth, |residual| satd(residual, w));
            candidates.push((satd + quant.lambda.sqrt() * mode_bits(&likely, mode), mode));
        };
        let directions = DIRECTIONS.into_iter().map(|mode| (mode, 0));
        for mode in likely.iter().map(|&mode| mode_and_angle(mode)).chain(directions) {
            consider(&mut scratch[0], &mut candidates, mode);
        }
        let least = candidates.iter().map(|candidate| candidate.0).fold(f32::INFINITY, f32::min);
        if least > limit[1] {
            let modes = Modes { y_mode: mode::DC, angle_delta: 0, chroma: Chroma::Mode(mode::DC) };
            return (f32::INFINITY, modes, Default::default());
        }
        let by_cost = |a: &(f32, (u8, i8)), b: &(f32, (u8, i8))| a.0.total_cmp(&b.0);
        candidates.sort_by(by_cost);
        // Fine angles next to the best directions
        let directional = candidates.iter().map(|(_, mode)| *mode);
        let mut best: Vec<_> = directional.filter(|mode| mode::is_directional(mode.0)).collect();
        best.truncate(2);
        for (mode, _) in best {
            for delta in -3..=3 {
                consider(&mut scratch[0], &mut candidates, (mode, delta));
            }
        }
        candidates.sort_by(by_cost);
        let tx = tx_size(&luma);
        let (luma_cost, (y_mode, angle_delta), luma_levels) = candidates[..INTRA_TRIALS]
            .iter()
            .map(|&(_, mode)| {
                let (cost, levels) =
                    self.with_mode(&mut scratch[0], 0, &luma, mode, smooth, |residual| {
                        quant.code_luma(tx, Some(mode), residual)
                    });
                (cost + quant.lambda * mode_bits(&likely, mode), mode, levels)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("there are candidates");

        if luma_cost > limit[0] {
            let modes = Modes { y_mode, angle_delta, chroma: Chroma::Mode(y_mode) };
            return (luma_cost, modes, [Some(luma_levels), None, None]);
        }
        let (at, half) = ((x / 2, y / 2), (w / 2, h / 2));
        let chroma = site(&self.source[1], true, at, half, self.bit_depth, field.is_coded(true));
        let tx = tx_size(&chroma);
        let mut uv_modes = vec![mode::DC, mode::SMOOTH, mode::PAETH, mode::V, mode::H];
        if !uv_modes.contains(&y_mode) {
            uv_modes.push(y_mode);
        }
        let mut best = (f32::INFINITY, mode::DC);
        for mode in uv_modes {
            let delta = if mode == y_mode { angle_delta } else { 0 };
            let mut cost = quant.lambda.sqrt() * if mode == y_mode { 1.0 } else { 3.0 };
            for plane in 1..=2 {
                let scratch = &mut scratch[plane];
                cost +=
                    self.with_mode(scratch, plane, &chroma, (mode, delta), uv_smooth, |residual| {
                        satd(residual, w / 2)
                    });
            }
            if cost < best.0 {
                best = (cost, mode);
            }
        }
        let uv_mode = best.1;
        let delta = if uv_mode == y_mode { angle_delta } else { 0 };
        let mut chroma_cost = 0.0;
        let chroma_levels = [1, 2].map(|plane| {
            let scratch = &mut scratch[plane];
            let mode = (uv_mode, delta);
            let (cost, levels) =
                self.with_mode(scratch, plane, &chroma, mode, uv_smooth, |residual| {
                    quant.code(plane, tx, residual)
                });
            chroma_cost += cost;
            Some(levels)
        });
        let mut best = (
            chroma_cost + quant.lambda * if uv_mode == y_mode { 2.5 } else { 5.4 },
            Chroma::Mode(uv_mode),
        );
        let (cost, choice) = best_from_luma(self.source, scratch, quant, size, &chroma);
        for (source, scratch) in self.source.iter().zip(scratch).skip(1) {
            restore(source, scratch, &chroma);
        }
        let [mut u, mut v] = chroma_levels;
        if cost < best.0 {
            best = (cost, Chroma::FromLuma(choice));
            // These depend on decoded luma.
            (u, v) = (None, None);
        }
        let modes = Modes { y_mode, angle_delta, chroma: best.1 };
        (luma_cost + best.0, modes, [Some(luma_levels), u, v])
    }
}

/// The parts of an area begin with the vectors that were found for the whole. A device does not
/// search areas where motion can't gain anything, so they can have none.
fn starts_of_parts(known: &Known, area: Area, starts: &[Vec<Mv>]) -> Vec<Vec<Mv>> {
    let Some(found) = known.searches.get(&area) else { return starts.to_vec() };
    let with_found = |((_, mv), starts): (&(f32, Mv), &Vec<Mv>)| {
        [mv].into_iter().chain(starts).copied().take(3).collect()
    };
    found.iter().zip(starts).map(with_found).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_begin_with_the_vectors_around_them() {
        let (area, other) = (((0, 0), BlockSize::B32X32), ((32, 0), BlockSize::B32X32));
        let mut known = Known::default();
        known.searches.insert(area, vec![(1.0, [8, 0]), (2.0, [0, 8])]);
        let starts = vec![vec![[1, 1], [2, 2], [3, 3]], vec![[4, 4]]];
        let of_area = starts_of_parts(&known, area, &starts);
        assert_eq!(of_area, [vec![[8, 0], [1, 1], [2, 2]], vec![[0, 8], [4, 4]]]);
        assert_eq!(starts_of_parts(&known, other, &starts), starts);
    }
}
