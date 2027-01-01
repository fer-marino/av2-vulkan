//! Lets a device look at all blocks that a frame can have, before it is known what is around them.
//! What it finds leaves few choices to [`crate::analysis`].
use crate::analysis::{Area, Inter, Known, PARTITIONS, parts, tx_of};
use crate::motion::{Mv, ReferenceBits, Vectors};
use crate::recon::Quantizers;
use crate::trial::{Schedule, Shape};
use crate::{Error, Original, Passes, SUPERBLOCK, lock};
use av2_bitstream::{BlockSize, Partition};
use av2_dsp::plane::Plane;
use av2_gpu::{
    PlanArea, PlanInput, PlanNumbers, PlanOutput, TipInput, TrialInput, TrialOutput, UNKNOWN,
    Wanted,
};
use rayon::prelude::*;
use std::cell::Cell;
use std::sync::OnceLock;

pub fn knob(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// How far the CPU trusts the costs of the device, which are only estimates
struct Trust {
    /// Ways to divide an area whose costs exceed the least by up to this part of it are tried.
    margin: f32,
    /// In areas with more samples only the best way is tried, because these take the most time.
    largest: usize,
    /// Kinds of motion whose costs exceed the least by up to this part of it are tried.
    kind_margin: f32,
    /// About how many bits each block takes that the device does not count
    block_bits: f32,
    /// A factor for the bits of [`PARTITIONS`]
    division_bits: f32,
}

const TRUST: Trust =
    Trust { margin: 0.05, largest: 64 * 64, kind_margin: 0.2, block_bits: 1.0, division_bits: 1.0 };
/// The same for fast encoding
const FAST_TRUST: Trust =
    Trust { margin: 0.1, largest: 16 * 16, kind_margin: 0.15, block_bits: 3.0, division_bits: 2.0 };
/// Areas are not divided if their squared error is worth fewer bits than this, because motion of
/// parts removes only a part of the error.
const DIVIDED_BITS: f32 = 160.0;
/// How many ways to divide an area are tried at most
const DIVISIONS: usize = 2;
/// No warps are looked for if the error that motion leaves is worth fewer bits than this.
const WARP_BITS: f32 = 30.0;
/// For [`PlanNumbers::most_loss`]: all references are tried everywhere.
pub const NO_LIMIT: f32 = 1e9;
/// `DIVIDED_BITS`, `WARP_BITS` and [`PlanNumbers::most_loss`] for fast encoding
const FAST_LIMITS: [f32; 3] = [300.0, 60.0, 2.0];
/// Intra modes are tried in inter frames if their cost exceeds that of motion by up to this part of
/// it.
const INTRA_MARGIN: f32 = 0.6;

/// All areas that a superblock can be divided into
struct Areas {
    list: Vec<Area>,
    /// The area that each is a part of
    parents: Vec<usize>,
    /// The ways to divide each one, with the bits and the parts
    ways: Vec<Vec<(Partition, f32, Vec<usize>)>>,
    /// From small areas to large ones
    order: Vec<usize>,
}

impl Areas {
    fn get() -> &'static Self {
        static AREAS: OnceLock<Areas> = OnceLock::new();
        AREAS.get_or_init(Self::new)
    }

    fn new() -> Self {
        let (mut list, mut parents) = (vec![((0, 0), BlockSize::B64X64)], vec![0]);
        let mut ways = Vec::new();
        while ways.len() < list.len() {
            let parent = ways.len();
            let ((x, y), size) = list[parent];
            let mut index_of = |(offset, size): ((usize, usize), BlockSize)| {
                let area = ((x + offset.0, y + offset.1), size);
                list.iter().position(|known| *known == area).unwrap_or_else(|| {
                    list.push(area);
                    parents.push(parent);
                    list.len() - 1
                })
            };
            let ways_of_area = PARTITIONS.into_iter().filter_map(|(partition, bits)| {
                let parts = parts(size, partition)?;
                Some((partition, bits, parts.into_iter().map(&mut index_of).collect()))
            });
            ways.push(ways_of_area.collect());
        }
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by_key(|&i| list[i].1.width() * list[i].1.height());
        Self { list, parents, ways, order }
    }
}

/// About how many bits the modes of an intra block take
const INTRA_BITS: f32 = 14.0;

/// The areas for a device
fn list() -> Vec<PlanArea> {
    let areas = Areas::get();
    let list = areas.list.iter().zip(&areas.parents);
    let area = |(&(at, size), &parent): (&Area, &usize)| {
        let size: BlockSize = size;
        PlanArea { at, size: (size.width(), size.height()), parent }
    };
    list.map(area).collect()
}

/// A vector for each block of 16x16 samples in each reference. They are multiples of `step`, and a
/// bit is worth `lambda` absolute differences.
pub fn vectors(
    device: &Passes,
    source: &Original,
    references: &[&Original],
    bit_depth: u32,
    (lambda, step): (f32, i32),
) -> Result<Vec<Vec<Mv>>, Error> {
    Ok(search(device, source, references, bit_depth, (lambda, step), Wanted::Vectors)?.0)
}

/// What [`PlanPass`] finds of pictures that need each other: the vectors and the costs
type Needs = (Vec<Vec<Mv>>, Vec<[f32; 4]>);

/// [`vectors`], and for each block the transformed differences to the best simple intra mode, to the
/// first reference, to the second one and to their average
pub fn needs(
    device: &Passes,
    source: &Original,
    references: &[&Original],
    bit_depth: u32,
    (lambda, step): (f32, i32),
) -> Result<Needs, Error> {
    search(device, source, references, bit_depth, (lambda, step), Wanted::Needs)
}

fn search(
    device: &Passes,
    source: &Original,
    references: &[&Original],
    bit_depth: u32,
    (lambda, step): (f32, i32),
    wanted: Wanted,
) -> Result<Needs, Error> {
    const BLOCK: usize = 16;
    const IN_ROW: usize = SUPERBLOCK / BLOCK;
    let count = references.len();
    if count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
    let parts = (0..IN_ROW * IN_ROW).map(|i| PlanArea {
        at: (i % IN_ROW * BLOCK, i / IN_ROW * BLOCK),
        size: (BLOCK, BLOCK),
        parent: 0,
    });
    let whole = PlanArea { at: (0, 0), size: (SUPERBLOCK, SUPERBLOCK), parent: 0 };
    let areas: Vec<PlanArea> = std::iter::once(whole).chain(parts).collect();
    let pictures = || [source].into_iter().chain(references.iter().copied());
    let planes: Vec<&[Plane]> = pictures().map(|picture| &picture.planes[..]).collect();
    let stored: Vec<_> = pictures().map(|picture| Some(&picture.stored)).collect();
    let (found, costs) = run_whole(
        device,
        &PlanInput {
            pictures: &planes,
            stored: &stored,
            decoded: None,
            tip: None,
            bit_depth,
            areas: &areas,
            numbers: &PlanNumbers {
                lambda_root: lambda,
                most_loss: NO_LIMIT,
                visible: [i32::MAX; 2],
                ..Default::default()
            },
            step,
            wanted,
            parts: std::slice::from_ref(&(0..rows * columns)),
        },
        |output| (output.found.to_vec(), output.costs.to_vec()),
    )?;
    let blocks = (0..rows * IN_ROW).flat_map(|y| (0..columns * IN_ROW).map(move |x| (x, y)));
    let index = |(x, y): (usize, usize)| {
        let superblock = y / IN_ROW * columns + x / IN_ROW;
        superblock * areas.len() + 1 + y % IN_ROW * IN_ROW + x % IN_ROW
    };
    let indices: Vec<usize> = blocks.map(index).collect();
    let vectors =
        |reference: usize| indices.iter().map(|i| found[i * count + reference].mv()).collect();
    let costs = indices.iter().filter_map(|&i| costs.get(i)?.first_chunk().copied());
    Ok(((0..count).map(vectors).collect(), costs.collect()))
}

/// The least cost of an area with intra modes
fn intra_cost([luma, chroma]: [f32; 2], lambda: f32) -> f32 {
    luma + chroma + INTRA_BITS * lambda
}

/// How many ways to divide a square are tried on the device for key frames, by its size: 16, 32 and
/// 64 samples. Usually and with the fast setting, which has 0.8% more data for key frames
const WAYS: [[usize; 3]; 2] = [[4, 8, 8], [2, 2, 2]];

/// Ways that seem to cost more than this times the best are not tried.
const MOST_LOSS: f32 = 1.03;

/// What is decoded about if each block has only a residual, of 32x32 luma samples: this has as much
/// noise and as little detail as the picture that others are predicted from.
fn coded_alone(source: &[Plane; 3], quant: &Quantizers) -> [Plane; 3] {
    std::array::from_fn(|i| {
        let (mut result, plane) = (source[i].clone(), &source[i]);
        let side = 32 >> usize::from(i > 0);
        let tx = tx_of((side, side), false);
        let rows = result.data.par_chunks_mut(plane.stride * side);
        rows.enumerate().for_each(|(row, data)| {
            for x in (0..plane.width).step_by(side) {
                let block = |y: usize| &plane.row(row * side + y)[x..x + side];
                let sum: u32 = (0..side).flat_map(block).map(|&v| u32::from(v)).sum();
                let mean = (sum as f32 / (side * side) as f32).round();
                let residual: Vec<f32> =
                    (0..side).flat_map(block).map(|&v| f32::from(v) - mean).collect();
                let levels = quant.code(i, tx, &residual).1;
                let mut decoded = Plane::new(side, side);
                decoded.data.fill(mean as u16);
                quant.add_residual(&mut decoded, i, (0, 0), tx, &levels);
                for y in 0..side {
                    data[y * plane.stride + x..][..side].copy_from_slice(&decoded.row(y)[..side]);
                }
            }
        });
        result
    })
}

/// What `take` needs of the results if the input has a single part. It must not wait for threads of
/// rayon.
fn run_whole<T>(
    device: &Passes,
    input: &PlanInput,
    take: impl Fn(PlanOutput) -> T,
) -> Result<T, Error> {
    let mut whole = None;
    // Frames need this soon, but not as soon as those of level 0.
    let level = usize::from(input.wanted != Wanted::All);
    device.plans.with(level, |pass| pass.run(input, |_, output| whole = Some(take(output))))?;
    whole.ok_or(Error::Unsupported("a plan without parts"))
}

/// Into how many parts the superblocks of a frame are divided
const PARTS: usize = 4;

/// How a device chooses the modes and the division of the superblocks of a key frame
pub struct Key<'a> {
    source: &'a [Plane; 3],
    bit_depth: u32,
    lambda: f32,
    fast: bool,
    numbers: PlanNumbers,
    schedule: Schedule,
}

impl<'a> Key<'a> {
    /// Finds good ways to divide the superblocks.
    pub fn new(
        device: &Passes,
        source: &'a [Plane; 3],
        bit_depth: u32,
        quant: &Quantizers,
        fast: bool,
    ) -> Result<Self, Error> {
        let count = source[0].width / SUPERBLOCK * (source[0].height / SUPERBLOCK);
        let areas = Areas::get();
        let numbers = quant.numbers();
        // The estimates are much better with noise as in decoded samples around the areas.
        let decoded = coded_alone(source, quant);
        let intra_costs = run_whole(
            device,
            &PlanInput {
                pictures: &[source],
                stored: &[],
                decoded: Some(&decoded[..]),
                tip: None,
                bit_depth,
                areas: &list(),
                numbers: &numbers,
                step: 1,
                wanted: Wanted::All,
                parts: std::slice::from_ref(&(0..count)),
            },
            |output| output.intra_costs.to_vec(),
        )?;
        let shape = |costs: &[[f32; 2]]| {
            let costs = costs.iter().map(|&costs| intra_cost(costs, quant.lambda)).collect();
            shape(areas, costs, quant.lambda, WAYS[usize::from(fast)])
        };
        let shapes: Vec<Shape> = intra_costs.par_chunks(areas.list.len()).map(shape).collect();
        let schedule = Schedule::new(source, &shapes);
        Ok(Self { source, bit_depth, lambda: quant.lambda, fast, numbers, schedule })
    }

    /// Tries these. Passes the superblocks to `finish` as soon as they are complete.
    pub fn superblocks(&self, device: &Passes, finish: &dyn Fn(usize, Known)) -> Result<(), Error> {
        let schedule = &self.schedule;
        let complete = Cell::new(0);
        let next = |steps: usize, output: &TrialOutput| {
            let new = complete.replace(steps)..steps;
            for (i, end) in schedule.ends.iter().enumerate() {
                if new.contains(&(end - 1)) {
                    finish(
                        i,
                        Known::planned(schedule.planned(output, i, (self.lambda, self.fast))),
                    );
                }
            }
        };
        let input = TrialInput {
            source: self.source,
            bit_depth: self.bit_depth,
            numbers: &self.numbers,
            blocks: &schedule.blocks,
            nodes: &schedule.nodes,
            ways: &schedule.ways,
            items: &schedule.items,
            steps: &schedule.steps,
            places: schedule.places,
        };
        Ok(lock(&device.trial).run(&input, next)?)
    }
}

/// A way to divide an area by its estimated cost, with the number of the way for each part
struct Division {
    cost: f32,
    partition: Partition,
    bits: f32,
    parts: Vec<(usize, usize)>,
}

/// The best ways to divide a superblock by the estimated costs of its areas. Squares of 16, 32 and
/// 64 samples have as many as `ways` says.
fn shape(areas: &Areas, costs: Vec<f32>, lambda: f32, ways: [usize; 3]) -> Shape {
    let ways_of = |i: usize| match areas.list[i].1 {
        BlockSize::B16X16 => Some(ways[0]),
        BlockSize::B32X32 => Some(ways[1]),
        BlockSize::B64X64 => Some(ways[2]),
        _ => None,
    };
    let most = ways.into_iter().max().unwrap_or(1);
    let mut lists: Vec<Vec<Division>> = costs.iter().map(|_| Vec::new()).collect();
    for &i in &areas.order {
        let whole =
            Division { cost: costs[i], partition: Partition::None, bits: 0.0, parts: Vec::new() };
        let mut list = vec![whole];
        for (partition, bits, parts) in &areas.ways[i] {
            // The best combinations of the ways of its parts
            let mut sums = vec![(lambda * bits, Vec::new())];
            for &part in parts {
                // Those of squares are compared for each square.
                let count = if ways_of(part).is_some() { 1 } else { most };
                let choices = || lists[part].iter().take(count).enumerate();
                let with_part = |(cost, chosen): &(f32, Vec<(usize, usize)>)| {
                    let (cost, chosen) = (*cost, chosen.clone());
                    choices().map(move |(way, division)| {
                        let mut chosen = chosen.clone();
                        chosen.push((part, way));
                        (cost + division.cost, chosen)
                    })
                };
                let mut next: Vec<_> = sums.iter().flat_map(with_part).collect();
                next.sort_by(|a, b| a.0.total_cmp(&b.0));
                next.truncate(most);
                sums = next;
            }
            let division =
                |(cost, parts)| Division { cost, partition: *partition, bits: *bits, parts };
            list.extend(sums.into_iter().map(division));
        }
        list.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let limit = MOST_LOSS * list[0].cost;
        list.retain(|division| division.cost <= limit);
        list.truncate(ways_of(i).unwrap_or(most));
        lists[i] = list;
    }
    fn best(lists: &[Vec<Division>], is_square: &impl Fn(usize) -> bool, i: usize) -> Shape {
        Shape::Best((0..lists[i].len()).map(|way| one(lists, is_square, i, way)).collect())
    }
    fn one(
        lists: &[Vec<Division>],
        is_square: &impl Fn(usize) -> bool,
        i: usize,
        way: usize,
    ) -> Shape {
        let Division { partition, bits, parts, .. } = &lists[i][way];
        let part = |&(part, way): &(usize, usize)| {
            if is_square(part) {
                best(lists, is_square, part)
            } else {
                one(lists, is_square, part, way)
            }
        };
        match partition {
            Partition::None => Shape::Block,
            partition => Shape::Parts(*partition, *bits, parts.iter().map(part).collect()),
        }
    }
    best(&lists, &|i| ways_of(i).is_some(), 0)
}

/// How [`superblocks`] makes a plan
pub struct Options<'a> {
    pub fast: bool,
    /// Whether other frames use this one
    pub is_reference: bool,
    /// See [`crate::schedule::Step`]
    pub level: usize,
    /// Gets the interpolation of the frame before `finish` is called, if there is one.
    pub set_tip: &'a dyn Fn([Plane; 3]),
}

/// Passes what a device finds out about each superblock to `finish`.
pub fn superblocks(
    device: &Passes,
    inter: &Inter,
    source: &Original,
    bit_depth: u32,
    quant: &Quantizers,
    options: Options,
    finish: &dyn Fn(usize, Known),
) -> Result<(), Error> {
    let Options { fast, is_reference, level, set_tip } = options;
    let areas = Areas::get();
    let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
    let position = |i: usize| (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
    let planes = inter.sources.iter().map(|source| source.planes);
    let pictures = [&source[..]].into_iter().chain(planes);
    let pictures: Vec<&[Plane]> = pictures.collect();
    let stored = inter.sources.iter().map(|source| source.stored);
    let stored: Vec<_> = [&source.stored].into_iter().chain(stored).map(Some).collect();

    let count = inter.sources.len();
    let is_past = |reference: usize| inter.sources[reference].distance > 0;
    let has_both = (1..count).any(|reference| is_past(reference) != is_past(0));
    let bits = ReferenceBits::new([[0, -1]; 2], count, has_both, inter.has_tip);
    let tip = inter.has_tip.then(|| TipInput {
        references: inter.closest,
        vectors: inter.tip_vectors((source[0].width, source[0].height)),
    });
    let mut numbers = quant.numbers();
    for i in 0..count {
        numbers.single_bits[i] = bits.single(i);
        numbers.past[i] = if is_past(i) { 1.0 } else { 0.0 };
        for j in i + 1..count {
            numbers.pair_bits[i][j] = bits.pair([i, j]);
        }
    }
    numbers.tip_bits = bits.tip();
    // Errors in frames that no other frame uses matter less.
    let is_rough = fast && !is_reference;
    let intra_margin = if is_rough { 0.0 } else { INTRA_MARGIN };
    (numbers.intra_bits, numbers.intra_most) = (INTRA_BITS, 1.0 + intra_margin);
    [numbers.divided_bits, numbers.warp_bits, numbers.most_loss] =
        if fast { FAST_LIMITS } else { [DIVIDED_BITS, WARP_BITS, NO_LIMIT] };
    numbers.divided_bits = knob("DIVB", numbers.divided_bits);
    numbers.warp_bits = knob("WARPB", numbers.warp_bits);
    numbers.intra_bits = knob("IB", numbers.intra_bits);
    // The first superblocks can be coded while the device looks at the others.
    let count_parts = (rows / 3).clamp(1, PARTS);
    let first = |part: usize| part * rows / count_parts * columns;
    let parts: Vec<_> = (0..count_parts).map(|part| first(part)..first(part + 1)).collect();
    let single_costs: Vec<f32> = (0..count).map(|i| numbers.lambda_root * bits.single(i)).collect();
    let mut trust = if fast { FAST_TRUST } else { TRUST };
    if is_rough {
        trust.margin = 0.0;
    }
    trust.margin = knob("MARG", trust.margin);
    trust.kind_margin = knob("KIND", trust.kind_margin);
    trust.block_bits = knob("BB", trust.block_bits);
    trust.division_bits = knob("DB", trust.division_bits);
    let input = PlanInput {
        pictures: &pictures,
        stored: &stored,
        decoded: None,
        tip: tip.as_ref(),
        bit_depth,
        areas: &list(),
        numbers: &numbers,
        step: inter.step,
        wanted: Wanted::All,
        parts: &parts,
    };
    let limits = (quant.lambda, &trust);
    // This has the pass, so it must not wait for threads of rayon.
    let finish = |part: std::ops::Range<usize>, mut output: PlanOutput| {
        if let Some(tip) = output.tip.take() {
            set_tip(tip);
        }
        for (i, superblock) in part.enumerate() {
            let at = position(superblock);
            let mut known = known(areas, &output, i, at, &single_costs, limits);
            known.is_fast = fast;
            finish(superblock, known);
        }
    };
    Ok(device.plans.with(level, |pass| pass.run(&input, finish))?)
}

/// What is known about a superblock, which has the number `superblock` in its part. `single_costs`
/// are those of each reference. Ways to divide areas and kinds of motion are kept
/// as `trust` says.
fn known(
    areas: &Areas,
    output: &PlanOutput,
    superblock: usize,
    (x, y): (usize, usize),
    single_costs: &[f32],
    (lambda, trust): (f32, &Trust),
) -> Known {
    let count = areas.list.len();
    let references = output.found.len() / output.pairs.len();
    let area = |i: usize| {
        let (at, size) = areas.list[i];
        ((x + at.0, y + at.1), size)
    };
    let starts = output.starts[superblock * references..][..references].to_vec();
    let mut known = Known::default();
    known.starts = starts;
    let costs = &output.costs[superblock * count..][..count];
    let least = |costs: &[f32; 6]| costs.iter().copied().fold(f32::INFINITY, f32::min);
    let intra = &output.intra_costs[superblock * count..][..count];
    let least_costs = costs.iter().zip(intra).map(|(costs, intra)| {
        // Source samples around a block predict it better than decoded ones, which makes up for the
        // modes that the device does not know.
        (least(costs) + lambda * trust.block_bits).min(intra_cost(*intra, lambda))
    });
    let is_reached = divide(areas, &mut known, (x, y), least_costs.collect(), lambda, trust);
    for i in (0..count).filter(|&i| is_reached[i]) {
        let (area, at) = (area(i), superblock * count + i);
        let found = &output.found[at * references..][..references];
        if found[0].cost >= UNKNOWN {
            continue;
        }
        let with_bits = found.iter().zip(single_costs).map(|(f, bits)| (f.cost + bits, f.mv()));
        known.searches.insert(area, with_bits.collect());
        if let Some(tip) = found.get(single_costs.len()) {
            known.tips.insert(area, tip.mv());
        }
        for warp in &output.warps[at] {
            if warp.reference >= 0 {
                known.warps.insert((area, warp.reference as usize), (warp.model(), warp.moved()));
            }
        }
        if let Some((references, mvs)) = output.pairs[at].get() {
            let refs = references.map(|reference| reference as i8);
            known.pairs.insert((area, refs), Vectors { refs, mvs, warp: None });
        }
    }
    for i in (0..count).filter(|&i| is_reached[i]) {
        let kinds = costs[i];
        if least(&kinds) < UNKNOWN {
            let most = least(&kinds) * (1.0 + trust.kind_margin);
            known.kinds.insert(area(i), kinds.map(|cost| cost <= most));
        }
        if intra_cost(intra[i], lambda) > least(&kinds) * (1.0 + INTRA_MARGIN) {
            known.never_intra.insert(area(i));
        }
    }
    known
}

/// Finds good ways to divide each area. `costs` are those of whole areas. The others exceed the
/// best by as much as `trust` allows, and up to `DIVISIONS` divide the area. Returns which areas
/// these lead to; `known` gets only the ways for them.
fn divide(
    areas: &Areas,
    known: &mut Known,
    (x, y): (usize, usize),
    mut costs: Vec<f32>,
    lambda: f32,
    trust: &Trust,
) -> Vec<bool> {
    let area = |i: usize| {
        let (at, size) = areas.list[i];
        ((x + at.0, y + at.1), size)
    };
    // The best way for each area, and which part of the list has the good ones. There are too many
    // areas for lists of their own.
    let mut found = vec![((Partition::None, 0.0), 0..0); costs.len()];
    let mut list = Vec::with_capacity(3 * costs.len());
    let mut ways = Vec::new();
    for &i in &areas.order {
        let divided = areas.ways[i].iter().map(|(partition, bits, parts)| {
            let cost = parts.iter().map(|&part| costs[part]).sum::<f32>();
            let cost = cost + lambda * bits * trust.division_bits;
            (cost, *partition, *bits)
        });
        ways.clear();
        ways.push((costs[i], Partition::None, 0.0));
        ways.extend(divided);
        let best = *ways.iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("there is one");
        costs[i] = best.0;
        let size = areas.list[i].1;
        let is_small = size.width() * size.height() <= trust.largest;
        let margin = if is_small { trust.margin } else { 0.0 };
        ways.retain(|way| way.0 <= best.0 * (1.0 + margin));
        ways.sort_by(|a, b| a.0.total_cmp(&b.0));
        let first = list.len();
        let good = ways.iter().map(|way| way.1);
        list.extend(good.clone().filter(|way| *way != Partition::None).take(knob("NDIV", DIVISIONS as f32) as usize));
        list.extend(good.filter(|way| *way == Partition::None));
        found[i] = ((best.1, best.2), first..list.len());
    }
    let mut is_reached = vec![false; costs.len()];
    is_reached[0] = true;
    for &i in areas.order.iter().rev() {
        if !is_reached[i] {
            continue;
        }
        let (best, good) = (found[i].0, &list[found[i].1.clone()]);
        for (partition, _, parts) in &areas.ways[i] {
            if good.contains(partition) {
                parts.iter().for_each(|&part| is_reached[part] = true);
            }
        }
        if good.len() == 1 {
            known.plans.insert(area(i), best);
        } else {
            known.allowed.insert(area(i), good.to_vec());
        }
    }
    is_reached
}
