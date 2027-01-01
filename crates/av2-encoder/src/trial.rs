//! Lets a device choose the modes of intra blocks and the division of superblocks. It decodes the
//! blocks about like a decoder does, so that each has the right samples around it. This plans when
//! each block is tried.
use crate::SUPERBLOCK;
use crate::analysis::{self, Area, Chroma, mode_and_angle, site};
use av2_bitstream::{BlockSize, Cfl, Partition};
use av2_dsp::{intra::Site, intra::mode, plane::Plane};
use av2_gpu::{NO_PLACE, TrialBlock, TrialNode, TrialOutput, TrialStep, TrialWay};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// How many of the ways to divide a square that a device tried are compared exactly, usually and
/// with the fast setting, which takes a third of the time for 1% more data. And how much they may
/// cost compared to the best by its estimate
const MOST_WAYS: [usize; 2] = [3, 1];
const MOST_LOSS: f32 = 1.05;

/// How an area may be divided
#[derive(Clone, Debug)]
pub enum Shape {
    Block,
    /// With the bits that this takes
    Parts(Partition, f32, Vec<Shape>),
    /// A square of 16, 32 or 64 samples for which the best of some ways is to be found
    Best(Vec<Shape>),
}

/// A superblock or a part of it whose division and modes are known
#[derive(Clone, Debug)]
pub enum Planned {
    /// With the modes that are worth a trial, the most likely first
    Block(Area, Vec<(u8, i8)>, Vec<Option<Chroma>>),
    /// With the bits that the division takes
    Parts(BlockSize, Partition, f32, Vec<Planned>),
    /// Ways that cost about the same by the estimates of the device
    Best(Area, Vec<Planned>),
}

/// A shape with the numbers of its blocks and nodes
enum Numbered {
    Block(Area, usize),
    Parts(BlockSize, Partition, f32, Vec<Numbered>),
    Best(Area, usize, Vec<Numbered>),
}

/// The blocks and nodes of a superblock with the steps in which they are done, which count from its
/// start
#[derive(Default)]
struct Order {
    blocks: Vec<(usize, TrialBlock)>,
    nodes: Vec<(usize, TrialNode, Vec<Tried>)>,
    /// The first and the last step that need each place
    places: Vec<(usize, usize)>,
}

/// A position in the picture, and a size
type Rect = ((usize, usize), (usize, usize));

/// A way to divide a square, and the blocks and nodes in it
type Tried = (TrialWay, Vec<Item>);

#[derive(Clone, Copy)]
enum Item {
    Block(usize),
    Node(usize),
}

/// What is known when a part of a superblock begins
#[derive(Clone)]
struct Moment {
    /// For each 4x4 unit of the superblock, the first step that can use it
    ready: [[usize; 16]; 16],
    /// Which 4x4 units of the superblock are coded: a bit for each column
    coded: [u16; 16],
    /// See [`TrialBlock::places`]
    places: [u32; 3],
}

/// The blocks and nodes of a way so far, and the bits for its divisions
struct Path {
    items: Vec<Item>,
    bits: f32,
    /// The first step of a block in it, and the first one after all of it
    first: usize,
    end: usize,
}

impl Path {
    fn new() -> Self {
        Self { items: Vec::new(), bits: 0.0, first: usize::MAX, end: 0 }
    }
}

impl Moment {
    /// When a block can be done. `beyond` is as in [`TrialBlock`].
    fn first_step(&self, ((x, y), (w, h)): Rect, beyond: [u32; 2]) -> usize {
        let (column, row) = (x / 4 % 16, y / 4 % 16);
        // In units of 4 luma samples
        let more = |shift: u32| {
            let samples = |ss: usize| (beyond[ss] >> shift & 0xffff) as usize;
            samples(0).max(2 * samples(1)).div_ceil(4)
        };
        // Other superblocks are complete.
        let above = row.checked_sub(1).map(|row| {
            let end = (column + w / 4 + more(0)).min(16);
            self.ready[row][column.saturating_sub(1)..end].iter().copied()
        });
        let left = column.checked_sub(1).map(|column| {
            let end = (row + h / 4 + more(16)).min(16);
            self.ready[row..end].iter().map(move |row| row[column])
        });
        above.into_iter().flatten().chain(left.into_iter().flatten()).max().unwrap_or(0)
    }

    fn finish(&mut self, ((x, y), (w, h)): Rect, step: usize) {
        for row in &mut self.ready[y / 4 % 16..][..h / 4] {
            row[x / 4 % 16..][..w / 4].fill(step);
        }
    }
}

impl Order {
    /// Adds an area of a superblock. Blocks are done as soon as those are that they predict from.
    fn add(
        &mut self,
        planes: &[Plane; 3],
        shape: &Shape,
        ((x, y), size): Area,
        now: &mut Moment,
        path: &mut Path,
    ) -> Numbered {
        let (w, h) = (size.width(), size.height());
        match shape {
            Shape::Block => {
                let coded = now.coded;
                let is_coded = |ss: usize| {
                    move |(x4, y4): (usize, usize)| {
                        coded[(y4 << ss) % 16] >> ((x4 << ss) % 16) & 1 == 1
                    }
                };
                let beyond = [0, 1].map(|ss| {
                    let (at, size) = ((x >> ss, y >> ss), (w >> ss, h >> ss));
                    let Site { above_right, below_left, .. } =
                        site(&planes[ss], ss > 0, at, size, 8, is_coded(ss));
                    // The superblock above and to the right can still be missing.
                    let is_corner = y % SUPERBLOCK == 0 && (x + w) % SUPERBLOCK == 0;
                    let above_right = if is_corner { 0 } else { above_right };
                    (above_right | below_left << 16) as u32
                });
                let number = self.blocks.len();
                let block = TrialBlock {
                    position: (x | y << 16) as u32,
                    size: w.ilog2() | h.ilog2() << 8,
                    beyond,
                    places: now.places,
                };
                let step = now.first_step(((x, y), (w, h)), beyond);
                self.blocks.push((step, block));
                now.finish(((x, y), (w, h)), step + 1);
                (path.first, path.end) = (path.first.min(step), path.end.max(step + 1));
                let columns = ((1u32 << (w / 4)) - 1) << (x / 4 % 16);
                for row in &mut now.coded[y / 4 % 16..][..h / 4] {
                    *row |= columns as u16;
                }
                path.items.push(Item::Block(number));
                Numbered::Block(((x, y), size), number)
            }
            Shape::Parts(partition, bits, parts) => {
                path.bits += bits;
                let areas = analysis::parts(size, *partition).expect("can be divided");
                let part = |(shape, (offset, size)): (&Shape, ((usize, usize), BlockSize))| {
                    let area = ((x + offset.0, y + offset.1), size);
                    self.add(planes, shape, area, now, path)
                };
                Numbered::Parts(
                    size,
                    *partition,
                    *bits,
                    parts.iter().zip(areas).map(part).collect(),
                )
            }
            Shape::Best(ways) if ways.len() == 1 => {
                self.add(planes, &ways[0], ((x, y), size), now, path)
            }
            Shape::Best(ways) => {
                let mut end = 0;
                let mut tried = Vec::new();
                let mut numbered = Vec::new();
                let mut first = usize::MAX;
                for shape in ways {
                    let mut own = now.clone();
                    let square = (x / 4 % 16) << 24 | (y / 4 % 16) << 28;
                    let place = self.places.len();
                    own.places[w.ilog2() as usize - 4] = (place | square) as u32;
                    self.places.push((0, 0));
                    let mut path = Path::new();
                    numbered.push(self.add(planes, shape, ((x, y), size), &mut own, &mut path));
                    self.places[place].0 = path.first;
                    end = end.max(path.end);
                    first = first.min(path.first);
                    let way = TrialWay {
                        place: place as u32,
                        first_item: 0,
                        item_count: path.items.len() as u32,
                        bits: path.bits,
                    };
                    tried.push((way, path.items));
                }
                for (way, _) in &tried {
                    self.places[way.place as usize].1 = end;
                }
                for row in &mut now.coded[y / 4 % 16..][..h / 4] {
                    *row |= (((1u32 << (w / 4)) - 1) << (x / 4 % 16)) as u16;
                }
                // The chroma of the last blocks belongs to the same step as the node.
                now.finish(((x, y), (w, h)), end + 1);
                (path.first, path.end) = (path.first.min(first), path.end.max(end + 1));
                let number = self.nodes.len();
                let node = TrialNode {
                    position: (x | y << 16) as u32,
                    log2_size: w.ilog2(),
                    places: now.places,
                    first_way: 0,
                    way_count: ways.len() as u32,
                };
                self.nodes.push((end, node, tried));
                path.items.push(Item::Node(number));
                Numbered::Best(((x, y), size), number, numbered)
            }
        }
    }
}

/// When a device tries the blocks of a picture
pub struct Schedule {
    pub blocks: Vec<TrialBlock>,
    pub nodes: Vec<TrialNode>,
    pub ways: Vec<TrialWay>,
    pub items: Vec<u32>,
    pub steps: Vec<TrialStep>,
    pub places: usize,
    /// How many steps have to be complete for each superblock
    pub ends: Vec<usize>,
    shapes: Vec<Numbered>,
    /// The first block and node of each superblock, before they were sorted by steps
    first: Vec<[usize; 2]>,
    /// Where blocks and nodes went
    moved: [Vec<usize>; 2],
}

/// The numbers of the steps sorted, how many there are of each, and where each went
fn sort(steps: &[usize], count: usize) -> (Vec<usize>, Vec<usize>) {
    let mut starts = vec![0; count + 1];
    for step in steps {
        starts[step + 1] += 1;
    }
    for i in 0..count {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let place = |&step: &usize| {
        next[step] += 1;
        next[step] - 1
    };
    let moved = steps.iter().map(place).collect();
    (starts, moved)
}

/// The different modes in a word, which has the best one more often
fn modes(word: u32) -> impl Iterator<Item = u8> {
    let modes = word.to_le_bytes();
    (0..4).filter(move |&i| i == 0 || modes[i] != modes[0]).map(move |i| modes[i])
}

impl Schedule {
    /// `shapes` are those of all superblocks.
    pub fn new(planes: &[Plane; 3], shapes: &[Shape]) -> Self {
        let columns = planes[0].width / SUPERBLOCK;
        let position = |i: usize| (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
        let order = |(i, shape): (usize, &Shape)| {
            let mut order = Order::default();
            let mut now = Moment { ready: [[0; 16]; 16], coded: [0; 16], places: [NO_PLACE; 3] };
            let area = (position(i), BlockSize::B64X64);
            let mut path = Path::new();
            let numbered = order.add(planes, shape, area, &mut now, &mut path);
            // The chroma of the last block takes one more step, unless a node waited for it.
            let more = usize::from(!matches!(numbered, Numbered::Best(..)));
            (order, numbered, path.end + more)
        };
        let orders: Vec<_> = shapes.par_iter().enumerate().map(order).collect();

        // A superblock starts when those to the left and above are complete. Waiting for the one
        // above to the right too would take a third longer.
        let mut ends = vec![0; shapes.len()];
        let mut starts = Vec::with_capacity(shapes.len());
        for (i, (_, _, len)) in orders.iter().enumerate() {
            let left = if i % columns > 0 { ends[i - 1] } else { 0 };
            let above = i.checked_sub(columns).map_or(0, |above| ends[above]);
            starts.push(left.max(above));
            ends[i] = left.max(above) + len;
        }
        let count = ends.iter().copied().max().unwrap_or(0) + 1;

        // Ways take over the places of those that are complete.
        let mut uses: Vec<(usize, usize, usize)> = Vec::new();
        let mut first_places = Vec::with_capacity(shapes.len());
        for ((order, ..), start) in orders.iter().zip(&starts) {
            first_places.push(uses.len());
            let absolute = |&(first, last): &(usize, usize)| (start + first, start + last);
            for (first, last) in order.places.iter().map(absolute) {
                uses.push((first, last, uses.len()));
            }
        }
        let mut places = vec![0; uses.len()];
        uses.sort_unstable();
        let mut taken: BinaryHeap<Reverse<(usize, u32)>> = BinaryHeap::new();
        let mut place_count = 0;
        for (first, last, i) in uses {
            let free = taken.peek().is_some_and(|Reverse((last, _))| *last < first);
            let free = if free { taken.pop() } else { None };
            places[i] = free.map_or(place_count, |Reverse((_, place))| place);
            place_count = place_count.max(places[i] + 1);
            taken.push(Reverse((last, places[i])));
        }

        let mut first = Vec::with_capacity(shapes.len());
        let mut steps = [Vec::new(), Vec::new()];
        for ((order, ..), start) in orders.iter().zip(&starts) {
            first.push([steps[0].len(), steps[1].len()]);
            steps[0].extend(order.blocks.iter().map(|(step, _)| start + step));
            steps[1].extend(order.nodes.iter().map(|(step, ..)| start + step));
        }
        let [(block_steps, moved_blocks), (node_steps, moved_nodes)] =
            steps.each_ref().map(|steps| sort(steps, count));
        let mut blocks: Vec<Option<TrialBlock>> = vec![None; moved_blocks.len()];
        let mut nodes: Vec<Option<TrialNode>> = vec![None; moved_nodes.len()];
        let (mut ways, mut items, mut numbered) = (Vec::new(), Vec::new(), Vec::new());
        for (((order, shape, _), first), first_place) in
            orders.into_iter().zip(&first).zip(first_places)
        {
            let to_places = |own: [u32; 3]| {
                // The upper 8 bits are the position in the superblock.
                let place =
                    |own: u32| places[first_place + (own & 0xff_ffff) as usize] | own & 0xff00_0000;
                own.map(|own| if own == NO_PLACE { own } else { place(own) })
            };
            for (i, (_, mut block)) in order.blocks.into_iter().enumerate() {
                block.places = to_places(block.places);
                blocks[moved_blocks[first[0] + i]] = Some(block);
            }
            for (i, (_, mut node, tried)) in order.nodes.into_iter().enumerate() {
                node.places = to_places(node.places);
                node.first_way = ways.len() as u32;
                nodes[moved_nodes[first[1] + i]] = Some(node);
                for (mut way, own) in tried {
                    way.place = places[first_place + way.place as usize];
                    way.first_item = items.len() as u32;
                    ways.push(way);
                    items.extend(own.into_iter().map(|item| match item {
                        Item::Block(i) => moved_blocks[first[0] + i] as u32,
                        Item::Node(i) => (moved_blocks.len() + moved_nodes[first[1] + i]) as u32,
                    }));
                }
            }
            numbered.push(shape);
        }
        let step = |i: usize| TrialStep {
            blocks: block_steps[i]..block_steps[i + 1],
            nodes: node_steps[i]..node_steps[i + 1],
        };
        Self {
            blocks: blocks.into_iter().flatten().collect(),
            nodes: nodes.into_iter().flatten().collect(),
            ways,
            items,
            steps: (0..count).map(step).collect(),
            places: place_count as usize,
            ends,
            shapes: numbered,
            first,
            moved: [moved_blocks, moved_nodes],
        }
    }

    /// What is left to compare of a superblock. `lambda` is what a bit costs.
    pub fn planned(
        &self,
        output: &TrialOutput,
        superblock: usize,
        (lambda, fast): (f32, bool),
    ) -> Planned {
        let options = (lambda, if fast { crate::knob("K_MW", 1.0) as usize } else { MOST_WAYS[0] });
        self.best(output, &self.shapes[superblock], &self.first[superblock], options)
    }

    fn best(
        &self,
        output: &TrialOutput,
        shape: &Numbered,
        first: &[usize; 2],
        (lambda, most_ways): (f32, usize),
    ) -> Planned {
        match shape {
            Numbered::Block(area, number) => {
                let [luma, chroma] = output.chosen[self.moved[0][first[0] + number]];
                let luma = modes(luma).map(mode_and_angle).collect();
                // `None` is the mode of luma.
                let chroma = modes(chroma).map(|chroma| {
                    Some(match chroma {
                        0 => Chroma::Mode(mode::DC),
                        1 => Chroma::Mode(mode::SMOOTH),
                        2 => Chroma::Mode(mode::PAETH),
                        3 => Chroma::Mode(mode::V),
                        4 => Chroma::Mode(mode::H),
                        5 => return None,
                        6 => Chroma::FromLuma(Cfl::Derived),
                        direction => Chroma::FromLuma(Cfl::Multi(direction - 7)),
                    })
                });
                Planned::Block(*area, luma, chroma.collect())
            }
            Numbered::Parts(size, partition, bits, parts) => {
                let parts = parts
                    .iter()
                    .map(|part| self.best(output, part, first, (lambda, most_ways)))
                    .collect();
                Planned::Parts(*size, *partition, *bits, parts)
            }
            Numbered::Best(area, number, ways) => {
                let number = self.moved[1][first[1] + number];
                let first_way = self.nodes[number].first_way as usize;
                let cost = |i: usize| {
                    let way = &self.ways[first_way + i];
                    let items = &self.items[way.first_item as usize..][..way.item_count as usize];
                    let totals = items.iter().map(|&item| output.totals[item as usize]);
                    totals.sum::<f32>() + way.bits * lambda
                };
                let mut costs: Vec<_> = (0..ways.len()).map(|i| (cost(i), i)).collect();
                costs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let limit = MOST_LOSS * costs[0].0;
                costs.retain(|(cost, _)| *cost <= limit);
                costs.truncate(most_ways);
                let mut best = costs
                    .iter()
                    .map(|&(_, i)| self.best(output, &ways[i], first, (lambda, most_ways)));
                if costs.len() == 1 {
                    return best.next().expect("there is one");
                }
                Planned::Best(*area, best.collect())
            }
        }
    }
}
