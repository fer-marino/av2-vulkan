//! Chooses levels for trellis coded quantization: there are two sets of levels, half a step apart,
//! and whether the levels so far are even or odd says which of them comes next.
use av2_bitstream::{LevelBits, TCQ_NEXT_STATE};
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::transform::TxSize;

const STATES: usize = 8;
/// Stands for a path that has not begun
const NONE: usize = STATES;
/// Rows of a diagonal, and two more that are always 0
const ROWS: usize = 34;

/// Whether the state takes its level from the set with the half steps.
pub fn is_half(state: usize) -> bool {
    state >> 1 & 1 != 0
}

#[derive(Clone, Copy)]
struct Step {
    from: u8,
    level: u16,
}

pub struct Trellis<'a> {
    pub bits: &'a LevelBits,
    pub lambda: f32,
    /// The distance between levels of a set, for the first and the other coefficients
    pub steps: [f32; 2],
    /// The bits of the place of the last coefficient: the first one, and more with the logarithm of
    /// the diagonal
    pub last_bits: [f32; 2],
}

impl Trellis<'_> {
    /// Returns the levels with the least cost, and the cost compared to none, if it is less. Needs the last
    /// diagonal that may have a level.
    pub fn levels(&self, size: TxSize, coefs: &[f32], last: usize) -> Option<(f32, Vec<i32>)> {
        let (w, h) = size.coded_dims();
        let scan = scan(w.ilog2(), h.ilog2(), TxClass::TwoD);
        let place = |pos: u16| (usize::from(pos) % w, usize::from(pos) / w);
        let count = scan.iter().rposition(|&pos| place(pos).0 + place(pos).1 <= last)? + 1;
        let mut steps = vec![[Step { from: NONE as u8, level: 0 }; STATES]; count];
        let mut costs = [f32::INFINITY; STATES];
        // The levels of the last two diagonals of each path by row
        let mut near = [[[0u16; ROWS]; STATES + 1]; 2];
        let mut end = count;
        while end > 0 {
            let diagonal = place(scan[end - 1]).0 + place(scan[end - 1]).1;
            let start = scan[..end]
                .iter()
                .rposition(|&pos| place(pos).0 + place(pos).1 != diagonal)
                .map_or(0, |at| at + 1);
            // The path of each state at the start of the diagonal
            let mut origins: [usize; STATES] = std::array::from_fn(|state| state);
            let alive = costs.map(|cost| cost < f32::INFINITY);
            let position = self.last_bits[0] + self.last_bits[1] * (diagonal as f32 + 1.0).log2();
            for at in (start..end).rev() {
                let (x, y) = place(scan[at]);
                let step = self.steps[usize::from(diagonal > 0)];
                let value = coefs[y * w + x].abs() / step;
                let weight = step * step;
                let error = |half: bool, level: f32| {
                    let shown = if half && level > 0.0 { level - 0.5 } else { level };
                    weight * ((value - shown) * (value - shown) - value * value)
                };
                // The nearest even and odd level of each set
                let nearest = [false, true].map(|half| {
                    let below = (value + if half { 0.5 } else { 0.0 }).floor();
                    let pair = [below, below + 1.0];
                    let levels = if below as u32 & 1 == 0 { pair } else { [pair[1], pair[0]] };
                    levels.map(|level| (level, error(half, level)))
                });
                let size_index = LevelBits::size_index(size);
                let contexts: [_; STATES + 1] = std::array::from_fn(|path| {
                    let [one, two] = &near;
                    let (one, two) = (&one[path], &two[path]);
                    if path < STATES && !alive[path] {
                        return LevelBits::context(size_index, diagonal, 0, 0);
                    }
                    let most = if diagonal < 4 { 5 } else { 3 };
                    let three = [one[y], one[y + 1], two[y + 1]];
                    let sum = |values: &[u16], most: u16| {
                        values.iter().map(|v| u32::from((*v).min(most))).sum::<u32>()
                    };
                    let five = sum(&three, most) + sum(&[two[y], two[y + 2]], most);
                    LevelBits::context(size_index, diagonal, five, sum(&three, 5))
                });
                let mut next = [f32::INFINITY; STATES];
                let mut next_origins = [NONE; STATES];
                let mut add = |to: usize, cost: f32, origin: usize, step: Step| {
                    if cost < next[to] {
                        next[to] = cost;
                        next_origins[to] = origin;
                        steps[at][to] = step;
                    }
                };
                for state in 0..STATES {
                    if costs[state] == f32::INFINITY {
                        continue;
                    }
                    let half = usize::from(is_half(state));
                    let origin = origins[state];
                    let from = state as u8;
                    let bits =
                        |level: f32| self.bits.level(contexts[origin], half == 1, level as u32);
                    for (parity, (level, error)) in nearest[half].into_iter().enumerate() {
                        let to = TCQ_NEXT_STATE[state][parity].into();
                        let cost = costs[state] + error + self.lambda * bits(level);
                        add(to, cost, origin, Step { from, level: level as u16 });
                    }
                    if nearest[half][0].0 > 0.0 {
                        let cost = costs[state] + self.lambda * bits(0.0);
                        add(TCQ_NEXT_STATE[state][0].into(), cost, origin, Step { from, level: 0 });
                    }
                }
                // This may be the last coefficient.
                for (parity, (level, error)) in nearest[0].into_iter().enumerate() {
                    if level > 0.0 {
                        let bits = position
                            + self.bits.last(size_index, diagonal, (at, w * h), level as u32);
                        let step = Step { from: NONE as u8, level: level as u16 };
                        add(
                            TCQ_NEXT_STATE[0][parity].into(),
                            error + self.lambda * bits,
                            NONE,
                            step,
                        );
                    }
                }
                (costs, origins) = (next, next_origins);
            }
            let old = near[0];
            near = [[[0; ROWS]; STATES + 1]; 2];
            for state in (0..STATES).filter(|&state| costs[state] < f32::INFINITY) {
                near[1][state] = old[origins[state]];
                let mut from = state;
                for at in start..end {
                    let step = steps[at][from];
                    near[0][state][place(scan[at]).1] = step.level;
                    from = step.from.into();
                    if from == NONE {
                        break;
                    }
                }
            }
            end = start;
        }
        let (mut state, cost) =
            costs.into_iter().enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).expect("8 states");
        if cost >= 0.0 {
            return None;
        }
        let mut levels = vec![0; w * h];
        for (at, &pos) in scan[..count].iter().enumerate() {
            let step = steps[at][state];
            let level = i32::from(step.level);
            let pos = usize::from(pos);
            levels[pos] = if coefs[pos] < 0.0 { -level } else { level };
            state = step.from.into();
            if state == NONE {
                break;
            }
        }
        Some((cost, levels))
    }
}

/// Which coefficients have a level from the set with the half steps
pub fn halves(size: TxSize, levels: &[i32]) -> Vec<bool> {
    let (w, h) = size.coded_dims();
    let scan = scan(w.ilog2(), h.ilog2(), TxClass::TwoD);
    let mut state = 0;
    let mut halves = vec![false; w * h];
    for &pos in scan.iter().rev() {
        let pos = usize::from(pos);
        halves[pos] = is_half(state);
        state = TCQ_NEXT_STATE[state][levels[pos] as usize & 1].into();
    }
    halves
}
