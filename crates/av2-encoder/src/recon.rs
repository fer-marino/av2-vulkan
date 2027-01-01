//! Quantizes the difference between a prediction and the source.
use crate::analysis;
use crate::transform::{Residual, coefficient_scale, energy};
use crate::trellis::{self, Trellis};
use av2_bitstream::{FrameHeader, LevelBits, LumaTransform, transform_types};
use av2_dsp::intra::{Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::secondary::{self, Secondary};
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};
use av2_gpu::PlanNumbers;

/// The quantizers of a frame.
pub struct Quantizers {
    /// The distance between levels, for the DC and AC coefficients of each plane, in units of
    /// the specification
    steps: [[u32; 2]; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    /// How much squared errors count in each plane
    weights: [f32; 3],
    max: i32,
    /// Trellis coded quantization for luma
    tcq: bool,
    is_key: bool,
    /// For luma
    bits: Option<LevelBits>,
    /// See [`Self::set_visible`]
    visible: [usize; 2],
}

/// Coefficients of the specification have 8 times the size of orthonormal ones, and quantizers
/// 8 times that of coefficients.
const STEP_SCALE: f32 = 64.0;

/// The squared error that one bit is worth, for a quantizer step of one.
pub const LAMBDA: f32 = 0.085;

/// How many bits the last coefficient takes: its level, and its position by the logarithm of the
/// diagonal, for luma and chroma
const LAST_BITS: [f32; 2] = [1.5, 2.0];
const POSITION_BITS: [[f32; 2]; 2] = [[3.1, 1.25], [1.2, 2.0]];
/// How many bits it takes to say that there are no coefficients
const EMPTY_BITS: f32 = 0.5;

/// Transform types of the specification: that with DCTs, and the last one without identities
const DCT: u8 = 0;
const ADST: u8 = 3;
const LAST_TX_TYPE: u8 = 8;

/// The quantized coefficients of a block
#[derive(Clone, Debug)]
pub struct Levels {
    pub values: Vec<i32>,
    tx_type: u8,
    /// Whether the data driven transforms take the place of the ADSTs, as in all inter blocks
    ddt: bool,
    secondary: Option<Secondary>,
    /// What says so in the stream, for luma
    pub luma: Option<LumaTransform>,
    /// What [`Quantizers::finish`] still has to quantize
    coefs: Vec<f32>,
}

impl Quantizers {
    pub fn new(header: &FrameHeader, q_index: i32, lambda: f32) -> Self {
        let quant = &header.quant;
        let q = |delta: i32| quant.quantizer(q_index, delta) as u32;
        let steps = std::array::from_fn(|i| [q(quant.dc_delta[i]), q(quant.ac_delta[i])]);
        let step = steps[0][1] as f32 / STEP_SCALE;
        let bit_depth = if quant.max_q > 255 { 10 } else { 8 };
        let chroma = step * step / (steps[1][1] as f32 / STEP_SCALE).powi(2);
        let weights = [1.0, chroma, chroma];
        Self {
            steps,
            weights,
            lambda: lambda * step * step,
            max: 1 << (7 + bit_depth),
            bits: None,
            tcq: header.allow_tcq,
            is_key: header.inter.is_none(),
            visible: [usize::MAX; 2],
        }
    }

    /// Only errors within this width and height in luma samples count.
    pub fn set_visible(&mut self, visible: [usize; 2]) {
        self.visible = visible;
    }

    /// Whether the last sample of a luma block that ends here is outside of what is shown
    pub fn is_hidden(&self, end: (usize, usize)) -> bool {
        end.0 > self.visible[0] || end.1 > self.visible[1]
    }

    /// [`analysis::residual`] of a block, without what nobody sees
    pub fn residual(
        &self,
        plane: usize,
        source: &Plane,
        predicted: &Plane,
        site: &Site,
    ) -> Vec<f32> {
        let mut residual = analysis::residual(source, predicted, site);
        self.hide(plane, (site.x, site.y), site.w, &mut residual);
        residual
    }

    /// Sets the residual of a block to 0 where nobody sees it.
    pub fn hide(&self, plane: usize, (x, y): (usize, usize), w: usize, residual: &mut [f32]) {
        let [right, bottom] = self.visible.map(|v| v.div_ceil(1 << usize::from(plane > 0)));
        if x + w <= right && y + residual.len() / w <= bottom {
            return;
        }
        for (y, row) in (y..).zip(residual.chunks_mut(w)) {
            let shown = if y < bottom { right.saturating_sub(x).min(w) } else { 0 };
            row[shown..].fill(0.0);
        }
    }

    pub fn set_bits(&mut self, bits: LevelBits) {
        self.bits = Some(bits);
    }

    /// The distance between levels of the AC coefficients of luma
    pub fn step(&self) -> f32 {
        self.steps[0][1] as f32 / STEP_SCALE
    }

    /// What the device needs to estimate costs. The references are missing.
    pub fn numbers(&self) -> PlanNumbers {
        let steps = std::array::from_fn(|w| {
            std::array::from_fn(|h| {
                let size = TxSize::all().find(|size| size.dims() == (4 << w, 4 << h));
                [0, 1, 2].map(|plane| size.map_or([1.0; 2], |s| self.orthonormal_steps(plane, s)))
            })
        });
        PlanNumbers {
            steps,
            weights: self.weights,
            lambda: self.lambda,
            lambda_root: self.lambda.sqrt(),
            single_bits: [0.0; 8],
            tip_bits: 0.0,
            pair_bits: [[0.0; 8]; 8],
            past: [0.0; 8],
            intra_bits: 0.0,
            intra_most: 0.0,
            divided_bits: 0.0,
            warp_bits: 0.0,
            most_loss: crate::plan::NO_LIMIT,
            visible: self.visible.map(|v| v.min(1 << 30) as i32),
        }
    }

    fn shift(size: TxSize) -> u32 {
        let (w, h) = size.dims();
        3 + u32::from(w * h > 256) + u32::from(w * h > 1024)
    }

    /// The distance between levels for the DC and the AC coefficients, for orthonormal ones.
    fn orthonormal_steps(&self, plane: usize, size: TxSize) -> [f32; 2] {
        let scale = coefficient_scale(size) * (1u32 << Self::shift(size)) as f32;
        self.steps[plane].map(|step| step as f32 / scale)
    }

    /// Chooses the levels of a residual so that the squared errors and the approximate bits, for
    /// which `lambda` is the exchange rate, cost least. Returns no levels if zeros are best.
    pub fn code(&self, plane: usize, size: TxSize, residual: &[f32]) -> (f32, Option<Levels>) {
        let empty = self.empty_cost(plane, residual);
        // One coefficient takes this many bits.
        let least = POSITION_BITS[plane.min(1)][0] + LAST_BITS[0] + EMPTY_BITS;
        if empty < least * self.lambda {
            return (empty, None);
        }
        let mut residual = Residual::new(size, residual);
        let coefs = residual.forward((Tx1d::Dct, Tx1d::Dct));
        let (cost, levels) = self.levels(plane, size, &coefs, residual.lost, empty);
        let levels = levels.map(|values| Levels {
            values,
            tx_type: DCT,
            ddt: false,
            secondary: None,
            luma: None,
            coefs: Vec::new(),
        });
        if cost < empty { (cost, levels) } else { (empty, None) }
    }

    /// [`Self::code`] for luma, with the best type of transform. `intra` are the mode and the
    /// angle of a block with intra prediction.
    pub fn code_luma(
        &self,
        size: TxSize,
        intra: Option<(u8, i8)>,
        residual: &[f32],
    ) -> (f32, Option<Levels>) {
        let empty = self.empty_cost(0, residual);
        let mut best: (f32, Option<Levels>) = (empty, None);
        let mut best_more = 0.0;
        // Coefficients would take more bits than this.
        if empty < 6.0 * self.lambda {
            return best;
        }
        let steps = self.orthonormal_steps(0, size);
        let mut residual = Residual::new(size, residual);
        let lost = residual.lost;
        let ddt = intra.is_none();
        for (tx_type, symbols) in transform_types(size, intra) {
            let kind = TxKind::from_tx_type(tx_type.into(), size, ddt);
            let Some(TxKind::Lossy { row, col }) = kind.filter(|_| tx_type <= LAST_TX_TYPE) else {
                continue;
            };
            let coefs = residual.forward((row, col));
            let type_bits = if tx_type == DCT { 1.0 } else { 4.0 };
            let mut consider =
                |coefs: &[f32], lost: f32, secondary: Option<Secondary>, has: Option<usize>| {
                    let bits = type_bits + if secondary.is_some() { 4.0 } else { 0.5 };
                    let bits = self.lambda * bits;
                    let (cost, levels) = self.levels(0, size, coefs, lost, best.0 - bits);
                    let cost = cost + bits;
                    let Some(values) = levels.filter(|_| cost < best.0) else { return };
                    // Intra blocks with only the first coefficient always have the DCT.
                    let is_simple = tx_type == DCT && secondary.is_none();
                    if is_simple || intra.is_none() || values[1..].iter().any(|&v| v != 0) {
                        let secondary_symbols = has.map(|count| match secondary {
                            Some(secondary) => (secondary.kind, secondary.set, count),
                            None => (0, 0, count),
                        });
                        let luma = Some(LumaTransform { symbols, secondary: secondary_symbols });
                        let coefs = if self.tcq { coefs.to_vec() } else { Vec::new() };
                        best_more = lost + bits;
                        best =
                            (cost, Some(Levels { values, tx_type, ddt, secondary, luma, coefs }));
                    }
                };
            let adst = tx_type == ADST;
            let mode = intra.filter(|(mode, _)| *mode != mode::PAETH && (tx_type == DCT || adst));
            let Some((mode, delta)) = mode else {
                consider(&coefs, lost, None, None);
                continue;
            };
            let count = secondary::count(size, adst);
            consider(&coefs, lost, None, Some(count));
            let mode = mode::angle(mode, delta)
                .map_or(mode, |angle| mode::wide_angle(mode, size.dims(), angle).0);
            // The one that seems to keep most with few coefficients. Sets are ordered by how
            // likely they are for the mode.
            let mut found = Vec::new();
            for set in 0..if adst { 4 } else { 2 } {
                for kind in 1..=3 {
                    let secondary = Secondary { kind, set, adst, mode };
                    let coefs = secondary::coefficients(size, &secondary, &coefs);
                    let value = |v: &f32| (v * v - 5.0 * self.lambda).max(0.0);
                    let gain: f32 =
                        coefs.iter().filter(|v| v.abs() > 0.6 * steps[1]).map(value).sum();
                    found.push((gain, secondary));
                }
            }
            let best = found.iter().max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, secondary)) = best {
                let (coefs, more) = secondary::forward(size, secondary, &coefs);
                consider(&coefs, lost + more, Some(*secondary), Some(count));
            }
        }
        if self.is_key
            && let (_, Some(levels)) = &mut best
        {
            // Key frames have few trials, so these can have their final levels.
            let (coefs, more) = (std::mem::take(&mut levels.coefs), best_more);
            if !coefs.is_empty() {
                let (cost, found) = self.final_levels(size, intra.is_some(), levels, &coefs);
                let cost = cost + energy(&coefs) + more + self.lambda * EMPTY_BITS;
                match found.filter(|_| cost < empty) {
                    Some(values) => {
                        levels.values = values;
                        best.0 = cost;
                    }
                    None => return (empty, None),
                }
            }
        }
        best
    }

    /// Chooses the final levels of a luma block, which trellis coded quantization needs. Those before
    /// are only good for comparisons.
    pub fn finish(&self, size: TxSize, is_intra: bool, levels: &mut Option<Levels>) {
        let Some(found) = levels.as_mut().filter(|found| !found.coefs.is_empty()) else { return };
        let coefs = std::mem::take(&mut found.coefs);
        match self.final_levels(size, is_intra, found, &coefs).1 {
            Some(values) => found.values = values,
            None => *levels = None,
        }
    }

    /// The levels for trellis coded quantization, and their cost compared to none
    fn final_levels(
        &self,
        size: TxSize,
        is_intra: bool,
        levels: &Levels,
        coefs: &[f32],
    ) -> (f32, Option<Vec<i32>>) {
        // See code_luma().
        let is_simple = levels.tx_type == DCT && levels.secondary.is_none();
        let found = self
            .trellis(size, coefs)
            .filter(|(_, values)| is_simple || !is_intra || values[1..].iter().any(|&v| v != 0));
        found.map_or((0.0, None), |(cost, values)| (cost, Some(values)))
    }

    fn trellis(&self, size: TxSize, coefs: &[f32]) -> Option<(f32, Vec<i32>)> {
        let steps = self.orthonormal_steps(0, size);
        let w = size.coded_dims().0;
        let may_be_last = |&at: &usize| coefs[at].abs() >= 0.5 * steps[usize::from(at > 0)];
        let last = (0..coefs.len()).filter(may_be_last).map(|at| at % w + at / w).max()?;
        let trellis = Trellis {
            bits: self.bits.as_ref().expect("set before"),
            lambda: self.lambda * TRELLIS_LAMBDA[usize::from(!self.is_key)],
            steps,
            last_bits: POSITION_BITS[0],
        };
        trellis.levels(size, coefs, last)
    }

    /// Chooses the levels of coefficients. Also returns the cost, which includes the squared errors
    /// `lost`. There are none if the cost is above `limit`.
    fn levels(
        &self,
        plane: usize,
        size: TxSize,
        coefs: &[f32],
        lost: f32,
        limit: f32,
    ) -> (f32, Option<Vec<i32>>) {
        let steps = self.orthonormal_steps(plane, size);
        // Each coefficient costs at least its square or the bits of a level.
        let weight = self.weights[plane];
        let most = LEAST_LEVEL_BITS * self.lambda;
        let mut sums = [0.0f32; 8];
        let (parts, rest) = coefs.as_chunks::<8>();
        for part in parts {
            for (sum, v) in sums.iter_mut().zip(part) {
                *sum += (weight * v * v).min(most);
            }
        }
        debug_assert!(rest.is_empty());
        let least = sums.iter().sum::<f32>() + weight * lost + self.lambda * EMPTY_BITS;
        if 0.9999 * least >= limit {
            return (f32::INFINITY, None);
        }
        // The last diagonal with a level
        let (w, h) = size.coded_dims();
        let mut last = (coefs[0].abs() >= 0.5 * steps[0]).then_some(0);
        for (y, row) in coefs.chunks_exact(w).enumerate() {
            for (part, coefs) in row.as_chunks::<4>().0.iter().enumerate().rev() {
                let is_level = [0, 1, 2, 3].map(|i| coefs[i].abs() >= 0.5 * steps[1]);
                if is_level != [false; 4] {
                    let x = 4 * part + is_level.iter().rposition(|&v| v).unwrap_or(0);
                    if x + y > 0 {
                        last = last.max(Some(x + y));
                    }
                    break;
                }
            }
        }
        let Some(last) = last else { return (f32::INFINITY, None) };
        let exact = self.bits.as_ref().filter(|_| plane == 0 && self.is_key);
        let size_index = LevelBits::size_index(size);
        // Two more columns and rows make sure that there are neighbours.
        let stride = w + 2;
        let mut levels = vec![0i32; stride * (h + 2)];
        // Relative to a residual without coefficients
        let mut cost = 0.0f32;
        let mut has_levels = false;
        // How much more than in `least` the coefficients so far cost without levels
        let mut excess = 0.0f32;
        for diagonal in (0..=last).rev() {
            // Zeros up to here are the only way to pay less than `cost` for them.
            if 0.9999 * (least + excess + cost.min(0.0)) >= limit {
                return (f32::INFINITY, None);
            }
            for y in (diagonal + 1).saturating_sub(w)..h.min(diagonal + 1) {
                let x = diagonal - y;
                let coef = coefs[y * w + x].abs();
                let step = steps[usize::from(x + y > 0)];
                let scaled = coef / step;
                excess += (weight * coef * coef - most).max(0.0);
                if !has_levels && scaled < 0.5 {
                    continue;
                }
                let at = y * stride + x;
                let near = 2 * (levels[at + 1] + levels[at + stride])
                    + levels[at + stride + 1]
                    + levels[at + 2]
                    + levels[at + 2 * stride];
                let costs = LevelCosts::new(diagonal, near);
                let context = exact.map(|_| {
                    let most = if diagonal < 4 { 5 } else { 3 };
                    let three = [levels[at + 1], levels[at + stride], levels[at + stride + 1]];
                    let two = [levels[at + 2], levels[at + 2 * stride]];
                    let sum = |values: &[i32], most: i32| {
                        values.iter().map(|v| (*v).min(most) as u32).sum::<u32>()
                    };
                    let five = sum(&three, most) + sum(&two, most);
                    LevelBits::context(size_index, diagonal, five, sum(&three, 5))
                });
                let bits_of = |level: f32| match (exact, context) {
                    (Some(exact), Some(context)) => exact.level(context, false, level as u32),
                    _ => costs.bits(level),
                };
                // One is farther away, and takes more bits.
                if scaled < 0.5 {
                    cost += self.lambda * bits_of(0.0);
                    continue;
                }
                let price = |level: f32, bits: f32| {
                    let error = (scaled - level) * step;
                    weight * (error * error - coef * coef) + self.lambda * bits
                };
                let floor = scaled.floor();
                let zero = price(0.0, bits_of(0.0));
                let mut best = if has_levels { (zero, 0.0) } else { (f32::INFINITY, 0.0) };
                for level in [floor, floor + 1.0] {
                    if level > 0.0 && (level <= floor || scaled - floor > 0.3) {
                        let price = price(level, bits_of(level));
                        if price < best.0 {
                            best = (price, level);
                        }
                    }
                }
                if best.1 == 0.0 {
                    cost += zero;
                    continue;
                }
                // This may be better as the last coefficient, with zeros behind it.
                let position = (diagonal as f32 + 1.0).log2();
                let [first, more] = POSITION_BITS[plane.min(1)];
                let level = match exact {
                    // About the place in the scan
                    Some(exact) => exact.last(
                        size_index,
                        diagonal,
                        (diagonal * (diagonal + 1) / 2 + y, w * h),
                        best.1 as u32,
                    ),
                    None => LAST_BITS[0] + LAST_BITS[1] * (best.1 - 1.0).min(6.0),
                };
                let alone = price(best.1, first + more * position + level);
                if !has_levels || alone < cost + best.0 {
                    levels.fill(0);
                    cost = alone;
                    has_levels = true;
                } else {
                    cost += best.0;
                }
                levels[at] = best.1 as i32;
            }
        }
        if !has_levels || cost >= 0.0 {
            return (f32::INFINITY, None);
        }
        let mut result = Vec::with_capacity(w * h);
        for (levels, coefs) in levels.chunks(stride).zip(coefs.chunks(w)) {
            let signed = |(&level, &coef): (&i32, &f32)| if coef < 0.0 { -level } else { level };
            result.extend(levels.iter().zip(coefs).map(signed));
        }
        let distortion = weight * (energy(coefs) + lost);
        (distortion + cost + self.lambda * EMPTY_BITS, Some(result))
    }

    /// Adds the residual to the prediction.
    pub fn add_residual(
        &self,
        target: &mut Plane,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        levels: &Option<Levels>,
    ) {
        let Some(levels) = levels else { return };
        let bit_depth = if self.max > 1 << 15 { 10 } else { 8 };
        debug_assert!(levels.coefs.is_empty());
        let tcq = self.tcq && levels.luma.is_some();
        let mut coefs = if tcq {
            self.dequantize_halves(size, &levels.values)
        } else {
            self.dequantize(plane, size, &levels.values)
        };
        if let Some(secondary) = &levels.secondary {
            secondary::inverse(size, secondary, bit_depth, &mut coefs);
        }
        let kind =
            TxKind::from_tx_type(levels.tx_type.into(), size, levels.ddt).expect("was used before");
        let stride = target.stride;
        inverse_add(size, kind, bit_depth, &coefs, target.block_mut(x, y), stride);
    }

    /// The cost of a frame by the squared errors of each plane.
    pub fn frame_cost(&self, errors: [u64; 3], bytes: usize) -> f32 {
        let errors = errors.iter().zip(self.weights).map(|(&error, weight)| error as f32 * weight);
        errors.sum::<f32>() + self.lambda * 8.0 * bytes as f32
    }

    /// The cost of a block without coefficients.
    fn empty_cost(&self, plane: usize, residual: &[f32]) -> f32 {
        self.weights[plane] * energy(residual) + self.lambda * EMPTY_BITS
    }

    /// The dequantization of section 7.14.4.
    fn dequantize(&self, plane: usize, size: TxSize, levels: &[i32]) -> Vec<i32> {
        let shift = Self::shift(size);
        let dequantize = |(pos, level): (usize, &i32)| {
            let step = self.steps[plane][usize::from(pos > 0)];
            let product = level.unsigned_abs().wrapping_mul(step) & 0xff_ffff;
            let value = ((product + 4) >> shift) as i32;
            (if *level < 0 { -value } else { value }).clamp(-self.max, self.max - 1)
        };
        levels.iter().enumerate().map(dequantize).collect()
    }

    /// The same with trellis coded quantization.
    fn dequantize_halves(&self, size: TxSize, levels: &[i32]) -> Vec<i32> {
        let halves = trellis::halves(size, levels);
        let doubled = |(level, half): (&i32, bool)| (2 * level.abs() - i32::from(half)).max(0);
        let shift = Self::shift(size) + 1;
        let dequantize = |(pos, (level, half)): (usize, (&i32, bool))| {
            let step = self.steps[0][usize::from(pos > 0)];
            let product = (doubled((level, half)) as u32).wrapping_mul(step) & 0xff_ffff;
            let value = ((product + 4) >> shift) as i32;
            (if *level < 0 { -value } else { value }).clamp(-self.max, self.max - 1)
        };
        levels.iter().zip(halves).enumerate().map(dequantize).collect()
    }
}

/// How much lambda counts in the choice of the final levels, for key frames and others. Measured with
/// two clips.
const TRELLIS_LAMBDA: [f32; 2] = [0.8, 1.2];

/// The fewest bits of a level other than 0 in [`LEVEL_BITS`]
const LEAST_LEVEL_BITS: f32 = 2.44;

/// About how many bits the levels 0, 1 and 2 take, and each more, measured with streams of this
/// encoder. By the sum of the levels around with twice the weight for the nearest two: 0, 1,
/// 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32 and more. First for the first four diagonals.
const LEVEL_BITS: [[[f32; 4]; 8]; 2] = [
    [
        [0.4, 3.2, 7.0, 2.7],
        [1.0, 2.5, 4.5, 2.3],
        [1.0, 2.45, 4.4, 2.3],
        [1.1, 2.47, 4.1, 1.8],
        [1.65, 2.56, 3.55, 1.15],
        [2.95, 3.1, 3.55, 0.6],
        [3.9, 3.9, 4.1, 0.2],
        [4.4, 4.6, 4.5, 0.3],
    ],
    [
        [0.16, 4.3, 9.0, 2.5],
        [0.65, 2.73, 5.4, 2.5],
        [0.66, 2.7, 5.2, 2.5],
        [0.82, 2.6, 4.8, 2.2],
        [1.43, 2.44, 3.7, 1.4],
        [2.6, 3.08, 3.5, 0.6],
        [3.0, 3.4, 3.6, 0.4],
        [3.5, 4.0, 4.0, 0.3],
    ],
];

struct LevelCosts(&'static [f32; 4]);

impl LevelCosts {
    fn new(diagonal: usize, near: i32) -> Self {
        let class = match near {
            0..=2 => near as usize,
            _ => ((near - 1).ilog2() as usize + 2).min(7),
        };
        Self(&LEVEL_BITS[usize::from(diagonal >= 4)][class])
    }

    fn bits(&self, level: f32) -> f32 {
        let [zero, one, two, more] = *self.0;
        match level {
            0.0 => zero,
            1.0 => one,
            _ => two + more * (level - 2.0).min(4.0) + (level - 5.0).max(1.0).log2() * 1.5,
        }
    }
}
