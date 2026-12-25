//! Film grain models, sections 5.14 and 5.18.10.
use crate::{BitReader, ChromaFormat, Error, Result};
use std::sync::Arc;

/// MAX_FILM_GRAIN
const MAX_MODELS: usize = 8;
const MAX_POINTS: u32 = 14;

/// A piecewise linear scaling function: pairs of sample value and scale, with
/// increasing values.
pub type GrainPoints = Vec<(u8, u8)>;

/// How the scale of the grain of a chroma plane follows from the samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChromaMix {
    /// cb_mult - 128
    pub chroma: i32,
    /// cb_luma_mult - 128
    pub luma: i32,
    /// cb_offset - 256
    pub offset: i32,
}

/// film_grain_model()
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GrainModel {
    pub chroma_scaling_from_luma: bool,
    /// Points for Y, U and V.
    pub points: [GrainPoints; 3],
    /// ScalingShift
    pub scaling_shift: u32,
    pub ar_coeff_lag: usize,
    /// Coefficients of the autoregressive filters. Those of planes without grain are empty.
    pub ar_coeffs: [Vec<i8>; 3],
    pub ar_coeff_shift: u32,
    pub grain_scale_shift: u32,
    /// For U and V.
    pub mix: [ChromaMix; 2],
    pub overlap: bool,
    pub restricted_range: bool,
    /// fg_mc_identity
    pub identity_matrix: bool,
    /// Blocks have 32x32 instead of 16x16 luma samples.
    pub large_blocks: bool,
}

impl GrainModel {
    /// Whether the samples of a plane change.
    pub fn has_grain(&self, plane: usize) -> bool {
        !self.points[plane].is_empty() || plane > 0 && self.chroma_scaling_from_luma
    }

    fn parse(r: &mut BitReader, monochrome: bool) -> Result<Self> {
        let chroma_scaling_from_luma = !monochrome && r.flag()?;
        let mut model = Self { chroma_scaling_from_luma, ..Self::default() };
        let planes = if monochrome || chroma_scaling_from_luma { 1 } else { 3 };
        for points in &mut model.points[..planes] {
            *points = parse_points(r)?;
        }
        model.scaling_shift = r.f(2)? + 8;
        model.ar_coeff_lag = r.f(2)? as usize;
        let luma_count = 2 * model.ar_coeff_lag * (model.ar_coeff_lag + 1);
        // The last coefficient of chroma is for luma.
        let chroma_count = luma_count + usize::from(model.has_grain(0));
        for (plane, count) in [luma_count, chroma_count, chroma_count].into_iter().enumerate() {
            if model.has_grain(plane) {
                let bits = r.f(2)? + 5;
                let coeff = |_| Ok((r.f(bits)? as i32 - (1 << (bits - 1))) as i8);
                model.ar_coeffs[plane] = (0..count).map(coeff).collect::<Result<_>>()?;
            }
        }
        model.ar_coeff_shift = r.f(2)? + 6;
        model.grain_scale_shift = r.f(2)?;
        for (mix, points) in model.mix.iter_mut().zip(&model.points[1..]) {
            if !points.is_empty() {
                mix.chroma = r.f(8)? as i32 - 128;
                mix.luma = r.f(8)? as i32 - 128;
                mix.offset = r.f(9)? as i32 - 256;
            }
        }
        model.overlap = r.flag()?;
        model.restricted_range = r.flag()?;
        model.identity_matrix = model.restricted_range && r.flag()?;
        model.large_blocks = r.flag()?;
        Ok(model)
    }
}

fn parse_points(r: &mut BitReader) -> Result<GrainPoints> {
    let count = r.f(4)?;
    if count > MAX_POINTS {
        return Err(Error::Invalid("number of film grain points"));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let (value_bits, scale_bits) = (r.f(3)? + 1, r.f(2)? + 5);
    let mut points = GrainPoints::new();
    for _ in 0..count {
        let mut value = r.f(value_bits)?;
        if let Some(&(last, _)) = points.last() {
            if value == 0 {
                return Err(Error::Invalid("order of the film grain points"));
            }
            value += u32::from(last);
        }
        let value = value.try_into().map_err(|_| Error::Invalid("film grain point"))?;
        points.push((value, r.f(scale_bits)? as u8));
    }
    Ok(points)
}

/// The grain of one shown frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilmGrain {
    pub model: Arc<GrainModel>,
    /// grain_seed
    pub seed: u16,
}

/// The models that the stream has sent, with their chroma formats.
#[derive(Default)]
pub(crate) struct GrainModels([Option<(ChromaFormat, Arc<GrainModel>)>; MAX_MODELS]);

impl GrainModels {
    /// film_grain_obu()
    pub fn update(&mut self, payload: &[u8]) -> Result<()> {
        let r = &mut BitReader::new(payload);
        let update = r.f(MAX_MODELS as u32)?;
        let format = ChromaFormat::from_idc(r.uvlc()?)?;
        for (i, model) in self.0.iter_mut().enumerate() {
            if update >> i & 1 != 0 {
                let monochrome = format == ChromaFormat::Monochrome;
                *model = Some((format, Arc::new(GrainModel::parse(r, monochrome)?)));
            }
        }
        Ok(())
    }

    /// The part of film_grain_config() after apply_grain.
    pub fn config(&self, r: &mut BitReader, format: ChromaFormat) -> Result<FilmGrain> {
        match &self.0[r.f(3)? as usize] {
            Some((f, model)) if *f == format => {
                Ok(FilmGrain { model: model.clone(), seed: r.f(16)? as u16 })
            }
            _ => Err(Error::Invalid("film grain model")),
        }
    }
}
