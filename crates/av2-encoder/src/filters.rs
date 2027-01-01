//! Chooses the parameters of the in-loop filters by trying them.
<<<<<<< HEAD
use crate::{Result, squared_errors, visible};
use av2_bitstream::{CdefParams, CdefStrength, CodedFrame, FrameHeader};
=======
use crate::Result;
use av2_bitstream::{CdefParams, CdefStrength, CodedFrame, FrameHeader, GdfParams};
>>>>>>> c76af09 (Detail filter, and knobs for it and for interpolated pictures (measurement only))
use av2_decoder::{Stage, filter};
use av2_dsp::plane::Plane;
use av2_gpu::FilterTrials;
use rayon::prelude::*;
use std::sync::Arc;

/// Adds the filters to the header of a frame. `planes` are its samples without them. Also returns
/// the filtered samples and the squared errors of each plane. A device gets the same results.
pub fn choose(
    mut device: Option<&mut FilterTrials>,
    frame: &CodedFrame,
    planes: &[Plane; 3],
    source: &[Plane; 3],
) -> Result<(FrameHeader, [Plane; 3], [u64; 3])> {
    let mut header = FrameHeader::clone(&frame.header);
    let run = |planes: &[Plane], header: &FrameHeader| {
        let mut frame = frame.clone();
        frame.header = Arc::new(header.clone());
        filter(&frame, planes.to_vec(), &None, &mut |_, _| ()).planes
    };
    let visible = visible(&frame.sequence, &source[0]);
    // The squared errors of each plane for each header
    let on_host = |planes: &[Plane], headers: &[FrameHeader]| -> Vec<[u64; 3]> {
        let errors = |header: &FrameHeader| squared_errors(&run(planes, header), source, visible);
        headers.par_iter().map(errors).collect()
    };
    let best = |errors: &[[u64; 3]], planes: std::ops::Range<usize>| {
        let error = |i: &usize| errors[*i][planes.clone()].iter().sum::<u64>();
        (0..errors.len()).min_by_key(error).unwrap_or(0)
    };

    const DEBLOCK_DELTAS: [i32; 6] = [0, 1, -1, 2, -2, -4];
    let with_deblock = |deltas: [i32; 4]| {
        let mut header = header.clone();
        (header.deblock, header.deblock_delta_q, header.cdef) = ([true; 4], deltas, None);
        header
    };
    let headers = DEBLOCK_DELTAS.map(|delta| with_deblock([delta; 4]));
    let errors = match &mut device {
        Some(device) => {
            device.start(frame, planes, source, visible)?;
            device.errors(frame, None, &headers, Stage::Deblocking)?
        }
        None => on_host(planes, &headers),
    };
    let chosen: [usize; 3] = std::array::from_fn(|i| best(&errors, i..i + 1));
    let deltas = [chosen[0], chosen[0], chosen[1], chosen[2]].map(|i| DEBLOCK_DELTAS[i]);
    let deblocking = with_deblock(deltas);
    let deblocked = if device.is_some() { Vec::new() } else { run(planes, &deblocking) };

    // The primary strengths, then the secondary ones
    const PRIMARY: [u8; 9] = [0, 1, 2, 3, 4, 6, 8, 11, 15];
    let damping = 3 + (header.quant.base_q_idx / 64).clamp(0, 3) as u8;
    let with_cdef = |strength: CdefStrength| {
        let mut header = header.clone();
        header.deblock = [false; 4];
        header.cdef = Some(CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
        header
    };
    let mut strength = CdefStrength { y_pri: 0, y_sec: 0, uv_pri: 0, uv_sec: 0 };
    let headers = PRIMARY.map(|v| with_cdef(CdefStrength { y_pri: v, uv_pri: v, ..strength }));
    let errors = match &mut device {
        Some(device) => device.errors(frame, Some(&deblocking), &headers, Stage::Cdef)?,
        None => on_host(&deblocked, &headers),
    };
    strength.y_pri = PRIMARY[best(&errors, 0..1)];
    strength.uv_pri = PRIMARY[best(&errors, 1..3)];
    let secondary = [0, 1, 2, 4].map(|v| CdefStrength { y_sec: v, uv_sec: v, ..strength });
    let headers = secondary.map(with_cdef);
    let errors = match &mut device {
        Some(device) => device.errors(frame, None, &headers, Stage::Cdef)?,
        None => on_host(&deblocked, &headers),
    };
    // The strengths of luma do not change chroma.
    let (luma, chroma) = (best(&errors, 0..1), best(&errors, 1..3));
    strength.y_sec = secondary[luma].y_sec;
    strength.uv_sec = secondary[chroma].uv_sec;
    let mut errors = [errors[luma][0], errors[chroma][1], errors[chroma][2]];

    // The detail filter: the table, then the strength
    let with_detail = |pic_qc_idx: u8, pix_scale: i32| {
        let mut header = with_cdef(strength);
        header.gdf = Some(GdfParams { block_size: 128, per_block: false, pic_qc_idx, pix_scale });
        header
    };
    let mut detailed = None;
    if frame.sequence.enable_gdf && crate::plan::knob("GDF", 1.0) > 0.0 {
        let mut try_all = |headers: [FrameHeader; 4]| -> Result<usize> {
            let found = match &mut device {
                Some(device) => device.errors(frame, None, &headers, Stage::Restoration)?,
                None => on_host(&deblocked, &headers),
            };
            let index = best(&found, 0..1);
            if found[index][0] < errors[0] {
                errors[0] = found[index][0];
                detailed = Some(headers[index].clone());
            }
            Ok(index)
        };
        let table = try_all([0, 1, 2, 3].map(|table| with_detail(table, 2)))? as u8;
        try_all([1, 2, 3, 4].map(|scale| with_detail(table, scale)))?;
    }
    let chosen = detailed.unwrap_or_else(|| with_cdef(strength));

    let filtered = match &mut device {
        Some(device) => {
            let mut filtered = planes.to_vec();
            device.finish(frame, &chosen, &mut filtered, Stage::Restoration)?;
            filtered
        }
        None => run(&deblocked, &chosen),
    };
    header.gdf = chosen.gdf;
    let filtered = <[Plane; 3]>::try_from(filtered).expect("there are three planes");
    header.deblock = [true; 4];
    header.deblock_delta_q = deltas;
    let has_cdef = [strength.y_pri, strength.y_sec, strength.uv_pri, strength.uv_sec] != [0; 4];
    header.cdef =
        has_cdef.then(|| CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
    Ok((header, filtered, errors))
}
