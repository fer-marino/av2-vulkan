//! Chooses the parameters of the in-loop filters by trying them.
use crate::Result;
use av2_bitstream::{CdefParams, CdefStrength, CodedFrame, FrameHeader};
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
    // The squared errors of each plane for each header
    let on_host = |planes: &[Plane], headers: &[FrameHeader]| -> Vec<[u64; 3]> {
        let errors = |header: &FrameHeader| {
            let filtered = run(planes, header);
            std::array::from_fn(|i| squared_errors(&filtered[i], &source[i]))
        };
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
    let few = std::env::var_os("K_FI").is_some();
    let headers = DEBLOCK_DELTAS.map(|delta| with_deblock([delta; 4]));
    let headers = &headers[..if few { 3 } else { 6 }];
    let errors = match &mut device {
        Some(device) => {
            device.start(frame, planes, source)?;
            device.errors(frame, None, headers, Stage::Deblocking)?
        }
        None => on_host(planes, headers),
    };
    let chosen: [usize; 3] = std::array::from_fn(|i| best(&errors, i..i + 1));
    let deltas = [chosen[0], chosen[0], chosen[1], chosen[2]].map(|i| DEBLOCK_DELTAS[i]);
    let deblocking = with_deblock(deltas);
    let deblocked = if device.is_some() { Vec::new() } else { run(planes, &deblocking) };

    // The primary strengths, then the secondary ones
    let all_primary: &[u8] = if few { &[0, 1, 2, 4, 8] } else { &[0, 1, 2, 3, 4, 6, 8, 11, 15] };
    let damping = 3 + (header.quant.base_q_idx / 64).clamp(0, 3) as u8;
    let with_cdef = |strength: CdefStrength| {
        let mut header = header.clone();
        header.deblock = [false; 4];
        header.cdef = Some(CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
        header
    };
    let mut strength = CdefStrength { y_pri: 0, y_sec: 0, uv_pri: 0, uv_sec: 0 };
    let headers: Vec<_> = (all_primary.iter())
        .map(|&v| with_cdef(CdefStrength { y_pri: v, uv_pri: v, ..strength }))
        .collect();
    let errors = match &mut device {
        Some(device) => device.errors(frame, Some(&deblocking), &headers, Stage::Cdef)?,
        None => on_host(&deblocked, &headers),
    };
    strength.y_pri = all_primary[best(&errors, 0..1)];
    strength.uv_pri = all_primary[best(&errors, 1..3)];
    let secondary = [0, 1, 2, 4].map(|v| CdefStrength { y_sec: v, uv_sec: v, ..strength });
    let headers = secondary.map(with_cdef);
    let headers = &headers[..if few { 3 } else { 4 }];
    let errors = match &mut device {
        Some(device) => device.errors(frame, None, headers, Stage::Cdef)?,
        None => on_host(&deblocked, headers),
    };
    // The strengths of luma do not change chroma.
    let (luma, chroma) = (best(&errors, 0..1), best(&errors, 1..3));
    strength.y_sec = secondary[luma].y_sec;
    strength.uv_sec = secondary[chroma].uv_sec;
    let errors = [errors[luma][0], errors[chroma][1], errors[chroma][2]];

    let filtered = match &mut device {
        Some(device) => {
            let mut filtered = planes.to_vec();
            device.finish(frame, &with_cdef(strength), &mut filtered, Stage::Cdef)?;
            filtered
        }
        None => run(&deblocked, &with_cdef(strength)),
    };
    let filtered = <[Plane; 3]>::try_from(filtered).expect("there are three planes");
    header.deblock = [true; 4];
    header.deblock_delta_q = deltas;
    let has_cdef = [strength.y_pri, strength.y_sec, strength.uv_pri, strength.uv_sec] != [0; 4];
    header.cdef =
        has_cdef.then(|| CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
    Ok((header, filtered, errors))
}

pub fn squared_errors(a: &Plane, b: &Plane) -> u64 {
    let rows = a.data.chunks(a.stride).zip(b.data.chunks(b.stride)).take(b.height);
    let square = |(a, b): (&u16, &u16)| u64::from(a.abs_diff(*b)).pow(2);
    rows.map(|(a, b_row)| a.iter().zip(&b_row[..b.width]).map(square).sum::<u64>()).sum()
}
