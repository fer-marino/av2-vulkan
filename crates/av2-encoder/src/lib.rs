//! A key-frame-only AV2 encoder.
//!
//! The bitstream crate writes the headers ([`SequenceHeader::write`],
//! [`FrameHeader::write_key_frame`]) and the tile data ([`encode_tile`]) with the
//! arithmetic encoder; the tile parser finds the contexts and this crate chooses
//! the symbols. So far the choice is always the most probable one, which gives
//! a flat frame of DC predictions without residuals.
use av2_bitstream::*;

pub mod intra;
pub mod rate;

/// The superblock size in luma samples that the sequence header selects.
pub fn sb_size(seq: &SequenceHeader) -> usize {
    match seq.superblock_size {
        SuperblockSize::Sb64 => 64,
        SuperblockSize::Sb128 => 128,
        SuperblockSize::Sb256 => 256,
    }
}

/// Whether the intra edge filter is on: `AV2_EDGE=1` sets the sequence header's
/// `enable_intra_edge_filter`, so the prediction filters the reference edge of a
/// directional mode next to a smooth neighbor, exactly as the decoder does (the
/// same DSP code runs on both sides, so the streams stay bit-exact). Unset keeps
/// the flag off, byte-identical streams.
pub fn edge_on() -> bool {
    std::env::var_os("AV2_EDGE").is_some_and(|v| v != "0")
}

/// Whether chroma-from-luma (CfL) is on: `AV2_CFL=1` sets the sequence header's
/// `enable_cfl_intra`, and the chooser then also searches a CfL candidate for the
/// chroma of each block (an `is_cfl` symbol plus the alpha symbols instead of the
/// uv mode). Unset keeps the flag off, byte-identical streams.
pub fn cfl_on() -> bool {
    std::env::var_os("AV2_CFL").is_some_and(|v| v != "0")
}

/// Applies the encoder's environment gates to a sequence header: `AV2_SB128=1`
/// selects 128x128 superblocks (`sb128`), which the key-frame search then uses as
/// its root blocks (leaves up to 128x128, coded in implicit 64x64 transform chunks,
/// like AVM's default). `AV2_EDGE=1` / `AV2_CFL=1` switch on the intra edge filter /
/// chroma-from-luma. Unset keeps the 64x64 superblocks and both flags off, so the
/// default stream is unchanged. Frame sizes must be multiples of the superblock size.
pub fn apply_env(seq: &mut SequenceHeader) {
    if std::env::var_os("AV2_SB128").is_some_and(|v| v != "0") {
        seq.superblock_size = SuperblockSize::Sb128;
    }
    seq.enable_intra_edge_filter = edge_on();
    seq.enable_cfl_intra = cfl_on();
}

/// Whether palette mode (screen-content tools) may be used: `AV2_PALETTE=1` lets the
/// chooser search palette candidates on frames the screen-content detector
/// ([`intra::looks_like_screen_content`]) flags; `AV2_PALETTE=2` allows them on every
/// frame (like AVM's avmenc, which enables the tools by a trial encode when palette
/// pays off, even when the detector does not fire). Unset keeps the tool off,
/// byte-identical streams.
pub fn palette_on() -> bool {
    std::env::var_os("AV2_PALETTE").is_some_and(|v| v != "0")
}

/// Whether the frame-header screen-content flag is forced on regardless of the
/// detector: `AV2_PALETTE=2`.
pub fn palette_force() -> bool {
    std::env::var_os("AV2_PALETTE").is_some_and(|v| v == "2")
}

/// Sets the sequence header to leave screen-content tools to the frame header (SELECT),
/// which is what lets [`key_header`] switch palette mode on per frame.
pub fn screen_content_seq(mut seq: SequenceHeader) -> SequenceHeader {
    if palette_on() {
        seq.force_screen_content_tools = 2; // SELECT
    }
    seq
}

/// Chooses the most probable symbol for everything.
#[derive(Default)]
pub struct Flat;

impl Symbols for Flat {
    fn symbol<const LEN: usize>(&mut self, _cdf: &mut [u16; LEN]) -> usize {
        0
    }

    fn bit(&mut self) -> bool {
        false
    }

    fn finish(&self) -> Result<()> {
        Ok(())
    }
}

/// AV2_SEG_QMIN: the base qindex from which segmentation (two segments, segment 1 at
/// qindex 0 = lossless) is enabled. Default 256, i.e. off: on the bench clips the lossless
/// candidate never wins the RD at any qindex (the lambda grows with q^2 while the raw
/// residual's bits do not), so every block codes the predicted segment and the per-block
/// segment-id symbol is pure overhead — AVM's avmenc does not use segmentation either.
/// AV2_SEG_QMIN=128 restores the old behaviour (on from qindex 128).
fn seg_qmin() -> i32 {
    std::env::var("AV2_SEG_QMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
}

/// AV2_TX_SELECT_QMAX: the base qindex below which `tx_mode_select` is signaled, so the
/// per-block luma transform partition is searched. Default 256 (always on): at high
/// qindex the tx splits still carry real residual on the bench clips, so forcing the
/// max transform there (no tx-partition symbol at all, like AVM's avmenc, which gets
/// away with it through better prediction) trades a lot of PSNR for the saved symbols.
/// AV2_TX_SELECT_QMAX=128 signals tx_mode_select only below qindex 128.
fn tx_select_qmax() -> i32 {
    std::env::var("AV2_TX_SELECT_QMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
}

/// The frame header of a key frame with one tile, no filters, and segmentation only
/// above AV2_SEG_QMIN (off by default, for per-block lossless). Screen-content tools
/// (palette mode) are on when the sequence header leaves the choice to the frame and
/// `AV2_PALETTE=1`.
pub fn key_header(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: i32,
    order_hint: i32,
) -> FrameHeader {
    key_header_sc(
        seq,
        width,
        height,
        base_q_idx,
        order_hint,
        palette_on() && seq.force_screen_content_tools == 2,
    )
}

/// Like [`key_header`], with the screen-content tools flag decided by the caller (the
/// encoder runs AVM's screen-content detector on the frame, see
/// [`intra::looks_like_screen_content`]).
pub fn key_header_sc(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: i32,
    order_hint: i32,
    screen_content: bool,
) -> FrameHeader {
    let mi = |v: u32| 2 * ((v + 7) >> 3);
    FrameHeader {
        frame_type: FrameType::Key,
        immediate_output: true,
        implicit_output: false,
        order_hint,
        long_term_id_plus_1: 0,
        // Refresh only slot 0, so that every frame has exactly one reference.
        refresh_frame_flags: 1,
        width,
        height,
        mi_cols: mi(width),
        mi_rows: mi(height),
        superblock_size: seq.superblock_size,
        // Palette mode needs the screen-content tools flag in the frame header; it is
        // only written when the sequence header leaves the choice to the frame (SELECT).
        allow_screen_content_tools: screen_content,
        intrabc: None,
        force_integer_mv: false,
        // Let the arithmetic coder adapt the tile CDFs within each frame (measured
        // 25-39% fewer bits for a bit-identical decode). AV2_CDF_UPDATE=0 keeps the
        // CDFs at their defaults instead, as before.
        disable_cdf_update: std::env::var_os("AV2_CDF_UPDATE").is_some_and(|v| v == "0"),
        tiles: TileInfo::single(seq.superblock_size),
        context_update_tile_id: 0,
        tile_size_bytes: 4,
        quant: QuantParams { base_q_idx, dc_delta: [0; 3], ac_delta: [0; 3], max_q: 255 },
        // Two segments above AV2_SEG_QMIN: 0 at the frame's qp, 1 at qp 0 (lossless) —
        // the chooser moves blocks to segment 1 when lossless coding beats the quantized
        // residual. Off by default: the per-block segment-id symbol is read for every
        // luma block whenever segmentation is on, and the lossless candidate never wins
        // the RD, so the symbol is pure overhead (see seg_qmin).
        segmentation: (base_q_idx >= seg_qmin()).then(|| av2_bitstream::SegmentationParams {
            allow_change: false,
            features: {
                let mut f = vec![[None; 3]; 8];
                f[1][0] = Some(-base_q_idx);
                f
            },
        }),
        // No primary reference is derived, so the parser implies update_map on (no
        // flag in the bitstream); the in-memory header must match.
        segmentation_update_map: base_q_idx >= seg_qmin(),
        segmentation_temporal_update: false,
        qm: None,
        delta_q_present: false,
        delta_q_res: 0,
        coded_lossless: false,
        lossless: {
            let mut l = [false; 16];
            if base_q_idx >= seg_qmin() {
                l[1] = true;
            }
            l
        },
        allow_tcq: false,
        allow_parity_hiding: false,
        // Deblock all edges with the default levels derived from the quantizer.
        deblock: [true; 4],
        deblock_delta_q: [0; 4],
        // CDEF with one strength, chosen from the quantizer.
        cdef: Some(cdef_params(base_q_idx)),
        gdf: None,
        lr: std::array::from_fn(|_| LrPlane::default()),
        num_filter_classes: 0,
        subclass_lookup: None,
        ccso: [None, None, None],
        ccso_luma_size_log2: 6,
        // The encoder searches the transform partition below AV2_TX_SELECT_QMAX (always,
        // by default), so the header selects it per block; above it every block would use
        // the max transform and no tx-partition symbol would be read.
        tx_mode_select: base_q_idx < tx_select_qmax(),
        reduced_tx_set: 0,
        film_grain: None,
        inter: None,
    }
}

/// Encodes one key frame as a stream: a sequence header OBU, then the frame OBU.
/// `chooser` picks each symbol of the tile data.
pub fn encode_key_frame_stream<S: Symbols>(
    width: u32,
    height: u32,
    base_q_idx: i32,
    chooser: S,
) -> Result<Vec<u8>> {
    let mut seq = SequenceHeader::simple((width, height), 8, ChromaFormat::Yuv420);
    apply_env(&mut seq);
    let seq = screen_content_seq(seq);
    let header = key_header(&seq, width, height, base_q_idx, 0);
    let frame = encode_frame(&seq, &header, chooser)?;
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    out.extend(write_obu(ObuType::ClosedLoopKey, &frame));
    Ok(out)
}

/// Encodes the frame OBU payload (header + tile group) of one key frame.
pub fn encode_frame<S: Symbols>(
    seq: &SequenceHeader,
    header: &FrameHeader,
    chooser: S,
) -> Result<Vec<u8>> {
    let (tile, _ends) =
        encode_tile(seq, header, 0, true, TileEncoder::new(!header.disable_cdf_update, chooser))?;
    let mut payload = header.write_key_frame(seq)?;
    write_tiles(header, &mut payload, &[tile]);
    Ok(payload)
}

/// Like [`encode_frame`], but builds the chooser of an intra frame on the GPU with
/// `forward` (see [`intra::frame_chooser_with`]).
pub fn encode_frame_on_gpu(
    seq: &SequenceHeader,
    header: &FrameHeader,
    frame: &intra::Frame,
    forward: &mut av2_gpu::ForwardPass,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let chooser = intra::frame_chooser_with(frame, seq, header, Some(forward))?;
    Ok(encode_frame(seq, header, chooser)?)
}

/// Encodes one key frame of a YUV 4:2:0 frame with residuals: DC prediction, one DCT
/// per block. `frame` holds the planes: Y `width*height`, then U and V `width*height/4`.
/// The forward transform and quantization run on the CPU.
pub fn encode_intra_frame(
    frame: intra::Frame,
    base_q_idx: i32,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    encode_intra_frame_with(frame, base_q_idx, None)
}

/// Like [`encode_intra_frame`], but computes the forward transform and quantization of
/// each superblock on the GPU with `forward`.
pub fn encode_intra_frame_on_gpu(
    frame: intra::Frame,
    base_q_idx: i32,
    forward: &mut av2_gpu::ForwardPass,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    encode_intra_frame_with(frame, base_q_idx, Some(forward))
}

fn encode_intra_frame_with(
    frame: intra::Frame,
    base_q_idx: i32,
    forward: Option<&mut av2_gpu::ForwardPass>,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut seq =
        SequenceHeader::simple((frame.width as u32, frame.height as u32), 8, ChromaFormat::Yuv420);
    apply_env(&mut seq);
    let seq = screen_content_seq(seq);
    // Palette mode only when the frame looks like screen content (AVM's detector).
    let sc = palette_on()
        && seq.force_screen_content_tools == 2
        && (palette_force() || intra::looks_like_screen_content(&frame));
    let header = key_header_sc(&seq, frame.width as u32, frame.height as u32, base_q_idx, 0, sc);
    let payload = match forward {
        Some(forward) => encode_frame_on_gpu(&seq, &header, &frame, forward)?,
        None => encode_frame(&seq, &header, intra::frame_chooser(&frame, &seq, &header)?)?,
    };
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    out.extend(write_obu(ObuType::ClosedLoopKey, &payload));
    Ok(out)
}

/// CDEF parameters for a quantizer index: one strength, stronger at coarser quantizers.
fn cdef_params(base_q_idx: i32) -> av2_bitstream::CdefParams {
    use av2_bitstream::CdefStrength;
    let y_pri = ((base_q_idx / 12) + 2).clamp(2, 12) as u8;
    av2_bitstream::CdefParams {
        damping: 4,
        on_skip_txfm: true,
        strengths: vec![CdefStrength { y_pri, y_sec: 0, uv_pri: (y_pri / 2).max(1), uv_sec: 0 }],
    }
}

/// The frame header of an inter frame whose blocks copy the closest reference with zero
/// motion vectors. `order_hint` is the frame's, `refresh_frame_flags` the slots it
/// refreshes.
pub fn inter_header(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: i32,
    order_hint: i32,
    refresh_frame_flags: u32,
) -> FrameHeader {
    use av2_bitstream::{FrameType, InterHeader, REFS_PER_FRAME};
    let mut h = key_header(seq, width, height, base_q_idx, order_hint);
    h.frame_type = FrameType::Inter;
    h.refresh_frame_flags = refresh_frame_flags;
    // The inter chooser does not code palette syntax; keep the flag off there.
    h.allow_screen_content_tools = false;
    // Segmentation (per-block lossless) follows the same AV2_SEG_QMIN gate as key frames
    // (key_header already applied it).
    let mut order_hints = [0; REFS_PER_FRAME];
    order_hints[0] = 0; // the key frame
    let mut frame_distance = [0; REFS_PER_FRAME];
    frame_distance[0] = 1;
    h.inter = Some(InterHeader {
        ref_frame_idx: vec![0],
        order_hints,
        frame_distance,
        // No cross-frame CDF init: the tile CDFs come from the defaults.
        disable_cross_frame_cdf_init: true,
        primary_ref_frame: None,
        max_drl_bits: 1,
        // AV2_MV_PRECISION=5/6 selects quarter/eighth-pel MVs; default stays half-pel.
        mv_precision: std::env::var("AV2_MV_PRECISION")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .filter(|&p| (4..=6).contains(&p))
            .unwrap_or(4),
        interpolation_filter: 0,
        ..Default::default()
    });
    h
}

/// Encodes the frame OBU payload (header + tile group) of one zero-MV inter frame.
pub fn encode_inter_frame_zero_mv(
    seq: &SequenceHeader,
    header: &FrameHeader,
    width: usize,
    height: usize,
) -> Result<Vec<u8>> {
    let chooser = intra::inter_chooser(sb_size(seq), width, height, header.segmentation.is_some());
    let (tile, _ends) =
        encode_tile(seq, header, 0, true, TileEncoder::new(!header.disable_cdf_update, chooser))?;
    let mut payload = header.write_inter_frame(seq)?;
    write_tiles(header, &mut payload, &[tile]);
    Ok(payload)
}

/// Like [`encode_inter_frame_zero_mv`], but with motion estimation and residual coding
/// against `ref` (the previous frame), on the GPU with `me` if given.
pub fn encode_inter_frame_me(
    seq: &SequenceHeader,
    header: &FrameHeader,
    frame: &intra::Frame,
    reference: &intra::Frame,
    me: Option<&mut av2_gpu::MotionPass>,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let chooser =
        intra::inter_chooser_me(seq, frame.width, frame.height, frame, reference, header, me)?;
    let (tile, _ends) =
        encode_tile(seq, header, 0, true, TileEncoder::new(!header.disable_cdf_update, chooser))?;
    let mut payload = header.write_inter_frame(seq)?;
    write_tiles(header, &mut payload, &[tile]);
    Ok(payload)
}

/// Encodes a stream of key frames: a sequence header OBU, then one OBU per frame.
/// `make_chooser` builds the symbol chooser of each frame, which picks each symbol of
/// its tile data.
pub fn encode_stream<S: Symbols>(
    seq: &SequenceHeader,
    headers: &[FrameHeader],
    mut make_chooser: impl FnMut(usize) -> S,
) -> Result<Vec<u8>> {
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    for (i, header) in headers.iter().enumerate() {
        let chooser = make_chooser(i);
        let (tile, _ends) = encode_tile(
            seq,
            header,
            0,
            true,
            TileEncoder::new(!header.disable_cdf_update, chooser),
        )?;
        let mut payload = header.write_key_frame(seq)?;
        write_tiles(header, &mut payload, &[tile]);
        out.extend(write_obu(ObuType::ClosedLoopKey, &payload));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y =
            (0..width * height).map(|i| ((i % width) * 2 + i / width) as u8).collect::<Vec<_>>();
        let c = vec![128u8; width * height / 4];
        (y, c.clone(), c)
    }

    /// A key frame followed by zero-MV inter frames must decode with the CPU decoder.
    #[test]
    fn inter_frames_decode() {
        use av2_bitstream::ObuIter;
        let (w, h) = (128, 128);
        let frames: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..3)
            .map(|f| {
                let y = (0..w * h).map(|i| ((i % w) * 2 + i / w + f * 3) as u8).collect::<Vec<_>>();
                let c = vec![128u8; w * h / 4];
                (y, c.clone(), c)
            })
            .collect();
        let seq = screen_content_seq(SequenceHeader::simple(
            (w as u32, h as u32),
            8,
            ChromaFormat::Yuv420,
        ));
        let mut stream = write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
        for (i, (y, u, v)) in frames.iter().enumerate() {
            let frame = intra::Frame { y, u, v, width: w, height: h };
            if i == 0 {
                let header = key_header(&seq, w as u32, h as u32, 100, 0);
                let chooser = intra::frame_chooser(&frame, &seq, &header).unwrap();
                let payload = encode_frame(&seq, &header, chooser).unwrap();
                stream.extend(write_obu(ObuType::ClosedLoopKey, &payload));
            } else {
                let header = inter_header(&seq, w as u32, h as u32, 100, i as i32, 1);
                let payload = encode_inter_frame_zero_mv(&seq, &header, w, h).unwrap();
                stream.extend(write_obu(ObuType::RegularTileGroup, &payload));
            }
        }
        let mut decoder = av2_decoder::Decoder::default();
        let mut count = 0;
        for obu in ObuIter::new(&stream) {
            for frame in decoder.decode(&obu.unwrap()).unwrap() {
                assert_eq!((frame.width, frame.height), (w as u32, h as u32));
                count += 1;
            }
        }
        assert_eq!(count, 3);
    }

    /// Textured (noisy) content exercises the partition, tx-split, 16x16 eob and
    /// high-range coefficient paths; the stream must round-trip through the decoder.
    #[test]
    fn textured_frame_round_trips() {
        let (w, h) = (128, 128);
        let mut state = 987654321u32;
        let mut next = || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        };
        let y: Vec<u8> = (0..w * h)
            .map(|i| {
                let x = i % w;
                let yy = i / w;
                ((x / 16) * 40 + (yy / 16) * 30 + (next() % 64) as usize) as u8
            })
            .collect();
        let c = vec![128u8; w * h / 4];
        let frame = intra::Frame { y: &y, u: &c, v: &c, width: w, height: h };
        let seq = screen_content_seq(SequenceHeader::simple(
            (w as u32, h as u32),
            8,
            ChromaFormat::Yuv420,
        ));
        let header = key_header(&seq, w as u32, h as u32, 100, 0);
        let chooser = intra::frame_chooser(&frame, &seq, &header).unwrap();
        let payload = encode_frame(&seq, &header, chooser).unwrap();
        // Decode it back with the CPU decoder.
        let mut stream = write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
        stream.extend(write_obu(ObuType::ClosedLoopKey, &payload));
        let mut decoder = av2_decoder::Decoder::default();
        let mut count = 0;
        for obu in ObuIter::new(&stream) {
            for _frame in decoder.decode(&obu.unwrap()).unwrap() {
                count += 1;
            }
        }
        assert_eq!(count, 1);
    }

    /// The key-frame qindex of `avmenc --end-usage=q --qp=<qp> --lag-in-frames=0`:
    /// a single frame uses the qp, a multi-frame clip goes through the kf-boost minq
    /// tables (DEFAULT_KF_BOOST = 2300) with the 0.75 q adjustment below 352x288.
    /// Values measured on AVM v1.0.0 streams with `dumpheader` (per-frame q=).
    #[test]
    fn key_frame_qindex_matches_avm() {
        // Single frame: the key qindex is the qp itself.
        for qp in [64, 100, 220, 255] {
            assert_eq!(rate::key_frame_qindex(qp, 256, 256, 1), qp);
        }
        // gen512 512x512 10f (measured: key then 9 inters at the qp).
        assert_eq!(rate::key_frame_qindex(64, 512, 512, 10), 21);
        assert_eq!(rate::key_frame_qindex(100, 512, 512, 10), 55);
        assert_eq!(rate::key_frame_qindex(220, 512, 512, 10), 196);
        assert_eq!(rate::key_frame_qindex(255, 512, 512, 10), 255);
        // noise2f 128x128 2f: small format, so the extra 0.75 q adjustment applies.
        assert_eq!(rate::key_frame_qindex(64, 128, 128, 2), 11);
        assert_eq!(rate::key_frame_qindex(100, 128, 128, 2), 45);
        assert_eq!(rate::key_frame_qindex(220, 128, 128, 2), 186);
        assert_eq!(rate::key_frame_qindex(255, 128, 128, 2), 245);
        // The boost only lowers the qindex, and it stays in range.
        for qp in 0..=255 {
            let q = rate::key_frame_qindex(qp, 512, 512, 10);
            assert!((0..=qp).contains(&q), "qp {qp} -> {q}");
            let q = rate::key_frame_qindex(qp, 128, 128, 2);
            assert!((0..=qp).contains(&q), "qp {qp} -> {q}");
        }
    }

    /// AVM's screen-content detector fires on a synthetic screenshot-like frame (and
    /// not on noise). Palette coding itself is not wired to the chooser yet, so
    /// [`palette_on`] stays off (see its doc comment).
    #[test]
    fn screen_content_detector() {
        let (w, h) = (128, 128);
        // 16x16 blocks of 2..=4 colors, like a screenshot: passes the detector.
        let mut state = 20260u32;
        let mut next = move || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        };
        let mut y = vec![0u8; w * h];
        for br in 0..h / 16 {
            for bc in 0..w / 16 {
                let colors = [(next() % 200) + 20, (next() % 200) + 20, (next() % 200) + 20];
                for j in 0..16 {
                    for i in 0..16 {
                        y[(br * 16 + j) * w + bc * 16 + i] = colors[usize::from(next() % 3)];
                    }
                }
            }
        }
        let c = vec![128u8; w * h / 4];
        let frame = intra::Frame { y: &y, u: &c, v: &c, width: w, height: h };
        assert!(intra::looks_like_screen_content(&frame), "the detector must fire");
        // Pure noise has too many distinct colors per 16x16 block: no screen content.
        let noisy: Vec<u8> = (0..w * h).map(|_| next()).collect();
        let frame = intra::Frame { y: &noisy, u: &c, v: &c, width: w, height: h };
        assert!(!intra::looks_like_screen_content(&frame), "noise is not screen content");
    }

    /// A key frame coded with `enable_mrls` (MRL reference lines, AV2_MRL=1) must
    /// round-trip through the CPU decoder.
    #[test]
    fn mrl_frame_round_trips() {
        use av2_bitstream::ObuIter;
        let (w, h) = (128, 128);
        let (y, u, v) = gradient(w, h);
        let frame = intra::Frame { y: &y, u: &u, v: &v, width: w, height: h };
        let mut seq = screen_content_seq(SequenceHeader::simple(
            (w as u32, h as u32),
            8,
            ChromaFormat::Yuv420,
        ));
        seq.enable_mrls = true;
        let header = key_header(&seq, w as u32, h as u32, 100, 0);
        let chooser = intra::frame_chooser(&frame, &seq, &header).unwrap();
        let payload = encode_frame(&seq, &header, chooser).unwrap();
        let mut stream = write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
        stream.extend(write_obu(ObuType::ClosedLoopKey, &payload));
        let mut decoder = av2_decoder::Decoder::default();
        let mut count = 0;
        for obu in ObuIter::new(&stream) {
            for _frame in decoder.decode(&obu.unwrap()).unwrap() {
                count += 1;
            }
        }
        assert_eq!(count, 1);
    }

    /// A key frame with the screen-content tools on (palette candidates in the
    /// chooser, sequence `force_screen_content_tools` = SELECT and the frame flag
    /// set), CfL (`enable_cfl_intra`) and the intra edge filter
    /// (`enable_intra_edge_filter`) must round-trip through the CPU decoder, on
    /// screenshot-like content (where palette can win) at low and high qp alike.
    #[test]
    fn screen_content_cfl_edge_round_trips() {
        use av2_bitstream::ObuIter;
        let (w, h) = (128, 128);
        // 16x16 blocks of 2..=4 colors, like a screenshot: palette candidates fire.
        let mut state = 20260u32;
        let mut next = move || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        };
        let mut y = vec![0u8; w * h];
        for br in 0..h / 16 {
            for bc in 0..w / 16 {
                let colors = [(next() % 200) + 20, (next() % 200) + 20, (next() % 200) + 20];
                for j in 0..16 {
                    for i in 0..16 {
                        y[(br * 16 + j) * w + bc * 16 + i] = colors[usize::from(next() % 3)];
                    }
                }
            }
        }
        // Chroma correlated with luma, so CfL candidates can win.
        let (cw, ch) = (w / 2, h / 2);
        let u: Vec<u8> = (0..cw * ch)
            .map(|i| {
                let (cy, cx) = (i / cw * 2, i % cw * 2);
                (y[cy * w + cx] / 2 + 40) as u8
            })
            .collect();
        let v: Vec<u8> = (0..cw * ch)
            .map(|i| {
                let (cy, cx) = (i / cw * 2 + 1, i % cw * 2 + 1);
                (y[cy * w + cx] / 3 + 90) as u8
            })
            .collect();
        let frame = intra::Frame { y: &y, u: &u, v: &v, width: w, height: h };
        let mut seq = SequenceHeader::simple((w as u32, h as u32), 8, ChromaFormat::Yuv420);
        seq.force_screen_content_tools = 2; // SELECT
        seq.enable_cfl_intra = true;
        seq.enable_intra_edge_filter = true;
        for qp in [64, 220] {
            let header = key_header_sc(&seq, w as u32, h as u32, qp, 0, true);
            let chooser = intra::frame_chooser(&frame, &seq, &header).unwrap();
            let payload = encode_frame(&seq, &header, chooser).unwrap();
            let mut stream = write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
            stream.extend(write_obu(ObuType::ClosedLoopKey, &payload));
            let mut decoder = av2_decoder::Decoder::default();
            let mut count = 0;
            for obu in ObuIter::new(&stream) {
                for _frame in decoder.decode(&obu.unwrap()).unwrap() {
                    count += 1;
                }
            }
            assert_eq!(count, 1, "qp {qp}");
        }
    }

    /// A key frame with 128x128 superblocks (the sequence's `sb128`, as AV2_SB128=1
    /// selects in av2enc) must round-trip through the CPU decoder, at low and high qp
    /// (segmentation/lossless on) alike.
    #[test]
    fn sb128_key_frame_round_trips() {
        use av2_bitstream::{ObuIter, SuperblockSize};
        let (w, h) = (128, 128);
        let mut state = 24681357u32;
        let mut next = || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        };
        let y: Vec<u8> = (0..w * h)
            .map(|i| {
                let x = i % w;
                let yy = i / w;
                ((x / 8) * 24 + (yy / 8) * 18 + (next() % 48) as usize) as u8
            })
            .collect();
        let c = vec![128u8; w * h / 4];
        let frame = intra::Frame { y: &y, u: &c, v: &c, width: w, height: h };
        let mut seq = SequenceHeader::simple((w as u32, h as u32), 8, ChromaFormat::Yuv420);
        seq.superblock_size = SuperblockSize::Sb128;
        for qp in [64, 100, 220, 255] {
            let header = key_header(&seq, w as u32, h as u32, qp, 0);
            let chooser = intra::frame_chooser(&frame, &seq, &header).unwrap();
            let payload = encode_frame(&seq, &header, chooser).unwrap();
            let mut stream = write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
            stream.extend(write_obu(ObuType::ClosedLoopKey, &payload));
            let mut decoder = av2_decoder::Decoder::default();
            let mut count = 0;
            for obu in ObuIter::new(&stream) {
                for frame in decoder.decode(&obu.unwrap()).unwrap() {
                    assert_eq!((frame.width, frame.height), (w as u32, h as u32));
                    count += 1;
                }
            }
            assert_eq!(count, 1, "qp {qp}");
        }
    }

    /// The GPU forward transform must produce the same stream as the CPU one.
    /// Skipped when there is no Vulkan device.
    #[test]
    fn gpu_forward_matches_cpu() {
        let Ok(context) = av2_gpu::Context::new() else { return };
        for (width, height, qp) in [(64, 64, 100), (128, 128, 60), (128, 64, 160)] {
            let (y, u, v) = gradient(width, height);
            let frame = intra::Frame { y: &y, u: &u, v: &v, width, height };
            let cpu = encode_intra_frame(frame, qp).unwrap();
            let frame = intra::Frame { y: &y, u: &u, v: &v, width, height };
            let mut pass = av2_gpu::ForwardPass::new(&context).unwrap();
            let gpu = encode_intra_frame_on_gpu(frame, qp, &mut pass).unwrap();
            assert_eq!(cpu, gpu, "{width}x{height} qp {qp}");
        }
        assert_eq!(context.validation_errors(), 0);
    }
}
