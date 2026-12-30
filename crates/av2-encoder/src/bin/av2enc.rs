//! Writes an AV2 stream from a raw YUV 4:2:0 file:
//! `av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]`.
//! With `-` a flat gray input is synthesized. The first frame is a key frame with
//! mode/partition/transform search; the rest are inter frames with motion estimation
//! against the previous frame. With `AV2_ENC_GPU=1` the forward transform and motion
//! estimation run on the Vulkan device; `AV2_ENC_THREADS=<n>` sets how many threads
//! search superblocks (the stream does not depend on either).
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]";
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or(usage)?;
    let width: usize = args.next().ok_or(usage)?.parse()?;
    let height: usize = args.next().ok_or(usage)?.parse()?;
    let out = args.next().ok_or(usage)?;
    let frames: usize = match args.next() {
        Some(s) => s.parse()?,
        None => usize::MAX,
    };
    let qp: i32 = match args.next() {
        Some(s) => s.parse()?,
        None => 100,
    };

    let frame_bytes = width * height * 3 / 2;
    let raw = if input == "-" { Vec::new() } else { std::fs::read(&input)? };
    let count = if raw.is_empty() {
        if frames == usize::MAX { 1 } else { frames }
    } else {
        frames.min(raw.len() / frame_bytes)
    };

    // With AV2_ENC_GPU set (to anything but 0), the forward transform and quantization
    // of each superblock run on the Vulkan device.
    let gpu = std::env::var_os("AV2_ENC_GPU").is_some_and(|v| v != "0");
    let context = if gpu { Some(av2_gpu::Context::new()?) } else { None };
    let mut forward = context.as_ref().map(av2_gpu::ForwardPass::new).transpose()?;
    if let Some(context) = &context {
        eprintln!("forward transform on {}", context.device_name());
    }

    let mut stream = Vec::new();
    // The previous frame as the decoder will have it (loop filters applied): av2enc
    // decodes its own stream, so inter prediction matches the decoder's reference.
    let mut decoder = av2_decoder::Decoder::default();
    let mut prev: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    // AV2_PALETTE=0 keeps screen-content tools (palette mode) off; the sequence header
    // then leaves the frame-header flag to the encoder (SELECT).
    let mut seq = av2_encoder::screen_content_seq(av2_bitstream::SequenceHeader::simple(
        (width as u32, height as u32),
        8,
        av2_bitstream::ChromaFormat::Yuv420,
    ));
    // AV2_MRL=1 enables multi-reference-line intra prediction (the sequence header's
    // enable_mrls; the default keeps it off, byte-identical streams).
    seq.enable_mrls = std::env::var_os("AV2_MRL").is_some_and(|v| v != "0");
    // AV2_SB128=1 selects 128x128 superblocks (default off, byte-identical streams).
    av2_encoder::apply_env(&mut seq);
    let seq_obu = av2_bitstream::write_obu(av2_bitstream::ObuType::SequenceHeader, &seq.write()?);
    for obu in av2_bitstream::ObuIter::new(&seq_obu) {
        decoder.decode(&obu?)?;
    }
    stream.extend(&seq_obu);
    for i in 0..count {
        let y = if raw.is_empty() {
            vec![128u8; width * height]
        } else {
            raw[i * frame_bytes..i * frame_bytes + width * height].to_vec()
        };
        let (u, v) = if raw.is_empty() {
            (vec![128u8; width * height / 4], vec![128u8; width * height / 4])
        } else {
            let off = i * frame_bytes;
            let chroma = width * height / 4;
            (
                raw[off + width * height..off + width * height + chroma].to_vec(),
                raw[off + width * height + chroma..off + frame_bytes].to_vec(),
            )
        };
        let frame = av2_encoder::intra::Frame { y: &y, u: &u, v: &v, width, height };
        let (obu_type, payload) = if i == 0 {
            // The first frame is a key frame with mode/partition/transform search. Like
            // AVM's `avmenc --end-usage=q --qp=<qp>`, a multi-frame clip codes the key at
            // the kf-boosted qindex (lower than the qp); the inter frames below use the qp.
            let key_q = av2_encoder::rate::key_frame_qindex(qp, width as u32, height as u32, count);
            // Palette mode only when the frame looks like screen content (AVM's
            // detector); AV2_PALETTE=1 enables the tool, unset keeps it off.
            let sc = av2_encoder::palette_on()
                && seq.force_screen_content_tools == 2
                && (av2_encoder::palette_force()
                    || av2_encoder::intra::looks_like_screen_content(&frame));
            let header =
                av2_encoder::key_header_sc(&seq, width as u32, height as u32, key_q, 0, sc);
            let payload = match &mut forward {
                Some(pass) => av2_encoder::encode_frame_on_gpu(&seq, &header, &frame, pass)?,
                None => av2_encoder::encode_frame(
                    &seq,
                    &header,
                    av2_encoder::intra::frame_chooser(&frame, &seq, &header)?,
                )?,
            };
            (av2_bitstream::ObuType::ClosedLoopKey, payload)
        } else {
            // Inter frames with motion estimation against the decoded previous frame
            // (on the GPU with AV2_ENC_GPU=1), or a zero-MV copy when there is none.
            let header =
                av2_encoder::inter_header(&seq, width as u32, height as u32, qp, i as i32, 1);
            let payload = match &prev {
                Some((py, pu, pv)) => {
                    let ref_frame =
                        av2_encoder::intra::Frame { y: py, u: pu, v: pv, width, height };
                    let mut me = if gpu {
                        av2_gpu::MotionPass::new(context.as_ref().unwrap()).ok()
                    } else {
                        None
                    };
                    av2_encoder::encode_inter_frame_me(
                        &seq,
                        &header,
                        &frame,
                        &ref_frame,
                        me.as_mut(),
                    )?
                }
                None => av2_encoder::encode_inter_frame_zero_mv(&seq, &header, width, height)?,
            };
            (av2_bitstream::ObuType::RegularTileGroup, payload)
        };
        let obu = av2_bitstream::write_obu(obu_type, &payload);
        stream.extend(&obu);
        // Decode the frame to get the reference for the next one.
        for parsed in av2_bitstream::ObuIter::new(&obu) {
            for decoded in decoder.decode(&parsed?)? {
                let (w, h) = (decoded.width as usize, decoded.height as usize);
                let mut planes = Vec::with_capacity(3);
                for (pi, plane) in decoded.planes.iter().enumerate() {
                    let (pw, ph) = if pi == 0 { (w, h) } else { (w / 2, h / 2) };
                    let mut v = vec![0u8; pw * ph];
                    for yy in 0..ph {
                        let row = &plane.row(yy)[..pw];
                        for xx in 0..pw {
                            v[yy * pw + xx] = row[xx] as u8;
                        }
                    }
                    planes.push(v);
                }
                prev = Some((planes[0].clone(), planes[1].clone(), planes[2].clone()));
            }
        }
    }
    std::fs::File::create(out)?.write_all(&stream)?;
    eprintln!("wrote {count} frames, {} bytes", stream.len());
    Ok(())
}
