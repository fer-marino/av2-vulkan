//! Decodes a length delimited AV2 stream to raw planar video.
//! 8-bit samples use one byte, others two bytes in little endian order.
//!
//! With AV2_DUMP_PLANES=<base> the samples after each stage are appended to
//! `<base>.<stage>`, always with two bytes.
use av2_bitstream::ObuIter;
use av2_decoder::{write_raw, Decoder, Frame, Stage};
use std::{io::Write, sync::Arc};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        return Err("usage: av2dec <input.obu> <output.yuv>".into());
    };
    let dump = std::env::var("AV2_DUMP_PLANES").ok();
    let data = std::fs::read(input)?;
    let mut output = std::fs::File::create(output)?;
    let mut decoder = Decoder::default();
    let mut dumps: Vec<(&str, Vec<u8>)> = Vec::new();
    for obu in ObuIter::new(&data) {
        let frames = decoder.decode_with(&obu?, &mut |frame, stage, planes| {
            if dump.is_some() {
                let size = (frame.header.width, frame.header.height);
                let mut bytes = Vec::new();
                write_raw(planes, size, frame.sequence.chroma_format, true, &mut bytes);
                dumps.push((extension(stage), bytes));
            }
        })?;
        for (extension, bytes) in dumps.drain(..) {
            let path = format!("{}.{extension}", dump.as_deref().unwrap_or_default());
            std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(&bytes)?;
        }
        write_frames(&mut output, &frames)?;
    }
    write_frames(&mut output, &decoder.finish()?)?;
    Ok(())
}

fn extension(stage: Stage) -> &'static str {
    match stage {
        Stage::Reconstruction => "recon",
        Stage::Deblocking => "deblock",
        Stage::Cdef => "cdef",
        Stage::Ccso => "ccso",
        Stage::Restoration => "restored",
    }
}

fn write_frames(output: &mut impl Write, frames: &[Arc<Frame>]) -> std::io::Result<()> {
    for frame in frames {
        let mut bytes = Vec::new();
        frame.write_raw(frame.bit_depth > 8, &mut bytes);
        output.write_all(&bytes)?;
    }
    Ok(())
}
