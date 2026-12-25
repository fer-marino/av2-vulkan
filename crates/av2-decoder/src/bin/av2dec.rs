//! Decodes a length delimited AV2 stream of intra frames to raw planar video.
//! 8-bit samples use one byte, others two bytes in little endian order.
//!
//! With AV2_DUMP_PLANES=<base> the samples after each stage are appended to
//! `<base>.<stage>`, always with two bytes.
use av2_bitstream::ObuIter;
use av2_decoder::{Decoder, Stage};
use av2_dsp::plane::Plane;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        return Err("usage: av2dec <input.obu> <output.yuv>".into());
    };
    let dump = std::env::var("AV2_DUMP_PLANES").ok();
    let data = std::fs::read(input)?;
    let mut output = std::fs::File::create(output)?;
    let mut decoder = Decoder::default();
    for obu in ObuIter::new(&data) {
        let Some(coded) = decoder.parse(&obu?)? else { continue };
        let mut stages: Vec<(Stage, Vec<Plane>)> = Vec::new();
        let mut inspect = |stage, planes: &[Plane]| {
            if dump.is_some() {
                stages.push((stage, planes.to_vec()));
            }
        };
        let frame = coded.reconstruct(&mut inspect);
        for (stage, planes) in &stages {
            let name = match stage {
                Stage::Reconstruction => "recon",
                Stage::Deblocking => "deblock",
                Stage::Cdef => "cdef",
                Stage::Ccso => "ccso",
                Stage::Restoration => "restored",
            };
            let path = format!("{}.{name}", dump.as_deref().unwrap_or_default());
            let mut bytes = Vec::new();
            frame.write_raw(planes, true, &mut bytes);
            std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(&bytes)?;
        }
        let mut bytes = Vec::new();
        frame.write_raw(&frame.planes, frame.bit_depth > 8, &mut bytes);
        output.write_all(&bytes)?;
    }
    Ok(())
}
