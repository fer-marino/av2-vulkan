//! Encodes a Y4M file with 4:2:0 chroma:
//! `av2enc <input.y4m> <output.obu> <base_q_idx> [frames] [key frame interval] [group] [fast] [10bit]`.
//! Without an interval, or with 0, only the first frame is a key frame. A group is how many
//! pictures are coded together, 1 if it is missing. `AV2_ENC_GPU=1` searches motion
//! vectors on the GPU. `fast` lets it decide more, and `10bit` codes pictures of 8 bits with 10, which
//! takes less data. `base_q_idx` then is about the same quality as for 8 bits.
use av2_dsp::plane::Plane;
use av2_encoder::{Encoder, Picture, Settings};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();

type Error = Box<dyn std::error::Error>;

/// The size and the bit depth of the pictures in a Y4M file.
fn read_header(input: &mut impl BufRead) -> Result<(usize, usize, u8), Error> {
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    if parts.next() != Some("YUV4MPEG2") {
        return Err("not a Y4M file".into());
    }
    let (mut width, mut height, mut bit_depth) = (0, 0, 8);
    for part in parts {
        match part.split_at(1) {
            ("W", value) => width = value.parse()?,
            ("H", value) => height = value.parse()?,
            ("C", "420" | "420jpeg" | "420mpeg2" | "420paldv") => {}
            ("C", "420p10") => bit_depth = 10,
            ("C", _) => return Err("only 4:2:0 with 8 or 10 bits is supported".into()),
            _ => {}
        }
    }
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err("the picture size is not supported".into());
    }
    Ok((width, height, bit_depth))
}

fn read_picture(
    input: &mut impl BufRead,
    (width, height, bit_depth): (usize, usize, u8),
) -> Result<Option<Picture>, Error> {
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    if line.is_empty() {
        return Ok(None);
    }
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    let mut planes =
        [0, 1, 1].map(|ss| Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss)));
    for plane in &mut planes {
        let mut row = vec![0; plane.width * bytes];
        for y in 0..plane.height {
            input.read_exact(&mut row)?;
            for (sample, bytes) in plane.block_mut(0, y).iter_mut().zip(row.chunks(bytes)) {
                *sample = bytes.iter().rev().fold(0, |value, &byte| value << 8 | u16::from(byte));
            }
        }
    }
    Ok(Some(Picture { width, height, planes }))
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, q_index, rest @ ..] = &args[..] else {
        return Err(
            "usage: av2enc <input.y4m> <output.obu> <base_q_idx> [frames] [key interval] [group] \
             [fast] [10bit]"
                .into(),
        );
    };
    let limit = rest.first().map_or(Ok(usize::MAX), |frames| frames.parse())?;
    let mut input = BufReader::new(File::open(input)?);
    let mut output = BufWriter::new(File::create(output)?);
    let format @ (width, height, bit_depth) = read_header(&mut input)?;
    let key_interval = rest.get(1).map_or(Ok(0), |interval| interval.parse())?;
    let group = rest.get(2).map_or(Ok(1), |group| group.parse())?;
    let (mut fast, mut coded_bits) = (false, bit_depth);
    for setting in rest.iter().skip(3) {
        match setting.as_str() {
            "fast" => fast = true,
            "10bit" => coded_bits = 10,
            other => return Err(format!("unknown setting: {other}").into()),
        }
    }
    let more_bits = coded_bits - bit_depth;
    // 24 more double the distance between levels.
    let q_index = q_index.parse::<i32>()? + 24 * i32::from(more_bits);
    let settings = Settings { q_index, key_interval, group, fast };
    let mut encoder = Encoder::new((width, height), coded_bits, settings)?;
    if std::env::var_os("AV2_ENC_GPU").is_some_and(|v| v != "0") {
        encoder.use_device(&av2_gpu::Context::new()?)?;
    }
    let (mut count, mut bytes, mut time) = (0, 0, Duration::ZERO);
    loop {
        let mut picture = if count < limit { read_picture(&mut input, format)? } else { None };
        for plane in picture.iter_mut().flat_map(|picture| &mut picture.planes) {
            plane.data.iter_mut().for_each(|sample| *sample <<= more_bits);
        }
        let start = Instant::now();
        let encoded = match &picture {
            Some(picture) => encoder.push(picture)?,
            None => encoder.finish()?,
        };
        time += start.elapsed();
        for encoded in encoded {
            output.write_all(&encoded.data)?;
            bytes += encoded.data.len();
        }
        if picture.is_none() {
            break;
        }
        count += 1;
    }
    output.flush()?;
    println!("{count} pictures, {bytes} bytes, {:.2} s", time.as_secs_f64());
    Ok(())
}
