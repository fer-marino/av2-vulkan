//! Writes synthetic 4:2:0 pictures as Y4M, to encode test streams from:
//! `test_clip <width> <height> <8|10> <output.y4m> [frames]`.
//!
//! It has gradients, sharp edges, fine texture and noise in different areas, so
//! that an encoder uses many coding tools. Later frames move by a few samples.
use std::io::Write;

fn sample(x: usize, y: usize, plane: usize, noise: &mut u32) -> f32 {
    *noise ^= *noise << 13;
    *noise ^= *noise >> 17;
    *noise ^= *noise << 5;
    let random = (*noise & 0xffff) as f32 / 65536.0 - 0.5;
    let (fx, fy) = (x as f32, y as f32);
    let phase = plane as f32;
    // Each 256x256 area has its own mix.
    let area = (x / 256 * 7 + y / 256 * 5) % 6;
    let smooth = 0.5 + 0.2 * (fx / 310.0 + phase).sin() + 0.2 * (fy / 190.0 - phase).cos();
    let value = match area {
        0 => smooth,
        1 => smooth + 0.12 * random,
        2 => smooth + 0.1 * ((fx + 0.6 * fy) / 5.0).sin(),
        3 => smooth + if (x / 24 + y / 16).is_multiple_of(2) { 0.15 } else { -0.1 },
        4 => smooth + if (x + 2 * y) % 90 < 12 { 0.25 } else { 0.03 * random },
        _ => {
            let (dx, dy) = ((fx % 256.0) - 128.0, (fy % 256.0) - 128.0);
            smooth + 0.1 * ((dx * dx + dy * dy).sqrt() / 4.0).cos() + 0.04 * random
        }
    };
    value.clamp(0.0, 1.0)
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (width, height, bit_depth, output, frames) = match &args[..] {
        [width, height, bit_depth, output] => (width, height, bit_depth, output, "1"),
        [width, height, bit_depth, output, frames] => {
            (width, height, bit_depth, output, frames.as_str())
        }
        _ => {
            eprintln!("usage: test_clip <width> <height> <8|10> <output.y4m> [frames]");
            std::process::exit(1);
        }
    };
    let number = |s: &str| s.parse::<usize>().expect("a number");
    let (width, height, bit_depth) = (number(width), number(height), number(bit_depth));
    let max = ((1u32 << bit_depth) - 1) as f32;
    let format = if bit_depth > 8 { "420p10 XYSCSS=420P10" } else { "420jpeg" };
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    writeln!(out, "YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C{format}")?;
    let mut noise = 1;
    for frame in 0..number(frames) {
        writeln!(out, "FRAME")?;
        for plane in 0..3 {
            let scale = if plane > 0 { 2 } else { 1 };
            for y in 0..height.div_ceil(scale) {
                for x in 0..width.div_ceil(scale) {
                    let value =
                        (sample(x * scale + 6 * frame, y * scale + 2 * frame, plane, &mut noise)
                            * max) as u16;
                    let bytes = value.to_le_bytes();
                    out.write_all(if bit_depth > 8 { &bytes } else { &bytes[..1] })?;
                }
            }
        }
    }
    out.flush()
}
