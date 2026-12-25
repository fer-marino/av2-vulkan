//! Decodes key frames made with the AVM v1.0.0 encoder. The expected hashes are
//! those of the output of the AVM decoder, see tools/README.md.
use av2_bitstream::{ObuIter, Result};
use av2_decoder::Decoder;
use std::path::{Path, PathBuf};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// Decodes a stream and returns the 64-bit FNV-1a hash of the raw samples.
fn decode(stream: &[u8]) -> Result<u64> {
    let mut decoder = Decoder::default();
    let mut raw = Vec::new();
    for obu in ObuIter::new(stream) {
        if let Some(coded) = decoder.parse(&obu?)? {
            let frame = coded.reconstruct(&mut |_, _| ());
            frame.write_raw(&frame.planes, frame.bit_depth > 8, &mut raw);
        }
    }
    Ok(raw.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    }))
}

#[test]
fn matches_the_reference_decoder() {
    let reference = std::fs::read_to_string(data("reference.txt")).unwrap();
    let mut wrong = Vec::new();
    for line in reference.lines() {
        let (name, hash) = line.split_once(' ').unwrap();
        let stream = std::fs::read(data(&format!("{name}.obu"))).unwrap();
        let result = decode(&stream);
        if result != Ok(u64::from_str_radix(hash, 16).unwrap()) {
            wrong.push((name, result));
        }
    }
    assert!(wrong.is_empty(), "{wrong:x?}");
}

/// Damaged streams may give an error or a wrong picture, but must not panic.
#[test]
fn damaged_streams_do_not_panic() {
    let reference = std::fs::read_to_string(data("reference.txt")).unwrap();
    let mut seed = 1u32;
    let mut random = |end: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % end
    };
    for line in reference.lines() {
        let name = line.split_once(' ').unwrap().0;
        let stream = std::fs::read(data(&format!("{name}.obu"))).unwrap();
        for round in 0..ROUNDS {
            let mut damaged = stream.clone();
            for _ in 0..1 + round % 3 {
                // The sequence header is left alone: its size limits the memory.
                let at = 40 + random(damaged.len() - 40);
                damaged[at] ^= 1 << random(8);
            }
            let _ = decode(&damaged);
        }
    }
}

const ROUNDS: usize = 3;
