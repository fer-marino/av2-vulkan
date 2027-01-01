//! Decodes streams made with the AVM v1.0.0 encoder. The expected hashes are
//! those of the output of the AVM decoder, see tools/README.md.
use av2_bitstream::{ObuIter, Result};
use av2_decoder::{Decoder, FrameStore, motion, plan::InterPlan, reconstruct};
use std::path::{Path, PathBuf};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// Decodes a stream and returns the 64-bit FNV-1a hash of the raw samples.
fn decode(stream: &[u8]) -> Result<u64> {
    let mut decoder = Decoder::default();
    let mut raw = Vec::new();
    for obu in ObuIter::new(stream) {
        for frame in decoder.decode(&obu?)? {
            frame.write_raw(frame.bit_depth > 8, &mut raw);
        }
    }
    Ok(raw.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    }))
}

/// The streams in a directory with their names and the expected hashes.
fn streams(dir: &str) -> Vec<(String, u64, Vec<u8>)> {
    let reference = std::fs::read_to_string(data(dir).join("reference.txt")).unwrap();
    let read = |line: &str| {
        let (name, hash) = line.split_once(' ').unwrap();
        let stream = std::fs::read(data(dir).join(format!("{name}.obu"))).unwrap();
        (name.to_string(), u64::from_str_radix(hash, 16).unwrap(), stream)
    };
    reference.lines().map(read).collect()
}

fn compare(dir: &str) {
    let results = streams(dir).into_iter().map(|(name, hash, data)| (name, hash, decode(&data)));
    let wrong: Vec<_> = results.filter(|(_, hash, result)| *result != Ok(*hash)).collect();
    assert!(wrong.is_empty(), "{wrong:x?}");
}

#[test]
fn key_frames_match_the_reference_decoder() {
    compare("");
}

#[test]
fn inter_frames_match_the_reference_decoder() {
    compare("inter");
}

#[test]
fn streams_of_other_encoders_match_the_reference_decoder() {
    compare("others");
}

/// Makes the input of the GPU decoder for all frames.
fn plan(stream: &[u8]) -> Result<()> {
    let mut store = FrameStore::default();
    for obu in ObuIter::new(stream) {
        store.decode(Some(&obu?), |frame, refs| {
            InterPlan::new(frame, &motion(frame, refs)?);
            reconstruct(frame, refs, &mut |_, _| ())
        })?;
    }
    Ok(())
}

/// Damaged streams may give an error or a wrong picture, but must not panic.
#[test]
fn damaged_streams_do_not_panic() {
    let mut seed = 1u32;
    let mut random = |end: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % end
    };
    for (_, _, stream) in streams("").into_iter().chain(streams("inter")) {
        for round in 0..ROUNDS {
            let mut damaged = stream.clone();
            if damaged.len() <= 40 {
                continue;
            }
            for _ in 0..1 + round % 3 {
                // The sequence header is left alone: its size limits the memory.
                let at = 40 + random(damaged.len() - 40);
                damaged[at] ^= 1 << random(8);
            }
            // Everything, including the in-loop filters and film grain.
            let _ = decode(&damaged);
            let _ = plan(&damaged);
        }
    }
}

const ROUNDS: usize = 3;

#[test]
fn seeded_mutations_respect_pixel_limit_and_never_panic() {
    let corpus: Vec<Vec<u8>> =
        streams("").into_iter().chain(streams("inter")).map(|(_, _, data)| data).collect();
    assert!(!corpus.is_empty());
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    const MAX_PIXELS: u64 = 512 * 512;

    for round in 0..200 {
        let base = &corpus[round % corpus.len()];
        let mut mutated = base.clone();
        let edits = 1 + (next_u64() % 4) as usize;
        for _ in 0..edits {
            if mutated.is_empty() {
                break;
            }
            match next_u64() % 5 {
                0 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated[at] ^= 1u8 << (next_u64() % 8);
                }
                1 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated[at] = next_u64() as u8;
                }
                2 => {
                    let len = (next_u64() as usize) % mutated.len();
                    mutated.truncate(len);
                }
                3 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated.remove(at);
                }
                _ => {
                    let other = &corpus[(next_u64() as usize) % corpus.len()];
                    if other.len() > 8 {
                        let start = (next_u64() as usize) % (other.len() - 8);
                        let at = (next_u64() as usize) % mutated.len();
                        mutated.splice(at..at, other[start..start + 8].iter().copied());
                    }
                }
            }
        }

        let mut parser = av2_bitstream::StreamParser::default();
        parser.set_max_frame_pixels(MAX_PIXELS);
        for obu in ObuIter::new(&mutated) {
            let Ok(obu) = obu else { break };
            if parser.parse(&obu).is_err() {
                break;
            }
        }

        let mut decoder = Decoder::default();
        decoder.set_max_frame_pixels(MAX_PIXELS);
        for obu in ObuIter::new(&mutated) {
            let Ok(obu) = obu else { break };
            if decoder.decode(&obu).is_err() {
                break;
            }
        }
        let _ = decoder.finish();
    }
}
