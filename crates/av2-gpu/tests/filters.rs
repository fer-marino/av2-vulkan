//! Compares the GPU in-loop filters with the CPU decoder, which is itself
//! tested against the reference decoder on the same streams.
use av2_bitstream::{ObuIter, RestorationType};
use av2_decoder::{CodedFrame, Decoder, Stage};
use av2_dsp::{plane::Plane, testing::Rng};
use av2_gpu::{Context, FilterPass, FilterStage};
use std::path::PathBuf;

/// Streams of `AV2_STREAMS`, a directory, or else those of the CPU decoder.
fn streams() -> Vec<PathBuf> {
    let default = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data");
    let dir = std::env::var("AV2_STREAMS").unwrap_or(default.into());
    let files = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path());
    let mut files: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "obu")).collect();
    files.sort();
    files
}

/// The coded frames of all streams, with the stream names.
fn frames() -> Vec<(String, CodedFrame)> {
    let mut frames = Vec::new();
    for path in streams() {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(&path).unwrap();
        let mut decoder = Decoder::default();
        for obu in ObuIter::new(&data) {
            frames.extend(decoder.parse(&obu.unwrap()).unwrap().map(|f| (name.clone(), f)));
        }
    }
    frames
}

/// Filters `input` on both sides and describes the first difference of each
/// stage and plane.
fn compare(pass: &mut FilterPass, coded: &CodedFrame, input: &[Plane]) -> Vec<String> {
    let mut stages = Vec::new();
    coded.filter(input.to_vec(), &mut |stage, planes| stages.push((stage, planes.to_vec())));
    let mut wrong = Vec::new();
    for (stage, expected) in &stages {
        let last = match stage {
            Stage::Reconstruction => continue,
            Stage::Deblocking => FilterStage::Deblocking,
            Stage::Cdef => FilterStage::Cdef,
            Stage::Ccso => FilterStage::Ccso,
            Stage::Restoration => FilterStage::Restoration,
        };
        let mut planes = input.to_vec();
        pass.run(&coded.sequence, &coded.header, &coded.parsed, &mut planes, last).unwrap();
        for (i, (actual, expected)) in planes.iter().zip(expected).enumerate() {
            let differs = |&y: &usize| actual.row(y) != expected.row(y);
            if let Some(y) = (0..actual.height).find(differs) {
                let (a, e) = (actual.row(y), expected.row(y));
                let x = (0..a.len()).find(|&x| a[x] != e[x]).unwrap();
                wrong.push(format!("{stage:?} plane {i} at {x},{y}: {} not {}", a[x], e[x]));
            }
        }
    }
    wrong
}

#[test]
fn filters_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let frames = frames();
    for (name, coded) in &frames {
        let mut input = Vec::new();
        coded.reconstruct(&mut |stage, planes| {
            if stage == Stage::Reconstruction {
                input = planes.to_vec();
            }
        });
        let found = compare(&mut pass, coded, &input);
        wrong.extend(found.iter().map(|w| format!("{name}: {w}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
    println!("{} frames match on {}", frames.len(), context.device_name());
}

/// Random samples reach extreme values and classes that real pictures do not.
#[test]
fn filters_match_on_random_samples() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let mut rng = Rng(3);
    for (name, mut coded) in frames() {
        let bit_depth = u32::from(coded.sequence.bit_depth);
        let planes = coded.reconstruct(&mut |_, _| ()).planes;
        for contrast in [4, 6, bit_depth] {
            let mut input = planes.clone();
            for plane in &mut input {
                let stride = plane.stride;
                for (i, sample) in plane.data.iter_mut().enumerate() {
                    // Rows, columns or samples get their own level, by area.
                    let (x, y) = (i % stride, i / stride);
                    let seed = match (x / 32 + y / 32) % 3 {
                        0 => Rng((y as u32 + 1) * 7919).next_u32(),
                        1 => Rng((x as u32 + 1) * 104_729).next_u32(),
                        _ => rng.next_u32(),
                    };
                    let noise = (seed >> 7) & ((1 << contrast) - 1);
                    let level = ((1 << bit_depth) - (1 << contrast)) / 2;
                    *sample = (level + noise) as u16;
                }
            }
            // Use the classified filter everywhere if the stream uses restoration.
            if coded.header.lr[0].restoration_type != RestorationType::None {
                let units = &mut coded.parsed.lr_units[0];
                let (rows, cols) = (units.rows, units.cols);
                let mut unit = units.at(0, 0);
                unit.restoration_type = RestorationType::PcWiener;
                units.fill((0, 0), (rows, cols), unit);
            }
            let found = compare(&mut pass, &coded, &input);
            wrong.extend(found.iter().map(|w| format!("{name}, contrast {contrast}: {w}")));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}
