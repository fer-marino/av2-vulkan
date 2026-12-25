//! Streams for the tests, and comparison of planes.
use av2_bitstream::{CodedFrame, Event, ObuIter, StreamParser};
use av2_dsp::plane::Plane;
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
pub fn frames() -> Vec<(String, CodedFrame)> {
    let mut frames = Vec::new();
    for path in streams() {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(&path).unwrap();
        let mut parser = StreamParser::default();
        for obu in ObuIter::new(&data) {
            for event in parser.parse(&obu.unwrap()).unwrap() {
                if let Event::Decode(frame) = event {
                    frames.push((name.clone(), *frame));
                }
            }
        }
    }
    frames
}

/// Describes the first difference of each plane.
pub fn differences(actual: &[Plane], expected: &[Plane]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let differs = |&y: &usize| actual.row(y) != expected.row(y);
        if let Some(y) = (0..actual.height).find(differs) {
            let (a, e) = (actual.row(y), expected.row(y));
            let x = (0..a.len()).find(|&x| a[x] != e[x]).unwrap();
            wrong.push(format!("plane {i} at {x},{y}: {} not {}", a[x], e[x]));
        }
    }
    wrong
}
