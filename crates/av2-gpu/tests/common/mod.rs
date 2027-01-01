//! Streams for the tests, and comparison of planes.
use av2_bitstream::{CodedFrame, ObuIter, Result};
use av2_decoder::{FrameStore, Reference, Stage, reconstruct};
use av2_dsp::plane::Plane;
use std::{path::PathBuf, sync::Arc};

/// Streams of `AV2_STREAMS`, a directory, or else those of the CPU decoder.
pub fn streams() -> Vec<PathBuf> {
    let default = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data");
    let dirs = match std::env::var("AV2_STREAMS") {
        Ok(dir) => vec![PathBuf::from(dir)],
        Err(_) => {
            let directory = |name| PathBuf::from(default).join(name);
            vec![default.into(), directory("inter"), directory("others")]
        }
    };
    let files = dirs.iter().flat_map(|dir| std::fs::read_dir(dir).unwrap());
    let files = files.map(|entry| entry.unwrap().path());
    let mut files: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "obu")).collect();
    files.sort();
    files
}

/// A frame that the CPU decoded.
#[allow(dead_code)]
pub struct TestFrame {
    pub name: String,
    pub coded: CodedFrame,
    pub refs: Vec<Option<Reference>>,
    pub stages: Vec<(Stage, Vec<Plane>)>,
}

/// The frames of a stream in decoding order.
pub fn frames(path: &PathBuf) -> Vec<TestFrame> {
    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
    let data = std::fs::read(path).unwrap();
    let mut store = FrameStore::default();
    let mut frames = Vec::new();
    for obu in ObuIter::new(&data) {
        let decode = |coded: &Arc<CodedFrame>, refs: &[Option<Reference>]| -> Result<_> {
            let mut stages = Vec::new();
            let mut keep = |stage, planes: &[Plane]| stages.push((stage, planes.to_vec()));
            let decoded = reconstruct(coded, refs, &mut keep);
            let name = format!("{stem} frame {}", frames.len());
            frames.push(TestFrame {
                name,
                coded: CodedFrame::clone(coded),
                refs: refs.to_vec(),
                stages,
            });
            decoded
        };
        store.decode(Some(&obu.unwrap()), decode).unwrap();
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
