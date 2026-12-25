//! Decodes whole frames on the GPU and compares them with the CPU decoder, which
//! is itself tested against the reference decoder on the same streams.
use av2_decoder::{reconstruct, Stage};
use av2_gpu::{Context, FramePass};
use common::{differences, frames};

mod common;

#[test]
fn frames_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FramePass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let frames = frames();
    for (name, coded) in &frames {
        let mut stages = Vec::new();
        reconstruct(coded, &[], &mut |stage, planes| stages.push((stage, planes.to_vec())))
            .unwrap();
        for (stage, expected) in &stages {
            if matches!(stage, Stage::Reconstruction | Stage::Restoration) {
                let planes = pass.run(coded, *stage).unwrap();
                let found = differences(&planes, expected);
                wrong.extend(found.iter().map(|d| format!("{name}: {stage:?} {d}")));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
    println!("{} frames match on {}", frames.len(), context.device_name());
}
