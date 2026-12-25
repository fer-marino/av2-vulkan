//! Compares the GPU in-loop filters with the CPU decoder, which is itself
//! tested against the reference decoder on the same streams.
use av2_bitstream::{CodedFrame, RestorationType};
use av2_decoder::{filter, motion, plan::InterPlan, SubPus};
use av2_dsp::{plane::Plane, testing::Rng};
use av2_gpu::{Context, FilterPass};
use common::{differences, frames, streams, TestFrame};

mod common;

/// Filters `input` on both sides and describes the first difference of each
/// stage and plane.
fn compare(
    pass: &mut FilterPass,
    coded: &CodedFrame,
    sub_pus: &SubPus,
    input: &[Plane],
) -> Vec<String> {
    let mut stages = Vec::new();
    filter(coded, input.to_vec(), sub_pus, &mut |stage, planes| {
        stages.push((stage, planes.to_vec()))
    });
    let mut wrong = Vec::new();
    for (stage, expected) in &stages {
        let mut planes = input.to_vec();
        pass.run(coded, sub_pus, &mut planes, *stage).unwrap();
        wrong.extend(differences(&planes, expected).iter().map(|d| format!("{stage:?} {d}")));
    }
    wrong
}

fn sub_pus(frame: &TestFrame) -> SubPus {
    let motion = motion(&frame.coded, &frame.refs).unwrap();
    InterPlan::new(&frame.coded, &motion).sub_pus
}

#[test]
fn filters_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let mut count = 0;
    for frame in streams().iter().flat_map(frames) {
        let input = &frame.stages[0].1;
        let found = compare(&mut pass, &frame.coded, &sub_pus(&frame), input);
        wrong.extend(found.iter().map(|w| format!("{}: {w}", frame.name)));
        count += 1;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
    println!("{count} frames match on {}", context.device_name());
}

/// Random samples reach extreme values and classes that real pictures do not.
#[test]
fn filters_match_on_random_samples() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let mut rng = Rng(3);
    for frame in streams().iter().flat_map(frames) {
        let sub_pus = sub_pus(&frame);
        let TestFrame { name, mut coded, stages, .. } = frame;
        let bit_depth = u32::from(coded.sequence.bit_depth);
        let planes = &stages[0].1;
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
            let found = compare(&mut pass, &coded, &sub_pus, &input);
            wrong.extend(found.iter().map(|w| format!("{name}, contrast {contrast}: {w}")));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}
