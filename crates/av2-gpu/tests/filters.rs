//! Compares the GPU in-loop filters with the CPU decoder, which is itself
//! tested against the reference decoder on the same streams.
use av2_bitstream::{CodedFrame, FrameHeader, GdfParams, RestorationType};
use av2_decoder::{Stage, SubPus, filter, plan::sub_pus};
use av2_dsp::{plane::Plane, testing::Rng};
use av2_gpu::{Context, FilterPass, FilterTrials};
use common::{TestFrame, differences, frames, streams};
use std::sync::Arc;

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
        pass.run(coded, &mut planes, *stage).unwrap();
        wrong.extend(differences(&planes, expected).iter().map(|d| format!("{stage:?} {d}")));
    }
    wrong
}

#[test]
fn filters_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut wrong = Vec::new();
    let mut count = 0;
    for frame in streams().iter().flat_map(frames) {
        let input = &frame.stages[0].1;
        let found = compare(&mut pass, &frame.coded, &sub_pus(&frame.coded), input);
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
        let sub_pus = sub_pus(&frame.coded);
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

#[test]
fn trials_match_single_filters() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FilterPass::new(&context).unwrap();
    let mut trials = FilterTrials::new(&context).unwrap();
    // Some rows and columns at the end do not count.
    let visible = |planes: &[Plane]| [planes[0].width - 10, planes[0].height - 7];
    let errors = |planes: &[Plane], source: &[Plane]| -> [u64; 3] {
        let of_plane = |i: usize| {
            let Some((a, b)) = planes.get(i).zip(source.get(i)) else { return 0 };
            let part = |all: usize, own: usize, luma: usize| (all * own).div_ceil(luma);
            let [width, height] = visible(planes);
            let width = part(width, a.width, planes[0].width);
            let height = part(height, a.height, planes[0].height);
            let rows = a.data.chunks(a.stride).zip(b.data.chunks(b.stride)).take(height);
            let row = |(a, b): (&[u16], &[u16])| {
                a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b)).pow(2)).sum::<u64>()
            };
            rows.map(|(a_row, b_row)| row((&a_row[..width], b_row))).sum()
        };
        std::array::from_fn(of_plane)
    };
    let mut count = 0;
    for frame in streams().iter().flat_map(frames) {
        let TestFrame { name, coded, stages, .. } = frame;
        if coded.sequence.bit_depth > 10 || coded.header.cdef.is_none() {
            continue;
        }
        let (input, source) = (&stages[0].1, &stages[1].1);
        let mut run = |planes: &[Plane], header: &FrameHeader, last| {
            let mut frame = coded.clone();
            frame.header = Arc::new(header.clone());
            let mut planes = planes.to_vec();
            pass.run(&frame, &mut planes, last).unwrap();
            planes
        };
        let with_delta = |delta: i32| {
            let mut header = FrameHeader::clone(&coded.header);
            (header.deblock, header.deblock_delta_q, header.cdef) = ([true; 4], [delta; 4], None);
            header
        };
        trials.start(&coded, input, source, visible(input)).unwrap();
        let headers = [0, 3, -3].map(with_delta);
        let found = trials.errors(&coded, None, &headers, Stage::Deblocking).unwrap();
        let expected =
            headers.each_ref().map(|h| errors(&run(input, h, Stage::Deblocking), source));
        assert_eq!(found, expected, "{name}: deblocking");

        let deblocked = run(input, &headers[1], Stage::Deblocking);
        let mut cdef = FrameHeader::clone(&coded.header);
        cdef.deblock = [false; 4];
        let mut stronger = cdef.clone();
        stronger.cdef.iter_mut().flat_map(|c| &mut c.strengths).for_each(|s| s.y_pri ^= 5);
        let headers = [cdef, stronger];
        let expected = headers.each_ref().map(|h| run(&deblocked, h, Stage::Cdef));
        let found = trials.errors(&coded, Some(&with_delta(3)), &headers, Stage::Cdef).unwrap();
        assert_eq!(found, expected.each_ref().map(|p| errors(p, source)), "{name}: CDEF");
        let mut planes = input.to_vec();
        trials.finish(&coded, &headers[1], &mut planes, Stage::Cdef).unwrap();
        let wrong = differences(&planes, &expected[1]);
        assert!(wrong.is_empty(), "{name}: {}", wrong.join(", "));

        // Each of these needs its own parameters of the frame.
        let with_detail = |pic_qc_idx, pix_scale| {
            let mut header = headers[1].clone();
            header.lr.iter_mut().for_each(|lr| lr.restoration_type = RestorationType::None);
            header.ccso = Default::default();
            header.gdf =
                Some(GdfParams { block_size: 128, per_block: false, pic_qc_idx, pix_scale });
            header
        };
        let headers = [with_detail(0, 1), with_detail(3, 1), with_detail(3, 4)];
        let expected = headers.each_ref().map(|h| run(&deblocked, h, Stage::Restoration));
        let found = trials.errors(&coded, None, &headers, Stage::Restoration).unwrap();
        assert_eq!(found, expected.each_ref().map(|p| errors(p, source)), "{name}: details");
        count += 1;
    }
    assert!(count > 0);
    assert_eq!(context.validation_errors(), 0);
}
