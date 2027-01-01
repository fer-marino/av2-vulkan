//! Encodes and decodes pictures.
use av2_bitstream::ObuIter;
use av2_decoder::{Decoder, Stage};
use av2_dsp::plane::Plane;
use av2_encoder::{Encoder, Picture, Settings};

/// Waves, edges and noise
fn picture(width: usize, height: usize, bit_depth: u8) -> Picture {
    let mut state = 1u32;
    let plane = |i: usize| {
        let ss = usize::from(i > 0);
        let mut plane = Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss));
        for y in 0..plane.height {
            for x in 0..plane.width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let (fx, fy) = ((x << ss) as f32, (y << ss) as f32);
                let wave = (fx / 17.0 + fy / 31.0 + i as f32).sin() * 40.0;
                let edge =
                    if ((fx * 2.0 + fy) as usize / 90).is_multiple_of(2) { 30.0 } else { -20.0 };
                let noise = if x < plane.width / 2 { (state >> 24) as f32 / 16.0 } else { 0.0 };
                let value = 110.0 + wave + edge + noise;
                let row = &mut plane.block_mut(0, y)[x];
                *row = (value * (1u32 << (bit_depth - 8)) as f32) as u16;
            }
        }
        plane
    };
    Picture { width, height, planes: [0, 1, 2].map(plane) }
}

/// A part of `picture` that moves, and a square that moves in the other direction
fn moved(picture: &Picture, (width, height): (usize, usize), i: usize) -> Picture {
    let planes = [0, 1, 2].map(|plane| {
        let ss = usize::from(plane > 0);
        let source = &picture.planes[plane];
        let mut target = Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss));
        for y in 0..target.height {
            for x in 0..target.width {
                let square = (100..130).contains(&((x << ss) + 6 * i)) && (y << ss) < 50;
                let step = if square { 0 } else { i };
                target.block_mut(x, y)[0] = source.at(x + 5 * step / (1 + ss), y + 2 * step) as u16;
            }
        }
        target
    });
    Picture { width, height, planes }
}

/// Checks that the decoder reconstructs what the encoder expects.
fn check(
    size: (usize, usize),
    bit_depth: u8,
    quantizers: &[i32],
    pictures: &[Picture],
    key_interval: u32,
) {
    for &q_index in quantizers {
        let settings = Settings { q_index, key_interval, ..Default::default() };
        let mut encoder = Encoder::new(size, bit_depth, settings).unwrap();
        let mut decoder = Decoder::default();
        for (i, picture) in pictures.iter().enumerate() {
            let encoded = encoder.encode(picture).unwrap();
            let is_key = i == 0 || key_interval > 0 && i % key_interval as usize == 0;
            assert_eq!(encoded.is_key, is_key);
            let area = encoded.picture.visible();
            assert_eq!((area.x, area.y), (0, 0));
            assert_eq!((area.width as usize, area.height as usize), size);
            let mut count = 0;
            for obu in ObuIter::new(&encoded.data) {
                let inspect = &mut |_: &_, stage: Stage, planes: &[Plane]| {
                    if stage != Stage::Reconstruction {
                        return;
                    }
                    count += 1;
                    for (plane, expected) in encoded.planes.iter().enumerate() {
                        for y in 0..expected.height {
                            let rows = (planes[plane].row(y), expected.row(y));
                            let x = (0..expected.width).find(|&x| rows.0[x] != rows.1[x]);
                            let context = format!("{size:?} q {q_index} picture {i} plane {plane}");
                            assert_eq!(x, None, "{context} row {y}");
                        }
                    }
                };
                decoder.decode_with(&obu.unwrap(), inspect).unwrap();
            }
            assert_eq!(count, 1);
        }
    }
}

#[test]
fn key_frames() {
    for (width, height, bit_depth) in [(64, 64, 8), (200, 136, 8), (322, 190, 10)] {
        let picture = picture(width, height, bit_depth);
        let quantizers = &[1, 40, 110, 160, 230];
        check((width, height), bit_depth, quantizers, &[picture.clone(), picture], 1);
    }
}

#[test]
fn inter_frames() {
    let sizes = [((200, 136), 8, [40, 160]), ((131, 67), 10, [1, 110])];
    for (size @ (width, height), bit_depth, quantizers) in sizes {
        let large = picture(width + 40, height + 20, bit_depth);
        let pictures: Vec<_> = (0..6).map(|i| moved(&large, size, i)).collect();
        check(size, bit_depth, &quantizers, &pictures, 0);
        check(size, bit_depth, &quantizers[1..], &pictures[..4], 2);
    }
}

#[test]
fn groups_of_pictures() {
    check_group((200, 136), 8, 8, None);
    check_group((131, 67), 10, 3, None);
}

/// There are enough places for the frames that are in use.
#[test]
fn groups_of_all_sizes() {
    // The order of a group only depends on its size.
    for group in [5, 7, 9, 12, 14, 16] {
        check_pictures((64, 64), 8, (group, 0, 2 * group + 2), None);
    }
}

/// A new scene begins with a key frame, also inside a group.
#[test]
fn key_frames_at_cuts() {
    let size = (64, 64);
    let scenes = [picture(104, 84, 8), {
        let mut other = picture(104, 84, 8);
        other.planes[0].data.iter_mut().for_each(|v| *v = 255 - *v / 8);
        other
    }];
    for (key_interval, expected) in [(100, vec![0, 10]), (0, vec![0])] {
        let settings = Settings { q_index: 150, key_interval, group: 4, fast: true };
        let mut encoder = Encoder::new(size, 8, settings).unwrap();
        let mut encoded = Vec::new();
        for i in 0..13 {
            let scene = &scenes[usize::from(i >= 10)];
            encoded.extend(encoder.push(&moved(scene, size, i % 10)).unwrap());
        }
        encoded.extend(encoder.finish().unwrap());
        assert_eq!(encoded.len(), 13);
        let keys = (0..13).filter(|&i| encoded[i].is_key).collect::<Vec<_>>();
        assert_eq!(keys, expected);
    }
}

#[test]
fn groups_of_pictures_with_a_device() {
    let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
    check_group((131, 67), 8, 4, Some(&context));
    assert_eq!(context.validation_errors(), 0);
}

/// What programs leave in device memory must not matter for later pictures.
#[test]
fn earlier_pictures_do_not_matter_with_a_device() {
    let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
    let size = (192, 128);
    let large = picture(size.0 + 40, size.1 + 20, 8);
    let mut other = picture(size.0 + 40, size.1 + 20, 8);
    for plane in &mut other.planes {
        plane.data.reverse();
    }
    let settings = Settings { q_index: 100, key_interval: 3, group: 2, fast: true };
    let mut encoder = Encoder::new(size, 8, settings).unwrap();
    encoder.use_device(&context).unwrap();
    let mut encoded = Vec::new();
    for source in [&large, &other, &large] {
        for i in 0..3 {
            encoded.extend(encoder.push(&moved(source, size, i)).unwrap());
        }
    }
    encoded.extend(encoder.finish().unwrap());
    let data: Vec<_> = encoded.iter().map(|encoded| &encoded.data).collect();
    assert_eq!(data.len(), 9);
    for i in 0..3 {
        assert!(data[i] == data[6 + i], "frame {i}");
    }
}

/// [`check_pictures`] with two key frames
fn check_group(
    size: (usize, usize),
    bit_depth: u8,
    group: usize,
    device: Option<&std::sync::Arc<av2_gpu::Context>>,
) {
    check_pictures(size, bit_depth, (group, 13, 23), device);
}

/// Checks that the decoder shows groups of pictures in order, as the encoder expects them. With a
/// device, the encoder is fast.
fn check_pictures(
    size @ (width, height): (usize, usize),
    bit_depth: u8,
    (group, key_interval, count): (usize, u32, usize),
    device: Option<&std::sync::Arc<av2_gpu::Context>>,
) {
    let large = picture(width + 40, height + 20, bit_depth);
    let fast = device.is_some();
    let settings = Settings { q_index: 120, key_interval, group, fast };
    let mut encoder = Encoder::new(size, bit_depth, settings).unwrap();
    if let Some(context) = device {
        encoder.use_device(context).unwrap();
    }
    let mut decoder = Decoder::default();
    let (mut shown, mut expected) = (Vec::new(), Vec::new());
    let mut take = |encoded: Vec<av2_encoder::Encoded>| {
        for encoded in encoded {
            for obu in ObuIter::new(&encoded.data) {
                shown.extend(decoder.decode(&obu.unwrap()).unwrap());
            }
            let first = if encoded.is_key { expected.len() } else { first_of(&expected) };
            let index = first + encoded.order_hint as usize;
            expected.resize(expected.len().max(index + 1), None);
            expected[index] = Some(encoded.picture);
        }
    };
    for i in 0..count {
        take(encoder.push(&moved(&large, size, i)).unwrap());
    }
    take(encoder.finish().unwrap());
    assert_eq!((shown.len(), expected.len()), (count, count));
    for (i, (shown, expected)) in shown.iter().zip(&expected).enumerate() {
        let expected = expected.as_ref().expect("a coded picture");
        for (shown, expected) in shown.planes.iter().zip(&expected.planes) {
            assert!(shown.data == expected.data, "picture {i}");
        }
    }
}

/// Where the pictures since the last key frame begin
fn first_of<T: AsRef<av2_decoder::Frame>>(pictures: &[Option<T>]) -> usize {
    let hint = |picture: &Option<T>| picture.as_ref().map(|picture| picture.as_ref().order_hint);
    pictures.iter().rposition(|picture| hint(picture) == Some(0)).unwrap_or(0)
}

#[test]
fn more_frames_than_order_hints() {
    let size = (64, 64);
    let large = picture(104, 84, 8);
    let settings = Settings { q_index: 200, key_interval: 0, ..Default::default() };
    let mut encoder = Encoder::new(size, 8, settings).unwrap();
    for i in 0..300 {
        encoder.encode(&moved(&large, size, i % 7)).unwrap();
    }
}

#[test]
fn plans_of_the_device_are_nearly_as_good() {
    let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
    let size = (136, 72);
    for bit_depth in [8, 10] {
        let large = picture(176, 92, bit_depth);
        let settings = Settings { q_index: 120, key_interval: 0, ..Default::default() };
        let mut encoders = [0, 1].map(|_| Encoder::new(size, bit_depth, settings).unwrap());
        encoders[1].use_device(&context).unwrap();
        let mut decoder = Decoder::default();
        let mut sums = [0, 0];
        for i in 0..3 {
            let mut picture = moved(&large, size, i);
            if i == 2 {
                picture.planes[0].data.fill(90);
            }
            let [a, b] = encoders.each_mut().map(|encoder| encoder.encode(&picture).unwrap());
            sums = [sums[0] + a.data.len(), sums[1] + b.data.len()];
            let shown =
                ObuIter::new(&b.data).flat_map(|obu| decoder.decode(&obu.unwrap()).unwrap());
            let shown: Vec<_> = shown.collect();
            assert_eq!(shown.len(), 1);
            for (decoded, own) in shown[0].planes.iter().zip(&b.picture.planes) {
                assert!(decoded.data == own.data, "picture {i}");
            }
        }
        assert!(sums[1] * 10 < sums[0] * 11, "{sums:?} bytes");
    }
    assert_eq!(context.validation_errors(), 0);
}

#[test]
fn rejects_what_it_cannot_encode() {
    let new = |size, bit_depth, q_index| {
        Encoder::new(size, bit_depth, Settings { q_index, ..Default::default() }).is_ok()
    };
    assert!(new((64, 64), 8, 255));
    assert!(!new((64, 64), 8, 0));
    assert!(!new((64, 64), 8, 256));
    assert!(new((64, 64), 10, 303));
    assert!(!new((64, 64), 12, 100));
    assert!(!new((0, 64), 8, 100));
}
