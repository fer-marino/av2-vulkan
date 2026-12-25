//! Compares the GPU inverse transforms with the scalar model, which is itself
//! tested against the reference decoder. Needs a Vulkan device; a software
//! driver such as lavapipe is enough.
use av2_dsp::{testing::*, transform::*};
use av2_gpu::{Context, TransformBatch, TransformPass};

/// A plane in which every (size, type) appears with every kind of data.
fn check(pass: &mut TransformPass, bit_depth: u32) -> usize {
    let mut cases = Vec::new();
    for size in TxSize::all() {
        for ddt in [false, true] {
            for tx_type in 0..16 {
                cases.extend(TxKind::from_tx_type(tx_type, size, ddt).map(|kind| (size, kind)));
            }
        }
    }
    cases.extend([(TxSize::TX_4X4, TxKind::Wht); 7]);

    // One 64x64 cell per block leaves untouched samples around small blocks,
    // which catches writes outside the block.
    const COLUMNS: usize = 32;
    let stride = COLUMNS * 64;
    let count = cases.len() * FILLS.len();
    let mut rng = Rng(7 + bit_depth);
    let max = (1 << bit_depth) - 1;
    let mut expected: Vec<u16> =
        (0..count.div_ceil(COLUMNS) * 64 * stride).map(|_| (rng.next_u32() & max) as u16).collect();
    let mut actual = expected.clone();
    let mut batch = TransformBatch::new(stride);
    let mut placed = Vec::new();
    for (i, (&(size, kind), fill)) in cases.iter().flat_map(|c| FILLS.map(|f| (c, f))).enumerate() {
        let (w, h) = size.dims();
        let x = i % COLUMNS * 64 + (64 - w) / 8 * 4;
        let y = i / COLUMNS * 64 + (64 - h) / 8 * 4;
        let coefs = coefficients(&mut rng, size, bit_depth, fill);
        batch.push((x, y), size, kind, &coefs);
        inverse_add(size, kind, bit_depth, &coefs, &mut expected[y * stride + x..], stride);
        placed.push((size, kind, fill));
    }
    pass.run(&batch, bit_depth, &mut actual).unwrap();
    for (at, (a, e)) in actual.iter().zip(&expected).enumerate() {
        let (x, y) = (at % stride, at / stride);
        assert_eq!(a, e, "{bit_depth} bit at {x},{y}: {:?}", placed.get(y / 64 * COLUMNS + x / 64));
    }
    count
}

#[test]
fn gpu_matches_scalar_model() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = TransformPass::new(&context).unwrap();
    let blocks = check(&mut pass, 8) + check(&mut pass, 10);
    println!("{blocks} blocks match on {}", context.device_name());
    assert_eq!(context.validation_errors(), 0);
}
