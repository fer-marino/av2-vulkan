//! Compares every inverse transform with the reference decoder (AVM v1.0.0).
//! golden_txfm.txt is the output of tools/golden_txfm.c.
use av2_dsp::{testing::*, transform::*};

#[test]
fn inverse_transforms_match_reference() {
    let mut cases = 0;
    for line in include_str!("golden_txfm.txt").lines() {
        let fields: Vec<_> = line.split(' ').collect();
        let [size, tx_type, bit_depth, ddt] =
            [0, 1, 2, 3].map(|i| fields[i].parse::<i32>().unwrap());
        let expected = u32::from_str_radix(fields[4], 16).unwrap();

        let tx_size = TxSize::from_index(size as usize).unwrap();
        let kind = if tx_type < 0 {
            TxKind::Wht
        } else {
            TxKind::from_tx_type(tx_type as usize, tx_size, ddt == 1).unwrap()
        };
        let mut rng = Rng((1 + size + 32 * tx_type.max(0) + 512 * ddt + 1024 * bit_depth) as u32);
        let bit_depth = bit_depth as u32;
        let (w, h) = tx_size.dims();
        let mut hash = FNV_START;
        for fill in FILLS {
            let coefs = coefficients(&mut rng, tx_size, bit_depth, fill);
            let mut dst: Vec<u16> =
                (0..w * h).map(|_| (rng.next_u32() & ((1 << bit_depth) - 1)) as u16).collect();
            inverse_add(tx_size, kind, bit_depth, &coefs, &mut dst, w);
            hash = dst.iter().fold(hash, |hash, &p| fnv1a(hash, p));
        }
        assert_eq!(hash, expected, "{tx_size:?} {kind:?} {bit_depth} bit");
        cases += 1;
    }
    assert!(cases > 800, "only {cases} cases");
}
