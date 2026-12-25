//! Cross component sample offset, section 7.19.

/// CCSO_Quant_Sz\[scale index\]\[quantizer index\].
pub const QUANT_SIZE: [[i32; 4]; 4] =
    [[16, 8, 32, 0], [56, 40, 64, 128], [48, 24, 96, 192], [80, 112, 160, 256]];

/// Ccso_Pos: (row, column) of the first luma neighbor; the second is opposite.
pub const POSITIONS: [(isize, isize); 7] =
    [(-1, 0), (0, -1), (-1, -1), (-1, 1), (-1, -2), (1, -2), (0, 2)];

/// ccso_score()
pub fn score(diff: i32, quant_step: i32, edge_classifier: u8) -> usize {
    if diff > quant_step && edge_classifier == 0 {
        2
    } else {
        usize::from(diff >= -quant_step)
    }
}
