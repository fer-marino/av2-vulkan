//! Cross component sample offset, section 7.19.

/// CCSO_Quant_Sz\[scale index\]\[quantizer index\].
pub const QUANT_SIZE: [[i32; 4]; 4] =
    [[16, 8, 32, 0], [56, 40, 64, 128], [48, 24, 96, 192], [80, 112, 160, 256]];
