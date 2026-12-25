//! Arithmetic shared by several processes.

/// Round2(): rounds to the nearest integer, halves up.
#[inline]
pub fn round2(v: i32, shift: u32) -> i32 {
    (v + (1 << shift >> 1)) >> shift
}

/// Round2Signed(): rounds halves away from zero.
#[inline]
pub fn round2_signed(v: i64, shift: u32) -> i64 {
    let magnitude = (v.abs() + (1 << shift >> 1)) >> shift;
    if v < 0 {
        -magnitude
    } else {
        magnitude
    }
}

const DIV_LUT_BITS: u32 = 7;
const DIV_LUT_PREC_BITS: u32 = 9;

/// Div_Lut: 1 / (1 + index / 128) with 9 fractional bits.
const DIV_LUT: [i32; 129] = {
    let mut lut = [0; 129];
    let mut i = 0;
    while i < lut.len() {
        lut[i] = ((1 << 17) / (128 + i as i32) + 1) >> 1;
        i += 1;
    }
    lut
};

/// `v` without its leading one, scaled to DIV_LUT_BITS.
fn mantissa(v: u64) -> i32 {
    let (n, rest) = (v.ilog2(), v - (1 << v.ilog2()));
    (if n > DIV_LUT_BITS {
        (rest + (1 << (n - DIV_LUT_BITS) >> 1)) >> (n - DIV_LUT_BITS)
    } else {
        rest << (DIV_LUT_BITS - n)
    }) as i32
}

/// The resolve divisor process, section 7.13.3.22: `(shift, factor)` for `d` > 0.
pub fn resolve_divisor(d: u32) -> (u32, i32) {
    resolve_divisor64(d.into())
}

pub fn resolve_divisor64(d: u64) -> (u32, i32) {
    (d.ilog2() + DIV_LUT_PREC_BITS, DIV_LUT[mantissa(d) as usize])
}

/// approx_divide()
pub fn approx_divide(num: i32, den: u32) -> i32 {
    let (shift, factor) = resolve_divisor(den);
    ((i64::from(num) * i64::from(factor) + (1 << shift >> 1)) >> shift) as i32
}

/// resolve_division(): approximates `(n << shift) / d` for `n` != 0 and `d` > 0.
pub fn resolve_division(n: i32, d: u32, shift: i32) -> i32 {
    let abs = n.unsigned_abs();
    let shift_add = d.ilog2() as i32 - abs.ilog2() as i32 - shift;
    let max = (2 << shift) - 1;
    let shift0 = (DIV_LUT_PREC_BITS + DIV_LUT_BITS) as i32 + shift_add;
    let result = if shift_add > 1 {
        0
    } else if shift0 >= 0 {
        // fN keeps the leading one.
        (DIV_LUT[mantissa(d.into()) as usize] * (mantissa(abs.into()) + (1 << DIV_LUT_BITS)))
            >> shift0
    } else {
        max
    };
    result.min(max) * n.signum()
}
