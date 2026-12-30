//! The symbol decoder, section 8.2.
use crate::tables::lookup::{PARA_ADJUSTMENT_LIST, PROB_INC};
use crate::{Error, Result};

/// Where the symbols of a tile come from, or go to: the parser of the tile data also writes
/// them, because both need the same contexts.
pub trait Symbols {
    /// read_symbol(). A CDF for N symbols has `LEN` = N + 1 entries.
    #[track_caller]
    fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize;

    /// read_bool()
    #[track_caller]
    fn bit(&mut self) -> bool;

    /// exit_symbol(): checks that the tile did not end early.
    fn finish(&self) -> Result<()>;

    /// Whether the underlying decoder has clearly overrun the end of the tile data.
    fn is_overrun(&self) -> bool {
        false
    }

    #[inline]
    #[track_caller]
    fn flag(&mut self, cdf: &mut [u16; 3]) -> bool {
        self.symbol(cdf) != 0
    }

    /// read_literal()
    #[inline]
    #[track_caller]
    fn literal(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |v, _| v << 1 | u32::from(self.bit()))
    }

    /// The NS(n) descriptor.
    #[track_caller]
    fn ns(&mut self, n: u32) -> u32 {
        assert!(n > 0, "ns(0)");
        let w = n.ilog2() + 1;
        let m = ((1u64 << w) - u64::from(n)) as u32;
        let v = self.literal(w - 1);
        if v < m { v } else { (v << 1) - m + self.literal(1) }
    }
}

/// Arithmetic decoder for one tile.
///
/// `window` holds SymbolValue in its top 16 bits, followed by `count` bits that
/// have been loaded but not used yet. As in the specification, all stream bits
/// are inverted, so that the zeros after the end of the data become ones.
pub struct SymbolDecoder<'a> {
    data: &'a [u8],
    /// Bytes loaded so far, including the padding after the end of `data`.
    loaded: usize,
    window: u64,
    range: u32,
    count: i32,
    update_cdfs: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// init_symbol()
    pub fn new(data: &'a [u8], update_cdfs: bool) -> Self {
        // SymbolValue starts with 15 bits, all of which are still missing.
        let mut decoder =
            Self { data, loaded: 0, window: 0, range: 1 << 15, count: -15, update_cdfs };
        decoder.refill();
        decoder
    }

    fn refill(&mut self) {
        if let Some(next) =
            self.loaded.checked_add(8).and_then(|end| self.data.get(self.loaded..end))
        {
            // The same as below for all bytes at once
            let word = !u64::from_be_bytes(next.try_into().expect("8 bytes"));
            let bytes = (48 - self.count) / 8;
            self.window |= (word >> (64 - 8 * bytes)) << (48 - self.count - 8 * bytes);
            self.loaded += bytes as usize;
            self.count += 8 * bytes;
            return;
        }
        while self.count <= 40 {
            let byte = !self.data.get(self.loaded).copied().unwrap_or(0);
            self.window |= u64::from(byte) << (40 - self.count);
            self.loaded += 1;
            self.count += 8;
        }
    }

    fn consume(&mut self, bits: u32) {
        self.window <<= bits;
        self.count -= bits as i32;
        if self.count < 0 {
            self.refill();
        }
    }

    /// Limits the range to that of a symbol, from `current` to `previous`.
    #[inline(always)]
    fn narrow(&mut self, previous: u32, current: u32) {
        self.window -= u64::from(current) << 48;
        let range = previous - current;
        let bits = range.leading_zeros() - 16;
        self.range = range << bits;
        self.consume(bits);
    }

    /// Like the other code in [`SymbolDecoder::symbol`], but without branches that depend
    /// on the symbol: every lane is computed the same way, so that the compiler can use
    /// SIMD instructions for them.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    #[inline]
    fn symbol_in_lanes<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        assert!((5..=9).contains(&LEN));
        let n = LEN - 1;
        let value = (self.window >> 48) as u16;
        let range = (self.range & 0xff00) as u16;
        // The lanes are the probabilities of the symbols; lanes beyond the alphabet stay zero.
        let count = LEN.min(8);
        let mut p = [0u16; 8];
        p[..count].copy_from_slice(&cdf[..count]);
        let increments = &INCREMENTS[n - 2];
        let used = &USED[n - 1];
        let mut rest = [0u16; 8];
        let mut start = [0u16; 8];
        for i in 0..8 {
            rest[i] = 32768u16.wrapping_sub(p[i]);
            // ((32768 - p) >> 7 << 4 + increment) << 1
            let scaled = ((rest[i] >> 7) << 5).wrapping_add(increments[i] << 1);
            start[i] = ((((u32::from(range) * u32::from(scaled)) >> 16) as u16) << 3) & used[i];
        }
        let symbol = start.iter().filter(|&&s| s > value).count();
        if self.update_cdfs {
            let uses = cdf[n];
            let interval = usize::from(uses > 15) + usize::from(uses > 31);
            // The rate slot cdf[n - 1] is never adapted, so it stays below the table.
            debug_assert!(usize::from(cdf[n - 1]) < PARA_ADJUSTMENT_LIST.len());
            let adjustment = PARA_ADJUSTMENT_LIST[usize::from(cdf[n - 1])][interval];
            let rate = (3 + interval as i32 + n.ilog2().min(2) as i32 + i32::from(adjustment)) & 15;
            for i in 0..8 {
                let less = p[i] >> rate;
                let more = rest[i] >> rate;
                let change = if start[i] <= value { more } else { less.wrapping_neg() };
                p[i] = p[i].wrapping_add(change & used[i]);
            }
            cdf[..count].copy_from_slice(&p[..count]);
            cdf[n] = uses + u16::from(uses < 32);
        }
        let previous = if symbol > 0 { start[symbol - 1].into() } else { self.range };
        self.narrow(previous, start[symbol].into());
        symbol
    }

    /// The same on x86-64, with SSE2 instructions: the compiler vectorizes the lanes of
    /// the larger alphabets on its own, but not those of the four-symbol alphabets, which
    /// are the most frequent, because they have three live lanes only.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[inline]
    fn symbol_in_lanes<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        assert!((5..=9).contains(&LEN));
        use sse::Lanes;
        let n = LEN - 1;
        let value = (self.window >> 48) as u16;
        let range = Lanes::splat((self.range & 0xff00) as u16);
        // The lanes are the probabilities of the symbols and the rate slot, which is
        // masked out; the lanes beyond the alphabet stay zero.
        let p = Lanes::of_cdf(cdf);
        let increments = Lanes::load(&INCREMENTS[n - 2]);
        let used = Lanes::load(&USED[n - 1]);
        let rest = Lanes::splat(32768).wrapping_sub(p);
        // ((32768 - p) >> 7 << 4 + increment) << 1, zero in the lanes that are not
        // probabilities: they then never start above the value.
        let scaled = rest
            .shift_right::<7>()
            .shift_left::<5>()
            .wrapping_add(increments.shift_left::<1>())
            .and(used);
        // Where the range of each symbol starts, without the final shift by 3:
        // ((range >> 8) * scaled >> 8). A lane starts above the value when this is
        // above the value shifted right by 3, since the start is at most 15 bits.
        let start = range.multiply_high(scaled);
        let above = start.unsigned_greater_than(Lanes::splat(value >> 3));
        let symbol = above.count();
        if self.update_cdfs {
            let uses = cdf[n];
            let interval = usize::from(uses > 15) + usize::from(uses > 31);
            // The rate slot cdf[n - 1] is never adapted, so it stays below the table.
            debug_assert!(usize::from(cdf[n - 1]) < PARA_ADJUSTMENT_LIST.len());
            let adjustment = PARA_ADJUSTMENT_LIST[usize::from(cdf[n - 1])][interval];
            let rate = (3 + interval as i32 + n.ilog2().min(2) as i32 + i32::from(adjustment)) & 15;
            // A shift right by `rate` is a multiplication whose high half is taken.
            let (less, more) = if rate == 0 {
                (p, rest)
            } else {
                let factor = Lanes::splat(1u16 << (16 - rate));
                (p.multiply_high(factor), rest.multiply_high(factor))
            };
            let change = more.and_not(above).wrapping_sub(less.and(above));
            p.wrapping_add(change.and(used)).store_prefix(cdf);
            cdf[n] = uses + u16::from(uses < 32);
        }
        // The symbol is the first lane that does not start above the value, and the one
        // before it the last that does; each mask keeps one lane, whose value is the
        // or of the lanes.
        let below = above.not();
        let current = start.and(below.and(above.lane_before())).or_reduce();
        let previous = start.and(above.and(below.lane_after())).or_reduce();
        // The first symbol takes the whole range before it.
        let previous = if symbol == 0 { self.range } else { previous << 3 };
        self.narrow(previous, current << 3);
        symbol
    }
}

impl Symbols for SymbolDecoder<'_> {
    #[inline]
    #[cfg_attr(feature = "trace", track_caller)]
    fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        const {
            assert!(LEN >= 3 && LEN <= 9);
        }
        if LEN >= 5 {
            let symbol = self.symbol_in_lanes(cdf);
            #[cfg(feature = "trace")]
            println!("S{} {symbol} {}", LEN - 1, std::panic::Location::caller());
            return symbol;
        }
        let n = LEN - 1;
        let increments = &PROB_INC[n - 2];
        let value = (self.window >> 48) as u32;
        let mut symbol = 0;
        let mut previous = self.range;
        let current = loop {
            let f = if symbol == n - 1 { 0 } else { 32768 - u32::from(cdf[symbol]) };
            let p = ((f >> 7) << 4) + u32::from(increments[symbol]);
            let current = (((self.range >> 8) * p) >> 7) << 3;
            if value >= current {
                break current;
            }
            previous = current;
            symbol += 1;
        };
        self.narrow(previous, current);
        if self.update_cdfs {
            adapt_cdf(cdf, symbol);
        }
        #[cfg(feature = "trace")]
        println!("S{n} {symbol} {}", std::panic::Location::caller());
        symbol
    }

    #[inline]
    #[cfg_attr(feature = "trace", track_caller)]
    fn bit(&mut self) -> bool {
        let half = u64::from(self.range >> 1) << 48;
        let bit = self.window < half;
        if !bit {
            self.window -= half;
        }
        self.consume(1);
        #[cfg(feature = "trace")]
        println!("B {} {}", u8::from(bit), std::panic::Location::caller());
        bit
    }

    fn finish(&self) -> Result<()> {
        let used = self.loaded as i64 * 8 - i64::from(self.count);
        if used > self.data.len() as i64 * 8 + 14 {
            return Err(Error::UnexpectedEnd);
        }
        Ok(())
    }

    fn is_overrun(&self) -> bool {
        self.loaded > self.data.len().saturating_add(16)
    }
}

/// The coder's CDF adaptation of one symbol (update_cdf, section 8.2.2), exposed so the
/// encoder's rate model can walk its bit estimates with the coder's own adaptation
/// instead of pricing every symbol with the initial CDFs.
pub fn adapt_cdf<const LEN: usize>(cdf: &mut [u16; LEN], symbol: usize) {
    adapt_cdf_slice(cdf, symbol);
}

/// [`adapt_cdf`] on a slice whose length is only known at run time.
pub fn adapt_cdf_slice(cdf: &mut [u16], symbol: usize) {
    let n = cdf.len() - 1;
    let uses = cdf[n];
    let interval = usize::from(uses > 15) + usize::from(uses > 31);
    // The rate slot cdf[n - 1] is never adapted, so it stays below the table.
    debug_assert!(usize::from(cdf[n - 1]) < PARA_ADJUSTMENT_LIST.len());
    let adjustment = PARA_ADJUSTMENT_LIST[usize::from(cdf[n - 1])][interval];
    let rate = 3 + interval as i32 + n.ilog2().min(2) as i32 + i32::from(adjustment);
    for (i, p) in cdf[..n - 1].iter_mut().enumerate() {
        if i < symbol {
            *p -= *p >> rate;
        } else {
            *p += (32768 - *p) >> rate;
        }
    }
    cdf[n] += u16::from(uses < 32);
}

/// For each number of probabilities, the lanes that contain them.
static USED: [[u16; 8]; 8] = {
    let mut used = [[0; 8]; 8];
    let mut count = 0;
    while count < 8 {
        let mut i = 0;
        while i < count {
            used[count][i] = u16::MAX;
            i += 1;
        }
        count += 1;
    }
    used
};

/// PROB_INC with 16 bits.
static INCREMENTS: [[u16; 8]; 7] = {
    let mut increments = [[0; 8]; 7];
    let mut n = 0;
    while n < 7 {
        let mut i = 0;
        while i < 8 {
            increments[n][i] = PROB_INC[n][i] as u16;
            i += 1;
        }
        n += 1;
    }
    increments
};

/// Eight 16-bit lanes in one SSE2 register, for the symbol decoder on x86-64.
///
/// This is the only `unsafe` code of the crate. Every intrinsic needs SSE2, which is part
/// of the x86-64 baseline, so there is nothing to detect at run time.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[allow(unsafe_code)]
#[allow(clippy::missing_safety_doc)]
mod sse {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(super) struct Lanes(__m128i);

    impl Lanes {
        #[inline(always)]
        pub(super) fn splat(value: u16) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_set1_epi16(value as i16) })
        }

        /// Eight values of a table.
        #[inline(always)]
        pub(super) fn load(values: &[u16; 8]) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline; `values` has eight elements.
            Self(unsafe { _mm_loadu_si128(values.as_ptr().cast()) })
        }

        /// The first `LEN - 1` values of a CDF in the low lanes, the others zero: the
        /// probabilities of the symbols and the rate slot. Nothing beyond the CDF is read.
        #[inline(always)]
        pub(super) fn of_cdf<const LEN: usize>(cdf: &[u16; LEN]) -> Self {
            assert!((5..=9).contains(&LEN));
            // SAFETY: SSE2 is guaranteed by cfg(target_feature = "sse2") and LEN is in 5..=9.
            // The loads read at most LEN values: eight with `load` for LEN 9, and four with
            // `loadl` otherwise, then single values.
            unsafe {
                let vector = match LEN {
                    9 => _mm_loadu_si128(cdf.as_ptr().cast()),
                    _ => {
                        let mut vector = _mm_loadl_epi64(cdf.as_ptr().cast());
                        if LEN >= 6 {
                            vector = _mm_insert_epi16(vector, cdf[4] as i32, 4);
                        }
                        if LEN >= 7 {
                            vector = _mm_insert_epi16(vector, cdf[5] as i32, 5);
                        }
                        if LEN >= 8 {
                            vector = _mm_insert_epi16(vector, cdf[6] as i32, 6);
                        }
                        vector
                    }
                };
                Self(vector)
            }
        }

        #[inline(always)]
        pub(super) fn wrapping_sub(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_sub_epi16(self.0, other.0) })
        }

        #[inline(always)]
        pub(super) fn wrapping_add(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_add_epi16(self.0, other.0) })
        }

        #[inline(always)]
        pub(super) fn and(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_and_si128(self.0, other.0) })
        }

        /// The lanes of `self` where `mask` is all zeros.
        #[inline(always)]
        pub(super) fn and_not(self, mask: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_andnot_si128(mask.0, self.0) })
        }

        #[inline(always)]
        pub(super) fn shift_right<const BITS: i32>(self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline; the count is below 16.
            Self(unsafe { _mm_srli_epi16(self.0, BITS) })
        }

        #[inline(always)]
        pub(super) fn shift_left<const BITS: i32>(self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline; the count is below 16.
            Self(unsafe { _mm_slli_epi16(self.0, BITS) })
        }

        /// The high 16 bits of the products of the lanes.
        #[inline(always)]
        pub(super) fn multiply_high(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_mulhi_epu16(self.0, other.0) })
        }

        /// All ones in the lanes that are greater than the lanes of `other`, as unsigned
        /// values. The comparison instruction is signed, so both are biased first.
        #[inline(always)]
        pub(super) fn unsigned_greater_than(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe {
                let bias = _mm_set1_epi16(i16::MIN);
                Self(_mm_cmpgt_epi16(_mm_xor_si128(self.0, bias), _mm_xor_si128(other.0, bias)))
            }
        }

        /// All ones in the lanes that are all zeros.
        #[inline(always)]
        pub(super) fn not(self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_xor_si128(self.0, _mm_set1_epi16(-1)) })
        }

        /// The mask shifted away from lane 0 by one lane, with lane 0 set: lane i then
        /// tells whether the lane before i is set.
        #[inline(always)]
        pub(super) fn lane_before(self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe {
                let shifted = _mm_slli_si128(self.0, 2);
                Self(_mm_or_si128(shifted, _mm_set_epi32(0, 0, 0, 0xffff)))
            }
        }

        /// The mask shifted toward lane 0 by one lane, with lane 7 cleared: lane i then
        /// tells whether the lane after i is set.
        #[inline(always)]
        pub(super) fn lane_after(self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_srli_si128(self.0, 2) })
        }

        /// The or of all lanes, for a vector with at most one lane that is not zero.
        #[inline(always)]
        pub(super) fn or_reduce(self) -> u32 {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe {
                let halves = _mm_or_si128(self.0, _mm_unpackhi_epi64(self.0, self.0));
                let pairs = _mm_or_si128(halves, _mm_srli_epi64(halves, 32));
                let v = _mm_or_si128(pairs, _mm_srli_epi64(pairs, 16));
                (_mm_cvtsi128_si32(v) & 0xffff) as u32
            }
        }

        /// How many of the eight lanes are all ones.
        #[inline(always)]
        pub(super) fn count(self) -> usize {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe {
                let bytes = _mm_packs_epi16(self.0, _mm_setzero_si128());
                (_mm_movemask_epi8(bytes) as u8).count_ones() as usize
            }
        }

        /// Writes the first `LEN - 2` lanes, the probabilities, back to the CDF.
        #[inline(always)]
        pub(super) fn store_prefix<const LEN: usize>(self, cdf: &mut [u16; LEN]) {
            assert!((5..=9).contains(&LEN));
            cdf[..LEN - 2].copy_from_slice(&self.into_array()[..LEN - 2]);
        }

        #[inline(always)]
        pub(super) fn into_array(self) -> [u16; 8] {
            let mut lanes = [0u16; 8];
            // SAFETY: SSE2 is part of the x86-64 baseline; `lanes` has eight elements.
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), self.0) };
            lanes
        }
    }
}
