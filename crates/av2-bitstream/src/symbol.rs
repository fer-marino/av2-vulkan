//! The symbol decoder, section 8.2.
use crate::tables::lookup::{PARA_ADJUSTMENT_LIST, PROB_INC};
use crate::{Error, Result};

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
        if let Some(next) = self.data.get(self.loaded..self.loaded + 8) {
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

    /// read_symbol(). A CDF for N symbols has `LEN` = N + 1 entries.
    #[inline]
    #[cfg_attr(feature = "trace", track_caller)]
    pub fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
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
            adapt(cdf, symbol);
        }
        #[cfg(feature = "trace")]
        println!("S{n} {symbol} {}", std::panic::Location::caller());
        symbol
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
    /// on the symbol. The compiler turns the operations on eight lanes into single
    /// instructions.
    #[inline]
    fn symbol_in_lanes<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        type Lanes = [u16; 8];
        #[inline(always)]
        fn lanes(f: impl Fn(usize) -> u16) -> Lanes {
            let mut lanes = [0; 8];
            for i in 0..8 {
                lanes[i] = f(i);
            }
            lanes
        }
        let n = LEN - 1;
        let value = (self.window >> 48) as u16;
        let range = (self.range & 0xff00) as u16;
        // The first n - 1 lanes are probabilities. The others do not matter.
        let count = LEN.min(8);
        let mut p = [0u16; 8];
        p[..count].copy_from_slice(&cdf[..count]);
        let increments = &INCREMENTS[n - 2];
        let used = &USED[n - 1];
        let rest = lanes(|i| 32768u16.wrapping_sub(p[i]));
        // Where the range of each symbol starts, zero for the last one:
        // ((range >> 8) * scaled >> 7) << 3
        let scaled = lanes(|i| (((rest[i] >> 7) << 4) + increments[i]) << 1);
        let start = lanes(|i| ((u32::from(range) * u32::from(scaled[i])) >> 16) as u16);
        let start = lanes(|i| (start[i] << 3) & used[i]);
        // All bits are set for the symbol and those after it.
        let after = lanes(|i| if start[i] <= value { u16::MAX } else { 0 });
        let symbol = lanes(|i| !after[i] & 1).iter().sum::<u16>() as usize & 7;
        if self.update_cdfs {
            let uses = cdf[n];
            let interval = usize::from(uses > 15) + usize::from(uses > 31);
            let adjustment = PARA_ADJUSTMENT_LIST[usize::from(cdf[n - 1])][interval];
            let rate = (3 + interval as i32 + n.ilog2().min(2) as i32 + i32::from(adjustment)) & 15;
            let less = lanes(|i| p[i] >> rate);
            let more = lanes(|i| rest[i] >> rate);
            let change = lanes(|i| (more[i] & after[i]).wrapping_sub(less[i] & !after[i]));
            let p = lanes(|i| p[i].wrapping_add(change[i] & used[i]));
            cdf[..count].copy_from_slice(&p[..count]);
            cdf[n] = uses + u16::from(uses < 32);
        }
        let previous = if symbol > 0 { start[symbol - 1].into() } else { self.range };
        self.narrow(previous, start[symbol].into());
        symbol
    }

    #[inline]
    #[cfg_attr(feature = "trace", track_caller)]
    pub fn flag(&mut self, cdf: &mut [u16; 3]) -> bool {
        self.symbol(cdf) != 0
    }

    /// read_bool()
    #[inline]
    #[cfg_attr(feature = "trace", track_caller)]
    pub fn bit(&mut self) -> bool {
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

    /// read_literal()
    #[cfg_attr(feature = "trace", track_caller)]
    pub fn literal(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |v, _| v << 1 | u32::from(self.bit()))
    }

    /// The NS(n) descriptor.
    #[cfg_attr(feature = "trace", track_caller)]
    pub fn ns(&mut self, n: u32) -> u32 {
        let w = n.ilog2() + 1;
        let m = (1 << w) - n;
        let v = self.literal(w - 1);
        if v < m {
            v
        } else {
            (v << 1) - m + self.literal(1)
        }
    }

    /// exit_symbol(): checks that the tile did not end early.
    pub fn finish(&self) -> Result<()> {
        let used = self.loaded as i64 * 8 - i64::from(self.count);
        if used > self.data.len() as i64 * 8 + 14 {
            return Err(Error::UnexpectedEnd);
        }
        Ok(())
    }
}

fn adapt<const LEN: usize>(cdf: &mut [u16; LEN], symbol: usize) {
    let n = LEN - 1;
    let uses = cdf[n];
    let interval = usize::from(uses > 15) + usize::from(uses > 31);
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
