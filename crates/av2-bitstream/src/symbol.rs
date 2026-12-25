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
        self.window -= u64::from(current) << 48;
        let range = previous - current;
        let bits = range.leading_zeros() - 16;
        self.range = range << bits;
        self.consume(bits);
        if self.update_cdfs {
            adapt(cdf, symbol);
        }
        #[cfg(feature = "trace")]
        println!("S{n} {symbol} {}", std::panic::Location::caller());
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
