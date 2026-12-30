//! The counterpart of the symbol decoder.
use crate::symbol::{Symbols, adapt_cdf};
use crate::tables::lookup::PROB_INC;
use crate::{Error, Result};

/// Arithmetic encoder for one tile.
///
/// The decoder keeps the difference between the code and the start of the current range,
/// with inverted bits. This has the bits as they are in the stream, so ranges are in the
/// opposite order: symbol 0 is at the start.
pub(crate) struct SymbolEncoder {
    data: Vec<u8>,
    /// The start of the range. Has `count` bits after `data`, and perhaps a carry above them.
    low: u64,
    count: u32,
    range: u32,
    update_cdfs: bool,
}

impl SymbolEncoder {
    pub fn new(update_cdfs: bool) -> Self {
        Self { data: Vec::new(), low: 0, count: 15, range: 1 << 15, update_cdfs }
    }

    pub fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN], symbol: usize) {
        let n = LEN - 1;
        assert!(symbol < n, "symbol {symbol} out of range for {n} symbols");
        // Where the decoder's range of a symbol starts.
        let start = |symbol: usize| {
            let f = if symbol == n - 1 { 0 } else { 32768 - u32::from(cdf[symbol]) };
            let p = ((f >> 7) << 4) + u32::from(PROB_INC[n - 2][symbol]);
            (((self.range >> 8) * p) >> 7) << 3
        };
        let previous = if symbol > 0 { start(symbol - 1) } else { self.range };
        let range = previous - start(symbol);
        self.low += u64::from(self.range - previous);
        let bits = range.leading_zeros() - 16;
        self.range = range << bits;
        self.shift(bits);
        if self.update_cdfs {
            adapt_cdf(cdf, symbol);
        }
    }

    pub fn bit(&mut self, bit: bool) {
        if bit {
            self.low += u64::from(self.range >> 1);
        }
        self.shift(1);
    }

    fn shift(&mut self, bits: u32) {
        self.low <<= bits;
        self.count += bits;
        if self.count >= 48 {
            self.flush(4);
        }
    }

    /// Moves the first bytes of `low` to the data.
    fn flush(&mut self, bytes: u32) {
        let rest = self.count - 8 * bytes;
        let value = self.low >> rest;
        if value >> (8 * bytes) != 0 {
            // The first byte cannot overflow, because the code is less than one.
            for byte in self.data.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
        }
        self.data.extend_from_slice(&(value as u32).to_be_bytes()[4 - bytes as usize..]);
        self.low &= (1 << rest) - 1;
        self.count = rest;
    }

    /// Ends the tile. Its last one bit marks the end, as exit_symbol() expects.
    pub fn finish(mut self) -> Vec<u8> {
        const REST: u32 = 14;
        // All values with this start are in the range, which is at least 1 << 15 long.
        self.low = (self.low + (1 << REST) - 1) >> REST | 1;
        self.count -= REST;
        let padding = self.count.wrapping_neg() % 8;
        self.low <<= padding;
        self.count += padding;
        while self.count > 0 {
            self.flush((self.count / 8).min(4));
        }
        self.data
    }
}

/// Encodes symbols that are known in advance. The parser of the tile data finds out which CDF
/// each of them needs.
pub(crate) struct Replay<'a> {
    values: std::slice::Iter<'a, u8>,
    encoder: SymbolEncoder,
    has_ended: bool,
}

impl<'a> Replay<'a> {
    /// `values` has one entry for each symbol and each bit of a literal.
    pub fn new(values: &'a [u8], update_cdfs: bool) -> Self {
        let encoder = SymbolEncoder::new(update_cdfs);
        Self { values: values.iter(), encoder, has_ended: false }
    }

    fn next(&mut self) -> u8 {
        self.values.next().copied().unwrap_or_else(|| {
            self.has_ended = true;
            0
        })
    }

    pub fn into_data(self) -> Vec<u8> {
        self.encoder.finish()
    }
}

impl Symbols for Replay<'_> {
    fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        let symbol = usize::from(self.next()).min(LEN - 2);
        self.encoder.symbol(cdf, symbol);
        symbol
    }

    fn bit(&mut self) -> bool {
        let bit = self.next() != 0;
        self.encoder.bit(bit);
        bit
    }

    fn finish(&self) -> Result<()> {
        if self.has_ended || !self.values.as_slice().is_empty() {
            return Err(Error::Invalid("symbols for another syntax"));
        }
        Ok(())
    }
}

/// Passes symbols on and keeps a list for [`Replay`].
#[cfg(test)]
pub(crate) struct Recorder<S> {
    pub symbols: S,
    pub values: Vec<u8>,
}

#[cfg(test)]
impl<S: Symbols> Symbols for Recorder<S> {
    fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        let symbol = self.symbols.symbol(cdf);
        self.values.push(symbol as u8);
        symbol
    }

    fn bit(&mut self) -> bool {
        let bit = self.symbols.bit();
        self.values.push(bit.into());
        bit
    }

    fn finish(&self) -> Result<()> {
        self.symbols.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::SymbolDecoder;

    #[test]
    fn encoder_handles_trailing_ones() {
        // 8 zeros then two 1s on LEN=3 cdfs, like the chroma skip flags of a flat tile.
        let mut encoder = SymbolEncoder::new(true);
        let mut c = [23062u16, 62, 0];
        for _ in 0..8 {
            encoder.symbol(&mut c, 0);
        }
        encoder.symbol(&mut c, 1);
        encoder.symbol(&mut c, 1);
        let data = encoder.finish();
        let mut decoder = SymbolDecoder::new(&data, true);
        let mut d = [23062u16, 62, 0];
        let mut vals = Vec::new();
        for _ in 0..8 {
            vals.push(decoder.symbol(&mut d));
        }
        vals.push(decoder.symbol(&mut d));
        vals.push(decoder.symbol(&mut d));
        assert_eq!(vals, vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1], "got {vals:?}");
        decoder.finish().unwrap();
    }

    #[test]
    fn encoder_handles_symbol_7_with_literal() {
        let mut encoder = SymbolEncoder::new(true);
        let mut c = [576u16, 1953, 8086, 14995, 20006, 24682, 25870, 62, 0];
        encoder.symbol(&mut c, 7);
        encoder.bit(true); // literal(2, 3): bits 1,1
        encoder.bit(true);
        let data = encoder.finish();
        let mut decoder = SymbolDecoder::new(&data, true);
        let mut d = [576u16, 1953, 8086, 14995, 20006, 24682, 25870, 62, 0];
        assert_eq!(decoder.symbol(&mut d), 7);
        assert_eq!(decoder.literal(2), 3);
        decoder.finish().unwrap();
    }

    #[test]
    fn decoder_reads_what_the_encoder_writes_with_exact_cdf_values() {
        // The first five symbols of a real tile, with their CDFs' first entries as seen live.
        let mut encoder = SymbolEncoder::new(true);
        let mut c3a = [20492u16, 16, 0];
        let mut c5a = [28863u16, 31022, 31724, 93, 0];
        let mut c9a = [15175u16, 20075, 21728, 24098, 26405, 27655, 28860, 5, 0];
        let mut c9b = [9363u16, 20957, 22865, 24753, 26411, 27983, 30428, 31, 0];
        let mut c3b = [23062u16, 62, 0];
        encoder.symbol(&mut c3a, 0);
        encoder.symbol(&mut c5a, 0);
        encoder.symbol(&mut c9a, 0);
        encoder.symbol(&mut c9b, 0);
        encoder.symbol(&mut c3b, 0);
        let mut c9e = [634u16, 1777, 3873, 6293, 12653, 23825, 24712, 57, 0]; // eob_pt_1024-like
        encoder.symbol(&mut c9e, 2);
        let data = encoder.finish();
        let mut decoder = SymbolDecoder::new(&data, true);
        let mut d3a = [20492u16, 16, 0];
        let mut d5a = [28863u16, 31022, 31724, 93, 0];
        let mut d9a = [15175u16, 20075, 21728, 24098, 26405, 27655, 28860, 5, 0];
        let mut d9b = [9363u16, 20957, 22865, 24753, 26411, 27983, 30428, 31, 0];
        let mut d3b = [23062u16, 62, 0];
        let mut d9e = [634u16, 1777, 3873, 6293, 12653, 23825, 24712, 57, 0];
        assert_eq!(decoder.symbol(&mut d3a), 0, "call 1");
        assert_eq!(decoder.symbol(&mut d5a), 0, "call 2");
        assert_eq!(decoder.symbol(&mut d9a), 0, "call 3");
        assert_eq!(decoder.symbol(&mut d9b), 0, "call 4");
        assert_eq!(decoder.symbol(&mut d3b), 0, "call 5");
        assert_eq!(decoder.symbol(&mut d9e), 2, "call 6 (eob)");
        decoder.finish().unwrap();
    }

    #[test]
    fn decoder_reads_what_the_encoder_writes_with_real_cdfs() {
        use crate::{ChromaFormat, SequenceHeader};
        let seq = SequenceHeader::simple((64, 64), 8, ChromaFormat::Yuv420);
        let mut cdfs = crate::Cdfs::new(&seq, 100);
        let values = [0usize, 0, 0, 0, 0];
        let mut encoder = SymbolEncoder::new(true);
        // Mimic the parser's first calls: partition flag, y_mode set/index, uv_mode, txb_skip.
        encoder.symbol(&mut cdfs.modes.do_split[0][0], 0);
        encoder.symbol(&mut cdfs.modes.y_mode_set, 0);
        encoder.symbol(&mut cdfs.modes.y_mode_index[0], 0);
        encoder.symbol(&mut cdfs.modes.uv_mode_cfl_not_allowed[0], 0);
        encoder.symbol(&mut cdfs.coefs.txb_skip[0][4][0], 0);
        let data = encoder.finish();
        let mut decoder = SymbolDecoder::new(&data, true);
        let mut cdfs2 = crate::Cdfs::new(&seq, 100);
        let got = [
            decoder.symbol(&mut cdfs2.modes.do_split[0][0]),
            decoder.symbol(&mut cdfs2.modes.y_mode_set),
            decoder.symbol(&mut cdfs2.modes.y_mode_index[0]),
            decoder.symbol(&mut cdfs2.modes.uv_mode_cfl_not_allowed[0]),
            decoder.symbol(&mut cdfs2.coefs.txb_skip[0][4][0]),
        ];
        assert_eq!(got, values);
        decoder.finish().unwrap();
    }

    #[test]
    fn decoder_reads_what_the_encoder_writes_realistic_cdfs() {
        use crate::{ChromaFormat, SequenceHeader};
        let seq = SequenceHeader::simple((64, 64), 8, ChromaFormat::Yuv420);
        let mut state = 7u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) % n
        };
        let n = 2000;
        // Mimic a tile: each call uses a different cdf field (rotating), realistic values.
        let mut encoder = SymbolEncoder::new(true);
        let mut cdfs = crate::Cdfs::new(&seq, 100);
        let mut values = Vec::new();
        for i in 0..n {
            let (v, max) = match i % 4 {
                0 => (random(2), 1usize),
                1 => (random(4), 3),
                2 => (random(8), 7),
                _ => (random(2), 1),
            };
            let _ = max;
            values.push(v as usize);
            match i % 4 {
                0 => encoder.symbol(&mut cdfs.modes.do_split[0][0], v as usize),
                1 => encoder.symbol(&mut cdfs.modes.y_mode_set, v as usize),
                2 => encoder.symbol(&mut cdfs.coefs.eob_pt_1024[0], v as usize),
                _ => encoder.symbol(&mut cdfs.coefs.txb_skip[0][4][0], v as usize),
            }
        }
        let data = encoder.finish();
        let mut decoder = SymbolDecoder::new(&data, true);
        let mut cdfs2 = crate::Cdfs::new(&seq, 100);
        for (i, &expected) in values.iter().enumerate() {
            let actual = match i % 4 {
                0 => decoder.symbol(&mut cdfs2.modes.do_split[0][0]),
                1 => decoder.symbol(&mut cdfs2.modes.y_mode_set),
                2 => decoder.symbol(&mut cdfs2.coefs.eob_pt_1024[0]),
                _ => decoder.symbol(&mut cdfs2.coefs.txb_skip[0][4][0]),
            };
            assert_eq!(actual, expected, "call {i}");
        }
        decoder.finish().unwrap();
    }

    #[test]
    fn decoder_reads_what_the_encoder_writes() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) % n
        };
        for length in [0, 1, 2, 3, 10, 100, 10000] {
            // Mostly zeros, so that the ranges get small and long, with many carries.
            let values: Vec<(u32, u32)> = (0..length)
                .map(|_| (random(3), if random(4) > 0 { 0 } else { random(8) }))
                .collect();
            let start = ([16384, 0, 0], [4096, 8192, 12288, 16384, 20480, 24576, 28672, 0, 0]);
            let mut encoder = SymbolEncoder::new(true);
            let (mut two, mut eight) = start;
            for &(kind, value) in &values {
                match kind {
                    0 => encoder.bit(value > 0),
                    1 => encoder.symbol(&mut two, usize::from(value > 0)),
                    _ => encoder.symbol(&mut eight, value as usize),
                }
            }
            let data = encoder.finish();
            let mut decoder = SymbolDecoder::new(&data, true);
            let (mut two, mut eight) = start;
            for &(kind, value) in &values {
                let (actual, expected) = match kind {
                    0 => (decoder.bit().into(), usize::from(value > 0)),
                    1 => (decoder.symbol(&mut two), usize::from(value > 0)),
                    _ => (decoder.symbol(&mut eight), value as usize),
                };
                assert_eq!(actual, expected);
            }
            decoder.finish().unwrap();
        }
    }
}
