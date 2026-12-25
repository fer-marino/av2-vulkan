use crate::{Error, Result};

/// MSB-first bit reader implementing the descriptors of section 4.11.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Position in bits from the start of the data.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    pub fn flag(&mut self) -> Result<bool> {
        let byte = *self.data.get(self.pos / 8).ok_or(Error::UnexpectedEnd)?;
        let bit = byte >> (7 - self.pos % 8) & 1;
        self.pos += 1;
        Ok(bit != 0)
    }

    /// f(n), n <= 32.
    pub fn f(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        if n as usize > self.remaining() {
            return Err(Error::UnexpectedEnd);
        }
        let mut v = 0u64;
        let mut left = n as usize;
        while left > 0 {
            let offset = self.pos % 8;
            let take = left.min(8 - offset);
            let byte = u64::from(self.data[self.pos / 8]);
            v = v << take | (byte >> (8 - offset - take) & ((1 << take) - 1));
            self.pos += take;
            left -= take;
        }
        Ok(v as u32)
    }

    pub fn uvlc(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros == 32 {
                return Err(Error::Invalid("uvlc with 32 or more leading zeros"));
            }
        }
        Ok(self.f(zeros)? + ((1 << zeros) - 1))
    }

    /// su(n), 1 <= n <= 31.
    pub fn su(&mut self, n: u32) -> Result<i32> {
        let v = self.f(n)? as i32;
        Ok(if v & 1 << (n - 1) != 0 { v - (1 << n) } else { v })
    }

    /// ns(n), n >= 1.
    pub fn ns(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n >= 1);
        let w = n.ilog2() + 1;
        let m = ((1u64 << w) - u64::from(n)) as u32;
        let v = self.f(w - 1)?;
        if v < m {
            return Ok(v);
        }
        Ok((v << 1) - m + self.f(1)?)
    }

    /// Truncated unary value in `0..=max`.
    pub fn tu(&mut self, max: u32) -> Result<u32> {
        let mut v = 0;
        while v < max && self.flag()? {
            v += 1;
        }
        Ok(v)
    }

    /// byte_alignment(): zeros up to the next byte boundary.
    pub fn byte_alignment(&mut self) -> Result<()> {
        while !self.position().is_multiple_of(8) {
            if self.flag()? {
                return Err(Error::Invalid("byte_alignment"));
            }
        }
        Ok(())
    }

    /// trailing_bits(): a one followed by zeros up to the end of the data.
    pub fn trailing_bits(&mut self) -> Result<()> {
        if !self.flag()? {
            return Err(Error::Invalid("missing trailing one bit"));
        }
        while self.remaining() > 0 {
            let n = self.remaining().min(32) as u32;
            if self.f(n)? != 0 {
                return Err(Error::Invalid("non-zero trailing bits"));
            }
        }
        Ok(())
    }
}

/// leb128(): returns the value and the number of bytes used.
pub(crate) fn leb128(data: &[u8]) -> Result<(u32, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data.get(i).ok_or(Error::UnexpectedEnd)?;
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            let value = u32::try_from(value).map_err(|_| Error::Invalid("leb128 above 32 bits"))?;
            return Ok((value, i + 1));
        }
    }
    Err(Error::Invalid("leb128 longer than 8 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ns5_matches_table_4_1() {
        // 00 01 10 110 111, padded.
        let mut r = BitReader::new(&[0b0001_1011, 0b0111_0000]);
        for expected in 0..5 {
            assert_eq!(r.ns(5).unwrap(), expected);
        }
    }

    #[test]
    fn descriptors() {
        let mut r = BitReader::new(&[0b1010_0110, 0b0100_1000]);
        assert_eq!([r.uvlc().unwrap(), r.uvlc().unwrap(), r.uvlc().unwrap()], [0, 1, 2]);
        assert_eq!(r.uvlc().unwrap(), 3);
        assert_eq!(BitReader::new(&[0b1010_0000]).su(3).unwrap(), -3);
        assert_eq!(BitReader::new(&[0xff; 5]).f(32).unwrap(), u32::MAX);
        assert_eq!(BitReader::new(&[1]).f(9), Err(Error::UnexpectedEnd));
        assert_eq!(leb128(&[0xe5, 0x8e, 0x26]).unwrap(), (624485, 3));
        assert!(leb128(&[0x80; 9]).is_err());
    }
}
