//! Adaptive binary range coder for the corrections. Added by AirOne.
//!
//! Part of DEFLATE recipe version 1: any change here changes the file format.
//!
//! A carry-propagating 32-bit range coder in the style of LZMA. Each context holds
//! a 16-bit probability that adapts quickly at first and slower later, because most
//! streams need only a few corrections. Leading and trailing zero bytes are implied.

const TOP: u32 = 1 << 24;
const SLOWEST_RATE: u16 = 30;

/// Probability of a `false` bit, learned from the bits seen so far.
#[derive(Debug, Clone, Copy)]
pub struct Context {
    probability: u16,
    seen: u16,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            probability: 1 << 15,
            seen: 0,
        }
    }
}

impl Context {
    /// Splits `range`; the lower part stands for `false`.
    fn bound(self, range: u32) -> u32 {
        (range >> 12) * u32::from(self.probability >> 4).clamp(1, 4095)
    }

    fn update(&mut self, bit: bool) {
        let rate = self.seen + 2;
        if bit {
            self.probability -= self.probability / rate;
        } else {
            self.probability += (u16::MAX - self.probability) / rate;
        }
        self.seen = (self.seen + 1).min(SLOWEST_RATE);
    }
}

#[derive(Debug)]
pub struct BoolWriter {
    low: u64,
    range: u32,
    cache: u8,
    pending: u64,
    output: Vec<u8>,
}

impl BoolWriter {
    pub fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            pending: 1,
            output: Vec::new(),
        }
    }

    pub fn put(&mut self, bit: bool, context: &mut Context) {
        let bound = context.bound(self.range);
        if bit {
            self.low += u64::from(bound);
            self.range -= bound;
        } else {
            self.range = bound;
        }
        context.update(bit);
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Writes `value` as that many `true` bits and one `false`, which is left out
    /// when `value` equals the number of contexts.
    pub fn put_unary(&mut self, value: usize, contexts: &mut [Context]) {
        for context in &mut contexts[..value] {
            self.put(true, context);
        }
        if value < contexts.len() {
            self.put(false, &mut contexts[value]);
        }
    }

    /// Writes the lowest `count` bits of `value`, highest first.
    pub fn put_bits(&mut self, value: u32, count: usize, contexts: &mut [Context]) {
        for i in (0..count).rev() {
            self.put((value >> i) & 1 != 0, &mut contexts[i]);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        // Any value in low..low+range works; take the one with most trailing zeros
        let last = self.low + u64::from(self.range) - 1;
        for zeros in (0..=32).rev() {
            let mask = (1u64 << zeros) - 1;
            let value = (self.low + mask) & !mask;
            if value <= last {
                self.low = value;
                break;
            }
        }
        for _ in 0..5 {
            self.shift_low();
        }
        self.output.remove(0); // always zero
        while self.output.last() == Some(&0) {
            self.output.pop();
        }
        self.output
    }

    fn shift_low(&mut self) {
        let carry = (self.low >> 32) as u8;
        if carry != 0 || self.low < 0xff00_0000 {
            self.output.push(self.cache.wrapping_add(carry));
            for _ in 1..self.pending {
                self.output.push(0xffu8.wrapping_add(carry));
            }
            self.pending = 0;
            self.cache = (self.low >> 24) as u8;
        }
        self.pending += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }
}

#[derive(Debug)]
pub struct BoolReader<'a> {
    input: &'a [u8],
    code: u32,
    range: u32,
}

impl<'a> BoolReader<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut reader = Self {
            input,
            code: 0,
            range: u32::MAX,
        };
        for _ in 0..4 {
            reader.shift_in();
        }
        reader
    }

    pub fn get(&mut self, context: &mut Context) -> bool {
        let bound = context.bound(self.range);
        let bit = self.code >= bound;
        if bit {
            self.code -= bound;
            self.range -= bound;
        } else {
            self.range = bound;
        }
        context.update(bit);
        while self.range < TOP {
            self.range <<= 8;
            self.shift_in();
        }
        bit
    }

    pub fn get_unary(&mut self, contexts: &mut [Context]) -> usize {
        for (i, context) in contexts.iter_mut().enumerate() {
            if !self.get(context) {
                return i;
            }
        }
        contexts.len()
    }

    pub fn get_bits(&mut self, count: usize, contexts: &mut [Context]) -> u32 {
        let mut value = 0;
        for i in (0..count).rev() {
            value = (value << 1) | u32::from(self.get(&mut contexts[i]));
        }
        value
    }

    fn shift_in(&mut self) {
        let byte = match self.input.split_first() {
            Some((&first, rest)) => {
                self.input = rest;
                first
            }
            None => 0,
        };
        self.code = (self.code << 8) | u32::from(byte);
    }
}

#[test]
fn bits_come_back_for_many_distributions() {
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    for percent in [0, 1, 10, 50, 90, 99, 100] {
        for length in [0usize, 1, 2, 7, 100, 50_000] {
            let bits: Vec<(bool, usize)> = (0..length)
                .map(|_| (next() % 100 < percent, (next() % 3) as usize))
                .collect();

            let mut writer = BoolWriter::new();
            let mut contexts = [Context::default(); 3];
            for &(bit, c) in &bits {
                writer.put(bit, &mut contexts[c]);
            }
            let data = writer.finish();

            let mut reader = BoolReader::new(&data);
            let mut contexts = [Context::default(); 3];
            for (i, &(bit, c)) in bits.iter().enumerate() {
                assert_eq!(bit, reader.get(&mut contexts[c]), "{percent}% bit {i}");
            }
        }
    }
}

/// These bytes are part of the file format.
#[test]
fn output_is_pinned() {
    let mut writer = BoolWriter::new();
    let mut unary = [Context::default(); 32];
    let mut bits = [Context::default(); 32];
    for value in [0u32, 1, 5, 100_000, u32::MAX, 3, 3, 3] {
        writer.put_unary((32 - value.leading_zeros()) as usize, &mut unary);
        writer.put_bits(value, 32, &mut bits);
    }
    let data = writer.finish();
    let mut reader = BoolReader::new(&data);
    let mut unary = [Context::default(); 32];
    let mut bits = [Context::default(); 32];
    for value in [0u32, 1, 5, 100_000, u32::MAX, 3, 3, 3] {
        assert_eq!(
            reader.get_unary(&mut unary),
            (32 - value.leading_zeros()) as usize
        );
        assert_eq!(reader.get_bits(32, &mut bits), value);
    }
    assert_eq!(data, PINNED);
}

#[cfg(test)]
const PINNED: &[u8] = &[
    0, 0, 0, 0, 95, 245, 137, 27, 214, 136, 41, 9, 147, 130, 205, 38, 17, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 237, 99, 24, 245, 13, 178, 203,
];
