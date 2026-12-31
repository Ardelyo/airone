//! Unsigned LEB128 in its shortest form.

use crate::{Result, damaged};

pub fn put(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Reads a number from the front of `data`.
pub fn get(data: &mut &[u8]) -> Result<u64> {
    let mut value = 0u64;
    for i in 0..10 {
        let byte = get_byte(data)?;
        let bits = u64::from(byte & 0x7f);
        if (i == 9 && byte > 1) || (i > 0 && byte == 0) {
            break;
        }
        value |= bits << (7 * i);
        if byte < 0x80 {
            return Ok(value);
        }
    }
    damaged("invalid number")
}

/// Writes a number that may be negative: 0, -1, 1, -2, ... become 0, 1, 2, 3, ...
pub fn put_signed(out: &mut Vec<u8>, value: i64) {
    put(out, (value << 1 ^ value >> 63) as u64);
}

pub fn get_signed(data: &mut &[u8]) -> Result<i64> {
    let value = get(data)?;
    Ok((value >> 1) as i64 ^ -((value & 1) as i64))
}

/// Like `get`, for lengths of things that are held in memory.
pub fn get_len(data: &mut &[u8]) -> Result<usize> {
    match usize::try_from(get(data)?) {
        Ok(len) if len <= crate::limits::BUILT => Ok(len),
        _ => damaged("length out of range"),
    }
}

pub fn get_byte(data: &mut &[u8]) -> Result<u8> {
    match data.split_first() {
        Some((&first, rest)) => {
            *data = rest;
            Ok(first)
        }
        None => damaged("unexpected end of a list"),
    }
}

#[test]
fn numbers_come_back_and_long_forms_are_rejected() {
    for value in [0, 1, 127, 128, 16383, 16384, u64::MAX - 1, u64::MAX] {
        let mut data = Vec::new();
        put(&mut data, value);
        assert_eq!(get(&mut &data[..]).unwrap(), value);
        assert!(get(&mut &data[..data.len() - 1]).is_err());
    }
    for value in [0, 1, -1, 63, -64, i64::MAX, i64::MIN] {
        let mut data = Vec::new();
        put_signed(&mut data, value);
        assert_eq!(get_signed(&mut &data[..]).unwrap(), value);
    }
    let mut data = Vec::new();
    [0, -1, 1, -2]
        .iter()
        .for_each(|&v| put_signed(&mut data, v));
    assert_eq!(data, [0, 1, 2, 3]);
    for bad in [&[0x80, 0][..], &[0xff; 10], &[0xff; 11], &[]] {
        assert!(get(&mut &bad[..]).is_err());
    }
}
