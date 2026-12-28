//! Byte layout of the match finder parameters. Added by AirOne.
//!
//! Part of DEFLATE recipe version 1: any change here changes the file format.
//! `varint` is unsigned LEB128.
//!
//! ```text
//! u8      bit 0 matches_to_start_detected, bit 1 very_far_matches_detected,
//!         bit 2 zlib_compatible, bits 3-4 strategy, bits 5-6 block type strategy
//! u8      window bits: 0 (no dictionary) or 9 to 15
//! varint  nice length
//! u8      add policy: 0 all, 1 first, 2 first and last, 3 first except 4k boundary,
//!         4 first with 32k boundary. 1 and 2 are followed by a varint limit
//! varint  max token count
//! varint  max distance of 3-byte matches
//! u8      matching: 0 greedy, 1 lazy. 1 is followed by varint good length, varint max lazy
//! varint  max chain, at most 4096
//! varint  min length
//! u8      hash: 0 none, 1 zlib, 2 miniz fast, 3 libdeflate, 4 libdeflate fast,
//!         5 zlib-ng, 6 random vector, 7 crc32c. 1 is followed by u8 mask bits, u8 shift
//! ```

use crate::{
    estimator::{
        add_policy_estimator::DictionaryAddPolicy,
        preflate_parameter_estimator::{
            BlockTypeStrategy, PreflateStrategy, TokenPredictorParameters,
        },
        preflate_parse_config::MatchingType,
    },
    hash_algorithm::HashAlgorithm,
    preflate_error::{ExitCode, Result, err_exit_code},
};

/// Longer searches are not worth the time; the limit also protects readers.
pub const MAX_CHAIN: u32 = 4096;

const STRATEGIES: [PreflateStrategy; 4] = [
    PreflateStrategy::Default,
    PreflateStrategy::RleOnly,
    PreflateStrategy::HuffOnly,
    PreflateStrategy::Store,
];

const BLOCK_TYPES: [BlockTypeStrategy; 4] = [
    BlockTypeStrategy::Dynamic,
    BlockTypeStrategy::Mixed,
    BlockTypeStrategy::Static,
    BlockTypeStrategy::Uncompressed,
];

pub fn write_params(p: &TokenPredictorParameters, out: &mut Vec<u8>) {
    let strategy = STRATEGIES.iter().position(|&s| s == p.strategy).unwrap() as u8;
    let block_type = BLOCK_TYPES
        .iter()
        .position(|&b| b == p.block_type_strategy)
        .unwrap() as u8;
    out.push(
        u8::from(p.matches_to_start_detected)
            | u8::from(p.very_far_matches_detected) << 1
            | u8::from(p.zlib_compatible) << 2
            | strategy << 3
            | block_type << 5,
    );
    out.push(p.window_bits as u8);
    write_varint(p.nice_length, out);
    match p.add_policy {
        DictionaryAddPolicy::AddAll => out.push(0),
        DictionaryAddPolicy::AddFirst(limit) => {
            out.push(1);
            write_varint(limit.into(), out);
        }
        DictionaryAddPolicy::AddFirstAndLast(limit) => {
            out.push(2);
            write_varint(limit.into(), out);
        }
        DictionaryAddPolicy::AddFirstExcept4kBoundary => out.push(3),
        DictionaryAddPolicy::AddFirstWith32KBoundary => out.push(4),
    }
    write_varint(p.max_token_count.into(), out);
    write_varint(p.max_dist_3_matches, out);
    match p.matching_type {
        MatchingType::Greedy => out.push(0),
        MatchingType::Lazy {
            good_length,
            max_lazy,
        } => {
            out.push(1);
            write_varint(good_length.into(), out);
            write_varint(max_lazy.into(), out);
        }
    }
    write_varint(p.max_chain, out);
    write_varint(p.min_len, out);
    match p.hash_algorithm {
        HashAlgorithm::None => out.push(0),
        HashAlgorithm::Zlib {
            hash_mask,
            hash_shift,
        } => out.extend_from_slice(&[1, hash_mask.trailing_ones() as u8, hash_shift as u8]),
        HashAlgorithm::MiniZFast => out.push(2),
        HashAlgorithm::Libdeflate4 => out.push(3),
        HashAlgorithm::Libdeflate4Fast => out.push(4),
        HashAlgorithm::ZlibNG => out.push(5),
        HashAlgorithm::RandomVector => out.push(6),
        HashAlgorithm::Crc32cHash => out.push(7),
    }
}

/// Reads the parameters from the front of `data` and returns the rest.
pub fn read_params(mut data: &[u8]) -> Result<(TokenPredictorParameters, &[u8])> {
    let d = &mut data;
    let flags = read_byte(d)?;
    let window_bits = u32::from(read_byte(d)?);
    if flags >= 0x80 || !matches!(window_bits, 0 | 9..=15) {
        return invalid();
    }
    let nice_length = read_varint(d)?;
    let add_policy = match read_byte(d)? {
        0 => DictionaryAddPolicy::AddAll,
        1 => DictionaryAddPolicy::AddFirst(read_u16(d)?),
        2 => DictionaryAddPolicy::AddFirstAndLast(read_u16(d)?),
        3 => DictionaryAddPolicy::AddFirstExcept4kBoundary,
        4 => DictionaryAddPolicy::AddFirstWith32KBoundary,
        _ => return invalid(),
    };
    let max_token_count = read_u16(d)?;
    let max_dist_3_matches = read_varint(d)?;
    let matching_type = match read_byte(d)? {
        0 => MatchingType::Greedy,
        1 => MatchingType::Lazy {
            good_length: read_u16(d)?,
            max_lazy: read_u16(d)?,
        },
        _ => return invalid(),
    };
    let max_chain = read_varint(d)?;
    if max_chain > MAX_CHAIN {
        return invalid();
    }
    let min_len = read_varint(d)?;
    let hash_algorithm = match read_byte(d)? {
        0 => HashAlgorithm::None,
        1 => {
            let mask_bits = read_byte(d)?;
            let hash_shift = u32::from(read_byte(d)?);
            if mask_bits > 16 || hash_shift > 15 {
                return invalid();
            }
            HashAlgorithm::Zlib {
                hash_mask: ((1u32 << mask_bits) - 1) as u16,
                hash_shift,
            }
        }
        2 => HashAlgorithm::MiniZFast,
        3 => HashAlgorithm::Libdeflate4,
        4 => HashAlgorithm::Libdeflate4Fast,
        5 => HashAlgorithm::ZlibNG,
        6 => HashAlgorithm::RandomVector,
        7 => HashAlgorithm::Crc32cHash,
        _ => return invalid(),
    };

    let params = TokenPredictorParameters {
        matches_to_start_detected: flags & 1 != 0,
        very_far_matches_detected: flags & 2 != 0,
        window_bits,
        strategy: STRATEGIES[usize::from(flags >> 3 & 3)],
        nice_length,
        add_policy,
        max_token_count,
        zlib_compatible: flags & 4 != 0,
        max_dist_3_matches,
        matching_type,
        max_chain,
        min_len,
        hash_algorithm,
        block_type_strategy: BLOCK_TYPES[usize::from(flags >> 5 & 3)],
    };
    Ok((params, data))
}

fn invalid<T>() -> Result<T> {
    err_exit_code(
        ExitCode::InvalidCompressedWrapper,
        "invalid match finder parameters",
    )
}

fn write_varint(mut value: u32, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_byte(data: &mut &[u8]) -> Result<u8> {
    match data.split_first() {
        Some((&first, rest)) => {
            *data = rest;
            Ok(first)
        }
        None => invalid(),
    }
}

fn read_varint(data: &mut &[u8]) -> Result<u32> {
    let mut value = 0u64;
    for shift in (0..35).step_by(7) {
        let byte = read_byte(data)?;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return u32::try_from(value).or_else(|_| invalid());
        }
    }
    invalid()
}

fn read_u16(data: &mut &[u8]) -> Result<u16> {
    u16::try_from(read_varint(data)?).or_else(|_| invalid())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> TokenPredictorParameters {
        TokenPredictorParameters {
            matches_to_start_detected: true,
            very_far_matches_detected: false,
            window_bits: 15,
            strategy: PreflateStrategy::Default,
            nice_length: 258,
            add_policy: DictionaryAddPolicy::AddAll,
            max_token_count: 32767,
            zlib_compatible: true,
            max_dist_3_matches: 4096,
            matching_type: MatchingType::Greedy,
            max_chain: MAX_CHAIN,
            min_len: 3,
            hash_algorithm: HashAlgorithm::None,
            block_type_strategy: BlockTypeStrategy::Dynamic,
        }
    }

    #[track_caller]
    fn check(params: TokenPredictorParameters) {
        let mut data = Vec::new();
        write_params(&params, &mut data);
        for end in 0..data.len() {
            assert!(read_params(&data[..end]).is_err());
        }
        data.push(77);
        assert_eq!(read_params(&data).unwrap(), (params, &[77u8][..]));
    }

    #[test]
    fn every_variant_comes_back() {
        for strategy in STRATEGIES {
            for block_type_strategy in BLOCK_TYPES {
                check(TokenPredictorParameters {
                    strategy,
                    block_type_strategy,
                    ..sample()
                });
            }
        }
        for add_policy in [
            DictionaryAddPolicy::AddAll,
            DictionaryAddPolicy::AddFirst(u16::MAX),
            DictionaryAddPolicy::AddFirstAndLast(6),
            DictionaryAddPolicy::AddFirstExcept4kBoundary,
            DictionaryAddPolicy::AddFirstWith32KBoundary,
        ] {
            check(TokenPredictorParameters {
                add_policy,
                ..sample()
            });
        }
        for hash_algorithm in [
            HashAlgorithm::Zlib {
                hash_mask: 0xffff,
                hash_shift: 6,
            },
            HashAlgorithm::Zlib {
                hash_mask: 0xff,
                hash_shift: 3,
            },
            HashAlgorithm::MiniZFast,
            HashAlgorithm::Libdeflate4,
            HashAlgorithm::Libdeflate4Fast,
            HashAlgorithm::ZlibNG,
            HashAlgorithm::RandomVector,
            HashAlgorithm::Crc32cHash,
        ] {
            check(TokenPredictorParameters {
                hash_algorithm,
                ..sample()
            });
        }
        check(TokenPredictorParameters {
            matching_type: MatchingType::Lazy {
                good_length: 32,
                max_lazy: u16::MAX,
            },
            very_far_matches_detected: true,
            matches_to_start_detected: false,
            zlib_compatible: false,
            nice_length: u32::MAX,
            max_dist_3_matches: u32::MAX,
            ..sample()
        });
    }

    #[test]
    fn values_out_of_range_are_rejected() {
        for params in [
            TokenPredictorParameters {
                max_chain: MAX_CHAIN + 1,
                ..sample()
            },
            TokenPredictorParameters {
                window_bits: 16,
                ..sample()
            },
            TokenPredictorParameters {
                window_bits: 8,
                ..sample()
            },
        ] {
            let mut data = Vec::new();
            write_params(&params, &mut data);
            assert!(read_params(&data).is_err());
        }
    }
}
