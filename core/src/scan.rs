//! Finds places that look like DEFLATE or JPEG data. What is found here still has
//! to be proven by decoding it.

use std::ops::Range;

use crate::recipe::MEMORY_UNIT;

/// Real files stay far below these.
const LONGEST_NAME: usize = 1 << 12;
const MOST_CHUNKS: usize = 10_000;

/// The first bytes of a file decide whether AIR2 handles it.
pub fn is_supported(start: &[u8]) -> bool {
    start.starts_with(b"PK\x03\x04")
        || start.starts_with(b"\x1f\x8b\x08")
        || start.starts_with(b"\xff\xd8\xff")
        || is_pdf(start)
}

/// PDF readers accept up to 1024 bytes before the header.
pub fn is_pdf(data: &[u8]) -> bool {
    data[..data.len().min(1024 + 5)]
        .windows(5)
        .any(|w| w == b"%PDF-")
}

#[derive(Debug)]
pub struct Candidate {
    /// Where the bytes that identify it start.
    pub header: usize,
    pub kind: Kind,
}

#[derive(Debug)]
pub enum Kind {
    /// DEFLATE data from this position on.
    Deflate { start: usize, zlib: bool, xml: bool },
    /// The data ranges of all consecutive IDAT chunks.
    Png(Vec<Range<usize>>),
    Jpeg {
        range: Range<usize>,
        memory_units: u64,
    },
    /// An image that goes on after the end of `data`.
    Unfinished,
}

/// Returns the next candidate in `data` that starts at or after `from`.
///
/// Bytes that are read without finding a usable image or name are taken from `waste`,
/// because the search goes on right behind the header and may read them again. When
/// nothing is left of it, the search ends.
pub fn next(data: &[u8], from: usize, pdf: bool, waste: &mut usize) -> Option<Candidate> {
    for header in from..data.len() {
        let d = &data[header..];
        let mut read = 0;
        let kind = match d[0] {
            b'P' => zip_member(d),
            0x1f => gzip_member(d, &mut read),
            b's' if pdf => pdf_stream(d),
            0xff => jpeg(d, &mut read),
            0x89 => png(d, &mut read),
            _ => None,
        };
        if matches!(kind, None | Some(Kind::Unfinished)) {
            *waste = waste.saturating_sub(read);
        }
        if let Some(kind) = kind {
            return Some(Candidate {
                header,
                kind: kind.shifted(header),
            });
        }
        if *waste == 0 {
            break;
        }
    }
    None
}

impl Kind {
    fn shifted(self, by: usize) -> Self {
        match self {
            Kind::Deflate { start, zlib, xml } => Kind::Deflate {
                start: start + by,
                zlib,
                xml,
            },
            Kind::Png(chunks) => {
                Kind::Png(chunks.iter().map(|c| c.start + by..c.end + by).collect())
            }
            Kind::Jpeg {
                range,
                memory_units,
            } => Kind::Jpeg {
                range: range.start + by..range.end + by,
                memory_units,
            },
            Kind::Unfinished => Kind::Unfinished,
        }
    }
}

fn zip_member(d: &[u8]) -> Option<Kind> {
    if !d.starts_with(b"PK\x03\x04") || d.len() < 30 {
        return None;
    }
    let encrypted = d[6] & 1 != 0;
    let method = u16::from_le_bytes([d[8], d[9]]);
    if encrypted || method != 8 {
        return None;
    }
    let name_len = usize::from(u16::from_le_bytes([d[26], d[27]]));
    let extra_len = usize::from(u16::from_le_bytes([d[28], d[29]]));
    let start = 30 + name_len + extra_len;
    if start >= d.len() {
        return None;
    }
    let name = &d[30..30 + name_len];
    Some(Kind::Deflate {
        start,
        zlib: false,
        xml: name.ends_with(b".xml") || name.ends_with(b".rels"),
    })
}

fn gzip_member(d: &[u8], read: &mut usize) -> Option<Kind> {
    if !d.starts_with(b"\x1f\x8b\x08") || d.len() < 10 || d[3] & 0xe0 != 0 {
        return None;
    }
    let flags = d[3];
    let mut start = 10;
    if flags & 4 != 0 {
        start += 2 + usize::from(u16::from_le_bytes([*d.get(10)?, *d.get(11)?]));
    }
    for flag in [8, 16] {
        if flags & flag != 0 {
            let rest = d.get(start..)?;
            let name = &rest[..rest.len().min(LONGEST_NAME)];
            *read += name.len();
            start += name.iter().position(|&b| b == 0)? + 1;
        }
    }
    if flags & 2 != 0 {
        start += 2;
    }
    (start < d.len()).then_some(Kind::Deflate {
        start,
        zlib: false,
        xml: false,
    })
}

fn pdf_stream(d: &[u8]) -> Option<Kind> {
    let after = d.strip_prefix(b"stream")?;
    let after = after.strip_prefix(b"\r").unwrap_or(after);
    let after = after.strip_prefix(b"\n").unwrap_or(after);
    let (cmf, flg) = (*after.first()?, *after.get(1)?);
    let is_zlib = cmf & 15 == 8
        && cmf >> 4 <= 7
        && (u16::from(cmf) * 256 + u16::from(flg)) % 31 == 0
        && flg & 32 == 0;
    is_zlib.then_some(Kind::Deflate {
        start: d.len() - after.len() + 2,
        zlib: true,
        xml: false,
    })
}

fn png(d: &[u8], read: &mut usize) -> Option<Kind> {
    if !d.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut chunks = Vec::new();
    let mut at = 8;
    for _ in 0..MOST_CHUNKS {
        *read += 8;
        let Some(head) = d.get(at..at + 8) else {
            return Some(Kind::Unfinished);
        };
        let len = u32::from_be_bytes(head[..4].try_into().unwrap()) as usize;
        let is_data = &head[4..] == b"IDAT";
        if !is_data && !chunks.is_empty() {
            return Some(Kind::Png(chunks));
        }
        if &head[4..] == b"IEND" || !head[4..].iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        let Some(chunk) = d.get(at + 4..at.saturating_add(len).saturating_add(12)) else {
            return Some(Kind::Unfinished);
        };
        if is_data {
            let (body, crc) = chunk.split_at(len + 4);
            *read += body.len();
            if crc32fast::hash(body).to_be_bytes() != crc {
                return None;
            }
            chunks.push(at + 8..at + 8 + len);
        }
        at += len + 12;
    }
    None
}

fn jpeg(d: &[u8], read: &mut usize) -> Option<Kind> {
    if !d.starts_with(b"\xff\xd8\xff") {
        return None;
    }
    let mut memory = None;
    let mut at = 2;
    for _ in 0..MOST_CHUNKS {
        *read += 4;
        let Some(&[0xff, marker]) = d.get(at..at + 2) else {
            return (at + 2 > d.len()).then_some(Kind::Unfinished);
        };
        match marker {
            0xff => at += 1,
            0xd9 => {
                return Some(Kind::Jpeg {
                    range: 0..at + 2,
                    memory_units: memory?,
                });
            }
            0x01 | 0xd0..=0xd7 => at += 2,
            0x00 | 0xd8 => return None,
            _ => {
                let Some(len) = d.get(at + 2..at + 4) else {
                    return Some(Kind::Unfinished);
                };
                let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
                let Some(segment) = d.get(at + 4..at + 2 + len.max(2)) else {
                    return Some(Kind::Unfinished);
                };
                if matches!(marker, 0xc0..=0xc2) {
                    memory = Some(jpeg_memory(segment, marker == 0xc2)?);
                }
                at += 2 + len;
                if marker == 0xda {
                    // Entropy-coded data ends at the next real marker
                    let rest = &d[at.min(d.len())..];
                    let end = rest
                        .windows(2)
                        .position(|w| w[0] == 0xff && w[1] != 0 && !(0xd0..=0xd7).contains(&w[1]));
                    *read += end.unwrap_or(rest.len());
                    match end {
                        Some(end) => at += end,
                        None => return Some(Kind::Unfinished),
                    }
                }
            }
        }
    }
    None
}

/// Coefficient memory that Lepton needs for a frame, in units.
fn jpeg_memory(frame: &[u8], progressive: bool) -> Option<u64> {
    let height = u64::from(u16::from_be_bytes([*frame.get(1)?, *frame.get(2)?]));
    let width = u64::from(u16::from_be_bytes([*frame.get(3)?, *frame.get(4)?]));
    let count = usize::from(*frame.get(5)?);
    let components = frame.get(6..6 + 3 * count)?;
    let sampling = || {
        components
            .chunks(3)
            .map(|c| (u64::from(c[1] >> 4), u64::from(c[1] & 15)))
    };
    let max_h = sampling().map(|s| s.0).max()?.max(1);
    let max_v = sampling().map(|s| s.1).max()?.max(1);
    let units = width.div_ceil(8 * max_h) * height.div_ceil(8 * max_v);
    let blocks: u64 = units * sampling().map(|s| s.0 * s.1).sum::<u64>();
    let copies = if progressive { 2 } else { 1 };
    Some((blocks * 64 * 2 * copies).div_ceil(MEMORY_UNIT).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_types_are_recognised_by_content() {
        assert!(is_supported(b"PK\x03\x04rest"));
        assert!(is_supported(b"\x1f\x8b\x08\0"));
        assert!(is_supported(b"\xff\xd8\xff\xe0"));
        assert!(is_supported(b"%PDF-1.7"));
        assert!(is_supported(&[&[b' '; 1024][..], b"%PDF-"].concat()));
        assert!(!is_supported(&[&[b' '; 1025][..], b"%PDF-"].concat()));
        for other in [&b""[..], b"P", b"text", b"\x89PNG\r\n\x1a\n", b"PK\x05\x06"] {
            assert!(!is_supported(other));
        }
    }

    #[test]
    fn cut_off_input_never_panics() {
        let zip = [&b"PK\x03\x04\0\0\0\0\x08\0"[..], &[0xff; 40]].concat();
        let gzip = [&b"\x1f\x8b\x08\x1f"[..], &[0xff; 40]].concat();
        let jpeg = b"\xff\xd8\xff\xc0\0\x0b\x08\0\x10\0\x10\x01\x01\x11\0\xff\xda\0\x02ab\xff\xd9";
        let png = b"\x89PNG\r\n\x1a\n\xff\xff\xff\xffIDATabcd";
        let pdf = b"stream\r\nx\x9cabc";
        for data in [&zip[..], &gzip, jpeg, png, pdf] {
            for end in 0..=data.len() {
                next(&data[..end], 0, true, &mut 1000);
            }
        }
    }
}
