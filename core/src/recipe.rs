//! The list of operations that rebuilds the original bytes of a group.

use crate::{
    Result, damaged, limits,
    varint::{get, get_byte, get_len, get_signed, put, put_signed},
};

pub const LANES: usize = 8;
pub const JPEG_LANE: u8 = 6;
pub const CORRECTION_LANE: u8 = 7;
/// Coefficient memory of a JPEG is counted in these units.
pub const MEMORY_UNIT: u64 = 1 << 16;

const RAW: u8 = 1;
const DEFLATE: u8 = 2;
const PNG: u8 = 3;
const JPEG: u8 = 4;
const COPY: u8 = 5;
const ADD: u8 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Raw {
        lane: u8,
        len: usize,
    },
    Deflate(Deflate),
    Png {
        zlib_header: [u8; 2],
        chunks: Vec<usize>,
        stream: Deflate,
    },
    Jpeg {
        lepton_len: usize,
        output_len: usize,
        memory_units: usize,
    },
    /// Bytes of the base file. Only in patches, and only at the top level.
    Copy {
        from: u64,
        len: u64,
    },
    /// Bytes of a lane, each plus one of the window, modulo 256. Only in patches.
    Add {
        lane: u8,
        from: usize,
        len: usize,
    },
}

/// What the groups of a patch can refer to.
#[derive(Debug, Clone, Copy)]
pub struct Reference {
    /// Size of the base file.
    pub base: u64,
    /// Size of the window of this group.
    pub window: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deflate {
    pub adler: bool,
    pub part: Part,
    pub content_len: usize,
    pub correction_len: usize,
    /// Length of the DEFLATE data without Adler-32.
    pub stream_len: usize,
    pub content: Content,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    Lane(u8),
    Nested(Vec<Op>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Whole = 0,
    First = 1,
    Middle = 2,
    Last = 3,
}

impl Part {
    /// This part needs the state that the previous group left.
    pub fn continues(self) -> bool {
        matches!(self, Part::Middle | Part::Last)
    }
}

impl Op {
    pub fn output_len(&self) -> u64 {
        let len = match self {
            Op::Raw { len, .. } | Op::Add { len, .. } => *len,
            Op::Deflate(d) => d.stream_len + if d.adler { 4 } else { 0 },
            Op::Png { chunks, .. } => chunks.iter().map(|len| len + 12).sum(),
            Op::Jpeg { output_len, .. } => *output_len,
            Op::Copy { len, .. } => return *len,
        };
        len as u64
    }

    /// The part of a long stream that this operation holds.
    pub fn long_part(&self) -> Option<Part> {
        match self {
            Op::Deflate(d) if d.part != Part::Whole => Some(d.part),
            _ => None,
        }
    }
}

pub fn encode(ops: &[Op]) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut copied_to, mut added_to) = (0, 0);
    for op in ops {
        encode_op(&mut out, op, &mut added_to);
        if let Op::Copy { from, len } = *op {
            put_signed(&mut out, from.wrapping_sub(copied_to) as i64);
            put(&mut out, len);
            copied_to = from.wrapping_add(len);
        }
    }
    out
}

/// `added_to` is where the last ADD ended.
fn encode_op(out: &mut Vec<u8>, op: &Op, added_to: &mut usize) {
    match op {
        Op::Raw { lane, len } => {
            out.extend_from_slice(&[RAW, *lane]);
            put(out, *len as u64);
        }
        Op::Deflate(d) => {
            out.push(DEFLATE);
            encode_deflate(out, d, added_to);
        }
        Op::Png {
            zlib_header,
            chunks,
            stream,
        } => {
            out.push(PNG);
            out.extend_from_slice(zlib_header);
            put(out, chunks.len() as u64);
            chunks.iter().for_each(|&len| put(out, len as u64));
            encode_deflate(out, stream, added_to);
        }
        Op::Jpeg {
            lepton_len,
            output_len,
            memory_units,
        } => {
            out.push(JPEG);
            put(out, *lepton_len as u64);
            put(out, *output_len as u64);
            put(out, *memory_units as u64);
        }
        Op::Add { lane, from, len } => {
            out.extend_from_slice(&[ADD, *lane]);
            put_signed(out, *from as i64 - *added_to as i64);
            put(out, *len as u64);
            *added_to = from.wrapping_add(*len);
        }
        // Its numbers depend on the copy before
        Op::Copy { .. } => out.push(COPY),
    }
}

fn encode_deflate(out: &mut Vec<u8>, d: &Deflate, added_to: &mut usize) {
    let nested = matches!(d.content, Content::Nested(_));
    out.push(u8::from(d.adler) | u8::from(nested) << 1 | (d.part as u8) << 2);
    put(out, d.content_len as u64);
    put(out, d.correction_len as u64);
    put(out, d.stream_len as u64);
    match &d.content {
        Content::Lane(lane) => out.push(*lane),
        Content::Nested(ops) => {
            put(out, ops.len() as u64);
            ops.iter().for_each(|op| encode_op(out, op, added_to));
        }
    }
}

/// What a group uses, checked against the limits.
#[derive(Debug, Default)]
struct Usage {
    lanes: [usize; LANES],
    built: usize,
    streams: usize,
    operations: usize,
    jpeg_memory: u64,
    reference: Option<Reference>,
    /// Where the last ADD ended in the window.
    added_to: u64,
}

impl Usage {
    /// Numbers read from a file are at most `limits::BUILT` each, so nothing overflows
    /// as long as the sums are checked after every step.
    fn take(&mut self, lane: u8, len: usize) -> Result<()> {
        self.lanes[usize::from(lane)] += len;
        if self.lanes[usize::from(lane)] > limits::CONTENT {
            return damaged("a recipe uses too much content");
        }
        Ok(())
    }

    fn build(&mut self, len: usize) -> Result<()> {
        self.built += len;
        if self.built > limits::BUILT {
            return damaged("a recipe builds too much data");
        }
        Ok(())
    }

    fn operation(&mut self) -> Result<()> {
        self.operations += 1;
        if self.operations > limits::OPERATIONS {
            return damaged("a recipe has too many operations");
        }
        Ok(())
    }

    fn stream(&mut self) -> Result<()> {
        self.streams += 1;
        if self.streams > limits::STREAMS {
            return damaged("a recipe has too many streams");
        }
        Ok(())
    }
}

/// Reads the recipe of a group whose lanes have these lengths, and checks all of
/// it before anything is built. The result is not empty, because a block never is.
/// `reference` is given if the group belongs to a patch.
pub fn parse(
    mut data: &[u8],
    lane_lens: [usize; LANES],
    reference: Option<Reference>,
) -> Result<Vec<Op>> {
    let mut usage = Usage {
        reference,
        ..Usage::default()
    };
    let mut ops = Vec::new();
    let mut copied_to = 0;
    while !data.is_empty() {
        if let (Some(Reference { base, .. }), COPY) = (reference, data[0]) {
            data = &data[1..];
            usage.operation()?;
            let from = u64::checked_add_signed(copied_to, get_signed(&mut data)?);
            let len = get(&mut data)?;
            let end = from.and_then(|from| from.checked_add(len));
            match (from, end) {
                (Some(from), Some(end)) if len > 0 && end <= base => {
                    ops.push(Op::Copy { from, len });
                    copied_to = end;
                }
                _ => return damaged("a copy is outside of the older version"),
            }
            continue;
        }
        let op = parse_op(&mut data, &mut usage, 1)?;
        usage.build(op.output_len() as usize)?;
        ops.push(op);
    }
    if usage.lanes != lane_lens {
        return damaged("a recipe does not match its content");
    }
    if ops.len() > 1 && ops.iter().any(|op| op.long_part().is_some()) {
        return damaged("a long stream shares its group");
    }
    Ok(ops)
}

fn parse_op(data: &mut &[u8], usage: &mut Usage, depth: usize) -> Result<Op> {
    if depth > limits::DEPTH {
        return damaged("a recipe is nested too deeply");
    }
    usage.operation()?;
    let code = get_byte(data)?;
    if code != RAW && code != ADD {
        usage.stream()?;
    }
    match code {
        RAW => {
            let lane = get_content_lane(data)?;
            let len = get_len(data)?;
            if len == 0 {
                return damaged("an empty copy");
            }
            usage.take(lane, len)?;
            Ok(Op::Raw { lane, len })
        }
        ADD if let Some(Reference { window, .. }) = usage.reference => {
            let lane = get_content_lane(data)?;
            let from = u64::checked_add_signed(usage.added_to, get_signed(data)?);
            let len = get_len(data)?;
            let end = from.and_then(|from| from.checked_add(len as u64));
            match (from, end) {
                (Some(from), Some(end)) if len > 0 && end <= window as u64 => {
                    usage.take(lane, len)?;
                    usage.added_to = end;
                    Ok(Op::Add {
                        lane,
                        from: from as usize,
                        len,
                    })
                }
                _ => damaged("an addition is outside of the window"),
            }
        }
        DEFLATE => Ok(Op::Deflate(parse_deflate(data, usage, depth)?)),
        PNG => {
            let zlib_header = [get_byte(data)?, get_byte(data)?];
            let count = get_len(data)?;
            if count == 0 || count > data.len() {
                return damaged("invalid number of PNG chunks");
            }
            let mut chunks = Vec::with_capacity(count);
            let mut total = 0;
            for _ in 0..count {
                let len = get_len(data)?;
                total += len;
                if total > limits::BUILT {
                    return damaged("PNG chunks are too long");
                }
                chunks.push(len);
            }
            let stream = parse_deflate(data, usage, depth)?;
            if !stream.adler
                || stream.part != Part::Whole
                || matches!(stream.content, Content::Nested(_))
                || total != stream.stream_len + 6
            {
                return damaged("invalid PNG recipe");
            }
            Ok(Op::Png {
                zlib_header,
                chunks,
                stream,
            })
        }
        JPEG => {
            let lepton_len = get_len(data)?;
            let output_len = get_len(data)?;
            let memory_units = get_len(data)?;
            if output_len == 0
                || memory_units == 0
                || memory_units as u64 * MEMORY_UNIT > limits::JPEG_MEMORY
            {
                return damaged("invalid JPEG recipe");
            }
            usage.jpeg_memory += memory_units as u64 * MEMORY_UNIT;
            if usage.jpeg_memory > limits::JPEG_MEMORY_SUM {
                return damaged("the images of a recipe are too large");
            }
            usage.take(JPEG_LANE, lepton_len)?;
            Ok(Op::Jpeg {
                lepton_len,
                output_len,
                memory_units,
            })
        }
        _ => damaged("unknown operation"),
    }
}

fn parse_deflate(data: &mut &[u8], usage: &mut Usage, depth: usize) -> Result<Deflate> {
    let flags = get_byte(data)?;
    let adler = flags & 1 != 0;
    let nested = flags & 2 != 0;
    let part = match flags >> 2 {
        0 => Part::Whole,
        1 => Part::First,
        2 => Part::Middle,
        3 => Part::Last,
        _ => return damaged("unknown stream flags"),
    };
    let content_len = get_len(data)?;
    let correction_len = get_len(data)?;
    let stream_len = get_len(data)?;
    if stream_len == 0
        || (adler && matches!(part, Part::First | Part::Middle))
        || (part != Part::Whole && (depth > 1 || nested && usage.reference.is_none()))
    {
        return damaged("invalid stream recipe");
    }
    usage.take(CORRECTION_LANE, correction_len)?;

    let content = if nested {
        usage.build(content_len)?;
        let count = get_len(data)?;
        if count == 0 || count > data.len() {
            return damaged("invalid number of nested operations");
        }
        let mut ops = Vec::new();
        let mut total = 0;
        for _ in 0..count {
            let op = parse_op(data, usage, depth + 1)?;
            total += op.output_len() as usize;
            if total > content_len {
                break;
            }
            ops.push(op);
        }
        if total != content_len {
            return damaged("nested operations do not match their stream");
        }
        let is_plain = |op: &Op| matches!(op, Op::Raw { .. } | Op::Add { .. });
        if part != Part::Whole && !ops.iter().all(is_plain) {
            return damaged("a long stream has streams inside");
        }
        Content::Nested(ops)
    } else {
        let lane = get_content_lane(data)?;
        usage.take(lane, content_len)?;
        Content::Lane(lane)
    };
    Ok(Deflate {
        adler,
        part,
        content_len,
        correction_len,
        stream_len,
        content,
    })
}

fn get_content_lane(data: &mut &[u8]) -> Result<u8> {
    match get_byte(data)? {
        lane if lane < JPEG_LANE => Ok(lane),
        _ => damaged("unknown lane"),
    }
}
