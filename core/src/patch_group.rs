//! A group of a patch: one block with all lanes and the recipe, compressed together.
//! The compressor sees a window of the base file first, so that content which is
//! similar to the old one takes little space.

use std::ops::Range;

use zstd::zstd_safe::{CCtx, CParameter, DCtx, DParameter, compress_bound, get_error_name};

use crate::{
    Error, Result,
    container::{Block, BlockKind, Codec, is_plain_frame},
    damaged, limits,
    rebuild::Group,
    recipe::{self, Content, Deflate, LANES, Op, Reference},
    varint::{get_len, put},
};

/// The numbers at the start of the block. They are not compressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchHead {
    /// Segments of the base file that form the window.
    pub segments: Range<usize>,
    pub lane_lens: [usize; LANES],
    pub recipe_len: usize,
}

impl PatchHead {
    /// Also returns the rest of the block.
    pub fn read(block: &Block) -> Result<(Self, &[u8])> {
        let mut data = &block.data[..];
        let first = get_len(&mut data)?;
        let count = get_len(&mut data)?;
        let mut lane_lens = [0; LANES];
        for len in &mut lane_lens {
            *len = get_len(&mut data)?;
        }
        let head = Self {
            segments: first..first + count,
            lane_lens,
            recipe_len: get_len(&mut data)?,
        };
        if head.content_len() > limits::CONTENT {
            return damaged("a group is too large");
        }
        if !(1..=limits::BLOCK).contains(&head.recipe_len)
            || head.content_len() + head.recipe_len != block.original_len as usize
        {
            return damaged("the lengths of a group do not match");
        }
        Ok((head, data))
    }

    pub fn content_len(&self) -> usize {
        self.lane_lens.iter().sum()
    }

    /// `data` is the rest of the block, and `window` the content of `segments`.
    pub fn decode(&self, codec: Codec, data: &[u8], window: &[u8], base_len: u64) -> Result<Group> {
        let len = self.content_len() + self.recipe_len;
        let plain = match codec {
            Codec::Stored if data.len() == len => data.to_vec(),
            Codec::Zstd if is_plain_frame(data, len, len..=limits::PATCH_FRAME) => {
                match decompress(data, window, len) {
                    Some(plain) => plain,
                    None => return damaged("a group cannot be decompressed"),
                }
            }
            _ => return damaged("a group cannot be decompressed"),
        };
        let mut rest = &plain[..];
        let mut lanes = self.lane_lens.map(|len| {
            let (lane, after) = rest.split_at(len);
            rest = after;
            lane.to_vec()
        });
        let reference = Reference {
            base: base_len,
            window: window.len(),
        };
        let ops = recipe::parse(rest, self.lane_lens, Some(reference))?;
        add_window(&ops, &mut lanes, &mut [0; LANES], window);
        Ok(Group { lanes, ops })
    }
}

/// Carries out the ADD operations in the lanes, so that they hold the content itself.
fn add_window(ops: &[Op], lanes: &mut [Vec<u8>; LANES], done: &mut [usize; LANES], window: &[u8]) {
    let stream = |d: &Deflate, lanes: &mut _, done: &mut [usize; LANES]| match &d.content {
        Content::Lane(lane) => done[usize::from(*lane)] += d.content_len,
        Content::Nested(ops) => add_window(ops, lanes, done, window),
    };
    for op in ops {
        match op {
            Op::Raw { lane, len } => done[usize::from(*lane)] += len,
            Op::Add { lane, from, len } => {
                let lane = usize::from(*lane);
                let data = &mut lanes[lane][done[lane]..][..*len];
                for (byte, old) in data.iter_mut().zip(&window[*from..]) {
                    *byte = byte.wrapping_add(*old);
                }
                done[lane] += len;
            }
            Op::Deflate(d) | Op::Png { stream: d, .. } => stream(d, lanes, done),
            Op::Jpeg { .. } | Op::Copy { .. } => {}
        }
    }
}

/// The block for `group`. `window` is the content of `segments`.
pub fn encode_group(
    group: &Group,
    segments: Range<usize>,
    window: &[u8],
    level: i32,
) -> Result<Block> {
    let recipe = recipe::encode(&group.ops);
    let mut data = Vec::new();
    put(&mut data, segments.start as u64);
    put(&mut data, segments.len() as u64);
    for lane in &group.lanes {
        put(&mut data, lane.len() as u64);
    }
    put(&mut data, recipe.len() as u64);

    let mut plain = group.lanes.concat();
    plain.extend_from_slice(&recipe);
    let compressed = compress(&plain, window, level)?;
    let codec = if compressed.len() < plain.len() {
        data.extend_from_slice(&compressed);
        Codec::Zstd
    } else {
        data.extend_from_slice(&plain);
        Codec::Stored
    };
    Ok(Block {
        kind: BlockKind::PatchGroup,
        codec,
        original_len: plain.len() as u32,
        data,
    })
}

fn compress(data: &[u8], window: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(compress_bound(data.len()));
    // Loading a window takes longer than it can save for a few numbers
    let window = if data.len() < 64 { &[] } else { window };
    let total = data.len() + window.len();
    // The tables must cover the whole window, or its start is never found
    let log = (usize::BITS - total.leading_zeros()).clamp(17, 27);
    let (hash_log, chain_log) = if level >= 16 {
        ((log - 1).min(25), log + 1) // a binary tree takes two entries per position
    } else {
        (log.min(26), log.min(26))
    };
    let mut context = CCtx::create();
    let mut run = || {
        context.set_parameter(CParameter::CompressionLevel(level))?;
        context.set_parameter(CParameter::WindowLog(log))?;
        context.set_parameter(CParameter::HashLog(hash_log))?;
        context.set_parameter(CParameter::ChainLog(chain_log))?;
        context.set_parameter(CParameter::EnableLongDistanceMatching(true))?;
        context.ref_prefix(window)?;
        context.compress2(&mut out, data)
    };
    match run() {
        Ok(_) => Ok(out),
        Err(code) => Err(Error::Internal(get_error_name(code).into())),
    }
}

fn decompress(data: &[u8], window: &[u8], len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(len);
    let mut context = DCtx::create();
    let log = limits::PATCH_FRAME.ilog2();
    context.set_parameter(DParameter::WindowLogMax(log)).ok()?;
    context.ref_prefix(window).ok()?;
    context.decompress(&mut out, data).ok()?;
    (out.len() == len).then_some(out)
}
