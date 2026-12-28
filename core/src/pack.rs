//! Reads a file from front to back and writes it as AIR2.

use std::{
    io::{Read, Write},
    ops::Range,
};

use adler2::Adler32;
use preflate_rs::PreflateStreamProcessor;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{
    Error, Result, catch_panic,
    container::{Block, BlockKind, GroupEntry, HEADER_LEN, Header, write_footer},
    limits,
    plan::{self, BUFFER, LongStream},
    rebuild::{Group, Rebuilder, thread_pool},
    recipe::{self, CORRECTION_LANE, Content, Deflate, JPEG_LANE, LANES, Op, Part},
    scan,
    unwrap::{self, Item, ItemKind},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// zstd level 9
    Standard,
    /// zstd level 19: smaller, much slower to write, just as fast to read
    Small,
}

impl Mode {
    fn level(self) -> i32 {
        match self {
            Mode::Standard => 9,
            Mode::Small => 19,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    pub original_size: u64,
    pub packed_size: u64,
}

/// After so many long streams that could not be used, no more are tried. Every
/// attempt is slow, and a file can contain any number of them.
const MAX_FAILURES: usize = 64;

/// Reads exactly `size` bytes from `src` and writes an AIR2 file to `out`.
/// `progress` is called with the number of bytes that are done.
pub fn pack(
    src: &mut dyn Read,
    size: u64,
    out: &mut dyn Write,
    mode: Mode,
    progress: &mut dyn FnMut(u64) -> Result<()>,
) -> Result<Summary> {
    let mut input = Input {
        src,
        buffer: Vec::new(),
        start: 0,
        at_end: false,
        sha256: Sha256::new(),
        position: 0,
    };
    let mut writer = Writer {
        output: Output {
            out,
            original_size: size,
            held: Some(Vec::new()),
            position: HEADER_LEN as u64,
            max_content: 0,
        },
        level: mode.level(),
        pool: thread_pool()?,
        rebuilder: Rebuilder::default(),
        groups: Vec::new(),
    };

    input.fill()?;
    let pdf = scan::is_pdf(input.data());
    let mut failures = 0;
    while !input.data().is_empty() {
        let plan = plan::plan(input.data(), pdf, failures < MAX_FAILURES);
        if plan.len > 0 {
            let source = &input.data()[..plan.len];
            let nodes = plan.nodes;
            let items = writer.pool.install(|| unwrap::unwrap_all(nodes, source));
            writer.group(source, items, input.position)?;
            input.advance(plan.len)?;
        }
        if let Some(stream) = plan.long_stream {
            let before = input.position;
            long_stream(&mut input, &mut writer, stream, progress)?;
            if input.position == before {
                failures += 1;
            }
        }
        if input.position > size {
            return Err(Error::SourceChanged);
        }
        progress(input.position)?;
    }
    if input.position != size {
        return Err(Error::SourceChanged);
    }

    let sha256 = input.sha256.finalize().into();
    let packed_size = writer.output.finish(&writer.groups, &sha256)?;
    Ok(Summary {
        original_size: size,
        packed_size,
    })
}

/// Buffers the source so that the planner can look ahead.
struct Input<'a> {
    src: &'a mut dyn Read,
    buffer: Vec<u8>,
    start: usize,
    at_end: bool,
    sha256: Sha256,
    position: u64,
}

impl Input<'_> {
    fn data(&self) -> &[u8] {
        &self.buffer[self.start..]
    }

    /// Marks the next `len` bytes as done and reads more if few are left.
    fn advance(&mut self, len: usize) -> Result<()> {
        self.sha256
            .update(&self.buffer[self.start..self.start + len]);
        self.start += len;
        self.position += len as u64;
        self.fill()
    }

    fn fill(&mut self) -> Result<()> {
        if self.at_end || self.data().len() >= BUFFER {
            return Ok(());
        }
        // Moving the rest is cheap only if it does not happen for every small group
        self.buffer.drain(..self.start);
        self.start = 0;
        let wanted = 2 * BUFFER - self.buffer.len();
        let read = Read::take(&mut *self.src, wanted as u64).read_to_end(&mut self.buffer)?;
        self.at_end = read < wanted;
        Ok(())
    }
}

/// The header names the largest group. It is written once that is known, or once
/// enough output has piled up that a general limit has to do.
struct Output<'a> {
    out: &'a mut dyn Write,
    original_size: u64,
    held: Option<Vec<u8>>,
    position: u64,
    max_content: usize,
}

impl Output<'_> {
    fn write(&mut self, block: &Block) -> Result<()> {
        self.position += block.stored_size();
        match &mut self.held {
            Some(held) => {
                block.write(held)?;
                if held.len() > limits::CONTENT {
                    self.release(limits::CONTENT)?;
                }
            }
            None => block.write(self.out)?,
        }
        Ok(())
    }

    fn release(&mut self, max_content: usize) -> Result<()> {
        if let Some(held) = self.held.take() {
            let header = Header {
                original_size: self.original_size,
                max_content: max_content as u32,
            };
            self.out.write_all(&header.to_bytes())?;
            self.out.write_all(&held)?;
        }
        Ok(())
    }

    fn finish(mut self, groups: &[GroupEntry], sha256: &[u8; 32]) -> Result<u64> {
        self.release(self.max_content)?;
        let mut end = Vec::new();
        write_footer(&mut end, self.position, groups, sha256)?;
        self.out.write_all(&end)?;
        Ok(self.position + end.len() as u64)
    }
}

struct Writer<'a> {
    output: Output<'a>,
    level: i32,
    pool: rayon::ThreadPool,
    rebuilder: Rebuilder,
    groups: Vec<GroupEntry>,
}

/// Why a group was not written.
enum Rejected {
    TooLarge,
    /// These operations do not give the source back.
    Wrong(Vec<usize>),
}

impl Writer<'_> {
    /// Writes `source`, in several groups if it does not fit in one.
    fn group(&mut self, source: &[u8], mut items: Vec<Item>, position: u64) -> Result<()> {
        loop {
            let (group, item_of_op) = build_group(source, &items);
            match self.try_write(source, &group, position)? {
                Ok(()) => return Ok(()),
                Err(Rejected::Wrong(ops)) => {
                    let wrong: Vec<_> = ops.iter().filter_map(|&op| item_of_op[op]).collect();
                    if wrong.is_empty() {
                        return Err(Error::Internal("copied bytes changed".into()));
                    }
                    let mut index = 0;
                    items.retain(|_| {
                        index += 1;
                        !wrong.contains(&(index - 1))
                    });
                }
                Err(Rejected::TooLarge) if items.len() > 1 => {
                    let mut second = items.split_off(items.len() / 2);
                    let at = second[0].range.start;
                    for item in &mut second {
                        item.range = item.range.start - at..item.range.end - at;
                    }
                    self.group(&source[..at], items, position)?;
                    return self.group(&source[at..], second, position + at as u64);
                }
                Err(Rejected::TooLarge) if items.len() == 1 => items.clear(),
                Err(Rejected::TooLarge) => {
                    return Err(Error::Internal("a group is too large".into()));
                }
            }
        }
    }

    /// Compresses the group, reads it back, and writes it if it gives `source`.
    fn try_write(
        &mut self,
        source: &[u8],
        group: &Group,
        position: u64,
    ) -> Result<std::result::Result<(), Rejected>> {
        let content = group.lanes.iter().map(Vec::len).sum();
        let recipe = recipe::encode(&group.ops);
        let lens = std::array::from_fn(|i| group.lanes[i].len());
        if content > limits::CONTENT
            || recipe.len() > limits::BLOCK
            || recipe::parse(&recipe, lens).is_err()
        {
            return Ok(Err(Rejected::TooLarge));
        }

        let mut parts: Vec<(BlockKind, &[u8])> = Vec::new();
        for (lane, data) in group.lanes.iter().enumerate() {
            let kind = BlockKind::Lane(lane as u8);
            parts.extend(data.chunks(limits::BLOCK).map(|chunk| (kind, chunk)));
        }
        parts.push((BlockKind::Recipe, &recipe));
        let level = self.level;
        let blocks: Vec<Block> = self.pool.install(|| {
            parts
                .par_iter()
                .map(|(kind, data)| Block::compress(*kind, data, level))
                .collect::<Result<_>>()
        })?;

        let written = self.pool.install(|| Group::from_blocks(&blocks))?;
        let mut wrong = Vec::new();
        let mut rest = source;
        for (i, output) in self.rebuilder.run(&self.pool, &written).iter().enumerate() {
            let (expected, after) = rest.split_at(written.ops[i].output_len());
            rest = after;
            if !matches!(output, Ok(data) if data[..] == *expected) {
                wrong.push(i);
            }
        }
        if !wrong.is_empty() {
            return Ok(Err(Rejected::Wrong(wrong)));
        }
        if !rest.is_empty() {
            return Err(Error::Internal("a group is incomplete".into()));
        }

        let number = self.groups.len() as u64;
        let continues = written.ops[0].long_part().is_some_and(Part::continues);
        self.groups.push(GroupEntry {
            position: self.output.position,
            output_position: position,
            output_len: source.len() as u64,
            entry_point: match self.groups.last() {
                Some(previous) if continues => previous.entry_point,
                _ => number,
            },
        });
        self.output.max_content = self.output.max_content.max(content);
        for block in &blocks {
            self.output.write(block)?;
        }
        Ok(Ok(()))
    }
}

/// Also returns which item each operation came from.
fn build_group(source: &[u8], items: &[Item]) -> (Group, Vec<Option<usize>>) {
    let mut lanes: [Vec<u8>; LANES] = Default::default();
    let (ops, item_of_op) = emit(source, items, 0, &mut lanes);
    (Group { lanes, ops }, item_of_op)
}

fn emit(
    source: &[u8],
    items: &[Item],
    lane: u8,
    lanes: &mut [Vec<u8>; LANES],
) -> (Vec<Op>, Vec<Option<usize>>) {
    let mut ops = Vec::new();
    let mut item_of_op = Vec::new();
    let mut done = 0;
    let copy = |range: Range<usize>, ops: &mut Vec<Op>, lanes: &mut [Vec<u8>; LANES]| {
        if range.is_empty() {
            return false;
        }
        lanes[usize::from(lane)].extend_from_slice(&source[range.clone()]);
        ops.push(Op::Raw {
            lane,
            len: range.len(),
        });
        true
    };
    for (i, item) in items.iter().enumerate() {
        if copy(done..item.range.start, &mut ops, lanes) {
            item_of_op.push(None);
        }
        done = item.range.end;
        ops.push(emit_item(item, lanes));
        item_of_op.push(Some(i));
    }
    if copy(done..source.len(), &mut ops, lanes) {
        item_of_op.push(None);
    }
    (ops, item_of_op)
}

fn emit_item(item: &Item, lanes: &mut [Vec<u8>; LANES]) -> Op {
    match &item.kind {
        ItemKind::Jpeg {
            lepton,
            memory_units,
        } => {
            lanes[usize::from(JPEG_LANE)].extend_from_slice(lepton);
            Op::Jpeg {
                lepton_len: lepton.len(),
                output_len: item.range.len(),
                memory_units: *memory_units,
            }
        }
        ItemKind::Deflate {
            adler,
            png,
            lane,
            content,
            corrections,
            stream_len,
            children,
        } => {
            lanes[usize::from(CORRECTION_LANE)].extend_from_slice(corrections);
            let stream = Deflate {
                adler: *adler,
                part: Part::Whole,
                content_len: content.len(),
                correction_len: corrections.len(),
                stream_len: *stream_len,
                content: if children.is_empty() {
                    lanes[usize::from(*lane)].extend_from_slice(content);
                    Content::Lane(*lane)
                } else {
                    Content::Nested(emit(content, children, *lane, lanes).0)
                },
            };
            match png {
                None => Op::Deflate(stream),
                Some(png) => Op::Png {
                    zlib_header: png.zlib_header,
                    chunks: png.chunks.iter().map(|c| c.len()).collect(),
                    stream,
                },
            }
        }
    }
}

/// Stores the stream at the start of `input` in several groups. Stops early if a part
/// cannot be handled; what is left is then stored like any other data.
fn long_stream(
    input: &mut Input,
    writer: &mut Writer,
    stream: LongStream,
    progress: &mut dyn FnMut(u64) -> Result<()>,
) -> Result<()> {
    let mut processor = PreflateStreamProcessor::new(&unwrap::config());
    let mut adler = Adler32::new();
    let mut lane = None;
    loop {
        let data = input.data();
        let data = &data[..data.len().min(plan::STREAM)];
        let result = catch_panic(|| processor.decompress(data).ok());
        let Some(result) = result.filter(|r| r.compressed_size > 0) else {
            return Ok(());
        };
        let content = processor.plain_text().text();
        let stream_len = result.compressed_size;
        let is_last = processor.is_done();
        let is_first = lane.is_none();

        if is_first {
            let saved = unwrap::estimate(content, &result.corrections, stream_len);
            let worth_it = saved.is_some_and(|saved| {
                unwrap::is_worth_it(saved, content.len(), result.corrections.len(), stream_len)
            });
            if !worth_it {
                return Ok(());
            }
        }
        let lane = *lane.get_or_insert_with(|| plan::classify(content, stream.xml, stream.zlib));
        adler.write_slice(content);
        let has_adler = is_last
            && stream.zlib
            && input.data()[stream_len..].starts_with(&adler.checksum().to_be_bytes());

        let mut group = Group {
            ops: vec![Op::Deflate(Deflate {
                adler: has_adler,
                part: match (is_first, is_last) {
                    (true, true) => Part::Whole,
                    (true, false) => Part::First,
                    (false, false) => Part::Middle,
                    (false, true) => Part::Last,
                },
                content_len: content.len(),
                correction_len: result.corrections.len(),
                stream_len,
                content: Content::Lane(lane),
            })],
            ..Default::default()
        };
        group.lanes[usize::from(lane)] = content.to_vec();
        group.lanes[usize::from(CORRECTION_LANE)] = result.corrections;

        let len = stream_len + if has_adler { 4 } else { 0 };
        let written = writer.try_write(&input.data()[..len], &group, input.position)?;
        if written.is_err() {
            return Ok(());
        }
        processor.shrink_to_dictionary();
        input.advance(len)?;
        progress(input.position)?;
        if is_last {
            return Ok(());
        }
    }
}
