//! Rebuilds the original bytes of a group from its blocks.

use std::borrow::Cow;

use adler2::Adler32;
use preflate_rs::RecreateStreamProcessor;
use rayon::prelude::*;

#[cfg(not(target_family = "wasm"))]
use crate::Error;

use crate::{
    Result, catch_panic,
    container::{Block, BlockKind},
    damaged, jpeg,
    recipe::{self, CORRECTION_LANE, Content, Deflate, JPEG_LANE, LANES, Op, Part},
};

/// The decompressed blocks of a group.
#[derive(Default)]
pub struct Group {
    pub lanes: [Vec<u8>; LANES],
    pub ops: Vec<Op>,
}

impl Group {
    /// `blocks` ends with the recipe. The limits on their number and size are
    /// checked while they are read.
    pub fn from_blocks(blocks: &[Block]) -> Result<Self> {
        let mut lanes: [Vec<u8>; LANES] = Default::default();
        let mut recipe = Vec::new();
        let decompressed: Vec<_> = blocks.par_iter().map(Block::decompress).collect();
        for (block, data) in blocks.iter().zip(decompressed) {
            match block.kind {
                BlockKind::Lane(lane) => lanes[usize::from(lane)].append(&mut data?),
                _ => recipe = data?, // `next_group` lets no other kind through
            }
        }
        let ops = recipe::parse(&recipe, std::array::from_fn(|i| lanes[i].len()), None)?;
        Ok(Self { lanes, ops })
    }
}

/// Rebuilds groups in order. Keeps the state of a long stream between them.
#[derive(Default)]
pub struct Rebuilder {
    long_stream: Option<LongStream>,
}

struct LongStream {
    processor: RecreateStreamProcessor,
    adler: Adler32,
}

impl Rebuilder {
    /// Returns the output of every operation; nothing for a COPY, because its bytes
    /// are not in the group. Stops soon after the first failure.
    pub fn rebuild<'a>(&mut self, pool: &Pool, group: &'a Group) -> Result<Vec<Cow<'a, [u8]>>> {
        self.run(pool, group)
    }

    /// Returns the output of every operation, or why it failed.
    pub fn try_each<'a>(&mut self, pool: &Pool, group: &'a Group) -> Vec<Result<Cow<'a, [u8]>>> {
        self.run(pool, group)
    }

    fn run<'a, C>(&mut self, pool: &Pool, group: &'a Group) -> C
    where
        C: FromParallelIterator<Result<Cow<'a, [u8]>>> + Send,
    {
        let mut unused = group.lanes.each_ref().map(|lane| &lane[..]);
        if let [Op::Deflate(d)] = &group.ops[..]
            && d.part != Part::Whole
        {
            let output = self.long_part(pool, d, &mut unused).map(Cow::Owned);
            return rayon::iter::once(output).collect();
        }
        self.long_stream = None;
        let tasks = assign(&group.ops, &mut unused);
        pool.install(|| tasks.par_iter().map(Task::run).collect())
    }

    fn long_part<'a>(
        &mut self,
        pool: &Pool,
        d: &'a Deflate,
        unused: &mut Unused<'a>,
    ) -> Result<Vec<u8>> {
        // Taken out, so that a failure ends the stream
        let mut stream = match (d.part.continues(), self.long_stream.take()) {
            (false, _) => LongStream {
                processor: RecreateStreamProcessor::new(),
                adler: Adler32::new(),
            },
            (true, Some(stream)) => stream,
            (true, None) => return damaged("a long stream has no beginning"),
        };
        let corrections = take(unused, CORRECTION_LANE, d.correction_len);
        let content = assign_content(d, unused);
        let content = &pool.install(|| content.collect())?;
        let mut output = recreate(&mut stream.processor, content, corrections, d.stream_len)?;
        stream.adler.write_slice(content);
        if d.adler {
            output.extend_from_slice(&stream.adler.checksum().to_be_bytes());
        }
        if d.part != Part::Last {
            self.long_stream = Some(stream);
        }
        Ok(output)
    }
}

type Unused<'a> = [&'a [u8]; LANES];

fn take<'a>(unused: &mut Unused<'a>, lane: u8, len: usize) -> &'a [u8] {
    let lane = &mut unused[usize::from(lane)];
    let (taken, rest) = lane.split_at(len);
    *lane = rest;
    taken
}

/// An operation with the data it works on.
enum Task<'a> {
    Copy,
    Raw(&'a [u8]),
    Deflate(DeflateTask<'a>),
    Png {
        zlib_header: [u8; 2],
        chunks: &'a [usize],
        stream: DeflateTask<'a>,
    },
    Jpeg {
        lepton: &'a [u8],
        output_len: usize,
        memory_units: usize,
    },
}

struct DeflateTask<'a> {
    corrections: &'a [u8],
    content: TaskContent<'a>,
    stream_len: usize,
    adler: bool,
}

enum TaskContent<'a> {
    Lane(&'a [u8]),
    Nested(Vec<Task<'a>>),
}

/// `recipe::parse` has checked that the lanes hold exactly what the operations take.
fn assign<'a>(ops: &'a [Op], unused: &mut Unused<'a>) -> Vec<Task<'a>> {
    ops.iter()
        .map(|op| match op {
            Op::Copy { .. } => Task::Copy,
            // `PatchHead::decode` has added the window
            Op::Raw { lane, len } | Op::Add { lane, len, .. } => {
                Task::Raw(take(unused, *lane, *len))
            }
            Op::Deflate(d) => Task::Deflate(assign_deflate(d, unused)),
            Op::Png {
                zlib_header,
                chunks,
                stream,
            } => Task::Png {
                zlib_header: *zlib_header,
                chunks,
                stream: assign_deflate(stream, unused),
            },
            Op::Jpeg {
                lepton_len,
                output_len,
                memory_units,
            } => Task::Jpeg {
                lepton: take(unused, JPEG_LANE, *lepton_len),
                output_len: *output_len,
                memory_units: *memory_units,
            },
        })
        .collect()
}

fn assign_deflate<'a>(d: &'a Deflate, unused: &mut Unused<'a>) -> DeflateTask<'a> {
    DeflateTask {
        corrections: take(unused, CORRECTION_LANE, d.correction_len),
        content: assign_content(d, unused),
        stream_len: d.stream_len,
        adler: d.adler,
    }
}

fn assign_content<'a>(d: &'a Deflate, unused: &mut Unused<'a>) -> TaskContent<'a> {
    match &d.content {
        Content::Lane(lane) => TaskContent::Lane(take(unused, *lane, d.content_len)),
        Content::Nested(ops) => TaskContent::Nested(assign(ops, unused)),
    }
}

impl<'a> TaskContent<'a> {
    fn collect(&self) -> Result<Cow<'a, [u8]>> {
        match self {
            TaskContent::Lane(data) => Ok(Cow::Borrowed(data)),
            TaskContent::Nested(tasks) => {
                let parts: Result<Vec<_>> = tasks.par_iter().map(Task::run).collect();
                Ok(Cow::Owned(parts?.concat()))
            }
        }
    }
}

impl<'a> Task<'a> {
    fn run(&self) -> Result<Cow<'a, [u8]>> {
        match self {
            Task::Copy => Ok(Cow::Borrowed(&[])),
            Task::Raw(data) => Ok(Cow::Borrowed(data)),
            Task::Deflate(stream) => Ok(Cow::Owned(stream.run()?)),
            Task::Png {
                zlib_header,
                chunks,
                stream,
            } => Ok(Cow::Owned(png_chunks(*zlib_header, chunks, &stream.run()?))),
            Task::Jpeg {
                lepton,
                output_len,
                memory_units,
            } => match jpeg::decode(lepton, *output_len, *memory_units) {
                Some(data) => Ok(Cow::Owned(data)),
                None => damaged("a JPEG image cannot be rebuilt"),
            },
        }
    }
}

impl DeflateTask<'_> {
    fn run(&self) -> Result<Vec<u8>> {
        let content = self.content.collect()?;
        let mut processor = RecreateStreamProcessor::new();
        let mut output = recreate(&mut processor, &content, self.corrections, self.stream_len)?;
        if self.adler {
            output.extend_from_slice(&adler2::adler32_slice(&content).to_be_bytes());
        }
        Ok(output)
    }
}

fn recreate(
    processor: &mut RecreateStreamProcessor,
    content: &[u8],
    corrections: &[u8],
    stream_len: usize,
) -> Result<Vec<u8>> {
    let output = catch_panic(|| {
        processor
            .recompress_limited(content, corrections, stream_len)
            .ok()
    });
    match output {
        Some(output) if output.len() == stream_len => Ok(output),
        _ => damaged("a DEFLATE stream cannot be rebuilt"),
    }
}

/// `stream` is DEFLATE data with its Adler-32.
fn png_chunks(zlib_header: [u8; 2], chunks: &[usize], stream: &[u8]) -> Vec<u8> {
    let data = [&zlib_header[..], stream].concat();
    let mut rest = &data[..];
    let mut out = Vec::with_capacity(data.len() + 12 * chunks.len());
    for &len in chunks {
        let (chunk, after) = rest.split_at(len);
        rest = after;
        out.extend_from_slice(&(len as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(b"IDAT");
        out.extend_from_slice(chunk);
        let crc = crc32fast::hash(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    out
}

#[cfg(not(target_family = "wasm"))]
pub use rayon::ThreadPool as Pool;

/// A module in a browser has one thread, and a pool of its own cannot be built there.
/// Parallel iterators then run one after the other.
#[cfg(target_family = "wasm")]
pub struct Pool;

#[cfg(target_family = "wasm")]
impl Pool {
    pub fn install<T>(&self, work: impl FnOnce() -> T) -> T {
        work()
    }
}

/// A pool of its own for every call: a shared one would hang in a process that
/// was created with `fork`.
pub fn thread_pool() -> Result<Pool> {
    #[cfg(target_family = "wasm")]
    let pool = Ok(Pool);
    #[cfg(not(target_family = "wasm"))]
    let pool = rayon::ThreadPoolBuilder::new()
        .build()
        .map_err(|e| Error::Io(std::io::Error::other(e)));
    pool
}
