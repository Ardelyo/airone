//! Decides which bytes go into the next group.
//!
//! Every candidate is decoded once here, one after the other. That is fast compared
//! to unwrapping, proves that the candidate is real, and gives exact sizes, so that a
//! group stays within its limits before the expensive work starts.

use std::ops::Range;

use flate2::{Decompress, FlushDecompress, Status};

use crate::{
    limits,
    scan::{self, Candidate, Kind},
};

/// Longest content and longest source of one stream. Longer ones are split.
pub const STREAM: usize = 24 << 20;
/// Below the format's limits, because corrections are not known yet.
const CONTENT: usize = limits::CONTENT - (4 << 20);
const BUILT: usize = limits::BUILT - (4 << 20);
const RECIPE: usize = limits::BLOCK - (1 << 18);
/// Bytes that may be read and decoded in vain. Stops files made to waste time. The
/// budget is for the whole file and grows with what has been handled.
pub const WASTE: usize = 128 << 20;
const WASTE_PER_BYTE: usize = 8;
/// Shorter streams cost more than they save.
const SHORTEST: usize = 32;
/// Counted as waste for every candidate that is of no use, however short it is.
const ATTEMPT: usize = 256;
/// Upper bound for a RAW operation and the numbers of a stream operation.
const RECIPE_PER_STREAM: usize = 40;

/// Source data is buffered so far ahead that a stream of maximum length fits.
pub const BUFFER: usize = 2 * STREAM;

/// Something that will be stored in another form. `range` is its place in the parent.
pub struct Node {
    pub range: Range<usize>,
    pub kind: NodeKind,
}

pub enum NodeKind {
    Deflate {
        adler: bool,
        png: Option<Png>,
        lane: u8,
        content: Vec<u8>,
        children: Vec<Node>,
    },
    Jpeg {
        memory_units: usize,
    },
}

pub struct Png {
    pub zlib_header: [u8; 2],
    pub chunks: Vec<Range<usize>>,
}

pub struct Plan {
    /// Streams in the first `len` bytes. Everything between them is copied.
    pub nodes: Vec<Node>,
    pub len: usize,
    /// A stream too long for one group starts right after them.
    pub long_stream: Option<LongStream>,
}

#[derive(Debug, Clone, Copy)]
pub struct LongStream {
    pub zlib: bool,
    pub xml: bool,
}

struct Budget<'a> {
    content: usize,
    built: usize,
    recipe: usize,
    streams: usize,
    jpeg_memory: u64,
    waste: &'a mut usize,
    /// A nested stream was left out because it did not fit.
    refused: bool,
}

impl Budget<'_> {
    /// Takes the costs of one more stream, or nothing if they do not fit.
    fn take(&mut self, content: usize, built: usize, chunks: usize, memory: u64) -> bool {
        let recipe = RECIPE_PER_STREAM + 4 * chunks;
        let fits = content <= self.content
            && built <= self.built
            && recipe <= self.recipe
            && memory <= self.jpeg_memory
            && self.streams > 0;
        if fits {
            self.content -= content;
            self.built -= built;
            self.recipe -= recipe;
            self.jpeg_memory -= memory;
            self.streams -= 1;
        }
        fits
    }
}

/// Plans the group at the start of `source`, which is not empty and holds at least
/// `BUFFER` bytes unless the file ends there. Without `long_streams`, streams that are
/// too long for a group are not looked at. `waste` starts as `WASTE` for a file.
pub fn plan(source: &[u8], pdf: bool, long_streams: bool, waste: &mut usize) -> Plan {
    let plan = plan_group(source, pdf, long_streams, waste);
    *waste = (*waste + WASTE_PER_BYTE * plan.len).min(WASTE);
    plan
}

fn plan_group(source: &[u8], pdf: bool, long_streams: bool, waste: &mut usize) -> Plan {
    let mut budget = Budget {
        content: CONTENT,
        built: BUILT,
        recipe: RECIPE,
        streams: limits::STREAMS,
        jpeg_memory: limits::JPEG_MEMORY_SUM,
        waste,
        refused: false,
    };
    let mut nodes: Vec<Node> = Vec::new();
    let mut done = 0;
    let mut from = 0;

    let finish = |nodes, len| Plan {
        nodes,
        len,
        long_stream: None,
    };

    while *budget.waste > 0 {
        // Look only as far as this group can reach
        let reach = (done + budget.content.min(budget.built)).min(source.len());
        let Some(candidate) =
            scan::next(source, from, pdf, budget.waste).filter(|c| c.header < reach)
        else {
            break;
        };
        let header = candidate.header;
        let waste = *budget.waste;
        let decoded = decode(source, &candidate, STREAM, budget.waste);
        match decoded {
            Decoded::Node(node) => {
                let gap = node.range.start - done;
                let len = node.range.len();
                let NodeCost {
                    content,
                    chunks,
                    memory,
                } = node.cost();
                if !budget.take(gap + content.max(len), gap + len, chunks, memory) {
                    // Too much for the rest of this group, but not for an empty one
                    if header > 0 {
                        return finish(nodes, header);
                    }
                    from = header + 1;
                    continue;
                }
                let before = budget.content;
                let memory = budget.jpeg_memory;
                let node = with_children(node, 2, &mut budget);
                let used = before < CONTENT / 4 * 3 || memory < limits::JPEG_MEMORY_SUM / 4 * 3;
                if budget.refused && used && !nodes.is_empty() {
                    // An empty group has more room for what is inside
                    return finish(nodes, header);
                }
                done = node.range.end;
                from = done;
                nodes.push(node);
            }
            Decoded::TooLong if long_streams => {
                // Not in vain. The number of long streams that fail is limited, too
                *budget.waste = waste;
                let Kind::Deflate { start, zlib, xml } = candidate.kind else {
                    // Closer to the start of the buffer, all of the image is visible
                    return finish(nodes, header);
                };
                if start > reach {
                    return finish(nodes, header);
                }
                return Plan {
                    nodes,
                    len: start,
                    long_stream: Some(LongStream { zlib, xml }),
                };
            }
            Decoded::TooLong => from = header + 1,
            Decoded::Skip(to) => from = to,
        }
    }

    let len = (done + budget.content.min(budget.built)).min(source.len());
    finish(nodes, len)
}

/// Looks for streams inside the content of `node`.
fn with_children(mut node: Node, depth: usize, budget: &mut Budget) -> Node {
    if depth > limits::DEPTH {
        return node;
    }
    if let NodeKind::Deflate {
        png: None,
        content,
        children,
        ..
    } = &mut node.kind
    {
        *children = nested(content, depth, budget);
    }
    node
}

fn nested(source: &[u8], depth: usize, budget: &mut Budget) -> Vec<Node> {
    let pdf = scan::is_pdf(source);
    let mut nodes: Vec<Node> = Vec::new();
    let mut from = 0;
    while *budget.waste > 0 {
        let Some(candidate) = scan::next(source, from, pdf, budget.waste) else {
            break;
        };
        let limit = STREAM.min(budget.built);
        from = match decode(source, &candidate, limit, budget.waste) {
            Decoded::Node(node) => {
                let end = node.range.end;
                // The source of the first child makes the parent a nested stream
                let parent = if nodes.is_empty() { source.len() } else { 0 };
                let NodeCost {
                    content,
                    chunks,
                    memory,
                } = node.cost();
                // Its source is part of the content already, and is replaced
                let more = content.saturating_sub(node.range.len());
                if budget.take(more, content + parent, chunks, memory) {
                    nodes.push(with_children(node, depth + 1, budget));
                } else {
                    *budget.waste = budget.waste.saturating_sub(content);
                    budget.refused = true;
                }
                end
            }
            Decoded::TooLong => {
                budget.refused = true;
                candidate.header + 1
            }
            Decoded::Skip(to) => to,
        };
    }
    nodes
}

struct NodeCost {
    content: usize,
    chunks: usize,
    memory: u64,
}

impl Node {
    fn cost(&self) -> NodeCost {
        match &self.kind {
            NodeKind::Deflate { content, png, .. } => NodeCost {
                content: content.len(),
                chunks: png.as_ref().map_or(0, |p| p.chunks.len()),
                memory: 0,
            },
            NodeKind::Jpeg { memory_units } => NodeCost {
                content: self.range.len(),
                chunks: 0,
                memory: *memory_units as u64 * crate::recipe::MEMORY_UNIT,
            },
        }
    }
}

enum Decoded {
    Node(Node),
    /// Longer than the limit, or it goes on after the end of the data.
    TooLong,
    /// Not usable. Go on searching at this position.
    Skip(usize),
}

fn decode(source: &[u8], candidate: &Candidate, limit: usize, waste: &mut usize) -> Decoded {
    let retry = Decoded::Skip(candidate.header + 1);
    match &candidate.kind {
        // Too large for a group, or the file ends before the image does
        Kind::Unfinished if source.len() - candidate.header > limit || source.len() < BUFFER => {
            retry
        }
        Kind::Unfinished => Decoded::TooLong,
        Kind::Jpeg {
            range,
            memory_units,
        } => {
            if range.len() > limit
                || *memory_units * crate::recipe::MEMORY_UNIT > limits::JPEG_MEMORY
            {
                return Decoded::Skip(range.end);
            }
            Decoded::Node(Node {
                range: range.clone(),
                kind: NodeKind::Jpeg {
                    memory_units: *memory_units as usize,
                },
            })
        }
        Kind::Deflate { start, zlib, xml } => match inflate(&source[*start..], limit, waste) {
            Inflated::Invalid => retry,
            Inflated::TooLong => Decoded::TooLong,
            Inflated::Done { used, content }
                if used < SHORTEST || used > most_input(content.len()) =>
            {
                *waste = waste.saturating_sub(cost(used, content.len()));
                Decoded::Skip(start + used)
            }
            Inflated::Done { used, content } => {
                let end = start + used;
                let adler = *zlib && has_adler(&source[end..], &content);
                Decoded::Node(Node {
                    range: *start..end + if adler { 4 } else { 0 },
                    kind: NodeKind::Deflate {
                        adler,
                        png: None,
                        lane: classify(&content, *xml, *zlib),
                        content,
                        children: Vec::new(),
                    },
                })
            }
        },
        Kind::Png(chunks) => {
            let (first, last) = (&chunks[0], &chunks[chunks.len() - 1]);
            let range = first.start - 8..last.end + 4;
            if range.len() > limit {
                return Decoded::Skip(range.end);
            }
            let data = png_data(source, chunks);
            if data.len() < 2 {
                return Decoded::Skip(range.end);
            }
            match inflate(&data[2..], limit, waste) {
                Inflated::Done { used, content }
                    if used + 6 == data.len() && has_adler(&data[used + 2..], &content) =>
                {
                    Decoded::Node(Node {
                        range,
                        kind: NodeKind::Deflate {
                            adler: true,
                            png: Some(Png {
                                zlib_header: [data[0], data[1]],
                                chunks: chunks.clone(),
                            }),
                            lane: PIXELS,
                            content,
                            children: Vec::new(),
                        },
                    })
                }
                _ => Decoded::Skip(range.end),
            }
        }
    }
}

/// The zlib data that a PNG spreads over its IDAT chunks.
pub fn png_data(source: &[u8], chunks: &[Range<usize>]) -> Vec<u8> {
    chunks
        .iter()
        .flat_map(|chunk| &source[chunk.clone()])
        .copied()
        .collect()
}

fn has_adler(data: &[u8], content: &[u8]) -> bool {
    data.starts_with(&adler2::adler32_slice(content).to_be_bytes())
}

enum Inflated {
    Done { used: usize, content: Vec<u8> },
    TooLong,
    Invalid,
}

/// Encoders do not write more than this for `content_len` bytes, unless they start a
/// new block every few bytes.
fn most_input(content_len: usize) -> usize {
    content_len + content_len / 4 + (1 << 10)
}

/// Waste for a stream of no use. Blocks without content are especially slow to read.
fn cost(used: usize, content_len: usize) -> usize {
    ATTEMPT + used + content_len + 8 * used.saturating_sub(content_len)
}

fn inflate(data: &[u8], limit: usize, waste: &mut usize) -> Inflated {
    /// Input between two checks
    const SLICE: usize = 1 << 15;
    let mut decoder = Decompress::new(false);
    let mut content = Vec::new();
    let result = loop {
        content.reserve(content.len().clamp(1 << 12, 1 << 22));
        let used = decoder.total_in() as usize;
        let before = content.len();
        if used > most_input(before) + SLICE {
            break Inflated::Invalid;
        }
        let input = &data[used..data.len().min(used + SLICE)];
        match decoder.decompress_vec(input, &mut content, FlushDecompress::None) {
            Ok(Status::StreamEnd) if content.len() <= limit => {
                let used = decoder.total_in() as usize;
                if used <= limit {
                    content.shrink_to_fit();
                    return Inflated::Done { used, content };
                }
                break Inflated::TooLong;
            }
            Ok(_) if content.len() > limit => break Inflated::TooLong,
            Ok(_) if decoder.total_in() as usize == used && content.len() == before => {
                break Inflated::TooLong; // needs more data than there is
            }
            Ok(_) => {}
            Err(_) => break Inflated::Invalid,
        }
    };
    *waste = waste.saturating_sub(cost(decoder.total_in() as usize, content.len()));
    result
}

const TEXT: u8 = 1;
const XML: u8 = 2;
const FONTS: u8 = 3;
const PIXELS: u8 = 4;
const BINARY: u8 = 5;

/// The lane for the content of a stream. Only affects size.
pub fn classify(content: &[u8], xml: bool, pdf: bool) -> u8 {
    if xml || content.starts_with(b"<?xml") {
        return XML;
    }
    let start = &content[..content.len().min(4096)];
    let printable = start
        .iter()
        .filter(|&&b| matches!(b, b'\t' | b'\n' | b'\r' | b' '..=b'~'))
        .count();
    let font = [&b"\0\x01\0\0"[..], b"true", b"OTTO", b"%!", b"\x01\0\x04"]
        .iter()
        .any(|magic| start.starts_with(magic));
    if font {
        FONTS
    } else if printable * 100 >= start.len() * 92 {
        TEXT
    } else if pdf {
        PIXELS
    } else {
        BINARY
    }
}
