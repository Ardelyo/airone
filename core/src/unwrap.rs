//! Turns planned streams into content and corrections.

use std::ops::Range;

use preflate_rs::{PreflateConfig, PreflateStreamProcessor};
use rayon::prelude::*;

use crate::{
    catch_panic, jpeg,
    plan::{Node, NodeKind, Png, png_data},
};

/// A stream in the form in which it is stored. `range` is its place in the parent.
pub struct Item {
    pub range: Range<usize>,
    pub kind: ItemKind,
    /// Estimated bytes saved.
    saved: i64,
}

pub enum ItemKind {
    Deflate {
        adler: bool,
        png: Option<Png>,
        lane: u8,
        content: Vec<u8>,
        corrections: Vec<u8>,
        stream_len: usize,
        children: Vec<Item>,
    },
    Jpeg {
        lepton: Vec<u8>,
        memory_units: usize,
    },
}

/// Streams that cannot be rebuilt or would not get smaller are left out.
pub fn unwrap_all(nodes: Vec<Node>, source: &[u8]) -> Vec<Item> {
    nodes
        .into_par_iter()
        .filter_map(|node| unwrap(node, source))
        .collect()
}

fn unwrap(node: Node, source: &[u8]) -> Option<Item> {
    let original = &source[node.range.clone()];
    match node.kind {
        NodeKind::Jpeg { memory_units } => {
            let lepton = jpeg::encode(original, memory_units)?;
            let saved = original.len() as i64 - lepton.len() as i64;
            (saved > 0).then_some(Item {
                range: node.range,
                kind: ItemKind::Jpeg {
                    lepton,
                    memory_units,
                },
                saved,
            })
        }
        NodeKind::Deflate {
            adler,
            png,
            lane,
            content,
            children,
        } => {
            let trailer = if adler { 4 } else { 0 };
            let corrections = match &png {
                Some(png) => {
                    let data = png_data(source, &png.chunks);
                    find_corrections(&data[2..data.len() - trailer])
                }
                None => find_corrections(&original[..original.len() - trailer]),
            }?;
            let stream_len = match &png {
                Some(png) => png.chunks.iter().map(|c| c.len()).sum::<usize>() - 6,
                None => original.len() - trailer,
            };
            let children = unwrap_all(children, &content);
            let nested: i64 = children.iter().map(|c| c.saved).sum();
            let saved = estimate(&content, &corrections, stream_len)? + nested;
            if !is_worth_it(saved, content.len(), corrections.len(), stream_len) {
                return None;
            }
            Some(Item {
                range: node.range,
                kind: ItemKind::Deflate {
                    adler,
                    png,
                    lane,
                    content,
                    corrections,
                    stream_len,
                    children,
                },
                saved,
            })
        }
    }
}

/// `verify_compression` is off because every group is rebuilt before it is written.
pub fn config() -> PreflateConfig {
    PreflateConfig {
        max_chain_length: preflate_rs::MAX_CHAIN,
        plain_text_limit: crate::plan::STREAM,
        verify_compression: false,
    }
}

fn find_corrections(stream: &[u8]) -> Option<Vec<u8>> {
    catch_panic(|| {
        let mut processor = PreflateStreamProcessor::new(&config());
        let result = processor.decompress(stream).ok()?;
        (processor.is_done() && result.compressed_size == stream.len())
            .then_some(result.corrections)
    })
}

/// Bytes saved if this stream were stored on its own.
pub fn estimate(content: &[u8], corrections: &[u8], stream_len: usize) -> Option<i64> {
    let compressed = zstd::bulk::compress(content, 6).ok()?.len() + corrections.len();
    Some(stream_len as i64 - compressed as i64)
}

/// Small streams may lose a little on their own, because they gain from being
/// compressed together with similar ones.
pub fn is_worth_it(saved: i64, content: usize, corrections: usize, stream_len: usize) -> bool {
    let small =
        stream_len < 1 << 16 && corrections * 12 < stream_len && content * 10 > stream_len * 13;
    small || saved > -(stream_len as i64 / 50)
}
