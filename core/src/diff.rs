//! Finds what two files have in common.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    ops::Range,
    sync::OnceLock,
};

use twox_hash::XxHash64;

use crate::{
    base::{Segment, Step},
    plan::{Node, NodeKind},
};

/// Shortest match. The rolling hash covers this many bytes.
const SHORTEST: usize = 32;

/// `len` equal bytes at `old` and `new`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    pub new: usize,
    pub old: usize,
    pub len: usize,
}

impl Match {
    pub fn end(&self) -> usize {
        self.new + self.len
    }

    pub fn old_end(&self) -> usize {
        self.old + self.len
    }
}

fn gear() -> &'static [u64; 256] {
    static GEAR: OnceLock<[u64; 256]> = OnceLock::new();
    GEAR.get_or_init(|| {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        std::array::from_fn(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        })
    })
}

/// The hash of the last 32 bytes, after `byte`.
fn roll(hash: u64, byte: u8) -> u64 {
    (hash << 2).wrapping_add(gear()[usize::from(byte)])
}

/// Matches in the order of `new`, without overlap there. Takes linear time.
pub fn matches(old: &[u8], new: &[u8]) -> Vec<Match> {
    let mut found: Vec<Match> = Vec::new();
    if old.len() < SHORTEST || new.len() < SHORTEST {
        return found;
    }
    // Blocks of `old` at multiples of `step`: number + 1, and half of the hash
    let step = (old.len() >> 22).next_power_of_two().max(SHORTEST);
    let blocks = (old.len() - SHORTEST) / step + 1;
    let bits = (usize::BITS - blocks.leading_zeros()).max(10) + 1;
    let slot = |hash: u64| (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize;
    let mut table = vec![(0u32, 0u32); 1 << bits];
    for block in 0..blocks {
        let data = &old[block * step..][..SHORTEST];
        let hash = data.iter().fold(0, |hash, &byte| roll(hash, byte));
        let entry = &mut table[slot(hash)];
        if entry.0 == 0 {
            *entry = (block as u32 + 1, (hash >> 32) as u32);
        }
    }

    let (mut at, mut hash, mut hashed) = (0, 0, 0);
    let mut done = 0;
    while at < new.len() {
        hash = roll(hash, new[at]);
        at += 1;
        hashed += 1;
        let (block, check) = table[slot(hash)];
        if hashed < SHORTEST || block == 0 || check != (hash >> 32) as u32 {
            continue;
        }
        let (mut from, mut start) = ((block as usize - 1) * step, at - SHORTEST);
        if old[from..from + SHORTEST] != new[start..at] {
            continue;
        }
        let after = common(&old[from + SHORTEST..], &new[at..]);
        while start > done && from > 0 && old[from - 1] == new[start - 1] {
            start -= 1;
            from -= 1;
        }
        at += after;
        found.push(Match {
            new: start,
            old: from,
            len: at - start,
        });
        done = at;
        (hash, hashed) = (0, 0);
    }
    found
}

/// How many bytes at the start are equal.
pub fn common(a: &[u8], b: &[u8]) -> usize {
    let equal = a
        .as_chunks::<16>()
        .0
        .iter()
        .zip(b.as_chunks::<16>().0)
        .take_while(|(a, b)| a == b)
        .count()
        * 16;
    let rest = a[equal..].iter().zip(&b[equal..]);
    equal + rest.take_while(|(a, b)| a == b).count()
}

/// Answers how many bytes of a range are covered.
pub struct Cover {
    /// In order and without overlap, each with the bytes covered before it.
    ranges: Vec<(Range<usize>, usize)>,
}

impl Cover {
    pub fn new(ranges: impl Iterator<Item = Range<usize>>) -> Self {
        let mut sorted: Vec<_> = ranges.collect();
        sorted.sort_by_key(|range| range.start);
        let mut ranges: Vec<(Range<usize>, usize)> = Vec::new();
        for range in sorted {
            match ranges.last_mut() {
                Some((last, _)) if range.start <= last.end => last.end = last.end.max(range.end),
                Some((last, before)) => {
                    let before = *before + last.len();
                    ranges.push((range, before));
                }
                None => ranges.push((range, 0)),
            }
        }
        Self { ranges }
    }

    pub fn len_in(&self, range: &Range<usize>) -> usize {
        self.before(range.end) - self.before(range.start)
    }

    pub fn has(&self, range: &Range<usize>) -> bool {
        self.len_in(range) == range.len()
    }

    fn before(&self, position: usize) -> usize {
        let index = self
            .ranges
            .partition_point(|(range, _)| range.start < position);
        match index.checked_sub(1) {
            None => 0,
            Some(index) => {
                let (range, before) = &self.ranges[index];
                before + position.min(range.end) - range.start
            }
        }
    }
}

/// Content up to this length has 16 times as many features.
const DENSE: usize = 1 << 14;
/// Content over this length is cut into pieces of `PIECE` bytes.
const LONG: usize = 8 << 20;
pub const PIECE: usize = 1 << 20;
/// Pieces that are kept for every feature.
const PLACES: usize = 4;
const NOWHERE: u32 = u32::MAX;
/// Raw bytes between streams are only indexed if there are so many. Fewer of them are
/// found by `matches`, together with their neighbours.
const SHORTEST_GAP: usize = 256;

/// Bytes per feature of `content`.
fn rate(content: &[u8]) -> usize {
    if content.len() <= DENSE { 16 } else { 256 }
}

/// Hashes at places that depend on nothing but the 32 bytes before them.
fn features(content: &[u8], mut each: impl FnMut(u64, usize)) {
    let mask = !(u64::MAX / rate(content) as u64);
    let mut hash = 0;
    for (i, &byte) in content.iter().enumerate() {
        hash = roll(hash, byte);
        if hash & mask == 0 && i >= SHORTEST - 1 {
            each(hash, i);
        }
    }
}

/// Parts of the base file that are wanted for a window.
#[derive(Debug, Clone, Default)]
pub struct Wanted {
    /// Numbers of pieces in the index.
    pub pieces: Vec<u32>,
    pub raw: Vec<Range<usize>>,
}

/// The content of a base file, cut into pieces.
#[derive(Default)]
pub struct Index {
    pub pieces: Vec<Piece>,
    places: HashMap<u64, [u32; PLACES]>,
    /// The pieces that hold a stream in compressed form.
    streams: HashMap<u64, Range<u32>>,
    /// The first piece of the content behind a path, and the size of its pieces.
    first: HashMap<Vec<Step>, (u32, usize)>,
}

pub struct Piece {
    pub segment: Segment,
    /// A stream of the file itself. Its content is in other pieces.
    pub is_compressed: bool,
}

impl Index {
    /// Adds bytes between the streams of the file.
    pub fn add_raw(&mut self, file: &[u8], range: Range<usize>) {
        if range.len() >= SHORTEST_GAP {
            self.add_range(file, range, false);
        }
    }

    fn add_range(&mut self, file: &[u8], range: Range<usize>, is_compressed: bool) {
        for start in range.clone().step_by(PIECE) {
            let end = range.end.min(start + PIECE);
            self.add(Vec::new(), &file[start..end], start, is_compressed);
        }
    }

    /// Adds the content of the stream at the end of `path`.
    pub fn add_content(&mut self, path: &[Step], content: &[u8]) {
        let size = if content.len() <= LONG {
            content.len().max(1)
        } else {
            PIECE
        };
        self.first
            .insert(path.to_vec(), (self.pieces.len() as u32, size));
        for (i, piece) in content.chunks(size).enumerate() {
            self.add(path.to_vec(), piece, i * size, false);
        }
    }

    fn add(&mut self, path: Vec<Step>, content: &[u8], from: usize, is_compressed: bool) {
        let number = self.pieces.len() as u32;
        self.pieces.push(Piece {
            segment: Segment {
                path,
                from: from as u64,
                len: content.len() as u64,
            },
            is_compressed,
        });
        features(content, |hash, _| {
            let places = self.places.entry(hash).or_insert([NOWHERE; PLACES]);
            if !places.contains(&number)
                && let Some(free) = places.iter_mut().find(|place| **place == NOWHERE)
            {
                *free = number;
            }
        });
    }

    /// Adds a stream and all streams in it. `source` is the content behind `path`, from
    /// position `at` on.
    pub fn add_node(&mut self, node: &Node, source: &[u8], at: usize, path: &[Step]) {
        let place = node.range.start + at..node.range.end + at;
        let pieces = match self.first.get(path) {
            _ if path.is_empty() => {
                let first = self.pieces.len() as u32;
                self.add_range(source, node.range.clone(), true);
                first..self.pieces.len() as u32
            }
            Some((first, size)) => {
                let last = (place.end - 1) / size;
                first + (place.start / size) as u32..first + last as u32 + 1
            }
            None => 0..0,
        };
        let stream = hash(&source[node.range.clone()]);
        self.streams.entry(stream).or_insert(pieces);
        let NodeKind::Deflate {
            adler,
            png,
            content,
            children,
            ..
        } = &node.kind
        else {
            return;
        };
        let trailer = if *adler && png.is_none() { 4 } else { 0 };
        let mut path = path.to_vec();
        path.push(Step {
            at: place.start as u64,
            len: (place.len() - trailer) as u64,
            png: png.is_some(),
        });
        self.add_content(&path, content);
        for child in children {
            self.add_node(child, content, 0, &path);
        }
    }

    /// The pieces that have this stream in compressed form.
    pub fn find_stream(&self, stream: &[u8]) -> Option<Range<u32>> {
        self.streams.get(&hash(stream)).cloned()
    }

    /// Chooses pieces that have much in common with `content`, one by one, until the
    /// next one adds little. Returns the share of the content that they have.
    pub fn choose(&self, content: &[u8], wanted: &mut Wanted) -> f64 {
        let rate = rate(content);
        let mut count = 0;
        let mut known: Vec<&[u32; PLACES]> = Vec::new();
        features(content, |hash, _| {
            count += 1;
            known.extend(self.places.get(&hash));
        });
        let mut features_of: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, places) in known.iter().enumerate() {
            for &piece in places.iter().filter(|&&piece| piece != NOWHERE) {
                features_of.entry(piece).or_default().push(i);
            }
        }
        let mut left: HashMap<u32, usize> = HashMap::new();
        let mut queue = BinaryHeap::new();
        for (&piece, features) in &features_of {
            left.insert(piece, features.len());
            queue.push((features.len(), Reverse(piece)));
        }

        let mut found = 0;
        let mut taken = vec![false; known.len()];
        while let Some((votes, Reverse(piece))) = queue.pop() {
            let now = left[&piece];
            if now < votes {
                queue.push((now, Reverse(piece)));
                continue;
            }
            // u64: in a browser usize has 32 bits, and a repeating file overflows them
            let bytes = votes as u64 * rate as u64;
            if bytes < 64 || bytes * 64 < self.pieces[piece as usize].segment.len {
                // Later ones have fewer votes, but may be shorter
                if bytes < 64 {
                    break;
                }
                continue;
            }
            found += votes;
            wanted.pieces.push(piece);
            for &i in &features_of[&piece] {
                if !std::mem::replace(&mut taken[i], true) {
                    for other in known[i].iter().filter(|&&other| other != NOWHERE) {
                        *left.get_mut(other).unwrap() -= 1;
                    }
                }
            }
        }
        if count == 0 {
            0.0
        } else {
            found as f64 / count as f64
        }
    }
}

fn hash(data: &[u8]) -> u64 {
    XxHash64::oneshot(0, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_are_found_and_extended() {
        let mut x = 1u64;
        let old: Vec<u8> = (0..100_000)
            .map(|_| {
                x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                (x >> 56) as u8
            })
            .collect();
        let new = [&old[70_001..90_002], b"new", &old[11..50_013]].concat();
        let found = matches(&old, &new);
        let expected = [(0, 70_001, 20_001), (20_004, 11, 50_002)];
        let expected = expected.map(|(new, old, len)| Match { new, old, len });
        assert_eq!(found, expected);
        assert_eq!(matches(&old, &old)[0].len, old.len());
        assert_eq!(matches(&old[..31], &old), []);
        // Every byte of `new` is in one match at most
        let zeros = vec![0; 10_000];
        let found = matches(&zeros[..100], &zeros);
        assert_eq!(found.iter().map(|m| m.len).sum::<usize>(), 10_000);
    }

    #[test]
    fn covered_bytes_are_counted() {
        let cover = Cover::new([20..30, 5..10, 8..12, 30..31].into_iter());
        for (range, len) in [
            (0..100, 18),
            (6..21, 7),
            (12..20, 0),
            (29..31, 2),
            (3..3, 0),
        ] {
            assert_eq!(cover.len_in(&range), len, "{range:?}");
        }
        assert!(cover.has(&(5..12)) && !cover.has(&(5..13)));
    }

    #[test]
    fn similar_pieces_are_chosen() {
        let text = |seed: usize| -> Vec<u8> {
            (0..3000)
                .flat_map(|i| format!("{} ", (i + seed) * 7919 % 100_003).into_bytes())
                .collect()
        };
        let mut index = Index::default();
        for i in 0..5 {
            index.add_raw(&text(i * 3000), 0..text(i * 3000).len());
        }
        let content = [text(9000), text(3000)[..5000].to_vec(), text(60_000)].concat();
        let mut wanted = Wanted::default();
        let share = index.choose(&content, &mut wanted);
        assert_eq!(wanted.pieces, [3, 1]);
        assert!((0.4..0.65).contains(&share), "{share}");
    }
}
