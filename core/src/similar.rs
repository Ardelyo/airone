//! Finds content that is almost the same as something in the window, and stores only
//! the differences. zstd alone needs a new match after every changed byte.

use std::ops::Range;

use crate::{
    diff::common,
    limits,
    rebuild::Group,
    recipe::{Content, Deflate, JPEG_LANE, LANES, Op},
};

/// Bytes that a hash covers.
const SHORTEST: usize = 12;
/// Longer matches are not told apart. Keeps the time linear.
const LONGEST: usize = 256;
/// Places with the same hash that are compared.
const PLACES: usize = 16;
/// Work for searching per byte of content, on average. Real files need at most a third.
const EFFORT: usize = 128;
/// Regions with fewer changes are left to zstd.
const CHANGES: usize = 8;

/// `len` bytes at `old` and `new`, more than half of them equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Region {
    new: usize,
    old: usize,
    len: usize,
}

/// Every place of the window, by the hash of what is there.
struct Places<'a> {
    old: &'a [u8],
    last: Vec<u32>,
    before: Vec<u32>,
    bits: u32,
}

impl<'a> Places<'a> {
    fn new(old: &'a [u8]) -> Self {
        let bits = (usize::BITS - old.len().leading_zeros()).clamp(12, 24);
        let mut places = Self {
            old,
            last: vec![u32::MAX; 1 << bits],
            before: vec![u32::MAX; old.len()],
            bits,
        };
        for (at, data) in old.windows(SHORTEST).enumerate() {
            let last = &mut places.last[slot(data, bits)];
            places.before[at] = *last;
            *last = at as u32;
        }
        places
    }

    /// The longest match for the start of `new`, as length and place.
    fn search(&self, new: &[u8], expected: usize, compared: &mut usize) -> (usize, usize) {
        let old = self.old;
        let new = &new[..new.len().min(LONGEST)];
        let mut best = (SHORTEST - 1, 0);
        let mut compare = |place: usize| {
            let len = common(&old[place..], new);
            *compared += len + 16;
            if len > best.0 {
                best = (len, place);
            }
            best.0 == new.len()
        };
        if new.len() >= SHORTEST && !(expected < old.len() && compare(expected)) {
            let mut place = self.last[slot(new, self.bits)];
            for _ in 0..PLACES {
                if place == u32::MAX || compare(place as usize) {
                    break;
                }
                place = self.before[place as usize];
            }
        }
        if best.0 < SHORTEST { (0, 0) } else { best }
    }
}

fn slot(data: &[u8], bits: u32) -> usize {
    let read = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
    let mixed = read(0) ^ (read(SHORTEST - 8) >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed.wrapping_mul(0xd6e8_feb8_6659_fd93) >> (64 - bits)) as usize
}

/// Counts equal bytes, and remembers where they were most ahead of the others.
#[derive(Default)]
struct Extent {
    score: isize,
    best: isize,
    len: usize,
}

impl Extent {
    fn step(&mut self, len: usize, is_equal: bool) {
        self.score += if is_equal { 1 } else { -1 };
        if self.score > self.best {
            (self.best, self.len) = (self.score, len);
        }
    }
}

/// Similar regions in the order of `new`, without overlap there. Works like bsdiff by
/// Colin Percival, but with a hash table: it follows one alignment of the files until
/// another one is clearly better, and then extends both towards each other.
fn regions(places: &Places, new: &[u8]) -> Vec<Region> {
    let old = places.old;
    let mut found = Vec::new();
    // The alignment is `old = new + shift`, and may point outside of the old data
    let is_equal = |at: usize, shift: usize| old.get(at.wrapping_add(shift)) == Some(&new[at]);
    let (mut at, mut len, mut place, mut shift) = (0, 0, 0, 0usize);
    let mut compared = 0;
    let mut last = Region {
        new: 0,
        old: 0,
        len: 0,
    };
    while at < new.len() {
        // Equal bytes of the current alignment from `at` to `counted`
        at += len;
        let (mut score, mut counted) = (0, at);
        while at < new.len() {
            (len, place) = places.search(&new[at..], at.wrapping_add(shift), &mut compared);
            if compared / EFFORT > new.len() {
                at = new.len();
                break;
            }
            while counted < at + len {
                score += usize::from(is_equal(counted, shift));
                counted += 1;
            }
            if len > 0 && len == score || len > score + 8 {
                break;
            }
            if counted > at {
                score -= usize::from(is_equal(at, shift));
            } else {
                counted += 1;
            }
            at += 1;
        }
        let is_end = at >= new.len();
        if len == score && !is_end {
            continue;
        }

        at = at.min(new.len());
        let gap = at - last.new;
        compared += 2 * gap;
        let mut forward = Extent::default();
        for i in 0..gap.min(old.len() - last.old) {
            forward.step(i + 1, old[last.old + i] == new[last.new + i]);
        }
        let mut backward = Extent::default();
        if !is_end {
            for i in 1..=gap.min(place) {
                backward.step(i, old[place - i] == new[at - i]);
            }
        }
        let (mut before, mut after) = (forward.len, backward.len);
        if before + after > gap {
            // Both claim some bytes. Cut where the sum is best, and as late as possible:
            // the next step then does not look at a long run again
            let overlap = before + after - gap;
            let (start, mut score, mut best, mut cut) = (before - overlap, 0, 0, 0);
            for i in 0..overlap {
                let byte = new[last.new + start + i];
                score += isize::from(old[last.old + start + i] == byte);
                score -= isize::from(old[place - after + i] == byte);
                if score >= best {
                    (best, cut) = (score, i + 1);
                }
            }
            before = start + cut;
            after -= cut;
        }
        if before > 0 {
            found.push(Region {
                len: before,
                ..last
            });
        }
        last = Region {
            new: at - after,
            old: place - after,
            len: 0,
        };
        shift = place.wrapping_sub(at);
    }
    found
}

/// The same group with ADD operations for the regions of `window` that are similar to
/// its content. Returns `None` if there are none.
pub fn with_adds(group: &Group, window: &[u8]) -> Option<Group> {
    let content = &group.lanes[..usize::from(JPEG_LANE)];
    let places = Places::new(window);
    let empty = content.iter().rposition(|lane| lane.is_empty());
    let mut lanes = group.lanes.clone();
    lanes[..content.len()].iter_mut().for_each(Vec::clear);
    let mut writer = Writer {
        group,
        window,
        regions: content.iter().map(|lane| regions(&places, lane)).collect(),
        done: [0; LANES],
        lanes,
        // Differences are mostly zeros and compress best among themselves
        differences: empty.unwrap_or(content.len() - 1) as u8,
        has_adds: false,
    };
    let ops = writer.operations(&group.ops, 1);
    writer.has_adds.then_some(Group {
        lanes: writer.lanes,
        ops,
    })
}

struct Writer<'a> {
    group: &'a Group,
    window: &'a [u8],
    /// For each lane. Those that are done are removed from the front.
    regions: Vec<Vec<Region>>,
    done: [usize; LANES],
    lanes: [Vec<u8>; LANES],
    differences: u8,
    has_adds: bool,
}

impl Writer<'_> {
    fn operations(&mut self, ops: &[Op], depth: usize) -> Vec<Op> {
        let mut out = Vec::new();
        for op in ops {
            match op {
                Op::Raw { lane, len } => self.content(*lane, *len, &mut out),
                Op::Deflate(d) => {
                    let content = self.stream(d, depth);
                    out.push(Op::Deflate(Deflate {
                        content,
                        ..d.clone()
                    }));
                }
                // The content of a PNG stream cannot be nested
                Op::Png { stream, .. } => {
                    if let Content::Lane(lane) = stream.content {
                        let range = self.take(lane, stream.content_len);
                        self.copy(lane, range);
                    }
                    out.push(op.clone());
                }
                _ => out.push(op.clone()),
            }
        }
        out
    }

    fn stream(&mut self, d: &Deflate, depth: usize) -> Content {
        match &d.content {
            Content::Nested(ops) => Content::Nested(self.operations(ops, depth + 1)),
            Content::Lane(lane) if depth == limits::DEPTH => {
                let range = self.take(*lane, d.content_len);
                self.copy(*lane, range);
                Content::Lane(*lane)
            }
            Content::Lane(lane) => {
                let mut ops = Vec::new();
                self.content(*lane, d.content_len, &mut ops);
                match ops[..] {
                    [] | [Op::Raw { .. }] => Content::Lane(*lane),
                    _ => Content::Nested(ops),
                }
            }
        }
    }

    fn take(&mut self, lane: u8, len: usize) -> Range<usize> {
        let done = &mut self.done[usize::from(lane)];
        *done += len;
        *done - len..*done
    }

    fn copy(&mut self, lane: u8, range: Range<usize>) {
        let lane = usize::from(lane);
        self.lanes[lane].extend_from_slice(&self.group.lanes[lane][range]);
    }

    fn content(&mut self, lane: u8, len: usize, out: &mut Vec<Op>) {
        let mut rest = self.take(lane, len);
        let source = &self.group.lanes[usize::from(lane)];
        let regions = std::mem::take(&mut self.regions[usize::from(lane)]);
        let first = regions.partition_point(|region| region.new + region.len <= rest.start);
        for region in regions[first..].iter().take_while(|r| r.new < rest.end) {
            let start = region.new.max(rest.start);
            let end = (region.new + region.len).min(rest.end);
            let from = region.old + start - region.new;
            let (new, old) = (&source[start..end], &self.window[from..from + end - start]);
            if count_changes(old, new) < CHANGES {
                continue;
            }
            self.raw(lane, rest.start..start, out);
            let differences = new.iter().zip(old).map(|(new, old)| new.wrapping_sub(*old));
            self.lanes[usize::from(self.differences)].extend(differences);
            out.push(Op::Add {
                lane: self.differences,
                from,
                len: new.len(),
            });
            self.has_adds = true;
            rest.start = end;
        }
        self.raw(lane, rest, out);
        self.regions[usize::from(lane)] = regions;
    }

    fn raw(&mut self, lane: u8, range: Range<usize>, out: &mut Vec<Op>) {
        if !range.is_empty() {
            let len = range.len();
            self.copy(lane, range);
            out.push(Op::Raw { lane, len });
        }
    }
}

/// How many runs of different bytes there are.
fn count_changes(old: &[u8], new: &[u8]) -> usize {
    let mut was_equal = true;
    let starts = old.iter().zip(new).filter(|(old, new)| {
        let is_start = old != new && was_equal;
        was_equal = old == new;
        is_start
    });
    starts.count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize) -> Vec<u8> {
        let mut x = 1u64;
        let next = |_| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            (x >> 56) as u8
        };
        (0..len).map(next).collect()
    }

    fn check(old: &[u8], new: &[u8]) -> Vec<Region> {
        let found = regions(&Places::new(old), new);
        let mut end = 0;
        for region in &found {
            assert!(region.new >= end && region.len > 0);
            end = region.new + region.len;
            assert!(end <= new.len() && region.old + region.len <= old.len());
        }
        found
    }

    #[test]
    fn changed_bytes_stay_in_one_region() {
        let old = noise(50_000);
        let mut new = old[1000..].to_vec();
        new.iter_mut().step_by(50).for_each(|byte| *byte ^= 85);
        let expected = Region {
            new: 0,
            old: 1000,
            len: 49_000,
        };
        assert_eq!(check(&old, &new).len(), 1);
        assert!(check(&old, &new)[0].len >= expected.len - 50);
        assert_eq!(count_changes(&old[1000..], &new), 980);
    }

    #[test]
    fn moved_parts_are_found() {
        let old = noise(30_000);
        let new = [&old[20_000..], &noise(9)[..], &old[..15_000]].concat();
        let found = check(&old, &new);
        let covered: usize = found.iter().map(|region| region.len).sum();
        assert!(covered >= 25_000 && found.len() <= 3, "{found:?}");
    }

    /// Runs that are longer than the old ones, like more silence or white pixels. They
    /// took minutes when every step looked at the whole run.
    #[test]
    fn longer_runs_are_fast() {
        let started = std::time::Instant::now();
        for period in [1, 3, 14, 700] {
            let run: Vec<u8> = noise(period).into_iter().cycle().take(2 << 20).collect();
            let old = [&noise(5000), &run[..1 << 20], &noise(3000)].concat();
            let new = [b"other", &noise(5000)[..], &run, &noise(3000)].concat();
            let covered: usize = check(&old, &new).iter().map(|region| region.len).sum();
            assert!(covered >= 1 << 20, "{period}: {covered}");
        }
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }

    #[test]
    fn short_and_repetitive_data() {
        let zeros = vec![0; 3 << 20];
        let mut dotted = zeros.clone();
        dotted.iter_mut().step_by(997).for_each(|byte| *byte = 1);
        for old in [&b""[..], b"x", &zeros[..12], &zeros, &dotted] {
            for new in [&b""[..], b"y", &zeros[..13], &zeros, &dotted] {
                check(old, new);
            }
        }
    }
}
