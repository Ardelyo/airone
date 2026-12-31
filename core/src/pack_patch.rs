//! Writes a file as the changes to an older version of it.

use std::{borrow::Cow, collections::HashMap, io::Write, ops::Range};

use flate2::bufread::DeflateDecoder;
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    base::{BaseId, Segment, Step, Windows, encode_segments},
    container::{Block, BlockKind, Kind},
    diff::{self, Cover, Index, Match, Wanted, matches},
    emit, limits,
    long::{LongPart, LongParts},
    pack::{Mode, Output, Summary},
    patch_group::{PatchHead, encode_group},
    plan::{self, BUFFER, LongStream, Node, NodeKind},
    rebuild::{Group, Rebuilder, thread_pool},
    recipe::{self, LANES, MEMORY_UNIT, Op, Reference},
    scan,
    similar::with_adds,
    unpack_patch::Copies,
    unwrap,
    unwrap::{Item, ItemKind},
};

/// Shorter matches are left to the compressor.
const SHORTEST_COPY: usize = 128;
/// Raw bytes are cut into pieces of this size.
const RAW: usize = 8 << 20;
/// If all that is not used otherwise has this size at most, all of it is used.
const SMALL: usize = 8 << 20;
/// Bytes of the base file around a match, and in the place of changed bytes.
const AROUND: usize = 64;
const REPLACED: usize = 1 << 16;
/// Raw ranges are joined if so many bytes or fewer are between them.
const GAP: usize = 1 << 15;
/// See `plan::plan`
const MAX_FAILURES: usize = 64;

/// Writes `new` to `out` as a patch for `base`. Returns `None` if that is not possible
/// within the limits of the format; then nothing has been written. `progress` is
/// called with the number of bytes that are done.
pub fn pack_patch(
    base: &[u8],
    new: &[u8],
    out: &mut dyn Write,
    mode: Mode,
    progress: &mut dyn FnMut(u64) -> Result<()>,
) -> Result<Option<Summary>> {
    if base.is_empty() || base.len().max(new.len()) > limits::PATCH_FILE {
        return Ok(None);
    }
    let pool = thread_pool()?;
    let Some(mut draft) = Draft::new(base, new, &pool, &mut || progress(0))? else {
        return Ok(None);
    };
    let copies = draft.groups.iter().flat_map(|group| &group.pieces);
    let copies = copies.filter_map(|(piece, _)| match piece {
        Piece::Copy(copy) => Some(Op::Copy {
            from: copy.old as u64,
            len: copy.len as u64,
        }),
        _ => None,
    });
    if Copies::new(base.len() as u64)
        .take(&copies.collect::<Vec<_>>())
        .is_err()
    {
        return Ok(None);
    }

    // Jumping back in a stream means reading it again from its beginning
    let mut windows = draft.windows(true);
    if !windows.can_be_read(base, &mut || progress(0))? {
        windows = draft.windows(false);
        if !windows.can_be_read(base, &mut || progress(0))? {
            return Ok(None);
        }
    }
    let mut packed = Vec::new();
    let done = draft.write(&windows, &pool, mode, &mut packed, progress)?;
    if !done {
        return Ok(None);
    }
    out.write_all(&packed)?;
    Ok(Some(Summary {
        original_size: new.len() as u64,
        packed_size: packed.len() as u64,
    }))
}

/// A part of the new file, and how it is stored.
enum Piece {
    Copy(Match),
    Raw(Range<usize>),
    /// The range of the item starts at 0. The number is its place in the file.
    Item(Item, usize),
    Long(LongPart, usize),
}

impl Piece {
    fn range(&self) -> Range<usize> {
        match self {
            Piece::Copy(copy) => copy.new..copy.end(),
            Piece::Raw(range) => range.clone(),
            Piece::Item(item, at) => *at..at + item.range.len(),
            Piece::Long(part, at) => *at..at + part.source_len(),
        }
    }

    /// Whether it is taken apart.
    fn is_stream(&self) -> bool {
        matches!(self, Piece::Item(..) | Piece::Long(..))
    }

    fn cost(&self) -> Cost {
        match self {
            Piece::Copy(_) => Cost {
                operations: 1,
                recipe: 21,
                ..Cost::default()
            },
            Piece::Raw(range) => Cost {
                content: range.len(),
                built: range.len(),
                operations: 1,
                recipe: 11,
                ..Cost::default()
            },
            Piece::Item(item, _) => {
                let mut cost = item_cost(item);
                cost.built += item.range.len();
                cost
            }
            Piece::Long(part, _) => Cost {
                content: part.content.len() + part.corrections.len(),
                built: part.source_len(),
                operations: 1,
                ..Cost::default()
            },
        }
    }
}

/// What a group has limits for. These are upper bounds, except for the corrections.
#[derive(Clone, Copy, Default)]
struct Cost {
    content: usize,
    built: usize,
    operations: usize,
    streams: usize,
    recipe: usize,
    memory: u64,
}

impl Cost {
    /// Lower than the limits of the format, because the estimates are not exact.
    const LIMIT: Self = Self {
        content: limits::CONTENT / 8 * 7,
        built: limits::BUILT / 8 * 7,
        operations: limits::OPERATIONS,
        streams: limits::STREAMS,
        recipe: limits::BLOCK,
        memory: limits::JPEG_MEMORY_SUM,
    };

    fn plus(self, other: Self) -> Self {
        Self {
            content: self.content + other.content,
            built: self.built + other.built,
            operations: self.operations + other.operations,
            streams: self.streams + other.streams,
            recipe: self.recipe + other.recipe,
            memory: self.memory + other.memory,
        }
    }

    fn fits(self) -> bool {
        self.content <= Self::LIMIT.content
            && self.built <= Self::LIMIT.built
            && self.operations <= Self::LIMIT.operations
            && self.streams <= Self::LIMIT.streams
            && self.recipe <= Self::LIMIT.recipe
            && self.memory <= Self::LIMIT.memory
    }
}

fn item_cost(item: &Item) -> Cost {
    let own = Cost {
        operations: 2, // and the bytes before it
        streams: 1,
        recipe: 60,
        ..Cost::default()
    };
    match &item.kind {
        ItemKind::Jpeg {
            lepton,
            memory_units,
        } => Cost {
            content: lepton.len(),
            memory: *memory_units as u64 * MEMORY_UNIT,
            ..own
        },
        ItemKind::Deflate {
            png,
            content,
            corrections,
            children,
            ..
        } => {
            let own = Cost {
                content: content.len() + corrections.len(),
                built: content.len(),
                recipe: own.recipe + 4 * png.as_ref().map_or(0, |png| png.chunks.len()),
                ..own
            };
            children.iter().map(item_cost).fold(own, Cost::plus)
        }
    }
}

struct Draft<'a> {
    base: &'a [u8],
    new: &'a [u8],
    /// Parts of the base file that a window can have, and their order in the file.
    segments: Vec<Segment>,
    rank: Vec<u32>,
    groups: Vec<DraftGroup>,
}

#[derive(Default)]
struct DraftGroup {
    pieces: Vec<(Piece, Wanted)>,
    /// Numbers of segments, in the order of the base file.
    segments: Vec<u32>,
}

/// What `walk` finds.
enum Found {
    Nodes(Vec<Node>, usize),
    Long(LongStream),
}

/// Goes through a file as `pack` does. `each` gets a position and what is there. For a
/// long stream it returns how many bytes are done, for nodes that is ignored. It can
/// stop everything by returning `None`.
fn walk(
    data: &[u8],
    check: &mut dyn FnMut() -> Result<()>,
    mut each: impl FnMut(usize, Found) -> Option<usize>,
) -> Result<bool> {
    let pdf = scan::is_pdf(data);
    let (mut waste, mut failures, mut failed_at) = (plan::WASTE, 0, None);
    let mut at = 0;
    while at < data.len() {
        check()?;
        let source = &data[at..data.len().min(at + 2 * BUFFER)];
        let long_streams = failures < MAX_FAILURES && failed_at != Some(at);
        let plan = plan::plan(source, pdf, long_streams, &mut waste);
        if each(at, Found::Nodes(plan.nodes, plan.len)).is_none() {
            return Ok(false);
        }
        at += plan.len;
        if let Some(stream) = plan.long_stream {
            match each(at, Found::Long(stream)) {
                None => return Ok(false),
                Some(0) => {
                    failures += 1;
                    failed_at = Some(at);
                }
                Some(len) => at += len,
            }
        }
    }
    Ok(true)
}

/// Length and content of the DEFLATE stream at the start of `data`. The content has
/// `limit` bytes at most.
fn inflate(data: &[u8], limit: usize) -> std::result::Result<(usize, Vec<u8>), TooLong> {
    let mut decoder = DeflateDecoder::new(data);
    let mut content = Vec::new();
    let result = std::io::Read::take(&mut decoder, limit as u64 + 1);
    match std::io::copy(&mut { result }, &mut content) {
        Ok(_) if content.len() > limit => Err(TooLong),
        Ok(_) => Ok((decoder.total_in() as usize, content)),
        Err(_) => Ok((0, Vec::new())),
    }
}

struct TooLong;

fn content_len(node: &Node) -> usize {
    match &node.kind {
        NodeKind::Jpeg { .. } => 0,
        NodeKind::Deflate {
            content, children, ..
        } => content.len() + children.iter().map(content_len).sum::<usize>(),
    }
}

/// A stream of the new file that is worth taking apart.
struct Changed {
    range: Range<usize>,
    /// Nothing if it stays compressed, but some segments should be in the window.
    pieces: Vec<Piece>,
    wanted: Wanted,
}

impl<'a> Draft<'a> {
    /// Compares the files. Returns `None` if they have too much content.
    fn new(
        base: &'a [u8],
        new: &'a [u8],
        pool: &rayon::ThreadPool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Option<Self>> {
        let all = matches(base, new);
        check()?;
        let copies = all.iter().copied().filter(|m| m.len >= SHORTEST_COPY);
        let copies: Vec<Match> = copies.collect();
        let copied = Cover::new(copies.iter().map(|m| m.new..m.end()));

        let mut index = Index::default();
        let mut changed = Vec::new();
        if !copied.has(&(0..new.len())) {
            let Some(found) = index_base(base, check)? else {
                return Ok(None);
            };
            index = found;
            let Some(found) = find_changed(new, &index, &copied, pool, check)? else {
                return Ok(None);
            };
            changed = found;
        }

        let mut list = List {
            base,
            all: &all,
            copies: &copies,
            index: &index,
            new,
            pieces: Vec::new(),
        };
        let mut done = 0;
        for stream in changed {
            let Range { start, end } = stream.range;
            list.fill(done..start, &Wanted::default());
            if stream.pieces.is_empty() {
                list.fill(start..end, &stream.wanted);
            }
            for piece in stream.pieces {
                list.pieces.push((piece, stream.wanted.clone()));
            }
            done = end;
        }
        list.fill(done..new.len(), &Wanted::default());
        let pieces = list.pieces;

        let used = Cover::new(copies.iter().map(|m| m.old..m.old_end()));
        Ok(Some(Self::group(base, new, pieces, index.pieces, &used)))
    }

    /// Distributes the pieces over groups. `segments` are the pieces of the index.
    fn group(
        base: &'a [u8],
        new: &'a [u8],
        pieces: Vec<(Piece, Wanted)>,
        index: Vec<diff::Piece>,
        used: &Cover,
    ) -> Self {
        let unused = index.iter().enumerate().filter(|(_, piece)| {
            let segment = &piece.segment;
            let (at, len) = match segment.path.first() {
                Some(step) => (step.at, step.len),
                None => (segment.from, segment.len),
            };
            !piece.is_compressed && !used.has(&(at as usize..(at + len) as usize))
        });
        let (unused, lens): (Vec<_>, Vec<_>) = unused
            .map(|(i, piece)| (i as u32, piece.segment.len as usize))
            .unzip();
        let use_all = lens.iter().sum::<usize>() <= SMALL;
        let mut segments: Vec<_> = index.into_iter().map(|piece| piece.segment).collect();

        // Raw ranges that are close together become one segment
        let mut ranges: Vec<_> = pieces.iter().flat_map(|p| p.1.raw.clone()).collect();
        ranges.sort_by_key(|range| (range.start, range.end));
        let mut joined: Vec<Range<usize>> = Vec::new();
        for range in ranges {
            match joined.last_mut() {
                Some(last)
                    if range.end <= last.end
                        || range.start <= last.end + GAP
                            && range.end - last.start <= diff::PIECE =>
                {
                    last.end = last.end.max(range.end);
                }
                _ => joined.push(range),
            }
        }
        let first_raw = segments.len();
        segments.extend(joined.iter().map(|range| Segment {
            path: Vec::new(),
            from: range.start as u64,
            len: range.len() as u64,
        }));

        // In the order of the file, so that every stream is read once if possible
        let mut order: Vec<u32> = (0..segments.len() as u32).collect();
        order.sort_by_cached_key(|&i| {
            let segment = &segments[i as usize];
            let path: Vec<_> = segment.path.iter().map(|step| step.at).collect();
            (path, segment.from, i)
        });
        let mut rank = vec![0; segments.len()];
        for (i, &segment) in order.iter().enumerate() {
            rank[segment as usize] = i as u32;
        }

        let mut groups = Vec::new();
        let mut group = DraftGroup::default();
        let mut cost = Cost::default();
        for (piece, wanted) in pieces {
            let more = piece.cost();
            let is_long = |piece: &Piece| matches!(piece, Piece::Long(..));
            let alone = is_long(&piece) || group.pieces.first().is_some_and(|p| is_long(&p.0));
            if !group.pieces.is_empty() && (alone || !cost.plus(more).fits()) {
                groups.push(std::mem::take(&mut group));
                cost = Cost::default();
            }
            cost = cost.plus(more);
            group.segments.extend(&wanted.pieces);
            group.segments.extend(wanted.raw.iter().map(|range| {
                let at = joined.partition_point(|joined| joined.start <= range.start) - 1;
                (first_raw + at) as u32
            }));
            group.pieces.push((piece, wanted));
        }
        if !group.pieces.is_empty() {
            groups.push(group);
        }
        for group in &mut groups {
            let changes =
                |(piece, _): &(Piece, Wanted)| matches!(piece, Piece::Item(..) | Piece::Long(..));
            if use_all && group.pieces.iter().any(changes) {
                group.segments.extend(&unused);
            }
            group.segments.sort_unstable_by_key(|&i| rank[i as usize]);
            group.segments.dedup();
        }
        Self {
            base,
            new,
            segments,
            rank,
            groups,
        }
    }

    /// Gives every group a window that only moves forward. Without `jump`, no stream is
    /// read again from its beginning.
    fn windows(&self, jump: bool) -> Plan {
        let mut list: Vec<u32> = Vec::new();
        let mut place: HashMap<u32, usize> = HashMap::new();
        let mut read_to: HashMap<&[Step], u64> = HashMap::new();
        let len = |i: u32| self.segments[i as usize].len as usize;
        let (mut first, mut size) = (0, 0);
        let mut ranges = Vec::new();
        for group in &self.groups {
            debug_assert!(group.segments.is_sorted_by_key(|&i| self.rank[i as usize]));
            for &i in &group.segments {
                if place.get(&i).is_some_and(|&at| at >= first) || list.len() == limits::SEGMENTS {
                    continue;
                }
                let segment = &self.segments[i as usize];
                if !segment.path.is_empty() {
                    let read_to = read_to.entry(&segment.path).or_default();
                    if !jump && segment.from < *read_to {
                        continue;
                    }
                    *read_to = segment.from + segment.len;
                }
                place.insert(i, list.len());
                list.push(i);
                size += len(i);
            }
            while size > limits::WINDOW {
                size -= len(list[first]);
                first += 1;
            }
            ranges.push(first..list.len());
        }
        let segments = list.iter().map(|&i| self.segments[i as usize].clone());
        Plan {
            segments: segments.collect(),
            ranges,
        }
    }

    /// Returns whether it worked.
    fn write(
        &mut self,
        plan: &Plan,
        pool: &rayon::ThreadPool,
        mode: Mode,
        out: &mut Vec<u8>,
        progress: &mut dyn FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        let mut output = Output::new(Kind::Patch, self.new.len() as u64, out);
        let id = BaseId {
            size: self.base.len() as u64,
            sha256: Sha256::digest(self.base).into(),
        };
        let list = encode_segments(&id, &plan.segments);
        if list.len() > limits::BLOCK {
            return Ok(false);
        }
        output.write(&Block::compress(BlockKind::Base, &list, 19)?)?;

        let mut source = self.base;
        let mut windows = Windows::new(&mut source, plan.segments.clone());
        let mut rebuilder = Rebuilder::default();
        let mut done = 0;
        for i in 0..self.groups.len() {
            let range = &plan.ranges[i];
            let window = windows.get(range.clone(), &mut || progress(done as u64))?;
            // Without the streams that cannot be written, one after the other
            loop {
                let pieces = &self.groups[i].pieces;
                let group = self.emit(pieces);
                let wrong = if self.fits(&group, window) {
                    let encode =
                        |group: &Group| encode_group(group, range.clone(), window, mode.level());
                    let mut block = encode(&group)?;
                    let other = with_adds(&group, window).filter(|g| self.fits(g, window));
                    if let Some(other) = other {
                        let other = encode(&other)?;
                        if other.data.len() < block.data.len() {
                            block = other;
                        }
                    }
                    let (head, data) = PatchHead::read(&block)?;
                    let written = head.decode(block.codec, data, window, id.size)?;
                    let outputs = rebuilder.try_each(pool, &written);
                    match self.first_wrong(done, &written.ops, &outputs) {
                        Some(at) => pieces.iter().position(|(p, _)| p.range().contains(&at)),
                        None => {
                            output.group(&written, &[block])?;
                            break;
                        }
                    }
                } else {
                    pieces.iter().position(|(piece, _)| piece.is_stream())
                };
                if !wrong.is_some_and(|piece| self.give_up(i, piece)) {
                    return Err(Error::Internal("a group cannot be written".into()));
                }
            }
            if let Some((last, _)) = self.groups[i].pieces.last() {
                done = last.range().end;
            }
            progress(done as u64)?;
        }
        output.finish(&Sha256::digest(self.new).into())?;
        Ok(true)
    }

    /// Where the first operation starts that does not give the bytes of the new file.
    /// `at` is the start of the group.
    fn first_wrong(
        &self,
        mut at: usize,
        ops: &[Op],
        outputs: &[Result<Cow<[u8]>>],
    ) -> Option<usize> {
        ops.iter().zip(outputs).find_map(|(op, output)| {
            let len = op.output_len() as usize;
            let expected = &self.new[at..at + len];
            at += len;
            let is_right = match (op, output) {
                (Op::Copy { from, .. }, _) => self.base[*from as usize..][..len] == *expected,
                (_, Ok(data)) => data[..] == *expected,
                (_, Err(_)) => false,
            };
            (!is_right).then_some(at - len)
        })
    }

    /// Stores a stream as it is in the file. The rest of a long one has to follow.
    fn give_up(&mut self, group: usize, piece: usize) -> bool {
        let (piece, _) = &mut self.groups[group].pieces[piece];
        let was_long = matches!(piece, Piece::Long(..));
        if !piece.is_stream() {
            return false;
        }
        *piece = Piece::Raw(piece.range());
        if was_long {
            for group in &mut self.groups[group + 1..] {
                match &mut group.pieces[0].0 {
                    piece @ Piece::Long(..) => {
                        let continues = matches!(piece, Piece::Long(part, _) if part.continues());
                        if !continues {
                            break;
                        }
                        *piece = Piece::Raw(piece.range());
                    }
                    _ => break,
                }
            }
        }
        true
    }

    /// Whether the group is within the limits.
    fn fits(&self, group: &Group, window: &[u8]) -> bool {
        let reference = Reference {
            base: self.base.len() as u64,
            window: window.len(),
        };
        let content: usize = group.lanes.iter().map(Vec::len).sum();
        let recipe = recipe::encode(&group.ops);
        let lens = std::array::from_fn(|i| group.lanes[i].len());
        content <= limits::CONTENT
            && recipe.len() <= limits::BLOCK
            && recipe::parse(&recipe, lens, Some(reference)).is_ok()
    }

    fn emit(&self, pieces: &[(Piece, Wanted)]) -> Group {
        let mut lanes: [Vec<u8>; LANES] = Default::default();
        let mut ops = Vec::new();
        for (piece, _) in pieces {
            match piece {
                Piece::Copy(copy) => ops.push(Op::Copy {
                    from: copy.old as u64,
                    len: copy.len as u64,
                }),
                Piece::Raw(range) => {
                    lanes[0].extend_from_slice(&self.new[range.clone()]);
                    ops.push(Op::Raw {
                        lane: 0,
                        len: range.len(),
                    });
                }
                Piece::Item(item, _) => {
                    let source = &self.new[piece.range()];
                    let items = std::slice::from_ref(item);
                    ops.extend(emit::operations(source, items, 0, &mut lanes).0);
                }
                Piece::Long(part, _) => {
                    let group = part.group();
                    ops.extend(group.ops);
                    lanes = group.lanes; // it is alone
                }
            }
        }
        Group { lanes, ops }
    }
}

/// The segments of a patch, and those that every group sees.
struct Plan {
    segments: Vec<Segment>,
    ranges: Vec<Range<usize>>,
}

impl Plan {
    fn can_be_read(&self, mut base: &[u8], check: &mut dyn FnMut() -> Result<()>) -> Result<bool> {
        let mut windows = Windows::new(&mut base, self.segments.clone());
        for range in &self.ranges {
            match windows.get(range.clone(), check) {
                Err(Error::Damaged(_)) => return Ok(false),
                result => result?,
            };
        }
        Ok(true)
    }
}

/// Takes the base file apart. Returns `None` if it has too much content.
fn index_base(base: &[u8], check: &mut dyn FnMut() -> Result<()>) -> Result<Option<Index>> {
    let mut index = Index::default();
    let mut room = limits::PATCH_CONTENT;
    let mut done = 0;
    let complete = walk(base, check, |at, found| match found {
        Found::Nodes(nodes, len) => {
            for node in &nodes {
                room = room.checked_sub(content_len(node))?;
                index.add_raw(base, done..at + node.range.start);
                index.add_node(node, &base[at..], at, &[]);
                done = at + node.range.end;
            }
            Some(len)
        }
        Found::Long(_) => {
            let (used, content) = inflate(&base[at..], room).ok()?;
            if used > 0 {
                room -= content.len();
                index.add_raw(base, done..at);
                let step = Step {
                    at: at as u64,
                    len: used as u64,
                    png: false,
                };
                index.add_content(&[step], &content);
                done = at + used;
            }
            Some(used)
        }
    })?;
    index.add_raw(base, done..base.len());
    Ok(complete.then_some(index))
}

/// Takes the new file apart where it is not just copied.
fn find_changed(
    new: &[u8],
    index: &Index,
    copied: &Cover,
    pool: &rayon::ThreadPool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<Vec<Changed>>> {
    let mut changed = Vec::new();
    let mut room = limits::PATCH_CONTENT;
    let complete = walk(new, check, |at, found| match found {
        Found::Nodes(nodes, len) => {
            let source = &new[at..at + len];
            let mut left = Vec::new();
            let mut wanted_by: HashMap<usize, Wanted> = HashMap::new();
            for mut node in nodes {
                room = room.checked_sub(content_len(&node))?;
                let range = at + node.range.start..at + node.range.end;
                if copied.has(&range) {
                    continue;
                }
                if let Some(found) = index.find_stream(&new[range.clone()]) {
                    changed.push(Changed {
                        range,
                        pieces: Vec::new(),
                        wanted: Wanted {
                            pieces: found.collect(),
                            raw: Vec::new(),
                        },
                    });
                    continue;
                }
                let mut wanted = Wanted::default();
                keep_known(&mut node, index, &mut wanted);
                wanted_by.insert(node.range.start, wanted);
                left.push(node);
            }
            for mut item in pool.install(|| unwrap::unwrap_all(left, source, true)) {
                let start = at + item.range.start;
                let range = start..at + item.range.end;
                let mut wanted = wanted_by.remove(&item.range.start).unwrap_or_default();
                let len = estimate(&item, index, &mut wanted);
                if len < range.len() - copied.len_in(&range) {
                    item.range = 0..range.len();
                    changed.push(Changed {
                        range,
                        pieces: vec![Piece::Item(item, start)],
                        wanted,
                    });
                }
            }
            Some(len)
        }
        Found::Long(stream) => {
            let (used, content) = inflate(&new[at..], room).ok()?;
            room -= content.len();
            drop(content);
            if used == 0 || copied.has(&(at..at + used)) {
                return Some(used);
            }
            let mut parts = LongParts::new(stream);
            let (mut end, mut len) = (at, 0);
            let mut found = Vec::new();
            while let Some(part) = parts.next(&new[end..]) {
                let mut wanted = Wanted::default();
                let share = index.choose(&part.content, &mut wanted);
                len += part.corrections.len() + rest(share, unwrap::compressed_len(&part.content));
                let start = end;
                end += part.source_len();
                found.push(Changed {
                    range: start..end,
                    pieces: vec![Piece::Long(part, start)],
                    wanted,
                });
            }
            if len < end - at - copied.len_in(&(at..end)) {
                changed.append(&mut found);
            }
            Some(end - at)
        }
    })?;
    changed.sort_by_key(|stream| stream.range.start);
    Ok(complete.then_some(changed))
}

/// Streams whose compressed bytes are in the base file stay compressed.
fn keep_known(node: &mut Node, index: &Index, wanted: &mut Wanted) {
    if let NodeKind::Deflate {
        content, children, ..
    } = &mut node.kind
    {
        children.retain_mut(|child| {
            let found = index.find_stream(&content[child.range.clone()]);
            let is_new = found.is_none();
            match found {
                Some(found) => wanted.pieces.extend(found),
                None => keep_known(child, index, wanted),
            }
            is_new
        });
    }
}

/// What is left of `len` bytes if a window has this share of them.
fn rest(share: f64, len: usize) -> usize {
    ((1.0 - share) * len as f64) as usize
}

/// About how many bytes the item takes, with the best segments in the window.
fn estimate(item: &Item, index: &Index, wanted: &mut Wanted) -> usize {
    let ItemKind::Deflate {
        content,
        corrections,
        children,
        ..
    } = &item.kind
    else {
        let ItemKind::Jpeg { lepton, .. } = &item.kind else {
            unreachable!()
        };
        return lepton.len();
    };
    let share = index.choose(content, wanted);
    let mut len = rest(share, unwrap::compressed_len(content));
    if !children.is_empty() {
        let inside: usize = children.iter().map(|child| child.range.len()).sum();
        let taken_apart: usize = children
            .iter()
            .map(|child| estimate(child, index, wanted))
            .sum();
        len = len.min(taken_apart + rest(share, content.len() - inside));
    }
    corrections.len() + len
}

/// Collects the pieces of the new file.
struct List<'a> {
    base: &'a [u8],
    new: &'a [u8],
    all: &'a [Match],
    copies: &'a [Match],
    index: &'a Index,
    pieces: Vec<(Piece, Wanted)>,
}

impl List<'_> {
    /// Adds a range that is copied from the base file or stored as it is.
    fn fill(&mut self, range: Range<usize>, wanted: &Wanted) {
        let Range { start: mut at, end } = range;
        let mut i = self.copies.partition_point(|copy| copy.end() <= at);
        while at < end {
            let copy = self.copies.get(i).filter(|copy| copy.new < end);
            let raw_end = copy.map_or(end, |copy| copy.new.max(at));
            self.raw(at..raw_end, i, wanted);
            at = raw_end;
            if let Some(copy) = copy {
                let len = copy.end().min(end) - at;
                let old = copy.old + at - copy.new;
                let piece = Piece::Copy(Match { new: at, old, len });
                self.pieces.push((piece, Wanted::default()));
                at += len;
                i += 1;
            }
        }
    }

    /// Stores bytes before the copy number `next`.
    fn raw(&mut self, range: Range<usize>, next: usize, wanted: &Wanted) {
        for start in range.clone().step_by(RAW) {
            let end = range.end.min(start + RAW);
            let mut wanted = wanted.clone();
            self.index.choose(&self.new[start..end], &mut wanted);

            let mut want = |from: usize, to: usize| {
                let range = from..to.min(self.base.len());
                if !range.is_empty() {
                    wanted.raw.push(range);
                }
            };
            let first = self.all.partition_point(|m| m.end() <= start);
            for found in self.all[first..].iter().take_while(|m| m.new < end) {
                if found.len < SHORTEST_COPY {
                    want(found.old.saturating_sub(AROUND), found.old_end() + AROUND);
                }
            }
            // Probably these bytes replace those after the last copy or before the next
            let len = (end - start).min(REPLACED) + AROUND;
            if let Some(before) = next.checked_sub(1).map(|i| self.copies[i]) {
                want(before.old_end(), before.old_end() + len);
            }
            if let Some(after) = self.copies.get(next) {
                want(after.old.saturating_sub(len), after.old);
            }
            self.pieces.push((Piece::Raw(start..end), wanted));
        }
    }
}
