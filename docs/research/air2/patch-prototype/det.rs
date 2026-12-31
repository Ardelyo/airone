//! The dictionary ("base view") is made only of raw ranges and inflated DEFLATE streams of
//! the old file, listed in the patch. What did not change is copied from the old raw bytes.
use crate::common::*;
use airone_core::{emit, plan::{Node, NodeKind}, rebuild::*, recipe::*, unwrap::{self, Item, ItemKind}};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io::{Read, Write}, ops::Range};

// ---------------------------------------------------------------- access to the old file
pub trait At: Send + Sync { fn read_at(&self, buf: &mut [u8], at: u64); fn size(&self) -> u64; }
impl At for [u8] { fn read_at(&self, b: &mut [u8], at: u64) { b.copy_from_slice(&self[at as usize..at as usize + b.len()]) } fn size(&self) -> u64 { self.len() as u64 } }
impl At for std::fs::File { fn read_at(&self, b: &mut [u8], at: u64) { std::os::unix::fs::FileExt::read_exact_at(self, b, at).unwrap() } fn size(&self) -> u64 { self.metadata().unwrap().len() } }
pub struct Span<'a, B: At + ?Sized> { src: &'a B, at: u64, end: u64 }
impl<B: At + ?Sized> Read for Span<'_, B> { fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> { let n = b.len().min((self.end - self.at) as usize); self.src.read_at(&mut b[..n], self.at); self.at += n as u64; Ok(n) } }
/// Data of consecutive IDAT chunks without the zlib header
struct Idat<R: Read> { src: R, left: usize, skip: usize, first: bool }
impl<R: Read> Read for Idat<R> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        while self.left == 0 {
            let mut h = [0; 12]; let from = if self.first { 4 } else { 0 }; self.first = false;
            if self.src.read_exact(&mut h[from..]).is_err() { return Ok(0) }
            self.left = u32::from_be_bytes(h[4..8].try_into().unwrap()) as usize;
            while self.skip > 0 && self.left > 0 { let mut x = [0]; self.src.read_exact(&mut x)?; self.skip -= 1; self.left -= 1; }
        }
        let m = b.len().min(self.left); let n = self.src.read(&mut b[..m])?; self.left -= n; Ok(n)
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)] pub struct Step { png: bool, off: u64, len: u64 }
/// `len` bytes from position `from` of what `path` leads to; an empty path is the file itself.
#[derive(Clone, PartialEq, Eq, Hash, Debug)] pub struct Seg { path: Vec<Step>, from: u64, len: u64 }

/// Produces the segments of the base view in order; the same code runs in writer and reader.
pub struct View<'a, B: At + ?Sized> { src: &'a B, open: Option<(Vec<Step>, u64, Box<dyn Read + 'a>)>, parent: Option<(Vec<Step>, std::sync::Arc<Vec<u8>>)>, pub inflated: u64 }
struct Shared(std::sync::Arc<Vec<u8>>, usize, usize);
impl Read for Shared { fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> { let n = b.len().min(self.2 - self.1); b[..n].copy_from_slice(&self.0[self.1..self.1 + n]); self.1 += n; Ok(n) } }
impl<'a, B: At + ?Sized> View<'a, B> {
    pub fn new(src: &'a B) -> Self { Self { src, open: None, parent: None, inflated: 0 } }
    fn stream(&mut self, path: &[Step]) -> Box<dyn Read + 'a> {
        let (last, up) = path.split_last().unwrap();
        let raw: Box<dyn Read + 'a> = if up.is_empty() { Box::new(std::io::BufReader::with_capacity(1 << 16, Span { src: self.src, at: last.off, end: last.off + last.len })) } else {
            if self.parent.as_ref().is_none_or(|p| p.0 != up) { let mut v = Vec::new(); self.stream(up).read_to_end(&mut v).unwrap(); self.inflated += v.len() as u64; self.parent = Some((up.to_vec(), v.into())); }
            Box::new(Shared(self.parent.as_ref().unwrap().1.clone(), last.off as usize, (last.off + last.len) as usize)) };
        if last.png { Box::new(flate2::read::DeflateDecoder::new(Idat { src: raw, left: 0, skip: 2, first: true })) } else { Box::new(flate2::read::DeflateDecoder::new(raw)) }
    }
    pub fn read(&mut self, s: &Seg, out: &mut Vec<u8>) {
        let at = out.len(); out.resize(at + s.len as usize, 0);
        if s.path.is_empty() { self.src.read_at(&mut out[at..], s.from); return }
        let (mut pos, mut r) = match self.open.take() { Some((p, pos, r)) if p == s.path && pos <= s.from => (pos, r), _ => (0, self.stream(&s.path)) };
        std::io::copy(&mut (&mut r).take(s.from - pos), &mut std::io::sink()).unwrap();
        r.read_exact(&mut out[at..]).unwrap(); self.inflated += s.from + s.len - pos; pos = s.from + s.len;
        self.open = Some((s.path.clone(), pos, r));
    }
}
// ---------------------------------------------------------------- finding what is the same
fn gear() -> &'static [u64; 256] { static G: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new(); G.get_or_init(|| { let mut x = 0x9e3779b97f4a7c15u64; std::array::from_fn(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x.wrapping_mul(0x2545f4914f6cdd1d) }) }) }
const W: usize = 32;
/// Matches of at least 32 bytes in `new`: (new, old, len), in order, without overlap
pub fn matches(old: &[u8], new: &[u8]) -> Vec<(usize, usize, usize)> {
    let g = gear(); let mut out: Vec<(usize, usize, usize)> = Vec::new();
    if old.len() < W || new.len() < W { return out }
    let step = (old.len() >> 22).next_power_of_two().max(W);
    let bits = log2(old.len() / step).max(10) + 1; let shift = 64 - bits;
    let mut table = vec![0u64; 1 << bits]; let slot = |h: u64| (h.wrapping_mul(0x9e3779b97f4a7c15) >> shift) as usize;
    for b in 0..(old.len() - W) / step + 1 {
        let h = old[b * step..b * step + W].iter().fold(0u64, |h, &x| (h << 2).wrapping_add(g[x as usize]));
        let e = &mut table[slot(h)]; if *e == 0 { *e = (b as u64 + 1) << 32 | h >> 32; }
    }
    let (mut i, mut done, mut h, mut fill) = (0usize, 0usize, 0u64, 0usize);
    while i < new.len() {
        h = (h << 2).wrapping_add(g[new[i] as usize]); i += 1; fill += 1;
        if fill < W { continue }
        let e = table[slot(h)];
        if e == 0 || e as u32 != (h >> 32) as u32 { continue }
        let (mut o, mut n) = (((e >> 32) as usize - 1) * step, i - W);
        if old[o..o + W] != new[n..i] { continue }
        let mut end = i; let d = o as isize - n as isize;
        while n > done && o > 0 && old[o - 1] == new[n - 1] { n -= 1; o -= 1; }
        let old_end = (old.len() as isize - d) as usize; let lim = new.len().min(old_end);
        while end + 8 <= lim && old[(end as isize + d) as usize..][..8] == new[end..end + 8] { end += 8 }
        while end < lim && old[(end as isize + d) as usize] == new[end] { end += 1 }
        out.push((n, o, end - n)); done = end; i = end; fill = 0; h = 0;
    }
    out
}
const DENSE: usize = 1 << 14;
fn features(d: &[u8], mut f: impl FnMut(u64, usize)) {
    let g = gear(); let mask = if d.len() <= DENSE { 0xf << 60 } else { 0xffu64 << 56 }; let mut h = 0u64;
    for (i, &b) in d.iter().enumerate() { h = (h << 2).wrapping_add(g[b as usize]); if h & mask == 0 && i >= W - 1 { f(h, i) } }
}
fn hash(d: &[u8]) -> u64 { twox_hash::XxHash64::oneshot(0, d) }
const PIECE: usize = 1 << 20;
#[derive(Default)] struct Old { pieces: Vec<Seg>, of: HashMap<u64, [u32; 4]>, bodies: HashMap<u64, (Vec<Step>, Range<usize>)>, first: HashMap<Vec<Step>, (u32, usize)> }
impl Old {
    fn content(&mut self, path: &[Step], content: &[u8]) {
        let size = if content.len() <= 8 * PIECE { content.len().max(1) } else { PIECE };
        let at = self.pieces.len(); self.first.insert(path.to_vec(), (at as u32, size));
        for from in (0..content.len()).step_by(size) { self.pieces.push(Seg { path: path.to_vec(), from: from as u64, len: size.min(content.len() - from) as u64 }) }
        let of = &mut self.of;
        features(content, |h, i| { let e = of.entry(h).or_insert([u32::MAX; 4]); let p = (at + i / size) as u32; if !e.contains(&p) && let Some(x) = e.iter_mut().find(|x| **x == u32::MAX) { *x = p } });
    }
    fn node(&mut self, n: &Node, pos: usize, src: &[u8], up: &[Step]) {
        self.bodies.entry(hash(&src[n.range.clone()])).or_insert_with(|| (up.to_vec(), n.range.start + pos..n.range.end + pos));
        if let NodeKind::Deflate { adler, png, content, children, .. } = &n.kind {
            let len = n.range.len() - if *adler && png.is_none() { 4 } else { 0 };
            let path = [up, &[Step { png: png.is_some(), off: (pos + n.range.start) as u64, len: len as u64 }]].concat();
            self.content(&path, content);
            for c in children { self.node(c, 0, content, &path) }
        }
    }
    /// Pieces that hold `range` of the content behind `path`
    fn holding(&self, path: &[Step], r: &Range<usize>, need: &mut Vec<u32>) { let (at, size) = self.first[path]; need.extend((r.start / size..=(r.end - 1) / size).map(|i| at + i as u32)) }
    /// Greedy choice of pieces that share content; returns the share of features found
    fn choose(&self, content: &[u8], need: &mut Vec<u32>) -> f64 {
        let mut fs = Vec::new(); features(content, |h, _| fs.push(h));
        let (n, rate) = (fs.len(), if content.len() <= DENSE { 16 } else { 256 }); let mut found = 0;
        fs.retain(|h| self.of.contains_key(h));
        while !fs.is_empty() {
            let mut votes: HashMap<u32, usize> = HashMap::new();
            for h in &fs { for &p in &self.of[h] { if p != u32::MAX { *votes.entry(p).or_default() += 1 } } }
            let (p, v) = votes.into_iter().max_by_key(|&(p, v)| (v, std::cmp::Reverse(p))).unwrap();
            if v * rate < 64 || (v * rate) as u64 * 64 < self.pieces[p as usize].len { break }
            found += v; need.push(p); fs.retain(|h| !self.of[h].contains(&p));
        }
        if n == 0 { 0.0 } else { found as f64 / n as f64 }
    }
}
/// The end of a DEFLATE stream and its content
fn inflate(data: &[u8]) -> Option<(usize, Vec<u8>)> {
    let mut r = flate2::bufread::DeflateDecoder::new(data); let mut v = Vec::new();
    (&mut r).take(1 << 30).read_to_end(&mut v).ok()?; Some((r.total_in() as usize, v))
}
// ---------------------------------------------------------------- writer
enum Piece { Raw(Range<usize>), Copy(usize, usize), Item(Item, usize), Long(Part_) }
pub struct Opt { pub level: i32, pub raw_only: bool, pub window: usize, pub min_copy: usize, pub content: usize, pub split: bool, pub small: usize, pub gap: usize, pub mono: bool }
impl Default for Opt { fn default() -> Self { Self { level: 19, raw_only: false, window: 64 << 20, min_copy: 128, content: 28 << 20, split: false, small: 8 << 20, gap: 32768, mono: false } } }
#[derive(Default, Debug)] pub struct Stats { pub copied: usize, pub raw: usize, pub rebuilt: usize, pub rebuilt_ops: usize, pub view: u64, pub raw_view: u64, pub groups: usize, pub content: usize, pub head: usize, pub skipped: usize, pub corrections: usize, pub t: Vec<(String, f64)> }

pub fn create(old: &[u8], new: &[u8], o: &Opt) -> (Vec<u8>, Stats) {
    unwrap::PATCH.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut st = Stats::default(); let mut t = cpu(); let mut lap = |st: &mut Stats, n: &str| { let c = cpu(); st.t.push((n.into(), c - t)); t = c };
    let all = matches(old, new);
    let big: Vec<_> = all.iter().copied().filter(|m| m.2 >= o.min_copy).collect();
    lap(&mut st, "match");
    let covered = |r: &Range<usize>| -> usize { let i = big.partition_point(|m| m.0 + m.2 <= r.start); big[i..].iter().take_while(|m| m.0 < r.end).map(|m| (m.0 + m.2).min(r.end) - m.0.max(r.start)).sum() };
    let mut tab = Old::default();
    let whole = covered(&(0..new.len())) == new.len();
    if !o.raw_only && !whole { walk(old, |pos, len, f| match f {
        Found::Nodes(ns) => { for n in &ns { tab.node(n, pos, &old[pos..], &[]) } len }
        Found::Long { .. } => { let Some((used, content)) = inflate(&old[pos..]) else { return 0 }; tab.content(&[Step { png: false, off: pos as u64, len: used as u64 }], &content); used }
    }) }
    lap(&mut st, "old");
    // changed streams of the new file, with the pieces of the old one that help
    let mut tops: Vec<(Range<usize>, Vec<Piece>, Vec<u32>)> = Vec::new();
    if !o.raw_only && !whole { walk(new, |pos, len, f| match f {
        Found::Nodes(ns) => {
            let src = &new[pos..pos + len]; let mut changed = Vec::new(); let mut needs = Vec::new();
            for mut n in ns {
                let r = pos + n.range.start..pos + n.range.end;
                if covered(&r) == r.len() { continue }
                let mut need = Vec::new();
                if let Some((up, or)) = tab.bodies.get(&hash(&src[n.range.clone()])) && !up.is_empty() { tab.holding(up, or, &mut need); tops.push((r, vec![], need)); continue }
                prune(&mut n, &tab, &mut need); needs.push((n.range.start, need)); changed.push(n);
            }
            for it in unwrap::unwrap_all(changed, src) {
                let mut need = needs[needs.binary_search_by_key(&it.range.start, |n| n.0).unwrap()].1.clone();
                let r = pos + it.range.start..pos + it.range.end;
                let cost = judge(&it, &tab, &mut need); let u = r.len() - covered(&r);
                if std::env::var("ITEMS").is_ok() { if let ItemKind::Deflate { content, corrections, children, .. } = &it.kind { eprintln!("at {} len {} uncovered {u} est {cost} content {} zstd {} corr {} children {}", r.start, r.len(), content.len(), unwrap::compressed_len(content), corrections.len(), children.len()) } }
                if cost < u { tops.push((r, vec![Piece::Item(it, pos)], need)) }
            }
            len }
        Found::Long { zlib, xml } => {
            let Some((used, _)) = inflate(&new[pos..]) else { return 0 };
            if covered(&(pos..pos + used)) == used { return used }
            let ps = long_parts(&new[pos..], zlib, xml, false);
            let (mut at, mut v, mut cost) = (pos, Vec::new(), 0.0);
            for p in ps { let mut need = Vec::new(); let s = tab.choose(&p.content, &mut need); cost += p.corrections.len() as f64 + (1.0 - s) * unwrap::compressed_len(&p.content) as f64; let r = at..at + p.source_len(); at = r.end; v.push((r, vec![Piece::Long(p)], need)) }
            if at > pos && cost < (at - pos - covered(&(pos..at))) as f64 { tops.extend(v) }
            at - pos }
    }) }
    tops.sort_by_key(|t| t.0.start);
    lap(&mut st, "unwrap");
    // everything as a list of pieces; raw ranges of the old file that help are added
    let mut list: Vec<(Piece, Vec<u32>, usize)> = Vec::new(); // piece, needed, content size
    let mut raws: Vec<(usize, usize, usize)> = Vec::new(); // index in list, old range
    let mut fill = |a: usize, b: usize, list: &mut Vec<(Piece, Vec<u32>, usize)>, need: &[u32]| {
        let mut at = a; let mut i = big.partition_point(|m| m.0 + m.2 <= a);
        let mut raw = |x: usize, y: usize, i: usize, list: &mut Vec<(Piece, Vec<u32>, usize)>| {
            for s in (x..y).step_by(8 << 20) { let e = y.min(s + (8 << 20)); let k = list.len();
                let j = all.partition_point(|m| m.0 + m.2 <= s);
                for m in all[j..].iter().take_while(|m| m.0 < e).filter(|m| m.2 < o.min_copy) { raws.push((k, m.1.saturating_sub(64), (m.1 + m.2 + 64).min(old.len()))) }
                if i > 0 { let p = big[i - 1].1 + big[i - 1].2; raws.push((k, p, (p + (e - s).min(1 << 16) + 64).min(old.len()))) }
                if i < big.len() { let p = big[i].1; raws.push((k, p.saturating_sub((e - s).min(1 << 16) + 64), p)) }
                list.push((Piece::Raw(s..e), need.to_vec(), e - s)) } };
        while at < b {
            if i < big.len() && big[i].0 < b { let m = big[i]; let s = m.0.max(at); if s > at { raw(at, s, i, list) } let e = (m.0 + m.2).min(b); list.push((Piece::Copy(m.1 + s - m.0, e - s), vec![], 0)); at = e; i += 1 }
            else { raw(at, b, i, list); at = b }
        } };
    let mut at = 0;
    let mut all_old: Vec<u32> = Vec::new();
    if tab.pieces.iter().map(|p| p.len as usize).sum::<usize>() <= o.small { let used = |s: &Step| { let r = s.off as usize..(s.off + s.len) as usize; let c: usize = big.iter().filter(|m| m.1 < r.end && m.1 + m.2 > r.start).map(|m| (m.1 + m.2).min(r.end) - m.1.max(r.start)).sum(); c >= r.len() };
        all_old.extend((0..tab.pieces.len() as u32).filter(|&p| !used(&tab.pieces[p as usize].path[0]))) }
    for (r, ps, mut need) in tops { need.extend(&all_old); fill(at, r.start, &mut list, &[]); at = r.end;
        if ps.is_empty() { fill(r.start, r.end, &mut list, &need) }
        for p in ps { let c = match &p { Piece::Item(i, _) => weight(i), Piece::Long(l) => l.content.len() + l.corrections.len(), _ => 0 }; list.push((p, need.clone(), c)) } }
    fill(at, new.len(), &mut list, &[]);
    // raw ranges: merge neighbours, one piece per merged range
    let mut rs: Vec<(usize, usize)> = raws.iter().map(|r| (r.1, r.2)).filter(|r| r.0 < r.1).collect(); rs.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for r in rs { match merged.last_mut() { Some(l) if r.0 <= l.1 + o.gap && r.1 - l.0 <= PIECE => l.1 = l.1.max(r.1), _ => merged.push(r) } }
    let base = tab.pieces.len() as u32; for m in &merged { tab.pieces.push(Seg { path: vec![], from: m.0 as u64, len: (m.1 - m.0) as u64 }) }
    for r in &raws { if r.1 < r.2 { let i = merged.partition_point(|m| m.0 <= r.1) - 1; list[r.0].1.push(base + i as u32) } }
    lap(&mut st, "list");
    // groups
    struct G { lanes: [Vec<u8>; LANES], ops: Vec<Op>, copies: Vec<(usize, usize, usize)>, need: Vec<u32>, built: usize }
    let empty = || G { lanes: Default::default(), ops: vec![], copies: vec![], need: vec![], built: 0 };
    let (mut gs, mut g) = (Vec::new(), empty());
    for (p, need, c) in list {
        let have: usize = g.lanes.iter().map(Vec::len).sum(); let long = matches!(p, Piece::Long(_)); let after = g.ops.first().is_some_and(|x| x.long_part().is_some());
        let copy = matches!(p, Piece::Copy(..));
        if !copy && (have + c > o.content || g.built + c > 56 << 20 || after || (long && !g.ops.is_empty())) { gs.push(std::mem::replace(&mut g, empty())) }
        for n in need { if !g.need.contains(&n) { g.need.push(n) } }
        match p {
            Piece::Copy(o, l) => { g.copies.push((g.ops.len(), o, l)); st.copied += l }
            Piece::Raw(r) => { st.raw += r.len(); g.built += r.len(); g.lanes[0].extend_from_slice(&new[r.clone()]); g.ops.push(Op::Raw { lane: 0, len: r.len() }) }
            Piece::Item(mut i, pos) => { let r = i.range.start + pos..i.range.end + pos; i.range = 0..r.len(); st.rebuilt += r.len(); st.rebuilt_ops += 1; g.built += r.len() + c; let (ops, _) = emit::operations(&new[r], &[i], 0, &mut g.lanes); g.ops.extend(ops) }
            Piece::Long(l) => { st.rebuilt += l.source_len(); st.rebuilt_ops += 1; g.ops.push(l.op()); let x = l.group(); for (a, b) in g.lanes.iter_mut().zip(x.lanes) { a.extend(b) } }
        }
    }
    if !g.ops.is_empty() || !g.copies.is_empty() { gs.push(g) }
    // the base view: every group gets a window of it that only moves forward
    let (mut view, mut lo): (Vec<u32>, usize) = (Vec::new(), 0); let mut win = Vec::new(); let mut far: HashMap<Vec<Step>, u64> = HashMap::new();
    let size = |v: &[u32], t: &Old| v.iter().map(|&p| t.pieces[p as usize].len as usize).sum::<usize>();
    for g in &mut gs {
        // in the order of the old file, so that every stream is inflated once
        g.need.sort_by(|a, b| { let (x, y) = (&tab.pieces[*a as usize], &tab.pieces[*b as usize]); let k = |s: &Seg| (s.path.iter().map(|p| p.off).collect::<Vec<_>>(), s.from); k(x).cmp(&k(y)) });
        for &n in &g.need { if !view[lo..].contains(&n) {
            // mono: a stream that has been read past this point is not inflated again
            let p = &tab.pieces[n as usize]; let e = far.entry(p.path.clone()).or_insert(0u64);
            if o.mono && !p.path.is_empty() && p.from < *e { st.skipped += 1; continue } *e = (*e).max(p.from + p.len); view.push(n) } }
        while size(&view[lo..], &tab) > o.window || (o.split && lo < view.len() && !g.need.contains(&view[lo])) { lo += 1 }
        win.push((lo, view.len()));
    }
    lap(&mut st, "groups");
    // write
    let segs: Vec<Seg> = view.iter().map(|&p| tab.pieces[p as usize].clone()).collect();
    let mut head = Vec::new(); put(&mut head, segs.len() as u64); let mut last = [0i64; 6];
    for s in &segs { put(&mut head, s.path.len() as u64); for (d, p) in s.path.iter().enumerate() { putz(&mut head, p.off as i64 - last[d]); last[d] = (p.off + p.len) as i64; put(&mut head, p.len << 1 | p.png as u64) } if s.path.is_empty() { putz(&mut head, s.from as i64 - last[5]); last[5] = (s.from + s.len) as i64 } else { put(&mut head, s.from) } put(&mut head, s.len) }
    st.view = segs.iter().filter(|s| !s.path.is_empty()).map(|s| s.len).sum(); st.raw_view = segs.iter().filter(|s| s.path.is_empty()).map(|s| s.len).sum();
    let mut out = Vec::new(); out.extend((old.len() as u64).to_le_bytes()); out.extend(Sha256::digest(old)); out.extend((new.len() as u64).to_le_bytes()); out.extend(Sha256::digest(new));
    let zh = zc(&[], &head, 19, false); put(&mut out, head.len() as u64); put(&mut out, zh.len() as u64); out.extend(zh); put(&mut out, gs.len() as u64);
    st.head = out.len(); st.groups = gs.len();
    lap(&mut st, "sha");
    let mut v = Window::new(old);
    for (gi, (g, w)) in gs.iter().zip(&win).enumerate() {
        let mut d = Vec::new(); for l in 0..LANES { d.extend_from_slice(&g.lanes[l]) } st.content += d.len(); st.corrections += g.lanes[7].len();
        let mut r = Vec::new(); let ops = encode(&g.ops); put(&mut r, g.copies.len() as u64); let (mut li, mut lo) = (0, 0i64);
        for &(i, o, l) in &g.copies { put(&mut r, (i - li) as u64); li = i; putz(&mut r, o as i64 - lo); lo = (o + l) as i64; put(&mut r, l as u64) }
        r.extend(ops); d.extend(&r);
        let mut h = Vec::new(); put(&mut h, w.0 as u64); put(&mut h, (w.1 - w.0) as u64); for l in &g.lanes { put(&mut h, l.len() as u64) } put(&mut h, r.len() as u64);
        let base = v.get(&segs, w.0, w.1); if let Ok(p) = std::env::var("DUMP") { std::fs::write(format!("{p}.{gi}.base"), base).unwrap(); std::fs::write(format!("{p}.{gi}.new"), &d).unwrap(); }
        let z = zc(base, &d, o.level, true);
        out.extend(h); put(&mut out, z.len() as u64); out.extend(z);
    }
    lap(&mut st, "zstd");
    (out, st)
}
struct Window<'a, B: At + ?Sized> { view: View<'a, B>, buf: Vec<u8>, lo: usize, hi: usize }
impl<'a, B: At + ?Sized> Window<'a, B> {
    fn new(src: &'a B) -> Self { Self { view: View::new(src), buf: vec![], lo: 0, hi: 0 } }
    fn get(&mut self, segs: &[Seg], lo: usize, hi: usize) -> &[u8] {
        let cut: usize = segs[self.lo..lo.min(self.hi)].iter().map(|s| s.len as usize).sum(); self.buf.drain(..cut); self.lo = lo; self.hi = self.hi.max(lo);
        self.buf.reserve_exact(segs[self.hi..hi].iter().map(|s| s.len as usize).sum());
        for s in &segs[self.hi..hi] { self.view.read(s, &mut self.buf) } self.hi = hi; &self.buf
    }
}
/// Children whose compressed bytes exist in the old file stay compressed.
fn prune(n: &mut Node, t: &Old, need: &mut Vec<u32>) {
    if let NodeKind::Deflate { content, children, .. } = &mut n.kind {
        children.retain_mut(|c| match t.bodies.get(&hash(&content[c.range.clone()])) {
            Some((up, r)) if !up.is_empty() => { t.holding(up, r, need); false }
            _ => { prune(c, t, need); true } });
    }
}
fn judge(i: &Item, t: &Old, need: &mut Vec<u32>) -> usize {
    match &i.kind { ItemKind::Jpeg { lepton, .. } => lepton.len(),
        ItemKind::Deflate { content, corrections, children, .. } => { let s = t.choose(content, need);
            let own = corrections.len() + ((1.0 - s) * unwrap::compressed_len(content) as f64) as usize; if children.is_empty() { return own }
            // the children replace their part of the content, if that is better
            let inside: usize = children.iter().map(|c| c.range.len()).sum(); let kids: usize = children.iter().map(|c| judge(c, t, need)).sum();
            own.min(corrections.len() + kids + ((1.0 - s) * (content.len() - inside) as f64) as usize) } }
}
fn weight(i: &Item) -> usize { match &i.kind { ItemKind::Jpeg { lepton, .. } => lepton.len(), ItemKind::Deflate { content, corrections, children, .. } => content.len() + corrections.len() + children.iter().map(weight).sum::<usize>() } }

// ---------------------------------------------------------------- reader
pub fn apply<B: At + ?Sized>(old: &B, patch: &[u8], out: &mut dyn Write) -> Result<(u64, Vec<(String, f64)>), &'static str> {
    let mut tm = vec![0.0; 5]; let mut t = cpu(); let mut lap = |i: usize, tm: &mut Vec<f64>| { let c = cpu(); tm[i] += c - t; t = c };
    let size = |a: usize| u64::from_le_bytes(patch[a..a + 8].try_into().unwrap());
    if size(0) != old.size() { return Err("this is not the base file (size)") }
    let mut h = Sha256::new(); let mut buf = vec![0; 1 << 16]; let mut at = 0;
    while at < old.size() { let n = buf.len().min((old.size() - at) as usize); old.read_at(&mut buf[..n], at); h.update(&buf[..n]); at += n as u64 }
    if h.finalize()[..] != patch[8..40] { return Err("this is not the base file (hash)") }
    lap(0, &mut tm);
    let mut d = &patch[80..]; let (hl, zl) = (get(&mut d) as usize, get(&mut d) as usize); let head = zd(&[], &d[..zl], hl); d = &d[zl..]; let mut hd = &head[..];
    let n = get(&mut hd) as usize; let mut last = [0i64; 6];
    let segs: Vec<Seg> = (0..n).map(|_| { let k = get(&mut hd) as usize; let path: Vec<Step> = (0..k).map(|i| { let off = last[i] + getz(&mut hd); let l = get(&mut hd); last[i] = off + (l >> 1) as i64; Step { png: l & 1 == 1, off: off as u64, len: l >> 1 } }).collect();
        let from = if k == 0 { last[5] + getz(&mut hd) } else { get(&mut hd) as i64 } as u64; let len = get(&mut hd); if k == 0 { last[5] = (from + len) as i64 } Seg { path, from, len } }).collect();
    let mut w = Window::new(old); let (pool, mut rb) = (thread_pool().unwrap(), Rebuilder::default()); let mut sha = Sha256::new();
    let ng = get(&mut d);
    for _ in 0..ng {
        let (lo, k) = (get(&mut d) as usize, get(&mut d) as usize); let lens: [usize; 9] = std::array::from_fn(|_| get(&mut d) as usize); let zl = get(&mut d) as usize;
        let base = w.get(&segs, lo, lo + k); lap(1, &mut tm);
        let data = zd(base, &d[..zl], lens.iter().sum()); d = &d[zl..]; lap(2, &mut tm);
        let mut g = Group::default(); let mut at = 0; for l in 0..8 { g.lanes[l] = data[at..at + lens[l]].to_vec(); at += lens[l] }
        let mut r = &data[at..]; let nc = get(&mut r); let (mut li, mut lo) = (0, 0i64);
        let copies: Vec<(usize, u64, usize)> = (0..nc).map(|_| { li += get(&mut r) as usize; let o = lo + getz(&mut r); let l = get(&mut r) as usize; lo = o + l as i64; (li, o as u64, l) }).collect();
        g.ops = parse(r, std::array::from_fn(|l| lens[l])).unwrap(); drop(data);
        let outs = if g.ops.is_empty() { vec![] } else { rb.rebuild(&pool, &g).unwrap() }; lap(3, &mut tm);
        let mut c = copies.iter().peekable();
        for i in 0..=outs.len() {
            while let Some(&&(_, o, l)) = c.peek().filter(|c| c.0 == i) { c.next(); let (mut o, mut l) = (o, l); while l > 0 { let n = l.min(buf.len()); old.read_at(&mut buf[..n], o); sha.update(&buf[..n]); out.write_all(&buf[..n]).unwrap(); o += n as u64; l -= n } }
            if i < outs.len() { sha.update(&outs[i]); out.write_all(&outs[i]).unwrap() }
        }
        lap(4, &mut tm);
    }
    if sha.finalize()[..] != patch[48..80] { return Err("the result is wrong") }
    Ok((w.view.inflated, ["check base", "view", "zstd", "rebuild", "write+sha"].iter().map(|s| s.to_string()).zip(tm).collect()))
}
