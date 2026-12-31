use airone_core::{catch_panic, container::*, emit, plan::{self, Node}, rebuild::Group, recipe::*, scan, unwrap::{self, Item}};
use adler2::Adler32;
use preflate_rs::PreflateStreamProcessor;
use zstd_safe::{CCtx, CParameter as C, DCtx, DParameter as D};

pub fn cpu() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    s(u.ru_utime) + s(u.ru_stime)
}
/// Peak resident memory in MiB (reset through /proc/self/clear_refs = 5).
pub fn peak() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let l = s.lines().find(|l| l.starts_with("VmHWM")).unwrap();
    l.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1024.0
}
pub fn reset_peak() { let _ = std::fs::write("/proc/self/clear_refs", "5"); }
pub fn put(out: &mut Vec<u8>, mut v: u64) { while v >= 128 { out.push(v as u8 | 128); v >>= 7; } out.push(v as u8); }
pub fn get(d: &mut &[u8]) -> u64 { let (mut v, mut s) = (0, 0); loop { let b = d[0]; *d = &d[1..]; v |= u64::from(b & 127) << s; s += 7; if b < 128 { return v; } } }
pub fn putz(out: &mut Vec<u8>, v: i64) { put(out, ((v << 1) ^ (v >> 63)) as u64) }
pub fn getz(d: &mut &[u8]) -> i64 { let v = get(d); (v >> 1) as i64 ^ -((v & 1) as i64) }
pub fn log2(n: usize) -> u32 { usize::BITS - n.leading_zeros() }

/// zstd with a prefix. Tables are made large enough to cover prefix and data (`fix`).
pub fn zc(base: &[u8], new: &[u8], level: i32, fix: bool) -> Vec<u8> {
    let mut c = CCtx::create();
    let n = log2(base.len() + new.len()).clamp(17, 31);
    let mut set = |p| { c.set_parameter(p).unwrap(); };
    set(C::CompressionLevel(level)); set(C::WindowLog(n)); set(C::EnableLongDistanceMatching(true));
    set(C::ContentSizeFlag(true)); set(C::ChecksumFlag(false));
    if fix {
        if level >= 16 { set(C::ChainLog((n + 1).min(28))); set(C::HashLog((n - 1).min(25))); }
        else { set(C::HashLog(n.min(26))); set(C::ChainLog(n.min(26))); }
    }
    c.ref_prefix(base).unwrap();
    let mut out = Vec::with_capacity(zstd_safe::compress_bound(new.len()));
    c.compress2(&mut out, new).unwrap();
    out
}
pub fn zd(base: &[u8], p: &[u8], len: usize) -> Vec<u8> {
    let mut d = DCtx::create(); d.set_parameter(D::WindowLogMax(31)).unwrap(); d.ref_prefix(base).unwrap();
    let mut out = Vec::with_capacity(len); d.decompress(&mut out, p).unwrap(); assert!(out.len() == len); out
}

pub enum Found { Nodes(Vec<Node>), Long { zlib: bool, xml: bool } }
/// Walks a file with the planner of the core. `f` gets the position and what is there; for
/// a long stream it returns how many bytes it has handled.
pub fn walk(data: &[u8], mut f: impl FnMut(usize, usize, Found) -> usize) {
    let (pdf, mut pos, mut waste, mut fails) = (scan::is_pdf(data), 0, plan::WASTE, 0);
    while pos < data.len() {
        let p = plan::plan(&data[pos..data.len().min(pos + 2 * plan::BUFFER)], pdf, fails < 64, &mut waste);
        f(pos, p.len, Found::Nodes(p.nodes));
        pos += p.len;
        if let Some(l) = p.long_stream {
            let n = f(pos, 0, Found::Long { zlib: l.zlib, xml: l.xml });
            if n == 0 { fails += 1 }
            pos += n;
        }
    }
}
pub struct Part_ { pub content: Vec<u8>, pub corrections: Vec<u8>, pub stream_len: usize, pub adler: bool, pub part: Part, pub lane: u8 }
/// Content and corrections of a long stream at the start of `data`, part by part.
pub fn long_parts(data: &[u8], zlib: bool, xml: bool, check: bool) -> Vec<Part_> {
    let mut p = PreflateStreamProcessor::new(&unwrap::config());
    let (mut adler, mut pos, mut out) = (Adler32::new(), 0, Vec::<Part_>::new());
    loop {
        let d = &data[pos..data.len().min(pos + plan::STREAM)];
        let Some(r) = catch_panic(|| p.decompress(d).ok()).filter(|r| r.compressed_size > 0) else { return out };
        let content = p.plain_text().text().to_vec();
        if check && !unwrap::is_worth_it(unwrap::compressed_len(&content), content.len(), r.corrections.len(), r.compressed_size) { return out }
        let last = p.is_done();
        adler.write_slice(&content);
        pos += r.compressed_size;
        let has = last && zlib && data[pos..].starts_with(&adler.checksum().to_be_bytes());
        let lane = out.first().map_or_else(|| plan::classify(&content, xml, zlib), |f| f.lane);
        let part = match (out.is_empty(), last) { (true, true) => Part::Whole, (true, false) => Part::First, (false, false) => Part::Middle, _ => Part::Last };
        out.push(Part_ { content, corrections: r.corrections, stream_len: r.compressed_size, adler: has, part, lane });
        if has { pos += 4 }
        if last { return out }
        p.shrink_to_dictionary();
    }
}
impl Part_ {
    pub fn source_len(&self) -> usize { self.stream_len + if self.adler { 4 } else { 0 } }
    pub fn op(&self) -> Op { Op::Deflate(Deflate { adler: self.adler, part: self.part, content_len: self.content.len(), correction_len: self.corrections.len(), stream_len: self.stream_len, content: Content::Lane(self.lane) }) }
    pub fn group(self) -> Group {
        let mut g = Group { ops: vec![self.op()], ..Default::default() };
        g.lanes[self.lane as usize] = self.content; g.lanes[CORRECTION_LANE as usize] = self.corrections; g
    }
}
/// The groups of the AIR2 form (as this version of the core would make them).
pub fn groups(data: &[u8]) -> Vec<Group> {
    let mut out = Vec::new();
    walk(data, |pos, len, found| match found {
        Found::Nodes(nodes) => { if len > 0 { let s = &data[pos..pos + len]; let items: Vec<Item> = unwrap::unwrap_all(nodes, s); out.push(emit::group(s, &items).0); } len }
        Found::Long { zlib, xml } => { let ps = long_parts(&data[pos..], zlib, xml, true); let n = ps.iter().map(|p| p.source_len()).sum(); out.extend(ps.into_iter().map(Part_::group)); n }
    });
    out
}
#[allow(unused)] pub fn unused(_: Block) {}
