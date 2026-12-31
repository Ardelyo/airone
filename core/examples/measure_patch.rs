//! Makes and applies a patch for every pair of files and prints sizes and times.
//!
//!     cargo run --release --example measure_patch -- [--small] OLD NEW [OLD NEW ...]

use std::{fs, time::Instant};

use airone_core::{
    Mode, pack, pack_patch,
    testing::{Block, BlockKind, Header, PatchHead, Windows, parse_segments},
    unpack_patch,
};

/// Peak memory in MiB, on Linux.
fn peak() -> f64 {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find(|line| line.starts_with("VmHWM"));
    let kib = line.and_then(|line| line.split_whitespace().nth(1)?.parse::<f64>().ok());
    kib.unwrap_or(0.0) / 1024.0
}

/// Work to read the windows, as a multiple of the size of the base file.
fn work(patch: &[u8], mut base: &[u8]) -> f64 {
    let patch = &mut &patch[..];
    Header::read(patch).unwrap();
    let first = Block::read(patch).unwrap().decompress().unwrap();
    let (id, segments) = parse_segments(&first).unwrap();
    let mut windows = Windows::new(&mut base, segments);
    loop {
        let block = Block::read(patch).unwrap();
        if block.kind != BlockKind::PatchGroup {
            return windows.work() as f64 / id.size as f64;
        }
        let (head, _) = PatchHead::read(&block).unwrap();
        windows.get(head.segments, &mut || Ok(())).unwrap();
    }
}

fn main() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let mut mode = Mode::Standard;
    if args.first().is_some_and(|arg| arg == "--small") {
        mode = Mode::Small;
        args.remove(0);
    }
    println!("old\tnew\tfull\tpatch\tmake_s\tmake_mib\tapply_s\tapply_mib\twork\tresult\tfile");
    for pair in args.as_chunks::<2>().0 {
        let (old, new) = (fs::read(&pair[0]).unwrap(), fs::read(&pair[1]).unwrap());
        // A new peak, if the system allows that
        let reset = || fs::write("/proc/self/clear_refs", "5");
        let size = new.len() as u64;
        let mut full = Vec::new();
        pack(&mut &new[..], size, &mut full, mode, &mut |_| Ok(())).unwrap();

        let _ = reset();
        let start = Instant::now();
        let mut patch = Vec::new();
        let made = pack_patch(&old, &new, &mut patch, mode, &mut |_| Ok(()));
        let (make_time, make_peak) = (start.elapsed().as_secs_f64(), peak());

        let _ = reset();
        let start = Instant::now();
        let mut restored = Vec::new();
        let result = match made {
            Err(e) => format!("FAILED: {e}"),
            Ok(None) => "no patch".into(),
            Ok(Some(_)) => {
                let patch = &mut &patch[..];
                match unpack_patch(
                    patch,
                    &mut &old[..],
                    &mut restored,
                    None,
                    &mut |_, _| Ok(()),
                ) {
                    Err(e) => format!("UNPACK FAILED: {e}"),
                    Ok(_) if restored != new => "DIFFERENT".into(),
                    Ok(_) => "ok".into(),
                }
            }
        };
        println!(
            "{}\t{}\t{}\t{}\t{make_time:.3}\t{make_peak:.0}\t{:.3}\t{:.0}\t{:.2}\t{result}\t{}",
            old.len(),
            new.len(),
            full.len(),
            patch.len(),
            start.elapsed().as_secs_f64(),
            peak(),
            if patch.is_empty() {
                0.0
            } else {
                work(&patch, &old)
            },
            pair[1]
        );
    }
}
