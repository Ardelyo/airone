//! Packs and restores every file named on the command line and prints sizes and times.
//!
//!     cargo run --release --example measure -- [--small] FILE...

use std::{fs, time::Instant};

use airone_core::{Mode, pack, unpack};

fn main() {
    let mut mode = Mode::Standard;
    println!("original\tpacked\tpack_s\tunpack_s\tresult\tfile");
    for arg in std::env::args().skip(1) {
        if arg == "--small" {
            mode = Mode::Small;
            continue;
        }
        let data = fs::read(&arg).unwrap();
        let mut packed = Vec::new();
        let start = Instant::now();
        let written = pack(
            &mut &data[..],
            data.len() as u64,
            &mut packed,
            mode,
            &mut |_| Ok(()),
        );
        let pack_time = start.elapsed().as_secs_f64();

        let mut restored = Vec::new();
        let start = Instant::now();
        let read = unpack(&mut &packed[..], &mut restored, None, &mut |_, _| Ok(()));
        let unpack_time = start.elapsed().as_secs_f64();

        let result = match (written, read) {
            (Err(e), _) => format!("PACK FAILED: {e}"),
            (_, Err(e)) => format!("UNPACK FAILED: {e}"),
            _ if restored != data => "DIFFERENT".into(),
            _ => "ok".into(),
        };
        println!(
            "{}\t{}\t{pack_time:.3}\t{unpack_time:.3}\t{result}\t{arg}",
            data.len(),
            packed.len()
        );
    }
}
