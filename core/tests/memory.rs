//! Alone in its process, because it looks at the memory of the whole process.
#![cfg(target_os = "linux")]

mod common;

use common::*;

/// The most memory that this process has used so far, in MB.
fn peak() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<usize>()
        .unwrap()
        / 1024
}

#[test]
fn small_files_cannot_use_much_memory() {
    // 65,536 streams of one byte or none. New tables for each one take 11 GB
    let output = try_unpack(include_bytes!("data/tiny_streams.air")).unwrap();
    assert_eq!(output.len(), 1 << 17);
    assert!(peak() < 200, "{} MB for streams", peak());

    // Every JPEG claims to have a header of many MB
    try_unpack(include_bytes!("data/long_headers.air")).unwrap_err();
    assert!(peak() < 200, "{} MB for headers", peak());

    // 30 MB of empty blocks in 33 KB. A list of them takes 2 GB
    let header = b"\x1f\x8b\x08\0\0\0\0\0\0\x03";
    let blocks = [&header[..], &EMPTY_BLOCKS.repeat(6 * MIB), &[3, 0]].concat();
    for data in [&blocks[..], &gzip(&blocks)] {
        round_trip(data);
    }
    assert!(peak() < 700, "{} MB for blocks", peak());
}
