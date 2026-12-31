//! The AirOne core for browsers. The page passes files in and out through four
//! imported functions, so that large files are never copied as a whole. Every
//! exported function leaves a small JSON text that `result_ptr` and `result_len`
//! point to.
//!
//! A module has one thread and runs in a worker. The page ends the worker after a
//! job, which gives back the memory, and after a crash.

use std::{
    io::{self, Read, Write},
    sync::atomic::{AtomicBool, Ordering},
};

use airone_core::{Base, BaseId, Error, Mode};
use brotli_decompressor::BrotliDecoderParameter;
use liblzma::{read::XzDecoder, stream::Stream};
use sha2::{Digest, Sha256};

/// What an xz decoder may take, as in the Python reader.
const XZ_MEMORY: u64 = 128 << 20;

/// Set when the page could not read or write. Decoders report such a failure like
/// damaged data, which it is not.
static HOST_FAILED: AtomicBool = AtomicBool::new(false);

fn host_failure(what: &str) -> io::Error {
    HOST_FAILED.store(true, Ordering::Relaxed);
    io::Error::other(what.to_owned())
}

/// Files that `host_read` can be asked for.
const SOURCE: u32 = 0;
const BASE: u32 = 1;

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    /// Fills up to `len` bytes of `file` from position `at`, and returns how many, 0
    /// at the end, or -1 if the file cannot be read.
    fn host_read(file: u32, ptr: *mut u8, len: usize, at: f64) -> i32;
    /// Appends to the output. Returns 0 if that failed.
    fn host_write(ptr: *const u8, len: usize) -> i32;
    fn host_progress(done: f64, total: f64);
}

static mut RESULT: Vec<u8> = Vec::new();

fn set_result(json: String) {
    // One thread, and nobody holds a reference across calls
    #[allow(static_mut_refs)]
    unsafe {
        RESULT = json.into_bytes();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn result_ptr() -> *const u8 {
    #[allow(static_mut_refs)]
    unsafe {
        RESULT.as_ptr()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn result_len() -> usize {
    #[allow(static_mut_refs)]
    unsafe {
        RESULT.len()
    }
}

/// A file that the page holds, read from the front.
struct Source {
    file: u32,
    at: u64,
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let got = unsafe { host_read(self.file, buf.as_mut_ptr(), buf.len(), self.at as f64) };
        let got = usize::try_from(got).map_err(|_| host_failure("cannot read the file"))?;
        self.at += got as u64;
        Ok(got)
    }
}

/// The older version of a patch, read at any position.
struct PageBase {
    size: u64,
}

impl Base for PageBase {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&mut self, buf: &mut [u8], at: u64) -> io::Result<()> {
        let mut source = Source { file: BASE, at };
        source.read_exact(buf)
    }
}

/// The output, hashed on the way.
struct Sink {
    sha256: Sha256,
    written: u64,
}

impl Sink {
    fn new() -> Self {
        Self {
            sha256: Sha256::new(),
            written: 0,
        }
    }

    fn done(self) -> String {
        let hash = hex(&self.sha256.finalize());
        format!(
            "{{\"ok\":true,\"size\":{},\"sha256\":\"{hash}\"}}",
            self.written
        )
    }
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if unsafe { host_write(buf.as_ptr(), buf.len()) } == 0 {
            return Err(host_failure("cannot write the result"));
        }
        self.sha256.update(buf);
        self.written += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn failure(kind: &str, message: &str, extra: &str) -> String {
    format!(
        "{{\"ok\":false,\"error\":\"{kind}\",\"message\":\"{}\"{extra}}}",
        escape(message)
    )
}

fn needs(id: &BaseId) -> String {
    format!(
        ",\"baseSize\":{},\"baseSha256\":\"{}\"",
        id.size,
        hex(&id.sha256)
    )
}

fn core_failure(error: Error) -> String {
    let message = error.to_string();
    match error {
        Error::Damaged(_) => failure("damaged", &message, ""),
        Error::TooLarge { original_size } => {
            failure("tooLarge", &message, &format!(",\"size\":{original_size}"))
        }
        Error::NeedsBase(id) => failure("needsBase", &message, &needs(&id)),
        Error::WrongBase(id) => failure("wrongBase", &message, &needs(&id)),
        Error::Io(_) => failure("io", &message, ""),
        Error::SourceChanged | Error::Internal(_) => failure("internal", &message, ""),
    }
}

fn answer(work: impl FnOnce() -> Result<String, Error>) {
    set_result(work().unwrap_or_else(core_failure));
}

fn report(done: u64, total: u64) -> airone_core::Result<()> {
    unsafe { host_progress(done as f64, total as f64) };
    Ok(())
}

fn mode(small: u32) -> Mode {
    if small == 0 {
        Mode::Standard
    } else {
        Mode::Small
    }
}

/// Stores the source of `size` bytes as an AIR2 file.
#[unsafe(no_mangle)]
pub extern "C" fn pack(size: f64, small: u32) {
    answer(|| {
        let mut source = Source {
            file: SOURCE,
            at: 0,
        };
        let mut out = Sink::new();
        let size = size as u64;
        airone_core::pack(&mut source, size, &mut out, mode(small), &mut |done| {
            report(done, size)
        })?;
        Ok(out.done())
    });
}

/// Stores the source as the changes to the base file. Both are read into memory.
/// The result has the error `noPatch` if the format cannot express them.
#[unsafe(no_mangle)]
pub extern "C" fn pack_patch(base_size: f64, size: f64) {
    answer(|| {
        let read = |file, size: f64| -> io::Result<Vec<u8>> {
            let mut data = Vec::new();
            data.try_reserve_exact(size as usize)
                .map_err(|_| io::Error::other("not enough memory"))?;
            Source { file, at: 0 }
                .take(size as u64)
                .read_to_end(&mut data)?;
            Ok(data)
        };
        let base = read(BASE, base_size)?;
        let new = read(SOURCE, size)?;
        let mut out = Sink::new();
        let total = new.len() as u64;
        let summary =
            airone_core::pack_patch(&base, &new, &mut out, Mode::Standard, &mut |done| {
                report(done, total)
            })?;
        Ok(match summary {
            Some(_) => out.done(),
            None => failure("noPatch", "these versions cannot be stored as changes", ""),
        })
    });
}

/// Restores the AIR2 file in the source. `base_size` is below 0 without an older
/// version. `max_output` of 0 or less allows any size.
#[unsafe(no_mangle)]
pub extern "C" fn unpack(base_size: f64, max_output: f64) {
    answer(|| {
        let mut source = Source {
            file: SOURCE,
            at: 0,
        };
        let mut out = Sink::new();
        let limit = (max_output > 0.0).then_some(max_output as u64);
        let progress = &mut |done, total| report(done, total);
        if base_size < 0.0 {
            airone_core::unpack(&mut source, &mut out, limit, progress)?;
        } else {
            let mut base = PageBase {
                size: base_size as u64,
            };
            airone_core::unpack_patch(&mut source, &mut base, &mut out, limit, progress)?;
        }
        Ok(out.done())
    });
}

/// Restores the data of an AIR1 file, which starts at `offset` of the source and has
/// `size` bytes. `codec`: 0 zstd, 1 Brotli, 2 xz. `original` is the size that the
/// file announces.
#[unsafe(no_mangle)]
pub extern "C" fn decode(codec: u32, offset: f64, size: f64, original: f64) {
    set_result(
        match air1(codec, offset as u64, size as u64, original as u64) {
            Ok(out) => out.done(),
            Err(message) if HOST_FAILED.load(Ordering::Relaxed) => failure("io", &message, ""),
            Err(message) => failure("damaged", &message, ""),
        },
    );
}

/// Fails as soon as more arrives than was announced.
struct Limited {
    out: Sink,
    left: u64,
}

impl Write for Limited {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.left = self
            .left
            .checked_sub(buf.len() as u64)
            .ok_or_else(|| io::Error::other("more data than announced"))?;
        self.out.write_all(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn air1(codec: u32, offset: u64, size: u64, original: u64) -> Result<Sink, String> {
    let text = |error: &dyn std::fmt::Display| error.to_string();
    let source = Source {
        file: SOURCE,
        at: offset,
    }
    .take(size);
    let mut out = Limited {
        out: Sink::new(),
        left: original,
    };
    match codec {
        0 => {
            let mut decoder = zstd::stream::read::Decoder::new(source).map_err(|e| text(&e))?;
            decoder.window_log_max(27).map_err(|e| text(&e))?;
            io::copy(&mut decoder, &mut out).map_err(|e| text(&e))?;
        }
        1 => {
            let mut decoder = brotli_decompressor::Decompressor::new(source, 1 << 16);
            // The Python reader has no large windows either
            decoder.set_parameter(BrotliDecoderParameter::BROTLI_DECODER_PARAM_LARGE_WINDOW, 0);
            io::copy(&mut decoder, &mut out).map_err(|e| text(&e))?;
        }
        2 => {
            let stream = Stream::new_stream_decoder(XZ_MEMORY, 0).map_err(|e| text(&e))?;
            io::copy(&mut XzDecoder::new_stream(source, stream), &mut out).map_err(|e| text(&e))?;
        }
        _ => return Err("unknown compression".into()),
    }
    if out.left != 0 {
        return Err("less data than announced".into());
    }
    Ok(out.out)
}
