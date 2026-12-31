//! JPEG images in Lepton form.

use std::{
    io::{self, Cursor, Write},
    sync::{Condvar, Mutex},
};

use lepton_jpeg::{EnabledFeatures, SingleThreadPool};

use crate::{catch_panic, limits, recipe::MEMORY_UNIT};

static SINGLE_THREAD: SingleThreadPool = SingleThreadPool {};

/// Returns `None` if this image cannot be stored in Lepton form.
pub fn encode(jpeg: &[u8], memory_units: usize) -> Option<Vec<u8>> {
    let features = EnabledFeatures {
        max_jpeg_coefficient_bytes: memory_units as u64 * MEMORY_UNIT,
        ..limited(
            EnabledFeatures::compat_lepton_vector_write(),
            jpeg.len(),
            memory_units,
        )
    };
    let _memory = MEMORY.reserve(memory_units);
    catch_panic(|| {
        let mut lepton = Cursor::new(Vec::new());
        lepton_jpeg::encode_lepton(
            &mut Cursor::new(jpeg),
            &mut lepton,
            &features,
            &SINGLE_THREAD,
        )
        .ok()?;
        Some(lepton.into_inner())
    })
}

/// Returns `None` unless the result has exactly `output_len` bytes.
pub fn decode(lepton: &[u8], output_len: usize, memory_units: usize) -> Option<Vec<u8>> {
    let features = EnabledFeatures {
        max_jpeg_coefficient_bytes: memory_units as u64 * MEMORY_UNIT,
        ..limited(
            EnabledFeatures::compat_lepton_vector_read(),
            output_len,
            memory_units,
        )
    };
    let _memory = MEMORY.reserve(memory_units);
    catch_panic(|| {
        let mut output = Limited {
            data: Vec::new(),
            limit: output_len,
        };
        lepton_jpeg::decode_lepton(
            &mut Cursor::new(lepton),
            &mut output,
            &features,
            &SINGLE_THREAD,
        )
        .ok()?;
        (output.data.len() == output_len).then_some(output.data)
    })
}

/// Allows work and memory in proportion to the length of the JPEG. Otherwise a few
/// bytes could describe a huge empty image, which takes seconds. These limits are part
/// of the format.
fn limited(features: EnabledFeatures, len: usize, units: usize) -> EnabledFeatures {
    let len = len.min(limits::BUILT) as u64;
    EnabledFeatures {
        max_jpeg_file_size: len as u32,
        max_jpeg_pixels: features.max_jpeg_pixels.min(limits::JPEG_PIXELS * len),
        max_jpeg_work_units: features
            .max_jpeg_work_units
            .min(limits::JPEG_WORK * len)
            .min(limits::JPEG_WORK_PER_UNIT * units as u64),
        ..features
    }
}

struct Limited {
    data: Vec<u8>,
    limit: usize,
}

impl Write for Limited {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.limit - self.data.len() {
            return Err(io::Error::other("more output than announced"));
        }
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Coefficients take far more memory than the file, so images that are processed at
/// the same time share one allowance. A single image always fits.
static MEMORY: Allowance = Allowance {
    free: Mutex::new((0, 0)),
    changed: Condvar::new(),
};

struct Allowance {
    /// The process, and how much is free in it. After `fork`, the threads that would
    /// give back their part do not exist in the child, so it starts afresh.
    free: Mutex<(u32, usize)>,
    changed: Condvar,
}

struct Reservation(usize);

impl Allowance {
    fn reserve(&'static self, units: usize) -> Reservation {
        let mut free = self.free.lock().unwrap();
        // A browser has no processes, and no `fork`
        #[cfg(target_family = "wasm")]
        let process = 1;
        #[cfg(not(target_family = "wasm"))]
        let process = std::process::id();
        if free.0 != process {
            *free = (process, (limits::JPEG_MEMORY / MEMORY_UNIT) as usize);
        }
        while free.1 < units {
            free = self.changed.wait(free).unwrap();
        }
        free.1 -= units;
        Reservation(units)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        MEMORY.free.lock().unwrap().1 += self.0;
        MEMORY.changed.notify_all();
    }
}
