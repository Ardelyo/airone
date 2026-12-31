//! The Python module `airone_core`. Sources and outputs are binary file objects, so
//! that Python decides how files are opened and replaced.

use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

use pyo3::{
    create_exception,
    exceptions::{PyException, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyBytes, PyDict},
};

use crate::{Base, BaseId, Error, Mode, Result};

create_exception!(
    airone_core,
    CoreError,
    PyException,
    "An AIR2 operation failed."
);
create_exception!(
    airone_core,
    DamagedError,
    CoreError,
    "The AIR2 file is damaged."
);
create_exception!(
    airone_core,
    TooLargeError,
    CoreError,
    "The original is larger than max_output. The second argument is its size."
);
create_exception!(
    airone_core,
    BaseError,
    CoreError,
    "The AIR2 file is a patch, and its base file is missing or another one. The \
     arguments after the message are the size and SHA-256 of the right one."
);

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        match error {
            // Gives back the exception that a file object raised
            Error::Io(error) => error.into(),
            Error::Damaged(_) => DamagedError::new_err(message),
            Error::TooLarge { original_size } => TooLargeError::new_err((message, original_size)),
            Error::NeedsBase(id) | Error::WrongBase(id) => {
                let (size, sha256) = describe(&id);
                BaseError::new_err((message, size, sha256))
            }
            Error::SourceChanged | Error::Internal(_) => CoreError::new_err(message),
        }
    }
}

/// Size and SHA-256 as Python gets them.
fn describe(id: &BaseId) -> (u64, String) {
    let sha256 = id.sha256.iter().map(|b| format!("{b:02x}")).collect();
    (id.size, sha256)
}

const BUFFER: usize = 1 << 20;

struct Source(Py<PyAny>);

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        Python::attach(|py| {
            let data = self.0.call_method1(py, "read", (buf.len(),))?;
            let data = data
                .bind(py)
                .cast::<PyBytes>()
                .map_err(PyErr::from)?
                .as_bytes();
            if data.len() > buf.len() {
                return Err(io::Error::other("read() returned too much"));
            }
            buf[..data.len()].copy_from_slice(data);
            Ok(data.len())
        })
    }
}

impl Seek for Source {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let (offset, whence) = match to {
            SeekFrom::Start(at) => (at as i64, 0),
            SeekFrom::Current(by) => (by, 1),
            SeekFrom::End(by) => (by, 2),
        };
        Python::attach(|py| {
            let position = self.0.call_method1(py, "seek", (offset, whence))?;
            Ok(position.extract::<u64>(py)?)
        })
    }
}

/// A file object that can seek.
struct BaseFile {
    file: BufReader<Source>,
    size: u64,
    position: u64,
}

impl BaseFile {
    fn new(file: Py<PyAny>) -> io::Result<Self> {
        let mut file = BufReader::with_capacity(1 << 16, Source(file));
        let size = file.seek(SeekFrom::End(0))?;
        Ok(Self {
            file,
            size,
            position: size,
        })
    }
}

impl Base for BaseFile {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&mut self, buf: &mut [u8], at: u64) -> io::Result<()> {
        // Keeps the buffer if `at` is near
        self.file
            .seek_relative(at.wrapping_sub(self.position) as i64)?;
        self.position = at;
        self.file.read_exact(buf)?;
        self.position += buf.len() as u64;
        Ok(())
    }
}

struct Output(Py<PyAny>);

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Python::attach(|py| {
            let written = self.0.call_method1(py, "write", (PyBytes::new(py, buf),))?;
            Ok(written.extract::<usize>(py)?)
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Calls `callback` and lets Ctrl-C through.
fn report(callback: Option<&Py<PyAny>>, done: u64, total: u64) -> Result<()> {
    Python::attach(|py| {
        py.check_signals()?;
        if let Some(callback) = callback {
            callback.call1(py, (done, total))?;
        }
        Ok::<_, PyErr>(())
    })
    .map_err(|error| Error::Io(io::Error::other(error)))
}

/// Read exactly `size` bytes from `src` and write them to `out` as an AIR2 file.
/// `mode` is "standard" or "small". `progress` is called with the number of bytes
/// that are done and `size`. Returns the size of the AIR2 file.
#[pyfunction]
#[pyo3(signature = (src, size, out, mode = "standard", progress = None))]
fn pack(
    py: Python,
    src: Py<PyAny>,
    size: u64,
    out: Py<PyAny>,
    mode: &str,
    progress: Option<Py<PyAny>>,
) -> PyResult<u64> {
    let mode = parse_mode(mode)?;
    py.detach(|| {
        let mut out = BufWriter::with_capacity(BUFFER, Output(out));
        let progress = &mut |done| report(progress.as_ref(), done, size);
        let mut src = BufReader::with_capacity(BUFFER, Source(src));
        let summary = crate::pack(&mut src, size, &mut out, mode, progress)?;
        out.flush()?;
        Ok(summary.packed_size)
    })
}

/// Write `new` to `out` as the changes to `base`; both are bytes. Returns the size of
/// the patch, or None if the limits of the format do not allow one. Then nothing has
/// been written. The other arguments are like those of `pack`.
#[pyfunction]
#[pyo3(signature = (base, new, out, mode = "standard", progress = None))]
fn pack_patch(
    py: Python,
    base: PyBackedBytes,
    new: PyBackedBytes,
    out: Py<PyAny>,
    mode: &str,
    progress: Option<Py<PyAny>>,
) -> PyResult<Option<u64>> {
    let mode = parse_mode(mode)?;
    py.detach(|| {
        let mut out = BufWriter::with_capacity(BUFFER, Output(out));
        let size = new.len() as u64;
        let progress = &mut |done| report(progress.as_ref(), done, size);
        let summary = crate::pack_patch(&base, &new, &mut out, mode, progress)?;
        out.flush()?;
        Ok(summary.map(|summary| summary.packed_size))
    })
}

fn parse_mode(mode: &str) -> PyResult<Mode> {
    match mode {
        "standard" => Ok(Mode::Standard),
        "small" => Ok(Mode::Small),
        _ => Err(PyValueError::new_err(
            "mode must be \"standard\" or \"small\"",
        )),
    }
}

/// Restore the AIR2 file `src` to `out` and return the original size. What was
/// written to `out` is only valid if this returns. `max_output` limits the size.
/// `base` is a file object that can seek. Only patches need it.
#[pyfunction]
#[pyo3(signature = (src, out, max_output = None, progress = None, base = None))]
fn unpack(
    py: Python,
    src: Py<PyAny>,
    out: Py<PyAny>,
    max_output: Option<u64>,
    progress: Option<Py<PyAny>>,
    base: Option<Py<PyAny>>,
) -> PyResult<u64> {
    py.detach(|| {
        let mut out = BufWriter::with_capacity(BUFFER, Output(out));
        let progress = &mut |done, total| report(progress.as_ref(), done, total);
        let mut src = BufReader::with_capacity(BUFFER, Source(src));
        let size = match base {
            Some(base) => {
                let base = &mut BaseFile::new(base).map_err(Error::Io)?;
                crate::unpack_patch(&mut src, base, &mut out, max_output, progress)?
            }
            None => crate::unpack(&mut src, &mut out, max_output, progress)?,
        };
        out.flush()?;
        Ok(size)
    })
}

/// Describe an AIR2 file without restoring it.
#[pyfunction]
fn info<'py>(py: Python<'py>, src: Py<PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let info = py.detach(|| crate::info(&mut BufReader::with_capacity(BUFFER, Source(src))))?;
    let dict = PyDict::new(py);
    dict.set_item("original_size", info.original_size)?;
    dict.set_item("packed_size", info.packed_size)?;
    dict.set_item("groups", info.groups)?;
    dict.set_item("lanes", info.lanes)?;
    dict.set_item("base", info.base.as_ref().map(describe))?;
    Ok(dict)
}

/// Size and SHA-256 (in hexadecimal) of the base file that an AIR2 file needs, or None
/// if it is not a patch.
#[pyfunction]
fn base_id(py: Python, src: Py<PyAny>) -> PyResult<Option<(u64, String)>> {
    let src = &mut BufReader::with_capacity(1 << 16, Source(src));
    let id = py.detach(|| crate::base_id(src))?;
    Ok(id.as_ref().map(describe))
}

/// Whether a file that starts with these bytes (at least 1029) should become AIR2.
#[pyfunction]
fn is_supported(start: &[u8]) -> bool {
    crate::is_supported(start)
}

/// The original size that the header of an AIR2 file (32 bytes) announces.
#[pyfunction]
fn original_size(mut header: &[u8]) -> PyResult<u64> {
    Ok(crate::container::Header::read(&mut header)?.original_size)
}

#[pymodule]
fn airone_core(m: &Bound<PyModule>) -> PyResult<()> {
    // Panics on invalid data are caught and handled, so they should not be printed.
    // This only affects panics of this module.
    std::panic::set_hook(Box::new(|_| {}));
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("CoreError", m.py().get_type::<CoreError>())?;
    m.add("DamagedError", m.py().get_type::<DamagedError>())?;
    m.add("BaseError", m.py().get_type::<BaseError>())?;
    m.add("TooLargeError", m.py().get_type::<TooLargeError>())?;
    m.add("PATCH_FILE_LIMIT", crate::limits::PATCH_FILE)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(pack_patch, m)?)?;
    m.add_function(wrap_pyfunction!(base_id, m)?)?;
    m.add_function(wrap_pyfunction!(unpack, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(original_size, m)?)?;
    m.add_function(wrap_pyfunction!(is_supported, m)?)
}
