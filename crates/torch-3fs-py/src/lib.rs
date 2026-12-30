// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_op_in_unsafe_fn)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use pyo3::IntoPyObjectExt;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{
    PyFileExistsError, PyFileNotFoundError, PyOSError, PyPermissionError, PyRuntimeError,
    PyTimeoutError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyModule, PyTuple, PyType};

use hf3fs_usrbio_sys::{DlopenRawUsrBio, resolve_3fs_mount_point};
use torch_3fs_core::{
    AtomicFileWriter, BatchFileReader, EngineConfig, ReadRange, Torch3fsError, WriteRange,
    existing_probe_path, shutdown_all_engines,
};

fn err_to_py(err: Torch3fsError) -> PyErr {
    match err {
        Torch3fsError::InvalidConfig(msg) => PyValueError::new_err(msg),
        Torch3fsError::InvalidRange(msg) => PyValueError::new_err(msg),
        Torch3fsError::NotOn3fs => PyOSError::new_err(
            "path is not on a mounted 3FS filesystem and fallback_posix is disabled",
        ),
        Torch3fsError::LibraryUnavailable(msg) => PyOSError::new_err(msg),
        Torch3fsError::Io { errno, message } => errno_to_py(errno, message),
        Torch3fsError::SysErrno(errno) => {
            errno_to_py(errno, std::io::Error::from_raw_os_error(errno).to_string())
        }
        Torch3fsError::ResourceExhausted { errno } => {
            errno_to_py(errno, format!("resource exhausted (errno {errno})"))
        }
        Torch3fsError::OverlappingFileRanges => {
            PyValueError::new_err("overlapping file ranges are not allowed")
        }
        Torch3fsError::OverlappingMemoryBuffers => {
            PyValueError::new_err("overlapping memory buffers are not allowed")
        }
        Torch3fsError::RangeOutOfBounds => {
            PyValueError::new_err("read range is outside of file bounds")
        }
        Torch3fsError::ShortWrite { expected, actual } => PyOSError::new_err(format!(
            "short write: expected {expected} bytes, wrote {actual}"
        )),
        Torch3fsError::UnexpectedEof { expected, actual } => PyOSError::new_err(format!(
            "unexpected EOF: expected {expected} bytes, read {actual}"
        )),
        Torch3fsError::IoTimeout => PyTimeoutError::new_err("3FS USRBIO I/O timeout"),
        Torch3fsError::WorkerPoisoned => {
            PyTimeoutError::new_err("3FS USRBIO worker is permanently poisoned")
        }
        Torch3fsError::ShuttingDown => PyRuntimeError::new_err("torch-3fs engine is shutting down"),
        Torch3fsError::ForkViolation { .. } => {
            PyRuntimeError::new_err(format!("{err}; {}", torch_3fs_core::FORK_MIGRATION_HINT))
        }
    }
}

fn errno_to_py(errno: i32, message: String) -> PyErr {
    match errno {
        libc::ENOENT => PyFileNotFoundError::new_err(message),
        libc::EEXIST => PyFileExistsError::new_err(message),
        libc::EACCES | libc::EPERM => PyPermissionError::new_err(message),
        _ => PyOSError::new_err(message),
    }
}

#[pyclass(
    name = "EngineConfig",
    module = "torch_3fs._torch_3fs",
    get_all,
    set_all,
    skip_from_py_object
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyEngineConfig {
    pub num_workers: u32,
    pub iov_bytes: usize,
    pub ior_entries: u32,
    pub slice_bytes: usize,
    pub stream_buffer_bytes: usize,
    pub min_usrbio_bytes: usize,
    pub io_timeout_ms: u64,
    pub shutdown_drain_ms: u64,
    pub fallback_posix: bool,
    pub force_fsync_ioctl: bool,
    pub forbid_read_holes: bool,
    pub numa_node: i32,
    pub lib_path: Option<String>,
}

impl PyEngineConfig {
    fn from_core(cfg: EngineConfig) -> Self {
        Self {
            num_workers: cfg.num_workers,
            iov_bytes: cfg.iov_bytes,
            ior_entries: cfg.ior_entries,
            slice_bytes: cfg.slice_bytes,
            stream_buffer_bytes: cfg.stream_buffer_bytes,
            min_usrbio_bytes: cfg.min_usrbio_bytes,
            io_timeout_ms: cfg.io_timeout_ms,
            shutdown_drain_ms: cfg.shutdown_drain_ms,
            fallback_posix: cfg.fallback_posix,
            force_fsync_ioctl: cfg.force_fsync_ioctl,
            forbid_read_holes: cfg.forbid_read_holes,
            numa_node: cfg.numa_node,
            lib_path: cfg.lib_path.map(|p| p.to_string_lossy().into_owned()),
        }
    }

    fn to_core(&self) -> PyResult<EngineConfig> {
        let cfg = EngineConfig {
            num_workers: self.num_workers,
            iov_bytes: self.iov_bytes,
            ior_entries: self.ior_entries,
            slice_bytes: self.slice_bytes,
            stream_buffer_bytes: self.stream_buffer_bytes,
            min_usrbio_bytes: self.min_usrbio_bytes,
            io_timeout_ms: self.io_timeout_ms,
            shutdown_drain_ms: self.shutdown_drain_ms,
            fallback_posix: self.fallback_posix,
            force_fsync_ioctl: self.force_fsync_ioctl,
            forbid_read_holes: self.forbid_read_holes,
            numa_node: self.numa_node,
            lib_path: self.lib_path.as_ref().map(PathBuf::from),
        };
        cfg.validate().map_err(err_to_py)?;
        Ok(cfg)
    }
}

fn config_from_py(config: Option<PyRef<'_, PyEngineConfig>>) -> PyResult<EngineConfig> {
    match config {
        Some(c) => c.to_core(),
        None => EngineConfig::from_env().map_err(err_to_py),
    }
}

#[pymethods]
impl PyEngineConfig {
    #[new]
    #[pyo3(signature = (
        num_workers=4,
        iov_bytes=33554432,
        ior_entries=1024,
        slice_bytes=4194304,
        stream_buffer_bytes=16777216,
        min_usrbio_bytes=65536,
        io_timeout_ms=60000,
        shutdown_drain_ms=5000,
        fallback_posix=true,
        force_fsync_ioctl=false,
        forbid_read_holes=true,
        numa_node=-1,
        lib_path=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_workers: u32,
        iov_bytes: usize,
        ior_entries: u32,
        slice_bytes: usize,
        stream_buffer_bytes: usize,
        min_usrbio_bytes: usize,
        io_timeout_ms: u64,
        shutdown_drain_ms: u64,
        fallback_posix: bool,
        force_fsync_ioctl: bool,
        forbid_read_holes: bool,
        numa_node: i32,
        lib_path: Option<String>,
    ) -> PyResult<Self> {
        let this = Self {
            num_workers,
            iov_bytes,
            ior_entries,
            slice_bytes,
            stream_buffer_bytes,
            min_usrbio_bytes,
            io_timeout_ms,
            shutdown_drain_ms,
            fallback_posix,
            force_fsync_ioctl,
            forbid_read_holes,
            numa_node,
            lib_path,
        };
        this.to_core()?;
        Ok(this)
    }

    #[classmethod]
    fn from_env(_cls: &Bound<'_, PyType>) -> PyResult<Self> {
        EngineConfig::from_env()
            .map(Self::from_core)
            .map_err(err_to_py)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let cls = py.get_type::<Self>();
        let args = PyTuple::new(
            py,
            vec![
                self.num_workers.into_py_any(py)?,
                self.iov_bytes.into_py_any(py)?,
                self.ior_entries.into_py_any(py)?,
                self.slice_bytes.into_py_any(py)?,
                self.stream_buffer_bytes.into_py_any(py)?,
                self.min_usrbio_bytes.into_py_any(py)?,
                self.io_timeout_ms.into_py_any(py)?,
                self.shutdown_drain_ms.into_py_any(py)?,
                self.fallback_posix.into_py_any(py)?,
                self.force_fsync_ioctl.into_py_any(py)?,
                self.forbid_read_holes.into_py_any(py)?,
                self.numa_node.into_py_any(py)?,
                self.lib_path.clone().into_py_any(py)?,
            ],
        )?;
        let reduced = PyTuple::new(py, vec![cls.into_any().unbind(), args.into_any().unbind()])?;
        Ok(reduced.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "EngineConfig(num_workers={}, iov_bytes={}, ior_entries={}, slice_bytes={}, \
             stream_buffer_bytes={}, min_usrbio_bytes={}, io_timeout_ms={}, \
             shutdown_drain_ms={}, fallback_posix={}, force_fsync_ioctl={}, \
             forbid_read_holes={}, numa_node={}, lib_path={:?})",
            self.num_workers,
            self.iov_bytes,
            self.ior_entries,
            self.slice_bytes,
            self.stream_buffer_bytes,
            self.min_usrbio_bytes,
            self.io_timeout_ms,
            self.shutdown_drain_ms,
            self.fallback_posix,
            self.force_fsync_ioctl,
            self.forbid_read_holes,
            self.numa_node,
            self.lib_path,
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyEngineConfig>>()
            .map(|o| *o == *self)
            .unwrap_or(false)
    }
}

fn config_to_dict<'py>(py: Python<'py>, cfg: &EngineConfig) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("num_workers", cfg.num_workers)?;
    dict.set_item("iov_bytes", cfg.iov_bytes)?;
    dict.set_item("ior_entries", cfg.ior_entries)?;
    dict.set_item("slice_bytes", cfg.slice_bytes)?;
    dict.set_item("stream_buffer_bytes", cfg.stream_buffer_bytes)?;
    dict.set_item("min_usrbio_bytes", cfg.min_usrbio_bytes)?;
    dict.set_item("io_timeout_ms", cfg.io_timeout_ms)?;
    dict.set_item("shutdown_drain_ms", cfg.shutdown_drain_ms)?;
    dict.set_item("fallback_posix", cfg.fallback_posix)?;
    dict.set_item("force_fsync_ioctl", cfg.force_fsync_ioctl)?;
    dict.set_item("forbid_read_holes", cfg.forbid_read_holes)?;
    dict.set_item("numa_node", cfg.numa_node)?;
    dict.set_item(
        "lib_path",
        cfg.lib_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
    )?;
    Ok(dict)
}

fn statvfs_avail_shm() -> Option<u64> {
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c"/dev/shm".as_ptr(), &mut st) };
    (rc == 0).then(|| (st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
}

fn rlimit_nofile() -> Option<u64> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) };
    (rc == 0).then_some(rl.rlim_cur)
}

fn effective_lib_path(explicit: Option<String>) -> Option<PathBuf> {
    if let Some(path) = explicit
        && !path.trim().is_empty()
    {
        return Some(PathBuf::from(path));
    }
    for key in ["TORCH_3FS_LIB_PATH", "LANCE_3FS_LIB_PATH"] {
        if let Ok(value) = std::env::var(key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

#[pyfunction]
#[pyo3(signature = (path=None, lib_path=None))]
fn probe_environment<'py>(
    py: Python<'py>,
    path: Option<String>,
    lib_path: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let lib_path_buf = effective_lib_path(lib_path);
    let (lib_loaded, lib_error, abi_generation) =
        match DlopenRawUsrBio::load(lib_path_buf.as_deref()) {
            Ok(lib) => (true, None, Some(lib.abi_generation().as_str().to_string())),
            Err(err) => (false, Some(err.to_string()), None),
        };
    dict.set_item("lib_loaded", lib_loaded)?;
    dict.set_item("lib_error", lib_error)?;
    dict.set_item("abi_generation", abi_generation)?;

    let mut path_on_3fs = None;
    let mut mount_point = None;
    let mut mount_error = None;
    if let Some(p) = path.as_deref() {
        let target = Path::new(p);
        match existing_probe_path(target) {
            Ok(probe) => match resolve_3fs_mount_point(&probe) {
                Ok(mount) => {
                    path_on_3fs = Some(true);
                    mount_point = Some(mount.to_string_lossy().into_owned());
                }
                Err(hf3fs_usrbio_sys::SysError::NotOn3fs) => {
                    path_on_3fs = Some(false);
                }
                Err(err) => {
                    path_on_3fs = Some(false);
                    mount_error = Some(err.to_string());
                }
            },
            Err(err) => {
                path_on_3fs = Some(false);
                mount_error = Some(err.to_string());
            }
        }
    }
    dict.set_item("path_on_3fs", path_on_3fs)?;
    dict.set_item("mount_point", mount_point)?;
    dict.set_item("mount_error", mount_error)?;
    dict.set_item("shm_avail_bytes", statvfs_avail_shm().unwrap_or(0))?;
    dict.set_item("rlimit_nofile", rlimit_nofile().unwrap_or(0))?;
    dict.set_item(
        "default_config",
        config_to_dict(py, &EngineConfig::default())?,
    )?;

    let mut effective_config_error = None;
    let effective_config = match EngineConfig::from_env() {
        Ok(cfg) => config_to_dict(py, &cfg)?.into_any().unbind(),
        Err(err) => {
            effective_config_error = Some(err.to_string());
            py.None()
        }
    };
    dict.set_item("effective_config", effective_config)?;
    dict.set_item("effective_config_error", effective_config_error)?;
    dict.set_item("core_version", env!("CARGO_PKG_VERSION"))?;
    Ok(dict)
}

#[pyfunction]
fn shutdown_engines() -> PyResult<()> {
    shutdown_all_engines().map_err(err_to_py)
}

#[pyclass(name = "BufferedWriter", module = "torch_3fs._torch_3fs")]
struct PyBufferedWriter {
    inner: Mutex<Option<AtomicFileWriter>>,
}

#[pymethods]
impl PyBufferedWriter {
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(path: String, config: Option<PyRef<'_, PyEngineConfig>>) -> PyResult<Self> {
        let cfg = config_from_py(config)?;
        let writer = AtomicFileWriter::create(Path::new(&path), &cfg).map_err(err_to_py)?;
        Ok(Self {
            inner: Mutex::new(Some(writer)),
        })
    }

    fn write(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<usize> {
        let buf = PyUntypedBuffer::get(data)
            .map_err(|_| PyTypeError::new_err("expected a bytes-like object"))?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("buffer must be C-contiguous"));
        }
        let ptr_addr = buf.buf_ptr() as usize;
        let len = buf.len_bytes();
        // Never hold the MutexGuard (or acquire it) while holding the GIL
        // across `py.detach`: lock inside the detached closure so the guard is
        // released before the GIL is reacquired.
        let result: Result<usize, Option<Torch3fsError>> = py.detach(move || {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(writer) = guard.as_mut() else {
                return Err(None);
            };
            if len == 0 {
                return Ok(0);
            }
            // SAFETY: `buf` keeps the Python buffer alive for the entire
            // detach region; the caller must not mutate it concurrently.
            let slice = unsafe { std::slice::from_raw_parts(ptr_addr as *const u8, len) };
            writer.write_streaming(slice).map_err(Some)
        });
        drop(buf);
        match result {
            Ok(n) => Ok(n),
            Err(None) => Err(PyValueError::new_err("write to closed file")),
            Err(Some(err)) => Err(err_to_py(err)),
        }
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        let result: Result<(), Option<Torch3fsError>> = py.detach(|| {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(writer) = guard.as_mut() else {
                return Err(None);
            };
            writer.flush().map_err(Some)
        });
        match result {
            Ok(()) => Ok(()),
            Err(None) => Err(PyValueError::new_err("flush on closed file")),
            Err(Some(err)) => Err(err_to_py(err)),
        }
    }

    fn tell(&self) -> PyResult<u64> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let writer = guard
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("tell on closed file"))?;
        Ok(writer.tell())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        let Some(mut writer) = taken else {
            return Ok(());
        };
        py.detach(move || {
            let result = writer.finish();
            drop(writer);
            result
        })
        .map_err(err_to_py)
    }

    fn abort(&self, py: Python<'_>) -> PyResult<()> {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(mut writer) = taken {
            py.detach(move || {
                writer.abort();
                drop(writer);
            });
        }
        Ok(())
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }
}

#[pyclass(name = "BufferedReader", module = "torch_3fs._torch_3fs")]
struct PyBufferedReader {
    inner: Mutex<Option<BatchFileReader>>,
    file_size: u64,
    stream_buffer_bytes: usize,
}

#[pymethods]
impl PyBufferedReader {
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(path: String, config: Option<PyRef<'_, PyEngineConfig>>) -> PyResult<Self> {
        let cfg = config_from_py(config)?;
        let stream_buffer_bytes = cfg.stream_buffer_bytes;
        let reader = BatchFileReader::open(Path::new(&path), &cfg).map_err(err_to_py)?;
        let file_size = reader.file_size();
        Ok(Self {
            inner: Mutex::new(Some(reader)),
            file_size,
            stream_buffer_bytes,
        })
    }

    fn file_size(&self) -> u64 {
        self.file_size
    }

    #[getter]
    fn stream_buffer_bytes(&self) -> usize {
        self.stream_buffer_bytes
    }

    fn read_at(&self, py: Python<'_>, offset: u64, size: usize) -> PyResult<Py<PyBytes>> {
        let remaining = self.file_size.saturating_sub(offset);
        let len = remaining.min(size as u64) as usize;
        if len == 0 {
            return Ok(PyBytes::new(py, b"").unbind());
        }
        let mut buf = vec![0u8; len];
        let ranges = [ReadRange {
            file_offset: offset,
            user_ptr: buf.as_mut_ptr() as usize,
            len,
        }];
        let result: Result<(), Option<Torch3fsError>> = py.detach(|| {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(reader) = guard.as_ref() else {
                return Err(None);
            };
            reader.read_ranges(&ranges).map_err(Some)
        });
        match result {
            Ok(()) => Ok(PyBytes::new(py, &buf).unbind()),
            Err(None) => Err(PyValueError::new_err("read on closed file")),
            Err(Some(err)) => Err(err_to_py(err)),
        }
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(mut reader) = taken {
            py.detach(move || {
                reader.close();
                drop(reader);
            });
        }
        Ok(())
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }
}

struct PreparedRanges {
    ranges: Vec<(u64, usize, usize)>,
    keep_alive: Vec<Py<PyAny>>,
    buffers: Vec<PyUntypedBuffer>,
}

fn prepare_items(items: &Bound<'_, PyAny>, for_read: bool) -> PyResult<PreparedRanges> {
    let mut ranges = Vec::new();
    let mut keep_alive = Vec::new();
    let mut buffers = Vec::new();

    let py = items.py();
    let tensor_type = py
        .import("torch")
        .ok()
        .and_then(|module| module.getattr("Tensor").ok());
    let builtins_isinstance = py.import("builtins")?.getattr("isinstance")?;

    for item in items.try_iter()? {
        let item = item?;
        let tuple = item.cast::<PyTuple>().map_err(|_| {
            PyTypeError::new_err(
                "each item must be a 4-tuple (file_offset, tensor_or_buffer, byte_offset, nbytes)",
            )
        })?;
        if tuple.len() != 4 {
            return Err(PyValueError::new_err(
                "each item must be a 4-tuple (file_offset, tensor_or_buffer, byte_offset, nbytes)",
            ));
        }
        let file_offset: u64 = tuple.get_item(0)?.extract()?;
        let obj = tuple.get_item(1)?;
        let byte_offset: usize = tuple.get_item(2)?.extract()?;
        let nbytes: usize = tuple.get_item(3)?.extract()?;

        let end = byte_offset
            .checked_add(nbytes)
            .ok_or_else(|| PyValueError::new_err("byte_offset + nbytes overflow"))?;

        let is_tensor = match &tensor_type {
            Some(tensor_cls) => builtins_isinstance
                .call1((&obj, tensor_cls))?
                .extract::<bool>()?,
            None => false,
        };

        if is_tensor {
            if obj.hasattr("is_conj")? {
                let is_conj: bool = obj.call_method0("is_conj")?.extract()?;
                if is_conj {
                    return Err(PyValueError::new_err(
                        "conjugated tensors are not supported by data_ptr range I/O",
                    ));
                }
            }
            if obj.hasattr("is_neg")? {
                let is_neg: bool = obj.call_method0("is_neg")?.extract()?;
                if is_neg {
                    return Err(PyValueError::new_err(
                        "negated tensors are not supported by data_ptr range I/O",
                    ));
                }
            }
            let device = obj.getattr("device")?;
            let dev_type: String = device.getattr("type")?.extract()?;
            if dev_type != "cpu" {
                return Err(PyValueError::new_err(format!(
                    "tensor must be on CPU, got device type {dev_type:?}"
                )));
            }
            let contiguous: bool = obj.call_method0("is_contiguous")?.extract()?;
            if !contiguous {
                return Err(PyValueError::new_err("tensor must be contiguous"));
            }
            if for_read {
                if obj.hasattr("is_inference")? {
                    let is_inference: bool = obj.call_method0("is_inference")?.extract()?;
                    if is_inference {
                        return Err(PyValueError::new_err(
                            "destination tensor must not be an inference tensor",
                        ));
                    }
                }
                if obj.hasattr("requires_grad")? {
                    let requires_grad: bool = obj.getattr("requires_grad")?.extract()?;
                    if requires_grad {
                        return Err(PyValueError::new_err(
                            "destination tensor must not require gradients (data_ptr writes bypass autograd)",
                        ));
                    }
                }
            }
            let base_ptr: usize = obj.call_method0("data_ptr")?.extract()?;
            let numel: usize = obj.call_method0("numel")?.extract()?;
            let element_size: usize = obj.call_method0("element_size")?.extract()?;
            let cap = numel
                .checked_mul(element_size)
                .ok_or_else(|| PyValueError::new_err("tensor byte size overflow"))?;
            if end > cap {
                return Err(PyValueError::new_err(format!(
                    "byte_offset + nbytes ({end}) exceeds tensor size ({cap})"
                )));
            }
            let ptr = base_ptr
                .checked_add(byte_offset)
                .ok_or_else(|| PyValueError::new_err("pointer overflow"))?;
            if nbytes > 0 && ptr == 0 {
                return Err(PyValueError::new_err(
                    "tensor data_ptr is null for non-zero nbytes",
                ));
            }
            keep_alive.push(obj.clone().unbind());
            ranges.push((file_offset, ptr, nbytes));
        } else {
            let buf = PyUntypedBuffer::get(&obj).map_err(|_| {
                PyTypeError::new_err("item must be a CPU torch.Tensor or a buffer-protocol object")
            })?;
            if !buf.is_c_contiguous() {
                return Err(PyValueError::new_err("buffer must be C-contiguous"));
            }
            let len = buf.len_bytes();
            if end > len {
                return Err(PyValueError::new_err(format!(
                    "byte_offset + nbytes ({end}) exceeds buffer length ({len})"
                )));
            }
            if for_read && buf.readonly() {
                return Err(PyValueError::new_err("destination buffer must be writable"));
            }
            let base = buf.buf_ptr() as usize;
            let ptr = base
                .checked_add(byte_offset)
                .ok_or_else(|| PyValueError::new_err("pointer overflow"))?;
            if nbytes > 0 && ptr == 0 {
                return Err(PyValueError::new_err(
                    "buffer pointer is null for non-zero nbytes",
                ));
            }
            keep_alive.push(obj.clone().unbind());
            buffers.push(buf);
            ranges.push((file_offset, ptr, nbytes));
        }
    }

    Ok(PreparedRanges {
        ranges,
        keep_alive,
        buffers,
    })
}

#[pyfunction]
#[pyo3(signature = (path, items, config=None))]
fn write_ranges_from_buffers(
    py: Python<'_>,
    path: String,
    items: &Bound<'_, PyAny>,
    config: Option<PyRef<'_, PyEngineConfig>>,
) -> PyResult<()> {
    let cfg = config_from_py(config)?;
    let prepared = prepare_items(items, false)?;
    let ranges: Vec<WriteRange> = prepared
        .ranges
        .iter()
        .map(|&(file_offset, user_ptr, len)| WriteRange {
            file_offset,
            user_ptr,
            len,
        })
        .collect();
    let path_buf = PathBuf::from(path);
    let result = py.detach(move || {
        let mut writer = AtomicFileWriter::create(&path_buf, &cfg)?;
        writer.write_ranges(&ranges)?;
        writer.finish()?;
        Ok::<(), Torch3fsError>(())
    });
    drop(prepared.buffers);
    drop(prepared.keep_alive);
    result.map_err(err_to_py)
}

#[pyfunction]
#[pyo3(signature = (path, items, config=None))]
fn read_ranges_into_buffers(
    py: Python<'_>,
    path: String,
    items: &Bound<'_, PyAny>,
    config: Option<PyRef<'_, PyEngineConfig>>,
) -> PyResult<()> {
    let cfg = config_from_py(config)?;
    let prepared = prepare_items(items, true)?;
    let ranges: Vec<ReadRange> = prepared
        .ranges
        .iter()
        .map(|&(file_offset, user_ptr, len)| ReadRange {
            file_offset,
            user_ptr,
            len,
        })
        .collect();
    let path_buf = PathBuf::from(path);
    let result = py.detach(move || {
        let reader = BatchFileReader::open(&path_buf, &cfg)?;
        reader.read_ranges(&ranges)?;
        drop(reader);
        Ok::<(), Torch3fsError>(())
    });
    drop(prepared.buffers);
    drop(prepared.keep_alive);
    result.map_err(err_to_py)
}

#[pymodule]
fn _torch_3fs(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngineConfig>()?;
    m.add_class::<PyBufferedWriter>()?;
    m.add_class::<PyBufferedReader>()?;
    m.add_function(wrap_pyfunction!(probe_environment, m)?)?;
    m.add_function(wrap_pyfunction!(shutdown_engines, m)?)?;
    m.add_function(wrap_pyfunction!(write_ranges_from_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(read_ranges_into_buffers, m)?)?;
    let _ = py;
    Ok(())
}
