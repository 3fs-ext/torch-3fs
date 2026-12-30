// SPDX-License-Identifier: Apache-2.0

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hf3fs_usrbio_sys::{HF3FS_IOC_FSYNC, HF3FS_REG_FD_NO_DUPFD, ThreeFsAbiGeneration};

use crate::config::EngineConfig;
use crate::engine::{Backend, DispatchError, EngineRegistry, IoOp, UsrBioEngine};
use crate::error::Torch3fsError;
use crate::fork_guard::PidGuard;
use crate::posix_io::{PosixRange, pwrite_ranges};

/// One write range described by a raw source address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteRange {
    pub file_offset: u64,
    pub user_ptr: usize,
    pub len: usize,
}

enum WriterBackend {
    UsrBio(Arc<UsrBioEngine>),
    Posix,
}

/// Streaming/random-range atomic writer for 3FS USRBIO (and POSIX fallback).
pub struct AtomicFileWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    file: Option<File>,
    raw_fd: RawFd,
    backend: WriterBackend,
    config: EngineConfig,
    pid_guard: PidGuard,
    buffer: Vec<u8>,
    buffer_start: u64,
    file_cursor: u64,
    registered: bool,
    poisoned: bool,
    cleaned: bool,
    published: bool,
    write_error: Option<Torch3fsError>,
    orphan_logged: bool,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl std::fmt::Debug for AtomicFileWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicFileWriter")
            .field("final_path", &self.final_path)
            .field("tmp_path", &self.tmp_path)
            .field("raw_fd", &self.raw_fd)
            .field("poisoned", &self.poisoned)
            .field("published", &self.published)
            .finish_non_exhaustive()
    }
}

impl AtomicFileWriter {
    pub fn create(
        final_path: impl AsRef<Path>,
        config: &EngineConfig,
    ) -> Result<Self, Torch3fsError> {
        Self::create_with_registry(final_path, config, EngineRegistry::global())
    }

    pub fn create_with_registry(
        final_path: impl AsRef<Path>,
        config: &EngineConfig,
        registry: &EngineRegistry,
    ) -> Result<Self, Torch3fsError> {
        let final_path = final_path.as_ref().to_path_buf();
        let backend = registry.probe_backend(&final_path, config)?;
        Self::create_with_backend(final_path, config, backend)
    }

    fn create_with_backend(
        final_path: PathBuf,
        config: &EngineConfig,
        backend: Backend,
    ) -> Result<Self, Torch3fsError> {
        config.validate()?;
        let tmp_path = build_tmp_path(&final_path)?;

        let mut options = OpenOptions::new();
        options
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o644)
            .custom_flags(libc::O_CLOEXEC);
        let file = options.open(&tmp_path).map_err(Torch3fsError::from_io)?;
        let raw_fd = file.as_raw_fd();

        let (backend, registered) = match backend {
            Backend::Posix => (WriterBackend::Posix, false),
            Backend::UsrBio(engine) => {
                let flags = match engine.sys().abi_generation() {
                    ThreeFsAbiGeneration::Vnext => HF3FS_REG_FD_NO_DUPFD,
                    ThreeFsAbiGeneration::Main => 0,
                };
                // SAFETY: raw_fd is a freshly opened valid file descriptor.
                if let Err(err) = unsafe { engine.sys().reg_fd(raw_fd, flags) } {
                    drop(file);
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(Torch3fsError::from_sys(err));
                }
                (WriterBackend::UsrBio(engine), true)
            }
        };

        Ok(Self {
            final_path,
            tmp_path,
            file: Some(file),
            raw_fd,
            backend,
            config: config.clone(),
            pid_guard: PidGuard::new(),
            buffer: Vec::new(),
            buffer_start: 0,
            file_cursor: 0,
            registered,
            poisoned: false,
            cleaned: false,
            published: false,
            write_error: None,
            orphan_logged: false,
        })
    }

    pub fn final_path(&self) -> &Path {
        &self.final_path
    }

    pub fn tmp_path(&self) -> &Path {
        &self.tmp_path
    }

    pub fn raw_fd(&self) -> RawFd {
        self.raw_fd
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Logical write position for streaming writes.
    pub fn tell(&self) -> u64 {
        self.file_cursor
    }

    /// Append bytes at the streaming file cursor (buffered).
    pub fn write_streaming(&mut self, mut data: &[u8]) -> Result<usize, Torch3fsError> {
        self.ensure_writable()?;
        let total = data.len();
        if total == 0 {
            return Ok(0);
        }
        self.file_cursor
            .checked_add(total as u64)
            .ok_or_else(|| Torch3fsError::InvalidRange("stream file offset overflow".into()))?;

        while !data.is_empty() {
            if self.buffer.is_empty() {
                self.buffer_start = self.file_cursor;
            }
            let space = self
                .config
                .stream_buffer_bytes
                .saturating_sub(self.buffer.len());
            if space == 0 {
                self.flush_stream_buffer()?;
                continue;
            }
            let take = space.min(data.len());
            self.buffer.extend_from_slice(&data[..take]);
            self.file_cursor += take as u64;
            data = &data[take..];
            if self.buffer.len() >= self.config.stream_buffer_bytes {
                self.flush_stream_buffer()?;
            }
        }
        Ok(total)
    }

    /// Convenience alias used by `torch_3fs.open(..., "wb")`.
    pub fn write(&mut self, data: &[u8]) -> Result<usize, Torch3fsError> {
        self.write_streaming(data)
    }

    /// Flush the aggregation buffer to the temporary file (no fsync/rename).
    pub fn flush(&mut self) -> Result<(), Torch3fsError> {
        self.ensure_writable()?;
        self.flush_stream_buffer()
    }

    /// Write arbitrary non-overlapping ranges with 4 MiB boundary alignment.
    pub fn write_ranges(&mut self, ranges: &[WriteRange]) -> Result<(), Torch3fsError> {
        self.ensure_writable()?;
        if !self.buffer.is_empty() {
            self.flush_stream_buffer()?;
        }
        let ops = validate_write_ranges(ranges)?;
        if ops.is_empty() {
            return Ok(());
        }

        let segments = split_ops_aligned(&ops, self.config.slice_bytes);
        let result = match &self.backend {
            WriterBackend::UsrBio(engine) => {
                let batches = group_batches(
                    segments,
                    self.config.iov_bytes,
                    self.config.ior_entries as usize,
                    self.config.num_workers as usize,
                );
                dispatch_batches(engine, self.raw_fd, false, true, batches)
            }
            WriterBackend::Posix => {
                let posix: Vec<PosixRange> = segments
                    .iter()
                    .map(|op| PosixRange {
                        offset: op.file_offset,
                        ptr: op.user_ptr,
                        len: op.len,
                    })
                    .collect();
                posix_pwrite(self.raw_fd, &posix, self.config.num_workers as usize).map_err(|e| {
                    DispatchError {
                        error: e,
                        poisoned: false,
                    }
                })
            }
        };

        match result {
            Ok(()) => {
                for op in &ops {
                    let end = op.file_offset + op.len as u64;
                    if end > self.file_cursor {
                        self.file_cursor = end;
                    }
                }
                Ok(())
            }
            Err(err) => self.record_io_failure(err),
        }
    }

    fn ensure_writable(&self) -> Result<(), Torch3fsError> {
        self.pid_guard.ensure_owner()?;
        if self.published {
            return Err(Torch3fsError::InvalidRange(
                "writer has already finished".into(),
            ));
        }
        if self.poisoned {
            return Err(Torch3fsError::IoTimeout);
        }
        if let Some(err) = &self.write_error {
            return Err(err.clone());
        }
        if self.cleaned {
            return Err(Torch3fsError::InvalidRange(
                "writer has already been cleaned up".into(),
            ));
        }
        Ok(())
    }

    fn record_io_failure<T>(&mut self, err: DispatchError) -> Result<T, Torch3fsError> {
        if err.poisoned {
            self.poisoned = true;
            self.orphan_logged = true;
            log::error!(
                "torch-3fs: USRBIO worker poisoned; leaking file handle and orphan temporary file {}",
                self.tmp_path.display()
            );
            return Err(Torch3fsError::IoTimeout);
        }
        self.write_error = Some(err.error.clone());
        Err(err.error)
    }

    fn flush_stream_buffer(&mut self) -> Result<(), Torch3fsError> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        if self.poisoned {
            return Err(Torch3fsError::IoTimeout);
        }
        let buffer_base = self.buffer.as_ptr() as usize;
        let op = IoOp {
            file_offset: self.buffer_start,
            user_ptr: buffer_base,
            len: self.buffer.len(),
        };
        let segments = split_ops_aligned(&[op], self.config.slice_bytes);
        let result = match &self.backend {
            WriterBackend::UsrBio(engine) => {
                let batches = group_batches(
                    segments,
                    self.config.iov_bytes,
                    self.config.ior_entries as usize,
                    self.config.num_workers as usize,
                );
                dispatch_batches(engine, self.raw_fd, false, true, batches)
            }
            WriterBackend::Posix => {
                let posix: Vec<PosixRange> = segments
                    .iter()
                    .map(|op| PosixRange {
                        offset: op.file_offset,
                        ptr: op.user_ptr,
                        len: op.len,
                    })
                    .collect();
                posix_pwrite(self.raw_fd, &posix, self.config.num_workers as usize).map_err(
                    |error| DispatchError {
                        error,
                        poisoned: false,
                    },
                )
            }
        };
        match result {
            Ok(()) => {
                let len = self.buffer.len() as u64;
                self.buffer.clear();
                self.buffer_start += len;
                Ok(())
            }
            Err(err) => self.record_io_failure(err),
        }
    }

    /// Five-step atomic finish protocol (v1.2 §3.4).
    pub fn finish(&mut self) -> Result<(), Torch3fsError> {
        if self.published {
            return Ok(());
        }
        // Step 0: poisoned short-circuit.
        if self.poisoned {
            self.log_orphan_tmp();
            self.leak_file();
            self.cleaned = true;
            return Err(Torch3fsError::IoTimeout);
        }
        if let Err(err) = self.pid_guard.ensure_owner() {
            self.abort_cleanup();
            return Err(err);
        }
        if let Some(err) = self.write_error.clone() {
            self.abort_cleanup();
            return Err(err);
        }
        if self.cleaned {
            return Err(self
                .write_error
                .clone()
                .unwrap_or(Torch3fsError::WorkerPoisoned));
        }

        // Step A: flush residual streaming buffer (CQE draining happened
        // synchronously inside dispatch).
        if !self.buffer.is_empty()
            && let Err(err) = self.flush_stream_buffer()
        {
            if self.poisoned {
                self.log_orphan_tmp();
                self.leak_file();
                self.cleaned = true;
                return Err(Torch3fsError::IoTimeout);
            }
            self.abort_cleanup();
            return Err(err);
        }
        if self.poisoned {
            self.log_orphan_tmp();
            self.leak_file();
            self.cleaned = true;
            return Err(Torch3fsError::IoTimeout);
        }

        // Step B: persist (fsync or HF3FS_IOC_FSYNC replacement).
        if let Err(err) = self.persist() {
            self.write_error = Some(err.clone());
            self.abort_cleanup();
            return Err(err);
        }

        // Step C: dereg_fd before close.
        self.deregister();

        // Step D: close.
        self.close_file();

        // Step E: atomic rename; on failure remove the orphan tmp file.
        match std::fs::rename(&self.tmp_path, &self.final_path) {
            Ok(()) => {
                self.published = true;
                self.cleaned = true;
                Ok(())
            }
            Err(err) => {
                let _ = std::fs::remove_file(&self.tmp_path);
                self.cleaned = true;
                let io_err = Torch3fsError::from_io(err);
                self.write_error = Some(io_err.clone());
                Err(io_err)
            }
        }
    }

    fn persist(&self) -> Result<(), Torch3fsError> {
        if self.config.force_fsync_ioctl {
            // SAFETY: raw_fd is open until Step D. HF3FS_IOC_FSYNC is
            // `_IOR('h', 11, uint32_t)`, so the FUSE kernel path copies 4
            // bytes back to userspace and requires a valid writable pointer.
            let mut out: u32 = 0;
            let rc =
                unsafe { libc::ioctl(self.raw_fd, HF3FS_IOC_FSYNC as _, &mut out as *mut u32) };
            if rc == 0 {
                return Ok(());
            }
            let errno = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if errno != libc::ENOTTY && errno != libc::EINVAL {
                return Err(Torch3fsError::Io {
                    errno,
                    message: "ioctl(HF3FS_IOC_FSYNC) failed".into(),
                });
            }
        }
        loop {
            // SAFETY: raw_fd is open until Step D.
            let rc = unsafe { libc::fsync(self.raw_fd) };
            if rc == 0 {
                return Ok(());
            }
            let errno = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if errno == libc::EINTR {
                continue;
            }
            return Err(Torch3fsError::Io {
                errno,
                message: "fsync failed".into(),
            });
        }
    }

    fn deregister(&mut self) {
        if self.registered {
            if let WriterBackend::UsrBio(engine) = &self.backend {
                // SAFETY: fd is still open and registered.
                unsafe { engine.sys().dereg_fd(self.raw_fd) };
            }
            self.registered = false;
        }
    }

    fn close_file(&mut self) {
        if let Some(file) = self.file.take() {
            drop(file);
        }
    }

    fn leak_file(&mut self) {
        if let Some(file) = self.file.take() {
            std::mem::forget(file);
        }
    }

    fn log_orphan_tmp(&mut self) {
        if !self.orphan_logged {
            self.orphan_logged = true;
            log::error!(
                "torch-3fs: poisoned writer left orphan temporary file {}",
                self.tmp_path.display()
            );
        }
    }

    /// Abort and clean up resources. Safe to call multiple times.
    pub fn abort(&mut self) {
        self.abort_cleanup();
    }

    fn abort_cleanup(&mut self) {
        if self.cleaned {
            return;
        }
        if self.poisoned {
            self.log_orphan_tmp();
            self.leak_file();
            self.cleaned = true;
            return;
        }
        if self.pid_guard.is_owner_process() {
            self.deregister();
            self.close_file();
            if !self.published {
                let _ = std::fs::remove_file(&self.tmp_path);
            }
        } else {
            // fork() child: never wait for parent workers or unlink the
            // parent's temporary file; still clear this process's regfds row
            // before closing the child's fd copy.
            self.deregister();
            self.close_file();
        }
        self.cleaned = true;
    }
}

impl Drop for AtomicFileWriter {
    fn drop(&mut self) {
        self.abort_cleanup();
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn build_tmp_path(final_path: &Path) -> Result<PathBuf, Torch3fsError> {
    let parent = match final_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = final_path
        .file_name()
        .ok_or_else(|| Torch3fsError::InvalidConfig("target path has no file name".into()))?
        .as_bytes();
    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    let mut out = b".t3fs.tmp.".to_vec();
    if name.len() <= 140 {
        out.extend_from_slice(name);
    } else {
        out.extend_from_slice(&name[..64]);
        out.push(b'.');
        out.extend_from_slice(format!("{:016x}", fnv1a64(name)).as_bytes());
    }
    out.extend_from_slice(format!(".{pid}.{seq}").as_bytes());
    debug_assert!(out.len() <= 240, "tmp filename exceeds 240 bytes");
    Ok(parent.join(std::ffi::OsString::from_vec(out)))
}

/// Validate write ranges and return non-empty ranges sorted by file offset.
pub fn validate_write_ranges(ranges: &[WriteRange]) -> Result<Vec<IoOp>, Torch3fsError> {
    let mut ops = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.len == 0 {
            continue;
        }
        if range.user_ptr == 0 {
            return Err(Torch3fsError::InvalidRange(
                "null source pointer with non-zero length".into(),
            ));
        }
        range
            .file_offset
            .checked_add(range.len as u64)
            .ok_or_else(|| Torch3fsError::InvalidRange("file range overflow".into()))?;
        range
            .user_ptr
            .checked_add(range.len)
            .ok_or_else(|| Torch3fsError::InvalidRange("memory range overflow".into()))?;
        ops.push(IoOp {
            file_offset: range.file_offset,
            user_ptr: range.user_ptr,
            len: range.len,
        });
    }
    ops.sort_by_key(|op| op.file_offset);
    for pair in ops.windows(2) {
        let prev_end = pair[0].file_offset + pair[0].len as u64;
        if prev_end > pair[1].file_offset {
            return Err(Torch3fsError::OverlappingFileRanges);
        }
    }
    Ok(ops)
}

/// Split ranges at `slice_bytes` file-aligned boundaries (v1.2 §3.3).
pub fn split_ops_aligned(ops: &[IoOp], slice_bytes: usize) -> Vec<IoOp> {
    let slice = slice_bytes as u64;
    let mut out = Vec::new();
    for op in ops {
        if op.len == 0 {
            continue;
        }
        if op.len <= slice_bytes {
            out.push(*op);
            continue;
        }
        let mut remaining = op.len;
        let mut offset = op.file_offset;
        let mut ptr = op.user_ptr;
        while remaining > 0 {
            let to_boundary = if slice == 0 {
                remaining as u64
            } else {
                let r = offset % slice;
                if r == 0 { slice } else { slice - r }
            };
            let chunk = (remaining as u64).min(to_boundary) as usize;
            out.push(IoOp {
                file_offset: offset,
                user_ptr: ptr,
                len: chunk,
            });
            offset += chunk as u64;
            ptr += chunk;
            remaining -= chunk;
        }
    }
    out
}

pub(crate) fn group_batches(
    segments: Vec<IoOp>,
    iov_bytes: usize,
    ior_entries: usize,
    num_workers: usize,
) -> Vec<Vec<IoOp>> {
    let max_ops = ior_entries.max(1);
    let workers = num_workers.max(1);
    let total_bytes: usize = segments.iter().map(|s| s.len).sum();
    // Stripe work across resident workers even when the whole payload fits in
    // one iov_bytes window (e.g. 16 MiB stream buffer with 4 workers): each
    // batch targets an even share of the total, clamped by iov_bytes.
    let target_batch_bytes = total_bytes.div_ceil(workers).max(1).min(iov_bytes);
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0usize;
    for seg in segments {
        if seg.len == 0 {
            continue;
        }
        if !current.is_empty()
            && (current.len() >= max_ops
                || current_bytes + seg.len > iov_bytes
                || (batches.len() + 1 < workers && current_bytes + seg.len > target_batch_bytes))
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current_bytes += seg.len;
        current.push(seg);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn posix_pwrite(fd: RawFd, ranges: &[PosixRange], num_threads: usize) -> Result<(), Torch3fsError> {
    pwrite_ranges(fd, ranges, num_threads)
}

/// Dispatch batches concurrently using up to `num_workers` client threads.
pub(crate) fn dispatch_batches(
    engine: &Arc<UsrBioEngine>,
    fd: RawFd,
    for_read: bool,
    exact: bool,
    batches: Vec<Vec<IoOp>>,
) -> Result<(), DispatchError> {
    if batches.is_empty() {
        return Ok(());
    }
    let threads = (engine.config().num_workers as usize)
        .min(batches.len())
        .max(1);
    if threads == 1 {
        for batch in batches {
            engine.dispatch(fd, for_read, exact, batch)?;
        }
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let any_poisoned = AtomicBool::new(false);
    let first_error: Mutex<Option<DispatchError>> = Mutex::new(None);
    let batches_ref = &batches;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let next_ref = &next;
            let stop_ref = &stop;
            let poisoned_ref = &any_poisoned;
            let err_ref = &first_error;
            scope.spawn(move || {
                loop {
                    if stop_ref.load(Ordering::SeqCst) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::SeqCst);
                    if idx >= batches_ref.len() {
                        break;
                    }
                    let batch = batches_ref[idx].clone();
                    if let Err(err) = engine.dispatch(fd, for_read, exact, batch) {
                        if err.poisoned {
                            poisoned_ref.store(true, Ordering::SeqCst);
                        }
                        let mut guard = err_ref.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        stop_ref.store(true, Ordering::SeqCst);
                        break;
                    }
                }
            });
        }
    });
    let any_poisoned = any_poisoned.load(Ordering::SeqCst);
    match first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(DispatchError {
            error: err.error,
            poisoned: err.poisoned || any_poisoned,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tmp_name_is_bounded_and_hashed() {
        let long: String = std::iter::repeat_n('a', 250).collect();
        let path = PathBuf::from("/tmp").join(&long);
        let tmp = build_tmp_path(&path).unwrap();
        let name = tmp.file_name().unwrap().as_bytes();
        assert!(name.len() <= 240);
        assert!(name.starts_with(b".t3fs.tmp."));
        assert!(String::from_utf8_lossy(name).contains("aaaa"));
        let short = build_tmp_path(Path::new("/tmp/model.pt")).unwrap();
        let short_name = short.file_name().unwrap().to_string_lossy();
        assert!(short_name.starts_with(".t3fs.tmp.model.pt."));
        assert!(short_name.len() <= 240);
    }

    #[test]
    fn aligned_split_lands_on_slice_boundaries() {
        let ops = vec![IoOp {
            file_offset: 100,
            user_ptr: 0x1000,
            len: 10 * 4096 + 123,
        }];
        let segs = split_ops_aligned(&ops, 4096);
        assert_eq!(segs[0].file_offset, 100);
        assert_eq!(segs[0].len, 4096 - 100);
        for seg in segs.iter().skip(1) {
            assert_eq!(seg.file_offset % 4096, 0);
        }
        let total: usize = segs.iter().map(|s| s.len).sum();
        assert_eq!(total, 10 * 4096 + 123);
        // Contiguous coverage with no gaps.
        for pair in segs.windows(2) {
            assert_eq!(
                pair[0].file_offset + pair[0].len as u64,
                pair[1].file_offset
            );
            assert_eq!(pair[0].user_ptr + pair[0].len, pair[1].user_ptr);
        }
    }

    fn op(file_offset: u64, user_ptr: usize, len: usize) -> IoOp {
        IoOp {
            file_offset,
            user_ptr,
            len,
        }
    }

    #[test]
    fn group_batches_stripes_stream_buffer_across_workers() {
        let mib = 1024 * 1024;
        // 16 MiB stream buffer as 4 x 4 MiB slices, 4 workers, iov 32 MiB.
        let segs = vec![
            op(0, 0x1000, 4 * mib),
            op(4 * mib as u64, 0x2000, 4 * mib),
            op(8 * mib as u64, 0x3000, 4 * mib),
            op(12 * mib as u64, 0x4000, 4 * mib),
        ];
        let batches = group_batches(segs, 32 * mib, 1024, 4);
        assert_eq!(batches.len(), 4);
        for batch in &batches {
            assert_eq!(batch.iter().map(|s| s.len).sum::<usize>(), 4 * mib);
        }

        // Non-aligned leading slice: [4M-100B, 4M, 4M, 4M, 100B] still 4 batches.
        let segs = vec![
            op(0, 0x1000, 4 * mib - 100),
            op((4 * mib - 100) as u64, 0x2000, 4 * mib),
            op((8 * mib - 100) as u64, 0x3000, 4 * mib),
            op((12 * mib - 100) as u64, 0x4000, 4 * mib),
            op((16 * mib - 100) as u64, 0x5000, 100),
        ];
        let batches = group_batches(segs, 32 * mib, 1024, 4);
        assert_eq!(batches.len(), 4);
    }

    #[test]
    fn group_batches_keeps_large_file_batches() {
        let mib = 1024 * 1024;
        // 4 GiB file -> 1 GiB per worker, clamped to iov_bytes 32 MiB:
        // 128 slices x 32 MiB batches unchanged.
        let slice = 4 * mib;
        let segs: Vec<IoOp> = (0..1024)
            .map(|i| op((i * slice) as u64, 0x1000 + i * slice, slice))
            .collect();
        let batches = group_batches(segs, 32 * mib, 1024, 4);
        assert_eq!(batches.len(), 128);
        for batch in &batches {
            assert_eq!(batch.iter().map(|s| s.len).sum::<usize>(), 32 * mib);
        }
    }

    #[test]
    fn overlap_validation() {
        let ranges = [
            WriteRange {
                file_offset: 0,
                user_ptr: 0x1000,
                len: 100,
            },
            WriteRange {
                file_offset: 50,
                user_ptr: 0x2000,
                len: 100,
            },
        ];
        assert_eq!(
            validate_write_ranges(&ranges).unwrap_err(),
            Torch3fsError::OverlappingFileRanges
        );
    }
}
