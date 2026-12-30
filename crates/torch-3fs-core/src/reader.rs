// SPDX-License-Identifier: Apache-2.0

use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hf3fs_usrbio_sys::{HF3FS_REG_FD_NO_DUPFD, ThreeFsAbiGeneration};

use crate::config::EngineConfig;
use crate::engine::{Backend, DispatchError, EngineRegistry, IoOp, UsrBioEngine};
use crate::error::Torch3fsError;
use crate::fork_guard::PidGuard;
use crate::posix_io::{PosixRange, pread_ranges};
use crate::writer::{dispatch_batches, group_batches, split_ops_aligned};

/// One read range described by a raw destination address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadRange {
    pub file_offset: u64,
    pub user_ptr: usize,
    pub len: usize,
}

enum ReaderBackend {
    UsrBio(Arc<UsrBioEngine>),
    Posix,
}

struct ReaderFileState {
    file: Option<File>,
    registered: bool,
    poisoned: bool,
    cleaned: bool,
}

/// Parallel range reader using USRBIO or the symmetric POSIX fallback.
///
/// The file descriptor is opened once in [`BatchFileReader::open`] and lazily
/// registered with USRBIO on the first large read, then reused for subsequent
/// reads until [`BatchFileReader::close`] or `Drop`.
pub struct BatchFileReader {
    path: PathBuf,
    file_size: u64,
    config: EngineConfig,
    backend: ReaderBackend,
    pid_guard: PidGuard,
    state: Mutex<ReaderFileState>,
}

impl BatchFileReader {
    pub fn open(path: impl AsRef<Path>, config: &EngineConfig) -> Result<Self, Torch3fsError> {
        Self::open_with_registry(path, config, EngineRegistry::global())
    }

    pub fn open_with_registry(
        path: impl AsRef<Path>,
        config: &EngineConfig,
        registry: &EngineRegistry,
    ) -> Result<Self, Torch3fsError> {
        config.validate()?;
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC)
            .open(&path)
            .map_err(Torch3fsError::from_io)?;
        let metadata = file.metadata().map_err(Torch3fsError::from_io)?;
        if !metadata.is_file() {
            return Err(Torch3fsError::Io {
                errno: libc::EINVAL,
                message: format!("not a regular file: {}", path.display()),
            });
        }
        let backend = registry.probe_backend(&path, config)?;
        let backend = match backend {
            Backend::UsrBio(engine) => ReaderBackend::UsrBio(engine),
            Backend::Posix => ReaderBackend::Posix,
        };
        Ok(Self {
            path,
            file_size: metadata.len(),
            config: config.clone(),
            backend,
            pid_guard: PidGuard::new(),
            state: Mutex::new(ReaderFileState {
                file: Some(file),
                registered: false,
                poisoned: false,
                cleaned: false,
            }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Explicitly deregister the USRBIO fd and close the underlying file.
    pub fn close(&mut self) {
        self.cleanup();
    }

    fn raw_fd(&self) -> Result<RawFd, Torch3fsError> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.poisoned {
            return Err(Torch3fsError::IoTimeout);
        }
        if state.cleaned {
            return Err(Torch3fsError::Io {
                errno: libc::EBADF,
                message: "reader is closed".into(),
            });
        }
        state
            .file
            .as_ref()
            .map(|file| file.as_raw_fd())
            .ok_or_else(|| Torch3fsError::Io {
                errno: libc::EBADF,
                message: "reader is closed".into(),
            })
    }

    /// Strict read (exact = true): short reads report `UnexpectedEof`.
    pub fn read_ranges(&self, ranges: &[ReadRange]) -> Result<(), Torch3fsError> {
        self.read_ranges_with_exact(ranges, true)
    }

    /// Read ranges; `exact = false` copies only the bytes actually returned
    /// into the iov (never the uninitialized iov tail).
    pub fn read_ranges_with_exact(
        &self,
        ranges: &[ReadRange],
        exact: bool,
    ) -> Result<(), Torch3fsError> {
        self.pid_guard.ensure_owner()?;
        let validated = validate_read_ranges(ranges, self.file_size)?;
        if validated.is_empty() {
            return Ok(());
        }
        let total_bytes: usize = validated.iter().map(|r| r.len).sum();
        let fd = self.raw_fd()?;

        // Small files / metadata bypass reg_fd entirely.
        if total_bytes < self.config.min_usrbio_bytes {
            let posix: Vec<PosixRange> = validated
                .iter()
                .map(|r| PosixRange {
                    offset: r.file_offset,
                    ptr: r.user_ptr,
                    len: r.len,
                })
                .collect();
            return pread_ranges(fd, &posix, exact, 1);
        }

        match &self.backend {
            ReaderBackend::Posix => {
                let posix: Vec<PosixRange> = validated
                    .iter()
                    .map(|r| PosixRange {
                        offset: r.file_offset,
                        ptr: r.user_ptr,
                        len: r.len,
                    })
                    .collect();
                pread_ranges(fd, &posix, exact, self.config.num_workers as usize)
            }
            ReaderBackend::UsrBio(engine) => {
                // Lazily register the persistent fd once per reader.
                let fd = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if state.poisoned {
                        return Err(Torch3fsError::IoTimeout);
                    }
                    let Some(file) = state.file.as_ref() else {
                        return Err(Torch3fsError::Io {
                            errno: libc::EBADF,
                            message: "reader is closed".into(),
                        });
                    };
                    let fd = file.as_raw_fd();
                    if !state.registered {
                        let flags = match engine.sys().abi_generation() {
                            ThreeFsAbiGeneration::Vnext => HF3FS_REG_FD_NO_DUPFD,
                            ThreeFsAbiGeneration::Main => 0,
                        };
                        // SAFETY: fd is a valid O_RDONLY descriptor held by state.file.
                        if let Err(err) = unsafe { engine.sys().reg_fd(fd, flags) } {
                            return Err(Torch3fsError::from_sys(err));
                        }
                        state.registered = true;
                    }
                    fd
                };

                let ops: Vec<IoOp> = validated
                    .iter()
                    .map(|r| IoOp {
                        file_offset: r.file_offset,
                        user_ptr: r.user_ptr,
                        len: r.len,
                    })
                    .collect();
                let segments = split_ops_aligned(&ops, self.config.slice_bytes);
                let batches = group_batches(
                    segments,
                    self.config.iov_bytes,
                    self.config.ior_entries as usize,
                    self.config.num_workers as usize,
                );

                match dispatch_batches(engine, fd, true, exact, batches) {
                    Ok(()) => Ok(()),
                    Err(DispatchError {
                        error: _,
                        poisoned: true,
                    }) => {
                        let leaked = {
                            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            state.poisoned = true;
                            state.cleaned = true;
                            state.file.take()
                        };
                        log::error!(
                            "torch-3fs: reader worker poisoned; leaking file handle {}",
                            self.path.display()
                        );
                        if let Some(file) = leaked {
                            std::mem::forget(file);
                        }
                        Err(Torch3fsError::IoTimeout)
                    }
                    Err(DispatchError {
                        error,
                        poisoned: false,
                    }) => Err(error),
                }
            }
        }
    }

    pub fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<(), Torch3fsError> {
        self.read_ranges(&[ReadRange {
            file_offset,
            user_ptr: dst.as_mut_ptr() as usize,
            len: dst.len(),
        }])
    }

    fn cleanup(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cleaned {
            return;
        }
        state.cleaned = true;
        if state.poisoned {
            if let Some(file) = state.file.take() {
                std::mem::forget(file);
            }
            return;
        }
        let fd = state.file.as_ref().map(|file| file.as_raw_fd());
        if state.registered {
            if let Some(fd) = fd
                && let ReaderBackend::UsrBio(engine) = &self.backend
            {
                // SAFETY: fd is still open and was registered on this reader.
                unsafe { engine.sys().dereg_fd(fd) };
            }
            state.registered = false;
        }
        drop(state.file.take());
    }
}

impl Drop for BatchFileReader {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// Validate read ranges: bounds, memory overlap, zero-length filtering.
pub fn validate_read_ranges(
    ranges: &[ReadRange],
    file_size: u64,
) -> Result<Vec<ReadRange>, Torch3fsError> {
    let mut ops = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.len == 0 {
            continue;
        }
        if range.user_ptr == 0 {
            return Err(Torch3fsError::InvalidRange(
                "null destination pointer with non-zero length".into(),
            ));
        }
        let file_end = range
            .file_offset
            .checked_add(range.len as u64)
            .ok_or_else(|| Torch3fsError::InvalidRange("file range overflow".into()))?;
        range
            .user_ptr
            .checked_add(range.len)
            .ok_or_else(|| Torch3fsError::InvalidRange("memory range overflow".into()))?;
        if file_end > file_size {
            return Err(Torch3fsError::RangeOutOfBounds);
        }
        ops.push(*range);
    }
    let mut by_mem = ops.clone();
    by_mem.sort_by_key(|r| r.user_ptr);
    for pair in by_mem.windows(2) {
        let prev_end = pair[0].user_ptr + pair[0].len;
        if prev_end > pair[1].user_ptr {
            return Err(Torch3fsError::OverlappingMemoryBuffers);
        }
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_rejects_overlap_and_oob() {
        let ranges = [
            ReadRange {
                file_offset: 0,
                user_ptr: 0x2000,
                len: 16,
            },
            ReadRange {
                file_offset: 16,
                user_ptr: 0x2000,
                len: 16,
            },
        ];
        assert_eq!(
            validate_read_ranges(&ranges, 1024).unwrap_err(),
            Torch3fsError::OverlappingMemoryBuffers
        );
        let oob = [ReadRange {
            file_offset: 1000,
            user_ptr: 0x2000,
            len: 64,
        }];
        assert_eq!(
            validate_read_ranges(&oob, 1024).unwrap_err(),
            Torch3fsError::RangeOutOfBounds
        );
        let filtered = [
            ReadRange {
                file_offset: 0,
                user_ptr: 0,
                len: 0,
            },
            ReadRange {
                file_offset: 0,
                user_ptr: 0x1000,
                len: 8,
            },
        ];
        assert_eq!(validate_read_ranges(&filtered, 1024).unwrap().len(), 1);
    }
}
