// SPDX-License-Identifier: Apache-2.0

use hf3fs_usrbio_sys::SysError;

/// Unified error type for the `torch-3fs-core` engine.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Torch3fsError {
    #[error("I/O error (errno {errno}): {message}")]
    Io { errno: i32, message: String },

    #[error("3FS USRBIO error (errno {0})")]
    SysErrno(i32),

    #[error("path is not on a mounted 3FS filesystem")]
    NotOn3fs,

    #[error("3FS client library unavailable: {0}")]
    LibraryUnavailable(String),

    #[error("shared-memory resources exhausted (errno {errno})")]
    ResourceExhausted { errno: i32 },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("overlapping file ranges are not allowed")]
    OverlappingFileRanges,

    #[error("overlapping memory buffers are not allowed")]
    OverlappingMemoryBuffers,

    #[error("read range is outside of file bounds")]
    RangeOutOfBounds,

    #[error("short write: expected {expected} bytes, wrote {actual}")]
    ShortWrite { expected: usize, actual: usize },

    #[error("unexpected EOF: expected {expected} bytes, read {actual}")]
    UnexpectedEof { expected: usize, actual: usize },

    #[error("I/O timeout")]
    IoTimeout,

    #[error("USRBIO worker is permanently poisoned after an undrained timeout")]
    WorkerPoisoned,

    #[error("engine is shutting down")]
    ShuttingDown,

    #[error(
        "handle inherited across fork() from parent pid {owner_pid} (current pid {current_pid}); \
         use multiprocessing_context='spawn'"
    )]
    ForkViolation { owner_pid: u32, current_pid: u32 },

    #[error("invalid range: {0}")]
    InvalidRange(String),
}

impl Torch3fsError {
    pub fn from_errno(errno: i32) -> Self {
        if errno < 0 {
            Self::SysErrno(-errno)
        } else {
            Self::SysErrno(errno)
        }
    }

    pub fn from_io(err: std::io::Error) -> Self {
        let errno = err.raw_os_error().unwrap_or(libc::EIO);
        Self::Io {
            errno,
            message: err.to_string(),
        }
    }

    pub fn from_sys(err: SysError) -> Self {
        match err {
            SysError::Errno(errno) => Self::SysErrno(errno),
            SysError::NotOn3fs => Self::NotOn3fs,
            SysError::InvalidPath => {
                Self::InvalidConfig("path contains an interior NUL byte".to_string())
            }
        }
    }

    /// Parse a `SysError` returned during engine resource creation, classifying
    /// resource-exhaustion errnos separately so callers can decide on fallback.
    pub fn from_sys_resource(err: SysError) -> Self {
        match err {
            SysError::Errno(errno) if is_resource_exhaustion_errno(errno) => {
                Self::ResourceExhausted { errno }
            }
            other => Self::from_sys(other),
        }
    }

    pub fn errno(&self) -> Option<i32> {
        match self {
            Self::Io { errno, .. } => Some(*errno),
            Self::SysErrno(errno) => Some(*errno),
            Self::ResourceExhausted { errno } => Some(*errno),
            _ => None,
        }
    }

    pub fn is_resource_exhausted(&self) -> bool {
        matches!(self, Self::ResourceExhausted { .. })
            || self.errno().is_some_and(is_resource_exhaustion_errno)
    }
}

pub fn is_resource_exhaustion_errno(errno: i32) -> bool {
    matches!(
        errno,
        libc::ENOSPC | libc::ENOMEM | libc::EMFILE | libc::ENFILE
    )
}
