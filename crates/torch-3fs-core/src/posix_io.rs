// SPDX-License-Identifier: Apache-2.0

use std::os::fd::RawFd;

use crate::error::Torch3fsError;

/// One POSIX range operation described by raw addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosixRange {
    pub offset: u64,
    pub ptr: usize,
    pub len: usize,
}

fn io_errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

/// Write the full buffer with `pwrite`, retrying `EINTR` and partial writes.
///
/// # Safety
///
/// `ptr` must point to a readable buffer of `len` bytes that stays alive
/// until this function returns.
pub unsafe fn pwrite_full(
    fd: RawFd,
    ptr: *const u8,
    len: usize,
    offset: u64,
) -> Result<(), Torch3fsError> {
    let mut written = 0usize;
    while written < len {
        let off = offset
            .checked_add(written as u64)
            .ok_or_else(|| Torch3fsError::InvalidRange("file offset overflow".into()))?;
        let off_t = libc::off_t::try_from(off)
            .map_err(|_| Torch3fsError::InvalidRange("file offset exceeds off_t".into()))?;
        // SAFETY: caller upholds that `ptr + written` is valid for
        // `len - written` bytes until this call returns.
        let rc = unsafe {
            libc::pwrite(
                fd,
                ptr.add(written).cast::<libc::c_void>(),
                len - written,
                off_t,
            )
        };
        if rc < 0 {
            let errno = io_errno();
            if errno == libc::EINTR {
                continue;
            }
            return Err(Torch3fsError::Io {
                errno,
                message: "pwrite failed".into(),
            });
        }
        if rc == 0 {
            return Err(Torch3fsError::ShortWrite {
                expected: len,
                actual: written,
            });
        }
        written += rc as usize;
    }
    Ok(())
}

/// Read up to `len` bytes with `pread`, retrying `EINTR` and short reads until
/// EOF. Returns the number of bytes actually read.
///
/// # Safety
///
/// `ptr` must point to a writable buffer of `len` bytes that stays alive
/// until this function returns.
pub unsafe fn pread_full(
    fd: RawFd,
    ptr: *mut u8,
    len: usize,
    offset: u64,
) -> Result<usize, Torch3fsError> {
    let mut read = 0usize;
    while read < len {
        let off = offset
            .checked_add(read as u64)
            .ok_or_else(|| Torch3fsError::InvalidRange("file offset overflow".into()))?;
        let off_t = libc::off_t::try_from(off)
            .map_err(|_| Torch3fsError::InvalidRange("file offset exceeds off_t".into()))?;
        // SAFETY: caller upholds that `ptr + read` is valid for
        // `len - read` bytes until this call returns.
        let rc =
            unsafe { libc::pread(fd, ptr.add(read).cast::<libc::c_void>(), len - read, off_t) };
        if rc < 0 {
            let errno = io_errno();
            if errno == libc::EINTR {
                continue;
            }
            return Err(Torch3fsError::Io {
                errno,
                message: "pread failed".into(),
            });
        }
        if rc == 0 {
            break;
        }
        read += rc as usize;
    }
    Ok(read)
}

fn check_range(range: &PosixRange) -> Result<(), Torch3fsError> {
    if range.len == 0 {
        return Ok(());
    }
    if range.ptr == 0 {
        return Err(Torch3fsError::InvalidRange(
            "null buffer pointer with non-zero length".into(),
        ));
    }
    range
        .offset
        .checked_add(range.len as u64)
        .ok_or_else(|| Torch3fsError::InvalidRange("file range overflow".into()))?;
    range
        .ptr
        .checked_add(range.len)
        .ok_or_else(|| Torch3fsError::InvalidRange("memory range overflow".into()))?;
    Ok(())
}

fn run_parallel<T, F>(ranges: &[PosixRange], num_threads: usize, f: F) -> Result<(), Torch3fsError>
where
    T: Send,
    F: Fn(&PosixRange) -> Result<T, Torch3fsError> + Sync,
{
    if ranges.is_empty() {
        return Ok(());
    }
    let threads = num_threads.max(1).min(ranges.len());
    if threads == 1 {
        for range in ranges {
            f(range)?;
        }
        return Ok(());
    }
    let chunk = ranges.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in ranges.chunks(chunk) {
            let f_ref = &f;
            handles.push(scope.spawn(move || -> Result<(), Torch3fsError> {
                for range in part {
                    f_ref(range)?;
                }
                Ok(())
            }));
        }
        let mut first_err: Option<Torch3fsError> = None;
        for handle in handles {
            let result = handle
                .join()
                .map_err(|_| Torch3fsError::Io {
                    errno: libc::EIO,
                    message: "POSIX worker thread panicked".into(),
                })
                .and_then(|r| r);
            if let Err(err) = result
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

/// Multi-threaded `pwrite_full` across non-overlapping ranges (POSIX fallback).
pub fn pwrite_ranges(
    fd: RawFd,
    ranges: &[PosixRange],
    num_threads: usize,
) -> Result<(), Torch3fsError> {
    for range in ranges {
        check_range(range)?;
    }
    run_parallel(ranges, num_threads, |range| {
        if range.len == 0 {
            return Ok(());
        }
        // SAFETY: PosixRange pointers are validated as non-null by the caller
        // and must remain alive for the duration of the read/write operation.
        unsafe { pwrite_full(fd, range.ptr as *const u8, range.len, range.offset) }
    })
}

/// Multi-threaded `pread` across non-overlapping ranges (POSIX fallback).
pub fn pread_ranges(
    fd: RawFd,
    ranges: &[PosixRange],
    exact: bool,
    num_threads: usize,
) -> Result<(), Torch3fsError> {
    for range in ranges {
        check_range(range)?;
    }
    run_parallel(ranges, num_threads, |range| {
        if range.len == 0 {
            return Ok(());
        }
        // SAFETY: PosixRange pointers are validated as non-null by the caller
        // and must remain alive for the duration of the read/write operation.
        let actual = unsafe { pread_full(fd, range.ptr as *mut u8, range.len, range.offset)? };
        if exact && actual < range.len {
            return Err(Torch3fsError::UnexpectedEof {
                expected: range.len,
                actual,
            });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    fn temp_file(tag: &str) -> (std::path::PathBuf, std::fs::File) {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("t3fs-posix-{tag}-{}-{unique}", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&path)
            .unwrap();
        (path, file)
    }

    #[test]
    fn pwrite_and_pread_roundtrip_mt() {
        let (path, file) = temp_file("mt");
        let fd = file.as_raw_fd();
        let mut data: Vec<u8> = (0..(8 * 4096)).map(|i| (i % 251) as u8).collect();
        let n = data.len();
        let base = data.as_mut_ptr() as usize;
        let ranges = vec![
            PosixRange {
                offset: 0,
                ptr: base,
                len: 4096,
            },
            PosixRange {
                offset: 4096,
                ptr: base + 4096,
                len: 4096,
            },
            PosixRange {
                offset: 8192,
                ptr: base + 8192,
                len: n - 8192,
            },
        ];
        pwrite_ranges(fd, &ranges, 3).unwrap();

        let mut out = vec![0u8; n];
        let out_base = out.as_mut_ptr() as usize;
        let read_ranges = vec![
            PosixRange {
                offset: 0,
                ptr: out_base,
                len: 4096,
            },
            PosixRange {
                offset: 4096,
                ptr: out_base + 4096,
                len: 4096,
            },
            PosixRange {
                offset: 8192,
                ptr: out_base + 8192,
                len: n - 8192,
            },
        ];
        pread_ranges(fd, &read_ranges, true, 3).unwrap();
        assert_eq!(out, data);

        // Reading past EOF in strict mode reports UnexpectedEof.
        let mut tail = vec![0u8; 8];
        let err = pread_ranges(
            fd,
            &[PosixRange {
                offset: n as u64,
                ptr: tail.as_mut_ptr() as usize,
                len: 8,
            }],
            true,
            1,
        )
        .unwrap_err();
        assert!(matches!(err, Torch3fsError::UnexpectedEof { .. }));
        // Direct unsafe helpers also round-trip.
        let mut direct = vec![0u8; 16];
        unsafe {
            pwrite_full(fd, direct.as_ptr(), 16, n as u64).unwrap();
            let got = pread_full(fd, direct.as_mut_ptr(), 16, n as u64).unwrap();
            assert_eq!(got, 16);
        }

        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}
