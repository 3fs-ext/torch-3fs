#![allow(dead_code)]

use std::ffi::CStr;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hf3fs_usrbio_sys::{
    Hf3fsCqe, Hf3fsIor, Hf3fsIov, MockRawUsrBio, NormalizedUsrBio, SysError, SysResult,
    ThreeFsAbiGeneration, UsrBioSys,
};
use torch_3fs_core::EngineConfig;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MountAction {
    On3fs(PathBuf),
    NotOn3fs,
    Errno(i32),
}

/// Test USRBIO backend delegating to the normalized mock while allowing the
/// mount-resolution result to be injected.
#[derive(Debug)]
pub struct TestSys {
    pub inner: NormalizedUsrBio<MockRawUsrBio>,
    action: Mutex<MountAction>,
    ior_size_override: Mutex<Option<usize>>,
}

impl TestSys {
    pub fn new(action: MountAction) -> Self {
        Self {
            inner: NormalizedUsrBio::new(MockRawUsrBio::new()),
            action: Mutex::new(action),
            ior_size_override: Mutex::new(None),
        }
    }

    pub fn set_mount_action(&self, action: MountAction) {
        *self.action.lock().unwrap() = action;
    }

    pub fn set_ior_size_override(&self, size: Option<usize>) {
        *self.ior_size_override.lock().unwrap() = size;
    }

    pub fn raw(&self) -> &MockRawUsrBio {
        self.inner.raw()
    }
}

impl UsrBioSys for TestSys {
    fn abi_generation(&self) -> ThreeFsAbiGeneration {
        self.inner.abi_generation()
    }

    fn ior_size(&self, entries: i32) -> usize {
        self.ior_size_override
            .lock()
            .unwrap()
            .unwrap_or_else(|| self.inner.ior_size(entries))
    }

    fn is_hf3fs(&self, fd: RawFd) -> bool {
        self.inner.is_hf3fs(fd)
    }

    fn resolve_mount_point(&self, _path: &Path) -> SysResult<PathBuf> {
        match self.action.lock().unwrap().clone() {
            MountAction::On3fs(mount) => Ok(mount),
            MountAction::NotOn3fs => Err(SysError::NotOn3fs),
            MountAction::Errno(errno) => Err(SysError::Errno(errno)),
        }
    }

    unsafe fn reg_fd(&self, fd: RawFd, flags: u64) -> SysResult<()> {
        unsafe { self.inner.reg_fd(fd, flags) }
    }

    unsafe fn dereg_fd(&self, fd: RawFd) {
        unsafe { self.inner.dereg_fd(fd) }
    }

    unsafe fn iov_create(
        &self,
        iov: *mut Hf3fsIov,
        mount: &CStr,
        size: usize,
        block_size: usize,
        numa: i32,
    ) -> SysResult<()> {
        unsafe { self.inner.iov_create(iov, mount, size, block_size, numa) }
    }

    unsafe fn iov_destroy(&self, iov: *mut Hf3fsIov) {
        unsafe { self.inner.iov_destroy(iov) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn ior_create4(
        &self,
        ior: *mut Hf3fsIor,
        mount: &CStr,
        entries: i32,
        for_read: bool,
        io_depth: i32,
        timeout_ms: i32,
        numa: i32,
        flags: u64,
    ) -> SysResult<()> {
        unsafe {
            self.inner.ior_create4(
                ior, mount, entries, for_read, io_depth, timeout_ms, numa, flags,
            )
        }
    }

    unsafe fn ior_destroy(&self, ior: *mut Hf3fsIor) {
        unsafe { self.inner.ior_destroy(ior) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn prep_io(
        &self,
        ior: *const Hf3fsIor,
        iov: *const Hf3fsIov,
        read: bool,
        ptr: *mut u8,
        fd: RawFd,
        off: usize,
        len: u64,
        userdata: usize,
    ) -> SysResult<i32> {
        unsafe {
            self.inner
                .prep_io(ior, iov, read, ptr, fd, off, len, userdata)
        }
    }

    unsafe fn submit_ios(&self, ior: *const Hf3fsIor) -> SysResult<()> {
        unsafe { self.inner.submit_ios(ior) }
    }

    unsafe fn wait_for_ios(
        &self,
        ior: *const Hf3fsIor,
        cqes: &mut [Hf3fsCqe],
        min_results: i32,
        abs_timeout: Option<&libc::timespec>,
    ) -> SysResult<usize> {
        unsafe { self.inner.wait_for_ios(ior, cqes, min_results, abs_timeout) }
    }
}

pub fn small_config() -> EngineConfig {
    EngineConfig {
        num_workers: 1,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 1024 * 1024,
        stream_buffer_bytes: 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 1_000,
        shutdown_drain_ms: 1_000,
        ..EngineConfig::default()
    }
}

pub fn four_worker_config() -> EngineConfig {
    EngineConfig {
        num_workers: 4,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 1_000,
        shutdown_drain_ms: 1_000,
        ..EngineConfig::default()
    }
}

static DIR_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct TempDir {
    pub path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let n = DIR_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "torch3fs-gate-{tag}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub fn temp_sys_on_mock_mount() -> Arc<TestSys> {
    Arc::new(TestSys::new(MountAction::On3fs(PathBuf::from("/mock/3fs"))))
}

pub fn tmp_files_in(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().starts_with(".t3fs.tmp."))
                .unwrap_or(false)
        })
        .collect()
}
