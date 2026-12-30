// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::ffi::CString;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use hf3fs_usrbio_sys::{
    DlopenError, DlopenRawUsrBio, HF3FS_IOR_FORBID_READ_HOLES, HF3FS_IOR_STRICT_BATCH, Hf3fsCqe,
    Hf3fsIor, Hf3fsIov, NormalizedUsrBio, SysError, ThreeFsAbiGeneration, UsrBioSys,
};

use crate::config::EngineConfig;
use crate::error::Torch3fsError;
use crate::fork_guard::PidGuard;
use crate::mount::{TargetMount, resolve_target_mount};

/// One range operation dispatched to a USRBIO worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoOp {
    pub file_offset: u64,
    pub user_ptr: usize,
    pub len: usize,
}

/// Failure returned from a worker dispatch, carrying whether the worker was
/// permanently poisoned (inflight SQE could not be drained).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchError {
    pub error: Torch3fsError,
    pub poisoned: bool,
}

impl DispatchError {
    fn new(error: Torch3fsError, poisoned: bool) -> Self {
        Self { error, poisoned }
    }
}

struct Job {
    fd: RawFd,
    for_read: bool,
    exact: bool,
    ops: Vec<IoOp>,
    reply: SyncSender<JobResponse>,
}

#[derive(Debug)]
struct JobResponse {
    result: Result<(), Torch3fsError>,
    poisoned: bool,
}

enum WorkerMsg {
    Job(Job),
    Stop,
}

struct WorkerHandle {
    sender: Mutex<Option<Sender<WorkerMsg>>>,
    poisoned: Arc<AtomicBool>,
    join: Mutex<Option<JoinHandle<()>>>,
}

/// Per-mount thread-bound USRBIO worker pool.
pub struct UsrBioEngine {
    sys: Arc<dyn UsrBioSys>,
    config: EngineConfig,
    mount: PathBuf,
    pid_guard: PidGuard,
    shutting_down: AtomicBool,
    next_worker: AtomicUsize,
    workers: Vec<WorkerHandle>,
}

impl std::fmt::Debug for UsrBioEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UsrBioEngine")
            .field("mount", &self.mount)
            .field("config", &self.config)
            .field("shutting_down", &self.shutting_down)
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl UsrBioEngine {
    pub fn new(
        sys: Arc<dyn UsrBioSys>,
        config: &EngineConfig,
        mount: &Path,
    ) -> Result<Arc<Self>, Torch3fsError> {
        config.validate()?;
        let mount_cstr = CString::new(mount.as_os_str().as_encoded_bytes())
            .map_err(|_| Torch3fsError::InvalidConfig("mount path contains NUL".into()))?;

        let mut workers = Vec::with_capacity(config.num_workers as usize);
        for index in 0..config.num_workers {
            let (tx, rx) = mpsc::channel::<WorkerMsg>();
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Torch3fsError>>(1);
            let poisoned = Arc::new(AtomicBool::new(false));
            let worker_sys = Arc::clone(&sys);
            let worker_config = config.clone();
            let worker_mount = mount_cstr.clone();
            let worker_poisoned = Arc::clone(&poisoned);

            let thread_name = format!("torch-3fs-worker-{index}");
            let join = thread::Builder::new()
                .name(thread_name)
                .spawn(move || {
                    worker_main(
                        worker_sys,
                        worker_config,
                        worker_mount,
                        rx,
                        ready_tx,
                        worker_poisoned,
                    );
                })
                .map_err(Torch3fsError::from_io)?;

            match ready_rx.recv() {
                Ok(Ok(())) => {
                    workers.push(WorkerHandle {
                        sender: Mutex::new(Some(tx)),
                        poisoned,
                        join: Mutex::new(Some(join)),
                    });
                }
                Ok(Err(err)) => {
                    let _ = join.join();
                    stop_and_join_workers(&workers);
                    return Err(err);
                }
                Err(_) => {
                    let _ = join.join();
                    stop_and_join_workers(&workers);
                    return Err(Torch3fsError::WorkerPoisoned);
                }
            }
        }

        Ok(Arc::new(Self {
            sys,
            config: config.clone(),
            mount: mount.to_path_buf(),
            pid_guard: PidGuard::new(),
            shutting_down: AtomicBool::new(false),
            next_worker: AtomicUsize::new(0),
            workers,
        }))
    }

    pub fn sys(&self) -> &Arc<dyn UsrBioSys> {
        &self.sys
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn mount(&self) -> &Path {
        &self.mount
    }

    pub fn pid_guard(&self) -> PidGuard {
        self.pid_guard
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    pub fn mark_shutting_down(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    pub fn has_poisoned_worker(&self) -> bool {
        self.workers
            .iter()
            .any(|w| w.poisoned.load(Ordering::SeqCst))
    }

    pub fn all_workers_poisoned(&self) -> bool {
        !self.workers.is_empty()
            && self
                .workers
                .iter()
                .all(|w| w.poisoned.load(Ordering::SeqCst))
    }

    /// Dispatch one batch of non-overlapping operations and wait for all CQEs.
    pub fn dispatch(
        &self,
        fd: RawFd,
        for_read: bool,
        exact: bool,
        ops: Vec<IoOp>,
    ) -> Result<(), DispatchError> {
        if !self.pid_guard.is_owner_process() {
            return Err(DispatchError::new(
                Torch3fsError::ForkViolation {
                    owner_pid: self.pid_guard.owner_pid(),
                    current_pid: PidGuard::current_pid(),
                },
                false,
            ));
        }
        if self.is_shutting_down() {
            return Err(DispatchError::new(Torch3fsError::ShuttingDown, false));
        }
        if ops.is_empty() {
            return Ok(());
        }

        let Some(worker) = self.pick_worker() else {
            // No job was assigned, so no SQE belongs to this caller.
            return Err(DispatchError::new(Torch3fsError::WorkerPoisoned, false));
        };
        let sender = {
            let guard = worker.sender.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let Some(sender) = sender else {
            return Err(DispatchError::new(Torch3fsError::ShuttingDown, false));
        };

        let (reply_tx, reply_rx) = mpsc::sync_channel::<JobResponse>(1);
        let job = Job {
            fd,
            for_read,
            exact,
            ops,
            reply: reply_tx,
        };
        if sender.send(WorkerMsg::Job(job)).is_err() {
            // Channel closed before the job could be queued: no SQEs were
            // submitted to the ring on behalf of this caller.
            return Err(DispatchError::new(Torch3fsError::WorkerPoisoned, false));
        }
        match reply_rx.recv() {
            Ok(resp) => match resp.result {
                Ok(()) => Ok(()),
                Err(err) => Err(DispatchError::new(err, resp.poisoned)),
            },
            Err(_) => Err(if worker.poisoned.load(Ordering::SeqCst) {
                DispatchError::new(Torch3fsError::IoTimeout, true)
            } else {
                DispatchError::new(Torch3fsError::WorkerPoisoned, false)
            }),
        }
    }

    fn pick_worker(&self) -> Option<&WorkerHandle> {
        let len = self.workers.len();
        if len == 0 {
            return None;
        }
        let start = self.next_worker.fetch_add(1, Ordering::SeqCst) % len;
        for offset in 0..len {
            let worker = &self.workers[(start + offset) % len];
            if !worker.poisoned.load(Ordering::SeqCst) {
                return Some(worker);
            }
        }
        None
    }

    fn join_workers(&self) {
        for worker in &self.workers {
            let sender = worker
                .sender
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(sender) = sender {
                let _ = sender.send(WorkerMsg::Stop);
            }
        }
        for worker in &self.workers {
            let handle = worker.join.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for UsrBioEngine {
    fn drop(&mut self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        if !self.pid_guard.is_owner_process() {
            // Never wait for parent threads or destroy parent resources from a
            // fork() child.
            return;
        }
        self.join_workers();
    }
}

fn stop_and_join_workers(workers: &[WorkerHandle]) {
    for worker in workers {
        let sender = worker
            .sender
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(sender) = sender {
            let _ = sender.send(WorkerMsg::Stop);
        }
    }
    for worker in workers {
        let handle = worker.join.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

fn worker_main(
    sys: Arc<dyn UsrBioSys>,
    config: EngineConfig,
    mount: CString,
    rx: Receiver<WorkerMsg>,
    ready_tx: SyncSender<Result<(), Torch3fsError>>,
    poisoned: Arc<AtomicBool>,
) {
    let mut iov = Hf3fsIov::zeroed();
    let mut ior_read = Hf3fsIor::zeroed();
    let mut ior_write = Hf3fsIor::zeroed();

    let init = (|| -> Result<(), Torch3fsError> {
        // SAFETY: iov is a valid exclusive output struct; mount is NUL-terminated.
        unsafe { sys.iov_create(&mut iov, &mount, config.iov_bytes, 0, config.numa_node) }
            .map_err(Torch3fsError::from_sys_resource)?;

        let abi = sys.abi_generation();
        let write_flags = match abi {
            ThreeFsAbiGeneration::Vnext => HF3FS_IOR_STRICT_BATCH,
            ThreeFsAbiGeneration::Main => 0,
        };
        let read_flags = match abi {
            ThreeFsAbiGeneration::Vnext => {
                let mut flags = HF3FS_IOR_STRICT_BATCH;
                if config.forbid_read_holes {
                    flags |= HF3FS_IOR_FORBID_READ_HOLES;
                }
                flags
            }
            ThreeFsAbiGeneration::Main => 0,
        };

        // SAFETY: ior_write is a valid output struct, mount is NUL-terminated.
        if let Err(err) = unsafe {
            sys.ior_create4(
                &mut ior_write,
                &mount,
                config.ior_entries as i32,
                false,
                0,
                0,
                config.numa_node,
                write_flags,
            )
        } {
            // SAFETY: iov was created successfully above.
            unsafe { sys.iov_destroy(&mut iov) };
            return Err(Torch3fsError::from_sys_resource(err));
        }

        // SAFETY: ior_read is a valid output struct, mount is NUL-terminated.
        if let Err(err) = unsafe {
            sys.ior_create4(
                &mut ior_read,
                &mount,
                config.ior_entries as i32,
                true,
                0,
                0,
                config.numa_node,
                read_flags,
            )
        } {
            // SAFETY: ior_write/iov were created successfully above.
            unsafe {
                sys.ior_destroy(&mut ior_write);
                sys.iov_destroy(&mut iov);
            }
            return Err(Torch3fsError::from_sys_resource(err));
        }
        Ok(())
    })();

    if let Err(err) = init {
        let _ = ready_tx.send(Err(err));
        return;
    }
    if ready_tx.send(Ok(())).is_err() {
        // SAFETY: resources were created in this worker.
        unsafe {
            sys.ior_destroy(&mut ior_read);
            sys.ior_destroy(&mut ior_write);
            sys.iov_destroy(&mut iov);
        }
        return;
    }

    let mut poisoned_here = false;
    while let Ok(msg) = rx.recv() {
        match msg {
            WorkerMsg::Job(job) => {
                let response = execute_job(&*sys, &config, &mut iov, &ior_read, &ior_write, &job);
                let stop_after = response.poisoned;
                if stop_after {
                    poisoned.store(true, Ordering::SeqCst);
                    poisoned_here = true;
                }
                let _ = job.reply.send(response);
                if stop_after {
                    break;
                }
            }
            WorkerMsg::Stop => break,
        }
    }

    if !poisoned_here && !poisoned.load(Ordering::SeqCst) {
        // SAFETY: all CQEs were reaped before leaving the loop; resources were
        // created in this thread.
        unsafe {
            sys.ior_destroy(&mut ior_read);
            sys.ior_destroy(&mut ior_write);
            sys.iov_destroy(&mut iov);
        }
    }
}

#[derive(Clone, Copy)]
struct OpMeta {
    expected_len: usize,
    user_ptr: usize,
    iov_off: usize,
}

struct FlushOutcome {
    poisoned: bool,
    error: Option<Torch3fsError>,
}

fn set_first(slot: &mut Option<Torch3fsError>, err: Torch3fsError) {
    if slot.is_none() {
        *slot = Some(err);
    }
}

fn realtime_now() -> libc::timespec {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid writable timespec.
    unsafe {
        libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts);
    }
    ts
}

fn deadline_after_ms(ms: u64) -> libc::timespec {
    let now = realtime_now();
    let total_ns = (now.tv_nsec as i128) + (ms as i128) * 1_000_000;
    let extra_sec = (total_ns / 1_000_000_000) as i64;
    let nsec = (total_ns % 1_000_000_000) as i64;
    libc::timespec {
        tv_sec: now.tv_sec + extra_sec,
        tv_nsec: nsec as _,
    }
}

fn time_reached(deadline: &libc::timespec) -> bool {
    let now = realtime_now();
    if now.tv_sec != deadline.tv_sec {
        now.tv_sec > deadline.tv_sec
    } else {
        now.tv_nsec >= deadline.tv_nsec
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_sub_batch(
    sys: &dyn UsrBioSys,
    config: &EngineConfig,
    ior: &Hf3fsIor,
    iov: &Hf3fsIov,
    for_read: bool,
    exact: bool,
    meta: &mut Vec<OpMeta>,
    cqes: &mut [Hf3fsCqe],
    iov_cursor: &mut usize,
) -> FlushOutcome {
    let prepped = meta.len();
    if prepped == 0 {
        *iov_cursor = 0;
        return FlushOutcome {
            poisoned: false,
            error: None,
        };
    }

    let mut first_error: Option<Torch3fsError> = None;

    // A submit error does not prove that no SQE is in flight (main ABI daemon
    // may already have observed prepped SQEs), so still drain.
    if let Err(err) = unsafe { sys.submit_ios(ior) } {
        set_first(&mut first_error, Torch3fsError::from_sys(err));
    }

    let deadline = deadline_after_ms(config.io_timeout_ms);
    let mut reaped = 0usize;
    let mut timed_out = false;

    while reaped < prepped {
        let remaining = prepped - reaped;
        let result = unsafe {
            sys.wait_for_ios(
                ior,
                &mut cqes[reaped..prepped],
                remaining as i32,
                Some(&deadline),
            )
        };
        match result {
            Ok(got) if got > 0 => {
                reaped += got.min(remaining);
            }
            Ok(_) => {
                if time_reached(&deadline) {
                    timed_out = true;
                    break;
                }
                thread::sleep(Duration::from_micros(100));
            }
            Err(SysError::Errno(libc::EINTR)) => continue,
            Err(err) => {
                set_first(&mut first_error, Torch3fsError::from_sys(err));
                break;
            }
        }
    }

    if reaped < prepped {
        if timed_out && first_error.is_none() {
            set_first(&mut first_error, Torch3fsError::IoTimeout);
        }
        // Single absolute grace deadline; never refresh per iteration.
        let grace_end = deadline_after_ms(config.shutdown_drain_ms);
        while reaped < prepped {
            if time_reached(&grace_end) {
                break;
            }
            let remaining = prepped - reaped;
            let result = unsafe {
                sys.wait_for_ios(
                    ior,
                    &mut cqes[reaped..prepped],
                    remaining as i32,
                    Some(&grace_end),
                )
            };
            match result {
                Ok(got) if got > 0 => {
                    reaped += got.min(remaining);
                }
                Ok(_) => {
                    thread::yield_now();
                }
                Err(SysError::Errno(libc::EINTR)) => continue,
                Err(err) => {
                    set_first(&mut first_error, Torch3fsError::from_sys(err));
                    thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }

    if reaped < prepped {
        // Inflight SQE survives past the grace deadline: poison the worker
        // and leak its iov/ior rather than violating DMA lifetime rules.
        return FlushOutcome {
            poisoned: true,
            error: Some(Torch3fsError::IoTimeout),
        };
    }

    validate_cqes(
        &cqes[..reaped],
        meta,
        iov,
        for_read,
        exact,
        &mut first_error,
    );

    meta.clear();
    *iov_cursor = 0;
    FlushOutcome {
        poisoned: false,
        error: first_error,
    }
}

fn validate_cqes(
    cqes: &[Hf3fsCqe],
    meta: &[OpMeta],
    iov: &Hf3fsIov,
    for_read: bool,
    exact: bool,
    first_error: &mut Option<Torch3fsError>,
) {
    let mut seen = vec![false; meta.len()];
    for cqe in cqes {
        let idx = cqe.userdata as usize;
        if idx >= meta.len() {
            set_first(first_error, Torch3fsError::SysErrno(libc::EIO));
            continue;
        }
        if seen[idx] {
            set_first(first_error, Torch3fsError::SysErrno(libc::EIO));
            continue;
        }
        seen[idx] = true;
        let op = meta[idx];
        let result = cqe.result;
        if result < 0 {
            let errno = if result == i64::MIN {
                libc::EIO
            } else {
                (-result) as i32
            };
            set_first(first_error, Torch3fsError::SysErrno(errno));
            continue;
        }
        let expected = op.expected_len as i64;
        if !for_read {
            if result < expected {
                set_first(
                    first_error,
                    Torch3fsError::ShortWrite {
                        expected: op.expected_len,
                        actual: result as usize,
                    },
                );
            } else if result > expected {
                set_first(first_error, Torch3fsError::SysErrno(libc::EIO));
            }
            continue;
        }

        if exact {
            if result < expected {
                set_first(
                    first_error,
                    Torch3fsError::UnexpectedEof {
                        expected: op.expected_len,
                        actual: result as usize,
                    },
                );
                continue;
            }
            if result > expected {
                set_first(first_error, Torch3fsError::SysErrno(libc::EIO));
                continue;
            }
            // SAFETY: iov_off..iov_off+expected lies inside iov and user_ptr
            // was validated by the caller for expected bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    iov.base.add(op.iov_off),
                    op.user_ptr as *mut u8,
                    op.expected_len,
                );
            }
        } else {
            let actual = (result as usize).min(op.expected_len);
            if actual > 0 {
                // SAFETY: copy only the bytes actually transferred, never the
                // uninitialized tail of the iov.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        iov.base.add(op.iov_off),
                        op.user_ptr as *mut u8,
                        actual,
                    );
                }
            }
        }
    }
    if seen.iter().any(|&done| !done) {
        set_first(first_error, Torch3fsError::SysErrno(libc::EIO));
    }
}

fn execute_job(
    sys: &dyn UsrBioSys,
    config: &EngineConfig,
    iov: &mut Hf3fsIov,
    ior_read: &Hf3fsIor,
    ior_write: &Hf3fsIor,
    job: &Job,
) -> JobResponse {
    let max_batch = config.ior_entries as usize;
    let mut cqes = vec![Hf3fsCqe::zeroed(); max_batch];
    let mut meta: Vec<OpMeta> = Vec::with_capacity(max_batch);
    let mut iov_cursor = 0usize;
    let mut final_error: Option<Torch3fsError> = None;
    let mut poisoned = false;

    let ior = if job.for_read { ior_read } else { ior_write };
    let iov_size = if iov.size == 0 {
        config.iov_bytes
    } else {
        iov.size
    };

    'ops: for op in &job.ops {
        if op.len == 0 {
            continue;
        }
        if op.len > iov_size {
            set_first(
                &mut final_error,
                Torch3fsError::InvalidRange(format!(
                    "segment length {} exceeds iov size {iov_size}",
                    op.len
                )),
            );
            break;
        }
        if meta.len() == max_batch || iov_cursor + op.len > iov_size {
            let outcome = flush_sub_batch(
                sys,
                config,
                ior,
                iov,
                job.for_read,
                job.exact,
                &mut meta,
                &mut cqes,
                &mut iov_cursor,
            );
            if outcome.poisoned {
                poisoned = true;
                break 'ops;
            }
            if let Some(err) = outcome.error {
                final_error = Some(err);
                break 'ops;
            }
        }

        let mut attempt = 0u8;
        loop {
            if !job.for_read {
                // SAFETY: op.user_ptr/op.len was validated by the caller and
                // iov_cursor + len <= iov.size.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        op.user_ptr as *const u8,
                        iov.base.add(iov_cursor),
                        op.len,
                    );
                }
            }
            let idx = meta.len();
            let offset = match usize::try_from(op.file_offset) {
                Ok(v) => v,
                Err(_) => {
                    set_first(
                        &mut final_error,
                        Torch3fsError::InvalidRange("file offset exceeds usize".into()),
                    );
                    break 'ops;
                }
            };
            // SAFETY: ior/iov valid, ptr inside iov.
            let prep = unsafe {
                sys.prep_io(
                    ior,
                    iov,
                    job.for_read,
                    iov.base.add(iov_cursor),
                    job.fd,
                    offset,
                    op.len as u64,
                    idx,
                )
            };
            match prep {
                Ok(_slot) => {
                    meta.push(OpMeta {
                        expected_len: op.len,
                        user_ptr: op.user_ptr,
                        iov_off: iov_cursor,
                    });
                    iov_cursor += op.len;
                    break;
                }
                Err(SysError::Errno(libc::EAGAIN)) => {
                    if meta.is_empty() || attempt >= 1 {
                        set_first(&mut final_error, Torch3fsError::SysErrno(libc::EAGAIN));
                        break 'ops;
                    }
                    // Flush current batch to free ring slots, then retry once.
                    let outcome = flush_sub_batch(
                        sys,
                        config,
                        ior,
                        iov,
                        job.for_read,
                        job.exact,
                        &mut meta,
                        &mut cqes,
                        &mut iov_cursor,
                    );
                    if outcome.poisoned {
                        poisoned = true;
                        break 'ops;
                    }
                    if let Some(err) = outcome.error {
                        final_error = Some(err);
                        break 'ops;
                    }
                    attempt += 1;
                }
                Err(err) => {
                    let prep_err = Torch3fsError::from_sys(err);
                    if !meta.is_empty() {
                        // Flush/drain already-prepped SQEs before reporting the
                        // segment error so the strict-batch ring stays clean.
                        let outcome = flush_sub_batch(
                            sys,
                            config,
                            ior,
                            iov,
                            job.for_read,
                            job.exact,
                            &mut meta,
                            &mut cqes,
                            &mut iov_cursor,
                        );
                        if outcome.poisoned {
                            poisoned = true;
                            break 'ops;
                        }
                    }
                    set_first(&mut final_error, prep_err);
                    break 'ops;
                }
            }
        }
    }

    if !poisoned && !meta.is_empty() {
        let outcome = flush_sub_batch(
            sys,
            config,
            ior,
            iov,
            job.for_read,
            job.exact,
            &mut meta,
            &mut cqes,
            &mut iov_cursor,
        );
        if outcome.poisoned {
            poisoned = true;
        } else if let Some(err) = outcome.error {
            set_first(&mut final_error, err);
        }
    }

    let result = if poisoned {
        Err(Torch3fsError::IoTimeout)
    } else {
        match final_error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    };
    JobResponse { result, poisoned }
}

/// Outcome of resolving a target path and acquiring a backend.
#[derive(Debug, Clone)]
pub enum Backend {
    UsrBio(Arc<UsrBioEngine>),
    Posix,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct EngineKey {
    mount: PathBuf,
    pid: u32,
    config: EngineConfig,
}

type SysCache = Mutex<HashMap<Option<PathBuf>, Option<Arc<dyn UsrBioSys>>>>;

/// Process-local engine cache keyed by `(mount_point, pid, config)`.
pub struct EngineRegistry {
    injected_sys: Option<Arc<dyn UsrBioSys>>,
    sys_cache: SysCache,
    entries: Mutex<HashMap<EngineKey, Arc<UsrBioEngine>>>,
}

impl std::fmt::Debug for EngineRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineRegistry")
            .field("has_injected_sys", &self.injected_sys.is_some())
            .finish_non_exhaustive()
    }
}

/// Resolve the effective 3FS client library path, honoring explicit config
/// first and then `TORCH_3FS_LIB_PATH` / `LANCE_3FS_LIB_PATH` when
/// `config.lib_path` is `None`.
fn effective_lib_path(config: &EngineConfig) -> Option<PathBuf> {
    if let Some(path) = &config.lib_path {
        return Some(path.clone());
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

impl EngineRegistry {
    fn new_default() -> Self {
        Self {
            injected_sys: None,
            sys_cache: Mutex::new(HashMap::new()),
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Create an isolated registry using a caller-provided USRBIO backend
    /// (used by tests and embedders).
    pub fn with_sys(sys: Arc<dyn UsrBioSys>) -> Self {
        Self {
            injected_sys: Some(sys),
            sys_cache: Mutex::new(HashMap::new()),
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<EngineRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new_default)
    }

    fn resolve_sys(
        &self,
        config: &EngineConfig,
    ) -> Result<Option<Arc<dyn UsrBioSys>>, Torch3fsError> {
        if let Some(sys) = &self.injected_sys {
            return Ok(Some(Arc::clone(sys)));
        }
        let effective_lib_path = effective_lib_path(config);
        let key = effective_lib_path.clone();
        {
            let cache = self.sys_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(found) = cache.get(&key) {
                return Ok(found.clone());
            }
        }
        let loaded = match DlopenRawUsrBio::load(effective_lib_path.as_deref()) {
            Ok(raw) => Some(Arc::new(NormalizedUsrBio::new(raw)) as Arc<dyn UsrBioSys>),
            Err(DlopenError::NotFound { .. }) => None,
            Err(err) => return Err(Torch3fsError::LibraryUnavailable(err.to_string())),
        };
        self.sys_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, loaded.clone());
        Ok(loaded)
    }

    /// Resolve target mount and choose USRBIO vs POSIX fallback according to
    /// `fallback_posix` and the v1.2 error boundary rules.
    pub fn probe_backend(
        &self,
        target: &Path,
        config: &EngineConfig,
    ) -> Result<Backend, Torch3fsError> {
        config.validate()?;

        let Some(sys) = self.resolve_sys(config)? else {
            return if config.fallback_posix {
                Ok(Backend::Posix)
            } else {
                Err(Torch3fsError::LibraryUnavailable(
                    "libhf3fs_api_shared.so not found and fallback_posix=false".into(),
                ))
            };
        };

        let mount = match resolve_target_mount(sys.as_ref(), target)? {
            TargetMount::ThreeFs(mount) => mount,
            TargetMount::NotOn3fs => {
                return if config.fallback_posix {
                    Ok(Backend::Posix)
                } else {
                    Err(Torch3fsError::NotOn3fs)
                };
            }
        };

        // A healthy cached engine owns its /dev/shm allocation already; do
        // not re-run the budget check before returning it.
        if let Some(engine) = self.lookup_cached_engine(&mount, config)? {
            return Ok(Backend::UsrBio(engine));
        }

        if let Err(err) = config.check_shm_budget(sys.as_ref(), &mount) {
            if err.is_resource_exhausted() && config.fallback_posix {
                log::warn!(
                    "torch-3fs: falling back to POSIX because /dev/shm budget check failed: {err}"
                );
                return Ok(Backend::Posix);
            }
            return Err(err);
        }

        match self.get_or_create_with_sys(Some(sys), &mount, config) {
            Ok(engine) => Ok(Backend::UsrBio(engine)),
            Err(err) if err.is_resource_exhausted() && config.fallback_posix => {
                log::warn!(
                    "torch-3fs: falling back to POSIX because engine init exhausted resources: {err}"
                );
                Ok(Backend::Posix)
            }
            Err(err) => Err(err),
        }
    }

    fn lookup_cached_engine(
        &self,
        mount: &Path,
        config: &EngineConfig,
    ) -> Result<Option<Arc<UsrBioEngine>>, Torch3fsError> {
        let key = EngineKey {
            mount: mount.to_path_buf(),
            pid: std::process::id(),
            config: config.clone(),
        };
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(engine) = entries.get(&key) else {
            return Ok(None);
        };
        if engine.is_shutting_down() {
            return Err(Torch3fsError::ShuttingDown);
        }
        if engine.all_workers_poisoned() {
            let evicted = entries.remove(&key);
            drop(entries);
            drop(evicted);
            return Ok(None);
        }
        Ok(Some(Arc::clone(engine)))
    }

    /// Get or create a USRBIO engine for an already-resolved 3FS mount.
    pub fn get_or_create(
        &self,
        mount: &Path,
        config: &EngineConfig,
    ) -> Result<Arc<UsrBioEngine>, Torch3fsError> {
        config.validate()?;
        let Some(sys) = self.resolve_sys(config)? else {
            return Err(Torch3fsError::LibraryUnavailable(
                "libhf3fs_api_shared.so not found".into(),
            ));
        };
        self.get_or_create_with_sys(Some(sys), mount, config)
    }

    fn get_or_create_with_sys(
        &self,
        sys: Option<Arc<dyn UsrBioSys>>,
        mount: &Path,
        config: &EngineConfig,
    ) -> Result<Arc<UsrBioEngine>, Torch3fsError> {
        let Some(sys) = sys else {
            return Err(Torch3fsError::LibraryUnavailable(
                "libhf3fs_api_shared.so not found".into(),
            ));
        };
        if let Some(engine) = self.lookup_cached_engine(mount, config)? {
            return Ok(engine);
        }
        let key = EngineKey {
            mount: mount.to_path_buf(),
            pid: std::process::id(),
            config: config.clone(),
        };
        let engine = UsrBioEngine::new(sys, config, mount)?;
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = entries.get(&key) {
            if existing.is_shutting_down() {
                return Err(Torch3fsError::ShuttingDown);
            }
            if !existing.all_workers_poisoned() {
                return Ok(Arc::clone(existing));
            }
            entries.remove(&key);
        }
        entries.insert(key, Arc::clone(&engine));
        Ok(engine)
    }

    /// Set `shutting_down` on all current-pid engines and remove them from the
    /// registry. Engines still referenced externally will finish joining when
    /// their last `Arc` drops.
    pub fn shutdown(&self) {
        let current_pid = std::process::id();
        let removed: Vec<Arc<UsrBioEngine>> = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<EngineKey> = entries
                .keys()
                .filter(|key| key.pid == current_pid)
                .cloned()
                .collect();
            let mut removed = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some(engine) = entries.remove(&key) {
                    engine.mark_shutting_down();
                    removed.push(engine);
                }
            }
            removed
        };
        drop(removed);
    }

    /// Public global shutdown hook (`torch_3fs.shutdown_engines()`).
    pub fn shutdown_all() -> Result<(), Torch3fsError> {
        Self::global().shutdown();
        Ok(())
    }
}

/// Free-function alias for Python bindings.
pub fn shutdown_all_engines() -> Result<(), Torch3fsError> {
    EngineRegistry::shutdown_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_cqes_rejects_duplicate_and_missing_userdata() {
        let iov = Hf3fsIov::zeroed();
        let meta = vec![OpMeta {
            expected_len: 4,
            user_ptr: 0,
            iov_off: 0,
        }];
        let cqe = Hf3fsCqe {
            index: 0,
            reserved: 0,
            result: 4,
            userdata: std::ptr::null(),
        };
        let mut err = None;
        validate_cqes(&[cqe], &meta, &iov, false, true, &mut err);
        assert!(err.is_none());

        let mut err = None;
        validate_cqes(&[cqe, cqe], &meta, &iov, false, true, &mut err);
        assert!(matches!(
            err,
            Some(Torch3fsError::SysErrno(e)) if e == libc::EIO
        ));

        let meta_two = vec![
            OpMeta {
                expected_len: 4,
                user_ptr: 0,
                iov_off: 0,
            },
            OpMeta {
                expected_len: 4,
                user_ptr: 0,
                iov_off: 4,
            },
        ];
        let mut err = None;
        validate_cqes(&[cqe], &meta_two, &iov, false, true, &mut err);
        assert!(matches!(
            err,
            Some(Torch3fsError::SysErrno(e)) if e == libc::EIO
        ));
    }
}
