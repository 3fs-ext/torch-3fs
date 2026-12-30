mod common;

use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Arc;

use common::{MountAction, TempDir, TestSys};
use hf3fs_usrbio_sys::UsrBioSys;
use torch_3fs_core::{AtomicFileWriter, BatchFileReader, EngineConfig, EngineRegistry, ReadRange};

fn main() {
    let code = run();
    if code != 0 {
        eprintln!("fork_safety gate FAILED with code {code}");
        std::process::exit(code);
    }
    println!("fork_safety gate passed");
}

fn run() -> i32 {
    let dir = TempDir::new("fork");
    let sys = Arc::new(TestSys::new(MountAction::On3fs("/mock/3fs".into())));
    let dyn_sys: Arc<dyn UsrBioSys> = sys.clone();
    let registry = EngineRegistry::with_sys(dyn_sys.clone());
    let cfg = EngineConfig {
        num_workers: 2,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 1024 * 1024,
        stream_buffer_bytes: 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 2_000,
        shutdown_drain_ms: 1_000,
        ..EngineConfig::default()
    };
    let final_path = dir.path.join("forked.bin");
    let mut writer =
        Some(AtomicFileWriter::create_with_registry(&final_path, &cfg, &registry).unwrap());
    let writer_ref = writer.as_mut().unwrap();
    writer_ref.write_streaming(b"parent-prefork-data").unwrap();
    writer_ref.flush().unwrap();
    let old_fd = writer_ref.raw_fd();
    let old_tmp = writer_ref.tmp_path().to_path_buf();
    assert!(old_tmp.exists());
    let counters = sys.raw().counters();
    assert_eq!(counters.live_iovs(), 2);
    assert_eq!(counters.live_iors(), 4);
    assert_eq!(counters.live_reg_fds(), 1);

    // SAFETY: single-threaded caller path; workers are idle.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        eprintln!("fork failed: {}", std::io::Error::last_os_error());
        return 2;
    }
    if pid == 0 {
        let child_code = child_body(&mut writer, old_fd, &old_tmp, &dir.path, &dyn_sys);
        // Use _exit to avoid running any inherited destructors in the child.
        unsafe { libc::_exit(child_code) };
    }

    // Parent: reap the child.
    let mut status = 0;
    loop {
        // SAFETY: valid pid and status pointer.
        let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
        if rc < 0 {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if errno == libc::EINTR {
                continue;
            }
            eprintln!("waitpid failed errno={errno}");
            return 3;
        }
        break;
    }
    let exited_ok = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
    if !exited_ok {
        eprintln!(
            "child failed status={status:#x} exit={}",
            libc::WEXITSTATUS(status)
        );
        return 4;
    }

    // Child must not have unlinked the parent temporary file.
    if !old_tmp.exists() {
        eprintln!("child removed parent tmp file");
        return 5;
    }

    // Parent writer continues and finishes normally.
    let writer_ref = writer.as_mut().unwrap();
    writer_ref.write_streaming(b"-parent-continued").unwrap();
    if let Err(err) = writer_ref.finish() {
        eprintln!("parent finish failed: {err:?}");
        return 6;
    }
    drop(writer);
    let expected = b"parent-prefork-data-parent-continued";
    let actual = match std::fs::read(&final_path) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("parent read final failed: {err}");
            return 7;
        }
    };
    if actual != expected {
        eprintln!("parent final content mismatch: {actual:?}");
        return 8;
    }
    if old_tmp.exists() {
        eprintln!("parent tmp still exists after finish");
        return 9;
    }

    // Parent reader continues normally.
    let reader = match BatchFileReader::open_with_registry(&final_path, &cfg, &registry) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("parent reader open failed: {err:?}");
            return 10;
        }
    };
    let mut readback = vec![0u8; expected.len()];
    if let Err(err) = reader.read_ranges(&[ReadRange {
        file_offset: 0,
        user_ptr: readback.as_mut_ptr() as usize,
        len: readback.len(),
    }]) {
        eprintln!("parent read failed: {err:?}");
        return 11;
    }
    if readback != expected {
        eprintln!("parent readback mismatch");
        return 12;
    }
    drop(reader);

    registry.shutdown();
    if counters.live_iovs() != 0 || counters.live_iors() != 0 || counters.live_reg_fds() != 0 {
        eprintln!(
            "parent counters not zero: iovs={} iors={} reg_fds={}",
            counters.live_iovs(),
            counters.live_iors(),
            counters.live_reg_fds()
        );
        return 13;
    }
    0
}

fn child_body(
    writer: &mut Option<AtomicFileWriter>,
    old_fd: libc::c_int,
    old_tmp: &Path,
    dir: &Path,
    sys: &Arc<dyn UsrBioSys>,
) -> i32 {
    // Dropping the inherited parent writer in the child must dereg its regfds
    // row, close the child's fd copy, and must NOT unlink the parent's tmp.
    drop(writer.take());
    if !old_tmp.exists() {
        eprintln!("child: inherited tmp was unlinked");
        return 21;
    }

    // Reuse the exact same integer fd number and register it again.
    let reuse_path = dir.join("child-reuse.bin");
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o644)
        .custom_flags(libc::O_CLOEXEC)
        .open(&reuse_path)
    {
        Ok(f) => f,
        Err(err) => {
            eprintln!("child: open reuse file failed: {err}");
            return 22;
        }
    };
    let new_fd = file.as_raw_fd();
    if new_fd != old_fd {
        eprintln!("child: fd not reused (old={old_fd}, new={new_fd})");
        return 23;
    }
    // SAFETY: new_fd is a freshly opened valid fd; reg_fd clears the stale
    // inherited table entry if and only if child Drop cleaned it correctly.
    if let Err(err) = unsafe { sys.reg_fd(new_fd, 0) } {
        eprintln!("child: reg_fd on reused fd failed: {err:?}");
        return 24;
    }
    // Intentionally leave the new registration alive until _exit so the
    // process-shared mock live_reg_fds counter balances parent dereg (the
    // kernel reclaims the child process's resources on exit).
    std::mem::forget(file);
    0
}
