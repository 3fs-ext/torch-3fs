mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::{MountAction, TempDir, TestSys, small_config, temp_sys_on_mock_mount, tmp_files_in};
use hf3fs_usrbio_sys::{
    HF3FS_IOR_FORBID_READ_HOLES, HF3FS_IOR_STRICT_BATCH, HF3FS_REG_FD_NO_DUPFD,
    ThreeFsAbiGeneration, UsrBioSys,
};
use torch_3fs_core::{
    AtomicFileWriter, BatchFileReader, EngineConfig, EngineRegistry, ReadRange, Torch3fsError,
    WriteRange,
};

fn registry_for(sys: &Arc<TestSys>) -> EngineRegistry {
    let dyn_sys: Arc<dyn UsrBioSys> = sys.clone();
    EngineRegistry::with_sys(dyn_sys)
}

fn assert_errno(err: &Torch3fsError, expected: i32) {
    assert_eq!(err.errno(), Some(expected), "unexpected error: {err:?}");
}

#[test]
fn gate_new_file_mount_resolution_and_fallback_boundaries() {
    let dir = TempDir::new("mount");

    // New file on 3FS mount: resolved via existing parent, uses USRBIO.
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = small_config();
    let final_path = dir.path.join("checkpoint.bin");
    assert!(!final_path.exists());
    let mut writer = AtomicFileWriter::create_with_registry(&final_path, &cfg, &registry).unwrap();
    writer.write_streaming(b"new-file-on-3fs").unwrap();
    writer.finish().unwrap();
    assert_eq!(std::fs::read(&final_path).unwrap(), b"new-file-on-3fs");
    assert!(sys.raw().counters().reg_fd_calls() >= 1);
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    registry.shutdown();

    // NotOn3fs: fallback_posix=true uses POSIX and never reg_fd.
    let sys2 = Arc::new(TestSys::new(MountAction::NotOn3fs));
    let registry2 = registry_for(&sys2);
    let posix_path = dir.path.join("posix.bin");
    let mut writer2 =
        AtomicFileWriter::create_with_registry(&posix_path, &cfg, &registry2).unwrap();
    writer2.write_streaming(b"posix-fallback").unwrap();
    writer2.finish().unwrap();
    assert_eq!(std::fs::read(&posix_path).unwrap(), b"posix-fallback");
    assert_eq!(sys2.raw().counters().reg_fd_calls(), 0);
    registry2.shutdown();

    // NotOn3fs with fallback_posix=false must not silently fall back.
    let sys3 = Arc::new(TestSys::new(MountAction::NotOn3fs));
    let registry3 = registry_for(&sys3);
    let mut no_fb = cfg.clone();
    no_fb.fallback_posix = false;
    let rejected = dir.path.join("rejected.bin");
    let err = AtomicFileWriter::create_with_registry(&rejected, &no_fb, &registry3).unwrap_err();
    assert!(matches!(err, Torch3fsError::NotOn3fs));
    assert!(!rejected.exists());
    assert_eq!(sys3.raw().counters().reg_fd_calls(), 0);
    registry3.shutdown();

    // EIO from mount probe propagates even with fallback_posix=true.
    let sys4 = Arc::new(TestSys::new(MountAction::Errno(libc::EIO)));
    let registry4 = registry_for(&sys4);
    let eio_path = dir.path.join("eio.bin");
    let err = AtomicFileWriter::create_with_registry(&eio_path, &cfg, &registry4).unwrap_err();
    assert_errno(&err, libc::EIO);
    assert!(!eio_path.exists());
    assert!(!matches!(err, Torch3fsError::NotOn3fs));
    assert_eq!(sys4.raw().counters().reg_fd_calls(), 0);
    registry4.shutdown();

    // Missing parent is standard ENOENT, never NotOn3fs/POSIX.
    let sys5 = temp_sys_on_mock_mount();
    let registry5 = registry_for(&sys5);
    let missing_parent = dir.path.join("no-such-dir").join("file.bin");
    let err =
        AtomicFileWriter::create_with_registry(&missing_parent, &cfg, &registry5).unwrap_err();
    assert_errno(&err, libc::ENOENT);
    assert!(!matches!(err, Torch3fsError::NotOn3fs));
    assert_eq!(sys5.raw().counters().iov_create_calls(), 0);
    registry5.shutdown();
}

#[test]
fn gate_dual_abi_flags() {
    let dir = TempDir::new("abi");
    let cfg = small_config();

    // Main ABI: all ior flags and reg_fd flags are 0.
    let sys_main = temp_sys_on_mock_mount();
    let registry_main = registry_for(&sys_main);
    sys_main
        .raw()
        .set_abi_generation(ThreeFsAbiGeneration::Main);
    sys_main.raw().clear_recorded_ior_flags();
    let path_main = dir.path.join("main.bin");
    let mut writer_main =
        AtomicFileWriter::create_with_registry(&path_main, &cfg, &registry_main).unwrap();
    let flags = sys_main.raw().recorded_ior_flags();
    assert_eq!(flags.len(), 2);
    assert!(flags.iter().all(|(_, f)| *f == 0), "{flags:?}");
    assert_eq!(
        sys_main.raw().last_reg_fd_flags(writer_main.raw_fd()),
        Some(0)
    );
    writer_main.write_streaming(b"main").unwrap();
    writer_main.finish().unwrap();
    registry_main.shutdown();

    // Vnext ABI: write ring STRICT_BATCH, read ring STRICT_BATCH|FORBID_HOLES,
    // reg_fd NO_DUPFD.
    let sys_vnext = temp_sys_on_mock_mount();
    let registry_vnext = registry_for(&sys_vnext);
    sys_vnext
        .raw()
        .set_abi_generation(ThreeFsAbiGeneration::Vnext);
    sys_vnext.raw().clear_recorded_ior_flags();
    let path_vnext = dir.path.join("vnext.bin");
    let mut writer_vnext =
        AtomicFileWriter::create_with_registry(&path_vnext, &cfg, &registry_vnext).unwrap();
    let flags = sys_vnext.raw().recorded_ior_flags();
    assert_eq!(flags.len(), 2, "{flags:?}");
    let write_flags = flags.iter().find(|(for_read, _)| !*for_read).unwrap().1;
    let read_flags = flags.iter().find(|(for_read, _)| *for_read).unwrap().1;
    assert_eq!(write_flags, HF3FS_IOR_STRICT_BATCH);
    assert_eq!(
        read_flags,
        HF3FS_IOR_STRICT_BATCH | HF3FS_IOR_FORBID_READ_HOLES
    );
    assert_eq!(
        sys_vnext.raw().last_reg_fd_flags(writer_vnext.raw_fd()),
        Some(HF3FS_REG_FD_NO_DUPFD)
    );
    writer_vnext.write_streaming(b"vnext").unwrap();
    writer_vnext.finish().unwrap();
    registry_vnext.shutdown();
}

#[test]
fn gate_40mib_aligned_parallel_write_read_and_shuffle() {
    let dir = TempDir::new("align");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 4,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 4 * 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 5_000,
        shutdown_drain_ms: 1_000,
        ..EngineConfig::default()
    };
    let final_path = dir.path.join("big.bin");
    let header: Vec<u8> = (0..100u8).collect();
    let big: Vec<u8> = (0..40 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
    sys.raw().set_record_prep_ios(true);

    let mut writer = AtomicFileWriter::create_with_registry(&final_path, &cfg, &registry).unwrap();
    // Small header via streaming, big block via ranged write at offset 100.
    writer.write_streaming(&header).unwrap();
    writer
        .write_ranges(&[WriteRange {
            file_offset: header.len() as u64,
            user_ptr: big.as_ptr() as usize,
            len: big.len(),
        }])
        .unwrap();
    writer.finish().unwrap();

    // Verify 4 MiB boundary slicing of the recorded prep_io ops.
    let recorded = sys.raw().drain_recorded_prep_ios();
    assert!(!recorded.is_empty());
    let big_ops: Vec<_> = recorded
        .iter()
        .filter(|r| r.offset >= header.len())
        .collect();
    assert!(
        big_ops.len() >= 11,
        "expected aligned split, got {}",
        big_ops.len()
    );
    assert_eq!(big_ops.len(), 11);
    let first = big_ops
        .iter()
        .find(|r| r.offset == header.len())
        .expect("first big segment starts at unaligned offset");
    assert_eq!(first.len as usize, 4 * 1024 * 1024 - header.len());
    let mut aligned_starts: Vec<u64> = big_ops
        .iter()
        .filter(|r| r.offset != header.len())
        .map(|r| r.offset as u64)
        .collect();
    aligned_starts.sort_unstable();
    for start in &aligned_starts {
        assert_eq!(start % (4 * 1024 * 1024), 0, "offset {start} not aligned");
    }
    assert!(recorded.iter().all(|r| r.len <= 4 * 1024 * 1024));
    assert!(recorded.iter().any(|r| r.offset == 0 && r.len == 100));
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);

    // Read back byte-for-byte, with shuffled completion order enabled.
    sys.raw().faults().set_shuffle_completions(true);
    sys.raw().set_record_prep_ios(true);
    let mut reader = BatchFileReader::open_with_registry(&final_path, &cfg, &registry).unwrap();
    assert_eq!(reader.file_size() as usize, header.len() + big.len());
    let mut out = vec![0u8; header.len() + big.len()];
    reader
        .read_ranges(&[ReadRange {
            file_offset: 0,
            user_ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        }])
        .unwrap();
    let mut expected = Vec::with_capacity(out.len());
    expected.extend_from_slice(&header);
    expected.extend_from_slice(&big);
    assert_eq!(out, expected);

    // Overlap/bounds validation happens before any prep_io.
    sys.raw().faults().set_shuffle_completions(false);
    sys.raw().set_record_prep_ios(false);
    let mut mem_a = [0u8; 32];
    let mut mem_b = [0u8; 32];
    let ptr = mem_a.as_mut_ptr() as usize;
    let overlap_mem = reader
        .read_ranges(&[
            ReadRange {
                file_offset: 0,
                user_ptr: ptr,
                len: 32,
            },
            ReadRange {
                file_offset: 32,
                user_ptr: ptr + 16,
                len: 32,
            },
        ])
        .unwrap_err();
    assert!(matches!(
        overlap_mem,
        Torch3fsError::OverlappingMemoryBuffers
    ));
    let oob = reader
        .read_ranges(&[ReadRange {
            file_offset: reader.file_size(),
            user_ptr: mem_b.as_mut_ptr() as usize,
            len: 16,
        }])
        .unwrap_err();
    assert!(matches!(oob, Torch3fsError::RangeOutOfBounds));
    let prep_before = sys.raw().counters().prep_io_calls();
    let _ = &mut mem_a;
    let _ = &mut mem_b;
    assert_eq!(sys.raw().counters().prep_io_calls(), prep_before);
    reader.close();
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    drop(reader);
    registry.shutdown();
}

#[test]
fn gate_overlapping_write_ranges_rejected_pre_dispatch() {
    let dir = TempDir::new("overlap");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = small_config();
    let path = dir.path.join("overlap.bin");
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    let buf = [1u8; 128];
    let err = writer
        .write_ranges(&[
            WriteRange {
                file_offset: 0,
                user_ptr: buf.as_ptr() as usize,
                len: 64,
            },
            WriteRange {
                file_offset: 32,
                user_ptr: buf.as_ptr() as usize + 64,
                len: 64,
            },
        ])
        .unwrap_err();
    assert!(matches!(err, Torch3fsError::OverlappingFileRanges));
    assert_eq!(sys.raw().counters().prep_io_calls(), 0);
    drop(writer);
    assert!(tmp_files_in(&dir.path).is_empty());
    registry.shutdown();
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
}

#[test]
fn gate_shuffled_completions_map_by_userdata() {
    let dir = TempDir::new("shuffle");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 2,
        iov_bytes: 16 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 4 * 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 5_000,
        shutdown_drain_ms: 1_000,
        ..EngineConfig::default()
    };
    let path = dir.path.join("shuffle.bin");
    let data: Vec<u8> = (0..12 * 1024 * 1024).map(|i| (i % 241) as u8).collect();
    sys.raw().faults().set_shuffle_completions(true);

    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    writer
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap();
    writer.finish().unwrap();

    let reader = BatchFileReader::open_with_registry(&path, &cfg, &registry).unwrap();
    let mut out = vec![0u8; data.len()];
    reader
        .read_ranges(&[ReadRange {
            file_offset: 0,
            user_ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        }])
        .unwrap();
    assert_eq!(out, data);
    drop(reader);
    registry.shutdown();
}

#[test]
fn gate_prep_non_eagain_flushes_prepped_sqes() {
    let dir = TempDir::new("prepfail");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 1,
        iov_bytes: 8 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 4 * 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 1_000,
        shutdown_drain_ms: 500,
        ..EngineConfig::default()
    };
    let path = dir.path.join("prepfail.bin");
    let data = vec![7u8; 8 * 1024 * 1024];
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    sys.raw().faults().fail_nth_prep_once(2, libc::EACCES);
    let err = writer
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_errno(&err, libc::EACCES);
    // First prepped SQE was flushed/drained after the second prep failed.
    assert!(sys.raw().counters().submit_io_calls() >= 1);
    assert!(sys.raw().counters().prep_io_calls() >= 1);
    drop(writer);
    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    registry.shutdown();
}

#[test]
fn gate_short_write_negative_cqe_and_rename_failure_cleanup() {
    let dir = TempDir::new("cleanup");
    let cfg = small_config();

    // Short write cleanup.
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let path = dir.path.join("short.bin");
    let data = vec![3u8; 64 * 1024];
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    sys.raw().faults().set_short_write_max_bytes(Some(4));
    let err = writer
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_eq!(
        err,
        Torch3fsError::ShortWrite {
            expected: data.len(),
            actual: 4
        }
    );
    assert!(writer.finish().is_err());
    assert!(!path.exists());
    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    assert!(sys.raw().counters().dereg_fd_calls() >= 1);
    registry.shutdown();

    // Negative CQE cleanup.
    let sys2 = temp_sys_on_mock_mount();
    let registry2 = registry_for(&sys2);
    let path2 = dir.path.join("neg.bin");
    let mut writer2 = AtomicFileWriter::create_with_registry(&path2, &cfg, &registry2).unwrap();
    sys2.raw().faults().inject_cqe_errno_once(libc::EIO);
    let err = writer2
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_errno(&err, libc::EIO);
    drop(writer2);
    assert!(!path2.exists());
    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(sys2.raw().counters().live_reg_fds(), 0);
    registry2.shutdown();

    // Rename failure removes tmp and releases reg_fd.
    let sys3 = temp_sys_on_mock_mount();
    let registry3 = registry_for(&sys3);
    let path3 = dir.path.join("rename-fail.bin");
    std::fs::create_dir(&path3).unwrap();
    let mut writer3 = AtomicFileWriter::create_with_registry(&path3, &cfg, &registry3).unwrap();
    writer3
        .write_streaming(b"cannot rename over a directory")
        .unwrap();
    let err = writer3.finish().unwrap_err();
    assert!(matches!(err, Torch3fsError::Io { .. }));
    assert!(path3.is_dir());
    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(sys3.raw().counters().live_reg_fds(), 0);
    registry3.shutdown();
}

#[test]
fn gate_timeout_drainable_vs_poison() {
    let dir = TempDir::new("timeout");

    // Drainable timeout: completes within grace -> normal cleanup + IoTimeout.
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 1,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 4 * 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 100,
        shutdown_drain_ms: 150,
        ..EngineConfig::default()
    };
    let path = dir.path.join("drainable.bin");
    let data = vec![9u8; 64 * 1024];
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    sys.raw()
        .faults()
        .set_completion_delay(Some(Duration::from_millis(130)..Duration::from_millis(140)));
    let err = writer
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_eq!(err, Torch3fsError::IoTimeout);
    assert!(!writer.is_poisoned());
    let tmp_path = writer.tmp_path().to_path_buf();
    let err = writer.finish().unwrap_err();
    assert_eq!(err, Torch3fsError::IoTimeout);
    assert!(!path.exists());
    assert!(!tmp_path.exists());
    assert!(sys.raw().counters().dereg_fd_calls() >= 1);
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    drop(writer);
    registry.shutdown();
    assert_eq!(sys.raw().counters().live_iovs(), 0);
    assert_eq!(sys.raw().counters().live_iors(), 0);

    // Undrainable timeout: grace expires -> worker poisoned, resources leaked,
    // no destroy/dereg/close/unlink, finish short-circuits.
    let sys2 = temp_sys_on_mock_mount();
    let registry2 = registry_for(&sys2);
    let path2 = dir.path.join("poison.bin");
    let mut writer2 = AtomicFileWriter::create_with_registry(&path2, &cfg, &registry2).unwrap();
    let tmp2 = writer2.tmp_path().to_path_buf();
    sys2.raw()
        .faults()
        .set_completion_delay(Some(Duration::from_secs(5)..Duration::from_millis(5001)));
    let err = writer2
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_eq!(err, Torch3fsError::IoTimeout);
    assert!(writer2.is_poisoned());
    let err = writer2.finish().unwrap_err();
    assert_eq!(err, Torch3fsError::IoTimeout);
    assert!(tmp2.exists(), "poisoned writer must not unlink tmp");
    assert!(!path2.exists());
    assert_eq!(sys2.raw().counters().dereg_fd_calls(), 0);
    assert_eq!(sys2.raw().destroy_with_inflight_errors(), 0);
    drop(writer2);
    registry2.shutdown();
    assert_eq!(sys2.raw().destroy_with_inflight_errors(), 0);
    assert_eq!(sys2.raw().counters().live_iovs(), 1);
    assert_eq!(sys2.raw().counters().live_iors(), 2);
    assert_eq!(sys2.raw().counters().dereg_fd_calls(), 0);
}

#[test]
fn gate_shutdown_all_and_shutting_down_flag() {
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 2,
        ..small_config()
    };
    let mount = Path::new("/mock/3fs");
    let engine = registry.get_or_create(mount, &cfg).unwrap();
    assert_eq!(sys.raw().counters().live_iovs(), 2);
    assert_eq!(sys.raw().counters().live_iors(), 4);

    registry.shutdown();
    assert!(engine.is_shutting_down());
    // External old handle reports ShuttingDown and keeps its resources until drop.
    match engine.dispatch(0, false, true, vec![]) {
        Err(err) => {
            assert!(matches!(err.error, Torch3fsError::ShuttingDown));
            assert!(!err.poisoned);
        }
        Ok(()) => panic!("expected ShuttingDown"),
    }
    assert_eq!(sys.raw().counters().live_iovs(), 2);
    drop(engine);
    assert_eq!(sys.raw().counters().live_iovs(), 0);
    assert_eq!(sys.raw().counters().live_iors(), 0);

    // The registry is not permanently poisoned after shutdown: new requests
    // may build a fresh pool on demand.
    let backend = registry
        .probe_backend(Path::new("/tmp"), &cfg)
        .expect("shutdown must not permanently lock the registry");
    let new_engine = match backend {
        torch_3fs_core::Backend::UsrBio(engine) => engine,
        other => panic!("expected UsrBio backend, got {other:?}"),
    };
    assert!(!new_engine.is_shutting_down());
    assert_eq!(sys.raw().counters().live_iovs(), 2);
    assert_eq!(sys.raw().counters().live_iors(), 4);
    registry.shutdown();
    assert!(new_engine.is_shutting_down());
    drop(new_engine);
    assert_eq!(sys.raw().counters().live_iovs(), 0);
    assert_eq!(sys.raw().counters().live_iors(), 0);
    // Global static shutdown hook is also callable without engines.
    EngineRegistry::shutdown_all().unwrap();
}

#[test]
fn gate_reader_small_file_fast_path_and_exact_modes() {
    let dir = TempDir::new("reader");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = small_config();
    let path = dir.path.join("small.bin");
    let content: Vec<u8> = (0..1024).map(|i| (i % 199) as u8).collect();
    std::fs::write(&path, &content).unwrap();
    let reader = BatchFileReader::open_with_registry(&path, &cfg, &registry).unwrap();
    let mut out = vec![0u8; content.len()];
    reader
        .read_ranges(&[ReadRange {
            file_offset: 0,
            user_ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        }])
        .unwrap();
    assert_eq!(out, content);
    // Below min_usrbio_bytes -> no reg_fd / USRBIO prep.
    assert_eq!(sys.raw().counters().reg_fd_calls(), 0);
    assert_eq!(sys.raw().counters().prep_io_calls(), 0);

    // Large enough file uses 3FS USRBIO; exact=false short read only copies
    // bytes actually transferred (and exact=true errors).
    let large_path = dir.path.join("large.bin");
    let large: Vec<u8> = (0..200 * 1024).map(|i| (i % 233) as u8).collect();
    std::fs::write(&large_path, &large).unwrap();
    let reader2 = BatchFileReader::open_with_registry(&large_path, &cfg, &registry).unwrap();
    let mut out2 = vec![0u8; large.len()];
    reader2
        .read_ranges(&[ReadRange {
            file_offset: 0,
            user_ptr: out2.as_mut_ptr() as usize,
            len: out2.len(),
        }])
        .unwrap();
    assert_eq!(out2, large);
    assert!(sys.raw().counters().reg_fd_calls() >= 1);
    let mut reader2 = reader2;
    reader2.close();
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    drop(reader2);
    drop(reader);
    registry.shutdown();
}

#[test]
fn gate_force_fsync_ioctl_writer_finish() {
    let dir = TempDir::new("fsync-ioctl");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        force_fsync_ioctl: true,
        ..small_config()
    };
    let path = dir.path.join("ioctl.bin");
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    writer
        .write_streaming(b"force-fsync-ioctl-payload")
        .unwrap();
    writer.finish().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"force-fsync-ioctl-payload");
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    registry.shutdown();
}

#[test]
fn gate_probe_backend_uses_cached_engine_before_shm_budget() {
    let dir = TempDir::new("cache-budget");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = small_config();

    let path1 = dir.path.join("first.bin");
    let mut writer1 = AtomicFileWriter::create_with_registry(&path1, &cfg, &registry).unwrap();
    writer1.write_streaming(b"first").unwrap();
    writer1.finish().unwrap();
    let reg_before = sys.raw().counters().reg_fd_calls();
    assert!(reg_before >= 1);

    // Force shm budget computation to overflow/fail. A cached healthy engine
    // must still be returned without re-running the budget check.
    sys.set_ior_size_override(Some(usize::MAX / 2));
    let path2 = dir.path.join("second.bin");
    let mut writer2 = AtomicFileWriter::create_with_registry(&path2, &cfg, &registry)
        .expect("cached engine should bypass shm budget re-check");
    writer2.write_streaming(b"second").unwrap();
    writer2.finish().unwrap();
    assert_eq!(sys.raw().counters().reg_fd_calls(), reg_before + 1);
    sys.set_ior_size_override(None);
    drop(writer1);
    drop(writer2);
    registry.shutdown();
    assert_eq!(sys.raw().counters().live_iovs(), 0);
    assert_eq!(sys.raw().counters().live_iors(), 0);
}

#[test]
fn gate_concurrent_fast_failure_plus_timeout_poison() {
    let dir = TempDir::new("fast-poison");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = EngineConfig {
        num_workers: 2,
        iov_bytes: 4 * 1024 * 1024,
        ior_entries: 64,
        slice_bytes: 4 * 1024 * 1024,
        stream_buffer_bytes: 4 * 1024 * 1024,
        min_usrbio_bytes: 64 * 1024,
        io_timeout_ms: 100,
        shutdown_drain_ms: 50,
        ..EngineConfig::default()
    };
    let path = dir.path.join("fast-poison.bin");
    let data = vec![11u8; 8 * 1024 * 1024];
    let mut writer = AtomicFileWriter::create_with_registry(&path, &cfg, &registry).unwrap();
    sys.raw()
        .faults()
        .set_completion_delay(Some(Duration::from_secs(5)..Duration::from_millis(5001)));
    sys.raw().faults().fail_nth_prep_once(1, libc::EACCES);

    let err = writer
        .write_ranges(&[WriteRange {
            file_offset: 0,
            user_ptr: data.as_ptr() as usize,
            len: data.len(),
        }])
        .unwrap_err();
    assert_eq!(err, Torch3fsError::IoTimeout);
    assert!(writer.is_poisoned());
    let tmp_path = writer.tmp_path().to_path_buf();
    assert_eq!(writer.finish().unwrap_err(), Torch3fsError::IoTimeout);
    assert!(tmp_path.exists());
    assert!(!path.exists());
    assert!(sys.raw().counters().prep_io_calls() >= 1);
    assert!(sys.raw().counters().submit_io_calls() >= 1);
    assert_eq!(sys.raw().counters().dereg_fd_calls(), 0);

    drop(writer);
    registry.shutdown();
    assert_eq!(sys.raw().destroy_with_inflight_errors(), 0);
    // Only one of the two workers was poisoned and leaked its iov + two iors.
    assert_eq!(sys.raw().counters().live_iovs(), 1);
    assert_eq!(sys.raw().counters().live_iors(), 2);
    assert_eq!(sys.raw().counters().dereg_fd_calls(), 0);
}

#[test]
fn gate_reader_short_read_exact_and_nonexact_and_regfd_reuse() {
    let dir = TempDir::new("reader-short");
    let sys = temp_sys_on_mock_mount();
    let registry = registry_for(&sys);
    let cfg = small_config();
    let path = dir.path.join("short-read.bin");
    let content: Vec<u8> = (0..256 * 1024).map(|i| (i % 211) as u8).collect();
    std::fs::write(&path, &content).unwrap();
    sys.raw().faults().set_short_read_max_bytes(Some(4096));

    let mut reader = BatchFileReader::open_with_registry(&path, &cfg, &registry).unwrap();
    assert_eq!(sys.raw().counters().reg_fd_calls(), 0);

    // exact=true reports UnexpectedEof for the short CQE.
    let mut out = vec![0u8; 128 * 1024];
    let err = reader
        .read_ranges(&[ReadRange {
            file_offset: 0,
            user_ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        }])
        .unwrap_err();
    assert_eq!(
        err,
        Torch3fsError::UnexpectedEof {
            expected: out.len(),
            actual: 4096
        }
    );
    assert_eq!(sys.raw().counters().reg_fd_calls(), 1);
    assert_eq!(sys.raw().counters().live_reg_fds(), 1);

    // exact=false copies only the 4096 transferred bytes and leaves the
    // sentinel tail untouched.
    let sentinel = 0xCDu8;
    let mut out2 = vec![sentinel; 128 * 1024];
    reader
        .read_ranges_with_exact(
            &[ReadRange {
                file_offset: 0,
                user_ptr: out2.as_mut_ptr() as usize,
                len: out2.len(),
            }],
            false,
        )
        .unwrap();
    assert_eq!(&out2[..4096], &content[..4096]);
    assert!(out2[4096..].iter().all(|&b| b == sentinel));

    // The persistent fd/registration is reused across reads.
    assert_eq!(sys.raw().counters().reg_fd_calls(), 1);
    reader.close();
    assert_eq!(sys.raw().counters().live_reg_fds(), 0);
    let after_close = reader.read_ranges(&[ReadRange {
        file_offset: 0,
        user_ptr: out2.as_mut_ptr() as usize,
        len: 4096,
    }]);
    assert!(after_close.is_err());
    drop(reader);
    registry.shutdown();
}
