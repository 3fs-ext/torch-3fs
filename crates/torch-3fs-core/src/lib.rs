// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_op_in_unsafe_fn)]

//! Synchronous USRBIO engine core for `torch-3fs`.

pub mod config;
pub mod engine;
pub mod error;
pub mod fork_guard;
pub mod mount;
pub mod posix_io;
pub mod reader;
pub mod writer;

pub use config::EngineConfig;
pub use engine::{
    Backend, DispatchError, EngineRegistry, IoOp, UsrBioEngine, shutdown_all_engines,
};
pub use error::Torch3fsError;
pub use fork_guard::{FORK_MIGRATION_HINT, PidGuard};
pub use mount::{TargetMount, existing_probe_path, resolve_mount_point, resolve_target_mount};
pub use reader::{BatchFileReader, ReadRange, validate_read_ranges};
pub use writer::{AtomicFileWriter, WriteRange, split_ops_aligned, validate_write_ranges};
