// SPDX-License-Identifier: Apache-2.0

use std::ffi::CString;
use std::path::{Path, PathBuf};

use hf3fs_usrbio_sys::UsrBioSys;

use crate::error::{Torch3fsError, is_resource_exhaustion_errno};

pub const MIB: usize = 1024 * 1024;
pub const KIB: usize = 1024;

/// Unified engine configuration (v1.2 §5).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EngineConfig {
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
    pub lib_path: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            num_workers: 4,
            iov_bytes: 32 * MIB,
            ior_entries: 1024,
            slice_bytes: 4 * MIB,
            stream_buffer_bytes: 16 * MIB,
            min_usrbio_bytes: 64 * KIB,
            io_timeout_ms: 60_000,
            shutdown_drain_ms: 5_000,
            fallback_posix: true,
            force_fsync_ioctl: false,
            forbid_read_holes: true,
            numa_node: -1,
            lib_path: None,
        }
    }
}

impl EngineConfig {
    /// Parse configuration from process environment variables.
    pub fn from_env() -> Result<Self, Torch3fsError> {
        Self::from_env_with(|key| std::env::var(key).ok())
    }

    /// Parse configuration with an injectable environment lookup (tests).
    pub fn from_env_with<F>(lookup: F) -> Result<Self, Torch3fsError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut config = Self::default();

        if let Some(v) = lookup("TORCH_3FS_WORKERS") {
            config.num_workers = parse_u32("TORCH_3FS_WORKERS", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_IOV_BYTES") {
            config.iov_bytes = parse_size("TORCH_3FS_IOV_BYTES", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_IOR_ENTRIES") {
            config.ior_entries = parse_u32("TORCH_3FS_IOR_ENTRIES", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_SLICE_BYTES") {
            config.slice_bytes = parse_size("TORCH_3FS_SLICE_BYTES", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_STREAM_BUF") {
            config.stream_buffer_bytes = parse_size("TORCH_3FS_STREAM_BUF", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_MIN_USRBIO") {
            config.min_usrbio_bytes = parse_size("TORCH_3FS_MIN_USRBIO", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_TIMEOUT_MS") {
            config.io_timeout_ms = parse_u64("TORCH_3FS_TIMEOUT_MS", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_DRAIN_MS") {
            config.shutdown_drain_ms = parse_u64("TORCH_3FS_DRAIN_MS", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_FALLBACK_POSIX") {
            config.fallback_posix = parse_bool("TORCH_3FS_FALLBACK_POSIX", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_FORCE_FSYNC") {
            config.force_fsync_ioctl = parse_bool("TORCH_3FS_FORCE_FSYNC", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_FORBID_HOLES") {
            config.forbid_read_holes = parse_bool("TORCH_3FS_FORBID_HOLES", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_NUMA_NODE") {
            config.numa_node = parse_i32("TORCH_3FS_NUMA_NODE", &v)?;
        }
        if let Some(v) = lookup("TORCH_3FS_LIB_PATH") {
            let trimmed = v.trim();
            config.lib_path = if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            };
        }
        if config.lib_path.is_none()
            && let Some(v) = lookup("LANCE_3FS_LIB_PATH")
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                config.lib_path = Some(PathBuf::from(trimmed));
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), Torch3fsError> {
        if !(1..=64).contains(&self.num_workers) {
            return Err(invalid("num_workers must be in 1..=64"));
        }
        if !(4 * MIB..=512 * MIB).contains(&self.iov_bytes) || !self.iov_bytes.is_multiple_of(4096)
        {
            return Err(invalid(
                "iov_bytes must be in 4MiB..=512MiB and a multiple of 4096",
            ));
        }
        if !(16..=65_536).contains(&self.ior_entries) {
            return Err(invalid("ior_entries must be in 16..=65536"));
        }
        if !(256 * KIB..=self.iov_bytes).contains(&self.slice_bytes)
            || !self.slice_bytes.is_multiple_of(4096)
        {
            return Err(invalid(
                "slice_bytes must be in 256KiB..=iov_bytes and a multiple of 4096",
            ));
        }
        if !(MIB..=128 * MIB).contains(&self.stream_buffer_bytes) {
            return Err(invalid("stream_buffer_bytes must be in 1MiB..=128MiB"));
        }
        if self.min_usrbio_bytes == 0 {
            return Err(invalid("min_usrbio_bytes must be > 0"));
        }
        if !(100..=600_000).contains(&self.io_timeout_ms) {
            return Err(invalid("io_timeout_ms must be in 100..=600000"));
        }
        if self.shutdown_drain_ms > 600_000 {
            return Err(invalid("shutdown_drain_ms must be in 0..=600000"));
        }
        if self.numa_node < -1 {
            return Err(invalid("numa_node must be >= -1"));
        }
        Ok(())
    }

    /// Total `/dev/shm` bytes required by all workers:
    /// `num_workers * (iov_bytes + 2 * sys.ior_size(ior_entries))`.
    pub fn required_shm_bytes(&self, sys: &dyn UsrBioSys) -> Result<usize, Torch3fsError> {
        let ring = sys.ior_size(self.ior_entries as i32);
        let per_worker = self
            .iov_bytes
            .checked_add(
                ring.checked_mul(2)
                    .ok_or_else(|| invalid("ring size overflow"))?,
            )
            .ok_or_else(|| invalid("per-worker shm size overflow"))?;
        per_worker
            .checked_mul(self.num_workers as usize)
            .ok_or_else(|| invalid("total shm size overflow"))
    }

    /// Check `/dev/shm` capacity. Automatically skipped when the mount exposes
    /// the `fd-reg` feature and `HF3FS_USRBIO_FD_REG != "0"`.
    pub fn check_shm_budget(&self, sys: &dyn UsrBioSys, mount: &Path) -> Result<(), Torch3fsError> {
        if fd_reg_enabled(mount) {
            return Ok(());
        }
        let required = self.required_shm_bytes(sys)?;
        let available = dev_shm_available_bytes()?;
        if required as u64 > available {
            return Err(Torch3fsError::ResourceExhausted {
                errno: libc::ENOSPC,
            });
        }
        Ok(())
    }
}

fn fd_reg_enabled(mount: &Path) -> bool {
    let features = mount.join("3fs-virt/iovs/features");
    // Real 3FS vnext exposes `features` as a virtual dangling symlink whose
    // target name is "fd-reg"; reading it as a file returns ENOENT, so probe
    // read_link first and only then fall back to regular file contents.
    let has_fd_reg = std::fs::read_link(&features)
        .ok()
        .is_some_and(|target| target.to_string_lossy().contains("fd-reg"))
        || std::fs::read_to_string(&features).is_ok_and(|content| content.contains("fd-reg"));
    has_fd_reg && std::env::var("HF3FS_USRBIO_FD_REG").ok().as_deref() != Some("0")
}

fn dev_shm_available_bytes() -> Result<u64, Torch3fsError> {
    let path = CString::new("/dev/shm").expect("static path has no NUL");
    // SAFETY: path is a valid NUL-terminated string and `st` is a writable
    // properly sized `statvfs` buffer.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(path.as_ptr(), &mut st) };
    if rc != 0 {
        let errno = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if is_resource_exhaustion_errno(errno) {
            return Err(Torch3fsError::ResourceExhausted { errno });
        }
        return Err(Torch3fsError::Io {
            errno,
            message: "statvfs(/dev/shm) failed".to_string(),
        });
    }
    Ok((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
}

fn invalid(message: impl Into<String>) -> Torch3fsError {
    Torch3fsError::InvalidConfig(message.into())
}

fn parse_u32(name: &str, value: &str) -> Result<u32, Torch3fsError> {
    value
        .trim()
        .parse::<u32>()
        .map_err(|_| invalid(format!("{name} must be an unsigned integer, got {value:?}")))
}

fn parse_u64(name: &str, value: &str) -> Result<u64, Torch3fsError> {
    value
        .trim()
        .parse::<u64>()
        .map_err(|_| invalid(format!("{name} must be an unsigned integer, got {value:?}")))
}

fn parse_i32(name: &str, value: &str) -> Result<i32, Torch3fsError> {
    value
        .trim()
        .parse::<i32>()
        .map_err(|_| invalid(format!("{name} must be an integer, got {value:?}")))
}

fn parse_bool(name: &str, value: &str) -> Result<bool, Torch3fsError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(invalid(format!(
            "{name} must be a boolean (true/false/1/0), got {value:?}"
        ))),
    }
}

fn parse_size(name: &str, value: &str) -> Result<usize, Torch3fsError> {
    let s = value.trim();
    let lower = s.to_ascii_lowercase();
    let (number, mult) = if let Some(v) = lower.strip_suffix("gib") {
        (v, 1024 * MIB)
    } else if let Some(v) = lower.strip_suffix("mib") {
        (v, MIB)
    } else if let Some(v) = lower.strip_suffix("kib") {
        (v, KIB)
    } else if let Some(v) = lower.strip_suffix("gb") {
        (v, 1000 * 1000 * 1000)
    } else if let Some(v) = lower.strip_suffix("mb") {
        (v, 1000 * 1000)
    } else if let Some(v) = lower.strip_suffix("kb") {
        (v, 1000)
    } else if let Some(v) = lower.strip_suffix('b') {
        (v, 1)
    } else {
        (lower.as_str(), 1)
    };
    let base = number
        .trim()
        .parse::<usize>()
        .map_err(|_| invalid(format!("{name} must be a byte size, got {value:?}")))?;
    base.checked_mul(mult)
        .ok_or_else(|| invalid(format!("{name} size overflow")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hf3fs_usrbio_sys::{MockRawUsrBio, NormalizedUsrBio, ThreeFsAbiGeneration};

    #[test]
    fn defaults_and_parsing() {
        let cfg = EngineConfig::default();
        assert_eq!(cfg.num_workers, 4);
        assert_eq!(cfg.iov_bytes, 32 * MIB);
        assert_eq!(cfg.ior_entries, 1024);
        assert_eq!(cfg.slice_bytes, 4 * MIB);
        assert_eq!(cfg.stream_buffer_bytes, 16 * MIB);
        assert_eq!(cfg.min_usrbio_bytes, 64 * KIB);
        assert_eq!(cfg.io_timeout_ms, 60_000);
        assert_eq!(cfg.shutdown_drain_ms, 5_000);
        assert!(cfg.fallback_posix);
        assert!(!cfg.force_fsync_ioctl);
        assert!(cfg.forbid_read_holes);
        assert_eq!(cfg.numa_node, -1);
        assert!(cfg.lib_path.is_none());
        assert!(cfg.validate().is_ok());

        let parsed = EngineConfig::from_env_with(|k| match k {
            "TORCH_3FS_WORKERS" => Some("8".into()),
            "TORCH_3FS_IOV_BYTES" => Some("8MiB".into()),
            "TORCH_3FS_IOR_ENTRIES" => Some("2048".into()),
            "TORCH_3FS_SLICE_BYTES" => Some("1048576".into()),
            "TORCH_3FS_STREAM_BUF" => Some("2MiB".into()),
            "TORCH_3FS_MIN_USRBIO" => Some("128KiB".into()),
            "TORCH_3FS_TIMEOUT_MS" => Some("1500".into()),
            "TORCH_3FS_DRAIN_MS" => Some("0".into()),
            "TORCH_3FS_FALLBACK_POSIX" => Some("false".into()),
            "TORCH_3FS_FORCE_FSYNC" => Some("true".into()),
            "TORCH_3FS_FORBID_HOLES" => Some("0".into()),
            "TORCH_3FS_NUMA_NODE" => Some("1".into()),
            "TORCH_3FS_LIB_PATH" => Some("/opt/libhf3fs.so".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(parsed.num_workers, 8);
        assert_eq!(parsed.iov_bytes, 8 * MIB);
        assert_eq!(parsed.ior_entries, 2048);
        assert_eq!(parsed.slice_bytes, MIB);
        assert_eq!(parsed.stream_buffer_bytes, 2 * MIB);
        assert_eq!(parsed.min_usrbio_bytes, 128 * KIB);
        assert_eq!(parsed.io_timeout_ms, 1500);
        assert_eq!(parsed.shutdown_drain_ms, 0);
        assert!(!parsed.fallback_posix);
        assert!(parsed.force_fsync_ioctl);
        assert!(!parsed.forbid_read_holes);
        assert_eq!(parsed.numa_node, 1);
        assert_eq!(
            parsed.lib_path.as_deref(),
            Some(Path::new("/opt/libhf3fs.so"))
        );
    }

    #[test]
    fn invalid_configs_rejected() {
        let base = EngineConfig::default();
        let mut cfg = base.clone();
        cfg.num_workers = 0;
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.iov_bytes = 3 * MIB;
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.iov_bytes = 12 * 1024; // 12KiB, not multiple of 4096 and too small
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.ior_entries = 8;
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.slice_bytes = 2 * 1024 * MIB;
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.io_timeout_ms = 50;
        assert!(cfg.validate().is_err());
        cfg = base.clone();
        cfg.shutdown_drain_ms = 600_001;
        assert!(cfg.validate().is_err());
        assert!(
            EngineConfig::from_env_with(|k| {
                (k == "TORCH_3FS_WORKERS").then(|| "abc".to_string())
            })
            .is_err()
        );
    }

    #[test]
    fn shm_budget_classification() {
        let sys = NormalizedUsrBio::new(MockRawUsrBio::new());
        let cfg = EngineConfig::default();
        // ring shm for 1024 entries = 4096 + 16 + 32 + 96*1025 = 102544
        assert_eq!(sys.ior_size(1024), 102_544);
        assert_eq!(
            cfg.required_shm_bytes(&sys).unwrap(),
            4 * (32 * MIB + 2 * 102_544)
        );

        // A deliberately impossible config must be flagged as resource exhaustion.
        let huge = EngineConfig {
            num_workers: 64,
            iov_bytes: 512 * MIB,
            ..EngineConfig::default()
        };
        let err = huge
            .check_shm_budget(&sys, Path::new("/nonexistent"))
            .unwrap_err();
        assert!(err.is_resource_exhausted(), "{err:?}");
        assert_eq!(err.errno(), Some(libc::ENOSPC));

        // The default config fits in the host /dev/shm in normal environments.
        assert!(
            cfg.check_shm_budget(&sys, Path::new("/nonexistent"))
                .is_ok()
        );
        let _ = ThreeFsAbiGeneration::Main;
    }

    #[test]
    fn dangling_fd_reg_symlink_exempts_shm_budget() {
        if std::env::var("HF3FS_USRBIO_FD_REG").ok().as_deref() == Some("0") {
            return;
        }
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("t3fs-fdreg-{}-{unique}", std::process::id()));
        let virt = root.join("3fs-virt/iovs");
        std::fs::create_dir_all(&virt).unwrap();
        let link = virt.join("features");
        // Dangling relative symlink, mirroring 3FS vnext virtual features.
        std::os::unix::fs::symlink("fd-reg", &link).unwrap();
        assert!(!link.exists());

        let sys = NormalizedUsrBio::new(MockRawUsrBio::new());
        let huge = EngineConfig {
            num_workers: 64,
            iov_bytes: 512 * MIB,
            ..EngineConfig::default()
        };
        assert!(
            huge.check_shm_budget(&sys, &root).is_ok(),
            "dangling fd-reg symlink should exempt /dev/shm budget"
        );
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_dir_all(&root);
    }
}
