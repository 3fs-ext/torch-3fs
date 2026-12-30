// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use hf3fs_usrbio_sys::{SysError, UsrBioSys};

use crate::error::Torch3fsError;

/// Result of resolving whether a target path lives on a 3FS mount.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetMount {
    ThreeFs(PathBuf),
    NotOn3fs,
}

/// Locate the path used for mount probing.
///
/// - Existing targets are probed directly.
/// - Missing targets are probed via their existing parent directory (the
///   common "new checkpoint file" case), never by falling back to an arbitrary
///   ancestor or reporting `NotOn3fs`.
/// - Missing parent directories propagate the standard `ENOENT` I/O error.
pub fn existing_probe_path(target: &Path) -> Result<PathBuf, Torch3fsError> {
    match std::fs::metadata(target) {
        Ok(_) => return Ok(target.to_path_buf()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(Torch3fsError::from_io(err)),
    }

    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    match std::fs::metadata(&parent) {
        Ok(_) => Ok(parent),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(Torch3fsError::Io {
            errno: libc::ENOENT,
            message: format!("parent directory does not exist: {}", parent.display()),
        }),
        Err(err) => Err(Torch3fsError::from_io(err)),
    }
}

/// Resolve the 3FS mount point for `target_path` (v1.2 §3.2.1).
///
/// `SysError::NotOn3fs` is returned as `TargetMount::NotOn3fs` so the caller
/// can apply the `fallback_posix` policy. Any real errno (`EACCES`, `EIO`, ...)
/// is propagated and must never be silently downgraded to POSIX.
pub fn resolve_target_mount(
    sys: &dyn UsrBioSys,
    target_path: &Path,
) -> Result<TargetMount, Torch3fsError> {
    let probe = existing_probe_path(target_path)?;
    match sys.resolve_mount_point(&probe) {
        Ok(mount) => Ok(TargetMount::ThreeFs(mount)),
        Err(SysError::NotOn3fs) => Ok(TargetMount::NotOn3fs),
        Err(other) => Err(Torch3fsError::from_sys(other)),
    }
}

/// Kept as a named alias for callers that want the mount point directly.
pub fn resolve_mount_point(
    sys: &dyn UsrBioSys,
    target_path: &Path,
) -> Result<Option<PathBuf>, Torch3fsError> {
    match resolve_target_mount(sys, target_path)? {
        TargetMount::ThreeFs(mount) => Ok(Some(mount)),
        TargetMount::NotOn3fs => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hf3fs_usrbio_sys::{MockRawUsrBio, NormalizedUsrBio};

    fn temp_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("t3fs-mount-{tag}-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn existing_file_and_new_file_parent_probe() {
        let dir = temp_dir("probe");
        let existing = dir.join("existing.bin");
        std::fs::write(&existing, b"x").unwrap();
        assert_eq!(existing_probe_path(&existing).unwrap(), existing);

        let new_file = dir.join("new.bin");
        assert_eq!(existing_probe_path(&new_file).unwrap(), dir);
        assert!(!new_file.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_parent_is_enoent_not_noton3fs() {
        let dir = temp_dir("missing-parent");
        let target = dir.join("a").join("b").join("new.bin");
        let err = existing_probe_path(&target).unwrap_err();
        assert_eq!(err.errno(), Some(libc::ENOENT));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn non_3fs_temp_path_resolves_not_on_3fs() {
        let dir = temp_dir("noton3fs");
        let sys = NormalizedUsrBio::new(MockRawUsrBio::new());
        let new_file = dir.join("new.bin");
        let resolved = resolve_target_mount(&sys, &new_file).unwrap();
        // /tmp is not a 3FS mount on test hosts; real 3FS probes report magic.
        assert_eq!(resolved, TargetMount::NotOn3fs);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
