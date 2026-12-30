// SPDX-License-Identifier: Apache-2.0

use crate::error::Torch3fsError;

/// Records the pid that owns a handle and rejects use after `fork()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PidGuard {
    owner_pid: u32,
}

impl Default for PidGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl PidGuard {
    pub fn new() -> Self {
        Self {
            owner_pid: std::process::id(),
        }
    }

    pub fn owner_pid(&self) -> u32 {
        self.owner_pid
    }

    pub fn current_pid() -> u32 {
        std::process::id()
    }

    pub fn is_owner_process(&self) -> bool {
        self.owner_pid == Self::current_pid()
    }

    pub fn ensure_owner(&self) -> Result<(), Torch3fsError> {
        if self.is_owner_process() {
            Ok(())
        } else {
            Err(Torch3fsError::ForkViolation {
                owner_pid: self.owner_pid,
                current_pid: Self::current_pid(),
            })
        }
    }
}

/// Migration guidance text shared with Python bindings and error messages.
pub const FORK_MIGRATION_HINT: &str = "torch-3fs handles are process-local: use multiprocessing_context='spawn' \
     (or re-create handles inside the child) after fork()";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_process_matches() {
        let guard = PidGuard::new();
        assert_eq!(guard.owner_pid(), std::process::id());
        assert!(guard.is_owner_process());
        assert!(guard.ensure_owner().is_ok());
        assert!(FORK_MIGRATION_HINT.contains("spawn"));
    }
}
