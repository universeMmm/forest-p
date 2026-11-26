use crate::Coordinator;
use std::{io, path::Path};

impl Coordinator {
    /// Timing samples belong to one active job and cannot be exported for scheduling.
    pub fn save_block_history(&self, _path: impl AsRef<Path>, _profile: &str) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "job-local scheduling history",
        ))
    }

    /// Older profiles cannot initialize a new job. The supplied file is never opened.
    pub fn load_block_history(&self, _path: impl AsRef<Path>, _profile: &str) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "job-local scheduling history",
        ))
    }
}
