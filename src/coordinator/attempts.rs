//! Executor receipts outlive a grant's commit right. Each generation owns its own slot receipt.
use crate::BlockDevice;
use std::{
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
#[derive(Clone, Debug)]
pub struct AttemptReceipt {
    pub atomic_pass: bool,
    pub late: Option<(Duration, LateVerdict)>,
    pub task: usize,
    pub generation: u64,
    pub device: BlockDevice,
    pub range: Range<usize>,
    pub issued: Duration,
    pub accepted: Option<Duration>,
    pub completed: Option<Duration>,
    pub released: Option<Duration>,
    pub revoked: Option<Duration>,
    pub committed: Option<Duration>,
    pub failed: Option<Duration>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LateVerdict {
    VerifiedStale,
    Invalid,
    ExecutorFailed,
}
#[derive(Clone)]
pub(super) struct Log {
    origin: Instant,
    attempts: Arc<Mutex<Vec<Arc<Ticket>>>>,
}
impl Default for Log {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            attempts: Default::default(),
        }
    }
}
pub(crate) struct Ticket {
    origin: Instant,
    identity: AttemptReceipt,
    atomic: OnceLock<()>,
    late: OnceLock<(Duration, LateVerdict)>,
    accepted: OnceLock<Duration>,
    completed: OnceLock<Duration>,
    released: OnceLock<Duration>,
    revoked: OnceLock<Duration>,
    committed: OnceLock<Duration>,
    failed: OnceLock<Duration>,
}
impl Log {
    pub fn issue(
        &self,
        task: usize,
        generation: u64,
        device: BlockDevice,
        range: Range<usize>,
    ) -> Arc<Ticket> {
        let t = Arc::new(Ticket {
            origin: self.origin,
            atomic: OnceLock::new(),
            late: OnceLock::new(),
            identity: AttemptReceipt {
                atomic_pass: false,
                late: None,
                task,
                generation,
                device,
                range,
                issued: self.origin.elapsed(),
                accepted: None,
                completed: None,
                released: None,
                revoked: None,
                committed: None,
                failed: None,
            },
            accepted: OnceLock::new(),
            completed: OnceLock::new(),
            released: OnceLock::new(),
            revoked: OnceLock::new(),
            committed: OnceLock::new(),
            failed: OnceLock::new(),
        });
        self.attempts.lock().unwrap().push(t.clone());
        t
    }
    pub fn replaceable(
        &self,
        task: usize,
        expected: u64,
    ) -> Result<(), super::control::ReplaceError> {
        use super::control::ReplaceError;
        let all = self.attempts.lock().unwrap();
        let t = all
            .iter()
            .rev()
            .find(|t| t.identity.task == task)
            .ok_or(ReplaceError::NotCurrent)?;
        if t.identity.generation != expected
            || t.committed.get().is_some()
            || t.revoked.get().is_some()
        {
            return Err(ReplaceError::NotCurrent);
        }
        if t.atomic.get().is_some() {
            return Err(ReplaceError::AtomicPass);
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Vec<AttemptReceipt> {
        self.attempts
            .lock()
            .unwrap()
            .iter()
            .map(|t| AttemptReceipt {
                atomic_pass: t.atomic.get().is_some(),
                late: t.late.get().copied(),
                accepted: t.accepted.get().copied(),
                completed: t.completed.get().copied(),
                released: t.released.get().copied(),
                revoked: t.revoked.get().copied(),
                committed: t.committed.get().copied(),
                failed: t.failed.get().copied(),
                ..t.identity.clone()
            })
            .collect()
    }
}
impl Ticket {
    #[cfg(feature = "metal")]
    pub fn mark_atomic(&self) {
        let _ = self.atomic.set(());
    }
    pub fn accept(&self) {
        self.accepted.get_or_init(|| self.origin.elapsed());
    }
    pub fn terminal(&self, ok: bool) {
        let field = if ok { &self.completed } else { &self.failed };
        field.get_or_init(|| self.origin.elapsed());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn is_released(&self) -> bool {
        self.released.get().is_some()
    }
    pub fn release(&self) {
        self.released.get_or_init(|| self.origin.elapsed());
    }
    pub fn commit(&self) {
        self.committed.get_or_init(|| self.origin.elapsed());
    }
    pub fn late(&self, v: LateVerdict) {
        self.late.get_or_init(|| (self.origin.elapsed(), v));
    }
    pub fn revoke(&self) {
        self.revoked.get_or_init(|| self.origin.elapsed());
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn atomic_fence_applies_only_to_the_grant_in_the_physical_pass() {
    use super::control::ReplaceError;
    let log = Log::default();
    let gpu = log.issue(0, 1, BlockDevice::Metal, 0..4);
    gpu.mark_atomic();
    let cpu = log.issue(1, 1, BlockDevice::Cpu, 4..8);
    assert_eq!(log.replaceable(0, 1), Err(ReplaceError::AtomicPass));
    assert_eq!(log.replaceable(1, 1), Ok(()));
    cpu.commit();
    assert_eq!(log.replaceable(1, 1), Err(ReplaceError::NotCurrent));
    gpu.revoke();
    log.issue(0, 2, BlockDevice::Cpu, 0..4);
    assert_eq!(log.replaceable(0, 1), Err(ReplaceError::NotCurrent));
    assert_eq!(log.replaceable(0, 2), Ok(()));
}
