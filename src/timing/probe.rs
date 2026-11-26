//! Host-side reservation events use the same Mach nanoseconds as execution and submission.
use super::now_ns;
use crate::BlockDevice;
use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Debug, Serialize)]
pub struct ProbeAttempt {
    pub at_ns: u64,
    pub free: usize,
    pub acquired: bool,
}

#[derive(Debug, Serialize)]
pub struct RetryWake {
    pub planned_ns: u64,
    pub timer_expired_ns: Option<u64>,
    pub observed_ns: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ProbeTiming {
    pub task: usize,
    pub source: BlockDevice,
    pub reason: &'static str,
    pub eligible: usize,
    pub armed_ns: u64,
    pub source_wait_since_ns: u64,
    pub planned_wake_ns: Option<u64>,
    pub floor_ns: u64,
    pub budget_ns: Option<u64>,
    pub cpu_free_at_arm: usize,
    pub clock_bracket_ns: u64,
    pub first_poll_ns: Option<u64>,
    pub timer_expired_ns: Option<u64>,
    pub wake_observed_ns: Option<u64>,
    pub target_attempts: Vec<ProbeAttempt>,
    pub retries: Vec<RetryWake>,
    pub cpu_free_at_settlement: usize,
    pub source_acquired_ns: Option<u64>,
    pub target_acquired_ns: Option<u64>,
}

pub(crate) struct PlanEvidence {
    pub reason: &'static str,
    pub eligible: usize,
    pub budget: Option<Duration>,
    pub cpu_free: usize,
}

impl ProbeTiming {
    pub(crate) fn arm(
        task: usize,
        source: BlockDevice,
        start: Instant,
        floor: Duration,
        planned: Option<Instant>,
        evidence: PlanEvidence,
    ) -> Self {
        let lo = now_ns();
        let reference = Instant::now();
        let hi = now_ns();
        let mid = lo + (hi - lo) / 2;
        let map = |at: Instant| {
            if at >= reference {
                mid.saturating_add(at.duration_since(reference).as_nanos() as u64)
            } else {
                mid.saturating_sub(reference.duration_since(at).as_nanos() as u64)
            }
        };
        Self {
            task,
            source,
            reason: evidence.reason,
            eligible: evidence.eligible,
            armed_ns: hi,
            source_wait_since_ns: map(start),
            planned_wake_ns: planned.map(map),
            floor_ns: floor.as_nanos() as u64,
            budget_ns: evidence.budget.map(|d| d.as_nanos() as u64),
            cpu_free_at_arm: evidence.cpu_free,
            clock_bracket_ns: hi - lo,
            first_poll_ns: None,
            timer_expired_ns: None,
            wake_observed_ns: None,
            target_attempts: vec![],
            retries: vec![],
            cpu_free_at_settlement: 0,
            source_acquired_ns: None,
            target_acquired_ns: None,
        }
    }
}
