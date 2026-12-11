//! Single-node bidirectional CPU/Metal trials for the timed row operator.
use super::JobRun;
use crate::{JobError, executor::Backend, timing};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const SAVINGS_MARGIN_NS: u64 = 250_000;

#[derive(Debug, Clone, Copy)]
pub struct ServiceSample {
    pub task: usize,
    pub work: u64,
    pub elapsed_ns: u64,
}

impl ServiceSample {
    fn project(self, work: u64) -> u64 {
        let ns = (u128::from(self.elapsed_ns) * u128::from(work)).div_ceil(u128::from(self.work));
        u64::try_from(ns).unwrap_or(u64::MAX)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMoveModel {
    QueuedWork,
    /// Replay reference: pool idle and contended admissions (v0.61).
    ObservedWaitV1,
    /// Replay reference: pressure-onset repricing without balancing this job's own Metal queue.
    ObservedWaitV2,
    /// Pressure-onset repricing and work sharing while this job occupies the Metal slot.
    ObservedWait,
}

/// Local costs use the instant of the initial proposal as a common origin.
#[derive(Clone, Copy, Debug)]
pub struct CpuMoveCost {
    pub samples: usize,
    pub used_pressure_onset: bool,
    pub wait_p25_ns: Option<u64>,
    pub target_wait_ns: u64,
    pub first_keep_ns: Option<u64>,
    pub first_target_wait_ns: u64,
}

impl CpuMoveCost {
    fn totals(self, queued: u64, cpu: u64, gpu: u64) -> (Option<u64>, Option<u64>) {
        let keep = self.wait_p25_ns.map(|bound| {
            cpu.saturating_add(queued.min(bound))
                .min(self.first_keep_ns.unwrap_or(u64::MAX))
        });
        (keep, Some(gpu.saturating_add(self.target_wait_ns)))
    }
}

#[derive(Debug, Clone)]
pub struct DispatchDecision {
    /// Timed routing path starts before the first demand snapshot.
    pub choose_start_ns: u64,
    /// Physical permit selection, including wakeup and polling, if entered.
    pub permit_select_ns: Option<[u64; 2]>,
    pub snapshot_ns: u64,
    pub at_ns: u64,
    pub task: usize,
    pub generation: u64,
    pub rows: std::ops::Range<usize>,
    pub planned: &'static str,
    pub issued: &'static str,
    pub reason: &'static str,
    /// Remaining ready tasks of the same initial route (every other block in a mixed job).
    pub ready_source_count: usize,
    pub cpu_free: usize,
    /// Foreign queued demand at the Metal target when evaluating a CPU block.
    pub target_gpu_waiting: bool,
    /// Foreign work waiting on the initially planned executor, measured in multiply-adds.
    pub waiting: Vec<(Arc<str>, u64)>,
    /// First sample before waiting for a slot, and physical target reservation time, if any.
    pub evaluated_ns: u64,
    pub reserved_ns: Option<u64>,
    pub work: u64,
    pub cpu_sample: Option<ServiceSample>,
    pub gpu_sample: Option<ServiceSample>,
    pub cpu_move_cost: Option<CpuMoveCost>,
    /// Active Metal task, work and service start used to price its remaining slot occupancy.
    pub own_gpu_service: Option<(usize, u64, u64)>,
    pub keep_ns: Option<u64>,
    pub move_ns: Option<u64>,
}

/// Tracks only work queued for the coordinator's execution permits.
/// Removing a ticket on cancellation also removes its demand.
#[derive(Default)]
pub(crate) struct Demand(Mutex<BTreeMap<Arc<str>, u64>>);

pub(crate) struct Ticket<'a> {
    demand: &'a Demand,
    foreign_waiting_at_entry: bool,
    task: usize,
    start: u64,
    log: &'a Mutex<Vec<timing::QueueWait>>,
    job: Arc<str>,
    work: u64,
}
impl Demand {
    pub(crate) fn enter<'a>(
        &'a self,
        job: Arc<str>,
        task: usize,
        work: u64,
        log: &'a Mutex<Vec<timing::QueueWait>>,
    ) -> Ticket<'a> {
        let mut jobs = self.0.lock().unwrap();
        let start = timing::now_ns();
        let foreign_waiting_at_entry = jobs.keys().any(|id| id != &job);
        *jobs.entry(job.clone()).or_default() += work;
        Ticket {
            demand: self,
            foreign_waiting_at_entry,
            task,
            start,
            log,
            job,
            work,
        }
    }

    fn has_others(&self, job: &str) -> bool {
        self.0.lock().unwrap().keys().any(|id| id.as_ref() != job)
    }

    fn others(&self, job: &str) -> (u64, Vec<(Arc<str>, u64)>) {
        let jobs = self.0.lock().unwrap();
        (
            timing::now_ns(),
            jobs.iter()
                .filter(|(id, _)| id.as_ref() != job)
                .map(|(id, work)| (id.clone(), *work))
                .collect(),
        )
    }
}
impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut jobs = self.demand.0.lock().unwrap();
        self.log.lock().unwrap().push(timing::QueueWait {
            task: self.task,
            foreign_waiting_at_entry: self.foreign_waiting_at_entry,
            work: self.work,
            interval_ns: [self.start, timing::now_ns()],
        });
        let work = jobs.get_mut(&self.job).unwrap();
        *work -= self.work;
        if *work == 0 {
            jobs.remove(&self.job);
        }
    }
}

pub(super) struct Trials {
    pub(super) sequence: std::sync::atomic::AtomicU64,
    pub model: Option<CpuMoveModel>,
    pub(super) lock: Arc<Semaphore>,
}
impl Default for Trials {
    fn default() -> Self {
        Self {
            model: None,
            sequence: Default::default(),
            lock: Arc::new(Semaphore::new(1)),
        }
    }
}

impl DispatchDecision {
    fn ineligible(&self, source: Backend, workers: usize) -> Option<&'static str> {
        let queued = self
            .waiting
            .iter()
            .map(|(_, n)| u128::from(*n))
            .sum::<u128>();
        let slots = if source == Backend::Cpu { workers } else { 1 };
        if queued * 4 <= u128::from(self.work) * slots as u128 * 3 {
            return Some("below_queue_threshold");
        }
        if source == Backend::Cpu && self.target_gpu_waiting {
            return Some("target_gpu_backlog");
        }
        if source == Backend::Cpu && self.cpu_free > 0 {
            return Some("cpu_slot_available");
        }
        if source == Backend::Metal && self.cpu_free <= workers / 2 {
            return Some("insufficient_cpu_headroom");
        }
        if self.ready_source_count < 10 {
            return Some("below_batch_floor");
        }
        if !self
            .keep_ns
            .zip(self.move_ns)
            .is_some_and(|(keep, change)| keep > change.saturating_add(SAVINGS_MARGIN_NS))
        {
            return Some("insufficient_cost_evidence");
        }
        None
    }
}

impl JobRun<'_> {
    fn snapshot(
        &self,
        task: usize,
        plan: Backend,
        trace: &timing::Trace,
    ) -> Result<DispatchDecision, JobError> {
        let cpu = &self.runtime.cpu;
        let metal = self.runtime.metal.as_ref().unwrap();
        let workers = self.runtime.config.workers;
        let demand = match plan {
            Backend::Cpu => &cpu.demand,
            Backend::Metal => &metal.demand,
        };
        let (snapshot_ns, waiting) = demand.others(self.spec.id());
        let queued = waiting
            .iter()
            .map(|(_, w)| *w)
            .fold(0u64, u64::saturating_add);
        let rows = self.ledger.rows(task)?;
        let work = self.spec.work(rows.len());
        let [c, g] = trace.latest_services();
        let (keep_ns, move_ns) = match plan {
            Backend::Cpu => (
                c.map(|s| s.project(work.saturating_add(queued.div_ceil(workers as u64)))),
                g.map(|s| s.project(work)),
            ),
            Backend::Metal => (
                g.map(|s| s.project(work.saturating_add(queued))),
                c.map(|s| s.project(work)),
            ),
        };
        Ok(DispatchDecision {
            choose_start_ns: 0,
            permit_select_ns: None,
            snapshot_ns,
            evaluated_ns: snapshot_ns,
            at_ns: 0,
            reserved_ns: None,
            task,
            generation: 1,
            rows,
            planned: plan.identity().0,
            issued: plan.identity().0,
            reason: "initial_plan",
            ready_source_count: if self.ledger.mixed() {
                (self.ledger.task_count() - task).div_ceil(2)
            } else {
                0
            },
            cpu_free: cpu.free(),
            target_gpu_waiting: plan == Backend::Cpu && metal.demand.has_others(self.spec.id()),
            waiting,
            work,
            cpu_sample: c,
            gpu_sample: g,
            cpu_move_cost: None,
            own_gpu_service: None,
            keep_ns,
            move_ns,
        })
    }

    fn price_cpu_move(
        &self,
        d: &mut DispatchDecision,
        trace: &timing::Trace,
        first: Option<(u64, u64, u64)>,
    ) {
        let allow_onset = match self.runtime.trials.model {
            Some(CpuMoveModel::ObservedWait | CpuMoveModel::ObservedWaitV2) => true,
            Some(CpuMoveModel::ObservedWaitV1) => false,
            _ => return,
        };
        if d.planned != Backend::Cpu.identity().0 || d.waiting.is_empty() {
            return;
        }
        let (Some(cpu), Some(gpu)) = (d.cpu_sample, d.gpu_sample) else {
            return;
        };
        let cpu_service = cpu.project(d.work);
        let gpu_service = gpu.project(d.work);
        let queued = d
            .waiting
            .iter()
            .fold(0u64, |sum, (_, n)| sum.saturating_add(*n));
        let queue_ns = cpu.project(queued.div_ceil(self.runtime.config.workers as u64));
        let history = trace.recent_cpu_waits(
            d.work,
            d.snapshot_ns,
            // Comparable FIFO admissions arrive at the rate of queue + service under pressure.
            cpu_service
                .saturating_add(queue_ns)
                .max(gpu_service)
                .saturating_mul(8),
        );
        let (first_keep_ns, first_target_wait_ns, target_wait_ns) = match first {
            Some((keep, original_wait, measured)) => (Some(keep), original_wait, measured),
            None => {
                let wait = if self.runtime.metal.as_ref().unwrap().has_free_slot() {
                    0
                } else {
                    gpu_service
                };
                (None, wait, wait)
            }
        };
        let mut cost = CpuMoveCost {
            used_pressure_onset: false,
            samples: history.samples,
            wait_p25_ns: history.p25,
            target_wait_ns,
            first_keep_ns,
            first_target_wait_ns,
        };
        let mut totals = cost.totals(queue_ns, cpu_service, gpu_service);
        let hurdle = gpu_service
            .saturating_add(target_wait_ns)
            .saturating_add(SAVINGS_MARGIN_NS);
        if allow_onset
            && let Some((samples, wait)) = history.onset
            && totals.0.is_some_and(|keep| keep <= hurdle)
        {
            let trial = CpuMoveCost {
                samples,
                wait_p25_ns: Some(wait),
                used_pressure_onset: true,
                ..cost
            };
            let repriced = trial.totals(queue_ns, cpu_service, gpu_service);
            if repriced.0.is_some_and(|keep| keep > hurdle) {
                cost = trial;
                totals = repriced;
            }
        }
        (d.keep_ns, d.move_ns) = totals;
        d.cpu_move_cost = Some(cost);
    }

    /// A busy Metal slot can block the single grant stream even when the foreground
    /// is its only user. Reserve surplus CPU capacity for an independent ready row.
    fn share_own_gpu_work(
        &self,
        d: &mut DispatchDecision,
        trace: &timing::Trace,
    ) -> Option<OwnedSemaphorePermit> {
        let workers = self.runtime.config.workers;
        // Leave at least two slots, one for the next planned CPU row and one for arrivals.
        let protected = (workers / 2).max(2);
        if self.runtime.trials.model != Some(CpuMoveModel::ObservedWait)
            || !self.ledger.mixed()
            || d.planned != Backend::Metal.identity().0
            || d.ready_source_count < 10
            || d.cpu_free <= protected
            || !d.waiting.is_empty()
            || self.trial.is_some()
            || self.runtime.cpu.demand.has_others(self.spec.id())
        {
            return None;
        }
        let gpu = d.gpu_sample?;
        let cpu = d.cpu_sample?;
        let active = trace.active_gpu()?;
        let remaining = gpu
            .project(active.1)
            .saturating_sub(d.snapshot_ns.checked_sub(active.2)?);
        let keep = remaining.saturating_add(gpu.project(d.work));
        let target = cpu.project(d.work);
        if remaining == 0 || keep <= target.saturating_add(SAVINGS_MARGIN_NS) {
            return None;
        }
        let permit = self.runtime.cpu.try_reserve_above(protected)?;
        d.keep_ns = Some(keep);
        d.move_ns = Some(target);
        d.own_gpu_service = Some(active);
        d.reserved_ns = Some(timing::now_ns());
        Some(permit)
    }

    /// The job actor exclusively owns the Ready frontier. A contested CPU block
    /// stays Ready while awaiting physical capacity. Only the grant after choose
    /// transfers ownership, and carries the actual target semaphore permit.
    pub(super) async fn choose(
        &mut self,
        task: usize,
    ) -> Result<(Backend, Option<OwnedSemaphorePermit>), JobError> {
        let planned = self.ledger.ready_route(task)?;
        if self.automatic.is_some() {
            return self.choose_auto(task, planned).await;
        }
        if matches!(self.spec.as_ref(), crate::ComputeSpec::Vector(_)) {
            return Ok((planned, None));
        }
        let Some(trace) = self.trace.clone() else {
            return Ok((planned, None));
        };
        let started = timing::now_ns();
        let mut permit_select = None;
        let mut d = self.snapshot(task, planned, &trace)?;
        self.price_cpu_move(&mut d, &trace, None);
        let workers = self.runtime.config.workers;
        let mut issued = planned;
        let mut slot = None;
        d.reason = if !self.ledger.mixed() {
            "initial_plan"
        } else if self.runtime.trials.model.is_none() {
            "fixed_policy"
        } else if let Some(permit) = self.share_own_gpu_work(&mut d, &trace) {
            issued = Backend::Cpu;
            slot = Some(permit);
            "own_gpu_busy_cpu_headroom"
        } else if let Some(reason) = d.ineligible(planned, workers) {
            reason
        } else if let Ok(lock) = self.runtime.trials.lock.clone().try_acquire_owned() {
            match planned {
                Backend::Metal => {
                    if let Some(cpu) = self.runtime.cpu.try_reserve_above(workers / 2) {
                        d.reserved_ns = Some(timing::now_ns());
                        self.trial = Some((task, lock));
                        issued = Backend::Cpu;
                        slot = Some(cpu);
                        "gpu_backlog_cpu_faster"
                    } else {
                        "cpu_reservation_changed"
                    }
                }
                Backend::Cpu => {
                    let metal = self.runtime.metal.as_ref().unwrap();
                    if metal.grid_for(&d.rows, &self.spec).is_err() {
                        "incompatible_metal_block"
                    } else {
                        // FIFO on both executors. If both can admit now, keep the initial plan.
                        let enter = timing::now_ns();
                        let (available, permit) = tokio::select! {
                            biased;
                            cpu = self.runtime.cpu.reserve() => (Backend::Cpu, cpu?),
                            gpu = metal.reserve() => (Backend::Metal, gpu?),
                        };
                        let selected = timing::now_ns();
                        permit_select = Some([enter, selected]);
                        if available == Backend::Cpu {
                            slot = Some(permit);
                            "cpu_slot_available"
                        } else {
                            let reserved = selected;
                            let initial = d.snapshot_ns;
                            let first = d.cpu_move_cost.and_then(|cost| {
                                d.keep_ns
                                    .map(|keep| (keep, cost.target_wait_ns, reserved - enter))
                            });
                            d = self.snapshot(task, planned, &trace)?;
                            self.price_cpu_move(&mut d, &trace, first);
                            d.evaluated_ns = initial;
                            if let Some(reason) = d.ineligible(planned, workers) {
                                // Returning here releases the unissued Metal reservation.
                                reason
                            } else {
                                self.ledger.ready_route(task)?;
                                d.reserved_ns = Some(reserved);
                                self.trial = Some((task, lock));
                                issued = Backend::Metal;
                                slot = Some(permit);
                                "cpu_backlog_gpu_faster"
                            }
                        }
                    }
                }
            }
        } else {
            "trial_in_flight"
        };
        d.choose_start_ns = started;
        d.permit_select_ns = permit_select;
        d.at_ns = timing::now_ns();
        d.issued = issued.identity().0;
        self.decisions.push(d);
        Ok((issued, slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_sharing_cannot_consume_the_protected_cpu_slots() {
        let cpu = crate::executor::CpuExecutor::new(3).unwrap();
        let permit = cpu.try_reserve_above(2).unwrap();
        assert_eq!(cpu.free(), 2);
        assert!(cpu.try_reserve_above(2).is_none());
        drop(permit);
        assert_eq!(cpu.free(), 3);
        let small_pool = crate::executor::CpuExecutor::new(2).unwrap();
        assert!(small_pool.try_reserve_above(2).is_none());
    }

    #[test]
    fn contention_is_latched_before_ticket_insertion() {
        let demand = Demand::default();
        let log = Mutex::default();
        let first = demand.enter(Arc::from("a"), 0, 1, &log);
        let same_job = demand.enter(Arc::from("a"), 1, 1, &log);
        let foreign = demand.enter(Arc::from("b"), 2, 1, &log);
        drop(first);
        drop(same_job);
        drop(foreign);
        let records = log.lock().unwrap();
        assert_eq!(
            records
                .iter()
                .map(|q| q.foreign_waiting_at_entry)
                .collect::<Vec<_>>(),
            [false, false, true]
        );
    }

    #[test]
    fn measured_queue_caps_source_and_elapsed_permit_time_is_charged_once() {
        let cost = CpuMoveCost {
            used_pressure_onset: false,
            samples: 4,
            wait_p25_ns: Some(4),
            target_wait_ns: 2,
            first_keep_ns: None,
            first_target_wait_ns: 2,
        };
        assert_eq!(cost.totals(80, 3, 5), (Some(7), Some(7)));
        let final_cost = CpuMoveCost {
            first_keep_ns: Some(7),
            target_wait_ns: 6,
            ..cost
        };
        assert_eq!(final_cost.totals(80, 10, 5), (Some(7), Some(11)));
        assert_eq!(
            CpuMoveCost {
                wait_p25_ns: None,
                ..cost
            }
            .totals(80, 3, 5)
            .0,
            None
        );
    }

    #[test]
    fn cpu_proposal_rechecks_backlog_capacity_and_savings_after_reservation() {
        let mut decision = DispatchDecision {
            choose_start_ns: 0,
            permit_select_ns: None,
            snapshot_ns: 0,
            evaluated_ns: 0,
            at_ns: 0,
            reserved_ns: None,
            task: 0,
            generation: 1,
            rows: 0..1,
            planned: "cpu0",
            issued: "cpu0",
            reason: "initial_plan",
            ready_source_count: 10,
            cpu_free: 0,
            target_gpu_waiting: false,
            waiting: vec![(Arc::from("background"), 151)],
            work: 100,
            cpu_sample: None,
            gpu_sample: None,
            cpu_move_cost: None,
            own_gpu_service: None,
            keep_ns: Some(SAVINGS_MARGIN_NS + 2),
            move_ns: Some(1),
        };
        assert_eq!(decision.ineligible(Backend::Cpu, 2), None);
        decision.waiting[0].1 = 150;
        assert_eq!(
            decision.ineligible(Backend::Cpu, 2),
            Some("below_queue_threshold")
        );
        decision.waiting[0].1 = 151;
        decision.target_gpu_waiting = true;
        assert_eq!(
            decision.ineligible(Backend::Cpu, 2),
            Some("target_gpu_backlog")
        );
        decision.target_gpu_waiting = false;
        decision.cpu_free = 1;
        assert_eq!(
            decision.ineligible(Backend::Cpu, 2),
            Some("cpu_slot_available")
        );
        decision.cpu_free = 0;
        decision.ready_source_count = 9;
        assert_eq!(
            decision.ineligible(Backend::Cpu, 2),
            Some("below_batch_floor")
        );
        decision.ready_source_count = 10;
        decision.keep_ns = Some(SAVINGS_MARGIN_NS + 1);
        assert_eq!(
            decision.ineligible(Backend::Cpu, 2),
            Some("insufficient_cost_evidence")
        );
    }
}
