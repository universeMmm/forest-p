//! Local, empirical admission for the registered operators. Each unique job executes once.
use super::response::{LockRelease, ResponseBucket, ResponseWindow};
use super::*;
use crate::{DotPrecision, Matrix, Placement, VectorOp, VectorSpec};
use std::time::{Duration, Instant};

/// Admission freezes these cold-start limits and workload calibration for the entire job.
#[derive(Clone, Copy, Debug)]
pub struct TrialRules {
    pub max_batch: std::num::NonZeroU8,
    pub matrix_mac_per_ms: std::num::NonZeroU64,
    pub vector_pairs_per_ms: std::num::NonZeroU64,
    pub deadline_multiplier: std::num::NonZeroU8,
}
impl Default for TrialRules {
    fn default() -> Self {
        Self {
            max_batch: 8.try_into().unwrap(),
            matrix_mac_per_ms: 4_000_000.try_into().unwrap(),
            vector_pairs_per_ms: 32_768.try_into().unwrap(),
            deadline_multiplier: 5.try_into().unwrap(),
        }
    }
}
impl TrialRules {
    fn horizon(self, spec: &ComputeSpec, grain: usize) -> Duration {
        let rate = match spec {
            ComputeSpec::Matrix(_) => self.matrix_mac_per_ms,
            ComputeSpec::Vector(_) => self.vector_pairs_per_ms,
        };
        let micros = spec.work(grain).saturating_mul(1000).div_ceil(rate.get());
        Duration::from_micros(micros.max(100)).saturating_mul(self.deadline_multiplier.get().into())
    }
}
impl Coordinator {
    /// Affects future admissions. Existing jobs retain the rules in their PlanDecision.
    pub fn set_trial_rules(&self, rules: TrialRules) {
        *self.runtime.trial_rules.write().unwrap() = rules;
    }
}
/// The caller supplies operands and the numerical contract. The coordinator owns placement and grain.
#[derive(Clone, Debug)]
pub enum AutoJob {
    Matmul {
        id: String,
        a: Matrix,
        b: Matrix,
    },
    Vector {
        id: String,
        op: VectorOp,
        a: Arc<[f32]>,
        b: Arc<[f32]>,
        precision: Option<DotPrecision>,
    },
}

impl AutoJob {
    pub fn matmul(id: impl Into<String>, a: Matrix, b: Matrix) -> Self {
        Self::Matmul {
            id: id.into(),
            a,
            b,
        }
    }
    pub fn vector(
        id: impl Into<String>,
        op: VectorOp,
        a: impl Into<Arc<[f32]>>,
        b: impl Into<Arc<[f32]>>,
        precision: Option<DotPrecision>,
    ) -> Self {
        Self::Vector {
            id: id.into(),
            op,
            a: a.into(),
            b: b.into(),
            precision,
        }
    }
    pub(super) fn canonical(self) -> ComputeSpec {
        // A single block is the minimum-space description and is independent of learned choices.
        match self {
            Self::Matmul { id, a, b } => {
                let extent = a.shape().0.max(1);
                JobSpec::matmul(id, a, b, extent).into()
            }
            Self::Vector {
                id,
                op,
                a,
                b,
                precision,
            } => {
                let extent = a.len().max(1);
                let mut s = VectorSpec::new(id, op, a, b, extent);
                s.dot_precision = precision;
                s.into()
            }
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub placement: Placement,
    /// Matrix output rows or vector input pairs per logical block.
    pub block_size: usize,
}
impl ExecutionPlan {
    fn apply(self, spec: &mut ComputeSpec) {
        match spec {
            ComputeSpec::Matrix(s) => {
                s.block_height = self.block_size;
                s.implementations = match self.placement {
                    Placement::Cpu => vec![CPU_ROWS.into()],
                    Placement::Metal => vec![METAL_ROWS.into()],
                    Placement::Mixed => vec![CPU_ROWS.into(), METAL_ROWS.into()],
                };
            }
            ComputeSpec::Vector(s) => {
                s.chunk_len = self.block_size;
                s.placement = self.placement;
            }
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PlanReason {
    SingleCandidate,
    ColdStart,
    BlockHistory,
    Calibration,
    Measured,
    Refresh,
    DevicePressure,
}
#[derive(Debug, Clone)]
pub struct PlanEstimate {
    pub plan: ExecutionPlan,
    pub samples: usize,
    pub in_flight: usize,
    pub block_prediction: Option<crate::BlockPrediction>,
    pub median: Option<Duration>,
    pub service_projection: Option<Duration>,
}
#[derive(Debug, Clone)]
pub struct PlanDecision {
    pub trial_rules: TrialRules,
    pub cold_commit_horizon: Duration,
    pub available_cpu_slots: usize,
    pub available_metal_slot: bool,
    pub selected: ExecutionPlan,
    pub reason: PlanReason,
    pub workers: usize,
    pub candidates: Vec<PlanEstimate>,
}

#[derive(Clone, Debug)]
pub struct Reroute {
    pub response_revision: u64,
    /// Contiguous lane candidates at the decision snapshot are anchor + i * stride.
    pub batch_anchor: usize,
    pub candidate_stride: usize,
    pub proposed_count: usize,
    /// Tasks for which a physical target permit was obtained before handoff.
    pub reserved_count: usize,
    /// Reason the proposed suffix stayed ready on the original lane.
    pub withheld_reason: Option<&'static str>,
    pub tail: Option<policy::TailForecast>,
    pub finish_estimate: Option<policy::FinishEstimate>,
    pub graph_finish_estimate: Option<policy::FinishEstimate>,
    pub cooldown: Duration,
    pub reversals: u8,
    pub source_window: ResponseWindow,
    pub source_probe: Option<response::SourceProbe>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub gpu_wait: Option<super::gpu_wait::GpuWaitComparison>,
    pub prior_wait_effect: response::WaitEffect,
    pub bucket: ResponseBucket,
    pub ack_window: ResponseWindow,
    pub commit_window: ResponseWindow,
    pub lock_release: Option<(LockRelease, Duration)>,
    pub interference_epoch: u64,
    pub external_cpu_at_issue: Option<(Duration, f64)>,
    pub sequence: u64,
    pub task: usize,
    pub range: std::ops::Range<usize>,
    pub from: Placement,
    pub to: Placement,
    pub eligible: usize,
    pub observed_wait: Duration,
    pub target_budget: Duration,
    /// Minimum source wait before adding the required savings margin.
    pub probe_floor: Duration,
    /// Target single-block statistics available at decision time.
    pub target_block_cost: Option<crate::BlockCost>,
    /// Mach nanoseconds when the actor records the decision holding the target permit.
    pub issued_mach_ns: u64,
    /// Host monotonic offsets from the first submission.
    pub issued: Duration,
    pub accepted: Option<Duration>,
    pub committed: Option<Duration>,
}

/// A real alternate permit was returned without issuing this still-ready task.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DeclinedProbe {
    pub task: usize,
    pub range: std::ops::Range<usize>,
    pub from: crate::BlockDevice,
    pub to: crate::BlockDevice,
    pub at: Duration,
    pub reason: &'static str,
    pub source_wait: Duration,
    pub required_wait: Duration,
    pub response_revision: u64,
    pub policy_version: u32,
}

/// Per preferred device, kept with this job's decision ledger. Order is CPU, Metal.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct LaneStats {
    pub waits: usize,
    pub probes_armed: usize,
    pub short_cpu_recovered: usize,
    pub short_cpu_promoted: usize,
    pub below_ready_minimum: usize,
    pub trial_or_retry_pending: usize,
    pub outside_probe_stride: usize,
    pub resumed_on_source: usize,
    pub alternative_declined: usize,
    /// Head reservations won by the alternate device.
    pub rerouted: usize,
    /// Unique task grants in those reservations, including batch followers.
    pub rerouted_blocks: usize,
    pub tail_batches: usize,
    pub tail_blocks: usize,
    pub longest_wait_us: u64,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(super) const MIN_READY: usize = 10;

pub(super) struct AutoRun {
    pub end: OnceLock<Duration>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub graph: OnceLock<graph::projection::NodeClock>,
    pub resources: Mutex<Vec<telemetry::ResourceSample>>,
    pub dispatches: Mutex<Vec<policy::DispatchObservation>>,
    pub policy: Mutex<Vec<policy::PolicyChange>>,
    pub(super) recoveries: Mutex<Vec<super::Recovery>>,
    pub lanes: OnceLock<[LaneStats; 2]>,
    pub decision: PlanDecision,
    pub moves: Mutex<Vec<Reroute>>,
    pub declined: Mutex<Vec<DeclinedProbe>>,
    pub start: Instant,
    pub dual: bool,
}

/// Number of unique jobs currently executing and the start sequence on this coordinator.
#[derive(Default)]
pub(super) struct Activity(Mutex<(usize, u64)>);
pub(super) struct ActiveJob {
    activity: Arc<Activity>,
}
impl Activity {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(super) fn epoch(&self) -> u64 {
        self.0.lock().unwrap().1
    }

    pub fn enter(self: &Arc<Self>) -> ActiveJob {
        let mut state = self.0.lock().unwrap();
        state.0 += 1;
        state.1 = state.1.wrapping_add(1);
        ActiveJob {
            activity: self.clone(),
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(super) fn concurrent(&self) -> bool {
        self.0.lock().unwrap().0 > 1
    }
}
impl Drop for ActiveJob {
    fn drop(&mut self) {
        let mut state = self.activity.0.lock().unwrap();
        state.0 -= 1;
        state.1 = state.1.wrapping_add(1);
    }
}

impl Runtime {
    fn candidates(&self, spec: &ComputeSpec) -> Vec<ExecutionPlan> {
        let (extent, base, large, mut budget) = match spec {
            ComputeSpec::Matrix(m) => {
                let (r, k) = m.a.shape();
                let n = m.b.shape().1;
                // Roughly 96 KiB of input rows per fine block. Grow for expensive calls.
                let base = (24_576 / k.max(1)).clamp(1, 256);
                (
                    r,
                    base,
                    r.saturating_mul(k).saturating_mul(n) >= 1_000_000,
                    self.config.max_blocks,
                )
            }
            ComputeSpec::Vector(v) => {
                let budget = if v.op == VectorOp::Dot {
                    self.config.max_blocks.min(self.config.max_output_bytes / 4)
                } else {
                    self.config.max_blocks
                };
                (v.a.len(), 4096, v.a.len() >= 65_536, budget)
            }
        };
        budget = budget.max(1);
        let min_grain = extent.div_ceil(budget).max(1);
        let extent = extent.max(1);
        let mut choices = Vec::new();

        for multiplier in [1, 4, 16] {
            let grain = if large {
                (base * multiplier).max(min_grain).min(extent)
            } else {
                extent
            };
            #[cfg(feature = "metal")]
            let gpu = large
                && self
                    .metal
                    .as_ref()
                    .is_some_and(|m| m.grid_for(&(0..grain), spec).is_ok());
            #[cfg(not(feature = "metal"))]
            let gpu = false;

            for place in [Placement::Cpu, Placement::Metal, Placement::Mixed] {
                if place != Placement::Cpu
                    && (!gpu || (place == Placement::Mixed && extent <= grain))
                {
                    continue;
                }
                let plan = ExecutionPlan {
                    placement: place,
                    block_size: grain,
                };
                if !choices.contains(&plan) {
                    choices.push(plan);
                }
            }
        }
        choices
    }

    fn initial_plan(&self, spec: &ComputeSpec, candidates: &[PlanEstimate]) -> usize {
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if let Some(plan) = self.matrix_probe.as_ref().and_then(|probe| probe.initial) {
            return candidates
                .iter()
                .position(|c| c.plan == plan)
                .expect("diagnostic candidate");
        }
        let ComputeSpec::Matrix(m) = spec else {
            return 0;
        };
        let (rows, k) = m.a.shape();
        let cols = m.b.shape().1;
        let work = rows as u128 * k as u128 * cols as u128;
        let words =
            m.a.values().len() as u128 + m.b.values().len() as u128 + rows as u128 * cols as u128;
        if work < 8 * words {
            return 0;
        }
        // Start a compute-dense unknown shape on both engines only if that split
        // can still feed every host worker. Larger host budgets keep the CPU prior.
        let medium = candidates[0].plan.block_size.saturating_mul(4).min(rows);
        candidates
            .iter()
            .position(|e| {
                e.plan.placement == Placement::Mixed
                    && e.plan.block_size == medium
                    && rows.div_ceil(medium).div_ceil(2) >= self.config.workers
            })
            .unwrap_or(0)
    }

    #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(super) fn select(&self, spec: &mut ComputeSpec, start: Instant) -> Arc<AutoRun> {
        self.select_with_history(spec, start, None)
    }
    pub(super) fn select_with_history(
        &self,
        spec: &mut ComputeSpec,
        start: Instant,
        history: Option<&block_time::Monitor>,
    ) -> Arc<AutoRun> {
        let mut candidates: Vec<_> = self
            .candidates(spec)
            .into_iter()
            .map(|plan| PlanEstimate {
                plan,
                samples: 0,
                in_flight: 0,
                block_prediction: None,
                median: None,
                service_projection: None,
            })
            .collect();
        let free = self.cpu.free();
        #[cfg(feature = "metal")]
        let gpu_free = self.metal.as_ref().is_some_and(|g| g.has_free_slot());
        #[cfg(not(feature = "metal"))]
        let gpu_free = false;
        let mut learned = None;
        if let Some(history) = history {
            let extent = match &*spec {
                ComputeSpec::Matrix(m) => m.a.shape().0,
                ComputeSpec::Vector(v) => v.a.len(),
            };
            for (i, candidate) in candidates.iter_mut().enumerate() {
                let p = candidate.plan;
                let blocks = extent.div_ceil(p.block_size);
                let (cpu, gpu) = match p.placement {
                    Placement::Cpu => (blocks, 0),
                    Placement::Metal => (0, blocks),
                    Placement::Mixed => (blocks.div_ceil(2), blocks / 2),
                };
                let quote = |device, n: usize, workers| -> Option<(Duration, usize)> {
                    if n == 0 {
                        return Some((Duration::ZERO, usize::MAX));
                    }
                    let cost = history.estimate(device, p.block_size)?;
                    Some((
                        cost.target_cost()
                            .saturating_mul(n.div_ceil(workers).try_into().unwrap_or(u32::MAX)),
                        cost.samples,
                    ))
                };
                if let (Some(a), Some(b)) = (
                    quote(crate::BlockDevice::Cpu, cpu, self.config.workers),
                    quote(crate::BlockDevice::Metal, gpu, 1),
                ) {
                    let estimate = a.0.max(b.0);
                    candidate.samples = a.1.min(b.1);
                    candidate.service_projection = Some(estimate);
                    if learned.is_none_or(|(_, time)| estimate < time) {
                        learned = Some((i, estimate));
                    }
                }
            }
        }
        let initial = learned
            .map(|(i, _)| i)
            .unwrap_or_else(|| self.initial_plan(spec, &candidates));
        let preferred = match (free > 0, gpu_free) {
            (true, false) => Some(Placement::Cpu),
            (false, true) => Some(Placement::Metal),
            _ => None,
        };
        let idx = preferred
            .and_then(|placement| {
                candidates.iter().position(|entry| {
                    entry.plan.placement == placement
                        && entry.plan.block_size == candidates[initial].plan.block_size
                })
            })
            .unwrap_or(initial);
        let reason = if candidates.len() == 1 {
            PlanReason::SingleCandidate
        } else if idx != initial {
            PlanReason::DevicePressure
        } else if learned.is_some() {
            PlanReason::BlockHistory
        } else {
            PlanReason::ColdStart
        };
        let selected = candidates[idx].plan;
        let dual = candidates.iter().any(|e| {
            e.plan.placement == Placement::Metal && e.plan.block_size == selected.block_size
        });
        selected.apply(spec);
        let trial_rules = *self.trial_rules.read().unwrap();
        let decision = PlanDecision {
            trial_rules,
            cold_commit_horizon: trial_rules.horizon(spec, selected.block_size),
            selected,
            available_cpu_slots: free,
            available_metal_slot: gpu_free,
            reason,
            workers: self.config.workers,
            candidates,
        };
        Arc::new(AutoRun {
            end: OnceLock::new(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            graph: OnceLock::new(),
            resources: Default::default(),
            dispatches: Default::default(),
            policy: Default::default(),
            recoveries: Default::default(),
            lanes: OnceLock::new(),
            decision,
            moves: Default::default(),
            declined: Default::default(),
            start,
            dual,
        })
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod live {
    use super::response::model::Expected;
    use super::*;
    use std::sync::atomic::Ordering;

    pub(in crate::coordinator) async fn alarm(deadline: Instant) {
        observed_alarm(deadline, None).await;
    }
    pub(in crate::coordinator) async fn observed_alarm(
        deadline: Instant,
        expired: Option<Arc<std::sync::atomic::AtomicU64>>,
    ) {
        super::super::deadline::wait(deadline, expired).await;
    }

    use tokio::sync::OwnedSemaphorePermit;

    pub(in crate::coordinator) fn floor(competing: bool) -> Duration {
        Duration::from_millis(if competing { 1 } else { 8 })
    }
    pub(in crate::coordinator) fn other(device: Backend) -> Backend {
        match device {
            Backend::Cpu => Backend::Metal,
            Backend::Metal => Backend::Cpu,
        }
    }
    fn placement(device: Backend) -> Placement {
        match device {
            Backend::Cpu => Placement::Cpu,
            Backend::Metal => Placement::Metal,
        }
    }
    pub(in crate::coordinator) struct TrialQuote {
        bucket: ResponseBucket,
        ack: response::ResponseEstimate,
        commit: response::ResponseEstimate,
        source_arrival: response::ResponseEstimate,
        prior_wait_effect: response::WaitEffect,
        target_block_cost: Option<crate::BlockCost>,
        pub budget: Duration,
    }

    impl TrialQuote {
        pub(in crate::coordinator) fn mature(&self) -> bool {
            self.commit.source == response::EstimateSource::Exact
                && self.commit.upper.is_some()
                && self.target_block_cost.is_some()
        }
    }
    #[derive(Default)]
    pub(in crate::coordinator) struct Feedback {
        pub(in crate::coordinator) counters: telemetry::live::Counters,
        pub(in crate::coordinator) health: policy::control::Health,
        pub(in crate::coordinator) route_reason: Option<&'static str>,
        pub(in crate::coordinator) book: response::model::Book,
        due: std::collections::BTreeMap<Duration, Vec<(usize, Expected)>>,
        pub(in crate::coordinator) next_trial: Option<Instant>,
        stability: Stability,
        moves: bool,
        outstanding: std::collections::BTreeSet<usize>,
        source_probe: Option<usize>,
        pub(in crate::coordinator) deadline: Option<Instant>,
    }

    #[cfg(test)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires Metal command submission and a failed physical readback"]
    async fn physical_auto_recovers_failed_readback() {
        let c = Coordinator::with_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        let a = Matrix::new(2051, 128, vec![1; 2051 * 128]).unwrap();
        let b = Matrix::new(128, 128, vec![2; 128 * 128]).unwrap();
        let cpu0 = c.runtime.cpu.reserve().await.unwrap();
        let cpu1 = c.runtime.cpu.reserve().await.unwrap();
        c.runtime
            .metal
            .as_ref()
            .unwrap()
            .cancel_next_map
            .store(true, Ordering::SeqCst);
        let h = c
            .submit_auto(AutoJob::matmul("replace-on-readback", a, b))
            .await
            .unwrap();
        assert_eq!(h.plan().unwrap().selected.placement, Placement::Metal);
        drop((cpu0, cpu1));
        let ComputeResult::Matrix(result) = h.wait().await.unwrap() else {
            panic!("matrix")
        };
        let changes = h.recoveries();
        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert_eq!(
            (
                change.old_generation,
                change.new_generation,
                change.from,
                change.to
            ),
            (1, 2, "gpu0", "cpu0")
        );
        let receipts: Vec<_> = result
            .commits
            .iter()
            .filter(|r| r.task == change.task)
            .collect();
        assert_eq!(receipts.len(), 1);
        assert_eq!((receipts[0].generation, receipts[0].executor), (2, "cpu0"));
        assert_eq!(receipts[0].rows, change.range);
        assert!(result.matrix.values().iter().all(|&x| x == 256));
        println!(
            "recovery task={} rows={:?} gpu0/g1 -> cpu0/g2 cause={} commits={} outputs={}",
            change.task,
            change.range,
            change.cause,
            result.commits.len(),
            result.matrix.values().len()
        );
    }
    #[derive(Default)]
    struct Stability {
        last: Option<(Placement, u64, Instant)>,
        reversals: u8,
    }
    impl Stability {
        fn update(
            &mut self,
            from: Placement,
            epoch: u64,
            now: Instant,
            base: Duration,
        ) -> Duration {
            self.reversals = match self.last {
                Some((previous, old, at))
                    if old == epoch && now.duration_since(at) < Duration::from_millis(250) =>
                {
                    if previous != from {
                        self.reversals.saturating_add(1).min(3)
                    } else {
                        self.reversals.saturating_sub(1)
                    }
                }
                _ => 0,
            };
            self.last = Some((from, epoch, now));
            base.max(Duration::from_millis(2))
                .saturating_mul(1u32 << self.reversals)
                .min(Duration::from_millis(250))
        }
    }

    impl JobRun<'_> {
        pub(in crate::coordinator) fn settle_windows(&mut self) {
            self.sample_resources();
            let Some(run) = self.automatic.as_ref() else {
                return;
            };
            let now = run.start.elapsed();
            if let Some(change) = self
                .pressure
                .health
                .inspect(now, self.runtime.activity.0.lock().unwrap().1)
            {
                run.policy.lock().unwrap().push(change);
            }
            if let Some(change) = self
                .pressure
                .health
                .release_physical(now, |(id, generation)| {
                    self.ledger
                        .retired_attempt(id, generation)
                        .cloned()
                        .or_else(|| {
                            self.ledger
                                .lookup(id)
                                .ok()
                                .filter(|g| g.generation == generation)
                        })
                        .is_some_and(|g| g.ticket.as_ref().is_none_or(|t| !t.is_released()))
                })
            {
                run.policy.lock().unwrap().push(change);
            }
            while self
                .pressure
                .due
                .first_key_value()
                .is_some_and(|(at, _)| *at <= now)
            {
                let (at, items) = self.pressure.due.pop_first().unwrap();
                let mut records = run.moves.lock().unwrap();
                for (index, kind) in items {
                    let m = &mut records[index];
                    let weight = self.sample_weight(m);
                    let window = match kind {
                        Expected::Accepted => &mut m.ack_window,
                        Expected::Committed => &mut m.commit_window,
                        Expected::NextSourceAdmission => &mut m.source_window,
                    };
                    if window.status != response::WindowStatus::Pending {
                        continue;
                    }
                    window.expire(at);
                    if window.status == response::WindowStatus::Unconfirmed {
                        if m.batch_anchor != m.task {
                            continue;
                        }
                        self.pressure.book.set(
                            m.sequence,
                            m.from,
                            kind,
                            m.bucket,
                            at - m.issued,
                            weight,
                            true,
                        );
                    }
                }
            }
        }

        pub(in crate::coordinator) fn register_batch(
            &mut self,
            anchor: usize,
            stride: usize,
            proposed: usize,
            members: &[usize],
            withheld: Option<&'static str>,
            (projection, tail): (policy::FinishEstimate, Option<policy::TailForecast>),
        ) -> Result<(), JobError> {
            let run = self.automatic.as_ref().unwrap();
            let mut records = run.moves.lock().unwrap();
            let first = records.last_mut().ok_or(JobError::Incomplete)?;
            first.tail = tail;
            first.finish_estimate = Some(projection);
            first.graph_finish_estimate = run
                .graph
                .get()
                .map(|node| node.compare(run.start, projection));
            first.candidate_stride = stride;
            first.proposed_count = proposed;
            first.withheld_reason = withheld;
            first.reserved_count = members.len();
            let template = first.clone();
            for &task in &members[1..] {
                let mut member = template.clone();
                member.task = task;
                member.range = self.ledger.rows(task)?;
                // One source-side follow-up per batch. Target handoff and commit remain per attempt.
                member.source_window.status = response::WindowStatus::Missing;
                let index = records.len();
                for (at, kind) in [
                    (member.ack_window.deadline, Expected::Accepted),
                    (member.commit_window.deadline, Expected::Committed),
                ] {
                    self.pressure.due.entry(at).or_default().push((index, kind));
                }
                records.push(member);
                self.pressure.outstanding.insert(task);
                self.pressure.health.include_carryover((task, 1));
            }
            debug_assert_eq!(anchor, template.task);
            Ok(())
        }

        pub(in crate::coordinator) fn settle_member(&mut self, task: usize, failed: bool) {
            if !self.pressure.outstanding.remove(&task) || !self.pressure.outstanding.is_empty() {
                return;
            }
            let Some((anchor, _lock)) = self.trial.take() else {
                return;
            };
            let run = self.automatic.as_ref().unwrap();
            let mut ledger = run.moves.lock().unwrap();
            let group_failed = failed
                || ledger
                    .iter()
                    .rev()
                    .take_while(|m| m.batch_anchor == anchor)
                    .any(|m| m.commit_window.status == response::WindowStatus::Missing);
            let reason = if group_failed {
                LockRelease::Failed
            } else {
                LockRelease::Committed
            };
            let at = run.start.elapsed();
            for m in ledger
                .iter_mut()
                .rev()
                .take_while(|m| m.batch_anchor == anchor)
            {
                m.lock_release.get_or_insert((reason, at));
            }
            self.pressure.deadline = None;
        }
        fn sample_weight(&self, m: &Reroute) -> u8 {
            if m.tail.is_some()
                || m.interference_epoch != self.runtime.activity.epoch()
                || m.sequence != self.runtime.trials.sequence.load(Ordering::Relaxed)
            {
                return 0;
            }
            let run = self.automatic.as_ref().unwrap();
            let now = run.start.elapsed();
            let samples = run.resources.lock().unwrap();
            let latest = samples
                .last()
                .and_then(|s| s.external_cpu_estimate.map(|cpu| (s.at, cpu)));
            match (m.external_cpu_at_issue, latest) {
                (Some((at, base)), Some((end, cpu)))
                    if end > at && now - end <= Duration::from_millis(40) =>
                {
                    let change = (cpu - base).abs();
                    if change >= 0.15 {
                        0
                    } else if change >= 0.05 || m.bucket.target_free < 4 {
                        1
                    } else {
                        2
                    }
                }
                _ => 1, // No independent follow-up sample; keep limited evidence.
            }
        }
        pub(in crate::coordinator) fn observe_trial(&mut self, task: usize, committed: bool) {
            if !self.pressure.moves {
                return;
            }
            let Some(run) = &self.automatic else { return };
            if let Some(m) = run
                .moves
                .lock()
                .unwrap()
                .iter_mut()
                .rev()
                .find(|m| m.task == task)
            {
                let at = run.start.elapsed();
                let weight = self.sample_weight(m);
                let (window, kind) = if committed {
                    m.committed = Some(at);

                    (&mut m.commit_window, Expected::Committed)
                } else {
                    m.accepted = Some(at);
                    (&mut m.ack_window, Expected::Accepted)
                };
                window.confirm(at, weight);
                if m.task != m.batch_anchor {
                    return;
                }
                self.pressure.book.set(
                    m.sequence,
                    m.from,
                    kind,
                    m.bucket,
                    at.saturating_sub(m.issued),
                    weight,
                    false,
                );
            }
        }

        pub(in crate::coordinator) fn expire_lock(&mut self) {
            self.settle_windows();
            let Some(run) = self.automatic.as_ref() else {
                return;
            };
            if let Some((id, _)) = self.trial.take() {
                let mut moves = run.moves.lock().unwrap();
                let at = run.start.elapsed();
                for m in moves.iter_mut().rev().take_while(|m| m.batch_anchor == id) {
                    m.ack_window.expire(at);
                    m.commit_window.expire(at);
                    m.lock_release.get_or_insert((LockRelease::TimedOut, at));
                }
            }
            self.pressure.outstanding.clear();
            self.pressure.deadline = None;
        }

        pub(in crate::coordinator) async fn choose_auto(
            &mut self,
            task: usize,
            source: Backend,
        ) -> Result<(Backend, Option<OwnedSemaphorePermit>), JobError> {
            let started = Instant::now();
            let (backend, mut permit) = self.choose_with_budget(task, source).await?;
            let Some(index) = self.pressure.source_probe else {
                return Ok((backend, permit));
            };
            let run = self.automatic.as_ref().unwrap();
            let same = match backend {
                Backend::Cpu => Placement::Cpu,
                Backend::Metal => Placement::Metal,
            };
            if source != backend {
                return Ok((backend, permit));
            }
            let extent = self.ledger.rows(task)?.len();
            {
                let moves = run.moves.lock().unwrap();
                if moves[index].from != same || moves[index].range.len() != extent {
                    return Ok((backend, permit));
                }
            }
            let wait = if permit.is_some() {
                started.elapsed()
            } else {
                let start = Instant::now();
                permit = Some(match backend {
                    Backend::Cpu => self.runtime.cpu.reserve().await?,
                    Backend::Metal => self.runtime.metal.as_ref().unwrap().reserve().await?,
                });
                start.elapsed()
            };
            self.record_source_wait(task, backend, wait)?;
            Ok((backend, permit))
        }

        pub(in crate::coordinator) fn record_source_wait(
            &mut self,
            task: usize,
            backend: Backend,
            wait: Duration,
        ) -> Result<(), JobError> {
            let Some(index) = self.pressure.source_probe else {
                return Ok(());
            };
            let run = self.automatic.as_ref().unwrap();
            let mut moves = run.moves.lock().unwrap();
            let m = &mut moves[index];
            if m.from != placement(backend) || m.range.len() != self.ledger.rows(task)?.len() {
                return Ok(());
            }
            let weight = self.sample_weight(m);
            let at = run.start.elapsed();
            m.source_window.confirm(at, weight);
            let difference_ns = m.observed_wait.as_nanos() as i128 - wait.as_nanos() as i128;
            m.source_probe = Some(response::SourceProbe {
                task,
                wait,
                difference_ns,
            });
            let book = &mut self.pressure.book;
            book.observe_effect(m.from, m.bucket, difference_ns, weight);
            book.set(
                m.sequence,
                m.from,
                Expected::NextSourceAdmission,
                m.bucket,
                at - m.issued,
                weight,
                false,
            );
            self.pressure.source_probe = None;
            Ok(())
        }

        pub(in crate::coordinator) fn trial_quote(
            &self,
            task: usize,
            source: Backend,
            elapsed: Duration,
            free_fraction: usize,
            blocks: usize,
        ) -> Result<TrialQuote, JobError> {
            let run = self.automatic.as_ref().unwrap();
            let from = placement(source);
            let target = other(source);
            let baseline = Duration::from_millis(1);
            let base = run
                .decision
                .candidates
                .iter()
                .map(|e| e.plan.block_size)
                .min()
                .unwrap_or(1);
            let range = self.ledger.rows(task)?;
            let bucket = ResponseBucket {
                source_wait: match elapsed.as_millis() {
                    0 => 0,
                    1..=3 => 1,
                    4..=15 => 2,
                    _ => 3,
                },
                target_free: free_fraction.min(4) as u8,
                block_work: match range.len().saturating_mul(blocks).div_ceil(base) {
                    0 | 1 => 0,
                    2..=4 => 1,
                    _ => 2,
                },
            };
            let (ack, commit, source_arrival, prior_wait_effect) = {
                let book = &self.pressure.book;
                let horizon = self
                    .automatic
                    .as_ref()
                    .unwrap()
                    .decision
                    .cold_commit_horizon;
                (
                    book.predict_at(from, Expected::Accepted, bucket, Duration::from_millis(2)),
                    book.predict_at(from, Expected::Committed, bucket, horizon),
                    book.predict_at(from, Expected::NextSourceAdmission, bucket, horizon),
                    book.effect(from, bucket),
                )
            };
            let target_block_cost = self
                .ledger
                .monitor
                .as_ref()
                .and_then(|m| m.estimate(target.block_device(), range.len()));
            let budget = match (target_block_cost, commit.upper) {
                (Some(sample), observed) => sample.target_cost().max(observed.unwrap_or_default()),
                (None, observed) => observed.unwrap_or(baseline),
            };
            Ok(TrialQuote {
                bucket,
                ack,
                commit,
                source_arrival,
                prior_wait_effect,
                target_block_cost,
                budget,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(in crate::coordinator) fn open_trial(
            &mut self,
            task: usize,
            source: Backend,
            eligible: usize,
            elapsed: Duration,
            probe_floor: Duration,
            quote: TrialQuote,
            lock: OwnedSemaphorePermit,
        ) -> Result<(), JobError> {
            let run = self.automatic.as_ref().unwrap();
            let from = placement(source);
            let to = placement(other(source));
            let fallback = run.decision.cold_commit_horizon;
            let TrialQuote {
                bucket,
                ack,
                commit,
                source_arrival,
                prior_wait_effect,
                target_block_cost,
                budget,
            } = quote;
            let issued_mach_ns = crate::timing::now_ns();
            let issued = run.start.elapsed();
            let ack_window = ResponseWindow::new(ack, issued, Duration::from_millis(2));
            let commit_window = ResponseWindow::new(commit, issued, fallback);
            let upper = commit_window.deadline - issued;
            self.pressure.deadline = Some(run.start + commit_window.deadline + upper / 2);
            let mut records = run.moves.lock().unwrap();
            if let Some(old) = self.pressure.source_probe.take() {
                records[old].source_window.status = response::WindowStatus::Missing;
            }
            self.pressure.source_probe = Some(records.len());
            let epoch = self.runtime.activity.0.lock().unwrap().1;
            let cooldown = self
                .pressure
                .stability
                .update(from, epoch, Instant::now(), elapsed);
            // A fully negative upper quantile on the matching leaf extends the
            // pause for the next correction. A future trial can still refresh it.
            let cooldown = if prior_wait_effect.source == response::EstimateSource::Exact
                && prior_wait_effect.interval_ns.is_some_and(|v| v[1] < 0)
            {
                cooldown.saturating_mul(2).min(Duration::from_millis(250))
            } else {
                cooldown
            };
            if let Some(change) = self.pressure.health.suspect(
                issued,
                epoch,
                self.pressure.stability.reversals,
                || {
                    let mut old = self.ledger.outstanding();
                    old.insert((task, 1));
                    old
                },
            ) {
                run.policy.lock().unwrap().push(change);
            }
            let cooldown = if self.pressure.health.phase == policy::PolicyPhase::Conservative {
                cooldown.saturating_mul(2).min(Duration::from_millis(250))
            } else {
                cooldown
            };
            records.push(Reroute {
                response_revision: self.pressure.book.revision,
                batch_anchor: task,
                candidate_stride: 1,
                proposed_count: 1,
                reserved_count: 1,
                withheld_reason: None,
                tail: None,
                finish_estimate: None,
                graph_finish_estimate: None,
                issued_mach_ns,
                prior_wait_effect,
                cooldown,
                reversals: self.pressure.stability.reversals,
                source_window: ResponseWindow::new(
                    source_arrival,
                    issued,
                    fallback.saturating_mul(2),
                ),
                source_probe: None,
                gpu_wait: None,
                bucket,
                ack_window,
                commit_window,
                lock_release: None,
                interference_epoch: epoch,
                external_cpu_at_issue: run
                    .resources
                    .lock()
                    .unwrap()
                    .last()
                    .filter(|s| issued.saturating_sub(s.at) <= Duration::from_millis(40))
                    .and_then(|s| s.external_cpu_estimate.map(|v| (s.at, v))),
                sequence: self.runtime.trials.sequence.fetch_add(1, Ordering::Relaxed) + 1,
                task,
                range: self.ledger.rows(task)?,
                probe_floor,
                from,
                to,
                eligible,
                observed_wait: elapsed,
                target_budget: budget,
                target_block_cost,
                issued,
                accepted: None,
                committed: None,
            });
            let index = records.len() - 1;
            let m = &records[index];
            for (at, kind) in [
                (m.ack_window.deadline, Expected::Accepted),
                (m.commit_window.deadline, Expected::Committed),
                (m.source_window.deadline, Expected::NextSourceAdmission),
            ] {
                self.pressure.due.entry(at).or_default().push((index, kind));
            }
            self.pressure.outstanding.clear();
            self.pressure.outstanding.insert(task);
            self.trial = Some((task, lock));
            self.pressure.moves = true;
            self.pressure.next_trial = Some(Instant::now() + cooldown);
            Ok(())
        }

        async fn choose_with_budget(
            &mut self,
            task: usize,
            source: Backend,
        ) -> Result<(Backend, Option<OwnedSemaphorePermit>), JobError> {
            let run = self.automatic.as_ref().unwrap();
            if !run.dual {
                return Ok((source, None));
            }
            let gpu = self.runtime.metal.as_ref().ok_or(JobError::Stopped)?;
            let cpu = &self.runtime.cpu;
            let (target, free) = match source {
                Backend::Cpu => (Backend::Metal, cpu.free() > 0),
                Backend::Metal => (Backend::Cpu, gpu.has_free_slot()),
            };
            // Leave ordinary capacity acquisition to the executor on the hot path.
            let competing_job = self.runtime.activity.concurrent();
            // For a lone job, periodically probe a busy source. This catches
            // internal backlogs without installing a timer for every grant.
            if free
                || !self.pressure.health.probes()
                || self.trial.is_some()
                || (!competing_job && !task.is_multiple_of(16))
            {
                return Ok((source, None));
            }
            let original = async {
                match source {
                    Backend::Cpu => cpu.reserve().await,
                    Backend::Metal => gpu.reserve().await,
                }
            };
            tokio::pin!(original);
            let eligible = tokio::select! {
                biased;
                permit=&mut original => return Ok((source,Some(permit?))),
                count=self.ledger.await_candidates(task,source) => count?,
            };
            if eligible < MIN_READY {
                return Ok((source, Some(original.await?)));
            }
            let Ok(lock) = self.runtime.trials.lock.clone().try_acquire_owned() else {
                return Ok((source, Some(original.await?)));
            };
            let start = Instant::now();
            let probe_floor = floor(competing_job);
            let first_wait = probe_floor + Duration::from_nanos(adaptive::SAVINGS_MARGIN_NS);
            tokio::select! {biased; permit=&mut original=>return Ok((source,Some(permit?))), _=alarm(start+first_wait)=>{}}
            let free_fraction = match target {
                Backend::Cpu => 4 * cpu.free() / self.runtime.config.workers,
                Backend::Metal => 4 * usize::from(gpu.has_free_slot()),
            };
            let quote = self.trial_quote(task, source, start.elapsed(), free_fraction, 1)?;
            let budget = quote.budget;
            let delay = budget.saturating_add(Duration::from_nanos(adaptive::SAVINGS_MARGIN_NS));
            // One cancellable alarm per coordinator. Works with existing user runtimes
            // whose Tokio timer driver is disabled. Returning drops cancel and wakes the worker.
            let cooldown = self
                .pressure
                .next_trial
                .map_or(Duration::ZERO, |t| t.saturating_duration_since(start));
            let first = delay.max(cooldown);
            let mut slot = None;
            for attempt in 0..4 {
                let deadline = first.saturating_add(Duration::from_millis(2) * attempt);
                if start.elapsed() < deadline {
                    let Some(wake) = start.checked_add(deadline) else {
                        return Ok((source, Some(original.await?)));
                    };
                    tokio::select! {biased;permit=&mut original=>return Ok((source,Some(permit?))),_=alarm(wake)=>{}}
                }
                slot = match target {
                    Backend::Cpu => cpu.try_reserve_above(self.runtime.config.workers / 2),
                    Backend::Metal => gpu.try_reserve(),
                };
                if slot.is_some() {
                    break;
                }
            }
            if let Some(slot) = slot {
                let elapsed = start.elapsed();
                self.open_trial(task, source, eligible, elapsed, probe_floor, quote, lock)?;
                return Ok((target, Some(slot)));
            }
            drop(lock);
            Ok((source, Some(original.await?)))
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::coordinator::dispatch;
        #[test]
        fn repeated_reversals_back_off_until_pressure_membership_changes() {
            let mut s = Stability::default();
            let now = Instant::now();
            let ms = Duration::from_millis(2);
            assert_eq!(s.update(Placement::Cpu, 0, now, ms), ms);
            assert_eq!(s.update(Placement::Metal, 0, now + ms, ms), ms * 2);
            assert_eq!(s.update(Placement::Cpu, 0, now + ms * 3, ms), ms * 4);
            assert_eq!(s.update(Placement::Metal, 1, now + ms * 7, ms), ms);
        }
        #[tokio::test]
        async fn expired_trial_keeps_the_original_grant_and_accepts_one_late_commit() {
            let c = Coordinator::new(CpuConfig {
                workers: 2,
                ..Default::default()
            })
            .unwrap();
            let mut spec =
                AutoJob::vector("late", VectorOp::Add, vec![1.], vec![2.], None).canonical();
            let auto = c.runtime.select(&mut spec, Instant::now());
            let ComputeSpec::Vector(v) = &spec else {
                unreachable!()
            };
            let desc = dispatch::describe_vector(v, &c.runtime.config, false).unwrap();
            let mut ledger = Ledger::new(Plan::vector(v, &desc, None)).unwrap();
            let grant = ledger.grant(0).unwrap();
            let report = Report::seal(&grant, vec![3f32.to_bits() as i32], &c.runtime.signer);
            let bucket = ResponseBucket {
                source_wait: 1,
                target_free: 4,
                block_work: 0,
            };
            let book = response::model::Book::default();
            let prediction = book.predict(Placement::Metal, Expected::Committed, bucket);
            let win = ResponseWindow::new(prediction, Duration::ZERO, Duration::from_millis(1));
            let prior_wait_effect = book.effect(Placement::Metal, bucket);
            auto.moves.lock().unwrap().push(Reroute {
                response_revision: book.revision,
                batch_anchor: 0,
                candidate_stride: 1,
                proposed_count: 1,
                reserved_count: 1,
                withheld_reason: None,
                tail: None,
                finish_estimate: None,
                graph_finish_estimate: None,
                issued_mach_ns: 0,
                probe_floor: Duration::from_millis(1),
                prior_wait_effect,
                cooldown: Duration::ZERO,
                reversals: 0,
                task: 0,
                range: 0..1,
                from: Placement::Metal,
                to: Placement::Cpu,
                eligible: 10,
                observed_wait: Duration::from_millis(2),
                target_budget: Duration::from_millis(1),
                target_block_cost: None,
                issued: Duration::ZERO,
                accepted: None,
                committed: None,
                bucket,
                ack_window: win.clone(),
                source_window: win.clone(),
                source_probe: None,
                gpu_wait: None,
                commit_window: win,
                lock_release: None,
                interference_epoch: 0,
                external_cpu_at_issue: None,
                sequence: 0,
            });
            let (tx, rx) = mpsc::channel(2);
            let slot = c.runtime.trials.lock.clone().try_acquire_owned().unwrap();
            let until = Instant::now() + Duration::from_millis(2);
            let mut run = JobRun {
                controls: mpsc::channel(1).1,
                runtime: &c.runtime,
                spec: Arc::new(spec),
                ledger,
                send: tx,
                receive: rx,
                b: Default::default(),
                trace: None,
                automatic: Some(auto.clone()),
                pressure: Feedback {
                    counters: Default::default(),
                    health: Default::default(),
                    route_reason: None,
                    due: Default::default(),
                    book,
                    moves: true,
                    outstanding: Default::default(),
                    stability: Default::default(),
                    source_probe: None,
                    deadline: Some(until),
                    next_trial: None,
                },
                decisions: vec![],
                trial: Some((0, slot)),
            };
            run.observe_trial(0, false);
            assert!(run.receive_or_unlock().await.unwrap().is_none());
            assert!(run.trial.is_none());
            assert_eq!(run.ledger.committed_count(), 0);
            assert!(Arc::ptr_eq(&run.ledger.lookup(0).unwrap(), &grant));
            assert_eq!(
                auto.moves.lock().unwrap()[0].commit_window.status,
                crate::WindowStatus::UnknownAtDeadline
            );
            assert_eq!(
                run.accept("late".into(), report.clone()).await.unwrap(),
                Outcome::Committed
            );
            assert_eq!(
                run.accept("duplicate".into(), report).await.unwrap(),
                Outcome::AlreadyCommitted
            );
            let m = &auto.moves.lock().unwrap()[0];
            assert_eq!(m.lock_release.unwrap().0, LockRelease::TimedOut);
            assert!(m.committed.is_some() && m.accepted <= m.committed);
            assert_eq!(run.ledger.committed_count(), 1);
        }
    }
}
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(super) use live::{Feedback, alarm, floor, observed_alarm, other};

#[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod pressure_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires a physical Metal device for controlled resource pressure"]
    async fn physical_vector_pressure() {
        for op in [VectorOp::Add, VectorOp::Dot] {
            for source in [Placement::Cpu, Placement::Metal] {
                let c = Coordinator::with_metal(CpuConfig {
                    workers: 2,
                    ..Default::default()
                })
                .await
                .unwrap();
                let n = 1_048_579;
                let a: Arc<[f32]> = vec![2.; n].into();
                let b: Arc<[f32]> = vec![3.; n].into();
                let budget = (op == VectorOp::Dot).then_some(crate::DotPrecision {
                    output: crate::DotOutput::F64,
                    abs_tol: 0.,
                    rel_tol: 0.,
                });
                let job = |id| AutoJob::vector(id, op, a.clone(), b.clone(), budget);
                let target = if source == Placement::Cpu {
                    Placement::Metal
                } else {
                    Placement::Cpu
                };
                // Hold the destination during initial placement. On this single-thread
                // test executor the job driver cannot start before the next yield.
                let mut target_slots = Vec::new();
                if target == Placement::Metal {
                    target_slots.push(c.runtime.metal.as_ref().unwrap().reserve().await.unwrap());
                } else {
                    for _ in 0..2 {
                        target_slots.push(c.runtime.cpu.reserve().await.unwrap());
                    }
                }
                let h = c
                    .admit_inner(
                        job("pressure").canonical(),
                        Handle::current(),
                        Some(Instant::now()),
                    )
                    .unwrap();
                let mut slots = Vec::new();
                if source == Placement::Cpu {
                    for _ in 0..2 {
                        slots.push(c.runtime.cpu.reserve().await.unwrap());
                    }
                } else {
                    slots.push(c.runtime.metal.as_ref().unwrap().reserve().await.unwrap());
                }
                assert_eq!(h.plan().unwrap().selected.placement, source);
                drop(target_slots);
                tokio::time::timeout(Duration::from_secs(3), async {
                    while !h.reroutes().iter().any(|r| r.committed.is_some()) {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                })
                .await
                .expect("trial must commit while the source is still occupied");
                drop(slots);
                let ComputeResult::Vector(v) =
                    tokio::time::timeout(Duration::from_secs(4), h.wait())
                        .await
                        .unwrap()
                        .unwrap()
                else {
                    panic!("vector")
                };
                match &v.output {
                    crate::VectorOutput::Vector(v) => {
                        assert!(v.len() == n && v.iter().all(|&x| x == 5.))
                    }
                    crate::VectorOutput::Scalar64(x) => {
                        assert_eq!(x.to_bits(), ((6 * n) as f64).to_bits());
                        assert_eq!(v.dot_audit.as_ref().unwrap().absolute_error_estimate, 0.);
                        if source == Placement::Cpu {
                            assert!(h.lane_stats().unwrap()[0].short_cpu_promoted > 0);
                            assert!(v.commits.iter().any(|c| c.executor == "cpu0"));
                        }
                    }
                    _ => panic!("wrong output"),
                }
                let moves = h.reroutes();
                assert_eq!(
                    v.commits.len(),
                    n.div_ceil(h.plan().unwrap().selected.block_size)
                );
                for r in &moves {
                    let receipt = v.commits.iter().find(|x| x.task == r.task).unwrap();
                    assert_eq!(r.from, source);
                    assert_eq!(
                        receipt.executor,
                        if r.to == Placement::Cpu {
                            "cpu0"
                        } else {
                            "gpu0"
                        }
                    );
                    assert_eq!(receipt.rows, r.range);
                    assert!(r.eligible >= 10 && r.observed_wait >= r.target_budget);
                    assert!(
                        r.issued <= r.accepted.unwrap()
                            && r.accepted.unwrap() <= r.committed.unwrap()
                    );
                }
                println!(
                    "SCHEDULE_PROCESS {}",
                    crate::schedule_output::process(&h, &v.commits)
                );
                let first = &moves[0];
                assert!(first.target_block_cost.is_none());
                assert_eq!(first.target_budget, Duration::from_millis(1));
                for record in &v.commits {
                    let timing = record.execution.unwrap();
                    assert!(!timing.service.is_zero());
                    assert!(
                        timing
                            .compute
                            .is_none_or(|compute| compute <= timing.service)
                    );
                }
                for m in &moves {
                    assert!(m.lock_release.is_some());
                    assert!(
                        m.ack_window.observed == m.accepted
                            && m.commit_window.observed == m.committed
                    );
                    let probe=m.source_probe.as_ref().map(|p|serde_json::json!({"task":p.task,"wait_ns":p.wait.as_nanos() as u64,"delta_ns":p.difference_ns as i64}));
                    println!(
                        "AUTO_PRESSURE {}",
                        serde_json::json!({"op":format!("{op:?}"),"from":format!("{source:?}"),"to":format!("{:?}",m.to),"task":m.task,"rows":[m.range.start,m.range.end],
                        "eligible":m.eligible,"blocks":v.commits.len(),"moves":moves.len(),"issue_ns":m.issued.as_nanos() as u64,"accept_ns":m.accepted.unwrap().as_nanos() as u64,
                        "commit_ns":m.committed.unwrap().as_nanos() as u64,"source_probe":probe,"source_status":format!("{:?}",m.source_window.status),"ack_weight":m.ack_window.weight,"commit_weight":m.commit_window.weight,
                        "unlock":format!("{:?}",m.lock_release.unwrap().0),"wait_ns":m.observed_wait.as_nanos() as u64,"budget_ns":m.target_budget.as_nanos() as u64,"reversals":m.reversals})
                    );
                }
            }
        }
    }
}

impl JobRun<'_> {
    pub(in crate::coordinator) fn record_dispatch(&self, grant: &Grant) {
        let Some(run) = &self.automatic else {
            return;
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let (reason, phase, version) = (
            self.pressure.route_reason,
            self.pressure.health.phase,
            self.pressure.health.version,
        );
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        let (reason, phase, version) = (None, policy::PolicyPhase::Dynamic, 1);
        #[cfg(feature = "metal")]
        let free_metal = self
            .runtime
            .metal
            .as_ref()
            .is_some_and(|m| m.has_free_slot());
        #[cfg(not(feature = "metal"))]
        let free_metal = false;
        let preferred = self.ledger.preferred(grant.task);
        let reason = if grant.generation > 1 {
            "replacement_grant"
        } else if preferred != grant.backend {
            reason
                .filter(|r| *r == "tail_finish_gain")
                .unwrap_or("target_won_reservation")
        } else {
            reason.unwrap_or("admitted_on_preferred_device")
        };
        run.dispatches
            .lock()
            .unwrap()
            .push(policy::DispatchObservation {
                task: grant.task,
                range: grant.block.rows.clone(),
                device: grant.backend.block_device(),
                preferred: preferred.block_device(),
                generation: grant.generation,
                at: run.start.elapsed(),
                reason,
                free_cpu: self.runtime.cpu.free(),
                free_metal,
                committed_blocks: self.ledger.committed_count(),
                total_blocks: self.ledger.task_count(),
                completed_units: self.ledger.completed_units,
                total_units: match self.spec.as_ref() {
                    ComputeSpec::Matrix(m) => m.a.shape().0,
                    ComputeSpec::Vector(v) => v.a.len(),
                },
                policy_version: version,
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                response_revision: self.pressure.book.revision,
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
                response_revision: 0,
                phase,
            });
    }
}
