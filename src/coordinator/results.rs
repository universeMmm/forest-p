use std::sync::Arc;

use hmac::Mac;

use super::dispatch::{OutputLayout, Plan, RowBlock};
use crate::{ComputeResult, VectorOp, VectorResult};
use crate::{
    auth::{self, Hash, Identity, Signer},
    model::*,
};

pub(crate) struct Grant {
    pub ticket: Option<Arc<super::attempts::Ticket>>,
    pub execution: std::sync::OnceLock<crate::BlockExecution>,
    pub job: Arc<str>,
    pub backend: crate::executor::Backend,
    pub task: usize,
    pub generation: u64,
    pub executor: &'static str,
    pub block: RowBlock,
    pub operator: &'static str,
}

impl Grant {
    pub(crate) fn record_execution(
        &self,
        scope: crate::ExecutionScope,
        compute: Option<std::time::Duration>,
        service: std::time::Duration,
    ) {
        // Timing belongs to the locally issued attempt, independent of untrusted return bytes.
        let _ = self.execution.set(crate::BlockExecution {
            scope,
            compute: compute.filter(|d| !d.is_zero() && *d <= service),
            service,
        });
    }
}

#[derive(Clone)]
pub(crate) struct Report {
    pub task: usize,
    pub generation: u64,
    pub executor: &'static str,
    pub values: Vec<i32>,
    pub digest: Hash,
    pub tag: Hash,
}

impl Report {
    fn mac(&self, grant: &Grant, signer: &Signer) -> hmac::Hmac<sha2::Sha256> {
        signer.message(
            Identity {
                job: &grant.job,
                task: &format!("T{}", self.task),
                generation: self.generation,
                executor: self.executor,
                operator: grant.operator,
            },
            &grant.block.inputs,
            &self.digest,
        )
    }

    pub(crate) fn seal(grant: &Grant, values: Vec<i32>, signer: &Signer) -> Self {
        let digest = auth::words(&values);
        let mut report = Self {
            task: grant.task,
            generation: grant.generation,
            executor: grant.executor,
            values,
            digest,
            tag: [0; 32],
        };
        report.tag = report.mac(grant, signer).finalize().into_bytes().into();
        report
    }
}

pub(super) struct Verified {
    grant: Arc<Grant>,
    report: Report,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
impl Verified {
    pub(super) fn execution_sample(
        &self,
    ) -> Option<(u64, crate::BlockDevice, usize, crate::BlockExecution)> {
        Some((
            self.grant.generation,
            self.grant.backend.block_device(),
            self.grant.block.rows.len(),
            *self.grant.execution.get()?,
        ))
    }
    pub(super) fn generation(&self) -> u64 {
        self.grant.generation
    }
    pub(super) fn task(&self) -> usize {
        self.grant.task
    }
}

pub(super) fn verify(
    grant: Arc<Grant>,
    report: Report,
    signer: &Signer,
) -> Result<Verified, JobError> {
    let invalid = |reason| JobError::InvalidResult {
        task: report.task,
        reason,
    };
    if report.task != grant.task
        || report.generation != grant.generation
        || report.executor != grant.executor
    {
        return Err(invalid("attempt or executor does not match grant"));
    }
    if report.values.len() != grant.block.output_len || auth::words(&report.values) != report.digest
    {
        return Err(invalid("output length or SHA-256 mismatch"));
    }
    report
        .mac(&grant, signer)
        .verify_slice(&report.tag)
        .map_err(|_| invalid("HMAC mismatch"))?;
    Ok(Verified { grant, report })
}

#[derive(Clone)]
enum State {
    Ready,
    Issued {
        grant: Arc<Grant>,
        committed: Option<usize>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Committed,
    AlreadyCommitted,
    StaleAttempt,
}

pub(super) struct Ledger {
    pub(super) monitor: Option<super::block_time::Monitor>,
    retired: std::collections::HashMap<(usize, u64), Arc<Grant>>,
    dual: bool,
    plan: Plan,
    states: Vec<State>,
    entries: Vec<CommitRecord>,
    pub completed_units: usize,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub in_flight: [usize; 2],
    output: Vec<i32>,
}

impl Ledger {
    pub fn new(plan: Plan) -> Result<Self, JobError> {
        let mut output = Vec::new();
        if plan.blocks.len() != 1 {
            let words = plan.output.storage_words();
            output
                .try_reserve_exact(words)
                .map_err(|_| JobError::Allocation)?;
            output.resize(words, 0);
        }
        Ok(Self {
            monitor: None,
            retired: Default::default(),
            dual: false,
            states: vec![State::Ready; plan.blocks.len()],
            output,
            completed_units: 0,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            in_flight: [0; 2],
            entries: Vec::new(),
            plan,
        })
    }
    pub async fn await_block(&mut self, task: usize) -> Result<(), JobError> {
        while self
            .plan
            .blocks
            .get(task)
            .ok_or(JobError::Incomplete)?
            .is_none()
        {
            let batch = self
                .plan
                .incoming
                .as_mut()
                .ok_or(JobError::Incomplete)?
                .recv()
                .await
                .ok_or(JobError::Incomplete)?;
            self.store_batch(batch)?;
        }
        Ok(())
    }
    fn store_batch(&mut self, batch: super::dispatch::BlockBatch) -> Result<(), JobError> {
        for (id, block) in batch {
            let dst = self.plan.blocks.get_mut(id).ok_or(JobError::Incomplete)?;
            if dst.is_some() {
                return Err(JobError::Incomplete);
            }
            *dst = Some(block);
        }
        Ok(())
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn collect_available(&mut self) -> Result<(), JobError> {
        while let Some(batch) = self
            .plan
            .incoming
            .as_mut()
            .and_then(|rx| rx.try_recv().ok())
        {
            self.store_batch(batch)?;
        }
        Ok(())
    }

    pub fn allow_alternate(&mut self, dual: bool) {
        self.dual = dual;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub async fn await_candidates(
        &mut self,
        from: usize,
        backend: crate::executor::Backend,
    ) -> Result<usize, JobError> {
        self.collect_available()?;
        let mut eligible = self.eligible(from, backend);
        while eligible < super::automatic::MIN_READY
            && self.task_count() - from >= super::automatic::MIN_READY
        {
            let Some(rx) = self.plan.incoming.as_mut() else {
                break;
            };
            let Some(batch) = rx.recv().await else { break };
            self.store_batch(batch)?;
            eligible = self.eligible(from, backend);
        }
        Ok(eligible)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub async fn await_probe_prefix(
        &mut self,
        task: usize,
        stride: usize,
        end: usize,
    ) -> Result<usize, JobError> {
        self.collect_available()?;
        let remaining = (end - task).div_ceil(stride);
        let mut ready = self.ready_prefix(task, stride, end);
        while remaining >= super::automatic::MIN_READY && ready < super::automatic::MIN_READY {
            let Some(rx) = self.plan.incoming.as_mut() else {
                break;
            };
            let Some(batch) = rx.recv().await else {
                break;
            };
            self.store_batch(batch)?;
            ready = self.ready_prefix(task, stride, end);
        }
        Ok(ready)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn ready_prefix(&self, task: usize, stride: usize, end: usize) -> usize {
        // Non-streamed lanes own the entire untouched suffix. A streaming lane only owns published input hashes.
        if self.plan.incoming.is_none() {
            return end.saturating_sub(task).div_ceil(stride);
        }
        (task..end)
            .step_by(stride)
            .take_while(|&t| self.ready_route(t).is_ok())
            .count()
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn eligible(&self, from: usize, backend: crate::executor::Backend) -> usize {
        (from..self.task_count())
            .filter(|&t| self.ready_route(t) == Ok(backend))
            .count()
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn outstanding(&self) -> std::collections::HashSet<(usize, u64)> {
        let retired = self
            .retired
            .values()
            .filter(|g| g.ticket.as_ref().is_some_and(|t| !t.is_released()))
            .map(|g| (g.task, g.generation));
        self.states
            .iter()
            .filter_map(|s| match s {
                State::Issued {
                    grant,
                    committed: None,
                } => Some((grant.task, grant.generation)),
                _ => None,
            })
            .chain(retired)
            .collect()
    }
    pub fn preferred(&self, t: usize) -> crate::executor::Backend {
        self.plan.routes.for_task(t)
    }

    pub fn task_count(&self) -> usize {
        self.plan.blocks.len()
    }
    #[cfg(test)]
    pub fn grant(&mut self, task: usize) -> Result<Arc<Grant>, JobError> {
        self.grant_on(task, self.ready_route(task)?)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn rows(&self, task: usize) -> Result<std::ops::Range<usize>, JobError> {
        Ok(self
            .plan
            .blocks
            .get(task)
            .and_then(Option::as_ref)
            .ok_or(JobError::Incomplete)?
            .rows
            .clone())
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub fn mixed(&self) -> bool {
        self.plan.routes.for_task(0) != self.plan.routes.for_task(1)
    }
    pub fn ready_route(&self, task: usize) -> Result<crate::executor::Backend, JobError> {
        if !matches!(self.states.get(task), Some(State::Ready))
            || !matches!(self.plan.blocks.get(task), Some(Some(_)))
        {
            return Err(JobError::InvalidResult {
                task,
                reason: "task already dispatched or unknown",
            });
        }
        Ok(self.plan.routes.for_task(task))
    }
    pub fn grant_on(
        &mut self,
        task: usize,
        backend: crate::executor::Backend,
    ) -> Result<Arc<Grant>, JobError> {
        self.ready_route(task)?;
        self.issue(task, backend, 1)
    }
    fn issue(
        &mut self,
        task: usize,
        backend: crate::executor::Backend,
        generation: u64,
    ) -> Result<Arc<Grant>, JobError> {
        if !self.dual
            && backend != self.plan.routes.for_task(0)
            && backend != self.plan.routes.for_task(1)
        {
            return Err(JobError::InvalidResult {
                task,
                reason: "incompatible executor",
            });
        }
        let grant = Arc::new(Grant {
            ticket: self.monitor.as_ref().map(|m| {
                m.attempts.issue(
                    task,
                    generation,
                    backend.block_device(),
                    self.plan.blocks[task].as_ref().unwrap().rows.clone(),
                )
            }),
            execution: Default::default(),
            job: self.plan.job.clone(),
            backend,
            operator: self.plan.output.operator(),
            task,
            generation,
            executor: backend.identity().0,
            block: self.plan.blocks[task].clone().ok_or(JobError::Incomplete)?,
        });
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        {
            self.in_flight[usize::from(backend == crate::executor::Backend::Metal)] += 1;
        }
        self.states[task] = State::Issued {
            grant: grant.clone(),
            committed: None,
        };
        Ok(grant)
    }

    pub fn take_retired(&mut self) -> std::collections::HashMap<(usize, u64), Arc<Grant>> {
        std::mem::take(&mut self.retired)
    }
    pub fn retired_attempt(&self, task: usize, generation: u64) -> Option<&Arc<Grant>> {
        self.retired.get(&(task, generation))
    }
    /// Compare-and-swap the commit right, preserving the signed identity of the retired attempt.
    pub fn replace(
        &mut self,
        task: usize,
        expected: u64,
        backend: crate::executor::Backend,
    ) -> Result<Arc<Grant>, JobError> {
        let Some(State::Issued {
            grant,
            committed: None,
        }) = self.states.get(task)
        else {
            return Err(JobError::InvalidResult {
                task,
                reason: "no outstanding grant",
            });
        };
        if grant.generation != expected {
            return Err(JobError::InvalidResult {
                task,
                reason: "replacement generation mismatch",
            });
        }
        let old = grant.clone();
        let next = expected.checked_add(1).ok_or(JobError::Incomplete)?;
        let grant = self.issue(task, backend, next)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        {
            self.in_flight[usize::from(old.backend == crate::executor::Backend::Metal)] -= 1;
        }
        if let Some(t) = &old.ticket {
            t.revoke();
        }
        self.retired.insert((task, expected), old);
        Ok(grant)
    }

    pub fn report_grant(&self, report: &Report) -> Result<Arc<Grant>, JobError> {
        if let Some(old) = self.retired.get(&(report.task, report.generation)) {
            return Ok(old.clone());
        }
        self.lookup(report.task)
    }

    pub fn committed_count(&self) -> usize {
        self.entries.len()
    }

    pub fn lookup(&self, task: usize) -> Result<Arc<Grant>, JobError> {
        match self.states.get(task) {
            Some(State::Issued { grant, .. }) => Ok(grant.clone()),
            _ => Err(JobError::InvalidResult {
                task,
                reason: "no issued attempt for task",
            }),
        }
    }

    pub fn commit(
        &mut self,
        verified: Verified,
        source_event: String,
    ) -> Result<Outcome, JobError> {
        let Verified { grant, report } = verified;
        let task = report.task;
        let Some(State::Issued {
            grant: current,
            committed,
        }) = self.states.get_mut(task)
        else {
            return Err(JobError::InvalidResult {
                task,
                reason: "attempt not authorized",
            });
        };
        if !Arc::ptr_eq(&grant, current) {
            if self
                .retired
                .get(&(task, grant.generation))
                .is_some_and(|old| Arc::ptr_eq(old, &grant))
            {
                if let Some(t) = &grant.ticket {
                    t.late(crate::LateVerdict::VerifiedStale);
                }
                return Ok(Outcome::StaleAttempt);
            }
            return Err(JobError::InvalidResult {
                task,
                reason: "grant changed before commit",
            });
        }
        if let Some(index) = *committed {
            return if self.entries[index].output_sha256 == report.digest {
                Ok(Outcome::AlreadyCommitted)
            } else {
                Err(JobError::Conflict(task))
            };
        }
        let range = match self.plan.output {
            OutputLayout::Matrix(_, cols) => {
                grant.block.rows.start * cols..grant.block.rows.end * cols
            }
            OutputLayout::Vector(VectorOp::Add | VectorOp::Registered(_), _) => {
                grant.block.rows.clone()
            }
            OutputLayout::Vector(VectorOp::Dot, _) => task..task + 1,
        };
        if matches!(
            self.plan.output,
            OutputLayout::Vector(VectorOp::Add | VectorOp::Registered(_), _)
        ) && report
            .values
            .iter()
            .any(|v| !f32::from_bits(*v as u32).is_finite())
        {
            return Err(JobError::NonFiniteOutput);
        }
        if self.plan.blocks.len() == 1 {
            if range != (0..self.plan.output.storage_words()) || range.len() != report.values.len()
            {
                return Err(JobError::Incomplete);
            }
            self.output = report.values;
        } else {
            self.output[range].copy_from_slice(&report.values);
        }
        *committed = Some(self.entries.len());
        let entry = CommitRecord {
            execution: grant.execution.get().copied(),
            sequence: self.entries.len() + 1,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            committed_ns: crate::timing::now_ns(),
            task,
            generation: grant.generation,
            executor: report.executor,
            implementation: match (self.plan.output, grant.backend) {
                (OutputLayout::Vector(VectorOp::Registered(name), _), _) => name,
                (OutputLayout::Matrix(..), backend) => backend.identity().1,
                (OutputLayout::Vector(VectorOp::Add, _), crate::executor::Backend::Cpu) => {
                    "cpu.vector_add_f32.v1"
                }
                (OutputLayout::Vector(VectorOp::Dot, _), crate::executor::Backend::Cpu) => {
                    "cpu.vector_dot_f32.v1"
                }
                #[cfg(feature = "metal")]
                (OutputLayout::Vector(VectorOp::Add, _), crate::executor::Backend::Metal) => {
                    "metal.vector_add_f32.v1"
                }
                #[cfg(feature = "metal")]
                (OutputLayout::Vector(VectorOp::Dot, _), crate::executor::Backend::Metal) => {
                    "metal.vector_dot_f32.v2"
                }
            },
            rows: grant.block.rows.clone(),
            source_event,
            input_sha256: grant.block.inputs,
            output_sha256: report.digest,
        };
        if let Some(monitor) = &self.monitor {
            monitor.committed(grant.backend.block_device(), &entry);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        {
            self.in_flight[usize::from(grant.backend == crate::executor::Backend::Metal)] -= 1;
        }
        if let Some(t) = &grant.ticket {
            t.commit();
        }
        self.completed_units += entry.rows.len();
        self.entries.push(entry);
        Ok(Outcome::Committed)
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn entries(&self) -> &[CommitRecord] {
        &self.entries
    }

    pub fn finish(self) -> Result<ComputeResult, JobError> {
        if self.entries.len() != self.task_count() {
            return Err(JobError::Incomplete);
        }
        let (rows, cols) = match self.plan.output {
            OutputLayout::Matrix(m, n) => (m, n),
            OutputLayout::Vector(op, _) => {
                let (output, dot_audit) = match op {
                    VectorOp::Add | VectorOp::Registered(_) => (
                        crate::VectorOutput::Vector(
                            self.output
                                .into_iter()
                                .map(|word| f32::from_bits(word as u32))
                                .collect(),
                        ),
                        None,
                    ),
                    VectorOp::Dot => {
                        let (value, audit) = self
                            .plan
                            .dot_check
                            .ok_or(JobError::Incomplete)?
                            .finish(self.output, self.plan.pending_exact)?;
                        (value, Some(audit))
                    }
                };
                return Ok(ComputeResult::Vector(Arc::new(VectorResult {
                    job_id: self.plan.job.to_string(),
                    output,
                    dot_audit,
                    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                    timeline: None,
                    commits: self.entries,
                })));
            }
        };
        let matrix = Matrix::new(rows, cols, self.output).map_err(|_| JobError::Incomplete)?;
        Ok(ComputeResult::Matrix(Arc::new(JobResult {
            job_id: self.plan.job.to_string(),
            matrix,
            commits: self.entries,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            timeline: None,
        })))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::dispatch;
    use serde_json::Value;

    fn setup() -> (Ledger, Signer) {
        let a = Matrix::new(5, 3, vec![1, 2, 3, -1, 0, 2, 0, 1, -1, 2, -2, 1, 1, 0, 0]).unwrap();
        let b = Matrix::new(3, 2, vec![1, 2, 0, -1, 2, 1]).unwrap();
        let s = JobSpec::matmul("J-matmul-5x3x2", a, b, 2);
        let desc = dispatch::describe(&s, &CpuConfig::default(), false).unwrap();
        let plan = Plan::expand(&s, &desc).unwrap();
        (Ledger::new(plan).unwrap(), Signer::new(&[0x0b; 20]))
    }

    #[test]
    fn one_verified_block_supplies_the_final_matrix_buffer() {
        let spec = JobSpec::matmul(
            "single-block",
            Matrix::new(2, 1, vec![1, 2]).unwrap(),
            Matrix::new(1, 2, vec![3, 4]).unwrap(),
            2,
        );
        let desc = dispatch::describe(&spec, &CpuConfig::default(), false).unwrap();
        let mut ledger = Ledger::new(Plan::expand(&spec, &desc).unwrap()).unwrap();
        let grant = ledger.grant(0).unwrap();
        let signer = Signer::new(&[0x0b; 20]);
        let report = Report::seal(&grant, vec![3, 4, 6, 8], &signer);
        let buffer = report.values.as_ptr();
        let verified = verify(grant, report, &signer).unwrap();
        assert_eq!(
            ledger.commit(verified, "return-T0-g1".into()).unwrap(),
            Outcome::Committed
        );
        let ComputeResult::Matrix(result) = ledger.finish().unwrap() else {
            panic!("expected matrix output")
        };
        assert_eq!(result.matrix.values(), [3, 4, 6, 8]);
        assert_eq!(result.matrix.values().as_ptr(), buffer);
    }

    #[test]
    fn block_history_publishes_only_first_verified_attempt() {
        use crate::{BlockDevice, ExecutionScope};
        use std::time::Duration;
        let spec = JobSpec::matmul(
            "monitor",
            Matrix::new(6, 1, vec![1; 6]).unwrap(),
            Matrix::new(1, 1, vec![2]).unwrap(),
            2,
        );
        let desc = dispatch::describe(&spec, &CpuConfig::default(), false).unwrap();
        let mut ledger = Ledger::new(Plan::expand(&spec, &desc).unwrap()).unwrap();
        let mut other = spec.clone();
        other.job_id = "concurrent".into();
        let description = dispatch::describe(&other, &CpuConfig::default(), false).unwrap();
        let mut concurrent = Ledger::new(Plan::expand(&other, &description).unwrap()).unwrap();
        let other = super::super::block_time::Monitor::new(&other.into());
        concurrent.monitor = Some(other.clone());
        let monitor = super::super::block_time::Monitor::new(&spec.into());
        let mut live = monitor.subscribe();
        ledger.monitor = Some(monitor.clone());
        let signer = Signer::new(&[7; 32]);
        for task in [1, 2, 0] {
            let grant = ledger.grant(task).unwrap();
            grant.record_execution(
                ExecutionScope::Block,
                Some(Duration::from_micros(4)),
                Duration::from_micros(7),
            );
            let report = Report::seal(&grant, vec![2; 2], &signer);
            let mut bad = report.clone();
            bad.tag[0] ^= 1;
            assert!(verify(grant.clone(), bad, &signer).is_err());
            assert!(live.try_recv().is_err());
            let commit = |r| verify(grant.clone(), r, &signer).unwrap();
            assert_eq!(
                ledger
                    .commit(commit(report.clone()), "first".into())
                    .unwrap(),
                Outcome::Committed
            );
            let seen = live.try_recv().unwrap();
            assert_eq!(
                (seen.task, seen.generation, seen.device),
                (task, grant.generation, BlockDevice::Cpu)
            );
            assert_eq!(seen.execution.compute, Some(Duration::from_micros(4)));
            assert_eq!(
                ledger.commit(commit(report), "duplicate".into()).unwrap(),
                Outcome::AlreadyCommitted
            );
            assert!(live.try_recv().is_err());
        }
        assert_eq!(monitor.estimate(BlockDevice::Cpu, 2).unwrap().samples, 3);
        assert!(other.estimate(BlockDevice::Cpu, 2).is_none());
        for task in 0..3 {
            let grant = concurrent.grant(task).unwrap();
            grant.record_execution(ExecutionScope::Block, None, Duration::from_micros(19));
            let receipt = verify(
                grant.clone(),
                Report::seal(&grant, vec![2; 2], &signer),
                &signer,
            )
            .unwrap();
            assert_eq!(
                concurrent.commit(receipt, "concurrent".into()).unwrap(),
                Outcome::Committed
            );
        }
        assert_eq!(
            monitor.estimate(BlockDevice::Cpu, 2).unwrap().service_p75,
            Duration::from_micros(7)
        );
        monitor.close();
        assert!(monitor.estimate(BlockDevice::Cpu, 2).is_none());
        assert_eq!(
            other.estimate(BlockDevice::Cpu, 2).unwrap().service_p75,
            Duration::from_micros(19)
        );
    }

    #[tokio::test]
    async fn streamed_grants_require_both_digests_and_handle_a_closed_producer() {
        use crate::executor::Backend;
        use crate::{VectorOp, VectorSpec};
        let len = 262_147;
        let spec = VectorSpec::new(
            "stream-ledger",
            VectorOp::Dot,
            vec![2.; len],
            vec![3.; len],
            16_384,
        );
        let desc = dispatch::describe_vector(&spec, &CpuConfig::default(), false).unwrap();
        let setup = || {
            let (plan, producer) = Plan::vector_admission(&spec, &desc, None, Some(1));
            (Ledger::new(plan).unwrap(), producer.unwrap())
        };
        let (mut abandoned, producer) = setup();
        drop(producer);
        assert!(matches!(
            abandoned.await_block(0).await,
            Err(JobError::Incomplete)
        ));
        assert_eq!(abandoned.committed_count(), 0);

        let (mut ledger, producer) = setup();
        assert!(ledger.grant_on(0, Backend::Cpu).is_err());
        producer.finish();
        for id in (0..ledger.task_count()).rev() {
            ledger.await_block(id).await.unwrap();
            let grant = ledger.grant_on(id, Backend::Cpu).unwrap();
            let range = id * spec.chunk_len..((id + 1) * spec.chunk_len).min(len);
            assert_eq!(grant.block.rows, range);
            assert_eq!(
                grant.block.inputs,
                [
                    auth::floats(&spec.a[range.clone()]),
                    auth::floats(&spec.b[range])
                ]
            );
            assert!(ledger.grant_on(id, Backend::Cpu).is_err());
        }
        assert_eq!(ledger.committed_count(), 0);
    }
    #[cfg(feature = "metal")]
    #[test]
    fn a_route_change_requires_a_compatible_unissued_block() {
        use crate::executor::Backend;
        let (mut cpu_only, _) = setup();
        assert!(cpu_only.grant_on(1, Backend::Metal).is_err());
        assert_eq!(cpu_only.ready_route(1).unwrap(), Backend::Cpu);
        let a = Matrix::new(2, 1, vec![1, 1]).unwrap();
        let b = Matrix::new(1, 1, vec![1]).unwrap();
        let mut spec = JobSpec::matmul("mixed", a, b, 1);
        spec.implementations.push(METAL_ROWS.into());
        let desc = dispatch::describe(&spec, &CpuConfig::default(), true).unwrap();
        let mut ledger = Ledger::new(Plan::expand(&spec, &desc).unwrap()).unwrap();
        assert_eq!(ledger.ready_route(1).unwrap(), Backend::Metal);
        let cpu = ledger.grant_on(1, Backend::Cpu).unwrap();
        assert_eq!(cpu.generation, 1);
        assert!(ledger.grant_on(1, Backend::Metal).is_err());
        assert!(Arc::ptr_eq(&cpu, &ledger.lookup(1).unwrap()));
    }
    #[test]
    fn dot_partials_are_authenticated_and_joined_in_chunk_order() {
        use crate::{VectorOutput, VectorSpec};
        let spec = VectorSpec::new(
            "ordered-dot",
            VectorOp::Dot,
            vec![1e20, -1e20, 1.],
            vec![1.; 3],
            1,
        );
        let description = dispatch::describe_vector(&spec, &CpuConfig::default(), false).unwrap();
        let mut ledger = Ledger::new(Plan::vector(&spec, &description, None)).unwrap();
        let mut add = spec.clone();
        add.op = VectorOp::Add;
        let add_description =
            dispatch::describe_vector(&add, &CpuConfig::default(), false).unwrap();
        let add_grant = Ledger::new(Plan::vector(&add, &add_description, None))
            .unwrap()
            .grant(0)
            .unwrap();
        let signer = Signer::new(&[15; 32]);
        let grants: Vec<_> = (0..3).map(|i| ledger.grant(i).unwrap()).collect();
        let swapped = Report::seal(&add_grant, vec![spec.a[0].to_bits() as i32], &signer);
        assert!(matches!(
            verify(grants[0].clone(), swapped, &signer),
            Err(JobError::InvalidResult {
                reason: "HMAC mismatch",
                ..
            })
        ));
        for (step, task) in [0, 2, 2, 1].into_iter().enumerate() {
            let grant = &grants[task];
            let partial = Report::seal(grant, vec![spec.a[task].to_bits() as i32], &signer);
            let verified = verify(grant.clone(), partial, &signer).unwrap();
            let outcome = ledger.commit(verified, format!("step-{step}")).unwrap();
            assert_eq!(
                outcome,
                if step == 2 {
                    Outcome::AlreadyCommitted
                } else {
                    Outcome::Committed
                }
            );
        }
        let ComputeResult::Vector(result) = ledger.finish().unwrap() else {
            panic!("expected vector job")
        };
        assert_eq!(result.commits.len(), 3);
        assert!(matches!(result.output, VectorOutput::Scalar(1.0)));
    }

    fn hex(hash: &Hash) -> String {
        hash.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn out_of_order_and_duplicate_commits_place_the_correct_rows() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../docs/fixtures/phase1-matmul-i32-rows-e2e.json"
        ))
        .unwrap();
        let (mut ledger, signer) = setup();
        let grants: Vec<_> = (0..3).map(|i| ledger.grant(i).unwrap()).collect();
        for (task, values, expected, count) in [
            (1, vec![-2, -2, 4, 7], Outcome::Committed, 1),
            (1, vec![-2, -2, 4, 7], Outcome::AlreadyCommitted, 1),
            (2, vec![1, 2], Outcome::Committed, 2),
            (0, vec![7, 3, 3, 0], Outcome::Committed, 3),
        ] {
            let g = &grants[task];
            let r = Report::seal(g, values, &signer);
            let raw = &fixture["reports"][format!("R{task}")];
            assert_eq!(hex(&r.digest), raw["output_sha256"]);
            if r.executor == raw["executor_id"] {
                assert_eq!(hex(&r.tag), raw["hmac_sha256"]);
            }
            let verified = verify(g.clone(), r, &signer).unwrap();
            assert_eq!(
                ledger.commit(verified, format!("return-{task}")).unwrap(),
                expected
            );
            assert_eq!(ledger.entries.len(), count);
        }
        let ComputeResult::Matrix(result) = ledger.finish().unwrap() else {
            panic!("expected matrix")
        };
        assert_eq!(result.matrix.values(), [7, 3, 3, 0, -2, -2, 4, 7, 1, 2]);
    }

    #[test]
    fn replacement_fences_verified_and_late_reports_on_both_sides_of_commit() {
        for late_first in [true, false] {
            let (mut ledger, signer) = setup();
            let old = ledger.grant(2).unwrap();
            let report = Report::seal(&old, vec![11, 12], &signer);
            let preverified = verify(old.clone(), report.clone(), &signer).unwrap();
            let new = ledger.replace(2, 1, old.backend).unwrap();
            assert_eq!(new.generation, 2);
            assert!(ledger.replace(2, 1, old.backend).is_err());
            assert_eq!(
                ledger
                    .commit(preverified, "verified-before-revoke".into())
                    .unwrap(),
                Outcome::StaleAttempt
            );
            let late = verify(ledger.report_grant(&report).unwrap(), report, &signer).unwrap();
            let valid = verify(
                new.clone(),
                Report::seal(&new, vec![1, 2], &signer),
                &signer,
            )
            .unwrap();
            let mut events = vec![(late, Outcome::StaleAttempt), (valid, Outcome::Committed)];
            if !late_first {
                events.reverse();
            }
            for (event, outcome) in events {
                assert_eq!(ledger.commit(event, "return".into()).unwrap(), outcome);
            }
            assert_eq!(ledger.committed_count(), 1);
            assert_eq!(&ledger.output[8..10], &[1, 2]);
            assert!(ledger.replace(2, 2, old.backend).is_err());
        }
    }
    #[test]
    fn rejects_corruption_forged_identity_and_conflicting_authenticated_output() {
        let (mut ledger, signer) = setup();
        let g = ledger.grant(2).unwrap();
        let other = ledger.grant(0).unwrap();
        let report = || Report::seal(&g, vec![1, 2], &signer);
        let mut changed = report();
        changed.values[1] = 8;
        assert!(verify(g.clone(), changed, &signer).is_err());
        let mut forged = report();
        forged.values[1] = 8;
        forged.digest = auth::words(&forged.values);
        assert!(verify(g.clone(), forged, &signer).is_err());
        let mut changed = report();
        changed.generation = 2;
        assert!(verify(g.clone(), changed, &signer).is_err());
        let mut changed = report();
        changed.executor = "gpu0";
        assert!(verify(g.clone(), changed, &signer).is_err());
        assert!(verify(other, report(), &signer).is_err());
        assert!(verify(g.clone(), Report::seal(&g, vec![1], &signer), &signer).is_err());
        assert!(ledger.entries.is_empty());
        ledger
            .commit(
                verify(g.clone(), report(), &signer).unwrap(),
                "original".into(),
            )
            .unwrap();
        let conflicting = Report::seal(&g, vec![1, 7], &signer);
        assert_eq!(
            ledger.commit(verify(g, conflicting, &signer).unwrap(), "conflict".into()),
            Err(JobError::Conflict(2))
        );
        assert_eq!(ledger.output[8..10], [1, 2]);
        assert!(matches!(ledger.finish(), Err(JobError::Incomplete)));
    }
}
