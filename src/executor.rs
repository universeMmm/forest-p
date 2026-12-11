use crate::{
    auth::Signer,
    coordinator::{Grant, Report},
    model::*,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};
use tokio::sync::{Semaphore, mpsc::Sender};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Cpu,
    #[cfg(feature = "metal")]
    Metal,
}

impl Backend {
    pub(crate) fn block_device(self) -> crate::BlockDevice {
        match self {
            Self::Cpu => crate::BlockDevice::Cpu,
            #[cfg(feature = "metal")]
            Self::Metal => crate::BlockDevice::Metal,
        }
    }

    pub fn identity(self) -> (&'static str, &'static str) {
        match self {
            Self::Cpu => (CPU_ID, CPU_ROWS),
            #[cfg(feature = "metal")]
            Self::Metal => ("gpu0", METAL_ROWS),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Routes {
    primary: Backend,
    alternate: Backend,
}

impl Routes {
    pub(crate) fn vector(
        placement: crate::Placement,
        metal_available: bool,
    ) -> Result<Self, SubmitError> {
        use crate::Placement;
        #[cfg(not(feature = "metal"))]
        let _ = metal_available;
        let (primary, alternate) = match placement {
            Placement::Cpu => (Backend::Cpu, Backend::Cpu),
            #[cfg(feature = "metal")]
            Placement::Metal if metal_available => (Backend::Metal, Backend::Metal),
            #[cfg(feature = "metal")]
            Placement::Mixed if metal_available => (Backend::Cpu, Backend::Metal),
            _ => return Err(SubmitError::UnsupportedOperator),
        };
        Ok(Self { primary, alternate })
    }

    pub fn resolve(spec: &JobSpec, metal_available: bool) -> Result<Self, SubmitError> {
        if spec.operator != MATMUL_ROWS {
            return Err(SubmitError::UnsupportedOperator);
        }
        let cpu = spec.implementations.iter().any(|id| id == CPU_ROWS);
        #[cfg(feature = "metal")]
        if metal_available && spec.implementations.iter().any(|id| id == METAL_ROWS) {
            return Ok(Self {
                primary: if cpu { Backend::Cpu } else { Backend::Metal },
                alternate: Backend::Metal,
            });
        }
        #[cfg(not(feature = "metal"))]
        let _ = metal_available;
        if cpu {
            Ok(Self {
                primary: Backend::Cpu,
                alternate: Backend::Cpu,
            })
        } else {
            Err(SubmitError::UnsupportedOperator)
        }
    }
    pub fn for_task(self, task: usize) -> Backend {
        if task.is_multiple_of(2) {
            self.primary
        } else {
            self.alternate
        }
    }
}

fn multiply_rows(spec: &JobSpec, grant: &Grant, values: &mut [i32]) {
    let k = spec.a.shape().1;
    let n = spec.b.shape().1;
    let rows = &grant.block.rows;
    let mut a_pairs = spec.a.values()[rows.start * k..rows.end * k].chunks_exact(2 * k);
    let mut output_pairs = values.chunks_exact_mut(2 * n);
    let b_rows = spec.b.values().chunks_exact(n);

    // Use each right-hand coefficient for two output rows in the same pass.
    for (a, output) in a_pairs.by_ref().zip(output_pairs.by_ref()) {
        let (first_a, second_a) = a.split_at(k);
        let (first_out, second_out) = output.split_at_mut(n);
        let factors = first_a.iter().zip(second_a);
        for ((&first_factor, &second_factor), b) in factors.zip(b_rows.clone()) {
            let outputs = first_out.iter_mut().zip(second_out.iter_mut());
            for ((first, second), &coefficient) in outputs.zip(b) {
                *first += first_factor * coefficient;
                *second += second_factor * coefficient;
            }
        }
    }

    let remaining_output = output_pairs.into_remainder();
    for (&factor, b) in a_pairs.remainder().iter().zip(b_rows) {
        for (value, &coefficient) in remaining_output.iter_mut().zip(b) {
            *value += factor * coefficient;
        }
    }
}

pub(crate) struct CpuExecutor {
    #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) start_delay: std::sync::Mutex<Option<(usize, std::time::Duration)>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) demand: crate::coordinator::adaptive::Demand,
    pool: ThreadPool,
    slots: Arc<Semaphore>,
}

impl CpuExecutor {
    pub fn new(workers: usize) -> Result<Self, SubmitError> {
        if workers == 0 || workers > Semaphore::MAX_PERMITS {
            return Err(SubmitError::Initialization("invalid worker count".into()));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("forest-p-cpu-{i}"))
            .build()
            .map_err(|err| SubmitError::Initialization(err.to_string()))?;
        Ok(Self {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            demand: Default::default(),
            #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            start_delay: Default::default(),
            pool,
            slots: Arc::new(Semaphore::new(workers)),
        })
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) async fn reserve(&self) -> Result<tokio::sync::OwnedSemaphorePermit, JobError> {
        self.slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| JobError::Stopped)
    }
    pub(crate) fn free(&self) -> usize {
        self.slots.available_permits()
    }
    pub(crate) fn try_reserve_above(
        &self,
        protected: usize,
    ) -> Option<tokio::sync::OwnedSemaphorePermit> {
        let required = u32::try_from(protected.checked_add(1)?).ok()?;
        let mut permits = self.slots.clone().try_acquire_many_owned(required).ok()?;
        permits.split(1)
    }

    /// The admission thread hashes one operand while one idle worker hashes the other.
    /// A scoped hash provider is local to its admission thread.
    pub(crate) fn parallel_input_hashes(
        &self,
        a: &[f32],
        b: &[f32],
    ) -> Option<[crate::auth::Hash; 2]> {
        let permit = self.try_reserve_above(1)?;
        let mut left = [0; 32];
        let right = self.pool.in_place_scope(|scope| {
            let out = &mut left;
            scope.spawn(move |_| {
                let _permit = permit;
                *out = crate::auth::floats(a);
            });
            crate::auth::floats(b)
        });
        Some([left, right])
    }

    /// Reserve one existing worker only if another remains available for granted work.
    pub(crate) fn prepare_dot(
        &self,
        check: &crate::precision::DotCheck,
    ) -> Option<crate::precision::PendingExact> {
        // Small dots do less work than a worker handoff. This cutoff is in input pairs.
        if check.length() < crate::vector::LARGE_DOT {
            return None;
        }
        let permit = self.try_reserve_above(1)?;
        let check = check.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.pool.spawn(move || {
            let _permit = permit;
            if tx.is_closed() {
                return;
            }
            if let Ok(total) = catch_unwind(AssertUnwindSafe(|| check.prepare_exact())) {
                let _ = tx.send(total);
            }
        });
        Some(rx)
    }

    pub async fn execute(
        &self,
        spec: Arc<crate::ComputeSpec>,
        grant: Arc<Grant>,
        signer: Signer,
        replies: Sender<Result<Report, JobError>>,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        dispatch: crate::timing::TimedDispatch,
    ) -> Result<(), JobError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let crate::timing::TimedDispatch { trace, reservation } = dispatch;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        let reservation = None;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let ticket = trace.as_ref().filter(|_| reservation.is_none()).map(|t| {
            self.demand.enter(
                grant.job.clone(),
                grant.task,
                spec.work(grant.block.rows.len()),
                &t.cpu_queue,
            )
        });
        let slot = match reservation {
            Some(slot) => slot,
            None => self
                .slots
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| JobError::Stopped)?,
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        drop(ticket);
        if let Some(t) = &grant.ticket {
            t.accept();
        }
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let delay = self
            .start_delay
            .lock()
            .unwrap()
            .filter(|(id, _)| *id == grant.task);
        self.pool.spawn(move || {
            #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            if let Some((_, d)) = delay {
                std::thread::sleep(d);
            }
            let result = catch_unwind(AssertUnwindSafe(|| {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                let service = trace.as_ref().map(|_| crate::timing::now_ns());
                let service_start = std::time::Instant::now();
                let mut values = Vec::new();
                values
                    .try_reserve_exact(grant.block.output_len)
                    .map_err(|_| JobError::Allocation)?;
                values.resize(grant.block.output_len, 0);
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                let start = trace.as_ref().map(|_| crate::timing::CpuStart::now());
                let compute_start = std::time::Instant::now();
                match spec.as_ref() {
                    crate::ComputeSpec::Matrix(s) => multiply_rows(s, &grant, &mut values),
                    crate::ComputeSpec::Vector(s) => {
                        crate::vector::compute_chunk(s, grant.block.rows.clone(), &mut values)
                    }
                }
                let compute = compute_start.elapsed();
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                if let (Some(start), Some(trace)) = (start, trace.as_ref()) {
                    start.finish(&grant, trace);
                }
                let report = Report::seal(&grant, values, &signer);
                grant.record_execution(
                    crate::ExecutionScope::Block,
                    Some(compute),
                    service_start.elapsed(),
                );
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                if let (Some(start), Some(trace)) = (service, trace) {
                    trace.record_service(
                        0,
                        crate::ServiceSample {
                            task: grant.task,
                            work: spec.work(grant.block.rows.len()),
                            elapsed_ns: crate::timing::now_ns() - start,
                        },
                    );
                }
                Ok(report)
            }))
            .unwrap_or(Err(JobError::Stopped));
            // Physical CPU capacity is independent of result verification and commit.
            if let Some(t) = &grant.ticket {
                t.terminal(result.is_ok());
            }
            drop(slot);
            if let Some(t) = &grant.ticket {
                t.release();
            }
            let _ = replies.blocking_send(result.map_err(|error| JobError::Attempt {
                task: grant.task,
                generation: grant.generation,
                error: Box::new(error),
            }));
        });
        Ok(())
    }
}

#[cfg(test)]
impl CpuExecutor {
    pub(crate) async fn reserve_test_slot(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.slots.clone().acquire_owned().await.unwrap()
    }
}
