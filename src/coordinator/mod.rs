#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(crate) mod adaptive;
pub(crate) mod attempts;
pub(crate) mod automatic;
pub(crate) mod batch;
pub(crate) mod block_time;
#[cfg(test)]
mod contract_replay;
pub(crate) mod control;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod deadline;
pub(crate) mod diagnostics;
mod dispatch;
#[cfg(feature = "metal")]
mod dot;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(crate) mod gpu_wait;
pub(crate) mod graph;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod lanes;
#[cfg(all(test, feature = "metal"))]
mod matmul_replay;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod matrix_chain;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(crate) mod overlap;
pub(crate) mod policy;
pub(crate) mod response;
mod results;
pub(crate) mod telemetry;

use crate::executor::Backend;
use crate::{ComputeResult, ComputeSpec};
use crate::{auth::Signer, executor::CpuExecutor, model::*};
use automatic::{AutoJob, AutoRun, PlanDecision, Reroute};
use dispatch::{Description, Plan};
use results::{Ledger, Outcome};
use std::time::Instant;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
    task,
};

pub(crate) use results::{Grant, Report};

type Completion = Result<ComputeResult, JobError>;

#[derive(Clone, Debug)]
pub struct Recovery {
    pub task: usize,
    pub range: std::ops::Range<usize>,
    pub old_generation: u64,
    pub new_generation: u64,
    pub from: &'static str,
    pub to: &'static str,
    pub cause: JobError,
    pub at: std::time::Duration,
}

/// Snapshot of an ID within one coordinator job scope. Errors retain the admission/execution boundary.
#[derive(Clone, Debug)]
pub enum JobStatus {
    Admitting,
    Rejected(SubmitError),
    Running,
    Completed,
    Failed(JobError),
}

#[derive(Clone)]
pub struct ComputeHandle {
    controls: mpsc::Sender<control::Request>,
    monitor: block_time::Monitor,
    automatic: Option<Arc<AutoRun>>,
    job_id: Arc<str>,
    completion: watch::Receiver<Option<Completion>>,
}

impl ComputeHandle {
    pub fn attempt_receipts(&self) -> Vec<attempts::AttemptReceipt> {
        self.monitor.attempts.snapshot()
    }
    /// Live, first-commit notifications. Late subscribers can recover the complete ledger from wait().
    /// A slow receiver gets broadcast::RecvError::Lagged; job completion is signalled by wait().
    pub fn subscribe_blocks(&self) -> tokio::sync::broadcast::Receiver<crate::BlockTimingEvent> {
        self.monitor.subscribe()
    }
    /// Current measured cost for one block of exactly this many rows or elements in this active job. Returns None after completion.
    pub fn block_cost(&self, device: crate::BlockDevice, units: usize) -> Option<crate::BlockCost> {
        self.monitor.estimate(device, units)
    }

    pub fn plan(&self) -> Option<&PlanDecision> {
        self.automatic.as_ref().map(|run| &run.decision)
    }

    /// Final wait and probe counts for the two independently scheduled device lanes.
    pub fn lane_stats(&self) -> Option<[automatic::LaneStats; 2]> {
        self.automatic.as_ref()?.lanes.get().copied()
    }

    pub fn resource_samples(&self) -> Vec<telemetry::ResourceSample> {
        self.automatic
            .as_ref()
            .map_or_else(Vec::new, |r| r.resources.lock().unwrap().clone())
    }
    pub fn dispatch_observations(&self) -> Vec<policy::DispatchObservation> {
        self.automatic
            .as_ref()
            .map_or_else(Vec::new, |r| r.dispatches.lock().unwrap().clone())
    }
    pub fn policy_changes(&self) -> Vec<policy::PolicyChange> {
        self.automatic
            .as_ref()
            .map_or_else(Vec::new, |r| r.policy.lock().unwrap().clone())
    }

    pub fn declined_probes(&self) -> Vec<automatic::DeclinedProbe> {
        self.automatic
            .as_ref()
            .map_or_else(Vec::new, |run| run.declined.lock().unwrap().clone())
    }

    pub fn recoveries(&self) -> Vec<Recovery> {
        self.automatic
            .as_ref()
            .map_or_else(Vec::new, |r| r.recoveries.lock().unwrap().clone())
    }

    pub fn reroutes(&self) -> Vec<Reroute> {
        self.automatic.as_ref().map_or_else(Vec::new, |run| {
            let records = run.moves.lock().unwrap().clone();
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            let mut records = records;
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            for r in records.iter_mut() {
                let now = run
                    .end
                    .get()
                    .copied()
                    .unwrap_or_else(|| run.start.elapsed());
                r.ack_window.expire(now);
                r.commit_window.expire(now);
                r.source_window.expire(now);
            }
            records
        })
    }

    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    /// Multiple waiters, including those arriving after publication, share one result.
    pub async fn wait(&self) -> Result<ComputeResult, JobError> {
        let mut receiver = self.completion.clone();
        loop {
            if let Some(done) = receiver.borrow_and_update().clone() {
                return done;
            }
            receiver.changed().await.map_err(|_| JobError::Stopped)?;
        }
    }
}

/// Matrix-compatible handle returned by the original submit API.
#[derive(Clone)]
pub struct JobHandle(ComputeHandle);
impl JobHandle {
    pub async fn replace_attempt(
        &self,
        task: usize,
        expected: u64,
        target: crate::BlockDevice,
    ) -> Result<u64, control::ReplaceError> {
        self.0.replace_attempt(task, expected, target).await
    }
    pub fn attempt_receipts(&self) -> Vec<attempts::AttemptReceipt> {
        self.0.attempt_receipts()
    }
    pub fn subscribe_blocks(&self) -> tokio::sync::broadcast::Receiver<crate::BlockTimingEvent> {
        self.0.subscribe_blocks()
    }
    pub fn block_cost(&self, device: crate::BlockDevice, rows: usize) -> Option<crate::BlockCost> {
        self.0.block_cost(device, rows)
    }

    pub fn job_id(&self) -> &str {
        self.0.job_id()
    }
    pub async fn wait(&self) -> Result<Arc<JobResult>, JobError> {
        match self.0.wait().await? {
            ComputeResult::Matrix(m) => Ok(m),
            ComputeResult::Vector(_) => Err(JobError::Incomplete),
        }
    }
}

struct Entry {
    automatic: bool,
    description: Description,
    handle: OnceLock<Result<ComputeHandle, SubmitError>>,
}

struct Runtime {
    trial_rules: std::sync::RwLock<automatic::TrialRules>,
    kernels: std::sync::RwLock<HashMap<&'static str, Arc<crate::kernel::Registered>>>,
    activity: Arc<automatic::Activity>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    trials: adaptive::Trials,
    config: CpuConfig,
    cpu: CpuExecutor,
    signer: Signer,
    #[cfg(feature = "metal")]
    metal: Option<Arc<crate::metal::MetalExecutor>>,
    #[cfg(all(test, feature = "metal"))]
    replay: Option<matmul_replay::Driver>,
    #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    matrix_probe: Option<matrix_chain::Probe>,
}

#[derive(Clone)]
pub struct Coordinator {
    graph_node: Option<graph::projection::NodeClock>,
    parent_history: Option<Arc<Mutex<block_time::History>>>,
    graphs: graph::Registry,
    runtime: Arc<Runtime>,
    jobs: Arc<Mutex<HashMap<String, Arc<Entry>>>>,
}

impl Coordinator {
    /// A released or unknown ID has no status in this scope. Reading never re-admits the job.
    pub fn status(&self, id: &str) -> Option<JobStatus> {
        let entry = self.jobs.lock().unwrap().get(id)?.clone();
        Some(match entry.handle.get() {
            None => JobStatus::Admitting,
            Some(Err(error)) => JobStatus::Rejected(error.clone()),
            Some(Ok(handle)) => match handle.completion.borrow().as_ref() {
                Some(Ok(_)) => JobStatus::Completed,
                Some(Err(error)) => JobStatus::Failed(error.clone()),
                None if handle.completion.has_changed().is_err() => {
                    JobStatus::Failed(JobError::Stopped)
                }
                None => JobStatus::Running,
            },
        })
    }
    pub fn new(config: CpuConfig) -> Result<Self, SubmitError> {
        let cpu = CpuExecutor::new(config.workers)?;
        let mut key = [0; 32];
        getrandom::getrandom(&mut key)
            .map_err(|err| SubmitError::Initialization(err.to_string()))?;
        Ok(Self {
            graph_node: None,
            parent_history: None,
            runtime: Arc::new(Runtime {
                trial_rules: Default::default(),
                kernels: Default::default(),
                activity: Default::default(),
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                trials: Default::default(),
                config,
                cpu,
                signer: Signer::new(&key),
                #[cfg(feature = "metal")]
                metal: None,
                #[cfg(all(test, feature = "metal"))]
                replay: None,
                #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                matrix_probe: None,
            }),
            jobs: Arc::new(Mutex::new(HashMap::new())),
            graphs: Default::default(),
        })
    }

    /// A fresh job identity namespace sharing the same executor capacity.
    /// A remote lease can discard its completed results by dropping its namespace.
    pub fn job_scope(&self) -> Self {
        Self {
            graph_node: None,
            parent_history: None,
            graphs: Default::default(),
            jobs: Default::default(),
            runtime: self.runtime.clone(),
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn metal_runtime(&self) -> Option<&crate::metal::MetalExecutor> {
        self.runtime.metal.as_deref()
    }
    /// Versions installed in this process, sorted for reproducible worker advertisements.
    pub fn binary_capabilities(&self) -> Vec<(&'static str, bool)> {
        let kernels = self.runtime.kernels.read().unwrap();
        let mut out = kernels
            .values()
            .map(|k| {
                #[cfg(feature = "metal")]
                let gpu = k.pipeline.is_some();
                #[cfg(not(feature = "metal"))]
                let gpu = false;
                (k.kernel.name, gpu)
            })
            .collect::<Vec<_>>();
        out.sort_unstable();
        out
    }
    pub fn binary_operator(&self, name: &str) -> Option<crate::VectorOp> {
        self.runtime
            .kernels
            .read()
            .unwrap()
            .get(name)
            .map(|k| crate::VectorOp::Registered(k.kernel.name))
    }
    pub(crate) fn install_kernel(
        &self,
        kernel: Arc<crate::kernel::Registered>,
    ) -> Result<(), SubmitError> {
        use std::collections::hash_map::Entry;
        match self
            .runtime
            .kernels
            .write()
            .unwrap()
            .entry(kernel.kernel.name)
        {
            Entry::Vacant(v) => {
                v.insert(kernel);
                Ok(())
            }
            Entry::Occupied(_) => Err(SubmitError::Initialization(
                "kernel version already registered".into(),
            )),
        }
    }

    /// A namespace for the subtasks of ONE parent DAG or lease. Drop it when that parent ends.
    pub fn subtask_scope(&self) -> Self {
        let mut c = self.job_scope();
        c.parent_history = Some(Default::default());
        c
    }
    /// End the idempotent retry period for exactly this completed or stopped submission.
    pub fn release_completed(&self, handle: &ComputeHandle) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let terminal =
            handle.completion.borrow().is_some() || handle.completion.has_changed().is_err();
        if terminal
            && jobs
                .get(handle.job_id())
                .and_then(|e| e.handle.get())
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|h| h.completion.same_channel(&handle.completion))
        {
            jobs.remove(handle.job_id());
            return true;
        }
        false
    }

    pub fn release_matrix(&self, handle: &JobHandle) -> bool {
        self.release_completed(&handle.0)
    }

    /// Enable the Metal row kernel alongside the CPU pool. Jobs opt in via implementations.
    #[cfg(feature = "metal")]
    pub async fn with_metal(config: CpuConfig) -> Result<Self, SubmitError> {
        Self::with_metal_features(config, wgpu::Features::empty()).await
    }

    /// Bind this worker's executor to a particular adapter index from the Metal inventory.
    #[cfg(feature = "metal")]
    pub async fn with_metal_adapter(config: CpuConfig, index: usize) -> Result<Self, SubmitError> {
        let mut c = Self::new(config)?;
        Arc::get_mut(&mut c.runtime).unwrap().metal = Some(Arc::new(
            crate::metal::MetalExecutor::for_adapter(wgpu::Features::empty(), Some(index)).await?,
        ));
        Ok(c)
    }
    /// Enable per-job CPU and Metal execution timestamps in Mach nanoseconds.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub async fn with_timed_metal(config: CpuConfig) -> Result<Self, SubmitError> {
        Self::with_metal_features(config, wgpu::Features::TIMESTAMP_QUERY).await
    }
    /// Timed adaptive routing using the validated queued-work default.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub async fn with_adaptive_metal(config: CpuConfig) -> Result<Self, SubmitError> {
        Self::with_cpu_move_model(config, adaptive::CpuMoveModel::QueuedWork).await
    }

    /// Select the original or observed-wait CPU-to-Metal pricing rule for paired comparisons.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub async fn with_cpu_move_model(
        config: CpuConfig,
        model: adaptive::CpuMoveModel,
    ) -> Result<Self, SubmitError> {
        let mut coordinator = Self::with_timed_metal(config).await?;
        Arc::get_mut(&mut coordinator.runtime).unwrap().trials.model = Some(model);
        Ok(coordinator)
    }
    #[cfg(feature = "metal")]
    async fn with_metal_features(
        config: CpuConfig,
        features: wgpu::Features,
    ) -> Result<Self, SubmitError> {
        let mut coordinator = Self::new(config)?;
        let metal = crate::metal::MetalExecutor::with_features(features).await?;
        Arc::get_mut(&mut coordinator.runtime).unwrap().metal = Some(Arc::new(metal));
        Ok(coordinator)
    }

    #[cfg(feature = "metal")]
    pub fn metal_adapter(&self) -> Option<&str> {
        self.runtime
            .metal
            .as_ref()
            .map(|device| device.name.as_str())
    }

    pub async fn submit(&self, spec: JobSpec) -> Result<JobHandle, SubmitError> {
        self.submit_compute(spec).await.map(JobHandle)
    }

    pub async fn submit_compute(
        &self,
        spec: impl Into<ComputeSpec>,
    ) -> Result<ComputeHandle, SubmitError> {
        let spec = spec.into();
        let handle = Handle::try_current().map_err(|_| SubmitError::NoRuntime)?;
        let coordinator = self.clone();
        // Hash immutable inputs and expand the DAG outside the Tokio event loop.
        task::spawn_blocking(move || coordinator.admit(spec, handle))
            .await
            .map_err(|_| SubmitError::Preparation)?
    }

    /// Choose the placement and grain for a new job. Retries recover the original plan.
    pub async fn submit_auto(&self, job: AutoJob) -> Result<ComputeHandle, SubmitError> {
        let started = Instant::now();
        let handle = Handle::try_current().map_err(|_| SubmitError::NoRuntime)?;
        let coordinator = self.clone();
        task::spawn_blocking(move || {
            coordinator.admit_inner(job.canonical(), handle, Some(started))
        })
        .await
        .map_err(|_| SubmitError::Preparation)?
    }

    fn admit(&self, spec: ComputeSpec, handle: Handle) -> Result<ComputeHandle, SubmitError> {
        self.admit_inner(spec, handle, None)
    }

    fn admit_inner(
        &self,
        mut spec: ComputeSpec,
        handle: Handle,
        started: Option<Instant>,
    ) -> Result<ComputeHandle, SubmitError> {
        use std::collections::hash_map::Entry as MapEntry;
        #[cfg(feature = "metal")]
        let metal_available = self.runtime.metal.is_some();
        #[cfg(not(feature = "metal"))]
        let metal_available = false;
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.runtime.matrix_mark("describe_begin", None);
        if let ComputeSpec::Vector(v) = &mut spec
            && let crate::VectorOp::Registered(name) = v.op
        {
            let k = self
                .runtime
                .kernels
                .read()
                .unwrap()
                .get(name)
                .cloned()
                .ok_or(SubmitError::UnsupportedOperator)?;
            #[cfg(feature = "metal")]
            if v.placement != crate::Placement::Cpu && k.pipeline.is_none() {
                return Err(SubmitError::UnsupportedOperator);
            }
            v.kernel = Some(k);
        }
        let description = match &spec {
            ComputeSpec::Matrix(s) => dispatch::describe(s, &self.runtime.config, metal_available)?,
            ComputeSpec::Vector(s) => dispatch::describe_vector_on(
                s,
                &self.runtime.config,
                metal_available,
                Some(&self.runtime.cpu),
            )?,
        };
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.runtime.matrix_mark("describe_end", None);
        let entry = {
            let mut jobs = self.jobs.lock().map_err(|_| SubmitError::Preparation)?;
            match jobs.entry(spec.id().to_owned()) {
                MapEntry::Occupied(found)
                    if found.get().automatic == started.is_some()
                        && found.get().description == description =>
                {
                    found.get().clone()
                }
                MapEntry::Occupied(_) => return Err(SubmitError::JobIdConflict),
                MapEntry::Vacant(slot) => slot
                    .insert(Arc::new(Entry {
                        automatic: started.is_some(),
                        description,
                        handle: OnceLock::new(),
                    }))
                    .clone(),
            }
        };
        entry
            .handle
            .get_or_init(|| {
                let activity = self.runtime.activity.enter();
                let monitor = block_time::Monitor::in_parent(&spec, self.parent_history.as_ref());
                let automatic = started.map(|t| {
                    self.runtime.select_with_history(
                        &mut spec,
                        t,
                        self.parent_history.as_ref().map(|_| &monitor),
                    )
                });
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                if let (Some(node), Some(run)) = (&self.graph_node, &automatic) {
                    let _ = run.graph.set(node.clone());
                }
                // Reuse the canonical input digests. Only the resolved routes vary after admission.
                let mut description = entry.description.clone();
                if automatic.is_some() {
                    description.routes = match &spec {
                        ComputeSpec::Matrix(m) => {
                            crate::executor::Routes::resolve(m, metal_available)?
                        }
                        ComputeSpec::Vector(v) => {
                            crate::executor::Routes::vector(v.placement, metal_available)?
                        }
                    };
                }
                #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                self.runtime.matrix_mark("expand_begin", None);
                let (plan, block_producer) = match &spec {
                    ComputeSpec::Matrix(s) => (Plan::expand(s, &description)?, None),
                    ComputeSpec::Vector(s) => {
                        #[cfg(feature = "metal")]
                        let batch = self
                            .runtime
                            .metal
                            .as_ref()
                            .map_or(1, |gpu| gpu.dot_batch_size(s.chunk_len));
                        #[cfg(not(feature = "metal"))]
                        let batch = 1;
                        Plan::vector_admission(
                            s,
                            &description,
                            Some(&self.runtime.cpu),
                            Some(batch),
                        )
                    }
                };
                #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                self.runtime.matrix_mark("expand_end", None);
                let (publish, completion) = watch::channel(None);
                let (controls, control_rx) = mpsc::channel(16);
                let job_id = Arc::from(spec.id());
                let runtime = self.runtime.clone();

                let run_monitor = monitor.clone();
                let run_auto = automatic.clone();
                let (prepared, prepared_rx) = if run_auto.is_some() && block_producer.is_some() {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    (Some(tx), Some(rx))
                } else {
                    (None, None)
                };
                handle.spawn(async move {
                    let spec = Arc::new(spec);
                    let result = runtime
                        .run(
                            spec,
                            plan,
                            run_auto.clone(),
                            run_monitor.clone(),
                            control_rx,
                        )
                        .await;
                    run_monitor.close();
                    if let Some(rx) = prepared_rx {
                        let _ = rx.await;
                    }
                    if let Some(run) = run_auto {
                        let _ = run.end.set(run.start.elapsed());
                        for m in run.moves.lock().unwrap().iter_mut() {
                            if m.source_probe.is_none() {
                                m.source_window.status = response::WindowStatus::Missing;
                            }
                        }
                        if result.is_err() {
                            for m in run.moves.lock().unwrap().iter_mut() {
                                for window in [&mut m.ack_window, &mut m.commit_window] {
                                    if window.observed.is_none() {
                                        window.status = response::WindowStatus::Missing;
                                    }
                                }
                                m.lock_release.get_or_insert((
                                    response::LockRelease::Failed,
                                    run.start.elapsed(),
                                ));
                            }
                        }
                    }
                    drop(activity);
                    publish.send_replace(Some(result));
                    #[cfg(all(test, feature = "metal"))]
                    if let Some(driver) = &runtime.replay {
                        driver.record("JobResultPublished".into());
                    }
                });
                if let Some(work) = block_producer {
                    work.finish();
                }
                if let Some(tx) = prepared {
                    let _ = tx.send(());
                }
                Ok(ComputeHandle {
                    controls,
                    monitor,
                    job_id,
                    completion,
                    automatic,
                })
            })
            .clone()
    }
}

struct JobRun<'a> {
    controls: mpsc::Receiver<control::Request>,
    automatic: Option<Arc<AutoRun>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pressure: automatic::Feedback,
    runtime: &'a Arc<Runtime>,
    spec: Arc<ComputeSpec>,
    ledger: Ledger,
    send: mpsc::Sender<Result<Report, JobError>>,
    receive: mpsc::Receiver<Result<Report, JobError>>,
    #[cfg(feature = "metal")]
    b: crate::metal::JobBuffer,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    trace: Option<Arc<crate::timing::Trace>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    decisions: Vec<adaptive::DispatchDecision>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    trial: Option<(usize, tokio::sync::OwnedSemaphorePermit)>,
}

impl JobRun<'_> {
    async fn dispatch(&mut self, task: usize) -> Result<Arc<Grant>, JobError> {
        self.ledger.await_block(task).await?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let (backend, reservation) = self.choose(task).await?;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        let backend = self.ledger.ready_route(task)?;
        self.dispatch_on(
            task,
            backend,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            reservation,
        )
        .await
    }

    async fn dispatch_on(
        &mut self,
        task: usize,
        backend: Backend,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        reservation: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> Result<Arc<Grant>, JobError> {
        let grant = self.ledger.grant_on(task, backend)?;
        self.execute_grant(
            grant.clone(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            reservation,
        )
        .await?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.observe_trial(task, false);
        Ok(grant)
    }

    async fn execute_grant(
        &self,
        grant: Arc<Grant>,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        reservation: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> Result<(), JobError> {
        self.record_dispatch(&grant);
        let signer = self.runtime.signer.clone();
        match grant.backend {
            Backend::Cpu => {
                self.runtime
                    .cpu
                    .execute(
                        self.spec.clone(),
                        grant.clone(),
                        signer,
                        self.send.clone(),
                        #[cfg(all(
                            target_os = "macos",
                            target_arch = "aarch64",
                            feature = "metal"
                        ))]
                        crate::timing::TimedDispatch {
                            trace: self.trace.clone(),
                            reservation,
                        },
                    )
                    .await?
            }
            #[cfg(feature = "metal")]
            Backend::Metal => {
                self.runtime
                    .metal
                    .as_ref()
                    .ok_or(JobError::Stopped)?
                    .execute(
                        self.spec.clone(),
                        grant.clone(),
                        self.b.clone(),
                        signer,
                        self.send.clone(),
                        #[cfg(all(
                            target_os = "macos",
                            target_arch = "aarch64",
                            feature = "metal"
                        ))]
                        crate::timing::TimedDispatch {
                            trace: self.trace.clone(),
                            reservation,
                        },
                    )
                    .await?
            }
        }
        Ok(())
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    async fn recover_block(&mut self, error: JobError) -> Result<(), JobError> {
        let JobError::Metal { task, .. } = &error else {
            return Err(error);
        };
        let task = *task;
        if !self.automatic.as_ref().is_some_and(|r| r.dual) {
            return Err(error);
        }
        let old = self.ledger.lookup(task)?;
        if old.generation != 1 || old.backend != Backend::Metal {
            return Err(error);
        }
        let grant = self.ledger.replace(task, old.generation, Backend::Cpu)?;
        if let Some(run) = &self.automatic {
            run.recoveries.lock().unwrap().push(Recovery {
                task,
                range: grant.block.rows.clone(),
                old_generation: old.generation,
                new_generation: grant.generation,
                from: old.executor,
                to: grant.executor,
                cause: error,
                at: run.start.elapsed(),
            });
        }
        self.retire_trial(task);
        self.execute_grant(grant, None).await
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    fn retire_trial(&mut self, task: usize) {
        if let Some(run) = &self.automatic {
            let mut moves = run.moves.lock().unwrap();
            if let Some(m) = moves.iter_mut().rev().find(|m| m.task == task) {
                m.commit_window.status = response::WindowStatus::Missing;
            }
        }
        self.settle_member(task, true);
    }
    async fn run_tasks(&mut self, count: usize, window: usize) -> Result<(), JobError> {
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if self
            .runtime
            .matrix_probe
            .as_ref()
            .is_some_and(|p| p.ready_first)
        {
            return matrix_chain::drive_ready_rows(self, count, window).await;
        }
        #[cfg(feature = "metal")]
        if matches!(self.spec.as_ref(), ComputeSpec::Vector(v) if v.op == crate::VectorOp::Dot && v.placement != crate::Placement::Cpu)
        {
            return self.run_metal_dot().await;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if self.automatic.as_ref().is_some_and(|r| r.dual) {
            return self.run_lanes(0, count, window).await;
        }
        self.run_range(0, count, window).await
    }

    fn pending_auto_trial(&self) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        {
            self.automatic.is_some() && self.trial.is_some()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        {
            false
        }
    }

    async fn run_range(&mut self, start: usize, end: usize, window: usize) -> Result<(), JobError> {
        let mut next = start;
        while self.ledger.committed_count() < end {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            self.settle_windows();
            while next < end
                && next - self.ledger.committed_count() < window
                && !self.pending_auto_trial()
            {
                self.dispatch(next).await?;
                next += 1;
            }
            let received = self.receive_or_unlock().await;
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            let received = match received {
                Err(error) => {
                    self.recover_block(error).await?;
                    continue;
                }
                ok => ok,
            };
            let Some(report) = received? else {
                continue;
            };
            let source = format!("return-T{}-g{}", report.task, report.generation);
            self.accept(source, report).await?;
        }
        Ok(())
    }

    async fn receive_or_unlock(&mut self) -> Result<Option<Report>, JobError> {
        let input = self.next_input().await;
        self.handle_input(input).await
    }
    #[cfg(feature = "metal")]
    async fn receive(&mut self) -> Result<Report, JobError> {
        self.receive.recv().await.ok_or(JobError::Stopped)?
    }

    fn inline_report_check(&self, grant: &Grant, report: &Report) -> bool {
        // A dot result has one 4-byte word and two fixed-size input digests.
        // Bound signed metadata too: a large user-supplied ID belongs on the blocking pool.
        grant.backend == Backend::Cpu
            && grant.job.len() <= 256
            && report.values.len() == 1
            && matches!(self.spec.as_ref(), ComputeSpec::Vector(v) if v.op == crate::VectorOp::Dot)
    }

    async fn accept(&mut self, source: String, report: Report) -> Result<Outcome, JobError> {
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let task = report.task;
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.runtime.matrix_mark("verify_begin", Some(task));
        let grant = self.ledger.report_grant(&report)?;
        let signer = self.runtime.signer.clone();
        let inline = self.inline_report_check(&grant, &report);
        let identity = (report.task, report.generation);
        let verify = move || results::verify(grant, report, &signer);
        let verified = if inline {
            verify()
        } else {
            task::spawn_blocking(verify)
                .await
                .map_err(|_| JobError::Stopped)?
        };
        self.finish_verification(identity, source, verified)
    }

    fn finish_verification(
        &mut self,
        identity: (usize, u64),
        source: String,
        checked: Result<results::Verified, JobError>,
    ) -> Result<Outcome, JobError> {
        match checked {
            Ok(verified) => self.commit_verified(source, verified),
            Err(_)
                if self
                    .ledger
                    .retired_attempt(identity.0, identity.1)
                    .is_some() =>
            {
                if let Some(t) = self
                    .ledger
                    .retired_attempt(identity.0, identity.1)
                    .and_then(|g| g.ticket.as_ref())
                {
                    t.late(crate::LateVerdict::Invalid);
                }
                Ok(Outcome::StaleAttempt)
            }
            Err(e) => Err(e),
        }
    }
    fn commit_verified(
        &mut self,
        source: String,
        verified: results::Verified,
    ) -> Result<Outcome, JobError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let task = verified.task();
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let original = verified.generation() == 1;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let observed = verified.execution_sample();
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.runtime.matrix_mark("verified", Some(task));
        let outcome = self.ledger.commit(verified, source)?;
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.runtime.matrix_mark("committed", Some(task));

        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if outcome == Outcome::Committed
            && let Some((generation, device, width, execution)) = observed
            && let Some(run) = &self.automatic
        {
            let counter = &mut self.pressure.counters;
            let words = match self.spec.as_ref() {
                ComputeSpec::Matrix(m) => width.saturating_mul(m.a.shape().1 + m.b.shape().1),
                ComputeSpec::Vector(v) => {
                    width.saturating_mul(if v.op == crate::VectorOp::Dot { 2 } else { 3 })
                }
            };
            counter.logical_bytes += words as u128 * 4;
            if device == crate::BlockDevice::Metal
                && let Some(ns) = execution.compute
                && !matches!(execution.scope,crate::ExecutionScope::MetalBatch{first_task,..} if first_task!=task)
            {
                counter.kernel_ns += ns.as_nanos();
                counter.gpu_samples += 1;
            }
            if let Some(change) = self.pressure.health.completion(
                run.start.elapsed(),
                self.runtime.activity.epoch(),
                (task, generation),
                device,
                width,
                execution.service,
            ) {
                run.policy.lock().unwrap().push(change);
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if original && outcome == Outcome::Committed {
            self.observe_trial(task, true);
            self.settle_member(task, false);
            if self.automatic.is_none() && self.trial.as_ref().is_some_and(|(id, _)| *id == task) {
                self.trial = None;
            }
        }
        Ok(outcome)
    }
}

impl Runtime {
    async fn run(
        self: &Arc<Self>,
        spec: Arc<ComputeSpec>,
        plan: Plan,
        automatic: Option<Arc<AutoRun>>,
        monitor: block_time::Monitor,
        controls: mpsc::Receiver<control::Request>,
    ) -> Completion {
        let dual = automatic.as_ref().is_some_and(|a| a.dual);
        let ledger = task::spawn_blocking(move || {
            let mut ledger = Ledger::new(plan)?;
            ledger.allow_alternate(dual);
            ledger.monitor = Some(monitor);
            Ok::<_, JobError>(ledger)
        })
        .await
        .map_err(|_| JobError::Stopped)??;
        #[cfg(all(test, target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        self.matrix_mark("ledger_ready", None);
        let count = ledger.task_count();
        let window = self.config.workers;
        #[cfg(feature = "metal")]
        let window =
            (window + usize::from(self.metal.is_some())).min(tokio::sync::Semaphore::MAX_PERMITS);
        let (send, receive) = mpsc::channel(window);
        let mut run = JobRun {
            controls,
            automatic,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            pressure: Default::default(),
            runtime: self,
            spec,
            ledger,
            send,
            receive,
            #[cfg(feature = "metal")]
            b: Default::default(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            decisions: Vec::new(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            trial: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            trace: self
                .metal
                .as_ref()
                .filter(|m| m.timed())
                .map(|_| Arc::new(crate::timing::Trace::default())),
        };
        #[cfg(all(test, feature = "metal"))]
        if let Some(driver) = &self.replay {
            driver.drive(&mut run).await?;
        }
        let outcome = run.run_tasks(count, window).await;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        run.settle_windows();
        outcome?;
        let retired = run.ledger.take_retired();
        if !retired.is_empty() {
            let mut rx = std::mem::replace(&mut run.receive, mpsc::channel(1).1);
            let signer = self.signer.clone();
            // Revoked work can finish after wait() publishes the unique current result.
            // The drainer owns neither output storage nor physical device permits.
            Handle::current().spawn(async move {
                while let Some(message) = rx.recv().await {
                    match message {
                        Ok(report) => {
                            if let Some(grant) = retired.get(&(report.task, report.generation)) {
                                let grant = grant.clone();
                                let signer = signer.clone();
                                let _ = task::spawn_blocking(move || {
                                    let t = grant.ticket.clone();
                                    let valid = results::verify(grant, report, &signer).is_ok();
                                    if let Some(t) = t {
                                        t.late(if valid {
                                            crate::LateVerdict::VerifiedStale
                                        } else {
                                            crate::LateVerdict::Invalid
                                        });
                                    }
                                })
                                .await;
                            }
                        }
                        Err(JobError::Attempt {
                            task, generation, ..
                        }) => {
                            if let Some(t) = retired
                                .get(&(task, generation))
                                .and_then(|g| g.ticket.as_ref())
                            {
                                t.late(crate::LateVerdict::ExecutorFailed);
                            }
                        }
                        _ => {}
                    }
                }
            });
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let timed_device = self.metal.clone().zip(run.trace.take());
        let result = task::spawn_blocking(move || {
            let result = run.ledger.finish()?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            let result = {
                let mut result = result;
                if let Some((device, trace)) = timed_device {
                    let mut timeline = device.finish_trace(&trace);
                    timeline.decisions = run.decisions;
                    if let Some(auto) = &run.automatic {
                        let commits = match &result {
                            ComputeResult::Matrix(r) => &r.commits,
                            ComputeResult::Vector(r) => &r.commits,
                        };
                        gpu_wait::attach(&mut auto.moves.lock().unwrap(), commits, &timeline);
                    }
                    match &mut result {
                        ComputeResult::Matrix(m) => {
                            Arc::get_mut(m).unwrap().timeline = Some(timeline)
                        }
                        ComputeResult::Vector(v) => {
                            Arc::get_mut(v).unwrap().timeline = Some(timeline)
                        }
                    }
                }
                result
            };
            Ok::<_, JobError>(result)
        })
        .await
        .map_err(|_| JobError::Stopped)??;
        #[cfg(all(test, feature = "metal"))]
        if let Some(driver) = &self.replay {
            driver.record("JoinAssembled(C)".into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopped_job_can_be_released_and_resubmitted() {
        let coordinator = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        let a = Matrix::new(1, 1, vec![2]).unwrap();
        let b = Matrix::new(1, 1, vec![3]).unwrap();
        let spec = JobSpec::matmul("stopped", a, b, 1);
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
        };
        let initial = runtime();
        let (permit, stopped) = initial.block_on(async {
            let permit = coordinator.runtime.cpu.reserve_test_slot().await;
            let handle = coordinator.submit(spec.clone()).await.unwrap();
            (permit, handle)
        });
        assert!(!coordinator.release_matrix(&stopped));
        drop(initial);
        assert!(matches!(
            coordinator.status("stopped"),
            Some(JobStatus::Failed(JobError::Stopped))
        ));

        runtime().block_on(async {
            assert!(matches!(stopped.wait().await, Err(JobError::Stopped)));
            assert!(coordinator.release_matrix(&stopped));
            assert!(coordinator.status("stopped").is_none());
            drop(permit);
            let retried = coordinator.submit(spec).await.unwrap();
            assert_eq!(retried.wait().await.unwrap().matrix.values(), [6]);
            assert!(!coordinator.release_matrix(&stopped));
            assert!(coordinator.release_matrix(&retried));
        });
    }

    #[tokio::test]
    async fn one_waiter_stays_pending_while_the_cpu_slot_is_held() {
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        let permit = runtime.runtime.cpu.reserve_test_slot().await;
        let a = Matrix::new(2, 1, vec![-8, 8]).unwrap();
        let b = Matrix::new(1, 1, vec![-8]).unwrap();
        let spec = JobSpec::matmul("blocked", a, b, 1);
        assert!(runtime.status("blocked").is_none());
        let handle = runtime.submit(spec.clone()).await.unwrap();
        assert!(matches!(
            runtime.status("blocked"),
            Some(JobStatus::Running)
        ));
        let mut conflicting = spec;
        conflicting.block_height = 2;
        assert!(matches!(
            runtime.submit(conflicting).await,
            Err(SubmitError::JobIdConflict)
        ));
        let mut wait = std::pin::pin!(handle.wait());
        tokio::select! {
            biased;
            _ = &mut wait => panic!("a job cannot publish before either row executes"),
            _ = std::future::ready(()) => {}
        }
        drop(permit);
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), &mut wait)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.matrix.values(), [64, -64]);
        assert_eq!(result.commits.len(), 2);
        assert!(matches!(
            runtime.status("blocked"),
            Some(JobStatus::Completed)
        ));
        assert!(runtime.release_matrix(&handle));
        assert!(runtime.status("blocked").is_none());
    }
}
