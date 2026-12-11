//! Admission and execution on one worker. A boot nonce fences grants across restarts.
use crate::protocol::*;
use forest_p::Coordinator;
use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::time::Instant;
pub const IDLE_LEASE: Duration = Duration::from_secs(60);
struct Lease {
    local: Coordinator,
    grant: Grant,
    job: Arc<PreparedJob>,
    base: Hash,
    cursor: usize,
    bytes: usize,
    last: Instant,
    running: bool,
    cached: Option<(usize, Arc<Reply>)>,
}

pub(crate) enum WorkerReply {
    Direct(Reply),
    Cached(Arc<Reply>),
}

impl From<Reply> for WorkerReply {
    fn from(reply: Reply) -> Self {
        Self::Direct(reply)
    }
}

impl AsRef<Reply> for WorkerReply {
    fn as_ref(&self) -> &Reply {
        match self {
            Self::Direct(reply) => reply,
            Self::Cached(reply) => reply,
        }
    }
}
struct State {
    info: Info,
    leases: HashMap<String, Lease>,
    seen: HashMap<String, (Hash, u64)>,
}
impl State {
    fn remove(&mut self, id: &str) {
        if let Some(l) = self.leases.remove(id) {
            self.info.gpu_reserved_bytes -= l.job.gpu_memory_bytes();
            self.info.used -= 1;
            self.info.used_bytes -= l.bytes;
            self.info.revision += 1;
        }
    }
    fn expire(&mut self) {
        let ids: Vec<_> = self
            .leases
            .iter()
            .filter(|(_, l)| !l.running && l.last.elapsed() >= IDLE_LEASE)
            .map(|(id, _)| id.clone())
            .collect();
        for id in ids {
            self.remove(&id);
        }
    }
}
#[derive(Clone)]
pub struct Worker {
    staging: Arc<Mutex<crate::fragments::Staging>>,
    prepare_turn: Arc<AsyncMutex<()>>,
    pub(crate) bulk_turn: Arc<AsyncMutex<()>>,
    pub(crate) result_turn: Arc<AsyncMutex<()>>,
    runtime: Coordinator,
    state: Arc<Mutex<State>>,
    reaper_running: Arc<AtomicBool>,
}
struct ReaperRunning(Arc<AtomicBool>);
impl Drop for ReaperRunning {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}
impl Worker {
    pub fn new(runtime: Coordinator, node: String, slots: usize, bytes: usize) -> Fallible<Self> {
        Self::with_gpu_budget(runtime, node, slots, bytes, 0)
    }
    pub fn with_gpu_budget(
        runtime: Coordinator,
        node: String,
        slots: usize,
        bytes: usize,
        gpu_budget_bytes: usize,
    ) -> Fallible<Self> {
        if node.is_empty() || slots == 0 || bytes == 0 {
            return Err("worker capacity or name".into());
        }
        let mut boot = [0; 32];
        getrandom::getrandom(&mut boot).map_err(|e| e.to_string())?;
        #[cfg(feature = "metal")]
        let metal = runtime.metal_adapter().map(str::to_owned);
        #[cfg(not(feature = "metal"))]
        let metal = None;
        if gpu_budget_bytes > 0 && metal.is_none() {
            return Err("GPU budget on CPU-only worker".into());
        }
        let binary = runtime
            .binary_capabilities()
            .into_iter()
            .map(|(n, gpu)| (n.to_owned(), gpu))
            .collect();
        Ok(Self {
            staging: Default::default(),
            prepare_turn: Default::default(),
            bulk_turn: Default::default(),
            result_turn: Default::default(),
            runtime,
            reaper_running: Default::default(),
            state: Arc::new(Mutex::new(State {
                info: Info {
                    binary,
                    node,
                    boot,
                    revision: 0,
                    slots,
                    bytes,
                    used: 0,
                    used_bytes: 0,
                    gpu_reserved_bytes: 0,
                    gpu_budget_bytes,
                    metal,
                },
                leases: HashMap::new(),
                seen: HashMap::new(),
            })),
        })
    }
    pub fn call(&self, call: Call) -> Reply {
        match self.handle(call, None) {
            Ok(WorkerReply::Direct(reply)) => reply,
            Ok(WorkerReply::Cached(reply)) => Arc::unwrap_or_clone(reply),
            Err(error) => Reply::Rejected(error),
        }
    }

    pub(crate) fn ensure_reaper(&self) {
        if self.reaper_running.load(Ordering::Relaxed)
            || self.reaper_running.swap(true, Ordering::Relaxed)
        {
            return;
        }
        let running = ReaperRunning(self.reaper_running.clone());
        let state = Arc::downgrade(&self.state);
        let staging = Arc::downgrade(&self.staging);
        tokio::spawn(async move {
            let _running = running;
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let (Some(state), Some(staging)) = (state.upgrade(), staging.upgrade()) else {
                    return;
                };
                if let Ok(mut state) = state.try_lock() {
                    state.expire();
                }
                if let Ok(mut staging) = staging.try_lock() {
                    staging.expire();
                }
            }
        });
    }

    /// Fast CPU units can finish in the first RPC. Only the request starting
    /// the unit gets a waiter; duplicate polls still return immediately.
    pub(crate) async fn call_rpc(&self, call: Call) -> WorkerReply {
        self.ensure_reaper();
        let turn = match call {
            Call::PrepareTransfer { .. } => Some(&self.prepare_turn),
            Call::Fragment { .. } => Some(&self.bulk_turn),
            _ => None,
        };
        if let Some(turn) = turn {
            // Staging can copy a growing upload while holding its mutex.
            let turn = turn.clone().lock_owned().await;
            let worker = self.clone();
            return tokio::task::spawn_blocking(move || {
                let _turn = turn;
                worker.call(call)
            })
            .await
            .unwrap_or_else(|error| Reply::Failed(format!("staging task: {error}")))
            .into();
        }
        if !matches!(call, Call::Step { .. }) {
            return self.call(call).into();
        }
        let (done, result) = oneshot::channel();
        let reply = self
            .handle(call, Some(done))
            .unwrap_or_else(|error| Reply::Rejected(error).into());
        if !matches!(reply.as_ref(), Reply::Pending) {
            return reply;
        }
        match tokio::time::timeout(Duration::from_millis(2), result).await {
            Ok(Ok(completed)) => WorkerReply::Cached(completed),
            _ => Reply::Pending.into(),
        }
    }

    fn handle(
        &self,
        call: Call,
        done: Option<oneshot::Sender<Arc<Reply>>>,
    ) -> Fallible<WorkerReply> {
        let call = match call {
            Call::Fragment {
                id,
                total,
                offset,
                bytes,
            } => {
                let end = self
                    .staging
                    .lock()
                    .unwrap()
                    .append(id, total, offset, &bytes)?;
                return Ok(Reply::FragmentStored { id, end }.into());
            }
            Call::PrepareTransfer { id } => {
                let bytes = self.staging.lock().unwrap().take(id)?;
                crate::fragments::decode(&bytes)?
            }
            c => c,
        };
        if let Call::Prepare {
            grant,
            revision,
            job,
            checkpoint,
        } = call
        {
            let bytes = job.validate()?;
            let digest = hash(&job)?;
            checkpoint.verify(&job, digest)?;
            let mut s = self.state.lock().unwrap();
            s.expire();
            if grant.id != job.id
                || grant.job != digest
                || grant.node != s.info.node
                || grant.boot != s.info.boot
                || grant.generation == 0
            {
                return Err("grant identity".into());
            }
            if let Some(l) = s.leases.get_mut(&grant.id)
                && l.grant == grant
            {
                if l.base != checkpoint.checksum {
                    return Err("different checkpoint under same grant".into());
                }
                l.last = Instant::now();
                return Ok(Reply::Prepared(grant, checkpoint.checksum).into());
            }
            if let Some((h, g)) = s.seen.get(&grant.id) {
                if *h != digest {
                    return Err("job ID already bound to another input or configuration".into());
                }
                if grant.generation <= *g {
                    return Ok(Reply::Unavailable("superseded grant".into()).into());
                }
            }
            if !job.fits(&s.info, bytes) {
                return Err("device or memory requirement unavailable".into());
            }
            if s.info
                .gpu_budget_bytes
                .saturating_sub(s.info.gpu_reserved_bytes)
                < job.gpu_memory_bytes
                || s.info.revision != revision
                || s.leases.contains_key(&grant.id)
                || s.info.used >= s.info.slots
                || s.info.bytes - s.info.used_bytes < bytes
            {
                return Ok(Reply::Unavailable("capacity changed".into()).into());
            }
            let job = Arc::new(PreparedJob::new(*job)?);
            s.info.gpu_reserved_bytes += job.gpu_memory_bytes();
            s.info.used += 1;
            s.info.used_bytes += bytes;
            s.info.revision += 1;
            s.seen.insert(grant.id.clone(), (digest, grant.generation));
            s.leases.insert(
                grant.id.clone(),
                Lease {
                    local: self.runtime.subtask_scope(),
                    grant: grant.clone(),
                    job,
                    bytes,
                    base: checkpoint.checksum,
                    cursor: checkpoint.cursor,
                    last: Instant::now(),
                    cached: None,
                    running: false,
                },
            );
            return Ok(Reply::Prepared(grant, checkpoint.checksum).into());
        }
        let mut s = self.state.lock().unwrap();
        s.expire();
        match call {
            Call::Info => Ok(Reply::Info(s.info.clone()).into()),
            Call::Release(g) => {
                if g.node != s.info.node
                    || g.boot != s.info.boot
                    || g.generation == 0
                    || g.id.is_empty()
                    || g.id.len() > MAX_JOB_ID_BYTES
                {
                    return Ok(Reply::Released.into());
                }
                if s.leases.get(&g.id).is_some_and(|l| l.grant == g) {
                    if s.leases[&g.id].running {
                        return Ok(Reply::Pending.into());
                    }
                    s.remove(&g.id);
                }
                // A delayed Prepare for an acknowledged release must remain fenced.
                let (job, generation) = s.seen.entry(g.id).or_insert((g.job, g.generation));
                if *job == g.job {
                    *generation = (*generation).max(g.generation);
                }
                Ok(Reply::Released.into())
            }
            Call::Step { grant, start } => {
                let Some(l) = s.leases.get_mut(&grant.id).filter(|l| l.grant == grant) else {
                    return Ok(
                        Reply::Unavailable("lease expired or worker restarted".into()).into(),
                    );
                };
                l.last = Instant::now();
                if let Some((cursor, r)) = &l.cached
                    && *cursor == start
                {
                    return Ok(WorkerReply::Cached(Arc::clone(r)));
                }
                if l.cursor != start || start >= l.job.extent() {
                    return Err("checkpoint cursor mismatch".into());
                }
                if l.running {
                    return Ok(Reply::Pending.into());
                }
                l.running = true;
                let job = l.job.clone();
                let runtime = l.local.clone();
                let state = self.state.clone();
                let result_turn = self.result_turn.clone();
                tokio::spawn(async move {
                    let end = job.end(start);
                    let outcome = tokio::spawn(async move { job.compute(&runtime, start).await })
                        .await
                        .map_err(|e| e.to_string())
                        .and_then(|v| v);
                    let outcome = match outcome {
                        Ok(words) => {
                            let large = words.len() >= BULK_RESULT_WORDS;
                            let grant = grant.clone();
                            let assemble = move || -> Fallible<Unit> {
                                Ok(Unit {
                                    checksum: hash(&(&grant, start, end, &words))?,
                                    grant,
                                    start,
                                    end,
                                    words,
                                })
                            };
                            if large {
                                let turn = result_turn.lock_owned().await;
                                tokio::task::spawn_blocking(move || {
                                    let _turn = turn;
                                    assemble()
                                })
                                .await
                                .map_err(|e| e.to_string())
                                .and_then(|v| v)
                            } else {
                                assemble()
                            }
                        }
                        Err(error) => Err(error),
                    };
                    let reply = Arc::new(match outcome {
                        Ok(unit) => Reply::Unit(unit),
                        Err(error) => Reply::Failed(error),
                    });
                    let mut s = state.lock().unwrap();
                    if let Some(l) = s.leases.get_mut(&grant.id).filter(|l| l.grant == grant) {
                        l.running = false;
                        l.last = Instant::now();
                        if matches!(reply.as_ref(), Reply::Unit(_)) {
                            l.cursor = end;
                        }
                        let previous = l.cached.replace((start, Arc::clone(&reply)));
                        drop(s);
                        drop(previous);
                        if let Some(done) = done {
                            let _ = done.send(reply);
                        }
                    }
                });
                Ok(Reply::Pending.into())
            }
            Call::Fragment { .. } | Call::PrepareTransfer { .. } | Call::Prepare { .. } => {
                unreachable!()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forest_p::CpuConfig;
    fn test_job(id: &str) -> Job {
        Job {
            id: id.into(),
            device: Device::Auto,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 2,
            work: Work::Matrix {
                rows: 3,
                inner: 2,
                cols: 1,
                a: vec![1, 2, 3, 4, -1, 2],
                b: vec![2, 3],
            },
        }
    }
    fn info(w: &Worker) -> Info {
        let Reply::Info(i) = w.call(Call::Info) else {
            panic!()
        };
        i
    }
    fn prepare(job: Job, i: &Info, generation: u64) -> (Grant, Call) {
        let digest = hash(&job).unwrap();
        let g = Grant {
            id: job.id.clone(),
            job: digest,
            node: i.node.clone(),
            boot: i.boot,
            generation,
        };
        (
            g.clone(),
            Call::Prepare {
                grant: g,
                revision: i.revision,
                checkpoint: Checkpoint::new(digest, 0, vec![]).unwrap(),
                job: Box::new(job),
            },
        )
    }
    fn rt() -> Coordinator {
        Coordinator::new(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn staged_prepare_does_not_block_control_calls() {
        use sha2::{Digest, Sha256};
        use std::{future::poll_fn, pin::pin, task::Poll};

        let worker = Worker::new(rt(), "local".into(), 1, 4096).unwrap();
        let (grant, prepare) = prepare(test_job("staged"), &info(&worker), 1);
        let bytes = serde_json::to_vec(&prepare).unwrap();
        let id = Sha256::digest(&bytes).into();
        assert!(matches!(
            worker.call(Call::Fragment {
                id,
                total: bytes.len(),
                offset: 0,
                bytes,
            }),
            Reply::FragmentStored { .. }
        ));

        let staging = worker.staging.clone();
        let (locked, lock_ready) = oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let blocked = std::thread::spawn(move || {
            let _lock = staging.lock().unwrap();
            locked.send(()).unwrap();
            // Let an inline transfer finish so a regression fails instead of hanging.
            let _ = released.recv_timeout(Duration::from_secs(2));
        });
        lock_ready.await.unwrap();
        let mut transfer = pin!(worker.call_rpc(Call::PrepareTransfer { id }));
        let pending = poll_fn(|cx| Poll::Ready(transfer.as_mut().poll(cx).is_pending())).await;
        let visible = info(&worker);
        let _ = release.send(());
        blocked.join().unwrap();

        assert!(pending, "the staged prepare ran on the control thread");
        assert_eq!(visible.used, 0);
        assert!(matches!(
            transfer.await.as_ref(),
            Reply::Prepared(receipt, _) if *receipt == grant
        ));
        assert_eq!(info(&worker).used, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn serving_reclaims_idle_leases_and_uploads_without_new_calls() {
        let worker = Worker::new(rt(), "local".into(), 2, 4096).unwrap();
        let (idle, call) = prepare(test_job("idle"), &info(&worker), 1);
        assert!(matches!(
            worker.call_rpc(call).await.as_ref(),
            Reply::Prepared(..)
        ));
        let (running, call) = prepare(test_job("running"), &info(&worker), 1);
        assert!(matches!(
            worker.call_rpc(call).await.as_ref(),
            Reply::Prepared(..)
        ));
        worker
            .state
            .lock()
            .unwrap()
            .leases
            .get_mut(&running.id)
            .unwrap()
            .running = true;

        let chunk = crate::fragments::CHUNK;
        assert!(matches!(
            worker.call_rpc(Call::Fragment {
                id: [1; 32],
                total: chunk + 1,
                offset: 0,
                bytes: vec![0; chunk],
            }).await.as_ref(),
            Reply::FragmentStored { end, .. } if *end == chunk
        ));
        let deadline = IDLE_LEASE.max(crate::fragments::TTL);
        tokio::time::sleep(deadline - Duration::from_secs(1)).await;
        assert_eq!(worker.state.lock().unwrap().info.used, 2);
        assert!(!worker.staging.lock().unwrap().is_empty());

        // Inspect the reservations directly; an Info call would itself expire idle leases.
        tokio::time::sleep(Duration::from_secs(2)).await;
        {
            let state = worker.state.lock().unwrap();
            assert!(!state.leases.contains_key(&idle.id));
            assert!(state.leases.contains_key(&running.id));
            assert_eq!(state.info.used, 1);
            assert_eq!(
                state.info.used_bytes,
                test_job("running").validate().unwrap()
            );
            assert_eq!(state.seen[&idle.id], (idle.job, idle.generation));
        }
        assert!(worker.staging.lock().unwrap().is_empty());

        let reaper_running = worker.reaper_running.clone();
        drop(worker);
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(!reaper_running.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn abandoned_rpc_still_commits_a_replayable_unit() {
        let worker = Worker::new(rt(), "local".into(), 1, 4096).unwrap();
        let (g, setup) = prepare(test_job("abandoned"), &info(&worker), 1);
        assert!(matches!(worker.call(setup), Reply::Prepared(..)));
        let step = || Call::Step {
            grant: g.clone(),
            start: 0,
        };
        let (done, result) = oneshot::channel();
        assert!(matches!(
            worker.handle(step(), Some(done)).unwrap().as_ref(),
            Reply::Pending
        ));
        // The client timeout or cancellation drops its own receiver only.
        drop(result);
        let replay = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let reply = worker.call_rpc(step()).await;
                match reply.as_ref() {
                    Reply::Unit(_) => break reply,
                    Reply::Pending => tokio::task::yield_now().await,
                    reply => panic!("{reply:?}"),
                }
            }
        })
        .await
        .unwrap();
        let Reply::Unit(unit) = replay.as_ref() else {
            panic!("expected completed unit")
        };
        assert!(unit.verify().unwrap());
        assert_eq!(unit.words, [8, 18]);
        let repeated = worker.call_rpc(step()).await;
        assert!(std::ptr::eq(replay.as_ref(), repeated.as_ref()));
        assert_eq!(
            serde_json::to_vec(repeated.as_ref()).unwrap(),
            serde_json::to_vec(&worker.call(step())).unwrap()
        );
    }

    #[test]
    fn released_grant_cannot_be_prepared_late() {
        let worker = Worker::new(rt(), "local".into(), 1, 4096).unwrap();
        let job = test_job("delayed-prepare");
        let initial = info(&worker);
        let (retired, delayed) = prepare(job.clone(), &initial, 1);
        assert!(matches!(
            worker.call(Call::Release(retired.clone())),
            Reply::Released
        ));
        assert!(matches!(worker.call(delayed), Reply::Unavailable(_)));
        let available = info(&worker);
        assert_eq!(
            (available.used, available.used_bytes, available.revision),
            (0, 0, initial.revision)
        );

        let (current, next) = prepare(job.clone(), &available, 2);
        let mut other_boot = current.clone();
        other_boot.boot[0] ^= 1;
        other_boot.generation += 1;
        assert!(matches!(
            worker.call(Call::Release(other_boot)),
            Reply::Released
        ));
        assert!(matches!(worker.call(next), Reply::Prepared(..)));
        assert!(matches!(
            worker.call(Call::Release(retired)),
            Reply::Released
        ));
        assert_eq!(info(&worker).used, 1);
        assert!(matches!(
            worker.call(Call::Release(current)),
            Reply::Released
        ));
        assert_eq!(info(&worker).used, 0);
    }

    #[tokio::test]
    async fn one_reservation_survives_retries_and_caches_committed_unit() {
        let w = Worker::new(rt(), "n".into(), 1, 4096).unwrap();
        let i = info(&w);
        let job = test_job("m");
        let Work::Matrix { b, .. } = &job.work else {
            panic!("matrix test job required")
        };
        let original_right = b.as_ptr();
        let expected_bytes = job.validate().unwrap();
        let (g, p) = prepare(job, &i, 1);
        assert!(matches!(w.call(p), Reply::Prepared(..)));
        let (_, p) = prepare(test_job("m"), &i, 1);
        assert!(matches!(w.call(p), Reply::Prepared(..)));
        assert_eq!(info(&w).used, 1);
        let (_, p) = prepare(test_job("other"), &i, 1);
        assert!(matches!(w.call(p), Reply::Unavailable(_)));
        let step = || Call::Step {
            grant: g.clone(),
            start: 0,
        };
        assert!(matches!(w.call(step()), Reply::Pending));
        assert!(matches!(w.call(Call::Release(g.clone())), Reply::Pending));
        let u = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match w.call(step()) {
                    Reply::Unit(u) => break u,
                    Reply::Pending => tokio::task::yield_now().await,
                    r => panic!("{r:?}"),
                }
            }
        })
        .await
        .unwrap();
        assert!(u.verify().unwrap());
        assert_eq!(u.words, vec![8, 18]);
        assert!(matches!(w.call(step()),Reply::Unit(v) if v.checksum==u.checksum));
        let tail_step = || Call::Step {
            grant: g.clone(),
            start: 2,
        };
        let (done, result) = oneshot::channel();
        assert!(matches!(
            w.handle(tail_step(), Some(done)).unwrap().as_ref(),
            Reply::Pending
        ));
        let reply = tokio::time::timeout(Duration::from_secs(5), result)
            .await
            .unwrap()
            .unwrap();
        let cached = w.call_rpc(tail_step()).await;
        assert!(std::ptr::eq(reply.as_ref(), cached.as_ref()));
        let Reply::Unit(tail) = reply.as_ref() else {
            panic!("expected completed tail")
        };
        assert!(tail.verify().unwrap());
        assert_eq!(tail.words, [4]);
        {
            let state = w.state.lock().unwrap();
            let PreparedJob::Matrix { right, .. } = state.leases[&g.id].job.as_ref() else {
                panic!("expected prepared matrix")
            };
            assert_eq!(right.values().as_ptr(), original_right);
            assert_eq!(state.info.used_bytes, expected_bytes);
        }
        assert!(matches!(w.call(Call::Release(g.clone())), Reply::Released));
        assert_eq!(info(&w).used, 0);
        let (_, p) = prepare(test_job("m"), &info(&w), 1);
        assert!(matches!(w.call(p), Reply::Unavailable(_)));
        let mut conflict = test_job("m");
        conflict.grain = 1;
        let (_, p) = prepare(conflict, &info(&w), 2);
        assert!(matches!(w.call(p), Reply::Rejected(_)));
        let (_, p) = prepare(test_job("m"), &info(&w), 2);
        assert!(matches!(w.call(p), Reply::Prepared(..)));
        assert!(matches!(w.call(Call::Release(g)), Reply::Released));
        assert_eq!(info(&w).used, 1);
    }
    #[tokio::test]
    async fn matrix_tail_add_slice_and_atomic_dot_use_local_executor() {
        let r = rt();
        assert_eq!(
            test_job("mat").compute(&r.job_scope(), 2).await.unwrap(),
            [4]
        );
        let mut j = test_job("vector");
        j.work = Work::Add {
            a: vec![1., 2., 3.],
            b: vec![3., 2., 1.],
        };
        assert_eq!(
            j.compute(&r.job_scope(), 2).await.unwrap(),
            [4f32.to_bits()]
        );
        j.work = Work::Dot {
            a: vec![1e20, 1., -1e20],
            b: vec![1.; 3],
            f64_output: true,
            abs_tol: 0.,
            rel_tol: 0.,
        };
        assert_eq!(j.extent(), 1);
        let w = j.compute(&r.job_scope(), 0).await.unwrap();
        assert_eq!(u64::from(w[0]) | u64::from(w[1]) << 32, 1f64.to_bits());
    }
}
