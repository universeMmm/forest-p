//! Admission and execution on one worker. A boot nonce fences grants across restarts.
use crate::protocol::*;
use forest_p::Coordinator;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
pub const IDLE_LEASE: Duration = Duration::from_secs(60);
struct Lease {
    local: Coordinator,
    grant: Grant,
    job: Arc<Job>,
    base: Hash,
    cursor: usize,
    bytes: usize,
    last: Instant,
    running: bool,
    cached: Option<(usize, Reply)>,
}
struct State {
    info: Info,
    leases: HashMap<String, Lease>,
    seen: HashMap<String, (Hash, u64)>,
}
impl State {
    fn remove(&mut self, id: &str) {
        if let Some(l) = self.leases.remove(id) {
            self.info.gpu_reserved_bytes -= l.job.gpu_memory_bytes;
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
    runtime: Coordinator,
    state: Arc<Mutex<State>>,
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
            runtime,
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
        match self.handle(call) {
            Ok(r) => r,
            Err(e) => Reply::Rejected(e),
        }
    }
    fn handle(&self, call: Call) -> Fallible<Reply> {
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
                return Ok(Reply::FragmentStored { id, end });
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
                return Ok(Reply::Prepared(grant, checkpoint.checksum));
            }
            if let Some((h, g)) = s.seen.get(&grant.id) {
                if *h != digest {
                    return Err("job ID already bound to another input or configuration".into());
                }
                if grant.generation <= *g {
                    return Ok(Reply::Unavailable("superseded grant".into()));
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
                return Ok(Reply::Unavailable("capacity changed".into()));
            }
            s.info.gpu_reserved_bytes += job.gpu_memory_bytes;
            s.info.used += 1;
            s.info.used_bytes += bytes;
            s.info.revision += 1;
            s.seen.insert(job.id.clone(), (digest, grant.generation));
            s.leases.insert(
                job.id.clone(),
                Lease {
                    local: self.runtime.subtask_scope(),
                    grant: grant.clone(),
                    job: Arc::from(job),
                    bytes,
                    base: checkpoint.checksum,
                    cursor: checkpoint.cursor,
                    last: Instant::now(),
                    cached: None,
                    running: false,
                },
            );
            return Ok(Reply::Prepared(grant, checkpoint.checksum));
        }
        let mut s = self.state.lock().unwrap();
        s.expire();
        match call {
            Call::Info => Ok(Reply::Info(s.info.clone())),
            Call::Release(g) => {
                if s.leases.get(&g.id).is_some_and(|l| l.grant == g) {
                    if s.leases[&g.id].running {
                        return Ok(Reply::Pending);
                    }
                    s.remove(&g.id);
                }
                Ok(Reply::Released)
            }
            Call::Step { grant, start } => {
                let Some(l) = s.leases.get_mut(&grant.id).filter(|l| l.grant == grant) else {
                    return Ok(Reply::Unavailable(
                        "lease expired or worker restarted".into(),
                    ));
                };
                l.last = Instant::now();
                if let Some((cursor, r)) = &l.cached
                    && *cursor == start
                {
                    return Ok(r.clone());
                }
                if l.cursor != start || start >= l.job.extent() {
                    return Err("checkpoint cursor mismatch".into());
                }
                if l.running {
                    return Ok(Reply::Pending);
                }
                l.running = true;
                let job = l.job.clone();
                let runtime = l.local.clone();
                let state = self.state.clone();
                tokio::spawn(async move {
                    let end = job.end(start);
                    let outcome = tokio::spawn(async move { job.compute(&runtime, start).await })
                        .await
                        .map_err(|e| e.to_string())
                        .and_then(|v| v)
                        .and_then(|words| {
                            Ok(Unit {
                                checksum: hash(&(&grant, start, end, &words))?,
                                grant: grant.clone(),
                                start,
                                end,
                                words,
                            })
                        });
                    let mut s = state.lock().unwrap();
                    if let Some(l) = s.leases.get_mut(&grant.id).filter(|l| l.grant == grant) {
                        l.running = false;
                        l.last = Instant::now();
                        l.cached = Some((
                            start,
                            match outcome {
                                Ok(u) => {
                                    l.cursor = end;
                                    Reply::Unit(u)
                                }
                                Err(e) => Reply::Failed(e),
                            },
                        ));
                    }
                });
                Ok(Reply::Pending)
            }
            Call::Fragment { .. } | Call::PrepareTransfer { .. } | Call::Prepare { .. } => {
                unreachable!()
            }
        }
    }
}
