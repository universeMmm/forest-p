//! A single durable scheduling authority per job. Only the holder of its local
//! file lock may change the generation or append a contiguous output prefix.
use crate::{
    protocol::*,
    transport::{CallFailure, Key, send},
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
    pub name: String,
    pub url: String,
    pub matrix_ns_per_row: u64,
    pub vector_ns_per_element: u64,
    pub link_bytes_per_ms: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub nodes: Vec<Node>,
    /// Optional atomically replaced JSON array of nodes, read at placement boundaries.
    #[serde(default)]
    pub membership_file: Option<PathBuf>,
    pub journal: PathBuf,
    pub checkpoint_ms: u64,
    pub restore_ms: u64,
    pub margin_ms: u64,
}
impl Config {
    pub fn current(&self) -> Fallible<Self> {
        let mut current = self.clone();
        if let Some(path) = &self.membership_file {
            current.nodes = serde_json::from_reader(File::open(path).map_err(err)?).map_err(err)?;
        }
        current.validate()?;
        Ok(current)
    }
    pub fn validate(&self) -> Fallible<()> {
        let mut names = std::collections::HashSet::new();
        let mut urls = std::collections::HashSet::new();
        if (self.nodes.is_empty() && self.membership_file.is_none())
            || !self.nodes.iter().all(|n| {
                !n.name.is_empty()
                    && names.insert(&n.name)
                    && urls.insert(&n.url)
                    && n.url.starts_with("http://")
                    && n.link_bytes_per_ms > 0
                    && n.matrix_ns_per_row > 0
                    && n.vector_ns_per_element > 0
            })
        {
            return Err("invalid node identities, addresses or cost profiles".into());
        }
        Ok(())
    }
    fn node(&self, name: &str) -> Fallible<&Node> {
        self.nodes
            .iter()
            .find(|n| n.name == name)
            .ok_or("grant owner missing from config".into())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlacementDecision {
    pub cursor: usize,
    pub from: Option<String>,
    pub to: String,
    pub generation: u64,
    pub stay_us: Option<u64>,
    pub move_us: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<MoveCost>,
    pub reason: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoveCost {
    pub remaining_compute_us: u64,
    pub transfer_us: u64,
    pub checkpoint_us: u64,
    pub restore_us: u64,
    pub wire_bytes: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrepareRejection {
    pub grant: Grant,
    pub checkpoint: Hash,
    pub reason: String,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct State {
    pub checkpoint: Checkpoint,
    pub owner: Option<Grant>,
    pub intent: Option<Grant>,
    pub generation: u64,
    pub decisions: Vec<PlacementDecision>,
    pub retired: Vec<Grant>,
    pub failed: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prepare_rejections: Vec<PrepareRejection>,
}
impl State {
    pub fn accept(&mut self, job: &Job, unit: Unit) -> Fallible<()> {
        if self.owner.as_ref() != Some(&unit.grant)
            || unit.start != self.checkpoint.cursor
            || unit.start >= job.extent()
            || unit.end != job.end(unit.start)
            || job.words(unit.end - unit.start) != Some(unit.words.len())
            || !unit.verify()?
        {
            return Err("result authority, range or checksum".into());
        }
        let mut words = self.checkpoint.words.clone();
        words.extend(unit.words);
        self.checkpoint = Checkpoint::new(self.checkpoint.job, unit.end, words)?;
        Ok(())
    }
    fn reject_prepare(&mut self, reason: String) -> Fallible<()> {
        let grant = self.intent.take().ok_or("no outstanding prepare")?;
        self.prepare_rejections.push(PrepareRejection {
            grant: grant.clone(),
            checkpoint: self.checkpoint.checksum,
            reason,
        });
        self.retired.push(grant);
        Ok(())
    }
    fn rejected_here(&self, info: &Info) -> bool {
        self.prepare_rejections.iter().rev().any(|r| {
            r.checkpoint == self.checkpoint.checksum
                && r.grant.node == info.node
                && r.grant.boot == info.boot
        })
    }
    fn prepared(&mut self, g: &Grant, checksum: Hash) -> Fallible<()> {
        if self.intent.as_ref() != Some(g) || checksum != self.checkpoint.checksum {
            return Err("unexpected prepare receipt".into());
        }
        if let Some(old) = self.owner.replace(g.clone()) {
            self.retired.push(old)
        }
        self.intent = None;
        Ok(())
    }
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
struct Journal {
    key: Key,
    _lock: File,
    path: PathBuf,
}
fn journal_stem(job: &Job) -> Fallible<String> {
    Ok(hash(&job.id)?.iter().map(|b| format!("{b:02x}")).collect())
}
fn decode_state(bytes: &[u8], key: &Key, job: &Job) -> Fallible<State> {
    let (sum, s): (Hash, State) = serde_json::from_slice(bytes).map_err(err)?;
    if !key.verify_journal(&s, &sum)? {
        return Err("journal checksum".into());
    }
    s.checkpoint.verify(job, hash(job)?)?;
    Ok(s)
}
/// Read the last atomically published, authenticated checkpoint without taking ownership.
pub fn inspect(cfg: &Config, key: &Key, job: &Job) -> Fallible<State> {
    inspect_optional(cfg, key, job)?.ok_or_else(|| "job has no journal".into())
}
pub(crate) fn inspect_optional(cfg: &Config, key: &Key, job: &Job) -> Fallible<Option<State>> {
    let path = cfg.journal.join(format!("{}.json", journal_stem(job)?));
    match fs::read(path) {
        Ok(bytes) => decode_state(&bytes, key, job).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err(e)),
    }
}
impl Journal {
    fn open(dir: &Path, job: &Job, key: &Key) -> Fallible<(Self, State)> {
        fs::create_dir_all(dir).map_err(err)?;
        let stem = journal_stem(job)?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(format!("{stem}.lock")))
            .map_err(err)?;
        file.try_lock()
            .map_err(|e| format!("journal already in use or unavailable: {e}"))?;
        let j = Self {
            key: key.clone(),
            _lock: file,
            path: dir.join(format!("{stem}.json")),
        };
        let digest = hash(job)?;
        let state = match fs::read(&j.path) {
            Ok(bytes) => decode_state(&bytes, key, job)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let s = State {
                    checkpoint: Checkpoint::new(digest, 0, vec![])?,
                    owner: None,
                    intent: None,
                    generation: 0,
                    decisions: vec![],
                    retired: vec![],
                    failed: None,
                    prepare_rejections: vec![],
                };
                j.save(&s)?;
                s
            }
            Err(e) => return Err(err(e)),
        };
        Ok((j, state))
    }
    fn save(&self, s: &State) -> Fallible<()> {
        let tmp = self.path.with_extension("new");
        let mut f = File::create(&tmp).map_err(err)?;
        serde_json::to_writer(&mut f, &(self.key.sign_journal(s)?, s)).map_err(err)?;
        f.flush().map_err(err)?;
        f.sync_all().map_err(err)?;
        fs::rename(&tmp, &self.path).map_err(err)?;
        File::open(self.path.parent().unwrap())
            .and_then(|f| f.sync_all())
            .map_err(err)
    }
}
fn capable(i: &Info, j: &Job, bytes: usize) -> bool {
    j.fits(i, bytes)
}
fn available(i: &Info, bytes: usize) -> bool {
    i.used < i.slots && i.bytes.saturating_sub(i.used_bytes) >= bytes
}
fn compute_us(n: &Node, i: &Info, j: &Job, start: usize, own: bool) -> u64 {
    let (units, rate) = match &j.work {
        Work::Matrix { .. } => (j.extent() - start, n.matrix_ns_per_row),
        Work::Add { .. } | Work::Binary { .. } => (j.extent() - start, n.vector_ns_per_element),
        Work::Dot { a, .. } => (a.len(), n.vector_ns_per_element),
    };
    let others = i.used.saturating_sub(usize::from(own)) as u64;
    (units as u64)
        .saturating_mul(rate)
        .div_ceil(1000)
        .saturating_mul(1 + others)
}
fn moving_cost(cfg: &Config, n: &Node, wire: usize, has_owner: bool) -> u64 {
    (wire as u64)
        .saturating_mul(1000)
        .div_ceil(n.link_bytes_per_ms)
        .saturating_add(if has_owner {
            cfg.checkpoint_ms
                .saturating_add(cfg.restore_ms)
                .saturating_mul(1000)
        } else {
            0
        })
}
fn worth(stay: u64, moving: u64, margin: u64) -> bool {
    moving.saturating_add(margin) < stay
}
async fn inventory(cfg: &Config, key: &Key) -> Fallible<Vec<(usize, Info)>> {
    let mut tasks = tokio::task::JoinSet::new();
    for (ix, n) in cfg.nodes.iter().enumerate() {
        let n = n.clone();
        let k = key.clone();
        tasks.spawn(async move {
            match send(&n.url, &k, &Call::Info).await {
                Ok(Reply::Info(i)) if i.node == n.name => Ok(Some((ix, i))),
                Err(CallFailure::Unreachable(_)) => Ok(None),
                Err(CallFailure::Protocol(e)) => Err(format!("node {}: {e}", n.name)),
                _ => Err(format!(
                    "invalid capabilities or node identity at {}",
                    n.url
                )),
            }
        });
    }
    let mut view = Vec::new();
    while let Some(item) = tasks.join_next().await {
        if let Some(i) = item.map_err(err)?? {
            view.push(i)
        }
    }
    view.sort_by_key(|p| p.0);
    Ok(view)
}
#[derive(Debug, Serialize)]
pub struct Candidate {
    pub node: String,
    pub reason: &'static str,
    pub info: Option<Info>,
    pub expected_compute_us: Option<u64>,
}
fn exclusion(info: &Info, job: &Job, bytes: usize) -> Option<&'static str> {
    if !job.has_operator(info) {
        Some("missing_operator_implementation")
    } else if job.device == Device::Metal && info.metal.is_none() {
        Some("missing_device")
    } else if job
        .required_adapter
        .as_ref()
        .is_some_and(|a| Some(a) != info.metal.as_ref())
    {
        Some("adapter_mismatch")
    } else if !capable(info, job, bytes) {
        Some("capacity_below_requirement")
    } else if !available(info, bytes)
        || info
            .gpu_budget_bytes
            .saturating_sub(info.gpu_reserved_bytes)
            < job.gpu_memory_bytes
    {
        Some("temporarily_full")
    } else {
        None
    }
}
pub async fn explain(cfg: &Config, key: &Key, job: &Job) -> Fallible<Vec<Candidate>> {
    let cfg = cfg.current()?;
    let bytes = job.validate()?;
    let view = inventory(&cfg, key)
        .await?
        .into_iter()
        .collect::<std::collections::HashMap<_, _>>();
    Ok(cfg
        .nodes
        .iter()
        .enumerate()
        .map(|(index, n)| {
            let info = view.get(&index);
            let reason = info.map_or("unreachable", |i| {
                exclusion(i, job, bytes).unwrap_or("eligible")
            });
            Candidate {
                node: n.name.clone(),
                reason,
                info: info.cloned(),
                expected_compute_us: info
                    .filter(|_| reason == "eligible")
                    .map(|i| compute_us(n, i, job, 0, false)),
            }
        })
        .collect())
}
async fn cleanup(s: &mut State, cfg: &Config, key: &Key) -> bool {
    let mut changed = false;
    let mut pending = vec![];
    for g in s.retired.drain(..) {
        let ok = if let Ok(n) = cfg.node(&g.node) {
            matches!(
                send(&n.url, key, &Call::Release(g.clone())).await,
                Ok(Reply::Released)
            )
        } else {
            false
        };
        if ok { changed = true } else { pending.push(g) }
    }
    s.retired = pending;
    changed
}
pub async fn run(cfg: &Config, key: &Key, job: Job) -> Fallible<Checkpoint> {
    cfg.current()?;
    let bytes = job.validate()?;
    let wire_job = serde_json::to_vec(&job).map_err(err)?.len();
    let max_checkpoint = job
        .words(job.extent())
        .ok_or("output size")?
        .saturating_mul(11);
    if wire_job.saturating_add(max_checkpoint).saturating_add(4096) > crate::fragments::MAX {
        return Err("serialized job and checkpoint exceed transport capacity".into());
    }
    if job.words(job.grain.min(job.extent())).is_none_or(|words| {
        words.saturating_mul(11).saturating_add(4096) > crate::transport::WIRE_LIMIT
    }) {
        return Err("coarse result exceeds reply budget; select a smaller grain".into());
    }
    let (journal, mut s) = Journal::open(&cfg.journal, &job, key)?;
    loop {
        let snapshot = cfg.current()?;
        let cfg = &snapshot;
        if cleanup(&mut s, cfg, key).await {
            journal.save(&s)?
        }
        if let Some(e) = &s.failed {
            return Err(e.clone());
        }
        if s.checkpoint.cursor == job.extent() {
            if let Some(g) = s.owner.take() {
                s.retired.push(g);
                journal.save(&s)?;
                continue;
            }
            return Ok(s.checkpoint);
        }
        if cfg.nodes.is_empty() {
            tokio::time::sleep(Duration::from_millis(250)).await;
            continue;
        }
        let view = inventory(cfg, key).await?;
        if let Some(g) = s.intent.clone() {
            if let Some((ix, i)) = view
                .iter()
                .find(|(_, i)| i.node == g.node && i.boot == g.boot)
            {
                let msg = Call::Prepare {
                    grant: g.clone(),
                    revision: i.revision,
                    job: Box::new(job.clone()),
                    checkpoint: s.checkpoint.clone(),
                };
                match send(&cfg.nodes[*ix].url, key, &msg).await {
                    Ok(Reply::Prepared(r, d)) => {
                        s.prepared(&r, d)?;
                        journal.save(&s)?;
                        continue;
                    }
                    Ok(Reply::Unavailable(_)) => {}
                    Ok(Reply::Rejected(e) | Reply::Failed(e)) => {
                        s.reject_prepare(e)?;
                        journal.save(&s)?;
                        continue;
                    }
                    Err(CallFailure::Protocol(e)) => return Err(e),
                    Err(CallFailure::Unreachable(_)) => {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    _ => return Err("unexpected prepare reply".into()),
                }
            }
            // A lost prepare acknowledgement may leave an idle reservation. Explicit
            // cleanup and worker TTL retire it; only a journaled owner can publish.
            s.retired.push(g);
            s.intent = None;
            journal.save(&s)?;
            continue;
        }
        let owner = s.owner.clone();
        let owner_view = owner.as_ref().and_then(|g| {
            view.iter()
                .find(|(_, i)| i.node == g.node && i.boot == g.boot)
        });
        let stay = owner_view
            .map(|(ix, i)| compute_us(&cfg.nodes[*ix], i, &job, s.checkpoint.cursor, true));
        let wire = wire_job.saturating_add(serde_json::to_vec(&s.checkpoint).map_err(err)?.len());
        let best = view
            .iter()
            .filter(|(_, i)| {
                exclusion(i, &job, bytes).is_none()
                    && !s.rejected_here(i)
                    && !owner
                        .as_ref()
                        .is_some_and(|g| g.node == i.node && g.boot == i.boot)
            })
            .map(|(ix, i)| {
                let n = &cfg.nodes[*ix];
                let cost = compute_us(n, i, &job, s.checkpoint.cursor, false)
                    .saturating_add(moving_cost(cfg, n, wire, owner.is_some()));
                (cost, *ix, i)
            })
            .min_by_key(|(cost, ix, info)| {
                (
                    *cost,
                    job.device == Device::Cpu && info.metal.is_some(),
                    *ix,
                )
            });
        if let Some((cost, ix, i)) = best
            && stay.is_none_or(|v| worth(v, cost, cfg.margin_ms.saturating_mul(1000)))
        {
            s.generation = s.generation.checked_add(1).ok_or("generation exhausted")?;
            let g = Grant {
                id: job.id.clone(),
                job: s.checkpoint.job,
                generation: s.generation,
                node: i.node.clone(),
                boot: i.boot,
            };
            s.decisions.push(PlacementDecision {
                cursor: s.checkpoint.cursor,
                from: owner.as_ref().map(|g| g.node.clone()),
                to: i.node.clone(),
                generation: s.generation,
                stay_us: stay,
                move_us: cost,
                cost: Some(MoveCost {
                    remaining_compute_us: compute_us(
                        &cfg.nodes[ix],
                        i,
                        &job,
                        s.checkpoint.cursor,
                        false,
                    ),
                    transfer_us: moving_cost(cfg, &cfg.nodes[ix], wire, false),
                    checkpoint_us: if owner.is_some() {
                        cfg.checkpoint_ms.saturating_mul(1000)
                    } else {
                        0
                    },
                    restore_us: if owner.is_some() {
                        cfg.restore_ms.saturating_mul(1000)
                    } else {
                        0
                    },
                    wire_bytes: wire,
                }),
                reason: if owner.is_none() {
                    "admission"
                } else if stay.is_none() {
                    "owner_unreachable"
                } else {
                    "checkpoint_cost"
                }
                .into(),
            });
            s.intent = Some(g);
            journal.save(&s)?;
            continue;
        }
        if let Some(g) = owner
            && owner_view.is_some()
        {
            let n = cfg.node(&g.node)?;
            let call = Call::Step {
                grant: g.clone(),
                start: s.checkpoint.cursor,
            };
            // A running unit is polled without reconsidering its placement.
            loop {
                match send(&n.url, key, &call).await {
                    Ok(Reply::Unit(u)) => {
                        s.accept(&job, u)?;
                        journal.save(&s)?;
                        break;
                    }
                    Ok(Reply::Pending) => tokio::time::sleep(Duration::from_millis(25)).await,
                    Ok(Reply::Unavailable(_)) => {
                        s.retired.push(s.owner.take().unwrap());
                        journal.save(&s)?;
                        break;
                    }
                    Ok(Reply::Failed(e)) => {
                        s.failed = Some(e.clone());
                        s.retired.push(s.owner.take().unwrap());
                        journal.save(&s)?;
                        break;
                    }
                    Ok(Reply::Rejected(e)) => return Err(e),
                    Err(CallFailure::Protocol(e)) => return Err(e),
                    Err(CallFailure::Unreachable(_)) => {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        break;
                    }
                    _ => return Err("unexpected step reply".into()),
                }
            }
            continue;
        }
        if view.len() == cfg.nodes.len() && view.iter().all(|(_, i)| !capable(i, &job, bytes)) {
            return Err("no compatible node or per-node capacity for this job".into());
        }
        if view.len() == cfg.nodes.len()
            && view
                .iter()
                .all(|(_, i)| !capable(i, &job, bytes) || s.rejected_here(i))
        {
            let reason = s
                .prepare_rejections
                .last()
                .map(|r| r.reason.as_str())
                .unwrap_or("unknown");
            return Err(format!(
                "all eligible workers rejected checkpoint preparation: {reason}"
            ));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}
