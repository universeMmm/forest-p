//! A single durable scheduling authority per job. Only the holder of its local
//! file lock may change the generation or append a contiguous output prefix.
use crate::{
    protocol::*,
    transport::{CallFailure, Connection, Key, PREPARE_ENCODERS, PreparedRequest},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    future::Future,
    io::{BufReader, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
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
            let members = BufReader::new(File::open(path).map_err(err)?);
            current.nodes = serde_json::from_reader(members).map_err(err)?;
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
    fn uses_node(&self, name: &str) -> bool {
        self.owner
            .iter()
            .chain(&self.intent)
            .any(|grant| grant.node == name)
    }

    pub fn accept(&mut self, job: &Job, unit: Unit) -> Fallible<()> {
        self.check_unit(job, &unit)?;
        self.append_unit(unit)
    }

    fn check_unit(&self, job: &Job, unit: &Unit) -> Fallible<()> {
        if self.owner.as_ref() != Some(&unit.grant)
            || unit.start != self.checkpoint.cursor
            || unit.start >= job.extent()
            || unit.end != job.end(unit.start)
            || job.words(unit.end - unit.start) != Some(unit.words.len())
        {
            return Err("result authority, range or checksum".into());
        }
        Ok(())
    }

    fn append_unit(&mut self, unit: Unit) -> Fallible<()> {
        if !unit.verify()? {
            return Err("result authority, range or checksum".into());
        }
        self.checkpoint.append(unit.end, unit.words)
    }

    fn retire_completed_owner(&mut self, extent: usize) -> bool {
        if self.checkpoint.cursor == extent
            && self.failed.is_none()
            && let Some(grant) = self.owner.take()
        {
            self.retired.push(grant);
            return true;
        }
        false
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
    _graph_lock: Option<Arc<File>>,
    path: PathBuf,
}
// `[`, the longest JSON array of digest bytes, and the comma.
const JOURNAL_PREFIX_BYTES: usize = 4 * std::mem::size_of::<Hash>() + 3;
const MAX_WORD_JSON_BYTES: usize = 11; // Ten decimal digits and a comma.
fn journal_stem(job: &Job) -> Fallible<String> {
    Ok(hash(&job.id)?.iter().map(|b| format!("{b:02x}")).collect())
}
fn decode_authenticated_state(bytes: Vec<u8>, key: &Key) -> Fallible<State> {
    let (sum, s): (Hash, State) = serde_json::from_slice(&bytes).map_err(err)?;
    drop(bytes);
    if !key.verify_journal(&s, &sum)? {
        return Err("journal checksum".into());
    }
    Ok(s)
}
/// Read the last atomically published, authenticated checkpoint without taking ownership.
pub fn inspect(cfg: &Config, key: &Key, job: &Job) -> Fallible<State> {
    inspect_optional(cfg, key, job)?.ok_or_else(|| "job has no journal".into())
}
pub(crate) fn inspect_optional(cfg: &Config, key: &Key, job: &Job) -> Fallible<Option<State>> {
    let path = cfg.journal.join(format!("{}.json", journal_stem(job)?));
    match fs::read(path) {
        Ok(bytes) => {
            let state = decode_authenticated_state(bytes, key)?;
            state.checkpoint.verify(job, hash(job)?)?;
            Ok(Some(state))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err(e)),
    }
}
impl Journal {
    fn open(dir: &Path, job: &Job, key: &Key, digest: Hash) -> Fallible<(Self, State)> {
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
            _graph_lock: None,
            path: dir.join(format!("{stem}.json")),
        };
        let state = match fs::read(&j.path) {
            Ok(bytes) => {
                let state = decode_authenticated_state(bytes, key)?;
                state.checkpoint.verify(job, digest)?;
                state
            }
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
        let mut file = File::create(&tmp).map_err(err)?;
        // Reserve space for the tag so we can serialize and sign the state in one pass.
        file.seek(SeekFrom::Start(JOURNAL_PREFIX_BYTES as u64))
            .map_err(err)?;
        let buffer_bytes = s
            .checkpoint
            .words
            .len()
            .saturating_mul(MAX_WORD_JSON_BYTES)
            .clamp(8 * 1024, 64 * 1024);
        let tag = self.key.write_journal_body(&mut file, s, buffer_bytes)?;
        file.write_all(b"]").map_err(err)?;
        let mut prefix = [b' '; JOURNAL_PREFIX_BYTES];
        prefix[0] = b'[';
        prefix[JOURNAL_PREFIX_BYTES - 1] = b',';
        serde_json::to_writer(&mut prefix[1..JOURNAL_PREFIX_BYTES - 1], &tag).map_err(err)?;
        file.rewind().map_err(err)?;
        file.write_all(&prefix).map_err(err)?;
        file.sync_all().map_err(err)?;
        drop(file);
        crate::publish::replace(&tmp, &self.path).map_err(err)
    }
}

static JOURNAL_ADMISSIONS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
static JOURNAL_WRITERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

struct JournaledState {
    journal: Arc<Journal>,
    state: Option<State>,
    pending: Option<tokio::task::JoinHandle<Fallible<JournalTask>>>,
}

struct JournalTask {
    state: State,
    prepared: Option<Fallible<PreparedRequest>>,
}

impl JournaledState {
    fn new(journal: Journal, state: State) -> Self {
        Self {
            journal: Arc::new(journal),
            state: Some(state),
            pending: None,
        }
    }

    fn state(&mut self) -> &mut State {
        self.state
            .as_mut()
            .expect("journal task must be joined before accessing state")
    }

    async fn finish_task(&mut self) -> Fallible<Option<Fallible<PreparedRequest>>> {
        let Some(task) = &mut self.pending else {
            return Ok(None);
        };
        // Keep ownership of the handle if the current waiter is cancelled.
        let result = task.await;
        self.pending = None;
        let JournalTask { state, prepared } = result.map_err(err)??;
        self.state = Some(state);
        Ok(prepared)
    }

    async fn save(&mut self, unit: Option<(Unit, usize)>) -> Fallible<()> {
        let permit = JOURNAL_WRITERS.acquire().await.map_err(err)?;
        self.start_write(unit, permit);
        drop(self.finish_task().await?);
        Ok(())
    }

    async fn commit_unit(&mut self, job: &Job, unit: Unit) -> Fallible<()> {
        self.state().check_unit(job, &unit)?;
        self.save(Some((unit, job.extent()))).await
    }

    fn start_write(
        &mut self,
        unit: Option<(Unit, usize)>,
        permit: tokio::sync::SemaphorePermit<'static>,
    ) {
        let journal = self.journal.clone();
        let mut state = self.state.take().expect("only one task per journal");
        self.pending = Some(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if let Some((unit, extent)) = unit {
                state.append_unit(unit)?;
                state.retire_completed_owner(extent);
            }
            journal.save(&state)?;
            Ok(JournalTask {
                state,
                prepared: None,
            })
        }));
    }

    async fn encode_prepare(
        &mut self,
        job: &Arc<Job>,
        grant: &Grant,
        revision: u64,
    ) -> Fallible<PreparedRequest> {
        let permit = PREPARE_ENCODERS.acquire().await.map_err(err)?;
        self.start_prepare(job.clone(), grant.clone(), revision, permit);
        self.finish_task().await?.expect("prepare encoding result")
    }

    fn start_prepare(
        &mut self,
        job: Arc<Job>,
        grant: Grant,
        revision: u64,
        permit: tokio::sync::SemaphorePermit<'static>,
    ) {
        let journal = self.journal.clone();
        let state = self.state.take().expect("only one task per journal");
        self.pending = Some(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _journal = journal;
            let prepared = PreparedRequest::encode(&grant, revision, &job, &state.checkpoint);
            // Return the checkpoint even if encoding failed so cancellation can retire the intent.
            Ok(JournalTask {
                state,
                prepared: Some(prepared),
            })
        }));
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

fn json_len(value: &impl Serialize) -> Fallible<usize> {
    #[derive(Default)]
    struct Counter(usize);

    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut counter = Counter::default();
    serde_json::to_writer(&mut counter, value).map_err(err)?;
    Ok(counter.0)
}

#[derive(Default)]
struct CheckpointWireSize {
    word_count: usize,
    word_bytes: usize,
}

impl CheckpointWireSize {
    fn measure(&mut self, checkpoint: &Checkpoint) -> Fallible<usize> {
        // The scheduler only appends checkpoint words in a run. Account for a
        // comma per word, then subtract the one preceding the first word.
        self.word_bytes += checkpoint.words[self.word_count..]
            .iter()
            .map(|word| word.checked_ilog10().unwrap_or(0) as usize + 2)
            .sum::<usize>();
        self.word_count = checkpoint.words.len();
        let metadata = Checkpoint {
            words: Vec::new(),
            ..*checkpoint
        };
        Ok(json_len(&metadata)? + self.word_bytes.saturating_sub(1))
    }
}

const PEER_RETRY: Duration = Duration::from_secs(1);
const UNIT_POLL_INTERVAL: Duration = Duration::from_millis(25);
const CANCEL_RELEASE_BUDGET: Duration = Duration::from_secs(1);

struct Peer {
    connection: Arc<Connection>,
    retry_after: Option<tokio::time::Instant>,
    needs_inventory: bool,
}

impl Peer {
    fn new(url: &str) -> Self {
        Self {
            connection: Arc::new(Connection::new(url)),
            retry_after: None,
            needs_inventory: false,
        }
    }

    fn can_probe(&self) -> bool {
        self.retry_after
            .is_none_or(|at| tokio::time::Instant::now() >= at)
    }

    fn defer_probe(&mut self) {
        self.retry_after = Some(tokio::time::Instant::now() + PEER_RETRY);
    }
}

type Connections = HashMap<String, Peer>;

fn update_connections(peers: &mut Connections, cfg: &Config) {
    if peers.len() == cfg.nodes.len() && cfg.nodes.iter().all(|node| peers.contains_key(&node.url))
    {
        return;
    }
    // A membership edit retains unchanged peers and closes removed addresses.
    *peers = cfg
        .nodes
        .iter()
        .map(|n| {
            let peer = peers.remove(&n.url).unwrap_or_else(|| Peer::new(&n.url));
            (n.url.clone(), peer)
        })
        .collect();
}

struct PendingProbe {
    name: String,
    connection: Arc<Connection>,
    task: tokio::task::AbortHandle,
}

#[derive(Default)]
struct Inventory {
    pending: HashMap<String, PendingProbe>,
    tasks: tokio::task::JoinSet<(String, Result<Reply, CallFailure>)>,
}

impl Inventory {
    async fn scan(
        &mut self,
        cfg: &Config,
        key: &Key,
        peers: &mut Connections,
        required: Option<&Grant>,
        should_probe: impl Fn(&Node) -> bool,
    ) -> Fallible<Vec<(usize, Info)>> {
        let nodes: HashMap<_, _> = cfg
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.url.as_str(), (index, node)))
            .collect();
        self.pending.retain(|url, probe| {
            let current = nodes.get(url.as_str()).is_some_and(|(_, node)| {
                node.name == probe.name
                    && Arc::ptr_eq(&peers[url].connection, &probe.connection)
                    && peers[url].can_probe()
                    && should_probe(node)
            });
            if !current {
                probe.task.abort();
            }
            current
        });
        let mut started = HashSet::new();
        for node in &cfg.nodes {
            let peer = &peers[&node.url];
            if !self.pending.contains_key(&node.url) && peer.can_probe() && should_probe(node) {
                let (url, key, connection) =
                    (node.url.clone(), key.clone(), peer.connection.clone());
                let task = self.tasks.spawn(async move {
                    let reply = connection.send(&key, &Call::Info).await;
                    (url, reply)
                });
                started.insert(task.id());
                self.pending.insert(
                    node.url.clone(),
                    PendingProbe {
                        name: node.name.clone(),
                        connection: peer.connection.clone(),
                        task,
                    },
                );
            }
        }

        let mut view = Vec::new();
        let mut grace = None;
        while !self.pending.is_empty() {
            let next = if let Some(deadline) = grace {
                if let Some(ready) = self.tasks.try_join_next_with_id() {
                    Some(ready)
                } else if started.is_empty() {
                    break;
                } else {
                    match tokio::time::timeout_at(deadline, self.tasks.join_next_with_id()).await {
                        Ok(reply) => reply,
                        Err(_) => break,
                    }
                }
            } else {
                self.tasks.join_next_with_id().await
            };
            let Some(item) = next else { break };
            let (id, (url, reply)) = match item {
                Ok(reply) => reply,
                Err(error) if error.is_cancelled() => {
                    started.remove(&error.id());
                    self.pending
                        .retain(|_, probe| probe.task.id() != error.id());
                    continue;
                }
                Err(error) => return Err(err(error)),
            };
            started.remove(&id);
            // A reply from a removed endpoint must not remove its replacement.
            if self
                .pending
                .get(&url)
                .is_none_or(|probe| probe.task.id() != id)
            {
                continue;
            }
            self.pending.remove(&url);
            let (index, node) = nodes[url.as_str()];
            let peer = peers.get_mut(&url).unwrap();
            match reply {
                Ok(Reply::Info(info)) if info.node == node.name => {
                    peer.retry_after = None;
                    peer.needs_inventory = false;
                    if required
                        .is_some_and(|grant| grant.node == info.node && grant.boot == info.boot)
                    {
                        // Only new alternatives get a grace period. An older slow probe
                        // can finish in a later round without delaying each committed unit.
                        grace = Some(tokio::time::Instant::now() + UNIT_POLL_INTERVAL);
                    }
                    view.push((index, info));
                }
                Err(CallFailure::Unreachable(_)) => peer.defer_probe(),
                Err(CallFailure::Protocol(e)) => return Err(format!("node {}: {e}", node.name)),
                _ => {
                    return Err(format!(
                        "invalid capabilities or node identity at {}",
                        node.url
                    ));
                }
            }
        }
        // Placement diagnostics merge replies with the configured nodes by index.
        view.sort_by_key(|p| p.0);
        Ok(view)
    }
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
    Ok(PlacementInventory::load(cfg, key)
        .await?
        .explain(job, bytes))
}

/// Share one membership and worker capability snapshot across a placement report.
pub(crate) struct PlacementInventory(Vec<(Node, Option<Info>)>);

impl PlacementInventory {
    pub(crate) async fn load(cfg: Config, key: &Key) -> Fallible<Self> {
        let mut peers = Connections::new();
        update_connections(&mut peers, &cfg);
        let mut replies = Inventory::default()
            .scan(&cfg, key, &mut peers, None, |_| true)
            .await?
            .into_iter()
            .peekable();
        Ok(Self(
            cfg.nodes
                .into_iter()
                .enumerate()
                .map(|(index, node)| {
                    let info = replies
                        .next_if(|(slot, _)| *slot == index)
                        .map(|(_, info)| info);
                    (node, info)
                })
                .collect(),
        ))
    }

    pub(crate) fn explain(&self, job: &Job, bytes: usize) -> Vec<Candidate> {
        self.0
            .iter()
            .map(|(node, info)| {
                let info = info.as_ref();
                let reason = info.map_or("unreachable", |i| {
                    exclusion(i, job, bytes).unwrap_or("eligible")
                });
                Candidate {
                    node: node.name.clone(),
                    reason,
                    info: info.cloned(),
                    expected_compute_us: info
                        .filter(|_| reason == "eligible")
                        .map(|i| compute_us(node, i, job, 0, false)),
                }
            })
            .collect()
    }
}

struct RetirementReply {
    url: String,
    connection: Arc<Connection>,
    confirmed: HashSet<Grant>,
    unreachable: bool,
    unconfirmed: bool,
}

#[derive(Default)]
struct Retirements {
    tasks: tokio::task::JoinSet<RetirementReply>,
    in_flight: HashSet<String>,
}

impl Retirements {
    fn start(
        &mut self,
        s: &State,
        cfg: &Config,
        key: &Key,
        peers: &Connections,
        wait_for_unit: bool,
    ) {
        let mut groups: HashMap<&str, Vec<_>> = HashMap::new();
        for grant in &s.retired {
            // Reserve the owner and prepare target for execution RPCs.
            if s.uses_node(&grant.node) {
                continue;
            }
            if let Ok(node) = cfg.node(&grant.node)
                && peers[&node.url].can_probe()
                && !peers[&node.url].needs_inventory
                && !self.in_flight.contains(&node.url)
            {
                groups.entry(&node.url).or_default().push(grant.clone());
            }
        }
        for (url, grants) in groups {
            self.in_flight.insert(url.to_owned());
            let mut reply = RetirementReply {
                url: url.to_owned(),
                connection: peers[url].connection.clone(),
                confirmed: HashSet::new(),
                unreachable: false,
                unconfirmed: false,
            };
            let key = key.clone();
            self.tasks.spawn(async move {
                for grant in grants {
                    let call = Call::Release(grant.clone());
                    let result = loop {
                        let result = reply.connection.send(&key, &call).await;
                        if wait_for_unit && matches!(result, Ok(Reply::Pending)) {
                            tokio::time::sleep(UNIT_POLL_INTERVAL).await;
                        } else {
                            break result;
                        }
                    };
                    match result {
                        Ok(Reply::Released) => {
                            reply.confirmed.insert(grant);
                        }
                        Err(CallFailure::Unreachable(_)) => {
                            reply.unreachable = true;
                            break;
                        }
                        _ => reply.unconfirmed = true,
                    }
                }
                reply
            });
        }
    }

    fn record(&mut self, s: &mut State, peers: &mut Connections, reply: RetirementReply) -> bool {
        self.in_flight.remove(&reply.url);
        if (reply.unreachable || reply.unconfirmed)
            && let Some(peer) = peers.get_mut(&reply.url)
            && Arc::ptr_eq(&peer.connection, &reply.connection)
        {
            // An unconfirmed release must not keep the endpoint out of inventory.
            peer.needs_inventory = true;
            if reply.unreachable {
                peer.defer_probe();
            }
        }
        let count = s.retired.len();
        if !reply.confirmed.is_empty() {
            s.retired.retain(|grant| !reply.confirmed.contains(grant));
        }
        s.retired.len() != count
    }
}
struct JobAdmission {
    job: Arc<Job>,
    snapshot: Config,
    bytes: usize,
    wire_job: usize,
    progress: JournaledState,
}

async fn admit_job(
    cfg: &Config,
    key: &Key,
    job: Job,
    graph_lock: Option<Arc<File>>,
    permit: tokio::sync::SemaphorePermit<'static>,
) -> Fallible<JobAdmission> {
    let (source, key) = (cfg.clone(), key.clone());
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let snapshot = source.current()?;
        let bytes = job.validate()?;
        let (digest, wire_job) = hash_with_len(&job)?;
        let max_checkpoint = job
            .words(job.extent())
            .ok_or("output size")?
            .saturating_mul(MAX_WORD_JSON_BYTES);
        if wire_job.saturating_add(max_checkpoint).saturating_add(4096) > crate::fragments::MAX {
            return Err("serialized job and checkpoint exceed transport capacity".into());
        }
        if job.words(job.grain.min(job.extent())).is_none_or(|words| {
            words
                .saturating_mul(MAX_WORD_JSON_BYTES)
                .saturating_add(4096)
                > crate::transport::WIRE_LIMIT
        }) {
            return Err("coarse result exceeds reply budget; select a smaller grain".into());
        }
        let (mut journal, state) = Journal::open(&source.journal, &job, &key, digest)?;
        journal._graph_lock = graph_lock;
        Ok(JobAdmission {
            job: Arc::new(job),
            snapshot,
            bytes,
            wire_job,
            progress: JournaledState::new(journal, state),
        })
    })
    .await
    .map_err(err)?
}

/// Return a verified, complete checkpoint for the validated job.
pub async fn run(cfg: &Config, key: &Key, job: Job) -> Fallible<Checkpoint> {
    run_job_until_cancelled(cfg, key, job, None, std::future::pending()).await
}

pub(crate) async fn run_job_until_cancelled(
    cfg: &Config,
    key: &Key,
    job: Job,
    graph_lock: Option<Arc<File>>,
    cancelled: impl Future<Output = ()>,
) -> Fallible<Checkpoint> {
    // Cooperative cancellation must recover any previously persisted lease before retiring it.
    // A dropped caller leaves the job and graph locks with the blocking operation.
    let permit = JOURNAL_ADMISSIONS.acquire().await.map_err(err)?;
    let JobAdmission {
        job,
        mut snapshot,
        bytes,
        wire_job,
        mut progress,
    } = admit_job(cfg, key, job, graph_lock, permit).await?;
    tokio::select! {
        biased;
        _ = cancelled => {
            drop(progress.finish_task().await?);
            retire_cancelled(&snapshot, &mut progress).await?;
            Err("job cancelled".into())
        }
        result = schedule_job(cfg, &mut snapshot, &job, bytes, wire_job, &mut progress) => {
            result?;
            Ok(progress.state.take().unwrap().checkpoint)
        }
    }
}

async fn retire_cancelled(cfg: &Config, progress: &mut JournaledState) -> Fallible<()> {
    let s = progress.state();
    s.retired.extend(s.owner.take());
    s.retired.extend(s.intent.take());
    if s.retired.is_empty() {
        return Ok(());
    }
    // Persist the revoked authority before sending any release so a replay uses a new grant.
    progress.save(None).await?;
    let mut peers = Connections::new();
    update_connections(&mut peers, cfg);
    let mut retirements = Retirements::default();
    let key = progress.journal.key.clone();
    retirements.start(progress.state(), cfg, &key, &peers, true);
    let deadline = tokio::time::Instant::now() + CANCEL_RELEASE_BUDGET;
    let mut cleaned = false;
    while let Ok(Some(reply)) =
        tokio::time::timeout_at(deadline, retirements.tasks.join_next()).await
    {
        if let Ok(reply) = reply {
            cleaned |= retirements.record(progress.state(), &mut peers, reply);
        }
    }
    if cleaned {
        progress.save(None).await?;
    }
    Ok(())
}

async fn schedule_job(
    cfg: &Config,
    snapshot: &mut Config,
    job: &Arc<Job>,
    bytes: usize,
    wire_job: usize,
    progress: &mut JournaledState,
) -> Fallible<()> {
    let key = progress.journal.key.clone();
    let mut checkpoint_wire = CheckpointWireSize::default();
    let mut peers = Connections::new();
    let mut retirements = Retirements::default();
    let mut inventory = Inventory::default();
    loop {
        *snapshot = cfg.current()?;
        let cfg = &*snapshot;
        update_connections(&mut peers, cfg);
        let mut cleaned = false;
        while let Some(reply) = retirements.tasks.try_join_next() {
            cleaned |= retirements.record(progress.state(), &mut peers, reply.map_err(err)?);
        }
        // Older journals may have published a final checkpoint before retiring its owner.
        let retired_owner = progress.state().retire_completed_owner(job.extent());
        if cleaned || retired_owner {
            progress.save(None).await?;
        }
        let s = progress.state();
        retirements.start(s, cfg, &key, &peers, false);
        if s.checkpoint.cursor == job.extent() || s.failed.is_some() {
            // Drain the last cleanup attempts before closing this job's journal.
            let mut cleaned = false;
            while let Some(reply) = retirements.tasks.join_next().await {
                cleaned |= retirements.record(progress.state(), &mut peers, reply.map_err(err)?);
            }
            if cleaned {
                progress.save(None).await?;
            }
            return progress.state().failed.clone().map_or(Ok(()), Err);
        }
        let view = inventory
            .scan(
                cfg,
                &key,
                &mut peers,
                s.intent.as_ref().or(s.owner.as_ref()),
                |node| s.uses_node(&node.name) || !retirements.in_flight.contains(&node.url),
            )
            .await?;
        if cfg.nodes.is_empty() {
            tokio::time::sleep(Duration::from_millis(250)).await;
            continue;
        }
        if let Some(g) = s.intent.clone() {
            if let Some((ix, i)) = view
                .iter()
                .find(|(_, i)| i.node == g.node && i.boot == g.boot)
            {
                let peer = peers.get_mut(&cfg.nodes[*ix].url).unwrap();
                let request = progress.encode_prepare(job, &g, i.revision).await?;
                match peer.connection.send_prepared(&key, request).await {
                    Ok(Reply::Prepared(r, d)) => {
                        progress.state().prepared(&r, d)?;
                        progress.save(None).await?;
                        continue;
                    }
                    Ok(Reply::Unavailable(_)) => {}
                    Ok(Reply::Rejected(e) | Reply::Failed(e)) => {
                        progress.state().reject_prepare(e)?;
                        progress.save(None).await?;
                        continue;
                    }
                    Err(CallFailure::Protocol(e)) => return Err(e),
                    Err(CallFailure::Unreachable(_)) => peer.defer_probe(),
                    _ => return Err("unexpected prepare reply".into()),
                }
            }
            // A lost prepare acknowledgement may leave an idle reservation. Explicit
            // cleanup and worker TTL retire it; only a journaled owner can publish.
            let s = progress.state();
            s.retired.push(g);
            s.intent = None;
            progress.save(None).await?;
            continue;
        }
        let owner = s.owner.clone();
        let owner_view = owner.as_ref().and_then(|g| {
            view.iter()
                .find(|(_, i)| i.node == g.node && i.boot == g.boot)
        });
        let stay = owner_view
            .map(|(ix, i)| compute_us(&cfg.nodes[*ix], i, job, s.checkpoint.cursor, true));
        let best = {
            let mut candidates = view
                .iter()
                .filter(|(_, i)| {
                    exclusion(i, job, bytes).is_none()
                        && !s.rejected_here(i)
                        && !owner
                            .as_ref()
                            .is_some_and(|g| g.node == i.node && g.boot == i.boot)
                })
                .peekable();
            if candidates.peek().is_some() {
                let wire = wire_job.saturating_add(checkpoint_wire.measure(&s.checkpoint)?);
                candidates
                    .map(|(ix, i)| {
                        let n = &cfg.nodes[*ix];
                        let cost = compute_us(n, i, job, s.checkpoint.cursor, false)
                            .saturating_add(moving_cost(cfg, n, wire, owner.is_some()));
                        (cost, *ix, i, wire)
                    })
                    .min_by_key(|(cost, ix, info, _)| {
                        (
                            *cost,
                            job.device == Device::Cpu && info.metal.is_some(),
                            *ix,
                        )
                    })
            } else {
                None
            }
        };
        if let Some((cost, ix, i, wire)) = best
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
                        job,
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
            progress.save(None).await?;
            continue;
        }
        if let Some(g) = owner
            && owner_view.is_some()
        {
            let n = cfg.node(&g.node)?;
            let peer = peers.get_mut(&n.url).unwrap();
            let call = Call::Step {
                grant: g.clone(),
                start: s.checkpoint.cursor,
            };
            // A running unit is polled without reconsidering its placement.
            loop {
                let next_poll = tokio::time::Instant::now() + UNIT_POLL_INTERVAL;
                match peer.connection.send(&key, &call).await {
                    Ok(Reply::Unit(u)) => {
                        progress.commit_unit(job, u).await?;
                        break;
                    }
                    Ok(Reply::Pending) => tokio::time::sleep_until(next_poll).await,
                    Ok(Reply::Unavailable(_)) => {
                        s.retired.push(s.owner.take().unwrap());
                        progress.save(None).await?;
                        break;
                    }
                    Ok(Reply::Failed(e)) => {
                        s.failed = Some(e.clone());
                        s.retired.push(s.owner.take().unwrap());
                        progress.save(None).await?;
                        break;
                    }
                    Ok(Reply::Rejected(e)) => return Err(e),
                    Err(CallFailure::Protocol(e)) => return Err(e),
                    Err(CallFailure::Unreachable(_)) => {
                        // Cool down the execution path even when Info remains responsive.
                        peer.defer_probe();
                        break;
                    }
                    _ => return Err("unexpected step reply".into()),
                }
            }
            continue;
        }
        if view.len() == cfg.nodes.len() && view.iter().all(|(_, i)| !capable(i, job, bytes)) {
            return Err("no compatible node or per-node capacity for this job".into());
        }
        if view.len() == cfg.nodes.len()
            && view
                .iter()
                .all(|(_, i)| !capable(i, job, bytes) || s.rejected_here(i))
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
        if retirements.tasks.is_empty() {
            tokio::time::sleep(Duration::from_millis(250)).await;
        } else if let Ok(Some(reply)) =
            tokio::time::timeout(Duration::from_millis(250), retirements.tasks.join_next()).await
            && retirements.record(s, &mut peers, reply.map_err(err)?)
        {
            progress.save(None).await?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_job_admission_yields_and_retains_the_graph_lock() {
        use std::{future::poll_fn, task::Poll};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let key = Key::new(&[40; 32]).unwrap();
            let job = job();
            let digest = hash(&job).unwrap();
            let mut nonce = [0; 8];
            getrandom::getrandom(&mut nonce).unwrap();
            let dir = std::env::temp_dir()
                .join(format!("forest-admit-lock-{:x}", u64::from_ne_bytes(nonce)));
            let (journal, mut state) = Journal::open(&dir, &job, &key, digest).unwrap();
            let words = vec![3.0_f32.to_bits(), 5.0_f32.to_bits()];
            state.checkpoint = Checkpoint::new(digest, job.extent(), words.clone()).unwrap();
            journal.save(&state).unwrap();
            drop(journal);
            let membership = dir.join("members.json");
            fs::write(&membership, b"[]").unwrap();
            let cfg = Config {
                nodes: vec![],
                membership_file: Some(membership),
                journal: dir.clone(),
                checkpoint_ms: 0,
                restore_ms: 0,
                margin_ms: 0,
            };
            let lock_path = dir.join("graph.lock");
            let graph_lock = File::create(&lock_path).unwrap();
            graph_lock.try_lock().unwrap();
            let competing = OpenOptions::new()
                .read(true)
                .write(true)
                .open(lock_path)
                .unwrap();
            let permit = JOURNAL_ADMISSIONS.acquire().await.unwrap();
            let (started, parked) = tokio::sync::oneshot::channel();
            let (resume, held) = std::sync::mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(3)).unwrap();
            });
            parked.await.unwrap();

            let mut running = Box::pin(admit_job(
                &cfg,
                &key,
                job.clone(),
                Some(Arc::new(graph_lock)),
                permit,
            ));
            let first = poll_fn(|cx| Poll::Ready(running.as_mut().poll(cx))).await;
            drop(running);
            let lock_held = competing.try_lock().is_err();
            resume.send(()).unwrap();
            blocker.await.unwrap();
            tokio::time::timeout(Duration::from_secs(3), async {
                while competing.try_lock().is_err() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap();
            drop(competing);
            let resumed = run(&cfg, &key, job).await.unwrap();
            fs::remove_dir_all(dir).unwrap();

            assert!(
                first.is_pending(),
                "journal recovery ran on the scheduler thread"
            );
            assert!(
                lock_held,
                "dropped admission released the graph lock before recovery finished"
            );
            assert_eq!(resumed.words, words);
            assert_eq!(resumed.checksum, state.checkpoint.checksum);
        });
    }

    #[tokio::test]
    async fn cancelled_admission_retires_recovered_owner() {
        use std::{future::poll_fn, task::Poll};

        let key = Key::new(&[41; 32]).unwrap();
        let job = job();
        let digest = hash(&job).unwrap();
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "forest-admit-cancel-{:x}",
            u64::from_ne_bytes(nonce)
        ));
        let (journal, mut state) = Journal::open(&dir, &job, &key, digest).unwrap();
        let prefix = Checkpoint::new(digest, 1, vec![3.0_f32.to_bits()]).unwrap();
        let owner = grant(&job, 1);
        state.checkpoint = prefix.clone();
        state.generation = owner.generation;
        state.owner = Some(owner.clone());
        journal.save(&state).unwrap();
        drop(journal);
        let membership = dir.join("members.json");
        fs::write(&membership, b"[]").unwrap();
        let cfg = Config {
            nodes: vec![],
            membership_file: Some(membership),
            journal: dir.clone(),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };

        let permits = JOURNAL_ADMISSIONS.acquire_many(2).await.unwrap();
        let mut running = Box::pin(run_job_until_cancelled(
            &cfg,
            &key,
            job.clone(),
            None,
            std::future::ready(()),
        ));
        let first = poll_fn(|cx| Poll::Ready(running.as_mut().poll(cx))).await;
        drop(permits);
        assert!(first.is_pending(), "cancellation bypassed journal recovery");
        assert_eq!(running.await.unwrap_err(), "job cancelled");

        let (journal, recovered) = Journal::open(&dir, &job, &key, digest).unwrap();
        drop(journal);
        fs::remove_dir_all(dir).unwrap();
        assert!(recovered.owner.is_none());
        assert_eq!(recovered.retired, vec![owner]);
        assert_eq!(recovered.checkpoint.cursor, prefix.cursor);
        assert_eq!(recovered.checkpoint.checksum, prefix.checksum);
    }

    #[tokio::test]
    async fn final_unit_and_lease_retirement_are_published_together() {
        let key = Key::new(&[38; 32]).unwrap();
        let job = job();
        let digest = hash(&job).unwrap();
        let owner = grant(&job, 1);
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let dir =
            std::env::temp_dir().join(format!("forest-final-unit-{:x}", u64::from_ne_bytes(nonce)));
        let (journal, mut state) = Journal::open(&dir, &job, &key, digest).unwrap();
        state.owner = Some(owner.clone());
        state.generation = 1;
        journal.save(&state).unwrap();
        let path = journal.path.clone();
        let mut progress = JournaledState::new(journal, state);
        let unit = |start, value: f32| {
            let end = start + 1;
            let words = vec![value.to_bits()];
            let checksum = hash(&(&owner, start, end, &words)).unwrap();
            Unit {
                grant: owner.clone(),
                start,
                end,
                words,
                checksum,
            }
        };
        progress.commit_unit(&job, unit(0, 3.)).await.unwrap();
        let partial = decode_authenticated_state(fs::read(&path).unwrap(), &key).unwrap();
        progress.commit_unit(&job, unit(1, 5.)).await.unwrap();
        let complete = decode_authenticated_state(fs::read(&path).unwrap(), &key).unwrap();
        let jointly_retired = complete.owner.is_none() && complete.retired == [owner.clone()];
        complete.checkpoint.verify(&job, digest).unwrap();
        let checksum = complete.checkpoint.checksum;
        progress
            .journal
            .save(&State {
                owner: Some(owner.clone()),
                retired: vec![],
                ..complete
            })
            .unwrap();
        drop(progress);
        let membership = dir.join("members.json");
        fs::write(&membership, b"[]").unwrap();
        let cfg = Config {
            nodes: vec![],
            membership_file: Some(membership),
            journal: dir.clone(),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };
        let resumed = run(&cfg, &key, job.clone()).await.unwrap();
        let recovered = inspect(&cfg, &key, &job).unwrap();
        fs::remove_dir_all(dir).unwrap();

        assert_eq!(partial.checkpoint.cursor, 1);
        assert_eq!(partial.owner.as_ref(), Some(&owner));
        assert!(partial.retired.is_empty());
        assert!(
            jointly_retired,
            "first completed journal still had an owner"
        );
        assert_eq!(resumed.words, [3.0_f32.to_bits(), 5.0_f32.to_bits()]);
        assert_eq!(resumed.checksum, checksum);
        assert!(recovered.owner.is_none());
        assert_eq!(recovered.retired, [owner]);
    }

    #[test]
    fn cancelled_checkpoint_wait_retains_locks_until_commit_finishes() {
        use std::{future::poll_fn, task::Poll};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let key = Key::new(&[37; 32]).unwrap();
            let job = job();
            let digest = hash(&job).unwrap();
            let owner = grant(&job, 1);
            for detach in [false, true] {
                let mut nonce = [0; 8];
                getrandom::getrandom(&mut nonce).unwrap();
                let dir = std::env::temp_dir().join(format!(
                    "forest-commit-lock-{:x}",
                    u64::from_ne_bytes(nonce),
                ));
                let (mut journal, mut state) = Journal::open(&dir, &job, &key, digest).unwrap();
                state.owner = Some(owner.clone());
                state.generation = 1;
                journal.save(&state).unwrap();
                let path = journal.path.clone();
                let graph_path = dir.join("graph.lock");
                let graph_lock = File::create(&graph_path).unwrap();
                graph_lock.try_lock().unwrap();
                journal._graph_lock = Some(Arc::new(graph_lock));
                let competing_graph = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&graph_path)
                    .unwrap();
                let mut progress = Some(JournaledState::new(journal, state));
                let words = vec![3.0_f32.to_bits()];
                let checksum = hash(&(&owner, 0_usize, 1_usize, &words)).unwrap();
                let unit = Unit {
                    grant: owner.clone(),
                    start: 0,
                    end: 1,
                    words,
                    checksum,
                };
                let permit = JOURNAL_WRITERS.acquire().await.unwrap();

                let (started, parked) = tokio::sync::oneshot::channel();
                let (resume, held) = std::sync::mpsc::channel();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(3)).unwrap();
                });
                parked.await.unwrap();
                let committing = progress.as_mut().unwrap();
                committing.start_write(Some((unit, job.extent())), permit);
                let mut waiter = Box::pin(committing.finish_task());
                let waiting = poll_fn(|cx| Poll::Ready(waiter.as_mut().poll(cx))).await;
                drop(waiter);
                if detach {
                    drop(progress.take());
                }
                let job_locked = Journal::open(&dir, &job, &key, digest).is_err();
                let graph_locked = competing_graph.try_lock().is_err();
                let before = decode_authenticated_state(fs::read(path).unwrap(), &key).unwrap();
                resume.send(()).unwrap();
                blocker.await.unwrap();
                if let Some(mut progress) = progress {
                    assert!(progress.finish_task().await.unwrap().is_none());
                    assert_eq!(progress.state().checkpoint.cursor, 1);
                    let cfg = Config {
                        nodes: vec![],
                        membership_file: None,
                        journal: dir.clone(),
                        checkpoint_ms: 0,
                        restore_ms: 0,
                        margin_ms: 0,
                    };
                    retire_cancelled(&cfg, &mut progress).await.unwrap();
                }
                let (reopened, after) = tokio::time::timeout(Duration::from_secs(3), async {
                    loop {
                        if let Ok(saved) = Journal::open(&dir, &job, &key, digest) {
                            break saved;
                        }
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                })
                .await
                .unwrap();
                competing_graph.try_lock().unwrap();
                drop(reopened);
                drop(competing_graph);
                fs::remove_dir_all(dir).unwrap();

                assert!(waiting.is_pending());
                assert!(job_locked && graph_locked);
                assert_eq!(before.checkpoint.cursor, 0);
                assert_eq!(after.checkpoint.cursor, 1);
                assert_eq!(after.checkpoint.words, [3.0_f32.to_bits()]);
                assert_eq!(after.owner.as_ref(), detach.then_some(&owner));
                let retired = if detach {
                    &[][..]
                } else {
                    std::slice::from_ref(&owner)
                };
                assert_eq!(after.retired, retired);
            }
        });
    }

    #[test]
    fn cancelled_prepare_wait_restores_the_prefix_and_retires_the_intent() {
        use std::{future::poll_fn, task::Poll};

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap()
            .block_on(async {
                let job = Arc::new(job());
                let digest = hash(job.as_ref()).unwrap();
                let key = Key::new(&[42; 32]).unwrap();
                let mut nonce = [0; 8];
                getrandom::getrandom(&mut nonce).unwrap();
                let dir = std::env::temp_dir()
                    .join(format!("forest-encode-{:x}", u64::from_ne_bytes(nonce)));
                let (journal, mut state) = Journal::open(&dir, &job, &key, digest).unwrap();
                let intent = grant(&job, 2);
                state.owner = Some(grant(&job, 1));
                state.intent = Some(intent.clone());
                state.generation = 2;
                state.checkpoint = Checkpoint::new(digest, 1, vec![3.0_f32.to_bits()]).unwrap();
                let checksum = state.checkpoint.checksum;
                let allocation = state.checkpoint.words.as_ptr();
                journal.save(&state).unwrap();
                let mut progress = JournaledState::new(journal, state);
                let permit = PREPARE_ENCODERS.acquire().await.unwrap();
                let (started, parked) = tokio::sync::oneshot::channel();
                let (resume, held) = std::sync::mpsc::channel();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(3)).unwrap();
                });
                parked.await.unwrap();

                progress.start_prepare(job.clone(), intent.clone(), 7, permit);
                let mut waiter = Box::pin(progress.finish_task());
                let first = poll_fn(|cx| Poll::Ready(waiter.as_mut().poll(cx))).await;
                drop(waiter);
                let journal_locked = Journal::open(&dir, &job, &key, digest).is_err();
                resume.send(()).unwrap();
                blocker.await.unwrap();
                assert!(first.is_pending());
                assert!(journal_locked);

                assert!(matches!(progress.finish_task().await.unwrap(), Some(Ok(_))));
                assert_eq!(progress.state().checkpoint.words.as_ptr(), allocation);
                let cfg = Config {
                    nodes: vec![],
                    membership_file: None,
                    journal: dir.clone(),
                    checkpoint_ms: 0,
                    restore_ms: 0,
                    margin_ms: 0,
                };
                retire_cancelled(&cfg, &mut progress).await.unwrap();
                drop(progress);
                let (journal, recovered) = Journal::open(&dir, &job, &key, digest).unwrap();
                drop(journal);
                fs::remove_dir_all(dir).unwrap();
                assert!(recovered.owner.is_none() && recovered.intent.is_none());
                assert_eq!(recovered.retired, [grant(&job, 1), intent]);
                assert_eq!(recovered.checkpoint.cursor, 1);
                assert_eq!(recovered.checkpoint.checksum, checksum);
            });
    }

    #[tokio::test(start_paused = true)]
    async fn unreachable_peer_is_probed_again_after_the_delay() {
        let mut peer = Peer::new("http://127.0.0.1:1");
        assert!(peer.can_probe());
        peer.defer_probe();
        assert!(!peer.can_probe());
        tokio::time::advance(PEER_RETRY).await;
        assert!(peer.can_probe());
    }

    #[tokio::test]
    #[ignore = "requires binding loopback sockets"]
    async fn transport_failures_leave_placement_available_to_other_workers() {
        use crate::{
            rpc::{
                Envelope,
                worker_server::{Worker as WorkerRpc, WorkerServer},
            },
            transport::Service,
            worker::Worker,
        };
        use forest_p::{Coordinator, CpuConfig};
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

        #[derive(Clone, Copy, Debug)]
        enum Failure {
            Prepare,
            Step,
            TransientStep,
        }

        struct PeerFixture {
            service: Service,
            failure: Option<Failure>,
            failed_once: AtomicBool,
        }

        #[tonic::async_trait]
        impl WorkerRpc for PeerFixture {
            async fn call(
                &self,
                request: tonic::Request<Envelope>,
            ) -> Result<tonic::Response<Envelope>, tonic::Status> {
                let call = serde_json::from_slice::<Call>(&request.get_ref().payload).unwrap();
                let should_fail = match (self.failure, call) {
                    (Some(Failure::Prepare), Call::Prepare { .. })
                    | (Some(Failure::Step), Call::Step { start: 1, .. }) => true,
                    (Some(Failure::TransientStep), Call::Step { start: 1, .. }) => {
                        !self.failed_once.swap(true, Relaxed)
                    }
                    _ => false,
                };
                if should_fail {
                    return Err(tonic::Status::unavailable("fixture execution unavailable"));
                }
                self.service.call(request).await
            }
        }

        let key = Key::new(&[19; 32]).unwrap();
        for failure in [Failure::Prepare, Failure::Step, Failure::TransientStep] {
            let mut nodes = Vec::new();
            let mut servers = Vec::new();
            let worker_count = if matches!(failure, Failure::TransientStep) {
                1
            } else {
                2
            };
            for (name, rate, failure) in
                [("preferred", 1, Some(failure)), ("backup", 1_000_000, None)]
                    .into_iter()
                    .take(worker_count)
            {
                let runtime = Coordinator::new(CpuConfig {
                    workers: 1,
                    ..Default::default()
                })
                .unwrap();
                let worker = Worker::new(runtime, name.into(), 1, 4096).unwrap();
                let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                nodes.push(Node {
                    name: name.into(),
                    url: format!("http://{}", socket.local_addr().unwrap()),
                    vector_ns_per_element: rate,
                    matrix_ns_per_row: rate,
                    link_bytes_per_ms: 1 << 20,
                });
                let fixture = PeerFixture {
                    service: Service(worker, key.clone()),
                    failure,
                    failed_once: AtomicBool::new(false),
                };
                servers.push(tokio::spawn(
                    tonic::transport::Server::builder()
                        .add_service(WorkerServer::new(fixture))
                        .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
                ));
            }
            let mut nonce = [0; 8];
            getrandom::getrandom(&mut nonce).unwrap();
            let cfg = Config {
                nodes,
                membership_file: None,
                journal: std::env::temp_dir()
                    .join(format!("forest-execution-{:x}", u64::from_ne_bytes(nonce))),
                checkpoint_ms: 0,
                restore_ms: 0,
                margin_ms: 0,
            };
            let job = job();
            let result =
                tokio::time::timeout(Duration::from_secs(3), run(&cfg, &key, job.clone())).await;
            let state = inspect(&cfg, &key, &job).unwrap();
            for server in servers {
                server.abort();
                let _ = server.await;
            }
            fs::remove_dir_all(&cfg.journal).unwrap();
            let result = result
                .unwrap_or_else(|_| panic!("scheduler stalled after {failure:?} failed"))
                .unwrap();
            assert_eq!(result.words, [3.0_f32.to_bits(), 5.0_f32.to_bits()]);
            let decisions = state
                .decisions
                .iter()
                .map(|d| (d.to.as_str(), d.cursor, d.generation, d.reason.as_str()))
                .collect::<Vec<_>>();
            let first = ("preferred", 0, 1, "admission");
            match failure {
                Failure::Prepare => assert_eq!(decisions, [first, ("backup", 0, 2, "admission")]),
                Failure::Step => {
                    assert_eq!(decisions, [first, ("backup", 1, 2, "owner_unreachable")])
                }
                Failure::TransientStep => assert_eq!(decisions, [first]),
            }
        }
    }

    #[tokio::test]
    #[ignore = "requires binding loopback sockets"]
    async fn healthy_owner_commits_while_another_inventory_probe_waits() {
        use crate::{
            rpc::{
                Envelope,
                worker_server::{Worker as WorkerRpc, WorkerServer},
            },
            transport::Service,
            worker::Worker,
        };
        use forest_p::{Coordinator, CpuConfig};
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use tokio::sync::Notify;

        struct SlowInfo {
            entered: Arc<Notify>,
            release: Arc<Notify>,
            calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl WorkerRpc for SlowInfo {
            async fn call(
                &self,
                _: tonic::Request<Envelope>,
            ) -> Result<tonic::Response<Envelope>, tonic::Status> {
                self.calls.fetch_add(1, Relaxed);
                self.entered.notify_one();
                self.release.notified().await;
                Err(tonic::Status::unavailable("slow inventory fixture"))
            }
        }

        let key = Key::new(&[12; 32]).unwrap();
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        let worker = Worker::new(runtime, "owner".into(), 1, 4096).unwrap();
        let live = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let slow = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let node = |name: &str, addr| Node {
            name: name.into(),
            url: format!("http://{addr}"),
            vector_ns_per_element: 1,
            matrix_ns_per_row: 1,
            link_bytes_per_ms: 1024,
        };
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let cfg = Config {
            nodes: vec![
                node("owner", live.local_addr().unwrap()),
                node("slow", slow.local_addr().unwrap()),
            ],
            membership_file: None,
            journal: std::env::temp_dir()
                .join(format!("forest-inventory-{:x}", u64::from_ne_bytes(nonce))),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };
        let job = job();
        let (journal, mut state) =
            Journal::open(&cfg.journal, &job, &key, hash(&job).unwrap()).unwrap();
        let Reply::Info(info) = worker.call(Call::Info) else {
            panic!("worker info")
        };
        let mut owner = grant(&job, 1);
        owner.node = info.node;
        owner.boot = info.boot;
        assert!(matches!(
            worker.call(Call::Prepare {
                grant: owner.clone(),
                revision: info.revision,
                job: Box::new(job.clone()),
                checkpoint: state.checkpoint.clone(),
            }),
            Reply::Prepared(..)
        ));
        state.owner = Some(owner);
        state.generation = 1;
        journal.save(&state).unwrap();
        drop(journal);

        let live_task = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(Service(worker, key.clone())))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(live)),
        );
        let slow_task = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(SlowInfo {
                    entered: entered.clone(),
                    release: release.clone(),
                    calls: calls.clone(),
                }))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(slow)),
        );
        let running = tokio::spawn({
            let (cfg, job, key) = (cfg.clone(), job.clone(), key.clone());
            async move { run(&cfg, &key, job).await }
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        let advanced = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if inspect(&cfg, &key, &job).unwrap().checkpoint.cursor == job.extent() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        let probes_before_release = calls.load(Relaxed);
        release.notify_one();
        let result = tokio::time::timeout(Duration::from_secs(5), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(result.words, [3.0_f32.to_bits(), 5.0_f32.to_bits()]);
        for server in [live_task, slow_task] {
            server.abort();
            let _ = server.await;
        }
        fs::remove_dir_all(&cfg.journal).unwrap();
        assert!(
            advanced.is_ok(),
            "owner waited for an unrelated inventory reply"
        );
        assert_eq!(probes_before_release, 1);
    }

    #[tokio::test]
    #[ignore = "requires binding a loopback socket"]
    async fn rejected_retirement_does_not_hide_inventory_authentication_failure() {
        use crate::{rpc::worker_server::WorkerServer, transport::Service, worker::Worker};
        use forest_p::{Coordinator, CpuConfig};

        let key = Key::new(&[13; 32]).unwrap();
        let wrong_key = Key::new(&[14; 32]).unwrap();
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        let worker = Worker::new(runtime, "old".into(), 1, 4096).unwrap();
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = socket.local_addr().unwrap();
        let server = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(Service(worker, wrong_key)))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
        );
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let cfg = Config {
            nodes: vec![Node {
                name: "old".into(),
                url: format!("http://{address}"),
                vector_ns_per_element: 1,
                matrix_ns_per_row: 1,
                link_bytes_per_ms: 1024,
            }],
            membership_file: None,
            journal: std::env::temp_dir().join(format!(
                "forest-retirement-auth-{:x}",
                u64::from_ne_bytes(nonce)
            )),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };
        let job = job();
        let (journal, mut state) =
            Journal::open(&cfg.journal, &job, &key, hash(&job).unwrap()).unwrap();
        let mut retired = grant(&job, 1);
        retired.node = "old".into();
        state.generation = 1;
        state.retired.push(retired.clone());
        journal.save(&state).unwrap();
        drop(journal);

        let result =
            tokio::time::timeout(Duration::from_secs(2), run(&cfg, &key, job.clone())).await;
        assert_eq!(inspect(&cfg, &key, &job).unwrap().retired, [retired]);
        server.abort();
        let _ = server.await;
        fs::remove_dir_all(&cfg.journal).unwrap();
        let error = result
            .expect("retirement masked an inventory failure")
            .unwrap_err();
        assert!(
            error.starts_with("node old:") && error.contains("envelope authentication"),
            "{error}"
        );
    }

    #[tokio::test]
    #[ignore = "requires binding loopback sockets"]
    async fn slow_retirements_do_not_block_healthy_checkpoint() {
        use crate::{
            rpc::{
                Envelope,
                worker_server::{Worker as WorkerRpc, WorkerServer},
            },
            transport::Service,
            worker::Worker,
        };
        use forest_p::{Coordinator, CpuConfig};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        use tokio::sync::Semaphore;

        struct PeerFixture {
            service: Service,
            online: Arc<AtomicBool>,
            missed: Arc<AtomicUsize>,
            active: Arc<AtomicUsize>,
            peak: Arc<AtomicUsize>,
            delay: Duration,
            hold: Option<(Arc<Semaphore>, Arc<Semaphore>)>,
        }
        #[tonic::async_trait]
        impl WorkerRpc for PeerFixture {
            async fn call(
                &self,
                request: tonic::Request<Envelope>,
            ) -> Result<tonic::Response<Envelope>, tonic::Status> {
                if self.online.load(Relaxed) {
                    self.service.call(request).await
                } else {
                    self.missed.fetch_add(1, Relaxed);
                    let active = self.active.fetch_add(1, Relaxed) + 1;
                    self.peak.fetch_max(active, Relaxed);
                    if let Some((entered, release)) = &self.hold {
                        entered.add_permits(1);
                        release.acquire().await.unwrap().forget();
                    }
                    tokio::time::sleep(self.delay).await;
                    self.active.fetch_sub(1, Relaxed);
                    Err(tonic::Status::unavailable("fixture peer offline"))
                }
            }
        }

        let old_online = Arc::new(AtomicBool::new(false));
        let missed = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Semaphore::new(0));
        let release = Arc::new(Semaphore::new(0));
        let key = Key::new(&[13; 32]).unwrap();
        let mut nodes = Vec::new();
        let mut servers = Vec::new();
        for (name, online, delay) in [
            ("old", old_online.clone(), Duration::from_millis(400)),
            (
                "slow-old",
                old_online.clone(),
                PEER_RETRY + Duration::from_millis(50),
            ),
            ("live", Arc::new(AtomicBool::new(true)), Duration::ZERO),
        ] {
            let runtime = Coordinator::new(CpuConfig {
                workers: 1,
                ..Default::default()
            })
            .unwrap();
            let service = Service(
                Worker::new(runtime, name.into(), 1, 4096).unwrap(),
                key.clone(),
            );
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            nodes.push(Node {
                name: name.into(),
                url: format!("http://{}", tcp.local_addr().unwrap()),
                vector_ns_per_element: 1,
                matrix_ns_per_row: 1,
                link_bytes_per_ms: 1024,
            });
            let fixture = PeerFixture {
                service,
                online,
                missed: missed.clone(),
                active: active.clone(),
                peak: peak.clone(),
                delay,
                hold: (name != "live").then(|| (entered.clone(), release.clone())),
            };
            servers.push(tokio::spawn(
                tonic::transport::Server::builder()
                    .add_service(WorkerServer::new(fixture))
                    .serve_with_incoming(tonic::transport::server::TcpIncoming::from(tcp)),
            ));
        }
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let cfg = Config {
            nodes,
            membership_file: None,
            journal: std::env::temp_dir()
                .join(format!("forest-retirement-{:x}", u64::from_ne_bytes(nonce))),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };
        let job = job();
        let (journal, mut state) =
            Journal::open(&cfg.journal, &job, &key, hash(&job).unwrap()).unwrap();
        let mut retired = grant(&job, 1);
        retired.node = "old".into();
        let mut slow_retired = grant(&job, 2);
        slow_retired.node = "slow-old".into();
        let mut second_retired = grant(&job, 3);
        second_retired.node = "old".into();
        let retired = [retired, slow_retired, second_retired];
        state.generation = 3;
        state.retired.extend(retired.iter().cloned());
        journal.save(&state).unwrap();
        drop(journal);

        let running = tokio::spawn({
            let (cfg, key, job) = (cfg.clone(), key.clone(), job.clone());
            async move { run(&cfg, &key, job).await }
        });
        tokio::time::timeout(Duration::from_secs(5), entered.acquire_many(2))
            .await
            .unwrap()
            .unwrap()
            .forget();
        let advanced = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if inspect(&cfg, &key, &job).unwrap().checkpoint.cursor == job.extent() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        let waiting_for_cleanup = !running.is_finished();
        release.add_permits(2);
        let result = tokio::time::timeout(Duration::from_secs(5), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(result.words, [3.0_f32.to_bits(), 5.0_f32.to_bits()]);
        assert_eq!(inspect(&cfg, &key, &job).unwrap().retired, retired);
        let probes = missed.load(Relaxed);
        old_online.store(true, Relaxed);
        let replay = run(&cfg, &key, job.clone()).await.unwrap();
        assert_eq!(replay.checksum, result.checksum);
        assert!(inspect(&cfg, &key, &job).unwrap().retired.is_empty());
        for server in servers {
            server.abort();
            let _ = server.await;
        }
        fs::remove_dir_all(&cfg.journal).unwrap();
        assert_eq!(probes, 2, "retired peers repeatedly blocked scheduling");
        assert_eq!(peak.load(Relaxed), 2, "retired peers were called in series");
        assert!(
            advanced.is_ok(),
            "healthy worker waited for retirement before committing"
        );
        assert!(
            waiting_for_cleanup,
            "job returned before collecting its releases"
        );
    }

    fn job() -> Job {
        Job {
            id: "retry".into(),
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
            work: Work::Add {
                a: vec![1., 2.],
                b: vec![2., 3.],
            },
        }
    }
    fn grant(job: &Job, n: u64) -> Grant {
        Grant {
            id: job.id.clone(),
            job: hash(job).unwrap(),
            generation: n,
            node: n.to_string(),
            boot: [7; 32],
        }
    }
    #[test]
    fn placement_wire_size_matches_v1_json_at_each_prefix() {
        let mut job = job();
        job.id = "wire-林\\\"\n".into();
        job.device = Device::Metal;
        job.required_adapter = Some("M5".into());
        job.gpu_memory_bytes = 1024;
        let (digest, len) = hash_with_len(&job).unwrap();
        assert_eq!(len, serde_json::to_vec(&job).unwrap().len());
        assert_eq!(digest, hash(&job).unwrap());

        let mut checkpoint = Checkpoint::new(digest, 0, vec![]).unwrap();
        let mut wire = CheckpointWireSize::default();
        for (cursor, words) in [
            (0, vec![]),
            (8, vec![0, 9, 10, 99, 100]),
            (10, vec![]),
            (100, vec![1_000, 100_000_000, 1_000_000_000, u32::MAX]),
        ] {
            checkpoint.append(cursor, words).unwrap();
            let expected = serde_json::to_vec(&checkpoint).unwrap().len();
            assert_eq!(wire.measure(&checkpoint).unwrap(), expected);
            assert_eq!(wire.measure(&checkpoint).unwrap(), expected);
            assert_eq!(
                CheckpointWireSize::default().measure(&checkpoint).unwrap(),
                expected
            );
        }
    }
    #[test]
    fn durable_checkpoint_fences_delayed_and_duplicate_results() {
        let job = job();
        let digest = hash(&job).unwrap();
        let key = Key::new(&[8; 32]).unwrap();
        let mut rnd = [0; 8];
        getrandom::getrandom(&mut rnd).unwrap();
        let dir =
            std::env::temp_dir().join(format!("forest-p-journal-{}", u64::from_ne_bytes(rnd)));
        let (j, mut s) = Journal::open(&dir, &job, &key, digest).unwrap();
        assert!(Journal::open(&dir, &job, &key, digest).is_err());
        let a = grant(&job, 1);
        let b = grant(&job, 2);
        s.intent = Some(a.clone());
        assert!(s.prepared(&a, [0; 32]).is_err());
        s.prepared(&a, s.checkpoint.checksum).unwrap();
        let unit = |g: &Grant, start, end, value: f32| {
            let words = vec![value.to_bits()];
            Unit {
                checksum: hash(&(g, start, end, &words)).unwrap(),
                grant: g.clone(),
                start,
                end,
                words,
            }
        };
        s.accept(&job, unit(&a, 0, 1, 3.)).unwrap();
        assert!(s.accept(&job, unit(&a, 0, 1, 3.)).is_err());
        let rejected = grant(&job, 3);
        s.intent = Some(rejected.clone());
        s.reject_prepare("restore rejected".into()).unwrap();
        assert_eq!(s.owner.as_ref(), Some(&a));
        assert_eq!(s.checkpoint.cursor, 1);
        assert!(s.retired.contains(&rejected));
        s.intent = Some(b.clone());
        j.save(&s).unwrap();
        let tag = key.sign_journal(&s).unwrap();
        let legacy = serde_json::to_vec(&(tag, &s)).unwrap();
        let mut written = fs::read(&j.path).unwrap();
        let end_of_tag = 1 + serde_json::to_vec(&tag).unwrap().len();
        assert!(
            written
                .drain(end_of_tag..JOURNAL_PREFIX_BYTES - 1)
                .all(|byte| byte == b' ')
        );
        assert_eq!(written, legacy);
        let legacy = decode_authenticated_state(legacy, &key).unwrap().checkpoint;
        assert_eq!(legacy.cursor, 1);
        legacy.verify(&job, digest).unwrap();
        drop(j);
        let mut other = job.clone();
        other.grain = 2;
        assert!(Journal::open(&dir, &other, &key, hash(&other).unwrap()).is_err());
        let (j, mut s) = Journal::open(&dir, &job, &key, digest).unwrap();
        assert_eq!(s.prepare_rejections[0].grant, rejected);
        assert_eq!(s.prepare_rejections[0].checkpoint, s.checkpoint.checksum);
        s.prepared(&b, s.checkpoint.checksum).unwrap();
        assert!(s.accept(&job, unit(&a, 1, 2, 5.)).is_err());
        let prefix = serde_json::to_vec(&s.checkpoint).unwrap();
        let mut corrupted = unit(&b, 1, 2, 5.);
        corrupted.words[0] = 6f32.to_bits();
        assert!(s.accept(&job, corrupted).is_err());
        assert_eq!(serde_json::to_vec(&s.checkpoint).unwrap(), prefix);
        s.accept(&job, unit(&b, 1, 2, 5.)).unwrap();
        let words = vec![3f32.to_bits(), 5f32.to_bits()];
        assert_eq!(s.checkpoint.words, words);
        assert_eq!(
            s.checkpoint.checksum,
            hash(&(VERSION, digest, 2, &words)).unwrap()
        );
        s.checkpoint.verify(&job, digest).unwrap();
        s.checkpoint.words.swap(0, 1);
        let reason = s.checkpoint.verify(&job, digest).unwrap_err();
        // A valid journal signature cannot replace the checkpoint's own checksum.
        j.save(&s).unwrap();
        drop(j);
        assert_eq!(Journal::open(&dir, &job, &key, digest).err(), Some(reason));
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn capacity_and_migration_costs_use_different_gates() {
        let mut j = job();
        let mut i = Info {
            binary: vec![],
            gpu_budget_bytes: 0,
            gpu_reserved_bytes: 0,
            node: "n".into(),
            boot: [1; 32],
            revision: 0,
            metal: None,
            slots: 2,
            used: 2,
            bytes: 64,
            used_bytes: 0,
        };
        assert!(capable(&i, &j, 24));
        assert!(!available(&i, 24));
        i.used = 0;
        i.used_bytes = 48;
        assert!(!available(&i, 24));
        j.device = Device::Metal;
        j.required_adapter = Some("M5".into());
        assert!(!capable(&i, &j, 24));
        i.metal = Some("M4".into());
        assert!(!capable(&i, &j, 24));
        i.metal = Some("M5".into());
        assert!(capable(&i, &j, 24));
        assert!(!capable(&i, &j, 65));
        let n = Node {
            name: "n".into(),
            url: "http://node:5123".into(),
            vector_ns_per_element: 1000,
            matrix_ns_per_row: 1000,
            link_bytes_per_ms: 1000,
        };
        let cfg = Config {
            membership_file: None,
            nodes: vec![n.clone()],
            journal: PathBuf::new(),
            checkpoint_ms: 2,
            restore_ms: 3,
            margin_ms: 1,
        };
        assert_eq!(moving_cost(&cfg, &n, 2000, true), 7000);
        assert!(!worth(8000, 7000, 1000));
        assert!(worth(8001, 7000, 1000));
    }
}

#[cfg(test)]
mod gpu_reservations {
    use super::*;
    #[test]
    fn capacity_snapshot_distinguishes_incompatible_full_and_ready() {
        let gib = 1024 * 1024 * 1024usize;
        let j = Job {
            id: "gpu".into(),
            device: Device::Metal,
            required_adapter: None,
            gpu_memory_bytes: 8 * gib,
            grain: 1,
            work: Work::Add {
                a: vec![1.],
                b: vec![2.],
            },
        };
        let bytes = j.validate().unwrap();
        let mut info = Info {
            binary: vec![],
            node: "n".into(),
            boot: [0; 32],
            revision: 0,
            slots: 4,
            used: 0,
            bytes: 1024,
            used_bytes: 0,
            metal: Some("gpu".into()),
            gpu_budget_bytes: 4 * gib,
            gpu_reserved_bytes: 0,
        };
        assert_eq!(
            exclusion(&info, &j, bytes),
            Some("capacity_below_requirement")
        );
        info.gpu_budget_bytes = 12 * gib;
        info.gpu_reserved_bytes = 8 * gib;
        assert_eq!(exclusion(&info, &j, bytes), Some("temporarily_full"));
        info.gpu_reserved_bytes = 0;
        assert_eq!(exclusion(&info, &j, bytes), None);
    }
}
