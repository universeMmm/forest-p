//! Dependency-aware cluster admission. A child job has its own placement, lease and checkpoint.
use crate::{
    protocol::*,
    scheduler::{self, Config, PlacementInventory},
    transport::Key,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
    time::Duration,
};
use tokio::{
    sync::{Semaphore, SemaphorePermit, watch},
    task::JoinSet,
};

const MEMBERSHIP_POLL_INTERVAL: Duration = Duration::from_millis(250);
static GRAPH_STARTUPS: Semaphore = Semaphore::const_new(2);
static GRAPH_INSPECTIONS: Semaphore = Semaphore::const_new(2);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Input {
    Vector(Vec<f32>),
    Matrix {
        rows: usize,
        cols: usize,
        values: Vec<i32>,
    },
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Operand {
    Input(usize),
    Node(usize),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Operator {
    Binary(String),
    Add,
    Matmul,
    Dot {
        f64_output: bool,
        abs_tol: f64,
        rel_tol: f64,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
    pub op: Operator,
    pub operands: [Operand; 2],
    pub device: Device,
    #[serde(default)]
    pub required_adapter: Option<String>,
    #[serde(default)]
    pub gpu_memory_bytes: usize,
    pub grain: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Graph {
    pub id: String,
    pub inputs: Vec<Input>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<usize>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Matrix(usize, usize),
    Vector(usize),
    Scalar(usize),
}
impl Shape {
    fn extent(self) -> usize {
        match self {
            Self::Matrix(rows, _) | Self::Vector(rows) => rows,
            Self::Scalar(_) => 1,
        }
    }

    fn words(self) -> Option<usize> {
        match self {
            Self::Matrix(rows, cols) => rows.checked_mul(cols),
            Self::Vector(words) | Self::Scalar(words) => Some(words),
        }
    }
}
struct Plan {
    children: Vec<Vec<usize>>,
    remaining: Vec<usize>,
    remaining_uses: Vec<usize>,
    shapes: Vec<Shape>,
    ready: VecDeque<usize>,
}
impl Plan {
    fn record_use(&mut self, node: usize) -> bool {
        self.remaining_uses[node] -= 1;
        self.remaining_uses[node] == 0
    }
}
impl Graph {
    fn compile(&self) -> Fallible<Plan> {
        let n = self.nodes.len();
        if self.id.is_empty()
            || self.id.len() > 256
            || n == 0
            || self.outputs.is_empty()
            || self.outputs.iter().any(|i| *i >= n)
        {
            return Err("graph identity or outputs".into());
        }
        let inputs = self
            .inputs
            .iter()
            .map(|v| match v {
                Input::Matrix { rows, cols, values }
                    if rows.checked_mul(*cols) == Some(values.len())
                        && values.iter().all(|v| (-8..=8).contains(v)) =>
                {
                    Ok(Shape::Matrix(*rows, *cols))
                }
                Input::Vector(v) if v.iter().all(|x| x.is_finite()) => Ok(Shape::Vector(v.len())),
                _ => Err("invalid graph input"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut children = vec![vec![]; n];
        let mut remaining = vec![0; n];
        for (i, node) in self.nodes.iter().enumerate() {
            if node.grain == 0
                || node
                    .required_adapter
                    .as_ref()
                    .is_some_and(|s| s.is_empty() || node.device != Device::Metal)
                || node.gpu_memory_bytes > 0 && node.device != Device::Metal
            {
                return Err(format!("invalid node {i} placement or grain"));
            }
            let mut deps = BTreeSet::new();
            for p in node.operands {
                match p {
                    Operand::Node(j) if j < n => {
                        deps.insert(j);
                    }
                    Operand::Input(j) if j < inputs.len() => {}
                    _ => return Err(format!("invalid node {i} operand")),
                }
            }
            remaining[i] = deps.len();
            for j in deps {
                children[j].push(i);
            }
        }
        let ready: VecDeque<_> = (0..n).filter(|&i| remaining[i] == 0).collect();
        let mut todo = ready.clone();
        let mut deps = remaining.clone();
        let mut shapes = vec![Shape::Scalar(1); n];
        let mut count = 0;
        while let Some(i) = todo.pop_front() {
            count += 1;
            let pair = self.nodes[i].operands.map(|p| match p {
                Operand::Node(j) => shapes[j],
                Operand::Input(j) => inputs[j],
            });
            shapes[i] = match (self.nodes[i].op.clone(), pair) {
                (Operator::Add | Operator::Binary(_), [Shape::Vector(a), Shape::Vector(b)])
                    if a == b =>
                {
                    Shape::Vector(a)
                }
                (
                    Operator::Dot {
                        f64_output,
                        abs_tol,
                        rel_tol,
                    },
                    [Shape::Vector(a), Shape::Vector(b)],
                ) if a == b && [abs_tol, rel_tol].iter().all(|v| v.is_finite() && *v >= 0.) => {
                    Shape::Scalar(1 + usize::from(f64_output))
                }
                (Operator::Matmul, [Shape::Matrix(r, k), Shape::Matrix(k2, c)])
                    if k == k2 && k <= 4096 && r.checked_mul(c).is_some() =>
                {
                    Shape::Matrix(r, c)
                }
                _ => return Err(format!("incompatible node {i}")),
            };
            for &child in &children[i] {
                deps[child] -= 1;
                if deps[child] == 0 {
                    todo.push_back(child)
                }
            }
        }
        if count != n {
            return Err("dependency cycle".into());
        }
        let mut required = vec![false; n];
        let mut remaining_uses = vec![0; n];
        for &output in &self.outputs {
            remaining_uses[output] += 1;
        }
        let mut ancestors = self.outputs.clone();
        while let Some(i) = ancestors.pop() {
            if std::mem::replace(&mut required[i], true) {
                continue;
            }
            let node = &self.nodes[i];
            if let Operator::Binary(name) = &node.op {
                validate_binary_name(name).map_err(|error| format!("{error} at node {i}"))?;
            }
            let mut input_words = Some(0usize);
            for operand in node.operands {
                let input = match operand {
                    Operand::Node(j) => {
                        remaining_uses[j] += 1;
                        ancestors.push(j);
                        shapes[j]
                    }
                    Operand::Input(j) => inputs[j],
                };
                input_words = input_words.and_then(|sum| sum.checked_add(input.words()?));
            }
            let output = shapes[i];
            validate_work_size(output.extent(), input_words, output.words())
                .map_err(|error| format!("{error} at node {i}"))?;
        }
        let mut ready = ready;
        ready.retain(|&i| required[i]);
        for successors in &mut children {
            successors.retain(|&i| required[i]);
        }
        Ok(Plan {
            children,
            remaining,
            remaining_uses,
            shapes,
            ready,
        })
    }
    fn job(
        &self,
        i: usize,
        plan: &Plan,
        done: &[Option<Arc<Checkpoint>>],
        identity: &str,
    ) -> Fallible<Job> {
        let node = &self.nodes[i];
        let resolve = |p| -> Fallible<Input> {
            match p {
                Operand::Input(j) => Ok(match &self.inputs[j] {
                    Input::Vector(v) => Input::Vector(v.clone()),
                    Input::Matrix { rows, cols, values } => Input::Matrix {
                        rows: *rows,
                        cols: *cols,
                        values: values.clone(),
                    },
                }),
                Operand::Node(j) => {
                    let words = &done[j]
                        .as_ref()
                        .ok_or("predecessor has no committed output")?
                        .words;
                    Ok(match plan.shapes[j] {
                        Shape::Matrix(r, c) => Input::Matrix {
                            rows: r,
                            cols: c,
                            values: words.iter().map(|&x| x as i32).collect(),
                        },
                        Shape::Vector(_) => {
                            Input::Vector(words.iter().map(|&x| f32::from_bits(x)).collect())
                        }
                        Shape::Scalar(_) => return Err("scalar used as array".into()),
                    })
                }
            }
        };
        let [a, b] = node.operands;
        let work = match (node.op.clone(), resolve(a)?, resolve(b)?) {
            (Operator::Binary(name), Input::Vector(a), Input::Vector(b)) => {
                Work::Binary { name, a, b }
            }
            (Operator::Add, Input::Vector(a), Input::Vector(b)) => Work::Add { a, b },
            (
                Operator::Dot {
                    f64_output,
                    abs_tol,
                    rel_tol,
                },
                Input::Vector(a),
                Input::Vector(b),
            ) => Work::Dot {
                a,
                b,
                f64_output,
                abs_tol,
                rel_tol,
            },
            (
                Operator::Matmul,
                Input::Matrix {
                    rows,
                    cols: inner,
                    values: a,
                },
                Input::Matrix {
                    cols, values: b, ..
                },
            ) => Work::Matrix {
                rows,
                inner,
                cols,
                a,
                b,
            },
            _ => return Err("operand type changed".into()),
        };
        Ok(Job {
            id: format!("graph-{identity}-{i}"),
            work,
            device: node.device,
            required_adapter: node.required_adapter.clone(),
            gpu_memory_bytes: node.gpu_memory_bytes,
            grain: node.grain,
        })
    }

    fn materialize_job(
        &self,
        i: usize,
        plan: &mut Plan,
        done: &mut [Option<Arc<Checkpoint>>],
        identity: &str,
    ) -> Fallible<Job> {
        let job = self.job(i, plan, done, identity)?;
        // The child now owns both operands, including repeated references to the same output.
        self.release_parent_checkpoints(i, plan, done);
        Ok(job)
    }

    fn release_parent_checkpoints(
        &self,
        i: usize,
        plan: &mut Plan,
        done: &mut [Option<Arc<Checkpoint>>],
    ) {
        for operand in self.nodes[i].operands {
            if let Operand::Node(parent) = operand
                && plan.record_use(parent)
            {
                done[parent] = None;
            }
        }
    }

    fn take_outputs(
        &self,
        plan: &mut Plan,
        done: &mut [Option<Arc<Checkpoint>>],
    ) -> Fallible<Vec<Checkpoint>> {
        self.outputs
            .iter()
            .map(|&i| {
                let result = if plan.record_use(i) {
                    done[i].take().map(Arc::unwrap_or_clone)
                } else {
                    done[i].as_deref().cloned()
                };
                result.ok_or("incomplete graph".into())
            })
            .collect()
    }
}

fn graph_digest(graph: &Graph) -> Fallible<String> {
    Ok(hash(&("forest-p/cluster/graph/v1", graph))?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>())
}
fn manifest_path(dir: &std::path::Path, id: &str) -> Fallible<std::path::PathBuf> {
    let name = hash(&("forest-p/graph-id/v1", id))?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(dir.join(format!("graph-{name}.json")))
}
fn manifest_matches(path: &std::path::Path, id: &str, digest: &str, key: &Key) -> Fallible<bool> {
    let f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.to_string()),
    };
    let (stored, tag): (String, Hash) = serde_json::from_reader(f).map_err(|e| e.to_string())?;
    if stored != digest || !key.verify_journal(&("forest-p/graph-manifest/v1", id, digest), &tag)? {
        return Err("graph ID conflict or invalid manifest".into());
    }
    Ok(true)
}
#[derive(Serialize)]
pub struct NodeStatus {
    pub node: usize,
    pub status: &'static str,
    pub blocked_on: Vec<usize>,
    pub cursor: Option<usize>,
    pub owner: Option<Grant>,
    pub reason: Option<String>,
    pub candidates: Option<Vec<scheduler::Candidate>>,
}
/// Observe signed child journals in dependency order, without allocating leases or creating files.
pub async fn inspect_graph(
    cfg: &Config,
    key: &Key,
    graph: &Graph,
    explain: bool,
) -> Fallible<Vec<NodeStatus>> {
    let permit = inspection_permit().await?;
    inspect_with_permit(cfg, key, graph.clone(), explain, permit).await
}

/// Inspect an owned graph without copying its inputs before handing it to the background reader.
pub async fn inspect_graph_owned(
    cfg: &Config,
    key: &Key,
    graph: Graph,
    explain: bool,
) -> Fallible<Vec<NodeStatus>> {
    let permit = inspection_permit().await?;
    inspect_with_permit(cfg, key, graph, explain, permit).await
}

async fn inspection_permit() -> Fallible<Option<SemaphorePermit<'static>>> {
    // A status read can also be driven by an executor without a Tokio runtime.
    if tokio::runtime::Handle::try_current().is_err() {
        return Ok(None);
    }
    GRAPH_INSPECTIONS
        .acquire()
        .await
        .map(Some)
        .map_err(|e| e.to_string())
}

async fn inspect_pass(
    permit: Option<SemaphorePermit<'static>>,
    pass: impl FnOnce() -> Fallible<InspectionPass> + Send + 'static,
) -> Fallible<InspectionPass> {
    let Some(permit) = permit else {
        return pass();
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        pass()
    })
    .await
    .map_err(|e| e.to_string())?
}

async fn inspect_with_permit(
    cfg: &Config,
    key: &Key,
    graph: Graph,
    explain: bool,
    permit: Option<SemaphorePermit<'static>>,
) -> Fallible<Vec<NodeStatus>> {
    let (source, signer) = (cfg.clone(), key.clone());
    let mut pass = inspect_pass(permit, move || {
        GraphInspection::open(&source, &signer, graph)?.advance(&source, &signer, explain, None)
    })
    .await?;
    loop {
        let (mut scan, job, bytes, membership) = match pass {
            InspectionPass::Complete(rows) => return Ok(rows),
            InspectionPass::NeedsInventory {
                scan,
                job,
                bytes,
                membership,
            } => (scan, job, bytes, membership),
        };
        let inventory = PlacementInventory::load(membership, key).await?;
        let permit = inspection_permit().await?;
        let (source, signer) = (cfg.clone(), key.clone());
        pass = inspect_pass(permit, move || {
            scan.rows.last_mut().unwrap().candidates = Some(inventory.explain(&job, bytes));
            scan.advance(&source, &signer, true, Some(&inventory))
        })
        .await?;
    }
}

enum InspectionPass {
    Complete(Vec<NodeStatus>),
    NeedsInventory {
        scan: GraphInspection,
        job: Job,
        bytes: usize,
        membership: Config,
    },
}

struct GraphInspection {
    graph: Graph,
    plan: Plan,
    identity: String,
    submitted: bool,
    done: Vec<Option<Arc<Checkpoint>>>,
    rows: Vec<NodeStatus>,
}

impl GraphInspection {
    fn open(cfg: &Config, key: &Key, graph: Graph) -> Fallible<Self> {
        let mut plan = graph.compile()?;
        // Status queries consume dependency inputs without returning output checkpoints.
        for &output in &graph.outputs {
            plan.record_use(output);
        }
        let identity = graph_digest(&graph)?;
        let submitted = manifest_matches(
            &manifest_path(&cfg.journal, &graph.id)?,
            &graph.id,
            &identity,
            key,
        )?;
        Ok(Self {
            done: vec![None; graph.nodes.len()],
            graph,
            plan,
            identity,
            submitted,
            rows: Vec::new(),
        })
    }

    fn advance(
        mut self,
        cfg: &Config,
        key: &Key,
        explain: bool,
        inventory: Option<&PlacementInventory>,
    ) -> Fallible<InspectionPass> {
        while let Some(i) = self.plan.ready.pop_front() {
            let blocked_on = self.graph.nodes[i]
                .operands
                .iter()
                .filter_map(|p| match *p {
                    Operand::Node(j) if self.done[j].is_none() => Some(j),
                    _ => None,
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            let mut row = NodeStatus {
                node: i,
                status: "waiting_for_predecessors",
                blocked_on,
                cursor: None,
                owner: None,
                reason: None,
                candidates: None,
            };
            if row.blocked_on.is_empty() {
                row.status = if self.submitted {
                    "ready"
                } else {
                    "not_submitted"
                };
            }
            let job = (row.blocked_on.is_empty() && (self.submitted || explain))
                .then(|| self.graph.job(i, &self.plan, &self.done, &self.identity))
                .transpose()?;
            self.graph
                .release_parent_checkpoints(i, &mut self.plan, &mut self.done);
            if let Some(job) = &job
                && self.submitted
                && let Some(state) = scheduler::inspect_optional(cfg, key, job)?
            {
                row.cursor = Some(state.checkpoint.cursor);
                row.owner = state.owner;
                row.reason = state.failed;
                row.status = if row.reason.is_some() {
                    "failed"
                } else if state.checkpoint.cursor == job.extent() {
                    if self.plan.remaining_uses[i] > 0 {
                        self.done[i] = Some(Arc::new(state.checkpoint));
                    }
                    "completed"
                } else if state.intent.is_some() {
                    "preparing"
                } else if row.owner.is_some() {
                    "active"
                } else {
                    "awaiting_placement"
                };
            }
            let needs_explanation = explain && !matches!(row.status, "completed" | "failed");
            self.rows.push(row);
            for &child in &self.plan.children[i] {
                self.plan.remaining[child] -= 1;
                if self.plan.remaining[child] == 0 {
                    self.plan.ready.push_back(child);
                }
            }
            if let Some(job) = job.filter(|_| needs_explanation) {
                let candidates = match inventory {
                    Some(inventory) => inventory.explain(&job, job.validate()?),
                    None => {
                        // Join the first placement query before reading any later journal.
                        let membership = cfg.current()?;
                        let bytes = job.validate()?;
                        return Ok(InspectionPass::NeedsInventory {
                            scan: self,
                            job,
                            bytes,
                            membership,
                        });
                    }
                };
                self.rows.last_mut().unwrap().candidates = Some(candidates);
            }
        }
        self.rows.sort_by_key(|row| row.node);
        Ok(InspectionPass::Complete(self.rows))
    }
}
fn bind_graph(dir: &std::path::Path, id: &str, digest: &str, key: &Key) -> Fallible<std::fs::File> {
    use std::fs::{self, File, OpenOptions};
    let err = |e: std::io::Error| e.to_string();
    fs::create_dir_all(dir).map_err(err)?;
    let path = manifest_path(dir, id)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_extension("lock"))
        .map_err(err)?;
    lock.try_lock()
        .map_err(|e| format!("graph is already being submitted: {e}"))?;
    let binding = ("forest-p/graph-manifest/v1", id, digest);
    if !manifest_matches(&path, id, digest, key)? {
        let temp = path.with_extension("new");
        let f = File::create(&temp).map_err(err)?;
        serde_json::to_writer(&f, &(digest, key.sign_journal(&binding)?))
            .map_err(|e| e.to_string())?;
        f.sync_all().map_err(err)?;
        drop(f);
        crate::publish::replace(&temp, &path).map_err(err)?;
    }
    Ok(lock)
}
async fn start_graph(
    config: Arc<Config>,
    key: Key,
    graph: Graph,
    permit: SemaphorePermit<'static>,
) -> Fallible<(Graph, Plan, String, Arc<std::fs::File>)> {
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        config.current()?;
        let plan = graph.compile()?;
        let identity = graph_digest(&graph)?;
        // Keep the manifest locked through publication and handoff to the caller.
        let lock = bind_graph(&config.journal, &graph.id, &identity, &key)?;
        Ok((graph, plan, identity, Arc::new(lock)))
    })
    .await
    .map_err(|e| e.to_string())?
}
pub async fn run(config: Arc<Config>, key: Key, graph: Graph) -> Fallible<Vec<Checkpoint>> {
    let permit = GRAPH_STARTUPS.acquire().await.map_err(|e| e.to_string())?;
    let (graph, mut plan, identity, identity_lock) =
        start_graph(config.clone(), key.clone(), graph, permit).await?;
    let mut done = vec![None; graph.nodes.len()];
    let mut running = JoinSet::new();
    let (cancel, _) = watch::channel(false);
    // Each child journals its own verified prefix. Replaying the same content-addressed graph reuses those journals.
    let execution = async {
        loop {
            // A child can wait on an empty live membership file and resume upon admission.
            let concurrency = config.current()?.nodes.len().max(1);
            while running.len() < concurrency {
                let Some(i) = plan.ready.pop_front() else {
                    break;
                };
                let job = graph.materialize_job(i, &mut plan, &mut done, &identity)?;
                let cfg = config.clone();
                let k = key.clone();
                let identity_lock = Arc::clone(&identity_lock);
                let mut cancelled = cancel.subscribe();
                running.spawn(async move {
                    let stop = async move {
                        // Sender drop leaves the journal resumable, as with a dropped standalone job.
                        if cancelled.changed().await.is_err() {
                            std::future::pending().await
                        }
                    };
                    scheduler::run_job_until_cancelled(&cfg, &k, job, Some(identity_lock), stop)
                        .await
                        .map(|out| (i, out))
                });
            }
            let next = if config.membership_file.is_some() && !plan.ready.is_empty() {
                // A newly joined worker can admit a ready child while others are still running.
                match tokio::time::timeout(MEMBERSHIP_POLL_INTERVAL, running.join_next()).await {
                    Ok(result) => result,
                    Err(_) => continue,
                }
            } else {
                running.join_next().await
            };
            let Some(result) = next else {
                break;
            };
            let (i, out) = result.map_err(|e| e.to_string())??;
            done[i] = Some(Arc::new(out));
            for &child in &plan.children[i] {
                plan.remaining[child] -= 1;
                if plan.remaining[child] == 0 {
                    plan.ready.push_back(child);
                }
            }
        }
        Ok::<_, String>(())
    }
    .await;
    if let Err(error) = execution {
        cancel.send_replace(true);
        // Wait for siblings to publish their resumable state and release their journal locks.
        while running.join_next().await.is_some() {}
        return Err(error);
    }
    graph.take_outputs(&mut plan, &mut done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_releases_last_use_and_moves_requested_outputs() {
        let node = |operands| Node {
            operands,
            op: Operator::Add,
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
        };
        let graph = Graph {
            id: "branched".into(),
            inputs: vec![Input::Vector(vec![3.0])],
            nodes: vec![
                node([Operand::Input(0), Operand::Input(0)]),
                node([Operand::Node(0), Operand::Node(0)]),
                node([Operand::Node(0), Operand::Node(1)]),
            ],
            outputs: vec![2, 1, 2],
        };
        let checkpoint =
            |value: f32| Arc::new(Checkpoint::new([0; 32], 1, vec![value.to_bits()]).unwrap());
        let mut plan = graph.compile().unwrap();
        let mut done = [Some(checkpoint(6.0)), None, None];

        let first = graph
            .materialize_job(1, &mut plan, &mut done, "fixture")
            .unwrap();
        assert!(matches!(first.work, Work::Add { a, b } if a == [6.0] && b == [6.0]));
        assert!(done[0].is_some());
        done[1] = Some(checkpoint(12.0));

        let second = graph
            .materialize_job(2, &mut plan, &mut done, "fixture")
            .unwrap();
        assert!(matches!(second.work, Work::Add { a, b } if a == [6.0] && b == [12.0]));
        assert!(done[0].is_none());
        done[2] = Some(checkpoint(18.0));

        let requested_parent = done[1].as_ref().unwrap().words.as_ptr();
        let repeated = done[2].as_ref().unwrap().words.as_ptr();
        let outputs = graph.take_outputs(&mut plan, &mut done).unwrap();
        assert_eq!(outputs[0].words, [18.0f32.to_bits()]);
        assert_eq!(outputs[1].words, [12.0f32.to_bits()]);
        assert_eq!(outputs[2].words, outputs[0].words);
        assert_ne!(outputs[0].words.as_ptr(), repeated);
        assert_eq!(outputs[1].words.as_ptr(), requested_parent);
        assert_eq!(outputs[2].words.as_ptr(), repeated);
        assert!(done.iter().all(Option::is_none));
    }

    fn empty_membership() -> Arc<Config> {
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let journal = std::env::temp_dir().join(format!(
            "forest-p-graph-validation-{:x}",
            u64::from_ne_bytes(nonce)
        ));
        std::fs::create_dir(&journal).unwrap();
        let membership = journal.join("members.json");
        std::fs::write(&membership, b"[]").unwrap();
        Arc::new(Config {
            nodes: vec![],
            membership_file: Some(membership),
            journal,
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        })
    }

    #[test]
    fn graph_startup_yields_and_holds_the_published_manifest_lock() {
        use std::{fs::OpenOptions, future::poll_fn, task::Poll};

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap()
            .block_on(async {
                let config = empty_membership();
                let key = Key::new(&[37; 32]).unwrap();
                let graph = Graph {
                    id: "startup-lock".into(),
                    inputs: vec![Input::Vector(vec![])],
                    nodes: vec![Node {
                        op: Operator::Add,
                        operands: [Operand::Input(0), Operand::Input(0)],
                        device: Device::Cpu,
                        required_adapter: None,
                        gpu_memory_bytes: 0,
                        grain: 1,
                    }],
                    outputs: vec![0],
                };
                let manifest = manifest_path(&config.journal, &graph.id).unwrap();
                let permit = GRAPH_STARTUPS.acquire().await.unwrap();
                let (started, parked) = tokio::sync::oneshot::channel();
                let (resume, held) = std::sync::mpsc::channel();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(3)).unwrap();
                });
                parked.await.unwrap();

                let mut starting =
                    Box::pin(start_graph(config.clone(), key.clone(), graph, permit));
                let first = poll_fn(|cx| Poll::Ready(starting.as_mut().poll(cx))).await;
                let bound_before_unblocking = manifest.exists();
                resume.send(()).unwrap();
                blocker.await.unwrap();
                assert!(first.is_pending());
                assert!(!bound_before_unblocking);

                tokio::time::timeout(Duration::from_secs(3), async {
                    while !manifest.exists() {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                })
                .await
                .unwrap();
                let competing = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(manifest.with_extension("lock"))
                    .unwrap();
                assert!(competing.try_lock().is_err());

                let (graph, _, _, lock) = starting.await.unwrap();
                assert!(competing.try_lock().is_err());
                drop(lock);
                competing.try_lock().unwrap();
                drop(competing);
                let output = run(config.clone(), key, graph).await.unwrap();
                assert_eq!(output[0].cursor, 0);
                std::fs::remove_dir_all(&config.journal).unwrap();
            });
    }

    #[tokio::test]
    async fn inspection_preserves_completed_and_blocked_branches() {
        let cfg = empty_membership();
        let key = Key::new(&[6; 32]).unwrap();
        let node = |operands| Node {
            operands,
            op: Operator::Add,
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
        };
        let graph = Graph {
            id: "inspect-branched".into(),
            inputs: vec![Input::Vector(vec![3.0])],
            nodes: vec![
                node([Operand::Input(0), Operand::Input(0)]),
                node([Operand::Input(0), Operand::Input(0)]),
                node([Operand::Node(0), Operand::Node(1)]),
                node([Operand::Node(0), Operand::Node(0)]),
                node([Operand::Node(3), Operand::Node(3)]),
            ],
            outputs: vec![2, 4, 0, 3, 0],
        };
        let initial = inspect_graph(&cfg, &key, &graph, false).await.unwrap();
        assert_eq!(initial[0].status, "not_submitted");
        assert_eq!(initial[2].blocked_on, [0, 1]);
        assert_eq!(initial[3].blocked_on, [0]);
        let identity = graph_digest(&graph).unwrap();
        drop(bind_graph(&cfg.journal, &graph.id, &identity, &key).unwrap());
        let plan = graph.compile().unwrap();
        let mut done = vec![None; graph.nodes.len()];
        for (i, value) in [
            (0, Some(6.0_f32)),
            (1, None),
            (3, Some(12.0)),
            (4, Some(24.0)),
        ] {
            let job = graph.job(i, &plan, &done, &identity).unwrap();
            let stem: String = hash(&job.id)
                .unwrap()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let words: Vec<_> = value.map(f32::to_bits).into_iter().collect();
            let state = scheduler::State {
                checkpoint: Checkpoint::new(hash(&job).unwrap(), words.len(), words).unwrap(),
                owner: None,
                intent: None,
                generation: 0,
                decisions: vec![],
                retired: vec![],
                failed: value.is_none().then(|| "branch failed".into()),
                prepare_rejections: vec![],
            };
            let tag = key.sign_journal(&state).unwrap();
            std::fs::write(
                cfg.journal.join(stem).with_extension("json"),
                serde_json::to_vec(&(tag, &state)).unwrap(),
            )
            .unwrap();
            done[i] = Some(Arc::new(state.checkpoint));
        }
        let rows = inspect_graph(&cfg, &key, &graph, false).await.unwrap();
        assert_eq!(
            rows.iter().map(|row| row.status).collect::<Vec<_>>(),
            [
                "completed",
                "failed",
                "waiting_for_predecessors",
                "completed",
                "completed"
            ]
        );
        assert_eq!(rows[1].reason.as_deref(), Some("branch failed"));
        assert_eq!(rows[2].blocked_on, [1]);
        assert_eq!(rows[4].cursor, Some(1));
        std::fs::remove_dir_all(&cfg.journal).unwrap();
    }

    #[test]
    fn graph_status_yields_and_only_reads_the_last_publication() {
        use std::{
            future::poll_fn,
            task::{Context, Poll, Waker},
        };

        let config = empty_membership();
        let key = Key::new(&[17; 32]).unwrap();
        let graph = Graph {
            id: "inspect-queue".into(),
            inputs: vec![Input::Vector(vec![])],
            nodes: vec![Node {
                op: Operator::Add,
                operands: [Operand::Input(0), Operand::Input(0)],
                device: Device::Cpu,
                required_adapter: None,
                gpu_memory_bytes: 0,
                grain: 1,
            }],
            outputs: vec![0],
        };
        let identity = graph_digest(&graph).unwrap();
        let lock = bind_graph(&config.journal, &graph.id, &identity, &key).unwrap();
        let before = std::fs::read_dir(&config.journal).unwrap().count();
        let mut inline = std::pin::pin!(inspect_graph(&config, &key, &graph, false));
        let Poll::Ready(Ok(inline_rows)) = inline
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("status query without a Tokio runtime did not return its report");
        };

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap()
            .block_on(async {
                let (started, parked) = tokio::sync::oneshot::channel();
                let (resume, held) = std::sync::mpsc::channel();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(3)).unwrap();
                });
                parked.await.unwrap();

                let mut query = Box::pin(inspect_graph(&config, &key, &graph, false));
                let first = poll_fn(|cx| Poll::Ready(query.as_mut().poll(cx))).await;
                resume.send(()).unwrap();
                blocker.await.unwrap();
                let yielded = first.is_pending();
                let rows = match first {
                    Poll::Pending => query.await,
                    Poll::Ready(rows) => rows,
                }
                .unwrap();
                let after = std::fs::read_dir(&config.journal).unwrap().count();
                drop(lock);
                std::fs::remove_dir_all(&config.journal).unwrap();

                assert!(
                    yielded,
                    "status query read journals on the scheduler thread"
                );
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].status, "ready");
                assert!(rows[0].cursor.is_none() && rows[0].candidates.is_none());
                assert_eq!(
                    serde_json::to_vec(&rows).unwrap(),
                    serde_json::to_vec(&inline_rows).unwrap()
                );
                assert_eq!(before, after);
            });
    }

    #[tokio::test]
    async fn invalid_kernel_does_not_bind_graph_id() {
        let config = empty_membership();
        let journal = config.journal.clone();
        let key = Key::new(&[7; 32]).unwrap();
        let graph = |name: &str| Graph {
            id: "retry-invalid-kernel".into(),
            inputs: vec![Input::Vector(vec![])],
            nodes: vec![Node {
                op: Operator::Binary(name.into()),
                operands: [Operand::Input(0), Operand::Input(0)],
                device: Device::Cpu,
                required_adapter: None,
                gpu_memory_bytes: 0,
                grain: 1,
            }],
            outputs: vec![0],
        };

        let bad = graph("sum");
        let path = manifest_path(&journal, &bad.id).unwrap();
        let rejected = run(config.clone(), key.clone(), bad).await;
        let bound_after_rejection = path.exists();
        let corrected = run(config.clone(), key.clone(), graph("sum@1")).await;
        let replayed = run(config.clone(), key.clone(), graph("sum@1")).await;
        let conflict = run(config, key, graph("sum@2")).await;
        std::fs::remove_dir_all(journal).unwrap();

        assert!(rejected.unwrap_err().contains("expected versioned kernel"));
        assert!(!bound_after_rejection, "invalid graph ID was committed");
        let corrected = corrected.unwrap();
        let replayed = replayed.unwrap();
        assert_eq!(corrected.len(), 1);
        assert_eq!(replayed[0].checksum, corrected[0].checksum);
        assert!(conflict.unwrap_err().contains("graph ID conflict"));
    }

    #[tokio::test]
    async fn oversized_matrix_does_not_bind_graph_id() {
        let config = empty_membership();
        let key = Key::new(&[8; 32]).unwrap();
        let graph = |id: &str, rows, cols| Graph {
            id: id.into(),
            inputs: vec![
                Input::Matrix {
                    rows,
                    cols: 0,
                    values: vec![],
                },
                Input::Matrix {
                    rows: 0,
                    cols,
                    values: vec![],
                },
            ],
            nodes: vec![Node {
                op: Operator::Matmul,
                operands: [Operand::Input(0), Operand::Input(1)],
                device: Device::Cpu,
                required_adapter: None,
                gpu_memory_bytes: 0,
                grain: 1,
            }],
            outputs: vec![0],
        };

        let mut results = Vec::new();
        for (id, rows, cols, reason) in [
            (
                "extent",
                MAX_BYTES / 4 + 1,
                0,
                "coarse job exceeds wire budget",
            ),
            (
                "output",
                1,
                MAX_BYTES / 4 + 1,
                "coarse job exceeds wire budget",
            ),
            ("overflow", 1, usize::MAX, "work size overflow"),
        ] {
            let bad = graph(id, rows, cols);
            let manifest = manifest_path(&config.journal, &bad.id).unwrap();
            let rejected = run(config.clone(), key.clone(), bad).await;
            let bound_after_rejection = manifest.exists();
            let corrected = run(config.clone(), key.clone(), graph(id, 0, 1)).await;
            results.push((id, reason, rejected, bound_after_rejection, corrected));
        }
        std::fs::remove_dir_all(&config.journal).unwrap();

        for (id, reason, rejected, bound_after_rejection, corrected) in results {
            assert!(rejected.unwrap_err().contains(reason));
            assert!(!bound_after_rejection, "rejected {id} bound its graph ID");
            assert_eq!(corrected.unwrap()[0].cursor, 0);
        }

        let mut chained = graph("chained", MAX_BYTES / 4, 1);
        assert!(chained.compile().is_ok());
        chained.inputs.push(Input::Matrix {
            rows: 1,
            cols: 1,
            values: vec![1],
        });
        chained.nodes.push(Node {
            operands: [Operand::Node(0), Operand::Input(2)],
            op: Operator::Matmul,
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
        });
        chained.outputs = vec![1];
        assert_eq!(
            chained.compile().err().as_deref(),
            Some("coarse job exceeds wire budget at node 1")
        );
    }

    #[tokio::test]
    async fn graph_failure_releases_sibling_journal_before_returning() {
        let config = empty_membership();
        let nodes = ["http://127.0.0.1:0", "http://[::1]:0"].map(|url| scheduler::Node {
            name: url.into(),
            url: url.into(),
            matrix_ns_per_row: 1,
            vector_ns_per_element: 1,
            link_bytes_per_ms: 1,
        });
        std::fs::write(
            config.membership_file.as_ref().unwrap(),
            serde_json::to_vec(&nodes).unwrap(),
        )
        .unwrap();
        let key = Key::new(&[9; 32]).unwrap();
        let node = || Node {
            operands: [Operand::Input(0), Operand::Input(0)],
            op: Operator::Add,
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
        };
        let graph = Graph {
            id: "parallel-failure".into(),
            inputs: vec![Input::Vector(vec![1.0])],
            nodes: vec![node(), node()],
            outputs: vec![0, 1],
        };
        let identity = graph_digest(&graph).unwrap();
        let plan = graph.compile().unwrap();
        let job = |i| graph.job(i, &plan, &[None, None], &identity).unwrap();
        let stem = |job: &Job| {
            hash(&job.id)
                .unwrap()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let sibling_stem = stem(&job(0));
        let failed = job(1);
        let failed_path = config.journal.join(stem(&failed)).with_extension("json");
        let persisted = scheduler::State {
            checkpoint: Checkpoint::new(hash(&failed).unwrap(), 0, vec![]).unwrap(),
            owner: None,
            intent: None,
            generation: 0,
            decisions: vec![],
            retired: vec![],
            failed: Some("fixture child failure".into()),
            prepare_rejections: vec![],
        };
        let tag = key.sign_journal(&persisted).unwrap();
        std::fs::write(failed_path, serde_json::to_vec(&(tag, persisted)).unwrap()).unwrap();

        let result = run(config.clone(), key, graph).await;
        let stem = config.journal.join(sibling_stem);
        assert!(
            stem.with_extension("json").exists(),
            "sibling did not start"
        );
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(stem.with_extension("lock"))
            .unwrap();
        let unlocked = lock.try_lock();
        drop(lock);
        std::fs::remove_dir_all(&config.journal).unwrap();

        assert_eq!(result.unwrap_err(), "fixture child failure");
        unlocked.expect("sibling journal lock still held after the graph returned");
    }
}
