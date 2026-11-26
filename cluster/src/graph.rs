//! Dependency-aware cluster admission. A child job has its own placement, lease and checkpoint.
use crate::{
    protocol::*,
    scheduler::{self, Config},
    transport::Key,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};
use tokio::task::JoinSet;

#[derive(Debug, Serialize, Deserialize)]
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
#[derive(Debug, Serialize, Deserialize)]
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
#[derive(Debug, Serialize, Deserialize)]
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
    Scalar,
}
struct Plan {
    children: Vec<Vec<usize>>,
    remaining: Vec<usize>,
    shapes: Vec<Shape>,
    ready: VecDeque<usize>,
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
        let mut shapes = vec![Shape::Scalar; n];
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
                        abs_tol, rel_tol, ..
                    },
                    [Shape::Vector(a), Shape::Vector(b)],
                ) if a == b && [abs_tol, rel_tol].iter().all(|v| v.is_finite() && *v >= 0.) => {
                    Shape::Scalar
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
        let mut ancestors = self.outputs.clone();
        while let Some(i) = ancestors.pop() {
            if std::mem::replace(&mut required[i], true) {
                continue;
            }
            for operand in self.nodes[i].operands {
                if let Operand::Node(j) = operand {
                    ancestors.push(j);
                }
            }
        }
        let mut ready = ready;
        ready.retain(|&i| required[i]);
        for successors in &mut children {
            successors.retain(|&i| required[i]);
        }
        Ok(Plan {
            children,
            remaining,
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
                        Shape::Scalar => return Err("scalar used as array".into()),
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
    let mut plan = graph.compile()?;
    let identity = graph_digest(graph)?;
    let submitted = manifest_matches(
        &manifest_path(&cfg.journal, &graph.id)?,
        &graph.id,
        &identity,
        key,
    )?;
    let mut done = vec![None; graph.nodes.len()];
    let mut rows = Vec::new();
    while let Some(i) = plan.ready.pop_front() {
        let blocked_on = graph.nodes[i]
            .operands
            .iter()
            .filter_map(|p| match *p {
                Operand::Node(j) if done[j].is_none() => Some(j),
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
            let job = graph.job(i, &plan, &done, &identity)?;
            row.status = if submitted { "ready" } else { "not_submitted" };
            if submitted && let Some(state) = scheduler::inspect_optional(cfg, key, &job)? {
                row.cursor = Some(state.checkpoint.cursor);
                row.owner = state.owner;
                row.reason = state.failed;
                row.status = if row.reason.is_some() {
                    "failed"
                } else if state.checkpoint.cursor == job.extent() {
                    done[i] = Some(Arc::new(state.checkpoint));
                    "completed"
                } else if state.intent.is_some() {
                    "preparing"
                } else if row.owner.is_some() {
                    "active"
                } else {
                    "awaiting_placement"
                };
            }
            if explain && !matches!(row.status, "completed" | "failed") {
                row.candidates = Some(scheduler::explain(cfg, key, &job).await?);
            }
        }
        rows.push(row);
        for &child in &plan.children[i] {
            plan.remaining[child] -= 1;
            if plan.remaining[child] == 0 {
                plan.ready.push_back(child);
            }
        }
    }
    rows.sort_by_key(|r| r.node);
    Ok(rows)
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
        fs::rename(temp, &path).map_err(err)?;
        File::open(dir).and_then(|f| f.sync_all()).map_err(err)?;
    }
    Ok(lock)
}
pub async fn run(config: Arc<Config>, key: Key, graph: Graph) -> Fallible<Vec<Checkpoint>> {
    config.current()?;
    let mut plan = graph.compile()?;
    let identity = graph_digest(&graph)?;
    // Protect the public graph ID against a different graph reusing it after restart.
    let _identity_lock = bind_graph(&config.journal, &graph.id, &identity, &key)?;
    let mut done = vec![None; graph.nodes.len()];
    let mut running = JoinSet::new();
    // Each child journals its own verified prefix. Replaying the same content-addressed graph reuses those journals.
    loop {
        // A child can wait on an empty live membership file and resume upon admission.
        let concurrency = config.current()?.nodes.len().max(1);
        while running.len() < concurrency {
            let Some(i) = plan.ready.pop_front() else {
                break;
            };
            let job = graph.job(i, &plan, &done, &identity)?;
            let cfg = config.clone();
            let k = key.clone();
            running.spawn(async move {
                let digest = hash(&job)?;
                let out = scheduler::run(&cfg, &k, job.clone()).await?;
                out.verify(&job, digest)?;
                if out.cursor != job.extent() {
                    return Err("incomplete predecessor".into());
                }
                Ok::<_, String>((i, out))
            });
        }
        let Some(result) = running.join_next().await else {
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
    graph
        .outputs
        .iter()
        .map(|&i| done[i].as_deref().cloned().ok_or("incomplete graph".into()))
        .collect()
}
