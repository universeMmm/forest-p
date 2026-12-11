//! A node consumes graph inputs or the verified output of predecessor jobs.
//! Node IDs share the parent graph's retry and authentication namespace.
pub(in crate::coordinator) mod projection;
use super::*;
use crate::auth;
use crate::{DotPrecision, Matrix, PlanDecision, Shape, VectorOp, VectorOutput};
use petgraph::{Direction::Incoming, algo::toposort, graphmap::DiGraphMap};
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};
use thiserror::Error;
use tokio::task::JoinSet;

#[derive(Clone, Debug)]
pub enum GraphValue {
    Matrix(Matrix),
    Vector(Arc<[f32]>),
}
impl GraphValue {
    fn shape(&self) -> Shape {
        match self {
            Self::Matrix(m) => Shape::Matrix {
                rows: m.shape().0,
                cols: m.shape().1,
            },
            Self::Vector(v) => Shape::Vector(v.len()),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Input(usize),
    Node(usize),
}
#[derive(Clone, Copy, Debug)]
pub enum GraphOp {
    Registered(&'static str),
    Matmul,
    Add,
    Dot(Option<DotPrecision>),
}
#[derive(Clone, Debug)]
pub struct GraphNode {
    pub job_id: String,
    pub op: GraphOp,
    pub operands: [Operand; 2],
}
#[derive(Clone, Debug)]
pub struct GraphSpec {
    pub id: String,
    pub inputs: Vec<GraphValue>,
    pub nodes: Vec<GraphNode>,
    /// Indices into nodes. The returned outputs preserve this order.
    pub outputs: Vec<usize>,
}

#[derive(Clone, Debug, Error)]
pub enum GraphError {
    #[error("invalid graph: {0}")]
    Invalid(&'static str),
    #[error("incompatible inputs at node {0}")]
    Inputs(usize),
    #[error("graph ID already belongs to a different submission")]
    Conflict,
    #[error("node {node} admission failed: {cause}")]
    Admission { node: usize, cause: SubmitError },
    #[error("node {node} execution failed: {cause}")]
    Execution { node: usize, cause: JobError },
    #[error("graph runtime stopped")]
    Stopped,
}
#[derive(Debug)]
pub struct NodeReceipt {
    /// Critical-path estimate frozen on node admission, relative to graph submission.
    pub projected_graph_finish_at_admission: Option<std::time::Duration>,
    pub node: usize,
    pub job_id: String,
    pub plan: PlanDecision,
    pub submitted: std::time::Duration,
    pub finished: std::time::Duration,
    pub reroutes: Vec<Reroute>,
    pub recoveries: Vec<super::Recovery>,
}
#[derive(Debug)]
pub struct GraphResult {
    pub outputs: Vec<ComputeResult>,
    pub receipts: Vec<NodeReceipt>,
}
type Completion = Result<Arc<GraphResult>, GraphError>;
#[derive(Clone)]
pub struct GraphHandle {
    id: Arc<str>,
    rx: watch::Receiver<Option<Completion>>,
}
impl GraphHandle {
    pub async fn wait(&self) -> Completion {
        let mut rx = self.rx.clone();
        loop {
            if let Some(r) = rx.borrow_and_update().clone() {
                return r;
            }
            rx.changed().await.map_err(|_| GraphError::Stopped)?;
        }
    }
}

type Edges = DiGraphMap<usize, ()>;
type Fingerprint = [u8; 32];
pub(super) type Registry = Arc<Mutex<HashMap<String, (Fingerprint, GraphHandle)>>>;

fn field(h: &mut Sha256, data: &[u8]) {
    h.update((data.len() as u64).to_le_bytes());
    h.update(data);
}
fn number(h: &mut Sha256, n: usize) {
    h.update((n as u64).to_le_bytes());
}

impl GraphSpec {
    fn compile(&self) -> Result<(Edges, Fingerprint, projection::Topology), GraphError> {
        if self.id.is_empty() || self.nodes.is_empty() || self.outputs.is_empty() {
            return Err(GraphError::Invalid("missing ID, nodes or outputs"));
        }
        let n = self.nodes.len();
        if self.outputs.iter().any(|&i| i >= n) {
            return Err(GraphError::Invalid("output index"));
        }
        let mut g = Edges::new();
        let mut ids = HashSet::new();
        let mut hash = Sha256::new();
        field(&mut hash, b"forest-p/graph/v1");
        number(&mut hash, self.inputs.len());
        for value in &self.inputs {
            match value {
                GraphValue::Matrix(m) => {
                    hash.update([0]);
                    number(&mut hash, m.shape().0);
                    number(&mut hash, m.shape().1);
                    hash.update(m.word_digest());
                }
                GraphValue::Vector(v) => {
                    hash.update([1]);
                    number(&mut hash, v.len());
                    hash.update(auth::floats(v));
                }
            }
        }
        number(&mut hash, n);
        for (i, node) in self.nodes.iter().enumerate() {
            if node.job_id.is_empty() || !ids.insert(&node.job_id) {
                return Err(GraphError::Invalid("empty or duplicate node job ID"));
            }
            g.add_node(i);
            field(&mut hash, node.job_id.as_bytes());
            match node.op {
                GraphOp::Registered(name) => {
                    hash.update([4]);
                    field(&mut hash, name.as_bytes());
                }
                GraphOp::Matmul => hash.update([0]),
                GraphOp::Add => hash.update([1]),
                GraphOp::Dot(None) => hash.update([2]),
                GraphOp::Dot(Some(p)) => {
                    if !p.valid() {
                        return Err(GraphError::Inputs(i));
                    }
                    let (out, a, b) = p.key();
                    hash.update([3, u8::from(out == crate::DotOutput::F64)]);
                    hash.update(a.to_le_bytes());
                    hash.update(b.to_le_bytes());
                }
            }
            for port in node.operands {
                match port {
                    Operand::Input(t) if t < self.inputs.len() => {
                        hash.update([0]);
                        number(&mut hash, t);
                    }
                    Operand::Node(t) if t < n => {
                        g.add_edge(t, i, ());
                        hash.update([1]);
                        number(&mut hash, t);
                    }
                    _ => return Err(GraphError::Inputs(i)),
                }
            }
        }
        let order = toposort(&g, None).map_err(|_| GraphError::Invalid("cycle"))?;
        let mut shapes = vec![Shape::Scalar; n];
        let mut classes = vec![String::new(); n];
        for &i in &order {
            let pair = self.nodes[i].operands.map(|p| match p {
                Operand::Input(j) => self.inputs[j].shape(),
                Operand::Node(j) => shapes[j],
            });
            classes[i] = format!("{:?}/{:?}", self.nodes[i].op, pair);
            shapes[i] = match (self.nodes[i].op, pair) {
                (
                    GraphOp::Matmul,
                    [
                        Shape::Matrix { rows, cols: k },
                        Shape::Matrix { rows: k2, cols },
                    ],
                ) if k == k2 => Shape::Matrix { rows, cols },
                (GraphOp::Add | GraphOp::Registered(_), [Shape::Vector(a), Shape::Vector(b)])
                    if a == b =>
                {
                    Shape::Vector(a)
                }
                (GraphOp::Dot(_), [Shape::Vector(a), Shape::Vector(b)]) if a == b => Shape::Scalar,
                _ => return Err(GraphError::Inputs(i)),
            };
        }
        number(&mut hash, self.outputs.len());
        for &o in &self.outputs {
            number(&mut hash, o);
        }
        // Validate and fingerprint the entire submission, but run only ancestors of requested outputs.
        let mut required = vec![false; n];
        for &i in &self.outputs {
            required[i] = true;
        }
        for &i in order.iter().rev() {
            if required[i] {
                for parent in g.neighbors_directed(i, Incoming) {
                    required[parent] = true;
                }
            }
        }
        let order = order.into_iter().filter(|&i| required[i]).collect();
        for (i, &keep) in required.iter().enumerate() {
            if !keep {
                g.remove_node(i);
            }
        }
        let parents = (0..n)
            .map(|i| g.neighbors_directed(i, Incoming).collect())
            .collect();
        Ok((
            g,
            hash.finalize().into(),
            projection::Topology {
                order,
                parents,
                classes,
            },
        ))
    }
    fn job(
        &self,
        i: usize,
        edges: &Edges,
        intermediates: &mut [Option<GraphValue>],
        remaining_dependents: &mut [usize],
    ) -> Result<AutoJob, GraphError> {
        let node = &self.nodes[i];
        let resolve = |port| match port {
            Operand::Input(i) => Some(&self.inputs[i]),
            Operand::Node(i) => intermediates[i].as_ref(),
        };
        let job = match (node.op, node.operands.map(resolve)) {
            (GraphOp::Matmul, [Some(GraphValue::Matrix(a)), Some(GraphValue::Matrix(b))]) => {
                Ok(AutoJob::matmul(&node.job_id, a.clone(), b.clone()))
            }
            (op, [Some(GraphValue::Vector(a)), Some(GraphValue::Vector(b))]) => {
                let (op, p) = match op {
                    GraphOp::Registered(name) => (VectorOp::Registered(name), None),
                    GraphOp::Add => (VectorOp::Add, None),
                    GraphOp::Dot(p) => (VectorOp::Dot, p),
                    _ => return Err(GraphError::Inputs(i)),
                };
                Ok(AutoJob::vector(&node.job_id, op, a.clone(), b.clone(), p))
            }
            _ => Err(GraphError::Inputs(i)),
        }?;
        // The job now owns its operands. Each edge counts once, including repeated operands.
        for parent in edges.neighbors_directed(i, Incoming) {
            remaining_dependents[parent] -= 1;
            if remaining_dependents[parent] == 0 {
                intermediates[parent] = None;
            }
        }
        Ok(job)
    }
}

impl Coordinator {
    /// End the idempotent retry period for exactly this completed or stopped graph.
    pub fn release_graph(&self, handle: &GraphHandle) -> bool {
        let mut jobs = self.graphs.lock().unwrap();
        let terminal = handle.rx.borrow().is_some() || handle.rx.has_changed().is_err();
        if terminal
            && jobs
                .get(handle.id.as_ref())
                .is_some_and(|(_, h)| h.rx.same_channel(&handle.rx))
        {
            jobs.remove(handle.id.as_ref());
            return true;
        }
        false
    }

    pub async fn submit_graph(&self, graph: GraphSpec) -> Result<GraphHandle, GraphError> {
        Handle::try_current().map_err(|_| GraphError::Stopped)?;
        let (graph, edges, fingerprint, topology) = task::spawn_blocking(move || {
            let (e, h, topology) = graph.compile()?;
            Ok::<_, GraphError>((graph, e, h, topology))
        })
        .await
        .map_err(|_| GraphError::Stopped)??;
        let mut jobs = self.graphs.lock().map_err(|_| GraphError::Stopped)?;
        if let Some((existing, handle)) = jobs.get(&graph.id) {
            return if existing == &fingerprint {
                Ok(handle.clone())
            } else {
                Err(GraphError::Conflict)
            };
        }
        let (tx, rx) = watch::channel(None);
        let handle = GraphHandle {
            id: Arc::from(graph.id.as_str()),
            rx,
        };
        jobs.insert(graph.id.clone(), (fingerprint, handle.clone()));
        let c = self.subtask_scope();
        tokio::spawn(async move {
            tx.send_replace(Some(c.execute_graph(graph, edges, topology).await));
        });
        Ok(handle)
    }

    async fn execute_graph(
        &self,
        graph: GraphSpec,
        edges: Edges,
        topology: projection::Topology,
    ) -> Completion {
        let start = Instant::now();
        let required_count = topology.order.len();
        let graph_clock = Arc::new(projection::GraphClock::new(topology, start));
        let n = graph.nodes.len();
        let mut deps: Vec<_> = (0..n)
            .map(|i| edges.neighbors_directed(i, Incoming).count())
            .collect();
        let mut remaining_dependents: Vec<_> = (0..n).map(|i| edges.neighbors(i).count()).collect();
        let mut requested = vec![false; n];
        for &i in &graph.outputs {
            requested[i] = true;
        }
        let mut ready: VecDeque<_> = edges.nodes().filter(|&i| deps[i] == 0).collect();
        let mut running = JoinSet::new();
        let mut intermediates = vec![None; n];
        let mut results = vec![None; n];
        let mut receipts = Vec::with_capacity(required_count);
        let limit = self.runtime.config.workers.saturating_add(1);
        while receipts.len() < required_count {
            while running.len() < limit
                && let Some(i) = ready.pop_front()
            {
                let mut c = self.clone();
                let graph_clock = graph_clock.clone();
                c.graph_node = Some(projection::NodeClock {
                    node: i,
                    graph: graph_clock.clone(),
                });
                let job = graph.job(i, &edges, &mut intermediates, &mut remaining_dependents)?;
                let ready_at = start.elapsed();
                let need_value = remaining_dependents[i] != 0;
                let keep_result = requested[i];
                running.spawn(async move {
                    let h = c
                        .submit_auto(job)
                        .await
                        .map_err(|cause| GraphError::Admission { node: i, cause })?;
                    let plan = h.plan().unwrap();
                    let cost = plan
                        .candidates
                        .iter()
                        .find(|p| p.plan == plan.selected)
                        .and_then(|p| p.service_projection);
                    graph_clock.started(i, ready_at, cost);
                    let node = c.graph_node.as_ref().unwrap();
                    let original = cost.and_then(|d| ready_at.checked_add(d));
                    let projection = node.compare(
                        start,
                        policy::FinishEstimate::from_plans(original, original, false),
                    );
                    let value = h
                        .wait()
                        .await
                        .map_err(|cause| GraphError::Execution { node: i, cause })?;
                    let finished = start.elapsed();
                    graph_clock.finished(i, finished);
                    let receipt = NodeReceipt {
                        projected_graph_finish_at_admission: projection.original,
                        reroutes: h.reroutes(),
                        recoveries: h.recoveries(),
                        node: i,
                        job_id: h.job_id().into(),
                        plan: h.plan().unwrap().clone(),
                        submitted: ready_at,
                        finished,
                    };
                    // Node IDs are unique in this private scope. The graph owns any result it uses.
                    c.release_completed(&h);
                    drop(h);
                    let derived = match &value {
                        ComputeResult::Matrix(m) if need_value => {
                            Some(GraphValue::Matrix(m.matrix.clone()))
                        }
                        ComputeResult::Vector(v) if need_value => {
                            let v = v.clone();
                            Some(
                                task::spawn_blocking(move || match &v.output {
                                    VectorOutput::Vector(x) => {
                                        Ok(GraphValue::Vector(Arc::from(x.as_slice())))
                                    }
                                    _ => Err(GraphError::Inputs(i)),
                                })
                                .await
                                .map_err(|_| GraphError::Stopped)??,
                            )
                        }
                        _ => None,
                    };
                    Ok::<_, GraphError>((i, keep_result.then_some(value), derived, receipt))
                });
            }
            let (i, value, derived, receipt) = running
                .join_next()
                .await
                .ok_or(GraphError::Stopped)?
                .map_err(|_| GraphError::Stopped)??;
            intermediates[i] = derived;
            results[i] = value;
            receipts.push(receipt);
            for j in edges.neighbors(i) {
                deps[j] -= 1;
                if deps[j] == 0 {
                    ready.push_back(j);
                }
            }
        }
        receipts.sort_by_key(|r| r.node);
        let outputs = graph
            .outputs
            .iter()
            .map(|&i| results[i].clone().ok_or(GraphError::Stopped))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(GraphResult { outputs, receipts }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediates_live_until_the_last_dependent_takes_its_operands() {
        use Operand::{Input, Node};
        let graph = GraphSpec {
            id: "fan-out".into(),
            inputs: vec![GraphValue::Vector(Arc::from([1.]))],
            nodes: [
                [Input(0), Input(0)],
                [Node(0), Node(0)],
                [Node(0), Input(0)],
            ]
            .into_iter()
            .enumerate()
            .map(|(i, operands)| GraphNode {
                job_id: format!("node-{i}"),
                op: GraphOp::Add,
                operands,
            })
            .collect(),
            outputs: vec![1, 2],
        };
        let (edges, _, _) = graph.compile().unwrap();
        let mut remaining = [2, 0, 0];
        let value: Arc<[f32]> = Arc::from([2.]);
        let weak = Arc::downgrade(&value);
        let mut intermediates = [Some(GraphValue::Vector(value)), None, None];

        let first = graph
            .job(1, &edges, &mut intermediates, &mut remaining)
            .unwrap();
        assert_eq!(remaining[0], 1);
        assert_eq!(weak.strong_count(), 3);
        drop(first);
        assert_eq!(weak.strong_count(), 1);

        let last = graph
            .job(2, &edges, &mut intermediates, &mut remaining)
            .unwrap();
        assert_eq!(remaining[0], 0);
        assert!(intermediates[0].is_none());
        assert_eq!(weak.strong_count(), 1);
        drop(last);
        assert!(weak.upgrade().is_none());
    }
}
