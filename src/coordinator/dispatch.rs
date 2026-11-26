use std::{ops::Range, sync::Arc};

use petgraph::{Direction::Incoming, algo::toposort, graphmap::DiGraphMap};

use crate::{
    auth::{self, Hash},
    executor::Routes,
    model::*,
};

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Description {
    pub(super) routes: Routes,
    shapes: [crate::Shape; 2],
    inputs: [Hash; 2],
    operator: String,
    implementations: Vec<String>,
    height: usize,
    precision: Option<(crate::DotOutput, u64, u64)>,
}

pub(super) struct Plan {
    pub job: Arc<str>,
    pub routes: Routes,
    pub blocks: Vec<Option<RowBlock>>,
    pub incoming: Option<tokio::sync::mpsc::Receiver<BlockBatch>>,
    pub output: OutputLayout,
    pub dot_check: Option<crate::precision::DotCheck>,
    pub pending_exact: Option<crate::precision::PendingExact>,
}

#[derive(Clone, Copy)]
pub(super) enum OutputLayout {
    Matrix(usize, usize),
    Vector(crate::VectorOp, usize),
}

impl OutputLayout {
    pub fn storage_words(self) -> usize {
        match self {
            Self::Matrix(m, n) => m * n,
            Self::Vector(_, words) => words,
        }
    }
    pub fn operator(self) -> &'static str {
        match self {
            Self::Matrix(_, _) => MATMUL_ROWS,
            Self::Vector(op, _) => op.name(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct RowBlock {
    pub rows: Range<usize>,
    pub inputs: [Hash; 2],
    pub output_len: usize,
}

fn block_count(spec: &JobSpec) -> usize {
    let (m, k) = spec.a.shape();
    if k == 0 || spec.b.shape().1 == 0 {
        0
    } else {
        m.div_ceil(spec.block_height)
    }
}

pub(super) fn describe(
    spec: &JobSpec,
    config: &CpuConfig,
    metal_available: bool,
) -> Result<Description, SubmitError> {
    let (m, k) = spec.a.shape();
    let (bk, n) = spec.b.shape();
    if spec.job_id.is_empty() || u32::try_from(spec.job_id.len()).is_err() {
        return Err(SubmitError::JobId);
    }
    if k != bk {
        return Err(SubmitError::Shape);
    }
    if spec.block_height == 0 {
        return Err(SubmitError::BlockHeight);
    }
    let routes = Routes::resolve(spec, metal_available)?;
    let count = element_count(m, n)?;
    if count * 4 > config.max_output_bytes || block_count(spec) > config.max_blocks {
        return Err(SubmitError::Capacity);
    }
    if k > 4096
        || spec
            .a
            .values()
            .iter()
            .chain(spec.b.values())
            .any(|x| !(-8..=8).contains(x))
    {
        return Err(SubmitError::Domain);
    }
    let mut implementations = spec.implementations.clone();
    implementations.sort();
    implementations.dedup();
    Ok(Description {
        routes,
        shapes: [
            crate::Shape::Matrix { rows: m, cols: k },
            crate::Shape::Matrix { rows: bk, cols: n },
        ],
        inputs: [auth::words(spec.a.values()), auth::words(spec.b.values())],
        operator: spec.operator.clone(),
        implementations,
        height: spec.block_height,
        precision: None,
    })
}

impl Plan {
    pub fn expand(spec: &JobSpec, description: &Description) -> Result<Self, SubmitError> {
        let (m, k) = spec.a.shape();
        let n = spec.b.shape().1;
        let count = block_count(spec);
        // The join has a distinct node even for an empty or zero-inner-dimension job.
        let join = count;
        let mut graph = DiGraphMap::<usize, ()>::new();
        graph.add_node(join);
        let job: Arc<str> = spec.job_id.as_str().into();
        let mut blocks = Vec::with_capacity(count);
        for task in 0..count {
            graph.add_edge(task, join, ());
            let start = task * spec.block_height;
            let end = start.saturating_add(spec.block_height).min(m);
            let a = &spec.a.values()[start * k..end * k];
            blocks.push(Some(RowBlock {
                rows: start..end,
                inputs: [auth::words(a), description.inputs[1]],
                output_len: (end - start) * n,
            }));
        }
        validate_graph(&graph, join)?;
        Ok(Self {
            blocks,
            incoming: None,
            routes: description.routes,
            job,
            output: OutputLayout::Matrix(m, n),
            dot_check: None,
            pending_exact: None,
        })
    }
}

pub(super) fn describe_vector_on(
    s: &crate::VectorSpec,
    config: &CpuConfig,
    metal: bool,
    cpu: Option<&crate::executor::CpuExecutor>,
) -> Result<Description, SubmitError> {
    use crate::VectorOp;
    if s.job_id.is_empty() || u32::try_from(s.job_id.len()).is_err() {
        return Err(SubmitError::JobId);
    }
    if s.chunk_len == 0 {
        return Err(SubmitError::BlockHeight);
    }
    if s.a.len() != s.b.len() {
        return Err(SubmitError::Shape);
    }
    if let Some(p) = s.dot_precision {
        if s.op != VectorOp::Dot || !p.valid() {
            return Err(SubmitError::InvalidPrecision);
        }
        if p.output == crate::DotOutput::F64 && config.max_output_bytes < 8 {
            return Err(SubmitError::Capacity);
        }
    }
    let routes = Routes::vector(s.placement, metal)?;
    let len = s.a.len();
    let chunks = len.div_ceil(s.chunk_len);
    let words = match s.op {
        VectorOp::Add | VectorOp::Registered(_) => len,
        VectorOp::Dot => chunks.max(1),
    };
    if chunks > config.max_blocks || words > config.max_output_bytes / 4 {
        return Err(SubmitError::Capacity);
    }
    // A finite absolute-sum bound keeps even cancellation-heavy partials in the f32 domain.
    let mut bound = 0.0_f64;
    for (&a, &b) in s.a.iter().zip(s.b.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(SubmitError::FloatDomain);
        }
        let (x, y) = (f64::from(a), f64::from(b));
        bound = match s.op {
            VectorOp::Registered(_) => 0.,
            VectorOp::Add => (x + y).abs(),
            VectorOp::Dot => bound + (x * y).abs(),
        };
        if bound > f64::from(f32::MAX) {
            return Err(SubmitError::FloatDomain);
        }
    }
    Ok(Description {
        routes,
        shapes: [crate::Shape::Vector(len); 2],
        inputs: cpu
            .filter(|_| s.op == VectorOp::Dot && s.a.len() >= crate::vector::LARGE_DOT)
            .and_then(|pool| pool.parallel_input_hashes(&s.a, &s.b))
            .unwrap_or_else(|| [auth::floats(&s.a), auth::floats(&s.b)]),
        operator: s.op.name().into(),
        implementations: vec![],
        height: s.chunk_len,
        precision: s.dot_precision.map(|p| p.key()),
    })
}

pub(super) type BlockBatch = Vec<(usize, RowBlock)>;

pub(super) struct BlockProducer {
    spec: crate::VectorSpec,
    order: Vec<usize>,
    batch_len: usize,
    send: tokio::sync::mpsc::Sender<BlockBatch>,
}

const MAX_HASH_BATCH: usize = 8;
const HASH_BATCH_BYTES: usize = 256 * 1024;

fn vector_block(s: &crate::VectorSpec, id: usize) -> RowBlock {
    let start = id * s.chunk_len;
    let rows = start..start.saturating_add(s.chunk_len).min(s.a.len());
    let output_len = match s.op {
        crate::VectorOp::Add | crate::VectorOp::Registered(_) => rows.len(),
        crate::VectorOp::Dot => 1,
    };
    RowBlock {
        inputs: [
            auth::floats(&s.a[rows.clone()]),
            auth::floats(&s.b[rows.clone()]),
        ],
        rows,
        output_len,
    }
}

impl BlockProducer {
    /// Run on the original blocking admission thread. Capacity covers *every*
    /// message: a stalled consumer cannot block this thread or keep a GPU slot.
    pub fn finish(self) {
        for ids in self.order.chunks(self.batch_len) {
            if self.send.is_closed() {
                return;
            }
            let batch = ids
                .iter()
                .map(|&id| (id, vector_block(&self.spec, id)))
                .collect();
            if self.send.try_send(batch).is_err() {
                return;
            }
        }
    }
}

impl Plan {

    pub fn vector_admission(
        s: &crate::VectorSpec,
        desc: &Description,
        cpu: Option<&crate::executor::CpuExecutor>,
        gpu_batch: Option<usize>,
    ) -> (Self, Option<BlockProducer>) {
        let dot_check = (s.op == crate::VectorOp::Dot).then(|| crate::precision::DotCheck::new(s));
        let pending_exact = dot_check.as_ref().and_then(|check| cpu?.prepare_dot(check));
        let count = s.a.len().div_ceil(s.chunk_len);
        let streamed = gpu_batch.filter(|&pass| {
            dot_check.is_some()
                && s.a.len() >= crate::vector::LARGE_DOT
                && count >= MAX_HASH_BATCH
                && (s.placement != crate::Placement::Metal || count > pass)
        });
        let (blocks, incoming, producer) = if let Some(batch_size) = streamed {
            let mut order = Vec::with_capacity(count);
            if s.placement == crate::Placement::Mixed {
                let width = batch_size * 2;
                for lo in (0..count).step_by(width) {
                    let hi = lo.saturating_add(width).min(count);
                    order.extend((lo + 1..hi).step_by(2));
                    order.extend((lo..hi).step_by(2));
                }
            } else {
                order.extend(0..count);
            }
            let pair_bytes = 2 * std::mem::size_of::<f32>();
            let batch_len = (HASH_BATCH_BYTES / pair_bytes / s.chunk_len).clamp(1, MAX_HASH_BATCH);
            let (send, recv) = tokio::sync::mpsc::channel(count.div_ceil(batch_len));
            (
                vec![None; count],
                Some(recv),
                Some(BlockProducer {
                    spec: s.clone(),
                    order,
                    batch_len,
                    send,
                }),
            )
        } else {
            (
                (0..count).map(|id| Some(vector_block(s, id))).collect(),
                None,
                None,
            )
        };
        let words = match s.op {
            crate::VectorOp::Add | crate::VectorOp::Registered(_) => s.a.len(),
            crate::VectorOp::Dot => count,
        };
        (
            Self {
                job: Arc::from(s.job_id.as_str()),
                routes: desc.routes,
                output: OutputLayout::Vector(s.op, words),
                dot_check,
                pending_exact,
                blocks,
                incoming,
            },
            producer,
        )
    }
}

fn validate_graph(graph: &DiGraphMap<usize, ()>, join: usize) -> Result<(), SubmitError> {
    toposort(graph, None).map_err(|_| SubmitError::InvalidDag)?;
    if !graph.contains_node(join)
        || graph.node_count() != join + 1
        || graph.edge_count() != join
        || graph.neighbors_directed(join, Incoming).count() != join
        || !(0..join).all(|task| graph.contains_edge(task, join))
    {
        return Err(SubmitError::InvalidDag);
    }
    Ok(())
}
