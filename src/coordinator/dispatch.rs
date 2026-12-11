use std::{ops::Range, sync::Arc};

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
    if k > 4096 || !spec.a.matmul_words_in_domain() || !spec.b.matmul_words_in_domain() {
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
        inputs: [spec.a.word_digest(), spec.b.word_digest()],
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
        let job: Arc<str> = spec.job_id.as_str().into();
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| SubmitError::Preparation)?;
        // Tasks cover independent row ranges. The ledger joins all blocks before publication.
        for task in 0..count {
            let start = task * spec.block_height;
            let end = start.saturating_add(spec.block_height).min(m);
            let left_digest = if count == 1 {
                spec.a.word_digest()
            } else {
                auth::words(&spec.a.values()[start * k..end * k])
            };
            blocks.push(Some(RowBlock {
                rows: start..end,
                inputs: [left_digest, description.inputs[1]],
                output_len: (end - start) * n,
            }));
        }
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

#[cfg(test)]
pub(super) fn describe_vector(
    s: &crate::VectorSpec,
    config: &CpuConfig,
    metal: bool,
) -> Result<Description, SubmitError> {
    describe_vector_on(s, config, metal, None)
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
            .filter(|_| {
                s.op == VectorOp::Dot && len >= crate::vector::LARGE_DOT && !Arc::ptr_eq(&s.a, &s.b)
            })
            .and_then(|pool| pool.parallel_input_hashes(&s.a, &s.b))
            .unwrap_or_else(|| vector_inputs(&s.a, &s.b)),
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

fn vector_inputs(a: &[f32], b: &[f32]) -> [Hash; 2] {
    let left = auth::floats(a);
    let right = if std::ptr::eq(a, b) {
        left
    } else {
        auth::floats(b)
    };
    [left, right]
}

fn vector_block(s: &crate::VectorSpec, id: usize, full_inputs: Option<&[Hash; 2]>) -> RowBlock {
    let start = id * s.chunk_len;
    let rows = start..start.saturating_add(s.chunk_len).min(s.a.len());
    let output_len = match s.op {
        crate::VectorOp::Add | crate::VectorOp::Registered(_) => rows.len(),
        crate::VectorOp::Dot => 1,
    };
    RowBlock {
        inputs: full_inputs
            .copied()
            .unwrap_or_else(|| vector_inputs(&s.a[rows.clone()], &s.b[rows.clone()])),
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
                .map(|&id| (id, vector_block(&self.spec, id, None)))
                .collect();
            if self.send.try_send(batch).is_err() {
                return;
            }
        }
    }
}

impl Plan {
    #[cfg(test)]
    pub fn vector(
        s: &crate::VectorSpec,
        desc: &Description,
        cpu: Option<&crate::executor::CpuExecutor>,
    ) -> Self {
        Self::vector_admission(s, desc, cpu, None).0
    }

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
            let full_inputs = (count == 1).then_some(&desc.inputs);
            (
                (0..count)
                    .map(|id| Some(vector_block(s, id, full_inputs)))
                    .collect(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliased_and_distinct_dot_operands_keep_canonical_digests() {
        let shared: Arc<[f32]> = vec![1.0, -0.0, -3.0].into();
        let separate = vec![1.0, 0.0, 4.0].into();
        for right in [Arc::clone(&shared), separate] {
            let spec = crate::VectorSpec::new(
                "dot-inputs",
                crate::VectorOp::Dot,
                Arc::clone(&shared),
                right,
                2,
            );
            let description = describe_vector(&spec, &CpuConfig::default(), false).unwrap();
            assert_eq!(
                description.inputs,
                [auth::floats(&spec.a), auth::floats(&spec.b)]
            );
            let plan = Plan::vector(&spec, &description, None);
            assert_eq!(plan.blocks.len(), 2);
            for (block, rows) in plan.blocks.into_iter().zip([0..2, 2..3]) {
                let block = block.unwrap();
                assert_eq!(block.rows, rows);
                assert_eq!(
                    block.inputs,
                    [
                        auth::floats(&spec.a[rows.clone()]),
                        auth::floats(&spec.b[rows])
                    ]
                );
            }
        }
    }

    #[test]
    fn single_vector_block_reuses_only_full_operand_digests() {
        let mut spec = crate::VectorSpec::new(
            "vector-inputs",
            crate::VectorOp::Add,
            vec![1.0, -0.0, 3.0, 4.0],
            vec![5.0, 6.0, 0.0, 8.0],
            8,
        );
        let mut description = describe_vector(&spec, &CpuConfig::default(), false).unwrap();
        let full = [auth::floats(&spec.a), auth::floats(&spec.b)];
        assert_eq!(description.inputs, full);

        // Stand in for the digests produced during admission to prove the plan reuses them.
        description.inputs = [[1; 32], [2; 32]];
        let plan = Plan::vector(&spec, &description, None);
        let block = plan.blocks[0].as_ref().unwrap();
        assert_eq!(block.rows, 0..4);
        assert_eq!(block.inputs, description.inputs);

        spec.chunk_len = 3;
        let plan = Plan::vector(&spec, &description, None);
        assert_eq!(plan.blocks.len(), 2);
        for (block, rows) in plan.blocks.into_iter().zip([0..3, 3..4]) {
            let block = block.unwrap();
            assert_eq!(block.rows, rows);
            assert_eq!(
                block.inputs,
                [
                    auth::floats(&spec.a[rows.clone()]),
                    auth::floats(&spec.b[rows])
                ]
            );
        }
    }

    #[test]
    fn matrix_plan_covers_all_rows_and_hashes_the_tail() {
        let a = Matrix::new(5, 2, (-5..5).collect()).unwrap();
        let b = Matrix::new(2, 3, vec![1; 6]).unwrap();
        let spec = JobSpec::matmul("matrix-ranges", a, b, 2);
        let description = describe(&spec, &CpuConfig::default(), false).unwrap();
        let plan = Plan::expand(&spec, &description).unwrap();
        assert_eq!(plan.blocks.len(), 3);
        assert_eq!(plan.output.storage_words(), 15);
        for (block, rows) in plan.blocks.into_iter().zip([0..2, 2..4, 4..5]) {
            let block = block.unwrap();
            assert_eq!(block.rows, rows);
            assert_eq!(block.output_len, rows.len() * 3);
            assert_eq!(
                block.inputs,
                [
                    auth::words(&spec.a.values()[rows.start * 2..rows.end * 2]),
                    auth::words(spec.b.values()),
                ]
            );
        }
    }
}
