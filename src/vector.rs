//! Contiguous rank-one f32 operands. Chunk ranges in commit records index input elements.
use crate::CommitRecord;
use std::sync::Arc;

pub(crate) const LARGE_DOT: usize = 262_144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorOp {
    Add,
    Registered(&'static str),
    Dot,
}

impl VectorOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Registered(name) => name,
            Self::Add => "vector_add_f32@1",
            Self::Dot => "vector_dot_f32@1",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Cpu,
    Metal,
    Mixed,
}

#[derive(Clone, Debug)]
pub struct VectorSpec {
    pub job_id: String,
    pub op: VectorOp,
    pub a: Arc<[f32]>,
    pub b: Arc<[f32]>,
    pub chunk_len: usize,
    pub placement: Placement,
    /// An optional output type and tolerance for dot products. Default dots return correctly rounded f32.
    pub dot_precision: Option<crate::DotPrecision>,
    pub(crate) kernel: Option<Arc<crate::kernel::Registered>>,
}

impl VectorSpec {
    pub fn new(
        id: impl Into<String>,
        op: VectorOp,
        a: impl Into<Arc<[f32]>>,
        b: impl Into<Arc<[f32]>>,
        chunk_len: usize,
    ) -> Self {
        Self {
            job_id: id.into(),
            op,
            a: a.into(),
            b: b.into(),
            chunk_len,
            placement: Placement::Cpu,
            dot_precision: None,
            kernel: None,
        }
    }
}

#[derive(Debug)]
pub enum VectorOutput {
    Vector(Vec<f32>),
    Scalar(f32),
    Scalar64(f64),
}

#[derive(Debug)]
pub struct VectorResult {
    pub job_id: String,
    pub output: VectorOutput,
    pub commits: Vec<CommitRecord>,
    pub dot_audit: Option<crate::DotAudit>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub timeline: Option<crate::timing::Timeline>,
}

pub(crate) fn compute_chunk(spec: &VectorSpec, range: std::ops::Range<usize>, words: &mut [i32]) {
    let pairs = spec.a[range.clone()].iter().zip(&spec.b[range]);
    match spec.op {
        VectorOp::Registered(_) => {
            let f = spec.kernel.as_ref().expect("admitted kernel").kernel.cpu;
            for ((a, b), dst) in pairs.zip(words) {
                *dst = f(*a, *b).to_bits() as i32;
            }
        }
        VectorOp::Add => {
            for ((a, b), dst) in pairs.zip(words) {
                *dst = (a + b).to_bits() as i32;
            }
        }
        VectorOp::Dot => {
            let sum = pairs.fold(0.0_f32, |acc, (a, b)| acc + a * b);
            words[0] = sum.to_bits() as i32;
        }
    }
}
