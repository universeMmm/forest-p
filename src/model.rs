use std::{
    fmt,
    ops::Range,
    sync::{Arc, OnceLock},
};

use thiserror::Error;

pub const MATMUL_ROWS: &str = "matmul_i32_rows@1";
pub const CPU_ROWS: &str = "cpu.rows.v1";
pub const METAL_ROWS: &str = "metal.rows.v1";
pub(crate) const CPU_ID: &str = "cpu0";

#[derive(Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Arc<MatrixData>,
}

struct MatrixData {
    values: Vec<i32>,
    word_digest: OnceLock<crate::auth::Hash>,
    matmul_domain: OnceLock<bool>,
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("values", &self.values())
            .finish()
    }
}

impl PartialEq for Matrix {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape()
            && (Arc::ptr_eq(&self.data, &other.data) || self.values() == other.values())
    }
}

impl Eq for Matrix {}

impl Matrix {
    pub fn new(rows: usize, cols: usize, values: Vec<i32>) -> Result<Self, SubmitError> {
        if element_count(rows, cols)? != values.len() {
            return Err(SubmitError::Shape);
        }
        Ok(Self {
            rows,
            cols,
            data: Arc::new(MatrixData {
                values,
                word_digest: OnceLock::new(),
                matmul_domain: OnceLock::new(),
            }),
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn values(&self) -> &[i32] {
        &self.data.values
    }

    pub(crate) fn matmul_words_in_domain(&self) -> bool {
        *self
            .data
            .matmul_domain
            .get_or_init(|| self.values().iter().all(|x| (-8..=8).contains(x)))
    }

    pub(crate) fn word_digest(&self) -> crate::auth::Hash {
        *self
            .data
            .word_digest
            .get_or_init(|| crate::auth::words(self.values()))
    }
}

pub(crate) fn element_count(rows: usize, cols: usize) -> Result<usize, SubmitError> {
    rows.checked_mul(cols)
        .filter(|&n| n <= (isize::MAX as usize) / size_of::<i32>())
        .ok_or(SubmitError::Size)
}

#[derive(Clone, Debug)]
pub struct JobSpec {
    pub job_id: String,
    pub operator: String,
    pub implementations: Vec<String>,
    pub a: Matrix,
    pub b: Matrix,
    pub block_height: usize,
}

impl JobSpec {
    pub fn matmul(job_id: impl Into<String>, a: Matrix, b: Matrix, block_height: usize) -> Self {
        Self {
            job_id: job_id.into(),
            operator: MATMUL_ROWS.into(),
            implementations: vec![CPU_ROWS.into()],
            a,
            b,
            block_height,
        }
    }
}

/// Limits on one expanded job. `workers` is shared by every job in a coordinator.
#[derive(Clone, Debug)]
pub struct CpuConfig {
    pub workers: usize,
    pub max_output_bytes: usize,
    pub max_blocks: usize,
}

impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            workers: std::thread::available_parallelism().map_or(1, |n| n.get()),
            max_output_bytes: 256 * 1024 * 1024,
            max_blocks: 65_536,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum SubmitError {
    #[error("operand shapes or data lengths do not match")]
    Shape,
    #[error("matrix size is not representable")]
    Size,
    #[error("job ID must be nonempty and fit the result authentication format")]
    JobId,
    #[error("block height or chunk length must be positive")]
    BlockHeight,
    #[error("input exceeds the supported domain (K <= 4096, values in -8..=8)")]
    Domain,
    #[error("vector input must be finite and the operation within the supported f32 range")]
    FloatDomain,
    #[error("dot precision requires a dot operation and finite nonnegative tolerances")]
    InvalidPrecision,
    #[error("no compatible registered implementation for this job")]
    UnsupportedOperator,
    #[error("job exceeds the configured output or block budget")]
    Capacity,
    #[error("invalid task graph")]
    InvalidDag,
    #[error("job ID already belongs to a different description")]
    JobIdConflict,
    #[error("cannot initialize coordinator: {0}")]
    Initialization(String),
    #[error("submission requires a running Tokio runtime")]
    NoRuntime,
    #[error("job preparation failed")]
    Preparation,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum JobError {
    #[doc(hidden)]
    #[error("attempt {task}/g{generation}: {error}")]
    Attempt {
        task: usize,
        generation: u64,
        error: Box<JobError>,
    },
    #[error("Metal execution failed for task {task}: {reason}")]
    Metal { task: usize, reason: String },
    #[error("invalid result for task {task}: {reason}")]
    InvalidResult { task: usize, reason: &'static str },
    #[error("different authenticated result already committed for task {0}")]
    Conflict(usize),
    #[error("execution stopped before publication")]
    Stopped,
    #[error("job outputs are incomplete")]
    Incomplete,
    #[error("vector arithmetic produced a non-finite output")]
    NonFiniteOutput,
    #[error("closest {output:?} scalar exceeds the requested dot-product error budget")]
    PrecisionUnattainable { output: crate::DotOutput },
    #[error("could not allocate the final matrix")]
    Allocation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitRecord {
    /// Local timing of the authorized execution that produced this commit.
    pub execution: Option<crate::BlockExecution>,
    pub sequence: usize,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub committed_ns: u64,
    /// T0, T1, ... in output-row order. Sequence follows actual arrival order.
    pub task: usize,
    pub generation: u64,
    pub executor: &'static str,
    pub implementation: &'static str,
    /// Matrix output rows or vector input element indices covered by this grant.
    pub rows: Range<usize>,
    /// Identity of the first accepted return envelope for this task.
    pub source_event: String,
    /// Canonical SHA-256 of the two inputs bound into the accepted grant's HMAC.
    pub input_sha256: [[u8; 32]; 2],
    pub output_sha256: [u8; 32],
}

#[derive(Debug)]
pub struct JobResult {
    pub job_id: String,
    pub matrix: Matrix,
    pub commits: Vec<CommitRecord>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub timeline: Option<crate::timing::Timeline>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_clones_share_value_checks_without_affecting_equality() {
        let values = vec![i32::MIN, -1, 0, i32::MAX];
        let matrix = Matrix::new(2, 2, values.clone()).unwrap();
        let same = Matrix::new(2, 2, values.clone()).unwrap();
        let reshaped = Matrix::new(1, 4, values.clone()).unwrap();
        assert!(matrix.data.word_digest.get().is_none());
        assert!(matrix.data.matmul_domain.get().is_none());

        let expected = crate::auth::words(&values);
        assert_eq!(matrix.clone().word_digest(), expected);
        assert_eq!(matrix.data.word_digest.get(), Some(&expected));
        assert!(!matrix.clone().matmul_words_in_domain());
        assert_eq!(matrix.data.matmul_domain.get(), Some(&false));
        assert!(same.data.word_digest.get().is_none());
        assert!(same.data.matmul_domain.get().is_none());
        assert_eq!(matrix, same);
        assert_ne!(matrix, reshaped);
        assert_eq!(reshaped.word_digest(), expected);
        let valid = Matrix::new(1, 2, vec![-8, 8]).unwrap();
        assert!(valid.matmul_words_in_domain());
        assert_eq!(valid.data.matmul_domain.get(), Some(&true));
        assert!(valid.data.word_digest.get().is_none());
    }
}
