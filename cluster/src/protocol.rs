//! Version-one coarse execution units. Matrix cursors count rows, add cursors count
//! elements, and a complete dot is one unit of progress (including an empty dot).
use forest_p::{
    AutoJob, ComputeHandle, ComputeResult, Coordinator, DotOutput, DotPrecision, Elements, JobSpec,
    METAL_ROWS, Matrix, Placement, VectorOp, VectorSpec,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    io::{self, BufWriter, Write},
    ops::Range,
};
pub const VERSION: u32 = 1;
pub const MAX_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_JOB_ID_BYTES: usize = 256;
pub(crate) const BULK_RESULT_WORDS: usize = 64 * 1024;
pub type Hash = [u8; 32];
pub type Fallible<T> = Result<T, String>;
pub fn hash<T: Serialize>(v: &T) -> Fallible<Hash> {
    Ok(json_into_digest(v, Sha256::new())?.finalize().into())
}
pub(crate) fn hash_with_len(value: &impl Serialize) -> Fallible<(Hash, usize)> {
    #[derive(Default)]
    struct CountedDigest {
        sha: Sha256,
        len: usize,
    }
    impl Write for CountedDigest {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.len = self
                .len
                .checked_add(bytes.len())
                .ok_or_else(|| io::Error::other("serialized length overflow"))?;
            self.sha.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let digest = json_into_digest(value, CountedDigest::default())?;
    Ok((digest.sha.finalize().into(), digest.len))
}
pub(crate) fn json_into_digest<T: Serialize, D: Write>(value: &T, digest: D) -> Fallible<D> {
    // The serializer emits small writes. Batch them before updating the digest.
    let mut writer = BufWriter::new(digest);
    serde_json::to_writer(&mut writer, value).map_err(err)?;
    writer.into_inner().map_err(err)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Auto,
    Cpu,
    Metal,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Work {
    Matrix {
        rows: usize,
        inner: usize,
        cols: usize,
        a: Vec<i32>,
        b: Vec<i32>,
    },
    Binary {
        name: String,
        a: Vec<f32>,
        b: Vec<f32>,
    },
    Add {
        a: Vec<f32>,
        b: Vec<f32>,
    },
    Dot {
        a: Vec<f32>,
        b: Vec<f32>,
        f64_output: bool,
        abs_tol: f64,
        rel_tol: f64,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub device: Device,
    #[serde(default)]
    pub required_adapter: Option<String>,
    /// Minimum reservation on a Metal adapter. Omission preserves the v1 job digest.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub gpu_memory_bytes: usize,
    pub grain: usize,
    pub work: Work,
}
fn is_zero(n: &usize) -> bool {
    *n == 0
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub(crate) fn validate_binary_name(name: &str) -> Fallible<()> {
    if name.len() > 128 || !name.contains('@') {
        return Err("expected versioned kernel".into());
    }
    Ok(())
}
pub(crate) fn validate_work_size(
    extent: usize,
    input_words: Option<usize>,
    output_words: Option<usize>,
) -> Fallible<usize> {
    let bytes = input_words
        .and_then(|n| n.checked_add(output_words?))
        .and_then(|n| n.checked_mul(4))
        .ok_or("work size overflow")?;
    if bytes > MAX_BYTES || extent > MAX_BYTES / 4 {
        return Err("coarse job exceeds wire budget".into());
    }
    Ok(bytes.max(1))
}
impl Job {
    pub fn extent(&self) -> usize {
        match &self.work {
            Work::Matrix { rows, .. } => *rows,
            Work::Add { a, .. } | Work::Binary { a, .. } => a.len(),
            Work::Dot { .. } => 1,
        }
    }
    pub fn has_operator(&self, info: &Info) -> bool {
        match &self.work {
            Work::Binary { name, .. } => info
                .binary
                .iter()
                .any(|(n, gpu)| n == name && (self.device != Device::Metal || *gpu)),
            _ => true,
        }
    }
    pub fn fits(&self, info: &Info, bytes: usize) -> bool {
        self.has_operator(info)
            && (self.gpu_memory_bytes == 0 || info.gpu_budget_bytes >= self.gpu_memory_bytes)
            && info.bytes >= bytes
            && (self.device != Device::Metal || info.metal.is_some())
            && self
                .required_adapter
                .as_ref()
                .is_none_or(|a| info.metal.as_ref() == Some(a))
    }
    pub fn words(&self, units: usize) -> Option<usize> {
        match &self.work {
            Work::Matrix { cols, .. } => units.checked_mul(*cols),
            Work::Dot {
                f64_output: true, ..
            } => units.checked_mul(2),
            _ => Some(units),
        }
    }
    pub fn validate(&self) -> Fallible<usize> {
        if self.gpu_memory_bytes > 0 && self.device != Device::Metal {
            return Err("GPU memory reservation requires Metal placement".into());
        }
        if self.id.is_empty() || self.id.len() > MAX_JOB_ID_BYTES || self.grain == 0 {
            return Err("invalid job identity or coarse grain".into());
        }
        if self
            .required_adapter
            .as_ref()
            .is_some_and(|v| v.is_empty() || self.device != Device::Metal)
        {
            return Err("adapter pin requires Metal and an adapter name".into());
        }
        if let Work::Binary { name, .. } = &self.work {
            validate_binary_name(name)?;
        }
        let inputs = match &self.work {
            Work::Matrix {
                rows,
                inner,
                cols,
                a,
                b,
            } => {
                if rows.checked_mul(*inner) != Some(a.len())
                    || inner.checked_mul(*cols) != Some(b.len())
                    || *inner > 4096
                    || !a.iter().chain(b).all(|v| (-8..=8).contains(v))
                {
                    return Err("matrix shape/domain".into());
                }
                a.len().checked_add(b.len())
            }
            Work::Add { a, b } | Work::Dot { a, b, .. } | Work::Binary { a, b, .. } => {
                if a.len() != b.len() || !a.iter().chain(b).all(|x| x.is_finite()) {
                    return Err("vector shape/domain".into());
                }
                a.len().checked_add(b.len())
            }
        };
        if let Work::Dot {
            abs_tol, rel_tol, ..
        } = &self.work
            && ![abs_tol, rel_tol]
                .iter()
                .all(|x| x.is_finite() && **x >= 0.0)
        {
            return Err("dot budget".into());
        }
        let extent = self.extent();
        validate_work_size(extent, inputs, self.words(extent))
    }
    pub fn end(&self, start: usize) -> usize {
        start.saturating_add(self.grain).min(self.extent())
    }
    pub async fn compute(&self, c: &Coordinator, start: usize) -> Fallible<Vec<u32>> {
        let end = self.end(start);
        if start >= end {
            return Err("empty or stale work unit".into());
        }
        let handle = match &self.work {
            Work::Matrix {
                inner, cols, a, b, ..
            } => {
                let b = Matrix::new(*inner, *cols, b.clone()).map_err(err)?;
                return compute_matrix(c, self.device, start..end, a, b).await;
            }
            Work::Add { a, b } | Work::Dot { a, b, .. } | Work::Binary { a, b, .. } => {
                let id = format!("unit-{start}");
                let (op, a, b, precision) = match &self.work {
                    Work::Dot {
                        f64_output,
                        abs_tol,
                        rel_tol,
                        ..
                    } => (
                        VectorOp::Dot,
                        a.clone(),
                        b.clone(),
                        Some(DotPrecision {
                            output: if *f64_output {
                                DotOutput::F64
                            } else {
                                DotOutput::F32
                            },
                            abs_tol: *abs_tol,
                            rel_tol: *rel_tol,
                        }),
                    ),
                    _ => (
                        if let Work::Binary { name, .. } = &self.work {
                            c.binary_operator(name).ok_or("missing registered kernel")?
                        } else {
                            VectorOp::Add
                        },
                        a[start..end].to_vec(),
                        b[start..end].to_vec(),
                        None,
                    ),
                };
                if self.device == Device::Auto {
                    c.submit_auto(AutoJob::vector(id, op, a, b, precision))
                        .await
                } else {
                    let mut s = VectorSpec::new(id, op, a, b, 65536);
                    s.dot_precision = precision;
                    if self.device == Device::Metal {
                        s.placement = Placement::Metal
                    }
                    c.submit_compute(s).await
                }
            }
        }
        .map_err(err)?;
        finish_unit(c, handle).await
    }
}

pub(crate) enum PreparedJob {
    Matrix {
        device: Device,
        gpu_memory_bytes: usize,
        rows: usize,
        grain: usize,
        left: Vec<i32>,
        right: Matrix,
    },
    Other(Job),
}

impl PreparedJob {
    pub(crate) fn new(job: Job) -> Fallible<Self> {
        let Work::Matrix {
            rows,
            inner,
            cols,
            a,
            b,
        } = job.work
        else {
            return Ok(Self::Other(job));
        };
        Ok(Self::Matrix {
            device: job.device,
            gpu_memory_bytes: job.gpu_memory_bytes,
            rows,
            grain: job.grain,
            left: a,
            // Move the Vec into the Matrix's shared storage once for this lease.
            right: Matrix::new(inner, cols, b).map_err(err)?,
        })
    }

    pub(crate) fn extent(&self) -> usize {
        match self {
            Self::Matrix { rows, .. } => *rows,
            Self::Other(job) => job.extent(),
        }
    }

    pub(crate) fn end(&self, start: usize) -> usize {
        match self {
            Self::Matrix { rows, grain, .. } => start.saturating_add(*grain).min(*rows),
            Self::Other(job) => job.end(start),
        }
    }

    pub(crate) fn gpu_memory_bytes(&self) -> usize {
        match self {
            Self::Matrix {
                gpu_memory_bytes, ..
            } => *gpu_memory_bytes,
            Self::Other(job) => job.gpu_memory_bytes,
        }
    }

    pub(crate) async fn compute(&self, c: &Coordinator, start: usize) -> Fallible<Vec<u32>> {
        match self {
            Self::Matrix {
                device,
                left,
                right,
                ..
            } => {
                let end = self.end(start);
                compute_matrix(c, *device, start..end, left, right.clone()).await
            }
            Self::Other(job) => job.compute(c, start).await,
        }
    }
}

async fn compute_matrix(
    c: &Coordinator,
    device: Device,
    rows: Range<usize>,
    left: &[i32],
    right: Matrix,
) -> Fallible<Vec<u32>> {
    if rows.is_empty() {
        return Err("empty or stale work unit".into());
    }
    let (inner, _) = right.shape();
    let a = Matrix::new(
        rows.len(),
        inner,
        left[rows.start * inner..rows.end * inner].to_vec(),
    )
    .map_err(err)?;
    let id = format!("unit-{}", rows.start);
    let handle = if device == Device::Auto {
        c.submit_auto(AutoJob::matmul(id, a, right)).await
    } else {
        let mut spec = JobSpec::matmul(id, a, right, 48);
        if device == Device::Metal {
            spec.implementations = vec![METAL_ROWS.into()];
        }
        c.submit_compute(spec).await
    }
    .map_err(err)?;
    finish_unit(c, handle).await
}

async fn finish_unit(c: &Coordinator, handle: ComputeHandle) -> Fallible<Vec<u32>> {
    let result = handle.wait().await;
    c.release_completed(&handle);
    let result: ComputeResult = result.map_err(err)?;
    Ok(match result.output_view().elements {
        Elements::I32(a) => a.iter().map(|&x| x as u32).collect(),
        Elements::F32(a) => a.iter().map(|x| x.to_bits()).collect(),
        Elements::F64(a) => a
            .iter()
            .flat_map(|x| {
                let t = x.to_bits();
                [t as u32, (t >> 32) as u32]
            })
            .collect(),
    })
}
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Grant {
    pub id: String,
    pub job: Hash,
    pub generation: u64,
    pub node: String,
    pub boot: Hash,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub version: u32,
    pub job: Hash,
    pub cursor: usize,
    pub words: Vec<u32>,
    pub checksum: Hash,
}
impl Checkpoint {
    pub fn new(job: Hash, cursor: usize, words: Vec<u32>) -> Fallible<Self> {
        let checksum = Self::checksum(job, cursor, &words)?;
        Ok(Self {
            version: VERSION,
            job,
            cursor,
            words,
            checksum,
        })
    }
    pub(crate) fn append(&mut self, cursor: usize, words: Vec<u32>) -> Fallible<()> {
        self.words.try_reserve(words.len()).map_err(err)?;
        let original_len = self.words.len();
        self.words.extend(words);
        let checksum = match Self::checksum(self.job, cursor, &self.words) {
            Ok(checksum) => checksum,
            Err(error) => {
                self.words.truncate(original_len);
                return Err(error);
            }
        };
        self.version = VERSION;
        self.cursor = cursor;
        self.checksum = checksum;
        Ok(())
    }
    fn checksum(job: Hash, cursor: usize, words: &[u32]) -> Fallible<Hash> {
        hash(&(VERSION, job, cursor, words))
    }
    pub fn verify(&self, j: &Job, digest: Hash) -> Fallible<()> {
        if self.version != VERSION
            || self.job != digest
            || self.cursor > j.extent()
            || (self.cursor != j.extent() && !self.cursor.is_multiple_of(j.grain))
            || Some(self.words.len()) != j.words(self.cursor)
            || Self::checksum(digest, self.cursor, &self.words)? != self.checksum
        {
            return Err("checkpoint identity, extent or checksum".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Info {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub binary: Vec<(String, bool)>,
    pub node: String,
    pub boot: Hash,
    pub revision: u64,
    pub metal: Option<String>,
    pub slots: usize,
    pub used: usize,
    pub bytes: usize,
    pub used_bytes: usize,
    /// Administrator-declared reservable adapter memory; zero means unspecified.
    #[serde(default)]
    pub gpu_budget_bytes: usize,
    #[serde(default)]
    pub gpu_reserved_bytes: usize,
}
#[derive(Debug, Serialize, Deserialize)]
pub enum Call {
    Info,
    Fragment {
        id: Hash,
        total: usize,
        offset: usize,
        bytes: Vec<u8>,
    },
    PrepareTransfer {
        id: Hash,
    },
    Prepare {
        grant: Grant,
        revision: u64,
        job: Box<Job>,
        checkpoint: Checkpoint,
    },
    Step {
        grant: Grant,
        start: usize,
    },
    Release(Grant),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unit {
    pub grant: Grant,
    pub start: usize,
    pub end: usize,
    pub words: Vec<u32>,
    pub checksum: Hash,
}
impl Unit {
    pub fn verify(&self) -> Fallible<bool> {
        Ok(self.checksum == hash(&(&self.grant, self.start, self.end, &self.words))?)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Reply {
    FragmentStored { id: Hash, end: usize },
    Info(Info),
    Prepared(Grant, Hash),
    Pending,
    Unit(Unit),
    Released,
    Unavailable(String),
    Rejected(String),
    Failed(String),
}
