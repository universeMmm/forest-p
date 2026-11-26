//! Physical execution observations published only on the first authorized block commit.
mod store;
use crate::{CommitRecord, ComputeSpec};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use tokio::sync::broadcast;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockDevice {
    Cpu,
    Metal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionScope {
    Block,
    /// Physical pass shared by these logical grants. Identity is scoped to this job.
    MetalBatch {
        first_task: usize,
        blocks: usize,
        block_len: usize,
        last_len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockExecution {
    pub scope: ExecutionScope,
    /// Wall time inside the Rayon arithmetic loop, or device-counter time inside the Metal pass.
    /// None if the device could not supply a usable pair of timestamps.
    pub compute: Option<Duration>,
    /// Elapsed host time on the execution worker, including preparation and sealing.
    /// Excludes waiting for an executor slot and subsequent coordinator verification.
    pub service: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockTimingEvent {
    pub sequence: usize,
    pub task: usize,
    pub generation: u64,
    pub device: BlockDevice,
    pub rows: Range<usize>,
    pub execution: BlockExecution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockCost {
    pub samples: usize,
    pub compute_samples: usize,
    pub service_p75: Duration,
    pub compute_p75: Option<Duration>,
    pub overhead_p75: Option<Duration>,
}
impl BlockCost {
    /// Guard the measured execution component with the non-kernel cost actually paid by this backend.
    pub fn target_cost(self) -> Duration {
        match (self.compute_p75, self.overhead_p75) {
            (Some(compute), Some(overhead)) => {
                compute.saturating_add(overhead).max(self.service_p75)
            }
            _ => self.service_p75,
        }
    }
}

const MIN_SAMPLES: usize = 3;
const HISTORY: usize = 32;
const KEYS: usize = 256;
/// The full job extent is deliberately excluded. Row width and reduction precision affect comparability.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub(super) enum TaskClass {
    Matrix { inner: usize, cols: usize },
    AddF32,
    Registered { name: [u8; 32] },
    DotF32 { precision: Option<(bool, u64, u64)> },
}
impl TaskClass {
    pub fn of(spec: &ComputeSpec) -> Self {
        match spec {
            ComputeSpec::Matrix(s) => Self::Matrix {
                inner: s.a.shape().1,
                cols: s.b.shape().1,
            },
            ComputeSpec::Vector(s) => match s.op {
                crate::VectorOp::Registered(name) => {
                    use sha2::Digest;
                    Self::Registered {
                        name: sha2::Sha256::digest(name.as_bytes()).into(),
                    }
                }
                crate::VectorOp::Add => Self::AddF32,
                crate::VectorOp::Dot => Self::DotF32 {
                    precision: s.dot_precision.map(|p| {
                        let (out, a, r) = p.key();
                        (out == crate::DotOutput::F64, a, r)
                    }),
                },
            },
        }
    }
}
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
struct Geometry {
    width: usize,
    blocks: usize,
    last: usize,
}
impl Geometry {
    fn single(width: usize) -> Self {
        Self {
            width,
            blocks: 1,
            last: width,
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Sample {
    compute: Option<Duration>,
    service: Duration,
}
type Key = (TaskClass, BlockDevice, Geometry);
#[derive(Default)]
pub(super) struct History {
    buckets: HashMap<Key, VecDeque<Sample>>,
    order: VecDeque<Key>,
}
#[derive(Clone)]
pub(super) struct Monitor {
    pub(super) attempts: super::attempts::Log,
    family: TaskClass,
    history: Arc<Mutex<History>>,
    parent: std::sync::Weak<Mutex<History>>,
    closed: Arc<std::sync::atomic::AtomicBool>,
    events: Arc<OnceLock<broadcast::Sender<BlockTimingEvent>>>,
}
/// Estimated device stage for this candidate, expressed in elapsed time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPrediction {
    pub cpu: Duration,
    pub metal: Duration,
    pub completion: Duration,
    /// Weakest contributing history bucket; the full job is not counted as a sample.
    pub min_samples: usize,
    /// A full block/pass was used as a conservative estimate for an unobserved short tail.
    pub used_full_tail: bool,
    /// Comparable complete stages used to calibrate the block-based makespan.
    pub stage_samples: usize,
    /// Extra first-use cost observed on this matrix pipeline on a cold device.
    pub cold_metal_reserve: Duration,
    /// A later CPU grant cannot pass an earlier blocked Metal submission in the row dispatcher.
    pub ordered_cpu_finish: Duration,
}
fn p75(mut values: Vec<Duration>) -> Option<Duration> {
    if values.len() < MIN_SAMPLES {
        return None;
    }
    let rank = (3 * values.len()).div_ceil(4) - 1;
    Some(*values.select_nth_unstable(rank).1)
}
impl Monitor {
    pub fn new(spec: &ComputeSpec) -> Self {
        Self {
            family: TaskClass::of(spec),
            attempts: Default::default(),
            parent: Default::default(),
            closed: Default::default(),
            history: Default::default(),
            events: Default::default(),
        }
    }
    pub fn in_parent(spec: &ComputeSpec, parent: Option<&Arc<Mutex<History>>>) -> Self {
        let mut m = Self::new(spec);
        if let Some(p) = parent {
            m.parent = Arc::downgrade(p);
        }
        m
    }
    pub fn close(&self) {
        self.closed
            .store(true, std::sync::atomic::Ordering::Release);
        *self.history.lock().unwrap() = History::default();
    }
    pub fn subscribe(&self) -> broadcast::Receiver<BlockTimingEvent> {
        self.events
            .get_or_init(|| broadcast::channel(128).0)
            .subscribe()
    }
    pub fn estimate(&self, device: BlockDevice, units: usize) -> Option<BlockCost> {
        if self.closed.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let source = self
            .parent
            .upgrade()
            .unwrap_or_else(|| self.history.clone());
        source
            .lock()
            .unwrap()
            .cost(self.family, device, Geometry::single(units))
    }
    pub fn committed(&self, device: BlockDevice, record: &CommitRecord) {
        let Some(execution) = record.execution else {
            return;
        };
        let geometry = match execution.scope {
            ExecutionScope::Block => Some(Geometry::single(record.rows.len())),
            ExecutionScope::MetalBatch {
                first_task,
                blocks,
                block_len,
                last_len,
            } if first_task == record.task => Some(Geometry {
                width: block_len,
                blocks,
                last: last_len,
            }),
            _ => None,
        };
        if let Some(geometry) = geometry
            && !execution.service.is_zero()
        {
            let key = (self.family, device, geometry);
            let source = self
                .parent
                .upgrade()
                .unwrap_or_else(|| self.history.clone());
            let mut history = source.lock().unwrap();
            if !history.buckets.contains_key(&key) {
                if history.buckets.len() == KEYS
                    && let Some(old) = history.order.pop_front()
                {
                    history.buckets.remove(&old);
                }
                history.order.push_back(key);
            }
            let samples = history.buckets.entry(key).or_default();
            if samples.len() == HISTORY {
                samples.pop_front();
            }
            samples.push_back(Sample {
                compute: execution.compute,
                service: execution.service,
            });
        }
        if let Some(events) = self.events.get() {
            let _ = events.send(BlockTimingEvent {
                sequence: record.sequence,
                task: record.task,
                generation: record.generation,
                device,
                rows: record.rows.clone(),
                execution,
            });
        }
    }
}

impl History {
    fn cost(&self, class: TaskClass, device: BlockDevice, g: Geometry) -> Option<BlockCost> {
        let samples = self.buckets.get(&(class, device, g))?;
        let service_p75 = p75(samples.iter().map(|s| s.service).collect())?;
        let compute: Vec<_> = samples.iter().filter_map(|s| s.compute).collect();
        let overhead = samples
            .iter()
            .filter_map(|s| s.service.checked_sub(s.compute?))
            .collect();
        Some(BlockCost {
            samples: samples.len(),
            compute_samples: compute.len(),
            service_p75,
            compute_p75: p75(compute),
            overhead_p75: p75(overhead),
        })
    }
}
