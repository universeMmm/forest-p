//! CPU and opt-in Metal execution of matrix and vector jobs.
//!
//! A coordinator owns a bounded Rayon pool and an in-memory JobId registry.
//! Submit and wait inside a Tokio runtime. The registry retains completed jobs
//! until explicit release or drop of their scope so that retries can recover their result.

#[cfg(all(test, feature = "metal", target_os = "macos", target_arch = "aarch64"))]
extern crate self as forest_p;
#[cfg(all(test, feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "../tests/support/schedule.rs"]
mod schedule_output;

mod auth;
mod coordinator;
mod executor;
#[cfg(feature = "metal")]
mod metal;
mod model;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub mod timing;

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub use coordinator::adaptive::{
    CpuMoveCost, CpuMoveModel, DispatchDecision, SAVINGS_MARGIN_NS, ServiceSample,
};
pub use coordinator::{Coordinator, JobHandle, JobStatus, Recovery};
pub use model::{
    CPU_ROWS, CommitRecord, CpuConfig, JobError, JobResult, JobSpec, MATMUL_ROWS, METAL_ROWS,
    Matrix, SubmitError,
};

mod precision;
pub use precision::{DotAudit, DotOutput, DotPrecision};
mod compute;
mod vector;
pub use compute::{ComputeResult, ComputeSpec, Elements, Shape, ValueView};
pub use coordinator::ComputeHandle;
pub use coordinator::block_time::{
    BlockCost, BlockDevice, BlockExecution, BlockPrediction, BlockTimingEvent, ExecutionScope,
};
pub use vector::{Placement, VectorOp, VectorOutput, VectorResult, VectorSpec};

pub use coordinator::automatic::{
    AutoJob, DeclinedProbe, ExecutionPlan, LaneStats, PlanDecision, PlanEstimate, PlanReason,
    Reroute, TrialRules,
};

pub use coordinator::graph::{
    GraphError, GraphHandle, GraphNode, GraphOp, GraphResult, GraphSpec, GraphValue, NodeReceipt,
    Operand,
};

pub use coordinator::response::{
    EstimateSource, HorizonCoverage, LockRelease, ResponseBucket, ResponseEstimate, ResponsePool,
    ResponseWindow, WindowStatus,
};

pub use coordinator::response::{SourceProbe, WaitEffect};

mod kernel;
pub use kernel::BinaryKernel;

pub use coordinator::policy::{
    DispatchObservation, FinishEstimate, PolicyChange, PolicyPhase, TailForecast,
};

pub use coordinator::attempts::{AttemptReceipt, LateVerdict};

pub use coordinator::telemetry::ResourceSample;

pub use coordinator::control::ReplaceError;

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub use coordinator::gpu_wait::{GpuWaitComparison, GpuWaitSample};

pub use coordinator::batch::TrialBatch;

pub use coordinator::diagnostics::{
    CalibrationGroup, CalibrationSample, HeldOutResidual, PairedTime, SplitReview, TrialDiagnosis,
    review_bucket_split, summarize_calibration,
};
