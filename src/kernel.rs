//! Trusted binary elementwise kernels. The versioned name participates in the result MAC.
use crate::{Coordinator, SubmitError, VectorOp};
use std::sync::Arc;
#[derive(Clone, Copy, Debug)]
pub struct BinaryKernel {
    pub name: &'static str,
    pub cpu: fn(f32, f32) -> f32,
    /// A scalar WGSL expression over x and y. The framework owns bounds, dispatch and storage.
    pub metal_expression: Option<&'static str>,
}
#[derive(Debug)]
pub(crate) struct Registered {
    pub kernel: BinaryKernel,
    #[cfg(feature = "metal")]
    pub pipeline: Option<wgpu::ComputePipeline>,
}
impl Coordinator {
    /// Registration is immutable for the lifetime of the shared execution runtime.
    pub async fn register_binary(&self, kernel: BinaryKernel) -> Result<VectorOp, SubmitError> {
        let (name, version) = kernel
            .name
            .rsplit_once('@')
            .ok_or(SubmitError::UnsupportedOperator)?;
        if name.is_empty()
            || kernel.name.len() > 128
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
            || version.parse::<u32>().ok().is_none_or(|n| n == 0)
            || [
                crate::MATMUL_ROWS,
                VectorOp::Add.name(),
                VectorOp::Dot.name(),
            ]
            .contains(&kernel.name)
        {
            return Err(SubmitError::UnsupportedOperator);
        }
        #[cfg(feature = "metal")]
        let pipeline = match (self.metal_runtime(), kernel.metal_expression) {
            (Some(gpu), Some(source)) => Some(gpu.binary_pipeline(kernel.name, source).await?),
            _ => None,
        };
        self.install_kernel(Arc::new(Registered {
            kernel,
            #[cfg(feature = "metal")]
            pipeline,
        }))?;
        Ok(VectorOp::Registered(kernel.name))
    }
}
