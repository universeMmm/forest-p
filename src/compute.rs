//! Shared submission and data views for the registered numeric operators.
use crate::{JobResult, JobSpec, VectorOutput, VectorResult, VectorSpec};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum ComputeSpec {
    Matrix(JobSpec),
    Vector(VectorSpec),
}
impl From<JobSpec> for ComputeSpec {
    fn from(s: JobSpec) -> Self {
        Self::Matrix(s)
    }
}
impl From<VectorSpec> for ComputeSpec {
    fn from(s: VectorSpec) -> Self {
        Self::Vector(s)
    }
}
impl ComputeSpec {
    pub(crate) fn id(&self) -> &str {
        match self {
            Self::Matrix(s) => &s.job_id,
            Self::Vector(s) => &s.job_id,
        }
    }
    pub(crate) fn work(&self, extent: usize) -> u64 {
        match self {
            Self::Matrix(s) => (extent as u64)
                .saturating_mul(s.a.shape().1 as u64)
                .saturating_mul(s.b.shape().1 as u64),
            Self::Vector(_) => extent as u64,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ComputeResult {
    Matrix(Arc<JobResult>),
    Vector(Arc<VectorResult>),
}

/// Shape of a contiguous value. Matrices use row-major element order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Scalar,
    Vector(usize),
    Matrix { rows: usize, cols: usize },
}

/// Typed, borrowed elements of a value. A scalar has exactly one element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Elements<'a> {
    I32(&'a [i32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueView<'a> {
    pub shape: Shape,
    pub elements: Elements<'a>,
}

impl<'a> ValueView<'a> {
    fn matrix(m: &'a crate::Matrix) -> Self {
        let (rows, cols) = m.shape();
        Self {
            shape: Shape::Matrix { rows, cols },
            elements: Elements::I32(m.values()),
        }
    }
    fn vector(v: &'a [f32]) -> Self {
        Self {
            shape: Shape::Vector(v.len()),
            elements: Elements::F32(v),
        }
    }
}

impl ComputeSpec {
    pub fn input_views(&self) -> [ValueView<'_>; 2] {
        match self {
            Self::Matrix(s) => [ValueView::matrix(&s.a), ValueView::matrix(&s.b)],
            Self::Vector(s) => [ValueView::vector(&s.a), ValueView::vector(&s.b)],
        }
    }
}

impl ComputeResult {
    pub fn output_view(&self) -> ValueView<'_> {
        match self {
            Self::Matrix(r) => ValueView::matrix(&r.matrix),
            Self::Vector(r) => match &r.output {
                VectorOutput::Scalar(x) => ValueView {
                    shape: Shape::Scalar,
                    elements: Elements::F32(std::slice::from_ref(x)),
                },
                VectorOutput::Scalar64(x) => ValueView {
                    shape: Shape::Scalar,
                    elements: Elements::F64(std::slice::from_ref(x)),
                },
                VectorOutput::Vector(v) => ValueView::vector(v),
            },
        }
    }
}
