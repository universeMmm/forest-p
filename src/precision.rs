//! Publication check for dot products of finite binary32 operands.
//! Every input is an integer multiple of 2^-149. Every exact product is a
//! multiple of 2^-298. Signed integer accumulation loses no low bits.
use crate::{JobError, VectorOutput, VectorSpec};
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::{ToPrimitive, Zero};
use std::sync::Arc;

const SCALE: i32 = 298;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DotOutput {
    F32,
    F64,
}

/// Budgets apply to the final returned scalar, relative to the exact dot of the
/// submitted f32 values. Both tolerances must be finite and nonnegative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DotPrecision {
    pub output: DotOutput,
    pub abs_tol: f64,
    pub rel_tol: f64,
}

impl DotPrecision {
    pub(crate) fn valid(self) -> bool {
        [self.abs_tol, self.rel_tol]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0)
    }
    pub(crate) fn key(self) -> (DotOutput, u64, u64) {
        (
            self.output,
            self.abs_tol.abs().to_bits(),
            self.rel_tol.abs().to_bits(),
        )
    }
}

#[derive(Clone, Debug)]
pub struct DotAudit {
    pub requested: Option<DotPrecision>,
    /// Device partials joined in chunk order and rounded to the requested output type.
    pub candidate: Option<f64>,
    /// The verified scalar differs bitwise from the joined device candidate.
    pub corrected_on_cpu: bool,
    /// Diagnostic, rounded to binary64. Budget comparisons themselves are exact.
    pub absolute_error_estimate: f64,
    /// Time spent joining, checking and rounding, after all chunk commits.
    pub verification_time: std::time::Duration,
    /// Wall time of the exact reference on a reserved CPU worker, if started early.
    pub early_exact_time: Option<std::time::Duration>,
    /// Portion of early_exact_time elapsed before the final candidate join began.
    pub exact_time_before_join: std::time::Duration,
}

pub(crate) struct PreparedExact {
    total: BigInt,
    start: std::time::Instant,
    end: std::time::Instant,
}
pub(crate) type PendingExact = tokio::sync::oneshot::Receiver<PreparedExact>;

#[derive(Clone)]
pub(crate) struct DotCheck {
    a: Arc<[f32]>,
    b: Arc<[f32]>,
    requested: Option<DotPrecision>,
}

fn f32_units(x: f32) -> (i64, u32) {
    let bits = x.to_bits();
    let exponent = (bits >> 23) & 255;
    let fraction = bits & 0x7fffff;
    let significand = if exponent == 0 {
        fraction
    } else {
        fraction | (1 << 23)
    };
    let signed = if x.is_sign_negative() {
        -i64::from(significand)
    } else {
        i64::from(significand)
    };
    (signed, exponent.saturating_sub(1))
}

fn exact_dot(a: &[f32], b: &[f32]) -> BigInt {
    // Finite f32 operands shift by 0..=253, so product shifts are 0..=506.
    // Bin k holds signed coefficients of 2^(16*k) in units of 2^-298.
    const BIN_BITS: u32 = 16;
    const BINS: usize = (506 / BIN_BITS + 1) as usize;
    let mut bins = [0i128; BINS];
    for (&a, &b) in a.iter().zip(b) {
        let (x, sx) = f32_units(a);
        let (y, sy) = f32_units(b);
        let shift = sx + sy;
        // Each 24x24-bit product shifted by at most 15 has magnitude < 2^63.
        // Even usize::MAX terms on a 64-bit target sum to magnitude < 2^127.
        let coefficient = (x * y) << (shift % BIN_BITS);
        bins[(shift / BIN_BITS) as usize] += i128::from(coefficient);
    }

    let mut total = BigInt::zero();
    for (i, coefficient) in bins.into_iter().enumerate() {
        if coefficient != 0 {
            total += BigInt::from(coefficient) << (i * BIN_BITS as usize);
        }
    }
    total
}

// Round once to nearest, ties to even. Return the scalar and its exact
// absolute error, still in units of 2^-298 (including subnormal f32 results).
fn round_output(total: &BigInt, output: DotOutput) -> (f64, BigUint) {
    let magnitude = total.magnitude();
    let shift = match output {
        DotOutput::F32 => magnitude.bits().saturating_sub(24).max(149),
        DotOutput::F64 => magnitude.bits().saturating_sub(53),
    };
    let mut significand = (magnitude >> shift).to_u64().expect("at most 53 bits");
    let mut error = magnitude - (BigUint::from(significand) << shift);
    if shift > 0 {
        let half = BigUint::from(1u8) << (shift - 1);
        if error > half || (error == half && significand % 2 == 1) {
            significand += 1;
            error = (BigUint::from(1u8) << shift) - error;
        }
    }
    let value = (significand as f64) * 2.0f64.powi(shift as i32 - SCALE);
    (
        if total.sign() == Sign::Minus {
            -value
        } else {
            value
        },
        error,
    )
}

// Decompose a validated nonnegative binary64 tolerance exactly, including subnormals.
fn tolerance_parts(x: f64) -> (BigUint, i32) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 2047) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (BigUint::from(fraction), -1074)
    } else {
        (BigUint::from(fraction | (1 << 52)), exponent - 1023 - 52)
    }
}

fn within_budget(error: &BigUint, magnitude: &BigUint, p: DotPrecision) -> bool {
    if error.is_zero() {
        return true;
    }
    let (abs, ae) = tolerance_parts(p.abs_tol);
    let (rel, re) = tolerance_parts(p.rel_tol);
    let abs_exp = ae + SCALE;
    let common = 0.min(abs_exp).min(re);
    // Compare E <= atol * 2^298 + rtol * |S| on a common integer grid.
    (error << ((-common) as usize))
        <= (abs << ((abs_exp - common) as usize)) + ((rel * magnitude) << ((re - common) as usize))
}

impl DotCheck {
    pub(crate) fn new(spec: &VectorSpec) -> Self {
        Self {
            a: spec.a.clone(),
            b: spec.b.clone(),
            requested: spec.dot_precision,
        }
    }
    fn exact_sum(&self) -> BigInt {
        exact_dot(&self.a, &self.b)
    }

    pub(crate) fn prepare_exact(self) -> PreparedExact {
        let start = std::time::Instant::now();
        let total = self.exact_sum();
        PreparedExact {
            total,
            start,
            end: std::time::Instant::now(),
        }
    }

    pub(crate) fn length(&self) -> usize {
        self.a.len()
    }

    pub(crate) fn finish(
        self,
        partials: Vec<i32>,
        pending: Option<PendingExact>,
    ) -> Result<(VectorOutput, DotAudit), JobError> {
        let started = std::time::Instant::now();
        let output = self.requested.map_or(DotOutput::F32, |p| p.output);
        let device_sum = partials
            .into_iter()
            .map(|word| f64::from(f32::from_bits(word as u32)))
            .fold(0.0, |sum, v| sum + v);
        let candidate = match output {
            DotOutput::F32 => f64::from(device_sum as f32),
            DotOutput::F64 => device_sum,
        };
        let (total, early_exact_time, exact_time_before_join) = match pending {
            Some(work) => {
                let reference = work.blocking_recv().map_err(|_| JobError::Stopped)?;
                (
                    reference.total,
                    Some(reference.end - reference.start),
                    reference
                        .end
                        .min(started)
                        .saturating_duration_since(reference.start),
                )
            }
            None => (self.exact_sum(), None, std::time::Duration::ZERO),
        };
        let (nearest, error) = round_output(&total, output);
        if self
            .requested
            .is_some_and(|p| !within_budget(&error, total.magnitude(), p))
        {
            return Err(JobError::PrecisionUnattainable { output });
        }
        let corrected_on_cpu = candidate.to_bits() != nearest.to_bits();
        let result = match output {
            DotOutput::F32 => {
                let value = nearest as f32;
                if !value.is_finite() {
                    return Err(JobError::NonFiniteOutput);
                }
                VectorOutput::Scalar(value)
            }
            DotOutput::F64 => VectorOutput::Scalar64(nearest),
        };
        let audit = DotAudit {
            requested: self.requested,
            candidate: candidate.is_finite().then_some(candidate),
            corrected_on_cpu,
            absolute_error_estimate: error.to_f64().expect("f32 dot residual fits binary64")
                * 2.0f64.powi(-SCALE),
            verification_time: started.elapsed(),
            early_exact_time,
            exact_time_before_join,
        };
        Ok((result, audit))
    }
}

#[cfg(test)]
mod tests;
