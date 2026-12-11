use super::*;

// v0.67: keep the per-product implementation as an independent addition/shift oracle.
fn reference_dot(a: &[f32], b: &[f32]) -> BigInt {
    let mut total = BigInt::zero();
    for (&a, &b) in a.iter().zip(b) {
        let (x, sx) = f32_units(a);
        let (y, sy) = f32_units(b);
        total += BigInt::from(x * y) << (sx + sy);
    }
    total
}

#[test]
fn bins_match_reference_across_all_product_shifts() {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for exponent_a in 0..255 {
        for exponent_b in 0..255 {
            let x = f32::from_bits((exponent_a << 23) | 0x7fffff);
            let y = f32::from_bits((exponent_b << 23) | 0x7fffff);
            // Exercise carry, subtraction and alignment in both directions.
            a.push(if (exponent_a ^ exponent_b) % 3 == 0 {
                -x
            } else {
                x
            });
            b.push(y);
        }
        // Check intermediate totals so opposite errors cannot cancel in the final sum.
        let start = a.len() - 255;
        assert_eq!(
            exact_dot(&a[start..], &b[start..]),
            reference_dot(&a[start..], &b[start..])
        );
    }
    assert_eq!(exact_dot(&a, &b), reference_dot(&a, &b));
}

#[test]
fn bins_handle_large_signed_coefficients_and_cancellation() {
    // Shift 15, max significands. Just two terms already exceed i64.
    let x = f32::from_bits((16 << 23) | 0x7fffff);
    let y = f32::from_bits((1 << 23) | 0x7fffff);
    for sign in [1., -1.] {
        let mut a = vec![sign * x; 16385];
        let b = vec![y; a.len()];
        assert_eq!(exact_dot(&a, &b), reference_dot(&a, &b));
        a[8192..16384].fill(-sign * x);
        assert_eq!(exact_dot(&a, &b), reference_dot(&a, &b));
    }
    let a = [
        f32::from_bits(1),
        f32::from_bits(1 << 31),
        -f32::MAX,
        f32::MAX,
    ];
    let b = [f32::from_bits(1), f32::MAX, f32::MAX, f32::MAX];
    assert_eq!(exact_dot(&a, &b), BigInt::from(1));
}

#[tokio::test]
async fn long_dot_reference_uses_only_spare_capacity_and_still_checks_budget() {
    use crate::{VectorOp, executor::CpuExecutor};
    let n = 262_144;
    let mut a = vec![0.0; n];
    a[..2].copy_from_slice(&[16_777_216., 1.]);
    let mut spec = VectorSpec::new("spare", VectorOp::Dot, a, vec![1.; n], 16_384);
    spec.dot_precision = Some(DotPrecision {
        output: DotOutput::F32,
        abs_tol: 0.,
        rel_tol: 0.,
    });
    let check = DotCheck::new(&spec);
    let pool = CpuExecutor::new(2).unwrap();
    let held = pool.reserve_test_slot().await;
    assert!(pool.prepare_dot(&check).is_none());
    drop(held);
    let pending = pool.prepare_dot(&check).expect("two free slots");
    // A candidate already rounded to f32 cannot satisfy the exact budget for 2^24 + 1.
    let error = tokio::task::spawn_blocking(move || {
        check.finish(vec![16_777_216f32.to_bits() as i32], Some(pending))
    })
    .await
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        error,
        JobError::PrecisionUnattainable {
            output: DotOutput::F32
        }
    ));
    assert!(
        CpuExecutor::new(1)
            .unwrap()
            .prepare_dot(&DotCheck::new(&spec))
            .is_none()
    );
}
