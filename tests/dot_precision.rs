use forest_p::{
    ComputeResult, Coordinator, CpuConfig, DotOutput, DotPrecision, Elements, JobError, Placement,
    Shape, SubmitError, VectorOp, VectorSpec,
};

fn budget(output: DotOutput, abs_tol: f64, rel_tol: f64) -> DotPrecision {
    DotPrecision {
        output,
        abs_tol,
        rel_tol,
    }
}

fn dot(id: &str, a: &[f32], b: &[f32]) -> VectorSpec {
    VectorSpec::new(id, VectorOp::Dot, a, b, 3)
}

async fn compute(c: &Coordinator, s: VectorSpec) -> Result<ComputeResult, JobError> {
    c.submit_compute(s).await.unwrap().wait().await
}

fn scalar(r: &ComputeResult, output: DotOutput) -> f64 {
    let view = r.output_view();
    assert_eq!(view.shape, Shape::Scalar);
    match (output, view.elements) {
        (DotOutput::F32, Elements::F32([x])) => f64::from(*x),
        (DotOutput::F64, Elements::F64([x])) => *x,
        _ => panic!("wrong scalar type: {view:?}"),
    }
}

async fn cancellation(c: &Coordinator, place: Placement) {
    for chunk in [1, 3] {
        for policy in [None, Some(budget(DotOutput::F32, 0.01, 0.0))] {
            let mut s = dot(
                &format!("{place:?}-{chunk}-{policy:?}"),
                &[16777216., 1., -16777216., 16777216., 1., -16777216.],
                &[1.; 6],
            );
            s.placement = place;
            s.chunk_len = chunk;
            s.dot_precision = policy;
            let result = compute(c, s).await.unwrap();
            assert_eq!(scalar(&result, DotOutput::F32), 2.);
            let ComputeResult::Vector(result) = result else {
                unreachable!()
            };
            let audit = result.dot_audit.as_ref().unwrap();
            assert_eq!(audit.requested, policy);
            assert_eq!(audit.absolute_error_estimate, 0.);
            assert_eq!(audit.corrected_on_cpu, audit.candidate != Some(2.));
            if place == Placement::Cpu {
                assert_eq!(audit.candidate, Some(if chunk == 1 { 2. } else { 0. }));
            }
            let mut commits = result.commits.iter().collect::<Vec<_>>();
            commits.sort_by_key(|r| r.task);
            assert_eq!(commits.len(), 6 / chunk);
            for (i, record) in commits.iter().enumerate() {
                let gpu = place == Placement::Metal || (place == Placement::Mixed && i % 2 == 1);
                assert_eq!(record.task, i);
                assert_eq!(record.rows, i * chunk..(i + 1) * chunk);
                assert_eq!(record.executor, if gpu { "gpu0" } else { "cpu0" });
            }
            if policy.is_some() {
                let gpu = commits.iter().filter(|r| r.executor == "gpu0").count();
                eprintln!(
                    "{place:?} chunk={chunk} cpu/gpu={}/{} candidate={:?} corrected={} returned=2",
                    commits.len() - gpu,
                    gpu,
                    audit.candidate,
                    audit.corrected_on_cpu
                );
            }
        }
    }
}

// Include representability and subnormal cases on the real Metal path too.
async fn rounding_cases(c: &Coordinator, place: Placement) {
    let large = 2f32.powi(100);
    let tiny = f32::from_bits(1);
    let abs_edge = 0.5 - 2f64.powi(-25);
    type Case<'a> = (&'a [f32], &'a [f32], DotPrecision, Option<f64>);
    let cases: &[Case<'_>] = &[
        (
            &[16777216., 1.],
            &[1., 1.],
            budget(DotOutput::F32, 0.01, 0.),
            None,
        ),
        (
            &[16777216., 1.],
            &[1., 1.],
            budget(DotOutput::F32, abs_edge, 2f64.powi(-25)),
            Some(16777216.),
        ),
        (
            &[16777216., 1.],
            &[1., 1.],
            budget(DotOutput::F32, abs_edge.next_down(), 2f64.powi(-25)),
            None,
        ),
        (
            &[16777216., 1.],
            &[1., 1.],
            budget(DotOutput::F64, 0., 0.),
            Some(16777217.),
        ),
        (
            &[large, 1., -large],
            &[1.; 3],
            budget(DotOutput::F64, 0., 0.),
            Some(1.),
        ),
        (&[large, 1.], &[1.; 2], budget(DotOutput::F64, 0., 0.), None),
        (
            &[large, 1.],
            &[1.; 2],
            budget(DotOutput::F64, 1., 0.),
            Some(f64::from(large)),
        ),
        (&[tiny], &[0.5], budget(DotOutput::F32, 0., 0.), None),
        (
            &[-tiny],
            &[0.5],
            budget(DotOutput::F32, 2f64.powi(-150), 0.),
            Some(-0.),
        ),
        (
            &[tiny],
            &[1.5],
            budget(DotOutput::F32, 2f64.powi(-150), 0.),
            Some(f64::from(f32::from_bits(2))),
        ),
        (
            &[tiny],
            &[tiny],
            budget(DotOutput::F64, 0., 0.),
            Some(2f64.powi(-298)),
        ),
        // One tiny product tips an exact halfway sum across the f32 midpoint.
        // Rounding to f64 before rounding to f32 would silently drop it.
        (
            &[1., 2f32.powi(-24), tiny],
            &[1., 1., tiny],
            budget(DotOutput::F32, 1., 0.),
            Some(f64::from(1f32.next_up())),
        ),
        (
            &[1., 2f32.powi(-24), -tiny],
            &[1., 1., tiny],
            budget(DotOutput::F32, 1., 0.),
            Some(1.),
        ),
        (&[], &[], budget(DotOutput::F64, 0., 0.), Some(0.)),
    ];
    for (i, &(a, b, p, expected)) in cases.iter().enumerate() {
        let mut s = dot(&format!("round-{place:?}-{i}"), a, b);
        s.placement = place;
        s.chunk_len = 1;
        s.dot_precision = Some(p);
        let handle = c.submit_compute(s).await.unwrap();
        match expected {
            Some(x) => {
                let r = handle.wait().await.unwrap();
                assert_eq!(scalar(&r, p.output).to_bits(), x.to_bits(), "case {i}");
            }
            None => {
                for _ in 0..2 {
                    assert!(
                        matches!(handle.wait().await, Err(JobError::PrecisionUnattainable { output }) if output == p.output),
                        "case {i}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn cpu_dot_precision() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    cancellation(&c, Placement::Cpu).await;
    rounding_cases(&c, Placement::Cpu).await;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a physical Metal device"]
async fn physical_dot_precision() {
    let c = Coordinator::with_metal(CpuConfig {
        workers: 2,
        ..CpuConfig::default()
    })
    .await
    .unwrap();
    eprintln!("adapter: {:?}", c.metal_adapter());
    for place in [Placement::Cpu, Placement::Metal, Placement::Mixed] {
        cancellation(&c, place).await;
        rounding_cases(&c, place).await;
    }
}

#[tokio::test]
async fn precision_admission_and_job_identity() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    let mut s = dot("policy", &[1.], &[2.]);
    for (a, r) in [(-1., 0.), (0., f64::INFINITY), (f64::NAN, 0.)] {
        s.dot_precision = Some(budget(DotOutput::F32, a, r));
        assert!(matches!(
            c.submit_compute(s.clone()).await,
            Err(SubmitError::InvalidPrecision)
        ));
    }
    s.dot_precision = Some(budget(DotOutput::F32, 0., 0.));
    s.op = VectorOp::Add;
    assert!(matches!(
        c.submit_compute(s.clone()).await,
        Err(SubmitError::InvalidPrecision)
    ));
    s.op = VectorOp::Dot;
    let ComputeResult::Vector(first) = compute(&c, s.clone()).await.unwrap() else {
        unreachable!()
    };
    s.dot_precision = Some(budget(DotOutput::F32, -0., 0.));
    let ComputeResult::Vector(retried) = compute(&c, s.clone()).await.unwrap() else {
        unreachable!()
    };
    assert!(std::sync::Arc::ptr_eq(&first, &retried));
    for p in [
        None,
        Some(budget(DotOutput::F32, 1., 0.)),
        Some(budget(DotOutput::F64, 0., 0.)),
    ] {
        s.dot_precision = p;
        assert!(matches!(
            c.submit_compute(s.clone()).await,
            Err(SubmitError::JobIdConflict)
        ));
    }
    let small = Coordinator::new(CpuConfig {
        max_output_bytes: 4,
        ..CpuConfig::default()
    })
    .unwrap();
    assert!(matches!(
        small.submit_compute(s).await,
        Err(SubmitError::Capacity)
    ));
}
