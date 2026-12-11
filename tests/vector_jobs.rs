use forest_p::{
    ComputeResult, Coordinator, CpuConfig, JobSpec, Matrix, Placement, SubmitError, VectorOp,
    VectorOutput, VectorResult, VectorSpec,
};
use std::sync::Arc;

async fn run(c: &Coordinator, s: VectorSpec) -> Arc<VectorResult> {
    let spec = forest_p::ComputeSpec::from(s);
    for v in spec.input_views() {
        let forest_p::Elements::F32(floats) = v.elements else {
            panic!("expected f32")
        };
        assert_eq!(v.shape, forest_p::Shape::Vector(floats.len()));
    }
    let h = c.submit_compute(spec).await.unwrap();
    let result = h.wait().await.unwrap();
    let shape = result.output_view().shape;
    let ComputeResult::Vector(r) = result else {
        panic!("unexpected matrix")
    };
    match &r.output {
        VectorOutput::Vector(v) => assert_eq!(shape, forest_p::Shape::Vector(v.len())),
        VectorOutput::Scalar(_) | VectorOutput::Scalar64(_) => {
            assert_eq!(shape, forest_p::Shape::Scalar)
        }
    }
    r
}

async fn check_device(c: &Coordinator, placement: Placement) {
    // Non-power-of-two length, a short last chunk, fractions, alternating signs and cancellation.
    let n: usize = 4099;
    let a: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) / 7.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) / 5.0).collect();
    for op in [VectorOp::Add, VectorOp::Dot] {
        let chunk = 257;
        let mut s = VectorSpec::new(
            format!("{placement:?}-{op:?}"),
            op,
            a.clone(),
            b.clone(),
            chunk,
        );
        s.placement = placement;
        let r = run(c, s.clone()).await;
        assert!(Arc::ptr_eq(&r, &run(c, s).await));
        let mut commits = r.commits.iter().collect::<Vec<_>>();
        commits.sort_by_key(|c| c.task);
        assert_eq!(commits.len(), n.div_ceil(chunk));
        for (i, block) in commits.iter().enumerate() {
            assert_eq!(block.task, i);
            assert_eq!(block.rows, i * chunk..((i + 1) * chunk).min(n));
            let metal =
                placement == Placement::Metal || (placement == Placement::Mixed && i % 2 == 1);
            assert_eq!(block.executor, if metal { "gpu0" } else { "cpu0" });
            assert!(block.implementation.contains(match op {
                VectorOp::Registered(name) => name,
                VectorOp::Add => "vector_add_f32",
                VectorOp::Dot => "vector_dot_f32",
            }));
        }
        let pairs = a
            .iter()
            .zip(&b)
            .map(|(&a, &b)| (f64::from(a), f64::from(b)));
        match (&r.output, op) {
            (VectorOutput::Vector(v), VectorOp::Add) => {
                assert_eq!(v.len(), n);
                for (&actual, (a, b)) in v.iter().zip(pairs) {
                    assert_eq!(actual, (a + b) as f32);
                }
            }
            (VectorOutput::Scalar(v), VectorOp::Dot) => {
                let expected: f64 = pairs.map(|(a, b)| a * b).sum();
                assert!(
                    (f64::from(*v) - expected).abs() <= 1e-4 + 1e-5 * expected.abs(),
                    "{v} vs {expected}"
                );
            }
            _ => panic!("wrong output rank"),
        }
    }
    for op in [VectorOp::Add, VectorOp::Dot] {
        let mut s = VectorSpec::new(
            format!("cancel-{op:?}-{placement:?}"),
            op,
            vec![1., 1., 1., 1., 0.],
            vec![1., -1., 0.5, -0.5, 0.],
            2,
        );
        s.placement = placement;
        let r = run(c, s).await;
        match &r.output {
            VectorOutput::Scalar(x) => assert_eq!(*x, 0.0),
            VectorOutput::Scalar64(_) => panic!("expected default f32"),
            VectorOutput::Vector(v) => assert_eq!(v, &[2., 0., 1.5, 0.5, 0.]),
        }
    }
}

#[tokio::test]
async fn cpu_vectors() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    check_device(&c, Placement::Cpu).await;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a physical Metal device"]
async fn physical_vector_backends() {
    let c = Coordinator::with_metal(CpuConfig {
        workers: 2,
        ..CpuConfig::default()
    })
    .await
    .unwrap();
    eprintln!("adapter: {:?}", c.metal_adapter());
    for placement in [Placement::Metal, Placement::Mixed] {
        check_device(&c, placement).await;
    }
}

#[tokio::test]
async fn vector_admission_and_empty_outputs() {
    let c = Coordinator::new(CpuConfig {
        max_blocks: 4,
        max_output_bytes: 16,
        ..CpuConfig::default()
    })
    .unwrap();
    let job = |op, a, b, k| VectorSpec::new("same", op, a, b, k);
    assert!(matches!(
        c.submit_compute(job(VectorOp::Add, vec![1.], vec![], 2))
            .await,
        Err(SubmitError::Shape)
    ));
    assert!(matches!(
        c.submit_compute(job(VectorOp::Add, vec![], vec![], 0))
            .await,
        Err(SubmitError::BlockHeight)
    ));
    for (a, b) in [(f32::NAN, 0.), (f32::INFINITY, 0.), (f32::MAX, 2.)] {
        assert!(matches!(
            c.submit_compute(job(VectorOp::Dot, vec![a], vec![b], 1))
                .await,
            Err(SubmitError::FloatDomain)
        ));
    }
    assert!(matches!(
        c.submit_compute(job(VectorOp::Add, vec![1.; 5], vec![2.; 5], 8))
            .await,
        Err(SubmitError::Capacity)
    ));
    let mut s = job(VectorOp::Dot, vec![], vec![], 1);
    s.placement = Placement::Mixed;
    assert!(matches!(
        c.submit_compute(s).await,
        Err(SubmitError::UnsupportedOperator)
    ));
    let scalar = run(&c, job(VectorOp::Dot, vec![], vec![], 1)).await;
    assert!(matches!(scalar.output, VectorOutput::Scalar(0.0)) && scalar.commits.is_empty());
    assert!(matches!(
        c.submit_compute(job(VectorOp::Add, vec![], vec![], 1))
            .await,
        Err(SubmitError::JobIdConflict)
    ));
    let m = Matrix::new(1, 1, vec![2]).unwrap();
    assert!(matches!(
        c.submit(JobSpec::matmul("same", m.clone(), m.clone(), 1))
            .await,
        Err(SubmitError::JobIdConflict)
    ));
    let matrix = c
        .submit_compute(JobSpec::matmul("matrix", m.clone(), m.clone(), 1))
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(
        matrix.output_view(),
        forest_p::ValueView {
            shape: forest_p::Shape::Matrix { rows: 1, cols: 1 },
            elements: forest_p::Elements::I32(&[4])
        }
    );
    let ComputeResult::Matrix(r) = matrix else {
        panic!("expected matrix")
    };
    assert_eq!(r.matrix.values(), [4]);
    let prior = c
        .submit(JobSpec::matmul("matrix", m.clone(), m, 1))
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&r, &prior));
    let empty = run(
        &c,
        VectorSpec::new("empty-add", VectorOp::Add, vec![], vec![], 1),
    )
    .await;
    assert!(
        matches!(&empty.output,VectorOutput::Vector(v) if v.is_empty()) && empty.commits.is_empty()
    );
}
