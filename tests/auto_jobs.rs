use forest_p::*;
use std::sync::Arc;

#[tokio::test]
async fn automatic_retry_preserves_plan_and_authenticated_result() {
    let c = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .unwrap();
    let job = AutoJob::vector(
        "same",
        VectorOp::Add,
        vec![1.; 65537],
        vec![2.; 65537],
        None,
    );
    let (a, b) = tokio::join!(c.submit_auto(job.clone()), c.submit_auto(job.clone()));
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a.plan().unwrap().selected, b.plan().unwrap().selected);
    let ComputeResult::Vector(x) = a.wait().await.unwrap() else {
        panic!("vector")
    };
    let ComputeResult::Vector(y) = b.wait().await.unwrap() else {
        panic!("vector")
    };
    assert!(Arc::ptr_eq(&x, &y));
    assert!(matches!(&x.output,VectorOutput::Vector(x) if x==&vec![3.;65537]));
    let h = c
        .submit_auto(AutoJob::vector(
            "next",
            VectorOp::Add,
            vec![1.; 65537],
            vec![2.; 65537],
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        h.plan()
            .unwrap()
            .candidates
            .iter()
            .map(|p| p.samples)
            .sum::<usize>(),
        0
    );
    assert!(matches!(
        c.submit_auto(AutoJob::vector(
            "same",
            VectorOp::Add,
            vec![3.; 65537],
            vec![2.; 65537],
            None
        ))
        .await,
        Err(SubmitError::JobIdConflict)
    ));
    assert!(matches!(
        c.submit_compute(VectorSpec::new(
            "same",
            VectorOp::Add,
            vec![1.; 65537],
            vec![2.; 65537],
            65537
        ))
        .await,
        Err(SubmitError::JobIdConflict)
    ));
    h.wait().await.unwrap();
}

#[tokio::test]
async fn empty_and_capacity_limited_jobs_keep_their_contract() {
    let c = Coordinator::new(CpuConfig {
        workers: 1,
        max_blocks: 2,
        max_output_bytes: 8,
    })
    .unwrap();
    let e = c
        .submit_auto(AutoJob::vector(
            "empty",
            VectorOp::Add,
            vec![],
            vec![],
            None,
        ))
        .await
        .unwrap();
    assert!(matches!(
        e.wait().await.unwrap().output_view().elements,
        Elements::F32([])
    ));
    let budget = DotPrecision {
        output: DotOutput::F64,
        abs_tol: 0.,
        rel_tol: 0.,
    };
    let h = c
        .submit_auto(AutoJob::vector(
            "dot",
            VectorOp::Dot,
            vec![2.; 100_001],
            vec![3.; 100_001],
            Some(budget),
        ))
        .await
        .unwrap();
    assert!(
        h.plan()
            .unwrap()
            .candidates
            .iter()
            .all(|e| 100001usize.div_ceil(e.plan.block_size) <= 2
                && e.plan.placement == Placement::Cpu)
    );
    assert_eq!(
        h.wait().await.unwrap().output_view().elements,
        Elements::F64(&[600006.])
    );
    assert!(matches!(
        c.submit_auto(AutoJob::vector(
            "bad",
            VectorOp::Add,
            vec![1.],
            vec![],
            None
        ))
        .await,
        Err(SubmitError::Shape)
    ));
}
