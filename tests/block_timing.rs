use forest_p::{
    AutoJob, BlockDevice, ComputeResult, Coordinator, CpuConfig, ExecutionScope, VectorOp,
    VectorSpec,
};

#[tokio::test]
async fn committed_block_times_expire_before_wait_returns() {
    let runtime = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .unwrap();
    let n = 4096 * 8 + 3;
    let job = VectorSpec::new("profile", VectorOp::Add, vec![1.; n], vec![2.; n], 4096);
    let handle = runtime.submit_compute(job.clone()).await.unwrap();
    let mut live = handle.subscribe_blocks();
    let ComputeResult::Vector(result) = handle.wait().await.unwrap() else {
        panic!("vector")
    };
    assert_eq!(result.commits.len(), 9);
    for record in &result.commits {
        let time = record.execution.unwrap();
        assert_eq!(time.scope, ExecutionScope::Block);
        assert!(!time.service.is_zero());
        assert!(time.compute.is_none_or(|kernel| kernel <= time.service));
        if record.rows.len() == 4096 {
            assert!(time.compute.is_some());
        }
    }
    while let Ok(event) = live.try_recv() {
        let record = &result.commits[event.sequence - 1];
        assert_eq!(event.task, record.task);
        assert_eq!(Some(event.execution), record.execution);
        assert_eq!(event.rows, record.rows);
    }
    assert!(handle.block_cost(BlockDevice::Cpu, 4096).is_none());
    let retry = runtime.submit_compute(job.clone()).await.unwrap();
    let ComputeResult::Vector(same) = retry.wait().await.unwrap() else {
        panic!("vector")
    };
    assert!(std::sync::Arc::ptr_eq(&result, &same));
    for (next, id) in [
        (runtime.clone(), "second"),
        (runtime.job_scope(), "profile"),
    ] {
        let next = next
            .submit_auto(AutoJob::vector(
                id,
                VectorOp::Add,
                job.a.clone(),
                job.b.clone(),
                None,
            ))
            .await
            .unwrap();
        assert!(
            next.plan()
                .unwrap()
                .candidates
                .iter()
                .all(|e| e.samples == 0 && e.median.is_none() && e.block_prediction.is_none())
        );
        let ComputeResult::Vector(out) = next.wait().await.unwrap() else {
            panic!("vector")
        };
        assert!(
            matches!(&out.output, forest_p::VectorOutput::Vector(v) if v.iter().all(|&x| x == 3.))
        );
        assert!(next.block_cost(BlockDevice::Cpu, 4096).is_none());
    }
}

#[tokio::test]
async fn failure_discards_partially_collected_times() {
    let coordinator = Coordinator::new(CpuConfig {
        workers: 1,
        ..Default::default()
    })
    .unwrap();
    // 2^24 + 1 is not representable in f32. All four blocks commit before final verification.
    let mut job = VectorSpec::new(
        "inexact",
        VectorOp::Dot,
        vec![16_777_216., 1., 0., 0.],
        vec![1.; 4],
        1,
    );
    job.dot_precision = Some(forest_p::DotPrecision {
        output: forest_p::DotOutput::F32,
        abs_tol: 0.,
        rel_tol: 0.,
    });
    let handle = coordinator.submit_compute(job).await.unwrap();
    assert!(matches!(
        handle.wait().await,
        Err(forest_p::JobError::PrecisionUnattainable { .. })
    ));
    assert!(handle.block_cost(BlockDevice::Cpu, 1).is_none());
}

#[test]
fn legacy_history_cannot_seed_a_new_job() {
    let runtime = Coordinator::new(CpuConfig::default()).unwrap();
    let path =
        std::env::temp_dir().join(format!("forest-p-disabled-history-{}", std::process::id()));
    assert_eq!(
        runtime.save_block_history(&path, "cpu").unwrap_err().kind(),
        std::io::ErrorKind::Unsupported
    );
    assert!(!path.exists());
    assert_eq!(
        runtime.load_block_history(&path, "cpu").unwrap_err().kind(),
        std::io::ErrorKind::Unsupported
    );
}
