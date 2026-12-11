use Operand::{Input, Node};
use forest_p::*;
use std::sync::Arc;

fn graph() -> GraphSpec {
    let node = |id: &str, op, operands| GraphNode {
        job_id: id.into(),
        op,
        operands,
    };
    GraphSpec {
        id: "join".into(),
        inputs: vec![
            GraphValue::Vector(vec![1., 2., 3.].into()),
            GraphValue::Vector(vec![4., 5., 6.].into()),
        ],
        // A forward reference and a repeated predecessor exercise dependency accounting.
        nodes: vec![
            node(
                "result",
                GraphOp::Dot(Some(DotPrecision {
                    output: DotOutput::F64,
                    abs_tol: 0.,
                    rel_tol: 0.,
                })),
                [Node(1), Node(2)],
            ),
            node("sum", GraphOp::Add, [Input(0), Input(1)]),
            node("twice", GraphOp::Add, [Node(1), Node(1)]),
            node("separate", GraphOp::Dot(None), [Input(0), Input(1)]),
        ],
        outputs: vec![3, 0],
    }
}
#[tokio::test]
async fn graph_waits_for_verified_predecessors_and_retries_once() {
    let c = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .unwrap();
    let (a, b) = tokio::join!(c.submit_graph(graph()), c.submit_graph(graph()));
    let a = a.unwrap().wait().await.unwrap();
    let b = b.unwrap().wait().await.unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(a.outputs[0].output_view().elements, Elements::F32(&[32.]));
    assert_eq!(a.outputs[1].output_view().elements, Elements::F64(&[310.]));
    assert!(a.receipts[0].submitted >= a.receipts[2].finished);
    assert!(a.receipts[2].submitted >= a.receipts[1].finished);
    let mut changed = graph();
    changed.outputs.reverse();
    assert!(matches!(
        c.submit_graph(changed).await,
        Err(GraphError::Conflict)
    ));
}
#[tokio::test]
async fn graph_rejects_cycles_types_and_failed_nodes() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    let mut bad = graph();
    bad.nodes[1].operands = [Node(0), Node(0)];
    assert!(matches!(
        c.submit_graph(bad).await,
        Err(GraphError::Invalid("cycle"))
    ));
    let mut bad = graph();
    bad.nodes[1].operands = [Input(0), Node(3)];
    assert!(matches!(
        c.submit_graph(bad).await,
        Err(GraphError::Inputs(1))
    ));
    let mut bad = graph();
    bad.inputs[0] = GraphValue::Vector(vec![f32::NAN, 2., 3.].into());
    let h = c.submit_graph(bad).await.unwrap();
    for _ in 0..2 {
        assert!(matches!(
            h.wait().await,
            Err(GraphError::Admission {
                cause: SubmitError::FloatDomain,
                ..
            })
        ));
    }
}

#[tokio::test]
async fn release_checks_scope_completion_and_incarnation() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    let spec = || AutoJob::vector("repeat", VectorOp::Add, vec![1.], vec![2.], None);
    let first = c.submit_auto(spec()).await.unwrap();
    first.wait().await.unwrap();
    assert!(!c.job_scope().release_completed(&first));
    assert!(c.release_completed(&first));
    let second = c.submit_auto(spec()).await.unwrap();
    second.wait().await.unwrap();
    assert!(!c.release_completed(&first));
    assert_eq!(
        first.wait().await.unwrap().output_view().elements,
        Elements::F32(&[3.])
    );
    assert!(c.release_completed(&second));
    let g = c.submit_graph(graph()).await.unwrap();
    g.wait().await.unwrap();
    assert!(c.release_graph(&g));
    assert!(!c.release_graph(&g));
    assert_eq!(g.wait().await.unwrap().outputs.len(), 2);
}

#[test]
fn stopped_graph_can_be_released_and_resubmitted() {
    let coordinator = Coordinator::new(CpuConfig {
        workers: 1,
        ..Default::default()
    })
    .unwrap();
    let runtime = || {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
    };
    let initial = runtime();
    let stopped = initial.block_on(coordinator.submit_graph(graph())).unwrap();
    assert!(!coordinator.release_graph(&stopped));
    drop(initial);

    runtime().block_on(async {
        assert!(matches!(stopped.wait().await, Err(GraphError::Stopped)));
        assert!(coordinator.release_graph(&stopped));
        let retried = coordinator.submit_graph(graph()).await.unwrap();
        assert_eq!(retried.wait().await.unwrap().outputs.len(), 2);
        assert!(!coordinator.release_graph(&stopped));
        assert!(coordinator.release_graph(&retried));
    });
}

#[tokio::test]
async fn versioned_cpu_kernel_in_graph_and_duplicate_registration() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    let kernel = BinaryKernel {
        name: "product@1",
        cpu: |x, y| x * y,
        metal_expression: None,
    };
    c.register_binary(kernel).await.unwrap();
    assert!(c.register_binary(kernel).await.is_err());
    let mut spec = graph();
    spec.nodes[1].op = GraphOp::Registered("product@1");
    let g = c.submit_graph(spec).await.unwrap().wait().await.unwrap();
    // 2 * (4^2 + 10^2 + 18^2).
    assert_eq!(g.outputs[1].output_view().elements, Elements::F64(&[880.]));
    let h = c
        .submit_auto(AutoJob::vector(
            "unregistered",
            VectorOp::Registered("absent@1"),
            vec![1.],
            vec![2.],
            None,
        ))
        .await;
    assert!(matches!(h, Err(SubmitError::UnsupportedOperator)));
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[tokio::test]
#[ignore = "physical registered Metal kernel and exact output comparison"]
async fn physical_registered_kernel_uses_both_backends() {
    let c = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    let op = c
        .register_binary(BinaryKernel {
            name: "product@1",
            cpu: |x, y| x * y,
            metal_expression: Some("x*y"),
        })
        .await
        .unwrap();
    for placement in [Placement::Cpu, Placement::Metal] {
        let mut s = VectorSpec::new(
            format!("product-{placement:?}"),
            op,
            vec![1.5; 65539],
            vec![2.; 65539],
            4096,
        );
        s.placement = placement;
        let h = c.submit_compute(s).await.unwrap();
        let ComputeResult::Vector(out) = h.wait().await.unwrap() else {
            panic!("vector")
        };
        assert!(
            matches!(&out.output,VectorOutput::Vector(v) if v.len()==65539 && v.iter().all(|&x|x==3.))
        );
        assert!(out.commits.iter().all(|c| c.implementation == "product@1"
            && c.executor
                == if placement == Placement::Cpu {
                    "cpu0"
                } else {
                    "gpu0"
                }));
    }
    let op = c
        .register_binary(BinaryKernel {
            name: "mismatch@1",
            cpu: |x, y| x * y,
            metal_expression: Some("x+y"),
        })
        .await
        .unwrap();
    let mut s = VectorSpec::new("wrong-metal-kernel", op, vec![3.], vec![2.], 1);
    s.placement = Placement::Metal;
    assert!(matches!(
        c.submit_compute(s).await.unwrap().wait().await,
        Err(JobError::InvalidResult { .. })
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_replacement_isolates_late_physical_release_and_output() {
    use std::sync::{
        Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static GATE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
    fn multiply(x: f32, y: f32) -> f32 {
        if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
            let _wait = GATE
                .1
                .wait_timeout_while(GATE.0.lock().unwrap(), Duration::from_secs(5), |open| {
                    !*open
                })
                .unwrap();
        }
        x * y
    }
    let c = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .unwrap();
    let op = c
        .register_binary(BinaryKernel {
            name: "delayed_product@1",
            cpu: multiply,
            metal_expression: None,
        })
        .await
        .unwrap();
    let h = c
        .submit_auto(AutoJob::vector(
            "explicit-revoke",
            op,
            vec![3.],
            vec![4.],
            None,
        ))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while CALLS.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(h.replace_attempt(0, 1, BlockDevice::Cpu).await.unwrap(), 2);
    let out = tokio::time::timeout(Duration::from_secs(2), h.wait())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(out.output_view().elements, Elements::F32(&[12.]));
    let receipts = h.attempt_receipts();
    assert_eq!(receipts.len(), 2);
    assert!(
        receipts[0].revoked.is_some()
            && receipts[0].released.is_none()
            && receipts[0].committed.is_none()
    );
    assert!(receipts[1].committed.is_some() && receipts[1].released.is_some());
    *GATE.0.lock().unwrap() = true;
    GATE.1.notify_all();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let receipt = &h.attempt_receipts()[0];
            if let Some((_, verdict)) = receipt.late {
                assert_eq!(verdict, LateVerdict::VerifiedStale);
                assert!(receipt.released.is_some() && receipt.committed.is_none());
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn requested_output_does_not_wait_for_an_unrelated_branch() {
    let c = Coordinator::new(CpuConfig::default()).unwrap();
    let mut g = graph();
    g.nodes[3].op = GraphOp::Registered("unrelated-unavailable@1");
    g.outputs = vec![2, 1, 2];
    let r = c.submit_graph(g).await.unwrap().wait().await.unwrap();
    assert_eq!(
        r.receipts.iter().map(|n| n.node).collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(r.outputs.len(), 3);
    assert_eq!(
        r.outputs[0].output_view().elements,
        Elements::F32(&[10., 14., 18.])
    );
    assert_eq!(
        r.outputs[1].output_view().elements,
        Elements::F32(&[5., 7., 9.])
    );
    assert_eq!(
        r.outputs[2].output_view().elements,
        r.outputs[0].output_view().elements
    );
}
