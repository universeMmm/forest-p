//! Run the authenticated public protocol on loopback. No separate machine is required.
use forest_p::{Coordinator, CpuConfig};
use forest_p_cluster::{
    graph::*,
    protocol::Device,
    rpc::worker_server::WorkerServer,
    scheduler::{Config, Node as WorkerNode},
    transport::{Key, Service},
    worker::Worker,
};
use std::sync::Arc;

#[tokio::test]
#[ignore = "requires binding a loopback socket"]
async fn graph_explain_probes_each_worker_once_per_report() {
    use forest_p_cluster::rpc::{Envelope, worker_server::Worker as WorkerRpc};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct ObservedWorker {
        service: Service,
        calls: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl WorkerRpc for ObservedWorker {
        async fn call(
            &self,
            request: tonic::Request<Envelope>,
        ) -> Result<tonic::Response<Envelope>, tonic::Status> {
            self.calls.fetch_add(1, Relaxed);
            self.service.call(request).await
        }
    }

    let key = Key::new(&[17; 32]).unwrap();
    let runtime = Coordinator::new(CpuConfig {
        workers: 1,
        ..Default::default()
    })
    .unwrap();
    let worker = Worker::new(runtime, "local".into(), 1, 4096).unwrap();
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let fixture = ObservedWorker {
        service: Service(worker, key.clone()),
        calls: calls.clone(),
    };
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(WorkerServer::new(fixture))
            .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
    );
    let mut nonce = [0; 8];
    getrandom::getrandom(&mut nonce).unwrap();
    let cfg = Config {
        nodes: vec![WorkerNode {
            name: "local".into(),
            url: format!("http://{address}"),
            matrix_ns_per_row: 1,
            vector_ns_per_element: 1000,
            link_bytes_per_ms: 1024,
        }],
        membership_file: None,
        journal: std::env::temp_dir()
            .join(format!("forest-explain-{:x}", u64::from_ne_bytes(nonce))),
        checkpoint_ms: 0,
        restore_ms: 0,
        margin_ms: 0,
    };
    let node = |op, source| Node {
        op,
        operands: [source, source],
        device: Device::Cpu,
        required_adapter: None,
        gpu_memory_bytes: 0,
        grain: 2,
    };
    let graph = Graph {
        id: "placement-diagnostics".into(),
        inputs: vec![Input::Vector(vec![1.; 2]), Input::Vector(vec![1.; 4])],
        nodes: vec![
            node(Operator::Add, Operand::Input(0)),
            node(Operator::Add, Operand::Input(1)),
            node(Operator::Binary("missing@1".into()), Operand::Input(1)),
            node(Operator::Add, Operand::Node(0)),
        ],
        outputs: vec![1, 2, 3],
    };
    let status = inspect_graph(&cfg, &key, &graph, false).await.unwrap();
    assert!(status.iter().all(|row| row.candidates.is_none()));
    assert_eq!(calls.load(Relaxed), 0);
    for expected_calls in 1..=2 {
        let explained = inspect_graph(&cfg, &key, &graph, true).await.unwrap();
        let candidates = |node: usize| {
            let candidates = explained[node].candidates.as_ref().unwrap();
            assert_eq!(candidates.len(), 1);
            let candidate = &candidates[0];
            (candidate.reason, candidate.expected_compute_us)
        };
        assert_eq!(candidates(0), ("eligible", Some(2)));
        assert_eq!(candidates(1), ("eligible", Some(4)));
        assert_eq!(candidates(2), ("missing_operator_implementation", None));
        assert!(explained[3].candidates.is_none());
        assert_eq!(explained[3].blocked_on, [0]);
        assert_eq!(calls.load(Relaxed), expected_calls);
    }
    assert!(!cfg.journal.exists());
    server.abort();
    let _ = server.await;
}

#[tokio::test]
#[ignore = "requires binding loopback sockets"]
async fn graph_admits_ready_roots_when_membership_grows() {
    use forest_p_cluster::{
        protocol::Call,
        rpc::{Envelope, worker_server::Worker as WorkerRpc},
    };
    use std::time::Duration;
    use tokio::sync::{Notify, Semaphore};

    struct GatedWorker {
        service: Service,
        step_gate: Option<(Arc<Notify>, Arc<Semaphore>)>,
    }

    #[tonic::async_trait]
    impl WorkerRpc for GatedWorker {
        async fn call(
            &self,
            request: tonic::Request<Envelope>,
        ) -> Result<tonic::Response<Envelope>, tonic::Status> {
            if let Some((entered, gate)) = &self.step_gate
                && matches!(
                    serde_json::from_slice::<Call>(&request.get_ref().payload),
                    Ok(Call::Step { .. })
                )
            {
                entered.notify_one();
                let _permit = gate.acquire().await.unwrap();
            }
            self.service.call(request).await
        }
    }

    let entered = Arc::new(Notify::new());
    let gate = Arc::new(Semaphore::new(0));
    let key = Key::new(&[23; 32]).unwrap();
    let mut nodes = Vec::new();
    let mut servers = Vec::new();
    for name in ["first", "joining"] {
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        let worker = Worker::new(runtime, name.into(), 1, 4096).unwrap();
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        nodes.push(WorkerNode {
            name: name.into(),
            url: format!("http://{}", socket.local_addr().unwrap()),
            matrix_ns_per_row: 1,
            vector_ns_per_element: 1,
            link_bytes_per_ms: 1024,
        });
        let fixture = GatedWorker {
            service: Service(worker, key.clone()),
            step_gate: (name == "first").then(|| (entered.clone(), gate.clone())),
        };
        servers.push(tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(fixture))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
        ));
    }
    let mut nonce = [0; 8];
    getrandom::getrandom(&mut nonce).unwrap();
    let journal = std::env::temp_dir().join(format!(
        "forest-graph-admit-{:x}",
        u64::from_ne_bytes(nonce)
    ));
    std::fs::create_dir(&journal).unwrap();
    let membership = journal.join("members.json");
    std::fs::write(&membership, serde_json::to_vec(&nodes[..1]).unwrap()).unwrap();
    let cfg = Arc::new(Config {
        nodes: vec![],
        membership_file: Some(membership.clone()),
        journal: journal.clone(),
        checkpoint_ms: 0,
        restore_ms: 0,
        margin_ms: 0,
    });
    let graph = || {
        let node = |i| Node {
            op: Operator::Add,
            operands: [Operand::Input(i), Operand::Input(i)],
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
        };
        Graph {
            id: "admit-after-join".into(),
            inputs: vec![Input::Vector(vec![2.]), Input::Vector(vec![3.])],
            nodes: vec![node(0), node(1)],
            outputs: vec![0, 1],
        }
    };
    let execution = tokio::spawn(run(cfg.clone(), key.clone(), graph()));
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    let temp = membership.with_extension("new");
    std::fs::write(&temp, serde_json::to_vec(&nodes).unwrap()).unwrap();
    std::fs::rename(&temp, &membership).unwrap();

    let sibling = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let rows = inspect_graph(&cfg, &key, &graph(), false).await.unwrap();
            if rows[1].status == "completed" {
                break rows;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    gate.add_permits(1);
    let outputs = tokio::time::timeout(Duration::from_secs(5), execution)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    for server in servers {
        server.abort();
        let _ = server.await;
    }
    std::fs::remove_dir_all(journal).unwrap();

    let rows = sibling.expect("ready root waited for the first child despite available membership");
    assert_eq!((rows[0].status, rows[0].cursor), ("active", Some(0)));
    assert_eq!(outputs[0].words, [4.0_f32.to_bits()]);
    assert_eq!(outputs[1].words, [6.0_f32.to_bits()]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires binding a loopback socket"]
async fn graph_failure_retires_running_sibling_and_preserves_prefix() {
    use forest_p::BinaryKernel;
    use forest_p_cluster::{
        protocol::{Call, Reply},
        rpc::{Envelope, worker_server::Worker as WorkerRpc},
        transport,
    };
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        time::Duration,
    };
    use tokio::sync::Notify;

    static SECOND_UNIT: Notify = Notify::const_new();
    static FINISH_UNIT: AtomicBool = AtomicBool::new(false);
    static PREFIX_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn held_add(x: f32, y: f32) -> f32 {
        if x == 1. {
            PREFIX_CALLS.fetch_add(1, Relaxed);
        } else {
            SECOND_UNIT.notify_one();
            let deadline = std::time::Instant::now() + Duration::from_secs(6);
            while !FINISH_UNIT.load(Relaxed) && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        x + y
    }

    struct Fixture {
        service: Service,
        failing: bool,
        retry: Arc<AtomicBool>,
        pending_release: Arc<AtomicBool>,
    }

    #[tonic::async_trait]
    impl WorkerRpc for Fixture {
        async fn call(
            &self,
            request: tonic::Request<Envelope>,
        ) -> Result<tonic::Response<Envelope>, tonic::Status> {
            let call = serde_json::from_slice::<Call>(&request.get_ref().payload).unwrap();
            if self.failing && !self.retry.load(Relaxed) && matches!(call, Call::Step { .. }) {
                SECOND_UNIT.notified().await;
                return Err(tonic::Status::internal("fixture branch failure"));
            }
            let response = self.service.call(request).await?;
            if !self.failing
                && matches!(call, Call::Release(_))
                && matches!(
                    serde_json::from_slice::<Reply>(&response.get_ref().payload),
                    Ok(Reply::Pending)
                )
            {
                self.pending_release.store(true, Relaxed);
                FINISH_UNIT.store(true, Relaxed);
            }
            Ok(response)
        }
    }

    let key = Key::new(&[31; 32]).unwrap();
    let retry = Arc::new(AtomicBool::new(false));
    let pending_release = Arc::new(AtomicBool::new(false));
    let mut nodes = Vec::new();
    let mut servers = Vec::new();
    for (name, kernel, compute) in [
        ("sibling", "held@1", held_add as fn(f32, f32) -> f32),
        ("failing", "ordinary@1", |x, y| x + y),
    ] {
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        runtime
            .register_binary(BinaryKernel {
                name: kernel,
                cpu: compute,
                metal_expression: None,
            })
            .await
            .unwrap();
        let worker = Worker::new(runtime, name.into(), 1, 4096).unwrap();
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        nodes.push(WorkerNode {
            name: name.into(),
            url: format!("http://{}", socket.local_addr().unwrap()),
            vector_ns_per_element: 1,
            matrix_ns_per_row: 1,
            link_bytes_per_ms: 1024,
        });
        let fixture = Fixture {
            service: Service(worker, key.clone()),
            failing: name == "failing",
            retry: retry.clone(),
            pending_release: pending_release.clone(),
        };
        servers.push(tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(fixture))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
        ));
    }
    let mut nonce = [0; 8];
    getrandom::getrandom(&mut nonce).unwrap();
    let cfg = Arc::new(Config {
        nodes,
        membership_file: None,
        journal: std::env::temp_dir().join(format!(
            "forest-graph-cancel-{:x}",
            u64::from_ne_bytes(nonce)
        )),
        checkpoint_ms: 0,
        restore_ms: 0,
        margin_ms: 0,
    });
    let graph = || Graph {
        id: "release-after-sibling-failure".into(),
        inputs: vec![Input::Vector(vec![1., 2.]), Input::Vector(vec![4.])],
        nodes: ["held@1", "ordinary@1"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| Node {
                op: Operator::Binary(name.into()),
                operands: [Operand::Input(index), Operand::Input(index)],
                device: Device::Cpu,
                required_adapter: None,
                gpu_memory_bytes: 0,
                grain: 1,
            })
            .collect(),
        outputs: vec![0, 1],
    };
    let failing = tokio::time::timeout(
        Duration::from_secs(4),
        run(cfg.clone(), key.clone(), graph()),
    )
    .await;
    FINISH_UNIT.store(true, Relaxed);
    let error = failing.unwrap().unwrap_err();
    let rows = inspect_graph(&cfg, &key, &graph(), false).await.unwrap();
    let Reply::Info(worker) = transport::send(&cfg.nodes[0].url, &key, &Call::Info)
        .await
        .unwrap()
    else {
        panic!("expected Info from the sibling worker");
    };
    retry.store(true, Relaxed);
    let outputs = tokio::time::timeout(Duration::from_secs(4), run(cfg.clone(), key, graph()))
        .await
        .unwrap()
        .unwrap();
    for server in servers {
        server.abort();
        let _ = server.await;
    }
    std::fs::remove_dir_all(&cfg.journal).unwrap();
    assert!(error.contains("fixture branch failure"), "{error}");
    assert_eq!(
        (rows[0].status, rows[0].cursor),
        ("awaiting_placement", Some(1))
    );
    assert!(
        pending_release.load(Relaxed),
        "a running unit must return Pending to the first Release"
    );
    assert_eq!(worker.used, 0);
    assert_eq!(outputs[0].words, [2.0_f32.to_bits(), 4.0_f32.to_bits()]);
    assert_eq!(outputs[1].words, [8.0_f32.to_bits()]);
    assert_eq!(PREFIX_CALLS.load(Relaxed), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires binding a loopback socket"]
async fn local_graph_resumes_verified_predecessors() {
    let mut nonce = [0u8; 8];
    getrandom::getrandom(&mut nonce).unwrap();
    let journal =
        std::env::temp_dir().join(format!("forest-graph-{:x}", u64::from_le_bytes(nonce)));
    let key = Key::new(&[7; 32]).unwrap();
    let rt = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .unwrap();
    rt.register_binary(forest_p::BinaryKernel {
        name: "sum@1",
        cpu: |x, y| x + y,
        metal_expression: None,
    })
    .await
    .unwrap();
    let worker = Worker::new(rt, "local".into(), 2, 8 << 20).unwrap();
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = tcp.local_addr().unwrap();
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(WorkerServer::new(Service(worker, key.clone())))
            .serve_with_incoming(tonic::transport::server::TcpIncoming::from(tcp)),
    );
    std::fs::create_dir_all(&journal).unwrap();
    let membership = journal.join("members.json");
    std::fs::write(&membership, b"[]").unwrap();
    let cfg = Arc::new(Config {
        nodes: vec![WorkerNode {
            name: "local".into(),
            url: format!("http://{address}"),
            matrix_ns_per_row: 1,
            vector_ns_per_element: 1,
            link_bytes_per_ms: 1024 * 1024,
        }],
        membership_file: Some(membership.clone()),
        journal: journal.clone(),
        checkpoint_ms: 1,
        restore_ms: 1,
        margin_ms: 1,
    });
    let graph = || {
        let node = |op, operands| Node {
            op,
            operands,
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 262144,
        };
        Graph {
            id: "remote-join".into(),
            inputs: vec![
                Input::Vector(vec![1.; 140000]),
                Input::Vector(vec![2.; 140000]),
            ],
            nodes: vec![
                node(
                    Operator::Dot {
                        f64_output: true,
                        abs_tol: 0.,
                        rel_tol: 0.,
                    },
                    [Operand::Node(1), Operand::Node(1)],
                ),
                node(
                    Operator::Binary("sum@1".into()),
                    [Operand::Input(0), Operand::Input(1)],
                ),
                node(
                    Operator::Binary("unused@1".into()),
                    [Operand::Input(0), Operand::Input(1)],
                ),
            ],
            outputs: vec![0],
        }
    };
    let before = inspect_graph(&cfg, &key, &graph(), true).await.unwrap();
    assert_eq!(before.len(), 2);
    assert_eq!(before[0].blocked_on, [1]);
    assert_eq!(before[1].status, "not_submitted");
    assert!(before[1].candidates.as_ref().unwrap().is_empty());
    let mut pending = Box::pin(run(cfg.clone(), key.clone(), graph()));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(400), &mut pending)
            .await
            .is_err()
    );
    let temp = membership.with_extension("new");
    std::fs::write(&temp, serde_json::to_vec(&cfg.nodes).unwrap()).unwrap();
    std::fs::rename(temp, membership).unwrap();
    let first = tokio::time::timeout(std::time::Duration::from_secs(30), pending)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first[0].words.len(), 2);
    assert_eq!(
        f64::from_bits(u64::from(first[0].words[0]) | (u64::from(first[0].words[1]) << 32)),
        1260000.
    );
    let after = inspect_graph(&cfg, &key, &graph(), false).await.unwrap();
    assert!(
        after
            .iter()
            .all(|n| n.status == "completed" && n.cursor.is_some())
    );
    server.abort();
    let _ = server.await;
    let replay = run(cfg.clone(), key.clone(), graph()).await.unwrap();
    assert_eq!(first[0].checksum, replay[0].checksum);
    let mut changed = graph();
    changed.outputs = vec![1];
    assert!(
        run(cfg, key, changed)
            .await
            .unwrap_err()
            .contains("conflict")
    );
    std::fs::remove_dir_all(journal).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "two authenticated workers bound on loopback"]
async fn local_checkpoint_migration() {
    use forest_p::BinaryKernel;
    use forest_p_cluster::{
        protocol::{Checkpoint, Job, Work},
        scheduler,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    static ENTERED: AtomicBool = AtomicBool::new(false);
    static RELEASE: AtomicBool = AtomicBool::new(false);
    fn source(x: f32, y: f32) -> f32 {
        ENTERED.store(true, Ordering::Release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !RELEASE.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        x + y
    }
    let mut nonce = [0; 8];
    getrandom::getrandom(&mut nonce).unwrap();
    let journal =
        std::env::temp_dir().join(format!("forest-migration-{:x}", u64::from_le_bytes(nonce)));
    std::fs::create_dir(&journal).unwrap();
    let members = journal.join("members.json");
    let key = Key::new(&[9; 32]).unwrap();
    let mut servers = vec![];
    let mut nodes = vec![];
    for (name, rate, kernel) in [
        ("source", 1_000_000, source as fn(f32, f32) -> f32),
        ("target", 1, |x, y| x + y),
    ] {
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            ..Default::default()
        })
        .unwrap();
        runtime
            .register_binary(BinaryKernel {
                name: "plus@2",
                cpu: kernel,
                metal_expression: None,
            })
            .await
            .unwrap();
        let worker = Worker::new(runtime, name.into(), 1, 1 << 20).unwrap();
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        nodes.push(WorkerNode {
            name: name.into(),
            url: format!("http://{}", socket.local_addr().unwrap()),
            matrix_ns_per_row: rate,
            vector_ns_per_element: rate,
            link_bytes_per_ms: 1 << 20,
        });
        servers.push(tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(Service(worker, key.clone())))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
        ));
    }
    let cfg = Config {
        nodes: vec![],
        membership_file: Some(members.clone()),
        journal: journal.clone(),
        checkpoint_ms: 0,
        restore_ms: 0,
        margin_ms: 0,
    };
    std::fs::write(&members, serde_json::to_vec(&nodes[..1]).unwrap()).unwrap();
    let job = Job {
        id: "migrate".into(),
        device: Device::Cpu,
        required_adapter: None,
        gpu_memory_bytes: 0,
        grain: 4,
        work: Work::Binary {
            name: "plus@2".into(),
            a: vec![2.; 12],
            b: vec![3.; 12],
        },
    };
    let run = tokio::spawn({
        let c = cfg.clone();
        let k = key.clone();
        let j = job.clone();
        async move { scheduler::run(&c, &k, j).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while !ENTERED.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let old = scheduler::inspect(&cfg, &key, &job).unwrap();
    assert_eq!(old.owner.as_ref().unwrap().node, "source");
    let temp = members.with_extension("new");
    std::fs::write(&temp, serde_json::to_vec(&nodes).unwrap()).unwrap();
    std::fs::rename(temp, &members).unwrap();
    RELEASE.store(true, Ordering::Release);
    let result = tokio::time::timeout(std::time::Duration::from_secs(5), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(result.words, vec![5f32.to_bits(); 12]);
    let state = scheduler::inspect(&cfg, &key, &job).unwrap();
    let moves = state
        .decisions
        .iter()
        .map(|d| (d.cursor, d.to.as_str(), d.generation, d.reason.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        moves,
        [
            (0, "source", 1, "admission"),
            (4, "target", 2, "checkpoint_cost")
        ]
    );
    let wire_job = serde_json::to_vec(&job).unwrap().len();
    for decision in &state.decisions {
        let prefix = result.words[..decision.cursor].to_vec();
        let checkpoint = Checkpoint::new(result.job, decision.cursor, prefix).unwrap();
        let wire_checkpoint = serde_json::to_vec(&checkpoint).unwrap().len();
        assert_eq!(
            decision.cost.as_ref().unwrap().wire_bytes,
            wire_job + wire_checkpoint
        );
    }
    assert!(state.owner.is_none() && state.intent.is_none() && state.retired.is_empty());
    println!(
        "LOOPBACK_MIGRATION placements={moves:?} commits=12 checksum={:?}",
        result.checksum
    );
    for s in servers {
        s.abort();
        let _ = s.await;
    }
    std::fs::remove_dir_all(journal).unwrap();
}
