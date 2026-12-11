//! Exercise the public client against a standalone forest-worker over loopback TCP.
use forest_p_cluster::{
    protocol::{Call, Info, Reply},
    transport::{CallFailure, Connection, Key, send},
};
use sha2::{Digest, Sha256};
use std::{
    net::{SocketAddr, TcpListener},
    process::{Child, Command},
    time::{Duration, Instant},
};

struct WorkerProcess(Child);
impl Drop for WorkerProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn worker_binary() -> std::ffi::OsString {
    std::env::var_os("FOREST_P_TEST_WORKER")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_forest-worker").into())
}

fn launch(program: &std::ffi::OsStr, address: SocketAddr, secret: &str) -> WorkerProcess {
    WorkerProcess(
        Command::new(program)
            .args(["local", &address.to_string(), "1", "1", "16777216", "cpu"])
            .env("FOREST_P_CLUSTER_KEY", secret)
            .env("TOKIO_WORKER_THREADS", "2")
            .spawn()
            .unwrap(),
    )
}
async fn ready(peer: &Connection, key: &Key) -> Info {
    tokio::time::timeout(Duration::from_secs(6), async {
        loop {
            match peer.send(key, &Call::Info).await {
                Ok(Reply::Info(info)) => return info,
                Err(CallFailure::Unreachable(_)) => {
                    tokio::time::sleep(Duration::from_millis(10)).await
                }
                other => panic!("unexpected discovery result: {other:?}"),
            }
        }
    })
    .await
    .expect("worker ready")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires binding a loopback socket"]
async fn prepare_recovers_after_worker_restart_during_upload() {
    use forest_p::{Coordinator, CpuConfig};
    use forest_p_cluster::{
        protocol::{Device, Job, Work},
        rpc::{
            Envelope,
            worker_server::{Worker as WorkerRpc, WorkerServer},
        },
        scheduler::{self, Config, Node},
        transport::Service,
        worker::Worker,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    };

    struct RestartingWorker {
        initial: Service,
        replacement: Service,
        during_chunks: bool,
        restarted: Arc<AtomicBool>,
    }

    #[tonic::async_trait]
    impl WorkerRpc for RestartingWorker {
        async fn call(
            &self,
            request: tonic::Request<Envelope>,
        ) -> Result<tonic::Response<Envelope>, tonic::Status> {
            if !self.restarted.load(Relaxed) {
                let call = serde_json::from_slice::<Call>(&request.get_ref().payload).unwrap();
                let interrupted = match call {
                    Call::Fragment { offset, .. } => self.during_chunks && offset != 0,
                    Call::PrepareTransfer { .. } => !self.during_chunks,
                    _ => false,
                };
                if interrupted {
                    self.restarted.store(true, Relaxed);
                }
            }
            if self.restarted.load(Relaxed) {
                self.replacement.call(request).await
            } else {
                self.initial.call(request).await
            }
        }
    }

    let key = Key::new(&[39; 32]).unwrap();
    let make_worker = || {
        Worker::new(
            Coordinator::new(CpuConfig {
                workers: 1,
                ..Default::default()
            })
            .unwrap(),
            "local".into(),
            1,
            8 << 20,
        )
        .unwrap()
    };
    let len = 140_000;
    let job = Job {
        id: "recover-fragmented-prepare".into(),
        device: Device::Cpu,
        required_adapter: None,
        gpu_memory_bytes: 0,
        grain: len,
        work: Work::Add {
            a: vec![1.; len],
            b: vec![2.; len],
        },
    };
    for during_chunks in [true, false] {
        let restarted = Arc::new(AtomicBool::new(false));
        let fixture = RestartingWorker {
            initial: Service(make_worker(), key.clone()),
            replacement: Service(make_worker(), key.clone()),
            during_chunks,
            restarted: restarted.clone(),
        };
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(WorkerServer::new(fixture))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(socket)),
        );
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let cfg = Config {
            nodes: vec![Node {
                name: "local".into(),
                url,
                vector_ns_per_element: 1,
                matrix_ns_per_row: 1,
                link_bytes_per_ms: 1024,
            }],
            membership_file: None,
            journal: std::env::temp_dir().join(format!(
                "forest-stage-restart-{:x}",
                u64::from_ne_bytes(nonce)
            )),
            checkpoint_ms: 0,
            restore_ms: 0,
            margin_ms: 0,
        };
        let result = tokio::time::timeout(
            Duration::from_secs(6),
            scheduler::run(&cfg, &key, job.clone()),
        )
        .await;
        let state = scheduler::inspect(&cfg, &key, &job).unwrap();
        server.abort();
        let _ = server.await;
        std::fs::remove_dir_all(&cfg.journal).unwrap();

        assert!(restarted.load(Relaxed));
        let out = result.unwrap().unwrap();
        assert_eq!(out.words, vec![3.0_f32.to_bits(); len]);
        assert!(
            state.prepare_rejections.is_empty(),
            "{:?}",
            state.prepare_rejections
        );
        assert_eq!(
            state
                .decisions
                .iter()
                .map(|d| d.generation)
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "starts a CPU worker process on loopback"]
async fn signed_rpc_reuse_and_restart() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let url = format!("http://{address}");
    let mut salt = [0; 24];
    getrandom::getrandom(&mut salt).unwrap();
    let secret: String = salt.iter().map(|b| format!("{b:02x}")).collect();
    let key = Key::new(secret.as_bytes()).unwrap();
    let worker = launch(&worker_binary(), address, &secret);
    let peer = Connection::new(&url);
    let initial = ready(&peer, &key).await;
    assert_eq!(initial.node, "local");
    let wrong = Key::new(&[0; 32]).unwrap();
    assert!(matches!(
        peer.send(&wrong, &Call::Info).await,
        Err(CallFailure::Protocol(_))
    ));
    let bytes: Vec<_> = (0..(1 << 20)).map(|i| (i % 251) as u8).collect();
    let id = Sha256::digest(&bytes).into();
    let large = Call::Fragment {
        id,
        total: bytes.len(),
        offset: 0,
        bytes,
    };
    for (name, call, n) in [("info", &Call::Info, 64), ("fragment", &large, 4)] {
        let payload_bytes = serde_json::to_vec(call).unwrap().len();
        for pair in 0..=10 {
            // Pair zero warms up both paths, including H2 and the fragment cache.
            for repeat in 0..2 {
                let reuse = (pair + repeat) % 2 == 0;
                let start = Instant::now();
                for _ in 0..n {
                    let reply = if reuse {
                        peer.send(&key, call).await
                    } else {
                        send(&url, &key, call).await
                    }
                    .unwrap();
                    match (call, reply) {
                        (Call::Info, Reply::Info(info)) => assert_eq!(info.boot, initial.boot),
                        (
                            Call::Fragment { id, total, .. },
                            Reply::FragmentStored { id: seen, end },
                        ) => {
                            assert_eq!((seen, end), (*id, *total));
                        }
                        (_, other) => panic!("unexpected reply: {other:?}"),
                    }
                }
                if pair != 0 {
                    println!(
                        "RPC_SAMPLE {}",
                        serde_json::json!({
                            "message": name, "json_payload_bytes": payload_bytes, "pair": pair,
                            "reuse": reuse, "calls": n, "block_ns": start.elapsed().as_nanos() as u64,
                        })
                    );
                }
            }
        }
    }
    drop(worker);
    let offline = tokio::time::timeout(Duration::from_secs(5), peer.send(&key, &Call::Info))
        .await
        .unwrap();
    assert!(
        matches!(offline, Err(CallFailure::Unreachable(_))),
        "worker should be unreachable after exit: {offline:?}"
    );
    let _next = launch(&worker_binary(), address, &secret);
    let restarted = ready(&peer, &key).await;
    assert_ne!(initial.boot, restarted.boot);
    assert_eq!(restarted.node, initial.node);
}

/// With FOREST_P_REFERENCE_WORKER set, alternate the old and current worker
/// executables on the same data and an already-established signed connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "measures real short and long CPU units in a loopback worker process"]
async fn step_reply_latency() {
    use forest_p_cluster::protocol::{Checkpoint, Device, Grant, Job, Work, hash};
    let reference = std::env::var_os("FOREST_P_REFERENCE_WORKER");
    let programs = [reference, Some(worker_binary())];
    let mut random = [0; 24];
    getrandom::getrandom(&mut random).unwrap();
    let secret: String = random.iter().map(|n| format!("{n:02x}")).collect();
    let key = Key::new(secret.as_bytes()).unwrap();

    for (name, work, word) in [
        (
            "short",
            Work::Add {
                a: vec![1.; 64],
                b: vec![2.; 64],
            },
            3f32.to_bits(),
        ),
        (
            "long",
            Work::Matrix {
                rows: 192,
                inner: 1024,
                cols: 512,
                a: vec![1; 192 * 1024],
                b: vec![1; 1024 * 512],
            },
            1024,
        ),
    ] {
        for pair in 0..6 {
            for offset in 0..2 {
                let arm = (pair + offset) % 2;
                let Some(program) = &programs[arm] else {
                    continue;
                };
                let socket = TcpListener::bind("127.0.0.1:0").unwrap();
                let address = socket.local_addr().unwrap();
                drop(socket);
                let _worker = launch(program, address, &secret);
                let peer = Connection::new(&format!("http://{address}"));
                let info = ready(&peer, &key).await;
                let job = Job {
                    id: format!("{name}-{pair}"),
                    device: Device::Cpu,
                    grain: 192,
                    required_adapter: None,
                    gpu_memory_bytes: 0,
                    work: work.clone(),
                };
                let words = job.words(job.extent()).unwrap();
                let digest = hash(&job).unwrap();
                let grant = Grant {
                    id: job.id.clone(),
                    job: digest,
                    node: info.node,
                    boot: info.boot,
                    generation: 1,
                };
                let call = Call::Prepare {
                    grant: grant.clone(),
                    revision: info.revision,
                    job: Box::new(job),
                    checkpoint: Checkpoint::new(digest, 0, vec![]).unwrap(),
                };
                assert!(matches!(
                    peer.send(&key, &call).await.unwrap(),
                    Reply::Prepared(..)
                ));
                let step = Call::Step {
                    grant: grant.clone(),
                    start: 0,
                };
                let mut requests = 0;
                let clock = Instant::now();
                let (elapsed, unit) = tokio::time::timeout(Duration::from_secs(10), async {
                    loop {
                        requests += 1;
                        let deadline = tokio::time::Instant::now() + Duration::from_millis(25);
                        match peer.send(&key, &step).await.unwrap() {
                            Reply::Unit(u) => break (clock.elapsed(), u),
                            Reply::Pending => tokio::time::sleep_until(deadline).await,
                            other => panic!("{other:?}"),
                        }
                    }
                })
                .await
                .unwrap();
                assert_eq!(unit.grant, grant);
                assert!(unit.verify().unwrap());
                assert_eq!(unit.words.len(), words);
                assert!(unit.words.iter().all(|&v| v == word));
                println!(
                    "STEP_SAMPLE {}",
                    serde_json::json!({
                        "work":name, "arm": if arm == 0 {"channel"} else {"async"},
                        "pair":pair + 1, "requests":requests, "elapsed_ns":elapsed.as_nanos() as u64,
                        "words_verified":words,
                    })
                );
                assert!(
                    matches!(peer.send(&key, &step).await.unwrap(), Reply::Unit(replay) if replay.checksum == unit.checksum)
                );
                assert!(matches!(
                    peer.send(&key, &Call::Release(grant)).await.unwrap(),
                    Reply::Released
                ));
            }
        }
    }
}
