//! Gate real handoffs and delivery of sealed reports while the public job is running.
use super::*;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::{sync::oneshot, time::timeout};

enum Command {
    Inspect,
    Dispatch(usize),
    Return { task: usize, source: String },
}

struct Observation {
    entries: Vec<CommitRecord>,
    grant: Option<Arc<Grant>>,
    report: Option<Report>,
    outcome: Option<Outcome>,
}

type Request = (Command, oneshot::Sender<Observation>);
pub(super) struct Driver {
    requests: tokio::sync::Mutex<mpsc::Receiver<Request>>,
    effects: Arc<Mutex<Vec<String>>>,
}
impl Driver {
    pub(super) fn record(&self, effect: String) {
        self.effects.lock().unwrap().push(effect);
    }

    pub(super) async fn drive(&self, run: &mut JobRun<'_>) -> Result<(), JobError> {
        let mut requests = self.requests.lock().await;
        let mut evidence = HashMap::<usize, Report>::new();
        while run.ledger.committed_count() < run.ledger.task_count() {
            let (cmd, respond) = requests.recv().await.ok_or(JobError::Stopped)?;
            let mut grant = None;
            let mut report = None;
            let mut outcome = None;
            match cmd {
                Command::Inspect => {}
                Command::Dispatch(task) => grant = Some(run.dispatch(task).await?),
                Command::Return { task, source } => {
                    while !evidence.contains_key(&task) {
                        let raw = run.receive().await?;
                        assert!(
                            evidence.insert(raw.task, raw).is_none(),
                            "executor returned twice"
                        );
                    }
                    let raw = evidence[&task].clone();
                    grant = Some(run.ledger.lookup(task)?);
                    let accepted = run.accept(source, raw.clone()).await?;
                    if accepted == Outcome::Committed {
                        self.record(format!("ResultCommitted(T{task})"));
                    }
                    report = Some(raw);
                    outcome = Some(accepted);
                }
            }
            let obs = Observation {
                entries: run.ledger.entries().to_vec(),
                grant,
                report,
                outcome,
            };
            respond.send(obs).map_err(|_| JobError::Stopped)?;
        }
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn words(matrix: &Value) -> Vec<i32> {
    matrix["rows"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
        .collect()
}
fn matrix(data: &Value) -> Matrix {
    let values = words(data);
    assert_eq!(hex(&crate::auth::words(&values)), data["sha256"]);
    Matrix::new(
        data["shape"][0].as_u64().unwrap() as usize,
        data["shape"][1].as_u64().unwrap() as usize,
        values,
    )
    .unwrap()
}
async fn step(send: &mpsc::Sender<Request>, cmd: Command) -> Observation {
    let (reply, response) = oneshot::channel();
    send.send((cmd, reply)).await.ok().unwrap();
    response.await.unwrap()
}

#[tokio::test]
#[ignore = "requires a physical Metal adapter"]
async fn mixed_fixture_e0_to_e8() {
    timeout(Duration::from_secs(45), replay())
        .await
        .expect("fixture deadline");
}
async fn replay() {
    let f: Value = serde_json::from_str(include_str!(
        "../../docs/fixtures/phase1-matmul-i32-rows-e2e.json"
    ))
    .unwrap();
    let setup = &f["setup"];
    let s = &f["job_spec"];
    let mut spec = JobSpec::matmul(
        s["job_id"].as_str().unwrap(),
        matrix(&s["inputs"]["A"]),
        matrix(&s["inputs"]["B"]),
        s["block_height"].as_u64().unwrap() as usize,
    );
    spec.operator = s["operator_version"].as_str().unwrap().into();
    spec.implementations = serde_json::from_value(s["implementations"].clone()).unwrap();
    let mut coordinator = Coordinator::with_metal(CpuConfig {
        workers: setup["executors"]["cpu0"]["reserved_item_capacity"]
            .as_u64()
            .unwrap() as usize,
        ..Default::default()
    })
    .await
    .unwrap();
    let runtime = Arc::get_mut(&mut coordinator.runtime).unwrap();
    let key_hex = setup["fixture_hmac_key_hex"].as_str().unwrap();
    let key: Vec<_> = (0..key_hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&key_hex[i..i + 2], 16).unwrap())
        .collect();
    runtime.signer = Signer::new(&key);
    let effects = Arc::new(Mutex::new(Vec::new()));
    let (send, requests) = mpsc::channel(1);
    runtime.replay = Some(Driver {
        requests: requests.into(),
        effects: effects.clone(),
    });
    let steps = f["steps"].as_array().unwrap();
    assert_eq!(
        steps[0]["input"],
        json!({"op":"submit","spec_ref":"job_spec"})
    );
    assert_eq!(steps[0]["expect"]["handle_id"], setup["handle_id"]);
    let reference: Vec<i32> = (0..spec.a.shape().0)
        .flat_map(|row| {
            let spec = &spec;
            (0..spec.b.shape().1).map(move |col| {
                (0..spec.a.shape().1)
                    .map(|k| {
                        i64::from(spec.a.values()[row * spec.a.shape().1 + k])
                            * i64::from(spec.b.values()[k * spec.b.shape().1 + col])
                    })
                    .sum::<i64>()
                    .try_into()
                    .unwrap()
            })
        })
        .collect();
    let inner = spec.a.shape().1;
    let cols = spec.b.shape().1;
    let handle = coordinator.submit(spec).await.unwrap();
    assert_eq!(handle.job_id(), s["job_id"]);
    let mut waiter = std::pin::pin!(handle.wait());
    let mut origin = HashMap::new();
    for (i, row) in steps.iter().enumerate() {
        let id = row["step_id"].as_str().unwrap();
        let input = &row["input"];
        let expected = &row["expect"];
        assert_eq!(id, format!("E{i}"));
        let op = input["op"].as_str().unwrap();
        let target = |node: &Value| {
            node["task_id"]
                .as_str()
                .unwrap()
                .strip_prefix('T')
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let (cmd, record) = match op {
            "submit" => (Command::Inspect, Value::Null),
            "wait" => {
                assert_eq!(input["waiter_id"], setup["waiter_id"]);
                assert_eq!(input["handle_id"], setup["handle_id"]);
                (Command::Inspect, Value::Null)
            }
            "dispatch" => {
                let batch = &f["dispatch_batches"][input["batch_ref"].as_str().unwrap()];
                (Command::Dispatch(target(batch)), batch.clone())
            }
            "report" => {
                let raw = &f["reports"][input["report_ref"].as_str().unwrap()];
                let source = input["source_event_id"].as_str().unwrap();
                assert!(origin.insert(source, id).is_none());
                (
                    Command::Return {
                        task: target(raw),
                        source: source.into(),
                    },
                    raw.clone(),
                )
            }
            _ => panic!("{id} unknown input: {input}"),
        };
        let obs = step(&send, cmd).await;
        if let Some(g) = &obs.grant {
            let task = &record["task_id"];
            let plan = &f["expected_plan"]["blocks"][task.as_str().unwrap()];
            assert_eq!(
                json!([g.block.rows.start * inner, g.block.rows.end * inner]),
                plan["a_element_range"],
                "{id} {task} A slice"
            );
            assert_eq!(
                json!([g.block.rows.start * cols, g.block.rows.end * cols]),
                plan["c_element_range"],
                "{id} {task} C placement"
            );
            assert_eq!(
                json!([g.block.rows.start, g.block.rows.end]),
                plan["rows"],
                "{id} {task} rows"
            );
            assert_eq!(
                g.block.output_len * 4,
                plan["valid_output_bytes"],
                "{id} {task} bytes"
            );
            assert_eq!(g.job.as_ref(), record["job_id"], "{id} {task} job");
            assert_eq!(g.generation, record["generation"], "{id} {task} generation");
            assert_eq!(g.executor, record["executor_id"], "{id} {task} executor");
            if op == "dispatch" {
                assert_eq!(
                    g.backend.identity().1,
                    record["implementation_id"],
                    "{id} {task} implementation"
                );
                assert_eq!(plan["rows"], record["rows"]);
            } else {
                let raw = obs.report.as_ref().unwrap();
                assert_eq!(
                    json!(g.block.inputs.map(|h| hex(&h))),
                    record["input_sha256"],
                    "{id} {task} inputs"
                );
                assert_eq!(
                    raw.values,
                    words(&record),
                    "{id} {task} returned rows: {input}"
                );
                assert_eq!(raw.values.len() * 4, record["valid_bytes"]);
                assert_eq!(
                    hex(&raw.digest),
                    record["output_sha256"],
                    "{id} {task} digest"
                );
                assert_eq!(hex(&raw.tag), record["hmac_sha256"], "{id} {task} HMAC");
                let committed = obs.entries.iter().find(|r| r.task == raw.task).unwrap();
                assert_eq!(
                    origin[committed.source_event.as_str()],
                    expected["commit_origin_step"],
                    "{id} {task} first receipt"
                );
            }
        }
        let outcome = match op {
            "submit" => "JobAccepted",
            "wait" => "WaitPending",
            "dispatch" => "HandedOff",
            _ => match obs.outcome.unwrap() {
                Outcome::Committed => "Committed",
                Outcome::AlreadyCommitted => "AlreadyCommitted",
                Outcome::StaleAttempt => "StaleAttempt",
            },
        };
        assert_eq!(outcome, expected["outcome"], "{id} {input}");
        assert_eq!(
            obs.entries.len(),
            expected["valid_commits"],
            "{id} results count"
        );
        let mut tasks: Vec<_> = obs.entries.iter().map(|c| format!("T{}", c.task)).collect();
        tasks.sort();
        assert_eq!(
            json!(tasks),
            expected["committed_tasks"],
            "{id} results identities"
        );
        if i + 1 < steps.len() {
            assert!(
                handle.0.completion.borrow().is_none(),
                "{id} published early"
            );
            if i > 0 {
                tokio::select! { biased; result = &mut waiter => panic!("{id} W1 returned early: {result:?}"), _ = std::future::ready(()) => {} }
            }
            assert_eq!(
                expected["wait_state"],
                if i == 0 { "not_started" } else { "pending" }
            );
            assert!(expected["returned_result_ref"].is_null());
        } else {
            let result = (&mut waiter).await.unwrap();
            effects.lock().unwrap().push("WaitReturned(W1)".into());
            assert_eq!(expected["wait_state"], "returned");
            let final_ref = &f[expected["returned_result_ref"].as_str().unwrap()];
            assert_eq!(result.job_id, final_ref["job_id"]);
            assert_eq!(result.commits, obs.entries);
            assert_eq!(json!(result.matrix.shape()), final_ref["shape"]);
            assert_eq!(result.matrix.values(), words(final_ref));
            assert_eq!(result.matrix.values(), reference);
            assert_eq!(result.matrix.values().len() * 4, final_ref["valid_bytes"]);
            assert_eq!(
                hex(&crate::auth::words(result.matrix.values())),
                final_ref["sha256"]
            );
            let history = effects.lock().unwrap();
            let ordered = expected["ordered_effects"].as_array().unwrap();
            assert_eq!(
                json!(&history[history.len() - ordered.len()..]),
                expected["ordered_effects"]
            );
        }
        let publications = effects
            .lock()
            .unwrap()
            .iter()
            .filter(|x| x.as_str() == "JobResultPublished")
            .count();
        assert_eq!(
            publications, expected["job_publications"],
            "{id} publications"
        );
    }
}

fn gpu_only_spec(id: &str) -> JobSpec {
    let mut spec = JobSpec::matmul(
        id,
        Matrix::new(2, 3, vec![0, 1, -1, 2, -2, 1]).unwrap(),
        Matrix::new(3, 2, vec![1, 2, 0, -1, 2, 1]).unwrap(),
        2,
    );
    spec.implementations = vec![METAL_ROWS.into()];
    spec
}
#[tokio::test]
#[ignore = "requires a physical Metal adapter"]
async fn standalone_metal_block() {
    let runtime = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    let handle = runtime.submit(gpu_only_spec("single")).await.unwrap();
    let result = timeout(Duration::from_secs(30), handle.wait())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.matrix.values(), [-2, -2, 4, 7]);
    assert_eq!(result.commits.len(), 1);
    assert_eq!(result.commits[0].implementation, METAL_ROWS);
}

#[tokio::test]
#[ignore = "requires a physical Metal adapter"]
async fn repeated_metal_blocks_cover_partial_workgroups_and_tail() {
    let runtime = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    let a = Matrix::new(19, 3, (0..57).map(|i| i % 13 - 6).collect()).unwrap();
    let b = Matrix::new(3, 11, (0..33).map(|i| i % 11 - 5).collect()).unwrap();
    let reference = JobSpec::matmul("multi-cpu", a, b, 9);
    let mut gpu = reference.clone();
    gpu.job_id = "multi-gpu".into();
    gpu.implementations = vec![METAL_ROWS.into()];
    let expected = runtime
        .submit(reference)
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    let handle = runtime.submit(gpu).await.unwrap();
    let actual = timeout(Duration::from_secs(30), handle.wait())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(actual.matrix, expected.matrix);
    assert_eq!(actual.commits.len(), 3);
    assert!(
        actual
            .commits
            .iter()
            .all(|c| c.implementation == METAL_ROWS)
    );
    assert_eq!(
        actual.commits.iter().find(|c| c.task == 2).unwrap().rows,
        18..19
    );
}

#[tokio::test]
#[ignore = "requires a physical Metal adapter"]
async fn readback_error_reaches_waiters() {
    let runtime = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    runtime
        .runtime
        .metal
        .as_ref()
        .unwrap()
        .cancel_next_map
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let handle = runtime.submit(gpu_only_spec("bad-map")).await.unwrap();
    let err = timeout(Duration::from_secs(30), handle.wait())
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        matches!(&err, JobError::Metal{ task:0, reason } if reason.contains("map")),
        "{err:?}"
    );
    assert_eq!(handle.wait().await.unwrap_err(), err);
}

#[tokio::test]
#[ignore = "requires a physical Metal adapter"]
async fn lost_device_reaches_waiter() {
    let runtime = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    runtime.runtime.metal.as_ref().unwrap().destroy_for_test();
    let handle = runtime.submit(gpu_only_spec("lost")).await.unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(30), handle.wait())
            .await
            .unwrap(),
        Err(JobError::Metal { task: 0, .. })
    ));
}
