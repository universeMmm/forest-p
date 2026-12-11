//! Paired production submit-to-wait measurements on cold runtimes, with CPU-only and Metal-only controls.
#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "support/schedule.rs"]
mod schedule;
use forest_p::{
    AutoJob, ComputeResult, Coordinator, CpuConfig, JobResult, JobSpec, METAL_ROWS, Matrix,
    PlanReason,
};
use serde_json::json;
use std::time::{Duration, Instant};

const GRAINS: [usize; 3] = [48, 192, 768];
const INNER: usize = 512;
const COLS: usize = 384;
fn operands(rows: usize) -> (Matrix, Matrix) {
    (
        Matrix::new(
            rows,
            INNER,
            (0..rows * INNER)
                .map(|i| (i / INNER % 5) as i32 - 2)
                .collect(),
        )
        .unwrap(),
        Matrix::new(
            INNER,
            COLS,
            (0..INNER * COLS)
                .map(|i| (i % COLS % 7) as i32 - 3)
                .collect(),
        )
        .unwrap(),
    )
}
fn check(result: &JobResult, rows: usize, grain: usize) {
    assert_eq!(result.matrix.shape(), (rows, COLS));
    assert!(result.matrix.values().iter().enumerate().all(
        |(i, &v)| v == INNER as i32 * ((i / COLS % 5) as i32 - 2) * ((i % COLS % 7) as i32 - 3)
    ));
    let mut seen = vec![false; rows.div_ceil(grain)];
    for c in &result.commits {
        assert!(!std::mem::replace(&mut seen[c.task], true));
        assert_eq!(c.rows, c.task * grain..((c.task + 1) * grain).min(rows));
    }
    assert!(seen.into_iter().all(|v| v));
}
fn ns(d: Duration) -> u64 {
    d.as_nanos() as u64
}
fn stages(result: &JobResult) -> serde_json::Value {
    let mut devices = Vec::new();
    for name in ["cpu0", "gpu0"] {
        let mut blocks = 0;
        let mut compute = 0;
        let mut service = 0;
        let mut measured = 0;
        for c in result.commits.iter().filter(|c| c.executor == name) {
            let t = c.execution.unwrap();
            blocks += 1;
            service += ns(t.service);
            if let Some(d) = t.compute {
                compute += ns(d);
                measured += 1;
            }
        }
        devices.push(json!({"device":name,"blocks":blocks,"measured":measured,"compute_ns":compute,"service_ns":service}));
    }
    json!(devices)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real M5 paired automatic, CPU-only and Metal-only matrix jobs"]
async fn physical_paired_first_matrix() {
    let setting = |name, default| {
        std::env::var(name)
            .ok()
            .map_or(default, |v| v.parse::<usize>().unwrap())
    };
    let workers = setting("FOREST_P_WORKERS", 2);
    let offset = setting("FOREST_P_ORDER", 0);
    let rounds = setting("FOREST_P_ROUNDS", 18);
    let config = CpuConfig {
        workers,
        ..Default::default()
    };
    let rows = setting("FOREST_P_MATRIX_ROWS", 2051);
    let (a, b) = operands(rows);
    // Seven treatment groups: automatic, then three grains per device. Rotate
    // each group through every position and reverse the order every seven rounds.
    let order = [0, 1, 6, 2, 5, 3, 4];
    for round in 0..rounds {
        let cycle = (round + offset) % (2 * order.len());
        for pos in 0..order.len() {
            let column = if cycle < order.len() {
                pos
            } else {
                order.len() - 1 - pos
            };
            let arm = (order[column] + cycle) % order.len();
            if arm == 0 {
                let c = Coordinator::with_metal(config.clone()).await.unwrap();
                let job = AutoJob::matmul("test", a.clone(), b.clone());
                let start = Instant::now();
                let h = c.submit_auto(job).await.unwrap();
                let admit = start.elapsed();
                let result = h.wait().await.unwrap();
                let total = start.elapsed();
                let ComputeResult::Matrix(result) = result else {
                    panic!("matrix")
                };
                let dec = h.plan().unwrap();
                assert_eq!(dec.reason, PlanReason::ColdStart);
                assert!(
                    dec.candidates
                        .iter()
                        .all(|e| e.samples == 0 && e.block_prediction.is_none())
                );
                let p = dec.selected;
                check(&result, rows, p.block_size);
                println!(
                    "FIRST_MATRIX {}",
                    json!({"rows":rows,"round":round,"position":pos,"arm":"auto","workers":workers,"grain":p.block_size,"placement":format!("{:?}",p.placement),"admit_ns":ns(admit),"total_ns":ns(total),"reroutes":h.reroutes().len(),"process":schedule::process(&h,&result.commits),"devices":stages(&result)})
                );
            } else {
                let gpu = arm > GRAINS.len();
                let grain = GRAINS[(arm - 1) % GRAINS.len()];
                let (labels, placement, executor) = if gpu {
                    (["cold_gpu", "warm_gpu"], "Metal", "gpu0")
                } else {
                    (["cold_cpu", "warm_cpu"], "Cpu", "cpu0")
                };
                // Both controls get the same fresh Metal-capable runtime as auto.
                let c = Coordinator::with_metal(config.clone()).await.unwrap();
                for arm in labels {
                    let mut spec = JobSpec::matmul(arm, a.clone(), b.clone(), grain);
                    if gpu {
                        spec.implementations = vec![METAL_ROWS.into()];
                    }
                    let start = Instant::now();
                    let h = c.submit(spec).await.unwrap();
                    let admit = start.elapsed();
                    let result = h.wait().await.unwrap();
                    let total = start.elapsed();
                    check(&result, rows, grain);
                    assert!(
                        result
                            .commits
                            .iter()
                            .all(|block| block.executor == executor)
                    );
                    println!(
                        "FIRST_MATRIX {}",
                        json!({"rows":rows,"round":round,"position":pos,"arm":arm,"workers":workers,"grain":grain,"placement":placement,"process":{"mode":"single_device_control","initial":placement,"changes":[],"final_device":executor,"committed":result.commits.len()},"admit_ns":ns(admit),"total_ns":ns(total),"devices":stages(&result)})
                    );
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires Metal to validate both integer kernels and their tails"]
async fn physical_integer_matrix_edges() {
    use sha2::{Digest, Sha256};
    fn digest(words: &[i32]) -> [u8; 32] {
        Sha256::digest(bytemuck::cast_slice(words)).into()
    }
    let c = Coordinator::with_metal(CpuConfig::default()).await.unwrap();
    for (r, k, n, h) in [
        (1, 1, 4, 1),
        (35, 65, 36, 17),
        (33, 33, 37, 7),
        (5, 4096, 4, 3),
    ] {
        let a = Matrix::new(
            r,
            k,
            (0..r * k)
                .map(|i| {
                    if k == 4096 {
                        8
                    } else {
                        ((i * 7 + 3) % 17) as i32 - 8
                    }
                })
                .collect(),
        )
        .unwrap();
        let b = Matrix::new(
            k,
            n,
            (0..k * n)
                .map(|i| {
                    if k == 4096 {
                        -8
                    } else {
                        ((i * 11 + 1) % 17) as i32 - 8
                    }
                })
                .collect(),
        )
        .unwrap();
        let expected: Vec<_> = (0..r * n)
            .map(|i| {
                (0..k)
                    .map(|j| {
                        i64::from(a.values()[(i / n) * k + j])
                            * i64::from(b.values()[j * n + i % n])
                    })
                    .sum::<i64>() as i32
            })
            .collect();
        let mut spec = JobSpec::matmul(format!("edges-{r}-{k}-{n}"), a.clone(), b.clone(), h);
        spec.implementations = vec![METAL_ROWS.into()];
        let out = c.submit(spec).await.unwrap().wait().await.unwrap();
        assert_eq!(out.matrix.values(), expected);
        let b_hash = digest(b.values());
        for block in &out.commits {
            let lo = block.rows.start;
            let hi = block.rows.end;
            assert_eq!(
                block.input_sha256,
                [digest(&a.values()[lo * k..hi * k]), b_hash]
            );
            assert_eq!(block.output_sha256, digest(&expected[lo * n..hi * n]));
        }
    }
}
