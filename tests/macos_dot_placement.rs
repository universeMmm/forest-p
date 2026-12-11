//! Compare the three full production paths under the same numerical and commit contract.
#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "support/dot_fixture.rs"]
mod fixture;

use fixture::{CHUNK, LEN, block_reference::reference, inputs};
#[path = "support/schedule.rs"]
mod schedule;
use forest_p::{
    ComputeResult, Coordinator, CpuConfig, DotOutput, DotPrecision, Placement, VectorOp,
    VectorOutput, VectorSpec,
};
use serde_json::json;
use std::time::Instant;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "physical Apple Silicon single-device controls"]
async fn physical_dot_device_controls() {
    let workers = if std::env::var_os("FOREST_P_DOT_ALL_WORKERS").is_some() {
        CpuConfig::default().workers
    } else {
        2
    };
    let c = Coordinator::with_metal(CpuConfig {
        workers,
        ..Default::default()
    })
    .await
    .unwrap();
    let reverse = std::env::var_os("FOREST_P_ATTR_REVERSE").is_some();
    let places = [Placement::Cpu, Placement::Metal];
    let sizes = if reverse {
        [65536, CHUNK, 4096]
    } else {
        [4096, CHUNK, 65536]
    };
    let budget = DotPrecision {
        output: DotOutput::F64,
        abs_tol: 0.,
        rel_tol: 0.,
    };
    let mut rows = Vec::new();
    for cancellation in [reverse, !reverse] {
        let w = if cancellation {
            "cancellation"
        } else {
            "dyadic"
        };
        let (a, b, expected) = inputs(cancellation);
        assert_eq!(a.len(), LEN);
        for chunk in sizes {
            let blocks = reference(&a, &b, chunk);
            for i in 0..38 {
                for pos in 0..2 {
                    let p = places[(i + pos + usize::from(reverse)) % 2];
                    let id = format!("{w}-{chunk}-{i}-{pos}");
                    let mut s = VectorSpec::new(&id, VectorOp::Dot, a.clone(), b.clone(), chunk);
                    s.placement = p;
                    s.dot_precision = Some(budget);
                    let start = Instant::now();
                    let h = c.submit_compute(s).await.unwrap();
                    let admitted = start.elapsed();
                    let out = h.wait().await.unwrap();
                    let total = start.elapsed();
                    let ComputeResult::Vector(v) = out else {
                        panic!("expected vector job")
                    };
                    let VectorOutput::Scalar64(x) = v.output else {
                        panic!("expected f64")
                    };
                    assert_eq!(x.to_bits(), expected.to_bits());
                    assert_eq!(v.job_id, id);
                    let audit = v.dot_audit.as_ref().unwrap();
                    assert_eq!(audit.requested, Some(budget));
                    assert_eq!(audit.absolute_error_estimate, 0.);
                    let mut seen = vec![false; blocks.len()];
                    let mut gpu = 0;
                    for r in &v.commits {
                        let g = p == Placement::Metal;
                        let block = &blocks[r.task];
                        assert!(!std::mem::replace(&mut seen[r.task], true));
                        assert_eq!(r.rows, block.indices);
                        assert_eq!(r.input_sha256, block.inputs);
                        assert_eq!(r.output_sha256, if g { block.gpu } else { block.cpu });
                        assert_eq!(r.executor, if g { "gpu0" } else { "cpu0" });
                        gpu += usize::from(g);
                    }
                    assert!(seen.into_iter().all(|ok| ok));
                    if i >= 2 {
                        rows.push(json!({"session":if reverse {"B"} else {"A"},"workload":w,"adapter":c.metal_adapter(),"workers":workers,
                            "chunk":chunk,"round":i-1,"position":pos,"placement":format!("{p:?}"),"gpu_blocks":gpu,
                            "blocks":blocks.len(),"value":x,"error":audit.absolute_error_estimate,
                            "admit_ns":admitted.as_nanos() as u64,"total_ns":total.as_nanos() as u64}));
                    }
                }
            }
        }
    }
    for r in rows {
        println!("DOT_DEVICE {r}");
    }
}

// Export existing ticket timestamps after wait() so clock reads and sorting do not
// affect the measured jobs. Timestamps in an attempt belong to one job-local origin.
fn dot_receipt_summary(h: &forest_p::ComputeHandle, blocks: usize) -> serde_json::Value {
    let tickets = h.attempt_receipts();
    assert_eq!(tickets.len(), blocks);
    let mut commit_lag = Vec::with_capacity(blocks);
    for t in &tickets {
        let done = t.completed.unwrap();
        let committed = t.committed.unwrap();
        assert!(
            t.issued <= t.accepted.unwrap() && t.accepted.unwrap() <= done && done <= committed
        );
        commit_lag.push((committed - done).as_nanos() as u64);
    }
    commit_lag.sort_unstable();
    let issued = tickets.iter().map(|t| t.issued).min().unwrap();
    let last = tickets.iter().map(|t| t.committed.unwrap()).max().unwrap();
    json!({"first_issue_to_last_commit_ns":(last-issued).as_nanos() as u64,
           "terminal_to_commit_p50_ns":commit_lag[(blocks-1)/2],
           "terminal_to_commit_p95_ns":commit_lag[(blocks*95).div_ceil(100)-1]})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "balanced paired triads with identical exact vector inputs"]
async fn physical_dot_triads() {
    use forest_p::AutoJob;
    let budget = DotPrecision {
        output: DotOutput::F64,
        abs_tol: 0.,
        rel_tol: 0.,
    };
    let grain = 4096;
    for workers in [2, 10] {
        for cancellation in [false, true] {
            let name = if cancellation {
                "cancellation"
            } else {
                "dyadic"
            };
            let (a, b, expected) = inputs(cancellation);
            let refs = reference(&a, &b, grain);
            let c = Coordinator::with_metal(CpuConfig {
                workers,
                ..Default::default()
            })
            .await
            .unwrap();
            for r in 0..=12 {
                for (position, &arm) in schedule::TRIADS[r % 6].iter().enumerate() {
                    let id = format!("{name}-{workers}-{r}-{arm}");
                    let job =
                        AutoJob::vector(&id, VectorOp::Dot, a.clone(), b.clone(), Some(budget));
                    let mut spec = VectorSpec::new(&id, VectorOp::Dot, a.clone(), b.clone(), grain);
                    spec.placement = if arm == "gpu" {
                        Placement::Metal
                    } else {
                        Placement::Cpu
                    };
                    spec.dot_precision = Some(budget);
                    let start = Instant::now();
                    let h = if arm == "auto" {
                        c.submit_auto(job).await.unwrap()
                    } else {
                        c.submit_compute(spec).await.unwrap()
                    };
                    let admit = start.elapsed();
                    let output = h.wait().await.unwrap();
                    let total = start.elapsed();
                    let ComputeResult::Vector(v) = output else {
                        panic!("vector")
                    };
                    let VectorOutput::Scalar64(actual) = v.output else {
                        panic!("expected f64 output")
                    };
                    assert_eq!(actual.to_bits(), expected.to_bits());
                    assert_eq!(v.dot_audit.as_ref().unwrap().requested, Some(budget));
                    assert_eq!(v.dot_audit.as_ref().unwrap().absolute_error_estimate, 0.);
                    let mut seen = vec![false; refs.len()];
                    let mut gpu = 0;
                    for rec in &v.commits {
                        assert!(!std::mem::replace(&mut seen[rec.task], true));
                        let b = &refs[rec.task];
                        let metal = rec.executor == "gpu0";
                        gpu += usize::from(metal);
                        assert_eq!(rec.rows, b.indices);
                        assert_eq!(rec.input_sha256, b.inputs);
                        assert_eq!(rec.output_sha256, if metal { b.gpu } else { b.cpu });
                    }
                    assert!(seen.iter().all(|&ok| ok));
                    match arm {
                        "auto" => {
                            let plan = h.plan().unwrap();
                            assert_eq!(plan.selected.block_size, grain);
                            assert_eq!(plan.reason, forest_p::PlanReason::ColdStart);
                            assert!(
                                plan.candidates
                                    .iter()
                                    .all(|p| p.samples == 0 && p.block_prediction.is_none())
                            );
                            if r > 0 {
                                println!("SCHEDULE_PROCESS {}", schedule::process(&h, &v.commits));
                            }
                        }
                        "cpu" => assert_eq!(gpu, 0),
                        "gpu" => assert_eq!(gpu, refs.len()),
                        _ => unreachable!(),
                    }
                    if r > 0 {
                        let audit = v.dot_audit.as_ref().unwrap();
                        println!(
                            "TRIAD {}",
                            json!({"job":id,"workload":name,"workers":workers,"adapter":c.metal_adapter(),"round":r,"position":position+1,"arm":arm,"checked":LEN,"grain":grain,"blocks":refs.len(),"gpu_blocks":gpu,"value":actual,"value_bits":actual.to_bits(),"reference_bits":expected.to_bits(),"error":audit.absolute_error_estimate,"corrected_on_cpu":audit.corrected_on_cpu,"receipts":dot_receipt_summary(&h,refs.len()),"exact_before_join_ns":audit.exact_time_before_join.as_nanos() as u64,"verify_ns":audit.verification_time.as_nanos() as u64,"early_exact_ns":audit.early_exact_time.map(|t|t.as_nanos() as u64),"admit_ns":admit.as_nanos() as u64,"total_ns":total.as_nanos() as u64})
                        );
                    }
                    assert!(c.release_completed(&h));
                }
            }
        }
    }
}
