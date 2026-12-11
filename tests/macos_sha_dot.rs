//! Release acceptance of the public submission API. The forest_p dependency is
//! compiled without cfg(test), including both admission and digest selection.
#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "support/dot_fixture.rs"]
mod fixture;

use fixture::{CHUNK, LEN, block_reference::reference, inputs};
use forest_p::timing::now_ns;
use forest_p::{
    ComputeResult, Coordinator, CpuConfig, DotOutput, DotPrecision, Placement, VectorOp,
    VectorOutput, VectorSpec,
};
use serde_json::json;

const ROUNDS: usize = 50;
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "paired production-library SHA-256 / precision acceptance on physical Apple Silicon"]
async fn production_sha_dot() {
    let profile = std::env::var_os("FOREST_P_SHA_TRACE").is_some();
    let config = CpuConfig {
        workers: 2,
        ..Default::default()
    };
    let coordinator = if profile {
        Coordinator::with_timed_metal(config).await
    } else {
        Coordinator::with_metal(config).await
    }
    .unwrap();
    let adapter = coordinator.metal_adapter().unwrap();
    let reverse = std::env::var_os("FOREST_P_SHA_REVERSE").is_some();
    let mut samples = Vec::with_capacity(ROUNDS * 4);
    let budget = DotPrecision {
        output: DotOutput::F64,
        abs_tol: 0.0,
        rel_tol: 0.0,
    };
    for cancellation in [reverse, !reverse] {
        let workload = if cancellation {
            "cancellation"
        } else {
            "dyadic"
        };
        let (a, b, expected) = inputs(cancellation);
        assert_eq!(a.len(), LEN);
        assert_eq!(
            expected,
            if cancellation {
                -19343.5546875
            } else {
                0.0517578125
            }
        );
        let blocks = reference(&a, &b, CHUNK);
        assert_eq!(blocks.len(), 65);
        assert_eq!(blocks.last().unwrap().indices.len(), 3);
        for iteration in 0..(ROUNDS + 2) {
            for position in 0..2 {
                let on_metal = (position != 0) ^ (iteration % 2 != 0) ^ reverse;
                let place = if on_metal {
                    Placement::Metal
                } else {
                    Placement::Cpu
                };
                let id = format!("{workload}-{iteration}-{position}");
                let mut request = VectorSpec::new(&id, VectorOp::Dot, a.clone(), b.clone(), CHUNK);
                request.placement = place;
                request.dot_precision = Some(budget);
                let start = now_ns();
                let handle = coordinator.submit_compute(request).await.unwrap();
                let admitted = now_ns();
                let published = handle.wait().await.unwrap();
                let end = now_ns();
                assert_eq!(handle.job_id(), id);
                let ComputeResult::Vector(r) = published else {
                    panic!("expected vector result")
                };
                assert_eq!(r.job_id, id);
                let VectorOutput::Scalar64(value) = r.output else {
                    panic!("expected f64")
                };
                assert_eq!(value.to_bits(), expected.to_bits(), "{id}");
                let audit = r.dot_audit.as_ref().unwrap();
                assert_eq!(audit.requested, Some(budget));
                assert_eq!(audit.absolute_error_estimate, 0.0);
                assert_eq!(audit.corrected_on_cpu, cancellation);
                let mut seen = vec![false; blocks.len()];
                let mut gpu_count = 0;
                for commit in &r.commits {
                    let task = commit.task;
                    let block = &blocks[task];
                    assert!(
                        !std::mem::replace(&mut seen[task], true),
                        "{id} duplicate T{task}"
                    );
                    assert_eq!(commit.rows, block.indices, "{id} T{task} range");
                    assert_eq!(
                        commit.input_sha256, block.inputs,
                        "{id} T{task} input digests"
                    );
                    let gpu = on_metal;
                    assert_eq!(
                        commit.executor,
                        if gpu { "gpu0" } else { "cpu0" },
                        "{id} T{task}"
                    );
                    assert_eq!(
                        commit.output_sha256,
                        if gpu { block.gpu } else { block.cpu },
                        "{id} T{task} partial result digest"
                    );
                    gpu_count += usize::from(gpu);
                }
                assert!(seen.iter().all(|v| *v), "{id} missing block");
                if iteration >= 2 {
                    let mut row = json!({"job":id,"adapter":adapter,"reverse":reverse,"workload":workload,
                        "early_exact_ns":audit.early_exact_time.map(|d| d.as_nanos() as u64),"before_join_ns":audit.exact_time_before_join.as_nanos() as u64,
                        "placement":format!("{place:?}"),"round":iteration-1,"position":position,
                        "total_ns":end-start,"admit_ns":admitted-start,
                        "verify_ns":audit.verification_time.as_nanos() as u64,"value":value,
                        "absolute_error":audit.absolute_error_estimate,"corrected":audit.corrected_on_cpu,
                        "commits":r.commits.len(),"gpu_blocks":gpu_count,"input_digests_checked":2*r.commits.len(),
                        "output_digests_checked":r.commits.len()});
                    assert_eq!(profile, r.timeline.is_some());
                    if let Some(t) = &r.timeline {
                        let passes: Vec<_> = t.gpu.iter().map(|g| {
                            let s = &g.stages;
                            assert!([start,s.prepare_ns,s.encoded_ns,s.submit_ns,s.submitted_ns,s.read_ns,end].is_sorted());
                            json!({"tasks":s.tasks,"prepare":s.prepare_ns,"encoded":s.encoded_ns,
                                   "submit":s.submit_ns,"submitted":s.submitted_ns,"read":s.read_ns,
                                   "kernel":g.interval_ns,"raw":g.raw_gpu,"reason":g.reason,
                                   "margin":t.windows[g.window].endpoint_margin_ns})
                        }).collect();
                        let mut tasks = t
                            .gpu
                            .iter()
                            .flat_map(|s| s.stages.tasks.iter().copied())
                            .collect::<Vec<_>>();
                        tasks.sort_unstable();
                        assert_eq!(
                            tasks,
                            if on_metal {
                                (0..blocks.len()).collect::<Vec<_>>()
                            } else {
                                vec![]
                            }
                        );
                        assert_eq!(t.cpu.len() + gpu_count, 65);
                        row["trace"] = json!({"start":start,"admitted":admitted,"end":end, "passes":passes,
                            "last_commit":r.commits.last().unwrap().committed_ns,
                            "cpu_end":t.cpu.iter().map(|c| c.interval_ns[1]).max()});
                    }
                    samples.push(row);
                }
            }
        }
    }
    for row in samples {
        println!("SHA_PROD {row}");
    }
}
