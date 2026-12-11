//! Three production placements on the same matrix and worker budget.
use super::*;
use forest_p::Placement;
use std::time::Instant;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "physical per-job automatic placement and matched end-to-end controls"]
async fn physical_auto_matrix() {
    use forest_p::{AutoJob, ComputeResult, PlanReason};
    let (a, b, expected) = matrices(2051);
    let reverse = std::env::var_os("FOREST_P_ATTR_REVERSE").is_some();
    for workers in if reverse { [10, 2] } else { [2, 10] } {
        let c = Coordinator::with_metal(CpuConfig {
            workers,
            ..Default::default()
        })
        .await
        .unwrap();
        let orders = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
            [1, 0, 2],
            [0, 2, 1],
        ];
        for round in 0..18 {
            for pos in 0..3 {
                let arm = orders[round % 6][if reverse { 2 - pos } else { pos }];
                let id = format!("test-{round}-{arm}");
                let start = Instant::now();
                let (r, selected, height, reason, moves, handle) = if arm == 0 {
                    let h = c
                        .submit_auto(AutoJob::matmul(id, a.clone(), b.clone()))
                        .await
                        .unwrap();
                    let plan = h.plan().unwrap();
                    assert!(
                        plan.candidates
                            .iter()
                            .all(|e| e.samples == 0 && e.block_prediction.is_none())
                    );
                    assert_eq!(plan.reason, PlanReason::ColdStart);
                    let ComputeResult::Matrix(v) = h.wait().await.unwrap() else {
                        panic!("matrix")
                    };
                    (
                        v,
                        plan.selected.placement,
                        plan.selected.block_size,
                        format!("{:?}", plan.reason),
                        h.reroutes(),
                        Some(h),
                    )
                } else {
                    let gpu = arm == 2;
                    let height = if gpu { 768 } else { 48 };
                    let mut s = JobSpec::matmul(id, a.clone(), b.clone(), height);
                    if gpu {
                        s.implementations = vec![METAL_ROWS.into()];
                    }
                    (
                        c.submit(s).await.unwrap().wait().await.unwrap(),
                        if gpu {
                            Placement::Metal
                        } else {
                            Placement::Cpu
                        },
                        height,
                        "Fixed".into(),
                        Vec::new(),
                        None,
                    )
                };
                let elapsed = start.elapsed().as_nanos() as u64;
                assert_eq!(r.matrix.values(), expected);
                let mut seen = vec![false; 2051usize.div_ceil(height)];
                for k in &r.commits {
                    assert!(!std::mem::replace(&mut seen[k.task], true));
                    let gpu = moves.iter().find(|m| m.task == k.task).map_or(
                        selected == Placement::Metal
                            || selected == Placement::Mixed && k.task % 2 == 1,
                        |m| m.to == Placement::Metal,
                    );
                    assert_eq!(k.executor, if gpu { "gpu0" } else { "cpu0" });
                }
                assert!(seen.into_iter().all(|x| x));
                println!(
                    "AUTO_MATRIX {}",
                    json!({"session":if reverse{"B"}else{"A"},"workers":workers,"round":round,"arm":arm,"height":height,"plan":format!("{selected:?}"),"reason":reason,"ns":elapsed,"process":handle.as_ref().map(|h|super::schedule::process(h,&r.commits)).unwrap_or_else(||json!({"mode":"single_device_control","initial":format!("{selected:?}"),"changes":[],"committed":r.commits.len()})),"checked":expected.len()})
                );
            }
        }
    }
}
