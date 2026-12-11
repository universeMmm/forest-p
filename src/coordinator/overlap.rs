//! M5 acceptance through the public timed coordinator and its committed job timeline.
use super::Coordinator;
use crate::{CpuConfig, JobSpec, METAL_ROWS, Matrix, auth, timing};
use serde_json::{Value, json};
use std::time::Duration;
// Intersect all CPU worker spans with a single GPU pass, merging overlaps so
// two workers running simultaneously never count the same nanosecond twice.
fn union_ns(mut ranges: Vec<(u64, u64)>) -> u64 {
    ranges.sort_unstable();
    let (mut total, mut covered) = (0, 0);
    for (start, end) in ranges {
        total += end.saturating_sub(start.max(covered));
        covered = covered.max(end);
    }
    total
}

fn analyze(result: &crate::JobResult, origin_ns: u64, height: usize) -> Value {
    let timeline = result.timeline.as_ref().unwrap();
    let blocks = M.div_ceil(height);
    assert_eq!(result.commits.len(), blocks);
    assert_eq!(timeline.cpu.len() + timeline.gpu.len(), blocks);
    assert!(!timeline.cpu.is_empty() && !timeline.gpu.is_empty());
    let mut ids = std::collections::HashSet::new();
    let mut identity = |task: usize, generation: u64, executor: &str| {
        assert!(ids.insert(task));
        let c = result.commits.iter().find(|c| c.task == task).unwrap();
        assert_eq!((generation, executor), (c.generation, c.executor));
        assert_eq!(c.rows, task * height..((task + 1) * height).min(M));
    };
    let relative = |t: [u64; 2]| {
        t.map(|endpoint| {
            endpoint
                .checked_sub(origin_ns)
                .expect("origin precedes execution")
        })
    };
    let off_budget = |c: &timing::CpuSpan| {
        c.outer_wall_ns.saturating_sub(c.thread_cpu_ns.unwrap()) + timing::CPU_GUARD_NS
    };
    let cpu:Vec<_>=timeline.cpu.iter().map(|c|{
        identity(c.task,c.generation,"cpu0");
        json!({"task":c.task,"generation":c.generation,"worker":c.worker,"interval_ns":relative(c.interval_ns),
            "outer_wall_ns":c.outer_wall_ns,"thread_cpu_ns":c.thread_cpu_ns,"off_cpu_budget_ns":off_budget(c)})
    }).collect();
    let windows:Vec<_>=timeline.windows.iter().map(|w|{
        assert_eq!(w.mode,timing::ClockMode::Direct,"M5 direct clock qualification: {:?}",w.reason);
        let anchors=w.anchors.map(|a|json!({"cpu_ns":a.cpu_ns,"gpu":a.gpu,"host_bracket_ns":a.host_bracket_ns,"continuous_ns":a.continuous_ns}));
        json!({"mode":"direct","anchors":anchors,"endpoint_margin_ns":w.endpoint_margin_ns})
    }).collect();
    let mut gpu = Vec::new();
    let mut overlap_ns = 0;
    let mut conservative_ns = 0;
    let mut previous_end = 0;
    for g in &timeline.gpu {
        identity(g.task, g.generation, "gpu0");
        let w = &timeline.windows[g.window];
        let interval = g.interval_ns.expect("valid device endpoints");
        assert_eq!(interval, g.raw_gpu);
        let [start, end] = interval;
        assert!(previous_end <= start && start < end);
        previous_end = end;
        let point = union_ns(
            timeline
                .cpu
                .iter()
                .map(|c| (start.max(c.interval_ns[0]), end.min(c.interval_ns[1])))
                .filter(|(s, e)| s < e)
                .collect(),
        );
        let margin = w.endpoint_margin_ns;
        let (safe, witness) = timeline
            .cpu
            .iter()
            .map(|c| {
                let first = (start + margin).max(c.interval_ns[0]);
                let last = (end - margin).min(c.interval_ns[1]);
                (
                    last.saturating_sub(first).saturating_sub(off_budget(c)),
                    c.task,
                )
            })
            .max()
            .unwrap();
        overlap_ns += point;
        conservative_ns += safe;
        gpu.push(json!({"task":g.task,"generation":g.generation,"raw_gpu":g.raw_gpu,"host_bracket_ns":g.host_bracket_ns,
            "window":g.window,"interval_ns":relative(interval),"overlap_ns":point,"conservative_ns":safe,"witness_cpu_task":(safe>0).then_some(witness)}));
    }
    json!({"job":result.job_id,"origin_ns":origin_ns,"timebase":timing::timebase(),"paired_samples":windows.len()*3,
        "clock_windows":windows,"cpu":cpu,"gpu":gpu,"unique_commits":ids.len(),"overlap_ns":overlap_ns,"conservative_ns":conservative_ns})
}
const M: usize = 1024;
const K: usize = 1024;
const N: usize = 768;
const HEIGHT: usize = 128;

fn input(len: usize, mut seed: u32) -> Vec<i32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % 17) as i32 - 8
        })
        .collect()
}

#[tokio::test]
#[ignore = "requires Apple Silicon with Metal compute pass counters; run in release mode"]
async fn physical_metal_overlap() {
    let coordinator = Coordinator::with_timed_metal(CpuConfig {
        workers: 2,
        ..Default::default()
    })
    .await
    .unwrap();

    let a = Matrix::new(M, K, input(M * K, 17)).unwrap();
    let b = Matrix::new(K, N, input(K * N, 53)).unwrap();
    // Independent scalar i64 dot products over transposed B. This runs before
    // any measured job and never invokes forest-p's kernels.
    let b_values = b.values();
    let bt: Vec<_> = (0..N)
        .flat_map(|j| (0..K).map(move |k| b_values[k * N + j]))
        .collect();
    let mut expected = Vec::with_capacity(M * N);
    for row in a.values().as_chunks::<K>().0 {
        for col in bt.as_chunks::<K>().0 {
            let sum: i64 = row
                .iter()
                .zip(col)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            expected.push(i32::try_from(sum).unwrap());
        }
    }
    let mut runs = Vec::new();
    for index in 0..=3 {
        let mut spec = JobSpec::matmul(format!("overlap-{index}"), a.clone(), b.clone(), HEIGHT);
        spec.implementations.push(METAL_ROWS.into());
        let origin = timing::now_ns();
        let handle = coordinator.submit(spec).await.unwrap();
        let result = tokio::time::timeout(Duration::from_secs(60), handle.wait())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.matrix.shape(), (M, N));
        let mismatches = result
            .matrix
            .values()
            .iter()
            .zip(&expected)
            .filter(|(x, y)| x != y)
            .count();
        assert_eq!(mismatches, 0, "{} full matrix reference", result.job_id);
        assert_eq!(
            (
                result.timeline.as_ref().unwrap().cpu.len(),
                result.timeline.as_ref().unwrap().gpu.len()
            ),
            (4, 4)
        );
        let sample = analyze(&result, origin, HEIGHT);
        if index > 0 {
            runs.push(sample);
        }
    }
    let origin = timing::now_ns();
    let auto = coordinator
        .submit_auto(crate::AutoJob::matmul("auto-overlap", a, b))
        .await
        .unwrap();
    let plan = auto.plan().unwrap();
    assert_eq!(plan.selected.placement, crate::Placement::Mixed);
    let crate::ComputeResult::Matrix(real) = auto.wait().await.unwrap() else {
        panic!("matrix")
    };
    assert_eq!(real.matrix.values(), expected);
    let sample = analyze(&real, origin, plan.selected.block_size);
    assert!(sample["conservative_ns"].as_u64().unwrap() > 0);
    println!(
        "AUTO_OVERLAP {}",
        json!({"adapter":coordinator.metal_adapter(),"shape":[M,K,N],"checked":expected.len(),"height":plan.selected.block_size,"reason":format!("{:?}",plan.reason),"process":crate::schedule_output::process(&auto,&real.commits),"measure":sample})
    );
    let hash = auth::words(&expected)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let record = json!({"adapter":coordinator.metal_adapter().unwrap(),"m":M,"k":K,"n":N,"block_height":HEIGHT,"workers":2,
        "warmup_jobs":1,"reference":"independent i64 dot products","checked_elements_per_job":expected.len(),"mismatches":0,"output_sha256":hash,
        "cpu_guard_ns":timing::CPU_GUARD_NS,"direct_tolerance_ns":timing::DIRECT_TOLERANCE_NS,"fallback_guard_ns":timing::FALLBACK_GUARD_NS,"runs":runs});
    println!("FOREST_P_OVERLAP {record}");
    assert!(
        runs.iter()
            .all(|r| r["conservative_ns"].as_u64().unwrap() > 0),
        "no defensible overlap in one or more measured runs"
    );
}

#[test]
fn overlapping_workers_count_wall_time_once() {
    assert_eq!(union_ns(vec![(4, 8), (2, 6), (11, 12)]), 7);
}
