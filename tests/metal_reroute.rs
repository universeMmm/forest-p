#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "support/schedule.rs"]
mod schedule;
use forest_p::{
    Coordinator, CpuConfig, JobResult, JobSpec, METAL_ROWS, Matrix, SAVINGS_MARGIN_NS,
    ServiceSample, timing,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
    time::Duration,
};

#[path = "metal_reroute/placement.rs"]
mod placement;

#[path = "metal_reroute/sequence.rs"]
mod sequence;

const LEDGER_COLUMNS: &[&str] = &[
    "task",
    "generation",
    "rows",
    "snapshot_ns",
    "grant_ns",
    "planned",
    "issued",
    "reason",
    "ready_source_count",
    "cpu_free",
    "foreign_waiting_macs",
    "macs",
    "cpu_sample",
    "gpu_sample",
    "keep_ns",
    "move_ns",
    "execution_ns",
    "backend_evidence",
    "commit_seq",
    "commit_ns",
    "source_event",
    "block_sha256",
    "evaluated_ns",
    "reserved_ns",
    "target_gpu_waiting",
    "cpu_move_cost",
];
const M: usize = 32768;
const K: usize = 512;
const N: usize = 384;
const H: usize = 48;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pressure {
    Cpu,
    Gpu,
}

struct Experiment {
    source: Pressure,
    workers: usize,
    load_rows: usize,
    load_height: usize,
    schedule_ms: &'static [u64],
    pressure_ms: u64,
}
const GPU: Experiment = Experiment {
    source: Pressure::Gpu,
    workers: 6,
    load_rows: 1024,
    load_height: 128,
    schedule_ms: &[75, 75, 90, 90, 105, 105, 120, 120],
    pressure_ms: 93,
};
const CPU: Experiment = Experiment {
    source: Pressure::Cpu,
    workers: 2,
    load_rows: 3072,
    load_height: 384,
    schedule_ms: &[70, 70, 78, 78, 86, 86, 94, 94],
    pressure_ms: 100,
};
const MS: u64 = 1_000_000;
const WINDOW: u64 = 48 * MS;
const SHARE_BAND: f64 = 0.08;
const REPLAY_TOLERANCE: u64 = 6 * MS;

fn matrices(rows: usize) -> (Matrix, Matrix, Vec<i32>) {
    let a = Matrix::new(
        rows,
        K,
        (0..rows * K)
            .map(|i| ((3 * (i / K) + 5 * (i % K) + 1) % 17) as i32 - 8)
            .collect(),
    )
    .unwrap();
    let b = Matrix::new(
        K,
        N,
        (0..K * N)
            .map(|i| ((7 * (i / N) + 2 * (i % N) + 4) % 17) as i32 - 8)
            .collect(),
    )
    .unwrap();
    // Rows repeat every 17 in this specified input. Verify the repetition before
    // reusing scalar reference dots; compare every returned element separately.
    let mut template = vec![0; 17 * N];
    for (i, out) in template.iter_mut().enumerate() {
        *out = (0..K)
            .map(|k| i64::from(a.values()[i / N * K + k]) * i64::from(b.values()[k * N + i % N]))
            .sum::<i64>()
            .try_into()
            .unwrap();
    }
    for (r, row) in a.values().as_chunks::<K>().0.iter().enumerate() {
        assert_eq!(row, &a.values()[r % 17 * K..(r % 17 + 1) * K]);
    }
    let expected = (0..rows * N).map(|i| template[i % (17 * N)]).collect();
    (a, b, expected)
}

/// Sleep to an absolute deadline on the exact clock used for the ledger.
/// Darwin may interrupt the trap, in which case wait to the original deadline.
fn wait_on_mach_clock(deadline_ns: u64) {
    unsafe extern "C" {
        fn mach_wait_until(deadline: u64) -> i32;
    }
    let (numer, denom) = timing::timebase();
    loop {
        let now = timing::now_ns();
        if now >= deadline_ns {
            break;
        }
        // Darwin can coalesce long waits. Approach the deadline in shorter
        // sleeps and reserve at most the final 200 microseconds for polling.
        let remaining = deadline_ns - now;
        if remaining <= 200_000 {
            std::hint::spin_loop();
            continue;
        }
        let target = if remaining > 10 * MS {
            deadline_ns - 8 * MS
        } else {
            now + (remaining - 200_000).min(MS)
        };
        let ticks = (u128::from(target) * u128::from(denom)).div_ceil(u128::from(numer)) as u64;
        unsafe {
            mach_wait_until(ticks);
        }
    }
}

struct Load {
    source: Pressure,
    rows: usize,
    height: usize,
    scheduled: u64,
    submitted: u64,
    returned: u64,
    result: Arc<JobResult>,
}
fn windows(result: &JobResult) -> Vec<Value> {
    result
        .timeline
        .as_ref()
        .unwrap()
        .windows
        .iter()
        .map(|w| {
            assert_ne!(w.mode, timing::ClockMode::Unavailable, "{:?}", w.reason);
            json!([
                format!("{:?}", w.mode),
                w.endpoint_margin_ns,
                w.anchors
                    .map(|a| json!([a.cpu_ns, a.gpu, a.host_bracket_ns, a.continuous_ns]))
            ])
        })
        .collect()
}

fn cpu_cost(cost: Option<forest_p::CpuMoveCost>) -> Value {
    cost.map(|c| {
        json!({"samples":c.samples,"wait_p25_ns":c.wait_p25_ns, "used_pressure_onset":c.used_pressure_onset,
        "target_wait_ns":c.target_wait_ns,"first_keep_ns":c.first_keep_ns,
        "first_target_wait_ns":c.first_target_wait_ns})
    })
    .into()
}

fn sample(s: Option<ServiceSample>) -> Value {
    s.map(|s| json!([s.task, s.work, s.elapsed_ns])).into()
}

/// Verify the foreground once, including every authorized block from both waves.
fn audit_job(
    result: &JobResult,
    loads: &[Load],
    expected: &[i32],
    clocks: [u64; 3],
    workers: usize,
) -> Value {
    let [epoch, started, returned] = clocks;
    let rows = expected.len() / N;
    assert_eq!(result.matrix.shape(), (rows, N));
    assert_eq!(result.matrix.values(), expected);
    for (index, commit) in result.commits.iter().enumerate() {
        assert_eq!(commit.sequence, index + 1);
    }
    let t = result.timeline.as_ref().unwrap();
    let n = rows.div_ceil(H);
    assert_eq!(
        (
            t.decisions.len(),
            t.cpu.len() + t.gpu.len(),
            result.commits.len()
        ),
        (n, n, n)
    );
    let mut stress_cpu = Vec::new();
    let mut stress_gpu = Vec::new();
    let mut load_log = Vec::new();
    for l in loads {
        assert!(
            l.submitted.abs_diff(l.scheduled) <= REPLAY_TOLERANCE,
            "{} load replay jitter {} ns at offset {} ns",
            l.result.job_id,
            l.submitted.abs_diff(l.scheduled),
            l.scheduled - epoch
        );
        let cpu_load = l.source == Pressure::Cpu;
        let r = &l.result;
        let lt = r.timeline.as_ref().unwrap();
        assert_eq!(r.matrix.shape(), (l.rows, N));
        assert_eq!(r.matrix.values(), &expected[..l.rows * N]);
        let count = l.rows / l.height;
        assert_eq!(r.commits.len(), count);
        let spans: Vec<_> = if cpu_load {
            assert!(lt.gpu.is_empty());
            assert_eq!((lt.cpu.len(), lt.cpu_queue.len()), (count, count));
            lt.cpu
                .iter()
                .map(|c| {
                    let q = lt.cpu_queue.iter().find(|q| q.task == c.task).unwrap();
                    let iv = c.interval_ns;
                    assert!(
                        l.submitted <= q.interval_ns[0]
                            && q.interval_ns[1] <= iv[0]
                            && iv[1] <= l.returned
                    );
                    stress_cpu.push(c);
                    json!([
                        c.task,
                        q.work,
                        q.interval_ns,
                        iv,
                        c.worker,
                        c.thread_cpu_ns,
                        c.outer_wall_ns
                    ])
                })
                .collect()
        } else {
            assert!(lt.cpu.is_empty());
            assert_eq!((lt.gpu.len(), lt.queue.len()), (count, count));
            lt.gpu
                .iter()
                .map(|g| {
                    let iv = g.interval_ns.unwrap();
                    let w = lt.windows[g.window].endpoint_margin_ns;
                    stress_gpu.push((iv, w));
                    let q = lt.queue.iter().find(|q| q.task == g.task).unwrap();
                    assert!(
                        l.submitted <= q.interval_ns[0]
                            && q.interval_ns[1] <= iv[0] + w
                            && iv[1] <= l.returned + w
                    );
                    json!([g.task, q.work, q.interval_ns, iv, g.raw_gpu, g.window])
                })
                .collect()
        };
        load_log.push(json!({"source":format!("{:?}",l.source),"rows":l.rows,"height":l.height,"job":r.job_id,"scheduled_ns":l.scheduled,"submitted_ns":l.submitted,"wait_return_ns":l.returned,"passes":spans,"clock_windows":windows(r)}));
    }
    let mut moved = Vec::new();
    let mut seen = HashSet::new();
    let mut records = Vec::new();
    let mut previous_trial_commit = 0;
    let mut witnesses = Vec::new();

    let mut fg_overlap = 0;
    let mut last_point = 0;
    let conservative = |c: &timing::CpuSpan, iv: [u64; 2], margin: u64| {
        let off = c.outer_wall_ns.saturating_sub(c.thread_cpu_ns.unwrap()) + timing::CPU_GUARD_NS;
        iv[1]
            .saturating_sub(margin)
            .min(c.interval_ns[1])
            .saturating_sub((iv[0] + margin).max(c.interval_ns[0]))
            .saturating_sub(off)
    };
    for g in &t.gpu {
        let iv = g.interval_ns.unwrap();
        let margin = t.windows[g.window].endpoint_margin_ns;
        assert!(iv[0] >= last_point);
        last_point = iv[1];
        fg_overlap += t
            .cpu
            .iter()
            .map(|c| conservative(c, iv, margin))
            .max()
            .unwrap();
    }
    assert!(fg_overlap > 0, "no confirmed foreground CPU/Metal overlap");
    for (i, d) in t.decisions.iter().enumerate() {
        assert_eq!((d.task, d.generation), (i, 1));
        assert!(seen.insert(i));
        assert_eq!(d.rows, i * H..((i + 1) * H).min(rows));
        assert_eq!(d.planned, if i % 2 == 0 { "cpu0" } else { "gpu0" });
        assert!(d.snapshot_ns <= d.at_ns);
        let commit = result.commits.iter().find(|c| c.task == i).unwrap();
        assert_eq!(
            (commit.executor, commit.generation, &commit.rows),
            (d.issued, d.generation, &d.rows)
        );
        let block_digest = Sha256::digest(bytemuck::cast_slice(
            &expected[d.rows.start * N..d.rows.end * N],
        ));
        assert_eq!(commit.output_sha256[..], block_digest[..]);
        let (iv, trace, margin) = if d.issued == "cpu0" {
            let c = t
                .cpu
                .iter()
                .find(|c| c.task == i && c.generation == d.generation)
                .unwrap();
            (
                c.interval_ns,
                json!([c.worker, c.thread_cpu_ns, c.outer_wall_ns]),
                0,
            )
        } else {
            let g = t
                .gpu
                .iter()
                .find(|g| g.task == i && g.generation == d.generation)
                .unwrap();
            (
                g.interval_ns.unwrap(),
                json!([g.raw_gpu, g.window, g.host_bracket_ns]),
                t.windows[g.window].endpoint_margin_ns,
            )
        };
        assert!(
            d.at_ns <= iv[0] + margin
                && iv[0] < iv[1]
                && iv[1] <= commit.committed_ns + margin
                && commit.committed_ns <= returned
        );
        let waits: BTreeMap<_, _> = d
            .waiting
            .iter()
            .map(|(job, w)| (job.as_ref(), *w))
            .collect();
        if d.issued != d.planned {
            let cpu_load = d.planned == "cpu0";
            assert_eq!(
                (d.planned, d.issued, d.reason),
                if cpu_load {
                    ("cpu0", "gpu0", "cpu_backlog_gpu_faster")
                } else {
                    ("gpu0", "cpu0", "gpu_backlog_cpu_faster")
                }
            );
            assert_eq!(d.ready_source_count, (n - i).div_ceil(2));
            assert!(d.ready_source_count >= 10 && !waits.is_empty());
            assert!(if cpu_load {
                d.cpu_free == 0
            } else {
                d.cpu_free > workers / 2
            });
            let reserved = d.reserved_ns.unwrap();
            assert!(d.evaluated_ns <= reserved && reserved <= d.at_ns);
            if cpu_load {
                assert!(!d.target_gpu_waiting);
                assert!(reserved <= d.snapshot_ns && !t.cpu.iter().any(|c| c.task == i));
            }
            let queued = waits.values().sum::<u64>();
            let (source, target, queue_per_slot) = if cpu_load {
                (
                    d.cpu_sample.unwrap(),
                    d.gpu_sample.unwrap(),
                    queued.div_ceil(workers as u64),
                )
            } else {
                (d.gpu_sample.unwrap(), d.cpu_sample.unwrap(), queued)
            };
            let predict = |s: ServiceSample, macs: u64| {
                (u128::from(s.elapsed_ns) * u128::from(macs)).div_ceil(u128::from(s.work)) as u64
            };
            if let Some(cost) = d.cpu_move_cost {
                assert!(cpu_load && cost.samples >= 3);
                let estimate = predict(source, queue_per_slot).min(cost.wait_p25_ns.unwrap());
                assert_eq!(
                    d.keep_ns,
                    Some((predict(source, d.work) + estimate).min(cost.first_keep_ns.unwrap()))
                );
                let [start, end] = d.permit_select_ns.unwrap();
                assert_eq!(cost.target_wait_ns, end - start);
                assert_eq!(
                    d.move_ns,
                    Some(predict(target, d.work) + cost.target_wait_ns)
                );
            } else {
                assert_eq!(d.keep_ns, Some(predict(source, d.work + queue_per_slot)));
                assert_eq!(d.move_ns, Some(predict(target, d.work)));
            }
            assert!(d.keep_ns.unwrap() > d.move_ns.unwrap() + SAVINGS_MARGIN_NS);
            assert!(
                waits.values().sum::<u64>() * 4
                    > d.work * 3 * if cpu_load { workers as u64 } else { 1 }
            );
            assert!(d.at_ns >= previous_trial_commit);
            previous_trial_commit = commit.committed_ns;
            // Match demand to the independent producer jobs and their actual executor queue residence.
            for (id, work) in &waits {
                let l = loads.iter().find(|l| l.result.job_id == *id).unwrap();
                assert_eq!(l.source == Pressure::Cpu, cpu_load);
                assert!(l.submitted <= d.snapshot_ns);
                let log = l.result.timeline.as_ref().unwrap();
                let queue = if cpu_load { &log.cpu_queue } else { &log.queue };
                assert!(queue.iter().any(|q| q.work == *work
                    && q.interval_ns[0] <= d.snapshot_ns
                    && d.snapshot_ns <= q.interval_ns[1]));
            }
            for l in loads {
                let t = l.result.timeline.as_ref().unwrap();
                let log = if cpu_load { &t.cpu_queue } else { &t.queue };
                for q in log.iter().filter(|q| {
                    q.interval_ns[0] < d.snapshot_ns && d.snapshot_ns < q.interval_ns[1]
                }) {
                    assert_eq!(waits.get(l.result.job_id.as_str()), Some(&q.work));
                }
            }
            let (moved_load_overlap, moved_fg_overlap);
            if cpu_load {
                let g = t.gpu.iter().find(|g| g.task == i).unwrap();
                let iv = g.interval_ns.unwrap();
                let margin = t.windows[g.window].endpoint_margin_ns;
                moved_load_overlap = stress_cpu
                    .iter()
                    .map(|c| conservative(c, iv, margin))
                    .max()
                    .unwrap();
                moved_fg_overlap = t
                    .cpu
                    .iter()
                    .map(|c| conservative(c, iv, margin))
                    .max()
                    .unwrap();
            } else {
                let c = t.cpu.iter().find(|c| c.task == i).unwrap();
                // Keep the strongest single witness, so simultaneous workers never double count.
                moved_load_overlap = stress_gpu
                    .iter()
                    .map(|(iv, m)| conservative(c, *iv, *m))
                    .max()
                    .unwrap();
                moved_fg_overlap = t
                    .gpu
                    .iter()
                    .map(|g| {
                        conservative(
                            c,
                            g.interval_ns.unwrap(),
                            t.windows[g.window].endpoint_margin_ns,
                        )
                    })
                    .max()
                    .unwrap();
            }
            witnesses.push(json!([i, moved_load_overlap, moved_fg_overlap]));
            moved.push(i);
        }
        records.push(json!([
            i,
            d.generation,
            [d.rows.start, d.rows.end],
            d.snapshot_ns,
            d.at_ns,
            d.planned,
            d.issued,
            d.reason,
            d.ready_source_count,
            d.cpu_free,
            waits,
            d.work,
            sample(d.cpu_sample),
            sample(d.gpu_sample),
            d.keep_ns,
            d.move_ns,
            iv,
            trace,
            commit.sequence,
            commit.committed_ns,
            commit.source_event,
            format!("{block_digest:x}"),
            d.evaluated_ns,
            d.reserved_ns,
            d.target_gpu_waiting,
            cpu_cost(d.cpu_move_cost)
        ]));
    }
    json!({"job":result.job_id,"submit_ns":started,"epoch_ns":epoch,"return_ns":returned,"elapsed_ns":returned-started,
        "clock_windows":windows(result),"load_log":load_log,"ledger":records,"moved":moved,"witnesses":witnesses,
        "commits":seen.len(),"checked_elements":expected.len(),"mismatches":0,"foreground_conservative_overlap_ns":fg_overlap})
}

/// Emit the evidence before evaluating the response threshold, including failed runs.
fn emit_cpu_window(
    result: &JobResult,
    record: &Value,
    starts: [u64; 3],
    shares: &[f64],
    mode: &str,
) {
    let trace = result.timeline.as_ref().unwrap();
    let grants: Vec<_> = trace
        .decisions
        .iter()
        .filter(|d| (starts[1]..starts[1] + WINDOW).contains(&d.at_ns))
        .map(|d| {
            let history: Vec<_> = trace
                .cpu_queue
                .iter()
                .rev()
                .filter(|q| q.interval_ns[1] <= d.snapshot_ns)
                .take(8)
                .map(|q| json!([q.task, q.work, q.interval_ns, q.foreign_waiting_at_entry]))
                .collect();
            json!({"ledger":record["ledger"][d.task], "recent_cpu_fifo":history,
            "permit_select_ns":d.permit_select_ns})
        })
        .collect();
    let evidence = json!({"job":result.job_id,"mode":mode,"epoch_ns":record["epoch_ns"],
        "starts_ns":starts,"width_ns":WINDOW,"threshold":SHARE_BAND,"shares":shares,
        "margin_ns":SAVINGS_MARGIN_NS,"workers":CPU.workers,"columns":LEDGER_COLUMNS,
        "grants":grants, "loads":record["load_log"],"mismatches":record["mismatches"],
        "commits":record["commits"],"checked_elements":record["checked_elements"]});
    println!("FOREST_P_SHORT {evidence}");
}

fn checked_run(
    result: &JobResult,
    loads: &[Load],
    expected: &[i32],
    clocks: [u64; 3],
    exp: &Experiment,
    mode: &str,
) -> Value {
    let [epoch, _, returned] = clocks;
    let t = result.timeline.as_ref().unwrap();
    let cpu_load = exp.source == Pressure::Cpu;
    let mut record = audit_job(result, loads, expected, clocks, exp.workers);
    let moved = record["moved"].as_array().unwrap();
    let max_witness = |column: usize| {
        record["witnesses"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w[column].as_u64().unwrap())
            .max()
            .unwrap_or(0)
    };
    let moved_load_overlap = max_witness(1);
    let moved_fg_overlap = max_witness(2);
    let release = loads
        .iter()
        .map(|l| l.returned)
        .max()
        .unwrap_or(epoch + 100 * MS);
    let starts = [
        epoch + 10 * MS,
        epoch + exp.pressure_ms * MS,
        release + 2 * MS,
    ];
    let mut shares = Vec::new();
    for start in starts {
        assert!(
            start + WINDOW < returned,
            "foreground ended before observation window"
        );
        let mut rows = [0usize; 2];
        let mut count = 0;
        for d in &t.decisions {
            if (start..start + WINDOW).contains(&d.at_ns) {
                rows[usize::from(d.issued == "gpu0")] += d.rows.len();
                count += 1;
            }
        }
        assert!(count >= 4, "insufficient new grants in window: {count}");
        shares.push(rows[1] as f64 / (rows[0] + rows[1]) as f64);
    }
    if cpu_load {
        emit_cpu_window(result, &record, starts, &shares, mode);
    }
    let sign = if cpu_load { -1.0 } else { 1.0 };
    let spread = [
        sign * (shares[0] - shares[1]),
        sign * (shares[2] - shares[1]),
    ];
    eprintln!(
        "{mode}: {} moves; GPU shares {shares:.3?}; load drained {:.1} ms; foreground {:.1} ms",
        moved.len(),
        (release - epoch) as f64 / 1e6,
        (returned - epoch) as f64 / 1e6
    );
    if mode == "adaptive_loaded" {
        assert!(!moved.is_empty());
        assert!(
            moved_load_overlap.max(moved_fg_overlap) > 0,
            "rerouted row block has no conservative cross-device execution witness"
        );
        if cpu_load {
            assert!(moved_load_overlap > 0);
        }
        assert!(loads.iter().any(|l| {
            let tr = l.result.timeline.as_ref().unwrap();
            let active = |iv: [u64; 2]| iv[1] > starts[1] && iv[0] < starts[1] + WINDOW;
            if cpu_load {
                tr.cpu.iter().any(|c| active(c.interval_ns))
            } else {
                tr.gpu.iter().any(|g| active(g.interval_ns.unwrap()))
            }
        }));
        assert!(
            spread.iter().all(|x| *x > SHARE_BAND),
            "load and recovery changes {spread:?}"
        );
        assert!(
            t.decisions
                .iter()
                .any(|d| d.issued == if cpu_load { "cpu0" } else { "gpu0" }
                    && d.planned == d.issued
                    && d.at_ns >= release)
        );
    } else {
        assert!(moved.is_empty());
        if mode == "adaptive_quiet" {
            assert!(spread.iter().all(|x| x.abs() <= SHARE_BAND));
        }
    }
    record["mode"] = json!(mode);
    record["window_starts_ns"] = json!(starts);
    record["gpu_shares"] = json!(shares);
    record["moved_external_witness_ns"] = json!(moved_load_overlap);
    record["moved_foreground_witness_ns"] = json!(moved_fg_overlap);
    record
}

struct Observed {
    auto: Option<(forest_p::PlanDecision, Vec<forest_p::Reroute>)>,
    result: Arc<JobResult>,
    loads: Vec<Load>,
    clocks: [u64; 3],
    admitted: u64,
    adapter: String,
}

async fn run_job(
    workers: usize,
    mode: &str,
    job_id: String,
    a: &Matrix,
    b: &Matrix,
    waves: &[(&Experiment, &str)],
) -> Observed {
    let config = CpuConfig {
        workers,
        max_output_bytes: CpuConfig::default()
            .max_output_bytes
            .max(a.shape().0 * b.shape().1 * size_of::<i32>()),
        ..Default::default()
    };
    let coord = match mode {
        "auto_loaded" | "paired_auto" | "paired_cpu" | "paired_gpu" => {
            Coordinator::with_timed_metal(config).await
        }
        "adaptive_loaded" | "adaptive_quiet" => Coordinator::with_adaptive_metal(config).await,
        _ => panic!("unknown policy {mode}"),
    }
    .unwrap();
    let adapter = coord.metal_adapter().unwrap().to_owned();
    let inputs: Vec<_> = waves
        .iter()
        .map(|(exp, _)| {
            Matrix::new(exp.load_rows, K, a.values()[..exp.load_rows * K].to_vec()).unwrap()
        })
        .collect();
    let paired = mode.starts_with("paired_");
    let mut spec = JobSpec::matmul(&job_id, a.clone(), b.clone(), if paired { 192 } else { H });
    match mode {
        "paired_cpu" => {}
        "paired_gpu" => spec.implementations = vec![METAL_ROWS.into()],
        _ => spec.implementations.push(METAL_ROWS.into()),
    }
    let mut armed = Vec::new();
    let mut background = Vec::new();
    for ((exp, prefix), load_a) in waves.iter().zip(inputs) {
        if mode == "adaptive_quiet" {
            continue;
        }
        let (source, rows, height) = (exp.source, exp.load_rows, exp.load_height);
        for (id, offset) in exp.schedule_ms.iter().copied().enumerate() {
            let coord = coord.clone();
            let (go, epoch_rx) = std::sync::mpsc::channel::<u64>();
            let (ready, ready_rx) = tokio::sync::oneshot::channel();
            armed.push((go, ready_rx));
            let mut spec = JobSpec::matmul(
                format!("{prefix}-{id}"),
                load_a.clone(),
                b.clone(),
                exp.load_height,
            );
            if exp.source == Pressure::Gpu {
                spec.implementations = vec![METAL_ROWS.into()];
            }
            let rt = tokio::runtime::Handle::current();
            background.push(std::thread::spawn(move || {
                // Give only the independent release timer interactive scheduling priority.
                // Rayon and Metal perform the actual work on their shared executors.
                let set_qos =
                    |class| assert_eq!(unsafe { libc::pthread_set_qos_class_self_np(class, 0) }, 0);
                set_qos(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE);
                ready.send(()).unwrap();
                let scheduled = epoch_rx.recv().unwrap() + offset * MS;
                wait_on_mach_clock(scheduled);
                let submitted = timing::now_ns();
                let handle = rt.block_on(coord.submit(spec)).unwrap();
                set_qos(libc::qos_class_t::QOS_CLASS_DEFAULT);
                let result = rt.block_on(handle.wait()).unwrap();
                Load {
                    source,
                    rows,
                    height,
                    scheduled,
                    submitted,
                    returned: timing::now_ns(),
                    result,
                }
            }));
        }
    }
    let mut starters = Vec::with_capacity(armed.len());
    for (go, ready) in armed {
        ready.await.unwrap();
        starters.push(go)
    }
    let auto = forest_p::AutoJob::matmul(job_id.clone(), a.clone(), b.clone());
    let started = timing::now_ns();
    let handle = if matches!(mode, "auto_loaded" | "paired_auto") {
        coord.submit_auto(auto).await.unwrap()
    } else {
        coord.submit_compute(spec).await.unwrap()
    };
    let admitted = timing::now_ns();
    let epoch = admitted;
    for go in starters {
        go.send(epoch).unwrap();
    }
    let forest_p::ComputeResult::Matrix(result) = handle.wait().await.unwrap() else {
        panic!("matrix")
    };
    let returned = timing::now_ns();
    let mut loads = Vec::new();
    for job in background {
        loads.push(
            tokio::task::spawn_blocking(move || job.join().unwrap())
                .await
                .unwrap(),
        );
    }
    assert_eq!(result.job_id, job_id);
    if handle.plan().is_some() {
        println!(
            "SCHEDULE_PROCESS {}",
            schedule::process(&handle, &result.commits)
        );
    }
    Observed {
        auto: handle.plan().map(|p| (p.clone(), handle.reroutes())),
        result,
        loads,
        clocks: [epoch, started, returned],
        admitted,
        adapter,
    }
}

async fn scenario(
    exp: &Experiment,
    mode: &str,
    round: usize,
    a: &Matrix,
    b: &Matrix,
    expected: &[i32],
) -> Value {
    let observed = run_job(
        exp.workers,
        mode,
        format!("fg-{round}-{mode}"),
        a,
        b,
        &[(exp, "load")],
    )
    .await;
    let mut record = checked_run(
        &observed.result,
        &observed.loads,
        expected,
        observed.clocks,
        exp,
        mode,
    );
    if exp.source == Pressure::Gpu {
        record["moved_cpu_external_gpu_witness_ns"] = record["moved_external_witness_ns"].clone();
        record["moved_cpu_foreground_gpu_witness_ns"] =
            record["moved_foreground_witness_ns"].clone();
    }
    record["adapter"] = json!(observed.adapter);
    record
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires an Apple Silicon GPU; run in release mode"]
async fn physical_gpu_pressure() {
    run_experiment(&GPU).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires an Apple Silicon GPU; run in release mode"]
async fn physical_cpu_pressure() {
    run_experiment(&CPU).await;
}

async fn run_experiment(exp: &Experiment) {
    let (a, b, expected) = matrices(M);
    let hash = format!("{:x}", Sha256::digest(bytemuck::cast_slice(&expected)));
    let modes = ["adaptive_quiet", "adaptive_loaded"];
    let mut runs = Vec::new();
    for round in 0..5 {
        for j in 0..modes.len() {
            let mode = modes[(round + j) % modes.len()];
            runs.push(
                tokio::time::timeout(
                    Duration::from_secs(30),
                    scenario(exp, mode, round, &a, &b, &expected),
                )
                .await
                .unwrap(),
            );
        }
    }
    for pair in runs.as_chunks::<2>().0 {
        let quiet = pair.iter().find(|r| r["mode"] == "adaptive_quiet").unwrap();
        let loaded = pair
            .iter()
            .find(|r| r["mode"] == "adaptive_loaded")
            .unwrap();
        let delta =
            loaded["gpu_shares"][1].as_f64().unwrap() - quiet["gpu_shares"][1].as_f64().unwrap();
        assert!(
            if exp.source == Pressure::Cpu {
                delta
            } else {
                -delta
            } > SHARE_BAND
        );
    }
    let record = json!({"pressure":format!("{:?}",exp.source),"pressure_window_offset_ms":exp.pressure_ms,"adapter":runs[0]["adapter"],"shape":[M,K,N],"height":H,"workers":exp.workers,"load_rows":exp.load_rows,"load_height":exp.load_height,"load_offsets_ms":exp.schedule_ms,"replay_tolerance_ns":REPLAY_TOLERANCE,"window_ns":WINDOW,"share_band":SHARE_BAND,"savings_margin_ns":SAVINGS_MARGIN_NS,"output_sha256":hash,
        "ledger_columns":LEDGER_COLUMNS,
        "service_sample_columns":["task","macs","elapsed_ns"],"load_pass_columns":if exp.source==Pressure::Cpu {vec!["task","macs","queue_ns","execution_ns","worker","thread_cpu_ns","outer_wall_ns"]} else {vec!["task","macs","queue_ns","execution_ns","raw_gpu","clock_window"]},"clock_window_columns":["mode","margin_ns","anchors(cpu_ns,gpu,host_bracket,continuous_ns)"],"runs":runs});
    println!("FOREST_P_REROUTE {record}");
}
