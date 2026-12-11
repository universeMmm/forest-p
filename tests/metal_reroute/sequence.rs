//! One foreground grant stream across two open-loop load pulses on one M5.
use super::*;
use forest_p::DispatchDecision;

const ROWS: usize = 98_304;
const WORKERS: usize = 6;
const WIDTH: u64 = 96 * MS;
const CPU_WAVE: Experiment = Experiment {
    source: Pressure::Cpu,
    workers: WORKERS,
    load_rows: 6144,
    load_height: 192,
    schedule_ms: &[130, 130, 136, 136, 142, 142, 148, 148, 154, 154, 160, 160],
    pressure_ms: 252,
};
const GPU_WAVE: Experiment = Experiment {
    source: Pressure::Gpu,
    workers: WORKERS,
    load_rows: 3072,
    load_height: 128,
    schedule_ms: &[650, 650, 665, 665, 680, 680, 695, 695],
    pressure_ms: 712,
};

#[derive(Clone, Copy, Debug)]
struct Pulse {
    start: u64,
    end: u64,
}

fn pulse(loads: &[Load], pressure: Pressure) -> Option<Pulse> {
    let selected = || loads.iter().filter(|l| l.source == pressure);
    Some(Pulse {
        start: selected().map(|l| l.submitted).min()?,
        end: selected().map(|l| l.returned).max()?,
    })
}

fn direction(planned: &str, issued: &str) -> i8 {
    match (planned, issued) {
        ("cpu0", "gpu0") => 1,
        ("gpu0", "cpu0") => -1,
        ("cpu0", "cpu0") | ("gpu0", "gpu0") => 0,
        _ => panic!("unknown routing decision {planned} -> {issued}"),
    }
}

/// Unchanged assignments don't reset the last correction. A +, hold, -
/// sequence counts as a reversal even if many initial-plan grants intervene.
#[derive(Default)]
struct Corrections {
    last: i8,
    to_gpu: usize,
    to_cpu: usize,
    flips: usize,
}
impl Corrections {
    fn observe(&mut self, correction: i8) {
        if correction == 0 {
            return;
        }
        self.flips += usize::from(self.last != 0 && self.last != correction);
        self.last = correction;
        self.to_gpu += usize::from(correction == 1);
        self.to_cpu += usize::from(correction == -1);
    }
}

fn queued_ns(loads: &[Load], source: Pressure, start: u64, end: u64) -> u64 {
    let mut waits = Vec::new();
    for l in loads.iter().filter(|l| l.source == source) {
        let t = l.result.timeline.as_ref().unwrap();
        let log = if source == Pressure::Cpu {
            &t.cpu_queue
        } else {
            &t.queue
        };
        for q in log {
            let left = q.interval_ns[0].max(start);
            let right = q.interval_ns[1].min(end);
            if left < right {
                waits.push((left, right));
            }
        }
    }
    waits.sort_unstable();
    let (mut total, mut covered) = (0, start);
    for (left, right) in waits {
        total += right.saturating_sub(left.max(covered));
        covered = covered.max(right);
    }
    total
}

fn inspect_window(
    decisions: &[DispatchDecision],
    loads: &[Load],
    start: u64,
    phase: Option<Pressure>,
    mode: &str,
) -> Value {
    let end = start + WIDTH;
    assert!(
        end <= decisions.last().unwrap().at_ns,
        "foreground ran out of unissued rows"
    );
    let mut corrections = Corrections::default();
    let mut halves = Vec::new();
    let (mut total, mut gpu) = (0, 0);
    for left in [start, start + WIDTH / 2] {
        let right = left + WIDTH / 2;
        let queue = [
            queued_ns(loads, Pressure::Cpu, left, right),
            queued_ns(loads, Pressure::Gpu, left, right),
        ];
        let mut half = Corrections::default();
        let (mut count, mut rows, mut gpu_rows, mut planned_gpu_rows) = (0, 0, 0, 0);
        for d in decisions
            .iter()
            .filter(|d| (left..right).contains(&d.at_ns))
        {
            let dir = direction(d.planned, d.issued);
            half.observe(dir);
            corrections.observe(dir);
            count += 1;
            rows += d.rows.len();
            gpu_rows += usize::from(d.issued == "gpu0") * d.rows.len();
            planned_gpu_rows += usize::from(d.planned == "gpu0") * d.rows.len();
        }
        assert!(
            count >= 4,
            "insufficient grants in [{left}, {right}): {count}"
        );
        if mode != "adaptive_quiet"
            && let Some(s) = phase
        {
            let index = usize::from(s == Pressure::Gpu);
            assert!(
                queue[index] * 10 >= (right - left) * 9 && queue[1 - index] == 0,
                "unconfirmed stable {s:?} pressure: {queue:?} over {} ns",
                right - left
            );
        } else {
            assert_eq!(queue, [0, 0]);
        }
        if mode == "adaptive_loaded"
            && let Some(source) = phase
        {
            match source {
                Pressure::Cpu => assert!(
                    half.to_gpu > 0 && half.to_cpu == 0,
                    "missing or opposite CPU-pressure correction"
                ),
                Pressure::Gpu => assert!(
                    half.to_cpu > 0 && half.to_gpu == 0,
                    "missing or opposite GPU-pressure correction"
                ),
            }
        } else {
            assert_eq!(half.to_cpu + half.to_gpu, 0);
        }
        total += rows;
        gpu += gpu_rows;
        halves.push(json!({"start_ns":left,"end_ns":right,"grants":count,"rows":rows,"planned_gpu_rows":planned_gpu_rows,
            "gpu_rows":gpu_rows,"to_gpu":half.to_gpu,"to_cpu":half.to_cpu,"queue_union_ns":queue}));
    }
    assert_eq!(corrections.flips, 0);
    json!({"start_ns":start,"end_ns":end,"halves":halves,"to_gpu":corrections.to_gpu,"to_cpu":corrections.to_cpu,
        "flips":corrections.flips,"gpu_share":gpu as f64/total as f64})
}

fn check_sequence(o: &Observed, expected: &[i32], mode: &str) -> Value {
    let [epoch, _, _] = o.clocks;
    let t = o.result.timeline.as_ref().unwrap();
    let mut r = audit_job(&o.result, &o.loads, expected, o.clocks, WORKERS);
    let cpu = pulse(&o.loads, Pressure::Cpu);
    let gpu = pulse(&o.loads, Pressure::Gpu);
    let active = mode != "adaptive_quiet";
    assert_eq!(cpu.is_some() && gpu.is_some(), active);
    let starts = [
        epoch + 10 * MS,
        epoch + CPU_WAVE.pressure_ms * MS,
        cpu.map_or(epoch + 440 * MS, |p| p.end + 2 * MS),
        epoch + GPU_WAVE.pressure_ms * MS,
        gpu.map_or(epoch + 825 * MS, |p| p.end + 2 * MS),
    ];
    assert!(
        starts.windows(2).all(|w| w[0] + WIDTH <= w[1]),
        "measurement windows overlap: {starts:?}"
    );
    if let (Some(c), Some(g)) = (cpu, gpu) {
        assert!(starts[0] + WIDTH <= c.start && starts[1] + WIDTH <= c.end);
        assert!(
            starts[2] + WIDTH <= g.start && starts[3] + WIDTH <= g.end,
            "CPU release, GPU arrival and recovery are not separated"
        );
        for (s, at) in [(Pressure::Cpu, starts[1]), (Pressure::Gpu, starts[3])] {
            assert!(
                o.loads
                    .iter()
                    .filter(|l| l.source == s)
                    .all(|l| l.submitted <= at),
                "load still being submitted"
            );
        }
    }
    let phases = [None, Some(Pressure::Cpu), None, Some(Pressure::Gpu), None];
    let windows: Vec<_> = starts
        .iter()
        .zip(phases)
        .map(|(&start, p)| inspect_window(&t.decisions, &o.loads, start, p, mode))
        .collect();
    let shares: Vec<_> = windows
        .iter()
        .map(|w| w["gpu_share"].as_f64().unwrap())
        .collect();
    for i in [0, 2, 4] {
        assert!((shares[i] - 0.5).abs() <= SHARE_BAND);
    }
    if mode == "adaptive_loaded" {
        for change in [
            shares[1] - shares[0],
            shares[1] - shares[2],
            shares[2] - shares[3],
            shares[4] - shares[3],
        ] {
            assert!(
                change > SHARE_BAND,
                "shares did not respond and recover: {shares:?}"
            );
        }
    }
    let mut all = Corrections::default();
    let mut events = Vec::new();
    let mut evidence = [0; 2];
    for d in &t.decisions {
        let dir = direction(d.planned, d.issued);
        if dir == 0 {
            continue;
        }
        assert_eq!(mode, "adaptive_loaded");
        let p = if dir == 1 { cpu.unwrap() } else { gpu.unwrap() };
        assert!(
            p.start <= d.evaluated_ns && d.at_ns < p.end,
            "out-of-phase T{}",
            d.task
        );
        all.observe(dir);
        let witness = r["witnesses"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w[0] == d.task)
            .unwrap();
        let (external, foreground) = (witness[1].as_u64().unwrap(), witness[2].as_u64().unwrap());
        evidence[usize::from(dir < 0)] = evidence[usize::from(dir < 0)].max(if dir == 1 {
            external
        } else {
            external.max(foreground)
        });
        events.push(json!({"task":d.task,"generation":d.generation,"rows":[d.rows.start,d.rows.end],"direction":dir,
            "grant_ns":d.at_ns,"relative_ns":d.at_ns-epoch,"ledger_index":d.task}));
    }
    if mode == "adaptive_loaded" {
        assert_eq!(
            all.flips, 1,
            "only the change in external pressure should reverse corrections"
        );
        assert!(
            evidence.iter().all(|v| *v > 0),
            "missing physical overlap for a correction direction"
        );
    } else {
        assert_eq!(all.to_gpu + all.to_cpu, 0);
    }
    eprintln!(
        "{mode}: CPU->GPU {}, GPU->CPU {}, cross-pulse flips {}, shares {shares:.3?}",
        all.to_gpu, all.to_cpu, all.flips
    );
    r["mode"] = json!(mode);
    r["adapter"] = json!(o.adapter);
    r["phase_windows"] = json!(windows);
    r["corrections"] = json!(events);
    r["sequence_flips"] = json!(all.flips);
    r["witness_ns"] = json!(evidence);
    r["load_bounds_ns"] = json!([cpu.map(|p| [p.start, p.end]), gpu.map(|p| [p.start, p.end])]);
    r
}

#[test]
fn planned_alternation_does_not_mask_or_create_reversals() {
    let mut c = Corrections::default();
    for (planned, issued) in [
        ("cpu0", "cpu0"),
        ("gpu0", "gpu0"),
        ("cpu0", "gpu0"),
        ("gpu0", "gpu0"),
        ("cpu0", "gpu0"),
    ] {
        c.observe(direction(planned, issued));
    }
    assert_eq!((c.flips, c.to_gpu, c.to_cpu), (0, 2, 0));
    for (planned, issued) in [("gpu0", "cpu0"), ("cpu0", "cpu0"), ("cpu0", "gpu0")] {
        c.observe(direction(planned, issued));
    }
    assert_eq!((c.flips, c.to_gpu, c.to_cpu), (2, 3, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires Apple Silicon with real Rayon and Metal execution timestamps"]
async fn physical_bidirectional_recovery() {
    let (a, b, expected) = matrices(ROWS);
    let modes = ["adaptive_quiet", "adaptive_loaded"];
    let waves = [(&CPU_WAVE, "cpu-load"), (&GPU_WAVE, "gpu-load")];
    let mut runs = Vec::new();
    let mut exclusions = Vec::new();
    // Invalidate a full three-arm comparison exclusively on the independent
    // injector's timestamps. Numerical and routing assertions always fail at once.
    for round in 0..5 {
        let mut accepted = false;
        for attempt in 1..=3 {
            let mut group = Vec::new();
            for i in 0..modes.len() {
                let mode = modes[(round + i) % modes.len()];
                let job = format!("sequence-{round}-{attempt}-{mode}");
                let observed = tokio::time::timeout(
                    Duration::from_secs(60),
                    run_job(WORKERS, mode, job, &a, &b, &waves),
                )
                .await
                .unwrap();
                assert_eq!(observed.result.matrix.values(), expected);
                let invalid:Vec<_>=observed.loads.iter().filter(|l|l.submitted.abs_diff(l.scheduled)>REPLAY_TOLERANCE)
                    .map(|l|json!({"load":l.result.job_id,"scheduled_ns":l.scheduled,"submitted_ns":l.submitted,"jitter_ns":l.submitted.abs_diff(l.scheduled)})).collect();
                if !invalid.is_empty() {
                    let record = json!({"round":round,"attempt":attempt,"mode":mode,"invalid_loads":invalid});
                    eprintln!("REPLAY_EXCLUSION {record}");
                    exclusions.push(record);
                    break;
                }
                group.push(check_sequence(&observed, &expected, mode));
            }
            if group.len() == modes.len() {
                runs.extend(group);
                accepted = true;
                break;
            }
        }
        assert!(
            accepted,
            "three timing-invalid attempts in group {round}: {exclusions:?}"
        );
    }
    for pair in runs.as_chunks::<2>().0 {
        let quiet = pair.iter().find(|r| r["mode"] == "adaptive_quiet").unwrap();
        let loaded = pair
            .iter()
            .find(|r| r["mode"] == "adaptive_loaded")
            .unwrap();
        for (index, sign) in [(1, 1.), (3, -1.)] {
            let share = |r: &Value| r["phase_windows"][index]["gpu_share"].as_f64().unwrap();
            assert!((share(loaded) - share(quiet)) * sign > SHARE_BAND);
        }
    }
    let result = json!({"shape":[ROWS,K,N],"height":H,"workers":WORKERS,"exclusions":exclusions,"max_attempts_per_group":3,"phase_order":["baseline","cpu_pressure","cpu_recovery","gpu_pressure","gpu_recovery"],
        "window_ns":WIDTH,"share_band":SHARE_BAND,"min_queue_coverage":0.9,"replay_tolerance_ns":REPLAY_TOLERANCE,
        "cpu_load":[CPU_WAVE.load_rows,CPU_WAVE.load_height,CPU_WAVE.schedule_ms],"gpu_load":[GPU_WAVE.load_rows,GPU_WAVE.load_height,GPU_WAVE.schedule_ms],
        "ledger_columns":LEDGER_COLUMNS,"witness_columns":["task","external_overlap_ns","foreground_overlap_ns"],
        "cpu_pass_columns":["task","macs","queue_ns","execution_ns","worker","thread_cpu_ns","outer_wall_ns"],
        "gpu_pass_columns":["task","macs","queue_ns","execution_ns","raw_gpu","window"],
        "output_sha256":format!("{:x}",Sha256::digest(bytemuck::cast_slice(&expected))),"runs":runs});
    println!("FOREST_P_SEQUENCE {result}");
}

/// Same real open-loop background jobs, submitted through the operator-only API.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires timed M5 Metal, operational pressure and calibrated clocks"]
async fn physical_auto_pressure_sequence() {
    check_auto_pressure_sequence(3 * ROWS, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires a real M5 and remaining full-width rows after the GPU pulse"]
async fn physical_auto_pressure_with_remaining_rows() {
    // Independent coverage run: the final Metal block has 191 rows at grain 192.
    check_auto_pressure_sequence(4 * ROWS - 1, true).await;
}

async fn check_auto_pressure_sequence(rows: usize, require_recovery: bool) {
    let (a, b, expected) = matrices(rows);
    let waves = [(&CPU_WAVE, "cpu-load"), (&GPU_WAVE, "gpu-load")];
    for attempt in 1..=3 {
        let o = run_job(
            WORKERS,
            "auto_loaded",
            format!("auto-pulse-{attempt}"),
            &a,
            &b,
            &waves,
        )
        .await;
        assert_eq!(o.result.matrix.values(), expected);
        let load:Vec<_>=o.loads.iter().map(|l|json!({"id":l.result.job_id,"q":l.scheduled,"start":l.submitted,"end":l.returned,"device":format!("{:?}",l.source),"rows":l.rows})).collect();
        if o.loads
            .iter()
            .any(|l| l.submitted.abs_diff(l.scheduled) > REPLAY_TOLERANCE)
        {
            eprintln!(
                "REPLAY_EXCLUSION {}",
                json!({"test":"auto_pulse","attempt":attempt,"load":load})
            );
            continue;
        }
        let (plan, moves) = o.auto.as_ref().unwrap();
        if require_recovery {
            let last = o.result.commits.iter().max_by_key(|c| c.task).unwrap();
            assert_eq!(last.rows.end, rows);
            assert!(last.rows.len() < plan.selected.block_size && last.executor == "gpu0");
        }
        let timeline = o.result.timeline.as_ref().unwrap();
        assert_eq!(plan.selected.placement, forest_p::Placement::Mixed);
        let mut seen = std::collections::HashSet::new();
        for c in &o.result.commits {
            assert!(seen.insert(c.task));
            assert_eq!(
                c.rows,
                c.task * plan.selected.block_size
                    ..((c.task + 1) * plan.selected.block_size).min(rows)
            );
            let expected_gpu = moves
                .iter()
                .find(|m| m.task == c.task)
                .map_or(c.task % 2 == 1, |m| m.to == forest_p::Placement::Metal);
            assert_eq!(c.executor, if expected_gpu { "gpu0" } else { "cpu0" });
        }
        assert_eq!(seen.len(), rows.div_ceil(plan.selected.block_size));
        let pulses = [
            pulse(&o.loads, Pressure::Cpu).unwrap(),
            pulse(&o.loads, Pressure::Gpu).unwrap(),
        ];
        let mut counts = [[0usize; 2]; 2];
        let mut entries = Vec::new();
        let mut measured = [0usize; 2];
        for m in moves {
            let c = o.result.commits.iter().find(|c| c.task == m.task).unwrap();
            assert_eq!(m.range, c.rows);
            let at = m.issued_mach_ns;
            let dir = usize::from(m.to == forest_p::Placement::Cpu);
            // Rebuild the live target estimate from this foreground job alone.
            let mut history: Vec<_> = o
                .result
                .commits
                .iter()
                .filter(|r| {
                    r.executor == c.executor && r.rows.len() == m.range.len() && r.committed_ns < at
                })
                .rev()
                .take(32)
                .map(|r| r.execution.unwrap().service)
                .collect();
            if history.len() >= 3 {
                history.sort_unstable();
                let estimate = m.target_block_cost.expect("eligible current-job history");
                assert_eq!(estimate.samples, history.len());
                assert_eq!(
                    estimate.service_p75,
                    history[(3 * history.len()).div_ceil(4) - 1]
                );
                measured[dir] += 1;
            } else {
                assert!(m.target_block_cost.is_none());
            }
            for (ix, p) in pulses.iter().enumerate() {
                if (p.start..p.end).contains(&at) {
                    counts[ix][dir] += 1
                }
            }
            let execution = if dir == 0 {
                timeline
                    .gpu
                    .iter()
                    .find(|s| s.task == m.task)
                    .unwrap()
                    .interval_ns
                    .unwrap()
            } else {
                timeline
                    .cpu
                    .iter()
                    .find(|s| s.task == m.task)
                    .unwrap()
                    .interval_ns
            };
            assert!(at <= execution[0] && execution[1] <= c.committed_ns);
            entries.push(json!({"task":c.task,"generation":c.generation,"rows":[c.rows.start,c.rows.end],"to":c.executor,"issue_ns":at,"execution_ns":execution,"commit_ns":c.committed_ns,"samples":m.target_block_cost.map(|cost|cost.samples),"service_p75_ns":m.target_block_cost.map(|cost|cost.service_p75.as_nanos() as u64)}));
        }
        assert!(
            measured.iter().all(|&n| n > 0),
            "both directions used current-job samples: {measured:?}"
        );
        println!(
            "JOB_LOCAL_HISTORY to_gpu={} to_cpu={}",
            measured[0], measured[1]
        );

        let epoch = o.clocks[0];
        let starts = [
            epoch + 10 * MS,
            epoch + CPU_WAVE.pressure_ms * MS,
            pulses[0].end + 2 * MS,
            epoch + GPU_WAVE.pressure_ms * MS,
            pulses[1].end + 2 * MS,
        ];
        println!(
            "AUTO_PHASE_INPUT {}",
            json!({"epoch":epoch,"start":o.clocks[1],"end":o.clocks[2],"pulses":[[pulses[0].start,pulses[0].end],[pulses[1].start,pulses[1].end]],"width":WIDTH,"starts":starts})
        );
        let mut phases = Vec::new();
        for (index, start) in starts.into_iter().enumerate() {
            if index == 4 && !require_recovery && start >= o.clocks[2] {
                phases.push(json!({"start":start,"foreground_end":o.clocks[2],"observation":"job_already_finished"}));
                continue;
            }
            let end = if index == 4 && !require_recovery {
                (start + WIDTH).min(o.clocks[2])
            } else {
                start + WIDTH
            };
            assert!(start < end && end <= o.clocks[2]);
            let mut changes = Corrections::default();
            for m in moves {
                let at = m.issued_mach_ns;
                if (start..end).contains(&at) {
                    changes.observe(if m.to == forest_p::Placement::Metal {
                        1
                    } else {
                        -1
                    });
                }
            }
            assert_eq!(
                changes.flips, 0,
                "repeated reversal in stable window {index}"
            );
            match index {
                1 => assert!(changes.to_gpu > 0 && changes.to_cpu == 0),
                // The larger coverage job can still have CPU-preferred rows at 712 ms.
                // It must correct during the actual GPU pulse and after verified release.
                3 if !require_recovery => assert!(changes.to_cpu > 0 && changes.to_gpu == 0),
                4 if require_recovery => {
                    assert!(
                        moves.iter().any(|m| m.tail.is_some()
                            && (pulses[1].end..end).contains(&m.issued_mach_ns))
                    )
                }
                _ => {}
            }
            phases.push(json!({"start":start,"end":end,"cpu_to_gpu":changes.to_gpu,"gpu_to_cpu":changes.to_cpu,"flips":changes.flips}));
        }
        println!(
            "AUTO_SEQUENCE {}",
            json!({"attempt":attempt,"checked":expected.len(),"sha256":format!("{:x}",Sha256::digest(bytemuck::cast_slice(&expected))),"height":plan.selected.block_size,"blocks":seen.len(),"start":o.clocks[1],"end":o.clocks[2],"load":load,"moves":entries,"counts":counts,"windows":phases})
        );
        assert!(
            counts[0][0] > 0 && counts[1][1] > 0,
            "no verified correction in one of the two physical waves: {counts:?}"
        );
        return;
    }
    panic!("three timing-invalid automatic runs");
}

fn check_probe_timeline(probes: &[forest_p::timing::ProbeTiming], arm: &str, blocks: usize) {
    assert_eq!(probes.is_empty(), arm != "auto");
    for p in probes {
        assert!(p.task < blocks);
        let polled = p.first_poll_ns.unwrap();
        assert!(polled >= p.armed_ns);
        let won = match (p.source_acquired_ns, p.target_acquired_ns) {
            (Some(at), None) => at,
            (None, Some(at)) => {
                assert!(p.wake_observed_ns.is_some_and(|w| w <= at));
                if p.source == forest_p::BlockDevice::Metal {
                    assert!(p.target_attempts.last().unwrap().acquired);
                }
                at
            }
            _ => panic!("expected one actual permit for task {}", p.task),
        };
        assert!(won >= polled);
        if let Some(wake) = p.wake_observed_ns {
            assert!(wake >= polled && wake <= won);
            assert!(wake.saturating_add(p.clock_bracket_ns) >= p.planned_wake_ns.unwrap());
            assert!(p.timer_expired_ns.is_none_or(|due| due <= wake));
        }
        for a in &p.target_attempts {
            assert!(p.wake_observed_ns.unwrap() <= a.at_ns && a.at_ns <= won);
        }
        for retry in &p.retries {
            if let Some(obs) = retry.observed_ns {
                assert!(retry.timer_expired_ns.is_none_or(|due| due <= obs));
                assert!(obs <= won);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "balanced submit-to-wait triads with the original M5 matrix and both open-loop waves"]
async fn physical_matrix_triads() {
    let rows = 3 * ROWS;
    let grain = 192;
    let (a, b, expected) = matrices(rows);
    let blocks = rows.div_ceil(grain);
    let digest = |x: &[i32]| -> [u8; 32] { Sha256::digest(bytemuck::cast_slice(x)).into() };
    let b_hash = digest(b.values());
    let refs: Vec<_> = a
        .values()
        .chunks(grain * K)
        .zip(expected.chunks(grain * N))
        .map(|(a, c)| (digest(a), digest(c)))
        .collect();
    let waves = [(&CPU_WAVE, "cpu-load"), (&GPU_WAVE, "gpu-load")];
    for (round, arms) in schedule::TRIADS.iter().enumerate() {
        for (position, &arm) in arms.iter().enumerate() {
            let id = format!("matrix-{}-{arm}", round + 1);
            let o = run_job(
                WORKERS,
                &format!("paired_{arm}"),
                id.clone(),
                &a,
                &b,
                &waves,
            )
            .await;
            assert_eq!(o.result.matrix.values(), expected);
            assert_eq!(o.result.commits.len(), blocks);
            let mut seen = vec![false; blocks];
            let mut gpu = 0;
            for c in &o.result.commits {
                assert!(!std::mem::replace(&mut seen[c.task], true));
                assert_eq!(c.rows, c.task * grain..((c.task + 1) * grain).min(rows));
                assert_eq!(c.input_sha256, [refs[c.task].0, b_hash]);
                assert_eq!(c.output_sha256, refs[c.task].1);
                gpu += usize::from(c.executor == "gpu0");
            }
            match arm {
                "auto" => assert_eq!(o.auto.as_ref().unwrap().0.selected.block_size, grain),
                "cpu" => assert_eq!(gpu, 0),
                "gpu" => assert_eq!(gpu, blocks),
                _ => unreachable!(),
            }
            check_probe_timeline(&o.result.timeline.as_ref().unwrap().probes, arm, blocks);
            let mut intervals = Vec::new();
            if let Some((_, moves)) = &o.auto {
                let timeline = o.result.timeline.as_ref().unwrap();
                for m in moves {
                    let c = o.result.commits.iter().find(|c| c.task == m.task).unwrap();
                    let bounds = if c.executor == "gpu0" {
                        timeline
                            .gpu
                            .iter()
                            .find(|e| e.task == m.task && e.generation == c.generation)
                            .unwrap()
                            .interval_ns
                            .unwrap()
                    } else {
                        timeline
                            .cpu
                            .iter()
                            .find(|e| e.task == m.task && e.generation == c.generation)
                            .unwrap()
                            .interval_ns
                    };
                    assert!(
                        m.issued_mach_ns <= bounds[0]
                            && bounds[0] <= bounds[1]
                            && bounds[1] <= c.committed_ns
                    );
                    intervals.push(json!({"task":m.task,"generation":c.generation,"device":c.executor,"range":[c.rows.start,c.rows.end],"issued_ns":m.issued_mach_ns,"execution_ns":bounds,"committed_ns":c.committed_ns}));
                }
            }
            let [epoch, start, end] = o.clocks;
            let loads:Vec<_>=o.loads.iter().map(|l|json!({"id":l.result.job_id,"scheduled_ns":l.scheduled,"submitted_ns":l.submitted,"end_ns":l.returned,"rows":l.rows,"grain":l.height,"device":format!("{:?}",l.source)})).collect();
            let jitter = o
                .loads
                .iter()
                .map(|l| l.submitted.abs_diff(l.scheduled))
                .max()
                .unwrap();
            println!(
                "TRIAD {}",
                json!({"job":id,"workload":"matrix","workers":WORKERS,"arm":arm,"round":round+1,"position":position+1,"adapter":o.adapter,"epoch_ns":epoch,"start_ns":start,"admit_ns":o.admitted-start,"total_ns":end-start,"replay_jitter_ns":jitter,"replay_valid":jitter<=REPLAY_TOLERANCE,"loads":loads,"probes":o.result.timeline.as_ref().unwrap().probes,"moved_execution":intervals,"gpu_blocks":gpu,"blocks":blocks,"grain":grain,"checked":expected.len()})
            );
        }
    }
}
