//! Acceptance output generated after the end-to-end timer stops.
use forest_p::{CommitRecord, ComputeHandle, Placement, SAVINGS_MARGIN_NS};
use serde_json::{Value, json};
use std::time::Duration;

pub fn process(h: &ComputeHandle, commits: &[CommitRecord]) -> Value {
    let plan = h.plan().expect("automatic job");
    let moves = h.reroutes();
    let preferred = |id: usize| match plan.selected.placement {
        Placement::Mixed if id % 2 == 1 => Placement::Metal,
        Placement::Mixed => Placement::Cpu,
        other => other,
    };
    let mut routed: Vec<_> = (0..commits.len()).map(preferred).collect();
    let mut initial_gpu = 0;
    let mut final_gpu = 0;
    let mut changes = Vec::with_capacity(moves.len());
    let mut by_task = vec![None; commits.len()];
    for c in commits {
        assert!(by_task[c.task].replace(c).is_none());
        initial_gpu += usize::from(preferred(c.task) == Placement::Metal);
        final_gpu += usize::from(c.executor == "gpu0");
    }
    let ns = |v: Duration| v.as_nanos() as u64;
    for m in moves {
        let c = by_task[m.task].expect("rerouted task must have one authorized commit");
        assert_eq!(m.range, c.rows);
        assert_eq!(routed[m.task], m.from);
        routed[m.task] = m.to;
        assert_eq!(
            h.recoveries()
                .iter()
                .find(|e| e.task == m.task)
                .map_or(c.executor, |e| e.from),
            if m.to == Placement::Metal {
                "gpu0"
            } else {
                "cpu0"
            }
        );
        let threshold =
            m.probe_floor.max(m.target_budget) + Duration::from_nanos(SAVINGS_MARGIN_NS);
        if let Some(t) = m.tail {
            assert_eq!(t.unissued[0], 0);
            assert!(t.samples.iter().all(|n| *n >= 3));
            assert!(t.cpu_reserved_ns <= m.issued_mach_ns);
            assert_eq!(
                t.protected_cpu,
                if t.competing {
                    plan.workers / 2
                } else {
                    usize::from(plan.workers > 1)
                }
            );
            assert_eq!(
                m.batch_anchor,
                t.first_candidate + (m.eligible - m.reserved_count) * m.candidate_stride
            );
            assert!(t.free_slots[0] > plan.workers / 2);
            assert!(m.reserved_count <= t.free_slots[0] - t.protected_cpu);
            let remaining = [
                t.unissued[0] + t.outstanding[0],
                t.unissued[1] + t.outstanding[1],
            ];
            let finish = |b: [usize; 2]| {
                (0..2)
                    .map(|i| b[i].div_ceil(t.usable_slots[i]) as u64 * t.service_ns[i])
                    .max()
                    .unwrap()
            };
            let saved = i128::from(finish(remaining))
                - i128::from(finish([
                    remaining[0] + m.reserved_count,
                    remaining[1] - m.reserved_count,
                ]));
            assert!(saved > i128::from(SAVINGS_MARGIN_NS));
            assert_eq!(m.finish_estimate.unwrap().saved_ns, Some(saved));
        } else {
            assert!(m.observed_wait >= threshold);
        }
        let finish=m.finish_estimate.map(|e|json!({"original_ns":e.original.map(ns),"alternative_ns":e.alternative.map(ns),"saved_ns":e.saved_ns,"confidence":e.confidence,"missing":e.missing}));
        #[cfg(all(target_os="macos",target_arch="aarch64",feature="metal"))]
        let device_wait=m.gpu_wait.map(|e|json!({"before":[e.before.task,e.before.generation],"after":[e.after.task,e.after.generation],"before_ns":e.before.wait_ns,"after_ns":e.after.wait_ns,"verdict":e.verdict}));
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        let device_wait = None::<Value>;
        let windows=[&m.ack_window,&m.commit_window,&m.source_window].map(|w|json!({"pool":w.estimate.pool,"coverage":w.estimate.coverage,"samples":w.estimate.samples,"observed_ns":w.observed.map(ns),"weight":w.weight,"at_deadline":format!("{:?}",w.at_deadline)}));
        changes.push(json!({"ack_commit_source_windows":windows,"prior_wait_effect_median_ns":m.prior_wait_effect.median_ns,"response_revision":m.response_revision,"diagnosis":format!("{:?}",m.diagnosis()),"device_wait":device_wait,"withheld":m.withheld_reason,"batch_anchor":m.batch_anchor,"candidate_stride":m.candidate_stride,"proposed_count":m.proposed_count,"reserved_count":m.reserved_count,"finish_estimate":finish,"sequence":m.sequence,"task":m.task,"generation":c.generation,
            "range":[m.range.start,m.range.end],"from":format!("{:?}", m.from),"to":format!("{:?}",m.to),
            "eligible":m.eligible,"source_free_at_probe":0,
            "target_required_slots": m.tail.map_or(if m.to == Placement::Cpu {plan.workers/2+1} else {1}, |t| t.protected_cpu+1),"wait_ns":ns(m.observed_wait),"floor_ns":ns(m.probe_floor),
            "target_budget_ns":ns(m.target_budget),"tail":m.tail,"threshold_ns":m.tail.is_none().then(||ns(threshold)),
            "target_samples":m.target_block_cost.map(|cost|cost.samples),"cooldown_ns":ns(m.cooldown),
            "issue_mach_ns":m.issued_mach_ns,"issue_offset_ns":ns(m.issued),
            "accepted_offset_ns":m.accepted.map(ns),"commit_offset_ns":m.committed.map(ns),
            "ack_status":format!("{:?}",m.ack_window.status),"commit_status":format!("{:?}",m.commit_window.status),
            "commit_mach_ns":c.committed_ns,"receipt":c.source_event}));
    }
    let recoveries = h.recoveries();
    for rec in &recoveries {
        routed[rec.task] = if rec.to == "cpu0" {
            Placement::Cpu
        } else {
            Placement::Metal
        };
    }
    for c in commits {
        assert_eq!(
            c.executor,
            if routed[c.task] == Placement::Metal {
                "gpu0"
            } else {
                "cpu0"
            }
        );
    }
    let policy=h.policy_changes().iter().map(|c|json!({"at_ns":ns(c.at),"phase":format!("{:?}",c.phase),"version":c.version,"reason":c.reason,"dynamic_spread_ns":c.dynamic_spread_ns,"control_spread_ns":c.control_spread_ns})).collect::<Vec<_>>();
    let dispatches = h.dispatch_observations();
    let mut reasons = std::collections::BTreeMap::new();
    for row in &dispatches {
        *reasons.entry(row.reason).or_insert(0usize) += 1;
    }
    let full_dispatch = std::env::var_os("FOREST_P_TRACE_DISPATCH").map(|_| dispatches.iter().map(|d|json!({
        "task":d.task,"generation":d.generation,"range":[d.range.start,d.range.end],"at_ns":ns(d.at),
        "preferred":format!("{:?}",d.preferred),"device":format!("{:?}",d.device),"reason":d.reason,"policy_version":d.policy_version,"response_revision":d.response_revision,
        "cpu_free":d.free_cpu,"metal_free":d.free_metal,"committed_blocks":d.committed_blocks,"total_blocks":d.total_blocks,
        "completed_units":d.completed_units,"total_units":d.total_units
    })).collect::<Vec<_>>());
    let batches=h.trial_batches().into_iter().map(|batch|{
        assert_eq!(batch.proposed.len(),batch.reserved.len()+batch.withheld.len());
        assert_eq!(batch.reserved.len(),batch.issued);
        assert_eq!(batch.accepted,batch.issued);
        assert_eq!(batch.pending_ack,0);
        json!({"sequence":batch.sequence,"proposed":batch.proposed,"reserved":batch.reserved,"withheld":batch.withheld,
            "issued":batch.issued,"accepted":batch.accepted,"completed":batch.completed,"released":batch.released,"committed":batch.committed})
    }).collect::<Vec<_>>();
    let resources=h.resource_samples().iter().map(|s|json!({"at_ns":ns(s.at),"interval_ns":ns(s.interval),
        "host_cpu_busy":s.cpu_host_busy,"external_cpu_estimate":s.external_cpu_estimate,"job_gpu_busy":s.gpu_job_busy,"logical_bytes_per_sec":s.logical_bytes_per_sec,
        "metal_allocated":s.gpu_allocated_bytes,"metal_recommended":s.gpu_recommended_bytes})).collect::<Vec<_>>();
    json!({"declined_probes":h.declined_probes(),"dispatch_reasons":reasons,"dispatch_steps":full_dispatch,"batches":batches,"resources":resources,"policy_changes":policy,"dispatch_observations":dispatches.len(),"job":h.job_id(),"plan":format!("{:?}",plan.selected.placement),"reason":format!("{:?}",plan.reason),
        "grain":plan.selected.block_size,"initial_free":{"cpu":plan.available_cpu_slots,"metal":plan.available_metal_slot},
        "initial":{"cpu":commits.len()-initial_gpu,"metal":initial_gpu},"changes":changes,
        "lanes_cpu_metal":h.lane_stats(),"final":{"cpu":commits.len()-final_gpu,"metal":final_gpu},"committed":commits.len()})
}

// Each device appears twice at every position and each ordered pair occurs twice.
#[allow(dead_code)]
pub const TRIADS: [[&str; 3]; 6] = [
    ["auto", "cpu", "gpu"],
    ["cpu", "gpu", "auto"],
    ["gpu", "auto", "cpu"],
    ["gpu", "cpu", "auto"],
    ["cpu", "auto", "gpu"],
    ["auto", "gpu", "cpu"],
];
