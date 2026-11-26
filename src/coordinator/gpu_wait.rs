//! Independent evidence from device start timestamps and host submission brackets.
use super::*;
use crate::{CommitRecord, Placement, timing::Timeline};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct GpuWaitSample {
    pub task: usize,
    pub generation: u64,
    pub submit_ns: u64,
    pub start_ns: u64,
    /// Lower and upper bounds include both host submission endpoints and clock uncertainty.
    pub wait_ns: [u64; 2],
}
#[derive(Clone, Copy, Debug)]
pub struct GpuWaitComparison {
    pub before: GpuWaitSample,
    pub after: GpuWaitSample,
    /// Change in framework slot wait and device queue wait may have opposite signs.
    pub verdict: &'static str,
}
pub(super) fn attach(moves: &mut [Reroute], commits: &[CommitRecord], timeline: &Timeline) {
    let widths: HashMap<_, _> = commits
        .iter()
        .map(|r| ((r.task, r.generation), r.rows.len()))
        .collect();
    let mut by_width: HashMap<usize, Vec<(u64, GpuWaitSample)>> = HashMap::new();
    for g in &timeline.gpu {
        let Some([start, end]) = g.interval_ns else {
            continue;
        };
        let Some(width) = widths.get(&(g.task, g.generation)) else {
            continue;
        };
        let margin = timeline.windows[g.window].endpoint_margin_ns;
        let sample = GpuWaitSample {
            task: g.task,
            generation: g.generation,
            start_ns: start,
            submit_ns: g.stages.submit_ns,
            wait_ns: [
                start
                    .saturating_sub(margin)
                    .saturating_sub(g.stages.submitted_ns),
                start
                    .saturating_add(margin)
                    .saturating_sub(g.stages.submit_ns),
            ],
        };
        by_width.entry(*width).or_default().push((end, sample));
    }
    for samples in by_width.values_mut() {
        samples.sort_by_key(|(_, s)| s.submit_ns);
    }
    for m in moves
        .iter_mut()
        .filter(|m| m.from == Placement::Metal && m.task == m.batch_anchor)
    {
        let Some(probe) = &m.source_probe else {
            continue;
        };
        let Some(samples) = by_width.get(&m.range.len()) else {
            continue;
        };
        let split = samples.partition_point(|(_, s)| s.submit_ns < m.issued_mach_ns);
        let Some((_, before)) = samples[..split]
            .iter()
            .rev()
            .find(|(end, _)| *end <= m.issued_mach_ns)
        else {
            continue;
        };
        let Some((_, after)) = samples[split..].iter().find(|(_, s)| s.task == probe.task) else {
            continue;
        };
        let delta = if before.wait_ns[0] > after.wait_ns[1] {
            1
        } else if before.wait_ns[1] < after.wait_ns[0] {
            -1
        } else {
            0
        };
        let sign = probe.difference_ns.signum();
        let verdict = if delta == 0 || sign == 0 {
            "indeterminate"
        } else if delta == sign {
            "directions_agree"
        } else {
            "proxy_disagrees"
        };
        m.gpu_wait = Some(GpuWaitComparison {
            before: *before,
            after: *after,
            verdict,
        });
    }
}
