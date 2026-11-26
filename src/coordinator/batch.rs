//! Reconstruct a routing batch from its compact candidate snapshot and the executor's own receipts.
use super::*;
use std::{collections::BTreeMap, ops::Range};
#[derive(Clone, Debug)]
pub struct TrialBatch {
    pub sequence: u64,
    pub from: crate::Placement,
    pub to: crate::Placement,
    pub candidate_ids: std::iter::StepBy<Range<usize>>,
    pub proposed: Vec<usize>,
    pub reserved: Vec<usize>,
    pub withheld: Vec<(usize, &'static str)>,
    pub attempts: Vec<crate::AttemptReceipt>,
    pub issued: usize,
    pub accepted: usize,
    pub completed: usize,
    pub released: usize,
    pub committed: usize,
    pub pending_ack: usize,
}
impl ComputeHandle {
    /// A receipt snapshot for original dispatches. Recovery attempts have their own generation and ticket.
    pub fn trial_batches(&self) -> Vec<TrialBatch> {
        let mut groups = BTreeMap::<u64, Vec<Reroute>>::new();
        for m in self.reroutes() {
            groups.entry(m.sequence).or_default().push(m);
        }
        let tickets: HashMap<_, _> = self
            .attempt_receipts()
            .into_iter()
            .filter(|r| r.generation == 1)
            .map(|r| (r.task, r))
            .collect();
        groups
            .into_values()
            .map(|members| {
                let lead = &members[0];
                let stride = lead.candidate_stride;
                let first = lead.tail.map_or(lead.batch_anchor, |t| t.first_candidate);
                let end = first.saturating_add(stride.saturating_mul(lead.eligible));
                let candidate_ids = (first..end).step_by(stride);
                let skip = if lead.tail.is_some() {
                    lead.eligible - lead.proposed_count
                } else {
                    0
                };
                let proposed: Vec<_> = candidate_ids
                    .clone()
                    .skip(skip)
                    .take(lead.proposed_count)
                    .collect();
                let reserved: Vec<_> = members.iter().map(|m| m.task).collect();
                let withheld = proposed
                    .iter()
                    .filter(|id| !reserved.contains(id))
                    .map(|id| (*id, lead.withheld_reason.unwrap_or("awaiting_reservation")))
                    .collect();
                let attempts: Vec<_> = reserved
                    .iter()
                    .filter_map(|id| tickets.get(id).cloned())
                    .collect();
                let issued = attempts.len();
                let accepted = attempts.iter().filter(|t| t.accepted.is_some()).count();
                TrialBatch {
                    sequence: lead.sequence,
                    from: lead.from,
                    to: lead.to,
                    candidate_ids,
                    proposed,
                    reserved,
                    withheld,
                    issued,
                    accepted,
                    pending_ack: issued - accepted,
                    completed: attempts.iter().filter(|t| t.completed.is_some()).count(),
                    released: attempts.iter().filter(|t| t.released.is_some()).count(),
                    committed: attempts.iter().filter(|t| t.committed.is_some()).count(),
                    attempts,
                }
            })
            .collect()
    }
}
