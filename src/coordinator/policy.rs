//! Job-local switchback diagnosis. Only comparable completions may tune the next epoch.
use std::time::Duration;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyPhase {
    Dynamic,
    Washout,
    Control,
    Conservative,
}
#[derive(Clone, Debug)]
pub struct PolicyChange {
    pub at: Duration,
    pub phase: PolicyPhase,
    pub version: u32,
    pub reason: &'static str,
    pub dynamic_spread_ns: Option<u64>,
    pub control_spread_ns: Option<u64>,
}
#[derive(Clone, Copy, Debug)]
pub struct FinishEstimate {
    pub original: Option<Duration>,
    pub alternative: Option<Duration>,
    /// Predicted reduction in the time of the last required output. May be negative.
    pub saved_ns: Option<i128>,
    pub missing: Option<&'static str>,
    pub confidence: &'static str,
}
impl FinishEstimate {
    pub(super) fn from_plans(
        original: Option<Duration>,
        alternative: Option<Duration>,
        mature: bool,
    ) -> Self {
        let missing = match (original, alternative) {
            (None, None) => Some("both_unknown"),
            (None, _) => Some("baseline_unknown"),
            (_, None) => Some("alternative_unknown"),
            _ => None,
        };
        Self {
            original,
            alternative,
            missing,
            saved_ns: original
                .zip(alternative)
                .map(|(a, b)| a.as_nanos() as i128 - b.as_nanos() as i128),
            confidence: if missing.is_some() {
                "baseline"
            } else if mature {
                "high"
            } else {
                "low"
            },
        }
    }
}
/// CPU, Metal order throughout. Counts and costs belong to the deciding job.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct TailForecast {
    pub unissued: [usize; 2],
    pub protected_cpu: usize,
    pub competing: bool,
    pub first_candidate: usize,
    pub outstanding: [usize; 2],
    pub free_slots: [usize; 2],
    pub usable_slots: [usize; 2],
    pub service_ns: [u64; 2],
    pub samples: [usize; 2],
    /// First physical CPU permit in the batch, on the host Mach timeline.
    pub cpu_reserved_ns: u64,
}
#[derive(Clone, Debug)]
pub struct DispatchObservation {
    pub task: usize,
    pub range: std::ops::Range<usize>,
    pub device: crate::BlockDevice,
    pub preferred: crate::BlockDevice,
    pub generation: u64,
    pub at: Duration,
    pub reason: &'static str,
    pub free_cpu: usize,
    pub free_metal: bool,
    pub committed_blocks: usize,
    pub total_blocks: usize,
    pub completed_units: usize,
    pub total_units: usize,
    pub policy_version: u32,
    pub response_revision: u64,
    pub phase: PolicyPhase,
}
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
pub(super) mod control {
    use super::*;
    use crate::BlockDevice;
    use std::collections::{HashSet, VecDeque};
    type Class = (BlockDevice, usize);
    #[derive(Clone, Copy)]
    struct Sample {
        class: Class,
        ns: u64,
        epoch: u64,
    }
    pub(in crate::coordinator) struct Health {
        pub phase: PolicyPhase,
        pub version: u32,
        dynamic: VecDeque<Sample>,
        reference: Vec<u64>,
        control: Vec<u64>,
        class: Option<Class>,
        epoch: u64,
        old: HashSet<(usize, u64)>,
        limit: Duration,
    }
    impl Default for Health {
        fn default() -> Self {
            Self {
                phase: PolicyPhase::Dynamic,
                version: 1,
                dynamic: Default::default(),
                reference: vec![],
                control: vec![],
                class: None,
                epoch: 0,
                old: Default::default(),
                limit: Duration::ZERO,
            }
        }
    }
    fn spread(data: &[u64]) -> u64 {
        let mut x = data.to_vec();
        x.sort_unstable();
        x[(x.len() * 3) / 4] - x[x.len() / 4]
    }
    impl Health {
        fn change(
            &mut self,
            at: Duration,
            phase: PolicyPhase,
            reason: &'static str,
        ) -> PolicyChange {
            self.phase = phase;
            self.version = self.version.saturating_add(1);
            PolicyChange {
                at,
                phase,
                reason,
                version: self.version,
                dynamic_spread_ns: (!self.reference.is_empty()).then(|| spread(&self.reference)),
                control_spread_ns: (!self.control.is_empty()).then(|| spread(&self.control)),
            }
        }
        pub fn inspect(&mut self, now: Duration, epoch: u64) -> Option<PolicyChange> {
            match self.phase {
                PolicyPhase::Washout | PolicyPhase::Control
                    if epoch != self.epoch || now >= self.limit =>
                {
                    self.dynamic.clear();
                    self.old.clear();
                    Some(self.change(
                        now,
                        PolicyPhase::Dynamic,
                        if epoch != self.epoch {
                            "external_activity_changed"
                        } else {
                            "comparison_expired"
                        },
                    ))
                }
                PolicyPhase::Conservative if now >= self.limit => {
                    self.dynamic.clear();
                    Some(self.change(now, PolicyPhase::Dynamic, "review_period_ended"))
                }
                _ => None,
            }
        }
        pub fn suspect(
            &mut self,
            now: Duration,
            epoch: u64,
            reversals: u8,
            old: impl FnOnce() -> HashSet<(usize, u64)>,
        ) -> Option<PolicyChange> {
            if self.phase != PolicyPhase::Dynamic || reversals < 2 {
                return None;
            }
            // Prefer the most recently observed device/geometry with eight same-epoch samples.
            let mut chosen = None;
            for sample in self.dynamic.iter().rev().filter(|s| s.epoch == epoch) {
                let recent = self
                    .dynamic
                    .iter()
                    .rev()
                    .filter(|s| s.epoch == epoch && s.class == sample.class)
                    .take(8)
                    .map(|s| s.ns)
                    .collect::<Vec<_>>();
                if recent.len() == 8 {
                    chosen = Some((sample.class, recent));
                    break;
                }
            }
            let (class, reference) = chosen?;
            self.class = Some(class);
            self.epoch = epoch;
            self.reference = reference;
            self.control.clear();
            self.old = old();
            let budget = Duration::from_nanos(self.reference.iter().copied().max().unwrap())
                .saturating_mul(2)
                .max(Duration::from_millis(2));
            self.limit = now.saturating_add(budget);
            let phase = if self.old.is_empty() {
                self.limit = now.saturating_add(budget.saturating_mul(16));
                PolicyPhase::Control
            } else {
                PolicyPhase::Washout
            };
            Some(self.change(now, phase, "repeated_reversals_stable_activity"))
        }
        pub fn completion(
            &mut self,
            now: Duration,
            epoch: u64,
            id: (usize, u64),
            device: BlockDevice,
            width: usize,
            service: Duration,
        ) -> Option<PolicyChange> {
            if let Some(change) = self.inspect(now, epoch) {
                return Some(change);
            }
            let class = (device, width);
            let ns = service.as_nanos().min(u64::MAX as u128) as u64;
            match self.phase {
                PolicyPhase::Dynamic => {
                    if self.dynamic.len() == 64 {
                        self.dynamic.pop_front();
                    }
                    self.dynamic.push_back(Sample { class, ns, epoch });
                }
                PolicyPhase::Washout => return self.release_physical(now, |key| key != id),
                PolicyPhase::Control if Some(class) == self.class => {
                    self.control.push(ns);
                    if self.control.len() >= 8 {
                        let amplified = spread(&self.reference)
                            > spread(&self.control).saturating_mul(2).saturating_add(1000);
                        self.dynamic.clear();
                        self.limit = now + Duration::from_millis(250);
                        return Some(if amplified {
                            self.change(
                                now,
                                PolicyPhase::Conservative,
                                "suspected_policy_amplification",
                            )
                        } else {
                            self.change(now, PolicyPhase::Dynamic, "comparison_inconclusive")
                        });
                    }
                }
                _ => {}
            }
            None
        }
        pub fn release_physical(
            &mut self,
            now: Duration,
            held: impl Fn((usize, u64)) -> bool,
        ) -> Option<PolicyChange> {
            if self.phase != PolicyPhase::Washout {
                return None;
            }
            self.old.retain(|key| held(*key));
            if !self.old.is_empty() {
                return None;
            }
            self.limit = now
                + Duration::from_nanos(*self.reference.iter().max().unwrap())
                    .saturating_mul(32)
                    .max(Duration::from_millis(20));
            Some(self.change(now, PolicyPhase::Control, "previous_attempts_drained"))
        }
        pub fn include_carryover(&mut self, id: (usize, u64)) {
            if self.phase == PolicyPhase::Washout {
                self.old.insert(id);
            }
        }
        pub fn probes(&self) -> bool {
            matches!(self.phase, PolicyPhase::Dynamic | PolicyPhase::Conservative)
        }
    }
    #[test]
    fn switchback_preserves_carryover_and_recovers() {
        let mut h = Health::default();
        let ms = Duration::from_millis;
        for i in 0..8 {
            h.completion(
                ms(i),
                1,
                (i as usize, 1),
                BlockDevice::Cpu,
                8,
                ms(1 + i % 2 * 4),
            );
        }
        assert_eq!(
            h.suspect(ms(8), 1, 2, || [(9, 1)].into()).unwrap().phase,
            PolicyPhase::Washout
        );
        assert!(!h.probes());
        h.include_carryover((9, 1));
        assert!(
            h.completion(ms(9), 1, (10, 1), BlockDevice::Cpu, 8, ms(2))
                .is_none()
        );
        assert_eq!(
            h.completion(ms(10), 1, (9, 1), BlockDevice::Cpu, 8, ms(2))
                .unwrap()
                .phase,
            PolicyPhase::Control
        );
        for i in 0..8 {
            h.completion(
                ms(11 + i),
                1,
                (i as usize + 20, 1),
                BlockDevice::Cpu,
                8,
                ms(2),
            );
        }
        assert_eq!(h.phase, PolicyPhase::Conservative);
        assert_eq!(h.inspect(ms(300), 1).unwrap().phase, PolicyPhase::Dynamic);
    }
}

#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
pub(super) fn usable_cpu_slots(total: usize, free: usize, owned: usize) -> usize {
    free.saturating_add(owned).clamp(1, total)
}
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
pub(super) struct Forecast {
    /// Includes this job's outstanding grants and the still-ready suffix, on a single snapshot.
    pub blocks: [usize; 2],
    pub slots: [usize; 2],
    pub services: [Option<Duration>; 2],
    pub initial_wait: [Duration; 2],
}
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
impl Forecast {
    pub fn compare(
        &self,
        at: Duration,
        source: usize,
        count: usize,
        known_response: bool,
    ) -> FinishEstimate {
        let finish = |blocks: [usize; 2]| -> Option<Duration> {
            let mut end = at;
            for (i, n) in blocks.into_iter().enumerate() {
                if n > 0 {
                    let waves = u32::try_from(n.div_ceil(self.slots[i].max(1))).ok()?;
                    end = end.max(
                        at.checked_add(self.initial_wait[i])?
                            .checked_add(self.services[i]?.checked_mul(waves)?)?,
                    );
                }
            }
            Some(end)
        };
        let original = finish(self.blocks);
        let mut alternative = self.blocks;
        let alternative = alternative[source]
            .checked_sub(count)
            .and_then(|remaining| {
                alternative[source] = remaining;
                alternative[1 - source] = alternative[1 - source].checked_add(count)?;
                finish(alternative)
            });
        FinishEstimate::from_plans(original, alternative, known_response)
    }
}
#[cfg(test)]
mod forecast_tests {
    use super::*;
    #[test]
    fn same_snapshot_accounts_for_the_last_required_output() {
        let ms = Duration::from_millis;
        assert_eq!(usable_cpu_slots(10, 1, 0), 1);
        let mut f = Forecast {
            blocks: [10, 2],
            slots: [1, 1],
            services: [Some(ms(10)), Some(ms(2))],
            initial_wait: [ms(5), ms(0)],
        };
        let fast = f.compare(ms(30), 0, 2, true);
        assert_eq!(
            (fast.original, fast.alternative),
            (Some(ms(135)), Some(ms(115)))
        );
        f.blocks = [2, 10];
        assert!(f.compare(ms(30), 0, 2, true).saved_ns.unwrap() <= 5_000_000);
        f.blocks = [10, 0];
        f.services[1] = None;
        let cold = f.compare(ms(30), 0, 2, false);
        assert_eq!(cold.missing, Some("alternative_unknown"));
        assert_eq!(cold.saved_ns, None);
        f.blocks = [2, 1];
        f.services = [None, Some(ms(2))];
        assert_eq!(
            f.compare(ms(30), 0, 2, false).missing,
            Some("baseline_unknown")
        );
        assert_eq!(f.compare(ms(30), 0, 1, false).missing, Some("both_unknown"));
    }
}
