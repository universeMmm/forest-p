//! Per-expectation observations. Missing confirmation is censored, never a zero latency.
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateSource {
    Unknown,
    Parent,
    Exact,
}
/// Frozen fallback hierarchy. Every estimated pool preserves the target's free-slot quartile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ResponsePool {
    Leaf,
    SourceWaitPooled,
    SourceAndDosePooled,
    Baseline,
}
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
impl ResponsePool {
    fn contains(self, wanted: ResponseBucket, sample: ResponseBucket) -> bool {
        wanted.target_free == sample.target_free
            && match self {
                Self::Leaf => wanted == sample,
                Self::SourceWaitPooled => wanted.block_work == sample.block_work,
                Self::SourceAndDosePooled => true,
                Self::Baseline => false,
            }
    }
    fn source(self) -> EstimateSource {
        match self {
            Self::Leaf => EstimateSource::Exact,
            Self::Baseline => EstimateSource::Unknown,
            _ => EstimateSource::Parent,
        }
    }
}
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct HorizonCoverage {
    pub horizon: Duration,
    /// Integer mass in half-weight units. A censoring before the horizon leaves that outcome unknown.
    pub hit: usize,
    pub miss: usize,
    pub unknown: usize,
}
#[derive(Clone, Debug)]
pub struct ResponseEstimate {
    pub pool: ResponsePool,
    pub coverage: HorizonCoverage,
    pub source: EstimateSource,
    pub samples: usize,
    pub median: Option<Duration>,
    pub lower: Option<Duration>,
    pub upper: Option<Duration>,
}
/// Empirical change in source-slot wait, in nanoseconds. Both signs are retained.
#[derive(Clone, Debug)]
pub struct WaitEffect {
    pub pool: ResponsePool,
    pub median_ns: Option<i128>,
    pub source: EstimateSource,
    pub samples: usize,
    pub interval_ns: Option<[i128; 2]>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowStatus {
    Pending,
    UnknownAtDeadline,
    Unconfirmed,
    Confirmed,
    Late,
    Missing,
}
#[derive(Clone, Debug)]
pub struct ResponseWindow {
    pub estimate: ResponseEstimate,
    pub deadline: Duration,
    /// Original deadline verdict survives a later confirmation.
    pub at_deadline: Option<WindowStatus>,
    pub observed: Option<Duration>,
    pub status: WindowStatus,
    pub weight: f32,
}
/// Same-grain, same-source slot admission after a trial. Positive values indicate less waiting.
#[derive(Clone, Debug)]
pub struct SourceProbe {
    pub task: usize,
    pub wait: Duration,
    pub difference_ns: i128,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockRelease {
    Committed,
    TimedOut,
    Failed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponseBucket {
    /// Saturated-source wait in <1, <4, <16 or >=16 ms at the planning snapshot.
    pub source_wait: u8,
    /// Fraction of physical slots free before reserving the target, in quarters.
    pub target_free: u8,
    /// Proposed units relative to the finest candidate grain: <=1, <=4 or >4.
    pub block_work: u8,
}

#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64", feature = "metal")
))]
pub(super) mod model {
    use super::*;
    use crate::Placement;
    use std::collections::VecDeque;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::coordinator) enum Expected {
        Accepted,
        Committed,
        NextSourceAdmission,
    }
    struct Sample {
        direction: Placement,
        kind: Expected,
        bucket: ResponseBucket,
        latency: Duration,
        trial: u64,
        censored: bool,
        weight: u8,
    }
    struct Impact {
        direction: Placement,
        bucket: ResponseBucket,
        delta: i128,
        weight: u8,
    }
    /// Integer weights are twice the published weights. Require six full-weight equivalents.
    fn interval<T: Copy + Ord>(mut values: Vec<(T, u8)>) -> Option<([T; 3], usize)> {
        let mass: usize = values.iter().map(|(_, w)| usize::from(*w)).sum();
        if mass < 12 {
            return None;
        }
        values.sort_unstable_by_key(|(x, _)| *x);
        let q = |percent: usize| {
            let rank = (mass * percent).div_ceil(100);
            let mut count = 0;
            values
                .iter()
                .find(|(_, w)| {
                    count += usize::from(*w);
                    count >= rank
                })
                .unwrap()
                .0
        };
        Some(([q(10usize), q(50usize), q(90usize)], values.len()))
    }
    // At a tied timestamp confirmations are counted before right censoring.
    fn survival(mut values: Vec<(Duration, u8, bool)>) -> Option<[Option<Duration>; 3]> {
        let mut risk: usize = values.iter().map(|v| usize::from(v.1)).sum();
        if risk < 12 {
            return None;
        }
        values.sort_unstable_by_key(|v| v.0);
        let mut survival = 1.0;
        let mut result = [None; 3];
        for group in values.chunk_by(|a, b| a.0 == b.0) {
            let mass: usize = group.iter().map(|v| usize::from(v.1)).sum();
            let observed: usize = group
                .iter()
                .filter(|v| !v.2)
                .map(|v| usize::from(v.1))
                .sum();
            survival *= (risk - observed) as f64 / risk as f64;
            for (index, q) in [0.1, 0.5, 0.9].iter().enumerate() {
                if result[index].is_none() && 1.0 - survival + 1e-12 >= *q {
                    result[index] = Some(group[0].0);
                }
            }
            risk -= mass;
        }
        Some(result)
    }
    #[derive(Default)]
    pub(in crate::coordinator) struct Book {
        pub revision: u64,
        samples: VecDeque<Sample>,
        effects: VecDeque<Impact>,
    }
    impl Book {
        #[cfg(test)]
        pub fn predict(
            &self,
            direction: Placement,
            kind: Expected,
            bucket: ResponseBucket,
        ) -> ResponseEstimate {
            self.predict_at(direction, kind, bucket, Duration::from_millis(8))
        }
        pub fn predict_at(
            &self,
            direction: Placement,
            kind: Expected,
            bucket: ResponseBucket,
            horizon: Duration,
        ) -> ResponseEstimate {
            let mut coverage = HorizonCoverage {
                horizon,
                hit: 0,
                miss: 0,
                unknown: 0,
            };
            let mut leaf_samples = 0;
            for pool in [
                ResponsePool::Leaf,
                ResponsePool::SourceWaitPooled,
                ResponsePool::SourceAndDosePooled,
            ] {
                let values: Vec<_> = self
                    .samples
                    .iter()
                    .filter(|s| {
                        s.kind == kind
                            && s.direction == direction
                            && pool.contains(bucket, s.bucket)
                    })
                    .map(|s| (s.latency, s.weight, s.censored))
                    .collect();
                let samples = values.len();
                if pool == ResponsePool::Leaf {
                    leaf_samples = samples;
                }
                let mass: usize = values.iter().map(|v| usize::from(v.1)).sum();
                if pool == ResponsePool::Leaf || mass >= 12 {
                    coverage = HorizonCoverage {
                        horizon,
                        hit: 0,
                        miss: 0,
                        unknown: 0,
                    };
                    for &(at, w, censored) in &values {
                        let group = if !censored && at <= horizon {
                            &mut coverage.hit
                        } else if at >= horizon {
                            &mut coverage.miss
                        } else {
                            &mut coverage.unknown
                        };
                        *group += usize::from(w);
                    }
                }
                if let Some([lower, median, upper]) = survival(values) {
                    return ResponseEstimate {
                        source: pool.source(),
                        pool,
                        coverage,
                        samples,
                        lower,
                        median,
                        upper,
                    };
                }
            }
            ResponseEstimate {
                pool: ResponsePool::Baseline,
                coverage,
                source: EstimateSource::Unknown,
                samples: leaf_samples,
                median: None,
                lower: None,
                upper: None,
            }
        }
        pub fn effect(&self, direction: Placement, bucket: ResponseBucket) -> WaitEffect {
            let mut leaf_samples = 0;
            for pool in [
                ResponsePool::Leaf,
                ResponsePool::SourceWaitPooled,
                ResponsePool::SourceAndDosePooled,
            ] {
                let values: Vec<_> = self
                    .effects
                    .iter()
                    .filter(|s| s.direction == direction && pool.contains(bucket, s.bucket))
                    .map(|s| (s.delta, s.weight))
                    .collect();
                if pool == ResponsePool::Leaf {
                    leaf_samples = values.len();
                }
                if let Some((bounds, samples)) = interval(values) {
                    return WaitEffect {
                        source: pool.source(),
                        pool,
                        samples,
                        interval_ns: Some([bounds[0], bounds[2]]),
                        median_ns: Some(bounds[1]),
                    };
                }
            }
            WaitEffect {
                median_ns: None,
                pool: ResponsePool::Baseline,
                source: EstimateSource::Unknown,
                samples: leaf_samples,
                interval_ns: None,
            }
        }
        pub fn observe_effect(
            &mut self,
            direction: Placement,
            bucket: ResponseBucket,
            delta: i128,
            weight: u8,
        ) {
            if weight == 0 {
                return;
            }
            if self.effects.len() == 256 {
                self.effects.pop_front();
            }
            self.revision += 1;
            self.effects.push_back(Impact {
                direction,
                bucket,
                delta,
                weight,
            });
        }
        #[cfg(test)]
        pub fn record(
            &mut self,
            direction: Placement,
            kind: Expected,
            bucket: ResponseBucket,
            latency: Duration,
            weight: u8,
        ) {
            self.set(
                self.samples.len() as u64 + 1,
                direction,
                kind,
                bucket,
                latency,
                weight,
                false,
            );
        }
        #[allow(clippy::too_many_arguments)]
        pub fn set(
            &mut self,
            trial: u64,
            direction: Placement,
            kind: Expected,
            bucket: ResponseBucket,
            latency: Duration,
            weight: u8,
            censored: bool,
        ) {
            let before = self.samples.len();
            self.samples
                .retain(|s| !(s.trial == trial && s.kind == kind));
            if weight == 0 {
                self.revision += u64::from(self.samples.len() != before);
                return;
            }
            self.revision += 1;
            if self.samples.len() == 512 {
                self.samples.pop_front();
            }
            self.samples.push_back(Sample {
                trial,
                censored,
                direction,
                kind,
                bucket,
                latency,
                weight,
            });
        }
    }

    impl ResponseWindow {
        pub(in crate::coordinator) fn new(
            estimate: ResponseEstimate,
            issued: Duration,
            baseline: Duration,
        ) -> Self {
            let horizon = estimate.upper.unwrap_or(baseline);
            Self {
                estimate,
                deadline: issued.saturating_add(horizon),
                at_deadline: None,
                observed: None,
                status: WindowStatus::Pending,
                weight: 0.,
            }
        }
        pub(in crate::coordinator) fn expire(&mut self, at: Duration) {
            if self.status == WindowStatus::Pending && at >= self.deadline {
                self.status = if self.estimate.upper.is_some() {
                    WindowStatus::Unconfirmed
                } else {
                    WindowStatus::UnknownAtDeadline
                };
                self.at_deadline = Some(self.status);
            }
        }
        pub(in crate::coordinator) fn confirm(&mut self, at: Duration, weight: u8) {
            if self.observed.is_some() {
                return;
            }
            if at > self.deadline {
                self.expire(at);
            }
            self.observed = Some(at);
            self.weight = f32::from(weight) / 2.;
            self.status = if self.estimate.upper.is_some() && at > self.deadline {
                WindowStatus::Late
            } else {
                WindowStatus::Confirmed
            };
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn fallback_preserves_target_capacity_and_censored_coverage() {
            let leaf = ResponseBucket {
                source_wait: 1,
                target_free: 4,
                block_work: 1,
            };
            let mut book = Book::default();
            for seq in 0..10 {
                let delay = if seq < 4 { 10 } else { 50 };
                book.set(
                    seq,
                    Placement::Metal,
                    Expected::Committed,
                    leaf,
                    Duration::from_millis(delay),
                    2,
                    seq >= 4,
                );
                book.observe_effect(Placement::Metal, leaf, seq as i128 - 4, 2);
            }
            let query = |bucket| {
                book.predict_at(
                    Placement::Metal,
                    Expected::Committed,
                    bucket,
                    Duration::from_millis(50),
                )
            };
            let observed = query(leaf);
            assert_eq!(
                (
                    observed.coverage.hit,
                    observed.coverage.miss,
                    observed.coverage.unknown
                ),
                (8, 12, 0)
            );
            assert_eq!(observed.median, None);
            assert_eq!(
                query(ResponseBucket {
                    source_wait: 3,
                    ..leaf
                })
                .pool,
                ResponsePool::SourceWaitPooled
            );
            assert_eq!(
                query(ResponseBucket {
                    block_work: 2,
                    ..leaf
                })
                .pool,
                ResponsePool::SourceAndDosePooled
            );
            let saturated = ResponseBucket {
                target_free: 0,
                ..leaf
            };
            assert_eq!(query(saturated).pool, ResponsePool::Baseline);
            assert_eq!(
                book.effect(Placement::Metal, saturated).pool,
                ResponsePool::Baseline
            );
            assert_eq!(book.effect(Placement::Metal, leaf).median_ns, Some(0));
        }
        #[test]
        fn censored_tail_and_late_revisions() {
            let b = ResponseBucket {
                source_wait: 1,
                target_free: 3,
                block_work: 0,
            };
            let mut book = Book::default();
            for replica in 0..2 {
                for (i, (ms, censor)) in [(20, false), (30, true), (40, false), (50, true)]
                    .into_iter()
                    .enumerate()
                {
                    book.set(
                        replica * 4 + i as u64,
                        Placement::Cpu,
                        Expected::Committed,
                        b,
                        Duration::from_millis(ms),
                        2,
                        censor,
                    );
                }
            }
            let get = |book: &Book| book.predict(Placement::Cpu, Expected::Committed, b);
            assert_eq!(get(&book).median, Some(Duration::from_millis(40)));
            assert_eq!(get(&book).upper, None);
            for id in [3, 7] {
                book.set(
                    id,
                    Placement::Cpu,
                    Expected::Committed,
                    b,
                    Duration::from_millis(70),
                    2,
                    false,
                );
            }
            assert_eq!(get(&book).samples, 8);
            assert_eq!(get(&book).upper, Some(Duration::from_millis(70)));
        }
        #[test]
        fn source_wait_effect_keeps_both_signs_and_excludes_interference() {
            let b = ResponseBucket {
                source_wait: 1,
                target_free: 4,
                block_work: 0,
            };
            let mut book = Book::default();
            for delta in [-20, -15, -10, -5, 0, 3] {
                book.observe_effect(Placement::Cpu, b, delta, 2)
            }
            book.observe_effect(Placement::Cpu, b, 999, 0);
            let e = book.effect(Placement::Cpu, b);
            assert_eq!(e.interval_ns, Some([-20, 3]));
            assert_eq!(e.samples, 6);
            assert_eq!(
                book.effect(
                    Placement::Cpu,
                    ResponseBucket {
                        source_wait: 3,
                        ..b
                    }
                )
                .source,
                EstimateSource::Parent
            );
            assert!(book.effect(Placement::Metal, b).interval_ns.is_none());
        }
        #[test]
        fn windows_and_buckets_do_not_pool_ack_with_commit_or_count_interference() {
            let mut book = Book::default();
            let b = ResponseBucket {
                source_wait: 1,
                target_free: 3,
                block_work: 1,
            };
            let later = ResponseBucket {
                source_wait: 3,
                ..b
            };
            for _ in 0..6 {
                book.record(
                    Placement::Cpu,
                    Expected::Accepted,
                    b,
                    Duration::from_micros(20),
                    2,
                );
            }
            for _ in 0..10 {
                book.record(Placement::Cpu, Expected::Committed, b, Duration::ZERO, 0);
            }
            assert_eq!(
                book.predict(Placement::Metal, Expected::NextSourceAdmission, b)
                    .source,
                EstimateSource::Unknown
            );
            let e = book.predict(Placement::Cpu, Expected::Accepted, b);
            assert_eq!(e.source, EstimateSource::Exact);
            assert_eq!(
                book.predict(Placement::Cpu, Expected::Accepted, later)
                    .source,
                EstimateSource::Parent
            );
            let mut ack = ResponseWindow::new(e, Duration::ZERO, Duration::from_millis(2));
            ack.expire(Duration::from_millis(2));
            assert_eq!(ack.status, WindowStatus::Unconfirmed);
            ack.confirm(Duration::from_millis(2), 1);
            assert_eq!(ack.status, WindowStatus::Late);
            assert_eq!(ack.weight, 0.5);
            let mut commit = ResponseWindow::new(
                book.predict(Placement::Cpu, Expected::Committed, b),
                Duration::ZERO,
                Duration::from_millis(2),
            );
            commit.expire(Duration::from_millis(2));
            assert_eq!(commit.status, WindowStatus::UnknownAtDeadline);
            assert_eq!(commit.observed, None);
        }
    }
}
