//! Outcome labels keep per-expectation reliability separate from a job-wide speedup estimate.
use super::{Reroute, response::WindowStatus};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrialDiagnosis {
    Observing,
    Confirmed,
    Mixed,
    Late,
    Unconfirmed,
    UnknownLatency,
    Missing,
    Interference,
    ProxyDisagrees,
}
impl Reroute {
    pub fn diagnosis(&self) -> TrialDiagnosis {
        use TrialDiagnosis as D;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if self
            .gpu_wait
            .is_some_and(|s| s.verdict == "proxy_disagrees")
        {
            return D::ProxyDisagrees;
        }
        let w = &self.commit_window;
        if w.observed.is_some() && w.weight == 0. {
            return D::Interference;
        }
        if self.ack_window.observed.is_some()
            && self.ack_window.weight > 0.
            && (w.status == WindowStatus::Late
                || self
                    .source_probe
                    .as_ref()
                    .is_some_and(|s| s.difference_ns < -250_000 && self.source_window.weight > 0.))
        {
            return D::Mixed;
        }
        match w.status {
            WindowStatus::Pending => D::Observing,
            WindowStatus::Late => D::Late,
            WindowStatus::Confirmed => D::Confirmed,
            WindowStatus::Unconfirmed => D::Unconfirmed,
            WindowStatus::UnknownAtDeadline => D::UnknownLatency,
            WindowStatus::Missing => D::Missing,
        }
    }
}
/// Import paired measurements only after matching workload, external replay and the changed action.
/// A single unpaired submit-to-wait time contributes to coverage only.
pub struct CalibrationSample<'a> {
    pub estimate: &'a super::policy::FinishEstimate,
    pub evidence: Option<PairedTime>,
}
#[derive(Clone, Copy)]
pub struct PairedTime {
    pub original: std::time::Duration,
    pub alternative: std::time::Duration,
}
#[derive(Clone, Debug, Default)]
pub struct CalibrationGroup {
    pub total: usize,
    pub unattributable: usize,
    pub measured_savings_ns: Vec<i128>,
    pub prediction_errors_ns: Vec<i128>,
}
pub fn summarize_calibration<'a>(
    samples: impl IntoIterator<Item = CalibrationSample<'a>>,
) -> std::collections::BTreeMap<(&'static str, Option<&'static str>), CalibrationGroup> {
    let mut groups = std::collections::BTreeMap::<_, CalibrationGroup>::new();
    for sample in samples {
        let e = sample.estimate;
        let group = groups.entry((e.confidence, e.missing)).or_default();
        group.total += 1;
        if let Some(pair) = sample.evidence {
            let gain = pair.original.as_nanos() as i128 - pair.alternative.as_nanos() as i128;
            group.measured_savings_ns.push(gain);
            if let Some(predicted) = e.saved_ns {
                group.prediction_errors_ns.push(predicted - gain);
            }
        } else {
            group.unattributable += 1;
        }
    }
    groups
}
#[test]
fn unattributable_times_only_contribute_to_coverage() {
    use std::time::Duration;
    let ms = Duration::from_millis;
    let e = super::policy::FinishEstimate::from_plans(Some(ms(8)), Some(ms(5)), true);
    let groups = summarize_calibration([
        CalibrationSample {
            estimate: &e,
            evidence: None,
        },
        CalibrationSample {
            estimate: &e,
            evidence: Some(PairedTime {
                original: ms(5),
                alternative: ms(7),
            }),
        },
    ]);
    let g = &groups[&("high", None)];
    assert_eq!((g.total, g.unattributable), (2, 1));
    assert_eq!(g.measured_savings_ns, [-2_000_000]);
    assert_eq!(g.prediction_errors_ns, [5_000_000]);
}

/// One predeclared held-out observation for the same operator, device pair, bucket and expectation.
/// job and decision together identify one intervention, regardless of the number of member blocks.
pub struct HeldOutResidual<'a> {
    pub job: &'a str,
    pub decision: u64,
    pub observed_ns: i128,
    pub predicted_ns: i128,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitReview {
    pub observations: usize,
    pub above: usize,
    pub below: usize,
    pub candidate: bool,
}
/// Offline review of a frozen bucket. Only an independent validation set can justify a new configuration.
pub fn review_bucket_split<'a>(
    samples: impl IntoIterator<Item = HeldOutResidual<'a>>,
    tolerance_ns: u128,
) -> Result<SplitReview, &'static str> {
    let mut ids = std::collections::HashSet::new();
    let (mut above, mut below) = (0, 0);
    for sample in samples {
        if !ids.insert((sample.job, sample.decision)) {
            return Err("duplicate held-out intervention");
        }
        if sample.observed_ns.abs_diff(sample.predicted_ns) > tolerance_ns {
            if sample.observed_ns > sample.predicted_ns {
                above += 1;
            } else {
                below += 1;
            }
        }
    }
    let observations = ids.len();
    Ok(SplitReview {
        observations,
        above,
        below,
        candidate: observations >= 10
            && (above.max(below) as u128) * 10 > (observations as u128) * 7,
    })
}

#[test]
fn held_out_split_requires_more_than_seventy_percent_and_ten_independent_observations() {
    let review = |n, k| {
        review_bucket_split(
            (0..n).map(|i| HeldOutResidual {
                job: "holdout",
                decision: i,
                predicted_ns: 10,
                observed_ns: if i < k { 12 } else { 11 },
            }),
            1,
        )
        .unwrap()
    };
    assert!(!review(9, 9).candidate);
    assert!(!review(10, 7).candidate);
    assert!(review(10, 8).candidate);
    assert!(
        review_bucket_split(
            (0..2).map(|_| HeldOutResidual {
                job: "dup",
                decision: 7,
                observed_ns: 5,
                predicted_ns: 0
            }),
            0
        )
        .is_err()
    );
}
