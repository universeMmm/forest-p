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
