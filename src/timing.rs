//! Execution timing for a single Apple Silicon node. Mapped endpoints and host
//! brackets are absolute Mach nanoseconds. Raw GPU counters retain device units.
pub(crate) mod probe;
use crate::coordinator::Grant;
use objc2_metal::MTLDevice;
pub use probe::{ProbeAttempt, ProbeTiming, RetryWake};
use std::{
    ptr::NonNull,
    sync::{Mutex, OnceLock},
};

/// Maximum sampled CPU/GPU offset accepted for a direct comparison.
pub const DIRECT_TOLERANCE_NS: u64 = 250;
pub const CPU_GUARD_NS: u64 = 20_000;
pub const FALLBACK_GUARD_NS: u64 = 10_000;
const WINDOW_PASSES: usize = 4;
const WINDOW_NS: u64 = 250_000_000;

#[allow(deprecated)] // Darwin's host clock; scale its ticks before comparing with Metal's CPU time.
fn mach() -> u64 {
    unsafe { libc::mach_absolute_time() }
}

#[allow(deprecated)]
pub fn timebase() -> (u32, u32) {
    static SCALE: OnceLock<(u32, u32)> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let mut info = libc::mach_timebase_info { numer: 0, denom: 0 };
        assert_eq!(unsafe { libc::mach_timebase_info(&mut info) }, 0);
        assert!(info.numer > 0 && info.denom > 0);
        (info.numer, info.denom)
    })
}

fn ns(ticks: u64) -> u64 {
    let (num, den) = timebase();
    (u128::from(ticks) * u128::from(num) / u128::from(den))
        .try_into()
        .unwrap()
}

/// Host timestamp on the same time axis as a validated Metal counter.
pub fn now_ns() -> u64 {
    ns(mach())
}

fn thread_ns() -> Option<u64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // The out parameter is valid for the duration of the call on this worker.
    (unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0)
        .then(|| t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
}

pub(crate) struct CpuStart {
    outer: u64,
    thread: Option<u64>,
    start: u64,
}
impl CpuStart {
    pub(crate) fn now() -> Self {
        Self {
            outer: now_ns(),
            thread: thread_ns(),
            start: now_ns(),
        }
    }
    pub(crate) fn finish(self, grant: &Grant, trace: &Trace) {
        let end = now_ns();
        let elapsed = thread_ns()
            .zip(self.thread)
            .and_then(|(end, start)| end.checked_sub(start));
        let outer_wall_ns = now_ns() - self.outer;
        let thread_cpu_ns = elapsed.filter(|t| *t > 0 && *t <= outer_wall_ns + CPU_GUARD_NS);
        trace.cpu.lock().unwrap().push(CpuSpan {
            task: grant.task,
            generation: grant.generation,
            worker: std::thread::current().name().unwrap_or("rayon").into(),
            interval_ns: [self.start, end],
            thread_cpu_ns,
            outer_wall_ns,
        });
    }
}

#[derive(Debug)]
pub struct CpuSpan {
    pub task: usize,
    pub generation: u64,
    pub worker: String,
    pub interval_ns: [u64; 2],
    pub thread_cpu_ns: Option<u64>,
    pub outer_wall_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub cpu_ns: u64,
    pub gpu: u64,
    pub host_bracket_ns: [u64; 2],
    pub continuous_ns: u64,
}
unsafe extern "C" {
    fn mach_continuous_time() -> u64;
}
impl Anchor {
    fn sample(device: &wgpu::Device) -> Self {
        let (mut cpu_ns, mut gpu) = (0, 0);
        // This is the same device that issued the pass. Borrow only to sample
        // into two distinct u64s; never modify the native resource.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("Metal-only instance");
        let start = now_ns();
        let continuous_ns = ns(unsafe { mach_continuous_time() });
        unsafe {
            hal.raw_device()
                .sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu_ns), NonNull::from(&mut gpu))
        };
        Self {
            cpu_ns,
            gpu,
            continuous_ns,
            host_bracket_ns: [start, now_ns()],
        }
    }
    fn valid(self) -> bool {
        self.gpu != 0 && (self.host_bracket_ns[0]..=self.host_bracket_ns[1]).contains(&self.cpu_ns)
    }
    fn width(self) -> u64 {
        self.host_bracket_ns[1].saturating_sub(self.host_bracket_ns[0])
    }
    fn same_epoch(self, other: Self) -> bool {
        self.same_host_epoch(other.host_bracket_ns, other.continuous_ns)
    }
    fn same_host_epoch(self, host: [u64; 2], continuous: u64) -> bool {
        // Continuous time includes sleep; Mach uptime excludes it. Compare the
        // two possible offset intervals, allowing one tick for ns rounding.
        let bounds =
            |host: [u64; 2], continuous: u64| host.map(|t| i128::from(continuous) - i128::from(t));
        let [hi, lo] = bounds(self.host_bracket_ns, self.continuous_ns);
        let [other_hi, other_lo] = bounds(host, continuous);
        lo.max(other_lo) <= hi.min(other_hi) + i128::from(tick_ns())
    }
    fn follows(self, first: Self) -> bool {
        self.valid()
            && first.valid()
            && self.cpu_ns > first.cpu_ns
            && self.gpu > first.gpu
            && self.same_epoch(first)
    }
    fn identity(self) -> bool {
        self.valid() && self.cpu_ns.abs_diff(self.gpu) <= DIRECT_TOLERANCE_NS
    }
}
fn tick_ns() -> u64 {
    let (n, d) = timebase();
    u64::from(n).div_ceil(u64::from(d))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockMode {
    Direct,
    Calibrated,
    Unavailable,
}
#[derive(Debug)]
pub struct ClockWindow {
    /// Session probes followed by the closing probe. Adjacent calibrated
    /// passes retain their own brackets when direct comparison is unavailable.
    pub anchors: [Anchor; 3],
    pub mode: ClockMode,
    pub reason: Option<&'static str>,
    pub endpoint_margin_ns: u64,
}
/// Host Mach endpoints for one physical GPU pass, keyed by its first logical task.
#[derive(Debug, Default)]
pub struct MetalStages {
    pub tasks: Vec<usize>,
    pub prepare_ns: u64,
    pub encoded_ns: u64,
    pub submit_ns: u64,
    pub submitted_ns: u64,
    /// Result bytes copied to the host and unmapped, before resolving timing queries.
    pub read_ns: u64,
}

#[derive(Debug)]
pub struct GpuSpan {
    pub task: usize,
    pub generation: u64,
    pub stages: MetalStages,
    pub raw_gpu: [u64; 2],
    pub host_bracket_ns: [u64; 2],
    pub window: usize,
    pub interval_ns: Option<[u64; 2]>,
    pub reason: Option<&'static str>,
}
#[derive(Debug)]
pub struct QueueWait {
    /// Observed under the executor demand lock before this ticket was inserted.
    pub foreign_waiting_at_entry: bool,
    pub task: usize,
    pub work: u64,
    pub interval_ns: [u64; 2],
}

#[derive(Default, Debug)]
/// Per-job evidence; join spans to commits by task and generation. An absent
/// GPU interval retains the raw sample and its rejection reason.
pub struct Timeline {
    pub probes: Vec<ProbeTiming>,
    /// Waiting for a Metal execution slot.
    pub queue: Vec<QueueWait>,
    pub cpu_queue: Vec<QueueWait>,
    pub decisions: Vec<crate::DispatchDecision>,
    /// Realized worker service through sealing; same scope used by the cost model.
    pub completed_services: Vec<crate::ServiceSample>,
    pub cpu: Vec<CpuSpan>,
    pub gpu: Vec<GpuSpan>,
    pub windows: Vec<ClockWindow>,
}
pub(crate) struct TimedDispatch {
    pub trace: Option<std::sync::Arc<Trace>>,
    pub reservation: Option<tokio::sync::OwnedSemaphorePermit>,
}

#[derive(Default)]
struct Services {
    latest: [Option<crate::ServiceSample>; 2],
    completed: Vec<crate::ServiceSample>,
}

#[derive(Default)]
pub(crate) struct Trace {
    pub(crate) probes: Mutex<Vec<ProbeTiming>>,
    pub(crate) queue: Mutex<Vec<QueueWait>>,
    pub(crate) cpu_queue: Mutex<Vec<QueueWait>>,
    services: Mutex<Services>,
    active_gpu: Mutex<Option<(usize, u64, u64)>>,
    cpu: Mutex<Vec<CpuSpan>>,
    clock: Mutex<Session>,
}
#[derive(Default)]
struct Session {
    first: Option<[Anchor; 2]>,
    pending: Vec<GpuSpan>,
    gpu: Vec<GpuSpan>,
    windows: Vec<ClockWindow>,
}
pub(crate) struct CpuWaitHistory {
    pub samples: usize,
    pub p25: Option<u64>,
    /// Quiet prefix followed by at least three contended admissions (oldest to newest).
    pub onset: Option<(usize, u64)>,
}

/// Scoped to the Metal worker holding its physical permit, including error unwinding.
pub(crate) struct ActiveGpu<'a>(&'a Trace);
impl Drop for ActiveGpu<'_> {
    fn drop(&mut self) {
        self.0.active_gpu.lock().unwrap().take();
    }
}

impl Trace {
    pub(crate) fn start_gpu(&self, task: usize, work: u64, start: u64) -> ActiveGpu<'_> {
        *self.active_gpu.lock().unwrap() = Some((task, work, start));
        ActiveGpu(self)
    }

    pub(crate) fn active_gpu(&self) -> Option<(usize, u64, u64)> {
        *self.active_gpu.lock().unwrap()
    }

    pub(crate) fn record_service(&self, device: usize, sample: crate::ServiceSample) {
        let mut services = self.services.lock().unwrap();
        services.latest[device] = Some(sample);
        services.completed.push(sample);
    }

    /// Use only completed FIFO admissions in this job that were observable at the snapshot.
    pub(crate) fn recent_cpu_waits(&self, work: u64, now: u64, max_age: u64) -> CpuWaitHistory {
        let log = self.cpu_queue.lock().unwrap();
        let mut times = [0; 8];
        let mut contended = [false; 8];
        let mut n = 0;
        for q in log.iter().rev().take(8) {
            let [start, end] = q.interval_ns;
            if q.work == work && end <= now && now - end <= max_age {
                times[n] = end - start;
                contended[n] = q.foreign_waiting_at_entry;
                n += 1;
            }
        }
        let tail = contended[..n].iter().take_while(|p| **p).count();
        let onset = if tail >= 3 && tail < n && !contended[tail..n].contains(&true) {
            times[..tail].sort_unstable();
            Some((tail, times[(tail - 1) / 4]))
        } else {
            None
        };
        times[..n].sort_unstable();
        CpuWaitHistory {
            samples: n,
            p25: (n >= 3).then(|| times[(n - 1) / 4]),
            onset,
        }
    }

    pub(crate) fn latest_services(&self) -> [Option<crate::ServiceSample>; 2] {
        self.services.lock().unwrap().latest
    }

    // One Metal semaphore permit covers start..end. Each job owns its session.
    pub(crate) fn begin(&self, device: &wgpu::Device) -> u64 {
        let mut s = self.clock.lock().unwrap();
        if s.first.is_some_and(|a| {
            let start = now_ns();
            let continuous = ns(unsafe { mach_continuous_time() });
            let end = now_ns();
            end.saturating_sub(a[1].cpu_ns) >= WINDOW_NS
                || !a[1].same_host_epoch([start, end], continuous)
        }) {
            s.close(Anchor::sample(device));
        }
        if s.first.is_none() {
            let a = Anchor::sample(device);
            std::thread::sleep(std::time::Duration::from_micros(50));
            s.first = Some([a, Anchor::sample(device)]);
        }
        now_ns()
    }
    pub(crate) fn end(
        &self,
        device: &wgpu::Device,
        grant: &Grant,
        raw: [u64; 2],
        stages: MetalStages,
    ) {
        let end = now_ns();
        let mut s = self.clock.lock().unwrap();
        s.pending.push(GpuSpan {
            task: grant.task,
            generation: grant.generation,
            raw_gpu: raw,
            host_bracket_ns: [stages.submit_ns, end],
            stages,
            window: 0,
            interval_ns: None,
            reason: None,
        });
        let [a, b] = s.first.expect("begin precedes end");
        if !direct_pair(a, b)
            || s.pending.len() >= WINDOW_PASSES
            || end.saturating_sub(b.cpu_ns) >= WINDOW_NS
        {
            s.close(Anchor::sample(device));
        }
    }
    pub(crate) fn finish(&self, device: &wgpu::Device) -> Timeline {
        let mut s = self.clock.lock().unwrap();
        if s.first.is_some() {
            s.close(Anchor::sample(device));
        }
        Timeline {
            probes: std::mem::take(&mut *self.probes.lock().unwrap()),
            decisions: Vec::new(),
            completed_services: std::mem::take(&mut self.services.lock().unwrap().completed),
            cpu_queue: std::mem::take(&mut *self.cpu_queue.lock().unwrap()),
            queue: std::mem::take(&mut *self.queue.lock().unwrap()),
            cpu: std::mem::take(&mut *self.cpu.lock().unwrap()),
            gpu: std::mem::take(&mut s.gpu),
            windows: std::mem::take(&mut s.windows),
        }
    }
}
fn direct_pair(a: Anchor, b: Anchor) -> bool {
    b.follows(a) && a.identity() && b.identity()
}

impl Session {
    fn close(&mut self, end: Anchor) {
        let [probe, start] = self.first.take().unwrap();
        let max_bracket = probe.width().max(start.width()).max(end.width());
        let direct = direct_pair(probe, start);
        let (mode, reason, margin) = if !end.follows(start) || !start.follows(probe) {
            (
                ClockMode::Unavailable,
                Some("invalid anchor, clock reset or sleep transition"),
                0,
            )
        } else if direct && end.identity() && end.cpu_ns - start.cpu_ns <= WINDOW_NS {
            (
                ClockMode::Direct,
                None,
                DIRECT_TOLERANCE_NS + tick_ns() + max_bracket,
            )
        } else if (direct && !end.identity()) || self.pending.len() != 1 {
            // A failed closing check invalidates the whole unanchored batch.
            (
                ClockMode::Unavailable,
                Some("direct clock changed or verification expired within batch"),
                0,
            )
        } else {
            // Accept stable nanosecond-rate clocks with a different epoch.
            // Reject a step between probes or across the measured pass.
            let before_skew = (start.cpu_ns - probe.cpu_ns).abs_diff(start.gpu - probe.gpu);
            let skew = (end.cpu_ns - start.cpu_ns).abs_diff(end.gpu - start.gpu);
            if before_skew.max(skew) > FALLBACK_GUARD_NS {
                (
                    ClockMode::Unavailable,
                    Some("unstable clock rate or offset"),
                    0,
                )
            } else {
                (
                    ClockMode::Calibrated,
                    Some("direct qualification unavailable; per-pass calibration"),
                    FALLBACK_GUARD_NS + max_bracket + skew.max(before_skew),
                )
            }
        };
        let index = self.windows.len();
        self.windows.push(ClockWindow {
            anchors: [probe, start, end],
            mode,
            reason,
            endpoint_margin_ns: margin,
        });
        for mut span in self.pending.drain(..) {
            let [x, y] = span.raw_gpu;
            span.window = index;
            if mode == ClockMode::Unavailable {
                span.reason = reason;
            } else if x == 0 || x >= y || x < start.gpu || y > end.gpu {
                span.reason = Some("invalid or unbracketed GPU endpoints");
            } else {
                let mapped = if mode == ClockMode::Direct {
                    [x, y]
                } else {
                    [x, y].map(|t| {
                        start.cpu_ns
                            + ((u128::from(t - start.gpu) * u128::from(end.cpu_ns - start.cpu_ns))
                                / u128::from(end.gpu - start.gpu))
                                as u64
                    })
                };
                let [lo, hi] = span.host_bracket_ns;
                if lo.saturating_sub(margin) <= mapped[0]
                    && mapped[0] < mapped[1]
                    && mapped[1] <= hi.saturating_add(margin)
                {
                    span.interval_ns = Some(mapped);
                } else {
                    span.reason = Some("mapped endpoints outside host submission window");
                }
            }
            self.gpu.push(span);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metal_slot_owner_is_scoped_to_its_job_and_worker() {
        let a = Trace::default();
        let b = Trace::default();
        {
            let _guard = a.start_gpu(17, 100, 2_000);
            assert_eq!(a.active_gpu(), Some((17, 100, 2_000)));
            assert_eq!(b.active_gpu(), None);
        }
        assert_eq!(a.active_gpu(), None);
    }

    fn anchor(cpu: u64, offset: u64) -> Anchor {
        Anchor {
            cpu_ns: cpu,
            gpu: cpu + offset,
            continuous_ns: cpu + 500,
            host_bracket_ns: [cpu - 2, cpu + 2],
        }
    }
    fn span(task: usize, offset: u64) -> GpuSpan {
        GpuSpan {
            task,
            generation: 1,
            stages: Default::default(),
            raw_gpu: [12_000 + offset, 16_000 + offset],
            host_bracket_ns: [11_000, 17_000],
            window: 0,
            interval_ns: None,
            reason: None,
        }
    }
    fn session(offset: u64) -> Session {
        Session {
            first: Some([anchor(4_000, offset), anchor(10_000, offset)]),
            pending: vec![span(0, offset)],
            ..Session::default()
        }
    }
    #[test]
    fn idle_admissions_do_not_cap_the_next_pressure_episode() {
        let trace = Trace::default();
        for (task, wait) in [1, 1, 1, 1, 1, 6040, 5990, 11170].into_iter().enumerate() {
            let start = 20_000 * task as u64;
            trace.cpu_queue.lock().unwrap().push(QueueWait {
                task,
                work: 100,
                interval_ns: [start, start + wait],
                foreign_waiting_at_entry: task >= 5,
            });
        }
        let history = trace.recent_cpu_waits(100, 160_000, 160_000);
        assert_eq!(
            (history.samples, history.p25, history.onset),
            (8, Some(1), Some((3, 5990)))
        );
        trace.cpu_queue.lock().unwrap()[0].foreign_waiting_at_entry = true;
        assert_eq!(trace.recent_cpu_waits(100, 160_000, 160_000).onset, None);
    }

    #[test]
    fn wait_quote_uses_recent_comparable_completed_admissions() {
        let trace = Trace::default();
        let sample = |task, work, left, right| QueueWait {
            foreign_waiting_at_entry: task != 2,
            task,
            work,
            interval_ns: [left, right],
        };
        trace.cpu_queue.lock().unwrap().extend([
            sample(0, 100, 0, 10),
            sample(1, 100, 74, 80),
            sample(2, 100, 83, 87),
            sample(3, 500, 86, 90),
            sample(4, 100, 89, 91),
            sample(5, 100, 91, 101),
        ]);
        let history = trace.recent_cpu_waits(100, 100, 20);
        assert_eq!(
            (history.samples, history.p25, history.onset),
            (3, Some(2), None)
        );
        assert_eq!(trace.recent_cpu_waits(100, 100, 10).p25, None);
    }

    #[test]
    fn direct_uses_raw_endpoints_even_with_small_anchor_offset() {
        let mut s = session(100);
        s.close(anchor(20_000, 100));
        assert_eq!(s.windows[0].mode, ClockMode::Direct);
        assert_eq!(s.gpu[0].interval_ns, Some([12_100, 16_100]));
    }
    #[test]
    fn shifted_clock_interpolates_the_actual_pass_pair() {
        let mut s = session(10_000);
        s.close(anchor(20_000, 10_000));
        assert_eq!(s.windows[0].mode, ClockMode::Calibrated);
        assert_eq!(s.gpu[0].interval_ns, Some([12_000, 16_000]));
    }
    #[test]
    fn bad_closing_probe_invalidates_all_pending_then_next_window_can_recover() {
        let mut s = session(0);
        s.pending.push(span(1, 0));
        s.close(anchor(20_000, 5_000));
        assert!(
            s.gpu
                .iter()
                .all(|g| g.interval_ns.is_none() && g.reason.is_some())
        );
        s.first = Some([anchor(25_000, 5_000), anchor(26_000, 5_000)]);
        let mut next = span(2, 5_000);
        next.raw_gpu = [32_000, 34_000];
        next.host_bracket_ns = [26_000, 30_000];
        s.pending.push(next);
        s.close(anchor(35_000, 5_000));
        assert_eq!(s.windows[1].mode, ClockMode::Calibrated);
        assert_eq!(s.gpu[2].interval_ns, Some([27_000, 29_000]));
    }
    #[test]
    fn missing_anchors_reset_sleep_and_bad_counters_never_invent_intervals() {
        let normal = anchor(20_000, 0);
        let mut wake = normal;
        wake.continuous_ns += 1_000_000;
        let mut missing = normal;
        missing.gpu = 0;
        let mut outside = normal;
        outside.cpu_ns += 1_000;
        for end in [wake, missing, outside, anchor(10_000, 0)] {
            let mut s = session(0);
            s.close(end);
            assert_eq!(s.windows[0].mode, ClockMode::Unavailable);
            assert!(s.gpu[0].interval_ns.is_none());
        }
        for raw in [[0, 0], [16_000, 12_000], [1, 200], [17_500, 18_000]] {
            let mut s = session(0);
            s.pending[0].raw_gpu = raw;
            s.close(normal);
            assert!(s.gpu[0].interval_ns.is_none() && s.gpu[0].reason.is_some());
        }
    }
    #[test]
    fn expired_multi_pass_window_is_not_direct() {
        let mut s = session(0);
        s.pending.push(span(1, 0));
        s.close(anchor(20_000 + WINDOW_NS, 0));
        assert_eq!(s.windows[0].mode, ClockMode::Unavailable);
    }
}
