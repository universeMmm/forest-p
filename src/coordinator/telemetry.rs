use std::time::Duration;
/// GPU utilization covers this job's measured kernels. Logical I/O rate includes cache hits.
#[derive(Clone, Copy, Debug)]
pub struct ResourceSample {
    pub at: Duration,
    pub interval: Duration,
    pub cpu_host_busy: Option<f64>,
    /// Host busy fraction less this process CPU usage, normalized to all logical CPUs.
    pub external_cpu_estimate: Option<f64>,
    pub gpu_job_busy: Option<f64>,
    pub logical_bytes_per_sec: Option<f64>,
    pub gpu_allocated_bytes: Option<u64>,
    pub gpu_recommended_bytes: Option<u64>,
}
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
pub(super) mod live {
    use super::*;
    use crate::coordinator::JobRun;
    struct Baseline {
        at: Duration,
        ticks: Option<[u32; 4]>,
        process_ns: Option<u128>,
        gpu: u128,
        bytes: u128,
        observed: usize,
    }
    fn process_cpu_ns() -> Option<u128> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return None;
        }
        let usage = unsafe { usage.assume_init() };
        let ns = |t: libc::timeval| t.tv_sec as u128 * 1_000_000_000 + t.tv_usec as u128 * 1000;
        Some(ns(usage.ru_utime) + ns(usage.ru_stime))
    }
    fn host_cpus() -> usize {
        static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *COUNT.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    }
    #[derive(Default)]
    pub(in crate::coordinator) struct Counters {
        pub kernel_ns: u128,
        pub logical_bytes: u128,
        pub gpu_samples: usize,
        previous: Option<Baseline>,
    }
    #[allow(deprecated)]
    fn cpu_ticks() -> Option<[u32; 4]> {
        use std::sync::OnceLock;
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        // mach_host_self returns one send right; retain it for the process lifetime.
        let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
        let mut ticks = [0u32; 4];
        let mut count = libc::HOST_CPU_LOAD_INFO_COUNT;
        let status = unsafe {
            libc::host_statistics(
                host,
                libc::HOST_CPU_LOAD_INFO,
                ticks.as_mut_ptr().cast(),
                &mut count,
            )
        };
        (status == libc::KERN_SUCCESS && count == 4).then_some(ticks)
    }
    impl JobRun<'_> {
        pub(in crate::coordinator) fn sample_resources(&mut self) {
            let Some(run) = &self.automatic else { return };
            let at = run.start.elapsed();
            let c = &mut self.pressure.counters;
            if c.previous
                .as_ref()
                .is_some_and(|b| at - b.at < Duration::from_millis(20))
            {
                return;
            }
            let ticks = cpu_ticks();
            let process_ns = process_cpu_ns();
            let prev = c.previous.replace(Baseline {
                at,
                ticks,
                process_ns,
                gpu: c.kernel_ns,
                bytes: c.logical_bytes,
                observed: c.gpu_samples,
            });
            let mut sample = ResourceSample {
                at,
                interval: Duration::ZERO,
                cpu_host_busy: None,
                external_cpu_estimate: None,
                gpu_job_busy: None,
                logical_bytes_per_sec: None,
                gpu_allocated_bytes: None,
                gpu_recommended_bytes: None,
            };
            if let Some(Baseline {
                at: last,
                ticks: old,
                process_ns: previous_cpu,
                gpu,
                bytes,
                observed,
            }) = prev
            {
                sample.interval = at - last;
                sample.cpu_host_busy = ticks.zip(old).and_then(|(a, b)| {
                    let d: [u64; 4] = std::array::from_fn(|i| u64::from(a[i].wrapping_sub(b[i])));
                    let total: u64 = d.iter().sum();
                    (total > 0).then(|| 1. - d[libc::CPU_STATE_IDLE as usize] as f64 / total as f64)
                });
                sample.external_cpu_estimate = sample
                    .cpu_host_busy
                    .zip(process_ns.zip(previous_cpu))
                    .map(|(host, (now, old))| {
                        (host
                            - now.saturating_sub(old) as f64
                                / (sample.interval.as_nanos() as f64 * host_cpus() as f64))
                            .clamp(0., 1.)
                    });
                if c.gpu_samples != observed {
                    sample.gpu_job_busy = Some(
                        ((c.kernel_ns - gpu) as f64 / sample.interval.as_nanos() as f64).min(1.),
                    );
                }
                if c.logical_bytes > bytes {
                    sample.logical_bytes_per_sec =
                        Some((c.logical_bytes - bytes) as f64 / sample.interval.as_secs_f64());
                }
            }
            if let Some((allocated, recommended)) =
                self.runtime.metal.as_ref().and_then(|m| m.memory_usage())
            {
                sample.gpu_allocated_bytes = Some(allocated);
                sample.gpu_recommended_bytes = Some(recommended);
            }
            run.resources.lock().unwrap().push(sample);
        }
        pub(in crate::coordinator) fn metal_headroom(&self, extent: usize) -> bool {
            let Some(run) = &self.automatic else {
                return true;
            };
            let samples = run.resources.lock().unwrap();
            let Some(sample) = samples.last() else {
                return true;
            };
            if run.start.elapsed().saturating_sub(sample.at) > Duration::from_millis(40) {
                return true;
            }
            let required = match self.spec.as_ref() {
                crate::ComputeSpec::Matrix(m) => extent
                    .saturating_mul(m.a.shape().1.saturating_add(m.b.shape().1))
                    .saturating_mul(4),
                crate::ComputeSpec::Vector(_) => extent.saturating_mul(12),
            };
            sample
                .gpu_allocated_bytes
                .zip(sample.gpu_recommended_bytes)
                .is_none_or(|(used, budget)| used.saturating_add(required as u64) <= budget)
        }
    }
}
