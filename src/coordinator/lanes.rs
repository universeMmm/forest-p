//! A device waits for its own next ready block independently. Only the job actor
//! grants block identities, updates response windows and commits signed results.
use super::{Backend, JobRun, Runtime, adaptive, automatic};
use crate::{
    JobError,
    timing::{self, ProbeAttempt, ProbeTiming, probe::PlanEvidence},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{sync::OwnedSemaphorePermit, task::JoinSet};

mod tail;

type SourceSlot = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<OwnedSemaphorePermit, JobError>> + Send>,
>;

struct Admission {
    task: usize,
    backend: Backend,
    slot: OwnedSemaphorePermit,
    source_slot: Option<SourceSlot>,
    waited: Duration,
    floor: Duration,
}

mod dot_queue;
impl Runtime {
    fn available(&self, device: Backend, protected: usize) -> Option<OwnedSemaphorePermit> {
        match device {
            Backend::Cpu => self.cpu.try_reserve_above(protected),
            Backend::Metal => self.metal.as_ref()?.try_reserve(),
        }
    }
    async fn slot(&self, device: Backend) -> Result<OwnedSemaphorePermit, JobError> {
        match device {
            Backend::Cpu => self.cpu.reserve().await,
            Backend::Metal => {
                self.metal
                    .as_ref()
                    .ok_or(JobError::Stopped)?
                    .reserve()
                    .await
            }
        }
    }
}

/// A reservation has no authority to mutate the ledger. Dropping the JoinSet on
/// cancellation drops both waiting futures and any undelivered physical permits.
struct HeadWait {
    task: usize,
    started: Instant,
    floor: Duration,
    probe_at: Option<Instant>,
    queued_source: Option<SourceSlot>,
    evidence: Option<ProbeTiming>,
}

// The ticket follows the FIFO request if that same request is promoted or retried.
fn source_request(
    runtime: Arc<Runtime>,
    source: Backend,
    task: usize,
    trace: Option<(Arc<timing::Trace>, Arc<str>, u64)>,
) -> SourceSlot {
    Box::pin(async move {
        let _ticket = trace.as_ref().map(|(t, job, work)| {
            let (demand, log) = match source {
                Backend::Cpu => (&runtime.cpu.demand, &t.cpu_queue),
                Backend::Metal => (&runtime.metal.as_ref().unwrap().demand, &t.queue),
            };
            demand.enter(job.clone(), task, *work, log)
        });
        runtime.slot(source).await
    })
}

async fn wait_head(
    runtime: Arc<Runtime>,
    source: Backend,
    head: HeadWait,
    trace: Option<(Arc<crate::timing::Trace>, Arc<str>, u64)>,
) -> Result<Admission, JobError> {
    let HeadWait {
        task,
        started,
        floor,
        probe_at,
        queued_source,
        mut evidence,
    } = head;
    if let Some(e) = &mut evidence {
        e.first_poll_ns = Some(timing::now_ns());
    }
    let expiry = evidence
        .as_ref()
        .and(probe_at)
        .map(|_| Arc::new(std::sync::atomic::AtomicU64::new(0)));
    let mut retry_stamp = None;
    let target = automatic::other(source);
    let alternate = async {
        let Some(at) = probe_at else {
            return std::future::pending().await;
        };
        automatic::observed_alarm(at, expiry.clone()).await;
        if let Some(e) = &mut evidence {
            e.wake_observed_ns = Some(timing::now_ns());
        }
        match target {
            Backend::Metal => runtime.slot(target).await,
            Backend::Cpu => {
                // Never queue a multi-permit request in front of ordinary CPU work.
                let mut retry = Duration::from_millis(2);
                loop {
                    let free = runtime.cpu.free();
                    let permit = runtime.available(target, runtime.config.workers / 2);
                    if let Some(e) = &mut evidence {
                        e.target_attempts.push(ProbeAttempt {
                            at_ns: timing::now_ns(),
                            free,
                            acquired: permit.is_some(),
                        });
                    }
                    if let Some(slot) = permit {
                        return Ok(slot);
                    }
                    let at = Instant::now() + retry;
                    if let Some(e) = &mut evidence {
                        e.retries.push(timing::RetryWake {
                            planned_ns: timing::now_ns().saturating_add(
                                at.saturating_duration_since(Instant::now()).as_nanos() as u64,
                            ),
                            timer_expired_ns: None,
                            observed_ns: None,
                        });
                        retry_stamp = Some(Arc::new(std::sync::atomic::AtomicU64::new(0)));
                    }
                    automatic::observed_alarm(at, retry_stamp.clone()).await;
                    if let Some(e) = &mut evidence {
                        let event = e.retries.last_mut().unwrap();
                        event.observed_ns = Some(timing::now_ns());
                        event.timer_expired_ns = retry_stamp
                            .take()
                            .map(|s| s.load(std::sync::atomic::Ordering::Acquire))
                            .filter(|&t| t != 0);
                    }
                    retry = (retry * 2).min(Duration::from_millis(16));
                }
            }
        }
    };
    // Keep the FIFO source request alive if the actor returns the alternate permit.
    let mut source_slot = queued_source
        .unwrap_or_else(|| source_request(runtime.clone(), source, task, trace.clone()));
    let (backend, slot) = tokio::select! {
        biased;
        slot = &mut source_slot => (source, slot?),
        slot = alternate => (target, slot?),
    };
    if let (Some(mut record), Some((trace, _, _))) = (evidence, trace.as_ref()) {
        let acquired = timing::now_ns();
        record.cpu_free_at_settlement = runtime.cpu.free();
        if let (Some(stamp), Some(event)) = (retry_stamp, record.retries.last_mut()) {
            let t = stamp.load(std::sync::atomic::Ordering::Acquire);
            event.timer_expired_ns = (t != 0 && t <= acquired).then_some(t);
        }
        if backend == source {
            record.source_acquired_ns = Some(acquired);
        } else {
            record.target_acquired_ns = Some(acquired);
        }
        record.timer_expired_ns = expiry
            .map(|s| s.load(std::sync::atomic::Ordering::Acquire))
            .filter(|&t| t != 0 && t <= acquired);
        trace.probes.lock().unwrap().push(record);
    }
    Ok(Admission {
        task,
        backend,
        slot,
        source_slot: (backend != source).then_some(source_slot),
        waited: started.elapsed(),
        floor,
    })
}

impl JobRun<'_> {
    pub(super) async fn run_lanes(
        &mut self,
        start: usize,
        count: usize,
        window: usize,
    ) -> Result<(), JobError> {
        // A single-device initial plan has one cursor, a mixed plan has two.
        // Neither cursor can claim a block already granted by the ledger.
        if start >= count {
            return Ok(());
        }
        let stride = if self.ledger.mixed() { 2 } else { 1 };
        self.ledger.await_block(start).await?;
        let other_head = if stride == 2 { start + 1 } else { count };
        let mut head = match self.ledger.ready_route(start)? {
            Backend::Cpu => [start, other_head],
            Backend::Metal => [other_head, start],
        };
        // Keep the last (possibly short) GPU block and the current GPU head on its lane.
        // CPU backfill claims the opposite end of the full-width, untouched interval.
        let last_gpu = if stride == 2 && head[1] < count {
            head[1] + (count - 1 - head[1]) / stride * stride
        } else {
            count
        };
        let mut gpu_end = last_gpu;
        let mut waiting = [false; 2];
        let mut wait_started: [Option<Instant>; 2] = [None; 2];
        let mut retry_at = [None; 2];
        let mut reasons = ["preferred_slot_available"; 2];
        let mut queued_source: [Option<SourceSlot>; 2] = [None, None];
        let solo_dot = stride == 1
            && matches!(self.spec.as_ref(), crate::ComputeSpec::Vector(v)
            if v.op == crate::VectorOp::Dot && v.placement == crate::Placement::Cpu);
        let mut requests = JoinSet::new();
        let mut short_wait = dot_queue::CpuQueue::default();
        let mut recovered_cpu = None;
        let mut checks = JoinSet::new();
        // Allow two additional outstanding reports for overlap with authentication.
        // Both reservations and uncommitted grants share this bounded window.
        let window = window.saturating_add(2);
        let mut issued = start;
        let mut stats = [automatic::LaneStats::default(); 2];
        let job: Arc<str> = Arc::from(self.spec.id());
        let margin = Duration::from_nanos(adaptive::SAVINGS_MARGIN_NS);
        while self.ledger.committed_count() < count {
            self.settle_windows();
            if head[1] >= gpu_end && head[1] < last_gpu {
                head[1] = last_gpu;
            }
            let room =
                window.saturating_sub(issued - self.ledger.committed_count() + requests.len());
            let candidate = head[1].saturating_add(stride);
            if stride == 2 && head[0] >= count && candidate < gpu_end && room > 0 {
                let n = self.dispatch_tail(candidate, gpu_end, stride, room).await?;
                gpu_end -= n * stride;
                issued += n;
                stats[1].tail_batches += usize::from(n != 0);
                stats[1].tail_blocks += n;
            }
            let bounds = [count, if head[1] < last_gpu { gpu_end } else { count }];
            let first = usize::from(head[1] < head[0]);
            for lane in [first, 1 - first] {
                let task = head[lane];
                if waiting[lane]
                    || task >= count
                    || issued - self.ledger.committed_count() + requests.len() >= window
                {
                    continue;
                }
                self.ledger.await_block(task).await?;
                let source = self.ledger.ready_route(task)?;
                let recovered = recovered_cpu.take();
                let was_waiting = recovered.is_some();
                let slot = recovered.or_else(|| {
                    if queued_source[lane].is_some() {
                        None
                    } else {
                        self.runtime.available(source, 0)
                    }
                });
                if let Some(slot) = slot {
                    self.pressure.route_reason = Some(if was_waiting {
                        "cpu_fifo_recovered"
                    } else {
                        "preferred_slot_available"
                    });
                    self.record_source_wait(
                        task,
                        source,
                        wait_started[lane].map_or(Duration::ZERO, |t| t.elapsed()),
                    )?;
                    self.dispatch_on(task, source, Some(slot)).await?;
                    head[lane] += stride;
                    wait_started[lane] = None;
                    retry_at[lane] = None;
                    issued += 1;
                    continue;
                }
                let started = *wait_started[lane].get_or_insert_with(Instant::now);
                let competing = self.runtime.activity.concurrent();
                let floor = automatic::floor(competing);
                if solo_dot && !competing && queued_source[lane].is_none() {
                    let evidence = self.trace.as_ref().map(|_| {
                        ProbeTiming::arm(
                            task,
                            source.block_device(),
                            started,
                            floor,
                            None,
                            PlanEvidence {
                                reason: "cpu_fifo_recovered",
                                eligible: self.ledger.ready_prefix(task, stride, bounds[lane]),
                                budget: None,
                                cpu_free: self.runtime.cpu.free(),
                            },
                        )
                    });
                    short_wait.arm(
                        self.runtime.clone(),
                        self.trace.clone(),
                        job.clone(),
                        task,
                        self.spec.work(self.ledger.rows(task)?.len()),
                        evidence,
                    );
                    waiting[lane] = true;
                    continue;
                }
                let eligible = self
                    .ledger
                    .await_probe_prefix(task, stride, bounds[lane])
                    .await?;
                let mut quoted = None;
                let probe_at = if eligible < automatic::MIN_READY {
                    reasons[lane] = "below_ready_minimum";
                    stats[lane].below_ready_minimum += 1;
                    None
                } else {
                    // A transient hold postpones the next probe. The original device
                    // can still win immediately, and the age of the same ready head survives retries.
                    let now = Instant::now();
                    let deferred = if source == Backend::Cpu
                        && !self.metal_headroom(self.ledger.rows(task)?.len())
                    {
                        reasons[lane] = "metal_working_set_pressure";
                        true
                    } else if !self.pressure.health.probes() {
                        reasons[lane] = "switchback_control";
                        true
                    } else if retry_at[lane].is_some() || self.trial.is_some() {
                        reasons[lane] = "trial_or_reservation_pending";
                        stats[lane].trial_or_retry_pending += 1;
                        true
                    } else if !competing && !(task / stride).is_multiple_of(16) {
                        reasons[lane] = "outside_probe_stride";
                        stats[lane].outside_probe_stride += 1;
                        true
                    } else {
                        reasons[lane] = "preferred_slot_recovered";
                        false
                    };
                    let free_fraction = match source {
                        Backend::Cpu => {
                            4 * usize::from(self.runtime.metal.as_ref().unwrap().has_free_slot())
                        }
                        Backend::Metal => 4 * self.runtime.cpu.free() / self.runtime.config.workers,
                    };
                    let budget = self
                        .trial_quote(task, source, floor, free_fraction, 1)?
                        .budget;
                    quoted = Some(budget);
                    let mut earliest = started + floor.max(budget) + margin;
                    if deferred {
                        let base = if solo_dot && queued_source[lane].is_some() {
                            started
                        } else {
                            now
                        };
                        earliest = earliest
                            .max(retry_at[lane].unwrap_or(base + automatic::floor(false) * 4));
                    }
                    Some(
                        self.pressure
                            .next_trial
                            .map_or(earliest, |cooldown| cooldown.max(earliest)),
                    )
                };
                stats[lane].waits += 1;
                stats[lane].probes_armed += usize::from(probe_at.is_some());
                let work = self.spec.work(self.ledger.rows(task)?.len());
                requests.spawn(wait_head(
                    self.runtime.clone(),
                    source,
                    HeadWait {
                        task,
                        started,
                        floor,
                        probe_at,
                        queued_source: queued_source[lane].take(),
                        evidence: self.trace.as_ref().map(|_| {
                            ProbeTiming::arm(
                                task,
                                source.block_device(),
                                started,
                                floor,
                                probe_at,
                                PlanEvidence {
                                    reason: reasons[lane],
                                    eligible,
                                    budget: quoted,
                                    cpu_free: self.runtime.cpu.free(),
                                },
                            )
                        }),
                    },
                    self.trace.clone().map(|trace| (trace, job.clone(), work)),
                ));
                waiting[lane] = true;
            }
            // Fill available slots without waiting for an earlier block to return.
            if issued - self.ledger.committed_count() + requests.len() < window
                && (0..2).any(|lane| head[lane] < count && !waiting[lane])
            {
                continue;
            }
            tokio::select! {
                short = short_wait.next(self.runtime), if short_wait.pending() => {
                    waiting[0] = false;
                    match short? {
                        dot_queue::Receipt::Granted(slot) => {
                            stats[0].waits += 1;
                            stats[0].resumed_on_source += 1;
                            stats[0].short_cpu_recovered += 1;
                            stats[0].longest_wait_us = stats[0].longest_wait_us.max(wait_started[0].unwrap().elapsed().as_micros() as u64);
                            recovered_cpu = Some(slot);
                        }
                        dot_queue::Receipt::Recheck(fifo) => {
                            stats[0].short_cpu_promoted += 1;
                            queued_source[0] = Some(fifo);
                        }
                    }
                }
                done = requests.join_next(), if !requests.is_empty() => {
                    let admission = done.ok_or(JobError::Stopped)?.map_err(|_| JobError::Stopped)??;
                    let Admission {task, backend, slot, source_slot, waited, floor} = admission;
                    let source = self.ledger.ready_route(task)?;
                    let lane = usize::from(source == Backend::Metal);
                    waiting[lane] = false;
                    stats[lane].longest_wait_us = stats[lane].longest_wait_us.max(waited.as_micros() as u64);
                    if source != backend {
                        let free_fraction = match backend {
                            Backend::Metal => 4,
                            Backend::Cpu => 4 * (self.runtime.cpu.free()+1) / self.runtime.config.workers,
                        };
                        let quote = self.trial_quote(task, source, waited, free_fraction, 1)?;
                        let eligible = self.ledger.ready_prefix(task,stride,bounds[lane]);
                        let target_allowed = backend != Backend::Metal || self.metal_headroom(self.ledger.rows(task)?.len());
                        let required_wait = floor.max(quote.budget).saturating_add(margin);
                        let lock = if eligible < automatic::MIN_READY { Err("below_ready_minimum") }
                            else if !target_allowed { Err("metal_working_set_pressure") }
                            else if !self.pressure.health.probes() { Err("switchback_control") }
                            else if self.trial.is_some() { Err("job_trial_in_flight") }
                            else if self.pressure.next_trial.is_some_and(|t| t > Instant::now()) { Err("cooldown") }
                            else if waited < required_wait { Err("updated_target_cost") }
                            else { self.runtime.trials.lock.clone().try_acquire_owned().map_err(|_|"node_trial_in_flight") };
                        let run=self.automatic.as_ref().unwrap();
                        let range = self.ledger.rows(task)?;
                        let decline = |reason| {
                            run.declined.lock().unwrap().push(automatic::DeclinedProbe{
                                task,range:range.clone(),
                                from:source.block_device(),to:backend.block_device(),at:run.start.elapsed(),
                                reason,source_wait:waited,required_wait,response_revision:self.pressure.book.revision,
                                policy_version:self.pressure.health.version,
                            });
                            stats[lane].alternative_declined += 1;
                            queued_source[lane] = source_slot;
                            retry_at[lane] = Some(Instant::now() + automatic::floor(false));
                        };
                        let lock = match lock {
                            Ok(lock)=>lock,
                            Err(reason)=>{decline(reason);continue;}
                        };
                        // Expand only into real target capacity. Keep half the CPU pool available
                        // and leave the untouched suffix ready on its original device.
                        let limit=if self.pressure.health.phase==super::policy::PolicyPhase::Conservative {1}else{(eligible/10).min(usize::from(self.automatic.as_ref().unwrap().decision.trial_rules.max_batch.get()))};
                        let max_out=window.saturating_sub(issued-self.ledger.committed_count()+requests.len());
                        let width=self.ledger.rows(task)?.len();
                        let monitor=self.ledger.monitor.as_ref().unwrap();
                        let ready=[(count.saturating_sub(head[0])).div_ceil(stride),(bounds[1].saturating_sub(head[1])).div_ceil(stride)+usize::from(head[1]<last_gpu && stride==2)];
                        let forecast=super::policy::Forecast{
                            blocks:std::array::from_fn(|i|ready[i]+self.ledger.in_flight[i]),
                            slots:[super::policy::usable_cpu_slots(self.runtime.config.workers,self.runtime.cpu.free()+usize::from(backend==Backend::Cpu),self.ledger.in_flight[0]),1],
                            services:[crate::BlockDevice::Cpu,crate::BlockDevice::Metal].map(|d|monitor.estimate(d,width).map(|c|c.target_cost())),
                            initial_wait:std::array::from_fn(|i|if i==lane{waited}else{Duration::ZERO})
                        };
                        let at=self.automatic.as_ref().unwrap().start.elapsed();
                        if quote.mature() && forecast.compare(at,lane,1,true).saved_ns.is_some_and(|gain| gain <= 0) {
                            decline("no_predicted_finish_gain");
                            continue;
                        }
                        // The target is now selected. Release the unused source reservation before issuing.
                        drop(decline);
                        let mut quote = quote;
                        let mut permits = vec![(task, slot)];
                        let mut withheld = None;
                        let target_slots = if backend == Backend::Metal { 1 } else { limit };
                        let capacity = limit.min(max_out).min(target_slots);
                        for offset in 1..capacity {
                            let estimate = forecast.compare(at, lane, offset + 1, quote.mature());
                            let prior = forecast.compare(at, lane, offset, quote.mature());
                            if estimate.saved_ns.zip(prior.saved_ns).is_some_and(|(new, old)| new <= 0 || new < old) {
                                withheld = Some("diminishing_gain"); break;
                            }
                            let id = task + offset * stride;
                            if self.ledger.ready_route(id)? != source || self.ledger.rows(id)?.len() != width {
                                withheld = Some("incompatible_geometry"); break;
                            }
                            let size_quote = self.trial_quote(task, source, waited, free_fraction, offset + 1)?;
                            if waited < floor.max(size_quote.budget).saturating_add(margin) {
                                withheld = Some("batch_cost"); break;
                            }
                            let Some(slot) = self.runtime.available(backend, self.runtime.config.workers/2) else {
                                withheld = Some("target_capacity"); break;
                            };
                            quote = size_quote;
                            permits.push((id,slot));
                        }
                        if withheld.is_none() && permits.len() < limit {
                            withheld = Some(if capacity == max_out { "execution_window" } else { "target_capacity" });
                        }
                        let known = quote.mature();
                        let members:Vec<_>=permits.iter().map(|(id,_)|*id).collect();
                        self.open_trial(task, source, eligible, waited, floor, quote, lock)?;
                        self.register_batch(task,stride,limit,&members,withheld,(forecast.compare(at,lane,members.len(),known),None))?;
                        stats[lane].rerouted += 1;
                        stats[lane].rerouted_blocks += members.len();
                        for (id,slot) in permits {
                            self.dispatch_on(id,backend,Some(slot)).await?;
                            head[lane]+=stride;issued+=1;
                        }
                        wait_started[lane]=None;retry_at[lane]=None;
                        continue;
                    } else {
                        self.pressure.route_reason=Some(reasons[lane]);
                        stats[lane].resumed_on_source += 1;
                        self.record_source_wait(task, source, waited)?;
                    }
                    self.dispatch_on(task, backend, Some(slot)).await?;
                    head[lane] += stride;
                    issued += 1;
                    wait_started[lane] = None;
                    retry_at[lane] = None;
                }
                checked = checks.join_next(), if !checks.is_empty() => {
                    let (identity,source, verified) = checked.ok_or(JobError::Stopped)?.map_err(|_|JobError::Stopped)?;
                    self.finish_verification(identity,source, verified)?;
                }
                input = self.next_input(), if issued > self.ledger.committed_count() => {
                    let report=self.handle_input(input).await;
                    let report = match report {
                        Err(error) => { self.recover_block(error).await?; continue; }
                        ok => ok?,
                    };
                    if let Some(report) = report {
                        let source = format!("return-T{}-g{}", report.task, report.generation);
                        let grant = self.ledger.report_grant(&report)?;
                        let signer = self.runtime.signer.clone();
                        #[cfg(test)]
                        self.runtime.matrix_mark("verify_begin", Some(report.task));
                        let identity = (report.task, report.generation);
                        if self.inline_report_check(&grant, &report) {
                            let verified = super::results::verify(grant, report, &signer);
                            self.finish_verification(identity,source,verified)?;
                        } else {
                            checks.spawn_blocking(move || {
                                (identity,source,super::results::verify(grant, report, &signer))
                            });
                        }
                    }
                }
            }
        }
        while let Some(check) = checks.join_next().await {
            let (identity, source, verified) = check.map_err(|_| JobError::Stopped)?;
            self.finish_verification(identity, source, verified)?;
        }
        let _ = self.automatic.as_ref().unwrap().lanes.set(stats);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AutoJob, BlockDevice, ComputeResult, Coordinator, CpuConfig, Matrix, Placement};

    #[test]
    #[ignore = "requires a Metal slot and a real Mach deadline"]
    fn physical_probe_with_busy_blocking_pool() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_time()
            .worker_threads(2)
            .max_blocking_threads(1)
            .build()
            .unwrap();
        rt.block_on(async {
            let c = Coordinator::with_metal(CpuConfig {
                workers: 6,
                ..Default::default()
            })
            .await
            .unwrap();
            let held = c.runtime.slot(Backend::Metal).await.unwrap();
            let (in_pool, entered) = tokio::sync::oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                in_pool.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(2)).unwrap();
            });
            entered.await.unwrap();
            let start = Instant::now();
            let deadline = start + Duration::from_millis(4);
            let trace = Arc::new(timing::Trace::default());
            let head = HeadWait {
                task: 0,
                started: start,
                floor: Duration::from_millis(1),
                probe_at: Some(deadline),
                queued_source: None,
                evidence: Some(ProbeTiming::arm(
                    0,
                    BlockDevice::Metal,
                    start,
                    Duration::from_millis(1),
                    Some(deadline),
                    PlanEvidence {
                        reason: "isolated_deadline",
                        eligible: 10,
                        budget: Some(Duration::from_millis(3)),
                        cpu_free: 6,
                    },
                )),
            };
            let late_source = tokio::spawn(async move {
                tokio::time::sleep_until((start + Duration::from_millis(40)).into()).await;
                drop(held);
            });
            let got = wait_head(
                c.runtime.clone(),
                Backend::Metal,
                head,
                Some((trace.clone(), Arc::from("deadline-control"), 1)),
            )
            .await
            .unwrap();
            release.send(()).unwrap();
            blocker.await.unwrap();
            late_source.await.unwrap();
            let evidence = trace.probes.lock().unwrap();
            println!(
                "PROBE_CONTROL {}",
                serde_json::to_string(&evidence[0]).unwrap()
            );
            assert_eq!(got.backend, Backend::Cpu);
            assert!(
                evidence[0].target_acquired_ns.unwrap() >= evidence[0].timer_expired_ns.unwrap()
            );
        });
    }

    #[tokio::test]
    #[ignore = "requires actual M5 reservations"]
    async fn physical_decline_preserves_source_queue_position() {
        let c = Coordinator::with_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        let runtime = c.runtime.clone();
        let held = runtime.slot(Backend::Metal).await.unwrap();
        let started = Instant::now();
        let first = wait_head(
            runtime.clone(),
            Backend::Metal,
            HeadWait {
                task: 0,
                started,
                floor: Duration::ZERO,
                probe_at: Some(started),
                queued_source: None,
                evidence: None,
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(first.backend, Backend::Cpu);
        drop(first.slot);
        let mut later = std::pin::pin!(runtime.slot(Backend::Metal));
        tokio::select! {biased; _=&mut later=>panic!("source is held"), _=std::future::ready(())=>{}}
        drop(held);
        let next = wait_head(
            runtime.clone(),
            Backend::Metal,
            HeadWait {
                task: 0,
                started,
                floor: Duration::ZERO,
                probe_at: None,
                queued_source: first.source_slot,
                evidence: None,
            },
            None,
        );
        let head = tokio::time::timeout(Duration::from_secs(1), next)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(head.backend, Backend::Metal);
        drop(head.slot);
        let _later_slot = tokio::time::timeout(Duration::from_secs(1), later)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires actual M5 reservations"]
    async fn physical_rearms_declined_head() {
        let c = Coordinator::with_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        let cpu = [
            c.runtime.slot(Backend::Cpu).await.unwrap(),
            c.runtime.slot(Backend::Cpu).await.unwrap(),
        ];
        let lock = c.runtime.trials.lock.clone().acquire_owned().await.unwrap();
        let job = AutoJob::matmul(
            "retry-head",
            Matrix::new(12_288, 512, vec![1; 12_288 * 512]).unwrap(),
            Matrix::new(512, 128, vec![2; 512 * 128]).unwrap(),
        );
        let h = c
            .admit_inner(
                job.canonical(),
                tokio::runtime::Handle::current(),
                Some(Instant::now()),
            )
            .unwrap();
        assert_eq!(h.plan().unwrap().selected.placement, Placement::Metal);
        let gpu = c.runtime.slot(Backend::Metal).await.unwrap();
        let mut events = h.subscribe_blocks();
        drop(cpu);
        tokio::time::sleep(Duration::from_millis(90)).await;
        drop(lock);
        let first = tokio::time::timeout(Duration::from_secs(2), events.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!((first.task, first.device), (0, BlockDevice::Cpu));
        drop(gpu);
        let ComputeResult::Matrix(result) = h.wait().await.unwrap() else {
            panic!("matrix")
        };
        assert!(result.matrix.values().iter().all(|&x| x == 1024));
        let declined = h.declined_probes();
        assert!(
            declined
                .iter()
                .any(|p| p.task == 0 && p.reason == "node_trial_in_flight")
        );
        assert_eq!(
            declined.len(),
            h.lane_stats()
                .unwrap()
                .iter()
                .map(|lane| lane.alternative_declined)
                .sum::<usize>()
        );
        let head = &h.reroutes()[0];
        assert!(declined.iter().any(|p| p.task == head.task
            && p.at <= head.issued
            && p.response_revision <= head.response_revision));
    }

    /// Use the same initial placement, open-loop GPU hold and input in both arms.
    /// Delay starts after the real CPU admission receipt, before arithmetic starts.
    #[tokio::test]
    #[ignore = "physical CPU start-delay and independent Metal timestamps"]
    async fn physical_cpu_start_delay() {
        use super::super::response::{
            ResponseBucket, ResponseWindow, WindowStatus,
            model::{Book, Expected},
        };
        let c = Coordinator::with_timed_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        let a = Matrix::new(12_288, 512, vec![1; 12_288 * 512]).unwrap();
        let b = Matrix::new(512, 128, vec![2; 512 * 128]).unwrap();
        type GpuTimes = std::collections::BTreeMap<usize, [u64; 2]>;
        let mut control: Option<(bool, GpuTimes)> = None;
        let mut empirical = Book::default();
        let bucket = ResponseBucket {
            source_wait: 2,
            target_free: 4,
            block_work: 1,
        };
        // Known expectations for the diagnostic observer, independent of the automatic job's cold history.
        for id in 0..6 {
            empirical.set(
                id,
                Placement::Metal,
                Expected::Committed,
                bucket,
                Duration::from_millis(8),
                2,
                false,
            );
        }
        let mut gpu_pairs = Vec::new();
        let mut queue_pairs = Vec::new();
        for round in 0..8 {
            for arm in 0..2 {
                let delayed = (round + arm) % 2 == 1;
                *c.runtime.cpu.start_delay.lock().unwrap() =
                    delayed.then_some((0, Duration::from_millis(500)));
                let cpu_slots = [
                    c.runtime.slot(Backend::Cpu).await.unwrap(),
                    c.runtime.slot(Backend::Cpu).await.unwrap(),
                ];
                let job = AutoJob::matmul(format!("startup-{round}-{arm}"), a.clone(), b.clone());
                let h = c
                    .admit_inner(
                        job.canonical(),
                        tokio::runtime::Handle::current(),
                        Some(Instant::now()),
                    )
                    .unwrap();
                assert_eq!(h.plan().unwrap().selected.placement, Placement::Metal);
                let gpu = c.runtime.slot(Backend::Metal).await.unwrap();
                drop(cpu_slots);
                tokio::time::sleep(Duration::from_millis(45)).await;
                drop(gpu);
                let ComputeResult::Matrix(r) = h.wait().await.unwrap() else {
                    panic!("matrix")
                };
                assert!(r.matrix.values().iter().all(|x| *x == 1024));
                let m = h
                    .reroutes()
                    .into_iter()
                    .find(|m| m.task == 0)
                    .expect("blocked Metal head must move to CPU");
                let ack = m.accepted.unwrap() - m.issued;
                let completed = m.committed.unwrap() - m.issued;
                let mut window = ResponseWindow::new(
                    empirical.predict(Placement::Metal, Expected::Committed, bucket),
                    Duration::ZERO,
                    Duration::from_millis(8),
                );
                if delayed {
                    assert!(
                        completed >= Duration::from_millis(500) && ack < Duration::from_millis(500)
                    );
                    assert!(matches!(
                        m.lock_release,
                        Some((crate::LockRelease::TimedOut, _))
                    ));
                    // Compare the observed timestamp with the preregistered 8ms window.
                    window.deadline = Duration::from_millis(8);
                    window.confirm(completed, 2);
                    assert_eq!(window.status, WindowStatus::Late);
                    empirical.set(
                        6 + round as u64,
                        Placement::Metal,
                        Expected::Committed,
                        bucket,
                        completed,
                        2,
                        false,
                    );
                }
                let timings: GpuTimes = r
                    .timeline
                    .as_ref()
                    .unwrap()
                    .gpu
                    .iter()
                    .filter(|s| s.task >= 4)
                    .filter_map(|s| {
                        s.interval_ns
                            .map(|[a, b]| (s.task, [b - a, a.saturating_sub(s.stages.submit_ns)]))
                    })
                    .collect();
                let mut all: Vec<_> = timings.values().map(|v| v[0]).collect();
                assert!(all.len() >= 4);
                all.sort_unstable();
                let value = all[all.len() / 2];
                if let Some((old_delay, old)) = control.take() {
                    assert_ne!(old_delay, delayed);
                    let (delay, normal) = if delayed {
                        (&timings, &old)
                    } else {
                        (&old, &timings)
                    };
                    let common: Vec<_> = normal.keys().filter(|k| delay.contains_key(k)).collect();
                    assert!(common.len() >= 4);
                    for (idx, out) in [(0, &mut gpu_pairs), (1, &mut queue_pairs)] {
                        let median = |vals: &GpuTimes| {
                            let mut times =
                                common.iter().map(|k| vals[*k][idx]).collect::<Vec<_>>();
                            times.sort_unstable();
                            times[times.len() / 2]
                        };
                        let baseline = median(normal);
                        if baseline > 0 {
                            out.push(median(delay) as f64 / baseline as f64 - 1.);
                        }
                    }
                } else {
                    control = Some((delayed, timings));
                }
                println!(
                    "START_DELAY round={round} delayed={delayed} task={} ack_us={} completion_us={} gpu_kernel_median_ns={} checked={}",
                    m.task,
                    ack.as_micros(),
                    completed.as_micros(),
                    value,
                    r.matrix.values().len()
                );
            }
        }
        assert!(
            empirical
                .predict(Placement::Metal, Expected::Committed, bucket)
                .upper
                .unwrap()
                >= Duration::from_millis(500)
        );
        for (metric, mut pairs) in [("kernel", gpu_pairs), ("submit_to_start", queue_pairs)] {
            pairs.sort_by(f64::total_cmp);
            let interval = pairs.first().zip(pairs.last()).map(|(a, b)| [*a, *b]);
            let equivalent =
                pairs.len() == 8 && interval.is_some_and(|[a, b]| a >= -0.05 && b <= 0.05);
            println!(
                "GPU_NEGATIVE_CONTROL metric={metric} pairs={} band=[-0.05,0.05] interval={interval:?} equivalent={equivalent}",
                pairs.len()
            );
        }
    }

    #[tokio::test]
    #[ignore = "uses real M5 device permits"]
    async fn physical_independent_lanes() {
        let c = Coordinator::with_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        for held in [Backend::Metal, Backend::Cpu] {
            let a = Matrix::new(2051, 512, vec![1; 2051 * 512]).unwrap();
            let b = Matrix::new(512, 32, vec![2; 512 * 32]).unwrap();
            let job = AutoJob::matmul(format!("held-{held:?}"), a, b);
            let h = c
                .admit_inner(
                    job.canonical(),
                    tokio::runtime::Handle::current(),
                    Some(Instant::now()),
                )
                .unwrap();
            assert_eq!(h.plan().unwrap().selected.placement, Placement::Mixed);
            let mut events = h.subscribe_blocks();
            let mut locks = Vec::new();
            for _ in 0..if held == Backend::Cpu { 2 } else { 1 } {
                locks.push(c.runtime.slot(held).await.unwrap());
            }
            let mut early = Vec::new();
            for _ in 0..3 {
                let e = tokio::time::timeout(Duration::from_secs(3), events.recv())
                    .await
                    .expect("peer must commit while the held lane cannot run")
                    .unwrap();
                assert_eq!(e.device, automatic::other(held).block_device());
                assert!(!early.contains(&e.task));
                early.push(e.task);
            }
            drop(locks);
            let ComputeResult::Matrix(r) = h.wait().await.unwrap() else {
                panic!("matrix")
            };
            assert!(r.matrix.values().iter().all(|v| *v == 1024));
            assert_eq!(r.commits.len(), 11);
            assert!(h.reroutes().is_empty());
            let stats = h.lane_stats().unwrap();
            let index = usize::from(held.block_device() == BlockDevice::Metal);
            assert!(stats[index].waits > 0);
            for lane in stats {
                assert_eq!(lane.waits, lane.probes_armed + lane.below_ready_minimum);
                assert_eq!(
                    lane.waits,
                    lane.resumed_on_source + lane.rerouted + lane.alternative_declined
                );
            }
            println!(
                "LANE_CHECK held={held:?} initial=Mixed peer_committed_before_release={early:?} moves=0 final=6CPU/5Metal checked={} lanes={stats:?}",
                r.matrix.values().len()
            );
        }
    }
}

#[cfg(test)]
#[path = "lanes_marginal.rs"]
mod marginal;
