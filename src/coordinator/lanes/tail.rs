//! When the CPU lane is exhausted, compare the two devices' remaining completion times
//! before arming another per-block wait on Metal. The source keeps its own physical slot.
use super::*;
use crate::coordinator::policy::{FinishEstimate, Forecast, PolicyPhase, TailForecast};

fn best_batch(forecast: &Forecast, limit: usize, at: Duration) -> Option<(usize, FinishEstimate)> {
    let mut best = None;
    let mut gain = i128::from(adaptive::SAVINGS_MARGIN_NS);
    for n in 1..=limit {
        let estimate = forecast.compare(at, 1, n, false);
        if let Some(saved) = estimate.saved_ns
            && saved > gain
        {
            gain = saved;
            best = Some((n, estimate));
        }
    }
    best
}

impl JobRun<'_> {
    pub(super) async fn dispatch_tail(
        &mut self,
        first: usize,
        end: usize,
        stride: usize,
        room: usize,
    ) -> Result<usize, JobError> {
        // A competing job keeps half of the CPU pool available. In a single-job
        // scope retain an ingress slot for new work.
        let workers = self.runtime.config.workers;
        let epoch = self.runtime.activity.epoch();
        let competing = self.runtime.activity.concurrent();
        let protected = if competing {
            workers / 2
        } else {
            usize::from(workers > 1)
        };
        let cpu_free = self.runtime.cpu.free();
        if cpu_free <= workers / 2
            || cpu_free <= protected
            || self.trial.is_some()
            || !self.pressure.health.probes()
            || self
                .pressure
                .next_trial
                .is_some_and(|next| Instant::now() < next)
        {
            return Ok(0);
        }
        let ready = self.ledger.ready_prefix(first, stride, end);
        if ready != (end - first).div_ceil(stride) {
            return Ok(0);
        }
        let run = self.automatic.as_ref().unwrap();
        let max_batch = if self.pressure.health.phase == PolicyPhase::Conservative {
            1
        } else {
            usize::from(run.decision.trial_rules.max_batch.get())
        };
        let limit = (ready / 10)
            .min(max_batch)
            .min(room)
            .min(cpu_free - protected);
        if limit == 0 {
            return Ok(0);
        }
        let width = self.ledger.rows(first)?.len();
        let monitor = self.ledger.monitor.as_ref().unwrap();
        let [Some(cpu), Some(gpu)] = [crate::BlockDevice::Cpu, crate::BlockDevice::Metal]
            .map(|device| monitor.estimate(device, width))
        else {
            return Ok(0);
        };
        let costs = [cpu.target_cost(), gpu.target_cost()];
        let outstanding = self.ledger.in_flight;
        let pending = [0, ready + 2]; // GPU head and terminal block are outside the candidate interval.
        let forecast_for = |free: usize| Forecast {
            blocks: [outstanding[0], pending[1] + outstanding[1]],
            slots: [
                super::super::policy::usable_cpu_slots(
                    workers - protected,
                    free.saturating_sub(protected),
                    outstanding[0],
                ),
                1,
            ],
            services: costs.map(Some),
            initial_wait: [Duration::ZERO; 2],
        };
        let forecast = forecast_for(cpu_free);
        let at = run.start.elapsed();
        let Some((proposed, _)) = best_batch(&forecast, limit, at) else {
            return Ok(0);
        };
        let Ok(lock) = self.runtime.trials.lock.clone().try_acquire_owned() else {
            return Ok(0);
        };
        let gpu_free = self.runtime.metal.as_ref().unwrap().has_free_slot();
        if gpu_free {
            return Ok(0);
        }
        let mut slots = Vec::with_capacity(proposed);
        let mut members = Vec::with_capacity(proposed);
        let mut first_reserved = None;
        for id in (first..end).step_by(stride).rev().take(proposed) {
            if self.ledger.ready_route(id)? != Backend::Metal
                || self.ledger.rows(id)?.len() != width
            {
                break;
            }
            let Some(slot) = self.runtime.available(Backend::Cpu, protected) else {
                break;
            };
            first_reserved.get_or_insert_with(timing::now_ns);
            slots.push(slot);
            members.push(id);
        }
        let free_at_grant = cpu_free.min(self.runtime.cpu.free() + slots.len());
        if self.runtime.activity.epoch() != epoch
            || free_at_grant <= workers / 2
            || self.runtime.metal.as_ref().unwrap().has_free_slot()
        {
            return Ok(0);
        }
        let forecast = forecast_for(free_at_grant);
        let Some((n, estimate)) = best_batch(&forecast, slots.len(), at) else {
            return Ok(0);
        };
        slots.truncate(n);
        members.truncate(n);
        members.reverse();
        let task = members[0];
        let snapshot = TailForecast {
            unissued: pending,
            protected_cpu: protected,
            competing,
            first_candidate: first,
            outstanding,
            free_slots: [free_at_grant, 0],
            usable_slots: forecast.slots,
            service_ns: costs.map(|t| t.as_nanos() as u64),
            samples: [cpu.samples, gpu.samples],
            cpu_reserved_ns: first_reserved.unwrap(),
        };
        let quote = self.trial_quote(
            task,
            Backend::Metal,
            Duration::ZERO,
            4 * free_at_grant / workers,
            n,
        )?;
        self.open_trial(
            task,
            Backend::Metal,
            ready,
            Duration::ZERO,
            Duration::ZERO,
            quote,
            lock,
        )?;
        self.register_batch(
            task,
            stride,
            proposed,
            &members,
            (n < proposed).then_some("tail_revalidated"),
            (estimate, Some(snapshot)),
        )?;
        self.pressure.route_reason = Some("tail_finish_gain");
        for (id, slot) in members.into_iter().zip(slots) {
            self.dispatch_on(id, Backend::Cpu, Some(slot)).await?;
        }
        self.pressure.route_reason = None;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finish_gain_needs_local_costs_and_includes_uncommitted_cpu_work() {
        let ms = Duration::from_millis;
        let mut f = Forecast {
            blocks: [0, 12],
            slots: [3, 1],
            services: [Some(ms(9)), Some(ms(1))],
            initial_wait: [Duration::ZERO; 2],
        };
        assert_eq!(best_batch(&f, 5, ms(8)).unwrap().0, 3);
        f.blocks[0] = 3;
        assert!(best_batch(&f, 5, ms(8)).is_none());
        f.blocks[0] = 0;
        f.slots[0] = 1;
        assert_eq!(best_batch(&f, 5, ms(8)).unwrap().0, 1);
        f.services[0] = None;
        assert!(best_batch(&f, 5, ms(8)).is_none());
    }
}
