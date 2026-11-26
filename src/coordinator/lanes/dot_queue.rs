//! Poll a CPU-preferred scalar job's FIFO with result/control events. A single shared
//! early alarm bounds this cheap wait; a sustained wait keeps the very same FIFO entry.
use super::*;
use std::{future::Future, pin::Pin};

pub(super) enum Receipt {
    Granted(OwnedSemaphorePermit),
    Recheck(SourceSlot),
}

type Alarm = Pin<Box<dyn Future<Output = ()> + Send>>;

#[derive(Default)]
pub(super) struct CpuQueue {
    head: Option<SourceSlot>,
    alarm: Option<(Instant, Alarm)>,
    evidence: Option<(Arc<timing::Trace>, ProbeTiming)>,
}

impl CpuQueue {
    pub fn pending(&self) -> bool {
        self.head.is_some()
    }

    pub fn arm(
        &mut self,
        runtime: Arc<Runtime>,
        trace: Option<Arc<timing::Trace>>,
        job: Arc<str>,
        task: usize,
        work: u64,
        evidence: Option<ProbeTiming>,
    ) {
        debug_assert!(!self.pending());
        self.evidence = trace.clone().zip(evidence);
        self.head = Some(source_request(
            runtime,
            Backend::Cpu,
            task,
            trace.map(|t| (t, job, work)),
        ));
        let now = Instant::now();
        if self.alarm.as_ref().is_none_or(|(at, _)| *at <= now) {
            let at = now + automatic::floor(true);
            self.alarm = Some((at, Box::pin(automatic::alarm(at))));
        }
    }

    pub async fn next(&mut self, runtime: &Runtime) -> Result<Receipt, JobError> {
        let fifo = self.head.as_mut().expect("armed CPU head");
        if let Some((_, e)) = &mut self.evidence {
            e.first_poll_ns.get_or_insert_with(timing::now_ns);
        }
        let alarm = &mut self.alarm.as_mut().expect("armed CPU alarm").1;
        tokio::select! {
            biased;
            result = fifo => {
                self.head.take();
                let permit = result?;
                if let Some((trace, mut e)) = self.evidence.take() {
                    e.source_acquired_ns = Some(timing::now_ns());
                    e.cpu_free_at_settlement = runtime.cpu.free();
                    trace.probes.lock().unwrap().push(e);
                }
                Ok(Receipt::Granted(permit))
            }
            () = alarm => {
                self.alarm = None;
                self.evidence = None;
                Ok(Receipt::Recheck(self.head.take().unwrap()))
            }
        }
    }
}
