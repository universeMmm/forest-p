//! Cancellable Mach-backed deadlines. A pending reservation consumes no Tokio blocking worker.
use block2::RcBlock;
use dispatch2::{
    _dispatch_source_type_timer, DispatchObject, DispatchQoS, DispatchQueue, DispatchRetained,
    DispatchSource, DispatchTime, GlobalQueueIdentifier, dispatch_source_timer_flags_t,
};
use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

struct Timer(DispatchRetained<DispatchSource>);
impl Drop for Timer {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) async fn wait(deadline: Instant, expired: Option<Arc<AtomicU64>>) {
    static QUEUE: OnceLock<DispatchRetained<DispatchQueue>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
            DispatchQoS::UserInitiated,
        ))
    });
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        // SAFETY: the static timer type takes a zero handle and the documented strict flag.
        let source = Timer(unsafe {
            DispatchSource::new(
                std::ptr::addr_of!(_dispatch_source_type_timer).cast_mut(),
                0,
                dispatch_source_timer_flags_t::DISPATCH_TIMER_STRICT.0 as usize,
                Some(queue),
            )
        });
        let (signal, wake) = tokio::sync::oneshot::channel();
        let signal = Mutex::new(Some(signal));
        let stamp = expired.clone();
        {
            let handler = RcBlock::new(move || {
                let due = Instant::now() >= deadline;
                if due && let Some(stamp) = &stamp {
                    stamp.store(crate::timing::now_ns(), Ordering::Release);
                }
                if let Some(tx) = signal.lock().unwrap().take() {
                    let _ = tx.send(due);
                }
            });
            // SAFETY: Dispatch copies the block. Its captures are owned and synchronized.
            unsafe {
                source
                    .0
                    .set_event_handler_with_block(RcBlock::as_ptr(&handler));
            }
        }
        let delay = deadline.saturating_duration_since(Instant::now());
        let start = DispatchTime::try_from(delay).unwrap_or(DispatchTime::FOREVER);
        source.0.set_timer(start, u64::MAX, 0);
        source.0.activate();
        if wake.await == Ok(true) {
            return;
        }
        // Dispatch permits early delivery; only an elapsed deadline opens the probe.
    }
}
