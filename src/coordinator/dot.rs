//! An issued Metal pass is atomic. Automatic jobs reconsider unissued dot blocks at pass boundaries.
//! CPU grants use the regular bounded worker pool while the GPU pass is in flight.
use super::*;
use crate::Placement;
use std::ops::Range;

impl JobRun<'_> {
    pub(super) async fn run_metal_dot(&mut self) -> Result<(), JobError> {
        let ComputeSpec::Vector(s) = self.spec.as_ref() else {
            return Err(JobError::Incomplete);
        };
        let mixed = s.placement == Placement::Mixed;
        let metal = self
            .runtime
            .metal
            .as_ref()
            .ok_or(JobError::Stopped)?
            .clone();
        let stride = if mixed { 2 } else { 1 };
        let tile = metal.dot_batch_size(s.chunk_len) * stride;
        let count = self.ledger.task_count();
        let mut cursor = 0;
        while cursor < count {
            let start = cursor;
            let end = start.saturating_add(tile).min(count);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if self.automatic.as_ref().is_some_and(|run| run.dual)
                && (!metal.has_free_slot() || mixed && self.runtime.cpu.free() == 0)
            {
                return self
                    .run_lanes(start, count, self.runtime.config.workers.saturating_add(1))
                    .await;
            }
            cursor = end;
            let cpu = start..end;
            let mut gpu = Vec::new();
            for task in (start + usize::from(mixed)..end).step_by(stride) {
                self.ledger.await_block(task).await?;
                let grant = self.ledger.grant_on(task, Backend::Metal)?;
                if let Some(t) = &grant.ticket {
                    t.mark_atomic();
                }
                self.record_dispatch(&grant);
                gpu.push(grant);
            }
            if gpu.is_empty() {
                self.dot_cpu_blocks(cpu).await?;
                continue;
            }
            let device = metal.clone();
            let spec = self.spec.clone();
            let signer = self.runtime.signer.clone();
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            let trace = self.trace.clone();
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let batch_tasks: Vec<_> = gpu.iter().map(|g| g.task).collect();
            let pass = async move {
                let permit = device.reserve().await?;
                for g in &gpu {
                    if let Some(t) = &g.ticket {
                        t.accept();
                    }
                }
                task::spawn_blocking(move || {
                    let reports = device.dot_reports(
                        &spec,
                        &gpu,
                        &signer,
                        #[cfg(all(
                            target_os = "macos",
                            target_arch = "aarch64",
                            feature = "metal"
                        ))]
                        trace.as_deref(),
                    );
                    for g in &gpu {
                        if let Some(t) = &g.ticket {
                            t.terminal(reports.is_ok());
                        }
                    }
                    drop(permit);
                    for g in &gpu {
                        if let Some(t) = &g.ticket {
                            t.release();
                        }
                    }
                    let reports = reports?;
                    // Authenticate against the original issued grants, independently of CPU progress.
                    gpu.into_iter()
                        .zip(reports)
                        .map(|(grant, report)| {
                            let source = format!("return-T{}-g{}", report.task, report.generation);
                            Ok((results::verify(grant, report, &signer)?, source))
                        })
                        .collect::<Result<Vec<_>, JobError>>()
                })
                .await
                .map_err(|_| JobError::Stopped)?
            };
            let cpu_range = if mixed { cpu } else { end..end };
            let (verified, cpu_done) = tokio::join!(pass, self.dot_cpu_blocks(cpu_range));
            cpu_done?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Err(JobError::Metal { reason, .. }) = &verified
                && self.automatic.as_ref().is_some_and(|a| a.dual)
            {
                // A failed readback returns no outputs for the entire pass.
                for task in batch_tasks {
                    self.recover_block(JobError::Metal {
                        task,
                        reason: reason.clone(),
                    })
                    .await?;
                    let report = self.receive().await.map_err(|e| match e {
                        JobError::Attempt { error, .. } => *error,
                        e => e,
                    })?;
                    self.accept(
                        format!("return-T{}-g{}", report.task, report.generation),
                        report,
                    )
                    .await?;
                }
                continue;
            }
            let verified = verified?;
            for (v, source) in verified {
                self.commit_verified(source, v)?;
            }
        }
        Ok(())
    }

    async fn dot_cpu_blocks(&mut self, tasks: Range<usize>) -> Result<(), JobError> {
        let mut ready = tasks.step_by(2);
        let mut pending = 0;
        loop {
            while pending < self.runtime.config.workers && !self.pending_auto_trial() {
                let Some(task) = ready.next() else { break };
                self.dispatch(task).await?;
                pending += 1;
            }
            if pending == 0 {
                return Ok(());
            }
            let received = self.receive_or_unlock().await;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let received = match received {
                Err(e) => {
                    self.recover_block(e).await?;
                    continue;
                }
                r => r,
            };
            let Some(r) = received? else {
                continue;
            };
            if self
                .accept(format!("return-T{}-g{}", r.task, r.generation), r)
                .await?
                == Outcome::Committed
            {
                pending -= 1;
            }
        }
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::{DotOutput, DotPrecision, VectorOp, VectorOutput, VectorSpec};

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires real Metal readback and distinct concurrent jobs"]
    async fn physical_dot_batch_integrity() {
        let c = Coordinator::with_timed_metal(CpuConfig {
            workers: 2,
            ..Default::default()
        })
        .await
        .unwrap();
        async fn check(c: &Coordinator, place: Placement, seed: i32, len: usize) {
            let chunk = 131;
            let a: Vec<f32> = (0..len).map(|i| ((i as i32 % 23) - seed) as f32).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as i32 % 7) - 2) as f32).collect();
            let mut spec = VectorSpec::new(
                format!("batch-{seed}"),
                VectorOp::Dot,
                a.clone(),
                b.clone(),
                chunk,
            );
            spec.placement = place;
            spec.dot_precision = Some(DotPrecision {
                output: DotOutput::F64,
                abs_tol: 0.,
                rel_tol: 0.,
            });
            let ComputeResult::Vector(result) =
                c.submit_compute(spec).await.unwrap().wait().await.unwrap()
            else {
                panic!("rank")
            };
            let mut sums = Vec::new();
            let mut commits = result.commits.iter().collect::<Vec<_>>();
            commits.sort_by_key(|r| r.task);
            assert_eq!(commits.len(), len.div_ceil(chunk));
            for (task, record) in commits.into_iter().enumerate() {
                let range = task * chunk..((task + 1) * chunk).min(len);
                let sum: f32 = a[range.clone()]
                    .iter()
                    .zip(&b[range.clone()])
                    .map(|(x, y)| x * y)
                    .sum();
                assert_eq!(record.task, task);
                assert_eq!(record.rows, range);
                assert_eq!(
                    record.output_sha256,
                    crate::auth::words(&[sum.to_bits() as i32])
                );
                sums.push(f64::from(sum));
            }
            let answer: f64 = sums.iter().sum();
            assert!(matches!(result.output, VectorOutput::Scalar64(x) if x==answer));
            assert_eq!(result.dot_audit.as_ref().unwrap().candidate, Some(answer));
            let trace = result.timeline.as_ref().unwrap();
            let actual: Vec<_> = trace
                .gpu
                .iter()
                .flat_map(|s| s.stages.tasks.iter().copied())
                .collect();
            let expected: Vec<_> = (0..sums.len())
                .filter(|t| place == Placement::Metal || t % 2 == 1)
                .collect();
            assert_eq!(actual, expected);
            assert!(trace.gpu.len() >= 2);
        }
        tokio::join!(
            check(&c, Placement::Metal, 3, 131 * 270 + 1),
            check(&c, Placement::Mixed, 9, 131 * 259 + 7)
        );
        let make = |id| {
            let mut s = VectorSpec::new(id, VectorOp::Dot, vec![3.; 1025], vec![4.; 1025], 128);
            s.placement = Placement::Mixed;
            s
        };
        c.runtime
            .metal
            .as_ref()
            .unwrap()
            .cancel_next_map
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let failed = c.submit_compute(make("map-fault")).await.unwrap();
        let err = failed.wait().await.unwrap_err();
        assert!(matches!(&err, JobError::Metal {task:1,reason} if reason.contains("map")));
        assert_eq!(failed.wait().await.unwrap_err(), err);
        let ComputeResult::Vector(ok) = c
            .submit_compute(make("recovered"))
            .await
            .unwrap()
            .wait()
            .await
            .unwrap()
        else {
            panic!("rank")
        };
        assert!(matches!(ok.output, VectorOutput::Scalar(12300.)));
    }
}
