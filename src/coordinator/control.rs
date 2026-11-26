//! Explicit commit-right replacement. The actor serializes the CAS with verified result commits.
use super::*;
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum ReplaceError {
    #[error("job has finished or its coordinator stopped")]
    Closed,
    #[error("task is no longer at the requested outstanding generation")]
    NotCurrent,
    #[error("target device is unavailable or incompatible")]
    Device,
    #[error("the numerical reduction uses an atomic physical pass")]
    AtomicPass,
}
pub(super) struct Request {
    pub task: usize,
    pub expected: u64,
    pub target: crate::BlockDevice,
    pub reply: tokio::sync::oneshot::Sender<Result<u64, ReplaceError>>,
}
pub(super) enum Input {
    Result(Result<Report, JobError>),
    Replace(Request),
    Timeout,
}
impl ComputeHandle {
    pub async fn replace_attempt(
        &self,
        task: usize,
        expected: u64,
        target: crate::BlockDevice,
    ) -> Result<u64, ReplaceError> {
        if self.completion.borrow().is_some() {
            return Err(ReplaceError::Closed);
        }
        self.monitor.attempts.replaceable(task, expected)?;
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.controls
            .send(Request {
                task,
                expected,
                target,
                reply,
            })
            .await
            .map_err(|_| ReplaceError::Closed)?;
        rx.await.map_err(|_| ReplaceError::Closed)?
    }
}
impl JobRun<'_> {
    pub(super) async fn next_input(&mut self) -> Input {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let deadline = self.pressure.deadline.filter(|_| self.pending_auto_trial());
        let alarm = async {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            if let Some(at) = deadline {
                return automatic::alarm(at).await;
            }
            std::future::pending::<()>().await
        };
        tokio::select! {
            Some(c)=self.controls.recv()=>Input::Replace(c),
            r=self.receive.recv()=>Input::Result(r.unwrap_or(Err(JobError::Stopped))),
            _=alarm=>Input::Timeout,
        }
    }
    pub(super) async fn handle_input(&mut self, input: Input) -> Result<Option<Report>, JobError> {
        match input {
            Input::Timeout => {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                self.expire_lock();
                Ok(None)
            }
            Input::Result(Err(JobError::Attempt {
                task,
                generation,
                error,
            })) => {
                if let Some(grant) = self.ledger.retired_attempt(task, generation) {
                    if let Some(t) = &grant.ticket {
                        t.late(crate::LateVerdict::ExecutorFailed);
                    }
                    return Ok(None);
                }
                Err(*error)
            }
            Input::Result(r) => r.map(Some),
            Input::Replace(Request {
                task,
                expected,
                target,
                reply,
            }) => {
                if let Some(m) = &self.ledger.monitor
                    && let Err(e) = m.attempts.replaceable(task, expected)
                {
                    let _ = reply.send(Err(e));
                    return Ok(None);
                }
                let backend = match target {
                    crate::BlockDevice::Cpu => Some(Backend::Cpu),
                    #[cfg(feature = "metal")]
                    crate::BlockDevice::Metal => {
                        self.runtime.metal.as_ref().map(|_| Backend::Metal)
                    }
                    #[cfg(not(feature = "metal"))]
                    crate::BlockDevice::Metal => None,
                };
                let Some(backend) = backend else {
                    let _ = reply.send(Err(ReplaceError::Device));
                    return Ok(None);
                };
                match self.ledger.replace(task, expected, backend) {
                    Ok(grant) => {
                        #[cfg(all(
                            target_os = "macos",
                            target_arch = "aarch64",
                            feature = "metal"
                        ))]
                        self.retire_trial(task);
                        let generation = grant.generation;
                        self.execute_grant(
                            grant,
                            #[cfg(all(
                                target_os = "macos",
                                target_arch = "aarch64",
                                feature = "metal"
                            ))]
                            None,
                        )
                        .await?;
                        let _ = reply.send(Ok(generation));
                    }
                    Err(JobError::InvalidResult {
                        reason: "incompatible executor",
                        ..
                    }) => {
                        let _ = reply.send(Err(ReplaceError::Device));
                    }
                    Err(_) => {
                        let _ = reply.send(Err(ReplaceError::NotCurrent));
                    }
                }
                Ok(None)
            }
        }
    }
}
