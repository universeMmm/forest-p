//! M5 matrix attribution. Initial candidates can be selected only in this test build.
//! Live scheduling and authenticated result handling always use the normal submit_auto path.
use super::*;
use crate::{AutoJob, ExecutionPlan, Matrix, Placement, timing};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicUsize, Ordering},
};

type Mark = (&'static str, Option<usize>, u64);

pub(super) struct Probe {
    pub initial: Option<ExecutionPlan>,
    pub ready_first: bool,
    bypasses: AtomicUsize,
    marks: Option<Mutex<Vec<Mark>>>,
}
impl Runtime {
    pub(super) fn matrix_mark(&self, label: &'static str, task: Option<usize>) {
        if let Some(log) = self.matrix_probe.as_ref().and_then(|p| p.marks.as_ref()) {
            log.lock().unwrap().push((label, task, timing::now_ns()));
        }
    }
}

// Same independent matrix leaves, grants, trial handling and submission window.
// Bypass a blocked Metal row only while a ready CPU row has a free CPU slot.
pub(super) async fn drive_ready_rows(
    run: &mut JobRun<'_>,
    count: usize,
    window: usize,
) -> Result<(), JobError> {
    let mut ready: VecDeque<_> = (0..count).collect();
    while run.ledger.committed_count() < count {
        while !ready.is_empty()
            && count - ready.len() - run.ledger.committed_count() < window
            && !run.pending_auto_trial()
        {
            let mut index = 0;
            if run.ledger.ready_route(ready[0])? == Backend::Metal
                && !run.runtime.metal.as_ref().unwrap().has_free_slot()
                && run.runtime.cpu.free() > 0
            {
                for (i, &id) in ready.iter().enumerate().skip(1) {
                    if run.ledger.ready_route(id)? == Backend::Cpu {
                        index = i;
                        run.runtime
                            .matrix_probe
                            .as_ref()
                            .unwrap()
                            .bypasses
                            .fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            }
            run.dispatch(ready.remove(index).unwrap()).await?;
        }
        if let Some(report) = run.receive_or_unlock().await? {
            run.accept(
                format!("return-T{}-g{}", report.task, report.generation),
                report,
            )
            .await?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    workers: usize,
    rows: usize,
    initial: Option<ExecutionPlan>,
    omit_counters: bool,
    ready_first: bool,
}
fn operands(rows: usize) -> (Matrix, Matrix) {
    let a = (0..rows * 512).map(|i| (i / 512 % 5) as i32 - 2).collect();
    let b = (0..512 * 384).map(|i| i % 384 % 7 - 3).collect();
    (
        Matrix::new(rows, 512, a).unwrap(),
        Matrix::new(512, 384, b).unwrap(),
    )
}

fn timeline(t: &timing::Timeline) -> Value {
    let gpu:Vec<_> = t.gpu.iter().map(|g| {
        let s=&g.stages;
        json!({"task":g.task,"ns":g.interval_ns,"margin":t.windows[g.window].endpoint_margin_ns,
               "clock":format!("{:?}",t.windows[g.window].mode),"prepare":s.prepare_ns,"encoded":s.encoded_ns,
               "submit":s.submit_ns,"submitted":s.submitted_ns,"read":s.read_ns,"counter_return":g.host_bracket_ns[1]})
    }).collect();
    let cpu: Vec<_> = t
        .cpu
        .iter()
        .map(|c| json!([c.task, c.interval_ns, c.thread_cpu_ns]))
        .collect();
    let queue = |q: &[timing::QueueWait]| {
        q.iter()
            .map(|w| (w.task, w.interval_ns))
            .collect::<Vec<_>>()
    };
    json!({"gpu":gpu,"cpu":cpu,"gpu_queue":queue(&t.queue),"cpu_queue":queue(&t.cpu_queue)})
}

async fn measure(case: Case, traced: bool, round: usize, position: usize, a: &Matrix, b: &Matrix) {
    let config = CpuConfig {
        workers: case.workers,
        ..Default::default()
    };
    let mut c = if traced {
        Coordinator::with_timed_metal(config).await
    } else {
        Coordinator::with_metal(config).await
    }
    .unwrap();
    let runtime = Arc::get_mut(&mut c.runtime).unwrap();
    runtime.matrix_probe = Some(Probe {
        initial: case.initial,
        ready_first: case.ready_first,
        bypasses: Default::default(),
        marks: traced.then(Mutex::default),
    });
    if case.omit_counters {
        Arc::get_mut(runtime.metal.as_mut().unwrap())
            .unwrap()
            .omit_counters_for_probe();
    }
    let job = AutoJob::matmul("matrix-chain", a.clone(), b.clone());
    let start = timing::now_ns();
    let handle = c.submit_auto(job).await.unwrap();
    let admitted = timing::now_ns();
    let result = handle.wait().await.unwrap();
    let finish = timing::now_ns();
    let ComputeResult::Matrix(result) = result else {
        panic!("matrix")
    };
    let plan = handle.plan().unwrap().selected;
    let moves = handle.reroutes();
    let mut seen = vec![false; case.rows.div_ceil(plan.block_size)];
    let mut cpu_blocks = 0;
    for r in &result.commits {
        assert!(!std::mem::replace(&mut seen[r.task], true));
        assert_eq!(
            r.rows,
            r.task * plan.block_size..((r.task + 1) * plan.block_size).min(case.rows)
        );
        let expected_gpu = moves.iter().find(|m| m.task == r.task).map_or(
            plan.placement == Placement::Metal
                || plan.placement == Placement::Mixed && r.task % 2 == 1,
            |m| m.to == Placement::Metal,
        );
        assert_eq!(r.executor, if expected_gpu { "gpu0" } else { "cpu0" });
        cpu_blocks += usize::from(!expected_gpu);
        if case.omit_counters && expected_gpu {
            assert!(r.execution.unwrap().compute.is_none())
        }
    }
    assert!(seen.iter().all(|x| *x));
    assert_eq!(result.matrix.shape(), (case.rows, 384));
    assert!(
        result
            .matrix
            .values()
            .iter()
            .enumerate()
            .all(|(i, &v)| v == 512 * ((i / 384 % 5) as i32 - 2) * ((i % 384 % 7) as i32 - 3))
    );
    let commits: Vec<_> = result
        .commits
        .iter()
        .map(|r| {
            let duration = r.execution.unwrap();
            json!([
                r.task,
                r.executor,
                r.committed_ns,
                duration.service.as_nanos() as u64,
                duration.compute.map(|d| d.as_nanos() as u64)
            ])
        })
        .collect();
    let trace = result.timeline.as_ref().map(timeline);
    assert_eq!(trace.is_some(), traced);
    let marks = c
        .runtime
        .matrix_probe
        .as_ref()
        .unwrap()
        .marks
        .as_ref()
        .map(|m| m.lock().unwrap().clone());
    println!(
        "MATRIX_CHAIN {}",
        json!({"process":crate::schedule_output::process(&handle,&result.commits),"case":case.name,"round":round,"pos":position,"traced":traced,
        "workers":case.workers,"rows":case.rows,"placement":format!("{:?}",plan.placement),"grain":plan.block_size,
        "cpu_blocks":cpu_blocks,"gpu_blocks":seen.len()-cpu_blocks,"reroutes":moves.len(),"bypasses":c.runtime.matrix_probe.as_ref().unwrap().bypasses.load(Ordering::Relaxed),
        "start":start,"admitted":admitted,"finish":finish,"commits":commits,"trace":trace,"marks":marks})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real M5 matrix end-to-end latency and unified-clock attribution"]
async fn physical_matrix_chain() {
    use Placement::{Cpu, Metal, Mixed};
    let base = Case {
        name: "auto10",
        workers: 10,
        rows: 2051,
        initial: None,
        omit_counters: false,
        ready_first: false,
    };
    let plan = |placement, block_size| {
        Some(ExecutionPlan {
            placement,
            block_size,
        })
    };
    let cases = [
        base,
        Case {
            name: "mixed192_ready_first",
            initial: plan(Mixed, 192),
            ready_first: true,
            ..base
        },
        Case {
            name: "mixed192",
            initial: plan(Mixed, 192),
            ..base
        },
        Case {
            name: "cpu192",
            initial: plan(Cpu, 192),
            ..base
        },
        Case {
            name: "mixed48",
            initial: plan(Mixed, 48),
            ..base
        },
        Case {
            name: "gpu192",
            initial: plan(Metal, 192),
            ..base
        },
        Case {
            name: "mixed192_no_counters",
            initial: plan(Mixed, 192),
            omit_counters: true,
            ..base
        },
        Case {
            name: "auto2",
            workers: 2,
            ..base
        },
        Case {
            name: "cpu2",
            workers: 2,
            initial: plan(Cpu, 48),
            ..base
        },
        Case {
            name: "auto10_longer",
            rows: 4099,
            ..base
        },
        Case {
            name: "cpu10_longer",
            rows: 4099,
            initial: plan(Cpu, 48),
            ..base
        },
    ];
    let small = operands(2051);
    let longer = operands(4099);
    for traced in [false, true] {
        let eligible: Vec<_> = cases
            .iter()
            .filter(|c| !traced || !c.omit_counters)
            .collect();
        // Each case visits every position in each direction. Traces are a separate experiment.
        for round in 0..2 * eligible.len() {
            for pos in 0..eligible.len() {
                let column = if round < eligible.len() {
                    pos
                } else {
                    eligible.len() - 1 - pos
                };
                let case = *eligible[(round + column) % eligible.len()];
                let (a, b) = if case.rows == 2051 { &small } else { &longer };
                measure(case, traced, round, pos, a, b).await;
            }
        }
    }
}
