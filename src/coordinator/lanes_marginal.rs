//! Same-device quotes for 5 and 10 blocks use one frozen snapshot, with fixed external work.
use super::*;
use crate::coordinator::policy::{Forecast, usable_cpu_slots};
use crate::{CPU_ROWS, Coordinator, CpuConfig, JobSpec, METAL_ROWS, Matrix};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "physical M5 target headroom and marginal-cost quotes"]
async fn physical_cpu_marginal_gain() {
    let c = Coordinator::with_metal(CpuConfig {
        workers: 10,
        ..Default::default()
    })
    .await
    .unwrap();
    let a = Matrix::new(2048, 256, vec![1; 2048 * 256]).unwrap();
    let b = Matrix::new(256, 128, vec![2; 256 * 128]).unwrap();
    let mut effects = Vec::new();
    for pair in 0..8 {
        let mut snapshots = [None, None];
        for position in 0..2 {
            let hot = (pair + position) % 2;
            let mut burn = Vec::new();
            // An independent open-loop generator owns nine real CPU slots in the hot arm.
            // Its workload is fixed before any foreground quote and receives no feedback.
            let epoch = Instant::now();
            for worker in 0..hot * 9 {
                let slot = c.runtime.slot(Backend::Cpu).await.unwrap();
                let submitted = epoch.elapsed();
                burn.push(tokio::task::spawn_blocking(move || {
                    let mut value = worker as u64 + 1;
                    for _ in 0..160_000_000 {
                        value = std::hint::black_box(
                            value.wrapping_mul(6364136223846793005).wrapping_add(1),
                        );
                    }
                    drop(slot);
                    (worker, submitted, epoch.elapsed(), value)
                }));
            }
            let free = c.runtime.cpu.free();
            assert_eq!(free, 10 - hot * 9);
            let mut service = [Duration::ZERO; 2];
            for (index, implementation) in [CPU_ROWS, METAL_ROWS].into_iter().enumerate() {
                let mut spec = JobSpec::matmul(
                    format!("marginal-{pair}-{hot}-{index}"),
                    a.clone(),
                    b.clone(),
                    128,
                );
                spec.implementations = vec![implementation.into()];
                let r = c.submit(spec).await.unwrap().wait().await.unwrap();
                assert!(r.matrix.values().iter().all(|&v| v == 512));
                let mut costs = r
                    .commits
                    .iter()
                    .map(|r| r.execution.unwrap().service)
                    .collect::<Vec<_>>();
                costs.sort_unstable();
                service[index] = costs[(3 * costs.len()).div_ceil(4) - 1];
            }
            assert_eq!(
                c.runtime.cpu.free(),
                free,
                "background pressure ended before both quotes"
            );
            let snapshot = Forecast {
                blocks: [0, 10],
                slots: [usable_cpu_slots(10, free, 0), 1],
                services: service.map(Some),
                initial_wait: [Duration::ZERO; 2],
            };
            let gain = |n| {
                snapshot
                    .compare(Duration::ZERO, 1, n, false)
                    .saved_ns
                    .unwrap()
            };
            let marginal = gain(10) - gain(5);
            let quoted = epoch.elapsed();
            for job in burn {
                let (worker, submitted, end, _) = job.await.unwrap();
                assert!(end >= quoted);
                println!(
                    "EXTERNAL_WORK pair={pair} cpu={worker} submitted_ns={} iterations=160000000 end_ns={}",
                    submitted.as_nanos(),
                    end.as_nanos()
                );
            }
            println!(
                "MARGINAL pair={pair} free={free} service_ns={:?} gain5_ns={} gain10_ns={} marginal_ns={}",
                service.map(|d| d.as_nanos()),
                gain(5),
                gain(10),
                marginal
            );
            snapshots[hot] = Some(snapshot);
        }
        let [Some(cold), Some(loaded)] = snapshots else {
            unreachable!()
        };
        let marginal = |services, slots| {
            let snapshot = Forecast {
                blocks: [0, 10],
                slots,
                services,
                initial_wait: [Duration::ZERO; 2],
            };
            let quote = |n| {
                snapshot
                    .compare(Duration::ZERO, 1, n, false)
                    .saved_ns
                    .unwrap()
            };
            quote(10) - quote(5)
        };
        let observed =
            marginal(cold.services, cold.slots) - marginal(loaded.services, loaded.slots);
        println!("MARGINAL_UNADJUSTED pair={pair} difference_ns={observed}");
        for (profile, services) in [("cold", cold.services), ("loaded", loaded.services)] {
            let difference = marginal(services, cold.slots) - marginal(services, loaded.slots);
            println!(
                "MARGINAL_MATCHED pair={pair} service_profile={profile} difference_ns={difference}"
            );
            effects.push(difference);
        }
    }
    effects.sort_unstable();
    println!(
        "MARGINAL_DIFFERENCE paired_range_ns={:?}",
        [effects[0], effects[effects.len() - 1]]
    );
    assert!(
        effects[0] > 0,
        "the matched marginal gain must decrease under sustained target pressure"
    );
}

/// Force a counterfactual move of 5 or 10 of the same ten GPU-preferred rows blocks.
/// This diagnostic includes both real submits and both waits; it never changes the production cap.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "four-cell M5 physical completion experiment with open-loop CPU pressure"]
async fn physical_marginal_completion() {
    let c = Coordinator::with_metal(CpuConfig {
        workers: 10,
        ..Default::default()
    })
    .await
    .unwrap();
    let (h, k, n) = (192, 512, 384);
    let b = Matrix::new(k, n, vec![2; k * n]).unwrap();
    let inputs: Vec<_> = [5, 10]
        .into_iter()
        .map(|moved| {
            let make = |start: usize, count: usize| {
                Matrix::new(
                    count * h,
                    k,
                    (0..count * h * k)
                        .map(|i| ((start * h + i / k) % 7) as i32 - 3)
                        .collect(),
                )
                .unwrap()
            };
            (make(0, moved), make(moved, 10 - moved))
        })
        .collect();
    let mut contrasts = Vec::new();
    for pair in 0..8 {
        let mut times = [[0i128; 2]; 2];
        for step in 0..4 {
            // Counterbalance both factors and reverse the sequence on alternate cycles.
            let cell = (pair + if pair < 4 { step } else { 3 - step }) % 4;
            let (hot, dose) = (cell / 2, cell % 2);
            let moved = [5, 10][dose];
            let mut burn = Vec::new();
            let epoch = Instant::now();
            let (ready, mut started) = tokio::sync::mpsc::unbounded_channel();
            for worker in 0..hot * 9 {
                let ready = ready.clone();
                let slot = c.runtime.slot(Backend::Cpu).await.unwrap();
                burn.push(tokio::task::spawn_blocking(move || {
                    let started = epoch.elapsed();
                    ready.send(()).unwrap();
                    let mut value = worker as u64 + 1;
                    for _ in 0..160_000_000 {
                        value = std::hint::black_box(
                            value.wrapping_mul(6364136223846793005).wrapping_add(1),
                        );
                    }
                    let end = epoch.elapsed();
                    drop(slot);
                    (started, end)
                }));
            }
            for _ in 0..hot * 9 {
                started.recv().await.unwrap();
            }
            let submit = |id: String, a: Matrix, gpu: bool| {
                let c = c.clone();
                let mut s = JobSpec::matmul(id, a, b.clone(), h);
                if gpu {
                    s.implementations = vec![METAL_ROWS.into()];
                }
                async move { c.submit(s).await.unwrap().wait().await.unwrap() }
            };
            let prefix = format!("dose-{pair}-{cell}");
            let cpu = submit(format!("{prefix}-cpu"), inputs[dose].0.clone(), false);
            let gpu =
                (moved < 10).then(|| submit(format!("{prefix}-gpu"), inputs[dose].1.clone(), true));
            let free = c.runtime.cpu.free();
            assert_eq!(free, 10 - hot * 9);
            let at = epoch.elapsed();
            let (cpu, gpu) = tokio::join!(cpu, async {
                match gpu {
                    Some(g) => Some(g.await),
                    None => None,
                }
            });
            let end = epoch.elapsed();
            times[hot][dose] = (end - at).as_nanos() as i128;
            let mut programs = Vec::new();
            for worker in burn {
                let (start, stop) = worker.await.unwrap();
                assert!(start <= at && stop >= end);
                programs.push((start.as_nanos() as u64, stop.as_nanos() as u64));
            }
            let mut rows = 0;
            for (out, device) in [(Some(cpu), "cpu0"), (gpu, "gpu0")] {
                if let Some(out) = out {
                    assert!(out.commits.iter().all(|r| r.executor == device));
                    assert!(
                        out.matrix
                            .values()
                            .chunks_exact(n)
                            .enumerate()
                            .all(|(r, row)| row
                                .iter()
                                .all(|&x| x == (((r + rows) % 7) as i32 - 3) * 2 * k as i32))
                    );
                    rows += out.matrix.shape().0;
                }
            }
            assert_eq!(rows, 10 * h);
            println!(
                "MARGINAL_ACTUAL pair={pair} moved={moved} free={free} elapsed_ns={} start_ns={} end_ns={} external_160M={programs:?}",
                times[hot][dose],
                at.as_nanos(),
                end.as_nanos()
            );
        }
        let difference = (times[0][0] - times[0][1]) - (times[1][0] - times[1][1]);
        contrasts.push(difference);
    }
    let wins = contrasts.iter().filter(|&&x| x > 0).count();
    println!("MARGINAL_ACTUAL_CONTRAST positive={wins}/8 differences_ns={contrasts:?}");
    // Directional paired sign check; at least 7/8 gives one-sided binomial p <= 9/256.
    assert!(wins >= 7, "measured interaction is inconclusive");
}
