#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
use forest_p::{Coordinator, CpuConfig, JobSpec, METAL_ROWS, Matrix, timing::ClockMode};

#[tokio::test]
#[ignore = "requires a physical Apple Silicon GPU"]
async fn concurrent_jobs_keep_separate_windows_and_close_their_partial_tail() {
    let runtime = Coordinator::with_timed_metal(CpuConfig::default())
        .await
        .unwrap();
    let run = |id: &'static str, rows: usize, value: i32| {
        let runtime = runtime.clone();
        async move {
            let mut spec = JobSpec::matmul(
                id,
                Matrix::new(rows, 1, vec![value; rows]).unwrap(),
                Matrix::new(1, 1, vec![2]).unwrap(),
                1,
            );
            spec.implementations = vec![METAL_ROWS.into()];
            runtime.submit(spec).await.unwrap().wait().await.unwrap()
        }
    };
    let (a, b) = tokio::join!(run("a", 6, 2), run("b", 5, 3));
    for (job, rows, value) in [(a, 6, 4), (b, 5, 6)] {
        assert_eq!(job.matrix.values(), vec![value; rows]);
        let t = job.timeline.as_ref().unwrap();
        assert!(t.cpu.is_empty());
        assert_eq!(t.gpu.len(), rows);
        assert!(t.windows.len() >= 2);
        for (task, g) in t.gpu.iter().enumerate() {
            assert_eq!(g.task, task);
            assert_eq!(t.windows[g.window].mode, ClockMode::Direct);
            assert_eq!(g.interval_ns, Some(g.raw_gpu));
        }
    }
}
