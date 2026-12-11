use forest_p::{CPU_ROWS, Coordinator, CpuConfig, JobSpec, Matrix, SubmitError};
use serde_json::Value;
use std::{sync::Arc, time::Duration};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../docs/fixtures/phase1-matmul-i32-rows-e2e.json"
    ))
    .unwrap()
}

fn numbers(matrix: &Value) -> Vec<i32> {
    matrix["rows"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|x| i32::try_from(x.as_i64().unwrap()).unwrap())
        .collect()
}

fn sample() -> JobSpec {
    let fixture = fixture();
    let s = &fixture["job_spec"];
    let read = |v: &Value| {
        Matrix::new(
            v["shape"][0].as_u64().unwrap() as usize,
            v["shape"][1].as_u64().unwrap() as usize,
            numbers(v),
        )
        .unwrap()
    };
    let mut spec = JobSpec::matmul(
        s["job_id"].as_str().unwrap(),
        read(&s["inputs"]["A"]),
        read(&s["inputs"]["B"]),
        s["block_height"].as_u64().unwrap() as usize,
    );
    spec.operator = s["operator_version"].as_str().unwrap().to_owned();
    spec.implementations = s["implementations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    spec
}

fn runtime(workers: usize) -> Coordinator {
    Coordinator::new(CpuConfig {
        workers,
        ..Default::default()
    })
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_cpu_path_joins_all_fixture_rows_and_shares_concurrent_submissions() {
    let runtime = runtime(2);
    let spec = sample();
    let mut equivalent = spec.clone();
    equivalent.implementations.reverse();
    let (a, b) = tokio::join!(runtime.submit(spec.clone()), runtime.submit(equivalent));
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a.job_id(), spec.job_id);
    let (first, second) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(a.wait(), b.wait())
    })
    .await
    .unwrap();
    let result = first.unwrap();
    assert!(Arc::ptr_eq(&result, &second.unwrap()));
    let expected = &fixture()["expected_job_result"];
    assert_eq!(result.matrix.shape(), (5, 2));
    assert_eq!(result.matrix.values(), numbers(expected));
    assert_eq!(result.commits.len(), 3);
    let mut spans: Vec<_> = result
        .commits
        .iter()
        .enumerate()
        .map(|(i, r)| {
            assert_eq!(
                (r.sequence, r.generation, r.executor, r.implementation),
                (i + 1, 1, "cpu0", CPU_ROWS)
            );
            (r.task, r.rows.start, r.rows.end)
        })
        .collect();
    spans.sort_unstable();
    assert_eq!(spans, [(0, 0, 2), (1, 2, 4), (2, 4, 5)]);
    let mut conflict = spec.clone();
    conflict.a = Matrix::new(5, 3, vec![0; 15]).unwrap();
    assert!(matches!(
        runtime.submit(conflict).await,
        Err(SubmitError::JobIdConflict)
    ));
    let again = runtime.submit(spec).await.unwrap().wait().await.unwrap();
    assert!(Arc::ptr_eq(&result, &again));
}

#[tokio::test]
async fn preserves_empty_dimensions_and_empty_dot_products() {
    let runtime = runtime(1);
    for (m, k, n) in [(0, 3, 2), (2, 3, 0), (5, 0, 2), (0, 0, 0)] {
        let spec = JobSpec::matmul(
            format!("{m}-{k}-{n}"),
            Matrix::new(m, k, vec![0; m * k]).unwrap(),
            Matrix::new(k, n, vec![0; k * n]).unwrap(),
            2,
        );
        let result = runtime.submit(spec).await.unwrap().wait().await.unwrap();
        assert_eq!(result.matrix.shape(), (m, n));
        assert_eq!(result.matrix.values(), vec![0; m * n]);
        assert!(result.commits.is_empty());
    }
}

#[tokio::test]
async fn rejects_invalid_specs_before_consuming_the_job_id() {
    let runtime = runtime(1);
    assert!(matches!(
        Matrix::new(1, 2, vec![1]),
        Err(SubmitError::Shape)
    ));
    assert!(matches!(
        Matrix::new(usize::MAX, 2, vec![]),
        Err(SubmitError::Size)
    ));
    let mut s = sample();
    s.block_height = 0;
    assert!(matches!(
        runtime.submit(s).await,
        Err(SubmitError::BlockHeight)
    ));
    let mut s = sample();
    s.b = Matrix::new(1, 1, vec![1]).unwrap();
    assert!(matches!(runtime.submit(s).await, Err(SubmitError::Shape)));
    let mut s = sample();
    s.a = Matrix::new(5, 3, vec![9; 15]).unwrap();
    assert!(matches!(runtime.submit(s).await, Err(SubmitError::Domain)));
    let mut s = sample();
    s.implementations = vec!["metal.rows.v1".into()];
    assert!(matches!(
        runtime.submit(s).await,
        Err(SubmitError::UnsupportedOperator)
    ));
    let mut s = sample();
    s.operator = "unknown@1".into();
    assert!(matches!(
        runtime.submit(s).await,
        Err(SubmitError::UnsupportedOperator)
    ));
    let mut s = sample();
    s.job_id.clear();
    assert!(matches!(runtime.submit(s).await, Err(SubmitError::JobId)));
    let ok = runtime
        .submit(sample())
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(ok.commits.len(), 3);
}

#[tokio::test]
async fn honors_configured_budgets() {
    for (bytes, blocks) in [(39, 3), (40, 2)] {
        let runtime = Coordinator::new(CpuConfig {
            workers: 1,
            max_output_bytes: bytes,
            max_blocks: blocks,
        })
        .unwrap();
        assert!(matches!(
            runtime.submit(sample()).await,
            Err(SubmitError::Capacity)
        ));
    }
    assert!(
        Coordinator::new(CpuConfig {
            workers: 0,
            ..Default::default()
        })
        .is_err()
    );
}

#[tokio::test]
async fn one_worker_can_finish_multiple_jobs_across_block_sizes() {
    let runtime = runtime(1);
    let mut handles = Vec::new();
    for h in [1, 2, 5, 17, usize::MAX] {
        let mut s = sample();
        s.block_height = h;
        s.job_id = format!("height-{h}");
        handles.push(runtime.submit(s).await.unwrap());
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        for handle in handles {
            assert_eq!(
                handle.wait().await.unwrap().matrix.values(),
                numbers(&fixture()["expected_job_result"])
            );
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn validates_the_accumulation_bound_and_matches_wide_reference() {
    let rt = runtime(2);
    let k = 4096;
    // The first grant has one row pair and a tail, at a non-aligned column width.
    let (m, n) = (5, 17);
    let a: Vec<i32> = (0..m * k)
        .map(|i| if i < k { 8 } else { (i % 17) as i32 - 8 })
        .collect();
    let b: Vec<i32> = (0..k * n)
        .map(|i| if i % n == 0 { -8 } else { (i % 13) as i32 - 6 })
        .collect();
    let mut expected = vec![];
    for i in 0..m {
        for j in 0..n {
            let sum: i64 = (0..k)
                .map(|p| i64::from(a[i * k + p]) * i64::from(b[p * n + j]))
                .sum();
            expected.push(i32::try_from(sum).unwrap());
        }
    }
    assert_eq!(expected[0], -262144);
    let spec = JobSpec::matmul(
        "boundary",
        Matrix::new(m, k, a).unwrap(),
        Matrix::new(k, n, b).unwrap(),
        3,
    );
    assert_eq!(
        rt.submit(spec)
            .await
            .unwrap()
            .wait()
            .await
            .unwrap()
            .matrix
            .values(),
        expected
    );
    let invalid = JobSpec::matmul(
        "over",
        Matrix::new(1, k + 1, vec![0; k + 1]).unwrap(),
        Matrix::new(k + 1, 1, vec![0; k + 1]).unwrap(),
        1,
    );
    assert!(matches!(rt.submit(invalid).await, Err(SubmitError::Domain)));
}
