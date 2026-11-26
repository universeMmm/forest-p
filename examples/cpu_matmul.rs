use forest_p::{Coordinator, CpuConfig, JobSpec, Matrix};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = Coordinator::new(CpuConfig {
        workers: 2,
        ..Default::default()
    })?;
    let a = Matrix::new(5, 3, vec![1, 2, 3, -1, 0, 2, 0, 1, -1, 2, -2, 1, 1, 0, 0])?;
    let b = Matrix::new(3, 2, vec![1, 2, 0, -1, 2, 1])?;
    let handle = runtime
        .submit(JobSpec::matmul("J-matmul-5x3x2", a, b, 2))
        .await?;
    let result = handle.wait().await?;
    for entry in &result.commits {
        println!(
            "#{} T{}/g{} {} {} rows [{}..{})",
            entry.sequence,
            entry.task,
            entry.generation,
            entry.executor,
            entry.implementation,
            entry.rows.start,
            entry.rows.end
        );
    }
    println!(
        "C {:?}, {} committed blocks",
        result.matrix.shape(),
        result.commits.len()
    );
    for row in result.matrix.values().chunks_exact(result.matrix.shape().1) {
        println!("{row:?}");
    }
    Ok(())
}
