use forest_p::{AutoJob, Coordinator, CpuConfig, VectorOp};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "metal")]
    let coordinator = Coordinator::with_metal(CpuConfig::default()).await?;
    #[cfg(not(feature = "metal"))]
    let coordinator = Coordinator::new(CpuConfig::default())?;
    for op in [VectorOp::Add, VectorOp::Dot] {
        let job = AutoJob::vector(
            format!("example-{op:?}"),
            op,
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            None,
        );
        let handle = coordinator.submit_auto(job).await?;
        let result = handle.wait().await?;
        println!("{op:?} {:?}", result.output_view());
    }
    Ok(())
}
