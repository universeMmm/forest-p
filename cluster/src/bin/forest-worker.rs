use forest_p::{Coordinator, CpuConfig};
use forest_p_cluster::{
    rpc::worker_server::WorkerServer,
    transport::{Key, Service, WIRE_LIMIT},
    worker::Worker,
};
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if !(7..=8).contains(&a.len()) {
        return Err(
            "usage: forest-worker NAME ADDR RAYON_THREADS JOB_SLOTS BUFFER_BYTES cpu|metal[:INDEX] [RESERVABLE_GPU_BYTES]".into(),
        );
    }
    let key = Key::from_env()?;
    let config = CpuConfig {
        workers: a[3].parse()?,
        ..CpuConfig::default()
    };
    let rt = match a[6].as_str() {
        "cpu" => Coordinator::new(config)?,
        #[cfg(feature = "metal")]
        "metal" => Coordinator::with_metal(config).await?,
        #[cfg(feature = "metal")]
        s if s.starts_with("metal:") => {
            Coordinator::with_metal_adapter(config, s[6..].parse()?).await?
        }
        _ => return Err("unsupported worker backend".into()),
    };
    let w = Worker::with_gpu_budget(
        rt,
        a[1].clone(),
        a[4].parse()?,
        a[5].parse()?,
        a.get(7).map(|s| s.parse()).transpose()?.unwrap_or(0),
    )?;
    tonic::transport::Server::builder()
        .concurrency_limit_per_connection(8)
        .add_service(
            WorkerServer::new(Service(w, key))
                .max_decoding_message_size(WIRE_LIMIT)
                .max_encoding_message_size(WIRE_LIMIT),
        )
        .serve(a[2].parse()?)
        .await?;
    Ok(())
}
