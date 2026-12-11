use forest_p_cluster::{
    protocol::Job,
    scheduler::{self, Config},
    transport::Key,
};
use std::{fs::File, io::BufReader};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 3 && !(a.len() == 4 && matches!(a[3].as_str(), "--explain" | "--status")) {
        return Err("usage: forest-submit CONFIG.json JOB.json [--explain|--status]".into());
    }
    let cfg: Config = serde_json::from_reader(BufReader::new(File::open(&a[1])?))?;
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Submission {
        Single(Job),
        Graph {
            graph: forest_p_cluster::graph::Graph,
        },
    }
    let job: Submission = serde_json::from_reader(BufReader::new(File::open(&a[2])?))?;
    let key = Key::from_env()?;
    if a.len() == 4 {
        match job {
            Submission::Graph { graph } => {
                let report = forest_p_cluster::graph::inspect_graph_owned(
                    &cfg,
                    &key,
                    graph,
                    a[3] == "--explain",
                )
                .await?;
                serde_json::to_writer(std::io::stdout().lock(), &report)?;
            }
            Submission::Single(job) if a[3] == "--status" => serde_json::to_writer(
                std::io::stdout().lock(),
                &scheduler::inspect(&cfg, &key, &job)?,
            )?,
            Submission::Single(job) => {
                let report = scheduler::explain(&cfg, &key, &job).await?;
                serde_json::to_writer(std::io::stdout().lock(), &report)?;
            }
        };
        println!();
        return Ok(());
    }
    match job {
        Submission::Single(job) => {
            let out = scheduler::run(&cfg, &key, job).await?;
            serde_json::to_writer(std::io::stdout().lock(), &out)?;
        }
        Submission::Graph { graph } => {
            let out = forest_p_cluster::graph::run(std::sync::Arc::new(cfg), key, graph).await?;
            serde_json::to_writer(std::io::stdout().lock(), &out)?;
        }
    }
    println!();
    Ok(())
}
