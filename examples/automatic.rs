//! Submit operands and a dependency. The planner selects devices and block sizes.
use forest_p::{Coordinator, CpuConfig, GraphNode, GraphOp, GraphSpec, GraphValue, Operand};
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "metal")]
    let runtime = Coordinator::with_metal(CpuConfig::default()).await?;
    #[cfg(not(feature = "metal"))]
    let runtime = Coordinator::new(CpuConfig::default())?;
    let graph = GraphSpec {
        id: "vector-pipeline".into(),
        inputs: vec![
            GraphValue::Vector(vec![1., 2., 3.].into()),
            GraphValue::Vector(vec![4., 5., 6.].into()),
        ],
        nodes: vec![
            GraphNode {
                job_id: "sum".into(),
                op: GraphOp::Add,
                operands: [Operand::Input(0), Operand::Input(1)],
            },
            GraphNode {
                job_id: "dot".into(),
                op: GraphOp::Dot(None),
                operands: [Operand::Node(0), Operand::Input(1)],
            },
        ],
        outputs: vec![1],
    };
    let result = runtime.submit_graph(graph).await?.wait().await?;
    for r in &result.receipts {
        println!(
            "{} {:?}, block {}, {:?}",
            r.job_id, r.plan.selected.placement, r.plan.selected.block_size, r.plan.reason
        );
    }
    println!("result {:?}", result.outputs[0].output_view().elements);
    Ok(())
}
