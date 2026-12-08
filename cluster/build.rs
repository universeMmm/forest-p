fn main() -> Result<(), Box<dyn std::error::Error>> {
    let schema = "proto/node.proto";
    println!("cargo:rerun-if-changed={schema}");
    let descriptors = protox::compile([schema], ["proto"])?;
    tonic_prost_build::configure().compile_fds(descriptors)?;
    Ok(())
}
