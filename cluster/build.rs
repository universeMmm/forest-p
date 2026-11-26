use tonic_build::manual::{Builder, Method, Service};
fn main() {
    let call = Method::builder()
        .name("call")
        .route_name("Call")
        .input_type("crate::rpc::Envelope")
        .output_type("crate::rpc::Envelope")
        .codec_path("tonic_prost::ProstCodec")
        .build();
    Builder::new().compile(&[Service::builder()
        .name("Worker")
        .package("forest.cluster.v1")
        .method(call)
        .build()]);
    println!("cargo:rerun-if-changed=build.rs");
}
