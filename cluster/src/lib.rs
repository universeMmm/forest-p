mod fragments;
pub mod graph;
pub mod protocol;
pub mod scheduler;
pub mod transport;
pub mod worker;
pub mod rpc {
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Envelope {
        #[prost(bytes = "vec", tag = "1")]
        pub nonce: Vec<u8>,
        #[prost(bytes = "vec", tag = "2")]
        pub payload: Vec<u8>,
        #[prost(bytes = "vec", tag = "3")]
        pub tag: Vec<u8>,
    }
    tonic::include_proto!("forest.cluster.v1.Worker");
}
