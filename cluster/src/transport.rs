//! Signed requests and replies over gRPC. The nonce binds a reply to one request.
use crate::{
    protocol::*,
    rpc::{Envelope, worker_client::WorkerClient, worker_server::Worker as WorkerRpc},
    worker::Worker,
};
use hmac::{Hmac, Mac};
use sha2::Sha256;
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tonic::{Request, Response, Status, transport::Endpoint};
pub const WIRE_LIMIT: usize = 192 * 1024 * 1024;
#[derive(Clone)]
pub struct Key(Arc<[u8]>);
impl Key {
    pub fn from_env() -> Fallible<Self> {
        let k =
            std::env::var("FOREST_P_CLUSTER_KEY").map_err(|_| "missing FOREST_P_CLUSTER_KEY")?;
        Self::new(k.as_bytes())
    }
    pub fn new(k: &[u8]) -> Fallible<Self> {
        if k.len() < 32 {
            return Err("cluster key needs at least 32 bytes".into());
        }
        Ok(Self(k.into()))
    }
    fn mac(&self, domain: u8, nonce: &[u8], payload: &[u8]) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.0).expect("HMAC key");
        mac.update(b"forest-p/cluster/v1");
        mac.update(&[domain]);
        mac.update(nonce);
        mac.update(payload);
        mac
    }
    pub(crate) fn sign_journal<T: serde::Serialize>(&self, value: &T) -> Fallible<Hash> {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        Ok(self.mac(2, &[], &bytes).finalize().into_bytes().into())
    }
    pub(crate) fn verify_journal<T: serde::Serialize>(
        &self,
        value: &T,
        tag: &Hash,
    ) -> Fallible<bool> {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        Ok(self.mac(2, &[], &bytes).verify_slice(tag).is_ok())
    }
    fn seal<T: serde::Serialize>(&self, d: u8, nonce: &[u8], value: &T) -> Fallible<Envelope> {
        let payload = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        if payload.len() > WIRE_LIMIT - 128 {
            return Err("wire message too large".into());
        }
        let tag = self
            .mac(d, nonce, &payload)
            .finalize()
            .into_bytes()
            .to_vec();
        Ok(Envelope {
            nonce: nonce.to_vec(),
            payload,
            tag,
        })
    }
    fn open<T: serde::de::DeserializeOwned>(&self, d: u8, msg: &Envelope) -> Fallible<T> {
        if msg.nonce.len() != 24 || msg.payload.len() > WIRE_LIMIT - 128 {
            return Err("envelope size".into());
        }
        self.mac(d, &msg.nonce, &msg.payload)
            .verify_slice(&msg.tag)
            .map_err(|_| "envelope authentication")?;
        serde_json::from_slice(&msg.payload).map_err(|e| e.to_string())
    }
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
#[derive(Clone)]
pub struct Service(pub Worker, pub Key);
#[tonic::async_trait]
impl WorkerRpc for Service {
    async fn call(&self, req: Request<Envelope>) -> Result<Response<Envelope>, Status> {
        let msg = req.into_inner();
        let call: Call = self.1.open(0, &msg).map_err(Status::unauthenticated)?;
        if now().abs_diff(u64::from_be_bytes(msg.nonce[..8].try_into().unwrap())) > 60 {
            return Err(Status::unauthenticated("expired request"));
        }
        let reply = self.0.call(call);
        self.1
            .seal(1, &msg.nonce, &reply)
            .map(Response::new)
            .map_err(Status::internal)
    }
}
#[derive(Debug)]
pub enum CallFailure {
    Unreachable(String),
    Protocol(String),
}
impl From<String> for CallFailure {
    fn from(reason: String) -> Self {
        Self::Protocol(reason)
    }
}
fn rpc_failure(status: Status) -> CallFailure {
    match status.code() {
        tonic::Code::Unavailable | tonic::Code::DeadlineExceeded | tonic::Code::Cancelled => {
            CallFailure::Unreachable(status.to_string())
        }
        _ => CallFailure::Protocol(status.to_string()),
    }
}
pub async fn send(addr: &str, key: &Key, call: &Call) -> Result<Reply, CallFailure> {
    if matches!(call, Call::Prepare { .. }) {
        use sha2::Digest;
        let bytes = serde_json::to_vec(call).map_err(|e| e.to_string())?;
        if bytes.len() > crate::fragments::MAX {
            return Err("prepare transfer exceeds staging budget".to_string().into());
        }
        if bytes.len() > crate::fragments::CHUNK {
            let id = sha2::Sha256::digest(&bytes).into();
            let mut offset = 0;
            for part in bytes.chunks(crate::fragments::CHUNK) {
                let request = Call::Fragment {
                    id,
                    total: bytes.len(),
                    offset,
                    bytes: part.to_vec(),
                };
                offset += part.len();
                match send_one(addr, key, &request).await? {
                    Reply::FragmentStored { id: seen, end } if seen == id && end == offset => {}
                    Reply::Rejected(e) if e == "fragment staging capacity" => {
                        return Ok(Reply::Unavailable(e));
                    }
                    Reply::Rejected(e) => return Err(e.into()),
                    _ => return Err("incorrect fragment receipt".to_string().into()),
                }
            }
            return send_one(addr, key, &Call::PrepareTransfer { id }).await;
        }
    }
    send_one(addr, key, call).await
}
async fn send_one(addr: &str, key: &Key, call: &Call) -> Result<Reply, CallFailure> {
    let channel = Endpoint::from_shared(addr.to_owned())
        .map_err(|e| e.to_string())?
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(20))
        .connect()
        .await
        .map_err(|e| CallFailure::Unreachable(e.to_string()))?;
    let mut client = WorkerClient::new(channel)
        .max_decoding_message_size(WIRE_LIMIT)
        .max_encoding_message_size(WIRE_LIMIT);
    let mut nonce = [0u8; 24];
    nonce[..8].copy_from_slice(&now().to_be_bytes());
    getrandom::getrandom(&mut nonce[8..]).map_err(|e| e.to_string())?;
    let msg = client
        .call(key.seal(0, &nonce, call)?)
        .await
        .map_err(rpc_failure)?
        .into_inner();
    if msg.nonce != nonce {
        return Err(CallFailure::Protocol("foreign response nonce".into()));
    }
    key.open(1, &msg).map_err(CallFailure::Protocol)
}
