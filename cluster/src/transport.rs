//! Signed requests and replies over gRPC. The nonce binds a reply to one request.
use crate::{
    fragments::{CHUNK, INCOMPLETE_TRANSFER, MAX, MISSING_PREFIX, STAGING_CAPACITY},
    protocol::*,
    rpc::{Envelope, worker_client::WorkerClient, worker_server::Worker as WorkerRpc},
    worker::{Worker, WorkerReply},
};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::{
    io::{self, BufWriter, Write},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OnceCell, Semaphore};
use tonic::{
    Request, Response, Status,
    transport::{Channel, Endpoint},
};
pub const WIRE_LIMIT: usize = 192 * 1024 * 1024;
const BULK_RPC_BYTES: usize = 256 * 1024;
static LARGE_REPLY_DECODERS: Semaphore = Semaphore::const_new(2);
pub(crate) static PREPARE_ENCODERS: Semaphore = Semaphore::const_new(2);
struct SignedJournalBody<W> {
    dest: W,
    mac: Hmac<Sha256>,
}
impl<W: Write> Write for SignedJournalBody<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.dest.write(bytes)?;
        self.mac.update(&bytes[..written]);
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.dest.flush()
    }
}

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
        Ok(json_into_digest(value, self.mac(2, &[], &[]))?
            .finalize()
            .into_bytes()
            .into())
    }
    pub(crate) fn write_journal_body<T: serde::Serialize>(
        &self,
        dest: impl Write,
        value: &T,
        buffer_bytes: usize,
    ) -> Fallible<Hash> {
        let body = SignedJournalBody {
            dest,
            mac: self.mac(2, &[], &[]),
        };
        let mut writer = BufWriter::with_capacity(buffer_bytes, body);
        serde_json::to_writer(&mut writer, value).map_err(|e| e.to_string())?;
        let signed = writer.into_inner().map_err(|e| e.to_string())?;
        Ok(signed.mac.finalize().into_bytes().into())
    }
    pub(crate) fn verify_journal<T: serde::Serialize>(
        &self,
        value: &T,
        tag: &Hash,
    ) -> Fallible<bool> {
        Ok(json_into_digest(value, self.mac(2, &[], &[]))?
            .verify_slice(tag)
            .is_ok())
    }
    fn seal<T: serde::Serialize>(&self, d: u8, nonce: &[u8], value: &T) -> Fallible<Envelope> {
        let payload = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        self.seal_bytes(d, nonce, payload)
    }
    fn seal_bytes(&self, d: u8, nonce: &[u8], payload: Vec<u8>) -> Fallible<Envelope> {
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

fn request_nonce() -> Fallible<[u8; 24]> {
    let mut nonce = [0; 24];
    nonce[..8].copy_from_slice(&now().to_be_bytes());
    getrandom::getrandom(&mut nonce[8..]).map_err(|e| e.to_string())?;
    Ok(nonce)
}

fn authenticate_request(key: &Key, msg: &Envelope) -> Result<Call, Status> {
    let call = key.open(0, msg).map_err(Status::unauthenticated)?;
    if now().abs_diff(u64::from_be_bytes(msg.nonce[..8].try_into().unwrap())) > 60 {
        return Err(Status::unauthenticated("expired request"));
    }
    Ok(call)
}

async fn open_response(key: &Key, nonce: &[u8; 24], msg: Envelope) -> Result<Reply, CallFailure> {
    if msg.nonce != *nonce {
        return Err(CallFailure::Protocol("foreign response nonce".into()));
    }
    if msg.payload.len() < BULK_RPC_BYTES {
        return key.open(1, &msg).map_err(CallFailure::Protocol);
    }
    let permit = LARGE_REPLY_DECODERS
        .acquire()
        .await
        .map_err(|e| e.to_string())?;
    let key = key.clone();
    tokio::task::spawn_blocking(move || {
        // Account for this decode until it finishes, including when its caller is dropped.
        let _permit = permit;
        key.open(1, &msg).map_err(CallFailure::Protocol)
    })
    .await
    .map_err(|e| format!("response decode task: {e}"))?
}

#[derive(Clone)]
pub struct Service(pub Worker, pub Key);
#[tonic::async_trait]
impl WorkerRpc for Service {
    async fn call(&self, req: Request<Envelope>) -> Result<Response<Envelope>, Status> {
        enum Dispatch {
            Immediate(WorkerReply),
            Call(Call),
        }

        let msg = req.into_inner();
        let (nonce, dispatch) = if msg.payload.len() >= BULK_RPC_BYTES {
            let turn = self.0.bulk_turn.clone().lock_owned().await;
            let service = self.clone();
            tokio::task::spawn_blocking(move || {
                // Keep the worker's allowance even when the requesting future is dropped.
                let _turn = turn;
                let call = authenticate_request(&service.1, &msg)?;
                let dispatch = match call {
                    Call::Fragment { .. } | Call::Prepare { .. } => {
                        service.0.ensure_reaper();
                        Dispatch::Immediate(service.0.call(call).into())
                    }
                    call => Dispatch::Call(call),
                };
                Ok::<_, Status>((msg.nonce, dispatch))
            })
            .await
            .map_err(|e| Status::internal(format!("bulk request task: {e}")))??
        } else {
            let call = authenticate_request(&self.1, &msg)?;
            (msg.nonce, Dispatch::Call(call))
        };
        let reply = match dispatch {
            Dispatch::Immediate(reply) => reply,
            Dispatch::Call(call) => self.0.call_rpc(call).await,
        };
        let envelope = if matches!(reply.as_ref(), Reply::Unit(unit) if unit.words.len() >= BULK_RESULT_WORDS)
        {
            let turn = self.0.result_turn.clone().lock_owned().await;
            let key = self.1.clone();
            tokio::task::spawn_blocking(move || {
                let _turn = turn;
                key.seal(1, &nonce, reply.as_ref())
            })
            .await
            .map_err(|e| Status::internal(format!("result response task: {e}")))?
        } else {
            self.1.seal(1, &nonce, reply.as_ref())
        };
        envelope.map(Response::new).map_err(Status::internal)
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

// The receiving end still decodes the same v1 Call variants.
#[derive(serde::Serialize)]
enum PrepareFrame<'a> {
    Prepare {
        grant: &'a Grant,
        revision: u64,
        job: &'a Job,
        checkpoint: &'a Checkpoint,
    },
    Fragment {
        id: Hash,
        total: usize,
        offset: usize,
        bytes: &'a [u8],
    },
}

struct PreparePayload {
    chunks: Vec<Vec<u8>>,
    len: usize,
}

impl PreparePayload {
    fn encode(frame: &impl serde::Serialize) -> Fallible<Self> {
        let payload = Self {
            chunks: vec![Vec::new()],
            len: 0,
        };
        let mut writer = BufWriter::new(payload);
        serde_json::to_writer(&mut writer, frame).map_err(|e| e.to_string())?;
        writer.into_inner().map_err(|e| e.to_string())
    }
}

impl Write for PreparePayload {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX - self.len {
            return Err(io::Error::other("prepare transfer exceeds staging budget"));
        }
        if bytes.is_empty() {
            return Ok(0);
        }
        if self.chunks.last().unwrap().len() == CHUNK {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        let tail = self.chunks.last_mut().unwrap();
        let count = bytes.len().min(CHUNK - tail.len());
        let needed = tail.len() + count;
        // The first chunk also handles small requests, so grow it only as needed.
        if needed > tail.capacity() && needed > CHUNK / 2 {
            tail.reserve_exact(CHUNK - tail.len());
        }
        tail.extend_from_slice(&bytes[..count]);
        self.len += count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) enum PreparedRequest {
    Direct(Vec<u8>),
    Fragmented {
        id: Hash,
        total: usize,
        chunks: Vec<Vec<u8>>,
    },
}

impl PreparedRequest {
    pub(crate) fn encode(
        grant: &Grant,
        revision: u64,
        job: &Job,
        checkpoint: &Checkpoint,
    ) -> Fallible<Self> {
        let PreparePayload {
            mut chunks,
            len: total,
        } = PreparePayload::encode(&PrepareFrame::Prepare {
            grant,
            revision,
            job,
            checkpoint,
        })?;
        if total <= CHUNK {
            return Ok(Self::Direct(chunks.pop().unwrap()));
        }
        let mut digest = Sha256::new();
        for part in &chunks {
            digest.update(part);
        }
        Ok(Self::Fragmented {
            id: digest.finalize().into(),
            total,
            chunks,
        })
    }
}

/// A reusable HTTP/2 connection to one worker. Every request still has its own nonce.
pub struct Connection {
    address: String,
    channel: OnceCell<Channel>,
}
impl Connection {
    pub fn new(address: &str) -> Self {
        Self {
            address: address.to_owned(),
            channel: OnceCell::new(),
        }
    }

    pub async fn send(&self, key: &Key, call: &Call) -> Result<Reply, CallFailure> {
        if let Call::Prepare {
            grant,
            revision,
            job,
            checkpoint,
        } = call
        {
            let request = PreparedRequest::encode(grant, *revision, job, checkpoint)?;
            return self.send_prepared(key, request).await;
        }
        self.send_one(key, call).await
    }

    pub(crate) async fn send_prepared(
        &self,
        key: &Key,
        request: PreparedRequest,
    ) -> Result<Reply, CallFailure> {
        let (id, total, chunks) = match request {
            PreparedRequest::Direct(bytes) if bytes.len() >= BULK_RPC_BYTES => {
                return self
                    .send_bulk(key, move |key, nonce| key.seal_bytes(0, nonce, bytes))
                    .await;
            }
            PreparedRequest::Direct(bytes) => {
                return self
                    .send_signed(key, async move || {
                        key.seal_bytes(0, &request_nonce()?, bytes)
                    })
                    .await;
            }
            PreparedRequest::Fragmented { id, total, chunks } => (id, total, chunks),
        };
        // Consume acknowledged chunks immediately rather than retaining the whole request.
        for (index, part) in chunks.into_iter().enumerate() {
            let offset = index * CHUNK;
            let expected_end = offset + part.len();
            let reply = self
                .send_bulk(key, move |key, nonce| {
                    key.seal(
                        0,
                        nonce,
                        &PrepareFrame::Fragment {
                            id,
                            total,
                            offset,
                            bytes: &part,
                        },
                    )
                })
                .await?;
            match reply {
                Reply::FragmentStored { id: seen, end } if seen == id && end == expected_end => {}
                // The worker may have restarted between acknowledged fragments.
                Reply::Rejected(e) if matches!(e.as_str(), STAGING_CAPACITY | MISSING_PREFIX) => {
                    return Ok(Reply::Unavailable(e));
                }
                Reply::Rejected(e) => return Err(e.into()),
                _ => return Err("incorrect fragment receipt".to_string().into()),
            }
        }
        match self.send_one(key, &Call::PrepareTransfer { id }).await? {
            Reply::Rejected(e) if e == INCOMPLETE_TRANSFER => Ok(Reply::Unavailable(e)),
            reply => Ok(reply),
        }
    }

    async fn send_one(
        &self,
        key: &Key,
        call: &impl serde::Serialize,
    ) -> Result<Reply, CallFailure> {
        self.send_signed(key, async || key.seal(0, &request_nonce()?, call))
            .await
    }

    async fn send_bulk(
        &self,
        key: &Key,
        sign: impl FnOnce(&Key, &[u8]) -> Fallible<Envelope> + Send + 'static,
    ) -> Result<Reply, CallFailure> {
        self.send_signed(key, async move || {
            let permit = PREPARE_ENCODERS
                .acquire()
                .await
                .map_err(|e| e.to_string())?;
            let key = key.clone();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                sign(&key, &request_nonce()?)
            })
            .await
            .map_err(|e| format!("prepare signing task: {e}"))?
        })
        .await
    }

    async fn send_signed(
        &self,
        key: &Key,
        sign: impl AsyncFnOnce() -> Fallible<Envelope>,
    ) -> Result<Reply, CallFailure> {
        let channel = self
            .channel
            .get_or_try_init(|| async {
                Endpoint::from_shared(self.address.clone())
                    .map_err(|e| CallFailure::Protocol(e.to_string()))?
                    .connect_timeout(Duration::from_secs(3))
                    .timeout(Duration::from_secs(20))
                    .connect()
                    .await
                    .map_err(|e| CallFailure::Unreachable(e.to_string()))
            })
            .await?;
        let mut client = WorkerClient::new(channel.clone())
            .max_decoding_message_size(WIRE_LIMIT)
            .max_encoding_message_size(WIRE_LIMIT);
        let envelope = sign().await?;
        let nonce = envelope.nonce.as_slice().try_into().unwrap();
        let msg = client
            .call(envelope)
            .await
            .map_err(rpc_failure)?
            .into_inner();
        open_response(key, &nonce, msg).await
    }
}
/// Send a single authenticated call, including any fragments on the same connection.
pub async fn send(addr: &str, key: &Key, call: &Call) -> Result<Reply, CallFailure> {
    Connection::new(addr).send(key, call).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    #[test]
    fn large_response_decoding_yields_while_control_responses_stay_inline() {
        use std::{future::poll_fn, task::Poll};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let key = Key::new(&[47; 32]).unwrap();
            let nonce = [4; 24];
            let expected = Reply::Unit(Unit {
                grant: Grant {
                    id: "client-reply".into(),
                    job: [1; 32],
                    generation: 1,
                    node: "local".into(),
                    boot: [2; 32],
                },
                start: 0,
                end: BULK_RESULT_WORDS,
                words: vec![3.0_f32.to_bits(); BULK_RESULT_WORDS],
                checksum: [3; 32],
            });
            let large = key.seal(1, &nonce, &expected).unwrap();
            assert!(large.payload.len() >= BULK_RPC_BYTES);
            let control = key.seal(1, &nonce, &Reply::Released).unwrap();
            let mut wrong_tag = large.clone();
            wrong_tag.tag[0] ^= 1;

            let (started, parked) = tokio::sync::oneshot::channel();
            let (resume, held) = std::sync::mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(2)).unwrap();
            });
            parked.await.unwrap();
            let mut reply = Box::pin(open_response(&key, &nonce, large.clone()));
            let first = poll_fn(|cx| Poll::Ready(reply.as_mut().poll(cx))).await;
            let yielded = first.is_pending();
            drop(reply);
            let still_decoding = LARGE_REPLY_DECODERS.available_permits() == 1;
            let visible = open_response(&key, &nonce, control).await;
            let mismatch = open_response(&key, &[5; 24], wrong_tag.clone()).await;
            resume.send(()).unwrap();
            blocker.await.unwrap();
            let decoded = open_response(&key, &nonce, large).await.unwrap();
            let unauthenticated = open_response(&key, &nonce, wrong_tag).await;

            assert!(yielded, "large reply was decoded on the client RPC thread");
            assert!(still_decoding, "cancellation released admission before decoding finished");
            assert!(matches!(visible, Ok(Reply::Released)));
            assert!(matches!(mismatch, Err(CallFailure::Protocol(e)) if e == "foreign response nonce"));
            assert!(matches!(unauthenticated, Err(CallFailure::Protocol(e)) if e == "envelope authentication"));
            assert_eq!(
                key.seal(1, &nonce, &decoded).unwrap(),
                key.seal(1, &nonce, &expected).unwrap()
            );
        });
    }

    #[test]
    fn fragments_yield_while_info_stays_responsive() {
        use forest_p::{Coordinator, CpuConfig};
        use std::{future::poll_fn, pin::pin, task::Poll};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let cpu = Coordinator::new(CpuConfig {
                workers: 1,
                ..Default::default()
            })
            .unwrap();
            let key = Key::new(&[45; 32]).unwrap();
            let service = Service(
                Worker::new(cpu, "test".into(), 1, 4096).unwrap(),
                key.clone(),
            );
            let mut nonce = [0u8; 24];
            nonce[..8].copy_from_slice(&now().to_be_bytes());
            let request = |call: &Call| Request::new(key.seal(0, &nonce, call).unwrap());
            for size in [64, CHUNK] {
                let bytes = vec![17; size];
                let id = Sha256::digest(&bytes).into();
                let fragment = request(&Call::Fragment {
                    id,
                    total: size,
                    offset: 0,
                    bytes,
                });
                let info = request(&Call::Info);

                let (started, parked) = tokio::sync::oneshot::channel();
                let (resume, held) = std::sync::mpsc::channel();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(2)).unwrap();
                });
                parked.await.unwrap();
                let mut upload = pin!(service.call(fragment));
                let first = poll_fn(|cx| Poll::Ready(upload.as_mut().poll(cx))).await;
                let yielded = first.is_pending();
                let busy = service.0.bulk_turn.try_lock().is_err();
                let visible = service.call(info).await.unwrap().into_inner();
                resume.send(()).unwrap();
                blocker.await.unwrap();
                let received = match first {
                    Poll::Pending => upload.await,
                    Poll::Ready(value) => value,
                }
                .unwrap()
                .into_inner();

                assert!(yielded, "fragment processing ran on the RPC thread");
                assert!(
                    busy,
                    "fragment processing bypassed the worker's admission limit"
                );
                assert!(matches!(
                    key.open::<Reply>(1, &visible).unwrap(),
                    Reply::Info(_)
                ));
                assert!(matches!(key.open::<Reply>(1, &received).unwrap(),
                    Reply::FragmentStored { id: seen, end } if seen == id && end == size));
            }
        });
    }

    #[test]
    fn cached_large_step_reply_yields_before_encoding() {
        use forest_p::{Coordinator, CpuConfig};
        use std::{future::poll_fn, pin::pin, task::Poll};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let cpu = Coordinator::new(CpuConfig {
                workers: 1,
                ..Default::default()
            })
            .unwrap();
            let worker = Worker::new(cpu, "test".into(), 1, 8 << 20).unwrap();
            let Reply::Info(info) = worker.call(Call::Info) else {
                panic!("expected worker info")
            };
            let len = 65_536;
            let job = Job {
                id: "large-reply".into(),
                device: Device::Cpu,
                required_adapter: None,
                gpu_memory_bytes: 0,
                grain: len,
                work: Work::Add {
                    a: vec![1.; len],
                    b: vec![2.; len],
                },
            };
            let digest = hash(&job).unwrap();
            let grant = Grant {
                id: job.id.clone(),
                job: digest,
                generation: 1,
                node: info.node,
                boot: info.boot,
            };
            assert!(matches!(
                worker.call(Call::Prepare {
                    grant: grant.clone(),
                    revision: info.revision,
                    job: Box::new(job),
                    checkpoint: Checkpoint::new(digest, 0, vec![]).unwrap(),
                }),
                Reply::Prepared(..)
            ));
            let step = || Call::Step {
                grant: grant.clone(),
                start: 0,
            };
            let cached = tokio::time::timeout(Duration::from_secs(4), async {
                loop {
                    let result = worker.call_rpc(step()).await;
                    match result.as_ref() {
                        Reply::Unit(_) => break result,
                        Reply::Pending => tokio::task::yield_now().await,
                        reply => panic!("unexpected step reply: {reply:?}"),
                    }
                }
            })
            .await
            .unwrap();
            let Reply::Unit(unit) = cached.as_ref() else {
                unreachable!()
            };
            assert!(unit.verify().unwrap());
            assert_eq!(unit.words, vec![3.0_f32.to_bits(); len]);
            let key = Key::new(&[46; 32]).unwrap();
            let service = Service(worker, key.clone());
            let mut nonce = [0; 24];
            nonce[..8].copy_from_slice(&now().to_be_bytes());
            let request = |call: &Call| Request::new(key.seal(0, &nonce, call).unwrap());
            let (started, parked) = tokio::sync::oneshot::channel();
            let (resume, held) = std::sync::mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(2)).unwrap();
            });
            parked.await.unwrap();

            let mut response = pin!(service.call(request(&step())));
            let first = poll_fn(|cx| Poll::Ready(response.as_mut().poll(cx))).await;
            let yielded = first.is_pending();
            let busy = service.0.result_turn.try_lock().is_err();
            let info = service
                .call(request(&Call::Info))
                .await
                .unwrap()
                .into_inner();
            resume.send(()).unwrap();
            blocker.await.unwrap();
            let envelope = match first {
                Poll::Pending => response.await,
                Poll::Ready(value) => value,
            }
            .unwrap()
            .into_inner();

            assert!(yielded, "large cached unit was encoded on the RPC thread");
            assert!(busy, "large response bypassed the worker's result limit");
            assert!(matches!(
                key.open::<Reply>(1, &info).unwrap(),
                Reply::Info(_)
            ));
            assert_eq!(envelope, key.seal(1, &nonce, cached.as_ref()).unwrap());
        });
    }

    #[test]
    fn borrowed_prepare_and_fragment_frames_match_v1_envelopes() {
        let key = Key::new(&[5; 32]).unwrap();
        let nonce = [8; 24];
        let job = Box::new(Job {
            id: "prepare 构建".into(),
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
            work: Work::Add {
                a: vec![1.25, 2.5],
                b: vec![3.75, 5.0],
            },
        });
        let digest = hash(&job).unwrap();
        let grant = Grant {
            id: job.id.clone(),
            job: digest,
            generation: 7,
            node: "peer".into(),
            boot: [6; 32],
        };
        let checkpoint = Checkpoint::new(digest, 1, vec![5.0_f32.to_bits()]).unwrap();
        let PreparedRequest::Direct(prepare_bytes) =
            PreparedRequest::encode(&grant, 21, &job, &checkpoint).unwrap()
        else {
            panic!("small prepare was fragmented");
        };
        let staged = Call::Prepare {
            grant,
            revision: 21,
            job,
            checkpoint,
        };
        assert_eq!(
            key.seal_bytes(0, &nonce, prepare_bytes).unwrap(),
            key.seal(0, &nonce, &staged).unwrap()
        );
        let bytes = [0, 1, 9, 10, 127, 255];
        let id = Sha256::digest(bytes).into();
        let fragment = PrepareFrame::Fragment {
            id,
            total: CHUNK + bytes.len(),
            offset: CHUNK,
            bytes: &bytes,
        };
        let owned = Call::Fragment {
            id,
            total: CHUNK + bytes.len(),
            offset: CHUNK,
            bytes: bytes.to_vec(),
        };
        assert_eq!(
            key.seal(0, &nonce, &fragment).unwrap(),
            key.seal(0, &nonce, &owned).unwrap()
        );
    }

    #[test]
    fn prepared_transfer_id_covers_the_unchanged_v1_payload() {
        let len = 1 << 17;
        let job = Box::new(Job {
            id: "fragmented".into(),
            device: Device::Cpu,
            required_adapter: None,
            gpu_memory_bytes: 0,
            grain: 1,
            work: Work::Add {
                a: vec![1.25; len],
                b: vec![2.5; len],
            },
        });
        let digest = hash(&job).unwrap();
        let grant = Grant {
            id: job.id.clone(),
            job: digest,
            generation: 1,
            node: "peer".into(),
            boot: [5; 32],
        };
        let checkpoint = Checkpoint::new(digest, 1, vec![3.75_f32.to_bits()]).unwrap();
        let PreparedRequest::Fragmented { id, total, chunks } =
            PreparedRequest::encode(&grant, 3, &job, &checkpoint).unwrap()
        else {
            panic!("large prepare was sent directly");
        };
        let original = serde_json::to_vec(&Call::Prepare {
            grant,
            revision: 3,
            job,
            checkpoint,
        })
        .unwrap();
        let original_id: Hash = Sha256::digest(&original).into();
        assert_eq!(id, original_id);
        assert_eq!(total, original.len());
        assert_eq!(chunks, original.chunks(CHUNK).collect::<Vec<_>>());
    }

    #[test]
    fn prepare_payload_keeps_exact_v1_fragment_boundaries() {
        for size in [16, CHUNK, CHUNK + 1, 2 * CHUNK + 9] {
            // The JSON quotes account for the remaining two bytes.
            let frame = "x".repeat(size - 2);
            let payload = PreparePayload::encode(&frame).unwrap();
            assert_eq!(payload.len, size);
            assert!(payload.chunks.iter().all(|part| part.capacity() <= CHUNK));
            let legacy = serde_json::to_vec(&frame).unwrap();
            assert_eq!(payload.chunks, legacy.chunks(CHUNK).collect::<Vec<_>>());
        }

        let mut payload = PreparePayload {
            chunks: vec![Vec::new()],
            len: MAX - 1,
        };
        let failure = payload.write_all(b"xx").unwrap_err();
        assert_eq!(
            failure.to_string(),
            "prepare transfer exceeds staging budget"
        );
        assert!(payload.chunks[0].is_empty());
    }

    #[test]
    fn streamed_digests_match_the_original_v1_bytes() {
        struct ShortWriter(Vec<u8>);
        impl Write for ShortWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.write(&bytes[..bytes.len().min(997)])
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let key = Key::new(&[1; 32]).unwrap();
        let mut value = (
            "journal, \n\"\\\t",
            (0_u32..24_000)
                .map(|word| word.wrapping_mul(1_000_003))
                .collect::<Vec<_>>(),
        );
        let bytes = serde_json::to_vec(&value).unwrap();
        let expected = <Hash>::from(Sha256::digest(&bytes));
        assert_eq!(hash(&value).unwrap(), expected);
        assert_eq!(hash_with_len(&value).unwrap(), (expected, bytes.len()));
        let tag: Hash = key.mac(2, &[], &bytes).finalize().into_bytes().into();
        assert_eq!(key.sign_journal(&value).unwrap(), tag);
        let mut serialized_body = ShortWriter(Vec::new());
        assert_eq!(
            key.write_journal_body(&mut serialized_body, &value, 64 * 1024)
                .unwrap(),
            tag
        );
        assert_eq!(serialized_body.0, bytes);
        assert!(key.verify_journal(&value, &tag).unwrap());
        *value.1.last_mut().unwrap() ^= 1;
        assert!(!key.verify_journal(&value, &tag).unwrap());
    }

    #[test]
    fn authenticate_exact_bytes_role_and_request_nonce() {
        assert!(matches!(
            rpc_failure(Status::unauthenticated("wrong key")),
            CallFailure::Protocol(_)
        ));
        assert!(matches!(
            rpc_failure(Status::unavailable("offline")),
            CallFailure::Unreachable(_)
        ));
        let k = Key::new(&[1; 32]).unwrap();
        let n = [5; 24];
        let mut m = k.seal(0, &n, &Call::Info).unwrap();
        assert!(matches!(k.open::<Call>(0, &m), Ok(Call::Info)));
        assert!(k.open::<Call>(1, &m).is_err());
        m.payload.push(32);
        assert!(k.open::<Call>(0, &m).is_err());
        let mut r = k.seal(1, &n, &Reply::Pending).unwrap();
        r.nonce[1] ^= 1;
        assert!(k.open::<Reply>(1, &r).is_err());
    }
}
