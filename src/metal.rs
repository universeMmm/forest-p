use crate::{
    ComputeSpec, VectorOp,
    auth::Signer,
    coordinator::{Grant, Report},
    model::{JobError, SubmitError},
};
use std::{
    sync::{Arc, Mutex, OnceLock, mpsc},
    time::Duration,
};
use tokio::sync::{Semaphore, mpsc::Sender};
use wgpu::BufferUsages;

const DOT_INPUT_BYTES: u64 = 8 << 20;
const DOT_GROUPS: usize = 128;
const READBACK_TIMEOUT: Duration = Duration::from_secs(10);

/// One immutable right-hand matrix per job, shared by its Metal row blocks.
pub(crate) type JobBuffer = Arc<OnceLock<wgpu::Buffer>>;

pub(crate) struct MetalExecutor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    matrix4: wgpu::ComputePipeline,
    vector_add: wgpu::ComputePipeline,
    vector_dot: wgpu::ComputePipeline,
    dot_inputs: Mutex<[Option<wgpu::Buffer>; 2]>,
    // The physical permit serializes use of this reusable counter pair and readback.
    counters: Option<PassProbe>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    detailed_trace: bool,
    slots: Arc<Semaphore>,
    failure: Arc<Mutex<Option<String>>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) demand: crate::coordinator::adaptive::Demand,
    pub name: String,
    #[cfg(test)]
    pub cancel_next_map: std::sync::atomic::AtomicBool,
}

impl MetalExecutor {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn memory_usage(&self) -> Option<(u64, u64)> {
        use objc2_metal::MTLDevice;
        let hal = unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }?;
        let native = hal.raw_device();
        let rec = native.recommendedMaxWorkingSetSize();
        (rec > 0).then(|| (native.currentAllocatedSize() as u64, rec))
    }
    pub(crate) async fn binary_pipeline(
        &self,
        name: &str,
        expression: &str,
    ) -> Result<wgpu::ComputePipeline, SubmitError> {
        let source=format!("struct Dimensions {{ count:u32, pad0:u32, pad1:u32, pad2:u32 }}
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<f32>;
@group(0) @binding(3) var<uniform> shape:Dimensions;
@compute @workgroup_size(64) fn kernel(@builtin(global_invocation_id) id:vec3<u32>){{if id.x<shape.count{{let x=a[id.x];let y=b[id.x];out[id.x]=({expression});}}}}");
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some("kernel"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = scope.pop().await {
            return Err(SubmitError::Initialization(e.to_string()));
        }
        Ok(pipeline)
    }
    pub(crate) async fn with_features(features: wgpu::Features) -> Result<Self, SubmitError> {
        Self::for_adapter(features, None).await
    }
    pub(crate) async fn for_adapter(
        features: wgpu::Features,
        index: Option<usize>,
    ) -> Result<Self, SubmitError> {
        if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::METAL) {
            return Err(SubmitError::Initialization(
                "Metal is unavailable on this platform".into(),
            ));
        }
        let mut descriptor = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        };
        descriptor
            .flags
            .remove(wgpu::InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION);
        let instance = wgpu::Instance::new(descriptor);
        let adapter = if let Some(index) = index {
            instance
                .enumerate_adapters(wgpu::Backends::METAL)
                .await
                .into_iter()
                .nth(index)
                .ok_or_else(|| {
                    SubmitError::Initialization(format!("no Metal adapter at index {index}"))
                })?
        } else {
            instance
                .request_adapter(&Default::default())
                .await
                .map_err(|err| SubmitError::Initialization(format!("Metal adapter: {err}")))?
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let detailed_trace = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let features = features
            | (adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::MAPPABLE_PRIMARY_BUFFERS));
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            })
            .await
            .map_err(|err| SubmitError::Initialization(format!("Metal device: {err}")))?;
        let failure = Arc::new(Mutex::new(None));
        let lost = failure.clone();
        device.set_device_lost_callback(move |reason, message| {
            lost.lock()
                .unwrap()
                .get_or_insert_with(|| format!("device lost ({reason:?}): {message}"));
        });
        let errors = failure.clone();
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            errors
                .lock()
                .unwrap()
                .get_or_insert_with(|| err.to_string());
        }));
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::include_wgsl!("matmul_rows.wgsl"));
        let make_pipeline = |module: &wgpu::ShaderModule, name: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipeline = make_pipeline(&shader, "metal.rows.v1", "multiply");
        let shader4 = device.create_shader_module(wgpu::include_wgsl!("matmul_rows4.wgsl"));
        let matrix4 = make_pipeline(&shader4, "matrix row register tile", "multiply4");
        let vectors = device.create_shader_module(wgpu::include_wgsl!("vector.wgsl"));
        let vector_add = make_pipeline(&vectors, "metal.vector_add_f32.v1", "add");
        let vector_dot = make_pipeline(&vectors, "metal.vector_dot_f32.v2", "dot");
        if let Some(err) = validation.pop().await {
            return Err(SubmitError::Initialization(err.to_string()));
        }
        let counters = features
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| PassProbe::new(&device));
        Ok(Self {
            counters,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            detailed_trace,
            device,
            queue,
            pipeline,
            matrix4,
            vector_add,
            vector_dot,
            dot_inputs: Default::default(),
            slots: Arc::new(Semaphore::new(1)),
            failure,
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            demand: Default::default(),
            name: info.name,
            #[cfg(test)]
            cancel_next_map: Default::default(),
        })
    }

    pub(crate) fn has_free_slot(&self) -> bool {
        self.slots.available_permits() > 0
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) fn try_reserve(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        self.slots.clone().try_acquire_owned().ok()
    }
    pub(crate) async fn reserve(&self) -> Result<tokio::sync::OwnedSemaphorePermit, JobError> {
        self.slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| JobError::Stopped)
    }

    pub async fn execute(
        self: &Arc<Self>,
        spec: Arc<ComputeSpec>,
        grant: Arc<Grant>,
        b: JobBuffer,
        signer: Signer,
        replies: Sender<Result<Report, JobError>>,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        dispatch: crate::timing::TimedDispatch,
    ) -> Result<(), JobError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let crate::timing::TimedDispatch { trace, reservation } = dispatch;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let work = spec.work(grant.block.rows.len());
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let ticket = trace.as_deref().filter(|_| reservation.is_none()).map(|t| {
            self.demand
                .enter(grant.job.clone(), grant.task, work, &t.queue)
        });
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
        let reservation = None;
        let slot = match reservation {
            Some(slot) => slot,
            None => self.reserve().await?,
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        drop(ticket);
        let backend = self.clone();
        let task = grant.task;
        let attempt_generation = grant.generation;
        let ticket = grant.ticket.clone();
        if let Some(t) = &ticket {
            t.accept();
        }
        tokio::spawn(async move {
            let work = tokio::task::spawn_blocking(move || {
                let _slot = slot;
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                let start = trace.as_ref().map(|_| crate::timing::now_ns());
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                let _active = trace
                    .as_ref()
                    .zip(start)
                    .map(|(t, start)| t.start_gpu(task, work, start));
                let service_start = std::time::Instant::now();
                let (values, compute) = backend
                    .compute(
                        &spec,
                        std::slice::from_ref(&grant),
                        &b,
                        #[cfg(all(
                            target_os = "macos",
                            target_arch = "aarch64",
                            feature = "metal"
                        ))]
                        trace.as_deref(),
                    )
                    .map_err(|reason| JobError::Metal { task, reason })?;
                if let ComputeSpec::Vector(s) = spec.as_ref()
                    && let Some(k) = &s.kernel
                {
                    let range = grant.block.rows.clone();
                    if s.a[range.clone()]
                        .iter()
                        .zip(&s.b[range])
                        .zip(&values)
                        .any(|((&x, &y), &v)| (k.kernel.cpu)(x, y).to_bits() != v as u32)
                    {
                        return Err(JobError::InvalidResult {
                            task,
                            reason: "registered Metal output differs from CPU numerical contract",
                        });
                    }
                }
                let report = Report::seal(&grant, values, &signer);
                grant.record_execution(
                    crate::ExecutionScope::Block,
                    compute,
                    service_start.elapsed(),
                );
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                if let (Some(start), Some(trace)) = (start, trace.as_ref()) {
                    trace.record_service(
                        1,
                        crate::ServiceSample {
                            task: grant.task,
                            work,
                            elapsed_ns: crate::timing::now_ns() - start,
                        },
                    );
                }
                Ok(report)
            })
            .await
            .unwrap_or_else(|err| {
                Err(JobError::Metal {
                    task,
                    reason: err.to_string(),
                })
            });
            if let Some(t) = ticket {
                t.terminal(work.is_ok());
                t.release();
            }
            let _ = replies
                .send(work.map_err(|error| JobError::Attempt {
                    task,
                    generation: attempt_generation,
                    error: Box::new(error),
                }))
                .await;
        });
        Ok(())
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) fn timed(&self) -> bool {
        self.detailed_trace
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    pub(crate) fn finish_trace(&self, trace: &crate::timing::Trace) -> crate::timing::Timeline {
        trace.finish(&self.device)
    }

    fn check_device(&self) -> Result<(), String> {
        match self.failure.lock().unwrap().clone() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn matrix_kernel(&self, cols: usize) -> (&wgpu::ComputePipeline, usize) {
        if cols.is_multiple_of(4) {
            (&self.matrix4, 32)
        } else {
            (&self.pipeline, 8)
        }
    }

    pub(crate) fn grid_for(
        &self,
        rows: &std::ops::Range<usize>,
        spec: &ComputeSpec,
    ) -> Result<[u32; 2], String> {
        let limits = self.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let (sizes, dispatch) = match spec {
            ComputeSpec::Matrix(s) => {
                let cols = s.b.shape().1;
                let (_, tile) = self.matrix_kernel(cols);
                (
                    [
                        rows.len() * s.a.shape().1,
                        s.b.values().len(),
                        rows.len() * cols,
                    ],
                    [cols.div_ceil(tile), rows.len().div_ceil(tile)],
                )
            }
            ComputeSpec::Vector(s) => {
                if s.kernel.as_ref().is_some_and(|k| k.pipeline.is_none()) {
                    return Err("kernel has no Metal implementation".into());
                }
                let group_count = match s.op {
                    VectorOp::Add | VectorOp::Registered(_) => rows.len().div_ceil(64),
                    VectorOp::Dot => 1,
                };
                (
                    [
                        rows.len(),
                        rows.len(),
                        if s.op == VectorOp::Dot { 1 } else { rows.len() },
                    ],
                    [group_count, 1],
                )
            }
        };
        for words in sizes {
            if words as u64 > limit / 4 || words > u32::MAX as usize {
                return Err("row block exceeds Metal binding or index limits".into());
            }
        }
        let grid = dispatch.map(|v| u32::try_from(v).unwrap_or(u32::MAX));
        if grid
            .iter()
            .any(|&size| size > limits.max_compute_workgroups_per_dimension)
        {
            return Err("row block exceeds Metal dispatch limits".into());
        }
        Ok(grid)
    }

    /// Physical binding and fairness limits; the last logical block may be short.
    pub(crate) fn dot_batch_size(&self, block_len: usize) -> usize {
        let limits = self.device.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(DOT_INPUT_BYTES);
        ((bytes / 4) as usize / block_len)
            .clamp(1, DOT_GROUPS)
            .min(limits.max_compute_workgroups_per_dimension as usize)
    }

    fn pack_dot_input(
        &self,
        operand: usize,
        values: &[f32],
        grants: &[Arc<Grant>],
        words: usize,
    ) -> Result<wgpu::Buffer, String> {
        // On unified-memory Metal, MAP_WRITE | STORAGE lets the GPU read from
        // the CPU-filled allocation directly. Other adapters use staging.
        let mut usage = BufferUsages::STORAGE;
        if self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        {
            usage |= BufferUsages::MAP_WRITE;
        }
        let bytes = words as u64 * 4;
        let cached = self.dot_inputs.lock().unwrap()[operand].take();
        let buffer = if let Some(buffer) = cached.filter(|b| b.size() >= bytes) {
            // The shared Metal slot covers filling, GPU use and payload readback.
            // Remap only after the previous successful submission completed.
            let (tx, rx) = mpsc::sync_channel(1);
            buffer
                .slice(..bytes)
                .map_async(wgpu::MapMode::Write, move |status| {
                    let _ = tx.send(status);
                });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(READBACK_TIMEOUT),
                })
                .map_err(|e| e.to_string())?;
            rx.recv_timeout(READBACK_TIMEOUT)
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            buffer
        } else {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("packed dot operand"),
                size: bytes,
                usage,
                mapped_at_creation: true,
            })
        };
        {
            let mut view = buffer
                .get_mapped_range_mut(..bytes)
                .map_err(|e| e.to_string())?;
            let mut offset = 0;
            for grant in grants {
                let data = bytemuck::cast_slice(&values[grant.block.rows.clone()]);
                view.slice(offset..offset + data.len())
                    .copy_from_slice(data);
                offset += data.len();
            }
        }
        buffer.unmap();
        Ok(buffer)
    }

    /// Read and seal one batch on the caller's blocking worker under its physical permit.
    pub(crate) fn dot_reports(
        &self,
        spec: &ComputeSpec,
        grants: &[Arc<Grant>],
        signer: &Signer,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))] trace: Option<
            &crate::timing::Trace,
        >,
    ) -> Result<Vec<Report>, JobError> {
        let service_start = std::time::Instant::now();
        let (values, compute) = self
            .compute(
                spec,
                grants,
                &OnceLock::new(),
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
                trace,
            )
            .map_err(|reason| JobError::Metal {
                task: grants[0].task,
                reason,
            })?;
        if values.len() != grants.len() {
            return Err(JobError::Incomplete);
        }
        let reports = grants
            .iter()
            .zip(values)
            .map(|(grant, value)| Report::seal(grant, vec![value], signer))
            .collect();
        let service = service_start.elapsed();
        let scope = if grants.len() == 1 {
            crate::ExecutionScope::Block
        } else {
            crate::ExecutionScope::MetalBatch {
                first_task: grants[0].task,
                blocks: grants.len(),
                block_len: grants[0].block.rows.len(),
                last_len: grants.last().unwrap().block.rows.len(),
            }
        };
        for grant in grants {
            grant.record_execution(scope, compute, service);
        }
        Ok(reports)
    }

    fn compute(
        &self,
        spec: &ComputeSpec,
        grants: &[Arc<Grant>],
        shared_b: &OnceLock<wgpu::Buffer>,
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))] trace: Option<
            &crate::timing::Trace,
        >,
    ) -> Result<(Vec<i32>, Option<Duration>), String> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let prepare = trace.map(|_| crate::timing::now_ns());
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|err| err.to_string())?;
        self.check_device()?;
        let grant = &grants[0];
        let rows = grant.block.rows.clone();
        let mut grid = self.grid_for(&rows, spec)?;
        let mut output_len = grant.block.output_len;
        let shared_memory = self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let shared_matrix = shared_memory && matches!(spec, ComputeSpec::Matrix(_));
        let upload = |label, contents: &[u8], usage| {
            if shared_matrix {
                use wgpu::util::DeviceExt;
                return self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage: usage | BufferUsages::MAP_WRITE,
                    });
            }
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: contents.len() as u64,
                usage: usage | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, contents);
            buffer
        };
        let local_b;
        let (a, b, pipeline, shape) = match spec {
            ComputeSpec::Matrix(s) => {
                let inner = s.a.shape().1;
                let cols = s.b.shape().1;
                let a = upload(
                    "A rows",
                    bytemuck::cast_slice(&s.a.values()[rows.start * inner..rows.end * inner]),
                    BufferUsages::STORAGE,
                );
                let b = shared_b.get_or_init(|| {
                    upload(
                        "B",
                        bytemuck::cast_slice(s.b.values()),
                        BufferUsages::STORAGE,
                    )
                });
                (
                    a,
                    b,
                    self.matrix_kernel(cols).0,
                    [rows.len() as u32, inner as u32, cols as u32, 0],
                )
            }
            ComputeSpec::Vector(s) if s.op == VectorOp::Dot => {
                let words = grants.iter().map(|g| g.block.rows.len()).sum::<usize>();
                let a = self.pack_dot_input(0, &s.a, grants, words)?;
                local_b = self.pack_dot_input(1, &s.b, grants, words)?;
                output_len = grants.len();
                grid = [grants.len() as u32, 1];
                (
                    a,
                    &local_b,
                    &self.vector_dot,
                    [words as u32, rows.len() as u32, 0, 0],
                )
            }
            ComputeSpec::Vector(s) => {
                let a = upload(
                    "vector A",
                    bytemuck::cast_slice(&s.a[rows.clone()]),
                    BufferUsages::STORAGE,
                );
                local_b = upload(
                    "vector B",
                    bytemuck::cast_slice(&s.b[rows.clone()]),
                    BufferUsages::STORAGE,
                );
                let pipeline = match &s.kernel {
                    Some(k) => k.pipeline.as_ref().ok_or("no Metal implementation")?,
                    None => &self.vector_add,
                };
                (a, &local_b, pipeline, [rows.len() as u32, 0, 0, 0])
            }
        };
        let dot = matches!(spec, ComputeSpec::Vector(s) if s.op == VectorOp::Dot);
        let shared = (dot && shared_memory) || shared_matrix;
        let params = if shared {
            use wgpu::util::DeviceExt;
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("block dimensions"),
                    contents: bytemuck::cast_slice(&shape),
                    usage: BufferUsages::UNIFORM | BufferUsages::MAP_WRITE,
                })
        } else {
            upload(
                "block shape",
                bytemuck::cast_slice(&shape),
                BufferUsages::UNIFORM,
            )
        };
        let bytes = output_len as u64 * 4;
        let allocate = |label, size, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let c = allocate(
            "C rows",
            bytes,
            BufferUsages::STORAGE
                | if shared {
                    BufferUsages::MAP_READ
                } else {
                    BufferUsages::COPY_SRC
                },
        );
        let probe = self.counters.as_ref();
        let staging = (!shared).then(|| {
            allocate(
                "C readback",
                bytes,
                BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            )
        });
        let buffers = [&a, b, &c, &params];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: if binding < 2 && dot {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(u64::from(shape[0]) * 4),
                    })
                } else {
                    buffer.as_entire_binding()
                },
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("row buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let desc = wgpu::ComputePassDescriptor {
                timestamp_writes: probe.map(PassProbe::writes),
                ..Default::default()
            };
            let mut pass = encoder.begin_compute_pass(&desc);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(grid[0], grid[1], 1);
        }
        if let Some(readback) = &staging {
            encoder.copy_buffer_to_buffer(&c, 0, readback, 0, bytes);
        }
        let command = encoder.finish();
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let encoded = trace.map(|_| crate::timing::now_ns());
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let before = trace.map(|t| t.begin(&self.device));
        let index = self.queue.submit([command]);
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let submitted = trace.map(|_| crate::timing::now_ns());
        let values = self.read_submission(staging.as_ref().unwrap_or(&c), index, |output| {
            let (words, remainder) = output.as_chunks::<4>();
            if !remainder.is_empty() || words.len() != output_len {
                return Err("readback length differs from the granted row block".into());
            }
            let mut values = Vec::new();
            values
                .try_reserve_exact(output_len)
                .map_err(|error| error.to_string())?;
            values.extend(words.iter().copied().map(i32::from_le_bytes));
            Ok(values)
        })?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let read_ns = trace.map(|_| crate::timing::now_ns());
        let raw = if let Some(probe) = probe {
            // Resolve only after the measured pass completed on Metal.
            let mut encoder = self.device.create_command_encoder(&Default::default());
            probe.resolve(&mut encoder);
            let submitted = self.queue.submit([encoder.finish()]);
            self.read_submission(&probe.readback, submitted, |bytes| Ok(probe.raw(bytes)))
                .ok()
        } else {
            None
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(trace) = trace {
            let raw = raw.unwrap_or([0, 0]);
            trace.end(
                &self.device,
                grant,
                raw,
                crate::timing::MetalStages {
                    tasks: grants.iter().map(|g| g.task).collect(),
                    prepare_ns: prepare.unwrap(),
                    encoded_ns: encoded.unwrap(),
                    submit_ns: before.unwrap(),
                    submitted_ns: submitted.unwrap(),
                    read_ns: read_ns.unwrap(),
                },
            );
        }
        if dot && shared && a.size() <= DOT_INPUT_BYTES {
            *self.dot_inputs.lock().unwrap() = [Some(a), Some(b.clone())];
        }
        let compute = raw.and_then(|[start, end]| {
            let period = f64::from(self.queue.get_timestamp_period());
            if start == 0 || end == u64::MAX || end <= start || !period.is_finite() || period <= 0.
            {
                return None;
            }
            let ns = ((end - start) as f64 * period).round();
            (ns >= 1. && ns < u64::MAX as f64).then(|| Duration::from_nanos(ns as u64))
        });
        Ok((values, compute))
    }

    fn read_submission<T>(
        &self,
        readback: &wgpu::Buffer,
        index: wgpu::SubmissionIndex,
        decode: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        let slice = readback.slice(..);
        let (notify, mapped) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = notify.send(status);
        });
        #[cfg(test)]
        if self
            .cancel_next_map
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            readback.unmap();
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(READBACK_TIMEOUT),
            })
            .map_err(|err| {
                // A host timeout leaves the submitted command's physical occupancy unknown.
                let reason = format!("Metal submission completion unconfirmed: {err}");
                self.failure
                    .lock()
                    .unwrap()
                    .get_or_insert_with(|| reason.clone());
                reason
            })?;
        mapped
            .recv_timeout(READBACK_TIMEOUT)
            .map_err(|err| err.to_string())?
            .map_err(|err| format!("map readback: {err}"))?;
        self.check_device()?;
        let view = slice.get_mapped_range().map_err(|err| err.to_string())?;
        let value = decode(&view);
        drop(view);
        readback.unmap();
        value
    }

    #[cfg(test)]
    pub fn destroy_for_test(&self) {
        self.device.destroy();
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
impl MetalExecutor {
    pub(crate) fn omit_counters_for_probe(&mut self) {
        self.counters = None;
    }
}

struct PassProbe {
    queries: wgpu::QuerySet,
    readback: wgpu::Buffer,
    resolved: wgpu::Buffer,
}
impl PassProbe {
    fn new(device: &wgpu::Device) -> Self {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("compute pass endpoints"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass counters"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass timing readback"),
            size: 16,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            queries,
            resolved,
            readback,
        }
    }
    fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }
    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, 16);
    }
    fn raw(&self, view: &[u8]) -> [u64; 2] {
        [0, 8].map(|i| u64::from_le_bytes(view[i..i + 8].try_into().unwrap()))
    }
}
