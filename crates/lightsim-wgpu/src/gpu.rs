//! A small compute runtime over wgpu: one context per GPU (adapter, device,
//! queue, the kernel module and its pipelines), device buffers, and a
//! command recorder that queues kernel dispatches the way a CUDA stream does
//! and submits them in batches.
//!
//! The kernels are one SPIR-V module (rust-gpu). wgpu translates it with
//! naga for the backend: SPIR-V again on Vulkan, MSL on Metal. Bounds checks
//! are off (`create_shader_module_trusted`): the kernels index their buffers
//! with the plan's indices, as the CUDA kernels do. A kernel takes its
//! buffers as bind group 0 (binding `n` = `n`-th buffer) and its scalars as
//! immediates (push constants). Bind groups are created on first use and
//! kept: a run binds the same few dozen buffer lists every step.
//!
//! Buffers are named by [`Buffer`], a copyable handle resolved through the
//! context, so the backend can pass lists of them around like raw pointers.
//!
//! Submissions are kept short: some drivers reset a GPU job that runs longer
//! than about two seconds (amdgpu on the gfx ring) and report it to no one,
//! the dropped work reading back as zeros. The recorder sizes each
//! submission from the measured time of the one before (at most
//! [`SUBMIT_TARGET`] of GPU time, one submission in flight), and every
//! submission ends with a `sentinel` dispatch that counts it: a read-back
//! finds the count short if the driver dropped work, and fails.

use anyhow::{Context as _, Result, anyhow, bail};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The SPIR-V module built from `kernels/spirv/` by `scripts/build_spirv.sh`.
pub const KERNELS_SPV: &[u8] = include_bytes!("../spirv/lightsim_kernels.spv");
/// The double-precision kernels (`kernels/spirv/f64`), a module of their own.
pub const KERNELS_F64_SPV: &[u8] = include_bytes!("../spirv/lightsim_kernels_f64.spv");

/// Which of the two kernel modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Module {
    Main,
    F64,
}

/// The SPIR-V to load: the built-in module, or the file named by
/// `LIGHTSIM_SPV` / `LIGHTSIM_SPV_F64` (kernel development: try a rebuilt
/// module without relinking).
fn kernels_spv(m: Module) -> Result<Vec<u32>> {
    let (var, builtin) = match m {
        Module::Main => ("LIGHTSIM_SPV", KERNELS_SPV),
        Module::F64 => ("LIGHTSIM_SPV_F64", KERNELS_F64_SPV),
    };
    let bytes: Vec<u8> = match std::env::var(var).ok().and_then(|p| std::fs::read(p).ok()) {
        Some(b) => b,
        None => builtin.to_vec(),
    };
    if !bytes.len().is_multiple_of(4) {
        bail!("the SPIR-V module is not a whole number of words");
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

/// Which wgpu backend a device string names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Api {
    Vulkan,
    Metal,
}

impl Api {
    fn backends(self) -> wgpu::Backends {
        match self {
            Api::Vulkan => wgpu::Backends::VULKAN,
            Api::Metal => wgpu::Backends::METAL,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Api::Vulkan => "vulkan",
            Api::Metal => "metal",
        }
    }
    /// The APIs this build can use on this platform.
    pub fn available() -> Vec<Api> {
        let mut v = vec![Api::Vulkan];
        if cfg!(target_vendor = "apple") {
            v.push(Api::Metal);
        }
        v
    }
}

/// What a device offers (for `lightsim info` and the backend's choices).
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub api: Api,
    pub index: usize,
    pub name: String,
    /// "integrated GPU", "discrete GPU", "CPU", ...
    pub kind: String,
    pub driver: String,
    /// PCI bus id when the driver reports it (to match a device with the
    /// one a job holds: the Vulkan drivers ignore CUDA_VISIBLE_DEVICES)
    pub pci: String,
    pub float64: bool,
    pub max_buffer: u64,
    pub max_binding: u64,
    pub max_storage_buffers: u32,
    pub max_immediates: u32,
    pub max_workgroups: u32,
}

impl DeviceInfo {
    /// The device string (`vulkan:0`, `metal:0`).
    pub fn id(&self) -> String {
        format!("{}:{}", self.api.name(), self.index)
    }
    pub fn summary(&self) -> String {
        format!(
            "{} ({}, {}{}), f64 {}, largest buffer {:.2} GB (binding {:.2} GB), {} storage buffers per kernel, {} B immediates",
            self.name,
            self.kind,
            self.driver,
            if self.pci.is_empty() { String::new() } else { format!(", pci {}", self.pci) },
            self.float64,
            self.max_buffer as f64 / 1e9,
            self.max_binding as f64 / 1e9,
            self.max_storage_buffers,
            self.max_immediates
        )
    }
}

fn instance(api: Api) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = api.backends();
    desc.flags = wgpu::InstanceFlags::empty().with_env();
    wgpu::Instance::new(desc)
}

/// What `list` gives for `api`, asked once and kept for the life of the process.
fn once_per_api<T: Clone>(kept: &Mutex<Vec<(Api, T)>>, api: Api, list: impl FnOnce() -> T) -> T {
    let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, l)) = kept.iter().find(|(a, _)| *a == api) {
        return l.clone();
    }
    let l = list();
    kept.push((api, l.clone()));
    l
}

/// The adapters of an API. The driver is asked once in the life of the
/// process, so a device string (`vulkan:0`) names the same GPU for as long
/// as the program runs. Asking again at every call made a new driver
/// instance each time, and NVIDIA's Vulkan driver for the GB10 (arm64,
/// driver 580) stops reporting its GPU after about a dozen of them in one
/// process: `vulkan:0` then named the next device, the software one.
fn adapters(api: Api) -> Vec<wgpu::Adapter> {
    static KEPT: Mutex<Vec<(Api, Vec<wgpu::Adapter>)>> = Mutex::new(Vec::new());
    if !Api::available().contains(&api) {
        return vec![];
    }
    // (a platform without the API's loader has no adapters: not an error)
    once_per_api(&KEPT, api, || {
        pollster::block_on(instance(api).enumerate_adapters(api.backends()))
    })
}

fn info_of(api: Api, index: usize, a: &wgpu::Adapter) -> DeviceInfo {
    let i = a.get_info();
    let l = a.limits();
    DeviceInfo {
        api,
        index,
        name: i.name.clone(),
        kind: match i.device_type {
            wgpu::DeviceType::IntegratedGpu => "integrated GPU",
            wgpu::DeviceType::DiscreteGpu => "discrete GPU",
            wgpu::DeviceType::VirtualGpu => "virtual GPU",
            wgpu::DeviceType::Cpu => "CPU",
            _ => "other",
        }
        .to_string(),
        driver: format!("{} {}", i.driver, i.driver_info).trim().to_string(),
        pci: i.device_pci_bus_id.clone(),
        float64: a.features().contains(wgpu::Features::SHADER_F64),
        max_buffer: l.max_buffer_size,
        max_binding: l.max_storage_buffer_binding_size,
        max_storage_buffers: l.max_storage_buffers_per_shader_stage,
        max_immediates: l.max_immediate_size,
        max_workgroups: l.max_compute_workgroups_per_dimension,
    }
}

/// The devices of one API, in the order `vulkan:N` / `metal:N` count them.
pub fn devices(api: Api) -> Vec<DeviceInfo> {
    adapters(api).iter().enumerate().map(|(i, a)| info_of(api, i, a)).collect()
}

/// Every device of every API available here.
pub fn all_devices() -> Vec<DeviceInfo> {
    Api::available().into_iter().flat_map(devices).collect()
}

/// A compute pipeline of one kernel (entry point) of the module.
pub struct Pipe {
    pub id: u32,
    /// invocations per workgroup
    pub threads: u32,
    pub pipeline: wgpu::ComputePipeline,
    pub bgl: wgpu::BindGroupLayout,
    pub nbind: u32,
    pub push_words: u32,
}

/// Access of the storage bindings of one entry point (`true` = read-only)
/// and its invocations per workgroup.
type Access = HashMap<String, (Vec<bool>, u32)>;

/// Read the binding access of every entry point from the module (the bind
/// group layouts must match what the kernels declare).
fn reflect(words: &[u32]) -> Result<Access> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default()).map_err(|e| anyhow!("parsing the SPIR-V module: {e:?}"))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| anyhow!("validating the SPIR-V module: {e:?}"))?;
    let mut out = Access::new();
    for (i, ep) in module.entry_points.iter().enumerate() {
        let uses = info.get_entry_point(i);
        let mut acc: Vec<(u32, bool)> = vec![];
        for (h, gv) in module.global_variables.iter() {
            if let (Some(b), naga::AddressSpace::Storage { access }) = (&gv.binding, gv.space)
                && !uses[h].is_empty()
            {
                acc.push((b.binding, !access.contains(naga::StorageAccess::STORE)));
            }
        }
        acc.sort();
        let threads = ep.workgroup_size.iter().product::<u32>().max(1);
        out.insert(ep.name.clone(), (acc.into_iter().map(|x| x.1).collect(), threads));
    }
    Ok(out)
}

/// Per entry point: the bindings with their access (`true` = read-only) and
/// the invocations per workgroup.
type Bindings = HashMap<String, (Vec<(u32, bool)>, u32)>;

/// One GPU: device, queue, kernel module and its pipelines.
pub struct Ctx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: DeviceInfo,
    module: wgpu::ShaderModule,
    /// the double-precision module, loaded on first use
    module_f64: Mutex<Option<wgpu::ShaderModule>>,
    /// per entry point (of both modules), the bindings with their access,
    /// and its invocations per workgroup
    access: Mutex<Bindings>,
    pipes: Mutex<HashMap<&'static str, Arc<Pipe>>>,
    bufs: Mutex<HashMap<u64, wgpu::Buffer>>,
    error: Arc<Mutex<Option<String>>>,
}

type Shared = (Api, usize, Arc<Ctx>);
static SHARED: Mutex<Vec<Shared>> = Mutex::new(Vec::new());

/// The context of device `index` of `api`, created once per process and
/// shared by the backends on that device (device and pipeline creation cost
/// tens of milliseconds, which a sequence of short runs would pay each time).
pub fn context(api: Api, index: usize) -> Result<Arc<Ctx>> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = shared.iter().find(|e| e.0 == api && e.1 == index) {
        return Ok(e.2.clone());
    }
    let ctx = Arc::new(Ctx::new(api, index)?);
    shared.push((api, index, ctx.clone()));
    Ok(ctx)
}

/// Let go of the kept device contexts (the next run creates them again).
pub fn release_devices() -> usize {
    let taken = std::mem::take(&mut *SHARED.lock().unwrap_or_else(|e| e.into_inner()));
    taken.len()
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl Ctx {
    fn new(api: Api, index: usize) -> Result<Ctx> {
        let list = adapters(api);
        let Some(adapter) = list.into_iter().nth(index) else {
            bail!("no {} device {index} ({} found)", api.name(), devices(api).len());
        };
        let info = info_of(api, index, &adapter);
        // A GPU this backend is known not to run on: say so at once. On the NVIDIA GB10 (arm64, driver
        // 580) the first submission through Vulkan does not complete, and a run would wait a minute for
        // it before it ends. Its CUDA device works.
        if api == Api::Vulkan && info.name.contains("GB10") && std::env::var("LIGHTSIM_VULKAN_ANYWAY").as_deref() != Ok("1") {
            bail!("{} does not run this backend through Vulkan (a submission does not complete on its driver): use device \"cuda:0\" on this machine (LIGHTSIM_VULKAN_ANYWAY=1 tries all the same)", info.name);
        }
        let af = adapter.features();
        if !af.contains(wgpu::Features::IMMEDIATES) {
            bail!("{} ({}) lacks immediates (push constants), which the kernels use", info.name, api.name());
        }
        let mut features = wgpu::Features::IMMEDIATES;
        if af.contains(wgpu::Features::SHADER_F64) {
            features |= wgpu::Features::SHADER_F64;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("lightsim"),
            required_features: features,
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| anyhow!("opening {} ({}): {e}", info.name, api.name()))?;
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                // (the message with its causes: wgpu's own is often just "Validation Error")
                let mut msg = e.to_string();
                let mut src = std::error::Error::source(&e);
                while let Some(s) = src {
                    msg.push_str(&format!(": {s}"));
                    src = s.source();
                }
                *g = Some(msg);
            }
        }));
        let words = kernels_spv(Module::Main)?;
        let access = reflect(&words)?;
        let module = make_module(&device, words, "lightsim kernels");
        let ctx = Ctx {
            device,
            queue,
            info,
            module,
            module_f64: Mutex::new(None),
            access: Mutex::new(access.into_iter().map(|(k, (v, t))| (k, (v.into_iter().enumerate().map(|(i, r)| (i as u32, r)).collect(), t))).collect()),
            pipes: Mutex::new(HashMap::new()),
            bufs: Mutex::new(HashMap::new()),
            error,
        };
        ctx.check().context("loading the kernel module")?;
        Ok(ctx)
    }

    /// The first device error since the last check, as an error.
    pub fn check(&self) -> Result<()> {
        if let Some(e) = self.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
            bail!("{} ({}): {e}", self.info.name, self.info.api.name());
        }
        Ok(())
    }

    /// The pipeline of kernel `name` with `nbind` storage-buffer bindings
    /// (0..nbind) and `push_words` 32-bit immediates (built on first use).
    /// Whether the main kernel module has the entry point `name`.
    pub fn has_entry(&self, name: &str) -> bool {
        self.access.lock().unwrap().contains_key(name)
    }

    pub fn pipe(&self, name: &'static str, nbind: u32, push_words: u32) -> Result<Arc<Pipe>> {
        self.pipe_in(Module::Main, name, nbind, push_words)
    }

    /// As [`pipe`](Self::pipe), for a kernel of module `m` (the
    /// double-precision module needs a GPU with f64).
    pub fn pipe_in(&self, m: Module, name: &'static str, nbind: u32, push_words: u32) -> Result<Arc<Pipe>> {
        let mut pipes = self.pipes.lock().unwrap();
        if let Some(p) = pipes.get(name) {
            return Ok(p.clone());
        }
        if m == Module::F64 {
            let mut slot = self.module_f64.lock().unwrap();
            if slot.is_none() {
                if !self.info.float64 {
                    bail!("{} ({}) has no double precision, which the gain media's populations need", self.info.name, self.info.api.name());
                }
                let words = kernels_spv(Module::F64)?;
                self.access.lock().unwrap().extend(reflect(&words)?.into_iter().map(|(k, (v, t))| (k, (v.into_iter().enumerate().map(|(i, r)| (i as u32, r)).collect(), t))));
                *slot = Some(make_module(&self.device, words, "lightsim f64 kernels"));
                self.check().context("loading the double-precision kernel module")?;
            }
        }
        let (acc, threads) = self.access.lock().unwrap().get(name).cloned().ok_or_else(|| anyhow!("the kernel module has no entry point {name}"))?;
        if acc.len() as u32 != nbind {
            bail!("kernel {name} declares {} buffers, the host binds {nbind}", acc.len());
        }
        if nbind > self.info.max_storage_buffers {
            bail!("kernel {name} binds {nbind} buffers; {} allows {}", self.info.name, self.info.max_storage_buffers);
        }
        let entries: Vec<wgpu::BindGroupLayoutEntry> = acc
            .iter()
            .map(|&(b, ro)| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            })
            .collect();
        let bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &[Some(&bgl)], immediate_size: 4 * push_words });
        let f64m = self.module_f64.lock().unwrap();
        let module = match m {
            Module::Main => &self.module,
            Module::F64 => f64m.as_ref().unwrap(),
        };
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&layout),
            module,
            entry_point: Some(name),
            // Workgroup memory is not zero-initialized: every kernel writes
            // its workgroup memory before reading it, and naga's MSL output
            // (Metal) zeroes it with one thread per workgroup before a
            // barrier, which made the fused step's large tiles up to 20 times
            // slower there. LIGHTSIM_ZERO_WG=1 turns it back on.
            compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: std::env::var("LIGHTSIM_ZERO_WG").as_deref() == Ok("1"), ..Default::default() },
            cache: None,
        });
        self.check().with_context(|| format!("creating the pipeline of kernel {name}"))?;
        let p = Arc::new(Pipe { id: pipes.len() as u32, threads, pipeline, bgl, nbind, push_words });
        pipes.insert(name, p.clone());
        Ok(p)
    }

    fn get(&self, b: Buffer) -> wgpu::Buffer {
        self.bufs.lock().unwrap().get(&b.0).expect("a live buffer").clone()
    }
}

fn make_module(device: &wgpu::Device, words: Vec<u32>, label: &str) -> wgpu::ShaderModule {
    unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::SpirV(std::borrow::Cow::Owned(words)) },
            wgpu::ShaderRuntimeChecks::unchecked(),
        )
    }
}

/// A copyable handle of a device buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Buffer(u64);

/// A device buffer (freed when dropped).
pub struct Buf {
    pub buf: Buffer,
    /// size in bytes
    pub bytes: u64,
    ctx: Arc<Ctx>,
}

impl Drop for Buf {
    fn drop(&mut self) {
        if let Some(b) = self.ctx.bufs.lock().unwrap().remove(&self.buf.0) {
            b.destroy();
        }
    }
}

impl Buf {
    /// A device storage buffer of `bytes` bytes (zeroed).
    pub fn device(ctx: &Arc<Ctx>, bytes: u64) -> Result<Buf> {
        let size = bytes.max(16).next_multiple_of(16);
        if size > ctx.info.max_buffer || size > ctx.info.max_binding {
            bail!(
                "a buffer of {:.2} GB exceeds the largest storage buffer of {} ({:.2} GB)",
                size as f64 / 1e9,
                ctx.info.name,
                ctx.info.max_buffer.min(ctx.info.max_binding) as f64 / 1e9
            );
        }
        let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.check().with_context(|| format!("allocating {:.3} GB on {}", size as f64 / 1e9, ctx.info.name))?;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        ctx.bufs.lock().unwrap().insert(id, b);
        Ok(Buf { buf: Buffer(id), bytes: size, ctx: ctx.clone() })
    }
}

/// Largest number of commands in one submission.
const BATCH: usize = 1024;
/// Work (kernel invocations, times the cells each handles) of the first
/// submission of a recorder; the budget then follows the measured rate,
/// growing by at most a factor of 4 per submission.
const WORK_FIRST: f64 = (1u64 << 20) as f64;
/// GPU time one submission should take at most (measured, see [`Recorder`]).
pub const SUBMIT_TARGET: Duration = Duration::from_millis(100);
/// Longest wait for one submission before the device is declared hung.
const SUBMIT_WAIT: Duration = Duration::from_secs(60);

/// Queues commands and submits them in batches (the order of a CUDA stream:
/// wgpu orders the dispatches of a pass and the passes of a queue).
pub struct Recorder {
    ctx: Arc<Ctx>,
    enc: Option<wgpu::CommandEncoder>,
    pass: Option<wgpu::ComputePass<'static>>,
    count: usize,
    groups: HashMap<(u32, Vec<Buffer>), wgpu::BindGroup>,
    /// staging buffers of the commands not yet submitted
    keep: Vec<wgpu::Buffer>,
    /// staging buffers of the submission in flight
    keep_inflight: Vec<wgpu::Buffer>,
    /// dispatches recorded in total (statistics)
    pub dispatches: u64,
    /// work per submission (adapted to [`SUBMIT_TARGET`])
    budget: f64,
    /// work recorded since the last submission
    work: f64,
    /// the submission in flight: index, time of submission, work, and a
    /// flag its completion callback sets
    inflight: Option<(wgpu::SubmissionIndex, Instant, f64, Arc<std::sync::atomic::AtomicBool>)>,
    /// the counter the `sentinel` kernel increments once per submission
    sentinel: Buf,
    sentinel_pipe: Arc<Pipe>,
    /// submissions that ended with a sentinel dispatch
    expected: u32,
    /// longest measured submission (statistics)
    pub longest: Duration,
    /// staging buffer of the asynchronous reads ([`Recorder::read_async`])
    /// and the receiver of its mapping, while one is pending
    async_buf: Option<(wgpu::Buffer, u64)>,
    async_rx: Option<(std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>, u64)>,
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

impl Recorder {
    pub fn new(ctx: &Arc<Ctx>) -> Result<Recorder> {
        let sentinel = Buf::device(ctx, 16)?;
        let sentinel_pipe = ctx.pipe("sentinel", 1, 0)?;
        let mut r = Recorder {
            ctx: ctx.clone(),
            enc: None,
            pass: None,
            count: 0,
            groups: HashMap::new(),
            keep: vec![],
            keep_inflight: vec![],
            dispatches: 0,
            budget: WORK_FIRST,
            work: 0.0,
            inflight: None,
            sentinel,
            sentinel_pipe,
            expected: 0,
            longest: Duration::ZERO,
            async_buf: None,
            async_rx: None,
        };
        let b = r.sentinel.buf;
        r.fill(b, 0, 16, 0)?;
        Ok(r)
    }

    pub fn ctx(&self) -> &Arc<Ctx> {
        &self.ctx
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.enc.is_none() {
            self.enc = Some(self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }));
        }
        self.enc.as_mut().unwrap()
    }

    fn end_pass(&mut self) {
        self.pass = None;
    }

    fn done_one(&mut self) -> Result<()> {
        self.count += 1;
        if self.count >= BATCH || self.work >= self.budget {
            self.submit()?;
        }
        Ok(())
    }

    /// Record a dispatch without counting it as a command.
    fn dispatch_raw(&mut self, pipe: &Pipe, bufs: &[Buffer], push: &[u32], groups: [u32; 3]) {
        let key = (pipe.id, bufs.to_vec());
        if !self.groups.contains_key(&key) {
            let wb: Vec<wgpu::Buffer> = bufs.iter().map(|&b| self.ctx.get(b)).collect();
            let entries: Vec<wgpu::BindGroupEntry> = wb.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
            let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.bgl, entries: &entries });
            self.groups.insert(key.clone(), bg);
        }
        if self.pass.is_none() {
            let p = self.encoder().begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None }).forget_lifetime();
            self.pass = Some(p);
        }
        let bg = &self.groups[&key];
        let pass = self.pass.as_mut().unwrap();
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, bg, &[]);
        if !push.is_empty() {
            let bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
            pass.set_immediates(0, &bytes);
        }
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }

    /// Wait for the submission in flight; its measured time (from its
    /// submission, when the queue was idle, to its completion: an upper bound
    /// of its GPU time) sets the size of the next ones.
    fn retire(&mut self) -> Result<()> {
        let Some((idx, t0, n, done)) = self.inflight.take() else { return Ok(()) };
        // (a submission that has finished before the host comes back to it,
        // after other work, is no measure of its GPU time: it counts towards
        // the longest submission only if the host still has to wait for it.
        // A non-blocking poll runs the completion callbacks; a zero-timeout
        // wait for the index instead can trip an assertion of wgpu-core when
        // engines on other threads poll the same device)
        let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        let running = !done.load(Ordering::Acquire);
        self.ctx
            .device
            .poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: Some(SUBMIT_WAIT) })
            .map_err(|e| anyhow!("waiting for {}: {e}", self.ctx.info.name))?;
        let dt = t0.elapsed();
        self.keep_inflight.clear();
        if running {
            self.longest = self.longest.max(dt);
        }
        // (only kernels count as work: copies and fills add to the measured
        // time, which keeps the estimate on the safe side)
        if n > 0.0 {
            let fit = n * SUBMIT_TARGET.as_secs_f64() / dt.as_secs_f64().max(1e-6);
            self.budget = fit.min(4.0 * self.budget).max(1.0);
        }
        Ok(())
    }

    /// Dispatch `groups` workgroups of `pipe` with buffers bound to
    /// bindings 0.. and the immediates `push`.
    pub fn dispatch(&mut self, pipe: &Pipe, bufs: &[Buffer], push: &[u32], groups: [u32; 3]) -> Result<()> {
        self.dispatch_n(pipe, bufs, push, groups, 1)
    }

    /// As [`dispatch`](Self::dispatch), for a kernel whose invocations each
    /// handle `per_thread` cells (its weight in the submission budget).
    pub fn dispatch_n(&mut self, pipe: &Pipe, bufs: &[Buffer], push: &[u32], groups: [u32; 3], per_thread: u32) -> Result<()> {
        if groups.contains(&0) {
            return Ok(());
        }
        assert_eq!(bufs.len() as u32, pipe.nbind, "binding count");
        assert_eq!(push.len() as u32, pipe.push_words, "immediate count");
        self.dispatch_raw(pipe, bufs, push, groups);
        self.dispatches += 1;
        self.work += groups.iter().map(|&g| g as f64).product::<f64>() * pipe.threads as f64 * per_thread.max(1) as f64;
        self.done_one()
    }

    /// Copy `bytes` bytes between buffers (queued).
    pub fn copy(&mut self, src: Buffer, src_off: u64, dst: Buffer, dst_off: u64, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let (s, d) = (self.ctx.get(src), self.ctx.get(dst));
        self.end_pass();
        self.encoder().copy_buffer_to_buffer(&s, src_off, &d, dst_off, bytes);
        self.done_one()
    }

    /// Zero `bytes` bytes at `off` (queued; `value` must be 0).
    pub fn fill(&mut self, dst: Buffer, off: u64, bytes: u64, value: u32) -> Result<()> {
        assert_eq!(value, 0, "only zero fills");
        if bytes == 0 {
            return Ok(());
        }
        let d = self.ctx.get(dst);
        self.end_pass();
        self.encoder().clear_buffer(&d, off, Some(bytes));
        self.done_one()
    }

    /// Upload host data into a buffer at byte offset `off` (queued in order
    /// with the other commands; the data is copied to a staging buffer at once).
    pub fn upload<T: Copy>(&mut self, dst: &Buf, off: u64, data: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(data) as u64;
        if bytes == 0 {
            return Ok(());
        }
        let size = bytes.next_multiple_of(4);
        let st = self.ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
        {
            let mut m = st.slice(..).get_mapped_range_mut().map_err(|e| anyhow!("mapping a staging buffer: {e:?}"))?;
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes as usize) };
            if size == bytes {
                m.copy_from_slice(src);
            } else {
                let mut padded = src.to_vec();
                padded.resize(size as usize, 0);
                m.copy_from_slice(&padded);
            }
        }
        st.unmap();
        let d = self.ctx.get(dst.buf);
        self.end_pass();
        self.encoder().copy_buffer_to_buffer(&st, 0, &d, off, size);
        self.keep.push(st);
        self.done_one()
    }

    /// Download `out.len()` elements from byte offset `off` of a buffer
    /// (waits for all queued work).
    pub fn download<T: Copy>(&mut self, src: &Buf, off: u64, out: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(out) as u64;
        if bytes == 0 {
            return Ok(());
        }
        let size = bytes.next_multiple_of(4);
        let m = self.read_back(Some((src.buf, off, size)))?;
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes as usize) };
        dst.copy_from_slice(&m[..bytes as usize]);
        Ok(())
    }

    /// Submit everything, wait, and read back `size` bytes at `off` of a
    /// buffer (if any) together with the sentinel count, which must equal
    /// the submissions made: otherwise the driver dropped work.
    fn read_back(&mut self, src: Option<(Buffer, u64, u64)>) -> Result<Vec<u8>> {
        let size = src.map(|s| s.2).unwrap_or(0);
        let st = self.ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size + 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        if let Some((b, off, size)) = src {
            let s = self.ctx.get(b);
            self.end_pass();
            self.encoder().copy_buffer_to_buffer(&s, off, &st, 0, size);
        }
        self.submit()?;
        // (the sentinel of the submission above is counted by now: copy it in a submission of its own)
        let sb = self.ctx.get(self.sentinel.buf);
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&sb, 0, &st, size, 4);
        self.retire()?;
        let idx = self.ctx.queue.submit(Some(enc.finish()));
        let slice = st.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.ctx
            .device
            .poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: Some(SUBMIT_WAIT) })
            .map_err(|e| anyhow!("waiting for {}: {e}", self.ctx.info.name))?;
        rx.recv().map_err(|e| anyhow!("{e}"))?.map_err(|e| anyhow!("reading back from {}: {e}", self.ctx.info.name))?;
        let out = {
            let m = slice.get_mapped_range().map_err(|e| anyhow!("mapping a read-back buffer: {e:?}"))?;
            m.to_vec()
        };
        st.unmap();
        self.ctx.check()?;
        let got = u32::from_le_bytes(out[size as usize..size as usize + 4].try_into().unwrap());
        if got != self.expected {
            bail!(
                "{} ({}) dropped queued work: {} of {} submissions completed. The driver reset the GPU (on Linux, `journalctl -k` names it), and the results are not valid",
                self.ctx.info.name,
                self.ctx.info.api.name(),
                got,
                self.expected
            );
        }
        Ok(out)
    }

    /// Submit the commands recorded so far, ending with the sentinel
    /// dispatch, after the submission in flight has finished (returns
    /// without waiting for this one).
    pub fn submit(&mut self) -> Result<()> {
        if self.enc.is_none() {
            self.count = 0;
            self.work = 0.0;
            return self.ctx.check();
        }
        let (pipe, b) = (self.sentinel_pipe.clone(), self.sentinel.buf);
        self.dispatch_raw(&pipe, &[b], &[], [1, 1, 1]);
        self.end_pass();
        let enc = self.enc.take().unwrap();
        let cb = enc.finish();
        self.retire()?;
        let idx = self.ctx.queue.submit(Some(cb));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let d2 = done.clone();
        self.ctx.queue.on_submitted_work_done(move || d2.store(true, Ordering::Release));
        self.keep_inflight = std::mem::take(&mut self.keep);
        self.expected += 1;
        self.inflight = Some((idx, Instant::now(), self.work, done));
        self.count = 0;
        self.work = 0.0;
        self.ctx.check()
    }

    /// Submit and wait until every queued command has run (and check that
    /// none was dropped).
    pub fn wait(&mut self) -> Result<()> {
        self.read_back(None).map(|_| ())
    }

    /// Start an asynchronous read: queue copies of `parts` (buffer, byte
    /// offset, bytes) one after the other into a persistent staging buffer,
    /// submit, and start mapping it, without waiting ([`read_async_end`]
    /// waits). The halo exchange of several devices uses it to let them all
    /// run before the host waits for the first. (No sentinel check here:
    /// the count is cumulative, the next [`download`] or [`wait`] checks it.)
    ///
    /// [`read_async_end`]: Recorder::read_async_end
    /// [`download`]: Recorder::download
    /// [`wait`]: Recorder::wait
    pub fn read_async(&mut self, parts: &[(Buffer, u64, u64)]) -> Result<()> {
        if self.async_rx.is_some() {
            bail!("an asynchronous read is already pending");
        }
        let total: u64 = parts.iter().map(|p| p.2.next_multiple_of(4)).sum();
        if self.async_buf.as_ref().map(|b| b.1 < total).unwrap_or(true) {
            let st = self.ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: total.max(4), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.async_buf = Some((st, total.max(4)));
        }
        let st = self.async_buf.as_ref().unwrap().0.clone();
        let mut off = 0u64;
        for &(b, src_off, bytes) in parts {
            let s = self.ctx.get(b);
            let n = bytes.next_multiple_of(4);
            self.end_pass();
            self.encoder().copy_buffer_to_buffer(&s, src_off, &st, off, n);
            off += n;
        }
        self.submit()?;
        let (tx, rx) = std::sync::mpsc::channel();
        st.slice(..total.max(4)).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.async_rx = Some((rx, total.max(4)));
        Ok(())
    }

    /// Wait for the read started by [`Recorder::read_async`] and copy its
    /// bytes into `out` (the parts in order, each padded to 4 bytes).
    pub fn read_async_end(&mut self, out: &mut [u8]) -> Result<()> {
        let Some((rx, len)) = self.async_rx.take() else { bail!("no asynchronous read is pending") };
        self.retire()?;
        let st = self.async_buf.as_ref().unwrap().0.clone();
        let r = loop {
            match rx.try_recv() {
                Ok(r) => break r,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(SUBMIT_WAIT) }).map_err(|e| anyhow!("waiting for {}: {e}", self.ctx.info.name))?;
                }
                Err(e) => bail!("reading back from {}: {e}", self.ctx.info.name),
            }
        };
        r.map_err(|e| anyhow!("reading back from {}: {e}", self.ctx.info.name))?;
        {
            let m = st.slice(..len).get_mapped_range().map_err(|e| anyhow!("mapping a read-back buffer: {e:?}"))?;
            out.copy_from_slice(&m[..out.len()]);
        }
        st.unmap();
        self.ctx.check()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The driver is asked for the devices of an API once, whatever the
    /// number of calls: a driver that reports fewer devices the second time
    /// (as NVIDIA's does for the GB10 after a dozen instances) cannot move
    /// `vulkan:0` to another device while the program runs.
    #[test]
    fn the_devices_of_an_api_are_listed_once() {
        let kept: Mutex<Vec<(Api, Vec<&str>)>> = Mutex::new(Vec::new());
        let asked = std::cell::Cell::new(0);
        for _ in 0..20 {
            let list = once_per_api(&kept, Api::Vulkan, || {
                asked.set(asked.get() + 1);
                if asked.get() == 1 {
                    vec!["the GPU", "the software device"]
                } else {
                    vec!["the software device"]
                }
            });
            assert_eq!(list, vec!["the GPU", "the software device"]);
        }
        assert_eq!(asked.get(), 1);
        // each API has its own list
        let metal = once_per_api(&kept, Api::Metal, || {
            asked.set(asked.get() + 1);
            vec!["the Mac's GPU"]
        });
        assert_eq!((metal, asked.get()), (vec!["the Mac's GPU"], 2));
    }
}
