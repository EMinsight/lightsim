//! A small compute runtime over wgpu: one context per GPU and precision
//! (adapter, device, queue, the kernel module and its pipelines), device
//! buffers, and command recording with batched submission.
//!
//! The kernels are two SPIR-V modules built by rust-gpu from
//! `kernels/spirv/`: `lq_f64.spv` (native double precision, for devices with
//! f64) and `lq_ds.spv` (double-single arithmetic, for every device). They
//! reach the driver as shader passthroughs, so that nothing rewrites their
//! floating-point operations:
//!
//! * Vulkan: the SPIR-V as built (its double-single operations carry
//!   `NoContraction`, which a translation through naga would drop);
//! * Metal: MSL written by naga from the SPIR-V, with the buffer slots wgpu
//!   assigns to the pipeline layout, under `#pragma METAL fp math_mode(safe)`
//!   and `fp contract(off)`. wgpu compiles translated shaders with Metal's
//!   default fast math, which reassociates the error-free transformations
//!   of the double-single arithmetic away (measured: TwoSum inexact for 69 %
//!   of test pairs on an M1 Pro).
//!
//! `LIGHTSIM_QUANTUM_SHADERS=naga` loads the modules through wgpu's own
//! translation instead (for diagnosis; the double-single self-test then
//! fails on Metal). The kernels index their buffers within the sizes the
//! host allocates, as the CUDA kernels do (no bounds checks). A kernel takes
//! its buffers as bind group 0 (binding `n` = `n`-th buffer) and its scalars
//! as immediates (push constants).

use anyhow::{Context as _, Result, anyhow, bail};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Double-single module (every device).
pub const SPV_DS: &[u8] = include_bytes!("../spirv/lq_ds.spv");
/// Double-precision module (devices with f64).
pub const SPV_F64: &[u8] = include_bytes!("../spirv/lq_f64.spv");

/// The SPIR-V words of a precision's module: the built-in one, or the file
/// named by `LIGHTSIM_QUANTUM_SPV_DS` / `LIGHTSIM_QUANTUM_SPV_F64` (kernel
/// development).
fn module_words(p: Precision) -> Result<Vec<u32>> {
    let (var, builtin) = match p {
        Precision::F64 => ("LIGHTSIM_QUANTUM_SPV_F64", SPV_F64),
        Precision::Ds => ("LIGHTSIM_QUANTUM_SPV_DS", SPV_DS),
    };
    let bytes: Vec<u8> = match std::env::var(var).ok().and_then(|p| std::fs::read(p).ok()) {
        Some(b) => b,
        None => builtin.to_vec(),
    };
    if !bytes.len().is_multiple_of(4) || bytes.is_empty() {
        bail!("the SPIR-V module is not a whole number of words");
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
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
        let mut v = vec![];
        if cfg!(target_vendor = "apple") {
            v.push(Api::Metal);
        }
        v.push(Api::Vulkan);
        v
    }
}

/// Arithmetic of the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    /// Native double precision (devices with f64: Vulkan `shaderFloat64`).
    F64,
    /// Double-single: an unevaluated sum of two f32 with error-free
    /// transformations, about 48 significant bits, the exponent range of
    /// f32 (devices without f64, every Metal GPU).
    Ds,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::F64 => "f64",
            Precision::Ds => "ds",
        }
    }
    pub fn describe(self) -> &'static str {
        match self {
            Precision::F64 => "double precision (f64)",
            Precision::Ds => "double-single (two f32, ~48 bits)",
        }
    }
    pub fn parse(s: &str) -> Result<Precision> {
        match s {
            "f64" | "double" => Ok(Precision::F64),
            "ds" | "double-single" | "f32x2" => Ok(Precision::Ds),
            _ => bail!("unknown precision '{s}' (use f64 or ds)"),
        }
    }
    /// Unit roundoff of the arithmetic: 2^-53 for f64; 2^-48 for
    /// double-single (two 24-bit significands; the relative error bounds of
    /// its operations are small multiples of this).
    pub fn unit_roundoff(self) -> f64 {
        match self {
            Precision::F64 => 2f64.powi(-53),
            Precision::Ds => 2f64.powi(-48),
        }
    }
    /// Bytes of one real on the device (8 either way).
    pub fn real_bytes(self) -> usize {
        8
    }
}

/// What a device offers.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub api: Api,
    pub index: usize,
    pub name: String,
    /// "integrated GPU", "discrete GPU", "CPU", ...
    pub kind: String,
    pub driver: String,
    /// PCI bus id when the driver reports it (`0000:41:00.0`), else empty
    pub pci_bus_id: String,
    pub float64: bool,
    pub max_buffer: u64,
    pub max_binding: u64,
    pub max_storage_buffers: u32,
    pub max_immediates: u32,
}

impl DeviceInfo {
    /// The device string (`vulkan:0`, `metal:0`).
    pub fn id(&self) -> String {
        format!("{}:{}", self.api.name(), self.index)
    }
    /// The precision used unless another is asked for.
    pub fn default_precision(&self) -> Precision {
        if self.float64 {
            Precision::F64
        } else {
            Precision::Ds
        }
    }
    pub fn summary(&self) -> String {
        format!(
            "{} ({}, {}{}), f64 {}, largest buffer {:.2} GB (binding {:.2} GB)",
            self.name,
            self.kind,
            self.driver,
            if self.pci_bus_id.is_empty() {
                String::new()
            } else {
                format!(", pci {}", self.pci_bus_id)
            },
            if self.float64 {
                "yes"
            } else {
                "no (double-single arithmetic)"
            },
            self.max_buffer as f64 / 1e9,
            self.max_binding as f64 / 1e9,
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
        pci_bus_id: i.device_pci_bus_id.clone(),
        float64: a.features().contains(wgpu::Features::SHADER_F64),
        max_buffer: l.max_buffer_size,
        max_binding: l.max_storage_buffer_binding_size,
        max_storage_buffers: l.max_storage_buffers_per_shader_stage,
        max_immediates: l.max_immediate_size,
    }
}

/// The devices of one API, in the order `vulkan:N` / `metal:N` count them.
pub fn devices(api: Api) -> Vec<DeviceInfo> {
    adapters(api)
        .iter()
        .enumerate()
        .map(|(i, a)| info_of(api, i, a))
        .collect()
}

/// Every device of every API available here.
pub fn all_devices() -> Vec<DeviceInfo> {
    Api::available().into_iter().flat_map(devices).collect()
}

/// A compute pipeline of one kernel (entry point) of the module.
pub struct Pipe {
    pub name: &'static str,
    pub pipeline: wgpu::ComputePipeline,
    pub bgl: wgpu::BindGroupLayout,
    /// binding numbers, in argument order
    pub bindings: Vec<u32>,
    pub push_words: u32,
}

/// Per entry point: (binding, read-only) of the storage buffers it uses.
type Access = HashMap<String, Vec<(u32, bool)>>;

/// The module as naga reads it: per entry point the storage buffers it uses
/// (binding, read-only) and its workgroup size, and the validated IR.
struct Reflection {
    access: Access,
    workgroup: HashMap<String, [u32; 3]>,
    module: naga::Module,
    info: naga::valid::ModuleInfo,
}

/// Parse and validate the module (the bind group layouts must match what
/// the kernels declare).
fn reflect(words: &[u32], f64: bool) -> Result<Reflection> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
        .map_err(|e| anyhow!("parsing the SPIR-V module: {e:?}"))?;
    let mut caps = naga::valid::Capabilities::IMMEDIATES;
    if f64 {
        caps |= naga::valid::Capabilities::FLOAT64;
    }
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| anyhow!("validating the SPIR-V module: {:?}", e.into_inner()))?;
    let mut access = Access::new();
    let mut workgroup = HashMap::new();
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
        access.insert(ep.name.clone(), acc);
        workgroup.insert(ep.name.clone(), ep.workgroup_size);
    }
    Ok(Reflection {
        access,
        workgroup,
        module,
        info,
    })
}

/// The MSL the Metal path compiles for a module (diagnosis).
#[doc(hidden)]
pub fn debug_msl(f64: bool) -> Result<String> {
    let p = if f64 { Precision::F64 } else { Precision::Ds };
    msl_source(&reflect(&module_words(p)?, f64)?)
}

/// Buffer argument slots of a Metal kernel.
const METAL_BUFFER_SLOTS: usize = 31;

/// MSL of every entry point with the buffer slots wgpu's Metal backend
/// assigns to a pipeline layout of one bind group of storage buffers plus
/// immediates: immediates at 0, the bindings in order from 1, the buffer
/// sizes after them. Exact floating-point semantics are requested by
/// pragma.
fn msl_source(r: &Reflection) -> Result<String> {
    // work around naga's MSL loop scoping (see msl_fix.rs), then validate again
    let mut module = r.module.clone();
    crate::msl_fix::fix_loops(&mut module, &r.info);
    // Metal's argument table has 31 buffer slots (immediates and sizes take
    // two): kernels with more bindings are left out of the library (the
    // chunked `_big` SLOS kernels; Metal binds up to the device's buffer
    // size in one slot anyway)
    module
        .entry_points
        .retain(|ep| r.access[&ep.name].len() + 2 <= METAL_BUFFER_SLOTS);
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::IMMEDIATES,
    )
    .validate(&module)
    .map_err(|e| anyhow!("validating the rewritten module: {:?}", e.into_inner()))?;
    let mut map = naga::back::msl::EntryPointResourceMap::new();
    for ep in &module.entry_points {
        let acc = &r.access[&ep.name];
        let mut resources = naga::back::msl::BindingMap::default();
        for (k, &(b, ro)) in acc.iter().enumerate() {
            resources.insert(
                naga::ResourceBinding {
                    group: 0,
                    binding: b,
                },
                naga::back::msl::BindTarget {
                    buffer: Some(1 + k as u8),
                    mutable: !ro,
                    ..Default::default()
                },
            );
        }
        map.insert(
            ep.name.clone(),
            naga::back::msl::EntryPointResources {
                resources,
                immediates_buffer: Some(0),
                sizes_buffer: Some(1 + acc.len() as u8),
            },
        );
    }
    let options = naga::back::msl::Options {
        lang_version: (2, 4),
        per_entry_point_map: map,
        fake_missing_bindings: false,
        bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: false,
        force_loop_bounding: false,
        emit_int_div_checks: false,
        ..Default::default()
    };
    let pipeline = naga::back::msl::PipelineOptions {
        entry_point: None,
        ..Default::default()
    };
    let (src, _) = naga::back::msl::write_string(&module, &info, &options, &pipeline)
        .map_err(|e| anyhow!("writing MSL: {e:?}"))?;
    Ok(format!(
        "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n{src}"
    ))
}

/// One GPU at one precision: device, queue, kernel module and pipelines.
pub struct Ctx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: DeviceInfo,
    pub precision: Precision,
    module: wgpu::ShaderModule,
    access: Access,
    /// how the module reached the driver ("passthrough" or "naga")
    pub shaders: &'static str,
    pipes: Mutex<HashMap<&'static str, Arc<Pipe>>>,
    error: Arc<Mutex<Option<String>>>,
}

impl Ctx {
    /// Open device `index` of `api` with the kernels of `precision` (the
    /// device's default when `None`: f64 where it has f64, else
    /// double-single).
    pub fn new(api: Api, index: usize, precision: Option<Precision>) -> Result<Ctx> {
        let list = adapters(api);
        let n = list.len();
        let Some(adapter) = list.into_iter().nth(index) else {
            bail!("no {} device {index} ({n} found)", api.name());
        };
        let info = info_of(api, index, &adapter);
        let precision = precision.unwrap_or(info.default_precision());
        if precision == Precision::F64 && !info.float64 {
            bail!(
                "{} ({}) has no double-precision arithmetic (f64); use the double-single precision (ds), which carries about 48 significant bits",
                info.name,
                info.id()
            );
        }
        let af = adapter.features();
        if !af.contains(wgpu::Features::IMMEDIATES) {
            bail!(
                "{} ({}) lacks immediates (push constants), which the kernels use",
                info.name,
                info.id()
            );
        }
        let naga_path = std::env::var("LIGHTSIM_QUANTUM_SHADERS").as_deref() == Ok("naga");
        let mut features = wgpu::Features::IMMEDIATES;
        if precision == Precision::F64 {
            features |= wgpu::Features::SHADER_F64;
        }
        if !naga_path {
            if !af.contains(wgpu::Features::PASSTHROUGH_SHADERS) {
                bail!(
                    "{} ({}) offers no shader passthrough, which the kernels need to keep their floating-point operations as written",
                    info.name,
                    info.id()
                );
            }
            features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("lightsim-quantum"),
            required_features: features,
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc))
            .map_err(|e| anyhow!("opening {} ({}): {e}", info.name, info.id()))?;
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                *g = Some(e.to_string());
            }
        }));
        // a lost device (a driver reset after a timeout, for one) must fail
        // the run: its buffers read back as zeros without any other error
        let e3 = error.clone();
        device.set_device_lost_callback(move |reason, msg| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                let mut g = e3.lock().unwrap_or_else(|p| p.into_inner());
                *g = Some(format!("the device was lost ({msg}); a kernel may have run into the driver's time limit"));
            }
        });
        let words = module_words(precision)?;
        let r = reflect(&words, precision == Precision::F64)?;
        let entry_points: Vec<wgpu::PassthroughShaderEntryPoint> = r
            .workgroup
            .iter()
            .map(|(name, w)| wgpu::PassthroughShaderEntryPoint {
                name: name.clone().into(),
                workgroup_size: (w[0], w[1], w[2]),
            })
            .collect();
        let (module, shaders) = if naga_path {
            let m = unsafe {
                device.create_shader_module_trusted(
                    wgpu::ShaderModuleDescriptor {
                        label: Some("lightsim-quantum kernels"),
                        source: wgpu::ShaderSource::SpirV(std::borrow::Cow::Owned(words)),
                    },
                    wgpu::ShaderRuntimeChecks::unchecked(),
                )
            };
            (m, "naga")
        } else {
            let desc = match api {
                Api::Vulkan => wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("lightsim-quantum kernels"),
                    entry_points: entry_points.into(),
                    spirv: Some(std::borrow::Cow::Owned(words)),
                    ..Default::default()
                },
                Api::Metal => wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("lightsim-quantum kernels"),
                    entry_points: entry_points.into(),
                    msl: Some(msl_source(&r)?.into()),
                    ..Default::default()
                },
            };
            (
                unsafe { device.create_shader_module_passthrough(desc) },
                "passthrough",
            )
        };
        let ctx = Ctx {
            device,
            queue,
            info,
            precision,
            module,
            access: r.access,
            shaders,
            pipes: Mutex::new(HashMap::new()),
            error,
        };
        ctx.check().context("loading the kernel module")?;
        Ok(ctx)
    }

    /// The first device error since the last check, as an error.
    pub fn check(&self) -> Result<()> {
        if let Some(e) = self.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
            bail!("{} ({}): {e}", self.info.name, self.info.id());
        }
        Ok(())
    }

    /// The pipeline of kernel `name` with `push_words` 32-bit immediates
    /// (built on first use).
    pub fn pipe(&self, name: &'static str, push_words: u32) -> Result<Arc<Pipe>> {
        let mut pipes = self.pipes.lock().unwrap();
        if let Some(p) = pipes.get(name) {
            return Ok(p.clone());
        }
        let acc = self.access.get(name).cloned().ok_or_else(|| {
            anyhow!(
                "the {} kernel module has no entry point {name}",
                self.precision.name()
            )
        })?;
        if self.info.api == Api::Metal
            && self.shaders == "passthrough"
            && acc.len() + 2 > METAL_BUFFER_SLOTS
        {
            bail!(
                "kernel {name} binds {} buffers; a Metal kernel takes at most {} (the problem needs arrays larger than one buffer of {}, {:.2} GB)",
                acc.len(),
                METAL_BUFFER_SLOTS - 2,
                self.info.name,
                self.max_storage() as f64 / 1e9
            );
        }
        if acc.len() as u32 > self.info.max_storage_buffers {
            bail!(
                "kernel {name} binds {} buffers; {} allows {}",
                acc.len(),
                self.info.name,
                self.info.max_storage_buffers
            );
        }
        let entries: Vec<wgpu::BindGroupLayoutEntry> = acc
            .iter()
            .map(|&(b, ro)| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: ro },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 4 * push_words,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &self.module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
        self.check()
            .with_context(|| format!("creating the pipeline of kernel {name}"))?;
        let p = Arc::new(Pipe {
            name,
            pipeline,
            bgl,
            bindings: acc.iter().map(|x| x.0).collect(),
            push_words,
        });
        pipes.insert(name, p.clone());
        Ok(p)
    }

    /// Largest storage buffer of the device, in bytes.
    pub fn max_storage(&self) -> u64 {
        self.info.max_buffer.min(self.info.max_binding)
    }

    /// A zeroed device storage buffer of `bytes` bytes; `what` names it in
    /// the error when it does not fit.
    pub fn zeros(&self, bytes: u64, what: &str) -> Result<wgpu::Buffer> {
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.max_storage() {
            bail!(
                "{what} needs a buffer of {:.2} GB; the largest storage buffer of {} ({}) is {:.2} GB",
                size as f64 / 1e9,
                self.info.name,
                self.info.id(),
                self.max_storage() as f64 / 1e9
            );
        }
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.check().with_context(|| {
            format!(
                "allocating {:.3} GB for {what} on {}",
                size as f64 / 1e9,
                self.info.name
            )
        })?;
        Ok(b)
    }

    /// A device storage buffer holding `data`.
    pub fn upload<T: Copy>(&self, data: &[T], what: &str) -> Result<wgpu::Buffer> {
        let bytes = std::mem::size_of_val(data) as u64;
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.max_storage() {
            bail!(
                "{what} needs a buffer of {:.2} GB; the largest storage buffer of {} ({}) is {:.2} GB",
                size as f64 / 1e9,
                self.info.name,
                self.info.id(),
                self.max_storage() as f64 / 1e9
            );
        }
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut m = b
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| anyhow!("mapping an upload buffer: {e:?}"))?;
            let src =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes as usize) };
            if size == bytes {
                m.copy_from_slice(src);
            } else {
                let mut padded = src.to_vec();
                padded.resize(size as usize, 0);
                m.copy_from_slice(&padded);
            }
        }
        b.unmap();
        self.check()
            .with_context(|| format!("uploading {what} to {}", self.info.name))?;
        Ok(b)
    }

    /// Write `data` at byte offset `off` of a buffer (ordered before the
    /// next submission).
    pub fn write<T: Copy>(&self, buf: &wgpu::Buffer, off: u64, data: &[T]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.queue.write_buffer(buf, off, bytes);
    }

    /// Read `out.len()` elements from byte offset `off` of a buffer, after
    /// every submitted command.
    pub fn download<T: Copy>(&self, src: &wgpu::Buffer, off: u64, out: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(out) as u64;
        if bytes == 0 {
            return Ok(());
        }
        let size = bytes.next_multiple_of(4);
        let st = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(src, off, &st, 0, size);
        self.queue.submit(Some(enc.finish()));
        let slice = st.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        rx.recv()
            .map_err(|e| anyhow!("{e}"))?
            .map_err(|e| anyhow!("reading back from {}: {e}", self.info.name))?;
        {
            let m = slice
                .get_mapped_range()
                .map_err(|e| anyhow!("mapping a read-back buffer: {e:?}"))?;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes as usize)
            };
            dst.copy_from_slice(&m[..bytes as usize]);
        }
        st.unmap();
        self.check()
    }

    /// Wait until every submitted command has run.
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        self.check()
    }
}

/// Workgroups for a 1-D kernel of `local` threads per group over `n` items
/// (split over two dimensions beyond 65535 groups).
pub fn groups_1d(n: usize, local: u32) -> [u32; 3] {
    let g = n.div_ceil(local as usize).max(1);
    if g <= 65535 {
        [g as u32, 1, 1]
    } else {
        [65535, g.div_ceil(65535) as u32, 1]
    }
}

/// The 32-bit words of an immediate block.
pub fn words<T: Copy>(p: &T) -> Vec<u32> {
    assert_eq!(std::mem::size_of::<T>() % 4, 0);
    unsafe { std::slice::from_raw_parts(p as *const T as *const u32, std::mem::size_of::<T>() / 4) }
        .to_vec()
}

/// Records dispatches into one compute pass and submits them in batches.
pub struct Recorder<'a> {
    ctx: &'a Ctx,
    enc: Option<wgpu::CommandEncoder>,
    pass: Option<wgpu::ComputePass<'static>>,
    count: usize,
}

/// Dispatches per submission.
const BATCH: usize = 256;

/// Target duration of one submission of a split launch, in seconds.
pub const TARGET_SECONDS: f64 = 0.2;

impl<'a> Recorder<'a> {
    pub fn new(ctx: &'a Ctx) -> Recorder<'a> {
        Recorder {
            ctx,
            enc: None,
            pass: None,
            count: 0,
        }
    }

    /// Dispatch `groups` workgroups of `pipe` with `bufs` bound to the
    /// kernel's bindings (in order) and the immediates `push`.
    pub fn dispatch(
        &mut self,
        pipe: &Pipe,
        bufs: &[&wgpu::Buffer],
        push: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        if groups.contains(&0) {
            return Ok(());
        }
        if bufs.len() != pipe.bindings.len() {
            bail!(
                "kernel {} uses {} buffers, the host binds {}",
                pipe.name,
                pipe.bindings.len(),
                bufs.len()
            );
        }
        assert_eq!(
            push.len() as u32,
            pipe.push_words,
            "immediate count of {}",
            pipe.name
        );
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .zip(&pipe.bindings)
            .map(|(b, &k)| wgpu::BindGroupEntry {
                binding: k,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.bgl,
                entries: &entries,
            });
        if self.pass.is_none() {
            if self.enc.is_none() {
                self.enc = Some(
                    self.ctx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }),
                );
            }
            let p = self
                .enc
                .as_mut()
                .unwrap()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                })
                .forget_lifetime();
            self.pass = Some(p);
        }
        let pass = self.pass.as_mut().unwrap();
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        if !push.is_empty() {
            let bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
            pass.set_immediates(0, &bytes);
        }
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        self.count += 1;
        if self.count >= BATCH {
            self.submit()?;
        }
        Ok(())
    }

    /// Submit what was recorded (does not wait).
    pub fn submit(&mut self) -> Result<()> {
        self.pass = None;
        if let Some(enc) = self.enc.take() {
            self.ctx.queue.submit(Some(enc.finish()));
        }
        self.count = 0;
        self.ctx.check()
    }

    /// Submit and wait.
    pub fn finish(mut self) -> Result<()> {
        self.submit()?;
        self.ctx.wait()
    }

    /// Submit and wait, keeping the recorder.
    pub fn wait(&mut self) -> Result<()> {
        self.submit()?;
        self.ctx.wait()
    }

    /// Launch `count` items of a 1-D kernel (`local` threads per workgroup)
    /// in submissions of bounded duration: no submission may run into a
    /// driver's time limit (Mesa's RADV resets a job after 2 s, and its
    /// results then read back as zeros without any error).
    ///
    /// Up to `first` items go into the current batch. Beyond that, with
    /// `timed`, a first submission of `first` items is timed (waited for)
    /// and the rest go in back-to-back submissions sized to take about
    /// [`TARGET_SECONDS`] each at the measured rate; without `timed`, in
    /// back-to-back submissions of `first` items (for kernels whose cost per
    /// item is small and known). `push(t0, cnt)` gives the immediates of the
    /// launch that covers items `t0..t0 + cnt`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_split(
        &mut self,
        pipe: &Pipe,
        bufs: &[&wgpu::Buffer],
        local: u32,
        count: usize,
        first: usize,
        timed: bool,
        mut push: impl FnMut(usize, usize) -> Vec<u32>,
    ) -> Result<()> {
        let first = first.max(local as usize);
        if count <= first {
            return self.dispatch(pipe, bufs, &push(0, count), groups_1d(count, local));
        }
        self.submit()?;
        let mut t0 = 0usize;
        let mut per = first;
        if timed {
            self.ctx.wait()?;
            let t = std::time::Instant::now();
            self.dispatch(pipe, bufs, &push(0, first), groups_1d(first, local))?;
            self.wait()?;
            let dt = t.elapsed().as_secs_f64().max(1e-6);
            t0 = first;
            per = ((first as f64 * TARGET_SECONDS / dt) as usize).max(local as usize);
        }
        while t0 < count {
            let cnt = per.min(count - t0);
            self.dispatch(pipe, bufs, &push(t0, cnt), groups_1d(cnt, local))?;
            self.submit()?;
            t0 += cnt;
        }
        Ok(())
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
