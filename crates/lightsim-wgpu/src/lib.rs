//! # lightsim-wgpu
//!
//! Portable GPU backend for lightsim: the FDTD kernels are written in Rust in
//! `kernels/spirv/` and compiled to SPIR-V with rust-gpu; this crate embeds
//! the module and runs it through wgpu on Vulkan (AMD through RADV, NVIDIA,
//! Intel; device strings `vulkan:N`) and on Metal (Apple GPUs, `metal:N`;
//! naga translates the SPIR-V to MSL). The Vulkan loader is opened at run
//! time, so building needs no SDK. The kernels are single precision; Metal
//! has no double precision at all.
//!
//! [`WgpuBackend`] holds one x-slab on one GPU and implements
//! [`lightsim_core::Backend`] with split kernels (H update, E update, CPML
//! corrections, sources, monitors as separate dispatches), the structure of
//! the CUDA backend's split path. Plans with media or features it does not
//! run yet are refused with an error that names them.

pub mod autodiff;
mod backend;
pub mod fixed_angle;
mod fused;
pub mod gpu;
mod media;
mod params;

pub use backend::WgpuBackend;
pub use gpu::Api;

// The kernels are single precision: this crate needs the default (f32)
// lightsim-core, not one built with the `f64` feature.
const _: () = assert!(!lightsim_core::REAL_IS_F64, "lightsim-wgpu needs the default f32 lightsim-core: the f64 (double-precision) build is CPU only");

use anyhow::Result;
use lightsim_core::plan::{CompileOptions, compile_with_grid, decompose_x};
use lightsim_core::run::{Chain, RunOptions, run_chain};
use lightsim_core::{Results, Simulation};

/// Number of devices of `api` (0 when the platform has no driver for it).
pub fn device_count(api: Api) -> usize {
    gpu::devices(api).len()
}

/// Let go of the device contexts this process keeps.
pub fn release_devices() -> usize {
    gpu::release_devices()
}

/// Build the slab backends of a simulation for the given devices of `api` (in x order).
pub fn build_slabs(sim: &Simulation, api: Api, devs: &[usize]) -> Result<Vec<WgpuBackend>> {
    if sim.fixed_angle {
        anyhow::bail!("a fixed-angle simulation runs on the fixed-angle engine: use lightsim_wgpu::fixed_angle (or build_backends)");
    }
    let grid = sim.build_grid()?;
    let nx = grid.n()[0];
    let devs = &devs[..devs.len().min((nx / 2).max(1))];
    let parts = decompose_x(nx, &vec![1.0; devs.len()]);
    let mut out = Vec::with_capacity(devs.len());
    for (r, (&d, &(x0, nxl))) in devs.iter().zip(parts.iter()).enumerate() {
        let opts = CompileOptions { slab: Some((x0, nxl)), nslabs: devs.len(), slab_index: r, ..Default::default() };
        let plan = compile_with_grid(sim, grid.clone(), &opts)?;
        out.push(WgpuBackend::new(plan, api, d)?);
    }
    Ok(out)
}

/// The backends of a simulation on devices of `api`: x-slabs of the plain
/// engine, or the fixed-angle engine (one device) for fixed-angle runs.
pub fn build_backends(sim: &Simulation, api: Api, devs: &[usize]) -> Result<Vec<Box<dyn lightsim_core::Backend>>> {
    if sim.fixed_angle {
        return Ok(vec![fixed_angle::backend(sim, api, devs)?]);
    }
    Ok(build_slabs(sim, api, devs)?.into_iter().map(|b| Box::new(b) as Box<dyn lightsim_core::Backend>).collect())
}

/// Compile and run a simulation on devices of `api` (several: x-slabs with
/// halos exchanged through the host).
pub fn run(sim: &Simulation, api: Api, devs: &[usize], opts: &RunOptions) -> Result<Results> {
    if sim.fixed_angle {
        return fixed_angle::run(sim, api, devs, opts);
    }
    let slabs = build_slabs(sim, api, devs)?;
    let n = slabs.len();
    let boxed: Vec<Box<dyn lightsim_core::Backend>> = slabs.into_iter().map(|b| Box::new(b) as Box<dyn lightsim_core::Backend>).collect();
    let mut chain = Chain::new(boxed);
    chain.local_wrap = n > 1 && sim.boundaries.x[0].is_periodic();
    run_chain(&mut chain, opts)
}
