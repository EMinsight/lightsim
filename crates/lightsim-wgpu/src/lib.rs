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

/// How many slabs each device takes so that a field component of a slab fits
/// its largest storage buffer of `cap` cells: a field of a slab `nxl` cells
/// wide holds `(nxl + 2) ny nz` cells.
fn slabs_per_device(n: [usize; 3], cap: u64, devices: usize) -> usize {
    let plane = (n[1] * n[2]).max(1) as u64;
    let widest = (cap / plane).saturating_sub(2).max(1) as usize;
    n[0].div_ceil(widest).div_ceil(devices.max(1)).max(1)
}

/// The largest storage buffer of the devices, in field cells (four bytes
/// each). `LIGHTSIM_WGPU_MAX_BUFFER` (bytes) sets a smaller limit: for a
/// driver that reports more than it gives, and for tests of the split.
fn buffer_cells(api: Api, devs: &[usize]) -> Result<u64> {
    let mut most = u64::MAX;
    for d in devs {
        let info = &gpu::context(api, *d)?.info;
        most = most.min(info.max_buffer.min(info.max_binding));
    }
    if let Some(limit) = std::env::var("LIGHTSIM_WGPU_MAX_BUFFER").ok().and_then(|v| v.parse::<u64>().ok()) {
        most = most.min(limit);
    }
    Ok(most / 4)
}

/// The device of each x-slab of a grid of `n` cells on the given devices.
///
/// A field component must fit one storage buffer of its device, and a
/// driver's largest buffer can be far smaller than the device's memory (2 GB
/// on a GPU that shares 100 GB with its processor). A device then takes
/// several slabs of the domain, next to each other, so that each fits: the
/// same engine as for several devices, with the halos copied through the
/// host.
pub fn slab_devices(n: [usize; 3], api: Api, devs: &[usize]) -> Result<Vec<usize>> {
    let times = slabs_per_device(n, buffer_cells(api, devs)?, devs.len());
    Ok(devs.iter().flat_map(|d| std::iter::repeat_n(*d, times)).collect())
}

/// Build the slab backends of a simulation for the given devices of `api`
/// (in x order; a device takes several slabs when a field of the grid does
/// not fit one of its buffers, see [`slab_devices`]).
pub fn build_slabs(sim: &Simulation, api: Api, devs: &[usize]) -> Result<Vec<WgpuBackend>> {
    if sim.fixed_angle {
        anyhow::bail!("a fixed-angle simulation runs on the fixed-angle engine: use lightsim_wgpu::fixed_angle (or build_backends)");
    }
    let grid = sim.build_grid()?;
    let nx = grid.n()[0];
    let split = slab_devices(grid.n(), api, devs)?;
    let devs = &split[..split.len().min((nx / 2).max(1))];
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A device takes as many slabs as its largest buffer asks for.
    #[test]
    fn a_grid_larger_than_one_buffer_is_split_over_its_device() {
        // a buffer of 2^31 bytes holds 2^29 cells
        let cap = 1u64 << 29;
        // 512 million cells in one piece: (800 + 2) 800 800 cells fit
        assert_eq!(slabs_per_device([800, 800, 800], cap, 1), 1);
        // 805 million cells: a slab may be 679 - 2 cells wide, so two slabs
        assert_eq!(slabs_per_device([1024, 1024, 768], cap, 1), 2);
        // two devices already share it
        assert_eq!(slabs_per_device([1024, 1024, 768], cap, 2), 1);
        // 4.3 billion cells on one device: nine slabs (a slab may be 126 cells wide)
        assert_eq!(slabs_per_device([1024, 2048, 2048], cap, 1), 9);
        assert_eq!(slabs_per_device([1024, 2048, 2048], cap, 4), 3);
        // a plane that is itself larger than a buffer cannot be helped by slabs along x: one cell wide at best
        assert_eq!(slabs_per_device([10, 40000, 40000], cap, 1), 10);
        // two dimensions, small grids
        assert_eq!(slabs_per_device([4000, 4000, 1], cap, 1), 1);
        assert_eq!(slabs_per_device([64, 64, 64], cap, 1), 1);
    }
}
