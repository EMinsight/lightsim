//! A grid whose field does not fit one storage buffer of its GPU runs in
//! several slabs on that GPU, and gives what one piece gives.
//!
//! The limit is set with `LIGHTSIM_WGPU_MAX_BUFFER` (this file is a test
//! program of its own, so that no other test sees the variable): the wire
//! drawn as a polygon, which a cut goes through, in one piece and in three
//! slabs on the same device. Skipped without a GPU. `LIGHTSIM_DEVICE`
//! selects the device (`vulkan:N` or `metal:N`).

use lightsim_core::grid::Component;
use lightsim_core::run::RunOptions;
use lightsim_core::validation::{self, dft_rel_diff};
use lightsim_wgpu::Api;

fn device() -> Option<(Api, usize)> {
    let id = match std::env::var("LIGHTSIM_DEVICE") {
        Ok(d) => d,
        Err(_) => {
            let mut devs = lightsim_wgpu::gpu::all_devices();
            devs.sort_by_key(|d| d.api != Api::Metal);
            match devs.iter().find(|d| d.kind != "CPU") {
                Some(d) => d.id(),
                None => {
                    eprintln!("skipped: no GPU");
                    return None;
                }
            }
        }
    };
    let (api, rest) = if let Some(r) = id.strip_prefix("metal") { (Api::Metal, r) } else { (Api::Vulkan, id.strip_prefix("vulkan").expect("LIGHTSIM_DEVICE: vulkan:N or metal:N")) };
    Some((api, rest.trim_start_matches(':').parse().unwrap_or(0)))
}

#[test]
fn a_field_larger_than_one_buffer_runs_in_slabs_on_the_same_device() {
    let Some((api, dev)) = device() else { return };
    let sim = validation::polygon_guide();
    let n = sim.build_grid().unwrap().n();
    let opts = RunOptions { progress_every: 0 };
    let one = lightsim_wgpu::run(&sim, api, &[dev], &opts).unwrap();
    assert!(one.flux["through"].iter().all(|f| *f > 0.0));
    assert!(!one.stats.backend.contains(" + "), "one piece expected: {}", one.stats.backend);
    // a buffer that holds a third of the grid's planes (and the two ghost planes of a slab)
    let bytes = 4 * (n[1] * n[2]) * (n[0].div_ceil(3) + 2);
    // SAFETY: this test program has one test, and nothing else reads the environment meanwhile
    unsafe { std::env::set_var("LIGHTSIM_WGPU_MAX_BUFFER", bytes.to_string()) };
    let split = lightsim_wgpu::run(&sim, api, &[dev], &opts).unwrap();
    unsafe { std::env::remove_var("LIGHTSIM_WGPU_MAX_BUFFER") };
    assert_eq!(split.stats.backend.matches(" + ").count(), 2, "three slabs expected: {}", split.stats.backend);
    for (a, b) in one.flux["through"].iter().zip(&split.flux["through"]) {
        assert!((a - b).abs() <= 1e-5 * a.abs(), "flux {b} in slabs against {a} in one piece");
    }
    let d = dft_rel_diff(&one, &split, "top", Component::Ey);
    println!("{}: three slabs on one device against one piece: max |difference| / peak = {d:.2e}", split.stats.backend);
    assert!(d < 1e-5, "max |one piece - slabs| / peak = {d:.3e}");
}
