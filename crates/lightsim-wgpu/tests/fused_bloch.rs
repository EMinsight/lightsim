//! The fused step with Bloch boundaries (complex fields: one dispatch per
//! part) against the split kernels on the same GPU (Vulkan or Metal; skipped
//! without a GPU). Boxes with Bloch phases along y and z (also periodic and
//! with absorbing layers on the other axes, and along x through the deferred
//! plane 0), two dielectric blocks, one of them lossy, and dipoles: after
//! 160 steps every component of both parts agrees to rounding.
//!
//! `LIGHTSIM_DEVICE` selects the device (`vulkan:N` or `metal:N`; default
//! the first GPU, Metal first on macOS). Metal runs 3-D grids split unless
//! `LIGHTSIM_FUSED=1`: without it the test says so and checks nothing there.

use lightsim_core::geometry::{Shape, Structure};
use lightsim_core::grid::{Component, MeshSpec};
use lightsim_core::materials::Medium;
use lightsim_core::sources::{Source, TimeSignal};
use lightsim_core::spec::{Boundaries, Boundary, Simulation};
use lightsim_core::{Backend, CompileOptions, compile};
use lightsim_wgpu::{Api, WgpuBackend};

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

const DX: f64 = 25e-9;

/// A box of 40 x 36 x 136 cells (z wider than one 128-cell tile, so that
/// tiles away from the low z face take their halo from inside), boundaries
/// `b`, a dielectric block, a lossy block and two dipoles.
fn scene(b: Boundaries) -> Simulation {
    let n = [40.0, 36.0, 136.0];
    // (absorbing layers, 12 cells a side, are added outside the region)
    let layers = [b.x[0].pml_layers(), b.y[0].pml_layers(), b.z[0].pml_layers()];
    let max = [0, 1, 2].map(|a| (n[a] - 2.0 * layers[a] as f64) * DX);
    let mut sim = Simulation::new([0.0; 3], max, MeshSpec::Uniform { dx: [DX; 3] }, b, 1e-12);
    sim.media.push(Medium::dielectric(4.0).with_name("block"));
    let mut lossy = Medium::dielectric(2.25).with_name("lossy");
    lossy.sigma = [2e4; 3];
    sim.media.push(lossy);
    let frac = |f: [f64; 3]| [f[0] * max[0], f[1] * max[1], f[2] * max[2]];
    sim.structures.push(Structure { name: "b".into(), shape: Shape::Box { min: frac([0.3, 0.2, 0.1]), max: frac([0.6, 0.55, 0.45]) }, medium: "block".into() });
    sim.structures.push(Structure { name: "l".into(), shape: Shape::Box { min: frac([0.2, 0.6, 0.6]), max: frac([0.7, 0.95, 0.97]) }, medium: "lossy".into() });
    let f0 = 3e8 / 1.0e-6;
    sim.sources.push(Source::PointDipole { name: "a".into(), position: frac([0.45, 0.5, 0.52]), polarization: Component::Ez, signal: TimeSignal::gaussian(f0, 0.4 * f0), amplitude: 1.0 });
    sim.sources.push(Source::PointDipole { name: "b".into(), position: frac([0.52, 0.07, 0.02]), polarization: Component::Ex, signal: TimeSignal::gaussian(f0, 0.4 * f0), amplitude: 0.6 });
    sim
}

/// The six components of both parts after `steps` steps, without the x
/// ghost planes (the fused step leaves them to the next step's fill).
fn run(b: &mut WgpuBackend, steps: usize) -> Vec<Vec<f32>> {
    let plane = b.plan().plane();
    let nxl = b.plan().nxl;
    for n in 0..steps {
        b.fill_ghost_e().unwrap();
        b.update_h_inject(n).unwrap();
        b.fill_ghost_h().unwrap();
        b.update_e().unwrap();
        b.finish_e().unwrap();
        b.inject_e(n).unwrap();
        b.record(n).unwrap();
    }
    let comps = [Component::Ex, Component::Ey, Component::Ez, Component::Hx, Component::Hy, Component::Hz];
    let mut out = vec![];
    for imag in [false, true] {
        b.select_set(imag).unwrap();
        for c in comps {
            out.push(b.field(c).unwrap()[plane..(nxl + 1) * plane].to_vec());
        }
    }
    b.select_set(false).unwrap();
    out
}

#[test]
fn fused_bloch_matches_split() {
    let Some((api, dev)) = device() else { return };
    let k0 = std::f64::consts::TAU / 1.0e-6;
    let bl = |k: f64| [Boundary::Bloch { k }, Boundary::Bloch { k }];
    let cases: [(&str, Boundaries); 3] = [
        ("Bloch y and z, absorbing x", Boundaries { x: [Boundary::pml(), Boundary::pml()], y: bl(0.31 * k0), z: bl(0.17 * k0) }),
        ("Bloch x and y, periodic z", Boundaries { x: bl(0.23 * k0), y: bl(-0.29 * k0), z: [Boundary::Periodic, Boundary::Periodic] }),
        ("absorbing y, Bloch z and x", Boundaries { x: bl(0.11 * k0), y: [Boundary::pml(), Boundary::pml()], z: bl(0.41 * k0) }),
    ];
    for (what, b) in cases {
        let sim = scene(b);
        let plan = compile(&sim, &CompileOptions::default()).unwrap();
        assert!(plan.bloch, "{what}: complex fields");
        let mut fused = WgpuBackend::new_with(plan.clone(), api, dev, true).unwrap();
        if !fused.name().contains("fused") {
            eprintln!("skipped: {} runs these grids split (LIGHTSIM_FUSED=1 forces the fused step)", fused.name());
            return;
        }
        let mut split = WgpuBackend::new_with(plan, api, dev, false).unwrap();
        let (a, s) = (run(&mut fused, 160), run(&mut split, 160));
        let peak = s.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(&s).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0f32, f32::max);
        // (the imaginary part must carry a field: the phases are in use)
        let peak_im = s[6..].iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        println!("{what}: {} vs split: max difference {:.2e} of the peak {:.3e} (imaginary part peak {:.3e})", fused.name(), diff / peak, peak, peak_im);
        assert!(peak > 0.0 && peak_im > 1e-3 * peak, "{what}: no field in one of the parts");
        assert!(diff <= 2e-5 * peak, "{what}: fused and split differ by {:.2e} of the peak", diff / peak);
        // and per component of each part, against its own peak (the
        // imaginary part is much weaker here: it carries the rounding of the
        // real part's phase factors, ~1e-4 of its peak)
        for (q, (x, y)) in a.iter().zip(&s).enumerate() {
            let pk = y.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            assert!(d <= 1e-3 * pk, "{what}: component {q} differs by {:.2e} of its peak", d / pk);
        }
    }
}
