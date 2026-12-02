//! The 3-D grid statics on the GPU (CUDA kernels of `kernels/cuda/src/bin/eo_statics.rs`) against the
//! closed form and the CPU reference. Built with `--features cuda`; skipped
//! without a GPU. `LIGHTSIM_GPU` selects the device ordinal (default 0).
#![cfg(feature = "cuda")]

use lightsim_eo::grid3d::{Grid3, Problem3, Solid, section_lines};
use lightsim_eo::section::{EPS0, MeshSpec, Section, Shape};
use lightsim_eo::statics::Outer;
use lightsim_eo::validation::small_tfln;

fn ordinal() -> Option<usize> {
    if lightsim_cuda::device_count().unwrap_or(0) == 0 {
        eprintln!("skipped: no GPU");
        return None;
    }
    Some(std::env::var("LIGHTSIM_GPU").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0))
}

/// Largest potential difference between two solutions (volts; drive 1 V).
fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// Two dielectric layers between plates: the capacitance and the field in
/// closed form, and the CPU solve to the same residual.
#[test]
fn layered_plates_gpu() {
    let Some(gpu) = ordinal() else { return };
    let (w, d1, d2) = (1e-6, 0.5e-6, 1.0e-6);
    let sec = Section {
        shapes: vec![
            Shape::rect("bot", "Au", [-1.0, -0.2e-6, 1.0, 0.0], 0, 0.0),
            Shape::rect("a", "SiO2", [-1.0, 0.0, 1.0, d1], 1, 0.0),
            Shape::rect("b", "Si", [-1.0, d1, 1.0, d1 + d2], 1, 0.0),
            Shape::rect("top", "Au", [-1.0, d1 + d2, 1.0, d1 + d2 + 0.2e-6], 0, 0.0),
        ],
        materials: Default::default(),
        mesh: MeshSpec::default(),
    };
    let grid = Grid3 { x: Grid3::lines(0.0, w, 0.1e-6), y: Grid3::lines_through(&[-0.2e-6, 0.0, d1, d1 + d2, d1 + d2 + 0.2e-6], 0.05e-6), z: Grid3::lines(0.0, w, 0.25e-6) };
    let p = Problem3::from_section(&sec, &[], grid, &[("top", 1.0), ("bot", 0.0)], Outer::Neumann).unwrap();
    let g = p.solve_gpu(gpu, 1e-12, 10000).unwrap();
    let c = p.solve(1e-12, 10000).unwrap();
    assert_eq!(g.device, format!("cuda:{gpu}"));
    let exact = EPS0 * w * w / (d1 / 3.9 + d2 / 11.7);
    assert!((g.capacitance() - exact).abs() / exact < 1e-9, "{} {}", g.capacitance(), exact);
    let e = g.field_at([0.5e-6, 0.25e-6, 0.5e-6]);
    let e_exact = 1.0 / (3.9 * (d1 / 3.9 + d2 / 11.7));
    assert!((e[1] + e_exact).abs() / e_exact < 1e-9, "{e:?}");
    assert!(max_diff(&g.phi, &c.phi) < 1e-11, "{}", max_diff(&g.phi, &c.phi));
}

/// A thin-film rib between finite electrodes (3-D: the field leaks past the
/// electrode ends), on a graded grid of a few hundred thousand nodes: the GPU
/// and the CPU take the same number of iterations to ||r|| / ||b|| = 1e-10
/// and give the same potential, field and capacitance.
#[test]
fn finite_electrodes_gpu_vs_cpu() {
    let Some(gpu) = ordinal() else { return };
    let mut dev = small_tfln();
    dev.sidewall = 90.0;
    dev.box_thickness = 1.5e-6;
    dev.substrate = 0.5e-6;
    dev.air = 2.0e-6;
    dev.ground_width = 3e-6;
    let full = dev.section();
    let mut sec = full.clone();
    let (l0, lz) = (6e-6, 10e-6);
    let mut solids = vec![];
    sec.shapes.retain(|s| {
        if s.name == "signal" || s.name == "ground1" {
            solids.push(Solid { shape: s.clone(), z: [0.0, l0] });
            false
        } else {
            true
        }
    });
    let g = 0.5 * dev.gap;
    let xs = section_lines(&full, 0, [-g - 0.3e-6, g + 0.3e-6], 50e-9, 0.25e-6).unwrap();
    let ys = section_lines(&full, 1, [-0.2e-6, dev.slab + dev.metal_thickness + 0.2e-6], 50e-9, 0.25e-6).unwrap();
    let zs = Grid3::graded(&[0.0, l0 - 1e-6, l0 + 1e-6, lz], &|z| if (l0 - 1e-6..=l0 + 1e-6).contains(&z) { 0.1e-6 } else { 0.5e-6 });
    let p = Problem3::from_section(&sec, &solids, Grid3 { x: xs, y: ys, z: zs }, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann).unwrap();
    let n = p.grid.n_nodes();
    assert!(n > 100_000, "{n} nodes");
    let tol = 1e-10;
    let c = p.solve(tol, 200_000).unwrap();
    let gg = p.solve_gpu(gpu, tol, 200_000).unwrap();
    eprintln!("{n} nodes: CPU {} it {:.3} s, GPU {} it {:.3} s", c.iterations, c.seconds, gg.iterations, gg.seconds);
    assert!(gg.residual <= tol && c.residual <= tol);
    assert!(c.iterations.abs_diff(gg.iterations) <= 2, "{} {}", c.iterations, gg.iterations);
    assert!(max_diff(&gg.phi, &c.phi) < 1e-8, "{}", max_diff(&gg.phi, &c.phi));
    let rel = (gg.capacitance() - c.capacitance()).abs() / c.capacitance();
    assert!(rel < 1e-8, "{rel}");
    for z in [0.0, 0.5 * l0, l0, l0 + 0.5e-6] {
        let (a, b) = (gg.field_at([0.0, 0.45e-6, z]), c.field_at([0.0, 0.45e-6, z]));
        assert!((a[0] - b[0]).abs() <= 1e-7 * b[0].abs().max(1.0), "z = {z}: {a:?} {b:?}");
    }
    // the field falls off past the electrode ends (over a few gaps)
    let ex = |z: f64| gg.field_at([0.0, 0.45e-6, z])[0].abs();
    assert!(ex(lz) < 0.5 * ex(0.0) && ex(lz) < ex(l0), "{} {} {}", ex(0.0), ex(l0), ex(lz));
}
