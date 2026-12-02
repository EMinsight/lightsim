//! Long run of the surface-impedance update (a cavity in a copper body,
//! `Conductor { conductivity }`): the field energy must not grow once the
//! sources have stopped. Before the pole factors of the fitted ladder were
//! put on an exact grid, the rounding of the recursion coefficients in
//! single precision moved the root at 1 of a slow pole to 1 + 3e-5, and the
//! energy of such a cavity grew out of the rounding noise after about
//! 700 000 steps. This run is short of the 2 000 000-step records of
//! `benchmarks/rf/` but long enough for that growth to show.

use lightsim_core::geometry::{Shape, Structure};
use lightsim_core::grid::{Component, MeshSpec};
use lightsim_core::monitors::Monitor;
use lightsim_core::sources::{Source, TimeSignal};
use lightsim_core::spec::{Boundaries, Boundary, Simulation};
use lightsim_core::{Medium, run_cpu};

#[test]
fn copper_cavity_energy_does_not_grow() {
    let h = 1e-3;
    let (a, b, c) = (5e-3, 3e-3, 6e-3);
    let w = 2.0 * h;
    let mut sim = Simulation::new([-w; 3], [a + w, b + w, c + w], MeshSpec::Uniform { dx: [h; 3] }, Boundaries::all(Boundary::Pec), 1.0);
    let cu = lightsim_core::rf::Conductor { conductivity: 5.8e7, band: Some([5e9, 15e9]), conformal: false };
    sim.media.push(Medium { pec: true, conductor: Some(cu), ..Medium::vacuum() }.with_name("cu"));
    sim.structures.push(Structure { name: "block".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "cu".into() });
    sim.structures.push(Structure { name: "cavity".into(), shape: Shape::Box { min: [0.0; 3], max: [a, b, c] }, medium: "vacuum".into() });
    // broadband pulses (DC up to the top of the grid's band)
    sim.sources.push(Source::PointDipole { name: "d1".into(), position: [2.3e-3, 1.1e-3, 3.7e-3], polarization: Component::Ez, signal: TimeSignal::gaussian(40e9, 40e9), amplitude: 1.0 });
    sim.sources.push(Source::PointDipole { name: "d2".into(), position: [3.2e-3, 1.4e-3, 2.1e-3], polarization: Component::Ex, signal: TimeSignal::gaussian(60e9, 45e9), amplitude: 1.0 });
    let steps = 1_200_000usize;
    sim.monitors.push(Monitor::Energy { name: "u".into(), min: [0.0; 3], max: [a, b, c], interval: steps / 400 });
    sim.shutoff = None;
    let dt = sim.time_step(&sim.build_grid().unwrap()).unwrap();
    sim.run_time = steps as f64 * dt;
    // one thread: the grid is tiny and the run is all per-step overhead
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let res = pool.install(|| run_cpu(&sim)).unwrap();
    let e = &res.energy["u"].energy;
    let n = e.len();
    assert!(e.iter().all(|v| v.is_finite()), "energy not finite");
    let mid = e[n / 2];
    let late = e[n * 4 / 5..].iter().cloned().fold(0.0, f64::max);
    println!("energy at 10 % {:.4e}, 50 % {mid:.4e}, max of the last 20 % {late:.4e} ({steps} steps)", e[n / 10]);
    assert!(late <= mid * (1.0 + 1e-3), "the energy grew from {mid:e} to {late:e}");
}

/// The surface impedance of conformal metal (`Conductor { conductivity,
/// conformal: true }`): a copper can with its axis off the grid, cut faces
/// of every size, broadband pulses from DC up; once the sources have
/// stopped the energy settles on the static field and must not grow (the
/// update is the trapezoidal step of a passive ladder on each cut face).
#[test]
fn conformal_copper_can_energy_does_not_grow() {
    let h = 1e-3;
    let l = 18.0 * h;
    let mut sim = Simulation::new([0.0; 3], [l, l, 14.0 * h], MeshSpec::Uniform { dx: [h; 3] }, Boundaries::all(Boundary::Pec), 1.0);
    let cu = lightsim_core::rf::Conductor { conductivity: 5.8e7, band: Some([5e9, 15e9]), conformal: true };
    sim.media.push(Medium { pec: true, conductor: Some(cu), ..Medium::vacuum() }.with_name("cu"));
    sim.structures.push(Structure { name: "block".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "cu".into() });
    sim.structures.push(Structure { name: "can".into(), shape: Shape::Cylinder { center: [9.37e-3, 8.81e-3, 7.13e-3], radius: 6.3 * h, length: 8.7 * h, axis: 2 }, medium: "vacuum".into() });
    let dt = sim.time_step(&sim.build_grid().unwrap()).unwrap();
    let fmax = 0.5 / dt;
    sim.sources.push(Source::PointDipole { name: "d1".into(), position: [11.1e-3, 9.6e-3, 5.3e-3], polarization: Component::Ez, signal: TimeSignal::gaussian(0.3 * fmax, 0.3 * fmax), amplitude: 1.0 });
    sim.sources.push(Source::PointDipole { name: "d2".into(), position: [8.1e-3, 10.6e-3, 8.3e-3], polarization: Component::Ex, signal: TimeSignal::gaussian(0.25 * fmax, 0.25 * fmax), amplitude: 1.0 });
    let steps = 300_000usize;
    sim.monitors.push(Monitor::Energy { name: "u".into(), min: [3.0e-3, 2.5e-3, 2.7e-3], max: [15.7e-3, 15.1e-3, 11.5e-3], interval: steps / 400 });
    sim.shutoff = None;
    sim.run_time = steps as f64 * dt;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let res = pool.install(|| run_cpu(&sim)).unwrap();
    let e = &res.energy["u"].energy;
    let n = e.len();
    assert!(e.iter().all(|v| v.is_finite()), "energy not finite");
    let mid = e[n / 2];
    let late = e[n * 4 / 5..].iter().cloned().fold(0.0, f64::max);
    println!("energy at 10 % {:.4e}, 50 % {mid:.4e}, max of the last 20 % {late:.4e} ({steps} steps)", e[n / 10]);
    assert!(late <= mid * (1.0 + 1e-4), "the energy grew from {mid:e} to {late:e}");
}
