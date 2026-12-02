//! Long runs with CPML: once the sources have stopped the field energy must
//! not grow. A pulse with a DC part leaves a static field behind, which
//! reaches the layers. Without a frequency shift the stretched derivative
//! of a CPML vanishes at zero frequency, so the layer does not hold a
//! static field in place: on the mesh below (cells grow by 2 up to 16
//! times the smallest towards the boundaries) the energy of the static
//! field rose by 6 % in 100 000 steps (14 % in 200 000, as much in double
//! precision). In single precision the same null space let the rounding of
//! the auxiliary state grow the fields 26-fold in 3e6 steps on 3-D graded
//! meshes (`benchmarks/cpml/`). Every CPML now has a frequency shift whose
//! corner is a fraction (`PmlParams::alpha_floor`) of the lowest frequency
//! of the sources, which holds the static field (1.0000 here) at any time
//! step.

use lightsim_core::grid::{Component, MeshSpec};
use lightsim_core::monitors::Monitor;
use lightsim_core::plan::{CompileOptions, compile, lowest_source_frequency};
use lightsim_core::run_cpu;
use lightsim_core::sources::{Source, TimeSignal};
use lightsim_core::spec::{Boundaries, Boundary, PmlParams, Polarization, Simulation};

/// Nodes: two cells of `h`, then `n` cells growing by 2.
fn graded(h: f64, n: usize) -> Vec<f64> {
    let mut x = vec![0.0, h, 2.0 * h];
    let mut c = h;
    for _ in 0..n {
        c *= 2.0;
        x.push(x.last().unwrap() + c);
    }
    x
}

/// 2-D (TE), the cells of the layers 1 and 16 times the smallest, a dipole
/// pulse whose spectrum reaches DC (exp(-0.8) of its peak there).
fn scene(params: PmlParams, steps: usize) -> Simulation {
    let h = 50e-9;
    let (x, y) = (graded(h, 4), graded(h, 3));
    let (xm, ym) = (*x.last().unwrap(), *y.last().unwrap());
    let mesh = MeshSpec::Explicit { x, y, z: vec![0.0, h] };
    let pml = Boundary::Pml { layers: 12, params, inside: false };
    let mut sim = Simulation::new([0.0; 3], [xm, ym, h], mesh, Boundaries::all(pml), 1.0).two_d(2, Polarization::Te);
    let dt = sim.time_step(&sim.build_grid().unwrap()).unwrap();
    let fmax = 0.5 / dt;
    let signal = TimeSignal::gaussian(0.45 * fmax, 0.35 * fmax);
    sim.sources.push(Source::PointDipole { name: "d".into(), position: [0.5 * xm - 21e-9, 0.5 * ym + 11e-9, 0.5 * h], polarization: Component::Ex, signal, amplitude: 1.0 });
    sim.monitors.push(Monitor::Energy { name: "u".into(), min: [0.0; 3], max: [xm, ym, h], interval: steps / 400 });
    sim.shutoff = None;
    sim.run_time = steps as f64 * dt;
    sim
}

#[test]
fn static_field_in_cpml_does_not_grow() {
    let sim = scene(PmlParams::default(), 100_000);
    // one thread: the grid is tiny and the run is all per-step overhead
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let res = pool.install(|| run_cpu(&sim)).unwrap();
    let e = &res.energy["u"].energy;
    let n = e.len();
    assert!(e.iter().all(|v| v.is_finite()), "energy not finite");
    let early = e[n / 20..n * 3 / 20].iter().cloned().fold(0.0, f64::max);
    let late = e[n * 4 / 5..].iter().cloned().fold(0.0, f64::max);
    println!("energy after the source {early:.6e}, max of the last 20 % {late:.6e} (ratio {:.5})", late / early);
    assert!(late <= early * (1.0 + 1e-3), "the energy grew from {early:e} to {late:e}");
}

/// The shift of `PmlParams::alpha_floor`: `alpha = alpha_floor 2 pi eps0
/// f_lo`, with `f_lo` the lowest frequency of the sources.
fn floor_alpha_dt(sim: &Simulation, dt: f64) -> f64 {
    let f_lo = lowest_source_frequency(sim).unwrap();
    let Boundary::Pml { params, .. } = &sim.boundaries.x[0] else { panic!("not a PML") };
    params.alpha_floor * std::f64::consts::TAU * f_lo * dt
}

/// The coefficients: the static gain of the stretched derivative,
/// `1/kappa + a / (1 - b)` (exactly `alpha / (sigma + kappa alpha)`), is
/// positive at every position of the layer that has a conductivity; for the
/// classic CPML (`alpha_floor = 0`) it is zero but for the rounding of the
/// three coefficients, which leaves it of either sign.
#[test]
fn cpml_static_gain_is_positive() {
    let floor = PmlParams::default().alpha_floor;
    for (alpha_floor, shifted) in [(floor, true), (0.0, false)] {
        let sim = scene(PmlParams { alpha_floor, ..PmlParams::default() }, 1000);
        let plan = compile(&sim, &CompileOptions::default()).unwrap();
        assert!(!plan.pml.is_empty());
        let alpha_dt = floor_alpha_dt(&sim, plan.dt);
        let mut lo = f64::INFINITY;
        for slab in &plan.pml {
            let e = slab.e_b.iter().zip(&slab.e_a).zip(&slab.e_kinv);
            let h = slab.h_b.iter().zip(&slab.h_a).zip(&slab.h_kinv);
            for ((&b, &a), &k) in e.chain(h) {
                if a == 0.0 {
                    continue;
                }
                let gain = k as f64 + a as f64 / (1.0 - b as f64);
                lo = lo.min(gain);
                if shifted {
                    // alpha / (sigma + kappa alpha) with sigma dt / eps0 < 2.3 and kappa <= 2
                    assert!(gain > alpha_dt / 4.0, "static gain {gain:e} (b {b}, a {a}, 1/kappa {k}, alpha dt / eps0 {alpha_dt:e})");
                } else {
                    assert!(gain.abs() < 0.1, "static gain {gain:e} of the classic CPML (b {b}, a {a}, 1/kappa {k})");
                }
            }
        }
        println!("alpha_floor {alpha_floor:e}: alpha dt / eps0 {alpha_dt:e}, smallest static gain {lo:e}");
    }
}

/// The shift is set by the band of the sources, not by the time step: on a
/// grid run at a hundredth of the Courant step (100 times more steps per
/// period, as in oversampled multiscale runs) the layer has the same
/// `alpha`, read from `b = exp(-alpha dt / eps0)` at the inner face (no
/// conductivity there). A shift in units of `eps0 / dt` would put the
/// corner frequency of the layer above the band of the sources at 2e4 steps
/// per period, where the layer stops absorbing.
#[test]
fn cpml_shift_does_not_depend_on_the_time_step() {
    let mut alphas = vec![];
    for courant in [0.99, 0.0099] {
        let mut sim = scene(PmlParams::default(), 1000);
        sim.courant = courant;
        let plan = compile(&sim, &CompileOptions::default()).unwrap();
        // the high-x slab starts at the inner face: its first E position has sigma = 0
        let slab = plan.pml.iter().find(|p| p.axis == 0 && p.start[0] > 0).unwrap();
        assert_eq!(slab.e_a[0], 0.0);
        let alpha = -(slab.e_b[0] as f64).ln() * lightsim_core::constants::EPS0 / plan.dt;
        let expect = floor_alpha_dt(&sim, plan.dt) * lightsim_core::constants::EPS0 / plan.dt;
        println!("Courant {courant}: dt {:e}, alpha {alpha:e} S/m (expected {expect:e})", plan.dt);
        assert!((alpha / expect - 1.0).abs() < 1e-2, "alpha {alpha:e} vs {expect:e}");
        alphas.push(alpha);
    }
    assert!((alphas[0] / alphas[1] - 1.0).abs() < 1e-2, "{alphas:?}");
}
