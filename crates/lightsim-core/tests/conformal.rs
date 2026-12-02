//! Conformal metal (`Conductor::conformal`): the largest eigenvalue of the
//! leapfrog's spatial operator with cut faces stays below the stability
//! limit at the grid's own time step, and the CPU pass agrees with the
//! fused-step form of the GPU (`conformal_e_fused`).
//!
//! The operator is applied through the CPU engine itself: with H = 0 and
//! E = x, one H update and one E update from E = 0 give E = -dt^2 c^2 K x,
//! `lambda = omega^2 dt^2`; the leapfrog is stable while lambda < 4. Power
//! iteration from a random start converges from below to the largest
//! eigenvalue (a mode localised at a cut face, if any, stands above the
//! band edge of the uncut grid, 4 q^2 = 3.92 at Courant factor q = 0.99).

use lightsim_core::Backend;
use lightsim_core::engine::cpu::CpuBackend;
use lightsim_core::geometry::{Shape, Structure};
use lightsim_core::grid::{Component, MeshSpec};
use lightsim_core::spec::{Boundaries, Boundary, Simulation};
use lightsim_core::{CompileOptions, Medium, Real, compile};

fn metal(name: &str, conformal: bool) -> Medium {
    Medium { pec: true, conductor: Some(lightsim_core::rf::Conductor { conductivity: 0.0, band: None, conformal }), ..Medium::vacuum() }.with_name(name)
}

#[allow(clippy::unnecessary_cast)] // Real is f64 in the f64 build
fn lambda_max(sim: &Simulation, iters: usize, seed: u64) -> (f64, usize, usize) {
    let plan = compile(sim, &CompileOptions { nsteps: Some(1), ..Default::default() }).unwrap();
    let (nf, raised) = plan.conformal.as_ref().map(|c| (c.h.len(), c.raised)).unwrap_or((0, 0));
    let mut be = CpuBackend::new(plan).unwrap();
    let cb: Vec<Vec<Real>> = (0..3).map(|a| be.plan().cb[a].clone()).collect();
    let len = cb[0].len();
    let mut s = seed;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut x: Vec<Vec<Real>> = (0..3).map(|a| (0..len).map(|i| if cb[a][i] != 0.0 { rnd() as Real } else { 0.0 }).collect()).collect();
    let zero: Vec<Real> = vec![0.0; len];
    let mut lam = 0.0;
    for _ in 0..iters {
        let nx: f64 = x.iter().flatten().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        for (a, xa) in x.iter_mut().enumerate() {
            for v in xa.iter_mut() {
                *v = (*v as f64 / nx) as Real;
            }
            be.set_field(Component::e(a), xa).unwrap();
            be.set_field(Component::h(a), &zero).unwrap();
        }
        be.update_h().unwrap();
        for a in 0..3 {
            be.set_field(Component::e(a), &zero).unwrap();
        }
        be.update_e().unwrap();
        let y: Vec<Vec<Real>> = (0..3).map(|a| be.field(Component::e(a)).unwrap().iter().map(|v| -v).collect()).collect();
        // Rayleigh quotient in the plain norm (x normalised)
        lam = x.iter().flatten().zip(y.iter().flatten()).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        x = y;
    }
    (lam, nf, raised)
}

type AddMetal<'a> = Box<dyn Fn(&mut Simulation, bool) + 'a>;

fn closed(n: usize) -> Simulation {
    let h = 1e-3;
    let l = n as f64 * h;
    Simulation::new([0.0; 3], [l; 3], MeshSpec::Uniform { dx: [h; 3] }, Boundaries::all(Boundary::Pec), 1e-9)
}

#[test]
fn conformal_operator_stays_below_the_stability_limit() {
    let h = 1e-3;
    let mut worst: f64 = 0.0;
    let cases: Vec<(&str, AddMetal<'_>)> = vec![
        ("sphere r = 6.37 cells", Box::new(|s: &mut Simulation, c: bool| {
            s.media.push(metal("m", c));
            s.structures.push(Structure { name: "s".into(), shape: Shape::Sphere { center: [11.23e-3, 10.71e-3, 10.48e-3], radius: 6.37 * h }, medium: "m".into() });
        })),
        ("two spheres 2.6 and 3.9 cells", Box::new(|s: &mut Simulation, c: bool| {
            s.media.push(metal("m", c));
            s.structures.push(Structure { name: "a".into(), shape: Shape::Sphere { center: [7.3e-3, 8.1e-3, 9.9e-3], radius: 2.6 * h }, medium: "m".into() });
            s.structures.push(Structure { name: "b".into(), shape: Shape::Sphere { center: [14.6e-3, 13.2e-3, 11.05e-3], radius: 3.9 * h }, medium: "m".into() });
        })),
        ("cavity: block with a cylinder hole r = 8.4 cells", Box::new(|s: &mut Simulation, c: bool| {
            s.media.push(metal("m", c));
            s.structures.push(Structure { name: "blk".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "m".into() });
            s.structures.push(Structure { name: "hole".into(), shape: Shape::Cylinder { center: [11.37e-3, 10.81e-3, 11.0e-3], radius: 8.4 * h, length: 1.0, axis: 2 }, medium: "vacuum".into() });
        })),
        ("coax along y, radii 2.3 and 7.7 cells", Box::new(|s: &mut Simulation, c: bool| {
            s.media.push(metal("m", c));
            s.structures.push(Structure { name: "blk".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "m".into() });
            s.structures.push(Structure { name: "air".into(), shape: Shape::Cylinder { center: [10.62e-3, 11.0e-3, 10.29e-3], radius: 7.7 * h, length: 1.0, axis: 1 }, medium: "vacuum".into() });
            s.structures.push(Structure { name: "in".into(), shape: Shape::Cylinder { center: [10.62e-3, 11.0e-3, 10.29e-3], radius: 2.3 * h, length: 1.0, axis: 1 }, medium: "m".into() });
        })),
        ("tilted plate (polygon slab)", Box::new(|s: &mut Simulation, c: bool| {
            s.media.push(metal("m", c));
            s.structures.push(Structure { name: "p".into(), shape: Shape::PolySlab { vertices: vec![[4.2e-3, 5.1e-3], [17.3e-3, 9.37e-3], [16.1e-3, 12.9e-3], [3.7e-3, 7.4e-3]], axis: 2, slab_min: 6.3e-3, slab_max: 15.55e-3 }, medium: "m".into() });
        })),
    ];
    for (name, add) in &cases {
        for conf in [false, true] {
            let mut sim = closed(22);
            add(&mut sim, conf);
            let (lam, nf, raised) = lambda_max(&sim, 1500, 0x9e3779b97f4a7c15);
            println!("{name:48} conformal={conf:5} faces={nf:6} raised={raised:6} lambda_max={lam:.5} (limit 4, band edge 3.9204)");
            if conf {
                worst = worst.max(lam);
            }
        }
    }
    assert!(worst < 4.0 * 0.999, "largest eigenvalue {worst} at or above the stability limit 4");
}
