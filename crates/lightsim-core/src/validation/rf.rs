//! RF and antenna cases ([`crate::rf`]): rectangular waveguide, radar cross
//! section of a PEC sphere, PEC and copper cavities (rectangular and
//! cylindrical), coaxial line,
//! microstrip, half-wave dipole and monopole. References: closed forms,
//! the Mie series, Pozar's cavity Q, Hammerstad-Jensen, and a Hallen
//! method-of-moments solution ([`crate::rf::reference`]).

use super::*;
use crate::rf::reference as rref;
use crate::rf::{Conductor, LumpedPort, MetalSheet};

fn metal(name: &str, sigma: f64) -> Medium {
    Medium { pec: true, conductor: Some(Conductor { conductivity: sigma, band: None, conformal: false }), ..Medium::vacuum() }.with_name(name)
}

fn pml12() -> Boundary {
    Boundary::Pml { layers: 12, params: Default::default(), inside: false }
}

/// Frequency of the largest peak of the Hann-windowed spectrum of `x`
/// (samples every `dt`) in `[f1, f2]`: a coarse scan, then golden-section
/// refinement of the discrete-time Fourier transform.
fn peak_frequency(x: &[f64], dt: f64, f1: f64, f2: f64) -> f64 {
    let n = x.len();
    let w: Vec<f64> = (0..n).map(|i| x[i] * (0.5 - 0.5 * (TAU * i as f64 / (n - 1) as f64).cos())).collect();
    let mag = |f: f64| -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        let dph = TAU * f * dt;
        let (sd, cd) = dph.sin_cos();
        let (mut s, mut c) = (0.0f64, 1.0f64);
        for v in &w {
            re += v * c;
            im += v * s;
            let c2 = c * cd - s * sd;
            s = s * cd + c * sd;
            c = c2;
        }
        re * re + im * im
    };
    let m = 400;
    let mut best = (f1, 0.0);
    for i in 0..=m {
        let f = f1 + (f2 - f1) * i as f64 / m as f64;
        let v = mag(f);
        if v > best.1 {
            best = (f, v);
        }
    }
    let h = (f2 - f1) / m as f64;
    let (mut a, mut b) = (best.0 - h, best.0 + h);
    let g = 0.618_033_988_749_894_9;
    for _ in 0..80 {
        let c = b - g * (b - a);
        let d = a + g * (b - a);
        if mag(c) > mag(d) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

/// TE10 of a rectangular waveguide (WR-90 cross-section, PEC walls):
/// propagation constant and cutoff against the closed form; a straight,
/// matched section between two waveguide ports (S21 = 1, S11 = 0).
pub fn rf_waveguide_te10(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_waveguide_te10");
    let (a, b) = (22.86e-3, 10.16e-3);
    let (dx, dy, dz) = (1.0e-3, a / 24.0, b / 10.0);
    let lx = 0.12;
    let mut bnd = Boundaries::all(Boundary::Pec);
    bnd.x = [pml12(), pml12()];
    let mut sim = Simulation::new([0.0, 0.0, 0.0], [lx, a, b], MeshSpec::Uniform { dx: [dx, dy, dz] }, bnd, 8e-9);
    let (f0, fw) = (10e9, 2e9);
    let freqs = [8.5e9, 10e9, 11.5e9];
    let (xs, x1, x2) = (0.02, 0.05, 0.09);
    let mode_at = |sim: &Simulation, x: f64, f: f64| crate::rf::tem::waveguide_mode(sim, 0, x, [x, 0.0, 0.0], [x, a, b], f, 1, 0);
    let mut prof = mode_at(&sim, xs, f0)?.profile;
    for f in [freqs[0], freqs[2]] {
        prof.others.push(mode_at(&sim, xs, f)?.profile);
    }
    let sig = TimeSignal::gaussian(f0, fw);
    sim.sources.push(Source::Mode { name: "port1".into(), axis: 0, position: xs, direction: Direction::Plus, min: [xs, 0.0, 0.0], max: [xs, a, b], profile: prof.clone(), signal: sig, amplitude: 1.0 });
    for (nm, x) in [("m1", x1), ("m2", x2)] {
        let mut p = mode_at(&sim, x, f0)?.profile;
        for f in [freqs[0], freqs[2]] {
            p.others.push(mode_at(&sim, x, f)?.profile);
        }
        sim.monitors.push(Monitor::Mode { name: nm.into(), axis: 0, position: x, min: [x, 0.0, 0.0], max: [x, a, b], freqs: freqs.to_vec(), modes: vec![p], apodization: Apodization::default(), per_frequency: None });
    }
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let amp = |m: &str, plus: bool, fi: usize| -> Complex64 {
        let r = &res.modes[m];
        if plus { Complex64::new(r.amp_plus_re[0][fi], r.amp_plus_im[0][fi]) } else { Complex64::new(r.amp_minus_re[0][fi], r.amp_minus_im[0][fi]) }
    };
    let kc = PI / a;
    let mut kc_meas = 0.0;
    for (fi, f) in freqs.iter().enumerate() {
        let k = TAU * f / C0;
        let beta = (k * k - kc * kc).sqrt();
        let ratio = amp("m2", true, fi) / amp("m1", true, fi);
        let bm = wavenumber(ratio, x2 - x1, beta);
        rep.check(&format!("beta / closed form @ {:.1} GHz", f / 1e9), bm / beta, 1.0, 0.01);
        rep.check(&format!("|S21| of the matched section @ {:.1} GHz", f / 1e9), ratio.norm(), 1.0, 0.01);
        rep.check_abs(&format!("|S11| of the matched section @ {:.1} GHz", f / 1e9), (amp("m1", false, fi) / amp("m1", true, fi)).norm(), 0.0, 0.02);
        kc_meas += (k * k - bm * bm).sqrt() / freqs.len() as f64;
    }
    rep.check("TE10 cutoff wavenumber / (pi / a)", kc_meas / kc, 1.0, 0.01);
    Ok(rep)
}

/// Radar cross section of a perfectly conducting sphere (radius 10 cells,
/// staircased) against the Mie series: backscattering cross section and
/// total scattering cross section, ka from 1.2 to 2.3.
pub fn rf_pec_sphere_rcs(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_pec_sphere_rcs");
    let r = 10e-3;
    let d = r / 10.0;
    let l = 21e-3;
    let mut sim = Simulation::new([-l; 3], [l; 3], MeshSpec::Uniform { dx: [d; 3] }, Boundaries::all_pml(), 4e-9);
    sim.media.push(metal("sphere_metal", 0.0));
    sim.structures.push(Structure { name: "sphere".into(), shape: Shape::Sphere { center: [0.0; 3], radius: r }, medium: "sphere_metal".into() });
    let sig = TimeSignal::gaussian(8e9, 3e9);
    let t = 14e-3;
    sim.sources.push(Source::Tfsf { name: "pw".into(), min: [-t; 3], max: [t; 3], axis: 0, direction: Direction::Plus, polarization: Component::Ez, signal: sig.clone(), amplitude: 1.0 });
    let freqs = vec![5.5e9, 7e9, 8.5e9, 10e9, 11e9];
    let fb = 17e-3;
    sim.monitors.push(Monitor::FarField { name: "ff".into(), min: [-fb; 3], max: [fb; 3], freqs: freqs.clone(), theta: vec![PI / 2.0], phi: vec![PI], n_medium: 1.0, apodization: Apodization::default() });
    sim.monitors.push(Monitor::FluxBox { name: "sca".into(), min: [-fb; 3], max: [fb; 3], freqs: freqs.clone(), apodization: Apodization::default() });
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let sp = sig.spectrum(&freqs, res.dt, res.stats.steps, 0.0);
    let rcs = crate::rf::antenna::radar_cross_section(&res.far_field["ff"], &sp, 1.0, 1.0);
    let area = PI * r * r;
    let (mut num, mut den) = (0.0, 0.0);
    for (i, f) in freqs.iter().enumerate() {
        let ka = TAU * f / C0 * r;
        let (qs, qb) = rref::mie_pec(ka);
        num += rcs[i] / area;
        den += qb;
        let inc = sp[i].norm_sqr() / (2.0 * ETA0);
        rep.check(&format!("scattering cross section / Mie @ ka = {ka:.2}"), res.flux["sca"][i] / inc / area / qs, 1.0, 0.04);
    }
    // the backscattering cross section swings with ka (creeping waves against
    // the specular reflection), so the staircase's radius error of a few per
    // cent of a cell moves it by up to 30 % at single frequencies at 10 cells
    // per radius (see benchmarks/rf for its convergence): checked here over
    // the band
    rep.check("backscatter RCS / Mie, summed over ka = 1.15 to 2.31", num / den, 1.0, 0.05);
    Ok(rep)
}

/// Resonances of a PEC rectangular cavity (22.86 x 10.16 x 30 mm, the walls
/// are the domain's PEC faces): TE101, TE102 and TE201 against the closed
/// form, and against the exact dispersion relation of the Yee grid.
#[allow(clippy::unnecessary_cast)] // Real is f64 in the f64 build
pub fn rf_cavity_resonances(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_cavity_resonances");
    let (a, b, dd) = (22.86e-3, 10.16e-3, 30e-3);
    let (nx, ny, nz) = (24usize, 10usize, 30usize);
    let h = [a / nx as f64, b / ny as f64, dd / nz as f64];
    let mut sim = Simulation::new([0.0; 3], [a, b, dd], MeshSpec::Uniform { dx: h }, Boundaries::all(Boundary::Pec), 60e-9);
    let sig = TimeSignal::gaussian(11e9, 5e9);
    sim.sources.push(Source::PointDipole { name: "d".into(), position: [0.31 * a, 0.5 * b, 0.23 * dd], polarization: Component::Ey, signal: sig, amplitude: 1.0 });
    sim.monitors.push(Monitor::Probe { name: "p".into(), position: [0.62 * a, 0.5 * b, 0.41 * dd], components: vec![Component::Ey] });
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let tr = &res.time["p"];
    let x: Vec<f64> = tr.fields[0].data.iter().map(|v| *v as f64).collect();
    let dt = res.dt;
    // skip the source
    let start = (3.0 * 1.0 / (TAU * 5e9) * 5.0 / dt) as usize;
    let xs = &x[start.min(x.len() / 4)..];
    for (m, n, p) in [(1usize, 0usize, 1usize), (1, 0, 2), (2, 0, 1)] {
        let fa = rref::cavity_frequency(a, b, dd, m, n, p);
        let fm = peak_frequency(xs, dt, fa * 0.97, fa * 1.03);
        // exact resonance of the Yee lattice: sampled sines, discrete Laplacian
        let kg2: f64 = [(m, a, h[0]), (n, b, h[1]), (p, dd, h[2])].iter().map(|&(q, l, hh)| (2.0 / hh * (q as f64 * PI * hh / (2.0 * l)).sin()).powi(2)).sum();
        let fg = (C0 * dt * kg2.sqrt() / 2.0).asin() * 2.0 / dt / TAU;
        rep.check(&format!("TE{m}{n}{p} / closed form ({:.3} GHz)", fa / 1e9), fm / fa, 1.0, 3e-3);
        rep.check(&format!("TE{m}{n}{p} / Yee-lattice resonance"), fm / fg, 1.0, 1e-5);
    }
    Ok(rep)
}

/// Conductor Q of the TE101 mode of a copper cavity (walls of conductivity
/// 5.8e7 S/m, surface impedance) against Pozar's closed form from the
/// surface resistance; the decay rate of the stored energy gives Q.
pub fn rf_copper_cavity_q(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_copper_cavity_q");
    let (a, b, dd) = (22.86e-3, 10.16e-3, 30e-3);
    let (nx, ny, nz) = (24usize, 10usize, 30usize);
    let h = [a / nx as f64, b / ny as f64, dd / nz as f64];
    let sigma = 5.8e7;
    let w = [2.0 * h[0], 2.0 * h[1], 2.0 * h[2]];
    let mut sim = Simulation::new([-w[0], -w[1], -w[2]], [a + w[0], b + w[1], dd + w[2]], MeshSpec::Uniform { dx: h }, Boundaries::all(Boundary::Pec), 45e-9);
    sim.media.push(metal("copper", sigma));
    // a copper block hollowed out by the air-filled cavity painted after it
    sim.structures.push(Structure { name: "block".into(), shape: Shape::Box { min: [-w[0], -w[1], -w[2]], max: [a + w[0], b + w[1], dd + w[2]] }, medium: "copper".into() });
    sim.structures.push(Structure { name: "cavity".into(), shape: Shape::Box { min: [0.0; 3], max: [a, b, dd] }, medium: "vacuum".into() });
    let f101 = rref::cavity_frequency(a, b, dd, 1, 0, 1);
    sim.sources.push(Source::PointDipole { name: "d".into(), position: [a / 2.0, b / 2.0, dd / 2.0], polarization: Component::Ey, signal: TimeSignal::gaussian(f101, 0.5e9), amplitude: 1.0 });
    sim.monitors.push(Monitor::Energy { name: "u".into(), min: [0.0; 3], max: [a, b, dd], interval: 20 });
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let e = &res.energy["u"];
    // linear fit of ln U over the last 60 % of the run (the source is off)
    let n = e.energy.len();
    let i0 = (n as f64 * 0.4) as usize;
    let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in i0..n {
        let (t, y) = (e.times[i], e.energy[i].ln());
        sx += t;
        sy += y;
        sxx += t * t;
        sxy += t * y;
        cnt += 1.0;
    }
    let slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
    let q = TAU * f101 / (-slope);
    let rs = crate::rf::impedance::surface_resistance(sigma, f101);
    let qa = rref::cavity_q_te101(a, b, dd, rs);
    rep.check(&format!("Q(TE101) / Pozar (Q = {qa:.0}, R_s = {:.4} ohm)", rs), q / qa, 1.0, 0.05);
    Ok(rep)
}

/// Copper cylinder cavity, TM010 (radius a = 10 mm, axis off the grid, 10
/// cells per radius; the end walls are the domain's lossless PEC faces, so
/// the loss is the curved wall's): Q against the closed form `a / delta`,
/// from the decay of the mode at a probe (complex amplitude over windows of
/// ten periods, ln |A| fitted over the last three quarters of the run).
/// Staircased surface (`Metal(conductivity)`: a step of the staircase
/// carries its current across the chord) at the default Courant factor, and
/// conformal metal with the surface impedance along its cut surface at
/// Courant factor 0.5.
pub fn rf_cylinder_cavity_q(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_cylinder_cavity_q");
    let ra = 10e-3;
    let h = ra / 10.0;
    let f010 = 2.404825557695773 * C0 / (TAU * ra);
    let c = [0.37 * h, -0.21 * h];
    let xy = h * ((ra + 3.0 * h) / h).ceil();
    let d = 4.0 * h;
    let sigma = 5.8e7;
    for (conformal, courant, label, tol) in [(false, 0.99, "staircase", 0.05), (true, 0.5, "conformal, Courant 0.5", 0.03)] {
        let mut sim = Simulation::new([-xy, -xy, 0.0], [xy, xy, d], MeshSpec::Uniform { dx: [h; 3] }, Boundaries::all(Boundary::Pec), 600.0 / f010);
        sim.courant = courant;
        sim.shutoff = None;
        let cond = Conductor { conductivity: sigma, band: Some([f010 / 1.5, f010 * 1.5]), conformal };
        sim.media.push(Medium { pec: true, conductor: Some(cond), ..Medium::vacuum() }.with_name("copper"));
        sim.structures.push(Structure { name: "block".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "copper".into() });
        sim.structures.push(Structure { name: "cavity".into(), shape: Shape::Cylinder { center: [c[0], c[1], d / 2.0], radius: ra, length: 1.0, axis: 2 }, medium: "vacuum".into() });
        sim.sources.push(Source::PointDipole { name: "d".into(), position: [c[0] + 0.13 * h, c[1] + 0.07 * h, d / 2.0], polarization: Component::Ez, signal: TimeSignal::gaussian(f010, f010 / 20.0), amplitude: 1.0 });
        sim.monitors.push(Monitor::Probe { name: "p".into(), position: [c[0] + 0.31 * ra, c[1] - 0.17 * ra, d / 2.0], components: vec![Component::Ez] });
        let res = run(&sim)?;
        rep.mcells_per_s = res.stats.mcells_per_s;
        let x: Vec<f64> = res.time["p"].fields[0].data.iter().map(|v| *v as f64).collect();
        let dt = res.dt;
        let i0 = x.len() / 4;
        let fr = peak_frequency(&x[i0..], dt, 0.97 * f010, 1.03 * f010);
        // ln |A| over windows of ten periods
        let nw = (10.0 / (fr * dt)).round() as usize;
        let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut s0 = i0;
        while s0 + nw <= x.len() {
            let (mut re, mut im, mut tm) = (0.0, 0.0, 0.0);
            for (k, v) in x[s0..s0 + nw].iter().enumerate() {
                let t = (s0 + k) as f64 * dt;
                let (sn, cs) = (TAU * fr * t).sin_cos();
                re += v * cs;
                im += v * sn;
                tm += t;
            }
            let (t, y) = (tm / nw as f64, (re * re + im * im).sqrt().ln());
            sx += t;
            sy += y;
            sxx += t * t;
            sxy += t * y;
            cnt += 1.0;
            s0 += nw;
        }
        let slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
        let q = TAU * fr / (-2.0 * slope);
        let qa = ra / crate::rf::impedance::skin_depth(sigma, fr);
        rep.check(&format!("Q(TM010) / (a / delta), {label} (a / delta = {qa:.0})"), q / qa, 1.0, tol);
    }
    Ok(rep)
}

/// Coaxial line (a = 1 mm, b = 2.3 mm, air): Z0 of the TEM port mode solved
/// on the grid (8 cells per inner radius, staircased) against the closed
/// form, and V / I of the travelling wave the mode source launches in the
/// FDTD run against that port mode.
pub fn rf_coax_line(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_coax_line");
    let (ra, rb) = (1e-3, 2.3e-3);
    let d = ra / 8.0;
    let r = 3e-3;
    let lx = 40.0 * d;
    let mut bnd = Boundaries::all(Boundary::Pec);
    bnd.x = [pml12(), pml12()];
    let mut sim = Simulation::new([0.0, -r, -r], [lx, r, r], MeshSpec::Uniform { dx: [d; 3] }, bnd, 0.6e-9);
    sim.media.push(metal("outer", 0.0));
    sim.media.push(metal("inner", 0.0));
    let cyl = |rad: f64| Shape::Cylinder { center: [lx / 2.0, 0.0, 0.0], radius: rad, length: 2.0 * lx, axis: 0 };
    sim.structures.push(Structure { name: "outer".into(), shape: cyl(rb + 3.0 * d), medium: "outer".into() });
    sim.structures.push(Structure { name: "air".into(), shape: cyl(rb), medium: "vacuum".into() });
    sim.structures.push(Structure { name: "inner".into(), shape: cyl(ra), medium: "inner".into() });
    let f0 = 10e9;
    let xs = 8.0 * d;
    let tm = crate::rf::tem::tem_mode(&sim, 0, xs, [xs, -r, -r], [xs, r, r], [xs, 0.0, 0.0], f0, crate::rf::tem::Walls::Auto)?;
    let za = rref::coax_z0(ra, rb, 1.0);
    // the staircased circles converge at first order: Richardson extrapolation
    // of the port-mode Z0 at 16 and 32 cells per inner radius
    let z_at = |cells: f64| -> Result<f64> {
        let dd = ra / cells;
        let rr = rb + 6.0 * dd;
        let mut s2 = Simulation::new([0.0, -rr, -rr], [4.0 * dd, rr, rr], MeshSpec::Uniform { dx: [dd; 3] }, Boundaries::all(Boundary::Pec), 1e-12);
        s2.media.push(metal("outer", 0.0));
        s2.media.push(metal("inner", 0.0));
        let c2 = |rad: f64| Shape::Cylinder { center: [2.0 * dd, 0.0, 0.0], radius: rad, length: 8.0 * dd, axis: 0 };
        s2.structures.push(Structure { name: "outer".into(), shape: c2(rb + 3.0 * dd), medium: "outer".into() });
        s2.structures.push(Structure { name: "air".into(), shape: c2(rb), medium: "vacuum".into() });
        s2.structures.push(Structure { name: "inner".into(), shape: c2(ra), medium: "inner".into() });
        Ok(crate::rf::tem::tem_mode(&s2, 0, 2.0 * dd, [0.0, -rr, -rr], [0.0, rr, rr], [0.0, 0.0, 0.0], f0, crate::rf::tem::Walls::Auto)?.z0)
    };
    let (z16, z32) = (z_at(16.0)?, z_at(32.0)?);
    rep.check(&format!("Z0 of the TEM port mode, extrapolated (16, 32 cells per radius) / closed form ({za:.2} ohm)"), (2.0 * z32 - z16) / za, 1.0, 0.01);
    rep.check("n_eff of the TEM port mode (air)", tm.neff, 1.0, 1e-6);
    sim.sources.push(Source::Mode { name: "tem".into(), axis: 0, position: xs, direction: Direction::Plus, min: [xs, -r, -r], max: [xs, r, r], profile: tm.profile.clone(), signal: TimeSignal::gaussian(f0, 4e9), amplitude: 1.0 });
    let xm = 24.0 * d;
    let freqs = vec![7e9, 10e9, 13e9];
    let s = 1.6e-3; // loop half-size, between the conductors
    sim.monitors.push(Monitor::DftField { name: "pl".into(), min: [xm - d / 2.0, -(rb + 3.0 * d), -s - d], max: [xm + d / 2.0, rb + 3.0 * d, s + d], components: vec![Component::Ey, Component::Hy, Component::Hz], freqs: freqs.clone(), apodization: Apodization::default(), stride: 0 });
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let grid = sim.build_grid()?;
    let dft = &res.dft["pl"];
    let (ey, hy, hz) = (dft.field(Component::Ey).unwrap(), dft.field(Component::Hy).unwrap(), dft.field(Component::Hz).unwrap());
    let at = |f: &crate::results::ComplexField, fi: usize, g: [usize; 3]| f.at(fi, g[0] - f.origin[0], g[1] - f.origin[1], g[2] - f.origin[2]);
    let ix = grid.nearest_node(0, xm);
    // (held edges carry no field: integrate from the axis to inside the outer metal)
    let jy0 = grid.nearest_node(1, 0.0);
    let jy1 = grid.nearest_node(1, rb + 2.0 * d);
    let k0 = grid.nearest_node(2, 0.0);
    let (js0, js1) = (grid.nearest_node(1, -s), grid.nearest_node(1, s));
    let (ks0, ks1) = (grid.nearest_node(2, -s), grid.nearest_node(2, s));
    for (fi, f) in freqs.iter().enumerate() {
        // V: -int E_y dy from the inner to the outer conductor along z = 0
        let mut v = Complex64::new(0.0, 0.0);
        for j in jy0..jy1 {
            v -= at(ey, fi, [ix, j, k0]) * grid.cell_size(1, j);
        }
        // I: circulation of H around the inner conductor (H at the E plane: mean of x -+ d/2)
        let hm = |c: &crate::results::ComplexField, j: usize, k: usize| (at(c, fi, [ix - 1, j, k]) + at(c, fi, [ix, j, k])) * 0.5 / ETA0;
        let mut cur = Complex64::new(0.0, 0.0);
        for k in ks0..=ks1 {
            cur += (hm(hz, js1, k) - hm(hz, js0 - 1, k)) * grid.cell_size(2, k);
        }
        for j in js0..=js1 {
            cur -= (hm(hy, j, ks1) - hm(hy, j, ks0 - 1)) * grid.cell_size(1, j);
        }
        let z = -v / cur;
        rep.check(&format!("V / I of the travelling wave / port-mode Z0 @ {:.0} GHz", f / 1e9), z.re / tm.z0, 1.0, 0.005);
        rep.check_abs(&format!("Im(V / I) / Z0 @ {:.0} GHz", f / 1e9), z.im / tm.z0, 0.0, 0.01);
    }
    Ok(rep)
}

/// Microstrip line (the substrate of Sheen et al. 1990: eps_r = 2.2, h =
/// 0.794 mm, w = 2.46 mm, zero-thickness strip): Z0 and eps_eff of the
/// quasi-TEM port mode against Hammerstad and Jensen's closed form.
pub fn rf_microstrip(_run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_microstrip");
    let (eps_r, hs, w): (f64, f64, f64) = (2.2, 0.794e-3, 2.46e-3);
    let (dy, dz) = (w / 24.0, hs / 12.0);
    let (wy, hz) = (12.0 * w, 12.0 * hs);
    let mut bnd = Boundaries::all(Boundary::Pmc);
    bnd.z[0] = Boundary::Pec;
    bnd.x = [Boundary::Periodic, Boundary::Periodic];
    let mut sim = Simulation::new([0.0, -wy / 2.0, 0.0], [4.0 * dy, wy / 2.0, hz], MeshSpec::Uniform { dx: [dy, dy, dz] }, bnd, 1e-12);
    sim.media.push(Medium::from_index(eps_r.sqrt()).with_name("substrate"));
    sim.structures.push(Structure { name: "sub".into(), shape: Shape::Box { min: [-1.0, -1.0, -1.0], max: [1.0, 1.0, hs] }, medium: "substrate".into() });
    sim.metal_sheets.push(MetalSheet { name: "strip".into(), axis: 2, position: hs, min: Some([-1.0, -w / 2.0, hs]), max: Some([1.0, w / 2.0, hs]), polygon: None, conductivity: 0.0, thickness: 0.0, band: None });
    let tm = crate::rf::tem::tem_mode(&sim, 0, 2.0 * dy, [0.0, -wy / 2.0, 0.0], [0.0, wy / 2.0, hz], [0.0, 0.0, hs], 1e9, crate::rf::tem::Walls::Auto)?;
    let (z0, ee) = rref::hammerstad_jensen(w, hs, eps_r);
    rep.check(&format!("Z0 / Hammerstad-Jensen ({z0:.2} ohm)"), tm.z0 / z0, 1.0, 0.02);
    rep.check(&format!("eps_eff / Hammerstad-Jensen ({ee:.4})"), tm.neff * tm.neff / ee, 1.0, 0.01);
    Ok(rep)
}

/// Losses of the quasi-TEM port mode (`rf::tem::tem_mode_lossy`, the
/// perturbation method), conductors of conductivity 5.8e7 S/m and a
/// dielectric with a conductivity:
///
/// * a stripline of infinite width (a sheet midway between two ground walls
///   `h` away, periodic sides, a port box of width `W`): exact on the grid,
///   `Z0 = eta h / (2 W)`, `alpha_c = R_s / (eta h)`, `alpha_d = sigma eta / 2`;
/// * a coaxial line at 32 cells per inner radius against the closed forms
///   (the staircased circles leave a first-order error: -3 % and -0.6 %);
/// * a microstrip whose strip is 1/8 of the substrate thick (32 cells per
///   substrate height): the conductor loss against Pucel, Masse and Hartwig
///   (w/h >= 2, effective width with the strip thickness), the dielectric
///   loss against the exact first-order value `(k0 tan(d) / 2) eps_r
///   (d eps_eff / d eps_r) / sqrt(eps_eff)` from two lossless solves (to
///   first order in the cell: the row of E samples on the substrate's face
///   takes the conductivity of one medium).
pub fn rf_line_loss(_run: Runner) -> Result<CaseReport> {
    use crate::constants::{EPS0, ETA0, MU0};
    use crate::rf::tem::{Walls, tem_mode, tem_mode_lossy};
    let mut rep = CaseReport::new("rf_line_loss");
    let (eps_r, sig_c, f): (f64, f64, f64) = (2.2, 5.8e7, 10e9);
    let tand = 1e-3;
    let sig_d = TAU * f * EPS0 * eps_r * tand;
    let rs = (PI * f * MU0 / sig_c).sqrt();
    let eta = ETA0 / eps_r.sqrt();
    let lossy = |name: &str, eps: f64, sigma: f64| -> Medium {
        let mut m = Medium::from_index(eps.sqrt()).with_name(name);
        m.sigma = [sigma; 3];
        m
    };
    // stripline of infinite width
    {
        let (h, w, d) = (0.5e-3, 2e-3, 0.05e-3);
        let mut bnd = Boundaries::all(Boundary::Pec);
        bnd.x = [Boundary::Periodic, Boundary::Periodic];
        bnd.y = [Boundary::Periodic, Boundary::Periodic];
        let mut sim = Simulation::new([0.0, -w / 2.0, 0.0], [4.0 * d, w / 2.0, 2.0 * h], MeshSpec::Uniform { dx: [d; 3] }, bnd, 1e-12);
        sim.media.push(lossy("diel", eps_r, sig_d));
        sim.structures.push(Structure { name: "diel".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "diel".into() });
        sim.metal_sheets.push(MetalSheet { name: "strip".into(), axis: 2, position: h, min: Some([-1.0, -1.0, h]), max: Some([1.0, 1.0, h]), polygon: None, conductivity: 0.0, thickness: 0.0, band: None });
        // (the port box stops one node before the periodic end, whose samples the solve would take
        // as vacuum: its width is w - d between insulating sides, with a uniform field)
        let wb = w - d;
        let m = tem_mode_lossy(&sim, 0, 2.0 * d, [0.0, -w / 2.0, 0.0], [0.0, w / 2.0 - d, 2.0 * h], [0.0, 0.0, h], f, Walls::Auto, sig_c)?;
        rep.check("stripline Z0 / (eta h / 2W)", m.z0 / (eta * h / (2.0 * wb)), 1.0, 1e-6);
        rep.check("stripline alpha_c / (R_s / (eta h))", m.alpha_conductor / (rs / (eta * h)), 1.0, 1e-6);
        rep.check("stripline alpha_d / (sigma eta / 2)", m.alpha_dielectric / (sig_d * eta / 2.0), 1.0, 1e-4);
        rep.check("stripline alpha (complex constants) / first order", m.alpha / (m.alpha_conductor + m.alpha_dielectric), 1.0, 1e-3);
    }
    // coaxial line
    {
        let (ra, rb): (f64, f64) = (1e-3, 2.3e-3);
        let d = ra / 32.0;
        let r = d * ((rb + 4.0 * d) / d).ceil();
        let mut sim = Simulation::new([0.0, -r, -r], [4.0 * d, r, r], MeshSpec::Uniform { dx: [d; 3] }, Boundaries::all(Boundary::Pec), 1e-12);
        sim.boundaries.x = [Boundary::Periodic, Boundary::Periodic];
        sim.media.push(metal("outer", 0.0));
        sim.media.push(metal("inner", 0.0));
        sim.media.push(lossy("diel", eps_r, sig_d));
        let cyl = |rad: f64| Shape::Cylinder { center: [0.0, 0.0, 0.0], radius: rad, length: 1.0, axis: 0 };
        sim.structures.push(Structure { name: "outer".into(), shape: Shape::Box { min: [-1.0; 3], max: [1.0; 3] }, medium: "outer".into() });
        sim.structures.push(Structure { name: "diel".into(), shape: cyl(rb), medium: "diel".into() });
        sim.structures.push(Structure { name: "inner".into(), shape: cyl(ra), medium: "inner".into() });
        let m = tem_mode_lossy(&sim, 0, 2.0 * d, [0.0, -r, -r], [0.0, r, r], [0.0, 0.0, 0.0], f, Walls::Auto, sig_c)?;
        let ac = rs * (1.0 / ra + 1.0 / rb) / (2.0 * eta * (rb / ra).ln());
        let ad = PI * f * eps_r.sqrt() * tand / C0;
        rep.check("coax alpha_c / closed form (32 cells per inner radius)", m.alpha_conductor / ac, 1.0, 0.05);
        rep.check("coax alpha_d / closed form", m.alpha_dielectric / ad, 1.0, 0.02);
    }
    // microstrip with a thick strip
    {
        let (hs, w): (f64, f64) = (0.794e-3, 2.46e-3);
        let t = hs / 8.0;
        let f = 5e9;
        let sig_d = TAU * f * EPS0 * eps_r * tand;
        let rs = (PI * f * MU0 / sig_c).sqrt();
        let d = hs / 32.0;
        let wy = d * (6e-3 / d).round();
        let hz = 5.0 * hs + d * (2e-3 / d).round();
        let build = |eps: f64, sigma: f64| -> Simulation {
            let mut bnd = Boundaries::all(Boundary::Pmc);
            bnd.z[0] = Boundary::Pec;
            bnd.x = [Boundary::Periodic, Boundary::Periodic];
            let mut sim = Simulation::new([0.0, -wy, 0.0], [4.0 * d, wy, hz], MeshSpec::Uniform { dx: [d; 3] }, bnd, 1e-12);
            sim.media.push(lossy("substrate", eps, sigma));
            sim.media.push(metal("strip", 0.0));
            sim.structures.push(Structure { name: "sub".into(), shape: Shape::Box { min: [-1.0, -1.0, -1.0], max: [1.0, 1.0, hs] }, medium: "substrate".into() });
            sim.structures.push(Structure { name: "strip".into(), shape: Shape::Box { min: [-1.0, -w / 2.0, hs], max: [1.0, w / 2.0, hs + t] }, medium: "strip".into() });
            sim
        };
        let (lo, hi, sp) = ([0.0, -wy, 0.0], [0.0, wy, hz], [0.0, 0.0, hs + t / 2.0]);
        let m = tem_mode_lossy(&build(eps_r, sig_d), 0, 2.0 * d, lo, hi, sp, f, Walls::Auto, sig_c)?;
        let ee = m.neff * m.neff;
        let de = 1e-3;
        let e_at = |e: f64| -> Result<f64> { Ok(tem_mode(&build(e, 0.0), 0, 2.0 * d, lo, hi, sp, f, Walls::Auto)?.neff.powi(2)) };
        let dee = (e_at(eps_r + de)? - e_at(eps_r - de)?) / (2.0 * de);
        let ad = TAU * f / C0 * tand / 2.0 * eps_r * dee / ee.sqrt();
        // (first order in the cell: the row of E samples on the substrate's face takes one medium's conductivity)
        rep.check("microstrip alpha_d / exact first order (d eps_eff / d eps_r)", m.alpha_dielectric / ad, 1.0, 0.01);
        let wp = w + t / PI * (1.0 + (2.0 * hs / t).ln());
        let den = wp / hs + 2.0 / PI * (TAU * std::f64::consts::E * (wp / (2.0 * hs) + 0.94)).ln();
        let num = wp / hs + (wp / (PI * hs)) / (wp / (2.0 * hs) + 0.94);
        let fac = 1.0 + hs / wp + hs / (PI * wp) * ((2.0 * hs / t).ln() - t / hs);
        let pucel = rs / (hs * m.z0) * num * fac / (den * den);
        rep.check("microstrip alpha_c / Pucel-Masse-Hartwig (t = h/8, 32 cells per h)", m.alpha_conductor / pucel, 1.0, 0.05);
    }
    Ok(rep)
}

/// Equivalent radius of a wire made of one line of held E samples on a
/// uniform grid of step `d`: from the capacitance of the wire inside a
/// coaxial shield (the TEM port solve), `a = b exp(-2 pi Z0 / eta0)`.
pub fn wire_equivalent_radius(d: f64) -> Result<f64> {
    let rs = 40.0 * d;
    let r = rs + 4.0 * d;
    let mut sim = Simulation::new([0.0, -r, -r], [4.0 * d, r, r], MeshSpec::Uniform { dx: [d; 3] }, Boundaries::all(Boundary::Pec), 1e-12);
    sim.media.push(metal("shield", 0.0));
    sim.media.push(metal("wire", 0.0));
    let cyl = |rad: f64| Shape::Cylinder { center: [2.0 * d, 0.0, 0.0], radius: rad, length: 8.0 * d, axis: 0 };
    sim.structures.push(Structure { name: "shield".into(), shape: cyl(rs + 3.0 * d), medium: "shield".into() });
    sim.structures.push(Structure { name: "air".into(), shape: cyl(rs), medium: "vacuum".into() });
    sim.structures.push(Structure { name: "wire".into(), shape: Shape::Box { min: [-1.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] }, medium: "wire".into() });
    let tm = crate::rf::tem::tem_mode(&sim, 0, 2.0 * d, [0.0, -r, -r], [0.0, r, r], [0.0, 0.0, 0.0], 1e9, crate::rf::tem::Walls::Auto)?;
    Ok(rs * (-TAU * tm.z0 / ETA0).exp())
}

/// Half-wave dipole of one line of held E samples (step 5 mm, equivalent
/// radius from [`wire_equivalent_radius`]), fed by a 50-ohm lumped port in a
/// one-cell gap: resonance and input resistance against a Hallen
/// method-of-moments solution for the same length and radius, directivity
/// and pattern against the sinusoidal-current dipole, radiated over
/// accepted power (lossless: 1); a monopole on a PEC ground has half the
/// impedance of the dipole of twice its length with the mirrored gap.
pub fn rf_dipole(run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("rf_dipole");
    let d = 5e-3;
    let l = 0.15; // conductor span, gap included
    let aeq = wire_equivalent_radius(d)?;
    let f0 = 0.95e9;
    let freqs: Vec<f64> = (0..21).map(|i| 0.8e9 + 0.015e9 * i as f64).collect();
    let sig = TimeSignal::gaussian(f0, 0.6e9);
    let build = |gap_cells: usize, mono: bool| -> Simulation {
        let zlo = if mono { 0.0 } else { -0.2 };
        let mut bnd = Boundaries::all(pml12());
        if mono {
            bnd.z[0] = Boundary::Pec;
        }
        let mut sim = Simulation::new([-0.15, -0.15, zlo], [0.15, 0.15, 0.2], MeshSpec::Uniform { dx: [d; 3] }, bnd, 25e-9);
        sim.media.push(metal("wire", 0.0));
        let g = gap_cells as f64 * d;
        let (z1, z2) = if mono { (0.0, g / 2.0) } else { (-g / 2.0, g / 2.0) };
        if !mono {
            sim.structures.push(Structure { name: "lower".into(), shape: Shape::Box { min: [0.0, 0.0, -l / 2.0], max: [0.0, 0.0, z1] }, medium: "wire".into() });
        }
        sim.structures.push(Structure { name: "upper".into(), shape: Shape::Box { min: [0.0, 0.0, z2], max: [0.0, 0.0, l / 2.0] }, medium: "wire".into() });
        sim.lumped_ports.push(LumpedPort { name: "feed".into(), min: [0.0, 0.0, z1], max: [0.0, 0.0, z2], axis: 2, direction: Direction::Plus, resistance: 50.0, excite: true, signal: Some(sig.clone()), amplitude: 1.0, freqs: freqs.clone() });
        sim
    };
    let mut sim = build(2, false);
    let thetas: Vec<f64> = (1..=9).map(|i| i as f64 * PI / 18.0).collect();
    sim.monitors.push(Monitor::FarField { name: "ff".into(), min: [-0.12, -0.12, -0.17], max: [0.12, 0.12, 0.17], freqs: freqs.clone(), theta: thetas.clone(), phi: vec![0.0], n_medium: 1.0, apodization: Apodization::default() });
    let res = run(&sim)?;
    rep.mcells_per_s = res.stats.mcells_per_s;
    let port = &res.ports["feed"];
    // resonance: X = 0 by linear interpolation
    let zs: Vec<Complex64> = (0..freqs.len()).map(|i| port.z(i)).collect();
    let cross = |xs: &dyn Fn(usize) -> f64| -> Option<(f64, usize, f64)> {
        (0..freqs.len() - 1).find(|&i| xs(i).signum() != xs(i + 1).signum()).map(|i| {
            let t = xs(i) / (xs(i) - xs(i + 1));
            (freqs[i] + t * (freqs[i + 1] - freqs[i]), i, t)
        })
    };
    // lightsim's phasors are exp(-i w t): the engineering reactance is -Im Z
    let Some((fr, ir, tr)) = cross(&|i| -zs[i].im) else { anyhow::bail!("no resonance of the dipole in the band") };
    let rr = zs[ir].re + tr * (zs[ir + 1].re - zs[ir].re);
    // the method of moments with the same conductor span (the gap is a delta gap)
    // (segments of about twice the radius: the reduced kernel needs segments
    // longer than the radius; resonance and resonant resistance then move by
    // less than 1 % between 15 and 37 segments per arm)
    let nseg = ((l / 2.0) / (2.0 * aeq)).round().clamp(10.0, 200.0) as usize;
    let zm: Vec<Complex64> = freqs.iter().map(|f| rref::dipole_hallen(l, aeq, *f, nseg)).collect();
    let Some((fm, im, tm)) = cross(&|i| zm[i].im) else { anyhow::bail!("no resonance of the reference in the band") };
    let rm = zm[im].re + tm * (zm[im + 1].re - zm[im].re);
    // the held line ends on the tip nodes; the FDTD wire is electrically
    // longer by about one cell at this step (end effect, first order in the
    // step: see benchmarks/rf)
    rep.check(&format!("resonance / Hallen MoM ({:.4} GHz, a = {:.3} mm)", fm / 1e9, aeq * 1e3), fr / fm, 1.0, 0.04);
    rep.check(&format!("R at resonance / Hallen MoM ({rm:.1} ohm)"), rr / rm, 1.0, 0.05);
    // the incident wave of the port: a = V_s / (2 sqrt R) with V_s the source spectrum
    let ss = &res.source_spectra["port:feed"];
    for fi in [ir, ir + 1] {
        let k = ss.0.iter().position(|x| (x - freqs[fi]).abs() < 1e-6 * freqs[fi]).unwrap();
        let vs = Complex64::new(ss.1[k], ss.2[k]).norm();
        rep.check(&format!("|a| / (|V_s| / 2 sqrt R) @ {:.3} GHz", freqs[fi] / 1e9), port.a(fi).norm() / (vs / (2.0 * 50f64.sqrt())), 1.0, 0.02);
    }
    // far field at the resonance (nearest frequency) against the method of
    // moments' current at its own resonance
    let kf = if tr < 0.5 { ir } else { ir + 1 };
    let ant = &res.antenna["ff"];
    let nt = thetas.len();
    let (_, curm) = rref::dipole_hallen_currents(l, aeq, fm, nseg);
    let (dref, pref) = rref::wire_pattern(&curm, l / 2.0 / nseg as f64, TAU * fm / C0, &thetas);
    let dmax = (0..nt).map(|t| ant.directivity[kf * nt + t]).fold(0.0, f64::max);
    rep.check(&format!("directivity / MoM current ({dref:.3})"), dmax / dref, 1.0, 0.01);
    rep.check("radiated / accepted power (lossless)", ant.radiation_efficiency[kf], 1.0, 0.01);
    // over the whole band, where the port's reactance is large: sensitive to
    // the relative timing of the voltage and the current
    let worst = ant.radiation_efficiency.iter().map(|e| (e - 1.0).abs()).fold(0.0, f64::max);
    rep.check_abs("max |radiated / accepted - 1| over 0.80 to 1.10 GHz", worst, 0.0, 0.005);
    let d90 = ant.directivity[kf * nt + nt - 1];
    for &ti in &[2usize, 5] {
        rep.check(&format!("pattern U({:.0} deg) / U(90 deg) / MoM current", thetas[ti].to_degrees()), ant.directivity[kf * nt + ti] / d90 / pref[ti], 1.0, 0.02);
    }
    // monopole on a PEC ground plane
    let mono = run(&build(2, true))?;
    let pm = &mono.ports["feed"];
    for &fi in &[ir, ir + 1] {
        let ratio = pm.z(fi) / (zs[fi] * 0.5);
        rep.check(&format!("|Z_monopole / (Z_dipole / 2)| @ {:.3} GHz", freqs[fi] / 1e9), ratio.norm(), 1.0, 0.01);
    }
    Ok(rep)
}

