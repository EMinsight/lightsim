//! Port modes of transmission lines with conductors and of rectangular
//! metal waveguides, as [`ModeProfile`]s for the mode source and the mode
//! monitor.
//!
//! **TEM and quasi-TEM lines** (coaxial, microstrip, stripline, coplanar).
//! The transverse fields of a TEM mode are static: `E_t = -grad phi` with
//! `div(eps grad phi) = 0` between the conductors. The potential is solved on
//! the nodes of the port plane of the simulation's own grid, with the
//! conductors as the compiled plan has them (every tangential E sample the
//! plan holds at zero ties its two end nodes to one conductor) and the
//! sub-pixel-smoothed permittivity of the plan's E samples: a finite-volume
//! Laplacian whose fluxes are the plane's Yee E samples, solved by conjugate
//! gradients. The signal conductor is held at 1 V, all others at 0.
//!
//! * capacitance per metre `C = eps0 sum eps_e E_e^2 A_e` (stored energy at
//!   1 V), and `C_0` the same with every dielectric replaced by vacuum;
//! * `n_eff = sqrt(C / C_0)`, `Z0 = 1 / (c sqrt(C C_0))`, `L = 1 / (c^2 C_0)`;
//! * `E_t` from the solve with the dielectrics, `H_t = (n_eff / eta0) n x E0_t`
//!   with `E0_t` the vacuum solve (the magnetic field of a quasi-TEM line
//!   does not see the dielectric), so that `V / I = Z0` and the power is
//!   `V I / 2`: the power-voltage, power-current and voltage-current
//!   impedances coincide for these fields. The profile is scaled to unit
//!   power; its voltage is `v_per_amplitude`.
//!
//! **Losses** (first order in the loss, the perturbation method), giving the
//! complex propagation constant and impedance of the line:
//!
//! * dielectric: the conductance per metre `G = sum sigma_e E_e^2 A_e` with
//!   the conductivity of each E sample of the plan (a loss tangent is
//!   `sigma = w eps0 eps_r tan(delta)`) and the field of the solve with the
//!   dielectrics;
//! * conductor (given a conductivity, [`tem_mode_lossy`]): the surface
//!   resistance `R_s = sqrt(w mu0 / (2 sigma))` times the integral of the
//!   squared surface current over every conductor surface, the grounded
//!   walls included. The surface current of the quasi-TEM wave is the
//!   phase velocity times the surface charge of the vacuum solve, so
//!   `R = R_s sum_f q_f^2 / l_f / Q_0^2`: `q_f` the flux of the vacuum field
//!   through each dual face where an edge leaves a conductor (the face's
//!   charge), `l_f` its length, `Q_0` the charge of the signal conductor at
//!   1 V. The surface impedance `(1 - i) R_s` also adds `R / w` to the
//!   inductance per metre (internal inductance).
//!
//! Then `Z' = R (1 - i) - i w L`, `Y' = G - i w C` (lightsim's `exp(-i w t)`),
//! the propagation constant `beta + i alpha = i sqrt(Z' Y')` and the impedance
//! `sqrt(Z' / Y')`; `alpha_conductor = R / (2 Z0)` and
//! `alpha_dielectric = G Z0 / 2` are the separate first-order attenuations.
//! The conductor loss needs conductors that are resolved by the grid: the
//! charge at the edge of a zero-thickness strip grows without bound as the
//! cells shrink (the field of an infinitely thin edge), so the loss of a
//! sheet edge depends on the cell there (it grows like `log(1 / h)`); give a
//! strip whose loss matters a thickness of a few cells.
//!
//! The quasi-static mode is exact for TEM lines (homogeneous dielectric) and
//! the low-frequency limit of quasi-TEM lines; the dispersion of microstrip
//! and coplanar lines at higher frequency appears in the FDTD run itself (the
//! mode monitor then sees a slightly mismatched profile).
//!
//! **Rectangular waveguides.** The TE_mn mode of a hollow metal guide whose
//! walls are the faces of the port box, with the cutoff of the grid
//! (`k_c^2 = sum (2 / d sin(m pi d / (2 a)))^2` on a uniform grid, where the
//! sampled sine is the exact eigenvector of the discrete Laplacian).

use crate::constants::{C0, EPS0, ETA0, MU0, PI, TAU};
use crate::plan::{CompileOptions, compile};
use crate::sources::ModeProfile;
use crate::spec::{Boundary, Simulation};
use anyhow::{Result, bail};
use serde::Serialize;

/// Boundary of the potential on the faces of the port box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Walls {
    /// Faces on a PEC domain wall are ground, the others insulating.
    Auto,
    /// All faces ground (a shielded line).
    Ground,
    /// All faces insulating (zero normal field).
    Open,
}

impl Walls {
    pub fn parse(s: &str) -> Option<Walls> {
        match s {
            "auto" => Some(Walls::Auto),
            "ground" => Some(Walls::Ground),
            "open" => Some(Walls::Open),
            _ => None,
        }
    }
}

/// A port mode with its line parameters.
#[derive(Clone, Debug, Serialize)]
pub struct PortMode {
    pub profile: ModeProfile,
    /// Characteristic impedance (ohms).
    pub z0: f64,
    pub neff: f64,
    /// TEM: capacitance per metre with and without the dielectrics (F/m),
    /// inductance per metre (H/m).
    pub capacitance: f64,
    pub capacitance_vacuum: f64,
    pub inductance: f64,
    /// Port voltage of the unit-power profile (V).
    pub v_per_amplitude: f64,
    /// Number of conductors found on the plane (the walls not counted).
    pub conductors: usize,
    /// Waveguide: cutoff frequency (Hz) of the continuous guide and of the
    /// grid; wave impedance of the mode (ohms).
    pub cutoff: f64,
    pub cutoff_grid: f64,
    pub z_te: f64,
    /// TEM losses (see the module documentation): conductivity of the
    /// conductors (S/m, 0 = perfect), resistance and conductance per metre
    /// (ohm/m, S/m), attenuation of the conductors and of the dielectrics
    /// (first order, Np/m), and from the complex line constants: the
    /// attenuation `alpha` (Np/m), the phase constant `beta` (rad/m) and the
    /// complex characteristic impedance `[re, im]` (lightsim's convention,
    /// `exp(-i w t)`: the imaginary part of the engineering one with its sign
    /// changed).
    pub conductivity: f64,
    pub resistance: f64,
    pub conductance: f64,
    pub alpha_conductor: f64,
    pub alpha_dielectric: f64,
    pub alpha: f64,
    pub beta: f64,
    pub z0_complex: [f64; 2],
}

/// The port plane: nodes, permittivity and conductor ties of the edges.
struct PlaneGrid {
    u: usize,
    v: usize,
    /// handedness of (u, v, axis): +1 right-handed
    sg: f64,
    un: Vec<f64>,
    vn: Vec<f64>,
    /// per E_u edge (iu < du, iv <= dv) and E_v edge (iu <= du, iv < dv):
    /// relative permittivity, 0 for a conductor edge
    eps_u: Vec<f64>,
    eps_v: Vec<f64>,
    /// per E_u / E_v edge: conductivity (S/m) of the medium, 0 if lossless
    sig_u: Vec<f64>,
    sig_v: Vec<f64>,
    /// per node: the E sample along the normal there is held (a conductor node)
    node_held: Vec<bool>,
    h_offset: f64,
    /// box faces on a PEC domain wall: [u lo, u hi, v lo, v hi]
    pec_face: [bool; 4],
}

impl PlaneGrid {
    fn du(&self) -> usize {
        self.un.len() - 1
    }
    fn dv(&self) -> usize {
        self.vn.len() - 1
    }
    fn node(&self, iu: usize, iv: usize) -> usize {
        iu * (self.dv() + 1) + iv
    }
    fn dual(nodes: &[f64], i: usize) -> f64 {
        let n = nodes.len() - 1;
        let lo = if i == 0 { nodes[0] } else { 0.5 * (nodes[i - 1] + nodes[i]) };
        let hi = if i >= n { nodes[n] } else { 0.5 * (nodes[i] + nodes[i + 1]) };
        hi - lo
    }

    fn new(sim: &Simulation, axis: usize, position: f64, min: [f64; 3], max: [f64; 3], freq: f64) -> Result<PlaneGrid> {
        let sim = &*sim.canonical();
        let grid = sim.build_grid()?;
        let n = grid.n();
        let p = grid.nearest_node(axis, position).max(1);
        let (lo, hi) = crate::plan::transverse_box(&grid, axis, Some(&min), Some(&max));
        let (u, v) = crate::geometry::plane_axes(axis);
        let du = (hi[u] - lo[u]).max(1);
        let dv = (hi[v] - lo[v]).max(1);
        // the plan of the slab that holds the plane, without sources and monitors
        let mut bare = sim.clone();
        bare.sources.clear();
        bare.monitors.clear();
        bare.lumped_ports.clear();
        // the mode of perfect conductors: a metal with a conductivity carries its surface
        // impedance on its surface samples instead of holding them, which would move its
        // surface a cell inward on the port plane (its loss is the perturbation's)
        for m in bare.media.iter_mut() {
            if let Some(c) = m.conductor.as_mut() {
                c.conductivity = 0.0;
            }
        }
        for ms in bare.metal_sheets.iter_mut() {
            ms.conductivity = 0.0;
        }
        let (x0, nxl) = if axis == 0 { (p, 1) } else { (lo[0], (hi[0] - lo[0] + 1).min(n[0] - lo[0])) };
        // (lossy dielectrics are smoothed with their loss tangent at the mode's frequency)
        let raster = |w: f64| crate::raster::RasterOptions { loss_omega: Some(w), ..Default::default() };
        let opts = CompileOptions { slab: Some((x0, nxl)), nsteps: Some(1), raster: raster(TAU * freq), ..Default::default() };
        let plan = compile(&bare, &opts)?;
        let cdt = C0 * plan.dt;
        // Conductive media: their single-precision ca = (1 - f) / (1 + f) cannot hold a small
        // f = sigma dt / (2 eps0 eps) (a loss tangent of 1e-3 gives f ~ 1e-6), so the
        // conductivities are read from a second plan with every conductivity scaled up by k
        // (f of the largest about 1e-2), where they are exact to single precision.
        let sig_max = bare.media.iter().filter(|m| !m.pec).flat_map(|m| m.sigma).fold(0.0, f64::max);
        let lossy = if sig_max > 0.0 {
            let k = 2e-2 * EPS0 / (sig_max * plan.dt);
            let mut scaled = bare.clone();
            for m in scaled.media.iter_mut() {
                if !m.pec {
                    m.sigma = m.sigma.map(|x| x * k);
                }
            }
            // (the same loss tangents: the frequency scaled with the conductivities)
            let opts_k = CompileOptions { raster: raster(TAU * freq * k), ..opts.clone() };
            Some((compile(&scaled, &opts_k)?, k))
        } else {
            None
        };
        let (ny, nz) = (n[1], n[2]);
        // (relative permittivity, conductivity in S/m) of an E sample; permittivity 0 for a conductor
        let coef_at = |c: usize, g: [usize; 3]| -> (f64, f64) {
            let bd = &bare.boundaries;
            // Samples the plan does not hold take the coefficients of their image
            // inside the domain: on a high face (index n along an axis across
            // it) the sample at index 0 when the face is periodic, else the one
            // at n - 1 (a PMC face mirrors it, the medium goes on into an
            // absorbing face; a PEC face is grounded anyway); the normal sample
            // that a high PMC face holds at zero, the one below it.
            // (LIGHTSIM_RF_BREAK=tem_high_faces: vacuum, as before)
            let mut g = g;
            if !crate::rf::broken("tem_high_faces") {
                for q in (0..3).filter(|&q| q != c) {
                    if g[q] == n[q] && n[q] > 0 {
                        g[q] = if bd.axis(q)[1].is_periodic() { 0 } else { n[q] - 1 };
                    }
                }
                if n[c] >= 2 && g[c] + 1 == n[c] && bd.axis(c)[1] == Boundary::Pmc {
                    g[c] -= 1;
                }
            }
            if g[0] < x0 || g[0] >= x0 + nxl || g[1] >= n[1] || g[2] >= n[2] {
                return (1.0, 0.0);
            }
            // samples held by the wall conditions of PMC and absorbing faces are
            // not conductors (those of PEC faces are: ground)
            if g[c] + 1 == n[c] && bd.axis(c)[1] == Boundary::Pmc {
                return (1.0, 0.0);
            }
            if (0..3).any(|q| q != c && g[q] == 0 && matches!(bd.axis(q)[0], Boundary::Pml { .. } | Boundary::Absorber { .. })) {
                return (1.0, 0.0);
            }
            let s = ((g[0] - x0 + 1) * ny + g[1]) * nz + g[2];
            let cb = plan.cb[c][s] as f64;
            if cb == 0.0 {
                return (0.0, 0.0);
            }
            // a conductive medium: ca = (1 - f) / (1 + f), cb = c dt / (eps (1 + f)), f = sigma dt / (2 eps0 eps)
            let Some((pl, k)) = lossy.as_ref() else { return (cdt / cb, 0.0) };
            let ca = pl.ca.as_ref().map_or(1.0, |a| a[c][s] as f64);
            if ca == 1.0 {
                return (cdt / cb, 0.0);
            }
            let cb2 = pl.cb[c][s] as f64;
            let eps = C0 * pl.dt * (1.0 + ca) / (2.0 * cb2);
            let f = (1.0 - ca) / (1.0 + ca);
            (eps, 2.0 * EPS0 * eps * f / pl.dt / k)
        };
        let eps_at = |c: usize, g: [usize; 3]| -> f64 { coef_at(c, g).0 };
        let gi = |iu: usize, iv: usize| -> [usize; 3] {
            let mut g = [0usize; 3];
            g[axis] = p;
            g[u] = lo[u] + iu;
            g[v] = lo[v] + iv;
            g
        };
        let mut eps_u = vec![1.0; du * (dv + 1)];
        let mut eps_v = vec![1.0; (du + 1) * dv];
        let mut sig_u = vec![0.0; du * (dv + 1)];
        let mut sig_v = vec![0.0; (du + 1) * dv];
        for iu in 0..du {
            for iv in 0..=dv {
                (eps_u[iu * (dv + 1) + iv], sig_u[iu * (dv + 1) + iv]) = coef_at(u, gi(iu, iv));
            }
        }
        for iu in 0..=du {
            for iv in 0..dv {
                (eps_v[iu * dv + iv], sig_v[iu * dv + iv]) = coef_at(v, gi(iu, iv));
            }
        }
        let mut node_held = vec![false; (du + 1) * (dv + 1)];
        for iu in 0..=du {
            for iv in 0..=dv {
                let g = gi(iu, iv);
                if g[u] < n[u] && g[v] < n[v] {
                    node_held[iu * (dv + 1) + iv] = eps_at(axis, g) == 0.0;
                }
            }
        }
        let un = (0..=du).map(|t| grid.edges(u)[(lo[u] + t).min(n[u])]).collect();
        let vn = (0..=dv).map(|t| grid.edges(v)[(lo[v] + t).min(n[v])]).collect();
        let b = &sim.boundaries;
        let pec_face = [
            lo[u] == 0 && b.axis(u)[0] == Boundary::Pec,
            lo[u] + du >= n[u] && b.axis(u)[1] == Boundary::Pec,
            lo[v] == 0 && b.axis(v)[0] == Boundary::Pec,
            lo[v] + dv >= n[v] && b.axis(v)[1] == Boundary::Pec,
        ];
        let sg = if axis == 1 { -1.0 } else { 1.0 };
        Ok(PlaneGrid { u, v, sg, un, vn, eps_u, eps_v, sig_u, sig_v, node_held, h_offset: grid.node(axis, p) - grid.center(axis, p - 1), pec_face })
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Solve `div(eps grad phi) = 0` on the plane with `fixed[node] = Some(value)`.
/// Returns phi. `vacuum`: every free edge has eps = 1.
fn laplace(pg: &PlaneGrid, fixed: &[Option<f64>], vacuum: bool) -> Result<Vec<f64>> {
    let (du, dv) = (pg.du(), pg.dv());
    let nn = (du + 1) * (dv + 1);
    // edge list: (a, b, weight)
    let mut edges: Vec<(usize, usize, f64)> = vec![];
    for iu in 0..du {
        for iv in 0..=dv {
            let e = pg.eps_u[iu * (dv + 1) + iv];
            if e == 0.0 {
                continue;
            }
            let w = if vacuum { 1.0 } else { e } * PlaneGrid::dual(&pg.vn, iv) / (pg.un[iu + 1] - pg.un[iu]);
            edges.push((pg.node(iu, iv), pg.node(iu + 1, iv), w));
        }
    }
    for iu in 0..=du {
        for iv in 0..dv {
            let e = pg.eps_v[iu * dv + iv];
            if e == 0.0 {
                continue;
            }
            let w = if vacuum { 1.0 } else { e } * PlaneGrid::dual(&pg.un, iu) / (pg.vn[iv + 1] - pg.vn[iv]);
            edges.push((pg.node(iu, iv), pg.node(iu, iv + 1), w));
        }
    }
    let mut phi: Vec<f64> = (0..nn).map(|i| fixed[i].unwrap_or(0.0)).collect();
    let free: Vec<bool> = fixed.iter().map(|f| f.is_none()).collect();
    let mut diag = vec![0.0; nn];
    for &(a, b, w) in &edges {
        diag[a] += w;
        diag[b] += w;
    }
    // A x on the free nodes (fixed nodes contribute to the right-hand side)
    let apply = |x: &[f64], y: &mut [f64]| {
        y.iter_mut().for_each(|v| *v = 0.0);
        for &(a, b, w) in &edges {
            let d = w * (x[a] - x[b]);
            y[a] += d;
            y[b] -= d;
        }
    };
    // r = -A phi_fixed on free nodes
    let mut r = vec![0.0; nn];
    apply(&phi, &mut r);
    for i in 0..nn {
        r[i] = if free[i] && diag[i] > 0.0 { -r[i] } else { 0.0 };
    }
    let precond = |r: &[f64], z: &mut [f64]| {
        for i in 0..nn {
            z[i] = if free[i] && diag[i] > 0.0 { r[i] / diag[i] } else { 0.0 };
        }
    };
    let mut z = vec![0.0; nn];
    precond(&r, &mut z);
    let mut pdir = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let r0 = r.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    let mut ap = vec![0.0; nn];
    let mut x = vec![0.0; nn];
    let maxit = 20 * nn + 1000;
    let mut it = 0;
    loop {
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rn <= 1e-11 * r0 || it >= maxit {
            break;
        }
        apply(&pdir, &mut ap);
        for i in 0..nn {
            if !(free[i] && diag[i] > 0.0) {
                ap[i] = 0.0;
            }
        }
        let pap: f64 = pdir.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..nn {
            x[i] += alpha * pdir[i];
            r[i] -= alpha * ap[i];
        }
        precond(&r, &mut z);
        let rz2: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        let beta = rz2 / rz;
        rz = rz2;
        for i in 0..nn {
            pdir[i] = z[i] + beta * pdir[i];
        }
        it += 1;
    }
    if it >= maxit {
        bail!("TEM port: the potential solve did not converge");
    }
    for i in 0..nn {
        if free[i] {
            phi[i] += x[i];
        }
    }
    Ok(phi)
}

/// Stored-energy capacitance `eps0 sum w_e (dphi)^2` of a potential.
fn capacitance(pg: &PlaneGrid, phi: &[f64], vacuum: bool) -> f64 {
    let (du, dv) = (pg.du(), pg.dv());
    let mut c = 0.0;
    for iu in 0..du {
        for iv in 0..=dv {
            let e = pg.eps_u[iu * (dv + 1) + iv];
            if e == 0.0 {
                continue;
            }
            let w = if vacuum { 1.0 } else { e } * PlaneGrid::dual(&pg.vn, iv) / (pg.un[iu + 1] - pg.un[iu]);
            let d = phi[pg.node(iu + 1, iv)] - phi[pg.node(iu, iv)];
            c += w * d * d;
        }
    }
    for iu in 0..=du {
        for iv in 0..dv {
            let e = pg.eps_v[iu * dv + iv];
            if e == 0.0 {
                continue;
            }
            let w = if vacuum { 1.0 } else { e } * PlaneGrid::dual(&pg.un, iu) / (pg.vn[iv + 1] - pg.vn[iv]);
            let d = phi[pg.node(iu, iv + 1)] - phi[pg.node(iu, iv)];
            c += w * d * d;
        }
    }
    EPS0 * c
}

/// Dielectric conductance per metre `sum sigma_e w_e (d phi)^2` (S/m) of a potential at 1 V.
fn conductance(pg: &PlaneGrid, phi: &[f64]) -> f64 {
    let (du, dv) = (pg.du(), pg.dv());
    let mut g = 0.0;
    for iu in 0..du {
        for iv in 0..=dv {
            let o = iu * (dv + 1) + iv;
            if pg.eps_u[o] == 0.0 || pg.sig_u[o] == 0.0 {
                continue;
            }
            let w = PlaneGrid::dual(&pg.vn, iv) / (pg.un[iu + 1] - pg.un[iu]);
            let d = phi[pg.node(iu + 1, iv)] - phi[pg.node(iu, iv)];
            g += pg.sig_u[o] * w * d * d;
        }
    }
    for iu in 0..=du {
        for iv in 0..dv {
            let o = iu * dv + iv;
            if pg.eps_v[o] == 0.0 || pg.sig_v[o] == 0.0 {
                continue;
            }
            let w = PlaneGrid::dual(&pg.un, iu) / (pg.vn[iv + 1] - pg.vn[iv]);
            let d = phi[pg.node(iu, iv + 1)] - phi[pg.node(iu, iv)];
            g += pg.sig_v[o] * w * d * d;
        }
    }
    g
}

/// `integral rho^2 dl` over the conductor surfaces for the vacuum potential
/// (charges in units of eps0, per metre). Every free edge with an end node on
/// a conductor (a fixed node) carries the flux `q = w d phi` through its dual
/// face of length `l`: the charge of that piece of the conductor's surface.
/// A face alone contributes `q^2 / l`. A conductor node with faces towards
/// exactly one `u` side and one `v` side is a step of a staircased surface
/// whose true piece is the chord across the step: its charge `q_u + q_v` lies
/// on the length `sqrt(l_u^2 + l_v^2)` (summing `q^2 / l` over the two faces
/// instead would put the charge on the longer staircase path and miss up to
/// 30 % of the loss of a slanted surface). Faces on opposite sides of a node
/// (the two faces of a sheet) stay separate.
fn surface_charge_square(pg: &PlaneGrid, phi0: &[f64], fixed: &[Option<f64>]) -> f64 {
    let (du, dv) = (pg.du(), pg.dv());
    let nn = (du + 1) * (dv + 1);
    // per node and side (+u, -u, +v, -v): outward flux and face length
    let mut q = vec![[0.0f64; 4]; nn];
    let mut l = vec![[0.0f64; 4]; nn];
    let mut add = |a: usize, b: usize, w: f64, face: f64, side_a: usize| {
        // two nodes held at one potential: no field between them, no surface
        if fixed[a].is_some() && fixed[a] == fixed[b] {
            return;
        }
        let d = w * (phi0[a] - phi0[b]);
        if fixed[a].is_some() {
            q[a][side_a] += d;
            l[a][side_a] += face;
        }
        if fixed[b].is_some() {
            q[b][side_a ^ 1] -= d;
            l[b][side_a ^ 1] += face;
        }
    };
    for iu in 0..du {
        for iv in 0..=dv {
            if pg.eps_u[iu * (dv + 1) + iv] == 0.0 {
                continue;
            }
            let face = PlaneGrid::dual(&pg.vn, iv);
            add(pg.node(iu, iv), pg.node(iu + 1, iv), face / (pg.un[iu + 1] - pg.un[iu]), face, 0);
        }
    }
    for iu in 0..=du {
        for iv in 0..dv {
            if pg.eps_v[iu * dv + iv] == 0.0 {
                continue;
            }
            let face = PlaneGrid::dual(&pg.un, iu);
            add(pg.node(iu, iv), pg.node(iu, iv + 1), face / (pg.vn[iv + 1] - pg.vn[iv]), face, 2);
        }
    }
    let mut s = 0.0;
    for i in 0..nn {
        let has = |k: usize| l[i][k] > 0.0;
        let us: Vec<usize> = (0..2).filter(|&k| has(k)).collect();
        let vs: Vec<usize> = (2..4).filter(|&k| has(k)).collect();
        if us.len() == 1 && vs.len() == 1 {
            let (a, b) = (us[0], vs[0]);
            let qq = q[i][a] + q[i][b];
            s += qq * qq / (l[i][a] * l[i][a] + l[i][b] * l[i][b]).sqrt();
        } else {
            for k in 0..4 {
                if has(k) {
                    s += q[i][k] * q[i][k] / l[i][k];
                }
            }
        }
    }
    s
}

/// Quasi-static mode of a line with conductors on the plane normal to `axis`
/// at `position`, over the box `[min, max]` (see the module documentation).
/// Perfect conductors; the dielectric loss of conductive media is included.
pub fn tem_mode(sim: &Simulation, axis: usize, position: f64, min: [f64; 3], max: [f64; 3], signal_point: [f64; 3], freq: f64, walls: Walls) -> Result<PortMode> {
    tem_mode_lossy(sim, axis, position, min, max, signal_point, freq, walls, 0.0)
}

/// [`tem_mode`] with conductors (and grounded walls) of conductivity
/// `conductivity` (S/m; 0 = perfect): their loss by the perturbation method
/// of the module documentation.
#[allow(clippy::too_many_arguments)]
pub fn tem_mode_lossy(sim: &Simulation, axis: usize, position: f64, min: [f64; 3], max: [f64; 3], signal_point: [f64; 3], freq: f64, walls: Walls, conductivity: f64) -> Result<PortMode> {
    if !(conductivity >= 0.0) {
        bail!("TEM port: the conductivity must be zero (perfect) or positive");
    }
    let pg = PlaneGrid::new(sim, axis, position, min, max, freq)?;
    let (du, dv) = (pg.du(), pg.dv());
    let nn = (du + 1) * (dv + 1);
    // conductors: union of the end nodes of every held edge
    let mut parent: Vec<usize> = (0..nn).collect();
    // a node whose E sample along the line is held is a conductor node
    let mut on_cond = pg.node_held.clone();
    for iu in 0..du {
        for iv in 0..=dv {
            if pg.eps_u[iu * (dv + 1) + iv] == 0.0 {
                let (a, b) = (pg.node(iu, iv), pg.node(iu + 1, iv));
                on_cond[a] = true;
                on_cond[b] = true;
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
    }
    for iu in 0..=du {
        for iv in 0..dv {
            if pg.eps_v[iu * dv + iv] == 0.0 {
                let (a, b) = (pg.node(iu, iv), pg.node(iu, iv + 1));
                on_cond[a] = true;
                on_cond[b] = true;
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
    }
    // signal conductor: the conductor node nearest to the signal point
    let su = signal_point[pg.u];
    let sv = signal_point[pg.v];
    let mut best = None;
    let mut bd = f64::INFINITY;
    for iu in 0..=du {
        for iv in 0..=dv {
            let i = pg.node(iu, iv);
            if !on_cond[i] {
                continue;
            }
            let d = (pg.un[iu] - su).powi(2) + (pg.vn[iv] - sv).powi(2);
            if d < bd {
                bd = d;
                best = Some(i);
            }
        }
    }
    let Some(sig_node) = best else { bail!("TEM port: no conductor on the port plane") };
    let sig_root = find(&mut parent, sig_node);
    let mut roots = std::collections::BTreeSet::new();
    let mut fixed: Vec<Option<f64>> = vec![None; nn];
    for i in 0..nn {
        if on_cond[i] {
            let r = find(&mut parent, i);
            roots.insert(r);
            fixed[i] = Some(if r == sig_root { 1.0 } else { 0.0 });
        }
    }
    // walls
    let ground_face = |f: usize| match walls {
        Walls::Ground => true,
        Walls::Open => false,
        Walls::Auto => pg.pec_face[f],
    };
    let mut has_ground = roots.len() > 1;
    for iu in 0..=du {
        for iv in 0..=dv {
            let f = [iu == 0, iu == du, iv == 0, iv == dv];
            if (0..4).any(|q| f[q] && ground_face(q)) {
                let i = pg.node(iu, iv);
                if fixed[i] == Some(1.0) {
                    bail!("TEM port: the signal conductor touches a grounded face of the port box");
                }
                fixed[i] = Some(0.0);
                has_ground = true;
            }
        }
    }
    if !has_ground {
        bail!("TEM port: only one conductor on the plane and no grounded wall (a TEM mode needs two conductors)");
    }
    let phi = laplace(&pg, &fixed, false)?;
    let phi0 = laplace(&pg, &fixed, true)?;
    let c = capacitance(&pg, &phi, false);
    let c0 = capacitance(&pg, &phi0, true);
    let neff = (c / c0).sqrt();
    let z0 = 1.0 / (C0 * (c * c0).sqrt());
    // fields on the profile layout ([iu][iv], du x dv)
    let mut eu = vec![0.0; du * dv];
    let mut ev = vec![0.0; du * dv];
    let mut e0u = vec![0.0; du * dv];
    let mut e0v = vec![0.0; du * dv];
    for iu in 0..du {
        for iv in 0..dv {
            let o = iu * dv + iv;
            let hu = pg.un[iu + 1] - pg.un[iu];
            let hv = pg.vn[iv + 1] - pg.vn[iv];
            eu[o] = -(phi[pg.node(iu + 1, iv)] - phi[pg.node(iu, iv)]) / hu;
            ev[o] = -(phi[pg.node(iu, iv + 1)] - phi[pg.node(iu, iv)]) / hv;
            e0u[o] = -(phi0[pg.node(iu + 1, iv)] - phi0[pg.node(iu, iv)]) / hu;
            e0v[o] = -(phi0[pg.node(iu, iv + 1)] - phi0[pg.node(iu, iv)]) / hv;
        }
    }
    let k = neff / ETA0;
    let hu: Vec<f64> = e0v.iter().map(|e| -pg.sg * k * e).collect();
    let hv: Vec<f64> = e0u.iter().map(|e| pg.sg * k * e).collect();
    // power through the plane (unit-voltage fields)
    let mut pw = 0.0;
    for iu in 0..du {
        for iv in 0..dv {
            let o = iu * dv + iv;
            let au = (pg.un[iu + 1] - pg.un[iu]) * PlaneGrid::dual(&pg.vn, iv);
            let av = PlaneGrid::dual(&pg.un, iu) * (pg.vn[iv + 1] - pg.vn[iv]);
            pw += 0.5 * pg.sg * (eu[o] * hv[o] * au - ev[o] * hu[o] * av);
        }
    }
    if !(pw > 0.0) {
        bail!("TEM port: the mode carries no power through the box (P = {pw:e})");
    }
    let scale = 1.0 / pw.sqrt();
    let profile = profile_from(&pg, &eu, &ev, &hu, &hv, scale, neff, freq);
    // losses: R from the vacuum surface charges, G from the field with the dielectrics
    let omega = TAU * freq;
    let ind = 1.0 / (C0 * C0 * c0);
    let res = if conductivity > 0.0 {
        let rs = (omega * MU0 / (2.0 * conductivity)).sqrt();
        let q0 = c0 / EPS0;
        rs * surface_charge_square(&pg, &phi0, &fixed) / (q0 * q0)
    } else {
        0.0
    };
    let gcond = conductance(&pg, &phi);
    // engineering convention for the square roots: Z = R + j (w L + R), Y = G + j w C
    let zs = num_complex::Complex64::new(res, omega * ind + res);
    let ys = num_complex::Complex64::new(gcond, omega * c);
    let gamma = (zs * ys).sqrt();
    let zc = if omega > 0.0 { (zs / ys).sqrt() } else { num_complex::Complex64::new(z0, 0.0) };
    Ok(PortMode {
        profile,
        z0,
        neff,
        capacitance: c,
        capacitance_vacuum: c0,
        inductance: ind,
        v_per_amplitude: scale,
        conductors: roots.len(),
        cutoff: 0.0,
        cutoff_grid: 0.0,
        z_te: z0,
        conductivity,
        resistance: res,
        conductance: gcond,
        alpha_conductor: res / (2.0 * z0),
        alpha_dielectric: gcond * z0 / 2.0,
        alpha: gamma.re.abs(),
        beta: gamma.im.abs(),
        z0_complex: [zc.re, -zc.im],
    })
}

fn profile_from(pg: &PlaneGrid, eu: &[f64], ev: &[f64], hu: &[f64], hv: &[f64], scale: f64, neff: f64, freq: f64) -> ModeProfile {
    let (du, dv) = (pg.du(), pg.dv());
    // H half a cell upstream of the E plane: phase exp(-i beta h_offset)
    let ph = -TAU * freq / C0 * neff * pg.h_offset;
    let (s, c) = ph.sin_cos();
    let n = du * dv;
    ModeProfile {
        neff,
        neff_imag: 0.0,
        dims: [du, dv],
        e_re: [eu.iter().map(|x| x * scale).collect(), ev.iter().map(|x| x * scale).collect()],
        e_im: [vec![0.0; n], vec![0.0; n]],
        h_re: [hu.iter().map(|x| x * scale * c).collect(), hv.iter().map(|x| x * scale * c).collect()],
        h_im: [hu.iter().map(|x| x * scale * s).collect(), hv.iter().map(|x| x * scale * s).collect()],
        freq,
        h_offset: Some(pg.h_offset),
        others: vec![],
    }
}

/// TE_mn mode of a rectangular metal waveguide whose walls are the faces of
/// the port box (see the module documentation).
pub fn waveguide_mode(sim: &Simulation, axis: usize, position: f64, min: [f64; 3], max: [f64; 3], freq: f64, m: usize, n: usize) -> Result<PortMode> {
    if m == 0 && n == 0 {
        bail!("waveguide mode: TE_00 does not exist");
    }
    let pg = PlaneGrid::new(sim, axis, position, min, max, freq)?;
    let (du, dv) = (pg.du(), pg.dv());
    let a = pg.un[du] - pg.un[0];
    let b = pg.vn[dv] - pg.vn[0];
    let k0 = TAU * freq / C0;
    let kc = PI * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2)).sqrt();
    // grid cutoff on the mean steps
    let (hu_, hv_) = (a / du as f64, b / dv as f64);
    let kd = |q: usize, l: f64, h: f64| if q == 0 { 0.0 } else { 2.0 / h * (q as f64 * PI * h / (2.0 * l)).sin() };
    let kcg = (kd(m, a, hu_).powi(2) + kd(n, b, hv_).powi(2)).sqrt();
    if k0 <= kcg {
        bail!("waveguide mode TE{m}{n} is below cutoff at {freq:e} Hz (cutoff {:e} Hz)", kcg * C0 / TAU);
    }
    let beta = (k0 * k0 - kcg * kcg).sqrt();
    let zte = ETA0 * k0 / beta;
    let mut eu = vec![0.0; du * dv];
    let mut ev = vec![0.0; du * dv];
    for iu in 0..du {
        for iv in 0..dv {
            let o = iu * dv + iv;
            // E_u at (u half, v node), E_v at (u node, v half)
            let uh = 0.5 * (pg.un[iu] + pg.un[iu + 1]) - pg.un[0];
            let vnod = pg.vn[iv] - pg.vn[0];
            let unod = pg.un[iu] - pg.un[0];
            let vh = 0.5 * (pg.vn[iv] + pg.vn[iv + 1]) - pg.vn[0];
            eu[o] = (n as f64 / b) * (m as f64 * PI * uh / a).cos() * (n as f64 * PI * vnod / b).sin();
            ev[o] = -(m as f64 / a) * (m as f64 * PI * unod / a).sin() * (n as f64 * PI * vh / b).cos();
        }
    }
    let hu: Vec<f64> = ev.iter().map(|e| -pg.sg * e / zte).collect();
    let hv: Vec<f64> = eu.iter().map(|e| pg.sg * e / zte).collect();
    let mut pw = 0.0;
    for iu in 0..du {
        for iv in 0..dv {
            let o = iu * dv + iv;
            let au = (pg.un[iu + 1] - pg.un[iu]) * PlaneGrid::dual(&pg.vn, iv);
            let av = PlaneGrid::dual(&pg.un, iu) * (pg.vn[iv + 1] - pg.vn[iv]);
            pw += 0.5 * pg.sg * (eu[o] * hv[o] * au - ev[o] * hu[o] * av);
        }
    }
    let scale = 1.0 / pw.sqrt();
    let neff = beta / k0;
    Ok(PortMode {
        profile: profile_from(&pg, &eu, &ev, &hu, &hv, scale, neff, freq),
        z0: zte,
        neff,
        capacitance: 0.0,
        capacitance_vacuum: 0.0,
        inductance: 0.0,
        v_per_amplitude: 0.0,
        conductors: 0,
        cutoff: kc * C0 / TAU,
        cutoff_grid: kcg * C0 / TAU,
        z_te: zte,
        conductivity: 0.0,
        resistance: 0.0,
        conductance: 0.0,
        alpha_conductor: 0.0,
        alpha_dielectric: 0.0,
        alpha: 0.0,
        beta,
        z0_complex: [zte, 0.0],
    })
}
