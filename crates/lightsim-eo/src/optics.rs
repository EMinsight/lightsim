//! Optical response to the Pockels perturbation.
//!
//! The optical mode of a waveguide is solved on its own mesh of a window
//! around the waveguide (full-vectorial Nedelec / P1 finite elements of
//! `lightsim-fem`, perfect-electric window walls, optional bend). The RF
//! field reaches the optical quadrature points by exact evaluation of the
//! P2 potential's gradient in the containing triangle of the RF mesh (no
//! interpolation beyond the finite-element field itself).
//!
//! First-order perturbation with the full tensor:
//!
//! ```text
//! Delta beta = (omega eps0 / 4 P) int E* . Delta eps_r . E dA,
//! Delta eps_r = -eps Delta eta eps,   Delta eta_ij = r_ijk E_k^RF
//! ```
//!
//! (P the mode power). The transverse-longitudinal terms of `Delta eps`
//! contribute nothing at first order for a lossless mode, whose E_z is in
//! quadrature with E_t; they are kept in the integral. The full re-solve
//! uses the exact perturbed tensor `(eps^-1 + Delta eta)^-1` with its
//! in-plane block (xx, yy, xy) and zz (the transverse-longitudinal terms,
//! second order in `Delta eps`, are not carried by the FEM mode solver).
//!
//! Validity: linear electro-optic response, perturbation small against the
//! index contrast (|Delta n| ~ 1e-4 at 10 V in thin-film LiNbO3), lossless
//! or weakly lossy modes (the conjugated overlap is the lossless form).

use crate::pockels::Pockels;
use crate::section::{C0, Meshed, Section};
use crate::statics::Statics;
use crate::tensor::{self, Mat3};
use anyhow::{Result, bail};
use lightsim_fem::Mesh;
use lightsim_fem::maxwell::ModeProblem;
use lightsim_fem::quadrature;
use num_complex::Complex64 as C;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Polarization {
    Te,
    Tm,
}

impl Polarization {
    pub fn parse(s: &str) -> Result<Polarization> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "te" => Polarization::Te,
            "tm" => Polarization::Tm,
            _ => bail!("polarization must be te or tm, got {s}"),
        })
    }
}

/// Options of an optical mode solve.
#[derive(Clone, Debug)]
pub struct ModeOptions {
    pub wavelength: f64,
    pub polarization: Polarization,
    /// [x0, y0, x1, y1] of the optical window (m).
    pub window: [f64; 4],
    /// Mesh size in the window (m).
    pub size: f64,
    /// Finer size on the boundaries of these shapes.
    pub refine: Vec<(Vec<String>, f64)>,
    /// Bend radius and the x of the waveguide axis (the centre lies at x - R).
    pub bend: Option<(f64, f64)>,
    pub tol: f64,
}

/// A solved optical mode.
pub struct Mode {
    pub meshed: Meshed,
    pub problem: ModeProblem,
    pub beta: C,
    pub x: Vec<C>,
    pub power: f64,
    pub te_fraction: f64,
    pub wavelength: f64,
}

impl Mode {
    pub fn neff(&self) -> C {
        self.beta * self.wavelength / std::f64::consts::TAU
    }
    /// Propagation loss (dB/m) from Im(beta).
    pub fn loss_db_per_m(&self) -> f64 {
        20.0 / std::f64::consts::LN_10 * self.beta.im
    }
}

/// Complex optical permittivity rows (xx, yy, xy, zz) of the mesh triangles.
pub fn optical_eps(m: &Meshed, materials: &[crate::section::Material]) -> Vec<[C; 4]> {
    (0..m.mesh.n_tris())
        .map(|t| {
            let mat = &materials[m.mesh.tags[t] as usize];
            let e = &mat.eps_opt;
            if e[0][0].is_nan() {
                // perfect conductor: a large negative permittivity
                let v = C::new(-1e5, 1e3);
                return [v, v, C::new(0.0, 0.0), v];
            }
            let i = mat.eps_opt_imag;
            [C::new(e[0][0], i), C::new(e[1][1], i), C::new(0.5 * (e[0][1] + e[1][0]), 0.0), C::new(e[2][2], i)]
        })
        .collect()
}

/// Solve the mode of the requested polarisation with the given permittivity rows.
pub fn solve_with(meshed: Meshed, eps: Vec<[C; 4]>, opts: &ModeOptions, n_guess: f64) -> Result<Mode> {
    let k0 = std::f64::consts::TAU / opts.wavelength;
    let mesh = &meshed.mesh;
    let pec = mesh.boundary_edges();
    let problem = ModeProblem { k0, eps, pml: None, bend: opts.bend, pec_edges: pec };
    let modes = problem.solve(mesh, 6, n_guess, opts.tol)?;
    let mut best: Option<(C, Vec<C>, [f64; 6])> = None;
    // guided dielectric modes first: surface plasmons on electrodes inside the
    // window can have a higher index but carry |Im beta| / Re beta > 1e-5
    for low_loss_only in [true, false] {
        for (beta, x) in &modes {
            if low_loss_only && beta.im.abs() > 1e-5 * beta.re {
                continue;
            }
            let ints = problem.integrals(mesh, *beta, x);
            let te = ints[1] / (ints[1] + ints[2]);
            let ok = match opts.polarization {
                Polarization::Te => te > 0.5,
                Polarization::Tm => te < 0.5,
            };
            if ok && best.as_ref().is_none_or(|b| beta.re > b.0.re) {
                best = Some((*beta, x.clone(), ints));
            }
        }
        if best.is_some() {
            break;
        }
    }
    let Some((beta, x, ints)) = best else {
        bail!("no {:?} mode found near n = {n_guess}", opts.polarization)
    };
    let te_fraction = ints[1] / (ints[1] + ints[2]);
    Ok(Mode { meshed, problem, beta, x, power: ints[0], te_fraction, wavelength: opts.wavelength })
}

/// Mesh the window and solve the unperturbed mode.
pub fn solve_mode(sec: &Section, opts: &ModeOptions) -> Result<Mode> {
    let meshed = sec.mesh(opts.wavelength, Some(opts.window), Some(opts.size), &opts.refine)?;
    let eps = optical_eps(&meshed, &meshed.materials);
    let n_guess = eps.iter().map(|e| e[0].re.max(e[1].re).max(e[3].re)).fold(1.0, f64::max).sqrt();
    solve_with(meshed, eps, opts, n_guess)
}

/// Pockels data of every optical triangle: (optical eps, simulation-frame tensor).
fn crystal_rows(m: &Meshed) -> Vec<Option<(Mat3, Pockels)>> {
    (0..m.mesh.n_tris())
        .map(|t| {
            let mat = m.material_of_tri(t);
            mat.pockels.map(|p| (mat.eps_opt, p))
        })
        .collect()
}

/// RF field (simulation frame, E_z = 0 for a 2-D quasi-static field) at the
/// quadrature points of every optical triangle: per triangle a list of
/// (barycentric point, weight * area, E).
pub struct RfSamples {
    pub per_tri: Vec<Vec<([f64; 3], f64, [f64; 3])>>,
}

/// Sample the RF field (per volt) of a 2-D statics solution at the optical
/// mesh's quadrature points (degree 4).
pub fn sample_rf(mode: &Mode, rf_mesh: &Mesh, rf: &Statics) -> RfSamples {
    let mesh = &mode.meshed.mesh;
    let rule = quadrature::triangle(4);
    let cr = crystal_rows(&mode.meshed);
    let mut pts = vec![];
    let mut owner = vec![];
    for t in 0..mesh.n_tris() {
        if cr[t].is_none() {
            continue;
        }
        let tri = mesh.tris[t];
        for (q, l) in rule.points.iter().enumerate() {
            let p = [
                l[0] * mesh.nodes[tri[0]][0] + l[1] * mesh.nodes[tri[1]][0] + l[2] * mesh.nodes[tri[2]][0],
                l[0] * mesh.nodes[tri[0]][1] + l[1] * mesh.nodes[tri[1]][1] + l[2] * mesh.nodes[tri[2]][1],
            ];
            pts.push(p);
            owner.push((t, q));
        }
    }
    let e = rf.field_at(rf_mesh, &pts);
    let mut per_tri = vec![vec![]; mesh.n_tris()];
    for (k, &(t, q)) in owner.iter().enumerate() {
        let ef = if e[k][0].is_nan() { [0.0, 0.0, 0.0] } else { [e[k][0], e[k][1], 0.0] };
        per_tri[t].push((rule.points[q], rule.weights[q] * mesh.area(t), ef));
    }
    RfSamples { per_tri }
}

/// RF samples from a callback giving the 3-component field at a point (any
/// source: 3-D grid statics, full-wave fields, analytic fields).
pub fn sample_rf_fn(mode: &Mode, f: &dyn Fn([f64; 2]) -> [f64; 3]) -> RfSamples {
    let mesh = &mode.meshed.mesh;
    let rule = quadrature::triangle(4);
    let cr = crystal_rows(&mode.meshed);
    let per_tri = (0..mesh.n_tris())
        .map(|t| {
            if cr[t].is_none() {
                return vec![];
            }
            let tri = mesh.tris[t];
            rule.points
                .iter()
                .zip(&rule.weights)
                .map(|(l, w)| {
                    let p = [
                        l[0] * mesh.nodes[tri[0]][0] + l[1] * mesh.nodes[tri[1]][0] + l[2] * mesh.nodes[tri[2]][0],
                        l[0] * mesh.nodes[tri[0]][1] + l[1] * mesh.nodes[tri[1]][1] + l[2] * mesh.nodes[tri[2]][1],
                    ];
                    (*l, w * mesh.area(t), f(p))
                })
                .collect()
        })
        .collect();
    RfSamples { per_tri }
}

/// Which Delta eps the overlap uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TensorTerms {
    /// The full tensor (every off-diagonal term).
    Full,
    /// Only the diagonal of the index ellipsoid in the simulation frame
    /// (the earlier approximation, for comparison).
    DiagonalOnly,
}

/// First-order effective-index change per volt, quadrature-point resolved:
/// `Delta n_eff = int E* . Delta eps . E dA / (4 P)` (complex: the imaginary
/// part is the change of the modal loss).
pub fn dneff_first_order(mode: &Mode, rf: &RfSamples, terms: TensorTerms) -> C {
    let mesh = &mode.meshed.mesh;
    let cr = crystal_rows(&mode.meshed);
    let mut acc = C::new(0.0, 0.0);
    for t in 0..mesh.n_tris() {
        let Some((eps, p)) = &cr[t] else { continue };
        for (l, w, e_rf) in &rf.per_tri[t] {
            let de = match terms {
                TensorTerms::Full => p.delta_eps_linear(eps, e_rf),
                TensorTerms::DiagonalOnly => p.delta_eps_diagonal_only(eps, e_rf),
            };
            let (e, _) = mode.problem.fields(mesh, t, l, mode.beta, &mode.x);
            acc += *w * quad_form(&e, &de);
        }
    }
    acc / (4.0 * mode.power)
}

fn quad_form(e: &[C; 3], m: &Mat3) -> C {
    let mut s = C::new(0.0, 0.0);
    for i in 0..3 {
        for j in 0..3 {
            s += e[i].conj() * m[i][j] * e[j];
        }
    }
    s
}

/// Triangle-averaged Delta eta per volt (simulation frame) of every crystal triangle.
pub fn delta_eta_per_triangle(mode: &Mode, rf: &RfSamples) -> Vec<Option<Mat3>> {
    let cr = crystal_rows(&mode.meshed);
    (0..mode.meshed.mesh.n_tris())
        .map(|t| {
            let (_, p) = cr[t].as_ref()?;
            let mut acc = [[0.0; 3]; 3];
            let mut wsum = 0.0;
            for (_, w, e) in &rf.per_tri[t] {
                acc = tensor::add(&acc, &tensor::scale(&p.delta_eta(e), *w));
                wsum += w;
            }
            Some(tensor::scale(&acc, 1.0 / wsum))
        })
        .collect()
}

/// First-order Delta n_eff per volt with the triangle-averaged Delta eta
/// (the permittivity the re-solve sees), full tensor.
pub fn dneff_first_order_tri(mode: &Mode, deta: &[Option<Mat3>]) -> C {
    let mesh = &mode.meshed.mesh;
    let rule = quadrature::triangle(4);
    let cr = crystal_rows(&mode.meshed);
    let mut acc = C::new(0.0, 0.0);
    for t in 0..mesh.n_tris() {
        let (Some((eps, _)), Some(d)) = (&cr[t], &deta[t]) else { continue };
        let de = tensor::scale(&tensor::mul(&tensor::mul(eps, d), eps), -1.0);
        for (l, w) in rule.points.iter().zip(&rule.weights) {
            let (e, _) = mode.problem.fields(mesh, t, l, mode.beta, &mode.x);
            acc += w * mesh.area(t) * quad_form(&e, &de);
        }
    }
    acc / (4.0 * mode.power)
}

/// Full re-solve of the mode at `voltage` with the exact perturbed tensor
/// (triangle-averaged Delta eta); returns the new mode.
pub fn resolve(mode: &Mode, deta: &[Option<Mat3>], voltage: f64, opts: &ModeOptions) -> Result<Mode> {
    let m = &mode.meshed;
    let mut eps = mode.problem.eps.clone();
    let cr = crystal_rows(m);
    for t in 0..m.mesh.n_tris() {
        if let (Some((e0, _)), Some(d)) = (&cr[t], &deta[t]) {
            let ep = tensor::inv(&tensor::add(&tensor::inv(e0), &tensor::scale(d, voltage)));
            eps[t] = [C::new(ep[0][0], 0.0), C::new(ep[1][1], 0.0), C::new(0.5 * (ep[0][1] + ep[1][0]), 0.0), C::new(ep[2][2], 0.0)];
        }
    }
    let meshed = Meshed { mesh: m.mesh.clone(), materials: m.materials.clone(), shape_names: m.shape_names.clone(), material_names: m.material_names.clone() };
    solve_with(meshed, eps, opts, mode.neff().re)
}

/// Group index n_g = n_eff - lambda dn_eff/dlambda from two extra solves on
/// the same mesh with the materials' dispersion (central difference, step
/// `rel` of the wavelength).
pub fn group_index(sec: &Section, mode: &Mode, opts: &ModeOptions, rel: f64) -> Result<f64> {
    let mut n = [0.0; 2];
    for (k, s) in [-1.0, 1.0].iter().enumerate() {
        let lam = opts.wavelength * (1.0 + s * rel);
        let mats = mode.meshed.at_wavelength(sec, lam)?;
        let eps = optical_eps(&mode.meshed, &mats);
        let m = &mode.meshed;
        let meshed = Meshed { mesh: m.mesh.clone(), materials: mats, shape_names: m.shape_names.clone(), material_names: m.material_names.clone() };
        let o = ModeOptions { wavelength: lam, ..opts.clone() };
        n[k] = solve_with(meshed, eps, &o, mode.neff().re)?.neff().re;
    }
    let dn = (n[1] - n[0]) / (2.0 * rel * opts.wavelength);
    Ok(mode.neff().re - opts.wavelength * dn)
}

/// Half-wave voltage-length product (V m) from dn_eff/dV: lambda / (2 |dn/dV|).
pub fn vpi_l(wavelength: f64, dn_dv: f64) -> f64 {
    wavelength / (2.0 * dn_dv.abs())
}

/// Resonance shift per volt of a ring or disc (m/V):
/// d lambda / dV = lambda * <dn_eff/dV> / n_g, `<.>` the average over the
/// circumference (the electrode-covered fraction times the covered value).
pub fn ring_shift_per_volt(wavelength: f64, mean_dn_dv: f64, n_g: f64) -> f64 {
    wavelength * mean_dn_dv / n_g
}

/// Light speed (re-exported for reports).
pub const SPEED_OF_LIGHT: f64 = C0;
