//! Validation cases of the electro-optic pipeline (run by `lightsim
//! validate` after the FDTD cases). Each compares with an analytic or
//! independent reference; where the earlier diagonal-only treatment of the
//! index ellipsoid is wrong, a check records that it misses.

use crate::devices::Tfln;
use crate::optics::{self, ModeOptions, Polarization, TensorTerms};
use crate::pockels::{self, Pockels, plane_wave_indices};
use crate::section::Section;
use crate::statics::{self, Outer};
use crate::tensor::{self, Mat3};
use crate::grid3d::{Grid3, Problem3, section_lines};
use anyhow::Result;
use lightsim_core::validation::{CaseReport, Runner};

/// The cases; each takes the FDTD runner of the caller (CPU or GPU), which
/// only the FDTD case uses (the others are finite-element / finite-volume
/// solves on the CPU).
pub fn all_cases() -> Vec<(&'static str, fn(Runner) -> Result<CaseReport>)> {
    vec![
        ("eo_bulk_crystal", eo_bulk_crystal),
        ("eo_perturbation_resolve", eo_perturbation_resolve),
        ("eo_statics_2d_vs_3d", eo_statics_2d_vs_3d),
        ("eo_coplanar_line", eo_coplanar_line),
        ("eo_gradients", eo_gradients),
        ("eo_fdtd_tensor", eo_fdtd_tensor),
    ]
}

/// Exact indices from the crystal-frame route: Delta eta from the Voigt
/// tensor in the crystal frame, the impermeability rotated to the
/// simulation frame, its block transverse to z diagonalised.
fn reference_indices(p: &Pockels, eps_cr: &Mat3, rot: &Mat3, e_sim: &[f64; 3]) -> [f64; 2] {
    let e_cr = tensor::matvec(&tensor::transpose(rot), e_sim);
    let eta_cr = tensor::add(&tensor::inv(eps_cr), &p.delta_eta(&e_cr));
    let eta = tensor::rotate2(rot, &eta_cr);
    let (a, b, c) = (eta[0][0], eta[1][1], eta[0][1]);
    let d = (0.25 * (a - b) * (a - b) + c * c).sqrt();
    [1.0 / (0.5 * (a + b) + d).sqrt(), 1.0 / (0.5 * (a + b) - d).sqrt()]
}

/// Uniform field in a bulk crystal: plane waves along z for x-, y- and
/// z-cut LiNbO3 (closed forms of the index ellipsoid), the transverse r22
/// modulator (light along the optic axis: first-order splitting from the
/// off-diagonal Delta eta_xy alone) and an arbitrary rotation with an
/// arbitrary field (independent crystal-frame route).
pub fn eo_bulk_crystal(_run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("eo_bulk_crystal");
    let lam = 1.55e-6;
    let cr = pockels::crystal("LiNbO3", lam, None)?;
    let (no, ne) = (cr.n_o, cr.n_e);
    let (r13, r22, r33) = (9.6e-12, 6.8e-12, 30.9e-12);
    let e0 = 2.0e7; // V/m (20 V/um, a strong field: second-order terms visible)
    let k = [0.0, 0.0, 1.0];
    let ours = |cut: &str, e: [f64; 3]| -> Result<[f64; 2]> {
        let rot = tensor::cut(cut)?;
        let eps = tensor::rotate2(&rot, &cr.eps_optical());
        let p = cr.pockels.rotated(&rot);
        Ok(plane_wave_indices(&p.perturbed_eps(&eps, &e), &k).0)
    };
    let inv_sqrt = |v: f64| 1.0 / v.sqrt();
    // x-cut: optic axis along x; field along x (crystal z): n_x from r33, n_y (crystal x) from r13
    let n = ours("x-cut", [e0, 0.0, 0.0])?;
    let (nx, ny) = (inv_sqrt(1.0 / (ne * ne) + r33 * e0), inv_sqrt(1.0 / (no * no) + r13 * e0));
    rep.check("x-cut, E || z: n (D || optic axis)", n[0], nx.min(ny), 1e-12);
    rep.check("x-cut, E || z: n (D || crystal x)", n[1], nx.max(ny), 1e-12);
    // z-cut: optic axis vertical; field along y (crystal z)
    let n = ours("z-cut", [0.0, e0, 0.0])?;
    let (n1, n2) = (inv_sqrt(1.0 / (ne * ne) + r33 * e0), inv_sqrt(1.0 / (no * no) + r13 * e0));
    rep.check("z-cut, E || z: n (D || optic axis)", n[0], n1.min(n2), 1e-12);
    rep.check("z-cut, E || z: n (D || crystal y)", n[1], n1.max(n2), 1e-12);
    // y-cut: optic axis along x, crystal y vertical; field along x (crystal z)
    let n = ours("y-cut", [e0, 0.0, 0.0])?;
    rep.check("y-cut, E || z: n (D || optic axis)", n[0], inv_sqrt(1.0 / (ne * ne) + r33 * e0).min(inv_sqrt(1.0 / (no * no) + r13 * e0)), 1e-12);
    // light along the optic axis, field along crystal x (vertical): n = (1/n_o^2 -+ r22 E)^(-1/2)
    let n = ours("x-cut-z-prop", [0.0, e0, 0.0])?;
    let (lo, hi) = (inv_sqrt(1.0 / (no * no) + r22 * e0), inv_sqrt(1.0 / (no * no) - r22 * e0));
    rep.check("optic-axis propagation, E || x: n-", n[0], lo, 1e-12);
    rep.check("optic-axis propagation, E || x: n+", n[1], hi, 1e-12);
    // the diagonal-only treatment sees no change at all here
    {
        let rot = tensor::cut("x-cut-z-prop")?;
        let eps = tensor::rotate2(&rot, &cr.eps_optical());
        let p = cr.pockels.rotated(&rot);
        let de = p.delta_eps_diagonal_only(&eps, &[0.0, e0, 0.0]);
        let nd = plane_wave_indices(&tensor::add(&eps, &de), &k).0;
        let captured = (nd[1] - nd[0]) / (hi - lo);
        rep.check_abs("diagonal-only: fraction of the r22 splitting captured", captured, 0.0, 1e-9);
    }
    // arbitrary rotation and field: rotated third-rank tensor vs the crystal-frame route
    let rot = tensor::mul(&tensor::mul(&tensor::axis_rotation(2, 37.0), &tensor::axis_rotation(0, -58.0)), &tensor::axis_rotation(1, 21.0));
    let e = [0.6 * e0, -0.7 * e0, 0.4 * e0];
    let eps = tensor::rotate2(&rot, &cr.eps_optical());
    let p = cr.pockels.rotated(&rot);
    let n = plane_wave_indices(&p.perturbed_eps(&eps, &e), &k).0;
    let r = reference_indices(&cr.pockels, &cr.eps_optical(), &rot, &e);
    rep.check("rotated crystal, oblique field: n1", n[0], r[0], 1e-12);
    rep.check("rotated crystal, oblique field: n2", n[1], r[1], 1e-12);
    // first-order (linear) Delta eps: error second order in the field
    let n0 = plane_wave_indices(&eps, &k).0;
    let rel_err = |f: f64| {
        let ef = [e[0] * f, e[1] * f, e[2] * f];
        let ex = plane_wave_indices(&p.perturbed_eps(&eps, &ef), &k).0;
        let nl = plane_wave_indices(&tensor::add(&eps, &p.delta_eps_linear(&eps, &ef)), &k).0;
        ((nl[0] - ex[0]) / (ex[0] - n0[0])).abs()
    };
    rep.check("linear Delta eps: shift error halves with the field (2nd order)", rel_err(1.0) / rel_err(0.5), 2.0, 0.02);
    // the diagonal-only shift is wrong at first order for this orientation
    let nd = plane_wave_indices(&tensor::add(&eps, &p.delta_eps_diagonal_only(&eps, &e)), &k).0;
    let err_d = ((nd[0] - n[0]) / (n[0] - n0[0])).abs();
    rep.check("diagonal-only: relative error of the shift (> 10 %)", (err_d > 0.1) as i32 as f64, 1.0, 0.0);
    Ok(rep)
}

/// A small thin-film LiNbO3 phase shifter (one gap) used by the perturbation case.
pub fn small_tfln() -> Tfln {
    Tfln {
        two_arms: false,
        gap: 3.0e-6,
        ground_width: 6e-6,
        box_thickness: 2e-6,
        substrate: 2e-6,
        air: 4e-6,
        width_top: 1.0e-6,
        film: 600e-9,
        slab: 300e-9,
        sidewall: 70.0,
        metal_thickness: 0.4e-6,
        rib_size: 40e-9,
        metal_size: 120e-9,
        max_size: 1.5e-6,
        ..Default::default()
    }
}

/// First-order perturbation against full re-solves of the mode with the
/// exact perturbed tensor at V and 2V: the residual of the re-solve against
/// the linear prediction scales with V^2 (second order in Delta eps).
pub fn eo_perturbation_resolve(_run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("eo_perturbation_resolve");
    let dev = small_tfln();
    let sec = dev.section();
    let lam = 1.55e-6;
    let rf = sec.mesh(lam, None, None, &[])?;
    let (sig, gnd) = (rf.tag_of("signal")?, rf.tag_of("ground1")?);
    let st = statics::solve(&rf, &[(sig, 1.0), (gnd, 0.0)], Outer::Neumann, 2, false)?;
    let opts = ModeOptions { wavelength: lam, polarization: Polarization::Te, window: dev.window(0, 1.0e-6, 1.0e-6, 1.0e-6), size: 0.12e-6, refine: vec![(vec!["rib1".into()], 30e-9)], bend: None, tol: 1e-13 };
    let mode = optics::solve_mode(&sec, &opts)?;
    let samples = optics::sample_rf(&mode, &rf.mesh, &st);
    let deta = optics::delta_eta_per_triangle(&mode, &samples);
    let lin_tri = optics::dneff_first_order_tri(&mode, &deta).re;
    let lin_q = optics::dneff_first_order(&mode, &samples, TensorTerms::Full).re;
    let v1 = 20.0;
    let n0 = mode.neff().re;
    let d1 = optics::resolve(&mode, &deta, v1, &opts)?.neff().re - n0;
    let d2 = optics::resolve(&mode, &deta, 2.0 * v1, &opts)?.neff().re - n0;
    let dm = optics::resolve(&mode, &deta, -v1, &opts)?.neff().re - n0;
    rep.check("re-solve dn/dV at 20 V vs first order", d1 / v1, lin_tri, 2e-3);
    // second order: the residual quadruples when V doubles; the symmetric
    // difference removes it
    let (r1, r2) = (d1 - v1 * lin_tri, d2 - 2.0 * v1 * lin_tri);
    rep.check("residual ratio r(2V)/r(V) (second order: 4)", r2 / r1, 4.0, 0.05);
    rep.check("symmetric re-solve (dn(V) - dn(-V)) / 2V vs first order", 0.5 * (d1 - dm) / v1, lin_tri, 1e-5);
    rep.check("quadrature-point vs triangle-averaged Delta eps", lin_q, lin_tri, 1e-4);
    Ok(rep)
}

/// 2-D finite elements against the 3-D grid statics on the extruded
/// structure (a vertical-sidewall rib so both see the same geometry). The
/// grid route converges at first order (staircased metal edges, whose
/// fields are singular); two grids (40 and 20 nm) give the Richardson
/// extrapolation compared with the converged P2 solution: the gap field,
/// the line capacitance and dn_eff/dV through the same optical overlap.
/// Then a finite electrode: its mid-plane field equals the extruded one on
/// the same grid.
pub fn eo_statics_2d_vs_3d(_run: Runner) -> Result<CaseReport> {
    let mut rep = CaseReport::new("eo_statics_2d_vs_3d");
    let mut dev = small_tfln();
    dev.sidewall = 90.0;
    dev.box_thickness = 1.5e-6;
    dev.substrate = 0.5e-6;
    dev.air = 2.0e-6;
    dev.ground_width = 3e-6;
    dev.rib_size = 12.5e-9;
    dev.metal_size = 30e-9;
    dev.max_size = 0.6e-6;
    let sec = dev.section();
    let lam = 1.55e-6;
    // 2-D (P2, converged to ~1e-4)
    let rf = sec.mesh(lam, None, None, &[])?;
    let (sig, gnd) = (rf.tag_of("signal")?, rf.tag_of("ground1")?);
    let st = statics::solve(&rf, &[(sig, 1.0), (gnd, 0.0)], Outer::Neumann, 2, false)?;
    let c2 = st.capacitance();
    let p_mid = [0.0, 0.45e-6];
    let e2 = st.field_at(&rf.mesh, &[p_mid])[0];
    // 3-D: the extrusion over a short z range with insulating z faces, two grids
    let g = 0.5 * dev.gap;
    let lz = 0.2e-6;
    let sec_full = sec.clone();
    let solve3 = |h: f64, sec: &Section, solids: &[crate::grid3d::Solid], z: Vec<f64>| -> Result<crate::grid3d::Solution3> {
        // grid lines through the full section's breakpoints (electrode edges included)
        let xs = section_lines(&sec_full, 0, [-g - 0.3e-6, g + 0.3e-6], h, 0.25e-6)?;
        let ys = section_lines(&sec_full, 1, [-0.2e-6, dev.slab + dev.metal_thickness + 0.2e-6], h, 0.25e-6)?;
        let p3 = Problem3::from_section(sec, solids, Grid3 { x: xs, y: ys, z }, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann)?;
        p3.solve(1e-11, 400_000)
    };
    let s40 = solve3(40e-9, &sec, &[], Grid3::lines(0.0, lz, 0.1e-6))?;
    let s20 = solve3(20e-9, &sec, &[], Grid3::lines(0.0, lz, 0.1e-6))?;
    let at = |s: &crate::grid3d::Solution3| s.field_at([p_mid[0], p_mid[1], 0.5 * lz])[0];
    let (ea, eb) = (at(&s40), at(&s20));
    rep.check("gap field E_x: 3-D (Richardson 40/20 nm) vs 2-D P2", 2.0 * eb - ea, e2[0], 2e-3);
    let (ca, cb) = (s40.capacitance() / lz, s20.capacitance() / lz);
    rep.check("capacitance per length: 3-D (Richardson) vs 2-D P2", 2.0 * cb - ca, c2, 2e-3);
    rep.check("3-D grid: first-order convergence of E_x (error ratio 40/20 nm)", (ea - e2[0]) / (eb - e2[0]), 2.0, 0.15);
    // the same optical overlap with either field
    let opts = ModeOptions { wavelength: lam, polarization: Polarization::Te, window: dev.window(0, 0.8e-6, 0.8e-6, 0.8e-6), size: 0.1e-6, refine: vec![(vec!["rib1".into()], 25e-9)], bend: None, tol: 1e-12 };
    let mode = optics::solve_mode(&sec, &opts)?;
    let d2 = optics::dneff_first_order(&mode, &optics::sample_rf(&mode, &rf.mesh, &st), TensorTerms::Full).re;
    let da = optics::dneff_first_order(&mode, &optics::sample_rf_fn(&mode, &|p| s40.field_at([p[0], p[1], 0.5 * lz])), TensorTerms::Full).re;
    let db = optics::dneff_first_order(&mode, &optics::sample_rf_fn(&mode, &|p| s20.field_at([p[0], p[1], 0.5 * lz])), TensorTerms::Full).re;
    rep.check("dn_eff/dV: 3-D field (Richardson) vs 2-D field", 2.0 * db - da, d2, 2e-3);
    // finite electrodes of length 2 L0 (mirror plane z = 0) in a domain 2 Lz long, 40 nm grid
    let (l0, lzz) = (40e-6, 46e-6);
    let mut sec_f = sec.clone();
    let mut solids = vec![];
    sec_f.shapes.retain(|s| {
        if s.name == "signal" || s.name == "ground1" {
            solids.push(crate::grid3d::Solid { shape: s.clone(), z: [0.0, l0] });
            false
        } else {
            true
        }
    });
    let zs = Grid3::graded(&[0.0, l0 - 4e-6, l0, lzz], &|z| if z < l0 - 4e-6 { 2.0e-6 } else { 0.5e-6 });
    let sf = solve3(40e-9, &sec_f, &solids, zs)?;
    let ef = sf.field_at([p_mid[0], p_mid[1], 0.0])[0];
    rep.check("finite electrode (80 um long): mid-plane field vs extruded", ef, ea, 1e-4);
    Ok(rep)
}

/// A coplanar waveguide with finite grounds as a quasi-TEM line against
/// conformal mapping, its conductor loss against Owyang and Wu, and the
/// travelling-wave response of a matched lossless line against the
/// velocity-mismatch sinc.
pub fn eo_coplanar_line(_run: Runner) -> Result<CaseReport> {
    use crate::section::{MeshSpec, Shape};
    use crate::tline::{self, Electrodes};
    let mut rep = CaseReport::new("eo_coplanar_line");
    let (s, w, wg, t) = (10e-6, 5e-6, 40e-6, 20e-9);
    let (depth, half) = (200e-6, 150e-6);
    let mut shapes = vec![
        Shape::rect("air", "air", [-half, -depth, half, depth], 100, 0.0),
        Shape::rect("substrate", "sub", [-half, -depth, half, 0.0], 50, 0.0),
        Shape::rect("signal", "Au", [-0.5 * s, 0.0, 0.5 * s, t], 0, 0.0),
        Shape::rect("ground1", "Au", [-0.5 * s - w - wg, 0.0, -0.5 * s - w, t], 0, 0.0),
        Shape::rect("ground2", "Au", [0.5 * s + w, 0.0, 0.5 * s + w + wg, t], 0, 0.0),
    ];
    let mut materials = std::collections::BTreeMap::new();
    materials.insert("sub".to_string(), crate::section::MaterialSpec { index: Some(crate::section::Num::S(3.42)), eps_static: Some(crate::section::Num::S(11.7)), ..Default::default() });
    let metals = vec!["signal".to_string(), "ground1".to_string(), "ground2".to_string()];
    let sec = Section { shapes: shapes.clone(), materials: materials.clone(), mesh: MeshSpec { size: 40e-6, grading: 0.3, refine: vec![(metals.clone(), 20e-9)] } };
    let el = Electrodes { signal: "signal".into(), grounds: vec!["ground1".into(), "ground2".into()] };
    let line = tline::analyse(&sec, &el, Outer::Neumann, 0.0)?;
    // conformal mapping with finite grounds (Ghione and Naldi): modulus
    let (a, b, c) = (0.5 * s, 0.5 * s + w, 0.5 * s + w + wg);
    let k = (a / b) * ((1.0 - (b / c).powi(2)) / (1.0 - (a / c).powi(2))).sqrt();
    let kp = (1.0 - k * k).sqrt();
    let r = tline::ellip_k(kp) / tline::ellip_k(k);
    let eps_eff: f64 = 0.5 * (11.7 + 1.0);
    let z0 = 30.0 * std::f64::consts::PI / eps_eff.sqrt() * r;
    rep.check("microwave index n_m vs conformal mapping (semi-infinite substrate)", line.n_m, eps_eff.sqrt(), 5e-3);
    rep.check("Z0 vs conformal mapping (finite grounds, zero thickness)", line.z0, z0, 1e-2);
    // conductor loss: t/w = 0.1 (Owyang-Wu assumes t << w); both scale with
    // R_s, so the comparison holds at any frequency where the skin depth is
    // small against t (500 GHz: 0.1 um)
    let t2 = 0.5e-6;
    for sh in shapes.iter_mut().skip(2) {
        let r0 = sh.rect.unwrap();
        sh.rect = Some([r0[0], 0.0, r0[2], t2]);
    }
    let sec2 = Section { shapes, materials, mesh: MeshSpec { size: 40e-6, grading: 0.3, refine: vec![(metals, 25e-9)] } };
    let line2 = tline::analyse(&sec2, &el, Outer::Neumann, 5e-9)?;
    let f = 500e9;
    let rs = (std::f64::consts::PI * f * crate::section::MU0 / line2.sigma).sqrt();
    let ow = tline::cpw_conductor_loss(s, w, t2, rs, line2.n_m * line2.n_m);
    rep.check("conductor loss (Wheeler) vs Owyang-Wu, t/w = 0.1", line2.alpha_c(f), ow, 0.1);
    // matched lossless travelling wave: |m| = |sinc(omega (n_m - n_g) L / 2c)|
    let mut lossless = line.clone();
    lossless.sigma = 1e30;
    lossless.r_dc = 0.0;
    lossless.dl_dn = 0.0;
    let tw = tline::TravellingWave { line: lossless.clone(), n_g: line.n_m - 0.3, length: 0.01, z_source: line.z0, z_load: line.z0 };
    let u = 2.0 * std::f64::consts::PI * 30e9 * 0.3 * 0.01 / (2.0 * crate::section::C0);
    rep.check("travelling wave, matched and lossless: |m(30 GHz)| vs sinc", tw.response(30e9).norm(), (u.sin() / u).abs(), 1e-9);
    Ok(rep)
}

/// Shape parameters of the one-gap [`small_tfln`]-like device: the
/// electrode gap (both inner electrode edges move apart), the rib width (both
/// sidewalls move out) and the slab thickness (the slab top, the rib bottom
/// and the electrodes move up together).
pub fn tfln_params(dev: &Tfln) -> Vec<crate::gradient::ShapeParam> {
    use crate::gradient::ShapeParam;
    let h = dev.film - dev.slab;
    let wb = dev.width_top + 2.0 * h / dev.sidewall.to_radians().tan();
    let c = dev.rib_center(0);
    vec![
        ShapeParam { name: "gap".into(), moves: vec![(0, c - 0.5 * dev.gap, -0.5), (0, c + 0.5 * dev.gap, 0.5)] },
        ShapeParam { name: "rib_width".into(), moves: vec![(0, c - 0.5 * dev.width_top, -0.5), (0, c + 0.5 * dev.width_top, 0.5), (0, c - 0.5 * wb, -0.5), (0, c + 0.5 * wb, 0.5)] },
        ShapeParam { name: "slab".into(), moves: vec![(1, dev.slab, 1.0), (1, dev.film, 1.0), (1, dev.slab + dev.metal_thickness, 1.0)] },
    ]
}

/// Adjoint gradients of dn_eff/dV (and of the modal loss) with respect to
/// the electrode gap, the rib width and the slab thickness against central
/// finite differences of the full chain (statics, mode, overlap re-solved on
/// displaced meshes of the same topology).
pub fn eo_gradients(_run: Runner) -> Result<CaseReport> {
    use crate::gradient::{EoProblem, fom_displaced, gradient};
    let mut rep = CaseReport::new("eo_gradients");
    let mut dev = small_tfln();
    dev.gap = 2.4e-6; // electrodes close: metal loss, a second gradient to check
    let sec = dev.section();
    let lam = 1.55e-6;
    let opts = ModeOptions { wavelength: lam, polarization: Polarization::Te, window: dev.window(0, 1.0e-6, 1.0e-6, 1.0e-6), size: 0.12e-6, refine: vec![(vec!["rib1".into()], 30e-9)], bend: None, tol: 1e-13 };
    let prob = EoProblem::new(sec, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann, opts)?;
    let params = tfln_params(&dev);
    let (fom, grads) = gradient(&prob, &params, 1e-10)?;
    rep.check("discrete eigenvalue dn/dV vs Poynting overlap", fom.dn_dv, fom.dn_dv_overlap, 3e-4);
    let hfd = 1e-9;
    for (p, g) in params.iter().zip(&grads) {
        let fp = fom_displaced(&prob, p, hfd)?;
        let fm = fom_displaced(&prob, p, -hfd)?;
        let fd = (fp.dn_dv - fm.dn_dv) / (2.0 * hfd);
        rep.check(&format!("d(dn/dV)/d{} adjoint vs finite difference", p.name), g.d_dn_dv, fd, 3e-5);
        let fdl = (fp.loss_db_per_m - fm.loss_db_per_m) / (2.0 * hfd);
        if p.name == "gap" {
            rep.check(&format!("d(loss)/d{} adjoint vs finite difference", p.name), g.d_loss, fdl, 1e-5);
        }
    }
    Ok(rep)
}

/// FDTD with the electro-optically perturbed tensor: light along the optic
/// axis of LiNbO3, a static field along crystal x makes Delta eta_xy =
/// -r22 E (the transverse r22 modulator), so the eigen-polarisations turn
/// by 45 degrees with indices (1/n_o^2 -+ r22 E)^(-1/2) (index ellipsoid,
/// exact). The perturbed tensor reaches the FDTD engine as a tensor grid
/// (off-diagonal terms included); a strong field (2 V/nm) makes the
/// splitting large against the FDTD dispersion. Checks the two indices,
/// their splitting, and that the uniform tensor grid matches the same
/// tensor given as a constant off-diagonal medium.
pub fn eo_fdtd_tensor(run: Runner) -> Result<CaseReport> {
    use lightsim_core::geometry::{Shape, Structure};
    use lightsim_core::grid::{Component, MeshSpec};
    use lightsim_core::materials::{Director, Medium};
    use lightsim_core::monitors::{Apodization, Monitor};
    use lightsim_core::sources::{Direction, Source, TimeSignal};
    use lightsim_core::spec::{Boundaries, Boundary, Simulation};
    let mut rep = CaseReport::new("eo_fdtd_tensor");
    let lam = 1.55e-6;
    let f0 = crate::section::C0 / lam;
    let cr = pockels::crystal("LiNbO3", lam, None)?;
    let rot = tensor::cut("x-cut-z-prop")?;
    let eps = tensor::rotate2(&rot, &cr.eps_optical());
    let p = cr.pockels.rotated(&rot);
    let e_rf = [0.0, 2.0e9, 0.0];
    let ep = p.perturbed_eps(&eps, &e_rf);
    let (np, nm) = {
        let n = plane_wave_indices(&ep, &[0.0, 0.0, 1.0]).0;
        (n[1], n[0])
    };
    let no = cr.n_o;
    let dx = lam / (40.0 * no);
    let w = 2.0 * dx;
    let len = 10.0e-6;
    let mut b = Boundaries::all(Boundary::Periodic);
    b.z = [Boundary::pml(), Boundary::pml()];
    let build = |grid_medium: bool| -> Result<Simulation> {
        let mut sim = Simulation::new([0.0; 3], [w, w, len], MeshSpec::Uniform { dx: [dx; 3] }, b.clone(), 150e-15);
        // index-matched background (n_o): no reflections at the crystal faces
        sim.media.push(Medium::dielectric(no * no).with_name("bg"));
        if grid_medium {
            let mut m = Medium::dielectric(ep[0][0]).with_name("xtal");
            let t = vec![ep[0][0], ep[1][1], ep[2][2], ep[1][2], ep[0][2], ep[0][1]];
            m.director = Some(Director { eps_o: ep[0][0], eps_e: ep[0][0], min: [0.0, 0.0, 2.0e-6], max: [w, w, 10.0e-6], dims: [1, 1, 2], director: vec![], tensor: [t.clone(), t].concat() });
            sim.media.push(m);
        } else {
            let mut m = Medium::anisotropic([ep[0][0], ep[1][1], ep[2][2]]).with_name("xtal");
            m.eps_off = [ep[0][1], ep[0][2], ep[1][2]];
            sim.media.push(m);
        }
        sim.structures.push(Structure { name: "bg".into(), shape: Shape::Box { min: [-1.0, -1.0, -1.0], max: [1.0, 1.0, 1.0] }, medium: "bg".into() });
        sim.structures.push(Structure { name: "x".into(), shape: Shape::Box { min: [-1.0, -1.0, 2.0e-6], max: [1.0, 1.0, 20e-6] }, medium: "xtal".into() });
        sim.sources.push(Source::PlaneWave { name: "pw".into(), axis: 2, position: 1.0e-6, direction: Direction::Plus, polarization: Component::Ex, signal: TimeSignal::gaussian(f0, 0.15 * f0), amplitude: 1.0, angle: 0.0, min: None, max: None });
        for (nm, z) in [("a", 3.0e-6), ("b", 7.0e-6)] {
            sim.monitors.push(Monitor::DftField { name: nm.into(), min: [0.0, 0.0, z], max: [0.0, 0.0, z], components: vec![Component::Ex, Component::Ey], freqs: vec![f0], apodization: Apodization::default(), stride: 1 });
        }
        Ok(sim)
    };
    let sim = build(true)?;
    let res = run(&sim)?;
    let g = sim.build_grid()?;
    let get = |r: &lightsim_core::results::Results, nm: &str, c: Component| r.dft[nm].field(c).unwrap().at(0, 0, 0, 0);
    let zpos = |nm: &str| g.node(2, res.dft[nm].fields[0].origin[2]);
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    // eigen-axes at +-45 deg: which one is the slow axis follows from ep_xy
    let (slow_sign, fast_sign) = if ep[0][1] > 0.0 { (1.0, -1.0) } else { (-1.0, 1.0) };
    let proj = |r: &lightsim_core::results::Results, nm: &str, sgn: f64| (get(r, nm, Component::Ex) + sgn * get(r, nm, Component::Ey)) * s2;
    let k0 = std::f64::consts::TAU / lam;
    let dz = zpos("b") - zpos("a");
    let index = |ra: num_complex::Complex64, rb: num_complex::Complex64, guess: f64| {
        let mut ph = (rb / ra).arg();
        let e = k0 * guess * dz;
        while ph < e - std::f64::consts::PI {
            ph += std::f64::consts::TAU;
        }
        while ph > e + std::f64::consts::PI {
            ph -= std::f64::consts::TAU;
        }
        ph / (k0 * dz)
    };
    let n_slow = index(proj(&res, "a", slow_sign), proj(&res, "b", slow_sign), np);
    let n_fast = index(proj(&res, "a", fast_sign), proj(&res, "b", fast_sign), nm);
    rep.check("FDTD index, slow eigen-polarisation vs index ellipsoid", n_slow, np, 2e-3);
    rep.check("FDTD index, fast eigen-polarisation vs index ellipsoid", n_fast, nm, 2e-3);
    rep.check("FDTD splitting n_slow - n_fast vs index ellipsoid", n_slow - n_fast, np - nm, 3e-2);
    // the same uniform tensor as a constant off-diagonal medium
    let sim2 = build(false)?;
    let res2 = run(&sim2)?;
    let (a1, a2) = (get(&res, "b", Component::Ey), get(&res2, "b", Component::Ey));
    rep.check_abs("tensor grid vs constant off-diagonal medium (E_y at b, relative)", (a1 - a2).norm() / a2.norm(), 0.0, 1e-5);
    rep.mcells_per_s = res.stats.mcells_per_s;
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cases_pass() {
        for (name, case) in all_cases() {
            let t0 = std::time::Instant::now();
            let r = case(&|sim| lightsim_core::run_cpu(sim)).unwrap();
            print!("{}", r.summary());
            println!("    ({:.2} s)", t0.elapsed().as_secs_f64());
            assert!(r.passed(), "{name} failed");
        }
    }
}

#[cfg(test)]
mod convergence {
    use super::*;
    #[test]
    #[ignore]
    fn statics_convergence() {
        let mut dev = small_tfln();
        dev.sidewall = 90.0;
        dev.box_thickness = 1.5e-6;
        dev.substrate = 0.5e-6;
        dev.air = 2.0e-6;
        dev.ground_width = 3e-6;
        let p_mid = [0.0, 0.45e-6];
        for f in [1.0, 0.5, 0.25] {
            dev.rib_size = 25e-9 * f;
            dev.metal_size = 60e-9 * f;
            dev.max_size = 0.6e-6;
            let sec = dev.section();
            let rf = sec.mesh(1.55e-6, None, None, &[]).unwrap();
            let (sig, gnd) = (rf.tag_of("signal").unwrap(), rf.tag_of("ground1").unwrap());
            let st = statics::solve(&rf, &[(sig, 1.0), (gnd, 0.0)], Outer::Neumann, 2, false).unwrap();
            println!("2-D f={f}: tris {} E {:.6e} C {:.6e}", rf.mesh.n_tris(), st.field_at(&rf.mesh, &[p_mid])[0][0], st.capacitance());
        }
        let sec = dev.section();
        let g = 0.5 * dev.gap;
        for h in [40e-9, 20e-9, 10e-9] {
            let xs = section_lines(&sec, 0, [-g - 0.3e-6, g + 0.3e-6], h, 0.25e-6).unwrap();
            let ys = section_lines(&sec, 1, [-0.2e-6, dev.slab + dev.metal_thickness + 0.2e-6], h, 0.25e-6).unwrap();
            let grid = Grid3 { x: xs, y: ys, z: Grid3::lines(0.0, 0.2e-6, 0.1e-6) };
            let p3 = Problem3::from_section(&sec, &[], grid, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann).unwrap();
            let t0 = std::time::Instant::now();
            let s3 = p3.solve(1e-11, 400_000).unwrap();
            println!("3-D h={h}: it {} ({:.1} s) E {:.6e} C {:.6e}", s3.iterations, t0.elapsed().as_secs_f64(), s3.field_at([p_mid[0], p_mid[1], 0.1e-6])[0], s3.capacitance() / 0.2e-6);
        }
    }
}

#[cfg(test)]
mod gap_fd {
    use super::*;
    #[test]
    #[ignore]
    fn gap_fd_steps() {
        use crate::gradient::{EoProblem, fom_displaced};
        let mut dev = small_tfln();
        dev.gap = 2.4e-6;
        let sec = dev.section();
        let opts = ModeOptions { wavelength: 1.55e-6, polarization: Polarization::Te, window: dev.window(0, 1.0e-6, 1.0e-6, 1.0e-6), size: 0.12e-6, refine: vec![(vec!["rib1".into()], 30e-9)], bend: None, tol: 1e-13 };
        let prob = EoProblem::new(sec, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann, opts).unwrap();
        let p = &tfln_params(&dev)[0];
        for h in [0.25e-9, 1e-9, 4e-9] {
            let fp = fom_displaced(&prob, p, h).unwrap();
            let fm = fom_displaced(&prob, p, -h).unwrap();
            println!("h {h:e}: fd {:.8e}  (overlap fd {:.8e})", (fp.dn_dv - fm.dn_dv) / (2.0 * h), (fp.dn_dv_overlap - fm.dn_dv_overlap) / (2.0 * h));
        }
    }
}

#[cfg(test)]
mod gradient_timing {
    use super::*;
    #[test]
    #[ignore]
    fn gradient_timing() {
        use crate::gradient::{EoProblem, gradient};
        let mut dev = small_tfln();
        dev.gap = 2.4e-6;
        let sec = dev.section();
        let opts = ModeOptions { wavelength: 1.55e-6, polarization: Polarization::Te, window: dev.window(0, 1.0e-6, 1.0e-6, 1.0e-6), size: 0.12e-6, refine: vec![(vec!["rib1".into()], 30e-9)], bend: None, tol: 1e-13 };
        let prob = EoProblem::new(sec, &[("signal", 1.0), ("ground1", 0.0)], Outer::Neumann, opts).unwrap();
        let t0 = std::time::Instant::now();
        let _ = gradient(&prob, &tfln_params(&dev), 1e-10).unwrap();
        println!("total {:.2} s", t0.elapsed().as_secs_f64());
    }
}
