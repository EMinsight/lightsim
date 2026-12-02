//! Gradients of the electro-optic figure of merit through the whole chain:
//! electrode and waveguide geometry -> RF field -> Pockels coupling ->
//! optical mode.
//!
//! Figure of merit: F = dn_eff/dV, the discrete first-order eigenvalue
//! change of the FEM mode problem `A x = lambda B x` (lambda = beta^2):
//!
//! ```text
//! lambda_V = y^T A_V x / y^T B x,   F = lambda_V / (2 beta k0),
//! ```
//!
//! y the left eigenvector (A is not symmetric in the Nedelec / P1
//! formulation), A_V the operator of the per-volt permittivity change
//! (exactly linear in Delta eps). It equals the Poynting-normalised overlap
//! of [`crate::optics`] to discretisation accuracy and is the exact derivative
//! of the discrete eigenvalue.
//!
//! Shape parameters move straight grid lines (breakpoints) of the
//! cross-section; mesh nodes follow a piecewise-linear displacement field,
//! so the RF mesh and the optical mesh keep their topology. The derivative
//! of the mixed second derivative `lambda_Vp` needs (one solve each)
//! x1 = dx/dV and y1 = dy/dV (bordered systems), and the adjoint of the
//! electrostatic solve, `K lambda_s = g`, g = d(y^T A_V x)/du:
//!
//! ```text
//! lambda_Vp = [ y1^T R_p x + y^T R_p x1 + y^T A_Vp|_u x - lambda_s^T K_p u
//!               - lambda_V y^T B_p x ] / y^T B x,
//! R_p = A_p - lambda_p B - lambda B_p,
//! ```
//!
//! with the matrix derivatives A_p, B_p, K_p and A_Vp|_u (at fixed nodal
//! potential and eigenvectors) from central differences of the assemblies
//! on the displaced meshes (no solves: the semi-analytic adjoint). The cost
//! is independent of the number of parameters apart from those assemblies.
//! The modal loss gradient d(Im beta)/dp = Im(lambda_p / 2 beta) comes with it.

use crate::optics::{self, Mode, ModeOptions};
use crate::section::{Meshed, Section};
use crate::statics::{self, Outer, Statics};
use crate::tensor::{self, Mat3};
use anyhow::{Result, bail};
use lightsim_fem::Mesh;
use lightsim_fem::element::{geometry, lagrange_ref_grads};
use lightsim_fem::linsolve::Direct;
use lightsim_fem::locate::Locator;
use lightsim_fem::quadrature;
use lightsim_fem::sparse::Csr;
use num_complex::Complex64 as C;

/// A shape parameter: grid lines (axis 0 = x, 1 = y; coordinate) that move
/// with the given velocities when the parameter grows by 1.
#[derive(Clone, Debug)]
pub struct ShapeParam {
    pub name: String,
    pub moves: Vec<(usize, f64, f64)>,
}

/// Breakpoints (vertex coordinates of all shapes, clipped to a window) per axis.
fn breakpoints(sec: &Section, window: Option<[f64; 4]>) -> Result<[Vec<f64>; 2]> {
    let mut b: [Vec<f64>; 2] = [vec![], vec![]];
    for s in &sec.shapes {
        for p in s.ring()? {
            for a in 0..2 {
                b[a].push(p[a]);
            }
        }
    }
    if let Some(w) = window {
        for a in 0..2 {
            b[a].retain(|&v| v > w[a] && v < w[a + 2]);
            b[a].push(w[a]);
            b[a].push(w[a + 2]);
        }
    }
    for a in 0..2 {
        b[a].sort_by(|x, y| x.partial_cmp(y).unwrap());
        b[a].dedup_by(|x, y| (*x - *y).abs() < 1e-15);
    }
    Ok(b)
}

/// Velocity of every node of a mesh for a parameter (piecewise linear between breakpoints).
fn velocities(mesh: &Mesh, br: &[Vec<f64>; 2], p: &ShapeParam) -> Vec<[f64; 2]> {
    let mut vel: [Vec<f64>; 2] = [vec![0.0; br[0].len()], vec![0.0; br[1].len()]];
    for &(a, c, v) in &p.moves {
        if let Some(i) = br[a].iter().position(|&b| (b - c).abs() < 1e-13) {
            vel[a][i] = v;
        }
    }
    mesh.nodes
        .iter()
        .map(|q| {
            let mut out = [0.0; 2];
            for a in 0..2 {
                let l = &br[a];
                let x = q[a];
                if x <= l[0] || x >= l[l.len() - 1] {
                    continue;
                }
                let i = (l.partition_point(|&b| b <= x) - 1).min(l.len() - 2);
                let t = (x - l[i]) / (l[i + 1] - l[i]);
                out[a] = (1.0 - t) * vel[a][i] + t * vel[a][i + 1];
            }
            out
        })
        .collect()
}

fn moved(m: &Meshed, vel: &[[f64; 2]], h: f64) -> Meshed {
    let mut mesh = m.mesh.clone();
    for (n, v) in mesh.nodes.iter_mut().zip(vel) {
        n[0] += h * v[0];
        n[1] += h * v[1];
    }
    Meshed { mesh, materials: m.materials.clone(), shape_names: m.shape_names.clone(), material_names: m.material_names.clone() }
}

/// The electro-optic problem whose figure of merit is differentiated.
pub struct EoProblem {
    pub sec: Section,
    pub rf: Meshed,
    /// (conductor tag, potential)
    pub drive: Vec<(u32, f64)>,
    pub outer: Outer,
    pub opts: ModeOptions,
    pub optical: Meshed,
}

impl EoProblem {
    pub fn new(sec: Section, drive: &[(&str, f64)], outer: Outer, opts: ModeOptions) -> Result<EoProblem> {
        if opts.bend.is_some() {
            bail!("gradients: bends are not supported (straight waveguides)");
        }
        let rf = sec.mesh(opts.wavelength, None, None, &[])?;
        let drive = drive.iter().map(|(n, v)| rf.tag_of(n).map(|t| (t, *v))).collect::<Result<Vec<_>>>()?;
        let optical = sec.mesh(opts.wavelength, Some(opts.window), Some(opts.size), &opts.refine)?;
        Ok(EoProblem { sec, rf, drive, outer, opts, optical })
    }
}

/// Free (non-PEC) DOF map of a mode problem.
fn free_map(mode: &Mode) -> (Vec<Option<usize>>, Vec<usize>) {
    let fixed = mode.problem.fixed_dofs(&mode.meshed.mesh);
    let mut map = vec![None; fixed.len()];
    let mut free = vec![];
    for (i, &f) in fixed.iter().enumerate() {
        if !f {
            map[i] = Some(free.len());
            free.push(i);
        }
    }
    (map, free)
}

fn restrict(v: &[C], free: &[usize]) -> Vec<C> {
    free.iter().map(|&i| v[i]).collect()
}

fn bilinear(a: &Csr<C>, y: &[C], x: &[C]) -> C {
    let ax = a.matvec(x);
    y.iter().zip(&ax).map(|(u, v)| u * v).sum()
}

/// Per-volt Delta eps rows (xx, yy, xy, zz) of the optical triangles, the
/// triangle-averaged first-order tensor from RF samples.
fn delta_eps_rows(mode_mesh: &Meshed, rf: &Meshed, st: &Statics) -> Vec<[C; 4]> {
    let mesh = &mode_mesh.mesh;
    let rule = quadrature::triangle(4);
    let loc = Locator::new(&rf.mesh);
    (0..mesh.n_tris())
        .map(|t| {
            let mat = mode_mesh.material_of_tri(t);
            let Some(p) = mat.pockels else { return [C::new(0.0, 0.0); 4] };
            let tri = mesh.tris[t];
            let (mut e, mut ws) = ([0.0; 3], 0.0);
            for (l, w) in rule.points.iter().zip(&rule.weights) {
                let q = [
                    l[0] * mesh.nodes[tri[0]][0] + l[1] * mesh.nodes[tri[1]][0] + l[2] * mesh.nodes[tri[2]][0],
                    l[0] * mesh.nodes[tri[0]][1] + l[1] * mesh.nodes[tri[1]][1] + l[2] * mesh.nodes[tri[2]][1],
                ];
                if let Some((rt, bl)) = loc.locate(q) {
                    let bl = [bl[0].max(0.0), bl[1].max(0.0), bl[2].max(0.0)];
                    let s = bl[0] + bl[1] + bl[2];
                    let f = st.field_in(&rf.mesh, rt, &[bl[0] / s, bl[1] / s, bl[2] / s]);
                    e[0] += w * f[0];
                    e[1] += w * f[1];
                }
                ws += w;
            }
            let e = [e[0] / ws, e[1] / ws, 0.0];
            let d = p.delta_eps_linear(&mat.eps_opt, &e);
            [C::new(d[0][0], 0.0), C::new(d[1][1], 0.0), C::new(0.5 * (d[0][1] + d[1][0]), 0.0), C::new(d[2][2], 0.0)]
        })
        .collect()
}

/// A_V: the operator of the per-volt permittivity change (the epsilon part of
/// the assembly is linear, so A(delta) - A(0) is exact).
fn a_v(mode: &Mode, mesh: &Mesh, rows: Vec<[C; 4]>) -> Result<Csr<C>> {
    let mut p = mode.problem.clone();
    p.eps = rows;
    let (a1, _) = p.assemble(mesh)?;
    p.eps = vec![[C::new(0.0, 0.0); 4]; mesh.n_tris()];
    let (a0, _) = p.assemble(mesh)?;
    Ok(Csr::axpby(C::new(1.0, 0.0), &a1, C::new(-1.0, 0.0), &a0))
}

/// Result of a figure-of-merit evaluation.
pub struct Fom {
    /// dn_eff/dV (discrete eigenvalue derivative).
    pub dn_dv: f64,
    /// Poynting-normalised overlap (for comparison).
    pub dn_dv_overlap: f64,
    pub neff: C,
    /// Modal loss (dB/m) from Im(beta).
    pub loss_db_per_m: f64,
}

/// Evaluate the figure of merit on (possibly displaced) meshes.
fn evaluate(prob: &EoProblem, rf: &Meshed, optical: &Meshed) -> Result<(Fom, Mode, Statics)> {
    let st = statics::solve(rf, &prob.drive, prob.outer, 2, false)?;
    let eps = optics::optical_eps(optical, &optical.materials);
    let n_guess = eps.iter().map(|e| e[0].re.max(e[1].re).max(e[3].re)).fold(1.0, f64::max).sqrt();
    let mode = optics::solve_with(Meshed { mesh: optical.mesh.clone(), materials: optical.materials.clone(), shape_names: optical.shape_names.clone(), material_names: optical.material_names.clone() }, eps, &prob.opts, n_guess)?;
    let (_, free) = free_map(&mode);
    let (a, b) = mode.problem.assemble(&mode.meshed.mesh)?;
    let map = free_map(&mode).0;
    let nf = free.len();
    let (af, bf) = (a.submatrix(&map, nf, &map, nf), b.submatrix(&map, nf, &map, nf));
    let x = restrict(&mode.x, &free);
    let lam = mode.beta * mode.beta;
    let y = left_eigvec(&af, &bf, lam)?;
    let av = a_v(&mode, &mode.meshed.mesh, delta_eps_rows(&mode.meshed, rf, &st))?.submatrix(&map, nf, &map, nf);
    let lam_v = bilinear(&av, &y, &x) / bilinear(&bf, &y, &x);
    let k0 = mode.problem.k0;
    let dn = (lam_v / (2.0 * mode.beta * k0)).re;
    let samples = optics::sample_rf(&mode, &rf.mesh, &st);
    let ov = optics::dneff_first_order(&mode, &samples, optics::TensorTerms::Full).re;
    let fom = Fom { dn_dv: dn, dn_dv_overlap: ov, neff: mode.neff(), loss_db_per_m: mode.loss_db_per_m() };
    Ok((fom, mode, st))
}

/// Left eigenvector of the pencil (A, B) at lambda: inverse iteration with
/// (A - sigma B)^T, sigma a hair away from lambda.
fn left_eigvec(af: &Csr<C>, bf: &Csr<C>, lam: C) -> Result<Vec<C>> {
    Ok(left_eigvec_lu(af, bf, lam)?.0)
}

/// Left eigenvector and the LU of (A - sigma B)^T.
fn left_eigvec_lu(af: &Csr<C>, bf: &Csr<C>, lam: C) -> Result<(Vec<C>, Direct<C>)> {
    let sigma = lam * C::new(1.0 + 1e-9, 0.0);
    let m = Csr::axpby(C::new(1.0, 0.0), af, -sigma, bf).transpose();
    let lu = Direct::lu(&m)?;
    let bt = bf.transpose();
    let n = af.nrows;
    let mut y: Vec<C> = (0..n).map(|i| C::new(1.0 + (i % 7) as f64 * 0.1, 0.3 * ((i % 5) as f64))).collect();
    for _ in 0..4 {
        let rhs = bt.matvec(&y);
        y = lu.solve(&rhs);
        let nrm = y.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        for v in y.iter_mut() {
            *v /= nrm;
        }
    }
    Ok((y, lu))
}

/// Solve `M z = rhs` (M = A - lambda B singular, rhs orthogonal to its left
/// null vector) with `r^T z = 0`, by refinement with the LU of the shifted
/// matrix A - sigma B and an oblique projection along the right null vector
/// `null` (the bordered system without its dense row and column).
fn deflated_solve(lu: &Direct<C>, m: &Csr<C>, rhs: &[C], null: &[C], r: &[C]) -> Vec<C> {
    let n = rhs.len();
    let mut z = vec![C::new(0.0, 0.0); n];
    let rn: C = r.iter().zip(null).map(|(a, b)| a * b).sum();
    for _ in 0..6 {
        let mz = m.matvec(&z);
        let res: Vec<C> = rhs.iter().zip(&mz).map(|(a, b)| a - b).collect();
        let d = lu.solve(&res);
        for (zi, di) in z.iter_mut().zip(&d) {
            *zi += di;
        }
        let c: C = r.iter().zip(&z).map(|(a, b)| a * b).sum::<C>() / rn;
        for (zi, ni) in z.iter_mut().zip(null) {
            *zi -= c * ni;
        }
    }
    z
}

/// Gradient report for one parameter.
#[derive(Clone, Debug)]
pub struct Gradient {
    pub name: String,
    /// d(dn_eff/dV)/dp (1/(V m)).
    pub d_dn_dv: f64,
    /// d(loss)/dp (dB/m per m).
    pub d_loss: f64,
    /// d(Re n_eff)/dp.
    pub d_neff: f64,
}

/// Figure of merit and its adjoint gradient for the parameters.
pub fn gradient(prob: &EoProblem, params: &[ShapeParam], h: f64) -> Result<(Fom, Vec<Gradient>)> {
    let (fom, mode, st) = evaluate(prob, &prob.rf, &prob.optical)?;
    let mesh = &mode.meshed.mesh;
    let (map, free) = free_map(&mode);
    let nf = free.len();
    let sub = |a: &Csr<C>| a.submatrix(&map, nf, &map, nf);
    let (a, b) = mode.problem.assemble(mesh)?;
    let (af, bf) = (sub(&a), sub(&b));
    let x = restrict(&mode.x, &free);
    let lam = mode.beta * mode.beta;
    let (y, lu_t) = left_eigvec_lu(&af, &bf, lam)?;
    let ybx = bilinear(&bf, &y, &x);
    let rows = delta_eps_rows(&mode.meshed, &prob.rf, &st);
    let av = sub(&a_v(&mode, mesh, rows)?);
    let lam_v = bilinear(&av, &y, &x) / ybx;
    let k0 = mode.problem.k0;
    // x1, y1
    let m = Csr::axpby(C::new(1.0, 0.0), &af, -lam, &bf);
    let rv: Vec<C> = av.matvec(&x).iter().zip(bf.matvec(&x)).map(|(p, q)| -(p - lam_v * q)).collect();
    let bx = bf.matvec(&x);
    let bty = bf.transpose().matvec(&y);
    let sigma = lam * C::new(1.0 + 1e-9, 0.0);
    let lu = Direct::lu(&Csr::axpby(C::new(1.0, 0.0), &af, -sigma, &bf))?;
    let x1 = deflated_solve(&lu, &m, &rv, &x, &bty);
    let mt = m.transpose();
    let rvt: Vec<C> = av.transpose().matvec(&y).iter().zip(&bty).map(|(p, q)| -(p - lam_v * q)).collect();
    let y1 = deflated_solve(&lu_t, &mt, &rvt, &y, &bx);
    // adjoint of the electrostatic solve: g = d(y^T A_V x)/du
    let g = sensitivity_to_potential(&mode, &prob.rf, &st, &y, &x, &free)?;
    let lam_s = adjoint_statics(&st, &g)?;
    let br_rf = breakpoints(&prob.sec, None)?;
    // the optical mesh follows the RF mesh's displacement field (window
    // walls included), so optical sample points move with the RF mesh
    let br_opt = breakpoints(&prob.sec, None)?;
    let mut out = vec![];
    for p in params {
        let v_rf = velocities(&prob.rf.mesh, &br_rf, p);
        let v_opt = velocities(&prob.optical.mesh, &br_opt, p);
        // assembly derivatives (central differences, no solves)
        let mut ap_acc: Vec<(Csr<C>, Csr<C>, Csr<C>)> = vec![];
        for s in [1.0, -1.0] {
            let om = moved(&prob.optical, &v_opt, s * h);
            let rm = moved(&prob.rf, &v_rf, s * h);
            let (a2, b2) = mode.problem.assemble(&om.mesh)?;
            // A_V at fixed nodal potential: the same u on the displaced RF mesh
            let st2 = Statics { space: st.space.clone(), u: st.u.clone(), stiffness: st.stiffness.clone(), eps: st.eps.clone(), dirichlet: vec![] };
            let rows2 = delta_eps_rows(&om, &rm, &st2);
            let av2 = a_v(&mode, &om.mesh, rows2)?;
            ap_acc.push((sub(&a2), sub(&b2), sub(&av2)));
        }
        let dmat = |i: usize| -> Csr<C> {
            let (p, q) = match i {
                0 => (&ap_acc[0].0, &ap_acc[1].0),
                1 => (&ap_acc[0].1, &ap_acc[1].1),
                _ => (&ap_acc[0].2, &ap_acc[1].2),
            };
            Csr::axpby(C::new(0.5 / h, 0.0), p, C::new(-0.5 / h, 0.0), q)
        };
        let (ap, bp, avp) = (dmat(0), dmat(1), dmat(2));
        let lam_p = (bilinear(&ap, &y, &x) - lam * bilinear(&bp, &y, &x)) / ybx;
        // R_p = A_p - lam_p B - lam B_p
        let rp = Csr::axpby(C::new(1.0, 0.0), &Csr::axpby(C::new(1.0, 0.0), &ap, -lam_p, &bf), -lam, &bp);
        // K_p u (RF stiffness derivative at fixed u)
        let kp_u = {
            let mut acc = vec![0.0; st.u.len()];
            for (s, w) in [(1.0, 0.5 / h), (-1.0, -0.5 / h)] {
                let rm = moved(&prob.rf, &v_rf, s * h);
                let k2 = statics::assemble_stiffness(&rm.mesh, &st.eps, st.space.order)?.stiffness;
                for (a, v) in acc.iter_mut().zip(k2.matvec(&st.u)) {
                    *a += w * v;
                }
            }
            acc
        };
        let gup: C = -lam_s.iter().zip(&kp_u).map(|(l, k)| l * k).sum::<C>();
        let lam_vp = (bilinear(&rp, &y1, &x) + bilinear(&rp, &y, &x1) + bilinear(&avp, &y, &x) + gup - lam_v * bilinear(&bp, &y, &x)) / ybx;
        let beta = mode.beta;
        let beta_p = lam_p / (2.0 * beta);
        let d_f = lam_vp / (2.0 * beta * k0) - lam_v * beta_p / (2.0 * beta * beta * k0);
        out.push(Gradient {
            name: p.name.clone(),
            d_dn_dv: d_f.re,
            d_loss: 20.0 / std::f64::consts::LN_10 * beta_p.im,
            d_neff: (beta_p / k0).re,
        });
    }
    Ok((fom, out))
}

/// g_i = d(y^T A_V x)/du_i through S_t (the sensitivity of y^T A x to each
/// triangle's permittivity), the Pockels tensor and the RF basis gradients
/// at the optical sample points.
fn sensitivity_to_potential(mode: &Mode, rf: &Meshed, st: &Statics, y: &[C], x: &[C], free: &[usize]) -> Result<Vec<C>> {
    let mesh = &mode.meshed.mesh;
    let n = mode.x.len();
    let mut xf = vec![C::new(0.0, 0.0); n];
    let mut yf = vec![C::new(0.0, 0.0); n];
    for (k, &i) in free.iter().enumerate() {
        xf[i] = x[k];
        yf[i] = y[k];
    }
    let beta = mode.beta;
    let k0 = mode.problem.k0;
    let f = C::new(0.0, -k0 * k0) / beta; // E_z = f zeta
    let ik0 = C::new(0.0, k0);
    let ib = C::new(0.0, 1.0) * beta;
    // per point: (e, zeta, grad zeta) of a DOF vector (no PML, no bend: mu = 1)
    let parts = |v: &[C], t: usize, l: &[f64; 3]| -> ([C; 2], C, [C; 2]) {
        let (e, h) = mode.problem.fields(mesh, t, l, beta, v);
        let ezx = ib * e[0] - ik0 * h[1];
        let ezy = ik0 * h[0] + ib * e[1];
        ([e[0], e[1]], e[2] / f, [ezx / f, ezy / f])
    };
    let rule2 = quadrature::triangle(2);
    let rule4 = quadrature::triangle(4);
    let loc = Locator::new(&rf.mesh);
    let mut g = vec![C::new(0.0, 0.0); st.u.len()];
    for t in 0..mesh.n_tris() {
        let mat = mode.meshed.material_of_tri(t);
        let Some(p) = mat.pockels else { continue };
        // S' (3x3 symmetric): d(y^T A x)/d eps_ab
        let area = mesh.area(t);
        let mut mm = [[C::new(0.0, 0.0); 2]; 2];
        let mut szz = C::new(0.0, 0.0);
        for (l, w) in rule2.points.iter().zip(&rule2.weights) {
            let (ex, zx, _) = parts(&xf, t, l);
            let (ey, zy, gzy) = parts(&yf, t, l);
            let dv = w * area;
            for aa in 0..2 {
                for bb in 0..2 {
                    mm[aa][bb] += (gzy[aa] - ey[aa]) * ex[bb] * dv;
                }
            }
            szz += -k0 * k0 * zy * zx * dv;
        }
        let half = C::new(0.5, 0.0);
        let s3: [[C; 3]; 3] = [[mm[0][0], half * (mm[0][1] + mm[1][0]), C::new(0.0, 0.0)], [half * (mm[0][1] + mm[1][0]), mm[1][1], C::new(0.0, 0.0)], [C::new(0.0, 0.0), C::new(0.0, 0.0), szz]];
        // Q = eps S' eps; c_k = -sum_ij Q_ij r_ijk  (only the real part enters: E_RF real)
        let eps: &Mat3 = &mat.eps_opt;
        let mut q = [[C::new(0.0, 0.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        q[i][j] += eps[i][a] * s3[a][b] * eps[b][j];
                    }
                }
            }
        }
        let full = p.full();
        let mut ck = [C::new(0.0, 0.0); 3];
        for k in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    ck[k] -= q[i][j] * full[i][j][k];
                }
            }
        }
        // E_bar = sum_q w_q E(p_q) / W, E = -sum_i u_i grad N_i
        let tri = mesh.tris[t];
        let ws: f64 = rule4.weights.iter().sum();
        for (l, w) in rule4.points.iter().zip(&rule4.weights) {
            let pt = [
                l[0] * mesh.nodes[tri[0]][0] + l[1] * mesh.nodes[tri[1]][0] + l[2] * mesh.nodes[tri[2]][0],
                l[0] * mesh.nodes[tri[0]][1] + l[1] * mesh.nodes[tri[1]][1] + l[2] * mesh.nodes[tri[2]][1],
            ];
            let Some((rt, bl)) = loc.locate(pt) else { continue };
            let bl = [bl[0].max(0.0), bl[1].max(0.0), bl[2].max(0.0)];
            let s = bl[0] + bl[1] + bl[2];
            let bl = [bl[0] / s, bl[1] / s, bl[2] / s];
            let geo = geometry(&rf.mesh, rt, &bl);
            let rg = lagrange_ref_grads(st.space.order, &bl);
            for i in 0..st.space.nloc() {
                let gi = geo.grad(&rg[i]);
                g[st.space.dofs[rt][i]] += -(w / ws) * (ck[0] * gi[0] + ck[1] * gi[1]);
            }
        }
    }
    let _ = tensor::IDENTITY;
    Ok(g)
}

/// Solve K_ff lambda_s = g_f (Dirichlet DOFs: lambda_s = 0); K is real,
/// g complex (real and imaginary parts solved with one factorisation).
fn adjoint_statics(st: &Statics, g: &[C]) -> Result<Vec<C>> {
    let n = st.u.len();
    let mut fixed = vec![false; n];
    for &(i, _) in &st.dirichlet {
        fixed[i] = true;
    }
    let mut map = vec![None; n];
    let mut free = vec![];
    for i in 0..n {
        if !fixed[i] {
            map[i] = Some(free.len());
            free.push(i);
        }
    }
    let k = st.stiffness.submatrix(&map, free.len(), &map, free.len());
    let lu = match Direct::cholesky(&k) {
        Ok(f) => f,
        Err(_) => Direct::lu(&k)?,
    };
    let re = lu.solve(&free.iter().map(|&i| g[i].re).collect::<Vec<_>>());
    let im = lu.solve(&free.iter().map(|&i| g[i].im).collect::<Vec<_>>());
    let mut out = vec![C::new(0.0, 0.0); n];
    for (k, &i) in free.iter().enumerate() {
        out[i] = C::new(re[k], im[k]);
    }
    Ok(out)
}

/// Figure of merit on meshes displaced by `h` along a parameter (for
/// finite-difference checks: same topology, re-solved).
pub fn fom_displaced(prob: &EoProblem, p: &ShapeParam, h: f64) -> Result<Fom> {
    let br_rf = breakpoints(&prob.sec, None)?;
    // the optical mesh follows the RF mesh's displacement field (window
    // walls included), so optical sample points move with the RF mesh
    let br_opt = breakpoints(&prob.sec, None)?;
    let rm = moved(&prob.rf, &velocities(&prob.rf.mesh, &br_rf, p), h);
    let om = moved(&prob.optical, &velocities(&prob.optical.mesh, &br_opt, p), h);
    Ok(evaluate(prob, &rm, &om)?.0)
}
