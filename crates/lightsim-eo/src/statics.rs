//! Quasi-static RF field on a 2-D cross-section (finite elements).
//!
//! `-div(eps0 eps_r grad phi) = 0` with Lagrange P2 elements on the
//! cross-section mesh (`lightsim-fem`), conductors held at fixed potentials,
//! an insulating (default) or grounded outer boundary. `eps_r` is the
//! in-plane block of the static permittivity tensor in the simulation frame
//! (exact for a z-invariant problem, where E_z = 0).
//!
//! Validity: quasi-static, i.e. the cross-section is small against the RF
//! wavelength in the media (here micrometres against millimetres) and the
//! field of a travelling-wave electrode is its quasi-TEM field; the field
//! per volt is then frequency independent. Full-wave effects (dispersion of
//! the line, radiation, the internal inductance of the metal) are outside
//! this level of theory.

use crate::section::{EPS0, Meshed};
use anyhow::{Result, bail};
use lightsim_fem::element::{Lagrange, geometry, lagrange_ref_grads};
use lightsim_fem::locate::Locator;
use lightsim_fem::quadrature;
use lightsim_fem::scalar::{Assembled, LinearSolver, ScalarProblem, assemble, solve_steady};
use lightsim_fem::sparse::Csr;
use lightsim_fem::Mesh;

/// Outer boundary of the electrostatic problem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outer {
    /// Zero normal displacement (insulating).
    Neumann,
    /// Held at 0 V.
    Ground,
}

/// A solved electrostatic problem.
pub struct Statics {
    pub space: Lagrange,
    /// Potential (V) at every DOF.
    pub u: Vec<f64>,
    /// Stiffness with eps_r (eps0 not applied).
    pub stiffness: Csr<f64>,
    /// In-plane eps_r per triangle (xx, yy, xy).
    pub eps: Vec<[f64; 3]>,
    /// Dirichlet DOFs and values.
    pub dirichlet: Vec<(usize, f64)>,
}

/// In-plane static permittivity per triangle; `vacuum`: every dielectric
/// replaced by 1 (the air-filled line of the quasi-TEM analysis).
pub fn eps_per_triangle(m: &Meshed, vacuum: bool) -> Vec<[f64; 3]> {
    (0..m.mesh.n_tris())
        .map(|t| {
            let mat = m.material_of_tri(t);
            if vacuum || mat.conductor {
                [1.0, 1.0, 0.0]
            } else {
                let e = &mat.eps_static;
                [e[0][0], e[1][1], 0.5 * (e[0][1] + e[1][0])]
            }
        })
        .collect()
}

/// Assemble the stiffness for given permittivities.
pub fn assemble_stiffness(mesh: &Mesh, eps: &[[f64; 3]], order: usize) -> Result<Assembled> {
    let nt = mesh.n_tris();
    let p = ScalarProblem { order, k: eps.to_vec(), c: vec![0.0; nt], f: vec![0.0; nt], dirichlet: vec![], neumann: vec![], robin: vec![] };
    assemble(mesh, &p)
}

/// Dirichlet values: conductors (by tag) at their potentials, plus the outer boundary.
pub fn dirichlet_values(mesh: &Mesh, space: &Lagrange, potentials: &[(u32, f64)], outer: Outer) -> Vec<(usize, f64)> {
    let mut d = vec![];
    if outer == Outer::Ground {
        for i in space.edge_dofs(mesh, &mesh.boundary_edges()) {
            d.push((i, 0.0));
        }
    }
    for &(tag, v) in potentials {
        for i in space.region_dofs(mesh, &[tag]) {
            d.push((i, v));
        }
    }
    // later entries win on shared DOFs
    let mut last = std::collections::HashMap::new();
    for (k, &(i, _)) in d.iter().enumerate() {
        last.insert(i, k);
    }
    let mut out: Vec<(usize, f64)> = last.values().map(|&k| d[k]).collect();
    out.sort_unstable_by_key(|x| x.0);
    out
}

/// Solve for conductors (tags) at fixed potentials.
pub fn solve(m: &Meshed, potentials: &[(u32, f64)], outer: Outer, order: usize, vacuum: bool) -> Result<Statics> {
    let eps = eps_per_triangle(m, vacuum);
    solve_eps(&m.mesh, eps, potentials, outer, order)
}

pub fn solve_eps(mesh: &Mesh, eps: Vec<[f64; 3]>, potentials: &[(u32, f64)], outer: Outer, order: usize) -> Result<Statics> {
    let a = assemble_stiffness(mesh, &eps, order)?;
    let dirichlet = dirichlet_values(mesh, &a.space, potentials, outer);
    if dirichlet.is_empty() {
        bail!("no conductor and an insulating boundary: the potential is undetermined");
    }
    let u = solve_steady(&a, &dirichlet, false, LinearSolver::Cholesky)?;
    Ok(Statics { space: a.space, u, stiffness: a.stiffness, eps, dirichlet })
}

impl Statics {
    /// E = -grad(phi) (V/m) in triangle `t` at barycentric `l`.
    pub fn field_in(&self, mesh: &Mesh, t: usize, l: &[f64; 3]) -> [f64; 2] {
        let g = geometry(mesh, t, l);
        let rg = lagrange_ref_grads(self.space.order, l);
        let mut e = [0.0; 2];
        for i in 0..self.space.nloc() {
            let c = self.u[self.space.dofs[t][i]];
            let gi = g.grad(&rg[i]);
            e[0] -= c * gi[0];
            e[1] -= c * gi[1];
        }
        e
    }

    /// Field at arbitrary points (exact evaluation of the P2 potential's
    /// gradient in the containing triangle); NaN outside the mesh.
    pub fn field_at(&self, mesh: &Mesh, pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
        use rayon::prelude::*;
        let loc = Locator::new(mesh);
        pts.par_iter()
            .map(|&p| match loc.locate(p) {
                None => [f64::NAN; 2],
                Some((t, l)) => {
                    let l = [l[0].max(0.0), l[1].max(0.0), l[2].max(0.0)];
                    let s = l[0] + l[1] + l[2];
                    self.field_in(mesh, t, &[l[0] / s, l[1] / s, l[2] / s])
                }
            })
            .collect()
    }

    /// Field energy integral `int grad(u) . eps grad(u) dA` (eps_r) over the
    /// triangles with `tags` (all if empty): `eps0` times it is the
    /// capacitance per length of that region's share (per volt squared).
    pub fn energy_integral(&self, mesh: &Mesh, tags: &[u32]) -> f64 {
        let rule = quadrature::triangle(4);
        let mut s = 0.0;
        for t in 0..mesh.n_tris() {
            if !tags.is_empty() && !tags.contains(&mesh.tags[t]) {
                continue;
            }
            let [exx, eyy, exy] = self.eps[t];
            for (l, w) in rule.points.iter().zip(&rule.weights) {
                let g = geometry(mesh, t, l);
                let e = self.field_in(mesh, t, l);
                s += w * 0.5 * g.det * (exx * e[0] * e[0] + eyy * e[1] * e[1] + 2.0 * exy * e[0] * e[1]);
            }
        }
        s
    }

    /// Capacitance per length (F/m) of the excitation with the driven
    /// conductor at 1 V: `eps0 u^T K u`.
    pub fn capacitance(&self) -> f64 {
        let ku = self.stiffness.matvec(&self.u);
        EPS0 * self.u.iter().zip(&ku).map(|(a, b)| a * b).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::section::{Section, Shape};

    /// Parallel-plate capacitor with two dielectric layers against the exact
    /// series capacitance (Neumann sides: the field is exactly uniform).
    #[test]
    fn layered_plates() {
        let (w, d1, d2) = (2e-6, 0.5e-6, 1.0e-6);
        let sec = Section {
            shapes: vec![
                Shape::rect("bot", "Au", [0.0, -0.2e-6, w, 0.0], 0, 0.0),
                Shape::rect("a", "SiO2", [0.0, 0.0, w, d1], 1, 0.0),
                Shape::rect("b", "Si", [0.0, d1, w, d1 + d2], 1, 0.0),
                Shape::rect("top", "Au", [0.0, d1 + d2, w, d1 + d2 + 0.2e-6], 0, 0.0),
            ],
            materials: Default::default(),
            mesh: crate::section::MeshSpec { size: 0.2e-6, ..Default::default() },
        };
        let m = sec.mesh(1.55e-6, None, None, &[]).unwrap();
        let (top, bot) = (m.tag_of("top").unwrap(), m.tag_of("bot").unwrap());
        let s = solve(&m, &[(top, 1.0), (bot, 0.0)], Outer::Neumann, 2, false).unwrap();
        let exact = EPS0 * w / (d1 / 3.9 + d2 / 11.7);
        assert!((s.capacitance() - exact).abs() / exact < 1e-10, "{} {}", s.capacitance(), exact);
        let e = s.field_at(&m.mesh, &[[1e-6, 0.25e-6]])[0];
        let e_exact = 1.0 / (3.9 * (d1 / 3.9 + d2 / 11.7));
        assert!((e[1] + e_exact).abs() / e_exact < 1e-9 && e[0].abs() < 1e-3 * e_exact, "{e:?} {e_exact}");
    }
}
