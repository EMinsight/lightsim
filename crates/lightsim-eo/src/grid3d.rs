//! Quasi-static RF field in 3-D on the FDTD's rectilinear grid.
//!
//! Finite volumes (box integration) on the same node lines as the optical
//! FDTD grid (`lightsim_core::grid::Grid`): the potential lives on the grid
//! nodes, the field `E = -grad phi` on the cell edges, i.e. exactly at the
//! Yee positions of the FDTD's E components (E_x at (i+1/2, j, k), ...), so
//! the electro-optic permittivity change lands on the optical grid without
//! interpolation. Each cell carries a diagonal static permittivity
//! (eps_x, eps_y, eps_z) in the grid frame or belongs to a conductor; the
//! edge conductance averages the four cells around the edge, weighted by
//! their share of the dual face. Conductor nodes (corners of conductor
//! cells) are fixed; outer faces are insulating (zero normal displacement)
//! or grounded. The symmetric positive definite system is solved by
//! conjugate gradients with a Jacobi preconditioner, matrix free, in
//! parallel.
//!
//! Choice against 3-D finite elements: the grid route shares the FDTD's
//! nodes (no field transfer between meshes), needs no 3-D mesher, is matrix
//! free (memory of eight node arrays) and maps directly onto a GPU later.
//! Its costs: staircased conductor and dielectric edges (resolved by the
//! graded grid), and a diagonal static tensor in the grid frame (crystal
//! cuts with the optic axis along a grid axis; rotated crystals use the 2-D
//! finite-element route, which takes the full in-plane tensor).
//!
//! Validity: quasi-static (structure small against the RF wavelength in the
//! media), as for the 2-D route.

use crate::section::{EPS0, Section, Shape};
use crate::statics::Outer;
use anyhow::{Result, bail};
use rayon::prelude::*;

/// A rectilinear grid (node coordinates, m).
#[derive(Clone, Debug)]
pub struct Grid3 {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
}

impl Grid3 {
    pub fn n(&self) -> [usize; 3] {
        [self.x.len(), self.y.len(), self.z.len()]
    }
    pub fn n_nodes(&self) -> usize {
        self.x.len() * self.y.len() * self.z.len()
    }
    pub fn node(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.y.len() + j) * self.z.len() + k
    }
    pub fn cell(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.y.len() - 1) + j) * (self.z.len() - 1) + k
    }
    pub fn n_cells(&self) -> usize {
        (self.x.len() - 1) * (self.y.len() - 1) * (self.z.len() - 1)
    }
    /// Uniform lines from `a` to `b` with spacing close to `h` (both ends included).
    pub fn lines(a: f64, b: f64, h: f64) -> Vec<f64> {
        let n = ((b - a) / h).round().max(1.0) as usize;
        (0..=n).map(|i| a + (b - a) * i as f64 / n as f64).collect()
    }
    /// Lines through every breakpoint; the interval [a, b] gets spacing at
    /// most `h(midpoint)`.
    pub fn graded(breaks: &[f64], h: &dyn Fn(f64) -> f64) -> Vec<f64> {
        let mut b = breaks.to_vec();
        b.sort_by(|a, c| a.partial_cmp(c).unwrap());
        b.dedup_by(|a, c| (*a - *c).abs() < 1e-15);
        let mut out = vec![b[0]];
        for w in b.windows(2) {
            let n = ((w[1] - w[0]) / h(0.5 * (w[0] + w[1]))).ceil().max(1.0) as usize;
            for i in 1..=n {
                out.push(w[0] + (w[1] - w[0]) * i as f64 / n as f64);
            }
        }
        out
    }
    /// Lines through every breakpoint, uniform within each interval with
    /// spacing at most `h` (keeps material edges on grid lines).
    pub fn lines_through(breaks: &[f64], h: f64) -> Vec<f64> {
        let mut b = breaks.to_vec();
        b.sort_by(|a, c| a.partial_cmp(c).unwrap());
        b.dedup_by(|a, c| (*a - *c).abs() < 1e-15);
        let mut out = vec![b[0]];
        for w in b.windows(2) {
            let n = ((w[1] - w[0]) / h).ceil().max(1.0) as usize;
            for i in 1..=n {
                out.push(w[0] + (w[1] - w[0]) * i as f64 / n as f64);
            }
        }
        out
    }
}

/// A 3-D solid: a cross-section shape extruded over [z0, z1].
#[derive(Clone, Debug)]
pub struct Solid {
    pub shape: Shape,
    pub z: [f64; 2],
}

/// The cells of a 3-D problem.
pub struct Problem3 {
    pub grid: Grid3,
    /// Diagonal static permittivity per cell (grid frame).
    pub eps: Vec<[f64; 3]>,
    /// Conductor index per cell (-1: dielectric).
    pub conductor: Vec<i32>,
    /// Potential of every conductor (V).
    pub potentials: Vec<f64>,
    pub conductor_names: Vec<String>,
    pub outer: Outer,
}

fn point_in(ring: &[[f64; 2]], p: [f64; 2]) -> bool {
    let mut inside = false;
    let n = ring.len();
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

impl Problem3 {
    /// Rasterise a cross-section extruded over the whole grid (`solids`:
    /// further 3-D solids, painted by priority with the section's shapes)
    /// at the cell centres. `drive`: conductor shape names and potentials.
    pub fn from_section(sec: &Section, solids: &[Solid], grid: Grid3, drive: &[(&str, f64)], outer: Outer) -> Result<Problem3> {
        let lam = 1.55e-6; // the static problem does not depend on it
        let mut items: Vec<(Vec<[f64; 2]>, [f64; 2], i32, String, String)> = vec![];
        for s in &sec.shapes {
            items.push((s.ring()?, [f64::NEG_INFINITY, f64::INFINITY], s.priority, s.material.clone(), s.name.clone()));
        }
        for s in solids {
            items.push((s.shape.ring()?, s.z, s.shape.priority, s.shape.material.clone(), s.shape.name.clone()));
        }
        let mut mats = std::collections::HashMap::new();
        for it in &items {
            if !mats.contains_key(&it.3) {
                mats.insert(it.3.clone(), sec.material(&it.3, lam)?);
            }
        }
        let names: Vec<String> = drive.iter().map(|d| d.0.to_string()).collect();
        let [nx, ny, nz] = grid.n();
        let mut eps = vec![[1.0; 3]; grid.n_cells()];
        let mut cond = vec![-1i32; grid.n_cells()];
        for i in 0..nx - 1 {
            for j in 0..ny - 1 {
                let p = [0.5 * (grid.x[i] + grid.x[i + 1]), 0.5 * (grid.y[j] + grid.y[j + 1])];
                let cands: Vec<&(Vec<[f64; 2]>, [f64; 2], i32, String, String)> = items.iter().filter(|it| point_in(&it.0, p)).collect();
                for k in 0..nz - 1 {
                    let zc = 0.5 * (grid.z[k] + grid.z[k + 1]);
                    let best = cands.iter().filter(|it| zc >= it.1[0] && zc <= it.1[1]).min_by_key(|it| it.2);
                    let c = grid.cell(i, j, k);
                    if let Some(it) = best {
                        let m = &mats[&it.3];
                        if m.conductor {
                            cond[c] = names.iter().position(|n| *n == it.4).map(|v| v as i32).unwrap_or(-2);
                        } else {
                            let e = &m.eps_static;
                            if e[0][1].abs() + e[0][2].abs() + e[1][2].abs() > 1e-12 * e[0][0].abs() {
                                bail!("material {}: the 3-D grid statics take a diagonal static tensor in the grid frame", it.3);
                            }
                            eps[c] = [e[0][0], e[1][1], e[2][2]];
                        }
                    }
                }
            }
        }
        if cond.contains(&-2) {
            bail!("a conductor in the structure is not driven: give its potential (floating conductors are not supported)");
        }
        Ok(Problem3 { grid, eps, conductor: cond, potentials: drive.iter().map(|d| d.1).collect(), conductor_names: names, outer })
    }

    /// Edge conductances (eps_r * dual area / length) along each axis, per node
    /// (the edge from the node to its +axis neighbour; 0 past the last node).
    fn conductances(&self) -> [Vec<f64>; 3] {
        let g = &self.grid;
        let [nx, ny, nz] = g.n();
        let h = [
            g.x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>(),
            g.y.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>(),
            g.z.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>(),
        ];
        let mut out: [Vec<f64>; 3] = [vec![0.0; g.n_nodes()], vec![0.0; g.n_nodes()], vec![0.0; g.n_nodes()]];
        for a in 0..3 {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let n = [nx, ny, nz];
            let gref = &mut out[a];
            gref.par_chunks_mut(ny * nz).enumerate().for_each(|(i, row)| {
                for j in 0..ny {
                    for k in 0..nz {
                        let idx = [i, j, k];
                        if idx[a] + 1 >= n[a] {
                            continue;
                        }
                        let mut s = 0.0;
                        // the four cells around the edge: offsets 0 / -1 along b and c
                        for db in 0..2 {
                            for dc in 0..2 {
                                let (ib, ic) = (idx[b] as i64 - db as i64, idx[c] as i64 - dc as i64);
                                if ib < 0 || ic < 0 || ib as usize >= n[b] - 1 || ic as usize >= n[c] - 1 {
                                    continue;
                                }
                                let mut cidx = [0usize; 3];
                                cidx[a] = idx[a];
                                cidx[b] = ib as usize;
                                cidx[c] = ic as usize;
                                let cell = self.grid.cell(cidx[0], cidx[1], cidx[2]);
                                let e = if self.conductor[cell] >= 0 { 1.0 } else { self.eps[cell][a] };
                                s += e * 0.25 * h[b][ib as usize] * h[c][ic as usize];
                            }
                        }
                        row[j * nz + k] = s / h[a][idx[a]];
                    }
                }
            });
        }
        out
    }

    /// Fixed nodes and their potentials (NaN: free).
    fn fixed(&self) -> Vec<f64> {
        let g = &self.grid;
        let [nx, ny, nz] = g.n();
        let mut f = vec![f64::NAN; g.n_nodes()];
        if self.outer == Outer::Ground {
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        if i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1 {
                            f[g.node(i, j, k)] = 0.0;
                        }
                    }
                }
            }
        }
        for i in 0..nx - 1 {
            for j in 0..ny - 1 {
                for k in 0..nz - 1 {
                    let c = self.conductor[g.cell(i, j, k)];
                    if c >= 0 {
                        let v = self.potentials[c as usize];
                        for (di, dj, dk) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)] {
                            f[g.node(i + di, j + dj, k + dk)] = v;
                        }
                    }
                }
            }
        }
        f
    }

    /// The linear system on the grid: edge conductances, fixed-node values
    /// (NaN: free), the right-hand side b = -A_fc x_c and the diagonal.
    pub fn system(&self) -> Result<System3> {
        let g = &self.grid;
        let [_, ny, nz] = g.n();
        let cond = self.conductances();
        let fixed = self.fixed();
        let n = g.n_nodes();
        if fixed.iter().all(|v| v.is_nan()) {
            bail!("no conductor and an insulating boundary: the potential is undetermined");
        }
        let stride = [ny * nz, nz, 1usize];
        let diag: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|m| {
                let mut s = 0.0;
                for a in 0..3 {
                    s += cond[a][m];
                    if m >= stride[a] {
                        s += cond[a][m - stride[a]];
                    }
                }
                s
            })
            .collect();
        let xc: Vec<f64> = fixed.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
        let mut b = vec![0.0; n];
        apply_operator(&cond, &fixed, stride, &xc, &mut b);
        b.par_iter_mut().for_each(|v| *v = -*v);
        Ok(System3 { cond, fixed, b, diag, stride })
    }

    /// Solve to a relative residual `tol` = ||r|| / ||b|| (Jacobi PCG; the
    /// convergence criterion, as the solve is iterative and not time-stepped).
    pub fn solve(&self, tol: f64, max_iter: usize) -> Result<Solution3> {
        let g = &self.grid;
        let sys = self.system()?;
        let n = g.n_nodes();
        let (cond, fixed, b, diag, stride) = (&sys.cond, &sys.fixed, &sys.b, &sys.diag, sys.stride);
        let apply = |x: &[f64], y: &mut [f64], _free_only: bool| apply_operator(cond, fixed, stride, x, y);
        let t0 = std::time::Instant::now();
        // CG on the free nodes (x_f starts at 0)
        let mut x = vec![0.0; n];
        let mut r = b.clone();
        let mut z: Vec<f64> = r.par_iter().zip(diag).map(|(r, d)| if *d > 0.0 { r / d } else { 0.0 }).collect();
        let mut p = z.clone();
        let mut ap = vec![0.0; n];
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.par_chunks(4096).zip(b.par_chunks(4096)).map(|(x, y)| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>()).collect::<Vec<_>>().iter().sum() };
        let bnorm = dot(b, b).sqrt().max(1e-300);
        let mut rz = dot(&r, &z);
        let mut it = 0;
        let mut res = dot(&r, &r).sqrt() / bnorm;
        while it < max_iter && res > tol {
            apply(&p, &mut ap, true);
            let alpha = rz / dot(&p, &ap);
            x.par_iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
            r.par_iter_mut().zip(&ap).for_each(|(r, a)| *r -= alpha * a);
            z.par_iter_mut().zip(r.par_iter().zip(diag)).for_each(|(z, (r, d))| *z = if *d > 0.0 { r / d } else { 0.0 });
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            p.par_iter_mut().zip(&z).for_each(|(p, z)| *p = z + beta * *p);
            it += 1;
            res = dot(&r, &r).sqrt() / bnorm;
        }
        let phi: Vec<f64> = x.iter().zip(fixed).map(|(x, f)| if f.is_nan() { *x } else { *f }).collect();
        let seconds = t0.elapsed().as_secs_f64();
        Ok(Solution3 { grid: g.clone(), phi, iterations: it, residual: res, conductances: sys.cond, seconds, device: "cpu".into() })
    }

    /// The same solve on GPU `ordinal` (CUDA kernels of `kernels/cuda/src/bin/eo_statics.rs`), to the
    /// same relative residual.
    #[cfg(feature = "cuda")]
    pub fn solve_gpu(&self, ordinal: usize, tol: f64, max_iter: usize) -> Result<Solution3> {
        let sys = self.system()?;
        let fixed_u8: Vec<u8> = sys.fixed.iter().map(|v| (!v.is_nan()) as u8).collect();
        let pcg = lightsim_cuda::eo_statics::PcgSystem { g: [&sys.cond[0], &sys.cond[1], &sys.cond[2]], fixed: &fixed_u8, b: &sys.b, diag: &sys.diag, strides: (sys.stride[0] as u64, sys.stride[1] as u64) };
        let r = lightsim_cuda::eo_statics::eo_pcg(ordinal, &pcg, tol, max_iter)?;
        let phi: Vec<f64> = r.x.iter().zip(&sys.fixed).map(|(x, f)| if f.is_nan() { *x } else { *f }).collect();
        Ok(Solution3 { grid: self.grid.clone(), phi, iterations: r.iterations, residual: r.residual, conductances: sys.cond, seconds: r.seconds, device: format!("cuda:{ordinal}") })
    }
}

/// The assembled grid system (see [`Problem3::system`]).
pub struct System3 {
    pub cond: [Vec<f64>; 3],
    pub fixed: Vec<f64>,
    pub b: Vec<f64>,
    pub diag: Vec<f64>,
    pub stride: [usize; 3],
}

/// y = A x on the free nodes (fixed rows give 0).
fn apply_operator(cond: &[Vec<f64>; 3], fixed: &[f64], stride: [usize; 3], x: &[f64], y: &mut [f64]) {
    y.par_iter_mut().enumerate().for_each(|(m, out)| {
        if !fixed[m].is_nan() {
            *out = 0.0;
            return;
        }
        let mut s = 0.0;
        for a in 0..3 {
            let ga = cond[a][m];
            if ga != 0.0 {
                s += ga * (x[m] - x[m + stride[a]]);
            }
            if m >= stride[a] {
                let gb = cond[a][m - stride[a]];
                if gb != 0.0 {
                    s += gb * (x[m] - x[m - stride[a]]);
                }
            }
        }
        *out = s;
    });
}

/// A solved 3-D potential.
pub struct Solution3 {
    pub grid: Grid3,
    pub phi: Vec<f64>,
    pub iterations: usize,
    pub residual: f64,
    conductances: [Vec<f64>; 3],
    /// Wall time of the iterations (s) and the device.
    pub seconds: f64,
    pub device: String,
}

fn locate(lines: &[f64], v: f64) -> (usize, f64) {
    let n = lines.len();
    if v <= lines[0] {
        return (0, 0.0);
    }
    if v >= lines[n - 1] {
        return (n - 2, 1.0);
    }
    let i = lines.partition_point(|&a| a <= v) - 1;
    let i = i.min(n - 2);
    (i, (v - lines[i]) / (lines[i + 1] - lines[i]))
}

/// Integral over [z0, z1] of the piecewise-linear interpolant of the samples
/// `v` at the sorted positions `zs`, constant beyond the ends (as the
/// trilinear lookups clamp there): exact, breakpoints included.
pub fn integrate_linear(zs: &[f64], v: &dyn Fn(usize) -> f64, z0: f64, z1: f64) -> f64 {
    if zs.len() == 1 {
        return v(0) * (z1 - z0);
    }
    let at = |z: f64| {
        let (k, f) = locate(zs, z);
        if f == 0.0 { v(k) } else if f == 1.0 { v(k + 1) } else { (1.0 - f) * v(k) + f * v(k + 1) }
    };
    let (a, b) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
    let mut pts = vec![a];
    pts.extend(zs.iter().copied().filter(|&z| z > a && z < b));
    pts.push(b);
    let mut s = 0.0;
    let mut prev = (pts[0], at(pts[0]));
    for &z in &pts[1..] {
        let cur = (z, at(z));
        s += 0.5 * (cur.0 - prev.0) * (cur.1 + prev.1);
        prev = cur;
    }
    if z0 <= z1 { s } else { -s }
}

/// The lattices of the three E components (E_x at (i+1/2, j, k), ...), for
/// repeated lookups.
pub struct YeeLines {
    pub l: [[Vec<f64>; 3]; 3],
}

impl YeeLines {
    pub fn new(g: &Grid3) -> YeeLines {
        let mid = |l: &[f64]| -> Vec<f64> { l.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect() };
        let lines = [&g.x, &g.y, &g.z];
        let comp = |a: usize| -> [Vec<f64>; 3] {
            let mut ls = [lines[0].clone(), lines[1].clone(), lines[2].clone()];
            ls[a] = mid(lines[a]);
            ls
        };
        YeeLines { l: [comp(0), comp(1), comp(2)] }
    }
}

impl Solution3 {
    /// `int_z0^z1 E dz` at (x, y) (V per volt drive): each component's
    /// trilinear interpolant on its own lattice, integrated exactly along z.
    pub fn field_integral_z(&self, yl: &YeeLines, x: f64, y: f64, z0: f64, z1: f64) -> [f64; 3] {
        let mut e = [0.0; 3];
        for (a, ea) in e.iter_mut().enumerate() {
            let ls = &yl.l[a];
            let (i, fx) = locate(&ls[0], x);
            let (j, fy) = locate(&ls[1], y);
            let w = [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)];
            let v = |k: usize| -> f64 { w.iter().filter(|q| q.2 != 0.0).map(|&(di, dj, wq)| wq * self.edge_field(a, i + di, j + dj, k)).sum() };
            *ea = integrate_linear(&ls[2], &v, z0, z1);
        }
        e
    }

    /// E_a on the Yee edge of axis `a` starting at node (i, j, k).
    pub fn edge_field(&self, a: usize, i: usize, j: usize, k: usize) -> f64 {
        let g = &self.grid;
        let m = g.node(i, j, k);
        let (o, h) = match a {
            0 => (g.node(i + 1, j, k), g.x[i + 1] - g.x[i]),
            1 => (g.node(i, j + 1, k), g.y[j + 1] - g.y[j]),
            _ => (g.node(i, j, k + 1), g.z[k + 1] - g.z[k]),
        };
        -(self.phi[o] - self.phi[m]) / h
    }

    /// Field at a point: each component trilinearly interpolated on its own
    /// Yee lattice (E_x at edge midpoints along x and nodes along y, z, ...).
    pub fn field_at(&self, p: [f64; 3]) -> [f64; 3] {
        let g = &self.grid;
        let mid = |l: &[f64]| -> Vec<f64> { l.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect() };
        let lines = [&g.x, &g.y, &g.z];
        let mut e = [0.0; 3];
        for a in 0..3 {
            let mut ls: [Vec<f64>; 3] = [lines[0].clone(), lines[1].clone(), lines[2].clone()];
            ls[a] = mid(lines[a]);
            let (i, fx) = locate(&ls[0], p[0]);
            let (j, fy) = locate(&ls[1], p[1]);
            let (k, fz) = locate(&ls[2], p[2]);
            let mut s = 0.0;
            for (di, wx) in [(0, 1.0 - fx), (1, fx)] {
                for (dj, wy) in [(0, 1.0 - fy), (1, fy)] {
                    for (dk, wz) in [(0, 1.0 - fz), (1, fz)] {
                        let w = wx * wy * wz;
                        if w != 0.0 {
                            s += w * self.edge_field(a, i + di, j + dj, k + dk);
                        }
                    }
                }
            }
            e[a] = s;
        }
        e
    }

    /// Stored energy as a capacitance (F) for a 1 V excitation:
    /// `eps0 sum_edges G (dphi)^2`.
    pub fn capacitance(&self) -> f64 {
        let g = &self.grid;
        let [_, ny, nz] = g.n();
        let stride = [ny * nz, nz, 1usize];
        let mut s = 0.0;
        for a in 0..3 {
            for m in 0..g.n_nodes() {
                let c = self.conductances[a][m];
                if c != 0.0 {
                    let d = self.phi[m + stride[a]] - self.phi[m];
                    s += c * d * d;
                }
            }
        }
        EPS0 * s
    }
}

/// Grid lines through the breakpoints of a section, fine (`h_fine`) inside
/// `fine` = [x0, x1] (or [y0, y1]) and coarse (`h_coarse`) outside.
pub fn section_lines(sec: &Section, axis: usize, fine: [f64; 2], h_fine: f64, h_coarse: f64) -> Result<Vec<f64>> {
    let b = sec.bounds()?;
    let mut br = vec![b[axis], b[axis + 2], fine[0], fine[1]];
    for s in &sec.shapes {
        for p in s.ring()? {
            if p[axis] > b[axis] && p[axis] < b[axis + 2] {
                br.push(p[axis]);
            }
        }
    }
    Ok(Grid3::graded(&br, &|v| if v >= fine[0] && v <= fine[1] { h_fine } else { h_coarse }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::section::{MeshSpec, Section, Shape};

    #[test]
    fn integral_along_z() {
        let zs = [0.0, 1.0, 3.0];
        let v = |k: usize| [2.0, 4.0, 0.0][k];
        // exact: 0..1 trapezoid 3, 1..3 trapezoid 4; beyond the ends constant
        assert!((integrate_linear(&zs, &v, 0.0, 3.0) - 7.0).abs() < 1e-14);
        assert!((integrate_linear(&zs, &v, -1.0, 0.5) - (2.0 + 0.5 * 0.5 * (2.0 + 3.0))).abs() < 1e-14);
        assert!((integrate_linear(&zs, &v, 3.0, 0.0) + 7.0).abs() < 1e-14);
        assert!((integrate_linear(&[1.0], &|_| 2.5, 0.0, 2.0) - 5.0).abs() < 1e-14);
    }

    #[test]
    fn layered_plates_3d() {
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
        let s = p.solve(1e-12, 10000).unwrap();
        let exact = EPS0 * w * w / (d1 / 3.9 + d2 / 11.7);
        assert!((s.capacitance() - exact).abs() / exact < 1e-9, "{} {}", s.capacitance(), exact);
        let e = s.field_at([0.5e-6, 0.25e-6, 0.5e-6]);
        let e_exact = 1.0 / (3.9 * (d1 / 3.9 + d2 / 11.7));
        assert!((e[1] + e_exact).abs() / e_exact < 1e-9, "{e:?}");
        // the field is uniform along z: its integral is E times the length
        let yl = YeeLines::new(&s.grid);
        let ez = s.field_integral_z(&yl, 0.5e-6, 0.25e-6, 0.1e-6, 0.8e-6);
        assert!((ez[1] + 0.7e-6 * e_exact).abs() / (0.7e-6 * e_exact) < 1e-9, "{ez:?}");
    }
}
