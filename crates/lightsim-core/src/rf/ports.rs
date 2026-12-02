//! Lumped ports: geometry on the grid, the resistive source in the E update,
//! and the port quantities (V, I, Z, power waves, S-parameters) from the
//! frequency-domain monitors the port adds.
//!
//! **Discretisation.** The port's edges are the E samples along its axis in
//! the gap; edges at the same transverse position form a column (a series
//! chain), the columns are in parallel. Column `c` gets the conductance
//! `G_c = (w_c / W) / R` (`w_c` its share of the port's width or area), shared
//! by its edges as a conductivity `sigma_e = G_c L / A_e` (`L` the gap length,
//! `A_e` the dual face of the edge), and the source adds the current density
//! `G_c V_s / A_e` to Ampere's law of each edge, semi-implicitly with the
//! conductivity:
//!
//! ```text
//! eps0 eps (E^{n+1} - E^n) / dt = curl H - sigma_e (E^{n+1} + E^n) / 2 - s G_c V_s^{n+1/2} / A_e
//! ```
//!
//! (`s` = +1 when the positive terminal is at the upper end of the gap). With
//! `V = -s sum E l` along a column this is the circuit `I = (V_s - V) / R` of
//! a Thevenin source per column.
//!
//! **Measurement.** `V` is the width-weighted mean over the columns of
//! `-s sum_e E_e l_e`; `I` is the total current through the faces of the
//! middle row of edges, `s sum (curl H)_axis A_e`, from the H samples around
//! them. The frequency-domain monitors sample H half a time step before E
//! and correct the phase for it, so `V` and `I` refer to the same instant.
//! The current is the total (conduction and displacement) current through the
//! row; the gap's own capacitance belongs to the port, not to the structure.

use crate::constants::ETA0;
use crate::grid::{Component, Grid};
use crate::results::Results;
use anyhow::{Result, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::LumpedPort;

/// A port's edges on the grid (global indices).
#[derive(Clone, Debug, PartialEq)]
pub struct PortGeometry {
    pub axis: usize,
    /// Cyclic transverse axes (t1, t2) = (axis + 1, axis + 2) mod 3.
    pub t: [usize; 2],
    /// Index range of the edges along the axis, `[lo, hi)`.
    pub ia: (usize, usize),
    /// Node index ranges along t1 and t2, `[lo, hi)`.
    pub it: [(usize, usize); 2],
    /// Whether the port spans a width along t1 / t2 (else a single line).
    pub wide: [bool; 2],
    /// Gap length (m): sum of the edge lengths of a column.
    pub length: f64,
}

impl PortGeometry {
    pub fn new(grid: &Grid, p: &LumpedPort) -> Result<PortGeometry> {
        let a = p.axis;
        let t = [(a + 1) % 3, (a + 2) % 3];
        let tol = 1e-6 * grid.min_cell_size().iter().cloned().fold(f64::INFINITY, f64::min);
        let n = grid.n();
        let ca = Component::e(a);
        let sel = |ax: usize, half: bool| -> (usize, usize) {
            let pos = |i: usize| if half { grid.center(ax, i) } else { grid.node(ax, i) };
            let cnt = n[ax];
            let mut lo = usize::MAX;
            let mut hi = 0;
            for i in 0..cnt {
                let x = pos(i);
                if x >= p.min[ax] - tol && x <= p.max[ax] + tol {
                    lo = lo.min(i);
                    hi = i + 1;
                }
            }
            if lo == usize::MAX {
                let c = 0.5 * (p.min[ax] + p.max[ax]);
                let i = if half { grid.cell_index(ax, c) } else { grid.nearest_node(ax, c) };
                (i, i + 1)
            } else {
                (lo, hi)
            }
        };
        let ia = sel(a, true);
        let it = [sel(t[0], false), sel(t[1], false)];
        let wide = [p.max[t[0]] > p.min[t[0]] + tol, p.max[t[1]] > p.min[t[1]] + tol];
        for q in 0..2 {
            if it[q].0 == 0 || it[q].1 >= n[t[q]] {
                bail!("port '{}' touches the domain boundary across its axis: move it at least one cell inside", p.name);
            }
        }
        if ia.0 == 0 && ca.is_half(a) && ia.1 >= n[a] {
            bail!("port '{}' fills the whole domain along its axis", p.name);
        }
        let length = (ia.0..ia.1).map(|i| grid.cell_size(a, i)).sum();
        Ok(PortGeometry { axis: a, t, ia, it, wide, length })
    }

    /// Dual cell size along `ax` at node `i`.
    pub fn dual(grid: &Grid, ax: usize, i: usize) -> f64 {
        let e = grid.edges(ax);
        let n = e.len() - 1;
        let lo = if i == 0 { e[0] } else { 0.5 * (e[i - 1] + e[i]) };
        let hi = if i >= n { e[n] } else { 0.5 * (e[i] + e[i + 1]) };
        // (a node on a domain face: the mirrored half cell, as the update's
        // dual spacing has it)
        let d = hi - lo;
        if i == 0 || i >= n { 2.0 * d } else { d }
    }

    /// The columns: transverse node indices `(j1, j2)` and the weight of
    /// each (its share of the width or area; the weights sum to 1).
    pub fn columns(&self, grid: &Grid) -> Vec<([usize; 2], f64)> {
        let mut out = vec![];
        for j1 in self.it[0].0..self.it[0].1 {
            for j2 in self.it[1].0..self.it[1].1 {
                let mut w = 1.0;
                if self.wide[0] {
                    w *= Self::dual(grid, self.t[0], j1);
                }
                if self.wide[1] {
                    w *= Self::dual(grid, self.t[1], j2);
                }
                out.push(([j1, j2], w));
            }
        }
        let tot: f64 = out.iter().map(|c| c.1).sum();
        for c in out.iter_mut() {
            c.1 /= tot;
        }
        out
    }

    /// Dual face area of an edge at transverse nodes `(j1, j2)`.
    pub fn face(&self, grid: &Grid, j: [usize; 2]) -> f64 {
        Self::dual(grid, self.t[0], j[0]) * Self::dual(grid, self.t[1], j[1])
    }

    /// Global index of the edge `ia` along the axis at transverse nodes `j`.
    pub fn index(&self, ia: usize, j: [usize; 2]) -> [usize; 3] {
        let mut g = [0usize; 3];
        g[self.axis] = ia;
        g[self.t[0]] = j[0];
        g[self.t[1]] = j[1];
        g
    }

    /// Middle row of the gap (the row whose current is measured).
    pub fn mid(&self) -> usize {
        (self.ia.0 + self.ia.1 - 1) / 2
    }

    /// Box of the voltage monitor (the port's edges).
    pub fn v_box(&self, grid: &Grid) -> ([f64; 3], [f64; 3]) {
        let mut mn = [0.0; 3];
        let mut mx = [0.0; 3];
        mn[self.axis] = grid.center(self.axis, self.ia.0);
        mx[self.axis] = grid.center(self.axis, self.ia.1 - 1);
        for q in 0..2 {
            mn[self.t[q]] = grid.node(self.t[q], self.it[q].0);
            mx[self.t[q]] = grid.node(self.t[q], self.it[q].1 - 1);
        }
        (mn, mx)
    }

    /// Box and components of the current monitor (H around the middle row).
    pub fn i_box(&self, grid: &Grid) -> ([f64; 3], [f64; 3], Vec<Component>) {
        let mut mn = [0.0; 3];
        let mut mx = [0.0; 3];
        let m = self.mid();
        mn[self.axis] = grid.center(self.axis, m);
        mx[self.axis] = mn[self.axis];
        for q in 0..2 {
            mn[self.t[q]] = grid.center(self.t[q], self.it[q].0 - 1);
            mx[self.t[q]] = grid.center(self.t[q], self.it[q].1 - 1);
        }
        (mn, mx, vec![Component::h(self.t[0]), Component::h(self.t[1])])
    }

    /// A point inside the gap.
    pub fn center(&self, grid: &Grid) -> [f64; 3] {
        let mut c = [0.0; 3];
        c[self.axis] = grid.center(self.axis, self.mid());
        for q in 0..2 {
            c[self.t[q]] = grid.node(self.t[q], (self.it[q].0 + self.it[q].1 - 1) / 2);
        }
        c
    }
}

/// What the plan keeps of a port for the post-processing.
#[derive(Clone, Debug, PartialEq)]
pub struct PortPlan {
    pub port: LumpedPort,
    pub geom: PortGeometry,
}

/// Port quantities over frequency (peak phasors of the frequency-domain
/// monitors: spectral densities, V s and A s; ratios are those of the
/// harmonic fields).
#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq)]
pub struct PortResult {
    pub freqs: Vec<f64>,
    /// Reference impedance (ohms).
    pub resistance: f64,
    pub excited: bool,
    pub v_re: Vec<f64>,
    pub v_im: Vec<f64>,
    pub i_re: Vec<f64>,
    pub i_im: Vec<f64>,
    /// Input impedance Z = V / I (ohms).
    pub z_re: Vec<f64>,
    pub z_im: Vec<f64>,
    /// Power waves a = (V + R I) / (2 sqrt R), b = (V - R I) / (2 sqrt R).
    pub a_re: Vec<f64>,
    pub a_im: Vec<f64>,
    pub b_re: Vec<f64>,
    pub b_im: Vec<f64>,
    /// b of this port over a of the excited port of the run (S_ij, j the
    /// excited port; S11 for the excited port itself). Empty unless exactly
    /// one port is excited.
    #[serde(default)]
    pub s_re: Vec<f64>,
    #[serde(default)]
    pub s_im: Vec<f64>,
    /// Power accepted by the structure Re(V I*) / 2 and power incident on it
    /// |a|^2 / 2 (spectral densities, W s^2).
    pub accepted_power: Vec<f64>,
    pub incident_power: Vec<f64>,
}

impl PortResult {
    fn c(re: &[f64], im: &[f64], i: usize) -> Complex64 {
        Complex64::new(re[i], im[i])
    }
    pub fn v(&self, i: usize) -> Complex64 {
        Self::c(&self.v_re, &self.v_im, i)
    }
    pub fn i(&self, i: usize) -> Complex64 {
        Self::c(&self.i_re, &self.i_im, i)
    }
    pub fn z(&self, i: usize) -> Complex64 {
        Self::c(&self.z_re, &self.z_im, i)
    }
    pub fn a(&self, i: usize) -> Complex64 {
        Self::c(&self.a_re, &self.a_im, i)
    }
    pub fn b(&self, i: usize) -> Complex64 {
        Self::c(&self.b_re, &self.b_im, i)
    }
    /// S11 = b / a of this port.
    pub fn s11(&self, i: usize) -> Complex64 {
        self.b(i) / self.a(i)
    }
    /// Voltage standing-wave ratio (1 + |S11|) / (1 - |S11|).
    pub fn vswr(&self, i: usize) -> f64 {
        let g = self.s11(i).norm();
        (1.0 + g) / (1.0 - g).max(1e-300)
    }
}

/// Voltage and current of a port from the results of a run.
pub fn port_vi(grid: &Grid, pp: &PortPlan, res: &Results) -> Result<(Vec<Complex64>, Vec<Complex64>)> {
    let p = &pp.port;
    let g = &pp.geom;
    let (vn, inm) = p.monitor_names();
    let (Some(dv), Some(di)) = (res.dft.get(&vn), res.dft.get(&inm)) else { bail!("port '{}': its monitors are missing from the results", p.name) };
    let ea = dv.field(Component::e(g.axis)).ok_or_else(|| anyhow::anyhow!("port '{}': no E along the gap", p.name))?;
    let h1 = di.field(Component::h(g.t[0])).ok_or_else(|| anyhow::anyhow!("port '{}': no H", p.name))?;
    let h2 = di.field(Component::h(g.t[1])).ok_or_else(|| anyhow::anyhow!("port '{}': no H", p.name))?;
    let at = |f: &crate::results::ComplexField, fi: usize, gi: [usize; 3]| -> Result<Complex64> {
        let o = f.origin;
        let d = f.dims;
        let l = [gi[0].wrapping_sub(o[0]), gi[1].wrapping_sub(o[1]), gi[2].wrapping_sub(o[2])];
        if l[0] >= d[1] || l[1] >= d[2] || l[2] >= d[3] {
            bail!("port '{}': sample {gi:?} outside its monitor box (origin {o:?}, dims {d:?})", p.name);
        }
        Ok(f.at(fi, l[0], l[1], l[2]))
    };
    let s = p.sign();
    let cols = g.columns(grid);
    let half = super::broken("half_step");
    let nf = p.freqs.len();
    let mut v = vec![Complex64::new(0.0, 0.0); nf];
    let mut cur = vec![Complex64::new(0.0, 0.0); nf];
    let m = g.mid();
    for fi in 0..nf {
        for (j, w) in &cols {
            let mut vc = Complex64::new(0.0, 0.0);
            for ia in g.ia.0..g.ia.1 {
                vc += at(ea, fi, g.index(ia, *j))? * grid.cell_size(g.axis, ia);
            }
            v[fi] += -s * vc * *w;
            // current through the face of the middle-row edge: H_t2 differences
            // along t1 times the dual size along t2, minus H_t1 differences along t2
            let d1 = PortGeometry::dual(grid, g.t[0], j[0]);
            let d2 = PortGeometry::dual(grid, g.t[1], j[1]);
            let mut lo = g.index(m, *j);
            lo[g.t[0]] -= 1;
            let h2a = at(h2, fi, g.index(m, *j))?;
            let h2b = at(h2, fi, lo)?;
            let mut lo2 = g.index(m, *j);
            lo2[g.t[1]] -= 1;
            let h1a = at(h1, fi, g.index(m, *j))?;
            let h1b = at(h1, fi, lo2)?;
            cur[fi] += s * ((h2a - h2b) * d2 - (h1a - h1b) * d1) / ETA0;
        }
        if half {
            cur[fi] *= Complex64::from_polar(1.0, std::f64::consts::PI * p.freqs[fi] * res.dt);
        }
    }
    Ok((v, cur))
}

/// Port results of a run (all ports of the plan).
pub fn port_results(grid: &Grid, ports: &[PortPlan], res: &Results) -> Result<BTreeMap<String, PortResult>> {
    let mut out = BTreeMap::new();
    let mut waves: Vec<(String, Vec<Complex64>, Vec<Complex64>)> = vec![];
    for pp in ports {
        let (v, i) = port_vi(grid, pp, res)?;
        let r = pp.port.resistance;
        let sr = r.sqrt();
        let mut pr = PortResult { freqs: pp.port.freqs.clone(), resistance: r, excited: pp.port.excite, ..Default::default() };
        let mut aa = vec![];
        let mut bb = vec![];
        for k in 0..v.len() {
            let z = v[k] / i[k];
            let a = (v[k] + r * i[k]) / (2.0 * sr);
            let b = (v[k] - r * i[k]) / (2.0 * sr);
            pr.v_re.push(v[k].re);
            pr.v_im.push(v[k].im);
            pr.i_re.push(i[k].re);
            pr.i_im.push(i[k].im);
            pr.z_re.push(z.re);
            pr.z_im.push(z.im);
            pr.a_re.push(a.re);
            pr.a_im.push(a.im);
            pr.b_re.push(b.re);
            pr.b_im.push(b.im);
            pr.accepted_power.push(0.5 * (v[k] * i[k].conj()).re);
            pr.incident_power.push(0.5 * a.norm_sqr());
            aa.push(a);
            bb.push(b);
        }
        waves.push((pp.port.name.clone(), aa, bb));
        out.insert(pp.port.name.clone(), pr);
    }
    let excited: Vec<&PortPlan> = ports.iter().filter(|p| p.port.excite).collect();
    if excited.len() == 1 {
        let ex = &excited[0].port;
        let ae = waves.iter().find(|w| w.0 == ex.name).unwrap().1.clone();
        for (name, _, b) in &waves {
            let pr = out.get_mut(name).unwrap();
            let fx = &ex.freqs;
            for (k, f) in pr.freqs.clone().iter().enumerate() {
                // the excited port's a at the same frequency (matched by value)
                let Some(ke) = fx.iter().position(|x| (x - f).abs() <= 1e-9 * f.abs()) else {
                    pr.s_re.push(f64::NAN);
                    pr.s_im.push(f64::NAN);
                    continue;
                };
                let s = b[k] / ae[ke];
                pr.s_re.push(s.re);
                pr.s_im.push(s.im);
            }
        }
    }
    Ok(out)
}

/// Assemble the N x N scattering matrix from N runs, run `j` exciting port
/// `names[j]`: `S[f][i][j] = b_i / a_j`, row-major `[freq][i][j]` complex.
pub fn s_matrix(names: &[String], runs: &[BTreeMap<String, PortResult>]) -> Result<Vec<Vec<Vec<Complex64>>>> {
    let n = names.len();
    if runs.len() != n {
        bail!("s_matrix: {} runs for {} ports", runs.len(), n);
    }
    let nf = runs[0].get(&names[0]).map(|p| p.freqs.len()).unwrap_or(0);
    let mut s = vec![vec![vec![Complex64::new(0.0, 0.0); n]; n]; nf];
    for (j, run) in runs.iter().enumerate() {
        let aj = run.get(&names[j]).ok_or_else(|| anyhow::anyhow!("run {j} has no port '{}'", names[j]))?;
        if !aj.excited {
            bail!("s_matrix: run {j} does not excite port '{}'", names[j]);
        }
        for (i, ni) in names.iter().enumerate() {
            let pi = run.get(ni).ok_or_else(|| anyhow::anyhow!("run {j} has no port '{ni}'"))?;
            for f in 0..nf {
                s[f][i][j] = pi.b(f) / aj.a(f);
            }
        }
    }
    Ok(s)
}
