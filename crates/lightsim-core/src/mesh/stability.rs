//! Largest stable time step of a graded mesh (the opt-in rules of
//! [`TimeStepRule`]).
//!
//! The leapfrog update is stable when `(c dt / 2)^2 lambda_max <= 1`,
//! `lambda_max` the largest eigenvalue of the operator that maps E to E in
//! one double step, `M_eps^{-1} C_h M_mu^{-1} C_e` (curl of E with the
//! primal spacings, curl of H with the dual ones, divided by the relative
//! permittivity and permeability of each sample). The default rule bounds it
//! by `4 sum_a 1 / dmin_a^2`, `dmin_a` the smallest cell along axis `a`: the
//! limit of a uniform grid of the smallest cells, which a graded mesh, whose
//! smallest cells sit next to larger ones, never reaches (the exact step of
//! the meshes of `benchmarks/mesh/cfl.py` is 1.14 to 1.29 times the default
//! on gradings 1.1 to 2, and 4.4 times next to a sliver).
//!
//! Both opt-in rules are upper bounds of `lambda_max`, so they are as safe as
//! the default:
//!
//! 1. the curl-curl operator is bounded by the vector Laplacian
//!    (`C^T C <= C^T C + G G^T`, the divergence part is positive), and on a
//!    rectilinear grid that Laplacian splits, component by component, into a
//!    sum of one-dimensional second differences along the three axes (the
//!    eigenvalues add): the difference operators of different axes commute
//!    on a tensor grid, graded or not;
//! 2. along an axis a component sits on the nodes (primal) or on the cell
//!    centres (dual); Gershgorin's theorem bounds the 1-D operator by its
//!    largest row sum: `4 / (h_{i-1} h_i)` at node `i`, `(2 / h_i) (1 /
//!    hd_i + 1 / hd_{i+1})` at the centre of cell `i` (`hd` the distance
//!    between neighbouring centres), with the cells beyond the region's ends
//!    taken from the other end (periodic) or mirrored, which only raises
//!    the sums;
//! 3. [`TimeStepRule::Graded`]: `lambda_max <= max over the components of
//!    sum_a mu_a`, `mu_a` the largest eigenvalue of the 1-D operator along
//!    `a` (a symmetric tridiagonal matrix after scaling by the cell sizes:
//!    computed from above by bisection on its Sturm count, on the chain of
//!    the region's nodes or cells with one mirrored cell beyond each end,
//!    which the update's boundaries can only lower; Gershgorin rows on a
//!    periodic axis), every sample in vacuum (relative permittivity and
//!    permeability 1, as the default rule assumes);
//!    [`TimeStepRule::Media`]: per E sample, the sum of its rows along the
//!    three axes divided by its permittivity along the component (the
//!    sub-pixel average the update uses) and by the smallest permeability of
//!    the scene: Gershgorin's theorem on `M_eps^{-1} L`, row by row, after
//!    `M_mu^{-1} <= 1 / mu_min`. Perfect conductors hold their samples, which
//!    removes their rows. When every medium has a permittivity and a
//!    permeability of at least 1 the `Graded` bound holds too, and the
//!    larger of the two steps is taken.
//!
//! Where a scene has updates whose own stability depends on the step in
//! other ways (dispersive poles, conducting sheets, surface impedances,
//! conformal metal), the rules give way to the default ([`fallback`]).

use crate::constants::C0;
use crate::grid::{Component, Grid};
use crate::materials::Medium;
use crate::spec::Simulation;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// How the Courant step of the grid is found (`Simulation::time_step_rule`;
/// the time step is `courant` times it, lowered further by dispersive poles
/// and sheets).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TimeStepRule {
    /// `1 / (c sqrt(sum_a 1 / dmin_a^2))`, `dmin_a` the smallest cell along
    /// axis `a` (the default).
    #[default]
    SmallestCells,
    /// The bound of the actual mesh: along each axis the largest eigenvalue
    /// of the second differences on its nodes and cell centres, which counts
    /// the neighbours of the smallest cells (module notes).
    Graded,
    /// As `Graded`, per field sample and divided by the sample's
    /// permittivity: small cells inside a dense medium (a silicon guide meshed
    /// for its wavelength) no longer set the step of the whole grid.
    Media,
}

impl TimeStepRule {
    pub fn is_default(&self) -> bool {
        *self == TimeStepRule::SmallestCells
    }
}

/// Row sums of the 1-D second differences along `axis`: at the nodes
/// `0..=n` (primal; node `n` is the region's far end) and at the centres of
/// the cells `0..n` (dual).
pub fn axis_rows(grid: &Grid, axis: usize, periodic: bool) -> (Vec<f64>, Vec<f64>) {
    let e = grid.edges(axis);
    let n = e.len() - 1;
    let h: Vec<f64> = e.windows(2).map(|w| w[1] - w[0]).collect();
    // the cell at index i, beyond the ends from the other end or mirrored
    let cell = |i: isize| -> f64 {
        if i < 0 {
            if periodic { h[n - 1] } else { h[0] }
        } else if i as usize >= n {
            if periodic { h[0] } else { h[n - 1] }
        } else {
            h[i as usize]
        }
    };
    let primal: Vec<f64> = (0..=n as isize).map(|i| 4.0 / (cell(i - 1) * cell(i))).collect();
    let dual: Vec<f64> = (0..n as isize)
        .map(|i| {
            let (hm, h0, hp) = (cell(i - 1), cell(i), cell(i + 1));
            (2.0 / h0) * (2.0 / (hm + h0) + 2.0 / (h0 + hp))
        })
        .collect();
    (primal, dual)
}

/// Largest eigenvalue of a symmetric tridiagonal matrix (diagonal `d`,
/// off-diagonal `e`), from above: bisection on the Sturm count between 0
/// and the Gershgorin bound, the upper end of the final interval (relative
/// width 1e-12) plus 1e-9 of it for the rounding of the count.
pub fn tridiagonal_max(d: &[f64], e: &[f64]) -> f64 {
    let n = d.len();
    if n == 0 {
        return 0.0;
    }
    let mut hi = 0.0f64;
    for i in 0..n {
        let r = d[i] + if i > 0 { e[i - 1].abs() } else { 0.0 } + if i + 1 < n { e[i].abs() } else { 0.0 };
        hi = hi.max(r);
    }
    // eigenvalues below x
    let below = |x: f64| -> usize {
        let mut cnt = 0;
        let mut q = d[0] - x;
        if q < 0.0 {
            cnt += 1;
        }
        for i in 1..n {
            let qp = if q == 0.0 { f64::EPSILON * hi.max(1e-300) } else { q };
            q = (d[i] - x) - e[i - 1] * e[i - 1] / qp;
            if q < 0.0 {
                cnt += 1;
            }
        }
        cnt
    };
    let mut lo = 0.0f64;
    let mut up = hi * (1.0 + 1e-12);
    while up - lo > 1e-12 * up {
        let mid = 0.5 * (lo + up);
        if below(mid) >= n { up = mid } else { lo = mid }
    }
    up * (1.0 + 1e-9)
}

/// Largest eigenvalues of the 1-D second differences along `axis`, on the
/// nodes (primal) and on the cell centres (dual), as upper bounds of the
/// operator of the region: the chain of the region's nodes or cells with one
/// mirrored cell beyond each end (the update's boundaries remove samples or
/// lower diagonal terms, which cannot raise the largest eigenvalue: Cauchy
/// interlacing). A periodic axis takes the largest Gershgorin rows of
/// [`axis_rows`].
pub fn axis_lambda(grid: &Grid, axis: usize, periodic: bool) -> (f64, f64) {
    if periodic {
        let (p, d) = axis_rows(grid, axis, true);
        return (p.iter().cloned().fold(0.0, f64::max), d.iter().cloned().fold(0.0, f64::max));
    }
    let e = grid.edges(axis);
    let n = e.len() - 1;
    let h: Vec<f64> = e.windows(2).map(|w| w[1] - w[0]).collect();
    let cell = |i: isize| -> f64 { h[i.clamp(0, n as isize - 1) as usize] };
    // nodes 0..=n: W_i = (h_{i-1} + h_i) / 2, S_ii = 1/h_{i-1} + 1/h_i,
    // S_{i,i+1} = -1/h_i; the symmetric form W^-1/2 S W^-1/2
    let w: Vec<f64> = (0..=n as isize).map(|i| 0.5 * (cell(i - 1) + cell(i))).collect();
    let dp: Vec<f64> = (0..=n as isize).map(|i| (1.0 / cell(i - 1) + 1.0 / cell(i)) / w[i as usize]).collect();
    let ep: Vec<f64> = (0..n).map(|i| -1.0 / (h[i] * (w[i] * w[i + 1]).sqrt())).collect();
    // centres 0..n: W_i = h_i, distances hd_i = (h_{i-1} + h_i) / 2
    let hd: Vec<f64> = (0..=n as isize).map(|i| 0.5 * (cell(i - 1) + cell(i))).collect();
    let dd: Vec<f64> = (0..n).map(|i| (1.0 / hd[i] + 1.0 / hd[i + 1]) / h[i]).collect();
    let ed: Vec<f64> = (0..n.saturating_sub(1)).map(|i| -1.0 / (hd[i + 1] * (h[i] * h[i + 1]).sqrt())).collect();
    (tridiagonal_max(&dp, &ep), tridiagonal_max(&dd, &ed))
}

fn periodic_axes(sim: &Simulation) -> [bool; 3] {
    let inv = sim.invariant();
    let b = &sim.boundaries;
    let p = [b.x[0].is_periodic(), b.y[0].is_periodic(), b.z[0].is_periodic()];
    [p[0] || inv == Some(0), p[1] || inv == Some(1), p[2] || inv == Some(2)]
}

/// The Courant step (Courant factor 1) of [`TimeStepRule::Graded`].
pub fn graded_courant_step(sim: &Simulation, grid: &Grid) -> f64 {
    let inv = sim.invariant();
    let per = periodic_axes(sim);
    let rows: Vec<(f64, f64)> = (0..3)
        .map(|a| {
            if Some(a) == inv {
                return (0.0, 0.0);
            }
            axis_lambda(grid, a, per[a])
        })
        .collect();
    // E along c: dual along c, primal along the other axes (the eigenvalues
    // of the separable Laplacian add)
    let lam = (0..3).map(|c| (0..3).map(|a| if a == c { rows[a].1 } else { rows[a].0 }).sum::<f64>()).fold(0.0, f64::max);
    2.0 / (C0 * lam.sqrt())
}

/// The Courant step (Courant factor 1) of [`TimeStepRule::Media`].
pub fn media_courant_step(sim: &Simulation, grid: &Grid, media: &[Medium]) -> Result<f64> {
    let inv = sim.invariant();
    let per = periodic_axes(sim);
    let n = grid.n();
    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..3).map(|a| if Some(a) == inv { (vec![0.0; n[a] + 1], vec![0.0; n[a]]) } else { axis_rows(grid, a, per[a]) }).collect();
    let used = |m: &Medium| m.name == sim.background || sim.structures.iter().any(|st| st.medium == m.name);
    let mu_min = media.iter().filter(|m| used(m) && !m.pec).flat_map(|m| m.mu.iter().cloned()).fold(f64::INFINITY, f64::min);
    let mu_min = if mu_min.is_finite() { mu_min.min(1.0) } else { 1.0 };
    let structures = crate::raster::resolve(&sim.structures, media)?;
    let bg = media.iter().position(|m| m.name == sim.background).ok_or_else(|| anyhow::anyhow!("unknown background medium '{}'", sim.background))?;
    // the permittivity the update uses: the sub-pixel average of the
    // dielectrics, the dominant medium elsewhere
    let mut ro = sim.raster_options(grid);
    ro.slice = sim.raster_slice(grid);
    let mut lam = 0.0f64;
    for c in 0..3 {
        let cm = crate::raster::rasterize_component(grid, Component::e(c), 0, n[0], &structures, media, bg, &ro);
        let row = |a: usize, i: usize| if a == c { rows[a].1[i] } else { rows[a].0[i] };
        for i in 0..n[0] {
            let ra = row(0, i);
            for j in 0..n[1] {
                let rb = row(1, j);
                for k in 0..n[2] {
                    let o = cm.idx(i, j, k);
                    if media[cm.medium[o] as usize].pec {
                        continue;
                    }
                    let eps = cm.value[o] as f64;
                    lam = lam.max((ra + rb + row(2, k)) / (eps.max(1e-300) * mu_min));
                }
            }
        }
    }
    // (with every permittivity and permeability at least 1 the vacuum bound
    // holds as well: the larger step of the two)
    let graded = graded_courant_step(sim, grid);
    let vacuum_ok = media.iter().filter(|m| used(m) && !m.pec).all(|m| m.eps.iter().chain(m.mu.iter()).all(|&v| v >= 1.0));
    if !(lam > 0.0 && lam.is_finite()) {
        return Ok(graded);
    }
    let step = 2.0 / (C0 * lam.sqrt());
    Ok(if vacuum_ok { step.max(graded) } else { step })
}

/// Why `rule` gives way in `sim`: the rule in force instead and the reason,
/// or `None` when it applies as asked.
pub fn fallback(sim: &Simulation, media: &[Medium], rule: TimeStepRule) -> Option<(TimeStepRule, String)> {
    if rule == TimeStepRule::SmallestCells {
        return None;
    }
    let used = |m: &Medium| m.name == sim.background || sim.structures.iter().any(|st| st.medium == m.name);
    let mut why: Vec<String> = vec![];
    for m in media.iter().filter(|m| used(m)) {
        if !m.pec && (!m.poles.is_empty() || !m.oriented.is_empty() || !m.gyro.is_empty() || m.gain.is_some() || m.gain2.is_some()) {
            why.push(format!("medium '{}' has dispersive poles (their stability is checked against the default step)", m.name));
        }
        if let Some(c) = &m.conductor {
            if c.conductivity > 0.0 {
                why.push(format!("metal '{}' has a surface impedance", m.name));
            }
            if c.conformal {
                why.push(format!("metal '{}' is conformal (its faces are raised for the default step)", m.name));
            }
        }
    }
    if !sim.sheets.is_empty() {
        why.push("conducting sheets".into());
    }
    if sim.fixed_angle {
        why.push("a fixed-angle run (its own step limit)".into());
    }
    if sim.metal_sheets.iter().any(|s| s.conductivity > 0.0) {
        why.push("metal sheets with a surface impedance".into());
    }
    if !why.is_empty() {
        return Some((TimeStepRule::SmallestCells, why.join("; ")));
    }
    if rule == TimeStepRule::Media {
        let other: Vec<&str> = media.iter().filter(|m| used(m) && !m.pec && (m.is_tensor() || m.plugin.is_some())).map(|m| m.name.as_str()).collect();
        if !other.is_empty() {
            return Some((TimeStepRule::Graded, format!("off-diagonal or plug-in media ({})", other.join(", "))));
        }
    }
    None
}

/// The Courant step (Courant factor 1) of `sim` on `grid` under its rule:
/// (step, the rule in force, why it is not the one asked for).
pub fn courant_step(sim: &Simulation, grid: &Grid, media: &[Medium]) -> Result<(f64, TimeStepRule, Option<String>)> {
    let (rule, why) = match fallback(sim, media, sim.time_step_rule) {
        Some((r, w)) => (r, Some(w)),
        None => (sim.time_step_rule, None),
    };
    let step = match rule {
        TimeStepRule::SmallestCells => crate::plan::courant_step(grid, sim.invariant()),
        TimeStepRule::Graded => graded_courant_step(sim, grid),
        TimeStepRule::Media => media_courant_step(sim, grid, media)?,
    };
    Ok((step, rule, why))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Shape, Structure};
    use crate::grid::MeshSpec;
    use crate::spec::{Boundaries, Boundary};

    fn graded_nodes(n_fine: usize, h: f64, g: f64, n_coarse: usize) -> Vec<f64> {
        let mut c = vec![h; n_fine];
        for _ in 0..n_coarse {
            let l = *c.last().unwrap();
            c.push(l * g);
        }
        let mut x = vec![0.0];
        for v in c {
            x.push(x.last().unwrap() + v);
        }
        x
    }

    fn explicit(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> Simulation {
        let max = [*x.last().unwrap(), *y.last().unwrap(), *z.last().unwrap()];
        Simulation::new([0.0; 3], max, MeshSpec::Explicit { x, y, z }, Boundaries::all(Boundary::Pec), 1e-12)
    }

    #[test]
    fn tridiagonal_max_of_a_uniform_chain() {
        let (h, m) = (0.3f64, 17usize);
        let d = vec![2.0 / (h * h); m];
        let e = vec![-1.0 / (h * h); m - 1];
        let want = 4.0 / (h * h) * (m as f64 * std::f64::consts::PI / (2.0 * (m as f64 + 1.0))).sin().powi(2);
        let got = tridiagonal_max(&d, &e);
        assert!(got >= want && got < want * (1.0 + 1e-8), "{got} vs {want}");
    }

    #[test]
    fn default_rule_is_the_smallest_cells_and_the_opt_in_rules_only_raise_it() {
        let um = 1e-6;
        let x: Vec<f64> = graded_nodes(2, 0.05 * um, 1.3, 9);
        let mut s = explicit(x.clone(), x.clone(), x.clone());
        let g = s.build_grid().unwrap();
        let dt0 = s.time_step(&g).unwrap();
        // the default: courant / (c sqrt(sum 1/dmin^2)), as before
        let d = g.min_cell_size();
        let want = s.courant / (C0 * (d.iter().map(|v| 1.0 / (v * v)).sum::<f64>()).sqrt());
        assert_eq!(dt0, want);
        s.time_step_rule = TimeStepRule::Graded;
        let dt1 = s.time_step(&g).unwrap();
        assert!(dt1 > 1.05 * dt0 && dt1 < 1.3 * dt0, "graded {}", dt1 / dt0);
        // a sliver: the graded bound sees its neighbours
        let mut xs: Vec<f64> = (0..=10).map(|i| i as f64 * 0.05 * um).collect();
        xs.insert(5, 4.05 * 0.05 * um);
        let mut s = explicit(xs, x.clone(), x.clone());
        let g = s.build_grid().unwrap();
        let a = s.time_step(&g).unwrap();
        s.time_step_rule = TimeStepRule::Graded;
        let b = s.time_step(&g).unwrap();
        assert!(b > 2.0 * a, "sliver gain {}", b / a);
    }

    #[test]
    fn media_rule_counts_the_permittivity_and_gives_way_where_it_must() {
        let um = 1e-6;
        // a uniform grid filled with a dielectric of eps 4: twice the step
        let mut s = Simulation::new([0.0; 3], [1.0 * um; 3], MeshSpec::Uniform { dx: [0.05 * um; 3] }, Boundaries::all(Boundary::Pec), 1e-13);
        s.media.push(crate::materials::Medium { eps: [4.0; 3], ..crate::materials::Medium::vacuum() }.with_name("d"));
        s.background = "d".into();
        let g = s.build_grid().unwrap();
        let a = s.time_step(&g).unwrap();
        s.time_step_rule = TimeStepRule::Media;
        let b = s.time_step(&g).unwrap();
        assert!((b / a - 2.0).abs() < 0.05, "media gain {}", b / a);
        // a dispersive medium, a surface impedance, conformal metal: the default
        let mut p = s.clone();
        p.media[0].poles.push(crate::materials::Pole::Lorentz { delta_eps: 1.0, omega0: 1e15, gamma: 1e13 });
        assert_eq!(p.time_step(&g).unwrap(), a);
        let media = p.media_table().unwrap();
        assert_eq!(fallback(&p, &media, TimeStepRule::Media).unwrap().0, TimeStepRule::SmallestCells);
        for (sigma, conformal) in [(5.8e7, false), (0.0, true)] {
            let mut q = s.clone();
            q.background = "vacuum".into();
            q.media.push(crate::materials::Medium { pec: true, conductor: Some(crate::rf::Conductor { conductivity: sigma, band: Some([1e9, 2e9]), conformal }), ..crate::materials::Medium::vacuum() }.with_name("m"));
            q.structures.push(Structure { name: "m".into(), shape: Shape::Box { min: [0.4 * um; 3], max: [0.6 * um; 3] }, medium: "m".into() });
            let media = q.media_table().unwrap();
            assert!(fallback(&q, &media, TimeStepRule::Media).is_some());
            let mut q0 = q.clone();
            q0.time_step_rule = TimeStepRule::SmallestCells;
            assert_eq!(q.time_step(&g).unwrap(), q0.time_step(&g).unwrap());
        }
    }
}
