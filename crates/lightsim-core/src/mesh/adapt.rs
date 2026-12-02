//! Error-driven adaptive refinement of a geometry mesh.
//!
//! The driver starts from a geometry mesh (an `Auto` mesh is converted to
//! one with the same settings), runs, reads the requested outputs, and, until
//! they change by less than `tolerance` between two passes or a budget is
//! spent, estimates where the mesh is too coarse and refines there:
//!
//! 1. an extra frequency-domain monitor records the electric and magnetic
//!    fields over the region at one frequency (the centre of the first
//!    source's band unless given), over the whole run or, with
//!    [`AdaptOptions::ringdown`], after the sources end;
//! 2. an **indicator** gives every cell of every axis a share of the error,
//!    from the components tangential to the planes normal to that axis
//!    (they are continuous across a planar interface normal to it), in the
//!    energy norm: each sample weighted by the permittivity (E) or
//!    permeability (H) of its medium, so that the electric and magnetic
//!    parts count as the energy they hold and a standing wave sums to an
//!    even share along its length:
//!    * `restriction`: the field minus its linear interpolation from the
//!      neighbouring lines, i.e. the difference between the solution and its
//!      restriction to a mesh without that line, divided by the local
//!      spacing: `h^2 |f''|^2` per unit volume, the density of the
//!      dispersion error of the Yee scheme (the relative frequency error of
//!      a resonance is `sum_a h_a^2 <|d_a^2 f|^2> / (24 k^2 <|f|^2>)`);
//!    * `jump`: the change of the field across each cell, times the cell:
//!      `h^2 |f'|^2` per unit volume (the same with a first difference);
//!
//!    a stencil whose samples lie in different media is left out: there the
//!    difference measures the jump or kink of the field at the interface
//!    (a curved interface crosses every axis, and the component normal to it
//!    jumps), which does not shrink with the cells and is not what the mesh
//!    resolves (the sub-pixel average treats it);
//! 3. the cells holding the largest shares, up to `fraction` of the total
//!    over all three axes (Doerfler marking), get a refinement range on their
//!    axis with `factor` times their size; the geometry mesh grades the
//!    neighbours.
//!
//! On a rectilinear grid a refinement along one axis refines a whole slab,
//! so the indicator is summed over the planes normal to the axis: it tells
//! which ranges of lines need more lines, which is exactly what a
//! rectilinear mesher can act on.
//!
//! Every pass is recorded (cells, time, outputs, change, an extrapolated
//! error estimate). Error estimate of pass `k`, from the relative change
//! `d_k` of the outputs since pass `k-1`: the largest of `d_k`, the
//! Richardson estimate `d_k / (g^(2/m) - 1)` (`g` the growth of the cell
//! count, `m` the number of axes refined: the scheme is second order in the
//! cell size) and, when two successive changes shrink by a ratio
//! `r = d_k / d_{k-1} < 0.9`, the geometric tail `d_k r / (1 - r)`. Each
//! pass grows the cell count by at least `min_growth`, so that a small change
//! of the outputs is not just a small change of the mesh.
//!
//! When that estimate falls below `tolerance`, a check pass confirms it (see
//! [`AdaptOptions::check_factor`]): the mesh is refined everywhere by `r`
//! ([`refined_uniformly`]) and run again, and `d / (r - 1)`, `d` the change
//! between the two, is the estimate that decides (the error of the finer run
//! for any order of convergence of one or more). Refinement guided by the
//! fields cannot see what it leaves alone (a face, a staircased edge); the
//! outputs then stop changing while the error stays, which only a refinement
//! of everything shows. If the check fails, the loop refines on from the
//! finer mesh.

use super::{AxisRefinement, GeometryMesh};
use crate::grid::{Component, Grid, MeshSpec};
use crate::monitors::{Apodization, Monitor};
use crate::results::{DftResult, Results};
use crate::spec::Simulation;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Which local error indicator marks the cells.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Indicator {
    /// Field minus its interpolation from the neighbouring lines.
    #[default]
    Restriction,
    /// Change of the field across each cell.
    Jump,
}

/// Options of [`run_adaptive`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AdaptOptions {
    /// Stop when the estimated error of the outputs is below this (relative,
    /// largest over the outputs; see [`relative_change`] and the module
    /// notes on the estimate).
    pub tolerance: f64,
    pub max_passes: usize,
    /// Stop before a pass whose grid would exceed this many cells (region).
    pub max_cells: Option<usize>,
    /// Stop after the pass that brings the total run time over this (s).
    pub max_seconds: Option<f64>,
    pub indicator: Indicator,
    /// Share of the indicator total marked per pass (0..1).
    pub fraction: f64,
    /// New cell size of a marked cell, as a fraction of its size.
    pub factor: f64,
    /// Frequency of the indicator field (Hz); default the centre frequency
    /// of the first source.
    pub freq: Option<f64>,
    /// `steps_per_wavelength` of the first pass (a coarse start); default
    /// the spec's own.
    pub start_steps: Option<f64>,
    /// Smallest growth of the cell count per pass (0.25: 25 % more cells):
    /// the marked share is raised until the refinement reaches it, so that
    /// every pass changes the mesh enough for the change of the outputs to
    /// mean something (an adaptive FEM solver refines a fixed percentage of
    /// its elements per pass for the same reason).
    pub min_growth: f64,
    /// Axes the driver may refine (default all three; the invariant axis of
    /// a 2-D simulation never is).
    pub axes: [bool; 3],
    /// Stop before a pass whose cell-steps (cells with the absorbing layers
    /// times time steps) would exceed this: refining the smallest cell
    /// shrinks the time step, so the cost of a pass grows faster than its
    /// cell count.
    pub max_cell_steps: Option<f64>,
    /// Confirm convergence with a uniformly refined pass: when the estimate
    /// from the change between adaptive passes falls below the tolerance,
    /// the mesh of that pass is refined everywhere by this factor (every
    /// size its rules ask for divided by it) and run once more; the change
    /// between the two, divided by `check_factor - 1` (the error of the finer
    /// run for a scheme of first order or better), is the error estimate
    /// that decides. Refinement guided by an indicator can leave alone what
    /// limits the accuracy (the treatment of a face, a staircased edge): the
    /// outputs then stop changing while the error stays, and only a
    /// refinement that touches everything shows it. `None` (or a factor not
    /// above 1): no check, the change-based estimate decides.
    pub check_factor: Option<f64>,
    /// Take the indicator field from the ring-down: its Fourier sums start
    /// when the sources (and excited lumped ports) end. For outputs that are
    /// resonances (a frequency, a Q from a decay), which depend on the modes
    /// and not on how they were excited: the field over the whole run also
    /// holds the near field of the sources and the light they radiate
    /// straight into the absorbing layers. On a ring resonator excited by two
    /// dipoles the cells next to the dipoles held 97 % of the indicator at
    /// 20 cells per wavelength over the whole run and none in the
    /// ring-down. Leave it off for driven outputs (transmission,
    /// S-parameters): the field that passes while the sources run is the one
    /// they measure.
    pub ringdown: bool,
}

impl Default for AdaptOptions {
    fn default() -> Self {
        AdaptOptions {
            tolerance: 0.01,
            max_passes: 6,
            max_cells: None,
            max_seconds: None,
            indicator: Indicator::Restriction,
            fraction: 0.5,
            factor: 0.5,
            freq: None,
            start_steps: None,
            min_growth: 0.25,
            axes: [true; 3],
            max_cell_steps: None,
            check_factor: Some(1.5),
            ringdown: false,
        }
    }
}

/// One pass of the adaptive loop.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pass {
    pub index: usize,
    /// Cells of the region, and with the absorbing layers.
    pub cells: usize,
    pub cells_total: usize,
    pub min_step: f64,
    pub dt: f64,
    /// Time steps of the run, and cells (with absorbing layers) x steps.
    pub steps: usize,
    pub cell_steps: f64,
    /// Wall time of the run (s).
    pub seconds: f64,
    pub outputs: Vec<f64>,
    /// Relative change of the outputs from the previous pass.
    pub change: Option<f64>,
    /// Extrapolated relative error of these outputs.
    pub error_estimate: Option<f64>,
    /// Refinement ranges added after this pass.
    pub refined: Vec<AxisRefinement>,
    /// A check pass: the previous pass's mesh refined uniformly (see
    /// [`AdaptOptions::check_factor`]).
    #[serde(default)]
    pub check: bool,
}

/// What [`run_adaptive`] returns.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdaptHistory {
    pub passes: Vec<Pass>,
    pub converged: bool,
    /// Why the loop stopped.
    pub stopped: String,
    /// The mesh of the last pass (refinements included).
    pub mesh: GeometryMesh,
    pub indicator: Indicator,
}

/// Name of the indicator's field monitor.
pub const FIELD_MONITOR: &str = "__mesh_adapt_field";

/// Largest relative change between two output vectors: each entry against
/// the larger of its own size and 1e-3 of the largest output (so outputs
/// near zero do not dominate).
pub fn relative_change(new: &[f64], old: &[f64]) -> f64 {
    let scale = new.iter().chain(old.iter()).fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    new.iter()
        .zip(old)
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-3 * scale))
        .fold(0.0, f64::max)
}

/// The geometry mesh the driver starts from.
pub fn start_mesh(sim: &Simulation) -> Result<GeometryMesh> {
    Ok(match &sim.mesh {
        MeshSpec::Geometry(g) => g.clone(),
        MeshSpec::Auto { wavelength, steps_per_wavelength, grading, min_step, max_step, overrides, symmetry } => GeometryMesh {
            wavelength: *wavelength,
            steps_per_wavelength: *steps_per_wavelength,
            grading: *grading,
            min_step: *min_step,
            max_step: *max_step,
            overrides: overrides.clone(),
            symmetry: *symmetry,
            ..Default::default()
        },
        _ => bail!("adaptive refinement needs a geometry or an auto mesh (a uniform or explicit mesh has nothing to refine)"),
    })
}

/// A geometry mesh refined uniformly by `r`: every size its rules ask for
/// (wavelength rule, feature cells, skin depth cells, guard, largest cell,
/// override boxes, refinement ranges) divided by `r`.
pub fn refined_uniformly(m: &GeometryMesh, r: f64) -> GeometryMesh {
    let mut g = m.clone();
    g.steps_per_wavelength *= r;
    // (the feature cells in force, refined like the rest: a default that
    // grows with the cells per wavelength would round)
    g.feature_cells = Some(m.feature_cells() * r);
    g.skin_depth_cells *= r;
    g.min_step = g.min_step.map(|v| v / r);
    g.max_step = g.max_step.map(|v| v / r);
    for o in g.overrides.iter_mut() {
        for d in o.dx.iter_mut() {
            *d /= r;
        }
    }
    for f in g.refine.iter_mut() {
        f.step /= r;
    }
    g
}

/// The indicator frequency: given, or the centre of the first source.
fn indicator_freq(sim: &Simulation, opts: &AdaptOptions) -> Result<f64> {
    if let Some(f) = opts.freq {
        return Ok(f);
    }
    let s = sim.sources.first().ok_or_else(|| anyhow::anyhow!("adaptive refinement: no source to take the indicator frequency from (give freq)"))?;
    s.signal().freq0().ok_or_else(|| anyhow::anyhow!("adaptive refinement: the first source has no centre frequency (give freq)"))
}

/// The simulation of one pass: the mesh, plus the indicator's field monitor
/// over the region.
pub fn pass_simulation(sim: &Simulation, mesh: &GeometryMesh, freq: f64) -> Simulation {
    pass_simulation_from(sim, mesh, freq, None)
}

/// [`pass_simulation`] with the indicator's Fourier sums starting at `start`
/// (s; see [`AdaptOptions::ringdown`]).
pub fn pass_simulation_from(sim: &Simulation, mesh: &GeometryMesh, freq: f64, start: Option<f64>) -> Simulation {
    let mut s = sim.clone();
    s.mesh = MeshSpec::Geometry(mesh.clone());
    s.monitors.retain(|m| m.name() != FIELD_MONITOR);
    s.monitors.push(Monitor::DftField {
        name: FIELD_MONITOR.into(),
        min: sim.region.min,
        max: sim.region.max,
        components: Component::ALL.to_vec(),
        freqs: vec![freq],
        apodization: Apodization { start, ..Default::default() },
        stride: 0,
    });
    s
}

/// When the sources and the excited lumped ports of `sim` end (s): the start
/// of the ring-down (see [`AdaptOptions::ringdown`]).
pub fn ringdown_start(sim: &Simulation) -> Result<f64> {
    let mut t = 0.0f64;
    for s in &sim.sources {
        t = t.max(s.signal().end_time());
    }
    for p in sim.lumped_ports.iter().filter(|p| p.excite) {
        if let Some(sg) = &p.signal {
            t = t.max(sg.end_time());
        }
    }
    if !(t.is_finite() && t < 0.8 * sim.run_time) {
        bail!(
            "adaptive refinement with ringdown: the sources end at {t:.3e} s, which leaves no ring-down in a run of {:.3e} s \
             (a continuous source never ends; run longer, or leave ringdown off)",
            sim.run_time
        );
    }
    Ok(t)
}

/// The medium of every field sample of a grid: the relative permittivity
/// (E components) or permeability (H) along the component, and the medium
/// that owns the sample (staircased: no sub-pixel average), for the weights
/// and the interface test of [`indicator`].
pub struct SampleMedia {
    comps: Vec<(Component, crate::raster::ComponentMaterial)>,
}

impl SampleMedia {
    pub fn new(sim: &Simulation, grid: &Grid, comps: &[Component]) -> Result<SampleMedia> {
        let media = sim.media_table()?;
        let structures = crate::raster::resolve(&sim.structures, &media)?;
        let bg = media.iter().position(|m| m.name == sim.background).ok_or_else(|| anyhow::anyhow!("unknown background medium '{}'", sim.background))?;
        let mut ro = sim.raster_options(grid);
        ro.smoothing = false;
        ro.slice = sim.raster_slice(grid);
        let nx = grid.n()[0];
        let comps = comps.iter().map(|&c| (c, crate::raster::rasterize_component(grid, c, 0, nx, &structures, &media, bg, &ro))).collect();
        Ok(SampleMedia { comps })
    }

    /// (weight, medium) of global sample `ijk` of `c`; (1, none) when `c`
    /// was not rasterised or `ijk` lies outside the grid's cells.
    pub fn at(&self, c: Component, ijk: [usize; 3]) -> (f64, Option<u16>) {
        let Some((_, m)) = self.comps.iter().find(|(k, _)| *k == c) else { return (1.0, None) };
        if ijk[0] >= m.dims[0] || ijk[1] >= m.dims[1] || ijk[2] >= m.dims[2] {
            return (1.0, None);
        }
        let o = m.idx(ijk[0], ijk[1], ijk[2]);
        ((m.value[o] as f64).max(0.0), Some(m.medium[o]))
    }
}

/// Per-axis, per-cell error shares (index = global cell index along the
/// axis, absorbing layers included; they get zero), normalised by the field
/// energy in the region (see the module notes). With `media` every sample
/// is weighted by its permittivity or permeability and stencils across two
/// media are left out; without it every sample weighs 1.
pub fn indicator(grid: &Grid, dft: &DftResult, kind: Indicator, invariant: Option<usize>, media: Option<&SampleMedia>) -> [Vec<f64>; 3] {
    let n = grid.n();
    let mut total = [vec![0.0; n[0]], vec![0.0; n[1]], vec![0.0; n[2]]];
    // every frequency of the monitor, each normalised by its own energy
    for fi in 0..dft.freqs.len().max(1) {
        let (eta, energy) = indicator_at(grid, dft, kind, invariant, media, fi);
        if energy > 0.0 {
            for (t, e) in total.iter_mut().zip(eta.iter()) {
                for (tv, ev) in t.iter_mut().zip(e.iter()) {
                    *tv += ev / energy;
                }
            }
        }
    }
    total
}

/// The shares of frequency `fi` of the monitor, and the energy they are
/// relative to.
fn indicator_at(grid: &Grid, dft: &DftResult, kind: Indicator, invariant: Option<usize>, media: Option<&SampleMedia>, fi: usize) -> ([Vec<f64>; 3], f64) {
    let n = grid.n();
    let mut eta = [vec![0.0; n[0]], vec![0.0; n[1]], vec![0.0; n[2]]];
    let mut energy = 0.0;
    for f in &dft.fields {
        let Some(c) = Component::parse(&f.comp) else { continue };
        let [_, nx, ny, nz] = f.dims;
        let dims = [nx, ny, nz];
        let o = f.origin;
        // the voxel extent of every sample along each axis
        let vox: Vec<Vec<f64>> = (0..3)
            .map(|b| {
                (0..dims[b])
                    .map(|i| {
                        let (l, h) = grid.voxel_bounds(c, b, o[b] + i);
                        if Some(b) == invariant { 1.0 } else { h - l }
                    })
                    .collect()
            })
            .collect();
        // (the engine stores eta0 H, in V/m like E)
        let med = |i: usize, j: usize, k: usize| media.map(|m| m.at(c, [o[0] + i, o[1] + j, o[2] + k])).unwrap_or((1.0, None));
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    energy += med(i, j, k).0 * f.at(fi, i, j, k).norm_sqr() * vox[0][i] * vox[1][j] * vox[2][k];
                }
            }
        }
        for (a, eta_a) in eta.iter_mut().enumerate() {
            if c.axis() == a || Some(a) == invariant || dims[a] < 3 {
                continue;
            }
            let (b, cc) = ((a + 1) % 3, (a + 2) % 3);
            let pos: Vec<f64> = (0..dims[a]).map(|i| grid.position(c, a, o[a] + i)).collect();
            let at = |ia: usize, ib: usize, ic: usize| {
                let mut ijk = [0usize; 3];
                ijk[a] = ia;
                ijk[b] = ib;
                ijk[cc] = ic;
                f.at(fi, ijk[0], ijk[1], ijk[2])
            };
            let mw = |ia: usize, ib: usize, ic: usize| {
                let mut ijk = [0usize; 3];
                ijk[a] = ia;
                ijk[b] = ib;
                ijk[cc] = ic;
                med(ijk[0], ijk[1], ijk[2])
            };
            for jb in 0..dims[b] {
                for kc in 0..dims[cc] {
                    let w = vox[b][jb] * vox[cc][kc];
                    match kind {
                        Indicator::Jump => {
                            for i in 0..dims[a] - 1 {
                                let (m0, m1) = (mw(i, jb, kc), mw(i + 1, jb, kc));
                                if m0.1 != m1.1 {
                                    continue;
                                }
                                let d = at(i + 1, jb, kc) - at(i, jb, kc);
                                let h = pos[i + 1] - pos[i];
                                eta_a[o[a] + i] += 0.5 * (m0.0 + m1.0) * d.norm_sqr() * h * w;
                            }
                        }
                        Indicator::Restriction => {
                            for i in 1..dims[a] - 1 {
                                let m = mw(i, jb, kc);
                                if mw(i - 1, jb, kc).1 != m.1 || mw(i + 1, jb, kc).1 != m.1 {
                                    continue;
                                }
                                let (x0, x1, x2) = (pos[i - 1], pos[i], pos[i + 1]);
                                let t = (x1 - x0) / (x2 - x0);
                                let r = at(i, jb, kc) - (at(i - 1, jb, kc) * (1.0 - t) + at(i + 1, jb, kc) * t);
                                // |r|^2 / h: h^2 |f''|^2 per unit length
                                let e = m.0 * r.norm_sqr() / (0.5 * (x2 - x0)) * w;
                                eta_a[o[a] + i - 1] += 0.5 * e;
                                eta_a[o[a] + i] += 0.5 * e;
                            }
                        }
                    }
                }
            }
        }
    }
    (eta, energy)
}

/// Doerfler marking over all axes, then one refinement range per run of
/// marked cells of similar size, with `factor` times the smallest of them.
/// Cells of the axes not in `axes`, and cells not larger than `2 hmin`
/// (whose refinement would go below the mesh's guard), are not marked.
///
/// With `keep_dt`, no cell is refined below the smallest cell its axis
/// already has (so the time step does not shrink), and cells already at
/// that size are not marked: the refinement then buys accuracy at the cost
/// of cells only, not of more time steps as well.
pub fn mark(grid: &Grid, eta: &[Vec<f64>; 3], fraction: f64, factor: f64, axes: [bool; 3], hmin: f64, keep_dt: Option<[f64; 3]>) -> Vec<AxisRefinement> {
    let mut all: Vec<(f64, usize, usize)> = vec![];
    for (a, e) in eta.iter().enumerate() {
        if !axes[a] {
            continue;
        }
        let ed = grid.edges(a);
        for (i, &v) in e.iter().enumerate() {
            let h = ed[i + 1] - ed[i];
            let at_min = keep_dt.is_some_and(|m| h <= 1.05 * m[a]);
            if v > 0.0 && h > 2.0 * hmin && !at_min {
                all.push((v, a, i));
            }
        }
    }
    let total: f64 = all.iter().map(|x| x.0).sum();
    if total <= 0.0 {
        return vec![];
    }
    all.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
    let mut marked: [Vec<usize>; 3] = [vec![], vec![], vec![]];
    let mut cum = 0.0;
    for (v, a, i) in all {
        if cum >= fraction * total {
            break;
        }
        cum += v;
        marked[a].push(i);
    }
    let mut out = vec![];
    for (a, m) in marked.iter_mut().enumerate() {
        m.sort_unstable();
        let e = grid.edges(a);
        let mut k = 0;
        while k < m.len() {
            let (lo, mut hi) = (m[k], m[k]);
            let mut hmin = e[lo + 1] - e[lo];
            let mut hmax = hmin;
            while k + 1 < m.len() && m[k + 1] <= hi + 2 {
                let j = m[k + 1];
                let h = e[j + 1] - e[j];
                if h.max(hmax) > 1.5 * h.min(hmin) {
                    break;
                }
                hi = j;
                hmin = hmin.min(h);
                hmax = hmax.max(h);
                k += 1;
            }
            // (the cells between marked ones of a run are refined too)
            for j in lo..=hi {
                hmin = hmin.min(e[j + 1] - e[j]);
            }
            let step = match keep_dt {
                Some(m) => (factor * hmin).max(m[a]),
                None => factor * hmin,
            };
            out.push(AxisRefinement { axis: a, min: e[lo], max: e[hi + 1], step });
            k += 1;
        }
    }
    out
}

/// Run the adaptive loop. `run` runs one simulation (any engine, any
/// device); `outputs` reads the quantities to converge from its results.
pub fn run_adaptive(
    sim: &Simulation,
    opts: &AdaptOptions,
    run: &mut dyn FnMut(&Simulation) -> Result<Results>,
    outputs: &mut dyn FnMut(&Simulation, &Results) -> Result<Vec<f64>>,
    log: &mut dyn FnMut(&Pass),
) -> Result<AdaptHistory> {
    if !(opts.fraction > 0.0 && opts.fraction <= 1.0) || !(opts.factor > 0.0 && opts.factor < 1.0) {
        bail!("adaptive refinement: fraction must be in (0, 1] and factor in (0, 1)");
    }
    let mut mesh = start_mesh(sim)?;
    if let Some(s) = opts.start_steps {
        mesh.steps_per_wavelength = s;
    }
    let freq = indicator_freq(sim, opts)?;
    let start = if opts.ringdown { Some(ringdown_start(sim)?) } else { None };
    // the guard of the starting mesh: no refinement below it
    let hmin = {
        let media = sim.media_table()?;
        super::GeometryContext::new(sim, &mesh, &media)?.min_step
    };
    let mut passes: Vec<Pass> = vec![];
    let mut total_seconds = 0.0;
    let mut converged = false;
    let mut stopped = String::from("pass limit");
    let check_r = opts.check_factor.filter(|r| *r > 1.0);
    // the pass about to run is a check pass (uniform refinement of the last)
    let mut checking = false;
    for index in 0..opts.max_passes.max(1) {
        let ps = pass_simulation_from(sim, &mesh, freq, start);
        let grid = ps.build_grid()?;
        let cells = region_cells(&ps, &grid);
        let dt = ps.time_step(&grid)?;
        let t0 = std::time::Instant::now();
        let res = run(&ps)?;
        let seconds = t0.elapsed().as_secs_f64();
        total_seconds += seconds;
        let outs = outputs(&ps, &res)?;
        let change = passes.last().map(|p| relative_change(&outs, &p.outputs));
        let error_estimate = change.map(|d| {
            if checking {
                // the uniformly refined run: its error is at most
                // d / (r^p - 1) for an order p >= 1
                return d / (check_r.unwrap() - 1.0);
            }
            let last = passes.last().unwrap();
            // Richardson: second order in the cell size, the cell size going
            // as the cell count to the power -1/dims along the refined axes
            let dims = refined_dims(&last.refined, ps.invariant());
            let growth = (cells as f64 / last.cells as f64).max(1.0 + 1e-6);
            let rich = d / (growth.powf(2.0 / dims as f64) - 1.0);
            // geometric: the ratio of two successive changes
            let geo = match last.change {
                Some(dp) if dp > 0.0 && d / dp < 0.9 && !last.check => d * (d / dp) / (1.0 - d / dp),
                _ => 0.0,
            };
            rich.max(geo).max(d)
        });
        let mn = grid.min_cell_size();
        let inv = ps.invariant();
        let min_step = (0..3).filter(|a| Some(*a) != inv).map(|a| mn[a]).fold(f64::INFINITY, f64::min);
        let steps = (ps.run_time / dt).ceil() as usize;
        let mut pass = Pass {
            index,
            cells,
            cells_total: grid.num_cells(),
            min_step,
            dt,
            steps,
            cell_steps: grid.num_cells() as f64 * steps as f64,
            seconds,
            outputs: outs,
            change,
            error_estimate,
            refined: vec![],
            check: checking,
        };
        let was_check = checking;
        checking = false;
        if let Some(e) = error_estimate
            && e < opts.tolerance
        {
            if let (Some(r), false) = (check_r, was_check) {
                // the adaptive passes say converged: confirm with a pass
                // refined everywhere, unless it does not fit
                let m = refined_uniformly(&mesh, r);
                let ns = pass_simulation_from(sim, &m, freq, start);
                let ng = ns.build_grid()?;
                let nc = region_cells(&ns, &ng);
                let ncs = ng.num_cells() as f64 * (ns.run_time / ns.time_step(&ng)?).ceil();
                let fits = !(opts.max_cells.is_some_and(|mc| nc > mc) || opts.max_cell_steps.is_some_and(|mcs| ncs > mcs));
                if fits && index + 1 < opts.max_passes {
                    mesh = m;
                    checking = true;
                    log(&pass);
                    passes.push(pass);
                    continue;
                }
                stopped = format!(
                    "estimated error {e:.2e} < tolerance {:.2e} from the change between passes; the check pass {}",
                    opts.tolerance,
                    if fits { "is beyond the pass limit" } else { "does not fit the budget" }
                );
                log(&pass);
                passes.push(pass);
                break;
            }
            converged = true;
            stopped = if was_check {
                format!("estimated error {e:.2e} < tolerance {:.2e} (check pass, change {:.2e})", opts.tolerance, change.unwrap_or(0.0))
            } else {
                format!("estimated error {e:.2e} < tolerance {:.2e} (change {:.2e})", opts.tolerance, change.unwrap_or(0.0))
            };
            log(&pass);
            passes.push(pass);
            break;
        }
        if let Some(t) = opts.max_seconds
            && total_seconds >= t
        {
            stopped = format!("time budget ({t} s) spent");
            log(&pass);
            passes.push(pass);
            break;
        }
        if index + 1 >= opts.max_passes {
            log(&pass);
            passes.push(pass);
            break;
        }
        // where to refine
        let dft = res.dft.get(FIELD_MONITOR).ok_or_else(|| anyhow::anyhow!("the indicator's field monitor is missing from the results"))?;
        let comps: Vec<Component> = dft.fields.iter().filter_map(|f| Component::parse(&f.comp)).collect();
        let media = SampleMedia::new(&ps, &grid, &comps)?;
        let eta = indicator(&grid, dft, opts.indicator, inv, Some(&media));
        // first without shrinking the time step, then allowing it
        let axis_min = region_min_cells(&ps, &grid);
        let mut best: Option<(GeometryMesh, Vec<AxisRefinement>, usize)> = None;
        'modes: for keep in [Some(axis_min), None] {
            let mut frac = opts.fraction;
            for _ in 0..8 {
                let refs = mark(&grid, &eta, frac, opts.factor, opts.axes, hmin, keep);
                let mut m = mesh.clone();
                m.refine.extend(refs.iter().cloned());
                let ns = pass_simulation_from(sim, &m, freq, start);
                let ng = ns.build_grid()?;
                let nc = region_cells(&ns, &ng);
                let ncs = ng.num_cells() as f64 * (ns.run_time / ns.time_step(&ng)?).ceil();
                if opts.max_cells.is_some_and(|mc| nc > mc) || opts.max_cell_steps.is_some_and(|mcs| ncs > mcs) {
                    break;
                }
                if !refs.is_empty() {
                    best = Some((m, refs, nc));
                }
                if nc as f64 >= (1.0 + opts.min_growth) * cells as f64 {
                    break 'modes;
                }
                if frac >= 0.999 {
                    break;
                }
                frac += 0.5 * (1.0 - frac);
            }
        }
        let mut next = None;
        if let Some((m, refs, _)) = best {
            next = Some((m, refs));
        }
        match next {
            Some((m, refs)) => {
                pass.refined = refs;
                mesh = m;
                log(&pass);
                passes.push(pass);
            }
            None => {
                stopped = "budget: no refinement fits under max_cells / max_cell_steps".into();
                log(&pass);
                passes.push(pass);
                break;
            }
        }
    }
    Ok(AdaptHistory { passes, converged, stopped, mesh, indicator: opts.indicator })
}

/// Smallest cell of the region along each axis.
fn region_min_cells(sim: &Simulation, grid: &Grid) -> [f64; 3] {
    let mut out = [f64::INFINITY; 3];
    for (a, o) in out.iter_mut().enumerate() {
        let (lo, hi) = (sim.region.min[a], sim.region.max[a]);
        let tol = 1e-9 * (hi - lo).abs();
        *o = grid.edges(a).windows(2).filter(|w| w[0] >= lo - tol && w[1] <= hi + tol).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
    }
    out
}

/// Number of axes the refinement ranges touch (at least one).
fn refined_dims(refs: &[AxisRefinement], invariant: Option<usize>) -> usize {
    let n = (0..3).filter(|&a| Some(a) != invariant && refs.iter().any(|r| r.axis == a)).count();
    n.max(1)
}

fn region_cells(sim: &Simulation, grid: &Grid) -> usize {
    let mut n = 1;
    for a in 0..3 {
        let (lo, hi) = (sim.region.min[a], sim.region.max[a]);
        let tol = 1e-9 * (hi - lo).abs();
        n *= grid.edges(a).windows(2).filter(|w| w[0] >= lo - tol && w[1] <= hi + tol).count();
    }
    n
}

/// Outputs named on the command line: `flux:NAME` (the flux spectrum),
/// `mode:NAME` (|a+|^2 and |a-|^2 of every mode and frequency), `energy:NAME`
/// (the energy samples of an energy monitor).
pub fn named_outputs(names: &[String], res: &Results) -> Result<Vec<f64>> {
    let mut out = vec![];
    for n in names {
        let (kind, name) = n.split_once(':').ok_or_else(|| anyhow::anyhow!("output '{n}': use flux:NAME, mode:NAME or energy:NAME"))?;
        match kind {
            "flux" => out.extend(res.flux.get(name).ok_or_else(|| anyhow::anyhow!("no flux monitor '{name}'"))?.iter().copied()),
            "mode" => {
                let m = res.modes.get(name).ok_or_else(|| anyhow::anyhow!("no mode monitor '{name}'"))?;
                for (re, im) in m.amp_plus_re.iter().zip(&m.amp_plus_im).chain(m.amp_minus_re.iter().zip(&m.amp_minus_im)) {
                    out.extend(re.iter().zip(im).map(|(a, b)| a * a + b * b));
                }
            }
            "energy" => {
                let e = res.energy.get(name).ok_or_else(|| anyhow::anyhow!("no energy monitor '{name}'"))?;
                out.extend(e.energy.iter().copied());
            }
            _ => bail!("output '{n}': use flux:NAME, mode:NAME or energy:NAME"),
        }
    }
    Ok(out)
}
