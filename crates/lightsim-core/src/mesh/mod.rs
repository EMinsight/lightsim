//! Geometry-aware automatic mesh ([`GeometryMesh`], spec type `"geometry"`),
//! the mesh report ([`report`]) and error-driven adaptive refinement
//! ([`adapt`]).
//!
//! The mesh is rectilinear: each axis gets its own node list, built by
//! [`lines::build_axis`] from spacing targets and fixed lines that the rules
//! below collect from the simulation.
//!
//! * **Wavelength rule**: in every medium the cells are at most
//!   `wavelength / (n * steps_per_wavelength)`, `n` the real part of the
//!   complex index at the shortest wavelength of interest (dispersive media
//!   at that frequency, not their `eps_inf`). Conductors (PEC, or a complex
//!   index whose imaginary part exceeds its real part) take no wavelength
//!   rule inside: their fields decay from the surface.
//! * **Feature rule**: rays cast along each axis through the structures give
//!   every stretch of one medium between two other media: layers, traces and
//!   the gaps between structures. A stretch thinner than `feature_cells`
//!   cells of the wavelength rule gets `feature_cells` cells across (by
//!   default 3 at 20 cells per wavelength, growing in proportion with
//!   `steps_per_wavelength` above it).
//! * **Snapping**: planar faces normal to an axis (box faces, slab tops and
//!   bottoms, polygon edges normal to the axis, cylinder caps), sheet planes
//!   and the planes of mode sources, mode monitors and flux monitors become
//!   mesh lines. Lines closer than the merge tolerance are merged.
//! * **Metal-edge rule** ("thirds rule"): an edge of a metal sheet (every
//!   edge of a polygon normal to the axis, inner ones included) and a
//!   narrow face of a conductor get lines one third of the local cell inside
//!   the metal and two thirds outside it instead of a line on the face, which
//!   places the field singularity of the edge where a staircased conductor
//!   represents it best. A broad face of a perfect conductor at least two
//!   cells thick gets a line on the face, so that the wall sits exactly there
//!   (a closed body, `pec` with an RF `conductor` entry, holds its surface
//!   samples; a plain PEC box holds `[min, max)`, so on its upper face the
//!   line goes a hair inside). A conductor thinner than two cells gets one
//!   line through its middle.
//! * **Metal sheets and ports**: a line on the plane of every metal sheet
//!   (it goes to the nearest node plane), the sheet cuts the rays (the
//!   substrate between a strip and its ground is a layer), lines at the two
//!   ends of the gap of a lumped port and through a port that is a line or a
//!   sheet (both kept like sheet planes). A stretch that ends on a PEC or PMC wall of the region is a layer
//!   too; on a periodic axis the two end stretches are one.
//! * **Skin-depth rule**: inside a bulk conductor of finite conductivity (or
//!   a Drude/Lorentz metal) a band of two skin depths under each surface gets
//!   `skin_depth_cells` cells per skin depth. A body with a surface
//!   impedance (an RF `conductor` with a conductivity) gets none: no field
//!   enters it.
//! * Override boxes, per-axis refinement ranges (what the adaptive driver
//!   adds) and user lines.
//! * A **minimum-step guard**: no automatic rule asks for less than
//!   `min_step` (default: the finest wavelength-rule step / 50; / 1000 for
//!   gaps next to conductors), and lines closer than half the local target
//!   cell are merged.
//!
//! The spacing function (the finest target, spread with slope
//! `grading - 1`) is filled between fixed lines; neighbouring cells differ by
//! at most `grading`, snapped lines included (see [`lines`]), and no cell is
//! below half the spacing function except between two hard lines.

pub mod adapt;
pub mod features;
pub mod lines;
pub mod report;
pub mod stability;

use crate::constants::C0;
use crate::geometry::Shape;
use crate::grid::MeshOverride;
use crate::materials::Medium;
use crate::monitors::Monitor;
use crate::sources::Source;
use crate::spec::{Boundary, Simulation};
use anyhow::{Result, bail};
use lines::{AxisLines, AxisPlan, Fixed, Target};
use serde::{Deserialize, Serialize};

/// Geometry-aware automatic mesh (spec `{"type": "geometry", ...}`).
///
/// Build it with `GeometryMesh { wavelength, ..Default::default() }` so that
/// new options do not break the call.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GeometryMesh {
    /// Shortest vacuum wavelength of interest (m): the highest frequency.
    pub wavelength: f64,
    /// Cells per wavelength in each medium.
    pub steps_per_wavelength: f64,
    /// Largest ratio of neighbouring cells.
    pub grading: f64,
    /// Smallest cell the automatic rules may ask for (m). `None`: the finest
    /// wavelength-rule step / 50.
    pub min_step: Option<f64>,
    /// Largest cell anywhere (m).
    pub max_step: Option<f64>,
    /// Mesh lines on sheet planes, port planes and conductor faces (when the
    /// thirds rule is off), and the placement of dielectric faces below.
    pub snap: bool,
    /// Where planar faces between non-conductors go: on a line (`node`), at
    /// a cell centre (`centre`, the default) or anywhere (`free`).
    pub face_lines: FaceLines,
    /// Cells across any layer, trace or gap thinner than the wavelength rule
    /// would resolve with that many cells (0 turns the rule off). `None`
    /// (the default): [`DEFAULT_FEATURE_CELLS`] at 20 cells per wavelength,
    /// growing with the resolution (see [`GeometryMesh::feature_cells`]); a
    /// value given is used as given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_cells: Option<f64>,
    /// The thirds rule at conductor faces and sheet edges.
    pub metal_edges: bool,
    /// Cells per skin depth in a band under the surface of conductors of
    /// finite conductivity (0 turns the rule off).
    pub skin_depth_cells: f64,
    /// Boxes with a largest cell per axis.
    pub overrides: Vec<MeshOverride>,
    /// Ranges of one axis with a largest cell (what the adaptive driver adds).
    pub refine: Vec<AxisRefinement>,
    /// Extra mesh lines per axis (m).
    pub lines: [Vec<f64>; 3],
    /// Mirror planes, as in [`crate::grid::MeshSpec::Auto`]. Without one an
    /// axis whose rules are mirror symmetric about the centre of the region
    /// is built symmetric about it.
    pub symmetry: [Option<f64>; 3],
    /// Lines closer than this are merged (m). `None`: the minimum step.
    pub snap_tolerance: Option<f64>,
}

impl Default for GeometryMesh {
    fn default() -> Self {
        GeometryMesh {
            wavelength: 0.0,
            steps_per_wavelength: 20.0,
            grading: 1.3,
            min_step: None,
            max_step: None,
            snap: true,
            face_lines: FaceLines::Centre,
            feature_cells: None,
            metal_edges: true,
            skin_depth_cells: 2.0,
            overrides: vec![],
            refine: vec![],
            lines: [vec![], vec![], vec![]],
            symmetry: [None; 3],
            snap_tolerance: None,
        }
    }
}

/// Feature cells of the default at 20 cells per wavelength.
pub const DEFAULT_FEATURE_CELLS: f64 = 3.0;

impl GeometryMesh {
    /// The feature cells in force: the value given, or by default
    /// `max(3, round(3 * steps_per_wavelength / 20))`, so that a finer mesh
    /// (more cells per wavelength) also resolves thin layers, gaps and traces
    /// more finely, and the default at 20 cells per wavelength stays 3.
    pub fn feature_cells(&self) -> f64 {
        self.feature_cells.unwrap_or_else(|| DEFAULT_FEATURE_CELLS.max((DEFAULT_FEATURE_CELLS * self.steps_per_wavelength / 20.0).round()))
    }
}

/// Where the mesh puts a planar face between two non-conductors.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum FaceLines {
    /// A line on the face.
    Node,
    /// The face at the centre of a cell (lines half a cell on either side).
    #[default]
    Centre,
    /// No line: the face falls where it falls and the sub-pixel average
    /// represents it.
    Free,
}

/// Inside `[min, max]` along `axis` the cells are at most `step`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AxisRefinement {
    #[serde(deserialize_with = "crate::spec::de_axis")]
    pub axis: usize,
    pub min: f64,
    pub max: f64,
    pub step: f64,
}

/// Why a cell has its size: the rule and what it applied to.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Reason {
    pub rule: String,
    pub detail: String,
}

/// Fraction of the finest wavelength-rule step used as the default guard of
/// dielectric features (layers and gaps between non-conductors).
pub const MIN_STEP_FRACTION: f64 = 1.0 / 50.0;
/// The same for features that involve a conductor (traces, gaps between
/// conductors, metal edges, skin depths): much finer, because at radio
/// frequencies a trace a thousandth of the wavelength wide sets the fields.
pub const METAL_STEP_FRACTION: f64 = 1.0 / 1000.0;
/// Depth of the skin-depth band, in skin depths.
const SKIN_BAND: f64 = 2.0;

/// What the mesher knows about one medium at the highest frequency.
#[derive(Clone, Debug)]
struct MediumInfo {
    /// Real part of the index (largest over the axes).
    n_re: f64,
    /// Conductor: PEC, Re(eps) < 0, or a loss tangent above one.
    conductor: bool,
    /// A closed metal body (`pec` with an RF `conductor` entry): the E
    /// samples on its faces are held too, so a line on a face puts the
    /// conductor's surface exactly there.
    closed: bool,
    /// A perfect conductor (closed or not). A plain PEC box holds the
    /// samples in `[min, max)`: a line on its lower face is held, one on its
    /// upper face is not.
    pec: bool,
    /// Skin depth (m) of a conductor of finite conductivity whose fields
    /// enter the grid (a bulk conductor or a Drude/Lorentz metal).
    skin: Option<f64>,
    /// Skin depth (m) of a metal body with a surface impedance (`pec` with
    /// an RF `conductor` entry of finite conductivity): the impedance on its
    /// faces stands for the skin, the grid holds no field inside, so no band
    /// is meshed (the report names it).
    surface_skin: Option<f64>,
}

fn medium_info(m: &Medium, omega: f64) -> MediumInfo {
    if m.pec {
        let surface_skin = m
            .conductor
            .as_ref()
            .filter(|c| c.conductivity > 0.0)
            .map(|c| crate::rf::impedance::skin_depth(c.conductivity, omega / std::f64::consts::TAU));
        return MediumInfo { n_re: 1.0, conductor: true, closed: m.conductor.is_some(), pec: true, skin: None, surface_skin };
    }
    // a good conductor: Re(eps) < 0 or a loss tangent above one
    let (mut n_re, mut n_im) = (1.0f64, 0.0f64);
    let mut conductor = false;
    for k in 0..3 {
        let e = m.eps_complex(k, omega);
        conductor |= e.re < 0.0 || e.im.abs() > e.re.abs();
        let n = (e * m.mu[k].max(1e-300)).sqrt();
        n_re = n_re.max(n.re.abs());
        n_im = n_im.max(n.im.abs());
    }
    // a tensor medium: the largest diagonal element bounds the index
    if m.is_tensor() {
        let e = m.eps.iter().cloned().fold(1.0, f64::max) * m.mu.iter().cloned().fold(1.0, f64::max);
        n_re = n_re.max(e.sqrt());
    }
    let skin = (conductor && n_im > 0.0).then(|| C0 / (omega * n_im));
    MediumInfo { n_re, conductor, closed: false, pec: false, skin, surface_skin: None }
}

/// The plan and nodes of one axis of a geometry mesh.
#[derive(Clone, Debug)]
pub struct AxisBuild {
    pub plan: AxisPlan,
    pub lines: AxisLines,
    /// The minimum-step guard in force.
    pub min_step: f64,
}

/// Everything the rules collected, shared by the three axes.
pub struct GeometryContext<'a> {
    sim: &'a Simulation,
    spec: &'a GeometryMesh,
    /// (shape, medium index) in painting order, only the structures in the
    /// model (in 2-D: those the mid-plane cuts).
    shapes: Vec<(&'a Shape, usize)>,
    /// Structure index in `sim.structures` for each entry of `shapes`.
    owner: Vec<usize>,
    info: Vec<MediumInfo>,
    /// Index of each IndexGrid structure's own largest index, by entry.
    shape_n: Vec<Option<f64>>,
    bg: usize,
    pub reasons: Vec<Reason>,
    /// The guard of dielectric features.
    pub min_step: f64,
    /// The guard of features that involve a conductor.
    pub metal_step: f64,
    /// Default step (background wavelength rule, max_step).
    default_step: f64,
}

impl<'a> GeometryContext<'a> {
    pub fn new(sim: &'a Simulation, spec: &'a GeometryMesh, media: &'a [Medium]) -> Result<GeometryContext<'a>> {
        if !(spec.wavelength > 0.0 && spec.wavelength.is_finite()) {
            bail!("geometry mesh: wavelength must be positive (the shortest vacuum wavelength of interest)");
        }
        if !(spec.steps_per_wavelength > 0.0) {
            bail!("geometry mesh: steps_per_wavelength must be positive");
        }
        if !(spec.grading > 1.0) {
            bail!("geometry mesh: grading must be above 1 (the largest ratio of neighbouring cells)");
        }
        let omega = std::f64::consts::TAU * C0 / spec.wavelength;
        let info: Vec<MediumInfo> = media.iter().map(|m| medium_info(m, omega)).collect();
        let idx = |name: &str| media.iter().position(|m| m.name == name);
        let bg = idx(&sim.background).ok_or_else(|| anyhow::anyhow!("unknown background medium '{}'", sim.background))?;
        let mut shapes = vec![];
        let mut owner = vec![];
        let mut shape_n = vec![];
        for (i, s) in sim.structures.iter().enumerate() {
            if let Some((w, wl, wh)) = sim.slab() {
                let (bl, bh) = s.shape.bbox();
                let mid = 0.5 * (wl + wh);
                if mid < bl[w] || mid > bh[w] {
                    continue;
                }
            }
            let mi = idx(&s.medium).ok_or_else(|| anyhow::anyhow!("unknown medium '{}'", s.medium))?;
            shapes.push((&s.shape, mi));
            owner.push(i);
            shape_n.push(match &s.shape {
                Shape::IndexGrid { eps, eps_axes, mu, .. } => {
                    let mut e = eps.iter().cloned().fold(1.0, f64::max);
                    if let Some(ax) = eps_axes {
                        for v in ax {
                            e = e.max(v.iter().cloned().fold(1.0, f64::max));
                        }
                    }
                    let m = mu.iter().cloned().fold(1.0, f64::max).max(media[mi].mu.iter().cloned().fold(1.0, f64::max));
                    Some((e * m).sqrt())
                }
                _ => None,
            });
        }
        let n_bg = if info[bg].conductor { 1.0 } else { info[bg].n_re.max(1.0) };
        let step_of = |n: f64| spec.wavelength / (n * spec.steps_per_wavelength);
        let mut default_step = step_of(n_bg);
        if let Some(m) = spec.max_step {
            default_step = default_step.min(m);
        }
        // the finest wavelength step of the media in the model
        let mut finest = default_step;
        for (k, (_, mi)) in shapes.iter().enumerate() {
            let n = shape_n[k].unwrap_or(info[*mi].n_re);
            if !info[*mi].conductor {
                finest = finest.min(step_of(n));
            }
        }
        let min_step = spec.min_step.unwrap_or(finest * MIN_STEP_FRACTION);
        let metal_step = spec.min_step.unwrap_or(finest * METAL_STEP_FRACTION);
        let reasons = vec![
            Reason { rule: "wavelength".into(), detail: format!("background '{}'", sim.background) },
            Reason { rule: "grading".into(), detail: "kept within the grading bound next to a smaller cell".into() },
        ];
        Ok(GeometryContext { sim, spec, shapes, owner, info, shape_n, bg, reasons, min_step, metal_step, default_step })
    }

    fn reason(&mut self, rule: &str, detail: String) -> usize {
        if let Some(i) = self.reasons.iter().position(|r| r.rule == rule && r.detail == detail) {
            return i;
        }
        self.reasons.push(Reason { rule: rule.into(), detail });
        self.reasons.len() - 1
    }

    fn name_of(&self, entry: Option<usize>) -> String {
        match entry {
            Some(k) => {
                let s = &self.sim.structures[self.owner[k]];
                if s.name.is_empty() { format!("structure {} ({})", self.owner[k], s.medium) } else { format!("'{}' ({})", s.name, s.medium) }
            }
            None => format!("background ({})", self.sim.background),
        }
    }

    fn wl_step(&self, medium: usize, entry: Option<usize>) -> Option<f64> {
        let mi = &self.info[medium];
        if mi.conductor {
            return None;
        }
        let n = entry.and_then(|k| self.shape_n[k]).unwrap_or(mi.n_re).max(1e-6);
        Some(self.spec.wavelength / (n * self.spec.steps_per_wavelength))
    }

    /// The plan of axis `a` over the region `[lo, hi]`.
    pub fn axis_plan(&mut self, a: usize) -> AxisPlan {
        let sim = self.sim;
        let spec = self.spec;
        let (lo, hi) = (sim.region.min[a], sim.region.max[a]);
        let guard = self.min_step;
        let mguard = self.metal_step;
        let fcells = spec.feature_cells();
        let mut targets: Vec<Target> = vec![];
        let mut fixed: Vec<Fixed> = vec![];
        // faces between non-conductors, merged at the dielectric guard below
        let mut faces: Vec<Fixed> = vec![];
        // wavelength rule over each structure's extent
        for k in 0..self.shapes.len() {
            let (shape, mi) = self.shapes[k];
            let Some(st) = self.wl_step(mi, Some(k)) else { continue };
            let st = st.max(guard).min(self.default_step);
            let (bl, bh) = shape.bbox();
            if bh[a] > lo && bl[a] < hi && st < self.default_step {
                let r = self.reason("wavelength", format!("medium '{}'", sim.structures[self.owner[k]].medium));
                targets.push(Target { lo: bl[a].max(lo), hi: bh[a].min(hi), step: st, reason: r });
            }
        }
        // rays: faces, features, metal faces, skin bands
        let mut metal_faces: Vec<(f64, f64, usize, f64)> = vec![]; // (x, side, reason, metal thickness)
        let mut seen_t = std::collections::HashSet::new();
        let mut seen_f = std::collections::HashSet::new();
        let key = |x: f64| (x / (1e-6 * mguard.max(1e-30))).round() as i64;
        let slab = sim.slab();
        let bbs: Vec<([f64; 3], [f64; 3])> = self.shapes.iter().map(|(s, _)| s.bbox()).collect();
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        // the ends of the axis: a PEC or PMC wall closes a stretch that
        // touches it (a substrate on a ground plane is a layer), a periodic
        // axis joins its two end stretches, an absorbing boundary leaves them
        // open (the structures run on into it)
        let bnd = sim.boundaries.axis(a);
        let wall = [matches!(bnd[0], Boundary::Pec | Boundary::Pmc), matches!(bnd[1], Boundary::Pec | Boundary::Pmc)];
        let pec_end = [matches!(bnd[0], Boundary::Pec), matches!(bnd[1], Boundary::Pec)];
        let periodic = matches!(bnd[0], Boundary::Periodic | Boundary::Bloch { .. }) && matches!(bnd[1], Boundary::Periodic | Boundary::Bloch { .. });
        let sheets = sheet_list(sim);
        let mut probes: Vec<[f64; 3]> = vec![];
        for k in 0..self.shapes.len() {
            probes.extend(features::probe_points(self.shapes[k].0, a));
        }
        for s in sheets.iter().filter(|s| s.metal && s.axis == a) {
            probes.extend(s.probe_points(sim));
        }
        for mut p in probes {
            if let Some((w, wl, wh)) = slab {
                p[w] = 0.5 * (wl + wh);
            }
            let cand: Vec<usize> = (0..self.shapes.len())
                .filter(|&j| p[b] >= bbs[j].0[b] && p[b] <= bbs[j].1[b] && p[c] >= bbs[j].0[c] && p[c] <= bbs[j].1[c])
                .collect();
            let runs = features::paint(&self.shapes, &cand, a, p, lo, hi);
            let cuts: Vec<f64> = sheets.iter().filter(|s| s.metal && s.axis == a && s.position > lo && s.position < hi && s.contains(p)).map(|s| s.position).collect();
            let runs = features::split_at_sheets(runs, &cuts);
            let bgm = self.bg;
            let med_of = |r: &features::Run| if r.medium == usize::MAX { bgm } else { r.medium };
            // a periodic axis: the two end stretches are one when they hold
            // the same medium
            let wrap = periodic && runs.len() > 1 && med_of(&runs[0]) == med_of(&runs[runs.len() - 1]);
            for (ri, r) in runs.iter().enumerate() {
                let med = med_of(r);
                let is_metal = self.info[med].conductor;
                // faces: the upper face of each run (the lower one is its
                // neighbour's); a sheet there has its own line
                if !r.open_hi && !r.sheet_hi && ri + 1 < runs.len() {
                    let nb = &runs[ri + 1];
                    let nmed = med_of(nb);
                    let n_metal = self.info[nmed].conductor;
                    let x = r.hi;
                    // a broad face of a perfect conductor at least two cells
                    // thick (wider than two cells of the medium in front of
                    // it along both other axes): a line on the face puts the
                    // wall where it is; the thirds rule is for edges, where
                    // the field is singular. A plain PEC box holds the
                    // samples in [min, max): on its upper face the line goes
                    // 1e-4 of the wavelength step inside (far above the
                    // ownership tolerance, 1e-6 of the smallest cell), so
                    // that it is held
                    let (broad, nudge) = {
                        let (mr, dr, dmed) = if is_metal { (r, nb, nmed) } else { (nb, r, med) };
                        let mmed = if is_metal { med } else { nmed };
                        let h = self.wl_step(dmed, dr.owner).unwrap_or(self.default_step).min(self.default_step);
                        let thick = mr.open_lo || mr.open_hi || mr.hi - mr.lo >= 2.0 * h;
                        let wide = mr.owner.is_some_and(|k| {
                            let (bl, bh) = bbs[k];
                            bh[b] - bl[b] >= 2.0 * h && bh[c] - bl[c] >= 2.0 * h
                        });
                        let nudge = if is_metal && !self.info[mmed].closed { -1e-4 * h } else { 0.0 };
                        (self.info[mmed].pec && thick && wide, nudge)
                    };
                    if spec.metal_edges && is_metal != n_metal && r.planar_hi && broad {
                        if seen_f.insert((key(x), 1)) {
                            let owner = if is_metal { r.owner } else { nb.owner };
                            let rr = self.reason("metal face", format!("face of {} at {:.6e} m", self.name_of(owner), x));
                            fixed.push(Fixed { x: x + nudge, hard: false, reason: rr });
                        }
                    } else if spec.metal_edges && is_metal != n_metal && r.planar_hi {
                        // metal on the low side (-1) or the high side (+1)
                        let (side, owner, thick) = if is_metal { (-1.0, r.owner, r.hi - r.lo) } else { (1.0, nb.owner, nb.hi - nb.lo) };
                        if seen_f.insert((key(x), 1)) {
                            let rr = self.reason("metal edge", format!("face of {} at {:.6e} m", self.name_of(owner), x));
                            metal_faces.push((x, side, rr, thick));
                        }
                    } else if spec.snap && r.planar_hi && seen_f.insert((key(x), 0)) {
                        let rr = self.reason("snap", format!("face between {} and {}", self.name_of(r.owner), self.name_of(nb.owner)));
                        if is_metal || n_metal {
                            fixed.push(Fixed { x, hard: false, reason: rr })
                        } else {
                            faces.push(Fixed { x, hard: false, reason: rr })
                        }
                    }
                }
                // skin-depth band under each face of a resistive conductor
                // (at planar faces only: a slanted or curved surface crosses
                // every ray somewhere else, and a band at each crossing would
                // refine a whole stretch of the axis; not at the ends of the
                // region, where the conductor runs on)
                let t = r.hi - r.lo;
                if spec.skin_depth_cells > 0.0
                    && let Some(d) = self.info[med].skin
                    && seen_t.insert((key(r.lo), key(r.hi), 1))
                {
                    let st = (d / spec.skin_depth_cells).max(mguard);
                    let rr = self.reason("skin depth", format!("{} (skin depth {:.3e} m)", self.name_of(r.owner), d));
                    let (face_lo, face_hi) = (r.planar_lo && !r.open_lo, r.planar_hi && !r.open_hi);
                    if t <= 2.0 * SKIN_BAND * d {
                        if face_lo || face_hi {
                            targets.push(Target { lo: r.lo, hi: r.hi, step: st, reason: rr });
                        }
                    } else {
                        if face_lo {
                            targets.push(Target { lo: r.lo, hi: r.lo + SKIN_BAND * d, step: st, reason: rr });
                        }
                        if face_hi {
                            targets.push(Target { lo: r.hi - SKIN_BAND * d, hi: r.hi, step: st, reason: rr });
                        }
                    }
                }
                if let Some(d) = self.info[med].surface_skin {
                    self.reason("surface impedance", format!("{} (skin depth {:.3e} m): the impedance on its faces models the skin, no band", self.name_of(r.owner), d));
                }
                // feature rule: the thickness of the stretch, the two end
                // stretches of a periodic axis together; a stretch that runs
                // into an absorbing boundary is not a feature
                let first = ri == 0;
                let last = ri + 1 == runs.len();
                let t = if wrap && (first || last) && runs.len() > 1 {
                    (runs[0].hi - runs[0].lo) + (runs[runs.len() - 1].hi - runs[runs.len() - 1].lo)
                } else {
                    t
                };
                let closed_lo = !r.open_lo || wall[0] || periodic;
                let closed_hi = !r.open_hi || wall[1] || periodic;
                if !(closed_lo && closed_hi) || (r.open_lo && r.open_hi && !wall[0] && !wall[1]) {
                    continue;
                }
                // a perfect conductor (no field inside) that runs into a PEC
                // or PMC wall of the region has a field on one side only, at
                // its face, which has its own line: its thickness is no
                // feature (a metal block around a cavity, out to the region's
                // walls, would otherwise take feature cells that set the time
                // step); it keeps two cells across. A metal wall with fields
                // on both sides (a hollow body in open space, an iris) stays
                // a feature: its two faces must both be right. So does a body
                // with a surface impedance: its update reads the cells on the
                // metal side of its face, and with the default cells there
                // instead of the feature cells the copper cavity's Q moved
                // from +0.25 / +0.14 % to +1.5 / -1.0 % at 10 / 20 cells per
                // wavelength
                if is_metal && self.info[med].pec && self.info[med].surface_skin.is_none() && ((r.open_lo && wall[0]) || (r.open_hi && wall[1])) {
                    let local = self.default_step;
                    if t / 2.0 < local && seen_t.insert((key(r.lo), key(r.hi), 0)) {
                        let rr = self.reason("metal wall", format!("{} {:.4e} m thick at {:.6e} m, out to the region's wall (two cells: no field inside)", self.name_of(r.owner), t, r.lo));
                        targets.push(Target { lo: r.lo, hi: r.hi, step: (t / 2.0).max(guard), reason: rr });
                    }
                    continue;
                }
                if fcells > 0.0 {
                    let local = self.wl_step(med, r.owner).unwrap_or(self.default_step).min(self.default_step);
                    let st = t / fcells;
                    if st < local && seen_t.insert((key(r.lo), key(r.hi), 0)) {
                        let what = if r.owner.is_none() {
                            "gap"
                        } else if is_metal {
                            "trace"
                        } else {
                            "layer"
                        };
                        let rr = self.reason("feature", format!("{what} of {} {:.4e} m thick at {:.6e} m", self.name_of(r.owner), t, r.lo));
                        // the conductor guard for a gap next to a conductor
                        // (the field concentrates there) and for a
                        // conductor's width; the dielectric guard for a
                        // conductor's thickness (along the thinnest side of
                        // its box), so that a metal layer far thinner than
                        // the wavelength step (copper on a board) becomes
                        // one line, like a sheet
                        let metal_near = if is_metal {
                            r.owner.is_none_or(|k| {
                                let (bl, bh) = bbs[k];
                                let thin = (0..3).min_by(|&p, &q| (bh[p] - bl[p]).partial_cmp(&(bh[q] - bl[q])).unwrap()).unwrap();
                                thin != a
                            })
                        } else {
                            r.sheet_lo
                                || r.sheet_hi
                                || (r.open_lo && pec_end[0])
                                || (r.open_hi && pec_end[1])
                                || [ri.wrapping_sub(1), ri + 1].iter().any(|&q| runs.get(q).is_some_and(|n| self.info[med_of(n)].conductor))
                        };
                        targets.push(Target { lo: r.lo, hi: r.hi, step: st.max(if metal_near { mguard } else { guard }), reason: rr });
                    }
                }
            }
        }
        // sheets: planes are hard lines; patch edges are metal edges
        for sh in &sheets {
            if sh.axis == a {
                if sh.position > lo && sh.position < hi {
                    let rr = self.reason("sheet", format!("plane of {} '{}'", sh.kind(), sh.name));
                    fixed.push(Fixed { x: sh.position, hard: true, reason: rr });
                }
                continue;
            }
            if let Some((e0, e1)) = sh.extent(a) {
                let t = e1 - e0;
                for (x, side) in [(e0, 1.0), (e1, -1.0)] {
                    if x > lo && x < hi {
                        if spec.metal_edges {
                            let rr = self.reason("metal edge", format!("edge of {} '{}' at {:.6e} m", sh.kind(), sh.name, x));
                            metal_faces.push((x, side, rr, t));
                        } else if spec.snap {
                            let rr = self.reason("snap", format!("edge of {} '{}'", sh.kind(), sh.name));
                            fixed.push(Fixed { x, hard: false, reason: rr });
                        }
                    }
                }
                if fcells > 0.0 && t > 0.0 && t / fcells < self.default_step && e1 > lo && e0 < hi {
                    let rr = self.reason("feature", format!("{} '{}' {:.4e} m wide", sh.kind(), sh.name, t));
                    targets.push(Target { lo: e0.max(lo), hi: e1.min(hi), step: (t / fcells).max(mguard), reason: rr });
                }
                // a polygon's other edges normal to this axis (the sides of a
                // feed line inside the patch's extent, a notch) are metal
                // edges as well, and the metal between such an edge and the
                // polygon's next boundary along the axis is a feature
                for (x, side, w) in sh.inner_edges(a, e0, e1) {
                    if !(x > lo && x < hi) {
                        continue;
                    }
                    if spec.metal_edges {
                        let rr = self.reason("metal edge", format!("edge of {} '{}' at {:.6e} m", sh.kind(), sh.name, x));
                        metal_faces.push((x, side, rr, w));
                    } else if spec.snap {
                        let rr = self.reason("snap", format!("edge of {} '{}'", sh.kind(), sh.name));
                        fixed.push(Fixed { x, hard: false, reason: rr });
                    }
                    let (w0, w1) = if side > 0.0 { (x, x + w) } else { (x - w, x) };
                    if fcells > 0.0 && w > 0.0 && w / fcells < self.default_step && w1 > lo && w0 < hi {
                        let rr = self.reason("feature", format!("{} '{}' {:.4e} m wide at {:.6e} m", sh.kind(), sh.name, w, w0));
                        targets.push(Target { lo: w0.max(lo), hi: w1.min(hi), step: (w / fcells).max(mguard), reason: rr });
                    }
                }
            }
        }
        sheet_gaps(self, &sheets, a, lo, hi, mguard, &mut targets);
        let faces = merge_soft(faces, guard);
        // port and monitor planes (placed last, where nothing else is)
        let mut planes: Vec<(f64, usize)> = vec![];
        if spec.snap {
            let mut found: Vec<(f64, String)> = vec![];
            for s in &sim.sources {
                if let Source::Mode { axis, position, name, .. } = s
                    && *axis == a
                {
                    found.push((*position, format!("mode source '{name}'")));
                }
            }
            for m in &sim.monitors {
                match m {
                    Monitor::Mode { axis, position, name, .. } | Monitor::Flux { axis, position, name, .. } if *axis == a => {
                        found.push((*position, format!("monitor '{name}'")))
                    }
                    _ => {}
                }
            }
            // (lumped ports that are a line or a sheet across this axis: hard
            // lines below)
            for (x, what) in found {
                if x > lo && x < hi {
                    let rr = self.reason("snap", format!("plane of {what}"));
                    planes.push((x, rr));
                }
            }
        }
        // lumped ports: the two ends of the gap are lines (the terminals
        // should end on node planes there), and so is the plane of a port
        // that is a line or a sheet across this axis (a probe, an edge
        // feed): the port goes to the nearest node plane, and a line placed
        // after the metal edges could be crowded out by the thirds rule of
        // the strip that ends there
        for p in &sim.lumped_ports {
            if p.axis == a && p.max[a] > p.min[a] {
                for x in [p.min[a], p.max[a]] {
                    if x > lo && x < hi {
                        let rr = self.reason("port", format!("end of the gap of lumped port '{}'", p.name));
                        fixed.push(Fixed { x, hard: true, reason: rr });
                    }
                }
            }
            if spec.snap && p.axis != a && p.max[a] - p.min[a] <= 0.0 {
                let x = p.min[a];
                if x > lo && x < hi {
                    let rr = self.reason("port", format!("plane of lumped port '{}'", p.name));
                    fixed.push(Fixed { x, hard: true, reason: rr });
                }
            }
        }
        // override boxes, refinement ranges, user lines
        let mut explicit_min = f64::INFINITY;
        for (i, o) in spec.overrides.iter().enumerate() {
            if o.max[a] > lo && o.min[a] < hi && o.dx[a] > 0.0 {
                let rr = self.reason("override", format!("box {i}"));
                targets.push(Target { lo: o.min[a].max(lo), hi: o.max[a].min(hi), step: o.dx[a], reason: rr });
                explicit_min = explicit_min.min(o.dx[a]);
            }
        }
        for (i, r) in spec.refine.iter().enumerate() {
            if r.axis == a && r.max > lo && r.min < hi && r.step > 0.0 {
                let rr = self.reason("refine", format!("range {i}"));
                targets.push(Target { lo: r.min.max(lo), hi: r.max.min(hi), step: r.step, reason: rr });
                explicit_min = explicit_min.min(r.step);
            }
        }
        for &x in &spec.lines[a] {
            if x > lo && x < hi {
                let rr = self.reason("line", format!("user line at {x:.6e} m"));
                fixed.push(Fixed { x, hard: true, reason: rr });
            }
        }
        let min_step = mguard.min(explicit_min);
        let mut plan = AxisPlan {
            lo,
            hi,
            default_step: self.default_step,
            default_reason: 0,
            targets,
            fixed,
            grading: spec.grading,
            merge_tol: spec.snap_tolerance.unwrap_or(min_step),
            min_step,
            symmetry: spec.symmetry[a],
            grading_reason: 1,
        };
        // Line placements, by priority: metal faces (thirds rule), then
        // dielectric faces, then port planes. One plane can be a metal face
        // in one place and a dielectric face in another (electrodes on a
        // film); a placement that would crowd an accepted one (lines closer
        // than a quarter cell) is dropped, which keeps the cells near shared
        // planes whole instead of slivers.
        let mut taken: Vec<(f64, f64)> = plan.fixed.iter().map(|f| {
            let h = cell_at(&plan, f.x, 0.5, 0.5, min_step);
            (f.x - 0.25 * h, f.x + 0.25 * h)
        }).collect();
        let free = |taken: &[(f64, f64)], l: f64, u: f64| taken.iter().all(|&(a0, a1)| u <= a0 || l >= a1);
        let accept = |plan: &mut AxisPlan, taken: &mut Vec<(f64, f64)>, xs: &[f64], tgt: Option<(f64, f64, f64)>, pad: f64, reason: usize| -> bool {
            let l = xs.iter().cloned().fold(f64::INFINITY, f64::min) - pad;
            let u = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + pad;
            if !free(taken, l, u) {
                return false;
            }
            taken.push((l, u));
            for &x in xs {
                plan.fixed.push(Fixed { x, hard: false, reason });
            }
            if let Some((t0, t1, st)) = tgt {
                plan.targets.push(Target { lo: t0, hi: t1, step: st, reason });
            }
            true
        };
        // thirds rule: lines h/3 inside and 2h/3 outside each metal face, h
        // the local cell of the other rules
        for (x, side, rr, thick) in metal_faces {
            let h = if side > 0.0 { cell_at(&plan, x, 2.0 / 3.0, 1.0 / 3.0, min_step) } else { cell_at(&plan, x, 1.0 / 3.0, 2.0 / 3.0, min_step) };
            if thick < 2.0 * h {
                // a metal thinner than two cells: one line through its
                // middle, so that a staircased conductor keeps a row of
                // samples inside it (lines on its two faces could leave none,
                // and the conductor would vanish from the grid)
                accept(&mut plan, &mut taken, &[x + side * 0.5 * thick], None, 0.25 * h, rr);
                continue;
            }
            let inside = x + side * h / 3.0;
            let outside = x - side * 2.0 * h / 3.0;
            let (l, u) = if inside < outside { (inside, outside) } else { (outside, inside) };
            accept(&mut plan, &mut taken, &[inside, outside], Some((l, u, h)), 0.25 * h, rr);
        }
        // dielectric faces: on a line, or at the centre of a cell of the local size
        for (k, f) in faces.iter().copied().enumerate() {
            let h = cell_at(&plan, f.x, 0.5, 0.5, min_step);
            match spec.face_lines {
                FaceLines::Node => {
                    accept(&mut plan, &mut taken, &[f.x], None, 0.25 * h, f.reason);
                }
                FaceLines::Free => {}
                FaceLines::Centre => {
                    // a face closer than a cell to the next one: a layer
                    // below the resolution, left to the sub-pixel average
                    let near = |q: Option<&Fixed>| q.is_some_and(|g| (g.x - f.x).abs() < h);
                    if near(faces.get(k + 1)) || (k > 0 && near(faces.get(k - 1))) {
                        continue;
                    }
                    let (l, u) = (f.x - 0.5 * h, f.x + 0.5 * h);
                    accept(&mut plan, &mut taken, &[l, u], Some((l, u, h)), 0.25 * h, f.reason);
                }
            }
        }
        for (x, rr) in planes {
            let h = cell_at(&plan, x, 0.5, 0.5, min_step);
            accept(&mut plan, &mut taken, &[x], None, 0.25 * h, rr);
        }
        plan
    }

    /// Plan and build axis `a`.
    pub fn build(&mut self, a: usize) -> AxisBuild {
        let plan = self.axis_plan(a);
        let lines = lines::build_axis(&plan);
        AxisBuild { min_step: plan.min_step, plan, lines }
    }
}

/// The size of a single cell `[x - below h, x + above h]` that the spacing
/// function allows everywhere inside it (its smallest value over the cell),
/// so that the fill keeps it one cell.
fn cell_at(plan: &AxisPlan, x: f64, below: f64, above: f64, floor: f64) -> f64 {
    let at = |y: f64| lines::spacing_at(plan, &plan.targets, y).0;
    let mut h = at(x).max(floor);
    for _ in 0..4 {
        let mut m = h;
        for k in 0..=8 {
            let y = x - below * h + (below + above) * h * k as f64 / 8.0;
            m = m.min(at(y));
        }
        h = m.max(floor);
    }
    h
}

/// Merge soft lines closer than `tol` into their mean.
fn merge_soft(mut v: Vec<Fixed>, tol: f64) -> Vec<Fixed> {
    v.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());
    let mut out: Vec<Fixed> = vec![];
    let mut group: Vec<Fixed> = vec![];
    for f in v {
        if let Some(g0) = group.first()
            && f.x - g0.x > tol
        {
            let x = group.iter().map(|g| g.x).sum::<f64>() / group.len() as f64;
            out.push(Fixed { x, ..group[0] });
            group.clear();
        }
        group.push(f);
    }
    if !group.is_empty() {
        let x = group.iter().map(|g| g.x).sum::<f64>() / group.len() as f64;
        out.push(Fixed { x, ..group[0] });
    }
    out
}

/// A zero-thickness sheet as the mesher sees it: a conducting sheet
/// ([`crate::sheet::Sheet`], `metal = false`) or a metal sheet
/// ([`crate::rf::MetalSheet`], `metal = true`: a trace, patch or ground
/// plane, which the rays treat as a conductor).
struct SheetInfo<'a> {
    name: &'a str,
    axis: usize,
    position: f64,
    min: Option<[f64; 3]>,
    max: Option<[f64; 3]>,
    polygon: Option<&'a [[f64; 2]]>,
    metal: bool,
}

impl SheetInfo<'_> {
    fn kind(&self) -> &'static str {
        if self.metal { "metal sheet" } else { "sheet" }
    }

    /// Extent of the patch along an in-plane axis `a` (`None`: the whole plane).
    fn extent(&self, a: usize) -> Option<(f64, f64)> {
        match (&self.min, &self.max, &self.polygon) {
            (Some(mn), Some(mx), _) => Some((mn[a].min(mx[a]), mn[a].max(mx[a]))),
            (_, _, Some(poly)) if !poly.is_empty() => {
                let (u, _) = crate::sheet::in_plane(self.axis);
                let i = if a == u { 0 } else { 1 };
                let lo = poly.iter().map(|q| q[i]).fold(f64::INFINITY, f64::min);
                let hi = poly.iter().map(|q| q[i]).fold(f64::NEG_INFINITY, f64::max);
                Some((lo, hi))
            }
            _ => None,
        }
    }

    /// The edges of a polygon patch normal to the in-plane axis `a` other
    /// than its extent `[e0, e1]` along `a` (those have their own rule):
    /// `(coordinate, side of the metal (+1: towards +a), width of the metal
    /// from the edge to the polygon's next boundary along a)`.
    fn inner_edges(&self, a: usize, e0: f64, e1: f64) -> Vec<(f64, f64, f64)> {
        let Some(poly) = self.polygon else { return vec![] };
        let (u, _) = crate::sheet::in_plane(self.axis);
        let (i, j) = if a == u { (0, 1) } else { (1, 0) };
        let n = poly.len();
        let tol = 1e-9 * (e1 - e0).abs().max(1e-30);
        let mut out: Vec<(f64, f64, f64)> = vec![];
        for k in 0..n {
            let (p, q) = (poly[k], poly[(k + 1) % n]);
            if (p[i] - q[i]).abs() > tol || (p[j] - q[j]).abs() <= tol {
                continue;
            }
            let x = p[i];
            if (x - e0).abs() <= tol || (x - e1).abs() <= tol {
                continue;
            }
            // the metal side: a point just off the middle of the edge
            let m = 0.5 * (p[j] + q[j]);
            let at = |c: f64| -> bool {
                let mut pt = [0.0; 2];
                pt[i] = c;
                pt[j] = m;
                crate::geometry::point_in_polygon(poly, pt[0], pt[1])
            };
            let d = 1e-6 * (e1 - e0).abs();
            let side = match (at(x + d), at(x - d)) {
                (true, false) => 1.0,
                (false, true) => -1.0,
                _ => continue,
            };
            // the next boundary along a on the metal side (crossings of the
            // polygon's edges with the line through the edge's middle)
            let mut w = f64::INFINITY;
            for r in 0..n {
                let (s0, s1) = (poly[r], poly[(r + 1) % n]);
                if (s0[j] > m) == (s1[j] > m) {
                    continue;
                }
                let c = s0[i] + (m - s0[j]) / (s1[j] - s0[j]) * (s1[i] - s0[i]);
                let dist = (c - x) * side;
                if dist > tol {
                    w = w.min(dist);
                }
            }
            if w.is_finite() && !out.iter().any(|o| (o.0 - x).abs() <= tol && o.1 == side) {
                out.push((x, side, w));
            }
        }
        out
    }

    /// The bounding rectangle of the patch, clipped to the region.
    fn rect(&self, sim: &Simulation) -> ([f64; 3], [f64; 3]) {
        let (mut mn, mut mx) = (sim.region.min, sim.region.max);
        let (u, v) = crate::sheet::in_plane(self.axis);
        for q in [u, v] {
            if let Some((l, h)) = self.extent(q) {
                mn[q] = l.max(sim.region.min[q]);
                mx[q] = h.min(sim.region.max[q]);
            }
        }
        (mn, mx)
    }

    /// Whether the point `p` lies on the patch (its in-plane coordinates).
    fn contains(&self, p: [f64; 3]) -> bool {
        let (u, v) = crate::sheet::in_plane(self.axis);
        if let (Some(mn), Some(mx)) = (self.min, self.max) {
            return [u, v].iter().all(|&q| p[q] >= mn[q].min(mx[q]) && p[q] <= mn[q].max(mx[q]));
        }
        if let Some(poly) = self.polygon {
            return crate::geometry::point_in_polygon(poly, p[u], p[v]);
        }
        true
    }

    /// Points of the patch for rays normal to it: its centre and points just
    /// inside its corners.
    fn probe_points(&self, sim: &Simulation) -> Vec<[f64; 3]> {
        let (mn, mx) = self.rect(sim);
        let (u, v) = crate::sheet::in_plane(self.axis);
        let mut out = vec![];
        for fu in [0.5, 0.02, 0.98] {
            for fv in [0.5, 0.02, 0.98] {
                let mut p = [self.position; 3];
                p[u] = mn[u] + fu * (mx[u] - mn[u]);
                p[v] = mn[v] + fv * (mx[v] - mn[v]);
                if self.contains(p) {
                    out.push(p);
                }
            }
        }
        out
    }
}

/// The conducting sheets and the metal sheets of a simulation.
fn sheet_list(sim: &Simulation) -> Vec<SheetInfo<'_>> {
    let mut out: Vec<SheetInfo> = sim
        .sheets
        .iter()
        .map(|s| SheetInfo { name: &s.name, axis: s.axis, position: s.position, min: s.min, max: s.max, polygon: s.polygon.as_deref(), metal: false })
        .collect();
    out.extend(
        sim.metal_sheets
            .iter()
            .map(|s| SheetInfo { name: &s.name, axis: s.axis, position: s.position, min: s.min, max: s.max, polygon: s.polygon.as_deref(), metal: true }),
    );
    out
}

/// Gaps between the patches of sheets in one plane, along `a` (the gaps of
/// a coplanar line drawn as metal sheets, say).
fn sheet_gaps(ctx: &mut GeometryContext, sheets: &[SheetInfo], a: usize, lo: f64, hi: f64, guard: f64, targets: &mut Vec<Target>) {
    let spec = ctx.spec;
    let fcells = spec.feature_cells();
    if fcells <= 0.0 {
        return;
    }
    let mut found = vec![];
    for (i, s) in sheets.iter().enumerate() {
        if s.axis == a {
            continue;
        }
        let (Some((_, s1)), true) = (s.extent(a), s.min.is_some() || s.polygon.is_some()) else { continue };
        let other = 3 - a - s.axis;
        let so = s.extent(other);
        for (j, t) in sheets.iter().enumerate() {
            if j == i || t.axis != s.axis || t.position != s.position {
                continue;
            }
            let Some((t0, _)) = t.extent(a) else { continue };
            if let (Some((s_lo, s_hi)), Some((t_lo, t_hi))) = (so, t.extent(other))
                && (t_lo > s_hi || t_hi < s_lo)
            {
                continue;
            }
            let g = t0 - s1;
            if g > 0.0 && g / fcells < ctx.default_step {
                found.push((s1, t0, g, s.name.to_string(), t.name.to_string()));
            }
        }
    }
    for (x0, x1, g, n0, n1) in found {
        if x1 > lo && x0 < hi {
            let rr = ctx.reason("feature", format!("gap of {g:.4e} m between sheets '{n0}' and '{n1}'"));
            targets.push(Target { lo: x0.max(lo), hi: x1.min(hi), step: (g / fcells).max(guard), reason: rr });
        }
    }
}

/// The node lists of the region (without absorbing layers) of a simulation
/// with a geometry mesh, one per axis (`None` on the invariant axis of a
/// 2-D simulation), and the reasons table.
pub fn build_geometry(sim: &Simulation, spec: &GeometryMesh, media: &[Medium]) -> Result<([Option<AxisBuild>; 3], Vec<Reason>, f64)> {
    let mut ctx = GeometryContext::new(sim, spec, media)?;
    for a in 0..3 {
        if let Some(c) = spec.symmetry[a]
            && sim.invariant() != Some(a)
            && !(c > sim.region.min[a] && c < sim.region.max[a])
        {
            bail!("mesh symmetry plane {c:e} along axis {a} is outside the region [{:e}, {:e}]", sim.region.min[a], sim.region.max[a]);
        }
    }
    let mut out: [Option<AxisBuild>; 3] = [None, None, None];
    for (a, o) in out.iter_mut().enumerate() {
        if sim.invariant() == Some(a) {
            continue;
        }
        *o = Some(ctx.build(a));
    }
    let guard = ctx.min_step;
    Ok((out, ctx.reasons, guard))
}

#[cfg(test)]
mod tests;
