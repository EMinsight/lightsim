//! The mesh report: cells, smallest step and the rule behind it, the time
//! step it implies, the worst grading and a memory estimate, for any mesh
//! type (a geometry mesh also says which rule sized every cell).

use super::{Reason, build_geometry, lines};
use crate::grid::{Grid, MeshSpec};
use crate::spec::Simulation;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// One axis of a [`MeshReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AxisReport {
    pub axis: usize,
    /// Nodes of the region (without absorbing layers).
    pub nodes: Vec<f64>,
    pub cells: usize,
    /// Cells added outside the region on the low and high side.
    pub outside_cells: [usize; 2],
    pub min_step: f64,
    /// Centre of the smallest cell (m).
    pub min_step_at: f64,
    pub min_step_reason: String,
    pub max_step: f64,
    /// Largest ratio of neighbouring cells, and where (m).
    pub worst_grading: f64,
    pub worst_grading_at: f64,
    /// Per cell: index into [`MeshReport::reasons`].
    pub cell_reason: Vec<u32>,
}

/// What a mesh is made of; see [`mesh_report`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshReport {
    /// "uniform", "auto", "explicit" or "geometry".
    pub mesh_type: String,
    pub axes: Vec<AxisReport>,
    /// Cells in the region, and with the absorbing layers.
    pub cells: usize,
    pub cells_total: usize,
    /// Time step (s) and the Courant fraction it uses.
    pub dt: f64,
    pub courant: f64,
    pub min_step: f64,
    pub min_step_axis: usize,
    pub min_step_at: f64,
    pub min_step_reason: String,
    pub worst_grading: f64,
    pub worst_grading_axis: usize,
    /// Approximate memory of the update (fields, coefficients, absorbing
    /// layers), bytes.
    pub memory_bytes: u64,
    /// The minimum-step guard of a geometry mesh (m).
    #[serde(default)]
    pub min_step_guard: Option<f64>,
    /// Steps of the run (`run_time / dt`).
    pub steps: usize,
    /// The Courant step without the smallest cells: the cells within 1 % of
    /// the smallest along the limiting axis replaced by the next size up on
    /// that axis (s), and how much faster the run would be.
    pub dt_without_smallest: f64,
    pub speedup_without_smallest: f64,
    pub reasons: Vec<Reason>,
    /// The rule that set the Courant step (see
    /// [`super::stability::TimeStepRule`]) and, when the simulation asked
    /// for another one, why it gave way.
    #[serde(default)]
    pub time_step_rule: super::stability::TimeStepRule,
    #[serde(default)]
    pub time_step_note: Option<String>,
    /// The step each rule would give with the simulation's Courant factor
    /// (s): the graded-mesh bound and that bound with the permittivity of
    /// every sample (before the limits of poles and sheets).
    #[serde(default)]
    pub dt_graded: f64,
    #[serde(default)]
    pub dt_media: f64,
    /// The step of the smallest cells with the Courant factor (s), what the
    /// default rule gives before the limits of poles and sheets.
    #[serde(default)]
    pub dt_smallest: f64,
}

fn reason_text(r: &Reason) -> String {
    if r.detail.is_empty() { r.rule.clone() } else { format!("{}: {}", r.rule, r.detail) }
}

/// The report of `sim`'s mesh.
pub fn mesh_report(sim: &Simulation) -> Result<MeshReport> {
    let grid = sim.build_grid()?;
    let dt = sim.time_step(&grid)?;
    let mesh_type = match &sim.mesh {
        MeshSpec::Uniform { .. } => "uniform",
        MeshSpec::Auto { .. } => "auto",
        MeshSpec::Explicit { .. } => "explicit",
        MeshSpec::Geometry(_) => "geometry",
    };
    let media = sim.media_table()?;
    let (builds, mut reasons, guard) = match &sim.mesh {
        MeshSpec::Geometry(g) => {
            let (b, r, guard) = build_geometry(sim, g, &media)?;
            (Some(b), r, Some(guard))
        }
        _ => (None, vec![Reason { rule: mesh_type.into(), detail: String::new() }], None),
    };
    let snapped = reasons.len();
    reasons.push(Reason { rule: "snap".into(), detail: "a cell between two fixed lines".into() });
    let mut axes = vec![];
    for a in 0..3 {
        let all = grid.edges(a);
        let (lo, hi) = (sim.region.min[a], sim.region.max[a]);
        let tol = 1e-9 * (hi - lo).abs().max(1e-30);
        let i0 = all.iter().position(|&x| (x - lo).abs() <= tol).unwrap_or(0);
        let i1 = all.iter().rposition(|&x| (x - hi).abs() <= tol).unwrap_or(all.len() - 1);
        let nodes: Vec<f64> = all[i0..=i1].to_vec();
        let n = nodes.len() - 1;
        let mut cell_reason = vec![0u32; n];
        if let Some(Some(b)) = builds.as_ref().map(|bs| &bs[a]) {
            let fixed: Vec<f64> = b.lines.fixed.iter().map(|f| f.x).collect();
            for i in 0..n {
                let (x0, x1) = (nodes[i], nodes[i + 1]);
                let (h, r) = lines::spacing_at(&b.plan, &b.lines.targets, 0.5 * (x0 + x1));
                let both_fixed = fixed.contains(&x0) && fixed.contains(&x1);
                cell_reason[i] = if both_fixed && x1 - x0 < 0.8 * h { snapped as u32 } else { r as u32 };
            }
        }
        let mut mn = (f64::INFINITY, 0usize);
        let mut mx = 0.0f64;
        for i in 0..n {
            let d = nodes[i + 1] - nodes[i];
            if d < mn.0 {
                mn = (d, i);
            }
            mx = mx.max(d);
        }
        let (wg, wi) = lines::worst_grading(&nodes);
        let invariant = sim.invariant() == Some(a);
        axes.push(AxisReport {
            axis: a,
            cells: n,
            outside_cells: [i0, all.len() - 1 - i1],
            min_step: mn.0,
            min_step_at: 0.5 * (nodes[mn.1] + nodes[mn.1 + 1]),
            min_step_reason: if invariant { "invariant axis (2-D)".into() } else { reason_text(&reasons[cell_reason[mn.1] as usize]) },
            max_step: mx,
            worst_grading: wg,
            worst_grading_at: nodes[wi.min(n - 1)],
            cell_reason,
            nodes,
        });
    }
    let inv = sim.invariant();
    let live: Vec<&AxisReport> = axes.iter().filter(|r| Some(r.axis) != inv).collect();
    let smallest = live.iter().min_by(|x, y| x.min_step.partial_cmp(&y.min_step).unwrap()).unwrap();
    let worst = live.iter().max_by(|x, y| x.worst_grading.partial_cmp(&y.worst_grading).unwrap()).unwrap();
    let cells = axes.iter().map(|r| r.cells).product();
    // the Courant step with the limiting axis' smallest cells taken away
    let courant_dt = |d: [f64; 3]| {
        let s: f64 = (0..3).filter(|a| Some(*a) != inv).map(|a| 1.0 / (d[a] * d[a])).sum();
        1.0 / s.sqrt()
    };
    let mut dmin = grid.min_cell_size();
    let base = courant_dt(dmin);
    let la = smallest.axis;
    let next = grid.edges(la).windows(2).map(|w| w[1] - w[0]).filter(|&d| d > 1.01 * dmin[la]).fold(f64::INFINITY, f64::min);
    if next.is_finite() {
        dmin[la] = next;
    }
    let speedup = courant_dt(dmin) / base;
    let cells_total = grid.num_cells();
    let media = sim.media_table()?;
    let (_, rule, note) = super::stability::courant_step(sim, &grid, &media)?;
    let dt_graded = sim.courant * super::stability::graded_courant_step(sim, &grid);
    let dt_media = sim.courant * super::stability::media_courant_step(sim, &grid, &media)?;
    let dt_smallest = sim.courant * crate::plan::courant_step(&grid, inv);
    Ok(MeshReport {
        mesh_type: mesh_type.into(),
        cells,
        cells_total,
        dt,
        courant: sim.courant,
        min_step: smallest.min_step,
        min_step_axis: smallest.axis,
        min_step_at: smallest.min_step_at,
        min_step_reason: smallest.min_step_reason.clone(),
        worst_grading: worst.worst_grading,
        worst_grading_axis: worst.axis,
        memory_bytes: memory_estimate(sim, &grid)?,
        min_step_guard: guard,
        steps: (sim.run_time / dt).ceil() as usize,
        dt_without_smallest: dt * speedup,
        speedup_without_smallest: speedup,
        reasons,
        axes,
        time_step_rule: rule,
        time_step_note: note,
        dt_graded,
        dt_media,
        dt_smallest,
    })
}

/// Bytes of the update arrays, as [`crate::plan::Plan::memory_bytes`]
/// counts them, without compiling: six field components and three
/// coefficient arrays per cell, three more for lossy or dispersive media and
/// three more for magnetic ones, and four auxiliary values per absorbing
/// cell.
pub fn memory_estimate(sim: &Simulation, grid: &Grid) -> Result<u64> {
    let r = std::mem::size_of::<crate::Real>() as u64;
    let n = grid.n();
    let cells = grid.num_cells() as u64;
    let media = sim.media_table()?;
    let mut per = 9u64;
    if media.iter().any(|m| m.is_lossy() || m.is_dispersive()) {
        per += 3;
    }
    if media.iter().any(|m| m.is_magnetic()) {
        per += 3;
    }
    let mut layer_cells = 0u64;
    for a in 0..3 {
        let b = sim.boundaries.axis(a);
        let plane = (n[(a + 1) % 3] * n[(a + 2) % 3]) as u64;
        layer_cells += (b[0].pml_layers() + b[1].pml_layers()) as u64 * plane;
    }
    Ok(cells * per * r + 4 * layer_cells * r)
}

impl MeshReport {
    /// A plain-text summary.
    pub fn text(&self) -> String {
        let mut s = String::new();
        let n: Vec<String> = self.axes.iter().map(|r| r.cells.to_string()).collect();
        s += &format!(
            "mesh: {}, {} cells ({:.3} M; {:.3} M with the absorbing layers)\n",
            self.mesh_type,
            n.join(" x "),
            self.cells as f64 * 1e-6,
            self.cells_total as f64 * 1e-6
        );
        s += "axis  cells   smallest     at (m)        largest      worst ratio  smallest cell set by\n";
        for r in &self.axes {
            s += &format!(
                "{:<5} {:<7} {:<12} {:<13} {:<12} {:<12} {}\n",
                ["x", "y", "z"][r.axis],
                r.cells,
                fmt_len(r.min_step),
                format!("{:.4e}", r.min_step_at),
                fmt_len(r.max_step),
                format!("{:.3}", r.worst_grading),
                r.min_step_reason
            );
        }
        use super::stability::TimeStepRule;
        let rule = match self.time_step_rule {
            TimeStepRule::SmallestCells => "set by the smallest cells",
            TimeStepRule::Graded => "the bound of the graded mesh",
            TimeStepRule::Media => "the bound of the graded mesh with its media",
        };
        s += &format!(
            "time step {:.4e} s (Courant fraction {}), {rule}; smallest {} along {} ({})\n",
            self.dt,
            self.courant,
            fmt_len(self.min_step),
            ["x", "y", "z"][self.min_step_axis],
            self.min_step_reason
        );
        if let Some(w) = &self.time_step_note {
            s += &format!("(time_step_rule gave way to the default: {w})\n");
        }
        if self.dt_graded > 0.0 && self.dt_smallest > 0.0 && self.time_step_rule == TimeStepRule::SmallestCells && self.time_step_note.is_none() {
            s += &format!(
                "opt-in steps (time_step_rule): \"graded\" {:.4e} s, \"media\" {:.4e} s ({:.2}x / {:.2}x the step of the smallest cells, before pole and sheet limits)\n",
                self.dt_graded,
                self.dt_media,
                self.dt_graded / self.dt_smallest,
                self.dt_media / self.dt_smallest
            );
        }
        s += &format!(
            "{} steps for run_time; without the smallest cells along {} the step would be {:.4e} s ({:.2}x fewer steps)\n",
            self.steps,
            ["x", "y", "z"][self.min_step_axis],
            self.dt_without_smallest,
            self.speedup_without_smallest
        );
        if let Some(g) = self.min_step_guard {
            s += &format!("minimum-step guard {}\n", fmt_len(g));
        }
        s += &format!("memory about {:.1} MB ({}-bit fields and coefficients, absorbing layers)\n", self.memory_bytes as f64 * 1e-6, 8 * std::mem::size_of::<crate::Real>());
        s
    }
}

/// A length with a unit: nm, um, mm or m.
pub fn fmt_len(v: f64) -> String {
    let a = v.abs();
    if a < 1e-6 {
        format!("{:.3} nm", v * 1e9)
    } else if a < 1e-3 {
        format!("{:.4} um", v * 1e6)
    } else if a < 1.0 {
        format!("{:.4} mm", v * 1e3)
    } else {
        format!("{v:.4} m")
    }
}
