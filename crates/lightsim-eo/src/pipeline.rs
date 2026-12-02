//! The electro-optic pipeline from a JSON spec (`lightsim electro-optic
//! SPEC.json`): RF field -> Pockels coupling -> optical response, natively.
//!
//! ```json
//! {
//!   "wavelength": 1.55e-6,
//!   "device": {"tfln": {"gap": 5e-6, "width_top": 0.8e-6, ...}},   // or "section": {...}
//!   "rf": {"route": "fem-2d" | "grid-3d" | "fields", "drive": {"signal": 1, "ground1": 0, "ground2": 0},
//!          "outer": "neumann" | "ground",
//!          "grid": {"h_fine": 20e-9, "h_coarse": 0.25e-6, "fine": [x0, y0, x1, y1], "z": [..], "z_sample": 0},
//!          "fields": {"x": [..], "y": [..], "z": [..], "Ex": [..], "Ey": [..], "Ez": [..], "Ex_im": [..], ...}},
//!   "waveguides": [{"name": "arm1", "window": [x0, y0, x1, y1], "polarization": "te", "mesh_size": 0.1e-6,
//!                   "refine": [[["rib1"], 25e-9]], "bend_radius": 70e-6, "bend_axis": 0, "z_range": [z0, z1]}],
//!   "checks": {"resolve_voltage": 10, "diagonal_only": true, "group_index": true},
//!   "line": {"signal": "signal", "grounds": ["ground1", "ground2"], "wheeler_delta": 10e-9, "frequencies": [..]},
//!   "modulator": {"arms": ["arm1", "arm2"], "length": 0.01, "z_source": 50, "z_load": 50, "f_max": 200e9,
//!                 "voltages": [..], "frequencies": [..]},
//!   "ring": {"waveguide": "arm1", "coverage": 1.0},
//!   "export_field": {"x": [..], "y": [..], "z": 0}
//! }
//! ```
//!
//! Every quantity is SI. The output is a JSON object with one entry per
//! step (see the user guide, electro-optics).

use crate::devices::Tfln;
use crate::grid3d::{Grid3, Problem3, Solution3, Solid, section_lines};
use crate::optics::{self, ModeOptions, Polarization, RfSamples, TensorTerms};
use crate::section::{Meshed, Section, Shape};
use crate::statics::{self, Outer, Statics};
use crate::tline::{self, Electrodes, TravellingWave};
use anyhow::{Context, Result, anyhow, bail};
use num_complex::Complex64 as C;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize, Default)]
#[serde(default)]
struct GridSpec {
    x: Option<Vec<f64>>,
    y: Option<Vec<f64>>,
    z: Option<Vec<f64>>,
    h_fine: Option<f64>,
    h_coarse: Option<f64>,
    fine: Option<[f64; 4]>,
    z_sample: f64,
    /// 3-D solids: a shape extruded over [z0, z1].
    solids: Vec<SolidSpec>,
    tol: Option<f64>,
    /// "cpu" (default) or "cuda:N" (builds with the cuda feature).
    device: Option<String>,
}

#[derive(Deserialize)]
struct SolidSpec {
    #[serde(flatten)]
    shape: Shape,
    z: [f64; 2],
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RfSpec {
    route: Option<String>,
    drive: BTreeMap<String, f64>,
    outer: Option<String>,
    grid: GridSpec,
    fields: Option<Value>,
}

#[derive(Deserialize)]
struct WaveguideSpec {
    name: String,
    window: [f64; 4],
    #[serde(default = "te")]
    polarization: String,
    #[serde(default)]
    mesh_size: Option<f64>,
    #[serde(default)]
    refine: Vec<(Vec<String>, f64)>,
    #[serde(default)]
    bend_radius: Option<f64>,
    /// x of the waveguide axis for the bend (default: the window centre).
    #[serde(default)]
    bend_axis: Option<f64>,
    /// Integrate the perturbation along the waveguide over [z0, z1] (3-D
    /// fields: grid-3d or fields): the phase of a finite electrode.
    #[serde(default)]
    z_range: Option<[f64; 2]>,
}

fn te() -> String {
    "te".into()
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Checks {
    resolve_voltage: Option<f64>,
    diagonal_only: bool,
    group_index: bool,
}

#[derive(Deserialize)]
struct LineSpec {
    signal: String,
    grounds: Vec<String>,
    #[serde(default)]
    wheeler_delta: Option<f64>,
    #[serde(default)]
    frequencies: Vec<f64>,
}

#[derive(Deserialize)]
struct ModulatorSpec {
    arms: Vec<String>,
    length: f64,
    #[serde(default = "fifty")]
    z_source: f64,
    #[serde(default = "fifty")]
    z_load: f64,
    #[serde(default)]
    f_max: Option<f64>,
    #[serde(default)]
    voltages: Vec<f64>,
    #[serde(default)]
    frequencies: Vec<f64>,
    /// Optical group index (default: computed for the first arm).
    #[serde(default)]
    group_index: Option<f64>,
    /// Further electrode lengths: V_pi and the 3-dB bandwidth of each.
    #[serde(default)]
    lengths: Vec<f64>,
    /// Override the line's microwave index and impedance (e.g. a paper's
    /// stated design values); the computed losses are kept.
    #[serde(default)]
    n_m: Option<f64>,
    #[serde(default)]
    z0: Option<f64>,
}

fn fifty() -> f64 {
    50.0
}

#[derive(Deserialize)]
struct RingSpec {
    waveguide: String,
    #[serde(default = "one")]
    coverage: f64,
    #[serde(default)]
    group_index: Option<f64>,
}

fn one() -> f64 {
    1.0
}

/// An RF field source for the optical overlap.
enum Rf {
    Fem2d(Box<(Meshed, Statics)>),
    Grid3d(Box<Solution3>, f64),
    Fields(Box<ExternalField>),
}

/// An external field on rectilinear grids (e.g. the full-wave RF solver's
/// E(r, f) per port volt), complex, trilinear per component. Each component
/// may sit on its own lattice (`"Ex_x"`, `"Ex_y"`, `"Ex_z"`, ...: the Yee
/// positions of a finite-difference field, so that no value is averaged
/// across a material interface); by default all use `"x"`, `"y"`, `"z"`.
pub struct ExternalField {
    /// Lattice (x, y, z) of each component.
    pub lat: [[Vec<f64>; 3]; 3],
    /// Components (re, im), x-major [(i * ny + j) * nz + k] on their lattice.
    pub e: [Vec<C>; 3],
    pub z_sample: f64,
}

fn loc_clamped(l: &[f64], v: f64) -> (usize, f64) {
    if l.len() == 1 || v <= l[0] {
        return (0, 0.0);
    }
    let n = l.len();
    if v >= l[n - 1] {
        return (n - 2, 1.0);
    }
    let i = (l.partition_point(|&a| a <= v) - 1).min(n - 2);
    (i, (v - l[i]) / (l[i + 1] - l[i]))
}

impl ExternalField {
    pub fn from_json(v: &Value, z_sample: f64) -> Result<ExternalField> {
        let arr = |k: &str| -> Result<Vec<f64>> {
            match v.get(k) {
                Some(a) => serde_json::from_value(a.clone()).with_context(|| format!("fields.{k}")),
                None => Ok(vec![]),
            }
        };
        let (x, y) = (arr("x")?, arr("y")?);
        let mut z = arr("z")?;
        if z.is_empty() {
            z = vec![0.0];
        }
        let mut lat: [[Vec<f64>; 3]; 3] = Default::default();
        let mut e: [Vec<C>; 3] = [vec![], vec![], vec![]];
        for (a, name) in ["Ex", "Ey", "Ez"].iter().enumerate() {
            let own = |ax: &str, d: &Vec<f64>| -> Result<Vec<f64>> {
                let l = arr(&format!("{name}_{ax}"))?;
                Ok(if l.is_empty() { d.clone() } else { l })
            };
            lat[a] = [own("x", &x)?, own("y", &y)?, own("z", &z)?];
            if lat[a].iter().any(|l| l.is_empty()) {
                bail!("fields: the grid of {name} is empty (give x, y, z or {name}_x, {name}_y, {name}_z)");
            }
            let n = lat[a].iter().map(|l| l.len()).product::<usize>();
            let re = arr(name)?;
            let im = arr(&format!("{name}_im"))?;
            if re.is_empty() {
                e[a] = vec![C::new(0.0, 0.0); n];
                continue;
            }
            if re.len() != n || (!im.is_empty() && im.len() != n) {
                bail!("fields.{name}: {} samples, its grid needs {n}", re.len());
            }
            e[a] = (0..n).map(|i| C::new(re[i], if im.is_empty() { 0.0 } else { im[i] })).collect();
        }
        Ok(ExternalField { lat, e, z_sample })
    }

    /// `int_z0^z1 E dz` at (x, y): the trilinear interpolant integrated
    /// exactly along z (constant beyond the grid's ends).
    pub fn integral_z(&self, x: f64, y: f64, z0: f64, z1: f64) -> [C; 3] {
        let mut out = [C::new(0.0, 0.0); 3];
        for (a, o) in out.iter_mut().enumerate() {
            let [lx, ly, lz] = &self.lat[a];
            let (i, fx) = loc_clamped(lx, x);
            let (j, fy) = loc_clamped(ly, y);
            let (ny, nz) = (ly.len(), lz.len());
            let (nx1, ny1) = (if lx.len() > 1 { 1 } else { 0 }, if ny > 1 { 1 } else { 0 });
            let w = [(0, 0, (1.0 - fx) * (1.0 - fy)), (nx1, 0, fx * (1.0 - fy)), (0, ny1, (1.0 - fx) * fy), (nx1, ny1, fx * fy)];
            let part = |im: bool| {
                let v = |k: usize| -> f64 {
                    w.iter()
                        .filter(|q| q.2 != 0.0)
                        .map(|&(di, dj, wq)| {
                            let c = self.e[a][((i + di) * ny + (j + dj)) * nz + k];
                            wq * if im { c.im } else { c.re }
                        })
                        .sum()
                };
                crate::grid3d::integrate_linear(lz, &v, z0, z1)
            };
            *o = C::new(part(false), part(true));
        }
        out
    }

    pub fn at(&self, p: [f64; 3]) -> [C; 3] {
        let mut out = [C::new(0.0, 0.0); 3];
        for (a, o) in out.iter_mut().enumerate() {
            let [lx, ly, lz] = &self.lat[a];
            let (i, fx) = loc_clamped(lx, p[0]);
            let (j, fy) = loc_clamped(ly, p[1]);
            let (k, fz) = loc_clamped(lz, p[2]);
            let (ny, nz) = (ly.len(), lz.len());
            for (di, wx) in [(0usize, 1.0 - fx), (1, fx)] {
                for (dj, wy) in [(0usize, 1.0 - fy), (1, fy)] {
                    for (dk, wz) in [(0usize, 1.0 - fz), (1, fz)] {
                        let w = wx * wy * wz;
                        if w == 0.0 {
                            continue;
                        }
                        *o += w * self.e[a][((i + di) * ny + (j + dj)) * nz + (k + dk)];
                    }
                }
            }
        }
        out
    }
}

fn section_of(spec: &Value) -> Result<Section> {
    if let Some(d) = spec.get("device") {
        if let Some(t) = d.get("tfln") {
            let dev: Tfln = serde_json::from_value(t.clone()).context("device.tfln")?;
            return Ok(dev.section());
        }
        bail!("device: only \"tfln\" is built in; give \"section\" otherwise");
    }
    let s = spec.get("section").ok_or_else(|| anyhow!("the spec needs \"device\" or \"section\""))?;
    serde_json::from_value(s.clone()).context("section")
}

/// Run the pipeline; returns the result JSON.
pub fn run(spec: &Value) -> Result<Value> {
    let lam = spec.get("wavelength").and_then(|v| v.as_f64()).unwrap_or(1.55e-6);
    let sec = section_of(spec)?;
    let rf_spec: RfSpec = serde_json::from_value(spec.get("rf").cloned().unwrap_or(json!({}))).context("rf")?;
    let outer = match rf_spec.outer.as_deref() {
        None | Some("neumann") => Outer::Neumann,
        Some("ground") => Outer::Ground,
        Some(o) => bail!("rf.outer must be neumann or ground, got {o}"),
    };
    let mut drive: Vec<(String, f64)> = rf_spec.drive.iter().map(|(k, v)| (k.clone(), *v)).collect();
    if drive.is_empty() {
        // default: "signal" at 1 V, every other conductor at 0 V
        for s in &sec.shapes {
            if sec.material(&s.material, lam)?.conductor {
                drive.push((s.name.clone(), if s.name == "signal" { 1.0 } else { 0.0 }));
            }
        }
    }
    let route = rf_spec.route.clone().unwrap_or_else(|| "fem-2d".into());
    let mut out = serde_json::Map::new();
    let t0 = std::time::Instant::now();
    let rf = match route.as_str() {
        "fem-2d" | "quasi-static-2d" => {
            let m = sec.mesh(lam, None, None, &[])?;
            let pots: Vec<(u32, f64)> = drive.iter().map(|(n, v)| m.tag_of(n).map(|t| (t, *v))).collect::<Result<_>>()?;
            let st = statics::solve(&m, &pots, outer, 2, false)?;
            out.insert("rf".into(), json!({"route": "fem-2d", "level": "quasi-static, 2-D cross-section, P2 finite elements", "triangles": m.mesh.n_tris(), "dofs": st.u.len(), "capacitance_per_m": st.capacitance(), "seconds": t0.elapsed().as_secs_f64()}));
            Rf::Fem2d(Box::new((m, st)))
        }
        "grid-3d" | "quasi-static-3d" => {
            let g = &rf_spec.grid;
            let b = sec.bounds()?;
            let fine = g.fine.unwrap_or(b);
            let (hf, hc) = (g.h_fine.unwrap_or(25e-9), g.h_coarse.unwrap_or(0.25e-6));
            let x = match &g.x {
                Some(x) => x.clone(),
                None => section_lines(&sec, 0, [fine[0], fine[2]], hf, hc)?,
            };
            let y = match &g.y {
                Some(y) => y.clone(),
                None => section_lines(&sec, 1, [fine[1], fine[3]], hf, hc)?,
            };
            let z = g.z.clone().unwrap_or_else(|| vec![g.z_sample - 0.1e-6, g.z_sample, g.z_sample + 0.1e-6]);
            let solids: Vec<Solid> = g.solids.iter().map(|s| Solid { shape: s.shape.clone(), z: s.z }).collect();
            let mut sec3 = sec.clone();
            let solid_names: Vec<&str> = solids.iter().map(|s| s.shape.name.as_str()).collect();
            sec3.shapes.retain(|s| !solid_names.contains(&s.name.as_str()));
            let grid = Grid3 { x, y, z };
            let nn = grid.n_nodes();
            let dr: Vec<(&str, f64)> = drive.iter().map(|(n, v)| (n.as_str(), *v)).collect();
            let p3 = Problem3::from_section(&sec3, &solids, grid, &dr, outer)?;
            let tol = g.tol.unwrap_or(1e-10);
            let s3 = match g.device.as_deref() {
                None | Some("cpu") => p3.solve(tol, 1_000_000)?,
                Some(d) if d.starts_with("cuda") => {
                    let ord: usize = d.strip_prefix("cuda").unwrap().trim_start_matches(':').parse().unwrap_or(0);
                    #[cfg(feature = "cuda")]
                    {
                        p3.solve_gpu(ord, tol, 1_000_000)?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = ord;
                        bail!("rf.grid.device = {d}: this build has no CUDA support")
                    }
                }
                Some(d) => bail!("rf.grid.device must be cpu or cuda:N, got {d}"),
            };
            out.insert("rf".into(), json!({"route": "grid-3d", "level": "quasi-static, 3-D finite volumes on the FDTD grid lines", "nodes": nn, "iterations": s3.iterations, "residual": s3.residual, "capacitance": s3.capacitance(), "convergence": format!("relative residual ||r||/||b|| <= {tol:e} (Jacobi PCG)"), "device": s3.device, "solve_seconds": s3.seconds, "seconds": t0.elapsed().as_secs_f64()}));
            Rf::Grid3d(Box::new(s3), g.z_sample)
        }
        "fields" => {
            let f = rf_spec.fields.as_ref().ok_or_else(|| anyhow!("rf.route = fields needs rf.fields"))?;
            let f = match f {
                Value::String(path) => serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?)?,
                v => v.clone(),
            };
            let ef = ExternalField::from_json(&f, rf_spec.grid.z_sample)?;
            out.insert("rf".into(), json!({"route": "fields", "level": "external field per volt (e.g. full-wave), trilinear per component"}));
            Rf::Fields(Box::new(ef))
        }
        r => bail!("rf.route must be fem-2d, grid-3d or fields, got {r}"),
    };
    // the RF field per volt on given points (e.g. to build a perturbed
    // permittivity grid for FDTD or a finite-difference mode solver)
    if let Some(ex) = spec.get("export_field") {
        let arr = |k: &str| -> Result<Vec<f64>> { serde_json::from_value(ex.get(k).cloned().unwrap_or(json!([]))).with_context(|| format!("export_field.{k}")) };
        let (xs, ys) = (arr("x")?, arr("y")?);
        let ze = ex.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let pts: Vec<[f64; 2]> = xs.iter().flat_map(|&x| ys.iter().map(move |&y| [x, y])).collect();
        let mut comp: [Vec<f64>; 6] = Default::default();
        let mut push = |e: [C; 3]| {
            for a in 0..3 {
                comp[a].push(if e[a].re.is_finite() { e[a].re } else { 0.0 });
                comp[a + 3].push(if e[a].im.is_finite() { e[a].im } else { 0.0 });
            }
        };
        match &rf {
            Rf::Fem2d(ms) => {
                for e in ms.1.field_at(&ms.0.mesh, &pts) {
                    push([C::new(e[0], 0.0), C::new(e[1], 0.0), C::new(0.0, 0.0)]);
                }
            }
            Rf::Grid3d(s3, _) => pts.iter().for_each(|p| push(s3.field_at([p[0], p[1], ze]).map(|v| C::new(v, 0.0)))),
            Rf::Fields(ef) => pts.iter().for_each(|p| push(ef.at([p[0], p[1], ze]))),
        }
        let [ex_, ey_, ez_, exi, eyi, ezi] = comp;
        out.insert("field".into(), json!({"level": "RF field per volt at the given points (x-major), 0 outside the RF mesh", "x": xs, "y": ys, "z": ze,
                                          "Ex": ex_, "Ey": ey_, "Ez": ez_, "Ex_im": exi, "Ey_im": eyi, "Ez_im": ezi}));
    }
    let checks: Checks = serde_json::from_value(spec.get("checks").cloned().unwrap_or(json!({}))).context("checks")?;
    let wgs: Vec<WaveguideSpec> = serde_json::from_value(spec.get("waveguides").cloned().unwrap_or(json!([]))).context("waveguides")?;
    let mut wg_out = serde_json::Map::new();
    let mut dn: BTreeMap<String, (C, f64, f64)> = BTreeMap::new(); // name -> (dn/dV, n_eff, n_g)
    for w in &wgs {
        let t1 = std::time::Instant::now();
        let bend = w.bend_radius.map(|r| (r, w.bend_axis.unwrap_or(0.5 * (w.window[0] + w.window[2]))));
        let opts = ModeOptions {
            wavelength: lam,
            polarization: Polarization::parse(&w.polarization)?,
            window: w.window,
            size: w.mesh_size.unwrap_or(0.1e-6),
            refine: w.refine.clone(),
            bend,
            tol: 1e-12,
        };
        let mode = optics::solve_mode(&sec, &opts).with_context(|| format!("waveguide {}", w.name))?;
        let (samples, samples_im): (RfSamples, Option<RfSamples>) = match &rf {
            Rf::Fem2d(ms) => (optics::sample_rf(&mode, &ms.0.mesh, &ms.1), None),
            Rf::Grid3d(s3, zs) => (optics::sample_rf_fn(&mode, &|p| s3.field_at([p[0], p[1], *zs])), None),
            Rf::Fields(ef) => (
                optics::sample_rf_fn(&mode, &|p| ef.at([p[0], p[1], ef.z_sample]).map(|c| c.re)),
                Some(optics::sample_rf_fn(&mode, &|p| ef.at([p[0], p[1], ef.z_sample]).map(|c| c.im))),
            ),
        };
        let mut d = optics::dneff_first_order(&mode, &samples, TensorTerms::Full);
        if let Some(si) = &samples_im {
            // complex RF phasor: the modulation coefficient is complex (its phase)
            d += C::new(0.0, 1.0) * optics::dneff_first_order(&mode, si, TensorTerms::Full);
        }
        let neff = mode.neff();
        // the perturbation integrated along the waveguide (finite electrodes)
        let mut integral = None;
        if let Some([z0, z1]) = w.z_range {
            let (re, im): (RfSamples, Option<RfSamples>) = match &rf {
                Rf::Fem2d(_) => bail!("waveguide {}: z_range needs a 3-D field (rf.route grid-3d or fields)", w.name),
                Rf::Grid3d(s3, _) => {
                    let yl = crate::grid3d::YeeLines::new(&s3.grid);
                    (optics::sample_rf_fn(&mode, &|p| s3.field_integral_z(&yl, p[0], p[1], z0, z1)), None)
                }
                Rf::Fields(ef) => (
                    optics::sample_rf_fn(&mode, &|p| ef.integral_z(p[0], p[1], z0, z1).map(|c| c.re)),
                    Some(optics::sample_rf_fn(&mode, &|p| ef.integral_z(p[0], p[1], z0, z1).map(|c| c.im))),
                ),
            };
            let mut di = optics::dneff_first_order(&mode, &re, TensorTerms::Full);
            if let Some(si) = &im {
                di += C::new(0.0, 1.0) * optics::dneff_first_order(&mode, si, TensorTerms::Full);
            }
            integral = Some(di);
        }
        let mut o = json!({
            "neff": neff.re,
            "loss_db_per_cm": mode.loss_db_per_m() / 100.0,
            "te_fraction": mode.te_fraction,
            "dneff_dV": d.re,
            "dneff_dV_im": d.im,
            "VpiL_single_arm_Vcm": optics::vpi_l(lam, d.re) * 100.0,
            "triangles": mode.meshed.mesh.n_tris(),
        });
        if let (Some(di), Some(zr)) = (integral, w.z_range) {
            let k0 = std::f64::consts::TAU / lam;
            let ph = k0 * di;
            o["z_range"] = json!(zr);
            o["integral"] = json!({
                "level": "first-order perturbation of the mode, integrated along z over z_range (int dn_eff dz = overlap of int E dz)",
                "int_dneff_dz": di.re, "int_dneff_dz_im": di.im,
                "phase_rad": ph.re, "phase_rad_im": ph.im, "phase_rad_abs": ph.norm(),
                "effective_length": di.norm() / d.norm().max(1e-300),
            });
        }
        if checks.diagonal_only {
            let dd = optics::dneff_first_order(&mode, &samples, TensorTerms::DiagonalOnly);
            o["dneff_dV_diagonal_only"] = json!(dd.re);
        }
        if let Some(v) = checks.resolve_voltage {
            let deta = optics::delta_eta_per_triangle(&mode, &samples);
            let lin = optics::dneff_first_order_tri(&mode, &deta).re;
            let dp = optics::resolve(&mode, &deta, v, &opts)?.neff().re - neff.re;
            let dm = optics::resolve(&mode, &deta, -v, &opts)?.neff().re - neff.re;
            o["resolve"] = json!({"voltage": v, "dneff_plus": dp, "dneff_minus": dm, "first_order_tri": lin, "symmetric_rel_diff": (0.5 * (dp - dm) / v - lin) / lin});
        }
        let mut ng = f64::NAN;
        if checks.group_index || spec.get("modulator").is_some() || spec.get("ring").is_some() {
            ng = optics::group_index(&sec, &mode, &opts, 2e-3)?;
            o["group_index"] = json!(ng);
        }
        o["seconds"] = json!(t1.elapsed().as_secs_f64());
        dn.insert(w.name.clone(), (d, neff.re, ng));
        wg_out.insert(w.name.clone(), o);
    }
    out.insert("waveguides".into(), Value::Object(wg_out));
    // transmission line
    let mut line_res = None;
    if let Some(l) = spec.get("line") {
        let ls: LineSpec = serde_json::from_value(l.clone()).context("line")?;
        let el = Electrodes { signal: ls.signal.clone(), grounds: ls.grounds.clone() };
        let line = tline::analyse(&sec, &el, outer, ls.wheeler_delta.unwrap_or(10e-9))?;
        let fs = if ls.frequencies.is_empty() { vec![1e9, 10e9, 50e9, 100e9] } else { ls.frequencies.clone() };
        out.insert(
            "line".into(),
            json!({
                "level": "quasi-TEM (2-D statics), Wheeler conductor loss",
                "C_per_m": line.c, "C0_per_m": line.c0, "L_per_m": line.l, "Z0": line.z0, "n_m": line.n_m,
                "R_dc_per_m": line.r_dc,
                "frequencies": fs,
                "loss_db_per_cm": fs.iter().map(|&f| line.loss_db_per_m(f) / 100.0).collect::<Vec<_>>(),
                "conductor_loss_db_per_cm": fs.iter().map(|&f| 20.0 / std::f64::consts::LN_10 * line.alpha_c(f) / 100.0).collect::<Vec<_>>(),
                "skin_depth": fs.iter().map(|&f| line.skin_depth(f)).collect::<Vec<_>>(),
            }),
        );
        line_res = Some(line);
    }
    // Mach-Zehnder / phase modulator
    if let Some(m) = spec.get("modulator") {
        let ms: ModulatorSpec = serde_json::from_value(m.clone()).context("modulator")?;
        let arms: Vec<&(C, f64, f64)> = ms.arms.iter().map(|a| dn.get(a).ok_or_else(|| anyhow!("modulator arm {a}: no such waveguide"))).collect::<Result<_>>()?;
        // push-pull: phase difference between arm 1 and arm 2 (single arm: its phase)
        let ddn = if arms.len() >= 2 { arms[0].0.re - arms[1].0.re } else { arms[0].0.re };
        let vpil = optics::vpi_l(lam, ddn);
        let vpi = vpil / ms.length;
        let vs = if ms.voltages.is_empty() { (0..=40).map(|i| -2.0 * vpi + 4.0 * vpi * i as f64 / 40.0).collect() } else { ms.voltages.clone() };
        // quadrature-biased? report the unbiased transmission cos^2(dphi/2)
        let k0 = std::f64::consts::TAU / lam;
        let trans: Vec<f64> = vs.iter().map(|v| (0.5 * k0 * ddn * v * ms.length).cos().powi(2)).collect();
        let vpi_per: Vec<f64> = ms.lengths.iter().map(|l| vpil / l).collect();
        let mut mo = json!({
            "level": "first-order Pockels perturbation of the FEM modes, push-pull",
            "VpiL_Vcm": vpil * 100.0, "Vpi": vpi, "length": ms.length,
            "voltages": vs, "transmission": trans,
        });
        if !ms.lengths.is_empty() {
            mo["lengths"] = json!(ms.lengths);
            mo["Vpi_per_length"] = json!(vpi_per);
        }
        if let Some(line) = &line_res {
            let ng = ms.group_index.unwrap_or(arms[0].2);
            let mut line = line.clone();
            if ms.n_m.is_some() || ms.z0.is_some() {
                let (n, z) = (ms.n_m.unwrap_or(line.n_m), ms.z0.unwrap_or(line.z0));
                line.l = n * z / crate::section::C0;
                line.c = n / (z * crate::section::C0);
                line.n_m = n;
                line.z0 = z;
            }
            let tw = TravellingWave { line: line.clone(), n_g: ng, length: ms.length, z_source: ms.z_source, z_load: ms.z_load };
            let fmax = ms.f_max.unwrap_or(300e9);
            let fs = if ms.frequencies.is_empty() { (1..=60).map(|i| fmax * i as f64 / 60.0).collect() } else { ms.frequencies.clone() };
            mo["travelling_wave"] = json!({
                "level": "small-signal travelling-wave model (quasi-TEM line, velocity mismatch, loss, terminations)",
                "group_index": ng, "n_m": line.n_m, "Z0": line.z0,
                "frequencies": fs, "response_db": fs.iter().map(|&f| tw.response_db(f)).collect::<Vec<_>>(),
                "bandwidth_3db": tw.bandwidth_3db(fmax),
            });
            if !ms.lengths.is_empty() {
                let bw: Vec<f64> = ms.lengths.iter().map(|&l| TravellingWave { length: l, ..tw.clone() }.bandwidth_3db(fmax)).collect();
                mo["travelling_wave"]["lengths"] = json!(ms.lengths);
                mo["travelling_wave"]["bandwidth_3db_per_length"] = json!(bw);
            }
        }
        out.insert("modulator".into(), mo);
    }
    if let Some(r) = spec.get("ring") {
        let rs: RingSpec = serde_json::from_value(r.clone()).context("ring")?;
        let (d, _, ng) = dn.get(&rs.waveguide).ok_or_else(|| anyhow!("ring waveguide {}: no such waveguide", rs.waveguide))?;
        let ng = rs.group_index.unwrap_or(*ng);
        let shift = optics::ring_shift_per_volt(lam, rs.coverage * d.re, ng);
        out.insert("ring".into(), json!({"level": "first-order perturbation, circumference average", "group_index": ng, "coverage": rs.coverage, "shift_pm_per_V": shift * 1e12, "shift_GHz_per_V": -shift * crate::section::C0 / (lam * lam) * 1e-9}));
    }
    out.insert("seconds".into(), json!(t0.elapsed().as_secs_f64()));
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Components on their own (Yee) lattices.
    #[test]
    fn external_field_own_lattices() {
        let v = json!({"x": [10.0, 20.0], "y": [0.0], "z": [0.0], "Ex_x": [0.0, 1.0], "Ex": [0.0, 2.0], "Ex_im": [1.0, 1.0],
                       "Ey": [3.0, 5.0], "Ez_x": [0.0], "Ez_y": [-1.0, 1.0], "Ez": [4.0, 8.0]});
        let f = ExternalField::from_json(&v, 0.0).unwrap();
        let e = f.at([0.25, 0.5, 0.0]);
        assert!((e[0] - C::new(0.5, 1.0)).norm() < 1e-14, "{e:?}");
        assert!((e[1].re - 3.0).abs() < 1e-14 && (e[2].re - 7.0).abs() < 1e-14, "{e:?}");
        assert!((f.at([15.0, 0.0, 0.0])[1].re - 4.0).abs() < 1e-14);
        let i = f.integral_z(0.5, 0.0, -1.0, 2.0);
        assert!((i[0] - C::new(3.0, 3.0)).norm() < 1e-14, "{i:?}");
    }

    /// A field uniform along z, given on a 3-D grid: its integral over a z
    /// range is the per-plane perturbation times the length; a field
    /// half as strong on half the range halves the integral's share.
    #[test]
    fn z_range_of_external_field() {
        let dev = json!({"tfln": {"two_arms": false, "gap": 3e-6, "ground_width": 3e-6, "box_thickness": 1e-6, "substrate": 0.5e-6, "air": 1e-6,
                                  "width_top": 1e-6, "film": 600e-9, "slab": 300e-9, "sidewall": 90, "metal_thickness": 0.3e-6}});
        let (xs, ys, zs) = (vec![-2e-6, 2e-6], vec![-1e-6, 1e-6], vec![0.0, 10e-6, 20e-6]);
        // E_x = 1e5 V/m for z <= 10 um, falling linearly to 0 at 20 um
        let ex: Vec<f64> = (0..2 * 2 * 3).map(|q| [1e5, 1e5, 0.0][q % 3]).collect();
        let spec = |zr: [f64; 2]| {
            json!({"device": dev, "rf": {"route": "fields", "grid": {"z_sample": 0.0}, "fields": {"x": xs, "y": ys, "z": zs, "Ex": ex}},
                   "waveguides": [{"name": "w", "window": [-1.5e-6, -0.5e-6, 1.5e-6, 1.2e-6], "mesh_size": 0.15e-6, "z_range": zr}]})
        };
        let r = run(&spec([0.0, 10e-6])).unwrap();
        let w = &r["waveguides"]["w"];
        let (d, di) = (w["dneff_dV"].as_f64().unwrap(), w["integral"]["int_dneff_dz"].as_f64().unwrap());
        assert!((di - 10e-6 * d).abs() < 1e-9 * (10e-6 * d).abs(), "{di} {d}");
        assert!((w["integral"]["effective_length"].as_f64().unwrap() - 10e-6).abs() < 1e-14);
        // 0..20 um: 10 um at full strength plus the ramp (5 um)
        let r = run(&spec([0.0, 20e-6])).unwrap();
        let di = r["waveguides"]["w"]["integral"]["int_dneff_dz"].as_f64().unwrap();
        assert!((di - 15e-6 * d).abs() < 1e-9 * (15e-6 * d).abs(), "{di} {d}");
        let ph = r["waveguides"]["w"]["integral"]["phase_rad"].as_f64().unwrap();
        assert!((ph - std::f64::consts::TAU / 1.55e-6 * di).abs() < 1e-12 * ph.abs());
    }
}
