//! Cross-sections of electro-optic devices: shapes, materials and meshes.
//!
//! A cross-section lies in the simulation (x, y) plane (x horizontal, y
//! normal to the film), the device is invariant along z (propagation). Each
//! shape is a polygon with a material; where shapes overlap the lowest
//! `priority` wins (the mesher's convention). Conductors (electrodes) are
//! meshed and held at fixed potentials in the electrostatic problem; in the
//! optical problem they are metals with a complex permittivity (Drude) or
//! perfect electric conductors.

use crate::pockels::{self, Crystal};
use crate::tensor::{self, Mat3};
use anyhow::{Context, Result, anyhow, bail};
use lightsim_fem::Mesh;
use lightsim_fem::mesher::{MeshOptions, Refinement, Region, mesh_regions};
use num_complex::Complex64 as C;
use serde::Deserialize;
use std::collections::BTreeMap;

pub const EPS0: f64 = 8.8541878128e-12;
pub const MU0: f64 = 1.25663706212e-6;
pub const C0: f64 = 299_792_458.0;

/// A scalar or a list of numbers.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Num {
    S(f64),
    V(Vec<f64>),
}

/// Crystal orientation: a cut name, or explicit axes and extra rotations.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Orientation {
    Cut(String),
    Spec {
        #[serde(default)]
        cut: Option<String>,
        /// Crystal axes along simulation x, y, z (e.g. ["z", "x", "y"]).
        #[serde(default)]
        axes: Option<[String; 3]>,
        /// Extra rotations applied after the cut, in order: (simulation
        /// axis "x"|"y"|"z", degrees).
        #[serde(default)]
        rotate: Vec<(String, f64)>,
    },
}

impl Orientation {
    pub fn matrix(&self) -> Result<Mat3> {
        match self {
            Orientation::Cut(c) => tensor::cut(c),
            Orientation::Spec { cut, axes, rotate } => {
                let mut r = match (cut, axes) {
                    (_, Some(a)) => tensor::from_axes(a)?,
                    (Some(c), None) => tensor::cut(c)?,
                    (None, None) => tensor::IDENTITY,
                };
                for (ax, deg) in rotate {
                    let a = match ax.as_str() {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        _ => bail!("rotation axis must be x, y or z, got {ax}"),
                    };
                    r = tensor::mul(&tensor::axis_rotation(a, *deg), &r);
                }
                Ok(r)
            }
        }
    }
}

/// A material of the cross-section.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct MaterialSpec {
    /// Library Pockels crystal ("LiNbO3", "LiTaO3").
    pub crystal: Option<String>,
    pub orientation: Option<Orientation>,
    /// Optical index: n, [n, k], or for a crystal [n_o, n_e].
    pub index: Option<Num>,
    /// Static relative permittivity: scalar, [xx, yy, zz] (crystal frame for
    /// crystals, simulation frame otherwise).
    pub eps_static: Option<Num>,
    /// Dielectric loss tangent at RF.
    pub tan_delta: f64,
    /// Conductivity (S/m): metal conductivity of a conductor (skin-effect
    /// loss) or the conductivity of a dielectric (substrate loss).
    pub conductivity: f64,
    pub conductor: bool,
    /// Drude metal (optical): [plasma frequency, damping] in rad/s.
    pub drude: Option<[f64; 2]>,
    /// Pockels tensor override, Voigt rows (6 x 3, m/V), crystal frame.
    pub pockels: Option<Vec<Vec<f64>>>,
}

/// A resolved material at one wavelength.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    /// Optical relative permittivity, simulation frame (3x3, complex diagonal
    /// part for lossy media; crystals are lossless and full).
    pub eps_opt: Mat3,
    /// Imaginary part of the optical permittivity (isotropic media).
    pub eps_opt_imag: f64,
    /// Static relative permittivity, simulation frame.
    pub eps_static: Mat3,
    pub tan_delta: f64,
    pub conductivity: f64,
    pub conductor: bool,
    /// Pockels tensor in the simulation frame (crystals).
    pub pockels: Option<pockels::Pockels>,
    pub crystal: Option<Crystal>,
}

fn malitson_sio2(lam_um: f64) -> f64 {
    let l2 = lam_um * lam_um;
    (1.0 + 0.6961663 * l2 / (l2 - 0.0684043f64.powi(2)) + 0.4079426 * l2 / (l2 - 0.1162414f64.powi(2)) + 0.8974794 * l2 / (l2 - 9.896161f64.powi(2))).sqrt()
}

fn li_si(lam_um: f64) -> f64 {
    let t = 293.0;
    let eps = 11.4445 + 2.7739e-4 * t + 1.7050e-6 * t * t - 8.1347e-10 * t * t * t;
    let a = 0.8948 + 4.3977e-4 * t + 7.3835e-8 * t * t;
    (eps + a / (lam_um * lam_um)).sqrt()
}

/// Library defaults of a material name (overridden by the spec's fields).
pub fn library(name: &str) -> Option<MaterialSpec> {
    let key = name.to_ascii_lowercase();
    let mut m = MaterialSpec::default();
    match key.as_str() {
        "air" | "vacuum" => {
            m.index = Some(Num::S(1.0));
            m.eps_static = Some(Num::S(1.0));
        }
        // index: Malitson (1965); static permittivity of thermal / PECVD oxide
        "sio2" | "oxide" | "silica" => {
            m.eps_static = Some(Num::S(3.9));
        }
        // index: Li (1980); static permittivity of silicon
        "si" | "silicon" => {
            m.eps_static = Some(Num::S(11.7));
        }
        "linbo3" | "ln" => {
            m.crystal = Some("LiNbO3".into());
        }
        "litao3" | "lt" => {
            m.crystal = Some("LiTaO3".into());
        }
        // gold: bulk conductivity 4.52e7 S/m (resistivity 2.214e-8 ohm m at
        // 293 K, CRC Handbook); optical Drude model of Ordal et al., Appl.
        // Opt. 24, 4493 (1985): omega_p = 7.28e4 cm^-1, omega_tau = 2.15e2 cm^-1
        "au" | "gold" => {
            m.conductor = true;
            m.conductivity = 4.52e7;
            let w = 2.0 * std::f64::consts::PI * C0 * 100.0;
            m.drude = Some([7.28e4 * w, 2.15e2 * w]);
        }
        "pec" | "metal" => {
            m.conductor = true;
        }
        _ => return None,
    }
    Some(m)
}

fn merge(base: Option<MaterialSpec>, over: &MaterialSpec) -> MaterialSpec {
    let mut m = base.unwrap_or_default();
    if over.crystal.is_some() {
        m.crystal = over.crystal.clone();
    }
    if over.orientation.is_some() {
        m.orientation = over.orientation.clone();
    }
    if over.index.is_some() {
        m.index = over.index.clone();
    }
    if over.eps_static.is_some() {
        m.eps_static = over.eps_static.clone();
    }
    if over.tan_delta != 0.0 {
        m.tan_delta = over.tan_delta;
    }
    if over.conductivity != 0.0 {
        m.conductivity = over.conductivity;
    }
    if over.conductor {
        m.conductor = true;
    }
    if over.drude.is_some() {
        m.drude = over.drude;
    }
    if over.pockels.is_some() {
        m.pockels = over.pockels.clone();
    }
    m
}

fn diag3(v: &Num, what: &str) -> Result<[f64; 3]> {
    Ok(match v {
        Num::S(s) => [*s; 3],
        Num::V(v) if v.len() == 1 => [v[0]; 3],
        Num::V(v) if v.len() == 3 => [v[0], v[1], v[2]],
        Num::V(v) => bail!("{what}: give 1 or 3 numbers, got {}", v.len()),
    })
}

impl Material {
    /// Resolve a material spec at a wavelength (m).
    pub fn resolve(name: &str, spec: Option<&MaterialSpec>, wavelength: f64) -> Result<Material> {
        let lib = library(name);
        if lib.is_none() && spec.is_none() {
            bail!("unknown material {name:?}: describe it under \"materials\"");
        }
        let m = match spec {
            Some(s) => merge(lib, s),
            None => lib.unwrap(),
        };
        let lam_um = wavelength * 1e6;
        if let Some(cname) = &m.crystal {
            let idx = match &m.index {
                Some(n) => {
                    let d = diag3(n, "crystal index")?;
                    let v = match n {
                        Num::V(v) if v.len() == 2 => (v[0], v[1]),
                        _ => (d[0], d[2]),
                    };
                    Some(v)
                }
                None => None,
            };
            let mut cr = pockels::crystal(cname, wavelength, idx)?;
            if let Some(es) = &m.eps_static {
                cr.eps_static = diag3(es, "eps_static")?;
            }
            if let Some(rows) = &m.pockels {
                if rows.len() != 6 || rows.iter().any(|r| r.len() != 3) {
                    bail!("material {name}: \"pockels\" must be 6 rows of 3 numbers (m/V)");
                }
                for i in 0..6 {
                    for k in 0..3 {
                        cr.pockels.r[i][k] = rows[i][k];
                    }
                }
            }
            let rot = m.orientation.as_ref().map(|o| o.matrix()).transpose()?.unwrap_or(tensor::cut("x-cut")?);
            return Ok(Material {
                name: name.into(),
                eps_opt: tensor::rotate2(&rot, &cr.eps_optical()),
                eps_opt_imag: 0.0,
                eps_static: tensor::rotate2(&rot, &tensor::diag(cr.eps_static)),
                tan_delta: m.tan_delta,
                conductivity: m.conductivity,
                conductor: false,
                pockels: Some(cr.pockels.rotated(&rot)),
                crystal: Some(cr),
            });
        }
        let key = name.to_ascii_lowercase();
        let (eps_r, eps_i) = if let Some([wp, g]) = m.drude {
            let w = 2.0 * std::f64::consts::PI * C0 / wavelength;
            let e = C::new(1.0, 0.0) - wp * wp / C::new(w * w, w * g);
            (e.re, e.im)
        } else if let Some(n) = &m.index {
            let (n, k) = match n {
                Num::S(s) => (*s, 0.0),
                Num::V(v) if v.len() == 2 => (v[0], v[1]),
                Num::V(v) if v.len() == 1 => (v[0], 0.0),
                _ => bail!("material {name}: index must be n or [n, k]"),
            };
            let e = C::new(n, k) * C::new(n, k);
            (e.re, e.im)
        } else if matches!(key.as_str(), "sio2" | "oxide" | "silica") {
            (malitson_sio2(lam_um).powi(2), 0.0)
        } else if matches!(key.as_str(), "si" | "silicon") {
            (li_si(lam_um).powi(2), 0.0)
        } else if m.conductor {
            (f64::NAN, 0.0) // perfect conductor in the optical problem
        } else {
            bail!("material {name}: no optical index (give \"index\")");
        };
        let es = match &m.eps_static {
            Some(v) => diag3(v, "eps_static")?,
            None if m.conductor => [1.0; 3],
            None => bail!("material {name}: no static permittivity (give \"eps_static\")"),
        };
        Ok(Material {
            name: name.into(),
            eps_opt: tensor::diag([eps_r; 3]),
            eps_opt_imag: eps_i,
            eps_static: tensor::diag(es),
            tan_delta: m.tan_delta,
            conductivity: m.conductivity,
            conductor: m.conductor,
            pockels: None,
            crystal: None,
        })
    }
}

/// A shape of the cross-section.
#[derive(Clone, Debug, Deserialize)]
pub struct Shape {
    pub name: String,
    pub material: String,
    /// [x0, y0, x1, y1]
    #[serde(default)]
    pub rect: Option<[f64; 4]>,
    /// Rib or ridge with sloped sidewalls: centre x, bottom and top y, top
    /// width and sidewall angle (degrees from the horizontal; 90 = vertical).
    #[serde(default)]
    pub trapezoid: Option<Trapezoid>,
    #[serde(default)]
    pub polygon: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub priority: i32,
    /// Target mesh size inside (m; 0 = default).
    #[serde(default)]
    pub size: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Trapezoid {
    pub center: f64,
    pub bottom: f64,
    pub top: f64,
    pub width_top: f64,
    #[serde(default = "ninety")]
    pub angle: f64,
}

fn ninety() -> f64 {
    90.0
}

impl Shape {
    pub fn rect(name: &str, material: &str, r: [f64; 4], priority: i32, size: f64) -> Shape {
        Shape { name: name.into(), material: material.into(), rect: Some(r), trapezoid: None, polygon: None, priority, size }
    }
    pub fn trapezoid(name: &str, material: &str, t: Trapezoid, priority: i32, size: f64) -> Shape {
        Shape { name: name.into(), material: material.into(), rect: None, trapezoid: Some(t), polygon: None, priority, size }
    }
    /// Polygon vertices, counter-clockwise.
    pub fn ring(&self) -> Result<Vec<[f64; 2]>> {
        let mut ring = if let Some([x0, y0, x1, y1]) = self.rect {
            vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        } else if let Some(t) = self.trapezoid {
            let h = t.top - t.bottom;
            let wb = t.width_top + 2.0 * h / t.angle.to_radians().tan();
            vec![[t.center - 0.5 * wb, t.bottom], [t.center + 0.5 * wb, t.bottom], [t.center + 0.5 * t.width_top, t.top], [t.center - 0.5 * t.width_top, t.top]]
        } else if let Some(p) = &self.polygon {
            p.clone()
        } else {
            bail!("shape {}: give rect, trapezoid or polygon", self.name);
        };
        let a: f64 = (0..ring.len()).map(|i| {
            let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
            p[0] * q[1] - q[0] * p[1]
        }).sum();
        if a < 0.0 {
            ring.reverse();
        }
        Ok(ring)
    }
}

/// Mesh options of a cross-section.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MeshSpec {
    /// Largest edge length (m).
    pub size: f64,
    pub grading: f64,
    /// (shape names, edge length on their boundaries)
    pub refine: Vec<(Vec<String>, f64)>,
}

impl Default for MeshSpec {
    fn default() -> Self {
        MeshSpec { size: 1e-6, grading: 0.3, refine: vec![] }
    }
}

/// A cross-section: shapes and materials.
#[derive(Clone, Debug, Deserialize)]
pub struct Section {
    pub shapes: Vec<Shape>,
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialSpec>,
    #[serde(default)]
    pub mesh: MeshSpec,
}

/// Clip a counter-clockwise polygon to an axis-aligned box (Sutherland-Hodgman).
pub fn clip_to_box(ring: &[[f64; 2]], b: [f64; 4]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = ring.to_vec();
    for edge in 0..4 {
        let inside = |p: &[f64; 2]| match edge {
            0 => p[0] >= b[0],
            1 => p[1] >= b[1],
            2 => p[0] <= b[2],
            _ => p[1] <= b[3],
        };
        let cross = |p: &[f64; 2], q: &[f64; 2]| {
            let t = match edge {
                0 => (b[0] - p[0]) / (q[0] - p[0]),
                1 => (b[1] - p[1]) / (q[1] - p[1]),
                2 => (b[2] - p[0]) / (q[0] - p[0]),
                _ => (b[3] - p[1]) / (q[1] - p[1]),
            };
            let mut r = [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
            // snap onto the clip line exactly
            match edge {
                0 => r[0] = b[0],
                1 => r[1] = b[1],
                2 => r[0] = b[2],
                _ => r[1] = b[3],
            }
            r
        };
        let input = std::mem::take(&mut out);
        if input.is_empty() {
            break;
        }
        for i in 0..input.len() {
            let (p, q) = (input[i], input[(i + 1) % input.len()]);
            match (inside(&p), inside(&q)) {
                (true, true) => out.push(q),
                (true, false) => out.push(cross(&p, &q)),
                (false, true) => {
                    out.push(cross(&p, &q));
                    out.push(q);
                }
                _ => {}
            }
        }
    }
    // drop repeated vertices
    out.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-18 && (a[1] - b[1]).abs() < 1e-18);
    while out.len() > 1 && (out[0][0] - out[out.len() - 1][0]).abs() < 1e-18 && (out[0][1] - out[out.len() - 1][1]).abs() < 1e-18 {
        out.pop();
    }
    out
}

/// A meshed cross-section: mesh, the shape index of every triangle (its
/// tag) and the resolved materials.
pub struct Meshed {
    pub mesh: Mesh,
    pub materials: Vec<Material>,
    pub shape_names: Vec<String>,
    /// Material name of every tag.
    pub material_names: Vec<String>,
}

impl Meshed {
    pub fn tag_of(&self, name: &str) -> Result<u32> {
        self.shape_names.iter().position(|n| n == name).map(|i| i as u32).ok_or_else(|| anyhow!("no shape named {name:?}"))
    }
    pub fn material_of_tri(&self, t: usize) -> &Material {
        &self.materials[self.mesh.tags[t] as usize]
    }
    /// The same mesh with its materials resolved at another wavelength.
    pub fn at_wavelength(&self, sec: &Section, wavelength: f64) -> Result<Vec<Material>> {
        self.material_names.iter().map(|n| sec.material(n, wavelength)).collect()
    }
}

impl Section {
    pub fn material(&self, name: &str, wavelength: f64) -> Result<Material> {
        Material::resolve(name, self.materials.get(name), wavelength)
    }

    /// Mesh the cross-section (optionally clipped to a window), with
    /// `size_scale` multiplying every size.
    pub fn mesh(&self, wavelength: f64, window: Option<[f64; 4]>, size: Option<f64>, refine: &[(Vec<String>, f64)]) -> Result<Meshed> {
        let mut regions = vec![];
        let mut names = vec![];
        let mut mats = vec![];
        let mut mat_names = vec![];
        for (i, s) in self.shapes.iter().enumerate() {
            let mut ring = s.ring()?;
            if let Some(w) = window {
                ring = clip_to_box(&ring, w);
                if ring.len() < 3 {
                    continue;
                }
                let a: f64 = (0..ring.len()).map(|k| {
                    let (p, q) = (ring[k], ring[(k + 1) % ring.len()]);
                    p[0] * q[1] - q[0] * p[1]
                }).sum();
                if a.abs() < 1e-24 {
                    continue;
                }
            }
            let _ = i;
            mat_names.push(s.material.clone());
            let tag = regions.len() as u32;
            regions.push(Region { rings: vec![ring], arcs: vec![], tag, priority: s.priority, size: s.size });
            names.push(s.name.clone());
            mats.push(self.material(&s.material, wavelength).with_context(|| format!("shape {}", s.name))?);
        }
        let mut refinements = vec![];
        for (shapes, sz) in self.mesh.refine.iter().chain(refine.iter()) {
            let idx: Vec<usize> = shapes.iter().filter_map(|n| names.iter().position(|m| m == n)).collect();
            if !idx.is_empty() {
                refinements.push(Refinement { regions: idx, size: *sz });
            }
        }
        let opts = MeshOptions { default_size: size.unwrap_or(self.mesh.size), grading: self.mesh.grading, refinements, ..Default::default() };
        let (mesh, _) = mesh_regions(&regions, &opts)?;
        Ok(Meshed { mesh, materials: mats, shape_names: names, material_names: mat_names })
    }

    /// Bounding box of all shapes.
    pub fn bounds(&self) -> Result<[f64; 4]> {
        let mut b = [f64::INFINITY, f64::INFINITY, -f64::INFINITY, -f64::INFINITY];
        for s in &self.shapes {
            for p in s.ring()? {
                b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
            }
        }
        Ok(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping() {
        let ring = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]];
        let c = clip_to_box(&ring, [1.0, -1.0, 3.0, 1.0]);
        let a: f64 = (0..c.len()).map(|i| c[i][0] * c[(i + 1) % c.len()][1] - c[(i + 1) % c.len()][0] * c[i][1]).sum::<f64>() * 0.5;
        assert!((a - 2.0).abs() < 1e-12, "{c:?}");
    }

    #[test]
    fn materials() {
        let m = Material::resolve("SiO2", None, 1.55e-6).unwrap();
        assert!((m.eps_opt[0][0].sqrt() - 1.444).abs() < 1e-3);
        let au = Material::resolve("Au", None, 1.55e-6).unwrap();
        assert!(au.conductor && au.eps_opt[0][0] < -100.0 && au.eps_opt_imag > 0.0);
        let ln = Material::resolve("LiNbO3", None, 1.55e-6).unwrap();
        // x-cut: extraordinary along simulation x
        assert!((ln.eps_opt[0][0].sqrt() - 2.1376).abs() < 2e-3);
        assert!((ln.eps_static[0][0] - 27.9).abs() < 1e-12 && (ln.eps_static[1][1] - 44.0).abs() < 1e-12);
    }
}
