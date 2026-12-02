//! Parametric cross-sections of common electro-optic devices.
//!
//! [`Tfln`]: a thin-film lithium niobate (or tantalate) rib waveguide pair
//! in the gaps of a ground-signal-ground coplanar line on a buried oxide and
//! a silicon handle, optionally clad in oxide. All lengths in metres.

use crate::section::{MaterialSpec, MeshSpec, Num, Orientation, Section, Shape, Trapezoid};
use serde::Deserialize;
use std::collections::BTreeMap;

/// Thin-film modulator cross-section (GSG electrodes on the slab, one rib in
/// each gap).
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Tfln {
    pub crystal: String,
    pub cut: String,
    /// Optional crystal indices (n_o, n_e) replacing the library's dispersion.
    pub index: Option<(f64, f64)>,
    pub film: f64,
    pub slab: f64,
    pub width_top: f64,
    /// Sidewall angle from the horizontal (degrees).
    pub sidewall: f64,
    pub box_thickness: f64,
    pub substrate: f64,
    /// Oxide cladding thickness above the slab (0: air).
    pub cladding: f64,
    /// Electrode edge-to-edge gap.
    pub gap: f64,
    pub signal_width: f64,
    pub ground_width: f64,
    pub metal_thickness: f64,
    pub metal: String,
    /// Air above the top surface.
    pub air: f64,
    /// Both arms (GSG with two gaps) or one gap (signal | rib | ground).
    pub two_arms: bool,
    /// Mesh: rib boundary size, electrode boundary size, largest size.
    pub rib_size: f64,
    pub metal_size: f64,
    pub max_size: f64,
    /// Pockels tensor of the crystal (Voigt rows, 6 x 3, m/V, crystal
    /// frame) instead of the library's, e.g. a paper's stated coefficients.
    pub pockels: Option<Vec<Vec<f64>>>,
    /// RF conductivity of the electrodes (S/m) instead of the metal's
    /// library value (e.g. silver electrodes with the gold optical model).
    pub metal_conductivity: Option<f64>,
    /// RF loss tangent of the crystal and conductivity of the silicon handle (S/m).
    pub crystal_tan_delta: f64,
    pub substrate_conductivity: f64,
}

impl Default for Tfln {
    fn default() -> Self {
        Tfln {
            crystal: "LiNbO3".into(),
            cut: "x-cut".into(),
            index: None,
            film: 600e-9,
            slab: 300e-9,
            width_top: 1.2e-6,
            sidewall: 60.0,
            box_thickness: 4.7e-6,
            substrate: 20e-6,
            cladding: 0.0,
            gap: 5e-6,
            signal_width: 20e-6,
            ground_width: 40e-6,
            metal_thickness: 0.8e-6,
            metal: "Au".into(),
            air: 20e-6,
            two_arms: true,
            rib_size: 30e-9,
            metal_size: 100e-9,
            max_size: 4e-6,
            pockels: None,
            metal_conductivity: None,
            crystal_tan_delta: 0.0,
            substrate_conductivity: 0.0,
        }
    }
}

impl Tfln {
    /// x of the rib centre of arm `k` (0: left gap, 1: right gap).
    pub fn rib_center(&self, k: usize) -> f64 {
        let off = 0.5 * self.signal_width + 0.5 * self.gap;
        if !self.two_arms {
            return 0.0;
        }
        if k == 0 { -off } else { off }
    }

    /// Optical window around the rib of arm `k`: `margin` beyond the rib's
    /// base on each side, `below` into the oxide and `above` the film.
    pub fn window(&self, k: usize, margin: f64, below: f64, above: f64) -> [f64; 4] {
        let c = self.rib_center(k);
        let h = self.film - self.slab;
        let wb = self.width_top + 2.0 * h / self.sidewall.to_radians().tan();
        [c - 0.5 * wb - margin, -below, c + 0.5 * wb + margin, self.film + above]
    }

    pub fn section(&self) -> Section {
        let mut shapes = vec![];
        let mut x0 = -0.5 * self.signal_width - self.gap - self.ground_width;
        let mut x1 = -x0;
        if !self.two_arms {
            x0 = -0.5 * self.gap - self.ground_width;
            x1 = -x0;
        }
        let pad = 10e-6;
        let (xa, xb) = (x0 - pad, x1 + pad);
        let top = self.slab + self.cladding.max(self.metal_thickness) + self.air;
        // background: air
        shapes.push(Shape::rect("air", "air", [xa, -self.box_thickness - self.substrate, xb, top], 100, 0.0));
        shapes.push(Shape::rect("substrate", "Si", [xa, -self.box_thickness - self.substrate, xb, -self.box_thickness], 50, 0.0));
        shapes.push(Shape::rect("box", "SiO2", [xa, -self.box_thickness, xb, 0.0], 50, 0.0));
        if self.cladding > 0.0 {
            shapes.push(Shape::rect("cladding", "SiO2", [xa, 0.0, xb, self.slab + self.cladding], 60, 0.0));
        }
        shapes.push(Shape::rect("slab", "crystal", [xa, 0.0, xb, self.slab], 20, 0.0));
        let arms: Vec<usize> = if self.two_arms { vec![0, 1] } else { vec![0] };
        for &k in &arms {
            let t = Trapezoid { center: self.rib_center(k), bottom: self.slab, top: self.film, width_top: self.width_top, angle: self.sidewall };
            shapes.push(Shape::trapezoid(&format!("rib{}", k + 1), "crystal", t, 10, 0.0));
        }
        let (yb, yt) = (self.slab, self.slab + self.metal_thickness);
        if self.two_arms {
            let s = 0.5 * self.signal_width;
            shapes.push(Shape::rect("signal", &self.metal, [-s, yb, s, yt], 0, 0.0));
            shapes.push(Shape::rect("ground1", &self.metal, [-s - self.gap - self.ground_width, yb, -s - self.gap, yt], 0, 0.0));
            shapes.push(Shape::rect("ground2", &self.metal, [s + self.gap, yb, s + self.gap + self.ground_width, yt], 0, 0.0));
        } else {
            let g = 0.5 * self.gap;
            shapes.push(Shape::rect("signal", &self.metal, [-g - self.ground_width, yb, -g, yt], 0, 0.0));
            shapes.push(Shape::rect("ground1", &self.metal, [g, yb, g + self.ground_width, yt], 0, 0.0));
        }
        let mut materials = BTreeMap::new();
        materials.insert(
            "crystal".to_string(),
            MaterialSpec {
                crystal: Some(self.crystal.clone()),
                orientation: Some(Orientation::Cut(self.cut.clone())),
                index: self.index.map(|(o, e)| Num::V(vec![o, e])),
                pockels: self.pockels.clone(),
                tan_delta: self.crystal_tan_delta,
                ..Default::default()
            },
        );
        if let Some(c) = self.metal_conductivity {
            materials.insert(self.metal.clone(), MaterialSpec { conductivity: c, conductor: true, ..Default::default() });
        }
        if self.substrate_conductivity != 0.0 {
            materials.insert("Si".to_string(), MaterialSpec { conductivity: self.substrate_conductivity, ..Default::default() });
        }
        let mut refine = vec![(arms.iter().map(|k| format!("rib{}", k + 1)).collect::<Vec<_>>(), self.rib_size)];
        let metals: Vec<String> = if self.two_arms { vec!["signal".into(), "ground1".into(), "ground2".into()] } else { vec!["signal".into(), "ground1".into()] };
        refine.push((metals, self.metal_size));
        Section { shapes, materials, mesh: MeshSpec { size: self.max_size, grading: 0.3, refine } }
    }
}
