//! Travelling-wave electrodes as quasi-TEM transmission lines, and the
//! small-signal electro-optic response of a travelling-wave modulator.
//!
//! Quasi-TEM line from 2-D statics: C (all dielectrics) and C0 (dielectrics
//! replaced by vacuum) per length give L = 1/(c^2 C0), Z0 = 1/(c sqrt(C C0))
//! and the microwave index n_m = sqrt(C/C0). Losses:
//! * conductor: Wheeler's incremental-inductance rule,
//!   R = (R_s/mu0) dL/dn (n: inward recession of every metal wall),
//!   R_s = sqrt(pi f mu0 / sigma), with dL/dn from two meshes with the metal
//!   walls moved out and in by `delta` (central difference); the surface
//!   impedance (1 + i) R_s adds an internal inductance R/omega; below the
//!   frequency where the skin depth reaches half the metal thickness the DC
//!   resistance is used (R = max(R_dc, R_hf));
//! * dielectric: G = omega eps0 sum_r tan(delta_r) int_r E.eps_r E +
//!   sum_r sigma_r int_r |E|^2 (per volt squared, from the same field).
//!
//! The line then has gamma = sqrt((R + i omega L')(G + i omega C)) and
//! Z_c = sqrt((R + i omega L')/(G + i omega C)).
//!
//! Validity: quasi-TEM (transverse size small against the RF wavelength,
//! below the onset of substrate and higher-order modes); Wheeler's rule for
//! skin depths small against the metal thickness and edge radii.
//!
//! Travelling-wave response (small signal): the line from the source
//! (Z_s at z = 0) to the load (Z_L at z = L) carries
//! V(z) = V+ (e^{-gamma z} + Gamma_L e^{-2 gamma L} e^{gamma z}); light
//! entering at t0 sees V(z) at t0 + n_g z / c, so the phase modulation is
//! proportional to int_0^L V(z) e^{i omega n_g z / c} dz. The response is
//! normalised to its low-frequency value; the 3-dB electro-optic bandwidth
//! is where 20 log10 |m(f)/m(0)| = -3 dB (the detected RF power).

use crate::section::{C0, EPS0, MU0, Meshed, Section};
use crate::statics::{self, Outer, Statics};
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64 as C;

/// Quasi-TEM quantities of a line.
#[derive(Clone, Debug)]
pub struct Line {
    /// Capacitance per length with dielectrics, and in vacuum (F/m).
    pub c: f64,
    pub c0: f64,
    /// External inductance per length (H/m).
    pub l: f64,
    pub z0: f64,
    pub n_m: f64,
    /// dL/dn (H/m per m of recession), Wheeler.
    pub dl_dn: f64,
    /// Conductivity of the metal (S/m), metal thickness (m) and the DC
    /// resistance per length (ohm/m, signal plus parallel grounds).
    pub sigma: f64,
    pub thickness: f64,
    pub r_dc: f64,
    /// G/omega from loss tangents (S/m per rad/s) and G from conductivity (S/m).
    pub g_tan: f64,
    pub g_sigma: f64,
}

/// Electrode description for a line analysis.
#[derive(Clone, Debug)]
pub struct Electrodes {
    pub signal: String,
    pub grounds: Vec<String>,
}

fn rect_of(sec: &Section, name: &str) -> Result<[f64; 4]> {
    let s = sec.shapes.iter().find(|s| s.name == name).ok_or_else(|| anyhow!("no shape named {name:?}"))?;
    s.rect.ok_or_else(|| anyhow!("electrode {name}: Wheeler's rule needs rectangle electrodes"))
}

/// The section with every electrode wall moved inward by `d` (outward if negative).
fn recede(sec: &Section, el: &Electrodes, d: f64) -> Result<Section> {
    let mut s = sec.clone();
    for name in std::iter::once(&el.signal).chain(el.grounds.iter()) {
        let r = rect_of(sec, name)?;
        let sh = s.shapes.iter_mut().find(|x| &x.name == name).unwrap();
        sh.rect = Some([r[0] + d, r[1] + d, r[2] - d, r[3] - d]);
    }
    Ok(s)
}

fn solve_line(sec: &Section, el: &Electrodes, outer: Outer, vacuum: bool) -> Result<(Meshed, Statics)> {
    let m = sec.mesh(1.55e-6, None, None, &[])?;
    let mut pots = vec![(m.tag_of(&el.signal)?, 1.0)];
    for g in &el.grounds {
        pots.push((m.tag_of(g)?, 0.0));
    }
    let st = statics::solve(&m, &pots, outer, 2, vacuum)?;
    Ok((m, st))
}

/// Quasi-TEM analysis; `delta`: wall displacement of Wheeler's rule (m;
/// 0: no conductor-loss analysis, dL/dn = 0).
pub fn analyse(sec: &Section, el: &Electrodes, outer: Outer, delta: f64) -> Result<Line> {
    let (m, st) = solve_line(sec, el, outer, false)?;
    let (_, st0) = solve_line(sec, el, outer, true)?;
    let c = st.capacitance();
    let c0 = st0.capacitance();
    let l = 1.0 / (C0 * C0 * c0);
    let lof = |d: f64| -> Result<f64> {
        let s = recede(sec, el, d)?;
        let (_, st) = solve_line(&s, el, outer, true)?;
        Ok(1.0 / (C0 * C0 * st.capacitance()))
    };
    let dl_dn = if delta > 0.0 { (lof(delta)? - lof(-delta)?) / (2.0 * delta) } else { 0.0 };
    // metal: conductivity and DC resistance
    let mat = sec.material(&sec.shapes.iter().find(|s| s.name == el.signal).unwrap().material, 1.55e-6)?;
    let sigma = mat.conductivity;
    if sigma <= 0.0 {
        bail!("electrode metal has no conductivity: give \"conductivity\"");
    }
    let rs = rect_of(sec, &el.signal)?;
    let thickness = rs[3] - rs[1];
    let area_s = (rs[2] - rs[0]) * thickness;
    let area_g: f64 = el.grounds.iter().map(|g| rect_of(sec, g).map(|r| (r[2] - r[0]) * (r[3] - r[1]))).collect::<Result<Vec<_>>>()?.iter().sum();
    let r_dc = 1.0 / (sigma * area_s) + if area_g > 0.0 { 1.0 / (sigma * area_g) } else { 0.0 };
    // dielectric loss shares
    let (mut g_tan, mut g_sigma) = (0.0, 0.0);
    for (tag, mat) in m.materials.iter().enumerate() {
        if mat.conductor {
            continue;
        }
        if mat.tan_delta > 0.0 {
            g_tan += EPS0 * mat.tan_delta * st.energy_integral(&m.mesh, &[tag as u32]);
        }
        if mat.conductivity > 0.0 {
            // int |E|^2 over the region: the energy integral with eps -> 1
            let s1 = Statics { space: st.space.clone(), u: st.u.clone(), stiffness: st.stiffness.clone(), eps: vec![[1.0, 1.0, 0.0]; m.mesh.n_tris()], dirichlet: vec![] };
            g_sigma += mat.conductivity * s1.energy_integral(&m.mesh, &[tag as u32]);
        }
    }
    Ok(Line { c, c0, l, z0: 1.0 / (C0 * (c * c0).sqrt()), n_m: (c / c0).sqrt(), dl_dn, sigma, thickness, r_dc, g_tan, g_sigma })
}

impl Line {
    /// Series resistance per length at f (ohm/m).
    pub fn r(&self, f: f64) -> f64 {
        let rs = (std::f64::consts::PI * f * MU0 / self.sigma).sqrt();
        (rs / MU0 * self.dl_dn).max(self.r_dc)
    }
    /// Skin depth (m).
    pub fn skin_depth(&self, f: f64) -> f64 {
        1.0 / (std::f64::consts::PI * f * MU0 * self.sigma).sqrt()
    }
    /// Propagation constant and characteristic impedance at f.
    pub fn gamma_zc(&self, f: f64) -> (C, C) {
        let w = 2.0 * std::f64::consts::PI * f;
        let r = self.r(f);
        // surface impedance (1 + i) R_s: internal inductance R / omega in the skin regime
        let li = if r > self.r_dc { r / w } else { 0.0 };
        let z = C::new(r, w * (self.l + li));
        let y = C::new(self.g_tan * w + self.g_sigma, w * self.c);
        ((z * y).sqrt(), (z / y).sqrt())
    }
    /// Attenuation (dB/m) at f.
    pub fn loss_db_per_m(&self, f: f64) -> f64 {
        20.0 / std::f64::consts::LN_10 * self.gamma_zc(f).0.re
    }
    /// Conductor-loss attenuation alone (Np/m), low-loss form R / (2 Z0).
    pub fn alpha_c(&self, f: f64) -> f64 {
        self.r(f) / (2.0 * self.z0)
    }
}

/// A travelling-wave modulator: line, optical group index, length, terminations.
#[derive(Clone, Debug)]
pub struct TravellingWave {
    pub line: Line,
    pub n_g: f64,
    pub length: f64,
    pub z_source: f64,
    pub z_load: f64,
}

impl TravellingWave {
    /// Unnormalised response int_0^L V(z) e^{i omega n_g z / c} dz / L per volt of source EMF.
    fn raw(&self, f: f64) -> C {
        let (g, zc) = self.line.gamma_zc(f);
        let l = self.length;
        let gs = (self.z_source - zc) / (self.z_source + zc);
        let gl = (self.z_load - zc) / (self.z_load + zc);
        let e2 = (-2.0 * g * l).exp();
        let vp = zc / (zc + self.z_source) / (1.0 - gs * gl * e2);
        let ko = C::new(0.0, 2.0 * std::f64::consts::PI * f * self.n_g / C0);
        // int_0^L e^{(-g + ko) z} dz and int_0^L e^{(g + ko) z} dz
        let int = |a: C| if a.norm() * l < 1e-9 { C::new(l, 0.0) } else { ((a * l).exp() - 1.0) / a };
        vp * (int(-g + ko) + gl * e2 * int(g + ko)) / l
    }
    /// Normalised small-signal response m(f)/m(f_low).
    pub fn response(&self, f: f64) -> C {
        self.raw(f) / self.raw(1e6)
    }
    /// Response in dB (20 log10 |m|).
    pub fn response_db(&self, f: f64) -> f64 {
        20.0 * self.response(f).norm().log10()
    }
    /// 3-dB electro-optic bandwidth (Hz), searched up to `f_max`.
    pub fn bandwidth_3db(&self, f_max: f64) -> f64 {
        let n = 2000;
        let mut prev = 1e6;
        for i in 1..=n {
            let f = f_max * i as f64 / n as f64;
            if self.response_db(f) <= -3.0 {
                let (mut lo, mut hi) = (prev, f);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if self.response_db(mid) <= -3.0 {
                        hi = mid
                    } else {
                        lo = mid
                    }
                }
                return 0.5 * (lo + hi);
            }
            prev = f;
        }
        f64::INFINITY
    }
}

/// Complete elliptic integral of the first kind K(k) (modulus k), by the AGM.
pub fn ellip_k(k: f64) -> f64 {
    let (mut a, mut b) = (1.0, (1.0 - k * k).sqrt());
    for _ in 0..60 {
        let (an, bn) = (0.5 * (a + b), (a * b).sqrt());
        a = an;
        b = bn;
        if (a - b).abs() < 1e-16 * a {
            break;
        }
    }
    std::f64::consts::PI / (2.0 * a)
}

/// Conductor attenuation (Np/m) of a CPW with infinitely wide grounds,
/// strip `s`, gaps `w`, metal thickness `t` (t << w), surface resistance
/// `rs`, effective permittivity `eps_eff` (Owyang and Wu, 1958; the form of
/// K. C. Gupta, R. Garg, I. Bahl, P. Bhartia, Microstrip Lines and
/// Slotlines, 2nd ed., Artech House 1996, eq. 7.32).
pub fn cpw_conductor_loss(s: f64, w: f64, t: f64, rs: f64, eps_eff: f64) -> f64 {
    let (a, b) = (0.5 * s, 0.5 * s + w);
    let k = a / b;
    let kp = (1.0 - k * k).sqrt();
    let pc = |x: f64| (std::f64::consts::PI + (8.0 * std::f64::consts::PI * x * (1.0 - k) / (t * (1.0 + k))).ln()) / x;
    rs * eps_eff.sqrt() / (480.0 * std::f64::consts::PI * ellip_k(k) * ellip_k(kp) * (1.0 - k * k)) * (pc(a) + pc(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elliptic() {
        // K(1/sqrt 2) = Gamma(1/4)^2 / (4 sqrt(pi))
        assert!((ellip_k(std::f64::consts::FRAC_1_SQRT_2) - 1.854_074_677_301_372).abs() < 1e-14);
    }

    #[test]
    fn matched_lossless_line_has_sinc_response() {
        let line = Line { c: 1.6e-10, c0: 1.6e-10 / 4.84, l: 0.0, z0: 0.0, n_m: 2.2, dl_dn: 0.0, sigma: 1e30, thickness: 1e-6, r_dc: 0.0, g_tan: 0.0, g_sigma: 0.0 };
        let mut line = line;
        line.l = 1.0 / (C0 * C0 * line.c0);
        line.z0 = (line.l / line.c).sqrt();
        let z0 = line.z0;
        let tw = TravellingWave { line, n_g: 2.0, length: 0.02, z_source: z0, z_load: z0 };
        // |m| = |sinc(u)|, u = omega (n_m - n_g) L / 2c
        let f = 20e9;
        let u = 2.0 * std::f64::consts::PI * f * 0.2 * 0.02 / (2.0 * C0);
        assert!((tw.response(f).norm() - (u.sin() / u).abs()).abs() < 1e-6);
    }
}
