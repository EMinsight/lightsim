//! Antenna quantities from a far-field monitor and the excited lumped port,
//! and the radar cross section of a scatterer.
//!
//! With the radiation intensity `U(theta, phi)` of the far-field monitor,
//! the power `P_rad` radiated through the monitor's box (its flux), the power
//! `P_acc = Re(V I*) / 2` accepted at the port and the power `P_inc = |a|^2 / 2`
//! incident on it:
//!
//! ```text
//! directivity            D   = 4 pi U / P_rad
//! gain                   G   = 4 pi U / P_acc = e_rad D
//! realized gain          G_r = 4 pi U / P_inc = (1 - |S11|^2) G
//! radiation efficiency   e_rad = P_rad / P_acc
//! ```
//!
//! All are ratios of spectral densities of one run, so the pulse cancels.
//! The partial gains split `U` over the polarisations of the far field
//! `E = (e_theta theta^ + e_phi phi^) exp(i k r) / r`: theta and phi, right-
//! and left-hand circular (IEEE senses for fields `exp(-i w t)`:
//! `E_R = (e_theta - i e_phi) / sqrt 2`, `E_L = (e_theta + i e_phi) / sqrt 2`),
//! and the axial ratio is `(|E_R| + |E_L|) / ||E_R| - |E_L||` (1 for circular,
//! infinite for linear polarisation). Ludwig's third definition gives the
//! co- and cross-polar fields for a reference polarisation along an axis
//! ([`ludwig3`]).

use crate::constants::{ETA0, PI};
use crate::plan::Plan;
use crate::results::{FarFieldResult, Results};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Antenna quantities of one far-field monitor (arrays over directions are
/// `[freq][theta][phi]`, like the far-field result).
#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq)]
pub struct AntennaResult {
    /// The excited port.
    pub port: String,
    pub freqs: Vec<f64>,
    pub theta: Vec<f64>,
    pub phi: Vec<f64>,
    /// Per frequency: radiated, accepted and incident power (spectral
    /// densities, W s^2), radiation efficiency, |S11|.
    pub radiated_power: Vec<f64>,
    pub accepted_power: Vec<f64>,
    pub incident_power: Vec<f64>,
    pub radiation_efficiency: Vec<f64>,
    pub s11_magnitude: Vec<f64>,
    /// Per frequency: the largest directivity, gain and realized gain over
    /// the sampled directions, and the direction (theta, phi) of the largest
    /// directivity.
    pub max_directivity: Vec<f64>,
    pub max_gain: Vec<f64>,
    pub max_realized_gain: Vec<f64>,
    pub max_direction: Vec<[f64; 2]>,
    /// Over directions.
    pub directivity: Vec<f64>,
    pub gain: Vec<f64>,
    pub realized_gain: Vec<f64>,
    /// Partial gains (of the accepted power) of the theta, phi, right- and
    /// left-hand circular components; axial ratio.
    pub gain_theta: Vec<f64>,
    pub gain_phi: Vec<f64>,
    pub gain_rhcp: Vec<f64>,
    pub gain_lhcp: Vec<f64>,
    pub axial_ratio: Vec<f64>,
}

/// Axial ratio of the far field `(e_theta, e_phi)`.
pub fn axial_ratio(et: Complex64, ep: Complex64) -> f64 {
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let r = ((et - Complex64::i() * ep) * s2).norm();
    let l = ((et + Complex64::i() * ep) * s2).norm();
    if (r - l).abs() <= 1e-300 { f64::INFINITY } else { (r + l) / (r - l).abs() }
}

/// Ludwig-3 co- and cross-polar components at azimuth `phi` for a reference
/// polarisation along x (`phi_ref = 0`) or y (`phi_ref = pi / 2`):
/// `co = e_theta cos(phi - phi_ref) - e_phi sin(phi - phi_ref)`,
/// `cross = e_theta sin(phi - phi_ref) + e_phi cos(phi - phi_ref)`.
pub fn ludwig3(et: Complex64, ep: Complex64, phi: f64, phi_ref: f64) -> (Complex64, Complex64) {
    let (s, c) = (phi - phi_ref).sin_cos();
    (et * c - ep * s, et * s + ep * c)
}

fn intensity(et: Complex64, ep: Complex64, n: f64) -> f64 {
    (et.norm_sqr() + ep.norm_sqr()) / (2.0 * ETA0 / n)
}

/// Antenna quantities of far-field monitor `ff` with port result `port`
/// (matched by frequency value).
pub fn antenna_result(ff: &FarFieldResult, port_name: &str, port: &crate::rf::ports::PortResult, n_medium: f64) -> AntennaResult {
    let (nt, np) = (ff.theta.len(), ff.phi.len());
    let mut a = AntennaResult { port: port_name.to_string(), freqs: ff.freqs.clone(), theta: ff.theta.clone(), phi: ff.phi.clone(), ..Default::default() };
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    for (fi, f) in ff.freqs.iter().enumerate() {
        let k = port.freqs.iter().position(|x| (x - f).abs() <= 1e-9 * f.abs());
        let (pacc, pinc, s11) = match k {
            Some(k) => (port.accepted_power[k], port.incident_power[k], port.s11(k).norm()),
            None => (f64::NAN, f64::NAN, f64::NAN),
        };
        let prad = ff.flux[fi];
        a.radiated_power.push(prad);
        a.accepted_power.push(pacc);
        a.incident_power.push(pinc);
        a.radiation_efficiency.push(prad / pacc);
        a.s11_magnitude.push(s11);
        let (mut md, mut mg, mut mr, mut dir) = (0.0f64, 0.0f64, 0.0f64, [0.0, 0.0]);
        for ti in 0..nt {
            for pi in 0..np {
                let o = (fi * nt + ti) * np + pi;
                let et = Complex64::new(ff.e_theta_re[o], ff.e_theta_im[o]);
                let ep = Complex64::new(ff.e_phi_re[o], ff.e_phi_im[o]);
                let u = ff.intensity[o];
                let d = 4.0 * PI * u / prad;
                let g = 4.0 * PI * u / pacc;
                let gr = 4.0 * PI * u / pinc;
                if d > md {
                    md = d;
                    dir = [ff.theta[ti], ff.phi[pi]];
                }
                mg = mg.max(g);
                mr = mr.max(gr);
                a.directivity.push(d);
                a.gain.push(g);
                a.realized_gain.push(gr);
                let z = Complex64::new(0.0, 0.0);
                a.gain_theta.push(4.0 * PI * intensity(et, z, n_medium) / pacc);
                a.gain_phi.push(4.0 * PI * intensity(z, ep, n_medium) / pacc);
                a.gain_rhcp.push(4.0 * PI * intensity((et - Complex64::i() * ep) * s2, z, n_medium) / pacc);
                a.gain_lhcp.push(4.0 * PI * intensity((et + Complex64::i() * ep) * s2, z, n_medium) / pacc);
                a.axial_ratio.push(axial_ratio(et, ep));
            }
        }
        a.max_directivity.push(md);
        a.max_gain.push(mg);
        a.max_realized_gain.push(mr);
        a.max_direction.push(dir);
    }
    a
}

/// Attach antenna results to `res` for every far-field monitor of the plan,
/// when the run has exactly one excited lumped port.
pub fn attach(res: &mut Results, plan: &Plan) {
    let ex: Vec<&crate::rf::ports::PortPlan> = plan.ports.iter().filter(|p| p.port.excite).collect();
    if ex.len() != 1 {
        return;
    }
    let name = ex[0].port.name.clone();
    let Some(pr) = res.ports.get(&name).cloned() else { return };
    let mut out = std::collections::BTreeMap::new();
    for d in &plan.dft {
        if let crate::plan::DftKind::FarField { n_medium, .. } = &d.kind
            && let Some(ff) = res.far_field.get(&d.name)
        {
            out.insert(d.name.clone(), antenna_result(ff, &name, &pr, *n_medium));
        }
    }
    res.antenna = out;
}

/// Radar cross section `sigma = 4 pi U / I_inc` (m^2) over the directions of
/// far-field monitor `ff`, for a plane wave of peak field `amplitude * S(f)`
/// (`S` the spectrum of its signal, `spectrum[f]`): `I_inc = |E|^2 / (2 eta)`.
/// The far-field box must lie in the scattered-field region of a TFSF source
/// (outside its box), so that `U` is the scattered intensity.
pub fn radar_cross_section(ff: &FarFieldResult, spectrum: &[Complex64], amplitude: f64, n_medium: f64) -> Vec<f64> {
    let (nt, np) = (ff.theta.len(), ff.phi.len());
    let mut out = Vec::with_capacity(ff.intensity.len());
    for fi in 0..ff.freqs.len() {
        let inc = (amplitude * spectrum[fi]).norm_sqr() / (2.0 * ETA0 / n_medium);
        for o in 0..nt * np {
            out.push(4.0 * PI * ff.intensity[fi * nt * np + o] / inc);
        }
    }
    out
}
