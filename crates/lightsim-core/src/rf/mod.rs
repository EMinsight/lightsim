//! High-frequency structures: antennas, transmission lines and RF circuits.
//!
//! All inputs are SI (metres, hertz, siemens per metre), so GHz work needs no
//! change of units. This module adds to the FDTD engine:
//!
//! * **conductors** for RF work: closed metal bodies ([`Conductor`] on a PEC
//!   medium: the tangential E on every face of the body is held, also on the
//!   upper faces that the plain PEC medium leaves free), zero-thickness metal
//!   sheets ([`MetalSheet`]: traces, patches, ground planes), and the
//!   finite conductivity of metals much thicker than the skin depth through
//!   a surface impedance fitted with poles ([`impedance`]);
//! * **lumped ports** ([`LumpedPort`]): a resistive voltage source across a
//!   gap, with the port voltage from a line integral of E, the current from
//!   the circulation of H around the gap, and from them Z_in(f), S11, VSWR
//!   and the accepted power ([`ports`]);
//! * **TEM and waveguide ports**: the quasi-static mode of a line with
//!   conductors (coaxial, microstrip, coplanar) solved on the port plane of
//!   the grid, and the analytic TE_mn modes of rectangular metal waveguides,
//!   as profiles for the mode source and mode monitor ([`tem`]);
//! * **antenna quantities** from the far-field monitor and the port:
//!   directivity, gain, realized gain, radiation efficiency, co- and
//!   cross-polar fields, axial ratio, radar cross section ([`antenna`]);
//! * the analytic and published **references** of the RF validation cases
//!   ([`reference`]).
//!
//! The surface impedance and the metal sheets run through the zero-thickness
//! sheet update that the CPU and the GPU engines already have (see
//! [`impedance`] for the exact mapping), and the lumped ports through the
//! lossy E update and the E injection tables: no engine needs a new kernel.

pub mod antenna;
pub mod impedance;
pub mod ports;
pub mod reference;
pub mod tem;

use crate::sources::{Direction, TimeSignal};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// RF options of a PEC medium (`Medium::conductor`).
///
/// A medium with `pec = true` and a `conductor` entry is a **closed** metal
/// body: an E sample is held at zero when its position lies inside the body
/// or on its surface (the plain PEC medium uses half-open boxes, which leave
/// the tangential E on the upper faces free, so a body acts one cell short
/// along each axis and a body of zero thickness holds nothing).
///
/// With `conductivity > 0` the tangential E on the surface of the body is not
/// zero but follows the surface impedance of a metal much thicker than the
/// skin depth, `E_t = Z_s(w) J_s` with `Z_s = sqrt(-i w mu0 / sigma)`
/// (fields `exp(-i w t)`; `Z_s = R_s (1 - i)`, `R_s = sqrt(w mu0 / (2 sigma))`),
/// fitted with poles over `band` (see [`impedance`]).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
pub struct Conductor {
    /// Bulk conductivity (S/m); 0 (default) is a perfect conductor.
    #[serde(default)]
    pub conductivity: f64,
    /// Band (Hz) over which the surface impedance is fitted. Default: the
    /// band of the sources (centre +- 3 widths of their spectra, clipped to
    /// 1/20 of the centre at the low end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<[f64; 2]>,
    /// Conformal surface (opt-in): instead of holding whole grid edges (a
    /// staircase), the body's surface cuts the cells where it passes. Each
    /// edge keeps the length of its part outside the metal and each H sample
    /// the area of its face outside the metal (the Dey-Mittra update of
    /// Faraday's law), with the face area raised where needed so that the
    /// time step stays at the Courant limit of the grid (the rule of
    /// Benkler, Chavannes and Kuster, IEEE TAP 54, 1843, 2006). With a
    /// conductivity the surface impedance acts along the cut surface (the
    /// chords of the cut faces, [`crate::plan::ConformalImpedance`]). See
    /// [`crate::plan`]'s conformal phase.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub conformal: bool,
}

/// A zero-thickness metal sheet: a trace, a patch or a ground plane on the
/// plane `x_axis = position`, or a rectangle (`min` / `max`) or polygon on it.
///
/// The sheet is put on the node plane nearest to `position` (generated
/// meshes do not move a node onto it: give the mesh a node there, with a
/// uniform step that divides the distance or with an explicit mesh). The
/// tangential E samples of that plane whose positions lie inside the patch
/// or on its edge carry the metal:
///
/// * `conductivity = 0` (default): a perfect conductor (E_t = 0);
/// * `conductivity > 0`: a metal of that conductivity and `thickness`, with
///   the impedance `Z = Z_s coth(gamma t)`, `gamma = sqrt(-i w mu0 sigma)`,
///   of a layer of thickness t whose current flows on one side (the side
///   facing the field: microstrip lines, patches, ground planes). It tends to
///   the sheet resistance `1 / (sigma t)` for t much below the skin depth and
///   to the surface impedance `Z_s` for t much above it. A strip that carries
///   the same current on both faces loses twice as much in this model as in
///   reality; give such a conductor its thickness as a [`Conductor`] body.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MetalSheet {
    #[serde(default)]
    pub name: String,
    /// Axis normal to the sheet: 0 / 1 / 2 or "x" / "y" / "z".
    #[serde(deserialize_with = "crate::spec::de_axis")]
    pub axis: usize,
    pub position: f64,
    /// Corners of a rectangular patch (components along `axis` ignored);
    /// without them and without `polygon` the sheet fills the plane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<[f64; 3]>,
    /// Vertices (u, v) of a polygonal patch, u and v the two other axes in
    /// increasing order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<[f64; 2]>>,
    /// Conductivity (S/m) of the metal; 0 (default) is a perfect conductor.
    #[serde(default)]
    pub conductivity: f64,
    /// Thickness (m) of the metal the sheet stands for (needed with a
    /// conductivity).
    #[serde(default)]
    pub thickness: f64,
    /// Band (Hz) of the impedance fit (default: the band of the sources).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<[f64; 2]>,
}

impl MetalSheet {
    pub fn check(&self, invariant: Option<usize>) -> Result<()> {
        if self.axis > 2 {
            bail!("metal sheet '{}': axis must be 0, 1 or 2", self.name);
        }
        if invariant == Some(self.axis) {
            bail!("metal sheet '{}' is normal to the invariant axis of this 2-D simulation", self.name);
        }
        if self.min.is_some() != self.max.is_some() {
            bail!("metal sheet '{}': give both min and max, or neither", self.name);
        }
        if self.min.is_some() && self.polygon.is_some() {
            bail!("metal sheet '{}': give a rectangle or a polygon, not both", self.name);
        }
        if let Some(p) = &self.polygon && p.len() < 3 {
            bail!("metal sheet '{}': a polygon needs at least three vertices", self.name);
        }
        if !(self.conductivity >= 0.0 && self.conductivity.is_finite()) {
            bail!("metal sheet '{}': the conductivity must be finite and >= 0", self.name);
        }
        if self.conductivity > 0.0 && !(self.thickness > 0.0 && self.thickness.is_finite()) {
            bail!("metal sheet '{}': a conductivity needs a thickness > 0", self.name);
        }
        Ok(())
    }

    /// Whether the in-plane point (u, v) lies inside the patch or on its
    /// edge (tolerance `tol`).
    pub fn contains(&self, p: [f64; 2], tol: f64) -> bool {
        let (u, v) = crate::sheet::in_plane(self.axis);
        if let (Some(mn), Some(mx)) = (self.min, self.max) {
            let ax = [u, v];
            return (0..2).all(|q| {
                let (a, b) = (mn[ax[q]].min(mx[ax[q]]), mn[ax[q]].max(mx[ax[q]]));
                p[q] >= a - tol && p[q] <= b + tol
            });
        }
        if let Some(poly) = &self.polygon {
            if crate::geometry::point_in_polygon(poly, p[0], p[1]) {
                return true;
            }
            // on (or within tol of) an edge
            let n = poly.len();
            return (0..n).any(|i| seg_dist(p, poly[i], poly[(i + 1) % n]) <= tol);
        }
        true
    }
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// Deliberately broken variants of this module, for showing that the RF
/// validation cases fail when the implementation is wrong: the
/// comma-separated names in the environment variable `LIGHTSIM_RF_BREAK`
/// (`half_step`: the port current without the half-step phase of H;
/// `port_resistance`: the port's conductance doubled; `open_faces`: conductor
/// bodies with the half-open ownership of the plain PEC medium;
/// `surface_resistance`: the surface impedance of a metal four times more
/// conductive; `sibc_shunt`: the H samples inside a metal body with a surface
/// impedance left free, which shunts the impedance with the first cell;
/// `tem_high_faces`: the port-mode solver takes the E samples on the high
/// faces of the domain as vacuum). Never set in normal use: read only in
/// builds with the cargo feature `break-switches` (and in this crate's unit
/// tests); in any other build every variant is off.
#[cfg(any(test, feature = "break-switches"))]
pub fn broken(name: &str) -> bool {
    std::env::var("LIGHTSIM_RF_BREAK").map(|v| v.split(',').any(|s| s.trim() == name)).unwrap_or(false)
}

/// Deliberately broken variants: none in this build (see the cargo feature
/// `break-switches`).
#[cfg(not(any(test, feature = "break-switches")))]
#[inline(always)]
pub fn broken(_name: &str) -> bool {
    false
}

fn d_resistance() -> f64 {
    50.0
}
fn one() -> f64 {
    1.0
}

/// A lumped port: a resistive voltage source (open-circuit voltage
/// `amplitude * signal(t)` in series with `resistance`) across a gap.
///
/// The gap is the box `[min, max]`: along `axis` it spans the gap between
/// the two terminals (the conductors should end on the node planes at
/// `min[axis]` and `max[axis]`); across it, it is a line (both transverse
/// extents zero), a sheet of parallel lines (one extent zero, e.g. the width
/// of a microstrip feed) or a block. The E samples along `axis` inside the
/// box (or on its faces) are the port's edges; a transverse extent that
/// holds no node takes the nearest one.
///
/// Sign conventions: the positive terminal is at `max[axis]` for `direction`
/// "+" (at `min[axis]` for "-"). The port voltage is
/// `V = phi(+) - phi(-) = -int E . dl` from the negative to the positive
/// terminal, the port current `I` the current that leaves the positive
/// terminal into the structure (inside the gap it flows from the negative
/// to the positive terminal), measured as the circulation of H around the
/// edges of the middle row of the gap. The power accepted by the structure
/// is `Re(V I*) / 2`, the input impedance `Z = V / I`, the power waves
/// `a = (V + R I) / (2 sqrt(R))`, `b = (V - R I) / (2 sqrt(R))` with the
/// reference impedance `R = resistance`.
///
/// A port that is not excited (`excite = false`) is a matched load
/// (`resistance`) whose voltage and current are measured as well: one run
/// per excited port gives one column of the N x N scattering matrix
/// (`S_ij = b_i / a_j`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LumpedPort {
    pub name: String,
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Axis of the gap: 0 / 1 / 2 or "x" / "y" / "z".
    #[serde(deserialize_with = "crate::spec::de_axis")]
    pub axis: usize,
    #[serde(default = "d_plus")]
    pub direction: Direction,
    /// Reference (and source) resistance in ohms (default 50).
    #[serde(default = "d_resistance")]
    pub resistance: f64,
    /// Drive this port (a resistive voltage source); otherwise a matched
    /// load.
    #[serde(default)]
    pub excite: bool,
    /// Time signal of the source (needed when `excite`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<TimeSignal>,
    /// Peak open-circuit voltage of the source (V).
    #[serde(default = "one")]
    pub amplitude: f64,
    /// Frequencies (Hz) at which V, I, Z and the power waves are recorded.
    pub freqs: Vec<f64>,
}

fn d_plus() -> Direction {
    Direction::Plus
}

impl LumpedPort {
    pub fn check(&self) -> Result<()> {
        if self.name.is_empty() {
            bail!("a lumped port needs a name");
        }
        if self.axis > 2 {
            bail!("port '{}': axis must be 0, 1 or 2", self.name);
        }
        if !(self.max[self.axis] > self.min[self.axis]) {
            bail!("port '{}': the gap must have a length along its axis (max > min)", self.name);
        }
        for a in 0..3 {
            if self.max[a] < self.min[a] {
                bail!("port '{}': max must not be below min", self.name);
            }
        }
        if !(self.resistance > 0.0 && self.resistance.is_finite()) {
            bail!("port '{}': the resistance must be > 0", self.name);
        }
        if self.excite && self.signal.is_none() {
            bail!("port '{}' is excited but has no signal", self.name);
        }
        if self.freqs.is_empty() {
            bail!("port '{}': give the frequencies to record", self.name);
        }
        Ok(())
    }
    /// +1 if the positive terminal is at `max[axis]`, -1 at `min[axis]`.
    pub fn sign(&self) -> f64 {
        self.direction.sign()
    }
    /// Names of the frequency-domain monitors the port adds.
    pub fn monitor_names(&self) -> (String, String) {
        (format!("port:{}:v", self.name), format!("port:{}:i", self.name))
    }
}

/// The band (Hz) of the sources and excited ports of a simulation: centre +-
/// 3 spectral widths, the low end clipped to centre / 20; `None` without a
/// pulsed source.
pub fn source_band(sim: &crate::spec::Simulation) -> Option<[f64; 2]> {
    let mut lo = f64::INFINITY;
    let mut hi = 0.0f64;
    let sigs = sim.sources.iter().map(|s| s.signal().clone()).chain(sim.lumped_ports.iter().filter_map(|p| p.signal.clone()));
    for s in sigs {
        let (f0, fw) = match s {
            TimeSignal::GaussianPulse { freq0, fwidth, .. } | TimeSignal::ContinuousWave { freq0, fwidth, .. } => (freq0, fwidth),
            TimeSignal::Ricker { freq0, .. } => (freq0, freq0),
            TimeSignal::Custom { .. } => continue,
        };
        lo = lo.min((f0 - 3.0 * fw).max(f0 / 20.0));
        hi = hi.max(f0 + 3.0 * fw);
    }
    (hi > 0.0).then_some([lo, hi])
}

/// The simulation the plan compiler works with when it has lumped ports:
/// every port adds two frequency-domain monitors (E along the gap, H around
/// its middle row) and a zero-amplitude point dipole that carries its signal
/// (so the band, the end time and the time-step choices of the sources see
/// the port's excitation; it injects nothing).
pub fn with_port_monitors<'a>(sim: &'a crate::spec::Simulation, grid: &crate::grid::Grid) -> Result<std::borrow::Cow<'a, crate::spec::Simulation>> {
    if sim.lumped_ports.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(sim));
    }
    let mut s = sim.clone();
    for p in &sim.lumped_ports {
        p.check()?;
        let g = ports::PortGeometry::new(grid, p)?;
        let (vn, inm) = p.monitor_names();
        let (vmin, vmax) = g.v_box(grid);
        s.monitors.push(crate::monitors::Monitor::DftField {
            name: vn,
            min: vmin,
            max: vmax,
            components: vec![crate::grid::Component::e(p.axis)],
            freqs: p.freqs.clone(),
            apodization: Default::default(),
            stride: 0,
        });
        let (imin, imax, comps) = g.i_box(grid);
        s.monitors.push(crate::monitors::Monitor::DftField {
            name: inm,
            min: imin,
            max: imax,
            components: comps,
            freqs: p.freqs.clone(),
            apodization: Default::default(),
            stride: 0,
        });
        if let (true, Some(sig)) = (p.excite, &p.signal) {
            s.sources.push(crate::sources::Source::PointDipole {
                name: format!("port:{}", p.name),
                position: g.center(grid),
                polarization: crate::grid::Component::e(p.axis),
                signal: sig.clone(),
                amplitude: 0.0,
            });
        }
    }
    Ok(std::borrow::Cow::Owned(s))
}
