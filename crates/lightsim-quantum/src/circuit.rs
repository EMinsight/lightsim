//! Linear-optical circuits from classical device data.
//!
//! Every component is an N-port scattering matrix `S(f)` (`b = S a`, with `a`
//! the waves entering the ports and `b` the waves leaving), evaluated at an
//! optical frequency `f` in Hz with the `exp(-i omega t)` convention used by
//! lightsim (propagation over a length `L` multiplies by `exp(+i beta L)`).
//! Components come from:
//!
//! * built-in ideal or parametrised models ([`Model`]): beam splitter /
//!   directional coupler, phase shifter, waveguide with dispersion and loss,
//!   delay, attenuator, MZI, crossing, all-pass and add-drop rings (from
//!   geometry or from resonance parameters such as lightsim's harmonic
//!   inversion gives), arbitrary matrices;
//! * frequency tables ([`Model::Table`]) read from JSON (lightsim's
//!   `write_sparameters` naming `"o2@0,o1@0"` or a plain matrix list) or
//!   Touchstone `.sNp` files, interpolated in frequency.
//!
//! Components are combined either sequentially on numbered modes
//! ([`ModeCircuit`], forward transfer only, the usual way to write an
//! interferometer) or as a port-level netlist ([`Netlist`]) whose connections
//! are solved exactly, reflections and feedback included. The quantum
//! transfer matrix of a circuit is the block `T = S[outputs, inputs]`; when
//! it is lossy (not unitary) [`crate::linalg::dilate`] adds explicit loss
//! modes.

use crate::linalg::{c, eye, submatrix};
use crate::{C64, Error, Mat, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Speed of light in vacuum (m/s).
pub const C0: f64 = 299_792_458.0;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

fn ei(phi: f64) -> C64 {
    C64::from_polar(1.0, phi)
}

/// Reciprocal 2N-port S-matrix of a forward N x N transfer `u`, ports
/// ordered `(in0..in(N-1), out0..out(N-1))`: `S = [[0, u^T], [u, 0]]`.
pub fn reciprocal_from_transfer(u: &Mat) -> Mat {
    let n = u.ncols();
    let m = u.nrows();
    let mut s = Mat::zeros(n + m, n + m);
    s.view_mut((n, 0), (m, n)).copy_from(u);
    s.view_mut((0, n), (n, m)).copy_from(&u.transpose());
    s
}

fn port_names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

/// Built-in component models. Parameters are SI (m, s, Hz, rad); losses are
/// in dB where the name says so.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum Model {
    /// Lossless 2x2 coupler `[[t, i k], [i k, t]]` with `k^2 = cross` (power
    /// cross-coupling, default 0.5); optional excess loss in dB and a linear
    /// dispersion of `cross` around `f0` (`dcross_df` per Hz).
    BeamSplitter {
        #[serde(default = "half")]
        cross: f64,
        #[serde(default)]
        loss_db: f64,
        #[serde(default)]
        dcross_df: f64,
        #[serde(default)]
        f0: f64,
    },
    /// Phase shifter `exp(i phase)` with optional insertion loss.
    PhaseShifter {
        phase: f64,
        #[serde(default)]
        loss_db: f64,
    },
    /// Straight waveguide: `exp(i beta(f) L)` with `beta = 2 pi f0 neff / c +
    /// 2 pi (f - f0) ng / c` and propagation loss in dB/m.
    Waveguide {
        length: f64,
        neff: f64,
        #[serde(default)]
        ng: Option<f64>,
        #[serde(default)]
        loss_db_per_m: f64,
        #[serde(default = "f1550")]
        f0: f64,
    },
    /// Pure delay `exp(i 2 pi f tau)` with optional loss.
    Delay {
        tau: f64,
        #[serde(default)]
        loss_db: f64,
    },
    /// Attenuator with power transmission `transmission` (or `loss_db`).
    Loss {
        #[serde(default)]
        transmission: Option<f64>,
        #[serde(default)]
        loss_db: Option<f64>,
    },
    /// Ideal MZI with Clements' convention
    /// `T = [[e^{i phi} cos theta, -sin theta], [e^{i phi} sin theta, cos theta]]`.
    Mzi { theta: f64, phi: f64 },
    /// Waveguide crossing: `in0 -> out0`, `in1 -> out1` with insertion loss
    /// and crosstalk (dB, negative numbers mean below the input).
    Crossing {
        #[serde(default)]
        loss_db: f64,
        #[serde(default = "minus_inf")]
        crosstalk_db: f64,
    },
    /// All-pass ring (ports `in`, `out`): power coupling `kappa2`, round-trip
    /// `length`, `neff`, `ng` at `f0`, loss in dB/m.
    RingAllPass {
        length: f64,
        neff: f64,
        #[serde(default)]
        ng: Option<f64>,
        kappa2: f64,
        #[serde(default)]
        loss_db_per_m: f64,
        #[serde(default = "f1550")]
        f0: f64,
    },
    /// Add-drop ring (ports `in`, `through`, `add`, `drop`).
    RingAddDrop {
        length: f64,
        neff: f64,
        #[serde(default)]
        ng: Option<f64>,
        kappa2_in: f64,
        kappa2_drop: f64,
        #[serde(default)]
        loss_db_per_m: f64,
        #[serde(default = "f1550")]
        f0: f64,
    },
    /// All-pass ring from resonance data (as from `lightsim.resonance`):
    /// resonance `f_res`, loaded quality factor `q_loaded`, intrinsic
    /// quality factor `q_intrinsic` (or `escape` = Q_loaded / Q_external) and
    /// free spectral range `fsr`. Valid in the high-finesse limit.
    RingResonance {
        f_res: f64,
        q_loaded: f64,
        #[serde(default)]
        q_intrinsic: Option<f64>,
        #[serde(default)]
        escape: Option<f64>,
        fsr: f64,
    },
    /// Fixed N x N forward transfer matrix (rows: outputs), ports
    /// `in0.., out0..`; reciprocal S-matrix.
    Transfer {
        #[serde(with = "cmat")]
        matrix: Mat,
    },
    /// Fixed full S-matrix over named ports.
    SMatrix {
        ports: Vec<String>,
        #[serde(with = "cmat")]
        matrix: Mat,
    },
    /// Tabulated S-matrix over named ports at a list of frequencies (Hz),
    /// linearly interpolated (real and imaginary parts), clamped at the ends.
    Table {
        ports: Vec<String>,
        frequencies: Vec<f64>,
        #[serde(with = "cmats")]
        matrices: Vec<Mat>,
    },
}

fn half() -> f64 {
    0.5
}
fn f1550() -> f64 {
    C0 / 1.55e-6
}
fn minus_inf() -> f64 {
    f64::NEG_INFINITY
}

fn db_amp(db: f64) -> f64 {
    10f64.powf(-db.abs() / 20.0)
}

impl Model {
    /// Port names, in S-matrix order.
    pub fn ports(&self) -> Vec<String> {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        match self {
            Model::BeamSplitter { .. } | Model::Mzi { .. } | Model::Crossing { .. } => {
                s(&["in0", "in1", "out0", "out1"])
            }
            Model::PhaseShifter { .. }
            | Model::Waveguide { .. }
            | Model::Delay { .. }
            | Model::Loss { .. }
            | Model::RingAllPass { .. }
            | Model::RingResonance { .. } => s(&["in", "out"]),
            Model::RingAddDrop { .. } => s(&["in", "through", "add", "drop"]),
            Model::Transfer { matrix } => {
                let mut p = port_names("in", matrix.ncols());
                p.extend(port_names("out", matrix.nrows()));
                p
            }
            Model::SMatrix { ports, .. } | Model::Table { ports, .. } => ports.clone(),
        }
    }

    /// Default input ports (forward direction).
    pub fn inputs(&self) -> Vec<String> {
        let p = self.ports();
        match self {
            Model::RingAddDrop { .. } => vec!["in".into(), "add".into()],
            Model::SMatrix { .. } | Model::Table { .. } => {
                let ins: Vec<String> = p.iter().filter(|x| x.starts_with("in")).cloned().collect();
                if !ins.is_empty() {
                    ins
                } else {
                    p[..p.len() / 2].to_vec()
                }
            }
            _ => p.into_iter().filter(|x| x.starts_with("in")).collect(),
        }
    }

    /// Default output ports (forward direction).
    pub fn outputs(&self) -> Vec<String> {
        let p = self.ports();
        match self {
            Model::RingAddDrop { .. } => vec!["through".into(), "drop".into()],
            Model::SMatrix { .. } | Model::Table { .. } => {
                let outs: Vec<String> =
                    p.iter().filter(|x| x.starts_with("out")).cloned().collect();
                if !outs.is_empty() {
                    outs
                } else {
                    p[p.len() / 2..].to_vec()
                }
            }
            _ => p.into_iter().filter(|x| x.starts_with("out")).collect(),
        }
    }

    /// S-matrix at frequency `f` (Hz).
    pub fn s_matrix(&self, f: f64) -> Result<Mat> {
        Ok(match self {
            Model::BeamSplitter {
                cross,
                loss_db,
                dcross_df,
                f0,
            } => {
                let k2 = (cross + dcross_df * (f - f0)).clamp(0.0, 1.0);
                let a = db_amp(*loss_db);
                let t = (1.0 - k2).sqrt() * a;
                let k = k2.sqrt() * a;
                reciprocal_from_transfer(&Mat::from_row_slice(
                    2,
                    2,
                    &[c(t, 0.0), c(0.0, k), c(0.0, k), c(t, 0.0)],
                ))
            }
            Model::PhaseShifter { phase, loss_db } => two_port(ei(*phase) * db_amp(*loss_db)),
            Model::Waveguide {
                length,
                neff,
                ng,
                loss_db_per_m,
                f0,
            } => {
                let ng = ng.unwrap_or(*neff);
                let beta = 2.0 * PI * (f0 * neff + (f - f0) * ng) / C0;
                two_port(ei(beta * length) * db_amp(loss_db_per_m * length))
            }
            Model::Delay { tau, loss_db } => two_port(ei(2.0 * PI * f * tau) * db_amp(*loss_db)),
            Model::Loss {
                transmission,
                loss_db,
            } => {
                let t = match (transmission, loss_db) {
                    (Some(t), _) => t.clamp(0.0, 1.0).sqrt(),
                    (None, Some(db)) => db_amp(*db),
                    _ => 1.0,
                };
                two_port(c(t, 0.0))
            }
            Model::Mzi { theta, phi } => reciprocal_from_transfer(&clements_t(*theta, *phi)),
            Model::Crossing {
                loss_db,
                crosstalk_db,
            } => {
                let t = db_amp(*loss_db);
                let x = if crosstalk_db.is_finite() {
                    db_amp(*crosstalk_db)
                } else {
                    0.0
                };
                reciprocal_from_transfer(&Mat::from_row_slice(
                    2,
                    2,
                    &[c(t, 0.0), c(x, 0.0), c(x, 0.0), c(t, 0.0)],
                ))
            }
            Model::RingAllPass {
                length,
                neff,
                ng,
                kappa2,
                loss_db_per_m,
                f0,
            } => {
                let ng = ng.unwrap_or(*neff);
                let phi = 2.0 * PI * (f0 * neff + (f - f0) * ng) / C0 * length;
                let a = db_amp(loss_db_per_m * length);
                let r = (1.0 - kappa2).sqrt();
                let e = ei(phi) * a;
                two_port((c(r, 0.0) - e) / (ONE - e * r))
            }
            Model::RingAddDrop {
                length,
                neff,
                ng,
                kappa2_in,
                kappa2_drop,
                loss_db_per_m,
                f0,
            } => {
                let ng = ng.unwrap_or(*neff);
                let phi = 2.0 * PI * (f0 * neff + (f - f0) * ng) / C0 * length;
                let a = db_amp(loss_db_per_m * length);
                let (r1, r2) = ((1.0 - kappa2_in).sqrt(), (1.0 - kappa2_drop).sqrt());
                let (k1, k2) = (kappa2_in.sqrt(), kappa2_drop.sqrt());
                let e = ei(phi) * a;
                let den = ONE - e * (r1 * r2);
                let thr = (c(r1, 0.0) - e * r2) / den;
                let thr_add = (c(r2, 0.0) - e * r1) / den;
                let drop = -(ei(phi / 2.0) * a.sqrt()) * (k1 * k2) / den;
                // ports in, through, add, drop; forward: in->through, in->drop, add->drop (through), add->through (drop)
                let mut s = Mat::zeros(4, 4);
                s[(1, 0)] = thr;
                s[(0, 1)] = thr;
                s[(3, 0)] = drop;
                s[(0, 3)] = drop;
                s[(3, 2)] = thr_add;
                s[(2, 3)] = thr_add;
                s[(1, 2)] = drop;
                s[(2, 1)] = drop;
                s
            }
            Model::RingResonance {
                f_res,
                q_loaded,
                q_intrinsic,
                escape,
                fsr,
            } => {
                let (k2, a) = ring_from_resonance(*f_res, *q_loaded, *q_intrinsic, *escape, *fsr)?;
                let phi = 2.0 * PI * (f - f_res) / fsr; // round-trip phase relative to resonance (2 pi m)
                let r = (1.0 - k2).sqrt();
                let e = ei(phi) * a;
                two_port((c(r, 0.0) - e) / (ONE - e * r))
            }
            Model::Transfer { matrix } => reciprocal_from_transfer(matrix),
            Model::SMatrix { matrix, .. } => matrix.clone(),
            Model::Table {
                frequencies,
                matrices,
                ..
            } => interp_table(frequencies, matrices, f)?,
        })
    }
}

/// Power coupling and round-trip amplitude of an all-pass ring from its
/// resonance: `kappa^2 = 2 pi f / (FSR Q_e)`, `1 - a^2 = 2 pi f / (FSR Q_i)`
/// (high-finesse limit), with `1/Q_l = 1/Q_i + 1/Q_e`.
pub fn ring_from_resonance(
    f_res: f64,
    q_loaded: f64,
    q_intrinsic: Option<f64>,
    escape: Option<f64>,
    fsr: f64,
) -> Result<(f64, f64)> {
    let (qi, qe) = match (q_intrinsic, escape) {
        (Some(qi), _) => {
            let inv_qe = 1.0 / q_loaded - 1.0 / qi;
            if inv_qe <= 0.0 {
                return Err(Error::Invalid("q_intrinsic must exceed q_loaded".into()));
            }
            (qi, 1.0 / inv_qe)
        }
        (None, Some(eta)) => {
            if !(0.0..=1.0).contains(&eta) {
                return Err(Error::Invalid("escape efficiency must be in [0, 1]".into()));
            }
            let qe = q_loaded / eta;
            let qi = if eta < 1.0 {
                q_loaded / (1.0 - eta)
            } else {
                f64::INFINITY
            };
            (qi, qe)
        }
        _ => {
            return Err(Error::Invalid(
                "ring_resonance needs q_intrinsic or escape".into(),
            ));
        }
    };
    let k2 = (2.0 * PI * f_res / (fsr * qe)).min(1.0);
    let a = (1.0 - 2.0 * PI * f_res / (fsr * qi)).max(0.0).sqrt();
    Ok((k2, a))
}

fn two_port(t: C64) -> Mat {
    Mat::from_row_slice(2, 2, &[ZERO, t, t, ZERO])
}

/// Clements' 2x2 block `T(theta, phi)`.
pub fn clements_t(theta: f64, phi: f64) -> Mat {
    let (s, co) = theta.sin_cos();
    Mat::from_row_slice(2, 2, &[ei(phi) * co, c(-s, 0.0), ei(phi) * s, c(co, 0.0)])
}

fn interp_table(fr: &[f64], m: &[Mat], f: f64) -> Result<Mat> {
    if fr.is_empty() || fr.len() != m.len() {
        return Err(Error::Invalid(
            "table needs as many matrices as frequencies".into(),
        ));
    }
    if fr.len() == 1 || f <= fr[0] {
        return Ok(m[0].clone());
    }
    let last = fr.len() - 1;
    if f >= fr[last] {
        return Ok(m[last].clone());
    }
    // frequencies may be ascending or descending (wavelength grids)
    let asc = fr[last] > fr[0];
    let k = (0..last).find(|&k| {
        if asc {
            f >= fr[k] && f <= fr[k + 1]
        } else {
            f <= fr[k] && f >= fr[k + 1]
        }
    });
    let k = match k {
        Some(k) => k,
        None => {
            // outside a descending grid
            let j = if (f - fr[0]).abs() < (f - fr[last]).abs() {
                0
            } else {
                last
            };
            return Ok(m[j].clone());
        }
    };
    let w = (f - fr[k]) / (fr[k + 1] - fr[k]);
    Ok(&m[k] * c(1.0 - w, 0.0) + &m[k + 1] * c(w, 0.0))
}

/// A named component instance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Component {
    #[serde(flatten)]
    pub model: Model,
    /// Input ports for forward use (defaults from the model).
    #[serde(default)]
    pub inputs: Option<Vec<String>>,
    /// Output ports for forward use (defaults from the model).
    #[serde(default)]
    pub outputs: Option<Vec<String>>,
}

impl From<Model> for Component {
    fn from(model: Model) -> Self {
        Component {
            model,
            inputs: None,
            outputs: None,
        }
    }
}

impl Component {
    /// Input port names.
    pub fn inputs(&self) -> Vec<String> {
        self.inputs.clone().unwrap_or_else(|| self.model.inputs())
    }
    /// Output port names.
    pub fn outputs(&self) -> Vec<String> {
        self.outputs.clone().unwrap_or_else(|| self.model.outputs())
    }
    /// Forward transfer `S[outputs, inputs]` at `f`.
    pub fn transfer(&self, f: f64) -> Result<Mat> {
        let s = self.model.s_matrix(f)?;
        let ports = self.model.ports();
        let idx = |names: &[String]| -> Result<Vec<usize>> {
            names
                .iter()
                .map(|n| {
                    ports.iter().position(|p| p == n).ok_or_else(|| {
                        Error::Invalid(format!("unknown port {n}; ports are {ports:?}"))
                    })
                })
                .collect()
        };
        Ok(submatrix(&s, &idx(&self.outputs())?, &idx(&self.inputs())?))
    }
}

/// Element of a [`ModeCircuit`]: a component or a nested circuit acting on
/// the listed modes (in input order).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placed {
    pub modes: Vec<usize>,
    #[serde(flatten)]
    pub element: Element,
}

/// What a [`Placed`] element holds.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Element {
    /// A nested circuit.
    Circuit { circuit: Box<Circuit> },
    /// A component.
    Component(Component),
}

/// Components placed one after another on numbered modes (forward
/// transfer only; a component's reflections are dropped).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModeCircuit {
    pub modes: usize,
    pub elements: Vec<Placed>,
}

impl ModeCircuit {
    /// Empty circuit on `n` modes.
    pub fn new(n: usize) -> ModeCircuit {
        ModeCircuit {
            modes: n,
            elements: vec![],
        }
    }
    /// Append a component on `modes`.
    pub fn add(&mut self, modes: &[usize], c: impl Into<Component>) -> &mut Self {
        self.elements.push(Placed {
            modes: modes.to_vec(),
            element: Element::Component(c.into()),
        });
        self
    }
    /// Append a nested circuit on `modes`.
    pub fn add_circuit(&mut self, modes: &[usize], c: Circuit) -> &mut Self {
        self.elements.push(Placed {
            modes: modes.to_vec(),
            element: Element::Circuit {
                circuit: Box::new(c),
            },
        });
        self
    }
    /// Beam splitter with power cross-coupling `cross` on modes `(i, j)`.
    pub fn bs(&mut self, i: usize, j: usize, cross: f64) -> &mut Self {
        self.add(
            &[i, j],
            Model::BeamSplitter {
                cross,
                loss_db: 0.0,
                dcross_df: 0.0,
                f0: 0.0,
            },
        )
    }
    /// Phase shifter on mode `i`.
    pub fn ps(&mut self, i: usize, phase: f64) -> &mut Self {
        self.add(
            &[i],
            Model::PhaseShifter {
                phase,
                loss_db: 0.0,
            },
        )
    }
    /// Power transmission `eta` on mode `i`.
    pub fn loss(&mut self, i: usize, eta: f64) -> &mut Self {
        self.add(
            &[i],
            Model::Loss {
                transmission: Some(eta),
                loss_db: None,
            },
        )
    }
    /// Arbitrary transfer matrix on `modes`.
    pub fn matrix(&mut self, modes: &[usize], m: Mat) -> &mut Self {
        self.add(modes, Model::Transfer { matrix: m })
    }

    /// Transfer matrix at `f`.
    pub fn transfer(&self, f: f64) -> Result<Mat> {
        let n = self.modes;
        let mut t = eye(n);
        for p in &self.elements {
            let block = match &p.element {
                Element::Component(c) => c.transfer(f)?,
                Element::Circuit { circuit } => circuit.transfer(f)?,
            };
            if block.nrows() != p.modes.len() || block.ncols() != p.modes.len() {
                return Err(Error::Invalid(format!(
                    "element on modes {:?} has a {}x{} transfer matrix",
                    p.modes,
                    block.nrows(),
                    block.ncols()
                )));
            }
            if let Some(&m) = p.modes.iter().find(|&&m| m >= n) {
                return Err(Error::Invalid(format!(
                    "mode {m} out of range (circuit has {n} modes)"
                )));
            }
            let mut e = eye(n);
            for (a, &ma) in p.modes.iter().enumerate() {
                for (b, &mb) in p.modes.iter().enumerate() {
                    e[(ma, mb)] = block[(a, b)];
                }
            }
            t = e * t;
        }
        Ok(t)
    }
}

/// Port-level netlist: instances, connections between their ports, and the
/// external ports. Connections are solved exactly per frequency:
/// with internal waves `a_i = G b_i`, `b = S a`,
/// `S_ext = S_ee + S_ei G (1 - S_ii G)^-1 S_ie`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Netlist {
    pub instances: HashMap<String, Component>,
    /// Pairs `"inst.port"` connected together.
    pub connections: Vec<(String, String)>,
    /// External port name -> `"inst.port"`.
    pub ports: Vec<(String, String)>,
    /// External ports that are inputs (mode order).
    pub inputs: Vec<String>,
    /// External ports that are outputs (mode order).
    pub outputs: Vec<String>,
}

impl Netlist {
    /// Full S-matrix over the external ports (in `ports` order) at `f`.
    pub fn s_matrix(&self, f: f64) -> Result<Mat> {
        // global port list
        let mut names: Vec<String> = self.instances.keys().cloned().collect();
        names.sort();
        let mut gidx: HashMap<String, usize> = HashMap::new();
        let mut blocks = Vec::new();
        let mut total = 0;
        for n in &names {
            let comp = &self.instances[n];
            let s = comp.model.s_matrix(f)?;
            for (k, p) in comp.model.ports().iter().enumerate() {
                gidx.insert(format!("{n}.{p}"), total + k);
            }
            total += s.nrows();
            blocks.push(s);
        }
        let mut sg = Mat::zeros(total, total);
        let mut off = 0;
        for b in &blocks {
            sg.view_mut((off, off), (b.nrows(), b.ncols())).copy_from(b);
            off += b.nrows();
        }
        let look = |k: &str| {
            gidx.get(k)
                .copied()
                .ok_or_else(|| Error::Invalid(format!("unknown instance port {k}")))
        };
        let ext: Vec<usize> = self
            .ports
            .iter()
            .map(|(_, k)| look(k))
            .collect::<Result<_>>()?;
        let mut internal = Vec::new();
        let mut partner: HashMap<usize, usize> = HashMap::new();
        for (a, b) in &self.connections {
            let (ia, ib) = (look(a)?, look(b)?);
            partner.insert(ia, ib);
            partner.insert(ib, ia);
            internal.push(ia);
            internal.push(ib);
        }
        let ni = internal.len();
        let pos: HashMap<usize, usize> =
            internal.iter().enumerate().map(|(k, &g)| (g, k)).collect();
        let mut g = Mat::zeros(ni, ni);
        for (k, &gi) in internal.iter().enumerate() {
            g[(k, pos[&partner[&gi]])] = ONE;
        }
        let s_ee = submatrix(&sg, &ext, &ext);
        if ni == 0 {
            return Ok(s_ee);
        }
        let s_ei = submatrix(&sg, &ext, &internal);
        let s_ie = submatrix(&sg, &internal, &ext);
        let s_ii = submatrix(&sg, &internal, &internal);
        let lhs = eye(ni) - &s_ii * &g;
        let x = lhs.lu().solve(&s_ie).ok_or_else(|| {
            Error::Numerical("netlist: singular connection system (lossless resonance?)".into())
        })?;
        Ok(s_ee + s_ei * g * x)
    }

    /// Forward transfer `S[outputs, inputs]` at `f`.
    pub fn transfer(&self, f: f64) -> Result<Mat> {
        let s = self.s_matrix(f)?;
        let idx = |names: &[String]| -> Result<Vec<usize>> {
            names
                .iter()
                .map(|n| {
                    self.ports
                        .iter()
                        .position(|(p, _)| p == n)
                        .ok_or_else(|| Error::Invalid(format!("unknown external port {n}")))
                })
                .collect()
        };
        Ok(submatrix(&s, &idx(&self.outputs)?, &idx(&self.inputs)?))
    }
}

/// A circuit: modes, netlist, or fixed matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Circuit {
    /// Sequential mode circuit.
    Modes(ModeCircuit),
    /// Port-level netlist.
    Netlist(Netlist),
    /// Fixed transfer matrix (frequency independent).
    Matrix {
        #[serde(with = "cmat")]
        matrix: Mat,
    },
    /// One component used forward.
    Component(Component),
}

impl Circuit {
    /// Transfer matrix `T(f)` (outputs x inputs).
    pub fn transfer(&self, f: f64) -> Result<Mat> {
        match self {
            Circuit::Modes(m) => m.transfer(f),
            Circuit::Netlist(n) => n.transfer(f),
            Circuit::Matrix { matrix } => Ok(matrix.clone()),
            Circuit::Component(c) => c.transfer(f),
        }
    }
    /// Number of input modes.
    pub fn n_inputs(&self) -> usize {
        match self {
            Circuit::Modes(m) => m.modes,
            Circuit::Netlist(n) => n.inputs.len(),
            Circuit::Matrix { matrix } => matrix.ncols(),
            Circuit::Component(c) => c.inputs().len(),
        }
    }
}

impl From<Mat> for Circuit {
    fn from(matrix: Mat) -> Self {
        Circuit::Matrix { matrix }
    }
}

impl From<ModeCircuit> for Circuit {
    fn from(m: ModeCircuit) -> Self {
        Circuit::Modes(m)
    }
}

// ---------------------------------------------------------------------------
// Clements decomposition
// ---------------------------------------------------------------------------

/// One MZI of a Clements mesh: `T(theta, phi)` on modes `(m, m+1)`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MeshMzi {
    pub mode: usize,
    pub theta: f64,
    pub phi: f64,
}

/// Clements decomposition `U = D T_K ... T_1` (Clements et al., Optica 3,
/// 1460 (2016)): the MZIs in the order light meets them and the output
/// phases `D`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Clements {
    pub n: usize,
    pub mzis: Vec<MeshMzi>,
    pub output_phases: Vec<f64>,
}

fn embed2(n: usize, m: usize, b: &Mat) -> Mat {
    let mut e = eye(n);
    e[(m, m)] = b[(0, 0)];
    e[(m, m + 1)] = b[(0, 1)];
    e[(m + 1, m)] = b[(1, 0)];
    e[(m + 1, m + 1)] = b[(1, 1)];
    e
}

/// Decompose a unitary into a rectangular Clements mesh.
pub fn clements(u: &Mat) -> Result<Clements> {
    let n = u.nrows();
    if !crate::linalg::is_unitary(u, 1e-8) {
        return Err(Error::Invalid("clements: matrix is not unitary".into()));
    }
    let mut v = u.clone();
    let mut right: Vec<(usize, f64, f64)> = vec![]; // nulled by V T^-1 (applied on the right)
    let mut left: Vec<(usize, f64, f64)> = vec![]; // nulled by T V
    for (k, i) in (0..n.saturating_sub(1)).rev().enumerate() {
        if k % 2 == 0 {
            for j in (0..n - 1 - i).rev() {
                // null V[i+j+1, j] with T^-1 on columns (j, j+1)
                let (m, col) = (i + j + 1, j);
                let (th, ph) = if v[(m, col)].norm() < 1e-300 {
                    (0.0, 0.0)
                } else {
                    let r = v[(m, col)] / v[(m, col + 1)];
                    (r.norm().atan(), r.arg())
                };
                right.push((col, th, ph));
                v = &v * embed2(n, col, &clements_t(th, ph).adjoint());
            }
        } else {
            for j in 0..n - 1 - i {
                let (row, col) = (i + j + 1, j);
                let (th, ph) = if v[(row, col)].norm() < 1e-300 {
                    (0.0, 0.0)
                } else {
                    let r = -v[(row, col)] / v[(row - 1, col)];
                    (r.norm().atan(), r.arg())
                };
                left.push((row - 1, th, ph));
                v = embed2(n, row - 1, &clements_t(th, ph)) * &v;
            }
        }
    }
    // V = D now. U = T_l1^-1 ... T_lk^-1 D T_rm ... T_r1; push the left
    // inverses through D: T^-1 D = D' T'.
    let mut diag: Vec<C64> = (0..n).map(|i| v[(i, i)]).collect();
    let mut after: Vec<(usize, f64, f64)> = vec![];
    for &(m, th, ph) in left.iter().rev() {
        let (alpha, beta) = (diag[m].arg(), diag[m + 1].arg());
        let new_phi = (alpha - beta + PI).rem_euclid(2.0 * PI);
        let new_alpha = beta - ph + PI;
        diag[m] = ei(new_alpha);
        diag[m + 1] = ei(beta);
        after.push((m, th, new_phi));
    }
    // light meets the right-nulled MZIs first (T_r1 is rightmost)
    let mut mzis: Vec<MeshMzi> = right
        .iter()
        .map(|&(m, theta, phi)| MeshMzi {
            mode: m,
            theta,
            phi,
        })
        .collect();
    mzis.extend(after.iter().map(|&(m, theta, phi)| MeshMzi {
        mode: m,
        theta,
        phi,
    }));
    let out = Clements {
        n,
        mzis,
        output_phases: diag.iter().map(|z| z.arg()).collect(),
    };
    // check and fix the ordering convention by reconstruction
    let rec = out.unitary();
    if crate::linalg::dist(&rec, u) > 1e-7 * (n as f64) {
        return Err(Error::Numerical(format!(
            "clements: reconstruction error {:.2e}",
            crate::linalg::dist(&rec, u)
        )));
    }
    Ok(out)
}

impl Clements {
    /// Rebuild the unitary from the mesh.
    pub fn unitary(&self) -> Mat {
        let n = self.n;
        let mut t = eye(n);
        for z in &self.mzis {
            t = embed2(n, z.mode, &clements_t(z.theta, z.phi)) * t;
        }
        let mut d = Mat::zeros(n, n);
        for i in 0..n {
            d[(i, i)] = ei(self.output_phases[i]);
        }
        d * t
    }

    /// The mesh as a [`ModeCircuit`] of real MZIs: each `T(theta, phi)` is
    /// built from two copies of `coupler` (a 2x2 component, e.g. a simulated
    /// directional coupler) and phase shifters, so that ideal 50:50 couplers
    /// reproduce `U` exactly and imperfect ones show their effect.
    pub fn to_circuit(&self, coupler: &Component) -> ModeCircuit {
        let mut c = ModeCircuit::new(self.n);
        for z in &self.mzis {
            let (m, n) = (z.mode, z.mode + 1);
            let alpha = PI - 2.0 * z.theta;
            c.ps(m, z.phi).ps(n, PI);
            c.add(&[m, n], coupler.clone());
            c.ps(m, alpha);
            c.add(&[m, n], coupler.clone());
            let corr = -(PI / 2.0 + alpha / 2.0);
            c.ps(m, corr).ps(n, corr);
        }
        for i in 0..self.n {
            c.ps(i, self.output_phases[i]);
        }
        c
    }
}

// ---------------------------------------------------------------------------
// files
// ---------------------------------------------------------------------------

/// Read a tabulated S-matrix component from a file: Touchstone (`.sNp`) or
/// JSON (lightsim / gdsfactory naming `"o2@0,o1@0"` with `"wavelengths"` in m
/// or `"frequencies"` in Hz, values as `{"re": [...], "im": [...]}` or
/// `[re, im]` pairs; or `{"ports", "frequencies", "matrices"}`).
pub fn read_sparameters(path: &str) -> Result<Model> {
    let text = std::fs::read_to_string(path)?;
    let lower = path.to_lowercase();
    if lower.ends_with(".json") {
        let v: serde_json::Value = serde_json::from_str(&text)?;
        sparams_from_json(&v)
    } else if lower
        .rsplit('.')
        .next()
        .map(|e| e.starts_with('s') && e.ends_with('p'))
        .unwrap_or(false)
    {
        touchstone(&text, &lower)
    } else {
        Err(Error::Invalid(format!(
            "unknown S-parameter file type: {path}"
        )))
    }
}

fn cvals(v: &serde_json::Value) -> Result<Vec<C64>> {
    if let (Some(re), Some(im)) = (v.get("re"), v.get("im")) {
        let re: Vec<f64> = serde_json::from_value(re.clone())?;
        let im: Vec<f64> = serde_json::from_value(im.clone())?;
        return Ok(re.iter().zip(&im).map(|(a, b)| c(*a, *b)).collect());
    }
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .map(|x| match x {
                serde_json::Value::Array(p) if p.len() == 2 => Ok(c(
                    p[0].as_f64().unwrap_or(0.0),
                    p[1].as_f64().unwrap_or(0.0),
                )),
                serde_json::Value::Number(n) => Ok(c(n.as_f64().unwrap_or(0.0), 0.0)),
                _ => Err(Error::Invalid(
                    "complex values must be [re, im] pairs or numbers".into(),
                )),
            })
            .collect();
    }
    Err(Error::Invalid("unrecognised complex array".into()))
}

/// Build a [`Model::Table`] from parsed JSON (see [`read_sparameters`]).
pub fn sparams_from_json(v: &serde_json::Value) -> Result<Model> {
    if v.get("matrices").is_some() {
        return Ok(serde_json::from_value::<Component>(serde_json::json!({"model": "table", "ports": v["ports"], "frequencies": v["frequencies"], "matrices": v["matrices"]}))?.model);
    }
    let freqs: Vec<f64> = if let Some(f) = v.get("frequencies") {
        serde_json::from_value(f.clone())?
    } else if let Some(w) = v.get("wavelengths") {
        let w: Vec<f64> = serde_json::from_value(w.clone())?;
        w.iter().map(|l| C0 / l).collect()
    } else {
        return Err(Error::Invalid(
            "S-parameter JSON needs frequencies or wavelengths".into(),
        ));
    };
    let obj = v
        .as_object()
        .ok_or_else(|| Error::Invalid("S-parameter JSON must be an object".into()))?;
    let mut ports: Vec<String> = vec![];
    let mut entries = vec![];
    for (k, val) in obj {
        if let Some((a, b)) = k.split_once(',') {
            let pa = a.split('@').next().unwrap().to_string();
            let pb = b.split('@').next().unwrap().to_string();
            for p in [&pa, &pb] {
                if !ports.contains(p) {
                    ports.push(p.clone());
                }
            }
            entries.push((pa, pb, cvals(val)?));
        }
    }
    ports.sort();
    let np = ports.len();
    let mut mats = vec![Mat::zeros(np, np); freqs.len()];
    for (pa, pb, vals) in entries {
        let (i, j) = (
            ports.iter().position(|p| *p == pa).unwrap(),
            ports.iter().position(|p| *p == pb).unwrap(),
        );
        if vals.len() != freqs.len() {
            return Err(Error::Invalid(format!(
                "entry {pa},{pb} has {} values for {} frequencies",
                vals.len(),
                freqs.len()
            )));
        }
        for (k, z) in vals.iter().enumerate() {
            mats[k][(i, j)] = *z;
        }
    }
    Ok(Model::Table {
        ports,
        frequencies: freqs,
        matrices: mats,
    })
}

fn touchstone(text: &str, lower: &str) -> Result<Model> {
    let ext = lower.rsplit('.').next().unwrap();
    let np: usize = ext[1..ext.len() - 1]
        .parse()
        .map_err(|_| Error::Invalid(format!("bad Touchstone extension .{ext}")))?;
    let (mut unit, mut fmt) = (1e9, "ma".to_string());
    let mut nums: Vec<f64> = vec![];
    for line in text.lines() {
        let line = line.split('!').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            for tok in line[1..].split_whitespace() {
                match tok.to_lowercase().as_str() {
                    "hz" => unit = 1.0,
                    "khz" => unit = 1e3,
                    "mhz" => unit = 1e6,
                    "ghz" => unit = 1e9,
                    "thz" => unit = 1e12,
                    "ri" => fmt = "ri".into(),
                    "ma" => fmt = "ma".into(),
                    "db" => fmt = "db".into(),
                    _ => {}
                }
            }
            continue;
        }
        for tok in line.split_whitespace() {
            nums.push(
                tok.parse()
                    .map_err(|_| Error::Invalid(format!("bad number {tok} in Touchstone file")))?,
            );
        }
    }
    let per = 1 + 2 * np * np;
    if !nums.len().is_multiple_of(per) {
        return Err(Error::Invalid(
            "Touchstone data length does not match the port count".into(),
        ));
    }
    let mut freqs = vec![];
    let mut mats = vec![];
    for rec in nums.chunks(per) {
        freqs.push(rec[0] * unit);
        let mut m = Mat::zeros(np, np);
        for k in 0..np * np {
            let (a, b) = (rec[1 + 2 * k], rec[2 + 2 * k]);
            let z = match fmt.as_str() {
                "ri" => c(a, b),
                "db" => C64::from_polar(10f64.powf(a / 20.0), b.to_radians()),
                _ => C64::from_polar(a, b.to_radians()),
            };
            // Touchstone v1 order: row-major, except 2-ports (S11 S21 S12 S22)
            let (i, j) = if np == 2 {
                (k % 2, k / 2)
            } else {
                (k / np, k % np)
            };
            m[(i, j)] = z;
        }
        mats.push(m);
    }
    Ok(Model::Table {
        ports: (1..=np).map(|i| format!("p{i}")).collect(),
        frequencies: freqs,
        matrices: mats,
    })
}

// ---------------------------------------------------------------------------
// serde helpers: complex matrices as {"re": [[..]], "im": [[..]]}
// ---------------------------------------------------------------------------

/// Serde of a complex matrix as `{"re": rows, "im": rows}`.
pub mod cmat {
    use super::*;
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Raw {
        re: Vec<Vec<f64>>,
        #[serde(default)]
        im: Option<Vec<Vec<f64>>>,
    }

    pub fn to_raw(m: &Mat) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let re = (0..m.nrows())
            .map(|i| (0..m.ncols()).map(|j| m[(i, j)].re).collect())
            .collect();
        let im = (0..m.nrows())
            .map(|i| (0..m.ncols()).map(|j| m[(i, j)].im).collect())
            .collect();
        (re, im)
    }

    pub fn from_raw(re: &[Vec<f64>], im: Option<&[Vec<f64>]>) -> std::result::Result<Mat, String> {
        let r = re.len();
        let cc = re.first().map(|x| x.len()).unwrap_or(0);
        let mut m = Mat::zeros(r, cc);
        for i in 0..r {
            if re[i].len() != cc {
                return Err("ragged matrix".into());
            }
            for j in 0..cc {
                let iv = im.map(|v| v[i][j]).unwrap_or(0.0);
                m[(i, j)] = C64::new(re[i][j], iv);
            }
        }
        Ok(m)
    }

    pub fn serialize<S: Serializer>(m: &Mat, s: S) -> std::result::Result<S::Ok, S::Error> {
        let (re, im) = to_raw(m);
        Raw { re, im: Some(im) }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Mat, D::Error> {
        let r = Raw::deserialize(d)?;
        from_raw(&r.re, r.im.as_deref()).map_err(serde::de::Error::custom)
    }
}

/// Serde of a list of complex matrices.
pub mod cmats {
    use super::*;
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Raw {
        re: Vec<Vec<Vec<f64>>>,
        #[serde(default)]
        im: Option<Vec<Vec<Vec<f64>>>>,
    }

    pub fn serialize<S: Serializer>(m: &[Mat], s: S) -> std::result::Result<S::Ok, S::Error> {
        let mut re = vec![];
        let mut im = vec![];
        for x in m {
            let (a, b) = cmat::to_raw(x);
            re.push(a);
            im.push(b);
        }
        Raw { re, im: Some(im) }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<Mat>, D::Error> {
        let r = Raw::deserialize(d)?;
        (0..r.re.len())
            .map(|k| {
                cmat::from_raw(&r.re[k], r.im.as_ref().map(|v| v[k].as_slice()))
                    .map_err(serde::de::Error::custom)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{Rng, haar_unitary, is_unitary};

    #[test]
    fn clements_roundtrip() {
        let mut rng = Rng::new(9);
        for n in [2, 3, 4, 5, 8] {
            let u = haar_unitary(n, &mut rng);
            let d = clements(&u).unwrap();
            assert_eq!(d.mzis.len(), n * (n - 1) / 2);
            assert!(crate::linalg::dist(&d.unitary(), &u) < 1e-9);
            let bs = Component::from(Model::BeamSplitter {
                cross: 0.5,
                loss_db: 0.0,
                dcross_df: 0.0,
                f0: 0.0,
            });
            let t = d.to_circuit(&bs).transfer(1.9e14).unwrap();
            assert!(crate::linalg::dist(&t, &u) < 1e-9, "physical mesh n={n}");
        }
    }

    #[test]
    fn netlist_mzi_equals_modes() {
        // two couplers with a phase shifter between them, as a netlist
        let bs = Component::from(Model::BeamSplitter {
            cross: 0.5,
            loss_db: 0.0,
            dcross_df: 0.0,
            f0: 0.0,
        });
        let ps = Component::from(Model::PhaseShifter {
            phase: 0.7,
            loss_db: 0.0,
        });
        let mut inst = HashMap::new();
        inst.insert("a".to_string(), bs.clone());
        inst.insert("p".to_string(), ps);
        inst.insert("b".to_string(), bs.clone());
        let nl = Netlist {
            instances: inst,
            connections: vec![
                ("a.out0".into(), "p.in".into()),
                ("p.out".into(), "b.in0".into()),
                ("a.out1".into(), "b.in1".into()),
            ],
            ports: vec![
                ("i0".into(), "a.in0".into()),
                ("i1".into(), "a.in1".into()),
                ("o0".into(), "b.out0".into()),
                ("o1".into(), "b.out1".into()),
            ],
            inputs: vec!["i0".into(), "i1".into()],
            outputs: vec!["o0".into(), "o1".into()],
        };
        let t1 = nl.transfer(1.9e14).unwrap();
        let mut mc = ModeCircuit::new(2);
        mc.bs(0, 1, 0.5).ps(0, 0.7).bs(0, 1, 0.5);
        let t2 = mc.transfer(1.9e14).unwrap();
        assert!(crate::linalg::dist(&t1, &t2) < 1e-12);
        assert!(is_unitary(&t1, 1e-12));
    }

    #[test]
    fn ring_netlist_matches_analytic() {
        // all-pass ring as a coupler with its out1 looped back to in1 through a waveguide
        let f0 = C0 / 1.55e-6;
        let (len, neff, ng, kap2, loss) = (100e-6, 2.4, 4.2, 0.1, 200.0);
        let ring = Model::RingAllPass {
            length: len,
            neff,
            ng: Some(ng),
            kappa2: kap2,
            loss_db_per_m: loss,
            f0,
        };
        let k = kap2.sqrt();
        let t = (1.0 - kap2).sqrt();
        // coupler with transfer [[t, -k? ]]: use the matrix that matches the analytic convention
        let cpl = Component::from(Model::Transfer {
            matrix: Mat::from_row_slice(2, 2, &[c(t, 0.0), c(0.0, k), c(0.0, k), c(t, 0.0)]),
        });
        let wg = Component::from(Model::Waveguide {
            length: len,
            neff,
            ng: Some(ng),
            loss_db_per_m: loss,
            f0,
        });
        let mut inst = HashMap::new();
        inst.insert("c".to_string(), cpl);
        inst.insert("w".to_string(), wg);
        let nl = Netlist {
            instances: inst,
            connections: vec![
                ("c.out1".into(), "w.in".into()),
                ("w.out".into(), "c.in1".into()),
            ],
            ports: vec![("i".into(), "c.in0".into()), ("o".into(), "c.out0".into())],
            inputs: vec!["i".into()],
            outputs: vec!["o".into()],
        };
        for df in [-3e9, -1e9, 0.0, 0.5e9, 2e9] {
            let f = f0 + df;
            let a = nl.transfer(f).unwrap()[(0, 0)];
            let b = Component::from(ring.clone()).transfer(f).unwrap()[(0, 0)];
            // power transmission is convention independent
            assert!(
                (a.norm_sqr() - b.norm_sqr()).abs() < 1e-9,
                "df={df}: {} vs {}",
                a.norm_sqr(),
                b.norm_sqr()
            );
        }
    }
}
