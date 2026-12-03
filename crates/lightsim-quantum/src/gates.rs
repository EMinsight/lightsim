//! Encodings, linear-optical gates and their characterisation.
//!
//! A gate is a circuit (transfer matrix, lossy allowed), a logical basis of
//! input occupations and of output occupations (dual-rail qubits are one
//! choice, Fock-state qudits another), fixed ancilla photons, and one or
//! more herald patterns, each with a correction (feed-forward) unitary on
//! the logical output. [`characterise`] computes the Choi matrix of the
//! heralded map exactly from transition amplitudes (loss modes and
//! unmeasured modes traced out, herald detectors as POVMs), and from it the
//! success probability, the process fidelity with a target, the Pauli
//! transfer matrix and the output state of any logical input.
//!
//! Built-ins ([`library`]): post-selected CNOT (Ralph et al. 2002, success
//! 1/9), the KLM nonlinear sign gate (success 1/4), type-I and type-II fusion
//! and the standard dual-rail Bell-state measurement (success 1/2), and GHZ
//! growth by fusing Bell pairs.

use crate::detectors::Detector;
use crate::fock::{Config, Ket};
use crate::linalg::{dilate, is_unitary};
use crate::{C64, Error, Mat, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// A herald pattern and the correction applied when it occurs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Herald {
    /// Required outcome on each herald mode (same order as `Gate::herald_modes`).
    pub outcome: Vec<usize>,
    /// Logical correction unitary (identity if `None`).
    #[serde(default, with = "opt_cmat")]
    pub correction: Option<Mat>,
}

/// A heralded linear-optical gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gate {
    pub name: String,
    #[serde(with = "crate::circuit::cmat")]
    pub transfer: Mat,
    /// Input modes carrying the logical state.
    pub logical_in_modes: Vec<usize>,
    /// Logical input basis: occupations of `logical_in_modes`.
    pub logical_in: Vec<Config>,
    /// Output modes carrying the logical state.
    pub logical_out_modes: Vec<usize>,
    /// Logical output basis: occupations of `logical_out_modes`.
    pub logical_out: Vec<Config>,
    /// Ancilla photons: (mode, number).
    pub ancillas: Vec<(usize, usize)>,
    /// Herald (detected) output modes.
    pub herald_modes: Vec<usize>,
    /// Accepted herald patterns.
    pub heralds: Vec<Herald>,
    /// Herald detectors (ideal PNR if empty, else one per herald mode).
    #[serde(default)]
    pub detectors: Vec<Detector>,
    /// Target logical operation, `logical_out.len() x logical_in.len()`.
    #[serde(default, with = "opt_cmat")]
    pub target: Option<Mat>,
}

/// Characterisation of a gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateReport {
    pub name: String,
    /// Success probability averaged over the logical input basis (= over
    /// Haar-random inputs for a gate whose success does not depend on the input).
    pub success_probability: f64,
    /// Success probability of each logical basis input.
    pub success_per_input: Vec<f64>,
    /// Process fidelity `<Phi_U| J |Phi_U> / (tr(U^dag U) tr J)` with the target.
    pub process_fidelity: Option<f64>,
    /// Average gate fidelity `(d F_pro + 1) / (d + 1)` (for d_in == d_out).
    pub average_fidelity: Option<f64>,
    /// Choi matrix `J = sum (A (x) 1)|Omega><Omega|(A (x) 1)^dagger`, ordering
    /// `(out, in)`, unnormalised (trace = d x average success).
    #[serde(with = "crate::circuit::cmat")]
    pub choi: Mat,
    /// Pauli transfer matrix of the heralded map normalised by the average
    /// success probability (qubit gates with d_in == d_out == 2^n).
    pub ptm: Option<Vec<Vec<f64>>>,
}

/// Output configurations grouped by everything that is not the logical
/// output, and the herald weight of each group.
fn kraus_blocks(g: &Gate) -> Result<Vec<(f64, Mat)>> {
    let t = &g.transfer;
    let unitary = t.is_square() && is_unitary(t, 1e-10);
    let u = if unitary { t.clone() } else { dilate(t)? };
    let n_tot = u.nrows();
    let din = g.logical_in.len();
    let dout = g.logical_out.len();
    let out_index: HashMap<&Config, usize> = g
        .logical_out
        .iter()
        .enumerate()
        .map(|(i, c)| (c, i))
        .collect();
    // amplitude vectors per group key
    let mut groups: HashMap<(Config, usize), Mat> = HashMap::new();
    let mut group_weight: HashMap<(Config, usize), f64> = HashMap::new();
    for (i, lin) in g.logical_in.iter().enumerate() {
        let mut occ = vec![0usize; n_tot];
        for (k, &m) in g.logical_in_modes.iter().enumerate() {
            occ[m] += lin[k];
        }
        for &(m, k) in &g.ancillas {
            occ[m] += k;
        }
        let ket = crate::fock::evolve_ket(&u, &Ket::basis(&occ));
        for (c, a) in ket.terms {
            // logical output part
            let lo: Config = g.logical_out_modes.iter().map(|&m| c[m]).collect();
            let Some(&j) = out_index.get(&lo) else {
                continue;
            };
            let her: Config = g.herald_modes.iter().map(|&m| c[m]).collect();
            // which herald pattern(s) accept this outcome (with detector POVM weights)
            for (h, hp) in g.heralds.iter().enumerate() {
                let w: f64 = if g.detectors.is_empty() {
                    if her == hp.outcome { 1.0 } else { 0.0 }
                } else {
                    her.iter()
                        .zip(&hp.outcome)
                        .zip(&g.detectors)
                        .map(|((&n, &k), d)| d.p(k, n))
                        .product()
                };
                if w == 0.0 {
                    continue;
                }
                // key: herald pattern index + every non-logical mode (traced incoherently)
                let rest: Config = (0..n_tot)
                    .filter(|m| !g.logical_out_modes.contains(m))
                    .map(|m| c[m])
                    .collect();
                let key = (rest, h);
                groups
                    .entry(key.clone())
                    .or_insert_with(|| Mat::zeros(dout, din))[(j, i)] += a;
                group_weight.insert(key, w);
            }
        }
    }
    let mut out = vec![];
    for (key, mut a) in groups {
        let w = group_weight[&key];
        if let Some(c) = &g.heralds[key.1].correction {
            a = c * a;
        }
        out.push((w, a));
    }
    Ok(out)
}

/// Characterise a gate (see the module documentation).
pub fn characterise(g: &Gate) -> Result<GateReport> {
    let din = g.logical_in.len();
    let dout = g.logical_out.len();
    let blocks = kraus_blocks(g)?;
    let dim = dout * din;
    let mut choi = Mat::zeros(dim, dim);
    let mut succ = vec![0.0; din];
    for (w, a) in &blocks {
        let v: Vec<C64> = (0..dout)
            .flat_map(|j| (0..din).map(move |i| (j, i)))
            .map(|(j, i)| a[(j, i)])
            .collect();
        for p in 0..dim {
            if v[p] == ZERO {
                continue;
            }
            for q in 0..dim {
                choi[(p, q)] += v[p] * v[q].conj() * *w;
            }
        }
        for i in 0..din {
            succ[i] += w * (0..dout).map(|j| a[(j, i)].norm_sqr()).sum::<f64>();
        }
    }
    let tr = choi.trace().re;
    let avg = tr / din as f64;
    let (pf, af) = match &g.target {
        Some(u) => {
            if u.nrows() != dout || u.ncols() != din {
                return Err(Error::Invalid("target has the wrong shape".into()));
            }
            let v: Vec<C64> = (0..dout)
                .flat_map(|j| (0..din).map(move |i| (j, i)))
                .map(|(j, i)| u[(j, i)])
                .collect();
            let mut s = ZERO;
            for p in 0..dim {
                for q in 0..dim {
                    s += v[p].conj() * choi[(p, q)] * v[q];
                }
            }
            let norm_u: f64 = u.iter().map(|z| z.norm_sqr()).sum();
            let f = s.re / (norm_u * tr);
            (
                Some(f),
                if din == dout {
                    Some((din as f64 * f + 1.0) / (din as f64 + 1.0))
                } else {
                    None
                },
            )
        }
        None => (None, None),
    };
    let ptm = if din == dout && din.is_power_of_two() && din > 1 {
        Some(ptm_from_choi(&choi, din, avg))
    } else {
        None
    };
    Ok(GateReport {
        name: g.name.clone(),
        success_probability: avg,
        success_per_input: succ,
        process_fidelity: pf,
        average_fidelity: af,
        choi,
        ptm,
    })
}

/// Apply the heralded map to a logical input density matrix: (probability,
/// normalised logical output state).
pub fn apply(g: &Gate, rho_in: &Mat) -> Result<(f64, Mat)> {
    let blocks = kraus_blocks(g)?;
    let dout = g.logical_out.len();
    let mut out = Mat::zeros(dout, dout);
    for (w, a) in &blocks {
        out += a * rho_in * a.adjoint() * C64::new(*w, 0.0);
    }
    let p = out.trace().re;
    Ok((p, if p > 0.0 { out / C64::new(p, 0.0) } else { out }))
}

fn paulis(n: usize) -> Vec<Mat> {
    let i2 = Mat::identity(2, 2);
    let x = Mat::from_row_slice(2, 2, &[ZERO, ONE, ONE, ZERO]);
    let y = Mat::from_row_slice(2, 2, &[ZERO, C64::new(0.0, -1.0), C64::new(0.0, 1.0), ZERO]);
    let z = Mat::from_row_slice(2, 2, &[ONE, ZERO, ZERO, -ONE]);
    let single = [i2, x, y, z];
    let mut out = vec![Mat::identity(1, 1)];
    for _ in 0..n {
        let mut next = vec![];
        for p in &out {
            for s in &single {
                next.push(p.kronecker(s));
            }
        }
        out = next;
    }
    out
}

fn ptm_from_choi(choi: &Mat, d: usize, norm: f64) -> Vec<Vec<f64>> {
    let n = d.trailing_zeros() as usize;
    let ps = paulis(n);
    // E(rho) = tr_in[J (1 (x) rho^T)], J ordered (out, in)
    let apply = |rho: &Mat| -> Mat {
        let mut out = Mat::zeros(d, d);
        for j in 0..d {
            for jp in 0..d {
                let mut s = ZERO;
                for i in 0..d {
                    for ip in 0..d {
                        s += choi[(j * d + i, jp * d + ip)] * rho[(ip, i)];
                    }
                }
                out[(j, jp)] = s;
            }
        }
        out
    };
    ps.iter()
        .map(|pa| {
            ps.iter()
                .map(|pb| ((pa * apply(pb)).trace().re) / (d as f64 * norm.max(1e-300)))
                .collect()
        })
        .collect()
}

/// Dual-rail logical basis for `n` qubits: qubit `q` on modes `(2q, 2q+1)`
/// relative to the listed rail modes; bit 0 = photon in the first rail.
pub fn dual_rail_basis(n: usize) -> Vec<Config> {
    (0..1usize << n)
        .map(|b| {
            let mut c = vec![0usize; 2 * n];
            for q in 0..n {
                let bit = (b >> (n - 1 - q)) & 1;
                c[2 * q + bit] = 1;
            }
            c
        })
        .collect()
}

/// Dual-rail ket of a logical state given by amplitudes over `2^n` basis states.
pub fn dual_rail_ket(amps: &[C64]) -> Ket {
    let n = amps.len().trailing_zeros() as usize;
    let basis = dual_rail_basis(n);
    let mut k = Ket::new(2 * n);
    for (c, a) in basis.iter().zip(amps) {
        if *a != ZERO {
            k.add(c, *a);
        }
    }
    k
}

/// Built-in gates.
pub mod library {
    use super::*;
    use crate::circuit::ModeCircuit;

    fn r(x: f64) -> C64 {
        C64::new(x, 0.0)
    }

    /// Real 2x2 beam splitter `[[sqrt(e), sqrt(1-e)], [sqrt(1-e), -sqrt(e)]]`.
    pub fn bs_real(e: f64) -> Mat {
        Mat::from_row_slice(
            2,
            2,
            &[
                r(e.sqrt()),
                r((1.0 - e).sqrt()),
                r((1.0 - e).sqrt()),
                r(-e.sqrt()),
            ],
        )
    }

    /// Hadamard-type 50:50 splitter `[[1, 1], [1, -1]] / sqrt 2`.
    pub fn hadamard_bs() -> Mat {
        bs_real(0.5)
    }

    /// CNOT target matrix.
    pub fn cnot_matrix() -> Mat {
        let mut m = Mat::zeros(4, 4);
        m[(0, 0)] = ONE;
        m[(1, 1)] = ONE;
        m[(2, 3)] = ONE;
        m[(3, 2)] = ONE;
        m
    }

    /// Post-selected CNOT of Ralph, Langford, Bell, White (PRA 65, 062324
    /// (2002)): control on modes (0, 1), target on (2, 3), vacuum ancillas 4
    /// and 5; 1/3 beam splitters between the control's |1> rail and the
    /// target's |0> rail and on the other two rails; success 1/9 with
    /// post-selection on one photon per qubit.
    pub fn cnot_postselected(coupler_third: Option<Mat>, coupler_half: Option<Mat>) -> Gate {
        let third = coupler_third.unwrap_or_else(|| bs_real(1.0 / 3.0));
        let half = coupler_half.unwrap_or_else(hadamard_bs);
        let mut c = ModeCircuit::new(6);
        c.matrix(&[2, 3], half.clone());
        // control |1> rail (mode 1) meets target |0> rail (mode 2): reflectivity 1/3 with a sign on mode 1
        let mut m12 = third.clone();
        // ensure reflection amplitude on mode 1 is -1/sqrt(3): bs_real(1/3) has +sqrt(1/3) at (0,0)
        m12[(0, 0)] = -m12[(0, 0)];
        m12[(1, 1)] = -m12[(1, 1)];
        c.matrix(&[1, 2], m12);
        c.matrix(&[0, 4], third.clone());
        c.matrix(&[3, 5], third);
        c.matrix(&[2, 3], half);
        let t = c.transfer(0.0).expect("cnot circuit");
        Gate {
            name: "cnot_postselected".into(),
            transfer: t,
            logical_in_modes: vec![0, 1, 2, 3],
            logical_in: dual_rail_basis(2),
            logical_out_modes: vec![0, 1, 2, 3],
            logical_out: dual_rail_basis(2),
            ancillas: vec![],
            herald_modes: vec![4, 5],
            heralds: vec![Herald {
                outcome: vec![0, 0],
                correction: None,
            }],
            detectors: vec![],
            target: Some(cnot_matrix()),
        }
    }

    /// KLM nonlinear sign gate (Knill, Laflamme, Milburn, Nature 409, 46
    /// (2001)): signal mode 0, ancilla photon in mode 1, vacuum ancilla in
    /// mode 2; herald one photon in mode 1 and none in mode 2; acts as
    /// `a|0> + b|1> + c|2> -> a|0> + b|1> - c|2>` with success 1/4.
    pub fn nls() -> Gate {
        let s2 = 2f64.sqrt();
        let u = Mat::from_row_slice(
            3,
            3,
            &[
                r(1.0 - s2),
                r(2f64.powf(-0.25)),
                r((3.0 / s2 - 2.0).sqrt()),
                r(2f64.powf(-0.25)),
                r(0.5),
                r(0.5 - 1.0 / s2),
                r((3.0 / s2 - 2.0).sqrt()),
                r(0.5 - 1.0 / s2),
                r(s2 - 0.5),
            ],
        );
        let mut target = Mat::zeros(3, 3);
        target[(0, 0)] = ONE;
        target[(1, 1)] = ONE;
        target[(2, 2)] = -ONE;
        Gate {
            name: "nls".into(),
            transfer: u,
            logical_in_modes: vec![0],
            logical_in: vec![vec![0], vec![1], vec![2]],
            logical_out_modes: vec![0],
            logical_out: vec![vec![0], vec![1], vec![2]],
            ancillas: vec![(1, 1)],
            herald_modes: vec![1, 2],
            heralds: vec![Herald {
                outcome: vec![1, 0],
                correction: None,
            }],
            detectors: vec![],
            target: Some(target),
        }
    }

    /// Bell-state measurement / type-II fusion circuit on two dual-rail
    /// qubits (modes a0, a1, b0, b1): the a1 and b0 rails cross, then a 50:50
    /// coupler acts on (a0, b0) and on (a1, b1). `crossing` is the 2x2
    /// transfer of the crossing on (a1, b0) (ideal swap if `None`).
    pub fn bsm_circuit(coupler: Option<Mat>, crossing: Option<Mat>) -> Mat {
        let dc = coupler.unwrap_or_else(|| {
            Mat::from_row_slice(
                2,
                2,
                &[r(1.0), C64::new(0.0, 1.0), C64::new(0.0, 1.0), r(1.0)],
            ) / r(2f64.sqrt())
        });
        let sw = crossing.unwrap_or_else(|| Mat::from_row_slice(2, 2, &[ZERO, ONE, ONE, ZERO]));
        let mut c = ModeCircuit::new(4);
        c.matrix(&[1, 2], sw);
        c.matrix(&[0, 1], dc.clone());
        c.matrix(&[2, 3], dc);
        c.transfer(0.0).expect("bsm")
    }

    /// The four dual-rail Bell states as kets on (a0, a1, b0, b1):
    /// `phi+-`, `psi+-` with `|0> = photon in rail 0`.
    pub fn bell_states() -> Vec<(&'static str, Ket)> {
        let h = 1.0 / 2f64.sqrt();
        let mk = |a: [f64; 4]| dual_rail_ket(&a.iter().map(|&x| r(x * h)).collect::<Vec<_>>());
        vec![
            ("phi+", mk([1.0, 0.0, 0.0, 1.0])),
            ("phi-", mk([1.0, 0.0, 0.0, -1.0])),
            ("psi+", mk([0.0, 1.0, 1.0, 0.0])),
            ("psi-", mk([0.0, 1.0, -1.0, 0.0])),
        ]
    }

    /// Bell-state measurement statistics of a 4x4 (possibly lossy) circuit:
    /// detection patterns are attributed to Bell states using the ideal
    /// circuit; returns (success probability for a uniformly random Bell
    /// input, probability that a heralded outcome names the wrong state).
    pub fn bsm_statistics(t: &Mat, detectors: Option<&[Detector]>) -> Result<(f64, f64)> {
        let ideal = bsm_circuit(None, None);
        let bells = bell_states();
        let dist = |m: &Mat, k: &Ket| -> Result<Vec<(Config, f64)>> {
            let rho = crate::fock::evolve(m, &k.density())?;
            Ok(rho.probabilities())
        };
        // patterns that herald each Bell state ideally (unambiguous)
        let mut owner: HashMap<Config, usize> = HashMap::new();
        let mut seen: HashMap<Config, usize> = HashMap::new();
        for (b, (_, k)) in bells.iter().enumerate() {
            for (c, p) in dist(&ideal, k)? {
                if p > 1e-9 {
                    *seen.entry(c.clone()).or_insert(0) += 1;
                    owner.insert(c, b);
                }
            }
        }
        owner.retain(|c, _| seen[c] == 1);
        let (mut good, mut bad) = (0.0, 0.0);
        for (b, (_, k)) in bells.iter().enumerate() {
            for (c, p) in dist(t, k)? {
                // detector outcomes (threshold/PNR with efficiency) for this photon pattern
                let outcomes: Vec<(Config, f64)> = match detectors {
                    None => vec![(c.clone(), 1.0)],
                    Some(ds) => detector_outcomes(&c, ds),
                };
                for (o, w) in outcomes {
                    if let Some(&ob) = owner.get(&o) {
                        if ob == b {
                            good += p * w / 4.0;
                        } else {
                            bad += p * w / 4.0;
                        }
                    }
                }
            }
        }
        Ok((
            good,
            if good + bad > 0.0 {
                bad / (good + bad)
            } else {
                0.0
            },
        ))
    }

    fn detector_outcomes(c: &Config, ds: &[Detector]) -> Vec<(Config, f64)> {
        let mut out: Vec<(Config, f64)> = vec![(vec![], 1.0)];
        for (m, &n) in c.iter().enumerate() {
            let d = &ds[m.min(ds.len() - 1)];
            let kmax = d.max_outcome().unwrap_or(n + 3);
            let mut next = vec![];
            for (o, w) in &out {
                for k in 0..=kmax {
                    let p = d.p(k, n);
                    if p > 1e-15 {
                        let mut o2 = o.clone();
                        o2.push(k);
                        next.push((o2, w * p));
                    }
                }
            }
            out = next;
        }
        out
    }

    /// Type-I fusion (Browne and Rudolph, PRL 95, 010501 (2005)) in dual
    /// rail: qubits A (0, 1), B (2, 3); the |1> rail of A and the |0> rail of B
    /// meet on a 50:50 splitter and are detected; success (exactly one photon
    /// detected) projects onto `|00> -> |0>`, `|11> -> |1>` with the output
    /// qubit on (a0, b1), up to a Z correction that depends on which detector
    /// fired.
    pub fn fusion_type1() -> Gate {
        let mut c = ModeCircuit::new(4);
        c.matrix(&[1, 2], hadamard_bs());
        let t = c.transfer(0.0).unwrap();
        let mut target = Mat::zeros(2, 4);
        target[(0, 0)] = r(1.0 / 2f64.sqrt());
        target[(1, 3)] = r(1.0 / 2f64.sqrt());
        let z = Mat::from_row_slice(2, 2, &[ONE, ZERO, ZERO, -ONE]);
        Gate {
            name: "fusion_type1".into(),
            transfer: t,
            logical_in_modes: vec![0, 1, 2, 3],
            logical_in: dual_rail_basis(2),
            logical_out_modes: vec![0, 3],
            logical_out: vec![vec![1, 0], vec![0, 1]],
            ancillas: vec![],
            herald_modes: vec![1, 2],
            heralds: vec![
                Herald {
                    outcome: vec![1, 0],
                    correction: None,
                },
                Herald {
                    outcome: vec![0, 1],
                    correction: Some(z),
                },
            ],
            detectors: vec![],
            target: Some(target * r(2f64.sqrt())),
        }
    }

    /// Type-II fusion / Bell measurement as a gate with no logical output:
    /// success probability over the logical basis.
    pub fn fusion_type2(coupler: Option<Mat>, crossing: Option<Mat>) -> Gate {
        let t = bsm_circuit(coupler, crossing);
        // heralds: one photon on each of two detectors from different couplers
        let mut heralds = vec![];
        for (a, b) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
            let mut o = vec![0usize; 4];
            o[a] = 1;
            o[b] = 1;
            heralds.push(Herald {
                outcome: o,
                correction: None,
            });
        }
        Gate {
            name: "fusion_type2".into(),
            transfer: t,
            logical_in_modes: vec![0, 1, 2, 3],
            logical_in: dual_rail_basis(2),
            logical_out_modes: vec![],
            logical_out: vec![vec![]],
            ancillas: vec![],
            herald_modes: vec![0, 1, 2, 3],
            heralds,
            detectors: vec![],
            target: None,
        }
    }

    /// GHZ growth: a 3-qubit GHZ state from two Bell pairs by type-I fusion
    /// of one qubit of each pair. Returns (success probability, fidelity of
    /// the corrected output with GHZ_3).
    pub fn ghz3_from_bell_pairs() -> Result<(f64, f64)> {
        // qubits: A1 A2 (pair 1), B1 B2 (pair 2); fuse A2 with B1 -> GHZ(A1, F, B2)
        let h = 1.0 / 2f64.sqrt();
        let bell = dual_rail_ket(&[r(h), ZERO, ZERO, r(h)]);
        let input = bell.tensor(&bell); // modes A1(0,1) A2(2,3) B1(4,5) B2(6,7)
        let mut c = ModeCircuit::new(8);
        c.matrix(&[3, 4], hadamard_bs());
        let t = c.transfer(0.0)?;
        let out = crate::fock::evolve(&t, &input.density())?;
        let mut p_tot = 0.0;
        let mut f_acc = 0.0;
        let ghz = dual_rail_ket(&[r(h), ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, r(h)]);
        for (pat, zfix) in [((1usize, 0usize), false), ((0, 1), true)] {
            let chans = vec![
                crate::fock::Channel {
                    modes: vec![0],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![1],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![2],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![5],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![6],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![7],
                    mask: crate::fock::Mask::Keep,
                },
                crate::fock::Channel {
                    modes: vec![3],
                    mask: crate::fock::Mask::Detect {
                        n: pat.0,
                        detector: None,
                    },
                },
                crate::fock::Channel {
                    modes: vec![4],
                    mask: crate::fock::Mask::Detect {
                        n: pat.1,
                        detector: None,
                    },
                },
            ];
            let m = crate::fock::measure(&out, &chans)?;
            // fused qubit F on rails (2, 5); apply Z to it if needed
            let mut target = Ket::new(6);
            for (cfg, a) in &ghz.terms {
                // cfg over A1(0,1) F(2,3) B2(4,5) -> kept order A1(0,1), F0(2), F1(5)->index 3, B2 (6,7)->(4,5)
                let f1 = cfg[3];
                let sign = if zfix && f1 == 1 { -1.0 } else { 1.0 };
                target.add(&[cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5]], a * sign);
            }
            p_tot += m.probability;
            f_acc += m.probability * m.state.fidelity(&target);
        }
        Ok((p_tot, f_acc / p_tot))
    }
}

/// Serde for an optional complex matrix.
mod opt_cmat {
    use super::*;
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct W(#[serde(with = "crate::circuit::cmat")] Mat);

    pub fn serialize<S: Serializer>(m: &Option<Mat>, s: S) -> std::result::Result<S::Ok, S::Error> {
        m.as_ref().map(|x| W(x.clone())).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Option<Mat>, D::Error> {
        Ok(Option::<W>::deserialize(d)?.map(|w| w.0))
    }
}

#[cfg(test)]
mod tests {
    use super::library::*;
    use super::*;

    #[test]
    fn cnot_one_ninth() {
        let r = characterise(&cnot_postselected(None, None)).unwrap();
        assert!(
            (r.success_probability - 1.0 / 9.0).abs() < 1e-12,
            "{}",
            r.success_probability
        );
        assert!(
            (r.process_fidelity.unwrap() - 1.0).abs() < 1e-12,
            "{:?}",
            r.process_fidelity
        );
    }

    #[test]
    fn nls_one_quarter() {
        let r = characterise(&nls()).unwrap();
        for p in &r.success_per_input {
            assert!((p - 0.25).abs() < 1e-9, "{p}");
        }
        assert!((r.process_fidelity.unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn fusions_one_half() {
        let r = characterise(&fusion_type1()).unwrap();
        assert!(
            (r.success_probability - 0.5).abs() < 1e-12,
            "{}",
            r.success_probability
        );
        assert!(
            (r.process_fidelity.unwrap() - 1.0).abs() < 1e-12,
            "{:?}",
            r.process_fidelity
        );
        let (s, e) = bsm_statistics(&bsm_circuit(None, None), None).unwrap();
        assert!((s - 0.5).abs() < 1e-12 && e < 1e-12);
        let (p, f) = ghz3_from_bell_pairs().unwrap();
        assert!(
            (p - 0.5).abs() < 1e-12 && (f - 1.0).abs() < 1e-12,
            "{p} {f}"
        );
    }
}
