//! Magic-state distillation at the Pauli level: the 15-to-1 protocol of
//! Bravyi and Kitaev (PRA 71, 022316 (2005)) as a Clifford circuit with
//! Pauli faults, its acceptance probability and output error, their exact
//! derivatives with respect to every fault rate, and a Monte Carlo sampler.
//!
//! **Circuit** ([`fifteen_to_one`]): the [[15,1,3]] punctured Reed-Muller
//! code on qubits labelled 1..15 (index = label - 1). Encode `|+_L>` (data
//! qubit 15 in `|+>`, pivots 1, 2, 4, 8 in `|+>`, the rest in `|0>`; CNOTs from
//! the data qubit along the weight-7 logical X, then from each pivot along its
//! X stabiliser: 34 CNOTs); apply T to all 15 qubits (each T is one noisy
//! magic state: a Z error with probability `p_T`); decode (the encoder
//! reversed); measure the pivots in X and the other 10 non-data qubits in Z.
//! Ideally every outcome is 0 and the data qubit holds `T^dagger |+>`
//! (transversal T acts as logical `T^dagger`; checked against a state-vector
//! simulation). Accept when all 14 outcomes are 0.
//!
//! **Faults.** Preparation flips (X after `|0>`, Z after `|+>`), measurement
//! flips, a two-qubit Pauli channel after every CNOT (independent X and Z
//! parts, each a distribution over {none, control, target, both}: the form a
//! GKP SUM gate's logical errors take), and the magic-state Z errors at T.
//! An X component reaching a T gate is not a Pauli error afterwards:
//! `T (X Z^z) T^dagger = (X Z^z + i X Z^(1-z)) / sqrt(2)`, so the error is
//! followed exactly as a coherent sum of Pauli-frame branches with complex
//! amplitudes (no twirling). At the end, the branches that pass every check
//! add up to an operator `M` on the output qubit; the run is accepted with
//! probability `||M psi||^2` and leaves `M psi`, `psi = T^dagger |+>`.
//!
//! **Model** ([`analyse`]): the magic-state errors are enumerated exactly
//! (all `2^15` patterns: the `35 p^3` term and every other order), the other
//! faults to first order (one location failing, any Pauli pattern there, the
//! others not), which is exact to `O(eps^2)` in the Clifford fault rates.
//! The output error is the infidelity with `psi` given acceptance.
//! [`monte_carlo`] samples every location independently (any number of
//! faults, each configuration followed exactly) and checks it; the tests
//! check single faults against a state-vector simulation.

use crate::linalg::Rng;
use crate::{C64, Error, Result};
use serde::Serialize;
use std::collections::HashMap;

/// Circuit operations (qubit indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Prepare `|0>`.
    PrepZ(usize),
    /// Prepare `|+>`.
    PrepX(usize),
    /// CNOT (control, target).
    Cnot(usize, usize),
    /// T gate from a noisy magic state.
    T(usize),
    /// Measure Z.
    MeasZ(usize),
    /// Measure X.
    MeasX(usize),
}

/// A Clifford + T circuit whose ideal measurement outcomes are all 0.
#[derive(Clone, Debug)]
pub struct Circuit {
    /// Qubits.
    pub n: usize,
    /// Operations in order.
    pub ops: Vec<Op>,
    /// Output qubit.
    pub output: usize,
}

impl Circuit {
    /// Number of locations of each kind: (T, preparations, measurements, CNOTs).
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let mut c = (0, 0, 0, 0);
        for op in &self.ops {
            match op {
                Op::T(_) => c.0 += 1,
                Op::PrepZ(_) | Op::PrepX(_) => c.1 += 1,
                Op::MeasZ(_) | Op::MeasX(_) => c.2 += 1,
                Op::Cnot(..) => c.3 += 1,
            }
        }
        c
    }
}

/// The CNOTs of the [[15,1,3]] encoder (labels 1..15): data 15 along the
/// weight-7 logical X (labels of even popcount), then pivots 1, 2, 4, 8 along
/// their stabilisers.
pub fn rm15_encoder() -> Vec<(usize, usize)> {
    let labels: Vec<usize> = (1..=15).collect();
    let mut g = vec![];
    for &l in &labels {
        if l != 15 && l.count_ones() % 2 == 0 {
            g.push((15, l));
        }
    }
    for p in [1usize, 2, 4, 8] {
        for &l in &labels {
            if l != p && l & p != 0 {
                g.push((p, l));
            }
        }
    }
    g
}

/// The 15-to-1 distillation circuit described in the module documentation.
pub fn fifteen_to_one() -> Circuit {
    let q = |l: usize| l - 1;
    let pivots = [1usize, 2, 4, 8];
    let mut ops = vec![];
    for l in 1..=15 {
        if l == 15 || pivots.contains(&l) {
            ops.push(Op::PrepX(q(l)));
        } else {
            ops.push(Op::PrepZ(q(l)));
        }
    }
    let enc = rm15_encoder();
    for &(c, t) in &enc {
        ops.push(Op::Cnot(q(c), q(t)));
    }
    for l in 1..=15 {
        ops.push(Op::T(q(l)));
    }
    for &(c, t) in enc.iter().rev() {
        ops.push(Op::Cnot(q(c), q(t)));
    }
    for l in 1..15 {
        if pivots.contains(&l) {
            ops.push(Op::MeasX(q(l)));
        } else {
            ops.push(Op::MeasZ(q(l)));
        }
    }
    Circuit {
        n: 15,
        ops,
        output: q(15),
    }
}

/// Fault rates, one entry per location in circuit order.
#[derive(Clone, Debug, Serialize)]
pub struct Rates {
    /// Z error of each T gate's magic state.
    pub t: Vec<f64>,
    /// Flip after each preparation.
    pub prep: Vec<f64>,
    /// Flip of each measurement.
    pub meas: Vec<f64>,
    /// Per CNOT: probabilities of X on (control, target, both).
    pub cnot_x: Vec<[f64; 3]>,
    /// Per CNOT: probabilities of Z on (control, target, both).
    pub cnot_z: Vec<[f64; 3]>,
}

impl Rates {
    /// The same rates at every location of a kind.
    pub fn uniform(
        c: &Circuit,
        p_t: f64,
        p_prep: f64,
        p_meas: f64,
        x: [f64; 3],
        z: [f64; 3],
    ) -> Rates {
        let (nt, np, nm, nc) = c.counts();
        Rates {
            t: vec![p_t; nt],
            prep: vec![p_prep; np],
            meas: vec![p_meas; nm],
            cnot_x: vec![x; nc],
            cnot_z: vec![z; nc],
        }
    }

    /// Two-qubit depolarising-like CNOT faults of total rate `eps` split evenly
    /// over the three X and three Z patterns.
    pub fn cnot_uniform(eps: f64) -> ([f64; 3], [f64; 3]) {
        let e = eps / 6.0;
        ([e; 3], [e; 3])
    }

    /// Flat parameter vector: `t, prep, meas, cnot_x (3 each), cnot_z (3 each)`.
    pub fn flat(&self) -> Vec<f64> {
        let mut v = self.t.clone();
        v.extend(&self.prep);
        v.extend(&self.meas);
        for a in &self.cnot_x {
            v.extend(a);
        }
        for a in &self.cnot_z {
            v.extend(a);
        }
        v
    }

    /// From a flat vector (inverse of [`Rates::flat`]).
    pub fn from_flat(c: &Circuit, v: &[f64]) -> Result<Rates> {
        let (nt, np, nm, nc) = c.counts();
        if v.len() != nt + np + nm + 6 * nc {
            return Err(Error::Invalid(format!(
                "rates: {} values for {} parameters",
                v.len(),
                nt + np + nm + 6 * nc
            )));
        }
        let mut k = 0;
        let mut take = |n: usize| {
            let s = v[k..k + n].to_vec();
            k += n;
            s
        };
        let t = take(nt);
        let prep = take(np);
        let meas = take(nm);
        let cx = take(3 * nc);
        let cz = take(3 * nc);
        Ok(Rates {
            t,
            prep,
            meas,
            cnot_x: cx.chunks(3).map(|a| [a[0], a[1], a[2]]).collect(),
            cnot_z: cz.chunks(3).map(|a| [a[0], a[1], a[2]]).collect(),
        })
    }
}

/// A Pauli-frame branch: amplitude, the X and Z bit masks of the operator
/// `amp * prod_q X_q^x Z_q^z` (X before Z on each qubit), and the measurement
/// flips recorded so far.
#[derive(Clone, Copy, Debug)]
struct Branch {
    amp: C64,
    x: u64,
    z: u64,
    syn: u64,
}

/// 2 x 2 complex operator on the output qubit, row-major.
type Op2 = [C64; 4];

const SQ: f64 = std::f64::consts::FRAC_1_SQRT_2;
const CZERO: C64 = C64::new(0.0, 0.0);

/// `X^x Z^z` as a 2 x 2 matrix.
fn pauli2(x: bool, z: bool) -> Op2 {
    let (o, l, m) = (C64::new(1.0, 0.0), CZERO, C64::new(-1.0, 0.0));
    match (x, z) {
        (false, false) => [o, l, l, o],
        (false, true) => [o, l, l, m],
        (true, false) => [l, o, o, l],
        (true, true) => [l, m, o, l], // X Z = [[0, -1], [1, 0]]
    }
}

/// Accepted part of an error, per syndrome: the operator on the output qubit.
type Effect = Vec<(u64, Op2)>;

/// Apply one operation to the branches; `midx` counts measurements.
fn step(op: &Op, branches: &mut Vec<Branch>, midx: &mut usize) {
    match *op {
        Op::Cnot(a, b) => {
            for br in branches.iter_mut() {
                if br.x >> a & 1 == 1 {
                    br.x ^= 1 << b;
                }
                if br.z >> b & 1 == 1 {
                    br.z ^= 1 << a;
                }
            }
        }
        Op::T(a) => {
            if branches.iter().any(|br| br.x >> a & 1 == 1) {
                let mut nb = Vec::with_capacity(branches.len() * 2);
                for br in branches.iter() {
                    if br.x >> a & 1 == 1 {
                        // T (X Z^z) T^dagger = (X Z^z + i X Z^(1-z)) / sqrt(2)
                        nb.push(Branch {
                            amp: br.amp * SQ,
                            ..*br
                        });
                        nb.push(Branch {
                            amp: br.amp * C64::new(0.0, SQ),
                            z: br.z ^ (1 << a),
                            ..*br
                        });
                    } else {
                        nb.push(*br);
                    }
                }
                *branches = nb;
            }
        }
        Op::MeasZ(a) | Op::MeasX(a) => {
            let zmeas = matches!(op, Op::MeasZ(_));
            for br in branches.iter_mut() {
                let flip = if zmeas { br.x >> a & 1 } else { br.z >> a & 1 };
                br.syn |= flip << *midx;
            }
            *midx += 1;
        }
        Op::PrepZ(_) | Op::PrepX(_) => {}
    }
}

fn measurements_before(c: &Circuit, start: usize) -> usize {
    c.ops[..start]
        .iter()
        .filter(|o| matches!(o, Op::MeasZ(_) | Op::MeasX(_)))
        .count()
}

/// Sum branches per syndrome into operators on the output qubit.
fn collect(c: &Circuit, branches: &[Branch]) -> Effect {
    let o = c.output;
    let mut out: Effect = vec![];
    for br in branches {
        let m = pauli2(br.x >> o & 1 == 1, br.z >> o & 1 == 1);
        let slot = match out.iter().position(|e| e.0 == br.syn) {
            Some(p) => p,
            None => {
                out.push((br.syn, [CZERO; 4]));
                out.len() - 1
            }
        };
        for i in 0..4 {
            out[slot].1[i] += br.amp * m[i];
        }
    }
    out
}

/// Follow the Pauli error `(x, z)` inserted just before `ops[start]` to the end.
fn propagate(c: &Circuit, start: usize, x: u64, z: u64) -> Effect {
    let mut branches = vec![Branch {
        amp: C64::new(1.0, 0.0),
        x,
        z,
        syn: 0,
    }];
    let mut midx = measurements_before(c, start);
    for op in &c.ops[start..] {
        step(op, &mut branches, &mut midx);
    }
    collect(c, &branches)
}

/// The ideal output `T^dagger |+>`.
fn psi() -> [C64; 2] {
    [
        C64::new(SQ, 0.0),
        C64::from_polar(SQ, -std::f64::consts::FRAC_PI_4),
    ]
}

/// `(||M psi||^2, [|<psi|M psi>|^2, |<psi|Z M psi>|^2])`.
fn acc_good(m: &Op2) -> (f64, [f64; 2]) {
    let p = psi();
    let v = [m[0] * p[0] + m[1] * p[1], m[2] * p[0] + m[3] * p[1]];
    let a = v[0].norm_sqr() + v[1].norm_sqr();
    let g0 = (p[0].conj() * v[0] + p[1].conj() * v[1]).norm_sqr();
    let g1 = (p[0].conj() * v[0] - p[1].conj() * v[1]).norm_sqr();
    (a, [g0, g1])
}

/// Infidelity of the output with `T^dagger|+>` after a Pauli error
/// (bits x | z << 1): I, X, Z, Y.
pub const OUTPUT_WEIGHT: [f64; 4] = [0.0, 0.5, 1.0, 0.5];

/// Result of [`analyse`].
#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    /// Probability that all checks pass.
    pub acceptance: f64,
    /// Output infidelity given acceptance.
    pub output_error: f64,
    /// `d acceptance / d rates.flat()`.
    pub d_acceptance: Vec<f64>,
    /// `d output_error / d rates.flat()`.
    pub d_output_error: Vec<f64>,
    /// Sum over the non-T locations of their failure probabilities: the
    /// first-order model is accurate when this is well below 1 (otherwise use
    /// [`monte_carlo`]).
    pub fault_weight: f64,
}

/// Accepted and good probability of an effect and their derivatives with
/// respect to the magic-state rates.
type Contribution = (f64, f64, Vec<f64>, Vec<f64>);

/// A non-T location: its Pauli patterns (effects) and how their
/// probabilities follow from the parameters.
struct Location {
    kind: Kind,
    patterns: Vec<Effect>,
}

enum Kind {
    /// One pattern with probability `flat[param]`.
    Single(usize),
    /// CNOT: patterns `(kx, kz)` (not both 0) with probability `px[kx] pz[kz]`.
    Cnot {
        bx: usize,
        bz: usize,
        idx: Vec<(usize, usize)>,
    },
}

fn cnot_probs(flat: &[f64], b: usize) -> [f64; 4] {
    [
        1.0 - flat[b] - flat[b + 1] - flat[b + 2],
        flat[b],
        flat[b + 1],
        flat[b + 2],
    ]
}

impl Location {
    fn probs(&self, flat: &[f64]) -> Vec<f64> {
        match &self.kind {
            Kind::Single(p) => vec![flat[*p]],
            Kind::Cnot { bx, bz, idx } => {
                let (px, pz) = (cnot_probs(flat, *bx), cnot_probs(flat, *bz));
                idx.iter().map(|&(kx, kz)| px[kx] * pz[kz]).collect()
            }
        }
    }
    fn dprobs(&self, flat: &[f64]) -> Vec<(usize, Vec<f64>)> {
        let ind = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        match &self.kind {
            Kind::Single(p) => vec![(*p, vec![1.0])],
            Kind::Cnot { bx, bz, idx } => {
                let (px, pz) = (cnot_probs(flat, *bx), cnot_probs(flat, *bz));
                let mut out = vec![];
                for j in 0..3 {
                    out.push((
                        bx + j,
                        idx.iter()
                            .map(|&(kx, kz)| (ind(kx, j + 1) - ind(kx, 0)) * pz[kz])
                            .collect(),
                    ));
                    out.push((
                        bz + j,
                        idx.iter()
                            .map(|&(kx, kz)| px[kx] * (ind(kz, j + 1) - ind(kz, 0)))
                            .collect(),
                    ));
                }
                out
            }
        }
    }
}

fn locations(c: &Circuit, nt: usize, npr: usize, nm: usize, ncnot: usize) -> Vec<Location> {
    let mut locs = vec![];
    let (mut kp, mut km, mut kc) = (0usize, 0usize, 0usize);
    let base_cx = nt + npr + nm;
    let base_cz = base_cx + 3 * ncnot;
    for (i, op) in c.ops.iter().enumerate() {
        match *op {
            Op::PrepZ(a) => {
                locs.push(Location {
                    kind: Kind::Single(nt + kp),
                    patterns: vec![propagate(c, i + 1, 1 << a, 0)],
                });
                kp += 1;
            }
            Op::PrepX(a) => {
                locs.push(Location {
                    kind: Kind::Single(nt + kp),
                    patterns: vec![propagate(c, i + 1, 0, 1 << a)],
                });
                kp += 1;
            }
            Op::MeasZ(_) | Op::MeasX(_) => {
                let midx = measurements_before(c, i);
                locs.push(Location {
                    kind: Kind::Single(nt + npr + km),
                    patterns: vec![vec![(1u64 << midx, pauli2(false, false))]],
                });
                km += 1;
            }
            Op::Cnot(a, b) => {
                let mask = |k: usize| -> u64 {
                    match k {
                        1 => 1 << a,
                        2 => 1 << b,
                        3 => (1 << a) | (1 << b),
                        _ => 0,
                    }
                };
                let mut idx = vec![];
                let mut patterns = vec![];
                for kx in 0..4 {
                    for kz in 0..4 {
                        if kx == 0 && kz == 0 {
                            continue;
                        }
                        idx.push((kx, kz));
                        patterns.push(propagate(c, i + 1, mask(kx), mask(kz)));
                    }
                }
                locs.push(Location {
                    kind: Kind::Cnot {
                        bx: base_cx + 3 * kc,
                        bz: base_cz + 3 * kc,
                        idx,
                    },
                    patterns,
                });
                kc += 1;
            }
            Op::T(_) => {}
        }
    }
    locs
}

/// Acceptance and output error of `c` under `rates` (magic-state errors exact,
/// other faults first order, each followed coherently), with exact derivatives.
pub fn analyse(c: &Circuit, rates: &Rates) -> Result<Analysis> {
    let flat = rates.flat();
    let np = flat.len();
    let (nt, npr, nm, ncnot) = c.counts();
    if nt > 24 {
        return Err(Error::Invalid(
            "analyse: too many T gates to enumerate".into(),
        ));
    }
    // --- magic-state Z errors after each T: exact enumeration. Each is a Z
    // frame (no X), so it maps to a syndrome and a Z^o on the output.
    let t_eff: Vec<(u64, u8)> = c
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, o)| {
            if let Op::T(a) = o {
                Some((i, *a))
            } else {
                None
            }
        })
        .map(|(i, a)| {
            let e = propagate(c, i + 1, 0, 1 << a);
            let (syn, m) = e[0];
            (syn, if m[3].re < 0.0 { 1 } else { 0 })
        })
        .collect();
    let mut table: HashMap<(u64, u8), (f64, Vec<f64>)> = HashMap::new();
    for mask in 0u32..(1u32 << nt) {
        let mut key = (0u64, 0u8);
        let f: Vec<f64> = (0..nt)
            .map(|i| {
                if mask >> i & 1 == 1 {
                    key = (key.0 ^ t_eff[i].0, key.1 ^ t_eff[i].1);
                    rates.t[i]
                } else {
                    1.0 - rates.t[i]
                }
            })
            .collect();
        let entry = table.entry(key).or_insert_with(|| (0.0, vec![0.0; nt]));
        entry.0 += f.iter().product::<f64>();
        let mut prefix = vec![1.0; nt + 1];
        for i in 0..nt {
            prefix[i + 1] = prefix[i] * f[i];
        }
        let mut suffix = 1.0;
        for i in (0..nt).rev() {
            let sign = if mask >> i & 1 == 1 { 1.0 } else { -1.0 };
            entry.1[i] += sign * prefix[i] * suffix;
            suffix *= f[i];
        }
    }
    let zero_d = vec![0.0; nt];
    let lookup = |k: (u64, u8)| -> (f64, &Vec<f64>) {
        table.get(&k).map(|x| (x.0, &x.1)).unwrap_or((0.0, &zero_d))
    };
    // contribution of an effect: (accepted, good) and their t-derivatives.
    // The magic-state Z errors act after T, before the rest: as a left factor Z^o
    // they commute with the branch sum up to a common sign, which drops out.
    let contrib = |e: &Effect| -> (f64, f64, Vec<f64>, Vec<f64>) {
        let (mut a, mut g) = (0.0, 0.0);
        let (mut da, mut dg) = (vec![0.0; nt], vec![0.0; nt]);
        for (syn, m) in e {
            let (am, gm) = acc_good(m);
            for o in 0..2u8 {
                let (d, dd) = lookup((*syn, o));
                a += d * am;
                g += d * gm[o as usize];
                for i in 0..nt {
                    da[i] += dd[i] * am;
                    dg[i] += dd[i] * gm[o as usize];
                }
            }
        }
        (a, g, da, dg)
    };
    let locs = locations(c, nt, npr, nm, ncnot);
    let nl = locs.len();
    let probs: Vec<Vec<f64>> = locs.iter().map(|l| l.probs(&flat)).collect();
    let q: Vec<f64> = probs.iter().map(|p| p.iter().sum()).collect();
    let q0: f64 = q.iter().map(|v| 1.0 - v).product();
    let qm: Vec<f64> = (0..nl).map(|l| q0 / (1.0 - q[l])).collect();
    let pat: Vec<Vec<Contribution>> = locs
        .iter()
        .map(|l| l.patterns.iter().map(&contrib).collect())
        .collect();
    let zero = contrib(&vec![(0u64, pauli2(false, false))]);
    // F_l = sum_o p_o S_o (accepted, good)
    let f_l: Vec<(f64, f64)> = (0..nl)
        .map(|l| {
            probs[l]
                .iter()
                .zip(&pat[l])
                .fold((0.0, 0.0), |acc, (p, s)| (acc.0 + p * s.0, acc.1 + p * s.1))
        })
        .collect();
    let mut acc = q0 * zero.0;
    let mut good = q0 * zero.1;
    let mut dacc = vec![0.0f64; np];
    let mut dgood = vec![0.0f64; np];
    for i in 0..nt {
        dacc[i] += q0 * zero.2[i];
        dgood[i] += q0 * zero.3[i];
    }
    for l in 0..nl {
        acc += qm[l] * f_l[l].0;
        good += qm[l] * f_l[l].1;
        for (p, s) in probs[l].iter().zip(&pat[l]) {
            for i in 0..nt {
                dacc[i] += qm[l] * p * s.2[i];
                dgood[i] += qm[l] * p * s.3[i];
            }
        }
    }
    for k in 0..nl {
        let mut dqa = -qm[k] * zero.0;
        let mut dqg = -qm[k] * zero.1;
        for l in 0..nl {
            if l != k {
                let qq = q0 / ((1.0 - q[l]) * (1.0 - q[k]));
                dqa -= qq * f_l[l].0;
                dqg -= qq * f_l[l].1;
            }
        }
        for (param, dp) in locs[k].dprobs(&flat) {
            let dqk: f64 = dp.iter().sum();
            let own_a: f64 = dp.iter().zip(&pat[k]).map(|(d, s)| d * s.0).sum();
            let own_g: f64 = dp.iter().zip(&pat[k]).map(|(d, s)| d * s.1).sum();
            dacc[param] += dqa * dqk + qm[k] * own_a;
            dgood[param] += dqg * dqk + qm[k] * own_g;
        }
    }
    let output_error = 1.0 - good / acc;
    let d_output_error: Vec<f64> = (0..np)
        .map(|i| -(dgood[i] * acc - good * dacc[i]) / (acc * acc))
        .collect();
    Ok(Analysis {
        acceptance: acc,
        output_error,
        d_acceptance: dacc,
        d_output_error,
        fault_weight: q.iter().sum(),
    })
}

/// Monte Carlo estimate.
#[derive(Clone, Debug, Serialize)]
pub struct MonteCarlo {
    /// Mean acceptance probability.
    pub acceptance: f64,
    /// Output infidelity given acceptance.
    pub output_error: f64,
    /// Standard error of the output error.
    pub output_error_stderr: f64,
    /// Fault configurations sampled.
    pub samples: u64,
}

/// Sample a fault configuration for every location independently (any number
/// of faults); follow each configuration exactly (coherent branches through
/// T) and accumulate its acceptance probability and fidelity.
pub fn monte_carlo(c: &Circuit, rates: &Rates, samples: u64, seed: u64) -> MonteCarlo {
    let mut rng = Rng::new(seed);
    let (mut sa, mut sb, mut sb2) = (0.0f64, 0.0f64, 0.0f64);
    let pick = |r: f64, p: &[f64; 3]| -> usize {
        if r < p[0] {
            1
        } else if r < p[0] + p[1] {
            2
        } else if r < p[0] + p[1] + p[2] {
            3
        } else {
            0
        }
    };
    for _ in 0..samples {
        let mut br = vec![Branch {
            amp: C64::new(1.0, 0.0),
            x: 0,
            z: 0,
            syn: 0,
        }];
        let (mut kt, mut kp, mut km, mut kc, mut midx) = (0, 0, 0, 0, 0);
        for op in &c.ops {
            let flip = |x: u64, z: u64, br: &mut Vec<Branch>| {
                for b in br.iter_mut() {
                    // a later fault multiplies from the left: X^x Z^z X^x' Z^z' = (-1)^{z.x'} X^(x+x') Z^(z+z')
                    let sign = if (z & b.x).count_ones() % 2 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    b.amp *= sign;
                    b.x ^= x;
                    b.z ^= z;
                }
            };
            match *op {
                Op::PrepZ(a) => {
                    if rng.uniform() < rates.prep[kp] {
                        flip(1 << a, 0, &mut br);
                    }
                    kp += 1;
                }
                Op::PrepX(a) => {
                    if rng.uniform() < rates.prep[kp] {
                        flip(0, 1 << a, &mut br);
                    }
                    kp += 1;
                }
                Op::Cnot(a, b) => {
                    step(op, &mut br, &mut midx);
                    let m = |k: usize| -> u64 {
                        match k {
                            1 => 1 << a,
                            2 => 1 << b,
                            3 => (1 << a) | (1 << b),
                            _ => 0,
                        }
                    };
                    let fx = m(pick(rng.uniform(), &rates.cnot_x[kc]));
                    let fz = m(pick(rng.uniform(), &rates.cnot_z[kc]));
                    if fx | fz != 0 {
                        flip(fx, fz, &mut br);
                    }
                    kc += 1;
                }
                Op::T(a) => {
                    step(op, &mut br, &mut midx);
                    if rng.uniform() < rates.t[kt] {
                        // magic-state error: Z applied after T (left factor): sign (-1)^x on that qubit
                        for b in br.iter_mut() {
                            if b.x >> a & 1 == 1 {
                                b.amp = -b.amp;
                            }
                            b.z ^= 1 << a;
                        }
                    }
                    kt += 1;
                }
                Op::MeasZ(_) | Op::MeasX(_) => {
                    let mut m = 0usize;
                    let before = midx;
                    step(op, &mut br, &mut midx);
                    if rng.uniform() < rates.meas[km] {
                        for b in br.iter_mut() {
                            b.syn ^= 1 << before;
                        }
                    }
                    m += 1;
                    let _ = m;
                    km += 1;
                }
            }
        }
        let eff = collect(c, &br);
        if let Some((_, mop)) = eff.iter().find(|e| e.0 == 0) {
            let (a, g) = acc_good(mop);
            sa += a;
            let bad = a - g[0];
            sb += bad;
            sb2 += bad * bad;
        }
    }
    let n = samples as f64;
    let acceptance = sa / n;
    let output_error = sb / sa.max(1e-300);
    // delta method for a ratio of means
    let var_b = (sb2 / n - (sb / n).powi(2)).max(0.0);
    MonteCarlo {
        acceptance,
        output_error,
        output_error_stderr: (var_b / n).sqrt() / acceptance.max(1e-300),
        samples,
    }
}

/// Effect of a Pauli fault `(x, z)` (bit masks) inserted just before
/// operation `start`: `(acceptance, output infidelity given acceptance)`,
/// followed exactly (coherent branches through T).
pub fn fault_effect(c: &Circuit, start: usize, x: u64, z: u64) -> (f64, f64) {
    let eff = propagate(c, start, x, z);
    match eff.iter().find(|e| e.0 == 0) {
        Some((_, m)) => {
            let (a, g) = acc_good(m);
            (a, if a > 0.0 { 1.0 - g[0] / a } else { 0.0 })
        }
        None => (0.0, 0.0),
    }
}

/// [`analyse`] as a tape node: rates (`R x 1`, the flat vector of
/// [`Rates::flat`], real) to (acceptance, output error), with the exact
/// Jacobian.
pub fn tape_node(
    t: &crate::diff::Tape,
    c: &Circuit,
    rates: crate::diff::Var,
) -> Result<(crate::diff::Var, crate::diff::Var)> {
    use crate::Mat;
    let v: Vec<f64> = t.value(rates).iter().map(|z| z.re).collect();
    let a = analyse(c, &Rates::from_flat(c, &v)?)?;
    let n = v.len();
    let da = a.d_acceptance.clone();
    let de = a.d_output_error.clone();
    let acc = t.push_op(
        Mat::from_element(1, 1, C64::new(a.acceptance, 0.0)),
        &[rates],
        move |g| vec![Mat::from_fn(n, 1, |i, _| C64::new(da[i], 0.0) * g[(0, 0)])],
    );
    let err = t.push_op(
        Mat::from_element(1, 1, C64::new(a.output_error, 0.0)),
        &[rates],
        move |g| vec![Mat::from_fn(n, 1, |i, _| C64::new(de[i], 0.0) * g[(0, 0)])],
    );
    Ok((acc, err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leading_orders_of_the_ideal_protocol() {
        let c = fifteen_to_one();
        assert_eq!(c.counts(), (15, 15, 14, 68));
        for &p in &[1e-3, 1e-2, 3e-2] {
            let r = Rates::uniform(&c, p, 0.0, 0.0, [0.0; 3], [0.0; 3]);
            let a = analyse(&c, &r).unwrap();
            // 35 undetectable weight-3 Z patterns: P(acc and Z) = 35 p^3 + O(p^4)
            let bad = a.output_error * a.acceptance;
            assert!(
                (bad / (35.0 * p.powi(3)) - 1.0).abs() < 20.0 * p,
                "{p}: {bad}"
            );
            assert!(
                (a.acceptance - (1.0 - 15.0 * p)).abs() < 200.0 * p * p,
                "{}",
                a.acceptance
            );
        }
    }

    #[test]
    fn stabiliser_errors_are_harmless() {
        // X on a pivot just after its |+> preparation is a no-op
        let c = fifteen_to_one();
        let (a, e) = fault_effect(&c, 15, 1 << 1, 0);
        assert!((a - 1.0).abs() < 1e-12 && e.abs() < 1e-12, "{a} {e}");
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let c = fifteen_to_one();
        let (x, z) = ([2e-4, 1e-4, 3e-4], [1e-4, 2e-4, 1e-4]);
        let mut r = Rates::uniform(&c, 0.01, 1e-3, 2e-3, x, z);
        for (k, v) in r.t.iter_mut().enumerate() {
            *v *= 1.0 + 0.03 * k as f64;
        }
        for (k, v) in r.prep.iter_mut().enumerate() {
            *v *= 1.0 + 0.05 * k as f64;
        }
        let a = analyse(&c, &r).unwrap();
        let flat = r.flat();
        let h = 1e-7;
        let scale = a.d_output_error.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut worst: f64 = 0.0;
        for i in (0..flat.len()).step_by(7) {
            let mut fp = flat.clone();
            let mut fm = flat.clone();
            fp[i] += h;
            fm[i] -= h;
            let ap = analyse(&c, &Rates::from_flat(&c, &fp).unwrap()).unwrap();
            let am = analyse(&c, &Rates::from_flat(&c, &fm).unwrap()).unwrap();
            let fd_e = (ap.output_error - am.output_error) / (2.0 * h);
            let fd_a = (ap.acceptance - am.acceptance) / (2.0 * h);
            worst = worst.max((fd_e - a.d_output_error[i]).abs() / scale);
            assert!(
                (fd_a - a.d_acceptance[i]).abs() < 1e-6,
                "acc {i}: {fd_a} {}",
                a.d_acceptance[i]
            );
        }
        assert!(worst < 1e-6, "{worst}");
    }

    #[test]
    fn model_matches_monte_carlo() {
        let c = fifteen_to_one();
        let (x, z) = Rates::cnot_uniform(3e-3);
        let r = Rates::uniform(&c, 0.05, 2e-3, 2e-3, x, z);
        let a = analyse(&c, &r).unwrap();
        let m = monte_carlo(&c, &r, 1_000_000, 11);
        assert!(
            (m.acceptance - a.acceptance).abs() < 3e-3,
            "{} {}",
            m.acceptance,
            a.acceptance
        );
        let tol = 5.0 * m.output_error_stderr + 0.1 * a.output_error;
        assert!(
            (m.output_error - a.output_error).abs() < tol,
            "{} {} +- {}",
            m.output_error,
            a.output_error,
            m.output_error_stderr
        );
    }
}
