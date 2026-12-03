//! Photons in the Fock basis through linear-optical circuits.
//!
//! For an interferometer with transfer matrix `U` (outputs x inputs), the
//! amplitude to go from occupation `s` to occupation `t` is
//! `perm(U[t, s]) / sqrt(prod s! prod t!)` with rows and columns repeated by
//! their occupations ([`amplitude`]). A lossy transfer matrix is dilated to a
//! unitary on twice as many modes and the loss modes are traced out, which
//! gives a density matrix over the circuit modes with every photon number up
//! to the input's ([`evolve`]).
//!
//! Measurements follow the convention of qINTERCONNECT's measurement mask,
//! generalised to detector models and to channels that group several modes
//! (frequency bins or other internal modes seen by one flat-band detector):
//! each output channel is kept, traced out, or detected with a given outcome
//! ([`Mask`], [`measure`]). The result is the probability of the outcome and
//! the conditional density matrix of the kept modes, from which fidelities
//! with an expected state follow.

use crate::detectors::Detector;
use crate::linalg::{dilate, factorial, is_unitary, occupation_factorial};
use crate::permanent::permanent_repeated;
use crate::{C64, Error, Mat, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Occupation numbers of each mode.
pub type Config = Vec<usize>;

const ZERO: C64 = C64::new(0.0, 0.0);

/// All occupations of `m` modes with `n` photons in total
/// (lexicographically descending: `[n,0,..]` first).
pub fn configs(m: usize, n: usize) -> Vec<Config> {
    let mut out = vec![];
    let mut cur = vec![0usize; m];
    fn rec(k: usize, left: usize, cur: &mut Vec<usize>, out: &mut Vec<Config>) {
        let m = cur.len();
        if k == m - 1 {
            cur[k] = left;
            out.push(cur.clone());
            return;
        }
        for v in (0..=left).rev() {
            cur[k] = v;
            rec(k + 1, left - v, cur, out);
        }
    }
    if m == 0 {
        if n == 0 {
            out.push(vec![]);
        }
        return out;
    }
    rec(0, n, &mut cur, &mut out);
    out
}

/// All occupations of `m` modes with at most `n` photons, by photon number.
pub fn configs_upto(m: usize, n: usize) -> Vec<Config> {
    (0..=n).flat_map(|k| configs(m, k)).collect()
}

fn norm_factor(s: &[usize], t: &[usize]) -> f64 {
    (occupation_factorial(s) * occupation_factorial(t)).sqrt()
}

/// Transition amplitude `<t| U |s>` (same total photon number; `U` may be
/// lossy, in which case this is the amplitude with no photon lost).
pub fn amplitude(u: &Mat, s: &[usize], t: &[usize]) -> C64 {
    let ns: usize = s.iter().sum();
    let nt: usize = t.iter().sum();
    if ns != nt {
        return ZERO;
    }
    permanent_repeated(u, t, s) / norm_factor(s, t)
}

/// Probability `|<t|U|s>|^2` (no photon lost).
pub fn probability(u: &Mat, s: &[usize], t: &[usize]) -> f64 {
    amplitude(u, s, t).norm_sqr()
}

/// Rank of an occupation among all occupations of `m` modes with `k`
/// photons (stars and bars, colexicographic order of the bar positions).
pub fn rank(t: &[usize], binom: &[Vec<u64>]) -> usize {
    let m = t.len();
    let mut r: u64 = 0;
    let mut acc = 0usize;
    for i in 1..m {
        acc += t[i - 1];
        let b = acc + i - 1; // position of bar i (0-based)
        r += binom[b][i];
    }
    r as usize
}

/// Pascal triangle up to `n`.
pub fn binom_table(n: usize) -> Vec<Vec<u64>> {
    let mut b = vec![vec![0u64; n + 1]; n + 1];
    for i in 0..=n {
        b[i][0] = 1;
        for j in 1..=i {
            b[i][j] = b[i - 1][j - 1] + if j < i { b[i - 1][j] } else { 0 };
        }
    }
    b
}

/// All occupations of `m` modes with `k` photons in [`rank`] order.
pub fn configs_ranked(m: usize, k: usize, binom: &[Vec<u64>]) -> Vec<Config> {
    let list = configs(m, k);
    let mut out = vec![Vec::new(); list.len()];
    for c in list {
        let r = rank(&c, binom);
        out[r] = c;
    }
    out
}

/// Largest `b` with `C(b, i) <= r` (combinadic unranking step).
fn largest_b(r: u64, i: usize, binom: &[Vec<u64>]) -> usize {
    let mut b = i - 1;
    while b + 1 < binom.len() && binom[b + 1][i] <= r {
        b += 1;
    }
    b
}

/// Bar positions (length `m - 1`, increasing) of the occupation with rank `r`.
fn unrank_bars(mut r: u64, m1: usize, binom: &[Vec<u64>]) -> Vec<usize> {
    let mut bars = vec![0usize; m1];
    for i in (1..=m1).rev() {
        let b = largest_b(r, i, binom);
        bars[i - 1] = b;
        r -= binom[b][i];
    }
    bars
}

/// Next bar positions in colexicographic order (positions below `limit`).
fn next_bars(bars: &mut [usize], limit: usize) -> bool {
    let m1 = bars.len();
    for j in 0..m1 {
        let cap = if j + 1 < m1 { bars[j + 1] } else { limit };
        if bars[j] + 1 < cap {
            bars[j] += 1;
            for (i, x) in bars.iter_mut().enumerate().take(j) {
                *x = i;
            }
            return true;
        }
    }
    false
}

/// One SLOS level: `next[idx] = sum_{r: t_r > 0} col[r] prev[rank(t - e_r)]`
/// for every occupation `t` of `m` modes with `k` photons, walked in rank
/// order in parallel chunks; the predecessor ranks come from suffix sums of
/// the bar contributions, O(m) per occupation.
/// Below this much work (outcomes x modes, about 0.2 ms) a SLOS pass runs on
/// the calling thread. On 64 equal x86 cores, handing chunks to the thread
/// pool costs about 50 us per pass, so passes this small were up to 2x
/// faster on one thread. On the GB10 the calling thread may sit on a slow
/// core, and twice this limit made 7 photons in 14 modes 1.9x slower than
/// splitting.
const SLOS_SERIAL_WORK: usize = 65536;

/// Chunk length for a pass over `total` outcomes of `m` modes: all of them
/// (run on the calling thread, see [`for_each_chunk`]) below
/// [`SLOS_SERIAL_WORK`], else about eight chunks per thread, 256 to 4096
/// entries, so that cores of unequal speed share the work evenly
/// (benchmarks/results/slos_chunks_*.jsonl).
fn par_chunk(total: usize, m: usize) -> usize {
    if total.saturating_mul(m) < SLOS_SERIAL_WORK {
        return total.max(1);
    }
    (total / (8 * rayon::current_num_threads())).clamp(256, 4096)
}

/// `f(chunk index, chunk)` over the chunks of `out`: in parallel, or on the
/// calling thread when there is only one chunk (no hand-off to the pool).
fn for_each_chunk<T: Send>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    if chunk >= out.len() {
        f(0, out);
    } else {
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(c, slot)| f(c, slot));
    }
}

fn slos_level(prev: &[C64], col: &[C64], m: usize, k: usize, binom: &[Vec<u64>]) -> Vec<C64> {
    let total = binom[m + k - 1][k] as usize;
    if m == 1 {
        return vec![col[0] * prev[0]];
    }
    let m1 = m - 1;
    let limit = m + k - 1;
    let chunk = par_chunk(total, m);
    let mut out = vec![ZERO; total];
    for_each_chunk(&mut out, chunk, |c, slot| {
        let start = c * chunk;
        let mut bars = unrank_bars(start as u64, m1, binom);
        let mut occ = vec![0usize; m];
        let mut suf = vec![0u64; m + 1];
        let len = slot.len();
        for (off, o) in slot.iter_mut().enumerate() {
            let idx = start + off;
            // occupations from bar positions
            let mut prevb: isize = -1;
            for (i, &b) in bars.iter().enumerate() {
                occ[i] = (b as isize - prevb - 1) as usize;
                prevb = b as isize;
            }
            occ[m1] = (limit as isize - prevb - 1) as usize;
            // removing a photon from mode r lowers bars i > r by one:
            // rank drops by sum_{i > r} C(b_i - 1, i - 1) (bars 1-based)
            suf[m] = 0;
            suf[m1] = 0;
            for r in (0..m1).rev() {
                let i = r + 1; // bar index (1-based) right of mode r
                let b = bars[r];
                suf[r] = suf[r + 1] + if b >= 1 { binom[b - 1][i - 1] } else { 0 };
            }
            let mut acc = ZERO;
            for r in 0..m {
                if occ[r] == 0 {
                    continue;
                }
                let cr = col[r];
                if cr == ZERO {
                    continue;
                }
                let pr = idx - suf[r] as usize;
                acc += cr * prev[pr];
            }
            *o = acc;
            if off + 1 < len {
                next_bars(&mut bars, limit);
            }
        }
    });
    out
}

/// SLOS amplitudes in [`rank`] order, unnormalised monomial coefficients
/// `c(t)` (see [`slos_amplitudes`]).
pub fn slos_coefficients(u: &Mat, s: &[usize]) -> Vec<C64> {
    let m = u.nrows();
    let n: usize = s.iter().sum();
    let binom = binom_table(m + n + 1);
    let photons: Vec<usize> = s
        .iter()
        .enumerate()
        .flat_map(|(j, &k)| std::iter::repeat_n(j, k))
        .collect();
    let mut cur: Vec<C64> = vec![C64::new(1.0, 0.0)];
    for (k, &src) in photons.iter().enumerate() {
        let col: Vec<C64> = (0..m).map(|r| u[(r, src)]).collect();
        cur = slos_level(&cur, &col, m, k + 1, &binom);
    }
    cur
}

/// Output probabilities in [`rank`] order (no occupation lists: for very
/// large outcome spaces).
pub fn slos_probabilities(u: &Mat, s: &[usize]) -> Vec<f64> {
    let m = u.nrows();
    let n: usize = s.iter().sum();
    let c = slos_coefficients(u, s);
    let binom = binom_table(m + n + 1);
    let sfac = occupation_factorial(s);
    let fact: Vec<f64> = (0..=n).map(factorial).collect();
    let chunk = par_chunk(c.len(), m);
    let mut out = vec![0.0f64; c.len()];
    if m == 1 {
        return vec![c[0].norm_sqr() * fact[n] / sfac];
    }
    let limit = m + n - 1;
    for_each_chunk(&mut out, chunk, |ci, slot| {
        let start = ci * chunk;
        let mut bars = unrank_bars(start as u64, m - 1, &binom);
        let len = slot.len();
        for (off, o) in slot.iter_mut().enumerate() {
            let mut prevb: isize = -1;
            let mut tf = 1.0;
            for &b in bars.iter() {
                tf *= fact[(b as isize - prevb - 1) as usize];
                prevb = b as isize;
            }
            tf *= fact[(limit as isize - prevb - 1) as usize];
            *o = c[start + off].norm_sqr() * tf / sfac;
            if off + 1 < len {
                next_bars(&mut bars, limit);
            }
        }
    });
    out
}

/// Every occupation of `m` modes with `n` photons in [`rank`] order, as a
/// flat row-major `u8` array (`count x m`), built by walking the bar
/// positions in parallel chunks (photon numbers per mode must fit in a byte).
pub fn occupations_ranked_u8(m: usize, n: usize) -> Vec<u8> {
    let binom = binom_table(m + n + 1);
    let total = binom[m + n - 1][n] as usize;
    let mut out = vec![0u8; total * m];
    if m == 1 {
        out[0] = n as u8;
        return out;
    }
    let limit = m + n - 1;
    let chunk = par_chunk(total, m);
    for_each_chunk(&mut out, chunk * m, |c, slot| {
        let mut bars = unrank_bars((c * chunk) as u64, m - 1, &binom);
        let rows = slot.len() / m;
        for r in 0..rows {
            let row = &mut slot[r * m..(r + 1) * m];
            let mut prevb: isize = -1;
            for (i, &b) in bars.iter().enumerate() {
                row[i] = (b as isize - prevb - 1) as u8;
                prevb = b as isize;
            }
            row[m - 1] = (limit as isize - prevb - 1) as u8;
            if r + 1 < rows {
                next_bars(&mut bars, limit);
            }
        }
    });
    out
}

/// Amplitudes `<t|U|s>` for every output occupation `t` (in [`rank`]
/// order) by adding the photons one at a time (the SLOS scheme of Heurtel
/// et al., Quantum 7, 931 (2023)): with the state written as
/// `sum_t c(t) prod (a_r^dag)^t_r |0>`, each photon entering mode `s_k`
/// maps `c(t) -> sum_r U[r, s_k] c(t - e_r)`; the Fock amplitude is
/// `c(t) sqrt(prod t!) / sqrt(prod s!)`. Cost
/// `sum_k C(M + k - 1, k) M` instead of one permanent per outcome.
pub fn slos_amplitudes(u: &Mat, s: &[usize]) -> (Vec<Config>, Vec<C64>) {
    let m = u.nrows();
    let n: usize = s.iter().sum();
    let binom = binom_table(m + n + 1);
    let c = slos_coefficients(u, s);
    let cfg = configs_ranked(m, n, &binom);
    let sfac = occupation_factorial(s);
    let amps: Vec<C64> = cfg
        .iter()
        .zip(&c)
        .map(|(t, x)| x * (occupation_factorial(t) / sfac).sqrt())
        .collect();
    (cfg, amps)
}

/// A pure state: superposition of occupations of `modes` modes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Ket {
    pub modes: usize,
    pub terms: Vec<(Config, C64)>,
}

impl Ket {
    /// Empty ket.
    pub fn new(modes: usize) -> Ket {
        Ket {
            modes,
            terms: vec![],
        }
    }
    /// Single occupation `|s>`.
    pub fn basis(s: &[usize]) -> Ket {
        Ket {
            modes: s.len(),
            terms: vec![(s.to_vec(), C64::new(1.0, 0.0))],
        }
    }
    /// Add `amp |s>` (merging repeated occupations).
    pub fn add(&mut self, s: &[usize], amp: C64) -> &mut Self {
        assert_eq!(
            s.len(),
            self.modes,
            "occupation has the wrong number of modes"
        );
        if let Some(t) = self.terms.iter_mut().find(|(c, _)| c.as_slice() == s) {
            t.1 += amp;
        } else {
            self.terms.push((s.to_vec(), amp));
        }
        self
    }
    /// Squared norm.
    pub fn norm_sqr(&self) -> f64 {
        self.terms.iter().map(|(_, a)| a.norm_sqr()).sum()
    }
    /// Normalised copy.
    pub fn normalized(&self) -> Ket {
        let n = self.norm_sqr().sqrt();
        Ket {
            modes: self.modes,
            terms: self.terms.iter().map(|(c, a)| (c.clone(), a / n)).collect(),
        }
    }
    /// Largest photon number present.
    pub fn max_photons(&self) -> usize {
        self.terms
            .iter()
            .map(|(c, _)| c.iter().sum())
            .max()
            .unwrap_or(0)
    }
    /// Tensor product `self ⊗ other` (modes appended).
    pub fn tensor(&self, other: &Ket) -> Ket {
        let mut k = Ket::new(self.modes + other.modes);
        for (a, x) in &self.terms {
            for (b, y) in &other.terms {
                let mut c = a.clone();
                c.extend(b);
                k.add(&c, x * y);
            }
        }
        k
    }
    /// Density matrix.
    pub fn density(&self) -> Density {
        let basis: Vec<Config> = self.terms.iter().map(|(c, _)| c.clone()).collect();
        let v: Vec<C64> = self.terms.iter().map(|(_, a)| *a).collect();
        let n = v.len();
        let rho = Mat::from_fn(n, n, |i, j| v[i] * v[j].conj());
        Density {
            modes: self.modes,
            basis,
            rho,
        }
    }
}

/// A density matrix over an explicit list of occupations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Density {
    pub modes: usize,
    pub basis: Vec<Config>,
    #[serde(with = "crate::circuit::cmat")]
    pub rho: Mat,
}

impl Density {
    /// Trace.
    pub fn trace(&self) -> f64 {
        self.rho.trace().re
    }
    /// Normalised copy (trace 1).
    pub fn normalized(&self) -> Density {
        let t = self.trace();
        Density {
            modes: self.modes,
            basis: self.basis.clone(),
            rho: &self.rho / C64::new(t, 0.0),
        }
    }
    /// Diagonal: probability of each occupation.
    pub fn probabilities(&self) -> Vec<(Config, f64)> {
        self.basis
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), self.rho[(i, i)].re))
            .collect()
    }
    /// `<psi| rho |psi>` for a ket over the same modes (the squared fidelity
    /// when `psi` is normalised and `rho` has unit trace).
    pub fn expectation(&self, psi: &Ket) -> f64 {
        let idx: HashMap<&Config, usize> =
            self.basis.iter().enumerate().map(|(i, c)| (c, i)).collect();
        let mut v: Vec<(usize, C64)> = vec![];
        for (c, a) in &psi.terms {
            if let Some(&i) = idx.get(c) {
                v.push((i, *a));
            }
        }
        let mut s = ZERO;
        for &(i, a) in &v {
            for &(j, b) in &v {
                s += a.conj() * self.rho[(i, j)] * b;
            }
        }
        s.re
    }
    /// Fidelity `<psi|rho|psi> / tr(rho)` with a pure state (normalised here).
    pub fn fidelity(&self, psi: &Ket) -> f64 {
        self.expectation(&psi.normalized()) / self.trace()
    }
    /// Eigen-decomposition into weighted kets (weights above `tol`).
    pub fn to_kets(&self, tol: f64) -> Vec<(f64, Ket)> {
        let (w, v) = crate::linalg::hermitian_eig(&self.rho);
        let mut out = vec![];
        for (k, &p) in w.iter().enumerate() {
            if p <= tol {
                continue;
            }
            let mut ket = Ket::new(self.modes);
            for (i, c) in self.basis.iter().enumerate() {
                let a = v[(i, k)];
                if a.norm() > 1e-14 {
                    ket.terms.push((c.clone(), a));
                }
            }
            out.push((p, ket));
        }
        out
    }
    /// Reduced state on the listed modes (others traced out).
    pub fn partial_trace(&self, keep: &[usize]) -> Density {
        let chans: Vec<Channel> = (0..self.modes)
            .map(|m| Channel {
                modes: vec![m],
                mask: if keep.contains(&m) {
                    Mask::Keep
                } else {
                    Mask::Trace
                },
            })
            .collect();
        // order of kept modes follows `keep`
        let mut order: Vec<Channel> = keep.iter().map(|&m| chans[m].clone()).collect();
        order.extend(chans.into_iter().filter(|c| !keep.contains(&c.modes[0])));
        measure(self, &order)
            .map(|r| r.state)
            .unwrap_or_else(|_| self.clone())
    }
}

/// Output state of a pure input through a unitary `u`, restricted to the
/// photon-number sectors of the input (for a lossy `u` this is the
/// unnormalised no-loss component).
pub fn evolve_ket(u: &Mat, input: &Ket) -> Ket {
    let m_out = u.nrows();
    let mut acc: HashMap<usize, (Vec<Config>, Vec<C64>)> = HashMap::new();
    for (c, a) in &input.terms {
        let n: usize = c.iter().sum();
        let (cfg, amps) = slos_amplitudes(u, c);
        let e = acc
            .entry(n)
            .or_insert_with(|| (cfg, vec![ZERO; amps.len()]));
        for (x, y) in e.1.iter_mut().zip(&amps) {
            *x += a * y;
        }
    }
    let mut keys: Vec<usize> = acc.keys().copied().collect();
    keys.sort();
    let mut out = Ket::new(m_out);
    for n in keys {
        let (cfg, amps) = acc.remove(&n).unwrap();
        for (t, a) in cfg.into_iter().zip(amps) {
            if a.norm_sqr() > 1e-28 {
                out.terms.push((t, a));
            }
        }
    }
    out
}

/// Propagate a density matrix through a (possibly lossy) transfer matrix
/// `t`. A unitary `t` keeps the state pure per input eigenvector; a lossy one
/// is dilated (`2n` modes) and the loss modes are traced out.
pub fn evolve(t: &Mat, input: &Density) -> Result<Density> {
    let n_in = t.ncols();
    if input.modes != n_in {
        return Err(Error::Invalid(format!(
            "state has {} modes but the circuit has {} inputs",
            input.modes, n_in
        )));
    }
    let kets = input.to_kets(1e-14);
    let unitary = t.is_square() && is_unitary(t, 1e-10);
    let u = if unitary { t.clone() } else { dilate(t)? };
    // output modes of the circuit; the rest of the dilation is environment
    let n_sys = t.nrows();
    let n_tot = u.nrows();
    let nmax = kets.iter().map(|(_, k)| k.max_photons()).max().unwrap_or(0);
    let basis = configs_upto(n_sys, nmax);
    let index: HashMap<Config, usize> = basis
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), i))
        .collect();
    let mut rho = Mat::zeros(basis.len(), basis.len());
    for (w, ket) in kets {
        // pad the input with vacuum in the extra (loss) modes
        let mut padded = Ket::new(n_tot);
        for (c, a) in &ket.terms {
            let mut cc = c.clone();
            cc.resize(n_tot, 0);
            padded.terms.push((cc, *a));
        }
        let out = evolve_ket(&u, &padded);
        // group by the loss-mode part
        let mut groups: HashMap<Config, Vec<(usize, C64)>> = HashMap::new();
        for (c, a) in out.terms {
            let sys: Config = c[..n_sys].to_vec();
            let env: Config = c[n_sys..].to_vec();
            groups.entry(env).or_default().push((index[&sys], a));
        }
        for (_, v) in groups {
            for &(i, a) in &v {
                for &(j, b) in &v {
                    rho[(i, j)] += a * b.conj() * w;
                }
            }
        }
    }
    // drop basis states that never appear
    let keep: Vec<usize> = (0..basis.len())
        .filter(|&i| rho[(i, i)].re > 1e-15)
        .collect();
    let rho_k = crate::linalg::submatrix(&rho, &keep, &keep);
    Ok(Density {
        modes: n_sys,
        basis: keep.iter().map(|&i| basis[i].clone()).collect(),
        rho: rho_k,
    })
}

/// Output distribution of the input occupation `s` through `t`: every
/// detected occupation of the output modes with its probability (lost
/// photons summed over when `t` is lossy). Probabilities below `tol` are
/// dropped.
pub fn distribution(t: &Mat, s: &[usize], tol: f64) -> Result<Vec<(Config, f64)>> {
    if t.is_square() && is_unitary(t, 1e-10) {
        let (cfg, amps) = slos_amplitudes(t, s);
        let mut out: Vec<(Config, f64)> = cfg
            .into_iter()
            .zip(amps)
            .map(|(c, a)| (c, a.norm_sqr()))
            .filter(|(_, p)| *p > tol)
            .collect();
        out.sort_by(|a, b| b.0.cmp(&a.0));
        return Ok(out);
    }
    let u = dilate(t)?;
    let n_sys = t.nrows();
    let mut sp = s.to_vec();
    sp.resize(u.ncols(), 0);
    let (cfg, amps) = slos_amplitudes(&u, &sp);
    let mut acc: HashMap<Config, f64> = HashMap::new();
    for (c, a) in cfg.iter().zip(&amps) {
        *acc.entry(c[..n_sys].to_vec()).or_insert(0.0) += a.norm_sqr();
    }
    let mut out: Vec<(Config, f64)> = acc.into_iter().filter(|(_, p)| *p > tol).collect();
    out.sort_by(|a, b| {
        let (sa, sb): (usize, usize) = (a.0.iter().sum(), b.0.iter().sum());
        sa.cmp(&sb).then(b.0.cmp(&a.0))
    });
    Ok(out)
}

/// Probabilities of the outcomes in which every photon is detected (no loss
/// event), straight from `t` without a dilation: valid for any matrix,
/// including data that are slightly non-passive from numerical error (the
/// probabilities then do not add up to at most 1).
pub fn distribution_no_loss(t: &Mat, s: &[usize], tol: f64) -> Result<Vec<(Config, f64)>> {
    let (cfg, amps) = slos_amplitudes(t, s);
    let mut out: Vec<(Config, f64)> = cfg
        .into_iter()
        .zip(amps)
        .map(|(c, a)| (c, a.norm_sqr()))
        .filter(|(_, p)| *p > tol)
        .collect();
    out.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(out)
}

/// Output distribution computed with one permanent per outcome (the
/// reference for [`distribution`], and the form the GPU batches).
pub fn distribution_permanents(t: &Mat, s: &[usize], tol: f64) -> Result<Vec<(Config, f64)>> {
    let n: usize = s.iter().sum();
    if !(t.is_square() && is_unitary(t, 1e-10)) {
        return Err(Error::Invalid(
            "distribution_permanents needs a unitary".into(),
        ));
    }
    let outs = configs(t.nrows(), n);
    let p: Vec<f64> = outs.par_iter().map(|o| probability(t, s, o)).collect();
    Ok(outs.into_iter().zip(p).filter(|(_, p)| *p > tol).collect())
}

/// What happens to an output channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mask {
    /// Not measured; kept in the final state (qINTERCONNECT's 100).
    Keep,
    /// Not measured; traced out (qINTERCONNECT's 200).
    Trace,
    /// Detected with outcome `n` (number of photons for an ideal
    /// photon-number-resolving detector, or the outcome of `detector`).
    Detect {
        n: usize,
        #[serde(default)]
        detector: Option<Detector>,
    },
}

impl Mask {
    /// From qINTERCONNECT's integer code: 100 keep, 200 trace, else detect.
    pub fn from_code(code: i64) -> Mask {
        match code {
            100 => Mask::Keep,
            200 => Mask::Trace,
            n => Mask::Detect {
                n: n.max(0) as usize,
                detector: None,
            },
        }
    }
}

/// An output channel: one or more modes seen by one detector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Channel {
    pub modes: Vec<usize>,
    pub mask: Mask,
}

/// One channel per mode from a per-mode mask.
pub fn channels_from_masks(masks: &[Mask]) -> Vec<Channel> {
    masks
        .iter()
        .enumerate()
        .map(|(m, k)| Channel {
            modes: vec![m],
            mask: k.clone(),
        })
        .collect()
}

/// Outcome of [`measure`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Measured {
    /// Probability of the requested outcome (times the input trace).
    pub probability: f64,
    /// Normalised conditional state of the kept modes (channel order, then
    /// mode order within a channel).
    pub state: Density,
}

/// Apply the channel masks to a state: probability of the detection outcome
/// and conditional state of the kept channels. Modes in no channel are
/// traced out.
pub fn measure(rho: &Density, channels: &[Channel]) -> Result<Measured> {
    let mut role = vec![1u8; rho.modes]; // 0 keep, 1 trace, 2 detect
    let mut kept_modes = vec![];
    for ch in channels {
        for &m in &ch.modes {
            if m >= rho.modes {
                return Err(Error::Invalid(format!(
                    "channel mode {m} out of range ({} modes)",
                    rho.modes
                )));
            }
            match ch.mask {
                Mask::Keep => {
                    role[m] = 0;
                    kept_modes.push(m);
                }
                Mask::Trace => role[m] = 1,
                Mask::Detect { .. } => role[m] = 2,
            }
        }
    }
    // weight of each basis state from the detectors
    let weight = |c: &Config| -> f64 {
        let mut w = 1.0;
        for ch in channels {
            if let Mask::Detect { n, detector } = &ch.mask {
                let tot: usize = ch.modes.iter().map(|&m| c[m]).sum();
                w *= match detector {
                    None => {
                        if tot == *n {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Some(d) => d.p(*n, tot),
                };
                if w == 0.0 {
                    return 0.0;
                }
            }
        }
        w
    };
    let mut groups: HashMap<Config, Vec<(usize, Config, f64)>> = HashMap::new();
    for (i, c) in rho.basis.iter().enumerate() {
        let w = weight(c);
        if w == 0.0 {
            continue;
        }
        let other: Config = (0..rho.modes)
            .filter(|&m| role[m] != 0)
            .map(|m| c[m])
            .collect();
        let kept: Config = kept_modes.iter().map(|&m| c[m]).collect();
        groups.entry(other).or_default().push((i, kept, w));
    }
    let mut kbasis: Vec<Config> = vec![];
    let mut kidx: HashMap<Config, usize> = HashMap::new();
    for v in groups.values() {
        for (_, k, _) in v {
            if !kidx.contains_key(k) {
                kidx.insert(k.clone(), kbasis.len());
                kbasis.push(k.clone());
            }
        }
    }
    // stable order: by photon number then descending lexicographic
    let mut order: Vec<usize> = (0..kbasis.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb): (usize, usize) = (kbasis[a].iter().sum(), kbasis[b].iter().sum());
        sa.cmp(&sb).then(kbasis[b].cmp(&kbasis[a]))
    });
    let kbasis: Vec<Config> = order.iter().map(|&i| kbasis[i].clone()).collect();
    let kidx: HashMap<Config, usize> = kbasis
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), i))
        .collect();
    let mut out = Mat::zeros(kbasis.len(), kbasis.len());
    for v in groups.values() {
        for (i, ki, w) in v {
            for (j, kj, _) in v {
                out[(kidx[ki], kidx[kj])] += rho.rho[(*i, *j)] * *w;
            }
        }
    }
    let p = out.trace().re;
    let state = Density {
        modes: kept_modes.len(),
        basis: kbasis,
        rho: if p > 0.0 { out / C64::new(p, 0.0) } else { out },
    };
    Ok(Measured {
        probability: p,
        state,
    })
}

/// Result of a qINTERCONNECT-style run ([`solve`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveResult {
    pub probability_of_success: f64,
    /// Squared (Jozsa) fidelity `<psi|rho|psi>` with the expected state, if given.
    pub fidelity: Option<f64>,
    /// Root fidelity `sqrt(<psi|rho|psi>)`, the convention of qINTERCONNECT's
    /// `Tr sqrt(rho^1/2 sigma rho^1/2)`.
    pub root_fidelity: Option<f64>,
    pub state: Density,
}

/// Input ket -> circuit -> channel masks -> probability of success, final
/// state and fidelity with an expected ket over the kept channels.
pub fn solve(
    t: &Mat,
    input: &Density,
    channels: &[Channel],
    expected: Option<&Ket>,
) -> Result<SolveResult> {
    let out = evolve(t, input)?;
    let m = measure(&out, channels)?;
    let fid = expected.map(|k| m.state.fidelity(k));
    Ok(SolveResult {
        probability_of_success: m.probability,
        fidelity: fid,
        root_fidelity: fid.map(|f| f.max(0.0).sqrt()),
        state: m.state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::ModeCircuit;

    #[test]
    fn hom_dip() {
        let mut c = ModeCircuit::new(2);
        c.bs(0, 1, 0.5);
        let u = c.transfer(0.0).unwrap();
        assert!(probability(&u, &[1, 1], &[1, 1]) < 1e-15);
        assert!((probability(&u, &[1, 1], &[2, 0]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn slos_matches_permanents() {
        let mut rng = crate::linalg::Rng::new(4);
        let u = crate::linalg::haar_unitary(6, &mut rng);
        for s in [
            vec![1, 1, 1, 0, 0, 0],
            vec![2, 0, 1, 0, 1, 0],
            vec![0, 3, 0, 0, 0, 1],
        ] {
            let a = distribution(&u, &s, -1.0).unwrap();
            let b = distribution_permanents(&u, &s, -1.0).unwrap();
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x.0, y.0);
                assert!((x.1 - y.1).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn loss_channel_binomial() {
        // one mode, three photons, transmission 0.6: binomial photon number
        let t = Mat::from_element(1, 1, C64::new(0.6f64.sqrt(), 0.0));
        let d = distribution(&t, &[3], 0.0).unwrap();
        for (c, p) in d {
            let k = c[0];
            let exact =
                crate::linalg::binomial(3, k) * 0.6f64.powi(k as i32) * 0.4f64.powi(3 - k as i32);
            assert!((p - exact).abs() < 1e-12, "k={k}: {p} vs {exact}");
        }
        let rho = evolve(&t, &Ket::basis(&[3]).density()).unwrap();
        assert!((rho.trace() - 1.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod slos_tests {
    use super::*;
    #[test]
    fn ranked_walk_matches_ranks() {
        let binom = binom_table(20);
        for (m, k) in [(2, 3), (4, 3), (5, 4), (6, 1), (3, 0)] {
            let cfg = configs_ranked(m, k, &binom);
            for (i, c) in cfg.iter().enumerate() {
                assert_eq!(rank(c, &binom), i);
            }
        }
        let mut rng = crate::linalg::Rng::new(12);
        let u = crate::linalg::haar_unitary(7, &mut rng);
        let s = [1, 0, 2, 1, 0, 0, 1];
        let p = slos_probabilities(&u, &s);
        let d = distribution_permanents(&u, &s, -1.0).unwrap();
        let cfg = configs_ranked(7, 5, &binom_table(13));
        for (c, q) in d {
            let r = cfg.iter().position(|x| *x == c).unwrap();
            assert!((p[r] - q).abs() < 1e-13);
        }
    }
}
