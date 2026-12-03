//! Differentiable Fock layer.
//!
//! * [`recurrence`]: Fock amplitudes of a Bargmann function
//!   `F(z) = c exp(z^T A z / 2 + b^T z)` in a box of cutoffs, by
//!   `F_{n+e_i} = (b_i F_n + sum_j A_ij sqrt(n_j) F_{n-e_j}) / sqrt(n_i + 1)`.
//!   Its gradient needs no extra cutoff: `dF/db_i = z_i F` and
//!   `dF/dA_ij = z_i z_j F / 2` give `dF_n/db_i = sqrt(n_i) F_{n-e_i}` and
//!   `dF_n/dA_ij = sqrt(n_i (n_j - delta_ij)) F_{n-e_i-e_j} / 2`, both from
//!   amplitudes already in the box.
//! * [`fock_ket`], [`fock_dm`]: state vectors of pure Gaussian states and
//!   density matrices of mixed ones (the density matrix is the recurrence
//!   on `2m` indices).
//! * [`heralded`]: photon-number heralding with the exact heralding
//!   probability (from the herald modes' reduced state, not from the
//!   truncated amplitudes) and the fidelity of the
//!   heralded state with a target; exact whenever the cutoffs hold the
//!   target.
//! * [`loop_hafnian`], [`permanent`]: with gradients from their minors.
//! * [`transition_amplitudes`] and [`gate_figures`]: photons through a
//!   lossy linear-optical circuit and the success probability and process
//!   fidelity of a post-selected gate.

use super::gaussian::{GState, bargmann_dm, bargmann_ket, reduce};
use super::{Tape, Var};
use crate::hafnian::loop_hafnian as lhaf;
use crate::linalg::occupation_factorial;
use crate::permanent::permanent as perm;
use crate::{C64, Error, Mat, Result};
use rayon::prelude::*;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Largest number of amplitudes a recurrence may produce.
pub const MAX_AMPLITUDES: usize = 1 << 28;

fn strides(cutoffs: &[usize]) -> Vec<usize> {
    let n = cutoffs.len();
    let mut s = vec![1usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        s[i] = s[i + 1] * cutoffs[i + 1];
    }
    s
}

fn decode(mut f: usize, cutoffs: &[usize], out: &mut [usize]) {
    for i in (0..cutoffs.len()).rev() {
        out[i] = f % cutoffs[i];
        f /= cutoffs[i];
    }
}

fn increment(idx: &mut [usize], cutoffs: &[usize]) {
    let mut k = idx.len();
    while k > 0 {
        k -= 1;
        idx[k] += 1;
        if idx[k] < cutoffs[k] {
            return;
        }
        idx[k] = 0;
    }
}

/// Fock amplitudes `F_n` of `F(z) = c exp(z^T A z / 2 + b^T z)` for
/// `0 <= n_i < cutoffs[i]`, flattened row-major (last index fastest) into a
/// column. `A`: `n x n` symmetric, `b`: `n x 1`, `c`: scalar.
pub fn recurrence(t: &Tape, a: Var, b: Var, c: Var, cutoffs: &[usize]) -> Result<Var> {
    let n = cutoffs.len();
    if t.shape(a) != (n, n) || t.shape(b) != (n, 1) || t.shape(c) != (1, 1) {
        return Err(Error::Invalid(
            "recurrence: A must be n x n, b n x 1, c 1 x 1 for n cutoffs".into(),
        ));
    }
    if cutoffs.contains(&0) {
        return Err(Error::Invalid("recurrence: cutoffs must be >= 1".into()));
    }
    let total = cutoffs
        .iter()
        .try_fold(1usize, |acc, &k| acc.checked_mul(k))
        .filter(|&x| x <= MAX_AMPLITUDES)
        .ok_or_else(|| Error::Invalid("recurrence: too many amplitudes".into()))?;
    let (av, bv, cv) = (t.value(a), t.value(b), t.scalar(c));
    if cv == ZERO {
        return Err(Error::Numerical("recurrence: c = 0".into()));
    }
    let st = strides(cutoffs);
    let maxc = *cutoffs.iter().max().unwrap();
    let sq: Vec<f64> = (0..=maxc).map(|k| (k as f64).sqrt()).collect();
    let isq: Vec<f64> = sq
        .iter()
        .map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 })
        .collect();
    let af: Vec<C64> = (0..n * n).map(|k| av[(k / n, k % n)]).collect();
    let bf: Vec<C64> = (0..n).map(|i| bv[(i, 0)]).collect();
    let mut psi = vec![ZERO; total];
    psi[0] = cv;
    // Rows along the last mode (stride 1): with an earlier index nonzero the
    // pivot i is the first of those, fixed along the row, and every entry
    // reads earlier rows only; the row with all earlier indices zero pivots
    // on the last mode itself.
    let last = n - 1;
    let cl = cutoffs[last];
    let rows = total / cl;
    let mut idx = vec![0usize; n]; // idx[last] unused
    for row in 0..rows {
        if row > 0 {
            increment(&mut idx[..last], &cutoffs[..last]);
        }
        let base = row * cl;
        match (0..last).find(|&i| idx[i] > 0) {
            None => {
                // pivot on the last mode: psi[k] = (b psi[k-1] + a sqrt(k-1) psi[k-2]) / sqrt(k)
                let (bl, al) = (bf[last], af[last * n + last]);
                for k in 1..cl {
                    let mut acc = bl * psi[base + k - 1];
                    if k >= 2 {
                        acc += al * (sq[k - 1] * psi[base + k - 2]);
                    }
                    psi[base + k] = acc * isq[k];
                }
            }
            Some(i) => {
                let arow = &af[i * n..(i + 1) * n];
                let (bi, scale) = (bf[i], isq[idx[i]]);
                let src = base - st[i];
                // the earlier modes' terms: fixed coefficients along the row
                let mut terms: Vec<(usize, C64)> = Vec::with_capacity(last);
                for j in 0..last {
                    let nj = idx[j] - usize::from(i == j);
                    if nj > 0 {
                        terms.push((src - st[j], arow[j] * sq[nj]));
                    }
                }
                let al = arow[last];
                for k in 0..cl {
                    let mut acc = bi * psi[src + k];
                    for &(o, c) in &terms {
                        acc += c * psi[o + k];
                    }
                    if k >= 1 {
                        acc += al * (sq[k] * psi[src + k - 1]);
                    }
                    psi[base + k] = acc * scale;
                }
            }
        }
    }
    // one copy of the amplitudes, shared by the tape and the backward closure
    let value = std::rc::Rc::new(Mat::from_vec(total, 1, psi));
    let held = value.clone();
    let cutoffs = cutoffs.to_vec();
    Ok(t.push_op_shared(value, &[a, b, c], move |g| {
        let psi = held.as_slice();
        let chunk = (total / (rayon::current_num_threads() * 4)).max(4096);
        let starts: Vec<usize> = (0..total).step_by(chunk).collect();
        let parts: Vec<(Mat, Mat, C64)> = starts
            .par_iter()
            .map(|&start| {
                let end = (start + chunk).min(total);
                let mut ga = Mat::zeros(n, n);
                let mut gb = Mat::zeros(n, 1);
                let mut gc = ZERO;
                let mut idx = vec![0usize; n];
                decode(start, &cutoffs, &mut idx);
                for f in start..end {
                    if f > start {
                        increment(&mut idx, &cutoffs);
                    }
                    let gf = g[(f, 0)];
                    if gf == ZERO {
                        continue;
                    }
                    gc += (psi[f] / cv).conj() * gf;
                    for i in 0..n {
                        if idx[i] == 0 {
                            continue;
                        }
                        let fi = f - st[i];
                        gb[(i, 0)] += (psi[fi] * sq[idx[i]]).conj() * gf;
                        for j in 0..n {
                            let nj = idx[j] - usize::from(i == j);
                            if nj > 0 {
                                ga[(i, j)] +=
                                    (psi[fi - st[j]] * (0.5 * sq[idx[i]] * sq[nj])).conj() * gf;
                            }
                        }
                    }
                }
                (ga, gb, Mat::from_element(1, 1, gc)[(0, 0)])
            })
            .collect();
        let mut ga = Mat::zeros(n, n);
        let mut gb = Mat::zeros(n, 1);
        let mut gc = ZERO;
        for (x, y, z) in parts {
            ga += x;
            gb += y;
            gc += z;
        }
        vec![ga, gb, Mat::from_element(1, 1, gc)]
    }))
}

/// Gradient of a recurrence slice with respect to `(A, b, c)`, from the
/// upstream gradients of the returned entries.
pub type SliceGrad = Box<dyn Fn(&[C64]) -> Result<(Mat, Vec<C64>, C64)>>;

/// An accelerator for the recurrence: evaluates the box, returns the entries
/// at the requested flat indices, and a closure for the backward pass.
/// `lightsim-quantum-cuda` provides one for NVIDIA GPUs.
pub trait RecurrenceBackend {
    /// Amplitudes at `idx` (flat row-major) of the box `cutoffs`.
    fn slice(
        &self,
        a: &Mat,
        b: &[C64],
        c: C64,
        cutoffs: &[usize],
        idx: &[usize],
    ) -> Result<(Vec<C64>, SliceGrad)>;
    /// Short name (shown by `lightsim quantum info` and the tests).
    fn name(&self) -> String;
}

thread_local! {
    static BACKEND: std::cell::RefCell<Option<(std::rc::Rc<dyn RecurrenceBackend>, usize)>> =
        const { std::cell::RefCell::new(None) };
}

/// Use `backend` for recurrences of at least `min_amplitudes` amplitudes on
/// this thread (`None`: CPU only).
pub fn set_recurrence_backend(
    backend: Option<std::rc::Rc<dyn RecurrenceBackend>>,
    min_amplitudes: usize,
) {
    BACKEND.with(|b| *b.borrow_mut() = backend.map(|x| (x, min_amplitudes)));
}

/// Name of the recurrence backend in use on this thread, if any.
pub fn recurrence_backend() -> Option<String> {
    BACKEND.with(|b| b.borrow().as_ref().map(|(x, _)| x.name()))
}

/// The amplitudes at flat row-major indices `idx` of the recurrence box (a
/// column), on the registered backend when the box is large enough, else on
/// the CPU. Gradients as [`recurrence`].
pub fn recurrence_take(
    t: &Tape,
    a: Var,
    b: Var,
    c: Var,
    cutoffs: &[usize],
    idx: &[usize],
) -> Result<Var> {
    let total: usize = cutoffs.iter().product();
    let be = BACKEND.with(|x| {
        x.borrow()
            .as_ref()
            .filter(|(_, min)| total >= *min)
            .map(|(b, _)| b.clone())
    });
    let Some(be) = be else {
        let v = recurrence(t, a, b, c, cutoffs)?;
        return Ok(t.take(v, idx));
    };
    let n = cutoffs.len();
    if t.shape(a) != (n, n) || t.shape(b) != (n, 1) || t.shape(c) != (1, 1) {
        return Err(Error::Invalid(
            "recurrence_take: A must be n x n, b n x 1, c 1 x 1".into(),
        ));
    }
    let bv: Vec<C64> = t.value(b).iter().copied().collect();
    let (vals, grad) = be.slice(&t.value(a), &bv, t.scalar(c), cutoffs, idx)?;
    let value = Mat::from_column_slice(vals.len(), 1, &vals);
    Ok(t.push_op(value, &[a, b, c], move |g| {
        let gs: Vec<C64> = g.iter().copied().collect();
        match grad(&gs) {
            Ok((ga, gb, gc)) => vec![
                ga,
                Mat::from_column_slice(n, 1, &gb),
                Mat::from_element(1, 1, gc),
            ],
            Err(e) => panic!("recurrence backend gradient failed: {e}"),
        }
    }))
}

/// State vector of a pure Gaussian state in the box `cutoffs` (one per
/// mode), flattened row-major. The global phase makes `<0|psi>` positive.
pub fn fock_ket(t: &Tape, s: &GState, cutoffs: &[usize]) -> Result<Var> {
    if cutoffs.len() != s.m {
        return Err(Error::Invalid("fock_ket: one cutoff per mode".into()));
    }
    let (a, b, c) = bargmann_ket(t, s)?;
    recurrence(t, a, b, c, cutoffs)
}

/// Density matrix `rho[n, k] = <n|rho|k>` (`N x N`, `N = prod cutoffs`,
/// row-major multi-indices) of any Gaussian state.
pub fn fock_dm(t: &Tape, s: &GState, cutoffs: &[usize]) -> Result<Var> {
    if cutoffs.len() != s.m {
        return Err(Error::Invalid("fock_dm: one cutoff per mode".into()));
    }
    let (a, b, c) = bargmann_dm(t, s)?;
    let cc: Vec<usize> = cutoffs.iter().chain(cutoffs.iter()).copied().collect();
    let v = recurrence(t, a, b, c, &cc)?;
    let n: usize = cutoffs.iter().product();
    Ok(t.reshape(v, n, n))
}

/// Flat indices of the signal box with the herald modes fixed.
fn herald_indices(
    cutoffs: &[usize],
    herald: &[(usize, usize)],
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let m = cutoffs.len();
    for &(i, n) in herald {
        if i >= m || n >= cutoffs[i] {
            return Err(Error::Invalid(format!(
                "herald ({i}, {n}) outside the modes or the cutoff"
            )));
        }
    }
    let signal: Vec<usize> = (0..m)
        .filter(|i| !herald.iter().any(|h| h.0 == *i))
        .collect();
    let sc: Vec<usize> = signal.iter().map(|&i| cutoffs[i]).collect();
    let st = strides(cutoffs);
    let base: usize = herald.iter().map(|&(i, n)| n * st[i]).sum();
    let ns: usize = sc.iter().product();
    let mut idx = vec![0usize; signal.len()];
    let mut out = Vec::with_capacity(ns);
    for f in 0..ns {
        if f > 0 {
            increment(&mut idx, &sc);
        }
        out.push(
            base + signal
                .iter()
                .zip(&idx)
                .map(|(&i, &k)| k * st[i])
                .sum::<usize>(),
        );
    }
    Ok((out, signal, sc))
}

/// Unnormalised state vector of the signal modes after the herald modes
/// were found with the given photon numbers (`(mode, n)` pairs). Returns the
/// vector (row-major over the remaining modes, in order) and their cutoffs.
pub fn herald_ket(
    t: &Tape,
    psi: Var,
    cutoffs: &[usize],
    herald: &[(usize, usize)],
) -> Result<(Var, Vec<usize>)> {
    let (idx, _, sc) = herald_indices(cutoffs, herald)?;
    Ok((t.take(psi, &idx), sc))
}

/// Unnormalised density matrix of the signal modes after heralding.
pub fn herald_dm(
    t: &Tape,
    rho: Var,
    cutoffs: &[usize],
    herald: &[(usize, usize)],
) -> Result<(Var, Vec<usize>)> {
    let (idx, _, sc) = herald_indices(cutoffs, herald)?;
    Ok((t.gather(rho, &idx, &idx), sc))
}

/// Result of [`heralded`].
pub struct Heralded {
    /// Probability of the herald pattern (exact, no truncation).
    pub probability: Var,
    /// Fidelity of the heralded state with the target.
    pub fidelity: Var,
    /// Unnormalised heralded state: a column for a pure state, a matrix
    /// otherwise.
    pub state: Var,
    /// True when `state` is a state vector (`pure = true` was asked for).
    pub pure: bool,
}

/// Herald `herald` (`(mode, photons)` pairs) on a Gaussian state and compare
/// the state of the other modes with `target` (a normalised column in the
/// box `signal_cutoffs`, one cutoff per remaining mode, in order).
///
/// Probability: the photon-number probability of the herald pattern in the
/// herald modes' reduced state (exact: from that state's own density matrix
/// in the box `n_h + 1`, not from the truncated signal amplitudes). Fidelity: `<t|rho_S|t> / P`, exact
/// because the target lies in the box.
///
/// `pure = false` (the safe choice) goes through the density matrix (cost:
/// the square of the product of the cutoffs). `pure = true` goes through the
/// state vector (the product of the cutoffs) and errors if the state is
/// mixed; its gradient is exact only along parameter changes that keep the
/// state pure (squeezers, displacements, unitary interferometers). A lossy
/// direction (any perturbation of a transfer matrix that is not unitary,
/// such as the entries of an S-matrix from a simulation) changes the state
/// at first order through its ket-bra coupling, which the state vector
/// does not have: use `pure = false` for gradients with respect to such
/// matrices.
pub fn heralded(
    t: &Tape,
    s: &GState,
    herald: &[(usize, usize)],
    target: &Mat,
    signal_cutoffs: &[usize],
    pure: bool,
) -> Result<Heralded> {
    let m = s.m;
    let hmodes: Vec<usize> = herald.iter().map(|h| h.0).collect();
    let signal: Vec<usize> = (0..m).filter(|i| !hmodes.contains(i)).collect();
    if signal.len() != signal_cutoffs.len() {
        return Err(Error::Invalid(
            "heralded: one cutoff per signal mode".into(),
        ));
    }
    let ns: usize = signal_cutoffs.iter().product();
    if target.shape() != (ns, 1) {
        return Err(Error::Invalid(format!(
            "heralded: target must have {ns} entries"
        )));
    }
    let mut cutoffs = vec![0usize; m];
    for (k, &i) in signal.iter().enumerate() {
        cutoffs[i] = signal_cutoffs[k];
    }
    for &(i, n) in herald {
        cutoffs[i] = n + 1;
    }
    // exact herald probability: the last diagonal element of the herald
    // modes' reduced density matrix in the box n_h + 1 (the recurrence costs
    // prod (n_h + 1)^2 amplitudes, far less than the loop hafnian's minors)
    let hstate = reduce(t, s, &hmodes);
    let hcut: Vec<usize> = herald.iter().map(|h| h.1 + 1).collect();
    let rho_h = fock_dm(t, &hstate, &hcut)?;
    let last = hcut.iter().product::<usize>() - 1;
    let prob = t.re(t.gather(rho_h, &[last], &[last]));
    let th = target.adjoint();
    let (sidx, _, _) = herald_indices(&cutoffs, herald)?;
    let (num, state) = if pure {
        let (a, b, c) = bargmann_ket(t, s)?;
        let v = recurrence_take(t, a, b, c, &cutoffs, &sidx)?;
        (t.abs2(t.lmul_const(&th, v)), v)
    } else {
        // density-matrix box (ket, bra); only the heralded block is taken
        let (a, b, c) = bargmann_dm(t, s)?;
        let cc: Vec<usize> = cutoffs.iter().chain(cutoffs.iter()).copied().collect();
        let nn: usize = cutoffs.iter().product();
        let flat: Vec<usize> = sidx
            .iter()
            .flat_map(|&k| sidx.iter().map(move |&l| k * nn + l))
            .collect();
        let v = recurrence_take(t, a, b, c, &cc, &flat)?;
        let r = t.reshape(v, sidx.len(), sidx.len());
        (t.re(t.rmul_const(t.lmul_const(&th, r), target)), r)
    };
    let fid = t.div(num, prob);
    Ok(Heralded {
        probability: prob,
        fidelity: t.re(fid),
        state,
        pure,
    })
}

/// Fidelity `|<t|psi>|^2 / <psi|psi>` of an unnormalised state vector with a
/// normalised target.
pub fn ket_fidelity(t: &Tape, psi: Var, target: &Mat) -> Var {
    let ov = t.abs2(t.lmul_const(&target.adjoint(), psi));
    let nrm = t.re(t.sum(t.abs2(psi)));
    t.re(t.div(ov, nrm))
}

/// Fidelity `<t|rho|t> / Tr(rho)` of an unnormalised density matrix.
pub fn dm_fidelity(t: &Tape, rho: Var, target: &Mat) -> Var {
    let num = t.re(t.rmul_const(t.lmul_const(&target.adjoint(), rho), target));
    let tr = t.re(t.trace(rho));
    t.re(t.div(num, tr))
}

fn without(n: usize, skip: &[usize]) -> Vec<usize> {
    (0..n).filter(|i| !skip.contains(i)).collect()
}

/// Loop hafnian of a symmetric matrix, with the gradient from its minors:
/// `d lhaf / dA_ii = lhaf(A without i)`, `d lhaf / dA_ij = lhaf(A without
/// i, j)` (split between `A_ij` and `A_ji`). The minors are computed only if
/// the gradient is asked for.
pub fn loop_hafnian(t: &Tape, a: Var) -> Var {
    let av = t.val(a);
    let n = av.nrows();
    let v = if n == 0 { ONE } else { lhaf(&av) };
    t.push_op(Mat::from_element(1, 1, v), &[a], move |g| {
        vec![&lhaf_minors(&av).map(|z| z.conj()) * g[(0, 0)]]
    })
}

/// `d lhaf(A) / dA`: the loop hafnians of the minors (diagonal: one row and
/// column removed; off-diagonal: two, split between `A_ij` and `A_ji`).
fn lhaf_minors(a: &Mat) -> Mat {
    let n = a.nrows();
    let sub = |rows: &[usize]| -> C64 {
        if rows.is_empty() {
            ONE
        } else {
            lhaf(&crate::linalg::submatrix(a, rows, rows))
        }
    };
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
    let vals: Vec<C64> = pairs
        .par_iter()
        .map(|&(i, j)| {
            if i == j {
                sub(&without(n, &[i]))
            } else {
                sub(&without(n, &[i, j])) * 0.5
            }
        })
        .collect();
    let mut d = Mat::zeros(n, n);
    for (&(i, j), x) in pairs.iter().zip(vals) {
        d[(i, j)] = x;
        d[(j, i)] = x;
    }
    d
}

/// `d perm(A) / dA_ij = perm(A without row i, column j)` for every entry.
fn perm_minors(a: &Mat) -> Mat {
    let n = a.nrows();
    let cells: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
    let vals: Vec<C64> = cells
        .par_iter()
        .map(|&(i, j)| {
            if n == 1 {
                ONE
            } else {
                perm(&crate::linalg::submatrix(
                    a,
                    &without(n, &[i]),
                    &without(n, &[j]),
                ))
            }
        })
        .collect();
    Mat::from_fn(n, n, |i, j| vals[i * n + j])
}

/// Permanent of a square matrix with the gradient `d perm / dA_ij =
/// perm(A without row i, column j)` (computed only if asked for).
pub fn permanent(t: &Tape, a: Var) -> Var {
    let av = t.val(a);
    let v = if av.nrows() == 0 { ONE } else { perm(&av) };
    t.push_op(Mat::from_element(1, 1, v), &[a], move |g| {
        vec![&perm_minors(&av).map(|z| z.conj()) * g[(0, 0)]]
    })
}

fn repeat(occ: &[usize]) -> Vec<usize> {
    occ.iter()
        .enumerate()
        .flat_map(|(i, &k)| std::iter::repeat_n(i, k))
        .collect()
}

/// Amplitudes `<out|U|in>` of photons through a (lossy, rectangular)
/// linear-optical transfer matrix `T` (`M_out x M_in`): entry `(o, i)` is
/// `perm(T[out_o, in_i]) / sqrt(prod in_i! prod out_o!)` with rows and
/// columns repeated by occupation (zero when the photon numbers differ).
/// With loss these are the amplitudes of the events in which no photon is
/// lost, which is what a post-selected or heralded gate keeps.
pub fn transition_amplitudes(
    t: &Tape,
    tm: Var,
    inputs: &[Vec<usize>],
    outputs: &[Vec<usize>],
) -> Result<Var> {
    let tv = t.value(tm);
    let (r, c) = tv.shape();
    if inputs.iter().any(|x| x.len() != c) || outputs.iter().any(|x| x.len() != r) {
        return Err(Error::Invalid(
            "transition_amplitudes: patterns must match the matrix's columns (inputs) and rows (outputs)"
                .into(),
        ));
    }
    let mut value = Mat::zeros(outputs.len(), inputs.len());
    let mut terms = vec![];
    for (o, out) in outputs.iter().enumerate() {
        for (i, inp) in inputs.iter().enumerate() {
            let (rows, cols) = (repeat(out), repeat(inp));
            if rows.len() != cols.len() {
                continue;
            }
            let norm = 1.0 / (occupation_factorial(out) * occupation_factorial(inp)).sqrt();
            let sub = crate::linalg::submatrix(&tv, &rows, &cols);
            value[(o, i)] = if rows.is_empty() { ONE } else { perm(&sub) } * norm;
            if !rows.is_empty() {
                terms.push((o, i, rows, cols, sub, norm));
            }
        }
    }
    Ok(t.push_op(value, &[tm], move |g| {
        let mut gt = Mat::zeros(r, c);
        for (o, i, rows, cols, sub, norm) in &terms {
            let go = g[(*o, *i)];
            if go == ZERO {
                continue;
            }
            let d = perm_minors(sub) * C64::new(*norm, 0.0);
            for (a, &ra) in rows.iter().enumerate() {
                for (b, &cb) in cols.iter().enumerate() {
                    gt[(ra, cb)] += d[(a, b)].conj() * go;
                }
            }
        }
        vec![gt]
    }))
}

/// Success probability `Tr(G^H G) / d` and process fidelity
/// `|Tr(U^H G)|^2 / (d Tr(G^H G))` of a post-selected gate whose logical
/// amplitude matrix is `G` (`d x d`), against the target unitary `U`.
pub fn gate_figures(t: &Tape, g: Var, target: &Mat) -> Result<(Var, Var)> {
    let d = target.nrows();
    if t.shape(g) != (d, d) {
        return Err(Error::Invalid(
            "gate_figures: G and U differ in shape".into(),
        ));
    }
    let norm = t.re(t.sum(t.abs2(g)));
    let success = t.scale(norm, C64::new(1.0 / d as f64, 0.0));
    let ov = t.abs2(t.trace(t.lmul_const(&target.adjoint(), g)));
    let fid = t.re(t.div(t.scale(ov, C64::new(1.0 / d as f64, 0.0)), norm));
    Ok((success, fid))
}

#[cfg(test)]
mod tests {
    use super::super::check_gradient;
    use super::super::gaussian::*;
    use super::*;
    use crate::linalg::{Rng, annihilation, haar_unitary, random_complex};

    #[test]
    fn single_mode_matches_operator_exponentials() {
        let (r, phi) = (0.6, 0.4);
        let alpha = C64::new(0.5, -0.3);
        let d = 80;
        let a = annihilation(d);
        let ad = a.adjoint();
        let z = C64::from_polar(r, phi);
        let s_op = ((&a * &a) * z.conj() - (&ad * &ad) * z) * C64::new(0.5, 0.0);
        let d_op = &ad * alpha - &a * alpha.conj();
        let mut vac = Mat::zeros(d, 1);
        vac[(0, 0)] = ONE;
        let brute = d_op.exp() * (s_op.exp() * vac);
        let t = Tape::new();
        let s = GState::vacuum(&t, 1);
        let (rv, pv) = (t.real(r), t.real(phi));
        let s = squeeze(&t, &s, 0, rv, pv).unwrap();
        let al = t.complex(alpha);
        let s = displace(&t, &s, 0, al);
        let k = 25;
        let psi = t.value(fock_ket(&t, &s, &[k]).unwrap());
        let b = brute.rows(0, k).into_owned();
        let ov = (b.adjoint() * &psi)[(0, 0)];
        let ph = ov / ov.norm();
        let err = (&b * ph - &psi).norm();
        assert!(err < 1e-10, "{err}");
    }

    fn moments_from_dm(rho: &Mat, cut: &[usize]) -> (Mat, Mat, Vec<C64>) {
        let m = cut.len();
        let st = strides(cut);
        let nn: usize = cut.iter().product();
        let ops: Vec<Mat> = (0..m)
            .map(|j| {
                let mut a = Mat::zeros(nn, nn);
                let mut idx = vec![0; m];
                for f in 0..nn {
                    decode(f, cut, &mut idx);
                    if idx[j] > 0 {
                        a[(f - st[j], f)] = C64::new((idx[j] as f64).sqrt(), 0.0);
                    }
                }
                a
            })
            .collect();
        let ev = |o: &Mat| (rho * o).trace();
        let beta: Vec<C64> = ops.iter().map(ev).collect();
        let n = Mat::from_fn(m, m, |i, j| {
            ev(&(ops[i].adjoint() * &ops[j])) - beta[i].conj() * beta[j]
        });
        let mm = Mat::from_fn(m, m, |i, j| ev(&(&ops[i] * &ops[j])) - beta[i] * beta[j]);
        (n, mm, beta)
    }

    fn two_mode(t: &Tape, lossy: bool) -> GState {
        let s = GState::vacuum(t, 2);
        let (r0, p0, r1, p1) = (t.real(0.3), t.real(0.2), t.real(0.25), t.real(-0.5));
        let s = squeeze(t, &s, 0, r0, p0).unwrap();
        let s = squeeze(t, &s, 1, r1, p1).unwrap();
        let al = t.complex(C64::new(0.2, 0.1));
        let s = displace(t, &s, 1, al);
        let mut rng = Rng::new(4);
        let u = haar_unitary(2, &mut rng);
        let tm = t.var(if lossy { u * C64::new(0.8, 0.0) } else { u });
        passive(t, &s, &[0, 1], tm, 0.0).unwrap()
    }

    #[test]
    fn ket_and_dm_reproduce_gaussian_moments() {
        for lossy in [false, true] {
            let t = Tape::new();
            let s = two_mode(&t, lossy);
            let cut = [14, 14];
            let rho = if lossy {
                assert!(bargmann_ket(&t, &s).is_err());
                t.value(fock_dm(&t, &s, &cut).unwrap())
            } else {
                let psi = t.value(fock_ket(&t, &s, &cut).unwrap());
                let rho = &psi * psi.adjoint();
                let dm = t.value(fock_dm(&t, &s, &cut).unwrap());
                assert!((&dm - &rho).norm() < 1e-12);
                rho
            };
            assert!((rho.trace().re - 1.0).abs() < 1e-9);
            let (n, mm, b) = moments_from_dm(&rho, &cut);
            let (n0, mm0, b0) = s.to_gaussian(&t).complex_moments();
            assert!((&n - &n0).norm() < 1e-8, "N {lossy}\n{n}\n{n0}");
            assert!((&mm - &mm0).norm() < 1e-8, "M {lossy}");
            for (x, y) in b.iter().zip(&b0) {
                assert!((x - y).norm() < 1e-9);
            }
            // diagonal = photon-number probabilities
            let g = s.to_gaussian(&t);
            for pat in [[0, 0], [1, 2], [3, 1]] {
                let f = pat[0] * cut[1] + pat[1];
                let p = g.pnr_probability(&pat).unwrap();
                assert!((rho[(f, f)].re - p).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn recurrence_gradient() {
        let mut rng = Rng::new(8);
        let x = random_complex(3, 3, &mut rng) * C64::new(0.3, 0.0);
        let a = &x + x.transpose();
        let b = random_complex(3, 1, &mut rng) * C64::new(0.5, 0.0);
        let c = Mat::from_element(1, 1, C64::new(0.7, 0.2));
        let w = random_complex(5 * 4 * 3, 1, &mut rng);
        let f = move |t: &Tape, v: &[Var]| -> Result<Var> {
            // symmetric parametrisation so that perturbations stay symmetric
            let sym = t.add(v[0], t.transpose(v[0]));
            let sym = t.scale(sym, C64::new(0.5, 0.0));
            let psi = recurrence(t, sym, v[1], v[2], &[5, 4, 3])?;
            Ok(t.re(t.sum(t.abs2(t.hadamard_const(psi, &w)))))
        };
        let c = check_gradient(f, &[a, b, c], &[false, false, false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
    }

    fn heralded_circuit(t: &Tape, v: &[Var], lossy: bool) -> Result<GState> {
        // v: [T 3x3, r (real), alpha]
        let s = GState::vacuum(t, 3);
        let z = t.real(0.0);
        let s = squeeze(t, &s, 0, v[1], z)?;
        let r1 = t.real(0.5);
        let s = squeeze(t, &s, 1, r1, z)?;
        let r2 = t.real(-0.4);
        let s = squeeze(t, &s, 2, r2, z)?;
        let s = displace(t, &s, 2, v[2]);
        let s = passive(t, &s, &[0, 1, 2], v[0], 0.0)?;
        if lossy {
            let eta = t.real(0.9);
            loss(t, &s, 1, eta)
        } else {
            Ok(s)
        }
    }

    #[test]
    fn heralded_fidelity_gradients_and_values() {
        let mut rng = Rng::new(21);
        let u = haar_unitary(3, &mut rng);
        let target = {
            // cat-like target in a box of 8
            let v = Mat::from_fn(8, 1, |n, _| {
                if n % 2 == 0 {
                    C64::new(
                        1.2f64.powi(n as i32) / crate::linalg::factorial(n).sqrt(),
                        0.0,
                    )
                } else {
                    ZERO
                }
            });
            let nrm = v.norm();
            v / C64::new(nrm, 0.0)
        };
        for lossy in [false, true] {
            let tg = target.clone();
            let f = move |t: &Tape, v: &[Var]| -> Result<Var> {
                let s = heralded_circuit(t, v, lossy)?;
                let h = heralded(t, &s, &[(1, 2), (2, 1)], &tg, &[8], false)?;
                Ok(t.mul(h.fidelity, t.sqrt(h.probability)))
            };
            let xs = vec![
                u.clone() * C64::new(if lossy { 0.95 } else { 1.0 }, 0.0),
                Mat::from_element(1, 1, C64::new(0.7, 0.0)),
                Mat::from_element(1, 1, C64::new(0.1, 0.2)),
            ];
            let c = check_gradient(f, &xs, &[false, true, false], 1e-6).unwrap();
            assert!(c.max_rel_error < 2e-7, "lossy {lossy}: {c:?}");
            // probability against the truncated amplitudes with a large cutoff
            let t = Tape::new();
            let v: Vec<Var> = xs.iter().map(|x| t.var(x.clone())).collect();
            let s = heralded_circuit(&t, &v, lossy).unwrap();
            let h = heralded(&t, &s, &[(1, 2), (2, 1)], &target, &[8], false).unwrap();
            assert!(!h.pure);
            assert_eq!(
                heralded(&t, &s, &[(1, 2), (2, 1)], &target, &[8], true).is_ok(),
                !lossy
            );
            let big = Mat::from_fn(40, 1, |n, _| if n < 8 { target[(n, 0)] } else { ZERO });
            let h2 = heralded(&t, &s, &[(1, 2), (2, 1)], &big, &[40], !lossy).unwrap();
            let p_trunc = if lossy {
                t.value(h2.state).trace().re
            } else {
                t.value(h2.state).norm_squared()
            };
            let p = t.scalar(h.probability).re;
            assert!((p - p_trunc).abs() < 1e-9 * p, "{p} {p_trunc}");
            assert!((t.scalar(h.fidelity).re - t.scalar(h2.fidelity).re).abs() < 1e-12);
        }
    }

    #[test]
    fn permanent_and_loop_hafnian_gradients() {
        let mut rng = Rng::new(2);
        let a = random_complex(5, 5, &mut rng);
        let f = |t: &Tape, v: &[Var]| -> Result<Var> { Ok(t.abs2(permanent(t, v[0]))) };
        let c = check_gradient(f, std::slice::from_ref(&a), &[false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
        let f = |t: &Tape, v: &[Var]| -> Result<Var> {
            let s = t.scale(t.add(v[0], t.transpose(v[0])), C64::new(0.5, 0.0));
            Ok(t.abs2(loop_hafnian(t, s)))
        };
        let c = check_gradient(f, &[a], &[false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
    }

    #[test]
    fn post_selected_gate_gradient() {
        // KLM-style post-selected CNOT on a lossy 6-mode matrix
        let mut rng = Rng::new(17);
        let tm = haar_unitary(6, &mut rng) * C64::new(0.9, 0.0);
        let basis = |c: usize, x: usize| -> Vec<usize> {
            let mut v = vec![0; 6];
            v[1 + c] = 1;
            v[3 + x] = 1;
            v
        };
        let ins: Vec<Vec<usize>> = (0..4).map(|k| basis(k / 2, k % 2)).collect();
        let outs = ins.clone();
        let mut cnot = Mat::zeros(4, 4);
        for (i, o) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
            cnot[(o, i)] = ONE;
        }
        let f = move |t: &Tape, v: &[Var]| -> Result<Var> {
            let g = transition_amplitudes(t, v[0], &ins, &outs)?;
            let (p, fid) = gate_figures(t, g, &cnot)?;
            Ok(t.add(t.scale(p, C64::new(3.0, 0.0)), fid))
        };
        let c = check_gradient(f, std::slice::from_ref(&tm), &[false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
        // amplitudes against the Fock module for a unitary
        let u = haar_unitary(4, &mut rng);
        let t = Tape::new();
        let uv = t.var(u.clone());
        let ins = vec![vec![1, 1, 0, 0], vec![2, 0, 0, 1]];
        let outs = vec![vec![0, 1, 1, 0], vec![1, 0, 1, 1], vec![0, 2, 0, 0]];
        let g = t.value(transition_amplitudes(&t, uv, &ins, &outs).unwrap());
        for (o, out) in outs.iter().enumerate() {
            for (i, inp) in ins.iter().enumerate() {
                let want = if out.iter().sum::<usize>() == inp.iter().sum::<usize>() {
                    crate::fock::amplitude(&u, inp, out)
                } else {
                    ZERO
                };
                assert!((g[(o, i)] - want).norm() < 1e-12);
            }
        }
    }
}
