//! Hafnians, loop hafnians and torontonians.
//!
//! Photon-number statistics of Gaussian states are hafnians (pure,
//! undisplaced), loop hafnians (displaced or mixed with the diagonal set) and
//! torontonians (threshold detectors).
//!
//! The (loop) hafnian of a `2n x 2n` symmetric `A` uses the eigenvalue-trace
//! formula of Björklund, Gupt and Quesada (ACM JEA 2019),
//!
//! ```text
//! haf(A) = sum_{S subset [n]} (-1)^(n - |S|) [eta^n] det(1 - eta (A X)_S)^(-1/2),
//! ```
//!
//! with `X` swapping the two vertices of each pair `(2i, 2i+1)`; the loop
//! hafnian multiplies by `exp(eta d^T X (1 - eta (A X)_S)^-1 d / 2)` (`d`:
//! the diagonal). `Auto` chooses by size and the threads available:
//!
//! * small matrices (18 vertices, 16 with loops; up to 28 and 26 on one
//!   thread, as in batches; the limits depend on the threads available):
//!   the sum over matchings, memoised on the sets of unmatched vertices the
//!   recursion reaches (a Fibonacci number of them) ([`haf_matchings`]),
//!   exact and cheapest there;
//! * from 32 threads, up to 22 vertices: each subset on its own, through a
//!   Householder reduction to Hessenberg form and La Budde's characteristic
//!   polynomial, `O(n^3 2^n)` ([`haf_traces`]); its independent subsets
//!   spread over many equal cores better than the Schur recursion's
//!   subtrees;
//! * otherwise: a Schur recursion over the subsets ([`haf_schur`]):
//!   `det(1 - eta (A X)_S)` is the product of the 2 x 2 pivot determinants
//!   of block Gaussian elimination of `1 - eta A X`, done in truncated power
//!   series, so a depth-first walk that adds one pair at a time keeps the
//!   Schur complement of the later pairs and a subset costs `O(n^2)`
//!   (`O(n^2 2^n)` in all). This is our construction from the formula above
//!   and the reuse of factorisations across subsets of Kaposi et al.
//!   (arXiv:2109.04528), who use it for torontonians.

use crate::{C64, Mat};
use rayon::prelude::*;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Per-thread scratch of [`subset_term`] (no allocation per subset).
struct HafScratch {
    idx: Vec<usize>,
    /// `C = (A X)_S`, column-major, reduced in place to Hessenberg form
    h: Vec<C64>,
    v: Vec<C64>,
    w: Vec<C64>,
    nw: Vec<C64>,
    d: Vec<C64>,
    /// La Budde coefficients of the leading blocks (triangular, flat)
    lb: Vec<C64>,
    g: Vec<C64>,
    e: Vec<C64>,
}

impl HafScratch {
    fn new(dim: usize, n: usize) -> HafScratch {
        HafScratch {
            idx: vec![0; dim],
            h: vec![ZERO; dim * dim],
            v: vec![ZERO; dim],
            w: vec![ZERO; dim],
            nw: vec![ZERO; dim],
            d: vec![ZERO; dim],
            lb: vec![ZERO; (dim + 1) * (dim + 2) / 2],
            g: vec![ZERO; n.max(1)],
            e: vec![ZERO; n + 1],
        }
    }
}

/// In-place Householder reduction of the column-major `m x m` matrix `h` to
/// upper Hessenberg form (`v`, `w`: scratch of length `m`).
fn hessenberg(h: &mut [C64], m: usize, v: &mut [C64], w: &mut [C64]) {
    for j in 0..m.saturating_sub(2) {
        let col = j * m;
        let mut nrm2 = 0.0;
        for r in j + 1..m {
            nrm2 += h[col + r].norm_sqr();
        }
        let tail: f64 = (j + 2..m).map(|r| h[col + r].norm_sqr()).sum();
        if tail == 0.0 {
            continue; // already zero below the subdiagonal
        }
        let nrm = nrm2.sqrt();
        let x0 = h[col + j + 1];
        let ph = if x0.norm() > 0.0 { x0 / x0.norm() } else { ONE };
        let alpha = -ph * nrm;
        // v = x - alpha e1, tau = 2 / |v|^2
        v[j + 1..m].copy_from_slice(&h[col + j + 1..col + m]);
        v[j + 1] -= alpha;
        let tau = 1.0 / (nrm * (nrm + x0.norm()));
        // left: rows j+1.. of columns j+1.. (column j becomes alpha e1)
        h[col + j + 1] = alpha;
        for r in j + 2..m {
            h[col + r] = ZERO;
        }
        for c in j + 1..m {
            let cc = c * m;
            let mut s = ZERO;
            for r in j + 1..m {
                s += v[r].conj() * h[cc + r];
            }
            let s = s * tau;
            for r in j + 1..m {
                h[cc + r] -= v[r] * s;
            }
        }
        // right: columns j+1.. of every row: H <- H - tau (H v) v^H
        w[..m].fill(ZERO);
        for c in j + 1..m {
            let cc = c * m;
            let vc = v[c];
            for r in 0..m {
                w[r] += h[cc + r] * vc;
            }
        }
        for c in j + 1..m {
            let cc = c * m;
            let vc = v[c].conj() * tau;
            for r in 0..m {
                h[cc + r] -= w[r] * vc;
            }
        }
    }
}

/// Power traces `tr(H^k)`, `k = 1..=kmax`, of a column-major upper Hessenberg
/// matrix, from La Budde's recurrence for its characteristic polynomial and
/// Newton's identities (written into `out[..kmax]`).
fn hessenberg_power_traces(h: &[C64], m: usize, lb: &mut [C64], kmax: usize, out: &mut [C64]) {
    let off = |mm: usize| mm * (mm + 1) / 2; // p_mm occupies lb[off..off + mm + 1]
    lb[0] = ONE;
    for mm in 1..=m {
        let (prev_all, cur_all) = lb.split_at_mut(off(mm));
        let cur = &mut cur_all[..mm + 1];
        cur.fill(ZERO);
        let amm = h[(mm - 1) * m + (mm - 1)];
        let pm1 = &prev_all[off(mm - 1)..off(mm - 1) + mm];
        for k in 0..mm {
            cur[k + 1] += pm1[k];
            cur[k] -= amm * pm1[k];
        }
        let mut prod = ONE;
        for i in 1..mm {
            prod *= h[(mm - i - 1) * m + (mm - i)]; // h[mm-i, mm-i-1]
            let coef = h[(mm - 1) * m + (mm - i - 1)] * prod; // h[mm-i-1, mm-1]
            if coef == ZERO {
                continue;
            }
            let q = &prev_all[off(mm - i - 1)..off(mm - i - 1) + mm - i];
            for (k, val) in q.iter().enumerate() {
                cur[k] -= coef * val;
            }
        }
    }
    // c[k] (monic, descending) = p_m[m - k]
    let pm = &lb[off(m)..off(m) + m + 1];
    let c = |k: usize| pm[m - k];
    for k in 1..=kmax {
        let mut s = ZERO;
        if k <= m {
            s -= c(k) * (k as f64);
            for i in 1..k {
                s -= c(i) * out[k - i - 1];
            }
        } else {
            for i in 1..=m {
                s -= c(i) * out[k - i - 1];
            }
        }
        out[k - 1] = s;
    }
}

/// `[eta^n] exp(sum_k g[k-1] eta^k)` for `k = 1..=n` (`e`: scratch of n+1).
fn exp_coeff_into(g: &[C64], n: usize, e: &mut [C64]) -> C64 {
    e[0] = ONE;
    for m in 1..=n {
        let mut s = ZERO;
        for k in 1..=m {
            s += g[k - 1] * (k as f64) * e[m - k];
        }
        e[m] = s / m as f64;
    }
    e[n]
}

/// One term of the eigenvalue-trace sum: the pairs in `mask` of the
/// row-major `dim x dim` matrix `a`.
fn subset_term(
    a: &[C64],
    dim: usize,
    mask: u64,
    n: usize,
    loops: bool,
    sc: &mut HafScratch,
) -> C64 {
    let s = mask.count_ones() as usize;
    if s == 0 {
        return if n == 0 { ONE } else { ZERO };
    }
    let sign = if (n - s).is_multiple_of(2) { 1.0 } else { -1.0 };
    let m = 2 * s;
    let mut t = 0;
    for i in 0..n {
        if (mask >> i) & 1 == 1 {
            sc.idx[t] = 2 * i;
            sc.idx[t + 1] = 2 * i + 1;
            t += 2;
        }
    }
    // C = A_S X (column swap within each pair), column-major
    for col in 0..m {
        let src = sc.idx[col ^ 1];
        for r in 0..m {
            sc.h[col * m + r] = a[sc.idx[r] * dim + src];
        }
    }
    sc.g.fill(ZERO);
    if loops {
        // g_k += d^T X C^(k-1) d / 2, on C before it is reduced
        for r in 0..m {
            sc.d[r] = a[sc.idx[r] * dim + sc.idx[r]];
        }
        for j in 0..m {
            sc.w[j] = sc.d[j ^ 1];
        }
        for k in 0..n {
            let mut dot = ZERO;
            for j in 0..m {
                dot += sc.w[j] * sc.d[j];
            }
            sc.g[k] += dot * 0.5;
            if k + 1 < n {
                for col in 0..m {
                    let cc = col * m;
                    let mut s2 = ZERO;
                    for r in 0..m {
                        s2 += sc.w[r] * sc.h[cc + r];
                    }
                    sc.nw[col] = s2;
                }
                std::mem::swap(&mut sc.w, &mut sc.nw);
            }
        }
    }
    hessenberg(&mut sc.h[..m * m], m, &mut sc.v, &mut sc.w);
    let mut tr = std::mem::take(&mut sc.nw);
    hessenberg_power_traces(&sc.h[..m * m], m, &mut sc.lb, n, &mut tr);
    for k in 1..=n {
        sc.g[k - 1] += tr[k - 1] / (2.0 * k as f64);
    }
    sc.nw = tr;
    exp_coeff_into(&sc.g, n, &mut sc.e) * sign
}

/// Exact (loop) hafnian by recursion over matchings, memoised on the set of
/// unmatched vertices: `f(M) = [loops] a_ii f(M - i) + sum_j a_ij f(M - i -
/// j)` with `i` the lowest vertex of `M`. No cancellation.
///
/// Only the sets that the recursion reaches from all vertices are stored:
/// after `s` steps the lowest vertex has always been removed, so the set is a
/// `k`-subset of `[s, dim)` (`k = dim - 2s` without loops, `dim - 2s <= k <=
/// dim - s` with). That is a Fibonacci number of sets (`~1.618^dim`): 1597 for
/// 16 vertices without loops, against `2^15` subsets of even size. Each level
/// `(s, k)` is enumerated in colexicographic order (Gosper's hack on the
/// positions `v - s`), so a set's index is its rank `sum_t C(p_t, t + 1)` and
/// the rank of a successor follows from prefix and suffix sums in `O(1)`.
pub(crate) fn haf_matchings(a: &Mat, loops: bool) -> C64 {
    let dim = a.nrows();
    if dim == 0 {
        return ONE;
    }
    let af: Vec<C64> = (0..dim * dim).map(|k| a[(k / dim, k % dim)]).collect();
    // binomials C(x, y), x, y <= dim
    let w = dim + 1;
    let mut binom = vec![0usize; w * w];
    for x in 0..w {
        binom[x * w] = 1;
        for y in 1..=x {
            binom[x * w + y] =
                binom[(x - 1) * w + y - 1] + if y < x { binom[(x - 1) * w + y] } else { 0 };
        }
    }
    // entries with y > x stay zero, so the lookup needs no branch
    let cb = |x: usize, y: usize| binom[x * w + y];
    // f[s][k]: values of the k-subsets of [s, dim) reachable after s steps
    let kmin = |s: usize| dim.saturating_sub(2 * s);
    let kmax = |s: usize| {
        if loops {
            dim - s
        } else {
            dim.saturating_sub(2 * s)
        }
    };
    let reachable = |s: usize, k: usize| -> bool {
        s <= dim && k <= dim - s && k >= kmin(s) && k <= kmax(s) && (loops || (dim - k) == 2 * s)
    };
    let mut f: Vec<Vec<Vec<C64>>> = (0..=dim)
        .map(|s| {
            (0..=dim)
                .map(|k| {
                    if reachable(s, k) {
                        vec![ZERO; cb(dim - s, k)]
                    } else {
                        vec![]
                    }
                })
                .collect()
        })
        .collect();
    let mut pos = vec![0usize; dim];
    let mut pre = vec![0usize; dim + 1];
    let mut suf = vec![0usize; dim + 1];
    for s in (0..=dim).rev() {
        for k in kmin(s)..=kmax(s).min(dim - s) {
            if !reachable(s, k) {
                continue;
            }
            if k == 0 {
                f[s][0][0] = ONE;
                continue;
            }
            let nbits = dim - s;
            // successors live at step s + 1 (positions shift down by one)
            let (lo, hi) = f.split_at_mut(s + 1);
            let empty: Vec<C64> = Vec::new();
            let (next_single, next_pair): (&[C64], &[C64]) = match hi.first() {
                Some(nxt) => (
                    if loops && k >= 1 { &nxt[k - 1] } else { &empty },
                    if k >= 2 { &nxt[k - 2] } else { &empty },
                ),
                None => (&empty, &empty),
            };
            let cur = &mut lo[s][k];
            let mut mask: u64 = (1u64 << k) - 1;
            for (idx, slot) in cur.iter_mut().enumerate() {
                if idx > 0 {
                    // next k-subset in colexicographic order (Gosper)
                    let tz = mask.trailing_zeros();
                    let r = mask + (1u64 << tz);
                    mask = (((r ^ mask) >> 2) >> tz) | r;
                }
                // sorted positions of the set
                let mut bits = mask;
                for p in pos.iter_mut().take(k) {
                    *p = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                }
                // ranks after removing the lowest (and the element at t):
                // pre[t] = sum_{u=1}^{t-1} C(p_u - 1, u) (elements before t),
                // suf[t] = sum_{u=t}^{k-1} C(p_u - 1, u - 1) (elements after)
                pre[1] = 0;
                for t in 1..k {
                    pre[t + 1] = pre[t] + cb(pos[t] - 1, t);
                }
                suf[k] = 0;
                for t in (1..k).rev() {
                    suf[t] = suf[t + 1] + cb(pos[t] - 1, t - 1);
                }
                let i = pos[0] + s;
                let row = &af[i * dim..(i + 1) * dim];
                let mut v = ZERO;
                if !next_single.is_empty() {
                    v += row[i] * next_single[pre[k]];
                }
                if !next_pair.is_empty() {
                    for t in 1..k {
                        v += row[pos[t] + s] * next_pair[pre[t] + suf[t + 1]];
                    }
                }
                *slot = v;
            }
            let _ = nbits;
        }
    }
    f[0][dim][0]
}

/// The largest number of threads at which [`haf_matchings`] (single-threaded)
/// is used instead of a threaded subset sum, by matrix size. It reaches a
/// Fibonacci number of sets, so it wins at small sizes whatever the threads,
/// and on one thread (inside batches, or a one-thread pool) up to 28
/// vertices (26 with loops).
///
/// The limits, with [`TRACES_FROM_THREADS`] and [`TRACES_MAX_DIM`], are the
/// rule with the smallest worst-case time over the fastest evaluation, over
/// two hosts (the GB10, 1-20 threads; the RTX PRO 6000 host's 64-core CPU,
/// 1-64 threads), seven matrix structures and two ways of calling: back to
/// back, and after 50 us of serial work, when idle threads have gone to
/// sleep and a threaded call pays for waking them (benchmarks/crossover.py,
/// benchmarks/results/crossover_*.json; docs/modules/hafnian.md).
fn matchings_max_threads(dim: usize, loops: bool) -> usize {
    match (dim, loops) {
        (0..=18, false) | (0..=16, true) => usize::MAX,
        (20, false) | (18, true) => 4,
        (22..=26, false) | (20..=22, true) => 2,
        (28, false) | (24..=26, true) => 1,
        _ => 0,
    }
}

/// From this many threads, and up to [`TRACES_MAX_DIM`] vertices, the trace
/// sum is used past the matching sum's limit. Its subsets are independent,
/// so it spreads over many equal cores better than the Schur recursion's
/// unequal subtrees: on 32 and 64 threads it was 1.1-1.9x faster at 18-22
/// vertices, after a gap too. On the GB10's 20 threads (ten slow cores) it
/// was up to 7x slower after a gap, so the limit lies between 20 and 32.
const TRACES_FROM_THREADS: usize = 32;
const TRACES_MAX_DIM: usize = 22;

/// Threads a kernel called here can use: one inside a batch item.
fn threads_here() -> usize {
    if crate::linalg::sequential() {
        1
    } else {
        rayon::current_num_threads()
    }
}

/// Algorithm for [`hafnian_with`]. `Auto` chooses by size (see the module
/// documentation); the others force one evaluation (for measurements and
/// cross-checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HafnianMethod {
    Auto,
    /// Memoised sum over matchings (exact; cost ~1.618^dim).
    Matchings,
    /// Characteristic polynomial per subset of pairs, in parallel.
    Traces,
    /// Schur recursion over the subsets of pairs.
    Schur,
}

fn haf_impl(a: &Mat, loops: bool, method: HafnianMethod) -> C64 {
    let dim = a.nrows();
    assert_eq!(dim, a.ncols(), "hafnian of a non-square matrix");
    if dim == 0 {
        return ONE;
    }
    if dim % 2 == 1 {
        if !loops {
            return ZERO;
        }
        // odd size with loops: pad with a vertex carrying a unit loop
        let mut b = Mat::zeros(dim + 1, dim + 1);
        b.view_mut((0, 0), (dim, dim)).copy_from(a);
        b[(dim, dim)] = ONE;
        return haf_impl(&b, true, method);
    }
    let method = match method {
        HafnianMethod::Auto => {
            let threads = threads_here();
            if threads <= matchings_max_threads(dim, loops) {
                HafnianMethod::Matchings
            } else if threads >= TRACES_FROM_THREADS && dim <= TRACES_MAX_DIM {
                HafnianMethod::Traces
            } else {
                HafnianMethod::Schur
            }
        }
        m => m,
    };
    match method {
        HafnianMethod::Matchings => haf_matchings(a, loops),
        HafnianMethod::Schur => haf_schur(a, loops),
        _ => haf_traces(
            a,
            loops,
            n_pairs_parallel(dim / 2) && !crate::linalg::sequential(),
        ),
    }
}

/// Matrices with at least this many pairs sum their subsets in parallel.
const HAF_PAR_PAIRS: usize = 7;

fn n_pairs_parallel(n: usize) -> bool {
    n >= HAF_PAR_PAIRS
}

/// The eigenvalue-trace sum over the `2^(dim/2)` subsets of pairs.
pub(crate) fn haf_traces(a: &Mat, loops: bool, parallel: bool) -> C64 {
    let dim = a.nrows();
    let n = dim / 2;
    let af: Vec<C64> = (0..dim * dim).map(|k| a[(k / dim, k % dim)]).collect();
    let total = 1u64 << n;
    if !parallel {
        let mut sc = HafScratch::new(dim, n);
        (0..total)
            .map(|mask| subset_term(&af, dim, mask, n, loops, &mut sc))
            .sum()
    } else {
        // an unindexed range: rayon's adaptive splitting schedules these short
        // tasks far better than fixed minimum lengths on hosts whose idle
        // cores wake slowly
        (0..total)
            .into_par_iter()
            .fold(
                || (HafScratch::new(dim, n), ZERO),
                |(mut sc, acc), mask| {
                    let v = subset_term(&af, dim, mask, n, loops, &mut sc);
                    (sc, acc + v)
                },
            )
            .map(|x| x.1)
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Schur recursion over subsets of pairs, in truncated power series
// ---------------------------------------------------------------------------
//
// With `M(eta) = 1 - eta A X`, `det(1 - eta B_S) = det M_S` is the product of
// the 2 x 2 pivot determinants met when the pairs of `S` are eliminated from
// `M` one after the other (block Gaussian elimination; every pivot is the
// identity at `eta = 0`, so no pivoting is needed in the ring of power
// series). A depth-first walk over the subsets, each child adding one pair
// after the last one of its parent, keeps the Schur complement of the pairs
// not yet considered; a child costs one pivot and an update of the later
// pairs, instead of a new O(|S|^3) reduction. The loop term
// `eta d^T X (1 - eta B_S)^-1 d` is the Schur complement of one extra
// bordered row (`-eta d^T X`) and column (`d`), eliminated in the same way.
// All series are truncated after `eta^n`.

/// Truncated power series of length `l`, stored as `l` real parts then `l`
/// imaginary parts (separate arrays, so that the inner loops are streams of
/// fused multiply-adds that the compiler vectorises).
mod series {
    use super::C64;

    /// `a * b + c`, fused where the baseline instruction set has FMA
    /// (aarch64); elsewhere plain (an unfused call would be a library call).
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        if cfg!(target_arch = "aarch64") {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }

    /// `out -= a * b` (truncated).
    #[inline(always)]
    pub fn mul_sub(out: &mut [f64], a: &[f64], b: &[f64], l: usize) {
        let (ore, oim) = out.split_at_mut(l);
        let (bre, bim) = b.split_at(l);
        for i in 0..l {
            let (ar, ai) = (a[i], a[l + i]);
            if ar == 0.0 && ai == 0.0 {
                continue;
            }
            let m = l - i;
            for ((o_r, o_i), (br, bi)) in ore[i..]
                .iter_mut()
                .zip(oim[i..].iter_mut())
                .zip(bre[..m].iter().zip(&bim[..m]))
            {
                *o_r = fma(-ar, *br, fma(ai, *bi, *o_r));
                *o_i = fma(-ar, *bi, fma(-ai, *br, *o_i));
            }
        }
    }

    /// `out = a * b` (truncated).
    #[inline(always)]
    pub fn mul(out: &mut [f64], a: &[f64], b: &[f64], l: usize) {
        out[..2 * l].fill(0.0);
        let (ore, oim) = out.split_at_mut(l);
        let (bre, bim) = b.split_at(l);
        for i in 0..l {
            let (ar, ai) = (a[i], a[l + i]);
            if ar == 0.0 && ai == 0.0 {
                continue;
            }
            let m = l - i;
            for ((o_r, o_i), (br, bi)) in ore[i..]
                .iter_mut()
                .zip(oim[i..].iter_mut())
                .zip(bre[..m].iter().zip(&bim[..m]))
            {
                *o_r = fma(ar, *br, fma(-ai, *bi, *o_r));
                *o_i = fma(ar, *bi, fma(ai, *br, *o_i));
            }
        }
    }

    #[inline]
    fn get(a: &[f64], l: usize, k: usize) -> C64 {
        C64::new(a[k], a[l + k])
    }

    #[inline]
    fn set(a: &mut [f64], l: usize, k: usize, z: C64) {
        a[k] = z.re;
        a[l + k] = z.im;
    }

    /// `out = 1 / a` for `a[0] = 1`.
    #[inline(always)]
    pub fn inv1(out: &mut [f64], a: &[f64], l: usize) {
        set(out, l, 0, C64::new(1.0, 0.0));
        for k in 1..l {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in 1..=k {
                let (ar, ai, br, bi) = (a[j], a[l + j], out[k - j], out[l + k - j]);
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            set(out, l, k, C64::new(-sr, -si));
        }
    }

    /// `out += log(a)` for `a[0] = 1` (`k l_k = k a_k - sum_{j<k} j l_j a_(k-j)`).
    #[inline(always)]
    pub fn add_log1(out: &mut [f64], a: &[f64], scr: &mut [f64], l: usize) {
        set(scr, l, 0, C64::new(0.0, 0.0));
        for k in 1..l {
            let mut s = get(a, l, k) * k as f64;
            for j in 1..k {
                s -= get(scr, l, j) * (j as f64) * get(a, l, k - j);
            }
            set(scr, l, k, s / k as f64);
        }
        for k in 1..l {
            out[k] += scr[k];
            out[l + k] += scr[l + k];
        }
    }

    /// `e = exp(h)` for `h[0] = 0` (`m e_m = sum_k k h_k e_(m-k)`).
    #[inline(always)]
    pub fn exp_full(e: &mut [f64], h: &[f64], l: usize) {
        set(e, l, 0, C64::new(1.0, 0.0));
        for m in 1..l {
            let (mut sr, mut si) = (0.0, 0.0);
            for k in 1..=m {
                let (hr, hi) = (h[k] * k as f64, h[l + k] * k as f64);
                let (er, ei) = (e[m - k], e[l + m - k]);
                sr += hr * er - hi * ei;
                si += hr * ei + hi * er;
            }
            set(e, l, m, C64::new(sr / m as f64, si / m as f64));
        }
    }

    /// `q = a^(-1/2)` for `a[0] = 1` (`k q_k = sum_(j=1..k) (j/2 - k) a_j q_(k-j)`).
    #[inline(always)]
    pub fn pow_neg_half(q: &mut [f64], a: &[f64], l: usize) {
        set(q, l, 0, C64::new(1.0, 0.0));
        for k in 1..l {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in 1..=k {
                let c = 0.5 * j as f64 - k as f64;
                let (ar, ai) = (a[j] * c, a[l + j] * c);
                let (br, bi) = (q[k - j], q[l + k - j]);
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            set(q, l, k, C64::new(sr / k as f64, si / k as f64));
        }
    }

    /// Coefficient `l - 1` of `a * b`.
    #[inline(always)]
    pub fn top_of_product(a: &[f64], b: &[f64], l: usize) -> C64 {
        let (mut sr, mut si) = (0.0, 0.0);
        for k in 0..l {
            let (ar, ai, br, bi) = (a[k], a[l + k], b[l - 1 - k], b[2 * l - 1 - k]);
            sr += ar * br - ai * bi;
            si += ar * bi + ai * br;
        }
        C64::new(sr, si)
    }

    /// `out = base + sign (a * b + c * e)` (truncated), in one pass.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn fma2(
        out: &mut [f64],
        base: Option<&[f64]>,
        sign: f64,
        a: &[f64],
        b: &[f64],
        c: &[f64],
        e: &[f64],
        l: usize,
    ) {
        match base {
            Some(bs) => out[..2 * l].copy_from_slice(&bs[..2 * l]),
            None => out[..2 * l].fill(0.0),
        }
        let (ore, oim) = out.split_at_mut(l);
        let (bre, bim) = b.split_at(l);
        let (ere, eim) = e.split_at(l);
        for i in 0..l {
            let (ar, ai, cr, ci) = (a[i] * sign, a[l + i] * sign, c[i] * sign, c[l + i] * sign);
            let m = l - i;
            for k in 0..m {
                let (br, bi, er, ei) = (bre[k], bim[k], ere[k], eim[k]);
                ore[i + k] = fma(ar, br, fma(-ai, bi, fma(cr, er, fma(-ci, ei, ore[i + k]))));
                oim[i + k] = fma(ar, bi, fma(ai, br, fma(cr, ei, fma(ci, er, oim[i + k]))));
            }
        }
    }
}

/// Context of a walk: `n` pairs, series length `l = n + 1`, loops.
struct SchurCtx {
    n: usize,
    l: usize,
    loops: bool,
}

/// Scratch of one walker: per depth, the Schur complement of the remaining
/// pairs and the log-determinant of the path (series of `2l` reals each).
struct SchurBufs {
    sig: Vec<Vec<f64>>,
    logp: Vec<Vec<f64>>,
    /// `exp(-log det / 2)` of the path (no loops: the leaves read it)
    ep: Vec<Vec<f64>>,
    tmp: Vec<f64>,
}

impl SchurBufs {
    /// Buffers grow on first use at each depth (to the size that depth needs)
    /// and are reused by every later node at that depth.
    fn new(cx: &SchurCtx) -> SchurBufs {
        let (n, l) = (cx.n, cx.l);
        SchurBufs {
            sig: vec![vec![]; n + 2],
            logp: vec![vec![0.0; 2 * l]; n + 2],
            ep: vec![vec![0.0; 2 * l]; n + 2],
            tmp: vec![0.0; 20 * l],
        }
    }
}

thread_local! {
    static SCHUR_POOL: std::cell::RefCell<Vec<SchurBufs>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Subtrees with at least this many subsets have their children visited in
/// parallel. The subtrees are very unequal (child `i` of a node holds
/// `2^(n-1-i)` subsets), so the sequential pieces must be small next to a
/// thread's share: on the GB10 with 8-10 threads, 8 subsets per piece instead
/// of 64 makes the timing steady (median within 1.10x of the minimum, from up
/// to 2.3x) and 16-22 vertices 1.2-1.9x faster; 4 is no better.
const SCHUR_PAR: usize = 1 << 3;

/// Sum over every subset that extends the node at depth `d` (Schur complement
/// `sig` of pairs `first..n` plus the loop index; log-determinant `logp`) by
/// one more pair, and over their descendants.
fn schur_node<const L: usize>(
    cx: &SchurCtx,
    d: usize,
    first: usize,
    sig: &[f64],
    logp: &[f64],
    ep: &[f64],
    bufs: &mut SchurBufs,
) -> C64 {
    let n = cx.n;
    if first >= n {
        return ZERO;
    }
    if (1usize << (n - 1 - first)) >= SCHUR_PAR && !crate::linalg::sequential() {
        (first..n)
            .into_par_iter()
            .map(|i| {
                // buffers from a per-thread pool: taken for the task and
                // returned after, so tasks stolen while this one waits never
                // share them
                let mut b = SCHUR_POOL
                    .with(|pool| pool.borrow_mut().pop())
                    .filter(|b| b.logp.len() == n + 2 && b.logp[0].len() == 2 * cx.l)
                    .unwrap_or_else(|| SchurBufs::new(cx));
                let v = schur_child::<L>(cx, d, first, i, sig, logp, ep, &mut b);
                SCHUR_POOL.with(|pool| pool.borrow_mut().push(b));
                v
            })
            .sum()
    } else {
        let mut s = ZERO;
        for i in first..n {
            s += schur_child::<L>(cx, d, first, i, sig, logp, ep, bufs);
        }
        s
    }
}

/// The subset of the node plus pair `i`, and its descendants.
/// `L > 0`: the series length as a compile-time constant (its loops unroll);
/// `L = 0`: taken from `cx` at run time.
#[allow(clippy::too_many_arguments)]
fn schur_child<const L: usize>(
    cx: &SchurCtx,
    d: usize,
    first: usize,
    i: usize,
    sig: &[f64],
    logp: &[f64],
    ep: &[f64],
    bufs: &mut SchurBufs,
) -> C64 {
    let n = cx.n;
    let l = if L > 0 { L } else { cx.l };
    let ls = 2 * l;
    let extra = usize::from(cx.loops);
    let dd = 2 * (n - first) + extra;
    let t = i - first;
    let at = |p: usize, q: usize| &sig[(p * dd + q) * ls..(p * dd + q + 1) * ls];
    let (p0, p1) = (2 * t, 2 * t + 1);
    let more = i + 1 < n;
    let size = d + 1;
    let sign = if (n - size).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    let mut tmp = std::mem::take(&mut bufs.tmp);
    let (det, rest) = tmp.split_at_mut(ls);
    let (idet, rest) = rest.split_at_mut(ls);
    let (pinv, rest) = rest.split_at_mut(4 * ls);
    let (scr, rest) = rest.split_at_mut(ls);
    let (h, rest) = rest.split_at_mut(ls);
    let w = &mut rest[..2 * ls];
    // pivot determinant s00 s11 - s01 s10
    series::fma2(
        det,
        None,
        1.0,
        at(p0, p0),
        at(p1, p1),
        at(p0, p1),
        neg_view(at(p1, p0), scr, l),
        l,
    );
    if !more && !cx.loops {
        // a leaf: [eta^n] exp(-log det M_S / 2) det(pivot)^(-1/2)
        series::pow_neg_half(h, det, l);
        let v = series::top_of_product(ep, h, l) * sign;
        bufs.tmp = tmp;
        return v;
    }
    // log det M_(S+i) = log det M_S + log det(pivot)
    let mut lc = std::mem::take(&mut bufs.logp[d + 1]);
    lc.copy_from_slice(logp);
    series::add_log1(&mut lc, det, scr, l);
    let off = 2 * (t + 1);
    let dd2 = dd - off;
    let mut child = std::mem::take(&mut bufs.sig[d + 1]);
    let mut corner_in_pinv = false;
    if more {
        if child.len() < dd2 * dd2 * ls {
            child.resize(dd2 * dd2 * ls, 0.0);
        }
        series::inv1(idet, det, l);
        // pivot^-1 = adj(pivot) / det
        series::mul(&mut pinv[..ls], at(p1, p1), idet, l);
        series::mul(&mut pinv[ls..2 * ls], at(p0, p1), idet, l);
        series::mul(&mut pinv[2 * ls..3 * ls], at(p1, p0), idet, l);
        series::mul(&mut pinv[3 * ls..4 * ls], at(p0, p0), idet, l);
        for v in pinv[ls..3 * ls].iter_mut() {
            *v = -*v;
        }
        // child[p][q] = sig[p][q] - sig[p][piv] pivot^-1 sig[piv][q]. Every
        // Schur complement of M keeps its symmetry: entry (v, w) equals entry
        // (w^1, v^1) (w^1: the partner vertex of w), and the loop row is
        // (*, w) = -eta (w^1, *); one entry of each couple is computed and
        // the other copied.
        let star = if cx.loops { Some(dd2 - 1) } else { None };
        let nv = dd2 - extra;
        let rep = |pc: usize, qc: usize| -> bool {
            match star {
                Some(sx) if pc == sx => qc == sx,
                Some(sx) if qc == sx => true,
                _ => pc <= (qc ^ 1),
            }
        };
        for qc in 0..dd2 {
            let q = off + qc;
            // w = pivot^-1 sig[piv][q]
            {
                let (w0, w1) = w.split_at_mut(ls);
                series::fma2(
                    w0,
                    None,
                    1.0,
                    &pinv[..ls],
                    at(p0, q),
                    &pinv[ls..2 * ls],
                    at(p1, q),
                    l,
                );
                series::fma2(
                    w1,
                    None,
                    1.0,
                    &pinv[2 * ls..3 * ls],
                    at(p0, q),
                    &pinv[3 * ls..4 * ls],
                    at(p1, q),
                    l,
                );
            }
            for pc in 0..dd2 {
                if !rep(pc, qc) {
                    continue;
                }
                let p = off + pc;
                let dst = (pc * dd2 + qc) * ls;
                series::fma2(
                    &mut child[dst..dst + ls],
                    Some(at(p, q)),
                    -1.0,
                    at(p, p0),
                    &w[..ls],
                    at(p, p1),
                    &w[ls..],
                    l,
                );
            }
        }
        for pc in 0..nv {
            for qc in 0..nv {
                if !rep(pc, qc) {
                    let (src, dst) = (((qc ^ 1) * dd2 + (pc ^ 1)) * ls, (pc * dd2 + qc) * ls);
                    child.copy_within(src..src + ls, dst);
                }
            }
        }
        if let Some(sx) = star {
            for qc in 0..nv {
                let (src, dst) = (((qc ^ 1) * dd2 + sx) * ls, (sx * dd2 + qc) * ls);
                for part in 0..2 {
                    let (s0, d0) = (src + part * l, dst + part * l);
                    child[d0] = 0.0;
                    for k in 1..l {
                        child[d0 + k] = -child[s0 + k - 1];
                    }
                }
            }
        }
    } else {
        // a leaf with loops: only the loop corner,
        // lambda - u^T adj(pivot) v / det with u = sig[*][piv], v = sig[piv][*]
        let sx = dd - 1;
        let (nv01, rest2) = pinv.split_at_mut(ls);
        let (nv10, rest2) = rest2.split_at_mut(ls);
        let (num, corner) = rest2.split_at_mut(ls);
        for k in 0..ls {
            nv01[k] = -at(p0, p1)[k];
            nv10[k] = -at(p1, p0)[k];
        }
        let (x0, x1) = w.split_at_mut(ls);
        series::fma2(x0, None, 1.0, at(p1, p1), at(p0, sx), nv01, at(p1, sx), l);
        series::fma2(x1, None, 1.0, nv10, at(p0, sx), at(p0, p0), at(p1, sx), l);
        series::fma2(num, None, 1.0, at(sx, p0), x0, at(sx, p1), x1, l);
        series::inv1(idet, det, l);
        let corner = &mut corner[..ls];
        corner.copy_from_slice(at(sx, sx));
        series::mul_sub(corner, num, idet, l);
        corner_in_pinv = true;
    }
    // the term of S + i: (-1)^(n - |S| - 1) [eta^n] exp(-log det / 2 + loop / 2)
    for k in 0..ls {
        h[k] = -0.5 * lc[k];
    }
    if cx.loops {
        let c: &[f64] = if corner_in_pinv {
            &pinv[3 * ls..4 * ls]
        } else {
            &child[((dd2 - 1) * dd2 + (dd2 - 1)) * ls..((dd2 - 1) * dd2 + dd2) * ls]
        };
        for k in 0..ls {
            h[k] += 0.5 * c[k];
        }
    }
    let mut ec = std::mem::take(&mut bufs.ep[d + 1]);
    series::exp_full(&mut ec, h, l);
    let mut total = C64::new(ec[l - 1], ec[2 * l - 1]) * sign;
    bufs.tmp = tmp;
    if more {
        total += schur_node::<L>(cx, d + 1, i + 1, &child, &lc, &ec, bufs);
    }
    bufs.sig[d + 1] = child;
    bufs.logp[d + 1] = lc;
    bufs.ep[d + 1] = ec;
    total
}

/// `-a` (a copy in `buf`).
#[inline(always)]
fn neg_view<'a>(a: &[f64], buf: &'a mut [f64], l: usize) -> &'a [f64] {
    for k in 0..2 * l {
        buf[k] = -a[k];
    }
    &buf[..2 * l]
}

/// (Loop) hafnian by the Schur recursion (`dim` even).
pub(crate) fn haf_schur(a: &Mat, loops: bool) -> C64 {
    let dim = a.nrows();
    let n = dim / 2;
    if n == 0 {
        return ONE;
    }
    let l = n + 1;
    let ls = 2 * l;
    let cx = SchurCtx { n, l, loops };
    let dd = dim + usize::from(loops);
    let put = |sig: &mut [f64], p: usize, q: usize, k: usize, z: C64| {
        let o = (p * dd + q) * ls;
        sig[o + k] = z.re;
        sig[o + l + k] = z.im;
    };
    // root: M = 1 - eta A X; loop column d, loop row -eta d^T X, corner 0
    let mut sig = vec![0.0; dd * dd * ls];
    for p in 0..dim {
        for q in 0..dim {
            if p == q {
                put(&mut sig, p, q, 0, ONE);
            }
            put(&mut sig, p, q, 1, -a[(p, q ^ 1)]);
        }
    }
    if loops {
        for p in 0..dim {
            put(&mut sig, p, dim, 0, a[(p, p)]);
            put(&mut sig, dim, p, 1, -a[(p ^ 1, p ^ 1)]);
        }
    }
    // the empty subset contributes [eta^n] exp(0) = 0 (n > 0)
    let logp = vec![0.0; ls];
    let mut ep = vec![0.0; ls];
    ep[0] = 1.0;
    let mut bufs = SchurBufs::new(&cx);
    macro_rules! dispatch {
        ($($k:literal)*) => {
            match l {
                $($k => schur_node::<$k>(&cx, 0, 0, &sig, &logp, &ep, &mut bufs),)*
                _ => schur_node::<0>(&cx, 0, 0, &sig, &logp, &ep, &mut bufs),
            }
        };
    }
    dispatch!(2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33)
}

/// Hafnian of a symmetric matrix (the diagonal is ignored).
pub fn hafnian(a: &Mat) -> C64 {
    hafnian_with(a, false, HafnianMethod::Auto)
}

/// Hafnian (`loops = false`, the diagonal ignored) or loop hafnian of a
/// symmetric matrix by a chosen [`HafnianMethod`].
pub fn hafnian_with(a: &Mat, loops: bool, method: HafnianMethod) -> C64 {
    if loops {
        return haf_impl(a, true, method);
    }
    let mut b = a.clone();
    for i in 0..b.nrows() {
        b[(i, i)] = ZERO;
    }
    haf_impl(&b, false, method)
}

/// Hafnians (`loops = false`) or loop hafnians of many matrices, in parallel
/// over the matrices (each one by [`HafnianMethod::Auto`]).
pub fn hafnian_batch(mats: &[Mat], loops: bool, method: HafnianMethod) -> Vec<C64> {
    mats.par_iter()
        .map(|a| hafnian_with(a, loops, method))
        .collect()
}

/// Torontonians of many matrices, in parallel over the matrices.
pub fn torontonian_batch(mats: &[Mat]) -> Vec<C64> {
    mats.par_iter()
        .map(|o| crate::linalg::run_sequential(|| torontonian(o)))
        .collect()
}

/// Loop hafnian of a symmetric matrix (the diagonal entries are loops).
pub fn loop_hafnian(a: &Mat) -> C64 {
    haf_impl(a, true, HafnianMethod::Auto)
}

/// Hafnian with row/column `i` repeated `reps[i]` times (the matrix is
/// expanded; cost grows with the total `sum reps`).
pub fn hafnian_repeated(a: &Mat, reps: &[usize], loops: bool) -> C64 {
    let idx: Vec<usize> = reps
        .iter()
        .enumerate()
        .flat_map(|(i, &m)| std::iter::repeat_n(i, m))
        .collect();
    let b = crate::linalg::submatrix(a, &idx, &idx);
    if loops { loop_hafnian(&b) } else { hafnian(&b) }
}

/// Brute-force (loop) hafnian by recursion over perfect matchings
/// (reference for tests; size <= 14).
pub fn hafnian_bruteforce(a: &Mat, loops: bool) -> C64 {
    let idx: Vec<usize> = (0..a.nrows()).collect();
    fn rec(a: &Mat, rest: &[usize], loops: bool) -> C64 {
        if rest.is_empty() {
            return ONE;
        }
        let i = rest[0];
        let mut s = ZERO;
        if loops {
            s += a[(i, i)] * rec(a, &rest[1..], loops);
        }
        for k in 1..rest.len() {
            let j = rest[k];
            let mut r: Vec<usize> = rest[1..].to_vec();
            r.remove(k - 1);
            s += a[(i, j)] * rec(a, &r, loops);
        }
        s
    }
    rec(a, &idx, loops)
}

/// Torontonian of a `2m x 2m` matrix `O` in the pair ordering
/// `(2i, 2i+1)` used by this crate:
///
/// `Tor(O) = sum_{Z subset [m]} (-1)^(m - |Z|) / sqrt(det(1 - O_Z))`.
///
/// For a Gaussian state with `O = 1 - Q^-1` (see [`crate::gaussian`]) the
/// probability that every mode clicks is `Tor(O) / sqrt(det Q)`.
///
/// The subsets are visited depth first, each child adding one mode after the
/// last one of its parent, so `1 - O_Z` of a child is that of its parent
/// bordered by two rows and columns. Its LU factors extend the parent's at
/// `O(|Z|^2)` cost instead of a new `O(|Z|^3)` factorisation: the recursive
/// reuse of factorisations of Kaposi, Kolarovszki, Kozsik, Zimborás and
/// Rakyta, "Polynomial speedup in Torontonian calculation by a scalable
/// recursive algorithm" (arXiv:2109.04528), with LU in place of their
/// Cholesky so that it also covers non-Hermitian `O`. A vanishing pivot (not
/// possible for physical `O`, where `1 - O = Q^-1` is positive definite)
/// falls back to [`torontonian_direct`].
pub fn torontonian(o: &Mat) -> C64 {
    let dim = o.nrows();
    assert!(dim.is_multiple_of(2) && o.ncols() == dim);
    let m = dim / 2;
    if m == 0 {
        return ONE;
    }
    let mut w = TorWork::new(o);
    let root = C64::new(if m.is_multiple_of(2) { 1.0 } else { -1.0 }, 0.0);
    match w.subtree(0, 0, ONE) {
        Some(s) => root + s,
        None => torontonian_direct(o),
    }
}

/// Subtrees with at least this many subsets are split across threads.
const TOR_PAR: usize = 1 << 11;

/// Depth-first state of [`torontonian`], for `M = 1 - O` (row-major) and the
/// current subset `Z` (depth `d`, factor size `k = 2d`, LU factors `M_Z = L U`
/// with unit lower `L`):
///
/// * `x[c * dim + t]` = `(L^-1 M[Z, c])_t`: column `c` of `M` solved by `L`, for
///   every column of a mode after the last one of `Z`;
/// * `y[c * dim + t]` = `(M[c, Z] U^-1)_t`, likewise for rows.
///
/// A child that adds mode `j` reads its new factor blocks from `x` and `y` at
/// `c = 2j, 2j+1` and appends two entries to the columns of later modes, so a
/// subset costs `O(k)` per remaining mode instead of a new `O(k^3)`
/// factorisation. Entries `2d, 2d+1` belong to depth `d`, and descendants
/// never overwrite the entries of their ancestors, so one buffer serves the
/// whole depth-first walk. For Hermitian `M` (physical inputs)
/// `y_t = conj(x_t) / U_tt`, so only `x` is computed.
#[derive(Clone)]
struct TorWork {
    m: usize,
    mm: Vec<C64>,
    x: Vec<C64>,
    y: Vec<C64>,
    /// inverse diagonal of `U` along the current path (Hermitian case)
    ipiv: Vec<f64>,
    hermitian: bool,
    /// scratch: the new block's rows of `L` and columns of `U`
    scratch: Vec<C64>,
}

impl TorWork {
    fn new(o: &Mat) -> TorWork {
        let dim = o.nrows();
        let mm: Vec<C64> = (0..dim * dim)
            .map(|k| {
                let (r, c) = (k / dim, k % dim);
                let id = if r == c { ONE } else { ZERO };
                id - o[(r, c)]
            })
            .collect();
        let scale = mm.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let hermitian = (0..dim).all(|r| {
            (0..dim).all(|c| (mm[r * dim + c] - mm[c * dim + r].conj()).norm() <= 1e-14 * scale)
        });
        TorWork {
            m: dim / 2,
            mm,
            x: vec![ZERO; dim * dim],
            y: vec![ZERO; dim * dim],
            ipiv: vec![0.0; dim],
            hermitian,
            scratch: vec![ZERO; 4 * dim],
        }
    }

    #[inline]
    fn dot(a: &[C64], b: &[C64]) -> C64 {
        let mut s = ZERO;
        for (p, q) in a.iter().zip(b) {
            s += p * q;
        }
        s
    }

    /// `y` entry `t` of column/row `c` (computed from `x` when Hermitian).
    #[inline]
    fn yv(&self, c: usize, t: usize) -> C64 {
        let dim = 2 * self.m;
        if self.hermitian {
            self.x[c * dim + t].conj() * self.ipiv[t]
        } else {
            self.y[c * dim + t]
        }
    }

    /// Add mode `j` at depth `d`: the determinant of the 2 x 2 Schur
    /// complement, and (if `extend`) the new entries of later columns.
    /// `None` for a vanishing pivot.
    fn child(&mut self, d: usize, j: usize, extend: bool) -> Option<C64> {
        let dim = 2 * self.m;
        let k = 2 * d;
        let (ja, jb) = (2 * j, 2 * j + 1);
        if self.hermitian && !extend {
            // a leaf: the Schur complement straight from x (real diagonal,
            // s10 = conj(s01)), without materialising the rows of L
            let (xa, xb) = (
                &self.x[ja * dim..ja * dim + k],
                &self.x[jb * dim..jb * dim + k],
            );
            let (mut s00, mut s11, mut s01) = (
                self.mm[ja * dim + ja].re,
                self.mm[jb * dim + jb].re,
                self.mm[ja * dim + jb],
            );
            for t in 0..k {
                let (a, b, ip) = (xa[t], xb[t], self.ipiv[t]);
                s00 -= a.norm_sqr() * ip;
                s11 -= b.norm_sqr() * ip;
                s01 -= a.conj() * b * ip;
            }
            let det = s00 * s11 - s01.norm_sqr();
            return if s00 > 0.0 && det > 0.0 {
                Some(C64::new(det, 0.0))
            } else {
                None
            };
        }
        // the new block: rows ja, jb of L (y, materialised when Hermitian) and
        // columns ja, jb of U (x), copied to scratch so that x can be written
        let mut sc = std::mem::take(&mut self.scratch);
        let (ya, rest) = sc.split_at_mut(k);
        let (yb, rest) = rest.split_at_mut(k);
        let (xa, rest) = rest.split_at_mut(k);
        let xb = &mut rest[..k];
        for t in 0..k {
            ya[t] = self.yv(ja, t);
            yb[t] = self.yv(jb, t);
        }
        xa.copy_from_slice(&self.x[ja * dim..ja * dim + k]);
        xb.copy_from_slice(&self.x[jb * dim..jb * dim + k]);
        let s00 = self.mm[ja * dim + ja] - Self::dot(ya, xa);
        let s01 = self.mm[ja * dim + jb] - Self::dot(ya, xb);
        let s10 = self.mm[jb * dim + ja] - Self::dot(yb, xa);
        let s11 = self.mm[jb * dim + jb] - Self::dot(yb, xb);
        let l10 = s10 / s00;
        let p1 = s11 - l10 * s01;
        if s00.norm() < 1e-300 || p1.norm() < 1e-300 {
            self.scratch = sc;
            return None;
        }
        if extend {
            let (ya, yb, xa, xb) = (&*ya, &*yb, &*xa, &*xb);
            for c in 2 * (j + 1)..dim {
                // x: new entries of column c
                let xc = &self.x[c * dim..c * dim + k];
                let z0 = self.mm[ja * dim + c] - Self::dot(ya, xc);
                let z1 = self.mm[jb * dim + c] - Self::dot(yb, xc) - l10 * z0;
                self.x[c * dim + k] = z0;
                self.x[c * dim + k + 1] = z1;
                if !self.hermitian {
                    // y: new entries of row c
                    let yc = &self.y[c * dim..c * dim + k];
                    let w0 = (self.mm[c * dim + ja] - Self::dot(yc, xa)) / s00;
                    let w1 = (self.mm[c * dim + jb] - Self::dot(yc, xb) - w0 * s01) / p1;
                    self.y[c * dim + k] = w0;
                    self.y[c * dim + k + 1] = w1;
                }
            }
            self.ipiv[k] = 1.0 / s00.re;
            self.ipiv[k + 1] = 1.0 / p1.re;
        }
        self.scratch = sc;
        Some(s00 * p1)
    }

    /// Sum of the terms of every subset that extends the current one (depth
    /// `d`, determinant `det`) by modes `>= first`.
    fn subtree(&mut self, d: usize, first: usize, det: C64) -> Option<C64> {
        let m = self.m;
        let sign = |size: usize| {
            if (m - size).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let visit = |w: &mut TorWork, j: usize| -> Option<C64> {
            let more = j + 1 < m;
            let dj = det * w.child(d, j, more)?;
            // physical inputs: real positive determinants, a real square root
            let mut s = if w.hermitian {
                C64::new(sign(d + 1) / dj.re.sqrt(), 0.0)
            } else {
                C64::new(sign(d + 1), 0.0) / dj.sqrt()
            };
            if more {
                s += w.subtree(d + 1, j + 1, dj)?;
            }
            Some(s)
        };
        // the subtree under child j holds 2^(m - 1 - j) subsets
        if first < m && (1usize << (m - 1 - first)) >= TOR_PAR && !crate::linalg::sequential() {
            (first..m)
                .into_par_iter()
                .map(|j| {
                    let mut w = self.clone();
                    visit(&mut w, j)
                })
                .sum()
        } else {
            let mut s = ZERO;
            for j in first..m {
                s += visit(self, j)?;
            }
            Some(s)
        }
    }
}

/// [`torontonian`] with one determinant per subset (reference and fallback).
pub fn torontonian_direct(o: &Mat) -> C64 {
    let dim = o.nrows();
    assert!(dim.is_multiple_of(2));
    let m = dim / 2;
    let term = |mask: u64| -> C64 {
        let sel: Vec<usize> = (0..m).filter(|&i| (mask >> i) & 1 == 1).collect();
        let s = sel.len();
        let sign = if (m - s).is_multiple_of(2) { 1.0 } else { -1.0 };
        if s == 0 {
            return C64::new(sign, 0.0);
        }
        let idx: Vec<usize> = sel.iter().flat_map(|&i| [2 * i, 2 * i + 1]).collect();
        let sub = crate::linalg::submatrix(o, &idx, &idx);
        let id = Mat::identity(idx.len(), idx.len());
        let d = crate::linalg::det(&(id - sub));
        C64::new(sign, 0.0) / d.sqrt()
    };
    let total = 1u64 << m;
    if m <= 10 {
        (0..total).map(term).sum()
    } else {
        (0..total).into_par_iter().map(term).sum()
    }
}

/// Double factorial `(2n-1)!!` (number of perfect matchings of `K_2n`).
pub fn double_factorial_odd(n: usize) -> f64 {
    (1..=n).map(|k| (2 * k - 1) as f64).product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{Rng, random_complex, random_symmetric};

    #[test]
    fn schur_matches_matchings() {
        let mut rng = Rng::new(19);
        for n in [2, 4, 6, 8, 10, 12, 14, 16, 18] {
            let a = random_symmetric(n, &mut rng);
            for loops in [false, true] {
                let mut b = a.clone();
                if !loops {
                    for i in 0..n {
                        b[(i, i)] = ZERO;
                    }
                }
                let (t, m) = (haf_schur(&b, loops), haf_matchings(&b, loops));
                assert!(
                    (t - m).norm() < 1e-10 * m.norm().max(1.0),
                    "n={n} loops={loops}: {t} vs {m}"
                );
            }
        }
    }

    #[test]
    fn trace_kernel_matches_matchings() {
        let mut rng = Rng::new(9);
        for n in [2, 4, 6, 8, 12, 14, 16, 18] {
            let a = random_symmetric(n, &mut rng);
            for loops in [false, true] {
                let mut b = a.clone();
                if !loops {
                    for i in 0..n {
                        b[(i, i)] = ZERO;
                    }
                }
                let (t, m) = (haf_traces(&b, loops, n >= 12), haf_matchings(&b, loops));
                assert!(
                    (t - m).norm() < 1e-10 * m.norm().max(1.0),
                    "n={n} loops={loops}: {t} vs {m}"
                );
            }
        }
    }

    #[test]
    fn torontonian_recursive_matches_direct() {
        let mut rng = Rng::new(5);
        for m in [1, 2, 3, 5, 8, 12, 13] {
            let dim = 2 * m;
            // physical: 1 - O Hermitian positive definite, eigenvalues in (0.3, 1]
            let x = random_complex(dim, dim, &mut rng);
            let h = &x * x.adjoint();
            let sc = 0.7 / h.norm();
            let o_phys = h * C64::new(sc, 0.0);
            // and a general complex matrix of the same size
            let o_gen = random_complex(dim, dim, &mut rng) * C64::new(0.15, 0.0);
            for o in [o_phys, o_gen] {
                let (r, d) = (torontonian(&o), torontonian_direct(&o));
                assert!(
                    (r - d).norm() < 1e-10 * d.norm().max(1.0),
                    "m={m}: {r} vs {d}"
                );
            }
        }
    }

    #[test]
    fn hafnian_matches_bruteforce() {
        let mut rng = Rng::new(21);
        for n in [2, 4, 6, 8, 10] {
            let a = random_symmetric(n, &mut rng);
            let b = hafnian_bruteforce(&a, false);
            let h = hafnian(&a);
            assert!(
                (h - b).norm() < 1e-9 * b.norm().max(1.0),
                "haf n={n}: {h} vs {b}"
            );
            let bl = hafnian_bruteforce(&a, true);
            let hl = loop_hafnian(&a);
            assert!(
                (hl - bl).norm() < 1e-9 * bl.norm().max(1.0),
                "lhaf n={n}: {hl} vs {bl}"
            );
        }
        for n in [3, 5] {
            let a = random_symmetric(n, &mut rng);
            let bl = hafnian_bruteforce(&a, true);
            assert!((loop_hafnian(&a) - bl).norm() < 1e-9 * bl.norm().max(1.0));
        }
    }

    #[test]
    fn batch_on_one_thread_matches_threaded_call() {
        // inside a batch item Auto takes the matching sum up to 24-28 vertices;
        // a single call on the full pool takes the threaded paths
        let mut rng = Rng::new(31);
        for n in [18, 20, 22] {
            let a = random_symmetric(n, &mut rng);
            for loops in [false, true] {
                let one =
                    crate::linalg::run_sequential(|| hafnian_with(&a, loops, HafnianMethod::Auto));
                let many = hafnian_with(&a, loops, HafnianMethod::Schur);
                assert!(
                    (one - many).norm() < 1e-9 * many.norm().max(1.0),
                    "n={n} loops={loops}: {one} vs {many}"
                );
            }
        }
    }

    #[test]
    fn hafnian_identities() {
        // all-ones: (2n-1)!!
        for n in 1..=6 {
            let a = Mat::from_element(2 * n, 2 * n, ONE);
            assert!((hafnian(&a).re - double_factorial_odd(n)).abs() < 1e-6);
        }
        // block-off-diagonal gives the permanent
        let mut rng = Rng::new(4);
        let b = random_complex(5, 5, &mut rng);
        let mut a = Mat::zeros(10, 10);
        a.view_mut((0, 5), (5, 5)).copy_from(&b);
        a.view_mut((5, 0), (5, 5)).copy_from(&b.transpose());
        let p = crate::permanent::permanent(&b);
        assert!((hafnian(&a) - p).norm() < 1e-9 * p.norm());
    }
}
