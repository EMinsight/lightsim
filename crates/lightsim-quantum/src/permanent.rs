//! Matrix permanents.
//!
//! The amplitude for photons entering modes `s` of a linear-optical
//! interferometer `U` to leave in modes `t` is
//! `perm(U[t, s]) / sqrt(prod s_j! prod t_i!)`, with rows and columns repeated
//! by their occupation numbers.
//!
//! * [`glynn`]: Glynn's formula with a Gray-code walk, `O(2^(n-1) n)`;
//!   eight walks over aligned blocks run side by side in SIMD lanes.
//! * [`ryser`]: Ryser's formula with a Gray-code walk, `O(2^n n)`.
//! * [`permanent`]: picks closed forms for `n <= 3`, Glynn otherwise, and
//!   splits the Gray-code walk over threads (rayon) from `n >= 15`.
//! * [`permanent_repeated`]: rows and columns with multiplicities, without
//!   expanding the matrix: Glynn's formula with multiplicities, `r_0 prod_(i>0)
//!   (r_i + 1)` terms over the side with fewer.
//! * [`permanent_batch`]: many permanents in parallel.

use crate::{C64, Mat};
use rayon::prelude::*;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Threads are used from this size on.
pub const PARALLEL_FROM: usize = 15;

/// Permanent of a square complex matrix (Glynn with Gray code; closed forms
/// for `n <= 3`; multithreaded from [`PARALLEL_FROM`]).
pub fn permanent(a: &Mat) -> C64 {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "permanent of a non-square matrix");
    match n {
        0 => ONE,
        1 => a[(0, 0)],
        2 => a[(0, 0)] * a[(1, 1)] + a[(0, 1)] * a[(1, 0)],
        3 => {
            a[(0, 0)] * (a[(1, 1)] * a[(2, 2)] + a[(1, 2)] * a[(2, 1)])
                + a[(0, 1)] * (a[(1, 0)] * a[(2, 2)] + a[(1, 2)] * a[(2, 0)])
                + a[(0, 2)] * (a[(1, 0)] * a[(2, 1)] + a[(1, 1)] * a[(2, 0)])
        }
        _ if n >= PARALLEL_FROM => glynn_parallel(a, rayon::current_num_threads() * 8),
        _ => glynn(a),
    }
}

/// Row-major copy as a flat vector (cache-friendly inner loops).
fn flat(a: &Mat) -> Vec<C64> {
    let n = a.nrows();
    let mut v = Vec::with_capacity(n * a.ncols());
    for i in 0..n {
        for j in 0..a.ncols() {
            v.push(a[(i, j)]);
        }
    }
    v
}

/// Glynn's formula, single thread:
/// `perm(A) = 2^(1-n) sum_{delta, delta_0 = +1} (prod_k delta_k) prod_j sum_i delta_i a_ij`.
pub fn glynn(a: &Mat) -> C64 {
    let n = a.nrows();
    if n == 0 {
        return ONE;
    }
    let f = flat(a);
    glynn_range(&f, n, 0, 1u64 << (n - 1)) / (1u64 << (n - 1)) as f64
}

/// Gray-code walks run side by side, one per SIMD lane. Walks that start on
/// multiples of a power of two `p` flip the same row at every one of their
/// first `p` steps (the lowest set bit of the step number), so their column
/// sums update with the same instructions, only the signs differ per lane.
const LANES: usize = 8;
/// Shorter blocks are walked one at a time.
const LANE_MIN_STEPS: u64 = 32;

/// Partial Glynn sum over Gray-code steps `[g0, g1)` (rows 1..n flip;
/// row 0 keeps delta = +1). `f` is row-major n x n. Aligned blocks of
/// [`LANES`] x `2^b` steps are walked in lanes, the rest one walk at a time.
fn glynn_range(f: &[C64], n: usize, g0: u64, g1: u64) -> C64 {
    let mut total = ZERO;
    let mut g = g0;
    while g < g1 {
        // the largest power of two p with g a multiple of p and LANES p steps left
        let left = g1 - g;
        let fit = 1u64 << (63 - (left / LANES as u64).max(1).leading_zeros());
        let p = if g == 0 {
            fit
        } else {
            fit.min(1u64 << g.trailing_zeros())
        };
        if p < LANE_MIN_STEPS {
            return total + walk(f, n, g, g1);
        }
        total += lanes(f, n, g, p);
        g += LANES as u64 * p;
    }
    total
}

/// The Glynn sum over steps `[g0, g0 + LANES p)`, with `p` a power of two
/// and `g0` a multiple of `p`: lane `k` walks `[g0 + k p, g0 + (k + 1) p)`.
fn lanes(f: &[C64], n: usize, g0: u64, p: u64) -> C64 {
    use wide::f64x8;
    const _: () = assert!(LANES == 8);
    let lane =
        |g: &dyn Fn(usize) -> f64| f64x8::new([g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7)]);
    let walks: Vec<Walk> = (0..LANES)
        .map(|k| Walk::at(f, n, g0 + k as u64 * p))
        .collect();
    // column sums and row signs, one walk per lane, real and imaginary apart
    let mut vr: Vec<f64x8> = (0..n).map(|j| lane(&|k| walks[k].v[j].re)).collect();
    let mut vi: Vec<f64x8> = (0..n).map(|j| lane(&|k| walks[k].v[j].im)).collect();
    let mut d: Vec<f64x8> = (0..n).map(|i| lane(&|k| walks[k].delta[i])).collect();
    let mut sign = lane(&|k| walks[k].sign);
    let (fr, fi): (Vec<f64>, Vec<f64>) = f.iter().map(|z| (z.re, z.im)).unzip();
    let one = f64x8::splat(1.0);
    let zero = f64x8::splat(0.0);
    let (mut tr, mut ti) = (zero, zero);
    let mut step = 0u64;
    loop {
        // the product of the column sums, two chains
        let (mut ar, mut ai, mut br, mut bi) = (one, zero, one, zero);
        for (x, y) in vr.as_chunks::<2>().0.iter().zip(vi.as_chunks::<2>().0) {
            (ar, ai) = (ar * x[0] - ai * y[0], ar * y[0] + ai * x[0]);
            (br, bi) = (br * x[1] - bi * y[1], br * y[1] + bi * x[1]);
        }
        if n % 2 == 1 {
            let (x, y) = (vr[n - 1], vi[n - 1]);
            (ar, ai) = (ar * x - ai * y, ar * y + ai * x);
        }
        tr += sign * (ar * br - ai * bi);
        ti += sign * (ar * bi + ai * br);
        sign = -sign;
        step += 1;
        if step == p {
            break;
        }
        // every lane flips row i (step < p and the starts are multiples of p)
        let i = step.trailing_zeros() as usize + 1;
        let two_d = d[i] + d[i];
        d[i] = -d[i];
        let rows = fr[i * n..(i + 1) * n].iter().zip(&fi[i * n..(i + 1) * n]);
        for ((x, y), (&a, &b)) in vr.iter_mut().zip(vi.iter_mut()).zip(rows) {
            *x -= f64x8::splat(a) * two_d;
            *y -= f64x8::splat(b) * two_d;
        }
    }
    C64::new(tr.reduce_add(), ti.reduce_add())
}

/// State of one Gray-code walk: the signs, the column sums
/// `v_j = sum_i delta_i a_ij` and the sign `prod_i delta_i`.
struct Walk {
    delta: Vec<f64>,
    v: Vec<C64>,
    sign: f64,
}

impl Walk {
    /// The walk at Gray-code step `g`.
    fn at(f: &[C64], n: usize, g: u64) -> Walk {
        let gray = g ^ (g >> 1);
        let delta: Vec<f64> = (0..n)
            .map(|i| {
                if i > 0 && (gray >> (i - 1)) & 1 == 1 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect();
        let mut v = vec![ZERO; n];
        for (i, &d) in delta.iter().enumerate() {
            for (vj, &a) in v.iter_mut().zip(&f[i * n..(i + 1) * n]) {
                *vj += a * d;
            }
        }
        let sign = if delta.iter().filter(|&&d| d < 0.0).count() % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        Walk { delta, v, sign }
    }

    /// Move to step `g` (from `g - 1`): flip the row given by the lowest set
    /// bit of `g`.
    #[inline(always)]
    fn flip(&mut self, f: &[C64], n: usize, g: u64) {
        let i = g.trailing_zeros() as usize + 1;
        let two_d = 2.0 * self.delta[i];
        for (vj, &a) in self.v.iter_mut().zip(&f[i * n..(i + 1) * n]) {
            *vj -= a * two_d;
        }
        self.delta[i] = -self.delta[i];
        self.sign = -self.sign;
    }
}

/// One Gray-code walk over steps `[g0, g1)`.
fn walk(f: &[C64], n: usize, g0: u64, g1: u64) -> C64 {
    let mut w = Walk::at(f, n, g0);
    let mut total = ZERO;
    let mut g = g0;
    loop {
        total += prod4(&w.v) * w.sign;
        g += 1;
        if g >= g1 {
            return total;
        }
        w.flip(f, n, g);
    }
}

/// Product of all entries with four independent partial products (shorter
/// dependency chains, more instruction-level parallelism).
#[inline(always)]
fn prod4(v: &[C64]) -> C64 {
    let n = v.len();
    let mut p = [ONE; 4];
    let mut j = 0;
    while j + 4 <= n {
        p[0] *= v[j];
        p[1] *= v[j + 1];
        p[2] *= v[j + 2];
        p[3] *= v[j + 3];
        j += 4;
    }
    while j < n {
        p[0] *= v[j];
        j += 1;
    }
    (p[0] * p[1]) * (p[2] * p[3])
}

/// Glynn's formula with the Gray-code walk split into `chunks` pieces run
/// on the rayon thread pool.
pub fn glynn_parallel(a: &Mat, chunks: usize) -> C64 {
    let n = a.nrows();
    if n < 4 {
        return permanent(a);
    }
    let f = flat(a);
    let total = 1u64 << (n - 1);
    // power-of-two pieces of at least one lane block, so that each walks in
    // lanes (see `lanes`): smaller pieces would fall back to one walk at a time
    let step = total
        .div_ceil((chunks.max(1) as u64).min(total))
        .next_power_of_two()
        .max(LANES as u64 * LANE_MIN_STEPS)
        .min(total);
    let chunks = total.div_ceil(step);
    let sum: C64 = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let g0 = c * step;
            let g1 = ((c + 1) * step).min(total);
            if g0 >= g1 {
                ZERO
            } else {
                glynn_range(&f, n, g0, g1)
            }
        })
        .sum();
    sum / total as f64
}

/// Ryser's formula with a Gray-code walk over column subsets:
/// `perm(A) = (-1)^n sum_S (-1)^|S| prod_i sum_{j in S} a_ij`.
pub fn ryser(a: &Mat) -> C64 {
    let n = a.nrows();
    if n == 0 {
        return ONE;
    }
    let f = flat(a);
    let mut rowsum = vec![ZERO; n];
    let mut inset = vec![false; n];
    let mut total = ZERO;
    let mut size = 0usize;
    for g in 1u64..(1u64 << n) {
        let j = g.trailing_zeros() as usize;
        let add = !inset[j];
        inset[j] = add;
        if add {
            size += 1;
            for i in 0..n {
                rowsum[i] += f[i * n + j];
            }
        } else {
            size -= 1;
            for i in 0..n {
                rowsum[i] -= f[i * n + j];
            }
        }
        let mut p = rowsum[0];
        for x in &rowsum[1..] {
            p *= *x;
        }
        if size.is_multiple_of(2) {
            total += p;
        } else {
            total -= p;
        }
    }
    if n.is_multiple_of(2) { total } else { -total }
}

/// Brute-force permanent over all permutations (reference for tests, n <= 9).
pub fn permanent_bruteforce(a: &Mat) -> C64 {
    let n = a.nrows();
    let mut idx: Vec<usize> = (0..n).collect();
    let mut total = ZERO;
    permute(&mut idx, 0, &mut |p| {
        let mut prod = ONE;
        for (i, &j) in p.iter().enumerate() {
            prod *= a[(i, j)];
        }
        total += prod;
    });
    total
}

/// Visit every permutation of `idx[k..]` (Heap-style recursion).
pub fn permute(idx: &mut Vec<usize>, k: usize, f: &mut impl FnMut(&[usize])) {
    if k == idx.len() {
        f(idx);
        return;
    }
    for i in k..idx.len() {
        idx.swap(k, i);
        permute(idx, k + 1, f);
        idx.swap(k, i);
    }
}

/// Permanent of `A` with row `i` repeated `rows[i]` times and column `j`
/// repeated `cols[j]` times (`sum rows == sum cols = N`), without expanding,
/// by Glynn's formula with multiplicities (Chin and Huh, Sci. Rep. 8, 6101
/// (2018); Shchesnovich, arXiv:1904.02013): the signs of the copies of a row
/// enter only through the number `k_i` of minus signs, so
///
/// `perm = 2^-(N-1) sum_k (-1)^(sum k) C(r_0 - 1, k_0) prod_(i>0) C(r_i, k_i)
///         prod_j (sum_i (r_i - 2 k_i) a_ij)^(c_j)`,
///
/// with one copy of row group 0 fixed to `+1` (`0 <= k_0 < r_0`,
/// `0 <= k_i <= r_i`). That is `r_0 prod_(i>0) (r_i + 1)` terms, summed over
/// the side (rows or columns) with fewer, the inner digits updated
/// incrementally and the outer ones split across threads.
pub fn permanent_repeated(a: &Mat, rows: &[usize], cols: &[usize]) -> C64 {
    assert_eq!(a.nrows(), rows.len());
    assert_eq!(a.ncols(), cols.len());
    let nr: usize = rows.iter().sum();
    let nc: usize = cols.iter().sum();
    assert_eq!(
        nr, nc,
        "row and column multiplicities must have the same total"
    );
    if nr == 0 {
        return ONE;
    }
    // drop zero multiplicities
    let ri: Vec<usize> = (0..rows.len()).filter(|&i| rows[i] > 0).collect();
    let ci: Vec<usize> = (0..cols.len()).filter(|&j| cols[j] > 0).collect();
    let r: Vec<usize> = ri.iter().map(|&i| rows[i]).collect();
    let c: Vec<usize> = ci.iter().map(|&j| cols[j]).collect();
    // all multiplicities 1: plain permanent
    if r.iter().all(|&x| x == 1) && c.iter().all(|&x| x == 1) {
        return permanent(&crate::linalg::submatrix(a, &ri, &ci));
    }
    let cost_r: f64 = r.iter().map(|&x| (x + 1) as f64).product();
    let cost_c: f64 = c.iter().map(|&x| (x + 1) as f64).product();
    let sub = crate::linalg::submatrix(a, &ri, &ci);
    if cost_r <= cost_c {
        glynn_rep(&sub, &r, &c, nr)
    } else {
        glynn_rep(&sub.transpose(), &c, &r, nr)
    }
}

/// `z^e` for the small exponents of photon multiplicities.
#[inline]
fn pow_small(z: C64, e: usize) -> C64 {
    match e {
        1 => z,
        2 => z * z,
        3 => z * z * z,
        4 => {
            let z2 = z * z;
            z2 * z2
        }
        _ => z.powu(e as u32),
    }
}

/// Sums with less work than this (terms x columns) run on one thread: below
/// about 1 ms of work, waking idle worker threads costs more than it saves.
const REP_PARALLEL_WORK: f64 = 262144.0;

fn glynn_rep(a: &Mat, r: &[usize], c: &[usize], n: usize) -> C64 {
    // the fixed group: the smallest multiplicity removes the largest share
    let g0 = (0..r.len()).min_by_key(|&i| r[i]).unwrap();
    let order: Vec<usize> = std::iter::once(g0)
        .chain((0..r.len()).filter(|&i| i != g0))
        .collect();
    let r: Vec<usize> = order.iter().map(|&i| r[i]).collect();
    let m = r.len();
    let q = c.len();
    let f: Vec<C64> = order
        .iter()
        .flat_map(|&i| (0..q).map(move |j| a[(i, j)]))
        .collect();
    // digit i runs over 0..=top[i] with weights w[i][k]
    let top: Vec<usize> = (0..m)
        .map(|i| if i == 0 { r[0] - 1 } else { r[i] })
        .collect();
    let w: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            (0..=top[i])
                .map(|k| crate::linalg::binomial(top[i], k))
                .collect()
        })
        .collect();
    // all signs +1: s_j = sum_i r_i a_ij
    let base: Vec<C64> = (0..q)
        .map(|j| (0..m).map(|i| f[i * q + j] * r[i] as f64).sum())
        .collect();
    let terms: f64 = top.iter().map(|&t| (t + 1) as f64).product();
    // outer digits (from the last) enumerated in parallel
    let threads = rayon::current_num_threads() as f64;
    let mut split = m;
    let mut outer = 1.0;
    if terms * q as f64 >= REP_PARALLEL_WORK && !crate::linalg::sequential() {
        while split > 1 && outer < 8.0 * threads {
            split -= 1;
            outer *= (top[split] + 1) as f64;
        }
    }
    let inner = |ko: &[usize]| -> C64 {
        // ko: digits split..m; inner odometer over digits 0..split
        let mut sums = base.clone();
        let mut sign_w = 1.0;
        let mut ksum = 0usize;
        for (t, &k) in ko.iter().enumerate() {
            let i = split + t;
            for j in 0..q {
                sums[j] -= f[i * q + j] * (2.0 * k as f64);
            }
            sign_w *= w[i][k];
            ksum += k;
        }
        let mut k = vec![0usize; split];
        let mut total = ZERO;
        // weight of the inner digits 1..split (digit 0 varies fastest)
        let mut w_rest: f64 = (1..split).map(|i| w[i][0]).product();
        loop {
            let wt = sign_w * w_rest * w[0][k[0]];
            let mut p = ONE;
            for j in 0..q {
                p *= pow_small(sums[j], c[j]);
            }
            total += if ksum.is_multiple_of(2) {
                p * wt
            } else {
                -p * wt
            };
            // odometer: a minus sign more in group i subtracts 2 a_ij
            let mut i = 0;
            loop {
                if i == split {
                    return total;
                }
                if k[i] < top[i] {
                    if i > 0 {
                        w_rest *= w[i][k[i] + 1] / w[i][k[i]];
                    }
                    k[i] += 1;
                    ksum += 1;
                    for j in 0..q {
                        sums[j] -= f[i * q + j] * 2.0;
                    }
                    break;
                }
                let back = 2.0 * k[i] as f64;
                for j in 0..q {
                    sums[j] += f[i * q + j] * back;
                }
                if i > 0 {
                    w_rest *= w[i][0] / w[i][k[i]];
                }
                ksum -= k[i];
                k[i] = 0;
                i += 1;
            }
        }
    };
    let combos: Vec<Vec<usize>> = (split..m).fold(vec![vec![]], |acc, i| {
        acc.into_iter()
            .flat_map(|v| {
                (0..=top[i]).map(move |k| {
                    let mut v2 = v.clone();
                    v2.push(k);
                    v2
                })
            })
            .collect()
    });
    let total: C64 = if combos.len() > 1 {
        combos.par_iter().map(|ko| inner(ko)).sum()
    } else {
        inner(&[])
    };
    total * 0.5f64.powi(n as i32 - 1)
}

/// [`permanent_repeated`] of many (matrix, row multiplicities, column
/// multiplicities) items, in parallel over the items.
pub fn permanent_repeated_batch(items: &[(Mat, Vec<usize>, Vec<usize>)]) -> Vec<C64> {
    items
        .par_iter()
        .map(|(a, r, c)| crate::linalg::run_sequential(|| permanent_repeated(a, r, c)))
        .collect()
}

/// Permanents of many matrices in parallel.
pub fn permanent_batch(mats: &[Mat]) -> Vec<C64> {
    mats.par_iter()
        .map(|m| {
            if m.nrows() >= PARALLEL_FROM {
                glynn(m)
            } else {
                permanent(m)
            }
        })
        .collect()
}

/// Expand rows/columns by multiplicities: `A[i repeated r_i, j repeated c_j]`.
pub fn expand(a: &Mat, rows: &[usize], cols: &[usize]) -> Mat {
    let ri: Vec<usize> = rows
        .iter()
        .enumerate()
        .flat_map(|(i, &m)| std::iter::repeat_n(i, m))
        .collect();
    let ci: Vec<usize> = cols
        .iter()
        .enumerate()
        .flat_map(|(j, &m)| std::iter::repeat_n(j, m))
        .collect();
    crate::linalg::submatrix(a, &ri, &ci)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{Rng, random_complex};

    #[test]
    fn formulas_agree() {
        let mut rng = Rng::new(11);
        for n in 1..=8 {
            let a = random_complex(n, n, &mut rng);
            let b = permanent_bruteforce(&a);
            let tol = 1e-9 * b.norm().max(1.0);
            assert!((glynn(&a) - b).norm() < tol, "glynn n={n}");
            assert!((ryser(&a) - b).norm() < tol, "ryser n={n}");
            assert!((glynn_parallel(&a, 5) - b).norm() < tol, "glynn_par n={n}");
            assert!((permanent(&a) - b).norm() < tol, "perm n={n}");
        }
    }

    #[test]
    fn lanes_match_one_walk() {
        // any range (aligned or not, any length) walked in lanes equals the
        // same range walked one step at a time; odd and even sizes
        let mut rng = Rng::new(17);
        for n in [9usize, 12, 13] {
            let a = random_complex(n, n, &mut rng);
            let f = flat(&a);
            let total = 1u64 << (n - 1);
            for (g0, g1) in [
                (0, total),
                (1, total),
                (3, total - 5),
                (256, 1280),
                (777, 2049),
            ] {
                let g1 = g1.min(total);
                if g0 >= g1 {
                    continue;
                }
                let w = walk(&f, n, g0, g1);
                let l = glynn_range(&f, n, g0, g1);
                assert!(
                    (w - l).norm() < 1e-10 * w.norm().max(1.0),
                    "n={n} [{g0},{g1}): {w} vs {l}"
                );
            }
            // the threaded split (power-of-two pieces) for several piece counts
            let one = glynn(&a);
            for chunks in [1, 3, 7, 160] {
                let p = glynn_parallel(&a, chunks);
                assert!(
                    (p - one).norm() < 1e-10 * one.norm(),
                    "n={n} chunks={chunks}"
                );
            }
        }
        // against the sum over permutations at the largest affordable size
        let a = random_complex(9, 9, &mut rng);
        let b = permanent_bruteforce(&a);
        assert!((glynn(&a) - b).norm() < 1e-11 * b.norm());
    }

    #[test]
    fn repeated_parallel_matches_sequential() {
        // 6 x 6 with multiplicities 6 (36 photons, ~6e5 work): the threaded
        // split against the same sum on one thread
        let mut rng = Rng::new(13);
        let a = random_complex(6, 6, &mut rng) * C64::new(0.4, 0.0);
        let r = [6usize; 6];
        let par = permanent_repeated(&a, &r, &r);
        let seq = crate::linalg::run_sequential(|| permanent_repeated(&a, &r, &r));
        // summation order differs: round-off of a heavily cancelling sum
        assert!(
            (par - seq).norm() < 1e-9 * seq.norm().max(1.0),
            "{par} vs {seq}"
        );
    }

    #[test]
    fn repeated_parallel_matches_expanded() {
        // 8 x 8, 22 photons, uneven multiplicities: the parallel split runs
        let mut rng = Rng::new(11);
        let a = random_complex(8, 8, &mut rng) * C64::new(0.5, 0.0);
        let rows = [3, 3, 2, 3, 3, 3, 2, 3];
        let cols = [2, 3, 3, 3, 2, 3, 3, 3];
        let p = permanent(&expand(&a, &rows, &cols));
        let q = permanent_repeated(&a, &rows, &cols);
        assert!((p - q).norm() < 1e-9 * p.norm().max(1.0), "{p} vs {q}");
    }

    #[test]
    fn repeated_matches_expanded() {
        let mut rng = Rng::new(7);
        let a = random_complex(4, 3, &mut rng);
        let rows = [2, 0, 1, 1];
        let cols = [1, 3, 0];
        let e = expand(&a, &rows, &cols);
        let p = permanent_bruteforce(&e);
        let q = permanent_repeated(&a, &rows, &cols);
        assert!((p - q).norm() < 1e-9 * p.norm().max(1.0), "{p} vs {q}");
    }
}
