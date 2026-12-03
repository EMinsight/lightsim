//! lightsim-quantum device kernels: matrix permanents in double precision.
//!
//! Compiled to PTX by NVIDIA's cuda-oxide backend (`cargo oxide build`); the
//! host crate (`crates/lightsim-quantum-cuda`) loads the PTX with `cuda-core`
//! and launches the kernels by name, so the signatures are an ABI: device
//! pointers are passed as raw pointers (64-bit), scalars as their native
//! types. Keep `crates/lightsim-quantum-cuda/src/lib.rs` in sync.
//!
//! Matrices are row-major with interleaved complex entries
//! `a[2 (i n + j)] = Re a_ij`, `a[2 (i n + j) + 1] = Im a_ij`, `n <= 64`.
//!
//! Both kernels evaluate Glynn's formula
//! `perm(A) = 2^(1-n) sum_delta (prod_k delta_k) prod_j sum_i delta_i a_ij`
//! (`delta_0 = +1`) by a Gray-code walk that flips one `delta` per step and
//! updates the column sums in O(n); the `2^(1-n)` factor is applied on the host.
//!
//! * `perm_glynn_chunks`: one large permanent, the walk split into equal
//!   chunks, one per thread; each thread writes its partial sum and the host
//!   adds them (no atomics).
//! * `perm_glynn_batch`: many small permanents of the same size, one per thread.
//! * `slos_level`, `slos_finalize`: full output distributions by adding one
//!   photon at a time (SLOS); one thread per output occupation, which it
//!   unranks from its index (stars and bars, colexicographic bar positions)
//!   and fills by gathering its predecessors' amplitudes. Memory-bound: this
//!   is where the GPU's bandwidth pays for state vectors of 10^8-10^9 entries.
//! * `fma_rate_f64`, `fma_rate_f32`: peak multiply-add rates of the card.
//! * `haf_matchings_batch`: exact (loop) hafnians of many matrices, one block
//!   per matrix (the memoised sum over matchings).
//! * `perm_rep_batch`: permanents with repeated rows and columns of many
//!   items, one per thread (Glynn's formula with multiplicities).
//! * `rec_level`, `rec_take`, `rec_grad`: the Bargmann recurrence of Fock
//!   amplitudes (density matrices of Gaussian states) level by level (all
//!   multi-indices of one total order in one launch), a gather of the entries
//!   the caller needs, and the backward pass over the entries with a non-zero
//!   upstream gradient.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// Partial Glynn sum over Gray-code steps `[g0, g1)` of the row-major
    /// interleaved matrix at `a` (a macro rather than a device function, the
    /// way lightsim's kernels share code); evaluates to (re, im).
    macro_rules! glynn_range {
        ($a:expr, $n:expr, $g0:expr, $g1:expr) => {{
            let a: *const f64 = $a;
            let n: usize = $n;
            let g0: u64 = $g0;
            let g1: u64 = $g1;
            let mut vr = [0.0f64; 64];
            let mut vi = [0.0f64; 64];
            let mut gray = g0 ^ (g0 >> 1);
            let mut negs = 0u32;
            for i in 0..n {
                let d = if i > 0 && (gray >> (i - 1)) & 1 == 1 {
                    -1.0f64
                } else {
                    1.0f64
                };
                if d < 0.0 {
                    negs += 1;
                }
                let row = a.add(2 * i * n);
                for j in 0..n {
                    vr[j] += d * *row.add(2 * j);
                    vi[j] += d * *row.add(2 * j + 1);
                }
            }
            let mut sign = if negs % 2 == 0 { 1.0f64 } else { -1.0f64 };
            let mut accr = 0.0f64;
            let mut acci = 0.0f64;
            let mut g = g0;
            loop {
                // four independent partial products (shorter dependency chains)
                let (mut ar, mut ai) = (1.0f64, 0.0f64);
                let (mut br, mut bi) = (1.0f64, 0.0f64);
                let (mut cr, mut ci) = (1.0f64, 0.0f64);
                let (mut dr, mut di) = (1.0f64, 0.0f64);
                let mut j = 0usize;
                while j + 4 <= n {
                    let t = ar * vr[j] - ai * vi[j];
                    ai = ar * vi[j] + ai * vr[j];
                    ar = t;
                    let t = br * vr[j + 1] - bi * vi[j + 1];
                    bi = br * vi[j + 1] + bi * vr[j + 1];
                    br = t;
                    let t = cr * vr[j + 2] - ci * vi[j + 2];
                    ci = cr * vi[j + 2] + ci * vr[j + 2];
                    cr = t;
                    let t = dr * vr[j + 3] - di * vi[j + 3];
                    di = dr * vi[j + 3] + di * vr[j + 3];
                    dr = t;
                    j += 4;
                }
                while j < n {
                    let t = ar * vr[j] - ai * vi[j];
                    ai = ar * vi[j] + ai * vr[j];
                    ar = t;
                    j += 1;
                }
                let (abr, abi) = (ar * br - ai * bi, ar * bi + ai * br);
                let (cdr, cdi) = (cr * dr - ci * di, cr * di + ci * dr);
                let pr = abr * cdr - abi * cdi;
                let pi = abr * cdi + abi * cdr;
                accr += sign * pr;
                acci += sign * pi;
                g += 1;
                if g >= g1 {
                    break;
                }
                // row to flip: 1 + number of trailing zeros of g
                let mut tz = 0usize;
                let mut x = g;
                while x & 1 == 0 {
                    x >>= 1;
                    tz += 1;
                }
                let bit = 1u64 << tz;
                let two_d = if gray & bit != 0 { -2.0f64 } else { 2.0f64 };
                gray ^= bit;
                let row = a.add(2 * (tz + 1) * n);
                for j in 0..n {
                    vr[j] -= two_d * *row.add(2 * j);
                    vi[j] -= two_d * *row.add(2 * j + 1);
                }
                sign = -sign;
            }
            (accr, acci)
        }};
    }

    /// One permanent of size `n`, thread `t` summing Gray-code steps
    /// `[t * steps, min((t + 1) * steps, total))` with `total = 2^(n-1)`;
    /// writes `out[2t]`, `out[2t+1]` (zero for threads past the end).
    /// Launch: 1-D, at least `ceil(total / steps)` threads.
    #[kernel]
    pub unsafe fn perm_glynn_chunks(
        a: *const f64,
        n: u32,
        steps: u64,
        total: u64,
        nthreads: u64,
        out: *mut f64,
    ) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= nthreads {
            return;
        }
        let g0 = t * steps;
        let mut r = (0.0f64, 0.0f64);
        if g0 < total {
            let g1 = if g0 + steps < total {
                g0 + steps
            } else {
                total
            };
            r = unsafe { glynn_range!(a, n as usize, g0, g1) };
        }
        unsafe {
            *out.add(2 * t as usize) = r.0;
            *out.add(2 * t as usize + 1) = r.1;
        }
    }

    /// `count` permanents of size `n`, matrix `t` at `mats + 2 t n^2`; writes
    /// the unscaled Glynn sum to `out[2t]`, `out[2t+1]`. Launch: 1-D, `count` threads.
    #[kernel]
    pub unsafe fn perm_glynn_batch(mats: *const f64, n: u32, count: u64, out: *mut f64) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= count {
            return;
        }
        let nn = n as usize;
        let total = 1u64 << (nn - 1);
        let r = unsafe { glynn_range!(mats.add(2 * nn * nn * t as usize), nn, 0, total) };
        unsafe {
            *out.add(2 * t as usize) = r.0;
            *out.add(2 * t as usize + 1) = r.1;
        }
    }
}

#[cuda_module]
pub mod slos_kernels {
    use super::*;

    /// Largest `b` in `[lo, hi)` with `C(b, i) <= r` (binary search; the
    /// binomials increase with `b`). `binom` is row-major `(bdim x bdim)`.
    macro_rules! largest_b {
        ($binom:expr, $bdim:expr, $i:expr, $r:expr, $lo:expr, $hi:expr) => {{
            let mut lo: usize = $lo;
            let mut hi: usize = $hi; // C(lo, i) <= r < C(hi, i) (hi may be one past the table)
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if *$binom.add(mid * $bdim + $i) <= $r {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        }};
    }

    /// One SLOS level: for the occupation `t` of rank `idx` (m modes, k
    /// photons), `out[idx] = sum_{r: t_r > 0} col[r] prev[rank(t - e_r)]`.
    /// Complex arrays interleaved. Launch: 1-D, `total` threads.
    #[kernel]
    pub unsafe fn slos_level(
        prev: *const f64,
        out: *mut f64,
        col: *const f64,
        binom: *const u64,
        bdim: u32,
        m: u32,
        k: u32,
        total: u64,
    ) {
        let idx = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if idx >= total {
            return;
        }
        let bd = bdim as usize;
        let mm = m as usize;
        let limit = (m + k - 1) as usize;
        let mut r = idx;
        let mut acc_sum: u64 = 0;
        let mut prev_b = limit;
        let mut accr = 0.0f64;
        let mut acci = 0.0f64;
        unsafe {
            let mut i = mm - 1;
            while i >= 1 {
                let b = largest_b!(binom, bd, i, r, i - 1, prev_b);
                r -= *binom.add(b * bd + i);
                if prev_b - b - 1 > 0 {
                    let p = (idx - acc_sum) as usize;
                    let (pr, pi) = (*prev.add(2 * p), *prev.add(2 * p + 1));
                    let (cr, ci) = (*col.add(2 * i), *col.add(2 * i + 1));
                    accr += cr * pr - ci * pi;
                    acci += cr * pi + ci * pr;
                }
                if b >= 1 {
                    acc_sum += *binom.add((b - 1) * bd + (i - 1));
                }
                prev_b = b;
                i -= 1;
            }
            if prev_b > 0 {
                let p = (idx - acc_sum) as usize;
                let (pr, pi) = (*prev.add(2 * p), *prev.add(2 * p + 1));
                let (cr, ci) = (*col, *col.add(1));
                accr += cr * pr - ci * pi;
                acci += cr * pi + ci * pr;
            }
            *out.add(2 * idx as usize) = accr;
            *out.add(2 * idx as usize + 1) = acci;
        }
    }

    /// Probabilities `|c(t)|^2 prod t! / prod s!` from the last level's
    /// coefficients (`fact[j] = j!`, `inv_sfac = 1 / prod s!`).
    #[kernel]
    pub unsafe fn slos_finalize(
        c: *const f64,
        p: *mut f64,
        binom: *const u64,
        fact: *const f64,
        bdim: u32,
        m: u32,
        n: u32,
        total: u64,
        inv_sfac: f64,
    ) {
        let idx = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if idx >= total {
            return;
        }
        let bd = bdim as usize;
        let mm = m as usize;
        let limit = (m + n - 1) as usize;
        let mut r = idx;
        let mut prev_b = limit;
        let mut tf = 1.0f64;
        unsafe {
            let mut i = mm - 1;
            while i >= 1 {
                let b = largest_b!(binom, bd, i, r, i - 1, prev_b);
                r -= *binom.add(b * bd + i);
                tf *= *fact.add(prev_b - b - 1);
                prev_b = b;
                i -= 1;
            }
            tf *= *fact.add(prev_b);
            let (cr, ci) = (*c.add(2 * idx as usize), *c.add(2 * idx as usize + 1));
            *p.add(idx as usize) = (cr * cr + ci * ci) * tf * inv_sfac;
        }
    }
}

#[cuda_module]
pub mod rec_kernels {
    use super::*;

    /// Decode the flat row-major index `f` of a box (`d` dimensions, cutoffs
    /// `cut`, strides `stride`) into `n` (a local `[u32; 16]`).
    macro_rules! decode {
        ($f:expr, $d:expr, $cut:expr, $stride:expr, $n:expr) => {{
            let f: u64 = $f;
            let d: usize = $d;
            let mut k = 0usize;
            while k < d {
                $n[k] = ((f / *$stride.add(k)) % (*$cut.add(k) as u64)) as u32;
                k += 1;
            }
        }};
    }

    /// One level of the Bargmann recurrence
    /// `F_n = (b_i F_{n-e_i} + sum_j A_ij sqrt(n_j - delta_ij) F_{n-e_i-e_j}) / sqrt(n_i)`
    /// (`i` = first non-zero index of `n`) for the `count` multi-indices
    /// `order[off..off+count]` (flat indices of one level: every amplitude they
    /// read is on a lower level). `psi`, `a` (`d x d` row-major) and `b` are
    /// complex interleaved; `sq[k] = sqrt(k)`. Launch: 1-D, `count` threads.
    #[kernel]
    pub unsafe fn rec_level(
        psi: *mut f64,
        order: *const u32,
        off: u64,
        count: u64,
        d: u32,
        cut: *const u32,
        stride: *const u64,
        a: *const f64,
        b: *const f64,
        sq: *const f64,
    ) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= count {
            return;
        }
        let dd = d as usize;
        let mut n = [0u32; 16];
        unsafe {
            let f = *order.add((off + t) as usize) as u64;
            decode!(f, dd, cut, stride, n);
            let mut i = 0usize;
            while i < dd && n[i] == 0 {
                i += 1;
            }
            let fi = f - *stride.add(i);
            let (pr, pi) = (*psi.add(2 * fi as usize), *psi.add(2 * fi as usize + 1));
            let (br, bi) = (*b.add(2 * i), *b.add(2 * i + 1));
            let mut accr = br * pr - bi * pi;
            let mut acci = br * pi + bi * pr;
            let mut j = 0usize;
            while j < dd {
                let nj = if j == i { n[j] - 1 } else { n[j] };
                if nj > 0 {
                    let g = (fi - *stride.add(j)) as usize;
                    let (qr, qi) = (*psi.add(2 * g), *psi.add(2 * g + 1));
                    let s = *sq.add(nj as usize);
                    let (ar, ai) = (*a.add(2 * (i * dd + j)) * s, *a.add(2 * (i * dd + j) + 1) * s);
                    accr += ar * qr - ai * qi;
                    acci += ar * qi + ai * qr;
                }
                j += 1;
            }
            let inv = 1.0f64 / *sq.add(n[i] as usize);
            *psi.add(2 * f as usize) = accr * inv;
            *psi.add(2 * f as usize + 1) = acci * inv;
        }
    }

    /// Gather `out[k] = psi[idx[k]]` (complex interleaved). Launch: `count` threads.
    #[kernel]
    pub unsafe fn rec_take(psi: *const f64, idx: *const u32, count: u64, out: *mut f64) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= count {
            return;
        }
        unsafe {
            let f = *idx.add(t as usize) as usize;
            *out.add(2 * t as usize) = *psi.add(2 * f);
            *out.add(2 * t as usize + 1) = *psi.add(2 * f + 1);
        }
    }

    /// Backward pass of the recurrence for the entries `idx[k]` with upstream
    /// gradients `g[k]` (complex interleaved): thread `k` writes, at
    /// `out + 2 k (d + d^2)`, its terms of `g_b[i] = conj(sqrt(n_i) F_{n-e_i}) g`
    /// (`d` entries) and `g_A[i][j] = conj(sqrt(n_i (n_j - delta_ij)) F_{n-e_i-e_j} / 2) g`
    /// (`d^2` entries, row-major); the host adds them up. Launch: `count` threads.
    #[kernel]
    pub unsafe fn rec_grad(
        psi: *const f64,
        idx: *const u32,
        g: *const f64,
        count: u64,
        d: u32,
        cut: *const u32,
        stride: *const u64,
        sq: *const f64,
        out: *mut f64,
    ) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= count {
            return;
        }
        let dd = d as usize;
        let mut n = [0u32; 16];
        unsafe {
            let f = *idx.add(t as usize) as u64;
            decode!(f, dd, cut, stride, n);
            let (gr, gi) = (*g.add(2 * t as usize), *g.add(2 * t as usize + 1));
            let base = out.add(2 * (t as usize) * (dd + dd * dd));
            let mut i = 0usize;
            while i < dd {
                let (mut sbr, mut sbi) = (0.0f64, 0.0f64);
                if n[i] > 0 {
                    let fi = f - *stride.add(i);
                    let s = *sq.add(n[i] as usize);
                    let (pr, pi) = (*psi.add(2 * fi as usize) * s, *psi.add(2 * fi as usize + 1) * s);
                    // conj(p) g
                    sbr = pr * gr + pi * gi;
                    sbi = pr * gi - pi * gr;
                }
                *base.add(2 * i) = sbr;
                *base.add(2 * i + 1) = sbi;
                let mut j = 0usize;
                while j < dd {
                    let (mut sar, mut sai) = (0.0f64, 0.0f64);
                    let nj = if j == i { n[j] as i64 - 1 } else { n[j] as i64 };
                    if n[i] > 0 && nj > 0 {
                        let fij = (f - *stride.add(i) - *stride.add(j)) as usize;
                        let s = 0.5 * *sq.add(n[i] as usize) * *sq.add(nj as usize);
                        let (pr, pi) = (*psi.add(2 * fij) * s, *psi.add(2 * fij + 1) * s);
                        sar = pr * gr + pi * gi;
                        sai = pr * gi - pi * gr;
                    }
                    let o = 2 * (dd + i * dd + j);
                    *base.add(o) = sar;
                    *base.add(o + 1) = sai;
                    j += 1;
                }
                i += 1;
            }
        }
    }
}

/// Batched exact (loop) hafnians by the memoised sum over matchings: one
/// block per matrix, the threads splitting each step's sets.
///
/// After `s` steps (each removing the lowest unmatched vertex, alone with
/// loops or with a partner) the unmatched set is a `k`-subset of `[s, n)`.
/// Level `(s, k)` holds those subsets in colexicographic order of their
/// positions `p = v - s` (rank `sum_t C(p_t, t + 1)`), at
/// `scratch + 2 (mat * per_mat + level_off[s * w + k] + rank)`. Steps are
/// processed from the last to the first, a block barrier between steps.
#[cuda_module]
pub mod haf_kernels {
    use super::*;

    /// `count` matrices of size `n` (row-major interleaved complex) at
    /// `mats + 2 n^2 t`. `binom[x * w + y] = C(x, y)` (`w = n + 1`, zero for
    /// `y > x`); `level_off[s * w + k]`: offset of level `(s, k)` within a
    /// matrix's `per_mat` sets (`u64::MAX` if the level is not reached).
    /// Writes `out[2t]`, `out[2t+1]`. Launch: `count` blocks.
    #[kernel]
    pub unsafe fn haf_matchings_batch(
        mats: *const f64,
        n: u32,
        loops: u32,
        count: u64,
        binom: *const u64,
        level_off: *const u64,
        per_mat: u64,
        scratch: *mut f64,
        out: *mut f64,
    ) {
        let t = thread::blockIdx_x() as u64;
        if t >= count {
            return;
        }
        let tid = thread::threadIdx_x() as u64;
        let nt = thread::blockDim_x() as u64;
        let nn = n as usize;
        let w = nn + 1;
        let a = unsafe { mats.add(2 * nn * nn * t as usize) };
        let base = unsafe { scratch.add(2 * (t * per_mat) as usize) };
        let cb = |x: usize, y: usize| -> u64 { unsafe { *binom.add(x * w + y) } };
        let mut pos = [0usize; 64];
        let mut pre = [0u64; 65];
        let mut suf = [0u64; 65];
        let mut s = nn as isize;
        while s >= 0 {
            let su = s as usize;
            let mut k = 0usize;
            while k + su <= nn {
                let off = unsafe { *level_off.add(su * w + k) };
                if off != u64::MAX {
                    let states = cb(nn - su, k);
                    let mut idx = tid;
                    while idx < states {
                        let (vr, vi);
                        if k == 0 {
                            vr = 1.0f64;
                            vi = 0.0f64;
                        } else {
                            // unrank idx (colex) into positions pos[0..k)
                            let mut r = idx;
                            let mut hi = nn - su; // positions < hi
                            let mut tt = k;
                            while tt > 0 {
                                tt -= 1;
                                let mut p = hi - 1;
                                while cb(p, tt + 1) > r {
                                    p -= 1;
                                }
                                pos[tt] = p;
                                r -= cb(p, tt + 1);
                                hi = p;
                            }
                            pre[1] = 0;
                            let mut q = 1usize;
                            while q < k {
                                pre[q + 1] = pre[q] + cb(pos[q] - 1, q);
                                q += 1;
                            }
                            suf[k] = 0;
                            let mut q2 = k;
                            while q2 > 1 {
                                q2 -= 1;
                                suf[q2] = suf[q2 + 1] + cb(pos[q2] - 1, q2 - 1);
                            }
                            let i = pos[0] + su;
                            let row = unsafe { a.add(2 * i * nn) };
                            let mut ar = 0.0f64;
                            let mut ai = 0.0f64;
                            if loops != 0 {
                                let o1 = unsafe { *level_off.add((su + 1) * w + k - 1) };
                                let src = unsafe { base.add(2 * (o1 + pre[k]) as usize) };
                                let (xr, xi) = unsafe { (*row.add(2 * i), *row.add(2 * i + 1)) };
                                let (yr, yi) = unsafe { (*src, *src.add(1)) };
                                ar += xr * yr - xi * yi;
                                ai += xr * yi + xi * yr;
                            }
                            if k >= 2 {
                                let o2 = unsafe { *level_off.add((su + 1) * w + k - 2) };
                                let mut q3 = 1usize;
                                while q3 < k {
                                    let j = pos[q3] + su;
                                    let src = unsafe { base.add(2 * (o2 + pre[q3] + suf[q3 + 1]) as usize) };
                                    let (xr, xi) = unsafe { (*row.add(2 * j), *row.add(2 * j + 1)) };
                                    let (yr, yi) = unsafe { (*src, *src.add(1)) };
                                    ar += xr * yr - xi * yi;
                                    ai += xr * yi + xi * yr;
                                    q3 += 1;
                                }
                            }
                            vr = ar;
                            vi = ai;
                        }
                        let dst = unsafe { base.add(2 * (off + idx) as usize) };
                        unsafe {
                            *dst = vr;
                            *dst.add(1) = vi;
                        }
                        idx += nt;
                    }
                }
                k += 1;
            }
            thread::sync_threads();
            s -= 1;
        }
        if tid == 0 {
            let off = unsafe { *level_off.add(nn) }; // level (0, n)
            let src = unsafe { base.add(2 * off as usize) };
            unsafe {
                *out.add(2 * t as usize) = *src;
                *out.add(2 * t as usize + 1) = *src.add(1);
            }
        }
    }
}

/// Batched permanents with repeated rows and columns, one item per thread.
#[cuda_module]
pub mod perm_rep_kernels {
    use super::*;

    /// `count` items: matrix `t` (`m x q`, row-major interleaved complex) at
    /// `mats + 2 m q t`, row multiplicities `rows[m t .. m t + m]`, column
    /// multiplicities `cols[q t .. q t + q]` (same totals `N`). Glynn's
    /// formula with multiplicities, one copy of the first row with a nonzero
    /// multiplicity fixed to `+1`; the `2^-(N-1)` factor is applied on the
    /// host. `binom` is `(w x w)`, `w = max multiplicity + 1`. Writes
    /// `out[2t]`, `out[2t+1]`. Launch: 1-D, `count` threads; `m, q <= 32`.
    #[kernel]
    pub unsafe fn perm_rep_batch(
        mats: *const f64,
        m: u32,
        q: u32,
        rows: *const u64,
        cols: *const u64,
        count: u64,
        binom: *const f64,
        w: u32,
        out: *mut f64,
    ) {
        let t = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
            + thread::threadIdx_x() as u64;
        if t >= count {
            return;
        }
        let (mu, qu, wu) = (m as usize, q as usize, w as usize);
        let a = unsafe { mats.add(2 * mu * qu * t as usize) };
        let r = unsafe { rows.add(mu * t as usize) };
        let c = unsafe { cols.add(qu * t as usize) };
        // fixed group: the first row with a nonzero multiplicity
        let mut g0 = 0usize;
        while g0 < mu && unsafe { *r.add(g0) } == 0 {
            g0 += 1;
        }
        // digit i runs over 0..=top[i] minus signs; base sums with all +1
        let mut top = [0u64; 32];
        let mut k = [0u64; 32];
        let mut sr = [0.0f64; 32];
        let mut si = [0.0f64; 32];
        for i in 0..mu {
            let ri = unsafe { *r.add(i) };
            top[i] = if i == g0 { ri - 1 } else { ri };
            for j in 0..qu {
                sr[j] += ri as f64 * unsafe { *a.add(2 * (i * qu + j)) };
                si[j] += ri as f64 * unsafe { *a.add(2 * (i * qu + j) + 1) };
            }
        }
        let (mut tr, mut ti) = (0.0f64, 0.0f64);
        let mut ksum = 0u64;
        loop {
            // weight prod_i C(top_i, k_i), sign (-1)^(sum k)
            let mut wt = 1.0f64;
            for i in 0..mu {
                wt *= unsafe { *binom.add(top[i] as usize * wu + k[i] as usize) };
            }
            if ksum % 2 == 1 {
                wt = -wt;
            }
            // prod_j s_j^(c_j)
            let (mut pr, mut pi) = (1.0f64, 0.0f64);
            for j in 0..qu {
                let cj = unsafe { *c.add(j) };
                let mut e = 0u64;
                while e < cj {
                    let nr = pr * sr[j] - pi * si[j];
                    pi = pr * si[j] + pi * sr[j];
                    pr = nr;
                    e += 1;
                }
            }
            tr += wt * pr;
            ti += wt * pi;
            // odometer: a minus sign more in row group i subtracts 2 a_ij
            let mut i = 0usize;
            loop {
                if i == mu {
                    unsafe {
                        *out.add(2 * t as usize) = tr;
                        *out.add(2 * t as usize + 1) = ti;
                    }
                    return;
                }
                if k[i] < top[i] {
                    k[i] += 1;
                    ksum += 1;
                    for j in 0..qu {
                        sr[j] -= 2.0 * unsafe { *a.add(2 * (i * qu + j)) };
                        si[j] -= 2.0 * unsafe { *a.add(2 * (i * qu + j) + 1) };
                    }
                    break;
                }
                let back = 2.0 * k[i] as f64;
                for j in 0..qu {
                    sr[j] += back * unsafe { *a.add(2 * (i * qu + j)) };
                    si[j] += back * unsafe { *a.add(2 * (i * qu + j) + 1) };
                }
                ksum -= k[i];
                k[i] = 0;
                i += 1;
            }
        }
    }
}

/// Peak multiply-add rates: eight independent chains per thread, so that the
/// FMA latency is hidden and the count is the card's throughput.
#[cuda_module]
pub mod rate_kernels {
    use super::*;
    use cuda_device::float;

    macro_rules! chains {
        ($ty:ty, $fma:path, $iters:expr, $seed:expr, $out:expr) => {{
            let t = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize)
                + thread::threadIdx_x() as usize;
            let s: $ty = $seed + (t as $ty) * (1.0e-7 as $ty);
            let (mut x0, mut x1, mut x2, mut x3) = (s, s + 1.0, s + 2.0, s + 3.0);
            let (mut x4, mut x5, mut x6, mut x7) = (s + 4.0, s + 5.0, s + 6.0, s + 7.0);
            let a: $ty = 0.999_999 as $ty;
            let b: $ty = 1.0e-6 as $ty;
            let mut i = 0u32;
            while i < $iters {
                x0 = $fma(x0, a, b);
                x1 = $fma(x1, a, b);
                x2 = $fma(x2, a, b);
                x3 = $fma(x3, a, b);
                x4 = $fma(x4, a, b);
                x5 = $fma(x5, a, b);
                x6 = $fma(x6, a, b);
                x7 = $fma(x7, a, b);
                i += 1;
            }
            unsafe {
                *$out.add(t) = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            }
        }};
    }

    /// `8 iters` double-precision FMAs per thread; writes one value per thread.
    #[kernel]
    pub unsafe fn fma_rate_f64(iters: u32, seed: f64, out: *mut f64) {
        chains!(f64, float::fma_rn_f64, iters, seed, out)
    }

    /// The same in single precision.
    #[kernel]
    pub unsafe fn fma_rate_f32(iters: u32, seed: f32, out: *mut f32) {
        chains!(f32, float::fma_rn_f32, iters, seed, out)
    }
}

// The crate is only built for its PTX module; the kernel list is the PTX's
// entry points (`grep .entry`), not a hand-kept inventory.
fn main() {}
