//! lightsim-quantum kernels for the portable GPU backend (Vulkan, Metal),
//! written in Rust and compiled to SPIR-V with rust-gpu
//! (`scripts/build_spirv.sh`). The host crate (`crates/lightsim-quantum-wgpu`)
//! loads a module through wgpu (SPIR-V on Vulkan; on Metal naga translates it
//! to MSL) and dispatches the entry points by name: buffers come through bind
//! group 0 (binding `n` = the `n`-th buffer argument), scalars through one
//! immediate (push-constant) block per kernel, defined in
//! `crates/lightsim-quantum-wgpu/src/params.rs` and included here.
//!
//! The kernels are those of the CUDA backend (`kernels/cuda/src/main.rs`, same
//! algorithms and the same order of operations), written once over a real
//! type `R` and built into two modules:
//!
//! * `--features f64`: `R = f64` (native double precision), for Vulkan
//!   devices with `shaderFloat64` (AMD, NVIDIA);
//! * default: `R = Ds`, a double-single number (an unevaluated sum of two
//!   f32, about 48 significant bits) with error-free transformations, for
//!   devices without double precision (every Metal GPU). It has the
//!   exponent range of f32: the host scales its inputs by powers of two.
//!
//! Storage: a real is one f64, or two f32 (hi, lo); complex arrays are
//! interleaved (re, im), so a complex number takes 16 bytes either way.
//! Indices are 32-bit: the host refuses problems whose arrays do not fit.

#![no_std]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

include!("../../../crates/lightsim-quantum-wgpu/src/params.rs");

/// The storage scalar of a real.
#[cfg(feature = "f64")]
pub type S = f64;
#[cfg(not(feature = "f64"))]
pub type S = f32;
/// The real type of the module.
#[cfg(feature = "f64")]
pub type R = f64;
#[cfg(not(feature = "f64"))]
pub type R = Ds;

macro_rules! ld {
    ($b:expr, $i:expr) => {
        unsafe { *$b.get_unchecked(($i) as usize) }
    };
}
macro_rules! st {
    ($b:expr, $i:expr, $v:expr) => {
        unsafe { *$b.get_unchecked_mut(($i) as usize) = $v }
    };
}

/// Linear index of a 1-D launch split over two workgroup dimensions.
#[inline(always)]
fn lin(gid: UVec3, nwg: UVec3, local: u32) -> u32 {
    gid.y * nwg.x * local + gid.x
}

/// Arithmetic of the module's real type.
pub trait Real: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn neg(self) -> Self;
    /// `2 self` (exact).
    fn twice(self) -> Self;
    /// `self / 2` (exact).
    fn half(self) -> Self;
    /// `k` (exact).
    fn from_u32(k: u32) -> Self;
    /// `a b + c d`.
    fn dot2(a: Self, b: Self, c: Self, d: Self) -> Self;
}

#[cfg(feature = "f64")]
impl Real for f64 {
    #[inline(always)]
    fn zero() -> f64 {
        0.0
    }
    #[inline(always)]
    fn one() -> f64 {
        1.0
    }
    #[inline(always)]
    fn add(self, o: f64) -> f64 {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: f64) -> f64 {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: f64) -> f64 {
        self * o
    }
    #[inline(always)]
    fn neg(self) -> f64 {
        -self
    }
    #[inline(always)]
    fn twice(self) -> f64 {
        2.0 * self
    }
    #[inline(always)]
    fn half(self) -> f64 {
        0.5 * self
    }
    #[inline(always)]
    fn from_u32(k: u32) -> f64 {
        k as f64
    }
    #[inline(always)]
    fn dot2(a: f64, b: f64, c: f64, d: f64) -> f64 {
        a * b + c * d
    }
}

/// Barrier against value-changing rewrites of the error-free
/// transformations (identity).
#[inline(always)]
fn o(x: f32) -> f32 {
    x
}

/// `a + b = s + e` exactly (Knuth's TwoSum).
#[inline(always)]
pub fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let bb = o(s - a);
    let e = o(a - o(s - bb)) + o(b - bb);
    (s, e)
}

/// `a + b = s + e` exactly when `|a| >= |b|` (Dekker's FastTwoSum).
#[inline(always)]
pub fn fast_two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let e = b - o(s - a);
    (s, e)
}

/// `a b = p + e` exactly (with a fused multiply-add).
#[inline(always)]
pub fn two_prod(a: f32, b: f32) -> (f32, f32) {
    let p = a * b;
    let e = a.mul_add(b, -o(p));
    (p, e)
}

/// A double-single number `hi + lo` with `|lo| <= ulp(hi) / 2`.
#[derive(Copy, Clone)]
pub struct Ds {
    pub hi: f32,
    pub lo: f32,
}

impl Real for Ds {
    #[inline(always)]
    fn zero() -> Ds {
        Ds { hi: 0.0, lo: 0.0 }
    }
    #[inline(always)]
    fn one() -> Ds {
        Ds { hi: 1.0, lo: 0.0 }
    }
    /// Accurate double-word addition (Joldes, Muller, Popescu 2017,
    /// Algorithm 6: relative error below 3u^2 + 13u^3, u = 2^-24).
    #[inline(always)]
    fn add(self, y: Ds) -> Ds {
        let (sh, sl) = two_sum(self.hi, y.hi);
        let (th, tl) = two_sum(self.lo, y.lo);
        let c = sl + th;
        let (vh, vl) = fast_two_sum(sh, c);
        let w = tl + vl;
        let (zh, zl) = fast_two_sum(vh, w);
        Ds { hi: zh, lo: zl }
    }
    #[inline(always)]
    fn sub(self, y: Ds) -> Ds {
        self.add(y.neg())
    }
    /// Double-word multiplication (ibid., Algorithm 12: relative error
    /// below 4u^2).
    #[inline(always)]
    fn mul(self, y: Ds) -> Ds {
        let (ch, cl1) = two_prod(self.hi, y.hi);
        let tl0 = self.lo * y.lo;
        let tl1 = self.hi.mul_add(y.lo, tl0);
        let cl2 = self.lo.mul_add(y.hi, tl1);
        let cl3 = cl1 + cl2;
        let (zh, zl) = fast_two_sum(ch, cl3);
        Ds { hi: zh, lo: zl }
    }
    #[inline(always)]
    fn neg(self) -> Ds {
        Ds {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
    #[inline(always)]
    fn twice(self) -> Ds {
        Ds {
            hi: 2.0 * self.hi,
            lo: 2.0 * self.lo,
        }
    }
    #[inline(always)]
    fn half(self) -> Ds {
        Ds {
            hi: 0.5 * self.hi,
            lo: 0.5 * self.lo,
        }
    }
    #[inline(always)]
    fn from_u32(k: u32) -> Ds {
        // two exact halves of 16 bits, renormalised
        let (h, l) = fast_two_sum((k & 0xffff_0000) as f32, (k & 0xffff) as f32);
        Ds { hi: h, lo: l }
    }
    /// `a b + c d` with one rounding of the high parts: the two high
    /// products and their sum exactly, the cross terms added with fused
    /// multiply-adds (error below a few u^2 of `|a b| + |c d|`, as for a
    /// complex product in double precision).
    #[inline(always)]
    fn dot2(a: Ds, b: Ds, c: Ds, d: Ds) -> Ds {
        let (p1, e1) = two_prod(a.hi, b.hi);
        let (p2, e2) = two_prod(c.hi, d.hi);
        let (sh, sl) = two_sum(p1, p2);
        let mut t = e1 + e2;
        t = a.hi.mul_add(b.lo, t);
        t = a.lo.mul_add(b.hi, t);
        t = c.hi.mul_add(d.lo, t);
        t = c.lo.mul_add(d.hi, t);
        let (vh, vl) = fast_two_sum(sh, sl + t);
        Ds { hi: vh, lo: vl }
    }
}

/// Real `i` of a storage array.
#[cfg(feature = "f64")]
#[inline(always)]
fn ldr(b: &[S], i: u32) -> R {
    ld!(b, i)
}
#[cfg(feature = "f64")]
#[inline(always)]
fn str_(b: &mut [S], i: u32, v: R) {
    st!(b, i, v)
}
#[cfg(not(feature = "f64"))]
#[inline(always)]
fn ldr(b: &[S], i: u32) -> R {
    Ds {
        hi: ld!(b, 2 * i),
        lo: ld!(b, 2 * i + 1),
    }
}
#[cfg(not(feature = "f64"))]
#[inline(always)]
fn str_(b: &mut [S], i: u32, v: R) {
    st!(b, 2 * i, v.hi);
    st!(b, 2 * i + 1, v.lo);
}

/// A complex number over `R`.
#[derive(Copy, Clone)]
pub struct Cx {
    pub re: R,
    pub im: R,
}

impl Cx {
    #[inline(always)]
    fn zero() -> Cx {
        Cx {
            re: R::zero(),
            im: R::zero(),
        }
    }
    #[inline(always)]
    fn one() -> Cx {
        Cx {
            re: R::one(),
            im: R::zero(),
        }
    }
    #[inline(always)]
    fn add(self, o: Cx) -> Cx {
        Cx {
            re: self.re.add(o.re),
            im: self.im.add(o.im),
        }
    }
    #[inline(always)]
    fn sub(self, o: Cx) -> Cx {
        Cx {
            re: self.re.sub(o.re),
            im: self.im.sub(o.im),
        }
    }
    #[inline(always)]
    fn mul(self, o: Cx) -> Cx {
        Cx {
            re: R::dot2(self.re, o.re, self.im.neg(), o.im),
            im: R::dot2(self.re, o.im, self.im, o.re),
        }
    }
    /// `conj(self) o`.
    #[inline(always)]
    fn conj_mul(self, o: Cx) -> Cx {
        Cx {
            re: R::dot2(self.re, o.re, self.im, o.im),
            im: R::dot2(self.re, o.im, self.im.neg(), o.re),
        }
    }
    #[inline(always)]
    fn scale(self, s: R) -> Cx {
        Cx {
            re: self.re.mul(s),
            im: self.im.mul(s),
        }
    }
    #[inline(always)]
    fn twice(self) -> Cx {
        Cx {
            re: self.re.twice(),
            im: self.im.twice(),
        }
    }
    #[inline(always)]
    fn half(self) -> Cx {
        Cx {
            re: self.re.half(),
            im: self.im.half(),
        }
    }
}

/// Complex `k` of an interleaved storage array.
#[inline(always)]
fn ldc(b: &[S], k: u32) -> Cx {
    Cx {
        re: ldr(b, 2 * k),
        im: ldr(b, 2 * k + 1),
    }
}
#[inline(always)]
fn stc(b: &mut [S], k: u32, v: Cx) {
    str_(b, 2 * k, v.re);
    str_(b, 2 * k + 1, v.im);
}

// ---------------------------------------------------------------- permanents

/// Largest matrix size of the Glynn kernels.
const MAXN: usize = 64;

/// Bit `k` of `g0 = t 2^s` (`t < 2^32`).
#[inline(always)]
fn g0_bit(t: u32, s: u32, k: u32) -> bool {
    k >= s && k - s < 32 && (t >> (k - s)) & 1 == 1
}

/// Glynn's sum over the Gray-code steps `[t 2^s, t 2^s + steps)` of the
/// `n x n` matrix at complex offset `base` of `a` (`steps <= 2^s`, `s < 32`):
/// the deltas of the first step from its Gray code, then one row flipped
/// per step (row `1 + tz(i)` at local step `i`, as `t 2^s` is a multiple of
/// `2^s`), the column sums updated in O(n) and their product added with the
/// sign of the deltas. Unscaled (the host applies `2^(1-n)`).
#[inline(always)]
fn glynn_walk(a: &[S], base: u32, n: u32, t: u32, s: u32, steps: u32) -> Cx {
    let mut v = [Cx::zero(); MAXN];
    // gray bits 0..31 of the first step (flips touch bits < s only)
    let mut glo = 0u32;
    let mut negs = 0u32;
    let mut i = 0u32;
    while i < n {
        let neg = i > 0 && (g0_bit(t, s, i - 1) != g0_bit(t, s, i));
        if neg {
            negs += 1;
            if i - 1 < 32 {
                glo |= 1u32 << (i - 1);
            }
        }
        let row = base + i * n;
        let mut j = 0u32;
        while j < n {
            let x = ldc(a, row + j);
            v[j as usize] = if neg {
                v[j as usize].sub(x)
            } else {
                v[j as usize].add(x)
            };
            j += 1;
        }
        i += 1;
    }
    let mut odd = negs & 1 == 1;
    let mut acc = Cx::zero();
    let mut g = 0u32;
    loop {
        // four independent partial products (shorter dependency chains);
        // loops in do-while form (a test at the end compiles to tighter
        // code through naga's MSL writer than a test at the top)
        let mut pa = Cx::one();
        let mut pb = Cx::one();
        let mut pc = Cx::one();
        let mut pd = Cx::one();
        let n4 = n & !3;
        let mut j = 0u32;
        if n4 > 0 {
            loop {
                pa = pa.mul(v[j as usize]);
                pb = pb.mul(v[j as usize + 1]);
                pc = pc.mul(v[j as usize + 2]);
                pd = pd.mul(v[j as usize + 3]);
                j += 4;
                if j >= n4 {
                    break;
                }
            }
        }
        while j < n {
            pa = pa.mul(v[j as usize]);
            j += 1;
        }
        let p = pa.mul(pb).mul(pc.mul(pd));
        acc = if odd { acc.sub(p) } else { acc.add(p) };
        g += 1;
        if g >= steps {
            break;
        }
        let tz = g.trailing_zeros();
        let bit = 1u32 << tz;
        // delta of row tz + 1 goes from -1 to +1 (add 2 a) or from +1 to -1
        let plus = glo & bit != 0;
        glo ^= bit;
        let row = base + (tz + 1) * n;
        let mut j = 0u32;
        loop {
            let x = ldc(a, row + j).twice();
            v[j as usize] = if plus {
                v[j as usize].add(x)
            } else {
                v[j as usize].sub(x)
            };
            j += 1;
            if j >= n {
                break;
            }
        }
        odd = !odd;
    }
    acc
}

/// One permanent of size `n`: thread `t` sums the Gray-code steps
/// `[t 2^s, (t + 1) 2^s)` (all `2^(n-1)` if `n - 1 <= s`) and writes its
/// partial sum to `out[t]`; the host adds them. Launch: `nthreads` threads.
#[spirv(compute(threads(64)))]
pub fn perm_glynn_chunks(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PChunks,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [S],
) {
    let t = p.t0 + lin(gid, nwg, 64);
    if t >= p.nthreads {
        return;
    }
    let steps = if p.n - 1 <= p.s {
        1u32 << (p.n - 1)
    } else {
        1u32 << p.s
    };
    let r = glynn_walk(a, 0, p.n, t, p.s, steps);
    stc(out, t, r);
}

/// `count` permanents of size `n <= 32`, matrix `t` at complex offset
/// `t n^2`; writes the unscaled Glynn sum to `out[t]`. Launch: `count` threads.
#[spirv(compute(threads(64)))]
pub fn perm_glynn_batch(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mats: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [S],
) {
    let t = p.t0 + lin(gid, nwg, 64);
    if t >= p.count {
        return;
    }
    let n = p.n;
    let r = glynn_walk(mats, t * n * n, n, 0, 31, 1u32 << (n - 1));
    stc(out, t, r);
}

/// `count` permanents with repeated rows and columns, one item per thread:
/// matrix `t` (`m x q`) at complex offset `t m q`, row multiplicities
/// `rows[t m ..]`, column multiplicities `cols[t q ..]` (equal totals `N`).
/// Glynn's formula with multiplicities (the CUDA kernel's walk); the
/// `2^-(N-1)` factor is applied on the host. `binom` is `w x w` reals.
/// Launch: `count` threads; `m, q <= 32`.
#[spirv(compute(threads(64)))]
pub fn perm_rep_batch(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRep,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mats: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rows: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cols: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] binom: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [S],
) {
    let t = lin(gid, nwg, 64);
    if t >= p.count {
        return;
    }
    let (m, q, w) = (p.m, p.q, p.w);
    let a0 = t * m * q;
    let r0 = t * m;
    let c0 = t * q;
    // fixed group: the first row with a nonzero multiplicity
    let mut g0 = 0u32;
    while g0 < m && ld!(rows, r0 + g0) == 0 {
        g0 += 1;
    }
    let mut top = [0u32; 32];
    let mut k = [0u32; 32];
    let mut sv = [Cx::zero(); 32];
    let mut i = 0u32;
    while i < m {
        let ri = ld!(rows, r0 + i);
        top[i as usize] = if i == g0 { ri - 1 } else { ri };
        let fr = R::from_u32(ri);
        let mut j = 0u32;
        while j < q {
            sv[j as usize] = sv[j as usize].add(ldc(mats, a0 + i * q + j).scale(fr));
            j += 1;
        }
        i += 1;
    }
    let mut tot = Cx::zero();
    let mut ksum = 0u32;
    loop {
        // weight prod_i C(top_i, k_i), sign (-1)^(sum k)
        let mut wt = R::one();
        let mut i = 0u32;
        while i < m {
            wt = wt.mul(ldr(binom, top[i as usize] * w + k[i as usize]));
            i += 1;
        }
        if ksum % 2 == 1 {
            wt = wt.neg();
        }
        // prod_j s_j^(c_j)
        let mut pr = Cx::one();
        let mut j = 0u32;
        while j < q {
            let cj = ld!(cols, c0 + j);
            let mut e = 0u32;
            while e < cj {
                pr = pr.mul(sv[j as usize]);
                e += 1;
            }
            j += 1;
        }
        tot = tot.add(pr.scale(wt));
        // odometer: a minus sign more in row group i subtracts 2 a_ij
        let mut i = 0u32;
        loop {
            if i == m {
                stc(out, t, tot);
                return;
            }
            let iu = i as usize;
            if k[iu] < top[iu] {
                k[iu] += 1;
                ksum += 1;
                let mut j = 0u32;
                while j < q {
                    sv[j as usize] = sv[j as usize].sub(ldc(mats, a0 + i * q + j).twice());
                    j += 1;
                }
                break;
            }
            let back = R::from_u32(2 * k[iu]);
            let mut j = 0u32;
            while j < q {
                sv[j as usize] = sv[j as usize].add(ldc(mats, a0 + i * q + j).scale(back));
                j += 1;
            }
            ksum -= k[iu];
            k[iu] = 0;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------- SLOS

/// Largest `b` in `[lo, hi)` with `C(b, i) <= r` (binary search; `binom` is
/// row-major `bdim x bdim`, saturated at `u32::MAX`).
#[inline(always)]
fn largest_b(binom: &[u32], bd: u32, i: u32, r: u32, lo: u32, hi: u32) -> u32 {
    let mut lo = lo;
    let mut hi = hi;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if ld!(binom, mid * bd + i) <= r {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// One SLOS level: for the occupation `t` of rank `idx` (`m` modes, `k`
/// photons), `out[idx] = sum_{r: t_r > 0} col[r] prev[rank(t - e_r)]`.
/// Launch: `total` threads.
#[spirv(compute(threads(256)))]
pub fn slos_level(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSlos,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] col: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] binom: &[u32],
) {
    let idx = p.t0 + lin(gid, nwg, 256);
    if idx >= p.total {
        return;
    }
    let bd = p.bdim;
    let limit = p.m + p.k - 1;
    let mut r = idx;
    let mut acc_sum = 0u32;
    let mut prev_b = limit;
    let mut acc = Cx::zero();
    let mut i = p.m - 1;
    while i >= 1 {
        let b = largest_b(binom, bd, i, r, i - 1, prev_b);
        r -= ld!(binom, b * bd + i);
        if prev_b - b > 1 {
            acc = acc.add(ldc(col, i).mul(ldc(prev, idx - acc_sum)));
        }
        if b >= 1 {
            acc_sum += ld!(binom, (b - 1) * bd + (i - 1));
        }
        prev_b = b;
        i -= 1;
    }
    if prev_b > 0 {
        acc = acc.add(ldc(col, 0).mul(ldc(prev, idx - acc_sum)));
    }
    stc(out, idx, acc);
}

/// Probabilities `|c(t)|^2 prod t! / prod s!` from the last level's
/// coefficients (`fact[j] = j!`, `inv_sfac[0] = 1 / prod s!`); writes one
/// real per occupation. Launch: `total` threads (`k` = photons).
#[spirv(compute(threads(256)))]
pub fn slos_finalize(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSlos,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] c: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prob: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] binom: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] fact: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] inv_sfac: &[S],
) {
    let idx = p.t0 + lin(gid, nwg, 256);
    if idx >= p.total {
        return;
    }
    let bd = p.bdim;
    let limit = p.m + p.k - 1;
    let mut r = idx;
    let mut prev_b = limit;
    let mut tf = R::one();
    let mut i = p.m - 1;
    while i >= 1 {
        let b = largest_b(binom, bd, i, r, i - 1, prev_b);
        r -= ld!(binom, b * bd + i);
        tf = tf.mul(ldr(fact, prev_b - b - 1));
        prev_b = b;
        i -= 1;
    }
    tf = tf.mul(ldr(fact, prev_b));
    let z = ldc(c, idx);
    let a2 = R::dot2(z.re, z.re, z.im, z.im);
    str_(prob, idx, a2.mul(tf).mul(ldr(inv_sfac, 0)));
}

// ---------------------------------------------------------------- recurrence

/// One level of the Bargmann recurrence
/// `F_n = (b_i F_{n-e_i} + sum_j A_ij sqrt(n_j - delta_ij) F_{n-e_i-e_j}) / sqrt(n_i)`
/// (`i` = first non-zero index of `n`) for the `count` flat indices
/// `order[off..off+count]` of one level. `sq[k] = sqrt(k)`,
/// `isq[k] = 1 / sqrt(k)` (from the host). Launch: `count` threads.
#[spirv(compute(threads(256)))]
pub fn rec_level(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRec,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] order: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cut: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stride: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] a: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] b: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] sq: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] isq: &[S],
) {
    let t = lin(gid, nwg, 256);
    if t >= p.count {
        return;
    }
    let d = p.d;
    let f = ld!(order, p.off + t);
    let mut n = [0u32; 16];
    let mut k = 0u32;
    while k < d {
        n[k as usize] = (f / ld!(stride, k)) % ld!(cut, k);
        k += 1;
    }
    let mut i = 0u32;
    while i < d && n[i as usize] == 0 {
        i += 1;
    }
    let fi = f - ld!(stride, i);
    let mut acc = ldc(b, i).mul(ldc(psi, fi));
    let mut j = 0u32;
    while j < d {
        let nj = if j == i {
            n[j as usize] - 1
        } else {
            n[j as usize]
        };
        if nj > 0 {
            let q = ldc(psi, fi - ld!(stride, j));
            let aij = ldc(a, i * d + j).scale(ldr(sq, nj));
            acc = acc.add(aij.mul(q));
        }
        j += 1;
    }
    stc(psi, f, acc.scale(ldr(isq, n[i as usize])));
}

/// Gather `out[k] = psi[idx[k]]`. Launch: `count` threads.
#[spirv(compute(threads(256)))]
pub fn rec_take(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRec,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [S],
) {
    let t = lin(gid, nwg, 256);
    if t >= p.count {
        return;
    }
    stc(out, t, ldc(psi, ld!(idx, t)));
}

/// Backward pass of the recurrence for the entries `idx[k]` with upstream
/// gradients `g[k]`: thread `k` writes, at complex offset `k (d + d^2)`, its
/// terms of `g_b[i] = conj(sqrt(n_i) F_{n-e_i}) g` (`d` entries) and
/// `g_A[i][j] = conj(sqrt(n_i (n_j - delta_ij)) F_{n-e_i-e_j} / 2) g`
/// (`d^2` entries, row-major); the host adds them up. `sq[k] = sqrt(k)`.
/// Launch: `count` threads.
#[spirv(compute(threads(128)))]
pub fn rec_grad(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRec,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] g: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cut: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] stride: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] sq: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [S],
) {
    let t = lin(gid, nwg, 128);
    if t >= p.count {
        return;
    }
    let d = p.d;
    let f = ld!(idx, t);
    let mut n = [0u32; 16];
    let mut k = 0u32;
    while k < d {
        n[k as usize] = (f / ld!(stride, k)) % ld!(cut, k);
        k += 1;
    }
    let gv = ldc(g, t);
    let base = t * (d + d * d);
    let mut i = 0u32;
    while i < d {
        let ni = n[i as usize];
        let mut sb = Cx::zero();
        if ni > 0 {
            let pv = ldc(psi, f - ld!(stride, i)).scale(ldr(sq, ni));
            sb = pv.conj_mul(gv);
        }
        stc(out, base + i, sb);
        let mut j = 0u32;
        while j < d {
            let nj = if j == i {
                n[j as usize] as i32 - 1
            } else {
                n[j as usize] as i32
            };
            let mut sa = Cx::zero();
            if ni > 0 && nj > 0 {
                let fij = f - ld!(stride, i) - ld!(stride, j);
                let s = ldr(sq, ni).mul(ldr(sq, nj as u32));
                sa = ldc(psi, fij).scale(s).half().conj_mul(gv);
            }
            stc(out, base + d + i * d + j, sa);
            j += 1;
        }
        i += 1;
    }
}

// ------------------------------------------------------------------ hafnians

/// Threads per workgroup of `haf_matchings_batch`.
const HAF_LOCAL: u32 = 128;

/// Batched exact (loop) hafnians by the memoised sum over matchings, one
/// workgroup per matrix (the CUDA kernel `haf_matchings_batch`): after `s`
/// steps the unmatched set is a `k`-subset of `[s, n)`; level `(s, k)` holds
/// those subsets in colexicographic order at complex offset
/// `mat * per_mat + level_off[s w + k] + rank` of `scratch` (`w = n + 1`,
/// `level_off = u32::MAX` for levels not reached). Steps run from the last
/// to the first with a workgroup barrier between them. `binom[x w + y] =
/// C(x, y)` saturated at `u32::MAX`. Matrices at complex offset `t n^2`.
/// Writes `out[t]`. Launch: `count` workgroups.
#[spirv(compute(threads(128)))]
pub fn haf_matchings_batch(
    #[spirv(workgroup_id)] wid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(local_invocation_index)] tid: u32,
    #[spirv(push_constant)] p: &PHaf,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mats: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] binom: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] level_off: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scratch: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [S],
) {
    let t = wid.y * nwg.x + wid.x;
    if t >= p.count {
        return;
    }
    let nn = p.n;
    let w = nn + 1;
    let a = t * nn * nn;
    let base = t * p.per_mat;
    let mut pos = [0u32; 64];
    let mut pre = [0u32; 65];
    let mut suf = [0u32; 65];
    let mut s = nn as i32;
    while s >= 0 {
        let su = s as u32;
        let mut k = 0u32;
        while k + su <= nn {
            let off = ld!(level_off, su * w + k);
            if off != u32::MAX {
                let states = ld!(binom, (nn - su) * w + k);
                let mut idx = tid;
                while idx < states {
                    let mut v = Cx::one();
                    if k > 0 {
                        // unrank idx (colex) into positions pos[0..k)
                        let mut r = idx;
                        let mut hi = nn - su;
                        let mut tt = k;
                        while tt > 0 {
                            tt -= 1;
                            let mut pp = hi - 1;
                            while ld!(binom, pp * w + tt + 1) > r {
                                pp -= 1;
                            }
                            pos[tt as usize] = pp;
                            r -= ld!(binom, pp * w + tt + 1);
                            hi = pp;
                        }
                        pre[1] = 0;
                        let mut q = 1u32;
                        while q < k {
                            pre[q as usize + 1] =
                                pre[q as usize] + ld!(binom, (pos[q as usize] - 1) * w + q);
                            q += 1;
                        }
                        suf[k as usize] = 0;
                        let mut q2 = k;
                        while q2 > 1 {
                            q2 -= 1;
                            suf[q2 as usize] = suf[q2 as usize + 1]
                                + ld!(binom, (pos[q2 as usize] - 1) * w + q2 - 1);
                        }
                        let i = pos[0] + su;
                        let row = a + i * nn;
                        let mut acc = Cx::zero();
                        if p.loops != 0 {
                            let o1 = ld!(level_off, (su + 1) * w + k - 1);
                            acc = acc.add(
                                ldc(mats, row + i).mul(ldc(scratch, base + o1 + pre[k as usize])),
                            );
                        }
                        if k >= 2 {
                            let o2 = ld!(level_off, (su + 1) * w + k - 2);
                            let mut q3 = 1u32;
                            while q3 < k {
                                let j = pos[q3 as usize] + su;
                                let src = base + o2 + pre[q3 as usize] + suf[q3 as usize + 1];
                                acc = acc.add(ldc(mats, row + j).mul(ldc(scratch, src)));
                                q3 += 1;
                            }
                        }
                        v = acc;
                    }
                    stc(scratch, base + off + idx, v);
                    idx += HAF_LOCAL;
                }
            }
            k += 1;
        }
        // the next step reads what this one wrote (storage memory, one workgroup)
        spirv_std::arch::control_barrier::<
            { spirv_std::memory::Scope::Workgroup as u32 },
            { spirv_std::memory::Scope::Workgroup as u32 },
            {
                spirv_std::memory::Semantics::UNIFORM_MEMORY.bits()
                    | spirv_std::memory::Semantics::ACQUIRE_RELEASE.bits()
            },
        >();
        s -= 1;
    }
    if tid == 0 {
        let off = ld!(level_off, nn); // level (0, n)
        stc(out, t, ldc(scratch, base + off));
    }
}

// ------------------------------------------------- arrays beyond one binding

// The `_big` kernels take each large array as 16 chunk bindings of 2^sh
// complex entries (wgpu caps one storage binding at 2 GiB on Vulkan); entry
// `k` lives at offset `k & (2^sh - 1)` of chunk `k >> sh`. The host binds a
// small placeholder buffer to the chunks an array does not need.

/// Complex `k` of a chunked array.
macro_rules! big_ldc {
    ($k:expr, $sh:expr, $p0:ident, $p1:ident, $p2:ident, $p3:ident, $p4:ident, $p5:ident, $p6:ident, $p7:ident, $p8:ident, $p9:ident, $p10:ident, $p11:ident, $p12:ident, $p13:ident, $p14:ident, $p15:ident) => {{
        let k: u32 = $k;
        let c = k >> $sh;
        let o = k & ((1u32 << $sh) - 1);
        match c {
            0 => ldc($p0, o),
            1 => ldc($p1, o),
            2 => ldc($p2, o),
            3 => ldc($p3, o),
            4 => ldc($p4, o),
            5 => ldc($p5, o),
            6 => ldc($p6, o),
            7 => ldc($p7, o),
            8 => ldc($p8, o),
            9 => ldc($p9, o),
            10 => ldc($p10, o),
            11 => ldc($p11, o),
            12 => ldc($p12, o),
            13 => ldc($p13, o),
            14 => ldc($p14, o),
            _ => ldc($p15, o),
        }
    }};
}

/// Store complex `v` at `k` of a chunked array.
macro_rules! big_stc {
    ($k:expr, $v:expr, $sh:expr, $p0:ident, $p1:ident, $p2:ident, $p3:ident, $p4:ident, $p5:ident, $p6:ident, $p7:ident, $p8:ident, $p9:ident, $p10:ident, $p11:ident, $p12:ident, $p13:ident, $p14:ident, $p15:ident) => {{
        let k: u32 = $k;
        let v: Cx = $v;
        let c = k >> $sh;
        let o = k & ((1u32 << $sh) - 1);
        match c {
            0 => stc($p0, o, v),
            1 => stc($p1, o, v),
            2 => stc($p2, o, v),
            3 => stc($p3, o, v),
            4 => stc($p4, o, v),
            5 => stc($p5, o, v),
            6 => stc($p6, o, v),
            7 => stc($p7, o, v),
            8 => stc($p8, o, v),
            9 => stc($p9, o, v),
            10 => stc($p10, o, v),
            11 => stc($p11, o, v),
            12 => stc($p12, o, v),
            13 => stc($p13, o, v),
            14 => stc($p14, o, v),
            _ => stc($p15, o, v),
        }
    }};
}

/// Store real `v` at `k` of a chunked real array (chunks of 2^sh reals).
macro_rules! big_str {
    ($k:expr, $v:expr, $sh:expr, $p0:ident, $p1:ident, $p2:ident, $p3:ident, $p4:ident, $p5:ident, $p6:ident, $p7:ident, $p8:ident, $p9:ident, $p10:ident, $p11:ident, $p12:ident, $p13:ident, $p14:ident, $p15:ident) => {{
        let k: u32 = $k;
        let v: R = $v;
        let c = k >> $sh;
        let o = k & ((1u32 << $sh) - 1);
        match c {
            0 => str_($p0, o, v),
            1 => str_($p1, o, v),
            2 => str_($p2, o, v),
            3 => str_($p3, o, v),
            4 => str_($p4, o, v),
            5 => str_($p5, o, v),
            6 => str_($p6, o, v),
            7 => str_($p7, o, v),
            8 => str_($p8, o, v),
            9 => str_($p9, o, v),
            10 => str_($p10, o, v),
            11 => str_($p11, o, v),
            12 => str_($p12, o, v),
            13 => str_($p13, o, v),
            14 => str_($p14, o, v),
            _ => str_($p15, o, v),
        }
    }};
}

/// `slos_level` over chunked levels (`prev`, `out`).
#[spirv(compute(threads(256)))]
pub fn slos_level_big(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSlosBig,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev0: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev1: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev2: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] prev3: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev4: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev5: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] prev6: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev7: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] prev8: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] prev9: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] prev10: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] prev11: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] prev12: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] prev13: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] prev14: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] prev15: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] out0: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] out1: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 18)] out2: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 19)] out3: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 20)] out4: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 21)] out5: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 22)] out6: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 23)] out7: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 24)] out8: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 25)] out9: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 26)] out10: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 27)] out11: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 28)] out12: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 29)] out13: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 30)] out14: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 31)] out15: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 32)] col: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 33)] binom: &[u32],
) {
    let idx = p.t0 + lin(gid, nwg, 256);
    if idx >= p.total {
        return;
    }
    let sh = p.sh;
    // entry k of a chunked array (load), or store v at k
    macro_rules! prev {
        ($k:expr) => {
            big_ldc!($k, sh, prev0, prev1, prev2, prev3, prev4, prev5, prev6, prev7, prev8, prev9, prev10, prev11, prev12, prev13, prev14, prev15)
        };
    }
    macro_rules! out {
        ($k:expr, $v:expr) => {
            big_stc!($k, $v, sh, out0, out1, out2, out3, out4, out5, out6, out7, out8, out9, out10, out11, out12, out13, out14, out15)
        };
    }
    let bd = p.bdim;
    let limit = p.m + p.k - 1;
    let mut r = idx;
    let mut acc_sum = 0u32;
    let mut prev_b = limit;
    let mut acc = Cx::zero();
    let mut i = p.m - 1;
    while i >= 1 {
        let b = largest_b(binom, bd, i, r, i - 1, prev_b);
        r -= ld!(binom, b * bd + i);
        if prev_b - b > 1 {
            let q = prev!(idx - acc_sum);
            acc = acc.add(ldc(col, i).mul(q));
        }
        if b >= 1 {
            acc_sum += ld!(binom, (b - 1) * bd + (i - 1));
        }
        prev_b = b;
        i -= 1;
    }
    if prev_b > 0 {
        let q = prev!(idx - acc_sum);
        acc = acc.add(ldc(col, 0).mul(q));
    }
    out!(idx, acc);
}

/// `slos_finalize` over a chunked last level and chunked probabilities
/// (chunks of 2^sh reals).
#[spirv(compute(threads(256)))]
pub fn slos_finalize_big(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSlosBig,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] c0: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] c1: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] c2: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] c3: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] c4: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] c5: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] c6: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] c7: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] c8: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] c9: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] c10: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] c11: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] c12: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] c13: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] c14: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] c15: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] prob0: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] prob1: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 18)] prob2: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 19)] prob3: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 20)] prob4: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 21)] prob5: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 22)] prob6: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 23)] prob7: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 24)] prob8: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 25)] prob9: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 26)] prob10: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 27)] prob11: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 28)] prob12: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 29)] prob13: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 30)] prob14: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 31)] prob15: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 32)] binom: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 33)] fact: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 34)] inv_sfac: &[S],
) {
    let idx = p.t0 + lin(gid, nwg, 256);
    if idx >= p.total {
        return;
    }
    let sh = p.sh;
    // entry k of a chunked array (load), or store v at k
    macro_rules! c {
        ($k:expr) => {
            big_ldc!($k, sh, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15)
        };
    }
    macro_rules! prob {
        ($k:expr, $v:expr) => {
            big_str!($k, $v, sh, prob0, prob1, prob2, prob3, prob4, prob5, prob6, prob7, prob8, prob9, prob10, prob11, prob12, prob13, prob14, prob15)
        };
    }
    let bd = p.bdim;
    let limit = p.m + p.k - 1;
    let mut r = idx;
    let mut prev_b = limit;
    let mut tf = R::one();
    let mut i = p.m - 1;
    while i >= 1 {
        let b = largest_b(binom, bd, i, r, i - 1, prev_b);
        r -= ld!(binom, b * bd + i);
        tf = tf.mul(ldr(fact, prev_b - b - 1));
        prev_b = b;
        i -= 1;
    }
    tf = tf.mul(ldr(fact, prev_b));
    let z = c!(idx);
    let a2 = R::dot2(z.re, z.re, z.im, z.im);
    prob!(idx, a2.mul(tf).mul(ldr(inv_sfac, 0)));
}

/// `rec_level` over a chunked box.
#[spirv(compute(threads(256)))]
pub fn rec_level_big(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRecBig,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi0: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] psi1: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] psi2: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] psi3: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] psi4: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] psi5: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] psi6: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] psi7: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] psi8: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] psi9: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] psi10: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] psi11: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] psi12: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] psi13: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] psi14: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] psi15: &mut [S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] order: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] cut: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 18)] stride: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 19)] a: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 20)] b: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 21)] sq: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 22)] isq: &[S],
) {
    let t = lin(gid, nwg, 256);
    if t >= p.count {
        return;
    }
    let sh = p.sh;
    // entry k of a chunked array (load), or store v at k
    macro_rules! psi {
        ($k:expr) => {
            big_ldc!($k, sh, psi0, psi1, psi2, psi3, psi4, psi5, psi6, psi7, psi8, psi9, psi10, psi11, psi12, psi13, psi14, psi15)
        };
        ($k:expr, $v:expr) => {
            big_stc!($k, $v, sh, psi0, psi1, psi2, psi3, psi4, psi5, psi6, psi7, psi8, psi9, psi10, psi11, psi12, psi13, psi14, psi15)
        };
    }
    let d = p.d;
    let f = ld!(order, p.off + t);
    let mut n = [0u32; 16];
    let mut k = 0u32;
    while k < d {
        n[k as usize] = (f / ld!(stride, k)) % ld!(cut, k);
        k += 1;
    }
    let mut i = 0u32;
    while i < d && n[i as usize] == 0 {
        i += 1;
    }
    let fi = f - ld!(stride, i);
    let mut acc = ldc(b, i).mul(psi!(fi));
    let mut j = 0u32;
    while j < d {
        let nj = if j == i {
            n[j as usize] - 1
        } else {
            n[j as usize]
        };
        if nj > 0 {
            let q = psi!(fi - ld!(stride, j));
            let aij = ldc(a, i * d + j).scale(ldr(sq, nj));
            acc = acc.add(aij.mul(q));
        }
        j += 1;
    }
    psi!(f, acc.scale(ldr(isq, n[i as usize])));
}

/// `rec_take` from a chunked box.
#[spirv(compute(threads(256)))]
pub fn rec_take_big(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRecBig,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi0: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] psi1: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] psi2: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] psi3: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] psi4: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] psi5: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] psi6: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] psi7: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] psi8: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] psi9: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] psi10: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] psi11: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] psi12: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] psi13: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] psi14: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] psi15: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] out: &mut [S],
) {
    let t = lin(gid, nwg, 256);
    if t >= p.count {
        return;
    }
    let sh = p.sh;
    // entry k of a chunked array (load), or store v at k
    macro_rules! psi {
        ($k:expr) => {
            big_ldc!($k, sh, psi0, psi1, psi2, psi3, psi4, psi5, psi6, psi7, psi8, psi9, psi10, psi11, psi12, psi13, psi14, psi15)
        };
    }
    stc(
        out,
        t,
        psi!(ld!(idx, t)),
    );
}

/// `rec_grad` over a chunked box.
#[spirv(compute(threads(128)))]
pub fn rec_grad_big(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRecBig,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] psi0: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] psi1: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] psi2: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] psi3: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] psi4: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] psi5: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] psi6: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] psi7: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] psi8: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] psi9: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] psi10: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] psi11: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] psi12: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] psi13: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] psi14: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] psi15: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] g: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 18)] cut: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 19)] stride: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 20)] sq: &[S],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 21)] out: &mut [S],
) {
    let t = lin(gid, nwg, 128);
    if t >= p.count {
        return;
    }
    let sh = p.sh;
    // entry k of a chunked array (load), or store v at k
    macro_rules! psi {
        ($k:expr) => {
            big_ldc!($k, sh, psi0, psi1, psi2, psi3, psi4, psi5, psi6, psi7, psi8, psi9, psi10, psi11, psi12, psi13, psi14, psi15)
        };
    }
    let d = p.d;
    let f = ld!(idx, t);
    let mut n = [0u32; 16];
    let mut k = 0u32;
    while k < d {
        n[k as usize] = (f / ld!(stride, k)) % ld!(cut, k);
        k += 1;
    }
    let gv = ldc(g, t);
    let base = t * (d + d * d);
    let mut i = 0u32;
    while i < d {
        let ni = n[i as usize];
        let mut sb = Cx::zero();
        if ni > 0 {
            let pv = psi!(f - ld!(stride, i))
            .scale(ldr(sq, ni));
            sb = pv.conj_mul(gv);
        }
        stc(out, base + i, sb);
        let mut j = 0u32;
        while j < d {
            let nj = if j == i {
                n[j as usize] as i32 - 1
            } else {
                n[j as usize] as i32
            };
            let mut sa = Cx::zero();
            if ni > 0 && nj > 0 {
                let fij = f - ld!(stride, i) - ld!(stride, j);
                let s = ldr(sq, ni).mul(ldr(sq, nj as u32));
                sa = psi!(fij)
                .scale(s)
                .half()
                .conj_mul(gv);
            }
            stc(out, base + d + i * d + j, sa);
            j += 1;
        }
        i += 1;
    }
}

// ------------------------------------------------------------- rates, tests

macro_rules! chains {
    ($ty:ty, $iters:expr, $s:expr) => {{
        let s: $ty = $s;
        let (mut x0, mut x1, mut x2, mut x3) = (s, s + 1.0, s + 2.0, s + 3.0);
        let (mut x4, mut x5, mut x6, mut x7) = (s + 4.0, s + 5.0, s + 6.0, s + 7.0);
        let a: $ty = 0.999_999;
        let b: $ty = 1.0e-6;
        let mut i = 0u32;
        while i < $iters {
            x0 = x0.mul_add(a, b);
            x1 = x1.mul_add(a, b);
            x2 = x2.mul_add(a, b);
            x3 = x3.mul_add(a, b);
            x4 = x4.mul_add(a, b);
            x5 = x5.mul_add(a, b);
            x6 = x6.mul_add(a, b);
            x7 = x7.mul_add(a, b);
            i += 1;
        }
        ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
    }};
}

/// `8 iters` single-precision FMAs per thread; one value per thread.
#[spirv(compute(threads(256)))]
pub fn fma_rate_sp(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRate,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32],
) {
    let t = lin(gid, nwg, 256);
    let v = chains!(f32, p.iters, f32::from_bits(p.seed) + (t as f32) * 1.0e-7);
    st!(out, t, v);
}

/// The same in double precision.
#[cfg(feature = "f64")]
#[spirv(compute(threads(256)))]
pub fn fma_rate_dp(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRate,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f64],
) {
    let t = lin(gid, nwg, 256);
    let v = chains!(
        f64,
        p.iters,
        f32::from_bits(p.seed) as f64 + (t as f64) * 1.0e-7
    );
    st!(out, t, v);
}

/// Double-single multiply-adds (`x a + b`: a double-word product, then a
/// double-word sum), eight chains per thread.
#[cfg(not(feature = "f64"))]
#[spirv(compute(threads(256)))]
pub fn fma_rate_ds(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PRate,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32],
) {
    let t = lin(gid, nwg, 256);
    let s = f32::from_bits(p.seed) + (t as f32) * 1.0e-7;
    let a = Ds {
        hi: 0.999_999,
        lo: 1.0e-12,
    };
    let b = Ds {
        hi: 1.0e-6,
        lo: 1.0e-14,
    };
    let mut x0 = Ds { hi: s, lo: 0.0 };
    let mut x1 = Ds {
        hi: s + 1.0,
        lo: 0.0,
    };
    let mut x2 = Ds {
        hi: s + 2.0,
        lo: 0.0,
    };
    let mut x3 = Ds {
        hi: s + 3.0,
        lo: 0.0,
    };
    let mut i = 0u32;
    while i < p.iters {
        x0 = x0.mul(a).add(b);
        x1 = x1.mul(a).add(b);
        x2 = x2.mul(a).add(b);
        x3 = x3.mul(a).add(b);
        i += 1;
    }
    let v = (x0.hi + x1.hi) + (x2.hi + x3.hi) + ((x0.lo + x1.lo) + (x2.lo + x3.lo));
    st!(out, t, v);
}

/// Self-test of the double-single building blocks on the device: for input
/// pairs `(x, y)` (two f32 each: `inp[4k..4k+4] = xh, xl, yh, yl`) writes
/// `out[8k..8k+8]` = TwoSum(xh, yh), TwoProd(xh, yh), x + y, x y (double-
/// single); the host checks that the first two are exact and the last two
/// within their error bounds. Launch: `count` threads.
#[cfg(not(feature = "f64"))]
#[spirv(compute(threads(64)))]
pub fn ds_selftest(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PTest,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let t = lin(gid, nwg, 64);
    if t >= p.count {
        return;
    }
    let x = Ds {
        hi: ld!(inp, 4 * t),
        lo: ld!(inp, 4 * t + 1),
    };
    let y = Ds {
        hi: ld!(inp, 4 * t + 2),
        lo: ld!(inp, 4 * t + 3),
    };
    let (s, e) = two_sum(x.hi, y.hi);
    let (pp, pe) = two_prod(x.hi, y.hi);
    let z = x.add(y);
    let w = x.mul(y);
    st!(out, 8 * t, s);
    st!(out, 8 * t + 1, e);
    st!(out, 8 * t + 2, pp);
    st!(out, 8 * t + 3, pe);
    st!(out, 8 * t + 4, z.hi);
    st!(out, 8 * t + 5, z.lo);
    st!(out, 8 * t + 6, w.hi);
    st!(out, 8 * t + 7, w.lo);
}
