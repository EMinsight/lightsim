//! Dense complex linear algebra used across the crate.
//!
//! Matrices are `nalgebra::DMatrix<Complex64>` ([`Mat`]). This module adds
//! what quantum optics needs on top of nalgebra: Hermitian square roots,
//! unitary dilation of a lossy (contractive) transfer matrix, Haar-random
//! unitaries, the characteristic polynomial of a general matrix (Hessenberg
//! reduction and La Budde's recurrence) and the power traces derived from it,
//! and a small deterministic random number generator so that results are
//! reproducible without extra dependencies.

use crate::{C64, Error, Mat, Result};
use nalgebra::DVector;

/// Complex number shorthand.
#[inline]
pub fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Conjugate transpose.
pub fn dagger(m: &Mat) -> Mat {
    m.adjoint()
}

/// Identity of size `n`.
pub fn eye(n: usize) -> Mat {
    Mat::identity(n, n)
}

/// Frobenius norm of `a - b`.
pub fn dist(a: &Mat, b: &Mat) -> f64 {
    (a - b).iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// Largest deviation of `m^dagger m` from the identity (max-abs entry).
pub fn unitarity_error(m: &Mat) -> f64 {
    let p = m.adjoint() * m;
    let n = p.nrows();
    let mut e: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let t = if i == j {
                p[(i, j)] - C64::new(1.0, 0.0)
            } else {
                p[(i, j)]
            };
            e = e.max(t.norm());
        }
    }
    e
}

/// True if `m` is unitary to within `tol` (max-abs entry of `m^dagger m - 1`).
pub fn is_unitary(m: &Mat, tol: f64) -> bool {
    m.is_square() && unitarity_error(m) <= tol
}

/// Eigen-decomposition of a Hermitian matrix: real eigenvalues (ascending is
/// not guaranteed) and unitary eigenvectors in the columns.
pub fn hermitian_eig(h: &Mat) -> (Vec<f64>, Mat) {
    let hs = (h + h.adjoint()) * C64::new(0.5, 0.0);
    let e = nalgebra::linalg::SymmetricEigen::new(hs);
    (e.eigenvalues.iter().copied().collect(), e.eigenvectors)
}

/// Apply a real function to the eigenvalues of a Hermitian matrix.
pub fn hermitian_fn(h: &Mat, f: impl Fn(f64) -> f64) -> Mat {
    let (w, v) = hermitian_eig(h);
    let n = w.len();
    let mut d = Mat::zeros(n, n);
    for i in 0..n {
        d[(i, i)] = C64::new(f(w[i]), 0.0);
    }
    &v * d * v.adjoint()
}

/// Square root of a positive semi-definite Hermitian matrix (negative
/// eigenvalues from round-off are clipped to zero).
pub fn sqrtm_psd(h: &Mat) -> Mat {
    hermitian_fn(h, |x| x.max(0.0).sqrt())
}

/// Singular values (descending).
pub fn singular_values(m: &Mat) -> Vec<f64> {
    let mut s: Vec<f64> = m
        .clone()
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .collect();
    s.sort_by(|a, b| b.partial_cmp(a).unwrap());
    s
}

/// Unitary dilation of a contractive matrix `t` (all singular values <= 1).
///
/// Returns the Halmos dilation
///
/// ```text
///     U = [ T                    sqrt(1 - T T^dagger) ]
///         [ sqrt(1 - T^dagger T)       -T^dagger      ]
/// ```
///
/// of size `2n`: the first `n` modes are the circuit modes and the last `n`
/// are loss modes (environment). A rectangular `t` is zero-padded to square
/// first. Errors if `t` has gain (a singular value above `1 + 1e-9`).
pub fn dilate(t: &Mat) -> Result<Mat> {
    let n = t.nrows().max(t.ncols());
    let mut ts = Mat::zeros(n, n);
    ts.view_mut((0, 0), (t.nrows(), t.ncols())).copy_from(t);
    let smax = singular_values(&ts).first().copied().unwrap_or(0.0);
    if smax > 1.0 + 1e-9 {
        return Err(Error::Invalid(format!(
            "transfer matrix has gain (largest singular value {smax:.6} > 1): it cannot describe a passive circuit"
        )));
    }
    let id = eye(n);
    let a = sqrtm_psd(&(&id - &ts * ts.adjoint()));
    let b = sqrtm_psd(&(&id - ts.adjoint() * &ts));
    let mut u = Mat::zeros(2 * n, 2 * n);
    u.view_mut((0, 0), (n, n)).copy_from(&ts);
    u.view_mut((0, n), (n, n)).copy_from(&a);
    u.view_mut((n, 0), (n, n)).copy_from(&b);
    u.view_mut((n, n), (n, n)).copy_from(&(-ts.adjoint()));
    Ok(u)
}

/// Total transmission of each input mode, `sum_i |T_ij|^2`.
pub fn column_transmission(t: &Mat) -> Vec<f64> {
    (0..t.ncols())
        .map(|j| (0..t.nrows()).map(|i| t[(i, j)].norm_sqr()).sum())
        .collect()
}

/// Submatrix with the given rows and columns (repeats allowed).
pub fn submatrix(m: &Mat, rows: &[usize], cols: &[usize]) -> Mat {
    Mat::from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])])
}

/// Matrix inverse (LU); errors if singular.
pub fn inverse(m: &Mat) -> Result<Mat> {
    m.clone()
        .try_inverse()
        .ok_or_else(|| Error::Numerical("singular matrix".into()))
}

/// Determinant (LU).
pub fn det(m: &Mat) -> C64 {
    if m.nrows() == 0 {
        return C64::new(1.0, 0.0);
    }
    m.clone().determinant()
}

/// Characteristic polynomial `det(x 1 - A) = x^n + c[1] x^(n-1) + ... + c[n]`;
/// returns `c` with `c[0] = 1`.
///
/// The matrix is reduced to upper Hessenberg form (Householder, numerically
/// stable) and La Budde's recurrence gives the coefficients in O(n^3).
pub fn charpoly(a: &Mat) -> Vec<C64> {
    let n = a.nrows();
    if n == 0 {
        return vec![C64::new(1.0, 0.0)];
    }
    let h = if n > 2 {
        nalgebra::linalg::Hessenberg::new(a.clone()).h()
    } else {
        a.clone()
    };
    // p[m] = char poly of the leading m x m block, as coefficient vectors in
    // ascending powers of x (p[m][k] multiplies x^k).
    let mut p: Vec<Vec<C64>> = Vec::with_capacity(n + 1);
    p.push(vec![C64::new(1.0, 0.0)]);
    for m in 1..=n {
        let mut cur = vec![C64::new(0.0, 0.0); m + 1];
        // (x - h_mm) p_{m-1}
        let amm = h[(m - 1, m - 1)];
        for k in 0..m {
            cur[k + 1] += p[m - 1][k];
            cur[k] -= amm * p[m - 1][k];
        }
        // - sum_{i=1}^{m-1} h_{m-i, m} (prod_{j=m-i+1}^{m} b_j) p_{m-i-1}
        let mut prod = C64::new(1.0, 0.0);
        for i in 1..m {
            prod *= h[(m - i, m - i - 1)];
            let coef = h[(m - i - 1, m - 1)] * prod;
            if coef == C64::new(0.0, 0.0) {
                continue;
            }
            for (k, v) in p[m - i - 1].iter().enumerate() {
                cur[k] -= coef * v;
            }
        }
        p.push(cur);
    }
    // convert ascending coefficients of p_n to c[k] (descending, monic)
    let pn = &p[n];
    (0..=n).map(|k| pn[n - k]).collect()
}

/// Power traces `tr(A^k)` for `k = 1..=kmax` from the characteristic
/// polynomial and Newton's identities (returned vector index `k-1`).
pub fn power_traces(a: &Mat, kmax: usize) -> Vec<C64> {
    let n = a.nrows();
    let c = charpoly(a);
    let mut p = vec![C64::new(0.0, 0.0); kmax];
    for k in 1..=kmax {
        let mut s = C64::new(0.0, 0.0);
        if k <= n {
            s -= c[k] * (k as f64);
            for i in 1..k {
                s -= c[i] * p[k - i - 1];
            }
        } else {
            for i in 1..=n {
                s -= c[i] * p[k - i - 1];
            }
        }
        p[k - 1] = s;
    }
    p
}

/// Small deterministic random number generator (xoshiro256**), so results
/// and tests are reproducible without a `rand` dependency.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Seeded generator (seed expanded with splitmix64).
    pub fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut s = [0u64; 4];
        for x in s.iter_mut() {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut y = z;
            y = (y ^ (y >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            y = (y ^ (y >> 27)).wrapping_mul(0x94D049BB133111EB);
            *x = y ^ (y >> 31);
        }
        Rng { s }
    }
    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    /// Complex Gaussian with unit variance `E|z|^2 = 1`.
    pub fn cnormal(&mut self) -> C64 {
        C64::new(self.normal(), self.normal()) * std::f64::consts::FRAC_1_SQRT_2
    }
}

/// Haar-random `n x n` unitary (QR of a complex Ginibre matrix with the
/// phases of R's diagonal divided out; Mezzadri 2007).
pub fn haar_unitary(n: usize, rng: &mut Rng) -> Mat {
    let z = Mat::from_fn(n, n, |_, _| rng.cnormal());
    let qr = z.qr();
    let mut q = qr.q();
    let r = qr.r();
    for j in 0..n {
        let d = r[(j, j)];
        let ph = if d.norm() > 0.0 {
            d / d.norm()
        } else {
            C64::new(1.0, 0.0)
        };
        for i in 0..n {
            q[(i, j)] *= ph;
        }
    }
    q
}

/// Random complex matrix with i.i.d. unit complex-Gaussian entries.
pub fn random_complex(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
    Mat::from_fn(rows, cols, |_, _| rng.cnormal())
}

/// Random complex symmetric matrix.
pub fn random_symmetric(n: usize, rng: &mut Rng) -> Mat {
    let a = random_complex(n, n, rng);
    (&a + a.transpose()) * C64::new(0.5, 0.0)
}

/// Fidelity `(tr sqrt(sqrt(rho) sigma sqrt(rho)))^2` of two density matrices
/// (Uhlmann-Jozsa; squared convention, so pure states give `|<a|b>|^2`).
pub fn fidelity(rho: &Mat, sigma: &Mat) -> f64 {
    let sr = sqrtm_psd(rho);
    let m = &sr * sigma * &sr;
    let (w, _) = hermitian_eig(&m);
    let t: f64 = w.iter().map(|x| x.max(0.0).sqrt()).sum();
    t * t
}

/// Purity `tr(rho^2)`.
pub fn purity(rho: &Mat) -> f64 {
    (rho * rho).trace().re
}

/// Trace distance `1/2 ||rho - sigma||_1`.
pub fn trace_distance(rho: &Mat, sigma: &Mat) -> f64 {
    let (w, _) = hermitian_eig(&(rho - sigma));
    0.5 * w.iter().map(|x| x.abs()).sum::<f64>()
}

/// Von Neumann entropy in bits.
pub fn entropy(rho: &Mat) -> f64 {
    let (w, _) = hermitian_eig(rho);
    -w.iter()
        .filter(|&&x| x > 1e-15)
        .map(|x| x * x.log2())
        .sum::<f64>()
}

/// Outer product `|a><b|`.
pub fn outer(a: &DVector<C64>, b: &DVector<C64>) -> Mat {
    a * b.adjoint()
}

thread_local! {
    static SEQUENTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True inside [`run_sequential`]: kernels then do not split their work
/// across threads (a batch already runs one item per thread).
pub fn sequential() -> bool {
    SEQUENTIAL.with(|s| s.get())
}

/// Run `f` with the kernels' internal parallelism off on this thread (used by
/// the batch functions, which parallelise over the items).
pub fn run_sequential<T>(f: impl FnOnce() -> T) -> T {
    let prev = SEQUENTIAL.with(|s| s.replace(true));
    let r = f();
    SEQUENTIAL.with(|s| s.set(prev));
    r
}

/// `prod_i n_i!` of an occupation pattern (Fock-state normalisations).
pub fn occupation_factorial(occ: &[usize]) -> f64 {
    occ.iter().map(|&k| factorial(k)).product()
}

/// Truncated annihilation operator (`d x d`), for tests against operator
/// exponentials.
#[cfg(test)]
pub(crate) fn annihilation(d: usize) -> Mat {
    Mat::from_fn(d, d, |i, j| {
        if j == i + 1 {
            C64::new((j as f64).sqrt(), 0.0)
        } else {
            C64::new(0.0, 0.0)
        }
    })
}

/// n! as f64.
pub fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

/// Binomial coefficient as f64.
pub fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

/// Real matrix square root of a matrix with no eigenvalues on the closed
/// negative real axis (Denman-Beavers iteration).
pub fn sqrtm_general(a: &nalgebra::DMatrix<f64>) -> Result<nalgebra::DMatrix<f64>> {
    let n = a.nrows();
    let mut y = a.clone();
    let mut z = nalgebra::DMatrix::<f64>::identity(n, n);
    for _ in 0..100 {
        let yi = y
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Numerical("sqrtm: singular iterate".into()))?;
        let zi = z
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Numerical("sqrtm: singular iterate".into()))?;
        let yn = (&y + zi) * 0.5;
        let zn = (&z + yi) * 0.5;
        let d = (&yn - &y).norm() / yn.norm().max(1e-300);
        y = yn;
        z = zn;
        if d < 1e-14 {
            return Ok(y);
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charpoly_traces() {
        let mut rng = Rng::new(3);
        let a = random_complex(7, 7, &mut rng);
        let p = power_traces(&a, 9);
        let mut ak = a.clone();
        for k in 1..=9 {
            assert!(
                (ak.trace() - p[k - 1]).norm() < 1e-8 * ak.trace().norm().max(1.0),
                "k={k}"
            );
            ak = &ak * &a;
        }
    }

    #[test]
    fn dilation_is_unitary() {
        let mut rng = Rng::new(5);
        let u = haar_unitary(4, &mut rng);
        let t = &u * C64::new(0.8, 0.0);
        let d = dilate(&t).unwrap();
        assert!(is_unitary(&d, 1e-10));
        assert!(is_unitary(&u, 1e-12));
    }
}
