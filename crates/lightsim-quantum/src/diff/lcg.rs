//! Non-Gaussian states as linear combinations of Gaussians (LCG), on the tape.
//!
//! A state (or any operator) is written through its Wigner function as a sum
//! of Gaussian terms that share one covariance:
//!
//! `W(xi) = sum_k w_k G_V(xi - mu_k)`,   `G_V(x) = exp(-x^T V^-1 x / 2) / sqrt((2 pi)^{2n} det V)`,
//!
//! with complex weights `w_k` (kept as logarithms) and complex means `mu_k`
//! (Bourassa et al., PRX Quantum 2, 040315 (2021)). The ket-bra
//! `|alpha><beta|` of two coherent states is one such term, with `V = 1`,
//! `mu = (alpha + beta^*, -i (alpha - beta^*))` (hbar = 2, `xxpp` ordering)
//! and `w = <beta|alpha>`. So a superposition of `J` displaced copies of one
//! pure Gaussian state (`S sum_j a_j |alpha_j>`) is `J^2` terms with the
//! shared covariance `S S^T`: cat states (`J = 2`), squeezed cats, and
//! finite-energy GKP states (a comb of squeezed peaks under a Gaussian
//! envelope).
//!
//! Gaussian channels map every term alike (`V -> X V X^T + Y`,
//! `mu_k -> X mu_k`, weights unchanged), so all the channels of
//! [`super::gaussian`] apply; homodyne conditioning reweights each term by a
//! Gaussian density at a complex mean and moves its mean, with one shared
//! conditional covariance. Overlaps (fidelities with pure targets), Wigner
//! values, characteristic functions (stabiliser and logical-operator
//! expectations), expectations of lattice-periodic functions of homodyne
//! outcomes (binned decoding, computed exactly through their Fourier
//! series) and Fock density matrices are sums over terms. Every operation
//! records itself on the tape, so all of them are differentiable.
//!
//! Cost: a product state of `n` modes with `T_i` terms each has `prod T_i`
//! terms (`J_i^2` per mode); each operation is linear in the number of terms.

use super::gaussian::{self as dg, GState, half_swap, ladder, quad_index};
use super::{Tape, Var};
use crate::{C64, Error, Mat, Result};
use std::f64::consts::PI;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);
const I: C64 = C64::new(0.0, 1.0);

/// hbar of the quadrature convention (vacuum variance 1).
pub const HBAR: f64 = 2.0;

/// Distance between the `|0>` and `|1>` peaks of a square GKP code,
/// `sqrt(pi hbar)`; the stabilisers translate by twice this.
pub fn gkp_spacing() -> f64 {
    (PI * HBAR).sqrt()
}

/// A linear combination of Gaussians on `n` modes.
#[derive(Clone, Copy, Debug)]
pub struct GSum {
    /// Number of modes.
    pub n: usize,
    /// Shared covariance, `2n x 2n` (real values).
    pub cov: Var,
    /// Means, `2n x K` (complex).
    pub means: Var,
    /// Logarithms of the weights, `K x 1` (complex).
    pub logw: Var,
}

fn ones(r: usize, c: usize) -> Mat {
    Mat::from_element(r, c, ONE)
}

fn colsum(t: &Tape, m: Var) -> Var {
    let r = t.shape(m).0;
    t.lmul_const(&ones(1, r), m)
}

fn bcast_rows(t: &Tape, row: Var, r: usize) -> Var {
    t.lmul_const(&ones(r, 1), row)
}

fn bcast_cols(t: &Tape, col: Var, k: usize) -> Var {
    t.rmul_const(col, &ones(1, k))
}

fn bcast_scalar(t: &Tape, s: Var, r: usize, c: usize) -> Var {
    let o = t.var(ones(r, c));
    t.smul(s, o)
}

/// `sum_k exp(logw_k)` (complex scalar).
fn total(t: &Tape, logw: Var) -> Var {
    t.sum(t.exp(logw))
}

impl GSum {
    /// Number of terms.
    pub fn terms(&self, t: &Tape) -> usize {
        t.shape(self.logw).0
    }

    fn gstate(&self) -> GState {
        GState {
            m: self.n,
            cov: self.cov,
            means: self.means,
        }
    }

    fn with(&self, s: GState) -> GSum {
        GSum {
            n: s.m,
            cov: s.cov,
            means: s.means,
            logw: self.logw,
        }
    }

    /// A Gaussian state as a one-term sum.
    pub fn from_gaussian(t: &Tape, s: &GState) -> GSum {
        GSum {
            n: s.m,
            cov: s.cov,
            means: s.means,
            logw: t.var(Mat::zeros(1, 1)),
        }
    }

    /// Normalise to unit trace; returns the state and the trace before.
    pub fn normalized(&self, t: &Tape) -> (GSum, Var) {
        let z = t.re(total(t, self.logw));
        let k = self.terms(t);
        let lz = bcast_scalar(t, t.ln(z), k, 1);
        (
            GSum {
                logw: t.sub(self.logw, lz),
                ..*self
            },
            z,
        )
    }
}

/// Superposition `S sum_j a_j |alpha_j>` of coherent states (`alphas`: `n x J`
/// complex, one column per ket; `amps`: `J x 1`, all non-zero) after an
/// optional symplectic `sym` (`2n x 2n`, e.g. squeezing), normalised. The
/// result has `J^2` terms.
pub fn from_kets(t: &Tape, alphas: Var, amps: Var, sym: Option<Var>) -> Result<GSum> {
    let (n, j) = t.shape(alphas);
    if t.shape(amps) != (j, 1) {
        return Err(Error::Invalid("from_kets: one amplitude per ket".into()));
    }
    if t.value(amps).iter().any(|z| z.norm() == 0.0) {
        return Err(Error::Invalid(
            "from_kets: amplitudes must be non-zero".into(),
        ));
    }
    let rows: Vec<usize> = (0..n).collect();
    let cj: Vec<usize> = (0..j * j).map(|k| k / j).collect();
    let cl: Vec<usize> = (0..j * j).map(|k| k % j).collect();
    let aj = t.gather(alphas, &rows, &cj);
    let al = t.gather(alphas, &rows, &cl);
    let alc = t.conj(al);
    let mx = t.add(aj, alc);
    let mp = t.scale(t.sub(aj, alc), -I);
    let mut means = t.blocks(&[vec![mx], vec![mp]]);
    let la = t.ln(amps);
    let lj = t.gather(la, &cj, &[0]);
    let ll = t.conj(t.gather(la, &cl, &[0]));
    // log <alpha_l|alpha_j> = -|a_j|^2/2 - |a_l|^2/2 + conj(a_l) a_j
    let ov = t.sub(
        colsum(t, t.hadamard(alc, aj)),
        t.scale(
            t.add(colsum(t, t.abs2(aj)), colsum(t, t.abs2(al))),
            C64::new(0.5, 0.0),
        ),
    );
    let logw = t.sum_of(&[lj, ll, t.transpose(ov)]);
    let mut cov = t.var(Mat::identity(2 * n, 2 * n));
    if let Some(s) = sym {
        if t.shape(s) != (2 * n, 2 * n) {
            return Err(Error::Invalid(
                "from_kets: symplectic must be 2n x 2n".into(),
            ));
        }
        cov = t.mul(s, t.transpose(s));
        means = t.mul(s, means);
    }
    let g = GSum {
        n,
        cov,
        means,
        logw,
    };
    Ok(g.normalized(t).0)
}

/// Coherent state (one term).
pub fn coherent(t: &Tape, alpha: &[C64]) -> GSum {
    let n = alpha.len();
    let mut d = Mat::zeros(2 * n, 1);
    for (i, a) in alpha.iter().enumerate() {
        d[(i, 0)] = C64::new(2.0 * a.re, 0.0);
        d[(i + n, 0)] = C64::new(2.0 * a.im, 0.0);
    }
    GSum {
        n,
        cov: t.var(Mat::identity(2 * n, 2 * n)),
        means: t.var(d),
        logw: t.var(Mat::zeros(1, 1)),
    }
}

/// Cat state `N (|alpha> + e^{i phi} |-alpha>)` (`alpha`: complex scalar node,
/// `phi`: real scalar node; `phi = 0` even, `pi` odd).
pub fn cat(t: &Tape, alpha: Var, phi: Var) -> Result<GSum> {
    let alphas = t.blocks(&[vec![alpha, t.neg(alpha)]]);
    let one = t.var(Mat::from_element(1, 1, ONE));
    let e = t.exp(t.scale(phi, I));
    let amps = t.blocks(&[vec![one], vec![e]]);
    from_kets(t, alphas, amps, None)
}

/// Squeezed cat: the cat state of [`cat`] followed by single-mode squeezing.
pub fn squeezed_cat(t: &Tape, alpha: Var, phi: Var, r: Var, angle: Var) -> Result<GSum> {
    let c = cat(t, alpha, phi)?;
    squeeze(t, &c, 0, r, angle)
}

/// Peaks (`x` positions) and amplitudes of the finite-energy square GKP state
/// `cos(theta/2) |0> + e^{i phi} sin(theta/2) |1>` with envelope `delta`:
/// `|mu> ~ sum_s exp(-delta^2 x_s^2 / 4) D(x_s) S|0>`, `x_s = (2s + mu) sqrt(pi hbar)`,
/// where `S|0>` is the vacuum squeezed to variance `delta^2` in `x` (hbar = 2;
/// in hbar = 1 units: peak variance `delta^2 / 2`, envelope `exp(-delta^2 q^2 / 2)`).
/// Peaks whose envelope falls below `1e-10` are dropped.
pub fn gkp_peaks(theta: f64, phi: f64, delta: f64) -> (Vec<f64>, Vec<C64>) {
    let l = gkp_spacing();
    let xmax = (4.0 * 23.0f64).sqrt() / delta;
    let smax = (xmax / l).ceil() as i64 + 1;
    let (c0, c1) = (
        C64::new((theta / 2.0).cos(), 0.0),
        C64::from_polar((theta / 2.0).sin(), phi),
    );
    let mut xs = vec![];
    let mut amps = vec![];
    for k in -smax..=smax {
        let x = k as f64 * l;
        if x.abs() > xmax {
            continue;
        }
        let c = if k.rem_euclid(2) == 0 { c0 } else { c1 };
        if c.norm() < 1e-15 {
            continue;
        }
        xs.push(x);
        amps.push(c * (-delta * delta * x * x / 4.0).exp());
    }
    (xs, amps)
}

/// Finite-energy square GKP state on one mode (see [`gkp_peaks`]); `theta =
/// 0`: `|0>`, `pi`: `|1>`, `pi/2, 0`: `|+>`, `pi/2, pi/4`: the magic state
/// `|0> + e^{i pi/4}|1>` (`T|+>`).
pub fn gkp(t: &Tape, theta: f64, phi: f64, delta: f64) -> Result<GSum> {
    if delta <= 0.0 {
        return Err(Error::Invalid("gkp: delta must be positive".into()));
    }
    let (xs, amps) = gkp_peaks(theta, phi, delta);
    // pre-squeezing coherent amplitudes: S|a> has x-mean 2 delta a
    let alphas = t.var(Mat::from_iterator(
        1,
        xs.len(),
        xs.iter().map(|x| C64::new(x / (2.0 * delta), 0.0)),
    ));
    let amps = t.var(Mat::from_column_slice(amps.len(), 1, &amps));
    let sym = t.var(Mat::from_row_slice(
        2,
        2,
        &[C64::new(delta, 0.0), ZERO, ZERO, C64::new(1.0 / delta, 0.0)],
    ));
    from_kets(t, alphas, amps, Some(sym))
}

/// Tensor product: modes of `a` first. Terms: all pairs.
pub fn tensor(t: &Tape, a: &GSum, b: &GSum) -> GSum {
    let (na, nb) = (a.n, b.n);
    let (ka, kb) = (a.terms(t), b.terms(t));
    let n = na + nb;
    let zab = t.var(Mat::zeros(2 * na, 2 * nb));
    let zba = t.var(Mat::zeros(2 * nb, 2 * na));
    let bd = t.blocks(&[vec![a.cov, zab], vec![zba, b.cov]]); // (xa, pa, xb, pb)
    // reorder to (xa, xb, pa, pb)
    let perm: Vec<usize> = (0..na)
        .chain(2 * na..2 * na + nb)
        .chain(na..2 * na)
        .chain(2 * na + nb..2 * na + 2 * nb)
        .collect();
    let cov = t.gather(bd, &perm, &perm);
    let ia: Vec<usize> = (0..ka * kb).map(|k| k / kb).collect();
    let ib: Vec<usize> = (0..ka * kb).map(|k| k % kb).collect();
    let ma = t.gather(a.means, &(0..2 * na).collect::<Vec<_>>(), &ia);
    let mb = t.gather(b.means, &(0..2 * nb).collect::<Vec<_>>(), &ib);
    let stacked = t.blocks(&[vec![ma], vec![mb]]);
    let means = t.gather(stacked, &perm, &(0..ka * kb).collect::<Vec<_>>());
    let logw = t.add(t.gather(a.logw, &ia, &[0]), t.gather(b.logw, &ib, &[0]));
    GSum {
        n,
        cov,
        means,
        logw,
    }
}

macro_rules! channel {
    ($(#[$doc:meta])* $name:ident ( $($arg:ident : $ty:ty),* ) ) => {
        $(#[$doc])*
        pub fn $name(t: &Tape, g: &GSum, $($arg: $ty),*) -> Result<GSum> {
            Ok(g.with(dg::$name(t, &g.gstate(), $($arg),*)?))
        }
    };
}

channel!(
    /// Single-mode squeezing (see [`super::gaussian::squeeze`]).
    squeeze(i: usize, r: Var, phi: Var)
);
channel!(
    /// Two-mode squeezing.
    two_mode_squeeze(i: usize, j: usize, r: Var, phi: Var)
);
channel!(
    /// Phase rotation.
    rotate(i: usize, theta: Var)
);
channel!(
    /// Unitary interferometer on `modes`.
    interferometer(modes: &[usize], u: Var)
);
channel!(
    /// Beam splitter.
    beamsplitter(i: usize, j: usize, theta: Var, phi: Var)
);
channel!(
    /// Lossy `k x k` transfer matrix on `modes`, vacuum or thermal noise.
    passive(modes: &[usize], tm: Var, n_env: f64)
);
channel!(
    /// Lossy rectangular matrix on the whole state.
    linear(tm: Var, n_env: f64)
);
channel!(
    /// Pure loss on one mode.
    loss(i: usize, eta: Var)
);

/// Additive Gaussian noise `V -> V + Y`.
pub fn add_noise(t: &Tape, g: &GSum, y: Var) -> GSum {
    g.with(dg::add_noise(t, &g.gstate(), y))
}

/// A full real linear map on the quadratures: `V -> X V X^T + Y`, `mu -> X mu`.
pub fn gaussian_channel(t: &Tape, g: &GSum, x: Var, y: Option<Var>) -> GSum {
    let xt = t.transpose(x);
    let mut cov = t.mul(t.mul(x, g.cov), xt);
    if let Some(y) = y {
        cov = t.add(cov, y);
    }
    GSum {
        n: t.shape(x).0 / 2,
        cov,
        means: t.mul(x, g.means),
        logw: g.logw,
    }
}

/// Displace mode `i` by the complex scalar node `alpha`.
pub fn displace(t: &Tape, g: &GSum, i: usize, alpha: Var) -> GSum {
    let n = g.n;
    let two = C64::new(2.0, 0.0);
    let dx = t.embed(t.scale(t.re(alpha), two), i, 0, 2 * n, 1);
    let dp = t.embed(t.scale(t.im(alpha), two), i + n, 0, 2 * n, 1);
    let d = t.add(dx, dp);
    let k = g.terms(t);
    GSum {
        means: t.add(g.means, bcast_cols(t, d, k)),
        ..*g
    }
}

/// Reduced state of `modes` (partial trace).
pub fn reduce(t: &Tape, g: &GSum, modes: &[usize]) -> GSum {
    let idx = quad_index(modes, g.n);
    let k = g.terms(t);
    GSum {
        n: modes.len(),
        cov: t.gather(g.cov, &idx, &idx),
        means: t.gather(g.means, &idx, &(0..k).collect::<Vec<_>>()),
        logw: g.logw,
    }
}

/// Trace `sum_k w_k` (real part).
pub fn norm(t: &Tape, g: &GSum) -> Var {
    t.re(total(t, g.logw))
}

/// Homodyne measurement of `x cos(theta_k) + p sin(theta_k)` on `modes` with
/// outcomes `y` (`k x 1` real node): the normalised conditional state of the
/// other modes and the probability density of the outcomes.
pub fn homodyne(
    t: &Tape,
    g: &GSum,
    modes: &[usize],
    angles: &[f64],
    y: Var,
) -> Result<(GSum, Var)> {
    let kq = modes.len();
    if angles.len() != kq || t.shape(y) != (kq, 1) {
        return Err(Error::Invalid(
            "homodyne: one angle and one outcome per mode".into(),
        ));
    }
    let mut st = *g;
    for (&i, &th) in modes.iter().zip(angles) {
        let a = t.complex(C64::from_polar(1.0, -th));
        st = interferometer(t, &st, &[i], a)?;
    }
    let rest: Vec<usize> = (0..g.n).filter(|i| !modes.contains(i)).collect();
    let ia = quad_index(&rest, g.n);
    let ib: Vec<usize> = modes.to_vec();
    let k = g.terms(t);
    let all: Vec<usize> = (0..k).collect();
    let va = t.gather(st.cov, &ia, &ia);
    let vab = t.gather(st.cov, &ia, &ib);
    let vb = t.gather(st.cov, &ib, &ib);
    let vbi = t.inverse(vb)?;
    let ma = t.gather(st.means, &ia, &all);
    let mb = t.gather(st.means, &ib, &all);
    let r = t.sub(bcast_cols(t, y, k), mb);
    let gain = t.mul(vab, vbi);
    let cov = t.sub(va, t.mul(gain, t.transpose(vab)));
    let means = t.add(ma, t.mul(gain, r));
    let q = t.transpose(colsum(t, t.hadamard(r, t.mul(vbi, r))));
    let ld = t.logdet(vb)?;
    let cst = t.add_const(
        t.scale(ld, C64::new(-0.5, 0.0)),
        &Mat::from_element(1, 1, C64::new(-0.5 * kq as f64 * (2.0 * PI).ln(), 0.0)),
    );
    let logw = t.sum_of(&[
        st.logw,
        t.scale(q, C64::new(-0.5, 0.0)),
        bcast_scalar(t, cst, k, 1),
    ]);
    let out = GSum {
        n: rest.len(),
        cov,
        means,
        logw,
    };
    let (out, p) = out.normalized(t);
    Ok((out, p))
}

/// Overlap `Tr(rho sigma) = (4 pi)^n sum_kl w_k v_l G_{V+W}(mu_k - nu_l)`
/// (hbar = 2): the fidelity when either state is pure. The loop runs over the
/// terms of `b` (give the smaller sum second).
pub fn overlap(t: &Tape, a: &GSum, b: &GSum) -> Result<Var> {
    if a.n != b.n {
        return Err(Error::Invalid("overlap: different mode counts".into()));
    }
    let n = a.n;
    let ka = a.terms(t);
    let kb = b.terms(t);
    let w = t.add(a.cov, b.cov);
    let wi = t.inverse(w)?;
    let ld = t.logdet(w)?;
    let cst = t.add_const(
        t.scale(ld, C64::new(-0.5, 0.0)),
        &Mat::from_element(
            1,
            1,
            C64::new(n as f64 * ((4.0 * PI).ln() - (2.0 * PI).ln()), 0.0),
        ),
    );
    let base = t.add(a.logw, bcast_scalar(t, cst, ka, 1));
    let rows: Vec<usize> = (0..2 * n).collect();
    let mut parts = vec![];
    for l in 0..kb {
        let nu = t.gather(b.means, &rows, &[l]);
        let r = t.sub(a.means, bcast_cols(t, nu, ka));
        let q = t.transpose(colsum(t, t.hadamard(r, t.mul(wi, r))));
        let lw = t.gather(b.logw, &[l], &[0]);
        let e = t.sum_of(&[
            base,
            t.scale(q, C64::new(-0.5, 0.0)),
            bcast_scalar(t, lw, ka, 1),
        ]);
        parts.push(t.sum(t.exp(e)));
    }
    Ok(t.re(t.sum_of(&parts)))
}

/// Wigner function at the columns of `points` (`2n x P`, real): `P x 1`.
pub fn wigner(t: &Tape, g: &GSum, points: &Mat) -> Result<Var> {
    let n = g.n;
    if points.nrows() != 2 * n {
        return Err(Error::Invalid("wigner: points must have 2n rows".into()));
    }
    let k = g.terms(t);
    let vi = t.inverse(g.cov)?;
    let ld = t.logdet(g.cov)?;
    let cst = t.add_const(
        t.scale(ld, C64::new(-0.5, 0.0)),
        &Mat::from_element(1, 1, C64::new(-(n as f64) * (2.0 * PI).ln(), 0.0)),
    );
    let base = t.add(g.logw, bcast_scalar(t, cst, k, 1));
    let mut vals = vec![];
    for c in 0..points.ncols() {
        let xi = points.column(c).into_owned();
        let r = t.sub(t.var(Mat::from_fn(2 * n, k, |i, _| xi[i])), g.means);
        let q = t.transpose(colsum(t, t.hadamard(r, t.mul(vi, r))));
        let e = t.add(base, t.scale(q, C64::new(-0.5, 0.0)));
        vals.push(t.sum(t.exp(e)));
    }
    let col = t.blocks(&vals.iter().map(|v| vec![*v]).collect::<Vec<_>>());
    Ok(t.re(col))
}

/// Expectations `E[exp(i k_f . xi)]` (`ks`: `F x 2n`, real rows): the
/// characteristic function of the Wigner function, i.e. the expectation of
/// the operator `exp(i k . xi_hat)` (a displacement). Returns `F x 1`.
pub fn expect_exp(t: &Tape, g: &GSum, ks: &Mat) -> Result<Var> {
    let n = g.n;
    if ks.ncols() != 2 * n {
        return Err(Error::Invalid(
            "expect_exp: rows of length 2n needed".into(),
        ));
    }
    let f = ks.nrows();
    let k = g.terms(t);
    let phase = t.scale(t.lmul_const(ks, g.means), I); // F x K
    let kv = t.lmul_const(ks, t.rmul_const(g.cov, &ks.transpose())); // F x F
    let quad = t.diag_of(kv); // F x 1
    let lw = bcast_rows(t, t.transpose(g.logw), f); // F x K
    let e = t.sum_of(&[
        phase,
        lw,
        bcast_cols(t, t.scale(quad, C64::new(-0.5, 0.0)), k),
    ]);
    Ok(t.rmul_const(t.exp(e), &ones(k, 1)))
}

/// Expectation of `sum_m a_m exp(i 2 pi sum_j m_j u_j / L_j)`, a function of
/// the quadratures `u_j = x cos(theta_j) + p sin(theta_j)` of modes `quads[j]
/// = (mode, theta)` that is periodic with periods `periods[j]`, given by its
/// Fourier coefficients (`freqs[m]` integer vectors, `coeffs[m]`). With the
/// coefficients of an indicator, this is the exact probability that binned
/// homodyne outcomes decode to a given result. Returns a real scalar.
pub fn periodic_expectation(
    t: &Tape,
    g: &GSum,
    quads: &[(usize, f64)],
    periods: &[f64],
    freqs: &[Vec<i64>],
    coeffs: &[C64],
) -> Result<Var> {
    let n = g.n;
    let mut ks = Mat::zeros(freqs.len(), 2 * n);
    for (f, m) in freqs.iter().enumerate() {
        for (j, &(mode, th)) in quads.iter().enumerate() {
            let w = 2.0 * PI * m[j] as f64 / periods[j];
            ks[(f, mode)] += C64::new(w * th.cos(), 0.0);
            ks[(f, mode + n)] += C64::new(w * th.sin(), 0.0);
        }
    }
    let e = expect_exp(t, g, &ks)?;
    let a = Mat::from_row_slice(1, coeffs.len(), coeffs);
    Ok(t.re(t.lmul_const(&a, e)))
}

/// GKP stabiliser expectations of one mode of a square code,
/// `(<S_z>, <S_x>) = (<exp(i l x)>, <exp(-i l p)>)` with `l = sqrt(pi hbar)`.
/// With hbar = 2, `exp(-i a p / 2)` translates `x` by `a`, so `S_x` translates
/// `x` by `2l` and `S_z` translates `p` by `2l`; the logical operators are
/// `Z = exp(i l x / 2)` and `X = exp(-i l p / 2)`.
pub fn gkp_stabilizers(t: &Tape, g: &GSum, mode: usize) -> Result<(Var, Var)> {
    let n = g.n;
    let l = gkp_spacing();
    let mut ks = Mat::zeros(2, 2 * n);
    ks[(0, mode)] = C64::new(l, 0.0);
    ks[(1, mode + n)] = C64::new(-l, 0.0);
    let e = expect_exp(t, g, &ks)?;
    Ok((t.gather(e, &[0], &[0]), t.gather(e, &[1], &[0])))
}

/// Effective squeezing of a GKP state in dB from its stabilisers:
/// `Delta_x^2 = -2 ln|<exp(i l x)>| / l^2` (the variance of `x` around the
/// peaks, vacuum units), `dB = -10 log10(Delta^2)`; and the same for `p`.
pub fn effective_squeezing_db(t: &Tape, g: &GSum, mode: usize) -> Result<(Var, Var)> {
    let (sz, sx) = gkp_stabilizers(t, g, mode)?;
    let l2 = gkp_spacing().powi(2);
    let db = |s: Var| -> Var {
        // -10 log10(-2 ln|s| / l^2) = -10 log10(-ln|s|^2 / l^2)
        let lnabs2 = t.ln(t.abs2(s));
        let d2 = t.scale(lnabs2, C64::new(-1.0 / l2, 0.0));
        t.re(t.scale(t.ln(d2), C64::new(-10.0 / std::f64::consts::LN_10, 0.0)))
    };
    Ok((db(sz), db(sx)))
}

/// Fock density matrix `rho[n, k]` in the box `cutoffs` (row-major), the sum
/// over terms of the Bargmann recurrence of each term. Cost: terms times the
/// square of the box.
pub fn fock_dm(t: &Tape, g: &GSum, cutoffs: &[usize]) -> Result<Var> {
    let n = g.n;
    if cutoffs.len() != n {
        return Err(Error::Invalid("fock_dm: one cutoff per mode".into()));
    }
    let r = ladder(n);
    let x = half_swap(n);
    let q = t.add_const(
        t.lmul_const(&r.map(|z| z.conj()), t.rmul_const(g.cov, &r.transpose())),
        &(Mat::identity(2 * n, 2 * n) * C64::new(0.5, 0.0)),
    );
    let qi = t.inverse(q)?;
    let aw = t.lmul_const(
        &x,
        t.conj(t.add_const(t.neg(qi), &Mat::identity(2 * n, 2 * n))),
    );
    let a = t.rmul_const(t.lmul_const(&x, aw), &x);
    let ldq = t.logdet(q)?;
    let k = g.terms(t);
    let cc: Vec<usize> = cutoffs.iter().chain(cutoffs.iter()).copied().collect();
    let nn: usize = cutoffs.iter().product();
    let rows: Vec<usize> = (0..2 * n).collect();
    let mut parts = vec![];
    for term in 0..k {
        let mu = t.gather(g.means, &rows, &[term]);
        let beta = t.lmul_const(&r, mu);
        let bt = t.lmul_const(&x, beta); // holomorphic stand-in for conj(beta)
        let gamma = t.sub(bt, t.mul(aw, beta));
        let b = t.lmul_const(&x, gamma);
        let e = t.mul(t.transpose(beta), t.mul(qi, bt));
        let lw = t.gather(g.logw, &[term], &[0]);
        let logc = t.sum_of(&[
            t.scale(e, C64::new(-0.5, 0.0)),
            t.scale(ldq, C64::new(-0.5, 0.0)),
            lw,
        ]);
        let c = t.exp(logc);
        parts.push(super::fock::recurrence(t, a, b, c, &cc)?);
    }
    Ok(t.reshape(t.sum_of(&parts), nn, nn))
}

#[cfg(test)]
mod tests {
    use super::super::check_gradient;
    use super::*;
    use crate::linalg::{annihilation, factorial};

    fn coherent_vec(a: C64, d: usize) -> Mat {
        Mat::from_fn(d, 1, |k, _| {
            (-a.norm_sqr() / 2.0).exp() * a.powu(k as u32) / factorial(k).sqrt()
        })
    }

    fn real(x: f64) -> Mat {
        Mat::from_element(1, 1, C64::new(x, 0.0))
    }

    #[test]
    fn cat_matches_fock() {
        let a = C64::new(1.3, 0.4);
        let phi = 0.7;
        let d = 30;
        let v = coherent_vec(a, d) + coherent_vec(-a, d) * C64::from_polar(1.0, phi);
        let v = &v / C64::new(v.norm(), 0.0);
        let rho = &v * v.adjoint();
        let t = Tape::new();
        let (av, pv) = (t.complex(a), t.real(phi));
        let g = cat(&t, av, pv).unwrap();
        assert_eq!(g.terms(&t), 4);
        let dm = t.value(fock_dm(&t, &g, &[d]).unwrap());
        assert!((&dm - &rho).norm() < 1e-12, "{}", (&dm - &rho).norm());
        assert!((t.scalar(norm(&t, &g)).re - 1.0).abs() < 1e-14);
        // parity: W(0) = <(-1)^n> / (2 pi)
        let par: f64 = (0..d)
            .map(|k| {
                if k % 2 == 0 {
                    rho[(k, k)].re
                } else {
                    -rho[(k, k)].re
                }
            })
            .sum();
        let w0 = t.scalar(wigner(&t, &g, &Mat::zeros(2, 1)).unwrap()).re;
        assert!((w0 - par / (2.0 * PI)).abs() < 1e-13);
    }

    #[test]
    fn squeezed_cat_and_loss_match_fock() {
        let a = C64::new(1.1, 0.0);
        let (r, ang, eta): (f64, f64, f64) = (0.4, 0.3, 0.8);
        let d = 70;
        let ao = annihilation(d);
        let ad = ao.adjoint();
        let z = C64::from_polar(r, ang);
        let s = (((&ao * &ao) * z.conj() - (&ad * &ad) * z) * C64::new(0.5, 0.0)).exp();
        let v = coherent_vec(a, d) - coherent_vec(-a, d);
        let v = &s * (&v / C64::new(v.norm(), 0.0));
        let rho = &v * v.adjoint();
        // loss in Fock space: Kraus E_k = sum_n sqrt(C(n,k) eta^(n-k) (1-eta)^k) |n-k><n|
        let mut lost = Mat::zeros(d, d);
        for k in 0..d {
            let e = Mat::from_fn(d, d, |m, n| {
                if n >= k && m == n - k {
                    C64::new(
                        (crate::linalg::binomial(n, k)
                            * eta.powi((n - k) as i32)
                            * (1.0 - eta).powi(k as i32))
                        .sqrt(),
                        0.0,
                    )
                } else {
                    ZERO
                }
            });
            lost += &e * &rho * e.adjoint();
        }
        let t = Tape::new();
        let (av, pv, rv, gv, ev) = (
            t.complex(a),
            t.real(PI),
            t.real(r),
            t.real(ang),
            t.real(eta),
        );
        let g = squeezed_cat(&t, av, pv, rv, gv).unwrap();
        let g = loss(&t, &g, 0, ev).unwrap();
        let k = 24;
        let dm = t.value(fock_dm(&t, &g, &[k]).unwrap());
        let want = lost.view((0, 0), (k, k)).into_owned();
        assert!((&dm - &want).norm() < 1e-10, "{}", (&dm - &want).norm());
    }

    #[test]
    fn gkp_matches_fock_construction() {
        let (theta, phi, delta) = (1.0, 0.6, 0.45);
        let t = Tape::new();
        let g = gkp(&t, theta, phi, delta).unwrap();
        // Fock: sum_s a_s D(x_s / 2) S(r) |0>, x-squeezing to variance delta^2
        let d = 160;
        let ao = annihilation(d);
        let ad = ao.adjoint();
        let r = -delta.ln();
        let s = (((&ao * &ao) - (&ad * &ad)) * C64::new(0.5 * r, 0.0)).exp();
        let mut vac = Mat::zeros(d, 1);
        vac[(0, 0)] = ONE;
        let sq = &s * vac;
        let (xs, amps) = gkp_peaks(theta, phi, delta);
        let mut v = Mat::zeros(d, 1);
        for (x, c) in xs.iter().zip(&amps) {
            let al = C64::new(x / 2.0, 0.0);
            let dop = (&ad * al - &ao * al.conj()).exp();
            v += (&dop * &sq) * *c;
        }
        let v = &v / C64::new(v.norm(), 0.0);
        let k = 40;
        let want = (&v * v.adjoint()).view((0, 0), (k, k)).into_owned();
        let dm = t.value(fock_dm(&t, &g, &[k]).unwrap());
        assert!((&dm - &want).norm() < 1e-9, "{}", (&dm - &want).norm());
        // stabiliser expectation against the Fock-space displacement operator
        let l = gkp_spacing();
        let rho = &v * v.adjoint();
        let sz_op = ((&ad + &ao) * C64::new(0.0, l)).exp(); // exp(i l x), x = a + a^dagger
        let want_sz = (&rho * sz_op).trace();
        let (sz, _) = gkp_stabilizers(&t, &g, 0).unwrap();
        assert!(
            (t.scalar(sz) - want_sz).norm() < 1e-9,
            "{} {}",
            t.scalar(sz),
            want_sz
        );
    }

    #[test]
    fn homodyne_density_matches_fock_marginal() {
        // cat through a lossy coupler with vacuum, homodyne the second output
        let t = Tape::new();
        let (av, pv) = (t.complex(C64::new(1.2, 0.3)), t.real(0.0));
        let c = cat(&t, av, pv).unwrap();
        let g = tensor(&t, &c, &coherent(&t, &[ZERO]));
        let u = t.var(Mat::from_row_slice(
            2,
            2,
            &[
                C64::new(0.8, 0.0),
                C64::new(0.0, 0.5),
                C64::new(0.0, 0.5),
                C64::new(0.8, 0.1),
            ],
        ));
        let g = passive(&t, &g, &[0, 1], u, 0.0).unwrap();
        let th = 0.4;
        // density of x_theta of mode 1 from the Fock density matrix of the reduced state
        let red = reduce(&t, &g, &[1]);
        let d = 30;
        let rho = t.value(fock_dm(&t, &red, &[d]).unwrap());
        for &y in &[-1.0, 0.3, 1.7] {
            let yv = t.var(Mat::from_element(1, 1, C64::new(y, 0.0)));
            let (_, p) = homodyne(&t, &g, &[1], &[th], yv).unwrap();
            // <x_theta = y| = sum_n psi_n(y) e^{-i n theta} <n|, hbar = 2 Hermite functions
            let psi = hermite_functions(y, d);
            let v = Mat::from_fn(d, 1, |n, _| C64::from_polar(psi[n], n as f64 * th));
            let want = (v.adjoint() * &rho * &v)[(0, 0)].re;
            assert!(
                (t.scalar(p).re - want).abs() < 1e-10,
                "{y}: {} {}",
                t.scalar(p).re,
                want
            );
        }
    }

    /// Position wave functions of number states for x = a + a^dagger (hbar = 2).
    fn hermite_functions(x: f64, d: usize) -> Vec<f64> {
        // psi_n(x) = (2 pi)^(-1/4) e^(-x^2/4) He-type recurrence with q = x / sqrt(2)
        let q = x / 2f64.sqrt();
        let mut out = vec![0.0; d];
        out[0] = PI.powf(-0.25) * (-q * q / 2.0).exp() / 2f64.powf(0.25);
        if d > 1 {
            out[1] = 2f64.sqrt() * q * out[0];
        }
        for n in 2..d {
            out[n] = (2.0 / n as f64).sqrt() * q * out[n - 1]
                - ((n - 1) as f64 / n as f64).sqrt() * out[n - 2];
        }
        out
    }

    #[test]
    fn overlaps_and_gradients() {
        // cat fidelity with itself, with a coherent state (analytic)
        let t = Tape::new();
        let a = C64::new(0.9, -0.2);
        let (av, pv) = (t.complex(a), t.real(0.0));
        let c = cat(&t, av, pv).unwrap();
        let f = t.scalar(overlap(&t, &c, &c).unwrap()).re;
        assert!((f - 1.0).abs() < 1e-12);
        let coh = coherent(&t, &[a]);
        let fc = t.scalar(overlap(&t, &c, &coh).unwrap()).re;
        let n2 = 2.0 * (1.0 + (-2.0 * a.norm_sqr()).exp());
        let want = (1.0 + (-2.0 * a.norm_sqr()).exp()).powi(2) / n2;
        assert!((fc - want).abs() < 1e-12, "{fc} {want}");
        // gradient: cat -> lossy coupler with a squeezed mode -> homodyne -> fidelity with a cat
        let fig = |t: &Tape, v: &[Var]| -> Result<Var> {
            let c = cat(t, v[1], v[2])?;
            let z = t.real(0.0);
            let s = squeeze(
                t,
                &GSum::from_gaussian(t, &GState::vacuum(t, 1)),
                0,
                v[3],
                z,
            )?;
            let g = tensor(t, &c, &s);
            let g = passive(t, &g, &[0, 1], v[0], 0.0)?;
            let y = t.var(Mat::from_element(1, 1, C64::new(0.4, 0.0)));
            let (out, p) = homodyne(t, &g, &[1], &[0.3], y)?;
            let ta = t.complex(C64::new(0.8, 0.1));
            let tp = t.real(PI);
            let target = cat(t, ta, tp)?;
            Ok(t.mul(overlap(t, &out, &target)?, p))
        };
        let u = Mat::from_row_slice(
            2,
            2,
            &[
                C64::new(0.85, 0.05),
                C64::new(0.1, 0.45),
                C64::new(-0.2, 0.4),
                C64::new(0.8, -0.1),
            ],
        );
        let xs = vec![
            u,
            Mat::from_element(1, 1, C64::new(1.0, 0.3)),
            real(PI),
            real(0.3),
        ];
        let c = check_gradient(fig, &xs, &[false, false, true, true], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
    }

    #[test]
    fn periodic_binning_matches_direct_integration() {
        // P(x mod 2l in (-l/2, l/2)) for a lossy GKP |0>: Fourier series vs quadrature of p(y)
        let t = Tape::new();
        let g = gkp(&t, 0.0, 0.0, 0.4).unwrap();
        let eta = t.real(0.9);
        let g = loss(&t, &g, 0, eta).unwrap();
        let l = gkp_spacing();
        let mmax = 60i64;
        let freqs: Vec<Vec<i64>> = (-mmax..=mmax).map(|m| vec![m]).collect();
        let coeffs: Vec<C64> = (-mmax..=mmax)
            .map(|m| {
                if m == 0 {
                    C64::new(0.5, 0.0)
                } else {
                    C64::new((PI * m as f64 / 2.0).sin() / (PI * m as f64), 0.0)
                }
            })
            .collect();
        let p = t
            .scalar(periodic_expectation(&t, &g, &[(0, 0.0)], &[2.0 * l], &freqs, &coeffs).unwrap())
            .re;
        // direct: Simpson's rule on each bin of the homodyne density
        let red = GSum { n: 1, ..g };
        let tmp = tensor(&t, &red, &coherent(&t, &[ZERO]));
        let dens = |y: f64| -> f64 {
            let yv = t.var(Mat::from_element(1, 1, C64::new(y, 0.0)));
            let (_, pd) = homodyne(&t, &tmp, &[0], &[0.0], yv).unwrap();
            t.scalar(pd).re
        };
        let mut direct = 0.0;
        for jb in -4i64..=4 {
            let (a, b) = ((2 * jb) as f64 * l - l / 2.0, (2 * jb) as f64 * l + l / 2.0);
            let m = 200;
            let h = (b - a) / m as f64;
            let mut s = dens(a) + dens(b);
            for k in 1..m {
                s += if k % 2 == 1 { 4.0 } else { 2.0 } * dens(a + k as f64 * h);
            }
            direct += s * h / 3.0;
        }
        assert!((p - direct).abs() < 1e-9, "{p} {direct}");
    }
}
