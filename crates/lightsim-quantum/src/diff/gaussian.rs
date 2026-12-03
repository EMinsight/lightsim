//! Differentiable Gaussian states.
//!
//! Same conventions as [`crate::gaussian`]: `hbar = 2` (vacuum covariance
//! = identity), quadratures `x = a + a^dagger`, `p = -i (a - a^dagger)`,
//! ordering `(x_1..x_M, p_1..p_M)`. A [`GState`] holds the covariance and the
//! means as tape nodes; every operation records itself on the [`Tape`], so
//! that the gradient of any figure of merit flows back to the transfer
//! matrices and the parameters.
//!
//! Channels take arbitrary complex transfer matrices: a lossy (contractive)
//! `k x k` matrix on a subset of modes ([`passive`]), or a rectangular
//! `M_out x M_in` matrix on the whole state ([`linear`]), with the vacuum (or
//! thermal) noise `1 - X X^T` that keeps the state physical. The matrix is
//! not checked for passivity inside the differentiable path (an optimiser may
//! step slightly outside it); use [`crate::linalg::singular_values`] to check.

use super::{Tape, Var};
use crate::{C64, Error, Mat, Result};

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);
const I: C64 = C64::new(0.0, 1.0);

/// A Gaussian state of `m` modes on a tape.
#[derive(Clone, Copy, Debug)]
pub struct GState {
    /// Number of modes.
    pub m: usize,
    /// `2m x 2m` covariance (`xxpp`, vacuum = identity).
    pub cov: Var,
    /// `2m x 1` means.
    pub means: Var,
}

impl GState {
    /// Vacuum on `m` modes.
    pub fn vacuum(t: &Tape, m: usize) -> GState {
        GState {
            m,
            cov: t.var(Mat::identity(2 * m, 2 * m)),
            means: t.var(Mat::zeros(2 * m, 1)),
        }
    }

    /// A state from covariance and means nodes (or constants).
    pub fn new(t: &Tape, cov: Var, means: Var) -> Result<GState> {
        let (r, c) = t.shape(cov);
        if r != c || r % 2 != 0 || t.shape(means) != (r, 1) {
            return Err(Error::Invalid(
                "covariance must be 2m x 2m and means 2m x 1".into(),
            ));
        }
        Ok(GState {
            m: r / 2,
            cov,
            means,
        })
    }

    /// From a non-differentiable [`crate::gaussian::Gaussian`].
    pub fn from_gaussian(t: &Tape, g: &crate::gaussian::Gaussian) -> GState {
        GState {
            m: g.m,
            cov: t.rmat(&g.cov),
            means: t.rvec(g.means.as_slice()),
        }
    }

    /// Current values as a [`crate::gaussian::Gaussian`].
    pub fn to_gaussian(&self, t: &Tape) -> crate::gaussian::Gaussian {
        let v = t.value(self.cov);
        let d = t.value(self.means);
        crate::gaussian::Gaussian {
            m: self.m,
            cov: v.map(|z| z.re),
            means: nalgebra::DVector::from_iterator(2 * self.m, d.iter().map(|z| z.re)),
        }
    }
}

/// Real `2r x 2c` matrix `[[Re(P), -Im(M)], [Im(P), Re(M)]]` of the
/// Bogoliubov map with `P = A + B`, `M = A - B` (for a passive map
/// `P = M = T`).
fn bogoliubov_real(t: &Tape, p: Var, mm: Var) -> Var {
    let (pv, mv) = (t.value(p), t.value(mm));
    let (r, c) = pv.shape();
    let mut x = Mat::zeros(2 * r, 2 * c);
    for i in 0..r {
        for j in 0..c {
            x[(i, j)] = C64::new(pv[(i, j)].re, 0.0);
            x[(i, j + c)] = C64::new(-mv[(i, j)].im, 0.0);
            x[(i + r, j)] = C64::new(pv[(i, j)].im, 0.0);
            x[(i + r, j + c)] = C64::new(mv[(i, j)].re, 0.0);
        }
    }
    t.push_op(x, &[p, mm], move |g| {
        let gp = Mat::from_fn(r, c, |i, j| C64::new(g[(i, j)].re, g[(i + r, j)].re));
        let gm = Mat::from_fn(r, c, |i, j| {
            C64::new(g[(i + r, j + c)].re, -g[(i, j + c)].re)
        });
        vec![gp, gm]
    })
}

/// Real quadrature matrix `[[Re T, -Im T], [Im T, Re T]]` of a complex
/// transfer matrix `T` (any shape).
pub fn realify(t: &Tape, tm: Var) -> Var {
    bogoliubov_real(t, tm, tm)
}

/// Symplectic matrix of `a -> A a + B a^dagger` (`A`, `B`: `k x k`).
pub fn symplectic(t: &Tape, a: Var, b: Var) -> Var {
    let p = t.add(a, b);
    let mm = t.sub(a, b);
    bogoliubov_real(t, p, mm)
}

/// Quadrature indices `(modes, modes + m)`.
pub(crate) fn quad_index(modes: &[usize], m: usize) -> Vec<usize> {
    modes
        .iter()
        .copied()
        .chain(modes.iter().map(|&i| i + m))
        .collect()
}

/// A `2k x 2k` matrix acting on `modes`, embedded in the `2m x 2m` identity.
pub fn embed_modes(t: &Tape, x: Var, modes: &[usize], m: usize) -> Result<Var> {
    let k = modes.len();
    if t.shape(x) != (2 * k, 2 * k) {
        return Err(Error::Invalid("embed_modes: matrix must be 2k x 2k".into()));
    }
    if modes.iter().any(|&i| i >= m) {
        return Err(Error::Invalid("embed_modes: mode out of range".into()));
    }
    let xv = t.value(x);
    let idx = quad_index(modes, m);
    let mut full = Mat::identity(2 * m, 2 * m);
    for &a in &idx {
        for &b in &idx {
            full[(a, b)] = ZERO;
        }
    }
    for (i, &a) in idx.iter().enumerate() {
        for (j, &b) in idx.iter().enumerate() {
            full[(a, b)] = xv[(i, j)];
        }
    }
    Ok(t.push_op(full, &[x], move |g| {
        vec![Mat::from_fn(2 * k, 2 * k, |i, j| g[(idx[i], idx[j])])]
    }))
}

/// Apply a full `2m x 2m` symplectic (or any real linear) matrix:
/// `V -> S V S^T`, `d -> S d`.
pub fn apply_symplectic(t: &Tape, s: &GState, sym: Var) -> GState {
    let sv = t.mul(t.mul(sym, s.cov), t.transpose(sym));
    GState {
        m: s.m,
        cov: sv,
        means: t.mul(sym, s.means),
    }
}

/// Apply the Bogoliubov map `(A, B)` on `modes`.
pub fn bogoliubov(t: &Tape, s: &GState, modes: &[usize], a: Var, b: Var) -> Result<GState> {
    let x = symplectic(t, a, b);
    let full = embed_modes(t, x, modes, s.m)?;
    Ok(apply_symplectic(t, s, full))
}

fn constant(t: &Tape, k: usize, f: impl Fn(usize, usize) -> C64) -> Var {
    t.var(Mat::from_fn(k, k, f))
}

/// Squeeze mode `i`: `a -> cosh(r) a - e^{i phi} sinh(r) a^dagger`
/// (`phi = 0` squeezes `x`). `r`, `phi`: real scalar nodes.
pub fn squeeze(t: &Tape, s: &GState, i: usize, r: Var, phi: Var) -> Result<GState> {
    let a = t.cosh(r);
    let e = t.exp(t.scale(phi, I));
    let b = t.neg(t.hadamard(e, t.sinh(r)));
    bogoliubov(t, s, &[i], a, b)
}

/// Two-mode squeeze `(i, j)`: `a_i -> cosh(r) a_i + e^{i phi} sinh(r) a_j^dagger`.
pub fn two_mode_squeeze(
    t: &Tape,
    s: &GState,
    i: usize,
    j: usize,
    r: Var,
    phi: Var,
) -> Result<GState> {
    let id = constant(t, 2, |a, b| if a == b { ONE } else { ZERO });
    let sw = constant(t, 2, |a, b| if a != b { ONE } else { ZERO });
    let a = t.smul(t.cosh(r), id);
    let e = t.hadamard(t.exp(t.scale(phi, I)), t.sinh(r));
    let b = t.smul(e, sw);
    bogoliubov(t, s, &[i, j], a, b)
}

/// Phase rotation `a_i -> e^{i theta} a_i`.
pub fn rotate(t: &Tape, s: &GState, i: usize, theta: Var) -> Result<GState> {
    let a = t.exp(t.scale(theta, I));
    interferometer(t, s, &[i], a)
}

/// Displace mode `i` by the complex scalar node `alpha` (`<a_i> += alpha`).
pub fn displace(t: &Tape, s: &GState, i: usize, alpha: Var) -> GState {
    let m = s.m;
    let dx = t.embed(t.scale(t.re(alpha), C64::new(2.0, 0.0)), i, 0, 2 * m, 1);
    let dp = t.embed(t.scale(t.im(alpha), C64::new(2.0, 0.0)), i + m, 0, 2 * m, 1);
    GState {
        m,
        cov: s.cov,
        means: t.sum_of(&[s.means, dx, dp]),
    }
}

/// Lossless interferometer `a_out = U a_in` on `modes` (`U` unitary; no
/// noise is added: use [`passive`] for a lossy matrix).
pub fn interferometer(t: &Tape, s: &GState, modes: &[usize], u: Var) -> Result<GState> {
    let x = realify(t, u);
    let full = embed_modes(t, x, modes, s.m)?;
    Ok(apply_symplectic(t, s, full))
}

/// Beam splitter `(i, j)` with transmission angle `theta` and phase `phi`:
/// `U = [[cos theta, -e^{-i phi} sin theta], [e^{i phi} sin theta, cos theta]]`.
pub fn beamsplitter(
    t: &Tape,
    s: &GState,
    i: usize,
    j: usize,
    theta: Var,
    phi: Var,
) -> Result<GState> {
    let (c, sn) = (t.cos(theta), t.sin(theta));
    let ep = t.exp(t.scale(phi, I));
    let em = t.exp(t.scale(phi, -I));
    let u01 = t.neg(t.hadamard(em, sn));
    let u10 = t.hadamard(ep, sn);
    let u = t.blocks(&[vec![c, u01], vec![u10, c]]);
    interferometer(t, s, &[i, j], u)
}

/// Lossy linear optics `a_out = T a_in` on `modes` (`T`: `k x k`
/// contractive complex matrix), with a thermal environment of mean photon
/// number `n_env` (0: vacuum): `V -> X V X^T + (2 n_env + 1)(1 - X X^T)`.
pub fn passive(t: &Tape, s: &GState, modes: &[usize], tm: Var, n_env: f64) -> Result<GState> {
    let k = modes.len();
    if t.shape(tm) != (k, k) {
        return Err(Error::Invalid(
            "passive: transfer matrix must be k x k for k modes".into(),
        ));
    }
    let x = embed_modes(t, realify(t, tm), modes, s.m)?;
    Ok(channel(t, s, x, n_env))
}

/// Lossy linear optics on the whole state with a rectangular
/// `M_out x M_in` matrix (`M_in = ` the state's modes): the output state
/// has `M_out` modes (e.g. the outputs of a device with more ports than
/// inputs).
pub fn linear(t: &Tape, s: &GState, tm: Var, n_env: f64) -> Result<GState> {
    let (r, c) = t.shape(tm);
    if c != s.m {
        return Err(Error::Invalid(format!(
            "linear: matrix has {c} columns for a state of {} modes",
            s.m
        )));
    }
    let x = realify(t, tm);
    let mut out = channel(t, s, x, n_env);
    out.m = r;
    Ok(out)
}

fn channel(t: &Tape, s: &GState, x: Var, n_env: f64) -> GState {
    let xt = t.transpose(x);
    let xvx = t.mul(t.mul(x, s.cov), xt);
    let xx = t.mul(x, xt);
    let n = t.shape(xx).0;
    let noise = t.scale(
        t.add_const(t.neg(xx), &Mat::identity(n, n)),
        C64::new(2.0 * n_env + 1.0, 0.0),
    );
    GState {
        m: n / 2,
        cov: t.add(xvx, noise),
        means: t.mul(x, s.means),
    }
}

/// Pure loss on mode `i` with power transmission `eta` (real scalar node).
pub fn loss(t: &Tape, s: &GState, i: usize, eta: Var) -> Result<GState> {
    let tm = t.sqrt(eta);
    passive(t, s, &[i], tm, 0.0)
}

/// Additive Gaussian noise `V -> V + Y` (`Y`: `2m x 2m` positive node).
pub fn add_noise(t: &Tape, s: &GState, y: Var) -> GState {
    GState {
        m: s.m,
        cov: t.add(s.cov, y),
        means: s.means,
    }
}

/// Reduced state of `modes` (partial trace over the others).
pub fn reduce(t: &Tape, s: &GState, modes: &[usize]) -> GState {
    let idx = quad_index(modes, s.m);
    GState {
        m: modes.len(),
        cov: t.gather(s.cov, &idx, &idx),
        means: t.gather(s.means, &idx, &[0]),
    }
}

fn others(m: usize, modes: &[usize]) -> Vec<usize> {
    (0..m).filter(|i| !modes.contains(i)).collect()
}

/// Homodyne measurement of `x cos(theta_k) + p sin(theta_k)` on `modes`
/// with outcomes `y` (`k x 1` real node). Returns the conditional state of
/// the other modes and the probability density of the outcomes.
pub fn homodyne(
    t: &Tape,
    s: &GState,
    modes: &[usize],
    angles: &[f64],
    y: Var,
) -> Result<(GState, Var)> {
    let k = modes.len();
    if angles.len() != k || t.shape(y) != (k, 1) {
        return Err(Error::Invalid(
            "homodyne: one angle and one outcome per mode".into(),
        ));
    }
    let mut st = *s;
    for (&i, &th) in modes.iter().zip(angles) {
        let a = t.complex(C64::from_polar(1.0, -th));
        st = interferometer(t, &st, &[i], a)?;
    }
    let rest = others(s.m, modes);
    let ia = quad_index(&rest, s.m);
    let ib: Vec<usize> = modes.to_vec();
    let va = t.gather(st.cov, &ia, &ia);
    let vab = t.gather(st.cov, &ia, &ib);
    let vb = t.gather(st.cov, &ib, &ib);
    let vbi = t.inverse(vb)?;
    let da = t.gather(st.means, &ia, &[0]);
    let db = t.gather(st.means, &ib, &[0]);
    let r = t.sub(y, db);
    let gain = t.mul(vab, vbi);
    let cov = t.sub(va, t.mul(gain, t.transpose(vab)));
    let means = t.add(da, t.mul(gain, r));
    // p(y) = exp(-r^T Vb^-1 r / 2) / sqrt((2 pi)^k det Vb)
    let q = t.mul(t.transpose(r), t.mul(vbi, r));
    let ld = t.logdet(vb)?;
    let e = t.add(
        t.scale(q, C64::new(-0.5, 0.0)),
        t.scale(ld, C64::new(-0.5, 0.0)),
    );
    let p = t.scale(
        t.exp(e),
        C64::new((2.0 * std::f64::consts::PI).powf(-(k as f64) / 2.0), 0.0),
    );
    Ok((
        GState {
            m: rest.len(),
            cov,
            means,
        },
        t.re(p),
    ))
}

/// Heterodyne measurement (projection on coherent states `|alpha_k>`) of
/// `modes`, outcomes `alpha` (`k x 1` complex node). Returns the
/// conditional state of the other modes and the probability density
/// `p(alpha) = <alpha|rho_B|alpha> / pi^k` (per `d^2 alpha`).
pub fn heterodyne(t: &Tape, s: &GState, modes: &[usize], alpha: Var) -> Result<(GState, Var)> {
    let k = modes.len();
    if t.shape(alpha) != (k, 1) {
        return Err(Error::Invalid("heterodyne: one outcome per mode".into()));
    }
    let rest = others(s.m, modes);
    let ia = quad_index(&rest, s.m);
    let ib = quad_index(modes, s.m);
    let va = t.gather(s.cov, &ia, &ia);
    let vab = t.gather(s.cov, &ia, &ib);
    let vb1 = t.add_const(t.gather(s.cov, &ib, &ib), &Mat::identity(2 * k, 2 * k));
    let vbi = t.inverse(vb1)?;
    let da = t.gather(s.means, &ia, &[0]);
    let db = t.gather(s.means, &ib, &[0]);
    let two = C64::new(2.0, 0.0);
    let rq = t.blocks(&[
        vec![t.scale(t.re(alpha), two)],
        vec![t.scale(t.im(alpha), two)],
    ]);
    let r = t.sub(rq, db);
    let gain = t.mul(vab, vbi);
    let cov = t.sub(va, t.mul(gain, t.transpose(vab)));
    let means = t.add(da, t.mul(gain, r));
    let q = t.mul(t.transpose(r), t.mul(vbi, r));
    let ld = t.logdet(vb1)?;
    let e = t.add(
        t.scale(q, C64::new(-0.5, 0.0)),
        t.scale(ld, C64::new(-0.5, 0.0)),
    );
    let p = t.scale(
        t.exp(e),
        C64::new((2.0 / std::f64::consts::PI).powi(k as i32), 0.0),
    );
    Ok((
        GState {
            m: rest.len(),
            cov,
            means,
        },
        t.re(p),
    ))
}

/// Purity `Tr(rho^2) = 1 / sqrt(det V)`.
pub fn purity(t: &Tape, s: &GState) -> Result<Var> {
    let ld = t.logdet(s.cov)?;
    Ok(t.re(t.exp(t.scale(ld, C64::new(-0.5, 0.0)))))
}

/// Overlap `Tr(rho_1 rho_2) = 2^m exp(-d^T (V1+V2)^-1 d / 2) / sqrt(det(V1+V2))`
/// (`d = d_1 - d_2`): the fidelity when either state is pure.
pub fn overlap(t: &Tape, a: &GState, b: &GState) -> Result<Var> {
    if a.m != b.m {
        return Err(Error::Invalid("overlap: different mode counts".into()));
    }
    let vs = t.add(a.cov, b.cov);
    let d = t.sub(a.means, b.means);
    let q = t.mul(t.transpose(d), t.mul(t.inverse(vs)?, d));
    let ld = t.logdet(vs)?;
    let e = t.add(
        t.scale(q, C64::new(-0.5, 0.0)),
        t.scale(ld, C64::new(-0.5, 0.0)),
    );
    Ok(t.re(t.scale(t.exp(e), C64::new(2f64.powi(a.m as i32), 0.0))))
}

/// Uhlmann fidelity `(Tr sqrt(sqrt(rho_1) rho_2 sqrt(rho_1)))^2`.
///
/// When either state is pure (purity within `1e-10` of 1) this is the
/// [`overlap`], and so is its gradient. That is the exact gradient when the
/// pure state is a fixed target; when the pure state is the one being
/// varied and the other is mixed, the fidelity is not differentiable in the
/// directions that make the varied state mixed, and the gradient returned
/// is that of `Tr(rho_1 rho_2)`. Otherwise it is Banchi, Braunstein and Pirandola's formula
/// (PRL 115, 260501 (2015)) with the matrix square root differentiated
/// through its Sylvester equation. The derivative of that formula is
/// singular when a symplectic eigenvalue of the auxiliary matrix is pure
/// while the states are not (e.g. one state is a product of a pure and a
/// mixed mode); such cases return an error rather than an inaccurate
/// gradient.
pub fn fidelity(t: &Tape, a: &GState, b: &GState) -> Result<Var> {
    if a.m != b.m {
        return Err(Error::Invalid("fidelity: different mode counts".into()));
    }
    let pa = t.scalar(purity(t, a)?).re;
    let pb = t.scalar(purity(t, b)?).re;
    if (pa - 1.0).abs() < 1e-10 || (pb - 1.0).abs() < 1e-10 {
        return overlap(t, a, b);
    }
    let m = a.m;
    let half = C64::new(0.5, 0.0);
    let om = Mat::from_fn(2 * m, 2 * m, |i, j| {
        if j == i + m {
            ONE
        } else if i == j + m {
            -ONE
        } else {
            ZERO
        }
    });
    // units where the vacuum covariance is 1/2
    let v1 = t.scale(a.cov, half);
    let v2 = t.scale(b.cov, half);
    let vs = t.add(v1, v2);
    let vsi = t.inverse(vs)?;
    let inner = t.add_const(
        t.mul(t.rmul_const(v2, &om), v1),
        &(&om * C64::new(0.25, 0.0)),
    );
    let vaux = t.lmul_const(&om.transpose(), t.mul(vsi, inner));
    let kx = t.rmul_const(vaux, &om);
    let ki = t.inverse(kx)?;
    let n = t.add_const(
        t.scale(t.mul(ki, ki), C64::new(0.25, 0.0)),
        &Mat::identity(2 * m, 2 * m),
    );
    let nv = t.value(n).map(|z| z.re);
    let ev = nv.complex_eigenvalues();
    let smallest = ev.iter().map(|z| z.norm()).fold(f64::INFINITY, f64::min);
    if smallest < 1e-8 {
        return Err(Error::Numerical(
            "fidelity: a symplectic eigenvalue is pure while the states are mixed; \
             the gradient of the general formula is singular there"
                .into(),
        ));
    }
    let sq = t.sqrtm(n)?;
    let w = t.scale(
        t.mul(t.add_const(sq, &Mat::identity(2 * m, 2 * m)), vaux),
        C64::new(2.0, 0.0),
    );
    let l_tot = t.re(t.logdet(w)?);
    let l_s = t.re(t.logdet(vs)?);
    // root fidelity = (F_tot / det Vs)^(1/4) exp(-d^T Vs^-1 d / 4), d in 1/2 units
    let d = t.scale(t.sub(b.means, a.means), C64::new(1.0 / 2f64.sqrt(), 0.0));
    let q = t.mul(t.transpose(d), t.mul(vsi, d));
    let log_root = t.sub(
        t.scale(t.sub(l_tot, l_s), C64::new(0.25, 0.0)),
        t.scale(t.re(q), C64::new(0.25, 0.0)),
    );
    Ok(t.exp(t.scale(log_root, C64::new(2.0, 0.0))))
}

/// Mean photon number of every mode (`m x 1`).
pub fn mean_photons(t: &Tape, s: &GState) -> Var {
    let m = s.m;
    let (v, d) = (t.value(s.cov), t.value(s.means));
    let n = Mat::from_fn(m, 1, |i, _| {
        (v[(i, i)] + v[(i + m, i + m)] + d[(i, 0)] * d[(i, 0)] + d[(i + m, 0)] * d[(i + m, 0)])
            * 0.25
            - 0.5
    });
    t.push_op(n, &[s.cov, s.means], move |g| {
        let mut gv = Mat::zeros(2 * m, 2 * m);
        let mut gd = Mat::zeros(2 * m, 1);
        for i in 0..m {
            gv[(i, i)] = g[(i, 0)] * 0.25;
            gv[(i + m, i + m)] = g[(i, 0)] * 0.25;
            gd[(i, 0)] = d[(i, 0)].conj() * 0.5 * g[(i, 0)];
            gd[(i + m, 0)] = d[(i + m, 0)].conj() * 0.5 * g[(i, 0)];
        }
        vec![gv, gd]
    })
}

/// Variance of `x cos(theta) + p sin(theta)` of mode `i` (vacuum: 1).
pub fn quadrature_variance(t: &Tape, s: &GState, i: usize, theta: f64) -> Var {
    let idx = [i, i + s.m];
    let block = t.gather(s.cov, &idx, &idx);
    let (c, sn) = (theta.cos(), theta.sin());
    let w = Mat::from_row_slice(
        2,
        2,
        &[
            C64::new(c * c, 0.0),
            C64::new(c * sn, 0.0),
            C64::new(c * sn, 0.0),
            C64::new(sn * sn, 0.0),
        ],
    );
    t.re(t.sum(t.hadamard_const(block, &w)))
}

/// Squeezing of a quadrature in dB relative to the vacuum:
/// `10 log10(variance)` (negative = squeezed).
pub fn squeezing_db(t: &Tape, s: &GState, i: usize, theta: f64) -> Var {
    let v = quadrature_variance(t, s, i, theta);
    t.scale(t.ln(v), C64::new(10.0 / std::f64::consts::LN_10, 0.0))
}

/// Quadrature-to-ladder map `R`: `(a, a^dagger) = R (x, p)`.
pub(crate) fn ladder(m: usize) -> Mat {
    Mat::from_fn(2 * m, 2 * m, |i, j| {
        let (bi, bj) = (i / m, j / m);
        if i % m != j % m {
            return ZERO;
        }
        match (bi, bj) {
            (0, 0) | (1, 0) => C64::new(0.5, 0.0),
            (0, 1) => C64::new(0.0, 0.5),
            _ => C64::new(0.0, -0.5),
        }
    })
}

/// Swap of the two halves of a `2m` vector.
pub(crate) fn half_swap(m: usize) -> Mat {
    Mat::from_fn(2 * m, 2 * m, |i, j| {
        if j == (i + m) % (2 * m) { ONE } else { ZERO }
    })
}

/// Bargmann triple of the density matrix: `rho(z) = c exp(z^T A z / 2 + b^T z)`
/// with `z = (z_ket, z_bra)` (`2m`), whose Taylor coefficients
/// `rho_{n,k} = d^n_ket d^k_bra rho / sqrt(n! k!)` at 0 are the Fock
/// matrix elements `<n|rho|k>`. `A`: `2m x 2m`, `b`: `2m x 1`, `c`: scalar.
///
/// From the normal-ordered form (Hamilton et al., PRL 119, 170501 (2017)):
/// `Q = R^* V R^T + 1/2` (`Q_jk = <a_j^dagger a_k> + delta_jk` in the top-left block), `A = X (1 - Q^-1)^*`, `b = beta^* - A beta` with
/// `beta = R d = (alpha, alpha^*)`, `c = exp(-beta^T Q^-1 beta^* / 2) / sqrt(det Q)`,
/// reordered from `(bra, ket)` to `(ket, bra)`.
pub fn bargmann_dm(t: &Tape, s: &GState) -> Result<(Var, Var, Var)> {
    let m = s.m;
    let r = ladder(m);
    let x = half_swap(m);
    let q = t.add_const(
        t.lmul_const(&r.map(|z| z.conj()), t.rmul_const(s.cov, &r.transpose())),
        &(Mat::identity(2 * m, 2 * m) * C64::new(0.5, 0.0)),
    );
    let qi = t.inverse(q)?;
    let one_minus = t.add_const(t.neg(qi), &Mat::identity(2 * m, 2 * m));
    let aw = t.lmul_const(&x, t.conj(one_minus));
    let beta = t.lmul_const(&r, s.means);
    let gamma = t.sub(t.conj(beta), t.mul(aw, beta));
    let e = t.mul(t.transpose(beta), t.mul(qi, t.conj(beta)));
    let ld = t.logdet(q)?;
    let c = t.exp(t.add(
        t.scale(e, C64::new(-0.5, 0.0)),
        t.scale(ld, C64::new(-0.5, 0.0)),
    ));
    // (bra, ket) -> (ket, bra)
    let a = t.rmul_const(t.lmul_const(&x, aw), &x);
    let b = t.lmul_const(&x, gamma);
    Ok((a, b, c))
}

/// Bargmann triple of the state vector of a pure state:
/// `psi(z) = c exp(z^T A z / 2 + b^T z)`, `psi_n = d^n psi / sqrt(n!)` at 0.
/// The global phase is fixed by taking `c = <0|psi>` real and positive.
/// Errors if the state is mixed (the ket-bra block of the density-matrix
/// triple is not zero).
pub fn bargmann_ket(t: &Tape, s: &GState) -> Result<(Var, Var, Var)> {
    let m = s.m;
    let (a, b, c) = bargmann_dm(t, s)?;
    let av = t.value(a);
    let scale = av.iter().map(|z| z.norm()).fold(1.0, f64::max);
    let off = (0..m)
        .flat_map(|i| (0..m).map(move |j| (i, j + m)))
        .map(|(i, j)| av[(i, j)].norm())
        .fold(0.0, f64::max);
    if off > 1e-7 * scale {
        return Err(Error::Invalid(format!(
            "the state is mixed (ket-bra coupling {off:.2e}); use a density matrix"
        )));
    }
    let ix: Vec<usize> = (0..m).collect();
    let ak = t.gather(a, &ix, &ix);
    let bk = t.gather(b, &ix, &[0]);
    let ck = t.sqrt(t.re(c));
    Ok((ak, bk, ck))
}

/// Probability of the photon-number pattern `n` (ideal number-resolving
/// detection of every mode) through the loop hafnian, with its gradient.
pub fn pnr_probability(t: &Tape, s: &GState, n: &[usize]) -> Result<Var> {
    let m = s.m;
    if n.len() != m {
        return Err(Error::Invalid("pattern length must equal the modes".into()));
    }
    let (a, b, c) = bargmann_dm(t, s)?;
    let idx: Vec<usize> = n
        .iter()
        .chain(n.iter())
        .enumerate()
        .flat_map(|(i, &k)| std::iter::repeat_n(i, k))
        .collect();
    let total = idx.len();
    let lh = if total == 0 {
        t.var(Mat::from_element(1, 1, ONE))
    } else {
        let sub = t.gather(a, &idx, &idx);
        let mask = Mat::from_fn(total, total, |i, j| if i == j { ZERO } else { ONE });
        let off = t.hadamard_const(sub, &mask);
        let dg = t.diag(t.gather(b, &idx, &[0]));
        super::fock::loop_hafnian(t, t.add(off, dg))
    };
    let nf = crate::linalg::occupation_factorial(n);
    Ok(t.scale(t.re(t.mul(c, lh)), C64::new(1.0 / nf, 0.0)))
}

#[cfg(test)]
mod tests {
    use super::super::check_gradient;
    use super::*;
    use crate::linalg::{Rng, haar_unitary};

    /// A lossy two-mode circuit with squeezing, displacement and noise.
    fn circuit(t: &Tape, v: &[Var]) -> Result<GState> {
        // v: [T (2x2), r (1x1 real), alpha (1x1)]
        let s = GState::vacuum(t, 3);
        let phi = t.real(0.3);
        let s = squeeze(t, &s, 0, v[1], phi)?;
        let r2 = t.real(0.4);
        let s = two_mode_squeeze(t, &s, 1, 2, r2, phi)?;
        let s = displace(t, &s, 1, v[2]);
        let s = passive(t, &s, &[0, 1], v[0], 0.0)?;
        let th = t.real(0.7);
        beamsplitter(t, &s, 1, 2, th, phi)
    }

    fn inputs() -> Vec<Mat> {
        let mut rng = Rng::new(11);
        let u = haar_unitary(2, &mut rng) * C64::new(0.9, 0.0);
        vec![
            u,
            Mat::from_element(1, 1, C64::new(0.5, 0.0)),
            Mat::from_element(1, 1, C64::new(0.3, -0.2)),
        ]
    }

    #[test]
    fn channel_matches_gaussian_module() {
        let t = Tape::new();
        let xs = inputs();
        let v: Vec<Var> = xs.iter().map(|x| t.var(x.clone())).collect();
        let s = circuit(&t, &v).unwrap().to_gaussian(&t);
        let mut g = crate::gaussian::Gaussian::vacuum(3);
        g.squeeze(0, 0.5, 0.3);
        g.two_mode_squeeze(1, 2, 0.4, 0.3);
        g.displace(1, C64::new(0.3, -0.2));
        g.passive(&[0, 1], &xs[0], 0.0).unwrap();
        let u = Mat::from_row_slice(
            2,
            2,
            &[
                C64::new(0.7f64.cos(), 0.0),
                -C64::from_polar(0.7f64.sin(), -0.3),
                C64::from_polar(0.7f64.sin(), 0.3),
                C64::new(0.7f64.cos(), 0.0),
            ],
        );
        g.passive(&[1, 2], &u, 0.0).unwrap();
        assert!((&s.cov - &g.cov).norm() < 1e-12);
        assert!((&s.means - &g.means).norm() < 1e-12);
    }

    #[test]
    fn gradients_of_state_figures() {
        let real = [false, true, false];
        type Fig = Box<dyn Fn(&Tape, &[Var]) -> Result<Var>>;
        let figs: Vec<Fig> = vec![
            Box::new(|t, v| purity(t, &circuit(t, v)?)),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                let n = mean_photons(t, &s);
                Ok(t.re(t.sum(t.hadamard(n, n))))
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                Ok(squeezing_db(t, &s, 0, 0.2))
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                let y = t.rvec(&[0.3, -0.5]);
                let (c, p) = homodyne(t, &s, &[0, 2], &[0.1, 1.2], y)?;
                let pc = purity(t, &c)?;
                Ok(t.mul(p, pc))
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                let al = t.var(Mat::from_element(1, 1, C64::new(0.2, 0.4)));
                let (c, p) = heterodyne(t, &s, &[1], al)?;
                let n = mean_photons(t, &c);
                Ok(t.mul(p, t.re(t.sum(n))))
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                let r = reduce(t, &s, &[0, 2]);
                let mut g = crate::gaussian::Gaussian::vacuum(2);
                g.squeeze(0, 0.4, 0.0).squeeze(1, 0.2, 1.0);
                let target = GState::from_gaussian(t, &g);
                overlap(t, &r, &target)
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                let r = reduce(t, &s, &[0, 1]);
                let mut g = crate::gaussian::Gaussian::thermal(&[0.3, 0.2]);
                g.squeeze(0, 0.3, 0.0);
                g.displace(1, C64::new(0.1, 0.0));
                let target = GState::from_gaussian(t, &g);
                fidelity(t, &r, &target)
            }),
            Box::new(|t, v| {
                let s = circuit(t, v)?;
                pnr_probability(t, &s, &[1, 2, 1])
            }),
        ];
        for (k, f) in figs.iter().enumerate() {
            let c = check_gradient(f, &inputs(), &real, 1e-6).unwrap();
            assert!(c.max_rel_error < 2e-7, "figure {k}: {c:?}");
        }
    }

    #[test]
    fn fidelity_matches_gaussian_module() {
        let t = Tape::new();
        let mut a = crate::gaussian::Gaussian::thermal(&[0.3, 0.1]);
        a.squeeze(0, 0.4, 0.2).displace(1, C64::new(0.2, 0.1));
        let mut b = crate::gaussian::Gaussian::thermal(&[0.2, 0.25]);
        b.two_mode_squeeze(0, 1, 0.3, 0.0);
        let f = fidelity(
            &t,
            &GState::from_gaussian(&t, &a),
            &GState::from_gaussian(&t, &b),
        )
        .unwrap();
        let want = a.fidelity(&b).unwrap();
        assert!(
            (t.scalar(f).re - want).abs() < 1e-10,
            "{} {}",
            t.scalar(f).re,
            want
        );
        // pure: overlap
        let mut c = crate::gaussian::Gaussian::vacuum(2);
        c.squeeze(0, 0.4, 0.2);
        let f = fidelity(
            &t,
            &GState::from_gaussian(&t, &a),
            &GState::from_gaussian(&t, &c),
        )
        .unwrap();
        assert!((t.scalar(f).re - a.fidelity(&c).unwrap()).abs() < 1e-10);
    }

    #[test]
    fn pnr_matches_gaussian_module() {
        let t = Tape::new();
        let xs = inputs();
        let v: Vec<Var> = xs.iter().map(|x| t.var(x.clone())).collect();
        let s = circuit(&t, &v).unwrap();
        let g = s.to_gaussian(&t);
        for n in [[0, 0, 0], [1, 0, 2], [2, 1, 1]] {
            let p = t.scalar(pnr_probability(&t, &s, &n).unwrap()).re;
            let want = g.pnr_probability(&n).unwrap();
            assert!((p - want).abs() < 1e-12, "{n:?}: {p} {want}");
        }
    }
}
