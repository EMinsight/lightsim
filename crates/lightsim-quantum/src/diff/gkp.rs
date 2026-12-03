//! GKP decoding and the noise-to-Pauli model, differentiable.
//!
//! Square GKP code, hbar = 2: logical `|0>` has `x`-peaks at even multiples of
//! `l = sqrt(pi hbar)`, `|1>` at odd ones; `|+>` has `p`-peaks at even multiples,
//! `|->` at odd ones. Ideal decoding rounds a homodyne outcome `u` to the
//! nearest multiple of `l`; its parity is the logical bit.
//!
//! **Parity functions.** Every decoder used here (readout in the X, Y or Z
//! basis, Steane and Knill error correction, checks of two-qubit gates) outputs
//! a bit that is the parity of `sum_j round(u_j / l_j)` for linear forms
//! `u_j = c_j . xi` of the output quadratures. Its sign is
//! `prod_j g(u_j / l_j)` with the square wave `g(s) = (-1)^round(s)`,
//! `g(s) = sum_{m odd} b_m exp(i pi m s)`, `b_m = 2 sin(pi m / 2) / (pi m)`.
//! So the probability that the decoder returns its ideal bit is
//! `(1 + sigma E[prod_j g(u_j / l_j)]) / 2`, `sigma = +-1` the ideal sign, and
//! `E[prod g] = sum_m prod_j b_{m_j} E[exp(i pi sum_j m_j u_j / l_j)]`: the
//! characteristic function at `k_m = pi sum_j m_j c_j / l_j`.
//!
//! * For a state given as a linear combination of Gaussians ([`super::lcg`],
//!   finite-energy GKP states through any Gaussian channel) the
//!   characteristic function is a sum over terms: [`parity_lcg`] is exact (up
//!   to the truncation of the series, controlled to 1e-15 by the width of the
//!   narrowest term along the forms).
//! * The **model** replaces each finite-energy GKP input by an ideal GKP state
//!   plus Gaussian displacement noise, and the realised channel `(X, Y)` by
//!   the ideal Gaussian unitary `X0` plus Gaussian noise: the noise on the
//!   forms is then Gaussian with covariance `Sigma_u` ([`model_noise`]) and
//!   `E[prod g] = sum_m prod_j b_{m_j} exp(-k_m^T Sigma_u k_m / 2)`
//!   ([`parity_gaussian`]): exact for that noise model, correlated forms
//!   included. In one dimension it is the familiar
//!   `p = 2 sum_{k >= 0} [Phi((4k+3) l / 2 sigma) - Phi((4k+1) l / 2 sigma)]`
//!   ([`pauli_error_1d`]).

use super::lcg::{GSum, gkp_spacing};
use super::{Tape, Var};
use crate::{C64, Error, Mat, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

const ZERO: C64 = C64::new(0.0, 0.0);

/// Fourier coefficient `b_m` of the square wave `(-1)^round(s)`.
pub fn square_wave_coeff(m: i64) -> f64 {
    if m % 2 == 0 {
        0.0
    } else {
        2.0 * (PI * m as f64 / 2.0).sin() / (PI * m as f64)
    }
}

/// Frequencies (odd integers per form) and products of coefficients for `d`
/// forms with `|m_j| <= mmax[j]`.
pub fn parity_series(mmax: &[i64]) -> (Vec<Vec<i64>>, Vec<f64>) {
    let mut freqs: Vec<Vec<i64>> = vec![vec![]];
    let mut coeffs = vec![1.0];
    for &mm in mmax {
        let odd: Vec<i64> = (-mm..=mm).filter(|m| m % 2 != 0).collect();
        let mut nf = vec![];
        let mut nc = vec![];
        for (f, c) in freqs.iter().zip(&coeffs) {
            for &m in &odd {
                let mut g = f.clone();
                g.push(m);
                nf.push(g);
                nc.push(c * square_wave_coeff(m));
            }
        }
        freqs = nf;
        coeffs = nc;
    }
    (freqs, coeffs)
}

/// Truncation of the series for a form whose narrowest noise or peak width
/// (standard deviation along `u / l`) is `s`: terms `exp(-(pi m s)^2 / 2)`
/// below `1e-16`.
pub fn mmax_for(s: f64) -> i64 {
    let m = (2.0 * 37.0f64).sqrt() / (PI * s.max(1e-6));
    (m.ceil() as i64).max(1) | 1
}

/// Wave vectors `k_m = pi sum_j m_j c_j / l_j` (`F x dim`).
fn wave_vectors(forms: &Mat, spacings: &[f64], freqs: &[Vec<i64>]) -> Mat {
    let dim = forms.ncols();
    Mat::from_fn(freqs.len(), dim, |f, c| {
        let mut s = ZERO;
        for (j, m) in freqs[f].iter().enumerate() {
            s += forms[(j, c)] * (PI * *m as f64 / spacings[j]);
        }
        s
    })
}

/// Forms narrower than this (standard deviation of `u_j / l_j`) never round
/// to the wrong lattice point to double precision (`P(|u_j| > l_j / 2) =
/// erfc(10 / sqrt 2) = 1.5e-23`), so [`parity_gaussian`] takes `g(u_j / l_j) = 1`
/// for them; the series for the others stays short (at most 55 terms per form).
const NARROW_FORM: f64 = 0.05;

/// Largest number of frequencies a parity series may have (`2^24`): beyond it
/// the truncation came from a degenerate width.
const MAX_FREQUENCIES: usize = 1 << 24;

/// Number of frequencies of the series truncated at `mm` (the odd integers in
/// `-m..=m` per form), or an error past [`MAX_FREQUENCIES`].
fn series_size(mm: &[i64], what: &str) -> Result<usize> {
    let mut n = 1usize;
    for &m in mm {
        let odd = (2 * (m.max(0) as usize).div_ceil(2)).max(1);
        n = n.saturating_mul(odd);
    }
    if n > MAX_FREQUENCIES {
        return Err(Error::Invalid(format!(
            "{what}: the series would need {n} frequencies (truncation {mm:?}); \
             the noise width is degenerate"
        )));
    }
    Ok(n)
}

/// `E[prod_j g(u_j / l_j)]` for Gaussian noise of covariance `sigma_u`
/// (`d x d` real node) on the forms (the noise model; exact for ideal GKP
/// states with Gaussian displacement noise). `mmax`: series truncation per form
/// (`None`: chosen from the diagonal of `sigma_u`; forms narrower than
/// [`NARROW_FORM`] contribute `g = 1`, exact to double precision).
///
/// Errors on a covariance that is not finite or has a negative variance (a
/// degenerate channel upstream, such as an infinite feed-forward gain), and
/// on a truncation past [`MAX_FREQUENCIES`].
pub fn parity_gaussian(
    t: &Tape,
    sigma_u: Var,
    spacings: &[f64],
    mmax: Option<&[i64]>,
) -> Result<Var> {
    let d = spacings.len();
    if t.shape(sigma_u) != (d, d) {
        return Err(Error::Invalid(
            "parity_gaussian: sigma must be d x d".into(),
        ));
    }
    let sv = t.value(sigma_u);
    if sv.iter().any(|z| !z.re.is_finite()) {
        return Err(Error::Invalid(
            "parity_gaussian: the noise covariance is not finite (a degenerate \
             channel upstream, such as an infinite feed-forward gain)"
                .into(),
        ));
    }
    let scale = (0..d).map(|j| sv[(j, j)].re.abs()).fold(1.0, f64::max);
    if (0..d).any(|j| sv[(j, j)].re < -1e-12 * scale) {
        return Err(Error::Invalid(
            "parity_gaussian: the noise covariance has a negative variance".into(),
        ));
    }
    let (keep, mm): (Vec<usize>, Vec<i64>) = match mmax {
        Some(m) => ((0..d).collect(), m.to_vec()),
        None => (0..d)
            .filter_map(|j| {
                let s = sv[(j, j)].re.max(0.0).sqrt() / spacings[j];
                (s >= NARROW_FORM).then(|| (j, mmax_for(s)))
            })
            .unzip(),
    };
    if keep.is_empty() {
        // every form rounds correctly: E = 1 (no gradient)
        return Ok(t.re(t.var(Mat::from_element(1, 1, C64::new(1.0, 0.0)))));
    }
    series_size(&mm, "parity_gaussian")?;
    let (sigma_k, spacings_k): (Var, Vec<f64>) = if keep.len() == d {
        (sigma_u, spacings.to_vec())
    } else {
        (
            t.gather(sigma_u, &keep, &keep),
            keep.iter().map(|&j| spacings[j]).collect(),
        )
    };
    let (freqs, coeffs) = parity_series(&mm);
    let id = Mat::identity(keep.len(), keep.len());
    let ks = wave_vectors(&id, &spacings_k, &freqs); // F x d
    let kv = t.lmul_const(&ks, t.rmul_const(sigma_k, &ks.transpose()));
    let q = t.diag_of(kv);
    let e = t.exp(t.scale(q, C64::new(-0.5, 0.0)));
    let a = Mat::from_row_slice(
        1,
        coeffs.len(),
        &coeffs.iter().map(|&c| C64::new(c, 0.0)).collect::<Vec<_>>(),
    );
    Ok(t.re(t.lmul_const(&a, e)))
}

/// Logical error probability `p = (1 - E[g(e / l)]) / 2` of one quadrature
/// with Gaussian displacement noise of variance `s2` (closed form), and
/// `dp/ds2`.
pub fn pauli_error_1d(s2: f64) -> (f64, f64) {
    let l = gkp_spacing();
    let s = s2.sqrt();
    let (mut p, mut dp) = (0.0, 0.0);
    for k in 0..200 {
        let (a, b) = ((4 * k + 1) as f64 * l / 2.0, (4 * k + 3) as f64 * l / 2.0);
        let (za, zb) = (a / s, b / s);
        let term = 0.5 * (libm_erfc(za / 2f64.sqrt()) - libm_erfc(zb / 2f64.sqrt()));
        p += 2.0 * term;
        // d Phi(c/s)/d s2 = -phi(c/s) c / (2 s^3)
        let phi = |z: f64| (-z * z / 2.0).exp() / (2.0 * PI).sqrt();
        dp += 2.0 * (-(phi(zb) * b) + phi(za) * a) / (2.0 * s * s2);
        if za > 40.0 {
            break;
        }
    }
    (p, dp)
}

fn libm_erfc(x: f64) -> f64 {
    crate::detectors::erfc(x)
}

/// The model's noise covariance on the forms `C` (`d x 2n`): the inputs are
/// ideal GKP states plus Gaussian noise of covariance `sigma_in` (`2n x 2n`,
/// e.g. `delta^2 1` for finite-energy GKP inputs), the realised channel is
/// `xi -> X xi + w`, `w ~ N(0, Y)`, and the decoder expects the ideal unitary
/// `X0`; the coherent error `(X - X0) xi_lattice` is replaced by Gaussian
/// noise of covariance `E Sigma_env E^T`, `E = X - X0`, `Sigma_env` the
/// spread of the inputs' lattice points (`1/delta^2` per quadrature):
/// `Sigma_u = C (X Sigma_in X^T + Y + E Sigma_env E^T) C^T`.
pub fn model_noise(
    t: &Tape,
    forms: &Mat,
    x: Var,
    y: Var,
    x0: &Mat,
    sigma_in: Var,
    sigma_env: Var,
) -> Var {
    let xt = t.transpose(x);
    let e = t.add_const(x, &(-x0));
    let et = t.transpose(e);
    let inner = t.sum_of(&[
        t.mul(t.mul(x, sigma_in), xt),
        y,
        t.mul(t.mul(e, sigma_env), et),
    ]);
    t.lmul_const(forms, t.rmul_const(inner, &forms.transpose()))
}

/// Exact `E[prod_j g(u_j / l_j)]` of a linear combination of Gaussians,
/// `u_j = forms[j] . xi` (`forms`: `d x 2n` real), by streaming over terms and
/// frequencies (no `F x K` matrices); gradient with respect to the shared
/// covariance, the means and the weights.
///
/// Truncation (`mmax = None`): the shared covariance alone does not set the
/// width of the features along a form (the interference between peaks is
/// carried by the complex means), so the truncation starts from the width
/// `sqrt(c_j^T V c_j) / l_j` (at least 7 terms per form) and doubles until two
/// successive values agree to `1e-13`.
pub fn parity_lcg(
    t: &Tape,
    g: &GSum,
    forms: &Mat,
    spacings: &[f64],
    mmax: Option<&[i64]>,
) -> Result<Var> {
    let n2 = 2 * g.n;
    let d = spacings.len();
    if forms.shape() != (d, n2) {
        return Err(Error::Invalid("parity_lcg: forms must be d x 2n".into()));
    }
    let (v, means, logw) = (t.val(g.cov), t.val(g.means), t.val(g.logw));
    let mm: Vec<i64> = match mmax {
        Some(m) => m.to_vec(),
        None => {
            let mut mm: Vec<i64> = (0..d)
                .map(|j| {
                    let c = forms.row(j).transpose();
                    let s2 = (c.transpose() * &*v * &c)[(0, 0)].re;
                    mmax_for(s2.max(0.0).sqrt() / spacings[j]).max(7)
                })
                .collect();
            series_size(&mm, "parity_lcg")?;
            let mut prev = parity_stream(forms, spacings, &mm, &v, &means, &logw, false).0;
            loop {
                let next: Vec<i64> = mm.iter().map(|m| 2 * m + 1).collect();
                if series_size(&next, "parity_lcg").is_err() {
                    break;
                }
                let val = parity_stream(forms, spacings, &next, &v, &means, &logw, false).0;
                mm = next;
                if (val - prev).norm() < 1e-13 || mm.iter().any(|&m| m > 4000) {
                    break;
                }
                prev = val;
            }
            mm
        }
    };
    series_size(&mm, "parity_lcg")?;
    let (value, dv, dm, dl) = parity_stream(forms, spacings, &mm, &v, &means, &logw, true);
    let (dvc, dmc, dlc) = (dv.unwrap(), dm.unwrap(), dl.unwrap());
    let out = t.push_op(
        Mat::from_element(1, 1, value),
        &[g.cov, g.means, g.logw],
        move |gr| {
            let s = gr[(0, 0)];
            vec![&dvc * s, &dmc * s, &dlc * s]
        },
    );
    Ok(t.re(out))
}

type Stream = (C64, Option<Mat>, Option<Mat>, Option<Mat>);

/// The series of [`parity_lcg`] at truncation `mm`; with `grads`, the
/// conjugated derivatives with respect to the covariance, means and log-weights.
fn parity_stream(
    forms: &Mat,
    spacings: &[f64],
    mm: &[i64],
    v: &Mat,
    means: &Mat,
    logw: &Mat,
    grads: bool,
) -> Stream {
    let n2 = forms.ncols();
    let (freqs, coeffs) = parity_series(mm);
    let ks = wave_vectors(forms, spacings, &freqs);
    let nf = freqs.len();
    let kr: Vec<Vec<f64>> = (0..nf)
        .map(|f| (0..n2).map(|c| ks[(f, c)].re).collect())
        .collect();
    let q: Vec<f64> = (0..nf)
        .map(|f| {
            let mut s = 0.0;
            for a in 0..n2 {
                for b in 0..n2 {
                    s += kr[f][a] * v[(a, b)].re * kr[f][b];
                }
            }
            s
        })
        .collect();
    // exp(i k_f . mu) is separable: k_f = sum_j m_j w_j with w_j = pi c_j / l_j,
    // so it is prod_j z_j^(m_j) with z_j = exp(i w_j . mu). Per Gaussian that is
    // two complex exps per form and one product per frequency, instead of one
    // complex exp per frequency. Terms whose powers could overflow or
    // underflow fall back to the direct exponential.
    let d = mm.len();
    let odd: Vec<Vec<i64>> = mm
        .iter()
        .map(|&m| (-m..=m).filter(|x| x % 2 != 0).collect())
        .collect();
    let wv: Vec<Vec<f64>> = (0..d)
        .map(|j| {
            (0..n2)
                .map(|c| forms[(j, c)].re * PI / spacings[j])
                .collect()
        })
        .collect();
    let damp: Vec<f64> = q.iter().map(|&x| (-0.5 * x).exp()).collect();
    let k = logw.nrows();
    let chunk = (k / (rayon::current_num_threads() * 4)).max(64);
    let parts: Vec<(Vec<C64>, Vec<C64>, Vec<C64>)> = (0..k)
        .into_par_iter()
        .step_by(chunk)
        .map(|start| {
            let end = (start + chunk).min(k);
            let mut a_k = if grads {
                vec![ZERO; end - start]
            } else {
                vec![]
            };
            let mut b_k = if grads {
                vec![ZERO; (end - start) * n2]
            } else {
                vec![]
            };
            let mut s_f = vec![ZERO; nf];
            let mut cis = vec![ZERO; nf];
            for kk in start..end {
                let lw = logw[(kk, 0)];
                let u: Vec<C64> = wv
                    .iter()
                    .map(|w| (0..n2).map(|c| means[(c, kk)] * w[c]).sum())
                    .collect();
                // |exp(i k_f . mu)| <= exp(s_im) for every frequency.
                let s_im: f64 = u.iter().zip(mm).map(|(x, &m)| x.im.abs() * m as f64).sum();
                if lw.re + s_im < -750.0 {
                    continue; // every exp underflows to zero
                }
                let separable = lw.re > -700.0 && lw.re + s_im < 700.0 && s_im < 700.0;
                if separable {
                    // cis[f] = prod_j z_j^(m_j), the last form varying fastest
                    // as in `parity_series`.
                    let mut len = 1;
                    cis[0] = lw.exp();
                    for j in 0..d {
                        let i = C64::new(0.0, 1.0);
                        let step = (i * u[j] * 2.0).exp();
                        let o = odd[j].len();
                        for a in (0..len).rev() {
                            let mut z = cis[a] * (i * u[j] * odd[j][0] as f64).exp();
                            for b in 0..o {
                                cis[a * o + b] = z;
                                z *= step;
                            }
                        }
                        len *= o;
                    }
                }
                for f in 0..nf {
                    let e = if separable {
                        cis[f] * damp[f]
                    } else {
                        let mut ph = ZERO;
                        for c in 0..n2 {
                            ph += means[(c, kk)] * kr[f][c];
                        }
                        (lw + C64::new(0.0, 1.0) * ph - 0.5 * q[f]).exp()
                    };
                    s_f[f] += e;
                    if grads {
                        let ae = e * coeffs[f];
                        a_k[kk - start] += ae;
                        for c in 0..n2 {
                            b_k[(kk - start) * n2 + c] += ae * C64::new(0.0, kr[f][c]);
                        }
                    }
                }
            }
            (a_k, b_k, s_f)
        })
        .collect();
    let mut a_all = Vec::with_capacity(if grads { k } else { 0 });
    let mut b_all = Vec::with_capacity(if grads { k * n2 } else { 0 });
    let mut s_f = vec![ZERO; nf];
    for (a, b, s) in parts {
        a_all.extend(a);
        b_all.extend(b);
        for f in 0..nf {
            s_f[f] += s[f];
        }
    }
    let value: C64 = (0..nf).map(|f| s_f[f] * coeffs[f]).sum();
    if !grads {
        return (value, None, None, None);
    }
    let mut dv = Mat::zeros(n2, n2);
    for f in 0..nf {
        let w = s_f[f] * (-0.5 * coeffs[f]);
        for a in 0..n2 {
            for b in 0..n2 {
                dv[(a, b)] += w * (kr[f][a] * kr[f][b]);
            }
        }
    }
    let dvc = dv.map(|z| z.conj());
    let dm = Mat::from_fn(n2, k, |c, kk| b_all[kk * n2 + c].conj());
    let dl = Mat::from_fn(k, 1, |kk, _| a_all[kk].conj());
    (value, Some(dvc), Some(dm), Some(dl))
}

/// Probability that ideal binned readout of `mode` in basis `basis` (`'z'`:
/// `x` quadrature, `'x'`: `p`, `'y'`: `x - p`) returns `+1` (bit 0), for a
/// linear combination of Gaussians; `scale` divides the outcome first (e.g.
/// `sqrt(eta)` to undo a known loss).
pub fn readout_plus(t: &Tape, g: &GSum, mode: usize, basis: char, scale: f64) -> Result<Var> {
    let n = g.n;
    let mut c = Mat::zeros(1, 2 * n);
    match basis {
        'z' => c[(0, mode)] = C64::new(1.0 / scale, 0.0),
        'x' => c[(0, mode + n)] = C64::new(1.0 / scale, 0.0),
        'y' => {
            c[(0, mode)] = C64::new(1.0 / scale, 0.0);
            c[(0, mode + n)] = C64::new(-1.0 / scale, 0.0);
        }
        _ => {
            return Err(Error::Invalid(
                "readout_plus: basis must be x, y or z".into(),
            ));
        }
    }
    let e = parity_lcg(t, g, &c, &[gkp_spacing()], None)?;
    let half = Mat::from_element(1, 1, C64::new(0.5, 0.0));
    Ok(t.add_const(t.scale(e, C64::new(0.5, 0.0)), &half))
}

#[cfg(test)]
mod tests {
    use super::super::check_gradient;
    use super::super::gaussian::GState;
    use super::super::lcg::{self, coherent, gkp, tensor};
    use super::*;
    use crate::linalg::Rng;

    fn r(x: f64) -> C64 {
        C64::new(x, 0.0)
    }

    #[test]
    fn closed_form_and_series_agree_with_monte_carlo() {
        let mut rng = Rng::new(7);
        for &s2 in &[0.1, 0.3, 0.8] {
            let (p, dp) = pauli_error_1d(s2);
            let t = Tape::new();
            let sv = t.var(Mat::from_element(1, 1, r(s2)));
            let e = parity_gaussian(&t, sv, &[gkp_spacing()], None).unwrap();
            let ps = 0.5 * (1.0 - t.scalar(e).re);
            assert!((p - ps).abs() < 1e-12, "{p} {ps}"); // erf series round-off ~1e-14
            let g = t.grad(e).real(sv);
            assert!((dp + 0.5 * g).abs() < 1e-12, "{dp} {}", -0.5 * g);
            // Monte Carlo of rounding
            let nsamp = 400_000;
            let l = gkp_spacing();
            let mut err = 0usize;
            for _ in 0..nsamp {
                let u = rng.normal() * s2.sqrt();
                if ((u / l).round() as i64).rem_euclid(2) == 1 {
                    err += 1;
                }
            }
            let mc = err as f64 / nsamp as f64;
            assert!(
                (mc - p).abs() < 5.0 * (p * (1.0 - p) / nsamp as f64).sqrt() + 1e-6,
                "{mc} {p}"
            );
        }
    }

    #[test]
    fn narrow_and_degenerate_widths() {
        let l = gkp_spacing();
        // across the narrow-form cut the value is continuous and matches the closed form
        let cut2 = (NARROW_FORM * l).powi(2);
        for &s2 in &[0.0, 1e-30, 1e-6, cut2 * 0.999, cut2 * 1.001, 0.02] {
            let t = Tape::new();
            let sv = t.var(Mat::from_element(1, 1, r(s2)));
            let e = t.scalar(parity_gaussian(&t, sv, &[l], None).unwrap()).re;
            let p = if s2 > 0.0 { pauli_error_1d(s2).0 } else { 0.0 };
            assert!((0.5 * (1.0 - e) - p).abs() < 1e-15, "{s2} {e} {p}");
        }
        // one narrow form of two: E[g1 g2] = E[g2]
        let t = Tape::new();
        let sv = t.var(Mat::from_row_slice(
            2,
            2,
            &[r(1e-12), r(1e-9), r(1e-9), r(0.3)],
        ));
        let e12 = t.scalar(parity_gaussian(&t, sv, &[l, l], None).unwrap()).re;
        let t2 = Tape::new();
        let s1 = t2.var(Mat::from_element(1, 1, r(0.3)));
        let e2 = t2.scalar(parity_gaussian(&t2, s1, &[l], None).unwrap()).re;
        assert!((e12 - e2).abs() < 1e-15, "{e12} {e2}");
        // not finite, negative, or a truncation past the budget: errors, not aborts
        for bad in [f64::NAN, f64::INFINITY, -1e-3] {
            let t = Tape::new();
            let sv = t.var(Mat::from_element(1, 1, r(bad)));
            assert!(parity_gaussian(&t, sv, &[l], None).is_err(), "{bad}");
        }
        let t = Tape::new();
        let sv = t.var(Mat::from_element(2, 2, r(0.1)));
        assert!(parity_gaussian(&t, sv, &[l, l], Some(&[1 << 20, 1 << 20])).is_err());
    }

    #[test]
    fn correlated_series_matches_monte_carlo() {
        // E[g(u1) g(u2)] with correlated Gaussian noise
        let sig = Mat::from_row_slice(2, 2, &[r(0.5), r(0.2), r(0.2), r(0.35)]);
        let t = Tape::new();
        let sv = t.var(sig.clone());
        let l = gkp_spacing();
        let e = t.scalar(parity_gaussian(&t, sv, &[l, l], None).unwrap()).re;
        let mut rng = Rng::new(3);
        let (a, b, c) = (0.5f64, 0.2f64, 0.35f64);
        let l11 = a.sqrt();
        let l21 = b / l11;
        let l22 = (c - l21 * l21).sqrt();
        let nsamp = 400_000;
        let mut acc = 0.0;
        for _ in 0..nsamp {
            let (z1, z2) = (rng.normal(), rng.normal());
            let u1 = l11 * z1;
            let u2 = l21 * z1 + l22 * z2;
            let g1 = if ((u1 / l).round() as i64) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let g2 = if ((u2 / l).round() as i64) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            acc += g1 * g2;
        }
        let mc = acc / nsamp as f64;
        assert!((mc - e).abs() < 5.0 / (nsamp as f64).sqrt(), "{mc} {e}");
    }

    #[test]
    fn exact_readout_gradient_and_vacuum() {
        // vacuum: x readout P(+) known from the 1D series with variance 1
        let t = Tape::new();
        let vac = coherent(&t, &[ZERO]);
        let p = t.scalar(readout_plus(&t, &vac, 0, 'z', 1.0).unwrap()).re;
        assert!((p - (1.0 - pauli_error_1d(1.0).0)).abs() < 1e-14);
        // gradient through a lossy GKP readout
        let f = |t: &Tape, v: &[Var]| -> Result<Var> {
            let g = gkp(t, 0.3, 0.2, 0.5)?;
            let g = lcg::loss(t, &g, 0, v[0])?;
            let g = lcg::squeeze(t, &g, 0, v[1], v[2])?;
            readout_plus(t, &g, 0, 'z', 1.0)
        };
        let xs = vec![
            Mat::from_element(1, 1, r(0.85)),
            Mat::from_element(1, 1, r(0.1)),
            Mat::from_element(1, 1, r(0.4)),
        ];
        let c = check_gradient(f, &xs, &[true, true, true], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
        let _ = tensor(&t, &vac, &vac);
        let _ = GState::vacuum(&t, 1);
    }
}
