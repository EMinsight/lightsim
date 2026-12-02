//! Surface impedance of metals in the time domain.
//!
//! **Model.** A metal surface (the face of a [`super::Conductor`] body, or a
//! [`super::MetalSheet`]) carries the surface current `J_s` (the jump of the
//! tangential H across it) with the tangential field `E_t = Z(w) J_s`, where
//! (fields `exp(-i w t)`, `s = -i w`)
//!
//! ```text
//! thick metal:  Z(s) = sqrt(s mu0 / sigma)              (= R_s (1 - i), R_s = sqrt(w mu0 / (2 sigma)))
//! metal sheet:  Z(s) = Z_s(s) coth(gamma t),  gamma = sqrt(s mu0 sigma)
//! ```
//!
//! **Fit.** `Z` is fitted over the band `[f_lo, f_hi]` by an RL ladder (a
//! resistance in series with parallel R-L cells),
//!
//! ```text
//! Z(s) = R_0 + sum_k R_k s / (s + p_k),   R_0, R_k >= 0,
//! ```
//!
//! with fixed poles `p_k` spread logarithmically from `f_lo / 4` to `4 f_hi`
//! (four per decade) and the resistances from a non-negative least-squares
//! fit of the relative error. Non-negative resistances make the ladder
//! passive whatever the fit. The target is pre-warped for the bilinear map of
//! the time stepping (it is sampled at `w_d = (2 / dt) tan(w dt / 2)`), so
//! the discrete update has the target impedance at the true frequency.
//!
//! **Time stepping.** The admittance of the ladder, `Y(s) = 1 / Z(s)`, has
//! the partial fractions
//!
//! ```text
//! Y(s) = Y_inf + sum_j c_j / (s + q_j),    Y_inf = 1 / (R_0 + sum R_k),
//! ```
//!
//! with real poles `0 <= q_0 < p_1 < q_1 < ... < p_K` (the zeros of Z, one
//! between consecutive `p_k`, found by bisection) and residues
//! `c_j = 1 / Z'(-q_j) > 0`. The current is advanced with the trapezoidal
//! rule (the bilinear map, which keeps a passive Y passive) and enters
//! Ampere's law of the surface node exactly as the current of a zero-thickness
//! sheet does (`crate::sheet`):
//!
//! ```text
//! E^{n+1} (1 + k (h + chi_0)) = E_lin - k sum_j dP_j - k (h - chi_0) E^n,
//! dP_j = P_j^{n+1} - P_j^n,   P_j^{n+1} = (1 + l_j) P_j^n - l_j P_j^{n-1} + c2_j E^n,
//! ```
//!
//! with, writing `l_j = (1 - q_j dt / 2) / (1 + q_j dt / 2)` and
//! `m_j = (c_j dt / 2) / (1 + q_j dt / 2)`,
//!
//! ```text
//! h + chi_0 = dt / (2 eps0) (Y_inf + sum_j m_j),
//! h - chi_0 = dt / eps0 (Y_inf / 2 - sum_j m_j / (2 l_j)),
//! c2_j      = dt / eps0 * m_j (1 + l_j)^2 / (2 l_j).
//! ```
//!
//! This is the trapezoidal update of the ladder's current, rewritten in the
//! form of the sheet update (the per-pole terms are the partial fractions of
//! the discrete admittance); the sheet kernels of the CPU and GPU engines run
//! it unchanged. The admittance of a good conductor is large
//! (`|eta0 Y| ~ 1e4`), so the current must be implicit in `E^{n+1}`: an
//! explicit pole update of the same admittance would be unstable at any
//! practical time step. Here only the instantaneous part `Y_inf + sum m_j`
//! is implicit (the `h + chi_0` term) and the history enters through the
//! poles, which is the exact trapezoidal scheme.
//!
//! The factors `l_j` are rounded to multiples of 2^-23, so that `1 + l_j`
//! and `-l_j` are exact in single precision and the recursion keeps its root
//! at 1 exactly (see [`Ladder::sheet_row`]); `q_j` is recomputed from the
//! rounded `l_j`.
//!
//! Cost: `K` poles per surface node (about 6 to 8 for a band of one decade):
//! two words of state per pole and node, on the surface nodes only.

use crate::constants::{EPS0, MU0};
use anyhow::{Result, bail};
use num_complex::Complex64;

/// What the impedance describes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImpedanceModel {
    /// Surface of a metal much thicker than the skin depth.
    Thick { sigma: f64 },
    /// A metal layer of thickness `t` whose current flows on one side.
    Sheet { sigma: f64, thickness: f64 },
}

impl ImpedanceModel {
    /// Z(s) in ohms for complex frequency `s` (`s = -i w` on the real axis).
    pub fn z(&self, s: Complex64) -> Complex64 {
        match *self {
            ImpedanceModel::Thick { sigma } => (s * MU0 / sigma).sqrt(),
            ImpedanceModel::Sheet { sigma, thickness } => {
                let zs = (s * MU0 / sigma).sqrt();
                let g = (s * MU0 * sigma).sqrt() * thickness;
                // coth(g), stable for large |g|
                let e = (-2.0 * g).exp();
                zs * (1.0 + e) / (1.0 - e)
            }
        }
    }
    /// Z at real angular frequency w.
    pub fn z_omega(&self, w: f64) -> Complex64 {
        self.z(Complex64::new(0.0, -w))
    }
}

/// Surface resistance `R_s = sqrt(w mu0 / (2 sigma))` (ohms).
pub fn surface_resistance(sigma: f64, f: f64) -> f64 {
    (std::f64::consts::TAU * f * MU0 / (2.0 * sigma)).sqrt()
}

/// Skin depth `delta = sqrt(2 / (w mu0 sigma))` (m).
pub fn skin_depth(sigma: f64, f: f64) -> f64 {
    (2.0 / (std::f64::consts::TAU * f * MU0 * sigma)).sqrt()
}

/// An RL ladder `Z(s) = R_0 + sum_k R_k s / (s + p_k)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ladder {
    pub r0: f64,
    /// (R_k in ohms, p_k in rad/s).
    pub cells: Vec<(f64, f64)>,
    /// Largest relative error of the fit over the band (pre-warped samples).
    pub fit_error: f64,
}

impl Ladder {
    pub fn z(&self, s: Complex64) -> Complex64 {
        let mut z = Complex64::new(self.r0, 0.0);
        for &(r, p) in &self.cells {
            z += r * s / (s + p);
        }
        z
    }

    /// Fit `model` over `[f_lo, f_hi]` (Hz) for time step `dt`.
    pub fn fit(model: ImpedanceModel, f_lo: f64, f_hi: f64, dt: f64) -> Result<Ladder> {
        if !(f_lo > 0.0 && f_hi > f_lo) {
            bail!("impedance fit: the band must satisfy 0 < f_lo < f_hi (got {f_lo:e}, {f_hi:e})");
        }
        let tau = std::f64::consts::TAU;
        // poles: four per decade over [f_lo / 4, 4 f_hi], capped at a
        // third of the Nyquist rate of the time step
        let (plo, phi) = (tau * f_lo / 4.0, (tau * f_hi * 4.0).min(0.6 / dt));
        let dec = (phi / plo).log10().max(0.5);
        let k = ((4.0 * dec).ceil() as usize + 1).max(4);
        let poles: Vec<f64> = (0..k).map(|i| plo * (phi / plo).powf(i as f64 / (k - 1) as f64)).collect();
        // samples: 12 per decade over the band, pre-warped
        let ns = ((12.0 * (f_hi / f_lo).log10()).ceil() as usize).max(24);
        let mut rows: Vec<Vec<f64>> = vec![];
        let mut rhs: Vec<f64> = vec![];
        let mut samples = vec![];
        for i in 0..ns {
            let f = f_lo * (f_hi / f_lo).powf(i as f64 / (ns - 1) as f64);
            let w = tau * f;
            let wd = 2.0 / dt * (w * dt / 2.0).tan();
            let s = Complex64::new(0.0, -wd);
            let zt = model.z_omega(w);
            let wgt = 1.0 / zt.norm();
            let mut re = vec![wgt];
            let mut im = vec![0.0];
            for &p in &poles {
                let b = s / (s + p);
                re.push(b.re * wgt);
                im.push(b.im * wgt);
            }
            rows.push(re);
            rhs.push(zt.re * wgt);
            rows.push(im);
            rhs.push(zt.im * wgt);
            samples.push((s, zt));
        }
        let x = nnls(&rows, &rhs);
        let mut lad = Ladder { r0: x[0], cells: poles.iter().zip(x[1..].iter()).filter(|(_, r)| **r > 0.0).map(|(p, r)| (*r, *p)).collect(), fit_error: 0.0 };
        lad.fit_error = samples.iter().map(|(s, zt)| (lad.z(*s) - zt).norm() / zt.norm()).fold(0.0, f64::max);
        if lad.cells.is_empty() {
            bail!("impedance fit failed (no cell kept)");
        }
        Ok(lad)
    }

    /// Partial fractions of the admittance: `(Y_inf, [(c_j, q_j)])`.
    pub fn admittance_poles(&self) -> (f64, Vec<(f64, f64)>) {
        let a = self.r0 + self.cells.iter().map(|c| c.0).sum::<f64>();
        let mut ps: Vec<(f64, f64)> = self.cells.clone();
        ps.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        // Z(-x) for real x > 0
        let zr = |x: f64| self.r0 + ps.iter().map(|&(r, p)| r * (-x) / (p - x)).sum::<f64>();
        let dz = |q: f64| ps.iter().map(|&(r, p)| r * p / ((p - q) * (p - q))).sum::<f64>();
        let mut roots = vec![];
        // (0, p_1): Z(0) = R_0 > 0 down to -inf; R_0 = 0: root at 0
        let mut intervals: Vec<(f64, f64)> = vec![];
        if self.r0 > 0.0 {
            intervals.push((0.0, ps[0].1));
        } else {
            roots.push(0.0);
        }
        for w in ps.windows(2) {
            intervals.push((w[0].1, w[1].1));
        }
        for (lo, hi) in intervals {
            // Z(-x) goes from +inf (or R_0) at lo to -inf at hi: bisection
            let (mut a_, mut b_) = (lo + (hi - lo) * 1e-14, hi - (hi - lo) * 1e-14);
            for _ in 0..200 {
                let m = 0.5 * (a_ + b_);
                if zr(m) > 0.0 {
                    a_ = m;
                } else {
                    b_ = m;
                }
            }
            roots.push(0.5 * (a_ + b_));
        }
        let fr = roots.iter().map(|&q| (1.0 / dz(q), q)).collect();
        (1.0 / a, fr)
    }

    /// The rows of the sheet update for time step `dt` (see the module
    /// documentation): `(h, chi_0, [(c0, c1, c2)])`.
    pub fn sheet_row(&self, dt: f64) -> Result<(f64, f64, Vec<[f64; 3]>)> {
        // the grid of the pole factors l (see below): 2^23
        const L_GRID: f64 = 8388608.0;
        let (yinf, poles) = self.admittance_poles();
        let mut sum_m = 0.0;
        let mut sum_ml = 0.0;
        let mut coefs = vec![];
        for (c, q) in poles {
            // The recursion P^{n+1} = (1 + l) P^n - l P^{n-1} + ... has the
            // roots 1 and l. Stored in single precision, 1 + l and -l would
            // each be rounded and their sum could exceed 1 by half an ulp,
            // which moves the root at 1 to 1 + 6e-8 / (1 - l): a slow pole
            // (1 - l ~ 1e-3) then grows by ~3e-5 per step, out of the
            // rounding noise after ~1e6 steps. With l a multiple of 2^-23
            // both coefficients are exact in f32 and f64 and the root stays
            // at 1 exactly; the pole moves by a relative ~1e-5 at most and
            // the admittance stays passive (q > 0, residue c > 0).
            let l0 = (1.0 - q * dt / 2.0) / (1.0 + q * dt / 2.0);
            let l = (l0 * L_GRID).round() / L_GRID;
            let q = 2.0 / dt * (1.0 - l) / (1.0 + l);
            let m = (c * dt / 2.0) / (1.0 + q * dt / 2.0);
            if l < 0.05 {
                bail!("surface impedance: a pole of the admittance at {q:e} rad/s is too fast for the time step {dt:e} s");
            }
            sum_m += m;
            sum_ml += m / l;
            coefs.push([1.0 + l, -l, dt / EPS0 * m * (1.0 + l) * (1.0 + l) / (2.0 * l)]);
        }
        let hp = dt / (2.0 * EPS0) * (yinf + sum_m);
        let hm = dt / EPS0 * (yinf / 2.0 - sum_ml / 2.0);
        Ok((0.5 * (hp + hm), 0.5 * (hp - hm), coefs))
    }
}

/// The impedance the discrete sheet row realises at angular frequency `w`:
/// `Z = E^{n+1/2} / J^{n+1/2}` in steady state (for checks).
pub fn row_impedance(h: f64, chi0: f64, coefs: &[[f64; 3]], w: f64, dt: f64) -> Complex64 {
    let z = Complex64::new(0.0, -w * dt).exp(); // E^{n+1} = z E^n ... with z = exp(-i w dt)
    let zi = 1.0 / z;
    // (dt/eps0) J^{n+1/2} = (h + chi0) E^{n+1} + (h - chi0) E^n + sum dP_j,
    // dP_j = c2 / (1 - c0 z^-1 - c1 z^-2) (1 - z^-1) E^n
    let mut cur = (h + chi0) * z + (h - chi0);
    for c in coefs {
        cur += c[2] * (1.0 - zi) / (1.0 - c[0] * zi - c[1] * zi * zi);
    }
    let j = cur * EPS0 / dt;
    let e_half = (1.0 + z) / 2.0;
    e_half / j
}

/// Non-negative least squares `min |A x - b|, x >= 0` (Lawson-Hanson), for
/// the small dense systems of the impedance fit. `a` is given by rows.
pub fn nnls(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a[0].len();
    let m = a.len();
    let mut x = vec![0.0; n];
    let mut passive = vec![false; n];
    let grad = |x: &[f64]| -> Vec<f64> {
        let mut r = b.to_vec();
        for i in 0..m {
            for j in 0..n {
                r[i] -= a[i][j] * x[j];
            }
        }
        (0..n).map(|j| (0..m).map(|i| a[i][j] * r[i]).sum()).collect()
    };
    let ls = |set: &[usize]| -> Vec<f64> {
        // normal equations on the passive set, Cholesky with a tiny ridge
        let k = set.len();
        let mut g = vec![0.0; k * k];
        let mut rhs = vec![0.0; k];
        for (p, &jp) in set.iter().enumerate() {
            for (q, &jq) in set.iter().enumerate() {
                g[p * k + q] = (0..m).map(|i| a[i][jp] * a[i][jq]).sum();
            }
            rhs[p] = (0..m).map(|i| a[i][jp] * b[i]).sum();
        }
        let tr = (0..k).map(|p| g[p * k + p]).sum::<f64>() / k.max(1) as f64;
        for p in 0..k {
            g[p * k + p] += 1e-13 * tr;
        }
        cholesky_solve(&mut g, &mut rhs, k);
        rhs
    };
    for _ in 0..(3 * n + 10) {
        let w = grad(&x);
        let cand = (0..n).filter(|&j| !passive[j] && w[j] > 1e-12).max_by(|&p, &q| w[p].partial_cmp(&w[q]).unwrap());
        let Some(jmax) = cand else { break };
        passive[jmax] = true;
        loop {
            let set: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
            let z = ls(&set);
            if z.iter().all(|&v| v > 0.0) {
                for (p, &j) in set.iter().enumerate() {
                    x[j] = z[p];
                }
                break;
            }
            // step back to the boundary
            let mut alpha = 1.0f64;
            for (p, &j) in set.iter().enumerate() {
                if z[p] <= 0.0 {
                    alpha = alpha.min(x[j] / (x[j] - z[p]));
                }
            }
            for (p, &j) in set.iter().enumerate() {
                x[j] += alpha * (z[p] - x[j]);
                if x[j] <= 1e-15 * (1.0 + z[p].abs()) {
                    x[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }
    x
}

fn cholesky_solve(g: &mut [f64], b: &mut [f64], k: usize) {
    for j in 0..k {
        let mut d = g[j * k + j];
        for p in 0..j {
            d -= g[j * k + p] * g[j * k + p];
        }
        let d = d.max(1e-300).sqrt();
        g[j * k + j] = d;
        for i in j + 1..k {
            let mut s = g[i * k + j];
            for p in 0..j {
                s -= g[i * k + p] * g[j * k + p];
            }
            g[i * k + j] = s / d;
        }
    }
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= g[i * k + p] * b[p];
        }
        b[i] = s / g[i * k + i];
    }
    for i in (0..k).rev() {
        let mut s = b[i];
        for p in i + 1..k {
            s -= g[p * k + i] * b[p];
        }
        b[i] = s / g[i * k + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_and_discrete_row_reproduce_the_surface_impedance() {
        let dt = 1.0e-12;
        for model in [ImpedanceModel::Thick { sigma: 5.8e7 }, ImpedanceModel::Sheet { sigma: 5.8e7, thickness: 1e-6 }, ImpedanceModel::Sheet { sigma: 5.8e7, thickness: 35e-6 }] {
            let lad = Ladder::fit(model, 1e9, 20e9, dt).unwrap();
            assert!(lad.fit_error < 0.015, "{model:?}: fit error {}", lad.fit_error);
            let (h, chi0, coefs) = lad.sheet_row(dt).unwrap();
            for f in [1e9, 3e9, 10e9, 20e9] {
                let w = std::f64::consts::TAU * f;
                let zt = model.z_omega(w);
                let zd = row_impedance(h, chi0, &coefs, w, dt);
                assert!((zd - zt).norm() / zt.norm() < 0.015, "{model:?} at {f:e}: discrete {zd} vs {zt}");
            }
        }
    }

    #[test]
    fn nnls_simple() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let x = nnls(&a, &[1.0, -1.0, 0.0]);
        assert!(x[1] == 0.0 && (x[0] - 0.5).abs() < 1e-9, "{x:?}");
    }
}

#[cfg(test)]
mod row_rounding {
    use super::*;

    /// The pole recursion's root at 1 is exact in single precision: the
    /// coefficients 1 + l and -l are stored exactly and sum to 1.
    #[test]
    fn unit_root_exact_in_f32() {
        for (sigma, band, h) in [(5.8e7, (5e9, 15e9), 1e-3), (5.8e7, (1e9, 3e9), 2e-3), (3.5e7, (8e9, 12e9), 0.25e-3), (1e6, (5e9, 15e9), 1e-3)] {
            let dt = 0.99 * h / (crate::constants::C0 * 3f64.sqrt());
            let lad = Ladder::fit(ImpedanceModel::Thick { sigma }, band.0, band.1, dt).unwrap();
            let (_, _, rows) = lad.sheet_row(dt).unwrap();
            for r in rows {
                let (c0, c1) = (r[0] as f32, r[1] as f32);
                assert_eq!(c0 as f64, r[0], "1 + l not exact in f32");
                assert_eq!(c1 as f64, r[1], "-l not exact in f32");
                assert_eq!(c0 as f64 + c1 as f64, 1.0);
            }
        }
    }
}
