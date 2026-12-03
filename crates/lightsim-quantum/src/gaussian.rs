//! Gaussian states: covariance matrices and means.
//!
//! Conventions (those of The Walrus and Strawberry Fields): `hbar = 2`, so the
//! vacuum covariance is the identity; quadratures `x = a + a^dagger`,
//! `p = -i (a - a^dagger)`; ordering `(x_1..x_M, p_1..p_M)`.
//!
//! * Operations: displacement, single- and two-mode squeezing, phase
//!   rotation, passive linear optics with loss (any contractive transfer
//!   matrix, e.g. a lossy circuit at one frequency), thermal noise.
//! * Statistics: mean photon numbers and their covariance; photon-number
//!   probabilities through loop hafnians; threshold-detector probabilities
//!   through vacuum probabilities of marginals (equivalently torontonians),
//!   with detector efficiency and dark counts; Gaussian boson sampling
//!   distributions.
//! * Measurements: homodyne (any quadrature angle) and heterodyne, with the
//!   conditional state of the remaining modes.
//! * Squeezing spectra of microring squeezers below threshold.

use crate::hafnian::loop_hafnian;
use crate::linalg::{inverse, occupation_factorial};
use crate::{C64, Error, Mat, Result};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Real matrix.
pub type RMat = DMatrix<f64>;
/// Real vector.
pub type RVec = DVector<f64>;

/// A Gaussian state of `m` modes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gaussian {
    pub m: usize,
    /// `2m x 2m` covariance (`xxpp`, vacuum = identity).
    pub cov: RMat,
    /// `2m` means.
    pub means: RVec,
}

/// Loop-hafnian inputs of photon-number probabilities ([`Gaussian::pnr_inputs`]).
pub struct PnrInputs {
    /// `exp(-beta^T Q^-1 beta^* / 2) / sqrt(det Q)`
    pub prefactor: C64,
    /// Whether the state was found pure (two half-size matrices per pattern).
    pub pure: bool,
    pub items: Vec<PnrItem>,
}

/// One pattern: `p = Re(prefactor prod lhaf(mats)) / factorial`.
pub struct PnrItem {
    pub mats: Vec<Mat>,
    pub factorial: f64,
}

impl Gaussian {
    /// Vacuum on `m` modes.
    pub fn vacuum(m: usize) -> Gaussian {
        Gaussian {
            m,
            cov: RMat::identity(2 * m, 2 * m),
            means: RVec::zeros(2 * m),
        }
    }

    /// Thermal state with mean photon numbers `nbar`.
    pub fn thermal(nbar: &[f64]) -> Gaussian {
        let m = nbar.len();
        let mut g = Gaussian::vacuum(m);
        for (i, n) in nbar.iter().enumerate() {
            g.cov[(i, i)] = 2.0 * n + 1.0;
            g.cov[(i + m, i + m)] = 2.0 * n + 1.0;
        }
        g
    }

    /// Apply the symplectic map of `a -> A a + B a^dagger` on `modes`
    /// (A, B are k x k complex matrices).
    pub fn apply_bogoliubov(&mut self, modes: &[usize], a: &Mat, b: &Mat) {
        let k = modes.len();
        let m = self.m;
        let mut s = RMat::identity(2 * m, 2 * m);
        for (i, &mi) in modes.iter().enumerate() {
            for (j, &mj) in modes.iter().enumerate() {
                let (ap, am) = (a[(i, j)] + b[(i, j)], a[(i, j)] - b[(i, j)]);
                s[(mi, mj)] = ap.re;
                s[(mi, mj + m)] = -am.im;
                s[(mi + m, mj)] = ap.im;
                s[(mi + m, mj + m)] = am.re;
            }
        }
        let _ = k;
        self.cov = &s * &self.cov * s.transpose();
        self.means = &s * &self.means;
    }

    /// Displace mode `i` by `alpha`.
    pub fn displace(&mut self, i: usize, alpha: C64) -> &mut Self {
        self.means[i] += 2.0 * alpha.re;
        self.means[i + self.m] += 2.0 * alpha.im;
        self
    }

    /// Squeeze mode `i`: `S(z) = exp((z* a^2 - z a^dagger^2)/2)`, `z = r e^{i phi}`
    /// (`phi = 0` squeezes `x`).
    pub fn squeeze(&mut self, i: usize, r: f64, phi: f64) -> &mut Self {
        let a = Mat::from_element(1, 1, C64::new(r.cosh(), 0.0));
        let b = Mat::from_element(1, 1, -C64::from_polar(r.sinh(), phi));
        self.apply_bogoliubov(&[i], &a, &b);
        self
    }

    /// Two-mode squeeze modes `(i, j)`: `a_i -> cosh r a_i + e^{i phi} sinh r a_j^dagger`.
    pub fn two_mode_squeeze(&mut self, i: usize, j: usize, r: f64, phi: f64) -> &mut Self {
        let a = Mat::from_row_slice(
            2,
            2,
            &[
                C64::new(r.cosh(), 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(r.cosh(), 0.0),
            ],
        );
        let e = C64::from_polar(r.sinh(), phi);
        let b = Mat::from_row_slice(2, 2, &[C64::new(0.0, 0.0), e, e, C64::new(0.0, 0.0)]);
        self.apply_bogoliubov(&[i, j], &a, &b);
        self
    }

    /// Phase rotation `a_i -> e^{i theta} a_i`.
    pub fn rotate(&mut self, i: usize, theta: f64) -> &mut Self {
        let a = Mat::from_element(1, 1, C64::from_polar(1.0, theta));
        self.apply_bogoliubov(&[i], &a, &Mat::zeros(1, 1));
        self
    }

    /// Passive linear map `a_out = T a_in` on `modes` with `T` contractive
    /// (loss to a vacuum environment; thermal environment occupation
    /// `n_env` if non-zero).
    pub fn passive(&mut self, modes: &[usize], t: &Mat, n_env: f64) -> Result<&mut Self> {
        let k = modes.len();
        if t.nrows() != k || t.ncols() != k {
            return Err(Error::Invalid(
                "passive: T must be k x k for k modes".into(),
            ));
        }
        let sv = crate::linalg::singular_values(t);
        if sv.first().copied().unwrap_or(0.0) > 1.0 + 1e-9 {
            return Err(Error::Invalid("passive: transfer matrix has gain".into()));
        }
        let m = self.m;
        let mut x = RMat::identity(2 * m, 2 * m);
        for (i, &mi) in modes.iter().enumerate() {
            for &mj in modes {
                x[(mi, mj)] = 0.0;
                x[(mi + m, mj + m)] = 0.0;
                x[(mi, mj + m)] = 0.0;
                x[(mi + m, mj)] = 0.0;
            }
            for (j, &mj) in modes.iter().enumerate() {
                let z = t[(i, j)];
                x[(mi, mj)] = z.re;
                x[(mi, mj + m)] = -z.im;
                x[(mi + m, mj)] = z.im;
                x[(mi + m, mj + m)] = z.re;
            }
        }
        let id = RMat::identity(2 * m, 2 * m);
        let noise = (&id - &x * x.transpose()) * (2.0 * n_env + 1.0);
        self.cov = &x * &self.cov * x.transpose() + noise;
        self.means = &x * &self.means;
        Ok(self)
    }

    /// Pure loss (power transmission `eta`) on mode `i`.
    pub fn loss(&mut self, i: usize, eta: f64) -> &mut Self {
        let t = Mat::from_element(1, 1, C64::new(eta.clamp(0.0, 1.0).sqrt(), 0.0));
        self.passive(&[i], &t, 0.0).expect("loss");
        self
    }

    /// Reduced state of the listed modes.
    pub fn reduced(&self, modes: &[usize]) -> Gaussian {
        let m = self.m;
        let idx: Vec<usize> = modes
            .iter()
            .copied()
            .chain(modes.iter().map(|&i| i + m))
            .collect();
        let k = modes.len();
        Gaussian {
            m: k,
            cov: RMat::from_fn(2 * k, 2 * k, |a, b| self.cov[(idx[a], idx[b])]),
            means: RVec::from_fn(2 * k, |a, _| self.means[idx[a]]),
        }
    }

    /// Complex moments `N_jk = <da_j^dagger da_k>`, `M_jk = <da_j da_k>`
    /// (fluctuations) and the means `beta_j = <a_j>`.
    pub fn complex_moments(&self) -> (Mat, Mat, Vec<C64>) {
        let m = self.m;
        let s = &self.cov;
        let mut n = Mat::zeros(m, m);
        let mut mm = Mat::zeros(m, m);
        for j in 0..m {
            for k in 0..m {
                let xx = s[(j, k)];
                let pp = s[(j + m, k + m)];
                let xp = s[(j, k + m)];
                let px = s[(j + m, k)];
                n[(j, k)] = C64::new(xx + pp, xp - px) * 0.25
                    - if j == k {
                        C64::new(0.5, 0.0)
                    } else {
                        C64::new(0.0, 0.0)
                    };
                mm[(j, k)] = C64::new(xx - pp, xp + px) * 0.25;
            }
        }
        let beta = (0..m)
            .map(|j| C64::new(self.means[j], self.means[j + m]) * 0.5)
            .collect();
        (n, mm, beta)
    }

    /// Mean photon number of every mode.
    pub fn mean_photons(&self) -> Vec<f64> {
        let (n, _, b) = self.complex_moments();
        (0..self.m)
            .map(|j| n[(j, j)].re + b[j].norm_sqr())
            .collect()
    }

    /// Photon-number covariance matrix `Cov(n_j, n_k)`.
    pub fn photon_covariance(&self) -> RMat {
        let (n, mm, b) = self.complex_moments();
        let m = self.m;
        RMat::from_fn(m, m, |j, k| {
            let mut v = n[(j, k)].norm_sqr()
                + mm[(j, k)].norm_sqr()
                + 2.0
                    * (b[j].conj() * b[k].conj() * mm[(j, k)] + b[j] * b[k].conj() * n[(j, k)]).re;
            if j == k {
                v += n[(j, j)].re + b[j].norm_sqr();
            }
            v
        })
    }

    /// The matrices of the hafnian formulas: `Q = sigma_c + 1/2` (complex
    /// normal-ordered form), `A = X (1 - Q^-1)^*` and `beta = (alpha, alpha*)`,
    /// in the ordering `(a_1..a_M, a_1^dagger..a_M^dagger)`.
    pub fn q_a_beta(&self) -> Result<(Mat, Mat, Vec<C64>)> {
        let m = self.m;
        let (n, mm, beta) = self.complex_moments();
        let mut q = Mat::zeros(2 * m, 2 * m);
        for j in 0..m {
            for k in 0..m {
                q[(j, k)] = n[(j, k)];
                q[(j + m, k + m)] = n[(j, k)].conj();
                q[(j, k + m)] = mm[(j, k)].conj();
                q[(j + m, k)] = mm[(j, k)];
            }
        }
        for i in 0..2 * m {
            q[(i, i)] += C64::new(1.0, 0.0);
        }
        let qi = inverse(&q)?;
        let mut a = (Mat::identity(2 * m, 2 * m) - &qi).conjugate();
        // X swaps the a and a^dagger blocks (rows)
        let ax = Mat::from_fn(2 * m, 2 * m, |r, c| a[((r + m) % (2 * m), c)]);
        a = ax;
        let mut bvec: Vec<C64> = beta.clone();
        bvec.extend(beta.iter().map(|z| z.conj()));
        Ok((q, a, bvec))
    }

    /// Probability of the photon-number pattern `n` (ideal PNR detection of
    /// every mode): `p(n) = exp(-1/2 beta^T Q^-1 beta^*) / sqrt(det Q) *
    /// lhaf(A_n) / prod n!`, with `A_n` repeated by `n` and its diagonal set to
    /// `gamma = beta^* - A beta` (Hamilton et al., PRL 119, 170501 (2017);
    /// Quesada et al., PRA 100, 022341 (2019)).
    pub fn pnr_probability(&self, n: &[usize]) -> Result<f64> {
        Ok(self.pnr_probabilities(&[n.to_vec()])?[0])
    }

    /// [`Gaussian::pnr_probability`] of many patterns: the state's `Q`, `A`,
    /// `gamma` and prefactor are computed once and the patterns' loop
    /// hafnians in parallel.
    pub fn pnr_probabilities(&self, patterns: &[Vec<usize>]) -> Result<Vec<f64>> {
        use rayon::prelude::*;
        let inp = self.pnr_inputs(patterns)?;
        let one = |item: &PnrItem| -> f64 {
            let lh = item
                .mats
                .iter()
                .fold(C64::new(1.0, 0.0), |acc, a| acc * loop_hafnian(a));
            (inp.prefactor * lh).re / item.factorial
        };
        Ok(if inp.items.len() > 1 {
            inp.items
                .par_iter()
                .map(|it| crate::linalg::run_sequential(|| one(it)))
                .collect()
        } else {
            inp.items.iter().map(one).collect()
        })
    }

    /// The loop-hafnian matrices of photon-number patterns (for evaluating
    /// them elsewhere, e.g. in a GPU batch): `p(n) = Re(prefactor prod_k
    /// lhaf(mats_k)) / factorial`. A pure state has a block-diagonal `A = B +
    /// conj(B)` (round-off in the off-diagonal blocks), and the loop hafnian
    /// of a block-diagonal matrix is the product of those of its two blocks,
    /// each of half the size: 2^(N/2) terms instead of 2^N for N photons.
    pub fn pnr_inputs(&self, patterns: &[Vec<usize>]) -> Result<PnrInputs> {
        let m = self.m;
        if patterns.iter().any(|n| n.len() != m) {
            return Err(Error::Invalid(
                "pattern length must equal the number of modes".into(),
            ));
        }
        let (q, a, beta) = self.q_a_beta()?;
        let prefactor = self.prefactor(&q, &beta)?;
        let gamma: Vec<C64> = (0..2 * m)
            .map(|i| beta[i].conj() - (0..2 * m).map(|j| a[(i, j)] * beta[j]).sum::<C64>())
            .collect();
        let scale = a.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let off = (0..m)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .map(|(i, j)| a[(i, j + m)].norm().max(a[(i + m, j)].norm()))
            .fold(0.0, f64::max);
        let pure = off <= 1e-13 * scale.max(1e-300);
        // A with row/column `offset + i` repeated reps[i] times, diagonal gamma
        let sub = |reps: &[usize], offset: usize| -> Mat {
            let idx: Vec<usize> = reps
                .iter()
                .enumerate()
                .flat_map(|(i, &k)| std::iter::repeat_n(offset + i, k))
                .collect();
            let mut s = crate::linalg::submatrix(&a, &idx, &idx);
            for (r, &i) in idx.iter().enumerate() {
                s[(r, r)] = gamma[i];
            }
            s
        };
        let items = patterns
            .iter()
            .map(|n| PnrItem {
                mats: if pure {
                    vec![sub(n, 0), sub(n, m)]
                } else {
                    let rpt: Vec<usize> = n.iter().chain(n.iter()).copied().collect();
                    vec![sub(&rpt, 0)]
                },
                factorial: occupation_factorial(n),
            })
            .collect();
        Ok(PnrInputs {
            prefactor,
            pure,
            items,
        })
    }

    fn prefactor(&self, q: &Mat, beta: &[C64]) -> Result<C64> {
        let qi = inverse(q)?;
        // exp(-1/2 beta^T Q^-1 beta^*)
        let bv = nalgebra::DVector::from_column_slice(beta);
        let e = (bv.transpose() * &qi * bv.conjugate())[(0, 0)];
        Ok((-e * 0.5).exp() / crate::linalg::det(q).sqrt())
    }

    /// Probability that the listed modes all contain no photon.
    pub fn vacuum_probability(&self, modes: &[usize]) -> f64 {
        if modes.is_empty() {
            return 1.0;
        }
        let r = self.reduced(modes);
        let k = modes.len();
        let s = &r.cov + RMat::identity(2 * k, 2 * k);
        let det = s.determinant();
        let inv = s
            .clone()
            .try_inverse()
            .expect("sigma + 1 is positive definite");
        let e = (r.means.transpose() * inv * &r.means)[(0, 0)];
        2f64.powi(k as i32) / det.sqrt() * (-0.5 * e).exp()
    }

    /// Probability of a threshold-detector click pattern (`true` = click) on
    /// all modes, with per-mode dark-click probabilities `dark` (efficiency
    /// is applied to the state beforehand with [`Gaussian::loss`]):
    /// `P = sum_{Z subset clicked} (-1)^|Z| prod_{i in D u Z}(1 - d_i) P_vac(D u Z)`.
    pub fn threshold_probability(&self, clicks: &[bool], dark: Option<&[f64]>) -> f64 {
        let m = self.m;
        let dark_modes: Vec<usize> = (0..m).filter(|&i| !clicks[i]).collect();
        let clicked: Vec<usize> = (0..m).filter(|&i| clicks[i]).collect();
        let nd = |set: &[usize]| -> f64 {
            dark.map(|d| set.iter().map(|&i| 1.0 - d[i]).product())
                .unwrap_or(1.0)
        };
        let mut total = 0.0;
        for mask in 0u64..(1u64 << clicked.len()) {
            let mut set = dark_modes.clone();
            let mut sz = 0;
            for (b, &i) in clicked.iter().enumerate() {
                if (mask >> b) & 1 == 1 {
                    set.push(i);
                    sz += 1;
                }
            }
            let p = nd(&set) * self.vacuum_probability(&set);
            total += if sz % 2 == 0 { p } else { -p };
        }
        total
    }

    /// Every threshold click pattern with its probability (`2^M` patterns,
    /// computed in parallel from the `2^M` vacuum probabilities).
    pub fn threshold_distribution(&self, dark: Option<&[f64]>) -> Vec<(Vec<bool>, f64)> {
        let m = self.m;
        let nsub = 1usize << m;
        // vacuum probability of every subset (bit i = mode i included)
        let vac: Vec<f64> = (0..nsub)
            .into_par_iter()
            .map(|s| {
                let set: Vec<usize> = (0..m).filter(|&i| (s >> i) & 1 == 1).collect();
                let d: f64 = dark
                    .map(|d| set.iter().map(|&i| 1.0 - d[i]).product())
                    .unwrap_or(1.0);
                d * self.vacuum_probability(&set)
            })
            .collect();
        // Moebius inversion over supersets: P(clicks = C) = sum_{Z subset C} (-1)^|Z| vac(not C u Z)
        let full = nsub - 1;
        (0..nsub)
            .into_par_iter()
            .map(|c| {
                let dark_set = full & !c;
                let mut p = 0.0;
                let mut z = c;
                loop {
                    let s = dark_set | z;
                    let sign = if z.count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                    p += sign * vac[s];
                    if z == 0 {
                        break;
                    }
                    z = (z - 1) & c;
                }
                ((0..m).map(|i| (c >> i) & 1 == 1).collect(), p)
            })
            .collect()
    }

    /// Distribution of the number of threshold clicks.
    pub fn click_number_distribution(&self, dark: Option<&[f64]>) -> Vec<f64> {
        let mut out = vec![0.0; self.m + 1];
        for (c, p) in self.threshold_distribution(dark) {
            out[c.iter().filter(|&&x| x).count()] += p;
        }
        out
    }

    /// Homodyne measurement of quadrature `x cos(theta) + p sin(theta)` of
    /// mode `i`: mean and variance of the outcome (vacuum variance 1).
    pub fn homodyne_stats(&self, i: usize, theta: f64) -> (f64, f64) {
        let mut g = self.clone();
        g.rotate(i, -theta);
        (g.means[i], g.cov[(i, i)])
    }

    /// Conditional state of the other modes after a homodyne outcome `q` of
    /// quadrature angle `theta` on mode `i`; returns the state and the
    /// probability density of `q`.
    pub fn homodyne_condition(&self, i: usize, theta: f64, q: f64) -> (Gaussian, f64) {
        let mut g = self.clone();
        g.rotate(i, -theta);
        let m = g.m;
        let others: Vec<usize> = (0..m).filter(|&k| k != i).collect();
        let b = g.reduced(&others);
        let var = g.cov[(i, i)];
        let mean = g.means[i];
        let k = others.len();
        // covariance between the other quadratures and x_i
        let idx: Vec<usize> = others
            .iter()
            .copied()
            .chain(others.iter().map(|&o| o + m))
            .collect();
        let c = RVec::from_fn(2 * k, |a, _| g.cov[(idx[a], i)]);
        let cov = &b.cov - &c * c.transpose() / var;
        let means = &b.means + &c * ((q - mean) / var);
        let dens =
            (-(q - mean).powi(2) / (2.0 * var)).exp() / (2.0 * std::f64::consts::PI * var).sqrt();
        (Gaussian { m: k, cov, means }, dens)
    }

    /// Heterodyne outcome statistics of mode `i`: the outcome `alpha` has a
    /// Gaussian density with mean `<a_i>` and covariance `(sigma_i + 1)/4` in
    /// `(Re alpha, Im alpha)`; returns (mean, 2x2 covariance).
    pub fn heterodyne_stats(&self, i: usize) -> (C64, RMat) {
        let r = self.reduced(&[i]);
        let mean = C64::new(r.means[0], r.means[1]) * 0.5;
        let cov = (&r.cov + RMat::identity(2, 2)) * 0.25;
        (mean, cov)
    }

    /// Conditional state of the other modes after a heterodyne outcome
    /// `alpha` on mode `i`.
    pub fn heterodyne_condition(&self, i: usize, alpha: C64) -> Gaussian {
        let m = self.m;
        let others: Vec<usize> = (0..m).filter(|&k| k != i).collect();
        let k = others.len();
        let b = self.reduced(&others);
        let a = self.reduced(&[i]);
        let idx: Vec<usize> = others
            .iter()
            .copied()
            .chain(others.iter().map(|&o| o + m))
            .collect();
        let ia = [i, i + m];
        let c = RMat::from_fn(2 * k, 2, |r, s| self.cov[(idx[r], ia[s])]);
        let sa = &a.cov + RMat::identity(2, 2);
        let sai = sa.try_inverse().expect("sigma + 1 invertible");
        let r = RVec::from_vec(vec![2.0 * alpha.re, 2.0 * alpha.im]);
        let cov = &b.cov - &c * &sai * c.transpose();
        let means = &b.means + &c * &sai * (r - &a.means);
        Gaussian { m: k, cov, means }
    }

    /// Fidelity `(tr sqrt(sqrt(rho) sigma sqrt(rho)))^2` with another Gaussian
    /// state (Banchi, Braunstein, Pirandola, PRL 115, 260501 (2015), squared).
    pub fn fidelity(&self, other: &Gaussian) -> Result<f64> {
        let m = self.m;
        if other.m != m {
            return Err(Error::Invalid(
                "fidelity: states have different mode counts".into(),
            ));
        }
        // one pure state: the overlap Tr(rho sigma) (the general formula below
        // loses about 1e-8 there through a square root at zero)
        let pur = |g: &Gaussian| 1.0 / g.cov.determinant().sqrt();
        if (pur(self) - 1.0).abs() < 1e-10 || (pur(other) - 1.0).abs() < 1e-10 {
            let vs = &self.cov + &other.cov;
            let d = &self.means - &other.means;
            let vsi = vs
                .clone()
                .try_inverse()
                .ok_or_else(|| Error::Numerical("fidelity: singular V1 + V2".into()))?;
            let e = (d.transpose() * vsi * &d)[(0, 0)];
            return Ok(2f64.powi(m as i32) / vs.determinant().sqrt() * (-0.5 * e).exp());
        }
        // work in units where the vacuum covariance is 1/2
        let v1 = &self.cov * 0.5;
        let v2 = &other.cov * 0.5;
        let d = (&other.means - &self.means) / 2f64.sqrt();
        let mut om = RMat::zeros(2 * m, 2 * m);
        for i in 0..m {
            om[(i, i + m)] = 1.0;
            om[(i + m, i)] = -1.0;
        }
        let vs = &v1 + &v2;
        let vsi = vs
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Numerical("fidelity: singular V1 + V2".into()))?;
        let vaux = om.transpose() * &vsi * (&om / 4.0 + &v2 * &om * &v1);
        // det[2 (sqrt(1 + (Vaux Omega)^-2 / 4) + 1) Vaux] from the eigenvalues
        // of Vaux Omega (the square root is only needed through its determinant,
        // which stays well defined for pure states where the argument is singular)
        let x = &vaux * &om;
        let lam = x.complex_eigenvalues();
        let mut prod = C64::new(1.0, 0.0);
        for l in lam.iter() {
            let mu = C64::new(1.0, 0.0) / (*l * *l * 4.0);
            prod *= (C64::new(1.0, 0.0) + mu).sqrt() + 1.0;
        }
        let ftot4 = prod * 2f64.powi(2 * m as i32) * vaux.determinant() / vs.determinant();
        let f0 = ftot4.norm().powf(0.25);
        let e = (d.transpose() * vsi * &d)[(0, 0)];
        // Banchi et al. give the root fidelity; return its square
        let root = f0 * (-0.25 * e).exp();
        Ok(root * root)
    }
}

/// Quadrature noise spectrum of a microring squeezer below threshold,
/// relative to shot noise, at offset `omega_over_kappa = Omega / kappa`
/// from the resonance (`kappa` the amplitude decay rate, half the energy
/// decay rate): squeezed `1 - eta 4 eps / ((1 + eps)^2 + w^2)` and
/// anti-squeezed `1 + eta 4 eps / ((1 - eps)^2 + w^2)`, where `eps` is the
/// parametric gain over threshold gain (Collett and Gardiner, PRA 30, 1386
/// (1984)) and `eta` the escape efficiency times the detection efficiency.
/// For a chi(3) ring pumped on resonance (spontaneous four-wave mixing) the
/// gain grows with pump power, `eps = P / P_th`; for chi(2), `eps = sqrt(P / P_th)`.
pub fn squeezing_spectrum(eps: f64, eta: f64, omega_over_kappa: f64) -> (f64, f64) {
    let w2 = omega_over_kappa * omega_over_kappa;
    (
        1.0 - eta * 4.0 * eps / ((1.0 + eps).powi(2) + w2),
        1.0 + eta * 4.0 * eps / ((1.0 - eps).powi(2) + w2),
    )
}

/// Ring squeezer parameters from resonance data, as `lightsim.resonance`
/// gives them: loaded quality factors and escape efficiencies of the pump,
/// signal and idler resonances, free spectral range, ring length and the
/// waveguide nonlinear parameter `gamma` (1/(W m)).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RingSqueezer {
    pub f_pump: f64,
    pub q_pump: f64,
    pub q_signal: f64,
    pub q_idler: f64,
    pub escape_pump: f64,
    pub escape_signal: f64,
    pub escape_idler: f64,
    pub fsr: f64,
    pub length: f64,
    pub gamma: f64,
}

impl RingSqueezer {
    /// Finesse of a resonance with loaded `q` at frequency `f`.
    fn finesse(&self, q: f64, f: f64) -> f64 {
        self.fsr * q / f
    }
    /// Threshold pump power (W) of the degenerate-pump ring OPO,
    /// `P_th = pi^2 / (2 gamma L eta_p F_p sqrt(F_s F_i))`, from coupled-mode
    /// theory with `H = hbar g (a_p^2 a_s^dag a_i^dag + h.c.)`,
    /// `g = gamma hbar omega_p v_g^2 / L`.
    pub fn threshold_power(&self) -> f64 {
        let fp = self.finesse(self.q_pump, self.f_pump);
        let fs = self.finesse(self.q_signal, self.f_pump + self.fsr);
        let fi = self.finesse(self.q_idler, self.f_pump - self.fsr);
        std::f64::consts::PI.powi(2)
            / (2.0 * self.gamma * self.length * self.escape_pump * fp * (fs * fi).sqrt())
    }
    /// Gain parameter `eps = P / P_th` at pump power `p` (W).
    pub fn eps(&self, p: f64) -> f64 {
        p / self.threshold_power()
    }
    /// Signal-idler amplitude decay rate (rad/s), mean of the two.
    pub fn kappa(&self) -> f64 {
        let ks = std::f64::consts::PI * (self.f_pump + self.fsr) / self.q_signal;
        let ki = std::f64::consts::PI * (self.f_pump - self.fsr) / self.q_idler;
        0.5 * (ks + ki)
    }
    /// Two-mode quadrature spectrum (squeezed, anti-squeezed) at sideband
    /// offsets `offsets_hz`, for pump power `p` and detection efficiency
    /// `eta_det`.
    pub fn spectrum(&self, p: f64, eta_det: f64, offsets_hz: &[f64]) -> Vec<(f64, f64)> {
        let eta = (self.escape_signal * self.escape_idler).sqrt() * eta_det;
        let k = self.kappa();
        let e = self.eps(p);
        offsets_hz
            .iter()
            .map(|&o| squeezing_spectrum(e, eta, 2.0 * std::f64::consts::PI * o / k))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::factorial;

    #[test]
    fn tmsv_statistics() {
        // two-mode squeezed vacuum: p(n, n) = tanh^2n r / cosh^2 r
        let r: f64 = 0.7;
        let mut g = Gaussian::vacuum(2);
        g.two_mode_squeeze(0, 1, r, 0.0);
        for n in 0..5 {
            let p = g.pnr_probability(&[n, n]).unwrap();
            let exact = r.tanh().powi(2 * n as i32) / r.cosh().powi(2);
            assert!((p - exact).abs() < 1e-12, "n={n}: {p} vs {exact}");
            assert!(g.pnr_probability(&[n, n + 1]).unwrap().abs() < 1e-12);
        }
        let nb = g.mean_photons();
        assert!((nb[0] - r.sinh().powi(2)).abs() < 1e-12);
        let cv = g.photon_covariance();
        let s2 = r.sinh().powi(2);
        assert!((cv[(0, 1)] - s2 * (1.0 + s2)).abs() < 1e-12);
    }

    #[test]
    fn coherent_and_squeezed() {
        let mut g = Gaussian::vacuum(1);
        g.displace(0, C64::new(0.6, -0.3));
        let a2: f64 = 0.45;
        for n in 0..6 {
            let p = g.pnr_probability(&[n]).unwrap();
            let exact = (-a2).exp() * a2.powi(n as i32) / factorial(n);
            assert!((p - exact).abs() < 1e-12);
        }
        let r: f64 = 0.5;
        let mut s = Gaussian::vacuum(1);
        s.squeeze(0, r, 0.0);
        // p(2n) = (2n)! / (2^n n!)^2 tanh^2n r / cosh r
        for n in 0..4 {
            let p = s.pnr_probability(&[2 * n]).unwrap();
            let exact = factorial(2 * n) / (2f64.powi(n as i32) * factorial(n)).powi(2)
                * r.tanh().powi(2 * n as i32)
                / r.cosh();
            assert!((p - exact).abs() < 1e-12, "n={n}");
        }
        assert!((s.cov[(0, 0)] - (-2.0 * r).exp()).abs() < 1e-12);
    }

    #[test]
    fn threshold_vs_torontonian() {
        let mut rng = crate::linalg::Rng::new(2);
        let u = crate::linalg::haar_unitary(4, &mut rng);
        let mut g = Gaussian::vacuum(4);
        for i in 0..4 {
            g.squeeze(i, 0.4 + 0.1 * i as f64, 0.0);
        }
        g.passive(&[0, 1, 2, 3], &u, 0.0).unwrap();
        let d = g.threshold_distribution(None);
        let s: f64 = d.iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-10);
        // all-click probability via the torontonian, in the pair ordering
        let (q, _, _) = g.q_a_beta().unwrap();
        let m = 4;
        let o = Mat::identity(8, 8) - inverse(&q).unwrap();
        let perm: Vec<usize> = (0..m).flat_map(|i| [i, i + m]).collect();
        let op = crate::linalg::submatrix(&o, &perm, &perm);
        let tor = crate::hafnian::torontonian(&op) / crate::linalg::det(&q).sqrt();
        let p_all = d.iter().find(|(c, _)| c.iter().all(|&x| x)).unwrap().1;
        assert!((tor.re - p_all).abs() < 1e-10, "{} vs {}", tor.re, p_all);
    }

    #[test]
    fn pure_state_pnr_uses_half_size_hafnians() {
        // displaced squeezed state through a random interferometer: the pure
        // (block-diagonal) path against the full loop hafnian of the same state
        let mut rng = crate::linalg::Rng::new(4);
        let u = crate::linalg::haar_unitary(4, &mut rng);
        let mut g = Gaussian::vacuum(4);
        for i in 0..4 {
            g.squeeze(i, 0.3 + 0.1 * i as f64, 0.2 * i as f64);
        }
        g.passive(&[0, 1, 2, 3], &u, 0.0).unwrap();
        for i in 0..4 {
            g.displace(i, C64::new(0.2, -0.1 * i as f64));
        }
        for pat in [[1, 0, 2, 1], [1, 1, 1, 1], [0, 3, 0, 1]] {
            let p = g.pnr_probability(&pat).unwrap();
            let (q, a, beta) = g.q_a_beta().unwrap();
            let pref = g.prefactor(&q, &beta).unwrap();
            let rpt: Vec<usize> = pat.iter().chain(pat.iter()).copied().collect();
            let idx: Vec<usize> = rpt
                .iter()
                .enumerate()
                .flat_map(|(i, &k)| std::iter::repeat_n(i, k))
                .collect();
            let mut sub = crate::linalg::submatrix(&a, &idx, &idx);
            for (r, &i) in idx.iter().enumerate() {
                sub[(r, r)] = beta[i].conj() - (0..8).map(|j| a[(i, j)] * beta[j]).sum::<C64>();
            }
            let full = (pref * loop_hafnian(&sub)).re / occupation_factorial(&pat);
            assert!(
                (p - full).abs() < 1e-12 * full.abs().max(1e-300),
                "{p} vs {full}"
            );
        }
    }

    #[test]
    fn pnr_moments_match_covariance() {
        // complex squeezing phases, displacements and a random interferometer:
        // first and second moments of the PNR distribution vs the covariance
        let mut rng = crate::linalg::Rng::new(8);
        let u = crate::linalg::haar_unitary(2, &mut rng);
        let mut g = Gaussian::vacuum(2);
        g.squeeze(0, 0.25, 0.7).squeeze(1, 0.15, -1.1);
        g.displace(0, C64::new(0.3, 0.2))
            .displace(1, C64::new(-0.1, 0.25));
        g.passive(&[0, 1], &(u * C64::new(0.9, 0.0)), 0.0).unwrap();
        let cut = 14;
        let (mut s, mut m0, mut m1, mut c01) = (0.0, 0.0, 0.0, 0.0);
        for a in 0..cut {
            for b in 0..cut - a {
                let p = g.pnr_probability(&[a, b]).unwrap();
                s += p;
                m0 += a as f64 * p;
                m1 += b as f64 * p;
                c01 += (a * b) as f64 * p;
            }
        }
        let nb = g.mean_photons();
        let cv = g.photon_covariance();
        assert!((s - 1.0).abs() < 1e-8, "norm {s}");
        assert!(
            (m0 - nb[0]).abs() < 1e-8 && (m1 - nb[1]).abs() < 1e-8,
            "{m0} {m1} {nb:?}"
        );
        assert!(
            (c01 - m0 * m1 - cv[(0, 1)]).abs() < 1e-8,
            "{} vs {}",
            c01 - m0 * m1,
            cv[(0, 1)]
        );
    }

    #[test]
    fn fidelity_checks() {
        let mut a = Gaussian::vacuum(1);
        a.squeeze(0, 0.3, 0.0);
        assert!((a.fidelity(&a).unwrap() - 1.0).abs() < 1e-9);
        // vacuum vs coherent: exp(-|alpha|^2)
        let v = Gaussian::vacuum(1);
        let mut c = Gaussian::vacuum(1);
        c.displace(0, C64::new(0.5, 0.0));
        assert!((v.fidelity(&c).unwrap() - (-0.25f64).exp()).abs() < 1e-9);
        // vacuum vs thermal n: 1/(1+n)
        let t = Gaussian::thermal(&[0.4]);
        assert!((v.fidelity(&t).unwrap() - 1.0 / 1.4).abs() < 1e-9);
    }
}
