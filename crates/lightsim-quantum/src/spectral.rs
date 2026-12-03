//! Multiphoton interference with spectra: partially distinguishable photons
//! and frequency-dependent circuits.
//!
//! Each photon `k` enters spatial mode `s_k` with a spectral density matrix
//! `rho_k(omega, omega')` on a frequency grid (a pure wave packet, or a
//! mixture such as a heralded photon from an impure source). The circuit
//! is a transfer matrix `T(omega)` per grid point. Detectors are
//! frequency-insensitive (flat band; a filter is a lossy element in front).
//! The probability to detect the photons in output modes `r_1..r_N` is
//!
//! ```text
//! P = 1/prod(t!) sum_{sigma, tau in S_N} prod_j < psi_sigma(j) | A_(r_j) | psi_tau(j) >,
//!     A_(r)[k, l](omega) = conj(T[r, s_k](omega)) T[r, s_l](omega),
//! ```
//!
//! a generalisation of Tichy's and Shchesnovich's formula; with spectral
//! density matrices `rho_k = V_k V_k^dagger` each term becomes a product of
//! traces over the cycles of `sigma^-1 tau` of small matrices
//! `V_k^dagger A_(r) V_l`. The cost is `N!^2` terms, so this engine is for
//! `N <= 6` photons; it is exact for any spectra and any frequency
//! dependence of the circuit. Lossy circuits are dilated per frequency and
//! lost photons summed over.
//!
//! The same engine handles photons described by internal states with a
//! given Gram matrix and a frequency-independent circuit
//! ([`Photons::from_gram`]).

use crate::circuit::Circuit;
use crate::linalg::{dilate, factorial};
use crate::permanent::permute;
use crate::{C64, Error, Mat, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// A frequency grid with quadrature weights (trapezoid), in Hz.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Grid {
    pub freqs: Vec<f64>,
    pub weights: Vec<f64>,
}

impl Grid {
    /// Uniform grid of `n` points over `[f0 - span/2, f0 + span/2]`.
    pub fn uniform(f0: f64, span: f64, n: usize) -> Grid {
        assert!(n >= 1);
        if n == 1 {
            return Grid {
                freqs: vec![f0],
                weights: vec![1.0],
            };
        }
        let df = span / (n - 1) as f64;
        let freqs: Vec<f64> = (0..n).map(|i| f0 - span / 2.0 + i as f64 * df).collect();
        let mut weights = vec![df; n];
        weights[0] = df / 2.0;
        weights[n - 1] = df / 2.0;
        Grid { freqs, weights }
    }
    /// Unit-weight grid of `d` abstract points (internal states, no frequency).
    pub fn internal(d: usize) -> Grid {
        Grid {
            freqs: vec![0.0; d],
            weights: vec![1.0; d],
        }
    }
    pub fn len(&self) -> usize {
        self.freqs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.freqs.is_empty()
    }
}

/// One photon: input mode and spectral density `sum_m w_m |v_m><v_m|`
/// with each `v_m` sampled on the grid (amplitude per sqrt(Hz)).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Photon {
    pub mode: usize,
    /// (weight, amplitudes on the grid)
    pub components: Vec<(f64, Vec<C64>)>,
}

impl Photon {
    /// Pure wave packet given by its spectral amplitude (normalised on `grid`).
    pub fn pure(mode: usize, amp: Vec<C64>, grid: &Grid) -> Photon {
        let n: f64 = amp
            .iter()
            .zip(&grid.weights)
            .map(|(a, w)| a.norm_sqr() * w)
            .sum();
        Photon {
            mode,
            components: vec![(1.0, amp.iter().map(|a| a / n.sqrt()).collect())],
        }
    }
    /// Gaussian wave packet: centre `fc`, rms spectral width `sigma_f` (Hz)
    /// of the intensity, arrival delay `tau` (s, `exp(i 2 pi f tau)`).
    pub fn gaussian(mode: usize, grid: &Grid, fc: f64, sigma_f: f64, tau: f64) -> Photon {
        let amp = grid
            .freqs
            .iter()
            .map(|&f| {
                C64::from_polar(
                    (-((f - fc) / (2.0 * sigma_f)).powi(2)).exp(),
                    2.0 * std::f64::consts::PI * (f - fc) * tau,
                )
            })
            .collect();
        Photon::pure(mode, amp, grid)
    }
    /// Lorentzian wave packet (exponential decay in time, e.g. a quantum
    /// dot or a cavity): centre `fc`, intensity FWHM `gamma_f` (Hz).
    pub fn lorentzian(mode: usize, grid: &Grid, fc: f64, gamma_f: f64, tau: f64) -> Photon {
        let amp = grid
            .freqs
            .iter()
            .map(|&f| {
                C64::new(gamma_f / 2.0, -(f - fc)).inv()
                    * C64::from_polar(1.0, 2.0 * std::f64::consts::PI * (f - fc) * tau)
            })
            .collect();
        Photon::pure(mode, amp, grid)
    }
    /// Mixture of pure packets (weights normalised to 1; each packet normalised).
    pub fn mixed(mode: usize, parts: Vec<(f64, Vec<C64>)>, grid: &Grid) -> Photon {
        let wsum: f64 = parts.iter().map(|p| p.0).sum();
        let comps = parts
            .into_iter()
            .map(|(w, a)| {
                let n: f64 = a
                    .iter()
                    .zip(&grid.weights)
                    .map(|(x, q)| x.norm_sqr() * q)
                    .sum();
                (w / wsum, a.iter().map(|x| x / n.sqrt()).collect())
            })
            .collect();
        Photon {
            mode,
            components: comps,
        }
    }
    /// Spectral purity `tr(rho^2)` (on the grid).
    pub fn purity(&self, grid: &Grid) -> f64 {
        let mut s = 0.0;
        for (wa, a) in &self.components {
            for (wb, b) in &self.components {
                let ov: C64 = a
                    .iter()
                    .zip(b)
                    .zip(&grid.weights)
                    .map(|((x, y), q)| x.conj() * y * q)
                    .sum();
                s += wa * wb * ov.norm_sqr();
            }
        }
        s
    }
}

/// Overlap `tr(rho_a rho_b)` of two photons' spectral states (the HOM
/// visibility of an ideal balanced beam splitter).
pub fn overlap(a: &Photon, b: &Photon, grid: &Grid) -> f64 {
    let mut s = 0.0;
    for (wa, x) in &a.components {
        for (wb, y) in &b.components {
            let ov: C64 = x
                .iter()
                .zip(y)
                .zip(&grid.weights)
                .map(|((p, q), w)| p.conj() * q * w)
                .sum();
            s += wa * wb * ov.norm_sqr();
        }
    }
    s
}

/// A set of photons on a common grid.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Photons {
    pub grid: Grid,
    pub photons: Vec<Photon>,
}

impl Photons {
    /// Photons in `modes` whose internal states have Gram matrix `gram`
    /// (`gram[k][l] = <phi_k|phi_l>`): internal vectors from a Cholesky-like
    /// factor of the Gram matrix (eigen-decomposition, robust to rank loss).
    pub fn from_gram(modes: &[usize], gram: &Mat) -> Result<Photons> {
        let n = modes.len();
        if gram.nrows() != n || gram.ncols() != n {
            return Err(Error::Invalid("Gram matrix must be N x N".into()));
        }
        let (w, v) = crate::linalg::hermitian_eig(gram);
        if w.iter().any(|&x| x < -1e-9) {
            return Err(Error::Invalid(
                "Gram matrix is not positive semi-definite".into(),
            ));
        }
        // gram = V diag(w) V^dagger = B^dagger B with B = diag(sqrt w) V^dagger; column k of B is phi_k
        let d = n;
        let grid = Grid::internal(d);
        let photons = (0..n)
            .map(|k| {
                let amp: Vec<C64> = (0..d)
                    .map(|i| v[(k, i)].conj() * w[i].max(0.0).sqrt())
                    .collect();
                Photon {
                    mode: modes[k],
                    components: vec![(1.0, amp)],
                }
            })
            .collect();
        Ok(Photons { grid, photons })
    }
}

/// Transfer matrices of a circuit on the grid points (dilated when lossy so
/// that photon number is conserved; the first `m_out` outputs are the
/// circuit's, the rest are loss modes).
pub struct GridCircuit {
    pub m_out: usize,
    pub m_total: usize,
    pub t: Vec<Mat>,
}

impl GridCircuit {
    /// Evaluate `circuit` on `grid` (frequencies in Hz; internal grids use
    /// `f0` for every point).
    pub fn new(circuit: &Circuit, grid: &Grid, f0: f64) -> Result<GridCircuit> {
        let mats: Vec<Mat> = grid
            .freqs
            .iter()
            .map(|&f| circuit.transfer(if f == 0.0 { f0 } else { f }))
            .collect::<Result<_>>()?;
        GridCircuit::from_mats(mats)
    }
    /// From explicit matrices (one per grid point).
    pub fn from_mats(mats: Vec<Mat>) -> Result<GridCircuit> {
        let m_out = mats[0].nrows();
        let lossless = mats
            .iter()
            .all(|m| m.is_square() && crate::linalg::is_unitary(m, 1e-10));
        if lossless {
            return Ok(GridCircuit {
                m_out,
                m_total: m_out,
                t: mats,
            });
        }
        let d: Vec<Mat> = mats.iter().map(dilate).collect::<Result<_>>()?;
        let m_total = d[0].nrows();
        Ok(GridCircuit {
            m_out,
            m_total,
            t: d,
        })
    }
}

/// Precomputed `V_k^dagger A_(r) V_l` blocks for every detector `r` and
/// photon pair `(k, l)`.
struct Blocks {
    n: usize,
    /// index [r][k][l] -> rank_k x rank_l matrix
    m: Vec<Vec<Vec<Mat>>>,
}

fn blocks(ph: &Photons, gc: &GridCircuit) -> Result<Blocks> {
    let n = ph.photons.len();
    for p in &ph.photons {
        if p.mode >= gc.t[0].ncols() {
            return Err(Error::Invalid(format!(
                "photon input mode {} out of range",
                p.mode
            )));
        }
        for (_, a) in &p.components {
            if a.len() != ph.grid.len() {
                return Err(Error::Invalid(
                    "photon amplitudes must have one value per grid point".into(),
                ));
            }
        }
    }
    let k = ph.grid.len();
    let m: Vec<Vec<Vec<Mat>>> = (0..gc.m_total)
        .into_par_iter()
        .map(|r| {
            (0..n)
                .map(|a| {
                    (0..n)
                        .map(|b| {
                            let pa = &ph.photons[a];
                            let pb = &ph.photons[b];
                            Mat::from_fn(pa.components.len(), pb.components.len(), |i, j| {
                                let (wa, va) = &pa.components[i];
                                let (wb, vb) = &pb.components[j];
                                let mut s = ZERO;
                                for q in 0..k {
                                    let t = &gc.t[q];
                                    s += va[q].conj()
                                        * t[(r, pa.mode)].conj()
                                        * t[(r, pb.mode)]
                                        * vb[q]
                                        * ph.grid.weights[q];
                                }
                                s * (wa * wb).sqrt()
                            })
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Ok(Blocks { n, m })
}

/// Probability of one detection pattern `rs` (output mode of each detected
/// photon, length N, modes may repeat) with the blocks precomputed.
fn pattern_prob(b: &Blocks, rs: &[usize]) -> f64 {
    let n = b.n;
    let mut perms: Vec<Vec<usize>> = vec![];
    let mut idx: Vec<usize> = (0..n).collect();
    permute(&mut idx, 0, &mut |p| perms.push(p.to_vec()));
    let mut total = ZERO;
    for sigma in &perms {
        // inverse of sigma
        let mut sinv = vec![0usize; n];
        for (j, &s) in sigma.iter().enumerate() {
            sinv[s] = j;
        }
        for tau in &perms {
            let mut visited = vec![false; n];
            let mut term = ONE;
            for j0 in 0..n {
                if visited[j0] {
                    continue;
                }
                // walk the cycle j -> sigma^-1(tau(j))
                let mut acc: Option<Mat> = None;
                let mut j = j0;
                loop {
                    visited[j] = true;
                    let blk = &b.m[rs[j]][sigma[j]][tau[j]];
                    acc = Some(match acc {
                        None => blk.clone(),
                        Some(a) => a * blk,
                    });
                    j = sinv[tau[j]];
                    if j == j0 {
                        break;
                    }
                }
                term *= acc.unwrap().trace();
                if term == ZERO {
                    break;
                }
            }
            total += term;
        }
    }
    let mut counts = vec![0usize; b.m.len()];
    for &r in rs {
        counts[r] += 1;
    }
    total.re / counts.iter().map(|&c| factorial(c)).product::<f64>()
}

/// Probability of detecting the photons with occupation `t` of the output
/// modes (length `m_out`; lost photons are summed over).
pub fn probability(ph: &Photons, gc: &GridCircuit, t: &[usize]) -> Result<f64> {
    let b = blocks(ph, gc)?;
    Ok(prob_occupation(&b, gc, t))
}

fn occupation_to_list(t: &[usize]) -> Vec<usize> {
    t.iter()
        .enumerate()
        .flat_map(|(m, &k)| std::iter::repeat_n(m, k))
        .collect()
}

fn prob_occupation(b: &Blocks, gc: &GridCircuit, t: &[usize]) -> f64 {
    let n = b.n;
    let det: usize = t.iter().sum();
    if det > n {
        return 0.0;
    }
    let lost = n - det;
    if lost == 0 {
        return pattern_prob(b, &occupation_to_list(t));
    }
    let loss_modes = gc.m_total - gc.m_out;
    if loss_modes == 0 {
        return 0.0;
    }
    crate::fock::configs(loss_modes, lost)
        .iter()
        .map(|env| {
            let mut full = t.to_vec();
            full.resize(gc.m_out, 0);
            full.extend(env);
            pattern_prob(b, &occupation_to_list(&full))
        })
        .sum()
}

/// Full output distribution over the circuit's output modes (lost photons
/// summed over): every occupation with up to N photons.
pub fn distribution(ph: &Photons, gc: &GridCircuit, tol: f64) -> Result<Vec<(Vec<usize>, f64)>> {
    let b = blocks(ph, gc)?;
    let n = b.n;
    let outs = crate::fock::configs_upto(gc.m_out, n);
    let p: Vec<f64> = outs
        .par_iter()
        .map(|t| prob_occupation(&b, gc, t))
        .collect();
    Ok(outs.into_iter().zip(p).filter(|(_, p)| *p > tol).collect())
}

/// Hong-Ou-Mandel statistics of two photons through a 2x2 circuit:
/// coincidence probability of the real photons, of the same photons made
/// distinguishable, and the visibility `1 - P_c / P_c(dist)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hom {
    pub coincidence: f64,
    pub coincidence_distinguishable: f64,
    pub visibility: f64,
}

/// HOM statistics for photons `a` (mode 0) and `b` (mode 1).
pub fn hom(grid: &Grid, a: &Photon, b: &Photon, gc: &GridCircuit) -> Result<Hom> {
    let ph = Photons {
        grid: grid.clone(),
        photons: vec![a.clone(), b.clone()],
    };
    let pc = probability(&ph, gc, &[1, 1])?;
    // distinguishable reference: classical sum over which photon went where
    let p1 = |p: &Photon, r: usize| -> f64 {
        let one = Photons {
            grid: grid.clone(),
            photons: vec![p.clone()],
        };
        let mut occ = vec![0usize; gc.m_out];
        occ[r] = 1;
        probability(&one, gc, &occ).unwrap_or(0.0)
    };
    let pd = p1(a, 0) * p1(b, 1) + p1(a, 1) * p1(b, 0);
    Ok(Hom {
        coincidence: pc,
        coincidence_distinguishable: pd,
        visibility: if pd > 0.0 { 1.0 - pc / pd } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{ModeCircuit, Model};

    #[test]
    fn hom_dip_gaussian() {
        // P_c(tau) = 1/2 (1 - exp(-(2 pi sigma tau)^2)) for Gaussian packets of rms intensity width sigma
        let f0 = 1.934e14;
        let sigma = 50e9;
        let grid = Grid::uniform(f0, 16.0 * sigma, 401);
        let mut c = ModeCircuit::new(2);
        c.bs(0, 1, 0.5);
        let gc = GridCircuit::new(&Circuit::Modes(c), &grid, f0).unwrap();
        for tau in [0.0, 1e-12, 3e-12, 10e-12] {
            let a = Photon::gaussian(0, &grid, f0, sigma, 0.0);
            let b = Photon::gaussian(1, &grid, f0, sigma, tau);
            let h = hom(&grid, &a, &b, &gc).unwrap();
            let x = 2.0 * std::f64::consts::PI * sigma * tau;
            let exact = 0.5 * (1.0 - (-x * x).exp());
            assert!(
                (h.coincidence - exact).abs() < 1e-9,
                "tau={tau}: {} vs {exact}",
                h.coincidence
            );
        }
    }

    #[test]
    fn gram_partial_distinguishability() {
        // two photons with overlap |<a|b>|^2 = x on a 50:50 splitter: P_c = (1 - x)/2
        let x: f64 = 0.36;
        let g = Mat::from_row_slice(
            2,
            2,
            &[ONE, C64::new(x.sqrt(), 0.0), C64::new(x.sqrt(), 0.0), ONE],
        );
        let ph = Photons::from_gram(&[0, 1], &g).unwrap();
        let mut c = ModeCircuit::new(2);
        c.add(
            &[0, 1],
            Model::BeamSplitter {
                cross: 0.5,
                loss_db: 0.0,
                dcross_df: 0.0,
                f0: 0.0,
            },
        );
        let gc = GridCircuit::new(&Circuit::Modes(c), &ph.grid, 1.9e14).unwrap();
        let p = probability(&ph, &gc, &[1, 1]).unwrap();
        assert!((p - (1.0 - x) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn indistinguishable_matches_fock() {
        // identical photons through a lossy random circuit: spectral engine == permanents
        let mut rng = crate::linalg::Rng::new(1);
        let u = crate::linalg::haar_unitary(4, &mut rng) * C64::new(0.9, 0.0);
        let grid = Grid::internal(1);
        let ph = Photons {
            grid: grid.clone(),
            photons: (0..3)
                .map(|m| Photon {
                    mode: m,
                    components: vec![(1.0, vec![ONE])],
                })
                .collect(),
        };
        let gc = GridCircuit::from_mats(vec![u.clone()]).unwrap();
        let d1 = distribution(&ph, &gc, 0.0).unwrap();
        let d2 = crate::fock::distribution(&u, &[1, 1, 1, 0], 0.0).unwrap();
        for (t, p) in &d2 {
            let q = d1.iter().find(|(c, _)| c == t).map(|x| x.1).unwrap_or(0.0);
            assert!((p - q).abs() < 1e-10, "{t:?}: {p} vs {q}");
        }
    }
}
