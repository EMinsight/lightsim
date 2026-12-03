//! Single-photon detectors.
//!
//! A detector is a POVM diagonal in photon number: `P(k | n)`, the
//! probability of reporting outcome `k` when `n` photons arrive within the
//! gate. It is built from
//!
//! * detection efficiency `eta` (binomial thinning),
//! * dark counts: a Poisson number with mean `dark_mean` per gate added to
//!   the detected photons (`dark_mean = -ln(1 - p_dark)` for a dark-count
//!   probability `p_dark` per gate; `rate * gate` for a rate),
//! * number resolution: ideal photon-number resolution, a cap `max_count`
//!   (outcome `max_count` means "at least that many"), threshold (cap 1), or
//!   a spatially multiplexed array of `bins` threshold detectors whose number
//!   of clicks is reported (pseudo-number resolution).
//!
//! Dead time does not change the POVM of a single gate; its effect on count
//! rates is given by [`measured_rate`]. Timing jitter against a coincidence
//! window is [`window_efficiency`], which multiplies the efficiency.

use crate::linalg::binomial;
use serde::{Deserialize, Serialize};

/// Number resolution.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Resolution {
    /// Resolves any number of photons.
    Pnr,
    /// Resolves up to `max`; outcome `max` means `>= max`.
    Capped { max: usize },
    /// Click / no click.
    Threshold,
    /// `bins` threshold detectors behind a balanced splitter; the outcome is
    /// the number of clicks.
    Multiplexed { bins: usize },
}

/// A detector model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Detector {
    #[serde(default = "one")]
    pub efficiency: f64,
    /// Mean number of dark counts per gate.
    #[serde(default)]
    pub dark_mean: f64,
    #[serde(default = "pnr")]
    pub resolution: Resolution,
}

fn one() -> f64 {
    1.0
}
fn pnr() -> Resolution {
    Resolution::Pnr
}

impl Default for Detector {
    fn default() -> Self {
        Detector::ideal()
    }
}

impl Detector {
    /// Ideal photon-number-resolving detector.
    pub fn ideal() -> Detector {
        Detector {
            efficiency: 1.0,
            dark_mean: 0.0,
            resolution: Resolution::Pnr,
        }
    }
    /// Ideal threshold detector.
    pub fn threshold() -> Detector {
        Detector {
            efficiency: 1.0,
            dark_mean: 0.0,
            resolution: Resolution::Threshold,
        }
    }
    /// With efficiency `eta`.
    pub fn with_efficiency(mut self, eta: f64) -> Detector {
        self.efficiency = eta;
        self
    }
    /// With a dark-count probability `p` per gate.
    pub fn with_dark_probability(mut self, p: f64) -> Detector {
        self.dark_mean = -(1.0 - p.clamp(0.0, 1.0 - 1e-15)).ln();
        self
    }
    /// With a dark-count rate (Hz) over a gate (s).
    pub fn with_dark_rate(mut self, rate: f64, gate: f64) -> Detector {
        self.dark_mean = rate * gate;
        self
    }

    /// Largest outcome value (`None` for unbounded PNR).
    pub fn max_outcome(&self) -> Option<usize> {
        match self.resolution {
            Resolution::Pnr => None,
            Resolution::Capped { max } => Some(max),
            Resolution::Threshold => Some(1),
            Resolution::Multiplexed { bins } => Some(bins),
        }
    }

    /// `P(outcome k | n photons arrive)`.
    pub fn p(&self, k: usize, n: usize) -> f64 {
        let eta = self.efficiency.clamp(0.0, 1.0);
        let lam = self.dark_mean.max(0.0);
        // distribution of registered "events" (detected photons + dark counts), up to n + tail
        let detected =
            |m: usize| binomial(n, m) * eta.powi(m as i32) * (1.0 - eta).powi((n - m) as i32);
        let dark = |d: usize| {
            if lam == 0.0 {
                if d == 0 { 1.0 } else { 0.0 }
            } else {
                (-lam).exp() * lam.powi(d as i32) / crate::linalg::factorial(d)
            }
        };
        // P(events = e)
        let pe = |e: usize| -> f64 { (0..=e.min(n)).map(|m| detected(m) * dark(e - m)).sum() };
        match self.resolution {
            Resolution::Pnr => pe(k),
            Resolution::Capped { max } => {
                if k < max {
                    pe(k)
                } else if k == max {
                    1.0 - (0..max).map(pe).sum::<f64>()
                } else {
                    0.0
                }
            }
            Resolution::Threshold => {
                let p0 = pe(0);
                match k {
                    0 => p0,
                    1 => 1.0 - p0,
                    _ => 0.0,
                }
            }
            Resolution::Multiplexed { bins } => {
                if k > bins {
                    return 0.0;
                }
                // photons detected m, spread uniformly over bins; dark counts
                // independent per bin with mean lam / bins
                let pdb = 1.0 - (-lam / bins as f64).exp();
                let mut tot = 0.0;
                for m in 0..=n {
                    let pm = detected(m);
                    if pm == 0.0 {
                        continue;
                    }
                    for j in 0..=bins.min(m) {
                        // j bins hit by photons
                        let pj =
                            binomial(bins, j) * surjections(m, j) / (bins as f64).powi(m as i32);
                        if pj == 0.0 {
                            continue;
                        }
                        // of the bins - j empty bins, k - j fire by dark counts
                        if k < j {
                            continue;
                        }
                        let rest = bins - j;
                        let need = k - j;
                        if need > rest {
                            continue;
                        }
                        let pd = binomial(rest, need)
                            * pdb.powi(need as i32)
                            * (1.0 - pdb).powi((rest - need) as i32);
                        tot += pm * pj * pd;
                    }
                }
                tot
            }
        }
    }
}

/// Number of surjections of an `m`-set onto a `j`-set, `j! S(m, j)`.
fn surjections(m: usize, j: usize) -> f64 {
    if j == 0 {
        return if m == 0 { 1.0 } else { 0.0 };
    }
    (0..=j).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } * binomial(j, i) * ((j - i) as f64).powi(m as i32)).sum()
}

/// Measured count rate for an incident rate `r` (Hz) and dead time `tau` (s):
/// non-paralyzable `r / (1 + r tau)`, paralyzable `r exp(-r tau)`.
pub fn measured_rate(r: f64, tau: f64, paralyzable: bool) -> f64 {
    if paralyzable {
        r * (-r * tau).exp()
    } else {
        r / (1.0 + r * tau)
    }
}

/// Fraction of detection events inside a coincidence window of full width
/// `window` for Gaussian timing jitter of standard deviation `sigma` (both
/// detectors' jitters combined in quadrature by the caller).
pub fn window_efficiency(window: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return 1.0;
    }
    erf(window / (2.0 * std::f64::consts::SQRT_2 * sigma))
}

/// Error function (Abramowitz-Stegun 7.1.26 refined with one Newton step on
/// the complementary series; absolute error below 1e-9).
pub fn erf(x: f64) -> f64 {
    // series for small |x|, continued fraction for large
    let ax = x.abs();
    let r = if ax < 3.0 {
        let mut sum = ax;
        let mut term = ax;
        let x2 = ax * ax;
        for n in 1..200 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 {
                break;
            }
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // erfc continued fraction (Lentz)
        let mut f = ax;
        let mut cc = ax;
        let mut d = 0.0;
        for n in 1..200 {
            let an = n as f64 / 2.0;
            d = ax + an * d;
            d = if d == 0.0 { 1e-300 } else { 1.0 / d };
            cc = ax + an / cc;
            let delta = cc * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (-ax * ax).exp() / (f * std::f64::consts::PI.sqrt())
    };
    if x < 0.0 { -r } else { r }
}

/// Complementary error function, accurate in relative terms for large
/// arguments (continued fraction from 3 on; `1 - erf` below).
pub fn erfc(x: f64) -> f64 {
    if x < 3.0 {
        return 1.0 - erf(x);
    }
    let mut f = x;
    let mut cc = x;
    let mut d = 0.0;
    for n in 1..300 {
        let an = n as f64 / 2.0;
        d = x + an * d;
        d = if d == 0.0 { 1e-300 } else { 1.0 / d };
        cc = x + an / cc;
        let delta = cc * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / (f * std::f64::consts::PI.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn povm_normalised() {
        let ds = [
            Detector::ideal()
                .with_efficiency(0.8)
                .with_dark_probability(1e-3),
            Detector {
                efficiency: 0.7,
                dark_mean: 0.01,
                resolution: Resolution::Capped { max: 2 },
            },
            Detector::threshold()
                .with_efficiency(0.9)
                .with_dark_probability(0.01),
            Detector {
                efficiency: 0.9,
                dark_mean: 0.02,
                resolution: Resolution::Multiplexed { bins: 4 },
            },
        ];
        for d in &ds {
            for n in 0..6 {
                let s: f64 = (0..30).map(|k| d.p(k, n)).sum();
                assert!((s - 1.0).abs() < 1e-9, "{d:?} n={n} sum={s}");
            }
        }
        assert!((erf(1.0) - 0.8427007929497149).abs() < 1e-12);
        assert!((erf(3.5) - 0.9999992569016276).abs() < 1e-12);
    }
}
