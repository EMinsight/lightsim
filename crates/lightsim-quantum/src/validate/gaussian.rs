//! Gaussian states and squeezing spectra.

use crate::gaussian::Gaussian;
use crate::hafnian::torontonian;
use crate::linalg::{Rng, factorial, haar_unitary};
use crate::{C64, Mat};
use std::f64::consts::PI;

use super::Suite;

pub(super) fn cases(s: &mut Suite, rng: &mut Rng) {
    // ------------------------------------------------------------ gaussian
    {
        let r = 0.6f64;
        let mut g = Gaussian::vacuum(2);
        g.two_mode_squeeze(0, 1, r, 0.0);
        s.case(
            "gaussian",
            "two-mode squeezed vacuum: p(2,2) = tanh^4 r / cosh^2 r",
            1e-12,
            || {
                (
                    g.pnr_probability(&[2, 2]).unwrap(),
                    r.tanh().powi(4) / r.cosh().powi(2),
                )
            },
        );
        s.case(
            "gaussian",
            "two-mode squeezed vacuum: p(1,2) = 0",
            1e-14,
            || (g.pnr_probability(&[1, 2]).unwrap(), 0.0),
        );
        let red = g.reduced(&[0]);
        s.case(
            "gaussian",
            "TMSV marginal is thermal with nbar = sinh^2 r: p(3)",
            1e-12,
            || {
                let nb = r.sinh().powi(2);
                (
                    red.pnr_probability(&[3]).unwrap(),
                    nb.powi(3) / (1.0 + nb).powi(4),
                )
            },
        );
        let cv = g.photon_covariance();
        s.case(
            "gaussian",
            "TMSV photon-number covariance = nbar (nbar + 1)",
            1e-12,
            || (cv[(0, 1)], r.sinh().powi(2) * (1.0 + r.sinh().powi(2))),
        );
        let mut c = Gaussian::vacuum(1);
        c.displace(0, C64::new(0.8, 0.3));
        let a2 = 0.73f64;
        s.case("gaussian", "coherent state: Poisson p(4)", 1e-12, || {
            (
                c.pnr_probability(&[4]).unwrap(),
                (-a2).exp() * a2.powi(4) / 24.0,
            )
        });
        let mut sq = Gaussian::vacuum(1);
        sq.squeeze(0, 0.5, 0.0);
        s.case(
            "gaussian",
            "squeezed vacuum: p(4) = 4!/(2^2 2!)^2 tanh^4 r / cosh r",
            1e-12,
            || {
                (
                    sq.pnr_probability(&[4]).unwrap(),
                    factorial(4) / 64.0 * 0.5f64.tanh().powi(4) / 0.5f64.cosh(),
                )
            },
        );
        s.case("gaussian", "squeezed vacuum: p(3) = 0", 1e-14, || {
            (sq.pnr_probability(&[3]).unwrap(), 0.0)
        });
        s.case(
            "gaussian",
            "homodyne variance of the squeezed quadrature = e^{-2r}",
            1e-12,
            || (sq.homodyne_stats(0, 0.0).1, (-1.0f64).exp()),
        );
        s.case(
            "gaussian",
            "homodyne variance of the anti-squeezed quadrature = e^{2r}",
            1e-12,
            || (sq.homodyne_stats(0, PI / 2.0).1, 1.0f64.exp()),
        );
        let (_, hc) = Gaussian::vacuum(1).heterodyne_stats(0);
        s.case(
            "gaussian",
            "heterodyne outcome variance of vacuum = 1/2 per quadrature of alpha",
            1e-14,
            || (hc[(0, 0)], 0.5),
        );
        let mut th = Gaussian::thermal(&[0.5]);
        th.displace(0, C64::new(0.0, 0.0));
        s.case(
            "gaussian",
            "fidelity of vacuum and thermal (nbar 0.5) = 1/(1+nbar)",
            1e-9,
            || (Gaussian::vacuum(1).fidelity(&th).unwrap(), 1.0 / 1.5),
        );
        // mean photons through an interferometer: n_out = |U|^2 n_in
        let u = haar_unitary(4, rng);
        let mut gi = Gaussian::vacuum(4);
        let rs = [0.3, 0.5, 0.7, 0.9];
        for (i, rr) in rs.iter().enumerate() {
            gi.squeeze(i, *rr, 0.0);
        }
        gi.passive(&[0, 1, 2, 3], &u, 0.0).unwrap();
        let nb = gi.mean_photons();
        let exact: f64 = (0..4)
            .map(|k| u[(0, k)].norm_sqr() * rs[k].sinh().powi(2))
            .sum();
        s.case(
            "gaussian",
            "mean photons through a 4-mode interferometer = sum |U|^2 sinh^2 r",
            1e-12,
            || (nb[0], exact),
        );
        // all-click probability via the torontonian vs inclusion-exclusion
        let d = gi.threshold_distribution(None);
        let p_all = d.iter().find(|(c, _)| c.iter().all(|&x| x)).unwrap().1;
        let (q, _, _) = gi.q_a_beta().unwrap();
        let o = Mat::identity(8, 8) - crate::linalg::inverse(&q).unwrap();
        let perm: Vec<usize> = (0..4).flat_map(|i| [i, i + 4]).collect();
        let op = crate::linalg::submatrix(&o, &perm, &perm);
        let tor = torontonian(&op) / crate::linalg::det(&q).sqrt();
        s.case(
            "gaussian",
            "threshold detection: all-click probability = Tor(O)/sqrt(det Q)",
            1e-10,
            || (p_all, tor.re),
        );
        s.case(
            "gaussian",
            "GBS threshold distribution sums to 1 (16 patterns)",
            1e-10,
            || (d.iter().map(|x| x.1).sum::<f64>(), 1.0),
        );
        // PNR normalisation of a small GBS
        let mut g2 = Gaussian::vacuum(2);
        g2.squeeze(0, 0.4, 0.3).squeeze(1, 0.3, -0.5);
        g2.passive(&[0, 1], &(haar_unitary(2, rng) * C64::new(0.9, 0.0)), 0.0)
            .unwrap();
        let mut tot = 0.0;
        for a in 0..13 {
            for b in 0..13 - a {
                tot += g2.pnr_probability(&[a, b]).unwrap();
            }
        }
        s.case(
            "gaussian",
            "lossy 2-mode GBS: PNR probabilities sum to 1 (cutoff 12, truncated tail)",
            1e-6,
            || (tot, 1.0),
        );
        // threshold click probability with efficiency matches 1 - P0
        let mut co = Gaussian::vacuum(1);
        co.displace(0, C64::new(1.0, 0.0));
        co.loss(0, 0.5);
        s.case(
            "gaussian",
            "threshold click of a coherent state through loss 1/2: 1 - exp(-eta |alpha|^2)",
            1e-12,
            || {
                (
                    co.threshold_probability(&[true], None),
                    1.0 - (-0.5f64).exp(),
                )
            },
        );
    }
    // ------------------------------------------------------------ squeezing spectra
    {
        let (sm, sp) = crate::gaussian::squeezing_spectrum(0.4, 1.0, 0.0);
        s.case(
            "squeezing",
            "ring squeezer at zero offset, no loss: S_- S_+ = 1 (pure)",
            1e-12,
            || (sm * sp, 1.0),
        );
        s.case("squeezing", "S_-(0) = ((1-eps)/(1+eps))^2", 1e-12, || {
            (sm, (0.6f64 / 1.4).powi(2))
        });
        let (fm, _) = crate::gaussian::squeezing_spectrum(0.4, 1.0, 100.0);
        s.case(
            "squeezing",
            "far outside the linewidth the noise returns to shot noise",
            1e-3,
            || (fm, 1.0),
        );
    }
}
