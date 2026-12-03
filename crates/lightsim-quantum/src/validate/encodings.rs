//! Non-Gaussian states as sums of Gaussians, GKP decoding, and the 15-to-1
//! fault model.

use crate::linalg::{Rng, factorial};
use crate::{C64, Mat};
use std::f64::consts::PI;

use super::Suite;

/// Non-Gaussian states as sums of Gaussians, GKP decoding, and the 15-to-1
/// fault model.
pub fn encoding_cases(s: &mut Suite) {
    use crate::diff::gkp::{parity_gaussian, pauli_error_1d, readout_plus};
    use crate::diff::lcg::{
        self, cat, coherent, fock_dm, gkp, gkp_spacing, homodyne, overlap, tensor, wigner,
    };
    use crate::diff::{Tape, Var, check_gradient};
    use crate::distill::{Rates, analyse, fault_effect, fifteen_to_one, monte_carlo};
    let z = C64::new(0.0, 0.0);
    let coh = |a: C64, d: usize| -> Mat {
        Mat::from_fn(d, 1, |k, _| {
            (-a.norm_sqr() / 2.0).exp() * a.powu(k as u32) / factorial(k).sqrt()
        })
    };
    s.case("encodings", "cat state (alpha = 1.3 + 0.4i, phase 0.7) as 4 Gaussians vs its Fock vector: |rho - rho_Fock|", 1e-12, || {
        let a = C64::new(1.3, 0.4);
        let v = coh(a, 30) + coh(-a, 30) * C64::from_polar(1.0, 0.7);
        let v = &v / C64::new(v.norm(), 0.0);
        let t = Tape::new();
        let (av, pv) = (t.complex(a), t.real(0.7));
        let g = cat(&t, av, pv).unwrap();
        ((t.value(fock_dm(&t, &g, &[30]).unwrap()) - &v * v.adjoint()).norm(), 0.0)
    });
    s.case(
        "encodings",
        "odd cat: Wigner function at the origin = -1/(2 pi) (parity -1)",
        1e-13,
        || {
            let t = Tape::new();
            let (av, pv) = (t.complex(C64::new(1.5, 0.0)), t.real(PI));
            let g = cat(&t, av, pv).unwrap();
            (
                t.scalar(wigner(&t, &g, &Mat::zeros(2, 1)).unwrap()).re,
                -1.0 / (2.0 * PI),
            )
        },
    );
    s.case("encodings", "finite-energy GKP |0>, 10 dB: x readout error = 1D series of the peak width (model exact here)", 1e-12, || {
        let t = Tape::new();
        let g = gkp(&t, 0.0, 0.0, 10f64.powf(-0.5)).unwrap();
        let p = 1.0 - t.scalar(readout_plus(&t, &g, 0, 'z', 1.0).unwrap()).re;
        (p, pauli_error_1d(0.1).0)
    });
    s.case(
        "encodings",
        "GKP effective squeezing from the stabiliser <exp(i l x)> of a 10 dB state: 10 dB",
        1e-9,
        || {
            let t = Tape::new();
            let g = gkp(&t, 0.0, 0.0, 10f64.powf(-0.5)).unwrap();
            (
                t.scalar(lcg::effective_squeezing_db(&t, &g, 0).unwrap().0)
                    .re,
                10.0,
            )
        },
    );
    s.case(
        "encodings",
        "cat through a lossy coupler: homodyne density integrates to 1 (Simpson, 2000 points)",
        1e-9,
        || {
            let t = Tape::new();
            let (av, pv) = (t.complex(C64::new(1.2, 0.3)), t.real(0.0));
            let c = cat(&t, av, pv).unwrap();
            let g = tensor(&t, &c, &coherent(&t, &[z]));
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
            let g = lcg::passive(&t, &g, &[0, 1], u, 0.0).unwrap();
            let (lo, hi, m) = (-12.0, 12.0, 2000);
            let h = (hi - lo) / m as f64;
            let mut acc = 0.0;
            for k in 0..=m {
                let y = t.var(Mat::from_element(1, 1, C64::new(lo + k as f64 * h, 0.0)));
                let (_, p) = homodyne(&t, &g, &[1], &[0.4], y).unwrap();
                let w = if k == 0 || k == m {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                acc += w * t.scalar(p).re;
            }
            (acc * h / 3.0, 1.0)
        },
    );
    s.case(
        "gradient",
        "cat through a lossy coupler, homodyne, fidelity with a cat: vs finite differences",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let c = cat(t, v[1], v[2])?;
                let g = tensor(t, &c, &coherent(t, &[C64::new(0.0, 0.0)]));
                let g = lcg::passive(t, &g, &[0, 1], v[0], 0.0)?;
                let y = t.var(Mat::from_element(1, 1, C64::new(0.4, 0.0)));
                let (out, p) = homodyne(t, &g, &[1], &[0.3], y)?;
                let (ta, tp) = (t.complex(C64::new(0.8, 0.1)), t.real(PI));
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
                Mat::from_element(1, 1, C64::new(PI, 0.0)),
            ];
            (
                check_gradient(f, &xs, &[false, false, true], 1e-6)
                    .map(|c| c.max_rel_error)
                    .unwrap_or(f64::NAN),
                0.0,
            )
        },
    );
    s.case(
        "gradient",
        "exact GKP readout through loss and squeezing (sum of Gaussians): vs finite differences",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let g = gkp(t, 0.3, 0.2, 0.5)?;
                let g = lcg::loss(t, &g, 0, v[0])?;
                readout_plus(t, &g, 0, 'z', 1.0)
            };
            (
                check_gradient(
                    f,
                    &[Mat::from_element(1, 1, C64::new(0.85, 0.0))],
                    &[true],
                    1e-6,
                )
                .map(|c| c.max_rel_error)
                .unwrap_or(f64::NAN),
                0.0,
            )
        },
    );
    s.case(
        "gkp",
        "Gaussian-noise parity series vs closed-form logical error, variance 0.3",
        1e-12,
        || {
            let t = Tape::new();
            let sv = t.var(Mat::from_element(1, 1, C64::new(0.3, 0.0)));
            let e = t
                .scalar(parity_gaussian(&t, sv, &[gkp_spacing()], None).unwrap())
                .re;
            (0.5 * (1.0 - e), pauli_error_1d(0.3).0)
        },
    );
    s.case(
        "gkp",
        "correlated two-form parity vs Monte Carlo (400k samples), |difference| / 5 sigma",
        1.0,
        || {
            let t = Tape::new();
            let sv = t.var(Mat::from_row_slice(
                2,
                2,
                &[
                    C64::new(0.5, 0.0),
                    C64::new(0.2, 0.0),
                    C64::new(0.2, 0.0),
                    C64::new(0.35, 0.0),
                ],
            ));
            let l = gkp_spacing();
            let e = t.scalar(parity_gaussian(&t, sv, &[l, l], None).unwrap()).re;
            let mut rng = Rng::new(3);
            let (l11, l21) = (0.5f64.sqrt(), 0.2 / 0.5f64.sqrt());
            let l22 = (0.35 - l21 * l21).sqrt();
            let n = 400_000;
            let mut acc = 0.0;
            for _ in 0..n {
                let (z1, z2) = (rng.normal(), rng.normal());
                let g = |u: f64| {
                    if ((u / l).round() as i64) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                };
                acc += g(l11 * z1) * g(l21 * z1 + l22 * z2);
            }
            ((acc / n as f64 - e).abs() / (5.0 / (n as f64).sqrt()), 0.0)
        },
    );
    let c15 = fifteen_to_one();
    s.case(
        "distill",
        "15-to-1, magic-state errors only (p = 1e-3): P(accept and wrong) / 35 p^3",
        2e-2,
        || {
            let p = 1e-3;
            let a = analyse(&c15, &Rates::uniform(&c15, p, 0.0, 0.0, [0.0; 3], [0.0; 3])).unwrap();
            (a.output_error * a.acceptance / (35.0 * p.powi(3)), 1.0)
        },
    );
    s.case(
        "distill",
        "15-to-1, magic-state errors only (p = 1e-3): acceptance vs 1 - 15 p",
        2e-4,
        || {
            let p = 1e-3;
            let a = analyse(&c15, &Rates::uniform(&c15, p, 0.0, 0.0, [0.0; 3], [0.0; 3])).unwrap();
            (a.acceptance, 1.0 - 15.0 * p)
        },
    );
    s.case("distill", "X error on a freshly prepared |+> (a stabiliser) is harmless through the T layer: acceptance", 1e-12, || {
        (fault_effect(&c15, 15, 1 << 1, 0).0, 1.0)
    });
    s.case("distill", "15-to-1 with Clifford faults: first-order model vs Monte Carlo (1e6 configurations), output error, |diff| / (5 sigma + 10 %)", 1.0, || {
        let (x, zz) = Rates::cnot_uniform(3e-3);
        let r = Rates::uniform(&c15, 0.05, 2e-3, 2e-3, x, zz);
        let a = analyse(&c15, &r).unwrap();
        let m = monte_carlo(&c15, &r, 1_000_000, 11);
        ((m.output_error - a.output_error).abs() / (5.0 * m.output_error_stderr + 0.1 * a.output_error), 0.0)
    });
}
