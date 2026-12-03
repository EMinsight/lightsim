//! Gradient cases of the differentiable layers.

use crate::gaussian::Gaussian;
use crate::linalg::{Rng, factorial, haar_unitary, random_complex};
use crate::{C64, Mat};

use super::Suite;

/// Gradient cases: tape gradients against central finite differences
/// (value = largest error relative to the largest derivative), and the
/// differentiable Gaussian and Fock layers against analytic results.
pub fn diff_cases(s: &mut Suite) {
    use crate::diff::fock::{gate_figures, heralded, recurrence, transition_amplitudes};
    use crate::diff::gaussian::{self as dg, GState};
    use crate::diff::{Tape, Var, check_gradient};
    let fd = |f: &dyn Fn(&Tape, &[Var]) -> crate::Result<Var>, xs: Vec<Mat>, real: Vec<bool>| {
        check_gradient(f, &xs, &real, 1e-6)
            .map(|c| c.max_rel_error)
            .unwrap_or(f64::NAN)
    };
    let mut rng = Rng::new(2026);
    let t_lossy = haar_unitary(3, &mut rng) * C64::new(0.93, 0.0);
    let r0 = Mat::from_element(1, 1, C64::new(0.6, 0.0));
    let a0 = Mat::from_element(1, 1, C64::new(0.2, -0.15));
    // circuit: squeezers (one parametrised), displacement, lossy 3x3 T
    let circuit = |t: &Tape, v: &[Var]| -> crate::Result<GState> {
        let st = GState::vacuum(t, 3);
        let z = t.real(0.0);
        let st = dg::squeeze(t, &st, 0, v[1], z)?;
        let r1 = t.real(0.5);
        let st = dg::squeeze(t, &st, 1, r1, z)?;
        let r2 = t.real(-0.45);
        let st = dg::squeeze(t, &st, 2, r2, z)?;
        let st = dg::displace(t, &st, 2, v[2]);
        dg::passive(t, &st, &[0, 1, 2], v[0], 0.0)
    };
    let xs = vec![t_lossy.clone(), r0.clone(), a0.clone()];
    let rl = vec![false, true, false];
    s.case(
        "gradient",
        "tape: inverse, log det, matrix sqrt, products vs finite differences",
        1e-6,
        || {
            let x = random_complex(3, 3, &mut Rng::new(5));
            let a =
                Mat::identity(3, 3) * C64::new(2.0, 0.0) + &x * x.adjoint() * C64::new(0.2, 0.0);
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let y = t.sqrtm(v[0])?;
                let inv = t.inverse(t.mul(y, v[1]))?;
                let ld = t.logdet(t.add(v[0], t.mul(v[1], t.adjoint(v[1]))))?;
                Ok(t.add(t.re(t.trace(t.mul(inv, t.conj(y)))), t.re(ld)))
            };
            (fd(&f, vec![a, x], vec![false, false]), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: purity and photon numbers through a lossy complex 3x3 T",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let st = circuit(t, v)?;
                let n = dg::mean_photons(t, &st);
                Ok(t.add(dg::purity(t, &st)?, t.re(t.sum(t.hadamard(n, n)))))
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: homodyne-conditioned state and outcome density",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let st = circuit(t, v)?;
                let y = t.rvec(&[0.4, -0.2]);
                let (c, p) = dg::homodyne(t, &st, &[1, 2], &[0.3, 1.1], y)?;
                Ok(t.mul(p, dg::squeezing_db(t, &c, 0, 0.0)))
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: heterodyne-conditioned state and outcome density",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let st = circuit(t, v)?;
                let al = t.complex(C64::new(0.1, 0.3));
                let al = t.reshape(al, 1, 1);
                let (c, p) = dg::heterodyne(t, &st, &[2], al)?;
                Ok(t.mul(p, dg::purity(t, &c)?))
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: Uhlmann fidelity of two mixed states (Banchi et al.)",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let st = dg::reduce(t, &circuit(t, v)?, &[0, 2]);
                let mut g = Gaussian::thermal(&[0.2, 0.3]);
                g.squeeze(0, 0.5, 0.0).displace(1, C64::new(0.1, -0.1));
                dg::fidelity(t, &st, &GState::from_gaussian(t, &g))
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: photon-number probability (loop hafnian) of pattern (2, 1, 1)",
        1e-6,
        || {
            let f = |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                dg::pnr_probability(t, &circuit(t, v)?, &[2, 1, 1])
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "Gaussian: d(squeezing variance)/d(eta) through loss = e^-2r - 1",
        1e-12,
        || {
            let t = Tape::new();
            let st = GState::vacuum(&t, 1);
            let (r, z, eta) = (t.real(0.8), t.real(0.0), t.real(0.7));
            let st = dg::squeeze(&t, &st, 0, r, z).unwrap();
            let st = dg::loss(&t, &st, 0, eta).unwrap();
            let v = dg::quadrature_variance(&t, &st, 0, 0.0);
            (t.grad(v).real(eta), (-1.6f64).exp() - 1.0)
        },
    );
    s.case(
        "fock",
        "Bargmann recurrence: squeezed coherent state vs operator exponentials (1 - |overlap|)",
        1e-12,
        || {
            let d = 80;
            let a = Mat::from_fn(d, d, |i, j| {
                if j == i + 1 {
                    C64::new((j as f64).sqrt(), 0.0)
                } else {
                    C64::new(0.0, 0.0)
                }
            });
            let ad = a.adjoint();
            let z = C64::from_polar(0.6, 0.4);
            let al = C64::new(0.5, -0.3);
            let sop = ((&a * &a) * z.conj() - (&ad * &ad) * z) * C64::new(0.5, 0.0);
            let dop = &ad * al - &a * al.conj();
            let mut vac = Mat::zeros(d, 1);
            vac[(0, 0)] = C64::new(1.0, 0.0);
            let b = (dop.exp() * (sop.exp() * vac)).rows(0, 25).into_owned();
            let t = Tape::new();
            let st = GState::vacuum(&t, 1);
            let (r, ph) = (t.real(0.6), t.real(0.4));
            let st = dg::squeeze(&t, &st, 0, r, ph).unwrap();
            let alv = t.complex(al);
            let st = dg::displace(&t, &st, 0, alv);
            let psi = t.value(crate::diff::fock::fock_ket(&t, &st, &[25]).unwrap());
            let ov = (b.adjoint() * &psi)[(0, 0)].norm() / (b.norm() * psi.norm());
            (1.0 - ov, 0.0)
        },
    );
    s.case(
        "fock",
        "density matrix of a lossy three-mode state: diagonal vs loop-hafnian probabilities",
        1e-12,
        || {
            let t = Tape::new();
            let v: Vec<Var> = xs.iter().map(|x| t.var(x.clone())).collect();
            let st = circuit(&t, &v).unwrap();
            let g = st.to_gaussian(&t);
            let rho = t.value(crate::diff::fock::fock_dm(&t, &st, &[4, 4, 4]).unwrap());
            let mut err: f64 = 0.0;
            for n0 in 0..4 {
                for n1 in 0..4 {
                    for n2 in 0..4 {
                        let f = n0 * 16 + n1 * 4 + n2;
                        err = err.max(
                            (rho[(f, f)].re - g.pnr_probability(&[n0, n1, n2]).unwrap()).abs(),
                        );
                    }
                }
            }
            (err, 0.0)
        },
    );
    s.case(
        "gradient",
        "Bargmann recurrence gradient (lower-index amplitudes) vs finite differences",
        1e-6,
        || {
            let mut rng = Rng::new(8);
            let x = random_complex(3, 3, &mut rng) * C64::new(0.3, 0.0);
            let a = &x + x.transpose();
            let b = random_complex(3, 1, &mut rng) * C64::new(0.5, 0.0);
            let c = Mat::from_element(1, 1, C64::new(0.7, 0.2));
            let w = random_complex(60, 1, &mut rng);
            let f = move |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let sym = t.scale(t.add(v[0], t.transpose(v[0])), C64::new(0.5, 0.0));
                let psi = recurrence(t, sym, v[1], v[2], &[5, 4, 3])?;
                Ok(t.re(t.sum(t.abs2(t.hadamard_const(psi, &w)))))
            };
            (fd(&f, vec![a, b, c], vec![false; 3]), 0.0)
        },
    );
    let tmsv = |r: f64| {
        let t = Tape::new();
        let st = GState::vacuum(&t, 2);
        let (rv, z) = (t.real(r), t.real(0.0));
        let st = dg::two_mode_squeeze(&t, &st, 0, 1, rv, z).unwrap();
        let target = Mat::from_fn(6, 1, |n, _| C64::new(if n == 1 { 1.0 } else { 0.0 }, 0.0));
        let h = heralded(&t, &st, &[(1, 1)], &target, &[6], false).unwrap();
        (
            t.scalar(h.probability).re,
            t.scalar(h.fidelity).re,
            t.grad(h.probability).real(rv),
        )
    };
    let r = 0.4f64;
    let (p, fid, dp) = tmsv(r);
    s.case(
        "fock",
        "heralded single photon from a two-mode squeezer: P = tanh^2 r / cosh^2 r",
        1e-14,
        || (p, r.tanh().powi(2) / r.cosh().powi(2)),
    );
    s.case(
        "fock",
        "heralded single photon from a two-mode squeezer: fidelity with |1> = 1",
        1e-12,
        || (fid, 1.0),
    );
    s.case(
        "gradient",
        "heralded single photon: dP/dr analytic",
        1e-12,
        || {
            (
                dp,
                2.0 * r.sinh() / r.cosh().powi(3) - 4.0 * r.sinh().powi(3) / r.cosh().powi(5),
            )
        },
    );
    s.case(
        "gradient",
        "heralded cat-like state: fidelity x sqrt(probability) wrt lossy T, r, alpha",
        1e-6,
        || {
            let target = {
                let v = Mat::from_fn(8, 1, |n, _| {
                    C64::new(
                        if n % 2 == 0 {
                            1.2f64.powi(n as i32) / factorial(n).sqrt()
                        } else {
                            0.0
                        },
                        0.0,
                    )
                });
                let nrm = v.norm();
                v / C64::new(nrm, 0.0)
            };
            let f = move |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let st = circuit(t, v)?;
                let h = heralded(t, &st, &[(1, 2), (2, 1)], &target, &[8], false)?;
                Ok(t.mul(h.fidelity, t.sqrt(h.probability)))
            };
            (fd(&f, xs.clone(), rl.clone()), 0.0)
        },
    );
    s.case(
        "gradient",
        "post-selected CNOT on a lossy 6-mode T: success and process fidelity",
        1e-6,
        || {
            let tm = haar_unitary(6, &mut Rng::new(17)) * C64::new(0.9, 0.0);
            let basis = |c: usize, x: usize| -> Vec<usize> {
                let mut v = vec![0; 6];
                v[1 + c] = 1;
                v[3 + x] = 1;
                v
            };
            let ins: Vec<Vec<usize>> = (0..4).map(|k| basis(k / 2, k % 2)).collect();
            let mut cnot = Mat::zeros(4, 4);
            for (i, o) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
                cnot[(o, i)] = C64::new(1.0, 0.0);
            }
            let f = move |t: &Tape, v: &[Var]| -> crate::Result<Var> {
                let g = transition_amplitudes(t, v[0], &ins, &ins)?;
                let (p, fid) = gate_figures(t, g, &cnot)?;
                Ok(t.add(t.scale(p, C64::new(3.0, 0.0)), fid))
            };
            (fd(&f, vec![tm], vec![false]), 0.0)
        },
    );
}
