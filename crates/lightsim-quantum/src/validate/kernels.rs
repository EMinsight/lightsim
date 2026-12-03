//! Permanents, hafnians, boson sampling in Fock space and loss.

use crate::circuit::{Circuit, ModeCircuit, Model};
use crate::fock::Ket;
use crate::gaussian::Gaussian;
use crate::hafnian::{
    double_factorial_odd, haf_matchings, haf_schur, haf_traces, hafnian, hafnian_bruteforce,
    loop_hafnian, torontonian, torontonian_direct,
};
use crate::linalg::{Rng, binomial, factorial, haar_unitary, random_complex, random_symmetric};
use crate::permanent::{
    glynn, glynn_parallel, permanent, permanent_bruteforce, permanent_repeated, ryser,
};
use crate::spectral::{Grid, GridCircuit, Photon, Photons};
use crate::{C64, Mat};
use std::f64::consts::PI;

use super::{Suite, rel};

pub(super) fn cases(s: &mut Suite, rng: &mut Rng) {
    // ---------------------------------------------------------- permanents
    for n in [4usize, 6, 8] {
        let a = random_complex(n, n, rng);
        let b = permanent_bruteforce(&a);
        s.case(
            "permanent",
            &format!("Glynn (Gray code) vs sum over permutations, n={n}"),
            1e-10,
            || (rel(glynn(&a), b), 0.0),
        );
        s.case(
            "permanent",
            &format!("Ryser (Gray code) vs sum over permutations, n={n}"),
            1e-10,
            || (rel(ryser(&a), b), 0.0),
        );
    }
    {
        let a = random_complex(20, 20, rng);
        s.case(
            "permanent",
            "multithreaded Glynn vs single-thread Ryser, n=20",
            1e-9,
            || (rel(glynn_parallel(&a, 64), ryser(&a)), 0.0),
        );
    }
    for n in [5usize, 10, 12] {
        s.case(
            "permanent",
            &format!("perm(all-ones n x n) = n!, n={n}"),
            1e-9,
            || {
                (
                    permanent(&Mat::from_element(n, n, C64::new(1.0, 0.0))).re / factorial(n),
                    1.0,
                )
            },
        );
    }
    {
        let a = random_complex(4, 3, rng);
        let rows = [2usize, 0, 1, 1];
        let cols = [1usize, 3, 0];
        let e = crate::permanent::expand(&a, &rows, &cols);
        s.case(
            "permanent",
            "repeated rows/columns without expansion vs expanded",
            1e-10,
            || {
                (
                    rel(
                        permanent_repeated(&a, &rows, &cols),
                        permanent_bruteforce(&e),
                    ),
                    0.0,
                )
            },
        );
    }
    // ------------------------------------------------------------ hafnians
    for n in [3usize, 5, 8] {
        s.case(
            "hafnian",
            &format!("haf(all-ones 2n x 2n) = (2n-1)!!, n={n}"),
            1e-9,
            || {
                (
                    hafnian(&Mat::from_element(2 * n, 2 * n, C64::new(1.0, 0.0))).re
                        / double_factorial_odd(n),
                    1.0,
                )
            },
        );
    }
    for n in [6usize, 10] {
        let a = random_symmetric(n, rng);
        let bf = hafnian_bruteforce(&a, false);
        let bl = hafnian_bruteforce(&a, true);
        s.case(
            "hafnian",
            &format!("eigenvalue-trace hafnian vs sum over perfect matchings, {n}x{n}"),
            1e-9,
            || (rel(hafnian(&a), bf), 0.0),
        );
        s.case(
            "hafnian",
            &format!("loop hafnian vs sum over matchings with loops, {n}x{n}"),
            1e-9,
            || (rel(loop_hafnian(&a), bl), 0.0),
        );
    }
    {
        let b = random_complex(6, 6, rng);
        let mut a = Mat::zeros(12, 12);
        a.view_mut((0, 6), (6, 6)).copy_from(&b);
        a.view_mut((6, 0), (6, 6)).copy_from(&b.transpose());
        s.case(
            "hafnian",
            "haf([[0, B], [B^T, 0]]) = perm(B), 6x6",
            1e-9,
            || (rel(hafnian(&a), permanent(&b)), 0.0),
        );
    }
    // --------------------------------------------------- boson sampling (Fock)
    {
        let mut c = ModeCircuit::new(2);
        c.bs(0, 1, 0.5);
        let u = c.transfer(0.0).unwrap();
        s.case(
            "fock",
            "Hong-Ou-Mandel: P(1,1) through a 50:50 coupler = 0",
            1e-14,
            || (crate::fock::probability(&u, &[1, 1], &[1, 1]), 0.0),
        );
        s.case("fock", "Hong-Ou-Mandel: P(2,0) = 1/2", 1e-14, || {
            (crate::fock::probability(&u, &[1, 1], &[2, 0]), 0.5)
        });
        for r in [0.2f64, 0.7] {
            let mut c2 = ModeCircuit::new(2);
            c2.bs(0, 1, r);
            let u2 = c2.transfer(0.0).unwrap();
            s.case(
                "fock",
                &format!("coincidence (1-2R)^2 for reflectivity R={r}"),
                1e-14,
                || {
                    (
                        crate::fock::probability(&u2, &[1, 1], &[1, 1]),
                        (1.0 - 2.0 * r).powi(2),
                    )
                },
            );
        }
    }
    {
        // Fourier suppression law (Tichy et al., PRL 104, 220405 (2010)): N photons in
        // the cyclic input of an N-mode Fourier interferometer; outputs with
        // sum_j j*t_j != 0 mod N are forbidden
        let n = 4usize;
        let f = Mat::from_fn(n, n, |j, k| {
            C64::from_polar(
                1.0 / (n as f64).sqrt(),
                2.0 * PI * (j * k) as f64 / n as f64,
            )
        });
        let d = crate::fock::distribution(&f, &[1, 1, 1, 1], 0.0).unwrap();
        let forbidden: f64 = d
            .iter()
            .filter(|(t, _)| t.iter().enumerate().map(|(j, &k)| j * k).sum::<usize>() % n != 0)
            .map(|x| x.1)
            .sum();
        s.case(
            "fock",
            "Fourier suppression law, 4 photons in a 4-mode DFT: forbidden weight",
            1e-12,
            || (forbidden, 0.0),
        );
        let tot: f64 = d.iter().map(|x| x.1).sum();
        s.case(
            "fock",
            "4-photon output distribution sums to 1",
            1e-12,
            || (tot, 1.0),
        );
    }
    {
        // boson sampling probabilities of a 3-photon Haar interferometer vs direct sums
        let u = haar_unitary(5, rng);
        let d = crate::fock::distribution(&u, &[1, 1, 1, 0, 0], 0.0).unwrap();
        let (t, p) = d
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap()
            .clone();
        let rows: Vec<usize> = t
            .iter()
            .enumerate()
            .flat_map(|(i, &k)| std::iter::repeat_n(i, k))
            .collect();
        let sub = crate::linalg::submatrix(&u, &rows, &[0, 1, 2]);
        let pref: f64 = t.iter().map(|&k| factorial(k)).product();
        s.case(
            "fock",
            "3 photons in a 5-mode Haar interferometer: most likely outcome vs |perm|^2/prod t!",
            1e-12,
            || (p, permanent_bruteforce(&sub).norm_sqr() / pref),
        );
    }
    {
        // distinguishable photons: classical probability = perm(|U|^2) / prod t!
        let u = haar_unitary(3, rng);
        let ph = Photons::from_gram(&[0, 1, 2], &Mat::identity(3, 3)).unwrap();
        let gc = GridCircuit::from_mats(vec![u.clone(); 3]).unwrap();
        let p = crate::spectral::probability(&ph, &gc, &[1, 1, 1]).unwrap();
        let abs2 = u.map(|z| C64::new(z.norm_sqr(), 0.0));
        s.case(
            "distinguishability",
            "fully distinguishable photons: P(1,1,1) = perm(|U|^2)",
            1e-12,
            || (p, permanent(&abs2).re),
        );
        let x = 0.49f64;
        let g = Mat::from_row_slice(
            2,
            2,
            &[
                C64::new(1.0, 0.0),
                C64::new(x.sqrt(), 0.0),
                C64::new(x.sqrt(), 0.0),
                C64::new(1.0, 0.0),
            ],
        );
        let ph2 = Photons::from_gram(&[0, 1], &g).unwrap();
        let mut c = ModeCircuit::new(2);
        c.bs(0, 1, 0.5);
        let gc2 = GridCircuit::from_mats(vec![c.transfer(0.0).unwrap(); 2]).unwrap();
        s.case(
            "distinguishability",
            "two photons with overlap |<a|b>|^2 = 0.49: P_c = (1 - 0.49)/2",
            1e-12,
            || {
                (
                    crate::spectral::probability(&ph2, &gc2, &[1, 1]).unwrap(),
                    (1.0 - x) / 2.0,
                )
            },
        );
    }
    {
        let f0 = 1.934e14;
        let sigma = 40e9;
        let grid = Grid::uniform(f0, 16.0 * sigma, 401);
        let mut c = ModeCircuit::new(2);
        c.bs(0, 1, 0.5);
        let gc = GridCircuit::new(&Circuit::Modes(c), &grid, f0).unwrap();
        for tau in [2e-12, 5e-12] {
            let a = Photon::gaussian(0, &grid, f0, sigma, 0.0);
            let b = Photon::gaussian(1, &grid, f0, sigma, tau);
            let h = crate::spectral::hom(&grid, &a, &b, &gc).unwrap();
            let x = 2.0 * PI * sigma * tau;
            s.case("distinguishability", &format!("HOM dip of Gaussian packets at delay {:.0} ps: 1/2(1 - exp(-(2 pi sigma tau)^2))", tau * 1e12), 1e-9, || (h.coincidence, 0.5 * (1.0 - (-x * x).exp())));
        }
        // frequency-dependent coupler: visibility of identical photons = average of 2RT/(R^2+T^2)? exact for a narrow packet
        let model = Model::BeamSplitter {
            cross: 0.3,
            loss_db: 0.0,
            dcross_df: 0.0,
            f0,
        };
        let mut c2 = ModeCircuit::new(2);
        c2.add(&[0, 1], model);
        let gc2 = GridCircuit::new(&Circuit::Modes(c2), &grid, f0).unwrap();
        let a = Photon::gaussian(0, &grid, f0, sigma, 0.0);
        let b = Photon::gaussian(1, &grid, f0, sigma, 0.0);
        let h = crate::spectral::hom(&grid, &a, &b, &gc2).unwrap();
        s.case(
            "distinguishability",
            "HOM visibility through a 30:70 coupler = 2RT/(R^2+T^2)",
            1e-12,
            || (h.visibility, 2.0 * 0.3 * 0.7 / (0.09 + 0.49)),
        );
    }
    // ------------------------------------------------------------- loss
    {
        let eta = 0.6f64;
        let t = Mat::from_element(1, 1, C64::new(eta.sqrt(), 0.0));
        let d = crate::fock::distribution(&t, &[4], 0.0).unwrap();
        let worst = d
            .iter()
            .map(|(c, p)| {
                (p - binomial(4, c[0]) * eta.powi(c[0] as i32) * (1.0 - eta).powi(4 - c[0] as i32))
                    .abs()
            })
            .fold(0.0, f64::max);
        s.case(
            "loss",
            "pure loss on |4>: binomial photon-number distribution",
            1e-12,
            || (worst, 0.0),
        );
        let u = haar_unitary(4, rng) * C64::new(0.8, 0.0);
        let dl = crate::linalg::dilate(&u).unwrap();
        s.case(
            "loss",
            "Halmos dilation of a lossy 4x4 matrix is unitary",
            1e-10,
            || (crate::linalg::unitarity_error(&dl), 0.0),
        );
        let rho = crate::fock::evolve(&u, &Ket::basis(&[1, 1, 0, 0]).density()).unwrap();
        s.case(
            "loss",
            "lossy evolution keeps trace 1 (lost photons traced out)",
            1e-12,
            || (rho.trace(), 1.0),
        );
        let mut g = Gaussian::vacuum(1);
        g.squeeze(0, 0.8, 0.0);
        g.loss(0, 0.7);
        s.case(
            "loss",
            "squeezed vacuum through loss: Var(x) = eta e^{-2r} + 1 - eta",
            1e-12,
            || (g.cov[(0, 0)], 0.7 * (-1.6f64).exp() + 0.3),
        );
    }
    // ----------------------------------------- fast paths against references
    // (own generator: the cases above keep their inputs)
    {
        let mut r2 = Rng::new(77);
        for (n, loops) in [(18usize, false), (18, true), (24, false), (24, true)] {
            let mut a = random_symmetric(n, &mut r2);
            if !loops {
                for i in 0..n {
                    a[(i, i)] = C64::new(0.0, 0.0);
                }
            }
            let what = if loops { "loop hafnian" } else { "hafnian" };
            s.case(
                "hafnian",
                &format!("{what}: Schur recursion vs sum over matchings, {n}x{n}"),
                1e-9,
                || (rel(haf_schur(&a, loops), haf_matchings(&a, loops)), 0.0),
            );
        }
        for loops in [false, true] {
            let a = random_symmetric(28, &mut r2);
            let what = if loops { "loop hafnian" } else { "hafnian" };
            s.case(
                "hafnian",
                &format!("{what}: Schur recursion vs eigenvalue traces, 28x28"),
                1e-8,
                || (rel(haf_schur(&a, loops), haf_traces(&a, loops, true)), 0.0),
            );
        }
        let x = random_complex(24, 24, &mut r2);
        let h = &x * x.adjoint();
        let o = h.clone() * C64::new(0.7 / h.norm(), 0.0);
        // the alternating sum cancels: the difference is measured against
        // the sum of |terms| (its rounding scale), not against the result
        s.case(
            "hafnian",
            "torontonian: recursive LU vs one determinant per subset, 12 modes (vs sum of |terms|)",
            1e-12,
            || {
                let m = 12;
                let scale: f64 = (0u64..1 << m)
                    .map(|mask| {
                        let idx: Vec<usize> = (0..m)
                            .filter(|&i| (mask >> i) & 1 == 1)
                            .flat_map(|i| [2 * i, 2 * i + 1])
                            .collect();
                        let sub = crate::linalg::submatrix(&o, &idx, &idx);
                        let id = Mat::identity(idx.len(), idx.len());
                        1.0 / crate::linalg::det(&(id - sub)).norm().sqrt()
                    })
                    .sum();
                (
                    (torontonian(&o) - torontonian_direct(&o)).norm() / scale,
                    0.0,
                )
            },
        );
        let a = random_complex(8, 8, &mut r2) * C64::new(0.5, 0.0);
        let (rows, cols) = ([3usize, 3, 2, 3, 3, 3, 2, 3], [2usize, 3, 3, 3, 2, 3, 3, 3]);
        s.case(
            "permanent",
            "repeated rows: Glynn over multiplicities vs expanded 22x22",
            1e-9,
            || {
                (
                    rel(
                        permanent_repeated(&a, &rows, &cols),
                        permanent(&crate::permanent::expand(&a, &rows, &cols)),
                    ),
                    0.0,
                )
            },
        );
    }
}
