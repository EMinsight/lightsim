//! The GPU validation cases of both GPU backends (CUDA and portable), on
//! any [`GpuDevice`]: every GPU result against the CPU reference, with the
//! same inputs drawn in the same order from the same generator.

use super::Suite;
use crate::device::{GpuDevice, GpuRecurrence, distribution, pnr_probabilities};
use crate::{C64, Mat};
use anyhow::{Result, anyhow};
use std::rc::Rc;

/// A lossy heralded-state figure of merit (fidelity x sqrt(probability)) and
/// its gradient with respect to the transfer matrix, through whatever
/// recurrence backend is registered on this thread.
pub fn heralded_value_and_grad(
    m: usize,
    herald: &[(usize, usize)],
    cut: usize,
    seed: u64,
) -> crate::Result<(f64, Mat)> {
    use crate::diff::Tape;
    use crate::diff::fock::heralded;
    use crate::diff::gaussian::{GState, passive, squeeze};
    let mut rng = crate::linalg::Rng::new(seed);
    let u = crate::linalg::haar_unitary(m, &mut rng) * C64::new(0.9f64.sqrt(), 0.0);
    let target = Mat::from_fn(cut, 1, |n, _| {
        C64::new(
            if n % 2 == 0 {
                1.0 / (1.0 + n as f64)
            } else {
                0.0
            },
            0.0,
        )
    });
    let target = &target / C64::new(target.norm(), 0.0);
    let t = Tape::new();
    let tm = t.var(u);
    let mut st = GState::vacuum(&t, m);
    for i in 0..m {
        let (r, z) = (t.real(0.9 - 0.15 * i as f64), t.real(0.0));
        st = squeeze(&t, &st, i, r, z)?;
    }
    let st = passive(&t, &st, &(0..m).collect::<Vec<_>>(), tm, 0.0)?;
    let h = heralded(&t, &st, herald, &target, &[cut], false)?;
    let f = t.mul(h.fidelity, t.sqrt(h.probability));
    let g = t.grad(f).wrt(tm);
    Ok((t.scalar(f).re, g))
}

/// The GPU cases on `gpu`, under the group `tag`. Tolerances are the f64
/// ones times `k`; `scaled` (empty, or `"; tol x K for <precision>"`) is
/// added to the case names when they are scaled.
pub fn gpu_cases<G: GpuDevice + 'static>(
    s: &mut Suite,
    gpu: &Rc<G>,
    tag: &str,
    k: f64,
    scaled: &str,
) -> Result<()> {
    use crate::linalg::{Rng, haar_unitary, random_complex};
    let tol = |t: f64| t * k;
    let tag = tag.to_string();
    let mut rng = Rng::new(99);
    // batched repeated-row permanents against the CPU
    {
        let items: Vec<(Mat, Vec<usize>, Vec<usize>)> = (0..32)
            .map(|t| {
                let a = random_complex(8, 8, &mut rng) * C64::new(0.5, 0.0);
                let r: Vec<usize> = (0..8).map(|i| 1 + (i + t) % 4).collect();
                let c: Vec<usize> = (0..8).map(|j| r[(j + 3 * t + 1) % 8]).collect();
                (a, r, c)
            })
            .collect();
        let g = gpu.permanent_repeated_batch(&items)?;
        let err = items
            .iter()
            .zip(&g)
            .map(|((a, r, c), v)| {
                let cpu = crate::permanent::permanent_repeated(a, r, c);
                (v - cpu).norm() / cpu.norm()
            })
            .fold(0.0, f64::max);
        s.case(&tag, &format!("batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference{scaled})"), tol(1e-9), || (err, 0.0));
    }
    // photon-number probabilities of a displaced lossy (mixed) and pure state
    for eta in [0.9f64, 1.0] {
        let m = 8;
        let u = haar_unitary(m, &mut rng);
        let mut st = crate::gaussian::Gaussian::vacuum(m);
        for i in 0..m {
            st.squeeze(i, 0.3 + 0.05 * i as f64, 0.0);
        }
        st.passive(&(0..m).collect::<Vec<_>>(), &u, 0.0)?;
        if eta < 1.0 {
            for i in 0..m {
                st.loss(i, eta);
            }
        }
        for i in 0..m {
            st.displace(i, C64::new(0.05, 0.02 * i as f64));
        }
        let pats: Vec<Vec<usize>> = (0..40)
            .map(|t| (0..m).map(|i| (i * 7 + t * 3) % 3).collect())
            .collect();
        let gp = pnr_probabilities(&**gpu, &st, &pats)?;
        let cp = st.pnr_probabilities(&pats)?;
        let err = gp
            .iter()
            .zip(&cp)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-300))
            .fold(0.0, f64::max);
        let what = if eta < 1.0 { "lossy (mixed)" } else { "pure" };
        s.case(&tag, &format!("40 photon-number probabilities of a displaced {what} 8-mode state: GPU vs CPU (largest relative difference{scaled})"), tol(1e-11), || (err, 0.0));
    }
    // batched exact hafnians against the CPU's sum over matchings
    for (n, loops) in [
        (12usize, false),
        (16, false),
        (16, true),
        (15, true),
        (20, true),
    ] {
        let mats: Vec<Mat> = (0..16)
            .map(|_| {
                let x = random_complex(n, n, &mut rng);
                &x + x.transpose()
            })
            .collect();
        let g = gpu.hafnian_batch(&mats, loops)?;
        let err = mats
            .iter()
            .zip(&g)
            .map(|(m, v)| {
                let c = crate::hafnian::hafnian_with(
                    m,
                    loops,
                    crate::hafnian::HafnianMethod::Matchings,
                );
                (v - c).norm() / c.norm()
            })
            .fold(0.0, f64::max);
        let what = if loops { "loop hafnians" } else { "hafnians" };
        s.case(&tag, &format!("batch of 16 {what} {n}x{n}: GPU sum over matchings vs CPU (largest relative difference{scaled})"), tol(1e-12), || (err, 0.0));
    }
    // positive matrices (Glynn's and Ryser's sums still cancel)
    for n in [8usize, 16, 24, 28] {
        let a = Mat::from_fn(n, n, |_, _| C64::new(rng.uniform(), 0.0));
        let gl = crate::permanent::glynn_parallel(&a, 256);
        let ry = crate::permanent::ryser(&a);
        let spread = (ry - gl).norm() / gl.norm();
        let g = gpu.permanent(&a)?;
        let t = tol((10.0 * spread).max(1e-13));
        s.case(&tag, &format!("chunked Glynn permanent of a positive {n}x{n} matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread {spread:.1e}{scaled})"), t, || ((g - gl).norm() / gl.norm(), 0.0));
    }
    // random complex matrices: heavy cancellation; tolerance from the CPU's Glynn-Ryser spread
    for n in [4usize, 8, 12, 16, 20, 24] {
        let a = random_complex(n, n, &mut rng);
        let ry = crate::permanent::ryser(&a);
        let gl = crate::permanent::glynn_parallel(&a, 256);
        let spread = (ry - gl).norm() / gl.norm();
        let g = gpu.permanent(&a)?;
        let t = tol((10.0 * spread).max(1e-13));
        s.case(&tag, &format!("chunked Glynn permanent of a complex Gaussian {n}x{n} matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread {spread:.1e}{scaled})"), t, || ((g - gl).norm() / gl.norm(), 0.0));
    }
    {
        let ones = Mat::from_element(20, 20, C64::new(1.0, 0.0));
        let g = gpu.permanent(&ones)?;
        s.case(
            &tag,
            &format!("perm(all-ones 20 x 20) = 20!{}", paren(scaled)),
            tol(1e-9),
            || (g.re / crate::linalg::factorial(20), 1.0),
        );
    }
    {
        let mats: Vec<Mat> = (0..1000)
            .map(|_| random_complex(10, 10, &mut rng))
            .collect();
        let g = gpu.permanent_batch(&mats)?;
        let worst = mats
            .iter()
            .zip(&g)
            .map(|(m, p)| (crate::permanent::glynn(m) - p).norm() / p.norm())
            .fold(0.0, f64::max);
        s.case(
            &tag,
            &format!(
                "batched permanents (1000 of 10 x 10) vs CPU, worst relative error{}",
                paren(scaled)
            ),
            tol(1e-11),
            || (worst, 0.0),
        );
    }
    {
        let u = haar_unitary(10, &mut rng);
        let inp = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
        let dg = distribution(&**gpu, &u, &inp, 1 << 16)?;
        let dc = crate::fock::distribution(&u, &inp, -1.0).map_err(|e| anyhow!("{e}"))?;
        let mut worst: f64 = 0.0;
        for ((tg, pg), (tc, pc)) in dg.iter().zip(&dc) {
            assert_eq!(tg, tc);
            worst = worst.max((pg - pc).abs());
        }
        let tot: f64 = dg.iter().map(|x| x.1).sum();
        s.case(&tag, &format!("5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error{}", paren(scaled)), tol(1e-13), || (worst, 0.0));
        s.case(
            &tag,
            &format!("GPU 5-photon distribution sums to 1{}", paren(scaled)),
            tol(1e-11),
            || (tot, 1.0),
        );
    }
    {
        let u = haar_unitary(12, &mut rng);
        let inp = [1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0];
        let pg = gpu.slos_probabilities(&u, &inp)?;
        let pc = crate::fock::slos_probabilities(&u, &inp);
        let worst = pg
            .iter()
            .zip(&pc)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        s.case(&tag, &format!("GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error{}", paren(scaled)), tol(1e-14), || (worst, 0.0));
        let u2 = haar_unitary(8, &mut rng);
        let inp2 = [2, 0, 1, 0, 0, 3, 0, 0];
        let pg2 = gpu.slos_probabilities(&u2, &inp2)?;
        let ref2 =
            crate::fock::distribution_permanents(&u2, &inp2, -1.0).map_err(|e| anyhow!("{e}"))?;
        let cfg = crate::fock::configs_ranked(8, 6, &crate::fock::binom_table(15));
        let worst2 = ref2
            .iter()
            .map(|(c, p)| (pg2[cfg.iter().position(|x| x == c).unwrap()] - p).abs())
            .fold(0.0, f64::max);
        s.case(&tag, &format!("GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error{}", paren(scaled)), tol(1e-14), || (worst2, 0.0));
    }
    // Bargmann recurrence: a 6-dimensional box (a 3-mode density matrix) against the CPU
    {
        use crate::diff::Tape;
        let d = 6;
        let x = random_complex(d, d, &mut rng) * C64::new(0.25, 0.0);
        let a = &x + x.transpose();
        let b: Vec<C64> = (0..d)
            .map(|_| C64::new(rng.normal() * 0.3, rng.normal() * 0.3))
            .collect();
        let c = C64::new(0.6, 0.1);
        let cut = [6usize, 5, 4, 6, 5, 4];
        let total: usize = cut.iter().product();
        let t = Tape::new();
        let (av, bv, cv) = (
            t.var(a.clone()),
            t.var(Mat::from_column_slice(d, 1, &b)),
            t.var(Mat::from_element(1, 1, c)),
        );
        let cpu = t.value(
            crate::diff::fock::recurrence(&t, av, bv, cv, &cut).map_err(|e| anyhow!("{e}"))?,
        );
        let all: Vec<usize> = (0..total).collect();
        let run = gpu.recurrence(&a, &b, c, &cut, &all)?;
        let values = G::run_values(&run);
        let scale = cpu.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let worst = values
            .iter()
            .zip(cpu.iter())
            .map(|(g, h)| (g - h).norm())
            .fold(0.0, f64::max)
            / scale;
        s.case(&tag, &format!("GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude{}", paren(scaled)), tol(1e-13), || (worst, 0.0));
    }
    // value and gradient of a lossy heralded figure of merit, GPU backend against CPU
    {
        let herald = [(1usize, 2usize), (2, 3)];
        crate::diff::fock::set_recurrence_backend(None, 0);
        let (vc, gc) = heralded_value_and_grad(3, &herald, 12, 5).map_err(|e| anyhow!("{e}"))?;
        crate::diff::fock::set_recurrence_backend(Some(Rc::new(GpuRecurrence(gpu.clone()))), 0);
        let res = heralded_value_and_grad(3, &herald, 12, 5);
        crate::diff::fock::set_recurrence_backend(None, 0);
        let (vg, gg) = res.map_err(|e| anyhow!("{e}"))?;
        s.case(&tag, &format!("heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative{}", paren(scaled)), tol(1e-12), || ((vg - vc).abs() / vc.abs(), 0.0));
        let gerr = (&gg - &gc).norm() / gc.norm();
        s.case(
            &tag,
            &format!(
                "its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative{}",
                paren(scaled)
            ),
            tol(1e-11),
            || (gerr, 0.0),
        );
    }
    Ok(())
}

/// `" (x)"` from `"; x"` (empty stays empty).
fn paren(scaled: &str) -> String {
    if scaled.is_empty() {
        String::new()
    } else {
        format!(" ({})", &scaled[2..])
    }
}
