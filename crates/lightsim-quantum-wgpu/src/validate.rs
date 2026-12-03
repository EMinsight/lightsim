//! Validation cases and benchmark rows of the portable backend. The cases
//! are those of both GPU backends ([`lightsim_quantum::validate::gpu`]),
//! after the double-single self-test; every GPU result against the CPU
//! reference.
//!
//! Tolerances: in f64 the CUDA backend's; in double-single they are scaled
//! by the ratio of the unit roundoffs (2^-48 / 2^-53 = 32), so a case passes
//! when the double-single error stays within what the f64 tolerance allows
//! for f64 arithmetic, rescaled to ~48 significant bits. Every case reports
//! its measured error against the CPU.

use crate::{DeviceSpec, Gpu, Precision};
use anyhow::{Result, anyhow};
use lightsim_quantum::validate::Suite;
use lightsim_quantum::validate::gpu::heralded_value_and_grad;

/// GPU validation cases of the portable backend on one device.
pub fn validate_cases(s: &mut Suite, spec: &DeviceSpec) -> Result<()> {
    let gpu = std::rc::Rc::new(Gpu::new(spec)?);
    let prec = gpu.precision();
    let k = prec.unit_roundoff() / Precision::F64.unit_roundoff();
    let scaled = if prec == Precision::F64 {
        String::new()
    } else {
        format!("; tol x {k:.0} for {}", prec.name())
    };
    let tag = format!("gpu ({})", gpu.name);
    if prec == Precision::Ds {
        let t = gpu.selftest()?;
        s.case(
            &tag,
            &format!(
                "double-single self-test: inexact TwoSum / TwoProd results on the device (of {})",
                2 * t.cases
            ),
            0.0,
            || (t.inexact as f64, 0.0),
        );
        s.case(&tag, "double-single self-test: largest relative error of sums and products, in units of 2^-48", 8.0, || (t.ds_error / prec.unit_roundoff(), 0.0));
    }
    lightsim_quantum::validate::gpu::gpu_cases(s, &gpu, &tag, k, &scaled)
}

/// "f32", "f64" or "ds" for a rate kernel.
fn rate_name(k: &str) -> &'static str {
    match k {
        "fma_rate_sp" => "f32",
        "fma_rate_dp" => "f64",
        _ => "ds",
    }
}

/// Threads of the CPU reference timings (the global rayon pool).
fn rayon_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// GPU benchmark rows of the portable backend (the CUDA bench's kernels).
pub fn bench(rows: &mut Vec<serde_json::Value>, spec: &DeviceSpec, quick: bool) -> Result<()> {
    use lightsim_quantum::linalg::{Rng, haar_unitary, random_complex};
    let gpu = Gpu::new(spec)?;
    let prec = gpu.precision().name();
    let mut rng = Rng::new(7);
    // warm-up (pipeline creation)
    gpu.permanent(&random_complex(8, 8, &mut rng))?;
    let rates = gpu.fma_rates()?;
    println!(
        "peak FMA rate: {} ({})",
        rates
            .iter()
            .map(|(k, r)| format!("{} {:.3} Tflop/s", rate_name(k), r * 1e-12))
            .collect::<Vec<_>>()
            .join(", "),
        gpu.name
    );
    let mut row = serde_json::json!({"kernel": "fma_rate", "gpu": gpu.name, "precision": prec});
    for (k, r) in &rates {
        row[format!("{}_flops", rate_name(k))] = serde_json::json!(r);
    }
    rows.push(row);
    let sizes: Vec<usize> = if quick {
        vec![10, 16, 20]
    } else {
        vec![10, 16, 20, 24, 26, 28, 30, 32]
    };
    for &n in &sizes {
        let m = random_complex(n, n, &mut rng);
        let reps = if n <= 24 { 5 } else { 2 };
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            std::hint::black_box(gpu.permanent(&m)?);
            best = best.min(t.elapsed().as_secs_f64());
        }
        // the CPU on all threads, same matrix (up to n = 28)
        let cpu = (n <= 28).then(|| {
            let threads = rayon_threads();
            let mut b = f64::INFINITY;
            for _ in 0..reps.min(3) {
                let t = std::time::Instant::now();
                std::hint::black_box(lightsim_quantum::permanent::glynn_parallel(&m, threads * 8));
                b = b.min(t.elapsed().as_secs_f64());
            }
            b
        });
        println!(
            "GPU permanent n={n:>2}: {best:.4e} s ({}), CPU {}",
            gpu.name,
            cpu.map(|c| format!("{c:.4e} s")).unwrap_or("-".into())
        );
        rows.push(serde_json::json!({"kernel": "permanent", "n": n, "gpu_s": best, "cpu_threads_s": cpu, "gpu": gpu.name, "precision": prec}));
    }
    for &(np, nm) in if quick {
        &[(4usize, 8usize)][..]
    } else {
        &[(4, 8), (5, 10), (6, 12), (7, 14), (8, 16)][..]
    } {
        let u = haar_unitary(nm, &mut rng);
        let mut s = vec![0usize; nm];
        for k in 0..np {
            s[k] = 1;
        }
        let mut best = f64::INFINITY;
        for _ in 0..2 {
            let t = std::time::Instant::now();
            std::hint::black_box(gpu.distribution(&u, &s, 1 << 20)?);
            best = best.min(t.elapsed().as_secs_f64());
        }
        let tc = std::time::Instant::now();
        std::hint::black_box(
            lightsim_quantum::fock::distribution_permanents(&u, &s, 0.0)
                .map_err(|e| anyhow!("{e}"))?,
        );
        let cpu = tc.elapsed().as_secs_f64();
        println!(
            "GPU full distribution {np} photons / {nm} modes (permanents): {best:.4e} s (CPU permanents {cpu:.4e} s)"
        );
        rows.push(serde_json::json!({"kernel": "distribution", "photons": np, "modes": nm, "gpu_permanents_s": best, "cpu_permanents_s": cpu, "gpu": gpu.name, "precision": prec}));
    }
    let slos_sizes: &[(usize, usize)] = if quick {
        &[(6, 12)]
    } else {
        &[(6, 12), (8, 16), (10, 20), (11, 22), (12, 24)]
    };
    for &(np, nm) in slos_sizes {
        let u = haar_unitary(nm, &mut rng);
        let mut s = vec![0usize; nm];
        for k in 0..np {
            s[k] = 1;
        }
        let mut best = f64::INFINITY;
        let mut tot = 0.0;
        let mut res = Ok(());
        for _ in 0..2 {
            let t = std::time::Instant::now();
            match gpu.slos_probabilities(&u, &s) {
                Ok(p) => {
                    best = best.min(t.elapsed().as_secs_f64());
                    tot = p.iter().sum::<f64>();
                }
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        let tc = std::time::Instant::now();
        let pc = lightsim_quantum::fock::slos_probabilities(&u, &s);
        let cpu = tc.elapsed().as_secs_f64();
        let _ = pc;
        match res {
            Ok(()) => {
                println!(
                    "GPU SLOS {np} photons / {nm} modes: {best:.4e} s (CPU SLOS {cpu:.4e} s), total probability {tot:.12}"
                );
                rows.push(serde_json::json!({"kernel": "slos", "photons": np, "modes": nm, "gpu_s": best, "cpu_threads_s": cpu, "total_probability": tot, "gpu": gpu.name, "precision": prec}));
            }
            Err(e) => {
                println!(
                    "GPU SLOS {np} photons / {nm} modes: not run ({e}) (CPU SLOS {cpu:.4e} s)"
                );
                rows.push(serde_json::json!({"kernel": "slos", "photons": np, "modes": nm, "gpu_s": null, "gpu_error": e.to_string(), "cpu_threads_s": cpu, "gpu": gpu.name, "precision": prec}));
            }
        }
    }
    type Case = (usize, Vec<(usize, usize)>, usize);
    let cases: Vec<Case> = if quick {
        vec![(3, vec![(1, 5), (2, 7)], 40)]
    } else {
        vec![
            (3, vec![(1, 5), (2, 7)], 40),
            (4, vec![(1, 3), (2, 3), (3, 4)], 30),
            (3, vec![(1, 8), (2, 8)], 60),
            (4, vec![(1, 5), (2, 5), (3, 6)], 30),
            (4, vec![(1, 5), (2, 5), (3, 7)], 60),
        ]
    };
    let gpu_rc = std::rc::Rc::new(gpu);
    for (m, herald, cut) in cases {
        let amps: usize = {
            let box_: usize = cut * herald.iter().map(|h| h.1 + 1).product::<usize>();
            box_ * box_
        };
        let mut times = vec![];
        let mut errs = vec![];
        for backend in [true, false] {
            lightsim_quantum::diff::fock::set_recurrence_backend(
                if backend {
                    Some(std::rc::Rc::new(lightsim_quantum::device::GpuRecurrence(
                        gpu_rc.clone(),
                    )))
                } else {
                    None
                },
                0,
            );
            if !backend && amps > lightsim_quantum::diff::fock::MAX_AMPLITUDES {
                times.push(None);
                continue;
            }
            let t1 = std::time::Instant::now();
            let _ = heralded_value_and_grad(m, &herald, cut, 3);
            let first = t1.elapsed().as_secs_f64();
            let tt = std::time::Instant::now();
            let r = heralded_value_and_grad(m, &herald, cut, 3);
            if let Err(e) = &r {
                errs.push(e.to_string());
            }
            times.push(r.ok().map(|_| (tt.elapsed().as_secs_f64(), first)));
        }
        lightsim_quantum::diff::fock::set_recurrence_backend(None, 0);
        let hs: Vec<usize> = herald.iter().map(|h| h.1).collect();
        println!(
            "heralded value+gradient, {m} modes, heralds {hs:?}, signal cutoff {cut} ({amps} amplitudes): GPU {:?} s, CPU {:?} s (time, first call){}",
            times[0],
            times[1],
            if errs.is_empty() {
                String::new()
            } else {
                format!(" [{}]", errs.join("; "))
            }
        );
        rows.push(serde_json::json!({"kernel": "heralded_gradient", "modes": m, "herald": hs, "signal_cutoff": cut, "amplitudes": amps,
            "gpu_s": times[0].map(|x| x.0), "gpu_first_s": times[0].map(|x| x.1),
            "cpu_threads_s": times[1].map(|x| x.0), "cpu_first_s": times[1].map(|x| x.1), "gpu": gpu_rc.name, "precision": prec, "errors": errs}));
    }
    Ok(())
}
