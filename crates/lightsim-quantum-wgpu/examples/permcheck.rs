//! One large permanent on the GPU against the CPU (diagnosis):
//! `cargo run --release -p lightsim-quantum-wgpu --example permcheck [DEVICE] [N]`;
//! `REPS` (default 1) repeats the GPU evaluation.
fn main() -> anyhow::Result<()> {
    let dev = std::env::args().nth(1).unwrap_or("metal:0".into());
    let n: usize = std::env::args()
        .nth(2)
        .map(|v| v.parse().unwrap())
        .unwrap_or(30);
    let g = lightsim_quantum_wgpu::Gpu::open(&dev)?;
    let mut rng = lightsim_quantum::linalg::Rng::new(7);
    let m = lightsim_quantum::linalg::random_complex(n, n, &mut rng);
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut p = lightsim_quantum::C64::new(0.0, 0.0);
    let mut tg = 0.0;
    for k in 0..reps {
        let t = std::time::Instant::now();
        p = g.permanent(&m)?;
        tg = t.elapsed().as_secs_f64();
        if reps > 1 {
            println!("  call {k}: {tg:.3} s");
        }
    }
    let t = std::time::Instant::now();
    let c = lightsim_quantum::permanent::glynn_parallel(&m, 256);
    let tc = t.elapsed().as_secs_f64();
    println!(
        "n={n}: GPU {p} ({tg:.3} s), CPU {c} ({tc:.3} s), relative difference {:.2e}",
        (p - c).norm() / c.norm()
    );
    Ok(())
}
