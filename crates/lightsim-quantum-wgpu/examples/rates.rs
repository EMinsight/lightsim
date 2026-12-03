//! Peak multiply-add rates of a device and a few permanent and SLOS timings
//! (diagnosis): `cargo run --release -p lightsim-quantum-wgpu --example rates
//! [DEVICE]`; `SIZES=20,24,26` (the default) sets the permanent sizes.
fn main() -> anyhow::Result<()> {
    let dev = std::env::args().nth(1).unwrap_or("metal:0".into());
    let spec = lightsim_quantum_wgpu::DeviceSpec::parse(&dev).unwrap()?;
    let g = lightsim_quantum_wgpu::Gpu::new_unchecked(&spec)?;
    for (k, r) in g.fma_rates()? {
        println!("{} {k}: {:.3} Tflop/s", g.name, r * 1e-12);
    }
    let mut rng = lightsim_quantum::linalg::Rng::new(7);
    let sizes: Vec<usize> = std::env::var("SIZES")
        .ok()
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![20, 24, 26]);
    for n in sizes {
        let m = lightsim_quantum::linalg::random_complex(n, n, &mut rng);
        g.permanent(&m)?;
        let t = std::time::Instant::now();
        g.permanent(&m)?;
        println!("permanent n={n}: {:.4e} s", t.elapsed().as_secs_f64());
    }
    let u = lightsim_quantum::linalg::haar_unitary(20, &mut rng);
    let s: Vec<usize> = (0..20).map(|i| (i < 10) as usize).collect();
    g.slos_probabilities(&u, &s)?;
    let t = std::time::Instant::now();
    g.slos_probabilities(&u, &s)?;
    println!("SLOS 10/20: {:.4e} s", t.elapsed().as_secs_f64());
    Ok(())
}
