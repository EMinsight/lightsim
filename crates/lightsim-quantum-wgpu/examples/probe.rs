//! Kernel probe: small inputs through each kernel against the CPU.
use lightsim_quantum::{C64, Mat};
fn main() -> anyhow::Result<()> {
    let dev = std::env::args().nth(1).unwrap_or("metal:0".into());
    let spec = lightsim_quantum_wgpu::DeviceSpec::parse(&dev).unwrap()?;
    let g = lightsim_quantum_wgpu::Gpu::new_unchecked(&spec)?;
    if g.precision() == lightsim_quantum_wgpu::Precision::Ds {
        println!("self-test {:?}", g.selftest()?);
    }
    println!("{}", g.name);
    let mut rng = lightsim_quantum::linalg::Rng::new(1);
    for n in [2usize, 3, 4, 5] {
        let a = lightsim_quantum::linalg::random_complex(n, n, &mut rng);
        let b = g.permanent_batch(std::slice::from_ref(&a))?;
        println!(
            "batch n={n}: gpu {:?} cpu {:?}",
            b[0],
            lightsim_quantum::permanent::glynn(&a)
        );
    }
    let a = Mat::from_element(4, 4, C64::new(1.0, 0.0));
    println!(
        "ones4 batch {:?} chunks {:?}",
        g.permanent_batch(std::slice::from_ref(&a))?,
        g.permanent(&a)?
    );
    let u = lightsim_quantum::linalg::haar_unitary(3, &mut rng);
    let p = g.slos_probabilities(&u, &[1, 1, 0])?;
    println!(
        "slos gpu {:?}\n     cpu {:?}",
        p,
        lightsim_quantum::fock::slos_probabilities(&u, &[1, 1, 0])
    );
    Ok(())
}
