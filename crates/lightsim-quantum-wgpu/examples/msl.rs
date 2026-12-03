//! Print the MSL the Metal path compiles (diagnosis).
fn main() -> anyhow::Result<()> {
    let which = std::env::args().nth(1).unwrap_or("ds".into());
    print!("{}", lightsim_quantum_wgpu::gpu::debug_msl(which == "f64")?);
    Ok(())
}
