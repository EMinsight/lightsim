//! Build the rust-gpu kernel crate into one SPIR-V module.
//!
//! `cargo run --release -- <kernel crate> <out.spv> [Float64] [features=a,b]`
//! (run by `scripts/build_spirv.sh` with the toolchain of
//! `rust-toolchain.toml`); extra arguments are SPIR-V capabilities the
//! module declares, or cargo features of the kernel crate.

use spirv_builder::{Capability, SpirvBuilder, SpirvMetadata};

fn main() {
    let mut args = std::env::args().skip(1);
    let krate = args.next().expect("usage: builder <kernel crate> <out.spv>");
    let out = args.next().expect("usage: builder <kernel crate> <out.spv>");
    let mut b = SpirvBuilder::new(&krate, "spirv-unknown-vulkan1.2");
    for cap in args {
        if let Some(f) = cap.strip_prefix("features=") {
            b = b.shader_crate_features(f.split(',').filter(|x| !x.is_empty()).map(String::from));
            continue;
        }
        b = b.capability(match cap.as_str() {
            "Float64" => Capability::Float64,
            "Int64" => Capability::Int64,
            other => panic!("unknown capability {other}"),
        });
    }
    let res = b
        .release(true)
        .multimodule(false)
        .spirv_metadata(SpirvMetadata::NameVariables)
        .build()
        .expect("building the SPIR-V module");
    let path = res.module.unwrap_single();
    std::fs::copy(path, &out).expect("copying the module");
    let mut eps = res.entry_points.clone();
    eps.sort();
    println!("{} entry points -> {out}", eps.len());
    for e in eps {
        println!("  {e}");
    }
}
