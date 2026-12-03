//! Build the rust-gpu kernel crate into its two SPIR-V modules.
//!
//! `cargo run --release -- <kernel crate> <out dir>` (run by
//! `scripts/build_spirv.sh` with the toolchain of `rust-toolchain.toml`)
//! writes `<out dir>/lq_ds.spv` (double-single, no f64: every device) and
//! `<out dir>/lq_f64.spv` (native double precision: devices with f64).
//!
//! Target `spirv-unknown-vulkan1.1` (SPIR-V 1.3, GLSL450 memory model: no
//! device feature beyond Vulkan 1.1 is needed when the module is passed to
//! the driver as is). Every floating-point add, subtract, multiply and
//! negate of the double-single module is decorated `NoContraction`: its
//! error-free transformations need each operation rounded exactly as
//! written (no fusing into multiply-adds, no reassociation; Mesa, for one,
//! treats undecorated operations as inexact).

use spirv_builder::{Capability, SpirvBuilder, SpirvMetadata};

fn build(krate: &str, out: &std::path::Path, f64: bool) {
    let mut b = SpirvBuilder::new(krate, "spirv-unknown-vulkan1.1")
        .release(true)
        .multimodule(false)
        .spirv_metadata(SpirvMetadata::NameVariables)
        .shader_crate_default_features(false);
    if f64 {
        b = b
            .shader_crate_features(["f64".to_string()])
            .capability(Capability::Float64);
    }
    let res = b.build().expect("building the SPIR-V module");
    let path = res.module.unwrap_single();
    let bytes = std::fs::read(path).expect("reading the module");
    let mut words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if !f64 {
        let n = no_contraction(&mut words);
        println!("NoContraction on {n} floating-point operations");
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(out, bytes).expect("writing the module");
    let mut eps = res.entry_points.clone();
    eps.sort();
    println!("{} entry points -> {}", eps.len(), out.display());
    for e in eps {
        println!("  {e}");
    }
}

/// Decorate the result of every OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv
/// and GLSL.std.450 Fma with NoContraction (inserted after the module's
/// last decoration). On an Fma it keeps the multiply-add fused: Vulkan
/// gives an undecorated Fma the precision of a multiply followed by an add,
/// and Mesa's RADV does split it (measured: TwoProd inexact for 86 % of test
/// pairs on a Radeon 8065S without the decoration).
fn no_contraction(words: &mut Vec<u32>) -> usize {
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const NO_CONTRACTION: u32 = 42;
    const OP_EXT_INST_IMPORT: u32 = 11;
    const OP_EXT_INST: u32 = 12;
    const GLSL_FMA: u32 = 50;
    let float_ops = [127u32, 129, 131, 133, 136];
    let mut glsl = None;
    let mut ids = vec![];
    let mut insert_at = None;
    let mut first_type = None;
    let mut i = 5;
    while i < words.len() {
        let op = words[i] & 0xffff;
        let wc = (words[i] >> 16) as usize;
        if op == OP_DECORATE || op == OP_MEMBER_DECORATE {
            insert_at = Some(i + wc);
        }
        // first type declaration (OpTypeVoid .. OpTypeForwardPointer range)
        if first_type.is_none() && (19..=39).contains(&op) {
            first_type = Some(i);
        }
        if float_ops.contains(&op) {
            ids.push(words[i + 2]);
        }
        if op == OP_EXT_INST_IMPORT {
            let name: Vec<u8> = words[i + 2..i + wc]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            if name == b"GLSL.std.450" {
                glsl = Some(words[i + 1]);
            }
        }
        if op == OP_EXT_INST && Some(words[i + 3]) == glsl && words[i + 4] == GLSL_FMA {
            ids.push(words[i + 2]);
        }
        i += wc;
    }
    let at = insert_at.or(first_type).expect("a module with types");
    let mut dec = Vec::with_capacity(3 * ids.len());
    for id in &ids {
        dec.extend([(3 << 16) | OP_DECORATE, *id, NO_CONTRACTION]);
    }
    words.splice(at..at, dec);
    ids.len()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let krate = args
        .next()
        .expect("usage: builder <kernel crate> <out dir>");
    let dir = std::path::PathBuf::from(
        args.next()
            .expect("usage: builder <kernel crate> <out dir>"),
    );
    let only = args.next();
    if only.as_deref() != Some("f64") {
        build(&krate, &dir.join("lq_ds.spv"), false);
    }
    if only.as_deref() != Some("ds") {
        build(&krate, &dir.join("lq_f64.spv"), true);
    }
}
