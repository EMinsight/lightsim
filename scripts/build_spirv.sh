#!/usr/bin/env bash
# Build the Vulkan kernels (kernels/spirv/, Rust compiled to SPIR-V with
# rust-gpu) and copy the modules into crates/lightsim-wgpu/spirv/.
#   scripts/build_spirv.sh [OUT_DIR]   (default crates/lightsim-wgpu/spirv;
#   kernels/tools/check_artifacts.sh builds into a temporary folder)
#
# Needs the nightly toolchain rust-gpu pins (kernels/spirv/rust-toolchain.toml,
# with rust-src, rustc-dev and llvm-tools; rustup installs it on first use)
# and a C++ compiler (rust-gpu builds SPIRV-Tools from source the first time).
# Only needed when editing kernels/spirv/src: the module is committed, and
# building lightsim with `--features vulkan` needs neither.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$(mkdir -p "${1:-$root/crates/lightsim-wgpu/spirv}" && cd "${1:-$root/crates/lightsim-wgpu/spirv}" && pwd)"
cd "$root/kernels/spirv/builder"
# the pinned toolchain's binaries first (a system cargo or rustc earlier on
# PATH would be the wrong compiler)
if command -v rustup >/dev/null; then
    PATH="$(dirname "$(rustup which rustc)"):$PATH"
    export PATH
fi
# SPIRV_FEATURES=tile-sweep adds the fused-step tiles only launch-shape
# sweeps use (LIGHTSIM_TILE); the committed module is built without it
cargo run --release -- "$root/kernels/spirv" "$out/lightsim_kernels.spv" ${SPIRV_FEATURES:+"features=$SPIRV_FEATURES"}
# the double-precision kernels (gain media): a module of their own, loaded
# only on GPUs with shaderFloat64
cargo run --release -- "$root/kernels/spirv/f64" "$out/lightsim_kernels_f64.spv" Float64
ls -l "$out"
