#!/usr/bin/env bash
# Build the quantum module's kernels of the portable backend (kernels/quantum-spirv/, Rust compiled to
# SPIR-V with rust-gpu) into crates/lightsim-quantum-wgpu/spirv/: lq_ds.spv
# (double-single, every device) and lq_f64.spv (double precision).
#
# Needs the nightly toolchain rust-gpu pins (kernels/quantum-spirv/rust-toolchain.toml,
# with rust-src, rustc-dev and llvm-tools; rustup installs it on first use)
# and a C++ compiler (rust-gpu builds SPIRV-Tools from source the first time).
# Only needed when editing kernels/quantum-spirv/src: the modules are committed, and
# building lightsim with `--features wgpu` needs neither.
#   scripts/build_quantum_spirv.sh [OUT_DIR [ds|f64]]   (default crates/lightsim-quantum-wgpu/spirv,
#   both modules; kernels/tools/check_artifacts.sh builds into a temporary folder)
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$(mkdir -p "${1:-$root/crates/lightsim-quantum-wgpu/spirv}" && cd "${1:-$root/crates/lightsim-quantum-wgpu/spirv}" && pwd)"
[ $# -gt 0 ] && shift
cd "$root/kernels/quantum-spirv/builder"
# the pinned toolchain's binaries first (a system cargo or rustc earlier on
# PATH would be the wrong compiler)
if command -v rustup >/dev/null; then
    PATH="$(dirname "$(rustup which rustc)"):$PATH"
    export PATH
fi
cargo run --release -- "$root/kernels/quantum-spirv" "$out" "$@"
ls -l "$out"
