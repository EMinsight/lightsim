#!/usr/bin/env bash
# Compile the cuda-oxide kernels of the quantum module (kernels/quantum-cuda)
# to PTX and install them into lightsim-quantum-cuda. Requires the cuda-oxide toolchain (cargo-oxide, Rust
# 1.99.1 with rustc-dev, CUDA 13). PTX targets sm_80 so one artifact serves
# Ampere through Blackwell (RTX PRO 6000 = sm_120, GB10 = sm_121); the driver
# JITs it.
#   scripts/build_quantum_kernels.sh [OUT_DIR]   (default crates/lightsim-quantum-cuda/ptx;
#   kernels/tools/check_artifacts.sh builds into a temporary folder)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/crates/lightsim-quantum-cuda/ptx}" && cd "${1:-$ROOT/crates/lightsim-quantum-cuda/ptx}" && pwd)"
[ -f "$HOME/.config/lightsim/env.sh" ] && source "$HOME/.config/lightsim/env.sh"
cd "$ROOT/kernels/quantum-cuda"
rm -f lightsim_quantum_kernels.ptx
touch src/main.rs
cargo oxide build --arch "${LIGHTSIM_PTX_ARCH:-sm_80}"
cp lightsim_quantum_kernels.ptx "$OUT/lightsim_quantum_kernels.ptx"
echo "installed $(wc -c < lightsim_quantum_kernels.ptx) bytes of PTX: $OUT/lightsim_quantum_kernels.ptx"
