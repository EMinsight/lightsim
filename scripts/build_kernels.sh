#!/usr/bin/env bash
# Compile the cuda-oxide kernels (kernels/cuda) to PTX and install them into
# lightsim-cuda: one crate, three modules (FDTD, RF conformal metal,
# electro-optic statics), one per binary target. Requires the cuda-oxide
# toolchain (cargo-oxide, Rust 1.99.1 with rustc-dev, CUDA 13). PTX targets
# sm_80 so one artifact serves Ampere through Blackwell (RTX PRO 6000 =
# sm_120, GB10 = sm_121); the driver JITs it.
#   scripts/build_kernels.sh [OUT_DIR]   (default crates/lightsim-cuda/ptx;
#   kernels/tools/check_artifacts.sh builds into a temporary folder)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/crates/lightsim-cuda/ptx}" && cd "${1:-$ROOT/crates/lightsim-cuda/ptx}" && pwd)"
[ -f "$HOME/.config/lightsim/env.sh" ] && source "$HOME/.config/lightsim/env.sh"
cd "$ROOT/kernels/cuda"
# each binary target writes the module named after it (crate name: hyphens
# become underscores), the name it has in crates/lightsim-cuda/ptx/
MODULES="lightsim_kernels rf_conformal eo_statics"
# every target is recompiled, so every module is written fresh
for m in $MODULES; do rm -f "$m.ptx"; done
touch src/main.rs src/bin/*.rs
cargo oxide build --arch "${LIGHTSIM_PTX_ARCH:-sm_80}"
for m in $MODULES; do
    cp "$m.ptx" "$OUT/$m.ptx"
    echo "installed $(wc -c < "$m.ptx") bytes of PTX: $OUT/$m.ptx"
done
