#!/usr/bin/env bash
# Rebuild the GPU kernel modules from kernels/ and compare them with the
# committed ones (crates/*/ptx/*.ptx, crates/*/spirv/*.spv). Nothing is
# installed: the modules are built into a temporary folder.
#
#   kernels/tools/check_artifacts.sh [cuda|spirv|all]        (default: all)
#   kernels/tools/check_artifacts.sh --built DIR [cuda|spirv|all]
#       compare modules already built into DIR (by scripts/build_kernels.sh DIR,
#       scripts/build_spirv.sh DIR and their build_quantum_* counterparts, here
#       or on another machine)
#
# Every committed module must be byte-identical to the build (cmp): the
# committed PTX and SPIR-V are exactly what the kernel sources give. When a
# module differs, the tools name what changed: for PTX, ptxcmp.py compares
# the function bodies up to function order, label numbering and the crate
# hash of shared-memory symbols (a pure move of kernel source changes only
# those: then the module only needs regenerating); for SPIR-V, spvcmp.py
# names the differing functions when spirv-dis is installed. The cuda builds
# need the cuda-oxide toolchain, the spirv builds the pinned rust-gpu
# nightly (see the build scripts). Exit status 0 when every module is
# byte-identical.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tools="$root/kernels/tools"
built=""
if [ "${1:-}" = "--built" ]; then built="$2"; shift 2; fi
what="${1:-all}"
case "$what" in cuda|spirv|all) ;; *) echo "usage: $0 [--built DIR] [cuda|spirv|all]" >&2; exit 2 ;; esac
if [ -z "$built" ]; then
    built="$(mktemp -d)"
    trap 'rm -rf "$built"' EXIT
    # the solvers' modules, then those of the quantum module (other names, same folder)
    if [ "$what" != spirv ]; then "$root/scripts/build_kernels.sh" "$built"; "$root/scripts/build_quantum_kernels.sh" "$built"; fi
    if [ "$what" != cuda ]; then "$root/scripts/build_spirv.sh" "$built"; "$root/scripts/build_quantum_spirv.sh" "$built"; fi
fi
refs=()
if [ "$what" != spirv ]; then refs+=("$root"/crates/*/ptx/*.ptx); fi
if [ "$what" != cuda ]; then refs+=("$root"/crates/*/spirv/*.spv); fi
bad=0
for ref in "${refs[@]}"; do
    name="$(basename "$ref")"
    new="$built/$name"
    if [ ! -f "$new" ]; then
        echo "$name: not built"; bad=1
    elif cmp -s "$ref" "$new"; then
        echo "$name: byte-identical"
    elif [ "${name##*.}" = ptx ]; then
        bad=1
        if out="$(python3 "$tools/ptxcmp.py" "$ref" "$new")"; then
            echo "$name: DIFFERS in bytes, same function bodies ($out): regenerate the committed module"
        else
            echo "$name: DIFFERS"; echo "$out"
        fi
    else
        echo "$name: DIFFERS ($(wc -c < "$ref") vs $(wc -c < "$new") bytes)"; bad=1
        if command -v spirv-dis >/dev/null; then python3 "$tools/spvcmp.py" "$ref" "$new" || true; fi
    fi
done
exit $bad
