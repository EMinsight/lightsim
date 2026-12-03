# GPU

lightsim.quantum has two GPU backends with the same kernels:

* **CUDA** (`lightsim-quantum-cuda`, feature `cuda`): NVIDIA GPUs, kernels in
  Rust compiled to PTX with cuda-oxide, double precision. The fast path on
  NVIDIA hardware.
* **Portable** (`lightsim-quantum-wgpu`, feature `wgpu`, aliases `vulkan`
  and `metal`): any Vulkan GPU (AMD through Mesa's RADV, NVIDIA, Intel) and
  Apple GPUs through Metal. The kernels are Rust compiled to SPIR-V with
  rust-gpu (`kernels/quantum-spirv/`) and run through wgpu. Double precision where
  the device has it, double-single arithmetic (about 48 significant bits)
  where it does not (every Apple GPU).

The kernels:

* `perm_glynn_chunks`: one permanent, the Gray-code walk split over ~10^5
  threads, partial sums added on the host;
* `perm_glynn_batch`: many same-size permanents, one per thread;
* `perm_rep_batch`: permanents with repeated rows and columns, one per
  thread;
* `haf_matchings_batch`: exact (loop) hafnians, one block per matrix;
* `slos_level` / `slos_finalize`: SLOS full distributions, one thread per
  output occupation (unranked from its index), both levels on the device;
* `rec_level` / `rec_take` / `rec_grad`: the Bargmann recurrence of Fock
  amplitudes (density matrices of Gaussian states for heralded-state
  figures of merit), level by level, with the backward pass. Only the
  entries the figure of merit needs leave the device. Enable it with
  `lq.diff.use_gpu()` in Python, or `use_for_recurrence` of either backend
  crate in Rust.

Torontonians and the CPU's other hafnian algorithms run on the CPU only.

```bash
lightsim quantum validate --gpu 0                    # CUDA device 0
lightsim quantum validate --gpu vulkan:0             # portable backend, Vulkan
lightsim quantum validate --gpu metal:0              # portable backend, Metal
lightsim quantum bench --gpu vulkan:0:ds --json bench.json
```

## Devices

`lightsim quantum info` lists the CUDA devices and the portable backend's
devices with their double-precision support and largest storage buffer.
Device strings: `cuda:N` (or `N` in a CUDA build), `vulkan:N`, `metal:N`;
a precision suffix (`vulkan:0:ds`, `vulkan:0:f64`) or `--precision` picks
the portable backend's arithmetic. Python takes the same strings as
`device=` ([../reference/python-api.md](../reference/python-api.md)). Vulkan
counts every device the loader sees, software ones included (llvmpipe is
listed as a CPU device and never chosen by default), and it ignores
`CUDA_VISIBLE_DEVICES`: on a host with several cards, match the card by the
PCI bus id that `info` prints.

## Precision of the portable backend

Accuracy is never lowered silently.

* **f64** on devices with `shaderFloat64` (AMD, NVIDIA through Vulkan): the
  CUDA kernels' arithmetic, and the CUDA backend's tolerances.
* **Double-single (`ds`)** elsewhere, and on request: a real is an
  unevaluated sum `hi + lo` of two f32. Sums and products use error-free
  transformations (TwoSum, TwoProduct with a fused multiply-add) and the
  double-word algorithms of Joldes, Muller and Popescu (2017): relative
  error below 3u^2 for a sum and 4u^2 for a product, u = 2^-24, so about 48
  significant bits against f64's 53. A complex product is formed as two
  `a b + c d` with one rounding of the high parts, as a complex product in
  double precision is. Storage is 8 bytes per real, as for f64.
* Double-single has the exponent range of f32 (about 10^±38). The host
  scales inputs by powers of two (exact) so that no intermediate leaves it:
  permanents scale each column so that its absolute sum is at most one
  (every column sum and every product then stays within [-1, 1]); hafnians
  scale off-diagonal entries by 4^-e and loops by 2^-e; repeated-row
  permanents scale columns with their multiplicities; the recurrence starts
  from 1 instead of `c` (it is linear in `c`). Results that are not finite
  are refused, and SLOS refuses more than 30 photons (the factorials leave
  the range).
* Each device runs a **self-test** when it is opened in double-single:
  8192 TwoSum and TwoProduct results must be exact and double-single sums
  and products must stay within 8u^2. A device that fails is refused with a
  message rather than run at lower accuracy.

Both drivers tried rewrite the error-free transformations unless told not
to, and the backend is built around that:

* Metal compiles shaders with fast math by default, which reassociates
  TwoSum away (69 % of the self-test sums inexact on an M1 Pro, and
  double-single then carries f32 accuracy). The backend writes the MSL
  itself (naga, from the SPIR-V) under `#pragma METAL fp math_mode(safe)`
  and `fp contract(off)`, and passes it to the driver unchanged.
* Mesa's RADV treats undecorated SPIR-V float operations as inexact
  (reassociation allowed) and splits an undecorated fused multiply-add
  (86 % of the TwoProducts inexact on a Radeon 8065S). Every float operation
  of the double-single module carries `NoContraction`, and the module goes
  to the driver unchanged (a translation through naga would drop the
  decoration).
* naga's MSL writer places a loop's continuing block and exit test before
  the next iteration's body and re-reads loop variables there, so every
  loop rust-gpu emits ran one iteration too long on Metal; the backend
  rewrites naga's IR before writing MSL (`crates/lightsim-quantum-wgpu/src/msl_fix.rs`).

`LIGHTSIM_QUANTUM_SHADERS=naga` loads the modules through wgpu's own
translation instead; the self-test then fails on both Metal and RADV, which
is the check working.

**Measured agreement with the CPU** (`validate --gpu`, every GPU result
against the CPU reference; worst error over the devices of each column:
CUDA on the RTX PRO 6000 and GB10; portable f64 on the Radeon 8065S, RTX PRO
6000 and GB10 through Vulkan; portable double-single on the Apple M1 Pro
(Metal) and the same three through Vulkan). The validation scales the f64
tolerance by 2^-48 / 2^-53 = 32 for double-single; the last column says
whether double-single also meets the unscaled f64 tolerance. Per-device
values: [../validation.md](../validation.md).

| case | f64 tolerance | CUDA f64 | portable f64 | portable ds | ds within the f64 tolerance |
|---|---|---|---|---|---|
| batch of 32 repeated-row permanents 8x8 (20 photons) | 1e-09 | 4.0e-12 | 4.0e-12 | 1.2e-11-1.6e-11 | yes |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state | 1e-11 | 3.4e-16 | 1.7e-16 | 1.7e-16-4.0e-15 | yes |
| 40 photon-number probabilities of a displaced pure 8-mode state | 1e-11 | 0-5.8e-16 | 2.3e-16-1.7e-15 | 3.1e-14-4.8e-14 | yes |
| batch of 16 hafnians 12x12 | 1e-12 | 2.5e-15 | 2.3e-15 | 7.4e-14-7.8e-14 | yes |
| batch of 16 hafnians 16x16 | 1e-12 | 9.4e-15 | 1.2e-14-1.9e-14 | 2.0e-13-2.1e-13 | yes |
| batch of 16 loop hafnians 16x16 | 1e-12 | 2.3e-15 | 3.8e-15-6.4e-15 | 8.9e-14-9.4e-14 | yes |
| batch of 16 loop hafnians 15x15 | 1e-12 | 3.8e-15 | 4.8e-15-6.5e-15 | 1.1e-13-1.2e-13 | yes |
| batch of 16 loop hafnians 20x20 | 1e-12 | 9.7e-15 | 8.2e-15-1.3e-14 | 8.7e-14-2.1e-13 | yes |
| permanent, positive 8x8 matrix | 2e-12 | 3.2e-16 | 3.2e-16 | 1.5e-14 | yes |
| permanent, positive 16x16 matrix | 2e-08 | 3.6e-15 | 3.6e-15 | 3.8e-13 | yes |
| permanent, positive 24x24 matrix | 4e-04 | 1.2e-11 | 1.2e-11 | 1.7e-11 | yes |
| permanent, positive 28x28 matrix | 7e-02 | 1.5e-10 | 1.5e-10 | 1.9e-10 | yes |
| permanent, complex Gaussian 4x4 matrix | 1e-13 | 3.6e-16 | 1.8e-16 | 1.2e-14 | yes |
| permanent, complex Gaussian 8x8 matrix | 1e-13 | 1.9e-15 | 1.5e-15 | 2.9e-14-3.1e-14 | yes |
| permanent, complex Gaussian 12x12 matrix | 5e-13-1e-12 | 1.3e-15 | 2.8e-15 | 2.2e-13-2.3e-13 | yes |
| permanent, complex Gaussian 16x16 matrix | 5e-11-6e-11 | 3.5e-15 | 3.8e-15 | 1.2e-14-1.5e-14 | yes |
| permanent, complex Gaussian 20x20 matrix | 7e-10-8e-10 | 3.7e-14 | 3.1e-14 | 1.4e-13-2.3e-13 | yes |
| permanent, complex Gaussian 24x24 matrix | 9e-09-9e-09 | 4.3e-13 | 4.3e-13 | 1.6e-13-2.0e-13 | yes |
| perm(all-ones 20 x 20) = 20! | 1e-09 | 1.1e-13 | 1.1e-13 | 1.4e-12 | yes |
| batched permanents (1000 of 10 x 10) vs CPU | 1e-11 | 9.8e-14 | 9.5e-14 | 2.6e-12-2.7e-12 | yes |
| 5 photons in a 10-mode interferometer: distribution vs CPU (absolute) | 1e-13 | 8.7e-18-1.0e-17 | 7.8e-18-8.7e-18 | 1.3e-16-1.6e-16 | yes |
| 5-photon distribution sums to 1 | 1e-11 | 1.1e-16-4.4e-16 | 1.1e-16-4.4e-16 | 6.7e-16-3.1e-15 | yes |
| SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS (absolute) | 1e-14 | 3.3e-19-4.3e-19 | 3.8e-19-4.9e-19 | 1.1e-17-1.3e-17 | yes |
| SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents (absolute) | 1e-14 | 8.7e-18-1.2e-17 | 9.5e-18-1.4e-17 | 8.9e-17-1.4e-16 | yes |
| Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 1e-13 | 4.2e-16 | 6.3e-16-6.4e-16 | 1.4e-14 | yes |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: recurrence | 1e-12 | 1.5e-16 | 0-1.5e-16 | 9.7e-15-1.1e-14 | yes |
| its gradient w.r.t. the transfer matrix: recurrence | 1e-11 | 9.2e-16 | 4.0e-16-9.6e-16 | 8.6e-15-1.3e-14 | yes |

## Limits of the portable backend

* wgpu offers 2.15 GB per storage binding on the Vulkan drivers measured
  (9.5 GB on a 32 GB M1 Pro). Larger SLOS levels and recurrence boxes are
  split into up to 16 chunk bindings (`_big` kernels, used only when an array
  does not fit one binding): up to 2^30 complex entries, so SLOS of 12
  photons in 24 modes (13.4 GB per level) and the 3 x 10^8-amplitude box run
  on Vulkan. Metal kernels take at most 31 buffers, so the chunked SLOS
  kernels are not available there; a Metal SLOS level must fit one buffer.
  `LIGHTSIM_QUANTUM_CHUNK_TEST=<bytes>` forces the chunked kernels on small
  problems (validation of that path).
* Permanents: n <= 54 for one matrix, 2 <= n <= 32 for batches; hafnians:
  at most 32 vertices (CUDA: 40); repeated-row permanents: at most 32 x 32.
* Every long launch is split into back-to-back submissions of about 0.2 s
  (sized from a timed first submission for permanents, at most 2^24 items
  for SLOS and recurrence levels): a driver resets a job that runs too long
  (Mesa's RADV after 2 s), and the job's results then read back as zeros
  without any error. The permanent kernels' outputs start as NaN, so work a
  driver dropped makes the result non-finite, and it is refused.

## When the GPU pays

[../benchmarks.md](../benchmarks.md) has the tables. CUDA: large full
distributions (SLOS is memory-bound; 2.4-5.5x faster than the host's CPU
from about 10^4 to 8 x 10^8 outcomes on an RTX PRO 6000) and, on cards with
enough FP64 throughput, single permanents from n = 20 (RTX PRO 6000:
1.5-2.2x faster than 128 CPU cores); the recurrence kernel is 23-84x faster
than the RTX PRO 6000 host's 64 cores and 4-18x faster than the GB10's 20
cores on heralded-state value and gradient, from 4 x 10^6 to 3 x 10^8
amplitudes. On the GB10 the permanent kernel is slower than the 20 Grace
cores, and below ~10^4 outcomes the launch overhead makes the CPU faster.

The portable backend, against lightsim.quantum's CPU on the same host
(timings in [../benchmarks.md](../benchmarks.md)):

* Apple M1 Pro (double-single): SLOS 2.3-3.3x faster from 8 photons in 16
  modes; heralded-state value and gradient 5.6-10x faster, and the
  3 x 10^8-amplitude box (beyond the CPU path) in 0.9 s; permanents
  0.6-0.8x of the 10 CPU cores from n = 24.
* Radeon 8065S (f64 and double-single run at the same speed, 0.47 and 0.56
  Tflop/s): SLOS 1.3-3.6x faster from 8 photons in 16 modes, 12 photons in
  24 modes included (chunked arrays); heralded-state value and gradient
  4.2-8.9x; permanents 0.7-0.9x of the 32 CPU threads.
* RTX PRO 6000 through Vulkan: the double-single permanent is 1.0-1.3x the
  speed of the CUDA backend's f64 kernel from n = 24 to 32 (the card's f64
  rate is low); SLOS from 10 photons in 20 modes and the recurrence run
  2.6-4.0x and 1.5-11x behind CUDA.
* GB10 through Vulkan: double-single beats f64 everywhere and beats the CUDA
  backend's f64 permanent from n = 30 (1.8x at n = 32); SLOS runs 3.6-4.8x
  and the larger recurrence boxes 2.3-2.9x behind CUDA.

Use CUDA on NVIDIA cards; the portable backend is for AMD, Intel and Apple
GPUs (and for NVIDIA without a CUDA toolkit).

## Building and rebuilding the kernels

A build of lightsim with `--features cuda` or `--features vulkan` (`metal` on
macOS) includes the quantum kernels of that backend; the wheels have both
([install](../../guide/install.md)). `lightsim quantum info` lists the
devices, and `lightsim quantum validate --gpu 0` (or `--gpu vulkan:0`,
`--gpu metal:0`) checks the kernels against the CPU.

The compiled kernels are committed (`crates/lightsim-quantum-cuda/ptx/`,
`crates/lightsim-quantum-wgpu/spirv/`), so a build needs neither cuda-oxide
nor a nightly toolchain. After changing `kernels/quantum-cuda/`, run
`scripts/build_quantum_kernels.sh` (PTX for sm_80, which the driver compiles
for Ampere through Blackwell; `LIGHTSIM_PTX_ARCH` selects another target).
After changing `kernels/quantum-spirv/`, run `scripts/build_quantum_spirv.sh`
(it uses the nightly toolchain rust-gpu pins,
`kernels/quantum-spirv/rust-toolchain.toml`). Commit the rebuilt modules with
the kernel change: `kernels/tools/check_artifacts.sh` requires every committed
module to be byte-identical to a fresh build.

To try a rebuilt module without relinking, `LIGHTSIM_QUANTUM_PTX=<file>`
makes a build load that PTX instead of the built-in one, and
`LIGHTSIM_QUANTUM_SPV_F64=<file>` and `LIGHTSIM_QUANTUM_SPV_DS=<file>` do
the same for the f64 and double-single SPIR-V modules.
