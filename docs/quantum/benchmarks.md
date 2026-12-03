# Benchmarks

## Summary

Speed-up = the other package's median time divided by lightsim.quantum's, same input, same machine, the same CPU cores and thread count for every package (results checked equal first). Ranges run over the sizes of each workload.

* **Permanents** (CPU against CPU, same cores): RTX PRO 6000 host: 4.1-1900x vs Perceval, 1.3-152x vs Piquasso, 1.5-7271x vs The Walrus; GB10 host: 6.9-309x vs Perceval, 4.1-4730x vs The Walrus.
* **Hafnians, loop hafnians and torontonians** (CPU against CPU, same cores): RTX PRO 6000 host: 1.5-63x vs Piquasso, 11.0-598x vs The Walrus; GB10 host: 0.9-24x vs Piquasso, 13.2-3135x vs The Walrus. **Slower:** Piquasso on hafnians at n 36 on the GB10 host (1.0x faster); Piquasso on loop hafnians at n 36 on the GB10 host (1.1x faster).
* **Full boson-sampling distributions** (CPU against CPU, same cores): RTX PRO 6000 host: 2.9-127x vs Perceval (SLOS), 0.5-42x vs Piquasso (SamplingSimulator), 163.6-5687x vs Piquasso (pure-Fock simulator, numpy); GB10 host: 4.0-55x vs Perceval (SLOS), 384.1-9742x vs Piquasso (pure-Fock simulator, numpy). **Slower:** Piquasso (SamplingSimulator) on distributions at photons 6 on the RTX PRO 6000 host (1.8x faster).
* **Gaussian boson sampling probabilities** (CPU against CPU, same cores): RTX PRO 6000 host: 11.4-1240x vs Piquasso, 18.5-1439x vs Piquasso (per pattern), 91.5-13468x vs The Walrus, 26.1-4384x vs The Walrus (per pattern); GB10 host: 8.5-1457x vs Piquasso, 53.4-540x vs Piquasso (per pattern), 105.4-11471x vs The Walrus, 74.4-2055x vs The Walrus (per pattern).
* **Fock representation of Gaussian states** (CPU against CPU, same cores): RTX PRO 6000 host: 1.6-34x vs MrMustard (numpy), 1.5-27x vs The Walrus; GB10 host: 2.2-20x vs MrMustard (numpy), 4.3-20x vs The Walrus.
* **Heralded state preparation (value)** (CPU against CPU, same cores): RTX PRO 6000 host: 846.5-1213x vs The Walrus; GB10 host: 452.6-2295x vs The Walrus.
* **Value and gradient of a heralded-state figure of merit** (CPU against CPU, same cores): RTX PRO 6000 host: 13.4-211x vs MrMustard (TensorFlow), 829.8-223788x vs Piquasso (TensorFlow), 204.1-1534x vs Strawberry Fields (TensorFlow); GB10 host: 5.1-208x vs MrMustard (TensorFlow), 955.5-266441x vs Piquasso (TensorFlow), 231.3-3563x vs Strawberry Fields (TensorFlow).

In words: against **The Walrus**, the reference package for permanents,
hafnians and Gaussian states, lightsim.quantum is faster at every size
measured on both hosts (1.5-13468x on the RTX PRO 6000 host, 4.1-11471x on
the GB10). Against **Perceval** (C++ permanents and SLOS) it is faster at
every size on both hosts (2.9-1900x and 4.0-309x).

Against **Piquasso**, whose C++ kernels are the closest competition,
lightsim.quantum is faster in every row measured but three:

* **lightsim.quantum is faster** for permanents (1.3-152x, RTX PRO 6000
  host), for hafnians, loop hafnians and torontonians (1.5-63x on the RTX
  PRO 6000 host; up to 24x on the GB10, down to parity at the largest
  hafnians), for full distributions against Piquasso's pure-Fock simulator
  (164-5687x and 384-9742x) and against its sampling simulator at 3 to 5
  photons (2.2-42x) and from 7 photons (1.1-4.8x, RTX PRO 6000 host), and
  for threshold distributions and single photon-number probabilities
  (11-1240x and 8.5-1457x). On the GB10 Piquasso's permanent and sampling
  simulator return results that differ from the other packages'; those rows
  are excluded.
* **Piquasso is faster** in three rows:
  * the hafnian at n = 36 on the GB10 (34.8 ms against 35.4 ms, 1.02x) and
    the loop hafnian at n = 36 on the GB10 (44.0 ms against 49.1 ms, 1.12x):
    its time grows more slowly with n at the largest sizes measured;
  * the full distribution of 6 photons in 12 modes with its sampling
    simulator on the RTX PRO 6000 host (1.8x).

For the **differentiable figures of merit** (value and gradient of a
heralded-state fidelity) lightsim.quantum is:

* 5.1-211x faster than MrMustard;
* 204-3563x faster than Strawberry Fields' TensorFlow backend;
* three to five orders of magnitude faster than Piquasso's TensorFlow
  simulator, whose gradient goes through a full Fock-space simulation.

On the **Fock representation of Gaussian states** it is 1.5-34x faster than
The Walrus and MrMustard's recurrences on both hosts.

**GPUs.**

* Only lightsim.quantum and Piquasso (through JAX) compute full
  distributions on a GPU. lightsim.quantum's GPU SLOS is 46-660x faster than
  Piquasso's GPU Fock simulator on the RTX PRO 6000 and 54-2300x faster on
  the GB10. Piquasso runs out of GPU memory from 7 photons in 14 modes (it
  asks for 154 GB). The two algorithms differ: SLOS against Fock-space
  evolution.
* The density-matrix recurrence (heralded-state value and gradient) on the
  GPU against MrMustard on the GPU, same inputs, RTX PRO 6000: 0.55-15 ms
  against 0.04-15 s, 72-1000x. On the GB10 MrMustard has no GPU path.
  Against lightsim.quantum's own CPU the GPU recurrence is 23-84x faster on
  the RTX PRO 6000 and 3-9x on the GB10, from 4 x 10^6 to 3 x 10^8
  amplitudes; the largest case is beyond the CPU path.
* lightsim.quantum's own GPU kernels pay for large problems only, against
  its own CPU on the same host:
  * SLOS: 1.8-3.1x on the RTX PRO 6000 and 1.3-3.9x on the GB10 from 6
    photons in 12 modes in the kernel tables; up to 7.5x and 4.7x in the
    timings through Python (the generated lines below).
  * Permanents: 1.5-1.9x from n = 24 on the RTX PRO 6000 in the kernel table
    (up to 1.4x through Python). The GB10's GPU,
    with its low double-precision rate, stays behind the 20 CPU cores at
    every size: 0.3-0.4x from n = 24.
  * Below about 10^4 outcomes or n = 20 the GPU loses to launch overhead.
* The **portable backend** (Vulkan and Metal, same kernels) against
  lightsim.quantum's CPU on the same host: SLOS 2.3-3.3x faster on an Apple
  M1 Pro (double-single) and 1.3-3.6x on a Radeon 8065S from 8 photons in 16
  modes; heralded-state value and gradient 5.6-10x faster on the M1 Pro and
  4.2-8.9x on the Radeon; permanents 0.6-0.9x (slower than the 10 and 32 CPU
  cores of those hosts from n = 24). Against the CUDA backend on the same
  NVIDIA card it is slower on SLOS from 10 photons in 20 modes (2.6-4.8x)
  and on the recurrence, and the double-single permanent is as fast as or
  faster than CUDA's f64 kernel from n = 24 on the RTX PRO 6000 (1.0-1.3x)
  and from n = 30 on the GB10. Tables: "The portable
  GPU backend" below.
* Where the other packages use a GPU for workloads lightsim.quantum runs
  only on its CPU (MrMustard and Strawberry Fields on TensorFlow, Piquasso's
  gradient), lightsim.quantum's CPU is still faster: 1.9-13000x. That is
  listed separately because it is not a like-for-like comparison.

The lines below are generated from the result files. They give every range
and name every case where another package is faster.

* **RTX PRO 6000 host, lightsim.quantum GPU against lightsim.quantum CPU** (same sizes): permanent of an n x n complex gaussian matrix: 0.0085-1.4x; all output probabilities of n single photons in 2n modes: 0.02-7.5x; value and gradient of the heralded-state fidelity, lossy: 0.74-52x.
* **RTX PRO 6000 host, GPU against GPU:** all output probabilities of n single photons in 2n modes: 46-6.6e+02x vs Piquasso (pure-Fock simulator, jax); value and gradient of the heralded-state fidelity, lossy: 72-1e+03x vs MrMustard (TensorFlow).
* **RTX PRO 6000 host, other packages on the GPU against lightsim.quantum on the CPU** (lightsim.quantum has no GPU path for these; not a like-for-like comparison): value and gradient of the heralded-state fidelity, pure state: 1e+03-1.4e+04x vs Piquasso (TensorFlow); fock state vector of a pure displaced gbs state: 50-5.2e+02x vs MrMustard (TensorFlow); fock density matrix of a lossy displaced gbs state: 3.7-4.8e+02x vs MrMustard (TensorFlow); value and gradient of the heralded-state fidelity, pure state: 23-4.5e+02x vs MrMustard (TensorFlow); value and gradient of the heralded-state fidelity, pure state: 1.5e+02-1.5e+03x vs Strawberry Fields (TensorFlow).
* **GB10 host, lightsim.quantum GPU against lightsim.quantum CPU** (same sizes): permanent of an n x n complex gaussian matrix: 0.0076-0.46x; all output probabilities of n single photons in 2n modes: 0.0062-4.7x; value and gradient of the heralded-state fidelity, lossy: 1.9-10x.
* **GB10 host, GPU against GPU:** all output probabilities of n single photons in 2n modes: 54-2.3e+03x vs Piquasso (pure-Fock simulator, jax).

## Method

* **Same task, same input, checked equal.**
  * Every row computes the same quantity from the same seeded input as
    lightsim.quantum, in the same process, and records the largest
    difference from lightsim.quantum's result.
  * Rows whose results differ by more than 1e-2 are shown as excluded and
    never used for a speed-up. The broken results this catches were off by
    factors of 100 and more.
  * The differences that remain are round-off (1e-17 to 1e-7, growing with
    the size of the cancelling sums) or truncation (noted on the rows).
* **Same cores and threads.**
  * Each package runs pinned (`taskset`) to the same cores:
    * on the RTX PRO 6000 host, the 64 physical cores; 64 is also the most
      threads numpy's OpenBLAS takes;
    * on the GB10 host, all 20 cores.
  * Every thread pool is set to that number: `RAYON_NUM_THREADS` for
    lightsim.quantum; `NUMBA_NUM_THREADS` for The Walrus; `OMP_NUM_THREADS`
    for Piquasso's and Perceval's C++; TensorFlow's intra-op threads for
    MrMustard and Strawberry Fields; and the BLAS libraries.
  * OpenMP waits passively, so that idle pools do not spin on the cores.
* **Separate environments, one process per package.**
  * Each package lives in its own test environment (none is a runtime
    dependency): The Walrus, Perceval and Strawberry Fields together;
    Piquasso; MrMustard; Strawberry Fields' TensorFlow backend.
  * lightsim.quantum is installed from the same wheel in every environment.
  * Its timings come from a separate run in which no other package is
    loaded. In the other runs it is computed only for the equality checks,
    because other packages' thread pools in the same process slowed it by
    up to 10x in a first trial.
* **Timing.**
  * The first call is not timed. Its time is reported separately where it
    is large (numba compilation, TensorFlow tracing, caches).
  * Calls shorter than 0.1 s are then repeated, untimed, for 0.1 s before
    the timed calls. The GB10 has 10 fast and 10 efficient cores, and the
    operating system moves a thread to a fast core only after it has been
    busy for a while. Without this warm-up a short call was timed on
    whichever core the process happened to start on: a factor of about 2.4
    between two runs of the same call.
  * The table entries are the median of further calls: 21 for calls under
    10 ms, 11 for calls under 1 s, and as many as the 30 s budget allows (at
    least 2) for longer ones. The quartiles are in the result files. With fewer repeats, the slow wake-up of idle
    cores set the median of sub-millisecond calls on the GB10.
  * Every call must finish the computation. Piquasso's boson-sampling
    simulator computes its probabilities lazily, so the timed call asks for
    all of them. The fastest and slowest calls are in the result files
    (`benchmarks/quantum/results/speed_<host>_<environment>.json`).
  * A package is dropped from the larger sizes of a workload once one call
    exceeds 30 s.
* **Precision.** Double precision (complex128 / float64) for every package.
  Strawberry Fields' TensorFlow backend is set to complex128 (its default is
  complex64), and Piquasso to float64.
* **Load.** The load average before and after each environment's run is in
  the table below. These figures include the benchmark's own threads, so the
  first "before" value of each host is the idle baseline. The GB10 runs used an otherwise idle machine. The RTX PRO
  6000 host was shared with other users' jobs using a few cores (load 3-7 of
  128 threads) that the scheduler could place anywhere. The benchmark itself
  used the 64 physical cores. Nothing of the benchmark's own ran on their
  hyperthread siblings during the CPU runs, and the GPU runs came after
  them.

| host | hardware | threads given to every package | load average before / after (per environment) |
|---|---|---|---|
| RTX PRO 6000 host | AMD Threadripper, 64 cores (128 threads), NVIDIA RTX PRO 6000 Blackwell 96 GB | 64 (pinned) | lq: 4.6/4.9, ref: 4.1/16.5, pq: 4.2/4.8, mmfock: 5.4/5.7, mmgrad: 5.4/5.6, sfgrad: 5.9/11.4, gpu: 5.7/8.1, gpurec: 6.3/6.0, gpupq: 5.8/3.9, gpummfock: 5.4/5.4, gpummgrad: 5.5/5.9, gpusf: 5.9/5.8 |
| GB10 host | NVIDIA GB10: 20 Arm cores (10 Cortex-X925 + 10 Cortex-A725), 121 GB unified memory | 20 (pinned) | lq: 1.1/1.1, ref: 7.7/11.8, pq: 10.2/2.0, mmfock: 2.0/2.0, mmgrad: 1.9/1.2, sfgrad: 1.2/2.7, gpu: 0.5/4.1, gpurec: 0.5/0.7 |

Package versions (each environment is separate; lightsim.quantum is the same wheel in all of them):

| host | environment | versions |
|---|---|---|
| RTX PRO 6000 host | lq | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| RTX PRO 6000 host | ref | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| RTX PRO 6000 host | pq | lightsim.quantum 0.1.0, numba 0.68.1, numpy 2.5.5, piquasso 8.1.0, tensorflow 2.21.0 |
| RTX PRO 6000 host | mmfock | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| RTX PRO 6000 host | mmgrad | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| RTX PRO 6000 host | sfgrad | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, strawberryfields 0.23.0, tensorflow 2.15.1, thewalrus 0.21.0 |
| RTX PRO 6000 host | gpu | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| RTX PRO 6000 host | gpurec | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| RTX PRO 6000 host | gpupq | jax 0.12.1, lightsim.quantum 0.1.0, numba 0.68.1, numpy 2.5.5, piquasso 8.1.0, tensorflow 2.21.0 |
| RTX PRO 6000 host | gpummfock | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| RTX PRO 6000 host | gpummgrad | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| RTX PRO 6000 host | gpusf | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, strawberryfields 0.23.0, tensorflow 2.15.1, thewalrus 0.21.0 |
| GB10 host | lq | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| GB10 host | ref | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| GB10 host | pq | lightsim.quantum 0.1.0, numba 0.68.1, numpy 2.5.5, piquasso 8.1.0, tensorflow 2.21.0 |
| GB10 host | mmfock | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| GB10 host | mmgrad | lightsim.quantum 0.1.0, mrmustard 0.7.3, numba 0.59.1, numpy 1.26.4, tensorflow 2.15.1, thewalrus 0.19.0 |
| GB10 host | sfgrad | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, strawberryfields 0.23.0, tensorflow 2.15.1, thewalrus 0.21.0 |
| GB10 host | gpu | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| GB10 host | gpurec | lightsim.quantum 0.1.0, numba 0.68.1, numpy 1.26.4, perceval 1.3.1, strawberryfields 0.23.0, thewalrus 0.21.0 |
| GB10 host | gpupq |  |

## Permanents

### Permanent of an n x n complex Gaussian matrix

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | The Walrus | ratio | Perceval | ratio | Piquasso | ratio |
|---|---|---|---|---|---|---|---|---|
| n 8 | 1 µs | 149 µs | 5 µs | 3.8x | 2.4 ms | 1900x | 191 µs | 152x |
| n 12 | 35 µs | 186 µs | 53 µs | 1.5x | 2.3 ms | 65x | 817 µs | 23x |
| n 16 | 57 µs | 333 µs | 785 µs | 14x | 2.3 ms | 41x | 790 µs | 14x |
| n 20 | 225 µs | 444 µs | 15.6 ms | 70x | 2.3 ms | 10x | 1.3 ms | 6.0x |
| n 24 | 3.1 ms | 2.9 ms | 274.7 ms | 88x | 41.0 ms | 13x | 13.6 ms | 4.4x |
| n 26 | 13.0 ms | 10.2 ms | 1.19 s | 92x | 91.8 ms | 7.0x | 56.5 ms | 4.3x |
| n 28 | 54.5 ms | 39.7 ms | 5.16 s | 95x | 284.4 ms | 5.2x | 228.9 ms | 4.2x |
| n 30 | 229.0 ms | 185.5 ms | 22.18 s | 97x | 951.9 ms | 4.2x | 817.2 ms | 3.6x |
| n 32 | 934.8 ms | 788.1 ms | – | – | 3.86 s | 4.1x | 2.99 s | 3.2x |

First call (JIT compilation, tracing; excluded from the medians): lightsim.quantum GPU 147.2 ms.

**GB10 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | The Walrus | ratio | Perceval | ratio | Piquasso | ratio |
|---|---|---|---|---|---|---|---|---|
| n 8 | 1 µs | 180 µs | 6 µs | 4.1x | 425 µs | 309x | 163 µs | result differs (1e+02): excluded |
| n 12 | 10 µs | 257 µs | 79 µs | 7.8x | 408 µs | 41x | 157 µs | result differs (4e+03): excluded |
| n 16 | 68 µs | 330 µs | 1.4 ms | 21x | 466 µs | 6.9x | 604 µs | result differs (2e+02): excluded |
| n 20 | 317 µs | 690 µs | 26.2 ms | 82x | 3.5 ms | 11x | 4.5 ms | result differs (2e+03): excluded |
| n 24 | 7.0 ms | 22.6 ms | 466.8 ms | 66x | 58.4 ms | 8.3x | 40.8 ms | result differs (2e+04): excluded |
| n 26 | 24.4 ms | 77.2 ms | 2.01 s | 82x | 232.8 ms | 9.5x | 163.4 ms | result differs (3e+03): excluded |
| n 28 | 103.2 ms | 322.6 ms | 8.43 s | 82x | 909.6 ms | 8.8x | 642.3 ms | result differs (9e+03): excluded |
| n 30 | 433.5 ms | 1.42 s | 34.96 s | 81x | 3.83 s | 8.8x | 2.64 s | result differs (3e+04): excluded |
| n 32 | 1.87 s | 6.27 s | – | – | 16.57 s | 8.9x | 10.62 s | result differs (5e+04): excluded |

First call (JIT compilation, tracing; excluded from the medians): The Walrus 1.11 s; lightsim.quantum GPU 318.0 ms.

### Permanent of an 8 x 8 matrix with repeated rows and columns (N photons, bunched)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| matrix 8, photons 8 | 1 µs | 2.3 ms | 1613x | 184 µs | 127x |
| matrix 8, photons 12 | 19 µs | 13.6 ms | 718x | 808 µs | 43x |
| matrix 8, photons 16 | 86 µs | 54.2 ms | 632x | 786 µs | 9.2x |
| matrix 8, photons 20 | 323 µs | 176.3 ms | 546x | 775 µs | 2.4x |
| matrix 8, photons 24 | 565 µs | 684.0 ms | 1211x | 810 µs | 1.4x |
| matrix 8, photons 28 | 633 µs | 1.72 s | 2714x | 846 µs | 1.3x |
| matrix 8, photons 32 | 497 µs | 3.61 s | 7271x | 973 µs | 2.0x |

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| matrix 8, photons 8 | 2 µs | 3.1 ms | 2011x | 1.1 ms | result differs (9e+01): excluded |
| matrix 8, photons 12 | 15 µs | 12.2 ms | 826x | 400 µs | result differs (3e+02): excluded |
| matrix 8, photons 16 | 77 µs | 44.0 ms | 570x | 617 µs | result differs (3e+02): excluded |
| matrix 8, photons 20 | 253 µs | 139.6 ms | 552x | 477 µs | result differs (3e+02): excluded |
| matrix 8, photons 24 | 189 µs | 547.3 ms | 2893x | 911 µs | result differs (9e+02): excluded |
| matrix 8, photons 28 | 290 µs | 1.37 s | 4730x | 1.2 ms | result differs (9e+02): excluded |
| matrix 8, photons 32 | 627 µs | 2.88 s | 4593x | 2.6 ms | result differs (3e+03): excluded |

## Hafnians, loop hafnians and torontonians

### Hafnian of an n x n complex symmetric matrix

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| n 8 | 1 µs | 384 µs | 362x | 8 µs | 7.7x |
| n 12 | 4 µs | 581 µs | 147x | 33 µs | 8.5x |
| n 16 | 31 µs | 1.8 ms | 57x | 182 µs | 5.9x |
| n 20 | 181 µs | 7.3 ms | 40x | 802 µs | 4.4x |
| n 24 | 349 µs | 33.2 ms | 95x | 2.3 ms | 6.5x |
| n 28 | 1.0 ms | 158.4 ms | 153x | 5.5 ms | 5.3x |
| n 32 | 3.3 ms | 721.3 ms | 216x | 11.0 ms | 3.3x |
| n 36 | 13.4 ms | 3.19 s | 239x | 29.1 ms | 2.2x |

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| n 8 | 1 µs | 4.0 ms | 3135x | 7 µs | 5.7x |
| n 12 | 5 µs | 3.9 ms | 784x | 26 µs | 5.2x |
| n 16 | 32 µs | 4.4 ms | 139x | 116 µs | 3.6x |
| n 20 | 181 µs | 6.0 ms | 33x | 660 µs | 3.6x |
| n 24 | 529 µs | 28.2 ms | 53x | 1.7 ms | 3.2x |
| n 28 | 1.9 ms | 130.3 ms | 67x | 5.0 ms | 2.6x |
| n 32 | 8.0 ms | 591.4 ms | 73x | 10.3 ms | 1.3x |
| n 36 | 35.4 ms | 2.59 s | 73x | 34.8 ms | 1.0x |

### Loop hafnian of an n x n complex symmetric matrix

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| n 8 | 1 µs | 319 µs | 215x | 11 µs | 7.2x |
| n 12 | 11 µs | 594 µs | 56x | 50 µs | 4.8x |
| n 16 | 100 µs | 1.7 ms | 17x | 269 µs | 2.7x |
| n 20 | 203 µs | 7.4 ms | 36x | 1.2 ms | 5.7x |
| n 24 | 429 µs | 33.1 ms | 77x | 2.3 ms | 5.3x |
| n 28 | 1.3 ms | 155.1 ms | 116x | 5.3 ms | 4.0x |
| n 32 | 4.3 ms | 719.1 ms | 165x | 13.2 ms | 3.0x |
| n 36 | 17.7 ms | 3.19 s | 180x | 34.6 ms | 1.9x |

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| n 8 | 2 µs | 2.0 ms | 1021x | 8 µs | 4.3x |
| n 12 | 10 µs | 2.8 ms | 285x | 32 µs | 3.3x |
| n 16 | 75 µs | 1.3 ms | 17x | 149 µs | 2.0x |
| n 20 | 191 µs | 5.9 ms | 31x | 1.7 ms | 8.7x |
| n 24 | 619 µs | 28.4 ms | 46x | 2.0 ms | 3.2x |
| n 28 | 2.8 ms | 130.2 ms | 47x | 3.8 ms | 1.4x |
| n 32 | 11.4 ms | 583.6 ms | 51x | 14.2 ms | 1.2x |
| n 36 | 49.1 ms | 2.55 s | 52x | 44.0 ms | 0.9x |

### Torontonian of a lossy GBS state (2m x 2m)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| modes 6 | 3 µs | 36 µs | 11x | 5 µs | 1.5x |
| modes 8 | 13 µs | 187 µs | 14x | 26 µs | 2.0x |
| modes 10 | 48 µs | 756 µs | 16x | 103 µs | 2.2x |
| modes 12 | 177 µs | 3.7 ms | 21x | 617 µs | 3.5x |
| modes 14 | 311 µs | 20.2 ms | 65x | 2.7 ms | 8.6x |
| modes 16 | 469 µs | 71.6 ms | 153x | 11.0 ms | 24x |
| modes 18 | 839 µs | 310.0 ms | 370x | 46.7 ms | 56x |
| modes 20 | 2.5 ms | 1.48 s | 598x | 156.0 ms | 63x |

First call (JIT compilation, tracing; excluded from the medians): The Walrus 2.63 s.

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| modes 6 | 3 µs | 46 µs | 16x | 6 µs | 2.0x |
| modes 8 | 10 µs | 210 µs | 20x | 24 µs | 2.3x |
| modes 10 | 44 µs | 961 µs | 22x | 112 µs | 2.6x |
| modes 12 | 322 µs | 4.3 ms | 13x | 536 µs | 1.7x |
| modes 14 | 543 µs | 18.8 ms | 35x | 2.4 ms | 4.4x |
| modes 16 | 952 µs | 81.5 ms | 86x | 9.9 ms | 10x |
| modes 18 | 2.1 ms | 362.6 ms | 171x | 41.2 ms | 19x |
| modes 20 | 7.3 ms | 1.55 s | 213x | 174.9 ms | 24x |

First call (JIT compilation, tracing; excluded from the medians): The Walrus 1.96 s.

## Full boson-sampling distributions

### All output probabilities of N single photons in 2N modes (Haar interferometer)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | Perceval (SLOS) | ratio | Piquasso (pure-Fock simulator, numpy) | ratio | Piquasso (SamplingSimulator) | ratio | Piquasso (pure-Fock simulator, jax) GPU | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| photons 3, modes 6 | 3 µs | 168 µs | 22 µs | 6.5x | 560 µs | 164x | 144 µs | 42x | 8.9 ms | 53x |
| photons 4, modes 8 | 15 µs | 277 µs | 52 µs | 3.5x | 2.5 ms | 169x | 170 µs | 11x | 12.7 ms | 46x |
| photons 5, modes 10 | 88 µs | 322 µs | 258 µs | 2.9x | 81.3 ms | 926x | 191 µs | 2.2x | 37.8 ms | 117x |
| photons 6, modes 12 | 665 µs | 390 µs | 1.9 ms | 2.9x | 3.78 s | 5687x | 364 µs | 0.5x | 256.6 ms | 657x |
| photons 7, modes 14 | 1.7 ms | 564 µs | 15.4 ms | 8.8x | – | – | 1.9 ms | 1.1x | – | – |
| photons 8, modes 16 | 4.8 ms | 985 µs | 151.1 ms | 32x | – | – | 12.6 ms | 2.6x | – | – |
| photons 9, modes 18 | 24.9 ms | 3.3 ms | 2.65 s | 107x | – | – | 107.3 ms | 4.3x | – | – |
| photons 10, modes 20 | 147.3 ms | 43.7 ms | 18.77 s | 127x | – | – | 700.3 ms | 4.8x | – | – |

First call (JIT compilation, tracing; excluded from the medians): Piquasso (pure-Fock simulator, jax) GPU 1.11 s-2.84 s; Piquasso (pure-Fock simulator, numpy) 135.8 ms.

Notes: Piquasso (SamplingSimulator): computes every occupation up to the cutoff, lower photon numbers included; Piquasso (pure-Fock simulator, jax): evolves the state in the Fock space of up to N photons in 2N modes; Piquasso (pure-Fock simulator, numpy): evolves the state in the Fock space of up to N photons in 2N modes.

**GB10 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | Perceval (SLOS) | ratio | Piquasso (pure-Fock simulator, numpy) | ratio | Piquasso (SamplingSimulator) | ratio | Piquasso (pure-Fock simulator, jax) GPU | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| photons 3, modes 6 | 3 µs | 553 µs | 28 µs | 8.2x | 3.7 ms | 1076x | 126 µs | result differs (6e+03): excluded | 30.0 ms | 54x |
| photons 4, modes 8 | 13 µs | 351 µs | 182 µs | 14x | 5.1 ms | 384x | 147 µs | result differs (9e+02): excluded | 35.3 ms | 101x |
| photons 5, modes 10 | 80 µs | 384 µs | 674 µs | 8.5x | 110.7 ms | 1390x | 186 µs | result differs (5e+02): excluded | 81.3 ms | 212x |
| photons 6, modes 12 | 526 µs | 423 µs | 2.1 ms | 4.0x | 5.12 s | 9742x | 414 µs | result differs (3e+02): excluded | 965.6 ms | 2285x |
| photons 7, modes 14 | 717 µs | 667 µs | 15.3 ms | 21x | – | – | 1.8 ms | result differs (6e+00): excluded | – | – |
| photons 8, modes 16 | 6.3 ms | 2.0 ms | 177.3 ms | 28x | – | – | 11.6 ms | result differs (4e+00): excluded | – | – |
| photons 9, modes 18 | 54.5 ms | 11.7 ms | 3.00 s | 55x | – | – | 134.6 ms | result differs (8e+00): excluded | – | – |
| photons 10, modes 20 | 400.3 ms | 121.4 ms | 21.31 s | 53x | – | – | 878.4 ms | result differs (9e+00): excluded | – | – |

First call (JIT compilation, tracing; excluded from the medians): Piquasso (pure-Fock simulator, jax) GPU 1.40 s-6.09 s; Piquasso (pure-Fock simulator, numpy) 85.4 ms.

Notes: Piquasso (SamplingSimulator): computes every occupation up to the cutoff, lower photon numbers included; Piquasso (pure-Fock simulator, jax): evolves the state in the Fock space of up to N photons in 2N modes; Piquasso (pure-Fock simulator, numpy): evolves the state in the Fock space of up to N photons in 2N modes.

## Gaussian boson sampling probabilities

### All 2^m threshold-detector click probabilities of a GBS state

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus (per pattern) | ratio | Piquasso (per pattern) | ratio |
|---|---|---|---|---|---|
| modes 6, patterns 64 | 166 µs | 4.3 ms | 26x | 3.1 ms | 19x |
| modes 8, patterns 256 | 183 µs | 23.3 ms | 128x | 13.5 ms | 74x |
| modes 10, patterns 1024 | 530 µs | 135.5 ms | 256x | 48.3 ms | 91x |
| modes 12, patterns 4096 | 1.1 ms | 802.2 ms | 699x | 314.2 ms | 274x |
| modes 14, patterns 16384 | 2.9 ms | 6.00 s | 2093x | 1.58 s | 552x |
| modes 16, patterns 65536 | 11.2 ms | 49.07 s | 4384x | 8.66 s | 773x |
| modes 18, patterns 262144 | 44.5 ms | – | – | 64.04 s | 1439x |
| modes 20, patterns 1048576 | 220.1 ms | – | – | – | – |

**GB10 host**

| size | lightsim.quantum CPU | The Walrus (per pattern) | ratio | Piquasso (per pattern) | ratio |
|---|---|---|---|---|---|
| modes 6, patterns 64 | 46 µs | 3.4 ms | 74x | 2.4 ms | 53x |
| modes 8, patterns 256 | 87 µs | 18.0 ms | 207x | 11.1 ms | 128x |
| modes 10, patterns 1024 | 348 µs | 261.8 ms | 751x | 50.5 ms | 145x |
| modes 12, patterns 4096 | 996 µs | 1.64 s | 1648x | 249.5 ms | 251x |
| modes 14, patterns 16384 | 4.5 ms | 5.87 s | 1318x | 1.39 s | 311x |
| modes 16, patterns 65536 | 24.2 ms | 49.79 s | 2055x | 8.86 s | 366x |
| modes 18, patterns 262144 | 123.3 ms | – | – | 66.52 s | 540x |
| modes 20, patterns 1048576 | 664.0 ms | – | – | – | – |

### One photon-number probability (one photon per mode) of a displaced GBS state

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| modes 8, photons 8 | 23 µs | 2.1 ms | 92x | 258 µs | 11x |
| modes 12, photons 12 | 63 µs | 36.6 ms | 583x | 2.1 ms | 33x |
| modes 16, photons 16 | 223 µs | 723.2 ms | 3246x | 10.8 ms | 49x |
| modes 20, photons 20 | 1.1 ms | 14.27 s | 13468x | 103.5 ms | 98x |
| modes 24, photons 24 | 1.4 ms | – | – | 1.73 s | 1240x |

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | Piquasso | ratio |
|---|---|---|---|---|---|
| modes 8, photons 8 | 24 µs | 2.5 ms | 105x | 200 µs | 8.5x |
| modes 12, photons 12 | 70 µs | 36.7 ms | 520x | 1.6 ms | 22x |
| modes 16, photons 16 | 253 µs | 590.0 ms | 2337x | 12.5 ms | 49x |
| modes 20, photons 20 | 1.0 ms | 11.57 s | 11471x | 161.5 ms | 160x |
| modes 24, photons 24 | 2.3 ms | – | – | 3.33 s | 1457x |

## Fock representation of Gaussian states

### Fock state vector of a pure displaced GBS state (box cutoff)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | MrMustard (numpy) | ratio | MrMustard (TensorFlow) GPU | ratio |
|---|---|---|---|---|---|---|---|
| modes 2, cutoff 10 | 8 µs | 218 µs | 27x | 193 µs | 24x | 4.1 ms | 515x |
| modes 2, cutoff 20 | 8 µs | 190 µs | 24x | 174 µs | 22x | 3.0 ms | 380x |
| modes 2, cutoff 30 | 8 µs | 199 µs | 25x | 179 µs | 22x | 3.2 ms | 395x |
| modes 3, cutoff 8 | 12 µs | 200 µs | 17x | 143 µs | 12x | 2.9 ms | 244x |
| modes 3, cutoff 12 | 15 µs | 166 µs | 11x | 204 µs | 14x | 3.1 ms | 215x |
| modes 3, cutoff 16 | 20 µs | 258 µs | 13x | 245 µs | 12x | 3.4 ms | 174x |
| modes 4, cutoff 6 | 16 µs | 220 µs | 14x | 161 µs | 10x | 3.3 ms | 211x |
| modes 4, cutoff 8 | 30 µs | 276 µs | 9.3x | 260 µs | 8.8x | 3.0 ms | 101x |
| modes 4, cutoff 10 | 61 µs | 400 µs | 6.6x | 354 µs | 5.8x | 3.1 ms | 50x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) GPU 194.1 ms-1.05 s; MrMustard (numpy) 715.3 ms; The Walrus 194.4 ms.

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | MrMustard (numpy) | ratio |
|---|---|---|---|---|---|
| modes 2, cutoff 10 | 8 µs | 152 µs | 20x | 157 µs | 20x |
| modes 2, cutoff 20 | 8 µs | 135 µs | 16x | 132 µs | 16x |
| modes 2, cutoff 30 | 10 µs | 139 µs | 14x | 136 µs | 14x |
| modes 3, cutoff 8 | 11 µs | 159 µs | 14x | 148 µs | 13x |
| modes 3, cutoff 12 | 16 µs | 154 µs | 9.8x | 149 µs | 9.4x |
| modes 3, cutoff 16 | 22 µs | 180 µs | 8.1x | 169 µs | 7.6x |
| modes 4, cutoff 6 | 19 µs | 189 µs | 10x | 166 µs | 8.9x |
| modes 4, cutoff 8 | 31 µs | 244 µs | 8.0x | 182 µs | 5.9x |
| modes 4, cutoff 10 | 54 µs | 402 µs | 7.4x | 255 µs | 4.7x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (numpy) 138.7 ms-533.1 ms; The Walrus 136.9 ms-152.8 ms.

### Fock density matrix of a lossy displaced GBS state (box cutoff)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio | MrMustard (numpy) | ratio | MrMustard (TensorFlow) GPU | ratio |
|---|---|---|---|---|---|---|---|
| modes 1, cutoff 30 | 7 µs | 134 µs | 19x | 245 µs | 34x | 3.4 ms | 478x |
| modes 1, cutoff 60 | 18 µs | 161 µs | 8.8x | 266 µs | 15x | 3.4 ms | 189x |
| modes 2, cutoff 8 | 39 µs | 206 µs | 5.3x | 297 µs | 7.7x | 3.6 ms | 94x |
| modes 2, cutoff 12 | 96 µs | 428 µs | 4.4x | 593 µs | 6.2x | 4.0 ms | 42x |
| modes 2, cutoff 16 | 841 µs | 1.3 ms | 1.5x | 1.3 ms | 1.6x | 4.8 ms | 5.7x |
| modes 3, cutoff 5 | 102 µs | 1.2 ms | 11x | 456 µs | 4.5x | 4.0 ms | 39x |
| modes 3, cutoff 7 | 727 µs | 8.2 ms | 11x | 2.9 ms | 3.9x | 5.7 ms | 7.8x |
| modes 3, cutoff 9 | 3.9 ms | 39.0 ms | 9.9x | 12.5 ms | 3.2x | 14.7 ms | 3.7x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) GPU 208.6 ms; MrMustard (numpy) 198.4 ms.

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio | MrMustard (numpy) | ratio |
|---|---|---|---|---|---|
| modes 1, cutoff 30 | 10 µs | 99 µs | 10x | 193 µs | 20x |
| modes 1, cutoff 60 | 17 µs | 115 µs | 6.9x | 200 µs | 12x |
| modes 2, cutoff 8 | 29 µs | 199 µs | 6.9x | 236 µs | 8.1x |
| modes 2, cutoff 12 | 107 µs | 624 µs | 5.8x | 428 µs | 4.0x |
| modes 2, cutoff 16 | 421 µs | 1.8 ms | 4.3x | 989 µs | 2.4x |
| modes 3, cutoff 5 | 122 µs | 786 µs | 6.4x | 443 µs | 3.6x |
| modes 3, cutoff 7 | 842 µs | 5.5 ms | 6.5x | 2.1 ms | 2.5x |
| modes 3, cutoff 9 | 4.0 ms | 25.0 ms | 6.2x | 9.0 ms | 2.2x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (numpy) 119.2 ms-152.5 ms; The Walrus 174.0 ms.

## Heralded state preparation (value)

### Heralded-state fidelity, lossy (10 %): squeezed inputs, number-resolving heralds

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | The Walrus | ratio |
|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.1 | 285 µs | 345.4 ms | 1213x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.1 | 34.3 ms | 29.02 s | 847x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.1 | 58.2 ms | – | – |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.1 | 574.6 ms | – | – |

Notes: The Walrus: normalised by the truncated trace.

**GB10 host**

| size | lightsim.quantum CPU | The Walrus | ratio |
|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.1 | 305 µs | 700.9 ms | 2295x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.1 | 50.4 ms | 22.81 s | 453x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.1 | 91.3 ms | – | – |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.1 | 824.1 ms | – | – |

Notes: The Walrus: normalised by the truncated trace.

## Value and gradient of a heralded-state figure of merit

### Value and gradient of the heralded-state fidelity, pure state

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | Piquasso (TensorFlow) | ratio | MrMustard (TensorFlow) | ratio | Strawberry Fields (TensorFlow) | ratio | Piquasso (TensorFlow) GPU | ratio | MrMustard (TensorFlow) GPU | ratio | Strawberry Fields (TensorFlow) GPU | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.0 | 54 µs | 45.2 ms | 830x | 11.4 ms | 209x | 29.4 ms | 540x | 55.4 ms | 1017x | 24.8 ms | 455x | 37.6 ms | 690x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.0 | 68 µs | 895.3 ms | 13214x | 14.3 ms | 211x | 103.9 ms | 1534x | 943.5 ms | 13926x | 22.9 ms | 339x | 100.1 ms | 1477x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.0 | 164 µs | 36.78 s | 223788x | 14.6 ms | 89x | 198.6 ms | 1208x | – | – | 24.6 ms | 150x | 127.9 ms | 778x |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.0 | 888 µs | – | – | 15.2 ms | 17x | 181.3 ms | 204x | – | – | 20.7 ms | 23x | 131.5 ms | 148x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) 674.5 ms-1.48 s; MrMustard (TensorFlow) GPU 610.4 ms-3.46 s; Piquasso (TensorFlow) GPU 1.18 s; Strawberry Fields (TensorFlow) 1.71 s; Strawberry Fields (TensorFlow) GPU 2.16 s.

Notes: MrMustard (TensorFlow): gradient w.r.t. squeezing and the unitary (Riemannian); normalised by the truncated trace; Piquasso (TensorFlow): gradient w.r.t. squeezing; total-photon-number cutoff; Strawberry Fields (TensorFlow): gradient w.r.t. squeezing; box cutoff max(signal, herald + 1) on every mode; lightsim.quantum: gradient w.r.t. every complex entry of U.

**GB10 host**

| size | lightsim.quantum CPU | Piquasso (TensorFlow) | ratio | MrMustard (TensorFlow) | ratio | Strawberry Fields (TensorFlow) | ratio |
|---|---|---|---|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.0 | 55 µs | 52.6 ms | 955x | 11.5 ms | 208x | 50.2 ms | 912x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.0 | 79 µs | 1.50 s | 19092x | 11.6 ms | 148x | 279.9 ms | 3563x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.0 | 390 µs | 104.02 s | 266441x | 11.9 ms | 31x | 546.6 ms | 1400x |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.0 | 2.5 ms | – | – | 12.7 ms | 5.1x | 575.2 ms | 231x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) 456.5 ms-1.15 s; Strawberry Fields (TensorFlow) 1.40 s.

Notes: MrMustard (TensorFlow): gradient w.r.t. squeezing and the unitary (Riemannian); normalised by the truncated trace; Piquasso (TensorFlow): gradient w.r.t. squeezing; total-photon-number cutoff; Strawberry Fields (TensorFlow): gradient w.r.t. squeezing; box cutoff max(signal, herald + 1) on every mode; lightsim.quantum: gradient w.r.t. every complex entry of U.

### Value and gradient of the heralded-state fidelity, lossy (10 %)

**RTX PRO 6000 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | MrMustard (TensorFlow) | ratio | MrMustard (TensorFlow) GPU | ratio |
|---|---|---|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.09999999999999998 | 405 µs | 550 µs | 21.1 ms | 52x | 39.5 ms | 72x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.09999999999999998 | 51.3 ms | 1.5 ms | 687.4 ms | 13x | 696.7 ms | 475x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.09999999999999998 | 85.9 ms | 1.8 ms | 1.54 s | 18x | 1.53 s | 844x |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.09999999999999998 | 760.9 ms | 14.7 ms | 16.10 s | 21x | 15.26 s | 1034x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) 648.2 ms; MrMustard (TensorFlow) GPU 665.6 ms; lightsim.quantum GPU 170.5 ms.

Notes: MrMustard (TensorFlow): gradient w.r.t. squeezing and the unitary (Riemannian); normalised by the truncated trace; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 1e-15; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 2e-15; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 7e-16; lightsim.quantum: gradient w.r.t. every complex entry of U.

**GB10 host**

| size | lightsim.quantum CPU | lightsim.quantum GPU | MrMustard (TensorFlow) | ratio |
|---|---|---|---|---|
| modes 3, herald [2, 2], signal_cutoff 20, loss 0.09999999999999998 | 1.2 ms | 657 µs | 23.7 ms | 19x |
| modes 3, herald [5, 7], signal_cutoff 40, loss 0.09999999999999998 | 71.4 ms | 8.0 ms | 855.8 ms | 12x |
| modes 4, herald [3, 3, 4], signal_cutoff 30, loss 0.09999999999999998 | 121.6 ms | 11.8 ms | 1.90 s | 16x |
| modes 4, herald [5, 5, 6], signal_cutoff 30, loss 0.09999999999999998 | 1.13 s | 112.7 ms | 18.57 s | 16x |

First call (JIT compilation, tracing; excluded from the medians): MrMustard (TensorFlow) 600.5 ms.

Notes: MrMustard (TensorFlow): gradient w.r.t. squeezing and the unitary (Riemannian); normalised by the truncated trace; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 1e-15; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 2e-15; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 5e-16; lightsim.quantum: GPU recurrence; gradient agrees with the CPU to 9e-16; lightsim.quantum: gradient w.r.t. every complex entry of U.

## lightsim.quantum's GPU kernels against its own CPU (`lightsim quantum bench`)

The Rust kernels called directly (no Python), double precision on both. This is not a comparison with another package.

**RTX PRO 6000 host**

| kernel | size | CPU, 1 thread | CPU, all threads | GPU |
|---|---|---|---|---|
| permanent | n = 10 | 7 µs | 227 µs (128) | 159 µs |
| permanent | n = 16 | 439 µs | 419 µs (128) | 346 µs |
| permanent | n = 20 | 9.8 ms | 349 µs (128) | 456 µs |
| permanent | n = 24 | 190.7 ms | 4.8 ms (128) | 2.9 ms |
| permanent | n = 26 | 826.4 ms | 19.1 ms (128) | 10.2 ms |
| permanent | n = 28 | 3.50 s | 72.5 ms (128) | 39.2 ms |
| permanent | n = 30 | 14.65 s | 272.4 ms (128) | 183.4 ms |
| SLOS probabilities | 6 photons / 12 modes | – | 965 µs | 538 µs |
| SLOS probabilities | 8 photons / 16 modes | – | 4.0 ms | 1.3 ms |
| SLOS probabilities | 10 photons / 20 modes | – | 73.3 ms | 26.8 ms |
| SLOS probabilities | 11 photons / 22 modes | – | 938.5 ms | 376.7 ms |
| SLOS probabilities | 12 photons / 24 modes | – | 5.73 s | 2.41 s |

**GB10 host**

| kernel | size | CPU, 1 thread | CPU, all threads | GPU |
|---|---|---|---|---|
| permanent | n = 10 | 7 µs | 19 µs (20) | 230 µs |
| permanent | n = 16 | 183 µs | 43 µs (20) | 329 µs |
| permanent | n = 20 | 3.6 ms | 530 µs (20) | 688 µs |
| permanent | n = 24 | 68.3 ms | 8.4 ms (20) | 22.1 ms |
| permanent | n = 26 | 294.8 ms | 25.5 ms (20) | 77.6 ms |
| permanent | n = 28 | 1.27 s | 113.3 ms (20) | 325.3 ms |
| permanent | n = 30 | 5.36 s | 453.8 ms (20) | 1.44 s |
| SLOS probabilities | 6 photons / 12 modes | – | 742 µs | 584 µs |
| SLOS probabilities | 8 photons / 16 modes | – | 7.8 ms | 2.8 ms |
| SLOS probabilities | 10 photons / 20 modes | – | 125.0 ms | 51.7 ms |
| SLOS probabilities | 11 photons / 22 modes | – | 1.93 s | 594.1 ms |
| SLOS probabilities | 12 photons / 24 modes | – | 13.39 s | 3.39 s |

## The density-matrix recurrence on the GPU (`lightsim quantum bench`)

Value and gradient of a lossy heralded-state figure of merit (fidelity x sqrt(probability), 10 % loss) through the Bargmann recurrence of the density matrix: the box of `prod (cutoff^2)` amplitudes is filled level by level on the GPU, only the heralded block is copied back, and the backward pass visits that block only. CPU: the same computation on every core of the host. The first call also builds the box's level order on the host (cached for the following calls of an optimisation).

**RTX PRO 6000 host**

| modes | heralds | signal cutoff | amplitudes | CPU (all cores) | GPU | GPU speed-up | GPU first call |
|---|---|---|---|---|---|---|---|
| 3 | (5, 7) | 40 | 3,686,400 | 38.1 ms | 1.6 ms | 23x | 14.4 ms |
| 4 | (3, 3, 4) | 30 | 5,760,000 | 72.2 ms | 2.0 ms | 36x | 16.2 ms |
| 3 | (8, 8) | 60 | 23,619,600 | 420.1 ms | 5.0 ms | 84x | 57.9 ms |
| 4 | (5, 5, 6) | 30 | 57,153,600 | 1.28 s | 15.2 ms | 84x | 127.2 ms |
| 4 | (5, 5, 7) | 60 | 298,598,400 | beyond the CPU path's 2^28-amplitude limit | 84.3 ms | – | 1.03 s |

**GB10 host**

| modes | heralds | signal cutoff | amplitudes | CPU (all cores) | GPU | GPU speed-up | GPU first call |
|---|---|---|---|---|---|---|---|
| 3 | (5, 7) | 40 | 3,686,400 | 22.4 ms | 8.4 ms | 3x | 15.5 ms |
| 4 | (3, 3, 4) | 30 | 5,760,000 | 46.9 ms | 11.9 ms | 4x | 20.8 ms |
| 3 | (8, 8) | 60 | 23,619,600 | 280.8 ms | 50.5 ms | 6x | 87.3 ms |
| 4 | (5, 5, 6) | 30 | 57,153,600 | 1.21 s | 127.5 ms | 9x | 216.6 ms |
| 4 | (5, 5, 7) | 60 | 298,598,400 | beyond the CPU path's 2^28-amplitude limit | 595.9 ms | – | 1.84 s |

## The portable GPU backend (`lightsim quantum bench --gpu vulkan:N` / `metal:N`)

The same kernels as the CUDA rows above, through the portable backend ([guide/gpu.md](guide/gpu.md)):
f64 on devices with double precision, double-single (`ds`, about 48 significant bits) on any
device and the only choice on Metal. CPU: lightsim.quantum's CPU kernels on every core of the same
host, same inputs, f64. CUDA: the CUDA backend on the same card in the same job. Best of two to
five calls; one run per configuration, so the short memory-bound rows (below a few ms) vary by
tens of percent from run to run. Arrays beyond one storage binding (2.15 GB on Vulkan) go
through the chunked `_big` kernels; "does not fit": larger than one Metal buffer (9.5 GB on the
M1 Pro), where the chunked SLOS kernels are not available.

**Apple M1 Pro (10 CPU cores)**

| kernel | size | CPU (all threads) | portable f64 | portable ds | CUDA |
|---|---|---|---|---|---|
| permanent | n = 10 | 26 µs | – | 947 µs | – |
| permanent | n = 16 | 217 µs | – | 1.3 ms | – |
| permanent | n = 20 | 1.6 ms | – | 2.4 ms | – |
| permanent | n = 24 | 22.1 ms | – | 34.9 ms | – |
| permanent | n = 26 | 95.7 ms | – | 121.2 ms | – |
| permanent | n = 28 | 401.8 ms | – | 511.2 ms | – |
| permanent | n = 30 | – | – | 2.47 s | – |
| permanent | n = 32 | – | – | 11.32 s | – |
| distribution (permanents) | 4 photons / 8 modes | 403 µs | – | 821 µs | – |
| distribution (permanents) | 5 photons / 10 modes | 1.4 ms | – | 2.1 ms | – |
| distribution (permanents) | 6 photons / 12 modes | 7.6 ms | – | 12.5 ms | – |
| distribution (permanents) | 7 photons / 14 modes | 55.9 ms | – | 116.9 ms | – |
| distribution (permanents) | 8 photons / 16 modes | 444.7 ms | – | 960.1 ms | – |
| SLOS probabilities | 6 photons / 12 modes | 1.2 ms | – | 1.2 ms | – |
| SLOS probabilities | 8 photons / 16 modes | 23.1 ms | – | 7.0 ms | – |
| SLOS probabilities | 10 photons / 20 modes | 604.6 ms | – | 189.1 ms | – |
| SLOS probabilities | 11 photons / 22 modes | 4.39 s | – | 1.92 s | – |
| SLOS probabilities | 12 photons / 24 modes | 99.09 s | – | does not fit | – |
| heralded value + gradient | 3 modes, heralds (5, 7), cutoff 40 (3,686,400 amplitudes) | 171.3 ms | – | 30.5 ms | – |
| heralded value + gradient | 4 modes, heralds (3, 3, 4), cutoff 30 (5,760,000 amplitudes) | 222.7 ms | – | 31.0 ms | – |
| heralded value + gradient | 3 modes, heralds (8, 8), cutoff 60 (23,619,600 amplitudes) | 629.8 ms | – | 61.1 ms | – |
| heralded value + gradient | 4 modes, heralds (5, 5, 6), cutoff 30 (57,153,600 amplitudes) | 1.93 s | – | 211.2 ms | – |
| heralded value + gradient | 4 modes, heralds (5, 5, 7), cutoff 60 (298,598,400 amplitudes) | beyond the CPU path | – | 905.1 ms | – |

Peak multiply-add rates, Tflop/s (a double-single multiply-add counts as two operations): portable f32 0.95, double-single 0.14.

**AMD Radeon 8065S (32 CPU threads)**

| kernel | size | CPU (all threads) | portable f64 | portable ds | CUDA |
|---|---|---|---|---|---|
| permanent | n = 10 | 22 µs | 298 µs | 286 µs | – |
| permanent | n = 16 | 128 µs | 471 µs | 385 µs | – |
| permanent | n = 20 | 738 µs | 975 µs | 852 µs | – |
| permanent | n = 24 | 9.9 ms | 14.5 ms | 14.6 ms | – |
| permanent | n = 26 | 41.3 ms | 50.9 ms | 51.5 ms | – |
| permanent | n = 28 | 173.4 ms | 199.3 ms | 199.9 ms | – |
| permanent | n = 30 | – | 892.0 ms | 884.1 ms | – |
| permanent | n = 32 | – | 3.78 s | 3.79 s | – |
| distribution (permanents) | 4 photons / 8 modes | 539 µs | 682 µs | 892 µs | – |
| distribution (permanents) | 5 photons / 10 modes | 825 µs | 1.1 ms | 3.3 ms | – |
| distribution (permanents) | 6 photons / 12 modes | 2.0 ms | 5.3 ms | 11.6 ms | – |
| distribution (permanents) | 7 photons / 14 modes | 9.7 ms | 45.7 ms | 77.1 ms | – |
| distribution (permanents) | 8 photons / 16 modes | 84.1 ms | 521.9 ms | 784.9 ms | – |
| SLOS probabilities | 6 photons / 12 modes | 488 µs | 301 µs | 493 µs | – |
| SLOS probabilities | 8 photons / 16 modes | 3.6 ms | 1.1 ms | 1.1 ms | – |
| SLOS probabilities | 10 photons / 20 modes | 104.7 ms | 56.1 ms | 51.2 ms | – |
| SLOS probabilities | 11 photons / 22 modes | 770.8 ms | 514.9 ms | 470.4 ms | – |
| SLOS probabilities | 12 photons / 24 modes | 4.96 s | 3.87 s | 3.52 s | – |
| heralded value + gradient | 3 modes, heralds (5, 7), cutoff 40 (3,686,400 amplitudes) | 24.3 ms | 5.0 ms | 5.8 ms | – |
| heralded value + gradient | 4 modes, heralds (3, 3, 4), cutoff 30 (5,760,000 amplitudes) | 49.6 ms | 6.1 ms | 6.5 ms | – |
| heralded value + gradient | 3 modes, heralds (8, 8), cutoff 60 (23,619,600 amplitudes) | 160.2 ms | 35.7 ms | 36.1 ms | – |
| heralded value + gradient | 4 modes, heralds (5, 5, 6), cutoff 30 (57,153,600 amplitudes) | 516.2 ms | 86.4 ms | 86.8 ms | – |
| heralded value + gradient | 4 modes, heralds (5, 5, 7), cutoff 60 (298,598,400 amplitudes) | beyond the CPU path | 529.9 ms | 535.4 ms | – |

Peak multiply-add rates, Tflop/s (a double-single multiply-add counts as two operations): portable f32 21.23, f64 0.47, double-single 0.56.

**NVIDIA RTX PRO 6000 (CPU: 128 threads)**

| kernel | size | CPU (all threads) | portable f64 | portable ds | CUDA |
|---|---|---|---|---|---|
| permanent | n = 10 | 39 µs | 205 µs | 219 µs | 183 µs |
| permanent | n = 16 | 133 µs | 293 µs | 315 µs | 330 µs |
| permanent | n = 20 | 504 µs | 383 µs | 423 µs | 443 µs |
| permanent | n = 24 | 4.9 ms | 3.4 ms | 2.7 ms | 2.8 ms |
| permanent | n = 26 | 18.2 ms | 11.4 ms | 8.6 ms | 10.0 ms |
| permanent | n = 28 | 65.2 ms | 44.9 ms | 32.7 ms | 39.1 ms |
| permanent | n = 30 | – | 188.1 ms | 138.0 ms | 184.4 ms |
| permanent | n = 32 | – | 825.7 ms | 784.1 ms | 788.5 ms |
| distribution (permanents) | 4 photons / 8 modes | 1.0 ms | 181 µs | 286 µs | 238 µs |
| distribution (permanents) | 5 photons / 10 modes | 1.2 ms | 1.6 ms | 1.3 ms | 691 µs |
| distribution (permanents) | 6 photons / 12 modes | 6.1 ms | 7.8 ms | 9.2 ms | 4.8 ms |
| distribution (permanents) | 7 photons / 14 modes | 17.7 ms | 66.7 ms | 130.8 ms | 42.8 ms |
| distribution (permanents) | 8 photons / 16 modes | 66.1 ms | 648.3 ms | 842.0 ms | 329.9 ms |
| SLOS probabilities | 6 photons / 12 modes | 1.6 ms | 361 µs | 232 µs | 694 µs |
| SLOS probabilities | 8 photons / 16 modes | 5.9 ms | 1.1 ms | 865 µs | 1.2 ms |
| SLOS probabilities | 10 photons / 20 modes | 72.4 ms | 73.5 ms | 56.0 ms | 18.3 ms |
| SLOS probabilities | 11 photons / 22 modes | 938.9 ms | 819.0 ms | 851.3 ms | 318.7 ms |
| SLOS probabilities | 12 photons / 24 modes | 5.30 s | 5.52 s | 5.67 s | 1.97 s |
| heralded value + gradient | 3 modes, heralds (5, 7), cutoff 40 (3,686,400 amplitudes) | 32.8 ms | 2.9 ms | 2.8 ms | 1.8 ms |
| heralded value + gradient | 4 modes, heralds (3, 3, 4), cutoff 30 (5,760,000 amplitudes) | 61.5 ms | 3.6 ms | 3.9 ms | 2.1 ms |
| heralded value + gradient | 3 modes, heralds (8, 8), cutoff 60 (23,619,600 amplitudes) | 250.2 ms | 58.2 ms | 60.5 ms | 5.6 ms |
| heralded value + gradient | 4 modes, heralds (5, 5, 6), cutoff 30 (57,153,600 amplitudes) | 909.4 ms | 33.3 ms | 129.0 ms | 15.3 ms |
| heralded value + gradient | 4 modes, heralds (5, 5, 7), cutoff 60 (298,598,400 amplitudes) | beyond the CPU path | 174.8 ms | 167.5 ms | 84.0 ms |

Peak multiply-add rates, Tflop/s (a double-single multiply-add counts as two operations): portable f32 27.13, f64 1.43, double-single 2.61; CUDA f32 99.39, f64 1.46.

CUDA backend built with the portable backend against main's CUDA-only build (same card, same job): time ratio 0.99-1.01 on the permanent rows, 0.90-2.15 over the permanent and SLOS rows (the short SLOS rows vary from run to run).

**NVIDIA GB10 (20 CPU cores)**

| kernel | size | CPU (all threads) | portable f64 | portable ds | CUDA |
|---|---|---|---|---|---|
| permanent | n = 10 | 156 µs | 706 µs | 632 µs | 244 µs |
| permanent | n = 16 | 417 µs | 878 µs | 328 µs | 318 µs |
| permanent | n = 20 | 684 µs | 1.3 ms | 1.6 ms | 712 µs |
| permanent | n = 24 | 7.3 ms | 34.5 ms | 30.4 ms | 22.2 ms |
| permanent | n = 26 | 30.7 ms | 119.8 ms | 104.2 ms | 76.9 ms |
| permanent | n = 28 | 115.6 ms | 419.2 ms | 420.2 ms | 322.4 ms |
| permanent | n = 30 | – | 1.61 s | 1.35 s | 1.43 s |
| permanent | n = 32 | – | 4.57 s | 3.51 s | 6.45 s |
| distribution (permanents) | 4 photons / 8 modes | 573 µs | 480 µs | 720 µs | 847 µs |
| distribution (permanents) | 5 photons / 10 modes | 1.2 ms | 1.4 ms | 2.1 ms | 822 µs |
| distribution (permanents) | 6 photons / 12 modes | 8.0 ms | 11.4 ms | 15.6 ms | 7.6 ms |
| distribution (permanents) | 7 photons / 14 modes | 13.0 ms | 106.9 ms | 119.6 ms | 67.1 ms |
| distribution (permanents) | 8 photons / 16 modes | 108.0 ms | 1.05 s | 1.19 s | 694.4 ms |
| SLOS probabilities | 6 photons / 12 modes | 1.3 ms | 1.9 ms | 2.0 ms | 259 µs |
| SLOS probabilities | 8 photons / 16 modes | 7.1 ms | 1.8 ms | 2.4 ms | 2.0 ms |
| SLOS probabilities | 10 photons / 20 modes | 123.3 ms | 253.3 ms | 236.2 ms | 52.5 ms |
| SLOS probabilities | 11 photons / 22 modes | 1.96 s | 2.36 s | 2.24 s | 623.0 ms |
| SLOS probabilities | 12 photons / 24 modes | 12.67 s | 15.63 s | 15.43 s | 3.28 s |
| heralded value + gradient | 3 modes, heralds (5, 7), cutoff 40 (3,686,400 amplitudes) | 23.4 ms | 7.7 ms | 5.5 ms | 7.6 ms |
| heralded value + gradient | 4 modes, heralds (3, 3, 4), cutoff 30 (5,760,000 amplitudes) | 46.4 ms | 7.9 ms | 7.2 ms | 10.9 ms |
| heralded value + gradient | 3 modes, heralds (8, 8), cutoff 60 (23,619,600 amplitudes) | 284.4 ms | 132.0 ms | 132.7 ms | 56.6 ms |
| heralded value + gradient | 4 modes, heralds (5, 5, 6), cutoff 30 (57,153,600 amplitudes) | 1.19 s | 307.9 ms | 315.8 ms | 116.7 ms |
| heralded value + gradient | 4 modes, heralds (5, 5, 7), cutoff 60 (298,598,400 amplitudes) | beyond the CPU path | 1.59 s | 1.66 s | 584.9 ms |

Peak multiply-add rates, Tflop/s (a double-single multiply-add counts as two operations): portable f32 8.28, f64 0.39, double-single 0.61; CUDA f32 28.39, f64 0.40.

CUDA backend built with the portable backend against main's CUDA-only build (same card, same job): time ratio 0.97-1.10 on the permanent rows, 0.85-1.43 over the permanent and SLOS rows (the short SLOS rows vary from run to run).

The portable f32 rate is that of the generated SPIR-V loop, not the device's peak (the CUDA kernel reaches 3.7x more on the GB10).

The CUDA columns come from a binary built with both backends. The ratio lines compare that build with the main branch's CUDA-only build in one earlier job on the same card: the CUDA kernels and their PTX are unchanged, and so are their times within the run-to-run spread.

On the GB10 another process (3.9 GB) appeared on the GPU at the end of the double-single bench.

The Radeon 8065S is an integrated GPU that shares its power budget with the CPU; its clock moves with the load (1.7-3.0 GHz), and long kernels vary by up to 2x between runs (the permanent at n = 30: 0.9-2.0 s).

## Parallel scaling of lightsim.quantum's CPU kernels

Strong scaling: one problem, time against threads, each point in its own process pinned to the first cores of the list. Weak scaling: the problem grows by one size step per doubling of the threads. The kernels use rayon only (BLAS, OpenMP and numba pools at one thread).

### RTX PRO 6000 host

Cores, in the order threads are added: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]. Thread pools: RAYON_NUM_THREADS=t; OpenMP, BLAS, numba: 1.

**Permanent (Glynn, Gray-code chunks)**, strong scaling at 26 n:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 532.5 ms | 1.0 | 100 % | 3.9 / 3.8 |
| 2 | 331.9 ms | 1.6 | 80 % | 3.7 / 3.6 |
| 4 | 187.6 ms | 2.8 | 71 % | 3.7 / 3.7 |
| 8 | 104.8 ms | 5.1 | 64 % | 3.6 / 3.6 |
| 16 | 44.6 ms | 11.9 | 75 % | 3.9 / 3.9 |
| 32 | 29.9 ms | 17.8 | 56 % | 4.5 / 4.5 |
| 64 | 14.2 ms | 37.6 | 59 % | 4.5 / 4.5 |

Weak scaling (one more n per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):

| threads | size | time | efficiency |
|---|---|---|---|
| 1 | 18 | 1.8 ms | 100 % |
| 2 | 19 | 1.9 ms | 100 % |
| 4 | 20 | 2.4 ms | 83 % |
| 8 | 21 | 2.6 ms | 80 % |
| 16 | 22 | 2.5 ms | 87 % |
| 32 | 23 | 3.3 ms | 70 % |
| 64 | 24 | 3.0 ms | 81 % |

**Hafnian (Schur recursion)**, strong scaling at 32 vertices:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 117.3 ms | 1.0 | 100 % | 3.8 / 3.8 |
| 2 | 76.4 ms | 1.5 | 77 % | 3.7 / 3.7 |
| 4 | 42.2 ms | 2.8 | 69 % | 3.6 / 3.6 |
| 8 | 19.5 ms | 6.0 | 75 % | 3.5 / 3.5 |
| 16 | 11.3 ms | 10.4 | 65 % | 3.4 / 3.4 |
| 32 | 6.3 ms | 18.5 | 58 % | 3.5 / 3.5 |
| 64 | 3.1 ms | 37.4 | 58 % | 3.4 / 3.4 |

Weak scaling (one more vertice per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):

| threads | size | time | efficiency |
|---|---|---|---|
| 1 | 24 | 2.3 ms | 100 % |
| 2 | 26 | 6.8 ms | 40 % |
| 4 | 28 | 10.0 ms | 32 % |
| 8 | 30 | 9.6 ms | 38 % |
| 16 | 32 | 13.1 ms | 32 % |
| 32 | 34 | 12.4 ms | 38 % |
| 64 | 36 | 13.0 ms | 40 % |

**Loop hafnian (Schur recursion)**, strong scaling at 32 vertices:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 211.7 ms | 1.0 | 100 % | 4.1 / 4.1 |
| 2 | 98.6 ms | 2.1 | 107 % | 6.4 / 6.5 |
| 4 | 46.5 ms | 4.6 | 114 % | 6.4 / 6.4 |
| 8 | 28.3 ms | 7.5 | 94 % | 6.3 / 6.3 |
| 16 | 14.7 ms | 14.4 | 90 % | 6.4 / 6.4 |
| 32 | 7.2 ms | 29.2 | 91 % | 6.2 / 6.2 |
| 64 | 4.5 ms | 47.3 | 74 % | 6.2 / 6.2 |

Weak scaling (one more vertice per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):

| threads | size | time | efficiency |
|---|---|---|---|
| 1 | 24 | 5.8 ms | 100 % |
| 2 | 26 | 16.0 ms | 42 % |
| 4 | 28 | 14.1 ms | 56 % |
| 8 | 30 | 13.5 ms | 67 % |
| 16 | 32 | 15.0 ms | 68 % |
| 32 | 34 | 18.5 ms | 63 % |
| 64 | 36 | 17.8 ms | 73 % |

**Torontonian (recursive factorisations)**, strong scaling at 18 modes:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 26.8 ms | 1.0 | 100 % | 5.7 / 5.7 |
| 2 | 13.3 ms | 2.0 | 101 % | 5.5 / 5.5 |
| 4 | 7.1 ms | 3.8 | 95 % | 5.6 / 5.6 |
| 8 | 3.7 ms | 7.3 | 91 % | 5.5 / 5.5 |
| 16 | 2.1 ms | 12.9 | 81 % | 5.2 / 5.2 |
| 32 | 2.2 ms | 12.2 | 38 % | 7.6 / 7.6 |
| 64 | 1.0 ms | 26.6 | 42 % | 7.2 / 7.2 |

Weak scaling (one more mode per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):

| threads | size | time | efficiency |
|---|---|---|---|
| 1 | 12 | 296 µs | 100 % |
| 2 | 13 | 330 µs | 97 % |
| 4 | 14 | 493 µs | 70 % |
| 8 | 15 | 512 µs | 72 % |
| 16 | 16 | 612 µs | 64 % |
| 32 | 17 | 821 µs | 51 % |
| 64 | 18 | 820 µs | 54 % |

**Repeated-row permanent (Glynn over multiplicities), 8 x 8**, strong scaling at 32 photons:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 7.9 ms | 1.0 | 100 % | 5.6 / 5.6 |
| 2 | 4.4 ms | 1.8 | 90 % | 5.4 / 5.4 |
| 4 | 2.4 ms | 3.3 | 81 % | 5.4 / 5.4 |
| 8 | 1.3 ms | 6.2 | 77 % | 5.4 / 5.4 |
| 16 | 759 µs | 10.4 | 65 % | 5.3 / 5.3 |
| 32 | 471 µs | 16.7 | 52 % | 5.3 / 5.3 |
| 64 | 590 µs | 13.3 | 21 % | 5.3 / 5.3 |

**Full distribution (SLOS), N photons in 2N modes**, strong scaling at 8 photons:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 40.3 ms | 1.0 | 100 % | 5.3 / 5.3 |
| 2 | 24.1 ms | 1.7 | 84 % | 5.3 / 5.3 |
| 4 | 15.7 ms | 2.6 | 64 % | 5.4 / 5.8 |
| 8 | 9.6 ms | 4.2 | 52 % | 5.7 / 5.7 |
| 16 | 7.3 ms | 5.5 | 34 % | 5.7 / 8.1 |
| 32 | 6.1 ms | 6.6 | 21 % | 8.2 / 8.2 |
| 64 | 5.2 ms | 7.8 | 12 % | 7.8 / 11.8 |

**Threshold distribution (2^m click patterns)**, strong scaling at 16 modes:

| threads | time | speed-up | efficiency | load before / after |
|---|---|---|---|---|
| 1 | 279.1 ms | 1.0 | 100 % | 11.1 / 11.1 |
| 2 | 142.8 ms | 2.0 | 98 % | 10.5 / 10.3 |
| 4 | 85.5 ms | 3.3 | 82 % | 9.7 / 9.8 |
| 8 | 44.6 ms | 6.3 | 78 % | 9.5 / 9.5 |
| 16 | 24.2 ms | 11.6 | 72 % | 9.3 / 9.3 |
| 32 | 16.0 ms | 17.4 | 54 % | 9.0 / 9.0 |
| 64 | 9.7 ms | 28.7 | 45 % | 8.6 / 8.4 |

Weak scaling (one more mode per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):

| threads | size | time | efficiency |
|---|---|---|---|
| 1 | 10 | 1.7 ms | 100 % |
| 2 | 11 | 2.1 ms | 90 % |
| 4 | 12 | 2.4 ms | 87 % |
| 8 | 13 | 3.2 ms | 71 % |
| 16 | 14 | 4.0 ms | 61 % |
| 32 | 15 | 5.3 ms | 48 % |
| 64 | 16 | 9.7 ms | 28 % |

## Where each hafnian algorithm is fastest

The size thresholds of the automatic choice come from these measurements over several matrix structures (`benchmarks/quantum/crossover.py`).

**RTX PRO 6000 host, 1 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.30 |
| hafnian | 16 | matchings (7) | 1.29 |
| hafnian | 18 | matchings (7) | 1.30 |
| hafnian | 20 | matchings (7) | 1.29 |
| hafnian | 22 | matchings (7) | 1.31 |
| hafnian | 24 | matchings (7) | 1.30 |
| hafnian | 26 | matchings (7) | 2.40 |
| hafnian | 28 | matchings (7) | 1.13 |
| loop hafnian | 14 | matchings (7) | 1.30 |
| loop hafnian | 16 | matchings (7) | 1.29 |
| loop hafnian | 18 | matchings (7) | 1.12 |
| loop hafnian | 20 | matchings (7) | 1.00 |
| loop hafnian | 22 | matchings (7) | 2.46 |
| loop hafnian | 24 | matchings (7) | 1.13 |
| loop hafnian | 26 | matchings (7) | 1.83 |
| loop hafnian | 28 | matchings (7) | 1.52 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 16 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.30 |
| hafnian | 16 | matchings (7) | 1.31 |
| hafnian | 18 | matchings (3), traces (3), schur (1) | 1.29 |
| hafnian | 20 | schur (6), traces (1) | 1.14 |
| hafnian | 22 | schur (6), traces (1) | 1.34 |
| hafnian | 24 | schur (6), traces (1) | 1.48 |
| hafnian | 26 | schur (7) | 1.32 |
| hafnian | 28 | schur (7) | 2.03 |
| loop hafnian | 14 | matchings (6), schur (1) | 1.02 |
| loop hafnian | 16 | traces (6), schur (1) | 1.91 |
| loop hafnian | 18 | traces (5), schur (2) | 1.53 |
| loop hafnian | 20 | schur (6), traces (1) | 1.27 |
| loop hafnian | 22 | schur (7) | 1.12 |
| loop hafnian | 24 | schur (7) | 1.72 |
| loop hafnian | 26 | schur (7) | 1.30 |
| loop hafnian | 28 | schur (7) | 1.01 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 2 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.33 |
| hafnian | 16 | matchings (7) | 1.28 |
| hafnian | 18 | matchings (7) | 1.16 |
| hafnian | 20 | matchings (7) | 1.30 |
| hafnian | 22 | matchings (7) | 1.29 |
| hafnian | 24 | matchings (7) | 1.30 |
| hafnian | 26 | matchings (6), schur (1) | 2.63 |
| hafnian | 28 | matchings (7) | 1.63 |
| loop hafnian | 14 | matchings (7) | 1.00 |
| loop hafnian | 16 | matchings (7) | 1.02 |
| loop hafnian | 18 | matchings (7) | 1.28 |
| loop hafnian | 20 | matchings (7) | 2.86 |
| loop hafnian | 22 | matchings (7) | 2.61 |
| loop hafnian | 24 | schur (4), matchings (3) | 1.53 |
| loop hafnian | 26 | schur (5), matchings (2) | 2.00 |
| loop hafnian | 28 | schur (7) | 2.09 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 32 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.01 |
| hafnian | 16 | matchings (7) | 1.31 |
| hafnian | 18 | traces (7) | 1.63 |
| hafnian | 20 | traces (7) | 1.44 |
| hafnian | 22 | schur (6), traces (1) | 1.22 |
| hafnian | 24 | schur (7) | 1.42 |
| hafnian | 26 | schur (7) | 1.18 |
| hafnian | 28 | schur (7) | 1.15 |
| loop hafnian | 14 | matchings (7) | 1.29 |
| loop hafnian | 16 | traces (7) | 1.69 |
| loop hafnian | 18 | traces (7) | 1.72 |
| loop hafnian | 20 | traces (5), schur (2) | 1.27 |
| loop hafnian | 22 | schur (7) | 1.06 |
| loop hafnian | 24 | schur (7) | 1.23 |
| loop hafnian | 26 | schur (7) | 1.68 |
| loop hafnian | 28 | schur (7) | 1.40 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 4 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.15 |
| hafnian | 16 | matchings (7) | 1.61 |
| hafnian | 18 | matchings (7) | 1.30 |
| hafnian | 20 | matchings (7) | 2.45 |
| hafnian | 22 | matchings (5), schur (2) | 1.52 |
| hafnian | 24 | matchings (4), schur (3) | 1.08 |
| hafnian | 26 | schur (6), matchings (1) | 1.29 |
| hafnian | 28 | schur (7) | 1.22 |
| loop hafnian | 14 | matchings (7) | 1.00 |
| loop hafnian | 16 | matchings (7) | 1.14 |
| loop hafnian | 18 | schur (4), matchings (3) | 2.00 |
| loop hafnian | 20 | schur (6), matchings (1) | 1.18 |
| loop hafnian | 22 | schur (7) | 1.30 |
| loop hafnian | 24 | schur (7) | 1.29 |
| loop hafnian | 26 | schur (7) | 1.32 |
| loop hafnian | 28 | schur (7) | 1.18 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 64 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 1.30 |
| hafnian | 16 | matchings (7) | 1.29 |
| hafnian | 18 | matchings (5), traces (2) | 1.26 |
| hafnian | 20 | traces (7) | 1.42 |
| hafnian | 22 | traces (7) | 1.55 |
| hafnian | 24 | schur (7) | 1.09 |
| hafnian | 26 | schur (7) | 1.09 |
| hafnian | 28 | schur (7) | 1.07 |
| loop hafnian | 14 | matchings (7) | 1.31 |
| loop hafnian | 16 | matchings (4), traces (3) | 1.31 |
| loop hafnian | 18 | traces (7) | 1.57 |
| loop hafnian | 20 | traces (7) | 1.84 |
| loop hafnian | 22 | traces (7) | 1.36 |
| loop hafnian | 24 | schur (7) | 1.07 |
| loop hafnian | 26 | schur (7) | 1.15 |
| loop hafnian | 28 | schur (7) | 6.21 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

**RTX PRO 6000 host, 8 thread(s)**: fastest algorithm by size (over the matrix structures banded, gbs_pure, random, rank2, real, repeated, sparse); `auto` time relative to the fastest, worst structure:

| kernel | vertices | fastest (structures) | auto / fastest, worst |
|---|---|---|---|
| hafnian | 14 | matchings (7) | 2.21 |
| hafnian | 16 | matchings (7) | 1.65 |
| hafnian | 18 | schur (6), matchings (1) | 1.41 |
| hafnian | 20 | schur (6), matchings (1) | 1.53 |
| hafnian | 22 | schur (7) | 1.38 |
| hafnian | 24 | schur (7) | 1.22 |
| hafnian | 26 | schur (7) | 1.05 |
| hafnian | 28 | schur (7) | 1.13 |
| loop hafnian | 14 | matchings (5), schur (2) | 1.48 |
| loop hafnian | 16 | schur (5), traces (2) | 1.58 |
| loop hafnian | 18 | schur (7) | 1.44 |
| loop hafnian | 20 | schur (7) | 6.24 |
| loop hafnian | 22 | schur (7) | 1.04 |
| loop hafnian | 24 | schur (7) | 1.16 |
| loop hafnian | 26 | schur (7) | 1.16 |
| loop hafnian | 28 | schur (7) | 1.40 |

Largest relative error against the exact sum over matchings: schur 1.2e-09, traces 1.6e-08.

## What was not compared, and why

* **Gaussian boson sampling (drawing samples).** lightsim.quantum has no
  sampler. It computes probabilities and distributions only.
* **Piquasso's permanents, repeated permanents and boson-sampling
  distributions on the GB10 host.** Piquasso has no aarch64 wheel. Its
  source build compiles but returns wrong permanents (a 2 x 2 test case is
  already wrong, at -O3 and -O2; a GCC array-bounds warning points at the
  cause). Those rows are excluded there. Its hafnians, torontonians and
  Gaussian probabilities from the same build agree with lightsim.quantum and
  are included. On the RTX PRO 6000 host Piquasso is the official x86_64
  wheel and every row agrees.
* **Strawberry Fields' Fock backend for boson-sampling distributions.** It
  keeps a density matrix with `cutoff^(2 modes)` entries once Fock states are
  prepared. Earlier measurements: 66 s for 3 photons in 6 modes, and out of
  memory at 3 photons in 8 modes. It is not the tool for this task, so it is
  not timed here.
* **Strawberry Fields and Piquasso on the lossy heralded state with
  gradients.**
  * Strawberry Fields' TensorFlow backend would need a density matrix with
    `cutoff^(2 modes)` entries.
  * Piquasso's gradients go through its pure-state Fock simulator.
  * Both are timed on the pure state only. MrMustard is timed on both.
* **What the gradients are with respect to.** lightsim.quantum differentiates
  with respect to every complex entry of the device matrix (and the
  squeezings). MrMustard differentiates with respect to the squeezings and
  its unitary parametrisation. Strawberry Fields and Piquasso differentiate
  with respect to the squeezings. Same value, different numbers of
  derivatives: the comparison favours the others.
* **Truncation.**
  * The Walrus's and MrMustard's heralded values and gradients are
    normalised by the truncated trace of the signal state; lightsim.quantum
    uses the exact heralding probability. The values differ by the
    truncation (1e-16 to 1e-12 at these cutoffs).
  * Piquasso truncates the total photon number rather than each mode.
* **Lumerical qINTERCONNECT.** It is licensed software; no published speed
  figures for these computations were found, so nothing is quoted.

* **The Walrus and Perceval** have no GPU path. Their rows are CPU only.
* **No GPU runs on the GB10 for MrMustard and Strawberry Fields.**
  Strawberry Fields 0.23 needs TensorFlow 2.15, which has no aarch64 CUDA
  build. MrMustard 0.7.3 (its last release on PyPI) fails on TensorFlow 2.18
  and later (Keras 3), and on the RTX PRO 6000 TensorFlow 2.18 also failed to
  launch kernels on the Blackwell card. Both were therefore run on TensorFlow
  2.15 on the RTX PRO 6000 only, where its kernels are compiled just in time
  for the card. That compilation is in the first-call times, not the medians.
* **Piquasso's TensorFlow gradient on the GB10** ran on the CPU: the
  aarch64 TensorFlow 2.21 build saw no GPU. Those rows are dropped from the
  GPU tables rather than labelled GPU. Its JAX connector did use the GB10's
  GPU, for the pure-Fock simulator.
* **lightsim.quantum's GPU kernels cover permanents, SLOS and the
  density-matrix recurrence.** The last one is used by the lossy
  heralded-state gradients. Hafnians, torontonians, Gaussian states,
  state-vector heralding and the pure-state gradients run on its CPU, so for
  those workloads there is no GPU-against-GPU row.
* **Torontonians at 20 modes:** The Walrus, Piquasso and lightsim.quantum
  differ from each other by 2e-4 to 9e-4 relative. That is the cancellation
  limit of a 2^20-term alternating sum in double precision; none of them is
  wrong. Results are excluded only when they differ by more than 1e-2.
