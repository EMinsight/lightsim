## Summary notes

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
* Where the other packages use a GPU for workloads lightsim.quantum runs
  only on its CPU (MrMustard and Strawberry Fields on TensorFlow, Piquasso's
  gradient), lightsim.quantum's CPU is still faster: 1.9-13000x. That is
  listed separately because it is not a like-for-like comparison.

The lines below are generated from the result files. They give every range
and name every case where another package is faster.

GPU_SUMMARY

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

## Not compared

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
