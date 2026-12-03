# SLOS: all output amplitudes at once

`lightsim_quantum::fock::slos_*`, `lightsim_quantum_cuda::Gpu::slos_probabilities`

Writing the output state as `sum_t c(t) prod_r (a_r^dag)^(t_r) |0>`, each
photon entering mode `s_k` maps the coefficients of `k-1` photons to those of
`k` photons, `c(t) = sum_{r: t_r > 0} U[r, s_k] c(t - e_r)`; the Fock
amplitude is `c(t) sqrt(prod t!) / sqrt(prod s!)` (the strong simulation of
Heurtel et al., Quantum 7, 931 (2023)). The cost is `sum_k C(M+k-1, k) M`
instead of a permanent per outcome.

Occupations are indexed by the stars-and-bars rank (colexicographic order of
the bar positions `b_i = t_0 + ... + t_(i-1) + i - 1`): `rank = sum_i C(b_i, i)`.
Removing a photon from mode r lowers every bar to its right by one, so the
predecessor's rank is `rank - sum_{i > r} C(b_i - 1, i - 1)`, a suffix sum.
The CPU walks the occupations of each level in rank order in chunks (each
chunk unranks its first index):
* A level with less than 65536 outcomes x modes (about 0.2 ms of work)
  runs on the calling thread.
* Larger levels are split into about eight chunks per thread, 256 to 4096
  outcomes each.
* Why: on 64 equal x86 cores, handing chunks to the thread pool costs about
  50 us per level, so small levels split into many chunks were up to 2x
  slower than one thread. On the GB10's ten fast and ten slow cores, a few
  large chunks were up to 5x slower whenever a slow core took one, and the
  calling thread may itself sit on a slow core: a limit of 131072 made 7
  photons in 14 modes 1.9x slower there.
* Against the build before the speed work, full distributions of 3-9
  photons are as fast or faster on both hosts. One exception: 6 photons in
  12 modes on 64 x86 threads is 1.18x slower.
* Against the previous chunk rule (always split from 2048 outcomes):
  * x86: up to 2.1x faster for small distributions;
  * GB10: 1.1-1.24x slower at 6-8 photons in 12-16 modes.
  The two hosts disagree there, and the limit is the compromise.
* Data:
  * the chunk-minimum sweep: `benchmarks/quantum/results/slos_chunks_{gb10,rtxpro6000}.jsonl`;
  * the checks: `benchmarks/quantum/results/slos_check_{gb10,rtxpro6000}.jsonl`.

The GPU gives each thread one index,
which it unranks by binary search over the binomial table while accumulating
the suffix sums.

Lossy circuits are dilated first and the loss modes summed over;
`distribution_no_loss` applies SLOS to the transfer matrix itself (outcomes
with every photon detected).
