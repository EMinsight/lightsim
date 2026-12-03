# Permanents

`lightsim_quantum::permanent`

The amplitude for photons entering occupation `s` of an interferometer `U` to
leave in occupation `t` is `perm(U[t, s]) / sqrt(prod s! prod t!)`, rows and
columns repeated by their occupations.

* **Glynn** (`glynn`): `perm(A) = 2^(1-n) sum_delta (prod delta_k) prod_j
  sum_i delta_i a_ij` over `delta in {+1, -1}^n` with `delta_0 = +1`. A
  Gray-code walk flips one `delta` per step and updates the column sums in
  `O(n)`: `O(2^(n-1) n)` in all.
* **Walks in SIMD lanes**: walks that start on multiples of a power of two
  `p` flip the same row at each of their first `p` steps (the row is the
  lowest set bit of the step number). Eight such walks therefore run side by
  side, one per SIMD lane (`wide::f64x8`: NEON or SSE2 registers), with only
  the signs differing per lane. The product of the column sums is a chain of
  complex multiplications, and the lanes compute eight at once. The serial
  and the threaded walk both split their range into aligned power-of-two
  blocks, so every block but the shortest (under 32 steps) runs in lanes.
  On the GB10 this made the permanent faster at every size from 10 to 24
  and every thread count from 1 to 20 (three matrices per size;
  `benchmarks/quantum/results/permanent_gb10.json`):
  * one thread: 1.7x at n = 10, 2.1-2.25x from n = 12;
  * 2-20 threads: 1.2-2.7x (median), at least 1.10x for every matrix.
* **Ryser** (`ryser`): `perm(A) = (-1)^n sum_S (-1)^|S| prod_i sum_{j in S}
  a_ij` with a Gray-code walk over column subsets, `O(2^n n)`.
* **Threads** (`glynn_parallel`, used by `permanent` from n = 15): the walk is
  split into power-of-two chunks whose start state comes from the Gray code of
  the chunk's first index: about eight per thread, so that slow cores take
  fewer, and never shorter than one lane block (256 steps), so that every
  chunk runs in lanes. On the GB10's 10 fast cores a 26 x 26 permanent runs
  8.7x faster than on one (efficiency 0.87); all 20 cores add 1.3x more.
  * **After idle time.** When the caller has done 50 us of other work, the
    idle threads have gone to sleep, and a threaded call pays for waking
    them. GB10, ms per call (median of three matrices):

    | n | 1 thread | 4, back to back / after gap | 10 | 20 |
    |---|---|---|---|---|
    | 15 | 0.097 | 0.035 / 0.040 | 0.027 / 0.080 | 0.028 / 0.42 |
    | 16 | 0.19 | 0.058 / 0.064 | 0.037 / 0.10 | 0.045 / 0.36 |
    | 18 | 0.82 | 0.22 / 0.22 | 0.11 / 0.13 | 0.11 / 0.16 |
    | 20 | 3.6 | 0.91 / 1.08 | 0.42 / 0.44 | 0.32 / 0.44 |

    On 2-4 threads the gap costs at most 1.2x; on 8-10 threads up to 3x at
    n = 15-19; on 20 threads (ten of them slow cores) up to 15x, so that at
    n = 15-16 the call is slower than on one thread. A program that calls
    single small permanents between other work can use a smaller pool, or
    `permanent_batch`, whose items each run on one thread.
* **Repeated rows and columns** (`permanent_repeated`): Glynn's formula with
  multiplicities (Chin and Huh, Sci. Rep. 8, 6101 (2018); Shchesnovich,
  arXiv:1904.02013). The signs of the copies of a row enter only through the
  number `k_i` of minus signs:
  `perm = 2^-(N-1) sum_k (-1)^(sum k) C(r_0 - 1, k_0) prod_(i>0) C(r_i, k_i)
  prod_j (sum_i (r_i - 2 k_i) a_ij)^(c_j)`, with one copy of the
  smallest-multiplicity row fixed to `+1`.
  * The sum runs over the side (rows or columns) with fewer terms, and the
    matrix is never expanded.
  * Inner digits update the column sums incrementally; outer digits are
    split across threads.
* **GPU** (`lightsim-quantum-cuda`): the chunked walk on ~10^5 threads, and a
  batch kernel (one permanent per thread).

Accuracy. Both sums cancel heavily: for an n x n complex Gaussian matrix the
permanent's magnitude is about `sqrt(n!)` while the terms are much larger, so
relative errors grow with n in double precision. In the validation suite
Glynn and Ryser agree to 9e-11 at n = 20 and 4e-9 at n = 24; the GPU's
chunked sums agree with the CPU's to within that spread.
