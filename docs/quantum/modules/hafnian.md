# Hafnians and torontonians

`lightsim_quantum::hafnian`

* **Hafnian** (Björklund, Gupt, Quesada, ACM JEA 24 (2019)): for a 2n x 2n
  symmetric `A`, `haf(A) = sum_{S subset [n]} (-1)^(n - |S|) [eta^n]
  det(1 - eta (A X)_S)^(-1/2)`; `X` swaps the vertices of the fixed pairs
  `(2i, 2i+1)`. Three evaluations, chosen by size and by the threads the
  call can use (see "Choosing the evaluation" below):
  * **small matrices** (up to 18 vertices, 16 with loops, on any number of
    threads; up to 28 and 26 on one): the sum over perfect matchings, memoised on the
    sets of unmatched vertices. Matching the lowest vertex first, after `s`
    steps the set is a subset of `[s, n)`, so only a Fibonacci number of sets
    (`~1.618^n`) is ever reached: 1597 for 16 vertices, against `2^15`.
    * The sets of each step are enumerated in colexicographic order, so a
      set's index is its rank, and the rank of each successor follows from
      prefix sums of binomials.
    * Exact (no cancellation) and single-threaded.
  * **trace sum** (from 32 threads up to 22 vertices): each
    subset on its own, through the characteristic polynomial of `(A X)_S`
    (Householder reduction to Hessenberg form, La Budde's recurrence,
    Newton's identities): `O(|S|^3)` per subset, summed in parallel.
  * **otherwise**: a Schur recursion over the subsets.
    `det(1 - eta (A X)_S)` is the product of the 2 x 2 pivot determinants
    met when the pairs of `S` are eliminated from `M(eta) = 1 - eta A X` by
    block Gaussian elimination. The elimination is done in power series
    truncated after `eta^n`; every pivot is the identity at `eta = 0`, so no
    pivoting is needed.
    * A depth-first walk adds one pair at a time after the last one of its
      parent. It keeps the Schur complement of the pairs not yet
      considered, so a subset costs one pivot and an update of the later
      pairs: `O(n^2)` per subset, `O(n^2 2^n)` in all, against `O(n^3 2^n)`.
    * Half of each update is a copy: every Schur complement of `M` keeps
      the symmetry `(v, w) -> (w^1, v^1)` (`w^1` the partner vertex of `w`).
    * Subtrees are walked in parallel, down to pieces of 8 subsets. The
      subtrees are very unequal (child `i` of a node holds `2^(n-1-i)`
      subsets), so a piece must be small next to a thread's share: with 64
      subsets per piece the GB10's median time at 8-10 threads was up to
      2.3x its minimum; with 8 it is within 1.10x, and 16-22 vertices are
      1.2-1.9x faster. 4 is no better than 8.
    * This is our construction from the formula above and the reuse of
      factorisations across subsets that Kaposi et al. (arXiv:2109.04528)
      use for torontonians.
    * It is also the more accurate of the two subset sums: against the
      exact matching sum at 20-24 vertices it agrees to 1e-12-1e-15
      relative, the characteristic-polynomial route to 1e-11.
* **Loop hafnian**: the term of `S` is multiplied by `exp(eta d^T X (1 - eta
  (A X)_S)^-1 d / 2)`, `d` the diagonal of `A_S`. In the Schur recursion that
  is the Schur complement of one bordered row (`-eta d^T X`) and column
  (`d`), eliminated with the pairs. Odd sizes are padded with a unit loop.
* **Repeated** (`hafnian_repeated`): the matrix is expanded (cost grows with
  the total photon number).
* **Photon-number probabilities of pure states**
  ([../guide/gaussian.md](../guide/gaussian.md)): the loop hafnian of the
  block-diagonal matrix `B + conj(B)` is the product of the loop hafnians of
  the two blocks, each of half the size. That is `2^(N/2)` terms instead of
  `2^N` for N photons; mixed states use the full matrix.
* **Torontonian**: `Tor(O) = sum_{Z subset [m]} (-1)^(m - |Z|) /
  sqrt(det(1 - O_Z))` in the pair ordering.
  * The recursive algorithm of Kaposi, Kolarovszki, Kozsik, Zimborás and
    Rakyta (arXiv:2109.04528), with LU factors in place of their Cholesky
    factors so that non-Hermitian `O` work too.
  * Each subset borders its parent's `1 - O_Z` by two rows and columns. A
    node keeps the columns of the later modes solved by its `L` factor, so
    a subset costs `O(|Z|)` per later mode instead of a new `O(|Z|^3)`
    factorisation.
  * For Hermitian `1 - O` (physical inputs, `1 - O = Q^-1`) only the upper
    factor is computed, and the determinants are real and positive.
  * A vanishing pivot falls back to one determinant per subset.
  * Threshold distributions of Gaussian states use the equivalent
    vacuum-probability form with displacement
    ([../guide/gaussian.md](../guide/gaussian.md)).

## Choosing the evaluation

The matching sum is single-threaded and does the least work at small
sizes; the subset sums are threaded. So the choice depends on the threads
the call can use: all of the pool for a single call, one inside a batch
(each item runs on one thread).

| vertices | hafnian: matching sum up to | loop hafnian: matching sum up to |
|---|---|---|
| up to 16 | any number of threads | any number of threads |
| 18 | any number of threads | 4 threads |
| 20 | 4 threads | 2 threads |
| 22 | 2 threads | 2 threads |
| 24-26 | 2 threads | 1 thread |
| 28 | 1 thread | never |

Past those limits:
* the trace sum from 32 threads up to 22 vertices;
* the Schur recursion otherwise.

**How the rule was chosen.** Its limits are the ones with the smallest
worst-case time over the fastest evaluation, over:
* two hosts: the GB10 (20 Arm cores, ten fast and ten slow; 1, 2, 4, 8,
  10 and 20 threads) and the RTX PRO 6000 host's CPU (64 equal x86 cores;
  1 to 64 threads);
* seven matrix structures: random complex, real, rank 2, banded, sparse, a
  pure GBS matrix, rows repeated in pairs;
* two ways of calling:
  * back to back (minimum time, since the shared x86 host's other jobs
    inflate single medians);
  * after 50 us of serial work on the calling thread (`crossover.py
    --gap-us 50`, median), as in a program that does anything between
    kernel calls. Idle worker threads have gone to sleep by then, and a
    threaded call pays for waking them.

**Where the two hosts differ.**
* The x86 cores keep the matching sum fastest up to larger sizes: 26
  vertices with loops on one thread, and 22 with loops on two.
* On 32-64 equal cores the trace sum is 1.1-1.9x faster than the Schur
  recursion at 18-22 vertices, after a gap too. On the GB10's 20 threads
  it was up to 7x slower after a gap, because the slow cores finish their
  subsets late. So the switch lies between 20 and 32 threads.
* The previous rule, tuned on the GB10 alone, was up to 2.9x off on the
  x86 host (loop hafnian, 22 vertices, 2 threads), against 1.3x now.

The worst case of the rule, per host and thread count (time of the chosen
evaluation over the fastest, worst structure, 14-28 vertices; back to back /
after a gap):

| host | threads | hafnian | loop hafnian |
|---|---|---|---|
| GB10 | 1 | 1.00 | 1.15 |
| GB10 | 2 | 1.31 / 1.02 | 1.42 / 1.38 |
| GB10 | 4 | 1.15 / 1.11 | 1.54 / 1.47 |
| GB10 | 8 | 1.38 / 1.07 | 1.60 / 1.19 |
| GB10 | 10 | 1.56 / 1.18 | 1.77 / 1.33 |
| GB10 | 20 | 1.43 / 1.00 | 1.55 / 1.00 |
| RTX PRO 6000 host | 1 | 1.00 | 1.19 |
| RTX PRO 6000 host | 2 | 1.63 | 1.31 |
| RTX PRO 6000 host | 4 | 1.22 / 1.34 | 1.29 / 1.26 |
| RTX PRO 6000 host | 8 | 1.55 | 2.54 |
| RTX PRO 6000 host | 16 | 1.23 / 1.04 | 1.77 / 1.31 |
| RTX PRO 6000 host | 32 | 1.46 | 1.99 |
| RTX PRO 6000 host | 64 | 1.25 / 1.31 | 1.29 / 1.26 |

**Worst cell.** The loop hafnian at 16 vertices on 8 x86 threads: there
the Schur recursion is 2.5x faster. On the GB10's 20 threads, the same
switch would make that size 3x slower.

**Data.**
* GB10: `benchmarks/quantum/results/crossover_gb10_t*.json` and
  `crossover_gb10_gap50_t*.json`.
* RTX PRO 6000 host: `crossover_linux_x86_64_rtxpro6000_t*.json` and
  `crossover_linux_x86_64_rtxpro6000_gap50_t{4,16,64}.json`.
* The `auto` rows in these files used the rule in force when they were
  measured.

The core-count limit: an A725 (slow) core does about 0.2 of the FP64 work
of an X925 (fast) core in these kernels, so ten fast plus ten slow cores
are worth about 12 fast ones, and parallel efficiency at 20 threads
(against one fast core) cannot pass about 0.6.

Accuracy. The subset sums (eigenvalue traces, Schur recursion) cancel:
their terms are larger than the result, more so when the hafnian is small
against the matrix's entries.
* On banded matrices, against the exact sum over matchings at 34 x 34:
  * Schur recursion: 1.7e-7 relative error (3.6e-8 at 30 x 30);
  * the characteristic-polynomial route used before: 4.5e-3 (4.4e-6 at
    30 x 30).
* On random complex matrices at 20-24 vertices: Schur 1e-15 to 2e-12,
  characteristic polynomials up to 4e-11.
* When the digits matter, `method="matchings"` (Python) or
  `HafnianMethod::Matchings` (Rust) is exact. Its cost grows as `1.618^n`:
  about 1 s at 34 vertices.

The torontonian is an alternating sum of `2^m` terms of order one. An
all-click probability far below `1e-16 x 2^m` is below what double
precision resolves. That happens for weakly squeezed, very lossy states at
15 or more modes (for example squeezing 0.4, 50 % loss: all-click
probabilities around 1e-16 and below). The recursive and the
one-determinant-per-subset routes then return different rounding noise
(relative differences of order one in the generality check), as would any
package; their difference relative to the sum of the terms' magnitudes stays
at 1e-18 (validation case).

Checks:
* brute-force sums over perfect matchings (with and without loops);
* `haf(J_2n) = (2n-1)!!` and `haf([[0, B], [B^T, 0]]) = perm(B)`;
* the Schur recursion against the matching sum (18 and 24 vertices) and
  against the characteristic-polynomial route (28 vertices);
* the recursive torontonian against one determinant per subset (agreement
  measured against the sum of the terms' magnitudes, since the alternating
  sum cancels);
* the all-click probability of a Gaussian state against the
  inclusion-exclusion sum;
* the half-size path for pure states against the full loop hafnian;
* The Walrus at test time.
