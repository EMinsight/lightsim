# Differentiable simulation

`lightsim_quantum::diff` (Rust) and `lightsim.quantum.diff` (Python) compute
figures of merit of quantum circuits together with their exact gradients by
reverse-mode differentiation. The gradients are taken with respect to the
entries of the circuit's complex transfer matrices (lossy, rectangular, one
per frequency) and with respect to the source, squeezer, displacement and
detector parameters. With lightsim's adjoint method they give the gradient of
a quantum figure of merit with respect to the design density of a device:

```text
density -> lightsim (FDTD + adjoint) -> S[m, n, k] -> lightsim.quantum -> L
                                 dL/d(density) <- lightsim's vjp <- dL/dS
```

The guide [Inverse design](../guide/inverse-design.md) shows how to use it.
This page describes how it works and what it was checked against.

## The tape

A `Tape` records every operation on complex matrices (scalars are 1 x 1).
Running the record backwards gives the gradient of a real output with
respect to every input. The gradient convention is lightsim's:

    g = dL/dRe(z) + i dL/dIm(z),        dL = Re(conj(g) dz),

which is also what `torch.Tensor.grad` holds. For a real parameter,
`dL/dx = Re(g)`. Each operation has a hand-written backward rule in this
convention:

* For a holomorphic map `y = f(x)`, `g_x = conj(f'(x)) g_y`.
* For `y = conj(x)`, `g_x = conj(g_y)`.
* For `y = Re(x)`, `g_x = Re(g_y)`.
* For `C = A B`, `g_A = g_C B^H` and `g_B = A^H g_C`.
* For `Y = A^-1`, `g_A = -Y^H g_Y Y^H`.
* For `log det A`, `g_A = A^-H g`.
* For the matrix square root `Y = sqrt(A)`, `g_A` solves the Sylvester
  equation `Y^H Z + Z Y^H = g_Y`.

The operations are:

* linear algebra: products, inverse, log-determinant, matrix square root;
* element-wise functions;
* gathers, reshapes and block matrices;
* custom nodes for the Bargmann recurrence, the loop hafnian, the permanent
  and the transition amplitudes.

Matrices are `f64` complex. The Gaussian parts are small (`2m x 2m`), and the
cost is in the Fock-space nodes, which are written as single operations with
their own adjoints rather than as a long chain of small ones.

## Gaussian layer

A `GState` holds the covariance (`2m x 2m`, `xxpp` ordering, `hbar = 2`, the
vacuum is the identity) and the means. The operations are:

* squeezing, two-mode squeezing, rotation, displacement and beam splitters
  (from real parameters);
* `interferometer` (a unitary, no added noise);
* `passive`: any `k x k` contractive complex matrix on chosen modes, with the
  vacuum or thermal noise `(2 n_env + 1)(1 - X X^T)` that keeps the state
  physical;
* `linear`: a rectangular `M_out x M_in` matrix on the whole state, for
  devices with more ports than inputs;
* loss and additive noise;
* partial trace;
* homodyne conditioning (any quadrature angles, several modes) and
  heterodyne conditioning, each returning the conditional state and the
  probability density of the outcomes.

`X` is the real quadrature form `[[Re T, -Im T], [Im T, Re T]]` of the
complex matrix `T`. Its adjoint, `g_T = (g_11 + g_22) + i (g_21 - g_12)`
taken on the real parts, maps the gradient back to the complex entries that
lightsim differentiates.

Figures of merit on Gaussian states:

* purity, `1/sqrt(det V)`;
* the overlap `Tr(rho_1 rho_2)`, which is the fidelity when one state is pure;
* the Uhlmann fidelity of two mixed states, from the formula of Banchi,
  Braunstein and Pirandola (PRL 115, 260501 (2015)), with the matrix square
  root differentiated through its Sylvester equation;
* mean photon numbers;
* quadrature variances and squeezing in dB;
* the probability of a photon-number pattern, through the loop hafnian.

Two limits of the fidelity's gradient:

* When the state being varied is pure and the other state is mixed, the
  Uhlmann fidelity is not differentiable in the directions that make the
  varied state mixed. There the gradient returned is that of `Tr(rho_1 rho_2)`.
* When one state has a pure symplectic eigenvalue but the states are mixed
  overall (for example a product of a pure mode and a mixed one), the
  derivative of the general formula is singular. The call returns an error
  rather than an inaccurate gradient.

Targets are pure in practice, and then the gradient is exact.

## Bargmann triples and the Fock layer

The density matrix of a Gaussian state is a Gaussian function in the
Bargmann representation:

    rho(z) = c exp(z^T A z / 2 + b^T z),   z = (z_ket, z_bra),   <n|rho|k> = d^n_ket d^k_bra rho / sqrt(n! k!) at 0.

The triple is built from the normal-ordered form of Hamilton et al.
(PRL 119, 170501 (2017)):

* `Q = R^* V R^T + 1/2`;
* `A = X (1 - Q^-1)^*`;
* `b = beta^* - A beta`, with `beta = (alpha, alpha^*)`;
* `c = exp(-beta^T Q^-1 beta^* / 2) / sqrt(det Q)`.

The result is reordered so that the ket indices come first. For a pure state
the ket-bra block of `A` vanishes, and the state vector's triple is the ket
block, with `c` the square root.

Fock amplitudes come from the recurrence

    F_{n+e_i} = (b_i F_n + sum_j A_ij sqrt(n_j) F_{n-e_j}) / sqrt(n_i + 1)

in a box of cutoffs. It runs on `m` indices for a state vector and on `2m`
indices for a density matrix. The gradient needs no larger box, because
`dF/db_i = z_i F` and `dF/dA_ij = z_i z_j F / 2` give

    dF_n/db_i = sqrt(n_i) F_{n-e_i},    dF_n/dA_ij = sqrt(n_i (n_j - delta_ij)) F_{n-e_i-e_j} / 2,

which are amplitudes already in the box. The backward pass is one sweep over
the box, split over threads.

### Heralding

`heralded(state, herald, target, signal_cutoffs, pure)` returns three
things:

* The probability of the herald pattern. It is exact: the last diagonal
  element of the herald modes' own density matrix in the box `n_h + 1`, not
  a sum of truncated signal amplitudes.
* The fidelity of the heralded signal with a target state,
  `<t|rho_S|t> / P`. It is exact whenever the signal box holds the target,
  because the truncated part of the signal state has no overlap with it.
* The unnormalised heralded state.

There are two routes. Both give exact values; the difference is in the
gradient:

* **Density matrix** (`pure = false`, the default). The cost is the square
  of the product of the cutoffs. The gradient is exact in every direction.
* **State vector** (`pure = true`). The cost is the product of the cutoffs.
  The gradient is exact only along parameter changes that keep the state
  pure: squeezers, displacements and unitary interferometers. Any
  perturbation of a transfer matrix that is not unitary changes the state at
  first order through its ket-bra coupling, and the state vector does not
  have that coupling. Use the density-matrix route for gradients with respect
  to an S-matrix from a simulation.

### Photons through linear optics

The amplitude for photons entering in pattern `in` to leave in pattern `out`
is

    <out|U|in> = perm(T[out, in]) / sqrt(prod in! prod out!),

with rows and columns repeated by their occupation numbers. `T` is any lossy,
rectangular transfer matrix, and these are the amplitudes of the events in
which no photon is lost. The gradient of each permanent comes from its
minors, `d perm / dT_ij = perm(T without row i, column j)`.

`gate_figures(G, U)` gives a post-selected gate's success probability
`Tr(G^H G)/d` and its process fidelity `|Tr(U^H G)|^2 / (d Tr(G^H G))`,
where `G` is the gate's logical amplitude matrix and `U` the target unitary.
The loop hafnian has the same minor rule: `d lhaf / dA_ii = lhaf(A without
i)`, and `d lhaf / dA_ij = lhaf(A without i, j)` split between `A_ij` and
`A_ji`. The minors are computed in the backward pass only, so a value without a
gradient costs one permanent or loop hafnian.

## Validation

`lightsim quantum validate` has 11 gradient cases and 4 Fock-layer cases.
Each tape gradient is compared with central finite differences (step 1e-6)
along the real and imaginary parts of every input entry:

| Case | Largest error / largest derivative |
|---|---|
| Inverse, log det, matrix sqrt, products | 1.4e-10 |
| Purity and photon numbers through a lossy complex 3 x 3 T | 3.2e-10 |
| Homodyne-conditioned state and outcome density | 1.7e-10 |
| Heterodyne-conditioned state and outcome density | 4.4e-10 |
| Uhlmann fidelity of two mixed states | 7.9e-9 |
| Photon-number probability (loop hafnian) | 8.4e-10 |
| Bargmann recurrence | 1.4e-10 |
| Heralded state: fidelity x sqrt(probability) w.r.t. T, r, alpha | 1.4e-9 |
| Post-selected CNOT on a lossy 6-mode T | 1.5e-10 |

The analytic and independent checks:

* the derivative of a squeezed quadrature's variance with respect to loss;
* a heralded single photon from a two-mode squeezer: `P = tanh^2 r / cosh^2 r`,
  fidelity 1, and `dP/dr`;
* a squeezed coherent state from the recurrence against operator
  exponentials in an 80-photon Fock space;
* the density matrix of a lossy three-mode state against loop-hafnian
  probabilities;
* the Gaussian moments `<a^dagger a>`, `<a a>` and `<a>` recomputed from the
  state vector and from the density matrix.

**Against MrMustard** (Xanadu's differentiable Gaussian and Fock simulator,
version 0.7.3 on TensorFlow; `python/tests/quantum/test_crosscheck_mrmustard.py`,
test-time only):

* state vector of a three-mode circuit: to 1e-12;
* density matrix of a lossy two-mode state: to 1e-12;
* probability of a lossy photon-number pattern: to 1e-14, and its gradients
  with respect to squeezing, beam-splitter angle and transmissivity: to 1e-10;
* fidelity of a heralded state and its gradients: to 1e-11 and 1e-9;
* the gradient with respect to the complex transfer matrix, contracted with
  `dT/dtheta` of a lossy coupler, against MrMustard's derivative with respect
  to the angle: to 1e-10.

**Through lightsim** (`python/tests/quantum/test_lightsim_chain.py`). The chain runs
from the design density of a 2 x 2 coupler (2.5-D, three wavelengths, the
reverse engine, which differentiates the discrete simulation exactly) to
three figures of merit:

* the fidelity of a two-mode squeezed state;
* a heralded squeezed photon (fidelity x sqrt(probability), with 90 %
  efficient detectors);
* the Hong-Ou-Mandel coincidence probability.

The gradient on the density grid along a random direction agrees with
Richardson-extrapolated central differences of the whole chain to 5.5e-6,
3.3e-6 and 3.7e-5. The plain central differences agree to 2e-4 to 6e-4 at
step 0.01, and to 5e-5 to 1.4e-4 at 0.005, as the error of the difference
itself shrinks. On the CPU of a GB10 host, one value and gradient takes
1-2 s, all of it in lightsim.

## Cost

The timings below are the minimum of 5 runs on the CPU of a GB10 host
(20 cores), from `benchmarks/quantum/diff_timing.py`. Each is one value and the full
gradient with respect to the interferometer and the squeezers. MrMustard
0.7.3 on TensorFlow was timed on the same circuits for comparison.

| Circuit | Route | lightsim.quantum | MrMustard 0.7.3 |
|---|---|---|---|
| 3 modes, heralds (2, 2), signal cutoff 20 | state vector | 0.06 ms | 8.5 ms |
| 3 modes, heralds (2, 2), signal cutoff 20 | density matrix, 10 % loss | 0.83 ms | 20 ms |
| 3 modes, heralds (5, 7), signal cutoff 40 | state vector | 0.09 ms | 9.1 ms |
| 3 modes, heralds (5, 7), signal cutoff 40 | density matrix, 10 % loss | 0.12 s | 0.86 s |
| 4 modes, heralds (3, 3, 4), signal cutoff 30 | state vector | 0.20 ms | 9.1 ms |
| 4 modes, heralds (3, 3, 4), signal cutoff 30 | density matrix, 10 % loss | 0.17 s | 1.88 s |
| Post-selected CNOT, lossy 6 x 6 matrix | permanents | 0.22 ms | |

The fidelities agree to 1e-14. The exception is the four-mode case, where
MrMustard normalises by the truncated trace of the signal state, so its
values differ by 7e-8 (state vector) and 2e-8 (density matrix).
lightsim.quantum takes the gradient with respect to every complex entry of
the matrix. MrMustard takes it with respect to its unitary parametrisation
and adds TensorFlow's overhead, which is most of its time on the small
cases. The raw numbers are in
`benchmarks/quantum/results/diff_timing_linux_aarch64_gb10.json`.

The density-matrix recurrence dominates: `prod_i cutoff_i^2` amplitudes
times `(2m)^2` operations, forward and backward.

**On the GPU** (`lq.diff.use_gpu()` in CUDA builds;
`diff::fock::set_recurrence_backend` in Rust), the recurrence runs as follows:

* The box is filled level by level, all multi-indices of one total order in
  one launch.
* Only the entries the figure of merit needs (the heralded block) are copied
  back.
* The backward pass visits only those entries, reading their lower
  neighbours on the device.

Values and gradients agree with the CPU to round-off (`lightsim.quantum
validate --gpu`: 1e-15). Value and gradient of a lossy heralded-state
fidelity:

| case | amplitudes | RTX PRO 6000 GPU (CPU, 64 cores) | GB10 GPU (CPU, 20 cores) |
|---|---|---|---|
| 3 modes, heralds (5, 7), cutoff 40 | 3.7 x 10^6 | 1.6 ms (38 ms) | 8.0 ms (35 ms) |
| 3 modes, heralds (8, 8), cutoff 60 | 2.4 x 10^7 | 5.0 ms (0.42 s) | 47 ms (0.66 s) |
| 4 modes, heralds (5, 5, 6), cutoff 30 | 5.7 x 10^7 | 15 ms (1.28 s) | 113 ms (2.09 s) |
| 4 modes, heralds (5, 5, 7), cutoff 60 | 3.0 x 10^8 | 84 ms (beyond the CPU path) | 0.59 s (beyond the CPU path) |

The first call of a box also builds its level order on the host, 0.01-1.8 s,
cached for the following calls. The largest case is a four-mode,
GKP-sized source. Three herald modes with up to 8 photons each and a signal
cutoff of 60 would be 2 x 10^9 amplitudes (30 GB), within the memory of
either card.
