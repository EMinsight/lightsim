# Cat and GKP states, GKP decoding and the noise model

This page covers non-Gaussian states written as sums of Gaussians, the exact
binned decoding of GKP qubits, and the Gaussian-noise model that reduces a
GKP circuit to qubit Pauli errors. Each is checked against exact simulation.
Rust: `diff::lcg`, `diff::gkp`. Python: `lightsim.quantum.diff.GaussSum` and
the `Tape` methods `cat`, `gkp`, `kets`, `tensor`, `parity_gaussian` and
`model_noise`.

## States as sums of Gaussians

A state, or any operator, is written through its Wigner function as a sum of
Gaussian terms that share one covariance:

    W(xi) = sum_k w_k G_V(xi - mu_k),

with complex weights `w_k` (stored as logarithms) and complex means `mu_k`
(Bourassa et al., PRX Quantum 2, 040315 (2021)). The ket-bra `|alpha><beta|`
of two coherent states is one term, with `V = 1`, `mu = (alpha + beta^*,
-i(alpha - beta^*))` (hbar = 2, `xxpp` ordering) and `w = <beta|alpha>`. A
superposition `S sum_j a_j |alpha_j>` of displaced copies of one pure
Gaussian state therefore has `J^2` terms with the shared covariance
`S S^T`. The constructors:

* `cat(alpha, phi)`: `N(|alpha> + e^{i phi}|-alpha>)`, 4 terms; `phi = 0` is
  the even cat, `pi` the odd one.
* `squeezed_cat(...)`: a cat followed by squeezing.
* `gkp(theta, phi, delta)`: the finite-energy square GKP state
  `cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>`.
  * **Definition:** `|mu> ~ sum_s exp(-delta^2 x_s^2 / 4) D(x_s) S|0>`, with
    `x_s = (2s + mu) sqrt(pi hbar)`. `S|0>` is the vacuum squeezed to
    variance `delta^2` in `x`. In hbar = 1 units this is peak variance
    `delta^2/2` and envelope `exp(-delta^2 q^2/2)`, and the squeezing is
    `-10 log10(delta^2)` dB.
  * Peaks whose envelope weight falls below 1e-10 are dropped.
  * At 10 dB, `|0>` has 169 terms and `|+>` 625.
  * `theta = pi/2, phi = pi/4` gives the magic state `T|+>`.
* `kets(alphas, amps, sym)`: any such superposition; `tensor` combines modes.

Gaussian channels act on every term alike. All the operations of the
Gaussian layer apply term by term:

* passive and lossy matrices from S-parameters;
* squeezing, displacement, noise;
* any `(X, Y)` channel.

Homodyne conditioning reweights each term by a Gaussian density at its
complex mean and moves the mean, with one shared conditional covariance. The
quantities computed from the sum:

* Overlaps `Tr(rho sigma)`, which are fidelities with pure targets.
* Wigner values.
* The characteristic function `E[exp(i k . xi)]`, which gives stabiliser and
  logical-operator expectations.
* The effective squeezing, defined as `Delta_x^2 = -ln|<exp(i l x)>|^2 /
  l^2`.
* Fock density matrices.

Weights are kept as logarithms, so cross terms, whose weights are
exponentially small while their Gaussians are exponentially large at real
arguments, never overflow. Every operation is on the tape, so all of these
are differentiable with respect to circuit matrices and state parameters.

**Cost.** A product of `n` modes with `T_i` terms each has `prod T_i` terms,
and each operation is linear in that number. Two GKP modes at 10 dB have
about 10^5 terms, three at 8 dB about 3 x 10^6. Exact decoding sums each
term against every Fourier frequency of the decoder; the phase of a term is a
product of one power per decoded form, so a term costs two complex
exponentials per form plus one multiplication per frequency (two 10 dB modes
through a SUM gate, value and gradient: 0.13 s on 20 CPU cores of a GB10
host). Four or more modes are out of
reach at useful squeezing, and the 15-mode factory is out of reach in any
representation, which is why it is modelled (below and in
[distillation](distillation.md)).

**Checks** (`cargo test`, `lightsim quantum validate`):

| Check | Agreement |
|---|---|
| Cat state against its Fock vector | 2e-16 |
| Squeezed odd cat through loss against Fock-space Kraus operators | 1e-10 |
| Finite-energy GKP state against an operator-exponential construction in a 160-photon Fock space, and its stabiliser against the Fock-space displacement operator | 1e-9 |
| Homodyne densities of a cat after a lossy coupler against the Fock marginals (Hermite functions) | 1e-10 |
| Odd cat: `W(0) = -1/(2 pi)` | exact |
| Gradients of cat and GKP figures of merit against finite differences | 1e-7 |

## Exact binned GKP decoding

Ideal decoding rounds a homodyne outcome to the nearest multiple of
`l = sqrt(pi hbar)`, and the parity of the result is the logical bit. Every
decoder used here outputs the parity of `sum_j round(u_j / l_j)` for linear
forms `u_j = c_j . xi` of the output quadratures:

* readout in the X, Y or Z basis (Y uses `x - p`);
* Steane and Knill error correction;
* Bell-pair and GHZ checks;
* the corrected output of the T-gate gadget, which is a combination of such
  parities.

The sign of that bit is `prod_j g(u_j / l_j)`, with `g` the square wave
`(-1)^round(s) = sum_{m odd} b_m exp(i pi m s)`, `b_m = 2 sin(pi m/2)/(pi m)`.
The decoder's success probability is therefore a Fourier series in the
characteristic function:

    P(bit = 0) = (1 + E[prod_j g(u_j/l_j)]) / 2,
    E[prod_j g] = sum_m prod_j b_{m_j} E[exp(i pi sum_j m_j u_j / l_j)].

For a state given as a sum of Gaussians this is exact.
`GaussSum.parity(forms)` streams over terms and frequencies, so no
frequency-by-term matrix is stored, and it carries gradients. The truncation
grows until two successive values agree to 1e-13. The shared covariance alone
does not set the width of the features: interference between the peaks lives
in the complex means. A fixed truncation chosen from the covariance was 70 %
wrong for p-quadrature decoding. The binned probability of a lossy GKP state
agrees with Simpson integration of the homodyne density over the bins to
1e-9.

## The noise model

The model replaces two things:

* each finite-energy GKP input by an ideal GKP state plus Gaussian
  displacement noise of variance `delta^2` per quadrature;
* the realised channel `xi -> X xi + w` (`w ~ N(0, Y)`) by the ideal Gaussian
  unitary `X0` the decoder expects, plus Gaussian noise. The coherent error
  `(X - X0) xi_lattice` is averaged over the inputs' lattice envelope
  (covariance `1/delta^2`).

The noise on the forms is then Gaussian, with covariance

    Sigma_u = C (X Sigma_in X^T + Y + E Sigma_env E^T) C^T,    E = X - X0,

and the same series with a single Gaussian term gives the decoder's error
probability. That is `model_noise` and `parity_gaussian`. It is exact for the
model, correlated forms included, and in one dimension it is
`p = 2 sum_k [Phi((4k+3) l/2 sigma) - Phi((4k+1) l/2 sigma)]`. Loss is
handled by rescaling the outcomes by `1/sqrt(eta)` where they are measured,
which turns pure loss into Gaussian noise of variance `(1 - eta)/eta`. That
step is exact.

The model and the exact computation share every numerical step except the
physical approximation. Their difference is therefore the error of the
model, measured on the small units below (`benchmarks/quantum/gkp_model_checks.py`;
error probabilities; relative error = |model - exact| / exact):

<!-- model table: generated by benchmarks/quantum/gkp_table.py -->
| unit | squeezing | terms | exact | model | relative error |
|---|---|---|---|---|---|
| Z readout of |0> | 6 dB | 49 | 1.2398e-02 | 1.2395e-02 | 2.2e-04 |
| X readout of |+> | 6 dB | 225 | 1.1370e-02 | 1.2395e-02 | 9.0e-02 |
| Z readout of |0> after loss eta=0.95 (rescaled) | 6 dB | 49 | 2.2981e-02 | 2.2978e-02 | 1.2e-04 |
| Z readout of |0> after loss eta=0.9 (rescaled) | 6 dB | 49 | 3.7325e-02 | 3.7323e-02 | 7.0e-05 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.0 | 6 dB | 11,025 | 8.5902e-02 | 7.4052e-02 | 1.4e-01 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.0 | 6 dB | 11,025 | 9.2773e-02 | 8.1046e-02 | 1.3e-01 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.03 | 6 dB | 11,025 | 8.9424e-02 | 7.8635e-02 | 1.2e-01 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.03 | 6 dB | 11,025 | 9.6238e-02 | 8.5102e-02 | 1.2e-01 |
| Bell pair ZZ parity: SUM gain 1.03, loss 1.0 | 6 dB | 11,025 | 9.0175e-02 | 7.8883e-02 | 1.3e-01 |
| Bell pair XX parity: SUM gain 1.03, loss 1.0 | 6 dB | 11,025 | 8.7346e-02 | 7.8883e-02 | 9.7e-02 |
| Bell pair ZZ parity: SUM gain 1.0, loss 0.95 | 6 dB | 11,025 | 1.0762e-01 | 9.4389e-02 | 1.2e-01 |
| Bell pair XX parity: SUM gain 1.0, loss 0.95 | 6 dB | 11,025 | 1.0836e-01 | 9.4389e-02 | 1.3e-01 |
| Z readout of |0> | 8 dB | 81 | 1.6429e-03 | 1.6429e-03 | 1.8e-06 |
| X readout of |+> | 8 dB | 361 | 1.6196e-03 | 1.6429e-03 | 1.4e-02 |
| Z readout of |0> after loss eta=0.95 (rescaled) | 8 dB | 81 | 6.3780e-03 | 6.3780e-03 | 4.5e-07 |
| Z readout of |0> after loss eta=0.9 (rescaled) | 8 dB | 81 | 1.5788e-02 | 1.5788e-02 | 1.8e-07 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.0 | 8 dB | 29,241 | 2.8426e-02 | 2.5669e-02 | 9.7e-02 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.0 | 8 dB | 29,241 | 3.4986e-02 | 3.2208e-02 | 7.9e-02 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.03 | 8 dB | 29,241 | 3.1582e-02 | 2.9129e-02 | 7.8e-02 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.03 | 8 dB | 29,241 | 3.7568e-02 | 3.4883e-02 | 7.1e-02 |
| Bell pair ZZ parity: SUM gain 1.03, loss 1.0 | 8 dB | 29,241 | 3.1929e-02 | 2.9240e-02 | 8.4e-02 |
| Bell pair XX parity: SUM gain 1.03, loss 1.0 | 8 dB | 29,241 | 3.0042e-02 | 2.9240e-02 | 2.7e-02 |
| Bell pair ZZ parity: SUM gain 1.0, loss 0.95 | 8 dB | 29,241 | 4.4556e-02 | 4.1278e-02 | 7.4e-02 |
| Bell pair XX parity: SUM gain 1.0, loss 0.95 | 8 dB | 29,241 | 4.4858e-02 | 4.1278e-02 | 8.0e-02 |
| Z readout of |0> | 10 dB | 169 | 7.3912e-05 | 7.3912e-05 | 4.4e-10 |
| X readout of |+> | 10 dB | 625 | 7.3854e-05 | 7.3912e-05 | 7.9e-04 |
| Z readout of |0> after loss eta=0.95 (rescaled) | 10 dB | 169 | 1.3365e-03 | 1.3365e-03 | 2.5e-11 |
| Z readout of |0> after loss eta=0.9 (rescaled) | 10 dB | 169 | 6.3768e-03 | 6.3768e-03 | 5.1e-12 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.0 | 10 dB | 105,625 | 5.2337e-03 | 5.0580e-03 | 3.4e-02 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.0 | 10 dB | 105,625 | 9.0321e-03 | 8.8484e-03 | 2.0e-02 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.03 | 10 dB | 105,625 | 6.9993e-03 | 6.8437e-03 | 2.2e-02 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.03 | 10 dB | 105,625 | 1.0168e-02 | 9.9893e-03 | 1.8e-02 |
| Bell pair ZZ parity: SUM gain 1.03, loss 1.0 | 10 dB | 105,625 | 7.0410e-03 | 6.8650e-03 | 2.5e-02 |
| Bell pair XX parity: SUM gain 1.03, loss 1.0 | 10 dB | 105,625 | 6.2969e-03 | 6.8650e-03 | 9.0e-02 |
| Bell pair ZZ parity: SUM gain 1.0, loss 0.95 | 10 dB | 105,625 | 1.3669e-02 | 1.3442e-02 | 1.7e-02 |
| Bell pair XX parity: SUM gain 1.0, loss 0.95 | 10 dB | 105,625 | 1.3685e-02 | 1.3442e-02 | 1.8e-02 |
| Z readout of |0> | 12 dB | 225 | 6.0525e-07 | 6.0525e-07 | 3.7e-10 |
| X readout of |+> | 12 dB | 961 | 6.0525e-07 | 6.0525e-07 | 7.9e-06 |
| Z readout of |0> after loss eta=0.95 (rescaled) | 12 dB | 225 | 2.2943e-04 | 2.2943e-04 | 0.0e+00 |
| Z readout of |0> after loss eta=0.9 (rescaled) | 12 dB | 225 | 2.6750e-03 | 2.6750e-03 | 8.3e-14 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.0 | 12 dB | 216,225 | 4.2028e-04 | 4.1841e-04 | 4.4e-03 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.0 | 12 dB | 216,225 | 1.6133e-03 | 1.6112e-03 | 1.3e-03 |
| Steane EC (x errors): data loss eta=1.0, SUM gain 1.03 | 12 dB | 216,225 | 9.6899e-04 | 9.6727e-04 | 1.8e-03 |
| Steane EC (x errors): data loss eta=0.97, SUM gain 1.03 | 12 dB | 216,225 | 1.9190e-03 | 1.9169e-03 | 1.1e-03 |
| Bell pair ZZ parity: SUM gain 1.03, loss 1.0 | 12 dB | 216,225 | 9.7086e-04 | 9.6891e-04 | 2.0e-03 |
| Bell pair XX parity: SUM gain 1.03, loss 1.0 | 12 dB | 216,225 | 8.2724e-04 | 9.6891e-04 | 1.7e-01 |
| Bell pair ZZ parity: SUM gain 1.0, loss 0.95 | 12 dB | 216,225 | 3.2318e-03 | 3.2292e-03 | 8.1e-04 |
| Bell pair XX parity: SUM gain 1.0, loss 0.95 | 12 dB | 216,225 | 3.2320e-03 | 3.2292e-03 | 8.5e-04 |
| T gadget (magic |A>, SUM gain 1.0, loss 1.0): output infidelity | 6 dB | 50,625 | 1.2992e-01 | 1.2996e-01 | 3.2e-04 |
| T gadget (magic |A>, SUM gain 1.02, loss 0.97): output infidelity | 6 dB | 50,625 | 1.4611e-01 | 1.4866e-01 | 1.7e-02 |
| T gadget (magic |A>, SUM gain 1.0, loss 1.0): output infidelity | 8 dB | 130,321 | 5.6541e-02 | 5.5270e-02 | 2.2e-02 |
| T gadget (magic |A>, SUM gain 1.02, loss 0.97): output infidelity | 8 dB | 130,321 | 7.3144e-02 | 7.3639e-02 | 6.8e-03 |
| T gadget (magic |A>, SUM gain 1.0, loss 1.0): output infidelity | 10 dB | 390,625 | 1.5571e-02 | 1.5458e-02 | 7.3e-03 |
| T gadget (magic |A>, SUM gain 1.02, loss 0.97): output infidelity | 10 dB | 390,625 | 2.7956e-02 | 2.8683e-02 | 2.6e-02 |
| T gadget (magic |A>, SUM gain 1.0, loss 1.0): output infidelity | 12 dB | 923,521 | 2.3734e-03 | 2.3721e-03 | 5.6e-04 |
| T gadget (magic |A>, SUM gain 1.02, loss 0.97): output infidelity | 12 dB | 923,521 | 8.6329e-03 | 8.9430e-03 | 3.6e-02 |
| GHZ Z0Z1 parity (two SUMs gain 1.02, loss 0.97) | 6 dB | 540,225 | 1.0093e-01 | 8.8458e-02 | 1.2e-01 |
| GHZ X0X1X2 parity (two SUMs gain 1.02, loss 0.97) | 6 dB | 540,225 | 1.8214e-01 | 1.6150e-01 | 1.1e-01 |
| GHZ Z0Z1 parity (two SUMs gain 1.02, loss 0.97) | 8 dB | 2,368,521 | 3.9473e-02 | 3.6401e-02 | 7.8e-02 |
| GHZ X0X1X2 parity (two SUMs gain 1.02, loss 0.97) | 8 dB | 2,368,521 | 8.7466e-02 | 8.4220e-02 | 3.7e-02 |
| Knill EC, Z basis: Bell SUM gain 1.0, loss 1.0 | 6 dB | 540,225 | 1.3451e-01 | 1.2013e-01 | 1.1e-01 |
| Knill EC, Z basis: Bell SUM gain 1.02, loss 0.95 | 6 dB | 540,225 | 1.7398e-01 | 1.6072e-01 | 7.6e-02 |
| Knill EC, Z basis: Bell SUM gain 1.0, loss 1.0 | 8 dB | 2,368,521 | 4.8112e-02 | 4.4564e-02 | 7.4e-02 |
| Knill EC, Z basis: Bell SUM gain 1.02, loss 0.95 | 8 dB | 2,368,521 | 8.6292e-02 | 8.2792e-02 | 4.1e-02 |
<!-- end model table -->

What the measurements show:

* **Single-qubit readout and loss: the model is exact.** The error is 2e-4
  relative at 6 dB and 1e-6 or better from 8 dB. The peaks of `|0>` are `2l`
  apart and do not interfere at the bin edges.
* **Circuits with `|+>`-type inputs: the model underestimates the logical
  error.** This covers Steane error correction, Bell and GHZ checks and Knill
  teleportation, at 2 and 3 modes:

  | squeezing | underestimate |
  |---|---|
  | 6 dB | 12-14 % |
  | 8 dB | 7-10 % |
  | 10 dB | 2-3 % |
  | 12 dB | 0.1-0.4 % |

  These quadratures have peaks `l` apart, whose overlap
  `exp(-l^2/(8 delta^2))` (4e-4 at 10 dB) adds weight right at the bin edges,
  which the Gaussian-noise picture leaves out.
* **Coherent gain errors: the envelope average is pessimistic for XX
  checks.** For a SUM with a 3 % gain error the model is 3 % too high at 8 dB,
  9 % at 10 dB and 17 % at 12 dB. The averaging is over the lattice envelope,
  which widens with squeezing. For ZZ-type checks the gain error stays within
  the trend above.
* **The T-gate teleportation gadget** (conditional S correction included) is
  within 0.03-3.6 % from 6 to 12 dB, the larger figures with gain errors.

So the model is good to a few per cent at 10 dB and to a fraction of a per
cent at 12 dB for loss and additive noise. It is optimistic by 7-14 % at
6-8 dB. Its treatment of coherent errors is conservative, by up to 17 % at
12 dB for a 3 % gain error. These are systematic errors of that size on the
logical error rates it feeds into the distillation model. Two refinements
would remove most of them, and neither is implemented:

* a correction for the neighbouring-peak overlap;
* a coherent treatment of gain errors on the lattice.
