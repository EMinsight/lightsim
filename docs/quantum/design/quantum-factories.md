# Quantum inverse design: encodings, figures of merit and a magic-state factory

Status:

* Items 1 and 2, the differentiable Gaussian and Fock layers, are built and
  validated ([Differentiable simulation](../modules/differentiable.md)).
* Of items 3 to 5, three parts are now built and checked:
  * the sum-of-Gaussians states (cat, squeezed cat, finite-energy GKP), with
    exact binned GKP decoding and the GKP noise model (L2-L3), measured
    against exact simulation on small units
    ([Cat and GKP states](../modules/encodings.md));
  * the 15-to-1 fault model (L4), followed coherently through the T layer and
    checked against a state vector and Monte Carlo
    ([Distillation](../modules/distillation.md));
  * a differentiable factory figure of merit from device matrices.
* The GPU recurrence kernel is built: four-mode GKP-sized heralded sources,
  3 x 10^8 amplitudes, in 84 ms per value and gradient on an RTX PRO 6000.
* The passive version at L1: measurement-based SUM gates from three 2 x 2
  block designs, with the factory's output error a differentiable function
  of the blocks ([distillation](../modules/distillation.md#the-passive-factory-measurement-based-sum-gates)).

This document says what can be computed exactly, what has to be modelled,
what each part costs, and whether a 15-to-1 magic-state factory can be
inverse-designed with lightsim and lightsim.quantum. The sections below were
written as the plan; the notes marked **Built** and **Measured** record what
the implementation found.

The chain that every part plugs into is the same:

```text
density -> lightsim (FDTD, adjoint) -> S[m, n, k] -> figure of merit (differentiable) -> dL/dS -> dL/d(density)
```

Everything below is a figure of merit of `S` and of source, squeezer and
detector parameters, with an exact reverse-mode gradient in the Rust core.

## 3. Non-Gaussian encodings

### Representation

Two representations serve the encodings.

**Linear combinations of Gaussians (LCG).** A cat state `|alpha> ± |-alpha>`
is a sum of two Gaussian kets, a squeezed cat of two squeezed ones, and a
finite-energy GKP state of a comb of squeezed, displaced Gaussians under a
Gaussian envelope (Bourassa et al., PRX Quantum 2, 040315 (2021)). A density
matrix is then a sum of Gaussian ket-bras `c_jk |G_j><G_k|` with complex
weights. Each term has a Bargmann triple whose `c` and `b` are complex, and
whose cross terms have complex means in phase space.

Gaussian channels act linearly, term by term. Homodyne and heterodyne
conditioning also act term by term, reweighting each term by a Gaussian
integral. The tape already has every operation this needs: covariance
updates, conditioning, log-determinants and Gaussian overlaps. What is new is
a `GSum` type, which is a list of (triple, weight) terms, and the
generalisation of the means to complex values.

The following are exact, analytic and differentiable for an LCG:

* fidelity to a target, which is a double sum of Gaussian overlaps;
* Wigner functions, which are sums of (complex) Gaussians;
* stabiliser expectations, which are expectations of displacement
  operators, that is, characteristic functions;
* effective squeezing, which follows from the stabiliser expectations.

**Fock space** for few modes and moderate energy. A finite-energy GKP state
at 10 dB has a mean photon number of about 5, and its Fock support reaches
about 60.

### Cost

Exact simulation is cheap for a few modes and becomes impossible beyond a
handful:

* **Cat states (coherent-state superpositions).** Passive linear optics maps
  a product of coherent states to a product of coherent states. A pure cat
  input on `n` modes through a lossless interferometer is exactly `2^n`
  coherent-state kets: 32768 terms for 15 modes, which is cheap. Loss makes
  the state mixed. It then has `4^n` ket-bra terms (each still a coherent
  ket-bra times a scalar overlap), about 10^9 for 15 modes. That is GPU
  territory but not out of reach.
* **Finite-energy GKP states.** The ket of a GKP state with envelope `Delta`
  keeps peaks out to `|s| <~ 1.7 / Delta` (weights above 1e-8). That is
  about 3.4/Delta peaks for `|0>` and twice as many for `|+>`. At 10 dB
  (`Delta = 0.3`) this is 11 to 23 Gaussian kets per mode, or about 130 to
  500 ket-bra terms per mode. A product input on `n` modes has
  `(terms per mode)^n` terms:

  | modes | terms (10 dB) | |
  |---|---|---|
  | 2 | about 10^4 | |
  | 3 | about 10^6 | |
  | 4 | about 10^8 | needs about 7 dB GKP states to be practical |
  | 15 | | impossible |

  These counts are estimates from the envelope cut-off. They will be
  measured once `GSum` exists.

So the exact references for the factory are the small units listed in
section 5, at 2 to 4 modes. The 15-mode factory itself cannot be simulated
exactly, by any representation.

### Constructors and checks

* Cat states (even, odd, any phase), squeezed cats.
* Finite-energy GKP states (square lattice; computational, `|±>` and magic
  states) with the envelope convention stated, so that `Delta` in dB is
  unambiguous.
* Each constructor is checked against its Fock-space vector at a cutoff of
  100, against MrMustard's states where they exist, and through the
  identities its stabilisers and Wigner function must satisfy.

## 4. Figures of merit a designer would optimise

### Heralded state preparation

This is built (`heralded`, `heralded_state_fom`). Single-mode squeezers
enter the device, number-resolving detectors herald some outputs, and the
figure of merit is the fidelity of the other outputs with a cat or GKP
target times a power of the heralding probability. It suits Gaussian boson
sampling sources of GKP states (Tzitrin et al., PRA 101, 032315 (2020)) and
of cat states. The values and gradients are exact; see
[Differentiable simulation](../modules/differentiable.md) for what was
checked. Measured costs on one GB10 CPU, for one value and gradient through
the lossy density matrix:

* 3 modes, heralds (5, 7), signal cutoff 40: 0.12 s.
* 4 modes, heralds (3, 3, 4), signal cutoff 30: 0.17 s.

A GKP target at 10 dB needs a signal cutoff of about 60. With 3 modes and
heralds (5, 7) that is 8 x 10^6 amplitudes, fine on the CPU. With 4 modes
and heralds (5, 5, 7) it is 3 x 10^8 amplitudes, 5 GB, which needs the GPU
recurrence kernel (next on the list, same structure as the SLOS kernels).
The state-vector route costs the square root of this but misses the
gradient's loss directions. It is the tool for an ideal first design, to be
refined through the density matrix.

### Gaussian operations on encoded qubits

A GKP Clifford gate is a Gaussian unitary `S_ideal`, and the device realises
a Gaussian channel `(X, Y)`. Here `X` is the realised quadrature map, built
from the device's S-matrix, its phase settings and its loss, and `Y` is the
noise it adds. The error channel `X_e = X S_ideal^-1`, `Y_e = Y` is exact and
differentiable now.

For a GKP code, the error channel becomes Pauli error rates as follows.

* **Loss and gain.** Rescaling the homodyne outcomes or the next gate by
  `1/sqrt(eta)` turns pure loss into a Gaussian random displacement channel
  of variance `(1 - eta)/eta` in vacuum units. This is exact for loss
  followed by ideal amplification (Noh, Albert, Jiang, IEEE Trans. Inf.
  Theory 65, 2563 (2019)).
* **Residual symplectic errors.** Coupling, phase and splitting errors leave
  `X_e != 1`. On a GKP state this is a coherent shear of the lattice, and it
  is modelled as Gaussian noise averaged over the state's envelope:
  `Sigma_e ~ E Sigma_env E^T`, with `E = X_e - 1` and `Sigma_env` the
  envelope covariance. **This is an approximation.** Its error will be
  measured on the small exact cases of section 5, against LCG simulation of
  the true coherent error.
* **Displacement noise to Pauli errors.** Gaussian displacement noise of
  covariance `Sigma` plus finite squeezing becomes logical Pauli error
  probabilities after GKP error correction as integrals of a Gaussian over
  the lattice cells. Per mode these are erf series, exact and
  differentiable. For correlated modes they are multivariate normal cell
  probabilities: exact numerical integration for a few modes, and
  independent modes to first order for many. They are checked by Monte Carlo
  sampling of the displacements with ideal GKP decoding.

The figures of merit that follow are the gate and process fidelity of the
logical channel, and the logical error rate per gate as a function of loss,
coupling errors and finite squeezing.

## 5. The magic-state factory

### What 15-to-1 needs and what is Gaussian

Bravyi and Kitaev's protocol (PRA 71, 022316 (2005)) works as follows:

1. Take 15 noisy T-type magic states with error `p`.
2. Run them through the decoding circuit of the [[15,1,3]] punctured
   Reed-Muller code, a CNOT network.
3. Measure the syndrome.
4. Accept on the trivial syndrome. Acceptance is about `1 - 15p` and the
   output error about `35 p^3`.

For GKP qubits:

* **Clifford gates are Gaussian.** CNOT is a SUM gate (`x_t += x_c`).
  Pauli measurements are homodyne detection followed by binning. Pauli
  corrections are displacements.
* **The magic states are not Gaussian.** They come either from a
  non-Gaussian source (heralded Gaussian boson sampling, item 4) or, as
  Baragiola et al. showed (PRL 123, 200502 (2019)), from GKP error correction
  applied to the vacuum, which yields a distillable magic state. A GKP
  factory can therefore be all-Gaussian apart from its GKP Pauli eigenstates.

There are two ways to build the Clifford part.

**(a) Direct Gaussian unitary.** The encoder's SUM network is a symplectic
`S = M ⊕ M^-T` with `M` an integer matrix. Bloch-Messiah gives
`S = U_2 (squeezers) U_1`: two passive 15-mode interferometers with
single-mode squeezers between them. These are the numbers for the encoder used in
the fault model (34 SUM gates: the data qubit along the weight-7 logical X,
then the four stabiliser fan-outs; `M`'s singular values give the squeezing):

* The squeezing is `20 log10 sigma` per mode: 10 of the 15 modes need it,
  with the largest at 13.9 dB (`sigma = 4.96`).
* Choosing the integer lift of each CNOT (`x_t += x_c` or `-=`, which is the
  same gate on GKP qubits) lowers the largest to 9.5 dB in the best of 20,000
  random choices (`sigma = 2.98`). Ten squeezers are still needed.
* Gate by gate, each SUM gate needs two 4.2 dB squeezers (`sigma` is the
  golden ratio), 68 in all.

(An earlier version of these numbers, 14.9 and 11.0 dB with 38 gates, came
from an encoder whose logical operator was wrong; the conclusion is
unchanged.)

These inline squeezers are well above the squeezing measured on chips to
date (single-digit dB), and lightsim does not design them. The two 15 x 15
interferometers could be inverse-designed, but the squeezers, not the
interferometers, set the size and the loss of this version.

**(b) Passive linear optics with measurement.** Gate teleportation with
beam-splitter networks, homodyne detection at chosen angles and GKP or
squeezed resource states (Walshe et al., PRA 102, 062411 (2020); Bourassa et
al., Quantum 5, 392 (2021)) implements the GKP Cliffords with no inline
squeezing. The squeezing moves into the resource states, which are sources,
and the gates are set by homodyne angles on a fixed passive network. The
on-chip optics is then entirely passive: fixed couplers, multiport blocks
and delay lines, which is exactly what lightsim inverse-designs. **This is
the version to design.**

### Size against lightsim's reach

From lightsim's scaling study:

* One-domain 3-D inverse design costs time proportional to `N^3.9` in the
  port count. 8 x 8 takes 2.5 hours; 16 x 16 about half a day to a day on
  two RTX PRO 6000.
* Designs made in the 2.5-D model alone fail in 3-D beyond 8 ports.

A monolithic 15- or 16-port interferometer (version a) is at the edge, and is
the case lightsim's composite solver exists for: blocks of at most 8 ports
joined by a scattering network.

Version (b) decomposes into small fixed blocks: 2 x 2 and 4 x 4 couplers
per macronode, plus crossings and delays. Each block is quick to design in
3-D, and the factory-level figure of merit below couples them. The
reduction in chip size then comes from compact couplers, crossings and
bends, not from one monolithic device. The footprint of a full factory will
likely be set by the delay lines, sources and detectors. lightsim designs the
first, and the others are inputs of the model.

### A hierarchical, differentiable model

| Level | Computes | Exact? | Cost | Verified by |
|---|---|---|---|---|
| L1 device | realised Gaussian channel `(X, Y)` of each block and of the whole network from the S-matrices (composite network or `Netlist`), with detector efficiency and homodyne phase errors; error channel against the ideal | exact (built now) | O(N^3), N about 16-60 modes: milliseconds | finite differences, the gradient checks above |
| L2 GKP noise | per-mode and cross-mode displacement noise `Sigma` from `(X_e, Y_e)`, finite squeezing `Delta` and the loss-to-noise map | exact for loss and additive noise; envelope-averaged approximation for residual symplectic errors | O(N^3) | LCG simulation of 2-4 mode units (exact coherent errors) |
| L3 Pauli errors | logical Pauli error probabilities per qubit (and correlated pairs) after GKP error correction | exact for Gaussian displacement noise with ideal decoding (cell integrals); first order in correlations for many modes | closed forms, or numerical integration for few modes | Monte Carlo sampling of displacements plus GKP decoding |
| L4 protocol | 15-to-1 acceptance probability and output error from the input magic-state error `p_in` (from item 4, or the GKP-vacuum magic state) and the Pauli fault rates of every Clifford location | exact for the Pauli fault model to the orders kept (all `p^3` terms, first order in Clifford faults, second where they compete) | exhaustive fault enumeration through the 15-qubit Clifford circuit (binary symplectic tracking): thousands of propagations, milliseconds | Monte Carlo sampling of the Pauli fault model with a stabiliser simulator |

The figure of merit is a smooth function of `S`: for example the output
error per accepted magic state against the acceptance rate, or the expected
number of factory runs per magic state below a target error. Its gradient
flows L4 -> L3 -> L2 -> L1 -> S -> lightsim. To leading order the output
error is `35 p_in^3 + sum_f c_f eps_f + ...`, where `c_f` counts the
undetected logical failures caused by a fault at location `f` of rate
`eps_f`. This is where the realised circuit enters at first order. It is
the term inverse design reduces.

**Built** (as planned):

* **L1:** `diff::gaussian` channels; a Bloch-Messiah SUM gate from two
  device matrices (`sum_gate_channel`); and the passive version, a
  measurement-based SUM gate from four 2 x 2 blocks with squeezed-vacuum
  ancillas, homodyne detection and feed-forward (`passive_sum_channel`,
  `factory_passive`; Filip, Marek and Andersen, PRA 71, 042308 (2005)). It
  uses squeezed-vacuum resources rather than the GKP resource states of
  Walshe et al.: it is exactly Gaussian, so its `(X, Y)` is exact, and it
  needs only one kind of source.
* **L2:** `diff::gkp::model_noise`.
* **L3:** `parity_gaussian` and `pair_pauli_rates`. This is exact for
  Gaussian noise with correlated forms, replacing the cell integrals.
* **L4:** `distill::analyse`, chained by `distill::tape_node`.

Two changes from the plan:

* **No Pauli twirl at T.** At L4 the X errors that reach the T layer are
  followed coherently (`T X T^dagger` is a sum of two Pauli frames). The
  twirled model was found wrong by the state-vector check: for
  stabiliser-shaped errors it predicts acceptance 1/16 where the truth is 1.
* **First order, not second, in Clifford faults,** with a validity
  indicator (`fault_weight`) and the Monte Carlo sampler for the regime
  beyond.

**Measured** (factory figure of merit, ideal SUM, `p_T = 0.01`):

* About 16 dB of GKP squeezing is needed before the Clifford part stops
  limiting the factory; at 10 dB it makes things worse (5.8e-2 output).
* 2 % loss and about 1 % errors in the passive blocks of a Bloch-Messiah SUM
  give about 20 % output error at any squeezing.

See [Distillation](../modules/distillation.md).

### Exact checks on small cases

Every level is checked on units small enough to simulate exactly with LCG
GKP states:

1. **One error-correction unit.** A data GKP state, a GKP ancilla, a SUM gate
   realised by a lossy imperfect device, and homodyne detection. This is 2
   modes, exact at 10 dB. Compare the logical error rate with L2 + L3.
2. **One two-qubit gate.** A teleported CNOT through a passive block with
   its resource states: 4 modes, exact at about 7 dB.
3. **The T-gate teleportation gadget.** A magic state and a data qubit, the
   CNOT, measurement and Clifford correction: 2 to 3 modes.
4. **3 to 5 qubits of the protocol.** A small code or a slice of the
   decoding circuit with Gaussian noise. Exact LCG up to 4 modes at reduced
   squeezing, and Monte Carlo at L3-L4 beyond.

Each check reports the measured error of the approximations above.

**Measured** (`benchmarks/quantum/gkp_model_checks.py`; table in
[Cat and GKP states](../modules/encodings.md#the-noise-model)):

* **Unit 1** was done with two variants: a Steane error-correction unit (2
  modes, data loss and SUM gain errors), and Bell-pair ZZ and XX checks.
* **Unit 3,** the T gadget with its conditional S correction, was done at
  2 modes.
* **Unit 4** was done with Knill teleportation and a GHZ check at 3 modes,
  6-8 dB.
* **Unit 2,** the teleported CNOT through a passive block, was not done: at
  4 modes it needs too many terms (about 3 x 10^8 at 6 dB).

What the measurements show:

* The model is exact for single-qubit readout and loss.
* For circuits with `|+>`-type inputs it underestimates logical errors:

  | squeezing | underestimate |
  |---|---|
  | 6 dB | 12-14 % |
  | 8 dB | 7-10 % |
  | 10 dB | 2-3 % |
  | 12 dB | 0.1-0.4 % |

  Neighbouring peaks `l` apart interfere at the bin edges.
* It is pessimistic for coherent gain errors in XX checks, by up to 17 % at
  12 dB for a 3 % gain error.
* It is within 0.03-3.6 % for the T gadget.

### What cannot be done as asked

* **An exact simulation of the 15-mode factory** is out of reach in any
  representation. The factory is designed with the hierarchical model, and
  the model is checked where exact simulation is possible.
* **Feed-forward and decoding are discrete.** Binning homodyne outcomes and
  choosing corrections are not differentiable shot by shot. The model
  differentiates their averages (acceptance and error probabilities as
  integrals over the outcomes), which is the right objective for design.
* **A direct Gaussian implementation (a) is not a near-term target.** Its
  inline squeezers (10 of up to 9.5-13.9 dB) would set the chip's size and
  loss, and inverse design does not shrink them. Version (b) moves the
  squeezing into sources and keeps the chip passive.
* **Cat-code factories differ.** For coherent-state (cat) qubits the
  Clifford gates are not Gaussian operations, so this Gaussian hierarchy
  does not apply. Their linear-optical parts can still be simulated exactly
  with coherent-state sums (`2^n` kets), and small cat-qubit gadgets can be
  designed with LCG figures of merit.

## Order of work proposed

Steps 1-5 below are built, apart from the 4-mode check of unit 2. Step 6 is
the examples repository's.

1. `GSum` (LCG) on the tape: cat, squeezed-cat and finite-energy GKP
   constructors; Gaussian channels; homodyne and heterodyne; Wigner
   functions; stabiliser expectations and effective squeezing; fidelities.
   Checked against Fock space and MrMustard.
2. GKP noise and Pauli layers (L2-L3), with Monte Carlo checks.
3. The 15-to-1 Pauli fault model (L4), with a stabiliser Monte Carlo check.
4. The small exact units (1-4 above), which give the measured accuracy of L2
   and L3.
5. The GPU kernel for the density-matrix recurrence (four-mode heralded GKP
   sources).
6. In the examples repository: a heralded cat or GKP source interferometer
   first, then the factory's passive blocks with the L1-L4 figure of merit
   and the composite solver.
