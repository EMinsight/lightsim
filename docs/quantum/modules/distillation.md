# Magic-state distillation: the 15-to-1 fault model

Rust: `distill`, with `distill::tape_node` for the differentiable chain.
Python: `lightsim.quantum.diff.distill_analyse`, `distill_monte_carlo`,
`uniform_rates` and `Tape.distill`.

## The circuit

The protocol is the 15-to-1 protocol of Bravyi and Kitaev (PRA 71, 022316
(2005)), on the [[15,1,3]] punctured Reed-Muller code, with qubits labelled
1-15:

1. Encode `|+_L>`. The data qubit (15) and the pivots (1, 2, 4, 8) start in
   `|+>`, the rest in `|0>`. CNOTs run from the data qubit along the weight-7
   logical X (the labels of even popcount), then from each pivot along its
   weight-8 X stabiliser: 34 CNOTs.
2. Apply T to all 15 qubits, each T consuming one noisy magic state.
3. Decode with the encoder reversed.
4. Measure the four pivots in X and the other ten non-data qubits in Z.

Ideally every outcome is 0 and the data qubit holds `T^dagger|+>`, because
transversal T is logical `T^dagger`. A 15-qubit state-vector simulation
confirms this. The run is accepted when all 14 outcomes are 0. Z errors from
the magic states are caught by the four X checks; X errors from the Clifford
part are caught by the ten Z checks.

## The fault model

The faults are:

* preparation flips (X after `|0>`, Z after `|+>`);
* measurement flips;
* after every CNOT, a two-qubit Pauli channel with independent X and Z
  parts, each a distribution over {none, control, target, both}. This is the
  form the logical errors of a GKP SUM gate take, with the rates from the
  [GKP noise model](encodings.md#the-noise-model).
* the Z errors of the magic states at the T gates.

**Coherent propagation, no twirling.** An X component that reaches a T gate
is not a Pauli error afterwards:

    T (X Z^z) T^dagger = (X Z^z + i X Z^(1-z)) / sqrt(2).

The error is followed exactly as a coherent sum of Pauli-frame branches with
complex amplitudes. At the end, the branches that pass every check add up to
an operator `M` on the output qubit. The run is accepted with probability
`||M psi||^2` and leaves `M psi`, where `psi = T^dagger|+>`.

The usual Pauli twirl at T gets this badly wrong for stabiliser-shaped
errors. For example, an X error on a pivot just after its `|+>` preparation
is physically nothing. Twirled, it spreads to eight independent X-or-Y
errors, and the twirled model predicts acceptance 1/16. The coherent model
gives 1, as the state vector does.

**Orders.** The magic-state errors are enumerated exactly: all `2^15`
patterns, so the `35 p^3` term and every other order. The other faults are
kept to first order: one location fails, with any Pauli pattern there, and
the others do not. That is exact to `O(eps^2)` in the Clifford fault rates.
`fault_weight`, the sum of the locations' failure probabilities, says when
this holds. Below about 0.1 the model is good to the Monte Carlo precision;
above 1 use the Monte Carlo sampler.

**Outputs.** The model returns the acceptance probability, the output
infidelity given acceptance, and their exact derivatives with respect to
every rate. The derivatives come from closed forms (the result is a
polynomial in the magic-state rates and linear in the others), not from
finite differences.

**Monte Carlo.** `monte_carlo` draws a fault configuration for every
location (any number of faults) and follows each configuration exactly,
with coherent branches.

## Checks

| Check | Result |
|---|---|
| Magic-state errors only, `P(accept and wrong)` at p = 1e-3 | `35 p^3 (1 + O(p))` (0.988 x 35 p^3) |
| Magic-state errors only, acceptance | `1 - 15 p + O(p^2)` |
| Every single-qubit Pauli fault at 30-odd locations, against the 15-qubit state vector | acceptance and output infidelity to 1e-12 |
| The three weight-3 patterns tested, from the 35 undetectable ones | pass with infidelity 1 |
| Derivatives against finite differences | 1e-6 |
| First-order model against Monte Carlo (p_T = 0.05, 2e-3 preparation and measurement flips, CNOT faults 3e-3) | within its statistics |
| Magic-state errors only, p = 0.01, against the closed form of Bravyi and Kitaev (PRA 71 022316), `(1 - 15x^7 + 15x^8 - x^15) / (2 (1 + 15x^8))`, `x = 1 - 2p` | output error 3.6087683965e-5 in both, to 2e-15 relative; acceptance `(1 + 15x^8) / 16` alike |
| Passive factory, ideal blocks, p_T = 0.01, 16/16 and 18/16 dB (GKP/ancillas), against 2e8 Monte Carlo samples per seed | seed 11: 3.64e-5 and 3.54e-5 (-1.3 and -1.5 standard errors of 0.05e-5); seed 12: 3.69e-5 and 3.60e-5 (-0.4 and -0.3); analytic 3.71e-5 and 3.61e-5 |

The two Monte Carlo points use the same seed and nearly the same rates (at
18 dB the CNOT fault weight is 5e-9), so their deviations are one draw, not
two. At 2e6 samples the same points came out 1.5 standard errors high, at
2e8 with seed 11 as far low, and with seed 12 within 0.4: the gap is
statistical. At 18 dB the analytic value is the magic-state term
alone, which equals the closed form above.

## The factory figure of merit

The factory's CNOTs are GKP SUM gates. Each gate is built from two passive
2 x 2 blocks (for example S-matrices from lightsim, lossy and imperfect)
around single-mode squeezers: the Bloch-Messiah form of SUM, with
`r = asinh(1/2)`. The chain is:

```text
device matrices -> realised (X, Y) of the SUM -> GKP noise model (Sigma on x_c, x_t, p_c, p_t)
  -> CNOT Pauli rates (joint flips of control and target) -> 15-to-1 analysis -> output error, acceptance
```

The chain is differentiable end to end (`python/tests/quantum/test_factory.py`:
gradient with respect to the complex device matrices against finite
differences of the whole chain). The 15 qubits enter as GKP states with
residual noise `delta^2` at each gate; that is, each CNOT acts on freshly
error-corrected qubits, as in an architecture with error correction after
every gate.

Output error with an ideal SUM, magic-state error `p_T = 0.01`, against the
squeezing of the GKP qubits (model; Monte Carlo in brackets):

| GKP squeezing | per-CNOT X error on the target | output error | acceptance | fault weight |
|---|---|---|---|---|
| 10 dB | 5.0e-3 | 5.8e-2 | 0.46 | |
| 12 dB | 4.2e-4 | 5.1e-3 (MC 4.8e-3 +- 0.1e-3) | 0.82 | 0.057 |
| 14 dB | 8.9e-6 | 1.4e-4 | 0.86 | |
| 16 dB | 2.2e-8 | 3.6e-5 (MC 4.6e-5 +- 1.2e-5) | 0.86 | 0.000 |

`35 p_T^3 = 3.5e-5`. Two things follow:

* **About 16 dB of GKP squeezing is needed** before the Clifford part of the
  factory stops limiting it. At 10 dB the SUM gates' own noise (the target
  collects the control's noise) makes the output worse than the input.
* **Errors in the passive blocks dominate quickly.** With 2 % loss and about
  1 % entry errors in the two passive blocks, the output error is 18-20 %
  (MC 20 %) at 12-16 dB, and it does not improve with squeezing. The inline
  squeezers amplify the loss noise, and the coherent part of the error grows
  with the lattice envelope. The fault weight there is 2.2, outside the
  first-order regime, so the model is 10 % off the Monte Carlo.

This is the case the design target answers. Passive measurement-based
gates move the squeezing into the source states, so the blocks lightsim
designs are passive; the next section is that version.

## The passive factory: measurement-based SUM gates

Each inline squeezer of the Bloch-Messiah SUM is replaced by a
measurement-induced squeezer (Filip, Marek and Andersen, PRA 71, 042308
(2005)):

* a 2 x 2 coupler of transmissivity `T` mixes the data mode with a
  squeezed-vacuum ancilla;
* one output is measured by homodyne detection;
* the outcome, times a gain, displaces the other output.

With the ideal coupler `[[sqrt T, sqrt(1-T)], [-sqrt(1-T), sqrt T]]`, an
ancilla squeezed in x, the p quadrature measured and the gain
`-sqrt((1-T)/T)` fed onto the kept p, the result is `x -> sqrt(T) x +
sqrt(1-T) x_anc` and `p -> p / sqrt(T)`. That is a squeezer of factor
`sqrt T` with added x noise `(1-T) e^(-2 r_anc)`. The SUM needs the factor
`1/phi` (`T = 1/phi^2 = 0.382`) on the target's x and, with x and p swapped,
on the control's p.

Each SUM gate is then:

* four passive 2 x 2 blocks, of three designs:

  | block | ideal matrix (outputs x inputs) | per SUM | in the factory (68 SUM gates: encoder and decoder) |
  |---|---|---|---|
  | `U1`, rotation -148.28 deg | `[[-0.8507, -0.5257], [-0.5257, 0.8507]]` | 1 | 68 |
  | `C`, coupler, amplitude transmission 0.6180 | `[[0.6180, 0.7862], [-0.7862, 0.6180]]` (data, ancilla in; kept, measured out) | 2 | 136 |
  | `U2`, rotation -121.72 deg | `[[-0.5257, -0.8507], [-0.8507, 0.5257]]` | 1 | 68 |

* two squeezed-vacuum ancillas;
* two homodyne detectors;
* no inline squeezing.

`lq.diff.factory_passive(tape, {"U1": S, "C": S, "U2": S}, gkp_db, p_t,
ancilla_db, eta_det, phase_error, gains)` returns (acceptance, output
error) on the tape, so `objective()` gives dL/dS for every block in
lightsim's convention. Its arguments:

* the blocks are lossy, complex S-matrices;
* a list with one dict per CNOT allows different blocks per gate;
* `gains="calibrated"` sets the feed-forward to cancel the ancilla's
  anti-squeezed quadrature in the realised device, `"ideal"` keeps the
  design gain;
* `phases` sets how port phases are handled (below);
* `report`, a list, receives the port-phase trims.

What a block is:

* **The transmission block only.** Each block is the 2 x 2 transmission
  block of the device, outputs x inputs. Reflected power counts as loss.
  Multiple reflections between blocks are not modelled. From a 4 x 4
  S-matrix, pass the transmission block.
* **One design for U1 and U2.** U2 is U1 with its outputs exchanged, up to
  port phases, so one device serves both with its outputs relabelled.
  `test_port_phases_are_absorbed_and_u2_is_u1_relabelled` checks this.
* **Routing per gate.** For different routing loss and phase per gate, pass
  a list of 68 dicts. Each dict holds that gate's block matrices,
  multiplied by the loss and phase of the waveguides that lead to them.

Port phases. Every port phase of every block can be absorbed:

| block | port | absorbed by |
|---|---|---|
| U1, U2 | both inputs and both outputs | static path length on the data rail |
| C | data input, kept output | static path length on the data rail |
| C | ancilla input | the ancilla's squeezing angle |
| C | measured output | the homodyne (local oscillator) angle |

So a block's design freedom is its splitting ratio, its loss and the
invariant phase `arg(S00 S11 / (S01 S10))`. A layout realises the trims;
the function either finds them or takes them:

* `phases="calibrate"` (default) finds, for every block, the four port
  phases that bring it closest to its ideal matrix (`align_phases`,
  Frobenius norm). The trims, in degrees per block and port, go into
  `report`, so the layout can realise them. The gradient is taken at fixed
  trims, as for a calibrated chip.
* `phases={"U1": (phi_out, phi_in), "C": ..., "U2": ...}` (radians)
  applies given trims to every gate. `"C0"` and `"C1"` set the two
  couplers apart. A value may also be `{"out_deg", "in_deg"}`, as the report
  gives it.
* A list of 68 such dicts, one per CNOT, gives each gate its own trims,
  with shared blocks or with per-gate blocks.
* `phases="none"` uses the blocks as given. A coupler whose ancilla or
  measured port is 90 degrees off (the homodyne sees none of the ancilla's
  anti-squeezed quadrature) then needs an infinite calibrated gain: the
  call raises `ValueError`. Use `phases="calibrate"` or `gains="ideal"`.

The ideal matrices are `lq.diff.IDEAL_BLOCKS`.

Design over a band. `factory_passive_objective(gkp_db, p_t, ancilla_db,
...)` returns `f(blocks) -> (value, grads)`, with `value` to maximise and
`grads` as `dL/dRe S + i dL/dIm S`, lightsim's convention:

* **Shapes.** Each block may be `S[outputs, inputs]` or `S[outputs, inputs,
  frequencies]`.
* **Frequencies.** With several frequencies the factory is evaluated at
  each and the figure of merit is averaged. For example, design at one
  wavelength, then check nine points from 1530 to 1570 nm.
* **`f.last`.** Holds, per frequency, the acceptance, the output error and
  the port-phase trims. Trims are calibrated per frequency, one entry per
  gate for per-gate blocks or trims (one for shared blocks). To check a
  fixed layout, pass the design wavelength's entry back as it is:
  `phases=f.last[k]["phase_trims"]` (per gate) or `phases=f.last[k]["phase_trims"][0]`
  (shared blocks).
* **Figure of merit.** `fom="log_error"`, the default, is `-log10(output
  error)`; `"error"` is `-output error`.
* **Starting far from a working factory.** There the true output error
  saturates (about 0.57, acceptance near 1e-80) and its gradient vanishes.
  `fom="first_order"` is `-log10(e0 + w . r)`: the output error to first
  order in the CNOT fault rates `r`, with `e0` the error with noiseless
  CNOTs and `w = d(output error)/dr` at `r = 0` (`first_order_weights`; about
  1 for a fault the checks miss, 0 for one they catch). It is linear in the
  gates' rates and never saturates, and it equals the true error where the
  factory distils. `f.last` reports both. Switch to `"log_error"` once the
  true error is below `p_in`. Uniform loss on all three blocks, 16/16 dB,
  `p_in = 0.01`:

  | loss per block | true error | first order | acceptance | largest gradient |
  |---|---|---|---|---|
  | 0.1 % | 3.960e-5 | 3.960e-5 | 0.86 | 27 |
  | 0.5 % | 2.195e-4 | 2.195e-4 | 0.86 | 159 |
  | 1 % | 4.10e-3 | 4.12e-3 | 0.83 | 111 |
  | 2 % | 9.4e-2 | 1.05e-1 | 0.30 | 47 |
  | 5 % | 0.562 | 2.13 | 3e-11 | 9.9 |
  | 30 % | 0.567 | 9.75 | 2e-80 | 0.014 |

  Past a few percent the first-order sum exceeds 1 (it is an expected
  number of undetected faults, no longer a probability) but keeps pointing
  downhill. Its gradient only fades where the gates' own Pauli rates
  saturate (near 3/4 per channel).

The single-gate pieces are `measured_squeezer_channel` and
`passive_sum_channel`.

Checks (`python/tests/quantum/test_factory.py`):

* ideal blocks with 80 dB ancillas give the SUM to 3e-16;
* the squeezer noise matches `(1-T) e^(-2r)`;
* the channel agrees to 7e-16 with an independent route: Gaussian-state
  propagation through a lossy, phase-errored coupler and an inefficient
  detector, homodyne conditioning at two outcomes, and the feed-forward
  assembled from the conditional means;
* the gradient of the whole factory with respect to the three blocks agrees
  with finite differences, for both gain modes.

Numbers (`benchmarks/quantum/factory_passive_table.py`; results in
`benchmarks/quantum/results/factory_passive.json`).

Ideal blocks, output error, against the input magic-state error `p_in`:

| `p_in` | GKP squeezing | ancillas 8 dB | 10 dB | 12 dB | 16 dB | 30 dB | acceptance |
|---|---|---|---|---|---|---|---|
| 0.005 | 12 dB | 2.4e-02 | 1.3e-02 | 8.9e-03 | 6.3e-03 | 5.1e-03 | 0.87 |
|  | 14 dB | 3.7e-03 | 8.9e-04 | 3.9e-04 | 1.9e-04 | 1.1e-04 | 0.93 |
|  | 16 dB | 7.9e-04 | 5.0e-05 | 9.9e-06 | 5.4e-06 | 4.7e-06 | 0.93 |
|  | 18 dB | 2.9e-04 | 9.4e-06 | 4.5e-06 | 4.4e-06 | 4.4e-06 | 0.93 |
| 0.01 | 12 dB | 2.4e-02 | 1.3e-02 | 8.9e-03 | 6.3e-03 | 5.1e-03 | 0.81 |
|  | 14 dB | 3.8e-03 | 9.3e-04 | 4.3e-04 | 2.2e-04 | 1.5e-04 | 0.86 |
|  | 16 dB | 8.3e-04 | 8.2e-05 | 4.2e-05 | 3.7e-05 | 3.6e-05 | 0.86 |
|  | 18 dB | 3.3e-04 | 4.1e-05 | 3.6e-05 | 3.6e-05 | 3.6e-05 | 0.86 |
| 0.02 | 12 dB | 2.5e-02 | 1.3e-02 | 9.3e-03 | 6.6e-03 | 5.4e-03 | 0.69 |
|  | 14 dB | 4.1e-03 | 1.2e-03 | 6.9e-04 | 4.8e-04 | 4.1e-04 | 0.74 |
|  | 16 dB | 1.1e-03 | 3.4e-04 | 3.0e-04 | 3.0e-04 | 3.0e-04 | 0.74 |
|  | 18 dB | 5.9e-04 | 3.0e-04 | 3.0e-04 | 3.0e-04 | 3.0e-04 | 0.74 |

* With 16 dB or more of GKP squeezing, ancillas of about 12 dB reach the
  `35 p_in^3` floor (4.4e-6, 3.5e-5, 2.8e-4); the ancillas are not the
  limit.
* At 12 dB of GKP squeezing the Clifford faults dominate, whatever `p_in`.
* The acceptance is set by `p_in`: 0.93, 0.86 and 0.74.

One block type imperfect, the others ideal, calibrated gains. The factory
stops distilling where the output error equals `p_in`:

| GKP / ancillas | block | loss where distilling stops, `p_in` 0.005 / 0.01 / 0.02 | ratio error where distilling stops, `p_in` 0.005 / 0.01 / 0.02 | unitary error where distilling stops, `p_in` 0.01 | loss for 2x output error, `p_in` 0.01 |
|---|---|---|---|---|---|
| 16 / 16 dB | U1 | 2.8 % / 3.3 % / 3.8 % | 0.026 / 0.029 / 0.032 | 0.040 | 0.84 % |
|  | C | 2.7 % / 3.1 % / 3.6 % | 0.022 / 0.024 / 0.026 | 0.036 | 0.78 % |
|  | U2 | 4.0 % / 4.5 % / 5.1 % | 0.029 / 0.031 / 0.033 | 0.048 | 1.44 % |
| 18 / 18 dB | U1 | 3.1 % / 3.5 % / 3.9 % | 0.024 / 0.026 / 0.028 | 0.055 | 1.53 % |
|  | C | 3.0 % / 3.3 % / 3.7 % | 0.020 / 0.021 / 0.023 | 0.036 | 1.45 % |
|  | U2 | 4.0 % / 4.4 % / 4.8 % | 0.025 / 0.026 / 0.028 | 0.048 | 2.23 % |
| 20 / 20 dB | U1 | 3.0 % / 3.3 % / 3.6 % | 0.020 / 0.022 / 0.023 | 0.042 | 1.76 % |
|  | C | 2.9 % / 3.2 % / 3.5 % | 0.017 / 0.018 / 0.019 | 0.022 | 1.68 % |
|  | U2 | 3.7 % / 3.9 % / 4.3 % | 0.021 / 0.022 / 0.023 | 0.030 | 2.33 % |

* **Loss** is uniform over the block (both rows scaled by `sqrt(1 - loss)`).
* **Ratio error** is the change of the power splitting ratio `|S00|^2`,
  either sign, the block lossless; the worse sign is shown. The ideal
  ratios are 0.724 (U1), 0.382 (C) and 0.276 (U2).
* **Unitary error** is `exp(i eps H)` with a random Hermitian `H` of unit
  norm, worst of six draws. The draws scatter: 0.022-0.13 over all
  operating points and input errors.
* **The coupler `C` is the most sensitive block.** It appears twice per
  gate, and its loss enters the squeezed quadrature.
* **More GKP squeezing does not always help.** From 18 to 20 dB, the loss,
  ratio and unitary thresholds fall, because the coherent part of the error grows
  with the lattice envelope.
* **Feed-forward gains.** With the design gains (`gains="ideal"`) the loss
  thresholds are the same, since uniform loss does not change the
  calibrated gain. The coupler then tolerates a larger ratio error
  (0.022-0.034 against 0.017-0.026). U1 and U2 do not involve the gains.
* **The model is valid at the stopping point.** There the fault weight is
  0.06, 0.11 and 0.22 for the three input errors.
  A Monte Carlo of the fault model (2e6 samples), for the coupler at all
  nine points, gives output errors within 0.8 % of `p_in`
  (1.2 standard errors at most):
  at 16 dB, 4.98e-03 +- 5e-05, 1.00e-02 +- 8e-05, 2.02e-02 +- 1e-04.
  This holds also at `p_in = 0.02`, where the fault weight is above 0.1.

All three block types imperfect at once (output error, `p_in = 0.01`):

| GKP / ancillas | ideal | 0.5 % loss each | 1 % loss each | 2 % loss each | 1 % loss and 0.01 unitary error each |
|---|---|---|---|---|---|
| 16 / 14 dB | 3.8e-5 | 2.8e-4 | 4.8e-3 | 1.0e-1 | 2.1e-2 |
| 18 / 16 dB | 3.6e-5 | 5.6e-5 | 2.6e-3 | 1.3e-1 | 2.7e-2 |
| 20 / 18 dB | 3.6e-5 | 3.9e-5 | 3.2e-3 | 2.2e-1 | 1.4e-2 |

The passive factory has the same character as the version with inline
squeezers:

* it needs blocks of about 0.5 % loss and sub-percent matrix errors to
  approach the ideal;
* at about 1 % loss per block it distils only 2-4 x;
* with 2 % loss, or 1 % loss and a 1 % matrix error, it stops distilling.

The squeezing it needs (16-18 dB GKP, about 12 dB ancillas) lives in the
sources. The blocks' loss and matrix errors are what inverse design has to
lower.
