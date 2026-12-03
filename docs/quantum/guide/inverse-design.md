# Inverse design of quantum components

lightsim.quantum computes quantum figures of merit (state fidelities,
heralding probabilities, gate fidelities, photon statistics) together with
their exact gradients with respect to a device's S-matrix. lightsim's
inverse design takes an objective `S -> (value, g)`, so a quantum figure of
merit plugs straight into it:

```python
import numpy as np
import lightsim.quantum as lq

target = lq.diff.fock_vector({1: 1.0}, [10])           # what the device should make
fom = lq.diff.heralded_state_fom(target, herald={1: 1}, signal_cutoffs=[10],
                                 squeezing=[0.6, 0.0], herald_efficiency=0.9,
                                 probability_weight=0.5)
objective = lq.diff.objective(fom)                     # objective(S[m, n, k]) -> (value, g)

t = np.sqrt(0.5)
S = np.array([[t, 1j * t], [1j * t, t]])[:, :, None]   # a balanced coupler at one frequency
value, g = objective(S)                                # the figure of merit and dL/dRe(S) + i dL/dIm(S)
print(g.shape)
```

The objective then goes to lightsim's inverse design unchanged:

```text
problem = invdes.SMatrixProblem(..., engine="reverse")             # exact gradients (see below)
inv = invdes.InverseDesign(problem, design, objective=objective)
value, grad, info = inv.value_and_grad(rho, beta)
```

`S[m, n, k]` is lightsim's S-matrix: output channel `m`, input `n`,
frequency `k`. It is used as it comes, lossy and not unitary, with
reflections or extra ports when the problem asks for them. The objective
returns `g = dL/dRe(S) + i dL/dIm(S)`, the convention of `lightsim.invdes`.
Like lightsim's own objectives, it is to be maximised.

### Which lightsim engine

Quantum figures of merit depend on the phases between the entries of `S`:
interference, permanents, squeezed-state overlaps. lightsim's default adjoint
engine uses the continuous adjoint formula, which is good to a few per cent
per entry of `S`. Through a product of entries that becomes a larger gradient
error: 5.7 % for the two-photon coincidence probability in lightsim's own
test. `SMatrixProblem(..., engine="reverse")` differentiates the discrete
simulation exactly, at about four times the time and memory of the default.
On that test its error is 9e-5. Use it for quantum objectives. The
end-to-end checks here use it too
(`python/tests/quantum/test_lightsim_chain.py`).

## Figures of merit

A figure of merit is a function `fom(tape, S_k, **params)` that returns a
real scalar. `S_k` is the matrix at one frequency (outputs x inputs) as a
node of the tape. `lq.diff.objective` evaluates it at every frequency and
combines the values in one of two ways:

* `weights=` gives a weighted mean;
* `softmin=alpha` gives the smooth minimum `-(1/alpha) log mean exp(-alpha
  L_k)`, which optimises the worst frequency.

The gradient is accumulated to match. Three figures of merit are ready-made.

`heralded_state_fom(target, herald, signal_cutoffs, squeezing, phases=None,
displacement=None, herald_efficiency=None, probability_weight=0.0,
log=False, pure=False)` models heralded state preparation, as in a Gaussian
boson sampling source of cat or GKP states:

* Squeezed vacua (`squeezing[i]` on input `i`) enter the device.
* The outputs in `herald` (`{output: photons}`) see number-resolving
  detectors of efficiency `herald_efficiency`.
* The other outputs are compared with `target`.

It returns `F * P^w`, or `log F + w log P` with `log=True`. `P` is the exact
heralding probability.

`gaussian_state_fom(target_cov, target_means=None, squeezing=None, ...,
modes=None)` returns the fidelity of the output Gaussian state with a target
Gaussian state, for example a two-mode squeezer or a cluster-state resource.

`gate_fom(target, inputs, outputs, success_weight=0.0, log=False)` models a
post-selected or heralded linear-optical gate. Photons enter in the
occupation patterns `inputs`, one per logical input including ancilla
photons. The logical outputs are the patterns `outputs`, including the herald
pattern. The figure of merit is the process fidelity plus `success_weight`
times the success probability.

To write your own, use the tape directly:

```python
def fom(t, S):
    st = t.vacuum(3).squeeze(0, 0.8).squeeze(1, 0.7).squeeze(2, -0.6)
    st = st.linear(S).loss(2, 0.95)              # the device, then a lossy detector path
    h = st.heralded({1: 2, 2: 1}, target, [12])  # dict of Vars: probability, fidelity, state
    return (h["fidelity"].log() + 0.3 * h["probability"].log()).real
```

The tape's objects are:

* `Var`: supports `+ - * / @ **`, `.real`, `.conj()`, `.T`, `.H`, `.abs2()`,
  `.sum()`, `.trace()`, `.log()`, `.exp()`, `.sqrt()`, `.inv()`,
  `.logdet()`, `.sqrtm()`, `.gather()`, `.take()` and `.reshape()`.
* `State`: the operations and figures of merit of the
  [differentiable layer](../modules/differentiable.md).
* `Tape`: also offers `permanent`, `loop_hafnian`, `recurrence`,
  `transition_amplitudes` and `gate_figures`.

`lq.diff.value_and_grad(fom, *arrays)` evaluates any figure of merit with
gradients for all of its array arguments.

## Optimising source parameters with the geometry

Squeezing, displacements and detector efficiencies can be optimised
together with the device. Name them in the figure of merit and give their
values to `objective`:

```python
rng = np.random.default_rng(0)
S3 = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0][:, :, None]   # a three-port device at one frequency
target12 = lq.diff.fock_vector({1: 1.0}, [12])
fom = lq.diff.heralded_state_fom(target12, {1: 1, 2: 1}, [12], squeezing="r")
objective = lq.diff.objective(fom, params={"r": np.array([0.8, 0.7, -0.6])})
value, g = objective(S3)
objective.param_grads["r"].real      # dL/dr, weighted like the value
objective.values                     # the value at each frequency
```

## The free phase reference

The phase of `S[signal, input]` rotates a heralded state against its target.
That phase is set by the device's arbitrary transmission phase, while in an
experiment the pump phase or the local oscillator is free. Use
`heralded_state_fom(..., free_phase=True)` so that this phase does not count
against the design. It maximises the fidelity over a phase rotation
`exp(-i theta n)` of each signal mode of the target, which for a GKP state
is the orientation of its lattice.

The best rotation is found at each evaluation (the dependence is a
trigonometric polynomial: a grid, then Newton steps) and is left in
`fom.last_rotation`. The fidelity is stationary in the rotation there, so the
gradient taken at that rotation is the exact gradient of the maximised
figure of merit. `lq.diff.best_rotation(state, target, cutoffs, pure)` does
the same for a custom figure of merit.

`squeezing`, `phases` (one real value per input) and `displacement` (one
complex value per input) can each be given as a name and optimised through
`objective(..., params=...)`.

## Which route for heralding

Heralded states are computed through the density matrix by default
(`pure=False`). That route gives exact gradients in every direction,
including the lossy directions of a real S-matrix. `pure=True` uses the
state vector. It is far cheaper (the square root of the cost), but its
gradient misses the first-order effect of loss, so use it only when every
parameter keeps the state pure. The heralding probability is exact in both
routes, and so is the fidelity when the signal cutoffs hold the target.

## Encoded qubits and factories

`Tape.cat`, `Tape.gkp` and `Tape.kets` build non-Gaussian states as sums of
Gaussians (`GaussSum`). They go through the same channels (`.linear(S)`,
`.passive`, `.loss`, `.homodyne`), and their fidelities, Wigner functions,
stabilisers and exact binned GKP readout (`.readout_plus`, `.parity`) are
differentiable. A cat or GKP target can therefore be compared with a
device's output directly, not only through a Fock vector.

For a factory, two parts chain into one differentiable figure of merit from
the device matrices of each gate:

* the GKP noise model (`Tape.model_noise`, `parity_gaussian`,
  `pair_pauli_rates`);
* the 15-to-1 fault model (`Tape.distill`).

[Distillation](../modules/distillation.md) works through an example.

## What it was checked against

The chain from the design density through lightsim, lightsim.quantum and
lightsim's adjoint was compared with finite differences of the whole chain,
on a 2 x 2 coupler in 2.5-D at three wavelengths. The agreement is 4e-6 to
4e-5 after Richardson extrapolation of the differences. The layer itself was
compared with finite differences and with MrMustard. The numbers and costs
are in [Differentiable simulation](../modules/differentiable.md), and the
plan for non-Gaussian encodings and magic-state factories is in
[Quantum inverse design: encodings and factories](../design/quantum-factories.md).
