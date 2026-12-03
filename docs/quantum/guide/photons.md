# Photons: Fock states, distinguishability and measurement

## Fock states through a circuit

* `fock_amplitude(U, s, t)`: one amplitude, `perm(U[t, s]) / sqrt(s! t!)`
  (Glynn's formula, repeated rows and columns without expansion).
* `fock_distribution(U, s)`: every outcome at once with SLOS (photons added
  one at a time; [../modules/slos.md](../modules/slos.md)); lost photons
  summed over for a lossy `U`; `no_loss=True` for the outcomes with every
  photon detected.
* `fock` task (JSON): a superposition input, the circuit, a measurement mask
  per mode or per channel, an expected state; returns the probability of
  success, the conditional density matrix of the kept modes and the fidelity
  (the squared and the root convention; qINTERCONNECT reports the root one).

## Partially distinguishable photons

Real photons differ in spectrum, arrival time and purity. The spectral
engine gives each photon a spectral density matrix on a frequency grid (pure:
Gaussian, Lorentzian, emitter, any amplitudes; mixed: heralded photons from
impure sources, emitters with dephasing) and evaluates the circuit at every
grid point, so the frequency dependence of couplers and filters enters
exactly. Detectors are flat-band. The probability of an outcome is a sum over
pairs of permutations of traces of small matrices
([../modules/spectral.md](../modules/spectral.md)), exact for any spectra, for
up to six photons.

`hom` returns the coincidence probability, that of the same photons made
distinguishable and the visibility. For identical photons through an
asymmetric coupler it gives `2RT / (R^2 + T^2)`; for Gaussian packets of rms
width `sigma` a dip `1/2 (1 - exp(-(2 pi sigma tau)^2))`.

Photons described only by a Gram matrix of internal states (no frequency
dependence) use the same engine through `Photons::from_gram`.

## Measurements and detectors

A channel groups modes seen by one detector and is kept (`100`), traced
(`200`) or detected with an outcome. Detectors are POVMs diagonal in photon
number ([sources.md](sources.md#detectors)): efficiency, dark counts,
number-resolution cap, threshold, multiplexed threshold arrays.
