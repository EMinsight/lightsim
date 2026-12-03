# Sources and detectors

## Microring SFWM sources

`RingSfwm` (JSON task `ring_source`) takes the pump, signal and idler
resonance frequencies, loaded quality factors and escape efficiencies (what
lightsim's harmonic inversion and through-port spectra give), the ring
length, group index and the waveguide nonlinear parameter gamma. For a
Gaussian pump pulse (energy, duration, detuning) it computes the joint
spectral amplitude

`psi(ws, wi) = -i g sqrt(4 ke_s ke_i) H_s(ws) H_i(wi) A2(ws + wi)`,

with `H(w) = 1 / (kappa - i (w - w0))`, `g = gamma hbar omega_p v_g^2 / L`
and `A2` the spectrum of the squared intracavity pump. The mean pair number
per pulse is absolute (`int |psi|^2 dws dwi / (2 pi)^2`); it is checked
against an independent time-domain integral and, for long pulses, against the
low-gain output flux of the linearised Langevin equations (CW pair rate).

From the JSA: Schmidt decomposition (purity, Schmidt number), the heralded
signal photon (a mixed spectral state, with an idler filter) for interference
in the spectral engine, the spectral heralding efficiency with filters, and a
Gaussian model (one two-mode squeezer per Schmidt mode, `sinh^2 r_k = mu
lambda_k^2`) for multi-pair statistics: herald and coincidence probabilities,
heralding efficiency, heralded and marginal g2, with arm efficiencies and
dark counts.

## SPDC in a waveguide

`spdc_waveguide` gives the JSA shape from the pump bandwidth and the phase
mismatch of a length-L waveguide with first-order dispersion (group indices);
the pair number per pulse is an input.

## Single-photon emitters

`Emitter` (lifetime T1, pure dephasing rate, one- and two-photon
probabilities): the photon's spectral density matrix is the Fourier transform
of `rho(t, t') = G exp(-G (t + t')/2) exp(-gamma* |t - t'|)`, so two photons
interfere with visibility `T2 / 2 T1`; `g2 = 2 p2 / (p1 + 2 p2)^2`.

## Detectors

A detector is `P(k | n)`: efficiency (binomial thinning), Poisson dark counts
per gate, photon-number resolution (full, capped, threshold, or `bins`
threshold detectors behind a splitter reporting the number of clicks). It
acts as a POVM in Fock measurements and gates. `measured_rate(r, tau)` gives
the dead-time-limited count rate; `window_efficiency(window, sigma)` the
fraction of events inside a coincidence window for Gaussian timing jitter.
