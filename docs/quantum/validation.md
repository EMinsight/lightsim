# Validation

`lightsim quantum validate` runs every case below on the CPU; `--gpu N` adds the GPU cases
(every GPU result against the CPU reference). `cargo test -p lightsim-quantum` runs the same
suite plus unit tests; `python -m pytest python/tests/quantum` runs the Python tests, the cross-checks
against The Walrus, Strawberry Fields and Perceval (when installed), the three lightsim
connections ([guide/lightsim.md](guide/lightsim.md)), the gradient cross-checks against MrMustard
(when installed) and the inverse-design chain through lightsim (when installed); see
[modules/differentiable.md](modules/differentiable.md). The `gradient` cases compare tape
gradients with central finite differences: their value is the largest error relative to the
largest derivative.

## Results per machine

| machine | CPU cases | GPU cases | Python tests |
|---|---|---|---|
| RTX PRO 6000 host | 110 / 110 passed | 19 / 19 passed | 33 passed, 1 skipped |
| GB10 host | 110 / 110 passed | 19 / 19 passed | 33 passed, 1 skipped (MrMustard cross-checks, run in a Python 3.11 environment: 5 passed) |
| Apple M1 Pro | 110 / 110 passed | – | 26 passed, 6 skipped |

### Portable GPU backend (Vulkan, Metal)

`validate --gpu vulkan:N` / `--gpu metal:N` runs the CUDA backend's GPU cases (the same inputs,
drawn from the same generator in the same order) on the portable backend
([guide/gpu.md](guide/gpu.md)); in double-single it adds the device self-test of the
error-free transformations. Tolerances: the CUDA backend's in f64; in double-single scaled by
2^-48 / 2^-53 = 32 (the case names say so). Every double-single error measured also meets the
unscaled f64 tolerance.

| machine | device | precision | GPU cases |
|---|---|---|---|
| Apple M1 Pro | Apple M1 Pro (Metal) | double-single | 29 / 29 passed |
| AMD Ryzen AI Max+ PRO 495 host | Radeon 8065S (Vulkan, Mesa RADV) | f64 | 27 / 27 passed |
| AMD Ryzen AI Max+ PRO 495 host | Radeon 8065S (Vulkan, Mesa RADV) | double-single | 29 / 29 passed |
| GB10 host | GB10 (Vulkan, NVIDIA driver) | f64 | 27 / 27 passed |
| GB10 host | GB10 (Vulkan, NVIDIA driver) | double-single | 29 / 29 passed |
| RTX PRO 6000 host | RTX PRO 6000 (Vulkan, NVIDIA driver) | f64 | 27 / 27 passed |
| RTX PRO 6000 host | RTX PRO 6000 (Vulkan, NVIDIA driver) | double-single | 29 / 29 passed |

On the RTX PRO 6000 and the GB10 the CUDA backend's GPU cases give identical values with and
without the portable backend compiled in (27 / 27 on each, `--features cuda` at main against
`--features cuda,wgpu`, same card, same job).
The CPU cases are identical too, apart from three whose value changes from run to run on main
itself (parallel reductions in a different order: the hafnian and loop-hafnian Schur-recursion
checks at 28 x 28 and the recursive-LU torontonian). Python tests of a `cuda,wgpu` build on the
GB10 host: 39 passed, 2 skipped.

## CPU cases

| group | case | value | reference | error | tolerance |
|---|---|---|---|---|---|
| permanent | Glynn (Gray code) vs sum over permutations, n=4 | 2.948978197e-16 | 0 | 2.9e-16 | 1e-10 |
| permanent | Ryser (Gray code) vs sum over permutations, n=4 | 8.597675002e-16 | 0 | 8.6e-16 | 1e-10 |
| permanent | Glynn (Gray code) vs sum over permutations, n=6 | 2.614042966e-15 | 0 | 2.6e-15 | 1e-10 |
| permanent | Ryser (Gray code) vs sum over permutations, n=6 | 1.654680797e-15 | 0 | 1.7e-15 | 1e-10 |
| permanent | Glynn (Gray code) vs sum over permutations, n=8 | 6.644803867e-15 | 0 | 6.6e-15 | 1e-10 |
| permanent | Ryser (Gray code) vs sum over permutations, n=8 | 3.055484186e-14 | 0 | 3.1e-14 | 1e-10 |
| permanent | multithreaded Glynn vs single-thread Ryser, n=20 | 1.985160299e-12 | 0 | 2.0e-12 | 1e-09 |
| permanent | perm(all-ones n x n) = n!, n=5 | 1 | 1 | 0.0e+00 | 1e-09 |
| permanent | perm(all-ones n x n) = n!, n=10 | 1 | 1 | 0.0e+00 | 1e-09 |
| permanent | perm(all-ones n x n) = n!, n=12 | 1 | 1 | 0.0e+00 | 1e-09 |
| permanent | repeated rows/columns without expansion vs expanded | 7.1481497e-15 | 0 | 7.1e-15 | 1e-10 |
| hafnian | haf(all-ones 2n x 2n) = (2n-1)!!, n=3 | 1 | 1 | 5.8e-15 | 1e-09 |
| hafnian | haf(all-ones 2n x 2n) = (2n-1)!!, n=5 | 1 | 1 | 3.1e-14 | 1e-09 |
| hafnian | haf(all-ones 2n x 2n) = (2n-1)!!, n=8 | 1 | 1 | 3.5e-12 | 1e-09 |
| hafnian | eigenvalue-trace hafnian vs sum over perfect matchings, 6x6 | 4.800321183e-15 | 0 | 4.8e-15 | 1e-09 |
| hafnian | loop hafnian vs sum over matchings with loops, 6x6 | 1.94552106e-15 | 0 | 1.9e-15 | 1e-09 |
| hafnian | eigenvalue-trace hafnian vs sum over perfect matchings, 10x10 | 4.046621292e-14 | 0 | 4.0e-14 | 1e-09 |
| hafnian | loop hafnian vs sum over matchings with loops, 10x10 | 7.053965994e-15 | 0 | 7.1e-15 | 1e-09 |
| hafnian | haf([[0, B], [B^T, 0]]) = perm(B), 6x6 | 9.717924129e-14 | 0 | 9.7e-14 | 1e-09 |
| fock | Hong-Ou-Mandel: P(1,1) through a 50:50 coupler = 0 | 0 | 0 | 0.0e+00 | 1e-14 |
| fock | Hong-Ou-Mandel: P(2,0) = 1/2 | 0.5 | 0.5 | 2.2e-16 | 1e-14 |
| fock | coincidence (1-2R)^2 for reflectivity R=0.2 | 0.36 | 0.36 | 0.0e+00 | 1e-14 |
| fock | coincidence (1-2R)^2 for reflectivity R=0.7 | 0.16 | 0.16 | 5.6e-17 | 1e-14 |
| fock | Fourier suppression law, 4 photons in a 4-mode DFT: forbidden weight | 4.851750917e-32 | 0 | 4.9e-32 | 1e-12 |
| fock | 4-photon output distribution sums to 1 | 1 | 1 | 0.0e+00 | 1e-12 |
| fock | 3 photons in a 5-mode Haar interferometer: most likely outcome vs |perm|^2/prod t! | 0.1302341795 | 0.1302341795 | 2.8e-17 | 1e-12 |
| distinguishability | fully distinguishable photons: P(1,1,1) = perm(|U|^2) | 0.5775717742 | 0.5775717742 | 0.0e+00 | 1e-12 |
| distinguishability | two photons with overlap |<a|b>|^2 = 0.49: P_c = (1 - 0.49)/2 | 0.255 | 0.255 | 1.7e-16 | 1e-12 |
| distinguishability | HOM dip of Gaussian packets at delay 2 ps: 1/2(1 - exp(-(2 pi sigma tau)^2)) | 0.1116347644 | 0.1116347644 | 8.9e-16 | 1e-09 |
| distinguishability | HOM dip of Gaussian packets at delay 5 ps: 1/2(1 - exp(-(2 pi sigma tau)^2)) | 0.3969235038 | 0.3969235038 | 1.1e-16 | 1e-09 |
| distinguishability | HOM visibility through a 30:70 coupler = 2RT/(R^2+T^2) | 0.724137931 | 0.724137931 | 1.0e-15 | 1e-12 |
| loss | pure loss on |4>: binomial photon-number distribution | 2.220446049e-16 | 0 | 2.2e-16 | 1e-12 |
| loss | Halmos dilation of a lossy 4x4 matrix is unitary | 8.881784197e-16 | 0 | 8.9e-16 | 1e-10 |
| loss | lossy evolution keeps trace 1 (lost photons traced out) | 1 | 1 | 1.1e-15 | 1e-12 |
| loss | squeezed vacuum through loss: Var(x) = eta e^{-2r} + 1 - eta | 0.4413275626 | 0.4413275626 | 5.6e-17 | 1e-12 |
| gaussian | two-mode squeezed vacuum: p(2,2) = tanh^4 r / cosh^2 r | 0.05919429474 | 0.05919429474 | 7.6e-17 | 1e-12 |
| gaussian | two-mode squeezed vacuum: p(1,2) = 0 | 1.580020032e-16 | 0 | 1.6e-16 | 1e-14 |
| gaussian | TMSV marginal is thermal with nbar = sinh^2 r: p(3) | 0.01707295093 | 0.01707295093 | 1.7e-17 | 1e-12 |
| gaussian | TMSV photon-number covariance = nbar (nbar + 1) | 0.5696183959 | 0.5696183959 | 1.1e-16 | 1e-12 |
| gaussian | coherent state: Poisson p(4) | 0.005702236517 | 0.005702236517 | 6.9e-17 | 1e-12 |
| gaussian | squeezed vacuum: p(4) = 4!/(2^2 2!)^2 tanh^4 r / cosh r | 0.01516612295 | 0.01516612295 | 2.5e-16 | 1e-12 |
| gaussian | squeezed vacuum: p(3) = 0 | 9.845667437e-17 | 0 | 9.8e-17 | 1e-14 |
| gaussian | homodyne variance of the squeezed quadrature = e^{-2r} | 0.3678794412 | 0.3678794412 | 1.7e-16 | 1e-12 |
| gaussian | homodyne variance of the anti-squeezed quadrature = e^{2r} | 2.718281828 | 2.718281828 | 4.4e-16 | 1e-12 |
| gaussian | heterodyne outcome variance of vacuum = 1/2 per quadrature of alpha | 0.5 | 0.5 | 0.0e+00 | 1e-14 |
| gaussian | fidelity of vacuum and thermal (nbar 0.5) = 1/(1+nbar) | 0.6666666667 | 0.6666666667 | 0.0e+00 | 1e-09 |
| gaussian | mean photons through a 4-mode interferometer = sum |U|^2 sinh^2 r | 0.3199234777 | 0.3199234777 | 1.1e-16 | 1e-12 |
| gaussian | threshold detection: all-click probability = Tor(O)/sqrt(det Q) | 0.05488034035 | 0.05488034035 | 7.8e-16 | 1e-10 |
| gaussian | GBS threshold distribution sums to 1 (16 patterns) | 1 | 1 | 1.1e-16 | 1e-10 |
| gaussian | lossy 2-mode GBS: PNR probabilities sum to 1 (cutoff 12, truncated tail) | 0.9999998665 | 1 | 1.3e-07 | 1e-06 |
| gaussian | threshold click of a coherent state through loss 1/2: 1 - exp(-eta |alpha|^2) | 0.3934693403 | 0.3934693403 | 1.1e-16 | 1e-12 |
| squeezing | ring squeezer at zero offset, no loss: S_- S_+ = 1 (pure) | 1 | 1 | 6.7e-16 | 1e-12 |
| squeezing | S_-(0) = ((1-eps)/(1+eps))^2 | 0.1836734694 | 0.1836734694 | 1.7e-16 | 1e-12 |
| squeezing | far outside the linewidth the noise returns to shot noise | 0.9998400314 | 1 | 1.6e-04 | 1e-03 |
| gates | post-selected CNOT (Ralph et al. 2002): success 1/9 | 0.1111111111 | 0.1111111111 | 4.2e-17 | 1e-12 |
| gates | post-selected CNOT: process fidelity 1 | 1 | 1 | 2.2e-16 | 1e-12 |
| gates | KLM nonlinear sign gate: success 1/4 | 0.25 | 0.25 | 2.8e-17 | 1e-12 |
| gates | KLM nonlinear sign gate: fidelity 1 | 1 | 1 | 2.2e-16 | 1e-12 |
| gates | type-I fusion (Browne-Rudolph): success 1/2 | 0.5 | 0.5 | 1.1e-16 | 1e-12 |
| gates | type-I fusion: fidelity 1 with feed-forward | 1 | 1 | 0.0e+00 | 1e-12 |
| gates | type-II fusion: success 1/2 over the logical basis | 0.5 | 0.5 | 2.2e-16 | 1e-12 |
| gates | dual-rail Bell-state measurement: success 1/2 | 0.5 | 0.5 | 3.3e-16 | 1e-12 |
| gates | dual-rail Bell-state measurement: error 0 | 0 | 0 | 0.0e+00 | 1e-12 |
| gates | GHZ-3 from two Bell pairs by type-I fusion: success 1/2 | 0.5 | 0.5 | 2.8e-16 | 1e-12 |
| gates | GHZ-3 from two Bell pairs: fidelity 1 | 1 | 1 | 2.2e-16 | 1e-12 |
| gates | Bell measurement with threshold detectors of efficiency 0.9: success 0.9^2 / 2 | 0.405 | 0.405 | 2.8e-16 | 1e-12 |
| circuits | Clements decomposition of a 6x6 Haar unitary: reconstruction error | 1.776414437e-15 | 0 | 1.8e-15 | 1e-09 |
| circuits | Clements mesh built from 50:50 couplers and phase shifters reproduces U | 2.685504341e-15 | 0 | 2.7e-15 | 1e-09 |
| circuits | all-pass ring transmission on resonance = ((r - a)/(1 - r a))^2 | 0.6709693692 | 0.6709693692 | 2.2e-16 | 1e-12 |
| circuits | ring from resonance data, critical coupling (escape 1/2): kappa^2 = 1 - a^2 | 0.03038147689 | 0.03038147689 | 1.0e-17 | 1e-12 |
| detectors | threshold detector, 3 photons, efficiency 0.7: P(click) = 1 - 0.3^3 | 0.973 | 0.973 | 0.0e+00 | 1e-12 |
| detectors | 2-bin multiplexed detector, 2 photons: P(2 clicks) = 1/2 | 0.5 | 0.5 | 0.0e+00 | 1e-12 |
| detectors | dark counts: P(0 | 0 photons) = 1 - p_dark | 0.99 | 0.99 | 0.0e+00 | 1e-12 |
| sources | SFWM ring: pairs per pulse from the JSA vs the time-domain integral (relative) | 0.0001336045945 | 0 | 1.3e-04 | 1e-02 |
| sources | SFWM ring: long-pulse limit = CW pair rate (Langevin low-gain flux) x duration (relative) | 0.008112501762 | 0 | 8.1e-03 | 2e-02 |
| sources | SFWM ring, equal linewidths, Gaussian pump: best purity over durations = 0.92 | 0.9170676252 | 0.92 | 2.9e-03 | 1e-02 |
| sources | single-Schmidt-mode pair source: unheralded g2 = 2 | 2 | 2 | 4.4e-16 | 1e-09 |
| sources | single-mode pair source with an ideal threshold herald: heralding efficiency 1 | 1 | 1 | 0.0e+00 | 1e-12 |
| sources | single-mode pair source, threshold herald: heralded g2 = 2 mu / (1 + mu) | 0.09523809524 | 0.09523809524 | 5.6e-16 | 1e-09 |
| sources | emitter with pure dephasing: photon purity = T2/(2 T1) (Bylander 2003) | 0.7146316839 | 0.7142857143 | 3.5e-04 | 2e-02 |
| sources | emitter two-photon admixture p2 = 0.01: g2 = 2 p2 / (p1 + 2 p2)^2 | 0.02 | 0.02 | 0.0e+00 | 1e-12 |
| spec | JSON document: qINTERCONNECT-style mask [1, 200] on HOM output: P = 0 | 0 | 0 | 0.0e+00 | 1e-14 |
| gradient | tape: inverse, log det, matrix sqrt, products vs finite differences | 1.365226778e-10 | 0 | 1.4e-10 | 1e-06 |
| gradient | Gaussian: purity and photon numbers through a lossy complex 3x3 T | 2.304648256e-10 | 0 | 2.3e-10 | 1e-06 |
| gradient | Gaussian: homodyne-conditioned state and outcome density | 1.381991792e-10 | 0 | 1.4e-10 | 1e-06 |
| gradient | Gaussian: heterodyne-conditioned state and outcome density | 3.978508095e-10 | 0 | 4.0e-10 | 1e-06 |
| gradient | Gaussian: Uhlmann fidelity of two mixed states (Banchi et al.) | 9.317688342e-09 | 0 | 9.3e-09 | 1e-06 |
| gradient | Gaussian: photon-number probability (loop hafnian) of pattern (2, 1, 1) | 7.549474804e-10 | 0 | 7.5e-10 | 1e-06 |
| gradient | Gaussian: d(squeezing variance)/d(eta) through loss = e^-2r - 1 | -0.798103482 | -0.798103482 | 1.1e-16 | 1e-12 |
| fock | Bargmann recurrence: squeezed coherent state vs operator exponentials (1 - |overlap|) | 0 | 0 | 0.0e+00 | 1e-12 |
| fock | density matrix of a lossy three-mode state: diagonal vs loop-hafnian probabilities | 1.110223025e-16 | 0 | 1.1e-16 | 1e-12 |
| gradient | Bargmann recurrence gradient (lower-index amplitudes) vs finite differences | 1.443527896e-10 | 0 | 1.4e-10 | 1e-06 |
| fock | heralded single photon from a two-mode squeezer: P = tanh^2 r / cosh^2 r | 0.1235210538 | 0.1235210538 | 1.7e-16 | 1e-14 |
| fock | heralded single photon from a two-mode squeezer: fidelity with |1> = 1 | 1 | 1 | 2.2e-15 | 1e-12 |
| gradient | heralded single photon: dP/dr analytic | 0.4624713528 | 0.4624713528 | 1.7e-16 | 1e-12 |
| gradient | heralded cat-like state: fidelity x sqrt(probability) wrt lossy T, r, alpha | 7.003547439e-10 | 0 | 7.0e-10 | 1e-06 |
| gradient | post-selected CNOT on a lossy 6-mode T: success and process fidelity | 1.172604494e-10 | 0 | 1.2e-10 | 1e-06 |
| encodings | cat state (alpha = 1.3 + 0.4i, phase 0.7) as 4 Gaussians vs its Fock vector: |rho - rho_Fock| | 2.407483354e-16 | 0 | 2.4e-16 | 1e-12 |
| encodings | odd cat: Wigner function at the origin = -1/(2 pi) (parity -1) | -0.1591549431 | -0.1591549431 | 5.6e-17 | 1e-13 |
| encodings | finite-energy GKP |0>, 10 dB: x readout error = 1D series of the peak width (model exact here) | 7.391233838e-05 | 7.391233834e-05 | 3.6e-14 | 1e-12 |
| encodings | GKP effective squeezing from the stabiliser <exp(i l x)> of a 10 dB state: 10 dB | 10 | 10 | 7.1e-15 | 1e-09 |
| encodings | cat through a lossy coupler: homodyne density integrates to 1 (Simpson, 2000 points) | 1 | 1 | 5.6e-16 | 1e-09 |
| gradient | cat through a lossy coupler, homodyne, fidelity with a cat: vs finite differences | 1.715128299e-10 | 0 | 1.7e-10 | 1e-06 |
| gradient | exact GKP readout through loss and squeezing (sum of Gaussians): vs finite differences | 4.308991767e-11 | 0 | 4.3e-11 | 1e-06 |
| gkp | Gaussian-noise parity series vs closed-form logical error, variance 0.3 | 0.02212424214 | 0.02212424214 | 1.6e-16 | 1e-12 |
| gkp | correlated two-form parity vs Monte Carlo (400k samples), |difference| / 5 sigma | 0.1332624447 | 0 | 1.3e-01 | 1e+00 |
| distill | 15-to-1, magic-state errors only (p = 1e-3): P(accept and wrong) / 35 p^3 | 0.9880705259 | 1 | 1.2e-02 | 2e-02 |
| distill | 15-to-1, magic-state errors only (p = 1e-3): acceptance vs 1 - 15 p | 0.985104581 | 0.985 | 1.0e-04 | 2e-04 |
| distill | X error on a freshly prepared |+> (a stabiliser) is harmless through the T layer: acceptance | 1 | 1 | 4.4e-16 | 1e-12 |
| distill | 15-to-1 with Clifford faults: first-order model vs Monte Carlo (1e6 configurations), output error, |diff| / (5 sigma + 10 %) | 0.2114856373 | 0 | 2.1e-01 | 1e+00 |

## GPU cases: RTX PRO 6000 host

| case | value | error | tolerance |
|---|---|---|---|
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.7e-13) | 3.564e-16 | 3.6e-16 | 2.7e-12 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.2e-9) | 1.961e-14 | 2.0e-14 | 1.2e-08 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.1e-5) | 3.384e-12 | 3.4e-12 | 4.1e-04 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-3) | 4.568e-10 | 4.6e-10 | 5.2e-02 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.7e-16) | 1.706e-15 | 1.7e-15 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-14) | 1.436e-15 | 1.4e-15 | 1.6e-13 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.3e-12) | 9.185e-16 | 9.2e-16 | 1.3e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.4e-12) | 4.192e-15 | 4.2e-15 | 2.4e-11 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.1e-11) | 4.041e-14 | 4.0e-14 | 4.1e-10 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-9) | 5.002e-13 | 5.0e-13 | 4.4e-08 |
| perm(all-ones 20 x 20) = 20! | 1.000e+00 | 1.1e-13 | 1.0e-09 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error | 2.276e-14 | 2.3e-14 | 1.0e-11 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error | 5.204e-18 | 5.2e-18 | 1.0e-13 |
| GPU 5-photon distribution sums to 1 | 1.000e+00 | 1.1e-15 | 1.0e-11 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error | 5.421e-19 | 5.4e-19 | 1.0e-14 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error | 1.310e-16 | 1.3e-16 | 1.0e-14 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 9.791e-16 | 9.8e-16 | 1.0e-13 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative | 0.000e+00 | 0.0e+00 | 1.0e-12 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative | 5.588e-16 | 5.6e-16 | 1.0e-11 |

## GPU cases: GB10 host

| case | value | error | tolerance |
|---|---|---|---|
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.7e-13) | 3.564e-16 | 3.6e-16 | 2.7e-12 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.2e-9) | 1.961e-14 | 2.0e-14 | 1.2e-08 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.1e-5) | 3.384e-12 | 3.4e-12 | 4.1e-04 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-3) | 4.568e-10 | 4.6e-10 | 5.2e-02 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.7e-16) | 1.706e-15 | 1.7e-15 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-14) | 1.436e-15 | 1.4e-15 | 1.6e-13 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.3e-12) | 9.185e-16 | 9.2e-16 | 1.3e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.4e-12) | 4.192e-15 | 4.2e-15 | 2.4e-11 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.1e-11) | 4.041e-14 | 4.0e-14 | 4.1e-10 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-9) | 5.002e-13 | 5.0e-13 | 4.4e-08 |
| perm(all-ones 20 x 20) = 20! | 1.000e+00 | 1.1e-13 | 1.0e-09 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error | 2.276e-14 | 2.3e-14 | 1.0e-11 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error | 6.939e-18 | 6.9e-18 | 1.0e-13 |
| GPU 5-photon distribution sums to 1 | 1.000e+00 | 0.0e+00 | 1.0e-11 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error | 5.421e-19 | 5.4e-19 | 1.0e-14 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error | 1.301e-16 | 1.3e-16 | 1.0e-14 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 9.791e-16 | 9.8e-16 | 1.0e-13 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative | 0.000e+00 | 0.0e+00 | 1.0e-12 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative | 5.588e-16 | 5.6e-16 | 1.0e-11 |

## GPU cases, portable backend: Apple M1 Pro (Metal), double-single

29 / 29 passed.

| case | value | error | tolerance |
|---|---|---|---|
| double-single self-test: inexact TwoSum / TwoProd results on the device (of 8192) | 0.000e+00 | 0.0e+00 | 0.0e+00 |
| double-single self-test: largest relative error of sums and products, in units of 2^-48 | 2.789e+00 | 2.8e+00 | 8.0e+00 |
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference; tol x 32 for ds) | 1.211e-11 | 1.2e-11 | 3.2e-08 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 4.038e-15 | 4.0e-15 | 3.2e-10 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 3.182e-14 | 3.2e-14 | 3.2e-10 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 7.366e-14 | 7.4e-14 | 3.2e-11 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 2.128e-13 | 2.1e-13 | 3.2e-11 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 9.405e-14 | 9.4e-14 | 3.2e-11 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.212e-13 | 1.2e-13 | 3.2e-11 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 8.684e-14 | 8.7e-14 | 3.2e-11 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13; tol x 32 for ds) | 1.519e-14 | 1.5e-14 | 6.3e-11 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9; tol x 32 for ds) | 3.811e-13 | 3.8e-13 | 5.1e-07 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5; tol x 32 for ds) | 1.713e-11 | 1.7e-11 | 1.4e-02 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3; tol x 32 for ds) | 1.880e-10 | 1.9e-10 | 2.2e+00 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.1e-16; tol x 32 for ds) | 1.172e-14 | 1.2e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.9e-15; tol x 32 for ds) | 3.147e-14 | 3.1e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-14; tol x 32 for ds) | 2.266e-13 | 2.3e-13 | 1.7e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.1e-12; tol x 32 for ds) | 1.500e-14 | 1.5e-14 | 2.0e-09 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.6e-11; tol x 32 for ds) | 2.283e-13 | 2.3e-13 | 2.1e-08 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 9.1e-10; tol x 32 for ds) | 2.010e-13 | 2.0e-13 | 2.9e-07 |
| perm(all-ones 20 x 20) = 20! (tol x 32 for ds) | 1.000e+00 | 1.4e-12 | 3.2e-08 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error (tol x 32 for ds) | 2.705e-12 | 2.7e-12 | 3.2e-10 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error (tol x 32 for ds) | 1.379e-16 | 1.4e-16 | 3.2e-12 |
| GPU 5-photon distribution sums to 1 (tol x 32 for ds) | 1.000e+00 | 3.1e-15 | 3.2e-10 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error (tol x 32 for ds) | 1.323e-17 | 1.3e-17 | 3.2e-13 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error (tol x 32 for ds) | 8.934e-17 | 8.9e-17 | 3.2e-13 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude (tol x 32 for ds) | 1.389e-14 | 1.4e-14 | 3.2e-12 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative (tol x 32 for ds) | 1.014e-14 | 1.0e-14 | 3.2e-11 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative (tol x 32 for ds) | 8.555e-15 | 8.6e-15 | 3.2e-10 |

## GPU cases, portable backend: Radeon 8065S (Vulkan), f64

27 / 27 passed.

| case | value | error | tolerance |
|---|---|---|---|
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference) | 4.041e-12 | 4.0e-12 | 1.0e-09 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference) | 1.682e-16 | 1.7e-16 | 1.0e-11 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference) | 2.314e-16 | 2.3e-16 | 1.0e-11 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference) | 2.303e-15 | 2.3e-15 | 1.0e-12 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 1.851e-14 | 1.9e-14 | 1.0e-12 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 6.443e-15 | 6.4e-15 | 1.0e-12 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference) | 4.833e-15 | 4.8e-15 | 1.0e-12 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference) | 1.252e-14 | 1.3e-14 | 1.0e-12 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13) | 3.232e-16 | 3.2e-16 | 2.0e-12 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9) | 3.578e-15 | 3.6e-15 | 1.6e-08 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5) | 1.248e-11 | 1.2e-11 | 4.4e-04 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3) | 1.486e-10 | 1.5e-10 | 6.9e-02 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16) | 1.816e-16 | 1.8e-16 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15) | 1.467e-15 | 1.5e-15 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13) | 2.803e-15 | 2.8e-15 | 1.4e-12 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12) | 3.829e-15 | 3.8e-15 | 5.2e-11 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11) | 3.141e-14 | 3.1e-14 | 7.8e-10 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10) | 4.255e-13 | 4.3e-13 | 8.9e-09 |
| perm(all-ones 20 x 20) = 20! | 1.000e+00 | 1.1e-13 | 1.0e-09 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error | 9.505e-14 | 9.5e-14 | 1.0e-11 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error | 7.806e-18 | 7.8e-18 | 1.0e-13 |
| GPU 5-photon distribution sums to 1 | 1.000e+00 | 1.1e-16 | 1.0e-11 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error | 4.879e-19 | 4.9e-19 | 1.0e-14 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error | 1.301e-17 | 1.3e-17 | 1.0e-14 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 6.350e-16 | 6.4e-16 | 1.0e-13 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative | 0.000e+00 | 0.0e+00 | 1.0e-12 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative | 3.968e-16 | 4.0e-16 | 1.0e-11 |

## GPU cases, portable backend: Radeon 8065S (Vulkan), double-single

29 / 29 passed.

| case | value | error | tolerance |
|---|---|---|---|
| double-single self-test: inexact TwoSum / TwoProd results on the device (of 8192) | 0.000e+00 | 0.0e+00 | 0.0e+00 |
| double-single self-test: largest relative error of sums and products, in units of 2^-48 | 2.789e+00 | 2.8e+00 | 8.0e+00 |
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference; tol x 32 for ds) | 1.559e-11 | 1.6e-11 | 3.2e-08 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 1.682e-16 | 1.7e-16 | 3.2e-10 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 3.101e-14 | 3.1e-14 | 3.2e-10 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 7.828e-14 | 7.8e-14 | 3.2e-11 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.997e-13 | 2.0e-13 | 3.2e-11 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 8.887e-14 | 8.9e-14 | 3.2e-11 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.061e-13 | 1.1e-13 | 3.2e-11 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 2.149e-13 | 2.1e-13 | 3.2e-11 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13; tol x 32 for ds) | 1.519e-14 | 1.5e-14 | 6.3e-11 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9; tol x 32 for ds) | 3.811e-13 | 3.8e-13 | 5.1e-07 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5; tol x 32 for ds) | 1.713e-11 | 1.7e-11 | 1.4e-02 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3; tol x 32 for ds) | 1.880e-10 | 1.9e-10 | 2.2e+00 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16; tol x 32 for ds) | 1.172e-14 | 1.2e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15; tol x 32 for ds) | 2.880e-14 | 2.9e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13; tol x 32 for ds) | 2.152e-13 | 2.2e-13 | 4.4e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12; tol x 32 for ds) | 1.179e-14 | 1.2e-14 | 1.7e-09 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11; tol x 32 for ds) | 1.436e-13 | 1.4e-13 | 2.5e-08 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10; tol x 32 for ds) | 1.623e-13 | 1.6e-13 | 2.9e-07 |
| perm(all-ones 20 x 20) = 20! (tol x 32 for ds) | 1.000e+00 | 1.4e-12 | 3.2e-08 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error (tol x 32 for ds) | 2.603e-12 | 2.6e-12 | 3.2e-10 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error (tol x 32 for ds) | 1.613e-16 | 1.6e-16 | 3.2e-12 |
| GPU 5-photon distribution sums to 1 (tol x 32 for ds) | 1.000e+00 | 6.7e-16 | 3.2e-10 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error (tol x 32 for ds) | 1.095e-17 | 1.1e-17 | 3.2e-13 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error (tol x 32 for ds) | 9.107e-17 | 9.1e-17 | 3.2e-13 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude (tol x 32 for ds) | 1.380e-14 | 1.4e-14 | 3.2e-12 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative (tol x 32 for ds) | 1.146e-14 | 1.1e-14 | 3.2e-11 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative (tol x 32 for ds) | 9.370e-15 | 9.4e-15 | 3.2e-10 |

## GPU cases, portable backend: RTX PRO 6000 host (Vulkan), f64

27 / 27 passed.

| case | value | error | tolerance |
|---|---|---|---|
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference) | 4.041e-12 | 4.0e-12 | 1.0e-09 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference) | 1.682e-16 | 1.7e-16 | 1.0e-11 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference) | 3.472e-16 | 3.5e-16 | 1.0e-11 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference) | 2.303e-15 | 2.3e-15 | 1.0e-12 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 1.207e-14 | 1.2e-14 | 1.0e-12 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 3.770e-15 | 3.8e-15 | 1.0e-12 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference) | 6.528e-15 | 6.5e-15 | 1.0e-12 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference) | 8.246e-15 | 8.2e-15 | 1.0e-12 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13) | 3.232e-16 | 3.2e-16 | 2.0e-12 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9) | 3.578e-15 | 3.6e-15 | 1.6e-08 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5) | 1.248e-11 | 1.2e-11 | 4.4e-04 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3) | 1.486e-10 | 1.5e-10 | 6.9e-02 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16) | 1.816e-16 | 1.8e-16 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15) | 1.467e-15 | 1.5e-15 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13) | 2.803e-15 | 2.8e-15 | 1.4e-12 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12) | 3.829e-15 | 3.8e-15 | 5.2e-11 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11) | 3.141e-14 | 3.1e-14 | 7.8e-10 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10) | 4.255e-13 | 4.3e-13 | 8.9e-09 |
| perm(all-ones 20 x 20) = 20! | 1.000e+00 | 1.1e-13 | 1.0e-09 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error | 9.505e-14 | 9.5e-14 | 1.0e-11 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error | 7.806e-18 | 7.8e-18 | 1.0e-13 |
| GPU 5-photon distribution sums to 1 | 1.000e+00 | 1.1e-16 | 1.0e-11 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error | 3.795e-19 | 3.8e-19 | 1.0e-14 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error | 1.388e-17 | 1.4e-17 | 1.0e-14 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 6.256e-16 | 6.3e-16 | 1.0e-13 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative | 1.469e-16 | 1.5e-16 | 1.0e-12 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative | 9.595e-16 | 9.6e-16 | 1.0e-11 |

## GPU cases, portable backend: RTX PRO 6000 host (Vulkan), double-single

29 / 29 passed.

| case | value | error | tolerance |
|---|---|---|---|
| double-single self-test: inexact TwoSum / TwoProd results on the device (of 8192) | 0.000e+00 | 0.0e+00 | 0.0e+00 |
| double-single self-test: largest relative error of sums and products, in units of 2^-48 | 2.789e+00 | 2.8e+00 | 8.0e+00 |
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference; tol x 32 for ds) | 1.559e-11 | 1.6e-11 | 3.2e-08 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 2.692e-15 | 2.7e-15 | 3.2e-10 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 4.837e-14 | 4.8e-14 | 3.2e-10 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 7.828e-14 | 7.8e-14 | 3.2e-11 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.997e-13 | 2.0e-13 | 3.2e-11 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 8.887e-14 | 8.9e-14 | 3.2e-11 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.061e-13 | 1.1e-13 | 3.2e-11 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 2.149e-13 | 2.1e-13 | 3.2e-11 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13; tol x 32 for ds) | 1.519e-14 | 1.5e-14 | 6.3e-11 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9; tol x 32 for ds) | 3.811e-13 | 3.8e-13 | 5.1e-07 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5; tol x 32 for ds) | 1.713e-11 | 1.7e-11 | 1.4e-02 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3; tol x 32 for ds) | 1.880e-10 | 1.9e-10 | 2.2e+00 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16; tol x 32 for ds) | 1.172e-14 | 1.2e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15; tol x 32 for ds) | 2.880e-14 | 2.9e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13; tol x 32 for ds) | 2.152e-13 | 2.2e-13 | 4.4e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12; tol x 32 for ds) | 1.179e-14 | 1.2e-14 | 1.7e-09 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11; tol x 32 for ds) | 1.436e-13 | 1.4e-13 | 2.5e-08 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10; tol x 32 for ds) | 1.623e-13 | 1.6e-13 | 2.9e-07 |
| perm(all-ones 20 x 20) = 20! (tol x 32 for ds) | 1.000e+00 | 1.4e-12 | 3.2e-08 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error (tol x 32 for ds) | 2.603e-12 | 2.6e-12 | 3.2e-10 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error (tol x 32 for ds) | 1.613e-16 | 1.6e-16 | 3.2e-12 |
| GPU 5-photon distribution sums to 1 (tol x 32 for ds) | 1.000e+00 | 6.7e-16 | 3.2e-10 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error (tol x 32 for ds) | 1.095e-17 | 1.1e-17 | 3.2e-13 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error (tol x 32 for ds) | 9.107e-17 | 9.1e-17 | 3.2e-13 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude (tol x 32 for ds) | 1.380e-14 | 1.4e-14 | 3.2e-12 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative (tol x 32 for ds) | 9.698e-15 | 9.7e-15 | 3.2e-11 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative (tol x 32 for ds) | 1.305e-14 | 1.3e-14 | 3.2e-10 |

## GPU cases, portable backend: GB10 host (Vulkan), f64

27 / 27 passed.

| case | value | error | tolerance |
|---|---|---|---|
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference) | 4.041e-12 | 4.0e-12 | 1.0e-09 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference) | 1.682e-16 | 1.7e-16 | 1.0e-11 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference) | 1.736e-15 | 1.7e-15 | 1.0e-11 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference) | 2.303e-15 | 2.3e-15 | 1.0e-12 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 1.207e-14 | 1.2e-14 | 1.0e-12 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference) | 3.770e-15 | 3.8e-15 | 1.0e-12 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference) | 6.528e-15 | 6.5e-15 | 1.0e-12 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference) | 8.246e-15 | 8.2e-15 | 1.0e-12 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13) | 3.232e-16 | 3.2e-16 | 2.0e-12 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9) | 3.578e-15 | 3.6e-15 | 1.6e-08 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5) | 1.248e-11 | 1.2e-11 | 4.4e-04 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3) | 1.486e-10 | 1.5e-10 | 6.9e-02 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16) | 1.816e-16 | 1.8e-16 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15) | 1.467e-15 | 1.5e-15 | 1.0e-13 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13) | 2.803e-15 | 2.8e-15 | 1.4e-12 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12) | 3.829e-15 | 3.8e-15 | 5.2e-11 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11) | 3.141e-14 | 3.1e-14 | 7.8e-10 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10) | 4.255e-13 | 4.3e-13 | 8.9e-09 |
| perm(all-ones 20 x 20) = 20! | 1.000e+00 | 1.1e-13 | 1.0e-09 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error | 9.505e-14 | 9.5e-14 | 1.0e-11 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error | 8.674e-18 | 8.7e-18 | 1.0e-13 |
| GPU 5-photon distribution sums to 1 | 1.000e+00 | 4.4e-16 | 1.0e-11 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error | 3.795e-19 | 3.8e-19 | 1.0e-14 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error | 9.541e-18 | 9.5e-18 | 1.0e-14 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude | 6.256e-16 | 6.3e-16 | 1.0e-13 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative | 1.469e-16 | 1.5e-16 | 1.0e-12 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative | 9.595e-16 | 9.6e-16 | 1.0e-11 |

## GPU cases, portable backend: GB10 host (Vulkan), double-single

29 / 29 passed.

| case | value | error | tolerance |
|---|---|---|---|
| double-single self-test: inexact TwoSum / TwoProd results on the device (of 8192) | 0.000e+00 | 0.0e+00 | 0.0e+00 |
| double-single self-test: largest relative error of sums and products, in units of 2^-48 | 2.789e+00 | 2.8e+00 | 8.0e+00 |
| batch of 32 repeated-row permanents 8x8 (20 photons): GPU vs CPU (largest relative difference; tol x 32 for ds) | 1.559e-11 | 1.6e-11 | 3.2e-08 |
| 40 photon-number probabilities of a displaced lossy (mixed) 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 2.692e-15 | 2.7e-15 | 3.2e-10 |
| 40 photon-number probabilities of a displaced pure 8-mode state: GPU vs CPU (largest relative difference; tol x 32 for ds) | 4.270e-14 | 4.3e-14 | 3.2e-10 |
| batch of 16 hafnians 12x12: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 7.828e-14 | 7.8e-14 | 3.2e-11 |
| batch of 16 hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.997e-13 | 2.0e-13 | 3.2e-11 |
| batch of 16 loop hafnians 16x16: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 8.887e-14 | 8.9e-14 | 3.2e-11 |
| batch of 16 loop hafnians 15x15: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 1.061e-13 | 1.1e-13 | 3.2e-11 |
| batch of 16 loop hafnians 20x20: GPU sum over matchings vs CPU (largest relative difference; tol x 32 for ds) | 2.149e-13 | 2.1e-13 | 3.2e-11 |
| chunked Glynn permanent of a positive 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 2.0e-13; tol x 32 for ds) | 1.519e-14 | 1.5e-14 | 6.3e-11 |
| chunked Glynn permanent of a positive 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.6e-9; tol x 32 for ds) | 3.811e-13 | 3.8e-13 | 5.1e-07 |
| chunked Glynn permanent of a positive 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 4.4e-5; tol x 32 for ds) | 1.713e-11 | 1.7e-11 | 1.4e-02 |
| chunked Glynn permanent of a positive 28x28 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 6.9e-3; tol x 32 for ds) | 1.880e-10 | 1.9e-10 | 2.2e+00 |
| chunked Glynn permanent of a complex Gaussian 4x4 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.3e-16; tol x 32 for ds) | 1.172e-14 | 1.2e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 8x8 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 3.1e-15; tol x 32 for ds) | 2.880e-14 | 2.9e-14 | 3.2e-12 |
| chunked Glynn permanent of a complex Gaussian 12x12 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 1.4e-13; tol x 32 for ds) | 2.152e-13 | 2.2e-13 | 4.4e-11 |
| chunked Glynn permanent of a complex Gaussian 16x16 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 5.2e-12; tol x 32 for ds) | 1.179e-14 | 1.2e-14 | 1.7e-09 |
| chunked Glynn permanent of a complex Gaussian 20x20 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 7.8e-11; tol x 32 for ds) | 1.436e-13 | 1.4e-13 | 2.5e-08 |
| chunked Glynn permanent of a complex Gaussian 24x24 matrix vs CPU Glynn (relative; tol = 10x CPU Glynn-Ryser spread 8.9e-10; tol x 32 for ds) | 1.623e-13 | 1.6e-13 | 2.9e-07 |
| perm(all-ones 20 x 20) = 20! (tol x 32 for ds) | 1.000e+00 | 1.4e-12 | 3.2e-08 |
| batched permanents (1000 of 10 x 10) vs CPU, worst relative error (tol x 32 for ds) | 2.603e-12 | 2.6e-12 | 3.2e-10 |
| 5 photons in a 10-mode interferometer: GPU distribution vs CPU, worst absolute error (tol x 32 for ds) | 1.327e-16 | 1.3e-16 | 3.2e-12 |
| GPU 5-photon distribution sums to 1 (tol x 32 for ds) | 1.000e+00 | 7.8e-16 | 3.2e-10 |
| GPU SLOS, 7 photons in 12 modes: probabilities vs CPU SLOS, worst absolute error (tol x 32 for ds) | 1.095e-17 | 1.1e-17 | 3.2e-13 |
| GPU SLOS with repeated inputs [2,0,1,0,0,3,0,0] vs permanents, worst absolute error (tol x 32 for ds) | 1.353e-16 | 1.4e-16 | 3.2e-13 |
| GPU Bargmann recurrence, 6-dimensional box (3-mode density matrix) vs CPU, largest error / largest amplitude (tol x 32 for ds) | 1.380e-14 | 1.4e-14 | 3.2e-12 |
| heralded fidelity x sqrt(P), 3 modes, heralds (2, 3), lossy: GPU recurrence vs CPU, relative (tol x 32 for ds) | 9.698e-15 | 9.7e-15 | 3.2e-11 |
| its gradient w.r.t. the transfer matrix: GPU recurrence vs CPU, relative (tol x 32 for ds) | 1.305e-14 | 1.3e-14 | 3.2e-10 |

## Notes

* In double-single the device names its arithmetic (`ds`); every value is converted to f64 on the
  host before the comparison, so the errors listed are those of the GPU results as returned.
* Permanents of random complex matrices cancel heavily, so double-precision results carry a
  relative error that grows with n; the CPU's Glynn and Ryser sums are used to estimate it and
  the GPU must agree with the CPU within ten times that spread.
* The SFWM purity case compares with the ~0.92 that Helt et al. report for a single ring with
  equal linewidths; lightsim.quantum finds 0.917 at the best pulse duration of its scan.
* The PNR normalisation case sums a truncated distribution (cutoff 12), so its tolerance is
  the size of the tail.
