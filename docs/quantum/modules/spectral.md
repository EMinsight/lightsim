# The spectral engine

`lightsim_quantum::spectral`

Photon `k` enters spatial mode `s_k` with spectral density matrix `rho_k =
V_k V_k^dagger` on a frequency grid with quadrature weights; the circuit is a
transfer matrix `T(omega)` per grid point (dilated if lossy); detectors are
flat-band. With `psi_k(r, omega) = T[r, s_k](omega) phi_k(omega)` the
probability to find the photons in output modes `r_1..r_N` is

`P = 1 / prod t! sum_{sigma, tau in S_N} prod_j <psi_sigma(j)(r_j) | psi_tau(j)(r_j)>`,

the generalisation of Tichy's and Shchesnovich's formulas to
frequency-dependent circuits. Each photon appears once as a bra and once as
a ket, so for mixed spectra the products become traces over the cycles of
`sigma^-1 tau` of the small blocks `V_k^dagger A_r V_l` with `A_r(omega) =
conj(T[r, s_k]) T[r, s_l]`. Cost: `N!^2` products of `rank x rank` blocks,
which limits the engine to about six photons.

Checks: the HOM dip of Gaussian packets against its closed form, `(1 - x)/2`
for Gram overlap `x`, `perm(|U|^2)` for distinguishable photons, the
permanent engine for identical photons through a lossy circuit, and
`2RT/(R^2 + T^2)` through an asymmetric coupler.
