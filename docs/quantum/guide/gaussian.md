# Gaussian states

Conventions are those of The Walrus and Strawberry Fields: `hbar = 2`, vacuum
covariance = identity, quadratures `x = a + a^dag`, `p = -i (a - a^dag)`,
ordering `(x_1..x_M, p_1..p_M)`.

Operations: `squeeze` (`S(z) = exp((z* a^2 - z a^dag^2)/2)`, `phi = 0`
squeezes x), `two_mode_squeeze`, `displace`, `thermal`, `loss`, and
`circuit` (any contractive transfer matrix, from the circuit at the task
frequency, with an optional thermal environment).

Statistics and measurements:

* mean photon numbers and their covariance (closed form with displacement);
* photon-number probabilities, `p(n) = exp(-1/2 beta^T Q^-1 beta^*) / sqrt(det Q)
  lhaf(A_n) / n!` with `A = X (1 - Q^-1)^*` and the diagonal set to
  `gamma = beta^* - A beta` (loop hafnians, [../modules/hafnian.md](../modules/hafnian.md));
  for a pure state `A` is block-diagonal and the loop hafnian is the product
  of two half-size ones (2^(N/2) terms instead of 2^N for N photons);
* threshold detection: every click pattern from the `2^M` vacuum
  probabilities of marginals by Moebius inversion (the torontonian of the
  all-click pattern is checked against this in the validation suite); dark
  counts as `(1 - p_dark)` factors, efficiency as loss before detection;
* homodyne (any angle) and heterodyne: outcome statistics and the
  conditional state of the other modes;
* fidelity between Gaussian states (Banchi, Braunstein, Pirandola 2015).

## Ring squeezers

`squeezing_spectrum(eps, eta, Omega/kappa)` is the below-threshold OPO
quadrature spectrum (Collett and Gardiner 1984); `RingSqueezer` takes the
pump, signal and idler resonances (loaded Q, escape efficiencies), the free
spectral range, the ring length and the nonlinear parameter, and gives the
threshold power `P_th = pi^2 / (2 gamma L eta_p F_p sqrt(F_s F_i))` and the
spectrum at a pump power. For a chi(3) ring the parametric gain grows with
the intracavity pump power, so `eps = P / P_th` (for chi(2), `sqrt(P/P_th)`);
see [../modules/sources.md](../modules/sources.md).
