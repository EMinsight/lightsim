# Source physics

## Ring SFWM: coupled-mode model

Cavity modes `a_p, a_s, a_i` with amplitude decay rates `kappa_j = pi f_j /
Q_j` (loaded) and extrinsic parts `ke_j = eta_j kappa_j` (escape
efficiencies). The degenerate-pump interaction `H = hbar g (a_p^2 a_s^dag
a_i^dag + h.c.)` has `g = gamma hbar omega_p v_g^2 / L` for a ring of length
L, group velocity v_g and waveguide nonlinear parameter gamma. A pump flux
amplitude `s_in` drives `da_p/dt = -kappa_p a_p + sqrt(2 ke_p) s_in`.

* **Pulsed JSA** (first order in g): `psi(ws, wi) = -i g sqrt(4 ke_s ke_i)
  H_s(ws) H_i(wi) A2(ws + wi)` with `A2(Omega) = (1/2pi) int a_p(w) a_p(Omega -
  w) dw`. Mean pairs per pulse `int |psi|^2 dws dwi / (2 pi)^2`.
* **Time-domain check** (`pairs_time_domain`): `mu = g^2 ke_s ke_i / (k_s k_i)
  int int a_p(t)^2 a_p*(t')^2 exp(-(k_s + k_i)|t - t'|) dt dt'`, with `a_p(t)`
  integrated exactly; agrees with the JSA to 1e-4 relative in the validation
  suite.
* **CW pair rate**: `R = g^2 |a_p|^4 4 ke_s ke_i / (2 k_s k_i (k_s + k_i))`,
  `|a_p|^2 = 2 ke_p P / (hbar w_p k_p^2)`; for equal linewidths and no
  intrinsic loss `R = G^2 / kappa` with `G = g |a_p|^2`, the low-gain output
  flux of the linearised Langevin equations, whose steady state gives
  `<a_s^dag a_s> = G^2 / (2 (kappa^2 - G^2))`.
* **Threshold**: the linear equations become unstable at `G = sqrt(k_s k_i)`,
  `P_th = pi^2 / (2 gamma L eta_p F_p sqrt(F_s F_i))` with finesses `F_j =
  FSR Q_j / f_j`.
* **Squeezing**: below threshold the quadrature spectrum is `1 - eta 4 eps /
  ((1 + eps)^2 + (Omega/kappa)^2)` with `eps = G / kappa`. Because `G` is
  proportional to the intracavity pump photon number, `eps = P / P_th` for
  SFWM (for a chi(2) OPO the gain is proportional to the pump amplitude and
  `eps = sqrt(P / P_th)`). Not included: self- and cross-phase modulation
  (which detune the resonances), thermal effects, pump depletion.
* **Purity**: with equal linewidths and a Gaussian pump the best purity over
  pulse durations is 0.917 in the validation suite, in line with the ~0.92
  reported by Helt, Yang, Liscidini and Sipe (Opt. Lett. 35, 3006 (2010)).

## Multi-pair model

The Schmidt decomposition `psi = sum_k lambda_k u_k(ws) v_k(wi)` defines one
two-mode squeezer per Schmidt mode with `sinh^2 r_k = mu lambda_k^2`
(time-ordering corrections neglected). Herald and coincidence probabilities,
heralded `g2 = <n(n-1)>/<n>^2` of the signal given an idler click (a Gaussian
projection of the idler modes onto vacuum gives the no-click branch), and
the marginal `g2 = 1 + 1/K` follow from the Gaussian formalism with arm
efficiencies and dark counts.
