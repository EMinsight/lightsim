# Features: lightsim.quantum, qINTERCONNECT and the open packages

lightsim.quantum simulates quantum light in photonic integrated circuits
whose classical behaviour comes from scattering matrices, the job Ansys
Lumerical qINTERCONNECT does inside INTERCONNECT. This page lists what
qINTERCONNECT offers (from Ansys's public documentation: the solver
introduction, the user guide, the getting-started article, the
application-gallery examples and the release notes from 2022 R2 to 2025 R1),
what lightsim.quantum offers, and what it does not have yet. The second table
places it among the open packages people use for the same physics.

## What qINTERCONNECT is

qINTERCONNECT is a Python module (`qinterconnect.solver.QSolver`) shipped with
Lumerical and run from INTERCONNECT's script editor or an external Python. It
takes a circuit's S-matrix from an INTERCONNECT compound element (or a numpy
array), an input state in the Fock basis, and a measurement mask, and returns
the output density matrix, the probability of success of the measurement and
the fidelity with an expected state. It needs an INTERCONNECT GUI licence (two
on Linux to run inside INTERCONNECT) and is under US export control.

## qINTERCONNECT and lightsim.quantum

| | qINTERCONNECT | lightsim.quantum |
|---|---|---|
| **Circuit description** | | |
| Circuit from classical S-parameters | ✅ INTERCONNECT compound element (`interconnect_file`, `circuit`, `input_ports`, `output_ports`) | ✅ port-level netlist solved exactly per frequency (reflections and feedback included), or components placed on numbered modes |
| Component library | ✅ INTERCONNECT elements and foundry compact-model libraries (CML) | built-ins: coupler / beam splitter (with dispersion of the splitting), phase shifter, waveguide (n_eff, n_g, loss), delay, attenuator, MZI, crossing (loss, crosstalk), all-pass and add-drop rings (geometry or resonance data), fixed matrices; ❌ no foundry CMLs |
| S-matrix from a 3-D FDTD / mode solver | ✅ through FDTD, MODE and INTERCONNECT | ✅ from lightsim (`lightsim.sparams` tables, `lightsim.resonance` ring data, mode overlaps), from JSON or Touchstone files, or a numpy matrix; works without lightsim installed |
| Custom S-matrix | ✅ (`S-matrix` parameter) | ✅ |
| Frequency-dependent circuits | ✅ multi-frequency runs (`frequency_start/stop/points`) | ✅ every component is a function of frequency; tables are interpolated |
| Lossy circuits | ✅ loss channels added (`add_loss_ports()`, or `loss_inputs/outputs/dims` by hand) | ✅ any contractive transfer matrix is dilated to a unitary with explicit loss modes (Halmos dilation); gain is refused |
| Unitary to circuit | ✅ `UnitaryCircuit` (Clements mesh written to an INTERCONNECT project) | ✅ Clements decomposition, and the mesh as a circuit of real couplers (ideal or simulated) and phase shifters |
| Parameter sweeps | ✅ grid sweeps of compound-element properties (`parameters`, `run_sweep`) | ✅ `sweep` in the JSON format: Cartesian grids over any value of the document (JSON pointers), plus frequency sweeps; a fabrication Monte Carlo is a sweep over sampled values |
| **States and sources** | | |
| Fock-state input (superpositions) | ✅ `ket_in` (polar amplitudes), `nmax`, `input_dims` | ✅ kets and density matrices; qINTERCONNECT's dictionary form is accepted in the JSON format |
| Several modes per channel (frequency bins, internal modes) | ✅ `mode_per_channel` | ✅ channels that group modes in the Fock engine; and the spectral engine (below) |
| Partially distinguishable photons, spectra | ✅ through frequency-discretised Fock states | ✅ spectral engine: each photon a pure or mixed spectral state on a frequency grid, circuit frequency-dependent, exact for N ≤ 6 photons; Gram-matrix (internal-state) form too |
| SPDC pair source | ✅ biphoton wave function from MODE (nonlinear overlap, quadratic dispersion fit) | ✅ waveguide JSA from group indices, length and pump bandwidth (pair number given, not computed from χ(2)) |
| SFWM microring source | ✅ pulsed and CW, pair generation rate, squeezing at moderate pump powers, any coupling regime | ✅ JSA from the pump pulse and the ring's resonances (loaded Q, escape efficiencies, frequencies, γ): pairs per pulse in absolute terms, Schmidt decomposition, purity, CW pair rate, squeezing spectrum below threshold |
| Heralded single photons | ✅ via the biphoton input and the measurement mask | ✅ heralded spectral state (with filters), heralding efficiency, heralded g2 and multi-pair statistics (Gaussian Schmidt-mode model, detector efficiencies and dark counts) |
| Single-photon emitters | ✅ "single photon source" (2022 R2.2) | ✅ quantum-dot-like emitter: lifetime and pure dephasing give the spectral state (indistinguishability T2/2T1), two-photon admixture gives g2 |
| Gaussian states (squeezed, coherent, thermal) | ❌ (DV solver; CV only as classical INTERCONNECT signals) | ✅ covariance matrices: squeezing, two-mode squeezing, displacement, thermal noise, lossy interferometers |
| **Measurement and detection** | | |
| Photon-number-resolving projection, trace, keep | ✅ measurement mask (n, 200, 100) | ✅ same mask (also the integer codes) per mode or per channel |
| Flat-band detection over frequency bins | ✅ (2022 R2.4) | ✅ channels over several modes; spectral engine detectors are flat-band |
| Detector efficiency, dark counts | ❌ (ideal projection; loss channels by hand) | ✅ detector POVMs: efficiency, dark counts, PNR cap, threshold, multiplexed pseudo-PNR |
| Dead time, timing jitter | ❌ | ⚠️ rate correction (paralyzable / non-paralyzable) and coincidence-window efficiency only; no time-resolved detection |
| Threshold detection of Gaussian states (torontonians) | ❌ | ✅ |
| PNR statistics of Gaussian states (hafnians) | ❌ | ✅ loop hafnians, any displacement and loss |
| Homodyne and heterodyne | ⚠️ in INTERCONNECT's classical time domain (CV-QKD example) | ✅ outcome statistics and conditional states of Gaussian states |
| **Results** | | |
| Output density matrix | ✅ `rho_final` | ✅ |
| Probability of success | ✅ | ✅ |
| Fidelity with an expected state | ✅ (`Tr sqrt(...)`) | ✅ both the squared and the root convention |
| Quantum S-matrix in the Fock basis | ✅ `qs` | ⚠️ amplitudes on demand (permanents, SLOS); not stored as a matrix |
| Full output distributions | via the density matrix | ✅ SLOS (all outcomes at once), permanents per outcome, lost photons summed |
| Gate characterisation | NLS example (fidelity, success vs parameter) | ✅ Choi matrix, success per input, process and average fidelity, Pauli transfer matrix; built-in post-selected CNOT, KLM NLS, type-I / type-II fusion, Bell measurement, GHZ growth by fusion |
| Gaussian-state fidelity, photon-number covariances | ❌ | ✅ |
| Non-Gaussian states (cat, GKP), GKP decoding, magic-state distillation | ❌ | ✅ cat, squeezed cat and finite-energy GKP states as sums of Gaussians through any Gaussian channel and homodyne measurement; exact binned GKP decoding; a GKP noise-to-Pauli model measured against exact simulation; the 15-to-1 protocol's acceptance and output error from circuit-level faults; all differentiable |
| Gradients of figures of merit (inverse design) | ❌ not documented (parameter sweeps) | ✅ exact reverse-mode gradients with respect to the device's complex S-matrix (lossy, rectangular, every frequency) and source, squeezer and detector parameters, for Gaussian states, Fock amplitudes and density matrices, heralding, permanents and gate fidelities; plugs into lightsim's adjoint inverse design ([Differentiable simulation](modules/differentiable.md)) |
| **Running it** | | |
| Interface | Python module inside Lumerical's Python | Rust library, Python package, CLI with JSON in and streamed progress, for the gamma desktop app |
| GPU | ❌ | ⚠️ permanents (single and batched) and SLOS distributions on CUDA GPUs, double precision; hafnians and torontonians are CPU only |
| Licence | commercial, GUI licence, export controlled | MIT, open source |

### Not in lightsim.quantum (yet)

* A graphical editor (the gamma desktop app is being built for this) and
  INTERCONNECT's element and foundry compact-model libraries.
* Heralded Bell-pair and GHZ generators that start from single photons
  (such as the six-photon GHZ generator); the built-ins grow GHZ states from
  Bell pairs by fusion, and any such circuit can be characterised as a custom
  gate, but none is shipped or validated yet.
* Built-in random sampling of fabrication variations (a sweep takes the
  sampled values; drawing them is the caller's job).
* Entangled two-photon spectral inputs fed directly into the spectral
  engine: a biphoton JSA enters as heralded (mixed) single photons, or as
  frequency bins used as modes in the Fock engine by hand.
* Time-domain and time-resolved simulation (dead time and jitter as rate and
  window corrections only), feed-forward dynamics, polarisation as a built-in
  degree of freedom (it is modelled with extra modes).
* SPDC pair numbers from the χ(2) overlap (the JSA shape is computed, the pair
  number is an input), self- and cross-phase modulation in ring sources and
  squeezers, thermal noise.
* Sampling algorithms (Clifford-Clifford boson sampling, GBS samplers),
  tensor-network backends, master-equation emitter dynamics. (Cat, squeezed
  cat and finite-energy GKP states are built as sums of Gaussians, with
  exact binned GKP decoding, a GKP noise model and a 15-to-1 distillation
  fault model: [Cat and GKP states](modules/encodings.md),
  [Distillation](modules/distillation.md).)
* GPU hafnians and torontonians; the spectral (distinguishability) engine is
  limited to six photons (its cost is N!²).
* The CV-QKD workflow of the qINTERCONNECT gallery (classical transmitter,
  DSP, key rates).

## The open packages

What the packages commonly used for this physics do, for orientation (a
coarse summary, not a full feature list of each):

| | lightsim.quantum | Strawberry Fields + The Walrus | Perceval | Piquasso | SOQCS | QuTiP | Bosonic Qiskit |
|---|---|---|---|---|---|---|---|
| Circuits from device S-parameters (lossy, frequency-dependent) | ✅ | ❌ (ideal gates, loss channels) | ⚠️ ideal components, loss | ❌ | ⚠️ ideal components, delays | ❌ | ❌ |
| Fock states through interferometers (permanents) | ✅ | ✅ (Fock backend, truncated) | ✅ (SLOS, naive, MPS) | ✅ | ✅ | ⚠️ (generic operators) | ⚠️ (qubit-encoded qumodes) |
| Partial distinguishability, spectra | ✅ | ❌ | ✅ (indistinguishability parameters) | ❌ | ✅ (wave packets in time and frequency) | ❌ | ❌ |
| Gaussian states, hafnians, torontonians | ✅ | ✅ (reference implementation) | ❌ | ✅ | ❌ | ⚠️ | ❌ |
| Source models | ✅ ring SFWM, SPDC, emitter | ⚠️ squeezers | ✅ brightness, g2, indistinguishability | ❌ | ✅ | ✅ (master equations) | ❌ |
| Detector models | ✅ efficiency, dark counts, threshold, PNR cap, multiplexed | ⚠️ threshold, PNR, homodyne | ✅ | ⚠️ | ✅ (incl. time resolution, dead time) | — | — |
| Heralding, post-selection, gates | ✅ | ⚠️ | ✅ (processors, feed-forward) | ⚠️ | ✅ | — | ⚠️ |
| Sampling | ❌ | ✅ | ✅ | ✅ | ✅ | — | ✅ |
| Link to an EM solver for the devices | ✅ lightsim | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Language of the core | Rust (CPU, CUDA) | Python, numba | Python, C++ | Python, C++ | C++ | Python, C | Python (Qiskit) |

For differentiable simulation the reference is MrMustard (Xanadu): Gaussian
and Fock-space objects with gradients on TensorFlow or JAX. lightsim.quantum
computes the same quantities with gradients in its Rust core, with respect
to arbitrary lossy transfer matrices rather than unitary parametrisations, and
agrees with MrMustard 0.7.3 to 1e-9 or better on states, probabilities and
gradients (`python/tests/quantum/test_crosscheck_mrmustard.py`).

The packages enter lightsim.quantum only at test time: `python/tests/quantum/test_crosscheck.py`
compares permanents, hafnians, loop hafnians, Gaussian photon-number
probabilities and boson-sampling distributions with The Walrus, Strawberry
Fields and Perceval. `benchmarks/quantum/speed.py` times every workload that
lightsim.quantum shares with The Walrus, Perceval, Piquasso, MrMustard and
Strawberry Fields, on the same cores and with the results checked equal
([benchmarks.md](benchmarks.md)).
