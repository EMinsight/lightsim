# Quantum light

`lightsim.quantum` is the part of lightsim for quantum light in photonic
integrated circuits: an open-source counterpart of Ansys Lumerical
qINTERCONNECT. It is installed with lightsim (`pip install lightsim`, or
`pip install "lightsim[quantum]"`; the two install the same package).

Circuits are built from classical scattering matrices: from lightsim's own
solvers (3-D FDTD S-parameters, ring resonances, mode overlaps), from
Touchstone or JSON files, or from ideal built-ins. Photons and Gaussian
states go through them, with lossy and frequency-dependent devices,
realistic sources and detectors, and the results are output distributions,
density matrices, probabilities of success, fidelities and process matrices.
The core is Rust (multithreaded, with CUDA kernels written in Rust and
compiled with NVIDIA's cuda-oxide, and the same kernels compiled to SPIR-V
with rust-gpu for Vulkan and Metal GPUs), with the Python package, the
`lightsim quantum` commands and a JSON format on top.

## What it does

* **Circuits**: couplers, phase shifters, waveguides with dispersion and
  loss, delays, MZIs, crossings, all-pass and add-drop rings, arbitrary
  matrices, frequency tables; mode circuits and exactly solved port netlists;
  lossy circuits dilated to unitaries with explicit loss modes; Clements
  meshes built from real couplers.
* **Photons**: permanents (Glynn and Ryser with Gray codes, threaded, repeated
  rows), all outcomes at once with SLOS, density matrices with
  qINTERCONNECT-style measurement masks, heralding and post-selection.
* **Distinguishability**: photons with pure or mixed spectra through
  frequency-dependent circuits, exact (up to six photons); HOM visibility from
  wave-packet overlap and from the circuit's dispersion.
* **Gaussian states**: squeezing, two-mode squeezing, displacement, loss,
  thermal noise; photon-number statistics by loop hafnians, threshold
  detection (torontonians), Gaussian boson sampling, homodyne and heterodyne,
  fidelities; squeezing spectra of ring squeezers.
* **Sources and detectors**: SFWM microring JSAs from the pump and the
  resonances (absolute pair numbers, purity, heralded statistics), SPDC
  waveguide JSAs, quantum-dot-like emitters; detectors with efficiency, dark
  counts, number resolution, multiplexing, dead-time and jitter corrections.
* **Gates**: post-selected CNOT, KLM nonlinear sign, type-I and type-II
  fusion, Bell measurement, GHZ growth, any heralded gate: Choi matrix,
  success, process fidelity, Pauli transfer matrix.

* **Differentiable**: every figure of merit above (Gaussian states, Fock
  amplitudes and density matrices, heralding, permanents, gate fidelities)
  with exact reverse-mode gradients with respect to the device's complex
  S-matrix and the source, squeezer and detector parameters, computed in
  Rust. `lightsim.quantum.diff.objective` turns one into an objective for
  lightsim's adjoint inverse design ([inverse design](guide/inverse-design.md)).
* **Encoded qubits**: cat and finite-energy GKP states as sums of Gaussians,
  exact binned GKP decoding, a GKP noise-to-Pauli model checked against exact
  simulation, and the 15-to-1 magic-state distillation fault model, chained
  into a differentiable factory figure of merit
  ([encodings](modules/encodings.md),
  [distillation](modules/distillation.md)).

The comparison with qINTERCONNECT and the open packages, including what is
missing, is in [features](features.md).

## Quick start

```python
import lightsim.quantum as lq

c = lq.Circuit(2).bs(0, 1, cross=0.5)
lq.distribution(c, [1, 1])                    # {(2, 0): 0.5, (0, 2): 0.5}
lq.hom(c, {"mode": 0, "shape": "gaussian", "sigma": 50e9},
          {"mode": 1, "shape": "gaussian", "sigma": 50e9, "delay": 2e-12},
          grid={"span": 1e12, "points": 241})["visibility"]
lq.gate("cnot_postselected")["success_probability"]     # 1/9
```

```bash
lightsim quantum run doc.json --stream        # JSON document in, progress and result out
```

The [quick start](guide/quickstart.md) continues from here.

## Validation

`lightsim quantum validate` (or `python -m lightsim.quantum validate`) runs
118 CPU cases against analytic results and independent computations (HOM
dips, boson-sampling probabilities, the Fourier suppression law, loss
channels, two-mode squeezed vacuum statistics, hafnian and permanent
identities, torontonians, gate success probabilities, source pair numbers in
two independent ways, emitter indistinguishability), and with `--gpu` the
GPU kernels against the CPU. Python tests cross-check The Walrus, Strawberry
Fields and Perceval, and reproduce the quantum figures of three lightsim
worked examples from their FDTD data. Measured results per device:
[validation](validation.md).

## Benchmarks

Against The Walrus, Perceval, Piquasso, MrMustard and Strawberry Fields on
the same machines (an RTX PRO 6000 host with 64 cores and a GB10), the same
cores and the same inputs. Every case where another package is faster is
named: [benchmarks](benchmarks.md).

## Where the code is

```text
crates/lightsim-quantum        Rust library (no GPU dependency)
crates/lightsim-quantum-cuda   CUDA backend (PTX from kernels/quantum-cuda/)
crates/lightsim-quantum-wgpu   portable GPU backend: Vulkan, Metal (SPIR-V from kernels/quantum-spirv/)
crates/lightsim-quantum-cli    the `lightsim quantum` commands
crates/lightsim-quantum-py     Python bindings (the `quantum` submodule of lightsim's extension module)
python/lightsim/quantum        Python package
examples/quantum               JSON documents; worked connections to lightsim's solvers, with data
benchmarks/quantum             comparison benchmarks and measured results
```
