# Electro-optics: from the RF field to the optical response

After this page you can compute, natively in Rust, the whole electro-optic
chain of a Pockels device: the RF field per volt in the crystal, the change
of the optical permittivity tensor it causes (every tensor component), the
optical response (effective-index change, V_pi L, Mach-Zehnder transmission
against voltage, ring tuning, the small-signal bandwidth of a travelling-wave
modulator) and the gradients of these figures with respect to the electrode
and waveguide geometry. Each step is a stated level of theory, validated in
`lightsim validate` and in `benchmarks/electro_optic/`.

## The chain and its levels of theory

| Step | What is computed | Level of theory | Valid when |
|---|---|---|---|
| A. RF field | E_RF(r) per volt in the crystal | quasi-static: 2-D P2 finite elements on the cross-section (`fem-2d`) or 3-D finite volumes on the FDTD grid lines (`grid-3d`); or an external field per volt on a rectilinear grid, e.g. a full-wave solver's E(r, f) per port volt (`fields`, complex) | the structure is small against the RF wavelength in the media (micrometres against millimetres: true to a few hundred GHz for thin-film devices); a travelling-wave electrode's field is its quasi-TEM field |
| A'. Line | C, C0, Z0, n_m, R(f), G(f), gamma(f) | quasi-TEM from 2-D statics; conductor loss by Wheeler's incremental-inductance rule; dielectric and substrate loss from the field | quasi-TEM (no substrate or higher-order modes); skin depth small against the metal thickness (else the DC resistance is used) |
| B. Pockels coupling | Delta(eps^-1)_ij = r_ijk E_k, eps' = (eps^-1 + Delta)^-1 | linear electro-optic effect with the full third-rank tensor (Voigt notation, crystal classes 3m, 4mm, -43m, any orientation by rotating the third-rank tensor) | linear Pockels regime; clamped (RF) or unclamped coefficients as cited |
| C. Optical response | Delta beta = (omega eps0 / 4P) int E* . Delta eps . E dA with the full tensor | first-order perturbation of the full-vectorial FEM mode (Nedelec / P1), cross-checked against full re-solves with the exact perturbed tensor | abs(Delta n) small against the index contrast; lossless or weakly lossy modes |
| C'. Travelling wave | m(f) = (1/L) int V(z) exp(i omega n_g z / c) dz | small-signal transmission-line model: velocity mismatch, RF loss, source and load mismatch | quasi-TEM line; optical group index constant over the band |
| D. Gradients | d(dn_eff/dV)/dp, d(loss)/dp | adjoint of the electrostatic solve plus the mixed derivative of the discrete optical eigenvalue (left and right eigenvectors) | shape parameters that move straight lines of the cross-section |

Notes:

* **Off-diagonal terms.** The perturbed tensor keeps every component. The
  transverse-longitudinal terms (xz, yz) of Delta eps contribute nothing at
  first order for a lossless mode (its E_z is in quadrature with E_t) and are
  kept in the overlap integral; the in-plane term (xy) contributes at first
  order and the finite-element mode solver carries it in a re-solve (the
  finite-difference mode solver of `lightsim.modes` takes the complete
  tensor). Where the earlier diagonal-only treatment fails: light along the
  optic axis in a transverse field (the r22 modulator) is a purely
  off-diagonal perturbation, which the diagonal-only treatment does not see
  at all; in an x-cut micro-MZI it underestimates dn_eff/dV by 2 %, in a
  z-cut ring by 5 % (tables below).
* **Field transfer between meshes.** The RF field reaches the optical
  quadrature points by exact evaluation of the P2 potential's gradient in the
  containing triangle of the RF mesh (FEM to FEM); a 3-D grid field is
  interpolated trilinearly, each component on its own Yee lattice (E_x at
  (i+1/2, j, k), ...); external fields trilinearly per component; a 2-D
  cross-section is extruded along z with E_z = 0.
* **3-D statics.** The potential lives on the FDTD grid nodes and the field
  on the cell edges, i.e. at the FDTD's Yee E positions, so Delta eps lands on
  the optical grid without interpolation. Each cell has a diagonal static
  tensor in the grid frame (crystal cuts with the optic axis along a grid
  axis; rotated crystals use the 2-D route, which takes the full in-plane
  tensor). The solve is iterative, not time-stepped, so no Courant (CFL)
  limit applies: it stops at a relative residual ||r|| / ||b|| <= tol
  (Jacobi-preconditioned conjugate gradients). Staircased metal edges make
  it converge at first order in the cell size; Richardson extrapolation of
  two grids agrees with the converged 2-D P2 solution to 3e-4.

## Where it runs

| Part | Device |
|---|---|
| 2-D finite elements (RF statics, optical modes, line analysis, gradients) | CPU: sparse direct solves of 10^4 to 10^6 unknowns, seconds |
| 3-D grid statics | CPU (reference) or GPU (`rf.grid.device = "cuda:0"`; CUDA kernels in `kernels/cuda/src/bin/eo_statics.rs`, matrix free, same relative residual), from the command line and from Python |
| RF full-wave runs (antenna, ports, plane wave, field per volt or per incident V/m) | CPU and GPU FDTD engines (see [Antennas and RF circuits](rf-antennas.md)) |
| FDTD with the perturbed tensor | CPU and GPU engines: the perturbed tensor enters as a tensor-grid medium (`lightsim.electro_optic.tensor_medium`) through the engines' per-cell tensor update |

3-D statics of the micro-MZI below with 60 um long electrodes on a grid of
14.0 million nodes (25 nm in the gaps), to ||r|| / ||b|| = 1e-8 (3535
iterations on every device; the potentials agree to 1e-14; V_pi L 1.577 V cm
against 1.584 V cm from the 2-D route):

| Device | Solve time | Notes |
|---|---|---|
| CPU, NVIDIA GB10 (20 Arm cores) | 66.9 s | |
| GPU, NVIDIA GB10 | 35.3 s | about 230 GB/s, near the memory bandwidth it shares with the CPU; another process held 18 GB of the GPU's memory |
| GPU, NVIDIA RTX PRO 6000 Blackwell Max-Q (one card, both held) | 5.2 s | 12.9 times the GB10 CPU; only desktop processes on the cards |

The Python package built with `--features cuda` runs the same GPU solve:
`lightsim.electro_optic.run(spec)` with `rf.grid.device = "cuda:0"` gives
V_pi L = 1.577180927582672 V cm after 3535 iterations, the same digits as
the command line, on an RTX PRO 6000 (5.2 s) and on a GB10 (37.0 s)
(`results/grid3d_python_vs_cli.json`). The GPU test
`crates/lightsim-eo/tests/grid3d_gpu.rs` (built with `--features cuda`,
skipped without a GPU) checks the layered-plate closed form and finite
electrodes against the CPU solve (272 259 nodes: 1258 iterations on both,
potentials within 1e-8 V).

## Native code and interfaces

* Rust crate `crates/lightsim-eo` (depends on `lightsim-fem` and
  `lightsim-core`): `tensor` (3x3 algebra, crystal cuts and rotations),
  `pockels` (tensors, crystals, index ellipsoid), `section` (shapes,
  materials, meshes), `statics` (2-D), `grid3d` (3-D, CPU and GPU), `optics`
  (modes, overlap, re-solve, group index), `tline` (quasi-TEM line,
  travelling-wave response, conformal-mapping references), `gradient`
  (adjoint), `devices` (parametric thin-film modulator), `pipeline` (JSON),
  `validation`. A separate crate keeps `lightsim-fem` a 2-D FEM crate
  without FDTD dependencies, while the coupling needs both the FEM and the
  FDTD grid; the command line gets one dependency.
* Command line: `lightsim electro-optic SPEC.json [--out RESULTS.json]`.
* Python (thin layer): `lightsim.electro_optic` with `run(spec)`,
  `tfln(**params)`, `crystal`, `cut`, `perturbed_eps`,
  `plane_wave_indices`, `tfln_gradient`, `tensor_medium`, `validate`.

### The JSON spec

```json
{
  "wavelength": 1.55e-6,
  "device": {"tfln": {"film": 700e-9, "slab": 300e-9, "width_top": 900e-9, "sidewall": 70,
                      "box_thickness": 2e-6, "cladding": 1e-6, "gap": 3.5e-6, "signal_width": 10e-6,
                      "ground_width": 20e-6, "metal_thickness": 0.3e-6, "two_arms": true}},
  "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0, "ground2": 0.0}},
  "waveguides": [
    {"name": "arm1", "window": [-8.75e-6, -1.2e-6, -5.75e-6, 1.9e-6], "polarization": "te",
     "mesh_size": 0.1e-6, "refine": [[["rib1"], 25e-9]]},
    {"name": "arm2", "window": [5.75e-6, -1.2e-6, 8.75e-6, 1.9e-6], "polarization": "te",
     "mesh_size": 0.1e-6, "refine": [[["rib2"], 25e-9]]}],
  "checks": {"diagonal_only": true, "resolve_voltage": 10.0},
  "line": {"signal": "signal", "grounds": ["ground1", "ground2"], "wheeler_delta": 10e-9},
  "modulator": {"arms": ["arm1", "arm2"], "length": 2e-3, "lengths": [5e-3, 1e-2],
                "z_source": 50, "z_load": 50, "f_max": 200e9},
  "ring": {"waveguide": "arm1", "coverage": 1.0}
}
```

Instead of `"device"` a spec may give `"section"`: shapes (`rect`,
`trapezoid` with a sidewall angle, or `polygon`; the lowest `priority`
wins), materials (library names `SiO2`, `Si`, `air`, `Au`, `LiNbO3`,
`LiTaO3`; or `{"crystal": ..., "orientation": "x-cut" | {"axes": ["z", "x",
"y"], "rotate": [["z", 30]]}, "index": [n_o, n_e], "eps_static": ...,
"pockels": 6 x 3}`, `{"conductor": true, "conductivity": ...}`, `{"index":
[n, k], "eps_static": ..., "tan_delta": ..., "conductivity": ...}`) and mesh
sizes. `rf.route = "grid-3d"` takes `rf.grid` (`h_fine`, `h_coarse`, the
`fine` box, `z` lines, `solids` with z ranges, `z_sample`, `tol`,
`device`; the output gives the capacitance of the 3-D electrodes);
`rf.route = "fields"` takes `rf.fields` (a file name or `{"x", "y", "z",
"Ex", "Ey", "Ez", "Ex_im", ...}`; a component may carry its own lattice,
`"Ex_x"`, `"Ex_y"`, `"Ex_z"`, e.g. the Yee positions of an FDTD field, so
that nothing is averaged across a material face). `modulator.n_m` and
`modulator.z0` replace the computed microwave index and impedance (the
losses stay). A waveguide with `"z_range": [z0, z1]` (3-D fields: `grid-3d`
or `fields`) also gets `integral`: `int dn_eff dz` over that range (the
overlap of `int E dz`, exact for the trilinear field), the phase
`k0 int dn_eff dz` and the effective length, i.e. the phase of a finite
electrode per volt (or per unit of whatever the field is normalised to).
`"export_field": {"x": [..], "y": [..], "z": 0}` returns the RF field per
volt on those points, e.g. to build a perturbed permittivity grid. The
`tfln` device also takes `pockels` (a 6 x 3 tensor in place of the
library's), `metal_conductivity` (S/m, e.g. silver electrodes),
`crystal_tan_delta` and `substrate_conductivity` (S/m) for the line's
losses. The output has one entry per step with its level of theory.
Example specs: `benchmarks/electro_optic/specs/`.

### Crystal data

| Crystal | Coefficients (pm/V) | Static permittivity | Indices | Source |
|---|---|---|---|---|
| LiNbO3 (3m) | r13 9.6, r22 6.8, r33 30.9, r51 32.6 (clamped) | 44, 44, 27.9 | Sellmeier, n_o and n_e, 0.4 to 5 um | Zhu et al., Adv. Opt. Photon. 13, 242 (2021), Table 1; Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997) |
| LiTaO3 (3m) | r13 6.84, r33 27.1 at 1558 nm (unclamped); r22 and r51 are not in that source (zero) | 41.1, 41.1, 43 | Bond's measured n_o and n_e, 0.45 to 4.0 um, interpolated (cubic, 4 points): 2.1189 and 2.1227 at 1550 nm | Casson et al., J. Opt. Soc. Am. B 21, 1948 (2004); 41.1 normal to the optic axis at 11.4 GHz and 295 K, loss tangent 6.5e-4: Jacob et al., IEEE Trans. Microw. Theory Tech. 52, 536 (2004); 43 along it: C. Wang et al., Nature 629, 784 (2024); W. L. Bond, J. Appl. Phys. 36, 1674 (1965) |

C. Wang et al. (2024) quote r33 = 30.5 pm/V for thin-film LiTaO3; the
modulator below uses it through the `pockels` field. With an explicit
`index` the library indices are replaced, as for LiNbO3.

Other crystals: give the Voigt tensor (`"pockels"`), or build it with
`Pockels::class_4mm` (BaTiO3, PZT) or `Pockels::class_43m` (GaAs, InP).

## Validation

`lightsim validate` runs these cases after the FDTD cases (the FDTD one on
`--device`). All six pass on the CPU (Apple M1 Pro), on a GB10 GPU and on an
RTX PRO 6000; the FDTD case also on two RTX PRO 6000s (split along x), with
the same digits everywhere (`benchmarks/electro_optic/results/`):

| Case | Reference | Result | Tolerance |
|---|---|---|---|
| eo_bulk_crystal | index ellipsoid in closed form for x-, y- and z-cut LiNbO3 in 20 V/um; the r22 modulator (light along the optic axis); a rotated crystal in an oblique field against an independent crystal-frame route | 0 to 2e-16; the diagonal-only treatment captures 0 % of the r22 splitting and is more than 10 % off for the rotated crystal | 1e-12 |
| eo_perturbation_resolve | full re-solves of the FEM mode with the exact perturbed tensor at +-20 V and 40 V | symmetric re-solve vs first order 4.8e-7; residual ratio r(2V)/r(V) = 3.996 (second order: 4) | 1e-5; 5 % |
| eo_statics_2d_vs_3d | converged 2-D P2 statics on the extruded structure | gap field 2.9e-4, capacitance 7.2e-4, dn_eff/dV 7.5e-4 (Richardson of 40 and 20 nm grids); observed error ratio 1.95 (first order: 2); an 80 um electrode's mid-plane field vs the extruded one 6e-6 | 2e-3; 1e-4 |
| eo_coplanar_line | conformal mapping (CPW with finite grounds on a semi-infinite substrate), Owyang-Wu conductor loss, the sinc of a matched lossless line | n_m 2.0e-3, Z0 3.6e-3 (20 nm thick metal), Wheeler vs Owyang-Wu 6.5 % at t/w = 0.1, sinc 1.6e-10 | 5e-3, 1e-2, 0.1, 1e-9 |
| eo_gradients | central finite differences of the re-solved chain (statics, mode, overlap) | gap 7e-8, rib width 2.5e-6, slab 7.9e-6; metal-loss gradient 5.8e-7 | 3e-5; 1e-5 |
| eo_fdtd_tensor | index ellipsoid of the r22 modulator in the FDTD engine (tensor grid with off-diagonal terms) | n_slow 1.0e-3, n_fast 9.0e-4, splitting 3.0e-3; tensor grid vs a constant off-diagonal medium 3e-6; the same digits on the CPU, a GB10 and one or two RTX PRO 6000s | 2e-3, 3e-2, 1e-5 |

## Published devices

`benchmarks/electro_optic/published_devices.py` uses the materials and
dimensions the papers report; dimensions a paper does not give are listed as
assumptions and varied. 2-D finite-element chain on the CPU
(`results/published_devices.json`).

**Micro-MZI**, C. Wang, M. Zhang, B. Stern, M. Lipson, M. Loncar, Opt.
Express 26, 1547 (2018): x-cut, top width 900 nm, rib height 400 nm, slab
300 nm, 3.5 um electrode gap, push-pull, 2 mm. Assumed: 2 um buried oxide,
1 um oxide cladding, 70 deg sidewalls, 0.3 um thick electrodes 10 and 20 um
wide.

| | Paper (measured) | lightsim (first-order perturbation of FEM modes) |
|---|---|---|
| V_pi L, push-pull | 1.8 V cm | 1.58 V cm (1.54 to 1.71 over the assumptions); diagonal-only 1.62 |
| V_pi, 2 mm | 9 V | 7.9 V |
| electrode capacitance, 2 mm | about 0.2 pF | 0.29 to 0.34 pF (electrode widths not given) |
| RC-limited bandwidth, 50 ohm | 15 GHz | 9 to 11 GHz from that capacitance |

**z-cut ring**, I. Krasnokutska, J.-L. J. Tambasco, A. Peruzzo, Sci. Rep. 9,
11086 (2019): 500 nm film on 2 um oxide, rib top 650 nm, bottom 840 nm,
height 350 nm, 3 um cladding, top electrode 3 um above the waveguide, ground
plane below, R = 70 um, TM. Assumed: the electrode covers the whole ring
(4 to 30 um wide); the ground plane lies under the buried oxide.

| | Paper | lightsim |
|---|---|---|
| tuning | 3 pm/V (measured) | 2.63 to 2.83 pm/V; diagonal-only 2.46 to 2.70 |
| TM group index | 2.33 (their mode solver) | 2.28 |

**Travelling-wave MZM**, C. Wang et al., Nature 562, 101 (2018): x-cut,
600 nm film, 300 nm slab, 800 nm top width, 1.1 um gold, 800 nm oxide
cladding, 4.7 um buried oxide on silicon, 50 ohm source and load. Not given:
electrode gap and signal width (varied), sidewall (70 deg assumed).

| | Paper | lightsim (gap 5 um, signal 15 to 30 um) |
|---|---|---|
| V_pi L | 2.2 V cm (5 mm), 2.3 V cm (10 mm), 2.8 V cm (20 mm) | 2.14 V cm (gap 5 um); 1.91 at 4.5 um, 2.38 at 5.5 um |
| microwave index, impedance | about 2.2 (matched to the optics), near 50 ohm | n_m 2.00 to 2.04, Z0 40 to 47 ohm; optical group index 2.26 |
| RF loss | not given | 0.76 dB/cm/sqrt(GHz) at 50 GHz |
| 3-dB bandwidth | 100 GHz (5 mm), 80 GHz (10 mm), > 45 GHz (20 mm) | 72 to 80 GHz (5 mm), 30 to 36 GHz (10 mm), 11 to 15 GHz (20 mm) |

The bandwidths differ because, with the paper's unstated electrode
dimensions, our lines are not velocity matched (n_m - n_g = 0.23 to 0.26);
the paper's design reached n_m = n_g with dimensions it does not report.
With the paper's stated design instead (n_m = n_g, Z0 = 50 ohm, our computed
losses for gap 5 um and signal 20 um) the small-signal model gives 315 GHz
(5 mm), 82 GHz (10 mm) and 22 GHz (20 mm): the 10 mm device agrees, the
5 mm measurement was limited by its 67 GHz probes (a lower bound, as the
paper says), and at 20 mm our line loss (0.76 dB/cm/sqrt(GHz)) is higher
than the device's. V_pi L, which hardly depends on the electrode
dimensions, agrees to 3 to 7 %.

**Travelling-wave LiTaO3 modulator**, C. Wang, D. Fang, J. Zhang et al.,
"Ultrabroadband thin-film lithium tantalate modulator for high-speed
communications", arXiv:2407.16324 (2024), open access, the cross-section
complete but for the ground width and the sidewall: x-cut LiTaO3, 600 nm
film etched halfway, waveguide width 1.2 um with 2.4 um to each electrode
(6 um gap), 19 um signal electrode, 800 nm silver (1.55e-6 ohm cm), 1.4 um
oxide cladding, 4.7 um buried oxide, 525 um high-resistivity silicon, 6 mm
push-pull, 50 ohm source and load. Material as that group states it
(r33 = 30.5 pm/V, Nature 629, 784 (2024)), the rest from the library.
Assumed and varied: sidewall 70 degrees (60 to 80), the 1.2 um taken at the
rib base (or the top), grounds 100 um (50 to 150), silicon 0.1 S/m (0 to
1). `benchmarks/electro_optic/lt_modulator.py`, 2-D finite elements on the
CPU, 6 to 30 s per variant (`results/lt_modulator.json`):

| | Paper | lightsim |
|---|---|---|
| V_pi L, push-pull | 2.8 V cm (measured) | 2.86 V cm (2.83 to 2.86); 3.22 with the library's r33 = 27.1 pm/V |
| V_pi, 6 mm | 4.8 V | 4.77 V |
| microwave index | 2.22 at 50 GHz (measured) | 2.17 (quasi-TEM) |
| optical group index | 2.25 (their simulation) | 2.25 |
| RF loss, silver | 0.58 dB/cm/sqrt(GHz) (measured) | 0.63 (0.63 to 0.70 with the silicon's conductivity) |
| RF loss, gold | 0.77 dB/cm/sqrt(GHz) (measured) | 0.75 |
| impedance | S11 below -18 dB to 110 GHz (39 to 64 ohm) | 44.9 ohm |
| EO response at 110 GHz | about -3 dB (the end of the measured band) | -2.4 dB (3-dB bandwidth 155 GHz; 131 GHz with gold) |

With a complete cross-section the quasi-TEM line and the small-signal model
reproduce the measured line (index within 2.4 %, loss within 9 %) and the
response to within about 0.6 dB at 110 GHz; V_pi L agrees to 2 %.

## FDTD check of the perturbation

`benchmarks/electro_optic/fdtd_perturbation.py` runs the FDTD engine on a
rib whose permittivity is the exact perturbed tensor
`(eps^-1 + r . E)^-1` with all its components (the electrode field has a
vertical component, so r51 puts an xy term into the x-cut tensor), and
compares the change of the effective index with the first-order
perturbation of the finite-element mode, the finite-element re-solve and the
finite-difference mode solver re-solved with the complete 3 x 3 tensor.
Cross-section: the antenna sensor's below (x-cut LiNbO3, 600 nm film,
300 nm slab, 800 nm top width, 70 degree sidewalls, 4.7 um oxide,
electrodes 5 um apart), electrode field from the 2-D statics at +-50 V
(dn_eff about 8.5e-4, so that the FDTD phase is far above its round-off).
The FDTD launches the mode and reads the phase between two planes 16 um
apart; the odd part `(n(+V) - n(-V)) / 2` is the linear response, the even
part the second-order one.

| Method | dn_eff at 50 V (odd part) | vs first order | diagonal-only share lost | even part / first order |
|---|---|---|---|---|
| First-order perturbation (FEM mode, full tensor) | -8.510e-4 | | 3.13 % | |
| FEM re-solve with the exact tensor (in-plane terms) | -8.510e-4 | +1.3e-5 | | 0.09 % |
| FD mode solver, complete tensor, 20 nm (CPU) | -8.528e-4 | +0.21 % | 2.96 % | 0.09 % |
| FDTD, tensor grid, 40 nm (RTX PRO 6000) | -8.588e-4 | +0.92 % | 3.04 % | 0.71 % |
| FDTD, 25 nm | -8.607e-4 | +1.14 % | 2.87 % | 0.88 % |
| FDTD, 15 nm | -8.566e-4 | +0.67 % | 3.00 % | 0.62 % |

The three solvers agree on the linear response to about 1 %, and on the
share of the off-diagonal terms (3 %, the difference between the full and
the diagonal-only runs of each solver). The FDTD's tensor-grid medium is
staircased (no sub-pixel smoothing), so its values move by a few tenths of
a percent from grid to grid rather than converging smoothly. FDTD runs:
11.6, 40.4 and 167 million cells, 3600 to 9600 steps (dt = 7.6e-17 to
2.9e-17 s, Courant 0.99), 5.5, 26 and 173 s per run on one RTX PRO 6000
(`results/fdtd_perturbation.json`). The CPU engine (Apple M1 Pro) gives the
same effective indices as the GPU in all five 40 nm runs (every printed
digit), in about 690 s per run.

## Antenna-coupled field sensor, end to end

`benchmarks/electro_optic/antenna_sensor.py` is the whole chain for an
electric-field sensor: a bowtie antenna (two 0.35 mm arms, 60 degree flare,
20 um apices) on a 1.6 x 1.6 mm chip feeds two electrodes (10 um wide,
0.5 um thick, 5 um apart) on either side of a rib waveguide; a plane wave
from above (60 to 140 GHz, E along the antenna) produces a voltage across
the gap, its field enters the rib's permittivity through the full Pockels
tensor, and the light picks up a phase. The waveguide stack is that of
C. Wang et al., Nature 562, 101 (2018) (x-cut LiNbO3, 600 nm film, 300 nm
slab, 800 nm top width, 4.7 um oxide, 500 um silicon); the antenna, the
electrodes (perfect conductors at RF), the chip and the absence of a
cladding are our design. Two routes, both on the GPU where they solve 3-D
problems:

* **Hierarchical**: (1) the antenna alone on a coarse grid (cells of 1 um
  and more; arms as sheets, the slab averaged into the first cell),
  transmitting through a lumped port between the apices (input impedance
  Z_a) and receiving the plane wave with the port as a 50 ohm load
  (`rf.open_circuit_voltage`: V_oc = V - Z_a I, phasors `exp(-i w t)`, so
  Z = R - i X); (2) the electrodes as a load, from the 3-D grid statics on
  the GPU (capacitance C_e and the field per volt along the waveguide);
  (3) V_gap = V_oc Z_L / (Z_a + Z_L) with Z_L = i / (w C_e); (4) the
  Pockels overlap of the field per volt with the optical mode, integrated
  along the waveguide (`waveguides[].z_range`), times V_gap.
* **Direct**: one full-wave run with the antenna, the electrodes and the
  rib resolved (cells down to 0.1 um, 1 um along z at the electrode ends),
  its field per incident V/m in the rib (`rf.route = "fields"` on the Yee
  lattices of the FDTD, integrated along the waveguide), then the same
  overlap.

Phase per incident field at 100 GHz and run costs (one RTX PRO 6000; the
2-D finite elements on the CPU):

| Electrode length | Direct phase | Hierarchical phase | V_gap, hierarchical vs direct, 60-100 GHz | Direct run | Hierarchical, per electrode |
|---|---|---|---|---|---|
| 20 um | 1.47e-6 rad per V/m | 1.35e-6 | -0.1 to +2.5 % | 5.3 M cells, 2.15 M steps, 625 s | 3-D statics 2.9 M nodes, 0.6 s solve |
| 100 um | 6.18e-6 rad per V/m | 6.30e-6 | +1.8 to +9 % | 6.7 M cells, 2.14 M steps, 809 s | 3.6 M nodes, 0.8 s |
| 400 um | 1.81e-5 rad per V/m | 1.65e-5 | +2.5 to +14 % | 7.1 M cells, 2.96 M steps, 1130 s | 6.1 M nodes, 1.8 s |

The metals are perfect conductors throughout (`rf.MetalSheet` for the arms
of the coarse runs, `rf.Metal` bodies without conductivity in the direct
runs); no surface-impedance metal is used. The grids of the recorded runs
are in `results/antenna_sensor_meshes.json`: `--meshes` reruns a scene on
exactly that grid (the geometry mesh of later versions places lines on
metal sheets and ports and builds slightly different grids).

The antenna runs are shared by every electrode: 1.64 M cells, dt = 3.5e-15 s
(2860 steps per 100 GHz period), 254 000 and 286 000 steps, 18 s and 26 s.
The direct runs step at dt = 2.3e-16 s (43 000 steps per period), 15 times
more steps on 3 to 4 times more cells. On a ring of 70 um radius whose
circumference carries the 100 um electrode, the resonance moves by
2.3e-3 pm per V/m at 100 GHz. Over the band the sensitivity follows the
chip's resonances (the 500 um silicon handle of a 1.6 mm chip is a
dielectric resonator at these frequencies): 2.4e-6 to 1.0e-5 rad per V/m
for the 100 um electrode.

Where the routes agree and where the hierarchical one fails:

* **The gap voltage.** For electrodes short against the RF wavelength
  (20 and 100 um: at most 0.02 and 0.09 of the microwave wavelength on the
  electrode line at 140 GHz, n_m = 2.0) the circuit model's V_gap agrees with the direct run to 0.1 to
  2.5 % away from the chip's resonances and to 9 % next to them (Z_a and
  V_oc change quickly there; the spectra are converged to a few percent,
  see `results/antenna_sensor.json`). The RF phase of V_gap differs by 4 to
  14 degrees (the coarse run's feed is a 25 um port between the apices).
* **The field per gap volt in the rib.** The direct run's field per volt
  is 9.9 % (0.1 um cells) and 6.8 % (50 nm cells) above the 3-D statics,
  the same at every frequency, so this is the direct run's discretisation
  of the rib and the electrode edges converging towards the statics, not a
  failure of the quasi-static field in a 5 um gap (1.6 % of the wavelength
  in LiNbO3 at 140 GHz). The 50 nm direct run took 8.0 M cells and
  3.45 M steps (1393 s).
* **Long electrodes.** At 400 um the voltage varies along the electrodes
  (they are 0.16 to 0.37 of the line's wavelength from 60 to 140 GHz): the field per centre
  gap volt drifts from -10 % at 60 GHz to -37 % at 140 GHz against the
  direct run, and an open-stub line model for the electrodes does not fix
  it, because the bowtie arms sit beside the electrodes and change the line.
  Electrodes longer than about a tenth of the microwave wavelength need the
  direct route or a travelling-wave model of the whole feed.

## Gradients and design

`lightsim.electro_optic.tfln_gradient` returns dn_eff/dV and the modal metal
loss of a one-gap phase shifter with their gradients with respect to the
electrode gap, the rib width and the slab thickness, for about two
evaluations whatever the number of parameters (1.9 s against 1.0 s for one
evaluation with 18 000 optical unknowns).
`benchmarks/electro_optic/optimise_modulator.py` minimises V_pi L of an
x-cut rib between a signal and a ground electrode (600 nm film, rib height
300 nm, 70 deg sidewalls, 0.5 um gold) under an electrode-absorption limit
of 0.1 dB/cm, over the gap, the rib top width and the slab thickness, by
gradient projection on the logarithm of the absorption (every iterate
meshed anew, 2-D finite elements on the CPU, 36 evaluations with gradients in 139 s): from gap 4 um,
width 1 um, slab 300 nm (V_pi L 3.58 V cm, 0.04 dB/cm) to gap 3.98 um,
width 1.02 um, slab 374 nm (V_pi L 3.27 V cm, 0.100 dB/cm), on the
absorption limit.

**The antenna-coupled sensor's sensitivity.**
`benchmarks/electro_optic/optimise_sensor.py` maximises the phase per
incident V/m of the sensor below at 80 GHz over the electrode gap g and
length L_e, through the hierarchical chain: the antenna's V_oc and Z_a from
its GPU runs, dn_eff/dV(g) and its gradient from the adjoint, C'(g) from the
2-D statics (derivative by central differences), the end corrections of
the 3-D GPU statics (6.9 um of field length, 0.66 fF), and
V_gap = V_oc / (1 - i w C_e Z_a). A smaller gap raises dn_eff/dV and C', a
longer electrode raises the phase and C_e and so lowers V_gap.
Constraints: the electrodes' optical absorption at most 0.1 dB/cm, and L_e
at most a tenth of the electrode line's microwave wavelength (187 um at
80 GHz), where the lumped model held against the direct runs. Projected
gradient ascent, 2-D finite elements on the CPU, 10 evaluations with
gradients in 51 s: from g = 5 um, L_e = 100 um (8.69e-6 rad per V/m) to
g = 3.84 um, L_e = 187 um (1.73e-5 rad per V/m, twice as sensitive), with
both constraints active; V_gap falls from 1.18 to 0.97 mV per V/m while
dn_eff/dV rises from 1.70e-5 to 2.28e-5 per volt
(`results/optimise_sensor.json`). The direct full-wave run of the optimised
electrodes (6.7 M cells, 2.15 M steps, 791 s on one RTX PRO 6000) confirms
it: 1.89e-5 rad per V/m at 80 GHz against 9.10e-6 for the starting design
(2.07 times; the hierarchical chain, with the 3-D statics of the new
electrodes, says 1.74e-5 and 2.00 times), and V_gap within 1.2 % of the
circuit model. The design holds at 80 GHz; over 60 to 140 GHz the
sensitivity follows the chip's resonances (6.8e-6 to 2.4e-5).

## Multiscale routes and the time step

A direct full-wave run from a millimetre antenna down to micrometre
electrodes steps at the time step of its smallest cell (Courant limit,
`dt = 0.99 / (c sqrt(1/dx^2 + 1/dy^2 + 1/dz^2))`), so the number of steps
per RF period grows like the RF wavelength over the smallest cell. From that
formula (cubic smallest cell h; not a timing):

| Smallest cell | dt | Steps per period, 10 GHz | Steps per period, 100 GHz |
|---|---|---|---|
| 25 nm (electrode gap and rib resolved) | 4.8e-17 s | 2.1 million | 210 000 |
| 100 nm | 1.9e-16 s | 525 000 | 52 500 |
| 1 um | 1.9e-15 s | 52 500 | 5 250 |
| 10 um (antenna features only) | 1.9e-14 s | 5 250 | 525 |
 The hierarchical route (a coarse full-wave antenna run whose received
voltage and impedance drive the electrostatic electrode model above) avoids
the small cells and stays valid while the gap and the electrodes are small
against the RF wavelength in the media: a 5 um gap in LiNbO3 (RF index about
5.5) is 1 % of that wavelength at 100 GHz, while a lumped electrode of length
L_e needs L_e well below lambda_RF / n_eff (beyond it, use the
travelling-wave line model or the full-wave field per volt). The full-wave route takes the RF field per port
volt (or per incident V/m) through `rf.route = "fields"`; the antenna-coupled
sensor above measures both routes and where the hierarchical one stops
holding.
