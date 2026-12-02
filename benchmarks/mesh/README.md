# Mesh benchmarks

Accuracy per cell of the four ways to mesh a device: a uniform mesh, the
medium-based `AutoMesh`, the geometry-aware `GeometryMesh` (faces at cell
centres by default; `geometry_node` puts lines on the faces instead) and the
adaptive driver `Simulation.run_adaptive` with its two indicators, on
held-out devices that were not used to tune the rules.

| file | what |
|---|---|
| `devices.py` | the devices and their outputs: slab mode index (2-D, exact reference), ring resonance (2-D), grating transmission (2-D, five wavelengths), patch antenna resonance (3-D), probe-fed patch with metal sheets (3-D), TM010 of a copper cylinder cavity with conformal metal (3-D, closed-form reference) |
| `accuracy.py` | runs one device over every mesh kind and setting, one JSON line per run (`results/accuracy_DEVICE.jsonl`) |
| `summarize.py` | the tables below: error against the reference, cells to reach a given error, whether the adaptive estimate bracketed the true error |
| `multiscale.py` | mesh reports of a millimetre antenna with a 5 um gap feeding electrodes on thin-film lithium niobate at 100 GHz (`results/multiscale.json`); nothing is run |
| `rf_lines.py` | radio-frequency conductors against the hand-made meshes of the RF validation cases: microstrip Z0 and eps_eff (metal sheet on a ground wall), copper cavity TE101 and Q (surface-impedance body), and the cost a skin-depth band would have (`results/rf_lines_cpu.jsonl`) |
| `rf_patch.py` | probe-fed patch antenna with metal sheets and a lumped port: S11 minimum on geometry and uniform meshes (`results/rf_patch_*.jsonl`); also the `rf_patch` device of `devices.py` |
| `face_placement.py`, `face_table.py` | where dielectric faces go (`node`, `centre`, `free`): mode index on the FDTD grid for both polarisations, and the silicon wire in a 3-D FDTD run (`results/face_placement_*.jsonl`) |
| `cfl.py` | time-step stability: exact largest stable step (`eig`) and long runs (`long`, `--cases own` for geometry meshes with sheets, ports, surface-impedance bodies and skin bands) |
| `cfl_sibc.py` | long runs of a cavity in a copper body with a surface impedance on several meshes (an instability of the surface-impedance update found by `cfl.py long`) |
| `cfl.py rules` | the opt-in time-step rules (`Simulation.time_step_rule`) against the exact largest stable step, with the permittivity of every sample (`results/cfl_rules.jsonl`); `long --rule media --cases rules` the long runs at their step |
| `grating_reference.py` | the grating's reference with a fixed-thickness absorbing layer and finer meshes (`results/grating_reference_cpu.jsonl`) |

Run from the repository root:

```text
PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/accuracy.py ring --device cpu
python3 benchmarks/mesh/summarize.py
```

Errors are relative: the largest over the outputs of each output's
deviation from the reference. References: the exact slab dispersion for the
slab; the closed form with the wall loss for the copper cylinder (TM010,
lowered by `f / (2 Q)`, `Q = a / delta`); for the others the Richardson
extrapolation of two fine geometry-mesh runs (56 and 80 cells per
wavelength for the ring and the grating; for the two patches 28 and 40, or
40 and 80, with 12 feature cells given, so that the substrate is resolved
as well). Every table says which device each run used.

## Backward compatibility

`AutoMesh`, `UniformMesh` and `ExplicitMesh` take the same code path as on
main; the geometry mesh is a separate type, and no validation case uses it.
Second round of changes (metal sheets, ports, closed bodies, the grading
bound, the check pass), against main b1e094c:

| check | device | result |
|---|---|---|
| `lightsim validate`, 83 cases, 842 values | CPU engine | 83/83 on both; all 842 values identical |
| same | one RTX PRO 6000, fused kernels | 83/83 on both; all 842 values identical |
| same | one RTX PRO 6000, split kernels (`LIGHTSIM_FUSED=0`) | 83/83 on both; all 842 values identical |
| node lists and time step of the speed benchmark spec files and of eight `AutoMesh` scenes (`compat_nodes.py`) | host code | bit-identical, same `dt` |

After the default feature cells began to grow with the cells per
wavelength (third round): 83/83, all 842 values identical again on the CPU
engine and on one RTX PRO 6000, fused and split.

(A few check labels of the validation suite carry wall times; they are
stripped before comparing. First round, against main 110aaf0: 70 cases, 764
values identical on the same three devices.)

Third round (the adaptive indicator, the opt-in time-step rules, the
perfect-conductor walls), against main 10e00c8:

| check | device | result |
|---|---|---|
| `lightsim validate`, 85 cases, 852 values | CPU engine (laptop) | 85/85 on both; all 852 values identical |
| same | one RTX PRO 6000, fused kernels | 85/85 on both; all 852 values identical |
| same | one RTX PRO 6000, split kernels | 85/85 on both; all 852 values identical |
| same | two RTX PRO 6000, fused | 85/85 on both; all 852 values identical |
| same | one GB10, fused / split | 85/85 on both; all 852 values identical, fused and split |
| `compat_nodes.py` (node lists and time step, 11 scenes) | host code | identical |

Speed, 512^3 cells of vacuum, one RTX PRO 6000, fused kernels, three runs
in rotated order: main 25.61 / 25.78 / 25.69, this round 25.43 / 25.93 /
25.61 Gcells/s. The default time step takes the code path it took before (the opt-in rules
are a separate branch of it), and no validation case uses the geometry
mesh or the adaptive loop.

## Radio-frequency conductors

`rf_lines.py` (host code for the microstrip; CPU engine of a laptop for the
cavity) against the hand-made meshes of the RF validation cases:

| case | mesh | cells | result | error |
|---|---|---|---|---|
| microstrip (eps_r 2.2, h 0.794 mm, w 2.46 mm; Z0 of the port mode against Hammerstad-Jensen 49.87 ohm) | uniform w/24, h/12 (the validation case) | 41 472 (port plane) | 49.18 ohm | -1.38 % |
| | uniform w/48, h/24 | 165 888 | 49.60 ohm | -0.54 % |
| | uniform w/96, h/48 | 663 552 | 49.80 ohm | -0.13 % |
| | geometry, 10 GHz, 3 feature cells (defaults) | 390 | 50.46 ohm | +1.19 % |
| | geometry, 6 / 12 / 24 feature cells | 648 / 1 426 / 3 410 | 50.41 / 50.22 / 50.08 ohm | +1.10 / +0.70 / +0.42 % |
| copper cavity TE101, f101 / Q against the closed forms | uniform, 12 / 24 (validation case) / 48 cells along a | 2 736 / 13 328 / 79 872 | | f -9.6e-4 / -2.9e-4 / -1.2e-4, Q +1.5e-2 / +6.7e-4 / -2.6e-4 |
| | geometry, 10 / 20 / 40 cells per wavelength at 1.2 f101 | 5 040 / 8 008 / 56 784 | | f +3.7e-4 / -8.7e-4 / -3.2e-4, Q +2.5e-3 / +1.4e-3 / +3.3e-4 |

(The cavity rows were measured again in the third round, laptop CPU: the
surface-impedance update of main changed since the second round, the
meshes did not.)

Both microstrip series converge to about +0.3 % (the box walls and the
accuracy of the closed form): against that limit the geometry mesh with 24
feature cells is within 0.13 %, on 195 times fewer cells than the finest
uniform mesh (-0.41 %). The geometry mesh puts a line on the strip's plane
(the strip, a metal sheet, goes to the nearest node plane), meshes the
substrate on the ground wall as a layer, and applies the thirds rule at the
strip edges; with lines on the edges instead it is 10 % off with 3 feature
cells and 0.7 % with 48 (first shift's integration test: no line on the
strip plane, nearest line 101 um away, Z0 42.4 ohm).

The cavity walls are broad faces of a closed body: a line on each face. With
the thirds rule on them (a temporary build) TE101 was 2.5 % low and Q 6 %
high at any resolution (the wall sat a third of a cell inside the metal).
The surface-impedance body needs no skin band (`skin`): the same cavity with
bulk copper walls (`Medium(sigma=5.8e7)`, a band of 0.33 um cells) would take
1.58 M cells, a 2.9 fs step and 2.2e13 cell-steps for 40 ns, against 8 008
cells, 1.9 ps and 1.7e8 with the surface impedance. (At 40 cells per
wavelength the default feature cells, 6, also refine the 3 mm walls, which
no field enters: 56 784 cells and a 0.95 ps step, where 3 feature cells gave
40 128 cells and 1.41 ps with f -2.2e-4, Q +1.5e-4.)

Third round: a perfect conductor that runs out to a PEC or PMC wall of the
region is no longer a feature (no field enters it or lies beyond it); it
keeps two cells across, or the cells of the wavelength rule where those are
smaller. The same cavity with perfectly conducting walls (`rf.Metal`
without a conductivity; laptop CPU): 5 040 / 8 008 / 56 784 cells and a
1.87 / 1.91 / 0.95 ps step at 10 / 20 / 40 cells per wavelength became
2 240 / 4 800 / 40 128 cells and 2.75 / 2.81 / 1.41 ps, TE101 off by
+4.4e-4 / -8.1e-4 / -2.6e-4 before and -8.4e-4 / -5.1e-4 / -1.6e-4 after.
The copper (surface-impedance) cavity keeps its feature cells: with the
default cells in its walls (a temporary build) its Q moved from +0.25 /
+0.14 / +0.03 % to +1.5 / -1.0 / -0.08 % at 10 / 20 / 40 cells per
wavelength (frequency -9.0e-4 / -5.8e-4 / -2.2e-4 instead of +3.7e-4 /
-8.7e-4 / -3.2e-4): the impedance update reads the cells on the metal side
of the face. A metal wall with fields on both sides (a hollow body in open
space, an iris) also keeps them. An earlier attempt keyed on the thickness
of the conductor's own box and so never applied to a hollow body (a block
with the cavity painted inside it); this rule works on the stretches the
rays see. The meshes of the 31 geometry scenes of these benchmarks (the
probe-fed patch at 10 to 80 cells per wavelength with default and 12
feature cells, ring, grating, slab, plain-PEC patch, copper cylinder, the
`cfl.py` scenes) are unchanged by it.

`rf_patch.py`: probe-fed patch (the geometry of the openEMS patch tutorial:
32 x 40 mm PEC patch, 60 x 60 mm substrate eps_r 3.38, 1.524 mm, ground of
the same size, 50 ohm probe at x = -6 mm), frequency of the S11 minimum, one
RTX PRO 6000 unless noted (`results/rf_patch_rtx1.jsonl`):

| mesh | cells (region) | dt | steps | f at min S11 | against 2.4606 GHz | run |
|---|---|---|---|---|---|---|
| uniform 2 mm, substrate / 2 | 1.98 M | 2.22 ps | 5 418 | 2.3544 GHz | -4.3 % | 1.1 s |
| uniform 1 mm, substrate / 4 | 15.8 M | 1.11 ps | 10 835 | 2.4098 GHz | -2.1 % | 9.9 s |
| uniform 0.5 mm, substrate / 8 | 127 M | 0.55 ps | 21 669 | 2.4348 GHz | -1.05 % | 142 s |
| geometry, 3 GHz, 20 cells per wavelength (defaults: 3 feature cells) | 0.117 M | 1.61 ps | 7 438 | 2.4444 GHz | -0.66 % | 0.5 s |
| geometry, 40 (6 feature cells) | 0.708 M | 0.81 ps | 14 803 | 2.4596 GHz | -4.0e-4 | 0.9 s |
| geometry, 80 (12 feature cells) | 5.01 M | 0.40 ps | 29 636 | 2.4605 GHz | -5.8e-5 | 10.6 s |

The uniform series converges at first order (the staircased patch edges).
The geometry series converges because its default feature cells grow with
the cells per wavelength (`max(3, round(3 spw / 20))`: 3, 6 and 12 across the
substrate): -6.6e-3, -4.0e-4, -5.8e-5. With 3 feature cells at every setting
(the rule before, `geometry_fc3` rows of `results/accuracy_rf_patch.jsonl`)
it stalled 0.2 to 0.25 % low (2.4561 and 2.4546 GHz at 40 and 80): the
fringing field under the patch edges needs the substrate resolved. The
reference 2.4606 GHz is the Richardson limit of the runs at 40 and 80 cells
per wavelength with 12 feature cells (`accuracy.py`, one RTX PRO 6000;
6, 12 and 24 feature cells at 40 give 2.45964, 2.46005 and 2.46009 GHz on
one GB10, `results/rf_patch_fc_gb10.jsonl`).

openEMS 0.37 on the same mesh lines (`rf_patch_openems.py`, the lines of the
geometry mesh extended by the absorbing layers; x86 CPU, 32 threads;
`results/rf_patch_openems_x86.jsonl`): 2.44402 GHz on the lines at 20 cells
per wavelength (lightsim 2.44436, 1.4e-4 apart) and 2.45950 GHz at 40
(lightsim 2.45964, 5.9e-5 apart); its minimum |S11| and input impedance
differ more (0.026 against 0.016 at 20; 50.8 against 49.8 ohm), its lumped
port being a different model of the probe.

The same meshes on other devices: at 20 cells per wavelength the CPU engine
(laptop) gives 2.44436120 GHz, one RTX PRO 6000, one GB10 and two RTX PRO
6000 2.44436120 GHz (the three GPU runs bit-identical), |S11| and Z_in equal
to 5 digits; at 40 the CPU and one RTX PRO 6000 agree to 3e-9. The 0.5 mm
uniform mesh (127 M cells) on two RTX PRO 6000 (`results/rf_patch_rtx2.jsonl`)
gives the one-card result to the last bit in 73.5 s instead of 142 s. The
adaptive film of the first round (`results/adapt_film_*gpu.json`, current
code, five passes) on one card and on two: the same cells in every pass,
outputs within 1.6e-7.

## Where dielectric faces go

`face_placement.py xsec` (host code, `results/face_placement_xsec.jsonl`):
the effective index of guided modes on the FDTD grid with the three
placements, for the field normal to the faces and along them. Largest error
over the structure offsets per polarisation, and the worst of the two
(**bold**), at 20 and 40 cells per wavelength (`face_table.py` prints all):

| structure | cells per wavelength | `node` | `centre` (default) | `free` |
|---|---|---|---|---|
| silicon slab, E along / normal to the faces | 20 | 7.1e-3 / 1.2e-2 (**1.2e-2**) | 2.0e-3 / 4.8e-3 (**4.8e-3**) | 7.1e-3 / 1.3e-2 (**1.3e-2**) |
| | 40 | 2.4e-3 / 3.2e-3 (**3.2e-3**) | 2.4e-4 / 9.9e-4 (**9.9e-4**) | 2.7e-3 / 3.6e-3 (**3.6e-3**) |
| silicon wire, TE0 / TM0 | 20 | 5.3e-3 / 9.6e-3 (**9.6e-3**) | 2.7e-3 / 2.8e-3 (**2.8e-3**) | 7.9e-3 / 1.1e-2 (**1.1e-2**) |
| | 40 | 1.8e-3 / 2.8e-3 (**2.8e-3**) | 2.8e-4 / 3.5e-4 (**3.5e-4**) | 2.1e-3 / 3.2e-3 (**3.2e-3**) |
| nitride wire, TE0 / TM0 | 20 | 5.1e-4 / 1.4e-3 (**1.4e-3**) | 6.9e-4 / 3.7e-4 (**6.9e-4**) | 8.2e-4 / 9.2e-4 (**9.2e-4**) |
| | 40 | 1.2e-4 / 3.6e-4 (**3.6e-4**) | 1.5e-4 / 6.5e-5 (**1.5e-4**) | 1.3e-4 / 9.3e-5 (**1.3e-4**) |

Over 10 to 40 cells per wavelength the centred faces have the smallest worst
case in 12 of 15 settings (the nitride wire at 28 and 40 and the slab at 14
are the exceptions, within a factor 2), lines on the faces in none. The file
also holds two placements tried with a temporary build and dropped: the face
a quarter of a cell from a line, the nearer line in the denser or in the
lighter medium; each is good for one polarisation only (the lighter-side
variant gives 1.4e-4 for the slab with E normal at 40, but 1.9e-3 with E
along the faces).

`face_placement.py fdtd` (one RTX PRO 6000, `results/face_placement_fdtd_rtx1.jsonl`;
the same runs on one GB10 agree to the printed digits): the silicon wire in
a 3-D FDTD run, index from the phase between two mode monitors:

| cells per wavelength | `node` TE0 / TM0 | `centre` TE0 / TM0 | `free` TE0 / TM0 |
|---|---|---|---|
| 14 | 1.3e-4 / 2.6e-2 | 1.7e-2 / 4.3e-3 | 1.7e-2 / 4.3e-3 |
| 20 | 7.6e-4 / 1.1e-2 | 7.0e-3 / 4.4e-3 | 1.4e-3 / 1.3e-2 |
| 28 | 9.5e-4 / 6.0e-3 | 2.9e-3 / 2.0e-3 | 7.8e-4 / 3.7e-3 |
| 40 | 6.8e-4 / 3.2e-3 | 1.4e-3 / 8.6e-4 | 1.0e-3 / 2.9e-3 |
| 20, cells along the guide 3x finer | 4.8e-3 / 9.7e-3 | 2.9e-3 / 3.0e-3 | 5.0e-3 / 1.1e-2 |

Lines on the faces look best for TE0 only because their negative
cross-section error cancels the positive grid dispersion of the propagation
(as the tent weighting does in `benchmarks/subpixel`); with the dispersion
mostly removed (last row) the errors are those of the cross-section, and the
centred faces win for both modes.

## Accuracy per cell

### The grating's reference (third round)

The grating's reference was suspected (its CPML has 12 layers of the edge
cell, so it gets thinner with the cells, 0.22 um at 80 cells per
wavelength). `grating_reference.py` (laptop CPU,
`results/grating_reference_cpu.jsonl`): with a fixed thickness of 1.5 um
or 3 um (43 to 241 layers) the outputs at 28 to 80 cells per wavelength are
those of the 12-layer runs to six digits, and the geometry series 28 / 40
/ 56 / 80 / 112 / 160 converges at second order (observed order 1.87 to
2.16); the Richardson limits of 56 / 80 (the reference) and of 112 / 160
agree to 3e-5. The reference is right, so the factor 2 by which the loop's
final estimate fell short is the estimator's. Its cause: the adaptive mesh
of the check is not yet in the asymptotic range. Refining the mesh of the
last adaptive pass uniformly (by 1.5 in every step size, as the check pass
does) four times over cut the error by 0.81, 0.64, 0.49 and 0.48 per step
(3.8e-3, 3.1e-3, 2.0e-3, 9.6e-4, 4.6e-4), where the check's estimate
`d / (r - 1)` assumes at least `1 / r` = 0.67 (asymptotically 0.44 for a
second-order scheme). The worst output is the longest wavelength, 1.65 um,
next to the grating's guided-mode resonance near 1.67 um, and the adaptive
meshes' error there has the opposite sign to the geometry meshes'. An
indicator summed over three frequencies of the band did not change this. A
second check pass (the observed order from three meshes) or a safety factor
on the estimate would catch it, at the cost of more runs; not done.


Third round: the adaptive loop's indicator changed (an energy norm from E
and H, stencils across two media left out, the ring-down option; the
second round's indicator saw H only, see "Why the ring stalled" below), the
ring's output became the mean of its pair of modes, and the copper cylinder
joined. Cells needed to reach a given error (region cells; interpolated
between settings for the fixed meshes, first pass at or below it for the
adaptive loop). Slab on the CPU engine of a laptop, the others on one RTX
PRO 6000; the full tables (time step, smallest cell, run time of every
run) come from `summarize.py` on `results/accuracy_*.jsonl`. The adaptive
loop starts at 10 cells per wavelength with a tolerance of 2e-4 (slab),
2e-3 (grating, patch) or 1e-4 (ring, cylinder), with `ringdown=True` for
the resonances (slab, ring, cylinder).

| device | error | uniform | `AutoMesh` | `GeometryMesh` | adaptive, restriction | adaptive, jump |
|---|---|---|---|---|---|---|
| slab mode index (E normal to the slab) | 1e-3 | 470 | 326 | **165** | 180 | 180 |
| slab mode index | 3e-4 | 557 | 508 | 491 | **228** | 232 |
| grating transmission (5 wavelengths) | 1e-2 | 1200 | 1699 | 1912 | **810** | 854 |
| grating transmission | 3e-3 | 3951 | 5212 | not reached at 40 cells per wavelength | **2 494** | 5 478 |
| ring resonance | 3e-3 | 34 120 | 22 717 | **22 005** | 24 178 | 29 756 |
| ring resonance | 1e-3 | 76 536 | 52 483 | 50 917 | **41 580** | 96 084 |
| ring resonance | 3e-4 | not reached | 108 601 | 115 972 | **58 082** | 96 084 |
| copper cylinder TM010 (conformal surface impedance, Courant 0.5) | 1e-3 | 8 914 | | 9 077 | 7 568 | **5 472** |
| copper cylinder TM010 | 3e-4 | not reached (3.3e-4 at 173 k) | | not reached (4.1e-4 at 46 k) | **9 800** | 21 024 |
| copper cylinder TM010 | 1e-4 | not reached | | not reached | **18 176** | not reached (1.5e-4 at 38 k) |
| probe-fed patch with metal sheets (`rf_patch`) | 3e-3 | not reached (1.05e-2 at 127 M) | | 233 k | **114 k** | 434 k |
| probe-fed patch with metal sheets | 1e-3 | not reached | | **442 k** | not reached (converged at 1.7e-3, 457 k) | 1.85 M |

(Uniform and `AutoMesh` meshes of the slab, grating and ring are the
earlier rounds', against the same references; the copper cylinder's uniform
meshes are 1, 0.5 and 0.25 mm, and its geometry meshes 10 to 56 cells per
wavelength.)

The estimate against the true error, pass by pass, on the two curved
scenes (one RTX PRO 6000, `results/accuracy_ring.jsonl`,
`results/accuracy_copper_cylinder.jsonl`; restriction indicator):

| ring: pass | cells | smallest cell | true error | estimate | brackets |
|---|---|---|---|---|---|
| 0 | 8 100 | 49 nm | 9.9e-3 | - | |
| 1 | 11 526 | 45 nm | 9.1e-3 | 1.9e-3 | no |
| 2 | 19 096 | 25 nm | 4.1e-3 | 7.7e-3 | yes |
| 3 | 24 178 | 25 nm | 2.2e-3 | 7.3e-3 | yes |
| 4 | 41 580 | 14 nm | 7.6e-4 | 3.9e-3 | yes |
| 5 | 58 082 | 12 nm | 6.2e-5 | 1.8e-3 | yes |
| 6 | 79 475 | 12 nm | 2.8e-4 | 6.0e-4 | yes |
| 7 | 141 642 | 6.8 nm | 5.7e-5 | 4.4e-4 | yes |
| 8 | 184 884 | 6.8 nm | 1.6e-4 | 3.3e-4 | yes |
| 9 | 233 500 | 6.8 nm | 3.7e-5 | 7.4e-4 | yes |

| copper cylinder: pass | cells | smallest cell | true error | estimate | brackets |
|---|---|---|---|---|---|
| 0 | 1 156 | 0.95 mm | 5.5e-3 | - | |
| 1 | 1 596 | 0.94 mm | 2.5e-3 | 7.9e-3 | yes |
| 2 | 2 200 | 0.94 mm | 3.4e-3 | 2.5e-3 | no |
| 3 | 2 916 | 0.87 mm | 1.5e-3 | 5.9e-3 | yes |
| 4 | 4 216 | 0.45 mm | 1.2e-3 | 6.2e-4 | no |
| 5 | 7 568 | 0.45 mm | 4.2e-4 | 1.0e-3 | yes |
| 6 | 9 800 | 0.47 mm | 2.7e-4 | 5.0e-4 | yes |
| 7 | 14 160 | 0.25 mm | 2.0e-4 | 1.5e-4 | no |
| 8 | 18 176 | 0.25 mm | 3.2e-5 | 6.0e-4 | yes |
| 9 | 23 360 | 0.25 mm | 1.7e-5 | 1.7e-4 | yes |

Both keep converging to the pass limit: the ring from 9.9e-3 to 3.7e-5
(the geometry mesh: 2.8e-4 at 122 k cells), the cylinder from 5.5e-3 to
1.7e-5 (geometry 4.1e-4 at 46 k, uniform 3.3e-4 at 173 k). Their errors are
not monotone (a resonance on a rectilinear mesh moves with where the lines
fall against a curved surface), and the change-based estimate misses a
pass now and then (8 of 9 bracket on the ring, 6 of 9 on the cylinder); the
check pass is the safeguard, and here the tolerance (1e-4) was not reached
before the pass limit, so no check ran. The jump indicator gets there too
(ring 2.3e-6 at 590 k, 5 of 9; cylinder 1.5e-4 at 38 k, 6 of 9).

The final estimate against the true error:

| device | indicator | last pass | cells | true error | estimate | brackets |
|---|---|---|---|---|---|---|
| slab | restriction | check pass | 600 | 9.5e-5 | 1.5e-4 | yes |
| slab | jump | check pass | 600 | 9.5e-5 | 1.5e-4 | yes |
| grating | restriction | check pass | 6 930 | 2.8e-3 | 1.4e-3 | no (factor 2) |
| grating | jump | check pass | 5 478 | 2.7e-3 | 1.1e-3 | no (factor 2.4) |
| ring | restriction | pass limit | 233 500 | 3.7e-5 | 7.4e-4 | yes |
| ring | jump | pass limit | 589 680 | 2.3e-6 | 6.9e-5 | yes |
| copper cylinder | restriction | pass limit | 23 360 | 1.7e-5 | 1.7e-4 | yes |
| copper cylinder | jump | pass limit | 38 352 | 1.5e-4 | 2.8e-4 | yes |
| rf_patch | restriction | check pass | 457 425 | 1.7e-3 | 1.1e-3 | no (within the tolerance, 2e-3) |
| rf_patch | jump | pass limit | 2 677 752 | 7.6e-4 | 3.2e-4 | no |

### Why the ring stalled (second round), and what changed

The second round's loop matched the geometry mesh on the ring down to 3e-3
and then stalled (1.4e-3 at 55 k cells after 7 passes). Three causes, all
measured on the ring (laptop CPU, the scripts of the session notes):

* **The indicator saw only H.** It weighed the magnetic samples by the
  square of the impedance of free space, but the engine stores `eta0 H`,
  already in volts per metre like E: H counted 1.4e5 times E.
* **The sources' near field dominated it.** Over the whole run, with E and
  H counted alike, the cells within one, two and three cells of the two
  exciting dipoles held 83, 97 and 98 % of the restriction indicator at 20
  cells per wavelength (84, 99 and 99 % at 40), and it did not shrink with
  the cells: the loop refined the slabs through the sources, and along the
  standing wave of the indicator's frequency (refinements 0.25 um apart,
  the period of that wave). In the ring-down (`ringdown=True`) the sources
  hold none of it.
* **The output took one mode of a pair.** The ring's clockwise and
  counter-clockwise modes are degenerate; a mesh without the ring's
  symmetry splits them (by 1.4e-3 on one adaptive mesh: a long record shows
  lines at -2.0e-3 and -5.7e-4 from the reference), and the device took the
  line nearest the source's frequency, one of the pair. Its output is now
  the mean of the pair.

With the energy norm the stencils across the curved interface then held
11, 26 and 61 % of the ring-down indicator at 10, 20 and 40 cells per
wavelength (the component normal to the interface jumps there; it does
not shrink): they are left out. A box around each source left out of the
indicator was tried and dropped: on the grating the box around the plane
wave's source plane stalled the loop at 2e-2 (the flux it measures depends
on how the source plane is resolved). Leaving out only the stencils where
the field jumps (keeping those across an interface normal to the axis) was
tried as well: it sent the probe-fed patch's refinement to the patch edges
on the substrate's face, halving the smallest cell, and the time step, in
every pass; dropped.

What the loop does not do better than the geometry mesh: the ring needs
fine cells all along it, and a rectilinear refinement refines whole slabs,
so it matches the geometry mesh per cell to 3e-3 and beats it below 1e-3
by refining the slabs through the ring's band and not the oxide outside;
on the probe-fed patch the energy norm leaves the substrate under the
patch coarser than the second round's indicator did, and the loop stops at
its tolerance (1.7e-3 at 457 k cells, where the second round went on to
1.3e-4 at 1.27 M).

* **Indicators**: restriction and jump are within a factor 2 of each
  other in cells, neither better everywhere. Default: restriction.

The first round's patch device (`patch`: a 35 um plain PEC box as the patch
on a PEC ground block, FR4 1.6 mm, a dipole source and a probe) is not a
usable benchmark: a conductor that thin is a staircase whose shape changes
with the cell around it, and its results scatter by 2 to 3 % from mesh to
mesh. Its first-round reference (2.613 GHz) was off for another reason too:
the ground block's face sat a third of a cell inside the metal (now a line
on the face). Second round, one RTX PRO 6000 (`results/accuracy_patch.jsonl`):
geometry meshes 2.362, 2.393, 2.407 and 2.346 GHz at 10, 14, 20 and 28 cells
per wavelength, the substrate-resolved reference 2.363 GHz, the adaptive
loop 2.405 to 2.415 GHz (and the textbook estimate of this patch,
Hammerstad's fringing length, about 2.43 GHz). Draw thin metal as metal sheets
(`rf.MetalSheet`): the `rf_patch` device converges.

## Time step and stability

`cfl.py eig` (host code): the exact largest stable step of the Yee operator
on graded meshes (largest eigenvalue of the curl-curl operator with the
primal and dual spacings the update uses) divided by the step the code
takes (0.99 of the formula):

| mesh | worst neighbour ratio | exact / code |
|---|---|---|
| uniform | 1.0 | 1.026 |
| graded 1.1 / 1.3 / 1.5 / 2.0 (fine cells together or apart) | up to 2.0 | 1.139 / 1.206 / 1.240 / 1.287 |
| a 0.05 cell between cells of 1 | 20 | 4.372 |
| thirds rule at a metal edge, graded 1.3 | 1.6 | 1.116 |

The formula is safe in every case. Third round: the opt-in rules of
`Simulation.time_step_rule` (`cfl.py rules`, host code,
`results/cfl_rules.jsonl`): `"graded"` (the exact largest eigenvalue of the
1-D second differences of the actual mesh, summed over the axes: a bound of
the vector Laplacian, which bounds the curl-curl operator) and `"media"`
(per E sample, the Gershgorin row of that Laplacian over the sample's
permittivity, at least the `"graded"` step). Each rule's step, and the exact
one (sparse eigenvalue of `M_eps^-1 C_H C_E` in a PEC box, with the
permittivity of every sample as the update uses it), over the default
formula's:

| mesh | exact | `"graded"` | `"media"` | margin (exact / `"media"`) |
|---|---|---|---|---|
| uniform, vacuum | 1.016 | 1.011 | 1.011 | 1.005 |
| graded 1.1 / 1.3 / 1.5 / 2.0, vacuum (fine cells together or apart) | 1.128 / 1.194 / 1.228 / 1.274 | 1.083 / 1.112 / 1.125 / 1.141 | the same | 1.041 / 1.074 / 1.092 / 1.117 |
| a 0.05 cell between cells of 1 | 4.328 | 4.326 | 4.326 | 1.001 |
| thirds rule at a metal edge, graded 1.3 | 1.104 | 1.103 | 1.103 | 1.001 |
| silicon block (600 x 500 x 220 nm) in oxide, geometry mesh, 10 cells per wavelength at 1.55 um | 1.556 | 1.029 | 1.460 | 1.066 |
| silicon wire and 40 nm nitride film, graded 2.0 | 1.233 | 1.032 | 1.096 | 1.124 |
| 220 nm silicon slab in air, lines on the faces | 1.088 | 1.026 | 1.026 | 1.060 |

No margin is below 1: both rules are bounds, as proven. `"media"` gains the
most where the wavelength rule made the cells small because of the medium
(the silicon block: its own cells, not the oxide's, set the default step);
the nitride film's feature cells sit in air next to it, so there the gain
is the grading's.

`cfl.py long --rule media --cases rules --steps 1000000`: these scenes and
the vacuum meshes from a broadband start at the `"media"` step (on the
vacuum meshes it is the `"graded"` one), growth as below (largest energy
over the last 10 % of the run over the largest at 5 to 15 %), next to the
same runs at the default step (`results/cfl_long_rules_*_1e6.jsonl`; the
CPU engine of an x86 host, 16 threads):

| mesh | boundary | step / default | default step, one RTX PRO 6000 | opt-in step: CPU engine | one RTX PRO 6000 | one GB10 |
|---|---|---|---|---|---|---|
| silicon block in oxide | PEC box | 1.460 | 1.002943 | 0.998959 | 0.998955 | 0.998955 |
| silicon block in oxide | CPML | 1.460 | 0.680267 | 0.688697 | 0.688684 | 0.688684 |
| silicon wire and nitride film, graded 2.0 | PEC box | 1.096 | 1.001779 | 0.996607 | 0.996598 | 0.996598 |
| silicon wire and nitride film, graded 2.0 | CPML | 1.096 | 0.987625 | 0.988721 | 0.988713 | 0.988713 |
| silicon slab in air, node faces | PEC box | 1.026 | 1.002834 | 0.999161 | 0.999163 | 0.999163 |
| silicon slab in air, node faces | CPML | 1.022 | 1.003400 | 1.004507 | 1.003965 | 1.003965 |
| graded 2.0 | PEC box | 1.141 | 1.000054 | 0.999546 | 0.999566 | 0.999566 |
| graded 2.0 | CPML | 1.005 | 1.000059 | 1.002502 | 1.002451 | 1.002451 |
| sliver 0.05 between 1 | PEC box | 4.326 | 0.997437 | 1.002460 | 1.002463 | 1.002463 |
| sliver 0.05 between 1 | CPML | 4.321 | 1.006855 | 1.008753 | 1.006467 | 1.006467 |
| thirds rule, h 0.3 graded 1.3 | PEC box | 1.103 | 1.002522 | 0.991886 | 0.991866 | 0.991866 |
| thirds rule, h 0.3 graded 1.3 | CPML | 1.101 | 1.003168 | 1.003565 | 1.003134 | 1.003134 |

No growth: the ratios at the opt-in step are those at the default step
(ripple and rounding of single precision, a few 1e-3 either way), the RTX
PRO 6000 and the GB10 agree to the last digit printed, and the CPU engine
(its own rounding) within 1e-4 in the PEC boxes and 3e-3 with CPML. At 3e6 steps (one RTX PRO 6000, `results/cfl_long_sliver_*_3e6.jsonl`)
the PEC boxes stay flat at both steps (sliver 0.99972 at the default step,
0.99927 at the opt-in step; graded 2.0 1.00045 and 0.99999), but the CPML
runs gain energy at both: the sliver 1.61 at the default step and 1.03 at
the opt-in one, the graded mesh 27.8 and 37.9 (its two steps differ by
0.5 %). That growth is the absorbing layer's, after 1e6 steps, whatever the
step: on the graded mesh at the default step the energy is flat to 1e6
steps and then grows exponentially (1.18, 1.65, 8.6 and 27.8 times its
early value at 1.5, 2, 2.4 and 3e6 steps), and the CPML's `alpha` term does
not remove it (`alpha_max = 0.05`: 21.8 at 3e6 steps). Its cause is not
identified here (the dipole pulses leave static charges in the box; the
absorbing layer is shared code); reported, not changed. Found and fixed
since (`benchmarks/cpml/`): with alpha = 0 the layer has no restoring force
for a static field, and the rounding of its auxiliary state drives the
field; `alpha_max = 0.05` S/m is 5e-7 eps0/dt at this step, too small. Every
CPML now has a shift with its corner at 1 % of the lowest frequency of the
sources: graded 2.0 1.00000, sliver 0.99998 at 3e6 steps on the same card.

The geometry meshes with their own boundaries (`cfl.py long --cases own
--rule media`, one RTX PRO 6000, `results/cfl_long_own_media_rtx1_1e6.jsonl`),
1e6 steps at the `"media"` step: microstrip (metal sheet, PEC and PMC
walls, periodic axis; step 1.097 times the default) 1.002287, probe-fed
patch (two metal sheets, an excited lumped port, CPML; 1.054) 0.991815,
gold electrodes on lithium niobate (skin bands, CPML; 1.061) 0.718932, the
wire, film and strip scene graded 2.0 (1.096) 0.999951. The cavity in a
copper body has a surface impedance, so the rule gives way to the default
step there: 0.638103, decaying (in the second round it grew after 7e5
steps; the radio-frequency work has since held the faces behind the
impedance).

`cfl.py long`: runs from a broadband
start (two dipole pulses reaching the top of the grid's band, plus
single-precision rounding) at the step the code picks; growth = largest
energy over the last 10 % of the run over the largest after the sources
(5 to 15 %):

| mesh | boundary | steps | CPU engine | one GB10 card |
|---|---|---|---|---|
| graded 2.0 | PEC box | 1e5 | 0.99979 | 0.99979 |
| graded 2.0 | CPML | 1e5 | 1.0066 | 1.0066 |
| 0.05 sliver between cells of 1 | PEC / CPML | 1e5 | 1.00029 / 0.99904 | 1.00029 / 0.99903 |
| thirds rule | PEC / CPML | 1e5 | 0.98849 / 0.99376 | 0.98849 / 0.99376 |
| geometry mesh with a wire, a 40 nm film and a PEC strip | PEC / CPML | 1e5 | 0.99802 / 0.99331 | 0.99801 / 0.99331 |
| graded 2.0 | PEC / CPML | 1e6 | | 1.000054 / 1.000059 |

No growth: the ratios are the ripple of the energy (electric and magnetic
fields are half a step apart), unchanged from 1e5 to 1e6 steps.

Second round: `cfl.py long --cases own`, geometry meshes with their own
boundaries (`results/cfl_long_own_*.jsonl`), growth as above:

| mesh | what it holds | steps | CPU engine (laptop) | one RTX PRO 6000 | one GB10 |
|---|---|---|---|---|---|
| microstrip, 20 GHz | metal sheet, PEC and PMC walls, periodic axis | 1e5 | 1.004237 | 1.004237 | 1.004237 |
| probe-fed patch, 3 GHz | two metal sheets, an excited 50 ohm lumped port, CPML | 1e5 | 0.871208 | 0.871206 | 0.871206 |
| cavity in a copper body, 10 GHz | surface-impedance walls, lines on its faces | 1e5 | 0.222782 | 0.222780 | 0.222780 |
| gold electrodes on lithium niobate, 100 GHz | skin bands, 0.11 um cells, CPML | 1e5 | 0.483550 | 0.483552 | 0.483552 |
| wire, film and PEC strip, graded 2.0 | strict grading, thirds rule, CPML | 1e5 | 0.992490 | 0.992501 | 0.992501 |
| the same three: strip scene / microstrip / patch | | 1e6 | | | 0.999893 / 1.004419 / 0.990655 |

(Below 1: the lossy and absorbing cases decay; the microstrip's 1.004 is the
ripple of a closed, lossless box.)

One case grew, and it is not the mesh: the cavity in a copper body with a
surface impedance (`rf.Metal` with a conductivity, fitted over 5 to 15 GHz)
gains energy after about 7e5 steps from the broadband start
(`cfl_sibc.py`, one GB10, `results/cfl_sibc_gb10.jsonl`; energy at the end
over the energy at mid-run):

| mesh | cells next to the walls | dt | steps | end / mid-run |
|---|---|---|---|---|
| uniform, 24 cells along a, walls two cells thick (the validation case) | 0.95 to 1.02 mm | 1.884 ps | 2e6 | 1.000 |
| geometry mesh, 10 GHz | 1 mm in the walls, about 1 mm inside | 1.907 ps | 1e6 | 1.57 |
| explicit, 1 mm everywhere, walls three cells thick | 1 mm | 1.903 ps | 1e6 | 37 |
| explicit, 1 mm in the walls, 1.5 mm inside | | 1.907 ps | 1e6 | 1.38 |
| explicit, 1.5 mm in the walls, 1 mm inside | | 1.913 ps | 1e6 | 116 |
| geometry mesh, the walls a perfect conductor | | 1.907 ps | 1e6 | 1.03 |
| geometry mesh, Courant fraction 0.7 | | 1.348 ps | 1e6 | 1.000 |
| explicit 1 mm everywhere, Courant fraction 0.7 | | 1.35 ps | 1e6 | stopped by the engine's divergence check at step 942 200 |

The same meshes with perfectly conducting walls are stable, and a uniform
1 mm mesh grows as well: the growth comes from the surface-impedance update
(it depends on the time step and the cells around the impedance faces), not
from the grading or the line placement. Reported to the radio-frequency
work; the RF stability runs (`benchmarks/rf/stability.py`) stop at 1e5 steps,
before it shows.

## Multiscale case

`multiscale.py`: bowtie antenna 1.2 mm long, 5 um feed gap, coplanar
electrodes (10 um signal, 5 um gaps, 0.8 um thick) on 600 nm lithium niobate,
4.7 um oxide and silicon, meshed for 100 GHz.

| mesh | cells with absorbing layers | smallest cell (rule) | dt | steps per 10 ps period | memory |
|---|---|---|---|---|---|
| `AutoMesh` | 1.38 M | 20 um | 40 fs | 250 | 0.08 GB (does not see the gaps) |
| `GeometryMesh`, PEC metal | 3.14 M | 0.17 um (next to the film's 0.2 um cells, grading) | 0.55 fs | 18 080 | 0.18 GB |
| `GeometryMesh`, gold sigma 4.1e7 S/m (skin bands) | 9.58 M | 0.11 um (thirds rule at the electrode bottom) | 0.23 fs | 43 600 | 0.52 GB |
| coarse antenna only, guard 20 um (hierarchical route) | 1.41 M | 20 um | 39 fs | 257 | 0.09 GB |

(Second round: the strict grading bound changed these meshes a little; the
first round had 3.14 M / 0.60 fs and 11.27 M / 0.23 fs. The throughput below
was measured on the first round's meshes; the time of a 100 ps run scales
with cells times steps.)

Measured throughput (2000 steps) and the time of a 100 ps run (10 periods):

| device | PEC metal | gold, skin bands |
|---|---|---|
| one RTX PRO 6000 | 18.5 Gcells/s, 28 s | 19.8 Gcells/s, 4.1 min |
| two RTX PRO 6000 | 42.0 Gcells/s, 12 s | |
| one GB10 | 2.5 Gcells/s, 3.6 min | 2.8 Gcells/s, 30 min |

(The GB10 shared its GPU with another process of 10 to 19 GB during these
runs: its figures are lower bounds.) Both fit easily: 0.2 to 0.6 GB against
96 GB on an RTX PRO 6000 and the free part of a GB10's 128 GB. The
hierarchical route (coarse antenna, electrostatic electrodes) needs about
150 times fewer cell-steps than the direct graded run.
