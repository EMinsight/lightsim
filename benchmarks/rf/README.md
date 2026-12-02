# RF and antenna benchmarks

Scripts behind the numbers of [the RF guide](../../docs/guide/rf-antennas.md).
Each runs on the CPU or a GPU (`--device`); every result row records its
device and backend. Result files are in `results/`.

| Script | What it measures |
|---|---|
| `convergence.py STUDY` | the RF validation cases at several cell sizes, with the observed order of the error |
| `stability.py` | long runs (100 000 steps) of lumped ports and copper walls |
| `sibc_long.py STEPS MESH` | 2 000 000-step runs of a cavity in a copper body (surface impedance) |
| `conformal.py stability\|accuracy\|agree` | conformal metal: long runs, errors against cell size, GPU against CPU |
| `conformal_speed.py` | cost of conformal metal on the GPU |
| `compare_openems_sphere.py --cells N` | the PEC sphere in openEMS (an external program, run only when installed) |
| `compare_nec2.py --nec2c PATH` | the half-wave dipole against NEC2 (an external program, run only when given) |
| `perf_antenna.py` | antenna-scale run time (24 million cells) |
| `patch_antenna.py MESH...` | the microstrip-fed patch of Sheen et al. against its measurement (`--dump` writes the mesh lines for openEMS) |
| `microstrip_line.py MESH...` | Z0 and eps_eff of a microstrip measured in the FDTD run (V and I on three planes) |
| `cpw_line.py MESH...` | Z0 and microwave index of the lithium tantalate modulator's coplanar line: FDTD, `rf.tem_mode` and the electro-optic pipeline (`--static`) |
| `line_loss.py coax\|microstrip\|fdtd\|plates\|square` | conductor and dielectric loss of `rf.tem_mode` against closed forms, Wheeler's incremental inductance and lossy FDTD runs |
| `conformal_loss.py coax\|cavity\|long\|agree` | conductor loss of curved metal (staircase and conformal surface impedance) against closed forms, long runs, GPU against CPU |
| `copper_cavity_q.py M` | Q of the copper cavity at refinement M (energy monitor, three decay estimators) |
| `compare_openems_patch.py`, `compare_openems_microstrip.py`, `compare_openems_cpw.py` | the same three in openEMS, on lightsim's mesh lines |

## Convergence (GB10 GPU, fused kernels; coax and microstrip: the port-mode solver on the CPU)

| Study | h | Value | Reference | Error |
|---|---|---|---|---|
| waveguide TE10, beta at 10 GHz | 1.905 / 0.953 / 0.476 mm | 158.53 / 158.30 / 158.24 rad/m | 158.24 rad/m | 1.9e-3 / 3.7e-4 / 1.5e-6 (order 2 or more) |
| cavity TE101 (CPU) | 1.905 / 0.953 / 0.476 mm | 8.23654 / 8.24206 / 8.24338 GHz | 8.24388 GHz | -8.9e-4 / -2.2e-4 / -6e-5 (order 2) |
| copper cavity Q, TE101 (laptop CPU; the H inside the metal held, see below) | 0.953 / 0.476 / 0.318 mm | 7703.0 / 7709.3 / 7710.0 | 7707 (Pozar) | -0.054 / +0.028 / +0.037 % (to +0.034 %, the fitted R_s) |
| PEC sphere, scattering cross section, worst of ka 1.15-2.31 | 5 / 10 / 20 cells per radius | | Mie | 2.9 / 3.2 / 1.6 % |
| PEC sphere, backscattering, worst single frequency | 5 / 10 / 20 cells per radius | | Mie | 36 / 32 / 17 % |
| PEC sphere, backscattering summed over the band | 5 / 10 / 20 cells per radius | | Mie | 2.9 / 0.8 / -0.1 % |
| coax Z0 (a = 1 mm, b = 2.3 mm) | 4 / 8 / 16 / 32 cells per radius | 61.46 / 52.95 / 52.02 / 50.86 ohm | 49.94 ohm | 23 / 6.0 / 4.2 / 1.8 % (order 1.2) |
| microstrip Z0 (eps_r 2.2, h 0.794 mm, w 2.46 mm) | 3 / 6 / 12 / 24 cells per height | 46.70 / 48.35 / 49.18 / 49.60 ohm | 49.83 ohm (Hammerstad-Jensen) | -6.3 / -3.0 / -1.3 / -0.5 % (order 1.2) |
| microstrip eps_eff | 3 / 6 / 12 / 24 cells per height | 1.904 / 1.897 / 1.894 / 1.892 | 1.882 | 1.2 / 0.8 / 0.6 / 0.5 % |

Curved metal is staircased (the edge rule of the guide), which makes the
coaxial line and the sphere converge at first order with an irregular
constant; the backscattering of the sphere swings with ka, so a radius error
of a few per cent of a cell moves it strongly at single frequencies. A
conformal (Dey-Mittra) update would remove most of this; it is not
implemented (it needs edge lengths and face areas inside the curl of both
engines). The microstrip's eps_eff levels off at +0.5 %: Hammerstad-Jensen's
quoted accuracy is 0.2 % and the solve's box (PMC walls 6 strip widths and
12 heights away) adds to it.

## Half-wave dipole against NEC2 and the method of moments (lightsim on the GB10 GPU)

Wire of one line of metal edges (equivalent radius 0.1967 h from a static
solve on the grid), length 0.15 m, 10 mm gap, 50-ohm lumped port. NEC2: nec2c
1.3.3, the same length and radius, 61 segments, delta-gap source on the
centre segment (31 segments within 0.1 %). R at resonance is in ohms.

| h | radius | NEC2 resonance, R | lightsim resonance, R | difference | lightsim run |
|---|---|---|---|---|---|
| 5 mm | 0.984 mm | 0.9292 GHz, 72.5 | 0.9052 GHz, 71.8 | -2.6 %, -1.0 % | 0.9 s |
| 2.5 mm | 0.492 mm | 0.9411 GHz, 72.0 | 0.9284 GHz, 71.8 | -1.4 %, -0.3 % | 7.0 s |
| 1.25 mm | 0.246 mm | 0.9503 GHz, 71.9 | 0.9433 GHz, 71.9 | -0.7 %, -0.1 % | 81.1 s |

The resonance converges at first order: the FDTD wire is electrically about
one cell longer than its metal edges (the field at the tip nodes), which
halves with the step. lightsim's Hallen solution (reduced kernel, segments
twice the radius) gives 0.9364 GHz and 73.0 ohm at h = 5 mm, 0.8 % and 0.7 %
above NEC2.

## The same dipole in openEMS (`compare_openems.py`)

openEMS v0.37.0 (GPLv3; CSXCAD LGPLv3), an external program built for this
comparison, on the same uniform mesh with a zero-thickness metal line, a
50-ohm lumped port and 8-cell PML (end criterion 1e-5). Engineering
convention; R in ohms.

| h | openEMS resonance, R | lightsim resonance, R | difference |
|---|---|---|---|
| 5 mm | 0.90515 GHz, 71.64 | 0.9052 GHz, 71.76 | 0.006 %, 0.17 % |
| 2.5 mm | 0.92843 GHz, 71.72 | 0.9284 GHz, 71.81 | 0.004 %, 0.13 % |
| 1.25 mm | 0.94330 GHz, 71.85 | 0.9433 GHz, 71.86 | 0.002 %, 0.02 % |

Two FDTD codes on the same grid agree to 0.01 % in the resonance; both
differ from NEC2 by the same first-order mesh error of the wire.

Wall time at this matched accuracy, h = 1.25 mm:

| Code and device | Cells | Steps | Wall time | Gcells/s |
|---|---|---|---|---|
| openEMS, Threadripper 9980X (64 cores), 64 threads, compressed SSE multithreaded engine | 18.6 M (PML inside) | 5 115 (stopped at 1e-5 of the energy) | 140.9 s | 0.68 |
| lightsim, one RTX PRO 6000 Blackwell | 24.0 M (PML outside) | 10 491 (fixed 25 ns) | 10.9 s | 23.0 |
| lightsim, two RTX PRO 6000 Blackwell | 24.0 M | 10 491 | 6.1 s | 41.0 |

lightsim ran twice as many steps over 1.3 times as many cells (no early stop);
per cell update it is 34 times faster on one card and 61 times on two. The
openEMS run started at a load average of 5.5 from other processes on the
128-thread host (rising to 22 with its 64 threads).

## Long runs (100 000 steps, `stability.py`)

Lumped ports of 0.1, 1, 50 and 1000 ohm driving a short dipole, a short
circuit and an open gap, and a 50-ohm port inside a closed copper cavity
(surface impedance on every wall, no absorbing boundary). All 13 runs pass on
the RTX PRO 6000 Blackwell and on the GB10 (fused kernels): the energy decays
to the rounding floor in the open runs (1e-8 to 1e-4 of its peak) and through
the wall loss in the cavity (1.4e-2 of its peak after 100 000 steps); none
grows over the second half of its run. The port conductance is updated
semi-implicitly and the surface impedance with the trapezoidal rule, so
neither lowers the time step.

## Run time of an antenna (`perf_antenna.py`)

The dipole at h = 1.25 mm: 23 975 424 cells, dt = 2.383 ps (0.99 of the
Courant limit of the 1.25 mm cell; 420 steps per period at 1 GHz), 10 491
steps for 25 ns of ring-down, with the port and a far-field box.

| Device | Wall time (two runs) | Gcells/s | Other GPU processes during the run |
|---|---|---|---|
| one RTX PRO 6000 Blackwell (Max-Q) | 10.94 s, 11.01 s | 23.0 | two desktop graphics processes (0.7 GB, 0.1 GB) |
| two RTX PRO 6000 Blackwell (Max-Q) | 6.13 s, 6.14 s | 41.0 | the same |
| GB10 | 82.8 s, 80.5 s | 3.1 | another process holding 15 GB of GPU memory |

## A wrong implementation fails

Deliberately broken variants (environment variable `LIGHTSIM_RF_BREAK`, see
`crates/lightsim-core/src/rf/mod.rs`), CPU. Only a build with the cargo
feature `break-switches` reads the variable (`cargo build --release -p
lightsim-cli --features break-switches`, or `maturin develop --release
--features break-switches` for the Python scripts here); any other build
ignores it:

| Variant | Cases that fail |
|---|---|
| `half_step` (port current without the half-step phase of H) | `rf_dipole` (radiated / accepted power off by 3.7 % in the band) |
| `port_resistance` (port conductance doubled) | `rf_dipole` (incident wave a against the source voltage) |
| `open_faces` (metal bodies with half-open ownership) | `rf_pec_sphere_rcs`, `rf_copper_cavity_q`, `rf_coax_line`, `rf_dipole` |
| `surface_resistance` (four times the conductivity) | `rf_copper_cavity_q`, `rf_cylinder_cavity_q` (both Q doubled) |
| `sibc_shunt` (the H inside a surface-impedance body left free) | none: 0.07 % on the copper cavity at 1 mm cells, under its 5 % tolerance (the plate line above shows the effect) |
| `tem_high_faces` (port-mode samples on the domain's high faces as vacuum) | none (rf_microstrip moves by 1e-7) |
| `sibc_corner` (a corner or staircase-step sample's current spread over its two faces) | `rf_cylinder_cavity_q` (staircased Q 24.5 % high) |
| `conformal_sin` (conformal surface impedance without the 1 / sin(theta) of a cut face) | `rf_cylinder_cavity_q` (conformal Q 19.5 % high) |

## Surface impedance in long runs (`sibc_long.py`, RTX PRO 6000 and laptop CPU)

A cavity in a copper body gained energy after about 700 000 steps: the
single-precision coefficients of each ladder pole, 1 + l and -l, were rounded
independently, which moved the root at 1 of the slowest pole (1 - l = 2.3e-3
at 1 mm cells) to 1 + 2.6e-5. The pole factors now lie on a grid of 2^-23
(both coefficients exact). Energy over the last fifth of the run against the
middle (1 = flat):

| Mesh, Courant | Steps | Before | After | With the H inside the metal held (RTX PRO 6000) |
|---|---|---|---|---|
| 1 mm cells, 0.99 (GPU fused) | 1 000 000 / 2 000 000 | 53 | 0.9999 | 0.99986 |
| 1 mm cells, 0.99 (GPU split) | 2 000 000 | | 0.9999 | 0.99985 |
| 1 mm cells, 0.99 (CPU) | 1 000 000 / 2 000 000 | 55 | 0.9998 | (cargo test rf_stability, 1 200 000 steps: passes) |
| 1 mm cells, 0.7 (GPU) | 2 000 000 | stopped by the engine at step 942 200 (mesh line, GB10) | 0.994 | 0.9943 (fused) |
| validation mesh, 0.99 (GPU) | 2 000 000 | | 0.9996 | 0.99966 (fused) |
| geometry mesh, 0.99 (GPU) | 2 000 000 | 1.6 at 1 000 000 (mesh line) | 0.9991 | 1.0000 (fused) |

## Surface impedance: the metal's interior (copper cavity Q; plates above)

The H samples inside a body with a surface impedance are held at zero (the
guide). The copper cavity of `rf_copper_cavity_q` (Q of TE101 against
Pozar's formula) at refinements of its mesh, cells a/24m, b/10m, d/30m, with
them held and free (`LIGHTSIM_RF_BREAK=sibc_shunt`). Two estimators of the
decay rate over the last 60 % of the run: the case's (ln U sampled every 20 m
steps; U ripples by 3 % at 2 f, as E and H are sampled at different times,
which leaves +-0.1 % depending on the sampling: every 1 / 7 / 20 / 23 steps
gives 0.99876 / 0.99929 / 0.99946 / 1.00069 at m = 1), and a ripple-free one
(U every m steps, averaged over 40 ripple periods):

| m (cells along a) | held, case estimator (laptop CPU) | free, case estimator | held, ripple-free (RTX PRO 6000 fused / split) | free, ripple-free (fused) | 2 r (the shunt) |
|---|---|---|---|---|---|
| 1 (24) | 0.99946 | 1.00019 | 0.999889 / 0.999890 | 1.000622 | 0.073 % |
| 2 (48) | 1.00028 | 1.00175 | 1.000292 / 1.000293 | 1.001759 | 0.146 % |
| 3 (72) | 1.00037 | 1.00257 | 1.000367 / 1.000368 | 1.002567 | 0.22 % |
| 4 (96) | | | 1.000393 / 1.000394 | 1.003327 | 0.29 % |
| 5 (120) | | | 1.000407 / 1.000407 | | 0.37 % |

Held, the ripple-free Q converges at second order (the differences fall by
5.4, 2.9 and 1.9 from m = 1 to 5, the ratios of 1 / m^2): Richardson
extrapolation of m = 4 and 5 gives **Q / Pozar = 1.00043** (1.000426 from
m = 3 and 4). Free, it moves away linearly with m, by the shunt. The
discrete surface-impedance row has R_s 3.4e-4 low at f101 at m = 1 (its fit
over the pulse's band, `rf::impedance::row_impedance`; the fit is redone for
each time step), which accounts for most of the 4.3e-4. At m = 1 the held
value is further from 1 than the free one because the shunt's +0.07 %
cancelled part of the mesh's own second-order error there.

The GPU energy monitor sums its box on the device (a ring of samples reduced
in double precision in the order of the host's sum, `energy_sum` in the
step kernels' PTX), so these refinements fit in memory: before, it recorded the
six components of the box at every sample, and m = 3 and 4 needed more
memory than the card has (m = 4: 23 881 samples of 2.8 M values, 263 GB).
The energies are those of the recording to the bit (the copper cavity at
m = 1 and 2, two monitors, fused and split, RTX PRO 6000 and GB10), m = 2
runs in 1.5 s instead of 6.8 s (fused) and m = 4 in 24 s.
(`benchmarks/rf/copper_cavity_q.py`.)

## Conformal metal (`conformal.py`, `conformal_speed.py`; RTX PRO 6000)

Errors against cell size, staircase / conformal at Courant 0.99 / conformal at
0.5 (twice the steps), in the guide's table: cylinder cavity TM010 and TE111,
circular waveguide cutoffs TE11 and TM01, PEC sphere (Mie). Observed orders at
Courant 0.5: cavity 1.45 (TM010) and 1.72 (TE111), waveguide 1.23 and 1.40,
sphere total 2.5 and backscattering 1.7; staircase 0.75 to 1.1.
Coaxial line Z0 from V and I of the forward wave (three planes; a = 1 mm,
b = 2.3 mm, axis on a node; mean of 7, 10 and 13 GHz; laptop CPU), 4 / 8 /
16 cells per inner radius: staircase +52 / +8.6 / +4.4 %, conformal +31 /
+2.1 / +0.96 %, conformal at Courant 0.5 +25 / +0.29 / +0.070 % (8 to 16
cells: order 1.0, 1.1 and 2.1). On the staircased line V/I agrees with
the power flux over |I|^2 to 1e-4 (8 and 16 cells) and with the line's own
quasi-static Z0; at 4 cells per radius neither holds. With the axis off the
grid (0.29 and -0.13 cells) V/I and the flux disagree by 3 % even on the
staircased line, which is why an earlier off-axis series stalled at 3-5 % for
the conformal line: a defect of the measurement, cause not found. The flux
itself is not a conformal measurement (it weighs cut cells by their full
area). The conformal line's wave is 0.85 % slow at 16 cells at Courant 0.99
(raised face areas), 0.07 % at 0.5.

Stability: five scenes with small cut cells (spheres of 1.3 to 5.4 cells,
an off-grid cylinder cavity, a periodic coax, a tilted plate), 100 000 steps
at the step the code picks, flat in closed boxes and decaying in open ones on
the CPU and on the GPU (fused, split, two cards); with the area rule off
(`LIGHTSIM_RF_BREAK=conformal_floor`) every scene blows up within 50 steps.
GPU against CPU (probe time series, largest difference over the peak): cavity
1.9e-5 to 2.0e-5 (staircase 1.7e-5 to 2.2e-5), sphere 4.6e-7 to 4.8e-7 (4.3e-7
to 5.2e-7), fluxes 1.3e-8 to 1.6e-8, fused, split, one and two cards.

Cost (384^3 box, sphere of radius 77 cells, 2000 steps, three repetitions in
rotated order): one card fused 5.48 s staircase, 5.61 s conformal (+2.3 %);
split +0.7 %; two cards +1.7 %. Without conformal metal the PTX and kernels are
those of main: 512^3 vacuum on both cards 48.57 (main) and 48.51 (rf) Gcells/s,
a 171 M-cell device scene 49.77 and 49.79 Gcells/s, results identical; lightsim
validate main against rf (fused, split, two cards): all values identical but
the copper cavity's Q (1.000188 -> 1.000191, the surface-impedance fix).

## PEC sphere in openEMS (`compare_openems_sphere.py`, GB10 CPU, 20 threads)

openEMS staircases the sphere; the same box, frequencies and Mie reference as
lightsim's sphere study:

| Cells per radius | openEMS total (worst) | openEMS backscattering (rms) | openEMS run | lightsim staircase total / back | lightsim conformal (0.5) total / back |
|---|---|---|---|---|---|
| 5 | 40 % | 62 % | 4.1 s | 3.8 / 28 % | 1.9 / 4.6 % |
| 10 | 25 % | 22 % | 4.2 s | 2.7 / 17 % | 0.40 / 1.3 % |
| 20 | 7.7 % | 11.5 % | 8.9 s | 1.3 / 9.6 % | 0.059 / 0.41 % |
| 40 | 3.6 % | 5.5 % | 55 s | | |

lightsim's runs take 0.1 to 0.7 s each on one RTX PRO 6000 (setup included):
conformal lightsim at 5 cells per radius is more accurate than openEMS at 40.

## Patch antenna against measurement (`patch_antenna.py`, `compare_openems_patch.py`)

The microstrip-fed patch of Sheen, Ali, Abouzahra and Kong (IEEE MTT 38,
849, 1990): 12.45 mm (x) by 16.0 mm (y) on RT/duroid 5880 (eps_r 2.2,
0.794 mm), a 2.46 mm feed line whose edge is 2.09 mm from the patch's edge.
The measurement is that of a board built to this geometry in the open-access
MSc dissertation of L. E. C. Cavalcante (Instituto Federal da Paraiba, 2015,
section 7.4, figure 7.7; vector network analyser up to 13.5 GHz), digitised
from the figure into `results/patch_measured.json` (0.02 GHz and 0.04 dB per
pixel). Sheen's own thesis (MIT, 1991) was not reachable (the repository
refused the download). Model: zero-thickness perfect metal (patch and line
one polygon), a PEC ground wall, a 20 mm line, a 50-ohm lumped port across
the substrate at its start, geometry meshes at 14 GHz, runs stopped at 1e-7
of the peak field energy. lightsim on one RTX PRO 6000 Blackwell (fused
kernels); openEMS 0.37 on the same mesh lines (the region's lines plus 12
cells outside for its PML) on the GB10's 20 CPU cores (16 threads) and on the
Threadripper 9980X (64 threads).

| Mesh | Cells | lightsim resonance, min \|S11\| | openEMS resonance, min \|S11\| | lightsim run (RTX PRO 6000) | openEMS run (9980X, 64 threads) |
|---|---|---|---|---|---|
| geometry, 20 per wavelength | 57 936 | 7.6010 GHz, -20.75 dB | 7.5991 GHz, -21.08 dB | 1.8 s, 8 800 steps | 99 s |
| geometry, 40 per wavelength | 388 416 | 7.6054 GHz, -21.34 dB | 7.6024 GHz, -22.00 dB | 2.1 s, 11 000 steps | 118 s |
| geometry, 80 per wavelength | 2 926 448 | 7.6035 GHz, -21.11 dB | 7.5995 GHz, -21.98 dB | 8.8 s, 22 000 steps | 301 s |
| geometry, 160 per wavelength | 22 595 316 | 7.6010 GHz, -20.93 dB | | 59.6 s, 43 800 steps | |
| measured (Cavalcante 2015) | | 7.54 GHz, -23.7 dB; -10 dB band 7.36-7.76 GHz | | | |

Since the geometry mesh puts a line on the edge-fed port's plane (y =
-20 mm; before, the thirds rule at the line's end crowded it out and the port
went to the nearest node plane), the lossless patch at geometry 20 / 40 is at
7.5956 / 7.6055 GHz, -21.5 / -21.4 dB (one RTX PRO 6000; the table's rows
are from the earlier mesh, 7.6010 / 7.6054 GHz).

Same mesh, same end criterion: the two codes agree to 0.03-0.05 % in the
resonance and 0.3-0.9 dB in the depth of the dip (a dip of -21 dB is
|S11| = 0.09: 0.9 dB is 0.009 in |S11|). At matched accuracy (the same
mesh) lightsim on one RTX PRO 6000 takes 1.8 / 2.1 / 8.8 s and openEMS on
64 threads of the Threadripper 9980X 99 / 118 / 301 s (34 to 56 times
longer; openEMS's larger time step needs about 10 % fewer steps; the host's
load average was 16 to 28 from other processes during the openEMS runs, which
ran under the host's CPU-timing marker; on the GB10's 16 threads openEMS took
107 and 137 s for the first two). The resonance converges to 0.06 %;
lightsim is 0.8 % above the measurement. Sources of the difference:

| Change (geometry 80) | Resonance | Min \|S11\| |
|---|---|---|
| none (eps_r 2.20) | 7.6035 GHz | -21.1 dB |
| eps_r 2.18 / 2.22 (the laminate's tolerance, +-0.02, from the data sheet in the dissertation's appendix) | 7.6369 / 7.5728 GHz (+0.44 / -0.41 %) | -21.6 / -20.6 dB |
| 35 um copper sheets (surface impedance) | 7.6016 GHz (-0.03 %) | -21.8 dB |
| tan delta 0.0009 (as a conductivity at 7.5 GHz) | 7.6255 GHz (+0.29 %, when a conductive medium lost the sub-pixel smoothing; now smoothed like the lossless substrate: -2e-6 / -4e-5 at geometry 20 / 40, one RTX PRO 6000, against +0.75 / +0.48 % before) | -22.9 dB |
| copper and tan delta | 7.6233 GHz | -23.8 dB |

Reading the figure adds +-0.02 GHz (0.3 %); the dissertation's MoM
simulation (Ansys Designer) gives 7.62 GHz and -22.4 dB. The measured -10 dB
band (0.40 GHz) is twice the lossless model's (0.215 GHz): substrate and
copper loss, the connector and a board etched by hand are not in the model.
GPU against CPU (geometry 20, laptop CPU): S11 within 6e-7, resonance
identical to 1 kHz.

## Microstrip line in the FDTD run (`microstrip_line.py`, `compare_openems_microstrip.py`)

The rf_microstrip line (eps_r 2.2, 0.794 mm, strip 2.46 mm, zero thickness,
PEC ground wall, the line through the PML at both ends) on geometry meshes at
10 GHz. lightsim launches the quasi-TEM wave with a mode source; openEMS uses
its own microstrip port (`AddMSLPort`, as in its MSL_NotchFilter tutorial)
from the outermost mesh line. Both take V on three node planes and I on the
two half planes between them, `beta = sqrt(-V' I' / (V I))`,
`Z0 = sqrt(V V' / (I I'))`, at 2, 4, 6, 8 and 10 GHz. lightsim on one RTX PRO
6000, openEMS on the GB10's CPU (16 threads).

| Mesh | Cells | lightsim Z0 (2 / 10 GHz) | openEMS Z0 | lightsim eps_eff (2 / 10 GHz) | openEMS eps_eff | Kirschning-Jansen eps_eff | Largest difference lightsim-openEMS (Z0, eps_eff) |
|---|---|---|---|---|---|---|---|
| geometry 20 | 16 992 | 50.375 / 52.047 | 50.367 / 52.016 | 1.8899 / 1.9182 | 1.8898 / 1.9169 | 1.8854 / 1.9125 | 0.073 %, 0.068 % |
| geometry 40 | 119 000 | 50.416 / 52.075 | 50.405 / 52.047 | 1.8863 / 1.9146 | 1.8867 / 1.9133 | | 0.072 %, 0.070 % |
| geometry 80 | 793 016 | 50.207 / 51.859 | 50.198 / 51.833 | 1.8862 / 1.9145 | 1.8875 / 1.9133 | | 0.068 %, 0.068 % |

eps_eff is within 0.11 % of Kirschning and Jansen from geometry 40 on. Z0
rises with frequency in both codes (the V / I impedance of the dispersive
line); at 2 GHz it is 0.7 % above Hammerstad-Jensen's static 49.83 ohm and
0.3 % below rf.tem_mode on the same grid. Runs: lightsim 0.3 / 0.3 / 1.1 s,
openEMS 13 / 25 / 62 s. (An earlier openEMS script of this line gave a Z0 of
1786 ohm; it differed from this one in its mesh, which left the substrate's
top between lines, and its box, closed by PEC walls 8 mm above the ground;
which of the two broke it was not checked.)

## Coplanar line of the lithium tantalate modulator (`cpw_line.py`, `compare_openems_cpw.py`)

The cross-section of `benchmarks/electro_optic/lt_modulator.py` (arXiv:2407.16324,
its "as stated" variant: 19 um signal electrode, 6 um gaps, 100 um grounds,
0.8 um electrodes on a 300 nm LiTaO3 slab with 1.2 um ribs, 1.4 um SiO2,
4.7 um buried oxide, 150 um of silicon with an insulating bottom, 150 um of
air), lossless and with perfect electrodes so that the three models model the
same thing; LiTaO3 at its static permittivity, 43 along the optic axis
(lateral) and 41.1 across it, as in the electro-optic pipeline. Three
results: the pipeline's quasi-TEM line (2-D finite-element statics), rf.tem_mode
(the quasi-static solve on lightsim's FDTD grid, insulating box faces like
the pipeline's), and the FDTD run (PMC side walls, PML at the ends, a mode
source; the gap voltage and the electrode current on three planes at two
stations 250 um apart give Z0 and, from the phase between the stations, the
microwave index).

| Mesh (geometry, cells per wavelength at 100 GHz) | Cells | rf.tem_mode Z0, n_m | FDTD Z0 (25-100 GHz) | FDTD n_m (50 / 75 / 100 GHz) | FDTD run (RTX PRO 6000) |
|---|---|---|---|---|---|
| 20 | 152 760 | 47.564 ohm, 2.1005 | 47.55-47.58 | 2.1016 / 2.1021 / 2.1033 | 18 s, 482 665 steps |
| 40 | 511 500 | 46.382, 2.1237 | 46.37-46.39 | 2.1241 / 2.1249 / 2.1269 | 27 s |
| 80 | 2 271 396 | 45.641, 2.1428 | 45.62-45.65 | 2.1425 / 2.1450 / 2.1449 | 185 s, 1 379 715 steps |
| 160 (tem_mode only) | 13.3 M | 45.261, 2.1535 | | | |
| 320 (tem_mode only) | 87.0 M | 45.076, 2.1594 | | | |
| first-order extrapolation of 160 and 320 | | 44.891, 2.1653 | | | |
| electro-optic pipeline (2-D finite elements) | | 44.879, 2.1674 | | | |

On the same grid the FDTD's Z0 is within 0.04 % of rf.tem_mode's and its
index within 0.15 % (the line is nearly dispersionless up to 100 GHz; the
values at 25 GHz are not given: the two stations disagree there, the pulse
carries little at 25 GHz). rf.tem_mode converges at first order (the sharp
electrode edges) to the pipeline's values: extrapolated, Z0 0.03 % and n_m
0.10 % from them. The time step is set by the 0.1 um cells across the slab
(0.23 fs at geometry 20), so the FDTD needs about 5e5 to 1.4e6 steps for
110 ps; a quasi-static solve answers Z0 and n_m directly, and the FDTD checks
it. GPU against CPU (geometry 20, laptop CPU): Z0 within 5e-5, n_m within 1e-4
at 50-100 GHz.

openEMS on the same mesh lines (GB10 CPU, 16 threads; the same pulse, run
time and probe samples; openEMS's own coplanar port draws zero-thickness
metal, so the probes are placed by hand):

| Mesh | openEMS Z0 (25-100 GHz) | lightsim FDTD Z0 | openEMS n_m (50 / 75 / 100 GHz) | lightsim FDTD n_m | openEMS run |
|---|---|---|---|---|---|
| geometry 20 | 46.70-46.72 ohm | 47.55-47.58 | 2.1413 / 2.1395 / 2.1380 | 2.1016 / 2.1021 / 2.1033 | 26 min |
| geometry 40 | 45.69-45.72 ohm | 46.37-46.39 | 2.173 / 2.144 / 2.173 (scattered) | 2.1241 / 2.1249 / 2.1269 | 39 min |

On this line the two codes differ by more than on the microstrip: openEMS's
Z0 is 1.8 % (20) and 1.4 % (40) below lightsim's and its index 1.7-1.9 %
above (20; at 40 its index scatters by 1.4 % between frequencies). Both converge
towards the 2-D finite-element value (44.88 ohm) as the mesh is refined, and
the difference shrinks. The likely cause is how each code averages the
permittivity of the 300 nm film (eps 41-43) against the oxide (3.9) at the
film's faces, three cells across at these meshes (openEMS averages around
each edge, lightsim smooths each field component against the face); it was
not isolated.

## Losses of transmission lines (`line_loss.py`; `rf.tem_mode(..., conductivity=)`)

First-order losses of the quasi-static mode (see the guide): the dielectric's
conductance `G` from the field of the solve, the conductors' resistance `R`
from the surface charge of the vacuum solve (a staircase step counted as its
chord). Copper (5.8e7 S/m), tan delta 1e-3 (laptop CPU):

| Line | Cells | Conductor loss vs reference | Dielectric loss vs reference |
|---|---|---|---|
| stripline of infinite width (`rf_line_loss`) | 20 per gap | 3e-8 (closed form) | 3e-8 (closed form) |
| coax a = 1 mm, b = 2.3 mm, axis on a node | 4 / 8 / 16 / 32 / 64 per inner radius | -17 / -12 / -6.5 / -3.2 / -1.5 % (closed form) | -5.2 / -6.0 / -3.1 / -1.7 / -0.79 % |
| coax, axis 0.31 cells off the grid | 4 / 8 / 16 / 32 / 64 | -14 / -7.7 / -3.8 / -1.9 / -0.84 % | -11 / -6.0 / -3.1 / -1.6 / -0.80 % |
| microstrip (eps_r 2.2, h 0.794 mm, w 2.46 mm), strip h/8 thick | 16 / 32 / 64 per h | -1.3 / -0.14 / +0.94 % (Pucel, Masse and Hartwig) | -6e-5 at each (exact first order) |
| the same, strip h/4 thick | 16 / 32 / 64 | +0.7 / +1.4 / +2.2 % | -6e-5 at each |
| the same, zero-thickness strip | 16 / 32 / 64 | 0.0784 / 0.0823 / 0.0861 Np/m: grows like log(1/h) | -6e-5 at each |

The coaxial line converges at first order like its Z0 (staircased circles);
summing each face of the staircase on its own instead of the chord rule
leaves -20 % at any resolution (the staircase is longer than the circle).
Pucel's formula (Wheeler's incremental inductance with an approximate Z0) is
itself good to a few per cent; the thick strip's corners make the discrete
loss creep up slowly with resolution. The exact first-order dielectric loss
is `(k0 tan(delta) / 2) eps_r (d eps_eff / d eps_r) / sqrt(eps_eff)` from two
lossless solves; the usual filling-factor formula is 1.8 to 2.1 % above it
here (it takes eps_eff linear in eps_r). The lossy substrate is smoothed at
its face like the lossless one (the guide, "Lossy dielectrics"), so the
dielectric loss meets the exact value to 6e-5; when conductive media were
staircased, the row of E samples on the substrate's face took the
conductivity and permittivity of one medium and left 0.5 to 0.8 % (2.1 % for
the zero-thickness strip). On the coax the dielectric meets the outer
conductor on a staircased circle; its voxels there are now averaged with
the metal as the lossless dielectric's are (the line keeps its lossless
n_eff and Z0 to 1e-7), and its loss converges at first order like the
conductor loss (before: -1.6 / -3.6 / -1.5 / -0.87 / -0.44 %, with the
lossy line's n_eff 0.17 % off the lossless line's at 32 cells).

**In the FDTD run** (lossy lines: `rf.Metal(conductivity=)` with its surface
impedance of 1e5 S/m, a conductive dielectric with tan delta 0.01 at 10 GHz;
the forward wave's amplitude at two stations 20 or 40 mm apart and V / I at
the first, a pulse with little DC since the inner conductor is floating; one
RTX PRO 6000) against rf.tem_mode on the same grid. The H samples inside the
metal are held at zero (the guide, "Cells against the skin depth"), and a
surface sample with outward faces on two sides (a convex corner, a step of
a staircase) carries its current across the chord of the step (the guide,
"Corners and steps"). The fourth column counts such a sample's two faces
(`LIGHTSIM_RF_BREAK=sibc_corner`, as before); the fifth also has the H inside
free (`sibc_shunt`, before the fourth shift), when the first cell inside
shunted the surface impedance:

| Line | Cells | FDTD / tem_mode (6 / 10 / 14 GHz) | corners as two faces | and H inside free | Z0 FDTD / tem_mode |
|---|---|---|---|---|---|
| parallel plates (flat faces, air; 10 GHz) | 0.2 / 0.1 / 0.05 mm | 1.003 / 1.002 / 0.988 | the same | 0.927 / 0.849 / 0.784 | |
| square coax, dielectric loss only | 0.1 mm | 0.985 / 0.9987 / 1.0006 | the same | the same | 1.0000 |
| square coax (inner 2 mm, outer 4.6 mm) | 0.1 mm | 0.990 / 0.994 / 0.994 | 0.966 / 0.966 / 0.963 | 0.900 / 0.897 / 0.901 | 0.9997 |
| | 0.05 mm | 0.999 / 0.990 / 0.988 | 0.961 / 0.975 / 0.967 | 0.844 / 0.834 / 0.843 | 0.9997 |
| | 0.025 mm | (1.092) / 0.989 / (0.953) | | | 0.9997 |
| circular coax (a = 1 mm, b = 2.3 mm) | 0.125 mm | 0.936 / 0.941 / 0.944 | 0.871 / 0.860 / 0.855 | 0.847 / 0.844 / 0.839 | 0.9975 |
| | 0.0625 mm | 0.921 / 0.901 / 0.903 | 0.818 / 0.835 / 0.836 | 0.804 / 0.798 / 0.800 | 0.998 |

The perturbation's own conductor loss is exact for the plates, and the
plate line matches it at every cell: with the H inside free it kept
0.927 / 0.849 / 0.784, the shunt formula's 0.924 / 0.853 / 0.731 (the
0.05 mm rows carry the single-precision limit below; so do the 6 and 14 GHz
values of the square line at 0.025 mm, 800 cells per wavelength, in
brackets). The square coaxial line's conductor loss (total minus the
dielectric part) was 4 to 6 % under the perturbation's at both cells, and
its faces are flat: the difference sat at the inner conductor's four
corners, where the field is singular (`|H|^2 ~ r^(-2/3)`). Which side was
right: the exact loss from Wheeler's incremental inductance (`line_loss.py
square`, below) shows that tem_mode's chord at a corner node is the better
count at every cell size, and that the FDTD, which summed the corner node's
two faces (sheet width `d_u + d_v`), lost too little there; with the chord
width the conductor part is now within 0.2 to 2 % of tem_mode's (0.1 to
1.2 % of the total). On the circular line the chord rule recovers about
half of the staircase's deficit (conductor part: 9 to 17 % under
tem_mode's, 24 to 36 % before); the rest is the staircase itself, which the
conformal surface impedance removes (below). The phase constant of
the lossy FDTD lines is within 1.6e-3 of tem_mode's.

Parallel-plate line on its own (`line_loss.py plates`, 1e5 S/m, 10 GHz,
attenuation over the exact line's; held / free):

| Device | 0.2 mm | 0.1 mm | 0.05 mm |
|---|---|---|---|
| laptop CPU, double precision (f64 build) | 1.0022 / 0.926 | 1.0048 / 0.858 | 1.0066 / 0.737 |
| laptop CPU, single precision | 1.0030 / 0.929 | 0.9968 / 0.848 | 1.053 / 0.777 |
| RTX PRO 6000, split (the absorber's magnetic loss) | 1.0026 / 0.927 | 1.0015 / 0.849 | 0.988 / 0.784 |
| RTX PRO 6000, PML ends, fused / split | 1.0029 / 1.0005 | 1.0036 / 0.994 | |

At 0.05 mm (600 cells per wavelength, 16 785 steps) single precision is the
limit of this measurement: a lossless (PEC) line shows an attenuation of
0.065 (CPU) to 0.15 (GPU) Np/m, 4 to 9 % of the lossy line's, against 0.008
in double precision.

## Square coaxial line: the exact conductor loss (`line_loss.py square`, laptop CPU)

The square coaxial line above (inner side 2 mm, outer 4.6 mm, here air,
1e5 S/m, 10 GHz). Exact loss from Wheeler's incremental inductance, which
needs no rule for corners: `alpha_c = R_s (dZ0/dn) / (2 eta0 Z0)`, `dZ0/dn`
the change of Z0 when every wall recedes into its metal, from Z0 of the line
with the walls moved by +-2 and +-4 cells at 80 cells per inner half side
(central differences, Richardson in the step; 1.55785 Np/m at 160 cells and
+-4 / +-8 cells too):

| Cells per inner half side | 10 | 20 | 40 | 80 | 160 | 320 | limit (h^(1/3) fit) |
|---|---|---|---|---|---|---|---|
| rf.tem_mode, chord at the corner nodes (Np/m) | 1.44031 | 1.46379 | 1.48297 | 1.49835 | 1.51060 | 1.52034 | 1.5576 |
| the same against Wheeler's 1.55787 | -7.5 % | -6.0 % | -4.8 % | -3.8 % | -3.0 % | -2.4 % | -0.01 % |
| the corner nodes counted as two faces (Np/m) | 1.35614 | 1.39698 | 1.42994 | 1.45625 | 1.47719 | | 1.5577 |
| a singular-corner correction (4/3 of the two faces) | 1.42387 | 1.45075 | 1.47262 | 1.49013 | | | |

Both counts converge to Wheeler's value, at the order 1/3 that the singular
field at a convex right-angled corner sets (`|H|^2 ~ r^(-2/3)`, a slowly
converging integral); the chord is closer at every resolution, and the
correction that the corner's asymptotic field would give the first face
does no better (the error sits over several cells). The FDTD summed a
corner node's two faces, hence its 4 to 6 % gap; it now uses the chord
(table above). Z0 converges at order 4/3: 44.685, 44.832, 44.890, 44.913,
44.922 and 44.925 ohm.

## Conformal metal with a conductivity (`conformal_loss.py`; one RTX PRO 6000)

Surface impedance on the cut surface of conformal metal (the guide). Coaxial
line (`conformal_loss.py coax`: a = 1 mm, b = 2.3 mm, eps_r 2.2, 1e5 S/m,
conductor attenuation over the closed form at 6 / 10 / 14 GHz):

| Cells per inner radius | staircase (chord at steps) | conformal, Courant 0.99 | conformal, Courant 0.5 |
|---|---|---|---|
| 8 | 0.745 / 0.780 / 0.790 | 0.929 / 0.942 / 0.945 | 0.957 / 0.969 / 0.970 |
| 16 | 0.787 / 0.762 / 0.787 | 0.979 / 0.989 / 0.992 | 1.034 / 0.979 / 0.985 |
| 32 | (0.667 / 0.694 / 0.725) | (0.920 / 0.991 / 0.971) | (0.895 / 0.976 / 0.992) |

(Before the chord rule, the staircase gave 0.635 / 0.655 / 0.663 at 8 cells.
At 32 cells per radius, 645 cells per wavelength, single precision limits
the measurement, in brackets. The closed form is first order in the loss:
the internal inductance of the surface impedance lowers the exact
attenuation by `R / (2 w L)`, 0.7 % at 1e5 S/m, so an exact line would show
0.993 here.) With ten times the loss to measure, 1e4 S/m (skin depth 50 um,
comparable to the cells; an exact line would show 0.979):

| Cells per inner radius | staircase (chord at steps) | conformal, Courant 0.99 |
|---|---|---|
| 8 | 0.588 / 0.641 / 0.668 | 0.884 / 0.904 / 0.913 |
| 16 | 0.490 / 0.548 / 0.584 | 0.935 / 0.955 / 0.963 |
| 32 | 0.327 / 0.406 / 0.453 | 0.932 / 0.942 / 0.949 |

Not understood yet: at 1e4 S/m the line loses 2 to 3 % less than at 1e5
S/m beyond the internal inductance (conformal), and the staircased line
loses more and more too little as the cells shrink, as if part of the first
cell inside the metal still shunted the surface impedance (with the H
inside free, `sibc_shunt`, it is lower again: 0.507 / 0.570 / 0.606 at 8
cells). A flat plate line at 1e4 S/m matches rf.tem_mode (1.004 / 1.004 /
1.000 at 0.2 / 0.1 / 0.05 mm, laptop CPU), so it is the curved surface's.

Copper cylinder cavity, TM010, radius 10 mm, axis off the grid
(`conformal_loss.py cavity`; Q over the closed form; "curved wall": between
the domain's lossless PEC walls, Q = a / delta; "can": copper caps on node
planes, Q = (a / delta) / (1 + a / d), d = a):

| Cells per radius | 10 | 20 | 40 | 80 |
|---|---|---|---|---|
| curved wall, staircase (chord at steps) | 1.0199 | 1.0067 | 1.0034 | 1.0035 |
| curved wall, staircase before the chord rule | 1.2452 | 1.2379 | 1.2368 | 1.2382 |
| curved wall, conformal, Courant 0.99 | 0.9601 | 0.9609 | 0.9594 | 0.9687 |
| curved wall, conformal, Courant 0.5 | 1.0077 | 0.9929 | 0.9957 | 0.9984 |
| can, staircase | 1.0593 | 1.0509 | 1.0138 | |
| can, conformal, Courant 0.99 | 1.0906 | 1.0227 | 1.0014 | |
| can, conformal, Courant 0.5 | 1.0513 | 1.0057 | 1.0108 | |

The resonance of the curved-wall cavity is as for perfect conformal metal
(-1.5 / -0.77 / -0.38 / -0.18 % at Courant 0.99, -0.18 / -0.08 / -0.03 /
-0.015 % at 0.5). The can's are worse (-3.0 / -2.9 / -1.2 % at Courant
0.99): where a cap on a node plane meets the curved wall, the conformal
geometry takes the cut face's free part as a triangle (its walk sees no
corner on an edge that lies in the metal), for perfect conductors too.

Why a floor on `sin(theta)`, and Courant 0.5 for accuracy. The H of a cut
face next to the metal is right only to first order. Measured against the
mode's analytic H at 20 cells per radius (curved-wall cavity), `|H_a| /
(H sin(theta))` averaged over faces is 3.2, 1.9, 1.4 and 1.1 for
`sin(theta)` below 0.2, 0.2 to 0.35, 0.35 to 0.5 and 0.5 to 0.7 at Courant
0.99 (2.0, 1.4, 1.1, 1.0 at 0.5): such a face's free part is a thin strip
along the metal and its H the difference of an E sample very close to the
metal and zero over that short distance. At Courant 0.99 the faces whose area
the stability rule raises carry 0.87 of the H and their unraised neighbours
1.16; at 0.5 the unraised faces with `sin(theta)` above 0.35 are within 0
to 1.6 % (the 1.6 % is the first-order offset of the sample from the
surface). The floor trades that error against the loss that the faces below
it would carry with ideal fields (`s^3 / (3 pi)` of a circle's): curved-wall
Q at 10 / 20 / 40 / 80 cells with the floor at 0.2, 0.35 and 0.5:

| Floor | Courant 0.99 | Courant 0.5 |
|---|---|---|
| 0.2 | 0.940 / 0.934 / 0.934 / 0.949 | 1.002 / 0.978 / 0.984 / 0.988 |
| 0.35 (used) | 0.960 / 0.961 / 0.959 / 0.969 | 1.008 / 0.993 / 0.996 / 0.998 |
| 0.5 | 0.992 / 0.990 / 0.988 / 0.995 | 1.021 / 1.011 / 1.013 / 1.015 |

and on the coaxial line (16 cells per radius, 10 GHz) 0.991 (0.2), 0.989
(0.35) and 0.971 (0.5) at Courant 0.99. Without the `1 / sin(theta)`
(`LIGHTSIM_RF_BREAK=conformal_sin`, each face counting only the part of the
current it sees) the curved-wall Q is 1.20 at 10 to 40 cells.

Long runs (`conformal_loss.py long`, 2 000 000 steps after broadband pulses,
energy over the last fifth against the middle; the energy settles on the
static field):

| Scene, Courant | laptop CPU | RTX PRO 6000 fused | RTX PRO 6000 split |
|---|---|---|---|
| copper can, 0.99 | 1.0000057 | 0.9999950 | 0.9999673 |
| copper can, 0.5 | 0.9999969 | 0.9999954 | 1.0000219 |
| copper coaxial line (periodic), 0.99 | 0.9999753 | 0.9999728 | 1.0000052 |
| copper coaxial line (periodic), 0.5 | 0.9997397 | 0.9997284 | 0.9997232 |

(`cargo test` runs the copper can for 300 000 steps.) GPU against CPU
(`conformal_loss.py agree`, 3000 steps, six components at two probes, 1e6
S/m): largest difference over the peak 7.5e-6 (can, fused), 6.5e-6 (can,
split), 1.9e-5 and 2.0e-5 (coaxial line), as for perfect conformal metal.
A GB10 gives the RTX PRO 6000's numbers to the bit (long runs at Courant
0.99 fused and split, the cavity at 10 and 20 cells, the coaxial line at 8,
the agreement runs; `results/conformal_loss_gb10.jsonl`).

## Two-element dipole array (`dipole_array.py`)

Two of the rf_dipole case's wires (0.15 m, one line of metal edges, a 10 mm
gap with a 50-ohm lumped port), 0.16 m apart along x, both ports driven with
the same signal; by symmetry both carry the same current, so the pattern is
the element's times the array factor `2 cos(k d / 2 sin(theta) cos(phi))`.
Directivity broadside (+y), `4 pi U / P_rad` with P_rad the flux through the
far-field box (the integral of U over a 5-degree grid agrees within 6e-4),
against the closed form of sinusoidal currents on wires of length L (Balanis,
Antenna Theory: the element pattern times the array factor, integrated over
the sphere), and a single wire on the same mesh. One RTX PRO 6000, at
0.937 GHz (d = lambda / 2):

| h | Single wire | Closed form | Array | Closed form | Array / single | Closed form | Runs (single, array) |
|---|---|---|---|---|---|---|---|
| 5 mm | 1.6478 | 1.6218 (+1.6 %) | 3.9707 (5.99 dBi) | 3.9035 (+1.7 %) | 2.4097 | 2.4068 (+0.12 %) | 4.7 s, 4.2 s |
| 2.5 mm | 1.6383 | (+1.0 %) | 3.9467 | (+1.1 %) | 2.4089 | (+0.09 %) | 17.5 s, 18.6 s |
| 1.25 mm | 1.6335 | (+0.72 %) | 3.9339 (5.95 dBi) | (+0.78 %) | 2.4083 | (+0.06 %) | 81.5 s, 81.7 s |

At 0.9 and 0.95 GHz the same picture: the array's gain over one element is
within 0.05-0.13 % of the array factor's at every step, and both
directivities converge at first order towards the sinusoidal closed form
(extrapolated +0.4 %; a sinusoidal current is itself an approximation for a
wire of finite radius, and the rf_dipole case's directivity agrees with its
moment-method current within 0.01 %). The FDTD wire is electrically longer
than its metal (the dipole against NEC2, above): the closed form for a wire
of L + h lies between the two (1.6312, 1.6264, 1.6241 for the single wire).
