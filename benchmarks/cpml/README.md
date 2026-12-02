# CPML: long runs, oversampling and reflection

Long runs with CPML grew after about 10^6 steps once the sources had stopped
(found by the time-step study of `benchmarks/mesh/`): on the meshes of
`benchmarks/mesh/cfl.py` the field energy rose 26-fold in 3 x 10^6 steps on a
mesh graded by 2, 34-fold with a thin cell and by 0.8 % on a uniform mesh
(single precision, CPU; 28-fold, 1.6-fold and 9 % on one RTX PRO 6000 and on
a GB10). The sources were dipole pulses whose spectrum reaches DC, which
leave charges and a static field behind.

**Cause.** Without a frequency shift (alpha = 0) the stretched derivative of
a CPML vanishes at zero frequency, `1/s(0) = 0`: the layer has no restoring
force for a static field, any profile along the normal is a steady state.

- In exact arithmetic that alone lets the static field drift: in the f64
  build the energy rose by 24 % in 3 x 10^6 steps on the graded mesh
  (saturating), and by 6 % in 10^5 steps in a 2-D case (the cargo test
  `cpml_stability`).
- In single precision the auxiliary state `psi <- b psi + a d` stops moving
  when its update is under half a unit of its last place. Near the inner
  face of the layer, and in layers of cells much coarser than those that set
  the time step, `b` is within 10^-4 or less of 1: `psi` then sits off its
  exact value by up to half a unit over `1 - b`, an offset that feeds the
  field every step and that nothing restores.

Evidence (CPU, 3 x 10^6 steps; an AMD Ryzen Threadripper 9980X and an Apple
M1 Pro, which give the same numbers; the switches of these experiments are
not in the code):

| run | growth |
|---|---|
| f32, graded 2.0, all faces | 26.47 |
| f64 build | 1.241 (slow drift, saturating) |
| f64 with the coefficients b, a, 1/kappa rounded to f32 | 1.253 |
| f64 with `a` recomputed from the rounded b and 1/kappa (static balance >= 0) | 1.239 |
| f32 with that `a` | 35.5 |
| one CPML face (x low, cells of h), PEC elsewhere, f32 | 3.05 |
| the same, f64 | 1.003 |
| the same, f64, only `psi` rounded to f32 every step | 1.043 |
| the same, f64, the fields rounded to f32 after the main update and after the CPML correction | 1.002 |
| one CPML face (x high, cells of 512 h), f32 | 0.97 |
| graded, f32, Courant 0.5 instead of 0.99 | 3.57 |
| PEC box (no CPML), graded / uniform, f32 | 1.000 / 0.97 |

The coefficients' rounding is not the cause (f64 with f32 coefficients drifts
like f64); the rounding of `psi` is (f64 with only `psi` rounded grows); it is
not a time-step (CFL) effect (Courant 0.5 grows too). Snapshots of the whole
grid (one face, f32) show a growing static magnetic field in the region and,
in the layer, a tangential H uniform along the normal: the null space of the
layer at DC. A frequency shift alpha > 0 removes it.

## The fix

**A shift tied to the band of the sources.** `PmlParams::alpha_floor`
(Python `PML(alpha_floor=...)`, default 0.01) adds a shift everywhere in the
layer whose corner frequency `alpha / (2 pi eps0)` is that fraction of the
lowest frequency of the sources `f_lo` (`plan::lowest_source_frequency`:
three widths under the centre of a Gaussian pulse or continuous wave, a
quarter of the centre when the pulse reaches DC, a quarter of the peak of a
Ricker wavelet, the excited lumped ports included; none for sampled signals,
which keep the classic layer). The layer then has a finite static stretch,
`1/s(0) = alpha / (sigma + kappa alpha) > 0`. At a frequency f >= f_lo the
shift changes the stretch by at most `alpha_floor f_lo / f` (1 %), at any
number of time steps per period N.

A first version tied the shift to the time step (`alpha = 3e-4 eps0 / dt`).
Its corner, `4.8e-5 N` times the source frequency, rose above the band in
oversampled runs: the reflection of the layer at the source frequency (the
`reflection_n.py` set-up below) went from -94.9 to -75.8 dB at N = 2 x 10^4
and from -86.3 to -2.1 dB (no absorption) at N = 2 x 10^5, and in the
antenna sensor's direct run (benchmarks/electro_optic, N = 43 000 at 100
GHz, 150 ps) the gap voltage per incident V/m moved by -11 % and +17 % at 60
and 70 GHz. The shift from the band does neither (tables below).

**What was tried to remove the stagnation of `psi` itself** (so that
stability would not need the shift), with the classic layer (no shift), f32,
3 x 10^6 steps:

| update of psi | one face (x low) | graded | sliver | uniform | cost |
|---|---|---|---|---|---|
| `b psi + a d` (the update, unchanged) | 3.05 | 26.5 | 33.9 | 1.0085 | |
| `psi + ((b - 1) psi + a d)`: the change exact to its own precision, one rounding (as the CUDA kernels' fused multiply-add already does) | 1.014 | 8.95 | 1.037 | 1.004 | not kept: with the shift it made a 2-D box that is mostly layer creep (+0.54 % in 3 x 10^6 steps against -0.25 %), and the fused CUDA kernel 2.2 % slower (6 paired runs) |
| the same, plus one unit toward the target when the sum does not move | 1.78 | 17.0 | 1.64 | 1.016 | |
| the same, rounded stochastically (up or down with the probabilities that make the expected value exact), a fresh random number every step | 1.003 | 1.240 | 1.001 | 1.0015 | needs a random number per step in every CPML kernel (the step number as a seed, a new kernel argument); a hash as the random number costs the CPU +47 % on a box that is mostly layer |
| the same, the random number a hash of `psi` and `d` (no new argument) | 1.016 | 2.55 | | | as above; with an exact two-sum the fused CUDA kernel no longer launches (too many registers) |
| f64 build (reference) | 1.003 | 1.241 | 1.0021 | 1.00001 | |

Stochastic rounding with a fresh random number makes single precision behave
as double precision (graded 1.240 against 1.241 in f64), so it would remove
the stagnation itself; it is not in this change (a kernel argument in every
CPML kernel of the CUDA and portable backends, the register budget of the
fused kernel, and the CPU's cost). With a shift, the f32 update holds once
alpha dt / eps0 is 1e-4 or more (graded: 1e-5: 1.025, 1e-4: 1.0008, 3e-4:
1.0001); in f64, 1e-5 is flat (0.995) and 1e-6 drifts by 2 %. The default
gives alpha dt / eps0 = 0.063 f_lo dt, 1e-4 or more up to 600 steps per
period at f_lo. Beyond that (the multiscale RF and electro-optic runs) a
static field left by a pulse with a DC part can still drift as in the
classic layer; their pulses carry little DC (the antenna sensor's: exp(-8)
of the peak).

## Long runs

    PYTHONPATH=python python3 benchmarks/cpml/stability.py --device cpu --out results/stability_cpu.jsonl
    PYTHONPATH=python python3 benchmarks/cpml/stability.py --device cuda:0 --alpha-floor 0 --out ...   # no shift

`growth` = the largest energy over the last 10 % of the run over the largest
over 5-15 % (after the sources); 3 x 10^6 steps at the default time step.
`classic` = `alpha_floor=0` (no shift), `shift` = the default. `classic` is
main's layer exactly (same coefficients and kernels; the CPU's classic rows
were run with the first version of this branch, whose `alpha_floor=0` is
also main's layer bit for bit).

| platform | uniform: classic | shift | graded: classic | shift | sliver: classic | shift |
|---|---|---|---|---|---|---|
| AMD Ryzen Threadripper 9980X (CPU), f32 | 1.00853 | 0.99859 | 26.5 | 1.00000 | 33.9 | 0.99999 |
| the same, f64 build | 1.00001 | 1.00000 | 1.24082 | 0.99999 | 1.00210 | 1.00000 |
| RTX PRO 6000, fused | 1.08988 | 0.99998 | 27.8 | 1.00000 | 1.61 | 0.99998 |
| RTX PRO 6000, split | 1.00170 | 1.00001 | 22.3 | 1.00000 | 1.03190 | 0.99999 |
| GB10, fused | 1.08988 | 0.99998 | 27.8 | 1.00000 | 1.61 | 0.99998 |
| RTX PRO 6000, portable backend (Vulkan, fused) | 1.01677 | 0.99929 | 30.7 | 1.00000 | 1.83 | 0.99999 |

The GB10 gives the RTX PRO 6000's numbers to every digit. The portable
backend row was run after the rebase onto main 2154f72, which brought its
fused step (Vulkan on the RTX PRO 6000). Records: `results/stability_*.jsonl`
(the classic runs are the `*_classic` files of the GPUs and the rows with
`alpha_floor` 0 of the CPU files).

| variant (Threadripper CPU, f32) | uniform: classic | shift | graded: classic | shift | sliver: classic | shift |
|---|---|---|---|---|---|---|
| x_low | 0.99869 | 0.99792 | 3.05 | 0.99973 | 1.04485 | 0.99996 |
| 2d | 0.99356 | 0.99753 | 1.06781 | 0.99977 | 1.00858 | 0.99995 |
| plane | 0.94887 | 0.99999 | 0.00975 | 0.21234 | 0.99994 | 1.00000 |
| cw | 1.00011 | 1.00005 | 1.01348 | 1.00000 | 1.00000 | 1.00000 |

Variants: `x_low` = CPML on the low x face only (cells of h), PEC walls
elsewhere; `2d` = the x-y plane of the mesh, both polarisations; `plane` =
a plane-wave pulse along x, CPML on the x faces, periodic y and z; `cw` =
the dipoles as continuous waves (0.05 and 0.07 of the Nyquist frequency),
growth measured against the energy after the turn-on. With the plane wave
on the graded mesh the static remainder of the pulse settles in the first
third of the run (its energy between 1 % and 37 % of the early value) and
then stays at 21 %; without the shift it is 1 % and creeps up (0.0095 ->
0.0098). A Courant number of 0.5 does not remove the growth of the classic
CPML (graded: 3.57; shift: 1.00001, measured with the first version's shift).

## Oversampling

    PYTHONPATH=python python3 benchmarks/cpml/reflection_n.py --mode courant --out results/reflection_n.jsonl

Reflection of 12 layers at normal incidence (2-D, plane-wave pulse at 100
GHz, cells of lambda / 14), the time step lowered to N steps per period
(`--mode courant`; `--mode cells` refines the cells instead), dB at 0.5, 1
and 1.5 times 100 GHz:

| mode | N | classic 0.5 f0 | 1 f0 | 1.5 f0 | shift 0.5 f0 | 1 f0 | 1.5 f0 |
|---|---|---|---|---|---|---|---|
| courant | 20 | -96.07 | -94.23 | -91.71 | -96.19 | -94.21 | -91.73 |
| courant | 200 | -96.36 | -94.67 | -91.56 | -96.42 | -94.62 | -91.73 |
| courant | 2000 | -95.99 | -94.7 | -90.78 | -96.05 | -94.13 | -91.3 |
| courant | 20000 | -89.69 | -94.85 | -91.9 | -90.13 | -91.85 | -89.96 |
| courant | 200000 | -65.7 | -86.3 | -73.0 | -67.0 | -80.39 | -73.64 |

The shift tied to the time step of the first version gave, at f0: -93.9
(N = 2 x 10^3), -75.8 (2 x 10^4) and -2.1 dB (2 x 10^5; cells refined, N =
2 x 10^4: -72.5 dB). At N = 2 x 10^5 the coefficients `b` are within 1e-7 to
2e-4 of 1 and their single-precision rounding sets the measure: changing
`sigma_scale` of the classic layer by 1e-4 moves its reflection at f0 from
-86.3 to -81.6 or -76.1 dB, so the default's -80.4 dB is within that
scatter.

A real oversampled scene: the direct route of
`benchmarks/electro_optic/antenna_sensor.py` (bowtie antenna on thin-film
lithium niobate, cells down to 0.1 um, 5.0 M cells, N = 43 000 steps per 100
GHz period), electrodes 20 um long, run shortened to 150 ps (6.5 x 10^5
steps) on one RTX PRO 6000; gap voltage per incident V/m (mm) at 60 ... 140
GHz:

| layers | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 | 140 |
|---|---|---|---|---|---|---|---|---|---|
| shift (default) | 0.3143 | 0.2562 | 1.1336 | 1.0814 | 0.7125 | 0.4553 | 1.2320 | 0.8355 | 0.7748 |
| no shift | 0.3143 | 0.2562 | 1.1336 | 1.0814 | 0.7125 | 0.4553 | 1.2320 | 0.8355 | 0.7748 |
| shift tied to the time step (first version) | 0.2788 | 0.3007 | 1.1460 | 1.0913 | 0.7109 | 0.4546 | 1.2309 | 0.8354 | 0.7752 |

## Reflection

    PYTHONPATH=python python3 benchmarks/cpml/reflection.py [--source gaussian] --out results/reflection_*.json

The 2-D test of Taflove & Hagness (Computational Electrodynamics, 3rd ed.,
ch. 7), used by Roden & Gedney (Microw. Opt. Technol. Lett. 27, 334, 2000)
and Giannakis & Giannopoulos (IEEE AWPL 14, 690, 2015): TE_z, 40 x 40 cells
of 1 mm, Courant 0.99, a y-directed current pulse at the centre, 10 layers;
the error `20 log10(|Ey - Ey_ref| / max |Ey_ref|)` two cells from the layers
(A: broadside to the current, A_y: end-fire, B: corner) against a 1440 x
1440 grid, peak over 1000 steps (dB). The published source is a sampled
signal, which gives no shift; `--source gaussian` drives the same band with
a Gaussian pulse (8.5 GHz, width 4 GHz), whose band sets the shift:

| source | layers | alpha_floor | A | A_y | B |
|---|---|---|---|---|---|
| published | published | default | -91.85 | -82.08 | -85.74 |
| published | published | 0.0 | -91.85 | -82.08 | -85.74 |
| published | default | default | -88.75 | -78.62 | -64.98 |
| published | default | 0.0 | -88.75 | -78.62 | -64.98 |
| gaussian | published | default | -84.91 | -75.19 | -76.54 |
| gaussian | published | 0.0 | -84.93 | -75.25 | -76.76 |
| gaussian | default | default | -76.96 | -65.78 | -60.27 |
| gaussian | default | 0.0 | -74.94 | -63.98 | -58.55 |

With the published (sampled) source the layers get no shift and give main's
values; with the Gaussian source the shift leaves the published layers
within 0.25 dB and lowers the error of lightsim's default layers by 1.7 to
2.0 dB.

The published curves (Giannakis & Giannopoulos, Fig. 2, the same layers;
read from the vectors of the published figure: the upper envelope of their
three curves, which the paper's CPML curve forms) peak at about -87 dB at A
and -80 dB at B over 1000 steps: the same level (the exact positions of
their probes on the grid are not given). The `pml_reflection` case of
`lightsim validate` (12 layers, small vs big box): 2.389e-5 before,
2.274e-5 now on the CPU, 2.551e-5 and 2.210e-5 on the GPUs.

## Changes to `lightsim validate`

The shift changes the layer coefficients `b` and `a` of every run with CPML
and a source with a known band, so the rounding of those runs changes. All 85
cases pass before and after on every platform; the measured values that
changed (main 91a831f against this branch):

| platform | changed / 852 | cases with every value identical | median relative change |
|---|---|---|---|
| Apple M1 Pro (CPU) | 516 | 25 | 2.4e-6 |
| RTX PRO 6000, fused | 529 | 22 | 5.5e-6 |
| RTX PRO 6000, split | 502 | 22 | 3.8e-6 |
| GB10, fused and split | the RTX PRO 6000's values to every digit, main and this branch | | |
| two RTX PRO 6000 (each run on both cards) | 527 | 23 | 5.0e-6 |

The full lists, old -> new, are `results/validate_changes_*.txt`. Changes
above 1e-3 relative are all in quantities that measure a residual near zero
(reflections of 1e-11 to 1e-8, `|R + T - 1|`, energies left at 1e-13 to 1e-9
of the peak, atom counts at 1e-15, DFT differences at 1e-7). Three kinds stand
out:

- reflection of the layers: `pml_reflection` 2.389e-5 -> 2.274e-5 (CPU),
  `two_d_cpml` TE 1.331e-5 -> 1.347e-5, TM 1.395e-5 -> 1.355e-5,
  `plane_wave_vacuum` `|R|` 1.081e-9 -> 1.084e-9 at 0.85 f0 (within 0.5 % at
  the other frequencies): unchanged within the scatter of the measure;
- energy left after the pulses: `fixed_angle_3d` 6.8e-13 -> 2.7e-12,
  `fixed_angle_stability` 6.7e-10 -> 8.6e-10 (its maximum over the second
  half, the test's measure of growth, 2.33e-8 -> 2.28e-8), `stored_energy`
  n = 1 4.9e-14 -> 1.2e-13: the static remainder of the pulses is now held by
  the layers (a finite static stretch) instead of drifting into them; the
  amounts stay at 1e-12 to 1e-9 of the peak;
- the rest (RF `|S11|` of a matched section 1.6474e-3 -> 1.6510e-3, coaxial
  `Im(V/I)/Z0` -2.098e-5 -> -2.109e-5, sheets, gain, fixed angle) move by the
  scatter of rounding: values of the same accuracy, neither better nor
  worse.

## Speed

One RTX PRO 6000, `lightsim bench --n 512,512,512 --steps 2000` (vacuum with
12 CPML layers on every face), three runs each, order rotated: main 26383,
26065, 25998 Mcells/s (mean 26149), this branch 26305, 26190, 25916 (mean
26137), -0.05 %. The kernels are unchanged (only the coefficient values
differ).
