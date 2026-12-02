# Antennas and RF circuits

After this page you can simulate antennas, transmission lines and RF
circuits: model metals (perfect, or copper with its skin-effect loss), feed a
structure through a lumped port or a transmission-line port, read the input
impedance, S-parameters and VSWR, and the gain, efficiency and polarisation of
an antenna. The last section lists what was validated and how well.

All inputs are SI: metres, hertz, siemens per metre. GHz work needs no change
of units, only a mesh in millimetres.

**Sign convention.** lightsim's phasors are `exp(-i w t)`. An impedance is
reported as `Z = R - i X`, with `X > 0` inductive: take the complex conjugate
for the engineering convention `R + j X` (and for S-parameters).

## Metals

| Builder | What it models |
|---|---|
| `rf.Metal(name)` | A perfectly conducting body (any shape) |
| `rf.Metal(name, conductivity)` | A metal body much thicker than the skin depth, with its surface loss |
| `rf.MetalSheet(axis, position, min=..., max=...)` | A zero-thickness perfect conductor: a trace, a patch, a ground plane |
| `rf.MetalSheet(..., conductivity=, thickness=)` | A zero-thickness metal of finite conductivity and given thickness |
| `Sheet` with a conductance (see [Materials](materials.md)) | A resistive film or a metal thinner than the skin depth |

**Ownership.** A grid edge is metal when both of its end nodes lie inside one
`Metal` body or on its surface. Faces on node planes are therefore exact
(unlike the plain `PEC` medium, whose half-open boxes leave the upper faces
free), a metal sheet holds the edges of its plane inside the patch or on its
edge, and two bodies one cell apart stay separate (the terminals of a gap). A
body painted after a metal takes back the nodes strictly inside it, so a
hollow conductor is a metal body with an air body painted over its inside.
Give the mesh a node on every metal face and sheet plane: a sheet goes to the
nearest node plane.

**Conformal metal (opt-in).** `rf.Metal(name, conformal=True)` lets the
surface of a perfectly conducting body cut the grid cells instead of following
whole cells. Each edge keeps the length of its part outside the metal and each
H sample the area of its face outside the metal (the update of Dey and Mittra,
IEEE MGWL 7, 273, 1997); edges entirely inside the metal are held. A face whose
free area is small would need a smaller time step, so its area is raised to
`(dt / dt_A)^2 max(l / h)` of the full face (`dt_A` the Courant step of the
face, `l / h` the free fractions of its edges), the rule of Benkler, Chavannes
and Kuster (IEEE TAP 54, 1843, 2006). lightsim keeps the grid's own step:
conformal metal costs no time steps, and the Courant factor trades steps for
precision (`Simulation.courant`; at 0.99 faces below 0.65 of their area, next
to a whole free edge, are raised; at 0.5 those below 0.17). The largest
eigenvalue of the update stays below the stability limit (a test in `cargo
test`; without the rule it is 7 to 100 times the limit and runs blow up within
50 steps), and runs of 100 000 steps with small cut cells stay flat on CPU and
GPU. 3-D only, out of the PML; the CPU engine and both GPU paths (its own
small kernels; scenes without conformal metal run the same kernels as
before). With a conductivity, see "Conformal metal with a conductivity"
below.

Errors against cell size (RTX PRO 6000; staircase / conformal at Courant
0.99 / conformal at 0.5, which takes twice the steps):

| Case (cells per radius) | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| cylinder cavity TM010 | -8.0 / -3.5 / -0.65 % | -3.8 / -1.5 / -0.18 % | -1.9 / -0.77 / -0.076 % | -0.95 / -0.38 / -0.030 % |
| circular waveguide TE11 cutoff | -10 / -5.4 / -0.38 % | -7.0 / -2.6 / -0.15 % | -3.5 / -1.3 / -0.061 % | -1.8 / -0.65 / -0.030 % |
| PEC sphere, total scattering (Mie), worst of 5 frequencies | 3.8 / 7.1 / 1.9 % | 2.7 / 3.5 / 0.40 % | 1.3 / 1.8 / 0.059 % | |
| PEC sphere, backscattering (Mie), rms of 5 frequencies | 28 / 17 / 4.6 % | 17 / 8.4 / 1.3 % | 9.6 / 3.9 / 0.41 % | |

The staircase alone at Courant 0.5 (laptop CPU) is no better than at 0.99:
cylinder cavity TM010 -3.8 / -1.9 % and sphere backscattering 17 / 9.5 % rms
at 10 / 20 cells, so the gain at 0.5 is the conformal surface, which the
smaller step lets keep more of its true face areas. At Courant 0.99 the
conformal surface gains a factor of about 2.5 over the staircase and stays
first order; at 0.5 it gains 10 to 25 and converges at order 1.4 to 2.5 over
this range (`benchmarks/rf/conformal.py`). For accuracy-critical curved metal
set `courant=0.5`: it doubles the number of steps (and the run time) and
leaves the cells as they are.

**Finite conductivity.** The surface of a `Metal` with a conductivity carries
the surface impedance of a thick metal, `E_t = Z_s J_s` with
`Z_s = (1 - i) sqrt(w mu0 / (2 sigma))`; a `MetalSheet` with a conductivity
and a thickness carries `Z_s coth(gamma t)`, the impedance of a layer of
thickness `t` whose current flows on its side facing the field (it tends to
the sheet resistance `1 / (sigma t)` below the skin depth). The impedance is
fitted over the band of the sources (or `band=(f_lo, f_hi)`) by a ladder of
resistors and inductors (four poles per decade, fit error below 1.5 %) and
advanced with the trapezoidal rule (the bilinear map, which keeps the passive
ladder passive); it runs through the zero-thickness sheet update of the CPU and
GPU engines. The pole factors of the update are put on an exact grid so that
their coefficients are exact in single precision: rounded independently, they
moved the root at 1 of a slow pole just outside the unit circle, and a copper
cavity gained energy after about 700 000 steps. Long runs of 2 000 000 steps
now stay flat (`benchmarks/rf/sibc_long.py`, and a 1 200 000-step test in
`cargo test`). Its cost is the surface nodes only: about ten poles, two words
of state per pole and node. A strip that carries equal currents on both faces
loses twice as much in the sheet model as in reality; model such a conductor
as a body when its loss matters.

**Cells against the skin depth.** The surface impedance stands for
everything inside a metal body, so the H samples inside it are held at zero
(those between two cells of the metal with a surface sample on their rim;
faces in a PML are left free). Left free, they were updated from the
surface samples, and the first cell inside acted as an inductance `mu0 d` in
parallel with the surface impedance (`d` the cell normal to the face): a
face kept the fraction `1 / ((1 + r)^2 + r^2)` of its loss, `r = delta / (2
d)`, `delta` the skin depth: copper at 10 GHz (`delta` = 0.66 um) lost 0.7 %
too little with 0.1 mm cells, and a parallel-plate line of 1e5 S/m at
10 GHz (`delta` = 16 um) 7, 14 and 26 % with 0.2, 0.1 and 0.05 mm cells. With
the samples held, that line's attenuation is within 0.2, 0.5 and 0.7 % of
the exact value at the three cells (double precision; in single precision
within 0.6 % at 0.2 and 0.1 mm on the CPU and on one RTX PRO 6000, fused and
split kernels, while at 0.05 mm, 600 cells per wavelength, the
single-precision run shows 4 to 9 % of that attenuation on a lossless line
too), and the copper cavity's Q now converges to the value its fitted
surface resistance gives as the cells shrink, where the shunt made it drift
away (`benchmarks/rf/README.md`). The cost is a few short
launches per step for the held samples (GPU) on scenes with such bodies; on
the fused GPU path the E samples next to them are corrected after the step
kernel, as for conformal metal.

**Corners and steps.** A surface sample with outward faces on two sides,
one across each of the other two axes (a convex corner of a body, or a step
of a staircased curved surface), carries its current across the chord of
the step, `sqrt(d_u^2 + d_v^2)` wide, as `rf.tem_mode` counts it (below),
not along its two faces (`d_u + d_v`, before; `LIGHTSIM_RF_BREAK=sibc_corner`
brings that back in a build with the cargo feature `break-switches`). Along the faces, the current of a staircased curve spread
over a path up to 41 % longer than the curve and the loss fell with it, at
any cell size: the Q of a copper cylinder cavity (TM010, curved wall) was
24 % high at 10 to 80 cells per radius; with the chord it is 2.0 % high at 10
and 0.7 % at 20 (`rf_cylinder_cavity_q`). A square coaxial line, whose inner
conductor has four right-angled corners, now loses within 1.2 % of
`rf.tem_mode`'s value on the same grid at 10 and 20 cells per inner half side
(4 to 6 % less before). Both converge slowly to the exact loss (Wheeler's
incremental inductance: the derivative of Z0 when every wall recedes),
because the field at a convex corner is singular (`|H|^2 ~ r^(-2/3)`): the
port mode is 7.5, 6.0, 4.8, 3.8 and 3.0 % low at 10 to 160 cells per half
side (order 1/3; counting a corner as its two faces it was 13 to 5 % low).
Refine the mesh at sharp convex edges when their loss matters, or round
them. Rectangular cavities and plates have no such samples (their values
are unchanged).

**Conformal metal with a conductivity.** `rf.Metal(name, conductivity,
conformal=True)` puts the surface impedance on the cut surface itself. In
Faraday's law on the free part of a cut face (the Dey-Mittra update above)
the boundary also runs along the metal, on the chord of the face, where the
tangential E of a good conductor is `Z_s J_s` instead of zero. The face's
own H is the part `sin(theta)` of the tangential H that crosses the chord
(`theta` between the face's normal and the surface's), so the chord adds
`W Z_s H` to the face's update with `W = L_c / sin(theta)` (`L_c` the
chord's length; `sin(theta)` measured on the geometry and floored at 0.35).
Summed over the faces of the three components that a piece of surface
crosses, the loss is `R_s |H_t|^2` per unit area of the true surface: a
curved conductor carries its current on the curve, not on a staircase. The
impedance is the metal's fitted ladder (as above), advanced on each face
with the trapezoidal rule: passive, and a static field keeps its value
exactly. Edges in the metal or on its surface are held, as for a perfect
conductor, and nothing inside the metal is updated. The CPU engine and both
GPU paths (two more small kernels of the conformal PTX); a scene without
such metal runs as before.

Against closed forms (one RTX PRO 6000; the line at 1e5 S/m, against the
first-order attenuation, which the internal inductance of the surface
impedance makes 0.7 % higher than the exact one; the cavity copper;
`benchmarks/rf/README.md`):

| Quantity (cells per radius) | staircase | conformal, Courant 0.99 | conformal, Courant 0.5 |
|---|---|---|---|
| coaxial line, conductor attenuation at 10 GHz (8 / 16) | -22 / -24 % | -5.8 / -1.2 % | -3.2 / -2.1 % |
| cylinder cavity TM010, Q of the curved wall (10 / 20 / 40 / 80) | +2.0 / +0.7 / +0.3 / +0.3 % | -4.0 / -3.9 / -4.1 / -3.1 % | +0.8 / -0.7 / -0.4 / -0.2 % |

(The staircase column has the chord rule of "Corners and steps" above;
before it, the line lost 35 % too little and the cavity's Q was 24 % high.
From 40 cells on the staircased cavity settles at +0.35 %, about what the
fitted ladder's surface resistance is off: the rectangular copper cavity's
converges to +0.043 %, its fit 0.034 % low. At 1e4 S/m, whose skin depth
of 50 um is comparable to these cells, the conformal line loses 2 to 3 %
less and the staircased line much less, decreasing with the cells: not
understood yet.) It converges at first order. What remains comes from the fields on the cut
faces next to the metal, which the conformal update has only to first order:
where the stability rule raises the area of small cut faces, at Courant 0.99,
the H on raised faces is too small and on their neighbours too large, and a
face nearly parallel to the surface (small `sin(theta)`) holds mostly that
error, hence the floor on `sin(theta)` (with ideal fields the floor would
give up 0.45 % of a circle's loss). For the loss of curved metal set
`courant=0.5` (as for its frequencies). The Q of a copper can whose flat
caps lie on node planes is 0.1 to 9 % high at 10 to 40 cells (staircase and
conformal alike, converging): where a cap meets the curved
wall, the cut face's free part is taken as a triangle (the surface walk sees
no corner on an edge that lies in the metal), a limitation of the conformal
geometry for perfect conductors too. Long runs of 2 000 000 steps (a copper
can and a coaxial line with cut faces of every size, broadband pulses, Courant
0.99 and 0.5) stay flat on the CPU and on the GPU (fused, split), and GPU and
CPU agree to 0.7 to 2e-5 of the peak field.

**Lossy dielectrics.** A medium with a conductivity (the way to give a
substrate its loss tangent, `sigma = 2 pi f eps0 eps_r tan(delta)`) is
sub-pixel smoothed like the same medium without it when its loss tangent at
the sources' centre frequency is at most 1 (`rf.tem_mode`: at the frequency
it is given): a voxel at a face takes the anisotropic average of the complex
permittivity `eps + i sigma / (w eps0)` at that frequency, its real part as
the permittivity and its imaginary part as the conductivity, so the
conductivity is averaged by the rule that averages the permittivity, and a
voxel that no lossy medium reaches is computed exactly as before. Giving a
substrate a loss tangent therefore no longer moves its faces: the port mode
of a microstrip at 16 cells per substrate height keeps eps_eff 1.890886 with
tan(delta) = 0.0009 and with 0.01 (lossless 1.890886; when conductive media
were staircased, 1.874741 with either); the microstrip of `rf_line_loss`
(32 cells per height) has its dielectric loss within 6e-5 of the exact
first-order value (0.52 % below it when the substrate's faces were
staircased). A larger conductivity (a conductor, a resistive film) stays
staircased.

**Small loss tangents in single precision.** The update of a conductive
sample keeps `ca = (1 - f) / (1 + f)` with `f = sigma dt / (2 eps0 eps) =
pi tan(delta) / N`, `N` the time steps per period. In single precision `ca`,
about `1 - 2 f`, is rounded to the spacing of the numbers just below 1
(6e-8), so the loss of a medium can be off by up to `3e-8 / (2 f) = 4.7e-9 N
/ tan(delta)` of itself (a fixed error of either sign for each medium; the
phase is not affected). It matters when `N / tan(delta)` passes about 2e5
(0.1 %) or 2e6 (1 %); on a uniform cubic grid at the default Courant factor
`N` is about `1.75 lambda0 / h`, so the 1 % mark is at `(lambda0 / h) /
tan(delta)` = 1.2e6. tan(delta) = 1e-3 at 10 GHz is off by up to 0.25 % with
0.1 mm cells and 2.5 % with 10 um cells. The losses of `rf.tem_mode` are not
affected (it reads the conductivities from a plan with all of them scaled
up), and neither is the double-precision build (CPU engine). This is
arithmetic, not measured.

**Curved metal** is staircased unless it is conformal. The node rule above
keeps the fields of a line consistent (the TEM wave of a staircased coaxial
line travels at exactly `c`), but a curved surface lies up to a cell inside
its true position: the impedance of a coaxial line with 8 cells across the
inner radius is 6 % high, and the backscattering of a sphere with 10 cells
per radius is off by up to 30 % at single frequencies, though its total
scattering is within 3 %. Its conductor loss: a staircased cylinder cavity's
Q is within 2 % at 10 cells per radius (the chord rule), but a staircased
coaxial line still loses about 22 % too little at 8 and 16 cells per inner
radius. Refine the mesh near curved metal or make it conformal; the
convergence tables are in `benchmarks/rf/README.md`.

## Lumped ports

`rf.LumpedPort(name, min, max, axis, freqs, signal=...)` is a voltage source
of open-circuit voltage `amplitude * signal(t)` in series with `resistance`
(default 50 ohm) across the gap `[min, max]` along `axis`. The gap is a line
(both transverse extents zero), a sheet of parallel lines (a microstrip feed)
or a block; the conductors should end on the node planes at `min[axis]` and
`max[axis]`. A port with `excite=False` is a matched load that is measured
too.

| Result (`rf.port(res, name)`) | Meaning |
|---|---|
| `v` | `V = -int E . dl` from the negative to the positive terminal (`max[axis]` for `direction="+"`) |
| `i` | the current that leaves the positive terminal, from the circulation of H around the middle row of the gap |
| `z` | input impedance `V / I` |
| `a`, `b`, `s11` | power waves `(V +- R I) / (2 sqrt R)` and `b / a` |
| `vswr` | `(1 + |S11|) / (1 - |S11|)` |
| `accepted_power`, `incident_power` | `Re(V I*) / 2` and `|a|^2 / 2` |

The source is part of the E update (a conductivity on the gap's edges, updated
semi-implicitly, stable for any resistance, and a source current); V and I are
recorded by frequency-domain monitors that correct the half time step between
E and H. `rf.s_matrix(sim)` runs one simulation per port and returns the
N x N scattering matrix.

A half-wave dipole with a 50-ohm port (a coarse mesh: the validated setup is
the one of the `rf_dipole` case, 5 mm and finer):

```python
import numpy as np

import lightsim as ls
from lightsim import rf

sim = ls.Simulation(min=[-0.15, -0.15, -0.2], max=[0.15, 0.15, 0.2], mesh=ls.UniformMesh(10e-3), run_time=15e-9)
sim.add_medium(rf.Metal("wire"))
sim.add_structure(ls.Box([0, 0, -0.075], [0, 0, -0.01]), "wire")   # one line of metal edges
sim.add_structure(ls.Box([0, 0, 0.01], [0, 0, 0.075]), "wire")
freqs = np.linspace(0.8e9, 1.1e9, 13)
sim.add_port(rf.LumpedPort("feed", [0, 0, -0.01], [0, 0, 0.01], "z", freqs, signal=ls.GaussianPulse(0.95e9, 0.6e9)))
sim.add_monitor(ls.FarFieldMonitor("ff", [-0.1, -0.1, -0.15], [0.1, 0.1, 0.15], [0.95e9], np.linspace(0.0, np.pi, 19), [0.0]))
res = sim.run(device="cpu")
p = rf.port(res, "feed")
print("Z (R + jX) at 0.8, 0.875, 0.95, 1.025, 1.1 GHz:", np.round(np.conj(p["z"][::3]), 1))
print("|S11| min:", round(float(np.abs(p["s11"]).min()), 3))
print("directivity, efficiency:", rf.antenna(res, "ff")["max_directivity"], rf.radiation_efficiency(res, "ff"))
```

A wire of one line of metal edges has the equivalent radius `0.197 h` (from a
static solve on the grid), so its radius shrinks with the mesh step; for a
thicker wire use a box or cylinder several cells across.

## Antenna quantities

With exactly one excited port, every far-field monitor gets antenna
quantities (`rf.antenna(res, monitor)`, arrays over `(freq, theta, phi)`):

| Quantity | Definition |
|---|---|
| `directivity` | `4 pi U / P_rad`, `P_rad` the power through the far-field box |
| `gain` | `4 pi U / P_accepted` |
| `realized_gain` | `4 pi U / P_incident = (1 - |S11|^2) gain` |
| `radiation_efficiency` | `P_rad / P_accepted` |
| `gain_theta`, `gain_phi`, `gain_rhcp`, `gain_lhcp` | partial gains of the polarisation components (IEEE circular senses) |
| `axial_ratio` | `(|E_R| + |E_L|) / ||E_R| - |E_L||`: 1 circular, infinite linear |

`rf.co_cross(res, monitor, reference="x")` gives Ludwig-3 co- and cross-polar
fields, `rf.radar_cross_section(res, monitor, source)` the radar cross section
`4 pi U / I_inc` for a plane-wave or TFSF source (the far-field box outside
the TFSF box). The command-line program writes the same entries (`ports`,
`antenna`) into its result file.

## Patch antennas and printed circuits

Printed metal is a set of `MetalSheet`s on a substrate box; a probe feed is a
lumped port through the substrate from the ground to the patch:

```python
eps_r, h = 3.38, 1.524e-3
W, L = 41.4e-3, 32.9e-3                      # a 2.4 GHz patch on a 1.524 mm substrate
sim = ls.Simulation(min=[-0.05, -0.05, 0], max=[0.05, 0.05, 0.03], mesh=ls.UniformMesh([1e-3, 1e-3, h / 2]), run_time=1e-9)
sim.set_boundaries(z=[ls.PML(12), ls.PML(12)])
sim.add_structure(ls.Box([-0.04, -0.04, 0], [0.04, 0.04, h]), ls.Medium("substrate", eps=eps_r))
sim.add_metal_sheet(rf.MetalSheet("z", 0.0, min=[-0.04, -0.04, 0], max=[0.04, 0.04, 0]))           # ground
sim.add_metal_sheet(rf.MetalSheet("z", h, min=[-W / 2, -L / 2, h], max=[W / 2, L / 2, h]))          # patch
sim.add_port(rf.LumpedPort("probe", [-0.006, 0, 0], [-0.006, 0, h], "z", np.linspace(2e9, 3e9, 51), signal=ls.GaussianPulse(2.5e9, 1e9)))
print("dt, steps:", sim.time_info())        # a converged run needs about 30 ns of ring-down
res = sim.run(device="cpu")
```

Copper traces take `conductivity=rf.COPPER, thickness=35e-6`. The ground of a
large board can also be a PEC domain face (`ls.PEC_WALL`).

Draw metal that is one piece as one sheet: a feed line and its patch as two
rectangles that only touch are not joined (an edge is metal when both of its
nodes lie inside one sheet, and the thirds rule leaves no node on the shared
side), so the line ends a cell short of the patch. Give the outline as a
polygon (`rf.MetalSheet("z", h, polygon=[...])`). The geometry mesh puts the
thirds-rule lines at the edges of rectangular sheets but not at the inner
edges of a polygon (the sides of the feed line); `benchmarks/rf/patch_antenna.py`
meshes the patch and line as two rectangles and simulates the polygon on
those lines.

**A measured patch.** The microstrip-fed patch of Sheen, Ali, Abouzahra and
Kong (IEEE MTT 38, 849, 1990: 12.45 mm by 16.0 mm on RT/duroid 5880,
eps_r 2.2, 0.794 mm, a 2.46 mm line 2.09 mm from the patch's edge) was built
and measured with a network analyser up to 13.5 GHz in the open-access
dissertation of L. E. C. Cavalcante (IFPB, 2015, section 7.4, figure 7.7);
the measured curve is digitised from that figure
(`benchmarks/rf/results/patch_measured.json`, 0.02 GHz per pixel). The
model: zero-thickness perfect metal, a PEC ground wall, a 20 mm line with a
50-ohm lumped port at its start, stopped at 1e-7 of the peak field energy
(`benchmarks/rf/patch_antenna.py`; one RTX PRO 6000):

| Geometry mesh (cells per wavelength at 14 GHz) | Cells | Resonance | Min \|S11\| | -10 dB band | Run |
|---|---|---|---|---|---|
| 20 | 57 936 | 7.6010 GHz | -20.7 dB | 7.495-7.708 GHz | 1.8 s |
| 40 | 388 416 | 7.6054 GHz | -21.3 dB | 7.499-7.714 GHz | 2.1 s |
| 80 | 2.93 M | 7.6035 GHz | -21.1 dB | 7.496-7.713 GHz | 8.8 s |
| 160 | 22.6 M | 7.6010 GHz | -20.9 dB | 7.493-7.710 GHz | 59.6 s |
| measured (Cavalcante 2015) | | 7.54 GHz | -23.7 dB | 7.36-7.76 GHz | |

The resonance is converged to 0.06 % and lies 0.8 % above the measurement.
The laminate's permittivity tolerance (2.20 +- 0.02, the data sheet in the
dissertation's appendix) moves it by -0.41 / +0.44 % (eps_r 2.22 / 2.18) and
reading the figure adds +-0.3 %; the dissertation's own MoM simulation
(Ansys Designer) gives 7.62 GHz. Copper of 35 um (sheets with their surface
impedance) moves it by -0.03 % and deepens the dip to -21.8 dB. The measured
band is twice as wide as the lossless model's: the substrate and copper loss,
the connector and the hand-etched board are not in the model. On the same
mesh lines openEMS gives 7.5991, 7.6024 and 7.5995 GHz (20, 40, 80;
-21.1 to -22.0 dB): 0.03 to 0.05 % from lightsim, in 99, 118 and 301 s on 64
cores of a Threadripper 9980X against lightsim's 1.8, 2.1 and 8.8 s on one
RTX PRO 6000. GPU against CPU (20): S11 within 6e-7.

## Transmission-line ports

`rf.tem_mode(sim, axis, position, min, max, signal_point, freq)` solves the
quasi-static mode of a line with conductors (coaxial, microstrip, stripline,
coplanar) on a plane of the simulation's own grid, with its conductors and
sub-pixel-smoothed permittivity: the signal conductor (the one at
`signal_point`) at 1 V, every other conductor at 0. It returns `z0` (from the
stored energy at 1 V and the phase velocity, `Z0 = 1 / (c sqrt(C C0))`: the
power-voltage definition, equal here to the power-current and voltage-current
ones), `neff`, the capacitance and inductance per metre, and a unit-power
`profile` for `ModeSource` and `ModeMonitor`, whose port voltage is
`v_per_amplitude`. `rf.waveguide_mode(sim, axis, position, min, max, freq, m, n)`
gives the TE_mn mode of a rectangular metal waveguide whose walls are the
faces of the box. The box may reach the faces of the domain: the E samples
on a high face, which the simulation does not store, take the permittivity
and conductivity of their image inside (across a periodic face the sample at
the low face, at a PMC or absorbing face the one a cell inside), so a
dielectric that reaches such a face keeps its last column (a stripline whose
box spans its whole periodic width: Z0 exact, was 0.34 % high).

A coplanar waveguide on alumina:

```python
s, g, t_sub = 0.5e-3, 0.3e-3, 0.635e-3        # strip, gaps, substrate
cpw = ls.Simulation(min=[0, -3e-3, 0], max=[0.2e-3, 3e-3, 3e-3], mesh=ls.UniformMesh([0.05e-3, 0.05e-3, 0.0635e-3]), run_time=1e-12)
cpw.set_boundaries(x=ls.PERIODIC, y=ls.PMC_WALL, z=ls.PMC_WALL)
cpw.add_structure(ls.Box([-1, -1, 0], [1, 1, t_sub]), ls.Medium("alumina", eps=9.8))
for lo, hi in ((-3e-3, -s / 2 - g), (-s / 2, s / 2), (s / 2 + g, 3e-3)):
    cpw.add_metal_sheet(rf.MetalSheet("z", t_sub, min=[-1, lo, t_sub], max=[1, hi, t_sub]))
m = rf.tem_mode(cpw, "x", 0.1e-3, [0, -3e-3, 0], [0, 3e-3, 3e-3], [0, 0, t_sub], 10e9)
print(f"Z0 = {m['z0']:.1f} ohm, microwave index = {m['neff']:.3f}")
```

The quasi-static mode and the FDTD agree: on the coplanar line of the lithium
tantalate modulator in `benchmarks/electro_optic` (0.8 um electrodes, 6 um
gaps, LiTaO3 on oxide and silicon), the FDTD run's Z0 is within 0.04 % of
`rf.tem_mode` on the same grid and its microwave index within 0.15 % from 50
to 100 GHz, and `rf.tem_mode` converges to the electro-optic pipeline's 2-D
finite-element values (44.88 ohm, 2.167: extrapolated, 0.03 % and 0.1 %
away; `benchmarks/rf/cpw_line.py`). On the same mesh lines openEMS's Z0 is
1.8 % (coarse) and 1.4 % (finer) lower and its index about 1.8 % higher:
both codes approach the finite-element values as the mesh is refined, and the
remaining difference is probably the averaging of the thin, high-permittivity
film at its faces.

**Losses.** `rf.tem_mode(..., conductivity=sigma)` adds the loss of the
conductors (every conductor and grounded wall of conductivity `sigma`) and,
always, the loss of conductive media (a loss tangent as
`sigma = 2 pi f eps0 eps_r tan(delta)`), both to first order (the
perturbation method): `resistance` and `conductance` per metre,
`alpha_conductor = R / (2 Z0)` and `alpha_dielectric = G Z0 / 2` (Np/m), and
from `Z' = R (1 - i) - i w L`, `Y' = G - i w C` the attenuation `alpha`, the
phase constant `beta` and the complex impedance `z0_complex` (lightsim's
convention). `G` integrates the conductivity over the field of the solve; `R`
is the surface resistance times the integral of the squared surface charge of
the vacuum solve over the conductor surfaces (the surface current of a
quasi-TEM wave is the phase velocity times that charge), a staircase step
counted as its chord. The mode itself is solved with perfect conductors, also
when the metals of the simulation have a conductivity. Against closed forms:
a stripline of infinite width is exact (3e-8); a coaxial line converges at
first order (conductor loss -6.5 / -3.2 / -1.5 % at 16 / 32 / 64 cells per
inner radius, dielectric loss -3.1 / -1.7 / -0.8 %, the dielectric's face on
the outer conductor smoothed as without loss); a microstrip with a strip
1/8 of the substrate thick is within 1.3 % of Pucel, Masse and Hartwig
(1968) at 16 to 64 cells per substrate height and its dielectric loss within
6e-5 of the exact first-order value. A zero-thickness strip has no finite
conductor loss: the charge at its edge grows as the cells shrink and its loss
with it (like `log(1 / h)`); give a strip whose loss matters a thickness of a
few cells. In the FDTD run (one RTX PRO 6000) the dielectric loss of a square
coaxial line is within 0.15 % of `alpha_dielectric` at 10 and 14 GHz, the
conductor loss of a parallel-plate line within 0.5 % of `alpha_conductor` (it
is exact there), and that of the square coaxial line 4 to 6 % under it (the
difference sits at the inner conductor's corners; `benchmarks/rf/README.md`).

**Field per volt** (for electro-optic modulators): record the field with a
`DFTMonitor` and divide by the port voltage. With a lumped port,
`rf.field_per_volt(res, monitor, port, comp)` divides one component on its
Yee positions, and `rf.fields(res, monitor, port, freq_index, sim=sim)`
returns the three components averaged to the grid nodes of the box,
`{"x", "y", "z", "freq", "Ex", "Ey", "Ez", "Ex_im", "Ey_im", "Ez_im"}` in V/m
per volt; with a mode source, the voltage of the forward wave is
`a_plus(f) * v_per_amplitude` from a `ModeMonitor` on the same profile.

**Receiving antennas.** Run the antenna with its port as a load
(`excite=False`) under a plane wave or a TFSF source; with its input
impedance from a transmitting run, `rf.open_circuit_voltage(res, port, z)`
gives `V_oc = V - Z I` per frequency (for a unit incident field when the
source has amplitude 1 V/m, divided by the source spectrum).

## Time step and cost

The time step is the Courant limit of the smallest cell (0.99 of it): on a
uniform grid `dt = 0.99 h / (c sqrt 3)`, 1.9 ps for a 1 mm cell. A wave at
frequency `f` then takes `1 / (f dt)` steps per period: 525 steps at 1 GHz
for 1 mm cells, many more than accuracy needs, so the run time of an
antenna is set by its ring-down (tens of periods) and by the smallest cell. A
thin trace or a narrow gap meshed with small cells in a large domain makes
every step shorter; use a graded mesh (`ExplicitMesh`) that is fine only
where the metal needs it. Neither the ports nor the metals lower the step.

The half-wave dipole above at a 1.25 mm step (24.0 million cells, 2.38 ps,
10 491 steps) runs in 10.9 s on one RTX PRO 6000 Blackwell (23 Gcells/s) and
in 82.8 s on a GB10 (3.0 Gcells/s); see `benchmarks/rf/README.md` for the
records and the two-card run.

## Gradients with metal

The gradient engines of [inverse design](../modules/invdes.md) and
[autodiff](../modules/autodiff.md) (the S-matrix session, `GradientSession`,
and reverse mode) differentiate with respect to the permittivity of design
regions. Of the RF features they run with perfect conductors: `rf.Metal`
bodies without a conductivity (staircased) and perfect `rf.MetalSheet`s,
whose held edges are fixed constraints of the update, plus lossy
dielectrics. They refuse:

* conformal metal (`conformal=True`, with or without a conductivity): its
  cut faces are an extra correction pass that neither the adjoint runs nor
  reverse mode carry;
* metal bodies with a conductivity (`rf.Metal(name, conductivity)`): the
  surface impedance's ladder state and the held H samples inside the body;
* zero-thickness `Sheet`s (their surface polarization; see the sessions'
  error message).

Lumped ports and lossy `rf.MetalSheet`s are not refused but have no gradient
check yet: treat their gradients as untested.

What adjoint support for surface-impedance metal would need (not built):

* S-matrix session. The adjoint run of a reciprocal, linear, time-invariant
  structure is an ordinary forward run with the adjoint source, so it needs
  no new update, only the proof that the discrete update with the metal is
  its own transpose in the energy inner product. The pieces are: the
  surface rows (a passive admittance on each surface E sample, a diagonal
  term: symmetric), the held H samples (a projection: symmetric), the
  conformal faces (diagonal H mass from the raised areas, the Dey-Mittra
  weights `l_e` used alike in the H update and, through the dual lengths,
  in the E update: symmetric) and their impedance (a diagonal load on H:
  symmetric). Then lift the refusal, keep design regions clear of the metal
  (the permittivity gradient formula does not change), and check the
  gradient against finite differences on a lossy case (the Q of a copper
  cavity with a dielectric post as the design, the S21 of a filter with
  copper walls), on CPU and both GPU paths.
* Reverse mode (exact backward stepping from the final fields). Every
  surface update is invertible (the trapezoidal ladder: `H_o` from `H_new`
  and the pole states; the sheet rows likewise), but a lossy update run
  backwards amplifies its own round-off, as the PML does: the surface
  states would be recorded at checkpoints (as reverse mode records the PML)
  and the backward pass replayed from them.
* Gradients with respect to the metal itself (its conductivity: `dZ/dsigma`
  of the fitted ladder; its shape: the motion of the cut faces) are new
  derivative terms in either engine.

## Validation

`lightsim validate` runs these cases (`--case rf_` selects them); the
references are closed forms, the Mie series, Pozar's cavity Q,
Hammerstad-Jensen and a Hallen method-of-moments solution. Errors on the CPU
(Apple M1 Pro); the GPU runs (GB10, RTX PRO 6000 Blackwell, one and two
cards, fused and split kernels) pass with the same tolerances.

| Case | Quantity | Reference | Error | Tolerance |
|---|---|---|---|---|
| `rf_waveguide_te10` | beta of TE10, 8.5-11.5 GHz, WR-90 | closed form | 0.06-0.15 % | 1 % |
| | matched section |S21| / |S11| | 1 / 0 | 0.2 % / 0.003 | 1 % / 0.02 |
| `rf_pec_sphere_rcs` | scattering cross section, ka 1.15-2.31, 10 cells per radius | Mie | 0.3-3.2 % | 4 % |
| | backscattering, summed over the band | Mie | 0.8 % | 5 % |
| `rf_cavity_resonances` | TE101, TE102, TE201 | closed form / Yee lattice | 0.02-0.14 % / 3e-8 | 0.3 % / 1e-5 |
| `rf_copper_cavity_q` | Q of TE101 with copper walls (7707) | Pozar 6.46 | 0.05 % | 5 % |
| `rf_cylinder_cavity_q` | Q of TM010 of a copper cylinder (curved wall, 10 cells per radius): staircase / conformal at Courant 0.5 | a / delta (15963) | 2.0 % / 0.77 % | 5 % / 3 % |
| `rf_coax_line` | Z0 of the port mode (Richardson, 16 and 32 cells per radius) | closed form | 0.5 % | 1 % |
| | V / I of the travelling wave | port-mode Z0 | 0.002-0.013 % | 0.5 % |
| `rf_microstrip` | Z0, eps_eff (12 cells per substrate height) | Hammerstad-Jensen | 1.3 %, 0.6 % | 2 %, 1 % |
| `rf_line_loss` | stripline of infinite width: Z0, conductor and dielectric attenuation | closed forms (exact on the grid) | 3e-8 | 1e-6, 1e-6, 1e-4 |
| | coax (32 cells per inner radius): conductor, dielectric attenuation | closed forms | 3.2 %, 1.7 % | 5 %, 2 % |
| | microstrip, strip h/8 thick: conductor attenuation; dielectric attenuation | Pucel-Masse-Hartwig; d eps_eff / d eps_r | 0.14 %; 6e-5 | 5 %; 1 % |
| `rf_dipole` | resonance, 5 mm step | Hallen MoM | 3.3 % (end effect) | 4 % |
| | R at resonance | Hallen MoM | 1.8 % | 5 % |
| | directivity, pattern at 30 and 60 degrees | MoM current | 0.01 %, 0.5 %, 0.1 % | 1 %, 2 % |
| | radiated / accepted power, 0.8-1.1 GHz | 1 (lossless) | 4e-6 | 5e-3 |
| | monopole on a ground plane | half the dipole | 4e-7 | 1 % |

Two such dipoles 0.16 m apart (half a wavelength at 0.937 GHz), driven in
phase, have 3.934 (5.95 dBi) broadside at 1.25 mm cells on one RTX PRO 6000;
their gain over one element is within 0.06 % of the array factor's, and both
directivities lie within 0.8 % of the closed form of sinusoidal currents,
converging at first order (`benchmarks/rf/dipole_array.py`).

On the same mesh, openEMS (an independent FDTD code) gives a microstrip
line's Z0 and eps_eff within 0.07 % of lightsim's at 2 to 10 GHz (both from
V and I on three planes; `benchmarks/rf/microstrip_line.py`), the measured
patch's resonance within 0.05 % (above), and the dipole's
resonance within 0.01 % and its resistance within 0.2 % of lightsim's (at
1.25 mm: 0.9433 GHz and 71.85 ohm in both; openEMS took 141 s on a 64-core
Threadripper 9980X, lightsim 10.9 s on one RTX PRO 6000 and 6.1 s on two).
Against NEC2 (nec2c, 61 segments) the dipole's resonance converges at first
order with the step (2.6, 1.4 and 0.7 % low at 5, 2.5 and 1.25 mm; the wire is
electrically about one cell long too long at each end), and its resistance at
resonance agrees within 1 %. Each case fails when the implementation is
deliberately broken (the port current without its half-step phase, the port
conductance doubled, half-open metal bodies, the wrong surface resistance):
see `benchmarks/rf/README.md`.
