# Fabrication Monte Carlo

After this page you can run a Monte Carlo over fabrication on any cell
lightsim simulates: global process spreads (line width, thickness, etch
depth, sidewall angle, overlay, index), and tiny local defects (line-edge
roughness, particles, voids, residue, missing or merged elements of
arrays). You will know how samples are drawn (plain Monte Carlo, Latin
hypercube, Sobol, corners), how they run in batches on CPU cores or GPUs,
how to read the statistics, the yield against a spec, the sensitivities,
and how a long run stops early or resumes. The last section lists how each
part was checked.

`lightsim.variability` works on the geometry lightsim paints: a sample
moves polygon edges (exact offsets, with sharp or rounded corners, holes
included), changes the levels of the technology, and adds defects, before
the layout is turned into a simulation. Circuit-level Monte Carlo (spreads
of compact models in a netlist) is the [circuit solver's](../modules/circuit.md)
job; this page is the device level under it.

## A first run

A 2-D strip waveguide, its width spread by 20 nm (one standard deviation)
and its walls rough (3 nm rms, 50 nm correlation length), eight samples on
the CPU:

```python
import numpy as np
import lightsim.layout as ll
import lightsim.variability as lv

um = 1e-6
tech = ll.Technology(
    [ll.Level("box", -2.0, 2.0, "sio2"), ll.Level("clad", 0.0, 2.0, "sio2"),
     ll.Level("core", 0.0, 0.22, "si", [(1, 0)], mesh_order=1)],
    {"si": ll.Material("si", 3.476), "sio2": ll.Material("sio2", 1.444)})
wire = ll.Layout("wire", {(1, 0): [np.array([(0, -0.25), (6, -0.25), (6, 0.25), (0, 0.25)]) * um]})
ports = [{"name": "o1", "x": 0, "y": 0, "width": 0.5, "orientation": 180, "layer": [1, 0]},
         {"name": "o2", "x": 6, "y": 0, "width": 0.5, "orientation": 0, "layer": [1, 0]}]

fab = lv.Fabrication(tech, [lv.Variation("width", "core", 0.020)],
                     [lv.LineEdgeRoughness(3e-9, 50e-9)])

def metric(sp):                      # numbers of one sample's S-parameters
    s21 = sp["o2", "o1"][0]
    return {"T": abs(s21) ** 2, "phase": float(np.angle(s21))}

ev = lv.SParameterEvaluator(fab, wire, ports, metric, device="cpu", sources=["o1"],
                            is_3d=False, resolution=25, wavelengths=np.array([1.55e-6]))
mc = lv.MonteCarlo(fab, method="sobol", seed=1)
res = mc.run(ev, n=8, spec=lambda m: m["T"] > 0.99)
print(len(res.samples), round(res.summary("T")["mean"], 4), res.yield_, [round(x, 4) for x in res.yield_interval()])
print({k: round(v[0], 3) for k, v in res.sensitivities("phase").items() if k != "r2"})
```

```text
8 0.9991 1.0 [0.6756, 1.0]
{'width:core': 30.966}
```

The S-parameter evaluator builds each sample's simulations (the source
ports given) and runs the whole batch through [`lightsim.run_many`](simulation.md):
one simulation per core on the CPU, `workers` at a time per GPU with
`device="cuda:0"`, several GPUs with a list, the portable backend with
`"metal:0"` or `"vulkan:0"`.

## Process variations

A `Variation(kind, target, sigma, mean=0, distribution="normal")` is one
random process parameter. `sample.values` holds it under `"kind:target"`.

| `kind` | `target` | What a sample changes |
|---|---|---|
| `width` | level | the fabricated line width: every edge moves out by half the value (µm), as a polygon offset: corners stay sharp (`bias_join="miter"`) or round on growth (`"round"`), holes shrink as the material grows, gaps close and thin lines vanish when they should |
| `thickness` | level | the level's thickness (µm) |
| `etch_depth` | level | a partial etch deeper by the value: the level (the material left under the etch) gets thinner (µm) |
| `sidewall_angle` | level | the wall angle (degrees); 3-D runs cut sloped levels into slabs (`sidewall_slices`, 4 by default) |
| `overlay_x`, `overlay_y` | level | a shift of the level (µm) |
| `index` | material | the refractive index |

A kit's published spreads become variations with
`lv.from_tolerances(pdk.tolerances)` (see [Process design kits](pdk.md#the-technology-file-version-2));
a kit that publishes none gives none, with a warning. The width offset acts
on the level's region after its layer booleans, so a derived core (`WG -
ETCH`) moves its fabricated edges.

## Local defects

| Defect | Parameters | What it does |
|---|---|---|
| `LineEdgeRoughness` | `sigma`, `correlation_length` (m), `autocorrelation` `"exponential"` or `"gaussian"`, `sidewalls`, `levels`, `spacing`, `window` | moves every edge by a Gaussian random profile with that rms and autocorrelation. `sidewalls="independent"`: each edge its own profile along its length (the two walls of a guide uncorrelated); `"correlated"`: a random displacement field in the plane sampled at the edges, so walls closer than the correlation length move together. `window` limits the roughness to part of the cell (ports stay smooth) |
| `Particles(kind="void")` | `density` (per m²), `radius`, `radius_sigma` (log-normal), `levels` | Poisson discs removed from the level: pinholes, missing material |
| `Particles(kind="residue")` | same | discs added to the level: unetched material |
| `Particles(kind="particle")` | same, `material`, `z=(zmin, zmax)` µm | discs of their own material at their own height: dust, contamination |
| `MissingElements` | `probability`, `levels`, `min_area`, `max_area` | each element of an array (a connected shape of that size) is missing with that probability |
| `MergedElements` | same | each element is joined to its nearest neighbour by their convex hull |

Each level's defects draw from their own stream of the sample's seed: a
sample's geometry is the same on every machine and in every run.
`fab.export(sample, layout, "sample12.gds")` writes the fabricated levels of
a sample to a GDSII file (level i on layer i + 1) to look at in KLayout, and
`fab.geometry(sample, layout)` returns them as polygons.

## Sampling

| `method` | Points |
|---|---|
| `"mc"` | independent pseudo-random draws |
| `"lhs"` | Latin hypercube: each variable's range cut into n strata, one sample in each |
| `"sobol"` (default) | a scrambled Sobol sequence: the most even cover of the parameter space; best with n a power of 2 |

`mc.samples(n, start=0)` returns samples `start` to `start + n - 1`. The same
variations, method and seed always give the same samples, and for `"mc"`
and `"sobol"` sample i does not depend on how many are drawn, so a run can
be extended. `mc.corners(k=3, mode="axial")` gives the nominal process and
each variable at ±kσ in turn (`mode="all"`: every sign combination).

## Running, statistics and yield

`mc.run(evaluate, n, batch=16, spec=None, stop=None, checkpoint=None, progress=None)`
hands the samples to `evaluate` a batch at a time. `evaluate` is an
`SParameterEvaluator`, `lv.per_sample(fn)` for any function of one sample
(a mode solve, an EME run, your own model), or any function of a list of
samples that returns one dict of numbers per sample.

The result keeps streaming statistics of every metric:

| | |
|---|---|
| `res.summary("T")` | mean, standard deviation, standard error of the mean, min, 5 %, 50 %, 95 %, max |
| `res.yield_`, `res.yield_interval()` | the fraction meeting `spec` and its 95 % Wilson interval |
| `res.sensitivities("T")` | a linear fit on the parameters: the slope per unit of each and the standardised slope, with `r2` |
| `res.sensitivities("T", "sobol")` | first-order Sobol indices from the samples themselves (binned conditional means, bias-corrected) |
| `res.X`, `res.values("T")` | the parameters and the metric of every sample |

`stop=lv.StoppingRule("T", rel_stderr=0.01, min_samples=32)` ends the run
once the mean is known to 1 % (or `abs_stderr`, or `yield_halfwidth` for
the yield's interval). `checkpoint="mc.jsonl"` writes each finished sample
to a JSON-lines file; running again with the same file evaluates only the
samples not in it (the file records the process description and refuses a
different one).

## How it was checked

Each line is an automated test (`python/tests/test_variability.py`; the
Payne-Lacey and Y-branch runs are scripts in `benchmarks/variability`).

| Check | Result |
|---|---|
| (1) Width bias against closed forms: a 10 × 0.5 µm rectangle grown and shrunk by 10 to 30 nm per edge (miter: (w + 2d)(L + 2d)), and a 64-sided ring whose outer edge grows while its hole shrinks (N tan(π/N)((a_o + d)² - (a_i - d)²)) | worst relative area error 1.9e-11. Rounded growth of a 2 × 1 rectangle by 0.1: the corner discs' area πd² to 1.5e-4 (arcs in steps of at least 0.35°) |
| (2) Roughness statistics: 12 edges of 200 µm, 3 nm rms, 50 nm correlation length asked | exponential: 2.992 nm rms, correlation length (where the autocorrelation falls to 1/e) 49.7 nm; Gaussian: 2.991 nm, 49.9 nm. Correlated sidewalls: the width and centre-line spreads of a 0.5 µm guide match σ√(2(1-ρ)) and σ√((1+ρ)/2) |
| (3) Effective-index spread of a 500 × 220 nm silicon strip (finite-difference mode solver) under width σ = 10 nm and thickness σ = 5 nm, 64 Sobol samples, the widths measured on the fabricated polygons | σ(n_eff) = 2.493e-2 against the first-order 2.440e-2 from dn/dw = 1.582 /µm and dn/dt = 3.716 /µm (ratio 1.022); the regression recovers dn/dw = 1.580 and dn/dt = 3.710 |
| (4) Resonance spread of a 10 µm-radius ring (order 99, bend neglected) from the same samples | σ(λ) = 9.23 nm against λ σ(n_eff) / n_g = 9.04 nm (n_g = 4.187; ratio 1.021) |
| (5) Sidewall-roughness scattering loss, 2-D silicon slab guide 0.2 µm wide in silica, field along the walls, rough over 50 µm, independent walls, exponential autocorrelation, 32 rough guides per point, on the GPU (Apple M4 Pro through the Metal backend) | loss ∝ σ^2.006 for σ = 2 to 6 nm at 50 nm correlation length (model: σ²). Against Payne and Lacey's model (two independent walls): ratio 0.84 to 0.85 at 50 nm for every σ; over correlation lengths of 10, 25, 50, 100, 200 and 500 nm the ratios are 0.93, 0.91, 0.84, 0.76, 0.68 and 0.62: both peak at 100 nm, and the model's excess grows with the correlation length (table below) |
| (6) Samplers and seeds | Latin hypercube: one point per stratum in every variable; discrepancy of 256 points in 4-D: Sobol 1.1e-4, Latin hypercube 1.4e-3, independent 3.0e-3; the same seed gives the same values, defect seeds and fabricated polygons; sample i of `"mc"` and `"sobol"` does not depend on n |
| (6) GPU against CPU on identical samples: 8 samples of a rough 2-D guide, S-parameters through `run_many` | Metal (Apple M4 Pro) against the CPU: largest relative difference of \|S21\|² 1.7e-7, of its phase 2.1e-7 rad. |
| (7) Yield of an open-kit cell in 3-D (below) | the SiEPIC Y-branch, 16 Sobol samples on one GPU: yield 0.75 (95 % interval 0.51 to 0.90), 53 s per sample |

Payne-Lacey comparison (σ = 4 nm unless stated; ± one standard error of the ensemble mean):

| σ (nm) | correlation length (nm) | lightsim (dB/cm) | Payne-Lacey (dB/cm) | ratio |
|---|---|---|---|---|
| 2 | 50 | 22.8 | 27.0 | 0.84 ± 0.02 |
| 3 | 50 | 51.7 | 60.8 | 0.85 ± 0.03 |
| 4 | 50 | 91.3 | 108.1 | 0.84 ± 0.03 |
| 6 | 50 | 207.1 | 243.3 | 0.85 ± 0.03 |
| 4 | 10 | 26.1 | 28.1 | 0.93 ± 0.04 |
| 4 | 25 | 59.8 | 65.7 | 0.91 ± 0.04 |
| 4 | 100 | 104.0 | 136.8 | 0.76 ± 0.02 |
| 4 | 200 | 83.6 | 122.9 | 0.68 ± 0.01 |
| 4 | 500 | 41.3 | 66.9 | 0.62 ± 0.01 |

The model is first-order (the field of the smooth guide radiates from the
displaced wall, in a homogeneous cladding); the simulation counts what
leaves the guided mode over 50 µm, with the grid at 10 nm and the edges
sub-pixel averaged. The σ² law and the position of the peak agree; the
model's absolute values are 7 to 60 % higher, more so for long correlation
lengths, whose scattering goes into near-forward angles. The GPU test runs
two points over 20 µm (12 guides each) and checks the σ² law to ±0.3 in the
exponent and the ratio to within 25 %.

### The Y-branch of the SiEPIC kit

`benchmarks/variability/ybranch_yield.py` loads ubcpdk (the SiEPIC EBeam
kit, MIT licence), takes its Y-branch cell `ebeam_y_1550` as the kit ships
it, and runs it in 3-D (the kit's 10° core sidewalls as 4 slices, graded
mesh of 15 steps per wavelength, 1.50, 1.55 and 1.60 µm, one source port).
The kit publishes no tolerances, so the spreads are assumptions of the
example: width σ = 10 nm, thickness σ = 3 nm, sidewall angle σ = 1°, and
line-edge roughness of 2 nm rms with a 50 nm correlation length on the
core. The spec at 1550 nm: excess loss below 0.5 dB and imbalance within
±0.1 dB. 16 Sobol samples, two at a time on one GPU (Apple M4 Pro, Metal
backend):

| | nominal | Monte Carlo mean ± σ | 5 % to 95 % |
|---|---|---|---|
| excess loss at 1550 nm (dB) | 0.185 | 0.199 ± 0.034 | 0.164 to 0.245 |
| imbalance at 1550 nm (dB) | 0.0001 | 0.023 ± 0.086 | -0.101 to 0.155 |
| worst excess loss over the band (dB) | 0.198 | 0.212 ± 0.036 | 0.186 to 0.254 |

Yield 0.75 (12 of 16; 95 % interval 0.51 to 0.90). The imbalance comes
mostly from the roughness: the three global spreads explain 27 % of its
variance in the linear fit (r² = 0.27); the excess loss falls as the line
gets wider (-1.77 dB per µm of width). Time: 847 s for 16 samples (53 s
each): 839 s in the FDTD runs, 7 s building the samples' geometry and port
modes. The nominal device is symmetric to 1e-4 dB with the sliced
sidewalls, as it should be.

```text
python benchmarks/variability/ybranch_yield.py --device cuda:0 --n 64 --out ybranch.json
python benchmarks/variability/payne_lacey.py --device cuda:0 --out pl.json
```


## Compared with other open tools

Not run here; from the source of gplugins 2.1.5 (MIT). gplugins'
`gplugins.sax.parameter` describes process parameters for building
surrogate circuit models: `LithoParameter` dilates or erodes a layer
(shapely buffer), shifts it in x or y or rounds its corners, and
`LayerStackThickness` changes a level's thickness; samples come from its
`Parameter.sample` and `corners`. Its Meep route paints levels as
`mp.Prism` with the level's `sidewall_angle` (the source notes that
libctl has issues with slanted prisms). Neither has line-edge roughness,
particles, missing or merged elements, a Monte Carlo runner with streaming
statistics, yield, a stopping rule or checkpoints. SAX and lightsim's own
[circuit solver](../modules/circuit.md) run Monte Carlo over circuit
parameters (see the [comparison](../comparison.md)); this page feeds them
device-level spreads. Commercial tools were not run and are not compared
here.

