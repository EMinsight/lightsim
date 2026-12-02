# Electro-optic pipeline: validation tables, published devices, gradients

Scripts and specs of the electro-optic chain (`crates/lightsim-eo`,
`lightsim electro-optic`, `lightsim.electro_optic`); the user guide page
`docs/guide/electro-optics.md` has the levels of theory and the tables.

| File | What | Device |
|---|---|---|
| `specs/wang2018_oe_mzm.json` | micro-MZI of Wang et al., Opt. Express 26, 1547 (2018), 2-D chain, re-solve and diagonal-only checks | CPU |
| `specs/wang2018_oe_mzm_grid3d.json` | the same with 60 um electrodes on a 14.0-million-node 3-D grid (CPU and GPU statics, same residual) | CPU or GPU (`rf.grid.device`) |
| `specs/krasnokutska2019_ring.json` | z-cut ring of Krasnokutska et al., Sci. Rep. 9, 11086 (2019), bend included | CPU |
| `published_devices.py` | the three published devices with the assumptions varied -> `results/published_devices.json` | CPU |
| `optimise_modulator.py` | V_pi L against the electrode absorption over gap, rib width and slab, adjoint gradients -> `results/optimise_modulator.json` | CPU |
| `results/gpu_*.txt`, `results/grid3d_*.json` | `lightsim validate --case eo_` and the 3-D statics on GPUs and CPUs, with the GPU processes before and after; `grid3d_python_vs_cli.json`: the same GPU solve from Python and from the command line | as named |
| `lt_modulator.py` | travelling-wave LiTaO3 modulator of C. Wang et al., arXiv:2407.16324: V_pi L, line, bandwidth, assumptions varied -> `results/lt_modulator.json` | CPU |
| `fdtd_perturbation.py` | FDTD with the Pockels-perturbed tensor (off-diagonal terms) against first-order perturbation, FEM re-solve and the finite-difference mode solver -> `results/fdtd_perturbation.json` | FDTD on GPU (RTX PRO 6000), CPU reference; mode solvers on the CPU |
| `antenna_sensor.py` | antenna-coupled field sensor: hierarchical route (coarse antenna FDTD, circuit, 3-D statics, overlap) against the direct full-wave route, three electrode lengths -> `results/antenna_sensor.json` (grids: `results/antenna_sensor_meshes.json`); `optimise_sensor.py`: gap and length of the electrodes by gradient ascent -> `results/optimise_sensor.json` | FDTD and 3-D statics on GPU (RTX PRO 6000), antenna CPU reference; 2-D FEM on the CPU |

Run (from the repository root, with the extension built):

```bash
lightsim validate --device cpu --case eo_          # the six electro-optic cases
lightsim validate --device cuda:0 --case eo_       # the FDTD one on a GPU
lightsim electro-optic benchmarks/electro_optic/specs/wang2018_oe_mzm.json
PYTHONPATH=python python3 benchmarks/electro_optic/published_devices.py
PYTHONPATH=python python3 benchmarks/electro_optic/optimise_modulator.py
PYTHONPATH=python python3 benchmarks/electro_optic/lt_modulator.py
# GPU (a CUDA build of the Python package):
PYTHONPATH=python python3 benchmarks/electro_optic/fdtd_perturbation.py --device cuda:0 --skip-fd --mesh 25e-9 --out fdtd.json
PYTHONPATH=python python3 benchmarks/electro_optic/fdtd_perturbation.py --skip-fdtd --out fd.json     # CPU part
PYTHONPATH=python python3 benchmarks/electro_optic/fdtd_perturbation.py --merge fdtd.json fd.json --out merged.json
for st in antenna "direct --le 100e-6" "statics --le 100e-6"; do   # --meshes: the grids of the recorded runs
  PYTHONPATH=python python3 benchmarks/electro_optic/antenna_sensor.py run --stage $st --device cuda:0 --run-time 1e-9 --out sensor \
    --meshes benchmarks/electro_optic/results/antenna_sensor_meshes.json
done
PYTHONPATH=python python3 benchmarks/electro_optic/antenna_sensor.py run --stage combine --les 100e-6 --out sensor
```

The validation cases compare with analytic or independent references
(index ellipsoid, full re-solves, converged 2-D statics, conformal mapping,
Owyang-Wu, finite differences); the published-device comparisons use the
materials and dimensions the papers report and list every assumption for
the dimensions they do not give.
