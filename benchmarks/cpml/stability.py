"""Long runs with CPML: the field energy must not grow once the sources stop.

    PYTHONPATH=python python3 benchmarks/cpml/stability.py --device cpu|cuda:0 [--steps 3000000]
        [--cases uniform,graded,sliver] [--variants 3d] [--alpha-floor default|0|X] --out results/....jsonl

The meshes are those of ``benchmarks/mesh/cfl.py`` (cells of 50 nm):
``uniform`` (10 x 10 x 9 cells), ``graded`` (two cells of h, then cells
growing by 2 up to 512 h, 256 h and 128 h along x, y, z) and ``sliver``
(a cell of 0.05 h between cells of h, which sets a time step 20 times
below that of the other cells). Two dipole pulses near the centre reach the
top of the grid's band and DC (exp(-0.5) and exp(-0.8) of their peaks), so
they leave charges and a static field behind; the default time step
(Courant 0.99 of the smallest cells).

Variants: ``3d`` (CPML on all six faces), ``x_low`` (CPML on the low x face
only, PEC walls elsewhere), ``2d`` (the x-y plane of the mesh, z invariant,
both polarisations), ``plane`` (a plane-wave pulse along x, CPML on the x
faces, periodic y and z), ``cw`` (the two dipoles as continuous waves at
0.05 and 0.07 of the Nyquist frequency; the measure is then the energy late
against the energy after the turn-on). ``--alpha-floor 0`` runs the classic
CPML (``PML(alpha_floor=0)``, the coefficients of lightsim before the shift).

Each row: ``growth`` = the largest energy over the last 10 % of the run
divided by the largest over 5-15 % (after the sources), and the energy at
fractions of the run over that value.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mesh"))
import cfl  # noqa: E402

UM = 1e-6
MESHES = {"uniform": "uniform", "graded": "graded 2.0", "sliver": "sliver 0.05 between 1"}
FRACTIONS = [0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.9, 1.0]


def build(mesh, variant, steps, alpha_floor):
    import lightsim as ls

    x, y, z = cfl.meshes()[MESHES[mesh]]
    sc = 0.05 * UM
    if variant == "2d":
        lo, hi = (0.0, 0.0, 0.0), (x[-1] * sc, y[-1] * sc, sc)
        sim = ls.Simulation(min=lo, max=hi, mesh=ls.ExplicitMesh(x * sc, y * sc, np.array([0.0, 1.0]) * sc), run_time=1.0, dimensions=2, invariant_axis="z")
    else:
        lo, hi = (0.0, 0.0, 0.0), (x[-1] * sc, y[-1] * sc, z[-1] * sc)
        sim = ls.Simulation(min=lo, max=hi, mesh=ls.ExplicitMesh(x * sc, y * sc, z * sc), run_time=1.0)
    p = ls.PML() if alpha_floor is None else ls.PML(alpha_floor=alpha_floor)
    if variant in ("3d", "cw"):
        sim.set_boundaries(x=(p, p), y=(p, p), z=(p, p))
    elif variant == "2d":
        sim.set_boundaries(x=(p, p), y=(p, p))
    elif variant == "x_low":
        sim.set_boundaries(x=(p, ls.PEC_WALL), y=ls.PEC_WALL, z=ls.PEC_WALL)
    elif variant == "plane":
        sim.set_boundaries(x=(p, p), y=ls.PERIODIC, z=ls.PERIODIC)
    else:
        raise SystemExit(f"unknown variant {variant}")
    dt = sim.mesh_report().dt
    fmax = 1.0 / (2.0 * dt)  # Nyquist of the time step
    c = [0.5 * (a + b) for a, b in zip(lo, hi)]
    p1 = (c[0] + 0.013 * UM, c[1] - 0.007 * UM, c[2] + (0.005 * UM if variant != "2d" else 0.0))
    p2 = (c[0] - 0.021 * UM, c[1] + 0.011 * UM, c[2] - (0.009 * UM if variant != "2d" else 0.0))
    if variant == "plane":
        sim.add_source(ls.PlaneWave(0, x[3] * sc, "+", "Ey", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
    elif variant == "cw":
        sim.add_source(ls.PointDipole(p1, "Ez", ls.ContinuousWave(0.05 * fmax, 0.01 * fmax)))
        sim.add_source(ls.PointDipole(p2, "Ex", ls.ContinuousWave(0.07 * fmax, 0.01 * fmax), name="s2"))
    else:
        sim.add_source(ls.PointDipole(p1, "Ez", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
        sim.add_source(ls.PointDipole(p2, "Ex", ls.GaussianPulse(0.45 * fmax, 0.35 * fmax), name="s2"))
    sim.add_monitor(ls.EnergyMonitor("u", lo, hi, interval=max(1, steps // 2000)))
    sim.run_time = steps * dt
    return sim, dt


def main():
    import lightsim as ls

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--cases", default="uniform,graded,sliver")
    ap.add_argument("--variants", default="3d")
    ap.add_argument("--alpha-floor", default="default")
    ap.add_argument("--label", default="", help="free text stored in each row (e.g. the kernel path)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    floor = None if a.alpha_floor == "default" else float(a.alpha_floor)
    for variant in a.variants.split(","):
        for mesh in a.cases.split(","):
            sim, dt = build(mesh, variant, a.steps, floor)
            t0 = time.time()
            res = sim.run(device=a.device)
            sec = time.time() - t0
            _, u = (np.asarray(v) for v in res.energy("u"))
            n = len(u)
            early = float(u[int(0.05 * n): int(0.15 * n)].max())
            row = dict(mesh=mesh, variant=variant, alpha_floor="default" if floor is None else floor, device=a.device, backend=res.stats.get("backend"), label=a.label,
                       precision=getattr(ls._core, "precision", "f32"), steps=int(res.stats["steps"]), dt=dt, seconds=round(sec, 1),
                       growth=float(u[int(0.9 * n):].max()) / early, at=FRACTIONS, energy_over_early=[round(float(u[int(f * n) - 1]) / early, 6) for f in FRACTIONS],
                       finite=bool(np.isfinite(u).all()), arch=platform.machine())
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
