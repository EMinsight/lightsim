"""Multiscale mesh case: a millimetre bowtie antenna with a 5 um feed gap
driving coplanar electrodes (10 um signal, 5 um gaps, 0.8 um gold) on a
600 nm lithium niobate film on 4.7 um oxide on silicon, meshed for 100 GHz.

    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/multiscale.py [--out results/multiscale.json]

Nothing is run: the script builds each mesh and writes its report (cells,
grading, smallest step and its rule, time step, memory, and the steps and
memory of a 100 ps run), and whether the update fits in the 96 GB of one
RTX PRO 6000.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import lightsim as ls

UM, MM = 1e-6, 1e-3
F_MAX = 100e9
GPU_BYTES = 96e9


def scene(mesh, gold="gold_rf"):
    sim = ls.Simulation(min=(-1.6 * MM, -1.6 * MM, -0.6 * MM), max=(1.6 * MM, 1.6 * MM, 1.0 * MM), mesh=mesh, run_time=100e-12)
    sim.add_medium(ls.Medium("si_rf", eps=11.7))
    sim.add_medium(ls.Medium("ox_rf", eps=3.9))
    sim.add_medium(ls.Medium("ln_rf", eps=(44.0, 28.0, 28.0)))
    sim.add_medium(ls.Medium("gold_rf", eps=1.0, sigma=4.1e7))
    sim.add_structure(ls.Box((-1, -1, -1), (1, 1, -4.7 * UM)), "si_rf")
    sim.add_structure(ls.Box((-1, -1, -4.7 * UM), (1, 1, 0.0)), "ox_rf")
    sim.add_structure(ls.Box((-1, -1, 0.0), (1, 1, 0.6 * UM)), "ln_rf")
    z0, z1 = 0.6 * UM, 1.4 * UM
    g, s, w = 5 * UM, 10 * UM, 200 * UM
    # coplanar electrodes along x from the feed to x = 1.2 mm
    sim.add_structure(ls.Box((0.0, -s / 2, z0), (1.2 * MM, s / 2, z1)), gold)
    sim.add_structure(ls.Box((0.0, s / 2 + g, z0), (1.2 * MM, s / 2 + g + w, z1)), gold)
    sim.add_structure(ls.Box((0.0, -s / 2 - g - w, z0), (1.2 * MM, -s / 2 - g, z1)), gold)
    # bowtie arms along y, feed gap 5 um at the origin, 1.2 mm long, 60 degree flare
    L, half = 1.2 * MM, math.radians(30)
    for sgn in (1, -1):
        y0 = sgn * g / 2
        tip = [(-s / 2, y0), (s / 2, y0)]
        far = [(L * math.tan(half), sgn * L), (-L * math.tan(half), sgn * L)]
        sim.add_structure(ls.PolySlab(tip + far if sgn > 0 else [tip[1], tip[0], far[1], far[0]], z0, z1, axis="z"), gold)
    sim.add_source(ls.PointDipole((0.0, 0.0, 1.0 * UM), "Ey", ls.GaussianPulse(50e9, 40e9)))
    return sim


MESHES = {
    "auto (cells by medium)": lambda: ls.AutoMesh(299792458.0 / F_MAX, 20),
    "geometry, defaults": lambda: ls.GeometryMesh(frequency=F_MAX),
    "geometry, guard 0.2 um": lambda: ls.GeometryMesh(frequency=F_MAX, min_step=0.2 * UM),
    "geometry, no skin band": lambda: ls.GeometryMesh(frequency=F_MAX, skin_depth_cells=0),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "multiscale.json"))
    a = p.parse_args()
    out = []
    for gold in ("gold_rf", "pec"):
        for name, mk in MESHES.items():
            sim = scene(mk(), gold)
            r = sim.mesh_report()
            steps = math.ceil(sim.run_time / r.dt)
            row = dict(
                metal=gold,
                mesh=name,
                cells_per_axis=[ax["cells"] for ax in r.axes],
                cells=r.cells,
                cells_total=r.cells_total,
                min_step=r.min_step,
                min_step_axis="xyz"[r.min_step_axis],
                min_step_reason=r.min_step_reason,
                worst_grading=r.worst_grading,
                dt=r.dt,
                steps_100ps=steps,
                memory_gb=r.memory_bytes / 1e9,
                fits_rtx_pro_6000=r.memory_bytes < GPU_BYTES,
                cell_updates_1e12=r.cells_total * steps / 1e12,
            )
            out.append(row)
            print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()


def run_short(device: str, steps: int = 2000):
    """Run the geometry-meshed scene for ``steps`` time steps on ``device`` and
    report the throughput, to show that the update fits and to estimate the
    time of a full 100 ps run."""
    import time

    rows = []
    for gold in ("pec", "gold_rf"):
        sim = scene(ls.GeometryMesh(frequency=F_MAX), gold)
        r = sim.mesh_report()
        sim.run_time = steps * r.dt
        t = time.time()
        res = sim.run(device=device)
        sec = time.time() - t
        st = res.stats
        full = math.ceil(100e-12 / r.dt)
        rows.append(dict(metal=gold, device=device, cells_total=r.cells_total, dt=r.dt, steps=st.get("steps"), seconds=sec,
                         mcells_per_s=st.get("mcells_per_s"), memory_estimate_gb=r.memory_bytes / 1e9,
                         full_run_steps=full, full_run_minutes=r.cells_total * full / (st.get("mcells_per_s", 1.0) * 1e6) / 60.0))
        print(json.dumps(rows[-1]), flush=True)
    return rows
