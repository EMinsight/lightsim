"""Spec files for the CLI runs on GPU hosts without the Python package.

    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/gpu_specs.py OUTDIR

* ``multiscale_pec.json``, ``multiscale_gold.json``: the multiscale scene of
  ``multiscale.py`` (geometry mesh, 100 GHz), 2000 time steps, to measure
  the throughput and confirm that the update fits on one card.
* ``adapt_film_3d.json``: transmission through a 120 nm silicon film between
  periodic walls in 3-D (flux monitor ``t``), for ``lightsim run --adapt
  flux:t`` on one and on two cards.
"""

import math
import os
import sys

import lightsim as ls
import multiscale

UM = 1e-6


def film_3d():
    lam = 1.0 * UM
    f0 = 299792458.0 / lam
    sim = ls.Simulation(min=(0.0, 0.0, -1.5 * UM), max=(0.4 * UM, 0.3 * UM, 1.5 * UM), mesh=ls.GeometryMesh(lam, 8), run_time=80e-15)
    sim.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PERIODIC, ls.PERIODIC), z=(ls.PML(), ls.PML()))
    sim.add_structure(ls.Box((-1.0, -1.0, -0.06 * UM), (1.0, 1.0, 0.06 * UM)), "Si")
    sim.add_structure(ls.Box((0.1 * UM, 0.05 * UM, 0.06 * UM), (0.3 * UM, 0.25 * UM, 0.28 * UM)), "Si")
    sim.add_source(ls.PlaneWave(axis=2, position=1.0 * UM, direction="-", polarization="Ex", signal=ls.GaussianPulse(f0, 0.3 * f0)))
    sim.add_monitor(ls.FluxMonitor("t", 2, -1.0 * UM, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), [0.9 * f0, f0, 1.1 * f0]))
    return sim


def main(out):
    os.makedirs(out, exist_ok=True)
    for gold, tag in (("pec", "pec"), ("gold_rf", "gold")):
        sim = multiscale.scene(ls.GeometryMesh(frequency=multiscale.F_MAX), gold)
        dt = sim.mesh_report().dt
        sim.run_time = 2000 * dt
        open(os.path.join(out, f"multiscale_{tag}.json"), "w").write(sim.to_json())
    open(os.path.join(out, "adapt_film_3d.json"), "w").write(film_3d().to_json())


if __name__ == "__main__":
    main(sys.argv[1])
