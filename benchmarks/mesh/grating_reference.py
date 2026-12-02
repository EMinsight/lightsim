"""Is the grating's reference converged, and does its absorbing layer matter?

    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/grating_reference.py T_UM SPW[,SPW...] [--device cpu] [--out results/grating_reference_cpu.jsonl]

The reference of the ``grating`` device (``devices.py``) is the Richardson
extrapolation of geometry meshes at 56 and 80 cells per wavelength. Their
CPML has 12 layers of the region's edge cell, so it gets thinner with the
cells (0.22 um at 80 cells per wavelength against 1.7 um at 10). ``T_UM`` > 0
gives both layers a fixed thickness in micrometres instead (as many layers as
it takes); 0 keeps the default. One JSON line per run: thickness, cells per
wavelength, layers (bottom, top), cells, outputs (the transmitted flux at the
five wavelengths).
"""

import argparse
import json
import math
import time

import numpy as np

import lightsim as ls

import devices as dv

UM = 1e-6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("thickness_um", type=float)
    p.add_argument("spw")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t_pml = a.thickness_um * UM
    for spw in (float(v) for v in a.spw.split(",")):
        sim, outputs = dv.grating(ls.GeometryMesh(1.45 * UM, spw))
        if t_pml > 0:
            y = np.asarray(sim.grid()[1])
            ry = [v for v in y if -1.4 * UM - 1e-12 <= v <= 1.6 * UM + 1e-12]
            nb, nt = math.ceil(t_pml / (ry[1] - ry[0])), math.ceil(t_pml / (ry[-1] - ry[-2]))
            sim.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PML(layers=nb), ls.PML(layers=nt)))
        else:
            nb = nt = 12
        rep = sim.mesh_report()
        t = time.time()
        res = sim.run(device=a.device)
        row = dict(thickness_um=a.thickness_um, spw=spw, layers=[nb, nt], cells=rep.cells, cells_total=rep.cells_total, dt=rep.dt,
                   outputs=[float(v) for v in outputs(res)], seconds=time.time() - t, engine=a.device)
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
