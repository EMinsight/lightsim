"""Accuracy per cell of the meshes on the held-out devices of ``devices.py``.

    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/accuracy.py DEVICE [--device cpu]
        [--kinds uniform,auto,geometry,geometry_node,adaptive_restriction,adaptive_jump,reference]
        [--out benchmarks/mesh/results/accuracy_DEVICE.jsonl]

One JSON line per run (appended): device, kind, setting, cells (region),
cells_total, min_step (m), dt (s), seconds (wall time of the run), outputs.
Adaptive runs write one line per pass with change and error_estimate.
``summarize.py`` turns the file into tables against the reference.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import lightsim as ls

import devices as dv

UM = 1e-6

# per device: the settings of each mesh kind, and how the adaptive loop starts
PLAN = {
    "slab_mode": dict(
        lam=dv.LAM,
        uniform=[40e-9, 28e-9, 20e-9, 14e-9, 10e-9],
        steps=[10, 14, 20, 28, 40],
        reference=None,  # exact
        extra=dict(overrides=dv.slab_override()),
        uniform_mesh=lambda d: ls.UniformMesh((1e-9, d, 1e-9)),
        adapt=dict(start_steps=10, tolerance=2e-4, max_passes=7, freq=None, axes="y", ringdown=True),
    ),
    "ring": dict(
        lam=dv.LAM,
        uniform=[40e-9, 28e-9, 20e-9, 14e-9],
        steps=[10, 14, 20, 28, 40],
        reference=[56, 80],
        extra={},
        uniform_mesh=lambda d: ls.UniformMesh(d),
        adapt=dict(start_steps=10, tolerance=1e-4, max_passes=10, freq=None, ringdown=True),
    ),
    "grating": dict(
        lam=1.45 * UM,
        uniform=[40e-9, 28e-9, 20e-9, 14e-9],
        steps=[10, 14, 20, 28, 40],
        reference=[56, 80],
        extra={},
        uniform_mesh=lambda d: ls.UniformMesh(d),
        adapt=dict(start_steps=10, tolerance=2e-3, max_passes=7, freq=None),
    ),
    "patch": dict(
        lam=299792458.0 / 3.6e9,
        uniform=[2.0e-3, 1.4e-3, 1.0e-3, 0.7e-3],
        steps=[10, 14, 20, 28],
        # (the substrate resolved too: feature cells do not grow with the
        # cells per wavelength, and three across it leave a 0.2 % offset)
        reference=[28, 40],
        reference_extra=dict(feature_cells=12),
        extra={},
        uniform_mesh=lambda d: ls.UniformMesh(d),
        adapt=dict(start_steps=10, tolerance=2e-3, max_passes=8, freq=None),
    ),
    "rf_patch": dict(
        lam=299792458.0 / 3.0e9,
        uniform=[2.0e-3, 1.0e-3, 0.5e-3],
        steps=[10, 14, 20, 28, 40],
        reference=[40, 80],
        reference_extra=dict(feature_cells=12),
        extra={},
        # nodes on the sheet planes, edges and feed (z step a fraction of the substrate)
        uniform_mesh=lambda d: ls.UniformMesh((d, d, 1.524e-3 / {2.0e-3: 2, 1.0e-3: 4, 0.5e-3: 8}[d])),
        adapt=dict(start_steps=10, tolerance=2e-3, max_passes=8, freq=2.44e9),
    ),
    "copper_cylinder": dict(
        lam=299792458.0 / (1.2 * dv.CYL_F010),
        uniform=[1.0e-3, 0.5e-3, 0.25e-3],
        steps=[10, 14, 20, 28, 40, 56],
        reference=None,  # closed form
        extra={},
        uniform_mesh=lambda d: ls.UniformMesh(d),
        adapt=dict(start_steps=10, tolerance=1e-4, max_passes=10, freq=None, ringdown=True),
    ),
}


def record(out, **kw):
    kw["host"] = platform.machine()
    with open(out, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps({k: v for k, v in kw.items() if k not in ("outputs", "host")}), flush=True)


def one(device, kind, setting, mesh, args, extra_info=None):
    sim, outputs = dv.DEVICES[device](mesh)
    rep = sim.mesh_report()
    t = time.time()
    res = sim.run(device=args.device)
    sec = time.time() - t
    try:
        o = outputs(res)
        o = [float(v) for v in (o if isinstance(o, (list, tuple)) else [o])]
    except ValueError as e:
        # e.g. no resonance: a mesh too coarse to hold the structure (a uniform
        # 2 mm grid has no node inside a 35 um patch)
        record(args.out, device=device, kind=kind, setting=setting, cells=rep.cells, cells_total=rep.cells_total, min_step=rep.min_step, dt=rep.dt, seconds=sec, outputs=None, failed=str(e), engine=args.device)
        return
    record(args.out, device=device, kind=kind, setting=setting, cells=rep.cells, cells_total=rep.cells_total, min_step=rep.min_step, dt=rep.dt, seconds=sec, outputs=o, engine=args.device, **(extra_info or {}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=sorted(PLAN))
    p.add_argument("--device", dest="device_name", default="cpu")
    p.add_argument("--kinds", default="uniform,auto,geometry,geometry_node,adaptive_restriction,adaptive_jump,reference")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    a.out = a.out or os.path.join(os.path.dirname(__file__), "results", f"accuracy_{a.device}.jsonl")
    a.device, dev = a.device_name, a.device
    plan = PLAN[dev]
    kinds = a.kinds.split(",")
    lam, extra = plan["lam"], plan["extra"]
    if "reference" in kinds and plan["reference"] and not any('"kind": "reference"' in line for line in (open(a.out) if os.path.exists(a.out) else [])):
        for st in plan["reference"]:
            one(dev, "reference", st, ls.GeometryMesh(lam, st, **{**extra, **plan.get("reference_extra", {})}), a)
    for k in kinds:
        if k == "uniform":
            for d in plan["uniform"]:
                one(dev, k, d, plan["uniform_mesh"](d), a)
        elif k == "auto":
            for st in plan["steps"]:
                one(dev, k, st, ls.AutoMesh(lam, st, **extra), a)
        elif k in ("geometry", "geometry_node", "geometry_free"):
            fl = {"geometry": "centre", "geometry_node": "node", "geometry_free": "free"}[k]
            for st in plan["steps"]:
                one(dev, k, st, ls.GeometryMesh(lam, st, face_lines=fl, **extra), a)
        elif k.startswith("adaptive_"):
            ind = k.split("_", 1)[1]
            sim, outputs = dv.DEVICES[dev](ls.GeometryMesh(lam, plan["adapt"]["start_steps"], **extra))
            ad = dict(plan["adapt"])
            t = time.time()
            r = ls.mesh.adapt(sim, outputs, indicator=ind, device=a.device, verbose=True, **ad)
            for ps in r.passes:
                record(a.out, device=dev, kind=k, setting=ps["index"], cells=ps["cells"], cells_total=ps["cells_total"], min_step=ps["min_step"], dt=ps["dt"], seconds=ps["seconds"], outputs=ps["outputs"], change=ps["change"], error_estimate=ps["error_estimate"], check=ps.get("check", False), converged=r.converged, stopped=r.stopped, engine=a.device)
            print(r, f"(total {time.time() - t:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
