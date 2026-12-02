"""Reflection of the CPML: the standard 2-D test of Taflove & Hagness
(Computational Electrodynamics, 3rd ed., ch. 7), also used by Roden &
Gedney (Microw. Opt. Technol. Lett. 27, 334, 2000) and Giannakis &
Giannopoulos (IEEE AWPL 14, 690, 2015, Fig. 2).

    PYTHONPATH=python python3 benchmarks/cpml/reflection.py [--device cpu] [--steps 1000] --out results/reflection.json

TE_z (Ex, Ey, Hz): a 40 x 40 grid of 1 mm cells, time step 0.99 of the
2-D Courant limit, a y-directed current at the centre with
``I(t) = -2 ((t - t0) / tw) exp(-((t - t0) / tw)^2)``, tw = 26.53 ps,
t0 = 4 tw; Ey is sampled two cells from the layers: at A on the x axis
through the source (broadside to the current), at A_y on its y axis
(end-fire) and at B in a corner. The error
``20 log10(|Ey - Ey_ref| / max |Ey_ref|)`` is taken against a 1440 x 1440
grid whose boundaries the waves do not reach in ``steps`` steps.

Layers (10 cells, added outside the grid):
``published``: m = 3, sigma_max = 0.8 (m + 1) / (eta0 dx), kappa = 1,
alpha falling linearly from 0.2 S/m at the inner face to 0 (the references'
CFS-CPML; lightsim adds ``alpha_floor`` eps0/dt on top unless 0);
``default``: lightsim's ``PML(layers=10)`` (m = 3, kappa_max = 2, alpha_max 0).
Each runs with ``alpha_floor`` at its default and at 0 (no shift). The
published source is a sampled signal, which gives the layers no shift
(no band is known); ``--source gaussian`` drives the same band with a
Gaussian pulse (8.5 GHz, width 4 GHz), whose band sets the shift.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

MM = 1e-3


def run(n_cells, layers, params, steps, device, source="published"):
    import lightsim as ls

    L = n_cells * MM
    sim = ls.Simulation(min=(0.0, 0.0), max=(L, L), mesh=ls.UniformMesh(MM), run_time=1.0, dimensions=2, invariant_axis="z", polarization="te")
    p = ls.PML(layers=layers, **params)
    sim.set_boundaries(x=(p, p), y=(p, p))
    dt = sim.mesh_report().dt
    tw = 26.53e-12
    t0 = 4.0 * tw
    t = np.arange(0.0, 12.0 * tw, dt / 8.0)
    s = -2.0 * ((t - t0) / tw) * np.exp(-(((t - t0) / tw) ** 2))
    c = 0.5 * L
    off = 0.5 * (n_cells - 40) * MM  # the 40 x 40 test grid sits at the centre
    if source == "published":
        sim.add_source(ls.PointDipole((c, c), "Ey", {"type": "custom", "times": t.tolist(), "values": s.tolist()}))
    else:  # a Gaussian pulse over the same band (its spectrum peaks at 8.5 GHz), so the layers get their shift
        sim.add_source(ls.PointDipole((c, c), "Ey", ls.GaussianPulse(8.5e9, 4e9)))
    probes = {
        "A": (off + 38.0 * MM, c),  # two cells from the right layer, broadside
        "A_y": (c, off + 38.0 * MM),  # two cells from the upper layer, end-fire
        "B": (off + 2.0 * MM, off + 2.0 * MM),  # two cells from the lower and left layers
    }
    for k, pos in probes.items():
        sim.add_monitor(ls.ProbeMonitor(k, pos, components=("Ey",)))
    sim.run_time = steps * dt
    res = sim.run(device=device)
    out = {}
    for k in probes:
        _, v = res.time_series(k, "Ey")
        out[k] = np.asarray(v, dtype=float).reshape(-1)[:steps]
    return out, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--source", default="published", choices=["published", "gaussian"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref, dt = run(1440, 10, {}, a.steps, a.device, a.source)
    configs = {
        "published": dict(order=3.0, sigma_scale=1.0, kappa_max=1.0, alpha_max=0.2),
        "default": {},
    }
    rows = {"steps": a.steps, "dt": dt, "source": a.source, "cases": []}
    for name, params in configs.items():
        for floor in (None, 0.0):
            pk = dict(params)
            if floor is not None:
                pk["alpha_floor"] = floor
            got, _ = run(40, 10, pk, a.steps, a.device, a.source)
            row = dict(source=a.source, layers=name, alpha_floor="default" if floor is None else floor)
            for k in ("A", "A_y", "B"):
                err = np.abs(got[k] - ref[k]) / np.abs(ref[k]).max()
                db = 20.0 * np.log10(np.maximum(err, 1e-30))
                row[f"max_error_db_{k}"] = round(float(db.max()), 2)
                row[f"error_db_{k}"] = [round(float(v), 1) for v in db[::10]]
            rows["cases"].append(row)
            print(json.dumps({k: v for k, v in row.items() if not k.startswith("error_db")}), flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
