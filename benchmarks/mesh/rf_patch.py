"""Probe-fed patch antenna on a board: the geometry mesh against hand-made
meshes (and openEMS, see rf_patch_openems.py).

The geometry of the openEMS "simple patch antenna" tutorial: patch 32 mm
(x) by 40 mm (y), PEC sheets (zero thickness), substrate eps_r = 3.38,
1.524 mm thick, 60 mm by 60 mm, ground plane of the same size, 50 ohm probe
feed at x = -6 mm, air box 200 x 200 x 151 mm with absorbing layers outside.
The substrate is lossless here. Outputs: the frequency of the minimum of
|S11| (parabola through the three lowest samples), |S11| there, and the
input impedance there.

    python benchmarks/mesh/rf_patch.py MESH [MESH...] --device cuda:0 --out results/rf_patch.jsonl

MESH: geometry (defaults: 20 cells per wavelength at 3 GHz), geometry40,
geometry80 (steps per wavelength; the default feature cells grow with them:
3, 6, 12 across the substrate), geometry40fc12 (12 feature cells given), uniform2 / uniform1 / uniform05 (x and y
steps of 2, 1, 0.5 mm, z step of a half / quarter / eighth of the substrate:
every sheet, edge and the feed on a node).
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

MM = 1e-3
PW, PL = 32 * MM, 40 * MM          # patch along x, y
SW, SL, ST = 60 * MM, 60 * MM, 1.524 * MM
EPS = 3.38
FEED = -6 * MM
BOX = (200 * MM, 200 * MM, 150 * MM)
F0, FC = 2e9, 1e9


def build(mesh):
    bx, by, _ = BOX
    # (z from -33 to 66 substrate thicknesses: every uniform step ST / k
    # puts nodes on the ground and patch planes)
    sim = ls.Simulation(min=[-bx / 2, -by / 2, -33 * ST], max=[bx / 2, by / 2, 66 * ST], mesh=mesh, run_time=12e-9)
    sim.set_boundaries(x=ls.PML(10), y=ls.PML(10), z=ls.PML(10))
    sim.add_medium(ls.Medium("sub", eps=EPS))
    sim.add_structure(ls.Box([-SW / 2, -SL / 2, 0], [SW / 2, SL / 2, ST]), "sub")
    sim.add_metal_sheet(rf.MetalSheet("z", 0.0, min=[-SW / 2, -SL / 2, 0], max=[SW / 2, SL / 2, 0], name="ground"))
    sim.add_metal_sheet(rf.MetalSheet("z", ST, min=[-PW / 2, -PL / 2, ST], max=[PW / 2, PL / 2, ST], name="patch"))
    freqs = np.linspace(1.8e9, 3.0e9, 241)
    sim.add_port(rf.LumpedPort("probe", [FEED, 0, 0], [FEED, 0, ST], "z", freqs, signal=ls.GaussianPulse(F0, FC)))
    return sim


def meshes(name):
    if name.startswith("geometry"):
        # geometry[SPW][fcFC]: cells per wavelength, feature cells (across the substrate)
        rest = name[len("geometry"):]
        spw, _, fc = rest.partition("fc")
        kw = {"feature_cells": float(fc)} if fc else {}
        return ls.GeometryMesh(frequency=F0 + FC, steps_per_wavelength=float(spw or 20), **kw)
    if name.startswith("uniform"):
        d = {"uniform2": (2.0, 2), "uniform1": (1.0, 4), "uniform05": (0.5, 8)}[name]
        return ls.UniformMesh([d[0] * MM, d[0] * MM, ST / d[1]])
    raise SystemExit(f"unknown mesh {name}")


def outputs(res):
    """Frequency (Hz) of the minimum of |S11|."""
    p = rf.port(res, "probe")
    return resonance(p["freqs"], p["s11"])[0]


def resonance(f, s11):
    g = np.abs(s11)
    i = int(np.clip(np.argmin(g), 1, len(g) - 2))
    x, y = f[i - 1:i + 2], g[i - 1:i + 2]
    c = np.polyfit(x - x[1], y, 2)
    fm = x[1] - c[1] / (2 * c[0]) if c[0] > 0 else x[1]
    return float(fm), float(np.polyval(c, fm - x[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    for name in a.meshes:
        sim = build(meshes(name))
        rep = sim.mesh_report()
        row = {"case": "patch", "mesh": name, "cells": rep.cells, "cells_total": rep.cells_total, "min_step": rep.min_step,
               "min_step_reason": rep.min_step_reason, "dt": rep.dt, "steps": rep.run_steps, "worst_grading": rep.worst_grading}
        if not a.report_only:
            t = time.time()
            r = sim.run(device=a.device)
            row["seconds"] = time.time() - t
            row["device"] = a.device
            row["backend"] = r.stats.get("backend") if hasattr(r, "stats") else None
            p = rf.port(r, "probe")
            fm, gm = resonance(p["freqs"], p["s11"])
            zi = np.interp(fm, p["freqs"], p["z"].real) + 1j * np.interp(fm, p["freqs"], p["z"].imag)
            row.update({"f_res": fm, "s11_min": gm, "z_re": float(zi.real), "z_im": float(zi.imag),
                        "freqs": p["freqs"].tolist(), "s11_abs": np.abs(p["s11"]).tolist()})
        line = json.dumps(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("freqs", "s11_abs")}), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(line + "\n")


if __name__ == "__main__":
    main()
