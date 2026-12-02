"""The probe-fed patch of rf_patch.py in openEMS, on the lines of a lightsim
mesh.

openEMS (GPLv3; CSXCAD LGPLv3) is an external program: this script imports
its Python interface when it is installed; nothing of openEMS is part of
lightsim. The mesh lines come from a lightsim mesh (`--dump`, run where
lightsim is installed), extended by the absorbing layers outside the region
as lightsim adds them (openEMS puts its PML on the outermost cells). Same
geometry as rf_patch.py: PEC sheets (zero-thickness metal boxes), a lossless
substrate, a 50 ohm lumped port from the ground to the patch at x = -6 mm.

    python benchmarks/mesh/rf_patch_openems.py --dump geometry40 lines.json      # with lightsim
    python benchmarks/mesh/rf_patch_openems.py --run lines.json [--threads N] [--out file.jsonl]   # with openEMS
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np

MM = 1e-3
PW, PL = 32 * MM, 40 * MM
SW, SL, ST = 60 * MM, 60 * MM, 1.524 * MM
EPS = 3.38
FEED = -6 * MM
F0, FC = 2e9, 1e9
LAYERS = 10


def dump(name, path):
    import rf_patch

    sim = rf_patch.build(rf_patch.meshes(name))
    rep = sim.mesh_report()
    lines = {}
    for a in "xyz":
        n = np.asarray(rep.nodes(a))
        lo = n[0] - (n[1] - n[0]) * np.arange(LAYERS, 0, -1)
        hi = n[-1] + (n[-1] - n[-2]) * np.arange(1, LAYERS + 1)
        lines[a] = np.concatenate([lo, n, hi]).tolist()
    json.dump({"mesh": name, "cells": rep.cells, "lines": lines}, open(path, "w"))
    print(f"{name}: {rep.cells} cells in the region, lines written to {path}")


def run(path, threads, out):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    d = json.load(open(path))
    fdtd = openEMS(EndCriteria=1e-5, NrTS=400000)
    fdtd.SetGaussExcite(F0, FC)
    fdtd.SetBoundaryCond([f"PML_{LAYERS - 2}"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    for a in "xyz":
        mesh.SetLines(a, np.asarray(d["lines"][a]))
    sub = csx.AddMaterial("sub", epsilon=EPS)
    sub.AddBox([-SW / 2, -SL / 2, 0], [SW / 2, SL / 2, ST], priority=0)
    metal = csx.AddMetal("pec")
    metal.AddBox([-SW / 2, -SL / 2, 0], [SW / 2, SL / 2, 0], priority=10)
    metal.AddBox([-PW / 2, -PL / 2, ST], [PW / 2, PL / 2, ST], priority=10)
    port = fdtd.AddLumpedPort(1, 50.0, [FEED, 0, 0], [FEED, 0, ST], "z", 1.0, priority=5)
    freqs = np.linspace(1.8e9, 3.0e9, 241)
    with tempfile.TemporaryDirectory() as tmp:
        sim_dir = os.path.join(tmp, "patch")
        kw = {"numThreads": threads} if threads else {}
        t = time.time()
        fdtd.Run(sim_dir, cleanup=True, verbose=0, **kw)
        sec = time.time() - t
        port.CalcPort(sim_dir, freqs)
    s11 = port.uf_ref / port.uf_inc
    zin = port.uf_tot / port.if_tot
    g = np.abs(s11)
    i = int(np.clip(np.argmin(g), 1, len(g) - 2))
    c = np.polyfit(freqs[i - 1:i + 2] - freqs[i], g[i - 1:i + 2], 2)
    fm = float(freqs[i] - c[1] / (2 * c[0])) if c[0] > 0 else float(freqs[i])
    rec = dict(case="patch", tool="openEMS", mesh=d["mesh"], cells=d["cells"], f_res=fm, s11_min=float(np.polyval(c, fm - freqs[i])),
               z_re=float(np.interp(fm, freqs, zin.real)), z_im=float(np.interp(fm, freqs, zin.imag)), convention="R + jX (openEMS)", seconds=sec, threads=threads)
    print(json.dumps(rec), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", nargs=2, metavar=("MESH", "PATH"))
    ap.add_argument("--run", metavar="PATH")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.dump:
        dump(*a.dump)
    if a.run:
        run(a.run, a.threads, a.out)


if __name__ == "__main__":
    main()
