"""The microstrip-fed patch of patch_antenna.py in openEMS, on the lines of
a lightsim mesh.

openEMS (GPLv3; CSXCAD LGPLv3) is an external program: this script imports
its Python interface when it is installed; nothing of openEMS is part of
lightsim. The mesh lines come from lightsim (`patch_antenna.py --dump MESH
lines.json`), extended outside the region by as many cells as lightsim's
absorbing layers (openEMS puts its PML on the outermost cells of its grid).
Same model: zero-thickness perfect metal (patch and line as one polygon), a
lossless substrate on a PEC ground wall, a 50-ohm lumped port across the
substrate at the start of the line, the same end criterion (field energy
1e-7 of its peak).

    python benchmarks/rf/compare_openems_patch.py lines.json [--threads N] [--out file.jsonl]
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np

MM = 1e-3
PW, PL = 12.45 * MM, 16.0 * MM
LW, LX = 2.46 * MM, 2.09 * MM
ST, EPS = 0.794 * MM, 2.2
YP = -20.0 * MM
F0, FC = 8e9, 4e9
FREQS = np.linspace(2e9, 14e9, 601)
OUTLINE = [(0, 0), (LX, 0), (LX, YP), (LX + LW, YP), (LX + LW, 0), (PW, 0), (PW, PL), (0, PL)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--end", type=float, default=1e-7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out) if a.out else None  # openEMS changes the working directory
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    d = json.load(open(a.lines))
    pml = int(d["layers"]) - 2
    fdtd = openEMS(EndCriteria=a.end, NrTS=2000000)
    fdtd.SetGaussExcite(F0, FC)
    fdtd.SetBoundaryCond([f"PML_{pml}", f"PML_{pml}", f"PML_{pml}", f"PML_{pml}", "PEC", f"PML_{pml}"])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    for ax in "xyz":
        mesh.SetLines(ax, np.asarray(d["lines"][ax]))
    sub = csx.AddMaterial("substrate", epsilon=EPS)
    sub.AddBox([-1, -1, 0], [1, 1, ST], priority=0)
    metal = csx.AddMetal("patch")
    pts = np.array(OUTLINE, dtype=float).T
    metal.AddPolygon(pts, "z", ST, priority=10)
    # the port on the mesh line nearest to its plane, where lightsim puts it (openEMS needs it on a line)
    yl = np.asarray(d["lines"]["y"])
    yp = float(yl[np.argmin(abs(yl - YP))])
    port = fdtd.AddLumpedPort(1, 50.0, [LX, yp, 0], [LX + LW, yp, ST], "z", 1.0, priority=5)
    with tempfile.TemporaryDirectory() as tmp:
        sim_dir = os.path.join(tmp, "patch")
        kw = {"numThreads": a.threads} if a.threads else {}
        t = time.time()
        fdtd.Run(sim_dir, cleanup=True, verbose=0, **kw)
        sec = time.time() - t
        port.CalcPort(sim_dir, FREQS)
    s11 = port.uf_ref / port.uf_inc
    zin = port.uf_tot / port.if_tot
    db = 20 * np.log10(np.abs(s11))
    i = int(np.argmin(np.where((FREQS > 6.5e9) & (FREQS < 8.5e9), db, 0)))
    c = np.polyfit(FREQS[i - 1:i + 2] - FREQS[i], db[i - 1:i + 2], 2)
    fm = float(FREQS[i] - c[1] / (2 * c[0])) if c[0] > 0 else float(FREQS[i])
    rec = dict(case="patch", tool="openEMS", mesh=d["mesh"], cells=d["cells"], f_res=fm, s11_min_db=float(np.polyval(c, fm - FREQS[i])),
               convention="R + jX (openEMS)", seconds=sec, threads=a.threads or os.cpu_count(), end_criterion=a.end,
               freqs=FREQS.tolist(), s11_re=s11.real.tolist(), s11_im=s11.imag.tolist(), z_re=zin.real.tolist(), z_im=zin.imag.tolist())
    print(json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)}), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
