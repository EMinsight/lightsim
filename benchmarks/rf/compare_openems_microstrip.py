"""The microstrip line of microstrip_line.py in openEMS, on the lines of a
lightsim mesh: characteristic impedance and effective permittivity from
openEMS's own microstrip port.

openEMS (GPLv3; CSXCAD LGPLv3) is an external program: this script imports
its Python interface when it is installed; nothing of openEMS is part of
lightsim. The port follows openEMS's microstrip tutorial (MSL_NotchFilter):
`AddMSLPort` from the outermost mesh line, through the PML, with the strip
as the port's own metal box, propagation along x, excitation along z
(`excite=-1`: the field points from the strip to the ground), the feed
`FeedShift` from the start (lightsim's source plane) and the measurement
plane `MeasPlaneShift` from the start (lightsim's measurement plane). The
port's three voltage and two current probes give `beta` and `Z_ref` (the
formulas in microstrip_line.py). The mesh lines come from lightsim
(`microstrip_line.py --dump MESH lines.json`), extended by the absorbing
layers; openEMS's PML takes the outer cells.

    python benchmarks/rf/compare_openems_microstrip.py lines.json [--threads N] [--out file.jsonl]
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np

MM = 1e-3
C0 = 299792458.0
ER, HS, W = 2.2, 0.794 * MM, 2.46 * MM
L = 60 * MM
XS, XM = -L / 2 + 10 * MM, 5 * MM
FREQS = np.array([2e9, 4e9, 6e9, 8e9, 10e9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out) if a.out else None  # openEMS changes the working directory
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    d = json.load(open(a.lines))
    pml = f"PML_{int(d['layers']) - 2}"
    fdtd = openEMS(EndCriteria=1e-5, NrTS=400000)
    fdtd.SetGaussExcite(6e9, 5e9)
    fdtd.SetBoundaryCond([pml, pml, pml, pml, "PEC", pml])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    for ax in "xyz":
        mesh.SetLines(ax, np.asarray(d["lines"][ax]))
    x0, x1 = d["lines"]["x"][0], d["lines"]["x"][-1]
    sub = csx.AddMaterial("substrate", epsilon=ER)
    sub.AddBox([x0, -1, 0], [x1, 1, HS], priority=0)
    pec = csx.AddMetal("PEC")
    port = fdtd.AddMSLPort(1, pec, [x0, -W / 2, HS], [x1, W / 2, 0], "x", "z", excite=-1, FeedShift=XS - x0, MeasPlaneShift=XM - x0, priority=10)
    with tempfile.TemporaryDirectory() as tmp:
        sim_dir = os.path.join(tmp, "msl")
        kw = {"numThreads": a.threads} if a.threads else {}
        t = time.time()
        fdtd.Run(sim_dir, cleanup=True, verbose=0, **kw)
        sec = time.time() - t
        port.CalcPort(sim_dir, FREQS)
    beta = np.asarray(port.beta)
    zref = np.asarray(port.Z_ref)
    k0 = 2 * np.pi * FREQS / C0
    rows = [{"freq": float(f), "z0": float(np.real(z)), "z0_imag": float(np.imag(z)), "eps_eff": float((np.real(b) / k) ** 2), "alpha": float(abs(np.imag(b)))}
            for f, z, b, k in zip(FREQS, zref, beta, k0)]
    rec = {"case": "microstrip", "tool": "openEMS", "mesh": d["mesh"], "cells": d["cells"], "seconds": sec, "threads": a.threads or os.cpu_count(), "per_freq": rows}
    print(json.dumps(rec), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
