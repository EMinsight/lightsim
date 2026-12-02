"""Half-wave dipole in openEMS on the mesh of lightsim's `rf_dipole` case.

openEMS (GPLv3; CSXCAD LGPLv3) is an external program: this script imports
its Python interface when it is installed and writes the input impedance
against frequency; nothing of openEMS is part of lightsim. The geometry is
that of the lightsim case: a 0.15 m wire of one mesh line of metal edges
(a zero-thickness box), a 10 mm gap with a 50-ohm lumped port, a uniform
mesh of step h over 0.3 x 0.3 x 0.4 m, 8-cell PML. Results in the
engineering convention R + jX.

    python benchmarks/rf/compare_openems.py --step 5e-3 [--threads N] [--out file.json]
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=5e-3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", type=int, default=0, help="openEMS verbosity (1 prints its engine and speed)")
    a = ap.parse_args()
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    h = a.step
    length, gap = 0.15, 10e-3
    f0, fc = 0.95e9, 0.6e9
    fdtd = openEMS(EndCriteria=1e-5, NrTS=200000)
    fdtd.SetGaussExcite(f0, fc)
    fdtd.SetBoundaryCond(["PML_8"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    n = lambda lo, hi: np.linspace(lo, hi, int(round((hi - lo) / h)) + 1)  # noqa: E731
    mesh.SetLines("x", n(-0.15, 0.15))
    mesh.SetLines("y", n(-0.15, 0.15))
    mesh.SetLines("z", n(-0.2, 0.2))
    wire = csx.AddMetal("wire")
    wire.AddBox([0, 0, -length / 2], [0, 0, -gap / 2], priority=10)
    wire.AddBox([0, 0, gap / 2], [0, 0, length / 2], priority=10)
    port = fdtd.AddLumpedPort(1, 50.0, [0, 0, -gap / 2], [0, 0, gap / 2], "z", 1.0, priority=5)
    freqs = np.linspace(0.8e9, 1.1e9, 61)
    with tempfile.TemporaryDirectory() as d:
        t = time.time()
        kw = {"numThreads": a.threads} if a.threads else {}
        fdtd.Run(d, cleanup=True, verbose=a.verbose, **kw)
        sec = time.time() - t
        port.CalcPort(d, freqs)
        z = port.uf_tot / port.if_tot
    x = z.imag
    i = int(np.argmax(np.sign(x[:-1]) != np.sign(x[1:])))
    tt = x[i] / (x[i] - x[i + 1])
    fr = freqs[i] + tt * (freqs[i + 1] - freqs[i])
    rr = z.real[i] + tt * (z.real[i + 1] - z.real[i])
    row = {"tool": "openEMS", "step": h, "resonance": float(fr), "r_at_resonance": float(rr), "seconds": sec, "threads": a.threads or os.cpu_count(), "z_re": z.real.tolist(), "z_im": z.imag.tolist()}
    print(json.dumps({k: v for k, v in row.items() if not isinstance(v, list)}), flush=True)
    if a.out:
        json.dump(row, open(a.out, "w"), indent=1)
    print("## done openems")


if __name__ == "__main__":
    main()
