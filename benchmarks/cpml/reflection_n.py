"""Reflection of the CPML at the frequencies of the source against the number
of time steps per period N (oversampling).

    PYTHONPATH=python python3 benchmarks/cpml/reflection_n.py [--device cpu] [--n 20,200,2000,20000,200000] --out results/reflection_n.jsonl

2-D TE_z, a plane-wave pulse at normal incidence along x (Gaussian, 100 GHz,
width 25 GHz; periodic y), 12 layers on the x faces, cells of lambda / 14 at
100 GHz. N is raised by lowering the Courant number (``--mode courant``: the
cells stay, so the layers' cells are far coarser than the step, as in
multiscale runs) or by refining the cells at Courant 0.99 (``--mode cells``).
R(f) = |DFT(probe - probe_ref)| / |DFT(probe_ref)| at 0.5, 1 and 1.5 times
100 GHz, the reference run having its +x layers 6 wavelengths further away.
Layers: the default (a shift with its corner at 1 % of the lowest frequency
of the source) and ``alpha_floor=0``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

C0 = 299792458.0
F0 = 100e9
LAM = C0 / F0


def run(n, mode, floor, far, device):
    import lightsim as ls

    if mode == "courant":
        dx, courant, ny = LAM / 14.0, 0.99 * 20.0 / n, 4
    else:
        dx, courant, ny = LAM * np.sqrt(2.0) / (0.99 * n), 0.99, 1
    length = 3.0 * LAM + (6.0 * LAM if far else 0.0)
    sim = ls.Simulation(min=(0.0, 0.0), max=(length, ny * dx), mesh=ls.UniformMesh(dx), run_time=1.0, dimensions=2,
                        invariant_axis="z", polarization="te", courant=courant)
    p = ls.PML() if floor is None else ls.PML(alpha_floor=floor)
    sim.set_boundaries(x=(p, p), y=ls.PERIODIC)
    dt = sim.mesh_report().dt
    sim.add_source(ls.PlaneWave(0, 0.5 * LAM, "+", "Ey", ls.GaussianPulse(F0, F0 / 4)))
    sim.add_monitor(ls.ProbeMonitor("p", (2.0 * LAM, 0.5 * ny * dx), components=("Ey",)))
    tau = 1.0 / (2 * np.pi * F0 / 4)
    sim.run_time = 12 * tau + 3.5 * LAM / C0
    res = sim.run(device=device)
    _, v = res.time_series("p", "Ey")
    return np.asarray(v, float).reshape(-1), dt


def dft(x, dt, f):
    return np.sum(x * np.exp(-2j * np.pi * f * np.arange(len(x)) * dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="courant", choices=["courant", "cells"])
    ap.add_argument("--n", default="20,200,2000,20000,200000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for n in (int(v) for v in a.n.split(",")):
        t0 = time.time()
        ref, dt = run(n, a.mode, 0.0, True, a.device)
        row = dict(mode=a.mode, steps_per_period=n, dt=dt)
        for name, floor in (("classic", 0.0), ("default", None)):
            got, _ = run(n, a.mode, floor, False, a.device)
            m = min(len(got), len(ref))
            for fr in (0.5, 1.0, 1.5):
                r = abs(dft(got[:m] - ref[:m], dt, fr * F0)) / abs(dft(ref[:m], dt, fr * F0))
                row[f"R_db_{name}_{fr}f0"] = round(20 * np.log10(max(r, 1e-30)), 2)
        row["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
