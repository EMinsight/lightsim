"""Antenna-scale run time: the half-wave dipole of `rf_dipole` (0.3 x 0.3 x
0.4 m of air around a 0.15 m wire, 12-cell CPML, a 50-ohm lumped port, a
far-field box) at a 1.25 mm step: about 24 million cells.

The time step is the Courant limit of the smallest cell (0.99 of
h / (c sqrt 3) on a uniform grid): a 1.25 mm step gives 2.38 ps, about 420
steps per period at 1 GHz. The run time (25 ns) is set by the ring-down of
the dipole (a Q of about 10 at 0.9 GHz, 20 periods to fall below 1e-6).

    python benchmarks/rf/perf_antenna.py --device cuda:0 [--step 1.25e-3] [--repeat 2] [--out file.json]
"""
import argparse
import json
import subprocess

import numpy as np

import lightsim as ls
from lightsim import rf


def gpu_processes():
    try:
        return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except Exception:
        return []


def build(h):
    sim = ls.Simulation(min=[-0.15, -0.15, -0.2], max=[0.15, 0.15, 0.2], mesh=ls.UniformMesh(h), run_time=25e-9)
    sim.add_medium(rf.Metal("wire"))
    g = 10e-3
    l = 0.15
    sim.add_structure(ls.Box([0, 0, -l / 2], [0, 0, -g / 2]), "wire")
    sim.add_structure(ls.Box([0, 0, g / 2], [0, 0, l / 2]), "wire")
    freqs = np.linspace(0.8e9, 1.1e9, 31)
    sim.add_port(rf.LumpedPort("feed", [0, 0, -g / 2], [0, 0, g / 2], "z", freqs, signal=ls.GaussianPulse(0.95e9, 0.6e9)))
    th = np.linspace(0, np.pi, 19)
    sim.add_monitor(ls.FarFieldMonitor("ff", [-0.12, -0.12, -0.17], [0.12, 0.12, 0.17], [0.9e9, 0.95e9], th, [0.0, np.pi / 2]))
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--step", type=float, default=1.25e-3)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sim = build(a.step)
    dt, n = sim.time_info()
    rows = []
    for k in range(a.repeat):
        before = gpu_processes()
        r = sim.run(device=a.device)
        after = gpu_processes()
        st = r.stats
        row = {"device": a.device, "backend": st["backend"], "step_m": a.step, "cells": st["cells"], "steps": st["steps"], "dt_s": dt, "steps_per_period_1GHz": 1 / (1e9 * dt),
               "seconds": st["seconds"], "gcells_per_s": st["mcells_per_s"] / 1e3, "gpu_processes_before": before, "gpu_processes_after": after,
               "max_directivity": float(np.max(rf.directivity(r, "ff")))}
        rows.append(row)
        print(json.dumps({k2: v for k2, v in row.items() if not k2.startswith("gpu_")}), flush=True)
        print("   gpu processes before:", before, "after:", after, flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print("## done perf")


if __name__ == "__main__":
    main()
