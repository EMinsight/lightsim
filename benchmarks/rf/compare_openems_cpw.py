"""The coplanar line of cpw_line.py in openEMS, on the lines of a lightsim
mesh: characteristic impedance and microwave index.

openEMS (GPLv3; CSXCAD LGPLv3) is an external program: this script imports
its Python interface when it is installed; nothing of openEMS is part of
lightsim. openEMS's own coplanar port (CPWPort) draws zero-thickness metal
and puts its current probe in the metal's plane, which would cut through
these 0.8 um electrodes, so the probes are placed here as in cpw_line.py:
voltage probes across the left gap at the electrodes' mid-height on three
node planes (openEMS integrates E along the probe line), current probes on
the dual rectangle around the signal electrode on the two half planes
between them; an E-field excitation across both gaps (pointing from the
signal to the grounds) launches the wave with lightsim's Gaussian pulse (a
custom excitation), and the run lasts lightsim's run time (the floating
signal conductor keeps a static charge, so the energy criterion would never
stop it). Two stations as in cpw_line.py: V / I of the forward wave at the
first, the index from the phase between them. Same materials (LiTaO3
anisotropic: 43 lateral, 41.1 vertical and along the line), PMC side walls,
PML at the ends; the mesh lines come from lightsim (`cpw_line.py --dump`).

    python benchmarks/rf/compare_openems_cpw.py lines.json [--threads N] [--out file.jsonl]
"""
import argparse
import json
import math
import os
import tempfile
import time

import numpy as np

UM = 1e-6
C0 = 299792458.0
FILM, SLAB, WB, ANGLE = 0.6 * UM, 0.3 * UM, 1.2 * UM, 70.0
GAP, SIG, GND, TM, CLAD = 6 * UM, 19 * UM, 100 * UM, 0.8 * UM, 1.4 * UM
BOX, SUB, AIR, PAD = 4.7 * UM, 150 * UM, 150 * UM, 10 * UM
YLO = -BOX - SUB
ZS, ZM = 100 * UM, (300 * UM, 550 * UM)
FREQS = np.array([25e9, 50e9, 75e9, 100e9])
PULSE = (60e9, 18e9)


def forward_wave(v, i):
    th = np.arccos(complex((v[0] + v[2]) / (2 * v[1])))
    best = None
    for t in (th, -th):
        e = np.exp(1j * t)
        a = (v[2] - v[1] / e) / (e - 1 / e)
        b = v[1] - a
        ai = (i[1] * np.exp(0.5j * t) - i[0] * np.exp(-0.5j * t)) / (e - 1 / e)
        if best is None or abs(a) / max(abs(b), 1e-300) > best[0]:
            best = (abs(a) / max(abs(b), 1e-300), t, a, a / ai)
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out) if a.out else None  # openEMS changes the working directory
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.ports import UI_data

    d = json.load(open(a.lines))
    x, y, z = (np.asarray(d["lines"][k]) for k in "xyz")
    pml = f"PML_{int(d['layers']) - 2}"
    fdtd = openEMS(EndCriteria=1e-12, NrTS=50000000)
    fdtd.SetMaxTime(d["run_time"])
    f0, fw = PULSE
    tau = 1 / (2 * np.pi * fw)
    fdtd.SetCustomExcite(f"cos(2*pi*{f0:.6e}*(t-{5 * tau:.6e}))*exp(-(t-{5 * tau:.6e})^2/(2*{tau:.6e}^2))", f0, 2 * f0)
    fdtd.SetBoundaryCond(["PMC", "PMC", "PMC", "PMC", pml, pml])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    for k, v in zip("xyz", (x, y, z)):
        mesh.SetLines(k, v)
    big = 1.0
    si = csx.AddMaterial("Si", epsilon=11.7)
    si.AddBox([-big, YLO - big, -big], [big, -BOX, big], priority=1)
    ox = csx.AddMaterial("SiO2", epsilon=3.9)
    ox.AddBox([-big, -BOX, -big], [big, SLAB + CLAD, big], priority=2)
    lt = csx.AddMaterial("LT")
    lt.SetIsotropy(False)
    lt.SetMaterialProperty(epsilon=[43.0, 41.1, 41.1])
    lt.AddBox([-big, 0, -big], [big, SLAB, big], priority=3)
    h = FILM - SLAB
    wt = WB - 2 * h / math.tan(math.radians(ANGLE))
    c = SIG / 2 + GAP / 2
    for xc in (-c, c):
        pts = np.array([[xc - WB / 2, xc + WB / 2, xc + wt / 2, xc - wt / 2], [SLAB, SLAB, FILM, FILM]])
        lt.AddLinPoly(pts, "z", -big, 2 * big, priority=3)
    metal = csx.AddMetal("metal")
    s = SIG / 2
    metal.AddBox([-s, SLAB, -big], [s, SLAB + TM, big], priority=10)
    metal.AddBox([-s - GAP - GND, SLAB, -big], [-s - GAP, SLAB + TM, big], priority=10)
    metal.AddBox([s + GAP, SLAB, -big], [s + GAP + GND, SLAB + TM, big], priority=10)
    # excitation across both gaps at the source plane (from the signal to the grounds)
    kx = int(np.argmin(abs(z - ZS)))
    exl = csx.AddExcitation("exl", exc_type=0, exc_val=[-1.0, 0.0, 0.0])
    exl.AddBox([-s - GAP, SLAB, z[kx]], [-s, SLAB + TM, z[kx]])
    exr = csx.AddExcitation("exr", exc_type=0, exc_val=[1.0, 0.0, 0.0])
    exr.AddBox([s, SLAB, z[kx]], [s + GAP, SLAB + TM, z[kx]])
    # probes, on the same samples as cpw_line.py
    ks = [int(np.argmin(abs(z - zm))) for zm in ZM]
    ig0 = int(np.nonzero(x <= -s - GAP + 1e-12)[0][-1])
    is0 = int(np.nonzero(x >= -s - 1e-12)[0][0])
    jm = int(np.argmin(abs(y - (SLAB + TM / 2))))
    ix = np.nonzero((x >= -s - 1e-12) & (x <= s + 1e-12))[0]
    iy = np.nonzero((y >= SLAB - 1e-12) & (y <= SLAB + TM + 1e-12))[0]
    p, q, r, t_ = int(ix[0]), int(ix[-1]), int(iy[0]), int(iy[-1])
    xa, xb = 0.5 * (x[p - 1] + x[p]), 0.5 * (x[q] + x[q + 1])
    ya, yb = 0.5 * (y[r - 1] + y[r]), 0.5 * (y[t_] + y[t_ + 1])
    names = []
    for st, k0 in enumerate(ks):
        un, inn = [], []
        for n, k in enumerate((k0 - 1, k0, k0 + 1)):
            nm = f"ut{st}{n}"
            pr = csx.AddProbe(nm, p_type=0)
            pr.AddBox([x[is0], y[jm], z[k]], [x[ig0], y[jm], z[k]])   # integral of E from the signal to the ground = V
            un.append(nm)
        for n, k in enumerate((k0 - 1, k0)):
            nm = f"it{st}{n}"
            zh = 0.5 * (z[k] + z[k + 1])
            pr = csx.AddProbe(nm, p_type=1, norm_dir=2)
            pr.AddBox([xa, ya, zh], [xb, yb, zh])
            inn.append(nm)
        names.append((un, inn))
    with tempfile.TemporaryDirectory() as tmp:
        sim_dir = os.path.join(tmp, "cpw")
        kw = {"numThreads": a.threads} if a.threads else {}
        t0 = time.time()
        fdtd.Run(sim_dir, cleanup=True, verbose=0, **kw)
        sec = time.time() - t0
        data = [(UI_data(un, sim_dir, FREQS), UI_data(inn, sim_dir, FREQS)) for un, inn in names]
    rows = []
    zs = [z[k] for k in ks]
    for fi, f in enumerate(FREQS):
        st = []
        for u, i in data:
            st.append(forward_wave([u.ui_f_val[n][fi] for n in range(3)], [i.ui_f_val[n][fi] for n in range(2)]))
        k0 = 2 * np.pi * f / C0
        (t1, a1, z1), (t2, a2, z2) = st
        dz = zs[1] - zs[0]
        ratio = a2 / a1
        ph = np.angle(ratio) * np.sign(t1.real)
        est = abs(t1.real) / (z[ks[0]] - z[ks[0] - 1]) * dz
        beta = (ph + 2 * np.pi * np.round((est - ph) / (2 * np.pi))) / dz
        rows.append({"freq": float(f), "z0": float(z1.real), "z0_imag": float(z1.imag), "z0_station2": float(z2.real), "n_m": float(beta / k0),
                     "n_m_station": float(abs(t1.real) / (z[ks[0]] - z[ks[0] - 1]) / k0), "alpha": float(-np.log(abs(ratio)) / dz)})
    rec = {"case": "cpw", "tool": "openEMS", "mesh": d["mesh"], "cells": d["cells"], "seconds": sec, "threads": a.threads or os.cpu_count(), "per_freq": rows}
    print(json.dumps(rec), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
