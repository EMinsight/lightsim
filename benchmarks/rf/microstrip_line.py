"""Characteristic impedance and effective permittivity of a microstrip line
measured in the FDTD run (not the port-mode solve): lightsim here, openEMS
on the same mesh lines in compare_openems_microstrip.py.

The line of lightsim's `rf_microstrip` case (Sheen et al.'s substrate):
eps_r 2.2, 0.794 mm, strip 2.46 mm wide and of zero thickness, ground a PEC
wall, the line running through the absorbing layers at both ends. lightsim
launches the quasi-TEM wave with a mode source (the profile of rf.tem_mode)
and records E and H in the frequency domain; the line voltage (E along z
under the middle of the strip) on three node planes and the current (H
around the strip) on the two planes between them give

    beta = sqrt(-V' I' / (V I)),   Z0 = sqrt(V V' / (I I')),

the formulas of openEMS's microstrip port (V' and I' the differences over
the planes' distances), which do not depend on reflections. References:
Hammerstad and Jensen (static Z0 and eps_eff) and Kirschning and Jansen
(eps_eff against frequency).

    python benchmarks/rf/microstrip_line.py geometry20 geometry40 --device cuda:0 [--out file.jsonl]
    python benchmarks/rf/microstrip_line.py --dump geometry40 lines.json
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

MM = 1e-3
C0 = 299792458.0
ETA0 = 376.730313412                 # lightsim's H fields are eta0 H (V/m)
ER, HS, W = 2.2, 0.794 * MM, 2.46 * MM
L = 60 * MM                          # line length in the region (it continues through the absorbing layers)
YW, ZT = 12 * MM, 8 * MM             # half-width and height of the region
XS, XM = -L / 2 + 10 * MM, 5 * MM    # source plane, measurement plane
FREQS = [2e9, 4e9, 6e9, 8e9, 10e9]
F_MESH = 10e9
LAYERS = 12


def hammerstad_jensen(er=ER, h=HS, w=W):
    u = w / h
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    fu = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z01 = 376.730313412 / (2 * np.pi) * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))
    return z01 / np.sqrt(ee), ee


def kirschning_jansen(f, er=ER, h=HS, w=W):
    """eps_eff(f) of Kirschning and Jansen (Electron. Lett. 18, 272, 1982)."""
    _, e0 = hammerstad_jensen(er, h, w)
    u = w / h
    fn = np.asarray(f) * h / 1e6           # GHz mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - np.exp(-((er / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - e0) / (1 + p)


def build(mesh, run_time=3e-9):
    sim = ls.Simulation(min=[-L / 2, -YW, 0], max=[L / 2, YW, ZT], mesh=mesh, run_time=run_time)
    sim.set_boundaries(x=ls.PML(LAYERS), y=ls.PML(LAYERS), z=[ls.PEC_WALL, ls.PML(LAYERS)])
    sim.add_medium(ls.Medium("substrate", eps=ER))
    sim.add_structure(ls.Box([-1, -1, 0], [1, 1, HS]), "substrate")
    sim.add_metal_sheet(rf.MetalSheet("z", HS, min=[-1, -W / 2, HS], max=[1, W / 2, HS], name="strip"))
    return sim


def mesh_of(name):
    return ls.GeometryMesh(frequency=F_MESH, steps_per_wavelength=float(name[len("geometry"):] or 20))


def nodes_of(sim):
    g = sim.grid()
    return [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(a) for a in g]


def measure(sim, device):
    xs_lo, xs_hi = [XS, -YW, 0], [XS, YW, ZT]
    tm = rf.tem_mode(sim, "x", XS, xs_lo, xs_hi, [XS, 0, HS], 6e9)
    sim.add_source(ls.ModeSource(0, XS, "+", xs_lo, xs_hi, tm["profile"], ls.GaussianPulse(6e9, 3e9), name="tem"))
    nd = nodes_of(sim)
    i0 = int(np.argmin(abs(nd[0] - XM)))
    pad = 4 * (nd[1][1] - nd[1][0])
    sim.add_monitor(ls.DFTMonitor("pl", [nd[0][i0 - 2], -W / 2 - 4 * MM, 0], [nd[0][i0 + 2], W / 2 + 4 * MM, 2 * HS + pad], FREQS, ["Ez", "Hy", "Hz"]))
    t = time.time()
    res = sim.run(device=device)
    sec = time.time() - t
    raw = res.raw["dft"]["pl"]["fields"]
    arr = {c: np.asarray(res.field("pl", c)) for c in ("Ez", "Hy", "Hz")}
    org = {c: raw[c]["origin"] for c in ("Ez", "Hy", "Hz")}
    x, y, z = nd
    kh = int(np.argmin(abs(z - HS)))
    jc = int(np.argmin(abs(y)))
    inside = np.nonzero((y >= -W / 2 - 1e-9) & (y <= W / 2 + 1e-9))[0]
    js0, js1 = int(inside[0]), int(inside[-1])
    dual = lambda a, i: 0.5 * (a[i + 1] - a[i - 1])  # noqa: E731
    out = []
    for fi, f in enumerate(FREQS):
        def at(c, i, j, k):
            o = org[c]
            return arr[c][fi, i - o[0], j - o[1], k - o[2]]

        def volt(i):
            return -sum(at("Ez", i, jc, k) * (z[k + 1] - z[k]) for k in range(kh))

        def curr(i):  # H plane between nodes i and i + 1; loop around the strip, counter-clockwise about +x
            s = 0
            for j in range(js0, js1 + 1):
                s += (at("Hy", i, j, kh - 1) - at("Hy", i, j, kh)) * dual(y, j)
            s += (at("Hz", i, js1, kh) - at("Hz", i, js0 - 1, kh)) * dual(z, kh)
            return s / ETA0

        v1, v2, v3 = volt(i0 - 1), volt(i0), volt(i0 + 1)
        ia, ib = curr(i0 - 1), curr(i0)
        dv = (v3 - v1) / (x[i0 + 1] - x[i0 - 1])
        di = (ib - ia) / (0.5 * (x[i0 + 1] - x[i0 - 1]))
        it = 0.5 * (ia + ib)
        beta = np.sqrt(-dv * di / (it * v2))
        beta = beta if beta.real > 0 else -beta
        z0 = np.sqrt(v2 * dv / (it * di))
        z0 = z0 if z0.real > 0 else -z0
        k0 = 2 * np.pi * f / C0
        out.append({"freq": f, "z0": float(z0.real), "z0_imag": float(z0.imag), "eps_eff": float((beta.real / k0) ** 2), "alpha": float(abs(beta.imag))})
    return out, res, sec, tm


def dump(name, path):
    sim = build(mesh_of(name))
    rep = sim.mesh_report()
    lines = {}
    for a in "xyz":
        n = np.asarray(rep.nodes(a))
        lo = n[0] - (n[1] - n[0]) * np.arange(LAYERS, 0, -1) if a != "z" else np.array([])
        hi = n[-1] + (n[-1] - n[-2]) * np.arange(1, LAYERS + 1)
        lines[a] = np.concatenate([lo, n, hi]).tolist()
    json.dump({"mesh": name, "cells": rep.cells, "layers": LAYERS, "lines": lines, "region": [[-L / 2, -YW, 0], [L / 2, YW, ZT]]}, open(path, "w"))
    print(f"{name}: {rep.cells} cells in the region, lines written to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", nargs=2, metavar=("MESH", "PATH"))
    a = ap.parse_args()
    if a.dump:
        dump(*a.dump)
    z_hj, e_hj = hammerstad_jensen()
    for name in a.meshes:
        sim = build(mesh_of(name))
        rows, res, sec, tm = measure(sim, a.device)
        row = {"case": "microstrip", "tool": "lightsim", "mesh": name, "cells": sim.mesh_report().cells, "device": a.device, "backend": res.stats.get("backend"),
               "steps": res.stats.get("steps"), "seconds": sec, "port_mode_z0": tm["z0"], "port_mode_eps_eff": tm["neff"] ** 2,
               "z0_hj": float(z_hj), "eps_eff_hj": float(e_hj), "eps_eff_kj": [float(v) for v in kirschning_jansen(FREQS)], "per_freq": rows}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
