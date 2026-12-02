"""Coplanar line of the lithium tantalate modulator (benchmarks/electro_optic/
lt_modulator.py, arXiv:2407.16324): characteristic impedance and microwave
index from lightsim's FDTD run, from rf.tem_mode (quasi-static on the FDTD
grid) and from the quasi-TEM model of the electro-optic pipeline (2-D finite
elements); openEMS on the same mesh lines in compare_openems_cpw.py.

The cross-section of lt_modulator.py's default ("as stated") variant, made
lossless so that the three agree on what they model: x-cut LiTaO3 film
600 nm etched halfway (300 nm slab), ribs 1.2 um wide at the base with 70
degree sidewalls centred in the 6 um gaps, 19 um signal electrode, 100 um
grounds, 0.8 um perfect-metal electrodes on the slab inside 1.4 um of SiO2
(3.9), 4.7 um buried oxide, 150 um of silicon (11.7) with an insulating
bottom, 150 um of air on top, 10 um beyond the grounds; the static
permittivity of LiTaO3 is 43 along the optic axis (lateral, x) and 41.1
across it (the pipeline's values). x lateral, y vertical, z along the line.

FDTD: PMC walls on the four sides (the insulating outer boundary of the
statics), absorbing layers at both ends of the line, the quasi-TEM wave
launched with a mode source; the gap voltage (E across the left gap at the
electrodes' mid-height) on three node planes and the current around the
signal electrode on the planes between them give the forward wave's
amplitude and V / I (exact relations for equally spaced planes) at two
stations 250 um apart, whose phase difference gives the microwave index.

    python benchmarks/rf/cpw_line.py geometry --device cuda:0 [--out file.jsonl]
    python benchmarks/rf/cpw_line.py --static              # tem_mode and the pipeline's model (CPU)
    python benchmarks/rf/cpw_line.py --dump geometry lines.json
"""
import argparse
import json
import math
import time

import numpy as np

import lightsim as ls
from lightsim import rf

UM = 1e-6
C0 = 299792458.0
ETA0 = 376.730313412
FILM, SLAB, WB, ANGLE = 0.6 * UM, 0.3 * UM, 1.2 * UM, 70.0
GAP, SIG, GND, TM, CLAD = 6 * UM, 19 * UM, 100 * UM, 0.8 * UM, 1.4 * UM
BOX, SUB, AIR, PAD = 4.7 * UM, 150 * UM, 150 * UM, 10 * UM
EPS_LT = (43.0, 41.1, 41.1)
XW = SIG / 2 + GAP + GND + PAD
YLO, YHI = -BOX - SUB, SLAB + CLAD + AIR
LZ = 700 * UM
ZS, ZM = 100 * UM, (300 * UM, 550 * UM)     # source plane, two measurement stations
FREQS = [25e9, 50e9, 75e9, 100e9]
PULSE = (60e9, 18e9)                       # Gaussian: centre, standard deviation of the spectrum (little DC: the
                                           # signal conductor is floating, a static charge would stay on it)
LAYERS = 12


def rib_vertices(xc):
    h = FILM - SLAB
    wt = WB - 2 * h / math.tan(math.radians(ANGLE))
    return [(xc - WB / 2, SLAB), (xc + WB / 2, SLAB), (xc + wt / 2, FILM), (xc - wt / 2, FILM)]


def section(sim):
    sim.add_medium(ls.Medium("Si", eps=11.7))
    sim.add_medium(ls.Medium("SiO2", eps=3.9))
    sim.add_medium(ls.Medium("LT", eps=list(EPS_LT)))
    sim.add_medium(rf.Metal("metal"))
    big = 1.0
    sim.add_structure(ls.Box([-big, YLO - big, -big], [big, -BOX, big]), "Si")
    sim.add_structure(ls.Box([-big, -BOX, -big], [big, SLAB + CLAD, big]), "SiO2")
    sim.add_structure(ls.Box([-big, 0, -big], [big, SLAB, big]), "LT")
    c = SIG / 2 + GAP / 2
    for xc in (-c, c):
        sim.add_structure(ls.PolySlab(rib_vertices(xc), -big, big, "z"), "LT")
    s = SIG / 2
    sim.add_structure(ls.Box([-s, SLAB, -big], [s, SLAB + TM, big]), "metal")
    sim.add_structure(ls.Box([-s - GAP - GND, SLAB, -big], [-s - GAP, SLAB + TM, big]), "metal")
    sim.add_structure(ls.Box([s + GAP, SLAB, -big], [s + GAP + GND, SLAB + TM, big]), "metal")


def build(mesh, run_time=110e-12):
    sim = ls.Simulation(min=[-XW, YLO, 0], max=[XW, YHI, LZ], mesh=mesh, run_time=run_time)
    sim.set_boundaries(x=ls.PMC_WALL, y=ls.PMC_WALL, z=ls.PML(LAYERS))
    section(sim)
    return sim


def mesh_of(name, f_max=100e9):
    spw = float(name[len("geometry"):] or 20)
    return ls.GeometryMesh(frequency=f_max, steps_per_wavelength=spw)


def nodes_of(sim):
    g = sim.grid()
    return [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(a) for a in g]


def static_mode(sim, z, freq=50e9):
    return rf.tem_mode(sim, "z", z, [-XW, YLO, z], [XW, YHI, z], [0, SLAB + TM / 2, z], freq, walls="open")


def forward_wave(v, i, full=False):
    """Forward wave on three equally spaced node planes (v[0..2]) and the two
    half planes between them (i[0..1]): (theta = beta * spacing, V+ / I+)
    or, with ``full``, (theta, V+ at the middle plane, V+ / I+). The forward
    wave is the larger of the two."""
    th = np.arccos(complex((v[0] + v[2]) / (2 * v[1])))
    best = None
    for t in (th, -th):
        e = np.exp(1j * t)
        a = (v[2] - v[1] / e) / (e - 1 / e)
        b = v[1] - a
        ai = (i[1] * np.exp(0.5j * t) - i[0] * np.exp(-0.5j * t)) / (e - 1 / e)
        if best is None or abs(a) / max(abs(b), 1e-300) > best[0]:
            best = (abs(a) / max(abs(b), 1e-300), t, a, a / ai)
    return (best[1], best[2], best[3]) if full else (best[1], best[3])


def two_stations(st, zs, dzs, f):
    """Microwave index and attenuation from the forward waves of two stations
    (theta, V+, Z) at z = zs: the phase difference, on the branch nearest
    the first station's per-cell estimate."""
    k0 = 2 * np.pi * f / C0
    (t1, a1, z1), (t2, a2, z2) = st
    dz = zs[1] - zs[0]
    ratio = a2 / a1
    ph = np.angle(ratio) * np.sign(t1.real)
    est = abs(t1.real) / dzs[0] * dz
    beta = (ph + 2 * np.pi * np.round((est - ph) / (2 * np.pi))) / dz
    return {"freq": f, "z0": float(z1.real), "z0_imag": float(z1.imag), "z0_station2": float(z2.real), "n_m": float(beta / k0),
            "n_m_station": float(abs(t1.real) / dzs[0] / k0), "alpha": float(-np.log(abs(ratio)) / dz)}


def probes(x, y, z, jm):
    """Gap voltage and electrode current on the samples of the grid (functions of a field accessor at(c, i, j, k))."""
    s = SIG / 2
    # left gap: from the ground's edge node to the signal's edge node
    ig0 = int(np.nonzero(x <= -s - GAP + 1e-12)[0][-1])
    is0 = int(np.nonzero(x >= -s - 1e-12)[0][0])
    # loop around the signal electrode on the dual grid: half a cell outside its outermost nodes p..q (x), r..t (y)
    inside_x = np.nonzero((x >= -s - 1e-12) & (x <= s + 1e-12))[0]
    inside_y = np.nonzero((y >= SLAB - 1e-12) & (y <= SLAB + TM + 1e-12))[0]
    p, q = int(inside_x[0]), int(inside_x[-1])
    r, t_ = int(inside_y[0]), int(inside_y[-1])
    dual = lambda a, i: 0.5 * (a[i + 1] - a[i - 1])  # noqa: E731

    def volt(at, k):  # signal minus ground: -int E . dl from the ground to the signal
        return -sum(at("Ex", i, jm, k) * (x[i + 1] - x[i]) for i in range(ig0, is0))

    def curr(at, k):  # H half plane between z nodes k and k + 1; counter-clockwise about +z
        c = 0
        for i in range(p, q + 1):  # Hx at (x node i, y half): below (index r - 1) and above (index t)
            c += (at("Hx", i, r - 1, k) - at("Hx", i, t_, k)) * dual(x, i)
        for j in range(r, t_ + 1):  # Hy at (x half, y node j): right (index q) and left (index p - 1)
            c += (at("Hy", q, j, k) - at("Hy", p - 1, j, k)) * dual(y, j)
        return c / ETA0

    return {"volt": volt, "curr": curr, "ig0": ig0, "is0": is0, "loop": (p, q, r, t_)}


def measure(sim, device):
    tm = static_mode(sim, ZS)
    lo, hi = [-XW, YLO, ZS], [XW, YHI, ZS]
    sim.add_source(ls.ModeSource(2, ZS, "+", lo, hi, tm["profile"], ls.GaussianPulse(*PULSE), name="tem"))
    x, y, z = nodes_of(sim)
    ks = [int(np.argmin(abs(z - zm))) for zm in ZM]
    s = SIG / 2
    jm = int(np.argmin(abs(y - (SLAB + TM / 2))))
    for n, k0 in enumerate(ks):
        sim.add_monitor(ls.DFTMonitor(f"pl{n}", [-s - GAP - 10 * UM, SLAB - 6 * UM, z[k0 - 2]], [s + GAP, SLAB + TM + 6 * UM, z[k0 + 2]], FREQS, ["Ex", "Hx", "Hy"]))
    t = time.time()
    res = sim.run(device=device)
    sec = time.time() - t
    vi = probes(x, y, z, jm)
    data = []
    for n, k0 in enumerate(ks):
        raw = res.raw["dft"][f"pl{n}"]["fields"]
        arr = {c: np.asarray(res.field(f"pl{n}", c)) for c in ("Ex", "Hx", "Hy")}
        org = {c: raw[c]["origin"] for c in ("Ex", "Hx", "Hy")}
        data.append((k0, arr, org))
    rows = []
    for fi, f in enumerate(FREQS):
        st = []
        for k0, arr, org in data:
            def at(c, i, j, k):
                o = org[c]
                return arr[c][fi, i - o[0], j - o[1], k - o[2]]
            v = [vi["volt"](at, k) for k in (k0 - 1, k0, k0 + 1)]
            cur = [vi["curr"](at, k) for k in (k0 - 1, k0)]
            st.append(forward_wave(v, cur, full=True))
        rows.append(two_stations(st, [z[k] for k in ks], [z[k] - z[k - 1] for k in ks], f))
    return rows, res, sec, tm


def pipeline_line():
    """The electro-optic pipeline's quasi-TEM line (its Z0 and n_m come from the capacitances alone)."""
    import importlib.util
    import pathlib

    import lightsim.electro_optic as eo

    p = pathlib.Path(__file__).resolve().parents[1] / "electro_optic" / "lt_modulator.py"
    spec_mod = importlib.util.spec_from_file_location("lt_modulator", p)
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    sp = mod.spec(sigma_si=0.0)          # (Z0 and n_m of the statics do not depend on the losses)
    sp["device"]["tfln"]["crystal_tan_delta"] = 0.0
    sp.pop("modulator", None)
    sp["waveguides"] = []
    t = time.time()
    r = eo.run(sp)
    return {"z0": r["line"]["Z0"], "n_m": r["line"]["n_m"], "seconds": time.time() - t}


def dump(name, path):
    sim = build(mesh_of(name))
    rep = sim.mesh_report()
    lines = {}
    for a in "xyz":
        n = np.asarray(rep.nodes(a))
        if a == "z":
            n = np.concatenate([n[0] - (n[1] - n[0]) * np.arange(LAYERS, 0, -1), n, n[-1] + (n[-1] - n[-2]) * np.arange(1, LAYERS + 1)])
        lines[a] = n.tolist()
    json.dump({"mesh": name, "cells": rep.cells, "layers": LAYERS, "lines": lines, "dt": sim.time_info()[0], "run_time": sim.run_time}, open(path, "w"))
    print(f"{name}: {rep.cells} cells in the region, lines written to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--dump", nargs=2, metavar=("MESH", "PATH"))
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.dump:
        dump(*a.dump)
    if a.static:
        for name in a.meshes or ["geometry"]:
            sim = build(mesh_of(name))
            t = time.time()
            tm = static_mode(sim, LZ / 2)
            row = {"case": "cpw", "tool": "lightsim tem_mode", "mesh": name, "cells": sim.mesh_report().cells, "z0": tm["z0"], "n_m": tm["neff"], "seconds": time.time() - t, "device": "cpu"}
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
        row = {"case": "cpw", "tool": "electro-optic pipeline (2-D FEM statics)", **pipeline_line()}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        return
    for name in a.meshes:
        sim = build(mesh_of(name))
        rep = sim.mesh_report()
        if a.report_only:
            print(name, rep.cells, rep.min_step, sim.time_info())
            continue
        rows, res, sec, tm = measure(sim, a.device)
        row = {"case": "cpw", "tool": "lightsim FDTD", "mesh": name, "cells": rep.cells, "device": a.device, "backend": res.stats.get("backend"), "steps": res.stats.get("steps"),
               "seconds": sec, "static_z0": tm["z0"], "static_n_m": tm["neff"], "per_freq": rows}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
