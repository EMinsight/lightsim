"""Microstrip-fed patch antenna against measurement (and openEMS, see
compare_openems_patch.py).

Geometry of Sheen, Ali, Abouzahra and Kong, IEEE Trans. MTT 38, 849 (1990):
patch 12.45 mm (x) by 16.0 mm (y) on RT/duroid 5880 (eps_r 2.2, 0.794 mm),
fed by a 2.46 mm microstrip line whose left edge is 2.09 mm from the
patch's left edge. The measured S11 is that of a board built to this
geometry and measured with a vector network analyser up to 13.5 GHz in the
open-access dissertation of L. E. C. Cavalcante (IFPB, Joao Pessoa, 2015,
"Analise e Simulacao de Antenas de Microfita Atraves do Metodo FDTD",
section 7.4, figure 7.7), digitised from that figure
(results/patch_measured.json). The dissertation's appendix (the laminate's
data sheet) gives eps_r = 2.20 +- 0.02 and tan delta = 0.0009 at 10 GHz.

Model: perfect metal sheets of zero thickness (rf.MetalSheet), the ground
a PEC wall at z = 0 (infinite ground and substrate), a 20 mm feed line
(Sheen's length), a 50-ohm lumped port across the substrate at the start of
the line (a sheet of vertical edges over the strip width). Variants:
`--copper` (35 um copper sheets with their surface impedance) and
`--tand` (the laminate's loss tangent as a conductivity at 7.5 GHz),
`--eps` to move the permittivity within its tolerance.

    python benchmarks/rf/patch_antenna.py geometry20 geometry40 geometry80 --device cuda:0 --out results/patch_rtx.jsonl
    python benchmarks/rf/patch_antenna.py --dump geometry40 lines.json      # mesh lines for openEMS
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

MM = 1e-3
PW, PL = 12.45 * MM, 16.0 * MM      # patch along x, y
LW, LX = 2.46 * MM, 2.09 * MM       # line width, offset of its left edge from the patch's left edge
ST, EPS = 0.794 * MM, 2.2
LINE = 20.0 * MM                    # feed line length (Sheen's 50 cells of 0.4 mm)
YP = -LINE                          # port plane
MARGIN = 12.0 * MM
REGION = ([-MARGIN, YP - 1.0 * MM, 0.0], [PW + MARGIN, PL + MARGIN, 12.0 * MM])
F0, FC = 8e9, 4e9
OUTLINE = [(0, 0), (LX, 0), (LX, YP), (LX + LW, YP), (LX + LW, 0), (PW, 0), (PW, PL), (0, PL)]
FREQS = np.linspace(2e9, 14e9, 601)
F_MESH = 14e9
LAYERS = 12


def build(mesh, eps=EPS, copper=False, tand=0.0, run_time=40e-9, shutoff=1e-7, outline=True):
    if mesh.get("type") == "geometry" and outline:
        # the geometry mesh puts the thirds-rule lines at the edges of rectangular sheets but not at the inner
        # edges of a polygon (the sides of the feed line): mesh the patch and the line as two rectangles, then
        # use those lines for the outline
        mesh = build(mesh, eps, copper, tand, run_time, shutoff, outline=False).frozen_mesh()
    sim = ls.Simulation(min=REGION[0], max=REGION[1], mesh=mesh, run_time=run_time, shutoff=shutoff)
    sim.set_boundaries(x=ls.PML(LAYERS), y=ls.PML(LAYERS), z=[ls.PEC_WALL, ls.PML(LAYERS)])
    sigma = 2 * np.pi * 7.5e9 * 8.8541878128e-12 * eps * tand
    sim.add_medium(ls.Medium("substrate", eps=eps, sigma=sigma))
    sim.add_structure(ls.Box([-1, -1, 0], [1, 1, ST]), "substrate")
    kw = dict(conductivity=rf.COPPER, thickness=35e-6) if copper else {}
    # patch and line as one polygon: two sheets that only touch would not join (an edge is metal when both of
    # its end nodes lie inside one sheet, and no node lies on the shared side)
    if outline:
        sim.add_metal_sheet(rf.MetalSheet("z", ST, polygon=OUTLINE, name="patch", **kw))
    else:
        sim.add_metal_sheet(rf.MetalSheet("z", ST, min=[0, 0, ST], max=[PW, PL, ST], name="patch", **kw))
        sim.add_metal_sheet(rf.MetalSheet("z", ST, min=[LX, YP, ST], max=[LX + LW, 0, ST], name="line", **kw))
    sim.add_port(rf.LumpedPort("feed", [LX, YP, 0], [LX + LW, YP, ST], "z", FREQS, signal=ls.GaussianPulse(F0, FC)))
    return sim


def mesh_of(name):
    if name.startswith("geometry"):
        return ls.GeometryMesh(frequency=F_MESH, steps_per_wavelength=float(name[len("geometry"):] or 20))
    raise SystemExit(f"unknown mesh {name}")


def dips(f, s11_db, lo=None, hi=None):
    """Local minima of |S11| in dB below -6 dB: (frequency, dB) with a
    parabola through the three samples around each."""
    out = []
    for i in range(1, len(f) - 1):
        if s11_db[i] < s11_db[i - 1] and s11_db[i] <= s11_db[i + 1] and s11_db[i] < -6:
            if (lo is None or f[i] >= lo) and (hi is None or f[i] <= hi):
                c = np.polyfit(f[i - 1:i + 2] - f[i], s11_db[i - 1:i + 2], 2)
                fm = f[i] - c[1] / (2 * c[0]) if c[0] > 0 else f[i]
                out.append((float(fm), float(np.polyval(c, fm - f[i]))))
    return out


def band_10db(f, s11_db, f_res):
    """-10 dB band around f_res (linear interpolation), or None."""
    i = int(np.argmin(np.abs(f - f_res)))
    if s11_db[i] > -10:
        return None
    a = i
    while a > 0 and s11_db[a] < -10:
        a -= 1
    b = i
    while b < len(f) - 1 and s11_db[b] < -10:
        b += 1
    fa = np.interp(-10, [s11_db[a + 1], s11_db[a]], [f[a + 1], f[a]])
    fb = np.interp(-10, [s11_db[b - 1], s11_db[b]], [f[b - 1], f[b]])
    return float(fa), float(fb)


def summary(f, s11):
    db = 20 * np.log10(np.abs(s11))
    main = dips(f, db, 6.5e9, 8.5e9)
    fr, dr = min(main, key=lambda t: t[1]) if main else (float("nan"), float("nan"))
    return {"f_res": fr, "s11_min_db": dr, "band_10db": band_10db(f, db, fr) if main else None, "dips": dips(f, db)}


def dump(name, path):
    sim = build(mesh_of(name))
    rep = sim.mesh_report()
    lines = {}
    for k, a in enumerate("xyz"):
        n = np.asarray(rep.nodes(a))
        lo_abs = not (a == "z")                       # z: PEC wall below, PML above
        lo = n[0] - (n[1] - n[0]) * np.arange(LAYERS, 0, -1) if lo_abs else np.array([])
        hi = n[-1] + (n[-1] - n[-2]) * np.arange(1, LAYERS + 1)
        lines[a] = np.concatenate([lo, n, hi]).tolist()
    json.dump({"mesh": name, "cells": rep.cells, "layers": LAYERS, "lines": lines}, open(path, "w"))
    print(f"{name}: {rep.cells} cells in the region, lines written to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--copper", action="store_true")
    ap.add_argument("--tand", type=float, default=0.0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dump", nargs=2, metavar=("MESH", "PATH"))
    a = ap.parse_args()
    if a.dump:
        dump(*a.dump)
    for name in a.meshes:
        sim = build(mesh_of(name), eps=a.eps, copper=a.copper, tand=a.tand)
        rep = sim.mesh_report()
        row = {"case": "patch", "mesh": name, "eps": a.eps, "copper": a.copper, "tand": a.tand, "cells": rep.cells, "cells_total": rep.cells_total,
               "min_step": rep.min_step, "dt": sim.time_info()[0], "max_steps": sim.time_info()[1]}
        if not a.report_only:
            t = time.time()
            r = sim.run(device=a.device)
            row["seconds"] = time.time() - t
            row["device"] = a.device
            row["backend"] = r.stats.get("backend")
            row["steps"] = r.stats.get("steps")
            p = rf.port(r, "feed")
            row.update(summary(p["freqs"], p["s11"]))
            row.update({"freqs": p["freqs"].tolist(), "s11_re": p["s11"].real.tolist(), "s11_im": p["s11"].imag.tolist(),
                        "z_re": p["z"].real.tolist(), "z_im": p["z"].imag.tolist()})
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, list)}), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
