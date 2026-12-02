"""FDTD check of the electro-optic perturbation: a thin-film lithium niobate
rib whose permittivity is the Pockels-perturbed tensor (off-diagonal terms
included) of the electrode field at +-V, run in the FDTD engine (tensor-grid
medium), against the first-order perturbation of the finite-element mode,
the finite-element re-solve and a finite-difference mode solver re-solved
with the complete tensor.

The cross-section is the antenna sensor's (antenna_sensor.py): x-cut
LiNbO3, 600 nm film, 300 nm slab, 800 nm top width, 70 degree sidewalls,
4.7 um oxide, electrodes 5 um apart (stack of C. Wang et al., Nature 562,
101 (2018)). The electrode field per volt comes from the 2-D finite-element
statics; V0 = 50 V makes dn_eff about 1e-3 so the FDTD phase is well above
its round-off. The electrodes are left out of the optical runs (their
absorption is the same at every voltage).

    PYTHONPATH=python python3 benchmarks/electro_optic/fdtd_perturbation.py --device cuda:0 --out results/fdtd_perturbation.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

import lightsim as ls
import lightsim.electro_optic as eo
from lightsim import modes as lm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from antenna_sensor import LAM, P, UM, sensor_tfln, waveguide  # noqa: E402

C0 = 299792458.0
F0 = C0 / LAM
V0 = 50.0
N_SIO2 = 1.444
XL, XH, YL, YH = -3.0 * UM, 3.0 * UM, -1.5 * UM, 1.5 * UM


def rib_geometry():
    p = P
    h = p["film"] - p["slab"]
    wb = p["width_top"] + 2 * h / math.tan(math.radians(p["sidewall"]))
    return wb, p["width_top"], p["slab"], p["film"]


def inside_ln(x, y, margin=0.0):
    """Points inside the slab or the rib (shrunk by `margin`)."""
    wb, wt, ys, yf = rib_geometry()
    slab = (y >= margin) & (y <= ys - margin)
    t = np.clip((y - ys) / (yf - ys), 0.0, 1.0)
    half = 0.5 * (wb + (wt - wb) * t)
    rib = (y >= ys - margin) & (y <= yf - margin) & (np.abs(x) <= half - margin)
    return slab | rib


def statics_and_first_order():
    """2-D statics (field per volt on a sample grid), first-order dn_eff and
    the finite-element re-solves at +-V0."""
    h = 10e-9
    xs = np.arange(-4.0 * UM, 4.0 * UM + 1e-12, h)
    ys = np.arange(0.0, P["film"] + 1e-12, h)
    t = time.time()
    r = eo.run({"wavelength": LAM, "device": {"tfln": sensor_tfln()}, "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0}},
                "waveguides": [waveguide()], "checks": {"diagonal_only": True, "resolve_voltage": V0},
                "export_field": {"x": xs.tolist(), "y": ys.tolist()}})
    secs = time.time() - t
    f = r["field"]
    shape = (len(xs), len(ys))
    E = np.stack([np.asarray(f[c]).reshape(shape) for c in ("Ex", "Ey", "Ez")], axis=-1)
    w = r["waveguides"]["rib"]
    return xs, ys, E, w, secs


def tensor_samples(xs, ys, E, volts, diagonal_only=False):
    """Perturbed optical permittivity (simulation frame) on the sample grid:
    the field of the nearest point strictly inside the crystal fills the
    samples outside it, so the FDTD's trilinear lookups near a crystal face
    use crystal values only."""
    from scipy.ndimage import distance_transform_edt

    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ins = inside_ln(X, Y, margin=1e-9)
    _, (ii, jj) = distance_transform_edt(~ins, return_indices=True)
    Ef = E[ii, jj]
    c = eo.crystal("LiNbO3", LAM)
    eps_cr = np.diag([c["n_o"] ** 2, c["n_o"] ** 2, c["n_e"] ** 2]).tolist()
    rot = eo.cut("x-cut")
    out = np.zeros(X.shape + (3, 3))
    cache = {}
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            e = tuple(np.round(Ef[i, j] * volts, 6))
            if e not in cache:
                ex, lin, diag = eo.perturbed_eps(c["r"], eps_cr, rot, e)
                cache[e] = np.asarray(diag if diagonal_only else ex)
            out[i, j] = cache[e]
    return out


def fdtd_scene(tensor, xs, ys, mesh_h, length, with_tensor=True):
    p = P
    wb, wt, ysl, yf = rib_geometry()
    sim = ls.Simulation(min=(XL, YL, 0.0), max=(XH, YH, length), mesh=ls.UniformMesh(mesh_h), run_time=0.5e-12, shutoff=1e-8)
    sim.add_medium(ls.Medium("sio2", n=N_SIO2))
    sim.add_structure(ls.Box((-1, -1, -1), (1, 0.0, 1)), "sio2")
    if with_tensor:
        nx, ny = len(xs), len(ys)
        samples = [tensor[i, j] for i in range(nx) for j in range(ny) for _ in range(2)]
        sim.add_medium(eo.tensor_medium("ln", samples, (xs[0], ys[0], -1.0), (xs[-1], ys[-1], 1.0), (nx, ny, 2)))
    else:
        sim.add_medium(ls.Medium("ln", eps=[float(tensor[0, 0][q, q]) for q in range(3)]))
    sim.add_structure(ls.Box((-1, 0.0, -1), (1, ysl, 1)), "ln")
    verts = [(-wb / 2, ysl), (wb / 2, ysl), (wt / 2, yf), (-wt / 2, yf)]
    sim.add_structure(ls.PolySlab(verts, -1, 1, axis="z"), "ln")
    return sim


def compare(res):
    d1, dd = res["fem"]["first_order"], res["fem"]["first_order_diagonal_only"]
    fd, fdtd = res["fd_mode_solver"], res["fdtd"]
    return {
        "fdtd_odd_vs_first_order": fdtd["odd"] / d1 - 1,
        "fd_odd_vs_first_order": fd["odd"] / d1 - 1,
        "fem_resolve_odd_vs_first_order": res["fem"]["resolve_odd"] / d1 - 1,
        "fdtd_diagonal_only_vs_first_order_diagonal_only": fdtd["odd_diagonal_only"] / dd - 1,
        "fd_diagonal_only_vs_first_order_diagonal_only": fd["odd_diagonal_only"] / dd - 1,
        "off_diagonal_share_fem": 1 - dd / d1,
        "off_diagonal_share_fd": 1 - fd["odd_diagonal_only"] / fd["odd"],
        "off_diagonal_share_fdtd": 1 - fdtd["odd_diagonal_only"] / fdtd["odd"],
        "second_order_fdtd": 0.5 * (fdtd["plus"] + fdtd["minus"]) / abs(d1),
        "second_order_fd": 0.5 * (fd["plus"] + fd["minus"]) / abs(d1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mesh", type=float, default=25e-9)
    ap.add_argument("--length", type=float, default=26e-6)
    ap.add_argument("--fd-step", type=float, default=20e-9)
    ap.add_argument("--skip-fdtd", action="store_true")
    ap.add_argument("--skip-fd", action="store_true", help="leave out the finite-difference re-solve (CPU work, run it outside a GPU job)")
    ap.add_argument("--tensors", default=None, help="cache file (.npz) of the perturbed tensor samples")
    ap.add_argument("--merge", nargs=2, default=None, help="FDTD_JSON FD_JSON: combine two partial results into --out")
    args = ap.parse_args()
    if args.merge:
        a, b = (json.load(open(f)) for f in args.merge)
        a["fd_mode_solver"] = b["fd_mode_solver"]
        a["comparison"] = compare(a)
        print(json.dumps(a["comparison"]))
        json.dump(a, open(args.out, "w"), indent=1)
        return
    res = {"V0": V0, "wavelength": LAM, "mesh": args.mesh, "length": args.length, "device": args.device}
    xs, ys, E, w, secs = statics_and_first_order()
    d1, dd = w["dneff_dV"] * V0, w["dneff_dV_diagonal_only"] * V0
    res["fem"] = {"seconds": secs, "neff": w["neff"], "first_order": d1, "first_order_diagonal_only": dd,
                  "resolve_plus": w["resolve"]["dneff_plus"], "resolve_minus": w["resolve"]["dneff_minus"],
                  "resolve_odd": 0.5 * (w["resolve"]["dneff_plus"] - w["resolve"]["dneff_minus"])}
    print("FEM:", json.dumps(res["fem"]))
    # samples over the whole x range of the FDTD grid (absorbing layers included)
    keys = ("0", "+", "-", "+d", "-d")
    if args.tensors and os.path.exists(args.tensors):
        z = np.load(args.tensors)
        tens = {k: z["t" + str(i)] for i, k in enumerate(keys)}
    else:
        tens = {}
        for key, v, diag in (("0", 0.0, False), ("+", V0, False), ("-", -V0, False), ("+d", V0, True), ("-d", -V0, True)):
            tens[key] = tensor_samples(xs, ys, E, v, diag)
        if args.tensors:
            np.savez_compressed(args.tensors, **{"t" + str(i): tens[k] for i, k in enumerate(keys)})
    k0 = 2 * math.pi / LAM
    # finite-difference mode solver with the complete tensor (closed walls 3 um away)
    h = args.fd_step
    nxn = np.arange(XL, XH + 1e-12, h)
    nyn = np.arange(YL, YH + 1e-12, h)
    pos = lm._positions(nxn, nyn)
    from scipy.interpolate import RegularGridInterpolator

    def fd_eps(T):
        comps = {}
        for name, row in (("ex", 0), ("ey", 1), ("ez", 2)):
            X, Y = pos[name]
            ins = inside_ln(X, Y)
            bg = np.where(Y < 0.0, N_SIO2 ** 2, 1.0)
            vals = {}
            for col in range(3):
                it = RegularGridInterpolator((xs, ys), T[:, :, row, col], bounds_error=False, fill_value=None)
                v = it(np.stack([np.clip(X, xs[0], xs[-1]), np.clip(Y, ys[0], ys[-1])], axis=-1))
                vals[col] = np.where(ins, v, bg if col == row else 0.0)
            comps[name] = vals
        eps = (comps["ex"][0], comps["ey"][1], comps["ez"][2])
        off = {"xy": comps["ex"][1], "xz": comps["ex"][2], "yx": comps["ey"][0], "yz": comps["ey"][2], "zx": comps["ez"][0], "zy": comps["ez"][1]}
        return eps, off

    fd = {}
    t = time.time()
    for key in (() if args.skip_fd else ("0", "+", "-", "+d", "-d")):
        eps, off = fd_eps(tens[key])
        m = lm.solve_fields(eps, nxn, nyn, F0, num_modes=1, target_neff=w["neff"], eps_off=off)
        fd[key] = float(np.real(m[0]["neff"]))
    if not args.skip_fd:
        res["fd_mode_solver"] = {"step": h, "seconds": time.time() - t, "neff": fd, "odd": 0.5 * (fd["+"] - fd["-"]), "plus": fd["+"] - fd["0"],
                             "minus": fd["-"] - fd["0"], "odd_diagonal_only": 0.5 * (fd["+d"] - fd["-d"])}
        print("FD:", json.dumps(res["fd_mode_solver"]))
    if not args.skip_fdtd:
        # FDTD: mode launched at z = 1.5 um, phase between two planes 16 um apart
        z1, z2 = 0.23 * args.length, 0.85 * args.length
        sim0 = fdtd_scene(tens["0"], xs, ys, args.mesh, args.length, with_tensor=False)
        mw = ((XL + 0.4 * UM, YL + 0.4 * UM, 1.5e-6), (XH - 0.4 * UM, YH - 0.4 * UM, 1.5e-6))
        mode = lm.solve_modes(sim0, 2, 1.5e-6, mw[0], mw[1], F0, num_modes=1, target_neff=w["neff"])[0]
        runs = {}
        a1 = None
        for key in ("0", "+", "-", "+d", "-d"):
            sim = fdtd_scene(tens[key], xs, ys, args.mesh, args.length)
            sim.add_source(ls.ModeSource(2, 1.5e-6, "+", mw[0], mw[1], mode.profile, ls.GaussianPulse(F0, 0.1 * F0)))
            for nm, z in (("a", z1), ("b", z2)):
                sim.add_monitor(ls.DFTMonitor(nm, (XL, YL, z), (XH, YH, z), [F0], components=("Ex", "Ey")))
            t = time.time()
            r = sim.run(device=args.device)
            dt_run = time.time() - t
            ea = [np.asarray(r.field("a", c))[0] for c in ("Ex", "Ey")]
            eb = [np.asarray(r.field("b", c))[0] for c in ("Ex", "Ey")]
            if a1 is None:
                a1 = ea
            pa = sum(np.vdot(a1[q], ea[q]) for q in range(2))
            pb = sum(np.vdot(a1[q], eb[q]) for q in range(2))
            g = sim.grid()
            dz = float(g[2][r.raw["dft"]["b"]["fields"]["Ex"]["origin"][2]] - g[2][r.raw["dft"]["a"]["fields"]["Ex"]["origin"][2]])
            ph = np.angle(pb / pa)
            guess = k0 * w["neff"] * dz
            ph += 2 * np.pi * np.round((guess - ph) / (2 * np.pi))
            st = r.stats
            cells = int(np.prod([len(a) - 1 for a in g]))
            runs[key] = {"neff": float(ph / (k0 * dz)), "seconds": dt_run, "steps": int(st["steps"]), "cells": cells,
                         "gcells_per_s": cells * int(st["steps"]) / dt_run / 1e9, "dz": dz}
            print(key, json.dumps(runs[key]))
        n = {k: v["neff"] for k, v in runs.items()}
        res["fdtd"] = {"runs": runs, "odd": 0.5 * (n["+"] - n["-"]), "plus": n["+"] - n["0"], "minus": n["-"] - n["0"],
                       "odd_diagonal_only": 0.5 * (n["+d"] - n["-d"]), "dt": sim.time_info()[0]}
        if "fd_mode_solver" in res:
            res["comparison"] = compare(res)
            print("comparison:", json.dumps(res["comparison"]))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
