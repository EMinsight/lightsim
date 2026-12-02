"""Losses of transmission lines from rf.tem_mode (conductor and dielectric,
the perturbation method) against closed forms and against lossy FDTD runs.

Studies:

* `coax`: circular coaxial line (a = 1 mm, b = 2.3 mm, eps_r 2.2,
  tan delta 1e-3, copper, 10 GHz) on uniform grids of 4 to 64 cells per inner
  radius, axis on a node and off it: attenuation of the conductors and of
  the dielectric against the closed forms
  `alpha_c = R_s (1/a + 1/b) / (2 eta ln(b/a))`, `alpha_d = pi f sqrt(eps_r) tan(delta) / c`.
* `microstrip`: the line of the rf_microstrip case with a strip 1/8 of the
  substrate thick (a metal body), copper, tan delta 1e-3, 5 GHz: conductor
  loss against Pucel, Masse and Hartwig (IEEE MTT 16, 342, 1968, with the
  1968 correction; the w/h >= 2 formula with the effective width
  w' = w + t/pi (1 + ln(2h/t)) as in the open University of Houston ECE 6340
  notes), evaluated with the solve's own Z0; dielectric loss against the
  exact first-order value `alpha_d = (k0 tan(delta) / 2) eps_r (d eps_eff / d eps_r) / sqrt(eps_eff)`
  (the derivative by central differences of two lossless solves) and against
  the filling-factor formula `q k0 tan(delta) eps_r / (2 sqrt(eps_eff))`.
* `fdtd`: lossy lines in the FDTD run (conductors with their surface
  impedance, `rf.Metal(conductivity=)`, a conductive dielectric): the forward
  wave's attenuation and phase constant between two stations 40 mm apart and
  its V / I, against rf.tem_mode on the same grid. A parallel-plate line
  (flat metal faces only; conductor loss only), a square coaxial line (inner
  2 mm, outer 4.6 mm: every face on a node plane) and the circular one
  (staircased surfaces). The FDTD's surface impedance sits on the metal's
  surface samples and the H samples inside the metal are held at zero (left
  free, as `LIGHTSIM_RF_BREAK=sibc_shunt` does, the first cell inside would
  shunt the surface impedance with the inductance mu0 d and keep the fraction
  F = 1 / ((1 + r)^2 + r^2), r = delta / (2 d), of the conductor loss: delta
  the skin depth, d the cell normal to the face; `shunt_fraction` below).
* `square`: the square coaxial line (inner side 2 mm, outer 4.6 mm, air, 1e5 S/m, 10 GHz): rf.tem_mode's conductor
  loss at 10 to 320 cells per inner half side against the exact value from Wheeler's incremental inductance,
  `alpha_c = R_s (dZ0/dn) / (2 eta0 Z0)` with `dZ0/dn` from Z0 with every wall receded by +-k cells (central
  differences at two k, Richardson in k; no corner rule involved). The inner conductor's corners make the loss
  converge like h^(1/3) (|H|^2 ~ r^(-2/3) at a convex right-angled corner): the limit of an h^(1/3) fit of the
  last two resolutions is printed too.
* `plates`: the parallel-plate line of 1e5 S/m at 0.2, 0.1 and 0.05 mm cells
  against rf.tem_mode (exact for it). At 0.05 mm (600 cells per wavelength,
  16 785 steps) the single-precision run itself shows an attenuation of
  0.07-0.15 Np/m on a lossless line (4-9 % of this line's): compare there
  in double precision (the CPU engine of an f64 build).

    python benchmarks/rf/line_loss.py coax microstrip square [--out file.json]
    python benchmarks/rf/line_loss.py fdtd --device cuda:0 [--out file.json]
"""
import argparse
import json
import sys
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0
ETA0 = 376.730313412
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6


def rs_of(f, sigma):
    return np.sqrt(np.pi * f * MU0 / sigma)


def coax_closed(f, a, b, er, tand, sigma):
    eta = ETA0 / np.sqrt(er)
    return {"z0": eta / (2 * np.pi) * np.log(b / a), "alpha_c": rs_of(f, sigma) * (1 / a + 1 / b) / (2 * eta * np.log(b / a)),
            "alpha_d": np.pi * f * np.sqrt(er) * tand / C0}


def coax_sim(d, a, b, er, sig_d, centre=(0.0, 0.0), length=None, conductivity=0.0, square=False, run_time=1e-12, absorber=False):
    r = d * np.ceil(((b / 2 if square else b) + 4 * d) / d - 1e-9)
    lx = length if length is not None else 4 * d
    sim = ls.Simulation(min=[0, -r, -r], max=[lx, r, r], mesh=ls.UniformMesh(d), run_time=run_time)
    sim.set_boundaries(x=ls.Absorber(60) if absorber else ls.PERIODIC, y=ls.PEC_WALL, z=ls.PEC_WALL)
    yc, zc = centre
    sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("outer", conductivity=conductivity, band=(3e9, 20e9) if conductivity else None))
    if square:
        sim.add_structure(ls.Box([-1, yc - b / 2, zc - b / 2], [1, yc + b / 2, zc + b / 2]), ls.Medium("diel", eps=er, sigma=sig_d))
        sim.add_structure(ls.Box([-1, yc - a / 2, zc - a / 2], [1, yc + a / 2, zc + a / 2]), rf.Metal("inner", conductivity=conductivity, band=(3e9, 20e9) if conductivity else None))
    else:
        sim.add_structure(ls.Cylinder([0, yc, zc], b, 4.0, "x"), ls.Medium("diel", eps=er, sigma=sig_d))
        sim.add_structure(ls.Cylinder([0, yc, zc], a, 4.0, "x"), rf.Metal("inner", conductivity=conductivity, band=(3e9, 20e9) if conductivity else None))
    return sim, r


def study_coax():
    a, b, er, tand, sig_c, f = 1e-3, 2.3e-3, 2.2, 1e-3, 5.8e7, 10e9
    sig_d = 2 * np.pi * f * EPS0 * er * tand
    ref = coax_closed(f, a, b, er, tand, sig_c)
    rows = []
    for off in (0.0, 0.31):
        for cells in (4, 8, 16, 32, 64):
            d = a / cells
            c = (off * d, 0.37 * off * d)
            sim, r = coax_sim(d, a, b, er, sig_d, centre=c)
            t = time.time()
            m = rf.tem_mode(sim, "x", 2 * d, [0, -r, -r], [0, r, r], [0, c[0], c[1]], f, conductivity=sig_c)
            row = {"study": "coax", "axis_offset_cells": off, "cells_per_radius": cells, "z0": m["z0"], "alpha_c": m["alpha_conductor"], "alpha_d": m["alpha_dielectric"],
                   "alpha": m["alpha"], "ref": ref, "err_z0": m["z0"] / ref["z0"] - 1, "err_alpha_c": m["alpha_conductor"] / ref["alpha_c"] - 1,
                   "err_alpha_d": m["alpha_dielectric"] / ref["alpha_d"] - 1, "seconds": time.time() - t, "device": "cpu"}
            rows.append(row)
            print(f"coax off {off:4.2f} {cells:3d} cells/a: Z0 {row['err_z0']:+.2%} alpha_c {row['err_alpha_c']:+.2%} alpha_d {row['err_alpha_d']:+.2%}", flush=True)
    return rows


def square_sim(N, recede=0, er=1.0):
    ai, bo = 1e-3, 2.3e-3        # half sides
    d = ai / N
    t = recede * d
    a2, b2 = ai - t, bo + t
    r = b2 + 3 * d
    sim = ls.Simulation(min=[0, -r, -r], max=[4 * d, r, r], mesh=ls.UniformMesh(d), run_time=1e-12)
    sim.set_boundaries(x=ls.PERIODIC, y=ls.PEC_WALL, z=ls.PEC_WALL)
    sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("outer"))
    sim.add_structure(ls.Box([-1, -b2, -b2], [1, b2, b2]), ls.Medium("diel", eps=er))
    sim.add_structure(ls.Box([-1, -a2, -a2], [1, a2, a2]), rf.Metal("inner"))
    return sim, r, d


def study_square(cells=(10, 20, 40, 80, 160), wheeler_n=80, wheeler_k=(2, 4)):
    f, sig = 10e9, 1e5
    rows = []
    for N in cells:
        sim, r, d = square_sim(N)
        t = time.time()
        m = rf.tem_mode(sim, "x", 2 * d, [0, -r, -r], [0, r, r], [0, 0, 0], f, conductivity=sig)
        rows.append({"study": "square", "cells_per_half_side": N, "z0": m["z0"], "alpha_c": m["alpha_conductor"], "seconds": time.time() - t, "device": "cpu"})
        print(f"square coax {N:4d} cells per inner half side: Z0 {m['z0']:.5f} alpha_c {m['alpha_conductor']:.5f} Np/m", flush=True)
    # Wheeler: dZ0/dn from Z0 of the line with every wall receded by +-k cells
    z = {}
    for k in (0,) + tuple(wheeler_k) + tuple(-q for q in wheeler_k):
        sim, r, d = square_sim(wheeler_n, k)
        z[k] = rf.tem_mode(sim, "x", 2 * d, [0, -r, -r], [0, r, r], [0, 0, 0], f)["z0"]
    d = 1e-3 / wheeler_n
    (k1, k2) = wheeler_k
    d1 = (z[k1] - z[-k1]) / (2 * k1 * d)
    d2 = (z[k2] - z[-k2]) / (2 * k2 * d)
    dz = (d1 * k2**2 - d2 * k1**2) / (k2**2 - k1**2)
    ref = rs_of(f, sig) * dz / (2 * ETA0 * z[0])
    # h^(1/3) limit of the last two tem_mode values
    (n1, a1), (n2, a2) = [(q["cells_per_half_side"], q["alpha_c"]) for q in rows[-2:]]
    cc = (a2 - a1) / (n1 ** (-1 / 3) - n2 ** (-1 / 3))
    lim = a2 + cc * n2 ** (-1 / 3)
    for q in rows:
        q.update({"alpha_c_wheeler": ref, "err": q["alpha_c"] / ref - 1})
    rows.append({"study": "square", "wheeler": {"cells_per_half_side": wheeler_n, "recede_cells": list(wheeler_k), "z0": z, "dz0_dn": dz, "alpha_c": ref}, "h13_limit": lim})
    print(f"square coax: Wheeler alpha_c {ref:.5f} Np/m (N = {wheeler_n}); h^(1/3) limit of tem_mode {lim:.5f}", flush=True)
    return rows


def pucel_alpha_c(f, sigma, z0, w, h, t):
    """Pucel, Masse and Hartwig, w/h >= 2 (Np/m)."""
    rs = rs_of(f, sigma)
    wp = w + t / np.pi * (1 + np.log(2 * h / t))
    den = wp / h + 2 / np.pi * np.log(2 * np.pi * np.e * (wp / (2 * h) + 0.94))
    num = wp / h + (wp / (np.pi * h)) / (wp / (2 * h) + 0.94)
    fac = 1 + h / wp + h / (np.pi * wp) * (np.log(2 * h / t) - t / h)
    return rs / (h * z0) * num * fac / den**2


def msl_sim(k, er, h, w, t, sig_d):
    d = h / k
    Y, Z = 7.5 * h * 1.0, 5 * h        # (multiples of h: the substrate and strip faces on nodes)
    Y = d * round(6e-3 / d)
    sim = ls.Simulation(min=[0, -Y, 0], max=[4 * d, Y, Z * 1.0 + d * round(2e-3 / d)], mesh=ls.UniformMesh(d), run_time=1e-12)
    sim.set_boundaries(x=ls.PERIODIC, y=ls.PML(4), z=[ls.PEC_WALL, ls.PML(4)])
    sim.add_structure(ls.Box([-1, -1, 0], [1, 1, h]), ls.Medium("sub", eps=er, sigma=sig_d))
    if t > 0:
        sim.add_structure(ls.Box([-1, -w / 2, h], [1, w / 2, h + t]), rf.Metal("strip"))
    else:
        sim.add_metal_sheet(rf.MetalSheet("z", h, min=[-1, -w / 2, h], max=[1, w / 2, h]))
    return sim, Y, d


def study_microstrip():
    er, h, w, f, tand, sig_c = 2.2, 0.794e-3, 2.46e-3, 5e9, 1e-3, 5.8e7
    k0 = 2 * np.pi * f / C0
    rows = []
    for t_rel in (1 / 8, 1 / 4, 0.0):
        t = t_rel * h
        for k in (16, 32, 64):
            sig_d = 2 * np.pi * f * EPS0 * er * tand
            sim, Y, d = msl_sim(k, er, h, w, t, sig_d)
            zt = sim.max[2]
            box = ([0, -Y, 0], [0, Y, zt])
            tt = time.time()
            m = rf.tem_mode(sim, "x", 2 * d, box[0], box[1], [0, 0, h + t / 2], f, conductivity=sig_c)
            ee = m["neff"] ** 2
            # exact first-order dielectric loss from d eps_eff / d eps_r (two lossless solves)
            de = 1e-3
            ep = [rf.tem_mode(msl_sim(k, er + s * de, h, w, t, 0.0)[0], "x", 2 * d, box[0], box[1], [0, 0, h + t / 2], f)["neff"] ** 2 for s in (-1, 1)]
            dee = (ep[1] - ep[0]) / (2 * de)
            ad_exact = k0 * tand / 2 * er * dee / np.sqrt(ee)
            q = (ee - 1) / (er - 1)
            ad_q = q * k0 * tand / 2 * er / np.sqrt(ee)
            row = {"study": "microstrip", "t_over_h": t_rel, "cells_per_height": k, "z0": m["z0"], "eps_eff": ee, "alpha_c": m["alpha_conductor"], "alpha_d": m["alpha_dielectric"],
                   "seconds": time.time() - tt, "device": "cpu", "alpha_d_exact": ad_exact, "alpha_d_filling": ad_q, "err_alpha_d_exact": m["alpha_dielectric"] / ad_exact - 1,
                   "err_alpha_d_filling": m["alpha_dielectric"] / ad_q - 1}
            if t > 0:
                pc = pucel_alpha_c(f, sig_c, m["z0"], w, h, t)
                row.update({"alpha_c_pucel": pc, "err_alpha_c_pucel": m["alpha_conductor"] / pc - 1})
            rows.append(row)
            print(f"microstrip t/h {t_rel:.3f} {k:3d} cells/h: Z0 {m['z0']:.3f} eps_eff {ee:.4f} alpha_c {m['alpha_conductor']:.5f}"
                  + (f" (Pucel {row['err_alpha_c_pucel']:+.2%})" if t > 0 else "") + f" alpha_d {row['err_alpha_d_exact']:+.2e} vs exact, {row['err_alpha_d_filling']:+.2%} vs filling factor", flush=True)
    return rows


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


def shunt_fraction(f, sigma, d):
    """Fraction of the conductor loss a surface impedance keeps when the first cell inside the metal (normal step
    d) shunts it with the inductance mu0 d: 1 / ((1 + r)^2 + r^2), r = delta / (2 d) (the H samples inside a metal
    body left free, LIGHTSIM_RF_BREAK=sibc_shunt)."""
    delta = np.sqrt(2 / (2 * np.pi * f * MU0 * sigma))
    r = delta / (2 * d)
    return 1 / ((1 + r) ** 2 + r**2)


def study_parallel_plate(device, cells_list=(5, 10, 20), sig_c=1e5, pulse=(10e9, 2.5e9), run_time=1.6e-9):
    """Conductor loss of a parallel-plate line between two metal bodies (flat faces, air, h = 1 mm). The top plate
    is floating: a pulse with little DC (a static charge would stay on it and leak into the transforms)."""
    rows = []
    for cells in cells_list:
        h = 1e-3
        d = h / cells
        W, t, L, xs, f0 = 4 * d, 3 * d, 60e-3, 10e-3, 10e9
        stations = (25e-3, 45e-3)
        sim = ls.Simulation(min=[0, -W / 2, -t], max=[L, W / 2, h + t], mesh=ls.UniformMesh(d), run_time=run_time)
        sim.set_boundaries(x=ls.Absorber(60), y=ls.PERIODIC, z=ls.PEC_WALL)
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 0]), rf.Metal("bottom", conductivity=sig_c, band=(3e9, 20e9)))
        sim.add_structure(ls.Box([-1, -1, h], [1, 1, 1]), rf.Metal("top", conductivity=sig_c, band=(3e9, 20e9)))
        lo, hi = [xs, -W / 2, -t], [xs, W / 2 - d, h + t]
        tm = rf.tem_mode(sim, "x", xs, lo, hi, [xs, 0, h + t / 2], f0, conductivity=sig_c, walls="open")
        sim.add_source(ls.ModeSource(0, xs, "+", lo, hi, tm["profile"], ls.GaussianPulse(*pulse), name="tem"))
        g = sim.grid()
        x, y, z = [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(q) for q in g]
        st = [int(np.argmin(abs(x - p))) for p in stations]
        for n, i0 in enumerate(st):
            sim.add_monitor(ls.DFTMonitor(f"s{n}", [x[i0 - 2], -W / 2, -t], [x[i0 + 2], W / 2, h + t], [f0], ["Ez"]))
        t0 = time.time()
        res = sim.run(device=device)
        sec = time.time() - t0
        k0, k1 = int(np.argmin(abs(z))), int(np.argmin(abs(z - h)))
        amps = []
        for n, i0 in enumerate(st):
            raw = res.raw["dft"][f"s{n}"]["fields"]
            arr = np.asarray(res.field(f"s{n}", "Ez"))
            o = raw["Ez"]["origin"]
            v = [sum(arr[0, i - o[0], 1, k - o[2]] * (z[k + 1] - z[k]) for k in range(k0, k1)) for i in (i0 - 1, i0, i0 + 1)]
            amps.append(forward_wave(v, [1.0, 1.0])[1])
        alpha = float(-np.log(abs(amps[1] / amps[0])) / (x[st[1]] - x[st[0]]))
        exact = rs_of(f0, sig_c) / (ETA0 * h)
        fr = shunt_fraction(f0, sig_c, d)
        row = {"study": "fdtd", "line": "parallel plate", "cells_per_gap": cells, "h": d, "conductivity": sig_c, "freq": f0, "alpha_fdtd": alpha, "alpha_tem": tm["alpha"],
               "alpha_c_exact": exact, "ratio_fdtd_tem": alpha / tm["alpha"], "shunt_fraction_if_free": fr,
               "steps": res.stats.get("steps"), "seconds": sec, "device": device, "backend": res.stats.get("backend")}
        rows.append(row)
        print(f"fdtd parallel plate h/{cells}: alpha FDTD {alpha:.4f} tem {tm['alpha']:.4f} (exact alpha_c {exact:.4f}); FDTD / tem {alpha / tm['alpha']:.4f}"
              f" (the first-cell shunt would keep {fr:.4f})", flush=True)
    return rows


def study_fdtd(device, cells_list=(8, 16), square_cells=(10, 20), lossless=False, lines=(True, False), dielectric_only=False):
    a_c, b_c, er, tand, sig_c = 1e-3, 2.3e-3, 2.2, 1e-2, 1e5
    if lossless:
        tand, sig_c = 0.0, 0.0
    if dielectric_only:
        sig_c = 0.0
    freqs = [6e9, 10e9, 14e9]
    f0 = 10e9
    sig_d = 2 * np.pi * f0 * EPS0 * er * tand
    rows = []
    for square in lines:
        a, b = (2e-3, 4.6e-3) if square else (a_c, b_c)
        for cells in (square_cells if square else cells_list):
            d = (a / 2 if square else a) / cells      # (square: cells per half side, 10 and 20 put both squares on nodes)
            L = 120e-3
            sim, r = coax_sim(d, a, b, er, sig_d, length=L, conductivity=sig_c, square=square, run_time=1.6e-9, absorber=True)
            xs = 20e-3
            tm = rf.tem_mode(sim, "x", xs, [xs, -r, -r], [xs, r, r], [xs, 0, 0], f0, conductivity=sig_c)
            # (little DC: the inner conductor is floating, a static charge would stay on it and leak into the transforms)
            sim.add_source(ls.ModeSource(0, xs, "+", [xs, -r, -r], [xs, r, r], tm["profile"], ls.GaussianPulse(f0, 2.5e9), name="tem"))
            g = sim.grid()
            x, y, z = [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(q) for q in g]
            st = [int(np.argmin(abs(x - p))) for p in (40e-3, 80e-3)]
            half = (a / 2) if square else a
            ho = (b / 2 if square else b) + 3 * d
            for n, i0 in enumerate(st):
                sim.add_monitor(ls.DFTMonitor(f"s{n}", [x[i0 - 2], -ho, -ho], [x[i0 + 2], ho, ho], freqs, ["Ey", "Hy", "Hz"]))
            t = time.time()
            res = sim.run(device=device)
            sec = time.time() - t
            jc = int(np.argmin(abs(y)))
            kc = int(np.argmin(abs(z)))
            # inner conductor nodes (the square's, or the staircased disc's: nodes within the radius)
            if square:
                jj = np.nonzero(abs(y) <= half + 1e-12)[0]
                kk = np.nonzero(abs(z) <= half + 1e-12)[0]
            else:
                jj = np.nonzero(abs(y) <= a + 1e-12)[0]
                kk = np.nonzero(abs(z) <= a + 1e-12)[0]
            ja, jb, ka, kb = int(jj[0]), int(jj[-1]), int(kk[0]), int(kk[-1])
            outer = int(np.nonzero(y >= (b / 2 if square else b) - 1e-9 * d)[0][0])     # first node of the outer conductor
            dual = lambda q, i: 0.5 * (q[i + 1] - q[i - 1])  # noqa: E731
            per_f = []
            for fi, f in enumerate(freqs):
                amps, ths, zs = [], [], []
                for n, i0 in enumerate(st):
                    raw = res.raw["dft"][f"s{n}"]["fields"]
                    arr = {c: np.asarray(res.field(f"s{n}", c)) for c in ("Ey", "Hy", "Hz")}
                    org = {c: raw[c]["origin"] for c in ("Ey", "Hy", "Hz")}

                    def at(c, i, j, k):
                        o = org[c]
                        return arr[c][fi, i - o[0], j - o[1], k - o[2]]

                    def volt(i):  # inner minus outer: integral of E along +y from the inner surface to the outer
                        return sum(at("Ey", i, j, kc) * (y[j + 1] - y[j]) for j in range(jb, outer))

                    def curr(i):  # loop around the inner conductor in the half plane i + 1/2, counter-clockwise about +x
                        s = 0
                        for j in range(ja, jb + 1):
                            s += (at("Hy", i, j, ka - 1) - at("Hy", i, j, kb)) * dual(y, j)
                        for k in range(ka, kb + 1):
                            s += (at("Hz", i, jb, k) - at("Hz", i, ja - 1, k)) * dual(z, k)
                        return s / ETA0

                    th, ap, z0 = forward_wave([volt(i0 - 1), volt(i0), volt(i0 + 1)], [curr(i0 - 1), curr(i0)])
                    amps.append(ap)
                    ths.append(th)
                    zs.append(z0)
                dx = x[st[1]] - x[st[0]]
                ratio = amps[1] / amps[0]
                alpha = -np.log(abs(ratio)) / dx
                # phase: per-cell estimate to pick the branch, then the two stations' phase difference
                m = rf.tem_mode(sim, "x", 60e-3, [60e-3, -r, -r], [60e-3, r, r], [60e-3, 0, 0], f, conductivity=sig_c)
                # the phase difference of the two stations, on the branch nearest the tem_mode's beta
                ph = np.angle(ratio) * np.sign(ths[0].real)    # (the forward wave's sense of phase)
                nwrap = np.round((m["beta"] * dx - ph) / (2 * np.pi))
                beta = (ph + 2 * np.pi * nwrap) / dx
                per_f.append({"freq": f, "alpha_fdtd": float(alpha), "beta_fdtd": float(beta), "z0_fdtd": [float(zs[0].real), float(zs[0].imag)],
                              "alpha_tem": m["alpha"], "alpha_c_tem": m["alpha_conductor"], "alpha_d_tem": m["alpha_dielectric"], "beta_tem": m["beta"], "z0_tem": m["z0_complex"],
                              "err_alpha": float(alpha / m["alpha"] - 1) if m["alpha"] > 0 else None, "err_beta": float(beta / m["beta"] - 1)})
                if not square:
                    ref = coax_closed(f, a, b, er, tand * f0 / f, sig_c)
                    per_f[-1]["alpha_closed"] = ref["alpha_c"] + ref["alpha_d"]
            row = {"study": "fdtd", "line": ("square coax" if square else "circular coax") + (", dielectric loss only" if sig_c == 0 and tand > 0 else ""), "cells": cells, "h": d, "conductivity": sig_c, "sigma_d": sig_d, "per_freq": per_f,
                   "steps": res.stats.get("steps"), "seconds": sec, "device": device, "backend": res.stats.get("backend")}
            rows.append(row)
            for p in per_f:
                print(f"fdtd {row['line']:13s} h {d * 1e3:.4f} mm {p['freq'] / 1e9:4.0f} GHz: alpha FDTD {p['alpha_fdtd']:.4f} tem {p['alpha_tem']:.4f} ({p['err_alpha'] or 0:+.2%}),"
                      f" beta {p['err_beta']:+.2e}, Z FDTD {p['z0_fdtd'][0]:.3f} tem {p['z0_tem'][0]:.3f}" + (f", closed-form alpha {p['alpha_closed']:.4f}" if 'alpha_closed' in p else ""), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="+", choices=["coax", "microstrip", "fdtd", "plates", "square"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cells", type=int, nargs="*", default=[8, 16])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    for s in a.studies:
        if s == "fdtd":
            out[s] = study_fdtd(a.device, a.cells) + study_fdtd(a.device, square_cells=(10,), lines=(True,), dielectric_only=True)
        elif s == "plates":
            out[s] = study_parallel_plate(a.device)
        elif s == "square":
            out[s] = study_square()
        else:
            out[s] = {"coax": study_coax, "microstrip": study_microstrip}[s]()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
