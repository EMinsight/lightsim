"""Conformal metal (``rf.Metal(..., conformal=True)``): stability, accuracy
against cell size (staircase against conformal), and GPU-against-CPU
agreement.

    python benchmarks/rf/conformal.py stability [--device cpu|cuda:0] [--steps 100000] [--plain] [--out f.json]
    python benchmarks/rf/conformal.py accuracy  [--device ...] [--study cavity,waveguide,sphere,coax] [--out f.json]
    python benchmarks/rf/conformal.py agree     [--device ...] [--out f.json]

stability: runs of `--steps` steps (at the time step the code picks) with
conformal bodies that leave many small cut faces, in closed PEC boxes (no
loss: the energy must stay constant) and in open boxes (PML: the energy must
decay and not grow back). `--plain` switches the stability rule off
(LIGHTSIM_RF_BREAK=conformal_floor: the plain Dey-Mittra areas), which must
blow up; it needs a build with the cargo feature `break-switches`
(benchmarks/rf/README.md).

accuracy: cylinder cavity TM010 and TE111, circular waveguide cutoffs TE11
and TM01, PEC sphere total and backscattering cross-sections (Mie), coaxial
line Z0 (closed form), each at several cell sizes, staircase (``Metal``),
conformal at the default step (Courant factor 0.99) and conformal at half
that step (0.5: twice the steps, a lower area floor). Every row carries the
device and backend of its run and the observed order of convergence.

agree: two scenes (cavity probe, sphere scattering) recorded per device, for
the comparison of the GPU paths (fused, split, two cards) with the CPU.
"""
import argparse
import json
import os
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0
ETA0 = 376.730313412
J01, J11P = 2.404825557695773, 1.841183781340659


def order(hs, errs):
    hs, errs = np.asarray(hs, float), np.abs(np.asarray(errs, float))
    ok = errs > 0
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(hs[ok]), np.log(errs[ok]), 1)[0])


def peak(x, dt, f1, f2, t_start=0.0):
    """Frequency of the largest spectral line in [f1, f2] (Hann window, golden-section refinement)."""
    x = np.asarray(x, float).ravel()
    t = np.arange(len(x)) * dt
    m = t >= t_start
    x, t = x[m], t[m]
    xw = (x - x.mean()) * np.hanning(len(x))

    def amp(f):
        return abs(np.sum(xw * np.exp(-2j * np.pi * f * t)))

    fs = np.linspace(f1, f2, 2001)
    a = np.array([amp(f) for f in fs])
    i = int(np.argmax(a))
    lo, hi = fs[max(i - 1, 0)], fs[min(i + 1, len(fs) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        if amp(c) > amp(d):
            hi = d
        else:
            lo = c
    return 0.5 * (lo + hi)


KINDS = ("stair", "conf", "conf05")


def metal(kind, name="m"):
    """kind: 'stair' | 'stair05' | 'conf' | 'conf05' -> (medium, courant)."""
    return (rf.Metal(name, conformal=kind.startswith("conf")), 0.5 if kind.endswith("05") else 0.99)


def run(sim, device):
    t = time.time()
    r = sim.run(device=device)
    return r, time.time() - t


# ---------------------------------------------------------------- stability

def _closed_box(n, h, courant=0.99):
    l = n * h
    sim = ls.Simulation(min=[0, 0, 0], max=[l, l, l], mesh=ls.UniformMesh(h), run_time=1.0, courant=courant)
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim


def stability_scenes():
    h = 1e-3
    # a broad pulse up to the grid's highest frequencies (Nyquist ~ 87 GHz
    # here) with almost no DC part (a dipole's DC part leaves a static charge
    # pair whose field energy stays)
    f0 = 60e9
    sig = ls.GaussianPulse(f0, 15e9)
    out = []
    # (1) closed box, two small spheres off the grid
    s = _closed_box(24, h)
    m = rf.Metal("m", conformal=True)
    s.add_structure(ls.Sphere([8.37e-3, 9.21e-3, 11.63e-3], 3.37 * h), m)
    s.add_structure(ls.Sphere([16.1e-3, 15.42e-3, 12.29e-3], 1.61 * h), m)
    s.add_source(ls.PointDipole([12.3e-3, 4.4e-3, 7.7e-3], "Ex", sig))
    out.append(("closed: spheres r = 3.37 and 1.61 cells", s, True))
    # (2) closed cylinder cavity, off-grid axis
    s = _closed_box(18, h)
    s.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("w", conformal=True))
    s.add_structure(ls.Cylinder([9.37e-3, 8.81e-3, 9e-3], 6.3 * h, 1.0, "z"), ls.Medium("air"))
    s.add_source(ls.PointDipole([11.1e-3, 9.6e-3, 7.3e-3], "Ez", sig))
    s.add_source(ls.PointDipole([8.1e-3, 10.6e-3, 5.3e-3], "Ex", sig, name="d2"))
    out.append(("closed: cylinder cavity r = 6.3 cells", s, True))
    # (3) coax along z, periodic z (two cells): the wall rule across the periodic wrap
    l = 22 * h
    s = ls.Simulation(min=[0, 0, 0], max=[l, l, 2 * h], mesh=ls.UniformMesh(h), run_time=1.0)
    s.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PERIODIC)
    s.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("o", conformal=True))
    s.add_structure(ls.Cylinder([10.62e-3, 11.29e-3, 0], 8.7 * h, 1.0, "z"), ls.Medium("air"))
    s.add_structure(ls.Cylinder([10.62e-3, 11.29e-3, 0], 2.3 * h, 1.0, "z"), rf.Metal("i", conformal=True))
    s.add_source(ls.PointDipole([15.1e-3, 11.0e-3, 0.5e-3], "Ex", sig))
    s.add_source(ls.PointDipole([10.4e-3, 16.0e-3, 0.5e-3], "Ez", sig, name="d2"))
    out.append(("closed: coax r = 2.3 / 8.7 cells, periodic", s, True))
    # (4) open box (PML), sphere under a plane wave
    l = 15e-3
    s = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(h), run_time=1.0)
    s.add_structure(ls.Sphere([0.31e-3, -0.27e-3, 0.18e-3], 5.43 * h), rf.Metal("m", conformal=True))
    s.add_source(ls.TFSF([-8e-3] * 3, [8e-3] * 3, 0, "+", "Ez", sig, name="pw"))
    out.append(("open: sphere r = 5.43 cells, plane wave", s, False))
    # (5) open box, tilted plate and a small sphere
    s = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(h), run_time=1.0)
    s.add_structure(ls.PolySlab([[-6.2e-3, -3.1e-3], [5.3e-3, 1.37e-3], [4.1e-3, 3.9e-3], [-6.7e-3, -0.6e-3]], -2.3e-3, 3.55e-3, axis="z"), rf.Metal("p", conformal=True))
    s.add_structure(ls.Sphere([1.2e-3, -6.6e-3, 0.4e-3], 1.3 * h), rf.Metal("q", conformal=True))
    s.add_source(ls.PointDipole([0.4e-3, 6.3e-3, -4.1e-3], "Ey", sig))
    out.append(("open: tilted plate + sphere r = 1.3 cells", s, False))
    return out


def stability(device, steps, plain):
    if plain:
        os.environ["LIGHTSIM_RF_BREAK"] = "conformal_floor"
    rows = []
    for name, sim, closed in stability_scenes():
        sim.shutoff = None
        sim.shutoff_interval = max(10, steps // 400)
        dt, _ = sim.time_info()
        sim.run_time = steps * dt
        t = time.time()
        try:
            r = sim.run(device=device)
            e = np.asarray(r.stats["energy"], float)
            be, nst = r.stats["backend"], r.stats["steps"]
        except Exception as ex:  # a blown-up run may stop with an error
            e, be, nst = np.array([np.inf]), str(ex)[:80], 0
        finite = bool(np.all(np.isfinite(e))) and e.size > 8
        if finite:
            peak_e = float(np.max(e))
            n4 = e.size // 4
            if closed:
                # lossless: after the sources the energy only beats between
                # the few modes of the box; growth = mean energy of the last
                # quarter over the mean of the second quarter (an unstable
                # mode grows exponentially and stands far above 1)
                growth = float(np.mean(e[3 * n4:]) / np.mean(e[n4: 2 * n4]))
                ok = growth < 1.05
            else:
                # open: the energy decays to the rounding floor or to the
                # static field the pulses leave; it must not rise again
                mid = max(float(e[n4]), 1e-9 * peak_e)
                growth = float(np.max(e[2 * n4:]) / mid)
                ok = growth <= 1.0 + 1e-3
            last = float(e[-1] / peak_e)
        else:
            growth, last, ok = float("inf"), float("nan"), False
        sec = time.time() - t
        rows.append({"case": name, "closed": closed, "steps": nst, "dt": dt, "finite": finite, "growth": growth, "final_over_peak": last,
                     "pass": ok, "plain_dey_mittra": plain, "seconds": sec, "device": device, "backend": be,
                     "energy": [float(v) for v in e[:: max(1, e.size // 100)]]})
        print(f"{name:44s} steps {nst:7d} dt {dt:.3e} s growth {growth:.4g} final/peak {last:.3g} {'PASS' if ok else 'FAIL'} ({sec:.1f} s, {be})", flush=True)
    return rows


# ---------------------------------------------------------------- accuracy

def cavity(device, cells_list=(5, 10, 20, 40), kinds=None):
    R = 10e-3
    rows = []
    for cells in cells_list:
        h = R / cells
        m, L = 2 * h, 10e-3
        nz = max(3, round(L / h))
        L = nz * h
        cx, cy = 0.37 * h, 0.21 * h
        f010 = J01 * C0 / (2 * np.pi * R)
        f111 = C0 / (2 * np.pi) * np.sqrt((J11P / R) ** 2 + (np.pi / L) ** 2)
        for kind in kinds or KINDS:
            med, q = metal(kind)
            sim = ls.Simulation(min=[-R - m, -R - m, 0], max=[R + m, R + m, L], mesh=ls.UniformMesh(h), run_time=10e-9, courant=q)
            sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
            sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), med)
            sim.add_structure(ls.Cylinder([cx, cy, L / 2], R, 1.0, "z"), ls.Medium("air"))
            sim.add_source(ls.PointDipole([cx + 0.31 * R, cy + 0.12 * R, 0.3 * L], "Ez", ls.GaussianPulse(f010, 0.4 * f010)))
            sim.add_source(ls.PointDipole([cx - 0.43 * R, cy + 0.2 * R, 0.27 * L], "Ex", ls.GaussianPulse(f111, 0.4 * f111), name="d2"))
            sim.add_monitor(ls.ProbeMonitor("p", [cx - 0.2 * R, cy + 0.25 * R, 0.4 * L], ["Ez", "Ey"]))
            r, sec = run(sim, device)
            t, ez = r.time_series("p", "Ez")
            _, ey = r.time_series("p", "Ey")
            dt = float(t[1] - t[0])
            fa = peak(ez, dt, 0.9 * f010, 1.1 * f010, t_start=1e-9)
            fb = peak(ey, dt, 0.93 * f111, 1.07 * f111, t_start=1e-9)
            rows.append({"study": "cavity", "kind": kind, "courant": q, "h": h, "cells_per_radius": cells, "f_TM010": fa, "ref_TM010": f010, "err_TM010": fa / f010 - 1,
                         "f_TE111": fb, "ref_TE111": f111, "err_TE111": fb / f111 - 1, "steps": r.stats["steps"], "seconds": sec, "device": device, "backend": r.stats["backend"]})
            print(f"cavity {kind:6s} {cells:3d} cells/R: TM010 {fa / f010 - 1:+.3e}  TE111 {fb / f111 - 1:+.3e}  ({sec:.1f} s, {r.stats['backend']})", flush=True)
    return rows


def waveguide(device, cells_list=(5, 10, 20, 40), kinds=None):
    R = 10e-3
    rows = []
    for cells in cells_list:
        h = R / cells
        m = 2 * h
        cx, cy = 0.29 * h, -0.17 * h
        fte = J11P * C0 / (2 * np.pi * R)
        ftm = J01 * C0 / (2 * np.pi * R)
        for kind in kinds or KINDS:
            med, q = metal(kind)
            sim = ls.Simulation(min=[-R - m, -R - m, 0], max=[R + m, R + m, 2 * h], mesh=ls.UniformMesh(h), run_time=10e-9, courant=q)
            sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PERIODIC)
            sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), med)
            sim.add_structure(ls.Cylinder([cx, cy, 0], R, 1.0, "z"), ls.Medium("air"))
            sim.add_source(ls.PointDipole([cx + 0.27 * R, cy + 0.33 * R, 0.5 * h], "Ez", ls.GaussianPulse(ftm, 0.4 * ftm)))
            sim.add_source(ls.PointDipole([cx - 0.36 * R, cy + 0.1 * R, 0.5 * h], "Ex", ls.GaussianPulse(fte, 0.4 * fte), name="d2"))
            sim.add_monitor(ls.ProbeMonitor("p", [cx - 0.22 * R, cy - 0.31 * R, 0.5 * h], ["Ez", "Ex"]))
            r, sec = run(sim, device)
            t, ez = r.time_series("p", "Ez")
            _, ex = r.time_series("p", "Ex")
            dt = float(t[1] - t[0])
            fa = peak(ex, dt, 0.9 * fte, 1.1 * fte, t_start=1e-9)
            fb = peak(ez, dt, 0.9 * ftm, 1.1 * ftm, t_start=1e-9)
            rows.append({"study": "waveguide", "kind": kind, "courant": q, "h": h, "cells_per_radius": cells, "f_TE11": fa, "ref_TE11": fte, "err_TE11": fa / fte - 1,
                         "f_TM01": fb, "ref_TM01": ftm, "err_TM01": fb / ftm - 1, "steps": r.stats["steps"], "seconds": sec, "device": device, "backend": r.stats["backend"]})
            print(f"waveguide {kind:6s} {cells:3d} cells/R: TE11 {fa / fte - 1:+.3e}  TM01 {fb / ftm - 1:+.3e}  ({sec:.1f} s, {r.stats['backend']})", flush=True)
    return rows


def _mie_pec(x):
    from scipy.special import spherical_jn as jn, spherical_yn as yn

    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 6) + 1)
    j, y, jm, ym = jn(n, x), yn(n, x), jn(n - 1, x), yn(n - 1, x)
    psi, dpsi = x * j, x * jm - n * j
    hh, hm = j + 1j * y, jm + 1j * ym
    xi, dxi = x * hh, x * hm - n * hh
    a, b = dpsi / dxi, psi / xi
    return 2 / x**2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)), abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2 / x**2


def sphere(device, cells_list=(5, 10, 20), kinds=None):
    r0 = 10e-3
    rows = []
    freqs = [5.5e9, 7e9, 8.5e9, 10e9, 11e9]
    for cells in cells_list:
        d = r0 / cells
        l = 21e-3
        c0 = [0.31 * d, -0.23 * d, 0.17 * d]
        for kind in kinds or KINDS:
            med, q = metal(kind)
            sim = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(d), run_time=4e-9, courant=q)
            sim.add_structure(ls.Sphere(c0, r0), med)
            sig = ls.GaussianPulse(8e9, 3e9)
            t = 14e-3
            sim.add_source(ls.TFSF([-t] * 3, [t] * 3, 0, "+", "Ez", sig, name="pw"))
            fb = 17e-3
            sim.add_monitor(ls.FarFieldMonitor("ff", [-fb] * 3, [fb] * 3, freqs, [np.pi / 2], [np.pi]))
            sim.add_monitor(ls.FluxBoxMonitor("sca", [-fb] * 3, [fb] * 3, freqs))
            r, sec = run(sim, device)
            rcs = rf.radar_cross_section(r, "ff", "pw")[:, 0, 0]
            ss = r.raw["source_spectra"]["pw"]
            fr = np.asarray(ss["freqs"])
            sp = np.array([complex(ss["re"][np.argmin(abs(fr - f))], ss["im"][np.argmin(abs(fr - f))]) for f in freqs])
            ka = 2 * np.pi * np.asarray(freqs) / C0 * r0
            qm = np.array([_mie_pec(x) for x in ka])
            qs = np.asarray(r.flux("sca")) / (np.abs(sp) ** 2 / (2 * ETA0)) / (np.pi * r0**2)
            qb = rcs / (np.pi * r0**2)
            row = {"study": "sphere", "kind": kind, "courant": q, "h": d, "cells_per_radius": cells, "ka": ka.tolist(), "q_sca": qs.tolist(), "q_sca_mie": qm[:, 0].tolist(),
                   "q_back": qb.tolist(), "q_back_mie": qm[:, 1].tolist(), "err_sca_max": float(np.max(np.abs(qs / qm[:, 0] - 1))),
                   "err_back_max": float(np.max(np.abs(qb / qm[:, 1] - 1))), "err_back_rms": float(np.sqrt(np.mean((qb / qm[:, 1] - 1) ** 2))),
                   "steps": r.stats["steps"], "seconds": sec, "device": device, "backend": r.stats["backend"]}
            rows.append(row)
            print(f"sphere {kind:6s} {cells:3d} cells/r: total max {row['err_sca_max']:.3e}  back max {row['err_back_max']:.3e} rms {row['err_back_rms']:.3e} ({sec:.1f} s, {r.stats['backend']})", flush=True)
    return rows


def _free(y0, y1, yc, zc_off, ra, rb):
    """Free length of the segment [y0, y1] on the line z - zc = zc_off, y along, between radii ra < r < rb (centre yc)."""
    def cuts(rr):
        if abs(zc_off) >= rr:
            return None
        s = np.sqrt(rr * rr - zc_off * zc_off)
        return yc - s, yc + s
    # free set: inside rb, outside ra
    lo_b, hi_b = cuts(rb)
    seg_lo, seg_hi = max(y0, lo_b), min(y1, hi_b)
    if seg_hi <= seg_lo:
        return 0.0
    total = seg_hi - seg_lo
    ca = cuts(ra)
    if ca is not None:
        total -= max(0.0, min(seg_hi, ca[1]) - max(seg_lo, ca[0]))
    return total


def coax(device, cells_list=(4, 8, 16), kinds=None):
    ra, rb = 1e-3, 2.3e-3
    z0 = ETA0 / (2 * np.pi) * np.log(rb / ra)
    rows = []
    for cells in cells_list:
        d = ra / cells
        r = rb + 4 * d
        r = d * np.ceil(r / d)  # a whole number of cells
        lx = 48 * d
        # axis on a node: with the axis off the grid the V and I of this
        # measurement disagree with the power flux even on the staircased line
        # (cause not found), centred they agree to 1e-4 on it
        yc, zc = 0.0, 0.0
        for kind in kinds or KINDS:
            med, q = metal(kind)
            sim = ls.Simulation(min=[0, -r, -r], max=[lx, r, r], mesh=ls.UniformMesh(d), run_time=0.6e-9, courant=q)
            # (an adiabatic absorber, not a PML: conformal metal must stay out
            # of a PML, and the line runs through the absorber)
            sim.set_boundaries(x=ls.Absorber(60), y=ls.PEC_WALL, z=ls.PEC_WALL)
            sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), med)
            sim.add_structure(ls.Cylinder([lx / 2, yc, zc], rb, 4 * lx, "x"), ls.Medium("air"))
            sim.add_structure(ls.Cylinder([lx / 2, yc, zc], ra, 4 * lx, "x"), rf.Metal("inner", conformal=kind.startswith("conf")))
            f0 = 10e9
            xs = 16 * d
            tm = rf.tem_mode(sim, "x", xs, [xs, -r, -r], [xs, r, r], [xs, yc, zc], f0)
            sim.add_source(ls.ModeSource(0, xs, "+", [xs, -r, -r], [xs, r, r], tm["profile"], ls.GaussianPulse(f0, 4e9), name="tem"))
            xm = 30 * d
            freqs = [7e9, 10e9, 13e9]
            sim.add_monitor(ls.DFTMonitor("pl", [xm - 6 * d, -r, -r], [xm + 6 * d, r, r], freqs, ["Ey", "Hy", "Hz"]))
            res, sec = run(sim, device)
            g = sim.grid()
            nodes = [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(a) for a in g]
            raw = res.raw["dft"]["pl"]["fields"]
            arr = {c: np.asarray(res.field("pl", c)) for c in ("Ey", "Hy", "Hz")}
            org = {c: raw[c]["origin"] for c in ("Ey", "Hy", "Hz")}
            ix0 = int(np.argmin(abs(nodes[0] - xm)))
            kz = int(np.argmin(abs(nodes[2] - zc)))
            zoff = nodes[2][kz] - zc
            s = 0.5 * (ra + rb)
            js0, js1 = int(np.argmin(abs(nodes[1] - (yc - s)))), int(np.argmin(abs(nodes[1] - (yc + s))))
            ks0, ks1 = int(np.argmin(abs(nodes[2] - (zc - s)))), int(np.argmin(abs(nodes[2] - (zc + s))))
            ny = len(nodes[1]) - 1
            lfree = [(_free(nodes[1][j], nodes[1][j + 1], yc, zoff, ra, rb) if kind.startswith("conf") else None) for j in range(ny)]
            zs = []
            for fi, f in enumerate(freqs):
                def at(c, i, j, k):
                    o = org[c]
                    return arr[c][fi, i - o[0], j - o[1], k - o[2]]

                def vi(ix):
                    v = 0
                    for j in range(ny):
                        if nodes[1][j + 1] < yc or nodes[1][j] > yc + rb + d:
                            continue
                        e = at("Ey", ix, j, kz)
                        lf = lfree[j] if kind.startswith("conf") else (nodes[1][j + 1] - nodes[1][j]) * (abs(e) > 0)
                        v -= e * lf
                    hm = lambda c, j, k: 0.5 * (at(c, ix - 1, j, k) + at(c, ix, j, k)) / ETA0
                    cur = 0
                    for k in range(ks0, ks1 + 1):
                        cur += (hm("Hz", js1, k) - hm("Hz", js0 - 1, k)) * (nodes[2][k + 1] - nodes[2][k])
                    for j in range(js0, js1 + 1):
                        cur -= (hm("Hy", j, ks1) - hm("Hy", j, ks0 - 1)) * (nodes[1][j + 1] - nodes[1][j])
                    return v, -cur

                # forward / backward waves from three planes 4 cells apart
                (v1, i1), (v2, i2), (v3, i3) = vi(ix0 - 4), vi(ix0), vi(ix0 + 4)
                ckd = (v1 + v3) / (2 * v2)
                ph = np.exp(1j * np.arccos(ckd))  # e^{i k 4d}
                vp = (v3 - v2 / ph) / (ph - 1 / ph)
                ip = (i3 - i2 / ph) / (ph - 1 / ph)
                zs.append(complex(vp / ip))
            zr = float(np.mean([z.real for z in zs]))
            rows.append({"study": "coax", "kind": kind, "courant": q, "h": d, "cells_per_radius": cells, "z0": zr, "z_per_freq": [[z.real, z.imag] for z in zs], "ref": z0,
                         "err": zr / z0 - 1, "steps": res.stats["steps"], "seconds": sec, "device": device, "backend": res.stats["backend"]})
            print(f"coax {kind:6s} {cells:3d} cells/a: Z0 {zr:.3f} ohm err {zr / z0 - 1:+.3e} ({sec:.1f} s, {res.stats['backend']})", flush=True)
    return rows


def summarize(rows):
    out = {}
    keys = {"cavity": ["err_TM010", "err_TE111"], "waveguide": ["err_TE11", "err_TM01"], "sphere": ["err_sca_max", "err_back_rms"], "coax": ["err"]}
    for st, ks in keys.items():
        for kind in ("stair", "stair05", "conf", "conf05"):
            rr = [r for r in rows if r["study"] == st and r["kind"] == kind]
            if len(rr) >= 2:
                for k in ks:
                    out[f"{st}/{kind}/{k}"] = order([r["h"] for r in rr], [r[k] for r in rr])
    return out


# ---------------------------------------------------------------- agreement

def agree(device):
    out = {}
    h = 1e-3
    for name in ("cavity", "sphere", "cavity_stair", "sphere_stair"):
        conf = not name.endswith("_stair")
        if name.startswith("cavity"):
            sim = _closed_box(18, h)
            sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("w", conformal=conf))
            sim.add_structure(ls.Cylinder([9.37e-3, 8.81e-3, 9e-3], 6.3 * h, 1.0, "z"), ls.Medium("air"))
            sim.add_source(ls.PointDipole([11.1e-3, 9.6e-3, 7.3e-3], "Ez", ls.GaussianPulse(15e9, 10e9)))
            sim.add_source(ls.PointDipole([8.1e-3, 10.6e-3, 5.3e-3], "Ex", ls.GaussianPulse(20e9, 10e9), name="d2"))
            sim.add_monitor(ls.ProbeMonitor("p", [7.2e-3, 7.9e-3, 10.1e-3], ["Ex", "Ez", "Hy"]))
            sim.run_time = 3e-9
        else:
            l = 15e-3
            sim = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(h), run_time=1.5e-9)
            sim.add_structure(ls.Sphere([0.31e-3, -0.27e-3, 0.18e-3], 5.43 * h), rf.Metal("m", conformal=conf))
            sim.add_source(ls.TFSF([-8e-3] * 3, [8e-3] * 3, 0, "+", "Ez", ls.GaussianPulse(20e9, 10e9), name="pw"))
            sim.add_monitor(ls.ProbeMonitor("p", [6.5e-3, 2.1e-3, -1.3e-3], ["Ex", "Ez", "Hy"]))
            sim.add_monitor(ls.FluxBoxMonitor("sca", [-11e-3] * 3, [11e-3] * 3, [15e9, 25e9]))
        r, sec = run(sim, device)
        rec = {"backend": r.stats["backend"], "seconds": sec}
        for c in ("Ex", "Ez", "Hy"):
            rec[c] = np.asarray(r.time_series("p", c)[1], float).ravel().tolist()
        if name.startswith("sphere"):
            rec["flux"] = np.asarray(r.flux("sca"), float).tolist()
        out[name] = rec
        print(f"agree {name}: {r.stats['backend']} {sec:.1f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stability", "accuracy", "agree"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--study", default="cavity,waveguide,sphere,coax")
    ap.add_argument("--kinds", default=None, help="comma-separated: stair, stair05 (staircase at Courant 0.5), conf, conf05")
    ap.add_argument("--cells", default=None, help="comma-separated cells per radius (default: each study's list)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.what == "stability":
        res = stability(a.device, a.steps, a.plain)
    elif a.what == "accuracy":
        rows = []
        for st in a.study.split(","):
            kw = {"kinds": a.kinds.split(",") if a.kinds else None}
            if a.cells:
                kw["cells_list"] = tuple(int(c) for c in a.cells.split(","))
            rows += {"cavity": cavity, "waveguide": waveguide, "sphere": sphere, "coax": coax}[st](a.device, **kw)
        res = {"rows": rows, "orders": summarize(rows)}
        for k, v in res["orders"].items():
            print(f"order {k}: {v:.2f}")
    else:
        res = agree(a.device)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
