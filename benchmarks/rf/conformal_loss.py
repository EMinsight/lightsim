"""Conformal metal with a surface impedance (``rf.Metal(..., conductivity=, conformal=True)``) and the staircased
surface impedance on curved metal: conductor loss against closed forms, long runs, GPU against CPU.

    python benchmarks/rf/conformal_loss.py coax   CELLS KIND [--courant 0.99] [--sigma 1e5] [--device ...] [--out f.jsonl]
    python benchmarks/rf/conformal_loss.py cavity CELLS KIND [--caps pec|metal] [--courant 0.99] [--device ...] [--out f.jsonl]
    python benchmarks/rf/conformal_loss.py long   SCENE STEPS [--courant 0.99] [--device ...] [--out f.jsonl]
    python benchmarks/rf/conformal_loss.py agree  SCENE OUT.npy [--device ...]      (compare: agree --cmp A.npy B.npy)

KIND is ``stair`` (``rf.Metal(conductivity)``) or ``conf`` (the same with ``conformal=True``).

coax: circular coaxial line (a = 1 mm, b = 2.3 mm, eps_r 2.2, axis on a node, both conductors of conductivity
``--sigma``, 120 mm long between absorbers); the forward wave's amplitude at two stations 40 mm apart gives the
attenuation at 6, 10 and 14 GHz, against the closed form ``R_s (1/a + 1/b) / (2 eta ln(b/a))``. At 32 cells per
radius (645 cells per wavelength) single precision limits the measurement (see the plate line in line_loss.py): use
``--sigma 1e4`` there.

cavity: copper cylinder cavity, TM010, radius 10 mm, axis off the grid. ``--caps pec``: the cavity runs between
the domain's PEC walls (4 cells), the loss is the curved wall's, Q = a / delta; ``--caps metal``: a closed copper can
of length d = a (caps on node planes), Q = (a / delta) / (1 + a / d). Q from the decay of the mode at a probe
(complex amplitude over windows of ten periods, ln |A| fitted over the last three quarters of 600 periods).

long: 'can' (a copper cylinder cavity with its caps, r = 6.3 cells, axis off the grid) or 'coax' (a coaxial line along
z, periodic over two cells, radii 2.3 and 8.7 cells, both conductors copper), conformal, broadband dipole pulses from
DC to the top of the grid's band; the energy must not grow once the sources have stopped.

agree: probe time series (six components at two points, 3000 steps, conductivity 1e6 S/m) of the same two scenes,
for the comparison of the GPU paths with the CPU.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import lightsim as ls
from lightsim import rf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from line_loss import coax_closed, forward_wave  # noqa: E402

C0, MU0 = 299792458.0, 1.25663706212e-6
J01 = 2.404825557695773


def meta(res, device, sec):
    return {"steps": res.stats.get("steps"), "seconds": sec, "device": device, "backend": res.stats.get("backend"),
            "fused": os.environ.get("LIGHTSIM_FUSED", "1"), "break": os.environ.get("LIGHTSIM_RF_BREAK", "")}


def coax(a_):
    a, b, er = 1e-3, 2.3e-3, 2.2
    d = a / a_.cells
    r = d * np.ceil((b + 4 * d) / d - 1e-9)
    L = 120e-3
    conf = a_.kind == "conf"
    sim = ls.Simulation(min=[0, -r, -r], max=[L, r, r], mesh=ls.UniformMesh(d), run_time=1.6e-9)
    sim.courant = a_.courant
    sim.set_boundaries(x=ls.Absorber(60), y=ls.PEC_WALL, z=ls.PEC_WALL)
    band = (3e9, 20e9)
    sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), rf.Metal("outer", conductivity=a_.sigma, band=band, conformal=conf))
    sim.add_structure(ls.Cylinder([0, 0, 0], b, 4.0, "x"), ls.Medium("diel", eps=er))
    sim.add_structure(ls.Cylinder([0, 0, 0], a, 4.0, "x"), rf.Metal("inner", conductivity=a_.sigma, band=band, conformal=conf))
    xs = 20e-3
    tm = rf.tem_mode(sim, "x", xs, [xs, -r, -r], [xs, r, r], [xs, 0, 0], 10e9)
    # (little DC: the inner conductor is floating)
    sim.add_source(ls.ModeSource(0, xs, "+", [xs, -r, -r], [xs, r, r], tm["profile"], ls.GaussianPulse(10e9, 2.5e9), name="tem"))
    g = sim.grid()
    x, y, z = [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(q) for q in g]
    freqs = [6e9, 10e9, 14e9]
    st = [int(np.argmin(abs(x - p))) for p in (40e-3, 80e-3)]
    for n, i0 in enumerate(st):
        sim.add_monitor(ls.DFTMonitor(f"s{n}", [x[i0 - 2], -r, -r], [x[i0 + 2], r, r], freqs, ["Ey"]))
    t0 = time.time()
    res = sim.run(device=a_.device)
    sec = time.time() - t0
    kc = int(np.argmin(abs(z)))
    ja, jo = int(np.argmin(abs(y - a))), int(np.argmin(abs(y - b)))
    rows = []
    for fi, f in enumerate(freqs):
        amps = []
        for n, i0 in enumerate(st):
            raw = res.raw["dft"][f"s{n}"]["fields"]
            arr = np.asarray(res.field(f"s{n}", "Ey"))
            o = raw["Ey"]["origin"]
            # voltage along +y from the inner conductor to the outer one (cut edges keep their free part's field)
            v = [sum(arr[fi, i - o[0], j - o[1], kc - o[2]] * (y[j + 1] - y[j]) for j in range(ja - 1, jo + 1)) for i in (i0 - 1, i0, i0 + 1)]
            amps.append(forward_wave(v, [1.0, 1.0])[1])
        alpha = float(-np.log(abs(amps[1] / amps[0])) / (x[st[1]] - x[st[0]]))
        ref = coax_closed(f, a, b, er, 0.0, a_.sigma)
        rows.append({"freq": f, "alpha": alpha, "alpha_c_closed": ref["alpha_c"], "ratio": alpha / ref["alpha_c"]})
    out = {"study": "coax", "cells": a_.cells, "kind": a_.kind, "courant": a_.courant, "sigma": a_.sigma, "rows": rows, **meta(res, a_.device, sec)}
    print(f"coax {a_.kind} {a_.cells} cells/a, Courant {a_.courant}: alpha / closed form " + ", ".join(f"{r['ratio']:.4f}" for r in rows), flush=True)
    return out


def cavity(a_):
    R = 10e-3
    h = R / a_.cells
    f010 = J01 * C0 / (2 * np.pi * R)
    c = [0.37 * h, -0.21 * h]
    conf = a_.kind == "conf"
    m = rf.Metal("cu", conductivity=a_.sigma, band=(f010 / 1.5, f010 * 1.5), conformal=conf)
    xy = h * np.ceil((R + 3 * h) / h)
    if a_.caps == "pec":
        d = 4 * h
        sim = ls.Simulation(min=[-xy, -xy, 0], max=[xy, xy, d], mesh=ls.UniformMesh(h), run_time=1.0)
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), m)
        sim.add_structure(ls.Cylinder([c[0], c[1], d / 2], R, 1.0, "z"), ls.Medium("air"))
    else:
        d = h * round(R / h)
        zw = 3 * h
        sim = ls.Simulation(min=[-xy, -xy, -zw], max=[xy, xy, d + zw], mesh=ls.UniformMesh(h), run_time=1.0)
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), m)
        sim.add_structure(ls.Cylinder([c[0], c[1], d / 2], R, d, "z"), ls.Medium("air"))
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    sim.courant = a_.courant
    sim.run_time = 600 / f010
    sim.shutoff = None
    sim.add_source(ls.PointDipole([c[0] + 0.13 * h, c[1] + 0.07 * h, d / 2], "Ez", ls.GaussianPulse(f010, f010 / 20)))
    sim.add_monitor(ls.ProbeMonitor("p", [c[0] + 0.31 * R, c[1] - 0.17 * R, d / 2], ["Ez"]))
    t0 = time.time()
    res = sim.run(device=a_.device)
    sec = time.time() - t0
    t, v = (np.asarray(q, float).ravel() for q in res.time_series("p", "Ez"))
    dts = float(t[1] - t[0])
    i0 = len(v) // 4
    tt, vv = t[i0:], v[i0:]
    w = np.hanning(len(vv))
    spec = lambda f: abs(np.sum(vv * w * np.exp(2j * np.pi * f * tt)))  # noqa: E731
    fs = np.linspace(0.97 * f010, 1.03 * f010, 1201)
    fpk = fs[int(np.argmax([spec(f) for f in fs]))]
    lo, hi = fpk - (fs[1] - fs[0]), fpk + (fs[1] - fs[0])
    for _ in range(60):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if spec(m1) > spec(m2):
            hi = m2
        else:
            lo = m1
    fr = 0.5 * (lo + hi)
    nw = int(round(10 / (fr * dts)))
    cen, lam = [], []
    for s0 in range(i0, len(v) - nw + 1, nw):
        ts = t[s0:s0 + nw]
        cen.append(ts.mean())
        lam.append(np.log(abs(np.sum(v[s0:s0 + nw] * np.exp(2j * np.pi * fr * ts)))))
    sl = np.polyfit(cen, lam, 1)[0]
    q = -2 * np.pi * fr / (2 * sl)
    delta = np.sqrt(2 / (2 * np.pi * fr * MU0 * a_.sigma))
    q_closed = (R / delta) if a_.caps == "pec" else (R / delta) / (1 + R / d)
    out = {"study": "cavity", "cells": a_.cells, "kind": a_.kind, "caps": a_.caps, "courant": a_.courant, "f": fr, "f_err": fr / f010 - 1, "Q": q,
           "Q_closed": q_closed, "ratio": q / q_closed, **meta(res, a_.device, sec)}
    print(f"cavity {a_.kind} {a_.caps} {a_.cells} cells/R, Courant {a_.courant}: Q / closed form {q / q_closed:.4f} (f {fr / f010 - 1:+.2e})", flush=True)
    return out


def scene(name, sigma, courant):
    h = 1e-3
    cu = rf.Metal("cu", conductivity=sigma, band=(5e9, 15e9), conformal=True)
    if name == "can":
        l = 18 * h
        sim = ls.Simulation(min=[0, 0, 0], max=[l, l, 14 * h], mesh=ls.UniformMesh(h), run_time=1.0)
        sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), cu)
        sim.add_structure(ls.Cylinder([9.37e-3, 8.81e-3, 7.13e-3], 6.3 * h, 8.7 * h, "z"), ls.Medium("air"))
        box = ([3.0e-3, 2.5e-3, 2.7e-3], [15.7e-3, 15.1e-3, 11.5e-3])
        pts = ([11.1e-3, 9.6e-3, 5.3e-3], [8.1e-3, 10.6e-3, 8.3e-3])
        probes = ([5.2e-3, 7.7e-3, 6.1e-3], [12.9e-3, 10.3e-3, 4.2e-3])
    else:
        l = 22 * h
        sim = ls.Simulation(min=[0, 0, 0], max=[l, l, 2 * h], mesh=ls.UniformMesh(h), run_time=1.0)
        sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PERIODIC)
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), cu)
        sim.add_structure(ls.Cylinder([10.62e-3, 11.29e-3, 0], 8.7 * h, 1.0, "z"), ls.Medium("air"))
        sim.add_structure(ls.Cylinder([10.62e-3, 11.29e-3, 0], 2.3 * h, 1.0, "z"), cu)
        box = ([1.5e-3, 2.2e-3, 0], [19.8e-3, 20.4e-3, 2 * h])
        pts = ([15.1e-3, 11.0e-3, 0.5e-3], [10.4e-3, 16.0e-3, 0.5e-3])
        probes = ([6.3e-3, 9.1e-3, 1.2e-3], [13.7e-3, 15.2e-3, 0.7e-3])
    sim.courant = courant
    sim.shutoff = None
    return sim, box, pts, probes


def long_run(a_):
    sim, box, pts, _ = scene(a_.scene, 5.8e7, a_.courant)
    dt, _ = sim.time_info()
    fmax = 1 / (2 * dt)
    sim.add_source(ls.PointDipole(pts[0], "Ez", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
    sim.add_source(ls.PointDipole(pts[1], "Ex", ls.GaussianPulse(0.25 * fmax, 0.25 * fmax), name="d2"))
    sim.add_monitor(ls.EnergyMonitor("u", box[0], box[1], interval=max(1, a_.steps // 400)))
    sim.run_time = a_.steps * dt
    t0 = time.time()
    res = sim.run(device=a_.device)
    sec = time.time() - t0
    _, u = (np.asarray(v, dtype=float) for v in res.energy("u"))
    n = len(u)
    late = float(np.max(u[n * 4 // 5:]))
    out = {"study": "long", "scene": a_.scene, "courant": a_.courant, "dt": dt, "finite": bool(np.all(np.isfinite(u))), "u_10": float(u[n // 10]), "u_mid": float(u[n // 2]),
           "u_late_max": late, "late_over_mid": late / u[n // 2], "u_end": float(u[-1]), **meta(res, a_.device, sec)}
    print(f"long {a_.scene} Courant {a_.courant}, {out['steps']} steps: energy at 10 % {out['u_10']:.4e}, 50 % {out['u_mid']:.4e}, max of the last 20 % {late:.4e}", flush=True)
    return out


def agree(a_):
    sim, _, pts, probes = scene(a_.scene, 1e6, 0.99)
    dt, _ = sim.time_info()
    sim.add_source(ls.PointDipole(pts[0], "Ez", ls.GaussianPulse(10e9, 5e9)))
    sim.add_source(ls.PointDipole(pts[1], "Ex", ls.GaussianPulse(13e9, 5e9), name="d2"))
    comps = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    for k, p in enumerate(probes):
        sim.add_monitor(ls.ProbeMonitor(f"p{k}", p, comps))
    sim.run_time = 3000 * dt
    res = sim.run(device=a_.device)
    np.save(a_.out_npy, np.array([np.asarray(res.time_series(f"p{k}", c)[1], float).ravel() for k in range(len(probes)) for c in comps]))
    print(f"agree {a_.scene} {res.stats.get('backend')}", flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "agree" and sys.argv[2] == "--cmp":
        a, b = np.load(sys.argv[3]), np.load(sys.argv[4])
        print(json.dumps({"a": sys.argv[3], "b": sys.argv[4], "max_diff_over_peak": float(np.max(np.abs(a - b)) / np.max(np.abs(a)))}))
        return
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="study", required=True)
    for nm in ("coax", "cavity"):
        p = sub.add_parser(nm)
        p.add_argument("cells", type=int)
        p.add_argument("kind", choices=["stair", "conf"])
        p.add_argument("--sigma", type=float, default=1e5 if nm == "coax" else 5.8e7)
        if nm == "cavity":
            p.add_argument("--caps", default="pec", choices=["pec", "metal"])
    p = sub.add_parser("long")
    p.add_argument("scene", choices=["can", "coax"])
    p.add_argument("steps", type=int)
    p = sub.add_parser("agree")
    p.add_argument("scene", choices=["can", "coax"])
    p.add_argument("out_npy")
    for p in sub.choices.values():
        p.add_argument("--device", default="cpu")
        p.add_argument("--courant", type=float, default=0.99)
        p.add_argument("--out", default=None)
    a_ = ap.parse_args()
    if a_.study == "agree":
        return agree(a_)
    row = {"coax": coax, "cavity": cavity, "long": long_run}[a_.study](a_)
    if a_.out:
        open(a_.out, "a").write(json.dumps(row) + "\n")


if __name__ == "__main__":
    sys.exit(main())
