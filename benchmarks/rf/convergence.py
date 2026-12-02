"""Convergence of the RF validation cases with the cell size.

Each study repeats one case of `lightsim validate` (crates/lightsim-core/src/
validation/rf.rs) at several cell sizes and fits the observed order p of the
error, err ~ h^p (least squares on log |err| against log h). References as in
the validation cases: closed forms, the Mie series, Pozar's cavity Q,
Hammerstad-Jensen; the dipole study records the resonance and the resonant
resistance for the comparison with the method of moments.

    python benchmarks/rf/convergence.py STUDY [--device cpu|cuda:0] [--out file.json]

STUDY: waveguide, sphere, cavity, copper_q, coax, microstrip, dipole, all (or a
comma-separated list). Every row carries the device and backend of its run.
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0
ETA0 = 376.730313412


def order(hs, errs):
    hs, errs = np.asarray(hs, float), np.abs(np.asarray(errs, float))
    ok = errs > 0
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(hs[ok]), np.log(errs[ok]), 1)[0])


def run(sim, device):
    t = time.time()
    r = sim.run(device=device)
    return r, time.time() - t, r.stats["backend"], sim.time_info()[0]


def waveguide(device):
    a, b = 22.86e-3, 10.16e-3
    rows = []
    for ny in (12, 24, 48):
        dy, dz = a / ny, b / (ny * 10 // 24)
        lx = 0.12
        sim = ls.Simulation(min=[0, 0, 0], max=[lx, a, b], mesh=ls.UniformMesh([dy, dy, dz]), run_time=8e-9)
        sim.set_boundaries(x=ls.PML(12), y=ls.PEC_WALL, z=ls.PEC_WALL)
        f = 10e9
        # planes on grid nodes (a monitor plane moves to the nearest node)
        xs, x1, x2 = (round(x / dy) * dy for x in (0.02, 0.05, 0.09))
        m = lambda x: rf.waveguide_mode(sim, 0, x, [x, 0, 0], [x, a, b], f)["profile"]  # noqa: E731
        sim.add_source(ls.ModeSource(0, xs, "+", [xs, 0, 0], [xs, a, b], m(xs), ls.GaussianPulse(f, 2e9)))
        sim.add_monitor(ls.ModeMonitor("m1", 0, x1, [x1, 0, 0], [x1, a, b], [f], [m(x1)]))
        sim.add_monitor(ls.ModeMonitor("m2", 0, x2, [x2, 0, 0], [x2, a, b], [f], [m(x2)]))
        r, sec, be, dt = run(sim, device)
        ratio = r.mode_amplitudes("m2")[0][0] / r.mode_amplitudes("m1")[0][0]
        k = 2 * np.pi * f / C0
        beta = np.sqrt(k**2 - (np.pi / a) ** 2)
        ph = np.angle(ratio)
        bm = (ph + 2 * np.pi * np.round((beta * (x2 - x1) - ph) / (2 * np.pi))) / (x2 - x1)
        rows.append({"h": dy, "beta": float(bm), "reference": float(beta), "rel_err": float(bm / beta - 1), "seconds": sec, "backend": be, "dt": dt})
    return rows


def _mie_pec(x):
    from scipy.special import spherical_jn as jn, spherical_yn as yn

    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 6) + 1)
    j, y, jm, ym = jn(n, x), yn(n, x), jn(n - 1, x), yn(n - 1, x)
    psi, dpsi = x * j, x * jm - n * j
    h, hm = j + 1j * y, jm + 1j * ym
    xi, dxi = x * h, x * hm - n * h
    a, b = dpsi / dxi, psi / xi
    return 2 / x**2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)), abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2 / x**2


def sphere(device):
    r0 = 10e-3
    rows = []
    for cells in (5, 10, 20):
        d = r0 / cells
        l = 21e-3
        sim = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(d), run_time=4e-9)
        sim.add_structure(ls.Sphere([0, 0, 0], r0), rf.Metal("m"))
        sig = ls.GaussianPulse(8e9, 3e9)
        t = 14e-3
        sim.add_source(ls.TFSF([-t] * 3, [t] * 3, 0, "+", "Ez", sig, name="pw"))
        freqs = [5.5e9, 7e9, 8.5e9, 10e9, 11e9]
        fb = 17e-3
        sim.add_monitor(ls.FarFieldMonitor("ff", [-fb] * 3, [fb] * 3, freqs, [np.pi / 2], [np.pi]))
        sim.add_monitor(ls.FluxBoxMonitor("sca", [-fb] * 3, [fb] * 3, freqs))
        r, sec, be, dt = run(sim, device)
        rcs = rf.radar_cross_section(r, "ff", "pw")[:, 0, 0]
        ss = r.raw["source_spectra"]["pw"]
        fr = np.asarray(ss["freqs"])
        sp = np.array([complex(ss["re"][np.argmin(abs(fr - f))], ss["im"][np.argmin(abs(fr - f))]) for f in freqs])
        ka = 2 * np.pi * np.asarray(freqs) / C0 * r0
        q = np.array([_mie_pec(x) for x in ka])
        qs = np.asarray(r.flux("sca")) / (np.abs(sp) ** 2 / (2 * ETA0)) / (np.pi * r0**2)
        qb = rcs / (np.pi * r0**2)
        rows.append({"h": d, "cells_per_radius": cells, "ka": ka.tolist(), "q_sca": qs.tolist(), "q_sca_mie": q[:, 0].tolist(), "q_back": qb.tolist(), "q_back_mie": q[:, 1].tolist(),
                     "rel_err": float(np.max(np.abs(qs / q[:, 0] - 1))), "rel_err_back_max": float(np.max(np.abs(qb / q[:, 1] - 1))),
                     "rel_err_back_band": float(np.sum(qb) / np.sum(q[:, 1]) - 1), "seconds": sec, "backend": be, "dt": dt})
    return rows


def _cavity(sigma, cells, run_time):
    a, b, c = 22.86e-3, 10.16e-3, 30e-3
    n = [cells, max(2, round(cells * 10 / 24)), round(cells * 30 / 24)]
    h = [a / n[0], b / n[1], c / n[2]]
    f101 = 0.5 * C0 * np.sqrt(1 / a**2 + 1 / c**2)
    if sigma == 0:
        sim = ls.Simulation(min=[0, 0, 0], max=[a, b, c], mesh=ls.UniformMesh(h), run_time=run_time)
    else:
        w = [2 * x for x in h]
        sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[a + w[0], b + w[1], c + w[2]], mesh=ls.UniformMesh(h), run_time=run_time)
        sim.add_structure(ls.Box([-w[0], -w[1], -w[2]], [a + w[0], b + w[1], c + w[2]]), rf.Metal("cu", sigma))
        sim.add_structure(ls.Box([0, 0, 0], [a, b, c]), ls.Medium("air"))
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim, (a, b, c), h, f101


def cavity(device):
    rows = []
    for cells in (12, 24, 48):
        sim, (a, b, c), h, f101 = _cavity(0.0, cells, 60e-9)
        sim.add_source(ls.PointDipole([0.31 * a, 0.5 * b, 0.23 * c], "Ey", ls.GaussianPulse(f101, 1e9)))
        sim.add_monitor(ls.ProbeMonitor("p", [0.62 * a, 0.5 * b, 0.41 * c], ("Ey",)))
        r, sec, be, dt = run(sim, device)
        _, x = r.time_series("p", "Ey")
        x = np.asarray(x, float).ravel()
        x = x[len(x) // 10:]
        win = np.hanning(len(x))
        fs = np.linspace(f101 * 0.98, f101 * 1.02, 4001)
        spec = np.abs(np.exp(2j * np.pi * np.outer(fs, np.arange(len(x)) * dt)) @ (x * win))
        fm = float(fs[np.argmax(spec)])
        rows.append({"h": h[0], "f101": fm, "reference": float(f101), "rel_err": fm / f101 - 1, "seconds": sec, "backend": be, "dt": dt})
    return rows


def copper_q(device):
    rows = []
    sigma = rf.COPPER
    for cells in (12, 24, 48):
        sim, (a, b, c), h, f101 = _cavity(sigma, cells, 45e-9)
        sim.add_source(ls.PointDipole([a / 2, b / 2, c / 2], "Ey", ls.GaussianPulse(f101, 0.5e9)))
        sim.add_monitor(ls.EnergyMonitor("u", [0, 0, 0], [a, b, c], interval=20))
        r, sec, be, dt = run(sim, device)
        tt, e = r.energy("u")
        tt, e = np.asarray(tt), np.asarray(e)
        k = int(0.4 * len(e))
        slope = np.polyfit(tt[k:], np.log(e[k:]), 1)[0]
        q = 2 * np.pi * f101 / -slope
        rs = float(rf.surface_resistance(sigma, f101))
        kk = 2 * np.pi * f101 / C0
        qa = (kk * a * c) ** 3 * b * ETA0 / (2 * np.pi**2 * rs) / (2 * a**3 * b + 2 * b * c**3 + a**3 * c + a * c**3)
        rows.append({"h": h[0], "q": float(q), "reference": float(qa), "rel_err": float(q / qa - 1), "seconds": sec, "backend": be, "dt": dt})
    return rows


def coax(device):
    ra, rb = 1e-3, 2.3e-3
    za = ETA0 / (2 * np.pi) * np.log(rb / ra)
    rows = []
    for cells in (4, 8, 16, 32):
        d = ra / cells
        rr = rb + 6 * d
        sim = ls.Simulation(min=[0, -rr, -rr], max=[4 * d, rr, rr], mesh=ls.UniformMesh(d), run_time=1e-12)
        sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
        cyl = lambda r: ls.Cylinder([2 * d, 0, 0], r, length=8 * d, axis="x")  # noqa: E731
        sim.add_structure(cyl(rb + 3 * d), rf.Metal("outer"))
        sim.add_structure(cyl(rb), ls.Medium("air"))
        sim.add_structure(cyl(ra), rf.Metal("inner"))
        t = time.time()
        m = rf.tem_mode(sim, "x", 2 * d, [0, -rr, -rr], [0, rr, rr], [0, 0, 0], 1e9)
        rows.append({"h": d, "cells_per_radius": cells, "z0": m["z0"], "reference": float(za), "rel_err": m["z0"] / za - 1, "seconds": time.time() - t, "backend": "port-mode solver (CPU)"})
    return rows


def _hj(w, h, er):
    u = w / h
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    f = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z01 = ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + 4 / u**2))
    return float(z01 / np.sqrt(ee)), float(ee)


def microstrip(device):
    eps_r, hs, w = 2.2, 0.794e-3, 2.46e-3
    rows = []
    z_hj, e_hj = _hj(w, hs, eps_r)
    for nh in (3, 6, 12, 24):
        dz = hs / nh
        dy = w / (2 * nh)
        wy, hz = 12 * w, 12 * hs
        sim = ls.Simulation(min=[0, -wy / 2, 0], max=[4 * dy, wy / 2, hz], mesh=ls.UniformMesh([dy, dy, dz]), run_time=1e-12)
        sim.set_boundaries(x=ls.PERIODIC, y=ls.PMC_WALL, z=[ls.PEC_WALL, ls.PMC_WALL])
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, hs]), ls.Medium("sub", eps=eps_r))
        sim.add_metal_sheet(rf.MetalSheet("z", hs, min=[-1, -w / 2, hs], max=[1, w / 2, hs]))
        t = time.time()
        m = rf.tem_mode(sim, "x", 2 * dy, [0, -wy / 2, 0], [0, wy / 2, hz], [0, 0, hs], 1e9)
        rows.append({"h": dz, "cells_per_height": nh, "z0": m["z0"], "eps_eff": m["neff"] ** 2, "z0_hj": z_hj, "eps_eff_hj": e_hj, "rel_err": m["z0"] / z_hj - 1,
                     "rel_err_eps": m["neff"] ** 2 / e_hj - 1, "seconds": time.time() - t, "backend": "port-mode solver (CPU)"})
    return rows


def dipole(device):
    """Half-wave dipole of one held line (equivalent radius 0.1967 h, from the
    validation case's static solve), 10 mm gap, at three steps: resonance and
    resonant resistance (compare with the method of moments for each radius)."""
    rows = []
    l = 0.15
    for d in (5e-3, 2.5e-3, 1.25e-3):
        sim = ls.Simulation(min=[-0.15, -0.15, -0.2], max=[0.15, 0.15, 0.2], mesh=ls.UniformMesh(d), run_time=25e-9)
        sim.add_medium(rf.Metal("wire"))
        g = 10e-3
        sim.add_structure(ls.Box([0, 0, -l / 2], [0, 0, -g / 2]), "wire")
        sim.add_structure(ls.Box([0, 0, g / 2], [0, 0, l / 2]), "wire")
        freqs = np.linspace(0.8e9, 1.1e9, 61)
        sim.add_port(rf.LumpedPort("feed", [0, 0, -g / 2], [0, 0, g / 2], "z", freqs, signal=ls.GaussianPulse(0.95e9, 0.6e9)))
        r, sec, be, dt = run(sim, device)
        z = rf.input_impedance(r, "feed")
        x = -z.imag
        i = int(np.argmax(np.sign(x[:-1]) != np.sign(x[1:])))
        tt = x[i] / (x[i] - x[i + 1])
        fr = freqs[i] + tt * (freqs[i + 1] - freqs[i])
        rr = z.real[i] + tt * (z.real[i + 1] - z.real[i])
        rows.append({"h": d, "resonance": float(fr), "r_at_resonance": float(rr), "equivalent_radius": 0.1967 * d, "seconds": sec, "backend": be, "dt": dt, "steps_per_period_at_1GHz": 1 / (1e9 * dt)})
    return rows


STUDIES = {"waveguide": waveguide, "sphere": sphere, "cavity": cavity, "copper_q": copper_q, "coax": coax, "microstrip": microstrip, "dipole": dipole}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = list(STUDIES) if a.study == "all" else a.study.split(",")
    out = {}
    for nm in names:
        rows = STUDIES[nm](a.device)
        for rw in rows:
            rw["device"] = a.device
        out[nm] = {"rows": rows, "order": order([rw["h"] for rw in rows], [rw.get("rel_err", np.nan) for rw in rows])}
        print(nm, "order", round(out[nm]["order"], 2), flush=True)
        for rw in rows:
            print("   ", {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in rw.items() if not isinstance(v, list)}, flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print("## done convergence")


if __name__ == "__main__":
    main()
