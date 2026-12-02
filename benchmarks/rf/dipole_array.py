"""Directivity of a two-element broadside array of half-wave dipoles.

Two parallel wires (the rf_dipole case's wire: 0.15 m of one line of metal
edges along z, a 10 mm gap with a 50-ohm lumped port), 0.16 m apart along x,
both ports driven with the same signal: by symmetry the two carry the same
current, so the pattern is the element's times the array factor
`2 cos(k d / 2 sin(theta) cos(phi))`, largest broadside (+-y). Directivity
`4 pi U(theta = 90, phi = 90) / P_rad` with P_rad the power through the
far-field box, against the closed form of sinusoidal currents on wires of
length L (Balanis, Antenna Theory, chapters 4 and 6: the element pattern
`(cos(k L/2 cos(theta)) - cos(k L/2)) / sin(theta)` times the array factor,
integrated over the sphere), for the array and for a single dipole on the
same mesh (whose ratio to its own closed form calibrates the current
shape). The FDTD wire is electrically about one cell longer than its metal
(see the guide), so the closed forms are also given for L + h.

    python benchmarks/rf/dipole_array.py --step 5e-3 2.5e-3 --device cuda:0 [--out file.jsonl]
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0
LENGTH, GAP, SPACING = 0.15, 10e-3, 0.16
FREQS = [0.9e9, 0.937e9, 0.95e9]


def closed_form(f, L, d, n_elem):
    """Directivity at broadside (+y) of n_elem (1 or 2) z-directed dipoles of length L with sinusoidal currents, x-spacing d."""
    k = 2 * np.pi * f / C0
    th = np.linspace(1e-6, np.pi - 1e-6, 2001)
    ph = np.linspace(0, 2 * np.pi, 2001)
    T, P = np.meshgrid(th, ph, indexing="ij")
    el = ((np.cos(k * L / 2 * np.cos(T)) - np.cos(k * L / 2)) / np.sin(T)) ** 2
    af = (2 * np.cos(k * d / 2 * np.sin(T) * np.cos(P))) ** 2 if n_elem == 2 else 1.0
    u = el * af
    prad = np.trapezoid(np.trapezoid(u * np.sin(T), ph, axis=1), th)
    umax = ((1 - np.cos(k * L / 2)) ** 2) * (4.0 if n_elem == 2 else 1.0)
    return 4 * np.pi * umax / prad


def build(h, n_elem):
    xs = [-SPACING / 2, SPACING / 2] if n_elem == 2 else [0.0]
    sim = ls.Simulation(min=[-0.25, -0.15, -0.2], max=[0.25, 0.15, 0.2], mesh=ls.UniformMesh(h), run_time=25e-9)
    sim.add_medium(rf.Metal("wire"))
    sig = ls.GaussianPulse(0.95e9, 0.6e9)
    for n, x in enumerate(xs):
        sim.add_structure(ls.Box([x, 0, -LENGTH / 2], [x, 0, -GAP / 2]), "wire")
        sim.add_structure(ls.Box([x, 0, GAP / 2], [x, 0, LENGTH / 2]), "wire")
        sim.add_port(rf.LumpedPort(f"feed{n}", [x, 0, -GAP / 2], [x, 0, GAP / 2], "z", FREQS, signal=sig))
    theta = np.linspace(0, np.pi, 37)
    phi = np.linspace(0, 2 * np.pi, 73)
    sim.add_monitor(ls.FarFieldMonitor("ff", [-0.2, -0.1, -0.15], [0.2, 0.1, 0.15], FREQS, theta, phi))
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, nargs="+", default=[5e-3])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for h in a.step:
        for n_elem in (1, 2):
            sim = build(h, n_elem)
            t = time.time()
            res = sim.run(device=a.device)
            sec = time.time() - t
            ff = res.far_field("ff")
            th, ph = ff["theta"], ff["phi"]
            it, ip = int(np.argmin(abs(th - np.pi / 2))), int(np.argmin(abs(ph - np.pi / 2)))
            rows = []
            for fi, f in enumerate(ff["freqs"]):
                u = ff["intensity"][fi]
                d_fdtd = 4 * np.pi * u[it, ip] / ff["flux"][fi]
                d_sum = 4 * np.pi * u[it, ip] / np.trapezoid(np.trapezoid(u * np.sin(th)[:, None], ph, axis=1), th)
                ref = closed_form(f, LENGTH, SPACING, n_elem)
                ref_h = closed_form(f, LENGTH + h, SPACING, n_elem)
                p = rf.port(res, "feed0")
                zf = complex(np.conj(np.interp(f, p["freqs"], p["z"].real) + 1j * np.interp(f, p["freqs"], p["z"].imag)))
                rows.append({"freq": float(f), "directivity": float(d_fdtd), "directivity_from_pattern": float(d_sum), "closed_form": float(ref), "closed_form_L_plus_h": float(ref_h),
                             "z_port0": [zf.real, zf.imag]})
                print(f"h {h * 1e3:.2f} mm, {n_elem} element(s), {f / 1e9:.3f} GHz: D {d_fdtd:.4f} ({10 * np.log10(d_fdtd):.3f} dBi), closed form {ref:.4f} (L+h {ref_h:.4f}),"
                      f" FDTD / closed form {d_fdtd / ref:.4f}; Z (R + jX) {zf.real:.1f}{zf.imag:+.1f}j", flush=True)
            row = {"case": "dipole_array", "elements": n_elem, "h": h, "spacing": SPACING, "length": LENGTH, "per_freq": rows, "seconds": sec, "steps": res.stats.get("steps"),
                   "device": a.device, "backend": res.stats.get("backend")}
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
