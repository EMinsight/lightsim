"""PEC sphere (radius 10 mm) under a plane wave in openEMS, for the
comparison with lightsim's sphere study (`conformal.py accuracy --study
sphere`) and the Mie series: backscattering and total scattering
cross-sections at 5.5, 7, 8.5, 10 and 11 GHz on a uniform mesh of step
r0 / cells, the same box (+-21 mm, plane-wave box +-14 mm, near-to-far box
+-17 mm) with an 8-cell PML outside the box (openEMS puts it on the
outermost cells of the mesh). openEMS (GPLv3; CSXCAD LGPLv3) is an external
program: this script imports its Python interface when it is installed;
nothing of openEMS is part of lightsim. Total scattering: the far field
integrated over the sphere of directions (5-degree grid).

    python benchmarks/rf/compare_openems_sphere.py --cells 10 [--threads N] [--out file.json]
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np

C0 = 299792458.0
ETA0 = 376.730313412


def mie_pec(x):
    from scipy.special import spherical_jn as jn, spherical_yn as yn

    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 6) + 1)
    j, y, jm, ym = jn(n, x), yn(n, x), jn(n - 1, x), yn(n - 1, x)
    psi, dpsi = x * j, x * jm - n * j
    hh, hm = j + 1j * y, jm + 1j * ym
    xi, dxi = x * hh, x * hm - n * hh
    a, b = dpsi / dxi, psi / xi
    return 2 / x**2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)), abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2 / x**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out) if a.out else None  # (openEMS changes the working directory)
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    r0 = 10e-3
    h = r0 / a.cells
    l, t, fb = 21e-3, 14e-3, 17e-3
    freqs = np.array([5.5e9, 7e9, 8.5e9, 10e9, 11e9])
    fdtd = openEMS(EndCriteria=1e-5, NrTS=400000)
    fdtd.SetGaussExcite(8e9, 3e9)
    fdtd.SetBoundaryCond(["PML_8"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)
    # openEMS puts its PML on the outermost 8 cells of the mesh: add them outside the box
    le = l + 8 * h
    lines = np.linspace(-le, le, int(round(2 * le / h)) + 1)
    for ax in "xyz":
        mesh.SetLines(ax, lines)
    # (the same sub-cell offset of the centre as the lightsim study)
    c = [0.31 * h, -0.23 * h, 0.17 * h]
    sph = csx.AddMetal("sphere")
    sph.AddSphere(priority=10, center=c, radius=r0)
    pw = csx.AddExcitation("plane_wave", exc_type=10, exc_val=[0, 0, 1])
    pw.SetPropagationDir([1, 0, 0])
    pw.SetFrequency(8e9)
    pw.AddBox([-t] * 3, [t] * 3)
    nf2ff = fdtd.CreateNF2FFBox(start=[-fb] * 3, stop=[fb] * 3)
    with tempfile.TemporaryDirectory() as d:
        t0 = time.time()
        kw = {"numThreads": a.threads} if a.threads else {}
        fdtd.Run(d, cleanup=True, **kw)
        sec = time.time() - t0
        th = np.arange(0, 181, 5.0)
        ph = np.arange(0, 360, 5.0)
        res = nf2ff.CalcNF2FF(d, freqs, th, ph, radius=1.0, center=[0, 0, 0], read_cached=False)
        # spectrum of the incident field: openEMS writes its excitation signal to "et"
        from openEMS.ports import UI_data

        einc = np.abs(np.asarray(UI_data(["et"], d, freqs).ui_f_val[0]))
        qb, qs = [], []
        for fi in range(len(freqs)):
            e2 = np.abs(res.E_theta[fi]) ** 2 + np.abs(res.E_phi[fi]) ** 2  # [theta, phi], |E| at r = 1 m per unit incident field
            # backscatter: theta = 90, phi = 180
            it, ip = int(np.argmin(abs(th - 90))), int(np.argmin(abs(ph - 180)))
            e2 = e2 / einc[fi] ** 2
            sig_b = 4 * np.pi * e2[it, ip]
            dth, dph = np.deg2rad(5.0), np.deg2rad(5.0)
            w = np.sin(np.deg2rad(th))[:, None] * dth * dph
            sig_s = float(np.sum(e2 * w))
            qb.append(sig_b / (np.pi * r0**2))
            qs.append(sig_s / (np.pi * r0**2))
    ka = 2 * np.pi * freqs / C0 * r0
    qb, qs = np.array(qb), np.array(qs)
    row = {"tool": "openEMS", "cells_per_radius": a.cells, "h": h, "freqs": freqs.tolist(), "ka": ka.tolist(), "q_back": qb.tolist(), "q_sca": qs.tolist(),
           "seconds": sec, "threads": a.threads or os.cpu_count(), "cells": len(lines) ** 3}
    try:  # the Mie series needs scipy (else compare afterwards)
        mie = np.array([mie_pec(x) for x in ka])
        row.update({"q_back_mie": mie[:, 1].tolist(), "q_sca_mie": mie[:, 0].tolist(), "err_sca_max": float(np.max(np.abs(qs / mie[:, 0] - 1))),
                    "err_back_max": float(np.max(np.abs(qb / mie[:, 1] - 1))), "err_back_rms": float(np.sqrt(np.mean((qb / mie[:, 1] - 1) ** 2)))})
    except ImportError:
        pass
    print(json.dumps({k: v for k, v in row.items() if not isinstance(v, list)}), flush=True)
    if out:
        json.dump(row, open(out, "w"), indent=1)
    print("## done openems sphere")


if __name__ == "__main__":
    main()
