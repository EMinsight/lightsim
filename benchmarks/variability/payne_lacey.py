#!/usr/bin/env python3
"""Sidewall-roughness scattering loss: lightsim's line-edge roughness in a
2-D FDTD Monte Carlo against the Payne-Lacey model.

A silicon slab waveguide in silica (2-D, top view, 0.2 um wide: single
mode), the electric field along the walls (lightsim's polarization "tm",
the slab TE mode of Payne and Lacey), rough over 50 um with independent
walls. For each (sigma, correlation length) an ensemble of rough guides is
run through lightsim.variability's S-parameter Monte Carlo
(lightsim.run_many in batches on the device given); the loss coefficient is
alpha = -ln(<|S21|^2> / |S21_smooth|^2) / L. The model (F. P. Payne and
J. P. R. Lacey, Opt. Quantum Electron. 26, 977 (1994), eq. 8, the
volume-current result for one rough interface, doubled for two independent
walls):

    alpha = 2 phi(d)^2 (n1^2 - n2^2)^2 k0^3 / (4 pi n1) int_0^pi R~(beta - n2 k0 cos t) dt

with phi the mode field normalised to unit integral of phi^2 and R~ the
power spectrum of the edge, R~(W) = 2 sigma^2 Lc / (1 + Lc^2 W^2)
(exponential autocorrelation).

    python benchmarks/variability/payne_lacey.py --device cuda:0 --out pl.json
    python benchmarks/variability/payne_lacey.py --quick --device cpu   # a small check
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import lightsim
import lightsim.layout as ll
import lightsim.variability as lv

N1, N2, WIDTH, LAM = 3.476, 1.444, 0.2, 1.55  # um


def slab_te(n1, n2, d, lam):
    """Even TE mode of a symmetric slab of half-width d (um): beta (1/um), phi(d)^2 (1/um), k0."""
    k0 = 2 * math.pi / lam
    kap = lambda b: math.sqrt(n1**2 * k0**2 - b**2)  # noqa: E731
    gam = lambda b: math.sqrt(b**2 - n2**2 * k0**2)  # noqa: E731
    lo = max(n2 * k0, math.sqrt(max(n1**2 * k0**2 - (math.pi / 2 / d) ** 2, 0.0))) * (1 + 1e-12)
    b = brentq(lambda b: kap(b) * math.tan(kap(b) * d) - gam(b), lo, n1 * k0 * (1 - 1e-12))
    ka, g = kap(b), gam(b)
    a2 = 1 / (d + math.sin(2 * ka * d) / (2 * ka) + math.cos(ka * d) ** 2 / g)
    return b, a2 * math.cos(ka * d) ** 2, k0


def payne_lacey(sigma, lc, kind="exponential", walls=2, n1=N1, n2=N2, width=WIDTH, lam=LAM):
    """Power loss coefficient (1/um) of the slab TE mode, sigma and lc in um."""
    b, phi2, k0 = slab_te(n1, n2, width / 2, lam)
    if kind == "exponential":
        R = lambda w: 2 * sigma**2 * lc / (1 + (lc * w) ** 2)  # noqa: E731
    else:
        R = lambda w: math.sqrt(math.pi) * sigma**2 * lc * math.exp(-((lc * w) ** 2) / 4)  # noqa: E731
    integral = quad(lambda t: R(b - n2 * k0 * math.cos(t)), 0, math.pi, limit=200)[0]
    return walls * phi2 * (n1**2 - n2**2) ** 2 * k0**3 / (4 * math.pi * n1) * integral


def tech():
    return ll.Technology(
        [ll.Level("box", -2.0, 2.0, "sio2"), ll.Level("clad", 0.0, 2.0, "sio2"), ll.Level("core", 0.0, 0.22, "si", [(1, 0)], mesh_order=1)],
        {"si": ll.Material("si", N1), "sio2": ll.Material("sio2", N2)},
    )


def measure(sigma_nm, lc_nm, n, rough_um=50.0, device="cpu", seed=1, resolution=100, workers=None, kind="exponential", batch=16):
    """<|S21|^2> over n rough guides (and the smooth one): (mean, standard error, values, seconds)."""
    um = 1e-6
    lead = 2.0
    L = rough_um + 2 * lead
    lay = ll.Layout("wg", {(1, 0): [np.array([(0, -WIDTH / 2), (L, -WIDTH / 2), (L, WIDTH / 2), (0, WIDTH / 2)]) * um]})
    ports = [{"name": "o1", "x": 0.0, "y": 0.0, "width": WIDTH, "orientation": 180.0, "layer": [1, 0]}, {"name": "o2", "x": L, "y": 0.0, "width": WIDTH, "orientation": 0.0, "layer": [1, 0]}]
    defects = []
    if sigma_nm > 0:
        window = ((lead * um + 2 * lc_nm * 1e-9, -1 * um), ((L - lead) * um - 2 * lc_nm * 1e-9, 1 * um))
        defects = [lv.LineEdgeRoughness(sigma_nm * 1e-9, lc_nm * 1e-9, kind, window=window, spacing=min(lc_nm, 20) / 4 * 1e-9)]
    fab = lv.Fabrication(tech(), [], defects)
    metric = lambda sp: {"T": float(abs(sp["o2", "o1"][0]) ** 2)}  # noqa: E731
    ev = lv.SParameterEvaluator(fab, lay, ports, metric, device=device, workers=workers, sources=["o1"], is_3d=False, effective_index=False, polarization="tm", resolution=resolution, wavelengths=np.array([LAM * um]), margin=1.0)
    mc = lv.MonteCarlo([], "mc", seed=seed)
    t0 = time.perf_counter()
    res = mc.run(ev, samples=[lv.Sample(i, {}, lv.sampling._seed_of(seed, i)) for i in range(n)], batch=batch)
    st = res.summary("T")
    return st["mean"], st["stderr"] if n > 1 else 0.0, res.values("T").tolist(), time.perf_counter() - t0, dict(ev.timing)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n", type=int, default=16, help="rough guides per point")
    ap.add_argument("--quick", action="store_true", help="two points, 4 guides, 20 um")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rough = 20.0 if a.quick else 50.0
    n = 4 if a.quick else a.n
    sigmas = [4.0, 8.0] if a.quick else [2.0, 3.0, 4.0, 6.0]
    lcs = [] if a.quick else [10.0, 25.0, 50.0, 100.0, 200.0, 500.0]
    rec = {"device": a.device, "lightsim": lightsim.__version__, "n": n, "rough_um": rough, "width_um": WIDTH, "points": []}
    T0, _, _, t_s, _ = measure(0, 50, 1, rough, a.device, workers=a.workers)
    rec["T_smooth"] = T0
    print(f"smooth: T = {T0:.6f} ({t_s:.1f} s)", flush=True)
    pts = [(s, 50.0) for s in sigmas] + [(4.0, lc) for lc in lcs if lc != 50.0]
    for s, lc in pts:
        T, se, vals, secs, timing = measure(s, lc, n, rough, a.device, workers=a.workers)
        alpha = -math.log(T / T0) / rough
        # standard error of alpha from that of <T>
        se_a = se / T / rough
        model = payne_lacey(s * 1e-3, lc * 1e-3)
        rec["points"].append({"sigma_nm": s, "lc_nm": lc, "T": T, "T_se": se, "alpha_per_um": alpha, "alpha_se": se_a, "payne_lacey_per_um": model, "ratio": alpha / model, "seconds": secs, "timing": timing, "T_values": vals})
        print(f"sigma {s:4.1f} nm  Lc {lc:5.0f} nm  <T> {T:.5f} +- {se:.5f}  alpha {alpha * 1e4 * 10 / math.log(10):7.1f} dB/cm  Payne-Lacey {model * 1e4 * 10 / math.log(10):7.1f} dB/cm  ratio {alpha / model:.3f} +- {se_a / model:.3f}  ({secs:.1f} s)", flush=True)
    by_lc = [p for p in rec["points"] if p["lc_nm"] == 50.0]
    if len(by_lc) >= 2:
        x = np.log([p["sigma_nm"] for p in by_lc])
        y = np.log([p["alpha_per_um"] for p in by_lc])
        rec["sigma_exponent"] = float(np.polyfit(x, y, 1)[0])
        print(f"alpha ~ sigma^{rec['sigma_exponent']:.3f} (model: 2)")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
