"""Gradient-based design of the antenna-coupled field sensor's electrodes.

Maximise the phase per incident V/m of antenna_sensor.py's sensor at one
frequency over the electrode gap g and the electrode length L_e, through the
hierarchical chain:

    S = k0 |int dn_eff dz per volt| |V_gap per V/m|,
    int dn_eff dz per volt = (dn_eff/dV)(g) (L_e + d_end),
    V_gap = V_oc Z_L / (Z_a + Z_L),  Z_L = i / (w (C'(g) L_e + C_end)),

with the antenna's V_oc and Z_a from its GPU runs (results/antenna_sensor.json),
dn_eff/dV and its gradient in g from the adjoint (lightsim.electro_optic.
tfln_gradient), C'(g) from the 2-D statics (its derivative by central
differences) and the end corrections d_end, C_end of the 3-D GPU statics of
the 20, 100 and 400 um electrodes (d_end scaled with the gap). Constraints:
the gold electrodes' optical absorption at most 0.1 dB/cm, and L_e at most a
tenth of the electrode line's microwave wavelength (where the lumped model
held against the direct runs). Projected gradient ascent on log S with a
backtracking line search; the result is then checked by the 3-D statics and
a direct full-wave run (antenna_sensor.py with the optimised electrodes).

    PYTHONPATH=python python3 benchmarks/electro_optic/optimise_sensor.py [--freq 80e9]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import lightsim.electro_optic as eo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from antenna_sensor import LAM, P, UM, sensor_tfln  # noqa: E402

C0 = 299792458.0
LOSS_MAX = 10.0  # dB/m = 0.1 dB/cm


def antenna_at(freq):
    a = json.loads((HERE / "results" / "antenna_sensor.json").read_text())["antenna"]
    f = np.asarray(a["freqs"])
    i = int(np.argmin(abs(f - freq)))
    cx = lambda d: complex(d["re"][i], d["im"][i])  # noqa: E731
    return float(f[i]), cx(a["z_a"]), cx(a["v_oc_per_incident"])


def end_corrections():
    """d_end (field) and C_end (capacitance) of the 3-D statics at g = 5 um."""
    st = json.loads((HERE / "results" / "antenna_sensor.json").read_text())["statics"]
    ds, cs = [], []
    for k, s in st.items():
        le = float(k.split()[0]) * UM
        ds.append(s["grid3d"]["int_dneff_dz_per_V"] / s["fem2d"]["dneff_dV_per_m"] - le)
        cs.append(s["grid3d"]["capacitance"] - s["fem2d"]["C_per_m"] * le)
    return float(np.mean(ds)), float(np.mean(cs)), ds, cs


cache: dict = {}


def chain(g):
    """dn/dV, d(dn/dV)/dg (adjoint), C', dC'/dg (central differences), absorption and its gradient."""
    key = round(g, 12)
    if key in cache:
        return cache[key]
    dev = dict(sensor_tfln(), gap=g)
    t0 = time.time()
    r = eo.tfln_gradient(dev, LAM, margin=0.5 * g + 1.0e-6, mode_size=0.1e-6, rib_size=25e-9, metal_size=30e-9)
    t_adj = time.time() - t0

    def cprime(gg):
        return eo.run({"wavelength": LAM, "device": {"tfln": dict(sensor_tfln(), gap=gg)}, "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0}}})["rf"]["capacitance_per_m"]

    h = 20e-9
    c0, cp, cm = cprime(g), cprime(g + h), cprime(g - h)
    out = {"dn_dv": r["dn_dv"], "d_dn_dv": r["gradients"]["gap"]["d_dn_dv"], "C": c0, "dC": (cp - cm) / (2 * h),
           "loss": r["loss_db_per_m"], "d_loss": r["gradients"]["gap"]["d_loss"], "seconds_adjoint": t_adj, "seconds": time.time() - t0}
    cache[key] = out
    return out


def objective(x, freq, za, voc, d_end5, c_end):
    """log S and its gradient in (g, L_e); x in metres."""
    g, le = x
    c = chain(g)
    w = 2 * math.pi * freq
    d_end = d_end5 * g / (5 * UM)
    leff = le + d_end
    ce = c["C"] * le + c_end
    zl = 1j / (w * ce)
    vg = voc * zl / (za + zl)
    k0 = 2 * math.pi / LAM
    s = k0 * abs(c["dn_dv"]) * leff * abs(vg)
    # d log|V_gap| / d C_e = -Re(1 / (C_e (1 + Z_L / Z_a)))... from V_gap = V_oc / (1 + Z_a / Z_L) = V_oc / (1 - i w C_e Z_a)
    t = -1j * w * za
    dlogv_dce = -(t / (1 + t * ce)).real
    dlog_dg = c["d_dn_dv"] / c["dn_dv"] + (d_end5 / (5 * UM)) / leff + dlogv_dce * c["dC"] * le
    dlog_dle = 1.0 / leff + dlogv_dce * c["C"]
    return math.log(s), np.array([dlog_dg, dlog_dle]), {"S": s, "v_gap": abs(vg), "C_e": ce, "leff": leff, "loss_db_per_cm": c["loss"] / 100, **{k: c[k] for k in ("dn_dv", "C")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, default=80e9)
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()
    freq, za, voc = antenna_at(args.freq)
    d_end5, c_end, ds, cs = end_corrections()
    n_m = 2.0
    le_max = C0 / (freq * n_m) / 10
    lo, hi = np.array([2.0 * UM, 5 * UM]), np.array([10 * UM, le_max])
    x = np.array([P["gap"], 100 * UM])
    hist = []
    t0 = time.time()
    f, gr, info = objective(x, freq, za, voc, d_end5, c_end)
    scale = np.array([1 * UM, 50 * UM])  # natural step sizes
    step = 1.0
    for it in range(args.iters):
        c = chain(x[0])
        feasible_g = c["loss"] <= LOSS_MAX
        hist.append({"iter": it, "gap_um": x[0] / UM, "le_um": x[1] / UM, "log_S": f, "grad": gr.tolist(), **info, "loss_ok": feasible_g})
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in hist[-1].items()}))
        d = gr * scale * scale  # scaled gradient direction
        if not feasible_g and d[0] < 0:
            d[0] = abs(d[0])  # absorption too high: open the gap
        elif c["loss"] > 0.9 * LOSS_MAX and d[0] < 0:
            d[0] = 0.0  # on the absorption limit: move along it (the gap stays)
        for q in range(2):  # on a bound: no step through it
            if (x[q] <= lo[q] and d[q] < 0) or (x[q] >= hi[q] and d[q] > 0):
                d[q] = 0.0
        if not np.any(d):
            break
        improved = False
        for _ in range(8):
            xn = np.clip(x + step * d, lo, hi)
            fn, grn, infon = objective(xn, freq, za, voc, d_end5, c_end)
            ok = chain(xn[0])["loss"] <= LOSS_MAX
            if fn > f and ok:
                x, f, gr, info = xn, fn, grn, infon
                step *= 1.5
                improved = True
                break
            step *= 0.5
        if not improved:
            break
    c = chain(x[0])
    hist.append({"iter": "final", "active": {"absorption": bool(c["loss"] > 0.9 * LOSS_MAX), "le_max": bool(x[1] >= hi[1] - 1e-12)}, "gap_um": x[0] / UM, "le_um": x[1] / UM, "log_S": f, "grad": gr.tolist(), **info, "loss_ok": c["loss"] <= LOSS_MAX})
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in hist[-1].items()}))
    out = {"freq": freq, "z_a": [za.real, za.imag], "v_oc_per_incident": [voc.real, voc.imag], "d_end_at_5um": d_end5, "C_end": c_end,
           "d_end_per_length": ds, "C_end_per_length": cs, "le_max": le_max, "bounds": [lo.tolist(), hi.tolist()], "loss_max_db_per_cm": LOSS_MAX / 100,
           "history": hist, "seconds": time.time() - t0, "evaluations": len(cache), "device": "CPU (2-D finite elements and adjoint)"}
    (HERE / "results" / "optimise_sensor.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
