"""Gradient-based design of a thin-film LiNbO3 phase shifter through the
whole electro-optic chain.

Minimise V_pi L (one arm) of an x-cut rib between a signal and a ground
electrode, over the electrode gap, the rib top width and the slab thickness
(the rib height stays 300 nm, so the film grows with the slab), subject to
the optical absorption of the gold electrodes staying below 0.1 dB/cm.
Gradients come from ``lightsim.electro_optic.tfln_gradient`` (the adjoint of
the electrostatic solve plus the mixed derivative of the optical eigenvalue;
checked against finite differences in ``lightsim validate``, case
eo_gradients). The optimiser is a gradient-projection method: the
constraint is c = log(loss / loss_max) <= 0 (the absorption falls off
exponentially with the metal-to-mode distance, so its logarithm is smooth);
while it is active the step follows the objective gradient projected on the
constraint's tangent plus a Newton correction back to c = 0, with a
backtracking line search on log(V_pi L) + 10 max(0, c) and steps of at most
0.1 um. Every iterate is meshed anew.
2-D finite elements on the CPU.

Usage: ``python benchmarks/electro_optic/optimise_modulator.py``
(writes ``results/optimise_modulator.json``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import lightsim.electro_optic as eo

HERE = Path(__file__).resolve().parent
LAM = 1.55e-6
RIB_HEIGHT = 0.3e-6
LOSS_MAX = 10.0  # dB/m = 0.1 dB/cm
UM = 1e-6

BASE = dict(
    crystal="LiNbO3", cut="x-cut", sidewall=70.0, box_thickness=2e-6, substrate=2e-6, cladding=0.0,
    ground_width=8e-6, metal_thickness=0.5e-6, metal="Au", air=4e-6, two_arms=False,
    rib_size=30e-9, metal_size=100e-9, max_size=1.5e-6,
)

cache = {}
history = []


def evaluate(p):
    key = tuple(np.round(p, 9))
    if key in cache:
        return cache[key]
    gap, width, slab = (float(v) * UM for v in p)
    dev = dict(BASE, gap=gap, width_top=width, slab=slab, film=slab + RIB_HEIGHT)
    t0 = time.time()
    # the optical window reaches 1 um into both electrodes: their absorption is in the mode
    r = eo.tfln_gradient(dev, LAM, margin=0.5 * gap + 1.0e-6, mode_size=0.1e-6, rib_size=25e-9, metal_size=30e-9)
    f = r["dn_dv"]
    vpil = LAM / (2 * abs(f)) * 100  # V cm
    names = ["gap", "rib_width", "slab"]
    dvpil = np.array([-vpil * r["gradients"][n]["d_dn_dv"] / f for n in names]) * UM  # per um
    dloss = np.array([r["gradients"][n]["d_loss"] for n in names]) * UM
    out = (vpil, dvpil, r["loss_db_per_m"], dloss)
    cache[key] = out
    history.append({"gap_um": p[0], "width_um": p[1], "slab_um": p[2], "VpiL_Vcm": vpil, "loss_db_per_cm": r["loss_db_per_m"] / 100, "seconds": time.time() - t0})
    print(f"  gap {p[0]:.3f} um, width {p[1]:.3f} um, slab {p[2]:.3f} um: VpiL {vpil:.4f} V cm, metal loss {r['loss_db_per_m'] / 100:.4f} dB/cm", flush=True)
    return out


BOUNDS = np.array([(1.5, 8.0), (0.6, 2.0), (0.1, 0.45)])


def pieces(p):
    vpil, dvpil, loss, dloss = evaluate(p)
    loss = max(loss, 1e-9)
    return np.log(vpil), dvpil / vpil, np.log(loss / LOSS_MAX), dloss / loss


def merit(p):
    f, _, c, _ = pieces(p)
    return f + 10.0 * max(0.0, c)


def main():
    x0 = np.array([4.0, 1.0, 0.3])
    x = x0.copy()
    steps = []
    for it in range(20):
        f, g, c, n = pieces(x)
        if c > -0.05:
            nn = n @ n
            d = -(g - (g @ n) / nn * n) - max(c, 0.0) / nn * n
        else:
            d = -g
        d *= min(1.0, 0.1 / max(np.abs(d).max(), 1e-12))
        m0, t = merit(x), 1.0
        while True:
            xn = np.clip(x + t * d, BOUNDS[:, 0], BOUNDS[:, 1])
            if merit(xn) < m0 - 1e-5 or t < 1 / 64:
                break
            t *= 0.5
        steps.append({"iteration": it, "merit": merit(xn), "step": t, "active": bool(c > -0.05)})
        if merit(xn) >= m0 - 1e-5:
            break
        x = xn
    v0 = evaluate(x0)
    vf = evaluate(x)
    out = {
        "problem": "minimise V_pi L (one arm, V cm) of an x-cut thin-film LiNbO3 rib over the electrode gap, rib top width and slab thickness (rib height 300 nm) with the gold electrodes' optical absorption <= 0.1 dB/cm",
        "method": "gradient projection on c = log(loss/loss_max) <= 0 with a Newton correction, backtracking on log(VpiL) + 10 max(0, c); adjoint gradients",
        "device": BASE,
        "start": {"gap_um": x0[0], "width_um": x0[1], "slab_um": x0[2], "VpiL_Vcm": v0[0], "loss_db_per_cm": v0[2] / 100},
        "optimum": {"gap_um": x[0], "width_um": x[1], "slab_um": x[2], "VpiL_Vcm": vf[0], "loss_db_per_cm": vf[2] / 100},
        "iterations": steps,
        "evaluations": history,
        "device_used": "CPU (2-D finite elements)",
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "optimise_modulator.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("start", "optimum")}, indent=1))
    print("## done", flush=True)


if __name__ == "__main__":
    main()
