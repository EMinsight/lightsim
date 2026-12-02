#!/usr/bin/env python3
"""Fabrication yield of an open-PDK cell: the SiEPIC EBeam Y-branch
(ubcpdk's ebeam_y_1550) in 3-D, under width, thickness and sidewall-angle
spreads and line-edge roughness, through lightsim.variability's S-parameter
Monte Carlo on one GPU.

The kit publishes no process tolerances; the spreads below are assumptions
of this example (stated in the output), not the foundry's numbers.

    python benchmarks/variability/ybranch_yield.py --device cuda:0 --n 64 --out ybranch.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings

import numpy as np

import lightsim
import lightsim.pdk as lp
import lightsim.variability as lv

ASSUMED = {"width_um": 0.010, "thickness_um": 0.003, "sidewall_deg": 1.0, "ler_rms_nm": 2.0, "ler_lc_nm": 50.0}
WAVELENGTHS = np.array([1.50e-6, 1.55e-6, 1.60e-6])


def metric(sp):
    i = 1  # 1550 nm
    t2 = float(abs(sp["o2", "o1"][i]) ** 2)
    t3 = float(abs(sp["o3", "o1"][i]) ** 2)
    t = abs(sp["o2", "o1"]) ** 2 + abs(sp["o3", "o1"]) ** 2
    return {"T2": t2, "T3": t3, "excess_loss_db": -10 * math.log10(t2 + t3), "imbalance_db": 10 * math.log10(t2 / t3), "worst_band_loss_db": float(-10 * np.log10(t.min()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=float, default=20.0, help="mesh steps per wavelength")
    ap.add_argument("--spec-loss", type=float, default=0.5, help="excess loss limit at 1550 nm (dB)")
    ap.add_argument("--spec-imbalance", type=float, default=0.1, help="|imbalance| limit at 1550 nm (dB)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pdk = lp.load("ubcpdk")
        layout, ports = pdk.cell("ebeam_y_1550")
    tech = pdk.for_simulation(layout)
    variations = [
        lv.Variation("width", "core", ASSUMED["width_um"]),
        lv.Variation("thickness", "core", ASSUMED["thickness_um"]),
        lv.Variation("sidewall_angle", "core", ASSUMED["sidewall_deg"]),
    ]
    fab = lv.Fabrication(tech, variations, [lv.LineEdgeRoughness(ASSUMED["ler_rms_nm"] * 1e-9, ASSUMED["ler_lc_nm"] * 1e-9, levels=("core",))])
    ev = lv.SParameterEvaluator(fab, layout, ports, metric, device=a.device, workers=a.workers, sources=["o1"], is_3d=True, steps_per_wavelength=a.steps, wavelengths=WAVELENGTHS)
    spec = lambda m: m["excess_loss_db"] < a.spec_loss and abs(m["imbalance_db"]) < a.spec_imbalance  # noqa: E731
    mc = lv.MonteCarlo(fab, "sobol", seed=2026)
    # the nominal device first (no spreads, no roughness), then the Monte Carlo
    t0 = time.perf_counter()
    nominal = lv.SParameterEvaluator(lv.Fabrication(tech), layout, ports, metric, device=a.device, sources=["o1"], is_3d=True, steps_per_wavelength=a.steps, wavelengths=WAVELENGTHS)([lv.Sample(0, {}, 0)])[0]
    t_nom = time.perf_counter() - t0
    print("nominal", {k: round(v, 4) for k, v in nominal.items()}, f"({t_nom:.1f} s)", flush=True)

    def progress(r):
        st = r.summary("excess_loss_db")
        lo, hi = r.yield_interval()
        print(f"{len(r.samples):4d} samples  loss {st['mean']:.3f} +- {st['std']:.3f} dB  yield {r.yield_:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)

    t1 = time.perf_counter()
    res = mc.run(ev, n=a.n, batch=a.batch, spec=spec, checkpoint=a.checkpoint, progress=progress)
    wall = time.perf_counter() - t1
    rec = {
        "lightsim": lightsim.__version__,
        "device": a.device,
        "workers": a.workers,
        "cell": "ubcpdk ebeam_y_1550",
        "assumed_spreads": ASSUMED,
        "spec": {"excess_loss_db_max": a.spec_loss, "imbalance_db_abs_max": a.spec_imbalance},
        "nominal": nominal,
        "nominal_seconds": t_nom,
        "n": len(res.samples),
        "wall_seconds": wall,
        "seconds_per_sample": wall / max(1, len(res.samples)),
        "timing": ev.timing,
        "yield": res.yield_,
        "yield_interval": res.yield_interval(),
        "summary": {k: res.summary(k) for k in ("excess_loss_db", "imbalance_db", "worst_band_loss_db", "T2", "T3")},
        "sensitivities": {k: res.sensitivities(k) for k in ("excess_loss_db", "imbalance_db")},
        "sobol_indices": {k: res.sensitivities(k, "sobol") for k in ("excess_loss_db", "imbalance_db")},
    }
    print(json.dumps({k: rec[k] for k in ("n", "wall_seconds", "seconds_per_sample", "timing", "yield", "yield_interval")}, indent=1))
    print(json.dumps(rec["summary"], indent=1))
    print(json.dumps(rec["sensitivities"], indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
