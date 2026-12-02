"""Tables of accuracy per cell from ``results/accuracy_*.jsonl``.

    python3 benchmarks/mesh/summarize.py [results/accuracy_DEVICE.jsonl ...]

Reference: the exact index for ``slab_mode``; for the other devices the
Richardson extrapolation (second order in the cell size, the cell size going
as steps per wavelength to the power -1) of the two ``reference`` runs.
Error: largest relative deviation over the outputs, each against the larger
of its reference value and 1e-3 of the largest reference value. Adaptive
passes marked "(check)" are the uniformly refined passes that confirm
convergence; the last line per adaptive kind says whether the final estimate
bracketed the true error.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def err(o, ref):
    scale = max(abs(r) for r in ref)
    return max(abs(a - b) / max(abs(b), 1e-3 * scale) for a, b in zip(o, ref))


def reference(dev, rows):
    if dev.startswith("slab_mode"):
        import devices

        return [devices.slab_exact()]
    if dev.startswith("copper_cylinder"):
        import devices

        return [devices.cylinder_reference()]
    refs = sorted((r for r in rows if r["kind"] == "reference"), key=lambda r: r["setting"])
    if len(refs) < 2:
        return None
    (s1, q1), (s2, q2) = (refs[-2]["setting"], refs[-2]["outputs"]), (refs[-1]["setting"], refs[-1]["outputs"])
    f = (s2 / s1) ** 2 - 1
    return [b + (b - a) / f for a, b in zip(q1, q2)]


def cells_for(points, target):
    """Cells needed to reach `target` error, interpolated in log-log between
    the first two settings that bracket it (None if never reached)."""
    pts = sorted(points)
    for (c0, e0), (c1, e1) in zip(pts, pts[1:]):
        if e1 <= target < e0 and e0 > 0 and e1 > 0:
            t = (math.log(target) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0)))
    if pts and pts[0][1] <= target:
        return pts[0][0]
    return None


def main(paths):
    for p in paths:
        rows = [json.loads(line) for line in open(p)]
        if not rows:
            continue
        dev = rows[0]["device"]
        ref = reference(dev, rows)
        print(f"\n## {dev}\n")
        if ref is None:
            print("(no reference yet)")
            continue
        print("reference:", ", ".join(f"{v:.8g}" for v in ref))
        kinds = []
        for r in rows:
            if r["kind"] not in kinds and r["kind"] != "reference":
                kinds.append(r["kind"])
        print("\n| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |")
        print("|---|---|---|---|---|---|---|---|")
        best = {}
        for k in kinds:
            for r in (x for x in rows if x["kind"] == k):
                if r.get("outputs") is None:
                    print(f"| {k} | {r['setting']} | {r['cells']} | {r['min_step']:.3e} | {r['dt']:.3e} | {r['seconds']:.2f} | failed: {r.get('failed', '')[:40]} | |")
                    continue
                e = err(r["outputs"], ref)
                est = r.get("error_estimate")
                best.setdefault(k, []).append((r["cells"], e))
                setting = f"{r['setting']} (check)" if r.get("check") else r["setting"]
                print(f"| {k} | {setting} | {r['cells']} | {r['min_step']:.3e} | {r['dt']:.3e} | {r['seconds']:.2f} | {e:.2e} | {'' if est is None else f'{est:.2e}'} |")
        for target in (1e-2, 3e-3, 1e-3, 3e-4):
            line = [f"error {target:g}:"]
            for k in kinds:
                pts = best[k]
                if k.startswith("adaptive"):
                    c = next((c for c, e in sorted(pts) if e <= target), None)
                else:
                    c = cells_for(pts, target)
                line.append(f"{k} {'-' if c is None else f'{c:.0f}'}")
            print("cells for " + " | ".join(line))
        for k in (k for k in kinds if k.startswith("adaptive")):
            rs = [x for x in rows if x["kind"] == k and x.get("error_estimate") is not None]
            ok = sum(1 for x in rs if x["error_estimate"] >= err(x["outputs"], ref))
            print(f"{k}: the estimate bracketed the true error in {ok} of {len(rs)} passes")
            if rs:
                last = rs[-1]
                e = err(last["outputs"], ref)
                print(f"{k}: last pass {last['setting']}{' (check)' if last.get('check') else ''}: {last['cells']} cells, error {e:.2e}, estimate {last['error_estimate']:.2e}"
                      f" ({'brackets' if last['error_estimate'] >= e else 'does not bracket'}); {last.get('stopped', '')}")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(__file__), "results", "accuracy_*.jsonl"))))
