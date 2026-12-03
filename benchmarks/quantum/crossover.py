"""Where each hafnian and torontonian algorithm is fastest, over a spread of
inputs (the measurements behind the size thresholds of `hafnian::Auto`).

    RAYON_NUM_THREADS=<t> taskset -c <cores> python benchmarks/quantum/crossover.py \\
        --out benchmarks/quantum/results/crossover_<machine>_t<t>.json [--max-dim 28]
    ... --gap-us 50 --out benchmarks/quantum/results/crossover_<machine>_gap50_t<t>.json
    python benchmarks/quantum/crossover.py --summary benchmarks/quantum/results/crossover_<machine>_t*.json

For every matrix structure and size, each algorithm is timed (warm-up, then
the median of repeats) and its value recorded; the values are compared with
the exact sum over matchings where that is affordable, so the table also
shows each algorithm's accuracy. Run with 1, 2, 4, 8 and all threads, and
with `--gap-us 50`: serial work between calls lets idle worker threads go to
sleep, as in a program that does anything between kernel calls, and the
threaded evaluations then pay for waking them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet  # noqa: E402

import lightsim.quantum as lq


GAP_S = 0.0


def gap():
    """Serial work on the calling thread before a timed call (`--gap-us`), as
    a program does between kernel calls: idle worker threads go to sleep
    meanwhile, so the call pays for waking them."""
    if GAP_S > 0:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < GAP_S:
            pass


def timed(f, budget=5.0):
    """`timed_once` on a quiet host (benchmarks/quantum/quiet.py): waits before, re-times
    when another job was running after."""
    for _ in range(4):
        quiet.wait_quiet()
        r = timed_once(f, budget)
        time.sleep(0.05)
        if quiet.quiet_now():
            break
    return r


def timed_once(f, budget=5.0):
    t0 = time.perf_counter()
    out = f()
    first = time.perf_counter() - t0
    if first > budget:
        return first, first, out
    if first < 0.1:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 0.1:
            f()
    n = 21 if first < 0.01 else (7 if first < 0.5 else 3)
    ts = []
    for _ in range(n):
        gap()
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts), out


def haar(n, rng):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def symmetric(kind, d, rng):
    """A d x d complex symmetric matrix of the given structure."""
    if kind == "random":
        x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        return (x + x.T) / 2
    if kind == "real":
        x = rng.normal(size=(d, d))
        return (x + x.T) / 2 + 0j
    if kind == "rank2":
        x = rng.normal(size=(d, 2)) + 1j * rng.normal(size=(d, 2))
        return x @ x.T
    if kind == "banded":
        a = np.zeros((d, d), complex)
        for k in range(3):
            v = rng.normal(size=d - k) + 1j * rng.normal(size=d - k)
            a += np.diag(v, k) + (np.diag(v, -k) if k else 0)
        return a
    if kind == "sparse":
        x = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * (rng.random((d, d)) < 0.3)
        return x + x.T
    if kind == "gbs_pure":
        # B = U diag(tanh r) U^T: the photon-number matrix of a pure GBS state
        u = haar(d, rng)
        return u @ np.diag(np.tanh(np.linspace(0.3, 0.9, d))) @ u.T
    if kind == "repeated":
        # rows repeated in pairs, as for two photons per mode
        x = rng.normal(size=(d // 2, d // 2)) + 1j * rng.normal(size=(d // 2, d // 2))
        b = (x + x.T) / 2
        idx = np.repeat(np.arange(d // 2), 2)
        return b[np.ix_(idx, idx)]
    raise ValueError(kind)


def summary(paths):
    """For every kernel and size, per result file (thread count): the method
    fastest for every structure, or the spread of winners, and how `auto`
    compares with the fastest (worst over the structures)."""
    from collections import defaultdict

    runs = []
    for p in paths:
        d = json.load(open(p))
        runs.append((int(d["info"].get("rayon_threads") or 0), d["rows"]))
    runs.sort(key=lambda r: r[0])
    for kernel in ("hafnian", "loop_hafnian"):
        print(f"\n{kernel}: fastest method per size and thread count (`auto` time / fastest, worst structure)")
        print("dim  " + "  ".join(f"{'t' + str(t):>18}" for t, _ in runs))
        dims = sorted({r["dim"] for _, rows in runs for r in rows if r["kernel"] == kernel})
        for dim in dims:
            cells = []
            for _, rows in runs:
                by = defaultdict(dict)
                for r in rows:
                    if r["kernel"] == kernel and r["dim"] == dim:
                        by[r["kind"]][r["method"]] = r["median_s"]
                if not by:
                    cells.append(f"{'':>18}")
                    continue
                winners, auto = set(), 1.0
                for v in by.values():
                    meths = {m: t for m, t in v.items() if m != "auto"}
                    best = min(meths, key=meths.get)
                    winners.add(best)
                    if "auto" in v:
                        auto = max(auto, v["auto"] / meths[best])
                cells.append(f"{'/'.join(sorted(winners)):>12} {auto:5.2f}")
            print(f"{dim:<4} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", nargs="+", help="print the crossover table of result files and exit")
    ap.add_argument("--out")
    ap.add_argument("--min-dim", type=int, default=8)
    ap.add_argument("--max-dim", type=int, default=28)
    ap.add_argument("--matchings-max", type=int, default=24)
    ap.add_argument("--traces-max", type=int, default=26)
    ap.add_argument("--kinds", default="random,real,rank2,banded,sparse,gbs_pure,repeated")
    ap.add_argument("--no-torontonian", action="store_true")
    ap.add_argument("--gap-us", type=float, default=0.0,
                    help="serial work (busy wait) before every timed call, in microseconds (default 0: calls back to back)")
    a = ap.parse_args()
    global GAP_S
    GAP_S = a.gap_us * 1e-6
    if a.summary:
        summary(a.summary)
        return
    rng = np.random.default_rng(11)
    rows = []
    for kind in a.kinds.split(","):
        for d in range(8, a.max_dim + 1, 2):
            s = symmetric(kind, d, rng)  # drawn for every size, so the inputs do not depend on --min-dim
            if d < a.min_dim:
                continue
            for loop in (False, True):
                ref = None
                res = {}
                for method in ("matchings", "traces", "schur"):
                    if method == "matchings" and d > a.matchings_max:
                        continue
                    if method == "traces" and d > a.traces_max:
                        continue
                    med, mn, val = timed(lambda: lq.hafnian(s, loop=loop, method=method))
                    res[method] = (med, mn, complex(val))
                    if method == "matchings":
                        ref = complex(val)
                auto_med, _, auto_val = timed(lambda: lq.hafnian(s, loop=loop))
                for method, (med, mn, val) in res.items():
                    err = abs(val - ref) / max(abs(ref), 1e-300) if ref is not None else None
                    rows.append({"kernel": "loop_hafnian" if loop else "hafnian", "kind": kind, "dim": d, "method": method,
                                 "median_s": med, "min_s": mn, "rel_err_vs_matchings": err})
                rows.append({"kernel": "loop_hafnian" if loop else "hafnian", "kind": kind, "dim": d, "method": "auto",
                             "median_s": auto_med, "rel_err_vs_matchings": abs(complex(auto_val) - ref) / max(abs(ref), 1e-300) if ref is not None else None})
                print(kind, d, loop, {m: round(v[0] * 1e3, 4) for m, v in res.items()}, "auto", round(auto_med * 1e3, 4), flush=True)
    # torontonian: recursive vs one determinant per subset
    for kind in () if a.no_torontonian else ("hermitian", "gbs_lossy", "general"):
        for m in range(4, 19, 2):
            dim = 2 * m
            if kind == "hermitian":
                x = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
                h = x @ x.conj().T
                o = 0.7 * h / np.linalg.norm(h)
            elif kind == "gbs_lossy":
                u = haar(m, rng)
                r = np.linspace(0.3, 0.7, m)
                cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
                x = np.block([[u.real, -u.imag], [u.imag, u.real]])
                cov = 0.9 * (x @ cov @ x.T) + 0.1 * np.eye(2 * m)
                rm = np.block([[np.eye(m), 1j * np.eye(m)], [np.eye(m), -1j * np.eye(m)]]) / 2
                sig = rm.conj() @ cov @ rm.T + 0.5 * np.eye(2 * m)
                o = np.eye(2 * m) - np.linalg.inv(sig)
                p = np.array([j for i in range(m) for j in (i, i + m)])
                o = o[np.ix_(p, p)]
            else:
                o = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) * 0.15
            res = {}
            for method in ("recursive", "direct"):
                if method == "direct" and m > 14:
                    continue
                med, mn, val = timed(lambda: lq.torontonian(o, method=method))
                res[method] = (med, mn, complex(val))
            d = abs(res["recursive"][2] - res["direct"][2]) / max(abs(res["direct"][2]), 1e-300) if "direct" in res else None
            for method, (med, mn, val) in res.items():
                rows.append({"kernel": "torontonian", "kind": kind, "modes": m, "method": method, "median_s": med, "min_s": mn,
                             "rel_diff_recursive_direct": d})
            print("torontonian", kind, m, {k: round(v[0] * 1e3, 4) for k, v in res.items()}, flush=True)
    info = {"quiet": quiet.settings(), "gap_us": a.gap_us, "machine": platform.machine(), "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
            "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "load": os.getloadavg()[0] if hasattr(os, "getloadavg") else None, "version": lq.__version__}
    with open(a.out, "w") as fh:
        json.dump({"info": info, "rows": rows}, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
