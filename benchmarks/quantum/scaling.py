"""Strong and weak scaling of lightsim.quantum's threaded CPU kernels.

    python benchmarks/quantum/scaling.py --out benchmarks/quantum/results/scaling_<host>.json \\
        --cores 5-9,15-19,0-4,10-14 [--threads 1,2,4,8,16,20] [--quick]

Every point runs in its own process, pinned (taskset) to the first `t` cores
of the `--cores` list with `RAYON_NUM_THREADS=t`. The BLAS and OpenMP pools
are set to one thread (the kernels use neither; this rules out
oversubscription).

Each point waits until no other job is running (benchmarks/quantum/quiet.py) and is
re-timed if one started meanwhile; the readings are in the result file.

* Strong scaling: one problem per kernel, time against threads; speed-up
  `T(1) / T(t)` and parallel efficiency `T(1) / (t T(t))`.
* Weak scaling: the problem grows with the threads so that the work per
  thread stays about constant (one more pair, mode or photon per doubling of
  the threads, the kernels being exponential in that size); efficiency
  `T(1, n0) / T(t, n(t))`, corrected for the exact work ratio where known.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet  # noqa: E402

KERNELS = {
    # name: (strong size, weak base size, weak step per doubling, work(size) up to a constant)
    "permanent": (26, 18, 1, lambda n: n * 2.0 ** (n - 1)),
    "hafnian": (32, 24, 2, lambda d: (d / 2) ** 2 * 2.0 ** (d / 2)),
    "loop_hafnian": (32, 24, 2, lambda d: (d / 2) ** 2 * 2.0 ** (d / 2)),
    "torontonian": (18, 12, 1, lambda m: m * 2.0 ** m),
    "permanent_repeated": (32, None, None, None),
    "distribution": (8, None, None, None),
    "threshold_distribution": (16, 10, 1, lambda m: m * 2.0 ** m),
}
QUICK = {"permanent": 22, "hafnian": 26, "loop_hafnian": 26, "torontonian": 14, "permanent_repeated": 24, "distribution": 6, "threshold_distribution": 12}


def parse_cores(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def problem(kernel, size, seed=7):
    """Build the inputs and the call for one kernel at one size."""
    import numpy as np

    import lightsim.quantum as lq

    rng = np.random.default_rng(seed)

    def haar(n):
        z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
        q, r = np.linalg.qr(z)
        return q * (np.diag(r) / abs(np.diag(r)))

    if kernel == "permanent":
        m = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        return lambda: lq.permanent(m)
    if kernel in ("hafnian", "loop_hafnian"):
        x = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        s = x + x.T
        loop = kernel == "loop_hafnian"
        return lambda: lq.hafnian(s, loop=loop)
    if kernel == "torontonian":
        x = rng.normal(size=(2 * size, 2 * size)) + 1j * rng.normal(size=(2 * size, 2 * size))
        h = x @ x.conj().T
        o = 0.7 * h / np.linalg.norm(h)
        return lambda: lq.torontonian(o)
    if kernel == "permanent_repeated":
        k = 8
        m = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
        rpt = [size // k + (1 if i < size % k else 0) for i in range(k)]
        return lambda: lq.permanent_repeated(m, rpt, rpt)
    if kernel == "distribution":
        u = haar(2 * size)
        inp = [1] * size + [0] * size
        return lambda: lq.fock_distribution(u, inp)
    if kernel == "threshold_distribution":
        u = haar(size)
        r = np.linspace(0.3, 0.7, size)
        cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
        x = np.block([[u.real, -u.imag], [u.imag, u.real]])
        cov = x @ cov @ x.T
        mu = np.zeros(2 * size)
        return lambda: lq.gaussian_threshold_distribution(cov, mu)
    raise ValueError(kernel)


def worker(kernel, size, budget):
    """Time one point in this process: warm-up, then the median of repeats."""
    f = problem(kernel, size)
    t0 = time.perf_counter()
    f()
    first = time.perf_counter() - t0
    if first < 0.1:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 0.1:
            f()
    n = 21 if first < 0.01 else (7 if first < 1.0 else max(3, min(7, int(budget / max(first, 1e-9)))))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    print(json.dumps({"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "calls": n, "first_s": first}))


def load1():
    return os.getloadavg()[0] if hasattr(os, "getloadavg") else None


def point(kernel, size, threads, cores, budget, max_load):
    """One point in its own pinned process, on a quiet host (re-timed when
    another job was running after it)."""
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    cmd = ["taskset", "-c", ",".join(map(str, cores[:threads])), sys.executable, __file__, "--worker", kernel, str(size), "--budget", str(budget)]
    if platform.system() != "Linux":
        cmd = cmd[3:]
    for attempt in range(4):
        waited = quiet.wait_quiet()
        before = quiet.snapshot()
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        ok = quiet.quiet_now()
        if ok:
            break
    row = json.loads(out)
    row.update({"kernel": kernel, "size": size, "threads": threads, "cores": cores[:threads], "quiet_before": before,
                "quiet_after": quiet.snapshot(), "waited_s": round(waited, 1), "attempts": attempt + 1, "quiet_ok": ok})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--cores", default=None, help="core order, fastest first (default: all)")
    ap.add_argument("--threads", default=None, help="thread counts (default 1,2,4,8,16,...,all)")
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--max-load", type=float, default=None, help="unused (the quiet checks of benchmarks/quantum/quiet.py apply)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker[0], int(a.worker[1]), a.budget)
        return
    cores = parse_cores(a.cores) if a.cores else list(range(os.cpu_count()))
    if a.threads:
        threads = [int(t) for t in a.threads.split(",")]
    else:
        threads = [t for t in (1, 2, 4, 8, 16, 32, 64) if t < len(cores)] + [len(cores)]
    rows = []

    def save():
        info = {"machine": platform.machine(), "cores": cores, "threads": threads, "pools": "RAYON_NUM_THREADS=t; OpenMP, BLAS, numba: 1", "quiet": quiet.settings()}
        with open(a.out, "w") as fh:
            json.dump({"info": info, "rows": rows}, fh, indent=1)

    for k in a.kernels.split(","):
        strong, base, step, _ = KERNELS[k]
        size = QUICK[k] if a.quick else strong
        for t in threads:
            r = point(k, size, t, cores, a.budget, a.max_load)
            r["mode"] = "strong"
            rows.append(r)
            print(json.dumps(r), flush=True)
            save()
        if base is None:
            continue
        for t in threads:
            sz = (base - (2 if a.quick else 0)) + step * int(round(math.log2(t)))
            r = point(k, sz, t, cores, a.budget, a.max_load)
            r["mode"] = "weak"
            rows.append(r)
            print(json.dumps(r), flush=True)
            save()
    save()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
