"""Generality check of the speed work: every changed kernel on inputs the
speed benchmark does not contain, timed in two builds (before and after).

    python benchmarks/quantum/generality.py --out new.json          # in each environment
    python benchmarks/quantum/generality.py --compare old.json new.json

The cases cover other matrix structures (real, low rank, banded, sparse,
pure and mixed Gaussian states), repeated-row patterns, displacements,
cutoffs, mode counts and lossy transfer matrices. `--compare` prints the
time ratio (new / old) and the relative difference of the results for every
case, and the worst cases first: a case that got slower is a regression.
Only functions that both builds have are called.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet  # noqa: E402


def timed(f):
    """`timed_once` on a quiet host (benchmarks/quantum/quiet.py): waits before, re-times
    when another job was running after."""
    for _ in range(4):
        quiet.wait_quiet()
        r = timed_once(f)
        time.sleep(0.05)
        if quiet.quiet_now():
            break
    return r


def timed_once(f):
    t0 = time.perf_counter()
    out = f()
    first = time.perf_counter() - t0
    if first < 0.1:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 0.1:
            f()
    n = 21 if first < 0.01 else (7 if first < 1.0 else 3)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out


def haar(n, rng):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def cases():
    import lightsim.quantum as lq
    from lightsim.quantum import diff as D

    rng = np.random.default_rng(2027)
    out = []

    def add(name, f):
        out.append((name, f))

    # hafnians and loop hafnians: structures x sizes
    def sym(kind, d):
        if kind == "real":
            x = rng.normal(size=(d, d))
            return (x + x.T) + 0j
        if kind == "rank3":
            x = rng.normal(size=(d, 3)) + 1j * rng.normal(size=(d, 3))
            return x @ x.T
        if kind == "banded":
            a = np.zeros((d, d), complex)
            for k in range(4):
                v = rng.normal(size=d - k) + 1j * rng.normal(size=d - k)
                a += np.diag(v, k) + (np.diag(v, -k) if k else 0)
            return a
        if kind == "sparse":
            x = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * (rng.random((d, d)) < 0.25)
            return x + x.T
        if kind == "gbs":
            u = haar(d, rng)
            return u @ np.diag(np.tanh(np.linspace(0.2, 1.0, d))) @ u.T
        x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        return x + x.T

    for kind in ("real", "rank3", "banded", "sparse", "gbs", "random"):
        for d in (10, 14, 18, 22, 26, 30, 34):
            s = sym(kind, d)
            add(f"hafnian {kind} {d}x{d}", lambda s=s: lq.hafnian(s))
            add(f"loop hafnian {kind} {d}x{d}", lambda s=s: lq.hafnian(s, loop=True))
        for d in (9, 15, 21):  # odd sizes (loop hafnian pads)
            s = sym(kind, d)
            add(f"loop hafnian {kind} {d}x{d} (odd)", lambda s=s: lq.hafnian(s, loop=True))

    # torontonians: lossy GBS states of several losses and sizes, and a non-Hermitian matrix
    def gbs_o(m, eta, squeeze):
        u = haar(m, rng)
        r = np.full(m, squeeze)
        cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
        x = np.block([[u.real, -u.imag], [u.imag, u.real]])
        cov = eta * (x @ cov @ x.T) + (1 - eta) * np.eye(2 * m)
        rm = np.block([[np.eye(m), 1j * np.eye(m)], [np.eye(m), -1j * np.eye(m)]]) / 2
        sig = rm.conj() @ cov @ rm.T + 0.5 * np.eye(2 * m)
        o = np.eye(2 * m) - np.linalg.inv(sig)
        p = np.array([j for i in range(m) for j in (i, i + m)])
        return o[np.ix_(p, p)]

    for m in (5, 7, 9, 11, 13, 15, 17, 19):
        for eta, sq in ((0.5, 0.4), (0.95, 0.9)):
            o = gbs_o(m, eta, sq)
            add(f"torontonian GBS {m} modes, eta {eta}, r {sq}", lambda o=o: lq.torontonian(o))
    for m in (6, 10, 14):
        o = (rng.normal(size=(2 * m, 2 * m)) + 1j * rng.normal(size=(2 * m, 2 * m))) * 0.12
        add(f"torontonian non-Hermitian {m} modes", lambda o=o: lq.torontonian(o))

    # repeated-row permanents: patterns
    for k, rows_, cols_ in (
        (6, [4, 4, 4, 4, 4, 4], [4, 4, 4, 4, 4, 4]),
        (10, [1, 2, 3, 4, 1, 2, 3, 4, 2, 2], [2] * 12),
        (12, [2] * 12, [1] * 24),
        (16, [1] * 16, [1] * 16),
        (8, [8, 0, 8, 0, 8, 0, 8, 0], [4] * 8),
        (5, [6, 6, 6, 6, 6], [5, 5, 5, 5, 5, 5]),
    ):
        m = rng.normal(size=(k, len(cols_))) + 1j * rng.normal(size=(k, len(cols_)))
        add(f"permanent repeated {k}x{len(cols_)} rows {rows_}", lambda m=m, r=rows_, c=cols_: lq.permanent_repeated(m, r, c))

    # photon-number probabilities: pure and mixed, displaced, multi-photon patterns
    for m, pat, eta, disp in ((6, [2, 0, 1, 3, 0, 2], 1.0, 0.1), (10, [1] * 10, 1.0, 0.0), (10, [1] * 10, 0.9, 0.05),
                              (8, [2, 2, 2, 2, 0, 0, 0, 0], 1.0, 0.2), (8, [1, 1, 1, 1, 1, 1, 1, 1], 0.8, 0.1),
                              (14, [1] * 14, 1.0, 0.05), (12, [1] * 12, 0.95, 0.0)):
        u = haar(m, rng)
        r = np.linspace(0.3, 0.6, m)
        cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
        x = np.block([[u.real, -u.imag], [u.imag, u.real]])
        cov = eta * (x @ cov @ x.T) + (1 - eta) * np.eye(2 * m)
        mu = np.zeros(2 * m)
        mu[:m] += disp
        add(f"PNR probability {m} modes {pat} eta {eta} displacement {disp}",
            lambda cov=cov, mu=mu, p=pat: lq.gaussian_pnr_probability(cov, mu, p))

    # Fock representation: modes x cutoffs, pure and lossy
    for m, cut, eta in ((1, 80, 0.8), (2, 20, 1.0), (2, 24, 0.85), (3, 10, 0.9), (4, 7, 0.9), (5, 4, 1.0), (3, 14, 1.0)):
        u = haar(m, rng)
        r = np.linspace(0.2, 0.5, m)
        cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
        x = np.block([[u.real, -u.imag], [u.imag, u.real]])
        cov = eta * (x @ cov @ x.T) + (1 - eta) * np.eye(2 * m)
        mu = np.full(2 * m, 0.15)

        def fock(cov=cov, mu=mu, m=m, cut=cut, eta=eta):
            t = D.Tape()
            st = t.state(cov, mu)
            return (st.fock_dm([cut] * m) if eta < 1 else st.fock_ket([cut] * m)).value.ravel()[:50].sum()

        add(f"Fock {'dm' if eta < 1 else 'ket'} {m} modes cutoff {cut}", fock)

    # full distributions: bunched inputs, lossy matrices, other mode counts
    for n, modes, bunched, loss in ((4, 12, False, 0.0), (6, 10, True, 0.0), (5, 14, False, 0.2), (7, 9, False, 0.0), (3, 20, False, 0.0)):
        u = haar(modes, rng) * np.sqrt(1 - loss)
        inp = ([2] * (n // 2) + [n % 2]) if bunched else [1] * n
        inp = inp + [0] * (modes - len(inp))

        def dist(u=u, inp=inp):
            occ, p = lq.fock_distribution(u, inp)
            return float(np.sum(p))

        add(f"distribution {n} photons {modes} modes {'bunched' if bunched else ''} loss {loss}", dist)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        old = {r["case"]: r for r in json.load(open(a.compare[0]))["rows"]}
        new = {r["case"]: r for r in json.load(open(a.compare[1]))["rows"]}
        rows = []
        for k, n in new.items():
            o = old.get(k)
            if o is None:
                continue
            ratio = n["median_s"] / o["median_s"]
            vo, vn = complex(*o["value"]), complex(*n["value"])
            diff = abs(vn - vo) / max(abs(vo), 1e-300)
            rows.append((ratio, k, o["median_s"], n["median_s"], diff))
        rows.sort(reverse=True)
        print(f"{'new/old':>8}  {'old':>10}  {'new':>10}  {'rel diff':>9}  case")
        for ratio, k, to, tn, diff in rows:
            print(f"{ratio:8.3f}  {to * 1e3:8.3f}ms  {tn * 1e3:8.3f}ms  {diff:9.1e}  {k}")
        slower = [r for r in rows if r[0] > 1.0]
        print(f"\n{len(rows)} cases; {len(slower)} slower than before; worst {rows[0][0]:.2f}x ({rows[0][1]}); "
              f"best {rows[-1][0]:.3f}x; largest result difference {max(r[4] for r in rows):.1e}")
        return
    import lightsim.quantum as lq

    rows = []
    for name, f in cases():
        med, val = timed(f)
        v = complex(val)
        rows.append({"case": name, "median_s": med, "value": [v.real, v.imag]})
        print(f"{med * 1e3:10.3f} ms  {name}", flush=True)
    info = {"quiet": quiet.settings(), "version": lq.__version__, "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
            "load": os.getloadavg()[0] if hasattr(os, "getloadavg") else None}
    with open(a.out, "w") as fh:
        json.dump({"info": info, "rows": rows}, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
