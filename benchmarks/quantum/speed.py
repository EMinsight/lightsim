"""Speed benchmark of lightsim.quantum against the open packages that do the
same computations, on the same machine, with the same inputs and the same
CPU cores.

Run once per environment (each package lives in its own test environment,
with lightsim.quantum installed from a wheel in every one), pinned to the same
cores and with every thread pool set to the same size:

    taskset -c 0-19 env RAYON_NUM_THREADS=20 OMP_NUM_THREADS=20 NUMBA_NUM_THREADS=20 \\
        OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20 python benchmarks/quantum/speed.py --out ref.json

Every row is one tool on one workload at one size: the median of the timed
calls (after an untimed first call, whose time is recorded separately as
`first_s`: JIT compilation, tracing, caches), the fastest and slowest call,
the number of calls, and the largest difference from lightsim.quantum's result
on the same input (`diff`, with `diff_kind`). A tool is dropped from the larger
sizes of a workload once one call takes longer than `--budget` seconds.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

import lightsim.quantum as lq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet  # noqa: E402
from lightsim.quantum import diff as D

ROWS = []
OUT = None


def tool(name):
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


WARMUP_S = 0.1
QUART = [None]  # quartiles of the last timed() call, for record()
META = [{}]  # host quiet readings of the last timed() call, for record()


def timed(f, reps, budget):
    """`timed_once` on a quiet host: waits for other jobs to finish before, and
    re-times (up to three times) when another job was running after."""
    for attempt in range(4):
        waited = quiet.wait_quiet()
        before = quiet.snapshot()
        r = timed_once(f, reps, budget)
        time.sleep(0.05)  # this process's idle worker threads stop spinning
        ok = quiet.quiet_now()
        META[0] = {"quiet_before": before, "quiet_after": quiet.snapshot(), "waited_s": round(waited, 1), "attempts": attempt + 1, "quiet_ok": ok}
        if ok:
            return r
    return r


def timed_once(f, reps, budget):
    """(median, min, max, calls, first_call_s, result).

    After the untimed first call, calls shorter than WARMUP_S are repeated
    (untimed) for WARMUP_S before the timed calls. On hosts with fast and
    efficient cores (the GB10) the operating system moves a thread to a fast
    core only once it has been busy for a while; without the warm-up a short
    call is timed on whichever core the process happened to start on."""
    QUART[0] = None
    t0 = time.perf_counter()
    out = f()
    first = time.perf_counter() - t0
    if first < WARMUP_S:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < WARMUP_S:
            f()
    ts = []
    if first > 4 * budget:
        return first, first, first, 1, first, out
    if first > budget:
        # one more call, so that compilation in the first call is not reported as the time
        t0 = time.perf_counter()
        out = f()
        t1 = time.perf_counter() - t0
        return t1, t1, t1, 1, first, out
    if first < 0.01:
        n = max(reps, 21)  # short calls: more repeats, so that slow core wake-ups do not set the median
    elif first < 1.0:
        n = max(reps, 11)
    else:
        n = max(2, min(reps, int(budget / max(first, 1e-9))))
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    QUART[0] = statistics.quantiles(ts, n=4) if len(ts) >= 4 else [min(ts), statistics.median(ts), max(ts)]
    return statistics.median(ts), min(ts), max(ts), len(ts), first, out


SKIP_LQ = False
# device of the other packages in this environment (their TensorFlow/JAX builds see a GPU or not)
DEV_OTHER = os.environ.get("BENCH_DEVICE", "cpu")
DEV_JAX = DEV_OTHER


def record(workload, size, toolname, device, t, diff=None, diff_kind=None, precision="complex128", note=None):
    if SKIP_LQ and toolname == "lightsim.quantum" and device == "cpu":
        return
    if toolname != "lightsim.quantum":
        device = DEV_JAX if "jax" in toolname else DEV_OTHER
    med, mn, mx, n, first, _ = t
    row = {
        "workload": workload,
        "size": size,
        "tool": toolname,
        "device": device,
        "median_s": med,
        "min_s": mn,
        "max_s": mx,
        "calls": n,
        "first_s": first,
        "q1_s": QUART[0][0] if QUART[0] else None,
        "q3_s": QUART[0][2] if QUART[0] else None,
        **META[0],
        "precision": precision,
    }
    if diff is not None:
        row["diff"] = float(diff)
        row["diff_kind"] = diff_kind
    if note:
        row["note"] = note
    ROWS.append(row)
    print(json.dumps(row), flush=True)
    with open(OUT + ".partial", "w") as f:
        json.dump({"rows": ROWS}, f)


def haar(n, seed):
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def rel(a, b):
    return abs(complex(a) - complex(b)) / max(abs(complex(b)), 1e-300)


class Budget:
    """Drops a tool from the larger sizes of a workload once one call exceeds
    the budget, or once the next call is predicted to (last time times the
    growth seen between the last two sizes, at least 2x) exceed it threefold."""

    def __init__(self, budget):
        self.budget = budget
        self.out = set()
        self.hist = {}

    def ok(self, key):
        if key in self.out:
            return False
        h = self.hist.get(key, [])
        if len(h) >= 1:
            growth = max(2.0, h[-1] / h[-2]) if len(h) >= 2 and h[-2] > 0 else 4.0
            if h[-1] * growth > 3 * self.budget:
                self.out.add(key)
                return False
        return True

    def update(self, key, t):
        self.hist.setdefault(key, []).append(max(t[0], 1e-9))
        if t[4] > self.budget or t[0] > self.budget:
            self.out.add(key)

    def clear(self):
        self.out.clear()
        self.hist.clear()

    def any_other(self, keys):
        return any(self.ok(k) for k in keys)


def gbs_cov(m, seed, eta=1.0):
    u = haar(m, seed)
    r = np.linspace(0.3, 0.7, m)
    cov = np.diag(np.concatenate([np.exp(-2 * r), np.exp(2 * r)]))
    x = np.block([[u.real, -u.imag], [u.imag, u.real]])
    v = x @ cov @ x.T
    if eta < 1:
        v = eta * v + (1 - eta) * np.eye(2 * m)
    return v, np.zeros(2 * m)


def mm_heralded(m, herald, cut, U, r, target, lossy, eta):
    """MrMustard 0.7.3 (TensorFlow): value and gradient of the heralded fidelity."""
    import tensorflow as tf
    from mrmustard import math as mmath

    mmath.change_backend("tensorflow")
    from mrmustard.lab import Attenuator, Interferometer, Sgate, Vacuum

    sg = Sgate(r=list(r), phi=[0.0] * m, r_trainable=True)
    it = Interferometer(num_modes=m, unitary=U / np.sqrt(eta), unitary_trainable=True)
    cutoffs = [cut] + [herald[k] + 1 for k in range(1, m)]
    idx = tuple(herald[k] for k in range(1, m))
    tc = tf.constant(target.conj())
    tt = tf.constant(target)

    def run():
        with tf.GradientTape() as tape:
            st = Vacuum(m) >> sg >> it
            if lossy:
                st = st >> Attenuator([eta] * m)
                rho = st.dm(cutoffs)
                rs = rho[(slice(None),) + idx + (slice(None),) + idx]
                val = tf.math.real(tf.einsum("i,ij,j->", tc, rs, tt) / tf.linalg.trace(rs))
            else:
                k = st.ket(cutoffs)
                ks = k[(slice(None),) + idx]
                val = tf.math.abs(tf.reduce_sum(tc * ks)) ** 2 / tf.math.real(tf.reduce_sum(tf.math.abs(ks) ** 2))
        tape.gradient(val, [sg.r.value, it.unitary.value])
        return float(val)

    return run


def sf_heralded(sf, m, herald, cut, U, r, target):
    """Strawberry Fields TensorFlow backend (complex128): value and gradient
    (w.r.t. the squeezings) of the heralded fidelity of mode 0, pure state."""
    import tensorflow as tf
    from strawberryfields import ops

    c = max([cut] + [herald[k] + 1 for k in range(1, m)])
    prog = sf.Program(m)
    rp = prog.params(*[f"r{i}" for i in range(m)])
    with prog.context as q:
        for i in range(m):
            ops.Sgate(rp[i]) | q[i]
        ops.Interferometer(U) | q
    eng = sf.Engine("tf", backend_options={"cutoff_dim": c, "dtype": tf.complex128})
    rv = tf.Variable(np.array(r, dtype=np.float64))
    idx = tuple(herald[k] for k in range(1, m))
    tgt = tf.constant(target)

    def run():
        if eng.run_progs:
            eng.reset()
        with tf.GradientTape() as tape:
            st = eng.run(prog, args={f"r{i}": rv[i] for i in range(m)}).state
            k = st.ket()
            ks = k[(slice(0, cut),) + idx]
            val = tf.math.abs(tf.reduce_sum(tf.math.conj(tgt) * ks)) ** 2 / tf.math.real(tf.reduce_sum(tf.math.abs(ks) ** 2))
        tape.gradient(val, rv)
        return float(val)

    return run


def pq_heralded(pq, m, herald, cut, U, r, target):
    """Piquasso pure-Fock simulator on TensorFlow: value and gradient (w.r.t.
    the squeezings) of the heralded fidelity of mode 0."""
    import tensorflow as tf

    rv = tf.Variable(np.array(r, dtype=np.float64))
    total = cut + sum(herald.values())
    modes = list(range(1, m))
    counts = [herald[k] for k in modes]
    tgt = tf.constant(target)

    def run():
        with tf.GradientTape() as tape:
            with pq.Program() as prog:
                pq.Q() | pq.Vacuum()
                for i in range(m):
                    pq.Q(i) | pq.Squeezing(r=rv[i])
                pq.Q(*range(m)) | pq.Interferometer(U)
                pq.Q(*modes) | pq.PostSelectPhotons(photon_counts=tuple(counts))
            sim = pq.PureFockSimulator(d=m, config=pq.Config(cutoff=total + 1, dtype=np.float64), connector=pq.TensorflowConnector())
            st = sim.execute(prog).state
            amps = tf.reshape(st.get_tensor_representation(), [-1])[:cut]
            val = tf.math.abs(tf.reduce_sum(tf.math.conj(tgt) * amps)) ** 2 / tf.math.real(tf.reduce_sum(tf.math.abs(amps) ** 2))
        tape.gradient(val, rv)
        return float(val)

    return run


def pq_gaussian(pq, m, seed, shift):
    """The state of gbs_cov(m, seed) (+ a real mean shift) built in Piquasso:
    squeezers r_i, then the interferometer, then a displacement."""
    u = haar(m, seed)
    r = np.linspace(0.3, 0.7, m)
    with pq.Program() as prog:
        pq.Q() | pq.Vacuum()
        for i in range(m):
            pq.Q(i) | pq.Squeezing(r=float(r[i]))
        pq.Q(*range(m)) | pq.Interferometer(u)
        if shift:
            for i in range(m):
                pq.Q(i) | pq.Displacement(r=shift / 2, phi=0.0)
    return pq.GaussianSimulator(d=m, config=pq.Config()).execute(prog).state


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--tools", default="tw,pcvl,pq,mm,sf", help="other packages to time in this environment ('none' for lightsim.quantum alone)")
    ap.add_argument("--gpu", action="store_true", help="also time lightsim.quantum's GPU kernels (permanents, SLOS)")
    ap.add_argument("--pq-fock", action="store_true", help="time Piquasso's pure-Fock simulator on the distributions")
    ap.add_argument("--pq-fock-only", action="store_true", help="skip Piquasso's (CPU) boson-sampling simulator, for GPU runs")
    ap.add_argument("--pq-connector", default="numpy", help="Piquasso connector for the pure-Fock simulator: numpy (CPU) or jax (GPU when jax sees one)")
    ap.add_argument("--mm-tf", action="store_true", help="MrMustard's TensorFlow backend for the Fock workloads (GPU environments)")
    ap.add_argument("--no-lq-time", action="store_true", help="compute lightsim.quantum's results for the checks but do not record its timings (they come from a run without other packages)")
    a = ap.parse_args()
    load_before = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    OUT = a.out
    global SKIP_LQ, DEV_OTHER, DEV_JAX
    if DEV_OTHER == "gpu":
        try:
            import jax as _jax

            DEV_JAX = "gpu" if _jax.default_backend() == "gpu" else "cpu-fallback"
        except Exception:  # noqa: BLE001
            DEV_JAX = "cpu-fallback"
        # label rows GPU only if the packages' TensorFlow actually sees a GPU
        try:
            import tensorflow as _tf

            if not _tf.config.list_physical_devices("GPU"):
                print("BENCH_DEVICE=gpu but TensorFlow sees no GPU: rows are labelled cpu-fallback")
                DEV_OTHER = "cpu-fallback"
        except Exception as e:  # noqa: BLE001
            print("no tensorflow:", e)
    SKIP_LQ = a.no_lq_time
    B = Budget(a.budget)
    R = a.reps
    allowed = set(a.tools.split(","))
    tw, pcvl, pq, mm, sf = (
        tool(n) if k in allowed else None
        for k, n in (("tw", "thewalrus"), ("pcvl", "perceval"), ("pq", "piquasso"), ("mm", "mrmustard"), ("sf", "strawberryfields"))
    )
    threads = int(os.environ.get("RAYON_NUM_THREADS", os.cpu_count()))
    # tools present in this run (for deciding whether lightsim.quantum's reference is still needed)
    active = [k for k, mod in (("tw", tw), ("pcvl", pcvl), ("pq", pq), ("mm", mm), ("sf", sf)) if mod is not None]
    if a.gpu and lq.has_cuda:
        active.append("lqgpu")
    if a.pq_fock and pq is not None:
        active.append("pqfock")
    want = lambda w: not a.only or w in a.only.split(",")  # noqa: E731
    Q = a.quick
    rng = np.random.default_rng(7)

    def run(key, workload, size, name, f=None, check=None, device="cpu", note=None, catch=False, build=None):
        """Time ``f`` (or the callable ``build()`` returns, for tools whose setup
        can fail) as tool ``name`` unless the budget has dropped ``key``;
        ``check(result) -> (diff, diff_kind)`` compares with lightsim.quantum.
        With ``catch``, a failing tool is reported and dropped from the workload."""
        if not B.ok(key):
            return None
        try:
            if build is not None:
                f = build()
            t = timed(f, R, a.budget)
            d, kind = check(t[5]) if check else (None, None)
        except Exception as e:  # noqa: BLE001
            if not catch:
                raise
            print(f"{name} ({workload}):", repr(e))
            B.out.add(key)
            return None
        record(workload, size, name, device, t, d, kind, note=note)
        B.update(key, t)
        return t

    def lq_ref(workload, size, f, note=None):
        """lightsim.quantum's call: always computed (the others are checked
        against it), recorded while within the budget. Returns the timing."""
        t = timed(f, R, a.budget)
        if B.ok("lq"):
            record(workload, size, "lightsim.quantum", "cpu", t, note=note)
            B.update("lq", t)
        return t

    def vs_rel(ref, conv=complex):
        return lambda x: (rel(conv(x), ref), "rel")

    def vs_abs(ref):
        return lambda x: (float(np.max(np.abs(np.real(np.asarray(x)) - ref))), "abs")

    def vs_abs_rel(ref):
        r_ = np.asarray(ref)
        return lambda x: (float(np.max(np.abs(np.asarray(x) - r_) / np.maximum(np.abs(r_), 1e-300))), "rel")

    def sizes(full, quick):
        """The sizes of a workload, stopping once every tool is over its budget."""
        for s in quick if Q else full:
            if not (B.ok("lq") or B.any_other(active)):
                break
            yield s
        B.clear()

    gpu = a.gpu and lq.has_cuda

    # ------------------------------------------------------------- permanents
    if want("permanent"):
        for n in sizes([8, 12, 16, 20, 24, 26, 28, 30, 32], [8, 12, 16, 20]):
            m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            size = {"n": n}
            ref = lq_ref("permanent", size, lambda: lq.permanent(m))[5]
            if gpu:
                run("lqgpu", "permanent", size, "lightsim.quantum", lambda: lq.gpu_permanent(m), vs_rel(ref), device="gpu")
            if tw is not None:
                run("tw", "permanent", size, "The Walrus", lambda: tw.perm(m), vs_rel(ref))
            if pcvl is not None:
                import exqalibur as xq

                run("pcvl", "permanent", size, "Perceval", lambda: xq.permanent_cx(np.ascontiguousarray(m)), vs_rel(ref))
            if pq is not None:
                from piquasso._math.permanent import permanent as pqperm

                ones = np.ones(n, dtype=np.int32)
                run("pq", "permanent", size, "Piquasso", lambda: pqperm(m, ones, ones), vs_rel(ref))

    # ------------------------------------------- permanents with repeated rows
    if want("permanent_repeated"):
        k = 8
        m = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
        for tot in sizes([8, 12, 16, 20, 24, 28, 32], [8, 12, 16]):
            rpt = [tot // k + (1 if i < tot % k else 0) for i in range(k)]
            size = {"matrix": k, "photons": tot}
            ref = lq_ref("permanent_repeated", size, lambda: lq.permanent_repeated(m, rpt, rpt))[5]
            if tw is not None:
                run("tw", "permanent_repeated", size, "The Walrus", lambda: tw.permanent_repeated(m, rpt), vs_rel(ref))
            if pq is not None:
                from piquasso._math.permanent import permanent as pqperm

                rr = np.array(rpt, dtype=np.int32)
                run("pq", "permanent_repeated", size, "Piquasso", lambda: pqperm(m, rr, rr), vs_rel(ref))

    # ------------------------------------------------------- (loop) hafnians
    for loop in (False, True):
        w = "loop_hafnian" if loop else "hafnian"
        if not want(w):
            continue
        for n in sizes([8, 12, 16, 20, 24, 28, 32, 36], [8, 12, 16, 20]):
            x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            s = x + x.T
            size = {"n": n}
            ref = lq_ref(w, size, lambda: lq.hafnian(s, loop=loop))[5]
            if tw is not None:
                run("tw", w, size, "The Walrus", lambda: tw.hafnian(s, loop=loop), vs_rel(ref))
            if pq is not None:
                from piquasso._math.hafnian import hafnian_with_reduction, loop_hafnian_with_reduction

                ones = np.ones(n, dtype=np.int64)
                if loop:
                    f = lambda: loop_hafnian_with_reduction(s, np.diag(s).copy(), ones)  # noqa: E731
                else:
                    f = lambda: hafnian_with_reduction(s, ones)  # noqa: E731
                run("pq", w, size, "Piquasso", f, vs_rel(ref))

    # ------------------------------------------------------------ torontonian
    if want("torontonian"):
        for mo in sizes([6, 8, 10, 12, 14, 16, 18, 20], [6, 8, 10]):
            cov, _ = gbs_cov(mo, 300 + mo, eta=0.9)
            # O = 1 - Sigma^-1 in the complex (a, a^dagger) ordering, from the xxpp covariance
            q = mo
            rmat = np.block([[np.eye(q), 1j * np.eye(q)], [np.eye(q), -1j * np.eye(q)]]) / 2
            sig = rmat.conj() @ cov @ rmat.T + 0.5 * np.eye(2 * q)  # Q matrix (The Walrus Qmat)
            o_tw = np.eye(2 * q) - np.linalg.inv(sig)
            pairs = np.array([j for i in range(q) for j in (i, i + q)])
            o_pair = o_tw[np.ix_(pairs, pairs)]
            size = {"modes": mo}
            ref = lq_ref("torontonian", size, lambda: lq.torontonian(o_pair))[5]
            if tw is not None:
                run("tw", "torontonian", size, "The Walrus", lambda: tw.tor(o_tw), vs_rel(ref))
            if pq is not None:
                from piquasso._math.torontonian import torontonian as pqtor

                # the same quantity in Piquasso's real xpxp convention: O = 1 - (V/2 + 1/2)^-1
                o_r = np.eye(2 * q) - np.linalg.inv(cov / 2 + np.eye(2 * q) / 2)
                o_xpxp = np.ascontiguousarray(o_r[np.ix_(pairs, pairs)])
                run("pq", "torontonian", size, "Piquasso", lambda: pqtor(o_xpxp), vs_rel(ref), catch=True)

    # -------------------------------------------- full boson-sampling distribution
    if want("distribution"):
        cases = [(3, 6), (4, 8), (5, 10), (6, 12), (7, 14), (8, 16), (9, 18), (10, 20)]
        for npho, nm in sizes(cases, [(3, 6), (4, 8), (6, 12)]):
            u = haar(nm, npho)
            inp = [1] * npho + [0] * (nm - npho)
            size = {"photons": npho, "modes": nm}
            t = timed(lambda: lq.fock_distribution(u, inp), R, a.budget)
            occ, probs = t[5]
            lookup = {tuple(int(v) for v in o): p for o, p in zip(occ, probs)}
            if B.ok("lq"):
                record("distribution", dict(size, outcomes=int(len(probs))), "lightsim.quantum", "cpu", t)
                B.update("lq", t)

            def vs_lookup(nkeys):
                """Largest difference on the first `nkeys` outcomes of a Piquasso state."""
                ks = list(lookup.keys())[:nkeys]
                return lambda res: (max(abs(float(res[0].get_particle_detection_probability(k)) - lookup[k]) for k in ks), "abs")

            def pq_state(simulator, **cfg):
                def f():
                    with pq.Program() as prog:
                        pq.Q() | pq.StateVector(inp)
                        pq.Q() | pq.Interferometer(u)
                    st = simulator(d=nm, config=pq.Config(cutoff=npho + 1, **cfg)).execute(prog).state
                    # execute() can be lazy: ask for every probability (all occupations up to the cutoff)
                    return st, np.asarray(st.fock_probabilities)

                return f

            if gpu:
                run("lqgpu", "distribution", size, "lightsim.quantum", lambda: lq.gpu_slos_probabilities(u, inp), vs_abs(probs), device="gpu")
            if pq is not None and a.pq_fock:
                conn = pq.JaxConnector() if a.pq_connector == "jax" else pq.NumpyConnector()
                sim = lambda d, config: pq.PureFockSimulator(d=d, config=config, connector=conn)  # noqa: E731
                run("pqfock", "distribution", size, f"Piquasso (pure-Fock simulator, {a.pq_connector})",
                    pq_state(sim, dtype=np.float64), vs_lookup(200), catch=True,
                    note="evolves the state in the Fock space of up to N photons in 2N modes")
            if pcvl is not None:

                def perceval_probs():
                    be = pcvl.BackendFactory.get_backend("SLOS")
                    be.set_circuit(pcvl.Unitary(pcvl.Matrix(u)))
                    be.set_input_state(pcvl.BasicState(inp))
                    return be.prob_distribution()

                def vs_perceval(dp):
                    return max(abs(float(dp[k]) - lookup.get(tuple(k), 0.0)) for k in list(dp.keys())[:5000]), "abs"

                run("pcvl", "distribution", size, "Perceval (SLOS)", perceval_probs, vs_perceval)
            if pq is not None and not a.pq_fock_only:
                run("pq", "distribution", size, "Piquasso (SamplingSimulator)", pq_state(pq.SamplingSimulator), vs_lookup(2000),
                    note="computes every occupation up to the cutoff, lower photon numbers included")

    # ----------------------------------------------- Gaussian boson sampling
    if want("threshold_distribution"):
        for m in sizes([6, 8, 10, 12, 14, 16, 18, 20], [6, 8, 10]):
            cov, mu = gbs_cov(m, m)
            size = {"modes": m, "patterns": 2**m}
            cl, pr = lq_ref("threshold_distribution", size, lambda: lq.gaussian_threshold_distribution(cov, mu))[5]
            pats = [list(map(int, c)) for c in cl]
            if tw is not None:
                run("tw", "threshold_distribution", size, "The Walrus (per pattern)",
                    lambda: [tw.threshold_detection_prob(mu, cov, p) for p in pats], vs_abs(pr))
            if pq is not None:
                st = pq_gaussian(pq, m, m, 0.0)
                run("pq", "threshold_distribution", size, "Piquasso (per pattern)",
                    lambda: [st.get_threshold_detection_probability(p) for p in pats], vs_abs(pr))

    if want("pnr_probability"):
        for m in sizes([8, 12, 16, 20, 24], [8, 12, 16]):
            cov, mu = gbs_cov(m, 100 + m)
            mu[:m] += 0.1  # displacement alpha = 0.05 on every mode (x quadratures)
            pat = [1] * m
            size = {"modes": m, "photons": m}
            ref = lq_ref("pnr_probability", size, lambda: lq.gaussian_pnr_probability(cov, mu, pat))[5]
            if tw is not None:
                from thewalrus.quantum import density_matrix_element

                run("tw", "pnr_probability", size, "The Walrus", lambda: density_matrix_element(mu, cov, pat, pat), vs_rel(ref, np.real))
            if pq is not None:
                st = pq_gaussian(pq, m, 100 + m, 0.1)
                run("pq", "pnr_probability", size, "Piquasso", lambda: st.get_particle_detection_probability(pat), vs_rel(ref, np.real))

    # ------------------------------------------------- batched evaluation
    # Throughput: one call evaluates a whole batch (lightsim.quantum's CPU
    # batch over all threads, its GPU batch); the other packages evaluate the
    # same items one call at a time in a loop (each call on all its threads).
    # The rows' time is for the whole batch; the report divides.
    def batch_sizes(full, quick):
        return sizes(full, quick)

    for loop in (False, True):
        w = "loop_hafnian_batch" if loop else "hafnian_batch"
        if not want(w):
            continue
        for n, count in batch_sizes([(8, 2000), (12, 2000), (16, 1000), (20, 200), (24, 40)], [(8, 200), (16, 100)]):
            x = rng.normal(size=(count, n, n)) + 1j * rng.normal(size=(count, n, n))
            st = x + np.transpose(x, (0, 2, 1))
            size = {"n": n, "batch": count}
            ref = lq_ref(w, size, lambda: lq.hafnian_batch(st, loop=loop))[5]
            if gpu:
                run("lqgpu", w, size, "lightsim.quantum", lambda: lq.gpu_hafnian_batch(st, loop=loop), vs_abs_rel(ref), device="gpu")
            if tw is not None:
                run("tw", w, size, "The Walrus (loop of single calls)", lambda: np.array([tw.hafnian(m, loop=loop) for m in st]), vs_abs_rel(ref))
            if pq is not None:
                from piquasso._math.hafnian import hafnian_with_reduction, loop_hafnian_with_reduction

                ones = np.ones(n, dtype=np.int64)
                if loop:
                    f = lambda: np.array([loop_hafnian_with_reduction(m, np.diag(m).copy(), ones) for m in st])  # noqa: E731
                else:
                    f = lambda: np.array([hafnian_with_reduction(m, ones) for m in st])  # noqa: E731
                run("pq", w, size, "Piquasso (loop of single calls)", f, vs_abs_rel(ref))

    if want("permanent_repeated_batch"):
        k = 8
        for tot, count in batch_sizes([(8, 2000), (16, 1000), (24, 200), (32, 40)], [(8, 200), (16, 100)]):
            mats = rng.normal(size=(count, k, k)) + 1j * rng.normal(size=(count, k, k))
            rpt = [tot // k + (1 if i < tot % k else 0) for i in range(k)]
            rows_ = [rpt] * count
            size = {"matrix": k, "photons": tot, "batch": count}
            ref = lq_ref("permanent_repeated_batch", size, lambda: lq.permanent_repeated_batch(mats, rows_, rows_))[5]
            if gpu:
                run("lqgpu", "permanent_repeated_batch", size, "lightsim.quantum", lambda: lq.gpu_permanent_repeated_batch(mats, rows_, rows_), vs_abs_rel(ref), device="gpu")
            if tw is not None:
                run("tw", "permanent_repeated_batch", size, "The Walrus (loop of single calls)", lambda: np.array([tw.permanent_repeated(m, rpt) for m in mats]), vs_abs_rel(ref))
            if pq is not None:
                from piquasso._math.permanent import permanent as pqperm

                rr = np.array(rpt, dtype=np.int32)
                run("pq", "permanent_repeated_batch", size, "Piquasso (loop of single calls)", lambda: np.array([pqperm(m, rr, rr) for m in mats]), vs_abs_rel(ref))

    if want("torontonian_batch"):
        for mo, count in batch_sizes([(8, 1000), (10, 500), (12, 100), (14, 40)], [(8, 100), (10, 50)]):
            os_tw, os_pair, os_xp = [], [], []
            for b in range(count):
                cov, _ = gbs_cov(mo, 1000 + b, eta=0.9)
                q = mo
                rmat = np.block([[np.eye(q), 1j * np.eye(q)], [np.eye(q), -1j * np.eye(q)]]) / 2
                sig = rmat.conj() @ cov @ rmat.T + 0.5 * np.eye(2 * q)
                o_tw = np.eye(2 * q) - np.linalg.inv(sig)
                pairs = np.array([j for i in range(q) for j in (i, i + q)])
                os_tw.append(o_tw)
                os_pair.append(o_tw[np.ix_(pairs, pairs)])
                o_r = np.eye(2 * q) - np.linalg.inv(cov / 2 + np.eye(2 * q) / 2)
                os_xp.append(np.ascontiguousarray(o_r[np.ix_(pairs, pairs)]))
            stack = np.array(os_pair)
            size = {"modes": mo, "batch": count}
            ref = lq_ref("torontonian_batch", size, lambda: lq.torontonian_batch(stack))[5]
            if tw is not None:
                run("tw", "torontonian_batch", size, "The Walrus (loop of single calls)", lambda: np.array([tw.tor(o) for o in os_tw]), vs_abs_rel(ref))
            if pq is not None:
                from piquasso._math.torontonian import torontonian as pqtor

                run("pq", "torontonian_batch", size, "Piquasso (loop of single calls)", lambda: np.array([pqtor(o) for o in os_xp]), vs_abs_rel(ref), catch=True)

    if want("pnr_batch"):
        for m, count in batch_sizes([(8, 500), (12, 200), (16, 50)], [(8, 50), (12, 20)]):
            cov, mu = gbs_cov(m, 200 + m)
            mu[:m] += 0.1
            prng = np.random.default_rng(m)
            # random patterns with one photon per mode on average (multi-photon included)
            pats = [list(map(int, prng.multinomial(m, [1 / m] * m))) for _ in range(count)]
            size = {"modes": m, "photons": m, "batch": count}
            ref = lq_ref("pnr_batch", size, lambda: lq.gaussian_pnr_probabilities(cov, mu, pats))[5]
            if tw is not None:
                from thewalrus.quantum import density_matrix_element

                run("tw", "pnr_batch", size, "The Walrus (loop of single calls)", lambda: np.array([np.real(density_matrix_element(mu, cov, p, p)) for p in pats]), vs_abs_rel(ref))
            if pq is not None:
                st = pq_gaussian(pq, m, 200 + m, 0.1)
                run("pq", "pnr_batch", size, "Piquasso (loop of single calls)", lambda: np.array([st.get_particle_detection_probability(p) for p in pats]), vs_abs_rel(ref))

    # ---------------------------------- Fock representation of Gaussian states
    def lq_fock(cov, mu, cut, dm):
        t_ = D.Tape()
        st = t_.state(cov, mu)
        return (st.fock_dm([cut] * (len(mu) // 2)) if dm else st.fock_ket([cut] * (len(mu) // 2))).value

    def vs_fock(ref, dm, mode_pairs=None):
        """Density matrices: largest difference (``mode_pairs = (modes, cutoff)``:
        The Walrus's (i1, j1, i2, j2, ...) index order); kets: after fixing the
        global phase."""

        def check(x):
            x = np.asarray(x)
            if dm:
                nn = ref.shape[0]
                if mode_pairs:
                    k, c = mode_pairs
                    x = np.transpose(x.reshape([c] * (2 * k)), list(range(0, 2 * k, 2)) + list(range(1, 2 * k, 2)))
                return float(np.max(np.abs(x.reshape(nn, nn) - ref))), "abs"
            x, r_ = x.reshape(-1), ref.reshape(-1)
            ph = np.vdot(x, r_)
            ph = ph / abs(ph) if abs(ph) > 0 else 1
            return float(np.max(np.abs(x * ph - r_))), "abs"

        return check

    for dm in (False, True):
        w = "fock_density_matrix" if dm else "fock_state_vector"
        if not want(w):
            continue
        if dm:
            cases = [(1, 30), (1, 60), (2, 8), (2, 12), (2, 16), (3, 5), (3, 7), (3, 9)]
        else:
            cases = [(2, 10), (2, 20), (2, 30), (3, 8), (3, 12), (3, 16), (4, 6), (4, 8), (4, 10)]
        for m, cut in sizes(cases, cases[:3]):
            cov, mu = gbs_cov(m, 50 + m, eta=0.9 if dm else 1.0)
            mu = mu + 0.2
            size = {"modes": m, "cutoff": cut}
            ref = lq_ref(w, size, lambda: lq_fock(cov, mu, cut, dm))[5]
            if tw is not None:
                from thewalrus.quantum import density_matrix, state_vector

                if dm:
                    f = lambda: density_matrix(mu, cov, cutoff=cut)  # noqa: E731
                else:
                    f = lambda: state_vector(mu, cov, cutoff=cut)  # noqa: E731
                run("tw", w, size, "The Walrus", f, vs_fock(ref, dm, mode_pairs=(m, cut)))
            if mm is not None:
                if a.mm_tf:
                    from mrmustard import math as _mmath

                    if _mmath.backend_name != "tensorflow":
                        _mmath.change_backend("tensorflow")
                from mrmustard.lab import Gaussian as _G  # noqa: F401
                from mrmustard.lab.states import State as MMState

                def mm_fock():
                    s_ = MMState(cov=cov, means=mu)
                    return s_.dm([cut] * m) if dm else s_.ket([cut] * m)

                run("mm", w, size, "MrMustard (TensorFlow)" if a.mm_tf else "MrMustard (numpy)", mm_fock, vs_fock(ref, dm), catch=True)

    # ----------------------------------------------- heralded state preparation
    # squeezed vacua r_i through U, photon-number heralds on modes 1.., fidelity
    # of mode 0 with a target in a box of `cut`: value only (lossy), and value +
    # gradient (pure: state vector; lossy: density matrix)
    hcases = [(3, {1: 2, 2: 2}, 20), (3, {1: 5, 2: 7}, 40), (4, {1: 3, 2: 3, 3: 4}, 30), (4, {1: 5, 2: 5, 3: 6}, 30)]

    def hsetup(m, cut, eta):
        U = haar(m, 5) * np.sqrt(eta)
        r = [0.9, 0.8, -0.7, 0.6][:m]
        target = np.zeros(cut, complex)
        target[[0, 2, 4]] = [1.0, 0.7, 0.3]
        target /= np.linalg.norm(target)
        return U, r, target

    def lq_value(fom, U):
        t_ = D.Tape()
        return fom(t_, t_.var(U)).item().real

    def vs_scalar(ref):
        return lambda x: (abs(x - ref), "abs")

    if want("heralded_value"):
        for m, herald, cut in sizes(hcases, hcases[:2]):
            U, r, target = hsetup(m, cut, 0.9)
            fom = D.heralded_state_fom(target, herald, [cut], squeezing=r)
            size = {"modes": m, "herald": list(herald.values()), "signal_cutoff": cut, "loss": 0.1}
            ref = lq_ref("heralded_value", size, lambda: lq_value(fom, U))[5]
            if tw is not None:
                from thewalrus.quantum import density_matrix

                v0 = np.diag(np.concatenate([np.exp(-2 * np.array(r)), np.exp(2 * np.array(r))]))
                x = np.block([[U.real, -U.imag], [U.imag, U.real]])
                cov = x @ v0 @ x.T + np.eye(2 * m) - x @ x.T

                def tw_heralded():
                    rho = density_matrix(np.zeros(2 * m), cov, post_select=dict(herald), cutoff=cut)
                    return np.real(target.conj() @ rho @ target) / np.real(np.trace(rho))

                run("tw", "heralded_value", size, "The Walrus", tw_heralded, vs_scalar(ref), catch=True,
                    note="normalised by the truncated trace")

    for lossy in (False, True):
        w = "heralded_gradient_lossy" if lossy else "heralded_gradient_pure"
        if not want(w):
            continue
        for m, herald, cut in sizes(hcases, hcases[:2]):
            eta = 0.9 if lossy else 1.0
            U, r, target = hsetup(m, cut, eta)
            fom = D.heralded_state_fom(target, herald, [cut], squeezing=r, pure=not lossy)
            size = {"modes": m, "herald": list(herald.values()), "signal_cutoff": cut, "loss": 1 - eta}
            t = lq_ref(w, size, lambda: D.value_and_grad(fom, U), note="gradient w.r.t. every complex entry of U")
            ref, gref = t[5][0], np.asarray(t[5][1])
            if lossy and gpu and B.ok("lqgpu"):
                D.use_gpu(0, 0)  # the density-matrix recurrence on the GPU
                try:
                    tg = timed(lambda: D.value_and_grad(fom, U), R, a.budget)
                    gd = float(np.max(np.abs(np.asarray(tg[5][1]) - gref)))
                    record(w, size, "lightsim.quantum", "gpu", tg, abs(tg[5][0] - ref), "abs",
                           note=f"GPU recurrence; gradient agrees with the CPU to {gd:.0e}")
                    B.update("lqgpu", tg)
                finally:
                    D.use_gpu(None)
            if mm is not None:
                run("mm", w, size, "MrMustard (TensorFlow)", build=lambda: mm_heralded(m, herald, cut, U, r, target, lossy, eta),
                    check=vs_scalar(ref), catch=True, note="gradient w.r.t. squeezing and the unitary (Riemannian); normalised by the truncated trace")
            if sf is not None and not lossy:
                run("sf", w, size, "Strawberry Fields (TensorFlow)", build=lambda: sf_heralded(sf, m, herald, cut, U, r, target),
                    check=vs_scalar(ref), catch=True, note="gradient w.r.t. squeezing; box cutoff max(signal, herald + 1) on every mode")
            if pq is not None and not lossy:
                run("pq", w, size, "Piquasso (TensorFlow)", build=lambda: pq_heralded(pq, m, herald, cut, U, r, target),
                    check=vs_scalar(ref), catch=True, note="gradient w.r.t. squeezing; total-photon-number cutoff")

    info = {
        "quiet": quiet.settings(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": threads,
        "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "load_before": load_before,
        "load_after": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "versions": {k: getattr(tool(k), "__version__", None) for k in ("lightsim.quantum", "numpy", "thewalrus", "perceval", "piquasso", "mrmustard", "strawberryfields", "tensorflow", "jax", "numba") if tool(k) is not None},
    }
    with open(a.out, "w") as f:
        json.dump({"info": info, "rows": ROWS}, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
