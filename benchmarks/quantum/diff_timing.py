"""Timings of the differentiable layer: value + full gradient of heralded
state preparation (Gaussian boson sampling with number-resolving heralds),
through the density matrix (lossy, exact gradients in every direction) and
the state vector (pure), and of a post-selected gate; MrMustard 0.7.3
(TensorFlow) on the same circuits when it is installed.

    python benchmarks/quantum/diff_timing.py [--repeat 3] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from lightsim.quantum import diff as D


def haar(n, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def best(f, repeat):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return min(ts), float(np.std(ts)), out


CASES = [
    # name, modes, herald {mode: n}, signal cutoff, loss
    ("3 modes, heralds (2, 2), signal cutoff 20", 3, {1: 2, 2: 2}, 20),
    ("3 modes, heralds (5, 7), signal cutoff 40", 3, {1: 5, 2: 7}, 40),
    ("4 modes, heralds (3, 3, 4), signal cutoff 30", 4, {1: 3, 2: 3, 3: 4}, 30),
]


def lq_heralded(m, herald, cut, pure, eta, repeat):
    U = haar(m, 5) * (1.0 if pure else np.sqrt(eta))
    r = [0.9, 0.8, -0.7, 0.6][:m]
    target = np.zeros(cut, complex)
    target[0], target[2], target[4] = 1.0, 0.7, 0.3
    target /= np.linalg.norm(target)
    fom = D.heralded_state_fom(target, herald, [cut], squeezing=r, pure=pure)
    t, sd, (v, g) = best(lambda: D.value_and_grad(fom, U), repeat)
    return t, sd, v


def mm_heralded(m, herald, cut, pure, eta, repeat):
    import tensorflow as tf
    from mrmustard import math as mmath

    mmath.change_backend("tensorflow")
    from mrmustard.lab import Attenuator, Interferometer, Sgate, Vacuum

    U = haar(m, 5)
    r = [0.9, 0.8, -0.7, 0.6][:m]
    sg = Sgate(r=r, phi=[0.0] * m, r_trainable=True)
    it = Interferometer(num_modes=m, unitary=U, unitary_trainable=True)
    cutoffs = [cut] + [herald[k] + 1 for k in range(1, m)]
    target = np.zeros(cut, complex)
    target[0], target[2], target[4] = 1.0, 0.7, 0.3
    target /= np.linalg.norm(target)
    idx = tuple(herald[k] for k in range(1, m))

    def run():
        with tf.GradientTape() as tape:
            st = Vacuum(m) >> sg >> it
            if not pure:
                st = st >> Attenuator([eta] * m)
                rho = st.dm(cutoffs)
                rs = rho[(slice(None),) + idx + (slice(None),) + idx]
                val = tf.math.real(tf.einsum("i,ij,j->", tf.constant(target.conj()), rs, tf.constant(target)) / tf.linalg.trace(rs))
            else:
                k = st.ket(cutoffs)
                ks = k[(slice(None),) + idx]
                val = tf.math.abs(tf.reduce_sum(tf.constant(target.conj()) * ks)) ** 2 / tf.math.real(tf.reduce_sum(tf.math.abs(ks) ** 2))
        g = tape.gradient(val, [sg.r.value, it.unitary.value])
        return float(val), g

    t, sd, (v, _) = best(run, repeat)
    return t, sd, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--skip-mm", action="store_true")
    a = ap.parse_args()
    rows = []
    try:
        import mrmustard  # noqa: F401

        have_mm = not a.skip_mm
    except ImportError:
        have_mm = False
    for name, m, herald, cut in CASES:
        for pure in (True, False):
            t, sd, v = lq_heralded(m, herald, cut, pure, 0.9, a.repeat)
            row = {"case": name, "route": "state vector" if pure else "density matrix (10 % loss)", "lightsim_quantum_s": t, "lightsim_quantum_std_s": sd, "fidelity": v}
            if have_mm:
                try:
                    tm, sdm, vm = mm_heralded(m, herald, cut, pure, 0.9, a.repeat)
                    row.update(mrmustard_s=tm, mrmustard_std_s=sdm, mrmustard_fidelity=vm)
                except Exception as e:  # out of memory, unsupported
                    row.update(mrmustard_error=type(e).__name__)
            rows.append(row)
            print(json.dumps(row))
    # post-selected CNOT: 6 modes, 2 photons
    T = haar(6, 3) * 0.9
    ins = [[0, 1, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 1, 0]]
    fom = D.gate_fom(np.eye(4)[[0, 1, 3, 2]], ins, ins, success_weight=1.0)
    t, sd, _ = best(lambda: D.value_and_grad(fom, T), a.repeat)
    rows.append({"case": "post-selected CNOT, 6 x 6 lossy matrix, value + gradient", "route": "permanents", "lightsim_quantum_s": t, "lightsim_quantum_std_s": sd})
    print(json.dumps(rows[-1]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"machine": platform.machine(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
