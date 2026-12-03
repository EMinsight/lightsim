"""Numbers for designing the passive 15-to-1 factory (measurement-based SUM
gates from 2 x 2 blocks; docs/design/quantum-factories.md).

    python benchmarks/quantum/factory_passive_table.py --out benchmarks/quantum/results/factory_passive.json

1. Ideal blocks: acceptance and output error against the GKP squeezing of
   the qubits, the squeezing of the squeezers' ancillas and the input
   magic-state error.
2. Per block type (U1, C, U2; the others ideal): the uniform loss, the
   size of a random unitary error, and the change of the power splitting
   ratio (either sign, lossless) at which the factory stops distilling
   (output error = input error), for calibrated and for fixed (ideal)
   feed-forward gains.

Every point also records the first-order model's validity indicator
(`fault_weight` of the fault analysis: the expected number of Clifford faults
per run; the first-order model is reliable below about 0.1).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from lightsim.quantum import diff as D

U1, U2, _ = D.sum_gate_ideal()
C = D.ideal_coupler()
IDEAL = {"U1": U1, "C": C, "U2": U2}


def evaluate(blocks, gkp_db, ancilla_db, p_t, eta_det=1.0, gains="calibrated"):
    t = D.Tape()
    acc, err = D.factory_passive(t, blocks, gkp_db=gkp_db, p_t=p_t, ancilla_db=ancilla_db, eta_det=eta_det, gains=gains)
    return acc.item().real, err.item().real


def rates_of(blocks, gkp_db, ancilla_db, p_t, gains="calibrated"):
    """The flat Pauli rate vector the factory model feeds to distill."""
    t = D.Tape()
    delta = 10 ** (-gkp_db / 20)
    eye = np.eye(4)
    X, Y = D.passive_sum_channel(t, blocks["U1"], blocks["C"], blocks["C"], blocks["U2"], ancilla_db, gains=gains)
    sig = t.model_noise(eye, X, Y, D.SUM_X0, delta**2 * eye, delta**-2 * eye)
    x3 = t.pair_pauli_rates(sig.gather([0, 1], [0, 1])).value.real.ravel()
    z3 = t.pair_pauli_rates(sig.gather([2, 3], [2, 3])).value.real.ravel()
    pf = t.flip_probability(delta**2).item().real
    return D.uniform_rates(p_t, pf, pf, tuple(x3), tuple(z3))


def fault_weight(blocks, gkp_db, ancilla_db, p_t, gains="calibrated"):
    """Expected Clifford faults per run (the first-order model's validity indicator)."""
    return D.distill_analyse(rates_of(blocks, gkp_db, ancilla_db, p_t, gains)).get("fault_weight")


def random_unitary_error(U, eps, rng):
    h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    h = (h + h.conj().T) / 2
    h /= np.linalg.norm(h, 2)
    w, v = np.linalg.eigh(h)
    return U @ (v @ np.diag(np.exp(1j * eps * w)) @ v.conj().T)


def with_ratio(name, dR):
    """The ideal block with its power splitting ratio |S00|^2 changed by dR
    (still lossless; signs as in the ideal matrix)."""
    S0 = np.real(IDEAL[name])
    R = S0[0, 0] ** 2 + dR
    assert 0.0 < R < 1.0, R
    a, b = np.sqrt(R), np.sqrt(1 - R)
    sg = np.sign(S0)
    return (sg * np.array([[a, b], [b, a]])).astype(complex)


def threshold(make, gkp_db, ancilla_db, p_t, gains, lo, hi, steps=40, target=None):
    """Largest parameter in [lo, hi] (bisection on a log scale) with output
    error below `target` (default p_t: the factory still distills)."""
    tgt = p_t if target is None else target

    def ok(x):
        return evaluate(make(x), gkp_db, ancilla_db, p_t, gains=gains)[1] < tgt

    if not ok(lo):
        return 0.0
    if ok(hi):
        return hi
    a, b = np.log(lo), np.log(hi)
    for _ in range(steps):
        m = (a + b) / 2
        if ok(np.exp(m)):
            a = m
        else:
            b = m
    return float(np.exp(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    # 1. ideal blocks
    for p_t in (0.005, 0.01, 0.02):
        for gkp in (10, 12, 14, 16, 18, 20):
            for anc in (8, 10, 12, 14, 16, 18, 20, 30):
                acc, err = evaluate(IDEAL, gkp, anc, p_t)
                rows.append({"kind": "ideal", "p_t": p_t, "gkp_db": gkp, "ancilla_db": anc, "acceptance": acc, "output_error": err,
                             "fault_weight": fault_weight(IDEAL, gkp, anc, p_t)})
        print("ideal p_t", p_t, "done", flush=True)
    # 2. block thresholds at a few operating points
    rng = np.random.default_rng(1)
    for gkp, anc in ((16, 16), (18, 18), (20, 20)):
        for p_t in (0.005, 0.01, 0.02):
            for gains in ("calibrated", "ideal"):
                for name in ("U1", "C", "U2"):
                    def lossy(eta_loss, name=name):
                        b = dict(IDEAL)
                        b[name] = IDEAL[name] * np.sqrt(1 - eta_loss)
                        return b

                    loss = threshold(lossy, gkp, anc, p_t, gains, 1e-5, 0.5)
                    worst_eps = 1.0
                    for _ in range(6):
                        hs = rng.normal(size=1)  # new random direction per draw (seeded)
                        seed = int(abs(hs[0]) * 1e6)

                        def mat_err(eps, name=name, seed=seed):
                            r2 = np.random.default_rng(seed)
                            b = dict(IDEAL)
                            b[name] = random_unitary_error(IDEAL[name], eps, r2)
                            return b

                        worst_eps = min(worst_eps, threshold(mat_err, gkp, anc, p_t, gains, 1e-5, 1.0))
                    ratio_thr = 1.0
                    for sign in (1.0, -1.0):
                        def ratio_err(dr, name=name, sign=sign):
                            b = dict(IDEAL)
                            b[name] = with_ratio(name, sign * dr)
                            return b

                        # 0.25 keeps every block's ratio inside (0, 1): 0.72, 0.38, 0.28
                        ratio_thr = min(ratio_thr, threshold(ratio_err, gkp, anc, p_t, gains, 1e-5, 0.25))
                    floor = evaluate(IDEAL, gkp, anc, p_t, gains=gains)[1]
                    loss2 = threshold(lossy, gkp, anc, p_t, gains, 1e-6, 0.5, target=2 * floor)
                    rows.append({"kind": "threshold", "block": name, "gains": gains, "gkp_db": gkp, "ancilla_db": anc, "p_t": p_t,
                                 "loss_threshold": loss, "unitary_error_threshold": worst_eps, "ratio_error_threshold": ratio_thr,
                                 "loss_doubling_output_error": loss2,
                                 "fault_weight_at_loss_threshold": fault_weight(lossy(loss), gkp, anc, p_t, gains),
                                 "fault_weight_at_doubling": fault_weight(lossy(loss2), gkp, anc, p_t, gains)})
                    if gains == "calibrated" and name == "C":
                        # Monte Carlo of the Pauli fault model at the threshold (beyond first order)
                        mc = D.distill_monte_carlo(rates_of(lossy(loss), gkp, anc, p_t, gains), 2_000_000, seed=7)
                        rows[-1]["monte_carlo_at_loss_threshold"] = mc
                    print(gkp, anc, p_t, gains, name, "loss", loss, "unitary error", worst_eps, "ratio error", ratio_thr, flush=True)
    with open(a.out, "w") as fh:
        json.dump({"rows": rows}, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
