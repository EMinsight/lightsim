"""The GKP noise model against exact simulation of finite-energy GKP states.

Each case is a small GKP circuit: finite-energy GKP inputs, a realised Gaussian
channel (loss, gain errors of SUM gates), ideal binned homodyne decoding.
"exact" evaluates the decoder on the state as a linear combination of
Gaussians (lightsim.quantum.diff.GaussSum: no approximation beyond the 1e-10
envelope cut-off of the GKP comb and the 1e-16 truncation of the Fourier
series); "model" replaces every GKP input by an ideal GKP state plus Gaussian
noise of variance delta^2 per quadrature and the coherent error of the
channel by Gaussian noise averaged over the lattice envelope
(lightsim.quantum.diff.Tape.model_noise). The difference is the error of the
model.

    python benchmarks/quantum/gkp_model_checks.py [--json out.json] [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from lightsim.quantum import diff as D

L = D.GKP_SPACING


def sum_gate(n, c, tgt, gain=1.0):
    """SUM (GKP CNOT) c -> tgt with a gain: x_t += g x_c, p_c -= g p_t (xxpp)."""
    X = np.eye(2 * n)
    X[tgt, c] += gain
    X[n + c, n + tgt] -= gain
    return X


def loss_channel(n, etas):
    etas = np.asarray(etas, float)
    X = np.diag(np.concatenate([np.sqrt(etas), np.sqrt(etas)]))
    Y = np.diag(np.concatenate([1 - etas, 1 - etas]))
    return X, Y


def compose(*chs):
    """Channels (X, Y) applied in order."""
    X, Y = chs[0]
    for X2, Y2 in chs[1:]:
        X, Y = X2 @ X, X2 @ Y @ X2.T + Y2
    return X, Y


def run_case(name, states, delta, X, Y, X0, forms, spacings=None):
    """states: list of (theta, phi) for GKP inputs. Returns exact and model
    logical error probabilities of the decoder sum_j round(u_j/l_j) mod 2."""
    n = len(states)
    sp = [L] * len(forms) if spacings is None else spacings
    t = D.Tape()
    t0 = time.perf_counter()
    g = t.tensor(*[t.gkp(th, ph, delta) for th, ph in states])
    g = g.channel(X, Y)
    e = g.parity(forms, sp).item().real
    t1 = time.perf_counter()
    # every decoder here is built so that its ideal output is bit 0 (sign +1),
    # which is also what the model assumes
    p_exact = 0.5 * (1 - e)
    tm = D.Tape()
    su = tm.model_noise(forms, X, Y, X0, delta**2 * np.eye(2 * n), delta**-2 * np.eye(2 * n))
    pm = 0.5 * (1 - tm.parity_gaussian(su, sp).item().real)
    return {
        "case": name,
        "dB": round(-20 * np.log10(delta), 3),
        "terms": g.terms,
        "exact": p_exact,
        "model": pm,
        "abs_error": abs(pm - p_exact),
        "rel_error": abs(pm - p_exact) / max(p_exact, 1e-300),
        "seconds_exact": t1 - t0,
    }


def _qubit_expectations(psi, paulis):
    """<prod P> on a qubit state vector; paulis: list of (qubit, 'x'|'y'|'z')."""
    mats = {"x": np.array([[0, 1], [1, 0]]), "y": np.array([[0, -1j], [1j, 0]]), "z": np.diag([1.0, -1.0])}
    n = int(np.log2(len(psi)))
    op = np.eye(1)
    for q in range(n):
        m = np.eye(2)
        for qq, p in paulis:
            if qq == q:
                m = m @ mats[p]
        op = np.kron(op, m)
    return float(np.real(np.vdot(psi, op @ psi)))


def t_gadget(delta, gain=1.0, eta=1.0):
    """T-gate teleportation: data |+> (mode 0), magic |0> + e^{i pi/4}|1> (mode 1),
    SUM data -> magic (with a gain error and loss), binned Z readout m of the
    magic mode, S correction on the data if m = 1; returns the exact and the
    modelled infidelity of the corrected output with T|+>."""
    X, Y = compose((sum_gate(2, 0, 1, gain), np.zeros((4, 4))), loss_channel(2, [eta, eta]))
    X0 = np.sqrt(eta) * sum_gate(2, 0, 1, 1.0)
    s = 1 / np.sqrt(eta)
    fm, fx, fy = [0, s, 0, 0], [0, 0, s, 0], [s, 0, -s, 0]  # m: x_1; X: p_0; Y: x_0 - p_0
    combos = {"X": [fx], "Y": [fy], "mX": [fm, fx], "mY": [fm, fy]}
    t = D.Tape()
    t0 = time.perf_counter()
    g = t.tensor(t.gkp(np.pi / 2, 0.0, delta), t.gkp(np.pi / 2, np.pi / 4, delta)).channel(X, Y)
    ex = {k: g.parity(v, [L] * len(v)).item().real for k, v in combos.items()}
    t1 = time.perf_counter()
    # model: ideal qubit correlations x Gaussian-noise parity factors
    plus = np.array([1, 1]) / np.sqrt(2)
    magic = np.array([1, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    psi = np.kron(plus, magic)
    cnot = np.eye(4)[[0, 1, 3, 2]]
    psi = cnot @ psi
    ideal = {"X": _qubit_expectations(psi, [(0, "x")]), "Y": _qubit_expectations(psi, [(0, "y")]),
             "mX": _qubit_expectations(psi, [(1, "z"), (0, "x")]), "mY": _qubit_expectations(psi, [(1, "z"), (0, "y")])}
    tm = D.Tape()
    forms = np.array([fm, fx, fy])
    su = tm.model_noise(forms, X, Y, X0, delta**2 * np.eye(4), delta**-2 * np.eye(4))
    sv = su.value.real
    idx = {"X": [1], "Y": [2], "mX": [0, 1], "mY": [0, 2]}
    mod = {}
    for k, ii in idx.items():
        tt = D.Tape()
        mod[k] = ideal[k] * tt.parity_gaussian(sv[np.ix_(ii, ii)], [L] * len(ii)).item().real

    def infid(e):
        ex_ = 0.5 * (e["X"] - e["Y"] + e["mX"] + e["mY"])
        ey_ = 0.5 * (e["X"] + e["Y"] - e["mX"] + e["mY"])
        return 1 - 0.5 * (1 + (ex_ + ey_) / np.sqrt(2))

    pe, pm = infid(ex), infid(mod)
    return {"case": f"T gadget (magic |A>, SUM gain {gain}, loss {eta}): output infidelity", "dB": round(-20 * np.log10(delta), 3),
            "terms": g.terms, "exact": pe, "model": pm, "abs_error": abs(pm - pe), "rel_error": abs(pm - pe) / max(pe, 1e-300),
            "seconds_exact": t1 - t0}


def cases(quick=False):
    dbs2 = [6, 8, 10, 12] if not quick else [8, 10]
    dbs3 = [6, 8] if not quick else [6]
    zero, plus = (0.0, 0.0), (np.pi / 2, 0.0)
    out = []
    for db in dbs2:
        d = 10 ** (-db / 20)
        # A: readout of a single qubit
        out.append(run_case("Z readout of |0>", [zero], d, np.eye(2), np.zeros((2, 2)), np.eye(2), [[1, 0]]))
        out.append(run_case("X readout of |+>", [plus], d, np.eye(2), np.zeros((2, 2)), np.eye(2), [[0, 1]]))
        # B: loss, outcome rescaled by 1/sqrt(eta)
        for eta in (0.95, 0.9):
            X, Y = loss_channel(1, [eta])
            out.append(run_case(f"Z readout of |0> after loss eta={eta} (rescaled)", [zero], d, X, Y, np.sqrt(eta) * np.eye(2), [[1 / np.sqrt(eta), 0]]))
        # C: Steane EC unit, data |0> after loss (no rescaling: coherent shrink), ancilla |+>, SUM with gain error
        for eta, gain in ((1.0, 1.0), (0.97, 1.0), (1.0, 1.03), (0.97, 1.03)):
            X, Y = compose(loss_channel(2, [eta, 1.0]), (sum_gate(2, 0, 1, gain), np.zeros((4, 4))))
            X0 = sum_gate(2, 0, 1, 1.0)
            forms = [[1, -1, 0, 0], [0, 1, 0, 0]]  # u1 = x_data - x_anc, u2 = x_anc (after SUM)
            out.append(run_case(f"Steane EC (x errors): data loss eta={eta}, SUM gain {gain}", [zero, plus], d, X, Y, X0, forms))
        # D: Bell pair from SUM with gain error and loss, ZZ and XX parities (rescaled)
        for eta, gain in ((1.0, 1.03), (0.95, 1.0)):
            X, Y = compose((sum_gate(2, 0, 1, gain), np.zeros((4, 4))), loss_channel(2, [eta, eta]))
            X0 = np.sqrt(eta) * sum_gate(2, 0, 1, 1.0)
            s = 1 / np.sqrt(eta)
            out.append(run_case(f"Bell pair ZZ parity: SUM gain {gain}, loss {eta}", [plus, zero], d, X, Y, X0, [[s, 0, 0, 0], [0, s, 0, 0]]))
            out.append(run_case(f"Bell pair XX parity: SUM gain {gain}, loss {eta}", [plus, zero], d, X, Y, X0, [[0, 0, s, 0], [0, 0, 0, s]]))
    for db in dbs2:
        d = 10 ** (-db / 20)
        for eta, gain in ((1.0, 1.0), (0.97, 1.02)):
            out.append(t_gadget(d, gain, eta))
    for db in dbs3:
        d = 10 ** (-db / 20)
        # G: three-qubit GHZ from two SUM gates (gain error, loss): Z0Z1, Z1Z2 and X0X1X2 checks
        X, Y = compose((sum_gate(3, 0, 1, 1.02), np.zeros((6, 6))), (sum_gate(3, 0, 2, 1.02), np.zeros((6, 6))), loss_channel(3, [0.97] * 3))
        X0 = np.sqrt(0.97) * sum_gate(3, 0, 2) @ sum_gate(3, 0, 1)
        s = 1 / np.sqrt(0.97)
        out.append(run_case("GHZ Z0Z1 parity (two SUMs gain 1.02, loss 0.97)", [plus, zero, zero], d, X, Y, X0, [[s, 0, 0, 0, 0, 0], [0, s, 0, 0, 0, 0]]))
        out.append(run_case("GHZ X0X1X2 parity (two SUMs gain 1.02, loss 0.97)", [plus, zero, zero], d, X, Y, X0, [[0, 0, 0, s, 0, 0], [0, 0, 0, 0, s, 0], [0, 0, 0, 0, 0, s]]))
    for db in dbs3:
        d = 10 ** (-db / 20)
        # E: Knill (teleportation) EC: data |0> on mode 0, Bell pair (1, 2) from SUM 1 -> 2 with gain error, loss on all
        for eta, gain in ((1.0, 1.0), (0.95, 1.02)):
            X, Y = compose((sum_gate(3, 1, 2, gain), np.zeros((6, 6))), loss_channel(3, [eta] * 3))
            X0 = np.sqrt(eta) * sum_gate(3, 1, 2, 1.0)
            s = 1 / np.sqrt(eta)
            forms = [[0, 0, s, 0, 0, 0], [s, -s, 0, 0, 0, 0]]  # output x2 and the Bell measurement's x0 - x1
            out.append(run_case(f"Knill EC, Z basis: Bell SUM gain {gain}, loss {eta}", [zero, plus, zero], d, X, Y, X0, forms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    rows = []
    for r in cases(a.quick):
        rows.append(r)
        print(json.dumps(r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
