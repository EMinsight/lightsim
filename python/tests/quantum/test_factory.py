"""15-to-1 magic-state distillation: the Pauli fault model against a
state-vector simulation of the 15-qubit circuit (fault by fault), against
its own Monte Carlo sampler, and the factory figure of merit (device
matrices -> realised SUM gate -> GKP noise -> Pauli rates -> output error)
against finite differences of the whole chain."""

import numpy as np

from lightsim.quantum import _core
from lightsim.quantum import diff as D

OPS, OUT, COUNTS = _core.distill_circuit("15-to-1")
N = 15
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
TG = np.diag([1, np.exp(1j * np.pi / 4)])
PAULI = {"x": np.array([[0, 1], [1, 0]]), "z": np.diag([1.0, -1.0]), "y": np.array([[0, -1j], [1j, 0]])}


def _apply1(psi, q, U):
    psi = psi.reshape([2] * N)
    psi = np.moveaxis(np.tensordot(U, np.moveaxis(psi, q, 0), axes=1), 0, q)
    return psi.reshape(-1)


def _cnot(psi, c, t):
    psi = psi.reshape([2] * N).copy()
    idx = [slice(None)] * N
    idx[c] = 1
    sub = psi[tuple(idx)]
    tt = t - (1 if t > c else 0)
    psi[tuple(idx)] = np.flip(sub, axis=tt)
    return psi.reshape(-1)


def statevector(fault=None):
    """Run the circuit; fault = (op index, qubit, 'x'|'y'|'z') inserted before
    that operation. Returns (acceptance, output infidelity with T^dagger|+>)."""
    psi = np.zeros(2**N, complex)
    psi[0] = 1.0
    meas = []
    for k, (name, qs) in enumerate(OPS):
        if fault is not None and fault[0] == k:
            psi = _apply1(psi, fault[1], PAULI[fault[2]])
        if name == "prep_x":
            psi = _apply1(psi, qs[0], H)
        elif name == "cnot":
            psi = _cnot(psi, qs[0], qs[1])
        elif name == "t":
            psi = _apply1(psi, qs[0], TG)
        elif name in ("meas_x", "meas_z"):
            meas.append((name, qs[0]))
    for name, q in meas:
        if name == "meas_x":
            psi = _apply1(psi, q, H)
    psi = psi.reshape([2] * N)
    idx = [0] * N
    idx[OUT] = slice(None)
    out = psi[tuple(idx)]
    acc = float(np.sum(np.abs(out) ** 2))
    if acc < 1e-15:
        return 0.0, 0.0
    target = np.array([1, np.exp(-1j * np.pi / 4)]) / np.sqrt(2)
    return acc, 1.0 - abs(np.vdot(target, out / np.sqrt(acc))) ** 2


def test_ideal_circuit_outputs_tdagger_plus():
    acc, infid = statevector()
    assert abs(acc - 1) < 1e-12 and infid < 1e-12


def test_pauli_model_matches_statevector_fault_by_fault():
    """Every single-qubit Pauli fault at a sample of locations (before and
    after the T layer): acceptance and output infidelity from the coherent
    Pauli-frame model equal the exact state-vector values."""
    rng = np.random.default_rng(0)
    ks = sorted(set(rng.choice(len(OPS), 30, replace=False)) | {49, 64, 80})
    worst = 0.0
    for k in ks:
        for q in rng.choice(N, 2, replace=False):
            prepared = [i for i, (n, qs) in enumerate(OPS) if n.startswith("prep") and qs[0] == q][0]
            measured = [i for i, (n, qs) in enumerate(OPS) if n.startswith("meas") and qs[0] == q]
            if prepared >= k or (measured and measured[0] < k):
                continue  # a fault before a preparation is erased by it; after a measurement it is too late
            for p in "xyz":
                x = (1 << int(q)) if p in "xy" else 0
                z = (1 << int(q)) if p in "zy" else 0
                acc_m, inf_m = _core.distill_fault_effect(int(k), x, z)
                acc_s, inf_s = statevector((int(k), int(q), p))
                assert abs(acc_m - acc_s) < 1e-12, (k, q, p, acc_m, acc_s)
                if acc_s > 1e-12:
                    worst = max(worst, abs(inf_m - inf_s))
    assert worst < 1e-12, worst


def test_weight_three_magic_errors_pass_undetected():
    """The 35 undetectable patterns: three Z errors at T gates whose labels XOR
    to zero give an accepted output with a logical Z error (infidelity 1)."""
    t_ops = [k for k, (n, _) in enumerate(OPS) if n == "t"]
    for a, b in [(1, 2), (3, 12), (5, 10)]:
        c = a ^ b
        acc, infid = _core.distill_fault_effect(t_ops[0] + 15, 0, (1 << (a - 1)) | (1 << (b - 1)) | (1 << (c - 1)))
        assert abs(acc - 1) < 1e-12 and abs(infid - 1) < 1e-12


def test_analysis_against_monte_carlo():
    eps = 2e-3
    rates = D.uniform_rates(0.05, 1e-3, 1e-3, (eps / 6,) * 3, (eps / 6,) * 3)
    a = D.distill_analyse(rates)
    m = D.distill_monte_carlo(rates, 3_000_000, seed=5)
    assert abs(a["acceptance"] - m["acceptance"]) < 2e-3
    assert abs(a["output_error"] - m["output_error"]) < 5 * m["output_error_stderr"] + 0.05 * a["output_error"]


def _factory_value(U1, U2, r, delta, p_t):
    t = D.Tape()
    u1, u2 = t.var(U1), t.var(U2)
    X, Y = D.sum_gate_channel(t, u1, u2, r)
    eye = np.eye(4)
    sig = t.model_noise(eye, X, Y, D.SUM_X0, delta**2 * eye, delta**-2 * eye)
    x3 = t.pair_pauli_rates(sig.gather([0, 1], [0, 1]))
    z3 = t.pair_pauli_rates(sig.gather([2, 3], [2, 3]))
    pf = t.flip_probability(delta**2)
    nt, npr, nm, nc = D.distill_counts()
    pt = t.var(np.full((nt, 1), p_t))
    rates = t.blocks([[pt]] + [[pf]] * (npr + nm) + [[x3]] * nc + [[z3]] * nc)
    acc, err = t.distill(rates)
    return t, err, acc, u1, u2


def test_factory_gradient_through_the_whole_chain():
    """Output error of the 15-to-1 factory whose 68 CNOTs are SUM gates built
    from two lossy 2 x 2 device matrices around ideal squeezers; gradient with
    respect to the complex device matrices against finite differences."""
    U1, U2, r = D.sum_gate_ideal()
    rng = np.random.default_rng(2)
    pert = lambda: 0.02 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    U1 = U1 * 0.995 + pert()
    U2 = U2 * 0.99 + pert()
    delta, p_t = 10 ** (-12 / 20), 0.02
    t, err, acc, u1, u2 = _factory_value(U1, U2, r, delta, p_t)
    g1, g2 = t.grad(err, [u1, u2])
    h = 1e-6
    worst, scale = 0.0, 0.0
    for which, U, g in ((0, U1, g1), (1, U2, g2)):
        for idx in np.ndindex(2, 2):
            for d in (1.0, 1.0j):
                Up, Um = U.copy(), U.copy()
                Up[idx] += h * d
                Um[idx] -= h * d
                args_p = (Up, U2) if which == 0 else (U1, Up)
                args_m = (Um, U2) if which == 0 else (U1, Um)
                fp = _factory_value(*args_p, r, delta, p_t)[1].item().real
                fm = _factory_value(*args_m, r, delta, p_t)[1].item().real
                fd = (fp - fm) / (2 * h)
                ad = g[idx].real if d == 1.0 else g[idx].imag
                worst, scale = max(worst, abs(fd - ad)), max(scale, abs(fd))
    assert worst < 1e-6 * scale, (worst, scale)
    # the ideal gate is better than the perturbed one
    t0, err0, *_ = _factory_value(*D.sum_gate_ideal(), delta, p_t)
    assert err0.item().real < err.item().real


# ---------------------------------------------------------------- passive SUM


def _realify(T):
    return np.block([[T.real, -T.imag], [T.imag, T.real]])


def test_passive_sum_ideal_limit_and_squeezer_noise():
    t = D.Tape()
    U1, U2, _ = D.sum_gate_ideal()
    C = D.ideal_coupler()
    X, Y = D.passive_sum_channel(t, U1, C, C, U2, ancilla_db=80)
    assert np.abs(X.value.real - D.SUM_X0).max() < 1e-12
    assert np.abs(Y.value).max() < 1e-7
    # measurement-induced squeezer: x -> sqrt(T) x + noise (1 - T) e^(-2r), p -> p / sqrt(T)
    r = np.log(10) * 10 / 20
    Xs, Ys = D.measured_squeezer_channel(t, C, "x", 10.0)
    T = D.SUM_T
    assert np.allclose(Xs.value.real, np.diag([np.sqrt(T), 1 / np.sqrt(T)]), atol=1e-12)
    assert np.allclose(Ys.value.real, np.diag([(1 - T) * np.exp(-2 * r), 0.0]), atol=1e-12)


def test_measured_squeezer_against_gaussian_conditioning():
    """The channel against an independent route: Gaussian-state propagation
    through the coupler and detector loss, homodyne conditioning at two
    outcomes, feed-forward assembled from the conditional means."""
    rng = np.random.default_rng(5)
    for quad in ("x", "p"):
        for _ in range(3):
            C = D.ideal_coupler() + 0.04 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
            C = C / (np.linalg.svd(C, compute_uv=False)[0] * 1.02)
            eta, perr, db = 0.9, 0.02, 8.0
            r = np.log(10) * db / 20
            L = rng.normal(size=(2, 2))
            Vd, mud = L @ L.T + np.eye(2), rng.normal(size=2)
            Va = np.diag([np.exp(-2 * r), np.exp(2 * r)]) if quad == "x" else np.diag([np.exp(2 * r), np.exp(-2 * r)])
            V = np.zeros((4, 4))
            V[np.ix_([0, 2], [0, 2])] = Vd
            V[np.ix_([1, 3], [1, 3])] = Va
            t = D.Tape()
            X, Y = D.measured_squeezer_channel(t, C, quad, db, eta_det=eta, phase_error=perr)
            X, Y = X.value.real, Y.value.real
            st = t.state(V, np.array([mud[0], 0.0, mud[1], 0.0])).linear(C).loss(1, eta)
            Vp, mp = st.cov.value.real, st.means.value.real.ravel()
            th = (np.pi / 2 if quad == "x" else 0.0) + perr
            h = np.zeros(4)
            h[1], h[3] = np.cos(th), np.sin(th)
            ey, vy = h @ mp, h @ Vp @ h
            (m0, V0), (m1, _) = [(s.means.value.real.ravel(), s.cov.value.real) for s, _ in (st.homodyne([1], [th], [y]) for y in (ey, ey + 1.0))]
            XC, anti = _realify(C), (3 if quad == "x" else 1)
            hrow = np.sqrt(eta) * (np.cos(th) * XC[1, :] + np.sin(th) * XC[3, :])
            G = -XC[[0, 2], anti] / hrow[anti]
            fin_mean, fin_cov = m0 + G * ey, V0 + np.outer(m1 - m0 + G, m1 - m0 + G) * vy
            assert np.abs(fin_cov - (X @ Vd @ X.T + Y)).max() < 1e-12 * np.abs(fin_cov).max()
            assert np.abs(fin_mean - X @ mud).max() < 1e-12 * np.abs(fin_mean).max()


def _passive_value(blocks, gains="calibrated"):
    # trims held fixed (phases="none"): the gradient is taken at fixed trims
    t = D.Tape()
    vs = {k: t.var(v) for k, v in blocks.items()}
    acc, err = D.factory_passive(t, vs, gkp_db=14, p_t=0.01, ancilla_db=12, eta_det=0.98, gains=gains, phases="none")
    return t, acc, err, vs


def test_passive_factory_gradient():
    U1, U2, _ = D.sum_gate_ideal()
    rng = np.random.default_rng(3)
    pert = lambda: 0.01 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))  # noqa: E731
    blocks = {"U1": U1 * 0.99 + pert(), "C": D.ideal_coupler() * 0.99 + pert(), "U2": U2 * 0.99 + pert()}
    for gains in ("calibrated", "ideal"):
        t, acc, err, vs = _passive_value(blocks, gains)
        g = dict(zip(vs, t.grad(err, list(vs.values()))))
        h, worst, scale = 1e-6, 0.0, 0.0
        for k in blocks:
            for idx in np.ndindex(2, 2):
                for d in (1.0, 1.0j):
                    bp = {kk: v.copy() for kk, v in blocks.items()}
                    bm = {kk: v.copy() for kk, v in blocks.items()}
                    bp[k][idx] += h * d
                    bm[k][idx] -= h * d
                    fd = (_passive_value(bp, gains)[2].item().real - _passive_value(bm, gains)[2].item().real) / (2 * h)
                    ad = g[k][idx].real if d == 1.0 else g[k][idx].imag
                    worst, scale = max(worst, abs(fd - ad)), max(scale, abs(fd))
        assert worst < 1e-5 * scale, (gains, worst, scale)


def test_factory_passive_objective_shapes_and_gradient():
    U1, U2, _ = D.sum_gate_ideal()
    f = D.factory_passive_objective(gkp_db=18, p_t=0.01, ancilla_db=16)
    blocks = {"U1": np.stack([U1 * 0.995] * 2, axis=2), "C": D.ideal_coupler() * 0.995, "U2": U2 * 0.995}
    v, g = f(blocks)
    assert g["U1"].shape == (2, 2, 2) and g["C"].shape == (2, 2)
    h = 1e-6
    for name, idx in (("U1", (0, 1, 1)), ("C", (1, 0))):
        for d in (1.0, 1.0j):
            bp = {k: np.array(x) for k, x in blocks.items()}
            bm = {k: np.array(x) for k, x in blocks.items()}
            bp[name][idx] += h * d
            bm[name][idx] -= h * d
            fd = (f(bp)[0] - f(bm)[0]) / (2 * h)
            ad = g[name][idx].real if d == 1.0 else g[name][idx].imag
            assert abs(fd - ad) < 1e-5 * max(abs(fd), 1.0), (name, idx, d, fd, ad)


def test_port_phases_are_absorbed_and_u2_is_u1_relabelled():
    """Random port phases on ideal blocks are trimmed away completely; and
    U2 built as U1 with its outputs exchanged gives the same factory."""
    rng = np.random.default_rng(8)
    ideal = dict(D.IDEAL_BLOCKS)
    t = D.Tape()
    acc0, err0 = D.factory_passive(t, ideal, gkp_db=18, p_t=0.01, ancilla_db=16)
    ph = lambda S: np.diag(np.exp(1j * rng.uniform(0, 6.3, 2))) @ S @ np.diag(np.exp(1j * rng.uniform(0, 6.3, 2)))  # noqa: E731
    rot = {k: ph(v) for k, v in ideal.items()}
    rep = []
    t = D.Tape()
    acc1, err1 = D.factory_passive(t, rot, gkp_db=18, p_t=0.01, ancilla_db=16, report=rep)
    assert abs(err1.item().real - err0.item().real) < 1e-9 * err0.item().real
    assert set(rep[0]) == {"U1", "C0", "C1", "U2"} and len(rep[0]["U1"]["out_deg"]) == 2
    # without the trims the factory is much worse
    t = D.Tape()
    _, err2 = D.factory_passive(t, rot, gkp_db=18, p_t=0.01, ancilla_db=16, phases="none")
    assert err2.item().real > 10 * err0.item().real
    # U2 = U1 with the outputs exchanged (and port phases)
    relabelled = dict(ideal)
    relabelled["U2"] = ph(ideal["U1"][::-1, :])
    t = D.Tape()
    _, err3 = D.factory_passive(t, relabelled, gkp_db=18, p_t=0.01, ancilla_db=16)
    assert abs(err3.item().real - err0.item().real) < 1e-9 * err0.item().real


def test_objective_per_gate_list_and_trims():
    U1, U2, _ = D.sum_gate_ideal()
    nc = D.distill_counts()[3]
    f = D.factory_passive_objective(gkp_db=18, p_t=0.01, ancilla_db=16)
    gates = [{"U1": U1 * 0.995, "C": D.ideal_coupler() * 0.995, "U2": U2 * 0.995} for _ in range(nc)]
    v_list, g_list = f(gates)
    assert len(f.last[0]["phase_trims"]) == nc
    v_one, _ = f(gates[0])
    assert abs(v_list - v_one) < 1e-10 and len(g_list) == nc


def test_degenerate_port_phases_raise_or_stay_finite():
    """With phases='none', a coupler phase that puts the ancilla's
    anti-squeezed quadrature out of the homodyne's view (ancilla or measured
    port at pi/2 or 3 pi/2) makes the calibrated gain infinite: a ValueError,
    not an abort. Every other multiple of pi/2, on every port, stays finite."""
    import pytest

    U1, C, U2 = D.IDEAL_BLOCKS["U1"], D.IDEAL_BLOCKS["C"], D.IDEAL_BLOCKS["U2"]
    f = D.factory_passive_objective(16, 0.01, 16, phases="none")
    for side in ("out", "in"):
        for port in (0, 1):
            for k in range(4):
                ph = np.ones(2, complex)
                ph[port] = np.exp(1j * k * np.pi / 2)
                Cp = np.diag(ph) @ C if side == "out" else C @ np.diag(ph)
                blocks = {"U1": U1, "C": Cp, "U2": U2}
                if port == 1 and k % 2 == 1:
                    with pytest.raises(ValueError, match="calibrated gain is infinite"):
                        f(blocks)
                else:
                    v, g = f(blocks)
                    assert np.isfinite(v) and all(np.all(np.isfinite(x)) for x in g.values()), (side, port, k)
    # the data ports may carry any phase
    for name in ("U1", "U2"):
        for port in (0, 1):
            ph = np.ones(2, complex)
            ph[port] = 1j
            b = dict(D.IDEAL_BLOCKS)
            b[name] = b[name] @ np.diag(ph)
            assert np.isfinite(f(b)[0])


def test_per_gate_trims_and_report_round_trip():
    """A list of per-gate trims (the report as it comes back) reproduces the
    calibrated value; per-gate trims with shared blocks give one report entry
    per gate."""
    rng = np.random.default_rng(5)
    nc = D.distill_counts()[3]

    def perturbed(S):
        S = S * np.sqrt(0.995)
        return np.diag(np.exp(1j * rng.normal(size=2))) @ S @ np.diag(np.exp(1j * rng.normal(size=2)))

    gates = [{n: perturbed(D.IDEAL_BLOCKS[n]) for n in ("U1", "C", "U2")} for _ in range(nc)]
    cal = D.factory_passive_objective(16, 0.01, 16)
    v_cal, _ = cal(gates)
    trims = cal.last[0]["phase_trims"]
    assert len(trims) == nc
    fixed = D.factory_passive_objective(16, 0.01, 16, phases=trims)
    v_fix, g_fix = fixed(gates)
    assert abs(v_fix - v_cal) < 1e-10 and len(g_fix) == nc
    # the same trims given in radians as (phi_out, phi_in) tuples
    rad = [{k: (np.radians(v["out_deg"]), np.radians(v["in_deg"])) for k, v in tr.items()} for tr in trims]
    assert abs(D.factory_passive_objective(16, 0.01, 16, phases=rad)(gates)[0] - v_cal) < 1e-10
    # shared blocks, per-gate trims
    shared = gates[0]
    rep0 = []
    D.factory_passive(D.Tape(), shared, 16, 0.01, 16, report=rep0)
    rep = []
    D.factory_passive(D.Tape(), shared, 16, 0.01, 16, phases=[rep0[0]] * nc, report=rep)
    assert len(rep) == nc


def test_first_order_surrogate():
    """fom='first_order' equals the true output error (to first order) near a
    working factory, and keeps a gradient where the true error saturates."""
    lossy = {n: D.IDEAL_BLOCKS[n] * np.sqrt(1 - 0.002) for n in ("U1", "C", "U2")}
    f = D.factory_passive_objective(16, 0.01, 16, fom="first_order")
    v, _ = f(lossy)
    last = f.last[0]
    assert abs(last["first_order_error"] / last["output_error"] - 1) < 0.05
    assert abs(v + np.log10(last["first_order_error"])) < 1e-12
    bad = {n: D.IDEAL_BLOCKS[n] * np.sqrt(1 - 0.3) for n in ("U1", "C", "U2")}
    v, g = f(bad)
    assert f.last[0]["output_error"] > 0.4
    assert max(np.abs(x).max() for x in g.values()) > 1e-3
    # the gradient against finite differences (a real direction on U1)
    d = np.zeros((2, 2), complex)
    d[0, 0] = 1e-6
    vp, _ = f({**bad, "U1": bad["U1"] + d})
    vm, _ = f({**bad, "U1": bad["U1"] - d})
    assert abs((vp - vm) / 2e-6 - g["U1"][0, 0].real) < 1e-4 * max(1.0, abs(g["U1"][0, 0].real))
