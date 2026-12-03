import itertools

import numpy as np

import lightsim.quantum as lq


def haar(n, seed):
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def perm_brute(a):
    n = a.shape[0]
    return sum(np.prod([a[i, p[i]] for i in range(n)]) for p in itertools.permutations(range(n)))


def test_permanent_methods():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    ref = perm_brute(a)
    for m in ("auto", "glynn", "ryser", "glynn_parallel"):
        assert abs(lq.permanent(a, m) - ref) < 1e-9 * abs(ref)


def test_hafnian_identity():
    assert abs(lq.hafnian(np.ones((8, 8), dtype=complex)) - 105) < 1e-9


def test_hom_distribution():
    c = lq.Circuit(2).bs(0, 1, 0.5)
    d = lq.distribution(c, [1, 1])
    assert d.get((1, 1), 0.0) < 1e-14
    assert abs(d[(2, 0)] - 0.5) < 1e-12


def test_unitary_mesh_reproduces_matrix():
    u = haar(5, 3)
    c = lq.Circuit(5).unitary(u)
    assert np.allclose(lq.transfer(c), u, atol=1e-9)


def test_lossy_circuit_trace():
    c = lq.Circuit(3).bs(0, 1, 0.3).loss(1, 0.7).bs(1, 2, 0.5)
    d = lq.distribution(c, [1, 1, 0])
    assert abs(sum(d.values()) - 1) < 1e-12


def test_table_from_sparams_roundtrip():
    # a 50:50 coupler given as lightsim-style S-parameters at three wavelengths
    wl = np.array([1.54e-6, 1.55e-6, 1.56e-6])
    t, k = 1 / np.sqrt(2), 1j / np.sqrt(2)
    sp = {"wavelengths": wl, "o3@0,o1@0": np.full(3, k), "o4@0,o1@0": np.full(3, t), "o3@0,o2@0": np.full(3, t), "o4@0,o2@0": np.full(3, k)}
    for a, b in [("o3", "o1"), ("o4", "o1"), ("o3", "o2"), ("o4", "o2")]:
        sp[f"{b}@0,{a}@0"] = sp[f"{a}@0,{b}@0"]
    comp = lq.table_from_sparams(sp, inputs=["o1", "o2"], outputs=["o4", "o3"])
    c = lq.Circuit(2).add([0, 1], comp)
    u = lq.transfer(c, 1.55e-6)
    assert np.allclose(u, [[t, k], [k, t]], atol=1e-12)
    d = lq.distribution(c, [1, 1])
    assert d.get((1, 1), 0.0) < 1e-14


def test_hom_document_delay():
    c = lq.Circuit(2).bs(0, 1, 0.5)
    sigma, tau = 50e9, 3e-12
    r = lq.hom(c, {"mode": 0, "shape": "gaussian", "sigma": sigma}, {"mode": 1, "shape": "gaussian", "sigma": sigma, "delay": tau}, {"span": 16 * sigma, "points": 401})
    x = 2 * np.pi * sigma * tau
    assert abs(r["coincidence"] - 0.5 * (1 - np.exp(-x * x))) < 1e-9


def test_gates():
    assert abs(lq.gate("cnot_postselected")["success_probability"] - 1 / 9) < 1e-12
    assert abs(lq.gate("nls")["success_probability"] - 0.25) < 1e-12


def test_gaussian_tmsv():
    r = 0.5
    doc = {"circuit": lq.Circuit(2), "tasks": [{"type": "gaussian", "state": [{"op": "two_mode_squeeze", "mode": 0, "mode2": 1, "r": r}], "pnr": [[1, 1], [2, 2]], "covariance": True}]}
    res = lq.run(doc)["results"][0]
    p11 = res["pnr"][0]["probability"]
    assert abs(p11 - np.tanh(r) ** 2 / np.cosh(r) ** 2) < 1e-12
    cov = np.array(res["covariance"])
    means = np.array(res["means"])
    assert abs(lq.gaussian_pnr_probability(cov, means, [2, 2]) - np.tanh(r) ** 4 / np.cosh(r) ** 2) < 1e-12


def test_validate_suite():
    r = lq.validate()
    assert r["failed"] == 0, [c for c in r["cases"] if not c["passed"]]
