"""Cross-checks against other open packages at test time only (skipped when
they are not installed; they are never runtime dependencies)."""

import numpy as np
import pytest

import lightsim.quantum as lq


def haar(n, seed):
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def test_thewalrus_perm_haf_tor():
    tw = pytest.importorskip("thewalrus")
    rng = np.random.default_rng(5)
    a = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    assert abs(lq.permanent(a) - tw.perm(a)) < 1e-9 * abs(tw.perm(a))
    s = a + a.T
    assert abs(lq.hafnian(s) - tw.hafnian(s)) < 1e-9 * abs(tw.hafnian(s))
    assert abs(lq.hafnian(s, loop=True) - tw.hafnian(s, loop=True)) < 1e-9 * abs(tw.hafnian(s, loop=True))


def test_thewalrus_gbs_probabilities():
    pytest.importorskip("thewalrus")
    from thewalrus.quantum import density_matrix_element
    from thewalrus.symplectic import passive_transformation, squeezing

    m = 4
    u = haar(m, 2)
    cov = np.eye(2 * m)
    for i, r in enumerate([0.4, 0.3, 0.5, 0.2]):
        s = squeezing(r, 0.3 * i)
        idx = [i, i + m]
        big = np.eye(2 * m)
        big[np.ix_(idx, idx)] = s
        cov = big @ cov @ big.T
    mu = np.zeros(2 * m)
    mu[0], mu[m] = 0.4, -0.2
    mu, cov = passive_transformation(mu, cov, 0.9 * u)
    for pat in ([1, 0, 1, 0], [2, 1, 0, 0], [0, 0, 1, 2]):
        ref = np.real(density_matrix_element(mu, cov, pat, pat))
        assert abs(lq.gaussian_pnr_probability(cov, mu, pat) - ref) < 1e-10


def test_strawberryfields_fock_distribution():
    sf = pytest.importorskip("strawberryfields")
    from strawberryfields import ops

    u = haar(3, 9)
    prog = sf.Program(3)
    with prog.context as q:
        ops.Fock(1) | q[0]
        ops.Fock(1) | q[1]
        ops.Interferometer(u) | q
    eng = sf.Engine("fock", backend_options={"cutoff_dim": 4})
    st = eng.run(prog).state
    _, probs = lq.fock_distribution(u, [1, 1, 0])
    occ, _ = lq.fock_distribution(u, [1, 1, 0])
    for o, p in zip(occ, probs):
        assert abs(p - st.fock_prob(list(map(int, o)))) < 1e-8


def test_perceval_boson_sampling():
    pcvl = pytest.importorskip("perceval")
    u = haar(4, 4)
    circ = pcvl.Unitary(pcvl.Matrix(u))
    proc = pcvl.Processor("SLOS", circ)
    proc.with_input(pcvl.BasicState([1, 1, 1, 0]))
    sampler = pcvl.algorithm.Sampler(proc)
    res = sampler.probs()["results"]
    occ, probs = lq.fock_distribution(u, [1, 1, 1, 0])
    for o, p in zip(occ, probs):
        assert abs(p - res.get(pcvl.BasicState(list(map(int, o))), 0.0)) < 1e-8
