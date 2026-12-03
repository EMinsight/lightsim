"""Differentiable layer from Python: gradients of the ready-made figures of
merit and of the lightsim objective adapter against central finite
differences, and values against closed forms."""

import numpy as np

from lightsim.quantum import diff as D


def _haar(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _fd_objective(obj, S, h=1e-6):
    """Largest |adjoint - finite difference| over every real direction of S,
    and the largest derivative."""
    _, g = obj(S)
    err, scale = 0.0, 0.0
    for idx in np.ndindex(S.shape):
        for d in (1.0, 1.0j):
            sp, sm = S.copy(), S.copy()
            sp[idx] += h * d
            sm[idx] -= h * d
            fd = (obj(sp)[0] - obj(sm)[0]) / (2 * h)
            ad = g[idx].real if d == 1.0 else g[idx].imag
            err, scale = max(err, abs(fd - ad)), max(scale, abs(fd))
    return err, scale


def test_tape_arithmetic_and_shapes():
    t = D.Tape()
    a = t.var(np.array([[1 + 2j, 0.5], [0.3j, -1.0]]))
    x = t.var(0.7)
    y = ((a @ a.H) * x + 1.0).trace().real
    want = np.trace(a.value @ a.value.conj().T * 0.7 + 1.0).real
    assert abs(y.item() - want) < 1e-14
    ga, gx = t.grad(y, [a, x])
    assert isinstance(gx, complex) and abs(gx.real - np.trace(a.value @ a.value.conj().T).real) < 1e-12
    assert ga.shape == (2, 2) and np.allclose(ga, 2 * 0.7 * a.value)


def test_heralded_objective_gradient_three_frequencies():
    rng = np.random.default_rng(0)
    U = _haar(3, rng) * 0.92
    S = np.stack([U, U * 0.98, _haar(3, rng) * 0.9], axis=2)
    target = D.fock_vector({0: 1.0, 2: 0.6}, [6])
    fom = D.heralded_state_fom(target, {1: 1, 2: 1}, [6], squeezing=[0.7, 0.6, -0.5], herald_efficiency=0.9, probability_weight=0.5)
    err, scale = _fd_objective(D.objective(fom), S)
    assert err < 1e-8 * scale
    err, scale = _fd_objective(D.objective(fom, softmin=20.0), S)
    assert err < 1e-8 * scale


def test_objective_parameter_gradients():
    rng = np.random.default_rng(1)
    S = (_haar(3, rng) * 0.95)[:, :, None]
    target = D.fock_vector({1: 1.0}, [4])
    fom = D.heralded_state_fom(target, {1: 1, 2: 0}, [4], squeezing="r", log=True)
    r0 = np.array([0.5, 0.4, -0.3])
    obj = D.objective(fom, params={"r": r0})
    obj(S)
    gr = obj.param_grads["r"].real
    h = 1e-6
    for i in range(3):
        rp, rm = r0.copy(), r0.copy()
        rp[i] += h
        rm[i] -= h
        fd = (D.objective(fom, params={"r": rp})(S)[0] - D.objective(fom, params={"r": rm})(S)[0]) / (2 * h)
        assert abs(fd - gr[i]) < 1e-7 * max(1.0, abs(fd))


def test_gaussian_state_fom_two_mode_squeezer_from_a_coupler():
    """Squeezed vacua +r and -r (x- and p-squeezed) on a 50:50 coupler make a
    two-mode squeezed vacuum (up to output phases): fidelity 1 at the ideal
    coupler; the gradient agrees with finite differences on a lossy one."""
    r = 0.6
    t = D.Tape()
    tmsv = t.vacuum(2).two_mode_squeeze(0, 1, r, 0.0)
    target_cov = np.real(tmsv.cov.value)
    fom = D.gaussian_state_fom(target_cov, squeezing=[r, -r])
    bs = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)  # real coupler: x- and p-squeezed inputs give a TMSV
    best = None
    for ph in np.linspace(0, 2 * np.pi, 9)[:-1]:
        u = np.diag([1, np.exp(1j * ph)]) @ bs
        v, g = D.value_and_grad(fom, u)
        if best is None or v > best[0]:
            best = (v, u)
    assert best[0] > 0.999
    obj = D.objective(fom)
    err, scale = _fd_objective(obj, best[1][:, :, None] * 0.97)
    assert err < 1e-8 * max(scale, 1e-3)


def test_gate_fom_gradient_on_lossy_matrix():
    rng = np.random.default_rng(3)
    T = (_haar(4, rng) * 0.9)[:, :, None]
    ins = [[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 1]]
    target = np.eye(4)[[0, 1, 3, 2]]
    err, scale = _fd_objective(D.objective(D.gate_fom(target, ins, ins, success_weight=2.0)), T)
    assert err < 1e-8 * scale


def test_photon_subtracted_squeezed_vacuum_is_an_odd_cat():
    """Herald one photon from a squeezed vacuum split on a tap of power
    fraction tap: the heralded state is S(r')|1> with tanh r' = (1 - tap)
    tanh r (the squeezed single photon, a small odd cat). Its fidelity with
    S(r)|1> built from operator exponentials in Fock space."""
    r, tap = 0.4, 0.05
    bs = np.array([[np.sqrt(1 - tap), np.sqrt(tap)], [-np.sqrt(tap), np.sqrt(1 - tap)]])
    # S(r)|1> in Fock space (truncated operator exponential)
    d = 80
    a = np.diag(np.sqrt(np.arange(1, d)), 1)

    def expm(k):  # k anti-Hermitian
        w, v = np.linalg.eigh(1j * k)
        return (v * np.exp(-1j * w)) @ v.conj().T

    sq = expm(0.5 * r * (a @ a - a.T @ a.T))
    one = np.zeros(d)
    one[1] = 1
    s1 = (sq @ one)[:12]
    s1 = s1 / np.linalg.norm(s1)
    fom = D.heralded_state_fom(s1, {1: 1}, [12], squeezing=[r, 0.0], pure=True)
    v, _ = D.value_and_grad(fom, bs)
    # finite tap: the heralded state is S(r')|1> with tanh r' = (1 - tap) tanh r, close to S(r)|1>
    rp = np.arctanh((1 - tap) * np.tanh(r))
    s2 = expm(0.5 * rp * (a @ a - a.T @ a.T)) @ one
    s2 = (s2 / np.linalg.norm(s2))[:12]  # the fidelity is exact: normalised before truncation
    assert abs(v - abs(np.vdot(s1, s2)) ** 2) < 1e-10


def test_named_phases_and_displacement():
    rng = np.random.default_rng(4)
    S = (_haar(2, rng) * 0.95)[:, :, None]
    target = D.fock_vector({1: 1.0, 3: 0.4}, [8])
    fom = D.heralded_state_fom(target, {1: 1}, [8], squeezing="r", phases="phi", displacement="alpha")
    p0 = {"r": np.array([0.6, 0.1]), "phi": np.array([0.3, -0.2]), "alpha": np.array([0.1 + 0.05j, 0.0])}
    obj = D.objective(fom, params=p0)
    obj(S)
    h = 1e-6
    for name in p0:
        for i in range(2):
            for d in ((1.0,) if name != "alpha" else (1.0, 1.0j)):
                pp = {k: v.copy() for k, v in p0.items()}
                pm = {k: v.copy() for k, v in p0.items()}
                pp[name] = pp[name] + (np.eye(2)[i] * d * h).astype(pp[name].dtype)
                pm[name] = pm[name] - (np.eye(2)[i] * d * h).astype(pm[name].dtype)
                fd = (D.objective(fom, params=pp)(S)[0] - D.objective(fom, params=pm)(S)[0]) / (2 * h)
                g = obj.param_grads[name][i]
                ad = g.real if d == 1.0 else g.imag
                assert abs(fd - ad) < 1e-7 * max(1.0, abs(fd)), (name, i, d, fd, ad)


def test_free_phase_is_invariant_to_the_device_phase_and_exact():
    """With free_phase the figure of merit no longer depends on a phase on the
    signal output, and its gradient (taken at the best rotation) agrees with
    finite differences of the maximised value."""
    rng = np.random.default_rng(5)
    U = _haar(2, rng) * 0.93
    target = D.fock_vector({1: 0.9, 3: 0.43}, [10])
    fom = D.heralded_state_fom(target, {1: 1}, [10], squeezing=[0.6, 0.0], free_phase=True)
    vals = []
    for ph in (0.0, 0.7, 2.1):
        R = np.diag([np.exp(1j * ph), 1.0])
        vals.append(D.value_and_grad(fom, R @ U)[0])
    assert np.ptp(vals) < 1e-12
    plain = D.heralded_state_fom(target, {1: 1}, [10], squeezing=[0.6, 0.0])
    assert vals[0] >= D.value_and_grad(plain, U)[0] - 1e-14
    err, scale = _fd_objective(D.objective(fom), U[:, :, None])
    assert err < 1e-7 * scale
    # two signal modes, mixed state
    U3 = _haar(3, rng) * 0.95
    t2 = D.fock_vector({(1, 0): 1.0, (0, 1): 0.7j, (1, 1): 0.3}, [3, 3])
    fom2 = D.heralded_state_fom(t2, {2: 1}, [3, 3], squeezing=[0.5, -0.4, 0.3], free_phase=True)
    err, scale = _fd_objective(D.objective(fom2), U3[:, :, None])
    assert err < 1e-6 * scale
