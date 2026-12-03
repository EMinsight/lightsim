"""Figures of merit and the lightsim objective adapter."""

from __future__ import annotations

import numpy as np

from .tape import Tape, Var


def value_and_grad(fom, *args, **kwargs):
    """``fom(tape, *vars, **kwargs) -> real scalar Var``. Returns ``(value,
    grads)`` with one gradient per positional argument (lightsim convention;
    real for real-valued inputs: take ``.real``)."""
    t = Tape()
    vs = [t.var(a) for a in args]
    out = fom(t, *vs, **kwargs)
    return float(out.item().real), t.grad(out, vs)


def _softmin(x, alpha):
    x = np.asarray(x, dtype=float)
    z = np.exp(-alpha * (x - x.min()))
    return float(x.min() - np.log(np.mean(z)) / alpha), z / np.sum(z)


def objective(fom, weights=None, softmin=None, params=None):
    """Turn a figure of merit at one frequency into a lightsim objective.

    ``fom(tape, S_k, **params) -> real scalar Var`` (to maximise), with
    ``S_k = S[:, :, k]`` (outputs x inputs). The returned callable maps
    ``S[m, n, k]`` to ``(value, g)``, ``g = dL/dRe(S) + i dL/dIm(S)``, where
    ``L`` is the weighted mean of the per-frequency values (``weights``, by
    default uniform) or, with ``softmin=alpha``, their smooth minimum
    ``-(1/alpha) log mean exp(-alpha L_k)`` (worst frequency first).

    ``params`` (name -> array) are extra inputs of ``fom`` (squeezing,
    displacement, detector efficiency...). Their gradients from the last call
    are left in ``objective.param_grads`` (summed with the same weights), so
    that they can be optimised together with the geometry; the per-frequency
    values are in ``objective.values``.
    """
    params = dict(params or {})

    def f(S):
        S = np.asarray(S, dtype=complex)
        if S.ndim == 2:
            S = S[:, :, None]
        K = S.shape[2]
        vals = np.zeros(K)
        gk = np.zeros(S.shape, dtype=complex)
        pg = []
        for k in range(K):
            t = Tape()
            s = t.var(S[:, :, k])
            pv = {n: t.var(v) for n, v in params.items()}
            out = fom(t, s, **pv)
            vals[k] = out.item().real
            gs = t.grad(out, [s] + list(pv.values()))
            gk[:, :, k] = gs[0]
            pg.append(dict(zip(pv.keys(), gs[1:])))
        if softmin is None:
            w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
            val = float(np.sum(w * vals))
        else:
            val, w = _softmin(vals, softmin)
        f.values = vals
        f.param_grads = {n: sum(w[k] * pg[k][n] for k in range(K)) for n in params}
        return val, gk * w[None, None, :]

    f.values = None
    f.param_grads = {}
    return f


# ----------------------------------------------------------------------------
# ready-made figures of merit
# ----------------------------------------------------------------------------


def fock_vector(amplitudes, cutoffs):
    """A normalised flat state vector in the box ``cutoffs`` from
    ``{occupation tuple (or int): amplitude}``."""
    cut = [int(c) for c in np.atleast_1d(cutoffs)]
    v = np.zeros(int(np.prod(cut)), dtype=complex)
    for occ, a in amplitudes.items():
        occ = (occ,) if np.ndim(occ) == 0 else tuple(occ)
        v[np.ravel_multi_index(occ, cut)] += a
    return v / np.linalg.norm(v)


def _named(x, p):
    """A parameter given by name (looked up in the objective's params) or by value."""
    return p[x] if isinstance(x, str) else x


def _elem(v, i):
    return v.gather([i], [0]) if isinstance(v, Var) else v[i]


def _prepare(t, n_in, squeezing, phases, displacement):
    st = t.vacuum(n_in)
    for i in range(n_in):
        ri = 0.0 if squeezing is None else _elem(squeezing, i)
        ph = 0.0 if phases is None else _elem(phases, i)
        st = st.squeeze(i, ri, ph)
    if displacement is not None:
        for i in range(n_in):
            a = _elem(displacement, i)
            if isinstance(a, Var) or a != 0:
                st = st.displace(i, a)
    return st


def _photon_numbers(cutoffs):
    cut = [int(c) for c in cutoffs]
    return np.stack(np.unravel_index(np.arange(int(np.prod(cut))), cut), axis=1)  # [N, modes]


def best_rotation(state, target, cutoffs, pure, rounds=4):
    """Phase rotations ``theta_m`` (one per mode of the box ``cutoffs``) that
    maximise ``<t_theta|rho|t_theta>`` with ``t_theta = exp(-i sum_m theta_m
    n_m) t``: the free phase reference of the target (pump phase, lattice
    orientation). ``state`` is a state vector (``pure``) or a density matrix.
    Each mode's dependence is a trigonometric polynomial; it is maximised on a
    grid and refined by Newton steps, mode by mode (a few rounds)."""
    n = _photon_numbers(cutoffs)
    t = np.asarray(target, dtype=complex).reshape(-1)
    s = np.asarray(state, dtype=complex)
    theta = np.zeros(n.shape[1])
    grid = np.linspace(0, 2 * np.pi, 1024, endpoint=False)
    for _ in range(rounds if n.shape[1] > 1 else 1):
        for m in range(n.shape[1]):
            tr = t * np.exp(-1j * (n @ theta))
            if pure:
                v = s.reshape(-1)
                P = np.outer(np.conj(tr) * v, np.conj(v) * tr)
            else:
                P = np.conj(tr)[:, None] * s * tr[None, :]
            d = n[:, m][:, None] - n[:, m][None, :]
            ds = np.arange(-int(cutoffs[m]) + 1, int(cutoffs[m]))
            M = np.array([P[d == k].sum() for k in ds])
            f = lambda x, k=0: np.real(np.sum(((1j * ds) ** k * M)[None, :] * np.exp(1j * np.outer(np.atleast_1d(x), ds)), axis=1))
            x = grid[np.argmax(f(grid))]
            for _ in range(30):
                g, h = f(x, 1)[0], f(x, 2)[0]
                if h >= 0:
                    break
                step = -g / h
                x += step
                if abs(step) < 1e-14:
                    break
            theta[m] += x
    return np.mod(theta, 2 * np.pi)


def heralded_state_fom(target, herald, signal_cutoffs, squeezing, phases=None, displacement=None,
                       herald_efficiency=None, probability_weight=0.0, log=False, pure=False,
                       free_phase=False):
    """Heralded state preparation through the device.

    Single-mode squeezed vacua (``squeezing[i]`` on input ``i``, phase
    ``phases[i]``; optional ``displacement[i]``) enter the device's inputs,
    the device acts as its (lossy, rectangular) matrix ``S`` (outputs x
    inputs), the herald outputs (``herald = {output: photons}``) see
    number-resolving detectors of efficiency ``herald_efficiency`` (a loss
    before the detector), and the remaining outputs are compared with
    ``target`` (flat vector in the box ``signal_cutoffs``).

    Returns ``fom(tape, S, **params)`` giving ``F * P^w`` (``w =
    probability_weight``), or ``log F + w log P`` with ``log=True``. Pass
    ``squeezing="r"`` (a name) to make the squeezing a parameter of the
    objective (see :func:`objective`'s ``params``); the same holds for
    ``phases`` (real, one per input) and ``displacement`` (complex, one per
    input).

    ``free_phase=True`` maximises the fidelity over a phase rotation of each
    signal mode of the target, ``exp(-i theta n)``: the phase reference that
    an experiment sets freely (pump phase, local oscillator, the orientation
    of a GKP lattice), so that the arbitrary transmission phase of the device
    does not count against it. The best rotation is found numerically at each
    evaluation and kept in ``fom.last_rotation``; since the fidelity is
    stationary in it there, the gradient at that rotation is the exact
    gradient of the maximised figure of merit."""
    target = np.asarray(target, dtype=complex).reshape(-1)

    def fom(t, S, **p):
        n_in = S.shape[1]
        st = _prepare(t, n_in, _named(squeezing, p), _named(phases, p), _named(displacement, p))
        st = st.linear(S)
        if herald_efficiency is not None:
            for k in herald:
                st = st.loss(k, _named(herald_efficiency, p))
        h = st.heralded(herald, target, signal_cutoffs, pure=pure)
        F, P = h["fidelity"], h["probability"]
        if free_phase:
            th = best_rotation(h["state"].value, target, signal_cutoffs, h["pure"])
            fom.last_rotation = th
            tr = (target * np.exp(-1j * (_photon_numbers(signal_cutoffs) @ th))).reshape(-1, 1)
            if h["pure"]:
                num = (tr.conj().T @ h["state"]).abs2()
            else:
                num = (tr.conj().T @ h["state"] @ tr).real
            F = (num / P).real
        if log:
            v = F.log()
            return (v + probability_weight * P.log()).real if probability_weight else v.real
        return F * P ** probability_weight if probability_weight else F

    fom.last_rotation = None
    return fom


def gaussian_state_fom(target_cov, target_means=None, squeezing=None, phases=None, displacement=None, modes=None):
    """Fidelity of the device's output Gaussian state (squeezed inputs
    through S) with a target Gaussian state on ``modes`` (default: all
    outputs)."""
    tc = np.asarray(target_cov, dtype=float)
    tm = np.zeros(tc.shape[0]) if target_means is None else np.asarray(target_means, dtype=float)

    def fom(t, S, **p):
        n_in = S.shape[1]
        st = _prepare(t, n_in, _named(squeezing, p), _named(phases, p), _named(displacement, p)).linear(S)
        if modes is not None:
            st = st.reduce(modes)
        return st.fidelity((tc, tm))

    return fom


def gate_fom(target, inputs, outputs, success_weight=0.0, log=False):
    """Post-selected (or heralded) linear-optical gate: photons enter in the
    occupation patterns ``inputs`` (one per logical input, length = the
    device's inputs, including ancilla photons), and the logical outputs are
    the patterns ``outputs`` (length = the device's outputs, including the
    herald pattern). Returns ``fom(tape, S)`` giving the process fidelity
    with ``target`` plus ``success_weight`` times the success probability
    (or ``log F + w log P`` with ``log=True``)."""
    target = np.asarray(target, dtype=complex)

    def fom(t, S, **p):
        G = t.transition_amplitudes(S, inputs, outputs)
        P, F = t.gate_figures(G, target)
        if log:
            return (F.log() + success_weight * P.log()).real if success_weight else F.log().real
        return F + success_weight * P if success_weight else F

    return fom
