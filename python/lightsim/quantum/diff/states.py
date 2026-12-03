"""States on a tape: Gaussian states (:class:`State`) and linear combinations
of Gaussians for non-Gaussian states (:class:`GaussSum`)."""

from __future__ import annotations

import warnings

import numpy as np

from .tape import GKP_SPACING, Var, _c2



PASSIVE = {"tol": 1e-6, "strict": False}


def set_passive_check(tol=1e-6, strict=False):
    """Matrices given to ``State.linear`` (device S-matrices) with a largest
    singular value above ``1 + tol`` raise ``ValueError`` (``strict=True``) or
    warn (``RuntimeWarning``, the default). Truncated or under-resolved
    simulations can produce such matrices; the figures of merit computed from
    them leave the physical range."""
    PASSIVE["tol"], PASSIVE["strict"] = float(tol), bool(strict)


def check_passive(T):
    s = np.linalg.svd(np.asarray(T), compute_uv=False)
    if s.size and s[0] > 1.0 + PASSIVE["tol"]:
        msg = (f"device matrix has a singular value {s[0]:.6f} > 1 (not passive): "
               "fidelities and probabilities computed from it are not physical")
        if PASSIVE["strict"]:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


class State:
    """A Gaussian state on a tape (``hbar = 2``, ``xxpp`` ordering, vacuum
    covariance = identity). Operations return new states; parameters may be
    numbers, arrays or Vars."""

    __slots__ = ("tape", "sid", "m")

    def __init__(self, tape, sid):
        self.tape = tape
        self.sid = sid
        self.m = tape._t.state_parts(sid)[0]

    def _s(self, sid):
        return State(self.tape, sid)

    def _r(self, x):
        return self.tape.lift(x).id

    @property
    def cov(self):
        return Var(self.tape, self.tape._t.state_parts(self.sid)[1])

    @property
    def means(self):
        return Var(self.tape, self.tape._t.state_parts(self.sid)[2])

    # operations
    def squeeze(self, mode, r, phi=0.0):
        return self._s(self.tape._t.squeeze(self.sid, mode, self._r(r), self._r(phi)))

    def two_mode_squeeze(self, i, j, r, phi=0.0):
        return self._s(self.tape._t.two_mode_squeeze(self.sid, i, j, self._r(r), self._r(phi)))

    def rotate(self, mode, theta):
        return self._s(self.tape._t.rotate(self.sid, mode, self._r(theta)))

    def displace(self, mode, alpha):
        return self._s(self.tape._t.displace(self.sid, mode, self._r(alpha)))

    def interferometer(self, modes, U):
        return self._s(self.tape._t.interferometer(self.sid, list(modes), self._r(U)))

    def beamsplitter(self, i, j, theta, phi=0.0):
        return self._s(self.tape._t.beamsplitter(self.sid, i, j, self._r(theta), self._r(phi)))

    def passive(self, modes, T, n_env=0.0):
        """Lossy k x k transfer matrix on ``modes`` (vacuum or thermal noise added)."""
        return self._s(self.tape._t.passive(self.sid, list(modes), self._r(T), float(n_env)))

    def linear(self, T, n_env=0.0):
        """Lossy rectangular matrix (outputs x this state's modes) on the
        whole state; the result has one mode per output. A matrix with a
        singular value above 1 is not passive (the loss noise ``1 - T T^H``
        would be negative): a warning, or an error after
        ``set_passive_check(strict=True)``."""
        tid = self._r(T)
        check_passive(self.tape._t.value(tid))
        return self._s(self.tape._t.linear(self.sid, tid, float(n_env)))

    def loss(self, mode, eta):
        return self._s(self.tape._t.loss(self.sid, mode, self._r(eta)))

    def add_noise(self, Y):
        return self._s(self.tape._t.add_noise(self.sid, self._r(Y)))

    def reduce(self, modes):
        return self._s(self.tape._t.reduce(self.sid, list(modes)))

    def homodyne(self, modes, angles, outcomes):
        """Condition on homodyne outcomes; returns ``(state, density)``."""
        y = self.tape.lift(np.asarray(outcomes, dtype=float).reshape(-1, 1) if not isinstance(outcomes, Var) else outcomes)
        s, p = self.tape._t.homodyne(self.sid, list(modes), [float(a) for a in angles], y.id)
        return self._s(s), Var(self.tape, p)

    def heterodyne(self, modes, alphas):
        """Condition on heterodyne outcomes; returns ``(state, density)``."""
        a = self.tape.lift(np.asarray(alphas, dtype=complex).reshape(-1, 1) if not isinstance(alphas, Var) else alphas)
        s, p = self.tape._t.heterodyne(self.sid, list(modes), a.id)
        return self._s(s), Var(self.tape, p)

    # figures
    def purity(self):
        return Var(self.tape, self.tape._t.purity(self.sid))

    def overlap(self, other):
        return Var(self.tape, self.tape._t.overlap(self.sid, self._other(other).sid))

    def fidelity(self, other):
        """Uhlmann fidelity with another state (a State or ``(cov, means)``)."""
        return Var(self.tape, self.tape._t.fidelity(self.sid, self._other(other).sid))

    def _other(self, other):
        if isinstance(other, State):
            return other
        cov, means = other
        return self.tape.state(cov, means)

    def mean_photons(self):
        return Var(self.tape, self.tape._t.mean_photons(self.sid))

    def quadrature_variance(self, mode, theta=0.0):
        return Var(self.tape, self.tape._t.quadrature_variance(self.sid, mode, float(theta)))

    def squeezing_db(self, mode, theta=0.0):
        return Var(self.tape, self.tape._t.squeezing_db(self.sid, mode, float(theta)))

    def bargmann(self, kind="dm"):
        """Bargmann triple ``(A, b, c)`` of the density matrix (``z = (ket, bra)``)
        or, with ``kind="ket"``, of the state vector of a pure state."""
        f = self.tape._t.bargmann_dm if kind == "dm" else self.tape._t.bargmann_ket
        return tuple(Var(self.tape, i) for i in f(self.sid))

    def pnr_probability(self, pattern):
        return Var(self.tape, self.tape._t.pnr_probability(self.sid, [int(k) for k in pattern]))

    def fock_ket(self, cutoffs):
        return Var(self.tape, self.tape._t.fock_ket(self.sid, [int(k) for k in cutoffs]))

    def fock_dm(self, cutoffs):
        return Var(self.tape, self.tape._t.fock_dm(self.sid, [int(k) for k in cutoffs]))

    def as_sum(self):
        """This Gaussian state as a one-term :class:`GaussSum`."""
        return GaussSum(self.tape, self.tape._t.sum_from_state(self.sid))

    def heralded(self, herald, target, signal_cutoffs, pure=False):
        """Herald photon numbers ``herald = {mode: n}`` and compare the other
        modes with ``target`` (flat state vector in the box ``signal_cutoffs``).
        Returns a dict with Vars ``probability`` (exact), ``fidelity`` and
        ``state`` (unnormalised), and ``pure``. ``pure=True`` uses the state
        vector: cheaper, but its gradient misses lossy directions (see the
        Rust documentation of ``diff::fock::heralded``)."""
        h = [(int(k), int(v)) for k, v in dict(herald).items()]
        d = self.tape._t.heralded(self.sid, h, _c2(np.asarray(target).reshape(-1)), [int(k) for k in signal_cutoffs], bool(pure))
        return {k: (Var(self.tape, v) if k != "pure" else v) for k, v in d.items()}


class GaussSum:
    """A state (or operator) as a linear combination of Gaussians with one
    shared covariance (cat states, squeezed cats, finite-energy GKP states).
    Gaussian channels, homodyne conditioning, overlaps, Wigner values,
    characteristic functions and exact binned GKP decoding are all
    differentiable."""

    __slots__ = ("tape", "gid", "m")

    def __init__(self, tape, gid):
        self.tape = tape
        self.gid = gid
        self.m = tape._t.sum_parts(gid)[0]

    def _g(self, gid):
        return GaussSum(self.tape, gid)

    def _r(self, x):
        return self.tape.lift(x).id

    def _op(self, name, ints=(), args=(), modes=None, n_env=0.0):
        return self._g(self.tape._t.sum_op(self.gid, name, list(ints), [self._r(a) for a in args], modes, float(n_env)))

    @property
    def terms(self):
        return self.tape._t.sum_terms(self.gid)

    @property
    def cov(self):
        return Var(self.tape, self.tape._t.sum_parts(self.gid)[1])

    @property
    def means(self):
        return Var(self.tape, self.tape._t.sum_parts(self.gid)[2])

    @property
    def logw(self):
        return Var(self.tape, self.tape._t.sum_parts(self.gid)[3])

    def squeeze(self, mode, r, phi=0.0):
        return self._op("squeeze", [mode], [r, phi])

    def two_mode_squeeze(self, i, j, r, phi=0.0):
        return self._op("two_mode_squeeze", [i, j], [r, phi])

    def rotate(self, mode, theta):
        return self._op("rotate", [mode], [theta])

    def beamsplitter(self, i, j, theta, phi=0.0):
        return self._op("beamsplitter", [i, j], [theta, phi])

    def loss(self, mode, eta):
        return self._op("loss", [mode], [eta])

    def displace(self, mode, alpha):
        return self._op("displace", [mode], [alpha])

    def interferometer(self, modes, U):
        return self._op("interferometer", [], [U], list(modes))

    def passive(self, modes, T, n_env=0.0):
        return self._op("passive", [], [T], list(modes), n_env)

    def linear(self, T, n_env=0.0):
        return self._op("linear", [], [T], None, n_env)

    def add_noise(self, Y):
        return self._op("add_noise", [], [Y])

    def channel(self, X, Y=None):
        """``V -> X V X^T + Y``, ``mu -> X mu`` on the quadratures."""
        return self._op("channel", [], [X] + ([] if Y is None else [Y]))

    def reduce(self, modes):
        return self._g(self.tape._t.sum_reduce(self.gid, list(modes)))

    def homodyne(self, modes, angles, outcomes):
        y = self.tape.lift(np.asarray(outcomes, dtype=float).reshape(-1, 1) if not isinstance(outcomes, Var) else outcomes)
        g, p = self.tape._t.sum_homodyne(self.gid, list(modes), [float(a) for a in angles], y.id)
        return self._g(g), Var(self.tape, p)

    def norm(self):
        return Var(self.tape, self.tape._t.sum_norm(self.gid))

    def overlap(self, other):
        """``Tr(rho sigma)``: the fidelity when either is pure."""
        return Var(self.tape, self.tape._t.sum_overlap(self.gid, other.gid))

    fidelity = overlap

    def wigner(self, points):
        """Wigner function at the columns of ``points`` (2n x P)."""
        return Var(self.tape, self.tape._t.sum_wigner(self.gid, np.asarray(points, float).reshape(2 * self.m, -1)))

    def expect_exp(self, ks):
        """``E[exp(i k . xi)]`` for the rows of ``ks`` (F x 2n)."""
        return Var(self.tape, self.tape._t.sum_expect_exp(self.gid, np.atleast_2d(np.asarray(ks, float))))

    def gkp_stabilizers(self, mode=0):
        return tuple(Var(self.tape, i) for i in self.tape._t.sum_gkp_stabilizers(self.gid, mode))

    def effective_squeezing_db(self, mode=0):
        return tuple(Var(self.tape, i) for i in self.tape._t.sum_effective_squeezing_db(self.gid, mode))

    def fock_dm(self, cutoffs):
        return Var(self.tape, self.tape._t.sum_fock_dm(self.gid, [int(c) for c in cutoffs]))

    def parity(self, forms, spacings=None, mmax=None):
        """Exact ``E[prod_j g(u_j / l_j)]``, ``u = forms @ xi``, ``g(s) = (-1)^round(s)``:
        ``(1 + E)/2`` is the probability that the GKP decoder returning
        ``sum_j round(u_j / l_j) mod 2`` gives 0."""
        f = np.atleast_2d(np.asarray(forms, float))
        sp = [GKP_SPACING] * f.shape[0] if spacings is None else [float(x) for x in spacings]
        return Var(self.tape, self.tape._t.sum_parity(self.gid, f, sp, mmax))

    def readout_plus(self, mode, basis="z", scale=1.0):
        """Probability that ideal binned readout of ``mode`` in basis x, y or z gives +1."""
        n = self.m
        c = np.zeros(2 * n)
        if basis == "z":
            c[mode] = 1.0
        elif basis == "x":
            c[mode + n] = 1.0
        elif basis == "y":
            c[mode], c[mode + n] = 1.0, -1.0
        else:
            raise ValueError("basis must be x, y or z")
        return (self.parity(c / scale) + 1.0) * 0.5
