"""The tape and its matrix variables (:class:`Tape`, :class:`Var`)."""

from __future__ import annotations

import numpy as np

from .. import _core

GKP_SPACING = _core.GKP_SPACING


def _c2(x):
    a = np.asarray(x, dtype=complex)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(-1, 1)
    elif a.ndim != 2:
        raise ValueError("arrays of at most two dimensions")
    return np.ascontiguousarray(a)


class Var:
    """A node of a :class:`Tape` (a complex matrix; scalars are 1 x 1)."""

    __slots__ = ("tape", "id")
    __array_ufunc__ = None  # numpy defers to Var's reflected operators (array @ Var, array * Var)

    def __init__(self, tape, i):
        self.tape = tape
        self.id = i

    # values
    @property
    def value(self):
        """Value as a complex 2-D array."""
        return self.tape._t.value(self.id)

    @property
    def shape(self):
        return self.tape._t.shape(self.id)

    def item(self):
        """Value of a scalar node as a complex number."""
        return complex(self.value[0, 0])

    def __float__(self):
        return float(self.item().real)

    def __repr__(self):
        return f"Var({self.id}, shape={self.shape})"

    def _new(self, i):
        return Var(self.tape, i)

    def _op(self, name):
        return self._new(self.tape._t.op1(name, self.id))

    # arithmetic
    def _is_scalar(self):
        return self.shape == (1, 1)

    def __add__(self, o):
        if isinstance(o, Var):
            return self._new(self.tape._t.add(self.id, o.id))
        k = np.asarray(o, dtype=complex)
        k = np.full(self.shape, complex(k)) if k.ndim == 0 else k.reshape(self.shape)
        return self._new(self.tape._t.add_const(self.id, np.ascontiguousarray(k)))

    __radd__ = __add__

    def __neg__(self):
        return self._op("neg")

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Var):
            if o._is_scalar() and not self._is_scalar():
                return self._new(self.tape._t.smul(o.id, self.id))
            if self._is_scalar() and not o._is_scalar():
                return self._new(self.tape._t.smul(self.id, o.id))
            return self._new(self.tape._t.hadamard(self.id, o.id))
        if np.ndim(o) == 0:
            return self._new(self.tape._t.scale(self.id, complex(o)))
        return self._new(self.tape._t.hadamard_const(self.id, _c2(o)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Var):
            return self._new(self.tape._t.div(self.id, o.id))
        return self * (1.0 / complex(o))

    def __rtruediv__(self, o):
        return self._op("recip") * o

    def __matmul__(self, o):
        if isinstance(o, Var):
            return self._new(self.tape._t.mul(self.id, o.id))
        return self._new(self.tape._t.rmul_const(self.id, _c2(o)))

    def __rmatmul__(self, o):
        return self._new(self.tape._t.lmul_const(_c2(o), self.id))

    def __pow__(self, p):
        return self._new(self.tape._t.powf(self.id, float(p)))

    # element-wise and matrix functions
    @property
    def T(self):
        return self._op("transpose")

    @property
    def H(self):
        return self._op("adjoint")

    def conj(self):
        return self._op("conj")

    @property
    def real(self):
        return self._op("re")

    @property
    def imag(self):
        return self._op("im")

    def abs2(self):
        return self._op("abs2")

    def sum(self):
        return self._op("sum")

    def trace(self):
        return self._op("trace")

    def exp(self):
        return self._op("exp")

    def log(self):
        return self._op("ln")

    def sqrt(self):
        return self._op("sqrt")

    def sin(self):
        return self._op("sin")

    def cos(self):
        return self._op("cos")

    def diag(self):
        return self._op("diag")

    def inv(self):
        return self._new(self.tape._t.inverse(self.id))

    def logdet(self):
        return self._new(self.tape._t.logdet(self.id))

    def sqrtm(self):
        return self._new(self.tape._t.sqrtm(self.id))

    def reshape(self, rows, cols):
        return self._new(self.tape._t.reshape(self.id, int(rows), int(cols)))

    def take(self, flat):
        """Entries at flat row-major positions, as a column."""
        return self._new(self.tape._t.take(self.id, [int(i) for i in flat]))

    def gather(self, rows, cols):
        return self._new(self.tape._t.gather(self.id, [int(i) for i in rows], [int(i) for i in cols]))


class Tape:
    """Reverse-mode tape (Rust). Inputs are created with :meth:`var`; the
    gradient of a real scalar with respect to them comes from :meth:`grad`."""

    def __init__(self):
        self._t = _core.Tape()
        self._shapes = {}

    def __len__(self):
        return len(self._t)

    def var(self, x):
        """An input node from a number or a 1-D/2-D array (gradients come
        back in the same shape)."""
        if isinstance(x, Var):
            return x
        a = np.asarray(x)
        v = Var(self, self._t.var(_c2(a)))
        self._shapes[v.id] = a.shape
        return v

    def lift(self, x):
        return x if isinstance(x, Var) else self.var(x)

    def _shape_back(self, i, g):
        shp = self._shapes.get(i)
        if shp is None:
            return g
        if shp == ():
            return complex(g[0, 0])
        return g.reshape(shp)

    def grad(self, out, wrt):
        """Gradients of ``Re(out)`` (a scalar) with respect to the nodes in
        ``wrt`` (a Var or a list), each in its input's shape."""
        single = isinstance(wrt, Var)
        ws = [wrt] if single else list(wrt)
        gs = self._t.grad(out.id, [w.id for w in ws])
        gs = [self._shape_back(w.id, g) for w, g in zip(ws, gs)]
        return gs[0] if single else gs

    def vjp(self, seeds, wrt):
        """Vector-Jacobian product: gradients of ``sum Re <seed, output>``;
        ``seeds`` maps output Vars to arrays of their shape."""
        ws = list(wrt)
        gs = self._t.backward([(v.id, _c2(s)) for v, s in seeds.items()], [w.id for w in ws])
        return [self._shape_back(w.id, g) for w, g in zip(ws, gs)]

    # Gaussian states
    def vacuum(self, m):
        return State(self, self._t.vacuum(int(m)))

    def state(self, cov, means):
        """A state from a covariance (2m x 2m) and means (2m), arrays or Vars."""
        c = self.lift(cov)
        d = self.lift(np.asarray(means).reshape(-1, 1) if not isinstance(means, Var) else means)
        return State(self, self._t.state(c.id, d.id))

    # non-Gaussian states as sums of Gaussians
    def cat(self, alpha, phi=0.0):
        """Cat state ``N(|alpha> + e^{i phi}|-alpha>)`` (``phi = 0`` even, ``pi`` odd)."""
        return GaussSum(self, self._t.sum_cat(self.lift(alpha).id, self.lift(phi).id))

    def squeezed_cat(self, alpha, phi, r, angle=0.0):
        return self.cat(alpha, phi).squeeze(0, r, angle)

    def gkp(self, theta=0.0, phi=0.0, delta=0.3, db=None):
        """Finite-energy square GKP state ``cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>``
        (``delta``: peak width and envelope; or ``db = -10 log10(delta^2)``).
        ``theta = pi/2, phi = pi/4`` is the magic state ``T|+>``."""
        if db is not None:
            delta = 10 ** (-db / 20)
        return GaussSum(self, self._t.sum_gkp(float(theta), float(phi), float(delta)))

    def coherent_sum(self, alphas):
        """Coherent state on ``len(alphas)`` modes as a one-term sum."""
        return GaussSum(self, self._t.sum_coherent([complex(a) for a in alphas]))

    def kets(self, alphas, amps, sym=None):
        """``S sum_j a_j |alpha_j>`` (``alphas``: modes x kets)."""
        a = self.lift(np.asarray(alphas, dtype=complex).reshape(np.shape(alphas)[0] if np.ndim(alphas) > 1 else 1, -1) if not isinstance(alphas, Var) else alphas)
        w = self.lift(np.asarray(amps, dtype=complex).reshape(-1, 1) if not isinstance(amps, Var) else amps)
        s = None if sym is None else self.lift(sym).id
        return GaussSum(self, self._t.sum_from_kets(a.id, w.id, s))

    def tensor(self, *sums):
        out = sums[0]
        for g in sums[1:]:
            out = GaussSum(self, self._t.sum_tensor(out.gid, g.gid))
        return out

    def parity_gaussian(self, sigma, spacings, mmax=None):
        """Model ``E[prod_j g(e_j / l_j)]`` for Gaussian noise ``e ~ N(0, sigma)``."""
        return Var(self, self._t.parity_gaussian(self.lift(sigma).id, [float(x) for x in spacings], mmax))

    def model_noise(self, forms, X, Y, X0, sigma_in, sigma_env):
        """Noise covariance of the forms in the GKP noise model (see the Rust docs)."""
        return Var(self, self._t.model_noise(np.asarray(forms, float), self.lift(X).id, self.lift(Y).id,
                                             np.asarray(X0, float), self.lift(sigma_in).id, self.lift(sigma_env).id))

    def realify(self, T):
        """Real quadrature matrix ``[[Re T, -Im T], [Im T, Re T]]`` (xxpp) of a complex matrix."""
        return Var(self, self._t.realify(self.lift(T).id))

    def blocks(self, grid):
        """Block matrix from a grid of Vars or arrays."""
        return Var(self, self._t.blocks([[self.lift(b).id for b in row] for row in grid]))

    # GKP noise -> qubit Pauli errors -> distillation
    def flip_probability(self, s2):
        """Logical flip probability of one GKP quadrature with Gaussian noise of variance ``s2``."""
        e = self.parity_gaussian(self.lift(s2).reshape(1, 1), [GKP_SPACING])
        return (1.0 - e) * 0.5

    def pair_pauli_rates(self, sigma):
        """Joint flip probabilities of two GKP quadratures with Gaussian noise of
        covariance ``sigma`` (2 x 2): a (3, 1) Var with P(first only), P(second
        only), P(both) (a CNOT's X or Z channel on (control, target))."""
        sg = self.lift(sigma)
        e1 = self.parity_gaussian(sg.gather([0], [0]), [GKP_SPACING])
        e2 = self.parity_gaussian(sg.gather([1], [1]), [GKP_SPACING])
        e12 = self.parity_gaussian(sg, [GKP_SPACING, GKP_SPACING])
        p10 = (1.0 - e1 + e2 - e12) * 0.25
        p01 = (1.0 + e1 - e2 - e12) * 0.25
        p11 = (1.0 - e1 - e2 + e12) * 0.25
        return self.blocks([[p10], [p01], [p11]])

    def distill(self, rates, protocol="15-to-1"):
        """(acceptance, output error) of a distillation protocol for the flat
        rate vector (t, prep, meas, cnot_x x3, cnot_z x3), with exact gradients."""
        a, e = self._t.distill(self.lift(rates).id, protocol)
        return Var(self, a), Var(self, e)

    # Fock-space operations
    def recurrence(self, A, b, c, cutoffs):
        """Fock amplitudes of ``c exp(z^T A z / 2 + b^T z)`` (flat, row-major)."""
        A, b, c = self.lift(A), self.lift(b), self.lift(c)
        return Var(self, self._t.recurrence(A.id, b.id, c.id, [int(k) for k in cutoffs]))

    def permanent(self, a):
        return Var(self, self._t.permanent(self.lift(a).id))

    def loop_hafnian(self, a):
        return Var(self, self._t.loop_hafnian(self.lift(a).id))

    def transition_amplitudes(self, T, inputs, outputs):
        """``<out|U|in>`` for photons through a lossy matrix T (outputs x inputs)."""
        T = self.lift(T)
        return Var(self, self._t.transition_amplitudes(T.id, [list(map(int, x)) for x in inputs], [list(map(int, x)) for x in outputs]))

    def gate_figures(self, G, target):
        """``(success probability, process fidelity)`` of a post-selected gate
        with logical amplitude matrix G against a target unitary."""
        s, f = self._t.gate_figures(self.lift(G).id, _c2(target))
        return Var(self, s), Var(self, f)


def use_gpu(device=0, min_amplitudes=1_000_000):
    """Evaluate the large Fock recurrences of the differentiable layer (heralded
    states through density matrices) on GPU ``device``: an integer (a CUDA
    device in CUDA builds, else the n-th GPU of the portable backend),
    ``"cuda:N"``, ``"vulkan:N"`` or ``"metal:N"`` (builds with the ``cuda`` or
    ``wgpu`` feature); ``device=None`` returns to the CPU. Values and gradients
    are the same to round-off (double-single arithmetic on GPUs without double
    precision); only the entries the figure of merit needs leave the GPU."""
    if not (getattr(_core, "has_cuda", False) or getattr(_core, "has_wgpu", False)):
        raise RuntimeError("this build of lightsim.quantum has no GPU support (features cuda or wgpu)")
    _core.diff_use_gpu(device, int(min_amplitudes))



# The states wrap tape results and the tape constructs states: imported last.
from .states import GaussSum, State  # noqa: E402
