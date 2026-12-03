"""Differentiable quantum optics: figures of merit of quantum circuits with
exact reverse-mode gradients, computed in the Rust core.

A :class:`Tape` records operations on complex matrices; :class:`State` is a
Gaussian state on it (covariance and means). Every quantity built from them
is a :class:`Var`, and :meth:`Tape.grad` returns the gradient of a real scalar
with respect to any input in lightsim's convention,

    g = dL/dRe(x) + i dL/dIm(x)      (dL = Re(conj(g) dx)),

which is what ``lightsim.invdes`` expects from an objective. For a real input
``dL/dx = g.real``.

Turning a figure of merit into a lightsim objective::

    import lightsim.quantum as lq

    def fom(t, S):                       # S: the device's outputs x inputs matrix at one frequency
        st = t.vacuum(2).squeeze(0, 0.8).squeeze(1, -0.8)
        st = st.linear(S)                # lossy, rectangular S allowed
        return st.fidelity(target)       # a real scalar Var, to maximise

    objective = lq.diff.objective(fom)   # objective(S[m, n, k]) -> (value, g)
    inv = lightsim.invdes.InverseDesign(problem, design, objective=objective)

:func:`heralded_state_fom`, :func:`gaussian_state_fom` and :func:`gate_fom`
build common figures of merit.
"""


from __future__ import annotations

from .factory import (  # noqa: F401
    SUM_T,
    SUM_X0,
    IDEAL_BLOCKS,
    align_phases,
    factory_passive,
    factory_passive_objective,
    factory_passive_rates,
    first_order_weights,
    ideal_coupler,
    measured_squeezer_channel,
    passive_sum_channel,
    distill_analyse,
    distill_counts,
    distill_monte_carlo,
    gkp_pauli_error,
    sum_gate_channel,
    sum_gate_ideal,
    uniform_rates,
)
from .objectives import (  # noqa: F401
    best_rotation,
    fock_vector,
    gate_fom,
    gaussian_state_fom,
    heralded_state_fom,
    objective,
    value_and_grad,
)
from .states import GaussSum, State, set_passive_check  # noqa: F401
from .tape import GKP_SPACING, Tape, Var, use_gpu  # noqa: F401

__all__ = [
    "Tape",
    "Var",
    "State",
    "value_and_grad",
    "objective",
    "heralded_state_fom",
    "gaussian_state_fom",
    "gate_fom",
    "fock_vector",
    "best_rotation",
    "use_gpu",
    "GaussSum",
    "set_passive_check",
    "distill_counts",
    "distill_analyse",
    "distill_monte_carlo",
    "uniform_rates",
    "sum_gate_channel",
    "sum_gate_ideal",
    "factory_passive",
    "factory_passive_objective",
    "factory_passive_rates",
    "first_order_weights",
    "IDEAL_BLOCKS",
    "align_phases",
    "passive_sum_channel",
    "measured_squeezer_channel",
    "ideal_coupler",
    "GKP_SPACING",
    "gkp_pauli_error",
]

