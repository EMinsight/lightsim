"""Mesh report and adaptive mesh refinement.

``Simulation.mesh_report()`` returns a :class:`MeshReport`;
``Simulation.run_adaptive(outputs, ...)`` (or :func:`adapt`) refines a
geometry mesh until the outputs converge. The mesher itself is native
(``lightsim_core::mesh``); :func:`lightsim.GeometryMesh` describes its rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Sequence

_AXES = "xyz"


class MeshReport:
    """What a mesh is made of (nothing is run).

    Attributes: ``mesh_type``, ``cells`` (region) and ``cells_total`` (with
    the absorbing layers), ``dt`` (s), ``min_step`` (m) with
    ``min_step_axis``, ``min_step_at`` and ``min_step_reason`` (the rule
    behind the smallest cell), ``worst_grading`` (largest ratio of
    neighbouring cells), ``memory_bytes`` (approximate memory of the update),
    ``run_steps`` (time steps of ``run_time``), ``dt_without_smallest`` and
    ``speedup_without_smallest`` (the step, and the gain in steps, if the
    smallest cells along the limiting axis were the next size up),
    ``time_step_rule`` (the rule that set the step) and ``time_step_note``
    (why an opt-in rule gave way to the default), ``dt_smallest``,
    ``dt_graded`` and ``dt_media`` (the step of each rule with the Courant
    factor, before the limits of poles and sheets),
    ``min_step_guard`` and ``axes``: one dict per axis with ``nodes``,
    ``cells``, ``min_step``, ``max_step``, ``worst_grading`` and
    ``cell_reason`` (per cell, an index into ``reasons``, a list of dicts
    with ``rule`` and ``detail``).

    ``print(report)`` gives a summary; :meth:`plot` draws the cells.
    """

    def __init__(self, data: dict):
        self.data = data
        self.text = data.pop("text", "")
        for k, v in data.items():
            # (the run's step count is `run_steps`: `steps` is a method)
            setattr(self, "run_steps" if k == "steps" else k, v)

    @classmethod
    def of(cls, sim) -> "MeshReport":
        """The report of ``sim``'s mesh (the same as ``sim.mesh_report()``)."""
        from . import _core

        return cls(json.loads(_core.mesh_report(sim.to_json())))

    def __str__(self) -> str:
        return self.text

    __repr__ = __str__

    def nodes(self, axis) -> "list[float]":
        """Node coordinates (m) of the region along ``axis`` (0/1/2 or x/y/z)."""
        a = _AXES.index(axis) if isinstance(axis, str) else int(axis)
        return self.axes[a]["nodes"]

    def steps(self, axis):
        """``(centres, sizes, rules)`` of the cells along ``axis``: cell centres
        (m), cell sizes (m) and the rule that set each cell."""
        import numpy as np

        a = _AXES.index(axis) if isinstance(axis, str) else int(axis)
        n = np.asarray(self.axes[a]["nodes"])
        rules = [self.reasons[i]["rule"] for i in self.axes[a]["cell_reason"]]
        return 0.5 * (n[1:] + n[:-1]), np.diff(n), rules

    def plot(self, axes: Sequence = "xyz", ax=None, unit: float = 1e-6):
        """Cell size against position along each axis, one marker colour per
        rule (wavelength, feature, metal edge, snap, ...). ``unit`` scales
        both axes (default micrometres). Returns the matplotlib axes."""
        import matplotlib.pyplot as plt

        names = [a for a in axes]
        if ax is None:
            _, ax = plt.subplots(len(names), 1, figsize=(7, 2.2 * len(names)), squeeze=False)
            ax = ax[:, 0]
        elif not isinstance(ax, (list, tuple)) and not hasattr(ax, "__len__"):
            ax = [ax]
        colours = {}
        for k, a in enumerate(names):
            x, h, rules = self.steps(a)
            for r in sorted(set(rules)):
                sel = [i for i, q in enumerate(rules) if q == r]
                if r not in colours:
                    colours[r] = f"C{len(colours) % 10}"
                ax[k].plot(x[sel] / unit, h[sel] / unit, ".", ms=3, color=colours[r], label=r)
            ax[k].set_ylabel(f"d{a}")
            ax[k].set_yscale("log")
            ax[k].legend(fontsize=7, loc="upper right")
        ax[-1].set_xlabel("position")
        return ax


@dataclass
class AdaptResult:
    """What :func:`adapt` returns.

    ``passes``: one dict per pass with ``cells``, ``cells_total``,
    ``min_step``, ``dt``, ``seconds``, ``outputs``, ``change`` (relative
    change from the previous pass), ``error_estimate`` (extrapolated relative
    error) and ``refined`` (the ranges added after it). ``mesh``: the final
    geometry mesh (a mesh dict, reusable). ``results``: the results of the
    last pass. ``converged``, ``stopped`` (why the loop ended).
    """

    passes: list
    mesh: dict
    results: object
    converged: bool
    stopped: str
    indicator: str = "restriction"
    simulation: object = field(default=None, repr=False)

    @property
    def outputs(self):
        """The outputs of the last pass."""
        return self.passes[-1]["outputs"]

    @property
    def error_estimate(self):
        """The estimated relative error of the last pass (``None`` after a
        single pass)."""
        return self.passes[-1]["error_estimate"]

    def table(self) -> str:
        """The passes as a text table."""
        rows = ["pass  cells        smallest (m)   dt (s)       steps      cell-steps   run (s)    change      error est."]
        for p in self.passes:
            f = lambda v: "-" if v is None else f"{v:.3e}"  # noqa: E731
            idx = f"{p['index']}c" if p.get("check") else str(p["index"])
            rows.append(f"{idx:<5} {p['cells']:<12} {p['min_step']:<14.4e} {p['dt']:<12.4e} {p['steps']:<10} {p['cell_steps']:<12.3e} {p['seconds']:<10.2f} {f(p['change']):<11} {f(p['error_estimate'])}")
        rows.append(("converged" if self.converged else "not converged") + f" ({self.stopped}); c: a check pass (uniform refinement)")
        return "\n".join(rows)

    def __str__(self) -> str:
        return self.table()


def adapt(
    sim,
    outputs: Callable,
    tolerance: float = 0.01,
    max_passes: int = 6,
    max_cells: int | None = None,
    max_cell_steps: float | None = None,
    max_seconds: float | None = None,
    indicator: str = "restriction",
    fraction: float = 0.5,
    factor: float = 0.5,
    freq: float | None = None,
    start_steps: float | None = None,
    min_growth: float = 0.25,
    axes: str = "xyz",
    check_factor: float | None = 1.5,
    ringdown: bool = False,
    device: str = "auto",
    verbose: bool = False,
) -> AdaptResult:
    """Run ``sim`` with error-driven mesh refinement.

    Starting from the simulation's geometry mesh (an :func:`AutoMesh` is
    converted to a :func:`GeometryMesh` with the same settings), each pass
    runs the simulation, evaluates ``outputs(results)`` (a callable returning
    a float or a sequence of floats: S-parameters as magnitudes, a resonance
    frequency, a flux, ...), and until their estimated error is below
    ``tolerance`` (relative, largest over the outputs), estimates the error
    of each range of mesh lines and refines where it is largest.

    The error estimate of a pass comes from the change of the outputs since
    the previous pass, scaled up by Richardson's rule for a second-order
    scheme (the change divided by ``g**(2/m) - 1``, ``g`` the growth of the
    cell count and ``m`` the number of axes refined) or by the geometric
    tail of two successive changes, whichever is larger. Every pass adds at
    least ``min_growth`` (25 %) cells. When that estimate falls below
    ``tolerance``, a check pass confirms it: the mesh is refined everywhere
    by ``check_factor`` (1.5; every size its rules ask for divided by it) and
    run once more, and the change between the two divided by
    ``check_factor - 1`` (the error of the finer run for a scheme of first
    order or better) decides. Refinement guided by the fields can leave alone
    what limits the accuracy (the treatment of a face, a staircased edge);
    the outputs then stop changing while the error stays, which only a
    refinement of everything shows. If the check fails, the loop goes on
    from the refined mesh. ``check_factor=None`` skips the check.

    Where to refine comes from the electric and magnetic fields at ``freq`` (default the
    centre frequency of the first source) over the region, which an extra
    monitor records. ``indicator="restriction"`` (default) takes the
    difference between the field and its interpolation from the neighbouring
    lines, divided by the spacing (the density of the dispersion error of the
    scheme); ``"jump"`` the change of the field across each cell times the
    cell; both use the components tangential to the planes normal to each
    axis, weighted by the permittivity or permeability of their medium (the
    energy norm), and leave out stencils that cross from one medium to
    another (there they would measure the field's jump at the interface).
    The cells with the largest estimates, up to ``fraction`` of the total,
    get ``factor`` times their size; the mesh grades their neighbours.

    ``ringdown=True`` takes that field from after the sources end: use it
    when the outputs are resonances (frequencies, Q factors), which do not
    depend on how the modes were excited. Over the whole run the field also
    holds the near field of the sources (a dipole's grows without bound at
    the dipole) and what they radiate straight into the absorbing layers,
    which then attract the refinement. Leave it off for driven outputs
    (transmission, S-parameters).

    Budgets: ``max_passes``, ``max_cells`` (no pass beyond this many cells
    in the region), ``max_cell_steps`` (no pass beyond this many cells times
    time steps: shrinking the smallest cell shrinks the time step, so cost
    grows faster than the cell count), ``max_seconds`` (total run time).
    Each pass first refines without going below the smallest cell each axis
    already has, so the time step stays; only when that cannot reach
    ``min_growth`` does it refine further and shrink the step. ``start_steps`` sets
    the cells per wavelength of the first pass (a coarse start). ``axes``
    limits the refinement to some axes (``"y"``, ``"xz"``); no cell is
    refined below the guard of the starting mesh (``min_step`` of
    :func:`GeometryMesh`, by default the finest wavelength step / 50).

    Returns an :class:`AdaptResult`; ``print`` it for the table of passes.
    The final mesh (``result.mesh``) can be reused for related runs.
    """
    from . import _core
    from .spec import Results

    if isinstance(outputs, str) or (isinstance(outputs, Sequence) and all(isinstance(o, str) for o in outputs)):
        names = [outputs] if isinstance(outputs, str) else list(outputs)
        for n in names:
            if not n.startswith("flux:"):
                raise ValueError(f"output '{n}': give a callable, or monitor names as flux:NAME")
        outputs = lambda r: [float(v) for n in names for v in r.flux(n[5:])]  # noqa: E731

    def call(raw, spec_json):
        v = outputs(Results(raw))
        try:
            return [float(x) for x in v]
        except TypeError:
            return [float(v)]

    opts = {
        "tolerance": tolerance,
        "max_passes": max_passes,
        "max_cells": max_cells,
        "max_cell_steps": max_cell_steps,
        "max_seconds": max_seconds,
        "indicator": indicator,
        "fraction": fraction,
        "factor": factor,
        "freq": freq,
        "start_steps": start_steps,
        "min_growth": min_growth,
        "axes": [c in axes for c in "xyz"],
        "check_factor": check_factor,
        "ringdown": bool(ringdown),
    }

    def log(j):
        if verbose:
            p = json.loads(j)
            ch = "-" if p["change"] is None else f"{p['change']:.3e}"
            est = "-" if p["error_estimate"] is None else f"{p['error_estimate']:.3e}"
            kind = " (check)" if p.get("check") else ""
            print(f"pass {p['index']}{kind}: {p['cells']} cells, smallest {p['min_step']:.3e} m, {p['seconds']:.2f} s, change {ch}, estimate {est}", flush=True)

    hist, raw = _core.adapt(sim.to_json(), call, json.dumps(opts), device, log)
    h = json.loads(hist)
    mesh = dict(h["mesh"])
    mesh["type"] = "geometry"
    return AdaptResult(passes=h["passes"], mesh=mesh, results=Results(raw) if raw else None, converged=h["converged"], stopped=h["stopped"], indicator=h["indicator"], simulation=sim)
