"""Fabrication variability: Monte Carlo over process spreads and tiny defects.

Global process variations per sample (:class:`Variation`): width bias
(over- and under-etch as a polygon offset, exact at corners and around
holes), layer thickness, partial-etch depth, sidewall angle, overlay
between levels, material index. Defaults come from a kit's published
tolerances (:func:`from_tolerances`). Local defects
(:mod:`~lightsim.variability.defects`): line-edge roughness, particles,
voids, residue, missing and merged elements of arrays.

Sampling: plain Monte Carlo, Latin hypercube, Sobol, corners; reproducible
seeds. Execution in batches through :func:`lightsim.run_many` (CPU cores,
CUDA cards, the Vulkan/Metal backend), streaming statistics, yield against
a spec with its interval, sensitivities, a stopping rule and resumable
runs::

    import lightsim.pdk as lp
    import lightsim.variability as lv

    pdk = lp.load("my_kit")
    fab = lv.Fabrication(pdk, lv.from_tolerances(pdk.tolerances),
                         [lv.LineEdgeRoughness(2e-9, 50e-9)])
    ev = lv.SParameterEvaluator(fab, "mmi.gds", "ports.csv", metric, device="cuda:0", is_3d=True)
    res = lv.MonteCarlo(fab, method="sobol", seed=1).run(ev, n=256, spec=lambda m: m["il_db"] < 0.5)
    res.yield_, res.yield_interval(), res.summary("il_db"), res.sensitivities("il_db")
"""

from .defects import LineEdgeRoughness, MergedElements, MissingElements, Particles, autocorrelation, rough_profile
from .fabrication import Fabrication
from .montecarlo import MonteCarlo, MonteCarloResult, RunningStats, SParameterEvaluator, StoppingRule, per_sample, sensitivities, wilson
from .sampling import KINDS, Sample, Variation, corners, from_tolerances, sample, unit_points

__all__ = [
    "KINDS",
    "Fabrication",
    "LineEdgeRoughness",
    "MergedElements",
    "MissingElements",
    "MonteCarlo",
    "MonteCarloResult",
    "Particles",
    "RunningStats",
    "SParameterEvaluator",
    "Sample",
    "StoppingRule",
    "Variation",
    "autocorrelation",
    "corners",
    "from_tolerances",
    "per_sample",
    "rough_profile",
    "sample",
    "sensitivities",
    "unit_points",
    "wilson",
]
