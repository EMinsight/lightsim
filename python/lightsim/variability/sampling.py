"""Process parameters and how they are sampled: plain Monte Carlo, Latin
hypercube, Sobol sequences and corners."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["KINDS", "Sample", "Variation", "corners", "from_tolerances", "sample"]

# what a variation acts on: the level (or material) it names, units in brackets
KINDS = {
    "width": "fabricated line width of a level's features (um; each edge moves by half)",
    "thickness": "thickness of a level (um)",
    "etch_depth": "partial etch depth over a level: the level gets thinner as it grows (um)",
    "sidewall_angle": "sidewall angle of a level (degrees)",
    "overlay_x": "shift of a level in x (um)",
    "overlay_y": "shift of a level in y (um)",
    "index": "refractive index of a material",
}


@dataclass(frozen=True)
class Variation:
    """One random process parameter: ``kind`` (see :data:`KINDS`) of
    ``target`` (a level name; a material name for ``index``), with standard
    deviation ``sigma`` around ``mean``.

    ``distribution``: ``"normal"`` or ``"uniform"`` (of the same standard
    deviation, half-width sigma * sqrt(3)).
    """

    kind: str
    target: str
    sigma: float
    mean: float = 0.0
    distribution: str = "normal"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown variation kind {self.kind!r}; known: {', '.join(KINDS)}")
        if self.distribution not in ("normal", "uniform"):
            raise ValueError("distribution must be 'normal' or 'uniform'")
        if not self.sigma >= 0:
            raise ValueError("sigma must be >= 0")

    @property
    def name(self) -> str:
        """``kind:target``, the key of the sampled value."""
        return f"{self.kind}:{self.target}"

    def value(self, u):
        """The value at the uniform variate ``u`` in (0, 1)."""
        u = np.asarray(u, dtype=float)
        if self.distribution == "uniform":
            return self.mean + self.sigma * math.sqrt(3.0) * (2.0 * u - 1.0)
        from scipy.special import ndtri

        return self.mean + self.sigma * ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def from_tolerances(tolerances, scale: float = 1.0) -> list[Variation]:
    """The variations a kit's :class:`~lightsim.layout.Tolerances` publish
    (normal, zero mean, ``scale`` times the published sigma; overlay as x
    and y). Fields the kit leaves empty give none: nothing is made up."""
    if tolerances is None or tolerances.is_empty():
        warnings.warn("the kit publishes no process tolerances: no variations; give them yourself (Variation(kind, level, sigma))", stacklevel=2)
        return []
    out = []
    for kind in ("width", "thickness", "etch_depth", "sidewall_angle", "index"):
        for target, s in getattr(tolerances, kind).items():
            out.append(Variation(kind, target, scale * float(s)))
    for target, s in tolerances.overlay.items():
        out += [Variation("overlay_x", target, scale * float(s)), Variation("overlay_y", target, scale * float(s))]
    return out


@dataclass
class Sample:
    """One fabricated device: its number, the process values (``{"width:core":
    0.012, ...}``) and the seed of its local defects."""

    index: int
    values: dict = field(default_factory=dict)
    seed: int = 0

    def to_dict(self) -> dict:
        """The sample as JSON-ready numbers."""
        return {"index": int(self.index), "values": {k: float(v) for k, v in self.values.items()}, "seed": int(self.seed)}


def _seed_of(seed: int, index: int) -> int:
    """The defect seed of sample ``index``: independent of the method, of
    how many samples are drawn and of where they run."""
    return int(np.random.SeedSequence([int(seed), int(index)]).generate_state(1, dtype=np.uint32)[0])


def unit_points(method: str, n: int, d: int, seed: int = 0) -> np.ndarray:
    """``n`` points in (0, 1)^d: ``"mc"`` (independent), ``"lhs"`` (Latin
    hypercube: each variable's range cut into n strata, one point in each),
    ``"sobol"`` (scrambled Sobol sequence; best with n a power of 2)."""
    if d == 0:
        return np.zeros((n, 0))
    if method == "mc":
        return np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EED])).random((n, d))
    from scipy.stats import qmc

    if method == "lhs":
        return qmc.LatinHypercube(d, seed=np.random.default_rng(int(seed))).random(n)
    if method == "sobol":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # balance warnings for n not a power of 2
            return qmc.Sobol(d, scramble=True, seed=np.random.default_rng(int(seed))).random(n)
    raise ValueError("method must be 'mc', 'lhs' or 'sobol'")


def sample(variations, n: int, method: str = "sobol", seed: int = 0, start: int = 0) -> list[Sample]:
    """Samples ``start`` to ``start + n - 1`` of the process ``variations``.

    The same ``(variations, method, seed)`` give the same samples, whatever
    the machine; for ``"mc"`` and ``"sobol"`` sample ``i`` does not depend on
    how many are drawn, so a run can be extended. A Latin hypercube is
    stratified over the ``start + n`` points drawn together.
    """
    vs = list(variations)
    U = unit_points(method, start + n, len(vs), seed)[start:]
    out = []
    for i, u in enumerate(U, start=start):
        out.append(Sample(i, {v.name: float(v.value(u[j])) for j, v in enumerate(vs)}, _seed_of(seed, i)))
    return out


def corners(variations, k: float = 3.0, mode: str = "axial", seed: int = 0) -> list[Sample]:
    """Process corners at ``mean +- k sigma``: ``"axial"`` (one variable at a
    time, 2d samples after the nominal one) or ``"all"`` (all 2^d sign
    combinations). Sample 0 is the nominal process in both."""
    vs = list(variations)
    nominal = {v.name: v.mean for v in vs}
    rows = [dict(nominal)]
    if mode == "axial":
        for v in vs:
            for s in (-1, 1):
                rows.append({**nominal, v.name: v.mean + s * k * v.sigma})
    elif mode == "all":
        import itertools

        if len(vs) > 16:
            raise ValueError("mode='all' with more than 16 variations")
        for signs in itertools.product((-1, 1), repeat=len(vs)):
            rows.append({v.name: v.mean + s * k * v.sigma for v, s in zip(vs, signs)})
    else:
        raise ValueError("mode must be 'axial' or 'all'")
    return [Sample(i, r, _seed_of(seed, i)) for i, r in enumerate(rows)]
