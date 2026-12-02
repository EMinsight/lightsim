"""Monte Carlo over fabrication: run samples in batches, keep streaming
statistics, stop when they are precise enough, resume from a checkpoint."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sampling import Sample, corners, sample

__all__ = ["MonteCarlo", "MonteCarloResult", "RunningStats", "SParameterEvaluator", "StoppingRule", "per_sample", "sensitivities"]


class RunningStats:
    """Streaming mean and variance (Welford) of one metric, with its values
    kept for percentiles."""

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self._m2 = 0.0
        self.values: list[float] = []

    def add(self, x: float) -> None:
        """Add one value."""
        x = float(x)
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self._m2 += d * (x - self.mean)
        self.values.append(x)

    @property
    def std(self) -> float:
        """Sample standard deviation."""
        return math.sqrt(self._m2 / (self.n - 1)) if self.n > 1 else float("nan")

    @property
    def stderr(self) -> float:
        """Standard error of the mean (for plain Monte Carlo; quasi-random
        samples converge faster, so it is an upper estimate for them)."""
        return self.std / math.sqrt(self.n) if self.n > 1 else float("nan")

    def percentile(self, q):
        """Percentile(s) ``q`` (0 to 100) of the values."""
        return np.percentile(self.values, q)

    def summary(self) -> dict:
        """n, mean, std, stderr, min, p05, median, p95, max."""
        v = np.asarray(self.values)
        return {"n": self.n, "mean": self.mean, "std": self.std, "stderr": self.stderr, "min": float(v.min()), "p05": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion k / n (95 % by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


@dataclass
class StoppingRule:
    """When a run may stop early (checked after each batch, once
    ``min_samples`` are in): the standard error of ``metric``'s mean below
    ``rel_stderr`` times its magnitude or below ``abs_stderr``, or the
    half-width of the yield's 95 % interval below ``yield_halfwidth``. Any
    criterion given and met stops the run."""

    metric: str | None = None
    rel_stderr: float | None = None
    abs_stderr: float | None = None
    yield_halfwidth: float | None = None
    min_samples: int = 32

    def done(self, result: "MonteCarloResult") -> bool:
        """True when ``result`` meets a criterion (after ``min_samples``)."""
        if len(result.samples) < self.min_samples:
            return False
        if self.metric is not None and (self.rel_stderr is not None or self.abs_stderr is not None):
            st = result.stats[self.metric]
            if self.rel_stderr is not None and st.stderr <= self.rel_stderr * abs(st.mean):
                return True
            if self.abs_stderr is not None and st.stderr <= self.abs_stderr:
                return True
        if self.yield_halfwidth is not None and result.passed:
            lo, hi = result.yield_interval()
            if 0.5 * (hi - lo) <= self.yield_halfwidth:
                return True
        return False


def sensitivities(X: np.ndarray, y: np.ndarray, names, method: str = "regression", bins: int | None = None) -> dict:
    """How much each parameter drives a metric, from the samples alone.

    ``"regression"``: a linear fit of ``y`` on the standardised parameters;
    returns ``{name: (coefficient per unit of the parameter, standardised
    coefficient)}`` and ``"r2"``, the share of the variance the linear model
    explains. ``"sobol"``: first-order Sobol indices ``Var(E[y | x_i]) /
    Var(y)``, estimated by binning each parameter into ``bins`` quantile
    bins (default about the square root of the number of samples).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    n, d = X.shape
    out = {}
    if method == "regression":
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        A = np.c_[np.ones(n), Z]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        out["r2"] = float(1 - resid.var() / y.var()) if y.var() > 0 else float("nan")
        ys = y.std() or 1.0
        for i, nm in enumerate(names):
            out[nm] = (float(coef[i + 1] / sd[i]), float(coef[i + 1] / ys))
        return out
    if method == "sobol":
        b = bins or max(2, int(round(math.sqrt(n))))
        vy = y.var()
        for i, nm in enumerate(names):
            edges = np.quantile(X[:, i], np.linspace(0, 1, b + 1))
            idx = np.clip(np.searchsorted(edges, X[:, i], side="right") - 1, 0, b - 1)
            m = np.array([y[idx == k].mean() if np.any(idx == k) else np.nan for k in range(b)])
            w = np.array([np.mean(idx == k) for k in range(b)])
            good = np.isfinite(m)
            vc = float(np.sum(w[good] * (m[good] - y.mean()) ** 2))
            # remove the bias of the bin means (the noise of each bin mean)
            noise = float(np.sum([w[k] * y[idx == k].var() / max(1, np.sum(idx == k)) for k in range(b) if np.any(idx == k)]))
            out[nm] = max(0.0, (vc - noise) / vy) if vy > 0 else float("nan")
        return out
    raise ValueError("method must be 'regression' or 'sobol'")


@dataclass
class MonteCarloResult:
    """Samples, their metrics and streaming statistics."""

    names: list
    samples: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    passed: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    seconds: float = 0.0

    def add(self, s: Sample, m: dict, ok) -> None:
        """Record one sample, its metrics and whether it met the spec (``None``: no spec)."""
        self.samples.append(s)
        self.metrics.append(m)
        if ok is not None:
            self.passed.append(bool(ok))
        for k, v in m.items():
            if v is not None and np.isfinite(v):
                self.stats.setdefault(k, RunningStats()).add(v)

    @property
    def X(self) -> np.ndarray:
        """The sampled process values, one row per sample (columns: ``names``)."""
        return np.array([[s.values.get(n, 0.0) for n in self.names] for s in self.samples]).reshape(len(self.samples), len(self.names))

    def values(self, metric: str) -> np.ndarray:
        """The metric of every sample (NaN where it is missing)."""
        return np.array([m.get(metric, np.nan) if m.get(metric) is not None else np.nan for m in self.metrics], dtype=float)

    def summary(self, metric: str) -> dict:
        """Mean, standard deviation, standard error and percentiles."""
        return self.stats[metric].summary()

    @property
    def yield_(self) -> float:
        """The fraction of samples that meet the spec."""
        return float(np.mean(self.passed)) if self.passed else float("nan")

    def yield_interval(self, z: float = 1.96) -> tuple[float, float]:
        """95 % (Wilson) interval of the yield."""
        return wilson(int(np.sum(self.passed)), len(self.passed), z)

    def sensitivities(self, metric: str, method: str = "regression", **kw) -> dict:
        """:func:`sensitivities` of ``metric`` over the sampled values."""
        return sensitivities(self.X, self.values(metric), self.names, method, **kw)


def per_sample(fn, workers: int | None = None):
    """An evaluator from ``fn(sample) -> metrics`` (a dict, or a number
    stored as ``"value"``), run over a batch with ``workers`` threads
    (default one; NumPy and lightsim's solvers release the GIL)."""

    def run(batch):
        if workers and workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(workers) as ex:
                return list(ex.map(fn, batch))
        return [fn(s) for s in batch]

    return run


class SParameterEvaluator:
    """The S-parameters of a cell for each sample, run in batches through
    :func:`lightsim.run_many` (the CPU cores, one or more GPUs).

    ``fabrication``: a :class:`~lightsim.variability.Fabrication`;
    ``layout`` a GDSII path or :class:`~lightsim.layout.Layout`; ``ports``
    as :func:`lightsim.layout.sparameters` takes them; ``metric(sp) ->
    dict`` turns the :class:`~lightsim.layout.SParameters` of a sample into
    numbers. ``device``, ``workers``: as :func:`lightsim.run_many`.
    Other keyword arguments are those of :func:`lightsim.layout.sparameters`
    (``wavelengths``, ``is_3d``, ``resolution``, ``sidewall_slices``, ...).
    ``keep_sparameters``: keep each sample's S-parameters in ``.kept``.
    """

    def __init__(self, fabrication, layout, ports, metric, device="cpu", workers=None, keep_sparameters: bool = False, **sim_kwargs):
        from ..layout import read_gds
        from ..layout.gds import Layout

        self.fab = fabrication
        self.layout = layout if isinstance(layout, Layout) else read_gds(layout, sim_kwargs.get("cell"))
        self.ports = ports
        self.metric = metric
        self.device = device
        self.workers = workers
        self.kw = sim_kwargs
        if sim_kwargs.get("is_3d", True) and (any(l.sidewall_angle for l in fabrication.technology.levels) or any(v.kind == "sidewall_angle" for v in fabrication.variations)):
            self.kw.setdefault("sidewall_slices", 4)
        self.keep = keep_sparameters
        self.kept = {}
        self.timing = {"build": 0.0, "run": 0.0, "assemble": 0.0}

    def sparameters_of(self, s: Sample):
        """The simulations and assembler of one sample."""
        from ..layout import sparameter_runs

        tech, lay, transform = self.fab.apply(s, self.layout)
        kw = dict(self.kw)
        kw.pop("cell", None)
        return sparameter_runs(lay, tech, self.ports, transform=transform, **kw)

    def __call__(self, batch):
        """The metrics of a batch of samples (one ``run_many`` call for all their simulations)."""
        from ..spec import run_many

        t0 = time.perf_counter()
        parts = [self.sparameters_of(s) for s in batch]
        sims = [x for p in parts for x in p[0]]
        t1 = time.perf_counter()
        res = run_many(sims, device=self.device, workers=self.workers)
        t2 = time.perf_counter()
        out, k = [], 0
        for s, (ss, assemble) in zip(batch, parts):
            sp = assemble(res[k : k + len(ss)])
            k += len(ss)
            if self.keep:
                self.kept[s.index] = sp
            m = self.metric(sp)
            out.append(m if isinstance(m, dict) else {"value": float(m)})
        t3 = time.perf_counter()
        self.timing["build"] += t1 - t0
        self.timing["run"] += t2 - t1
        self.timing["assemble"] += t3 - t2
        return out


class MonteCarlo:
    """A Monte Carlo over the variations of a process.

    ``variations``: a list of :class:`Variation`, or a
    :class:`~lightsim.variability.Fabrication` (its variations);
    ``method``: ``"sobol"`` (default), ``"lhs"`` or ``"mc"``; ``seed``
    fixes every sample (values and defects).
    """

    def __init__(self, variations, method: str = "sobol", seed: int = 0):
        self.variations = list(getattr(variations, "variations", variations))
        self.method = method
        self.seed = int(seed)

    @property
    def names(self) -> list[str]:
        """The names of the sampled values (``kind:target``), in order."""
        return [v.name for v in self.variations]

    def samples(self, n: int, start: int = 0) -> list[Sample]:
        """Samples ``start`` .. ``start + n - 1``."""
        return sample(self.variations, n, self.method, self.seed, start)

    def corners(self, k: float = 3.0, mode: str = "axial") -> list[Sample]:
        """Corner samples (see :func:`lightsim.variability.corners`)."""
        return corners(self.variations, k, mode, self.seed)

    def _header(self) -> dict:
        return {"lightsim_montecarlo": 1, "method": self.method, "seed": self.seed, "variations": [[v.kind, v.target, v.sigma, v.mean, v.distribution] for v in self.variations]}

    def run(self, evaluate, n: int | None = None, samples=None, batch: int = 16, spec=None, stop: StoppingRule | None = None, checkpoint=None, progress=None) -> MonteCarloResult:
        """Evaluate samples in batches.

        ``evaluate(list of Sample) -> list of metric dicts`` (an
        :class:`SParameterEvaluator`, :func:`per_sample`, or your own);
        ``n`` samples from :meth:`samples` unless ``samples`` are given;
        ``spec(metrics) -> bool`` counts the yield; ``stop`` may end the run
        early; ``checkpoint``: a JSON-lines file that receives each finished
        sample and, when it exists, gives back the samples already done (the
        run resumes; the file's process description must match);
        ``progress(result)`` is called after each batch.
        """
        todo = list(samples) if samples is not None else self.samples(int(n))
        result = MonteCarloResult(self.names)
        done = {}
        cp = Path(checkpoint) if checkpoint else None
        if cp and cp.exists():
            lines = cp.read_text().splitlines()
            if lines:
                head = json.loads(lines[0])
                if head != self._header():
                    raise ValueError(f"{cp} belongs to another Monte Carlo ({head}); use another file")
                for ln in lines[1:]:
                    r = json.loads(ln)
                    done[r["index"]] = r
        elif cp:
            cp.write_text(json.dumps(self._header()) + "\n")
        t0 = time.perf_counter()
        for s in todo:
            if s.index in done:
                r = done[s.index]
                result.add(Sample(r["index"], r["values"], r["seed"]), r["metrics"], r.get("passed"))
        rest = [s for s in todo if s.index not in done]
        for i in range(0, len(rest), max(1, int(batch))):
            if stop is not None and stop.done(result):
                break
            chunk = rest[i : i + batch]
            ms = evaluate(chunk)
            with (cp.open("a") if cp else _Null()) as f:
                for s, m in zip(chunk, ms):
                    m = m if isinstance(m, dict) else {"value": float(m)}
                    ok = bool(spec(m)) if spec is not None else None
                    result.add(s, m, ok)
                    if cp:
                        f.write(json.dumps({**s.to_dict(), "metrics": {k: (None if v is None else float(v)) for k, v in m.items()}, **({"passed": ok} if ok is not None else {})}) + "\n")
            if progress is not None:
                progress(result)
        result.seconds = time.perf_counter() - t0
        return result


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def write(self, *_):
        pass
