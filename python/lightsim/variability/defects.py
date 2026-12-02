"""Local defects: line-edge roughness, particles, voids and residue, missing
and merged elements of arrays. Each acts on the region of one or more levels
(metres, as :func:`lightsim.layout.booleans.union` returns regions) and draws
its random numbers from the generator it is given, so a sample's defects are
fixed by its seed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..layout import booleans as _bool

__all__ = ["LineEdgeRoughness", "MergedElements", "MissingElements", "Particles", "autocorrelation", "rough_profile"]


def autocorrelation(kind: str, u, sigma: float, length: float):
    """The autocorrelation ``R(u)`` of an edge: ``sigma^2 exp(-|u| / L)``
    (``"exponential"``) or ``sigma^2 exp(-u^2 / L^2)`` (``"gaussian"``)."""
    u = np.abs(np.asarray(u, dtype=float))
    if kind == "exponential":
        return sigma**2 * np.exp(-u / length)
    if kind == "gaussian":
        return sigma**2 * np.exp(-((u / length) ** 2))
    raise ValueError("autocorrelation must be 'exponential' or 'gaussian'")


def rough_profile(n: int, spacing: float, sigma: float, length: float, kind: str, rng) -> np.ndarray:
    """``n`` displacements along a closed edge of ``n * spacing``, a Gaussian
    process with autocorrelation :func:`autocorrelation` (circulant
    embedding: the covariance is exact for the periodic edge)."""
    lag = np.minimum(np.arange(n), n - np.arange(n)) * spacing
    lam = np.fft.fft(autocorrelation(kind, lag, sigma, length)).real
    lam = np.clip(lam, 0.0, None)
    w = rng.standard_normal(n)
    return np.fft.ifft(np.sqrt(lam) * np.fft.fft(w)).real


def _field_2d(bbox, spacing, sigma, length, kind, rng):
    """A 2-D isotropic Gaussian random field over ``bbox`` (padded so the
    periodic wrap is two correlation lengths away) and its bilinear sampler."""
    (x0, y0), (x1, y1) = bbox
    pad = 3.0 * length + 2 * spacing
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    nx = max(8, int(math.ceil((x1 - x0) / spacing)))
    ny = max(8, int(math.ceil((y1 - y0) / spacing)))
    if nx * ny > 2**26:
        raise ValueError(f"line-edge roughness field of {nx} x {ny} points: raise the spacing or use sidewalls='independent'")
    hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
    lx = np.minimum(np.arange(nx), nx - np.arange(nx)) * hx
    ly = np.minimum(np.arange(ny), ny - np.arange(ny)) * hy
    r = np.hypot(lx[:, None], ly[None, :])
    lam = np.clip(np.fft.fft2(autocorrelation(kind, r, sigma, length)).real, 0.0, None)
    f = np.fft.ifft2(np.sqrt(lam) * np.fft.fft2(rng.standard_normal((nx, ny)))).real

    def at(p):
        fx = (p[:, 0] - x0) / hx
        fy = (p[:, 1] - y0) / hy
        i = np.clip(np.floor(fx).astype(int), 0, nx - 2)
        j = np.clip(np.floor(fy).astype(int), 0, ny - 2)
        tx, ty = fx - i, fy - j
        return (1 - tx) * (1 - ty) * f[i, j] + tx * (1 - ty) * f[i + 1, j] + (1 - tx) * ty * f[i, j + 1] + tx * ty * f[i + 1, j + 1]

    return at


def _resample(ring: np.ndarray, spacing: float):
    """Points every ``spacing`` along a closed ring (its corners kept), their
    arc length, and the unit normal away from the material (right of the
    walking direction: outer rings run counterclockwise, holes clockwise)."""
    a = ring
    b = np.roll(ring, -1, axis=0)
    seg = b - a
    L = np.hypot(seg[:, 0], seg[:, 1])
    keep = L > 0
    a, seg, L = a[keep], seg[keep], L[keep]
    nrm = np.stack([seg[:, 1], -seg[:, 0]], axis=1) / L[:, None]
    s0 = np.concatenate([[0.0], np.cumsum(L)[:-1]])
    pts, ss, nn = [], [], []
    for k in range(len(a)):
        m = max(1, int(math.ceil(L[k] / spacing)))
        t = np.arange(m) / m
        p = a[k] + t[:, None] * seg[k]
        nv = np.repeat(nrm[k][None, :], m, axis=0)
        nv[0] = nrm[k] + nrm[k - 1]  # the corner: between the two edges' normals
        nv[0] /= max(np.hypot(*nv[0]), 1e-300)
        pts.append(p)
        ss.append(s0[k] + t * L[k])
        nn.append(nv)
    return np.concatenate(pts), np.concatenate(ss), np.concatenate(nn), float(L.sum())


@dataclass
class LineEdgeRoughness:
    """Random displacement of the edges of ``levels`` (all patterned levels
    if ``None``): rms ``sigma`` and correlation length ``correlation_length``
    (metres), autocorrelation ``"exponential"`` or ``"gaussian"``.

    ``sidewalls``: ``"independent"`` (each edge its own random profile along
    its length; the two sidewalls of a waveguide are uncorrelated) or
    ``"correlated"`` (a random displacement field in the plane, sampled at
    the edges: walls closer than the correlation length move together, so a
    narrow waveguide wiggles at constant width). ``spacing``: distance
    between the new vertices (default a quarter of the correlation length,
    at least 1 nm). ``window``: ``((x0, y0), (x1, y1))`` in metres, the
    part of the cell that is rough (the displacement fades to zero over two
    correlation lengths outside it), to keep ports and other sections smooth.
    """

    sigma: float
    correlation_length: float
    autocorrelation: str = "exponential"
    sidewalls: str = "independent"
    levels: tuple | None = None
    spacing: float | None = None
    window: tuple | None = None

    def __post_init__(self):
        autocorrelation(self.autocorrelation, 0.0, 1.0, 1.0)
        if self.sidewalls not in ("independent", "correlated"):
            raise ValueError("sidewalls must be 'independent' or 'correlated'")

    def applies_to(self, level) -> bool:
        """True if the defect acts on ``level``."""
        return self.levels is None or level.name in self.levels

    def _fade(self, pts):
        if self.window is None:
            return np.ones(len(pts))
        (x0, y0), (x1, y1) = self.window
        ramp = 2.0 * self.correlation_length
        dx = np.maximum(np.maximum(x0 - pts[:, 0], pts[:, 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - pts[:, 1], pts[:, 1] - y1), 0.0)
        return np.clip(1.0 - np.hypot(dx, dy) / ramp, 0.0, 1.0)

    def apply(self, region, rng, bbox=None) -> list:
        """The region (metres) with the defect drawn from ``rng``; ``bbox`` is the cell's."""
        if not region or self.sigma == 0:
            return region
        h = self.spacing or max(1e-9, self.correlation_length / 4)
        if self.sidewalls == "correlated":
            allp = np.concatenate([np.asarray(r) for p in region for r in p])
            bb = bbox or ((allp[:, 0].min(), allp[:, 1].min()), (allp[:, 0].max(), allp[:, 1].max()))
            # a vector field: x and y displacements independent, each of rms sigma
            fx = _field_2d(bb, h, self.sigma, self.correlation_length, self.autocorrelation, rng)
            fy = _field_2d(bb, h, self.sigma, self.correlation_length, self.autocorrelation, rng)
        out = []
        for poly in region:
            rings = []
            for ring in poly:
                pts, s, nrm, P = _resample(np.asarray(ring, dtype=float), h)
                fade = self._fade(pts)
                if self.sidewalls == "correlated":
                    d = np.stack([fx(pts), fy(pts)], axis=1)
                    rings.append(pts + d * fade[:, None])
                    continue
                n = max(8, int(math.ceil(P / h)))
                prof = rough_profile(n, P / n, self.sigma, self.correlation_length, self.autocorrelation, rng)
                d = np.interp(s, np.arange(n + 1) * (P / n), np.append(prof, prof[0]))
                rings.append(pts + (d * fade)[:, None] * nrm)
            out.append(rings)
        return _bool.union(out)


@dataclass
class Particles:
    """Random discs on ``levels`` (Poisson positions, ``density`` per m²
    over the bounding box of the cell): ``kind`` ``"void"`` removes them from
    the level (pinholes, missing material), ``"residue"`` adds them to it
    (unetched material of the level), ``"particle"`` paints them in their own
    ``material`` over ``z`` = ``(zmin, zmax)`` in µm (dust, contamination).
    Radii: ``radius`` (m), and ``radius_sigma`` for a log-normal spread of
    that mean and standard deviation.
    """

    density: float
    radius: float
    kind: str = "void"
    radius_sigma: float = 0.0
    levels: tuple | None = None
    material: str | None = None
    z: tuple | None = None
    segments: int = 24

    def __post_init__(self):
        if self.kind not in ("void", "residue", "particle"):
            raise ValueError("kind must be 'void', 'residue' or 'particle'")
        if self.kind == "particle" and (self.material is None or self.z is None):
            raise ValueError("kind='particle' needs material= and z=(zmin, zmax) in um")

    def applies_to(self, level) -> bool:
        """True if the defect acts on ``level``."""
        return self.kind != "particle" and (self.levels is None or level.name in self.levels)

    def discs(self, bbox, rng) -> list:
        """The random discs over ``bbox`` (polygons, metres)."""
        (x0, y0), (x1, y1) = bbox
        n = rng.poisson(self.density * max(x1 - x0, 0) * max(y1 - y0, 0))
        xy = np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)]
        if self.radius_sigma > 0:
            s2 = math.log(1 + (self.radius_sigma / self.radius) ** 2)
            r = rng.lognormal(math.log(self.radius) - s2 / 2, math.sqrt(s2), n)
        else:
            r = np.full(n, self.radius)
        t = np.linspace(0, 2 * np.pi, self.segments, endpoint=False)
        return [np.c_[cx + ri * np.cos(t), cy + ri * np.sin(t)] for (cx, cy), ri in zip(xy, r)]

    def apply(self, region, rng, bbox=None) -> list:
        """The region (metres) with the defect drawn from ``rng``; ``bbox`` is the cell's."""
        d = self.discs(bbox, rng)
        if not d:
            return region
        return _bool.boolean(region, d, "not") if self.kind == "void" else _bool.union(list(region) + d)


def _centroid(poly) -> np.ndarray:
    r = np.asarray(poly[0])
    return r.mean(axis=0)


def _area(poly) -> float:
    return abs(sum(0.5 * float(np.dot(r[:, 0], np.roll(r[:, 1], -1)) - np.dot(np.roll(r[:, 0], -1), r[:, 1])) for r in map(np.asarray, poly)))


@dataclass
class MissingElements:
    """Each element (connected shape) of the levels' region is missing with
    ``probability``; only elements of area between ``min_area`` and
    ``max_area`` (m²) count, so the pillars or holes of an array can be
    singled out from the waveguides around them."""

    probability: float
    levels: tuple | None = None
    min_area: float = 0.0
    max_area: float = math.inf

    def applies_to(self, level) -> bool:
        """True if the defect acts on ``level``."""
        return self.levels is None or level.name in self.levels

    def apply(self, region, rng, bbox=None) -> list:
        """The region (metres) with the defect drawn from ``rng``; ``bbox`` is the cell's."""
        u = rng.random(len(region))
        return [p for p, x in zip(region, u) if not (self.min_area <= _area(p) <= self.max_area and x < self.probability)]


@dataclass
class MergedElements:
    """Each element (of area between ``min_area`` and ``max_area``) is
    joined with ``probability`` to its nearest neighbour by the convex hull
    of the two (a bridge left by an under-exposed gap)."""

    probability: float
    levels: tuple | None = None
    min_area: float = 0.0
    max_area: float = math.inf

    def applies_to(self, level) -> bool:
        """True if the defect acts on ``level``."""
        return self.levels is None or level.name in self.levels

    def apply(self, region, rng, bbox=None) -> list:
        """The region (metres) with the defect drawn from ``rng``; ``bbox`` is the cell's."""
        elems = [p for p in region if self.min_area <= _area(p) <= self.max_area]
        if len(elems) < 2:
            return region
        c = np.array([_centroid(p) for p in elems])
        u = rng.random(len(elems))
        bridges = []
        for i in np.nonzero(u < self.probability)[0]:
            d = np.hypot(*(c - c[i]).T)
            d[i] = np.inf
            j = int(np.argmin(d))
            bridges.append(_hull(np.concatenate([np.asarray(elems[i][0]), np.asarray(elems[j][0])])))
        return _bool.union(list(region) + bridges) if bridges else region


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull (monotone chain), counterclockwise."""
    p = np.unique(p, axis=0)
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, hi = half(p), half(p[::-1])
    return np.array(lo[:-1] + hi[:-1])
