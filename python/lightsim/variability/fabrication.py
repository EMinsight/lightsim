"""A sample of the process applied to a layout and its technology."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np

from ..layout import booleans as _bool
from ..layout.technology import Level, Material, Technology
from .defects import Particles
from .sampling import Sample, Variation

__all__ = ["Fabrication"]

_PARTICLE_LAYER = 65000  # layers of the particle levels a sample adds (datatype = particle number)


@dataclass
class Fabrication:
    """How a process varies: global ``variations`` (:class:`Variation`) and
    local ``defects`` (:mod:`lightsim.variability.defects`) of a
    ``technology`` (a :class:`~lightsim.layout.Technology` or
    :class:`~lightsim.pdk.Pdk`).

    :meth:`apply` turns a :class:`Sample` and a layout into what lightsim
    simulates: a technology (thicknesses, etch depths, sidewall angles and
    indices of the sample), a layout (with the particle levels added) and
    the ``transform(level, region)`` hook of
    :meth:`~lightsim.layout.Technology.stack_layers` that moves the edges
    (overlay, width bias, roughness, voids, missing elements).

    ``bias_join``: corners of the width bias, ``"miter"`` (sharp, the
    edges move parallel) or ``"round"`` (isotropic growth rounds convex
    corners when the features grow).
    """

    technology: Technology
    variations: list = field(default_factory=list)
    defects: list = field(default_factory=list)
    bias_join: str = "miter"

    def __post_init__(self):
        levels = {l.name for l in self.technology.levels}
        mats = {k.lower() for k in self.technology.materials}
        for v in self.variations:
            if v.kind == "index":
                if v.target.lower() not in mats:
                    raise ValueError(f"variation {v.name}: no material {v.target!r} in the technology ({', '.join(sorted(mats))})")
            elif v.target not in levels:
                raise ValueError(f"variation {v.name}: no level {v.target!r} in the technology ({', '.join(sorted(levels))})")

    @property
    def names(self) -> list[str]:
        """The names of the sampled values, in order."""
        return [v.name for v in self.variations]

    def nominal(self) -> Sample:
        """The sample with every variation at its mean and no defects drawn."""
        return Sample(-1, {v.name: v.mean for v in self.variations}, 0)

    def technology_of(self, sample: Sample) -> Technology:
        """The technology of one sample (thicknesses, etch depths, sidewall angles, indices)."""
        t = copy.deepcopy(self.technology)
        lam = t.wavelength_um * 1e-6
        for v in self.variations:
            x = float(sample.values.get(v.name, v.mean))
            if v.kind == "thickness":
                t.level(v.target).thickness += x
            elif v.kind == "etch_depth":
                t.level(v.target).thickness -= x
            elif v.kind == "sidewall_angle":
                t.level(v.target).sidewall_angle += x
            elif v.kind == "index":
                key = next(k for k in t.materials if k.lower() == v.target.lower())
                m = t.materials[key]
                t.materials[key] = Material(m.name, index=m.n(lam) + x)
        return t

    def _bbox(self, layout):
        return layout.bbox()

    def apply(self, sample: Sample, layout):
        """``(technology, layout, transform)`` of one sample."""
        tech = self.technology_of(sample)
        rng = np.random.default_rng(sample.seed)
        bbox = self._bbox(layout)
        # particles of their own material: new levels on layers of their own
        polys = dict(layout.polygons)
        for i, d in enumerate(x for x in self.defects if isinstance(x, Particles) and x.kind == "particle"):
            discs = d.discs(bbox, np.random.default_rng([sample.seed, 1000 + i]))
            if discs:
                key = (_PARTICLE_LAYER, i)
                polys[key] = discs
                tech.levels.append(Level(f"particle#{i}", d.z[0], d.z[1] - d.z[0], d.material, [key], mesh_order=0))
                if d.material not in tech.materials and d.material.lower() not in {k.lower() for k in tech.materials}:
                    tech.materials[d.material] = Material(d.material)
        lay = replace(layout, polygons=polys) if len(polys) != len(layout.polygons) else layout
        shifts = {}
        bias = {}
        for v in self.variations:
            x = float(sample.values.get(v.name, v.mean))
            if v.kind in ("overlay_x", "overlay_y"):
                s = shifts.setdefault(v.target, [0.0, 0.0])
                s[0 if v.kind == "overlay_x" else 1] += x * 1e-6
            elif v.kind == "width":
                bias[v.target] = bias.get(v.target, 0.0) + 0.5 * x * 1e-6
        # each level's defects draw from a stream of their own (level order does not matter)
        seeds = {l.name: np.random.default_rng([sample.seed, 7, k]) for k, l in enumerate(tech.levels)}
        local = [d for d in self.defects if not (isinstance(d, Particles) and d.kind == "particle")]

        def transform(level, region):
            if level.name.startswith("particle#"):
                return region
            r = seeds.get(level.name, rng)
            for d in local:  # pattern errors first: missing and merged elements
                if type(d).__name__ in ("MissingElements", "MergedElements") and d.applies_to(level):
                    region = d.apply(region, r, bbox)
            if level.name in shifts:
                dx, dy = shifts[level.name]
                region = [[np.asarray(ring) + (dx, dy) for ring in p] for p in region]
            if bias.get(level.name):
                region = _bool.offset(region, bias[level.name], join=self.bias_join)
            for d in local:
                if type(d).__name__ not in ("MissingElements", "MergedElements") and d.applies_to(level):
                    region = d.apply(region, r, bbox)
            return region

        return tech, lay, transform

    def geometry(self, sample: Sample, layout, sidewall_slices: int | None = None) -> list:
        """The :class:`lightsim.gds.StackLayer` list of one sample (metres), for inspection."""
        tech, lay, transform = self.apply(sample, layout)
        return tech.stack_layers(lay, sidewall_slices=sidewall_slices, transform=transform)

    def export(self, sample: Sample, layout, path) -> dict:
        """Write the fabricated levels of one sample to a GDSII file, level
        ``i`` (in stack order, patterned levels only) on layer ``i + 1``;
        returns ``{level name: (layer, 0)}``."""
        from ..layout.gds import write_gds

        tech, lay, transform = self.apply(sample, layout)
        polys, names = {}, {}
        k = 0
        for l in tech.levels:
            if not l.layers:
                continue
            region = tech.level_region(l, lay)
            if region is None:
                region = _bool.union([p for s in l.layers for p in lay.polygons.get(s, [])])
            region = transform(l, region)
            k += 1
            if region:
                polys[(k, 0)] = region
                names[l.name] = (k, 0)
        write_gds(path, polys, cell=f"{layout.cell}_sample{sample.index}")
        return names
