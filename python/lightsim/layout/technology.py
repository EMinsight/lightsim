"""Technology (layer-stack) files without gdsfactory.

One model, :class:`Technology` (levels and materials), and several readers:

* lightsim's YAML or JSON form, whose level fields are those of
  gdsfactory's ``LayerLevel`` (``layer``, ``thickness``, ``zmin``,
  ``material``, ``sidewall_angle``, ``mesh_order``)::

      version: 1
      wavelength_um: 1.55
      background: sio2            # optional: the medium around everything
      layers:
        box:  {zmin: -2.0, thickness: 2.0, material: sio2}     # no layer: covers the wafer
        core: {layer: [1, 0], zmin: 0.0, thickness: 0.22, material: si, mesh_order: 1}
        clad: {zmin: 0.0, thickness: 1.0, material: sio2}
      materials:
        si:   {index: 3.476}          # a constant index ...
        sio2: {lightsim: SiO2}        # ... or a lightsim.materials name

  (``layers`` may also be a list of tables with a ``name`` each);
* gamma's TOML (``stack.toml``): ``wavelength_um``, ``[[layer]]`` tables
  (``name``, optional ``gds = [layer, datatype]``, ``zmin``, ``thickness``,
  ``material``; ``color``, ``min_width``, ``min_space`` are ignored) and
  ``[[material]]`` tables (``name``, ``index``, optional ``lightsim``);
* a gdsfactory ``LayerStack`` (:func:`technology_from_gdsfactory`).

A level may be drawn on a derived layer: a layer expression such as
``layer: "WG - DEEP_ETCH - SHALLOW_ETCH"`` or ``"(1/0 - 2/0) & 3/0"``
(names from the ``layer_map``), or the older ``subtract: [...]`` list (a
derived layer ``A - B - ...``). lightsim computes these booleans
(:mod:`lightsim.layout.booleans`).

Version 2 of the YAML/JSON form adds the parts of a process kit, all
optional: ``name``, ``layer_map`` (``{name: [layer, datatype]}``),
layer expressions, ``width_to_z`` (where on a sloped sidewall the drawn
width holds), material ``nk`` tables, ``cross_sections``, ``ports`` (the
kit's pin convention) and ``tolerances`` (:class:`Tolerances`, the process
spreads the kit publishes). Version 1 files are read as before.

All lengths are micrometres. A level without a layer covers the whole wafer
(buried oxide, cladding). A level's ``layer`` may be a list of layers: their
polygons are painted together.
:func:`read_lyp` reads layer names from a KLayout ``.lyp`` file.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .gds import _layer
from . import booleans as _bool


@dataclass
class Level:
    """One level of the stack (µm)."""

    name: str
    zmin: float
    thickness: float
    material: str
    layers: list = field(default_factory=list)  # [(layer, datatype), ...]; empty: a wafer level
    sidewall_angle: float = 0.0
    mesh_order: int = 3
    subtract: list = field(default_factory=list)  # layers a derived level removes (A - B - ...)
    expr: str | None = None  # a layer expression ("WG - ETCH", "1/0 & 2/0"); its layers are in ``layers``
    width_to_z: float = 0.0  # where the drawn width holds on a sloped wall: 0 bottom, 1 top (gdsfactory's)

    @property
    def zmax(self) -> float:
        """Top of the level (µm)."""
        return self.zmin + self.thickness


@dataclass
class Material:
    """A material: a constant ``index``, a :mod:`lightsim.materials` name
    (``lightsim``), or an ``nk`` table of a kit: rows ``(wavelength_um, n,
    k)``, interpolated linearly in the wavelength (held constant outside)."""

    name: str
    index: float | None = None
    lightsim: str | None = None
    nk: list | None = None

    def _nk(self, wavelength_m: float):
        import numpy as np

        t = np.asarray(self.nk, dtype=float).reshape(-1, 3)
        t = t[np.argsort(t[:, 0])]
        lam = wavelength_m * 1e6
        return float(np.interp(lam, t[:, 0], t[:, 1])), float(np.interp(lam, t[:, 0], t[:, 2]))

    def k(self, wavelength_m: float) -> float:
        """Extinction coefficient at ``wavelength_m`` (0 unless an ``nk`` table gives one)."""
        return self._nk(wavelength_m)[1] if self.nk is not None else 0.0

    def n(self, wavelength_m: float) -> float:
        """Refractive index at ``wavelength_m``: the constant, the ``nk`` table, or the library value."""
        if self.index is not None:
            return float(self.index)
        if self.nk is not None:
            return self._nk(wavelength_m)[0]
        if self.lightsim:
            from .. import materials

            return float(materials.refractive_index(self.lightsim, wavelength_m).real)
        from ..gds import MATERIAL_INDEX

        if self.name.lower() in MATERIAL_INDEX:
            return float(MATERIAL_INDEX[self.name.lower()])
        raise ValueError(f"material {self.name!r} has neither an index nor a lightsim name")


@dataclass
class Technology:
    """Levels, materials, the design wavelength and the background medium."""

    levels: list
    materials: dict = field(default_factory=dict)
    wavelength_um: float = 1.55
    background: str | None = None
    version: int = 1
    name: str = ""
    layer_map: dict = field(default_factory=dict)  # {name: (layer, datatype)}
    cross_sections: dict = field(default_factory=dict)  # {name: {"width": um, "layer": (l, d), ...}}
    ports: object = None  # the kit's pin convention: "siepic", "gdsfactory" or a pins dict
    tolerances: "Tolerances | None" = None

    def level(self, name: str) -> Level:
        """The level named ``name``."""
        for l in self.levels:
            if l.name == name:
                return l
        raise KeyError(name)

    def background_material(self) -> str:
        """``background`` if set, else the material of the wafer level that
        holds the middle of the patterned levels, else of the topmost wafer
        level, else ``"air"``."""
        if self.background:
            return self.background.lower()
        wafer = [l for l in self.levels if not l.layers]
        pat = [l for l in self.levels if l.layers]
        if pat and wafer:
            zc = sum(0.5 * (l.zmin + l.zmax) for l in pat) / len(pat)
            for w in reversed(wafer):
                if w.zmin < zc < w.zmax:
                    return w.material.lower()
        if wafer:
            return max(wafer, key=lambda w: w.zmax).material.lower()
        return "air"

    def material_index(self, wavelength_m: float | None = None) -> dict:
        """``{material name: index}`` at ``wavelength_m`` (default the stack's wavelength)."""
        lam = wavelength_m if wavelength_m is not None else self.wavelength_um * 1e-6
        out = {}
        for k, m in self.materials.items():
            try:
                out[k.lower()] = m.n(lam)
            except ValueError:  # no index: an error names the level if a simulation paints it
                pass
        return out

    def level_region(self, level, layout) -> list | None:
        """The region of a patterned level in ``layout`` (metres, as
        :func:`lightsim.layout.booleans.union` returns it), its layer
        expression or ``subtract`` list computed; ``None`` for a plain level
        (its polygons are used as drawn)."""
        l = level if isinstance(level, Level) else self.level(level)
        if l.expr:
            return _bool.evaluate(l.expr, layout.polygons, self.layer_map)
        if l.subtract:
            base = [p for spec in l.layers for p in layout.polygons.get(spec, [])]
            cut = [p for spec in l.subtract for p in layout.polygons.get(spec, [])]
            return _bool.boolean(base, cut, "not") if cut else _bool.union(base)
        return None

    def stack_layers(self, layout, sidewall_slices: int | None = None, transform=None) -> list:
        """:class:`lightsim.gds.StackLayer` list for a :class:`Layout` (metres):
        wafer levels, and the patterned levels that have polygons in it.

        ``sidewall_slices``: a level with a ``sidewall_angle`` is cut into
        this many slabs in z, each the drawn region offset by the inset of
        the wall at its height (``width_to_z`` says where the drawn width
        holds); ``None`` extrudes vertical walls. ``transform(level,
        region)``, if given, returns the region of each patterned level to
        use (metres; regions as :func:`lightsim.layout.booleans.union` gives
        them): the hook of :mod:`lightsim.variability`.
        """
        import math

        from ..gds import StackLayer

        out = []
        for l in self.levels:
            z0, z1 = sorted((l.zmin, l.zmax))
            if not l.layers:
                out.append(StackLayer(l.name, z0 * 1e-6, z1 * 1e-6, l.material.lower(), [], l.mesh_order))
                continue
            region = self.level_region(l, layout)
            slope = math.tan(math.radians(l.sidewall_angle)) if (l.sidewall_angle and sidewall_slices) else 0.0
            if region is None and transform is None and not slope:  # as drawn (unchanged since version 1)
                polys = [[(float(x), float(y)) for x, y in p] for spec in l.layers for p in layout.polygons.get(spec, [])]
                if polys:
                    out.append(StackLayer(l.name, z0 * 1e-6, z1 * 1e-6, l.material.lower(), polys, l.mesh_order))
                continue
            if region is None:
                region = _bool.union([p for spec in l.layers for p in layout.polygons.get(spec, [])])
            if transform is not None:
                region = transform(l, region)
            if not region:
                continue
            if not slope:
                out.append(StackLayer(l.name, z0 * 1e-6, z1 * 1e-6, l.material.lower(), [_paint(p) for p in region], l.mesh_order))
                continue
            n = max(1, int(sidewall_slices))
            zref = z0 + l.width_to_z * (z1 - z0)
            edges = [z0 + (z1 - z0) * i / n for i in range(n + 1)]
            insets = [(0.5 * (a + b) - zref) * slope * 1e-6 for a, b in zip(edges, edges[1:])]
            for i, piece in enumerate(_bool.offset_many(region, [-d for d in insets])):
                if piece:
                    out.append(StackLayer(l.name if n == 1 else f"{l.name}#{i}", edges[i] * 1e-6, edges[i + 1] * 1e-6, l.material.lower(), [_paint(p) for p in piece], l.mesh_order))
        return out

    def level_of_layer(self, layer) -> str | None:
        """Name of the level drawn on ``layer`` (``None`` if none is)."""
        layer = _layer(layer)
        for l in self.levels:  # a level drawn on the layer (the first layer of its expression) ...
            if l.layers and l.layers[0] == layer:
                return l.name
        for l in self.levels:  # ... else any level that reads it
            if layer in l.layers:
                return l.name
        return None

    def layer(self, name) -> tuple[int, int]:
        """``(layer, datatype)`` of a name of the layer map (or of ``"1/0"``, ``(1, 0)``)."""
        if isinstance(name, str) and name in self.layer_map:
            return self.layer_map[name]
        try:
            return _layer(name)
        except (ValueError, TypeError):
            raise KeyError(f"layer {name!r} is not in the layer map ({', '.join(sorted(self.layer_map))})") from None

    def _needs_v2(self) -> bool:
        return bool(
            self.name
            or self.layer_map
            or self.cross_sections
            or self.ports is not None
            or self.tolerances is not None
            or any(l.expr or l.width_to_z for l in self.levels)
            or any(m.nk is not None for m in self.materials.values())
        )

    def to_dict(self) -> dict:
        """The YAML/JSON form: version 1, or version 2 when a kit's parts are set."""
        v2 = self._needs_v2()

        def layer_of(l):
            if l.expr:
                return {"layer": l.expr}
            if l.layers:
                return {"layer": list(l.layers[0]) if len(l.layers) == 1 else [list(x) for x in l.layers]}
            return {}

        return {
            "version": 2 if v2 else self.version,
            **({"name": self.name} if self.name else {}),
            "wavelength_um": self.wavelength_um,
            **({"background": self.background} if self.background else {}),
            **({"layer_map": {k: list(v) for k, v in self.layer_map.items()}} if self.layer_map else {}),
            "layers": {
                l.name: {
                    **layer_of(l),
                    "zmin": l.zmin,
                    "thickness": l.thickness,
                    "material": l.material,
                    **({"sidewall_angle": l.sidewall_angle} if l.sidewall_angle else {}),
                    **({"width_to_z": l.width_to_z} if l.width_to_z else {}),
                    **({"subtract": [list(x) for x in l.subtract]} if l.subtract else {}),
                    "mesh_order": l.mesh_order,
                }
                for l in self.levels
            },
            "materials": {
                k: ({"index": m.index} if m.index is not None else {}) | ({"lightsim": m.lightsim} if m.lightsim else {}) | ({"nk": [list(map(float, r)) for r in m.nk]} if m.nk is not None else {})
                for k, m in self.materials.items()
            },
            **({"cross_sections": {k: _plain(v) for k, v in self.cross_sections.items()}} if self.cross_sections else {}),
            **({"ports": _plain(self.ports)} if self.ports is not None else {}),
            **({"tolerances": self.tolerances.to_dict()} if self.tolerances is not None else {}),
        }

    def write(self, path) -> Path:
        """Write the YAML (``.yaml``/``.yml``, needs PyYAML) or JSON form."""
        path = Path(path)
        d = self.to_dict()
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            path.write_text(yaml.safe_dump(d, sort_keys=False))
        else:
            path.write_text(json.dumps(d, indent=1))
        return path


def _paint(polygon):
    """A region polygon as one even-odd ring of (x, y) tuples for a PolySlab."""
    return [(float(x), float(y)) for x, y in _bool.to_paintable(polygon)]


def _plain(v):
    """``v`` with tuples as lists (for YAML/JSON)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    return v


@dataclass
class Tolerances:
    """Process spreads (one standard deviation) a kit or its documentation
    publishes, by level or material name. A name that is missing, or a
    whole field left empty, means the kit gives no number: lightsim never
    makes one up.

    width : {level: um}
        Spread of the fabricated line width of the level's features (both
        edges together; each edge moves by half of it).
    thickness : {level: um}
        Spread of the level's thickness.
    etch_depth : {level: um}
        Spread of a partial etch depth; the level named is the material
        left under the etch, which gets thinner as the etch goes deeper.
    sidewall_angle : {level: degrees}
        Spread of the sidewall angle.
    overlay : {level: um}
        Spread of the misalignment of the level relative to the others, per
        axis (x and y independent).
    index : {material: dn}
        Spread of the refractive index.
    source : str
        Where the numbers come from (document, section, revision).
    """

    width: dict = field(default_factory=dict)
    thickness: dict = field(default_factory=dict)
    etch_depth: dict = field(default_factory=dict)
    sidewall_angle: dict = field(default_factory=dict)
    overlay: dict = field(default_factory=dict)
    index: dict = field(default_factory=dict)
    source: str = ""

    FIELDS = ("width", "thickness", "etch_depth", "sidewall_angle", "overlay", "index")

    def to_dict(self) -> dict:
        """The ``tolerances`` table of the technology file (empty fields left out)."""
        return {k: {n: float(v) for n, v in getattr(self, k).items()} for k in self.FIELDS if getattr(self, k)} | ({"source": self.source} if self.source else {})

    @classmethod
    def from_dict(cls, d: dict | None) -> "Tolerances | None":
        """Read the ``tolerances`` table (``None`` stays ``None``); unknown keys raise."""
        if d is None:
            return None
        unknown = set(d) - set(cls.FIELDS) - {"source"}
        if unknown:
            raise ValueError(f"tolerances: unknown keys {sorted(unknown)}; known: {', '.join(cls.FIELDS)}, source")
        return cls(**{k: {str(n): float(v) for n, v in (d.get(k) or {}).items()} for k in cls.FIELDS}, source=str(d.get("source", "")))

    def is_empty(self) -> bool:
        """True if no spread is given."""
        return not any(getattr(self, k) for k in self.FIELDS)


def _layers_of(v) -> list:
    if v is None:
        return []
    if isinstance(v, str) or (len(v) == 2 and all(isinstance(x, int) for x in v)):
        return [_layer(v)]
    return [_layer(x) for x in v]


def _from_dict(d: dict, source: str = "") -> Technology:
    version = int(d.get("version", 1))
    if version not in (1, 2):
        raise ValueError(f"{source}: technology version {version}; this lightsim reads versions 1 and 2")
    layer_map = {str(k): _layer(v) for k, v in (d.get("layer_map") or {}).items()}
    layers = d.get("layers", d.get("layer", []))
    if isinstance(layers, dict):
        layers = [{"name": k, **v} for k, v in layers.items()]
    levels = []
    for i, t in enumerate(layers):
        th = float(t["thickness"])
        spec = t.get("layer", t.get("gds"))
        expr = None
        if isinstance(spec, str) and _bool.is_expression(spec):
            expr = spec
            lays = _bool.layers_of_expression(spec, layer_map)
        else:
            lays = _layers_of(spec)
        levels.append(
            Level(
                name=str(t["name"]),
                zmin=float(t.get("zmin", 0.0)),
                thickness=th,
                material=str(t.get("material", "air")),
                layers=lays,
                sidewall_angle=float(t.get("sidewall_angle", 0.0) or 0.0),
                mesh_order=int(t.get("mesh_order", 3) or 3),
                subtract=_layers_of(t.get("subtract")),
                expr=expr,
                width_to_z=float(t.get("width_to_z", 0.0) or 0.0),
            )
        )
    mats = d.get("materials", d.get("material", []))
    if isinstance(mats, dict):
        mats = [{"name": k, **v} for k, v in mats.items()]
    base = Path(source).parent if source else Path(".")
    materials = {str(m["name"]): Material(str(m["name"]), m.get("index"), m.get("lightsim"), _nk_of(m, base)) for m in mats}
    xs = {str(k): dict(v) for k, v in (d.get("cross_sections") or {}).items()}
    for v in xs.values():
        if "layer" in v and isinstance(v["layer"], str) and v["layer"] in layer_map:
            v["layer"] = layer_map[v["layer"]]
        elif "layer" in v:
            try:
                v["layer"] = _layer(v["layer"])
            except ValueError:
                pass  # a name the layer map may resolve later
    return Technology(
        levels,
        materials,
        float(d.get("wavelength_um", 1.55)),
        d.get("background"),
        version,
        name=str(d.get("name", "")),
        layer_map=layer_map,
        cross_sections=xs,
        ports=d.get("ports"),
        tolerances=Tolerances.from_dict(d.get("tolerances")),
    )


def _nk_of(m: dict, base: Path):
    """The ``nk`` rows of a material entry: inline rows, or ``nk_file`` (CSV or
    whitespace columns wavelength_um, n, k; ``#`` comments; relative to the
    technology file)."""
    if m.get("nk") is not None:
        rows = [[float(x) for x in r] + [0.0] * (3 - len(r)) for r in m["nk"]]
        return rows
    if m.get("nk_file"):
        import numpy as np

        p = Path(m["nk_file"])
        p = p if p.is_absolute() else base / p
        txt = [ln.split("#")[0].replace(",", " ").split() for ln in p.read_text().splitlines()]
        rows = []
        for t in txt:
            try:
                vals = [float(x) for x in t]
            except ValueError:  # a header line
                continue
            if vals:
                rows.append((vals + [0.0, 0.0])[:3])
        return np.asarray(rows).tolist()
    return None


def _read_mapping(path) -> dict:
    """The mapping a technology file holds (``.toml``, ``.yaml``/``.yml`` or
    ``.json``)."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            try:
                import tomli as tomllib
            except ModuleNotFoundError as e:
                raise ImportError("reading a TOML technology file on Python 3.10 needs tomli (pip install tomli); Python 3.11 and later read it without it") from e
        return tomllib.loads(path.read_text())
    if suf in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ImportError("reading a YAML technology file needs PyYAML (pip install pyyaml); TOML and JSON need nothing") from e
        return yaml.safe_load(path.read_text())
    return json.loads(path.read_text())


def read_technology(path) -> Technology:
    """Read a technology file: ``.toml`` (gamma's stack), ``.yaml``/``.yml``
    or ``.json`` (lightsim's form)."""
    return _from_dict(_read_mapping(path), str(Path(path)))


def technology_from_gdsfactory(layer_stack=None, material_index: dict | None = None, wavelength_um: float = 1.55, exclude=None) -> Technology:
    """Convert a gdsfactory ``LayerStack`` (default: the active PDK's).

    Levels on the wafer layer or with ``background=True`` become wafer
    levels; a level on a derived layer gets its expression (``A - B - ...``
    as a ``subtract`` list, any other as a layer expression); the levels
    lightsim skips by default (substrate, metals, vias) are left out unless
    ``exclude`` says otherwise. Materials get the index from
    ``material_index`` or :data:`lightsim.gds.MATERIAL_INDEX` (a material
    with neither keeps no index: give it one, or a ``lightsim`` name, before
    simulating). ``width_to_z`` and ``sidewall_angle`` are kept.
    """
    import gdsfactory as gf

    from ..gds import DEFAULT_EXCLUDE, MATERIAL_INDEX, _is_wafer_level

    ls = layer_stack or gf.get_active_pdk().layer_stack
    exclude = DEFAULT_EXCLUDE if exclude is None else exclude
    idx = {**MATERIAL_INDEX, **{k.lower(): v for k, v in (material_index or {}).items()}}
    levels, skipped = [], []
    for name, lev in ls.layers.items():
        if name in exclude:
            continue
        layers, subtract, expr = [], [], None
        if not _is_wafer_level(name, lev, None):
            try:
                base, subtract = _derived(lev.layer, gf)
                layers = [base]
            except ValueError:
                try:
                    expr = _expression(lev.layer, gf)
                except ValueError:
                    skipped.append(name)
                    continue
                layers = _bool.layers_of_expression(expr)
        levels.append(
            Level(
                name,
                float(lev.zmin),
                float(lev.thickness),
                str(lev.material).lower(),
                layers,
                float(getattr(lev, "sidewall_angle", 0.0) or 0.0),
                int(getattr(lev, "mesh_order", 3) or 3),
                subtract,
                expr,
                float(getattr(lev, "width_to_z", 0.0) or 0.0),
            )
        )
    if skipped:
        warnings.warn(f"levels on layers lightsim cannot read left out: {', '.join(skipped)}", stacklevel=2)
    mats = {l.material: Material(l.material, idx.get(l.material)) for l in levels}
    return Technology(levels, mats, wavelength_um)


def _expression(layer, gf) -> str:
    """A gdsfactory layer (logical or derived, any operation) as a layer expression."""
    if type(layer).__name__ == "DerivedLayer":
        op = {"-": "-", "not": "-", "and": "&", "&": "&", "or": "+", "+": "+", "|": "+", "xor": "^", "^": "^"}.get(str(layer.operation))
        if op is None:
            raise ValueError(layer.operation)
        return f"({_expression(layer.layer1, gf)} {op} {_expression(layer.layer2, gf)})"
    l, d = _layer_tuple(getattr(layer, "layer", layer), gf)
    return f"{l}/{d}"


def _layer_tuple(inner, gf) -> tuple[int, int]:
    """``(layer, datatype)`` of a gdsfactory layer: the enumeration member's
    own numbers when it has them (they do not depend on the active kit)."""
    l, d = getattr(inner, "layer", None), getattr(inner, "datatype", None)
    if isinstance(l, int) and isinstance(d, int) and l >= 0 and d >= 0:
        return l, d
    return tuple(int(x) for x in gf.get_layer_tuple(inner))


def _derived(layer, gf):
    """``(base, [subtracted, ...])`` of a gdsfactory layer: a logical layer, or
    a derived layer of the form ``A - B - C``; anything else raises ValueError."""
    if type(layer).__name__ == "DerivedLayer":
        if layer.operation not in ("-", "not"):
            raise ValueError(layer.operation)
        base, sub = _derived(layer.layer1, gf)
        b2, s2 = _derived(layer.layer2, gf)
        if s2:
            raise ValueError("nested")
        return base, sub + [b2]
    return _layer_tuple(getattr(layer, "layer", layer), gf), []


def read_lyp(path) -> dict:
    """Layer names of a KLayout layer-properties file: ``{(layer, datatype): name}``.

    Groups are walked; entries with wildcards (``*/*``) are skipped."""
    import re
    import xml.etree.ElementTree as ET

    out = {}
    root = ET.parse(path).getroot()
    for p in [e for e in root.iter() if e.tag in ("properties", "group-members")]:
        src = (p.findtext("source") or "").strip()
        m = re.match(r"^(\d+)/(\d+)", src)
        if m:
            name = (p.findtext("name") or "").strip()
            out[(int(m.group(1)), int(m.group(2)))] = name or f"{m.group(1)}/{m.group(2)}"
    return out


def _d25_scripts(folder: Path, lyt_root) -> list[str]:
    texts = []
    if lyt_root is not None:  # older KLayout: the script inside the technology file
        for e in lyt_root.iter("d25"):
            src = e.findtext("src")
            if src and src.strip():
                texts.append(src)
    for f in sorted(folder.rglob("*.lyd25")):
        import xml.etree.ElementTree as ET

        try:
            t = ET.parse(f).getroot().findtext("text")
        except ET.ParseError:
            t = f.read_text()
        if t:
            texts.append(t)
    return texts


def _d25_expr(src: str, env: dict) -> str:
    """A KLayout 2.5-D layer expression as a lightsim layer expression."""
    import re

    out = re.sub(r"input\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", lambda m: f"{m.group(1)}/{m.group(2) or 0}", src)
    if ".sized" in out or ".size" in out:
        raise ValueError(f"sized layers are not read: {src.strip()}")
    out = re.sub(r"\.(and|or|not|xor)\(", lambda m: {"and": " & (", "or": " + (", "not": " - (", "xor": " ^ ("}[m.group(1)], out)

    def var(m):
        n = m.group(0)
        return f"({env[n]})" if n in env else n

    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", var, out)


def read_klayout_technology(path, materials: dict | None = None, wavelength_um: float = 1.55) -> Technology:
    """A technology from a KLayout technology folder (or its ``.lyt`` file).

    Reads the name (``<name>``), the layer names from the layer-properties
    file the ``.lyt`` names (else any ``.lyp`` in the folder), and, if the
    kit has one, the 2.5-D view script (``d25/*.lyd25``, or ``<d25><src>``
    in older ``.lyt`` files): its ``input(layer, datatype)`` layers, the
    booleans between them and each ``z(layer, zstart:, zstop:|height:,
    name:)`` level. A KLayout technology carries no materials; they come
    from ``materials`` (``{level name or layer name: material}``), else
    from level names written as gdsfactory writes them (``"core: si
    3/0"``), else the level is given the material ``"unknown"`` with a
    warning. A folder without a 2.5-D script gives a technology with the
    layer map and no levels: add the stack from a lightsim technology file
    (:func:`lightsim.pdk.from_klayout` takes one).
    """
    import re
    import xml.etree.ElementTree as ET

    p = Path(path)
    folder = p if p.is_dir() else p.parent
    lyts = [p] if p.is_file() else sorted(folder.rglob("*.lyt"))
    root = ET.parse(lyts[0]).getroot() if lyts else None
    name = (root.findtext("name") or "").strip() if root is not None else folder.name
    lyp = None
    if root is not None and (root.findtext("layer-properties_file") or "").strip():
        cand = folder / root.findtext("layer-properties_file").strip()
        lyp = cand if cand.exists() else None
    if lyp is None:
        found = sorted(folder.rglob("*.lyp"), key=lambda f: (len(f.relative_to(folder).parts), f.name))
        lyp = found[0] if found else None
    names = read_lyp(lyp) if lyp else {}
    layer_map = {}
    for k, v in names.items():
        layer_map.setdefault(v, k)
    by_layer = {v: k for k, v in layer_map.items()}
    materials = {str(k): str(v) for k, v in (materials or {}).items()}
    levels, unknown = [], []
    for text in _d25_scripts(folder, root):
        env = {}
        for raw in text.splitlines():
            line = raw.split("#")[0].strip()
            if not line:
                continue
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
            if m and not line.startswith("z("):
                try:
                    env[m.group(1)] = _d25_expr(m.group(2), env)
                except ValueError as e:
                    warnings.warn(f"{name}: {e}", stacklevel=2)
                continue
            m = re.match(r"^z\((.*)\)\s*$", line)
            if not m:
                continue
            body = m.group(1)
            kw = dict(re.findall(r"(\w+)\s*:\s*('[^']*'|\"[^\"]*\"|[-+0-9.eE]+)", body))
            first = re.split(r",\s*\w+\s*:", body, maxsplit=1)[0]
            try:
                expr = _d25_expr(first, env)
            except ValueError as e:
                warnings.warn(f"{name}: {e}", stacklevel=2)
                continue
            z0 = float(kw.get("zstart", 0.0))
            th = float(kw["height"]) if "height" in kw else float(kw.get("zstop", z0)) - z0
            label = kw.get("name", "").strip("'\"")
            mm = re.match(r"^\s*([^:]+?)\s*:\s*(\S+)", label)
            lname = mm.group(1) if mm else (label or expr)
            lays = _bool.layers_of_expression(expr)
            mat = materials.get(lname) or next((materials[by_layer[l]] for l in lays if by_layer.get(l) in materials), None)
            if mat is None and mm:
                mat = mm.group(2)
            if mat is None:
                mat = "unknown"
                unknown.append(lname)
            single = len(lays) == 1 and not _bool.is_expression(expr.strip("() "))
            levels.append(Level(lname, z0, th, mat, lays, expr=None if single else expr))
    if unknown:
        warnings.warn(f"{name}: no material for levels {unknown}; pass materials={{level: material}}", stacklevel=2)
    mats = {}
    for l in levels:
        if l.material not in mats:
            mats[l.material] = Material(l.material, lightsim=_library_name(l.material))
    return Technology(levels, mats, wavelength_um, name=name, layer_map=layer_map, version=2)


def _library_name(material: str) -> str | None:
    """The :mod:`lightsim.materials` name of ``material``, if the library has it."""
    from .. import materials as _m

    try:
        return _m._resolve(material)
    except (KeyError, ValueError):
        return None
