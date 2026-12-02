"""Process design kits for simulation: import a fab's kit, point at a cell, simulate.

A :class:`Pdk` is a :class:`lightsim.layout.Technology` (the layer stack,
materials, derived layers, sidewall angles) with what a kit adds: the layer
map (names and GDS numbers), cross-sections, the pin convention of its cells
and the process tolerances it publishes. Loaders::

    import lightsim.pdk as lp

    pdk = lp.load("ubcpdk")                    # an installed gdsfactory kit
    pdk = lp.load("/path/to/kit")              # a KLayout technology folder or a lightsim file
    pdk = lp.from_gdsfactory(gf_pdk_object)
    pdk = lp.from_klayout("kit/klayout", stack="kit/lightsim.yaml")
    pdk = lp.from_file("process.yaml")         # lightsim's technology file
    sp = pdk.simulate("ring.gds", ports="siepic", wavelengths=...)

``lp.load`` also finds kits that packages register under the
``lightsim.pdks`` entry-point group, and those registered at run time with
:func:`register`. Licensed kits are never bundled or downloaded: they load
from the path or package the user already has.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .layout import booleans
from .layout.gds import Layout, _layer, read_gds
from .layout.technology import Level, Material, Technology, Tolerances, read_klayout_technology, read_technology, technology_from_gdsfactory

__all__ = [
    "Pdk",
    "Tolerances",
    "available",
    "from_file",
    "from_gdsfactory",
    "from_klayout",
    "load",
    "register",
]

ENTRY_POINT_GROUP = "lightsim.pdks"

# installed packages that hold gdsfactory kits, tried by load(name)
GDSFACTORY_KITS = {
    "generic": "gdsfactory.gpdk",
    "gpdk": "gdsfactory.gpdk",
    "cspdk": "cspdk",
    "ubcpdk": "ubcpdk",
    "gf180": "gf180",
    "gf180mcu": "gf180mcu",
    "sky130": "sky130",
    "qpdk": "qpdk",
    "vtt": "vtt",
}


@dataclass
class Pdk(Technology):
    """A process kit for simulation: a :class:`~lightsim.layout.Technology`
    with the kit's layer map, cross-sections, pin convention and tolerances.

    Attributes beyond the technology's: ``source`` (where it was loaded
    from) and ``licence`` (as the kit's package states it, if known).
    """

    source: str = ""
    licence: str | None = None
    gdsfactory_pdk: object = field(default=None, repr=False, compare=False)

    @classmethod
    def from_technology(cls, tech: Technology, **kw) -> "Pdk":
        """A :class:`Pdk` holding the fields of ``tech``."""
        names = [f for f in Technology.__dataclass_fields__]
        return cls(**{n: copy.deepcopy(getattr(tech, n)) for n in names}, **kw)

    # -- kit queries --------------------------------------------------------
    def describe(self) -> str:
        """A short text: levels, layer map size, cross-sections, tolerances."""
        lines = [f"{self.name or 'kit'} ({self.source})" + (f", licence {self.licence}" if self.licence else "")]
        for l in self.levels:
            what = l.expr or (" + ".join(f"{a}/{b}" for a, b in l.layers) + ("".join(f" - {a}/{b}" for a, b in l.subtract)) if l.layers else "wafer")
            lines.append(f"  {l.name:<16} {what:<28} z {l.zmin:g}..{l.zmax:g} um  {l.material}" + (f"  sidewall {l.sidewall_angle:g} deg" if l.sidewall_angle else ""))
        lines.append(f"  {len(self.layer_map)} named layers, {len(self.cross_sections)} cross-sections, ports: {self.ports!r}")
        t = self.tolerances
        lines.append("  tolerances: " + ("none published" if t is None or t.is_empty() else ", ".join(f"{k} {getattr(t, k)}" for k in t.FIELDS if getattr(t, k))))
        return "\n".join(lines)

    def with_tolerances(self, tolerances: Tolerances | dict) -> "Pdk":
        """A copy with ``tolerances`` (from the kit's documentation)."""
        out = copy.copy(self)
        out.tolerances = tolerances if isinstance(tolerances, Tolerances) else Tolerances.from_dict(tolerances)
        return out

    # -- cells --------------------------------------------------------------
    def cell(self, cell, gds_cell: str | None = None):
        """``(Layout, ports)`` of a cell.

        ``cell``: a GDSII path, a :class:`~lightsim.layout.Layout`, a
        gdsfactory component, or the name of a cell of a gdsfactory kit
        (with its keyword arguments as a ``(name, {...})`` pair). ``ports``
        is the port list of a gdsfactory component, else ``None`` (the
        kit's pin convention then applies).
        """
        if isinstance(cell, Layout):
            return cell, None
        if isinstance(cell, str | os.PathLike) and str(cell).lower().endswith((".gds", ".gds2", ".gdsii")):
            return read_gds(cell, gds_cell), None
        comp = cell
        if isinstance(cell, str) or (isinstance(cell, tuple) and len(cell) == 2 and isinstance(cell[0], str)):
            if self.gdsfactory_pdk is None:
                raise ValueError(f"{cell!r} is not a GDSII file, and this kit was not loaded from gdsfactory, so it has no cells by name")
            name, kw = (cell, {}) if isinstance(cell, str) else cell
            self.gdsfactory_pdk.activate()
            comp = self.gdsfactory_pdk.get_component(name, **kw)
        if hasattr(comp, "write_gds") and hasattr(comp, "ports"):
            import tempfile

            import gdsfactory as gf

            with tempfile.TemporaryDirectory() as d:
                path = comp.write_gds(Path(d) / "cell.gds")
                lay = read_gds(path)
            ports = []
            for p in comp.ports:
                if getattr(p, "port_type", "optical") != "optical":
                    continue
                ports.append({"name": p.name, "x": float(p.center[0]), "y": float(p.center[1]), "width": float(p.width), "orientation": float(p.orientation) % 360.0, "layer": list(gf.get_layer_tuple(p.layer))})
            return lay, ports
        raise TypeError(f"cannot read a cell from {type(cell).__name__}")

    def for_simulation(self, layout: Layout | None = None, exclude=(), wavelength_m: float | None = None) -> Technology:
        """The technology to simulate with: levels in ``exclude`` left out,
        and patterned levels whose material has no index left out with a
        warning (metals and heaters of photonic kits, until given one)."""
        lam = wavelength_m or self.wavelength_um * 1e-6
        known = self.material_index(lam)
        from .gds import MATERIAL_INDEX

        keep, dropped = [], []
        for l in self.levels:
            if l.name in exclude:
                continue
            m = l.material.lower()
            if m not in known and m not in MATERIAL_INDEX:
                if layout is not None and l.layers and not any(layout.polygons.get(s) for s in l.layers):
                    continue
                dropped.append(f"{l.name} ({l.material})")
                continue
            keep.append(l)
        if dropped:
            warnings.warn(f"{self.name or 'kit'}: levels without a refractive index left out: {', '.join(dropped)}; give their materials an index (pdk.materials[name] = Material(name, index=...)) to include them", stacklevel=3)
        t = Technology.__new__(Technology)
        t.__dict__.update({k: getattr(self, k) for k in Technology.__dataclass_fields__})
        t.levels = keep
        return t

    def _prepare(self, cell, ports, gds_cell, exclude, kw):
        lay, comp_ports = self.cell(cell, gds_cell)
        ports = ports if ports is not None else (comp_ports if comp_ports is not None else self.ports)
        if ports is None:
            raise ValueError("no ports: pass ports= (a port file, a list, 'siepic', 'gdsfactory' or a pins dict); this kit names no pin convention")
        if isinstance(ports, dict):  # a pins convention: layer names through the layer map
            ports = {k: (_layer_str(self.layer(v)) if k.endswith("_layer") and isinstance(v, str) and v in self.layer_map else v) for k, v in ports.items()}
        wl = kw.get("wavelengths")
        tech = self.for_simulation(lay, exclude, float(np.mean(wl)) if wl is not None else None)
        if kw.get("is_3d", True) and any(l.sidewall_angle for l in tech.levels):
            kw.setdefault("sidewall_slices", 4)
        return lay, tech, ports

    def simulate(self, cell, ports=None, *, gds_cell: str | None = None, exclude=(), **kwargs):
        """S-parameters of a cell in this kit's process (an
        :class:`~lightsim.layout.SParameters`).

        ``cell`` as in :meth:`cell`; ``ports`` defaults to the component's
        ports or the kit's pin convention. In 3-D, sloped sidewalls are
        modelled with 4 slices in z unless ``sidewall_slices`` says
        otherwise. The
        other arguments are those of :func:`lightsim.layout.sparameters`
        (``wavelengths``, ``is_3d``, ``resolution``, ``device``, ...).
        """
        from . import layout as _layout

        lay, tech, ports = self._prepare(cell, ports, gds_cell, exclude, kwargs)
        return _layout.sparameters(lay, tech, ports, **kwargs)

    def simulation(self, cell, ports=None, *, gds_cell: str | None = None, exclude=(), sources=None, **kwargs) -> dict:
        """The simulations of :meth:`simulate`, one per source, without running
        (as :func:`lightsim.layout.simulation`)."""
        from . import layout as _layout

        lay, tech, ports = self._prepare(cell, ports, gds_cell, exclude, kwargs)
        return _layout.simulation(lay, tech, ports, sources=sources, **kwargs)


def _layer_str(l) -> str:
    return f"{l[0]}/{l[1]}"


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------


def from_file(path) -> Pdk:
    """A kit from lightsim's technology file (TOML, YAML or JSON; versions 1 and 2)."""
    t = read_technology(path)
    return Pdk.from_technology(t, source=str(path))


def from_klayout(path, stack=None, materials: dict | None = None, wavelength_um: float = 1.55) -> Pdk:
    """A kit from a KLayout technology folder (``.lyt``, ``.lyp``, 2.5-D
    script), as :func:`lightsim.layout.read_klayout_technology` reads it.

    ``stack``: a lightsim technology file (or :class:`Technology`) with the
    process the KLayout files do not carry (levels, materials, sidewall
    angles, tolerances); its levels replace those of the 2.5-D script, and
    layer names in its expressions resolve through the KLayout layer map.
    ``materials``: ``{level or layer name: material}`` for the 2.5-D levels.
    """
    k = read_klayout_technology(path, materials=materials, wavelength_um=wavelength_um)
    pdk = Pdk.from_technology(k, source=str(path))
    if stack is not None:
        s = stack if isinstance(stack, Technology) else _read_stack(stack, k.layer_map)
        pdk.levels = copy.deepcopy(s.levels)
        pdk.materials = copy.deepcopy(s.materials)
        pdk.wavelength_um = s.wavelength_um
        pdk.background = s.background
        pdk.layer_map = {**k.layer_map, **s.layer_map}
        pdk.cross_sections = s.cross_sections or pdk.cross_sections
        pdk.ports = s.ports if s.ports is not None else pdk.ports
        pdk.tolerances = s.tolerances
        pdk.name = s.name or pdk.name
        pdk.source = f"{path} + {stack}" if not isinstance(stack, Technology) else str(path)
    return pdk


def _read_stack(path, layer_map: dict) -> Technology:
    """A technology file whose expressions may use the names of ``layer_map``."""
    import json

    p = Path(path)
    try:
        return read_technology(p)
    except KeyError:
        pass
    # names the file does not map itself: read it again with the KLayout map
    from .layout.technology import _from_dict

    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        d = yaml.safe_load(p.read_text())
    elif p.suffix.lower() == ".toml":
        import tomllib

        d = tomllib.loads(p.read_text())
    else:
        d = json.loads(p.read_text())
    d["layer_map"] = {**{k: list(v) for k, v in layer_map.items()}, **(d.get("layer_map") or {})}
    d.setdefault("version", 2)
    return _from_dict(d, str(p))


def _licence_of(module: str) -> str | None:
    import importlib.metadata as md

    top = module.split(".")[0]
    try:
        dists = md.packages_distributions().get(top, [top])
        meta = md.metadata(dists[0])
    except Exception:
        return None
    lic = meta.get("License-Expression")
    if lic:
        return lic
    cls = [c.split("::")[-1].strip() for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    if cls:
        return cls[0]
    text = (meta.get("License") or "").strip()
    if text:
        return text.splitlines()[0][:60]
    try:  # the licence file the package ships: its first line names it
        for f in md.distribution(dists[0]).files or []:
            if f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING")):
                first = next((ln.strip() for ln in f.read_text().splitlines() if ln.strip()), "")
                return first[:60] or None
    except Exception:
        pass
    return None


def _find_gdsfactory_pdk(module: str):
    import gdsfactory as gf

    mod = importlib.import_module(module)
    for k in ("PDK", "pdk"):
        v = getattr(mod, k, None)
        if isinstance(v, gf.Pdk):
            return v
    for k in ("get_pdk", "get_generic_pdk"):
        f = getattr(mod, k, None)
        if callable(f):
            v = f()
            if isinstance(v, gf.Pdk):
                return v
    found = [v for v in vars(mod).values() if isinstance(v, gf.Pdk)]
    if len(found) == 1:
        return found[0]
    # a package of several kits (Cornerstone's cspdk: si220, sin300, ...)
    import pkgutil

    subs = []
    for info in pkgutil.iter_modules(getattr(mod, "__path__", []) or []):
        if info.name.startswith("_"):
            continue
        try:
            sub = importlib.import_module(f"{module}.{info.name}")
        except Exception:
            continue
        if any(isinstance(getattr(sub, k, None), gf.Pdk) for k in ("PDK", "pdk")):
            subs.append(f"{module}.{info.name}")
    if subs:
        raise LookupError(f"{module} holds several kits; load one of: {', '.join(subs)}")
    raise LookupError(f"{module} has no gdsfactory PDK (no PDK, get_pdk())")


def from_gdsfactory(pdk=None, material_index: dict | None = None, wavelength_um: float = 1.55, exclude=None) -> Pdk:
    """A kit from a gdsfactory PDK: a ``gdsfactory.Pdk`` object, the name of
    an installed package that holds one (``"ubcpdk"``, ``"cspdk.si220"``,
    ``"generic"``), or ``None`` for the active PDK.

    The layer stack is converted by
    :func:`lightsim.layout.technology_from_gdsfactory` (derived layers as
    expressions, sidewall angles kept; ``exclude`` as there), the layer map
    is the kit's ``LAYER`` enumeration, the cross-sections are those the kit
    registers (width and layer), and the cells' ports are gdsfactory's.
    The kit becomes gdsfactory's active PDK.
    gdsfactory kits publish no process tolerances: ``tolerances`` is
    ``None`` (add the kit documentation's with :meth:`Pdk.with_tolerances`).
    """
    import gdsfactory as gf

    module = None
    if pdk is None:
        pdk = gf.get_active_pdk()
    elif isinstance(pdk, str):
        module = GDSFACTORY_KITS.get(pdk, pdk)
        pdk = _find_gdsfactory_pdk(module)
    pdk.activate()  # gdsfactory resolves layer names through the active kit
    layer_map = {}
    for m in list(pdk.layers or []):
        try:
            layer_map[str(m.name)] = tuple(int(v) for v in tuple(m))
        except (TypeError, ValueError):
            continue
    ls = pdk.layer_stack
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tech = technology_from_gdsfactory(ls, material_index=material_index, wavelength_um=wavelength_um, exclude=exclude) if ls is not None else Technology([], {}, wavelength_um)
    for x in w:
        warnings.warn(str(x.message), x.category, stacklevel=2)
    xs = {}
    for name in list(pdk.cross_sections or {}):
        try:
            x = pdk.get_cross_section(name)
            xs[name] = {"width": float(x.width), "layer": tuple(int(v) for v in gf.get_layer_tuple(x.layer))}
        except Exception:
            continue
    out = Pdk.from_technology(tech, source=f"gdsfactory PDK {module or pdk.name}", licence=_licence_of(module or type(pdk).__module__))
    out.name = str(pdk.name)
    out.layer_map = layer_map
    out.cross_sections = xs
    out.ports = "gdsfactory"
    out.gdsfactory_pdk = pdk
    out.version = 2
    return out


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

_REGISTRY: dict = {}


def register(name: str, loader) -> None:
    """Register a kit under ``name``: ``loader`` is a :class:`Pdk`, a
    :class:`Technology`, a path, a gdsfactory PDK or a function returning
    one of these. A package registers its kit for every user with an entry
    point in the ``lightsim.pdks`` group::

        [project.entry-points."lightsim.pdks"]
        myfab_sin = "myfab_kit.lightsim:load"
    """
    _REGISTRY[str(name)] = loader


def _entry_points() -> dict:
    import importlib.metadata as md

    try:
        eps = md.entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:  # Python < 3.10 API
        eps = md.entry_points().get(ENTRY_POINT_GROUP, [])
    return {e.name: e for e in eps}


def available() -> dict:
    """Kits ``load`` can find: ``{name: where}`` for the registered ones, the
    entry points, and the installed gdsfactory kit packages."""
    out = {k: "registered" for k in _REGISTRY}
    out.update({k: f"entry point {e.value}" for k, e in _entry_points().items() if k not in out})
    for k, mod in GDSFACTORY_KITS.items():
        if k in out:
            continue
        try:
            if importlib.util.find_spec(mod.split(".")[0]) is not None and importlib.util.find_spec("gdsfactory") is not None:
                out[k] = f"gdsfactory kit {mod}"
        except (ImportError, ValueError):
            continue
    return out


def _as_pdk(obj, name: str) -> Pdk:
    if callable(obj) and not isinstance(obj, Technology | str | os.PathLike) and not type(obj).__name__ == "Pdk":
        obj = obj()
    if isinstance(obj, Pdk):
        return obj
    if isinstance(obj, Technology):
        return Pdk.from_technology(obj, source=name)
    if isinstance(obj, str | os.PathLike):
        return load(obj)
    if type(obj).__name__ == "Pdk" and hasattr(obj, "layer_stack"):
        return from_gdsfactory(obj)
    raise TypeError(f"kit {name!r}: cannot make a Pdk from {type(obj).__name__}")


def _load_path(p: Path, **kw) -> Pdk:
    if p.is_dir():
        stack = kw.pop("stack", None)
        if stack is None:
            for cand in ("lightsim.yaml", "lightsim.yml", "lightsim.json", "lightsim.toml"):
                found = sorted(p.rglob(cand))
                if found:
                    stack = found[0]
                    break
        if any(p.rglob("*.lyt")) or any(p.rglob("*.lyp")):
            return from_klayout(p, stack=stack, **kw)
        if stack is not None:
            return from_file(stack)
        raise ValueError(f"{p}: neither a KLayout technology (.lyt, .lyp) nor a lightsim technology file (lightsim.yaml) found")
    if p.suffix.lower() == ".lyt":
        return from_klayout(p, **kw)
    return from_file(p)


def load(name, **kwargs) -> Pdk:
    """Load a kit by name or path.

    In order: a kit registered with :func:`register`; an entry point of the
    ``lightsim.pdks`` group; an existing path (a KLayout technology folder,
    with a ``lightsim.yaml`` stack inside it if there is one, a ``.lyt``
    file, or a lightsim technology file); an installed gdsfactory kit
    (``"generic"``, ``"ubcpdk"``, ``"cspdk.si220"``, ``"qpdk"``, ...).
    ``kwargs`` go to the loader (``stack=``, ``materials=``,
    ``material_index=``, ...).
    """
    key = str(name)
    if key in _REGISTRY:
        return _as_pdk(_REGISTRY[key], key)
    eps = _entry_points()
    if key in eps:
        return _as_pdk(eps[key].load(), key)
    p = Path(os.path.expanduser(key))
    if p.exists():
        return _load_path(p, **kwargs)
    module = GDSFACTORY_KITS.get(key, key)
    try:
        spec = importlib.util.find_spec(module.split(".")[0])
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        return from_gdsfactory(module, **kwargs)
    known = ", ".join(sorted(available())) or "none"
    raise LookupError(f"no kit {key!r}: not registered, not an entry point, not a path, not an installed package. Kits found: {known}")
