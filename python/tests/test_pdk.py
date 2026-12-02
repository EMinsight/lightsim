"""Process kits (lightsim.pdk), layer booleans and the technology file, version 2."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import lightsim.layout as ll
import lightsim.pdk as lp
from lightsim.layout import booleans as lb

KIT = Path(__file__).parent / "fixtures" / "pdk_kit" / "examplefab_sin"
um = 1e-6


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


# --- booleans ---------------------------------------------------------------


def test_offsets_against_closed_forms():
    r = rect(0, 0, 2, 1)
    assert lb.area([r]) == pytest.approx(2.0, abs=1e-12)
    for d in (0.05, 0.1, -0.1, -0.3):
        assert lb.area(lb.offset([r], d)) == pytest.approx((2 + 2 * d) * (1 + 2 * d), rel=1e-9)
    # rounded growth: the Minkowski sum with a disc, wh + 2d(w + h) + pi d^2
    d = 0.1
    # (arcs in steps of at least 0.35 degrees: the corner discs within 2e-4)
    assert lb.area(lb.offset([r], d, join="round", tolerance=1e-7)) - (2 + 2 * d * 3) == pytest.approx(math.pi * d * d, rel=2e-4)
    # a square ring (keyhole, as GDSII draws a polygon with a hole): the hole shrinks
    k = np.array([(0, 0), (4, 0), (4, 4), (0, 4), (0, 1), (1, 1), (1, 3), (3, 3), (3, 1), (0, 1)], dtype=float)
    assert lb.area([k]) == pytest.approx(12.0)
    g = lb.offset([k], 0.25)
    assert lb.area(g) == pytest.approx(4.5**2 - 1.5**2, rel=1e-9)
    assert len(g) == 1 and len(g[0]) == 2  # one polygon, one hole
    # shrinking a line narrower than twice the bias removes it
    assert lb.offset([rect(0, 0, 10, 0.1)], -0.06) == []
    # growing two lines closes the gap between them
    assert len(lb.offset([rect(0, 0, 1, 1), rect(1.1, 0, 2, 1)], 0.06)) == 1


def test_booleans_and_expressions():
    polys = {(1, 0): [rect(0, 0, 4, 1)], (2, 0): [rect(1, 0, 2, 1)], (3, 0): [rect(0, 0, 4, 0.5)]}
    m = {"WG": (1, 0), "ETCH": (2, 0), "SLAB": (3, 0)}
    assert lb.area(lb.evaluate("1/0 - 2/0", polys)) == pytest.approx(3.0)
    # Python's precedence, as gdsfactory's derived layers: - binds tighter than &
    assert lb.area(lb.evaluate("WG - ETCH & SLAB", polys, m)) == pytest.approx(1.5)
    assert lb.area(lb.evaluate("(WG - ETCH) & SLAB", polys, m)) == pytest.approx(1.5)
    assert lb.area(lb.evaluate("WG - (ETCH & SLAB)", polys, m)) == pytest.approx(3.5)
    assert lb.area(lb.evaluate("WG ^ SLAB", polys, m)) == pytest.approx(2.0)
    assert lb.area(lb.evaluate("ETCH or SLAB", polys, m)) == pytest.approx(2.5)
    assert lb.layers_of_expression("WG - ETCH & SLAB", m) == [(1, 0), (2, 0), (3, 0)]
    with pytest.raises(KeyError):
        lb.evaluate("WG - NOPE", polys, m)
    with pytest.raises(ValueError):
        lb.evaluate("WG - (ETCH", polys, m)


def _even_odd(ring, X, Y):
    """The even-odd test of lightsim's rasterizer (geometry.rs point_in_polygon)."""
    inside = np.zeros(X.shape, bool)
    n = len(ring)
    for i in range(n):
        (xi, yi), (xj, yj) = ring[i], ring[i - 1]
        if yi == yj:
            continue
        cross = (yi > Y) != (yj > Y)
        xc = xi + (Y - yi) * (xj - xi) / (yj - yi)
        inside ^= cross & (X < xc)
    return inside


def test_paintable_ring_with_hole_rasterizes_as_the_region():
    """A ring with a hole, painted as one even-odd PolySlab ring."""
    shapes = lb.boolean([rect(-1, -1, 1, 1)], [rect(-0.5, -0.5, 0.5, 0.5)], "not")
    ring = lb.to_paintable(shapes[0])
    xs = np.linspace(-1.2, 1.2, 120)  # no sample on an edge
    X, Y = np.meshgrid(xs, xs)
    truth = (np.abs(X) < 1) & (np.abs(Y) < 1) & ~((np.abs(X) < 0.5) & (np.abs(Y) < 0.5))
    assert (_even_odd(ring, X, Y) == truth).all()


# --- the technology file, version 2 -----------------------------------------


def test_version1_files_unchanged(tmp_path):
    t = ll.Technology([ll.Level("core", 0.0, 0.22, "si", [(1, 0)])], {"si": ll.Material("si", 3.476)})
    d = t.to_dict()
    assert d["version"] == 1 and "layer_map" not in d and "tolerances" not in d
    t.write(tmp_path / "t.json")
    assert ll.read_technology(tmp_path / "t.json").to_dict() == d


def test_version2_round_trip(tmp_path):
    pytest.importorskip("yaml")  # the kit's process file is YAML
    # the kit's process file uses the KLayout layer names: the kit loader gives it the map
    pdk = lp.load(KIT)
    assert pdk.name == "examplefab_sin"
    assert pdk.layer_map["SIN"] == (10, 0) and pdk.layer_map["PINREC"] == (90, 0)
    core = pdk.level("core")
    assert core.expr == "SIN - SIN_ETCH" and core.layers == [(10, 0), (11, 0)] and core.sidewall_angle == 8.0
    assert pdk.tolerances.width == {"core": 0.02} and pdk.tolerances.overlay == {"heater": 0.05}
    assert "synthetic" in pdk.tolerances.source
    assert pdk.materials["sin"].n(1.55e-6) == pytest.approx(1.994) and pdk.materials["sin"].n(1.525e-6) == pytest.approx(1.995)
    assert pdk.cross_sections["strip"] == {"width": 1.0, "layer": (10, 0)}
    pdk.write(tmp_path / "kit.json")
    d = json.loads((tmp_path / "kit.json").read_text())
    assert d["version"] == 2 and d["layers"]["core"]["layer"] == "SIN - SIN_ETCH" and d["tolerances"]["index"] == {"sin": 0.002}
    back = lp.from_file(tmp_path / "kit.json")
    assert back.level("core").layers == core.layers and back.tolerances == pdk.tolerances
    assert back.materials["sin"].nk == pdk.materials["sin"].nk


def test_subtract_is_computed():
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25e-6, 5e-6, 0.25e-6)], (2, 0): [rect(2e-6, -1e-6, 3e-6, 1e-6)]})
    t = ll.Technology([ll.Level("core", 0.0, 0.22, "si", [(1, 0)], subtract=[(2, 0)])], {"si": ll.Material("si", 3.476)})
    (core,) = t.stack_layers(lay)
    assert lb.area(core.polygons) == pytest.approx(4e-6 * 0.5e-6, rel=1e-9)


def test_sidewall_slices():
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25e-6, 5e-6, 0.25e-6)]})
    t = ll.Technology([ll.Level("core", 0.0, 0.2, "si", [(1, 0)], sidewall_angle=10.0, width_to_z=0.5)], {"si": ll.Material("si", 3.476)})
    sl = t.stack_layers(lay, sidewall_slices=4)
    assert [s.name for s in sl] == ["core#0", "core#1", "core#2", "core#3"]
    tan = math.tan(math.radians(10))
    for s in sl:
        zc = 0.5 * (s.zmin + s.zmax) - 0.1e-6
        w = 0.5e-6 - 2 * zc * tan
        L = 5e-6 - 2 * zc * tan
        assert lb.area(s.polygons) == pytest.approx(w * L, rel=1e-6)


def test_write_gds_round_trip(tmp_path):
    ring = lb.boolean([rect(-1e-6, -1e-6, 1e-6, 1e-6)], [rect(-0.5e-6, -0.5e-6, 0.5e-6, 0.5e-6)], "not")
    polys = {(1, 0): ring, (2, 5): [rect(0, 0, 1e-6, 2e-6)]}
    ll.write_gds(tmp_path / "x.gds", polys, cell="X", labels=[("o1", 3, 0, 0.0, 1e-6)])
    lay = ll.read_gds(tmp_path / "x.gds")
    assert lay.cell == "X" and lay.layers == [(1, 0), (2, 5)]
    assert lb.area(lay.polygons[(1, 0)]) == pytest.approx(3e-12, rel=1e-6)
    assert lay.labels[0][0] == "o1" and lay.labels[0][4] == pytest.approx(1e-6)


# --- KLayout technology and the synthetic kit -------------------------------


def test_klayout_technology_folder():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = ll.read_klayout_technology(KIT / "klayout")
    assert t.name == "examplefab_sin"
    assert t.layer_map == {"SIN": (10, 0), "SIN_ETCH": (11, 0), "HEATER": (20, 0), "PINREC": (90, 0), "PINTEXT": (91, 0)}
    names = [(l.name, l.material, l.zmin, round(l.thickness, 9)) for l in t.levels]
    assert names == [("core", "sin", 0.0, 0.3), ("slab", "sin", 0.0, 0.1), ("heater", "tin", 1.5, 0.2)]
    assert t.level("core").expr is not None and t.level("heater").expr is None and t.level("heater").layers == [(20, 0)]
    # the 2.5-D booleans are computed
    lay = ll.Layout("c", {(10, 0): [rect(0, 0, 4e-6, 1e-6)], (11, 0): [rect(1e-6, 0, 2e-6, 1e-6)]})
    assert lb.area(t.level_region("core", lay)) == pytest.approx(3e-12, rel=1e-9)
    assert lb.area(t.level_region("slab", lay)) == pytest.approx(1e-12, rel=1e-9)


def _kit_cell(path):
    """A 1 um nitride waveguide with a partial-etch window and box pins on the kit's pin layers."""
    polys = {(10, 0): [rect(0, -0.5e-6, 4e-6, 0.5e-6)], (11, 0): [rect(1.5e-6, -0.5e-6, 2.5e-6, 0.5e-6)]}
    polys[(90, 0)] = [rect(-0.05e-6, -0.5e-6, 0.05e-6, 0.5e-6), rect(3.95e-6, -0.5e-6, 4.05e-6, 0.5e-6)]
    ll.write_gds(path, polys, cell="wg", labels=[("o1", 91, 0, 0.0, 0.0), ("o2", 91, 0, 4e-6, 0.0)])
    return path


def test_licensed_kit_layout_loads_and_simulates(tmp_path):
    """A kit as a foundry ships it (KLayout folder + process notes), loaded
    from its path: nothing is bundled or downloaded."""
    pytest.importorskip("yaml")  # the kit's process file is YAML
    pdk = lp.load(KIT)
    assert pdk.source.startswith(str(KIT))
    gds = _kit_cell(tmp_path / "wg.gds")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sims = pdk.simulation(gds, is_3d=False, effective_index=False, resolution=20, wavelengths=np.array([1.55e-6]), margin=1.0)
    assert sorted(sims) == ["o1@0", "o2@0"]
    assert not any("heater" in str(x.message) for x in w)  # no heater polygons in this cell: nothing to warn about
    sp = pdk.simulate(gds, is_3d=False, effective_index=False, resolution=20, wavelengths=np.array([1.55e-6]), margin=1.0, device="cpu")
    t = abs(sp["o2", "o1"][0])
    assert 0.5 < t <= 1.01


def test_registry_and_entry_points(tmp_path, monkeypatch):
    pytest.importorskip("yaml")  # the kit's process file is YAML
    lp.register("my-kit", lambda: lp.load(KIT))
    assert "my-kit" in lp.available()
    assert lp.load("my-kit").name == "examplefab_sin"
    # a package that registers its kit through the lightsim.pdks entry point
    pkg = tmp_path / "fabkit"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(f"def load():\n    return {str(KIT)!r}\n")
    dist = tmp_path / "fabkit-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: fabkit\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text("[lightsim.pdks]\nfab_sin = fabkit:load\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert "fab_sin" in lp.available()
    assert lp.load("fab_sin").layer_map["SIN"] == (10, 0)
    with pytest.raises(LookupError):
        lp.load("no-such-kit-anywhere")


# --- gdsfactory kits (skipped when the package is not installed) ------------
# gdsfactory keeps one layout database for all kits of a process, and a kit
# with hundreds of layers (sky130, gf180) leaves the generic kit's cells
# empty in it: each kit is loaded in a process of its own here.


def _run(code: str) -> dict:
    import subprocess

    r = subprocess.run([sys.executable, "-c", "import json, warnings\nwarnings.simplefilter('ignore')\n" + code], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "name, level",
    [("generic", "core"), ("ubcpdk", "core"), ("cspdk.si220", "core"), ("qpdk", "M1"), ("sky130", "poly"), ("gf180", None)],
)
def test_gdsfactory_kits(name, level):
    # find, do not import: importing a kit activates it in this process
    for mod in ("gdsfactory", name.split(".")[0] if name != "generic" else "gdsfactory"):
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} is not installed")
    d = _run(
        f"""
import lightsim.pdk as lp
p = lp.load({name!r})
lv = {{l.name: [l.layers, l.subtract, l.expr, l.sidewall_angle, l.width_to_z] for l in p.levels}}
print(json.dumps({{"n_layers": len(p.layer_map), "ports": p.ports, "tol": p.tolerances is None, "levels": lv, "licence": p.licence, "xs": len(p.cross_sections)}}))
"""
    )
    assert d["n_layers"] > 0 and d["ports"] == "gdsfactory" and d["tol"]  # gdsfactory kits publish no tolerances
    if level:
        assert level in d["levels"]
    if name == "generic":
        layers, subtract, expr, angle, wz = d["levels"]["core"]
        assert layers[0] == [1, 0] and subtract and angle == 10.0 and wz == 0.5
        layers, subtract, expr, angle, wz = d["levels"]["shallow_etch"]
        assert expr is not None and sorted(map(tuple, layers)) == [(1, 0), (2, 6)]


def test_gdsfactory_cell_by_name():
    pytest.importorskip("gdsfactory")
    d = _run(
        """
import numpy as np
import lightsim.pdk as lp
pdk = lp.load("generic")
sp = pdk.simulate(("straight", {"length": 3}), is_3d=False, effective_index=False, resolution=20, wavelengths=np.array([1.55e-6]), device="cpu")
print(json.dumps({"t": float(abs(sp["o2", "o1"][0]))}))
"""
    )
    assert 0.9 < d["t"] <= 1.01


def test_cspdk_cell_with_sidewalls():
    if importlib.util.find_spec("cspdk") is None:
        pytest.skip("cspdk is not installed")
    d = _run(
        """
import numpy as np
import lightsim.pdk as lp
pdk = lp.load("cspdk.si220")
sims = pdk.simulation("straight", is_3d=True, resolution=10, wavelengths=np.array([1.55e-6]))
print(json.dumps({"sims": sorted(sims), "angles": [l.sidewall_angle for l in pdk.levels if l.name == "core"]}))
"""
    )
    assert d["sims"] == ["o1@0", "o2@0"]
