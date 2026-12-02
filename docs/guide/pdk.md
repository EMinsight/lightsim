# Process design kits

After this page you can load a fab's process design kit (PDK) into lightsim
and simulate a cell of it in a few lines: from an installed gdsfactory kit,
from a KLayout technology folder, from lightsim's own technology file, or
from a licensed kit you already have on disk. You will also know what each
kind of kit gives lightsim, how to add what a kit leaves out (materials,
the vertical stack, process tolerances), and how a fab or a user package
registers a kit so that `lightsim.pdk.load("name")` finds it.

A `lightsim.pdk.Pdk` is a [technology](layout-tools.md#the-technology-file)
(levels, materials, derived layers such as `core = WG - ETCH`, sidewall
angles) plus what a kit adds to it: the layer map (names and GDS numbers),
cross-sections, the pin convention of its cells, and the process tolerances
the kit publishes. The [fabrication Monte Carlo](variability.md) takes its
spreads from there.

| Loader | Reads |
|---|---|
| `lp.load("generic")`, `lp.load("ubcpdk")`, `lp.load("cspdk.si220")`, ... | an installed gdsfactory kit: layer map, layer stack, cross-sections, cells |
| `lp.load("path/to/kit")` | a KLayout technology folder (`.lyt`, `.lyp`, 2.5-D script), with a `lightsim.yaml` process file inside it if there is one |
| `lp.load("process.yaml")`, `lp.from_file(...)` | lightsim's technology file (TOML, YAML or JSON) |
| `lp.from_gdsfactory(pdk_object)` | a `gdsfactory.Pdk` object (the active one if none is given) |
| `lp.from_klayout(folder, stack=..., materials=...)` | a KLayout technology plus a process file |
| `lp.load("name")` | a kit registered with `lp.register` or by a package's entry point |

## A kit as a fab ships it

Foundry kits come as folders: KLayout technology files, layer properties,
often a 2.5-D view script, documentation. This one is made up for the page
(a silicon nitride process with a partial etch); a real kit has the same
layout:

```python
from pathlib import Path

kit = Path("examplefab_sin")                       # a kit folder as a fab ships it (made-up process)
(kit / "klayout" / "d25").mkdir(parents=True, exist_ok=True)
(kit / "klayout" / "examplefab_sin.lyt").write_text("""<?xml version="1.0" encoding="utf-8"?>
<technology><name>examplefab_sin</name><dbu>0.001</dbu>
 <layer-properties_file>layers.lyp</layer-properties_file></technology>""")
(kit / "klayout" / "layers.lyp").write_text("""<?xml version="1.0" encoding="utf-8"?><layer-properties>
 <properties><name>SIN</name><source>10/0@1</source></properties>
 <properties><name>SIN_ETCH</name><source>11/0@1</source></properties>
 <properties><name>PINREC</name><source>90/0@1</source></properties>
 <properties><name>PINTEXT</name><source>91/0@1</source></properties></layer-properties>""")
(kit / "klayout" / "d25" / "examplefab.lyd25").write_text("""<?xml version="1.0" encoding="utf-8"?>
<klayout-macro><category>d25</category><text>
sin = input(10, 0)
etch = input(11, 0)
z(sin - etch, zstart: 0.0, zstop: 0.3, name: 'core: sin 10/0')
z(sin &amp; etch, zstart: 0.0, height: 0.1, name: 'slab: sin 11/0')
</text></klayout-macro>""")
```

`load` finds the KLayout files, reads the layer names from the `.lyp` file
and the levels and booleans from the 2.5-D script:

```python
import lightsim.pdk as lp

pdk = lp.load(kit)
print(pdk.describe())
```

```text
examplefab_sin (examplefab_sin)
  core             (10/0) - (11/0)              z 0..0.3 um  sin
  slab             (10/0) & (11/0)              z 0..0.1 um  sin
  4 named layers, 0 cross-sections, ports: None
  tolerances: none published
```

A KLayout technology says nothing of the materials around the patterned
levels, their indices, the pin convention or the tolerances. Put them in a
`lightsim.yaml` next to the KLayout files, with the numbers from the kit's
documentation. Its layer expressions may use the names of the `.lyp` file.
A YAML file needs PyYAML (`pip install pyyaml`; gdsfactory brings it); the
loader also takes a `lightsim.json` or `lightsim.toml`, which need nothing
extra on Python 3.11 and later:

```python
(kit / "lightsim.yaml").write_text("""
version: 2
name: examplefab_sin
wavelength_um: 1.55
layers:
  box:  {zmin: -2.0, thickness: 2.0, material: sio2}
  clad: {zmin: 0.0, thickness: 2.0, material: sio2}
  core: {layer: "SIN - SIN_ETCH", zmin: 0.0, thickness: 0.3, material: sin, sidewall_angle: 8.0, mesh_order: 1}
  slab: {layer: "SIN & SIN_ETCH", zmin: 0.0, thickness: 0.1, material: sin, mesh_order: 2}
materials:
  sio2: {lightsim: SiO2}
  sin:  {nk: [[1.50, 1.996, 0.0], [1.60, 1.992, 0.0]]}
ports: {convention: pins, pin_layer: PINREC, label_layer: PINTEXT, port_layer: SIN}
tolerances:
  source: "made-up numbers for this page"
  width: {core: 0.02}
  thickness: {core: 0.005}
""")
pdk = lp.load(kit)
print(pdk.describe())
```

```text
examplefab_sin (examplefab_sin + examplefab_sin/lightsim.yaml)
  box              wafer                        z -2..0 um  sio2
  clad             wafer                        z 0..2 um  sio2
  core             SIN - SIN_ETCH               z 0..0.3 um  sin  sidewall 8 deg
  slab             SIN & SIN_ETCH               z 0..0.1 um  sin
  4 named layers, 0 cross-sections, ports: {'convention': 'pins', 'pin_layer': 'PINREC', 'label_layer': 'PINTEXT', 'port_layer': 'SIN'}
  tolerances: width {'core': 0.02}, thickness {'core': 0.005}
```

Then point at a cell. Here a waveguide with a partial-etch window is drawn
with lightsim's own GDSII writer; its pins are boxes on the kit's pin layer,
named by labels, so the kit's pin convention finds the ports:

```python
import numpy as np
import lightsim.layout as ll

um = 1e-6
rect = lambda x0, y0, x1, y1: np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) * um
ll.write_gds("wg.gds", {
    (10, 0): [rect(0, -0.5, 4, 0.5)],                       # SIN: a 1 um waveguide
    (11, 0): [rect(1.5, -0.5, 2.5, 0.5)],                   # SIN_ETCH: a partial-etch window
    (90, 0): [rect(-0.05, -0.5, 0.05, 0.5), rect(3.95, -0.5, 4.05, 0.5)],   # pins
}, cell="wg", labels=[("o1", 91, 0, 0.0, 0.0), ("o2", 91, 0, 4 * um, 0.0)])

sp = pdk.simulate("wg.gds", is_3d=False, effective_index=False, resolution=20,
                  wavelengths=np.array([1.55e-6]), device="cpu")
print(sp, np.round(abs(sp["o2", "o1"]), 3))
```

```text
SParameters(2 ports ['o1@0', 'o2@0'], 1 frequencies 1.934e+14-1.934e+14 Hz) [1.]
```

`pdk.simulate` takes the arguments of
[`lightsim.layout.sparameters`](layout-tools.md#s-parameters) (`is_3d`,
`resolution`, `wavelengths`, `device`, ...) and `pdk.simulation` returns the
simulations without running them. In 3-D a level with a sidewall angle is
cut into 4 slabs in z, each the drawn region inset by the slope at its
height (`sidewall_slices=` sets the number); 2-D runs keep vertical walls.
Levels whose material has no index (metals and heaters of photonic kits)
are left out with a warning when the cell has polygons on them; give the
material an index (`pdk.materials["tin"] = Material("tin", index=...)`) to
include them, or `exclude=["heater"]` to leave a level out silently.

## A gdsfactory kit

Every package that registers a gdsfactory PDK loads by its name. The cells
of the kit can be named directly, with their arguments:

```python
import gdsfactory as gf
import numpy as np
import lightsim.pdk as lp

gpdk = lp.load("generic")                     # gdsfactory's generic kit
print(gpdk.level("core").subtract, gpdk.level("shallow_etch").expr, gpdk.licence)
sp = gpdk.simulate(("mmi1x2", {}), is_3d=False, resolution=40, wavelengths=np.array([1.55e-6]), device="cpu")
print(np.round(abs(sp["o2", "o1"]) ** 2, 3), np.round(abs(sp["o3", "o1"]) ** 2, 3))
```

```text
[(3, 6), (2, 6)] (2/6 & 1/0) MIT License
[0.496] [0.497]
```

The generic kit's core is `WG - DEEP_ETCH - SHALLOW_ETCH` (kept as a
`subtract` list) and its shallow-etch level is `SHALLOW_ETCH & WG` (a layer
expression); both are computed. The layer map is the kit's `LAYER`
enumeration, the cross-sections are those the kit registers (width and
layer), the ports of a cell are gdsfactory's. gdsfactory kits publish no
process tolerances: `pdk.tolerances` is `None`; add the ones from the kit's
documentation with `pdk.with_tolerances({...})`.

Kits tested (each test loads the kit in a process of its own):

| Kit | Package (version tested) | Licence | Levels read | Notes |
|---|---|---|---|---|
| gdsfactory generic | `gdsfactory` 9.51.0 | MIT | core, slabs, etches, nitride, germanium | derived layers computed; the cells run (`mmi1x2` above) |
| SiEPIC EBeam | `ubcpdk` 3.3.5 | MIT | core (10° walls), core2, heater, metal | |
| Cornerstone | `cspdk` 2.1.0 (`cspdk.si220`, `cspdk.sin300`, ...) | MIT | core, slab | load a sub-kit by name: `cspdk` holds several |
| Quantum RF | `qpdk` 0.4.3 | MIT | the metal, junction and substrate levels | a microwave kit: levels and layers only |
| SkyWater 130 nm | `sky130` 1.0.0 | MIT | the CMOS stack | 431 named layers |
| GlobalFoundries 180 nm MCU | `gf180` 0.1.1 | Apache-2.0 | no layer stack in the package | layer map only |

gdsfactory keeps one layout database per Python process for every kit it
loads, and loading a kit with hundreds of layers (sky130, gf180) after
another can leave the first kit's cells empty in it. Simulate the cells of
one gdsfactory kit per process.

## A licensed kit

Licensed (NDA) kits are never bundled with lightsim or downloaded by it.
They load from where you already keep them:

```text
pdk = lp.load("/secure/kits/foundry_x_sin_v2.1")        # the kit folder as delivered
pdk = lp.load("foundry_x_kit")                          # or the kit's own Python package, if it has one
pdk = lp.from_klayout("/secure/kits/.../klayout", stack="/secure/notes/foundry_x.yaml")
```

What to do once per kit:

1. Point `lp.load` (or `lp.from_klayout`) at the folder with the KLayout
   files. If the kit ships a gdsfactory package, `lp.load("package")` is
   enough.
2. Write the process the KLayout files leave out into a `lightsim.yaml`
   (the levels with z, thickness, material, sidewall angle; materials as
   library names, constant indices or the kit's n,k tables with `nk_file:`;
   the pin convention; the tolerances with their `source`), from the kit's
   documentation. Keep it with the kit, not in a public repository: the
   numbers belong to the kit's licence.
3. Check it with `print(pdk.describe())` and simulate a cell whose
   measured response the kit documents.

The tests check this route with a synthetic kit laid out the same way
(`python/tests/fixtures/pdk_kit`): a KLayout folder with a 2.5-D script, a
process file with an n,k table and tolerances, a cell with pins on the
kit's layers.

## Registering a kit

A package registers its kit for every user through an entry point; the
object it names returns a `Pdk`, a technology, a path or a gdsfactory PDK:

```text
# pyproject.toml of the kit's package
[project.entry-points."lightsim.pdks"]
myfab_sin = "myfab_kit.lightsim:load"
```

In a script, `lp.register("myfab_sin", loader)` does the same for the
session. `lp.available()` lists what `load` can find: the registered kits,
the entry points and the installed gdsfactory kits.

## The technology file, version 2

lightsim's technology file (see [the technology file](layout-tools.md#the-technology-file))
gains the parts of a kit. All are optional; a file without them is written
and read as version 1, as before.

| Key | Meaning |
|---|---|
| `version` | `2` |
| `name` | the kit's name |
| `layer_map` | `{name: [layer, datatype]}`; names may then be used in layer expressions, port conventions and cross-sections |
| `layer` of a level | a layer, a list of layers, or a layer expression: `"WG - DEEP_ETCH - SHALLOW_ETCH"`, `"(1/0 - 2/0) & 3/0"`, with `+` or `\|` (union), `-` (difference), `&` (intersection), `^` (xor) and Python's precedence (as gdsfactory's derived layers) |
| `sidewall_angle`, `width_to_z` | the wall's angle from vertical (degrees) and where the drawn width holds (0 bottom, 1 top), as gdsfactory's `LayerLevel` |
| `materials.<name>.nk` | rows `[wavelength_um, n, k]`, interpolated linearly; or `nk_file:` (columns wavelength in µm, n, k; CSV or spaces; relative to the file) |
| `cross_sections` | `{name: {width: um, layer: ...}}` |
| `ports` | the pin convention of the kit's cells: `"siepic"`, `"gdsfactory"` or `{convention: pins, pin_layer, label_layer, port_layer}` |
| `tolerances` | `width`, `thickness`, `etch_depth`, `sidewall_angle`, `overlay` (by level) and `index` (by material): one standard deviation each, in µm, degrees or index units, and `source`, where the numbers come from |

`subtract` lists of version 1 are now computed too (they used to be painted
unsubtracted, with a warning).

## Layer booleans

`lightsim.layout.booleans` computes unions, intersections, differences and
offsets of layer regions in lightsim's Rust core (with the `i_overlay`
crate, on a 64-bit integer grid scaled to the layout): no shapely, KLayout
or gdsfactory is needed. Keyhole polygons (how GDSII stores holes) are
resolved; a region with holes is painted as one even-odd polygon.

```python
import lightsim.layout as ll
from lightsim.layout import booleans as lb

wg = [[(0, 0), (4, 0), (4, 1), (0, 1)]]
etch = [[(1, 0), (2, 0), (2, 1), (1, 1)]]
core = lb.evaluate("WG - ETCH", {(1, 0): wg, (2, 0): etch}, {"WG": (1, 0), "ETCH": (2, 0)})
print(len(core), lb.area(core), lb.area(lb.offset(core, 0.1)), round(lb.area(lb.offset(core, 0.1, join="round")), 4))
```

```text
2 3.0 4.08 4.0628
```

## What is not read

- OASIS files (convert to GDSII with KLayout) and KLayout's `.sized()`
  layers in 2.5-D scripts (left out with a warning).
- Materials of KLayout technologies (they have none): from the process
  file, from `materials=`, or from level names written as gdsfactory writes
  them (`"core: si 3/0"`).
- Tolerances of gdsfactory kits (they publish none) and any number a kit
  does not give: lightsim never makes one up.
