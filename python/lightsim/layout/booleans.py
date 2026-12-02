"""Polygon booleans and offsets of layer regions (in lightsim's Rust core).

A *region* is a list of polygons. A polygon is an ``(N, 2)`` array (a
simple ring, or a GDSII keyhole polygon whose holes are reached through a
cut) or a list of rings, the outer ring first and its holes after it. Each
polygon is filled by the even-odd rule and the region is the union of its
polygons. Results are lists of polygons as lists of rings: the outer ring
counterclockwise, then its holes, clockwise.

:func:`evaluate` computes layer expressions such as ``"WG - DEEP_ETCH -
SHALLOW_ETCH"`` or ``"(1/0 - 2/0) & 3/0"`` over the polygons of a layout,
the derived layers of process kits. :func:`offset` grows or shrinks a region
(an etch bias), with mitred or rounded corners. :func:`to_paintable` turns a
polygon with holes into the single even-odd ring lightsim's ``PolySlab``
paints.
"""

from __future__ import annotations

import re

import numpy as np

__all__ = ["area", "boolean", "evaluate", "layers_of_expression", "offset", "offset_many", "rings", "to_paintable", "union"]


def _ring(a) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a, dtype=float).reshape(-1, 2))
    if len(a) > 1 and np.array_equal(a[0], a[-1]):
        a = a[:-1]
    return a


def rings(region) -> list:
    """The region as ``[[outer, hole, ...], ...]`` of float arrays (input form of the core)."""
    out = []
    for p in region:
        if isinstance(p, np.ndarray) and p.ndim == 2:
            out.append([_ring(p)])
        elif len(p) and np.ndim(p[0]) == 1:  # a list of points
            out.append([_ring(p)])
        else:
            out.append([_ring(r) for r in p])
    return out


def _core():
    from .. import _core

    return _core


def union(region) -> list:
    """The union of the polygons of a region (keyholes resolved, holes as rings)."""
    return list(_core().poly_normalize(rings(region)))


def boolean(a, b, op: str) -> list:
    """``a op b``: ``op`` is ``"or"``, ``"and"``, ``"not"`` or ``"xor"`` (or ``+ & - ^``)."""
    return list(_core().poly_boolean(rings(a), rings(b), op))


def offset(region, distance: float, join: str = "miter", tolerance: float | None = None) -> list:
    """The region grown by ``distance`` (shrunk if negative), in the units of
    its coordinates.

    ``join``: ``"miter"`` (sharp corners, the offset edges meet), ``"round"``
    (arcs of radius ``|distance|`` round convex corners, the shape of an
    isotropic etch or deposition; ``tolerance``, default ``|distance| /
    1000``, is the largest gap between an arc and its chords, down to
    steps of 0.35 degrees: a rounded corner's area is within 2e-4 of the
    disc's) or
    ``"bevel"``. Holes shrink as the material grows; features narrower than
    twice a negative distance disappear, and gaps narrower than twice a
    positive distance close.
    """
    tol = abs(distance) * 1e-3 if tolerance is None else float(tolerance)
    return list(_core().poly_offset(rings(region), float(distance), join, tol or 1e-30))


def offset_many(region, distances, join: str = "miter", tolerance: float | None = None) -> list:
    """:func:`offset` for each of ``distances`` (computed in parallel)."""
    d = [float(x) for x in distances]
    tol = max((abs(x) for x in d), default=0.0) * 1e-3 if tolerance is None else float(tolerance)
    return [list(r) for r in _core().poly_offset_many(rings(region), d, join, tol or 1e-30)]


def _signed(r) -> float:
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def area(region) -> float:
    """Area of a region (holes removed, overlaps counted once)."""
    return float(sum(_signed(r) for p in union(region) for r in p))


def to_paintable(polygon) -> np.ndarray:
    """One ring for lightsim's even-odd ``PolySlab``: the outer ring and each
    hole joined by a bridge from the hole's nearest outer vertex, walked there
    and back (the bridges add nothing under the even-odd rule)."""
    rs = [_ring(r) for r in (polygon if not (isinstance(polygon, np.ndarray) and polygon.ndim == 2) else [polygon])]
    outer = rs[0]
    if len(rs) == 1:
        return outer
    pts = [outer, outer[:1]]
    for h in rs[1:]:
        d = ((outer[:, None, :] - h[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        hh = np.roll(h, -j, axis=0)
        pts += [outer[i : i + 1], hh, hh[:1], outer[i : i + 1]]
    pts.append(outer[:1])
    return np.concatenate(pts)


# ---------------------------------------------------------------------------
# layer expressions
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(?:(\d+/\d+)|(\d+)\b|([A-Za-z_][A-Za-z0-9_.]*)|(\(|\)|[-+&|^*]))")
_WORDS = {"and": "&", "or": "|", "not": "-", "xor": "^"}
# Python's precedence, as gdsfactory's DerivedLayer: + - bind tighter than &, then ^, then |
_PREC = {"+": 3, "-": 3, "&": 2, "*": 2, "^": 1, "|": 0}
_OPS = {"+": "or", "|": "or", "-": "not", "&": "and", "*": "and", "^": "xor"}


def _tokens(expr: str) -> list:
    out, pos = [], 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read the layer expression {expr!r} at {expr[pos:]!r}")
        pos = m.end()
        ld, num, name, op = m.groups()
        if ld:
            out.append(("layer", tuple(int(v) for v in ld.split("/"))))
        elif num:
            out.append(("layer", (int(num), 0)))
        elif name:
            out.append(("op", _WORDS[name.lower()]) if name.lower() in _WORDS else ("name", name))
        elif op:
            out.append(("op", op) if op not in "()" else (op, op))
    return out


def _parse(expr: str):
    """The expression as a tree: ``("layer", (l, d))``, ``("name", s)`` or ``(op, left, right)``."""
    toks = _tokens(expr)
    pos = 0

    def primary():
        nonlocal pos
        if pos >= len(toks):
            raise ValueError(f"layer expression {expr!r} ends early")
        kind, v = toks[pos]
        pos += 1
        if kind == "(":
            t = binary(0)
            if pos >= len(toks) or toks[pos][0] != ")":
                raise ValueError(f"unbalanced parentheses in {expr!r}")
            pos += 1
            return t
        if kind in ("layer", "name"):
            return (kind, v)
        raise ValueError(f"unexpected {v!r} in layer expression {expr!r}")

    def binary(min_prec):
        nonlocal pos
        left = primary()
        while pos < len(toks) and toks[pos][0] == "op" and _PREC[toks[pos][1]] >= min_prec:
            op = toks[pos][1]
            pos += 1
            right = binary(_PREC[op] + 1)
            left = (_OPS[op], left, right)
        return left

    t = binary(0)
    if pos != len(toks):
        raise ValueError(f"unexpected {toks[pos][1]!r} in layer expression {expr!r}")
    return t


def is_expression(spec) -> bool:
    """True if ``spec`` is a string with a boolean operator or a layer name."""
    if not isinstance(spec, str):
        return False
    t = _tokens(spec)
    return len(t) > 1 or (len(t) == 1 and t[0][0] == "name")


def _resolve(node, layer_map):
    if node[0] == "layer":
        return node[1]
    name = node[1]
    if layer_map and name in layer_map:
        return tuple(int(v) for v in layer_map[name])
    raise KeyError(f"layer {name!r} is not in the layer map" + (f" ({', '.join(sorted(layer_map))})" if layer_map else ""))


def layers_of_expression(expr: str, layer_map: dict | None = None) -> list:
    """The ``(layer, datatype)`` pairs an expression reads, in order of appearance."""
    out = []

    def walk(n):
        if n[0] in ("layer", "name"):
            l = _resolve(n, layer_map)
            if l not in out:
                out.append(l)
        else:
            walk(n[1])
            walk(n[2])

    walk(_parse(expr))
    return out


def canonical(expr: str, layer_map: dict | None = None) -> str:
    """The expression with every layer as ``layer/datatype`` and full parentheses."""
    sym = {"or": "+", "and": "&", "not": "-", "xor": "^"}

    def s(n, top=True):
        if n[0] in ("layer", "name"):
            l = _resolve(n, layer_map)
            return f"{l[0]}/{l[1]}"
        body = f"{s(n[1], False)} {sym[n[0]]} {s(n[2], False)}"
        return body if top else f"({body})"

    return s(_parse(expr))


def evaluate(expr, polygons: dict, layer_map: dict | None = None) -> list:
    """The region of a layer expression over ``polygons`` (``{(layer,
    datatype): [polygon, ...]}``, as :attr:`lightsim.layout.Layout.polygons`).

    ``expr`` is a layer (``(1, 0)``, ``"1/0"``, a name of ``layer_map``) or
    an expression of them with ``+`` or ``|`` (union), ``-`` (difference),
    ``&`` (intersection), ``^`` (xor) and parentheses, with Python's
    precedence, as gdsfactory's derived layers: ``"WG - DEEP_ETCH -
    SHALLOW_ETCH"``, ``"(SLAB150 & WG) + 3/0"``.
    """
    if not isinstance(expr, str):
        from .gds import _layer

        return union(polygons.get(_layer(expr), []))

    def ev(n):
        if n[0] in ("layer", "name"):
            return polygons.get(_resolve(n, layer_map), [])
        a, b = ev(n[1]), ev(n[2])
        return boolean(a, b, n[0])

    return union(ev(_parse(expr)))
