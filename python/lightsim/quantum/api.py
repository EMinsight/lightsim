"""Running documents and convenience wrappers."""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

from . import _core
from .circuit import Circuit, Netlist, cmatrix, from_cmatrix


def _circuit_dict(c) -> dict:
    if isinstance(c, (Circuit, Netlist)):
        return c.to_dict()
    if isinstance(c, dict):
        return c
    a = np.asarray(c, dtype=complex)
    return {"kind": "matrix", "matrix": cmatrix(a)}


def run(doc: dict, progress: Callable[[float, str], None] | None = None, base: str = ".") -> dict:
    """Run a lightsim.quantum JSON document (dict); returns the result dict."""
    d = dict(doc)
    if "circuit" in d:
        d["circuit"] = _circuit_dict(d["circuit"])
    return json.loads(_core.run(json.dumps(d), base, progress))


def _one(circuit, task: dict, wavelength: float | None = None, frequency: float | None = None) -> dict:
    doc = {"circuit": _circuit_dict(circuit), "tasks": [task]}
    if frequency is not None:
        doc["frequency"] = frequency
    else:
        doc["wavelength"] = wavelength or 1.55e-6
    return run(doc)["results"][0]


def transfer(circuit, wavelength: float = 1.55e-6) -> np.ndarray:
    """Transfer matrix of a circuit at one wavelength (m)."""
    return from_cmatrix(_one(circuit, {"type": "transfer"}, wavelength)["matrix"])


def distribution(circuit, occupation, wavelength: float = 1.55e-6, tol: float = 0.0) -> dict:
    """Output distribution {occupation tuple: probability} of photons entering
    with ``occupation`` (lost photons summed over for lossy circuits)."""
    r = _one(circuit, {"type": "distribution", "input": list(map(int, occupation)), "tolerance": tol}, wavelength)
    return {tuple(o["occupation"]): o["probability"] for o in r["outcomes"]}


def hom(circuit, photon_a: dict, photon_b: dict, grid: dict, wavelength: float = 1.55e-6) -> dict:
    """Hong-Ou-Mandel statistics of two photons (dicts as in the JSON format:
    ``{"mode": 0, "shape": "gaussian", "sigma": 50e9, "delay": 0}``) on a
    frequency grid ``{"span": Hz, "points": n}`` around the circuit frequency."""
    return _one(circuit, {"type": "hom", "photons": [photon_a, photon_b], "grid": grid}, wavelength)


def gate(name_or_spec) -> dict:
    """Characterise a built-in gate by name (``"cnot_postselected"``,
    ``"nls"``, ``"fusion_type1"``, ``"fusion_type2"``) or a gate spec dict."""
    return _one(Circuit(1), {"type": "gate", "gate": name_or_spec})


def validate(filter: str | None = None) -> dict:
    """Run the validation suite (CPU); returns the report."""
    return json.loads(_core.validate(filter))
