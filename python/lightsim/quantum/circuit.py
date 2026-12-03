"""Circuit builders producing the lightsim.quantum JSON circuit format
(docs/reference/json-spec.md)."""

from __future__ import annotations

import copy
from typing import Iterable

import numpy as np

C0 = 299_792_458.0


def cmatrix(m) -> dict:
    """Complex matrix -> {"re": rows, "im": rows}."""
    a = np.asarray(m, dtype=complex)
    if a.ndim != 2:
        raise ValueError("matrix must be 2-D")
    return {"re": a.real.tolist(), "im": a.imag.tolist()}


def from_cmatrix(d: dict) -> np.ndarray:
    """{"re": rows, "im": rows} -> complex array."""
    return np.asarray(d["re"], dtype=float) + 1j * np.asarray(d.get("im", np.zeros_like(d["re"])), dtype=float)


class Circuit:
    """Components placed one after another on numbered modes (forward
    transfer; reflections of components are dropped)."""

    def __init__(self, modes: int):
        self.modes = int(modes)
        self.elements: list[dict] = []

    # -- generic -------------------------------------------------------------
    def add(self, modes: Iterable[int], component: dict) -> "Circuit":
        """Place a component description (``{"model": ..., params}``) on ``modes``."""
        el = dict(copy.deepcopy(component))
        el["modes"] = [int(m) for m in modes]
        self.elements.append(el)
        return self

    def circuit(self, modes: Iterable[int], other: "Circuit | Netlist | dict") -> "Circuit":
        """Place a nested circuit on ``modes``."""
        c = other.to_dict() if hasattr(other, "to_dict") else other
        self.elements.append({"modes": [int(m) for m in modes], "circuit": c})
        return self

    # -- built-ins -------------------------------------------------------------
    def bs(self, i: int, j: int, cross: float = 0.5, loss_db: float = 0.0) -> "Circuit":
        """Directional coupler / beam splitter ``[[t, ik], [ik, t]]``, power cross-coupling ``cross``."""
        return self.add([i, j], {"model": "beam_splitter", "cross": cross, "loss_db": loss_db})

    def ps(self, i: int, phase: float, loss_db: float = 0.0) -> "Circuit":
        return self.add([i], {"model": "phase_shifter", "phase": phase, "loss_db": loss_db})

    def loss(self, i: int, transmission: float) -> "Circuit":
        return self.add([i], {"model": "loss", "transmission": transmission})

    def mzi(self, i: int, theta: float, phi: float) -> "Circuit":
        """Ideal MZI in Clements' convention on modes (i, i+1)."""
        return self.add([i, i + 1], {"model": "mzi", "theta": theta, "phi": phi})

    def delay(self, i: int, tau: float, loss_db: float = 0.0) -> "Circuit":
        return self.add([i], {"model": "delay", "tau": tau, "loss_db": loss_db})

    def waveguide(self, i: int, length: float, neff: float, ng: float | None = None, loss_db_per_m: float = 0.0, f0: float = C0 / 1.55e-6) -> "Circuit":
        return self.add([i], {"model": "waveguide", "length": length, "neff": neff, "ng": ng, "loss_db_per_m": loss_db_per_m, "f0": f0})

    def crossing(self, i: int, j: int, loss_db: float = 0.0, crosstalk_db: float | None = None) -> "Circuit":
        d = {"model": "crossing", "loss_db": loss_db}
        if crosstalk_db is not None:
            d["crosstalk_db"] = crosstalk_db
        return self.add([i, j], d)

    def matrix(self, modes: Iterable[int], u) -> "Circuit":
        """Fixed transfer matrix (rows: outputs) on ``modes``."""
        return self.add(modes, {"model": "transfer", "matrix": cmatrix(u)})

    def unitary(self, u, coupler: dict | None = None) -> "Circuit":
        """Append a Clements mesh realising ``u`` with ``coupler`` (default an
        ideal 50:50 splitter) as the splitting element of every MZI."""
        from ._core import clements

        u = np.asarray(u, dtype=complex)
        n = u.shape[0]
        if n != self.modes:
            raise ValueError("unitary size must equal the number of modes")
        d = clements(u)
        cpl = coupler or {"model": "beam_splitter", "cross": 0.5}
        for m, theta, phi in d["mzis"]:
            alpha = np.pi - 2 * theta
            self.ps(m, phi).ps(m + 1, np.pi)
            self.add([m, m + 1], cpl)
            self.ps(m, alpha)
            self.add([m, m + 1], cpl)
            corr = -(np.pi / 2 + alpha / 2)
            self.ps(m, corr).ps(m + 1, corr)
        for i, p in enumerate(d["output_phases"]):
            self.ps(i, p)
        return self

    def to_dict(self) -> dict:
        return {"kind": "modes", "modes": self.modes, "elements": copy.deepcopy(self.elements)}


class Netlist:
    """Port-level netlist: instances, connections, external ports. Solved
    exactly per frequency (reflections and feedback included)."""

    def __init__(self):
        self.instances: dict[str, dict] = {}
        self.connections: list[list[str]] = []
        self.ports: list[list[str]] = []
        self.inputs: list[str] = []
        self.outputs: list[str] = []

    def instance(self, name: str, component: dict) -> "Netlist":
        self.instances[name] = copy.deepcopy(component)
        return self

    def connect(self, a: str, b: str) -> "Netlist":
        """Connect ``"inst.port"`` to ``"inst.port"``."""
        self.connections.append([a, b])
        return self

    def port(self, name: str, target: str, kind: str | None = None) -> "Netlist":
        """External port ``name`` at ``"inst.port"``; ``kind`` "in" or "out"
        also adds it to the inputs or outputs (mode order = call order)."""
        self.ports.append([name, target])
        if kind == "in":
            self.inputs.append(name)
        elif kind == "out":
            self.outputs.append(name)
        return self

    def to_dict(self) -> dict:
        return {"kind": "netlist", "instances": copy.deepcopy(self.instances), "connections": self.connections, "ports": self.ports, "inputs": self.inputs, "outputs": self.outputs}


def table_from_sparams(sp: dict, inputs: list[str] | None = None, outputs: list[str] | None = None, ports: list[str] | None = None) -> dict:
    """Component description from S-parameters in lightsim's
    ``write_sparameters`` form: ``{"wavelengths": [m], "o2@0,o1@0": complex
    array, ...}`` (also accepts ``"frequencies"`` in Hz).

    ``inputs`` / ``outputs`` name the ports used forward (mode order); the
    port list defaults to every port named in the keys, sorted.
    """
    if "frequencies" in sp:
        freqs = np.asarray(sp["frequencies"], dtype=float)
    else:
        freqs = C0 / np.asarray(sp["wavelengths"], dtype=float)
    keys = [k for k in sp if isinstance(k, str) and "," in k and "@" in k]
    names = sorted({p.split("@")[0] for k in keys for p in k.split(",")})
    ports = ports or names
    idx = {p: i for i, p in enumerate(ports)}
    n = len(ports)
    mats = np.zeros((len(freqs), n, n), dtype=complex)
    for k in keys:
        a, b = (x.split("@")[0] for x in k.split(","))
        if a in idx and b in idx:
            mats[:, idx[a], idx[b]] = np.asarray(sp[k], dtype=complex).reshape(len(freqs))
    order = np.argsort(freqs)
    comp = {"model": "table", "ports": ports, "frequencies": freqs[order].tolist(), "matrices": {"re": mats[order].real.tolist(), "im": mats[order].imag.tolist()}}
    if inputs:
        comp["inputs"] = list(inputs)
    if outputs:
        comp["outputs"] = list(outputs)
    return comp


def ring_from_resonance(f_res: float, q_loaded: float, fsr: float, q_intrinsic: float | None = None, escape: float | None = None) -> dict:
    """All-pass ring from resonance data (e.g. ``lightsim.resonance.harminv``
    frequencies and Q, and the escape efficiency from the through-port dip)."""
    d = {"model": "ring_resonance", "f_res": f_res, "q_loaded": q_loaded, "fsr": fsr}
    if q_intrinsic is not None:
        d["q_intrinsic"] = q_intrinsic
    if escape is not None:
        d["escape"] = escape
    return d
