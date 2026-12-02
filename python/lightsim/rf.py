"""High-frequency structures: antennas, transmission lines and RF circuits.

All inputs are SI (metres, hertz, S/m), so GHz work needs no change of units.

Builders (dicts for :class:`lightsim.Simulation`):

* :func:`Metal` -- a closed metal body medium: perfect (default) or with a
  finite conductivity, modelled by a surface impedance on its faces;
* :func:`MetalSheet` -- a zero-thickness metal sheet (trace, patch, ground
  plane), perfect or with a conductivity and thickness;
* :func:`LumpedPort` -- a resistive voltage source across a gap, with the
  port voltage, current, impedance and power waves in the results;
* :func:`tem_mode` / :func:`waveguide_mode` -- port modes of lines with
  conductors (coaxial, microstrip, coplanar) and of rectangular metal
  waveguides, for :func:`lightsim.ModeSource` and :func:`lightsim.ModeMonitor`.

Results (one call per quantity; the numbers are computed by the core):
:func:`port`, :func:`input_impedance`, :func:`s11`, :func:`vswr`,
:func:`accepted_power`, :func:`s_matrix`, :func:`antenna`,
:func:`directivity`, :func:`gain`, :func:`realized_gain`,
:func:`radiation_efficiency`, :func:`axial_ratio`, :func:`co_cross`,
:func:`radar_cross_section`, :func:`field_per_volt`.
"""

from __future__ import annotations

import json

import numpy as np

__all__ = [
    "Metal",
    "MetalSheet",
    "LumpedPort",
    "tem_mode",
    "waveguide_mode",
    "port",
    "input_impedance",
    "s11",
    "vswr",
    "accepted_power",
    "s_matrix",
    "antenna",
    "directivity",
    "gain",
    "realized_gain",
    "radiation_efficiency",
    "axial_ratio",
    "co_cross",
    "radar_cross_section",
    "field_per_volt",
    "fields",
    "open_circuit_voltage",
    "surface_resistance",
    "skin_depth",
]

COPPER = 5.8e7  # S/m


def _v3(v):
    return [float(x) for x in v]


def Metal(name: str, conductivity: float = 0.0, band=None, conformal: bool = False) -> dict:
    """A closed metal body medium.

    E samples on the surface of a body made of it are held as well as those
    inside (the plain ``PEC`` medium leaves its upper faces free). With
    ``conductivity`` (S/m) > 0 the faces carry the surface impedance of a
    metal much thicker than the skin depth, ``Z_s = (1 - i) sqrt(w mu0 / (2 sigma))``,
    fitted with poles over ``band`` = (f_lo, f_hi) in Hz (default: the band
    of the sources).

    ``conformal=True`` lets the body's surface cut the grid cells instead of
    following whole cells: each edge keeps the length of its part outside
    the metal and each H sample the area of its face outside it (the
    Dey-Mittra update), with small face areas raised so that the time step
    stays at the grid's Courant limit (the rule of Benkler, Chavannes and
    Kuster, 2006). Curved and off-grid surfaces then converge at a higher
    order than the staircase. With a ``conductivity`` the surface impedance
    acts along the cut surface itself (the chords of the cut faces), so the
    current of a curved conductor flows on the curve, not on a longer
    staircase. 3-D simulations only; the body must stay out of the PML.
    """
    c = {"conductivity": float(conductivity)}
    if band is not None:
        c["band"] = [float(band[0]), float(band[1])]
    if conformal:
        c["conformal"] = True
    return {"name": name, "pec": True, "conductor": c}


def MetalSheet(axis, position: float, *, min=None, max=None, polygon=None, conductivity: float = 0.0, thickness: float = 0.0, band=None, name: str = "") -> dict:
    """A zero-thickness metal sheet on the node plane nearest to
    ``x_axis = position``: the whole plane, a rectangle (``min``, ``max``) or
    a polygon of (u, v) vertices (u, v the other two axes in increasing
    order). Tangential E samples inside the patch or on its edge carry the
    metal. ``conductivity = 0`` is a perfect conductor; otherwise the sheet
    has the impedance ``Z_s coth(gamma t)`` of a layer of thickness
    ``thickness`` carrying its current on one side.
    """
    d = {"name": name, "axis": axis, "position": float(position), "conductivity": float(conductivity), "thickness": float(thickness)}
    if min is not None:
        d["min"], d["max"] = _v3(min), _v3(max)
    if polygon is not None:
        d["polygon"] = [[float(a), float(b)] for a, b in polygon]
    if band is not None:
        d["band"] = [float(band[0]), float(band[1])]
    return d


def LumpedPort(name: str, min, max, axis, freqs, *, direction: str = "+", resistance: float = 50.0, excite: bool = True, signal: dict | None = None, amplitude: float = 1.0) -> dict:
    """A lumped port across the gap ``[min, max]`` along ``axis``.

    The positive terminal is at ``max[axis]`` (``direction="+"``) or at
    ``min[axis]`` (``"-"``). An excited port is a voltage source of peak
    open-circuit voltage ``amplitude * signal(t)`` in series with
    ``resistance``; a port with ``excite=False`` is a matched load. Results
    (:func:`port`): ``V = -int E . dl`` from the negative to the positive
    terminal, ``I`` the current leaving the positive terminal into the
    structure, ``Z = V / I``, power waves ``a, b = (V +- R I) / (2 sqrt R)``.
    """
    if excite and signal is None:
        raise ValueError("an excited port needs a signal (e.g. GaussianPulse(f0, fwidth))")
    d = {
        "name": name,
        "min": _v3(min),
        "max": _v3(max),
        "axis": axis,
        "direction": direction,
        "resistance": float(resistance),
        "excite": bool(excite),
        "amplitude": float(amplitude),
        "freqs": [float(f) for f in np.atleast_1d(freqs)],
    }
    if signal is not None:
        d["signal"] = signal
    return d


def _core():
    from . import _core as c

    return c


def tem_mode(sim, axis, position: float, min, max, signal_point, freq: float, *, walls: str = "auto", conductivity: float = 0.0) -> dict:
    """Quasi-static (TEM / quasi-TEM) mode of a line with conductors on the
    port plane, solved on the simulation's own grid and conductors.

    ``signal_point`` is a point on the signal conductor (it is held at 1 V;
    every other conductor is ground). ``walls``: ``"auto"`` (box faces on a
    PEC domain wall are ground, the others insulating), ``"ground"`` or
    ``"open"``. Returns a dict with ``profile`` (for ``ModeSource`` /
    ``ModeMonitor``), ``z0`` (ohms, from the stored energy at 1 V and the
    phase velocity: the power-voltage definition), ``neff``,
    ``capacitance`` and ``inductance`` per metre, and ``v_per_amplitude``,
    the port voltage of the unit-power profile.

    Losses, to first order (the perturbation method): the dielectric loss of
    conductive media (a loss tangent is ``sigma = 2 pi f eps0 eps_r tan_delta``)
    and, with ``conductivity`` (S/m) > 0, the loss of the conductors and
    grounded walls through their surface resistance. Returned:
    ``resistance`` and ``conductance`` per metre, ``alpha_conductor`` and
    ``alpha_dielectric`` (Np/m), and from the complex line constants
    ``alpha`` (Np/m), ``beta`` (rad/m) and ``z0_complex`` ([re, im],
    lightsim's ``exp(-i w t)`` convention). Conductor loss needs conductors
    the grid resolves: the loss at the edge of a zero-thickness strip grows
    like ``log(1 / h)`` as the cells shrink.
    """
    spec = sim.geometry_json() if hasattr(sim, "geometry_json") else sim
    d = _core().rf_tem_mode(spec, int(_axis(axis)), float(position), _v3(min), _v3(max), _v3(signal_point), float(freq), str(walls), float(conductivity))
    return json.loads(d)


def waveguide_mode(sim, axis, position: float, min, max, freq: float, m: int = 1, n: int = 0) -> dict:
    """TE_mn mode of a rectangular metal waveguide whose walls are the faces
    of the box ``[min, max]`` (on grid nodes), as a profile for
    ``ModeSource`` / ``ModeMonitor``. Returns ``profile``, ``neff`` (0 below
    cutoff), ``cutoff`` (Hz) and ``z_te`` (ohms)."""
    spec = sim.geometry_json() if hasattr(sim, "geometry_json") else sim
    d = _core().rf_waveguide_mode(spec, int(_axis(axis)), float(position), _v3(min), _v3(max), float(freq), int(m), int(n))
    return json.loads(d)


def _axis(a):
    if isinstance(a, str):
        return "xyz".index(a.lower())
    return int(a)


def _raw(res):
    return res.raw if hasattr(res, "raw") else res


def port(res, name: str) -> dict:
    """Port quantities of a run as numpy arrays: ``freqs``, ``v``, ``i``,
    ``z``, ``a``, ``b``, ``s`` (b over a of the excited port), ``s11``,
    ``vswr``, ``accepted_power``, ``incident_power``, ``resistance``."""
    p = _raw(res)["ports"][name]
    c = lambda k: np.asarray(p[k + "_re"]) + 1j * np.asarray(p[k + "_im"])  # noqa: E731
    out = {k: c(k) for k in ("v", "i", "z", "a", "b")}
    out["s"] = c("s") if p.get("s_re") else None
    out["s11"] = out["b"] / out["a"]
    g = np.abs(out["s11"])
    out["vswr"] = (1 + g) / np.maximum(1 - g, 1e-300)
    out["freqs"] = np.asarray(p["freqs"])
    out["accepted_power"] = np.asarray(p["accepted_power"])
    out["incident_power"] = np.asarray(p["incident_power"])
    out["resistance"] = p["resistance"]
    out["excited"] = p["excited"]
    return out


def input_impedance(res, name: str):
    """Input impedance Z = V / I (ohms) over the port's frequencies."""
    return port(res, name)["z"]


def s11(res, name: str):
    """Reflection coefficient b / a of a port."""
    return port(res, name)["s11"]


def vswr(res, name: str):
    """Voltage standing-wave ratio of a port."""
    return port(res, name)["vswr"]


def accepted_power(res, name: str):
    """Power accepted by the structure at a port, Re(V I*) / 2 (spectral density)."""
    return port(res, name)["accepted_power"]


def s_matrix(sim, names=None, device: str = "auto"):
    """N x N scattering matrix of the lumped ports of ``sim``: one run per
    port, that port excited (it keeps its signal, or takes the first excited
    port's), the others matched loads. Returns ``(freqs, S)`` with ``S`` of
    shape (nfreq, N, N), ``S[f, i, j] = b_i / a_j``."""
    import copy

    from .spec import run_many

    ports = sim.lumped_ports
    names = list(names or [p["name"] for p in ports])
    sig = next((p.get("signal") for p in ports if p.get("signal") is not None), None)
    if sig is None:
        raise ValueError("give one port a signal")
    sims = []
    for nm in names:
        s2 = copy.deepcopy(sim)
        for p in s2.lumped_ports:
            p["excite"] = p["name"] == nm
            if p["excite"] and p.get("signal") is None:
                p["signal"] = sig
        sims.append(s2)
    runs = run_many(sims, device=device)
    freqs = np.asarray(_raw(runs[0])["ports"][names[0]]["freqs"])
    S = np.zeros((len(freqs), len(names), len(names)), complex)
    for j, r in enumerate(runs):
        aj = port(r, names[j])["a"]
        for i, ni in enumerate(names):
            S[:, i, j] = port(r, ni)["b"] / aj
    return freqs, S


def antenna(res, monitor: str) -> dict:
    """Antenna quantities of a far-field monitor with the excited port of the
    run, as numpy arrays (directional ones shaped (nfreq, ntheta, nphi)):
    ``directivity``, ``gain``, ``realized_gain``, ``gain_theta``,
    ``gain_phi``, ``gain_rhcp``, ``gain_lhcp``, ``axial_ratio``; per frequency
    ``radiation_efficiency``, ``radiated_power``, ``accepted_power``,
    ``incident_power``, ``s11_magnitude``, ``max_directivity``, ``max_gain``,
    ``max_realized_gain``, ``max_direction``."""
    a = _raw(res)["antenna"][monitor]
    nf, nt, nphi = len(a["freqs"]), len(a["theta"]), len(a["phi"])
    out = {}
    for k, v in a.items():
        if isinstance(v, list) and len(v) == nf * nt * nphi and k not in ("freqs",):
            out[k] = np.asarray(v, float).reshape(nf, nt, nphi)
        elif isinstance(v, list):
            out[k] = np.asarray(v)
        else:
            out[k] = v
    return out


def directivity(res, monitor: str):
    """Directivity 4 pi U / P_rad, shape (nfreq, ntheta, nphi)."""
    return antenna(res, monitor)["directivity"]


def gain(res, monitor: str):
    """Gain 4 pi U / P_accepted, shape (nfreq, ntheta, nphi)."""
    return antenna(res, monitor)["gain"]


def realized_gain(res, monitor: str):
    """Realized gain 4 pi U / P_incident, shape (nfreq, ntheta, nphi)."""
    return antenna(res, monitor)["realized_gain"]


def radiation_efficiency(res, monitor: str):
    """Radiated over accepted power, per frequency."""
    return antenna(res, monitor)["radiation_efficiency"]


def axial_ratio(res, monitor: str):
    """Axial ratio of the far field (1 circular, inf linear), (nfreq, ntheta, nphi)."""
    return antenna(res, monitor)["axial_ratio"]


def co_cross(res, monitor: str, reference: str = "x"):
    """Ludwig-3 co- and cross-polar far-field amplitudes for a reference
    polarisation along ``"x"`` or ``"y"``: ``(co, cross)``, complex arrays
    (nfreq, ntheta, nphi), in the units of the far-field amplitudes."""
    ff = _raw(res)["far_field"][monitor]
    nf, nt, nphi = len(ff["freqs"]), len(ff["theta"]), len(ff["phi"])
    et = (np.asarray(ff["e_theta_re"]) + 1j * np.asarray(ff["e_theta_im"])).reshape(nf, nt, nphi)
    ep = (np.asarray(ff["e_phi_re"]) + 1j * np.asarray(ff["e_phi_im"])).reshape(nf, nt, nphi)
    pref = {"x": 0.0, "y": np.pi / 2}[reference]
    ph = np.asarray(ff["phi"])[None, None, :] - pref
    return et * np.cos(ph) - ep * np.sin(ph), et * np.sin(ph) + ep * np.cos(ph)


def radar_cross_section(res, monitor: str, source: str, amplitude: float = 1.0, n_medium: float = 1.0):
    """Radar cross section 4 pi U / I_inc (m^2), shape (nfreq, ntheta, nphi),
    for a plane-wave or TFSF source named ``source`` of peak field
    ``amplitude * S(f)``. The far-field box must lie outside the TFSF box."""
    raw = _raw(res)
    ff = raw["far_field"][monitor]
    ss = raw["source_spectra"][source]
    fr = np.asarray(ss["freqs"])
    sp = np.asarray(ss["re"]) + 1j * np.asarray(ss["im"])
    s = np.array([sp[np.argmin(np.abs(fr - f))] for f in ff["freqs"]])
    nf, nt, nphi = len(ff["freqs"]), len(ff["theta"]), len(ff["phi"])
    U = np.asarray(ff["intensity"]).reshape(nf, nt, nphi)
    inc = np.abs(amplitude * s) ** 2 / (2 * 376.730313412 / n_medium)
    return 4 * np.pi * U / inc[:, None, None]


def field_per_volt(res, monitor: str, port_name: str, comp: str = "Ex"):
    """E(r, f) of a ``DFTMonitor`` divided by the port voltage V(f): the field
    per volt at the port (V/m per V). The monitor and the port must record the
    same frequencies."""
    from .spec import Results

    r = res if isinstance(res, Results) else Results(res)
    E = np.asarray(r.field(monitor, comp))
    v = port(res, port_name)["v"]
    return E / v.reshape((-1,) + (1,) * (E.ndim - 1))


def fields(res, monitor: str, port_name: str, freq_index: int = 0, sim=None) -> dict:
    """E(r, f) per port volt on a rectilinear grid, for coupling into another
    solver: the three E components of a ``DFTMonitor`` (recording Ex, Ey and
    Ez over a box), each averaged from its Yee position to the grid nodes
    inside the box, divided by the port voltage V(f) of a lumped port.

    Returns ``{"x", "y", "z", "freq", "Ex", "Ey", "Ez", "Ex_im", "Ey_im",
    "Ez_im"}`` (SI: node coordinates in m, fields in V/m per V, real and
    imaginary parts, arrays shaped (nx, ny, nz)). ``sim`` (the simulation) is
    needed for the node coordinates.
    """
    from .spec import Results

    if sim is None:
        raise ValueError("pass sim= (the simulation) for the grid coordinates")
    r = res if isinstance(res, Results) else Results(res)
    v = port(res, port_name)["v"][freq_index]
    g = sim.grid()
    nodes = [np.asarray(g[k]) for k in ("x", "y", "z")] if isinstance(g, dict) else [np.asarray(a) for a in g]
    comp = {}
    for c, ax in (("Ex", 0), ("Ey", 1), ("Ez", 2)):
        a = np.asarray(r.field(monitor, c))[freq_index]
        # average along the component's own axis: half positions -> nodes
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        o = list(r.raw["dft"][monitor]["fields"][c]["origin"])
        o[ax] += 1  # the first averaged value sits on node origin + 1 along the own axis
        comp[c] = (0.5 * (a[tuple(sl0)] + a[tuple(sl1)]) / v, o)
    # the node box common to the three components
    lo = [max(comp[c][1][q] for c in comp) for q in range(3)]
    hi = [min(comp[c][1][q] + comp[c][0].shape[q] for c in comp) for q in range(3)]
    out = {"freq": float(port(res, port_name)["freqs"][freq_index])}
    for q, k in enumerate("xyz"):
        out[k] = nodes[q][lo[q]: hi[q]]
    for c, (a, o) in comp.items():
        a = a[lo[0] - o[0]: hi[0] - o[0], lo[1] - o[1]: hi[1] - o[1], lo[2] - o[2]: hi[2] - o[2]]
        out[c], out[c + "_im"] = np.real(a), np.imag(a)
    return out


def open_circuit_voltage(res, port_name: str, z_antenna):
    """Open-circuit voltage V_oc(f) of a receiving antenna: run it with its port
    as a load (``excite=False``) under a plane wave or TFSF source, and pass the
    antenna's input impedance ``z_antenna`` (from a transmitting run at the same
    frequencies, lightsim's convention). With the port's V and I (I leaving the
    positive terminal into the structure), the Thevenin equivalent of the
    antenna gives ``V_oc = V - Z_antenna I``."""
    p = port(res, port_name)
    return p["v"] - np.asarray(z_antenna) * p["i"]


def surface_resistance(conductivity: float, freq):
    """R_s = sqrt(w mu0 / (2 sigma)) in ohms."""
    return np.sqrt(2 * np.pi * np.asarray(freq) * 4e-7 * np.pi / (2 * conductivity))


def skin_depth(conductivity: float, freq):
    """delta = sqrt(2 / (w mu0 sigma)) in metres."""
    return np.sqrt(2 / (2 * np.pi * np.asarray(freq) * 4e-7 * np.pi * conductivity))
