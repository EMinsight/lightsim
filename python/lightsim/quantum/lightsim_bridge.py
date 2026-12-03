"""Connections to lightsim (optional dependency).

lightsim.quantum never imports lightsim at module import time; these helpers
import it when called. They turn lightsim results into lightsim.quantum
components:

* :func:`sparams_component` runs ``lightsim.sparams.write_sparameters`` on a
  gdsfactory component and returns a table component with chosen forward
  input and output ports;
* :func:`ring_component` builds an all-pass ring from harmonic-inversion
  resonances (``lightsim.resonance.harminv``) and an escape efficiency;
* :func:`ring_sfwm` builds the SFWM source description of a ring from three
  resonances (idler, pump, signal).
"""

from __future__ import annotations

from .circuit import ring_from_resonance, table_from_sparams


def sparams_component(component, inputs, outputs, wavelengths=None, **kwargs) -> dict:
    """S-matrix of a gdsfactory component computed with lightsim (3-D FDTD),
    as a lightsim.quantum table component."""
    from lightsim.sparams import write_sparameters  # noqa: PLC0415

    sp = write_sparameters(component, wavelengths=wavelengths, **kwargs)
    return table_from_sparams(sp, inputs=inputs, outputs=outputs)


def ring_component(resonance, fsr: float, escape: float) -> dict:
    """All-pass ring from one ``lightsim.resonance.Resonance`` (frequency and
    loaded Q), the free spectral range (Hz) and the escape efficiency."""
    return ring_from_resonance(resonance.freq, resonance.Q, fsr, escape=escape)


def ring_sfwm(idler, pump, signal, escapes, length: float, ng: float, gamma: float) -> dict:
    """SFWM ring description (``ring_source`` task) from three resonances
    (objects with ``freq`` and ``Q``, or dicts with ``freq_hz`` and ``Q``),
    escape efficiencies ``(idler, pump, signal)``, ring length (m), group
    index and waveguide nonlinear parameter (1/(W m))."""

    def f(r):
        return r["freq_hz"] if isinstance(r, dict) else r.freq

    def q(r):
        return r["Q"] if isinstance(r, dict) else r.Q

    ei, ep, es = escapes
    return {
        "f_pump": f(pump), "f_signal": f(signal), "f_idler": f(idler),
        "q_pump": q(pump), "q_signal": q(signal), "q_idler": q(idler),
        "escape_pump": ep, "escape_signal": es, "escape_idler": ei,
        "length": length, "ng": ng, "gamma": gamma,
    }
