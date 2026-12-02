"""Electro-optic (Pockels) multiscale pipeline, native in Rust (``lightsim-eo``).

RF field in the crystal -> Pockels coupling -> optical response, each step
a stated level of theory (see the user guide, electro-optics):

* RF field per volt: quasi-static 2-D finite elements on the cross-section
  (``"fem-2d"``), quasi-static 3-D finite volumes on the FDTD grid lines
  (``"grid-3d"``), or an external field on a rectilinear grid, e.g. the
  full-wave RF solver's E(r, f) per port volt (``"fields"``);
* Pockels coupling with the full third-rank tensor r_ijk (Voigt notation,
  crystal classes, any orientation): ``Delta(eps^-1)_ij = r_ijk E_k`` and the
  exact perturbed tensor ``(eps^-1 + Delta)^-1`` with its off-diagonal terms;
* optical response: first-order perturbation
  ``Delta beta = (omega eps0 / 4P) int E* . Delta eps . E dA`` of the
  finite-element mode (checked against full re-solves), V_pi L, Mach-Zehnder
  transmission against voltage, ring tuning, and the travelling-wave
  small-signal response (quasi-TEM line: Z0, n_m, loss) with its 3-dB
  bandwidth.

All inputs are SI. :func:`run` takes the JSON spec of
``lightsim electro-optic SPEC.json`` as a dict and returns the result dict.
"""

from __future__ import annotations

import json

__all__ = ["run", "tfln", "crystal", "cut", "perturbed_eps", "plane_wave_indices", "validate", "tfln_gradient", "tensor_medium", "dft_fields"]


def _core():
    from . import _core

    return _core


def run(spec: dict) -> dict:
    """Run the pipeline of a spec (the JSON of ``lightsim electro-optic``)."""
    return json.loads(_core().eo_run(json.dumps(spec)))


def tfln(**params) -> dict:
    """``{"tfln": {...}}`` device entry of a spec: a thin-film rib pair in the
    gaps of a ground-signal-ground line (``film``, ``slab``, ``width_top``,
    ``sidewall``, ``box_thickness``, ``substrate``, ``cladding``, ``gap``,
    ``signal_width``, ``ground_width``, ``metal_thickness``, ``crystal``,
    ``cut``, ``index``, ``two_arms`` and mesh sizes ``rib_size``,
    ``metal_size``, ``max_size``; metres and degrees). Shapes: ``rib1``,
    ``rib2``, ``slab``, ``box``, ``substrate``, ``cladding``, ``signal``,
    ``ground1``, ``ground2``, ``air``."""
    return {"tfln": dict(params)}


def crystal(name: str, wavelength: float, index=None) -> dict:
    """Library crystal (``"LiNbO3"``, ``"LiTaO3"``): Voigt tensor ``r`` (6x3,
    m/V, crystal frame), static permittivity, n_o, n_e and the references."""
    r, eps, no, ne, ref = _core().eo_crystal(name, float(wavelength), index)
    return {"r": r, "eps_static": eps, "n_o": no, "n_e": ne, "reference": ref}


def cut(name: str):
    """Rotation (crystal -> simulation frame) of a named cut (``"x-cut"``,
    ``"x-cut-z-prop"``, ``"z-cut"``, ``"z-cut-y-prop"``, ``"y-cut"``)."""
    return _core().eo_cut(name)


def perturbed_eps(r, eps, rot, e):
    """(exact, first-order, diagonal-only) perturbed permittivity in the
    simulation frame for crystal-frame ``r`` (6x3) and ``eps`` (3x3), rotation
    ``rot`` and field ``e`` (V/m, simulation frame)."""
    return _core().eo_perturbed_eps([list(map(float, x)) for x in r], [list(map(float, x)) for x in eps], [list(map(float, x)) for x in rot], [float(v) for v in e])


def plane_wave_indices(eps, k=(0.0, 0.0, 1.0)):
    """Exact indices of the two plane waves along ``k`` (index ellipsoid)."""
    return _core().eo_plane_wave_indices([list(map(float, x)) for x in eps], [float(v) for v in k])


def validate(only: str | None = None):
    """Run the electro-optic validation cases; list of (name, passed, summary)."""
    return _core().eo_validate(only)


def tfln_gradient(device: dict, wavelength: float = 1.55e-6, margin: float = 1.0e-6, mode_size: float = 0.12e-6, rib_size: float = 30e-9, metal_size: float = 40e-9) -> dict:
    """Adjoint gradient through the chain (electrostatics adjoint plus the
    optical eigenvalue's mixed derivative) of dn_eff/dV and the modal metal
    loss of a one-gap thin-film phase shifter (``device``: the :func:`tfln`
    fields) with respect to ``gap``, ``rib_width`` and ``slab`` (per metre).
    ``margin``: optical window beyond the rib base sideways, 1 um below and above (include the electrodes
    for the metal loss). Returns ``{"dn_dv", "dn_dv_overlap", "neff", "loss_db_per_m",
    "gradients": {name: {"d_dn_dv", "d_loss", "d_neff"}}}``."""
    return json.loads(_core().eo_tfln_gradient(json.dumps(device), float(wavelength), float(margin), float(mode_size), float(rib_size), float(metal_size)))


def tensor_medium(name: str, eps_samples, box_min, box_max, dims) -> dict:
    """FDTD medium (JSON dict of the spec) whose permittivity is a general
    tensor grid, e.g. the electro-optically perturbed tensor with its
    off-diagonal terms: ``eps_samples`` is a sequence of 3x3 tensors (or
    six numbers xx, yy, zz, yz, xz, xy) on a regular grid of ``dims``
    points spanning ``box_min``..``box_max`` (x-major), interpolated
    trilinearly at every Yee E position. Runs on the CPU and CUDA engines
    through the per-cell tensor update (a director-field medium carrying
    ``tensor``)."""
    flat = []
    for t in eps_samples:
        if len(t) == 6:
            flat.extend(float(v) for v in t)
        else:
            flat.extend([float(t[0][0]), float(t[1][1]), float(t[2][2]), float(t[1][2]), float(t[0][2]), float(t[0][1])])
    e_max = max(flat[i] for i in range(len(flat)) if i % 6 < 3)
    return {"name": name, "eps": [e_max] * 3, "director": {"eps_o": e_max, "eps_e": e_max, "min": list(box_min), "max": list(box_max), "dims": list(dims), "director": [], "tensor": flat}}


def dft_fields(res, sim, monitor: str, scale=None) -> list:
    """The E field of a ``DFTMonitor`` (recording Ex, Ey, Ez over a box) as
    the ``rf.fields`` input of :func:`run`, one dict per frequency: each
    component on its own Yee lattice (``"Ex_x"``, ``"Ex_y"``, ``"Ex_z"``,
    ...), so that no value is averaged across a material face, with its real
    and imaginary parts. ``scale`` (one complex number per frequency)
    divides the field: the port voltage of a lumped port
    (``lightsim.rf.port(res, name)["v"]``) for the field per volt, or the
    source spectrum (``res.source_spectrum(name, monitor=monitor)[1]``) for
    the field per unit incident amplitude."""
    import numpy as np

    nodes = [np.asarray(a) for a in sim.grid()]
    out = None
    for c, ax in (("Ex", 0), ("Ey", 1), ("Ez", 2)):
        a = np.asarray(res.field(monitor, c))
        if out is None:
            nf = a.shape[0]
            sc = np.ones(nf) if scale is None else np.asarray(scale).reshape(-1)
            out = [dict() for _ in range(nf)]
        o = res.raw["dft"][monitor]["fields"][c]["origin"]
        lat = []
        for q in range(3):
            n = a.shape[q + 1]
            lat.append(0.5 * (nodes[q][o[q]: o[q] + n] + nodes[q][o[q] + 1: o[q] + n + 1]) if q == ax else nodes[q][o[q]: o[q] + n])
        for fi in range(nf):
            v = a[fi] / sc[fi]
            d = out[fi]
            for q, k in enumerate("xyz"):
                d[f"{c}_{k}"] = lat[q].tolist()
            d[c], d[c + "_im"] = np.real(v).ravel().tolist(), np.imag(v).ravel().tolist()
    return out
