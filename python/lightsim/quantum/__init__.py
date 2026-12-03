"""lightsim.quantum: quantum light in photonic integrated circuits.

Circuits are built from classical scattering matrices (from lightsim, from
files, or ideal built-ins); photons (Fock states, partially distinguishable
photons with spectra) and Gaussian states are propagated through them.

The numerical core is Rust (``lightsim.quantum._core``); this package adds
circuit builders that produce the JSON document format shared with the CLI
and the gamma desktop app, and converters from lightsim results.
"""

from __future__ import annotations

from ._core import (  # noqa: F401
    __version__,
    clements,
    component_catalog,
    dilate,
    fock_amplitude,
    fock_distribution,
    gaussian_photon_statistics,
    gaussian_pnr_probability,
    gaussian_threshold_distribution,
    hafnian,
    hafnian_batch,
    gaussian_pnr_probabilities,
    permanent_repeated_batch,
    torontonian_batch,
    has_cuda,
    has_wgpu,
    permanent,
    permanent_repeated,
    read_sparameters,
    torontonian,
)
from .circuit import (  # noqa: F401
    C0,
    Circuit,
    Netlist,
    cmatrix,
    from_cmatrix,
    ring_from_resonance,
    table_from_sparams,
)
from .api import distribution, gate, hom, run, transfer, validate  # noqa: F401
from . import diff  # noqa: F401

if has_cuda or has_wgpu:
    from ._core import gpu_devices, gpu_fock_distribution, gpu_permanent, gpu_slos_probabilities  # noqa: F401
