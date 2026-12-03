"""The compiled quantum functions.

They are the ``quantum`` submodule of lightsim's extension module
(``lightsim._core``, built from ``crates/lightsim-quantum-py``); this module
gives them the name the rest of the package imports them under.
"""

from .._core import quantum as _native

globals().update({name: getattr(_native, name) for name in dir(_native) if not name.startswith("__")})
__version__ = _native.__version__
