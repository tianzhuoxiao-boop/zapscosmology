"""zaps: ZAPS (zeroth-order adaptive parallel sampler) for cobaya posteriors (init -> explore -> hand-off -> production).  See README.md and
zaps/defaults.yaml.  Run: python -m zaps.run <config.yaml> <tag>."""
import os as _os
_os.environ.setdefault("JAX_PLATFORMS", "cpu")      # export JAX_PLATFORMS=cuda on a GPU driver for faster surrogate fits
# Debug only (ZAPS_STALL_DUMP=N): every rank dumps its Python stack after N s (finds a launch stall).  Off by default: faulthandler
# walks other threads' frames while they run native code and has segfaulted a CAMB worker mid-run.
if int(_os.environ.get("ZAPS_STALL_DUMP", "0") or 0) > 0:
    import faulthandler as _fh; _fh.dump_traceback_later(int(_os.environ["ZAPS_STALL_DUMP"]), repeat=False)
import jax as _jax
_jax.config.update("jax_enable_x64", True)

__version__ = "0.2.0"
