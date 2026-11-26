"""Compatibility shims (no numerical change), imported before any cobaya model is built (master and every worker).

2026-10-28: candl 2.2.0's GaussianPrior passes a Python list central value to
jnp.atleast_1d, which jax 0.10 rejects (TypeError) -- the full SPT-3G D1 TnE likelihood's 9-mode beam prior hits it.
Convert list/tuple arguments to numpy arrays before the original constructor runs.  Imported by real_target before any
cobaya model is built (master and every pool worker)."""
import numpy as np
try:
    import candl.likelihood as _cl
    if not getattr(_cl.GaussianPrior, "_gfl_compat", False):
        _init = _cl.GaussianPrior.__init__
        def __init__(self, prior_covariance, par_names, central_value=None, multiplicative_par=False):
            arr = lambda a: np.asarray(a, float) if isinstance(a, (list, tuple)) else a
            _init(self, arr(prior_covariance), par_names, arr(central_value), multiplicative_par)
        _cl.GaussianPrior.__init__ = __init__; _cl.GaussianPrior._gfl_compat = True
except ImportError:
    pass

# 2026-10-28 bug fix (sec. 159): mflike 1.0.2 BandpowerForeground._get_foreground_model_arrays rebuilds the shifted bandpasses
# only when some bandint_shift_* is NON-zero, so a point whose shifts are all exactly 0 evaluated after one with non-zero shifts
# reuses that point's bandpasses (stale foregrounds: +691 nats at the yaml ref after one ref draw).  Rebuild whenever the shift
# vector differs from the one the current bandpasses were built with -- the same bandpasses mflike intends, at every point.
try:
    import mflike.foreground as _fg
    if not getattr(_fg.BandpowerForeground, "_gfl_compat", False):
        _base = _fg.Foreground._get_foreground_model_arrays
        def _get_foreground_model_arrays(self, fg_params, ell=None):
            sh = tuple(float(fg_params.get(k, 0.0)) for k in self._bandint_shift_params)
            if getattr(self, "_gfl_shifts", None) != sh:
                self._bandpass_construction(**fg_params); self._gfl_shifts = sh
            return _base(self, fg_params, ell=ell)
        _fg.BandpowerForeground._get_foreground_model_arrays = _get_foreground_model_arrays
        _fg.BandpowerForeground._gfl_compat = True
except ImportError:
    pass
