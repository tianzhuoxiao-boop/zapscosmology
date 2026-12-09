"""JAX ports of CMB likelihoods, used for exact nuisance-parameter gradients at fixed (cached) theory spectra.

Each class is frozen from the worker's own initialised cobaya likelihood (``from_original``), so the data selection always
matches the yaml.  Upstream: https://github.com/tianzhuoxiao-boop/jaxlikes (MIT).

==============================  ==========================================
class                           cobaya component
==============================  ==========================================
CamSpecNPIPEFull                planck_NPIPE_highl_CamSpec.TTTEEE
CamSpecNPIPELite                camspec_npipe_lite
ACTDR6MFLikeJAX                 act_dr6_mflike.ACTDR6MFLike (+ mflike.BandpowerForeground)
ACTDR6CMBOnlyJAX                act_dr6_cmbonly.ACTDR6CMBonly
PlikLiteActCutJAX               act_dr6_cmbonly.PlanckActCut
==============================  ==========================================

SPT-3G (candl) is JAX-native and is differentiated directly.
"""
from .core import Spectra
from .camspec_npipe_full import CamSpecNPIPEFull
from .camspec_npipe_lite import CamSpecNPIPELite
from .act_dr6_mflike_jax import ACTDR6MFLikeJAX
from .act_cmbonly_jax import ACTDR6CMBOnlyJAX
from .plik_lite_actcut_jax import PlikLiteActCutJAX

__all__ = ["Spectra", "CamSpecNPIPEFull", "CamSpecNPIPELite", "ACTDR6MFLikeJAX", "ACTDR6CMBOnlyJAX", "PlikLiteActCutJAX"]
