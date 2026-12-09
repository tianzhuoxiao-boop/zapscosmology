"""JAX wrapper for Planck PR3 plik-lite TTTEEE with the ACT DR6 "P-ACT" cut.

Frozen from an initialized official ``act_dr6_cmbonly.PlanckActCut`` instance
(Cobaya ``PlanckPlikLite`` subclass, plik_lite_v22). PlanckActCut keeps a bin only
if it lies entirely inside [lmin_cut, lmax_cut] and neutralizes the others by
zeroing their covariance rows and putting 1e10 on the diagonal. Here the cut bins
are removed outright (same chi^2 up to O(1e-10) of the 1e10 trick).

Theory: zero-indexed D_ell (muK^2); binned with Cobaya's weights (which already
include the 2pi/l(l+1) D->C factor) and divided by A_planck^2.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from .core import Spectra

__all__ = ["PlikLiteActCutJAX"]

_CL = ["tt", "te", "ee"]


class PlikLiteActCutJAX(NamedTuple):
    data_vec: jnp.ndarray
    inv_cov: jnp.ndarray
    op_tt: jnp.ndarray
    op_te: jnp.ndarray
    op_ee: jnp.ndarray
    lmax_required: int
    kept_lranges: dict  # {"tt": (lmin, lmax, nbins), ...} for validation

    @classmethod
    def from_original(cls, original) -> "PlikLiteActCutJAX":
        lmax = int(original.lmax)
        n_all = original.used_indices.size
        cov = np.asarray(original.cov)
        # Bins neutralized by PlanckActCut: diagonal set to 1e10 and rows zeroed.
        cut = np.isclose(np.diag(cov), 1e10)
        ops = {c: np.zeros((n_all, lmax + 1)) for c in _CL}
        ix, ranges = 0, {}
        for tp, c in enumerate(_CL):
            bins = original.used_bins[tp]
            for i in bins:
                lo, hi = int(original.blmin[i]), int(original.blmax[i])
                ops[c][ix, lo:hi + 1] = original.weights[lo:hi + 1]
                ix += 1
            sel = ~cut[ix - len(bins):ix]
            if len(bins) and sel.any():
                b = np.asarray(bins)[sel]
                ranges[c] = (int(original.blmin[b[0]]), int(original.blmax[b[-1]]), int(sel.sum()))
        keep = ~cut
        C = cov[np.ix_(keep, keep)]
        return cls(
            data_vec=jnp.asarray(np.asarray(original.X_data)[keep]),
            inv_cov=jnp.asarray(np.linalg.inv(C)),
            op_tt=jnp.asarray(ops["tt"][keep]),
            op_te=jnp.asarray(ops["te"][keep]),
            op_ee=jnp.asarray(ops["ee"][keep]),
            lmax_required=lmax,
            kept_lranges=ranges,
        )

    def logp(self, spectra: Spectra, A_planck: float = 1.0):
        tt, te, ee = spectra.require("tt", "te", "ee")
        n = self.op_tt.shape[1]
        th = (self.op_tt @ tt[:n] + self.op_te @ te[:n] + self.op_ee @ ee[:n]) / A_planck**2
        r = self.data_vec - th
        return -0.5 * r @ (self.inv_cov @ r)
