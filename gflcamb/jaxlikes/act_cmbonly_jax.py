"""Thin JAX wrapper for the official ACT DR6 CMB-only (ACT-lite) likelihood.

This module deliberately does not alter or reimplement the validated jaxlikes
modules.  It converts an already-initialized official ``ACTDR6CMBonly`` object
into fixed JAX arrays/matrices once, then evaluates exactly the same Gaussian
quadratic form in JAX.

The official likelihood consumes zero-indexed D_ell (muK^2) and applies
A_act^{-2}, with an additional P_act^{-1} for each E leg.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from .core import Spectra

__all__ = ["ACTDR6CMBOnlyJAX"]


class ACTDR6CMBOnlyJAX(NamedTuple):
    data_vec: jnp.ndarray
    inv_cov: jnp.ndarray
    op_tt: jnp.ndarray
    op_te: jnp.ndarray
    op_ee: jnp.ndarray
    lmax_required: int

    @classmethod
    def from_original(cls, original) -> "ACTDR6CMBOnlyJAX":
        """Freeze an initialized official ``ACTDR6CMBonly`` object into JAX.

        This is intentionally based on the official object's already-loaded
        ``spec_meta``, ``data_vec`` and ``inv_cov`` so that data selection and
        ell cuts are exactly those of the original instance.
        """
        ndata = int(np.asarray(original.data_vec).size)
        lmax = int(original.lmax_theory)
        ops = {"tt": np.zeros((ndata, lmax + 1)),
               "te": np.zeros((ndata, lmax + 1)),
               "ee": np.zeros((ndata, lmax + 1))}

        for m in original.spec_meta:
            pol = m["pol"]
            if pol not in ops:
                continue
            idx = np.asarray(m["idx"], dtype=int)
            ls = np.asarray(m["window"].values, dtype=int)
            win = np.asarray(m["window"].weight).T
            # Original: ps_vec[idx] = win @ cl[pol][ls].
            # Accumulate that linear mapping into one dense static operator.
            ops[pol][np.ix_(idx, ls)] += win

        return cls(
            data_vec=jnp.asarray(np.asarray(original.data_vec)),
            inv_cov=jnp.asarray(np.asarray(original.inv_cov)),
            op_tt=jnp.asarray(ops["tt"]),
            op_te=jnp.asarray(ops["te"]),
            op_ee=jnp.asarray(ops["ee"]),
            lmax_required=lmax,
        )

    def logp(self, spectra: Spectra, A_act: float = 1.0, P_act: float = 1.0):
        tt, te, ee = spectra.require("tt", "te", "ee")

    # Match the theory-vector length expected by the frozen ACT operators.
    # This reproduces the behavior of the original likelihood, which only
    # consumes the multipoles covered by its window functions.
        ncl = self.op_tt.shape[1]

        tt = tt[:ncl]
        te = te[:ncl]
        ee = ee[:ncl]

    # TT: no P_act; TE: one E leg; EE: two E legs.
        ps = (
        self.op_tt @ (tt / A_act**2)
        + self.op_te @ (te / (A_act**2 * P_act))
        + self.op_ee @ (ee / (A_act**2 * P_act**2))
        )

        delta = self.data_vec - ps
        return -0.5 * delta @ self.inv_cov @ delta
