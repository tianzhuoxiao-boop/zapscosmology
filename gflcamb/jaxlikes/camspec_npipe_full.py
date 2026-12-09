"""
JAX port of Cobaya's ``planck_NPIPE_highl_CamSpec.TTTEEE`` (Planck PR4 CamSpec,
Rosenberg, Gratton & Efstathiou 2022), the full multi-frequency likelihood that
``camspec_npipe_lite`` marginalises.

The reference compares the binned-free D_ell data vector (143x143, 217x217,
143x217 TT, then TE and EE) with theory + a power-law TT foreground residual
per frequency pair, A (l/1500)^n, divided by per-block calibrations, through a
fixed inverse covariance. Everything here is frozen from an initialised Cobaya
instance (data vector, inverse covariance, ell ranges), so data selection and
``use_range`` cuts are exactly the reference's.

Nuisances: amp_143, amp_217, amp_143x217, n_143, n_217, n_143x217 (uniform
[0, 50] and [0, 5] in the reference), A_planck, calTE, calEE. amp_100 = 0,
n_100 = 1, cal0 = cal2 = 1 are fixed as in the reference's TTTEEE.yaml.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax.numpy as jnp

PIVOT = 1500.0
TT_PAIRS = ("100", "143", "217", "143x217")  # foreground/cal block order of the reference
NUISANCE = tuple(f"{k}_{p}" for k in ("amp", "n") for p in TT_PAIRS[1:])


class CamSpecNPIPEFull(NamedTuple):
    data_vec: jnp.ndarray
    inv_cov: jnp.ndarray
    ell: jnp.ndarray       # multipole of each data point
    block: jnp.ndarray     # reference block 0..5 (4 TT pairs, TE, EE) of each data point
    lmax_theory: int

    @classmethod
    def from_original(cls, original) -> "CamSpecNPIPEFull":
        """Freeze an initialised Cobaya CamSpec (NPIPE) likelihood into JAX."""
        ell, block = [], []
        for i, n in enumerate(original.used_sizes):
            if n > 0:
                ell.append(np.asarray(original.ell_ranges[i], dtype=int))
                block.append(np.full(n, i, dtype=int))
        return cls(
            data_vec=jnp.asarray(original.data_vector, dtype=jnp.float64),
            inv_cov=jnp.asarray(original.covinv, dtype=jnp.float64),
            ell=jnp.asarray(np.concatenate(ell)),
            block=jnp.asarray(np.concatenate(block)),
            lmax_theory=int(np.max(original.lmax)),
        )

    def chi_square(self, tt, te, ee, p) -> jnp.ndarray:
        get = lambda k, d: p.get(k, d)
        x = self.ell / PIVOT
        amp = jnp.stack([get("amp_" + q, 0.0) for q in TT_PAIRS])
        tilt = jnp.stack([get("n_" + q, 1.0) for q in TT_PAIRS])
        cal0, cal2 = get("cal0", 1.0), get("cal2", 1.0)
        cals = jnp.stack([cal0, 1.0, cal2, jnp.sqrt(cal2), get("calTE", 1.0), get("calEE", 1.0)])
        cals = cals * get("A_planck", 1.0) ** 2
        is_tt = self.block <= 3
        bt = jnp.minimum(self.block, 3)
        fg = jnp.where(is_tt, amp[bt] * x ** tilt[bt], 0.0)
        cl = jnp.where(is_tt, tt[self.ell], jnp.where(self.block == 4, te[self.ell], ee[self.ell]))
        delta = self.data_vec - (cl + fg) / cals[self.block]
        return delta @ self.inv_cov @ delta

    def logp(self, spectra, params) -> jnp.ndarray:
        tt, te, ee = spectra.require("tt", "te", "ee")
        return -0.5 * self.chi_square(tt, te, ee, params)

    @property
    def lmax_required(self) -> int:
        return self.lmax_theory
