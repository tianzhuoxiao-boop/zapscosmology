"""
JAX port of ``camspec_npipe_lite.planck_Camspec_NPIPE_lite``
(H. T. Jense & M. Vina Bertran; Planck PR4/NPIPE CamSpec, foreground-marginalised).

Structurally this is a plain Gaussian: the theory D_ell's for TT/TE/EE are
scattered into a data-vector layout, divided by their calibration factors, and
contracted with a fixed inverse covariance. Nothing about it resists autodiff.

Port notes
----------
* The SACC file is 418 MB and reading it needs the ``sacc`` package. That work
  is done once by :func:`build_cache`, which writes a small ``.npz`` holding
  only the data vector, the inverse covariance and the (ell, index) map for the
  chosen ell cuts. Production runs load the ``.npz`` and never import ``sacc``.
* The reference culls out-of-range bandpowers by zeroing the covariance rows and
  columns and putting 1e10 on the diagonal *before* inverting. That is
  reproduced exactly in :func:`build_cache`, so the inverse covariance here is
  numerically identical to the reference's.
* ``ell_cuts`` must be fixed at cache-build time, because they change the
  inverse covariance. Rebuild the cache if you change them.
"""

from __future__ import annotations

import os
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from .core import Spectra

__all__ = ["CamSpecNPIPELite", "build_cache", "DEFAULT_ELL_CUTS"]

# Matches the ell cuts in the DESI/ACT-style joint-analysis yaml, where CamSpec
# covers the low-ell side and ACT DR6 takes over above.
DEFAULT_ELL_CUTS = {"TT": [30, 1500], "TE": [30, 1000], "EE": [30, 600]}

_POL_DT = {"TT": "cl_00", "TE": "cl_0e", "EE": "cl_ee"}


def build_cache(sacc_path: str, out_path: str, ell_cuts: Optional[dict] = None) -> str:
    """Convert the CamSpec SACC file into a compact ``.npz`` for JAX use.

    Mirrors ``planck_Camspec_NPIPE_lite.initialize`` exactly, including the
    cull-then-invert ordering of the covariance handling.
    """
    import sacc

    ell_cuts = ell_cuts or DEFAULT_ELL_CUTS
    f = sacc.Sacc.load_fits(sacc_path)

    spec_meta, cull = [], []
    idx_max, lmax_theory = 0, -1
    for pol in ("TT", "TE", "EE"):
        dt = _POL_DT[pol]
        for tr1, tr2 in f.get_tracer_combinations(dt):
            lmin, lmax = ell_cuts.get(pol, (np.inf, -np.inf))
            ls, mu, ind = f.get_ell_cl(dt, tr1, tr2, return_ind=True)
            mask = np.logical_and(ls >= lmin, ls <= lmax)
            if not np.all(mask):
                cull.append(ind[~mask])
            if np.any(mask):
                spec_meta.append(
                    dict(pol=pol.lower(), ell=ls[mask].astype(int),
                         spec=mu[mask], idx=ind[mask])
                )
                idx_max = max(idx_max, int(max(ind)))
                lmax_theory = max(lmax_theory, int(ls[mask].max()) + 1)

    data_vec = np.zeros(idx_max + 1)
    for m in spec_meta:
        data_vec[m["idx"]] = m["spec"]

    covmat = np.array(f.covariance.covmat, copy=True)
    for c in cull:
        covmat[c, :] = 0.0
        covmat[:, c] = 0.0
        covmat[c, c] = 1e10
    inv_cov = np.linalg.inv(covmat)

    # Flatten the per-spectrum (ell -> data index) maps into three arrays.
    ell_map, idx_map = {}, {}
    for pol in ("tt", "te", "ee"):
        ell_map[pol] = np.concatenate(
            [m["ell"] for m in spec_meta if m["pol"] == pol] or [np.zeros(0, int)]
        ).astype(np.int64)
        idx_map[pol] = np.concatenate(
            [m["idx"] for m in spec_meta if m["pol"] == pol] or [np.zeros(0, int)]
        ).astype(np.int64)

    # Compaction. The cull-then-invert step above makes the covariance block
    # diagonal in (kept | culled), so the inverse has *exactly* zero coupling
    # between the blocks (asserted below, not assumed). Culled entries also
    # have data_vec = theory = 0, so they contribute identically nothing to
    # chi^2 -- dropping them is exact, and here removes 53% of the data vector
    # and ~78% of the matvec cost.
    kept = np.unique(np.concatenate([idx_map[p] for p in ("tt", "te", "ee")]))
    mask = np.zeros(inv_cov.shape[0], bool)
    mask[kept] = True
    coupling = np.abs(inv_cov[np.ix_(mask, ~mask)]).max() if (~mask).any() else 0.0
    if coupling != 0.0:
        raise AssertionError(
            f"inv_cov couples kept and culled bandpowers (max |.| = {coupling:.3e}); "
            "compaction would not be exact. Refusing to write a lossy cache."
        )
    remap = np.full(inv_cov.shape[0], -1, dtype=np.int64)
    remap[kept] = np.arange(kept.size)

    payload = dict(
        data_vec=data_vec[kept],
        inv_cov=np.ascontiguousarray(inv_cov[np.ix_(kept, kept)]),
        lmax_theory=lmax_theory,
        n_uncompacted=inv_cov.shape[0],
    )
    for pol in ("tt", "te", "ee"):
        payload[f"{pol}_ell"] = ell_map[pol]
        payload[f"{pol}_idx"] = remap[idx_map[pol]]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path


class CamSpecNPIPELite(NamedTuple):
    """Frozen, jittable CamSpec-NPIPE-lite likelihood."""

    data_vec: jnp.ndarray
    inv_cov: jnp.ndarray
    tt_ell: jnp.ndarray
    tt_idx: jnp.ndarray
    te_ell: jnp.ndarray
    te_idx: jnp.ndarray
    ee_ell: jnp.ndarray
    ee_idx: jnp.ndarray
    lmax_theory: int

    @classmethod
    def load(cls, cache_path: str) -> "CamSpecNPIPELite":
        d = np.load(cache_path)
        return cls(
            data_vec=jnp.asarray(d["data_vec"]),
            inv_cov=jnp.asarray(d["inv_cov"]),
            tt_ell=jnp.asarray(d["tt_ell"]),
            tt_idx=jnp.asarray(d["tt_idx"]),
            te_ell=jnp.asarray(d["te_ell"]),
            te_idx=jnp.asarray(d["te_idx"]),
            ee_ell=jnp.asarray(d["ee_ell"]),
            ee_idx=jnp.asarray(d["ee_idx"]),
            lmax_theory=int(d["lmax_theory"]),
        )

    @classmethod
    def from_original(cls, lik) -> "CamSpecNPIPELite":
        """Freeze an initialised cobaya ``planck_Camspec_NPIPE_lite`` instance (its own ell cuts, data vector and inverse
        covariance), compacted to the kept bandpowers exactly as :func:`build_cache` does.  No cache file, no ``sacc`` import."""
        ell_map, idx_map = {}, {}
        for pol in ("tt", "te", "ee"):
            ell_map[pol] = np.concatenate(
                [m["ell"] for m in lik.spec_meta if m["pol"] == pol] or [np.zeros(0, int)]
            ).astype(np.int64)
            idx_map[pol] = np.concatenate(
                [m["idx"] for m in lik.spec_meta if m["pol"] == pol] or [np.zeros(0, int)]
            ).astype(np.int64)
        inv_cov = np.asarray(lik.inv_cov)
        kept = np.unique(np.concatenate([idx_map[p] for p in ("tt", "te", "ee")]))
        mask = np.zeros(inv_cov.shape[0], bool)
        mask[kept] = True
        coupling = np.abs(inv_cov[np.ix_(mask, ~mask)]).max() if (~mask).any() else 0.0
        if coupling != 0.0:
            raise AssertionError(f"inv_cov couples kept and culled bandpowers (max |.| = {coupling:.3e})")
        remap = np.full(inv_cov.shape[0], -1, dtype=np.int64)
        remap[kept] = np.arange(kept.size)
        return cls(
            data_vec=jnp.asarray(np.asarray(lik.data_vec)[kept]),
            inv_cov=jnp.asarray(np.ascontiguousarray(inv_cov[np.ix_(kept, kept)])),
            tt_ell=jnp.asarray(ell_map["tt"]),
            tt_idx=jnp.asarray(remap[idx_map["tt"]]),
            te_ell=jnp.asarray(ell_map["te"]),
            te_idx=jnp.asarray(remap[idx_map["te"]]),
            ee_ell=jnp.asarray(ell_map["ee"]),
            ee_idx=jnp.asarray(remap[idx_map["ee"]]),
            lmax_theory=int(lik.lmax_theory),
        )

    def chi_square(
        self,
        tt: jnp.ndarray,
        te: jnp.ndarray,
        ee: jnp.ndarray,
        A_planck: float,
        calTE: float,
        calEE: float,
    ) -> jnp.ndarray:
        a2 = A_planck**2
        ps = jnp.zeros_like(self.data_vec)
        ps = ps.at[self.tt_idx].set(tt[self.tt_ell] / a2)
        ps = ps.at[self.te_idx].set(te[self.te_ell] / (calTE * a2))
        ps = ps.at[self.ee_idx].set(ee[self.ee_ell] / (calEE * a2))
        delta = self.data_vec - ps
        return delta @ self.inv_cov @ delta

    def logp(
        self,
        spectra: Spectra,
        A_planck: float = 1.0,
        calTE: float = 1.0,
        calEE: float = 1.0,
    ) -> jnp.ndarray:
        tt, te, ee = spectra.require("tt", "te", "ee")
        return -0.5 * self.chi_square(tt, te, ee, A_planck, calTE, calEE)

    @property
    def lmax_required(self) -> int:
        return self.lmax_theory
