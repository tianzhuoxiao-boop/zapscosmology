"""
Core data contracts shared by every likelihood in :mod:`jaxlikes`.

Conventions (chosen to match the reference cobaya implementations exactly, so
that ported likelihoods can be validated against them number-for-number):

* CMB spectra are **D_ell = ell (ell + 1) C_ell / 2 pi** in **muK^2**
  -- i.e. cobaya's ``get_Cl(ell_factor=True)``.
* Spectra are **zero-indexed by multipole**: ``tt[l]`` is the value at
  multipole ``l``, and entries below ``lmin`` are zero. This is what every
  cobaya CMB likelihood assumes internally.
* The lensing likelihood is the one exception and wants raw ``C_ell^phiphi``;
  it is handled inside that module.

Everything here is a JAX pytree, so a ``Spectra`` instance can be passed
through ``jit`` / ``grad`` / ``vmap`` boundaries without special-casing.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

__all__ = [
    "Spectra",
    "Background",
    "from_emulator_dict",
    "pad_to_ell_indexed",
    "C_KM_S",
]

# CODATA / cobaya's Const.c_km_s. Kept identical to cobaya so BAO and SN
# predictions agree to machine precision with the reference.
C_KM_S = 299792.458


class Spectra(NamedTuple):
    """Lensed CMB power spectra, D_ell in muK^2, indexed by multipole.

    Any component that a given likelihood does not need may be left ``None``.
    ``pp`` is the lensing potential spectrum C_ell^phiphi (no ell factors, and
    *not* in muK^2) because that is what the lensing likelihood consumes.
    """

    tt: Optional[jnp.ndarray] = None
    te: Optional[jnp.ndarray] = None
    ee: Optional[jnp.ndarray] = None
    bb: Optional[jnp.ndarray] = None
    pp: Optional[jnp.ndarray] = None

    def require(self, *names: str) -> tuple:
        """Fetch components, raising a clear error if a likelihood's input is missing."""
        out = []
        for n in names:
            v = getattr(self, n)
            if v is None:
                raise ValueError(
                    f"Spectra.{n} is required by this likelihood but was not provided."
                )
            out.append(v)
        return tuple(out)


class Background(NamedTuple):
    """Background quantities evaluated on a likelihood-specific redshift grid.

    Populate this either from ``jaxace`` (analytic, differentiable) or from a
    trained ACE emulator. Units follow cobaya:

    * ``ang_diam_dist``  -- D_A(z) in Mpc
    * ``hubble_km_s_mpc``-- H(z) in km/s/Mpc
    * ``rdrag``          -- sound horizon at the drag epoch, Mpc (scalar)
    """

    z: jnp.ndarray
    ang_diam_dist: Optional[jnp.ndarray] = None
    hubble_km_s_mpc: Optional[jnp.ndarray] = None
    rdrag: Optional[jnp.ndarray] = None


def pad_to_ell_indexed(
    values: jnp.ndarray, ell: jnp.ndarray, lmax: int
) -> jnp.ndarray:
    """Scatter ``values`` defined on the grid ``ell`` into a 0..lmax array.

    Emulators (jaxcapse included) return spectra on their own multipole grid,
    typically starting at ell=2. Likelihoods here index by multipole directly,
    so this is the adapter between the two. Multipoles outside ``[0, lmax]``
    are dropped; multipoles not covered by ``ell`` stay zero.

    ``ell`` must be a concrete (traced-value-independent) array, since it is
    used for indexing; ``values`` may be a tracer.
    """
    ell = jnp.asarray(ell)
    out = jnp.zeros(lmax + 1, dtype=jnp.result_type(values, jnp.float64))
    keep = ell <= lmax
    # ``mode="drop"`` makes the out-of-range writes no-ops rather than clipping
    # them onto the last element, which would silently corrupt the last bin.
    return out.at[jnp.where(keep, ell, lmax + 1)].set(
        jnp.where(keep, values, 0.0), mode="drop"
    )


def from_emulator_dict(
    emulator_output: dict,
    ell: jnp.ndarray,
    lmax: int,
    pp_from_emulator_is_clpp: bool = True,
) -> Spectra:
    """Build a :class:`Spectra` from a dict of jaxcapse emulator outputs.

    Parameters
    ----------
    emulator_output
        Mapping like ``{"tt": arr, "te": arr, "ee": arr, "pp": arr}`` where each
        array is the raw output of ``jaxcapse`` ``MLP.get_Cl`` for that channel,
        evaluated on the shared multipole grid ``ell``.
    ell
        Multipole grid of the emulator outputs (concrete array).
    lmax
        Highest multipole the consuming likelihood needs.
    pp_from_emulator_is_clpp
        Capse's ``pp`` head is trained on C_ell^phiphi. Set ``False`` if your
        emulator instead emits [l(l+1)]^2 C_ell^phiphi / 2pi, in which case the
        ell factors are divided out here.

    Notes
    -----
    This does **not** guess your emulator's normalisation. Capse emulators are
    trained on D_ell in muK^2 for tt/te/ee, which is already the convention
    here, so the mapping is a pure regrid. Verify once against CAMB/CLASS for
    your specific trained weights before trusting a production chain.
    """
    kw = {}
    for key in ("tt", "te", "ee", "bb"):
        if key in emulator_output:
            kw[key] = pad_to_ell_indexed(emulator_output[key], ell, lmax)
    if "pp" in emulator_output:
        pp = emulator_output["pp"]
        if not pp_from_emulator_is_clpp:
            fac = (ell * (ell + 1.0)) ** 2 / (2.0 * jnp.pi)
            pp = pp / jnp.where(fac == 0, 1.0, fac)
        kw["pp"] = pad_to_ell_indexed(pp, ell, lmax)
    return Spectra(**kw)


def background_from_jaxace(
    cosmo,
    z: jnp.ndarray,
    rdrag: jnp.ndarray,
    want_hubble: bool = True,
) -> Background:
    """Assemble a :class:`Background` from a ``jaxace.w0waCDMCosmology``.

    ``rdrag`` must come from an ACE emulator head (or any differentiable
    source); jaxace's background module does not solve recombination, so there
    is deliberately no fallback that would silently invent a value here.
    """
    import jaxace

    z = jnp.asarray(z)
    d_a = cosmo.dA_z(z)
    hz = None
    if want_hubble:
        hz = 100.0 * cosmo.h * cosmo.E_z(z)
    return Background(
        z=z,
        ang_diam_dist=d_a,
        hubble_km_s_mpc=hz,
        rdrag=jnp.asarray(rdrag),
    )
