"""
JAX port of the ACT DR6 multi-frequency likelihood (``act_dr6_mflike.ACTDR6MFLike``
with the ``mflike.BandpowerForeground`` theory, fgspectra foregrounds).

Model, per array pair (a, b) and spectrum p in {tt, te, ee}, on the bandpower ell grid:

    D_obs = cal_p(a, b) * (D_cmb_p + fg_p(a, b))
    fg_tt = kSZ + (tSZ, CIB-clustered, tSZxCIB) + CIB-Poisson + dust + radio
    fg_te, fg_ee = radio + dust

Each foreground is SED(a) SED(b) C(ell), where SED is integrated over the array's
bandpass: nu -> nu + bandint_shift, weights bp * dB/dT(nu) * beam(nu, ell), normalised
per ell. All of that is ported literally from mflike/fgspectra. Fixed inputs (ell
templates, bandpasses, chromatic beams, binning windows, data, inverse covariance)
are frozen from initialised reference objects by :meth:`from_original`, so cuts and
data selection are exactly the reference's.

Not supported (asserted off): polarisation rotation (alpha_*), systematics
templates, symmetrize, bandpass-shifted beam sets, top-hat bands.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from scipy import constants

T_CMB = 2.72548
H_OVER_KT_CMB = constants.h * 1e9 / constants.k / T_CMB
H_OVER_K = 1e9 * constants.h / constants.k

FG_PARAMS = ("a_tSZ", "alpha_tSZ", "a_kSZ", "a_p", "beta_p", "a_c", "beta_c", "a_s", "beta_s",
             "a_gtt", "a_gte", "a_gee", "a_psee", "a_pste", "xi", "alpha_s", "T_effd", "beta_d",
             "alpha_dT", "alpha_dE", "alpha_p", "T_d")


def _trapz(y, x, axis=0):
    dx = jnp.diff(x)
    y0 = jnp.take(y, jnp.arange(y.shape[axis] - 1), axis=axis)
    y1 = jnp.take(y, jnp.arange(1, y.shape[axis]), axis=axis)
    shape = [1] * y.ndim
    shape[axis] = -1
    return jnp.sum(0.5 * (y0 + y1) * dx.reshape(shape), axis=axis)


def _cmb2bb(nu):
    x = nu * H_OVER_KT_CMB
    return jnp.exp(x) * (nu * x / jnp.expm1(x)) ** 2


def _rj2cmb(nu):
    x = H_OVER_KT_CMB * nu
    return (jnp.expm1(x) / x) ** 2 / jnp.exp(x)


def _sed_powerlaw(nu, beta, nu_0):
    return (nu / nu_0) ** beta * (_rj2cmb(nu) / _rj2cmb(nu_0))


def _sed_mbb(nu, beta, temp, nu_0):
    x, x0 = H_OVER_K * nu / temp, H_OVER_K * nu_0 / temp
    return (nu / nu_0) ** (beta + 1.0) * jnp.expm1(x0) / jnp.expm1(x) * (_rj2cmb(nu) / _rj2cmb(nu_0))


def _sed_tsz(nu, nu_0):
    f = lambda n: (lambda x: x / jnp.tanh(x / 2.0) - 4.0)(H_OVER_KT_CMB * n)
    return f(nu) / f(nu_0)


class ACTDR6MFLikeJAX:
    """Frozen, jittable ACT DR6 MFLike likelihood."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @classmethod
    def from_original(cls, like, fg, ell_cuts=None) -> "ACTDR6MFLikeJAX":
        """Freeze an initialised ``ACTDR6MFLike`` and its ``BandpowerForeground``.

        ``ell_cuts`` ({"TT": [lo, hi], "TE": ..., "EE": ...}) keeps only bandpowers
        whose window-weighted ell lies in range (TE also covers ET); the covariance
        is cut and re-inverted.
        """
        assert not like.defaults["symmetrize"], "symmetrize not supported"
        assert not like.systematics_template, "systematics templates not supported"
        assert not fg.use_top_hat_band, "top-hat bands not supported"
        assert not (fg.use_beam_profile and fg.bandsh_beams_path), "shifted beam sets not supported"
        exps = list(like.experiments)
        assert exps == list(fg.experiments)
        ell = np.asarray(like.l_bpws)
        assert np.array_equal(ell, np.asarray(fg.ells))
        pols = ("tt", "te", "ee")

        # Binning: one row per data point, reading one (pol, a, b) spectrum.
        keys, key_idx = [], np.zeros(like.data_vec.size, dtype=int)
        W = np.zeros((like.data_vec.size, ell.size))
        for m in like.spec_meta:
            p = m["pol"]
            key = (p, m["t2"], m["t1"]) if m["hasYX_xsp"] else (p, m["t1"], m["t2"])
            k = (pols.index(p), exps.index(key[1]), exps.index(key[2]))
            if k not in keys:
                keys.append(k)
            for i, nonzero, weights in zip(m["ids"], m["bpw"].nonzeros, m["bpw"].sliced_weights):
                W[i, nonzero] = weights
                key_idx[i] = keys.index(k)

        data_vec, inv_cov = np.asarray(like.data_vec), np.asarray(like.inv_cov)
        if ell_cuts:
            leff = W @ ell / W.sum(axis=1)
            pol_of_row = np.array([pols[keys[k][0]] for k in key_idx])
            keep = np.ones(leff.size, bool)
            for pol, (lo, hi) in ell_cuts.items():
                sel = pol_of_row == pol.lower()
                keep[sel] = (leff[sel] >= lo) & (leff[sel] <= hi)
            cov = np.linalg.inv(inv_cov)[np.ix_(keep, keep)]
            data_vec, inv_cov, W, key_idx = data_vec[keep], np.linalg.inv(cov), W[keep], key_idx[keep]

        # Bandpasses (+ chromatic beams), as in BandpowerForeground._bandpass_construction.
        bands = []
        for e in exps:
            b = fg.bands[f"{e}_s0"]
            nu, bp = np.asarray(b["nu"], float), np.asarray(b["bandpass"], float)
            assert nu.size > 1, "delta-function bands not supported"
            if fg.use_beam_profile:
                blT, blP = fg.return_beams(e, nu, 0.0)
            else:
                blT = blP = np.ones((nu.size, 1))
            bands.append(tuple(jnp.asarray(np.asarray(x, dtype=np.float64)) for x in (nu, bp, blT, blP)))

        ell_0, nu_0 = fg.fg_ell_0, fg.fg_nu_0
        norm = lambda c: np.asarray(c, float)[ell] / np.asarray(c, float)[ell_0]
        tc = fg.tSZ_and_CIB._cl._power_spectra
        consts = {p: float(v) for p, v in (like._constant_nuisance or {}).items()}
        return cls(
            exps=exps, ell=jnp.asarray(ell, float), ell_0=float(ell_0), nu_0=float(nu_0),
            W=jnp.asarray(W), key_idx=jnp.asarray(key_idx),
            key_pol=np.array([k[0] for k in keys]), key_a=np.array([k[1] for k in keys]),
            key_b=np.array([k[2] for k in keys]),
            data_vec=jnp.asarray(data_vec), inv_cov=jnp.asarray(inv_cov),
            logp_const=float(like.logp_const), bands=bands,
            t_ksz=jnp.asarray(norm(fg.ksz._cl._cl)), t_tsz=jnp.asarray(norm(tc[0]._cl)),
            t_cib=jnp.asarray(norm(tc[1]._cl)), t_tszxcib=jnp.asarray(norm(tc[2]._cl)),
            lmax_theory=int(ell.max()), constants=consts,
        )

    def _seds(self, f, p, spin):
        """Bandpass-integrated SED per array: shape (n_ell or 1, n_exp).

        mflike's trapz(f * bpb / trapz(bpb)) with bpb = bp dB/dT beam(nu, ell), written
        as two trapezoid-weighted matrix-vector products so no (nu, ell) array is
        built per evaluation.
        """
        out = []
        for e, (nu, bp, blT, blP) in zip(self.exps, self.bands):
            nub = nu + p.get(f"bandint_shift_{e}", 0.0)
            dx = jnp.diff(nub)
            w = 0.5 * (jnp.concatenate([dx, jnp.zeros(1)]) + jnp.concatenate([jnp.zeros(1), dx]))
            h = w * bp * _cmb2bb(nub)
            bl = blT if spin == "T" else blP
            out.append(((h * f(nub)) @ bl) / (h @ bl))
        return jnp.stack(out, axis=-1)

    def foregrounds(self, p):
        """fg[pol] with shape (n_exp, n_exp, n_ell), pol in tt, te, ee."""
        nu_0, ell, ell_0 = self.nu_0, self.ell, self.ell_0
        clp = ell * (ell + 1.0) / (ell_0 * (ell_0 + 1.0))
        cross = lambda s1, s2, cl: jnp.einsum("li,lj,l->ijl", s1, s2, cl)
        ones = self._seds(lambda n: jnp.ones_like(n), p, "T")
        cibp = self._seds(lambda n: _sed_mbb(n, p["beta_p"], p["T_d"], nu_0), p, "T")
        cib = self._seds(lambda n: _sed_mbb(n, p["beta_c"], p["T_d"], nu_0), p, "T")
        tsz = self._seds(lambda n: _sed_tsz(n, nu_0), p, "T")
        rad = {s: self._seds(lambda n: _sed_powerlaw(n, p["beta_s"], nu_0), p, s) for s in "TP"}
        dust = {s: self._seds(lambda n: _sed_mbb(n, p["beta_d"], p["T_effd"], nu_0), p, s) for s in "TP"}
        x_amp = -p["xi"] * jnp.sqrt(p["a_tSZ"] * p["a_c"])
        t_tsz = p["a_tSZ"] * self.t_tsz * (ell / ell_0) ** p["alpha_tSZ"]
        tt = (p["a_kSZ"] * cross(ones, ones, self.t_ksz)
              + p["a_p"] * cross(cibp, cibp, clp ** p["alpha_p"])
              + p["a_s"] * cross(rad["T"], rad["T"], clp ** p["alpha_s"])
              + cross(tsz, tsz, t_tsz) + p["a_c"] * cross(cib, cib, self.t_cib)
              + x_amp * (cross(tsz, cib, self.t_tszxcib) + cross(cib, tsz, self.t_tszxcib))
              + p["a_gtt"] * cross(dust["T"], dust["T"], (ell / 500.0) ** p["alpha_dT"]))
        te = (p["a_pste"] * cross(rad["T"], rad["P"], clp ** p["alpha_s"])
              + p["a_gte"] * cross(dust["T"], dust["P"], (ell / 500.0) ** p["alpha_dE"]))
        ee = (p["a_psee"] * cross(rad["P"], rad["P"], clp ** p["alpha_s"])
              + p["a_gee"] * cross(dust["P"], dust["P"], (ell / 500.0) ** p["alpha_dE"]))
        return tt, te, ee

    def chi_square(self, tt, te, ee, params):
        p = {**self.constants, **params}
        il = self.ell.astype(int)
        cmb = jnp.stack([tt[il], te[il], ee[il]])
        fg = jnp.stack(self.foregrounds(p))                       # (pol, a, b, ell)
        g = 1.0 / p["calG_all"]
        cal_t = jnp.stack([g / (p[f"cal_{e}"] * p.get(f"calT_{e}", 1.0)) for e in self.exps])
        cal_e = jnp.stack([g / (p[f"cal_{e}"] * p[f"calE_{e}"]) for e in self.exps])
        first = np.array(["t", "t", "e"])[self.key_pol]
        second = np.array(["t", "e", "e"])[self.key_pol]
        c1 = jnp.where(jnp.asarray(first == "t"), cal_t[self.key_a], cal_e[self.key_a])
        c2 = jnp.where(jnp.asarray(second == "t"), cal_t[self.key_b], cal_e[self.key_b])
        spectra = (c1 * c2)[:, None] * (cmb[self.key_pol] + fg[self.key_pol, self.key_a, self.key_b])
        ps = jnp.sum(self.W * spectra[self.key_idx], axis=1)
        delta = self.data_vec - ps
        return delta @ self.inv_cov @ delta

    def logp(self, spectra, params):
        tt, te, ee = spectra.require("tt", "te", "ee")
        return -0.5 * self.chi_square(tt, te, ee, params) + self.logp_const

    @property
    def lmax_required(self) -> int:
        return self.lmax_theory
