"""The REAL posterior as a target for the strategy: cobaya model + residuals.

Likelihood set = act_desi_sn_w0wa.yaml (37 sampled params): bao.desi_dr2,
sn.desy5, planck_2018_lowl.EE_sroll2, act_dr6_mflike, act_dr6_lenslike.
Residual extraction is ported from `eki_cobaya_bao_sn_act_lens_poolmpi.py`
(same likelihood names), with ONE change:

  lowE EE is a TABULATED per-ell probability, not a Gaussian.  The EKI script
  turns it into r_ell = sqrt(2 (logp_max - logp_ell)) via an INTEGER table
  lookup `idx = (ee/(calib^2 stepEE)).astype(int)`.  That is piecewise constant,
  so its finite-difference Jacobian is zero almost everywhere with jumps at the
  cell edges -- fine for EKI (values only) but poison for Gauss-Newton, which
  needs a Jacobian.  Here the table is INTERPOLATED linearly in the same index
  variable, giving the same likelihood to O(step^2) but a smooth derivative.
  The MH phase always uses cobaya's exact logposterior, so the sampled law is
  unaffected either way; this only sets how well the boot locates the mode.
"""
import copy, os, re, traceback
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from cobaya.yaml import yaml_load_file
from cobaya.model import get_model
import candl_compat  # noqa: F401  (2026-10-28: full SPT-3G candl under jax 0.10)

YAML = os.environ.get("REAL_YAML", "/pscratch/sd/t/tianx123/act_desi_sn_w0wa.yaml")


class RealCosmo:
    def __init__(self, yaml_file=YAML, verbose=True):
        info = copy.deepcopy(yaml_load_file(yaml_file))
        info.pop("sampler", None); info.pop("output", None)
        info["debug"] = False; info["timing"] = False
        self.info = info
        self.model = get_model(info)
        sp = self.model.parameterization.sampled_params()
        self.pnames = list(sp.keys()) if hasattr(sp, "keys") else list(sp)
        self.d = len(self.pnames)
        self._param_arrays()
        self.model.logposterior(self.ref_loc)          # prime CAMB / caches
        # GN residual whiteners exist only for the act_desi_sn_w0wa likelihood
        # set.  Any other yaml: residuals are unavailable, which is fine for
        # the residual-free --boot-method pbfgs (sec. 104).
        try:
            self._whiteners()
        except KeyError as e:
            self.w = None
            if verbose:
                print(f"RealCosmo: no GN residual model for this likelihood set ({e}); "
                      f"use --boot-method pbfgs", flush=True)
        self._gauss_priors(info)
        self.n_bad = 0
        if verbose:
            print(f"RealCosmo: d={self.d}, likelihoods={list(self.model.likelihood)}", flush=True)

    # ---------------------------------------------------------------- setup
    def _param_arrays(self):
        """Bounds / proposal / ref for every SAMPLED parameter, from cobaya's
        RESOLVED parameter info -- so nuisances declared inside likelihood
        blocks are included (sec. 104).  Uniform prior -> its [min, max];
        Gaussian prior -> loc +- 10 scale (an unreachable box, needed only by
        the stencil clipper / rejection draws); ref dict -> loc/scale, scalar
        ref -> that value; missing ref -> box midpoint, as before."""
        spi = self.model.parameterization.sampled_params_info()
        lo, hi, prop, rl, rs = [], [], [], [], []
        for n in self.pnames:
            pi = spi[n] or {}; pr = pi.get("prior") or {}
            if "min" in pr and "max" in pr:
                a, b = float(pr["min"]), float(pr["max"])
            elif pr.get("dist") == "norm":
                a = float(pr["loc"]) - 10.0 * float(pr["scale"]); b = float(pr["loc"]) + 10.0 * float(pr["scale"])
            else:
                raise ValueError(f"RealCosmo: unsupported prior for {n}: {pr}")
            lo.append(a); hi.append(b)
            prop.append(float(pi.get("proposal", 0.01 * (b - a))))
            ref = pi.get("ref")
            if isinstance(ref, dict) and "loc" in ref:
                rl.append(float(ref["loc"])); rs.append(float(ref.get("scale", 0.01 * (b - a))))
            elif isinstance(ref, (int, float)):
                rl.append(float(ref)); rs.append(0.01 * (b - a))
            else:
                rl.append(0.5 * (a + b)); rs.append(0.01 * (b - a))
        self.lo, self.hi, self.proposal = np.array(lo), np.array(hi), np.array(prop)
        self.ref_loc, self.ref_scale = np.array(rl), np.array(rs)

    def _whiteners(self):
        L = self.model.likelihood
        w = {}
        bao = L["bao.desi_dr2"]
        w["bao"] = cholesky(np.asarray(bao.cov), lower=True, check_finite=False)
        sn = L["sn.desy5"]
        ev, V = np.linalg.eigh(0.5 * (sn.invcov + sn.invcov.T))
        w["sn"] = (V * np.sqrt(np.clip(ev, 0, None))) @ V.T
        act = L["act_dr6_mflike.ACTDR6MFLike"]
        w["act"] = cholesky(np.asarray(act.cov), lower=True, check_finite=False)
        lens = L["act_dr6_lenslike.ACTDR6LensLike"]
        lc = lens.data["cov"] if "cov" in lens.data else lens.cov
        w["lens"] = cholesky(np.asarray(lc), lower=True, check_finite=False)
        self.w = w

    def _gauss_priors(self, info):
        """The yaml's external `prior:` block is 14 Gaussian priors on the ACT
        calibration / bandpass / dust nuisances, written as lambdas.  They are
        part of logposterior but NOT of the likelihood chi2, so omitting them
        from r(x) would leave J^T J near-singular in prior-dominated directions
        and the Laplace ellipse far too wide there.  Parsed into residual rows
        (x_i - loc)/scale, one per prior, matched to the sampled parameter by
        the lambda's argument name."""
        rows = []
        pat = re.compile(r"lambda\s+(\w+)\s*:.*?loc\s*=\s*([-\d.eE+]+).*?scale\s*=\s*([-\d.eE+]+)")
        for name, expr in (info.get("prior") or {}).items():
            m = pat.search(str(expr))
            if not m:
                print(f"  [prior] SKIPPED (unparsed): {name} -> {expr}", flush=True)
                continue
            par, loc, scale = m.group(1), float(m.group(2)), float(m.group(3))
            if par not in self.pnames:
                print(f"  [prior] SKIPPED (not sampled): {name} on {par}", flush=True)
                continue
            rows.append((self.pnames.index(par), loc, scale))
        self.prior_rows = rows
        self.n_prior_rows = len(rows)

    def _prior_residual(self, x):
        if not self.prior_rows:
            return np.zeros(0)
        return np.array([(x[i] - loc) / scale for i, loc, scale in self.prior_rows])

    # ------------------------------------------------------------- pieces
    def _lowe_residual(self, theta_dict, smooth=True):
        lowe = self.model.likelihood["planck_2018_lowl.EE_sroll2"]
        ee = lowe.provider.get_Cl(ell_factor=True)["ee"][lowe._lmin: lowe._lmax + 1]
        calib = theta_dict.get("A_planck", 1.0)
        pos = ee / (calib ** 2 * lowe._stepEE)
        cols = np.arange(lowe._lmax - lowe._lmin + 1)
        nrow = lowe.probEE.shape[0]
        if not smooth:
            idx = pos.astype(int)
            if np.any(idx < 0) or np.any(idx >= nrow):
                raise FloatingPointError("lowE index out of range")
            logp_ell = lowe.probEE[idx, cols]
        else:
            pc = np.clip(pos, 0.0, nrow - 1.0000001)
            i0 = np.floor(pc).astype(int); fr = pc - i0
            logp_ell = (1.0 - fr) * lowe.probEE[i0, cols] + fr * lowe.probEE[i0 + 1, cols]
        logp_max = np.max(lowe.probEE[:, cols], axis=0)
        return np.sqrt(np.maximum(0.0, -2.0 * (logp_ell - logp_max)))

    def residual(self, X):
        """r(X) for a batch, log-likelihood ~ -1/2||r||^2.  numpy in/out."""
        X = np.atleast_2d(np.asarray(X, float))
        out = []
        for x in X:
            out.append(self._residual_one(x))
        return np.array(out)

    def _residual_one(self, x):
        if self.w is None:
            raise RuntimeError("no residual model for this likelihood set: use --boot-method pbfgs")
        td = {n: float(v) for n, v in zip(self.pnames, x)}
        full = self.model.parameterization.to_input(td)
        self.model.logposterior(x)
        L = self.model.likelihood
        pieces = []
        bao = L["bao.desi_dr2"]
        th = np.array([bao.theory_fun(z, o) for z, o in
                       zip(bao.data["z"], bao.data["observable"])]).T[0]
        pieces.append(solve_triangular(self.w["bao"], th - bao.data["value"].to_numpy(),
                                       lower=True, check_finite=False))
        sn = L["sn.desy5"]
        da = sn.provider.get_angular_diameter_distance(sn.zcmb)
        pieces.append(self.w["sn"] @ (5 * np.log10((1 + sn.zhel) * (1 + sn.zcmb) * da) - sn.mag))
        act = L["act_dr6_mflike.ACTDR6MFLike"]
        pieces.append(solve_triangular(self.w["act"], act._get_theory(**full) - act.data_vec,
                                       lower=True, check_finite=False))
        lens = L["act_dr6_lenslike.ACTDR6LensLike"]
        pieces.append(self._lens_residual(lens, full))
        pieces.append(self._lowe_residual(td))
        pieces.append(self._prior_residual(x))        # the 14 Gaussian nuisance priors
        r = np.concatenate(pieces)
        if not np.all(np.isfinite(r)):
            raise FloatingPointError("non-finite residual")
        return r

    def _lens_residual(self, lens, full):
        from act_dr6_lenslike import generic_lnlike, pp_to_kk
        cl = lens.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        ell = cl["ell"]
        Alens = lens.provider.get_param("Alens") if lens.varying_cmb_alens else 1.0
        clpp = cl["pp"] / Alens
        cl_kk = lens.get_limber_clkk(**full) if lens.limber else pp_to_kk(clpp, ell)
        _, th = generic_lnlike(lens.data, ell, cl_kk, ell, cl["tt"], cl["ee"], cl["te"],
                               cl["bb"], lens.trim_lmax, return_theory=True,
                               do_norm_corr=not lens.act_cmb_rescale,
                               act_calib=lens.act_calib,
                               no_actlike_cmb_corrections=lens.no_actlike_cmb_corrections)
        return solve_triangular(self.w["lens"], th - lens.data["data_binned_clkk"],
                                lower=True, check_finite=False)

    # ------------------------------------------------------- the true target
    def logpost(self, x):
        """cobaya's EXACT log posterior -- what MH accepts against."""
        try:
            r = self.model.logposterior(np.asarray(x, float))
            v = float(r.logpost)
            return v if np.isfinite(v) else -np.inf
        except Exception:
            self.n_bad += 1
            return -np.inf

    def sample_init(self, n, seed=0, mode="ref"):
        rng = np.random.default_rng(seed)
        if mode == "prior":
            X = self.lo + rng.random((n, self.d)) * (self.hi - self.lo)
        else:
            X = self.ref_loc + self.ref_scale * rng.standard_normal((n, self.d))
        return np.clip(X, self.lo, self.hi)


# ===========================================================================
# Unbounded reparametrisation of the bounded parameters (sec. 91)
# ===========================================================================
class UnboundedCosmo:
    """RealCosmo in a space with NO prior boundary.

    Parameters whose posterior reaches a prior wall are mapped to the whole real
    line, so an MCLMC trajectory can never propose outside the support:

        one-sided x >= lo :  u = log(x - lo)            x = lo + e^u
        two-sided [lo,hi] :  u = logit((x-lo)/(hi-lo))  x = lo + (hi-lo) sigmoid(u)
        untouched         :  u = x

    log p_u(u) = log p_x(x(u)) + log|dx/du|, the Jacobian added analytically on
    the master -- it costs no cobaya call.  Which parameters are transformed is
    decided by how close the posterior gets to its bound, measured from the
    Laplace covariance the boot already produced (`active` below), so nothing
    here needs truth.

    Why this and not a barrier: the boundary is REMOVED rather than penalised,
    so every proposal is valid and the surrogate never has to represent a wall.
    A posterior that piles at x = lo becomes smooth and unimodal in u (an
    exponential p(x) ~ e^{-x/lam} maps to a Gumbel-shaped density with an
    interior mode), which is the shape the surrogate is good at.
    """

    def __init__(self, base, active, verbose=True):
        self.base = base
        self.d = base.d
        self.pnames = base.pnames
        self.proposal = base.proposal.copy()
        self.kind = np.array(["none"] * self.d, dtype=object)
        self.lo, self.hi = base.lo.copy(), base.hi.copy()
        for i in active:
            near_lo = active[i] in ("lo", "both")
            near_hi = active[i] in ("hi", "both")
            self.kind[i] = "logit" if (near_lo and near_hi) else ("log" if near_lo
                                                                 else "neglog")
        self.idx_log = np.where(self.kind == "log")[0]
        self.idx_neg = np.where(self.kind == "neglog")[0]
        self.idx_logit = np.where(self.kind == "logit")[0]
        self.n_bad = 0
        if verbose:
            for i in np.concatenate([self.idx_log, self.idx_neg, self.idx_logit]):
                print(f"  reparametrised {self.pnames[i]:<28} {self.kind[i]}"
                      f"  [{self.lo[i]:g}, {self.hi[i]:g}]", flush=True)

    # ---- maps ----------------------------------------------------------
    def to_u(self, X):
        X = np.atleast_2d(np.asarray(X, float)).copy()
        U = X.copy()
        for i in self.idx_log:
            U[:, i] = np.log(np.maximum(X[:, i] - self.lo[i], 1e-300))
        for i in self.idx_neg:
            U[:, i] = -np.log(np.maximum(self.hi[i] - X[:, i], 1e-300))
        for i in self.idx_logit:
            q = np.clip((X[:, i] - self.lo[i]) / (self.hi[i] - self.lo[i]), 1e-12, 1 - 1e-12)
            U[:, i] = np.log(q / (1 - q))
        return U

    def to_x(self, U):
        U = np.atleast_2d(np.asarray(U, float)).copy()
        X = U.copy()
        for i in self.idx_log:
            X[:, i] = self.lo[i] + np.exp(np.clip(U[:, i], -700, 700))
        for i in self.idx_neg:
            X[:, i] = self.hi[i] - np.exp(np.clip(-U[:, i], -700, 700))
        for i in self.idx_logit:
            X[:, i] = self.lo[i] + (self.hi[i] - self.lo[i]) / (1 + np.exp(-np.clip(U[:, i], -700, 700)))
        return X

    def log_jac(self, U):
        """log|dx/du|, summed over transformed coordinates."""
        U = np.atleast_2d(np.asarray(U, float))
        lj = np.zeros(len(U))
        for i in self.idx_log:
            lj += np.clip(U[:, i], -700, 700)
        for i in self.idx_neg:
            lj += np.clip(-U[:, i], -700, 700)
        for i in self.idx_logit:
            u = np.clip(U[:, i], -700, 700)
            lj += np.log(self.hi[i] - self.lo[i]) - u - 2 * np.log1p(np.exp(-u))
        return lj

    # ---- the target in u-space -----------------------------------------
    def logpost(self, u):
        u = np.asarray(u, float)
        x = self.to_x(u[None])[0]
        if np.any(x <= self.lo) or np.any(x >= self.hi):
            return -np.inf
        lp = self.base.logpost(x)
        if not np.isfinite(lp):
            return -np.inf
        return float(lp + self.log_jac(u[None])[0])

    def _residual_one(self, u):
        """r in u-space.  The Jacobian term is NOT of residual form, so it is
        appended as a single extra row sqrt(2*(C - log|dx/du|)); C makes it
        real over the region the boot explores.  GN only needs a descent
        direction, and the MH test always uses the exact logpost above."""
        x = self.to_x(np.asarray(u, float)[None])[0]
        r = self.base._residual_one(x)
        lj = float(self.log_jac(np.asarray(u, float)[None])[0])
        return np.concatenate([r, [np.sqrt(max(2.0 * (self._jc - lj), 0.0))]])

    _jc = 0.0
