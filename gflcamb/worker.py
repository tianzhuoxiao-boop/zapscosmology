"""What runs on each MPI rank: one cobaya model of the user's yaml, and the evaluation functions the pool maps.

  eval_logp(x)                 cobaya's exact log posterior (-inf on any failure).
  eval_logp_fastgrad(task)     log p at x (ONE CAMB run) + d log p / d x for the FAST (nuisance) parameters at x's cached CAMB:
                               JAX autodiff of the likelihoods (`fast_partials: jax`) or central FD of log p along each nuisance
                               axis on this worker (`fd`, CAMB stays cached).

Ported from gradfree_laps run_real.py (eval_logp, eval_logp_nuisgrad, eval_logp_nuisgrad_jax), numerics unchanged.  The JAX path
supports the likelihood sets it was validated on: Planck CamSpec NPIPE (full or lite), ACT DR6 (MFLike or CMB-only lite), SPT-3G
via candl, with the Planck low-l A_planck dependence by central FD and cobaya's log-prior gradient by central FD on the prior only.
Settings come from the environment (set by gflcamb.target before the pool starts): GFLCAMB_YAML, GFLCAMB_FAST_PARTIALS,
GFLCAMB_JAXLIKES (path that contains the `jaxlikes` package), JAXLIKES_DATA.
"""
import copy, os, sys
import numpy as np

_MODEL = None                        # this rank's Cosmo


class Cosmo:
    """a cobaya model of a yaml, with its sampled-parameter order, box, ref distribution and slow (CAMB-input) parameters."""
    def __init__(self, yaml_file):
        from . import compat  # noqa: F401  (candl / mflike shims before any model is built)
        from cobaya.yaml import yaml_load_file
        from cobaya.model import get_model
        info = copy.deepcopy(yaml_load_file(yaml_file)); info.pop("sampler", None); info.pop("output", None)
        info["debug"] = False; info["timing"] = False
        self.model = get_model(info)
        sp = self.model.parameterization.sampled_params()
        self.pnames = list(sp.keys()) if hasattr(sp, "keys") else list(sp); self.d = len(self.pnames)
        self._param_arrays()

    def _param_arrays(self):
        """box / proposal / ref for every SAMPLED parameter from cobaya's resolved parameter info (nuisances declared inside
        likelihood blocks included).  Uniform prior -> [min, max]; Gaussian prior -> loc +- 10 scale; ref dict -> loc/scale,
        scalar ref -> that value; no ref -> box midpoint."""
        spi = self.model.parameterization.sampled_params_info()
        lo, hi, prop, rl, rs = [], [], [], [], []
        for n in self.pnames:
            pi = spi[n] or {}; pr = pi.get("prior") or {}
            if "min" in pr and "max" in pr:
                a, b = float(pr["min"]), float(pr["max"])
            elif pr.get("dist") == "norm":
                a = float(pr["loc"]) - 10.0 * float(pr["scale"]); b = float(pr["loc"]) + 10.0 * float(pr["scale"])
            else:
                raise ValueError(f"unsupported prior for {n}: {pr}")
            lo.append(a); hi.append(b); prop.append(float(pi.get("proposal", 0.01 * (b - a))))
            ref = pi.get("ref")
            if isinstance(ref, dict) and "loc" in ref:
                rl.append(float(ref["loc"])); rs.append(float(ref.get("scale", 0.01 * (b - a))))
            elif isinstance(ref, (int, float)):
                rl.append(float(ref)); rs.append(0.01 * (b - a))
            else:
                rl.append(0.5 * (a + b)); rs.append(0.01 * (b - a))
        self.lo, self.hi, self.proposal = np.array(lo), np.array(hi), np.array(prop)
        self.ref_loc, self.ref_scale = np.array(rl), np.array(rs)

    def slow_idx(self):
        """indices of the sampled parameters the Boltzmann code depends on (from cobaya's dependency graph, no evaluation).  Every
        other sampled parameter is a fast nuisance (its likelihood reuses the cached CAMB)."""
        sampled = self.pnames; dep = getattr(self.model.parameterization, "input_dependencies", {}); slow = set()
        for name, comp in self.model.theory.items():
            if not name.startswith("camb"):
                continue
            for p in comp.input_params:
                slow |= ({p} if p in sampled else set(dep.get(p, ())))
        return np.array(sorted(sampled.index(p) for p in slow if p in sampled), int)

    def logpost(self, x):
        try:
            v = float(self.model.logposterior(np.asarray(x, float)).logpost)
            return v if np.isfinite(v) else -np.inf
        except Exception:
            return -np.inf


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = Cosmo(os.environ["GFLCAMB_YAML"])
    return _MODEL


def set_model(m):
    """the master evaluates with its own model when there is no pool (serial runs)."""
    global _MODEL
    _MODEL = m


def eval_logp(x):
    return model().logpost(x)


def eval_logp_fastgrad(task):
    """task = (x, idx, h) -> (log p, g[len(idx)], likelihood evaluations).  NaN partials (never an exception: a raised exception
    would kill this MPI worker and hang the run) when the gradient cannot be computed at a finite-log p point."""
    x, idx, h = task; T = model(); x = np.asarray(x, float)
    lp = T.logpost(x); g = np.full(len(idx), np.nan)
    if not np.isfinite(lp):
        return lp, g, 1
    if os.environ.get("GFLCAMB_FAST_PARTIALS", "jax") == "fd":
        return _fd_partials(T, x, idx, h, lp, g)
    try:
        return _jax_partials(T, x, idx, h, lp, g)
    except Exception as e:
        print(f"[gflcamb worker] JAX partials failed at a finite-log p point, set to NaN: {e!r}", flush=True)
        try: T.model.logposterior(x)          # restore the provider state at x
        except Exception: pass
        return lp, np.full(len(idx), np.nan), 1


def _fd_partials(T, x, idx, h, lp, g):
    """central FD of the TRUE log p along each nuisance axis (one-sided at a prior wall); CAMB stays cached on this worker."""
    n = 1
    for j, (i, hj) in enumerate(zip(idx, h)):
        up, dn = x[i] + hj <= T.hi[i], x[i] - hj >= T.lo[i]
        xp, xm = x.copy(), x.copy()
        if up: xp[i] += hj
        if dn: xm[i] -= hj
        if not (up or dn): continue
        fp = T.logpost(xp) if up else lp; fm = T.logpost(xm) if dn else lp; n += int(up) + int(dn)
        g[j] = (fp - fm) / (xp[i] - xm[i])
    return lp, g, n


_NJ = {}


def _jax_setup(T):
    """freeze this worker's JAX likelihoods from ITS OWN cobaya objects (same data selection; parity CamSpec 2e-6, ACT 1e-12, SPT
    float32-level) and build jitted gradients w.r.t. each block's nuisances at fixed theory spectra."""
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    jl = os.environ.get("GFLCAMB_JAXLIKES", "/pscratch/sd/t/tianx123/jaxpipeline/jaxlikes")
    if jl not in sys.path:
        sys.path.insert(0, jl)
    m = T.model; pn = list(T.pnames); L = m.likelihood
    COS = ["logA", "ns", "theta_MC_100", "ombh2", "omch2", "tau", "mnu", "w", "wa", "omk"]
    is_spt = lambda n: (n == "Kappa" or n.startswith(("EE_", "TE_", "TT_", "Tcal_", "Ecal_", "T2P2_", "beta_pol_"))
                        or (n.startswith("beta_") and n[5:].isdigit()) or n in ("Tcal", "Ecal"))
    SPT = [n for n in pn if is_spt(n)]
    CAL = "A_planck" if "A_planck" in pn else "A_act"   # 2026-11-15: CMB-SPA samples A_planck (A_act = lambda); P-ACT samples A_act (A_planck = lambda)
    from jaxlikes.core import Spectra

    def mk(lik, blk, kind):
        def f(v, base, spec):
            d = dict(base); d.update(dict(zip(blk, v)))
            if "beta_p" in blk and "beta_c" in d: d["beta_c"] = d["beta_p"]          # derived input beta_c = beta_p (yaml lambda)
            if kind == "candl": d["Dl"] = spec; return lik.log_like(d)
            if kind == "cs_lite": return lik.logp(spec, A_planck=d["A_planck"], calTE=d["calTE"], calEE=d["calEE"])
            if kind == "act_lite": return lik.logp(spec, A_act=d[CAL], P_act=d["P_act"])   # A_act = A_planck (yaml lambda)
            if kind == "plik_cut": return lik.logp(spec, A_planck=d[CAL])                  # P-ACT: plik-lite cut, A_planck = A_act
            return lik.logp(spec, d)
        return jax.jit(jax.grad(f))
    blocks = []
    if "planck_NPIPE_highl_CamSpec.TTTEEE" in L:
        from jaxlikes.camspec_npipe_full import CamSpecNPIPEFull
        PL = ["A_planck", "amp_143", "amp_217", "amp_143x217", "n_143", "n_217", "n_143x217", "calTE", "calEE"]
        blocks.append(("cs", PL, mk(CamSpecNPIPEFull.from_original(L["planck_NPIPE_highl_CamSpec.TTTEEE"]), PL, "j")))
    elif "camspec_npipe_lite" in L:
        from jaxlikes.camspec_npipe_lite import CamSpecNPIPELite
        PL = ["A_planck", "calTE", "calEE"]
        cs = CamSpecNPIPELite.load(os.path.join(os.environ.get("JAXLIKES_DATA", "/pscratch/sd/t/tianx123/jaxpipeline/data"),
                                                "camspec_npipe_lite_cache.npz"))
        blocks.append(("cs", PL, mk(cs, PL, "cs_lite")))
    else:
        PL = []
    if "act_dr6_mflike.ACTDR6MFLike" in L:
        from jaxlikes.act_dr6_mflike_jax import ACTDR6MFLikeJAX
        ACT = [n for n in pn if n not in COS + PL + SPT]
        blocks.append(("act", ACT, mk(ACTDR6MFLikeJAX.from_original(L["act_dr6_mflike.ACTDR6MFLike"], m.theory["mflike.BandpowerForeground"]), ACT, "j")))
    elif "act_dr6_cmbonly.ACTDR6CMBonly" in L:
        from jaxlikes.act_cmbonly_jax import ACTDR6CMBOnlyJAX
        blocks.append(("act", [CAL, "P_act"], mk(ACTDR6CMBOnlyJAX.from_original(L["act_dr6_cmbonly.ACTDR6CMBonly"]), [CAL, "P_act"], "act_lite")))
    if "act_dr6_cmbonly.PlanckActCut" in L:
        from jaxlikes.plik_lite_actcut_jax import PlikLiteActCutJAX
        blocks.append(("plik", [CAL], mk(PlikLiteActCutJAX.from_original(L["act_dr6_cmbonly.PlanckActCut"]), [CAL], "plik_cut")))
    spt = L["candl_like"].candl_like if "candl_like" in L else None
    if spt is not None:
        blocks.append(("spt", SPT, mk(spt, SPT, "candl")))
    _NJ.update(pn=pn, blocks=blocks, Spectra=Spectra, jnp=jnp,
               low=[list(m.likelihood).index(k) for k in ("planck_2018_lowl.TT", "planck_2018_lowl.EE_sroll2", "planck_2018_lowl.EE") if k in L], cal=CAL,
               spt_lmin=spt.ell_min if spt is not None else None, spt_lmax=spt.ell_max if spt is not None else None)


def _jax_partials(T, x, idx, h, lp, g):
    if not _NJ: _jax_setup(T)
    m, jnp, pn = T.model, _NJ["jnp"], _NJ["pn"]
    base = {k: float(v) for k, v in m.parameterization.to_input(dict(zip(pn, x))).items()}
    c1 = m.provider.get_Cl(ell_factor=True, units="FIRASmuK2")
    spec = _NJ["Spectra"](tt=jnp.asarray(c1["tt"]), te=jnp.asarray(c1["te"]), ee=jnp.asarray(c1["ee"]))
    dl = None
    if _NJ["spt_lmin"] is not None:
        c2 = m.provider.get_Cl(ell_factor=True, units="muK2"); a_ = np.argwhere(c2["ell"] == _NJ["spt_lmin"])[0][0]; b_ = np.argwhere(c2["ell"] == _NJ["spt_lmax"])[0][0] + 1
        dl = {k.upper(): jnp.asarray(v[a_:b_]) for k, v in c2.items() if k not in ("ell", "pp")}
    grad = {}
    for nm, blk, gf in _NJ["blocks"]:
        gv = np.asarray(gf(jnp.asarray([base[n] for n in blk]), base, dl if nm == "spt" else spec), float)
        for n_, g_ in zip(blk, gv): grad[n_] = grad.get(n_, 0.0) + g_      # summed: A_planck sits in CamSpec AND ACT-lite (A_act)
    # 2026-11-16: likelihoods that provide nuisance_grad(params) (e.g. hsc_real_like, JAX) give their partials directly at the
    # current (cached) theory; anything still missing falls back to the central FD block below.
    for lik in m.likelihood.values():
        if hasattr(lik, "nuisance_grad"):
            for n_, g_ in lik.nuisance_grad(base).items():
                if n_ in pn: grad[n_] = grad.get(n_, 0.0) + float(g_)
    n = 1
    CAL = _NJ["cal"]; i = pn.index(CAL)                                            # Planck low-l: A_planck enters lowl TT and EE (EE sroll2 is
    hA = float(h[list(idx).index(i)]) if i in list(idx) else 1e-4       # tabulated -> step-dependent: use the caller's FD step)
    if _NJ["low"]:                                                      # (P-ACT has no Planck low-l likelihood: skipped)
        xp, xm = x.copy(), x.copy(); xp[i] += hA; xm[i] -= hA
        lpp = m.logposterior(xp).loglikes; lpm = m.logposterior(xm).loglikes; n += 2
        grad[CAL] += sum(float(lpp[k]) - float(lpm[k]) for k in _NJ["low"]) / (2 * hA)
        m.logposterior(x)                                                   # restore the provider state at x (cached theory: cheap)
    # 2026-11-16: nuisances with no JAX block (e.g. hsc_real_like HSC shear nuisances) -> central FD of the summed loglikes at the
    # cached theory (one-sided at a prior wall), so `fast_partials: jax` works for any extra fast likelihood.
    miss = [(ii, hj) for ii, hj in zip(idx, h) if pn[ii] not in grad]
    if miss:
        lo_, hi_ = np.asarray(T.lo, float), np.asarray(T.hi, float)
        sll = lambda xx: float(np.sum(m.logposterior(xx).loglikes))
        f0 = None
        for ii, hj in miss:
            up, dn = x[ii] + hj <= hi_[ii], x[ii] - hj >= lo_[ii]
            xp, xm = x.copy(), x.copy()
            if up: xp[ii] += hj
            if dn: xm[ii] -= hj
            if not (up and dn) and f0 is None: f0 = sll(x)
            fp = sll(xp) if up else f0; fm = sll(xm) if dn else f0; n += int(up) + int(dn)
            grad[pn[ii]] = (fp - fm) / (xp[ii] - xm[ii]) if (up or dn) else 0.0
        m.logposterior(x)                                                   # restore the provider state at x
    for j, (ii, hj) in enumerate(zip(idx, h)):                          # + d log prior / d x_j (prior only)
        up, dn = x[ii] + hj <= T.hi[ii], x[ii] - hj >= T.lo[ii]
        xp, xm = x.copy(), x.copy()
        if up: xp[ii] += hj
        if dn: xm[ii] -= hj
        fp = float(np.sum(m.prior.logps(xp))) if up else float(np.sum(m.prior.logps(x)))
        fm = float(np.sum(m.prior.logps(xm))) if dn else float(np.sum(m.prior.logps(x)))
        g[j] = grad[pn[ii]] + ((fp - fm) / (xp[ii] - xm[ii]) if (up or dn) else 0.0)
    return lp, g, n
