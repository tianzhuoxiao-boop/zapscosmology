"""A cobaya posterior (CAMB + likelihoods) as a host-evaluated target.

`build(yaml)` returns the raw target that zaps.target.Target wraps:

  * under `srun` with more than one MPI rank, rank 0 is the driver and every other rank is a worker that owns one cobaya
    model (one CAMB instance) and serves evaluations until the driver closes the pool;
  * otherwise this process evaluates serially (login-node checks, tests, `python -m zaps.prepare`).

The value is cobaya's exact log posterior.  A worker can also return, from the SAME theory call, the exact partial derivatives
with respect to the "fast" parameters (likelihood nuisances, which are not inputs of the Boltzmann code): JAX autodiff of the
ported likelihoods in zaps/jaxlikes at the cached spectra, central finite differences at the cached theory for any nuisance
without a JAX port, plus the gradient of the prior.

Environment (all optional):
  ZAPS_POOL=0          never open an MPI pool (serial evaluation even under srun)
  ZAPS_NUIS_GRAD=fd    finite-difference nuisance partials everywhere (no JAX likelihoods)
  ZAPS_EAGER_WORKER=1  workers build their cobaya model before the first task instead of on it
  ZAPS_TIMING=1        append (time, rows, wave wall, max worker s, mean worker s) per pool wave to $ZAPS_TIMING_OUT
"""
import copy, os, re, sys, time
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

YAML_ENV = "ZAPS_YAML"             # set by build(); the workers (same command line, same environment) read it
_POOLS = []                           # MPI pools opened here (closed by hard_exit)
GLOBAL_T = None                       # this rank's CobayaModel


def hard_exit(code=0):
    """Leave without Python interpreter teardown (CAMB / JAX / MPI can segfault there after the outputs are saved): close the pool
    on the driver, MPI_Finalize on every rank (Finalize guarantees the close messages are delivered), then os._exit.  A 120 s
    watchdog aborts the step if Finalize itself blocks."""
    import threading
    sys.stdout.flush(); sys.stderr.flush()
    try:
        from mpi4py import MPI
        def _abort():
            print(f"[hard_exit] MPI shutdown did not finish in 120 s -> MPI Abort", flush=True)
            MPI.COMM_WORLD.Abort(code if code else 1)
        wd = threading.Timer(120.0, _abort); wd.daemon = True; wd.start()
        for p in _POOLS:
            if p.is_master():
                p.close()                     # send the close (None) to every worker
        if not MPI.Is_finalized():
            MPI.Finalize()                    # collective shutdown on every rank: the closes are delivered before anyone leaves
        wd.cancel()
    except Exception as e:
        print(f"[hard_exit] MPI shutdown failed: {e!r}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


# ====================================================================== the cobaya model of one rank
class CobayaModel:
    """cobaya model of a yaml + the box / proposal / reference of its sampled parameters (cobaya's sampled-parameter order)."""
    def __init__(self, yaml_file, verbose=True):
        from . import compat  # noqa: F401  (candl / mflike fixes, before any model is built)
        from cobaya.yaml import yaml_load_file
        from cobaya.model import get_model
        info = copy.deepcopy(yaml_load_file(yaml_file))
        info.pop("sampler", None); info.pop("output", None)
        info["debug"] = False; info["timing"] = False
        self.info = info
        self.model = get_model(info)
        sp = self.model.parameterization.sampled_params()
        self.pnames = list(sp.keys()) if hasattr(sp, "keys") else list(sp)
        self.d = len(self.pnames)
        self._param_arrays()
        self.model.logposterior(self.ref_loc)          # prime the theory code / caches
        self.n_bad = 0
        if verbose:
            print(f"CobayaModel: d={self.d}, likelihoods={list(self.model.likelihood)}", flush=True)

    def _param_arrays(self):
        """Bounds / proposal / ref for every SAMPLED parameter, from cobaya's RESOLVED parameter info, so nuisances declared
        inside likelihood blocks are included.  Uniform prior -> its [min, max]; Gaussian prior -> loc +- 10 scale (an
        unreachable box, needed only to clip draws); ref dict -> loc/scale, scalar ref -> that value; missing ref -> box midpoint."""
        spi = self.model.parameterization.sampled_params_info()
        lo, hi, prop, rl, rs = [], [], [], [], []
        for n in self.pnames:
            pi = spi[n] or {}; pr = pi.get("prior") or {}
            if "min" in pr and "max" in pr:
                a, b = float(pr["min"]), float(pr["max"])
            elif pr.get("dist") == "norm":
                a = float(pr["loc"]) - 10.0 * float(pr["scale"]); b = float(pr["loc"]) + 10.0 * float(pr["scale"])
            else:
                raise ValueError(f"CobayaModel: unsupported prior for {n}: {pr} (uniform min/max or dist: norm)")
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

    def logpost(self, x):
        """cobaya's EXACT log posterior -- what MH accepts against."""
        try:
            r = self.model.logposterior(np.asarray(x, float))
            v = float(r.logpost)
            return v if np.isfinite(v) else -np.inf
        except Exception:
            self.n_bad += 1
            return -np.inf

    def slow_idx(self):
        """indices (sampled-parameter order) of the EXPENSIVE parameters = those the Boltzmann code (a theory component named
        camb* or classy*) depends on, from cobaya's own dependency graph.  Every other sampled parameter is a cheap nuisance."""
        m = self.model; sampled = list(self.pnames)
        dep = getattr(m.parameterization, "input_dependencies", {})
        slow = set()
        for name, comp in m.theory.items():
            if not name.startswith(("camb", "classy")):
                continue
            for p in comp.input_params:
                slow |= ({p} if p in sampled else set(dep.get(p, ())))
        return sorted(sampled.index(p) for p in slow if p in sampled)


# ====================================================================== worker functions (run on the rank that owns the model)
def eager_worker_init():
    if os.environ.get("ZAPS_EAGER_WORKER") == "1":
        try:
            _init_worker()
        except Exception as e:
            print(f"[eager worker init] failed, lazy init on the first task instead: {e!r}", flush=True)


def _init_worker():
    global GLOBAL_T
    if GLOBAL_T is None:
        GLOBAL_T = CobayaModel(os.environ[YAML_ENV], verbose=False)
    return GLOBAL_T


def eval_logp(x):
    """Cheaper path when only the value is needed (MH endpoints, harvests)."""
    T = _init_worker()
    try:
        return float(T.logpost(np.asarray(x, float)))
    except Exception:
        return -np.inf


def eval_logp_nuisgrad(task):
    """2026-10-30 (sec. 179) one FD leg of the explorer's cosmology-subspace measurement: log p at x (one CAMB call for x's cosmology),
    then central FD partials of the TRUE log p along each nuisance axis idx[j] with step h[j], on THIS worker so CAMB stays cached
    (nuisances are not CAMB inputs).  Near a prior wall the stencil becomes one-sided (in-box side + x).  Returns (lp, g[len(idx)], n_evals)."""
    x, idx, h = task; T = _init_worker(); x = np.asarray(x, float)
    lp = float(T.logpost(x)); g = np.full(len(idx), np.nan); n = 1
    if not np.isfinite(lp):
        return lp, g, n
    lo, hi = np.asarray(T.lo, float), np.asarray(T.hi, float)
    for j, (i, hj) in enumerate(zip(idx, h)):
        up, dn = x[i] + hj <= hi[i], x[i] - hj >= lo[i]
        xp, xm = x.copy(), x.copy()
        if up: xp[i] += hj
        if dn: xm[i] -= hj
        if not (up or dn): continue
        fp = float(T.logpost(xp)) if up else lp; fm = float(T.logpost(xm)) if dn else lp; n += int(up) + int(dn)
        g[j] = (fp - fm) / (xp[i] - xm[i])
    return lp, g, n


_NJ = {}
def _nuis_jax_setup(T):
    """sec. 182: freeze this worker's JAX likelihoods from ITS OWN cobaya objects (same data selection, verified parity: CamSpec 2e-6,
    ACT 1e-12, SPT float32-level) and build jitted gradients w.r.t. each block's nuisances at fixed theory spectra."""
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    m = T.model; pn = list(T.pnames); L = m.likelihood
    COS = ["logA", "ns", "theta_MC_100", "ombh2", "omch2", "tau", "mnu", "w", "wa", "omk"]
    is_spt = lambda n: (n == "Kappa" or n.startswith(("EE_", "TE_", "TT_", "Tcal_", "Ecal_", "T2P2_", "beta_pol_")) or (n.startswith("beta_") and n[5:].isdigit()) or n in ("Tcal", "Ecal"))
    SPT = [n for n in pn if is_spt(n)]
    CAL = "A_planck" if "A_planck" in pn else "A_act"   # 2026-11-15: CMB-SPA samples A_planck (A_act = lambda); P-ACT samples A_act (A_planck = lambda)
    from .jaxlikes.core import Spectra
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
    # 2026-11-02: blocks follow the likelihoods actually in the yaml -- full CamSpec / ACT MFLike (sec. 182) or the LITE versions
    # (camspec_npipe_lite, act_dr6_cmbonly) from jaxlikes; a parameter in several blocks (A_planck: CamSpec + ACT's A_act) is summed.
    blocks = []
    if "planck_NPIPE_highl_CamSpec.TTTEEE" in L:
        from .jaxlikes.camspec_npipe_full import CamSpecNPIPEFull
        PL = ["A_planck", "amp_143", "amp_217", "amp_143x217", "n_143", "n_217", "n_143x217", "calTE", "calEE"]
        blocks.append(("cs", PL, mk(CamSpecNPIPEFull.from_original(L["planck_NPIPE_highl_CamSpec.TTTEEE"]), PL, "j")))
    elif "camspec_npipe_lite" in L:
        from .jaxlikes.camspec_npipe_lite import CamSpecNPIPELite
        PL = ["A_planck", "calTE", "calEE"]
        cs = CamSpecNPIPELite.from_original(L["camspec_npipe_lite"])
        blocks.append(("cs", PL, mk(cs, PL, "cs_lite")))
    else:
        PL = []
    if "act_dr6_mflike.ACTDR6MFLike" in L:
        from .jaxlikes.act_dr6_mflike_jax import ACTDR6MFLikeJAX
        ACT = [n for n in pn if n not in COS + PL + SPT]
        blocks.append(("act", ACT, mk(ACTDR6MFLikeJAX.from_original(L["act_dr6_mflike.ACTDR6MFLike"], m.theory["mflike.BandpowerForeground"]), ACT, "j")))
    elif "act_dr6_cmbonly.ACTDR6CMBonly" in L:
        from .jaxlikes.act_cmbonly_jax import ACTDR6CMBOnlyJAX
        blocks.append(("act", [CAL, "P_act"], mk(ACTDR6CMBOnlyJAX.from_original(L["act_dr6_cmbonly.ACTDR6CMBonly"]), [CAL, "P_act"], "act_lite")))
    if "act_dr6_cmbonly.PlanckActCut" in L:
        from .jaxlikes.plik_lite_actcut_jax import PlikLiteActCutJAX
        blocks.append(("plik", [CAL], mk(PlikLiteActCutJAX.from_original(L["act_dr6_cmbonly.PlanckActCut"]), [CAL], "plik_cut")))
    spt = L["candl_like"].candl_like if "candl_like" in L else None
    if spt is not None:
        blocks.append(("spt", SPT, mk(spt, SPT, "candl")))
    _NJ.update(pn=pn, blocks=blocks,
               Spectra=Spectra, jnp=jnp, low=[list(m.likelihood).index(k) for k in ("planck_2018_lowl.TT", "planck_2018_lowl.EE_sroll2", "planck_2018_lowl.EE") if k in L], cal=CAL,
               spt_lmin=spt.ell_min if spt is not None else None, spt_lmax=spt.ell_max if spt is not None else None)


def eval_logp_nuisgrad_jax(task):
    """sec. 182: same contract as eval_logp_nuisgrad, the nuisance partials by AUTODIFF of the JAX likelihoods at the leg's cached CAMB
    spectra (CamSpec, ACT MFLike, SPT candl) + the A_planck dependence of the two Planck low-l likelihoods (central FD, 2 evaluations) + the
    gradient of cobaya's log prior (central FD on the prior only, no likelihood calls).  Returns (lp, g[len(idx)], n_likelihood_evals)."""
    x, idx, h = task; T = _init_worker(); x = np.asarray(x, float)
    lp = float(T.logpost(x)); g = np.full(len(idx), np.nan)
    if not np.isfinite(lp):
        return lp, g, 1
    try:                                  # 2026-10-31: an exception here would kill this MPI worker and hang the whole run; the
        return _nuisgrad_jax_body(T, x, idx, h, lp, g)   # explorer drops legs with non-finite gradients, so return NaN instead
    except Exception as e:
        print(f"[nuis_jax] worker exception at a finite-lp point, gradient set to NaN: {e!r}", flush=True)
        try: T.model.logposterior(x)      # restore the provider state at x
        except Exception: pass
        return lp, np.full(len(idx), np.nan), 1


def _nuisgrad_jax_body(T, x, idx, h, lp, g):
    if not _NJ: _nuis_jax_setup(T)
    m, jnp, pn = T.model, _NJ["jnp"], _NJ["pn"]
    base = {k: float(v) for k, v in m.parameterization.to_input(dict(zip(pn, x))).items()}
    spec = None
    if any(nm != "spt" for nm, _, _ in _NJ["blocks"]):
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
    n = 1; lo, hi = np.asarray(T.lo, float), np.asarray(T.hi, float)
    CAL = _NJ["cal"]
    if _NJ["low"] and CAL in pn:                                        # Planck low-l: A_planck enters lowl TT and EE (EE sroll2 is tabulated ->
        i = pn.index(CAL)                                               # step-dependent: use the explorer's FD step for consistency)
        hA = float(h[list(idx).index(i)]) if i in list(idx) else 1e-4
        xp, xm = x.copy(), x.copy(); xp[i] += hA; xm[i] -= hA
        lpp = m.logposterior(xp).loglikes; lpm = m.logposterior(xm).loglikes; n += 2
        grad[CAL] = grad.get(CAL, 0.0) + sum(float(lpp[k]) - float(lpm[k]) for k in _NJ["low"]) / (2 * hA)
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
        up, dn = x[ii] + hj <= hi[ii], x[ii] - hj >= lo[ii]
        xp, xm = x.copy(), x.copy()
        if up: xp[ii] += hj
        if dn: xm[ii] -= hj
        fp = float(np.sum(m.prior.logps(xp))) if up else float(np.sum(m.prior.logps(x)))
        fm = float(np.sum(m.prior.logps(xm))) if dn else float(np.sum(m.prior.logps(x)))
        g[j] = grad[pn[ii]] + ((fp - fm) / (xp[ii] - xm[ii]) if (up or dn) else 0.0)
    return lp, g, n


_PROF = {}
def eval_profile(task):
    """2026-12-06 nuisance PROFILE on this worker: one CAMB call at x's cosmology, then maximise the true log p over the fast
    (nuisance) parameters idx at the cached spectra.  Value = cobaya's log posterior (cached theory), gradient = the JAX partials
    of eval_logp_nuisgrad_jax.  Solver: projected Newton with a cached metric -- the fast-fast curvature A = -d2 log p / dv2 is
    measured ONCE per worker (forward differences of the exact gradient, len(idx) cached evaluations) because at fixed spectra the
    nuisance problem is close to quadratic and its curvature hardly depends on the cosmology; each step is the exact box-constrained
    maximiser of the quadratic model (zaps.optim.tr_solve_box, active set), with backtracking and a BFGS correction of the metric
    inside the solve.  Stop: predicted gain of the constrained step < tol nats (asked well below the CAMB noise).  The metric is
    re-measured when a solve needs more than `refresh` steps (a stale metric shows up as slow convergence).
    (First version, same day: L-BFGS-B with per-axis scaling -- 328 evaluations without converging on the 81 correlated nuisances.)
    Returns (lp_opt, v_opt[len(idx)], n_cached_evals, lp_start, converged, seconds)."""
    from .optim import tr_solve_box
    x, idx, sc, h, tol, maxit = task; T = _init_worker(); x = np.asarray(x, float); idx = list(idx); sc = np.asarray(sc, float); nF = len(idx)
    t0 = time.time(); v = x[idx].copy(); lp0 = float(T.logpost(x))
    if not np.isfinite(lp0) or not nF:
        return lp0, v, 1, lp0, False, time.time() - t0
    lo, hi = np.asarray(T.lo, float)[idx], np.asarray(T.hi, float)[idx]; w = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
    lo, hi = lo + 1e-9 * w, hi - 1e-9 * w; v = np.clip(v, lo, hi); n = [1]
    def fg(vv, need_g=True):
        xx = x.copy(); xx[idx] = vv; n[0] += 1
        try:
            lp = float(T.logpost(xx))
            if not np.isfinite(lp): return -np.inf, None
            if not need_g: return lp, None
            lp, g, _ = _nuisgrad_jax_body(T, xx, idx, h, lp, np.full(nF, np.nan))
        except Exception as e:
            print(f"[profile] worker exception in the inner solve: {e!r}", flush=True); return -np.inf, None
        return (lp, np.asarray(g, float) * sc) if np.all(np.isfinite(g)) else (-np.inf, None)      # gradient in scaled units u = v / sc
    def metric(vv, g):
        """A = -d(grad)/du by one-sided differences of the exact gradient (step 0.05 scaled units, toward the box interior)."""
        A = np.zeros((nF, nF))
        for k in range(nF):
            e = 0.05 * sc[k]; e = e if vv[k] + e <= hi[k] else -e; v2 = vv.copy(); v2[k] += e
            _, g2 = fg(v2)
            if g2 is None: A[k, k] = 1.0; continue
            A[:, k] = -(g2 - g) / (e / sc[k])
        A = 0.5 * (A + A.T); wA, V = np.linalg.eigh(A); wA = np.maximum(np.abs(wA), 1e-8 * np.abs(wA).max())   # PD model (|eig|)
        return (V * wA) @ V.T
    lp, g = fg(v)
    if g is None:
        return lp0, x[idx].copy(), n[0], lp0, False, time.time() - t0
    A = _PROF.get("A")
    if A is None or A.shape[0] != nF:
        A = metric(v, g); _PROF["A"] = A; _PROF["n_metric"] = _PROF.get("n_metric", 0) + 1
    conv, it, fresh = False, 0, False
    while it < int(maxit):
        it += 1
        free = ~(((v <= lo) & (g < 0)) | ((v >= hi) & (g > 0)))
        u, _ = tr_solve_box(g, A, np.inf, free, (lo - v) / sc, (hi - v) / sc); pred = float(g @ u - 0.5 * u @ A @ u)
        if pred < tol:
            conv = True; break
        t = 1.0; ok = False
        for _ in range(8):
            v2 = np.clip(v + t * sc * u, lo, hi); lp2, g2 = fg(v2)
            if g2 is not None and lp2 - lp >= 0.1 * (t * float(g @ u) - 0.5 * t * t * float(u @ A @ u)):
                ok = True; break
            t *= 0.5
        if not ok:
            if fresh: break                                   # a freshly measured metric and no acceptable step: stop (not converged)
            A = metric(v, g); _PROF["A"] = A; _PROF["n_metric"] = _PROF.get("n_metric", 0) + 1; fresh = True; continue
        s_ = (v2 - v) / sc; y = -(g2 - g); sy = float(s_ @ y)
        if sy > 1e-12 * float(np.linalg.norm(s_) * np.linalg.norm(y)):   # BFGS correction of the metric (kept for this solve only)
            As = A @ s_; A = A - np.outer(As, As) / float(s_ @ As) + np.outer(y, y) / sy
        v, lp, g = v2, lp2, g2
        if it == int(task[5]) // 2 and not fresh:             # slow convergence: the cached metric is stale -> measure it here
            A = metric(v, g); _PROF["A"] = A; _PROF["n_metric"] = _PROF.get("n_metric", 0) + 1; fresh = True
    T.logpost(np.concatenate([x[:0], x]) if False else x)     # restore the provider state at x
    return lp, v, n[0], lp0, conv, time.time() - t0


def eval_nuisfit(task):
    """2026-12-06 one-time nuisance fit of a START point: one CAMB call at x's cosmology, then maximise the true log p over the fast
    (nuisance) parameters idx at the cached spectra (value = cobaya log posterior at the cached theory, gradient = the JAX partials
    of eval_logp_nuisgrad_jax; L-BFGS-B in per-axis scaled units, prior box as bounds).  The version run on CAMB in job 62785929:
    +1490 nats from the cobaya reference nuisances at the LCDM cosmology in 328 evaluations (221 s, one worker).
    Returns (lp_opt, v_opt[len(idx)], n_cached_evals, lp_start, converged, seconds)."""
    from scipy.optimize import minimize
    x, idx, sc, h, gtol, maxit = task; T = _init_worker(); x = np.asarray(x, float); idx = list(idx); sc = np.asarray(sc, float)
    t0 = time.time(); v0 = x[idx].copy(); lp0 = float(T.logpost(x))
    if not np.isfinite(lp0) or not idx:
        return lp0, v0, 1, lp0, False, time.time() - t0
    lo, hi = np.asarray(T.lo, float)[idx], np.asarray(T.hi, float)[idx]; w = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
    lo, hi = lo + 1e-9 * w, hi - 1e-9 * w
    best = [lp0, v0.copy()]; n = [1]
    def fg(u):
        xx = x.copy(); xx[idx] = np.clip(v0 + sc * u, lo, hi); n[0] += 1
        try:
            lp = float(T.logpost(xx))
            if not np.isfinite(lp):
                return 1e30, np.zeros(len(idx))
            lp, g, _ = _nuisgrad_jax_body(T, xx, idx, h, lp, np.full(len(idx), np.nan))
        except Exception as e:
            print(f"[nuisfit] worker exception: {e!r}", flush=True)
            return 1e30, np.zeros(len(idx))
        if not np.all(np.isfinite(g)):
            return 1e30, np.zeros(len(idx))
        if lp > best[0]: best[0], best[1] = lp, xx[idx].copy()
        return -lp, -np.asarray(g, float) * sc
    conv = False
    try:
        r = minimize(fg, np.zeros(len(idx)), jac=True, method="L-BFGS-B", bounds=list(zip((lo - v0) / sc, (hi - v0) / sc)),
                     options=dict(maxiter=int(maxit), maxfun=int(maxit), gtol=float(gtol), ftol=0.0, maxcor=30))
        conv = bool(r.success) and r.nit < int(maxit)
    except Exception as e:
        print(f"[nuisfit] failed: {e!r}", flush=True)
    return best[0], best[1], n[0], lp0, conv, time.time() - t0


def eval_logp_timed(x):
    """2026-10-28 (ZAPS_TIMING=1): eval_logp + this worker's compute seconds, for pool idle / sync accounting."""
    t = time.time(); v = eval_logp(x); return v, time.time() - t


# ====================================================================== the target
def _gauss_prior_sd(R):
    """per sampled parameter, the sd of its GAUSSIAN prior (1D 'norm' priors of the model, and external priors of the form
    'lambda p: stats.norm.logpdf(p, loc=.., scale=..)'); NaN where the prior is flat."""
    sd = np.full(len(R.pnames), np.nan)
    pr = R.model.prior
    for i, n_ in enumerate(R.pnames):
        pdf = pr.pdf[pr.params.index(n_)] if hasattr(pr, "params") else None
        if pdf is not None and getattr(getattr(pdf, "dist", None), "name", "") == "norm":
            sd[i] = float(pdf.std())
    for k, v in (R.model.info().get("prior") or {}).items():
        m = re.search(r"lambda\s+(\w+)\s*:\s*stats\.norm\.logpdf\(\s*\w+\s*,\s*loc\s*=\s*([-\d.eE+]+)\s*,\s*scale\s*=\s*([-\d.eE+]+)", str(v))
        if m and m.group(1) in R.pnames:
            sd[R.pnames.index(m.group(1))] = float(m.group(3))
    return sd


def cache_files(yaml):
    """(<stem>.params.npz, <stem>.slow_idx.txt) next to the yaml: the parameter box and the slow (Boltzmann) indices."""
    stem = os.path.splitext(os.path.abspath(yaml))[0]
    return stem + ".params.npz", stem + ".slow_idx.txt"


def _yaml_sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def caches_fresh(cache, sfile, yaml):
    """True if the caches written by zaps.prepare belong to this yaml.  2026-12-13: by content (the yaml's sha256, stored in
    the .npz by prepare) when present, so a git checkout or copy that only touches the yaml's date no longer fails a pooled
    run at launch; caches written before the hash was stored fall back to the old date check."""
    if not (os.path.exists(cache) and os.path.exists(sfile)):
        return False
    try:
        z = np.load(cache, allow_pickle=False)
        if "yaml_sha256" in z.files:
            return str(z["yaml_sha256"]) == _yaml_sha(yaml) and os.path.getmtime(sfile) >= os.path.getmtime(cache)
    except Exception:
        return False
    return min(os.path.getmtime(cache), os.path.getmtime(sfile)) >= os.path.getmtime(yaml)


def write_caches(R, yaml):
    cache, sfile = cache_files(yaml)
    np.savez(cache, lo=R.lo, hi=R.hi, proposal=R.proposal, ref_loc=R.ref_loc, ref_scale=R.ref_scale, pnames=np.array(R.pnames),
             prior_sd=_gauss_prior_sd(R), yaml_sha256=np.array(_yaml_sha(yaml)))
    open(sfile, "w").write(",".join(map(str, R.slow_idx())) + "\n")
    return cache, sfile


class _CobayaBox:
    """parameter box / names / proposal / ref of a cobaya yaml, from the small cache (no cobaya model on the driver)"""
    def __init__(self, cache, name):
        z = np.load(cache, allow_pickle=False)
        self.lo, self.hi, self.proposal = z["lo"], z["hi"], z["proposal"]
        self.ref_loc, self.ref_scale, self.pnames = z["ref_loc"], z["ref_scale"], [str(s) for s in z["pnames"]]
        self.prior_sd = z["prior_sd"] if "prior_sd" in z.files else np.full(len(self.pnames), np.nan)
        self.d, self.name = len(self.pnames), name

    def sample_init(self, n, seed=0, mode="ref"):
        rng = np.random.default_rng(seed)
        if mode == "prior":
            X = self.lo + rng.random((n, self.d)) * (self.hi - self.lo)
        else:
            X = self.ref_loc + self.ref_scale * rng.standard_normal((n, self.d))
        return np.clip(X, self.lo, self.hi)


def _nuisgrad_fn():
    return eval_logp_nuisgrad_jax if os.environ.get("ZAPS_NUIS_GRAD", "jax") == "jax" else eval_logp_nuisgrad


def build(yaml, verbose=True):
    """the raw target of a cobaya yaml.  Attributes: d, lo, hi, pnames, proposal, ref_loc, ref_scale, prior_draws(n, seed),
    lp_np(X) (batched exact log posterior, -inf outside the box), lp_nuisgrad / lp_profile / lp_nuisfit (fast-parameter partials,
    profile and start fit on the worker's cached theory), pooled = True."""
    global GLOBAL_T
    yaml = os.path.abspath(yaml); cache, sfile = cache_files(yaml); name = os.path.splitext(os.path.basename(yaml))[0]
    os.environ[YAML_ENV] = yaml
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1 and os.environ.get("ZAPS_POOL", "1") == "1":
        from pocomc import MPIPool
        pool = MPIPool(use_dill=True)
        if pool.is_worker():                              # workers never return: they serve evaluations until the driver closes
            eager_worker_init(); pool.wait(); hard_exit(0)
        import atexit
        atexit.register(pool.close); _POOLS.append(pool)
        if not caches_fresh(cache, sfile, yaml):
            raise RuntimeError(f"{cache} / {sfile} missing or not built from this yaml: run `python -m zaps.prepare {yaml}` once "
                               f"(serial, outside srun) before a pooled run")
        T = _CobayaBox(cache, name); T.pool = pool
        def lp_nuisgrad(X, idx, h):                      # per row: log p + fast partials at the cached theory (one worker per row)
            res = pool.map(_nuisgrad_fn(), [(x, list(idx), list(h)) for x in X])
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
        T.lp_profile = lambda X, idx, sc, h, gtol, maxit: pool.map(eval_profile, [(x, list(idx), list(sc), list(h), gtol, maxit) for x in X])
        T.lp_nuisfit = lambda X, idx, sc, h, gtol, maxit: pool.map(eval_nuisfit, [(x, list(idx), list(sc), list(h), gtol, maxit) for x in X])
        def lp_rows(X):
            if os.environ.get("ZAPS_TIMING") != "1":
                return pool.map(eval_logp, [x for x in X])
            t = time.time(); res = pool.map(eval_logp_timed, [x for x in X]); w = time.time() - t
            dt = np.array([r[1] for r in res])
            with open(os.environ.get("ZAPS_TIMING_OUT", "pool_timing.txt"), "a") as f_:
                f_.write(f"{time.time():.3f} {len(X)} {w:.3f} {dt.max():.3f} {dt.mean():.3f}\n")
            return [r[0] for r in res]
    else:
        R = CobayaModel(yaml, verbose=verbose); GLOBAL_T = R
        write_caches(R, yaml)
        T = _CobayaBox(cache, name); T.model = R
        lp_rows = lambda X: [R.logpost(x) for x in X]
        def lp_nuisgrad(X, idx, h):                      # serial path (same contract as the pooled one)
            res = [_nuisgrad_fn()((x, list(idx), list(h))) for x in X]
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
        T.lp_profile = lambda X, idx, sc, h, gtol, maxit: [eval_profile((x, list(idx), list(sc), list(h), gtol, maxit)) for x in X]
        T.lp_nuisfit = lambda X, idx, sc, h, gtol, maxit: [eval_nuisfit((x, list(idx), list(sc), list(h), gtol, maxit)) for x in X]
    T.lp_nuisgrad = lp_nuisgrad
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    def lp_np(X):
        X = np.asarray(X, float); sh = X.shape[:-1]; Xf = X.reshape(-1, T.d)
        ok = np.all(np.isfinite(Xf), 1) & np.all((Xf >= T.lo) & (Xf <= T.hi), 1)
        y = np.full(len(Xf), -np.inf)
        if ok.any():
            v = np.asarray(lp_rows(Xf[ok]), float); y[ok] = np.where(np.isfinite(v), v, -np.inf)
        return y.reshape(sh)
    T.pooled, T.lp_np = True, lp_np
    if verbose:
        print(f"[zaps] {T.name}: d={T.d}", flush=True)
    return T
