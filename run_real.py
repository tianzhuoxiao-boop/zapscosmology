"""THE STRATEGY ON THE REAL COBAYA POSTERIOR (act_desi_sn_w0wa.yaml, d = 37).

Same strategy as STRATEGY_PSEUDOCODE.md, but every TRUE evaluation is a real
cobaya `logposterior` call (~16 s) dispatched through an MPI pool, and the
surrogate machinery stays in jax on the master.  This is also the first run in
which ENDPOINT-ONLY accounting is IMPLEMENTED rather than argued (sec. 75): the
MCLMC trajectory integrates on the surrogate, and the true posterior is touched
only at the trajectory endpoints, where the Metropolis test uses it.

True calls occur at exactly five places, all batched through the pool:
    GN Jacobian (1+d per iteration) | Laplace ensemble (J) | training draws
    | phase-1 harvest (J per block) | MH endpoints (J per transition)
Residuals are free: r(x) costs 0.08 s on top of a 16 s logposterior call because
it reuses the cached theory, so one call yields both.

MPI follows pocotest_mn_mpi_fixed.py: MPIPool(use_dill=True) created BEFORE any
cobaya model, workers go straight to pool.wait().

    srun -n 256 python run_real.py --transitions 30 --out out/real
"""
import argparse, json, os, sys, time
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

def _rridge(C, c):
    """2026-11-04: scale-invariant ridge C + c diag(C) (replaces + c I: an absolute ridge is unit-dependent -- cs_hsc_y3 raw A_s
    var ~2e-19 + 1e-6 I made its mass-matrix sd ~2e6 posterior widths -> energy error 7e6/dim, eps 1e-15, frozen chains)."""
    import numpy as _np
    C = _np.asarray(C); dg = _np.abs(_np.diag(C)); dg = _np.where(dg > 0, dg, max(dg.max(), 1e-300))
    return C + c * _np.diag(dg)

GLOBAL_T = None                      # per-rank RealCosmo


def eager_worker_init():
    """GFL_EAGER_WORKER=1 (2026-10-31, opt-in until checked under MPI): build this worker's cobaya model right after the pool
    exists, before pool.wait(), so it overlaps the master's own setup instead of delaying the first wave (full_fix1
    production: 89 s for its first two 9 s waves).  Same code and process as the lazy first-task init; any failure falls
    back to it."""
    if os.environ.get("GFL_EAGER_WORKER") == "1" and os.environ.get("GFL_TARGET", "cobaya") == "cobaya":
        try:
            _init_worker()
        except Exception as e:
            print(f"[eager worker init] failed, lazy init on the first task instead: {e!r}", flush=True)


def _init_worker():
    """The worker's copy of the target.  GFL_TARGET selects it: the default
    "cobaya" path is the real posterior, anything else is a cheap benchmark
    target from german_target.py (same black-box interface, no gradient)."""
    global GLOBAL_T
    if GLOBAL_T is None:
        name = os.environ.get("GFL_TARGET", "cobaya")
        if name == "cobaya":
            import real_target as RT
            GLOBAL_T = RT.RealCosmo(verbose=False)
        else:
            import german_target as GT
            GLOBAL_T = GT.build(name, verbose=False,
                                proposal_scale=float(os.environ.get("GFL_PROPOSAL", "1.0")))
    return GLOBAL_T


def eval_point(x):
    """One true evaluation -> (logp, residual).  Runs on a worker."""
    T = _init_worker()
    x = np.asarray(x, float)
    try:
        lp = T.logpost(x)
        if not np.isfinite(lp):
            return (-np.inf, None)
        return (lp, T._residual_one(x))
    except Exception:
        return (-np.inf, None)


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
    sys.path.insert(0, os.environ.get("GFLCAMB_JAXLIKES", "/pscratch/sd/t/tianx123/jaxpipeline/jaxlikes"))
    m = T.model; pn = list(T.pnames); L = m.likelihood
    COS = ["logA", "ns", "theta_MC_100", "ombh2", "omch2", "tau", "mnu", "w", "wa", "omk"]
    is_spt = lambda n: (n == "Kappa" or n.startswith(("EE_", "TE_", "TT_", "Tcal_", "Ecal_", "T2P2_", "beta_pol_")) or (n.startswith("beta_") and n[5:].isdigit()) or n in ("Tcal", "Ecal"))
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
    # 2026-11-02: blocks follow the likelihoods actually in the yaml -- full CamSpec / ACT MFLike (sec. 182) or the LITE versions
    # (camspec_npipe_lite, act_dr6_cmbonly) from jaxlikes; a parameter in several blocks (A_planck: CamSpec + ACT's A_act) is summed.
    blocks = []
    if "planck_NPIPE_highl_CamSpec.TTTEEE" in L:
        from jaxlikes.camspec_npipe_full import CamSpecNPIPEFull
        PL = ["A_planck", "amp_143", "amp_217", "amp_143x217", "n_143", "n_217", "n_143x217", "calTE", "calEE"]
        blocks.append(("cs", PL, mk(CamSpecNPIPEFull.from_original(L["planck_NPIPE_highl_CamSpec.TTTEEE"]), PL, "j")))
    elif "camspec_npipe_lite" in L:
        from jaxlikes.camspec_npipe_lite import CamSpecNPIPELite
        PL = ["A_planck", "calTE", "calEE"]
        cs = CamSpecNPIPELite.load(os.path.join(os.environ.get("JAXLIKES_DATA", "/pscratch/sd/t/tianx123/jaxpipeline/data"), "camspec_npipe_lite_cache.npz"))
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
    CAL = _NJ["cal"]; i = pn.index(CAL)                                            # Planck low-l: A_planck enters lowl TT and EE (EE sroll2 is
    hA = float(h[list(idx).index(i)]) if i in list(idx) else 1e-4       # tabulated -> step-dependent: use the explorer's FD step for consistency)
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
        up, dn = x[ii] + hj <= hi[ii], x[ii] - hj >= lo[ii]
        xp, xm = x.copy(), x.copy()
        if up: xp[ii] += hj
        if dn: xm[ii] -= hj
        fp = float(np.sum(m.prior.logps(xp))) if up else float(np.sum(m.prior.logps(x)))
        fm = float(np.sum(m.prior.logps(xm))) if dn else float(np.sum(m.prior.logps(x)))
        g[j] = grad[pn[ii]] + ((fp - fm) / (xp[ii] - xm[ii]) if (up or dn) else 0.0)
    return lp, g, n


def eval_logp_timed(x):
    """2026-10-28 (GFL_TIMING=1): eval_logp + this worker's compute seconds, for pool idle / sync accounting."""
    t = time.time(); v = eval_logp(x); return v, time.time() - t


def eval_logp_mem(x):
    """2026-10-28 layout benchmark: eval_logp_timed + this worker's peak RSS (kB), host name, host MemAvailable (kB)."""
    import resource, socket
    v, dt = eval_logp_timed(x)
    ma = next((int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")), -1)
    from mpi4py import MPI
    return v, dt, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, socket.gethostname(), ma, MPI.COMM_WORLD.Get_rank()


POOL_T = []                           # (tag, n, wall, max worker s, mean worker s) per pool wave


def _map_master_eval(pool, fn, X):
    """2026-10-28 execution only (GFL_MASTER_EVAL=1): a wave of exactly (workers + 1) points is ONE round -- the first `workers`
    points go to the workers (pocomc MPIPool protocol: send (fn, x) tagged with the task id, collect by tag), the last one is
    evaluated on the master while they run.  Same points, same function, results in input order."""
    comm, wk = pool.comm, sorted(pool.workers)
    for tid, (w_, x) in enumerate(zip(wk, X[:-1])):
        comm.send((fn, x), dest=w_, tag=tid)
    out = [None] * len(X); out[-1] = fn(X[-1])
    from mpi4py import MPI
    for _ in range(len(wk)):
        st_ = MPI.Status(); r_ = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=st_); out[st_.tag] = r_
    return out


def _pmap(pool, fn, X):
    if os.environ.get("GFL_MASTER_EVAL") == "1" and hasattr(pool, "comm") and len(X) == pool.size + 1:
        return _map_master_eval(pool, fn, X)
    return list(pool.map(fn, X))


def timed_map(pool, X, tag="misc"):
    """pool.map of eval_logp; with GFL_TIMING=1 also records the wave's wall vs worker compute (no extra calls)."""
    if os.environ.get("GFL_TIMING") != "1":
        return _pmap(pool, eval_logp, X)
    t = time.time(); res = _pmap(pool, eval_logp_timed, X); w = time.time() - t
    dt = np.array([r[1] for r in res]); POOL_T.append((tag, len(X), w, float(dt.max()) if len(dt) else 0.0, float(dt.mean()) if len(dt) else 0.0))
    return [r[0] for r in res]


def box_inset(lo, hi, frac=1e-6):
    """Clip target for FD stencils: a hair INSIDE the prior box.  A stencil leg clipped exactly onto
    a bound can be unevaluable (mnu = 0.0 exactly returns -inf; cobaya accepts mnu ~ 1e-6)."""
    w = frac * (hi - lo)
    return lo + w, hi - w


def hess_center(x, h, lo, hi):
    """Centre for a symmetric FD-Hessian stencil (legs reach +-h per coordinate): x moved inward just
    enough that every leg stays strictly inside the box.  Near a wall the Hessian is then evaluated
    <= ~h away, instead of from legs clipped onto the wall (mixed spacings / -inf at mnu = 0)."""
    m = 1.01 * h
    room = (hi - lo) > 2 * m
    return np.where(room, np.clip(x, lo + m, hi - m), x)


def hess_points(xc, h):
    """1 + 2d + d(d-1) stencil points around xc, in the order hess_from_values expects."""
    d = len(xc); E = np.diag(h); ij = [(i, j) for i in range(d) for j in range(i + 1, d)]
    return np.array([xc] + [xc + E[i] for i in range(d)] + [xc - E[i] for i in range(d)]
                    + [xc + E[i] + E[j] for i, j in ij] + [xc - E[i] - E[j] for i, j in ij])


def hess_from_values(F, h):
    """FD Hessian of the function whose values on hess_points(xc, h) are F."""
    d = len(h); ij = [(i, j) for i in range(d) for j in range(i + 1, d)]; m_ = len(ij)
    f0, fp, fm = F[0], F[1:1 + d], F[1 + d:1 + 2 * d]
    fpp, fmm = F[1 + 2 * d:1 + 2 * d + m_], F[1 + 2 * d + m_:]
    H = np.zeros((d, d))
    for i in range(d):
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h[i] ** 2
    for k, (i, j) in enumerate(ij):
        H[i, j] = H[j, i] = (fpp[k] + fmm[k] - fp[i] - fm[i] - fp[j] - fm[j] + 2 * f0) / (2 * h[i] * h[j])
    return H


def kkt_free(x, g, h, lo, hi):
    """Coordinates NOT pinned by a wall: a coordinate within h of a bound whose descent direction
    (-g, g = grad of -logp) points into that bound is active and excluded from the Newton decrement
    (a boundary mode has a legitimately non-zero gradient there)."""
    return ~(((x - lo) < h) & (g > 0) | ((hi - x) < h) & (g < 0))


def newton_decrement(g, H_pd, free):
    gF = g[free]
    return 0.5 * float(gF @ np.linalg.solve(H_pd[np.ix_(free, free)], gF)) if free.any() else 0.0


class SerialPool:
    """Drop-in for pocomc.MPIPool when one true call costs microseconds rather
    than 16 s.  MPI would spend more on dispatch than on the target.  `size` is
    reported as the number of pinned cores so the CENTRAL-difference branch in
    jacobian() still fires (the choice is about wave width, not about MPI)."""

    def __init__(self, size=0):
        self.size = size

    def is_master(self):
        return True

    def map(self, fn, xs):
        return [fn(x) for x in xs]

    def wait(self):
        pass

    def close(self):
        pass


class Counter:
    def __init__(self): self.n = 0; self.by = {}
    def add(self, k, n): self.n += n; self.by[k] = self.by.get(k, 0) + n


def reflect_integrator(logdensity, xm, Lc, lo, hi):
    """2026-10-29 (sec. 162): isokinetic velocity-Verlet step (ESH momentum update, as blackjax's [0.5, 1, 0.5] isokinetic integrator and
    the explorer's sparsefd_mclmc.esh) with an EXACT SPECULAR BILLIARD drift inside the finite prior bounds (first hit, reflect, continue;
    the explorer's --reflect reflects only the endpoint, once per wall in order: not reversible in corners / deep crossings -- validated
    runs_camb/reflect_validate.py).
    Coordinates z: x = xm + Lc z, so bound i is the plane a.z >= c with a = +-Lc[i], c = +-(b_i - xm_i).  Reflection is an involution
    preserving |u| and volume, so the step stays reversible; endpoint MH with the accumulated kinetic change is unchanged.
    Single-chain function (state, step) -> (state, kinetic change); vmap it.  Unlike clipping (sec. 91) no mass is pumped onto a wall."""
    import jax, jax.numpy as jnp
    from blackjax.mcmc.integrators import IntegratorState
    lo, hi, Lc, xm = (np.asarray(a, float) for a in (lo, hi, Lc, xm))
    fl, fh = np.isfinite(lo), np.isfinite(hi)
    A = jnp.asarray(np.concatenate([Lc[fl], -Lc[fh]])); c = jnp.asarray(np.concatenate([(lo - xm)[fl], -(hi - xm)[fh]]))
    n2 = jnp.sum(A * A, 1); K = int(A.shape[0]); MAXB = 32
    vg = jax.value_and_grad(logdensity)
    def esh(u, g, step):
        d = u.shape[-1]; gn = jnp.linalg.norm(g) + 1e-300; e = g / gn; ue = jnp.dot(u, e)
        delta = step * gn / (d - 1); zeta = jnp.exp(-delta)
        un = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u; un = un / jnp.linalg.norm(un)
        return un, (delta - jnp.log(2.0) + jnp.log(1 + ue + (1 - ue) * zeta ** 2)) * (d - 1)
    def billiard(z, u, tau):
        """exact specular drift of length tau (|u| = 1): move to the FIRST wall hit, reflect u there, continue; at most MAXB
        bounces (a chain that would need more is frozen at its last hit with the remaining time dropped -> its endpoint is still in
        the box; MH then sees a shorter but still deterministic, time-reversal-symmetric path)."""
        def body(_, carry):
            z, u, rem = carry
            au = A @ u; gap = A @ z - c                    # gap >= 0 inside; a wall is approached when a.u < 0
            t = jnp.where(au < -1e-300, gap / jnp.maximum(-au, 1e-300), jnp.inf); k = jnp.argmin(t); tk = t[k]
            hit = tk < rem
            dt = jnp.where(hit, tk, rem); z = z + dt * u
            u = jnp.where(hit, u - 2 * jnp.dot(u, A[k]) * A[k] / n2[k], u)
            return z, u, rem - dt
        if K == 0: return z + tau * u, u
        z, u, _ = jax.lax.fori_loop(0, MAXB, body, (z, u, tau))
        return z, u
    def step(state, step_size):
        u, dk1 = esh(state.momentum, state.logdensity_grad, 0.5 * step_size)
        z, u = billiard(state.position, u, step_size)
        lp, g = vg(z)
        u, dk2 = esh(u, g, 0.5 * step_size)
        return IntegratorState(z, u, lp, g), dk1 + dk2
    return step


class _FrozenQuad:
    """2026-10-29 (sec. 168) the cold quadratic of runs_camb/cold_fit_all.py: f(x) = ym + ys [1, s, s_i s_j (i<=j)] . beta,
    s = (Li (x - m) - mu) / sig.  value(zz) maps production z -> x with the module-level metric _FQ_METRIC (set by main)."""
    def __init__(self, path):
        import pickle, jax.numpy as jnp
        P = path if isinstance(path, dict) else pickle.load(open(path, "rb")); d_ = len(P["m"]); iu_ = np.triu_indices(d_)
        B = np.zeros((d_, d_)); B[iu_] = np.asarray(P["beta"])[1 + d_:]
        self.c = dict(m=jnp.asarray(P["m"]), Li=jnp.asarray(P["Li"]), mu=jnp.asarray(P["mu"]), sig=jnp.asarray(P["sig"]),
                      b0=float(P["beta"][0]), b1=jnp.asarray(np.asarray(P["beta"])[1:1 + d_]), B=jnp.asarray(B), ym=float(P["ym"]), ys=float(P["ys"]))
        self.net = None                                # sec. 172: optional residual MLP (silu) on the same standardized s, in ys units
        if P.get("net") is not None:
            import jax; self.net = jax.tree_util.tree_map(jnp.asarray, P["net"])
    def value(self, zz):
        import jax.numpy as jnp
        c = self.c; xm_, Lc_ = _FQ_METRIC
        s_ = (c["Li"] @ (xm_ + Lc_ @ zz - c["m"]) - c["mu"]) / c["sig"]
        q_ = c["b0"] + s_ @ c["b1"] + s_ @ c["B"] @ s_
        if self.net is not None:
            import models; q_ = q_ + models._mlp_apply(self.net, s_, models._ACT["silu"])
        return c["ym"] + c["ys"] * q_
_FQ_METRIC = [None, None]


def shrunk_cov(Z, lam=-1.0):
    """Sample covariance of Z shrunk toward mu*I.  lam < 0 => Ledoit-Wolf.

    With N_eff ~ 341 and d = 37 the raw sample covariance is under-determined
    (needs N >> d^2/2 = 684) and individual directions are off by -52%/+57%,
    so shrinkage is MANDATORY here, not a refinement (sec. 97a)."""
    n, p = Z.shape
    X = Z - Z.mean(0)
    S = X.T @ X / n
    mu = float(np.trace(S) / p)
    if lam < 0.0:
        d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
        b2 = min(sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / (n ** 2 * p), d2)
        lam = float(b2 / d2) if d2 > 0 else 0.0
    return (1.0 - lam) * S + lam * mu * np.eye(p), lam, mu


def make_eps_controller(mode, say, tag, acc_target=0.7):
    """Step-size controller: wide bisection on log eps to target acc 0.7.

    Expand by 3x per call until the target is BRACKETED, then bisect in log
    eps.  The bracket and eps PERSIST across calls and across surrogate refits
    (warm start) -- nothing is reset.  The previous controller,
    eps *= clip(exp(0.3*(acc-0.7)), 0.8, 1.25), capped growth at 25% per call
    and reached only 0.29 in 40 transitions from 0.5/sqrt(d)=0.082, ~10x
    smaller than the surrogate force supports (job 58388795).

    sec. 92c: a bisection bracket only ever TIGHTENS, so once [eps_lo, eps_hi]
    collapses the controller is frozen at its midpoint and cannot follow an
    optimum that DRIFTS.  mode="rm" hands off to Robbins-Monro once the bracket
    is localised to ~10%; it has no bracket to collapse and tracks a drift.

    One controller per phase: phase 1 (1 integrator step per proposal) and
    phase 2 (10 steps) tolerate very different eps, so they must not share
    a bracket.
    """
    eps_lo, eps_hi = [-np.inf], [np.inf]        # log-eps bracket, mutable
    rm_on, rm_t = [False], [0]

    def update_eps(eps, acc, target=acc_target):
        if not np.isfinite(acc):
            return eps
        le = float(np.log(eps))
        if not rm_on[0]:
            if acc > target:
                eps_lo[0] = max(eps_lo[0], le)  # acceptance high -> eps can grow
            else:
                eps_hi[0] = min(eps_hi[0], le)  # acceptance low  -> eps too big
            both = np.isfinite(eps_lo[0]) and np.isfinite(eps_hi[0])
            if (mode == "rm" and both
                    and (eps_hi[0] - eps_lo[0]) < 0.10):    # localised to ~10%
                rm_on[0] = True
                say(f"  [{tag}] eps: bracket localised to {np.exp(eps_lo[0]):.4g}.."
                    f"{np.exp(eps_hi[0]):.4g}; handing off to Robbins-Monro")
            elif both:
                le_new = 0.5 * (eps_lo[0] + eps_hi[0])      # bisect
                return float(np.clip(np.exp(le_new), 1e-6, 1e3))
            elif np.isfinite(eps_lo[0]):
                return float(np.clip(np.exp(le + np.log(3.0)), 1e-6, 1e3))
            else:
                return float(np.clip(np.exp(le - np.log(3.0)), 1e-6, 1e3))
        # Robbins-Monro on log-eps.  gain decays as t^-0.6: fast enough to track
        # a drift, slow enough that the binomial noise on acc (se ~0.03 at 256
        # chains) averages out instead of driving eps.
        rm_t[0] += 1
        gamma = 1.5 / (5.0 + rm_t[0]) ** 0.6
        return float(np.clip(np.exp(le + gamma * (acc - target)), 1e-6, 1e3))

    def reset():
        """Reopen the bracket and clear the RM handoff (PSEUDOCODE.md:226).

        The metric update redefines the coordinates, so the old bracket encodes
        a step size for a whitening that no longer exists and must be discarded.
        """
        eps_lo[0], eps_hi[0] = -np.inf, np.inf
        rm_on[0] = False; rm_t[0] = 0

    update_eps.reset = reset
    return update_eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default="/pscratch/sd/t/tianx123/act_desi_sn_w0wa.yaml")
    ap.add_argument("--target", default="cobaya")   # cobaya | german |
    # german_sparse | funnel:<d>:<sigma_v>  (validated by german_target.build)
    ap.add_argument("--pool", default="mpi", choices=["mpi", "serial"])
    ap.add_argument("--serial-width", type=int, default=4096)  # reported pool.size
    ap.add_argument("--proposal-scale", type=float, default=1.0)  # benchmark targets only
    # sec. G3: a Gauss-Newton Laplace ellipse can come out WIDER than the prior
    # in directions where J^T J is near-singular (hierarchical scale parameters:
    # sd 61 against a proposal of 1).  Every ensemble draw then lands in the
    # tail, the surrogate is trained on garbage and phase 1 diverges.  This caps
    # each MARGINAL sd at cap * proposal, keeping the correlations.  0 = off.
    ap.add_argument("--laplace-cap", type=float, default=0.0)
    # sec. G4: the controller tunes eps to an ACCEPTANCE target, which says
    # nothing about the trajectory LENGTH L = eps * steps_per_sample.  On a
    # target where the surrogate is good, eps grows until L is many oscillation
    # periods and where a proposal lands is then a lottery: measured lag-1
    # autocorrelation +0.41 at L~57 against -0.26 at L~17, a 9x swing in ESS
    # per draw for the SAME number of true calls (one per chain per transition,
    # whatever the step count).  --steps-jitter draws the step count uniformly
    # from [1, 2*steps_per_sample-1] per transition, which is the standard cure
    # for the resonance and costs nothing.
    ap.add_argument("--steps-jitter", type=int, default=0)
    # sec. 122: production acceptance target of the eps controller (phase 2 and the T=1 rung).  The endpoint MH
    # acceptance is set by the surrogate's VALUE error between the endpoints, so at 0.7 eps shrinks to keep L ~ 2.4
    # whitened sd whatever --steps-per-sample is (tau ~60 transitions on sgauss d75).
    ap.add_argument("--acc-target", type=float, default=0.7)
    # sec. 122: ESJD step-size controller for the T=1 production loop (replaces the acceptance target).  Each
    # transition half the chains integrate at eps*e^h and half at eps*e^-h; log eps moves along
    # log(ESJD+/ESJD-) (whitened accepted squared jump).  A fixed acceptance target is wrong both ways: sgauss75
    # wants independence-like proposals at acc ~.17 (3x the ESS/tx of acc .7), logreg30 loses 2.5x at acc .2.
    # 0 = off (acceptance controller).
    ap.add_argument("--eps-esjd", type=float, default=0.0)
    # 2026-10-25: trajectory-LENGTH ESJD controller (T=1 production loop).  Surrogate steps cost no likelihood calls -- each transition pays
    # one true call at the endpoint whatever its length -- so the step count is a free lever (pocorosen s2: 40 steps tau 20.5 -> 9.1,
    # funnel20: tau 32 -> 65).  A second, independent half/half split of the chains integrates n*e^h / n*e^-h steps and log n moves along
    # log(ESJD+/ESJD-) exactly like --eps-esjd: maximises the whitened squared jump per TRUE call.  0 = off (fixed --steps-per-sample).
    ap.add_argument("--steps-esjd", type=float, default=0.0)
    # sec. 123: production acquisition where the surrogate fails.  funnel20 from EXACT draws: every chain at v > 1.7
    # never accepts (move fraction 0, corr(v, move) -.93) -- the surrogate is wrong in the mouth, so it is a dead zone.
    # --stuck-fd m: at each refit, chains with no acceptance in the last m transitions pay --stuck-k central
    # directional FDs (z-space step --stuck-h) at their state -> derivative rows.  At most --stuck-max chains per refit.
    # --rej-rows 1: keep the (already paid) true values at REJECTED proposals as value rows (free).
    ap.add_argument("--stuck-fd", type=int, default=0)
    ap.add_argument("--stuck-k", type=int, default=4)
    ap.add_argument("--stuck-h", type=float, default=1e-3)
    ap.add_argument("--stuck-max", type=int, default=32)
    ap.add_argument("--rej-rows", type=int, default=0)
    # sec. 126: truth-free production stop.  Every 10 tx from tx 20: Geyer tau (chain-averaged autocovariance, pooled-mean
    # centred) per coordinate on [B, t]; stop when n_chains (t - B) / tau_max >= --ess-target and keep only [B, t];
    # B = max(10, 3 tau_max) from the previous check.  Needs --keep-from 0.  Offline (ess_stop_sim.py): 20-150 tx instead
    # of 300 at ESS 1000 with accuracy consistent with the claim.  0 = off (fixed --transitions).
    ap.add_argument("--ess-target", type=float, default=0.0)
    # 2026-10-30 (DR1 tail diagnosis): window10 guard multiplier -- stop only when the kept window >= this x tau_max (re-estimated at
    # every check).  10 = previous rule (default); 50 = emcee-style self-consistency (test arm A: Geyer on short windows under-reads tau).
    ap.add_argument("--ess-window-mult", type=float, default=10.0)
    ap.add_argument("--ess-lb-window", type=float, default=0.0, help="2026-11-05: --ess-rule lb also needs the kept window >= this x tau_max "
                    "(re-estimated each check; 50 = emcee/Sokal self-consistency).  funnel20: lb alone stopped at 35-47 tx (5 tau) while the start "
                    "ensemble was still relaxing (vr .79-.97); 0 = off (old rule)")
    ap.add_argument("--ess-rule", choices=["window10", "lb"], default="window10", help="2026-10-28 (sec. 155): window10 = point ESS >= target AND window >= 10 tau_max (single-chain Geyer guard); lb = the 2.5%% chain-bootstrap quantile of ESS (256 chains resampled, the run's own tau estimator) >= target AND no excess between-chain dispersion of the chain means (chi2_{m-1} vs the per-coordinate tau, Bonferroni over d, 5%%)")
    # 2026-10-24: soft cap.  Past --transitions the ESS stop keeps running while its own prediction of the length it needs,
    # B + max(10 tau, ess_target tau / chains), fits in tx_extend x --transitions AND tau is resolved (window >= 5 tau; a
    # non-mixing chain has tau growing with the window and stops, flagged).  1 = old hard cap.
    ap.add_argument("--tx-extend", type=float, default=1.0)
    # sec. 133: truth-free COVERAGE flag on the hand-off fit production already makes (no extra fit): free HMC draws of
    # p_sur, true log p paid at n = 512 (2048 if undecided); tail = P_p(log p_sur < q01) by self-normalised IS (null .01);
    # PASS iff upper95 < .02 (coverage shown), FAIL iff z > 3, else UNPROVEN.  Report only (no tempering).  0 = off.
    ap.add_argument("--coverage-test", type=int, default=0)
    # Keep the ensemble from this transition instead of transitions//2.  The
    # default throws away half the run; -2 log p is flat from tx 0 on a target
    # that starts equilibrated, and only the step-size adaptation window has to
    # be discarded.  <0 = the old transitions//2 rule.
    ap.add_argument("--keep-from", type=int, default=-1)
    # sec. 112: TEMPERED EXPLORATION RUNGS before phase 2, "T:ntx,T:ntx,..." (e.g. "3:30,1.5:30").
    # Each rung is ordinary endpoint-MH phase 2 on p^(1/T): surrogate force / T, MH on the
    # true logp / T.  Tempering widens thin ridges by sqrt(T), so chains travel the real
    # curved ridge into the arms; every endpoint is a true call harvested (untempered logp)
    # as training data.  Phase 2 (T = 1, the protocol of record) then starts from the
    # cooled ensemble; only its draws are kept.  Empty = off.
    ap.add_argument("--temper-ladder", default="")
    # sec. 113: BRANCHING after RLS (port of branching.py / sec. 107): curved continuation
    # of the longest relevant rays by local probes, so discovery can follow a CURVED ridge
    # that straight rays exit.  Budget in true calls (0 = off); relevant probes -> training;
    # --branch-init-frac of the phase-2 chains start at relevant branch points.
    # sec. 114: ADAPTIVE tempering (replaces a hand-picked --temper-ladder).  Start at
    # T0 = --temper-T0 (default: the discovery cut D, i.e. the tempered target whose typical
    # set is the region discovery mapped, E[D] ~ T); then SMC-style: choose the next beta so
    # the importance weights p^(beta' - beta) on the current ensemble (true logp, already
    # paid) keep ESS/N = --temper-ess; resample by them; --temper-ntx transitions at beta';
    # until beta = 1.  The T = 1 phase gets --transitions minus the tempering transitions.
    ap.add_argument("--temper-adaptive", type=int, default=0)
    ap.add_argument("--temper-T0", type=float, default=0.0)
    # choose T0 from the ensemble itself: smallest T in {T0, 2 T0, 4 T0, ...} whose weights p^(1/T)
    # on the (roughly uniform, farthest-point) ensemble keep ESS/N >= --temper-ess; resample once
    ap.add_argument("--temper-T0-auto", type=int, default=0)
    # T0 by pilots: coldest T in 1, 2, 4, ... where a --t0-pilot-ntx adjusted-MCLMC pilot reaches
    # acc >= 0.6 with trajectory eps*steps >= 1 whitened sd; then burn-in at T0 until initial-energy
    # and spatial quartile groups are indistinguishable (ANOVA F, Bonferroni 1%), cap --t0-burn-max
    ap.add_argument("--t0-pilot", type=int, default=0)
    ap.add_argument("--t0-pilot-ntx", type=int, default=10)
    ap.add_argument("--t0-skip-rung1", type=int, default=0,
                    help="1: when the pilot picks T0=1 its transitions are the burn-in; skip the first (T=1) rung")
    ap.add_argument("--t0-burn-max", type=int, default=200)
    ap.add_argument("--temper-ess", type=float, default=0.5)
    ap.add_argument("--temper-ntx", type=int, default=10)
    # sec. 115 (pocoMC's mutation rule): if > 0, each rung runs transitions until the mean
    # per-coordinate correlation between rung-start and current (whitened) positions across
    # the ensemble drops below this (pocoMC default 0.75), capped at --temper-maxtx.  The
    # FIRST rung doubles T until it decorrelates within the cap (hot enough to mix).
    ap.add_argument("--temper-corr", type=float, default=0.0)
    ap.add_argument("--temper-maxtx", type=int, default=50)
    ap.add_argument("--temper-Tmax", type=float, default=64.0)
    # sec. 122: DECORRELATING T=1 PHASE.  If --t1-cycles K > 0 the T=1 phase is K segments of
    # --t1-seg transitions (draws collected), separated by heat/cool excursions
    # beta 1 -> 1/--t1-heat -> 1 chosen by the same ESS rule (resampling with real weights,
    # --temper-ntx transitions per rung).  Valid SMC; the excursions are not collected.
    ap.add_argument("--t1-cycles", type=int, default=0)
    ap.add_argument("--t1-seg", type=int, default=30)
    ap.add_argument("--t1-heat", type=float, default=2.0)
    # DIAGNOSTIC ONLY (sec. 117): add N EXACT posterior draws (target.exact_draws) to the
    # trim-exempt training set -- "perfect coverage".  Truth-derived; never part of the method.
    ap.add_argument("--oracle-train", type=int, default=0)
    # sparse-FD MCLMC exploration cloud as training rows (npz: X, calls).  Its log p values were
    # already paid during exploration; those calls are charged here as "explore".
    ap.add_argument("--train-npz", default="")
    # stop before tempering if the hand-off surrogate's held-out force (benchmark targets) is poor
    ap.add_argument("--handoff-min-cos", type=float, default=0.0)
    # 1: the big --train-npz hand-off fit starts COLD instead of warm from the 320-row first fit
    # (offline 2026-10-07: the warm start costs ~0.05 median force cosine on every cloud tested)
    ap.add_argument("--handoff-cold", type=int, default=0)
    # sec. 119: FLOW-LATENT RAYS.  Rounds of: sample the CURRENT SURROGATE (zero true calls) ->
    # fit pocoMC's own flow (pocomc.flow.Flow 'nsf6', pocoMC's default train config) in the
    # whitened z -> straight rays in the flow LATENT space (curved in z) -> true log p on a
    # radial grid per ray -> latent polar quadrature (flow Jacobian included) -> fill radii
    # from it, TRUE evaluations, band-filtered -> added to the training set IN z -> refit.
    # The flow only chooses WHERE to evaluate; nothing is trained on latent coordinates or on
    # flow/surrogate samples.  --flow-rays rays and --flow-fill fill points per round.
    ap.add_argument("--flow-rounds", type=int, default=0)
    ap.add_argument("--flow-rays", type=int, default=128)
    ap.add_argument("--flow-fill", type=int, default=4096)
    ap.add_argument("--rls-branch", type=int, default=0)
    ap.add_argument("--branch-seeds", type=int, default=8)
    ap.add_argument("--branch-probes", type=int, default=24)
    ap.add_argument("--branch-init-frac", type=float, default=0.25)
    ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--train", type=int, default=1024)
    ap.add_argument("--gn-iter", type=int, default=40)
    ap.add_argument("--gn-h", type=float, default=0.1)
    ap.add_argument("--gn-central", type=int, default=1)
    ap.add_argument("--T1", type=int, default=60)
    ap.add_argument("--blocks1", type=int, default=2)
    ap.add_argument("--transitions", type=int, default=30)
    ap.add_argument("--steps-per-sample", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="ref", choices=["ref", "prior"])
    ap.add_argument("--out", default="out/real")
    ap.add_argument("--refit-every", type=int, default=6)
    ap.add_argument("--refit-geometric", type=int, default=0, help="2026-11-05: 1 = refit only at tx refit_every * 2^k (diminishing adaptation: the "
                    "surrogate is refit on the chain's own recent window, so a never-ending refit makes the kernel history-dependent; funnel20 "
                    "production stayed 5-8%% narrow in x for 900 tx while the exact-force oracle from the same start was right)")
    ap.add_argument("--unbounded", type=int, default=1)
    ap.add_argument("--wall-sigma", type=float, default=3.0)
    ap.add_argument("--unbounded-kinds", default="logit", choices=["logit", "all"])
    # sec. 92e: Robbins-Monro handoff is OFF by default so that arms stay
    # comparable to 58403885; enable only to test the controller itself.
    ap.add_argument("--eps-controller", default="bisect", choices=["bisect", "rm"])
    ap.add_argument("--retire-laplace", type=int, default=1)
    # sec. 96b: width 256 beats 128 at every depth and every eps on acc@eps
    # (the metric of sec. 95); sec. 81 had ranked these on force cosine.
    # sec. 97: ONE-TIME history-based metric refinement.  The GN/Laplace
    # whitening is NEVER redefined continuously -- this fires once, then freezes.
    ap.add_argument("--metric-update", type=int, default=0)
    ap.add_argument("--metric-after", type=int, default=6)   # transition index
    ap.add_argument("--metric-window", type=int, default=4)  # tx of history used
    ap.add_argument("--metric-shrink", type=float, default=-1.0)  # <0 = Ledoit-Wolf
    # sec. 99: restore LAPS's ORIGINAL phase 1 -- step size adapted at EVERY
    # step (PSEUDOCODE.md sec. 3.1), not pinned at 0.5/sqrt(d) as in arms 1-9.
    # --p1-true-every N evaluates the TRUE density every N steps so the
    # energy-error criterion is computed from the real posterior.  sec. 79b:
    # EEVPD on the SURROGATE's energy is self-consistent and blind to surrogate
    # error, which is why unadjusted phase 1 could destroy the ensemble.
    # Phase 1 stays UNADJUSTED -- no MH -- exactly as in LAPS.
    ap.add_argument("--p1-true-every", type=int, default=0)   # 0 = per-block only
    ap.add_argument("--p1-steps", type=int, default=1)        # integrator steps/iter
    ap.add_argument("--p1-eps", default="fixed", choices=["fixed", "eevpd"])
    ap.add_argument("--eevpd-source", default="true", choices=["true", "surrogate"])
    ap.add_argument("--eevpd-C", type=float, default=0.1)
    # store positions at EVERY phase-1 step and EVERY phase-2 transition, so
    # bias can be measured throughout instead of only over the kept window.
    ap.add_argument("--store-all", type=int, default=0)
    # Split the boot into its own srun step (see run_real11.sbatch): the FD
    # stencil is 2d wide, so it wants FEW ranks with MANY threads, while phases
    # 1-2 want 256 ranks with 2 threads each.
    ap.add_argument("--boot-out", default="")   # run boot only, write npz, exit
    ap.add_argument("--boot-in",  default="")   # load boot npz, skip GN
    # sec. 99: RESIDUAL-IGNORANT boot.  "pbfgs" = full FD Hessian at x0 as a
    # preconditioner, BFGS on -logp with central-difference gradients, then a
    # fresh FD Hessian at the mode for the Laplace covariance.  Uses ONLY logp.
    # Synthetic d=37, waves (=ceil(pts/256), ~17 s each), 3 seeds:
    #   preconditioner  none 112 | proposal 47 | diagonal 90 | FULL 29
    #   pbfgs 29 waves / ~4,100 calls   vs   GN 14 waves / ~300 calls
    # Same mode (exact) and the SAME covariance (k=1.61) -- GN is just cheaper.
    # Use pbfgs when the likelihood is not a sum of squares.
    ap.add_argument("--boot-method", default="gn", choices=["gn", "pbfgs", "pnewton"])
    # sec. 104d: PARALLEL damped Newton boot (residual-free, like pbfgs): each
    # iteration = ONE batch for the full FD Hessian + gradient (1+2d+d(d-1) pts)
    # and ONE batch of --pnewton-ncand log-spaced step lengths along the
    # PD-repaired Newton direction.  Same adaptive FD step and PD repair as
    # --pbfgs-adapt; stops when the Newton decrement <= --pnewton-tol, and
    # the Hessian at that point IS the mode Hessian.  ~2 waves per iteration
    # instead of BFGS's one sequential 2d+1-point wave per gradient.
    ap.add_argument("--pnewton-iter", type=int, default=30)
    ap.add_argument("--pnewton-ncand", type=int, default=16)
    # stop when the Newton decrement <= this (nats).  Tighter than the 1-nat
    # pbfgs restart test: 1 nat can mean > 1 sd of MAP offset; one more
    # iteration (2 waves) typically takes 0.1 -> 1e-3.
    ap.add_argument("--pnewton-tol", type=float, default=0.05)
    # PD repair for pnewton (sec. 105): "abs" = |eigenvalue| floored at 1e-8 x max
    # (saddle-free Newton; a legitimately ill-conditioned PD Hessian is left
    # untouched), "clip" = the 104b rule, floor at --pbfgs-pd-floor x max, which
    # clipped 31 of 50 REAL eigenvalues of a condition-1e8 Gaussian.
    ap.add_argument("--pnewton-pd", default="abs", choices=["abs", "clip"])
    ap.add_argument("--pbfgs-h", type=float, default=-1.0)   # <0 = use --gn-h
    # sec. 104b: ROBUST pbfgs (opt-in).  (1) FD step from the local curvature:
    # preconditioner Hessian at x0 with h = proposal, then h_i = c/sqrt|H_ii|
    # (clipped to [old step, 5% of the prior range]) and the Hessian recomputed;
    # the same h is used for BFGS gradients and the mode Hessian.  (2) non-PD
    # mode Hessian repaired by eigenvalue clipping (in h-scaled coordinates) at
    # --pbfgs-pd-floor x the largest eigenvalue, instead of the diag(proposal^2)
    # fallback.  (3) BFGS restarted from its best point with a fresh
    # preconditioner if it reports non-convergence, up to --pbfgs-restarts.
    ap.add_argument("--pbfgs-adapt", type=int, default=0)
    ap.add_argument("--pbfgs-hc", type=float, default=0.3)
    ap.add_argument("--pbfgs-restarts", type=int, default=2)
    ap.add_argument("--pbfgs-pd-floor", type=float, default=1e-3)
    # restart only while the previous pass still improved -logp by more than
    # this (nats): scipy flags "precision loss" even AT the optimum with FD
    # gradients, so success=False alone is not evidence of a stall.
    ap.add_argument("--pbfgs-restart-tol", type=float, default=0.5)
    # ...and only if the preconditioned gradient at the end of the pass is still
    # large (> this; ~1 nat per conditional sd), i.e. BFGS stalled off the mode.
    ap.add_argument("--pbfgs-restart-gnorm", type=float, default=1.0)   # superseded (104c), kept for CLI compat
    # sec. 104c: restart iff the NEWTON DECREMENT at the pass's best point,
    # 0.5 g^T H^-1 g from the FD gradient + PD-repaired FD Hessian computed THERE,
    # exceeds this (nats).  Preconditioner-independent; that Hessian doubles as
    # the mode Hessian, so a converged pass costs nothing extra.
    ap.add_argument("--pbfgs-newton-tol", type=float, default=1.0)
    # Phase 1 tunes eps for --p1-steps integrator steps per iteration; phase 2
    # uses --steps-per-sample (10).  Trajectory energy error grows with the
    # number of steps, so INHERITING phase 1's eps hands phase 2 a step size
    # 5-35x too large.  "fresh" restarts phase 2 at 0.5/sqrt(d), where arms 1-9
    # started it -- for those arms phase 1 never changed eps, so it is a no-op.
    ap.add_argument("--p2-eps-init", default="fresh", choices=["fresh", "inherit"])
    ap.add_argument("--mlp-width", type=int, default=128)
    ap.add_argument("--mlp-ens", type=int, default=1, help="surrogate = mean of this many independently initialised "
                    "nets (variance reduction, RESULTS sec. 115); every fit costs this many times more")
    # sec. 105: quadratic mean function of the MLP: full d(d+1)/2 block, or
    # diagonal (constant + linear + squares) for high d.
    ap.add_argument("--mlp-quad", default="full", choices=["full", "diag"])
    ap.add_argument("--mlp-depth", type=int, default=3)
    ap.add_argument("--quad-fd", type=float, default=0.0, help="sec. 119: >0 fits the quadratic mean on value AND paid FD rows (pooled FD weight; 100 at d>=75)")
    ap.add_argument("--reflect", type=int, default=0, help="2026-10-29 (sec. 162): 1 = specular reflection at the finite prior bounds inside the "
                    "production integrator step (the explorer's sparsefd_mclmc --reflect; ESH kick - drift - reflect - kick).  Needs --eps-esjd > 0")
    ap.add_argument("--sur-pkl", default="", help="2026-10-29 (sec. 168): FROZEN surrogate = the cold quadratic of runs_camb/cold_fit_all.py "
                    "(pickle: frame m/Li/mu/sig, ym/ys, beta); every refit() becomes a no-op")
    ap.add_argument("--cold-refit-every", type=int, default=0, help="2026-10-30 (sec. 170): >0 = every K transitions cold-refit the frozen "
                    "quadratic (prod_refit.ColdQuadRefitter: --refit-rows + every MH proposal endpoint so far, accepted AND rejected) and freeze it again")
    ap.add_argument("--refit-rows", default="", help="sec. 170: npz of all previously paid rows (VX, VY, FX, FV, FG) for --cold-refit-every")
    ap.add_argument("--eps-init", type=float, default=0.0, help="sec. 170: >0 = phase-2 initial step size (resume a production segment at its last eps)")
    ap.add_argument("--endpoint-log", type=int, default=0, help="sec. 168: 1 = save per-proposal endpoint diagnostics (true and surrogate "
                    "log p at both ends, kinetic change, accept, steps, eps, whitened jump) to <out>_s<seed>_endpoints.npz")
    ap.add_argument("--surrogate", default="quad_mlp", help="production surrogate fit (registry in surrogates.py)")
    ap.add_argument("--net-off", type=int, default=0, help="sec. 120: 1 = quadratic-only surrogate (no residual MLP)")
    # DIAGNOSTIC: replace the Laplace starting ensemble with positions from an
    # npz (key "X"), e.g. exact draws -- tests whether the sampler PRESERVES the
    # target, separately from whether it reaches it.  Boot/training unchanged.
    ap.add_argument("--ens-in", default="")
    # DIAGNOSTIC: replace the fitted surrogate with the EXACT log density (funnel
    # targets only), in the same whitened coordinates, through the same refit()
    # hook -- so every other line of phases 1-2 runs unchanged.  Tests whether
    # the phase-2 kernel is target-preserving with an exact force.
    ap.add_argument("--oracle-surrogate", type=int, default=0)
    # DIAGNOSTIC: pickle the surrogate + whitening + ensemble at the start of
    # phase 2 (for offline unit tests of the frozen force; sec. 102d).
    ap.add_argument("--dump-surrogate", default="")
    # Draw the starting ensemble AND the training set from the Laplace ellipse
    # with every sd multiplied by this factor (whitening unchanged).  Tests
    # whether the start is simply too local (sec. 102g).  1 = off.
    ap.add_argument("--ens-inflate", type=float, default=1.0)
    # sec. 102h: inflate ONLY the initial particle draw (not the training set),
    # so training coverage and initialisation can be varied separately.
    # Multiplies --ens-inflate for the ensemble.  1 = off.
    ap.add_argument("--phase2-init-inflate", type=float, default=1.0)
    # sec. 102h: ADAPTIVE DIRECTIONAL BUBBLING (training coverage only).
    # Shells R_{k+1} = grow * R_k from R_0 = q-quantile of the Laplace training
    # cloud's whitened radius.  Each shell: n probes, a fraction `frac` jittered
    # around directions still RELEVANT on the previous shell, the rest uniform.
    # Relevant:  D = -2 (log p - log p(x*)) / d < dcut.  A direction that crosses
    # dcut is never a parent again; stop when the relevant fraction S(R) < smin
    # or after --abub rounds.  Only relevant points train the MLP.  0 = off.
    ap.add_argument("--abub", type=int, default=0)             # max rounds
    ap.add_argument("--abub-n", type=int, default=256)
    ap.add_argument("--abub-grow", type=float, default=1.2)
    ap.add_argument("--abub-dcut", type=float, default=4.0)
    ap.add_argument("--abub-frac", type=float, default=0.7)    # adaptive share
    ap.add_argument("--abub-jitter", type=float, default=0.3)  # angular, x 1/sqrt(d)
    ap.add_argument("--abub-smin", type=float, default=0.02)
    ap.add_argument("--abub-q", type=float, default=0.95)
    # relevant bubble rows may still sit below the trim_q cut of the training
    # set; exempt them from the trim (whitening stats still from the trim).
    ap.add_argument("--abub-trim-exempt", type=int, default=1)
    # sec. 102i: where the INITIAL particles come from.  "laplace" = the usual
    # Laplace draw (x --phase2-init-inflate).  "rayfill" (needs --abub): dedupe
    # the bubble history into directional BRANCHES (relevant points with no
    # relevant child), each with its maximum certified relevant radius R_b;
    # particle = r u_b (jittered), branch uniform, r ~ U(0, R_b).  Deliberately
    # over-dispersed; training data and the kernel are unchanged.
    ap.add_argument("--phase2-init", default="laplace", choices=["laplace", "rayfill"])
    # sec. 102j: N fresh ray-fill points through the discovered bulk, TRUE log p,
    # relevance-filtered (D < --abub-dcut), added to the persistent trim-exempt
    # training buffer.  Own RNG, independent of the ray-fill INIT draw, so the
    # 256 initial particles are identical for every N.  Needs --abub.  0 = off.
    ap.add_argument("--ray-train", type=int, default=0)
    # DIAGNOSTIC (funnel targets only, not charged as true calls): MLP log p
    # error and force cosine / relative error vs the ANALYTIC gradient on N
    # fixed exact posterior draws, at the start and end of phase 2.  0 = off.
    ap.add_argument("--force-diag", type=int, default=0)
    # sec. 102j: Adam steps for the ONE refit after bubble/ray-train points are
    # added (warm start kept).  0 = the usual warm refit (mlp_steps_warm).
    ap.add_argument("--ray-fit-steps", type=int, default=0)
    # Checkpoint: rewrite <out>_s<seed>.partial.npz every K phase-2 transitions
    # (kept positions, acc, eps, calls, peak RSS) so a run killed by the wall or
    # by memory still yields data.  0 = off.
    ap.add_argument("--save-every", type=int, default=0)
    # Wall deadline (absolute epoch, 0 = off): stop before a phase-2 transition that would not finish ~2 transition
    # durations ahead of it, then write the normal final npz (flag DEADLINE_STOP) instead of being killed by the wall.
    ap.add_argument("--deadline", type=float, default=0.0)
    # Memory: every refit / transition builds new jitted closures and the fit's
    # compiled executables embed its training arrays; the cache keeps them all
    # (~32 MB per transition measured, 60-tx smoke).  K = jax.clear_caches()
    # after every K-th refit (K=1: flat RSS but 2x wall; K=10 bounds growth to
    # ~0.6 GB).  Numerically identical (checked bit-for-bit); 0 = off.
    ap.add_argument("--jax-clear-caches", type=int, default=0)
    # sec. 103: RADIAL LEVEL-SET SEARCH (replaces fixed shells when > 0).
    # Per direction u: coarse bracket R0 * grow^k (inward if R0 already fails),
    # then bisection on D(R,u) = -2(log p(x*+LRu) - log p(x*))/d vs --abub-dcut
    # until (Rout-Rin)/Rin < reltol or --rls-bisect steps; Rhat(u) = Rin.  One
    # overshoot probe at grow*Rout flags non-star-shaped rays.  Round 0 uniform;
    # rounds 1..K: (1-uniform_frac) jittered around rays with Rhat in the top
    # --rls-top quantile, the rest uniform.  Budget = discovery true calls.
    ap.add_argument("--rls-budget", type=int, default=0)
    ap.add_argument("--rls-rounds", type=int, default=0)
    ap.add_argument("--rls-grow", type=float, default=1.6)
    ap.add_argument("--rls-bisect", type=int, default=4)
    ap.add_argument("--rls-reltol", type=float, default=0.05)
    ap.add_argument("--rls-uniform-frac", type=float, default=0.3)
    ap.add_argument("--rls-top", type=float, default=0.25)
    ap.add_argument("--rls-calls-per-ray", type=float, default=8.0)   # sizing estimate only
    # radius law for ray-fill TRAINING points: s = r/R_b.  uniform: U(0,1);
    # mix: w U(0,1) + (1-w) U(lo,1), w = --ray-s-w, lo = --ray-s-lo.
    # sec. 118: "polar" = radii from each ray's estimated radial posterior density
    # q_j(R) ~ exp(-(d/2) D_j(R)) R^(d-1) (D_j from the ray's own probes), and the relevance
    # cut D < --abub-dcut replaced by the estimated posterior D band (99.5% quantile).
    ap.add_argument("--ray-s", default="uniform", choices=["uniform", "mix", "polar"])
    ap.add_argument("--ray-s-w", type=float, default=0.6)
    ap.add_argument("--ray-s-lo", type=float, default=0.7)
    # sec. 103: fit to held-out convergence after acquisition: chunks of
    # --fit-chunk Adam steps (warm), stop when held-out value RMSE has not
    # improved by --fit-tol (relative) for --fit-patience chunks, <= --fit-max.
    ap.add_argument("--fit-converge", type=int, default=0)
    ap.add_argument("--fit-chunk", type=int, default=100)
    ap.add_argument("--fit-max", type=int, default=10000)
    ap.add_argument("--fit-patience", type=int, default=10)
    ap.add_argument("--fit-tol", type=float, default=0.01)
    ap.add_argument("--fit-holdout", type=float, default=0.1)
    ap.add_argument("--bubble-trim-exempt", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.environ["REAL_YAML"] = args.yaml
    os.environ["GFL_TARGET"] = args.target
    # 2026-11-05: production pools the calls itself (MPIPool below + _init_worker on each rank).  A bench:cs_/cb_ target built
    # under srun would open a SECOND MPIPool inside every rank (bench_targets._cosmosis) -> silent deadlock (smoke5: 0 output for
    # 24 min, all ranks 100% CPU).  Each rank evaluates its own copy serially instead.
    os.environ["GFL_POOL"] = "0"
    os.environ["GFL_PROPOSAL"] = repr(args.proposal_scale)

    if args.pool == "serial":
        pool = SerialPool(size=args.serial_width)
    else:
        from pocomc import MPIPool
        pool = MPIPool(use_dill=True)
    is_master = pool.is_master() if hasattr(pool, "is_master") else not pool.is_worker()
    if not is_master:
        eager_worker_init(); pool.wait(); sys.exit(0)

    t_start = time.time()
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import surrogate as S, eki as EKI
    import surrogates; FIT_SURROGATE = surrogates.get(args.surrogate)
    RT = None
    if args.target == "cobaya":
        import real_target as RT
    from blackjax.mcmc.integrators import generate_isokinetic_integrator, IntegratorState

    if args.target == "cobaya":
        T = RT.RealCosmo(args.yaml)
    else:
        import german_target as GT
        T = GT.build(args.target, proposal_scale=args.proposal_scale)
    global GLOBAL_T
    GLOBAL_T = T          # the master already has a model: don't let _init_worker
                          # build a second one (another ~3 min and ~3 GB on rank 0)
    d, J = T.d, args.chains
    lo_box, hi_box, bounded = T.lo.copy(), T.hi.copy(), True
    calls = Counter()
    rng = np.random.default_rng(args.seed)
    log = open(f"{args.out}_s{args.seed}.log", "w")

    def say(msg):
        line = f"[{time.time()-t_start:8.1f}s] {msg}"
        print(line, flush=True); log.write(line + "\n"); log.flush()

    UB = [None]          # the UnboundedCosmo once stage 1b has run, else None

    def batch(P, want_r=False, tag="misc"):
        """Workers ALWAYS evaluate in the original x-space -- they hold plain
        RealCosmo models and must not be told about the reparametrisation.  The
        u -> x map and the Jacobian are applied here on the master, where they
        cost nothing (no cobaya call)."""
        P = np.atleast_2d(P)
        X = UB[0].to_x(P) if UB[0] is not None else P
        res = list(pool.map(eval_point, [x for x in X])) if want_r else timed_map(pool, [x for x in X], tag)
        calls.add(tag, len(X))
        lj = UB[0].log_jac(P) if UB[0] is not None else 0.0
        if want_r:
            lp = np.array([a for a, _ in res]) + lj
            R = np.array([b if b is not None else np.full(T_nobs[0], np.nan) for _, b in res])
            return lp, R
        return np.array(res, float) + lj

    nw = int(getattr(pool, "size", 0) or 0)
    central = bool(args.gn_central and nw >= 2 * d + 6)
    def jacobian(x, r_at_x):
        """Bound-safe FD Jacobian in ONE wave.

        Central differences straddle the prior box, and a stencil point outside
        it returns -inf / a NaN residual row -- which is what wrecked job
        58387444.  Both legs are CLIPPED to the box and each column is divided
        by the step ACTUALLY taken, so a column next to a bound degrades
        smoothly to a one-sided difference instead of producing NaN.  Any column
        still non-finite falls back to the centre value r(x)."""
        lo, hi = T.lo, T.hi
        Xp = np.clip(np.repeat(x[None], d, 0) + np.diag(h), lo, hi)
        if central:
            Xm = np.clip(np.repeat(x[None], d, 0) - np.diag(h), lo, hi)
            _, Rall = batch(np.concatenate([Xp, Xm]), want_r=True, tag="gn")
            Rp, Rm = Rall[:d], Rall[d:]
            step = np.diag(Xp) - np.diag(Xm)
        else:
            _, Rp = batch(Xp, want_r=True, tag="gn")
            Rm = np.repeat(r_at_x[None], d, 0)
            step = np.diag(Xp) - x
        bad = ~(np.all(np.isfinite(Rp), 1) & np.all(np.isfinite(Rm), 1)) | (np.abs(step) < 1e-300)
        nfix = int(bad.sum())
        if nfix:
            # retry the broken columns one-sided from the centre, inward
            idx = np.where(bad)[0]
            step_in = np.where(x[idx] + h[idx] <= hi[idx], h[idx], -h[idx])
            Xr = np.repeat(x[None], len(idx), 0)
            Xr[np.arange(len(idx)), idx] = np.clip(x[idx] + step_in, lo[idx], hi[idx])
            _, Rr = batch(Xr, want_r=True, tag="gn")
            for k, i in enumerate(idx):
                Rp[i] = Rr[k]; Rm[i] = r_at_x
                step[i] = Xr[k, i] - x[i]
        with np.errstate(invalid="ignore", divide="ignore"):
            Jm = ((Rp - Rm) / step[:, None]).T
        if not np.all(np.isfinite(Jm)):
            good = np.all(np.isfinite(Jm), 0)
            if good.sum() < d // 2:
                return None, nfix
            Jm[:, ~good] = 0.0                      # drop hopeless directions
            nfix += int((~good).sum())
        return Jm, nfix

    say(f"d={d}  chains={J}  target={args.target if args.target != 'cobaya' else os.path.basename(args.yaml)}  workers={nw}  "
        f"GN Jacobian={'central (2d pts)' if central else 'forward (d pts)'}; "
        f"LM ladder batched (6 candidates per iteration)")

    # ---- 1. BOOT ---------------------------------------------------------
    # The FD stencil is only 2d = 74 points, so on a 256-rank job 182 ranks idle
    # through every GN wave.  --boot-out / --boot-in let the boot run as its OWN
    # srun step with a different rank/thread split (74 ranks x 6 threads rather
    # than 256 x 2), giving each call 3x the threads.  See run_real11.sbatch.
    # GN calls are carried across so N_true is unchanged.
    # ---- residual-ignorant boot (sec. 99) ---------------------------------
    def pbfgs_boot(x0, hh):
        """Full FD Hessian preconditioner + BFGS on -logp + FD Hessian at the mode.

        A second difference amplifies numerical noise as 1/h^2, far worse than
        GN's first-difference Jacobian, so --pbfgs-h may need to be COARSER
        than --gn-h on a noisy target (sec. 79's h >~ sigma rule).  With
        --pbfgs-adapt the step is set from the local curvature instead (104b).
        Returns (x_mode, H_mode, n_gradient_steps, h_used).
        """
        from scipy.optimize import minimize as _min
        lo, hi = T.lo, T.hi
        lo_in, hi_in = box_inset(lo, hi)

        def f(X):                                   # -logp, clipped a hair inside the box
            return -batch(np.clip(np.atleast_2d(X), lo_in, hi_in), tag="gn")

        def fd_hess(x, h):
            """ONE batch.  Hessian from a symmetric stencil centred at hess_center(x) (inside the box);
            gradient at x itself from a wall-aware stencil (one-sided where a leg is clipped/fails)."""
            xc = hess_center(x, h, lo, hi); shifted = bool(np.any(xc != x))
            Hp_ = hess_points(xc, h); E = np.diag(h)
            Xp = np.clip(x[None] + E, lo_in, hi_in); Xm = np.clip(x[None] - E, lo_in, hi_in)
            G_ = np.vstack([x[None], Xp, Xm]) if shifted else np.empty((0, d))
            F = f(np.vstack([Hp_, G_]))
            H = hess_from_values(F[:len(Hp_)], h)
            if shifted:
                Fg = F[len(Hp_):]; f0, Fp, Fm = Fg[0], Fg[1:1 + d], Fg[1 + d:]
            else:
                f0, Fp, Fm = F[0], F[1:1 + d], F[1 + d:1 + 2 * d]
            dp, dm = np.diag(Xp - x[None]), np.diag(x[None] - Xm)
            okp = np.isfinite(Fp) & (dp > 0); okm = np.isfinite(Fm) & (dm > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(okp & okm, (Fp - Fm) / (dp + dm),
                             np.where(okp, (Fp - f0) / dp, np.where(okm, (f0 - Fm) / dm, np.nan)))
            return H, float(f0), g

        def precond(H):
            if not np.all(np.isfinite(H)):
                raise np.linalg.LinAlgError("non-finite FD Hessian")
            ev, V = np.linalg.eigh(0.5 * (H + H.T))
            ev = np.maximum(ev, 1e-10 * max(ev.max(), 1e-30))
            return V @ np.diag(ev ** -0.5) @ V.T, ev

        t0 = time.time()
        h = np.asarray(hh, float).copy()
        if args.pbfgs_adapt:
            h0 = np.asarray(T.proposal, float).copy()        # coarse first pass
            H0, _, _ = fd_hess(x0, h0)
            dg = np.abs(np.diag(H0))
            ha = np.where(np.isfinite(dg) & (dg > 0),
                          args.pbfgs_hc / np.sqrt(np.maximum(dg, 1e-300)), h0)
            h = np.clip(ha, hh, 0.05 * (hi - lo))
            say(f"  pbfgs-adapt: FD step from curvature, h/proposal q10/50/90 "
                f"{np.array2string(np.quantile(h / T.proposal, [.1, .5, .9]), precision=2)}; "
                f"[{', '.join(f'{T.pnames[i]} {h[i]/T.proposal[i]:.3g}x' for i in np.argsort(-h / T.proposal)[:3])}]")
        H0, _, _ = fd_hess(x0, h)
        S, ev = precond(H0)
        H_good = H0                                     # last usable Hessian

        def pd_repair(H):
            """Eigenvalue clipping in h-scaled coordinates; returns (H_pd, n_clipped, evs)."""
            H = 0.5 * (H + H.T); Hs = H * np.outer(h, h)
            evs, Vs = np.linalg.eigh(Hs)
            fl = args.pbfgs_pd_floor * max(evs.max(), 1e-300)
            n_ = int((evs < fl).sum())
            if n_:
                H = (Vs @ np.diag(np.maximum(evs, fl)) @ Vs.T) / np.outer(h, h)
                H = 0.5 * (H + H.T)
            return H, n_, evs
        Hm = None
        say(f"  pbfgs: preconditioner from FD Hessian at x0 in {time.time()-t0:.0f}s "
            f"({calls.by.get('gn',0)} calls); eig {ev.min():.3g}..{ev.max():.3g}")
        nf = [0]
        xs, bst = x0.copy(), {"f": np.inf, "x": x0.copy()}   # best point seen by ANY pass
        for attempt in range(1 + (args.pbfgs_restarts if args.pbfgs_adapt else 0)):
            E = np.diag(h)
            f_start = bst["f"]

            def fun(u, S=S, xs=xs):
                nf[0] += 1
                x = np.clip(xs + S @ u, lo_in, hi_in)
                if not args.pbfgs_adapt:
                    F = f(np.vstack([x[None], np.repeat(x[None], d, 0) + E,
                                     np.repeat(x[None], d, 0) - E]))
                    g = (F[1:1 + d] - F[1 + d:]) / (2 * h)
                else:
                    # 104b: ACTUAL spacings after clipping to the prior box, and a
                    # one-sided difference where one side is clipped away or fails.
                    Xp = np.clip(np.repeat(x[None], d, 0) + E, lo_in, hi_in)
                    Xm = np.clip(np.repeat(x[None], d, 0) - E, lo_in, hi_in)
                    F = f(np.vstack([x[None], Xp, Xm]))
                    Fp, Fm = F[1:1 + d], F[1 + d:]
                    dp, dm = np.diag(Xp - x[None]), np.diag(x[None] - Xm)
                    okp = np.isfinite(Fp) & (dp > 0); okm = np.isfinite(Fm) & (dm > 0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        g = np.where(okp & okm, (Fp - Fm) / (dp + dm),
                                     np.where(okp, (Fp - F[0]) / dp,
                                              np.where(okm, (F[0] - Fm) / dm, 0.0)))
                if np.isfinite(F[0]) and F[0] < bst["f"]:
                    bst["f"], bst["x"] = float(F[0]), x.copy()
                return float(F[0]), S.T @ g
            res = _min(fun, np.zeros(d), jac=True, method="BFGS",
                       options=dict(maxiter=args.gn_iter * 20, gtol=1e-6))
            say(f"  pbfgs: BFGS pass {attempt}: {res.nit} iterations, -logp {bst['f']:.2f}, "
                f"success {res.success} ({res.message.strip()[:60]}); {calls.by.get('gn',0)} calls")
            if not args.pbfgs_adapt:
                break
            # 104c: Newton decrement at the best point, from a Hessian + gradient
            # computed THERE (this Hessian is also the mode Hessian if we stop).
            Hb, fb, gb = fd_hess(bst["x"], h)
            if np.all(np.isfinite(Hb)) and np.all(np.isfinite(gb)):
                Hb_pd, ncl, evs = pd_repair(Hb)
                free = kkt_free(bst["x"], gb, h, lo, hi)
                dec = newton_decrement(gb, Hb_pd, free)
                Hm, H_good = Hb, Hb
                say(f"  pbfgs: pass {attempt}: Newton decrement {dec:.3g} nats "
                    + (f"[{(~free).sum()} wall-pinned: {', '.join(T.pnames[i] for i in np.nonzero(~free)[0])}] " if (~free).any() else "")
                    + f"(scaled eig {evs.min():.3g}..{evs.max():.3g}, {ncl} clipped)"
                    + (" -> converged" if dec <= args.pbfgs_newton_tol else
                       (" -> restart" if attempt < args.pbfgs_restarts else " -> NOT converged, restart limit reached")))
                if dec <= args.pbfgs_newton_tol or attempt == args.pbfgs_restarts:
                    break
                xs = bst["x"].copy()
                S, ev = precond(Hb_pd)
            else:
                say(f"  pbfgs: pass {attempt}: Hessian at the best point non-finite -- "
                    f"cannot test convergence; stopping (mode Hessian falls back)")
                Hm = None
                break
        xm_ = bst["x"]
        say(f"  pbfgs: BFGS {nf[0]} gradient steps, -logp {bst['f']:.2f} "
            f"({calls.by.get('gn',0)} calls)")
        if not args.pbfgs_adapt:
            Hm, _, _ = fd_hess(xm_, h)
            Hm = 0.5 * (Hm + Hm.T)
        else:
            if Hm is None or not np.all(np.isfinite(Hm)):
                say("  pbfgs: mode Hessian non-finite; using the last usable Hessian")
                Hm = H_good
            Hm, nclip, evs = pd_repair(Hm)
            say(f"  pbfgs: mode Hessian scaled eig {evs.min():.3g}..{evs.max():.3g}; "
                f"{nclip} eigenvalue(s) clipped")
        return xm_, Hm, nf[0]

    def pnewton_boot(x0, hh):
        """sec. 104d: parallel damped Newton to the MAP; returns (x_mode, H_mode, n_iter)."""
        lo, hi = T.lo, T.hi
        lo_in, hi_in = box_inset(lo, hi)
        ij = [(i, j) for i in range(d) for j in range(i + 1, d)]

        def f(X):                                   # -logp, clipped a hair inside the box
            return -batch(np.clip(np.atleast_2d(X), lo_in, hi_in), tag="gn")

        def hess_grad(x, h, extra=None):
            """ONE batch: FD Hessian (nominal h) + wall/failure-aware gradient at x,
            plus -logp at any `extra` points riding in the same batch."""
            E = np.diag(h)
            Xp = np.clip(x[None] + E, lo_in, hi_in); Xm = np.clip(x[None] - E, lo_in, hi_in)
            xc = hess_center(x, h, lo, hi); shifted = bool(np.any(xc != x))
            Hp_ = hess_points(xc, h) if shifted else np.vstack(
                [x[None], x[None] + E, x[None] - E] + [hess_points(x, h)[1 + 2 * d:]])
            pts = np.vstack([Hp_] + ([x[None], Xp, Xm] if shifted else [])
                            + ([np.atleast_2d(extra)] if extra is not None else []))
            Fall = f(pts); nh = len(Hp_); ng = (1 + 2 * d) if shifted else 0
            H = hess_from_values(Fall[:nh], h)
            Fg = Fall[nh:nh + ng] if shifted else Fall[:1 + 2 * d]
            Fx = Fall[nh + ng:]
            f0, fp, fm = Fg[0], Fg[1:1 + d], Fg[1 + d:1 + 2 * d]
            dp, dm = np.diag(Xp - x[None]), np.diag(x[None] - Xm)
            okp = np.isfinite(fp) & (dp > 0); okm = np.isfinite(fm) & (dm > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(okp & okm, (fp - fm) / (dp + dm),
                             np.where(okp, (fp - f0) / dp, np.where(okm, (f0 - fm) / dm, np.nan)))
            return (H, float(f0), g) if extra is None else (H, float(f0), g, Fx)

        def pd(H, h):
            H = 0.5 * (H + H.T); Hs = H * np.outer(h, h)
            evs, Vs = np.linalg.eigh(Hs)
            if args.pnewton_pd == "abs":
                fl = 1e-8 * max(np.abs(evs).max(), 1e-300)
                new = np.maximum(np.abs(evs), fl)
            else:
                fl = args.pbfgs_pd_floor * max(evs.max(), 1e-300)
                new = np.maximum(evs, fl)
            n_ = int((new != evs).sum())
            if n_:
                H = (Vs @ np.diag(new) @ Vs.T) / np.outer(h, h)
                H = 0.5 * (H + H.T)
            return H, n_, evs

        t0 = time.time()
        h0 = np.asarray(T.proposal, float).copy()          # coarse pass -> curvature-set step
        H0, _, _ = hess_grad(x0, h0)
        dg = np.abs(np.diag(H0))
        h = np.clip(np.where(np.isfinite(dg) & (dg > 0),
                             args.pbfgs_hc / np.sqrt(np.maximum(dg, 1e-300)), h0),
                    hh, 0.05 * (hi - lo))
        say(f"  pnewton: FD step from curvature, h/proposal q10/50/90 "
            f"{np.array2string(np.quantile(h / T.proposal, [.1, .5, .9]), precision=2)} "
            f"({time.time()-t0:.0f}s, {calls.by.get('gn',0)} calls)")
        alphas = np.logspace(np.log10(2.0), -3.0, args.pnewton_ncand)
        x, H_good, Hp, fails, conv = x0.copy(), None, None, 0, False
        H, f0, g = hess_grad(x, h)
        a_spec, n_spec = 1.0, 0
        for it in range(args.pnewton_iter):
            if np.all(np.isfinite(H)) and np.isfinite(f0):
                H_good = H
            elif H_good is not None:
                say(f"  pnewton {it}: Hessian non-finite here; reusing the last usable one")
            else:
                raise RuntimeError("pnewton: no usable Hessian at the start point")
            if not np.all(np.isfinite(g)):
                say(f"  pnewton {it}: gradient non-finite; stopping at the best point so far")
                break
            Hp, ncl, evs = pd(H_good, h)
            free = kkt_free(x, g, h, lo, hi)              # projected Newton: wall-pinned coords stay put
            p = np.zeros(d)
            if free.any():
                p[free] = -np.linalg.solve(Hp[np.ix_(free, free)], g[free])
            dec = newton_decrement(g, Hp, free)
            say(f"  pnewton {it}: -logp {f0:.2f}  Newton decrement {dec:.3g}  "
                + (f"[wall-pinned: {', '.join(T.pnames[i] for i in np.nonzero(~free)[0])}] " if (~free).any() else "")
                + f"({ncl} eig clipped; {calls.by.get('gn',0)} calls, {time.time()-t0:.0f}s)")
            if dec <= args.pnewton_tol:
                conv = True
                break
            # SPECULATIVE batch: the step candidates AND the full Hessian stencil at
            # x + a_spec p (the step length that worked last time; 1 = pure Newton).
            C = np.clip(x[None] + alphas[:, None] * p[None], lo_in, hi_in)
            xs = np.clip(x + a_spec * p, lo_in, hi_in)
            Hs, fs, gs, Fc = hess_grad(xs, h, extra=C)
            ok = np.isfinite(Fc) & (Fc < f0)
            if not ok.any() and not (np.isfinite(fs) and fs < f0):
                fails += 1
                say(f"           no step length improved ({fails})")
                if fails >= 2:
                    break
                continue
            fails = 0
            k = int(np.argmin(np.where(ok, Fc, np.inf))) if ok.any() else -1
            best = Fc[k] if k >= 0 else np.inf
            # take the speculated point if it is (nearly) as good as the best
            # candidate: its Hessian + gradient are already paid for.
            if np.isfinite(fs) and fs < f0 and fs <= best + max(0.1, 0.1 * (f0 - best)):
                x, H, f0, g = xs, Hs, fs, gs; n_spec += 1
                say(f"           speculative step alpha {a_spec:.3g} -> -logp {fs:.2f} (Hessian reused)")
                a_spec = min(1.0, 2.0 * a_spec)
            else:
                x = C[k]; a_spec = float(min(1.0, alphas[k]))
                say(f"           step alpha {alphas[k]:.3g} -> -logp {best:.2f} (Hessian next batch)")
                H, f0, g = hess_grad(x, h)
        say(f"  pnewton: {n_spec} speculative step(s) accepted")
        if not conv:                                   # mode Hessian at the final point
            H, f0, g = hess_grad(x, h)
            if np.all(np.isfinite(H)):
                H_good = H
            Hp, ncl, evs = pd(H_good, h)
            say(f"  pnewton: NOT converged in {it + 1} iterations (last -logp {f0:.2f})")
        return x, Hp, it + 1

    T_nobs = [0]          # residual dim; only read by batch(want_r=True), i.e. the GN branch
    chi2 = float("nan")   # only reported by --smoke
    if (not args.boot_in) and args.boot_method in ("pbfgs", "pnewton"):
        x0 = T.sample_init(1, seed=args.seed, mode=args.init)[0]
        if os.environ.get("PNEWTON_X0_NPZ"):   # warm start (e.g. a chain's best sample): match by name, rest stay at ref
            Z = np.load(os.environ["PNEWTON_X0_NPZ"], allow_pickle=True)
            zx = dict(zip([str(s) for s in Z["pnames"]], np.asarray(Z["x0"], float)))
            hit = [i for i, p in enumerate(T.pnames) if p in zx]
            for i in hit: x0[i] = zx[T.pnames[i]]
            say(f"  pnewton warm start from {os.environ['PNEWTON_X0_NPZ']}: {len(hit)}/{d} params set")
        hh = (args.pbfgs_h if args.pbfgs_h > 0 else args.gn_h) * T.proposal
        xm, Hm, n_it = (pnewton_boot if args.boot_method == "pnewton" else pbfgs_boot)(x0, hh)
        Sig = None
        if np.all(np.isfinite(Hm)):
            S0 = np.linalg.inv(_rridge(Hm, 1e-12)); S0 = 0.5 * (S0 + S0.T)
            if np.all(np.isfinite(S0)) and np.linalg.eigvalsh(S0).min() > 0:
                Sig = S0
        if Sig is None:
            say("  !! pbfgs Hessian unusable -- falling back to diag(proposal^2)")
            Sig = np.diag(T.proposal ** 2)
        Lc = np.linalg.cholesky(_rridge(Sig, 1e-14))
        say(f"{args.boot_method.upper()} done: {n_it} iterations, {calls.by.get('gn',0)} calls; "
            f"Laplace sd range {np.sqrt(np.diag(Sig)).min():.3g}.."
            f"{np.sqrt(np.diag(Sig)).max():.3g}")
    elif args.boot_in:
        B = np.load(args.boot_in, allow_pickle=True)
        bp = [str(s) for s in B["pnames"]]
        assert bp == list(T.pnames), f"boot pnames mismatch: {bp[:3]} vs {list(T.pnames)[:3]}"
        xm = B["xm"].astype(float); Sig = B["Sigma"].astype(float)
        n_it = int(B["gn_iters"]); calls.add("gn", int(B["gn_calls"]))
        Lc = np.linalg.cholesky(_rridge(Sig, 1e-14))
        say(f"BOOT LOADED from {args.boot_in}: {n_it} GN iters, "
            f"{int(B['gn_calls'])} calls carried; Laplace sd range "
            f"{np.sqrt(np.diag(Sig)).min():.3g}..{np.sqrt(np.diag(Sig)).max():.3g}")
    else:
        x0 = T.sample_init(1, seed=args.seed, mode=args.init)[0]
        lp0, r0 = eval_point(x0); calls.add("gn", 1)
        T_nobs = [len(r0)]
        say(f"start: logpost {lp0:.2f}, residual dim {len(r0)}, chi2 {r0@r0:.1f}")
        x, r, chi2, lam = x0.copy(), r0, float(r0 @ r0), 1e-3
        h = args.gn_h * T.proposal
        n_it = 0
        rel = 1.0
        for it in range(args.gn_iter):
            # --- Jacobian: one parallel batch.  With >= 2d+ladder workers use
            # CENTRAL differences: 2d points still fit in a single wave, so the
            # better Jacobian is free in wall-clock and buys fewer iterations.
            Jm, nfix = jacobian(x, r)
            if Jm is None:
                say("  GN: Jacobian unusable, stopping"); break
            if nfix:
                say(f"  GN: {nfix} column(s) fell back to one-sided/centre difference")
            g, A = Jm.T @ r, Jm.T @ Jm
            # --- LM damping: the whole ladder in ONE parallel batch.  Trying
            # lam, 5lam, 25lam ... SERIALLY was the real bottleneck (up to 6 x one
            # call each); the candidates are independent, so they all go at once.
            ladder = lam * np.array([1 / 9, 1 / 3, 1.0, 5.0, 25.0, 125.0])
            cands = np.array([np.clip(x + np.linalg.solve(
                A + lm * np.diag(np.diag(A) + 1e-12), -g), T.lo, T.hi) for lm in ladder])
            _, Rc = batch(cands, want_r=True, tag="gn")
            chis = np.array([float(rr @ rr) if np.all(np.isfinite(rr)) else np.inf
                             for rr in Rc])
            k = int(np.argmin(chis))
            moved = chis[k] < chi2
            if moved:
                rel = (chi2 - chis[k]) / max(chi2, 1e-30)
                x, r, chi2 = cands[k], Rc[k], float(chis[k])
                lam = float(max(ladder[k] / 3, 1e-6))
            else:
                lam = float(min(lam * 125, 1e8))
            n_it = it + 1
            if it % 5 == 0 or not moved:
                say(f"  GN {it:3d}: chi2 {chi2:.2f}  lam {lam:.2g}  calls {calls.by.get('gn',0)}")
            if not moved or (moved and rel < 1e-7):
                break
        Jf, _ = jacobian(x, r)
        if Jf is not None:
            Jm = Jf
        xm = x.copy()
        # --- guard the Laplace covariance: a NaN/indefinite Sigma silently
        # propagates into every ensemble draw and wastes the whole allocation.
        Sig = None
        if np.all(np.isfinite(Jm)):
            S0 = np.linalg.inv(_rridge(Jm.T @ Jm, 1e-12))
            S0 = 0.5 * (S0 + S0.T)
            ev = np.linalg.eigvalsh(S0)
            if np.all(np.isfinite(S0)) and ev.min() > 0:
                Sig = S0
        if Sig is None:
            say("  !! Laplace covariance unusable -- falling back to diag(proposal^2)")
            Sig = np.diag(T.proposal ** 2)
        if args.laplace_cap > 0:
            sd_raw = np.sqrt(np.diag(Sig))
            s = np.minimum(1.0, args.laplace_cap * T.proposal / np.maximum(sd_raw, 1e-300))
            if np.any(s < 1.0):
                say(f"  Laplace cap: shrinking {int((s<1).sum())} marginal sd(s), "
                    f"max sd {sd_raw.max():.3g} -> {(sd_raw*s).max():.3g}")
                Sig = Sig * np.outer(s, s)
        Lc = np.linalg.cholesky(_rridge(Sig, 1e-14))
        say(f"GN done: {n_it} iters, chi2 {chi2:.2f}, {calls.by.get('gn',0)} calls; "
            f"Laplace sd range {np.sqrt(np.diag(Sig)).min():.3g}..{np.sqrt(np.diag(Sig)).max():.3g}")

    if args.boot_out:
        np.savez(args.boot_out, xm=xm, Sigma=Sig, gn_iters=n_it,
                 gn_calls=calls.by.get("gn", 0), pnames=np.array(T.pnames))
        say(f"BOOT WRITTEN to {args.boot_out} ({calls.by.get('gn',0)} calls); "
            f"now run the sampler with --boot-in {args.boot_out}")
        pool.close(); return
    if args.smoke:
        say("SMOKE: boot only, stopping here"); json.dump(
            dict(mode="smoke", gn_iters=n_it, gn_calls=calls.by.get("gn", 0), chi2=chi2,
                 xm=xm.tolist(), sd=np.sqrt(np.diag(Sig)).tolist(), pnames=T.pnames,
                 wall=time.time()-t_start), open(f"{args.out}_smoke_s{args.seed}.json", "w"))
        pool.close(); return

    # ---- 1b. REPARAMETRISE parameters whose posterior reaches a wall (sec. 91)
    if args.unbounded:
        sd_l = np.sqrt(np.diag(Sig)); act = {}
        for i in range(d):
            nlo = (xm[i] - T.lo[i]) / sd_l[i] < args.wall_sigma
            nhi = (T.hi[i] - xm[i]) / sd_l[i] < args.wall_sigma
            if nlo and nhi: act[i] = "both"
            elif nlo: act[i] = "lo"
            elif nhi: act[i] = "hi"
        if args.unbounded_kinds == "logit":
            # sec. 91: logit CURES a two-sided wall (xi: 0.1122 vs the chain's
            # 0.1155) but log OVERSHOOTS a one-sided one (a_kSZ 0.007 vs 0.061)
            # and fails outright when the MODE IS ON the wall (a_psee).  Worse,
            # a_psee's log coordinate is heavy tailed (skew -1.58) and cost a
            # 4.7x step-size reduction for ALL 37 parameters.  So transform only
            # the two-sided ones; the rest stay bounded but UNCLIPPED, which is
            # already correct Metropolis.
            act = {i: k for i, k in act.items() if k == "both"}
        say(f"reparametrising {len(act)} of {d} parameters (within "
            f"{args.wall_sigma} Laplace sd of a bound)")
        import real_target as RT2
        Uc = RT2.UnboundedCosmo(T, act)
        Uc._jc = float(Uc.log_jac(Uc.to_u(xm[None]))[0]) + 0.5 * d
        UB[0] = Uc                    # batch() now maps u -> x for the workers
        xm_u = Uc.to_u(xm[None])[0]
        J1 = np.ones(d)
        for i in Uc.idx_log: J1[i] = np.exp(np.clip(xm_u[i], -700, 700))
        for i in Uc.idx_neg: J1[i] = np.exp(np.clip(-xm_u[i], -700, 700))
        for i in Uc.idx_logit:
            s = 1.0 / (1.0 + np.exp(-np.clip(xm_u[i], -700, 700)))
            J1[i] = (Uc.hi[i] - Uc.lo[i]) * s * (1 - s)
        Sig = Sig / np.outer(J1, J1)
        Lc = np.linalg.cholesky(_rridge(0.5 * (Sig + Sig.T), 1e-12))
        xm = xm_u; T = Uc
        # BUG FIX (sec. 92): `bounded = False` here was wrong whenever only SOME
        # wall-reaching parameters were transformed.  a_psee / a_kSZ keep real
        # bounds under --unbounded-kinds logit, so rejection sampling must still
        # apply to them -- otherwise the ensemble draws 256 raw Gaussian points,
        # ~47% land outside those bounds, return -inf, and are silently dropped
        # by the finite mask.  Job 58403269 ran at ~130 chains and half the
        # training data for exactly this reason.  Keep the box, expressed in
        # u-space, for every coordinate that was NOT transformed.
        # untransformed coords have u == x, so their box carries over unchanged
        keep = np.array([i not in act for i in range(d)])
        lo_box = np.where(keep, lo_box, -np.inf)
        hi_box = np.where(keep, hi_box, np.inf)
        bounded = bool(keep.any())
        say(f"  box retained for {int(keep.sum())} untransformed coordinates "
            f"(rejection sampling still applies to them)")
        say(f"  u-space Laplace sd {np.sqrt(np.diag(Sig)).min():.3g}.."
            f"{np.sqrt(np.diag(Sig)).max():.3g}")

    # ---- 2. ensemble + training draws, then WHITEN -----------------------
    # CORRECTNESS (sec. 91): clipping a proposal onto the prior box is neither
    # reversible nor volume preserving -- the clipped point has finite logp and
    # is often ACCEPTED, pumping mass onto the wall (measured: 2x the chain's
    # mass within 0.5 sd of zero for a_psee/a_kSZ/xi, and 56.9% of Laplace
    # draws violate the box).  Draw the ensemble by REJECTION instead; in
    # u-space (--unbounded) there is no box and this is a no-op.
    # sec. 92b: the ensemble drew by rejection but the TRAINING set only
    # FILTERED, so a Laplace ellipse that pokes out of the box (47% of draws
    # once a_psee/a_kSZ keep real bounds) silently halved the training set.
    # Rejected draws cost no true calls, so redraw for both.
    def draw_inbox(n, what):
        X = np.empty((0, d))
        for _ in range(400):
            fac = args.ens_inflate * (args.phase2_init_inflate if what == "ensemble" else 1.0)
            Cc = xm + fac * (rng.standard_normal((n, d)) @ Lc.T)
            okb = (np.all((Cc > lo_box) & (Cc < hi_box), 1) if bounded
                   else np.ones(len(Cc), bool))
            X = np.concatenate([X, Cc[okb]])
            if len(X) >= n: break
        X = X[:n]
        if len(X) < n:
            say(f"  !! only {len(X)}/{n} in-box {what} draws; padding at the mode")
            X = np.concatenate([X, np.repeat(xm[None], n - len(X), 0)])
        return X

    Xe = draw_inbox(J, "ensemble")
    if args.ens_in:
        Xe = np.load(args.ens_in)["X"][:J].astype(float)
        if args.unbounded:
            Xe = T.to_u(Xe)
        say(f"ENSEMBLE REPLACED from {args.ens_in} ({len(Xe)} chains)")
    assert np.all(np.isfinite(Xe)), "non-finite ensemble -- refusing to burn the allocation"
    Ye = batch(Xe, tag="ensemble")
    Xt = draw_inbox(args.train, "training")
    Yt = batch(Xt, tag="train")
    ok = np.isfinite(Ye); okt = np.isfinite(Yt)
    say(f"ensemble {ok.sum()}/{J} finite (-2logp/d med {np.median(-2*Ye[ok])/d:.2f}), "
        f"training {okt.sum()}/{args.train}")
    Linv = np.linalg.inv(Lc)
    z = lambda X: (np.asarray(X) - xm) @ Linv.T
    xof = lambda Z: np.asarray(Z) @ Lc.T + xm
    import jax.numpy as _jnpq; _FQ_METRIC[0] = _jnpq.asarray(xm); _FQ_METRIC[1] = _jnpq.asarray(Lc)

    # ---- 3. surrogate in whitened coordinates ---------------------------
    spec_d = dict(model="mlp", mlp_quad_mean=True, mlp_quad_diag=(args.mlp_quad == "diag"),
                  mlp_width=args.mlp_width,
                  mlp_depth=args.mlp_depth, mlp_ens=args.mlp_ens,
                  quad_fd=args.quad_fd, net_off=args.net_off,
                  mlp_act="silu", mlp_steps=1000, mlp_steps_warm=300, mlp_batch=1024,
                  trim_q=0.3, max_points=16384, buffer_blocks=64, seed=args.seed)
    spec = S.SurrogateSpec(**{k: v for k, v in spec_d.items()
                              if k in S.SurrogateSpec.__dataclass_fields__})
    phi, m, n_poly = S.make_feature_fn(spec, d)
    Zb = np.concatenate([z(Xt[okt]), z(Xe[ok])]); Yb = np.concatenate([Yt[okt], Ye[ok]])
    n_laplace = [len(Zb)]        # rows that came from the Laplace ELLIPSE
    n_post = [0]                 # rows that came from the POSTERIOR ensemble
    surr = [None]
    Zbub, Ybub = [np.empty((0, d))], [np.empty(0)]   # sec. 102h, never retired
    DZ, DW, DG = [None], [None], [None]              # paid directional-FD rows (--train-npz V,G)

    n_fit = [0]

    def refit(steps=None, cold=False):
        t0 = time.time()
        if args.sur_pkl:                               # sec. 168: frozen cold quadratic (x-space), read in z at call time
            if not isinstance(surr[0], _FrozenQuad):
                surr[0] = _FrozenQuad(args.sur_pkl)
                say(f"  FROZEN surrogate from {args.sur_pkl} (cold quadratic; refits disabled)")
            return surr[0]
        if args.oracle_surrogate:
            if hasattr(T, "logdensity_jax"):           # sec. 105 benchmark targets
                lpj = T.logdensity_jax
            else:
                import targets2
                _, fd, fs = args.target.split(":")
                lpj = targets2.Funnel(d=int(fd), sigma_v=float(fs), n_truth=10).logdensity

            class _Oracle:            # reads xm/Lc at CALL time (metric update safe)
                def value(self, zz):
                    return lpj(jnp.asarray(xm) + jnp.asarray(Lc) @ zz)
            surr[0] = _Oracle()
            say(f"  ORACLE surrogate: exact target logp (training set {len(Zb)} pts unused)")
            return surr[0]
        nb = len(Zbub[0])
        Zf = np.concatenate([Zb, Zbub[0]]) if nb else Zb
        Yf = np.concatenate([Yb, Ybub[0]]) if nb else Yb
        keep = (np.concatenate([np.zeros(len(Zb)), np.ones(nb)])
                if (nb and args.abub_trim_exempt) else None)
        import dataclasses
        sp_ = spec if not steps else dataclasses.replace(spec, mlp_steps=steps, mlp_steps_warm=steps)
        dz = None if DZ[0] is None else jnp.asarray(DZ[0])
        dw = None if DW[0] is None else jnp.asarray(DW[0])
        dg = None if DG[0] is None else jnp.asarray(DG[0])
        import models as _M; _M.ADD_FRAME = np.asarray(Lc)       # net_off 2: additive axes in the target's x-space
        s, _, _ = FIT_SURROGATE(sp_, phi, m, n_poly, jnp.asarray(Zf), jnp.asarray(Yf),
                                  dz, dw, dg, warm=None if cold else surr[0], keep=keep)
        chk_ = jnp.asarray(Zb[-min(len(Zb), 256):])      # 2026-10-31 guard: a non-finite surrogate (value or force) on the
        ok_ = bool(np.all(np.isfinite(np.asarray(jax.vmap(s.value)(chk_)))) and   # latest rows would freeze every chain
                   np.all(np.isfinite(np.asarray(jax.vmap(jax.grad(s.value))(chk_)))))
        if not ok_:
            if surr[0] is not None:
                say(f"  REFIT_REJECTED: non-finite surrogate value/force on the latest rows -> previous surrogate kept")
                return surr[0]
            raise RuntimeError("REFIT_FAIL: first surrogate fit is non-finite on the training rows")
        surr[0] = s
        n_fit[0] += 1
        if args.jax_clear_caches and n_fit[0] % args.jax_clear_caches == 0:
            jax.clear_caches()
        _qt = _M.FIT_T.pop("quad", None)
        say(f"  surrogate refit on {len(Zb)} pts"
            f"{f' + {nb} bubble' if nb else ''} in {time.time()-t0:.1f}s" + (f" (quadratic {_qt:.1f}s)" if _qt else ""))
        return s
    s_e = refit()
    grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))

    # ---- 3b. ADAPTIVE DIRECTIONAL BUBBLING (sec. 102h) -----------------------
    # Training coverage only: bubble points go into Zbub/Ybub, never into the
    # particle ensemble.  Own RNG, so matched seeds keep identical Laplace
    # clouds, ensembles and phase-1/2 random streams across arms.  Direction
    # choice uses TRUE log p only; the MLP is refit ONCE at the end.
    bub = {}
    if args.abub > 0:
        brng = np.random.default_rng(args.seed + 7_919_000)
        lp_star = float(batch(xm[None], tag="bubble")[0])     # log p(x*), 1 call
        R = float(np.quantile(np.linalg.norm(z(Xt[okt]), axis=1), args.abub_q))
        n, na = args.abub_n, int(round(args.abub_frac * args.abub_n))
        say(f"ABUB: log p(x*) {lp_star:.3f}; R0 = q{args.abub_q:g} |z| = {R:.3f}; "
            f"dcut {args.abub_dcut}, grow {args.abub_grow}, <= {args.abub} rounds x {n}")
        vsur = jax.jit(jax.vmap(lambda zz: surr[0].value(zz)))
        rec = {k: [] for k in ("R", "Z", "lp", "D", "rel", "adaptive", "eMLP", "round", "parent")}
        parents, parent_ids, off = np.empty((0, d)), np.empty(0, int), 0
        for k in range(args.abub):
            if k > 0:
                R = args.abub_grow * R
            U = brng.standard_normal((n, d))
            ad = np.zeros(n, bool)
            pid = np.full(n, -1)              # parent node id (-1 = new branch)
            if len(parents) and k > 0:        # 70% jittered around survivors
                ii = brng.integers(0, len(parents), na)
                P0 = parents[ii]; pid[:na] = parent_ids[ii]
                U[:na] = P0 + args.abub_jitter / np.sqrt(d) * brng.standard_normal((na, d))
                ad[:na] = True
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            Zs = R * U
            lps = batch(xof(Zs), tag="bubble")
            D = -2.0 * (lps - lp_star) / d
            rel = np.isfinite(lps) & (D < args.abub_dcut)
            e = np.asarray(vsur(jnp.asarray(Zs))) - lps         # base-MLP error
            for kk, vv in zip(rec, (np.full(n, R), Zs, lps, D, rel, ad, e, np.full(n, k), pid)):
                rec[kk].append(vv)
            Zbub[0] = np.concatenate([Zbub[0], Zs[rel]])
            Ybub[0] = np.concatenate([Ybub[0], lps[rel]])
            parents = U[rel]; parent_ids = off + np.flatnonzero(rel); off += n
            S_R = rel.mean()
            vx = xof(Zs)[:, 0]
            say(f"  ABUB {k}: R {R:.2f}  S(R) {S_R:.3f} (adaptive {rel[ad].mean() if ad.any() else float('nan'):.2f}"
                f" / uniform {rel[~ad].mean():.2f})  D q10/50/90 "
                f"{np.array2string(np.nanquantile(D, [.1, .5, .9]), precision=1)}  "
                f"relevant x[0] mean {vx[rel].mean() if rel.any() else float('nan'):+.2f}")
            if S_R < args.abub_smin:
                say(f"  ABUB stop: S(R) {S_R:.3f} < {args.abub_smin}"); break
        say(f"ABUB done: {len(Zbub[0])} relevant points from {calls.by.get('bubble', 0)} calls")
        bub = {f"abub_{k}": np.concatenate(v) for k, v in rec.items()}
        bub["abub_lp_star"] = np.array(lp_star)
        # BRANCHES: a relevant node with a relevant child is subsumed by that
        # child's longer ray; the leaves carry the maximum certified radius.
        relv = bub["abub_rel"].astype(bool); par = bub["abub_parent"]
        has_rel_child = np.zeros(len(relv), bool)
        has_rel_child[par[relv & (par >= 0)]] = True
        leaf = relv & ~has_rel_child
        bub["abub_branch_Z"] = bub["abub_Z"][leaf]
        bub["abub_branch_R"] = bub["abub_R"][leaf]
        vb = xof(bub["abub_branch_Z"])[:, 0]
        say(f"ABUB branches: {leaf.sum()} (from {relv.sum()} relevant points); "
            f"R_max q10/50/90 {np.array2string(np.quantile(bub['abub_branch_R'], [.1, .5, .9]), precision=1)}; "
            f"leaf x[0] q10/50/90 {np.array2string(np.quantile(vb, [.1, .5, .9]), precision=2)}")

    # ---- 3c. RADIAL LEVEL-SET SEARCH (sec. 103) -----------------------------
    if args.rls_budget > 0:
        grng = np.random.default_rng(args.seed + 6_007_000)
        lp_star = float(batch(xm[None], tag="discover")[0])
        R0 = float(np.quantile(np.linalg.norm(z(Xt[okt]), axis=1), args.abub_q))
        g_, cut = args.rls_grow, args.abub_dcut
        PR = {k: [] for k in ("Z", "lp", "D", "rel")}
        RY = {k: [] for k in ("U", "Rin", "Rout", "br", "nonmono", "round")}

        def ev(Z):
            lp = batch(xof(Z), tag="discover"); D = -2.0 * (lp - lp_star) / d
            rel = np.isfinite(lp) & (D < cut)
            for k, v in zip(PR, (Z, lp, D, rel)): PR[k].append(v)
            return rel
        used = lambda: calls.by.get("discover", 0)
        per_round = max(16, int(args.rls_budget / args.rls_calls_per_ray / (args.rls_rounds + 1)))
        say(f"RLS: log p(x*) {lp_star:.3f}; R0 {R0:.2f}; grow {g_}; dcut {cut}; budget "
            f"{args.rls_budget} calls; {args.rls_rounds} refinement round(s), {per_round} rays/round")
        for rnd in range(args.rls_rounds + 1):
            if used() >= args.rls_budget: break
            n = per_round
            U = grng.standard_normal((n, d)); na = 0
            if rnd > 0:
                aU = np.concatenate(RY["U"]); aR = np.concatenate(RY["Rin"])
                okr = aR > 0
                if okr.any():
                    thr = np.quantile(aR[okr], 1.0 - args.rls_top)
                    par = aU[okr & (aR >= thr)]
                    na = int(round((1.0 - args.rls_uniform_frac) * n))
                    U[:na] = par[grng.integers(0, len(par), na)] + \
                        args.abub_jitter / np.sqrt(d) * grng.standard_normal((na, d))
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            Rin, Rout = np.zeros(n), np.full(n, np.inf)
            Rnext, inward = np.full(n, R0), np.zeros(n, int)
            Rcap = R0 * g_ ** 8
            for _ in range(20):                       # coarse bracketing
                need = ((Rout == np.inf) & (Rnext <= Rcap)) | ((Rin == 0) & (Rout < np.inf) & (inward < 3))
                need &= ~((Rin > 0) & (Rout < np.inf))
                idx = np.flatnonzero(need)
                if not len(idx): break
                rel = ev(Rnext[idx, None] * U[idx])
                Rin[idx[rel]] = Rnext[idx[rel]]; Rout[idx[~rel]] = np.minimum(Rout[idx[~rel]], Rnext[idx[~rel]])
                up = idx[rel]; dn = idx[~rel]
                Rnext[up] = Rnext[up] * g_
                inward[dn] += (Rin[dn] == 0); Rnext[dn] = Rnext[dn] / g_
            for _ in range(args.rls_bisect):          # radial bisection
                idx = np.flatnonzero((Rin > 0) & (Rout < np.inf) & ((Rout - Rin) / np.maximum(Rin, 1e-12) > args.rls_reltol))
                if not len(idx): break
                mid = 0.5 * (Rin[idx] + Rout[idx])
                rel = ev(mid[:, None] * U[idx])
                Rin[idx[rel]] = mid[rel]; Rout[idx[~rel]] = mid[~rel]
            br = (Rin > 0) & (Rout < np.inf)
            nonmono = np.zeros(n, bool)               # overshoot probe
            idx = np.flatnonzero(br)
            if len(idx):
                nonmono[idx] = ev((g_ * Rout[idx])[:, None] * U[idx])
            for k, v in zip(RY, (U, Rin, Rout, br, nonmono, np.full(n, rnd))): RY[k].append(v)
            vv = xof(Rin[Rin > 0, None] * U[Rin > 0])[:, 0] if (Rin > 0).any() else np.array([np.nan])
            say(f"  RLS round {rnd}: {n} rays ({na} adaptive)  bracketed {br.mean():.2f}  "
                f"Rhat q10/50/90/max {np.array2string(np.quantile(Rin[Rin > 0], [.1, .5, .9, 1.]) if (Rin > 0).any() else np.zeros(4), precision=1)}  "
                f"non-monotone {nonmono.sum()}  x[0] at Rhat q50/90 {np.nanquantile(vv, .5):+.2f}/{np.nanquantile(vv, .9):+.2f}  calls {used()}")
        rays = {k: np.concatenate(v) for k, v in RY.items()}
        prb = {k: np.concatenate(v) for k, v in PR.items()}
        Zbub[0] = np.concatenate([Zbub[0], prb["Z"][prb["rel"]]])     # paid-for relevant probes
        Ybub[0] = np.concatenate([Ybub[0], prb["lp"][prb["rel"]]])
        use = rays["Rin"] > 0
        bub.update({f"rls_{k}": v for k, v in rays.items()})
        bub.update({f"rls_probe_{k}": v for k, v in prb.items()})
        bub["abub_lp_star"] = np.array(lp_star)
        bub["abub_branch_R"] = rays["Rin"][use]
        bub["abub_branch_Z"] = rays["Rin"][use, None] * rays["U"][use]
        say(f"RLS done: {calls.by.get('discover', 0)} calls, {use.sum()} rays with Rhat > 0 "
            f"({rays['br'].mean():.2f} bracketed, {rays['nonmono'].sum()} non-monotone), "
            f"{prb['rel'].sum()} relevant probes added to training")

        if args.rls_branch > 0:
            # ---- sec. 113: branching walk (whitened z, true log p only) -----------------
            brng = np.random.default_rng(args.seed + 8_011_000)
            npb, expl, cone, lam, rho0 = args.branch_probes, 0.3, 0.5, 0.5, 1.0
            seeds = list(np.argsort(-rays["Rin"])[:max(4 * args.branch_seeds, 32)])
            Vis = prb["Z"][prb["rel"]].copy()
            BZ, BL = [], []

            def spawn():
                while seeds:
                    j = seeds.pop(0)
                    if rays["Rin"][j] > 0:
                        return dict(z=rays["Rin"][j] * rays["U"][j], h=rays["U"][j].copy(),
                                    rho=rho0, fails=0)
                return None
            live = [b for b in (spawn() for _ in range(args.branch_seeds)) if b is not None]
            used_b = lambda: calls.by.get("branch", 0)
            nstep = 0
            while live and used_b() + npb <= args.rls_branch:
                live = live[:max(1, (args.rls_branch - used_b()) // npb)]
                P = []
                for b in live:
                    na = int(round((1 - expl) * npb))
                    U = np.concatenate([b["h"][None] + cone / np.sqrt(d) * brng.standard_normal((na, d)),
                                        brng.standard_normal((npb - na, d))])
                    U /= np.linalg.norm(U, axis=1, keepdims=True)
                    P.append(b["z"][None] + b["rho"] * U)
                Zq = np.concatenate(P)
                lq = batch(xof(Zq), tag="branch")
                Dq = np.where(np.isfinite(lq), -2.0 * (lq - lp_star) / d, np.inf)
                BZ.append(Zq); BL.append(lq); nstep += 1
                nxt = []
                for i, b in enumerate(live):
                    Zi, Di = Zq[i * npb:(i + 1) * npb], Dq[i * npb:(i + 1) * npb]
                    rel = Di < cut
                    if rel.any():
                        nov = np.array([np.min(np.linalg.norm(Vis - zi, axis=1)) for zi in Zi])
                        sc = np.where(rel, nov - lam * Di, -np.inf); k = int(np.argmax(sc))
                        Vis = np.concatenate([Vis, Zi[rel]])
                        if nov[k] >= 0.3 * b["rho"]:
                            step_ = Zi[k] - b["z"]; offs = Zi[rel] - b["z"]
                            ax = np.linalg.svd(offs, full_matrices=False)[2][0] if len(offs) > 1 else step_
                            ax = ax * np.sign(ax @ b["h"] + 1e-300)
                            h = b["h"] + step_ / np.linalg.norm(step_) + ax
                            b.update(z=Zi[k].copy(), h=h / np.linalg.norm(h), rho=b["rho"] * 1.5, fails=0)
                            nxt.append(b); continue
                    b["fails"] += 1; b["rho"] *= 0.5
                    if b["fails"] < 2:
                        nxt.append(b)
                    else:
                        nb = spawn()                    # keep the walker count up
                        if nb is not None:
                            nxt.append(nb)
                live = nxt
            if BZ:
                BZ, BL = np.concatenate(BZ), np.concatenate(BL)
                relb = np.isfinite(BL) & (-2.0 * (BL - lp_star) / d < cut)
                Zbub[0] = np.concatenate([Zbub[0], BZ[relb]]); Ybub[0] = np.concatenate([Ybub[0], BL[relb]])
                bub.update(branch_Z=BZ, branch_lp=BL, branch_rel=relb)
                say(f"BRANCH: {used_b()} calls, {nstep} rounds, {relb.sum()} relevant probes -> training; "
                    f"|z| q50/90/max {np.array2string(np.quantile(np.linalg.norm(BZ[relb], axis=1), [.5, .9, 1.]) if relb.any() else np.zeros(3), precision=1)} "
                    f"(rays' Rhat max {rays['Rin'].max():.1f})")

    have_rays = len(bub.get("abub_branch_R", [])) > 0
    polar = None
    if args.ray_s == "polar" and args.rls_budget > 0:
        # ---- sec. 118: per-ray radial posterior density from the probes already paid ----
        Ur, Ri = rays["U"], rays["Rin"]
        okray = Ri > 0
        Pz, PD = prb["Z"], np.where(np.isfinite(prb["D"]), prb["D"], 1e6)
        Pr = np.linalg.norm(Pz, axis=1)
        own = np.argmax((Pz / np.maximum(Pr[:, None], 1e-300)) @ Ur.T, axis=1)
        grids, logq, Dg, logm = [], [], [], []
        for j in np.flatnonzero(okray):
            m_ = own == j
            R_ = np.concatenate([[0.0], Pr[m_]]); D_ = np.concatenate([[0.0], PD[m_]])
            o = np.argsort(R_); R_, D_ = R_[o], np.maximum.accumulate(D_[o])
            r2 = R_ ** 2
            sl = (D_[-1] - D_[-2]) / max(r2[-1] - r2[-2], 1e-12) if len(R_) > 1 else 1.0
            Rg = np.linspace(1e-6, 1.5 * R_[-1], 400)
            Dj = np.where(Rg <= R_[-1], np.interp(Rg ** 2, r2, D_), D_[-1] + max(sl, 1e-6) * (Rg ** 2 - r2[-1]))
            lq = -(d / 2.0) * Dj + (d - 1) * np.log(Rg)
            lm = np.logaddexp.reduce(lq) + np.log(Rg[1] - Rg[0])
            grids.append(Rg); logq.append(lq - lq.max()); Dg.append(Dj); logm.append(lm)
        logm = np.array(logm); wray = np.exp(logm - logm.max()); wray /= wray.sum()
        gq = np.random.default_rng(args.seed + 9_001_000)
        js = gq.choice(len(grids), 20000, p=wray)
        Dsamp = np.array([Dg[j][gq.choice(400, p=np.exp(logq[j]) / np.exp(logq[j]).sum())] for j in js])
        D_hi = float(np.quantile(Dsamp, 0.995))
        polar = dict(rays=np.flatnonzero(okray), grids=grids, logq=logq, D_hi=D_hi)
        say(f"POLAR: D band (est. posterior) q05/50/95/99.5 "
            f"{np.array2string(np.quantile(Dsamp, [.05, .5, .95, .995]), precision=2)}; "
            f"ray-mass n_eff {1 / np.sum(wray ** 2):.0f}/{len(wray)}; relevance cut {cut} -> {D_hi:.2f}")
        Dbub = -2.0 * (Ybub[0] - lp_star) / d                     # retire wall rows
        keepb = Dbub <= D_hi
        say(f"  training (discovery/branch) rows kept {keepb.sum()}/{len(keepb)} (D <= {D_hi:.2f})")
        Zbub[0], Ybub[0] = Zbub[0][keepb], Ybub[0][keepb]

    def rayfill_draw(g, n, smix=False):
        """Ray fill: branch uniform, r = s R_b, direction jittered like the
        bubbling.  s ~ U(0,1), or (smix) w U(0,1) + (1-w) U(lo,1).  Deliberately
        over-dispersed; never claimed to be a posterior draw."""
        Ub = bub["abub_branch_Z"] / bub["abub_branch_R"][:, None]
        j = g.integers(0, len(Ub), n)
        u = Ub[j] + args.abub_jitter / np.sqrt(d) * g.standard_normal((n, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        if polar is not None:                       # sec. 118: radius from q_j(R)
            k = g.integers(0, len(polar["rays"]), n)
            u = rays["U"][polar["rays"][k]] + args.abub_jitter / np.sqrt(d) * g.standard_normal((n, d))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            R = np.array([polar["grids"][i][g.choice(400, p=np.exp(polar["logq"][i]) / np.exp(polar["logq"][i]).sum())]
                          for i in k])
            return R[:, None] * u
        s = g.uniform(0.0, 1.0, n)
        if smix:
            hi = g.random(n) >= args.ray_s_w
            s = np.where(hi, args.ray_s_lo + (1.0 - args.ray_s_lo) * g.uniform(0.0, 1.0, n), s)
        return (s * bub["abub_branch_R"][j])[:, None] * u

    def funnel_diag(value_fn, X_or_n=4096):
        """Surrogate vs ANALYTIC funnel on fixed exact draws -- diagnostic only,
        never training information.  Returns per-region medians (cos, relerr)
        and centred value RMSE."""
        if not args.target.startswith("funnel:") or args.unbounded:
            return None
        import targets2
        _, fd_, fs_ = args.target.split(":")
        TF = targets2.Funnel(d=int(fd_), sigma_v=float(fs_), n_truth=10)
        Xv = TF.exact_draws(X_or_n, seed=424242); Zv = jnp.asarray(z(Xv))
        lpz = lambda zz: TF.logdensity(jnp.asarray(xm) + jnp.asarray(Lc) @ zz)
        gt = np.asarray(jax.vmap(jax.grad(lpz))(Zv)); lt = np.asarray(jax.vmap(lpz)(Zv))
        gs = np.asarray(jax.vmap(jax.grad(value_fn))(Zv)); ls = np.asarray(jax.vmap(value_fn)(Zv))
        cos = np.sum(gs * gt, 1) / np.maximum(np.linalg.norm(gs, axis=1) * np.linalg.norm(gt, axis=1), 1e-300)
        rel = np.linalg.norm(gs - gt, axis=1) / np.maximum(np.linalg.norm(gt, axis=1), 1e-300)
        e = ls - lt; e = e - np.median(e); vv = Xv[:, 0] / float(fs_)
        out = {}
        for nm, m in (("neck", vv < -1), ("bulk", np.abs(vv) <= 1), ("mouth", vv > 1)):
            out[nm] = (float(np.median(cos[m])), float(np.median(rel[m])), float(np.sqrt(np.mean(e[m] ** 2))))
        return out

    if args.ray_train > 0:                  # sec. 102j: dense interior training
        assert have_rays, "--ray-train needs --abub or --rls-budget"
        Zr = rayfill_draw(np.random.default_rng(args.seed + 5_003_000), args.ray_train,
                          smix=(args.ray_s == "mix"))
        lpr = batch(xof(Zr), tag="raytrain")
        relr = np.isfinite(lpr) & (-2.0 * (lpr - bub["abub_lp_star"]) / d
                                   < (polar["D_hi"] if polar is not None else args.abub_dcut))
        Zbub[0] = np.concatenate([Zbub[0], Zr[relr]])
        Ybub[0] = np.concatenate([Ybub[0], lpr[relr]])
        bub.update(raytrain_Z=Zr, raytrain_lp=lpr, raytrain_rel=relr)
        say(f"RAY-TRAIN: {relr.sum()}/{len(relr)} relevant added "
            f"(|z| q10/50/90 {np.array2string(np.quantile(np.linalg.norm(Zr[relr], axis=1), [.1, .5, .9]), precision=1)}; "
            f"x[0] q10/50/90 {np.array2string(np.quantile(xof(Zr[relr])[:, 0], [.1, .5, .9]), precision=2)})")
    if args.oracle_train > 0:
        Xo = T.exact_draws(args.oracle_train, seed=args.seed + 31_337)
        lpo = np.array([T.logpost(x) for x in Xo]); oko = np.isfinite(lpo)
        Zbub[0] = np.concatenate([Zbub[0], z(Xo[oko])]); Ybub[0] = np.concatenate([Ybub[0], lpo[oko]])
        say(f"ORACLE-TRAIN (diagnostic, not counted as calls): {oko.sum()} exact draws added")
    if args.train_npz:
        Bt = np.load(args.train_npz)
        Xx = Bt["X"].astype(float)
        if args.unbounded:
            Xx = T.to_u(Xx)
        if "Y" in Bt.files:                    # values already paid during exploration: never re-evaluate
            lpx = Bt["Y"].astype(float)
        else:
            lpx = np.array([T.logpost(x) for x in Xx])
        okx = np.isfinite(lpx)
        Zbub[0] = np.concatenate([Zbub[0], z(Xx[okx])]); Ybub[0] = np.concatenate([Ybub[0], lpx[okx]])
        calls.add("explore", int(Bt["calls"]))
        if "DX" in Bt.files:                   # the ACTUAL paid FD rows (x, x-direction, d/dt log p)
            DZ[0] = z(Bt["DX"]); DW[0] = Bt["DV"] @ Linv.T; DG[0] = Bt["DG"].astype(float)
            say(f"TRAIN-NPZ: + {len(DG[0])} directional-derivative rows (actual exploration rows)")
        elif "V" in Bt.files:                  # directional FDs already paid at these states
            V_, G_ = Bt["V"][okx], Bt["G"][okx]; kk_ = V_.shape[1]
            DZ[0] = np.repeat(z(Xx[okx]), kk_, axis=0)
            DW[0] = V_.reshape(-1, d) @ Linv.T             # x-direction -> z-direction
            DG[0] = G_.reshape(-1)                         # d/dt log p along it: unchanged
            say(f"TRAIN-NPZ: + {len(DG[0])} directional-derivative rows ({kk_} per state, already paid)")
        say(f"TRAIN-NPZ: {okx.sum()}/{len(Xx)} exploration states added as training rows; "
            f"{int(Bt['calls'])} exploration calls charged")
    fitcurve = {}
    if (args.abub > 0 or args.rls_budget > 0 or args.train_npz) and len(Zbub[0]) and args.fit_converge \
            and not args.oracle_surrogate:          # nothing to fit with the exact oracle
        # sec. 103: fit to HELD-OUT convergence.  Held-out rows are drawn from
        # the rows the loss actually sees (trim survivors + protected rows).
        import dataclasses
        nb = len(Zbub[0])
        Zf = np.concatenate([Zb, Zbub[0]]); Yf = np.concatenate([Yb, Ybub[0]])
        kp = np.concatenate([np.zeros(len(Zb)), np.ones(nb)])
        inloss = (kp > 0) | (Yf >= np.quantile(Yf, spec.trim_q))
        ho = (np.random.default_rng(args.seed + 8_111_000).random(len(Zf)) < args.fit_holdout) & inloss
        tr = ~ho
        sp_ = dataclasses.replace(spec, mlp_steps=args.fit_max, mlp_steps_warm=args.fit_max)
        st_ = dict(best=np.inf, best_s=surr[0], since=0)
        C = {k: [] for k in ("step", "train", "held", "diag")}
        Ztr, Ytr = jnp.asarray(Zf[tr & inloss]), Yf[tr & inloss]
        Zho, Yho = jnp.asarray(Zf[ho]), Yf[ho]
        t0 = time.time()

        def mon(s, step):
            vf = jax.jit(jax.vmap(s.value))
            # MLPSurrogate.value is log p up to a CONSTANT (y_mean is dropped):
            # remove the offset, estimated on train rows only, before the RMSE.
            etr = np.asarray(vf(Ztr)) - Ytr; off = float(np.median(etr))
            rtr = float(np.sqrt(np.mean((etr - off) ** 2)))
            rho = float(np.sqrt(np.mean((np.asarray(vf(Zho)) - Yho - off) ** 2)))
            dg = funnel_diag(s.value)
            for k, v in zip(C, (step, rtr, rho, [dg[r_][i_] for r_ in ("neck", "bulk", "mouth")
                                                  for i_ in range(3)] if dg else [])):
                C[k].append(v)
            if rho < st_["best"] * (1.0 - args.fit_tol):
                st_.update(best=rho, best_s=s, since=0)
            else:
                st_["since"] += 1
            if step % (5 * args.fit_chunk) == 0 or st_["since"] >= args.fit_patience:
                say(f"  FIT {step:5d} steps: train RMSE {rtr:.3f}  held-out {rho:.3f}"
                    + (f"  relerr neck/bulk/mouth {dg['neck'][1]:.3f}/{dg['bulk'][1]:.3f}/{dg['mouth'][1]:.3f}" if dg else ""))
            return st_["since"] >= args.fit_patience

        FIT_SURROGATE(sp_, phi, m, n_poly, jnp.asarray(Zf[tr]), jnp.asarray(Yf[tr]),
                        None, None, None, warm=surr[0],
                        keep=(kp[tr] if args.abub_trim_exempt else None),
                        monitor_every=args.fit_chunk, monitor_fn=mon)
        best, best_s = st_["best"], st_["best_s"]
        surr[0] = best_s
        grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
        fitcurve = {f"fit_{k}": np.asarray(v) for k, v in C.items()}
        say(f"FIT converged: {C['step'][-1]} steps in {time.time()-t0:.0f}s, "
            f"best held-out RMSE {best:.3f} (on {ho.sum()} held-out rows)")
    elif (args.abub > 0 or args.rls_budget > 0 or args.train_npz) and len(Zbub[0]):
        refit(args.ray_fit_steps or None, cold=bool(args.train_npz and args.handoff_cold))
        grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
        if args.coverage_test:
            from scipy.stats import norm as _nrm
            vS = jax.jit(jax.vmap(lambda zz: surr[0].value(zz))); crng = np.random.default_rng(args.seed + 4_242_000)
            def hmc_sur(nch=1024, nsamp=40, L=20):
                Zh = Zbub[0][crng.integers(0, len(Zbub[0]), nch)]; ep = 0.5 / np.sqrt(d); out = []
                for it_ in range(150 + 5 * nsamp):
                    p_ = crng.standard_normal(Zh.shape); Zn = Zh.copy(); g_ = np.asarray(grad_s(jnp.asarray(Zn)))
                    H0 = -np.asarray(vS(jnp.asarray(Zh))) + 0.5 * (p_ * p_).sum(1); pn = p_ + 0.5 * ep * g_
                    for _ in range(L):
                        Zn = Zn + ep * pn; g_ = np.asarray(grad_s(jnp.asarray(Zn))); pn = pn + ep * g_
                    pn = pn - 0.5 * ep * g_; H1 = -np.asarray(vS(jnp.asarray(Zn))) + 0.5 * (pn * pn).sum(1)
                    if bounded:                       # 2026-10-29: the surrogate x prior box (production's own target, sec. 91); unbounded HMC escaped
                        Xn_ = xof(Zn); H1 = np.where(np.all((Xn_ > lo_box) & (Xn_ < hi_box), 1), H1, np.inf)   # along a wall-truncated, non-concave direction (job 60511249)
                    a_ = np.log(crng.random(nch)) < np.where(np.isfinite(H1), H0 - H1, -np.inf); Zh = np.where(a_[:, None], Zn, Zh)
                    if it_ < 150: ep *= np.exp(0.5 * (a_.mean() - 0.7))
                    elif (it_ - 150) % 5 == 0: out.append(Zh.copy())
                return np.concatenate(out)
            Zs_all = hmc_sur(); ls_all = np.asarray(vS(jnp.asarray(Zs_all))); q01_ = np.quantile(ls_all, 0.01); used = 0
            for nT in (512, 2048):
                idx_ = crng.choice(len(Zs_all), nT, replace=False); Zs_ = Zs_all[idx_]; ls_ = ls_all[idx_]
                lp_ = batch(xof(Zs_), tag="coverage"); used += nT
                ok_ = np.isfinite(lp_); lw_ = (lp_ - ls_)[ok_]; inR_ = (ls_ < q01_)[ok_]
                if not ok_.any():                     # 2026-10-29: every surrogate draw outside the true support (job 60511249 crashed here)
                    dec_ = "FAIL"; say(f"COVERAGE n={nT}: 0/{nT} surrogate draws have finite true log p (surrogate mass outside the support) -> FAIL"); break
                w_ = np.exp(lw_ - lw_.max()); w_ /= w_.sum(); tail_ = float(np.sum(w_ * inR_)); ess_ = float(1 / np.sum(w_ * w_))
                se_ = np.sqrt(max(tail_, .01) * (1 - tail_) / max(ess_, 1.0)); z_ = (tail_ - .01) / se_; up_ = tail_ + 1.645 * se_
                dec_ = "FAIL" if (z_ > 3 and ess_ >= 30) else ("PASS" if (up_ < .02 and ess_ >= 100) else "UNPROVEN")
                say(f"COVERAGE n={nT}: tail {tail_:.4f} (null .01) upper95 {up_:.4f} z {z_:.2f} IS ESS {ess_:.0f} -> {dec_}")
                if dec_ != "UNPROVEN": break
                if nT == 512 and ess_ * 4 < 30:       # 2026-10-31: IS ESS grows <= ~linearly in n, so n=2048 cannot reach the
                    say(f"COVERAGE: projected IS ESS at n=2048 ~{ess_ * 4:.0f} < 30 (no decision possible) -> stage skipped")
                    break                             # FAIL (>=30) / PASS (>=100) thresholds; full_fix1 paid 2048 calls for ESS 5
            say(f"COVERAGE RESULT {dec_} ({used} true calls)")
        if args.train_npz and hasattr(T, "exact_draws") and hasattr(T, "logdensity_jax"):
            XH_ = T.exact_draws(5000, seed=20261099); ZH_ = jnp.asarray(z(XH_))
            gt_ = jax.vmap(jax.grad(T.logdensity_jax))(jnp.asarray(XH_)) @ jnp.asarray(Lc)   # z-space
            gs_ = grad_s(ZH_)
            c_ = np.asarray(jnp.sum(gs_ * gt_, 1) / (jnp.linalg.norm(gs_, axis=1) * jnp.linalg.norm(gt_, axis=1)))
            r_ = np.asarray(jnp.linalg.norm(gs_ - gt_, axis=1) / jnp.linalg.norm(gt_, axis=1))
            say(f"HANDOFF FORCE (5000 exact draws, z-space): cos med {np.median(c_):.3f} frac<0.5 "
                f"{np.mean(c_ < .5):.3f} rel med {np.median(r_):.3f} p95 {np.percentile(r_, 95):.2f} "
                f"p99 {np.percentile(r_, 99):.2f}")
            if args.handoff_min_cos > 0 and np.median(c_) < args.handoff_min_cos:
                say(f"HANDOFF GATE: median cos {np.median(c_):.3f} < {args.handoff_min_cos} -- stopping "
                    f"before tempering; N_true {calls.n} {calls.by}")
                np.savez(f"{args.out}_handoff_gate.npz", cos=c_, rel=r_, N_true=calls.n)
                pool.close(); return
    bub.update(fitcurve)

    flow_init = None
    if args.flow_rounds > 0:
        # ---- sec. 119: flow-latent rays (see --flow-rounds) ------------------------------
        import torch
        from pocomc.flow import Flow
        torch.set_num_threads(1); torch.manual_seed(args.seed + 77)
        fg = np.random.default_rng(args.seed + 9_101_000)
        D_band = polar["D_hi"] if polar is not None else cut
        RK = np.sqrt(d) * np.array([0.3, 0.6, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0])  # latent radii
        for rnd in range(args.flow_rounds):
            # (a) surrogate-only Metropolis-adjusted sampling: no true calls
            Db = -2.0 * (Ybub[0] - lp_star) / d
            pool_z = Zbub[0][Db <= D_band]
            Zs = pool_z[fg.integers(0, len(pool_z), 512)].copy()
            sv = jax.jit(jax.vmap(lambda zz: surr[0].value(zz)))
            lsv = np.asarray(sv(jnp.asarray(Zs))); e_ = 0.5 / np.sqrt(d); keep_s = []
            ig = generate_isokinetic_integrator([0.5, 1.0, 0.5])(lambda zz: surr[0].value(zz), 1.0)
            stp = jax.jit(jax.vmap(lambda st, e: ig(st, e), in_axes=(0, None)))
            for tt in range(150):
                u = fg.standard_normal(Zs.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
                st = IntegratorState(jnp.asarray(Zs), jnp.asarray(u), jnp.asarray(lsv), grad_s(jnp.asarray(Zs)))
                ke = jnp.zeros(len(Zs))
                for _ in range(args.steps_per_sample):
                    st, dk = stp(st, e_); ke = ke + dk
                Zn = np.asarray(st.position); ln = np.asarray(sv(jnp.asarray(Zn)))
                dl = ln - lsv - np.asarray(ke)
                acc_ = np.log(fg.random(len(Zs))) < np.where(np.isfinite(dl), dl, -np.inf)
                Zs = np.where(acc_[:, None], Zn, Zs); lsv = np.where(acc_, ln, lsv)
                if tt < 50:
                    e_ *= float(np.clip(np.exp(acc_.mean() - 0.7), 0.7, 1.4))
                else:
                    keep_s.append(Zs.copy())
            Zsamp = np.concatenate(keep_s)[fg.permutation(len(keep_s) * len(Zs))[:8192]]
            # (b) pocoMC's flow, pocoMC's default training configuration
            fl = Flow(d, flow="nsf6")
            fl.fit(torch.as_tensor(Zsamp, dtype=torch.float32), validation_split=0.5, epochs=5000,
                   batch_size=int(min(len(Zsamp) // 2, 512)), patience=int(d), learning_rate=1e-3,
                   annealing=False, gaussian_scale=None, laplace_scale=None, noise=None,
                   shuffle=True, clip_grad_norm=1.0, verbose=0)

            def to_z(V):
                with torch.no_grad():
                    zt, ldj = fl.inverse(torch.as_tensor(np.asarray(V), dtype=torch.float32))
                return zt.numpy().astype(float), ldj.numpy().astype(float)
            # (c) latent rays: true log p on a radial grid per ray
            Ul = fg.standard_normal((args.flow_rays, d)); Ul /= np.linalg.norm(Ul, axis=1, keepdims=True)
            Vg = (RK[None, :, None] * Ul[:, None, :]).reshape(-1, d)
            Zg, _ = to_z(Vg)
            lg = batch(xof(Zg), tag="flowray").reshape(args.flow_rays, len(RK))
            Dgr = np.where(np.isfinite(lg), -2.0 * (lg - lp_star) / d, 1e6)
            okg = np.isfinite(lg).reshape(-1)
            Zbub[0] = np.concatenate([Zbub[0], Zg[okg]]); Ybub[0] = np.concatenate([Ybub[0], lg.reshape(-1)[okg]])
            # (d) latent polar quadrature: log q_j(R) = log p(z(Ru)) + log|dz/dv| + (d-1) log R
            Rf = np.linspace(0.05, RK[-1], 120)
            Vf = (Rf[None, :, None] * Ul[:, None, :]).reshape(-1, d)
            _, ldjf = to_z(Vf); ldjf = ldjf.reshape(args.flow_rays, len(Rf))
            lq = np.empty((args.flow_rays, len(Rf))); Df = np.empty_like(lq)
            for j in range(args.flow_rays):
                Df[j] = np.interp(Rf ** 2, np.concatenate([[0.0], RK ** 2]),
                                  np.concatenate([[0.0], np.maximum.accumulate(Dgr[j])]))
                lq[j] = -(d / 2.0) * Df[j] + ldjf[j] + (d - 1) * np.log(Rf)
            lm = np.logaddexp.reduce(lq, axis=1); wr = np.exp(lm - lm.max()); wr /= wr.sum()
            pj = np.exp(lq - lq.max(1, keepdims=True)); pj /= pj.sum(1, keepdims=True)
            jj = fg.choice(args.flow_rays, 20000, p=wr)
            Dest = Df[jj, [fg.choice(len(Rf), p=pj[j]) for j in jj]]
            D_band = float(np.quantile(Dest, 0.995))
            # (e) fill: ray uniform (diversity), radius from q_j, TRUE evaluation, band filter
            jf = fg.integers(0, args.flow_rays, args.flow_fill)
            Rs = np.array([Rf[fg.choice(len(Rf), p=pj[j])] for j in jf]) * (1 + 0.02 * fg.standard_normal(args.flow_fill))
            Zfill, _ = to_z(Rs[:, None] * Ul[jf])
            lf = batch(xof(Zfill), tag="flowfill")
            Dfl = np.where(np.isfinite(lf), -2.0 * (lf - lp_star) / d, np.inf)
            relf = Dfl <= D_band
            Zbub[0] = np.concatenate([Zbub[0], Zfill[relf]]); Ybub[0] = np.concatenate([Ybub[0], lf[relf]])
            keepb = (-2.0 * (Ybub[0] - lp_star) / d) <= D_band            # band-filter everything
            Zbub[0], Ybub[0] = Zbub[0][keepb], Ybub[0][keepb]
            flow_init = Zfill[relf]
            refit(args.ray_fit_steps or None); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            say(f"FLOW round {rnd}: surrogate-sample eps {e_:.3g}; flow fit on {len(Zsamp)}; "
                f"latent-ray mass n_eff {1/np.sum(wr**2):.0f}/{args.flow_rays}; D band q50/99.5 "
                f"{np.quantile(Dest, .5):.2f}/{D_band:.2f}; fill {relf.sum()}/{len(relf)} kept; "
                f"|z| fill q50/90/max {np.array2string(np.quantile(np.linalg.norm(Zfill[relf], axis=1), [.5, .9, 1.]), precision=1)}; "
                f"N_true {calls.n}")

    # ---- 4. phase 1: UNADJUSTED, whitened, surrogate force ---------------
    Zc = z(Xe[ok]); nchain = len(Zc)
    if args.phase2_init == "rayfill":
        assert have_rays, "--phase2-init rayfill needs --abub or --rls-budget"
        Zc = rayfill_draw(np.random.default_rng(args.seed + 3_571_000), nchain)
        if args.rls_branch > 0 and "branch_rel" in bub and bub["branch_rel"].any():
            nb_ = int(round(args.branch_init_frac * nchain))           # sec. 113: start some
            gb_ = np.random.default_rng(args.seed + 3_572_000)         # chains in the arms
            Zrel_ = bub["branch_Z"][bub["branch_rel"]]
            Zc[:nb_] = Zrel_[gb_.integers(0, len(Zrel_), nb_)]
            say(f"  {nb_} of {nchain} phase-2 chains start at relevant branch points")
        if flow_init is not None and len(flow_init):            # sec. 119: start on the
            Zc = flow_init[np.random.default_rng(args.seed + 3_573_000).integers(0, len(flow_init), nchain)]
            say(f"  phase-2 init from the last flow round's typical fill points")   # curved fill
        rr = np.linalg.norm(Zc, axis=1)
        say(f"PHASE-2 INIT rayfill: {nchain} particles from {len(bub['abub_branch_R'])} branches; "
            f"|z| q10/50/90 {np.array2string(np.quantile(rr, [.1, .5, .9]), precision=1)}; "
            f"x[0] q10/50/90 {np.array2string(np.quantile(xof(Zc)[:, 0], [.1, .5, .9]), precision=2)}")
    bub["init_positions"] = xof(Zc)                    # before phase 1
    eps = 0.5 / np.sqrt(d)
    p1_pos, p1_lp, p1_eps_h, p1_ee = [], [], [], []
    lp_cur = None
    integ = generate_isokinetic_integrator([0.5, 1.0, 0.5])(
        lambda zz: surr[0].value(zz), 1.0)
    step = jax.jit(jax.vmap(lambda st: integ(st, eps)))

    def rebuild_step(eps):
        ig = generate_isokinetic_integrator([0.5, 1.0, 0.5])(
            lambda zz: surr[0].value(zz), 1.0)
        return jax.jit(jax.vmap(lambda st: ig(st, eps)))

    if args.T1 > 0 and args.p1_true_every > 0:
        # LAPS's original phase 1: unadjusted dynamics, step size updated EVERY
        # step by the energy-error rule.  The only change from the paper is
        # WHICH energy the rule reads: with --eevpd-source true it reads the
        # TRUE density, evaluated every --p1-true-every steps, instead of the
        # surrogate's own (self-consistent, hence blind) energy.  That true
        # call is paid anyway, so it also feeds the training buffer every step.
        Xc = xof(Zc); Zc = z(Xc)
        lp_cur = Ye[ok].copy()          # already paid for: the initial ensemble
        ke_acc = np.zeros(nchain)       # kinetic change since the last TRUE eval
        say(f"phase 1: UNADJUSTED, {args.T1} steps, eps rule '{args.p1_eps}' "
            f"(EEVPD from {args.eevpd_source}), true logp every "
            f"{args.p1_true_every} step(s)")
        for t in range(args.T1):
            u = rng.standard_normal((nchain, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
            st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                                 jax.vmap(surr[0].value)(jnp.asarray(Zc)),
                                 grad_s(jnp.asarray(Zc)))
            lp_s_cur = np.asarray(st.logdensity)
            gcur = np.asarray(grad_s(jnp.asarray(Zc)))
            # equipartition-diagonal bias, PSEUDOCODE.md:118/126 (bias_type=3)
            equi = float(np.mean((1.0 - (-Zc * gcur).mean(0)) ** 2))
            ke = jnp.zeros(nchain)
            for _ in range(args.p1_steps):
                st, dk = step(st); ke = ke + dk
            Zp = np.asarray(st.position); Xp = xof(Zp); ke_np = np.asarray(ke)
            ds = np.asarray(st.logdensity) - lp_s_cur - ke_np      # surrogate energy err
            ke_acc = ke_acc + ke_np      # spans the interval since the last true eval
            want_true = ((t + 1) % args.p1_true_every) == 0
            fs = np.isfinite(ds)
            eevpd_s = float(ds[fs].var() / d) if fs.any() else np.inf
            if want_true:
                lp_new = batch(Xp, tag="p1true")
                # TRUE energy error over the SAME interval ke_acc covers, so
                # this stays correct when --p1-true-every > 1.
                dt = lp_new - lp_cur - ke_acc
                ft = np.isfinite(dt)
                eevpd_t = float(dt[ft].var() / d) if ft.any() else np.inf
            else:
                lp_new, dt, ft = None, None, fs
                eevpd_t = np.nan          # not measured on this step

            # UNADJUSTED: the ensemble always advances.  The only guard is that
            # a chain whose TRUE density is non-finite is held at its previous
            # position -- it has left the support, and letting it run poisons
            # both the metric and the training buffer.  This is not an MH step.
            if want_true:
                okc = np.isfinite(lp_new)
                Xc = np.where(okc[:, None], Xp, Xc)
                lp_cur = np.where(okc, lp_new, lp_cur)
                ke_acc = np.zeros(nchain)          # interval closed
                n_out = int((~okc).sum())
            else:
                Xc = Xp                            # lp_cur is stale until the next eval
                n_out = -1
            Zc = z(Xc)

            # ---- LAPS step-size rule, applied at EVERY step ----------------
            if args.p1_eps == "eevpd":
                ee = eevpd_s
                if args.eevpd_source == "true" and np.isfinite(eevpd_t):
                    ee = eevpd_t
                wanted = args.eevpd_C * max(equi, 1e-12) ** 0.375
                f = float(np.clip((wanted / max(ee, 1e-300)) ** (1.0 / 6.0), 0.3, 3.0))
                # nan_reject (PSEUDOCODE.md:163).  In LAPS this catches the
                # INTEGRATOR blowing up numerically.  It must NOT catch a chain
                # that merely stepped outside the hard prior box: with
                # --unbounded 0 the parameters are bounded but UNCLIPPED, so
                # lp_new = -inf there is routine and correct (sec. 91) -- 14% of
                # chains were already outside after 30 steps in arm 9.  Those
                # chains are excluded from the EEVPD variance by the ft mask and
                # held at their previous position by the support guard, so
                # halving eps on top of that is double-counting.  Firing on them
                # left the controller bouncing between 0.5 and the 3x clip and
                # never converging (smoke 58450532).  Fire only on a genuine
                # numerical failure: non-finite position or surrogate energy.
                if (not np.all(np.isfinite(Zp))) or (not fs.all()):
                    f = 0.5
                eps = float(np.clip(eps * f, 1e-6, 1e3))
                step = rebuild_step(eps)

            p1_eps_h.append(eps); p1_ee.append((eevpd_s, eevpd_t, equi, n_out))
            if args.store_all:
                p1_pos.append(Xc.copy())
                p1_lp.append(np.asarray(lp_cur).copy() if want_true
                             else np.full(nchain, np.nan))
            if want_true:                                  # harvest: call is paid
                gl = np.isfinite(lp_cur)
                Zb = np.concatenate([Zb, Zc[gl]]); Yb = np.concatenate([Yb, lp_cur[gl]])
                n_post[0] += int(gl.sum())
                if len(Zb) > spec.max_points:
                    Zb = Zb[-spec.max_points:]; Yb = Yb[-spec.max_points:]
                    n_laplace[0] = max(0, n_laplace[0] - (len(Zb) - spec.max_points))
            if (t + 1) % args.refit_every == 0:
                refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
                step = rebuild_step(eps)
            say(f"p1 {t:3d}: eps {eps:.4g} -2logp/d "
                f"{np.median(-2*lp_cur[np.isfinite(lp_cur)])/d:.3f}"
                f"{'' if want_true else ' (stale)'} "
                f"EEVPD surr {eevpd_s:.3g} true {eevpd_t:.3g} equi {equi:.3g} "
                f"out {n_out}/{nchain} N_true {calls.n}")
    elif args.T1 > 0:
        # --- original arm 1-9 path: unadjusted, harvest per BLOCK, eps fixed --
        per = max(args.T1 // max(args.blocks1, 1), 1)
        for b in range(args.blocks1):
            u = rng.standard_normal((nchain, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
            st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                                 jax.vmap(surr[0].value)(jnp.asarray(Zc)),
                                 grad_s(jnp.asarray(Zc)))
            for _ in range(per):
                st, _ = step(st)
                if args.store_all:
                    p1_pos.append(xof(np.asarray(st.position)))
            Zc = np.asarray(st.position)
            Xc = xof(Zc); Zc = z(Xc)
            Yc = batch(Xc, tag="harvest")
            good = np.isfinite(Yc)
            Zb = np.concatenate([Zb, Zc[good]]); Yb = np.concatenate([Yb, Yc[good]])
            n_post[0] += int(good.sum())
            say(f"phase1 block {b}: {per} steps, -2logp/d med {np.median(-2*Yc[good])/d:.2f}")
            refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            step = rebuild_step(eps)

    # ---- 5. phase 2: Metropolis-adjusted, TRUE target at endpoints only --
    Xc = xof(Zc); Zc = z(Xc)
    bub["p2start_positions"] = Xc.copy()              # after phase 1
    if lp_cur is None:              # adjusted phase 1 already holds the true logp
        lp_cur = batch(Xc, tag="mh")
    bad = ~np.isfinite(lp_cur)
    if bad.any():
        Xc[bad] = Xc[~bad][rng.integers(0, (~bad).sum(), bad.sum())]
        Zc = z(Xc); lp_cur = batch(Xc, tag="mh")
    # ---- phase-2 step size (controller defined at module level) ------------
    # smoke 58450801: phase 1 converged to eps 1.307 (right for ONE integrator
    # step); inherited into phase 2's TEN-step trajectories, tx 0 accepted
    # 0.000 of 64 chains and the bisection needed 3 transitions of a FROZEN
    # ensemble to walk back into range -- which would feed the metric update at
    # tx 6 four transitions of history in which nothing moved.
    if args.p2_eps_init == "fresh" and abs(eps - 0.5 / np.sqrt(d)) > 1e-12:
        say(f"  phase-2 eps reset {eps:.4g} -> {0.5/np.sqrt(d):.4g} "
            f"(phase 1 tuned for {args.p1_steps} step(s), phase 2 uses "
            f"{args.steps_per_sample})")
        eps = 0.5 / np.sqrt(d)
        step = rebuild_step(eps)
    upd_eps = make_eps_controller(args.eps_controller, say, "p2", args.acc_target)
    if args.eps_init > 0:
        say(f"  phase-2 eps set to --eps-init {args.eps_init:.4g} (was {eps:.4g})"); eps = float(args.eps_init)

    def force_diag(tag):
        """sec. 102j: surrogate vs ANALYTIC funnel on fixed exact draws (free)."""
        if args.force_diag <= 0 or not args.target.startswith("funnel:"):
            return {}
        assert not args.unbounded, "--force-diag assumes --unbounded 0"
        import targets2
        _, fd_, fs_ = args.target.split(":")
        TF = targets2.Funnel(d=int(fd_), sigma_v=float(fs_), n_truth=10)
        Xv = TF.exact_draws(args.force_diag, seed=424242)
        Zv = jnp.asarray(z(Xv))
        lpz = lambda zz: TF.logdensity(jnp.asarray(xm) + jnp.asarray(Lc) @ zz)
        gt = np.asarray(jax.vmap(jax.grad(lpz))(Zv)); lt = np.asarray(jax.vmap(lpz)(Zv))
        gs = np.asarray(grad_s(Zv)); ls = np.asarray(jax.vmap(surr[0].value)(Zv))
        nt, ns = np.linalg.norm(gt, axis=1), np.linalg.norm(gs, axis=1)
        cos = np.sum(gs * gt, 1) / np.maximum(nt * ns, 1e-300)
        rel = np.linalg.norm(gs - gt, axis=1) / np.maximum(nt, 1e-300)
        e = ls - lt; e = e - np.median(e)                 # log p known up to a constant
        vv = Xv[:, 0] / float(fs_)
        msg = []
        for nm, m in (("neck v<-1", vv < -1), ("bulk", np.abs(vv) <= 1), ("mouth v>1", vv > 1), ("all", vv == vv)):
            msg.append(f"{nm}: cos {np.median(cos[m]):.3f} relerr {np.median(rel[m]):.3f} "
                       f"logp-rmse {np.sqrt(np.mean(e[m] ** 2)):.3f}")
        say(f"FORCE-DIAG {tag}: " + " | ".join(msg))
        return {f"diag_{tag}_cos": cos, f"diag_{tag}_rel": rel, f"diag_{tag}_e": e,
                f"diag_{tag}_v": vv}
    diag = force_diag("start")
    if args.dump_surrogate:
        import pickle
        with open(args.dump_surrogate, "wb") as fh:
            pickle.dump(dict(surr=jax.tree_util.tree_map(
                                 lambda a: np.asarray(a) if hasattr(a, "shape") else a, surr[0]),
                             xm=np.asarray(xm), Lc=np.asarray(Lc), Zc=np.asarray(Zc),
                             Xc=np.asarray(Xc), lp_cur=np.asarray(lp_cur), eps=eps,
                             target=args.target, seed=args.seed), fh)
        say(f"  SURROGATE DUMPED to {args.dump_surrogate}")
    # ---- 4b. tempered exploration rungs (sec. 112; --temper-ladder) ---------
    def _rungs():
        """fixed ladder, or the adaptive SMC schedule (sec. 114), yielding (T, ntx)."""
        for r in [r for r in args.temper_ladder.split(",") if r.strip()]:
            yield float(r.split(":")[0]), int(r.split(":")[1])
        if args.temper_adaptive:
            beta = 1.0 / (args.temper_T0 if args.temper_T0 > 0 else args.abub_dcut)
            while True:
                yield 1.0 / beta, args.temper_ntx
                if args.temper_corr > 0 and not rung_ok[0] and first_rung[0] \
                        and 2.0 / beta <= args.temper_Tmax:
                    say(f"  TEMPER T {1/beta:.3g} did not decorrelate in {args.temper_maxtx} tx -> T {2/beta:.3g}")
                    beta *= 0.5
                    continue
                first_rung[0] = False
                lp_ = np.where(np.isfinite(lp_now[0]), lp_now[0], -np.inf)
                def ess(db):
                    lw = db * lp_; lw = lw - lw.max(); w = np.exp(lw)
                    return w.sum() ** 2 / (w * w).sum() / len(w), w
                if ess(1.0 - beta)[0] >= args.temper_ess:
                    nb_ = 1.0
                else:
                    lo_, hi_ = 0.0, 1.0 - beta
                    for _ in range(40):
                        mid_ = 0.5 * (lo_ + hi_)
                        lo_, hi_ = (mid_, hi_) if ess(mid_)[0] >= args.temper_ess else (lo_, mid_)
                    nb_ = beta + lo_
                _, w = ess(nb_ - beta)
                if nb_ - beta > 1e-12:                                 # SMC resample (free); beta 1 -> 1 is a no-op
                    idx = rng.choice(len(w), len(w), p=w / w.sum())    # (resampling equal weights only duplicates chains)
                else:
                    idx = np.arange(len(w))
                resample[0] = idx
                say(f"  TEMPER beta {beta:.4f} -> {nb_:.4f} (T {1/beta:.3g} -> {1/nb_:.3g}), "
                    f"ESS {ess(nb_ - beta)[0]:.2f}, {len(np.unique(idx))} unique after resampling")
                if nb_ >= 1.0 - 1e-9:
                    return
                beta = nb_
    lp_now, resample, tx_tempered = [None], [None], [0]
    temper_pts, temper_T, rung_diag = [], [], []
    if args.temper_adaptive and args.temper_T0_auto:
        lpa = np.where(np.isfinite(lp_cur), lp_cur, -np.inf); Tc = args.temper_T0 or 16.0
        while True:
            lw = lpa / Tc; lw = lw - lw.max(); w0 = np.exp(lw)
            e0 = w0.sum() ** 2 / (w0 * w0).sum() / len(w0)
            say(f"  T0-AUTO: T={Tc:g} ESS/N={e0:.3f} (need >= {args.temper_ess})")
            if e0 >= args.temper_ess or Tc >= args.temper_Tmax:
                break
            Tc *= 2.0
        args.temper_T0 = Tc
        resample[0] = rng.choice(len(w0), len(w0), p=w0 / w0.sum())
        say(f"T0-AUTO chose T0={Tc:g} (ESS/N {e0:.3f}); initial resampling with p^(1/T0) weights, "
            f"{len(np.unique(resample[0]))} unique")
    hold_ok = args.train_npz and hasattr(T, "exact_draws") and hasattr(T, "logdensity_jax")
    if hold_ok:
        XHr_ = T.exact_draws(2000, seed=20261098)
        GHr_ = jax.vmap(jax.grad(T.logdensity_jax))(jnp.asarray(XHr_))
    def hold_force():
        if not hold_ok:
            return np.nan, np.nan, np.nan
        gs_ = grad_s(jnp.asarray(z(XHr_))); gt_ = GHr_ @ jnp.asarray(Lc)
        c_ = np.asarray(jnp.sum(gs_ * gt_, 1) / (jnp.linalg.norm(gs_, axis=1) * jnp.linalg.norm(gt_, axis=1)))
        r_ = np.asarray(jnp.linalg.norm(gs_ - gt_, axis=1) / jnp.linalg.norm(gt_, axis=1))
        return float(np.median(c_)), float(np.mean(c_ < .5)), float(np.percentile(r_, 95))
    rung_ok, first_rung = [True], [True]
    skip_first = [False]
    if args.temper_adaptive and args.t0_pilot:
        # ---- automatic T0 (pilots) + explicit burn-in at T0 --------------------------------
        def adj_tx(Tt, eps_, upd_, tag, cnt):
            """one adjusted-MCLMC transition at temperature Tt; harvests the endpoint; refit cadence"""
            nonlocal Xc, Zc, lp_cur, Zb, Yb, grad_s
            ig = generate_isokinetic_integrator([0.5, 1.0, 0.5])(lambda zz: surr[0].value(zz) / Tt, 1.0)
            stp = jax.jit(jax.vmap(lambda st, e: ig(st, e), in_axes=(0, None)))
            u = rng.standard_normal((len(Zc), d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
            st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                                 jax.vmap(surr[0].value)(jnp.asarray(Zc)) / Tt, grad_s(jnp.asarray(Zc)) / Tt)
            ke = jnp.zeros(len(Zc))
            for _ in range(args.steps_per_sample):
                st, dk = stp(st, eps_); ke = ke + dk
            Zp = np.asarray(st.position); Xp = xof(Zp)
            lp_new = batch(Xp, tag=tag)
            temper_pts.append(Xp.copy()); temper_T.append(Tt)
            delta = (lp_new - lp_cur) / Tt - np.asarray(ke)
            a_ = np.log(rng.random(len(Zc))) < np.where(np.isfinite(delta), delta, -np.inf)
            Zold = Zc.copy()
            Xc = np.where(a_[:, None], Xp, Xc); Zc = z(Xc); lp_cur = np.where(a_, lp_new, lp_cur)
            eps_ = upd_(eps_, float(a_.mean()))
            gl = np.isfinite(lp_new)
            Zb = np.concatenate([Zb, z(Xp[gl])]); Yb = np.concatenate([Yb, lp_new[gl]])
            if len(Zb) > spec.max_points:
                Zb = Zb[-spec.max_points:]; Yb = Yb[-spec.max_points:]
            if (cnt + 1) % args.refit_every == 0:
                refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            tx_tempered[0] += 1
            return eps_, float(a_.mean()), np.linalg.norm(Zc - Zold, axis=1)

        def anova_F(q, g):
            m_ = q.mean(); G = g.max() + 1
            B = sum((g == k).sum() * (q[g == k].mean() - m_) ** 2 for k in range(G)) / (G - 1)
            W = sum(((q[g == k] - q[g == k].mean()) ** 2).sum() for k in range(G)) / (len(q) - G)
            return B / max(W, 1e-300)

        from scipy.stats import f as _fdist
        lp0 = np.where(np.isfinite(lp_cur), lp_cur, np.nanmin(lp_cur[np.isfinite(lp_cur)]))
        gE = np.digitize(-lp0, np.quantile(-lp0, [.25, .5, .75]))           # initial-energy quartiles
        ev0, Ev0 = np.linalg.eigh(np.cov(Zc.T)); pc0 = Zc @ Ev0[:, -1]
        gS = np.digitize(pc0, np.quantile(pc0, [.25, .5, .75]))             # spatial quartiles (main axis)
        cnt, Tc, n0_calls = 0, 1.0, calls.n
        while True:                                                         # pilots: T = 1, 2, 4, ...
            upd_p = make_eps_controller(args.eps_controller, say, f"pilot{Tc:g}")
            eps_p, accs, mov = 0.5 / np.sqrt(d), [], []
            for t in range(args.t0_pilot_ntx):
                eps_p, acc_, dz_ = adj_tx(Tc, eps_p, upd_p, "pilot", cnt); cnt += 1
                accs.append(acc_); mov.append(float(np.median(dz_)))
            Ltraj = eps_p * args.steps_per_sample; accm = float(np.mean(accs[-5:]))
            healthy = accm >= 0.6 and Ltraj >= 1.0
            say(f"T0-PILOT T={Tc:g}: eps {eps_p:.4g} (trajectory {Ltraj:.2f} whitened sd), acc(last 5) {accm:.3f}, "
                f"median per-tx move {np.median(mov):.3f} -> {'HEALTHY' if healthy else 'not healthy'}; N_true {calls.n}")
            if healthy or Tc >= args.temper_Tmax:
                break
            Tc *= 2.0
        T0c = Tc; args.temper_T0 = T0c; pilot_calls = calls.n - n0_calls
        say(f"T0-PILOT chose T0={T0c:g} after {cnt} pilot transitions ({pilot_calls} calls)")
        # burn-in at T0 until the initial-energy and spatial groups are indistinguishable
        # (--t0-burn-max 0: no explicit burn-in; adaptive cooling starts at T0 with a normal first rung)
        Fcrit = _fdist.ppf(1 - 0.01 / (2 * (d + 1)), 3, len(Zc) - 4); streak, nb, n1_calls = 0, 0, calls.n
        while args.t0_burn_max > 0:
            eps_p, acc_, dz_ = adj_tx(T0c, eps_p, upd_p, "burnin", cnt); cnt += 1; nb += 1
            if nb >= 10 and nb % 5 == 0:
                Fs = [anova_F(q, g) for g in (gE, gS) for q in [-lp_cur / T0c] + [Zc[:, j] for j in range(d)]]
                Fmax = max(Fs); streak = streak + 1 if Fmax < Fcrit else 0
                say(f"  BURN-IN T0={T0c:g} tx {nb}: eps {eps_p:.4g} acc {acc_:.3f}; max group F {Fmax:.2f} "
                    f"(energy: E-groups {Fs[0]:.2f}, S-groups {Fs[d + 1]:.2f}; crit {Fcrit:.2f}); streak {streak}")
                if streak >= 2 or nb >= args.t0_burn_max:
                    break
        say(f"BURN-IN done at T0={T0c:g}: {nb} transitions, {calls.n - n1_calls} calls, "
            f"{'CONVERGED' if streak >= 2 else 'hit the cap'}; particles now treated as pi_T0")
        bub.update(t0_auto=T0c, t0_pilot_calls=pilot_calls, t0_burnin_tx=nb, t0_burnin_calls=calls.n - n1_calls)
        lp_now[0] = lp_cur; eps = eps_p
        skip_first[0] = args.t0_burn_max > 0 or (args.t0_skip_rung1 and T0c == 1.0)   # else a normal first rung
    for Tt, ntx in _rungs():
        if resample[0] is not None:                      # apply the SMC resampling
            Xc, lp_cur = Xc[resample[0]], lp_cur[resample[0]]; Zc = z(Xc); resample[0] = None
        upd_t = make_eps_controller(args.eps_controller, say, f"T{Tt:g}", args.acc_target)
        integ_t = lambda e, T_=Tt: jax.jit(jax.vmap(lambda st: generate_isokinetic_integrator(
            [0.5, 1.0, 0.5])(lambda zz: surr[0].value(zz) / T_, 1.0)(st, e)))
        step_t = integ_t(eps)
        Z0r = Zc.copy(); rung_ok[0] = args.temper_corr <= 0
        a = np.array([np.nan])
        if skip_first[0]:                                # burn-in already equilibrated at T0
            ntx = 0; skip_first[0] = False
        for t in range(args.temper_maxtx if args.temper_corr > 0 else ntx):
            u = rng.standard_normal((len(Zc), d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
            st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                                 jax.vmap(surr[0].value)(jnp.asarray(Zc)) / Tt,
                                 grad_s(jnp.asarray(Zc)) / Tt)
            ke = jnp.zeros(len(Zc))
            for _ in range(args.steps_per_sample):
                st, dk = step_t(st); ke = ke + dk
            Zp = np.asarray(st.position); Xp = xof(Zp)
            lp_new = batch(Xp, tag="temper")
            temper_pts.append(Xp.copy()); temper_T.append(Tt)
            delta = (lp_new - lp_cur) / Tt - np.asarray(ke)
            a = np.log(rng.random(len(Zc))) < np.where(np.isfinite(delta), delta, -np.inf)
            Xc = np.where(a[:, None], Xp, Xc); Zc = z(Xc)
            lp_cur = np.where(a, lp_new, lp_cur)
            eps = upd_t(eps, float(a.mean())); step_t = integ_t(eps)
            gl = np.isfinite(lp_new)                       # harvest EVERY paid endpoint
            Zb = np.concatenate([Zb, z(Xp[gl])]); Yb = np.concatenate([Yb, lp_new[gl]])
            n_post[0] += int(gl.sum())
            if len(Zb) > spec.max_points:
                Zb = Zb[-spec.max_points:]; Yb = Yb[-spec.max_points:]
                n_laplace[0] = max(0, n_laplace[0] - (len(Zb) - spec.max_points))
            if (t + 1) % args.refit_every == 0:
                refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            lp_now[0] = lp_cur; tx_tempered[0] += 1
            cr = np.nan
            if args.temper_corr > 0:
                a0 = Z0r - Z0r.mean(0); a1 = Zc - Zc.mean(0)
                cr = float(np.mean(np.sum(a0 * a1, 0) / np.sqrt(np.sum(a0**2, 0) * np.sum(a1**2, 0) + 1e-300)))
            say(f"T={Tt:g} tx {t:3d}: acc {a.mean():.3f} eps {eps:.4g} "
                f"-2logp/d {np.median(-2*lp_cur)/d:.3f} corr {cr:.3f} N_true {calls.n}")
            if args.temper_corr > 0 and cr < args.temper_corr:
                rung_ok[0] = True
                break
        step = rebuild_step(eps)
        hc = hold_force(); rung_diag.append((Tt, eps, float(a.mean()), *hc))
        say(f"  RUNG T={Tt:g} end: eps {eps:.4g} acc {a.mean():.3f}; held-out force cos med {hc[0]:.3f} "
            f"frac<0.5 {hc[1]:.3f} rel p95 {hc[2]:.2f}")
    if temper_pts:
        bub.update(temper_pts=np.concatenate(temper_pts), temper_T=np.repeat(temper_T, len(temper_pts[0])),
                   rung_diag=np.array(rung_diag))
    if resample[0] is not None:                          # final resampling at beta = 1
        Xc, lp_cur = Xc[resample[0]], lp_cur[resample[0]]; Zc = z(Xc); resample[0] = None
    n_tx_main = args.transitions - (tx_tempered[0] if (args.temper_adaptive and args.temper_corr <= 0) else 0)
    if args.temper_adaptive:
        say(f"TEMPER done: {tx_tempered[0]} tempered transitions; T=1 phase gets {n_tx_main}")
    if os.environ.get("GFL_DIAG_P2_START"):              # 2026-10-29 DIAGNOSTIC ONLY (kernel-validity test): production starts from draws in
        _dX = np.load(os.environ["GFL_DIAG_P2_START"])["X"]   # this file (e.g. exact reference draws) instead of the hand-off population
        Xc = _dX[np.random.default_rng(args.seed + 99).choice(len(_dX), len(Xc), replace=False)]; Zc = z(Xc)
        lp_cur = batch(Xc, tag="diagstart"); say(f"DIAG: production start = {len(Xc)} draws from {os.environ['GFL_DIAG_P2_START']}")
    chain, acc_hist, eps_hist = [], [], []
    p2_pos, p2_lp = [], []
    hist_z, metric_done = [], [False]
    if args.t1_cycles > 0:
        # ---- sec. 122: segments at T=1 + ESS heat/cool excursions between them -----------
        def move(Tt, ntx, collect):
            nonlocal Xc, Zc, lp_cur, eps, Zb, Yb, grad_s
            upd = make_eps_controller(args.eps_controller, say, f"c{Tt:g}")
            ig = generate_isokinetic_integrator([0.5, 1.0, 0.5])(lambda zz: surr[0].value(zz) / Tt, 1.0)
            stp = jax.jit(jax.vmap(lambda st, e: ig(st, e), in_axes=(0, None)))
            for t in range(ntx):
                u = rng.standard_normal((len(Zc), d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
                st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                                     jax.vmap(surr[0].value)(jnp.asarray(Zc)) / Tt, grad_s(jnp.asarray(Zc)) / Tt)
                ke = jnp.zeros(len(Zc))
                for _ in range(args.steps_per_sample):
                    st, dk = stp(st, eps); ke = ke + dk
                Zp = np.asarray(st.position); Xp = xof(Zp)
                lp_new = batch(Xp, tag="mh" if collect else "temper")
                delta = (lp_new - lp_cur) / Tt - np.asarray(ke)
                a = np.log(rng.random(len(Zc))) < np.where(np.isfinite(delta), delta, -np.inf)
                Xc = np.where(a[:, None], Xp, Xc); Zc = z(Xc); lp_cur = np.where(a, lp_new, lp_cur)
                eps = upd(eps, float(a.mean()))
                if collect:
                    chain.append(Xc.copy()); acc_hist.append(float(a.mean())); eps_hist.append(eps)
                gl = np.isfinite(lp_new)
                Zb = np.concatenate([Zb, z(Xp[gl])]); Yb = np.concatenate([Yb, lp_new[gl]])
                if len(Zb) > spec.max_points:
                    Zb = Zb[-spec.max_points:]; Yb = Yb[-spec.max_points:]
                if (t + 1) % args.refit_every == 0:
                    refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            say(f"  {'T=1 segment' if collect else f'excursion T={Tt:.3g}'}: {ntx} tx, last acc "
                f"{a.mean():.3f} eps {eps:.4g} -2logp/d {np.median(-2*lp_cur)/d:.3f} N_true {calls.n}")

        def ess_to(beta, target):
            """next beta toward target keeping ESS/N = --temper-ess; resample; return it."""
            nonlocal Xc, Zc, lp_cur
            def ess(b2):
                lw = (b2 - beta) * lp_cur; lw = lw - lw.max(); w = np.exp(lw)
                return w.sum() ** 2 / (w * w).sum() / len(w), w
            if ess(target)[0] >= args.temper_ess:
                nb = target
            else:
                lo_, hi_ = 0.0, 1.0
                for _ in range(40):
                    mid = 0.5 * (lo_ + hi_)
                    lo_, hi_ = (mid, hi_) if ess(beta + mid * (target - beta))[0] >= args.temper_ess else (lo_, mid)
                nb = beta + lo_ * (target - beta)
            w = ess(nb)[1]; idx = rng.choice(len(w), len(w), p=w / w.sum())
            Xc, lp_cur = Xc[idx], lp_cur[idx]; Zc = z(Xc)
            return nb
        for c in range(args.t1_cycles):
            move(1.0, args.t1_seg, True)
            if c == args.t1_cycles - 1:
                break
            beta = 1.0
            while beta > 1.0 / args.t1_heat + 1e-9:            # heat
                beta = ess_to(beta, 1.0 / args.t1_heat); move(1.0 / beta, args.temper_ntx, False)
            while beta < 1.0 - 1e-9:                          # cool
                beta = ess_to(beta, 1.0)
                if beta < 1.0 - 1e-9:
                    move(1.0 / beta, args.temper_ntx, False)
        n_tx_main = 0
    esjd_r = 0.0                                          # EMA of log(ESJD+/ESJD-), --eps-esjd
    esjdL_r, nL = 0.0, float(args.steps_per_sample)       # --steps-esjd: EMA of the length split's log ESJD ratio, current mean step count
    ess_B, ess_info = 10, {}                              # --ess-target burn-in and final estimate

    def tau_of(Pc):                                       # Pc (n, chains, d): per-coordinate Geyer tau (floor 1)
        n_ = Pc.shape[0]; Zc_ = Pc - Pc.reshape(-1, Pc.shape[2]).mean(0)
        f_ = np.fft.rfft(Zc_, n=2 * n_, axis=0)
        ac_ = np.fft.irfft(f_ * np.conj(f_), axis=0)[:n_].mean(1) / n_; rho_ = ac_ / ac_[0]; out = np.ones(Pc.shape[2])
        for j_ in range(Pc.shape[2]):
            s_ = 0.0
            for k_ in range(0, n_ - 1, 2):
                p_ = rho_[k_, j_] + rho_[k_ + 1, j_]
                if p_ < 0: break
                s_ += p_
            out[j_] = max(1.0, 2 * s_ - 1)
        return out
    def tau_max_of(Pc):                                   # max-over-coordinates Geyer tau
        return float(tau_of(Pc).max())
    def ess_lb_check(W_):
        """--ess-rule lb: (ESS 2.5% chain-bootstrap quantile, Bonferroni p of the chain-mean dispersion test).  Resampling chains keeps
        each chain's autocorrelation; the dispersion test asks whether the m chain means scatter more than var * tau_j / n predicts
        (a transient / unmixed population), which a pooled tau cannot see.  Own RNG: the sampler's random stream is untouched."""
        from scipy.stats import chi2 as _c2
        n_, m_, d_ = W_.shape; br_ = np.random.default_rng(args.seed + 7_700_000 + n_)
        bt_ = np.array([tau_max_of(W_[:, br_.integers(0, m_, m_)]) for _ in range(200)])
        tj_ = tau_of(W_); cm_ = W_.mean(0); vs_ = W_.reshape(-1, d_).var(0)
        z2_ = ((cm_ - cm_.mean(0)) ** 2 / (vs_ * tj_ / n_)).sum(0)
        return m_ * n_ / np.percentile(bt_, 97.5), float(min(1.0, _c2.sf(z2_, m_ - 1).min() * d_))
    acc_mat = []                                          # per-chain acceptance per transition (--stuck-fd)
    RES_N = [0]                                           # GFL_RESERVOIR: rows offered to the training reservoir so far
    REJ_Z, REJ_Y = [None], [None]                         # --rej-rows: this transition's rejected endpoints (paid values)
    srng = np.random.default_rng(args.seed + 5_151_000)
    ext_ok = False                                        # --tx-extend: the last ESS check predicts the stop within the ceiling
    n_tx_max = int(n_tx_main * args.tx_extend) if (args.ess_target > 0 and (args.keep_from == 0)) else n_tx_main
    _STEPC = {}
    def step_for(s_):         # 2026-10-28 execution only: ONE compiled integrator step per surrogate object (it was re-jitted
        if id(s_) not in _STEPC:                          # from a fresh lambda every transition); rebuilt only after a refit
            _STEPC.clear()
            if args.reflect:
                integ_ = reflect_integrator(lambda zz: s_.value(zz), xm, Lc, lo_box, hi_box)
            else:
                integ_ = generate_isokinetic_integrator([0.5, 1.0, 0.5])(lambda zz: s_.value(zz), 1.0)
            _STEPC[id(s_)] = (jax.jit(jax.vmap(lambda st_, e_: integ_(st_, e_))), jax.jit(jax.vmap(s_.value)))
        return _STEPC[id(s_)]
    if args.reflect: assert args.eps_esjd > 0, "--reflect is implemented in the --eps-esjd step only"
    TXT = []                                              # GFL_TIMING=1: per-transition (integrate, pool, rest) seconds
    ENDPT = []; REFITTER = [None]; SURV = [0]; REFITLOG = []
    def _save_endpoints():
        if ENDPT:
            np.savez(f"{args.out}_s{args.seed}_endpoints.npz", refitlog=json.dumps(REFITLOG), **{k: np.stack([e[k] for e in ENDPT]) for k in ENDPT[0]})
    if args.cold_refit_every > 0:
        assert args.sur_pkl and args.refit_rows and args.endpoint_log, "--cold-refit-every needs --sur-pkl, --refit-rows, --endpoint-log 1"
        from prod_refit import ColdQuadRefitter
        REFITTER[0] = ColdQuadRefitter(args.sur_pkl, args.refit_rows, say=say)
        REFITTER[0].add_values(xof(Zc), lp_cur)          # the starting states (already paid)
    for t in range(n_tx_max):
        if t >= n_tx_main and not ext_ok: break
        if args.deadline > 0 and t > 0 and time.time() + 2 * (time.time() - _t0) > args.deadline:
            say(f"  DEADLINE_STOP before tx {t + 1}: last transition {time.time() - _t0:.0f}s, {args.deadline - time.time():.0f}s left")
            break
        _t0 = time.time()
        u = rng.standard_normal((len(Zc), d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        if args.eps_esjd > 0:
            sgn = rng.permutation(np.resize([1.0, -1.0], len(Zc)))
            e_vec = jnp.asarray(eps * np.exp(args.eps_esjd * sgn))
            step, _val = step_for(surr[0])
        else:
            _val = jax.vmap(surr[0].value)
        st = IntegratorState(jnp.asarray(Zc), jnp.asarray(u),
                             _val(jnp.asarray(Zc)), grad_s(jnp.asarray(Zc)))
        ke = jnp.zeros(len(Zc))
        nstep = args.steps_per_sample
        if args.steps_jitter:
            nstep = int(rng.integers(1, 2 * args.steps_per_sample))
        if args.steps_esjd > 0:                           # per-chain step counts: jitter factor x n_L x e^(+-h)
            jf_ = rng.uniform(0.0, 2.0) if args.steps_jitter else 1.0
            sgnL = rng.permutation(np.resize([1.0, -1.0], len(Zc)))
            n_i = np.maximum(1, np.rint(jf_ * nL * np.exp(args.steps_esjd * sgnL))).astype(int); nstep = int(n_i.max())
            n_ij = jnp.asarray(n_i)
        for i_ in range(nstep):
            st2, dk = step(st, e_vec) if args.eps_esjd > 0 else step(st)
            if args.steps_esjd > 0:                       # chains past their own count are frozen
                on_ = i_ < n_ij
                st = jax.tree_util.tree_map(lambda a_, b_: jnp.where(on_.reshape((-1,) + (1,) * (a_.ndim - 1)), a_, b_), st2, st)
                ke = ke + jnp.where(on_, dk, 0.0)
            else:
                st = st2; ke = ke + dk
        Zp = np.asarray(st.position); Xp = xof(Zp)   # NO CLIP: see sec. 91
        _t1 = time.time()
        lp_new = batch(Xp, tag="mh")
        _t2 = time.time()
        delta = lp_new - lp_cur - np.asarray(ke)          # endpoint-only MH
        a = np.log(rng.random(len(Zc))) < np.where(np.isfinite(delta), delta, -np.inf)
        jump = a * np.sum((Zp - Zc) ** 2, 1); esjd = float(np.mean(jump))   # whitened squared jump (sec. 122)
        if args.endpoint_log:                             # sec. 168: proposal endpoint diagnostics
            ENDPT.append(dict(lp0=np.asarray(lp_cur, float).copy(), lp1=np.asarray(lp_new, float).copy(), s0=np.asarray(_val(jnp.asarray(Zc)), float),
                              s1=np.asarray(st.logdensity, float), ke=np.asarray(ke, float), acc=a.copy(),
                              nstep=(np.asarray(n_i) if args.steps_esjd > 0 else np.full(len(Zc), nstep)),
                              eps=(np.asarray(e_vec, float) if args.eps_esjd > 0 else np.full(len(Zc), eps)),
                              dz2=np.sum((Zp - Zc) ** 2, 1), wall=time.time() - t_start, x0=xof(Zc), x1=Xp.copy(), sur_ver=np.full(len(Zc), SURV[0])))
        if REFITTER[0] is not None:                       # sec. 170: every proposal endpoint (accepted or rejected) is a paid value row
            REFITTER[0].add_values(Xp, lp_new)
            if (t + 1) % args.cold_refit_every == 0:
                _tr0 = time.time(); Pn = REFITTER[0].fit(); Pold = surr[0]
                W_ = ENDPT[-args.cold_refit_every:]
                X0w = np.concatenate([e["x0"] for e in W_]); X1w = np.concatenate([e["x1"] for e in W_])
                L0w = np.concatenate([e["lp0"] for e in W_]); L1w = np.concatenate([e["lp1"] for e in W_])
                S0w = np.concatenate([e["s0"] for e in W_]); S1w = np.concatenate([e["s1"] for e in W_]); okw = np.isfinite(L1w) & np.isfinite(L0w)
                eo = ((S1w - S0w) - (L1w - L0w))[okw]
                en = ((REFITTER[0].value(Pn, X1w) - REFITTER[0].value(Pn, X0w)) - (L1w - L0w))[okw]
                surr[0] = _FrozenQuad(Pn); SURV[0] += 1
                grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
                import pickle as _pk; _pk.dump(Pn, open(f"{args.out}_s{args.seed}_sur{SURV[0]}.pkl", "wb"))
                REFITLOG.append(dict(tx=t + 1, ver=SURV[0], nv=Pn["nv"], nd=Pn["nd"], sec=time.time() - _tr0,
                                     err_old_rms=float(np.sqrt(np.mean(eo ** 2))), err_old_med=float(np.median(eo)),
                                     err_new_insample_rms=float(np.sqrt(np.mean(en ** 2))), err_new_insample_med=float(np.median(en))))
                say(f"  COLD-REFIT v{SURV[0]} at tx {t + 1}: {Pn['nv']:.0f} value rows, {Pn['nd']:.0f} FD rows, {time.time() - _tr0:.1f} s; last "
                    f"{args.cold_refit_every} tx endpoint dlogp error: in-use surrogate rms {REFITLOG[-1]['err_old_rms']:.2f} (median "
                    f"{REFITLOG[-1]['err_old_med']:+.2f}) -> refit, in-sample {REFITLOG[-1]['err_new_insample_rms']:.2f} ({REFITLOG[-1]['err_new_insample_med']:+.2f})")
        acc_mat.append(a.copy())
        if args.rej_rows:
            okr = (~a) & np.isfinite(lp_new)
            REJ_Z[0], REJ_Y[0] = Zp[okr], lp_new[okr]        # added with this transition's states below (reservoir-aware)
        else:
            REJ_Z[0], REJ_Y[0] = Zp[:0], lp_new[:0]
        if args.eps_esjd > 0:
            r_t = np.log((jump[sgn > 0].mean() + 1e-12) / (jump[sgn < 0].mean() + 1e-12))
            esjd_r = 0.7 * esjd_r + 0.3 * float(np.clip(r_t, -1.0, 1.0))
        if args.steps_esjd > 0:   # ascend ESJD per transition (= per true call) in log n, same gain schedule as eps
            rL_t = np.log((jump[sgnL > 0].mean() + 1e-12) / (jump[sgnL < 0].mean() + 1e-12))
            esjdL_r = 0.7 * esjdL_r + 0.3 * float(np.clip(rL_t, -1.0, 1.0))
            nL = float(np.clip(nL * np.exp(0.5 / np.sqrt(1 + t / 50) * esjdL_r), 1.0, 1e4))
        Xc = np.where(a[:, None], Xp, Xc); Zc = z(Xc)
        lp_cur = np.where(a, lp_new, lp_cur)
        acc = float(a.mean()); acc_hist.append(acc); eps_hist.append(eps)
        if args.eps_esjd > 0:   # ascend ESJD in log eps; gain .5 decaying as (1 + t/50)^-.5
            eps = float(np.clip(eps * np.exp(0.5 / np.sqrt(1 + t / 50) * esjd_r), 1e-6, 1e3))
        else:
            eps = upd_eps(eps, acc)
        integ = generate_isokinetic_integrator([0.5, 1.0, 0.5])(
            lambda zz: surr[0].value(zz), 1.0)
        step = jax.jit(jax.vmap(lambda st: integ(st, eps)))
        keep_from = args.keep_from if args.keep_from >= 0 else n_tx_main // 2
        if t >= keep_from:
            chain.append(Xc.copy())
        if args.store_all:
            p2_pos.append(Xc.copy()); p2_lp.append(lp_cur.copy())
        if os.environ.get("GFL_TIMING") == "1":
            TXT.append((_t1 - _t0, _t2 - _t1, time.time() - _t2))
        say(f"tx {t:3d}: acc {acc:.3f} eps {eps:.4g} -2logp/d {np.median(-2*lp_cur)/d:.3f} "
            + (f"[int {TXT[-1][0]:.2f}s pool {TXT[-1][1]:.2f}s rest {TXT[-1][2]:.2f}s] " if TXT else "") +
            f"N_true {calls.n} esjd {esjd:.3g} nstep {nstep}" + (f" nL {nL:.1f}" if args.steps_esjd > 0 else "") + (f" r {esjd_r:+.2f}" if args.eps_esjd > 0 else ""))
        if args.ess_target > 0 and keep_from == 0 and t + 1 >= 20 and (t + 1) % 10 == 0:
            tm_ = tau_max_of(np.stack(chain[ess_B:t + 1])); ess_ = len(Xc) * (t + 1 - ess_B) / tm_
            lb_ = ess_lb_check(np.stack(chain[ess_B:t + 1])) if args.ess_rule == "lb" else None
            say(f"  ESS-STOP check tx {t + 1}: window [{ess_B}, {t + 1}) tau_max {tm_:.1f} ESS {ess_:.0f} "
                + (f"(95% lower {lb_[0]:.0f}, chain-mean dispersion p {lb_[1]:.3f}) " if lb_ else "") + f"(target {args.ess_target:g})")
            if (lb_[0] >= args.ess_target and lb_[1] >= 0.05 and (t + 1 - ess_B) >= args.ess_lb_window * tm_) if lb_ else \
                    (ess_ >= args.ess_target and (t + 1 - ess_B) >= max(20, args.ess_window_mult * tm_)):   # window10: window >= 10 tau, Geyer reliable
                chain = chain[ess_B:t + 1]; ess_info = dict(ess_stop=1, ess_burn=ess_B, ess_tx=t + 1, ess_tau=tm_, ess_est=ess_)
                if lb_: ess_info.update(ess_lo=lb_[0], ess_disp_p=lb_[1])
                say(f"  ESS-STOP: stopping at tx {t + 1}, keeping {len(chain)} tx after burn-in {ess_B}")
                break
            ess_B = max(10, int(3 * tm_))
            if ess_B >= t + 1 - 5:
                ess_B = max(10, (t + 1) // 2)
            t_need = max(10, int(3 * tm_)) + (max(args.ess_target * tm_ / len(Xc), args.ess_lb_window * tm_) if args.ess_rule == "lb" else max(args.ess_window_mult * tm_, args.ess_target * tm_ / len(Xc)))
            ext_ok = bool(t_need <= n_tx_max)                 # cost bound only: tau is re-estimated at every check (window>=5tau never held at 300 tx)
            if t + 1 >= n_tx_main: say(f"  TX-EXTEND check tx {t + 1}: predicted need {t_need:.0f} tx (ceiling {n_tx_max}) -> {'continue' if ext_ok else 'stop'}")
        if args.save_every and (t + 1) % args.save_every == 0:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # GB (Linux: KB)
            np.savez(f"{args.out}_s{args.seed}.partial.npz",
                     positions=np.concatenate(chain, 0) if chain else Xc, final=Xc,
                     acc=np.array(acc_hist), eps=np.array(eps_hist), tx_done=t + 1,
                     calls_total=calls.n, calls_by=json.dumps(calls.by), peak_rss_gb=rss,
                     pnames=np.array(T.pnames), wall=time.time() - t_start)
            say(f"  CHECKPOINT tx {t + 1}: peak RSS {rss:.2f} GB")
            _save_endpoints()
        # TRAINING-SET ABLATION (sec. 90).  Previously the ensemble was pushed to
        # the training buffer only every 6th transition, so 4096 of ~6400 rows
        # (64%) were Laplace-ELLIPSE draws for the whole run.  The real
        # posterior's ACT foreground block has 7x the nuisance-nuisance
        # curvature of the synthetic target (quad-gain 0.091 vs 0.012), and a
        # Gaussian ellipse cannot cover curved ridges -- the same
        # training-coverage mechanism as sec. 77 on hstar.  Now: harvest EVERY
        # transition, refit every `refit_every`, and RETIRE the bootstrap
        # ellipse draws once posterior-distributed rows outnumber them.
        good_lp = np.isfinite(lp_cur)
        _Zn = np.concatenate([Zc[good_lp], REJ_Z[0]]) if REJ_Z[0] is not None else Zc[good_lp]
        _Yn = np.concatenate([lp_cur[good_lp], REJ_Y[0]]) if REJ_Z[0] is not None else lp_cur[good_lp]
        if os.environ.get("GFL_RESERVOIR") == "1" and len(Zb) >= spec.max_points and not n_laplace[0]:
            # 2026-11-05: reservoir sample (Vitter R) of ALL paid production rows instead of the most recent window: the recent window
            # forgets regions the chains left (funnel20 mouth: emptied in the first tx, then never relearned -> slow re-entry)
            for z_, y_ in zip(_Zn, _Yn):
                RES_N[0] += 1; j_ = int(srng.integers(0, RES_N[0]))
                if j_ < spec.max_points: Zb[j_] = z_; Yb[j_] = y_
        else:
            Zb = np.concatenate([Zb, _Zn]); Yb = np.concatenate([Yb, _Yn]); RES_N[0] = len(Zb)
        n_post[0] += int(good_lp.sum())
        if args.retire_laplace and n_laplace[0] and n_post[0] >= n_laplace[0]:
            Zb = Zb[n_laplace[0]:]; Yb = Yb[n_laplace[0]:]
            say(f"  retired {n_laplace[0]} Laplace-ellipse training rows "
                f"({n_post[0]} posterior rows now)")
            n_laplace[0] = 0
        if len(Zb) > spec.max_points:                 # keep the most RECENT
            Zb = Zb[-spec.max_points:]; Yb = Yb[-spec.max_points:]
            n_laplace[0] = max(0, n_laplace[0] - (len(Zb) - spec.max_points))
        _rf = ((t + 1) % args.refit_every == 0) if not args.refit_geometric else \
            ((t + 1) % args.refit_every == 0 and ((t + 1) // args.refit_every) & ((t + 1) // args.refit_every - 1) == 0)   # 2026-11-05: refit at tx 10 * 2^k only
        if _rf:
            if args.stuck_fd and len(acc_mat) >= args.stuck_fd:
                stuck = np.where(np.sum(acc_mat[-args.stuck_fd:], 0) == 0)[0]
                if len(stuck) > args.stuck_max:
                    stuck = srng.choice(stuck, args.stuck_max, replace=False)
                if len(stuck):
                    kk_, h_ = args.stuck_k, args.stuck_h
                    W_ = srng.standard_normal((len(stuck) * kk_, d)); W_ /= np.linalg.norm(W_, axis=1, keepdims=True)
                    Z0 = np.repeat(Zc[stuck], kk_, axis=0)
                    lpp = batch(xof(Z0 + h_ * W_), tag="stuckfd"); lpm = batch(xof(Z0 - h_ * W_), tag="stuckfd")
                    G_ = (lpp - lpm) / (2 * h_); okg = np.isfinite(G_)
                    DZ[0] = Z0[okg] if DZ[0] is None else np.concatenate([DZ[0], Z0[okg]])
                    DW[0] = W_[okg] if DW[0] is None else np.concatenate([DW[0], W_[okg]])
                    DG[0] = G_[okg] if DG[0] is None else np.concatenate([DG[0], G_[okg]])
                    say(f"  STUCK-FD: {len(stuck)} chains with no acceptance in {args.stuck_fd} tx "
                        f"(median v-like x[0] {np.median(Xc[stuck, 0]):+.2f}); +{okg.sum()} derivative rows")
            refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))

        # ---- ONE-TIME history-based metric refinement (sec. 97) -----------
        # In z the Laplace covariance IS the identity, so the empirical C_z of
        # posterior draws is exactly the geometry GN missed.  Measured on the
        # production chain: kappa(C_z) = 5.906, i.e. the longest and shortest
        # scales differ by 2.43x while ONE scalar eps serves all 37 directions.
        # Compose the correction into the whitening ONCE and FREEZE it; the
        # coordinates are never continuously redefined.
        hist_z.append(Zc.copy())
        if (args.metric_update and not metric_done[0]
                and (t + 1) >= args.metric_after):
            H = np.concatenate(hist_z[-args.metric_window:], 0)
            C, lam_s, mu_s = shrunk_cov(H, args.metric_shrink)
            evc = np.linalg.eigvalsh(0.5 * (C + C.T))
            say(f"  METRIC UPDATE from {len(H)} draws: eig(C_z) {evc.min():.4g}"
                f"..{evc.max():.4g}  kappa {evc.max()/max(evc.min(),1e-12):.3f}"
                f"  shrink lambda {lam_s:.3f}")
            Lc2 = np.linalg.cholesky(_rridge(0.5 * (C + C.T), 1e-10))
            Lc2i = np.linalg.inv(Lc2)
            Lc = Lc @ Lc2                       # x = xm + (Lc Lc2) z_new
            Linv = np.linalg.inv(Lc)
            Zb = Zb @ Lc2i.T                    # stored rows -> new coordinates
            Zbub[0] = Zbub[0] @ Lc2i.T
            if DZ[0] is not None:
                DZ[0] = DZ[0] @ Lc2i.T; DW[0] = DW[0] @ Lc2i.T
            Zc = z(Xc)                          # exact, recomputed from x
            refit(); grad_s = jax.jit(jax.vmap(jax.grad(lambda zz: surr[0].value(zz))))
            upd_eps.reset()                          # re-adapt step size
            metric_done[0] = True
            say(f"  metric FROZEN; step-size bracket reopened at eps {eps:.4g}")

    _save_endpoints()
    if REFITTER[0] is not None:                          # the final surrogate, frozen for subsequent production
        import pickle as _pk; Pf = REFITTER[0].fit(); _pk.dump(Pf, open(f"{args.out}_s{args.seed}_sur_final.pkl", "wb"))
        say(f"  FINAL frozen surrogate (all {Pf['nv']:.0f} value rows) -> {args.out}_s{args.seed}_sur_final.pkl")
    diag.update(force_diag("end"))
    P = np.concatenate(chain, 0) if chain else Xc
    if args.unbounded:
        P = T.to_x(P); Xc = T.to_x(Xc)          # report ORIGINAL parameters
    if args.ess_target > 0 and len(chain) >= 20:      # 2026-10-24 truth-free SLOWMIX flag: tau vs the independence-sampler limit (2-a)/a
        _nk = len(chain); _tf = float(tau_max_of(np.stack(chain[_nk // 2:]) if not ess_info else np.stack(chain)))
        _a = float(np.mean(acc_hist[-max(10, _nk // 2):])); _tp = (2 - _a) / max(_a, 1e-3)
        say(f"  MIX-CHECK: tau_max {_tf:.1f} vs independence-limit (2-a)/a {_tp:.2f} at acc {_a:.2f} -> ratio {_tf / _tp:.1f}"
            + ("  PROD_SLOWMIX (surrogate dynamics are local: slow modes may hide unvisited mass; threshold 5: accurate runs <= 4.6 (39 k-study + 13 suite), failures >= 6.4 -- a WARNING, thin margin)" if _tf / _tp > 5 else ""))
    if args.ess_target > 0 and not ess_info:
        say(f"  PROD_UNCONVERGED: ESS target {args.ess_target:g} not reached in {len(chain)} transitions")   # (t undefined after --t1-cycles: no main loop)
        ess_info = dict(ess_stop=0)
    extra = dict(bub); extra.update(diag); extra.update(ess_info)
    if args.store_all:
        def _fix(A):
            A = np.asarray(A)
            return np.stack([T.to_x(a) for a in A]) if args.unbounded else A
        if p1_pos: extra["p1_positions"] = _fix(p1_pos)
        if p2_pos: extra["p2_positions"] = _fix(p2_pos)
        if p1_lp:  extra["p1_logp"] = np.asarray(p1_lp)
        if p2_lp:  extra["p2_logp"] = np.asarray(p2_lp)
        if p1_eps_h: extra["p1_eps"] = np.asarray(p1_eps_h)
        if p1_ee:    extra["p1_eevpd"] = np.asarray(p1_ee)  # (T1,4): surr,true,equi,n_out
        say("stored " + ", ".join(f"{k}{v.shape}" for k, v in extra.items()))
    np.savez_compressed(f"{args.out}_s{args.seed}.npz", positions=P, final=Xc,
                        **extra,
                        logp=lp_cur, xm=xm, Sigma=Sig, Sigma_eff=Lc @ Lc.T,
                        pnames=np.array(T.pnames),
                        acc=np.array(acc_hist), eps=np.array(eps_hist),
                        calls_total=calls.n, calls_by=json.dumps(calls.by),
                        gn_iters=n_it, wall=time.time() - t_start)
    say(f"DONE  N_true={calls.n}  {calls.by}  pooled draws {len(P)}  "
        f"wall {time.time()-t_start:.0f}s")
    if POOL_T:                        # GFL_TIMING=1: per-wave wall vs worker compute
        np.save(f"{args.out}_s{args.seed}_poolt.npy", np.array([(n, w, mx, mn) for _, n, w, mx, mn in POOL_T]))
        W_ = np.array([w for _, _, w, _, _ in POOL_T]); MX = np.array([mx for _, _, _, mx, _ in POOL_T]); MN = np.array([mn for _, _, _, _, mn in POOL_T])
        NN = np.array([n for _, n, _, _, _ in POOL_T])
        say(f"POOL-TIMING: {len(W_)} waves, wall {W_.sum():.0f}s, slowest-worker {MX.sum():.0f}s, worker busy "
            f"{(MN * NN).sum() / max(1, getattr(pool, 'size', 1)) / max(W_.sum(), 1e-9):.2f} of pool time, per-call mean {np.average(MN, weights=NN):.2f}s")
    pool.close()


if __name__ == "__main__":
    main()
