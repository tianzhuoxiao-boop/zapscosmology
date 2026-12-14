"""A desilike (>= 2.0, JAX) posterior as a host-evaluated target, with the same contract as zaps.cobaya_target.

The target file is a small yaml:

    desilike:
      builder: build_posterior.py     # python file (path relative to this yaml) defining get_posterior() -> desilike posterior
      slow: [h, omega_b, ...]         # optional: the parameters the Boltzmann code depends on (default: standard cosmology names)
      box: {h: [0.55, 0.9], ...}      # optional: narrower box than the priors (keep the Boltzmann code where it is safe)

Every MPI worker calls get_posterior() once and serves evaluations.  The value is desilike's log posterior (analytically
marginalised parameters included, as desilike handles them).  The partial derivatives with respect to the fast parameters are
JAX autodiff of that posterior at the cached Boltzmann solution: derivatives are cut at the Boltzmann callback, so no extra
Boltzmann call is made and the partials with respect to the slow parameters are never requested from it.
"""
import importlib.util, os, sys, time
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from .cobaya_target import YAML_ENV, _POOLS, _CobayaBox, cache_files, caches_fresh, _yaml_sha, hard_exit

GLOBAL_T = None
COSMO_NAMES = ("h", "H0", "theta_MC_100", "theta_star", "omega_b", "omega_cdm", "Omega_m", "Omega_cdm", "Omega_b", "logA", "A_s", "ln10^{10}A_s",
               "sigma8", "n_s", "tau_reio", "m_ncdm", "N_eff", "w0_fld", "wa_fld", "Omega_k")


def is_desilike(path):
    import yaml
    try:
        info = yaml.safe_load(open(path))
    except Exception:
        return False
    return isinstance(info, dict) and "desilike" in info


def _cut_callback_derivatives():
    """desilike's posterior hands derivative tracers to the Boltzmann callback when analytically marginalised parameters are present
    (jax then raises 'Pure callbacks do not support JVP').  For fast-parameter partials the Boltzmann outputs are constants, so the
    callback inputs are wrapped in stop_gradient."""
    os.environ.setdefault("DESILIKE_NO_FD_TANGENTS", "1")   # read by patches/desilike-2.0.0-fast-param-jvp.patch (no effect without it)
    import jax, desilike.base as base
    if getattr(base.jax, "_zaps_cut", False):
        return
    class _Jax:
        _zaps_cut = True
        def __getattr__(self, k): return getattr(jax, k)
        @staticmethod
        def pure_callback(callback, result_shape_dtypes, *args, **kw):
            return jax.pure_callback(callback, result_shape_dtypes, *jax.tree_util.tree_map(jax.lax.stop_gradient, args), **kw)
    base.jax = _Jax()


class DesilikeModel:
    def __init__(self, spec_file, verbose=True):
        import yaml, jax
        jax.config.update("jax_enable_x64", True)
        _cut_callback_derivatives()
        spec_file = os.path.abspath(spec_file); spec = yaml.safe_load(open(spec_file))["desilike"]
        bfile = spec["builder"]; bfile = bfile if os.path.isabs(bfile) else os.path.join(os.path.dirname(spec_file), bfile)
        sp = importlib.util.spec_from_file_location("zaps_desilike_builder", bfile); mod = importlib.util.module_from_spec(sp)
        sys.path.insert(0, os.path.dirname(bfile)); sp.loader.exec_module(mod)
        # The builder's code may use MPI.COMM_WORLD collectively (allgather / bcast of cache files).  Inside a pool worker the
        # other ranks do not take part and it would wait forever, so the build sees a one-process communicator.
        t0 = time.time(); world = None
        try:
            from mpi4py import MPI
            world = MPI.COMM_WORLD; MPI.COMM_WORLD = MPI.COMM_SELF
        except Exception:
            pass
        try:
            self.post = mod.get_posterior()
        finally:
            if world is not None: MPI.COMM_WORLD = world
        V = list(self.post.params.select(varied=True, derived=False))
        self.pnames = [p.name for p in V]; self.d = len(V)
        lo, hi, loc, sc, psd = [], [], [], [], []
        for p in V:
            a, b = (float(v) for v in p.prior.limits); dist = getattr(p.prior, "dist", "uniform")
            sd = float(p.prior.std()) if dist == "norm" else np.nan
            if dist == "norm":                                   # Gaussian prior: box at 10 sd (inside any hard limits)
                c = float(p.prior.center()); a, b = max(a, c - 10 * sd), min(b, c + 10 * sd)
            ref = getattr(p, "ref", None); rs = float(ref.std()) if ref is not None and ref.is_proper() else (sd if np.isfinite(sd) else 0.1 * (b - a))
            lo.append(a); hi.append(b); loc.append(float(np.asarray(p.value))); sc.append(rs); psd.append(sd)
        self.lo, self.hi, self.ref_loc, self.ref_scale, self.prior_sd = (np.array(v, float) for v in (lo, hi, loc, sc, psd))
        for n, (l, h) in (spec.get("box") or {}).items():      # optional narrower box (e.g. a range where the Boltzmann code is safe)
            i = self.pnames.index(n); self.lo[i], self.hi[i] = max(self.lo[i], float(l)), min(self.hi[i], float(h))
        self.proposal = self.ref_scale.copy()
        slow = spec.get("slow") or [n for n in self.pnames if n in COSMO_NAMES]
        miss = [n for n in slow if n not in self.pnames]
        if miss: raise ValueError(f"slow parameters {miss} are not sampled parameters {self.pnames}")
        self._slow = sorted(self.pnames.index(n) for n in slow)
        self.fast_names = [n for i, n in enumerate(self.pnames) if i not in self._slow]
        self.slow_names = [self.pnames[i] for i in self._slow]
        post = self.post
        self._value = jax.jit(lambda d: post(d))
        self._vg = jax.jit(jax.value_and_grad(lambda fast, slow_: post({**slow_, **fast})))
        if verbose:
            print(f"[zaps] desilike posterior built in {time.time() - t0:.0f} s: d = {self.d}, slow {self.slow_names}", flush=True)

    def slow_idx(self):
        return list(self._slow)

    def _dict(self, x, names=None):
        return {n: float(x[self.pnames.index(n)]) for n in (self.pnames if names is None else names)}

    def _tidy(self):
        """return freed memory to the system.  Each new cosmology allocates and frees a few hundred MB (Boltzmann tables); glibc
        keeps it in its arenas, so a worker grows by that much per call until the node runs out of memory.  malloc_trim gives it
        back (0.15 s per call, growth ~0).  A full gc.collect() costs 0.8 s here and is not what frees the memory, so it runs
        only every 50th call."""
        self._ncall = getattr(self, "_ncall", 0) + 1
        if self._ncall % 50 == 0:
            import gc; gc.collect()
        try:
            if getattr(self, "_libc", None) is None:
                import ctypes; self._libc = ctypes.CDLL("libc.so.6")
            self._libc.malloc_trim(0)
        except Exception:
            pass

    def logpost(self, x):
        if np.any(np.asarray(x) < self.lo) or np.any(np.asarray(x) > self.hi): return -np.inf      # never call the theory outside the box
        v = float(self._value(self._dict(x)))
        self._tidy()
        return v if np.isfinite(v) else -np.inf

    def value_grad(self, x):
        """(log posterior, d log posterior / d fast parameters in the order of fast_names) from one Boltzmann call."""
        if np.any(np.asarray(x) < self.lo) or np.any(np.asarray(x) > self.hi): return -np.inf, np.zeros(len(self.fast_names))
        v, g = self._vg(self._dict(x, self.fast_names), self._dict(x, self.slow_names))
        self._tidy()
        return float(v), np.array([float(g[n]) for n in self.fast_names])


def eager_worker_init():
    """build the posterior and compile value + nuisance gradient on every worker at start-up (all in parallel), unless ZAPS_EAGER_WORKER=0"""
    if os.environ.get("ZAPS_EAGER_WORKER", "1") != "1":
        return
    try:
        t0 = time.time(); M = _init_worker(); x = np.asarray(M.ref_loc, float); M.logpost(x); M.value_grad(x)
        if os.environ.get("SLURM_LOCALID") in ("1", "2"):
            print(f"[worker {os.environ.get('SLURM_NODEID')}.{os.environ.get('SLURM_LOCALID')}] posterior built and compiled in {time.time() - t0:.0f} s", flush=True)
    except Exception as e:
        print(f"[eager worker init] failed, lazy init on the first task instead: {e!r}", flush=True)


def _init_worker():
    global GLOBAL_T
    if GLOBAL_T is None:
        GLOBAL_T = DesilikeModel(os.environ[YAML_ENV], verbose=False)
    return GLOBAL_T


def eval_logp(x):
    T = _init_worker()
    try:
        return T.logpost(np.asarray(x, float))
    except Exception as e:
        print(f"[eval_logp] worker exception: {e!r}", flush=True)
        return -np.inf


def eval_logp_timed(x):
    t = time.time(); v = eval_logp(x); return v, time.time() - t


def eval_logp_nuisgrad(task):
    """(log p, partials with respect to the parameters idx, extra likelihood evaluations) from one Boltzmann call."""
    x, idx, h = task; T = _init_worker(); x = np.asarray(x, float); g = np.full(len(idx), np.nan)
    try:
        lp, gf = T.value_grad(x)
        if not np.isfinite(lp):
            return -np.inf, g, 1
        pos = {T.pnames.index(n): k for k, n in enumerate(T.fast_names)}
        for j, i in enumerate(idx):
            if int(i) in pos: g[j] = gf[pos[int(i)]]
        return lp, g, 1
    except Exception as e:
        print(f"[nuisgrad] worker exception: {e!r}", flush=True)
        return -np.inf, g, 1


def eval_nuisfit(task):
    """One-time fit of the fast parameters idx of a start point at its cosmology (L-BFGS-B in scaled units, box as bounds).
    Returns (lp_opt, v_opt[len(idx)], n_evals, lp_start, converged, seconds)."""
    from scipy.optimize import minimize
    x, idx, sc, h, gtol, maxit = task; T = _init_worker(); x = np.asarray(x, float); idx = [int(i) for i in idx]; sc = np.asarray(sc, float)
    t0 = time.time(); v0 = x[idx].copy(); lp0 = T.logpost(x)
    if not np.isfinite(lp0) or not idx:
        return lp0, v0, 1, lp0, False, time.time() - t0
    lo, hi = T.lo[idx], T.hi[idx]; w = np.where(np.isfinite(hi - lo), hi - lo, 0.0); lo, hi = lo + 1e-9 * w, hi - 1e-9 * w
    pos = {T.pnames.index(n): k for k, n in enumerate(T.fast_names)}; sel = [pos[i] for i in idx]
    best = [lp0, v0.copy()]; n = [1]
    def fg(u):
        xx = x.copy(); xx[idx] = np.clip(v0 + sc * u, lo, hi); n[0] += 1
        try:
            lp, g = T.value_grad(xx); g = g[sel]
        except Exception as e:
            print(f"[nuisfit] worker exception: {e!r}", flush=True)
            return 1e30, np.zeros(len(idx))
        if not (np.isfinite(lp) and np.all(np.isfinite(g))):
            return 1e30, np.zeros(len(idx))
        if lp > best[0]: best[0], best[1] = lp, xx[idx].copy()
        return -lp, -g * sc
    conv = False
    try:
        r = minimize(fg, np.zeros(len(idx)), jac=True, method="L-BFGS-B", bounds=list(zip((lo - v0) / sc, (hi - v0) / sc)),
                     options=dict(maxiter=int(maxit), maxfun=int(maxit), gtol=float(gtol), ftol=0.0, maxcor=30))
        conv = bool(r.success) and r.nit < int(maxit)
    except Exception as e:
        print(f"[nuisfit] failed: {e!r}", flush=True)
    return best[0], best[1], n[0], lp0, conv, time.time() - t0


def write_caches(R, spec_file):
    cache, sfile = cache_files(spec_file)
    np.savez(cache, lo=R.lo, hi=R.hi, proposal=R.proposal, ref_loc=R.ref_loc, ref_scale=R.ref_scale, pnames=np.array(R.pnames), prior_sd=R.prior_sd, yaml_sha256=np.array(_yaml_sha(spec_file)))
    open(sfile, "w").write(",".join(map(str, R.slow_idx())) + "\n")
    return cache, sfile


def build(spec_file, verbose=True):
    """the raw target of a desilike target file: same attributes as zaps.cobaya_target.build."""
    global GLOBAL_T
    spec_file = os.path.abspath(spec_file); cache, sfile = cache_files(spec_file); name = os.path.splitext(os.path.basename(spec_file))[0]
    os.environ[YAML_ENV] = spec_file
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1 and os.environ.get("ZAPS_POOL", "1") == "1":
        from pocomc import MPIPool
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_rank() != 0:
            eager_worker_init()        # before the pool: MPIPool() does not return on a worker (it serves tasks until closed)
        pool = MPIPool(use_dill=True)
        if pool.is_worker():
            pool.wait(); hard_exit(0)
        import atexit
        atexit.register(pool.close); _POOLS.append(pool)
        if not caches_fresh(cache, sfile, spec_file):
            raise RuntimeError(f"{cache} / {sfile} missing or not built from this target file: run `python -m zaps.prepare {spec_file}` once "
                               f"(serial, outside srun) before a pooled run")
        T = _CobayaBox(cache, name); T.pool = pool
        mapper = pool.map
    else:
        R = DesilikeModel(spec_file, verbose=verbose); GLOBAL_T = R
        write_caches(R, spec_file)
        T = _CobayaBox(cache, name); T.model = R
        mapper = lambda f, tasks: [f(t) for t in tasks]
    def lp_nuisgrad(X, idx, h):
        res = mapper(eval_logp_nuisgrad, [(x, list(idx), list(h)) for x in X])
        return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
    T.lp_nuisgrad = lp_nuisgrad
    T.lp_nuisfit = lambda X, idx, sc, h, gtol, maxit: mapper(eval_nuisfit, [(x, list(idx), list(sc), list(h), gtol, maxit) for x in X])
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    def lp_np(X):
        X = np.asarray(X, float); sh = X.shape[:-1]; Xf = X.reshape(-1, T.d)
        ok = np.all(np.isfinite(Xf), 1) & np.all((Xf >= T.lo) & (Xf <= T.hi), 1)
        y = np.full(len(Xf), -np.inf)
        if ok.any():
            v = np.asarray(mapper(eval_logp, [x for x in Xf[ok]]), float); y[ok] = np.where(np.isfinite(v), v, -np.inf)
        return y.reshape(sh)
    T.pooled, T.lp_np = True, lp_np
    if verbose:
        print(f"[zaps] {T.name}: d={T.d}", flush=True)
    return T
