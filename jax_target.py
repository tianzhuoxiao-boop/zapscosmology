"""jaxlikes posteriors behind run_real.py's black-box target interface.

    python run_real.py --target jaxlikes:<config.yaml> --pool serial --unbounded 0 \
        --boot-method pnewton ...

<config.yaml> is any jaxpipeline config (e.g. jaxpipeline/jaxlikes/configs/desi_dr2/
w0wa_desi_cmb_desdovekie.yaml); a bare name is looked up in configs/desi_dr2/ then configs/.
The sampler only ever sees VALUES of the full log posterior
(`bundle.posterior.logp` = all likelihoods + the model's log prior, which already contains
the uniform boxes, Gaussian nuisance priors, w0 + wa < 0 and the emulator support bounds).
The JAX gradient is exposed ONLY as `logdensity_jax` for the exact-force diagnostic arm
(--oracle-surrogate); the gradient-free pipeline never calls it.

Interface (as RealCosmo / bench_targets): d, name, pnames, lo, hi, proposal, logpost(x),
sample_init(n, seed, mode), _residual_one (none -> use --boot-method pnewton/pbfgs).
Gaussian-prior parameters are boxed at mean +- 10 sigma (as RealCosmo does).
"""
import os
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

JP = "/pscratch/sd/t/tianx123/jaxpipeline"
# Defaults for the ${VAR} placeholders in the jaxpipeline configs; anything already
# exported wins.  CAPSE root = the one named in jaxlikes/env.template.sh.
_ENV = {
    "JAXLIKES_DATA": f"{JP}/jaxlikes/data",
    "COBAYA_PACKAGES_PATH": "/pscratch/sd/t/tianx123/cobaya-packages",
    "JAXLIKES_SN_DATA": "/pscratch/sd/t/tianx123/cobaya-packages/data/sn_data",
    "JAXLIKES_BAO_DATA": "/pscratch/sd/t/tianx123/cobaya-packages/data/bao_data",
    "JAXCAPSE_ARTIFACT_ROOT": f"{JP}/emulators/camb_mnuw0wacdm_549952_plus_mnu0_50000_width96_v1",
    "JAXCAPSE_NO_AUTO_DOWNLOAD": "1",
}


def _resolve(cfg):
    if os.path.isfile(cfg):
        return os.path.abspath(cfg)
    for sub in ("configs/desi_dr2", "configs"):
        for c in (cfg, cfg + ".yaml"):
            p = os.path.join(JP, "jaxlikes", sub, c)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(cfg)


class JaxLikesTarget:
    kind = "jaxlikes"

    def __init__(self, cfg, verbose=True, proposal_scale=1.0):
        for k, v in _ENV.items():
            os.environ.setdefault(k, v)
        from jaxlikes.pipeline import build_pipeline_from_config
        self.config = _resolve(cfg)
        self.bundle = build_pipeline_from_config(self.config)
        M = self.bundle.model
        P = M.sampled_parameters
        self.d = len(P)
        self.name = "jaxlikes_" + os.path.splitext(os.path.basename(self.config))[0]
        self.pnames = [p.name for p in P]
        lo, hi = np.empty(self.d), np.empty(self.d)
        for i, p in enumerate(P):
            if p.prior == "uniform":
                lo[i], hi[i] = p.lower, p.upper
            else:                                            # normal
                lo[i], hi[i] = p.mean - 10 * p.sigma, p.mean + 10 * p.sigma
            if p.name in (M.support_bounds or {}):           # emulator support
                slo, shi = M.support_bounds[p.name]
                lo[i], hi[i] = max(lo[i], slo), min(hi[i], shi)
        self.lo, self.hi = lo, hi
        self.ref_loc = np.array([p.init for p in P], float)
        self.ref_scale = np.array([p.init_sigma for p in P], float)
        self.proposal = proposal_scale * np.where(self.ref_scale > 0, self.ref_scale,
                                                  1e-3 * (hi - lo))
        self.logdensity_jax = self.bundle.posterior.logp
        self._lp = jax.jit(self.bundle.posterior.logp)
        self._lp(jnp.asarray(np.clip(self.ref_loc, lo, hi)))        # compile once here
        if verbose:
            print(f"[jaxlikes] {self.name}: d={self.d}  {self.config}\n"
                  f"  params {self.pnames}\n  likelihoods {list(self.bundle.likes.names) if hasattr(self.bundle.likes, 'names') else ''}",
                  flush=True)

    def logpost(self, x):
        x = np.asarray(x, float)
        if not np.all(np.isfinite(x)) or np.any(x < self.lo) or np.any(x > self.hi):
            return -np.inf
        v = float(self._lp(jnp.asarray(x)))
        return v if np.isfinite(v) else -np.inf

    def _residual_one(self, x):
        raise RuntimeError("jaxlikes targets have no residual model: use --boot-method pnewton")

    def residual(self, X):
        raise RuntimeError("jaxlikes targets have no residual model: use --boot-method pnewton")

    def sample_init(self, n, seed=0, mode="ref"):
        """mode 'ref': N(config ref, config proposal) -- cobaya's own cold start;
        'prior': uniform in the (boxed) prior."""
        rng = np.random.default_rng(seed)
        if mode == "prior":
            X = self.lo + rng.random((n, self.d)) * (self.hi - self.lo)
        else:
            X = self.ref_loc + self.ref_scale * rng.standard_normal((n, self.d))
        return np.clip(X, self.lo, self.hi)

    def to_x(self, u):
        raise NotImplementedError("jaxlikes targets: run with --unbounded 0")

    to_u = to_x


def build(name, verbose=True, proposal_scale=1.0):
    return JaxLikesTarget(name.split(":", 1)[1], verbose=verbose, proposal_scale=proposal_scale)
