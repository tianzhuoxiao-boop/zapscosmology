"""Benchmark target: the real DESI+DESY5+Planck-lowlEE+ACT-DR6 w0wa posterior,
as a cheap surrogate that keeps every structure our methods rely on.

    log p(x) = -0.5 ||r(x)||^2,     r = [ g(S(Linv (x - mu))) ; box barriers ]

RESIDUAL STRUCTURE IS EXACT.  There is no log-determinant anywhere: S is a
unit-triangular shear (det 1), g acts coordinatewise, Linv is constant.  So
`residual()` is a true least-squares residual and EKI and the finite-difference
Gauss-Newton boot apply here exactly as on the synthetic targets -- which is the
point: those are the parts of the recipe under test.  In a real pipeline r is
the whitened data residual C^-1/2 (d - m(theta)) of every likelihood stacked,
plus one component per Gaussian nuisance prior; it is much longer than d, but
neither EKI nor Gauss-Newton cares about its length -- only about one forward
evaluation per call.

FAIRNESS.  The target carries Cobaya's own setup and hands the sampler nothing
the real run did not have:
  * `lo`/`hi`      the real uniform prior box, enforced as a soft barrier of
                   width `wall` x (posterior sd) so that LAPS phase 1 still has
                   a force outside it (a hard wall makes phase 1 unusable,
                   RESULTS.md sec. 28); 4 of the 37 bounds are actually live.
  * `sample_init`  draws from COBAYA'S OWN `ref` distribution by default -- the
                   blob the real chains were born in, which is displaced from
                   the posterior (ref w = -1.00 +- 0.02 against a posterior
                   -0.750 +- 0.058, i.e. 4.3 sigma out).  `init="prior"` draws
                   uniformly from the full box, the no-warm-start test.
  * `proposal`     Cobaya's per-parameter proposal scales: the ONLY parameter
                   scale a real run knows.  Use this for finite-difference
                   steps, not `scale` (the true posterior sd), which is truth
                   and is here for metrics only.
  * `covmat_prev`  a covariance from a previous run, the class of information
                   Cobaya was given (and our recipe is not).

TRUTH is exact i.i.d. sampling, not MCMC: the density factorises in s = S z, so
each coordinate is drawn by 1-D inverse CDF, the shear is inverted by a
triangular sweep, and the box barrier is applied by exact rejection.
"""
import numpy as np, os
from dataclasses import dataclass, field
import jax, jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(HERE, "cosmo_w0wa_d37.npz")
COBAYA = os.path.join(HERE, "cosmo_cobaya_setup.npz")
RGRID = np.linspace(-9.0, 9.0, 4001)


def _warp(s, th):        # g(s), numpy or jax
    xp = jnp if isinstance(s, jnp.ndarray) else np
    u = (s - th[:, 0]) / xp.exp(th[:, 1])
    return xp.sinh(xp.clip(xp.exp(th[:, 2]) * xp.arcsinh(u) - th[:, 3], -40, 40))


def _warp_inv(r, th1):   # g^-1(r) for ONE coordinate
    return th1[0] + np.exp(th1[1]) * np.sinh((np.arcsinh(r) + th1[3]) / np.exp(th1[2]))


def _dsdr(r, th1):
    return (np.exp(th1[1]) * np.cosh((np.arcsinh(r) + th1[3]) / np.exp(th1[2]))
            / (np.exp(th1[2]) * np.sqrt(1.0 + r * r)))


@dataclass
class CosmoW0Wa:
    """d = 37 surrogate of the real w0wa posterior.  `wall` is the barrier width
    in units of the posterior sd; `init` is "ref" (Cobaya's start), "prior"
    (uniform over the real box) or "post" (2x posterior width -- the convenient
    start the synthetic targets use, kept only for like-for-like comparison)."""
    wall: float = 0.1
    init: str = "ref"
    n_truth: int = 1_000_000
    seed: int = 0
    name: str = ""

    def __post_init__(self):
        F = np.load(FIT, allow_pickle=True)
        C = np.load(COBAYA, allow_pickle=True)
        self.mu, self.L, self.Linv = F["mu"], F["L"], F["Linv"]
        self.theta, self.K = F["theta"], int(F["K"])
        self.pnames = [str(s) for s in F["pnames"]]
        self.d = len(self.mu)
        self.cov_chain = F["cov_chain"]
        self.sd_post = np.sqrt(np.diag(self.cov_chain))

        # dense shear tensor: c_i(z) = c0_i + z_P^T A_i z_P, strictly triangular
        A = np.zeros((self.d, self.K, self.K))
        for i, (c, idx) in enumerate(zip(F["shear_c"], F["shear_idx"])):
            for ci, (a, b) in zip(np.atleast_1d(c), list(idx)):
                A[i, a, b] += ci
        self.A, self.c0 = A, F["shear_c0"]

        self.lo, self.hi, self.proposal = C["lo"], C["hi"], C["proposal"]
        self.ref_loc, self.ref_scale = C["ref_loc"], C["ref_scale"]
        self.has_ref, self.covmat_prev = C["has_ref"], C["covmat"]
        self.cobaya = dict(steps=int(C["cobaya_steps"]), rows=int(C["cobaya_rows"]),
                           slow=int(C["cobaya_slow"]), acc=float(C["cobaya_acc"]),
                           rminus1=float(C["cobaya_rminus1"]))
        # only bounds a walker can actually reach carry a barrier component
        self.bl = np.where((self.mu - self.lo) / self.sd_post < 8.0)[0]
        self.bh = np.where((self.hi - self.mu) / self.sd_post < 8.0)[0]
        self.c = 0.0
        self._truth()
        if not self.name:
            self.name = f"cosmo_w0wa_d{self.d}_{self.init}"

    # ----------------------------------------------------------- forward ----
    def _s(self, z, xp=np):
        zp = z[..., :self.K]
        quad = xp.einsum("...a,iab,...b->...i", zp, self.A, zp)
        return z - (self.c0 + quad)

    def _barrier(self, X, xp=np):
        w = self.wall * self.sd_post
        return [xp.minimum(X[..., self.bl] - self.lo[self.bl], 0.0) / w[self.bl],
                xp.maximum(X[..., self.bh] - self.hi[self.bh], 0.0) / w[self.bh]]

    def residual(self, X):
        """r(X) with log p = -0.5||r||^2 exactly.  numpy in, numpy out."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        z = (X - self.mu) @ self.Linv.T
        core = _warp(self._s(z), self.theta)
        return np.concatenate([core] + self._barrier(X), axis=1)

    def logdensity(self, x):
        z = self.Linv @ (x - self.mu)
        core = _warp(self._s(z, jnp), jnp.asarray(self.theta))
        w = self.wall * self.sd_post
        bl = jnp.minimum(x[self.bl] - self.lo[self.bl], 0.0) / w[self.bl]
        bh = jnp.maximum(x[self.bh] - self.hi[self.bh], 0.0) / w[self.bh]
        return -0.5 * (jnp.sum(core**2) + jnp.sum(bl**2) + jnp.sum(bh**2))

    # ------------------------------------------------------------ truth -----
    def _draw_smooth(self, n, rng):
        S = np.empty((n, self.d))
        for i in range(self.d):
            dens = np.exp(-0.5 * RGRID**2) * _dsdr(RGRID, self.theta[i])
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1])
                                                  * np.diff(RGRID))])
            S[:, i] = _warp_inv(np.interp(rng.random(n) * cdf[-1], cdf, RGRID),
                                self.theta[i])
        Z = np.empty_like(S)
        for i in range(self.d):                       # triangular un-shear
            zp = Z[:, :min(i, self.K)]
            q = self.c0[i]
            if zp.shape[1]:
                Ai = self.A[i, :zp.shape[1], :zp.shape[1]]
                q = q + np.einsum("na,ab,nb->n", zp, Ai, zp)
            Z[:, i] = S[:, i] + q
        return self.mu + Z @ self.L.T

    def exact_draws(self, n, seed=0):
        """i.i.d. draws: factorised 1-D inverse CDF, triangular un-shear, then
        exact rejection on the box barrier (acceptance exp(-0.5||barrier||^2))."""
        rng = np.random.default_rng(seed)
        out, got = [], 0
        while got < n:
            X = self._draw_smooth(int((n - got) * 1.15) + 1000, rng)
            b = self._barrier(X)
            keep = rng.random(len(X)) < np.exp(-0.5 * sum((bb**2).sum(1) for bb in b))
            X = X[keep]; out.append(X); got += len(X)
        return np.concatenate(out)[:n]

    def _truth(self):
        X = self.exact_draws(self.n_truth, seed=20260913)
        self.E_x = X.mean(0); self.E_x2 = (X**2).mean(0)
        self.Var_x2 = (X**2).var(0); self.E_absx = np.abs(X).mean(0)
        self.var = self.E_x2; self.scale = np.sqrt(self.E_x2)
        self.cov = np.cov(X.T)
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())

    # ------------------------------------------------------------- init -----
    def sample_init(self, key):
        """Where a walker is born.  DEFAULT = Cobaya's own ref distribution."""
        if self.init == "post":                       # the synthetic-target start
            return jnp.asarray(self.mu) + 2.0 * jnp.asarray(self.sd_post) \
                * jax.random.normal(key, (self.d,))
        if self.init == "prior":
            u = jax.random.uniform(key, (self.d,))
            return jnp.asarray(self.lo) + u * jnp.asarray(self.hi - self.lo)
        k1, k2 = jax.random.split(key)                # "ref"
        g = jnp.asarray(self.ref_loc) + jnp.asarray(self.ref_scale) \
            * jax.random.normal(k1, (self.d,))
        u = jnp.asarray(self.lo) + jax.random.uniform(k2, (self.d,)) \
            * jnp.asarray(self.hi - self.lo)
        x = jnp.where(jnp.asarray(self.has_ref), g, u)
        return jnp.clip(x, jnp.asarray(self.lo), jnp.asarray(self.hi))

    def init_numpy(self, n, seed=0):
        """Same start, for the derivative-free boots (EKI / Gauss-Newton)."""
        K = jax.random.split(jax.random.PRNGKey(seed), n)
        return np.asarray(jax.vmap(self.sample_init)(K))
