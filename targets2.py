"""Stage-2 targets: mildly cosmology-like, deliberately NOT pathological.

The brief is realistic geometry with known truth and clean reference sampling:
no funnels, no severe multimodality.  Two shapes matter for a cosmology
posterior and are absent from the stage-1 pair:

  HalfGaussian   a correlated Gaussian cut by a hard one-sided boundary, with
                 appreciable mass piled against it -- the simple analogue of a
                 neutrino-mass posterior that peaks at the physical limit.
  CurvedBounded  a banana with one coordinate additionally bounded: a curved
                 degeneracy AND a boundary at once.

Truth for both is obtained by EXACT i.i.d. rejection sampling (draw from the
unconstrained Gaussian / banana, keep the draws that satisfy the constraint),
so the reference is not another MCMC and cannot be under-converged.  For
HalfGaussian the first and second moments are also available in closed form
and are checked against the draws at construction; the check is what licenses
using the sampled fourth moment (Var[x^2]) as truth too.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

NEG = -1e30      # stand-in for -inf: keeps the value finite so LAPS's NaN
                 # guard does not fire on the whole ensemble, while being far
                 # below any reachable log density


def _rot(d, seed):
    A = jax.random.normal(jax.random.PRNGKey(seed), (d, d))
    Q, _ = jnp.linalg.qr(A)
    return Q


@dataclass
class HalfGaussian:
    """N(0, Sigma) restricted to a . x >= c, with Sigma ill-conditioned and
    rotated so the boundary is not aligned with a coordinate axis.

    c = 0 with a zero-mean Gaussian cuts exactly half the mass, so the density
    is at its maximum ON the boundary -- the feature that makes a neutrino-mass
    posterior awkward, without any of the pathology of a funnel.

    ``wall`` softens the boundary into a one-sided quadratic barrier of width
    ``wall`` (in units of the sd of a.x):

        log p = -x' P x / 2  +  { 0                 t >= 0
                               { -(t / wall)^2 / 2  t <  0,      t = a.x - c

    wall = 0 is the true hard constraint.  It is kept as an option and tested,
    but note what a hard wall does to an UNADJUSTED sampler: outside the
    support the log density is flat, so the force is exactly zero and a phase-1
    particle that steps out can never be pulled back.  Phase 2 is safe (the
    Metropolis ratio rejects those proposals outright), so this is a property
    of LAPS's burn-in, not of the surrogate under test -- which is exactly why
    the wall width has to be swept and the working range established with the
    EXACT gradient before any approximate force is put on this target.

    Truth stays exact for every wall width: the target is the unconstrained
    Gaussian times exp(barrier) with barrier <= 0, so rejection sampling from
    N(0, Sigma) with acceptance probability exp(barrier) draws from it exactly.
    """
    d: int
    kappa: float = 100.0
    c: float = 0.0
    wall: float = 0.0
    seed: int = 0
    n_truth: int = 4_000_000
    name: str = ""

    def __post_init__(self):
        d = self.d
        evals = jnp.geomspace(1.0, self.kappa, d)
        Q = _rot(d, self.seed)
        self.cov_full = Q @ jnp.diag(evals) @ Q.T
        self.prec = Q @ jnp.diag(1.0 / evals) @ Q.T
        # boundary normal: a fixed, non-axis-aligned direction
        a = jax.random.normal(jax.random.PRNGKey(self.seed + 31), (d,))
        self.a = a / jnp.linalg.norm(a)
        self.s_a = float(np.sqrt(self.a @ self.cov_full @ self.a))
        self._truth()
        if not self.name:
            self.name = (f"halfgauss_d{d}_k{self.kappa:g}"
                         + (f"_w{self.wall:g}" if self.wall else "_hard"))

    # ---- exact truth ---------------------------------------------------
    def _truth(self):
        d = self.d
        s2 = float(self.a @ self.cov_full @ self.a)
        s = np.sqrt(s2)
        alpha = self.c / s
        lam = float(stats.norm.pdf(alpha) / stats.norm.sf(alpha))
        Eu = s * lam
        Vu = s2 * (1.0 + alpha * lam - lam ** 2)
        w = np.asarray(self.cov_full @ self.a) / s2
        Sig = np.asarray(self.cov_full)
        E_x_an = w * Eu
        E_xx_an = Sig - np.outer(w, w) * s2 + np.outer(w, w) * (Vu + Eu ** 2)

        X = self.exact_draws(self.n_truth, seed=12345)
        # the closed form above is for the HARD constraint only
        self.analytic_exact = (self.wall == 0.0)
        self.E_x = jnp.asarray(X.mean(0))
        self.E_x2 = jnp.asarray((X ** 2).mean(0))
        self.Var_x2 = jnp.asarray((X ** 2).var(0))
        # closed form vs draws: this is the check that licenses the sampled
        # fourth moment, which has no comparably simple closed form
        self.truth_check = float(np.max(np.abs(
            np.asarray(self.E_x2) - np.diag(E_xx_an)) / np.diag(E_xx_an)))
        self.truth_check_mean = float(np.max(np.abs(
            np.asarray(self.E_x) - E_x_an) / (np.abs(E_x_an) + 1e-12)))
        self.E_x2_analytic = jnp.asarray(np.diag(E_xx_an))
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.cov = jnp.asarray(np.cov(X.T))
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())

    def exact_draws(self, n, seed=0):
        """i.i.d. draws from the target by rejection from N(0, Sigma).

        Acceptance probability exp(barrier) <= 1, so this is exact for any wall
        width, and reduces to the indicator (~50% acceptance) when wall = 0.
        """
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(np.asarray(self.cov_full))
        a = np.asarray(self.a)
        out, got = [], 0
        while got < n:
            m = int((n - got) * 2.4) + 1000
            Z = rng.standard_normal((m, self.d)) @ L.T
            t = Z @ a - self.c
            if self.wall == 0.0:
                keep = t >= 0
            else:
                bar = -0.5 * (np.minimum(t, 0.0) / (self.wall * self.s_a)) ** 2
                keep = rng.random(m) < np.exp(bar)
            Z = Z[keep]
            out.append(Z); got += Z.shape[0]
        return np.concatenate(out)[:n]

    # ---- target --------------------------------------------------------
    def logdensity(self, x):
        q = -0.5 * x @ (self.prec @ x)
        t = self.a @ x - self.c
        if self.wall == 0.0:
            return jnp.where(t >= 0, q, NEG)
        return q - 0.5 * (jnp.minimum(t, 0.0) / (self.wall * self.s_a)) ** 2

    def residual(self, X):
        """r with log p = -0.5 ||r||^2 exactly (soft wall only): the whitened
        Gaussian part plus the one-sided barrier as one extra component."""
        assert self.wall > 0.0, "hard wall has no finite residual"
        from scipy.linalg import solve_triangular
        X = np.asarray(X)
        L = np.linalg.cholesky(np.asarray(self.cov_full))
        w = solve_triangular(L, X.T, lower=True).T
        t = X @ np.asarray(self.a) - self.c
        bar = np.minimum(t, 0.0) / (self.wall * self.s_a)
        return np.concatenate([w, bar[:, None]], axis=1)

    def sample_init(self, key):
        """Over-dispersed start, forced to satisfy the constraint.

        Starting outside the support would give the whole ensemble a flat
        log density and no gradient, which is a property of the initialisation
        rather than of the force being tested.
        """
        z = 2.0 * self.scale * jax.random.normal(key, (self.d,))
        t = self.a @ z - self.c
        return jnp.where(t >= 0, z, z - 2.0 * t * self.a)   # reflect inside


@dataclass
class CurvedBounded:
    """Haario banana with one coordinate bounded below: a curved degeneracy
    and a hard boundary in the same target."""
    d: int
    b: float = 0.01
    s1: float = 10.0
    bound_dim: int = 1
    c: float = 0.0
    wall: float = 0.0
    n_truth: int = 4_000_000
    name: str = ""

    def __post_init__(self):
        X = self.exact_draws(self.n_truth, seed=999)
        self.E_x = jnp.asarray(X.mean(0))
        self.E_x2 = jnp.asarray((X ** 2).mean(0))
        self.Var_x2 = jnp.asarray((X ** 2).var(0))
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.cov = jnp.asarray(np.cov(X.T))
        self.kappa = float(self.E_x2.max() / self.E_x2.min())
        if not self.name:
            self.name = (f"curvbnd_d{self.d}_b{self.b:g}"
                         + (f"_w{self.wall:g}" if self.wall else "_hard"))

    def exact_draws(self, n, seed=0):
        rng = np.random.default_rng(seed)
        out, got = [], 0
        while got < n:
            m = int((n - got) * 2.4) + 1000
            u = self.s1 * rng.standard_normal((m, 1))
            z = rng.standard_normal((m, self.d - 1))
            y = z - self.b * (u ** 2 - self.s1 ** 2)
            X = np.concatenate([u, y], axis=1)
            t = X[:, self.bound_dim] - self.c
            if self.wall == 0.0:
                X = X[t >= 0]
            else:
                X = X[rng.random(X.shape[0]) < np.exp(
                    -0.5 * (np.minimum(t, 0.0) / self.wall) ** 2)]
            out.append(X); got += X.shape[0]
        return np.concatenate(out)[:n]

    def logdensity(self, y):
        u = y[0]
        shift = self.b * (u ** 2 - self.s1 ** 2)
        q = -0.5 * (u / self.s1) ** 2 - 0.5 * jnp.sum((y[1:] + shift) ** 2)
        t = y[self.bound_dim] - self.c
        if self.wall == 0.0:
            return jnp.where(t >= 0, q, NEG)
        return q - 0.5 * (jnp.minimum(t, 0.0) / self.wall) ** 2

    def sample_init(self, key):
        z = 2.0 * self.scale * jax.random.normal(key, (self.d,))
        return z.at[self.bound_dim].set(
            jnp.abs(z[self.bound_dim] - self.c) + self.c)


@dataclass
class CurvedBanana:
    """Plain Haario banana, exposed here so stage-2 scripts can request a
    curvature by name and get analytic moments (same formulas as fdlaps)."""
    d: int
    b: float = 0.02
    s1: float = 10.0
    name: str = ""

    def __post_init__(self):
        from fdlaps import Banana
        self._inner = Banana(d=self.d, b=self.b, s1=self.s1)
        for k in ("E_x2", "Var_x2", "var", "scale", "cov", "kappa"):
            setattr(self, k, getattr(self._inner, k))
        self.logdensity = self._inner.logdensity
        self.sample_init = self._inner.sample_init
        if not self.name:
            self.name = f"banana_d{self.d}_b{self.b:g}"


@dataclass
class Funnel:
    """Neal's funnel, mildly tempered.

        v ~ N(0, sigma_v^2),   x_i | v ~ N(0, e^v)   i = 1 .. d-1

    sigma_v = 2 rather than Neal's 3: the conditional scale still spans
    e^{-4}..e^{+4} (a ~3000x range over +-2 sigma), which is genuinely hard, but
    it is not the near-degenerate neck of the sigma_v = 3 version.

    Exactly a sum of squares, so EKI applies.  Completing the square in v,

        log p = -0.5 [ ((v + c)/sigma_v)^2 + sum_i x_i^2 e^{-v} ] + const,
        c = sigma_v^2 (d - 1) / 2

    -- the -(d-1) v / 2 log-determinant term is what shifts the v residual's
    centre to -c.  Note E[-2 log p] = d + c^2/sigma_v^2, NOT d: the sec. 70
    inflation rule needs its constant measured, not assumed.

    Truth is analytic: E[v^2] = sigma_v^2, E[x_i^2] = E[e^v] = e^{sigma_v^2/2}.
    """
    d: int
    sigma_v: float = 2.0
    c: float = 0.0
    seed: int = 0
    n_truth: int = 4_000_000
    name: str = ""

    def __post_init__(self):
        self.cshift = self.sigma_v ** 2 * (self.d - 1) / 2.0
        self.E_x2 = jnp.asarray(
            [self.sigma_v ** 2] + [float(np.exp(self.sigma_v ** 2 / 2.0))] * (self.d - 1))
        self.E_x = jnp.zeros(self.d)
        self.Var_x2 = self.E_x2
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())
        if not self.name:
            self.name = f"funnel_d{self.d}_s{self.sigma_v:g}"

    def logdensity(self, x):
        v, z = x[0], x[1:]
        return (-0.5 * (v / self.sigma_v) ** 2
                - 0.5 * jnp.sum(jnp.square(z)) * jnp.exp(-v)
                - 0.5 * (self.d - 1) * v)

    def residual(self, X):
        """MISFIT residual for EKI: r = [v/sigma_v, x_i e^{-v/2}], i.e.

            log p = -0.5 ||r||^2  -  (d-1) v / 2

        The log-determinant term is deliberately EXCLUDED.  Folding it in by
        completing the square is algebraically exact but numerically ruinous for
        EKI: it inserts a fake observation of magnitude c/sigma_v = 36, which
        alone is 1296 of ||r||^2 = 1333, so the Kalman update spends everything
        fitting it and drives v toward -c.  Measured: with the shift EKI reaches
        t = 0.07 in 120 iterations and v error +15; without it, t = 1 in 11-34
        iterations and v error -0.28.

        This is legitimate because EKI is only a basin finder -- the surrogate
        trains on TRUE log p values and phase 2 is Metropolis-corrected against
        the true density.  It also matches how EKI is built in practice, from
        data misfits with a fixed covariance rather than from a full posterior.
        """
        X = np.asarray(X)
        v, z = X[:, 0], X[:, 1:]
        return np.concatenate([(v / self.sigma_v)[:, None],
                               z * np.exp(-0.5 * v)[:, None]], axis=1)

    def sample_init(self, key):
        return 2.0 * self.scale * jax.random.normal(key, (self.d,))

    def exact_draws(self, n, seed=0):
        rng = np.random.default_rng(seed)
        v = rng.normal(0.0, self.sigma_v, n)
        z = rng.normal(0.0, 1.0, (n, self.d - 1)) * np.exp(0.5 * v)[:, None]
        return np.concatenate([v[:, None], z], axis=1)


@dataclass
class HybridRosenbrock:
    """Hybrid Rosenbrock (Pagani, Wiegand & Nadarajah 2019) -- a standard
    high-dimensional MCMC benchmark, and the hardest target in this project.

        log p = -a (x_0 - mu)^2 - b * sum_{j,i} (x_{j,i} - x_{j,i-1}^2)^2

    n2 parallel chains of length n1-1 hang off a shared head x_0, so
    d = n2 (n1 - 1) + 1.  Every link is a Rosenbrock ridge, and the ridges
    COMPOUND along each chain: the conditional mean of a coordinate is the SQUARE
    of its parent, so curvature multiplies with depth.  That is qualitatively
    harder than anything tested here so far -- the aniso target is anisotropic
    plus one bend, the funnel is scale-heterogeneous but linear in its
    conditionals.

    Why it suits this project specifically:
      * EXACTLY samplable, so `exact_draws` gives exact truth:
            x_0 ~ N(mu, 1/2a),  x_{j,i} | x_{j,i-1} ~ N(x_{j,i-1}^2, 1/2b)
      * EXACTLY -0.5 ||r||^2 with no log-determinant term, so EKI applies with no
        misfit approximation (unlike the funnel, see Funnel.residual).
      * difficulty is tunable through b (ridge narrowness) and n1 (depth).
    """
    d: int = 37
    n1: int = 3
    mu: float = 1.0
    a: float = 0.5
    b: float = 5.0
    seed: int = 0
    n_truth: int = 4_000_000
    name: str = ""

    def __post_init__(self):
        assert (self.d - 1) % (self.n1 - 1) == 0, "d must be n2(n1-1)+1"
        self.n2 = (self.d - 1) // (self.n1 - 1)
        # parent index of each coordinate (0 = the shared head)
        par = [-1]
        for j in range(self.n2):
            for i in range(self.n1 - 1):
                par.append(0 if i == 0 else 1 + j * (self.n1 - 1) + i - 1)
        self.parent = np.asarray(par)
        self._truth()
        if not self.name:
            self.name = f"hrosen_d{self.d}_n{self.n1}_b{self.b:g}"

    def _truth(self):
        X = self.exact_draws(self.n_truth, seed=20260911 + self.d)
        self.E_x = jnp.asarray(X.mean(0))
        self.E_x2 = jnp.asarray((X ** 2).mean(0))
        self.Var_x2 = jnp.asarray((X ** 2).var(0))
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.c = 0.0
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())

    def logdensity(self, x):
        q = -self.a * (x[0] - self.mu) ** 2
        par = jnp.asarray(self.parent)
        r = x[1:] - jnp.square(x[par[1:]])
        return q - self.b * jnp.sum(jnp.square(r))

    def residual(self, X):
        X = np.asarray(X)
        r0 = np.sqrt(2.0 * self.a) * (X[:, 0] - self.mu)
        r = np.sqrt(2.0 * self.b) * (X[:, 1:] - X[:, self.parent[1:]] ** 2)
        return np.concatenate([r0[:, None], r], axis=1)

    def sample_init(self, key):
        return self.E_x + 2.0 * self.scale * jax.random.normal(key, (self.d,))

    def exact_draws(self, n, seed=0):
        rng = np.random.default_rng(seed)
        X = np.empty((n, self.d))
        X[:, 0] = self.mu + rng.normal(0, 1, n) / np.sqrt(2 * self.a)
        s = 1.0 / np.sqrt(2 * self.b)
        for k in range(1, self.d):
            X[:, k] = X[:, self.parent[k]] ** 2 + rng.normal(0, s, n)
        return X


class PocoRosen:
    """pocoMC's benchmark Rosenbrock (Karamanis et al. 2022 eq. 18 / README), EXACTLY:
        log L = -sum_i [10 (x_{2i-1}^2 - x_{2i})^2 + (x_{2i-1} - 1)^2],  prior U(-10, 10)^d
    = d/2 independent bananas.  logdensity is -inf outside the box (MH is exact on the
    truncated posterior); `residual` is the least-squares form (-0.5||r||^2 = log L) that
    EKI uses, which does not see the box.  sample_init draws from the PRIOR, the same
    cold start pocoMC uses.  Truth: exact iid draws incl. the truncation."""

    def __init__(self, d=20, n_truth=2_000_000):
        import bench_targets as BT
        self.d, self.name, self.c = d, f"pocorosen_d{d}", 0.0
        self.box = 10.0                      # prior support |x_i| <= 10 (bench clamps starts into it)
        self._bt = BT.PocoRosen(d)
        X = self._bt.exact_draws(n_truth, seed=20260928 + d)
        self.E_x = jnp.asarray(X.mean(0))
        self.E_x2 = jnp.asarray((X ** 2).mean(0))
        self.Var_x2 = jnp.asarray((X ** 2).var(0))
        self.var, self.scale = self.E_x2, jnp.sqrt(self.E_x2)
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())

    def logdensity(self, x):
        a, b = x[::2], x[1::2]
        lp = -jnp.sum(10.0 * jnp.square(a * a - b) + jnp.square(a - 1.0))
        return jnp.where(jnp.all(jnp.abs(x) <= 10.0), lp, -jnp.inf)

    def residual(self, X):
        X = np.asarray(X)
        a, b = X[:, ::2], X[:, 1::2]
        return np.concatenate([np.sqrt(20.0) * (a * a - b), np.sqrt(2.0) * (a - 1.0)], axis=1)

    def sample_init(self, key):
        return jax.random.uniform(key, (self.d,), minval=-10.0, maxval=10.0)

    def exact_draws(self, n, seed=0):
        return self._bt.exact_draws(n, seed)


def build(t):
    kind = t["kind"]
    if kind == "cosmo":            # the real DESI+DESY5+Planck+ACT w0wa posterior
        import cosmotarget
        return cosmotarget.CosmoW0Wa(wall=t.get("wall", 0.1),
                                     init=t.get("init", "ref"),
                                     n_truth=t.get("n_truth", 1_000_000))
    if kind == "halfgauss":
        return HalfGaussian(d=t["d"], kappa=t.get("kappa", 100.0), c=t.get("c", 0.0),
                            wall=t.get("wall", 0.0),
                            n_truth=t.get("n_truth", 4_000_000))
    if kind == "curvbnd":
        return CurvedBounded(d=t["d"], b=t.get("b", 0.01), c=t.get("c", 0.0),
                             wall=t.get("wall", 0.0),
                             n_truth=t.get("n_truth", 4_000_000))
    if kind == "aniso":
        return AnisoCurvedBounded(d=t["d"], b=t.get("b", 0.012),
                                  kappa=t.get("kappa", 100.0),
                                  wall=t.get("wall", 0.1),
                                  n_truth=t.get("n_truth", 4_000_000))
    if kind == "curvbanana":
        return CurvedBanana(d=t["d"], b=t.get("b", 0.02))
    if kind == "pocorosen":
        return PocoRosen(d=t.get("d", 20), n_truth=t.get("n_truth", 2_000_000))
    if kind == "hrosen":
        return HybridRosenbrock(d=t["d"], n1=t.get("n1", 3), a=t.get("a", 0.5),
                                b=t.get("b", 5.0), mu=t.get("mu", 1.0),
                                n_truth=t.get("n_truth", 4_000_000))
    if kind == "funnel":
        return Funnel(d=t["d"], sigma_v=t.get("sigma_v", 2.0),
                      n_truth=t.get("n_truth", 4_000_000))
    raise ValueError(kind)


@dataclass
class AnisoCurvedBounded:
    """Curved + bounded + anisotropic, with Gaussian nuisance directions.

    Three difficulties at once, none of them pathological:
      x[0]      u ~ N(0, s1^2)          -- the bending coordinate, variance s1^2
      x[1]      y = z - b(u^2 - s1^2)   -- bent AND bounded below at c
      x[2:]     Gaussian nuisance, log-spaced eigenvalues over `kappa`, rotated
                so the anisotropy is not axis-aligned

    The nuisance block is INDEPENDENT of (u, y), which is what keeps exact
    i.i.d. sampling available: draw the banana pair, draw the nuisance block,
    accept on the barrier.  The sampler is not told about the independence --
    it sees a d-dimensional target with condition number ~kappa, a curved
    degeneracy in one plane and a wall in another.

    `wall` is the one-sided quadratic barrier width, in units of sd(y); a hard
    wall (wall=0) is not usable by LAPS at all (see RESULTS.md sec. 28).
    """
    d: int
    b: float = 0.012
    s1: float = 10.0
    kappa: float = 100.0
    c: float = 0.0
    wall: float = 0.1
    seed: int = 0
    n_truth: int = 4_000_000
    name: str = ""

    def __post_init__(self):
        dn = self.d - 2
        assert dn >= 1, "need at least one nuisance direction"
        evals = jnp.geomspace(1.0, self.kappa, dn)
        Q = _rot(dn, self.seed + 5)
        self.cov_n = Q @ jnp.diag(evals) @ Q.T
        self.prec_n = Q @ jnp.diag(1.0 / evals) @ Q.T
        self.L_n = jnp.linalg.cholesky(self.cov_n)
        self.sd_y = float(np.sqrt(1.0 + 2.0 * self.b ** 2 * self.s1 ** 4))
        self._truth()
        if not self.name:
            self.name = (f"aniso_d{self.d}_b{self.b:g}_k{self.kappa:g}"
                         + (f"_w{self.wall:g}" if self.wall else "_hard"))

    def _truth(self):
        X = self.exact_draws(self.n_truth, seed=20250908 + self.d)
        self.E_x = jnp.asarray(X.mean(0))
        self.E_x2 = jnp.asarray((X ** 2).mean(0))
        self.Var_x2 = jnp.asarray((X ** 2).var(0))
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.cov = jnp.asarray(np.cov(X.T))
        self.kappa_eff = float(self.E_x2.max() / self.E_x2.min())

    def exact_draws(self, n, seed=0):
        rng = np.random.default_rng(seed)
        Ln = np.asarray(self.L_n)
        out, got = [], 0
        while got < n:
            m = int((n - got) * 2.4) + 1000
            u = self.s1 * rng.standard_normal((m, 1))
            z = rng.standard_normal((m, 1))
            y = z - self.b * (u ** 2 - self.s1 ** 2)
            t = (y[:, 0] - self.c)
            if self.wall == 0.0:
                keep = t >= 0
            else:
                bar = -0.5 * (np.minimum(t, 0.0) / (self.wall * self.sd_y)) ** 2
                keep = rng.random(m) < np.exp(bar)
            nz = rng.standard_normal((m, self.d - 2)) @ Ln.T
            X = np.concatenate([u, y, nz], axis=1)[keep]
            out.append(X); got += X.shape[0]
        return np.concatenate(out)[:n]

    def logdensity(self, x):
        u, y, nz = x[0], x[1], x[2:]
        q = (-0.5 * (u / self.s1) ** 2
             - 0.5 * (y + self.b * (u ** 2 - self.s1 ** 2)) ** 2
             - 0.5 * nz @ (self.prec_n @ nz))
        t = y - self.c
        if self.wall == 0.0:
            return jnp.where(t >= 0, q, NEG)
        return q - 0.5 * (jnp.minimum(t, 0.0) / (self.wall * self.sd_y)) ** 2

    def sample_init(self, key):
        z = 2.0 * self.scale * jax.random.normal(key, (self.d,))
        return z.at[1].set(jnp.abs(z[1] - self.c) + self.c)
