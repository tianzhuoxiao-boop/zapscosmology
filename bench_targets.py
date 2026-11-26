"""sec. 105: benchmark targets behind the black-box interface run_real.py uses
(`--target bench:<name>`): value only, no gradient.  Each also exposes
`logdensity_jax` -- used ONLY by the exact-force reference arm
(--oracle-surrogate) -- and truth for scoring (`exact_draws` or a reference file).

The only scale ever handed to the method is `proposal` = 1 per coordinate.

  hrosen   Hybrid Rosenbrock (Pagani et al. 2019), n1=3, n2=5 -> d=11, a=0.5, b=5:
           compounding curved ridges, heavy tails.  Exact iid draws.
  sv       Stochastic volatility, T=100 synthetic returns, NON-CENTRED:
           (mu, atanh(phi), log sigma, z_1..T) -> d=103.  Truth: exact-gradient
           NUTS (sv_ref.py -> ref_sv.npz).
  hdgauss  Gaussian d=200, sd log-uniform in [0.5, 2], random rotation, random mean.
  illgauss Gaussian d=50, sd log-uniform in [1e-2, 1e2] (covariance condition
           1e8), random rotation.
"""
import os
import numpy as np
import jax, jax.numpy as jnp


_POOLS = []                                           # MPI pools opened by the pooled targets (closed by hard_exit)


def hard_exit(code=0):
    """Leave without Python interpreter teardown (CAMB/JAX/MPI segfault there after the outputs are saved: jobs 61245982, 61370719).
    2026-11-16 rewrite: back to the shutdown the gradfree runs always used -- pocomc pool.close() on the master + MPI_Finalize on
    EVERY rank (Finalize guarantees the close messages are delivered) -- and only then os._exit, skipping just the teardown.
    The 2026-11-15 variants skipped Finalize and hung: Ibarrier (job 61374386) and isend-drain (job 61442641: master exited,
    workers 1-255 never got the close, 2 h allocation burned).  A 120 s watchdog aborts the step if Finalize itself blocks."""
    import sys, threading
    sys.stdout.flush(); sys.stderr.flush()
    try:
        from mpi4py import MPI
        def _abort():
            print(f"[hard_exit] MPI shutdown did not finish in 120 s -> MPI Abort", flush=True)
            MPI.COMM_WORLD.Abort(code if code else 1)
        wd = threading.Timer(120.0, _abort); wd.daemon = True; wd.start()
        for p in _POOLS:
            if p.is_master():
                p.close()                     # pocomc: send the close (None) to every worker
        if not MPI.Is_finalized():
            MPI.Finalize()                    # collective shutdown on every rank: the closes are delivered before anyone leaves
        wd.cancel()
    except Exception as e:
        print(f"[hard_exit] MPI shutdown failed: {e!r}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


jax.config.update("jax_enable_x64", True)


class _Base:
    kind = "bench"

    def _residual_one(self, x):
        raise RuntimeError("benchmark targets have no residual model: use --boot-method pnewton")

    def residual(self, X):
        raise RuntimeError("benchmark targets have no residual model: use --boot-method pnewton")

    def logpost(self, x):
        x = np.asarray(x, float)
        if not np.all(np.isfinite(x)) or np.any(x < self.lo) or np.any(x > self.hi):
            return -np.inf
        v = float(self._lp(x))
        return v if np.isfinite(v) else -np.inf

    def sample_init(self, n, seed=0, mode="ref"):
        """Cold start: N(0, proposal^2) around the origin -- nothing truth-derived."""
        rng = np.random.default_rng(seed)
        return np.clip(rng.normal(size=(n, self.d)) * self.proposal, self.lo, self.hi)


# --------------------------------------------------------------------- Gaussians
class Gauss(_Base):
    def __init__(self, d, sd_lo, sd_hi, mean_scale, seed, name):
        rng = np.random.default_rng(seed)
        self.d, self.name = d, name
        sd = np.exp(rng.uniform(np.log(sd_lo), np.log(sd_hi), d))
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        self.mu = mean_scale * rng.normal(size=d)
        self.cov = (Q * sd ** 2) @ Q.T
        self.prec = (Q / sd ** 2) @ Q.T
        self.L = Q * sd                                   # cov = L L^T
        self.pnames = [f"x{i}" for i in range(d)]
        B = 10.0 * max(sd_hi, 1.0) * 100
        self.lo, self.hi = np.full(d, -B), np.full(d, B)
        self.proposal = np.ones(d)
        self._P = jnp.asarray(self.prec); self._m = jnp.asarray(self.mu)

    def _lp(self, x):
        r = x - self.mu
        return -0.5 * r @ self.prec @ r

    def logdensity_jax(self, x):
        r = x - self._m
        return -0.5 * r @ self._P @ r

    def exact_draws(self, n, seed=0):
        return self.mu + np.random.default_rng(seed).normal(size=(n, self.d)) @ self.L.T


# ---------------------------------------------------------------- Hybrid Rosenbrock
class HRosen(_Base):
    def __init__(self, n1=3, n2=5, a=0.5, b=5.0, mu=1.0):
        self.n1, self.n2, self.a, self.b, self.m0 = n1, n2, a, b, mu
        self.d = n2 * (n1 - 1) + 1
        par = [-1]
        for j in range(n2):
            for i in range(n1 - 1):
                par.append(0 if i == 0 else 1 + j * (n1 - 1) + i - 1)
        self.parent = np.asarray(par)
        self.name = f"hrosen_d{self.d}"
        self.pnames = [f"x{i}" for i in range(self.d)]
        self.lo, self.hi = np.full(self.d, -1e4), np.full(self.d, 1e4)
        self.proposal = np.ones(self.d)
        self._par = jnp.asarray(self.parent[1:])

    def _lp(self, x):
        r = x[1:] - x[self.parent[1:]] ** 2
        return -self.a * (x[0] - self.m0) ** 2 - self.b * np.sum(r * r)

    def logdensity_jax(self, x):
        r = x[1:] - jnp.square(x[self._par])
        return -self.a * (x[0] - self.m0) ** 2 - self.b * jnp.sum(jnp.square(r))

    def exact_draws(self, n, seed=0):
        rng = np.random.default_rng(seed)
        X = np.empty((n, self.d))
        X[:, 0] = rng.normal(self.m0, np.sqrt(0.5 / self.a), n)
        for k in range(1, self.d):
            X[:, k] = rng.normal(X[:, self.parent[k]] ** 2, np.sqrt(0.5 / self.b))
        return X



# ------------------------------------------------- pocoMC benchmark Rosenbrock
class PocoRosen(_Base):
    """pocoMC's Rosenbrock (Karamanis et al. 2022 eq. 18; README): d/2 INDEPENDENT pairs,
    log L = -sum_i [10 (x_{2i-1}^2 - x_{2i})^2 + (x_{2i-1} - 1)^2], prior U(-10, 10)^d
    (flat inside the box -> log post = log L; the box is the hard support)."""

    def __init__(self, d=20, bcoef=10.0):
        assert d % 2 == 0
        self.bc = float(bcoef)                 # ridge coefficient: 10 = pocoMC; smaller = milder
        self.d, self.name = d, f"pocorosen_d{d}" + ("" if self.bc == 10.0 else f"_b{self.bc:g}")
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -10.0), np.full(d, 10.0)
        self.proposal = np.ones(d)

    def _lp(self, x):
        a, b = x[::2], x[1::2]
        return -np.sum(self.bc * (a * a - b) ** 2 + (a - 1.0) ** 2)

    def logdensity_jax(self, x):
        a, b = x[::2], x[1::2]
        return -jnp.sum(self.bc * (a * a - b) ** 2 + (a - 1.0) ** 2)

    def exact_draws(self, n, seed=0):
        """Exact iid draws INCLUDING the box: x_odd from its truncated marginal
        exp(-(a-1)^2) [Phi((10-a^2)/s) - Phi((-10-a^2)/s)] on [-10, 10] (fine-grid
        inverse CDF), then x_even | a ~ N(a^2, s^2) truncated to [-10, 10]; s = 1/sqrt(20)."""
        from scipy.stats import norm, truncnorm
        rng, s = np.random.default_rng(seed), np.sqrt(1.0 / (2.0 * self.bc))
        g = np.linspace(-10, 10, 2_000_001)
        w = np.exp(-(g - 1) ** 2) * (norm.cdf((10 - g * g) / s) - norm.cdf((-10 - g * g) / s))
        c = np.cumsum(w); c /= c[-1]
        X = np.empty((n, self.d))
        for k in range(0, self.d, 2):
            a = np.interp(rng.uniform(size=n), c, g)
            X[:, k] = a
            X[:, k + 1] = truncnorm.rvs((-10 - a * a) / s, (10 - a * a) / s, loc=a * a, scale=s,
                                        random_state=rng)
        return X

# ------------------------------------------------------------ Stochastic volatility
class StochVol(_Base):
    """y_t ~ N(0, exp(h_t)),  h_1 = mu + sigma z_1 / sqrt(1-phi^2),
    h_t = mu + phi (h_{t-1} - mu) + sigma z_t,  z_t ~ N(0,1)  (non-centred).
    Priors: mu ~ N(0, 3^2); (phi+1)/2 ~ Beta(20, 1.5); sigma ~ HalfCauchy(0, 2).
    Sampled: (mu, u = atanh(phi), s = log sigma, z_1..T) with Jacobians."""

    def __init__(self, T=100, seed=1, mu=-1.0, phi=0.95, sigma=0.25):
        rng = np.random.default_rng(seed)
        h = np.empty(T); h[0] = mu + sigma / np.sqrt(1 - phi ** 2) * rng.normal()
        for t in range(1, T):
            h[t] = mu + phi * (h[t - 1] - mu) + sigma * rng.normal()
        self.y = np.exp(h / 2) * rng.normal(size=T)
        self.T, self.d, self.name = T, T + 3, f"sv_T{T}"
        self.pnames = ["mu", "atanh_phi", "log_sigma"] + [f"z{t}" for t in range(T)]
        self.lo = np.concatenate([[-30.0, -8.0, -10.0], np.full(T, -30.0)])
        self.hi = np.concatenate([[30.0, 8.0, 5.0], np.full(T, 30.0)])
        self.proposal = np.ones(self.d)
        self._y2 = jnp.asarray(self.y ** 2)

    def _lp_generic(self, x, xp):
        mu, u, s, z = x[0], x[1], x[2], x[3:]
        phi, sig = xp.tanh(u), xp.exp(s)
        e = sig * z
        e0 = e[0] / xp.sqrt(1 - phi ** 2)

        def scan_np(e):                                   # h_t - mu = phi (h_{t-1} - mu) + e_t
            out = np.empty_like(e); out[0] = e0
            for t in range(1, len(e)):
                out[t] = phi * out[t - 1] + e[t]
            return out
        if xp is np:
            dev = scan_np(e)
            y2 = self.y ** 2
        else:
            def step(c, et):
                c = phi * c + et
                return c, c
            _, rest = jax.lax.scan(step, e0, e[1:])
            dev = jnp.concatenate([jnp.atleast_1d(e0), rest])
            y2 = self._y2
        h = mu + dev
        ll = -0.5 * xp.sum(h + y2 * xp.exp(-h))
        lp = -0.5 * (mu / 3.0) ** 2
        lp += 19.0 * xp.log((1 + phi) / 2) + 0.5 * xp.log((1 - phi) / 2) + xp.log(1 - phi ** 2)
        lp += -xp.log1p((sig / 2.0) ** 2) + s
        lp += -0.5 * xp.sum(z * z)
        return ll + lp

    def _lp(self, x):
        return self._lp_generic(x, np)

    def logdensity_jax(self, x):
        return self._lp_generic(x, jnp)


# ------------------------------------------------------------ Lange (2023) nautilus benchmarks
class LogGammaLange(_Base):
    """Lange 2023 (nautilus) LogGamma, d=30, prior U(-5,5)^d: L = 10^d prod_i L_i with
    L_1 = [lgam(1,1/3,1/30) + lgam(1,2/3,1/30)]/2, L_2 = [N(1/3,1/30) + N(2/3,1/30)]/2,
    L_3..L_{d/2+1} = lgam(1,2/3,1/30), rest N(2/3,1/30); lgam(c,mu,s) = scipy.stats.loggamma(c, mu, s).
    log Z = 0 (the box holds essentially all mass).  4 modes (dims 1, 2 bimodal, 10 sd apart)."""

    def __init__(self, d=30):
        self.d, self.name = d, f"loggamma_d{d}"
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -5.0), np.full(d, 5.0)
        self.proposal = np.ones(d)
        self.nlg = d // 2 + 1                        # dims 3..d/2+1 (1-based) are log-gamma -> 0-based 2..d/2
        self.lognorm = d * np.log(10.0)

    def _lp_generic(self, x, xp):
        s = 1.0 / 30.0
        lg = lambda v, mu: (v - mu) / s - xp.exp((v - mu) / s) - np.log(s)          # c = 1: Gamma(1) = 1
        ln = lambda v, mu: -0.5 * ((v - mu) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)
        l1 = xp.logaddexp(lg(x[..., 0], 1 / 3), lg(x[..., 0], 2 / 3)) - np.log(2.0)
        l2 = xp.logaddexp(ln(x[..., 1], 1 / 3), ln(x[..., 1], 2 / 3)) - np.log(2.0)
        l3 = xp.sum(lg(x[..., 2:self.nlg], 2 / 3), -1)
        l4 = xp.sum(ln(x[..., self.nlg:], 2 / 3), -1)
        return l1 + l2 + l3 + l4 + self.lognorm

    def _lp(self, x):
        return self._lp_generic(np.asarray(x, float), np)

    def logdensity_jax(self, x):
        return self._lp_generic(x, jnp)

    def exact_draws(self, n, seed=0):
        from scipy.stats import loggamma
        rng, s = np.random.default_rng(seed), 1.0 / 30.0
        X = np.empty((n, self.d))
        X[:, 0] = loggamma.rvs(1.0, loc=np.where(rng.uniform(size=n) < .5, 1 / 3, 2 / 3), scale=s, random_state=rng)
        X[:, 1] = rng.normal(np.where(rng.uniform(size=n) < .5, 1 / 3, 2 / 3), s)
        X[:, 2:self.nlg] = loggamma.rvs(1.0, loc=2 / 3, scale=s, size=(n, self.nlg - 2), random_state=rng)
        X[:, self.nlg:] = rng.normal(2 / 3, s, size=(n, self.d - self.nlg))
        assert np.all(np.abs(X) < 5), "box truncation would matter"
        return X


class FunnelLange(_Base):
    """Lange 2023 correlated funnel, d=20, prior U(-10,10)^d: L = 20^d N(x1|0,1) N(x_2..d | 0, e^x1 M),
    M_ii = 1, M_ij = 0.95.  log Z = 0 up to the (small) mass outside the box."""

    def __init__(self, d=20, rho=0.95):
        self.d, self.name, self.rho = d, f"funnel_d{d}", rho
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -10.0), np.full(d, 10.0)
        self.proposal = np.ones(d)
        n = d - 1; a, b = 1.0 - rho, rho                 # M = a I + b 11^T
        self.n, self.a, self.c = n, a, b / (a + n * b)   # M^-1 = (I - c 11^T) / a
        self.logdetM = (n - 1) * np.log(a) + np.log(a + n * b)
        self.lognorm = d * np.log(20.0)
        self.LM = np.linalg.cholesky(a * np.eye(n) + b * np.ones((n, n)))

    def _lp_generic(self, x, xp):
        v, r = x[..., 0], x[..., 1:]
        q = (xp.sum(r * r, -1) - self.c * xp.sum(r, -1) ** 2) / self.a
        return (-0.5 * v * v - 0.5 * np.log(2 * np.pi) - 0.5 * xp.exp(-v) * q - 0.5 * self.n * v
                - 0.5 * self.logdetM - 0.5 * self.n * np.log(2 * np.pi) + self.lognorm)

    def _lp(self, x):
        return self._lp_generic(np.asarray(x, float), np)

    def logdensity_jax(self, x):
        return self._lp_generic(x, jnp)

    def exact_draws(self, n, seed=0):
        """iid from the funnel, truncated to the box by rejection (prior support)"""
        rng, out, got = np.random.default_rng(seed), [], 0
        while got < n:
            v = rng.normal(size=2 * n)
            X = np.c_[v, np.exp(v / 2)[:, None] * (rng.normal(size=(2 * n, self.n)) @ self.LM.T)]
            X = X[np.all(np.abs(X) <= 10, 1)]; out.append(X); got += len(X)
        return np.concatenate(out)[:n]


class CoupledRosen(_Base):
    """Nautilus paper (Lange 2023, Sec. 4.5, eq. 22) coupled Rosenbrock, d=10:
    log L = -sum_{i=1}^{d-1} [(1 - x_i)^2 + 100 (x_{i+1} - x_i^2)^2], prior U(-5,5)^d (paper log Z ~ -43.15).
    No exact sampler: reference draws come from long exact-gradient NUTS (ref_nuts.py), offline only."""

    def __init__(self, d=10):
        self.d, self.name = d, f"crosen_d{d}"
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -5.0), np.full(d, 5.0)
        self.proposal = np.ones(d)

    def _lp_generic(self, x, xp):
        a, b = x[..., :-1], x[..., 1:]
        return -xp.sum((1.0 - a) ** 2 + 100.0 * (b - a * a) ** 2, -1)

    def loglike(self, X):
        return self._lp_generic(np.asarray(X, float), np)

    def _lp(self, x):
        return self._lp_generic(np.asarray(x, float), np)

    def logdensity_jax(self, x):
        return self._lp_generic(x, jnp)

    def prior_draws(self, n, seed):
        return np.random.default_rng(seed).uniform(self.lo, self.hi, (n, self.d))

    def nautilus_prior(self):
        return [(float(l), float(h)) for l, h in zip(self.lo, self.hi)]


class LogReg(_Base):
    """30-D Bayesian logistic regression (intercept + 29 correlated predictors), fixed synthetic data (seed 20261012):
    n=500, predictors ~ N(0, S) with AR(1) correlation rho=0.8 (standardised), beta_true ~ N(0, 0.5^2), y ~ Bernoulli.
    Prior beta ~ N(0, 1) iid (no box).  log post = log L + log prior; ONE call = one evaluation of log L (+ the
    analytic prior).  No exact sampler: reference from long exact-gradient NUTS (ref_nuts.py), offline only."""

    def __init__(self, d=30, n=500, rho=0.8, seed=20261012):
        rng = np.random.default_rng(seed)
        p = d - 1
        S = rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
        Z = rng.normal(size=(n, p)) @ np.linalg.cholesky(S).T
        Z = (Z - Z.mean(0)) / Z.std(0)
        self.Xd = np.c_[np.ones(n), Z]
        self.beta_true = rng.normal(0, 0.5, d)
        self.y = (rng.uniform(size=n) < 1 / (1 + np.exp(-self.Xd @ self.beta_true))).astype(float)
        self.d, self.name, self.n = d, f"logreg_d{d}", n
        self.pnames = [f"b{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -np.inf), np.full(d, np.inf)
        self.proposal = np.ones(d)
        self.Xj, self.yj = jnp.asarray(self.Xd), jnp.asarray(self.y)

    def loglike(self, B):                                          # (..., d) -> (...)
        eta = np.asarray(B, float) @ self.Xd.T
        return np.sum(self.y * eta - np.logaddexp(0, eta), -1)

    def _lp(self, x):
        x = np.asarray(x, float); return self.loglike(x) - 0.5 * np.sum(x * x, -1)

    def logdensity_jax(self, x):
        eta = self.Xj @ x
        return jnp.sum(self.yj * eta - jnp.logaddexp(0.0, eta)) - 0.5 * jnp.sum(x * x)

    def prior_draws(self, n, seed):
        return np.random.default_rng(seed).normal(size=(n, self.d))

    def nautilus_prior(self):
        from scipy.stats import norm
        return [norm(0, 1)] * self.d


class RotGauss(_Base):
    """The sparsefd_mclmc `--target gauss` posterior as a bench target: d=50, covariance eigenvalues geomspace(1, kappa)
    (kappa = 1e4), rotation Q = qr(N(0,1), jax PRNGKey(1234)), mean 0.  Flat prior; prior_draws = the START
    distribution N(0, 100^2 I) shared by every arm (MAP starts, EL2O q0, cold baseline) -- nothing truth-derived."""

    def __init__(self, d=50, kappa=1e4, s0=100.0):
        ev = np.asarray(jnp.geomspace(1.0, kappa, d))
        Q = np.asarray(jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(1234), (d, d)))[0])
        self.d, self.name, self.s0 = d, f"rotgauss_d{d}_k{kappa:g}", s0
        self.cov = (Q * ev) @ Q.T; self.prec = (Q / ev) @ Q.T; self.L = Q * np.sqrt(ev); self.mu = np.zeros(d)
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -np.inf), np.full(d, np.inf)
        self.proposal = np.ones(d); self._P = jnp.asarray(self.prec)

    def _lp(self, x):
        x = np.asarray(x, float); return -0.5 * np.einsum("...i,ij,...j->...", x, self.prec, x)

    def logdensity_jax(self, x):
        return -0.5 * x @ self._P @ x

    def exact_draws(self, n, seed=0):
        return np.random.default_rng(seed).normal(size=(n, self.d)) @ self.L.T

    def prior_draws(self, n, seed):
        return self.s0 * np.random.default_rng(seed).normal(size=(n, self.d))

    def nautilus_prior(self):
        from scipy.stats import norm
        return [norm(0, self.s0)] * self.d


class SkewGauss(RotGauss):
    """Mildly skewed rgauss50: x = L s with L = Q diag(sqrt(geomspace(1, kappa))) as in RotGauss, s_i iid standard
    skew-normal(alpha) (alpha 2: marginal skewness 0.45 along every whitened axis, mean shift .71 sd).  Same flat prior
    and N(0, 100^2 I) start distribution as RotGauss."""

    def __init__(self, d=50, kappa=1e4, alpha=2.0, s0=100.0):
        super().__init__(d, kappa, s0)
        self.alpha, self.name = float(alpha), f"skewgauss_d{d}_k{kappa:g}_a{alpha:g}"
        self.W = np.linalg.inv(self.L).T; self._W = jnp.asarray(self.W)          # z = x @ W  (= L^-1 x)
        dl = alpha / np.sqrt(1 + alpha ** 2); m_s, v_s = dl * np.sqrt(2 / np.pi), 1 - 2 * dl ** 2 / np.pi
        self.mu = self.L @ np.full(d, m_s); self.cov = (self.L * v_s) @ self.L.T

    def _lp(self, x):
        from scipy.special import log_ndtr
        z = np.asarray(x, float) @ self.W
        return np.sum(-0.5 * z * z + log_ndtr(self.alpha * z), -1)

    def logdensity_jax(self, x):
        z = x @ self._W
        return jnp.sum(-0.5 * z * z + jax.scipy.special.log_ndtr(self.alpha * z), -1)

    def exact_draws(self, n, seed=0):
        r = np.random.default_rng(seed); dl = self.alpha / np.sqrt(1 + self.alpha ** 2)
        s = dl * np.abs(r.normal(size=(n, self.d))) + np.sqrt(1 - dl * dl) * r.normal(size=(n, self.d))
        return s @ self.L.T


class SkewBanana(RotGauss):
    """Hard d-dim benchmark (2026-10-22): skewed, nonlinearly correlated, ill-conditioned, normalized, exact draws.
    z_i iid standard skew-normal(alpha); banana coupling on pairs (volume-preserving, triangular):
        w_{2j} = z_{2j},   w_{2j+1} = z_{2j+1} + b (z_{2j}^2 - 1)        (E z^2 = 1 for the standard skew-normal)
    x = L w,  L = Q diag(sqrt(geomspace(1, kappa)))  (Q as RotGauss).  log p(x) = log p_w(L^-1 x) - log|det L|.
    Start distribution N(0, s0^2 I), s0 = sqrt(kappa) (the widest axis)."""

    def __init__(self, d=100, kappa=1e5, alpha=4.0, b=0.5):
        assert d % 2 == 0
        super().__init__(d, kappa, float(np.sqrt(kappa)))
        self.alpha, self.b, self.name = float(alpha), float(b), f"skban_d{d}_k{kappa:g}_a{alpha:g}_b{b:g}"
        self.W = np.linalg.inv(self.L).T; self._W = jnp.asarray(self.W)
        self.logdet = float(np.sum(np.log(np.abs(np.diag(np.linalg.qr(self.L)[1])))))
        D = self.exact_draws(400_000, seed=424242); self.mu = D.mean(0); self.cov = np.cov(D.T)

    def _w2z(self, w):
        z = w.copy() if isinstance(w, np.ndarray) else w
        if isinstance(w, np.ndarray):
            z[..., 1::2] = w[..., 1::2] - self.b * (w[..., 0::2] ** 2 - 1.0); return z
        return w.at[..., 1::2].set(w[..., 1::2] - self.b * (w[..., 0::2] ** 2 - 1.0))

    def _lp(self, x):
        from scipy.special import log_ndtr
        z = self._w2z(np.asarray(x, float) @ self.W)
        return np.sum(np.log(2.0) - 0.5 * np.log(2 * np.pi) - 0.5 * z * z + log_ndtr(self.alpha * z), -1) - self.logdet

    def logdensity_jax(self, x):
        z = self._w2z(x @ self._W)
        return jnp.sum(jnp.log(2.0) - 0.5 * jnp.log(2 * jnp.pi) - 0.5 * z * z + jax.scipy.special.log_ndtr(self.alpha * z), -1) - self.logdet

    def exact_draws(self, n, seed=0):
        r = np.random.default_rng(seed); dl = self.alpha / np.sqrt(1 + self.alpha ** 2)
        z = dl * np.abs(r.normal(size=(n, self.d))) + np.sqrt(1 - dl * dl) * r.normal(size=(n, self.d))
        w = z.copy(); w[:, 1::2] = z[:, 1::2] + self.b * (z[:, 0::2] ** 2 - 1.0)
        return w @ self.L.T


class TruncGauss17(_Base):
    """Initialization diagnostic target: d=17 rotated correlated Gaussian likelihood, covariance eigenvalues
    geomspace(1e-4, 10) (condition 1e5), rotation Q = qr(N(0,1), jax PRNGKey(1717)); HARD prior bound x_17 >= 0
    (index 16) with the unconstrained mean 0.5 marginal sd above it -> truncated Gaussian posterior (constrained MAP =
    mu, interior; ~31% of the Gaussian mass cut).  _lp = -inf outside (never evaluated by the tested methods:
    the bound is a known prior, checked for free).  logdensity_jax = the Gaussian formula (feasible points only)."""

    def __init__(self, d=17, kappa=1e5, shift=0.5):
        ev = np.asarray(jnp.geomspace(10.0 / kappa, 10.0, d))
        Q = np.asarray(jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(1717), (d, d)))[0])
        self.d, self.name = d, f"truncgauss_d{d}_k{kappa:g}"
        self.cov = (Q * ev) @ Q.T; self.prec = (Q / ev) @ Q.T; self.L = Q * np.sqrt(ev)
        self.mu = np.zeros(d); self.mu[-1] = shift * np.sqrt(self.cov[-1, -1])   # 2026-10-29: shift < 0 -> mass piled against the wall
        self.pnames = [f"x{i}" for i in range(d)]
        self.lo, self.hi = np.full(d, -np.inf), np.full(d, np.inf); self.lo[-1] = 0.0
        self.proposal = np.ones(d); self._P = jnp.asarray(self.prec); self._m = jnp.asarray(self.mu)

    def _lp(self, x):
        x = np.asarray(x, float); r = x - self.mu
        return np.where(x[..., -1] >= 0, -0.5 * np.einsum("...i,ij,...j->...", r, self.prec, r), -np.inf)

    def logdensity_jax(self, x):
        r = x - self._m; return -0.5 * r @ self._P @ r

    def exact_draws(self, n, seed=0):              # rejection from the untruncated Gaussian (evaluation only)
        r, out = np.random.default_rng(seed), []
        while sum(len(o) for o in out) < n:
            X = self.mu + r.normal(size=(2 * n, self.d)) @ self.L.T; out.append(X[X[:, -1] >= 0])
        return np.concatenate(out)[:n]

    def prior_draws(self, n, seed):                # not used by the diagnostic (explicit warm start)
        X = np.random.default_rng(seed).normal(size=(n, self.d)); X[:, -1] = np.abs(X[:, -1]); return X


def _jaxlikes(cfg, verbose):
    """jl_<config>: jax_target.JaxLikesTarget with a batched (vmapped) _lp, prior_draws = the config's own reference
    distribution (cobaya ref/proposal: what a user supplies for any cosmology; the boxed prior is ~98% invalid), and the
    offline reference runs_bench/ref_jl_<config>.npz (evaluation only) when present."""
    import jax, jax.numpy as jnp, jax_target as JT
    T = JT.JaxLikesTarget(cfg, verbose=verbose)
    f1 = T.logdensity_jax
    T._lp = jax.jit(jax.vmap(f1)) ; T._lp1 = jax.jit(f1)
    def logpost(x):
        x = np.asarray(x, float)
        if not np.all(np.isfinite(x)) or np.any(x < T.lo) or np.any(x > T.hi):
            return -np.inf
        v = float(T._lp1(jnp.asarray(x))); return v if np.isfinite(v) else -np.inf
    T.logpost = logpost
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    T.name = "jl_" + cfg
    return T


def _jaxlikes_host(cfg, verbose):
    """jh_<config>: jaxlikes posterior evaluated on the HOST like CAMB (2026-11-01; for targets whose theory is a host
    pure_callback, e.g. cmb.thetastar_camb).  Under srun (>1 task) every true call goes to an MPI pool whose workers build
    their own target from GFL_TARGET=jaxlikes:<cfg> (run_real.eval_logp); otherwise serial on this process.  Box / names / ref
    come from jax_target.JaxLikesTarget on the master.  Set `workers: 1` in the config's cmb.thetastar_camb block."""
    import os, sys, jax_target as JT, jax.numpy as jnp
    os.environ["GFL_TARGET"] = "jaxlikes:" + cfg
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1 and os.environ.get("GFL_POOL", "1") == "1":
        from pocomc import MPIPool
        pool = MPIPool(use_dill=True)
        if pool.is_worker():
            pool.wait(); hard_exit(0)
        import atexit, run_real
        atexit.register(pool.close); _POOLS.append(pool)
        lp_rows = lambda X: pool.map(run_real.eval_logp, [x for x in X])
        T = JT.JaxLikesTarget(cfg, verbose=verbose)
    else:
        T = JT.JaxLikesTarget(cfg, verbose=verbose)
        _f = T._lp                                        # _pooled replaces T._lp / T.logpost: keep the jitted scalar evaluator
        def lp_rows(X):
            return [float(_f(jnp.asarray(x))) for x in X]
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    T.covmat = None
    T.name = "jh_" + cfg
    return _pooled(T, lp_rows)


def _pooled(T, lp_rows):
    """2026-10-28 CAMB port: mark T as a HOST-evaluated target.  lp_np(X) takes any (..., d) array, evaluates the in-box
    finite rows in ONE batch through lp_rows ((n, d) -> (n,)) and returns -inf elsewhere.  sparsefd_mclmc reaches it
    through jax.pure_callback; bfgs_init through _lp.  There is no analytic gradient: truth diagnostics are skipped."""
    def lp_np(X):
        X = np.asarray(X, float); sh = X.shape[:-1]; Xf = X.reshape(-1, T.d)
        ok = np.all(np.isfinite(Xf), 1) & np.all((Xf >= T.lo) & (Xf <= T.hi), 1)
        y = np.full(len(Xf), -np.inf)
        if ok.any():
            v = np.asarray(lp_rows(Xf[ok]), float); y[ok] = np.where(np.isfinite(v), v, -np.inf)
        return y.reshape(sh)
    T.pooled, T.lp_np, T._lp = True, lp_np, lp_np
    T.logpost = lambda x: float(lp_np(np.asarray(x, float)[None])[0])
    return T


def _gauss_prior_sd(R):
    """2026-10-28: per sampled parameter, the sd of its GAUSSIAN prior (1D 'norm' priors of the model, and external priors of the form
    'lambda p: stats.norm.logpdf(p, loc=.., scale=..)'); NaN where the prior is flat.  Used only to bound init widths."""
    import re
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


class _CobayaBox(_Base):
    """parameter box / names / proposal / ref of a cobaya yaml, from a small cache (no CAMB model on the master)"""
    def __init__(self, cache, stem):
        z = np.load(cache, allow_pickle=False)
        self.lo, self.hi, self.proposal = z["lo"], z["hi"], z["proposal"]
        self.ref_loc, self.ref_scale, self.pnames = z["ref_loc"], z["ref_scale"], [str(s) for s in z["pnames"]]
        self.prior_sd = z["prior_sd"] if "prior_sd" in z.files else np.full(len(self.pnames), np.nan)
        self.d, self.name = len(self.pnames), "cb_" + stem

    def sample_init(self, n, seed=0, mode="ref"):     # as real_target.RealCosmo.sample_init
        rng = np.random.default_rng(seed)
        if mode == "prior":
            X = self.lo + rng.random((n, self.d)) * (self.hi - self.lo)
        else:
            X = self.ref_loc + self.ref_scale * rng.standard_normal((n, self.d))
        return np.clip(X, self.lo, self.hi)


def _cobaya(stem, verbose):
    """cb_<stem>: the REAL cobaya posterior cosmo_yamls/<stem>.yaml behind the bench interface (2026-10-28, execution-only
    port of the default pipeline to CAMB).  Under srun with > 1 rank every true call goes to an MPI pool (rank 0 = this
    script, the others run run_real.eval_logp with one CAMB model each); otherwise this process evaluates serially.
    prior_draws = the yaml's ref distribution (as jl_); the evaluation-only reference runs_bench/ref_cb_<stem>.npz is the
    user's cobaya chain."""
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    yaml = os.path.join(here, "cosmo_yamls", stem + ".yaml"); cache = os.path.join(here, "cosmo_yamls", stem + ".params.npz")
    os.environ["REAL_YAML"] = yaml; os.environ["GFL_TARGET"] = "cobaya"
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1 and os.environ.get("GFL_POOL", "1") == "1":
        from pocomc import MPIPool
        pool = MPIPool(use_dill=True)
        if pool.is_worker():                              # workers never return: they serve CAMB calls until the master closes
            import run_real as _rr; _rr.eager_worker_init(); pool.wait(); hard_exit(0)
        import atexit, run_real
        atexit.register(pool.close); _POOLS.append(pool)
        if not os.path.exists(cache):
            raise RuntimeError(f"{cache} missing: build it once with GFL_POOL=0 (serial) before a pooled run")
        T = _CobayaBox(cache, stem); T.pool = pool
        def lp_nuisgrad(X, idx, h):                      # sec. 179: per-leg log p + cached-CAMB nuisance FD partials (one worker per leg)
            fn_ = run_real.eval_logp_nuisgrad_jax if os.environ.get("GFL_NUIS_GRAD", "jax") == "jax" else run_real.eval_logp_nuisgrad
            res = pool.map(fn_, [(x, list(idx), list(h)) for x in X])
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
        T.lp_nuisgrad = lp_nuisgrad
        def lp_rows(X):                                   # GFL_TIMING=1: wave wall vs worker compute -> <GFL_TIMING_OUT>
            if os.environ.get("GFL_TIMING") != "1":
                return pool.map(run_real.eval_logp, [x for x in X])
            import time
            t = time.time(); res = pool.map(run_real.eval_logp_timed, [x for x in X]); w = time.time() - t
            dt = np.array([r[1] for r in res])
            with open(os.environ.get("GFL_TIMING_OUT", "pool_timing.txt"), "a") as f_:
                f_.write(f"{time.time():.3f} {len(X)} {w:.3f} {dt.max():.3f} {dt.mean():.3f}\n")
            return [r[0] for r in res]
    elif os.environ.get("GFL_BOXONLY") == "1" and os.path.exists(cache):   # box / names only (hand-off), no CAMB model, no calls
        T = _CobayaBox(cache, stem)
        def lp_rows(X): raise RuntimeError("GFL_BOXONLY target: no likelihood")
    else:
        import real_target as RT
        R = RT.RealCosmo(yaml, verbose=verbose)
        if not os.path.exists(cache):
            np.savez(cache, lo=R.lo, hi=R.hi, proposal=R.proposal, ref_loc=R.ref_loc, ref_scale=R.ref_scale, pnames=np.array(R.pnames),
                     prior_sd=_gauss_prior_sd(R))
        T = _CobayaBox(cache, stem)
        lp_rows = lambda X: [R.logpost(x) for x in X]
        def lp_nuisgrad(X, idx, h):                      # serial path (same contract as the pooled one)
            import run_real
            run_real.GLOBAL_T = R
            fn_ = run_real.eval_logp_nuisgrad_jax if os.environ.get("GFL_NUIS_GRAD", "jax") == "jax" else run_real.eval_logp_nuisgrad
            res = [fn_((x, list(idx), list(h))) for x in X]
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
        T.lp_nuisgrad = lp_nuisgrad
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    T.covmat = None                                       # the yaml's own sampler covmat (what cobaya is given), if it names one
    try:
        from cobaya.yaml import yaml_load_file
        cf = (yaml_load_file(yaml).get("sampler") or {}).get("mcmc", {}).get("covmat")
        if cf and os.path.exists(cf):                     # as init_compare.py --covmat: listed params from the file, proposal^2 for the rest
            hdr = open(cf).readline().lstrip("#").split(); C = np.loadtxt(cf); C0 = np.diag(np.asarray(T.proposal, float) ** 2)
            ix = [i for i, n_ in enumerate(T.pnames) if n_ in hdr]; jx = [hdr.index(T.pnames[i]) for i in ix]
            C0[np.ix_(ix, ix)] = C[np.ix_(jx, jx)]; T.covmat, T.covmat_file = C0, cf
            T.covmat_known = np.isin(np.arange(T.d), ix)  # which dims the covmat FILE covers (the rest: proposal^2 placeholder)
    except Exception as e:
        print(f"[cb] yaml covmat not used: {e}", flush=True)
    return _pooled(T, lp_rows)


def _cosmosis(stem, verbose):
    """cs_<stem>: a CosmoSIS pipeline cosmosis_inis/<stem>.ini behind the bench interface (2026-10-29; cosmosis_target.py has the
    contract: value = CosmoSIS's run_results().post, box = values.ini limits, proposal = width/100 = CosmoSIS's default, ref = the
    values.ini start).  Under srun with > 1 rank every true call goes to an MPI pool as for cb_; otherwise serial on this process."""
    import os, sys, cosmosis_target as CS
    os.environ["GFL_COSMOSIS_STEM"] = stem
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1 and os.environ.get("GFL_POOL", "1") == "1":
        from pocomc import MPIPool
        pool = MPIPool(use_dill=True)
        if pool.is_worker():
            pool.wait(); hard_exit(0)
        import atexit
        atexit.register(pool.close); _POOLS.append(pool)
        lp_rows = lambda X: pool.map(CS.eval_logp, [x for x in X])
        def lp_nuisgrad(X, idx, h):                      # 2026-11-05: JAX nuisance partials (hsc_jax), one worker per leg
            res = pool.map(CS.eval_logp_nuisgrad, [(x, list(idx), list(h)) for x in X])
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
    else:
        lp_rows = lambda X: [CS.logpost(stem, x) for x in X]
        def lp_nuisgrad(X, idx, h):
            res = [CS.eval_logp_nuisgrad((x, list(idx), list(h))) for x in X]
            return np.array([r[0] for r in res]), np.array([r[1] for r in res]), int(sum(r[2] for r in res))
    b = CS.box(stem)
    T = _CobayaBox.__new__(_CobayaBox)
    T.lo, T.hi, T.proposal, T.ref_loc, T.pnames = b["lo"], b["hi"], b["proposal"], b["ref_loc"], b["pnames"]
    T.ref_scale, T.prior_sd = b["proposal"].copy(), np.full(len(b["pnames"]), np.nan)
    T.d, T.name, T.covmat = len(T.pnames), "cs_" + stem, None
    T.prior_draws = lambda n, seed: T.sample_init(n, seed, mode="ref")
    T = _pooled(T, lp_rows)
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsc_jax.py")) and stem.startswith("hsc"):
        T.lp_nuisgrad = lp_nuisgrad                       # only the HSC pipeline has a JAX downstream model
    return T


def build(name, verbose=True, proposal_scale=1.0):
    _, kind = name.split(":", 1)
    if kind == "hrosen":
        T = HRosen()
    elif kind == "sv":
        T = StochVol()
    elif kind.startswith("pocorosen"):                    # pocorosen (d 20, paper) | pocorosen10 (README)
        base, _, bc = kind.partition("_b")       # pocorosen_b1 = d 20 with ridge coefficient 1
        T = PocoRosen(int(base[9:] or 20), float(bc or 10.0))
    elif kind == "crosen10":
        T = CoupledRosen(10)
    elif kind == "tgauss17":
        T = TruncGauss17()
    elif kind.startswith("tgauss17_s"):                 # 2026-10-29 (sec. 162): tgauss17_s-1 = unconstrained mean 1 sd BELOW the wall (piled mass)
        T = TruncGauss17(shift=float(kind[len("tgauss17_s"):]))
    elif kind == "rgauss50_k1e5":                       # ill-conditioned variant: condition number 1e5
        T = RotGauss(50, 1e5)
    elif kind == "rgauss50":
        T = RotGauss(50, 1e4)
    elif kind == "rgauss10":                              # FD-value sanity test: d 10, condition 1e5
        T = RotGauss(10, 1e5)
    elif kind.startswith("skban_d"):                     # 2026-10-22 hard family: skban_d<D> = SkewBanana(D, 1e5, 4, .5)
        T = SkewBanana(int(kind[7:]), 1e5, 4.0, 0.5)
    elif kind.startswith("sgauss_d"):                    # d-scaling family: sgauss_d<D>[_k<kappa>] = SkewGauss(D, kappa (1e4), 2), start sd sqrt(kappa)
        D_, _, k_ = kind[8:].partition("_k"); kap = float(k_ or 1e4)
        T = SkewGauss(int(D_), kap, 2.0, float(np.sqrt(kap)))
    elif kind.startswith("sgauss50"):                     # sgauss50 = alpha 2; sgauss50_a<alpha>
        T = SkewGauss(50, 1e4, float(kind.partition("_a")[2] or 2.0))
    elif kind == "logreg30":
        T = LogReg(30)
    elif kind == "loggamma30":
        T = LogGammaLange(30)
    elif kind == "funnel20":
        T = FunnelLange(20)
    elif kind == "hdgauss":
        T = Gauss(200, 0.5, 2.0, 1.0, seed=105, name="hdgauss_d200")
    elif kind == "illgauss":
        T = Gauss(50, 1e-2, 1e2, 0.0, seed=205, name="illgauss_d50")
    elif kind.startswith("jl_"):                          # 2026-10-26: jaxlikes cosmology posterior (emulator) behind the bench interface
        T = _jaxlikes(kind[3:], verbose)
        if os.environ.get("GFL_HOSTEVAL") == "1":       # port test: the same emulator, evaluated on the host like CAMB
            _f = T._lp; _fw = float(os.environ.get("GFL_FAKE_WAVE", "0"))   # GFL_FAKE_WAVE: seconds of sleep per wave (stands in for a CAMB round)
            def _hl(X):
                v = np.asarray(_f(jnp.asarray(X)))
                if _fw > 0: import time; time.sleep(_fw)
                return v
            T = _pooled(T, _hl)
    elif kind.startswith("jh_"):                          # 2026-11-01: jaxlikes posterior on the host (thetastar_camb), MPI pool
        T = _jaxlikes_host(kind[3:], verbose)
    elif kind.startswith("cb_"):                          # 2026-10-28: real cobaya posterior (CAMB) behind the bench interface
        T = _cobaya(kind[3:], verbose)
    elif kind.startswith("cs_"):                          # 2026-10-29: CosmoSIS pipeline behind the bench interface
        T = _cosmosis(kind[3:], verbose)
    else:
        raise ValueError(name)
    if verbose:
        print(f"[bench] {T.name}: d={T.d}", flush=True)
    return T
