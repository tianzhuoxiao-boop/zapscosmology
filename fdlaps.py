"""Gradient-free LAPS on Gaussian toys.

Feed BlackJAX LAPS (blackjax.adaptation.laps) a FINITE-DIFFERENCE gradient
instead of an autodiff gradient, and measure what quality / how many
finite-difference evaluations LAPS actually needs.

Injection point: LAPS only ever touches the target through
``jax.value_and_grad(logdensity_fn)``.  So we hand it a ``logdensity_fn``
carrying a ``custom_vjp`` whose backward pass is a finite-difference estimate
built from black-box calls to the true log density.  Everything inside
BlackJAX is then unmodified.

Correctness note (why this is not obviously wrong):
LAPS phase 2 is an *adjusted* MCLMC kernel.  The leapfrog-type map is
volume-preserving and reversible for ANY position-dependent force field, and
the Metropolis ratio is built from the TRUE log density plus the exact
Jacobian of the map that was actually used.  So replacing the gradient by a
deterministic function of position leaves phase 2 exact in the limit of a long
enough run; a bad gradient costs acceptance/efficiency, not correctness.
Phase 1 (unadjusted) and the preconditioner adaptation are where a bad
gradient can actually bias things.

Self-contained; writes only under this directory.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import mesh_utils
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)

laps_module = importlib.import_module("blackjax.adaptation.laps")


# --------------------------------------------------------------------------
# targets
# --------------------------------------------------------------------------
@dataclass
class Gaussian:
    """N(0, Sigma) with condition number kappa, optionally randomly rotated.

    Eigenvalues are log-spaced in [1, kappa]; so marginal variances are O(1)
    to O(kappa).  ``scale`` is the vector of true marginal standard
    deviations, used to set finite-difference steps in units of the posterior
    width (the only sane choice when parameters have different scales).
    """
    d: int
    kappa: float = 1.0
    rotate: bool = True
    seed: int = 0
    name: str = ""

    def __post_init__(self):
        d = self.d
        evals = jnp.geomspace(1.0, self.kappa, d) if self.kappa > 1 else jnp.ones(d)
        if self.rotate and self.kappa > 1:
            A = jax.random.normal(jax.random.PRNGKey(self.seed), (d, d))
            Q, _ = jnp.linalg.qr(A)
        else:
            Q = jnp.eye(d)
        self.cov = Q @ jnp.diag(evals) @ Q.T
        self.prec = Q @ jnp.diag(1.0 / evals) @ Q.T
        self.var = jnp.diag(self.cov)          # true E[x_i^2]
        self.scale = jnp.sqrt(self.var)
        self.E_x2 = self.var
        self.Var_x2 = 2.0 * self.var ** 2
        if not self.name:
            self.name = f"gauss_d{d}_k{self.kappa:g}"

    def logdensity(self, x):
        return -0.5 * x @ (self.prec @ x)

    def residual(self, X):
        """r with log p = -0.5 ||r||^2 exactly: r = L^-1 x, Sigma = L L^T.
        For EKI (derivative-free basin finder); numpy in, numpy out."""
        from scipy.linalg import solve_triangular
        L = np.linalg.cholesky(np.asarray(self.cov))
        return solve_triangular(L, np.asarray(X).T, lower=True).T

    def sample_init(self, key):
        """Over-dispersed start: 2x the true width, diagonal (no correlations).

        Deliberately does not hand the sampler the true covariance.
        """
        return 2.0 * self.scale * jax.random.normal(key, (self.d,))


# --------------------------------------------------------------------------
# deterministic "numerical noise" (a stand-in for CAMB's accuracy jitter)
# --------------------------------------------------------------------------
def _splitmix(v):
    """splitmix64 finalizer: cheap avalanche, fully vectorised."""
    v = (v ^ (v >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    v = (v ^ (v >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    return v ^ (v >> jnp.uint64(31))


def _hash_key(x):
    """PRNG key that is a deterministic function of the position bits.

    Deterministic is essential: a gradient that re-randomises on every call is
    not a function of position and would break reversibility of the
    integrator, hence the Metropolis correction in phase 2.
    """
    # No lax.scan here: LAPS runs the kernel under shard_map, and a scan carry
    # that starts uniform across the "chains" axis but ends varying is a type
    # error there.  A vectorised (order-independent) fold avoids it.
    bits = jax.lax.bitcast_convert_type(jnp.asarray(x, jnp.float64), jnp.uint64)
    idx = jnp.arange(bits.shape[0], dtype=jnp.uint64)
    h = jnp.sum(_splitmix(bits + idx * jnp.uint64(0x9E3779B97F4A7C15)))
    h = _splitmix(h)
    return jax.random.PRNGKey((h & jnp.uint64(0x7FFFFFFF)).astype(jnp.uint32))


def add_numerical_noise(f, sigma):
    """f(x) + sigma * xi(x), xi a deterministic pseudo-random N(0,1) of x.

    Models a likelihood whose value is only computed to finite accuracy and
    whose error looks random at fine scales (CAMB), while keeping the target a
    well-defined density so the sampler stays exact with respect to it.
    """
    if sigma == 0.0:
        return f

    def noisy(x):
        return f(x) + sigma * jax.random.normal(_hash_key(x))

    return noisy


# --------------------------------------------------------------------------
# finite-difference gradient oracles
# --------------------------------------------------------------------------
@dataclass
class GradSpec:
    kind: str = "exact"       # exact | central | forward | subspace
    h: float = 1e-3           # step, in units of the target's marginal width
    k: int = 0                # subspace dimension (kind="subspace")
    directions: str = "fixed"  # fixed | hashed  (subspace only)
    label: str = ""

    def resolve_label(self):
        if self.label:
            return self.label
        if self.kind == "exact":
            return "exact"
        if self.kind == "subspace":
            return f"sub{self.k}-{self.directions}-h{self.h:g}"
        return f"{self.kind}-h{self.h:g}"


def _orthonormal(key, d, k):
    A = jax.random.normal(key, (d, k))
    Q, _ = jnp.linalg.qr(A)
    return Q                                   # (d, k)


def calls_per_gradient(spec: GradSpec, d: int) -> float:
    """Black-box log-density evaluations charged per gradient evaluation.

    The value f(x) itself is needed by the sampler anyway and is counted once;
    forward differences reuse it, central differences do not.
    """
    if spec.kind == "exact":
        return 1.0
    if spec.kind == "central":
        return 1.0 + 2 * d
    if spec.kind == "forward":
        return 1.0 + d
    if spec.kind == "subspace":
        return 1.0 + 2 * spec.k
    raise ValueError(spec.kind)


def build_logdensity(f: Callable, spec: GradSpec, scale, seed: int = 0):
    """Wrap f so that jax.value_and_grad(f_wrapped) returns the FD gradient."""
    d = scale.shape[0]
    hvec = spec.h * scale                       # step per coordinate

    if spec.kind == "exact":
        return f

    if spec.kind == "central":
        E = jnp.diag(hvec)

        def grad_fn(x, fx):
            fp = jax.vmap(f)(x + E)
            fm = jax.vmap(f)(x - E)
            return (fp - fm) / (2.0 * hvec)

    elif spec.kind == "forward":
        E = jnp.diag(hvec)

        def grad_fn(x, fx):
            fp = jax.vmap(f)(x + E)
            return (fp - fx) / hvec

    elif spec.kind == "subspace":
        k = spec.k
        Vfixed = _orthonormal(jax.random.PRNGKey(1000 + seed), d, k)

        def grad_fn(x, fx):
            # Work in whitened coordinates y = x / scale, where all directions
            # are equally informative.  U is orthonormal in y-space.
            if spec.directions == "fixed":
                U = Vfixed           # projection onto a fixed k-dim subspace
                boost = 1.0
            elif spec.directions == "hashed_proj":
                # fresh directions every position, but NO d/k rescaling.  Biased
                # low by a factor ~sqrt(k/d), and in exchange |g_hat| <= |g|
                # always.  The unbiased d/k version has magnitude d|u.g| whose
                # tail is heavy: on a curved target that overshoots the
                # integrator, produces NaNs, and LAPS responds by halving the
                # step size until the ensemble freezes.
                U = _orthonormal(_hash_key(x), d, k)
                boost = 1.0
            else:
                U = _orthonormal(_hash_key(x), d, k)
                boost = d / k        # unbiased estimator of the full gradient
            step = spec.h * (scale[:, None] * U)         # (d, k), x-space steps
            fp = jax.vmap(f)(x + step.T)
            fm = jax.vmap(f)(x - step.T)
            dderiv = (fp - fm) / (2.0 * spec.h)          # d f / d y along U_j
            return boost * (U @ dderiv) / scale          # back to x-space
    else:
        raise ValueError(spec.kind)

    @jax.custom_vjp
    def logp(x):
        return f(x)

    def logp_fwd(x):
        fx = f(x)
        return fx, (x, fx)

    def logp_bwd(res, ct):
        x, fx = res
        return (ct * grad_fn(x, fx),)

    logp.defvjp(logp_fwd, logp_bwd)
    return logp


# --------------------------------------------------------------------------
# LAPS runner
# --------------------------------------------------------------------------
def _mesh():
    return Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), axis_names=("chains",))


@dataclass
class LapsConfig:
    num_chains: int = 512
    num_steps1: int = 500
    num_steps2: int = 2000
    steps_per_sample: int = 10
    alpha: float = 1.9
    C: float = 0.1
    r_end: float = 0.01
    bias_type: int = 3
    early_stop: bool = True
    diagonal_preconditioning: bool = True
    seed: int = 0
    fix_bisection: bool = False   # see set_bisection_fix()
    extra: dict = field(default_factory=dict)


def run_laps(target: Gaussian, spec: GradSpec, cfg: LapsConfig, noise_sigma: float = 0.0):
    """Run LAPS with the requested gradient oracle; return a metrics dict."""
    import time

    set_bisection_fix(cfg.fix_bisection)
    f = add_numerical_noise(target.logdensity, noise_sigma)
    logp = build_logdensity(f, spec, target.scale, seed=cfg.seed)

    # bias diagnostics: track E[x^2] and its normalised error, as in the
    # MCLMC papers.  Also used by LAPS's own early-stopping criterion.
    observables_for_bias = lambda x: jnp.square(x)

    # laps() never forwards an `observables` hook, but it DOES apply `contract`
    # to the ensemble average of observables_for_bias and store the result at
    # every sample.  Make contract the identity so we get the per-sample
    # ensemble mean of x^2 back, and do the time averaging ourselves -- without
    # this the "time-averaged" bias silently falls back to the final ensemble
    # and the measured ESS can never exceed the number of chains.
    contract = lambda Ex2: Ex2

    t0 = time.perf_counter()
    info, gcps, acc_target, final_state = laps_module.laps(
        logdensity_fn=logp,
        sample_init=target.sample_init,
        ndims=target.d,
        num_steps1=cfg.num_steps1,
        num_steps2=cfg.num_steps2,
        num_chains=cfg.num_chains,
        mesh=_mesh(),
        rng_key=jax.random.PRNGKey(cfg.seed + 7),
        microcanonical=True,
        alpha=cfg.alpha,
        save_frac=0.2,
        C=cfg.C,
        early_stop=cfg.early_stop,
        r_end=cfg.r_end,
        bias_type=cfg.bias_type,
        diagonal_preconditioning=cfg.diagonal_preconditioning,
        integrator_coefficients=None,
        steps_per_sample=cfg.steps_per_sample,
        acc_prob=None,
        observables_for_bias=observables_for_bias,
        contract=contract,
        all_chains_info=None,
        diagnostics=True,
        superchain_size=1,
    )
    jax.block_until_ready(final_state.position)
    wall = time.perf_counter() - t0

    return summarize(target, spec, cfg, info, gcps, acc_target, final_state,
                     wall, noise_sigma)


def summarize(target, spec, cfg, info, gcps, acc_target, final_state, wall,
              noise_sigma):
    d = target.d
    i1, i2 = info["phase_1"], info["phase_2"]
    n1 = int(np.asarray(i1["step_size"]).shape[0])              # grad steps, phase 1
    n2_samples = int(np.asarray(i2["step_size"]).shape[0])
    grads2 = n2_samples * cfg.steps_per_sample * int(gcps)
    grads_per_chain = n1 + grads2
    cpg = calls_per_gradient(spec, d)
    total_calls = cfg.num_chains * grads_per_chain * cpg

    # --- correctness, from the terminal ensemble ---
    x = np.asarray(final_state.position)                        # (chains, d)
    E_x2 = x.mean(0) ** 2 * 0 + (x ** 2).mean(0)
    var_true = np.asarray(target.E_x2)
    bsq_final = (E_x2 - var_true) ** 2 / np.asarray(target.Var_x2)
    width_ratio = float(np.mean(np.sqrt(E_x2 / var_true)))
    mu_true = np.asarray(getattr(target, 'E_x', np.zeros_like(var_true)))
    mean_shift = float(np.max(np.abs(x.mean(0) - mu_true) / np.sqrt(var_true)))

    # --- correctness, time-averaged over the 2nd half of phase 2 ---
    obs2 = np.asarray(i2["bias"])                               # (samples, d) = <x^2>
    if obs2.ndim == 2 and obs2.shape[0] >= 4:
        half = obs2[obs2.shape[0] // 2:]
        E_x2_t = half.mean(0)
        bsq_t = (E_x2_t - var_true) ** 2 / np.asarray(target.Var_x2)
    else:
        bsq_t = bsq_final

    bias_max_final = float(bsq_final.max())
    bias_avg_t = float(bsq_t.mean())
    bias_max_t = float(bsq_t.max())

    # ESS convention of the MCLMC papers: bias^2 == 1/ESS for E[x^2]
    ess_t = 1.0 / max(bias_max_t, 1e-300)
    ess_avg = 1.0 / max(bias_avg_t, 1e-300)
    acc = float(np.asarray(i2["acc_prob"])[-1])

    return dict(
        target=target.name, d=d, kappa=target.kappa,
        grad=spec.resolve_label(), kind=spec.kind, h=spec.h, k=spec.k,
        directions=spec.directions if spec.kind == "subspace" else "",
        noise_sigma=noise_sigma,
        num_chains=cfg.num_chains, seed=cfg.seed, fix_bisection=cfg.fix_bisection,
        bias_type=cfg.bias_type,
        n_steps_phase1=n1, n_samples_phase2=n2_samples,
        grad_calls_per_step=int(gcps), grads_per_chain=grads_per_chain,
        calls_per_gradient=cpg, total_calls=total_calls,
        acc_prob=acc, acc_target=float(acc_target),
        step_size=float(np.asarray(i2["step_size"])[-1]),
        equi_diag_end=float(np.asarray(i1["equi_diag"])[-1]),
        bias_max_final=bias_max_final,
        bias_max_tavg=bias_max_t, bias_avg_tavg=bias_avg_t,
        width_ratio=width_ratio, max_mean_shift=mean_shift,
        ess_tavg=ess_t, calls_per_ess=total_calls / ess_t,
        ess_avg=ess_avg, calls_per_ess_avg=total_calls / ess_avg,
        wall_s=wall,
    )


# --------------------------------------------------------------------------
# a mildly non-Gaussian target
# --------------------------------------------------------------------------
@dataclass
class Banana:
    """Haario twisted Gaussian.

    y1 ~ N(0, s1^2);  y_i = z_i - b (y1^2 - s1^2),  z_i ~ N(0, 1),  i >= 2.

    Needed because a Gaussian has zero third derivative, so CENTRAL finite
    differences are exact on it at any step size -- the Gaussian toy cannot
    see finite-difference truncation error at all.  Here it can.
    All moments below are exact.
    """
    d: int
    b: float = 0.03
    s1: float = 10.0
    name: str = ""

    def __post_init__(self):
        b, s1, d = self.b, self.s1, self.d
        e_x2 = np.concatenate([[s1 ** 2],
                               np.full(d - 1, 1.0 + 2.0 * b ** 2 * s1 ** 4)])
        v_x2 = np.concatenate([[2.0 * s1 ** 4],
                               np.full(d - 1, 2.0 + 8.0 * b ** 2 * s1 ** 4
                                       + 56.0 * b ** 4 * s1 ** 8)])
        self.E_x2 = jnp.asarray(e_x2)
        self.Var_x2 = jnp.asarray(v_x2)
        self.var = self.E_x2
        self.scale = jnp.sqrt(self.E_x2)
        self.cov = jnp.diag(self.E_x2)          # only used by baselines
        self.kappa = float(e_x2.max() / e_x2.min())
        if not self.name:
            self.name = f"banana_d{d}_b{b:g}"

    def logdensity(self, y):
        u = y[0]
        shift = self.b * (u ** 2 - self.s1 ** 2)
        return -0.5 * (u / self.s1) ** 2 - 0.5 * jnp.sum((y[1:] + shift) ** 2)

    def sample_init(self, key):
        return 2.0 * self.scale * jax.random.normal(key, (self.d,))


# --------------------------------------------------------------------------
# local fix for an off-by-one in LAPS's phase-2 step-size bisection
# --------------------------------------------------------------------------
# blackjax.adaptation.step_size.bisection_monotonic_fn latches its
# `terminated` flag AFTER it has already chosen the next step size:
#
#     stepsize      = terminated * exp_x + (1 - terminated) * exp(x_new)
#     terminated_new = (|acc - target| < tol) | terminated
#
# On the iteration where the acceptance first lands inside the tolerance, the
# OLD `terminated` is still 0, so the step size is advanced one more time --
# and then frozen at that new, never-validated value.  Observed at d=16: the
# acceptance hit 0.716 (target 0.7) at eps=2.14, the routine froze at eps=4.28
# instead, and the phase-2 acceptance collapsed to ~1e-12 for the rest of the
# run.  The ensemble then simply stops moving in phase 2; the marginals still
# look reasonable because phase 1 had already converged, so the failure is
# silent.
_orig_bisection = laps_module.bisection_monotonic_fn


def fixed_bisection_monotonic_fn(acc_prob_wanted, reduce_shift=None, tolerance=0.03):
    reduce_shift = jnp.log(2.0) if reduce_shift is None else reduce_shift

    def update(state, exp_x, acc_rate_new):
        bounds, terminated = state
        acc_high = acc_rate_new > acc_prob_wanted
        x = jnp.log(exp_x)

        def on_true(bounds):
            lower, upper = bounds
            lower = jnp.max(jnp.array([lower, x]))
            return jnp.array([lower, upper]), lower + reduce_shift

        def on_false(bounds):
            lower, upper = bounds
            upper = jnp.min(jnp.array([upper, x]))
            return jnp.array([lower, upper]), upper - reduce_shift

        bounds_new, x_new = jax.lax.cond(acc_high, on_true, on_false, bounds)
        bracketing = jnp.all(jnp.isfinite(bounds_new))
        x_new = jax.lax.cond(bracketing, lambda b: jnp.average(b),
                             lambda b: x_new, bounds_new)

        # decide termination FIRST, then keep the step size that was actually
        # measured to be on target
        terminated_new = (jnp.abs(acc_rate_new - acc_prob_wanted) < tolerance) | terminated
        stepsize = terminated_new * exp_x + (1 - terminated_new) * jnp.exp(x_new)
        return (bounds_new, terminated_new), stepsize

    return update


def set_bisection_fix(enable: bool):
    laps_module.bisection_monotonic_fn = (
        fixed_bisection_monotonic_fn if enable else _orig_bisection
    )
