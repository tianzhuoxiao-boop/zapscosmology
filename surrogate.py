"""Surrogate-gradient LAPS: a differentiable fit to log p from values the
ensemble already computed, plus an optional sparse budget of central-FD
directional derivatives.

Motivation (see RESULTS.md sec. 6): coordinate-wise finite differences cost
2d+1 true log-density calls per gradient, which destroys the reason to use
LAPS.  Random-subspace instantaneous estimates cost O(k) but are too noisy and
fail on curved targets.  This module tests the third route: never build an
instantaneous gradient at all.  Instead fit a smooth surrogate s(x) to the
(x, log p) pairs the ensemble has *already* produced, freeze it, and hand LAPS
grad s as the force.  Optionally supervise the fit with a few central-FD
directional derivatives

    D_v log p(x) ~ [log p(x + h v) - log p(x - h v)] / (2 h)

which are used only as extra training rows -- never turned into a force
directly.

Correctness: exactly as in fdlaps.py, the wrapper's FORWARD pass returns the
TRUE log density and only the custom_vjp BACKWARD pass returns grad s.  So
phase 2 stays a Metropolis-adjusted kernel with the true acceptance ratio, and
the surrogate is frozen within a block, hence a deterministic function of
position.  A bad surrogate costs acceptance, not correctness (phase 1, being
unadjusted, can still bias things).
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib
from dataclasses import dataclass, field
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from blackjax.adaptation import laps_burn_in
from blackjax.eca import run_eca
from blackjax.mcmc.adjusted_mclmc import build_kernel as build_kernel_mclmc
from blackjax.mcmc.hmc import HMCState
from blackjax.mcmc.integrators import (
    generate_isokinetic_integrator,
    mclachlan_coefficients,
)

import fdlaps
import models
from fdlaps import LapsConfig, _mesh, set_bisection_fix

laps_module = importlib.import_module("blackjax.adaptation.laps")


# ==========================================================================
# feature map
# ==========================================================================
@dataclass
class SurrogateSpec:
    """Model class + fitting hyper-parameters for the log-density surrogate."""
    quad: bool = True             # constant + linear + full quadratic in z
    n_rff: int = 128              # random Fourier features (0 disables)
    rff_lengthscales: tuple = (1.0, 2.0, 4.0)   # in whitened units
    lam_poly: float = 1e-8        # ridge on the polynomial block
    lam_rff: float = 1e-4         # ridge on the RFF block
    w_deriv: float = 1.0          # weight of the derivative rows vs value rows
    fd_per_block: int = 0         # directional-FD probes per block (0 = value only)
    fd_h: float = 3e-2            # FD step, whitened units
    buffer_blocks: int = 8        # how many recent blocks of data to keep
    max_points: int = 4000        # cap on value rows (uniform subsample)
    # --- robustness to the huge dynamic range of log p -------------------
    # A plain L2 fit over a buffer that spans the over-dispersed phase-1
    # ensemble AND the converged posterior sees log p vary by ~1e3 nats, and
    # spends all of its capacity on far-tail points the sampler will never
    # revisit.  Measured on the banana: 10% over-dispersed points take the
    # held-out gradient cosine from 0.95 to 0.03.  Two cheap remedies:
    trim_q: float = 0.0           # drop training points below this quantile of log p
    huber_iters: int = 0          # IRLS reweighting passes (0 = plain least squares)
    huber_c: float = 3.0          # Huber cut, in robust-sigma units of the residual
    seed: int = 0
    label: str = ""
    # --- model class ------------------------------------------------------
    # "linear" is the stage-14 basis (quadratic + RFF, closed-form ridge).
    # "mlp" and "gp" are the mainstream alternatives; see models.py.
    model: str = "linear"
    whiten_trimmed: bool = True   # set whitening from the trimmed region only
    # MLP
    mlp_width: int = 64
    mlp_depth: int = 2
    mlp_act: str = "tanh"         # smooth activations only -- grad s is the force
    mlp_steps: int = 1500         # Adam steps on a cold fit
    mlp_steps_warm: int = 400     # ... and on a warm-started refit
    mlp_lr: float = 3e-3
    mlp_wd: float = 1e-6
    mlp_warm_start: bool = True
    mlp_ens: int = 1              # >1: mean of this many independently initialised nets (models.fit_mlp, sec. 115)
    net_off: int = 0              # 1: quadratic mean only, no residual net (models.fit_mlp, sec. 120)
    quad_fd: float = 0.0          # >0: the quadratic mean is also fit on the FD rows, pooled weight (models.fit_mlp, sec. 119)
    mlp_batch: int = 0            # 0 = full batch; else Adam minibatch size
    mlp_opt: str = "adamw"        # "adamw" | "lbfgs" (full-batch quasi-Newton)
    mlp_lbfgs_memory: int = 10
    mlp_quad_mean: bool = True    # closed-form quadratic mean, MLP on the residual
    mlp_quad_diag: bool = False   # sec. 105: diagonal quadratic mean (1+2d features)
    resid_mlp: bool = True        # MLP correction on top of the quadratic
                                  # residual model ("resid" model only)
    quad_ridge: float = 1.0       # scale-aware ridge on the quadratic mean:
                                  # lam_eff ~ quad_ridge * n_par / n_eff
    # GP
    gp_points: int = 600          # value points kept (exact GP is O(N^3))
    gp_ls: float = 1.5            # RBF lengthscale, whitened units
    gp_noise: float = 1e-4        # nugget, in units of var(normalised y)
    gp_quad_mean: bool = True     # quadratic mean function, GP on the residual
    gp_tune: bool = True          # pick (ls, noise) by log marginal likelihood
    gp_reuse_hyper: bool = True   # ... only on the first fit, then reuse
    gp_ls_grid: tuple = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
    gp_noise_grid: tuple = (1e-6, 1e-4, 1e-2)
    gp_ard: bool = False          # per-dimension lengthscales by marginal likelihood
    gp_ard_steps: int = 150
    gp_ard_lr: float = 0.05

    def resolve_label(self):
        if self.label:
            return self.label
        if self.model == "mlp":
            base = (f"mlp{self.mlp_width}x{self.mlp_depth}{self.mlp_act}"
                    f"{'Q' if self.mlp_quad_mean else ''}")
        elif self.model == "gp":
            base = (f"gp{self.gp_points}{'q' if self.gp_quad_mean else ''}"
                    f"{'ard' if self.gp_ard else ''}")
        else:
            base = f"surr{'Q' if self.quad else ''}{self.n_rff}"
        return f"{base}-fd{self.fd_per_block}"


def _rff_draw(spec: SurrogateSpec, d: int):
    """Frequencies / phases for the random-Fourier-feature block."""
    if spec.n_rff == 0:
        return jnp.zeros((0, d)), jnp.zeros((0,))
    key = jax.random.PRNGKey(9000 + spec.seed)
    k1, k2, k3 = jax.random.split(key, 3)
    ls = jnp.asarray(spec.rff_lengthscales)
    which = jax.random.randint(k3, (spec.n_rff,), 0, ls.shape[0])
    omega = jax.random.normal(k1, (spec.n_rff, d)) / ls[which][:, None]
    phase = jax.random.uniform(k2, (spec.n_rff,), minval=0.0, maxval=2 * jnp.pi)
    return omega, phase


def make_feature_fn(spec: SurrogateSpec, d: int):
    """phi(z) -> (m,).  Linear-in-parameters, so both value and directional
    derivative supervision are ordinary linear least-squares rows."""
    omega, phase = _rff_draw(spec, d)
    iu = jnp.triu_indices(d)

    def phi(z):
        parts = [jnp.ones((1,))]
        if spec.quad:
            parts.append(z)
            parts.append(jnp.outer(z, z)[iu])
        if spec.n_rff:
            parts.append(jnp.sqrt(2.0 / spec.n_rff) * jnp.cos(omega @ z + phase))
        return jnp.concatenate(parts)

    m = 1 + (d + d * (d + 1) // 2 if spec.quad else 0) + spec.n_rff
    n_poly = 1 + (d + d * (d + 1) // 2 if spec.quad else 0)
    return phi, m, n_poly


# ==========================================================================
# fitted surrogate  (frozen inside a block)
# ==========================================================================
@dataclass
class FittedSurrogate:
    phi: Callable
    w: jnp.ndarray       # (m,) coefficients, in normalised-y units
    mu: jnp.ndarray      # (d,) whitening centre
    sig: jnp.ndarray     # (d,) whitening scale
    y_scale: float       # log-density scale used to normalise targets

    def value(self, x):
        z = (x - self.mu) / self.sig
        return self.y_scale * jnp.dot(self.phi(z), self.w)

    def grad(self, x):
        return jax.grad(self.value)(x)


def fit_surrogate(spec, phi, m, n_poly, X, Y, D_x=None, D_w=None, D_g=None,
                  warm=None, R=None, keep=None, **mlp_kw):
    """Ridge-fit phi.w to values (X, Y) and directional derivatives.

    D_x   probe locations (x-space)
    D_w   the x-space displacement DIRECTION of the probe (not unit norm)
    D_g   the measured d/dt log p(x + t * D_w) at t = 0

    Storing the x-space direction rather than a whitened one matters: the
    whitening (mu, sig) is re-estimated at every refit, so a direction recorded
    in the whitening of an earlier block would otherwise enter the design
    matrix rotated and rescaled relative to the value rows.  Converting here
    with the CURRENT sig keeps value and derivative rows consistent.

    Both row types are linear in w, so this is one regularised normal-equation
    solve.

    For spec.model in {"mlp", "gp"} the fit is delegated to models.py; `warm`
    carries the previous block's fit so an MLP can be warm-started instead of
    retrained from scratch at every refit.
    """
    if spec.model == "resid":
        # model the residual VECTOR and derive log p = -0.5||r||^2 from it
        assert R is not None, "model='resid' needs the residual matrix R"
        return models.fit_residual(spec, X, Y, R, warm)
    if spec.model == "mlp":
        return models.fit_mlp(spec, X, Y, D_x, D_w, D_g, warm, keep=keep, **mlp_kw)
    assert keep is None, "keep= (trim-exempt rows) is implemented for model='mlp' only"
    if spec.model == "gp":
        return models.fit_gp(spec, X, Y, D_x, D_w, D_g, warm)

    mu = jnp.mean(X, axis=0)
    sig = jnp.std(X, axis=0) + 1e-12
    Z = (X - mu) / sig
    y_mean = jnp.mean(Y)
    y_scale = jnp.std(Y) + 1e-12
    yc = (Y - y_mean) / y_scale

    Phi = jax.vmap(phi)(Z)                                  # (N, m)
    N = Phi.shape[0]
    lam = jnp.concatenate([jnp.full((n_poly,), spec.lam_poly),
                           jnp.full((m - n_poly,), spec.lam_rff)])

    sw = jnp.ones((N,))
    if spec.trim_q > 0.0:
        # keep only the high-log-p region: that is where the ensemble lives and
        # therefore the only place the force has to be right
        sw = (Y >= jnp.quantile(Y, spec.trim_q)).astype(Y.dtype)

    def _value_normal_eqs(weights):
        wsum = jnp.sum(weights) + 1e-30
        Pw = Phi * weights[:, None]
        return Pw.T @ Phi / wsum, Pw.T @ yc / wsum

    A, b = _value_normal_eqs(sw)

    n_der = 0
    A_der = b_der = 0.0
    if D_x is not None and D_x.shape[0] > 0:
        Zd = (D_x - mu) / sig
        Vz = D_w / sig                       # same displacement, current whitening
        # v . grad_z phi(z)  via a jvp -- exact, no finite differencing here
        Jd = jax.vmap(lambda z, v: jax.jvp(phi, (z,), (v,))[1])(Zd, Vz)   # (M, m)
        gd = D_g / y_scale
        M = Jd.shape[0]
        n_der = M
        A_der = spec.w_deriv * (Jd.T @ Jd) / M
        b_der = spec.w_deriv * (Jd.T @ gd) / M

    def _add_deriv(A, b):
        return (A + A_der, b + b_der) if n_der else (A, b)

    w = jnp.linalg.solve(*(lambda A_, b_: (A_ + jnp.diag(lam), b_))(*_add_deriv(A, b)))

    # Huber IRLS: a few reweighting passes downweight whatever residual outliers
    # survive the trim, without giving up the closed-form solve.
    for _ in range(spec.huber_iters):
        r = Phi @ w - yc
        s_rob = 1.4826 * jnp.median(jnp.abs(r - jnp.median(r))) + 1e-12
        hw = jnp.minimum(1.0, spec.huber_c * s_rob / (jnp.abs(r) + 1e-30))
        A, b = _value_normal_eqs(sw * hw)
        w = jnp.linalg.solve(*(lambda A_, b_: (A_ + jnp.diag(lam), b_))(*_add_deriv(A, b)))

    return FittedSurrogate(phi, w, mu, sig, float(y_scale)), int(jnp.sum(sw)), n_der


# ==========================================================================
# gradient injection
# ==========================================================================
def build_logdensity_surrogate(f, surr: FittedSurrogate):
    """True value forward, surrogate gradient backward."""
    gfn = jax.grad(surr.value)

    @jax.custom_vjp
    def logp(x):
        return f(x)

    def fwd(x):
        return f(x), x

    def bwd(x, ct):
        return (ct * gfn(x),)

    logp.defvjp(fwd, bwd)
    return logp


# ==========================================================================
# data buffers
# ==========================================================================
class Buffer:
    """Rolling window of the last `nblocks` harvested ensembles."""

    def __init__(self, nblocks):
        self.nblocks = nblocks
        self.items = []

    def push(self, *arrays):
        self.items.append(arrays)
        if len(self.items) > self.nblocks:
            self.items.pop(0)

    def cat(self, n):
        if not self.items:
            return None
        return tuple(jnp.concatenate([it[i] for it in self.items], axis=0)
                     for i in range(n))

    def __len__(self):
        return sum(it[0].shape[0] for it in self.items)


# ==========================================================================
# blocked LAPS driver
# ==========================================================================
@dataclass
class BlockConfig:
    nblocks1: int = 10            # surrogate refits during phase 1 (burn-in)
    nblocks2: int = 6             # surrogate refits during phase 2 (adjusted)
    refit_in_phase2: bool = True


def _harvest(state):
    return jnp.asarray(state.position), jnp.asarray(state.logdensity)


def run_laps_surrogate(target, cfg: LapsConfig, spec: SurrogateSpec,
                       bcfg: BlockConfig = BlockConfig(), noise_sigma: float = 0.0,
                       grad_mode: str = "surrogate", verbose: bool = False):
    """LAPS with the force supplied by a frozen fitted surrogate.

    grad_mode="exact" runs the identical block structure with the true
    gradient, so the block loop itself is never a confound in the comparison.
    """
    import time
    t0 = time.perf_counter()
    set_bisection_fix(cfg.fix_bisection)

    d = target.d
    f = fdlaps.add_numerical_noise(target.logdensity, noise_sigma)
    f_true_grad = jax.grad(target.logdensity)
    scale = jnp.asarray(target.scale)
    mesh = _mesh()

    calls = {"sample": 0, "fd": 0, "bootstrap": 0}
    phi, m, n_poly = make_feature_fn(spec, d)
    vbuf = Buffer(spec.buffer_blocks)
    dbuf = Buffer(spec.buffer_blocks)
    fit_log = []

    key = jax.random.PRNGKey(cfg.seed + 7)
    key_init, key_boot, key1, key2, key_fd = jax.random.split(key, 5)

    # ---- bootstrap the surrogate from a prior draw (charged) --------------
    def probe_fd(key, X, Yv, n):
        """n central-FD directional derivatives at uniformly chosen ensemble
        points, isotropic directions in whitened coordinates.  2n true calls."""
        if n == 0:
            return (jnp.zeros((0, d)), jnp.zeros((0, d)), jnp.zeros((0,)))
        k1, k2 = jax.random.split(key)
        # Probe the same region the value fit is trained on.  An FD probe out in
        # the over-dispersed tail has an enormous directional derivative and,
        # being one of only a few rows, dominates the entire derivative block --
        # measured on the banana, untrimmed probes take the held-out gradient
        # cosine from 0.96 down to 0.03.  Yv is already known, so this is free.
        keep = jnp.ones(X.shape[0], bool) if spec.trim_q <= 0.0 else (
            Yv >= jnp.quantile(Yv, spec.trim_q))
        p = keep / jnp.sum(keep)
        idx = jax.random.choice(k1, X.shape[0], (n,), replace=True, p=p)
        xs = X[idx]
        v = jax.random.normal(k2, (n, d))
        v = v / jnp.linalg.norm(v, axis=1, keepdims=True)
        sg = jnp.std(X[keep], axis=0) + 1e-12   # ensemble spread, not target.scale
        w_x = v * sg                          # x-space displacement direction
        fp = jax.vmap(f)(xs + spec.fd_h * w_x)
        fm = jax.vmap(f)(xs - spec.fd_h * w_x)
        calls["fd"] += 2 * n
        return xs, w_x, (fp - fm) / (2.0 * spec.fd_h)

    state_surr = [None]

    refit_count = [0]

    def refit(tag):
        refit_count[0] += 1
        X, Y = vbuf.cat(2)
        if X.shape[0] > spec.max_points:
            kk = jax.random.PRNGKey(1234 + cfg.seed * 97 + refit_count[0])
            sel = jax.random.choice(kk, X.shape[0], (spec.max_points,), replace=False)
            X, Y = X[sel], Y[sel]
        dd = dbuf.cat(3)
        if dd is None:
            dd = (None, None, None)
        s, N, M = fit_surrogate(spec, phi, m, n_poly, X, Y, *dd,
                                warm=state_surr[0])
        state_surr[0] = s
        fit_log.append((tag, N, M))
        return s

    if grad_mode != "exact":
        Xb = jax.vmap(target.sample_init)(jax.random.split(key_boot, cfg.num_chains))
        Yb = jax.vmap(f)(Xb)
        calls["bootstrap"] += cfg.num_chains
        vbuf.push(Xb, Yb)
        kfd, key_fd = jax.random.split(key_fd)
        xs, v, g = probe_fd(kfd, Xb, Yb, spec.fd_per_block)
        if spec.fd_per_block:
            dbuf.push(xs, v, g)
        refit("boot")

    # grad_mode selects WHICH PHASE gets the surrogate force.  The objective
    # asks for correctness and efficiency to be judged separately, and the two
    # phases are where they separate:
    #   phase 1 is UNADJUSTED -- a bad force biases the answer and misfits the
    #           diagonal preconditioner;
    #   phase 2 is Metropolis-ADJUSTED against the TRUE log density -- a bad
    #           force can only cost acceptance and mixing, never correctness.
    # So "surr-p2" isolates pure efficiency cost, and "surr-p1" isolates the
    # bias/preconditioning damage.
    _use = {"exact": (False, False), "surrogate": (True, True),
            "surr-p1": (True, False), "surr-p2": (False, True)}[grad_mode]

    def current_logp(phase):
        if not _use[phase - 1]:
            return f
        return build_logdensity_surrogate(f, state_surr[0])

    # ---- phase 1: unadjusted burn-in, blocked ---------------------------
    init_state = laps_burn_in.initialize(key_init, current_logp(1), True,
                                         target.sample_init, cfg.num_chains, mesh, 1)
    calls["sample"] += cfg.num_chains

    save_num = int(np.rint(cfg.save_frac * cfg.num_steps1)) if hasattr(cfg, "save_frac") else int(np.rint(0.2 * cfg.num_steps1))
    obs_bias = lambda x: jnp.square(x)
    contract = lambda e: e

    adap1 = laps_burn_in.Adaptation(
        d, microcanonical=True, alpha=cfg.alpha, bias_type=cfg.bias_type,
        save_num=max(save_num, 2), C=cfg.C, r_end=cfg.r_end,
        observables_for_bias=obs_bias, contract=contract)
    ad_state = adap1.initial_state
    state = init_state
    infos1 = []
    per_block1 = max(cfg.num_steps1 // bcfg.nblocks1, 1)
    keys1 = jax.random.split(key1, bcfg.nblocks1)
    diag = []

    for b in range(bcfg.nblocks1):
        logp = current_logp(1)
        kernel = laps_burn_in.build_kernel(logp, d, True)
        adap1.initial_state = ad_state
        state, ad_state, info = run_eca(keys1[b], state, kernel, adap1, per_block1,
                                        cfg.num_chains, mesh, 1, None, early_stop=False)
        infos1.append(info)
        calls["sample"] += cfg.num_chains * per_block1
        X, Y = _harvest(state)
        if grad_mode != "exact":
            diag.append(_grad_diag(state_surr[0], f_true_grad, X))
            vbuf.push(X, Y)
            kfd, key_fd = jax.random.split(key_fd)
            xs, v, g = probe_fd(kfd, X, Y, spec.fd_per_block)
            if spec.fd_per_block:
                dbuf.push(xs, v, g)
            s = refit(f"p1b{b}")
            # the carried gradient is stale w.r.t. the new surrogate; refresh it
            # (free: no true log-density calls, only surrogate evaluations)
            if _use[0]:
                state = state._replace(logdensity_grad=jax.vmap(jax.grad(s.value))(X))
        if verbose:
            print(f"  p1 block {b}: eps={float(np.asarray(info['step_size'])[-1]):.4g} "
                  f"equi={float(np.asarray(info['equi_diag'])[-1]):.4g}", flush=True)

    # ---- transition to phase 2 (mirrors blackjax.adaptation.laps.laps) ----
    coeffs = mclachlan_coefficients
    acc_prob_target = cfg.acc_prob if getattr(cfg, "acc_prob", None) else 0.7
    gcps = len(coeffs) // 2

    if cfg.diagonal_preconditioning:
        imm = ad_state.inverse_mass_matrix
        ad_state = ad_state._replace(step_size=ad_state.step_size / jnp.sqrt(jnp.average(imm)))
    else:
        imm = 1.0

    integrator = generate_isokinetic_integrator(coeffs)
    built = build_kernel_mclmc(integrator=integrator)

    state2 = HMCState(state.position, state.logdensity, state.logdensity_grad)
    num_samples = cfg.num_steps2 // (gcps * cfg.steps_per_sample)
    ad2_state = laps_module.AdaptationState(
        cfg.steps_per_sample, float(ad_state.step_size),
        (jnp.array([-jnp.inf, jnp.inf]), False), 0)

    infos2 = []
    per_block2 = max(num_samples // bcfg.nblocks2, 1)
    nb2 = max(num_samples // per_block2, 1)
    keys2 = jax.random.split(key2, nb2)

    for b in range(nb2):
        logp = current_logp(2)
        kernel = lambda k, st, ad: built(
            rng_key=k, state=st, logdensity_fn=logp, step_size=ad.step_size,
            integration_steps_params=(ad.steps_per_sample,),
            inverse_mass_matrix=imm, L_proposal_factor=1.25)
        adap2 = laps_module.Adaptation(
            ad2_state, num_samples // 2, cfg.steps_per_sample, acc_prob_target,
            contract=contract, observables_for_bias=obs_bias)
        adap2.initial_state = ad2_state
        state2, ad2_state, info = run_eca(keys2[b], state2, kernel, adap2, per_block2,
                                          cfg.num_chains, mesh, 1, None)
        infos2.append(info)
        calls["sample"] += cfg.num_chains * per_block2 * cfg.steps_per_sample * gcps
        X, Y = _harvest(state2)
        if grad_mode != "exact":
            diag.append(_grad_diag(state_surr[0], f_true_grad, X))
            if bcfg.refit_in_phase2 and b < nb2 - 1:
                vbuf.push(X, Y)
                kfd, key_fd = jax.random.split(key_fd)
                xs, v, g = probe_fd(kfd, X, Y, spec.fd_per_block)
                if spec.fd_per_block:
                    dbuf.push(xs, v, g)
                s = refit(f"p2b{b}")
                if _use[1]:
                    state2 = state2._replace(logdensity_grad=jax.vmap(jax.grad(s.value))(X))
        if verbose:
            print(f"  p2 block {b}: acc={float(np.asarray(info['acc_prob'])[-1]):.4g} "
                  f"eps={float(np.asarray(info['step_size'])[-1]):.4g}", flush=True)

    jax.block_until_ready(state2.position)
    wall = time.perf_counter() - t0

    info1 = {k: np.concatenate([np.asarray(i[k]) for i in infos1]) for k in infos1[0]}
    info2 = {k: np.concatenate([np.asarray(i[k]) for i in infos2]) for k in infos2[0]}
    return _summarize(target, spec, cfg, bcfg, info1, info2, gcps, acc_prob_target,
                      state2, wall, noise_sigma, calls, diag, grad_mode)


def _grad_diag(surr, true_grad_fn, X):
    """Force quality of grad s against the exact gradient, on points NOT yet in
    the training buffer (this block's fresh ensemble, i.e. held-out and
    posterior-relevant by construction).  Diagnostic only -- the sampler
    metrics are the real objective.

    eps_g is the AGGREGATE relative force error

        eps_g = sqrt( sum_i |g_hat_i - g_i|^2 / sum_i |g_i|^2 )

    which is the quantity the synthetic-force calibration in forcequality.py
    controls exactly, so surrogate runs and controlled-error runs can be put on
    the same axis.  The per-point median of |dg|/|g| reported by fitprobe is a
    different (and always smaller) number; both are kept.
    """
    gs = jax.vmap(jax.grad(surr.value))(X)
    gt = jax.vmap(true_grad_fn)(X)
    ns, nt = jnp.linalg.norm(gs, axis=1), jnp.linalg.norm(gt, axis=1)
    cos = jnp.sum(gs * gt, axis=1) / (ns * nt + 1e-300)
    eps_g = jnp.sqrt(jnp.sum((gs - gt) ** 2) / (jnp.sum(gt ** 2) + 1e-300))
    return (float(jnp.median(cos)), float(jnp.median(ns / (nt + 1e-300))),
            float(eps_g))


def _summarize(target, spec, cfg, bcfg, i1, i2, gcps, acc_target, final_state,
               wall, noise_sigma, calls, diag, grad_mode):
    d = target.d
    n1 = i1["step_size"].shape[0]
    n2 = i2["step_size"].shape[0]
    total_calls = calls["sample"] + calls["fd"] + calls["bootstrap"]

    x = np.asarray(final_state.position)
    E_x2 = (x ** 2).mean(0)
    var_true = np.asarray(target.E_x2)
    width_ratio = float(np.mean(np.sqrt(E_x2 / var_true)))
    mu_true = np.asarray(getattr(target, 'E_x', np.zeros_like(var_true)))
    mean_shift = float(np.max(np.abs(x.mean(0) - mu_true) / np.sqrt(var_true)))

    obs2 = np.asarray(i2["bias"])
    half = obs2[obs2.shape[0] // 2:] if obs2.ndim == 2 and obs2.shape[0] >= 4 else None
    E_x2_t = half.mean(0) if half is not None else E_x2
    bsq_t = (E_x2_t - var_true) ** 2 / np.asarray(target.Var_x2)
    bias_max_t, bias_avg_t = float(bsq_t.max()), float(bsq_t.mean())
    ess_t = 1.0 / max(bias_max_t, 1e-300)
    acc = float(i2["acc_prob"][-1])
    acc_mean = float(np.mean(i2["acc_prob"][i2["acc_prob"].shape[0] // 2:]))

    if diag:
        late = diag[len(diag) // 2:]
        cos_med = float(np.median([c for c, _, _ in late]))
        mag_med = float(np.median([mg for _, mg, _ in late]))
        eps_g = float(np.median([e for _, _, e in late]))
        cos_p1 = float(np.median([c for c, _, _ in diag]))
        eps_g_all = float(np.median([e for _, _, e in diag]))
    else:
        cos_med = mag_med = cos_p1 = eps_g = eps_g_all = np.nan

    return dict(
        target=target.name, d=d, kappa=float(target.kappa),
        grad=("exact-blocked" if grad_mode == "exact"
              else (spec.resolve_label() if grad_mode == "surrogate"
                    else f"{grad_mode}:{spec.resolve_label()}")),
        mode=grad_mode, n_rff=spec.n_rff, quad=spec.quad,
        fd_per_block=spec.fd_per_block, fd_h=spec.fd_h, w_deriv=spec.w_deriv,
        buffer_blocks=spec.buffer_blocks,
        nblocks1=bcfg.nblocks1, nblocks2=bcfg.nblocks2,
        noise_sigma=noise_sigma, num_chains=cfg.num_chains, seed=cfg.seed,
        n_steps_phase1=n1, n_samples_phase2=n2, grad_calls_per_step=gcps,
        calls_sample=calls["sample"], calls_fd=calls["fd"],
        calls_bootstrap=calls["bootstrap"], total_calls=total_calls,
        fd_overhead_frac=calls["fd"] / max(total_calls, 1),
        fd_calls_per_iter=calls["fd"] / max(n1 + n2 * cfg.steps_per_sample * gcps, 1),
        acc_prob=acc, acc_prob_mean=acc_mean, acc_target=float(acc_target),
        step_size=float(i2["step_size"][-1]),
        equi_diag_end=float(i1["equi_diag"][-1]),
        bias_max_tavg=bias_max_t, bias_avg_tavg=bias_avg_t,
        width_ratio=width_ratio, max_mean_shift=mean_shift,
        ess_tavg=ess_t, calls_per_ess=total_calls / ess_t,
        cos_sim=cos_med, grad_mag_ratio=mag_med, cos_sim_all=cos_p1,
        eps_g=eps_g, eps_g_all=eps_g_all, model=spec.model,
        wall_s=wall,
    )
