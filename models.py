"""Surrogate model classes for the LAPS force: linear-in-parameters (the
stage-14 baseline), a small smooth MLP, and a GP / kernel ridge regressor.

All three fit the SCALAR log density s(x) ~ log p(x); LAPS is handed
grad_x s as its force.  All three accept two kinds of supervision:

    values                y_i    = log p(x_i)                (free -- the
                                                              ensemble already
                                                              computed them)
    directional derivs    g_j    = v_j . grad log p(x_j)      (2 true calls
                                                              each, central FD)

and every model exposes the same interface: an object with ``.value(x)``
that is differentiable by ``jax.grad``.

Two properties are load-bearing and are shared by all model classes:

 * ``trim_q`` -- the training buffer spans the over-dispersed phase-1 ensemble
   and the converged posterior, over which log p varies by ~1e3 nats.  An
   unweighted fit spends its capacity on far-tail points the sampler will never
   revisit (RESULTS.md sec. 8a).  Trimming is applied as a 0/1 sample weight so
   array shapes stay fixed and jitted code does not recompile.

 * the fit is a deterministic function of the data, and is FROZEN inside a
   LAPS block, so the force stays a deterministic function of position and the
   phase-2 Metropolis argument survives.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


# ==========================================================================
# shared: whitening + trim weights
# ==========================================================================
def _prep(X, Y, trim_q, whiten_trimmed=True):
    """Whitening statistics and 0/1 trim weights.

    Whitening on the TRIMMED set (rather than the whole buffer) matters for the
    local models: a GP lengthscale or an MLP input scale set by the
    over-dispersed tail is wrong by a large factor for the region the sampler
    actually occupies.  The linear model is scale-covariant enough not to care,
    which is why the stage-14 code did not need this.
    """
    sw = jnp.ones(Y.shape[0]) if trim_q <= 0.0 else (
        Y >= jnp.quantile(Y, trim_q)).astype(Y.dtype)
    ref = sw[:, None] if whiten_trimmed else jnp.ones_like(sw)[:, None]
    n = jnp.sum(ref) + 1e-30
    mu = jnp.sum(X * ref, axis=0) / n
    sig = jnp.sqrt(jnp.sum(((X - mu) ** 2) * ref, axis=0) / n) + 1e-12
    yw = sw if whiten_trimmed else jnp.ones_like(sw)
    ny = jnp.sum(yw) + 1e-30
    y_mean = jnp.sum(Y * yw) / ny
    y_scale = jnp.sqrt(jnp.sum(((Y - y_mean) ** 2) * yw) / ny) + 1e-12
    return mu, sig, float(y_mean), float(y_scale), sw


def _quad_mean_fit(Z, yc, sw, lam, d, ridge_scale=1.0, diag=False):
    """Ridge-fit constant + linear + quadratic; the mean function for both the
    GP and the MLP.

    A GP with a zero mean reverts to the mean outside the data, which for a log
    density is exactly backwards -- the force should keep pointing inward.  A
    quadratic mean gives the right behaviour in the tail and makes a Gaussian
    target exact, leaving the flexible part to model only the departure from
    Gaussianity.

    **The ridge has to scale with dimension.**  This block has
    n_par = 1 + d + d(d+1)/2 parameters: 45 at d=8, 153 at d=16, 561 at d=32.
    A fixed tiny ridge (the original 1e-8) is harmless when n_eff >> n_par and
    catastrophic when they are comparable -- the solve is then near-singular and
    the mean function extrapolates wildly, which at d=16 made the MLP *worse*
    with a mean function than without one (adapted step size 1e-6 vs 1e-2),
    the opposite of the d=8 behaviour.  That is a conditioning artefact, not a
    property of the model class.

    So the ridge is a scale-aware *hinge*: zero while n_eff > 4 n_par, growing
    only as n_eff approaches n_par, and measured relative to the mean diagonal
    of the normal matrix so it is invariant to the feature scale.  A plain
    `n_par / n_eff` ridge was tried and is too aggressive -- it degrades the fit
    where the block is perfectly well determined (d=16, 2048 values: eps_g
    0.383 unregularised vs 0.466 with a full ridge).  The hinge leaves that
    regime untouched and only rescues the under-determined one.
    """
    # diag (sec. 105): constant + linear + SQUARES only, 1 + 2d features instead
    # of 1 + d + d(d+1)/2 -- the full block is a d^2 x d^2 solve per refit,
    # infeasible past d ~ 60.  In Laplace-whitened coordinates the posterior is
    # already ~N(0, I), so the diagonal keeps the tail behaviour that is the
    # point of the mean function; the MLP models the rest.
    iu = (jnp.arange(d), jnp.arange(d)) if diag else jnp.triu_indices(d)
    F = jax.vmap(lambda z: jnp.concatenate(
        [jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z)
    Fw = F * sw[:, None]
    n_eff = jnp.sum(sw) + 1e-30
    A0 = Fw.T @ F / n_eff
    n_par = F.shape[1]
    scale = jnp.mean(jnp.diag(A0)) + 1e-30
    hinge = jnp.maximum(0.0, n_par / n_eff - 0.25)
    lam_eff = (lam + ridge_scale * hinge) * scale
    A = A0 + lam_eff * jnp.eye(n_par)
    b = Fw.T @ yc / n_eff
    beta = jnp.linalg.solve(A, b)
    return beta, iu, F @ beta


# Compiled once per (shape, d, diag) and reused across refits: run eagerly, the
# solve above is dispatched op by op on every refit.  Same arithmetic.
_quad_mean_fit_jit = jax.jit(_quad_mean_fit, static_argnames=("d", "diag"))


def _quad_fd_fit(Z, yc, sw, Zd, Vz, gd, swd, wfd, d):
    """sec. 119: full quadratic on value rows (weight sw) + directional-derivative rows (weight swd, pooled
    block weight wfd).  Same hinge ridge as _quad_mean_fit, counted on all rows."""
    iu = jnp.triu_indices(d)
    F = jax.vmap(lambda z: jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z)
    D = jax.vmap(lambda z, w: jnp.concatenate([jnp.zeros((1,)), w, (jnp.outer(w, z) + jnp.outer(z, w))[iu]]))(Zd, Vz)
    nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + 1e-30
    A = (F * sw[:, None]).T @ F / nv + wfd * (D * swd[:, None]).T @ D / nd
    b = (F * sw[:, None]).T @ yc / nv + wfd * (D * swd[:, None]).T @ gd / nd
    p_ = F.shape[1]; sc = jnp.mean(jnp.diag(A)) + 1e-30
    hinge = 1e-6                                  # no n/p hinge: the FD rows make the system determined
    beta = jnp.linalg.solve(A + (1e-8 + hinge) * sc * jnp.eye(p_), b)
    return beta, iu, F @ beta


_quad_fd_fit_dense_jit = jax.jit(_quad_fd_fit, static_argnames=("d",))


@partial(jax.jit, static_argnames=("d",))
def _qfd_acc(Z, w, y, Zd, Vz, gd, wd, d):
    iu = jnp.triu_indices(d)
    F = jax.vmap(lambda z: jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z)
    D = jax.vmap(lambda z, v: jnp.concatenate([jnp.zeros((1,)), v, (jnp.outer(v, z) + jnp.outer(z, v))[iu]]))(Zd, Vz)
    return (F * w[:, None]).T @ F, (F * w[:, None]).T @ y, (D * wd[:, None]).T @ D, (D * wd[:, None]).T @ gd


@partial(jax.jit, static_argnames=("d",))
def _qfd_pred(Z, beta, d):
    iu = jnp.triu_indices(d)
    return jax.vmap(lambda z: jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z) @ beta


_QFD_CHUNK = 4096
_QFD_DENSE_MAX = float(os.environ.get("GFL_QFD_DENSE_MAX", 4e7))                             # feature entries below which the dense single call is used


def _quad_fd_fit_jit(Z, yc, sw, Zd, Vz, gd, swd, wfd, d):
    """_quad_fd_fit with the normal equations accumulated over row chunks (2026-10-25: the dense n x p feature matrices
    were ~30 GB at d100 with 160k rows -> OOM kills of skban_d100 productions at the refit).  Same arithmetic."""
    p_ = 1 + d + d * (d + 1) // 2
    if (Z.shape[0] + Zd.shape[0]) * p_ <= _QFD_DENSE_MAX:                 # small problem: one dense call
        return _quad_fd_fit_dense_jit(Z, yc, sw, Zd, Vz, gd, swd, wfd, d)
    C = _QFD_CHUNK
    def pad(A, n):
        return jnp.concatenate([A, jnp.zeros((n - A.shape[0],) + A.shape[1:], A.dtype)]) if A.shape[0] < n else A
    nc = max(-(-Z.shape[0] // C), -(-Zd.shape[0] // C))
    AF = jnp.zeros((p_, p_)); bF = jnp.zeros(p_); AD = jnp.zeros((p_, p_)); bD = jnp.zeros(p_)
    for i in range(nc):
        sl = slice(i * C, (i + 1) * C)
        z_, w_, y_ = pad(Z[sl], C), pad(sw[sl], C), pad(yc[sl], C)      # zero weight on padded rows
        zd_, vz_, g_, wd_ = pad(Zd[sl], C), pad(Vz[sl], C), pad(gd[sl], C), pad(swd[sl], C)
        a1, b1, a2, b2 = _qfd_acc(z_, w_, y_, zd_, vz_, g_, wd_, d)
        AF, bF, AD, bD = AF + a1, bF + b1, AD + a2, bD + b2
    nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + 1e-30
    A = AF / nv + wfd * AD / nd; b = bF / nv + wfd * bD / nd
    sc = jnp.mean(jnp.diag(A)) + 1e-30
    beta = jnp.linalg.solve(A + (1e-8 + 1e-6) * sc * jnp.eye(p_), b)
    pred = jnp.concatenate([_qfd_pred(pad(Z[i * C:(i + 1) * C], C), beta, d)[:min(C, Z.shape[0] - i * C)]
                            for i in range(-(-Z.shape[0] // C))])
    return beta, jnp.triu_indices(d), pred


# ---- 2026-10-31: incremental normal equations for the chunked quadratic (production refits) ----------------------------
# Between refits ~90% of the rows (exploration bubble + FD rows, at the END of the value rows) are unchanged; only the
# whitening frame (mu, sig), y_mean/y_scale and a few 0/1 trim weights move.  A quadratic in z = (x - mu)/sig is a fixed
# linear map of a quadratic in x: f(z) = T f(x), and the FD features transform the same way, so the normal equations are
# accumulated in the RAW frame per chunk (cached by content; weight flips applied as rank-k updates) and mapped once,
# A_z = T A_x T^T, b_z = T b_x.  Same estimator as _quad_fd_fit_jit up to rounding.  GFL_QCACHE=0 disables it.
_QCACHE = {}                                       # (kind, digest) -> [G, h, s, w]; LRU by insertion order
_QCACHE_MAX_GB = float(os.environ.get("GFL_QCACHE_GB", "6"))


@partial(jax.jit, static_argnames=("d",))
def _qacc_v(Z, w, y, d):
    iu = jnp.triu_indices(d)
    F = jax.vmap(lambda z: jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z)
    Fw = F * w[:, None]
    return Fw.T @ F, Fw.T @ y


@partial(jax.jit, static_argnames=("d",))
def _qacc_d(Zd, Vz, w, g, d):
    iu = jnp.triu_indices(d)
    D = jax.vmap(lambda z, v: jnp.concatenate([jnp.zeros((1,)), v, (jnp.outer(v, z) + jnp.outer(z, v))[iu]]))(Zd, Vz)
    Dw = D * w[:, None]
    return Dw.T @ D, Dw.T @ g


def _quad_frame_T(mu, sig, d):
    """T with f(z) = T f(x), z = (x - mu) / sig, f = [1, x, (x x^T)[triu]]."""
    a, c = 1.0 / np.asarray(sig, float), -np.asarray(mu, float) / np.asarray(sig, float)
    i0, i1 = np.triu_indices(d); p = 1 + d + len(i0); T = np.zeros((p, p)); r = np.arange(d)
    T[0, 0] = 1.0; T[1 + r, 0] = c; T[1 + r, 1 + r] = a
    q = 1 + d + np.arange(len(i0))
    T[q, 0] = c[i0] * c[i1]; T[q, q] = a[i0] * a[i1]
    np.add.at(T, (q, 1 + i0), a[i0] * c[i1]); np.add.at(T, (q, 1 + i1), a[i1] * c[i0])
    return T


def _qcache_acc(kind, arrs, w, d):
    """Sum of one block's normal-equation contributions over CONTENT-DEFINED chunks (a boundary follows a row whose
    value hash is 0 mod 1024, after >= C/2 rows, forced at C), each chunk cached by content: rows inserted anywhere
    (production appends to Zb, before the fixed bubble rows) only change the chunk they land in.
    arrs: tuple of row arrays (value: (X, Y); FD: (X, V, G))."""
    import hashlib
    C = _QFD_CHUNK; n = len(w); p_ = 1 + d + d * (d + 1) // 2
    G = np.zeros((p_, p_)); h = np.zeros(p_); keep = set()
    hv = (np.abs(np.asarray(arrs[0], float) @ np.random.default_rng(12345).standard_normal(d)) * 1e6).astype(np.int64) % 1024
    cut = [0]
    while cut[-1] < n:
        i = cut[-1]; z_ = np.nonzero(hv[i + C // 2:min(n, i + C)] == 0)[0]
        cut.append(min(n, i + C // 2 + int(z_[0]) + 1) if len(z_) else min(n, i + C))
    for b0, e in zip(cut[:-1], cut[1:]):
        rows = [np.ascontiguousarray(A[b0:e]) for A in arrs]; w_ = np.asarray(w[b0:e], float)
        dg = hashlib.blake2b(b"".join(r.tobytes() for r in rows) + bytes(str(rows[0].shape), "ascii"), digest_size=16).digest()
        key = (kind, dg); keep.add(key); m = len(w_)
        def acc(r_, ww, L=C):                                            # zero-weight padding to L rows (fixed jit shapes)
            pad = lambda A: np.concatenate([A, np.zeros((L - len(A),) + A.shape[1:])]) if len(A) < L else A
            return _qacc_v(pad(r_[0]), pad(ww), pad(r_[1]), d) if kind == "v" else \
                _qacc_d(pad(r_[0]), pad(r_[1]), pad(ww), pad(r_[2]), d)
        ent = _QCACHE.get(key)
        if ent is not None and (ent[2] != w_).sum() <= C // 8:           # cached: rank-k update for the flipped weights
            fl = np.nonzero(ent[2] != w_)[0]
            if len(fl):
                dG, dh = acc([r[fl] for r in rows], (w_ - ent[2])[fl], C // 8)
                ent[0] = ent[0] + np.asarray(dG); ent[1] = ent[1] + np.asarray(dh); ent[2] = w_
            _QCACHE[key] = _QCACHE.pop(key)                              # LRU: most recent last
        else:
            G_, h_ = acc(rows, w_); ent = _QCACHE[key] = [np.asarray(G_), np.asarray(h_), w_]
        G += ent[0]; h += ent[1]
    per = p_ * p_ * 8 / 1e9
    while len(_QCACHE) * per > _QCACHE_MAX_GB:                           # evict least recent, never this call's chunks
        old = next((k for k in _QCACHE if k not in keep), None)
        if old is None: break
        del _QCACHE[old]
    return G, h


def _quad_fd_fit_cached(X, Y, sw, D_x, D_w, D_g, swd, wfd, mu, sig, y_mean, y_scale, d):
    """= _quad_fd_fit_jit(Z, yc, sw, Zd, Vz, D_g / y_scale, swd, wfd, d) with Z = (X - mu)/sig, yc = (Y - y_mean)/y_scale,
    Zd = (D_x - mu)/sig, Vz = D_w/sig, computed from cached raw-frame normal equations."""
    X, Y, D_x, D_w, D_g = (np.asarray(a, float) for a in (X, Y, D_x, D_w, D_g))
    sw, swd = np.asarray(sw, float), np.asarray(swd, float)
    GF, hY = _qcache_acc("v", (X, Y), sw, d)
    GD, hD = _qcache_acc("d", (D_x, D_w, D_g), swd, d)
    nv, nd = sw.sum() + 1e-30, swd.sum() + 1e-30
    import scipy.sparse as _sp
    Tm = _sp.csr_matrix(_quad_frame_T(mu, sig, d))                      # <= 4 nonzeros per row: O(p^2) transform
    A = Tm @ (Tm @ (GF / nv + wfd * GD / nd)).T                          # = T A_x T^T (A_x symmetric)
    A = 0.5 * (A + A.T)
    b = Tm @ ((hY - y_mean * GF[:, 0]) / (y_scale * nv) + wfd * hD / (y_scale * nd))
    sc = np.mean(np.diag(A)) + 1e-30
    beta = jnp.linalg.solve(jnp.asarray(A + (1e-8 + 1e-6) * sc * np.eye(len(b))), jnp.asarray(b))
    bx = jnp.asarray(Tm.T @ np.asarray(beta))                            # same quadratic in raw-frame coefficients
    C = _QFD_CHUNK; nc = -(-len(X) // C)
    Xp = np.concatenate([X, np.zeros((nc * C - len(X), d))])
    pred = jnp.asarray(np.concatenate([np.asarray(_qfd_pred(Xp[i * C:(i + 1) * C], bx, d)) for i in range(nc)])[:len(X)])
    return beta, jnp.triu_indices(d), pred


def _pad_rows(A, m):
    """Zero-pad axis 0 to m rows (padded rows are never sampled -- see _adam_minibatch)."""
    return jnp.concatenate([A, jnp.zeros((m - A.shape[0],) + A.shape[1:], A.dtype)]) if m > A.shape[0] else A


def _bucket(n, q=4096):
    return -(-n // q) * q


@partial(jax.jit, static_argnames=("act_name", "steps", "nb", "w_der", "lr", "wd"))
def _adam_minibatch(params, Z, yc, sw, Zd, Vz, gd, n, nd, key, *, act_name, steps, nb, w_der, lr, wd):
    """Minibatch Adam for fit_mlp, compiled ONCE and reused across refits.

    The old in-place version built a fresh scan body closing over the data on
    every call, so every refit re-traced and recompiled the loop with the
    training set embedded as constants (~1 s per refit at 84k rows).  Here the
    data are arguments, padded to fixed buckets by the caller; minibatch indices
    are drawn from the first n / nd (real) rows only, so padding never enters
    the loss and the optimisation is the same as before.
    """
    import optax
    act = _ACT[act_name]
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(sched, weight_decay=wd))

    def loss_b(p, idx, idd):
        zb, yb, wb = Z[idx], yc[idx], sw[idx]
        pred = jax.vmap(lambda z: _mlp_apply(p, z, act))(zb)
        lv = jnp.sum(wb * (pred - yb) ** 2) / (jnp.sum(wb) + 1e-30)
        if w_der == 0.0:
            return lv
        dpred = jax.vmap(lambda z, v: jax.jvp(
            lambda zz: _mlp_apply(p, zz, act), (z,), (v,))[1])(Zd[idd], Vz[idd])
        return lv + w_der * jnp.mean((dpred - gd[idd]) ** 2)

    def body(carry, _):
        p, s, k = carry
        k, kb, kd = jax.random.split(k, 3)
        idx = jax.random.randint(kb, (nb,), 0, n)
        idd = jax.random.randint(kd, (nb,), 0, nd)
        l, g = jax.value_and_grad(loss_b)(p, idx, idd)
        upd, s = opt.update(g, s, p)
        return (optax.apply_updates(p, upd), s, k), l

    (params, _, _), _ = jax.lax.scan(body, (params, opt.init(params), key), None, length=steps)
    return params


# ==========================================================================
# 1. small smooth MLP
# ==========================================================================
_ACT = {"tanh": jnp.tanh,
        "silu": lambda t: t * jax.nn.sigmoid(t),
        # plain logistic sigmoid: smooth, but SATURATING and bounded in (0,1)
        # with max derivative 1/4, so the force it can represent is weaker than
        # silu/gelu at the same width.  Added for sec. 95 measurement.
        "sigmoid": jax.nn.sigmoid,
        "softplus": jax.nn.softplus,
        "gelu": jax.nn.gelu,
        # relu is NOT smooth: grad s is the FORCE, so a relu net gives a
        # piecewise-constant, discontinuous force.  Metropolis-adjusted phase 2
        # stays EXACT (the force is still a deterministic function of position,
        # so the integrator map is reversible and volume preserving), but the
        # energy error per trajectory is larger, so it is paid for in
        # acceptance.  Unadjusted phase 1 has no such protection.  Kept for
        # measurement, not recommended blind.
        "relu": jax.nn.relu}


def _mlp_init(key, d, width, depth, scale=1.0, out=1):
    sizes = [d] + [width] * depth + [out]
    ps = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        # Glorot; the last layer is shrunk so the net starts near zero and the
        # early Adam steps are not fighting a large random surface.
        s = jnp.sqrt(2.0 / (sizes[i] + sizes[i + 1])) * (0.1 if i == len(sizes) - 2 else scale)
        ps.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) * s,
                   jnp.zeros((sizes[i + 1],))))
    return ps


def _mlp_apply(params, z, act):
    h = z
    for W, b in params[:-1]:
        h = act(h @ W + b)
    W, b = params[-1]
    out = h @ W + b
    return out[0] if out.shape[-1] == 1 else out


@dataclass
class MLPSurrogate:
    params: Any
    act_name: str
    mu: jnp.ndarray
    sig: jnp.ndarray
    y_scale: float
    beta: Optional[jnp.ndarray] = None    # quadratic mean-function coefficients
    iu: Any = None
    ens: int = 1                          # >1: params is a list of `ens` nets, the residual is their mean (spec.mlp_ens)
    add: Any = None                       # 2026-10-24 additive residual (net_off=2): dict(A, C, S, c) -- sum_j sum_b c_bj phi((u_j - C_bj) / S_j), u = z A

    def value(self, x):
        z = (x - self.mu) / self.sig
        if self.params is None:                                   # quadratic-only (spec.net_off, sec. 120)
            out = 0.0
        elif self.ens > 1:
            out = sum(_mlp_apply(p, z, _ACT[self.act_name]) for p in self.params) / self.ens
        else:
            out = _mlp_apply(self.params, z, _ACT[self.act_name])
        if self.beta is not None:
            feats = jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[self.iu]])
            out = out + jnp.dot(feats, self.beta)
        if self.add is not None:
            u = z @ self.add["A"]; t = (u[None, :] - self.add["C"]) / self.add["S"][None, :]
            out = out + jnp.sum(self.add["c"] * jnp.exp(-0.5 * t ** 2))
        return self.y_scale * out


FIT_T = {}                # fit_mlp: seconds spent in the closed-form quadratic of the last fit
ADD_FRAME = None          # set by the caller: L with x = x0 + L z for the coordinates the surrogate is fitted in (None = identity)


def _additive_fit(Z, yc, sw, Zd, Vz, gd, swd, wfd, beta, iu, sig, B=10, seed=0):
    """2026-10-24 (net_off=2): quadratic + first-order ANOVA (additive) residual along the quadratic's principal axes,
    fitted JOINTLY (offline, KS75_k1_s1: joint value sd 0.97 nats vs 1.89 sequential vs 2.14 quad-only -- fitted first,
    the quadratic absorbs the non-Gaussian part into wrong curvature).  Inputs are the quadratic's residuals (yc, gd), so
    solving for (delta beta, c) on them is the joint fit.  Axes: eigenvectors of the first quadratic's Hessian in x-space
    (x = mu + sig z), unit curvature: u = z A, A = diag(sig) V diag(sqrt(w)).  Basis: B Gaussian RBFs per axis at the
    2..98% quantiles of the kept u_j, width = mean spacing.  Weighted ridge normal equations accumulated in row chunks
    (value rows: trim weights sw; FD rows: wfd x swd, as the quadratic); ridge 1e-10 on the quadratic block, lambda on the
    additive block from {1e-6 .. 1e-2} x mean diagonal on a random 10% held-out split, then refit on all rows.
    Returns (add dict, beta + delta beta, held-out loss ratio vs the quadratic alone)."""
    import numpy as np
    Z, yc, sw, Zd, Vz, gd, swd = (np.asarray(a, float) for a in (Z, yc, sw, Zd, Vz, gd, swd))
    d = Z.shape[1]; i0_, i1_ = np.asarray(iu[0]), np.asarray(iu[1]); nq = 1 + d + len(i0_)
    Ub = np.zeros((d, d)); Ub[i0_, i1_] = np.asarray(beta)[1 + d:]
    sg = np.asarray(sig, float); Hx = -(Ub + Ub.T) / sg[:, None] / sg[None, :]      # Hessian w.r.t. the caller's coordinates
    L = ADD_FRAME                                                                     # x = x0 + L (caller coords): axes in the TARGET's x-space
    if L is not None:                                                                 # (in a whitened frame H ~ I and the eigenvectors are arbitrary)
        Li = np.linalg.inv(np.asarray(L, float)); Hx = Li.T @ Hx @ Li
    w, V = np.linalg.eigh(0.5 * (Hx + Hx.T)); w = np.maximum(w, 1e-12 * max(w.max(), 1e-300))
    A = sg[:, None] * ((np.asarray(L, float).T @ V) if L is not None else V) * np.sqrt(w)[None, :]
    u_all = Z @ A; C = np.quantile(u_all[sw > 0], np.linspace(0.02, 0.98, B), axis=0); S = np.maximum(np.diff(C, axis=0).mean(0), 1e-6)
    def feats_v(z):
        u = z @ A; t = (u[:, None, :] - C[None]) / S
        return np.c_[np.ones(len(z)), z, (z[:, :, None] * z[:, None, :])[:, i0_, i1_], np.exp(-0.5 * t ** 2).reshape(len(z), -1)]
    def feats_d(z, v):
        u, wv = z @ A, v @ A; t = (u[:, None, :] - C[None]) / S; M = v[:, :, None] * z[:, None, :]; M = M + np.transpose(M, (0, 2, 1))
        return np.c_[np.zeros(len(z)), v, M[:, i0_, i1_], (-t / S * np.exp(-0.5 * t ** 2) * wv[:, None, :]).reshape(len(z), -1)]
    rng = np.random.default_rng(seed); hv_ = rng.random(len(yc)) < 0.1; hd_ = rng.random(len(gd)) < 0.1
    nf = nq + B * d; G = {0: np.zeros((nf, nf)), 1: np.zeros((nf, nf))}; r = {0: np.zeros(nf), 1: np.zeros(nf)}; yy = {0: 0.0, 1: 0.0}
    for X_, Y_, W_, H_, fe in ((Z, yc, sw, hv_, lambda a, b: feats_v(a)), (Zd, gd, wfd * swd, hd_, feats_d)):
        for j in range(0, len(Y_), 2048):
            sl = slice(j, j + 2048); F = fe(X_[sl], Vz[sl] if fe is feats_d else None); wt = W_[sl]; ho = H_[sl]
            for h_, m_ in ((0, ~ho), (1, ho)):
                Fw = F[m_] * wt[m_, None]; G[h_] += Fw.T @ F[m_]; r[h_] += Fw.T @ Y_[sl][m_]; yy[h_] += float(np.sum(wt[m_] * Y_[sl][m_] ** 2))
    dg = np.mean(np.diag(G[0])); best = None
    for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        reg = np.r_[np.full(nq, 1e-10), np.full(B * d, lam)] * dg
        c = np.linalg.solve(G[0] + np.diag(reg), r[0]); e = c @ G[1] @ c - 2 * c @ r[1] + yy[1]
        if best is None or e < best[0]: best = (e, lam)
    reg = np.r_[np.full(nq, 1e-10), np.full(B * d, best[1])] * dg
    c = np.linalg.solve(G[0] + G[1] + np.diag(reg), r[0] + r[1])
    ratio = best[0] / max(yy[1], 1e-300)
    print(f"[additive residual] joint quad + B {B} x d {d} RBFs: ridge {best[1]:g}, held-out loss / quad-only {ratio:.3f}", flush=True)
    return dict(A=jnp.asarray(A), C=jnp.asarray(C), S=jnp.asarray(S), c=jnp.asarray(c[nq:].reshape(B, d))), \
        jnp.asarray(np.asarray(beta) + c[:nq]), float(ratio)


def fit_mlp(spec, X, Y, D_x=None, D_w=None, D_g=None, warm=None, keep=None,
            monitor_every=0, monitor_fn=None):
    """Adam on a weighted value MSE plus, optionally, a directional-derivative
    MSE.  Derivative rows enter through a jvp -- exact, no finite differencing
    inside the fit (the FD is in the DATA, not in the model)."""
    import optax, time
    _t0 = time.time()

    mu, sig, y_mean, y_scale, sw = _prep(X, Y, spec.trim_q, spec.whiten_trimmed)
    # keep: optional 0/1 per row (sec. 102h bubble rows).  Kept rows enter the
    # LOSS (and the quadratic mean) even when trim_q would drop them for low
    # log p; the whitening statistics above still come from the ordinary trim,
    # so the bulk's input/output scaling is unchanged.  None = old behaviour.
    if keep is not None:
        sw = jnp.maximum(sw, jnp.asarray(keep, sw.dtype))
    Z = (X - mu) / sig
    yc = (Y - y_mean) / y_scale
    d = X.shape[1]
    act = _ACT[spec.mlp_act]

    # A bare MLP has no inductive bias toward quadratics, so on a Gaussian it
    # is strictly WORSE than the polynomial basis, which is exact there
    # (measured offline: eps_g 0.21 vs 0.00).  Fitting the quadratic in closed
    # form first and letting the net model only the residual keeps the exact
    # Gaussian behaviour and gives the net a far smaller, better-scaled target
    # on a curved one.  This is the same device the GP path uses for its mean
    # function, and it costs nothing -- the quadratic solve is already there.
    beta = iu = None
    have_d = D_x is not None and D_x.shape[0] > 0
    qfd = float(getattr(spec, "quad_fd", 0.0))
    if spec.mlp_quad_mean and qfd > 0 and have_d and not getattr(spec, "mlp_quad_diag", False):
        # sec. 119: the paid FD rows also determine the quadratic (each is one linear equation in beta);
        # FD rows beyond the 98% radius of the kept value rows are left out of the quadratic
        Zd_, Vz_ = (D_x - mu) / sig, D_w / sig
        thr = jnp.nanquantile(jnp.where(sw > 0, jnp.sum(Z ** 2, 1), jnp.nan), .98)
        swd = (jnp.sum(Zd_ ** 2, 1) <= thr).astype(Z.dtype)
        p_ = 1 + d + d * (d + 1) // 2
        n_chunks = -(-Z.shape[0] // (_QFD_CHUNK // 2)) + -(-Zd_.shape[0] // (_QFD_CHUNK // 2))   # upper bound (chunks >= C/2)
        if ((Z.shape[0] + Zd_.shape[0]) * p_ > _QFD_DENSE_MAX and os.environ.get("GFL_QCACHE", "1") == "1"
                and n_chunks * p_ * p_ * 8 / 1e9 <= _QCACHE_MAX_GB):        # cache must hold every chunk (d=90: 1.8 GB; d=186: no)
            beta, iu, m_hat = _quad_fd_fit_cached(X, Y, sw, D_x, D_w, D_g, swd, qfd, mu, sig, y_mean, y_scale, d)
        else:
            beta, iu, m_hat = _quad_fd_fit_jit(Z, yc, sw, Zd_, Vz_, D_g / y_scale, swd, qfd, d)
        yc = yc - m_hat
    elif spec.mlp_quad_mean:
        beta, iu, m_hat = _quad_mean_fit_jit(Z, yc, sw, spec.lam_poly, d,
                                             spec.quad_ridge,
                                             diag=getattr(spec, "mlp_quad_diag", False))
        yc = yc - m_hat

    if beta is not None:                          # wall breakdown for the caller's refit log line (FIT_T["quad"])
        jax.block_until_ready(beta); FIT_T["quad"] = time.time() - _t0
    if have_d:
        Zd = (D_x - mu) / sig
        Vz = D_w / sig
        gd = D_g / y_scale
        if beta is not None:
            mfn = lambda z: jnp.dot(jnp.concatenate(
                [jnp.ones((1,)), z, jnp.outer(z, z)[iu]]), beta)
            gd = gd - jax.vmap(lambda z, v: jax.jvp(mfn, (z,), (v,))[1])(Zd, Vz)
    else:                       # fixed shapes keep the jitted loop from recompiling
        Zd = jnp.zeros((1, d)); Vz = jnp.zeros((1, d)); gd = jnp.zeros((1,))

    w_der = spec.w_deriv if have_d else 0.0

    def loss(params):
        pred = jax.vmap(lambda z: _mlp_apply(params, z, act))(Z)
        lv = jnp.sum(sw * (pred - yc) ** 2) / (jnp.sum(sw) + 1e-30)
        if w_der == 0.0:
            return lv
        dpred = jax.vmap(lambda z, v: jax.jvp(
            lambda zz: _mlp_apply(params, zz, act), (z,), (v,))[1])(Zd, Vz)
        return lv + w_der * jnp.mean((dpred - gd) ** 2)

    key = jax.random.PRNGKey(4100 + spec.seed)
    if getattr(spec, "net_off", 0) == 2 and beta is not None and have_d:
        # 2026-10-24: quadratic + additive (first-order ANOVA) residual along the quadratic's principal axes, closed form
        thr2 = jnp.nanquantile(jnp.where(sw > 0, jnp.sum(Z ** 2, 1), jnp.nan), .98); swd2 = (jnp.sum(Zd ** 2, 1) <= thr2).astype(Z.dtype)
        add, beta_j, _ratio = _additive_fit(Z, yc, sw, Zd, Vz, gd, swd2, max(qfd, 1.0), beta, iu, sig, seed=spec.seed)
        if _ratio < 1.0: beta = beta_j                                            # held-out gain: quad + additive
        else: add = None; print("[additive residual] no held-out gain -> quadratic only", flush=True)
        return MLPSurrogate(None, spec.mlp_act, mu, sig, float(y_scale), beta, iu, add=add), \
            int(jnp.sum(sw)), D_x.shape[0]
    if getattr(spec, "net_off", 0):
        # sec. 120: quadratic-only surrogate (the residual net is variance-limited at d >= 75): zero net, no training
        # (params=None, not a zeroed net: jit(grad) of the zero net returned NaN in run_real)
        return MLPSurrogate(None, spec.mlp_act, mu, sig, float(y_scale), beta, iu), \
            int(jnp.sum(sw)), (D_x.shape[0] if have_d else 0)
    K_ens = int(getattr(spec, "mlp_ens", 1))
    if K_ens > 1:
        # sec. 115: the surrogate is variance-limited (train error << held-out), so average K independently
        # initialised nets (same rows, own minibatch streams).  Only the minibatch Adam path supports it.
        assert int(getattr(spec, "mlp_batch", 0)) and not monitor_every and getattr(spec, "mlp_opt", "adamw") != "lbfgs"
        warm_ok = warm is not None and spec.mlp_warm_start and getattr(warm, "ens", 1) == K_ens
        nets = []
        for e in range(K_ens):
            spec_e = spec.__class__(**{**spec.__dict__, "mlp_ens": 1, "seed": spec.seed + 1000 * e})
            w_e = MLPSurrogate(warm.params[e], spec.mlp_act, warm.mu, warm.sig, warm.y_scale, warm.beta, warm.iu) \
                if warm_ok else None
            s_e, n_v, n_d = fit_mlp(spec_e, X, Y, D_x, D_w, D_g, warm=w_e, keep=keep)
            nets.append(s_e.params)
        return MLPSurrogate(nets, s_e.act_name, s_e.mu, s_e.sig, s_e.y_scale, s_e.beta, s_e.iu, ens=K_ens), n_v, n_d
    params = warm.params if (warm is not None and spec.mlp_warm_start) else \
        _mlp_init(key, d, spec.mlp_width, spec.mlp_depth)

    steps = spec.mlp_steps_warm if (warm is not None and spec.mlp_warm_start) \
        else spec.mlp_steps
    sched = optax.cosine_decay_schedule(spec.mlp_lr, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(10.0),
                      optax.adamw(sched, weight_decay=spec.mlp_wd))
    st = opt.init(params)

    if getattr(spec, "mlp_opt", "adamw") == "lbfgs":
        # The full-batch objective is deterministic and smooth, which is the
        # regime quasi-Newton is built for -- Adam's per-coordinate variance
        # adaptation exists to fight minibatch noise that is not present here.
        # L-BFGS does a line search, so each "step" costs several function
        # evaluations; use far fewer steps than with Adam.
        lb = optax.lbfgs(memory_size=int(getattr(spec, "mlp_lbfgs_memory", 10)))
        vg = optax.value_and_grad_from_state(loss)
        s0 = lb.init(params)

        def lb_body(carry, _):
            p, s = carry
            v, g = vg(p, state=s)
            upd, s = lb.update(g, s, p, value=v, grad=g, value_fn=loss)
            return (optax.apply_updates(p, upd), s), v

        (params, _), _ = jax.lax.scan(lb_body, (params, s0), None, length=steps)
        return MLPSurrogate(params, spec.mlp_act, mu, sig, float(y_scale),
                            beta, iu), int(jnp.sum(sw)), \
            (D_x.shape[0] if have_d else 0)

    nb = int(getattr(spec, "mlp_batch", 0))
    if nb and nb < Z.shape[0]:
        # Minibatch Adam.  Same objective in expectation, so this does not
        # change what is being fitted -- only how it is optimised.
        n = Z.shape[0]

        nd = Zd.shape[0]

        def loss_b(params, idx, idd):
            zb, yb, wb = Z[idx], yc[idx], sw[idx]
            pred = jax.vmap(lambda z: _mlp_apply(params, z, act))(zb)
            lv = jnp.sum(wb * (pred - yb) ** 2) / (jnp.sum(wb) + 1e-30)
            if w_der == 0.0:
                return lv
            # derivative rows were silently dropped on this minibatch path before (2026-10-06);
            # same objective as the full-batch loss: value MSE + w_deriv * derivative MSE
            dpred = jax.vmap(lambda z, v: jax.jvp(
                lambda zz: _mlp_apply(params, zz, act), (z,), (v,))[1])(Zd[idd], Vz[idd])
            return lv + w_der * jnp.mean((dpred - gd[idd]) ** 2)

        def scan_body(carry, _):
            p, s, k = carry
            k, kb, kd = jax.random.split(k, 3)
            idx = jax.random.randint(kb, (nb,), 0, n)
            idd = jax.random.randint(kd, (nb,), 0, nd)
            l, g = jax.value_and_grad(loss_b)(p, idx, idd)
            upd, s = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), s, k), l

        carry0 = (params, st, jax.random.PRNGKey(7 + spec.seed))
        if monitor_every and monitor_fn is not None:
            # sec. 103: ONE continuous optimisation (schedule, Adam state and
            # minibatch key carried across segments), inspected every
            # `monitor_every` steps.  monitor_fn(surrogate, step) -> True stops.
            seg = jax.jit(lambda c: jax.lax.scan(scan_body, c, None, length=monitor_every)[0])
            carry = carry0
            for i in range(max(1, steps // monitor_every)):
                carry = seg(carry)
                if monitor_fn(MLPSurrogate(carry[0], spec.mlp_act, mu, sig, float(y_scale), beta, iu),
                              (i + 1) * monitor_every):
                    break
            params = carry[0]
        else:
            mb, mdb = _bucket(n), _bucket(nd)
            params = _adam_minibatch(
                params, _pad_rows(Z, mb), _pad_rows(yc, mb), _pad_rows(sw, mb),
                _pad_rows(Zd, mdb), _pad_rows(Vz, mdb), _pad_rows(gd, mdb),
                jnp.asarray(n), jnp.asarray(nd), carry0[2],
                act_name=spec.mlp_act, steps=int(steps), nb=nb, w_der=float(w_der),
                lr=float(spec.mlp_lr), wd=float(spec.mlp_wd))
    else:
        @jax.jit
        def scan_body(carry, _):
            p, s = carry
            l, g = jax.value_and_grad(loss)(p)
            upd, s = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), s), l

        (params, _), _ = jax.lax.scan(scan_body, (params, st), None, length=steps)
    return MLPSurrogate(params, spec.mlp_act, mu, sig, float(y_scale), beta, iu), \
        int(jnp.sum(sw)), (D_x.shape[0] if have_d else 0)


# ==========================================================================
# 2. GP / kernel ridge  (RBF, optional derivative observations)
# ==========================================================================
# Closed-form RBF blocks.  With k(a,b) = exp(-|a-b|^2 / 2 l^2) and r = a - b:
#     d/db_v k          =  k (r.v) / l^2
#     d^2/da_u db_v k   =  k [ (u.v)/l^2 - (u.r)(r.v)/l^4 ]
# `ls` may be a scalar or a per-dimension (ARD) vector.  Writing the blocks in
# terms of the RESCALED coordinates a/ls makes both cases the same code: the
# formulas below are the isotropic ones applied to A/ls, B/ls, V/ls.
def _k_vv(A, B, ls):
    A, B = A / ls, B / ls
    r2 = jnp.sum(A ** 2, 1)[:, None] + jnp.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T
    return jnp.exp(-0.5 * jnp.clip(r2, 0.0))


def _k_vd(A, B, V, ls):
    """value(A) x directional-derivative(B along V)."""
    K = _k_vv(A, B, ls)
    As, Bs, Vs = A / ls, B / ls, V / ls
    rv = As @ Vs.T - jnp.sum(Bs * Vs, 1)[None, :]      # (a - b) . v, rescaled
    return K * rv


def _k_dd(A, U, B, V, ls):
    K = _k_vv(A, B, ls)
    As, Bs, Us, Vs = A / ls, B / ls, U / ls, V / ls
    uv = Us @ Vs.T
    ur = jnp.sum(As * Us, 1)[:, None] - Us @ Bs.T
    rv = As @ Vs.T - jnp.sum(Bs * Vs, 1)[None, :]
    return K * (uv - ur * rv)


@dataclass
class GPSurrogate:
    Zv: jnp.ndarray          # value inducing/training inputs (whitened)
    av: jnp.ndarray          # their dual weights
    Zd: jnp.ndarray          # derivative-observation inputs
    Vd: jnp.ndarray          # their whitened directions
    ad: jnp.ndarray
    ls: Any
    mu: jnp.ndarray
    sig: jnp.ndarray
    y_scale: float
    beta: Optional[jnp.ndarray] = None    # quadratic mean-function coefficients
    iu: Any = None

    def _mean(self, z):
        if self.beta is None:
            return 0.0
        feats = jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[self.iu]])
        return jnp.dot(feats, self.beta)

    def value(self, x):
        z = (x - self.mu) / self.sig
        ls = self.ls
        kv = jnp.exp(-0.5 * jnp.sum(((z - self.Zv) / ls) ** 2, 1))
        out = jnp.dot(kv, self.av)
        if self.Zd.shape[0] > 0:
            r = (z - self.Zd) / ls
            kd = jnp.exp(-0.5 * jnp.sum(r ** 2, 1)) * jnp.sum(r * (self.Vd / ls), 1)
            out = out + jnp.dot(kd, self.ad)
        return self.y_scale * (out + self._mean(z))


def fit_gp(spec, X, Y, D_x=None, D_w=None, D_g=None, warm=None):
    mu, sig, y_mean, y_scale, sw = _prep(X, Y, spec.trim_q, spec.whiten_trimmed)
    Z = (X - mu) / sig
    yc = (Y - y_mean) / y_scale
    d = X.shape[1]

    # keep only the trimmed region, then subsample to the GP budget
    keep = np.flatnonzero(np.asarray(sw) > 0)
    rng = np.random.default_rng(7700 + spec.seed + Y.shape[0])
    if keep.size > spec.gp_points:
        keep = rng.choice(keep, spec.gp_points, replace=False)
    Zs, ys = Z[keep], yc[keep]
    sws = jnp.ones(Zs.shape[0])

    beta = iu = None
    resid = ys
    if spec.gp_quad_mean:
        beta, iu, m_hat = _quad_mean_fit(Zs, ys, sws, spec.lam_poly, d,
                                         spec.quad_ridge)
        resid = ys - m_hat

    have_d = D_x is not None and D_x.shape[0] > 0
    if have_d:
        Zd = (D_x - mu) / sig
        Vd = D_w / sig
        gd = D_g / y_scale
        if beta is not None:
            # the mean function also carries a directional derivative; the GP
            # must fit only what the mean function does not already explain
            mfn = lambda z: jnp.dot(jnp.concatenate(
                [jnp.ones((1,)), z, jnp.outer(z, z)[iu]]), beta)
            gd = gd - jax.vmap(lambda z, v: jax.jvp(mfn, (z,), (v,))[1])(Zd, Vd)
    else:
        Zd = jnp.zeros((0, d)); Vd = jnp.zeros((0, d)); gd = jnp.zeros((0,))

    def solve(ls, nz):
        n, mder = Zs.shape[0], Zd.shape[0]
        K = jnp.zeros((n + mder, n + mder))
        K = K.at[:n, :n].set(_k_vv(Zs, Zs, ls) + nz * jnp.eye(n))
        if mder:
            Kvd = _k_vd(Zs, Zd, Vd, ls)
            # derivative rows are weighted by w_deriv: a smaller weight is a
            # larger effective observation noise on them
            nzd = nz / max(spec.w_deriv, 1e-8)
            K = K.at[:n, n:].set(Kvd)
            K = K.at[n:, :n].set(Kvd.T)
            K = K.at[n:, n:].set(_k_dd(Zd, Vd, Zd, Vd, ls) + nzd * jnp.eye(mder))
        rhs = jnp.concatenate([resid, gd])
        L = jnp.linalg.cholesky(K + 1e-10 * jnp.eye(n + mder))
        a = jax.scipy.linalg.cho_solve((L, True), rhs)
        # log marginal likelihood, for hyper-parameter selection
        lml = -0.5 * jnp.dot(rhs, a) - jnp.sum(jnp.log(jnp.diag(L)))
        return a, lml

    if spec.gp_ard and (warm is None or not spec.gp_reuse_hyper):
        # A single isotropic lengthscale is the obvious way a stationary RBF
        # can be unfair to a curved log density: along the banana's bending
        # coordinate the function varies on a completely different scale than
        # across it.  Learn a per-dimension lengthscale by maximising the log
        # marginal likelihood so the GP verdict is not an artefact of that.
        import optax
        nz = spec.gp_noise

        def nlml(log_ls):
            _, l = solve(jnp.exp(log_ls), nz)
            return -l

        x0 = jnp.log(jnp.full((d,), float(spec.gp_ls)))
        opt = optax.adam(spec.gp_ard_lr)
        st = opt.init(x0)

        @jax.jit
        def step(c, _):
            x, s_ = c
            g = jax.grad(nlml)(x)
            g = jnp.nan_to_num(g)
            u, s_ = opt.update(g, s_, x)
            return (optax.apply_updates(x, u), s_), 0.0

        (x0, _), _ = jax.lax.scan(step, (x0, st), None, length=spec.gp_ard_steps)
        ls = jnp.clip(jnp.exp(x0), 0.05, 50.0)
    elif spec.gp_tune and (warm is None or not spec.gp_reuse_hyper):
        cands = [(ls, nz) for ls in spec.gp_ls_grid for nz in spec.gp_noise_grid]
        best, ls, nz = -jnp.inf, spec.gp_ls, spec.gp_noise
        for c_ls, c_nz in cands:
            try:
                _, l = solve(c_ls, c_nz)
            except Exception:
                continue
            if jnp.isfinite(l) and l > best:
                best, ls, nz = l, c_ls, c_nz
    elif warm is not None and spec.gp_reuse_hyper:
        ls, nz = warm.ls, spec.gp_noise
    else:
        ls, nz = spec.gp_ls, spec.gp_noise
    ls = jnp.asarray(ls) * jnp.ones((d,)) if jnp.ndim(ls) == 0 else jnp.asarray(ls)

    a, _ = solve(ls, nz)
    n = Zs.shape[0]
    return GPSurrogate(Zs, a[:n], Zd, Vd, a[n:], ls, mu, sig,
                       float(y_scale), beta, iu), int(Zs.shape[0]), Zd.shape[0]


# ==========================================================================
# 3. residual surrogate:  model r(x), derive log p = -0.5 ||r||^2
# ==========================================================================
# For any least-squares / Gaussian-likelihood posterior the forward model
# produces a RESIDUAL VECTOR and the log density is derived from it.  Modelling
# r instead of log p halves the polynomial degree -- on the hybrid Rosenbrock
# r is quadratic while log p is quartic, so the same quadratic basis on the same
# 6000 points gives R^2 = 1.00000 for r against 0.564 for log p, and log p
# reconstructed from r_hat is likewise exact.
#
# It costs NO extra true calls: evaluating the forward model already produced r,
# and log p was computed from it.  Retaining the vector instead of collapsing it
# to a scalar is the same "use what you already paid for" move as harvesting the
# EKI trajectory.
#
# The force follows by autodiff through value(): grad log p_hat = -J_r^T r_hat,
# a Gauss-Newton form that carries the target's curvature structure for free.
# It stays a deterministic function of position, so the custom_vjp injection and
# the phase-2 Metropolis correction are unaffected.

@dataclass
class ResidualSurrogate:
    params: Any
    act: str
    mu: jnp.ndarray
    sig: jnp.ndarray
    beta: jnp.ndarray          # (n_par, m) quadratic mean, per residual component
    iu: Any
    r_mu: jnp.ndarray          # (m,) component centring
    r_sd: jnp.ndarray          # (m,) component scaling
    use_mlp: bool

    def rhat(self, x):
        z = (x - self.mu) / self.sig
        feat = jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[self.iu]])
        out = feat @ self.beta
        if self.use_mlp:
            out = out + _mlp_apply(self.params, z, _ACT[self.act])
        return out * self.r_sd + self.r_mu

    def value(self, x):
        return -0.5 * jnp.sum(jnp.square(self.rhat(x)))


def fit_residual(spec, X, Y, R, warm=None):
    """Least-squares fit of the residual vector, then log p = -0.5||r||^2."""
    import optax
    mu, sig, y_mean, y_scale, sw = _prep(X, Y, spec.trim_q, spec.whiten_trimmed)
    Z = (X - mu) / sig
    d = X.shape[1]
    m = R.shape[1]
    r_mu = jnp.average(R, axis=0, weights=sw)
    r_sd = jnp.sqrt(jnp.average((R - r_mu) ** 2, axis=0, weights=sw)) + 1e-12
    Rn = (R - r_mu) / r_sd

    iu = jnp.triu_indices(d)
    feat = jax.vmap(lambda z: jnp.concatenate(
        [jnp.ones((1,)), z, jnp.outer(z, z)[iu]]))(Z)             # (N, n_par)
    n_par = feat.shape[1]
    Fw = feat * sw[:, None]
    A = Fw.T @ feat / (jnp.sum(sw) + 1e-30)
    B = Fw.T @ Rn / (jnp.sum(sw) + 1e-30)
    # same scale-aware hinge ridge as the scalar quadratic mean
    n_eff = jnp.sum(sw)
    hinge = jnp.maximum(0.0, n_par / n_eff - 0.25)
    lam = (spec.lam_poly + spec.quad_ridge * hinge) * jnp.mean(jnp.diag(A))
    beta = jnp.linalg.solve(A + lam * jnp.eye(n_par), B)          # (n_par, m)

    resid = Rn - feat @ beta
    use_mlp = bool(spec.resid_mlp)
    params = None
    if use_mlp:
        key = jax.random.PRNGKey(4200 + spec.seed)
        params = (warm.params if (warm is not None and spec.mlp_warm_start
                                  and getattr(warm, "params", None) is not None)
                  else _mlp_init(key, d, spec.mlp_width, spec.mlp_depth, out=m))
        act = _ACT[spec.mlp_act]

        def loss(p):
            pred = jax.vmap(lambda z: _mlp_apply(p, z, act))(Z)
            return jnp.sum(sw[:, None] * (pred - resid) ** 2) / (jnp.sum(sw) + 1e-30)

        steps = (spec.mlp_steps_warm if (warm is not None and spec.mlp_warm_start)
                 else spec.mlp_steps)
        sched = optax.cosine_decay_schedule(spec.mlp_lr, steps, alpha=0.02)
        opt = optax.chain(optax.clip_by_global_norm(10.0),
                          optax.adamw(sched, weight_decay=spec.mlp_wd))
        st = opt.init(params)

        nb = int(getattr(spec, "mlp_batch", 0))
        if getattr(spec, "mlp_opt", "adamw") == "lbfgs":
            # deterministic full-batch objective -> quasi-Newton (sec. 81)
            lb = optax.lbfgs(memory_size=int(getattr(spec, "mlp_lbfgs_memory", 10)))
            vg = optax.value_and_grad_from_state(loss)
            s0 = lb.init(params)

            def lb_body(carry, _):
                p, o = carry
                v, gr = vg(p, state=o)
                upd, o = lb.update(gr, o, p, value=v, grad=gr, value_fn=loss)
                return (optax.apply_updates(p, upd), o), v

            (params, _), _ = jax.lax.scan(lb_body, (params, s0), None, length=steps)
        elif nb and nb < Z.shape[0]:
            n = Z.shape[0]

            def loss_b(p, idx):
                pred = jax.vmap(lambda z: _mlp_apply(p, z, act))(Z[idx])
                return (jnp.sum(sw[idx, None] * (pred - resid[idx]) ** 2)
                        / (jnp.sum(sw[idx]) + 1e-30))

            def body(carry, _):
                p, o, k = carry
                k, kb = jax.random.split(k)
                idx = jax.random.randint(kb, (nb,), 0, n)
                l, gr = jax.value_and_grad(loss_b)(p, idx)
                upd, o = opt.update(gr, o, p)
                return (optax.apply_updates(p, upd), o, k), l

            (params, _, _), _ = jax.lax.scan(
                body, (params, st, jax.random.PRNGKey(11 + spec.seed)),
                None, length=steps)
        else:
            @jax.jit
            def body(carry, _):
                p, o = carry
                l, gr = jax.value_and_grad(loss)(p)
                upd, o = opt.update(gr, o, p)
                return (optax.apply_updates(p, upd), o), l

            (params, _), _ = jax.lax.scan(body, (params, st), None, length=steps)

    return (ResidualSurrogate(params, spec.mlp_act, mu, sig, beta, iu,
                              r_mu, r_sd, use_mlp),
            int(jnp.sum(sw)), 0)
