"""2026-10-28 (sec. 159): noise-aware trust-region optimisers for the init hand-off, one shared toolkit, three curvature sources.
    newton   full FD Hessian (+ gradient, same batch) every iteration
    bfgs     A0 = q0 precision; per iteration ONE batch = trial value + its central-FD gradient (2 d + 1 calls); BFGS update
    nbfgs    one full FD Hessian at the start, then as bfgs
Shared (no method-specific rules):
  * coordinates z = (x - x0) / s, s = q0 widths; A = model of -Hessian of log p in z units
  * per-axis noise eps_i (11 points on +-.02 s_i, cubic residual sd); FD steps = the optimal-step rules h_g = (3 eps_i)^1/3,
    h_H = (48 eps_i)^1/4 (z units, unit higher derivatives), capped at .5
  * Hessian noise bound lam = Frobenius norm of the propagated FD-noise matrix (>= its spectral norm: Weyl); eigenvalues |w| < lam unresolved
  * trust-region step from the eigen-decomposition (resolved eigenvalues kept, unresolved set to lam), Levenberg shift onto the radius,
    projection onto the box; noise-tolerant ratio rho = (df + r) / (pred + r), r = 2 sqrt 2 eps_f (Berahas, Sun, Wang 2019); accept rho >= .1,
    radius /4 if rho < .25, x2 if rho > .75 on the boundary
  * stop: Newton decrement 1/2 g' A^-1 g < DEC (default .5 nat: an init needs the typical set, ~d/2 nats below the MAP, not the MAP),
    or radius < 1e-3 (stagnation), or the call budget
  * hand-off (identical for all methods): fresh full FD Hessian at the best point -> Laplace q (unresolved directions: max(1/lam, q0 var))
  * quality on a target without truth: importance-sampling ELBO = E_q[log p - log q] and IS-ESS/N from n_is draws of q (in-box fraction too)
"""
import os, time, json
import numpy as np


class Evaluator:
    """batched log p with call / round accounting (round = one batched evaluation; its wall is what the pool pays)."""
    def __init__(self, lp_batch, lo, hi):
        self.lp, self.lo, self.hi = lp_batch, np.asarray(lo, float), np.asarray(hi, float)
        self.calls = 0; self.rounds = 0; self.t = 0.0; self.big = (0, 1.0)     # (calls, wall) of the largest batch so far
    def __call__(self, X):
        X = np.atleast_2d(X); t = time.time()
        inb = np.all((X >= self.lo) & (X <= self.hi), 1); y = np.full(len(X), -np.inf)
        if inb.any(): y[inb] = np.asarray(self.lp(X[inb]), float)
        self.calls += int(inb.sum()); self.rounds += 1; self.t += time.time() - t
        if inb.sum() > self.big[0]: self.big = (int(inb.sum()), time.time() - t)
        return np.where(np.isfinite(y), y, -np.inf)


def open_box(lo, hi, rel=1e-9):
    """2026-10-29 (sec. 160): the box the optimiser may touch -- every finite bound moved inside by rel x its range.  A prior edge
    need not be a valid point of the THEORY: CAMB fails at exactly mnu = 0 (all likelihoods -inf) while mnu = 1e-12 is fine, so
    clipping a step onto the [0, 5] edge returned -inf and froze the full-CMB trust region (job 60503016)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); r = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
    return np.where(np.isfinite(lo), lo + rel * r, lo), np.where(np.isfinite(hi), hi - rel * r, hi)


def axis_noise(ev, x0, s, lo, hi, n=11, span=0.02):
    """eps_i per axis: n points on +-span s_i (inside the box), residual sd about a cubic."""
    d = len(x0); t = np.linspace(-span, span, n); P = []; lo, hi = open_box(lo, hi)
    for i in range(d):
        c = min(max(x0[i], lo[i] + span * s[i]), hi[i] - span * s[i]) if hi[i] - lo[i] > 2 * span * s[i] else x0[i]   # line shifted inside the
        a = np.clip(c + t * s[i], lo[i], hi[i]); X = np.repeat(x0[None], n, 0); X[:, i] = a; P.append(X)             # box (a clipped line has a kink)
    Y = ev(np.concatenate(P)).reshape(d, n); eps = np.zeros(d)
    for i in range(d):
        a = np.unique(P[i][:, i]); ok = np.isfinite(Y[i])
        if ok.sum() >= 6 and len(a) >= 6:
            ti = (P[i][ok, i] - P[i][n // 2, i]) / s[i]; r = Y[i][ok] - np.polyval(np.polyfit(ti, Y[i][ok], 3), ti)
            eps[i] = np.sqrt(np.sum(r ** 2) / (ok.sum() - 4))
    return eps


class Problem:
    def __init__(self, ev, x0, Sq0, lo, hi, eps, fscale):
        self.ev, self.x0 = ev, np.asarray(x0, float); self.s = np.sqrt(np.diag(Sq0)); self.d = len(x0)
        self.on_grad = None     # 2026-10-29 (sec. 161): callback(x, grad_x log p, h_x, log p at x or nan) for every central FD gradient (trajectory + stencil centres)
        self.lo_o, self.hi_o = open_box(lo, hi)                                        # sec. 160: steps never land ON a prior edge
        self.zlo, self.zhi = (self.lo_o - self.x0) / self.s, (self.hi_o - self.x0) / self.s
        self.Sz0 = Sq0 / np.outer(self.s, self.s)                                      # q0 covariance in z units
        rnd = 1e-15 * max(1.0, abs(fscale)); self.eps = np.maximum(eps, rnd)
        self.hg = np.clip((3 * self.eps) ** (1 / 3), 1e-6, 0.5); self.hH = np.clip((48 * self.eps) ** 0.25, 1e-4, 0.5)
        # FD-noise sd of each Hessian entry (z units).  An axis whose solo moves are noise-free (eps_i at round-off) adds no noise to a mixed
        # entry: its four stencil points pair up at equal values of the noisy coordinates, whose noise cancels (CAMB: same cosmology ->
        # same C_ell -> same error).  So the noise matrix lives on the NOISY x NOISY block; its Frobenius norm bounds its spectral norm.
        e, h = self.eps, self.hH; noisy = e > 1e3 * rnd
        off = np.outer(e, e) ** 0.5 / (2 * np.outer(h, h)); np.fill_diagonal(off, np.sqrt(6) * e / h ** 2)
        off = np.where(np.outer(noisy, noisy), off, 0.0)
        self.lam = float(np.sqrt(np.sum(off ** 2))) if noisy.any() else 1e-12; self.n_noisy = int(noisy.sum())
        self.eps_f = float(e.max()); self.r = 2 * np.sqrt(2) * self.eps_f
    def x(self, z): return np.clip(self.x0 + self.s * z, self.lo_o, self.hi_o)   # 2026-10-28: z on a bound -> x can miss it by an ulp (-> -inf)
    def fz(self, Z): return self.ev(self.x(np.atleast_2d(Z)))
    def _centre(self, z, h):                                                            # stencil centre inside the box
        return np.clip(z, self.zlo + 1.001 * h, self.zhi - 1.001 * h)
    def grad_batch(self, z, extra=None):
        """central-FD gradient at z (2 d points) -- optionally batched with extra points (returns their values)."""
        h = self.hg; zc = self._centre(z, h); E = np.diag(h)
        P = np.concatenate([zc + E, zc - E] + ([np.atleast_2d(extra)] if extra is not None else []))
        Y = self.fz(P); g = (Y[:self.d] - Y[self.d:2 * self.d]) / (2 * h)
        if self.on_grad is not None and np.all(np.isfinite(g)):                         # x-space FD gradient + log p at its centre if paid
            fc = (float(Y[2 * self.d]) + float(g @ (zc - np.atleast_2d(extra)[0]))) if extra is not None else np.nan   # trial value moved to
            # the stencil centre to first order (the centre is shifted <= ~h inside a wall the trial point sits on)
            self.on_grad(self.x(zc), g / self.s, self.s * h, fc)
        return g, zc, (Y[2 * self.d:] if extra is not None else None)
    def hessian(self, z, f):
        """full FD Hessian (4-point stencil) + gradient, ONE batch of 2 d^2 + 1 points; A = -Hessian (z units)."""
        d, h = self.d, self.hH; zc = self._centre(z, h); E = np.diag(h); ii, jj = np.triu_indices(d, 1)
        P = np.concatenate([zc[None], zc + E, zc - E] + [zc + E[ii] * a + E[jj] * b for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
        Y = self.fz(P); fc, yp, ym = Y[0], Y[1:d + 1], Y[d + 1:2 * d + 1]
        A = np.diag(-(yp + ym - 2 * fc) / h ** 2); c4 = Y[2 * d + 1:].reshape(4, -1)
        A[ii, jj] = A[jj, ii] = -(c4[0] - c4[1] - c4[2] + c4[3]) / (4 * h[ii] * h[jj])
        if self.on_grad is not None and np.all(np.isfinite(yp - ym)): self.on_grad(self.x(zc), (yp - ym) / (2 * h) / self.s, self.s * h, float(fc))
        g = (yp - ym) / (2 * h) - A @ (z - zc)                                       # grad log p at z from the one at the centre
        ok = np.all(np.isfinite(Y))
        return (g, 0.5 * (A + A.T)) if ok else (None, None)
    def eig_floor(self, A):
        w, V = np.linalg.eigh(0.5 * (A + A.T)); unres = np.abs(w) < self.lam
        return np.where(unres, self.lam, w), V, unres


BOUND_ACTIVE = os.environ.get("TR_BOUND_ACTIVE", "1") == "1"     # 2026-10-29 sec. 160; 0 = the pre-fix behaviour


def tr_step(g, A, Delta, prob, free=None):
    """maximise m(u) = g'u - 1/2 u'Au in ||u|| <= Delta (eigen + Levenberg shift), unresolved eigenvalues at lam.
    2026-10-29 (sec. 160): free = the variables NOT held at a bound by an outward gradient (active set); the subproblem, its
    boundary flag and the Newton decrement live on them only.  Returns (u, dec, on_boundary): on_boundary = the trust constraint
    bound the subproblem (the radius-growth test; the box clip after it can only shorten u)."""
    F = np.ones(len(g), bool) if free is None else free; u = np.zeros(len(g))
    if not F.any(): return u, 0.0, False
    w, V, _ = prob.eig_floor(A[np.ix_(F, F)]); b = V.T @ g[F]
    mu0 = max(0.0, -w.min()) * (1 + 1e-9) + (1e-12 if w.min() <= 0 else 0.0)
    step = lambda mu: V @ (b / (w + mu))
    uF = step(mu0); onb = False
    if np.linalg.norm(uF) > Delta:
        lo_, hi_ = mu0, mu0 + np.linalg.norm(b) / Delta + abs(w).max()
        for _ in range(100):
            mid = 0.5 * (lo_ + hi_); (lo_, hi_) = (mid, hi_) if np.linalg.norm(step(mid)) > Delta else (lo_, mid)
        uF = step(hi_); onb = True
    u[F] = uF
    dec = 0.5 * float(np.sum(b ** 2 / w)) if w.min() > 0 else np.inf
    return u, dec, onb


def active_free(prob, z, g):
    """variables free to move: not on a bound with the gradient pushing out of the box (KKT-active ones are fixed)."""
    tol = 1e-9 * np.maximum(1.0, np.abs(prob.zhi - prob.zlo))
    at_lo = (z - prob.zlo <= tol) & (g < 0); at_hi = (prob.zhi - z <= tol) & (g > 0)
    return ~(at_lo | at_hi)


def optimise(prob, z0, method, max_calls=400_000, dec_tol=0.5, verbose=True, log=print, deadline=None, on_accept=None):
    """deadline (2026-10-28, wall-time bookkeeping only): an absolute time by which the hand-off's fresh full Hessian must START --
    stop before an iteration that would cross it (its length = the last iteration's)."""
    t0, c0, r0 = time.time(), prob.ev.calls, prob.ev.rounds
    z = np.clip(np.asarray(z0, float), prob.zlo, prob.zhi); f = prob.fz(z[None])[0]; hist = []
    if not np.isfinite(f):
        return dict(z=z, f=float(f), status="start_nonfinite", iters=0, n_full=0, calls=prob.ev.calls - c0, rounds=prob.ev.rounds - r0,
                    wall=time.time() - t0, hist=hist)
    if method in ("newton", "nbfgs"):
        g, A = prob.hessian(z, f); n_full = 1
    else:
        g, _, _ = prob.grad_batch(z); A = np.linalg.inv(prob.Sz0); n_full = 0
    Delta = float(np.sqrt(prob.d)); status = "budget"; it = 0; t_it = time.time(); dt_it = 0.0
    while prob.ev.calls - c0 < max_calls:
        dl = deadline() if callable(deadline) else deadline                            # callable: re-estimated each iteration
        if dl is not None and time.time() + dt_it > dl: status = "deadline"; break
        it += 1; t_it = time.time()
        free = active_free(prob, z, g) if BOUND_ACTIVE else None
        u, dec, onb = tr_step(g, A, Delta, prob, free)
        if dec < dec_tol: status = "dec"; break
        zt = np.clip(z + u, prob.zlo, prob.zhi); u = zt - z
        w, V, _ = prob.eig_floor(A); pred = float(g @ u - 0.5 * u @ (V * w) @ V.T @ u)
        if method == "newton":
            ft = prob.fz(zt[None])[0]
        else:                                                                           # trial value + its gradient: one batch
            gt, _, ftv = prob.grad_batch(zt, extra=zt[None]); ft = ftv[0]
        rho = ((ft - f) + prob.r) / (pred + prob.r) if (np.isfinite(ft) and pred > 0) else -1.0
        if method != "newton" and np.isfinite(ft) and np.all(np.isfinite(gt)):        # BFGS on the measured pair (accepted or not)
            s_, y_ = zt - z, -(gt - g); sy = float(s_ @ y_)
            if sy > 1e-8 * np.linalg.norm(s_) * np.linalg.norm(y_):
                As = A @ s_; A = A - np.outer(As, As) / float(s_ @ As) + np.outer(y_, y_) / sy
        nu = float(np.linalg.norm(u))
        if rho >= 0.1:
            z, f = zt, ft
            if on_accept is not None: on_accept(z, f)                                     # checkpoint only
            if method == "newton":
                g, A = prob.hessian(z, f); n_full += 1
                if g is None: status = "stencil"; break
            else:
                g = gt
        if rho < 0.25: Delta = 0.25 * nu
        elif rho > 0.75 and (onb if BOUND_ACTIVE else nu >= 0.99 * Delta): Delta = 2 * Delta   # the clip shortens |u|, not the model's reach
        hist.append((it, float(f), float(rho), nu, float(Delta), float(dec), prob.ev.calls - c0, prob.ev.rounds - r0, time.time() - t0, pred))
        dt_it = time.time() - t_it
        if verbose: log(f"  [{method}] it {it}: log p {f:.4f} rho {rho:.3f} pred {pred:.4g} |u| {nu:.3g} Delta {Delta:.3g} dec {dec:.3g} calls {prob.ev.calls - c0} rounds {prob.ev.rounds - r0} t {time.time() - t0:.0f}s")
        if Delta < 1e-3: status = "stagnation"; break
    return dict(z=z, f=float(f), status=status, iters=it, n_full=n_full, calls=prob.ev.calls - c0, rounds=prob.ev.rounds - r0,
                wall=time.time() - t0, hist=hist)


def laplace_handoff(prob, z, f):
    """fresh full FD Hessian at z -> q = N(x, cov); unresolved eigen-directions: variance max(1/lam, q0 variance along them)."""
    c0, r0, t0 = prob.ev.calls, prob.ev.rounds, time.time()
    g, A = prob.hessian(z, f)
    w, V, unres = prob.eig_floor(A); w_raw = w.copy(); w = np.abs(w)
    var = 1.0 / w; var = np.where(unres, np.maximum(var, np.einsum("ij,ik,kj->j", V, prob.Sz0, V)), var)
    Cz = (V * var) @ V.T; C = Cz * np.outer(prob.s, prob.s); x = prob.x(z); sd = np.sqrt(np.diag(C))
    lo, hi = prob.ev.lo, prob.ev.hi; fin = np.isfinite(lo) & np.isfinite(hi) & (hi - lo > 2 * sd)
    mean = np.where(fin, np.clip(x, lo + sd, hi - sd), x)                              # q centre >= 1 sd inside a wall the MAP sits on
    return dict(mean=mean, cov=0.5 * (C + C.T), n_unres=int(unres.sum()), lam=prob.lam, n_moved=int(np.sum(mean != x)),
                calls=prob.ev.calls - c0, rounds=prob.ev.rounds - r0, wall=time.time() - t0,
                eig=w_raw, grad_eig=V.T @ g)                                  # diagnostics: floored eigenvalues, gradient in their basis


def is_quality(ev, mean, cov, n, seed=0):
    """importance-sampling ELBO = E_q[log p - log q] (+ log-normaliser constant, comparable across q) and IS-ESS / n."""
    rng = np.random.default_rng(seed); L = np.linalg.cholesky(cov); Z = rng.normal(size=(n, len(mean))); X = mean + Z @ L.T
    lq = -0.5 * np.sum(Z ** 2, 1) - np.sum(np.log(np.diag(L))) - 0.5 * len(mean) * np.log(2 * np.pi)
    lp = ev(X); fin = np.isfinite(lp); lw = np.where(fin, lp - lq, -np.inf)
    m = lw[fin].max() if fin.any() else 0.0; w = np.exp(lw - m)
    return dict(elbo_inbox=float(np.mean(lw[fin])) if fin.any() else -np.inf, frac_inbox=float(fin.mean()),
                is_ess_frac=float(w.sum() ** 2 / (n * np.sum(w ** 2))) if fin.any() else 0.0,
                log_evidence_is=float(m + np.log(np.mean(w))) if fin.any() else -np.inf)
