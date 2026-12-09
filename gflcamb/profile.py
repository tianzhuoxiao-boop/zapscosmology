"""Nuisance profile (2026-12-06): the init optimiser sees only the SLOW (CAMB) parameters.

P(s) = max over fast v of log p(s, v).  Each evaluation is ONE CAMB call on a worker followed by an inner maximisation over the
fast parameters at that worker's cached spectra (exact JAX partials, exact box bounds, deterministic: cobaya_target.eval_profile).
The outer problem has |S| dimensions instead of d: finite differences and CAMB noise touch |S| directions only, and nuisances at
their prior walls are handled by the inner solver, not by the trust-region model.

ProfiledTarget presents P as a Target (d = |S|, no fast parameters) so the unchanged init_tr machinery runs on it; init "trp"
then hands the full optimum (s*, v*(s*)) to init_tr on the full target for the Laplace step.
Inner starts: a local linear predictor of v*(s) from the cached solves (dv*/ds = -A_FF^-1 A_FS), else the nearest cached solve.
"""
import time
import numpy as np


class _View:
    """the slow columns of the base bench target's draws (init_tr only needs prior_draws / ref_loc)."""
    def __init__(self, T, S):
        self._T, self._S = T, S
        if hasattr(T, "ref_loc"): self.ref_loc = np.asarray(T.ref_loc)[S]
        if hasattr(T, "prior_draws"): self.prior_draws = lambda k, seed: np.asarray(T.prior_draws(k, seed))[:, S]


class ProfiledTarget:
    def __init__(self, base, v0, sc_fast, sc_slow, gtol=1e-3, maxit=300, say=print):
        self.base, self.say = base, say; S, F = base.slow_idx, base.fast_idx; self.S, self.F = S, F
        self.d = len(S); self.lo, self.hi = base.lo[S], base.hi[S]; self.names = [base.names[i] for i in S]
        self.fast_idx = np.zeros(0, int); self.slow_idx = np.arange(self.d); self.pooled = base.pooled; self.name = base.name + ":profile"
        self.sc, self.ss, self.gtol, self.maxit = np.asarray(sc_fast, float), np.asarray(sc_slow, float), gtol, maxit
        self.T = _View(base.T, S)
        self.cs, self.cv, self.cf = [], [], []            # cached solves: slow point, fast optimum, profile value
        self.v0 = np.asarray(v0, float); self.inner = []  # (rows, mean cached evals, max, not converged, mean inner gain) per batch

    calls = property(lambda self: self.base.calls); rounds = property(lambda self: self.base.rounds)
    waves = property(lambda self: self.base.waves); batches = property(lambda self: self.base.batches)
    pool = property(lambda self: self.base.pool, lambda self, v: setattr(self.base, "pool", v))

    def inbox(self, X):
        X = np.asarray(X); return np.all((X >= self.lo) & (X <= self.hi), -1)

    def _start(self, Xs):
        """inner start per row: local linear fit of the cached optima on the nearest cached slow points; nearest solve if few."""
        if not self.cs:
            return np.tile(self.v0, (len(Xs), 1))
        C = np.asarray(self.cs) / self.ss; V = np.asarray(self.cv); out = np.empty((len(Xs), len(self.F))); k = 4 * (self.d + 1)
        lo, hi = self.base.lo[self.F], self.base.hi[self.F]
        for i, s in enumerate(Xs / self.ss):
            dist = np.sum((C - s) ** 2, 1); o = np.argsort(dist)[:k]
            if len(o) < 2 * (self.d + 1):
                out[i] = V[o[0]]; continue
            A = np.concatenate([np.ones((len(o), 1)), C[o] - s], 1)          # v ~ a + B (c - s): the intercept is the prediction at s
            w = 1.0 / (dist[o] + 1e-12 + np.median(dist[o])); Aw = A * w[:, None]
            coef = np.linalg.solve(Aw.T @ A + 1e-8 * np.eye(A.shape[1]), Aw.T @ V[o]); out[i] = coef[0]
        return np.clip(out, lo, hi)

    def full(self, xs):
        """(s, v*(s)) for a slow point that was evaluated (exact cache hit), else the predicted fast part."""
        x = np.empty(self.base.d); x[self.S] = xs
        if self.cs:
            C = np.asarray(self.cs); j = int(np.argmin(np.sum(((C - xs) / self.ss) ** 2, 1)))
            x[self.F] = self.cv[j] if np.array_equal(C[j], xs) else self._start(np.asarray(xs)[None])[0]
        else:
            x[self.F] = self.v0
        return x

    def logp(self, X):
        X = np.asarray(X, float); sh = X.shape[:-1]; Xs = X.reshape(-1, self.d); b = self.base
        out = np.full(len(Xs), -np.inf); ok = self.inbox(Xs) & np.all(np.isfinite(Xs), 1)
        if ok.any():
            Xf = np.empty((int(ok.sum()), b.d)); Xf[:, self.S] = Xs[ok]; Xf[:, self.F] = self._start(Xs[ok])
            t0 = time.time(); res = b.T.lp_profile(Xf, self.F.tolist(), self.sc.tolist(), (0.01 * self.sc).tolist(), self.gtol, self.maxit)
            b.batches.append((len(Xf), time.time() - t0))
            v = np.array([r[0] for r in res], float); out[ok] = np.where(np.isfinite(v), v, -np.inf)
            ne = np.array([r[2] for r in res]); b.fast_evals += int(ne.sum()); nc = int(sum(not r[4] for r in res if np.isfinite(r[0])))
            gain = np.array([r[0] - r[3] for r in res if np.isfinite(r[0])])
            self.inner.append((len(Xf), float(ne.mean()), int(ne.max()), nc, float(gain.mean()) if len(gain) else np.nan, time.time() - t0))
            self.say(f"      profile wave: {len(Xf)} rows, inner evals mean {ne.mean():.0f} max {ne.max()}, not converged {nc}, "
                     f"mean inner gain {self.inner[-1][4]:.3g} nats, {time.time() - t0:.1f}s")
            for xs_, r in zip(Xs[ok], res):
                if np.isfinite(r[0]): self.cs.append(xs_.copy()); self.cv.append(np.asarray(r[1], float)); self.cf.append(float(r[0]))
        b.calls += len(Xs); b.rounds += 1; b._wave(len(Xs))
        return out.reshape(sh)
