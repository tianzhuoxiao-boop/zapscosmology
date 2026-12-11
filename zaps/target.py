"""Target = batched log posterior of a cobaya yaml + box + exact partials for the "fast" parameters.

Wraps zaps.cobaya_target.build (MPI pool under srun, serial otherwise).  Every true log p evaluation goes through
Target.logp / Target.fast_grad and is counted in Target.calls.

Slow parameters = the sampled parameters the Boltzmann code depends on (paid by finite differences).  Fast parameters = every
other sampled parameter (likelihood nuisances): `Target.fast_grad(X)` -> (log p, d log p / d x_fast) from ONE theory call per
row (JAX autodiff of the ported likelihoods at the row's cached spectra, FD at the cached theory for the rest).
`fast_idx: auto` reads the split from cobaya's dependency graph; an explicit list / "a-b,c" string overrides it; [] = no fast
parameters (plain finite differences on everything).
"""
import os, time
import numpy as np


def parse_idx(s, d):
    """'0-5,8' -> [0..5, 8]; list/array passes through; None/'' -> []."""
    if s is None or (isinstance(s, str) and not s.strip()):
        return np.zeros(0, int)
    if not isinstance(s, str):
        return np.asarray(s, int)
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    out = np.asarray(sorted(set(out)), int)
    assert out.size == 0 or (out.min() >= 0 and out.max() < d), f"index out of range in {s!r} (d={d})"
    return out


class Target:
    def __init__(self, yaml, fast_idx="auto", fd_h=0.01):
        from .cobaya_target import cache_files
        from .desilike_target import is_desilike
        self.yaml = os.path.abspath(yaml)
        if is_desilike(self.yaml):                 # a desilike target file instead of a cobaya yaml
            from .desilike_target import build
        else:
            from .cobaya_target import build
        self.T = build(self.yaml, verbose=False)
        T = self.T
        self.name = T.name
        self.d = int(T.d)
        self.lo = np.asarray(T.lo, float); self.hi = np.asarray(T.hi, float)
        self.names = list(T.pnames)
        self.calls = 0                     # true log p evaluations (the cost)
        self.rounds = 0                    # batched evaluations (one pool wave each: the wall-time cost on MPI)
        self.fast_evals = 0                # likelihood evaluations spent on fast partials (cached theory: not charged as calls)
        self.pool = None                   # concurrent evaluations (MPI workers); set by init.  None = every batch is one wave
        self.waves = 0                     # ceil(batch / pool) per batch: the wall-time unit on a pool (a batch > pool runs in several waves)
        self.batches = []                  # (rows, wall seconds) per charged batch: the measured wall-time cost
        self.pooled = True                 # host-evaluated (no jitted density)
        self._lp = lambda X: np.asarray(T.lp_np(X), float)
        if isinstance(fast_idx, str) and fast_idx == "auto":
            slow = parse_idx(open(cache_files(self.yaml)[1]).read().strip(), self.d)
            self.fast_idx = np.setdiff1d(np.arange(self.d), slow)
        else:
            self.fast_idx = parse_idx(fast_idx, self.d)
        self.slow_idx = np.setdiff1d(np.arange(self.d), self.fast_idx)
        self.fd_h = fd_h

    # ---------------- evaluation ----------------
    def inbox(self, X):
        X = np.asarray(X)
        return np.all((X >= self.lo) & (X <= self.hi), -1)

    def logp(self, X):
        """batched true log p, any (..., d); -inf outside the box or non-finite.  One call = one row (one pool wave per batch)."""
        X = np.asarray(X, float); sh = X.shape[:-1]; Xf = X.reshape(-1, self.d)
        out = np.full(len(Xf), -np.inf); ok = self.inbox(Xf) & np.all(np.isfinite(Xf), 1)
        if ok.any():
            t0 = time.time(); v = self._lp(Xf[ok]); out[ok] = np.where(np.isfinite(v), v, -np.inf); self.batches.append((int(ok.sum()), time.time() - t0))
        self.calls += int(len(Xf)); self.rounds += 1; self._wave(len(Xf))
        return out.reshape(sh)

    def _wave(self, n):
        self.waves += max(1, -(-int(n) // int(self.pool))) if self.pool else 1

    def fast_grad(self, X, h=None):
        """(log p, G) with G[:, j] = d log p / d x_{fast_idx[j]} at each row, from ONE true evaluation per row.
        Autodiff of the JAX likelihoods at the row's cached theory (lp_nuisgrad).  h = per-fast-axis FD step (used only by the
        FD fallbacks inside lp_nuisgrad)."""
        X = np.asarray(X, float); fi = self.fast_idx
        if fi.size == 0:
            return self.logp(X), np.zeros((len(X), 0))
        h = np.full(fi.size, 1e-4) if h is None else np.broadcast_to(np.asarray(h, float), (fi.size,))
        t0 = time.time(); lp, G, nev = self.T.lp_nuisgrad(X, fi.tolist(), h.tolist()); self.batches.append((len(X), time.time() - t0))
        self.calls += len(X); self.rounds += 1; self._wave(len(X)); self.fast_evals += int(nev)
        lp = np.asarray(lp, float); G = np.asarray(G, float)
        bad = ~self.inbox(X); lp[bad] = -np.inf; G[bad] = np.nan
        return np.where(np.isfinite(lp), lp, -np.inf), G
