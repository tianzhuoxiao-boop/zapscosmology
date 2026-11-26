"""2026-10-30 (sec. 170) cold quadratic refit for production (run_real.py --cold-refit-every).

The sec. 166-169 recipe on ALL paid rows: full quadratic in a FIXED standardized frame (the frame of the frozen start surrogate), mean
value-row loss + wfd x mean directional-FD-row loss (wfd 1 = equal averaging, the validated weight), ridge 1e-6 x mean diag (as before),
FD rows gated at the q98 value radius of the exploration rows.  No value trim: the trim would discard exactly the low-log p rejected
endpoints this refit is meant to learn from (trim 0 vs .3 were equivalent on held-out chains, sec. 167: 1.75 vs 1.70).
The normal equations are accumulated as sums (exploration block cached once), so a refit costs only the new rows + one 4186^2 solve.
A full quadratic is frame-invariant up to the tiny ridge, so fixing the frame changes nothing but conditioning."""
import os, pickle, time
import numpy as np


def _feats(S, iu):
    return np.c_[np.ones(len(S)), S, S[:, iu[0]] * S[:, iu[1]]]


def _dfeats(S, W, iu):
    return np.c_[np.zeros(len(S)), W, W[:, iu[0]] * S[:, iu[1]] + S[:, iu[0]] * W[:, iu[1]]]


class ColdQuadRefitter:
    def __init__(self, frame_pkl, explore_npz, wfd=1.0, ridge=1e-6, cache=None, say=print):
        F = pickle.load(open(frame_pkl, "rb"))
        self.m, self.Li, self.mu, self.sig, self.ym, self.ys = (np.asarray(F[k], float) for k in ("m", "Li", "mu", "sig", "ym", "ys"))
        self.ym, self.ys = float(self.ym), float(self.ys)
        self.d = len(self.m); self.iu = np.triu_indices(self.d); self.p = 1 + self.d + len(self.iu[0])
        self.wfd, self.ridge, self.say = float(wfd), float(ridge), say
        self.n_new = 0
        cache = cache or os.path.splitext(explore_npz)[0] + "_sums.npz"
        if os.path.exists(cache):
            C = np.load(cache)
            self.SFF, self.SFy, self.nv, self.SDD, self.SDg, self.nd, self.r2max = (C[k] for k in ("SFF", "SFy", "nv", "SDD", "SDg", "nd", "r2max"))
            self.nv, self.nd, self.r2max = float(self.nv), float(self.nd), float(self.r2max)
            say(f"  REFITTER: exploration sums from cache {cache} ({self.nv:.0f} value rows, {self.nd:.0f} FD rows)")
        else:
            t0 = time.time(); E = np.load(explore_npz)
            self.SFF = np.zeros((self.p, self.p)); self.SFy = np.zeros(self.p); self.nv = 0.0
            self.SDD = np.zeros((self.p, self.p)); self.SDg = np.zeros(self.p); self.nd = 0.0
            Sv = self._s(E["VX"]); self.r2max = float(np.quantile(np.sum(Sv ** 2, 1), .98))
            self.add_values(E["VX"], E["VY"])
            self.add_fd(E["FX"], E["FV"], E["FG"])
            np.savez(cache, SFF=self.SFF, SFy=self.SFy, nv=self.nv, SDD=self.SDD, SDg=self.SDg, nd=self.nd, r2max=self.r2max)
            self.n_new = 0
            say(f"  REFITTER: exploration sums built in {time.time() - t0:.0f} s ({self.nv:.0f} value rows, {self.nd:.0f} FD rows) -> {cache}")

    def _s(self, X):
        return ((np.asarray(X, float) - self.m) @ self.Li.T - self.mu) / self.sig

    def add_values(self, X, Y, chunk=8192):
        X, Y = np.asarray(X, float), np.asarray(Y, float); ok = np.isfinite(Y) & np.all(np.isfinite(X), 1); X, Y = X[ok], Y[ok]
        for i in range(0, len(X), chunk):
            Fm = _feats(self._s(X[i:i + chunk]), self.iu); yc = (Y[i:i + chunk] - self.ym) / self.ys
            self.SFF += Fm.T @ Fm; self.SFy += Fm.T @ yc
        self.nv += len(X); self.n_new += len(X)
        return int(len(X))

    def add_fd(self, X, V, G, chunk=8192):
        X, V, G = np.asarray(X, float), np.asarray(V, float), np.asarray(G, float); ok = np.isfinite(G); X, V, G = X[ok], V[ok], G[ok]
        S = self._s(X); keep = np.sum(S ** 2, 1) <= self.r2max; S, V, G = S[keep], V[keep], G[keep]
        W = (V @ self.Li.T) / self.sig
        for i in range(0, len(S), chunk):
            D = _dfeats(S[i:i + chunk], W[i:i + chunk], self.iu); g = G[i:i + chunk] / self.ys
            self.SDD += D.T @ D; self.SDg += D.T @ g
        self.nd += len(S)

    def fit(self):
        A = self.SFF / self.nv + self.wfd * self.SDD / self.nd; b = self.SFy / self.nv + self.wfd * self.SDg / self.nd
        beta = np.linalg.solve(A + (1e-8 + self.ridge) * np.mean(np.diag(A)) * np.eye(self.p), b)
        return dict(m=self.m, Li=self.Li, mu=self.mu, sig=self.sig, ym=self.ym, ys=self.ys, beta=beta, wfd=self.wfd, trim=0.0,
                    nv=self.nv, nd=self.nd)

    def value(self, P, X):                                   # numpy evaluation of a fitted parameter dict
        return P["ym"] + P["ys"] * _feats(self._s(X), self.iu) @ P["beta"]
