"""2026-10-29 (sec. 163) exact tools for a Gaussian truncated to an axis-aligned box in x (no target calls):
  tmvn_hmc  -- exact HMC (Pakman & Paninski 2014, J. Comput. Graph. Stat. 23:518): in whitened coordinates w ~ N(0, I) the Hamiltonian
               trajectory is w(t) = w0 cos t + v0 sin t; each linear wall f.w + g >= 0 is hit at a closed-form time and the velocity is
               reflected there.  Exact, rejection-free at ANY in-box probability.
  ghk_logZ  -- log P(lo < x < hi), x ~ N(m, S), by the GHK sequential-conditioning estimator (unbiased for Z; accurate for tiny Z)."""
import numpy as np
from scipy.stats import norm
from scipy.special import log_ndtr


def ghk_logZ(m, S, lo, hi, M=4000, rng=None):
    rng = rng or np.random.default_rng(0); d = len(m); L = np.linalg.cholesky(S)
    lw = np.zeros(M); e = np.zeros((M, d))
    for i in range(d):
        mu_i = m[i] + e[:, :i] @ L[i, :i]
        a = (lo[i] - mu_i) / L[i, i]; b = (hi[i] - mu_i) / L[i, i]
        la, lb = log_ndtr(np.clip(a, -1e300, 1e300)), log_ndtr(np.clip(b, -1e300, 1e300))
        lp = lb + np.log1p(-np.exp(np.minimum(la - lb, 0.0)) + 1e-300)          # log(Phi(b) - Phi(a))
        lw += lp
        u = rng.random(M); pa, pb = np.exp(la), np.exp(lb)
        e[:, i] = norm.ppf(np.clip(pa + u * (pb - pa), 1e-300, 1 - 1e-16))
        e[:, i] = np.where(np.isfinite(e[:, i]), e[:, i], np.where(np.isfinite(a), a, b))
    mx = lw.max(); return float(mx + np.log(np.mean(np.exp(lw - mx))))


def tmvn_hmc(m, S, lo, hi, X0, n_iter, T=np.pi / 2, rng=None, max_bounce=200):
    """chains started at feasible X0 (n_ch, d); returns positions after each of n_iter exact-HMC iterations (n_iter, n_ch, d)."""
    rng = rng or np.random.default_rng(0); d = len(m); R = np.linalg.cholesky(S)            # x = m + R w
    fl, fh = np.isfinite(lo), np.isfinite(hi)
    F = np.concatenate([R[fl], -R[fh]]); gg = np.concatenate([(m - lo)[fl], (hi - m)[fh]])    # F w + gg >= 0
    nf2 = np.sum(F * F, 1); W = np.linalg.solve(R, (np.asarray(X0) - m).T).T; out = []
    for _ in range(n_iter):
        V = rng.normal(size=W.shape); trem = np.full(len(W), T)
        for _b in range(max_bounce):
            a = W @ F.T; b = V @ F.T; u = np.sqrt(a * a + b * b); phi = np.arctan2(b, a)
            with np.errstate(invalid="ignore", divide="ignore"):
                ac = np.arccos(np.clip(-gg / np.where(u > 0, u, 1.0), -1.0, 1.0))
            t1 = np.mod(phi + ac, 2 * np.pi); t2 = np.mod(phi - ac, 2 * np.pi)
            reach = u > np.abs(gg)
            t1 = np.where(reach & (t1 > 1e-10), t1, np.inf); t2 = np.where(reach & (t2 > 1e-10), t2, np.inf)
            th = np.minimum(t1, t2); k = np.argmin(th, 1); tk = th[np.arange(len(W)), k]
            hit = tk < trem; dt = np.where(hit, tk, trem)
            c, s = np.cos(dt)[:, None], np.sin(dt)[:, None]
            Wn = W * c + V * s; Vn = -W * s + V * c
            fk = F[k]; Vn = np.where(hit[:, None], Vn - 2 * (np.sum(Vn * fk, 1) / nf2[k])[:, None] * fk, Vn)
            W, V, trem = Wn, Vn, trem - dt
            if not hit.any(): break
        out.append(m + W @ R.T)
    return np.array(out)
