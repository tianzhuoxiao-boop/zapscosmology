"""EL2O Gaussian fit (port of el2o2.el2o_fit2 on its validated settings: IS-weighted reuse of the last 8 iterations, noise-aware
curvature sig 3, absolute trust region at 0.1 nat misfit, ELBO guard, in-box truncated sampling; RESULTS sec. 113 / 162).

Changed: when to stop and what to return.  Every iteration draws fresh points from the current q_t, so mean(log p - log q_t) over
them is an unbiased held-out ELBO of q_t with a standard error.  q_0 is the Laplace start, so it competes on the same footing.
  stop 'conv'     the next update's predicted gain (its KL step) is below the SE of the held-out ELBO: not measurable
  stop 'plateau'  the held-out ELBO has not beaten the best by 2 combined SE for 3 iterations
  return          the iterate with the best held-out ELBO (Laplace if EL2O never beat it)
These replace max_iter = 20 / tol = 0.01 / the KL-argmin stall rule; max_iter stays as a budget safeguard only.
Also changed: the trust region (step cap, curvature clip) switches on for good once the held-out ELBO has falsified a fit (a guard
revert), not only while the in-sample misfit exceeds 0.1 nat -- a near-perfect in-sample fit on IS-reweighted rows can predict a
27,841-nat gain that the next held-out batch refutes (funnel20, 1e-4 noise, seed 2).
"""
import numpy as np
from scipy.linalg import solve_triangular


def _logq(X, mu, L):
    Z = solve_triangular(L, (X - mu).T, lower=True).T
    return -0.5 * np.sum(Z * Z, 1) - np.sum(np.log(np.abs(np.diag(L))))


def draw_inbox(mu, L, n, lo, hi, rng, max_mult=200):
    """n draws of N(mu, LL') truncated to the box (rejection).  Returns (X, log in-box fraction)."""
    out, tried = [], 0
    while sum(len(o) for o in out) < n and tried < max_mult * n:
        X = mu + rng.normal(size=(n, len(mu))) @ L.T; tried += n
        out.append(X[np.all((X > lo) & (X < hi), 1)])
    X = np.concatenate(out); got = len(X)
    return X[:n], float(np.log(max(got, 1) / tried))


def el2o(lp, mu, L, lo, hi, rng, n_mult=1.5, round_size=1, max_iter=50, reuse_last=8, tr_abs=0.1, sig=3.0, revert_frac=0.5, say=print):
    d = len(mu); iu = np.triu_indices(d); P = 1 + d + d * (d + 1) // 2
    n = int(np.ceil(n_mult * P / round_size) * round_size)                 # rows per iteration, whole rounds (free in wall time)
    cap = np.sqrt(d); A_LO, A_HI = 0.25, 100.0
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2
        return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    AX, AY, PROP, hist = [], [], [], []
    best, since, status, calls = None, 0, "maxit", 0
    distrust, repeat = False, False      # distrust: the held-out ELBO falsified a fit once -> trust region stays on
    for it in range(max_iter):
        X, logZ = draw_inbox(mu, L, n, lo, hi, rng)
        y = lp(X); calls += len(X); AX.append(X); AY.append(y); PROP.append((mu.copy(), L.copy(), len(X), logZ))
        ok_new = np.isfinite(y); fr = ok_new.mean()
        r_ = y[ok_new] - (_logq(X[ok_new], mu, L) - logZ)
        el, se = (float(r_.mean()), float(r_.std() / np.sqrt(len(r_)))) if fr > 0.95 else (-np.inf, np.inf)
        inb = float(np.exp(logZ)); inb0 = inb if it == 0 else inb0
        if it > 0 and inb < revert_frac * inb0:
            # 2026-12-03: an iterate whose Gaussian is mostly OUTSIDE the support, relative to the Laplace start's own in-box
            #   fraction, is not eligible (tR2_poco_s1: noisy held-out ELBOs picked iteration 1 at in-box fraction .007 -> a
            #   box-wide start; explore never recovered).  Revert to the best and tighten the trust region, as for non-finite draws.
            hist.append(dict(it=it, elbo=el, se=se, inbox=fr, inbox_q=inb, rejected="inbox"))
            say(f"  EL2O: iteration {it} rejected (in-box fraction {inb:.3g} < {revert_frac:g} x Laplace {inb0:.3g}); reverting")
            mu, L = best[2].copy(), best[3].copy(); cap *= 0.5; A_LO, A_HI = np.sqrt(A_LO), np.sqrt(A_HI)
            distrust, repeat = True, True
            # 2026-12-07: a rejected update IS a failed attempt to beat the best, so it counts toward the plateau stop.  Before, a
            #   reject reset nothing and the re-measurement after it was exempt, so reject -> re-measure -> reject cycled to
            #   max_iter: HSC Y3 (hsc1) 50 iterations, 12,481 calls, 4.1 min for an ELBO gain inside its own error.
            since += 1
            if since >= 3:
                status = "plateau"; break
            continue
        improved = best is None or el > best[0] + 2 * np.sqrt(se ** 2 + best[1] ** 2)
        if best is None or el > best[0]:
            best = (el, se, mu.copy(), L.copy(), it)
        since = 0 if improved else (since if repeat else since + 1); repeat = False   # re-measuring a reverted q is no new evidence
        hist.append(dict(it=it, elbo=el, se=se, inbox=fr))
        if since >= 3:
            status = "plateau"; break
        if el < best[0] - 3 * np.sqrt(se ** 2 + best[1] ** 2) - 1.0:            # guard: revert to the best, tighten the trust region
            mu, L = best[2].copy(), best[3].copy(); cap *= 0.5; A_LO, A_HI = np.sqrt(A_LO), np.sqrt(A_HI)
            distrust, repeat = True, True; continue
        if fr < revert_frac:
            mu, L = best[2].copy(), best[3].copy(); cap *= 0.5; distrust, repeat = True, True; continue
        J = range(max(0, len(AX) - reuse_last), len(AX))
        XX = np.concatenate([AX[j] for j in J]); YY = np.concatenate([AY[j] for j in J])
        lqj = np.stack([_logq(XX, PROP[j][0], PROP[j][1]) - PROP[j][3] + np.log(PROP[j][2]) for j in J])
        lmix = np.logaddexp.reduce(lqj, 0) - np.log(sum(PROP[j][2] for j in J))
        lw = _logq(XX, mu, L) - logZ - lmix
        ok = np.isfinite(YY) & np.isfinite(lw); w = np.zeros(len(YY)); w[ok] = np.exp(lw[ok] - lw[ok].max())
        w = np.minimum(w, w[ok].mean() * np.sqrt(ok.sum())); w /= w[ok].mean(); ok &= w > 1e-12
        ZZ = solve_triangular(L, (XX - mu).T, lower=True).T
        F = feats(ZZ[ok]); yo = YY[ok]; wo = w[ok]; sw = np.sqrt(wo)
        sol = np.linalg.lstsq(F * sw[:, None], yo * sw, rcond=None)[0]
        b = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T
        resid = yo - F @ sol; rmse = float(np.sqrt(np.average(resid ** 2, weights=wo))); tr = rmse > tr_abs or distrust
        a, V = np.linalg.eigh(A)
        s2 = np.sum(wo * resid ** 2) / max(np.sum(wo) - F.shape[1], 1.0)
        Ci = np.linalg.pinv((F * sw[:, None]).T @ (F * sw[:, None]))
        Cc = V[iu[0]] * V[iu[1]]; Cc[iu[0] != iu[1]] *= 2
        sea = np.sqrt(np.maximum(s2 * np.einsum("pi,pq,qi->i", Cc, Ci[d + 1:, d + 1:], Cc), 0)) + 1e-300
        neg = a < -sig * sea; unres = np.abs(a) <= sig * sea
        a_fix = np.where(neg, 1.0, np.where(unres, sig * sea, a))
        if tr: a_fix = np.where(neg, 1.0, np.clip(a_fix, A_LO, A_HI))
        Ainv = (V / a_fix) @ V.T; step = Ainv @ b; sn = np.linalg.norm(step); capped = tr and sn > cap
        if capped: step *= cap / sn
        kl = 0.5 * (np.sum(1 / a_fix) + step @ step - d + np.sum(np.log(a_fix)))
        hist[-1].update(kl=float(kl), rmse=rmse, capped=bool(capped), n_unres=int(unres.sum()), n_neg=int(neg.sum()))
        say(f"  EL2O it {it}: {calls} calls, ELBO {hist[-1].get('elbo', float('nan')):.3f}, fit rmse {rmse:.3g} nats, KL step {kl:.3g}, "
            f"{int(neg.sum())} negative / {int(unres.sum())} unresolved curvatures, in-box {inb:.3g}" + (", step capped" if capped else ""))
        mu = mu + L @ step; L = np.linalg.cholesky(L @ Ainv @ L.T + 1e-12 * np.eye(d))
        if kl < se and not neg.any() and not capped:
            status = "conv"; break
    el, se, mu, L, itb = best
    say(f"  EL2O: {status} after {len(hist)} iterations ({calls} calls, {n}/iteration); best held-out ELBO {el:.3f} +- {se:.3f} at "
        f"iteration {itb} ({'Laplace' if itb == 0 else 'EL2O'}; Laplace {hist[0]['elbo']:.3f})")
    return dict(mu=mu, L=L, cov=L @ L.T, calls=calls, status=status, best_it=itb, elbo=el, elbo_laplace=hist[0]["elbo"], hist=hist)
