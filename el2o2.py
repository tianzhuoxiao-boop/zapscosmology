"""EL2O v2: el2o_init.el2o_fit plus robustness options (all default to the v1 behaviour unless switched on).
  reuse   : regression on the samples of the last `reuse_last` iterations, importance-weighted to the CURRENT q
            (w = q_t / mixture of the proposals that drew them, truncated at mean * sqrt(n_rows)) -> the same EL2O
            objective with more rows, zero extra calls; at convergence n_eff grows linearly so the iterate noise that
            made v1 stall averages out.
  huber   : >0 -> IRLS Huber regression (c = huber * 1.4826 MAD of the residuals); tames far-tail rows.
Init helpers (q0 choice, all count their calls):
  init_prior     : v1 (box/3 or prior-draw moments).
  init_probe     : coordinate second differences at x0 with a per-coordinate step adapted until the curvature is
                   O(1) nats -> q0 = N(x0, diag(1/H)) (a conditional width: narrow for correlated targets, EL2O widens).
"""
import json, time, numpy as np
from scipy.linalg import solve_triangular


def _logq(X, mu, L):
    Z = solve_triangular(L, (X - mu).T, lower=True).T
    return -0.5 * np.sum(Z * Z, 1) - np.sum(np.log(np.abs(np.diag(L))))


def init_probe(lp_batch, x0, s0, rounds=10, lo_c=0.3, hi_c=30.0):
    """diag curvature at x0: D2_i = f(x0+s e_i) + f(x0-s e_i) - 2 f(x0); accept s_i once -D2_i in [lo_c, hi_c] nats.
    Returns (mu, L, calls, info).  Unresolved coordinates (flat / non-concave / infeasible) keep sd s0_i."""
    d = len(x0); s = np.array(s0, float); f0 = lp_batch(x0[None])[0]; calls = 1
    H = np.full(d, np.nan); todo = np.ones(d, bool); hist = []
    if not np.isfinite(f0):                       # infeasible start: nothing to probe (use find_start first)
        return x0.copy(), np.diag(s), calls, dict(rounds=[], unresolved=d, f0_finite=False)
    for r in range(rounds):
        I = np.nonzero(todo)[0]
        if not len(I): break
        E = np.zeros((len(I), d)); E[np.arange(len(I)), I] = s[I]
        y = lp_batch(np.r_[x0 + E, x0 - E]); calls += 2 * len(I)
        fp, fm = y[:len(I)], y[len(I):]
        c = -(fp + fm - 2 * f0)
        one = np.isfinite(fp) != np.isfinite(fm)          # a bound on one side: one-sided stencil x, x+-s, x+-2s
        if one.any():
            sg = np.where(np.isfinite(fp[one]), 1.0, -1.0)
            y2 = lp_batch(x0 + 2 * sg[:, None] * E[one]); calls += int(one.sum())
            c[one] = -(y2 - 2 * np.where(sg > 0, fp[one], fm[one]) + f0)
        ok = np.isfinite(c) & (c >= lo_c) & (c <= hi_c)
        H[I[ok]] = c[ok] / s[I[ok]] ** 2; todo[I[ok]] = False
        big = ~np.isfinite(c) | (c > hi_c); small = np.isfinite(c) & (c < lo_c)
        s[I[big]] /= np.where(np.isfinite(c[big]), np.maximum(np.sqrt(c[big] / 3.0), 3.0), 10.0)
        s[I[small]] *= 4.0
        hist.append(dict(round=r, n=len(I), ok=int(ok.sum()), big=int(big.sum()), small=int(small.sum())))
    sd = np.where(np.isfinite(H), 1 / np.sqrt(np.where(np.isfinite(H), H, 1.0)), s0)
    return x0.copy(), np.diag(sd), calls, dict(rounds=hist, unresolved=int(todo.sum()))


def el2o_fit2(lp_batch, mu, L, n_mult=2.0, max_iter=12, tol=0.01, rng=None, sample_z=None, verbose=True,
              reuse=False, reuse_last=8, huber=0.0, tr_r2=0.999, posfix=False, guard=False, tr_abs=None, sig=0.0, revert_frac=None, box=None):
    """posfix: v1 replaced every curvature eigenvalue a < 1e-3 by 1 (= keep q's width), so a direction where q is
    > 30x narrower than the target could never widen (narrow q0 on a Gaussian never converged).  posfix: only
    a <= 1e-10 max|a| (flat / non-concave) keeps the width; small positive a is honoured (clipped to x2 growth in
    the trust region).
    guard: ELBO_t = mean(log p - log q_t) over q_t's own fresh samples (free).  A drop below the best by more than
    3 combined SE + 1 nat, or > 5% infeasible rows, reverts to the best q and halves the trust region (sd change
    [x1/sqrt2.., x sqrt2..], mean cap /2).  Unconverged result = the best-ELBO iterate.
    box (2026-10-29, sec. 162): (lo, hi) -- sample q TRUNCATED to the prior box by rejection (out-of-box draws cost no target calls; the
    run_real draw_inbox rule, sec. 91/92b); all densities of q are the truncated ones (log q - log Z, Z = the in-box fraction).  Without it a q
    whose tails cross hard walls has a STRUCTURAL infeasible fraction: full CMB d=90, 4 walls -> 54% of draws outside -> revert_frac .5
    reverted all 20 iterations (q never moved, 125.6k calls)."""
    d = len(mu); P = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P)); a_min = 1e-3; cap = np.sqrt(d)
    A_LO, A_HI = 0.25, 100.0
    sample_z = sample_z or (lambda n_, mu_, L_: rng.normal(size=(n_, d)))
    prev = None; ITER, KLs, CAPD, stalled = [], [], [], False
    iu = np.triu_indices(d)
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2
        return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    calls, hist, conv, t0 = 0, [], False, time.time()
    AX, AY, PROP = [], [], []
    best = None                                   # (elbo, se, mu, L, it)
    for it in range(max_iter):
        if box is None:
            Z = sample_z(n, mu, L); X = mu + Z @ L.T; logZ = 0.0
        else:
            Xs, ntry = [], 0
            while sum(len(x_) for x_ in Xs) < n and ntry < 200 * n:
                Zt = sample_z(n, mu, L); Xt_ = mu + Zt @ L.T; ntry += n; Xs.append(Xt_[np.all((Xt_ > box[0]) & (Xt_ < box[1]), 1)])
            X = np.concatenate(Xs)[:n]; Z = solve_triangular(L, (X - mu).T, lower=True).T
            logZ = float(np.log(max(sum(len(x_) for x_ in Xs), 1) / ntry))
        y = lp_batch(X); calls += len(X); AX.append(X); AY.append(y); PROP.append((mu.copy(), L.copy(), len(X), logZ))
        ok_new = np.isfinite(y)
        if guard:
            fr = ok_new.mean(); lq = _logq(X[ok_new], mu, L) - logZ; r_ = y[ok_new] - lq
            el, se = (float(r_.mean()), float(r_.std() / np.sqrt(len(r_)))) if fr > 0.95 else (-np.inf, np.inf)
            if best is None or el > best[0]:
                best = (el, se, mu.copy(), L.copy(), it)
            elif el < best[0] - 3 * np.sqrt(se ** 2 + best[1] ** 2) - 1.0:
                mu, L = best[2].copy(), best[3].copy(); cap *= 0.5; A_LO, A_HI = np.sqrt(A_LO), np.sqrt(A_HI)
                hist.append(dict(it=it, calls=calls, guard_revert=True, elbo=el, best=best[0], A_LO=A_LO, t=time.time() - t0))
                if verbose: print(json.dumps(hist[-1]), flush=True)
                continue
        if (ok_new.sum() < 1.2 * P) if revert_frac is None else (ok_new.mean() < revert_frac or (not reuse and ok_new.sum() < 1.2 * P)):
            if prev is not None: mu, L = prev
            cap *= 0.5
            hist.append(dict(it=it, calls=calls, n_finite=int(ok_new.sum()), reverted=True, cap=cap, t=time.time() - t0))
            if verbose: print(json.dumps(hist[-1]), flush=True)
            continue
        if reuse:
            J = list(range(max(0, len(AX) - reuse_last), len(AX)))
            XX = np.concatenate([AX[j] for j in J]); YY = np.concatenate([AY[j] for j in J])
            lqj = np.stack([_logq(XX, PROP[j][0], PROP[j][1]) - PROP[j][3] + np.log(PROP[j][2]) for j in J])
            lmix = np.logaddexp.reduce(lqj, 0) - np.log(sum(PROP[j][2] for j in J))
            lw = _logq(XX, mu, L) - logZ - lmix
            ok = np.isfinite(YY) & np.isfinite(lw)
            w = np.zeros(len(YY)); w[ok] = np.exp(lw[ok] - lw[ok].max())
            w = np.minimum(w, w[ok].mean() * np.sqrt(ok.sum())); w /= w[ok].mean()
            ok &= w > 1e-12
            ZZ = solve_triangular(L, (XX - mu).T, lower=True).T
        else:
            ok = ok_new; ZZ, YY, w = Z, y, np.ones(len(y))
        ess = float(w[ok].sum() ** 2 / np.sum(w[ok] ** 2))
        F = feats(ZZ[ok]); yo = YY[ok]; wo = w[ok]
        sw = np.sqrt(wo)
        sol = np.linalg.lstsq(F * sw[:, None], yo * sw, rcond=None)[0]
        if huber > 0:
            for _ in range(5):
                r_ = yo - F @ sol; sc = 1.4826 * np.median(np.abs(r_ - np.median(r_))) + 1e-12
                hw = np.minimum(1.0, huber * sc / (np.abs(r_) + 1e-300)); sw = np.sqrt(wo * hw)
                sol = np.linalg.lstsq(F * sw[:, None], yo * sw, rcond=None)[0]
        b = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T
        resid = yo - F @ sol; ym = np.average(yo, weights=wo)
        r2 = 1 - np.average(resid ** 2, weights=wo) / np.average((yo - ym) ** 2, weights=wo)
        rmse = float(np.sqrt(np.average(resid ** 2, weights=wo)))
        tr = (rmse > tr_abs) if tr_abs is not None else (r2 < tr_r2)     # tr_abs: the quadratic misfits by > tr_abs nats
        a, V = np.linalg.eigh(A)
        if sig > 0:
            # noise-aware curvature: se of v_i^T A v_i from the weighted-LS covariance s2 (F^T W F)^-1.  Resolved
            # positive (a > sig se) honoured; unresolved -> the upper confidence bound sig*se (the most curvature the
            # data allow = the most cautious width/step); resolved negative (non-concave over q) keeps the width.
            s2 = np.sum(wo * resid ** 2) / max(np.sum(wo) - F.shape[1], 1.0)
            Fw_ = F * np.sqrt(wo)[:, None]
            Ci = np.linalg.pinv(Fw_.T @ Fw_)
            C = V[iu[0]] * V[iu[1]]; C[iu[0] != iu[1]] *= 2            # (P2, d): coefficient of A_jk in v_i^T A v_i
            Cq = Ci[d + 1:, d + 1:]
            se = np.sqrt(np.maximum(s2 * np.einsum("pi,pq,qi->i", C, Cq, C), 0)) + 1e-300
            neg = a < -sig * se; unres = np.abs(a) <= sig * se
            bad = neg; a_fix = np.where(neg, 1.0, np.where(unres, sig * se, a))
            if tr: a_fix = np.where(neg, 1.0, np.clip(a_fix, A_LO, A_HI))
            n_unres = int(unres.sum())
        elif posfix:
            bad = a <= 1e-10 * np.abs(a).max(); a_fix = np.where(bad, 1.0, a)
            if tr: a_fix = np.where(bad, 1.0, np.clip(a_fix, A_LO, A_HI))
        else:
            bad = a < a_min; a_fix = np.where(bad, 1.0, a)
            if tr: a_fix = np.clip(a_fix, A_LO, A_HI)
        Ainv = (V / a_fix) @ V.T; step = Ainv @ b; sn = np.linalg.norm(step)
        if tr and sn > cap: step *= cap / sn
        kl = 0.5 * (np.sum(1 / a_fix) + step @ step - d + np.sum(np.log(a_fix)))
        hist.append(dict(it=it, calls=calls, n_finite=int(ok_new.sum()), n_rows=int(ok.sum()), ess=ess, n_unres=n_unres if sig > 0 else -1,
                         n_nonconcave=int(bad.sum()), step=float(sn), trust_region=bool(tr), capped=bool(tr and sn > cap),
                         kl_per_d=float(kl / d), fit_r2=float(r2), fit_rmse=rmse, a_min=float(a.min()), a_max=float(a.max()), t=time.time() - t0))
        if verbose: print(json.dumps(hist[-1]), flush=True)
        prev = (mu, L); mu = mu + L @ step; L = np.linalg.cholesky(L @ Ainv @ L.T + 1e-12 * np.eye(d))
        ITER.append((mu.copy(), L @ L.T)); KLs.append(kl / d)
        if kl / d < tol and not bad.any() and not (tr and sn > cap):
            conv = True; break
        CAPD.append(bool(tr and sn > cap))
        if it >= 6 and np.argmin(KLs) < len(KLs) - 4 and not any(CAPD[-4:]):
            stalled = True; break
    if guard and not conv and best is not None:
        mu, L = best[2], best[3]; cov = L @ L.T
    elif conv or not stalled:
        cov = L @ L.T
    else:
        Ms = np.array([m_ for m_, _ in ITER[-5:]]); Cs = np.array([c_ for _, c_ in ITER[-5:]])
        mu = Ms.mean(0); cov = (Cs + np.einsum("ki,kj->kij", Ms, Ms)).mean(0) - np.outer(mu, mu)
        L = np.linalg.cholesky(cov + 1e-12 * np.eye(d))
    return dict(mu=mu, L=L, cov=L @ L.T, calls=calls, conv=conv, stalled=stalled, hist=hist, ITER=ITER, n=n, best=best,
                AX=np.concatenate(AX), AY=np.concatenate(AY))


def find_start(lp_batch, x0, prior_draws=None, n=64):
    """x0 if log p(x0) is finite, else the best of n prior draws (counted).  Returns (x, calls)."""
    if np.isfinite(lp_batch(x0[None])[0]):
        return x0.copy(), 1
    if prior_draws is None:
        raise RuntimeError("log p(x0) is not finite and no prior sampler was given")
    X = prior_draws(n); y = lp_batch(X)
    if not np.isfinite(y).any():
        raise RuntimeError(f"no finite log p among {n} prior draws")
    return X[np.argmax(y)].copy(), 1 + n


def el2o_auto(lp_batch, x0, s0, rng, prior_draws=None, n_mult=2.0, max_iter=20, tol=0.01, verbose=True):
    """black-box EL2O: feasible start -> diag-curvature probe q0 -> EL2O with noise-aware curvature (sig 3), absolute
    trust region (quadratic misfit > 0.1 nat), IS-weighted sample reuse and the ELBO guard.  s0: per-coordinate
    starting step for the probe (prior sd, or box/3).  Every true call is counted in R['calls']."""
    xs, c0 = find_start(lp_batch, np.asarray(x0, float), prior_draws)
    mu, L, c1, pinfo = init_probe(lp_batch, xs, np.asarray(s0, float))
    R = el2o_fit2(lp_batch, mu, L, n_mult=n_mult, max_iter=max_iter, tol=tol, rng=rng, verbose=verbose,
                  reuse=True, guard=True, tr_abs=0.1, sig=3.0, revert_frac=0.5)
    R["calls"] += c0 + c1; R["init_calls"] = c0 + c1; R["probe_info"] = pinfo
    return R


if __name__ == "__main__":
    # usage: python el2o2.py <bench name> <seed> <out.npz> [n_mult=1.5] [max_iter=20] [tol=0.01]
    # = el2o_init.py's output format (X0, mean, mode, cov, init_X, init_Y, info) from el2o_auto
    import sys
    import bench_targets as BT
    name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n_mult = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
    max_iter = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    tol = float(sys.argv[6]) if len(sys.argv) > 6 else 0.01
    T = BT.build("bench:" + name, verbose=False); d, N = T.d, 64
    def lp_batch(X):
        X = np.atleast_2d(X); inb = np.all((X >= T.lo) & (X <= T.hi), 1)
        try:
            y = np.asarray(T._lp(X), float); assert y.shape == (len(X),)
        except Exception:
            y = np.array([T.logpost(x) for x in X])
        return np.where(inb & np.isfinite(y), y, -np.inf)
    box = float(T.hi[0])
    if np.isfinite(box):
        x0, s0 = (T.lo + T.hi) / 2, (T.hi - T.lo) / 6
    else:
        D = T.prior_draws(20000, seed + 99); x0, s0 = D.mean(0), D.std(0)
    pd_ = (lambda n_: T.prior_draws(n_, seed + 5)) if hasattr(T, "prior_draws") else None
    R = el2o_auto(lp_batch, x0, s0, np.random.default_rng(seed + 7000), prior_draws=pd_, n_mult=n_mult,
                  max_iter=max_iter, tol=tol, verbose=True)
    mu, L = R["mu"], R["L"]
    X0 = np.clip(mu + np.random.default_rng(seed).normal(size=(N, d)) @ L.T, T.lo, T.hi)
    info = dict(target=name, seed=seed, method="el2o_auto", n_per_iter=R["n"], n_mult=n_mult, iters=len(R["hist"]),
                calls_total=int(R["calls"]), init_calls=int(R["init_calls"]), converged=bool(R["conv"]),
                stalled=bool(R["stalled"]), hist=R["hist"])
    np.savez(out, X0=X0, mean=mu, mode=mu, cov=R["cov"], init_X=R["AX"], init_Y=R["AY"], info=json.dumps(info, default=float))
    print(json.dumps({k: v for k, v in info.items() if k != "hist"}))
