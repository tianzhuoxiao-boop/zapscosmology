"""2026-10-29 (sec. 163) boundary-aware EL2O: truncated full-covariance Gaussian on the prior box B, damped natural-parameter fixed point.

Family   q(x) = N(x; mu, S) 1_B(x) / Z,  Z = P_N(B).  mu is a LOCATION (may lie outside B: posterior piled on a wall), not the mean.
Objective  L = min_c E_q[(f - log phi - c)^2] on B (f = log p, phi = the untruncated Gaussian).  log Z is constant on B -> absorbed in c:
           the regression is the plain quadratic fit of f under q (no truncation term).  log Z matters only where DIFFERENT q's are
           compared: importance weights across iterations, the ELBO of a candidate step, and the sampling cost.
Update   fit f ~ c + g.z - 1/2 z'Az under q_t (importance-weighted reuse of recent paid draws) -> target natural parameters (L* = A,
         h* = g) with non-concave / unresolved eigen-directions keeping q_t's curvature (the existing el2o2 sig rule); then a DAMPED step
         eta_a = (1-a) eta_t + a eta* (eta = (L, h); convex combination of PD precisions is PD) with the largest a in 1, 1/2, ... such that
         re-weighting the paid draws to q_a keeps IS ESS >= P (= the fit's parameter count: the next fit stays identifiable from reused
         data) and the IS ELBO (truncated normalisation included) does not drop by more than its 2 s.e.  Free: no target calls.
Sampling truncated q by rejection (out-of-box Gaussian draws cost no target calls); a candidate with in-box probability < zmin is
         infeasible (computational constraint only)."""
import numpy as np
from scipy.linalg import solve_triangular


def _logphi(Z, mu, Lp):
    """log N(z; mu, L^-1) up to the 2pi constant, Lp = chol(precision)"""
    r = (Z - mu) @ Lp; return -0.5 * np.sum(r * r, 1) + np.sum(np.log(np.diag(Lp)))


def _draw_trunc(n, mu, Lp, inbox, rng, chunk=20000, max_draws=None):
    """n draws from N(mu, (Lp Lp')^-1) restricted to inbox(z); returns (Z, log in-box fraction)"""
    d = len(mu); out, tried = [], 0; max_draws = max_draws or 2000 * n
    while sum(len(o) for o in out) < n and tried < max_draws:
        E = rng.normal(size=(chunk, d)); Z = mu + solve_triangular(Lp.T, E.T, lower=False).T; tried += chunk
        out.append(Z[inbox(Z)])
    Z = np.concatenate(out) if out else np.zeros((0, d)); k = len(Z)
    return Z[:n], (np.log(k / tried) if k else -np.inf)


def _logZ(mu, Lp, inbox, rng, m=20000):
    d = len(mu); E = rng.normal(size=(m, d)); Z = mu + solve_triangular(Lp.T, E.T, lower=False).T; f = inbox(Z).mean()
    return np.log(f) if f > 0 else -np.inf


def el2o_box(lp_batch, x0, L0, lo, hi, n_mult=1.5, max_iter=20, tol=0.01, sig=3.0, reuse_last=8, zmin=1e-3, rng=None, verbose=True, log=print):
    """lp_batch(X) -> log p; x0, L0 = start location and chol(covariance) (the Laplace q); lo/hi the prior box.
    Works in z = L0^-1 (x - x0).  Returns dict(mu, cov (location/scale of the untruncated Gaussian), logZ, samples of the truncated q,
    mean_q, cov_q (its moments), calls, hist, AX, AY)."""
    rng = rng or np.random.default_rng(0); d = len(x0); P = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P))
    L0 = np.asarray(L0, float); x0 = np.asarray(x0, float); L0i = np.linalg.inv(L0)
    xof = lambda Z: x0 + Z @ L0.T
    inbox = lambda Z: np.all((xof(Z) > lo) & (xof(Z) < hi), 1)
    iu = np.triu_indices(d)
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2; return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    mu = np.zeros(d); Lam = np.eye(d); calls = 0; hist = []; POOL = []; conv = False
    for it in range(max_iter):
        Lp = np.linalg.cholesky(Lam)
        Zs, lz = _draw_trunc(n, mu, Lp, inbox, rng)
        if len(Zs) < n:
            hist.append(dict(it=it, stop="sampling", n_inbox=len(Zs))); break
        y = lp_batch(xof(Zs)); calls += len(Zs); ok = np.isfinite(y)
        POOL.append(dict(Z=Zs[ok], y=y[ok], mu=mu.copy(), Lp=Lp.copy(), lz=lz, n=int(ok.sum())))
        POOL = POOL[-reuse_last:]
        ZZ = np.concatenate([p["Z"] for p in POOL]); YY = np.concatenate([p["y"] for p in POOL]); ntot = sum(p["n"] for p in POOL)
        lmix = np.logaddexp.reduce(np.stack([_logphi(ZZ, p["mu"], p["Lp"]) - p["lz"] + np.log(p["n"]) for p in POOL]), 0) - np.log(ntot)
        def is_weights(mu_, Lp_, lz_):
            lw = _logphi(ZZ, mu_, Lp_) - lz_ - lmix; w = np.exp(lw - lw.max()); return w / w.sum(), lw
        w, _ = is_weights(mu, Lp, lz); ess0 = 1.0 / np.sum(w * w)
        # weighted quadratic fit under q_t
        F = feats(ZZ); sw = np.sqrt(w * len(w)); sol = np.linalg.lstsq(F * sw[:, None], YY * sw, rcond=None)[0]
        g = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T
        resid = YY - F @ sol; s2 = np.sum(w * len(w) * resid ** 2) / max(len(w) - P, 1.0)
        a, V = np.linalg.eigh(A)
        Ci = np.linalg.pinv((F * sw[:, None]).T @ (F * sw[:, None]))[d + 1:, d + 1:]
        Cm = V[iu[0]] * V[iu[1]]; Cm[iu[0] != iu[1]] *= 2
        se = np.sqrt(np.maximum(s2 * np.einsum("pi,pq,qi->i", Cm, Ci, Cm), 0)) + 1e-300
        keep = a > sig * se                                  # resolved positive curvature: honoured
        a_cur = np.einsum("ij,jk,ki->i", V.T, Lam, V)        # q_t's curvature along each eigen-direction
        a_new = np.where(keep, a, a_cur)
        Lstar = (V * a_new) @ V.T; hstar = g                 # target natural parameters (precision, precision x location)
        h_t = Lam @ mu
        # damped natural-parameter step, largest alpha passing the reuse-ESS and ELBO tests (no target calls)
        def elbo(mu_, Lp_, lz_):
            w_, lw_ = is_weights(mu_, Lp_, lz_); r = YY - (_logphi(ZZ, mu_, Lp_) - lz_)
            m_ = np.sum(w_ * r); se_ = np.sqrt(np.sum(w_ * (r - m_) ** 2) / max(1.0 / np.sum(w_ * w_), 1.0)); return m_, se_, 1.0 / np.sum(w_ * w_)
        e0, se0, _ = elbo(mu, Lp, lz); best = None
        for k in range(12):
            al = 0.5 ** k; Lam_a = (1 - al) * Lam + al * Lstar; Lam_a = 0.5 * (Lam_a + Lam_a.T)
            try: Lp_a = np.linalg.cholesky(Lam_a)
            except np.linalg.LinAlgError: continue
            mu_a = np.linalg.solve(Lam_a, (1 - al) * h_t + al * hstar); lz_a = _logZ(mu_a, Lp_a, inbox, rng)
            if not np.isfinite(lz_a) or lz_a < np.log(zmin): continue
            e_a, se_a, ess_a = elbo(mu_a, Lp_a, lz_a)
            if ess_a >= P and e_a >= e0 - 2 * np.sqrt(se0 ** 2 + se_a ** 2):
                best = (al, mu_a, Lam_a, e_a, ess_a, lz_a); break
        if best is None:
            hist.append(dict(it=it, calls=calls, stop="no feasible step", elbo=e0, ess_reuse=ess0)); break
        al, mu_n, Lam_n, e_n, ess_n, lz_n = best
        # KL(q_new || q_t) of the untruncated Gaussians, per dimension (convergence monitor)
        Sn = np.linalg.inv(Lam_n); dm = mu_n - mu
        kl = 0.5 * (np.trace(Lam @ Sn) + dm @ Lam @ dm - d + np.linalg.slogdet(Lam)[1] * -1 + np.linalg.slogdet(Lam_n)[1] * 1) / d
        kl = 0.5 * (np.trace(Lam @ Sn) + dm @ Lam @ dm - d - np.linalg.slogdet(Lam)[1] + np.linalg.slogdet(Lam_n)[1]) / d
        h_ = dict(it=it, calls=calls, alpha=al, elbo=float(e_n), elbo_prev=float(e0), ess_reuse=float(ess_n), logZ=float(lz_n), kl_per_d=float(kl),
                  n_keep_curv=int(keep.sum()), fit_rmse=float(np.sqrt(np.average(resid ** 2, weights=w))), step_loc=float(np.linalg.norm(dm)))
        hist.append(h_)
        if verbose: log("  EL2O-BOX " + " ".join(f"{k_} {v:.4g}" if isinstance(v, float) else f"{k_} {v}" for k_, v in h_.items()))
        mu, Lam = mu_n, Lam_n
        if kl < tol and al == 1.0: conv = True; break
    Lp = np.linalg.cholesky(Lam); Zq, lz = _draw_trunc(20000, mu, Lp, inbox, rng)
    Xq = xof(Zq); cov = L0 @ np.linalg.inv(Lam) @ L0.T
    return dict(mu=xof(mu[None])[0], cov=0.5 * (cov + cov.T), logZ=lz, samples=Xq, mean_q=Xq.mean(0), cov_q=np.cov(Xq.T), calls=calls,
                conv=conv, hist=hist, AX=np.concatenate([xof(p["Z"]) for p in POOL]) if POOL else np.zeros((0, d)),
                AY=np.concatenate([p["y"] for p in POOL]) if POOL else np.zeros(0))


def el2o_box_tr(lp_batch, x0, L0, lo, hi, n_mult=1.5, max_iter=20, tol=0.01, sig=3.0, reuse_last=4, zmin=1e-3, n_mc=20000, rng=None,
                verbose=True, log=print, exact=False):
    """2026-10-29 (sec. 163) boundary-aware EL2O, trust region on FRESH draws (replaces el2o_box's reuse-ESS line search).
    Iteration: fit f^ = c + g.z - 1/2 z'Az under q_t (importance-weighted pool whose newest batch is a fresh q_t sample -> ESS >= n);
    target natural parameters as el2o_box; candidate q_c = eta_t + a (eta* - eta_t) at the trust radius a.
    predicted gain  dP = ELBO_f^(q_c) - ELBO_f^(q_t)   (Monte Carlo with the FITTED model only; truncated normalisation included; free)
    actual gain     dA = ELBO_f(q_c) - ELBO_f(q_t)     (a fresh batch at q_c -- also the next fit's data -- vs q_t's fresh batch)
    rho = dA / dP: accept if rho >= .25 (radius x2 if rho > .75 and the step was at the radius, max 1), else radius / 4 -- the tr_opt rules.
    ELBO_f(q) = E_q[f - log phi] + log Z (q truncated: log q = log phi - log Z on B).  Converged: accepted full step with KL/d < tol."""
    rng = rng or np.random.default_rng(0); d = len(x0); P = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P))
    L0 = np.asarray(L0, float); x0 = np.asarray(x0, float)
    xof = lambda Z: x0 + Z @ L0.T
    inbox = lambda Z: np.all((xof(Z) > lo) & (xof(Z) < hi), 1)
    iu = np.triu_indices(d)
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2; return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    START = [None]                                      # exact sampler: chains continue from the latest in-box draws
    def xgauss(mu_, Lp_):                                # z-space N(mu, (Lp Lp')^-1) -> x-space (mean, cov)
        Si = np.linalg.inv(Lp_ @ Lp_.T); return x0 + L0 @ mu_, L0 @ Si @ L0.T
    def draw(m_, mu_, Lp_):
        if not exact: return _draw_trunc(m_, mu_, Lp_, inbox, rng)
        from tmvn import tmvn_hmc, ghk_logZ
        mx, Sx = xgauss(mu_, Lp_); Sx = 0.5 * (Sx + Sx.T); nch = min(m_, 2048); keep = int(np.ceil(m_ / nch))
        X0 = START[0][rng.choice(len(START[0]), nch, replace=len(START[0]) < nch)]
        H = tmvn_hmc(mx, Sx, lo, hi, X0, 10 + keep, rng=rng)[10:].reshape(-1, d)[:m_]
        return np.linalg.solve(L0, (H - x0).T).T, ghk_logZ(mx, Sx, lo, hi, rng=rng)
    def batch(mu_, Lp_, m_):
        Z_, lz_ = draw(m_, mu_, Lp_)
        if exact and len(Z_): START[0] = xof(Z_)
        return Z_, lz_
    def elbo_true(Z_, y_, mu_, Lp_, lz_):
        r = y_ - (_logphi(Z_, mu_, Lp_) - lz_); ok = np.isfinite(r); return float(r[ok].mean()), float(r[ok].std() / np.sqrt(ok.sum()))
    mu = np.zeros(d); Lam = np.eye(d); Lp = np.eye(d); calls = 0; hist = []; POOL = []; conv = False; rad = 1.0
    if exact: START[0] = xof(_draw_trunc(4096, mu, Lp, inbox, rng)[0])      # the start q (Laplace) has a usable in-box fraction
    Zt, lzt = batch(mu, Lp, n); yt = lp_batch(xof(Zt)); calls += len(Zt)
    POOL.append(dict(Z=Zt, y=yt, mu=mu.copy(), Lp=Lp.copy(), lz=lzt, n=len(Zt)))
    for it in range(max_iter):
        e_t, se_t = elbo_true(Zt, yt, mu, Lp, lzt)
        ZZ = np.concatenate([p["Z"] for p in POOL]); YY = np.concatenate([p["y"] for p in POOL]); ok = np.isfinite(YY); ZZ, YY = ZZ[ok], YY[ok]
        ntot = len(YY)
        lmix = np.logaddexp.reduce(np.stack([_logphi(ZZ, p["mu"], p["Lp"]) - p["lz"] + np.log(p["n"]) for p in POOL]), 0) - np.log(sum(p["n"] for p in POOL))
        lw = _logphi(ZZ, mu, Lp) - lzt - lmix; w = np.exp(lw - lw.max()); w /= w.sum(); ess_fit = 1 / np.sum(w * w)
        F = feats(ZZ); sw = np.sqrt(w * len(w)); sol = np.linalg.lstsq(F * sw[:, None], YY * sw, rcond=None)[0]
        g = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T; c0 = sol[0]
        resid = YY - F @ sol; s2 = np.sum(w * len(w) * resid ** 2) / max(len(w) - P, 1.0)
        a, V = np.linalg.eigh(A); Fw = F * sw[:, None]
        Ci = np.linalg.pinv(Fw.T @ Fw)[d + 1:, d + 1:]; Cm = V[iu[0]] * V[iu[1]]; Cm[iu[0] != iu[1]] *= 2
        se = np.sqrt(np.maximum(s2 * np.einsum("pi,pq,qi->i", Cm, Ci, Cm), 0)) + 1e-300
        keep = a > sig * se; a_cur = np.einsum("ij,jk,ki->i", V.T, Lam, V)
        Lstar = (V * np.where(keep, a, a_cur)) @ V.T; h_t = Lam @ mu
        fhat = lambda Z_: c0 + Z_ @ g - 0.5 * np.einsum("ni,ij,nj->n", Z_, A, Z_)
        def elbo_model(mu_, Lp_):
            Z_, lz_ = draw(n_mc, mu_, Lp_)
            return float(np.mean(fhat(Z_) - (_logphi(Z_, mu_, Lp_) - lz_))) if len(Z_) == n_mc else -np.inf
        em_t = elbo_model(mu, Lp)
        # candidate at the trust radius (shrink without calls if infeasible: non-PD or in-box prob < zmin)
        cand = None; a_try = rad
        while a_try > 1e-4:
            Lam_c = 0.5 * ((1 - a_try) * Lam + a_try * Lstar + ((1 - a_try) * Lam + a_try * Lstar).T)
            try:
                Lp_c = np.linalg.cholesky(Lam_c); mu_c = np.linalg.solve(Lam_c, (1 - a_try) * h_t + a_try * g)
                if exact or _logZ(mu_c, Lp_c, inbox, rng) >= np.log(zmin): cand = (mu_c, Lam_c, Lp_c); break
            except np.linalg.LinAlgError:
                pass
            a_try /= 4
        if cand is None:
            hist.append(dict(it=it, calls=calls, stop="no feasible candidate")); break
        mu_c, Lam_c, Lp_c = cand; dP = elbo_model(mu_c, Lp_c) - em_t
        Zc, lzc = batch(mu_c, Lp_c, n)
        if len(Zc) < n: hist.append(dict(it=it, calls=calls, stop="sampling")); break
        yc = lp_batch(xof(Zc)); calls += len(Zc); POOL.append(dict(Z=Zc, y=yc, mu=mu_c.copy(), Lp=Lp_c.copy(), lz=lzc, n=len(Zc))); POOL = POOL[-reuse_last:]
        e_c, se_c = elbo_true(Zc, yc, mu_c, Lp_c, lzc); dA = e_c - e_t
        rho = dA / dP if dP > 0 else (1.0 if dA >= 0 else -1.0)
        Sn = np.linalg.inv(Lam_c); dm = mu_c - mu
        kl = 0.5 * (np.trace(Lam @ Sn) + dm @ Lam @ dm - d - np.linalg.slogdet(Lam)[1] + np.linalg.slogdet(Lam_c)[1]) / d
        acc = rho >= 0.25
        h_ = dict(it=it, calls=calls, radius=a_try, pred_gain=float(dP), act_gain=float(dA), se=float(np.hypot(se_t, se_c)), rho=float(rho), accepted=bool(acc),
                  elbo=float(e_c if acc else e_t), logZ=float(lzc), kl_per_d=float(kl), ess_fit=float(ess_fit), n_keep_curv=int(keep.sum()),
                  fit_rmse=float(np.sqrt(np.average(resid ** 2, weights=w))), step_loc=float(np.linalg.norm(dm)))
        hist.append(h_)
        if verbose: log("  EL2O-BOX-TR " + " ".join(f"{k_} {v:.4g}" if isinstance(v, float) else f"{k_} {v}" for k_, v in h_.items()))
        if acc:
            mu, Lam, Lp, Zt, yt, lzt = mu_c, Lam_c, Lp_c, Zc, yc, lzc
            if rho > 0.75 and a_try >= rad: rad = min(1.0, 2 * rad)
            if kl < tol and a_try >= 1.0: conv = True; break
        else:
            rad = a_try / 4
    Zq, lz = draw(20000, mu, Lp); Xq = xof(Zq); cov = L0 @ np.linalg.inv(Lam) @ L0.T
    return dict(mu=xof(mu[None])[0], cov=0.5 * (cov + cov.T), logZ=lz, samples=Xq, mean_q=Xq.mean(0), cov_q=np.cov(Xq.T), calls=calls,
                conv=conv, hist=hist, AX=np.concatenate([xof(p["Z"]) for p in POOL]), AY=np.concatenate([p["y"] for p in POOL]))


def _ls_quad(F, y, d):
    """2026-10-29 (sec. 163) least squares for the whitened quadratic features: normal equations + Cholesky (F'F is well conditioned in
    q_t's whitened frame: cond(F, column-scaled) ~1e2 -> coefficients equal to gelsd/SVD to 4e-13; 12x faster at 4 threads), QR fallback.
    Returns (sol, Cqq_apply): Cqq_apply(C) = diag(C' [(F'F)^-1]_QQ C) for the curvature standard errors (no pinv / SVD)."""
    import scipy.linalg as sla
    P = F.shape[1]; G = F.T @ F
    try:
        cf = sla.cho_factor(G, lower=True, check_finite=False); sol = sla.cho_solve(cf, F.T @ y, check_finite=False)
        solve = lambda R: sla.cho_solve(cf, R, check_finite=False)
    except np.linalg.LinAlgError:
        sol = sla.lstsq(F, y, lapack_driver="gelsy", check_finite=False)[0]; Gi = np.linalg.pinv(G); solve = lambda R: Gi @ R
    def Cqq_apply(C):
        R = np.zeros((P, C.shape[1])); R[d + 1:] = C; return np.sum(R * solve(R), 0)
    return sol, Cqq_apply


def el2o_simple(lp_batch, x0, L0, lo, hi, n_mult=1.5, max_iter=20, tol=0.01, sig=3.0, rng=None, verbose=True, log=print, X_start=None, names=None):
    """2026-10-29 (sec. 163) EL2O as in Seljak & Yu (2019) with the prior box: minimise min_C E_q[(log p - log q - C)^2] by the fixed point
    'draw from q_t, least-squares fit a quadratic to log p, q_{t+1} = its Gaussian'.  q = N(mu, S) restricted to B; log Z is constant on B and
    is absorbed in C (no normalisation estimate).  Draws: exact HMC for the truncated Gaussian (tmvn_hmc; rejection-free at any in-box mass).
    Fresh draws only, unweighted fit.  Update in the eigenbasis of the fitted curvature A (q_t-whitened): resolved positive eigenvalues
    (a > sig * se) set curvature AND location (vertex) along their eigenvector; the others keep q_t's curvature and location there.
    Stop: KL(q_{t+1} || q_t) / d < tol.  Returns the untruncated location/cov, draws of the truncated q, calls, per-iteration history."""
    from tmvn import tmvn_hmc
    import time as _t
    rng = rng or np.random.default_rng(0); d = len(x0); P = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P))
    m = np.asarray(x0, float).copy(); S = np.asarray(L0, float) @ np.asarray(L0, float).T
    START = np.asarray(X_start) if X_start is not None else None
    if START is None:                                         # feasible chain starts: rejection from the start q (Laplace: usable in-box mass)
        Lq = np.linalg.cholesky(S); Xs = m + rng.normal(size=(40 * 2048, d)) @ Lq.T; START = Xs[np.all((Xs > lo) & (Xs < hi), 1)][:2048]
    iu = np.triu_indices(d); calls = 0; hist = []; conv = False; t_samp = t_fit = 0.0; PREV = None; AXs, AYs = [], []
    names = names or [f"x{i}" for i in range(d)]
    def qpred(Xn, m_, Lq_, sol_):                             # a previous fit's prediction of log p at new points (held-out residual)
        Zn = np.linalg.solve(Lq_, (Xn - m_).T).T; Qn = Zn[:, iu[0]] * Zn[:, iu[1]]; Qn[:, iu[0] != iu[1]] *= 2
        return np.c_[np.ones(len(Zn)), Zn, -0.5 * Qn] @ sol_
    for it in range(max_iter):
        t0 = _t.time(); nch = min(n, 2048); keep = int(np.ceil(n / nch))
        H = tmvn_hmc(m, 0.5 * (S + S.T), lo, hi, START[rng.choice(len(START), nch, replace=len(START) < nch)], 10 + keep, rng=rng)
        X = H[10:].reshape(-1, d)[:n]; START = X; t_samp += _t.time() - t0
        y = lp_batch(X); calls += len(X); ok = np.isfinite(y); X, y = X[ok], y[ok]; AXs.append(X); AYs.append(y)
        if PREV is not None:                                  # held-out: last iteration's quadratic on THIS iteration's fresh draws
            r_ = y - qpred(X, *PREV); r_ = r_ - r_.mean(); ho = float(np.sqrt(np.mean(r_ ** 2)))   # the constant C is free in EL2O
        else:
            ho = float("nan")
        t0 = _t.time(); Lq = np.linalg.cholesky(S); Z = np.linalg.solve(Lq, (X - m).T).T        # q_t-whitened coordinates
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2; F = np.c_[np.ones(len(Z)), Z, -0.5 * Q]
        sol, Cqq = _ls_quad(F, y, d); g = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T
        resid = y - F @ sol; s2 = resid @ resid / max(len(y) - P, 1)
        a, V = np.linalg.eigh(A)
        Cm = V[iu[0]] * V[iu[1]]; Cm[iu[0] != iu[1]] *= 2
        se = np.sqrt(np.maximum(s2 * Cqq(Cm), 0)) + 1e-300
        res = a > sig * se                                    # resolved positive curvature
        gV = V.T @ g                                          # linear coefficients along the eigenvectors (z-frame of q_t: q_t = N(0, I))
        a_new = np.where(res, a, 1.0); loc_new = np.where(res, gV / np.where(res, a, 1.0), 0.0)   # unresolved: q_t (curvature 1, location 0)
        mz = V @ loc_new; Sz = (V / a_new) @ V.T              # q_{t+1} in q_t's whitened frame
        m_new = m + Lq @ mz; S_new = Lq @ Sz @ Lq.T; S_new = 0.5 * (S_new + S_new.T); t_fit += _t.time() - t0
        kl = 0.5 * (np.sum(1 / a_new) + mz @ mz - d + np.sum(np.log(a_new))) / d     # KL(q_t || q_{t+1}) in q_t's frame, per dim
        sdo = np.sqrt(np.diag(S)); shift = (m_new - m) / sdo; o_ = np.argsort(-np.abs(shift))[:3]
        unres = []
        for j in np.nonzero(~res)[0]:                         # which parameters an unresolved eigen-direction loads on (x-space, in q_t sd)
            vx = (Lq @ V[:, j]) / sdo; t3 = np.argsort(-np.abs(vx))[:3]
            unres.append(f"a={a[j]:+.3g}(se {se[j]:.2g}):" + ",".join(f"{names[k]}{vx[k]:+.2f}" for k in t3))
        h = dict(it=it, calls=calls, n_resolved=int(res.sum()), n_unresolved=int((~res).sum()), kl_per_d=float(kl), step_whitened=float(np.linalg.norm(mz)),
                 fit_rmse=float(np.sqrt(s2)), heldout_rmse=ho, a_min=float(a.min()), a_max=float(a.max()),
                 cov_eig_new_vs_old=f"{1 / a_new.max():.3g}..{1 / a_new.min():.3g}",
                 top_location_shifts=",".join(f"{names[k]}{shift[k]:+.2f}sd" for k in o_), unresolved=";".join(unres) or "-",
                 t_samp=round(t_samp, 1), t_fit=round(t_fit, 1))
        PREV = (m.copy(), Lq.copy(), sol.copy())
        hist.append(h)
        if verbose: log("  EL2O " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()))
        m, S = m_new, S_new
        if kl < tol: conv = True; break
    H = tmvn_hmc(m, S, lo, hi, START[rng.choice(len(START), 2048)], 15, rng=rng); Xq = H[5:].reshape(-1, d)
    return dict(mu=m, cov=S, samples=Xq, mean_q=Xq.mean(0), cov_q=np.cov(Xq.T), calls=calls, conv=conv, hist=hist, t_samp=t_samp, t_fit=t_fit,
                AX=np.concatenate(AXs) if AXs else np.zeros((0, d)), AY=np.concatenate(AYs) if AYs else np.zeros(0))


def el2o_simple_tr(lp_batch, x0, L0, lo, hi, n_mult=1.5, max_iter=12, tol=0.01, sig=3.0, n_mc=20000, rng=None, verbose=True, log=print,
                   X_start=None, names=None):
    """2026-10-29 (sec. 163) el2o_simple + a trust region on the EL2O LOSS itself (the undamped fixed point oscillated on a non-Gaussian
    90-d synthetic target: held-out residuals 7-11 nats).
    Loss at a fixed q: L(q) = min_C E_q[(f - log q - C)^2] = Var_q(f - log phi_q)  (log Z is constant on the box: cancels; no normalisation).
    Per iteration: fit f^ on q_t's fresh batch B_t -> fitted Gaussian q* (resolved-curvature subspace, as el2o_simple); candidate
    q_c(a) = natural-parameter interpolation q_t -> q* at radius a (PD by convexity).
      predicted reduction  P = Var_{q_t}(f^ - log phi_t) - Var_{q_c}(f^ - log phi_c)   (large Monte Carlo draws, model only: free)
      actual reduction     A = Var_{B_t}(f - log phi_t) - Var_{B_c}(f - log phi_c)     (B_t from q_t, B_c FRESH from q_c: neither term uses the
                                                                                     fit, each batch is drawn from the q it scores -> unbiased)
      s.e.(A) from the fourth moments of both batches.
    Stop (converged) if P < 2 sqrt(2) s.e.(Var on B_t): the model predicts no improvement resolvable with n draws.
    Accept iff A >= .25 P and A > 2 s.e.(A); radius x2 if rho = A/P > .75 at the radius (<= 1), x1/4 on rejection (same fit, no refit).
    The accepted candidate's batch B_c is the next fit's data (accepted steps cost no extra calls)."""
    from tmvn import tmvn_hmc
    import time as _t
    rng = rng or np.random.default_rng(0); d = len(x0); P_ = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P_))
    names = names or [f"x{i}" for i in range(d)]; iu = np.triu_indices(d)
    m = np.asarray(x0, float).copy(); S = np.asarray(L0, float) @ np.asarray(L0, float).T; S = 0.5 * (S + S.T)
    START = np.asarray(X_start) if X_start is not None else None
    if START is None:
        Lq = np.linalg.cholesky(S); Xs = m + rng.normal(size=(40 * 2048, d)) @ Lq.T; START = Xs[np.all((Xs > lo) & (Xs < hi), 1)][:2048]
    T_S = [0.0]
    def draw(m_, S_, k):
        t0 = _t.time(); nch = min(k, 2048); kk = int(np.ceil(k / nch)); st = START[rng.choice(len(START), nch, replace=len(START) < nch)]
        H = tmvn_hmc(m_, 0.5 * (S_ + S_.T), lo, hi, st, 10 + kk, rng=rng); T_S[0] += _t.time() - t0; return H[10:].reshape(-1, d)[:k]
    def logphi(X, m_, S_):
        L_ = np.linalg.cholesky(S_); r = np.linalg.solve(L_, (X - m_).T); return -0.5 * np.sum(r * r, 0)
    def var_se(r):
        r = r[np.isfinite(r)]; c = r - r.mean(); v = np.mean(c ** 2); m4 = np.mean(c ** 4); return float(v), float(np.sqrt(max(m4 - v * v, 0) / len(r)))
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, iu[0] != iu[1]] *= 2; return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    calls = 0; hist = []; conv = False; t_fit = 0.0; rad = 1.0; AXs, AYs = [], []
    Xt = draw(m, S, n); yt = lp_batch(Xt); calls += len(Xt); okt = np.isfinite(yt); Xt, yt = Xt[okt], yt[okt]; AXs.append(Xt); AYs.append(yt); START = Xt
    refit = True
    for it in range(max_iter):
        Lq = np.linalg.cholesky(S)
        if refit:
            t0 = _t.time(); Z = np.linalg.solve(Lq, (Xt - m).T).T; F = feats(Z)
            sol, Cqq = _ls_quad(F, yt, d); g = sol[1:d + 1]; A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T
            resid = yt - F @ sol; s2 = resid @ resid / max(len(yt) - P_, 1); a, V = np.linalg.eigh(A)
            Cm = V[iu[0]] * V[iu[1]]; Cm[iu[0] != iu[1]] *= 2
            se = np.sqrt(np.maximum(s2 * Cqq(Cm), 0)) + 1e-300; res = a > sig * se
            a_new = np.where(res, a, 1.0); loc_new = np.where(res, (V.T @ g) / np.where(res, a, 1.0), 0.0)
            Lam_s = (V * a_new) @ V.T; h_s = (V * a_new) @ loc_new          # target natural parameters in q_t's whitened frame (q_t: I, 0)
            fhat = lambda X_, m_=m.copy(), Lq_=Lq.copy(), sol_=sol.copy(): feats(np.linalg.solve(Lq_, (X_ - m_).T).T) @ sol_
            Xm_t = draw(m, S, n_mc); Lm_t, _ = var_se(fhat(Xm_t) - logphi(Xm_t, m, S))
            La_t, se_t = var_se(yt - logphi(Xt, m, S)); t_fit += _t.time() - t0
            unres = []
            sdo = np.sqrt(np.diag(S))
            for j in np.nonzero(~res)[0]:
                vx = (Lq @ V[:, j]) / sdo; t3 = np.argsort(-np.abs(vx))[:3]; unres.append(f"a={a[j]:+.3g}(se {se[j]:.2g}):" + ",".join(f"{names[k]}{vx[k]:+.2f}" for k in t3))
        Lam_c = (1 - rad) * np.eye(d) + rad * Lam_s; Lam_c = 0.5 * (Lam_c + Lam_c.T); mz = np.linalg.solve(Lam_c, rad * h_s)
        m_c = m + Lq @ mz; S_c = Lq @ np.linalg.inv(Lam_c) @ Lq.T; S_c = 0.5 * (S_c + S_c.T)
        Xm_c = draw(m_c, S_c, n_mc); Lm_c, _ = var_se(fhat(Xm_c) - logphi(Xm_c, m_c, S_c)); pred = Lm_t - Lm_c
        aw = np.linalg.eigvalsh(Lam_c); kl = 0.5 * (np.sum(1 / aw) + mz @ Lam_c @ mz - d + np.sum(np.log(aw))) / d
        h = dict(it=it, calls=calls, radius=rad, loss_t=La_t, se_t=se_t, pred=float(pred), n_resolved=int(res.sum()), n_unresolved=int((~res).sum()),
                 fit_rmse=float(np.sqrt(s2)), kl_per_d=float(kl), unresolved=";".join(unres) or "-")
        if pred < 2 * np.sqrt(2) * se_t:
            h.update(decision="converged (predicted reduction below MC resolution)"); hist.append(h); conv = True
            if verbose: log("  EL2O-TR " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()))
            break
        Xc = draw(m_c, S_c, n); yc = lp_batch(Xc); calls += len(Xc); okc = np.isfinite(yc); Xc, yc = Xc[okc], yc[okc]; AXs.append(Xc); AYs.append(yc)
        La_c, se_c = var_se(yc - logphi(Xc, m_c, S_c)); act = La_t - La_c; se_a = float(np.hypot(se_t, se_c)); rho = act / pred
        heldout = float(np.sqrt(var_se(yc - fhat(Xc))[0]))       # the fit's residual sd on the fresh candidate batch (C free)
        acc = act >= 0.25 * pred and act > 2 * se_a
        sdo = np.sqrt(np.diag(S)); shift = (m_c - m) / sdo; o_ = np.argsort(-np.abs(shift))[:3]; ce = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(S), np.linalg.solve(np.linalg.cholesky(S), S_c).T))
        h.update(calls=calls, loss_c=La_c, act=float(act), se_act=se_a, rho=float(rho), heldout_rmse=heldout, accepted=bool(acc),
                 top_location_shifts=",".join(f"{names[k]}{shift[k]:+.2f}sd" for k in o_), cov_eig_c_vs_t=f"{ce.min():.3g}..{ce.max():.3g}",
                 t_samp=round(T_S[0], 1), t_fit=round(t_fit, 1))
        hist.append(h)
        if verbose: log("  EL2O-TR " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()))
        if acc:
            m, S, Xt, yt = m_c, S_c, Xc, yc; START = Xc; refit = True
            if rho > 0.75: rad = min(1.0, 2 * rad)
            if kl < tol and h["radius"] >= 1.0: conv = True; break
        else:
            rad = rad / 4; refit = False
    Xq = draw(m, S, 20000)
    return dict(mu=m, cov=S, samples=Xq, mean_q=Xq.mean(0), cov_q=np.cov(Xq.T), calls=calls, conv=conv, hist=hist, t_samp=T_S[0], t_fit=t_fit,
                AX=np.concatenate(AXs), AY=np.concatenate(AYs))


def el2o_broaden(lp_batch, m, S, Xt, yt, lo, hi, max_batches=3, sig=3.0, n_mult=1.5, n_mc=20000, rng=None, verbose=True, log=print, names=None):
    """2026-10-29 (sec. 164) broaden-and-refit for EL2O directions whose curvature the q-measure fit cannot resolve.
    q  = N(m, S) on the box: the FITTED Gaussian (the output).  r = the SAMPLING / FITTING measure: in q_t's whitened frame
         r = N(0, I + sum_u (k_u^2 - 1) v_u v_u') on the box -- identical to q_t except along the unresolved eigen-directions v_u.
    Fitting objective: f^ = argmin E_r[(f - quadratic)^2] (ordinary LS on draws from r); r = q_t is exactly EL2O; r differs ONLY along U.
    Update: q's curvature / location from f^ in the resolved subspace (as el2o_simple_tr): q's width along u is 1/sqrt(a_u), never k_u.
    Broadening from the measured uncertainty: a_hi,u = max(a_u, 0) + sig se_u is the largest curvature the data allow -> the posterior is
    at least 1/sqrt(a_hi,u) wide along u -> k_u = max(1, 1/sqrt(a_hi,u)); se shrinks ~ 1/k^2 at the next fit, so k grows only if still
    unresolved.  Acceptance: the EL2O-loss trust region on a FRESH q_c batch (A >= .25 P, A > 2 s.e.).  Budget: max_batches r-batches.
    Xt, yt: q_t's own fresh batch (log p paid) -- the starting fit and the trust region's baseline.  Each round costs 2 batches (r, q_c)."""
    from tmvn import tmvn_hmc
    import time as _t
    rng = rng or np.random.default_rng(0); d = len(m); P_ = 1 + d + d * (d + 1) // 2; n = int(np.ceil(n_mult * P_)); iu = np.triu_indices(d)
    off = iu[0] != iu[1]; names = names or [f"x{i}" for i in range(d)]
    def feats(Z):
        Q = Z[:, iu[0]] * Z[:, iu[1]]; Q[:, off] *= 2; return np.c_[np.ones(len(Z)), Z, -0.5 * Q]
    def logphi(X, m_, S_):
        L_ = np.linalg.cholesky(S_); r_ = np.linalg.solve(L_, (X - m_).T); return -0.5 * np.sum(r_ * r_, 0)
    def var_se(r_):
        r_ = r_[np.isfinite(r_)]; c = r_ - r_.mean(); v = np.mean(c ** 2); return float(v), float(np.sqrt(max(np.mean(c ** 4) - v * v, 0) / len(r_)))
    START = [np.asarray(Xt)]
    def draw(m_, S_, k):
        nch = min(k, 2048); kk = int(np.ceil(k / nch)); st = START[0][rng.choice(len(START[0]), nch, replace=len(START[0]) < nch)]
        return tmvn_hmc(m_, 0.5 * (S_ + S_.T), lo, hi, st, 10 + kk, rng=rng)[10:].reshape(-1, d)[:k]
    def fit(X, y, m_, Lq_):
        Z = np.linalg.solve(Lq_, (X - m_).T).T; F = feats(Z); sol, Cqq = _ls_quad(F, y, d)
        A = np.zeros((d, d)); A[iu] = sol[d + 1:]; A = A + np.triu(A, 1).T; r_ = y - F @ sol; s2 = r_ @ r_ / max(len(y) - P_, 1)
        a, V = np.linalg.eigh(A); Cm = V[iu[0]] * V[iu[1]]; Cm[off] *= 2; se = np.sqrt(np.maximum(s2 * Cqq(Cm), 0)) + 1e-300
        return sol, a, V, se, float(np.sqrt(s2))
    calls = 0; hist = []; Lq = np.linalg.cholesky(S)
    sol, a, V, se, rm = fit(Xt, yt, m, Lq); res = a > sig * se
    hist.append(dict(stage="q_t fit", n_unresolved=int((~res).sum()), fit_rmse=rm))
    if verbose: log(f"  BROADEN start: q_t fit {int((~res).sum())} unresolved, rmse {rm:.3f}")
    for b in range(max_batches):
        if res.all(): break
        u = np.nonzero(~res)[0]; ahi = np.maximum(a[u], 0) + sig * se[u]; k = np.maximum(1.0, 1 / np.sqrt(ahi))
        Sr_z = np.eye(d) + (V[:, u] * (k ** 2 - 1)) @ V[:, u].T; Sr = Lq @ Sr_z @ Lq.T                  # r in x-space
        Xr = draw(m, Sr, n); yr = lp_batch(Xr); calls += len(Xr); ok = np.isfinite(yr); Xr, yr = Xr[ok], yr[ok]; START[0] = Xr
        sol_r, a_r, V_r, se_r, rm_r = fit(Xr, yr, m, Lq)                                                  # fitted under r, in q_t's frame
        res_r = a_r > sig * se_r
        # candidate q_c (full step in the resolved subspace of the r-fit; the r-fit's unresolved directions keep q_t)
        a_new = np.where(res_r, a_r, 1.0); loc_new = np.where(res_r, (V_r.T @ sol_r[1:d + 1]) / np.where(res_r, a_r, 1.0), 0.0)
        rad = 1.0; acc = False; tries = 0
        fhat = lambda X_: feats(np.linalg.solve(Lq, (X_ - m).T).T) @ sol_r
        Xm_t = draw(m, S, n_mc); Lm_t, _ = var_se(fhat(Xm_t) - logphi(Xm_t, m, S)); La_t, se_t = var_se(yt - logphi(Xt, m, S))
        while not acc and tries < 2 and rad > 1e-3:                     # <= 2 candidate batches per r-batch
            Lam_c = (1 - rad) * np.eye(d) + rad * (V_r * a_new) @ V_r.T; Lam_c = 0.5 * (Lam_c + Lam_c.T)
            mz = np.linalg.solve(Lam_c, rad * (V_r * a_new) @ loc_new); m_c = m + Lq @ mz; S_c = Lq @ np.linalg.inv(Lam_c) @ Lq.T; S_c = 0.5 * (S_c + S_c.T)
            Xm_c = draw(m_c, S_c, n_mc); pred = Lm_t - var_se(fhat(Xm_c) - logphi(Xm_c, m_c, S_c))[0]
            if pred < 2 * np.sqrt(2) * se_t:
                hist.append(dict(stage=f"r-batch {b}", decision="no predicted gain", pred=pred)); break
            Xc = draw(m_c, S_c, n); yc = lp_batch(Xc); calls += len(Xc); okc = np.isfinite(yc); Xc, yc = Xc[okc], yc[okc]; tries += 1
            La_c, se_c = var_se(yc - logphi(Xc, m_c, S_c)); act = La_t - La_c; se_a = float(np.hypot(se_t, se_c))
            acc = act >= 0.25 * pred and act > 2 * se_a
            sdo = np.sqrt(np.diag(S)); wid = np.sqrt(np.diag(S_c)) / sdo; o_ = np.argsort(-np.abs(np.log(wid)))[:4]
            h = dict(stage=f"r-batch {b}", calls=calls, k_range=f"{k.min():.2f}..{k.max():.2f}", unresolved_q_fit=int(len(u)), unresolved_r_fit=int((~res_r).sum()),
                     r_fit_rmse=rm_r, radius=rad, loss_t=La_t, loss_c=La_c, pred=float(pred), act=float(act), se_act=se_a, accepted=bool(acc),
                     widest_changes=",".join(f"{names[i_]} x{wid[i_]:.2f}" for i_ in o_))
            hist.append(h)
            if verbose: log("  BROADEN " + " ".join(f"{k_} {v:.4g}" if isinstance(v, float) else f"{k_} {v}" for k_, v in h.items()))
            if acc:
                m, S, Xt, yt = m_c, S_c, Xc, yc; Lq = np.linalg.cholesky(S); START[0] = Xc
                sol, a, V, se, rm = fit(Xt, yt, m, Lq); res = a > sig * se
                hist.append(dict(stage="q_t fit", n_unresolved=int((~res).sum()), fit_rmse=rm))
                if verbose: log(f"  BROADEN accepted -> new q_t fit: {int((~res).sum())} unresolved, rmse {rm:.3f}")
            else:
                rad /= 4
        if not acc: break
    Xq = draw(m, S, 20000)
    return dict(mu=m, cov=S, samples=Xq, mean_q=Xq.mean(0), cov_q=np.cov(Xq.T), calls=calls, hist=hist, Xt=Xt, yt=yt)
