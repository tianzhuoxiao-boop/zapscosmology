"""Ensemble FD-BFGS -> EL2O initialisation, benchmarked against the direct black-box EL2O (el2o2.el2o_auto).
usage: python bfgs_init.py <bench> <seed> <out_prefix> [K=8] [comb=pooled|avgP|avgH|best] [direct=0; 1 = also direct EL2O for comparison; 2 = run both EL2O starts, keep the higher ELBO] [n_mult=1.5]
  1. K independent BFGS runs from dispersed starts (prior draws, or uniform in the box), central-FD gradients
     (2d calls, one batched evaluation), strong-Wolfe line search (Armijo fallback), H0 = diag(prior sd^2)/d (NOT Shanno-Phua: that
     leaves unexplored flat directions ~100x too narrow and fools the decrement stop; BFGS_H0=shanno to compare), curvature-skip updates (H stays PD).
     Stop: Newton decrement g'Hg/2 < 0.01 nat twice in a row, or no progress, or 20 d iterations.
  2. Converged runs within 2 nats of the best endpoint form the cluster; their inverse Hessians are combined
     (avgP = inverse of the mean precision, avgH = mean inverse Hessian, best = best run's H).  Endpoint spread is
     NOT used as a covariance.
  3. Every true evaluation (line-search points AND FD stencil points) is kept in <out>_bfgs_rows.npz.
  4. EL2O (el2o_fit2 with el2o_auto's options) from (best endpoint, chol(H_comb)).
  5. direct=1: el2o_auto from the usual start, same seed, for the matched comparison.
Quality is scored against truth (evaluation only, never counted).  Outputs: <out>_x0.npz (el2o_init format, EL2O rows
only), <out>_bfgs_rows.npz, one JSON summary line on stdout (+ <out>.json)."""
import sys, os, json, time, warnings, numpy as np
warnings.filterwarnings("ignore")
import bench_targets as BT
from scipy.optimize import line_search
from el2o2 import el2o_fit2, el2o_auto

name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
comb = sys.argv[5] if len(sys.argv) > 5 else "pooled"        # 2026-10-22 default: pooled-gradient curvature
direct = int(sys.argv[6]) if len(sys.argv) > 6 else 0        # 2026-10-22 default: BFGS -> EL2O only (2 = old two-start select)
n_mult = float(sys.argv[7]) if len(sys.argv) > 7 else 1.5
T = BT.build("bench:" + name, verbose=False); d, N = T.d, 64
NCALL = [0]
def lp_batch(X):
    X = np.atleast_2d(X); NCALL[0] += len(X); inb = np.all((X >= T.lo) & (X <= T.hi), 1)
    try:
        y = np.asarray(T._lp(X), float); assert y.shape == (len(X),)
    except Exception:
        y = np.array([T.logpost(x) for x in X])
    return np.where(inb & np.isfinite(y), y, -np.inf)

# ---- truth (evaluation only: calls made here are not counted)
if hasattr(T, "exact_draws"):
    XT = T.exact_draws(20000, 7)
elif os.path.exists(f"runs_bench/ref_{name}.npz"):
    XT = np.load(f"runs_bench/ref_{name}.npz")["X"][::31][:20000]
else:                                           # 2026-10-28: no reference chain (e.g. full-CMB target): quality logs vs the ref
    XT = np.asarray(T.prior_draws(20000, 7))    # distribution -- reporting only, never used by the init
    print(f"[init] no runs_bench/ref_{name}.npz: q= fields below are vs the yaml ref distribution, NOT a posterior", flush=True)
mt, St = XT.mean(0), np.cov(XT.T); Lt = np.linalg.cholesky(St); sdt = np.sqrt(np.diag(St)); Wt = np.linalg.inv(Lt)
def qual(mu, S):
    S = 0.5 * (S + S.T); ev = np.linalg.eigvalsh(Wt @ S @ Wt.T)
    if ev.min() <= 0:
        return dict(pd=False, dmu_max=float(np.max(np.abs(mu - mt) / sdt)), w_min=float(np.sign(ev.min()) * np.sqrt(abs(ev.min()))))
    kl = 0.5 * (np.trace(np.linalg.solve(S, St)) + (mu - mt) @ np.linalg.solve(S, mu - mt) - d
                + np.linalg.slogdet(S)[1] - np.linalg.slogdet(St)[1])
    return dict(pd=True, dmu_max=float(np.max(np.abs(mu - mt) / sdt)), w_min=float(np.sqrt(ev.min())),
                w_max=float(np.sqrt(ev.max())), kl_per_d=float(kl / d))

# ---- starts
box = float(T.hi[0]); rs = np.random.default_rng(seed + 31)
if hasattr(T, "ref_loc"):                       # 2026-10-26 cosmology (jl_*): the likelihood's own reference distribution (cobaya ref)
    D = T.prior_draws(20000, seed + 99); x0c, s0 = D.mean(0), D.std(0)
    draw = lambda n_: T.prior_draws(n_, seed + 1000 + int(rs.integers(1 << 30)))
elif np.isfinite(box):
    x0c, s0 = (T.lo + T.hi) / 2, (T.hi - T.lo) / 6
    draw = lambda n_: T.lo + (T.hi - T.lo) * rs.uniform(size=(n_, d))
else:
    D = T.prior_draws(20000, seed + 99); x0c, s0 = D.mean(0), D.std(0)
    draw = lambda n_: T.prior_draws(n_, seed + 1000 + int(rs.integers(1 << 30)))

ROWS_X, ROWS_Y, ROWS_KIND, ROWS_OPT = [], [], [], []
ROUNDS = [0]                                           # sequential likelihood rounds (one batched evaluation each)
LOCKSTEP = [None]                                      # 2026-10-28: concurrent runs share pool waves (pooled targets)
def ev(X, kind, k, store=True):
    ROUNDS[0] += 1; y = LOCKSTEP[0].eval(k, np.atleast_2d(X)) if LOCKSTEP[0] is not None else lp_batch(X)
    if not store: return y
    ROWS_X.append(np.atleast_2d(X)); ROWS_Y.append(y); ROWS_KIND.append(np.full(len(y), kind)); ROWS_OPT.append(np.full(len(y), k))
    return y

GRADS = []                                             # (run, x, grad log p) for every FD gradient (2026-10-22 reuse)
GRADL = []                                             # 2026-10-29: log p at each GRADS centre (nan if not paid); only the tr_opt path fills it
def fd_grad(x, h, k):
    g = _fd_grad(x, h, k); GRADS.append((k, x.copy(), g.copy(), h.copy())); return g
def _fd_grad(x, h, k):
    E = np.diag(h); Y = ev(np.concatenate([x + E, x - E]), 1, k)
    if not np.all(np.isfinite(Y)):                     # one-sided where the stencil leaves the support
        f0 = ev(x[None], 1, k)[0]; yp, ym = Y[:d], Y[d:]
        g = np.where(np.isfinite(yp) & np.isfinite(ym), (yp - ym) / (2 * h), np.where(np.isfinite(yp), (yp - f0) / h, (f0 - ym) / h))
        return np.where(np.isfinite(g), g, 0.0)
    return (Y[:d] - Y[d:]) / (2 * h)

C2 = float(os.environ.get("BFGS_C2", 0.9)); DEC_TOL = float(os.environ.get("BFGS_TOL", 0.01)); H0 = os.environ.get("BFGS_H0", "prior")
def bfgs(x, k, max_it=None, dec_tol=DEC_TOL, ls="wolfe"):
    """maximise log p.  Returns endpoint, its log p, H (inverse Hessian of -log p), status, per-run calls & wall."""
    t0, c0, r0 = time.time(), NCALL[0], ROUNDS[0]; max_it = max_it or 20 * d
    f = ev(x[None], 0, k)[0]; tries = 0
    while not np.isfinite(f) and tries < 50:
        x = draw(1)[0]; f = ev(x[None], 0, k)[0]; tries += 1
    h = 1e-4 * s0; g = fd_grad(x, h, k); H = np.diag(s0 ** 2) / d; first = True; ok_dec, it, status = 0, 0, "maxit"; gain = np.inf
    for it in range(max_it):
        p = H @ g; dec = 0.5 * g @ p                    # expected gain of a full quasi-Newton step (nats)
        if dec < dec_tol and gain < dec_tol:
            ok_dec += 1
            if ok_dec >= 2: status = "conv"; break
        else:
            ok_dec = 0
        if ls == "wolfe":                               # strong-Wolfe line search (scipy's, as in scipy BFGS); fd grads cached
            cache = {}
            def nf(z):
                v = ev(z[None], 0, k)[0]; return -v if np.isfinite(v) else 1e300
            def ng(z):
                kz = z.tobytes()
                if kz not in cache: cache[kz] = fd_grad(z, h, k)
                return -cache[kz]
            a, _, _, fnew, _, _ = line_search(nf, ng, x, p, gfk=-g, old_fval=-f, c2=C2, maxiter=20)
            if a is not None and np.isfinite(fnew) and fnew < 1e299:
                xn = x + a * p; fn = -fnew
                gn = cache.get(xn.tobytes()); gn = gn if gn is not None else fd_grad(xn, h, k)   # cache holds +grad log p
        if ls != "wolfe" or a is None or not np.isfinite(fnew) or fnew >= 1e299:   # fallback: Armijo backtracking
            a, fn = 1.0, -np.inf
            for _ in range(40):                         # Armijo backtracking (ascent on log p)
                xn = x + a * p; fn = ev(xn[None], 0, k)[0]
                if np.isfinite(fn) and fn >= f + 1e-4 * a * (g @ p): break
                a *= 0.5
            else:
                status = "linesearch"; break
            gn = fd_grad(xn, h, k)
        s, yv = xn - x, -(gn - g)          # y = change in grad of -log p
        sy = s @ yv
        if sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(yv):
            if first and H0 == "shanno":
                H = np.eye(d) * sy / (yv @ yv); first = False       # Shanno-Phua scaling of H0
            r = 1.0 / sy; V = np.eye(d) - r * np.outer(s, yv)
            H = V @ H @ V.T + r * np.outer(s, s)
        gain = fn - f; x, f, g = xn, fn, gn
        h = np.clip(1e-3 * np.sqrt(np.maximum(np.diag(H), 1e-300)), 1e-8 * (1 + np.abs(x)), s0)
    return dict(x=x, f=float(f), H=0.5 * (H + H.T), status=status, iters=it, dec=float(dec), calls=NCALL[0] - c0, rounds=ROUNDS[0] - r0,
                wall=time.time() - t0)

def bfgs_scaled(x, k, max_outer=20, inner_maxit=500):
    """2026-10-22 default engine (skban_d100: the unscaled loop failed in 24/24 runs -- far-field FD secant pairs drive
    cond(H) to 1e16 and the line search breaks; with exact gradients it needed ~2000 iterations).  Optimise in scaled
    variables x = xc + D u, D = diag(curvature)^-1/2 from the second differences of the SAME central-FD stencil (free:
    f(xc) is known), inner scipy BFGS (strong Wolfe) with central FD gradients in u (step 1e-3 scaled units), outer
    re-scaling at the inner result until a pass gains < 1 nat.  Returns H (inverse Hessian of -log p) in x-space."""
    from scipy.optimize import minimize
    t0, c0, r0 = time.time(), NCALL[0], ROUNDS[0]
    f = ev(x[None], 0, k)[0]; tries = 0
    while not np.isfinite(f) and tries < 50:
        x = draw(1)[0]; f = ev(x[None], 0, k)[0]; tries += 1
    xc, fc, h, status, tot_it, Hx = x.copy(), f, 1e-4 * s0, "maxit", 0, None
    for outer in range(max_outer):
        E = np.diag(h); Y = ev(np.concatenate([xc + E, xc - E]), 1, k)
        GRADS.append((k, xc.copy(), (Y[:d] - Y[d:]) / (2 * h), h.copy()))
        c = -(Y[:d] + Y[d:] - 2 * fc) / h ** 2
        D = np.where(np.isfinite(c) & (c > 0), 1 / np.sqrt(np.maximum(c, 1e-300)), s0)
        hu = 1e-3
        def fu(u):
            v = ev((xc + D * u)[None], 0, k)[0]; return -v if np.isfinite(v) else 1e300
        def gu(u):
            z = xc + D * u; Ez = np.diag(hu * D); Yz = ev(np.concatenate([z + Ez, z - Ez]), 1, k)
            gx = (Yz[:d] - Yz[d:]) / (2 * hu * D); GRADS.append((k, z.copy(), gx.copy(), hu * D)); return -(D * gx)
        r = minimize(fu, np.zeros(d), jac=gu, method="BFGS", options=dict(maxiter=inner_maxit, gtol=1e-5))
        tot_it += int(r.nit); xn = xc + D * r.x; fn = -float(r.fun)
        Hu = np.asarray(r.hess_inv); Hx = (D[:, None] * Hu) * D[None, :]
        gain = fn - fc; xc, fc = xn, fn
        h = np.minimum(1e-3 * D, s0)
        if gain < 1.0:
            status = "conv"; break
    return dict(x=xc, f=float(fc), H=0.5 * (Hx + Hx.T), status=status, iters=tot_it, dec=float(gain), calls=NCALL[0] - c0,
                rounds=ROUNDS[0] - r0, wall=time.time() - t0)

def newton_tr(x, k, max_it=int(os.environ.get("NEWTON_MAXIT", 60))):
    """2026-10-22 (BFGS_ENGINE=newton): trust-region Newton with a value-only central-FD Hessian.
    Hessian + gradient from ONE batched 4-point stencil (2 d^2 + 1 calls, one round; stencil rows are not kept in
    _bfgs_rows).  FD step per coordinate h_i = h_u sigma_i, sigma_i = |A_ii|^-1/2 from the previous Hessian (prior scale
    s0 at the first), h_u = clip((48 delta)^(1/4), 1e-3, 0.5) with delta = 1e-15 max(1, |log p|): balances the
    second-difference roundoff 4 delta / h_u^2 against the O(h_u^2) truncation (log p ~1e10 far from the mode needs
    h_u ~ .15, near the mode ~2e-3).  Step: trust region in the sigma-scaled metric, eigen-solve with Levenberg shift
    lambda >= max(0, -min eig) so the step fits the radius; accept iff actual / predicted gain > 1e-4; radius x 1/4 if
    the ratio < .25, x 2 if > .75 at the boundary; a rejected step reuses the Hessian (one call, one round).
    Stop: Newton decrement g'A^-1 g / 2 < DEC_TOL with A PD and last gain < DEC_TOL.  Returns H = A^-1 at the endpoint."""
    t0, c0, r0 = time.time(), NCALL[0], ROUNDS[0]
    f = ev(x[None], 0, k)[0]; tries = 0
    while not np.isfinite(f) and tries < 50:
        x = draw(1)[0]; f = ev(x[None], 0, k)[0]; tries += 1
    ii, jj = np.triu_indices(d, 1); I_ = np.eye(d); sig = np.array(s0, float) * np.ones(d)
    Delta, gain, status, dec, Hx = None, np.inf, "maxit", np.inf, None
    for it in range(1, max_it + 1):
        hu = float(np.clip((48e-15 * max(1.0, abs(f))) ** 0.25, 1e-3, 0.5)); h = hu * sig; E = h[:, None] * I_
        P = np.concatenate([x + E, x - E] + [x + E[ii] * a + E[jj] * b for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
        Y = ev(P, 1, k, store=False)
        if not np.all(np.isfinite(Y)):
            status = "stencil"; break
        yp, ym, c4 = Y[:d], Y[d:2 * d], Y[2 * d:].reshape(4, -1)
        g = (yp - ym) / (2 * h); A = np.diag(-(yp + ym - 2 * f) / h ** 2)          # A = Hessian of -log p
        A[ii, jj] = A[jj, ii] = -(c4[0] - c4[1] - c4[2] + c4[3]) / (4 * h[ii] * h[jj])
        GRADS.append((k, x.copy(), g.copy(), h.copy()))
        Au = sig[:, None] * A * sig[None, :]; gu = sig * g; w, V = np.linalg.eigh(0.5 * (Au + Au.T)); b = V.T @ gu
        Hx = (sig[:, None] * ((V / np.maximum(np.abs(w), 1e-12 * np.abs(w).max())) @ V.T)) * sig[None, :]
        dec = 0.5 * float(np.sum(b ** 2 / w)) if w.min() > 0 else np.inf
        if dec < DEC_TOL and gain < DEC_TOL:
            status = "conv"; break
        step = lambda lam: V @ (b / (w + lam))
        lam0 = max(0.0, -w.min()) * (1 + 1e-9) + (1e-12 * np.abs(w).max() if w.min() <= 0 else 0.0)
        if Delta is None: Delta = float(np.linalg.norm(step(lam0))) if w.min() > 0 else float(np.sqrt(d))
        for _ in range(40):
            u = step(lam0)
            if np.linalg.norm(u) > Delta:                                            # Levenberg shift onto the radius
                lo_, hi_ = lam0, lam0 + np.linalg.norm(b) / Delta + abs(w).max()
                for _b in range(100):
                    mid = 0.5 * (lo_ + hi_); (lo_, hi_) = (mid, hi_) if np.linalg.norm(step(mid)) > Delta else (lo_, mid)
                u = step(hi_)
            pred = float(gu @ u - 0.5 * u @ Au @ u)                              # predicted gain in log p
            fn = ev((x + sig * u)[None], 0, k)[0]; rho = (fn - f) / pred if (np.isfinite(fn) and pred > 0) else -1.0
            nu = float(np.linalg.norm(u))
            if rho < 0.25: Delta = 0.25 * nu
            elif rho > 0.75 and nu >= 0.99 * Delta: Delta = 2 * Delta
            if rho > 1e-4: break
        else:
            status = "trust"; break
        if os.environ.get("NEWTON_VERBOSE"): print(f"  newton run {k} it {it}: log p {fn:.6g} gain {fn - f:.3g} rho {rho:.3f} |u| {nu:.3g} Delta {Delta:.3g} "
                                              f"min eig {w.min():.3g} max eig {w.max():.3g} dec {dec:.3g} h_u {hu:.2g}", flush=True)
        gain = fn - f; x = x + sig * u; f = fn
        sig_n = np.minimum(1 / np.sqrt(np.maximum(np.abs(np.diag(A)), 1e-300)), 10 * np.array(s0, float) * np.ones(d))
        Delta *= np.linalg.norm(sig * u / sig_n) / max(nu, 1e-300); sig = sig_n          # same physical radius in the new metric
    return dict(x=x, f=float(f), H=0.5 * (Hx + Hx.T) if Hx is not None else np.diag(sig ** 2), status=status, iters=it, dec=float(dec),
                calls=NCALL[0] - c0, rounds=ROUNDS[0] - r0, wall=time.time() - t0)

PARITY = int(os.environ.get("HYBRID_PARITY", 0))
NOISE = [0.0]                                          # measured log p noise (nats), set at the start of hybrid_tr
Q0COV = [None]                                         # the start q0 covariance (covmat branch): variance floor for unresolved directions
def hybrid_tr(x, k, max_it=int(os.environ.get("HYBRID_MAXIT", 2000))):
    """2026-10-24 (BFGS_ENGINE=hybrid): trust-region quasi-Newton with FD-Hessian refresh on model failure.
    newton_tr pays 2 d^2 + 1 calls per iteration; far from the mode (skban_d100: 137 iterations, 2.7M calls) the exact
    curvature buys little.  Here the model Hessian A (of -log p) starts as one full FD Hessian and is then SR1-updated
    from central-FD gradients (2 d calls, batched with the trial value: ONE round, 2 d + 1 calls per iteration; the
    rejected trial's gradient also updates A).  Full FD Hessian again (a) after 2 consecutive model failures (rho < .25:
    the quadratic model no longer predicts the gain, the standard trust-region signal) and (b) at the candidate
    convergence point (decrement < DEC_TOL with A PD and gain < DEC_TOL), where it must be exact because it becomes EL2O's
    start covariance; convergence is declared only on a fresh Hessian.  Metric sigma, step rules, radius as newton_tr."""
    t0, c0, r0 = time.time(), NCALL[0], ROUNDS[0]
    _fin = np.isfinite(T.lo) & np.isfinite(T.hi)
    _lo_e, _hi_e = np.where(_fin, T.lo + 1e-9 * (T.hi - T.lo), -np.inf), np.where(_fin, T.hi - 1e-9 * (T.hi - T.lo), np.inf)   # iterates stay in the closed box minus round-off
    # 2026-10-28: start = the given point projected into the closed box (a start ON a bound is an active constraint, handled below).
    # (Was: pushed 1e-3 of the box WIDTH inside -- for a wide box, e.g. an amplitude in [0, 1e5], that moved the start far from a
    # good point and cost thousands of nats; synthetic full-CMB analogue seed 2.)
    if _fin.any(): x = np.where(_fin, np.clip(x, _lo_e, _hi_e), x)
    f = ev(x[None], 0, k)[0]; tries = 0
    while not np.isfinite(f) and tries < 50:
        x = draw(1)[0]; f = ev(x[None], 0, k)[0]; tries += 1
    ii, jj = np.triu_indices(d, 1); I_ = np.eye(d); sig = np.array(s0, float) * np.ones(d)
    Delta, gain, status, dec, fresh, n_bad, n_full = None, np.inf, "maxit", np.inf, False, 0, 0
    # 2026-10-28 (sec. 157) NOISE-AWARE finite differences: the step rules below are the standard optimal FD steps h ~ (c eps)^(1/3)
    # (gradient) and (c eps)^(1/4) (Hessian) in sigma units, with eps the error in log p.  They assumed eps = machine round-off
    # (1e-15 |f|); CAMB log p carries numerical noise ~3e-3 nats (runs_wall/measure_camb_noise.py), which made the full-CMB Hessian
    # garbage (min eig -5e7) and SR1 stall at the mode (job 60475174).  Measure eps once here: 21 points on a +-0.01 sigma line,
    # residual sd about a cubic (the target is smooth on that scale; one round).  A smooth target measures round-off -> unchanged.
    v_ = np.random.default_rng(1_234_567 + k).normal(size=d); t_ = np.linspace(-0.01, 0.01, 21)
    v_[_fin & ((x - 0.011 * sig < _lo_e) | (x + 0.011 * sig > _hi_e))] = 0.0      # only coordinates with room on both sides: clipping the line at a
    v_ /= max(np.linalg.norm(v_), 1e-300); Pn_ = x[None] + t_[:, None] * (sig * v_)[None]   # wall makes a kink, which reads as huge "noise"
    Yn_ = ev(Pn_, 1, k, store=False); okn_ = np.isfinite(Yn_); NOISE[0] = 0.0
    if okn_.sum() >= 8:
        rn_ = Yn_[okn_] - np.polyval(np.polyfit(t_[okn_], Yn_[okn_], 3), t_[okn_]); NOISE[0] = float(np.sqrt(np.sum(rn_ ** 2) / (okn_.sum() - 4)))
    print(f"  hybrid run {k}: measured log p noise {NOISE[0]:.3g} nats (round-off would be {1e-15 * max(1.0, abs(f)):.3g})", flush=True)
    eps_ = lambda f_: max(NOISE[0], 1e-15 * max(1.0, abs(f_)))
    # 2026-10-28 (sec. 158) eigenvalue noise floor: each FD Hessian entry (sigma units, step hu) carries noise ~ eps / hu^2; a d x d matrix of
    # such errors has spectral radius ~ sqrt(d) eps / hu^2 (Wigner).  Model-Hessian eigenvalues inside (-lam, lam) are not resolved by the
    # data -> set to +lam (step AND Laplace covariance); clearly negative ones (< -lam: real negative curvature) are kept.  Full-CMB job
    # 60476079: min eig -.062 vs lam = sqrt(90) 1.6e-3 / .25 = .061 -> 32-sigma hard-case steps along a soft (w0-wa-like) direction, a
    # fresh Hessian every 2 iterations, no convergence.  Smooth targets: lam ~ 1e-12, unchanged.
    LAMN = [0.0]
    def _floor(w_):
        return np.where((w_ > -LAMN[0]) & (w_ < LAMN[0]), LAMN[0], w_)
    def full(x, f, sig, diag_only=False):
        """diag_only (2026-10-26, HYBRID_DIAG0=1 at the START only): the gradient stencil alone (2 d calls) -> diagonal A from the
        same axis second differences; off-diagonal curvature is left to the SR1 updates.  FD gradient + Hessian (4-point stencil, one batch).  Bounded coordinates: the step keeps its size and the stencil
        CENTRE moves inward just enough to fit (x_c); the Hessian is taken at x_c and the gradient corrected to x by
        g(x) = g(x_c) - A (x - x_c).  (Halving the step at a bound left round-off-only second differences at |f| ~ 1e17.)"""
        hu = float(np.clip((48 * eps_(f)) ** 0.25, 1e-3, 0.5))
        LAMN[0] = np.sqrt(d) * eps_(f) / hu ** 2
        for _h in range(12):
            h = hu * sig
            h = np.where(_fin, np.minimum(h, 0.25 * (T.hi - T.lo)), h)                  # a box narrower than the stencil: shrink only there
            xc = np.where(_fin, np.clip(x, T.lo + 1.001 * h, T.hi - 1.001 * h), x); E = h[:, None] * I_   # (1.001: no stencil point ON a wall,
            fc = f if np.array_equal(xc, x) else ev(xc[None], 1, k, store=False)[0]                   #  where an open-boundary density is -inf)
            P = np.concatenate([xc + E, xc - E] + ([] if diag_only else [xc + E[ii] * a + E[jj] * b for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]))
            Y = ev(P, 1, k, store=False)
            if np.isfinite(fc) and np.all(np.isfinite(Y)): break
            if os.environ.get("NEWTON_VERBOSE") and _h == 0:
                bad_ = np.nonzero(~np.isfinite(Y))[0] % d
                print(f"  hybrid full(): non-finite stencil values (hu {hu:.3g}): fc finite {bool(np.isfinite(fc))}, coords {sorted(set(bad_.tolist()))[:12]}", flush=True)
            hu *= 0.5                                                                  # non-finite values inside the box: smaller stencil
        else:
            return None, None
        yp, ym = Y[:d], Y[d:2 * d]
        g = (yp - ym) / (2 * h); A = np.diag(-(yp + ym - 2 * fc) / h ** 2)
        if not diag_only:
            c4 = Y[2 * d:].reshape(4, -1); A[ii, jj] = A[jj, ii] = -(c4[0] - c4[1] - c4[2] + c4[3]) / (4 * h[ii] * h[jj])
        g = g - A @ (x - xc)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(A))):
            if os.environ.get("NEWTON_VERBOSE"): print(f"  hybrid full(): non-finite g/A; hu {hu:.3g} h range {h.min():.3g}..{h.max():.3g} f {f:.6g}", flush=True)
            return None, None
        GRADS.append((k, x.copy(), g.copy(), h.copy())); return g, A
    def hg(f): return float(np.clip((3 * eps_(f)) ** (1 / 3), 1e-6, 0.5))                   # central-FD gradient step (sigma units; noise-aware)
    def _resc(A_, sig_, Delta_, u_):                                                # every exact Hessian resets the metric: sigma_i = |A_ii|^-1/2 (FD steps,
        sig_n = np.minimum(1 / np.sqrt(np.maximum(np.abs(np.diag(A_)), 1e-300)), 10 * np.array(s0, float) * np.ones(d))   # trust region) and keeps
        if Delta_ is not None and np.linalg.norm(u_) > 0:                            # the radius at the same physical length as the last step
            Delta_ = Delta_ * float(np.linalg.norm(sig_ * u_ / sig_n) / np.linalg.norm(u_))
        return sig_n, Delta_
    DIAG0 = int(os.environ.get("HYBRID_DIAG0", 0))
    g, A = full(x, f, sig, diag_only=bool(DIAG0)); n_full += 0 if DIAG0 else 1
    if g is not None: sig, _ = _resc(A, sig, None, np.zeros(d))
    if g is None: return dict(x=x, f=float(f), H=np.diag(sig ** 2), status="stencil", iters=0, dec=np.inf, calls=NCALL[0] - c0, rounds=ROUNDS[0] - r0, wall=time.time() - t0)
    fresh = True; since_full = 0
    def _why(it_, r_):
        if os.environ.get('NEWTON_VERBOSE'): print(f'  hybrid run {k} it {it_}: FULL HESSIAN ({r_})', flush=True)
    for it in range(1, max_it + 1):
        if os.environ.get("HYBRID_TRACE"): print(f"  [trace] run {k} it {it}: f {f:.6g} Delta {Delta} fresh {fresh} n_bad {n_bad} |g| {np.linalg.norm(g):.3g} sig {sig.min():.3g}..{sig.max():.3g}", flush=True)
        Au = sig[:, None] * A * sig[None, :]; gu = sig * g
        free = ~(_fin & (((x <= _lo_e) & (g < 0)) | ((x >= _hi_e) & (g > 0))))      # active set: at a bound with the ascent pointing out
        on_b = _fin & ((x <= _lo_e) | (x >= _hi_e))
        for _as in range(d + 1):                                                     # grow the active set while the step pushes a bound coordinate out
            Af_ = Au[np.ix_(free, free)]; w, V = np.linalg.eigh(0.5 * (Af_ + Af_.T)); w = _floor(w); b = V.T @ gu[free]
            dec = 0.5 * float(np.sum(b ** 2 / w)) if w.min() > 0 else np.inf
            def step(lam, V=V, b=b, w=w, free=free):                                 # TR step on the free coordinates, embedded in R^d
                u_ = np.zeros(d); u_[free] = V @ (b / (w + lam)); return u_
            lam0 = max(0.0, -w.min()) * (1 + 1e-9) + (1e-12 * np.abs(w).max() if w.min() <= 0 else 0.0)
            if Delta is None: Delta = float(np.linalg.norm(step(lam0))) if w.min() > 0 else float(np.sqrt(d))
            u = step(lam0)
            if np.linalg.norm(u) > Delta:                                            # Levenberg shift onto the radius
                lo_, hi_ = lam0, lam0 + np.linalg.norm(b) / Delta + abs(w).max()
                for _b in range(100):
                    mid = 0.5 * (lo_ + hi_); (lo_, hi_) = (mid, hi_) if np.linalg.norm(step(mid)) > Delta else (lo_, mid)
                u = step(hi_)
            out_ = free & on_b & (((x <= _lo_e) & (u < 0)) | ((x >= _hi_e) & (u > 0)))
            if not out_.any() or free.sum() <= out_.sum(): break
            free = free & ~out_
        if w.min() < 0 and np.linalg.norm(u) < (1 - 1e-6) * Delta:              # TR HARD CASE (More-Sorensen): g ~ orthogonal to the negative-curvature
            v_ = np.zeros(d); v_[free] = V[:, 0]; uv_ = float(u @ v_)                # eigenvector -> the shifted step stays inside the radius and crawls
            r2_ = max(Delta ** 2 - float(u @ u) + uv_ ** 2, 0.0)                      # (hrosen v9: 1900 its at rho 1, |u| 4.8 << Delta); move along v to the
            cand_ = [u + (-uv_ + s_ * np.sqrt(r2_)) * v_ for s_ in (1.0, -1.0)]       # boundary, sign = larger model gain
            u = max(cand_, key=lambda c_: float(gu @ c_ - 0.5 * c_ @ Au @ c_))
        if dec < DEC_TOL and gain < DEC_TOL:
            if fresh: status = "conv"; break
            gA = full(x, f, sig); n_full += 1; _why(it, 'conv-check')
            if gA[0] is None: status = "stencil"; break
            g, A = gA; fresh = True; n_bad = 0; since_full = 0; sig, Delta = _resc(A, sig, Delta, u); continue
        if _fin.any():                                                               # truncate along the ray at the first bound (keeps pred > 0)
            dx = sig * u; up = np.where(_fin & (dx > 0), (_hi_e - x) / np.where(dx > 0, dx, 1), np.inf)
            dn = np.where(_fin & (dx < 0), (_lo_e - x) / np.where(dx < 0, dx, -1), np.inf); tb_ = float(min(1.0, up.min(), dn.min())); u = u * tb_
            if os.environ.get("HYBRID_TRUNC") and min(up.min(), dn.min()) < 1: _j = int(np.argmin(np.minimum(up, dn))); print(f"  trunc it {it}: factor {min(up.min(), dn.min()):.3g} coord {_j} x {x[_j]:.6g} lo {T.lo[_j]:.3g} hi {T.hi[_j]:.3g} free {bool(free[_j])} on_b {bool(on_b[_j])} g {g[_j]:.3g} n_free {int(free.sum())}", flush=True)
        xn = x + sig * u
        if _fin.any():                                                               # 2026-10-28: a truncated step lands EXACTLY on the bound it hit, so that
            if tb_ < 1.0:                                                            # coordinate is active next iteration (was: left a hair inside -> every
                jb_ = int(np.argmin(np.minimum(up, dn))); xn[jb_] = _hi_e[jb_] if dx[jb_] > 0 else _lo_e[jb_]   # later step truncated again ->
            xn = np.where(_fin, np.clip(xn, _lo_e, _hi_e), xn)                      # |u| ~ 1e-15, 'stall' far from the mode; seed 2)
        pred = float(gu @ u - 0.5 * u @ Au @ u)
        if not pred > 0:                                                             # model predicts no ascent (indefinite SR1 model, box projection): model failure
            if not fresh:
                gA = full(x, f, sig); n_full += 1; _why(it, 'pred<=0')
                if gA[0] is None: status = "stencil"; break
                g, A = gA; fresh = True; n_bad = 0; since_full = 0; sig, Delta = _resc(A, sig, Delta, u); continue
            if abs(float(gu @ u)) < 1e-13 * max(1.0, abs(f)):                          # exact model, first-order change below the round-off of f
                status = "conv" if dec < 1.0 else "stall"; break
            Delta *= 0.25; continue
        if pred < max(1e-13 * max(1.0, abs(f)), np.sqrt(2) * NOISE[0]):             # predicted gain below round-off / the sd of a noisy difference: unmeasurable
            if os.environ.get("NEWTON_VERBOSE"): print(f"  hybrid run {k} it {it}: pred {pred:.3g} below floor; fresh {fresh} Delta {Delta:.3g} |u| {np.linalg.norm(u):.3g} min eig {w.min():.3g} max eig {w.max():.3g}", flush=True)
            if not fresh:
                gA = full(x, f, sig); n_full += 1; _why(it, 'floor')
                if gA[0] is None: status = "stencil"; break
                g, A = gA; fresh = True; n_bad = 0; since_full = 0; sig, Delta = _resc(A, sig, Delta, u); continue
            status = "conv" if dec < 1.0 else "stall"; break                         # within 1 nat of the mode: EL2O takes over
        h = hg(f) * sig; h = np.where(_fin, np.minimum(h, 0.25 * (T.hi - T.lo)), h); E = h[:, None] * I_   # trial value + its gradient stencil: one round
        xc = np.where(_fin, np.clip(xn, T.lo + h, T.hi - h), xn)                     # bounded coordinates: centre shifted inward (diagonal
        Y = ev(np.concatenate([xn[None], xc + E, xc - E]), 1, k, store=True); fn = Y[0]  # shift only), gradient corrected with the model A
        gn = (Y[1:d + 1] - Y[d + 1:]) / (2 * h) - A @ (xn - xc) if np.all(np.isfinite(Y)) else None
        if gn is not None: GRADS.append((k, xn.copy(), gn.copy(), h.copy()))
        rho = (fn - f) / pred if (np.isfinite(fn) and pred > 0) else -1.0; nu = float(np.linalg.norm(u))
        if gn is not None:                                                           # SR1 secant update (accepted or not)
            s_, yv = xn - x, -(gn - g); r_ = yv - A @ s_
            if abs(s_ @ r_) > 1e-8 * np.linalg.norm(s_) * np.linalg.norm(r_): A = A + np.outer(r_, r_) / (r_ @ s_); fresh = False
        if rho < 0.25: Delta = 0.25 * nu
        elif rho > 0.75 and nu >= 0.99 * Delta: Delta = 2 * Delta
        if os.environ.get("NEWTON_VERBOSE"): print(f"  hybrid run {k} it {it}: log p {fn:.6g} rho {rho:.3f} |u| {nu:.3g} Delta {Delta:.3g} "
                                              f"min eig {w.min():.3g} dec {dec:.3g} fresh {fresh} n_full {n_full}", flush=True)
        if rho > 1e-4 and gn is not None:
            gain = fn - f; x, f, g = xn, fn, gn; n_bad = 0 if rho >= 0.25 else n_bad + 1
        else:
            n_bad += 1
        since_full += 1                                                              # cheap steps since the last full Hessian (reset at every refresh; v7 bug: it was reset only while A stayed exact, i.e. never after the first SR1 update)
        if since_full >= d and rho < 0.75: n_bad = 2                                   # amortised: a full Hessian costs ~d cheap steps; re-measure when they stop paying
        if n_bad >= 2 and (since_full >= d or not PARITY):                            # model failure: exact curvature again -- HYBRID_PARITY=1: only once
                                                                                     # the d cheap steps one full Hessian costs have been spent; before that a
                                                                                     # failure only shrinks the radius (standard TR: rho < .25 = step too long)
            gA = full(x, f, sig); n_full += 1; _why(it, 'model-fail')
            if gA[0] is None: status = "stencil"; break
            g, A = gA; fresh = True; n_bad = 0; since_full = 0; sig, Delta = _resc(A, sig, Delta, u)
    Hx = None
    Au = sig[:, None] * A * sig[None, :]; w, V = np.linalg.eigh(0.5 * (Au + Au.T)); unres_ = (w > -LAMN[0]) & (w < LAMN[0]); w = np.abs(_floor(w))
    var_ = 1.0 / np.maximum(w, 1e-12 * w.max())
    if unres_.any() and Q0COV[0] is not None:   # unresolved direction: 1/lam is only a LOWER bound on the variance -> also the start q0's variance
        Sq_ = Q0COV[0] / np.outer(sig, sig)     # along it (e.g. the yaml covmat's w0-wa degeneracy); a too-narrow hand-off is the harmful side
        var_ = np.where(unres_, np.maximum(var_, np.einsum("ij,ik,kj->j", V, Sq_, V)), var_)
    Hx = (sig[:, None] * ((V * var_) @ V.T)) * sig[None, :]
    if os.environ.get("NEWTON_VERBOSE"): print(f"  hybrid run {k}: eigenvalue noise floor {LAMN[0]:.3g}; {int(np.sum(w <= LAMN[0] * (1 + 1e-12)))} of {d} final eigenvalues at the floor", flush=True)
    return dict(x=x, f=float(f), H=0.5 * (Hx + Hx.T), status=status, iters=it, dec=float(dec), calls=NCALL[0] - c0,
                rounds=ROUNDS[0] - r0, wall=time.time() - t0, n_full=n_full, lam_noise=float(LAMN[0]))

def _map_tr(x0, k, cov0, method):
    """noise-aware trust-region optimiser (tr_opt.py, method bfgs | nbfgs | newton) + its Laplace hand-off"""
    t0_ = time.time()
    # 2026-10-28 (sec. 159): the benchmarked noise-aware trust-region optimiser (tr_opt.py; INIT_TR_METHOD bfgs | nbfgs | newton) +
    # its Laplace hand-off (fresh full FD Hessian; unresolved directions get max(1/lam, q0 variance)).  Every value -> pretrain rows.
    import tr_opt as TO
    EV_ = TO.Evaluator(lambda X_: ev(X_, "tr", 0), T.lo, T.hi); f_s = EV_(x0[None])[0]
    eps_ = TO.axis_noise(EV_, x0, np.sqrt(np.diag(cov0)), T.lo, T.hi); PR_ = TO.Problem(EV_, x0, cov0, T.lo, T.hi, eps_, f_s)
    PR_.on_grad = lambda x_, g_, h_, f_: (GRADS.append((0, np.asarray(x_, float).copy(), np.asarray(g_, float).copy(), np.asarray(h_, float).copy())), GRADL.append(f_))
    print(f"INIT TR noise: eps max {eps_.max():.3g}, Hessian noise bound lam {PR_.lam:.3g}", flush=True)
    RO_ = TO.optimise(PR_, np.zeros(d), method, max_calls=int(os.environ.get("INIT_TR_MAX_CALLS", 300_000)),
                      log=lambda m_: print(m_, flush=True) if os.environ.get("NEWTON_VERBOSE") else None,
                      # 2026-10-29: wall cap INIT_TR_WALL (s) minus the hand-off Hessian's own time (2 d^2+2d+1 calls at the largest
                      # batch's measured throughput); best accepted point checkpointed
                      deadline=lambda: t0_ + float(os.environ.get("INIT_TR_WALL", 1800)) - (2 * d * d + 2 * d + 1) * EV_.big[1] / max(EV_.big[0], 1) - 30,
                      on_accept=lambda z_, f_: np.save(out + "_map_best.npy", np.append(PR_.x(z_), f_)))
    HO_ = TO.laplace_handoff(PR_, RO_["z"], RO_["f"])
    RM = dict(x=PR_.x(RO_["z"]), f=RO_["f"], H=HO_["cov"], status=RO_["status"], iters=RO_["iters"], n_full=RO_["n_full"] + 1)
    print(f"INIT TR: {RO_['status']} after {RO_['iters']} iterations, log p {f_s:.3f} -> {RO_['f']:.3f}; hand-off: {HO_['n_unres']} unresolved "
          f"directions, {HO_['n_moved']} centre coordinates moved inside walls", flush=True)
    return RM


# MAP method registry.  Built-ins below; user methods in map_methods.py (@register_map), selected by MAP_METHOD=<name>.
# Contract: method(x0, k, cov0) -> dict(x, f, H, status, iters[, n_full, H_exact]): x = the mode, f = log p there, H = covariance
# at x (inverse -Hessian), status "conv" when converged; cov0 = start metric (covmat branch) or None; k = run index.  Evaluate
# log p only through ev(X, kind, k) / fd_grad(x, h, k) so calls are counted, logged as rows, and pooled across runs.
MAP_METHODS = dict(scaled=lambda x, k, c: bfgs_scaled(x, k), classic=lambda x, k, c: bfgs(x, k),
                   newton=lambda x, k, c: newton_tr(x, k), hybrid=lambda x, k, c: hybrid_tr(x, k),
                   tr_bfgs=lambda x, k, c: _map_tr(x, k, c, "bfgs"), tr_nbfgs=lambda x, k, c: _map_tr(x, k, c, "nbfgs"),
                   tr_newton=lambda x, k, c: _map_tr(x, k, c, "newton"))
def get_map(name):
    if name in MAP_METHODS:
        return MAP_METHODS[name]
    import map_methods
    m_ = map_methods.get(name)(dict(ev=ev, fd_grad=fd_grad, lp_batch=lp_batch, lo=T.lo, hi=T.hi, d=d, out=out))
    def run_(x, k, c):                                  # bookkeeping the built-ins report themselves (calls, rounds, wall)
        c0, r0, t0 = NCALL[0], ROUNDS[0], time.time(); R = m_(x, k, c)
        for k_, v_ in (("calls", NCALL[0] - c0), ("rounds", ROUNDS[0] - r0), ("wall", time.time() - t0)):
            R.setdefault(k_, v_)
        return R
    return run_


# ================= 1. ensemble BFGS
t_all = time.time()
ENGINE = os.environ.get("BFGS_ENGINE", "scaled")           # 2026-10-22 default "scaled"; "classic" = the old loop
if getattr(T, "covmat", None) is not None:
    # 2026-10-28 (user): the target supplies a covmat (cobaya yaml) -> EL2O DIRECTLY from q0 = N(ref centre, covmat), as the
    # sec. 112b / adaptive-k CAMB runs (2.2k calls, ~3 min); no optimiser stage.  Same EL2O call and outputs as below.
    t_all = time.time(); _f = np.isfinite(T.lo) & np.isfinite(T.hi)
    xbest = np.where(_f, np.clip(T.ref_loc, T.lo + 1e-6 * (T.hi - T.lo), T.hi - 1e-6 * (T.hi - T.lo)), T.ref_loc)
    Hc = 0.5 * (T.covmat + T.covmat.T); print(f"INIT: EL2O directly from the ref centre + yaml covmat {T.covmat_file}", flush=True)
    _kn = getattr(T, "covmat_known", None); probe_info = {}
    if _kn is not None and not _kn.all() and not os.environ.get("INIT_START_NPZ"):
        # 2026-10-28 (sec. 156): the covmat file covers only some parameters; the rest had a proposal^2 placeholder.  Their q0 widths
        # come from a 3-point axis probe of log p at the start (prior included), capped by the prior's own sd (init_probe.py).
        from init_probe import axis_probe
        idx = np.nonzero(~_kn)[0]; c_ = NCALL[0]
        sg_, cap_, cv_, _ = axis_probe(lp_batch, xbest, idx, T.lo, T.hi, getattr(T, "prior_sd", np.full(d, np.nan)))
        old_ = np.sqrt(np.diag(Hc)[idx]); Hc[idx, :] = 0.0; Hc[:, idx] = 0.0; Hc[idx, idx] = sg_ ** 2
        probe_info = dict(probe_dims=int(len(idx)), probe_calls=int(NCALL[0] - c_), capped=int(np.sum(sg_ >= cap_ * (1 - 1e-12))),
                          nonpos=int(np.sum(~(cv_ > 0))))
        r_ = sg_ / old_
        print(f"INIT q0: covmat file covers {int(_kn.sum())}/{d} params; axis probe of the other {len(idx)} ({probe_info['probe_calls']} calls): "
              f"width / placeholder median {np.median(r_):.2f} [{r_.min():.3g}, {r_.max():.3g}], {probe_info['capped']} at the prior cap "
              f"({probe_info['nonpos']} non-positive curvature)", flush=True)
    map_info = {}; mu0 = xbest.copy()
    if os.environ.get("INIT_START_NPZ"):
        # 2026-10-28 (user): start from an already-found best fit + its Laplace hand-off (e.g. the sec. 159 benchmark's
        # runs_tr/camb_nbfgs_s0.npz: x_opt, mean = x_opt moved >= 1 sd inside walls, cov); no probe, no optimiser -> EL2O / Laplace below
        z_ = np.load(os.environ["INIT_START_NPZ"]); xbest = np.asarray(z_["x_opt"], float).copy(); mu0 = np.asarray(z_["mean"], float).copy()
        Hc = 0.5 * (z_["cov"] + z_["cov"].T); f_ = float(lp_batch(xbest[None])[0])
        map_info = dict(start_npz=os.environ["INIT_START_NPZ"], map_f=f_)
        if os.environ.get("INIT_START_GRADS"):            # 2026-10-29 (sec. 161): the optimiser's FD gradients recovered from its saved rows
            zg_ = np.load(os.environ["INIT_START_GRADS"])
            for gx_, gg_, gl_ in zip(zg_["GX"], zg_["GG"], zg_["GL"]): GRADS.append((0, np.asarray(gx_, float), np.asarray(gg_, float), None)); GRADL.append(float(gl_))
            print(f"INIT: {len(zg_['GX'])} optimiser FD gradients loaded from {os.environ['INIT_START_GRADS']}", flush=True)
        print(f"INIT: start = best fit from {os.environ['INIT_START_NPZ']} (log p {f_:.3f}) + its Laplace covariance; no probe / optimiser", flush=True)
    if probe_info and os.environ.get("INIT_MAP", "1") == "1":
        # 2026-10-28 (sec. 156, MAP-first): a partial covmat means the start (the yaml ref for the uncovered parameters) is unvalidated --
        # full-CMB job 60473860: EL2O from a start ~1250 nats off reverted all 20 iterations (125k calls, mean never moved).  EL2O is a
        # local Gaussian fit, not an optimiser: reach the MAP first with the trust-region quasi-Newton (hybrid_tr; metric = the q0
        # widths, diagonal first stencil; convergence only on a fresh full FD Hessian, which becomes EL2O's start covariance).
        s0 = np.sqrt(np.diag(Hc)); os.environ.setdefault("HYBRID_DIAG0", "1"); c_ = NCALL[0]; t_ = time.time(); Q0COV[0] = Hc.copy()
        _mn = os.environ.get("MAP_METHOD") or ("tr_" + os.environ.get("INIT_TR_METHOD", "nbfgs")
                                             if os.environ.get("INIT_OPT", "tr") == "tr" else "hybrid")
        RM = get_map(_mn)(xbest.copy(), 0, Hc)
        map_info = dict(map_status=RM["status"], map_iters=int(RM["iters"]), map_calls=int(NCALL[0] - c_), map_full_hessians=int(RM.get("n_full", 0)),
                        map_gain=float(RM["f"] - lp_batch(xbest[None])[0]), map_wall=round(time.time() - t_, 1))
        print("INIT MAP: " + json.dumps(map_info), flush=True)
        xbest = RM["x"].copy(); Hc = 0.5 * (RM["H"] + RM["H"].T)
        sd_ = np.sqrt(np.diag(Hc)); fin_ = np.isfinite(T.lo) & np.isfinite(T.hi) & (T.hi - T.lo > 2 * sd_)
        mu0 = np.where(fin_, np.clip(xbest, T.lo + sd_, T.hi - sd_), xbest)   # q0 centre >= 1 sd inside every wall (a_psee: ref ON its wall -> 53% -inf draws)
        if np.any(mu0 != xbest):
            print(f"INIT q0 centre moved inside walls for {[T.pnames[i] for i in np.nonzero(mu0 != xbest)[0]]}", flush=True)
    if map_info and os.environ.get("INIT_MAP_EL2O", "0") != "1":
        # Laplace hand-off straight from the MAP (fresh FD Hessian): on the synthetic full-CMB analogue EL2O from the MAP did not converge in
        # 20 iterations (125k calls) and was no closer than the Laplace q (|dmu|/sd .63 vs .62) -- exploration learns the geometry anyway
        R = dict(mu=mu0, cov=Hc, L=np.linalg.cholesky(Hc), conv=True, calls=0, hist=[], AX=np.zeros((0, d)), AY=np.zeros(0)); map_info["handoff"] = "laplace"
        print("INIT: Laplace hand-off from the MAP (centre moved inside walls, inverse fresh FD Hessian) " + json.dumps(dict(q=qual(R["mu"], R["cov"]))), flush=True)
    elif os.environ.get("INIT_EL2O_SIMPLE") == "1":
        # 2026-10-29 (sec. 163): EL2O as in Seljak & Yu (2019) with the prior box (el2o_box.el2o_simple): q = N(loc, S) restricted to the box
        # (loc may lie outside it), fresh exact truncated-Gaussian HMC draws each iteration, unweighted least-squares quadratic fit, Gaussian
        # update in the resolved-positive-curvature subspace (the rest keeps q_t's).  Start = N(MAP, inverse FD Hessian), NOT the centre moved
        # inside walls: the truncation handles the walls.  Controlled tests: exact truncated 90-d Gaussian recovered in 1 step (IS ESS 100%).
        from el2o_box import el2o_simple, el2o_simple_tr          # INIT_EL2O_TR (default 1): trust region on the EL2O loss
        t_e = time.time(); _el2o = el2o_simple_tr if os.environ.get("INIT_EL2O_TR", "1") == "1" else el2o_simple
        RS = _el2o(lp_batch, xbest.copy(), np.linalg.cholesky(Hc), T.lo, T.hi, n_mult=n_mult, max_iter=int(os.environ.get("INIT_EL2O_ITERS", 10)),
                         tol=0.01, rng=np.random.default_rng(seed + 7000), verbose=True, log=lambda m_: print(m_, flush=True), names=list(T.pnames))
        np.savez(out + "_el2o_simple.npz", loc=RS["mu"], cov_loc=RS["cov"], samples=RS["samples"], mean_q=RS["mean_q"], cov_q=RS["cov_q"],
                 AX=RS["AX"], AY=RS["AY"], hist=json.dumps(RS["hist"]), conv=RS["conv"], calls=RS["calls"], wall=time.time() - t_e,
                 t_samp=RS["t_samp"], t_fit=RS["t_fit"], pnames=np.array(T.pnames))
        # hand-off = the TRUNCATED q: its moments (mass matrix / centre) and its own draws (start ensemble); the location may be outside the box
        Cq = 0.5 * (RS["cov_q"] + RS["cov_q"].T)
        R = dict(mu=RS["mean_q"], cov=Cq, L=np.linalg.cholesky(Cq + 1e-12 * np.diag(np.diag(Cq))), conv=True, calls=RS["calls"], hist=RS["hist"],
                 AX=RS["AX"], AY=RS["AY"], X0=RS["samples"])
        map_info["handoff"] = "el2o_simple"; map_info["el2o_converged"] = bool(RS["conv"]); map_info["el2o_iters"] = len(RS["hist"])
        print("INIT EL2O-SIMPLE: " + json.dumps(dict(calls=int(RS["calls"]), conv=bool(RS["conv"]), iters=len(RS["hist"]), wall=round(time.time() - t_e, 1),
                                                     t_samp=round(RS["t_samp"], 1), t_fit=round(RS["t_fit"], 1))) + f"  -> {out}_el2o_simple.npz", flush=True)
    else:
        R = el2o_fit2(lp_batch, mu0.copy(), np.linalg.cholesky(Hc), n_mult=n_mult, max_iter=int(os.environ.get("INIT_EL2O_ITERS", 20)), tol=0.01,
                      rng=np.random.default_rng(seed + 7000), verbose=False, reuse=True, guard=True, tr_abs=0.1, sig=3.0, revert_frac=0.5)
        print(json.dumps(dict(calls=int(R["calls"]), conv=bool(R["conv"]), iters=len(R["hist"]), wall=round(time.time() - t_all, 2),
                              q=qual(R["mu"], R["cov"]))), flush=True)
    if map_info and not R["conv"]:                                         # EL2O did not converge from the MAP: hand on the Laplace approximation
        print("INIT: EL2O unconverged from the MAP -> Laplace (MAP centre moved inside walls, inverse FD Hessian)", flush=True)
        R = dict(R, mu=mu0, cov=Hc, L=np.linalg.cholesky(Hc)); map_info["handoff"] = "laplace"
    elif map_info and "handoff" not in map_info:
        map_info["handoff"] = "el2o"
    X0 = (R["X0"][np.random.default_rng(seed).choice(len(R["X0"]), N, replace=False)] if "X0" in R
          else np.clip(R["mu"] + np.random.default_rng(seed).normal(size=(N, d)) @ R["L"].T, T.lo, T.hi))
    info = dict(target=name, seed=seed, method="covmat+el2o", calls_total=int(NCALL[0]), bfgs_calls=0, converged=bool(R["conv"]), **probe_info, **map_info)
    IX, IY, GX, GG = R["AX"], R["AY"], np.zeros((0, d)), np.zeros((0, d)); GL = np.zeros(0)
    if map_info.get("handoff") == "laplace":
        # MAP-first: the optimiser's stored values and FD gradients inside the chi2_.9999 band of the hand-off q -> exploration's
        # pretrain value / derivative rows (the same band rule as the BFGS path below)
        from scipy.stats import chi2 as _c2
        _Lq = np.linalg.cholesky(R["cov"]); inb_ = lambda X_: np.sum(np.linalg.solve(_Lq, (X_ - R["mu"]).T) ** 2, 0) <= _c2.ppf(0.9999, d)
        if len(R["AY"]):
            # 2026-10-29 (sec. 161): EL2O ran (unconverged -> Laplace q): ITS draws are the pretrain value rows -- spatially distributed
            # true log p over q.  The optimiser's rows are mostly Hessian-stencil points: a degenerate regression design (full_tr4: zero
            # spread along 6 whitened directions after the trim -> standardization / 1e-12 -> FD error 1e20, eps 1e-6, frozen chains)
            k_ = inb_(R["AX"]) & np.isfinite(R["AY"]); IX, IY = R["AX"][k_], R["AY"][k_]
        elif ROWS_X and os.environ.get("INIT_STENCIL_ROWS", "0") == "1":
            VX_, VY_ = np.concatenate(ROWS_X), np.concatenate(ROWS_Y); k_ = inb_(VX_) & np.isfinite(VY_); IX, IY = VX_[k_], VY_[k_]
        if GRADS:
            GX_ = np.array([g_[1] for g_ in GRADS]); GG_ = np.array([g_[2] for g_ in GRADS]); k_ = inb_(GX_) & np.isfinite(GG_).all(1); GX, GG = GX_[k_], GG_[k_]
            GL = np.asarray(GRADL, float)[k_] if len(GRADL) == len(GRADS) else np.full(len(GG), np.nan)
        info.update(n_value_rows_inband=int(len(IY)), n_grad_rows_inband=int(len(GG)))
        print(f"INIT pretrain rows for exploration: {len(IY)} values, {len(GG)} FD gradients (in the hand-off band)", flush=True)
    np.savez(out + "_x0.npz", X0=X0, mean=R["mu"], mode=xbest, cov=R["cov"], init_X=IX, init_Y=IY,
             init_GX=GX, init_GG=GG, init_GL=GL, info=json.dumps(info))
    print("SUMMARY " + json.dumps(dict(target=name, d=d, bfgs_calls=0, el2o_calls=int(R["calls"]), total=int(NCALL[0]),
                                       wall=round(time.time() - t_all, 1))), flush=True)
    sys.exit(0)
starts = draw(K); ENGINE = os.environ.get("MAP_METHOD", ENGINE); _m = get_map(ENGINE); _eng = lambda x, k: _m(x, k, None)
if getattr(T, "pooled", False) and K > 1:
    # 2026-10-28 execution only (CAMB pool): the K independent runs advance in lockstep threads; each round, the batches of
    # all still-active runs go out as ONE pool wave (wall = the longest run, not the sum).  Same per-run algorithm.  Per-run
    # 'rounds'/'calls' below then count every run's evaluations (shared counters); LOCKSTEP waves = the true sequential rounds.
    import threading
    class _Lockstep:
        def __init__(self, n):
            self.n, self.pend, self.res, self.gen, self.waves, self.cv = n, {}, {}, 0, 0, threading.Condition()
        def _flush(self):
            ks = list(self.pend); Xs = [self.pend[k_] for k_ in ks]; Y = lp_batch(np.concatenate(Xs)); i0 = 0
            for k_, X_ in zip(ks, Xs):
                self.res[k_] = Y[i0:i0 + len(X_)]; i0 += len(X_)
            self.pend.clear(); self.gen += 1; self.waves += 1; self.cv.notify_all()
        def eval(self, k, X):
            with self.cv:
                self.pend[k] = X; g = self.gen
                if len(self.pend) == self.n: self._flush()
                else:
                    while self.gen == g: self.cv.wait()
                return self.res.pop(k)
        def done(self):
            with self.cv:
                self.n -= 1
                if self.pend and len(self.pend) == self.n: self._flush()
    LOCKSTEP[0] = _Lockstep(K); RUNS = [None] * K
    def _one(k):
        try: RUNS[k] = _eng(starts[k].copy(), k)
        finally: LOCKSTEP[0].done()
    _th = [threading.Thread(target=_one, args=(k,)) for k in range(K)]
    for t_ in _th: t_.start()
    for t_ in _th: t_.join()
    print(f"LOCKSTEP: {K} runs in {LOCKSTEP[0].waves} shared pool waves ({sum(ROUNDS)} per-run rounds), {time.time() - t_all:.1f} s", flush=True)
    LOCKSTEP[0] = None
    assert all(r is not None for r in RUNS), "a BFGS run raised (see traceback above)"
else:
    RUNS = [_eng(starts[k].copy(), k) for k in range(K)]
if (ENGINE in ("newton", "hybrid") or any(r.get("H_exact") for r in RUNS)) and comb == "pooled":                # the FD Hessian at the best endpoint IS the local curvature: no regression needed
    comb = "best"; print("NEWTON engine: EL2O start covariance = inverse FD Hessian at the best endpoint (comb best)", flush=True)
if not any(r["status"] == "conv" for r in RUNS):           # never hand a failed optimisation to EL2O as if it were a mode
    print("INIT_FAIL: no BFGS run converged: " + json.dumps([dict(status=r["status"], f=round(r["f"], 1)) for r in RUNS]), flush=True)
    sys.exit(3)
bfgs_calls = NCALL[0]
fbest = max(r["f"] for r in RUNS); ib = int(np.argmax([r["f"] for r in RUNS]))
clus = [r for r in RUNS if r["status"] == "conv" and r["f"] > fbest - 2.0] or [RUNS[ib]]
xbest = RUNS[ib]["x"]
Hs = np.array([r["H"] for r in clus]); Ps = np.array([np.linalg.inv(H_) for H_ in Hs])
H_comb = {"best": RUNS[ib]["H"], "avgH": Hs.mean(0), "avgP": np.linalg.inv(Ps.mean(0))}
# "pooled" (2026-10-22): weighted least squares over EVERY FD gradient of every run, grad log p(x_i) ~ b - A (x_i - xbest),
# weights q0(x_i), q0 = N(xbest, avgH) (EL2O's own weighting); A symmetrised; used iff PD, else avgH.  No calls.
_Xg = np.array([g_[1] for g_ in GRADS]); _Gg = np.array([g_[2] for g_ in GRADS])
_H0 = 0.5 * (H_comb["avgH"] + H_comb["avgH"].T); _D0 = np.sqrt(np.abs(np.diag(_H0))) + 1e-300; _w0, _V0 = np.linalg.eigh(_H0 / np.outer(_D0, _D0))
_H0 = (_V0 * np.maximum(_w0, 1e-12 * _w0.max())) @ _V0.T * np.outer(_D0, _D0)   # 2026-11-04: floor in the correlation frame (see _floor_scaled)
_Li0 = np.linalg.inv(np.linalg.cholesky(_H0)); _m2 = np.sum(((_Xg - xbest) @ _Li0.T) ** 2, 1)
_wq = np.exp(-0.5 * (_m2 - _m2.min())); _ok = np.isfinite(_Gg).all(1) & (_wq > 1e-12)
_Xc = np.c_[np.ones(_ok.sum()), _Xg[_ok] - xbest]; _sw = np.sqrt(_wq[_ok])
pooled_info = dict(n_grad=int(len(_Xg)), n_used=int(_ok.sum()), ess=float(_wq[_ok].sum() ** 2 / np.sum(_wq[_ok] ** 2)))
if pooled_info["ess"] > d + 1:                         # enough weighted gradients to determine A (d+1 unknowns per output)
    _M = np.linalg.lstsq(_Xc * _sw[:, None], _Gg[_ok] * _sw[:, None], rcond=None)[0][1:]   # dg/dx (d x d)
    _A = -0.5 * (_M + _M.T); _ea = np.linalg.eigvalsh(_A)
    pooled_info.update(min_eig=float(_ea.min()), pd=bool(_ea.min() > 0))
    H_comb["pooled"] = np.linalg.inv(_A) if _ea.min() > 0 else H_comb["avgH"]
else:
    pooled_info.update(pd=False); H_comb["pooled"] = H_comb["avgH"]
evmin = {kk: float(np.linalg.eigvalsh(v).min()) for kk, v in H_comb.items()}
# pairwise disagreement between cluster Hessians (black-box reliability check): sym KL between N(0,H_i), N(0,H_j) per d
def skl(A, B):
    return 0.25 * (np.trace(np.linalg.solve(A, B)) + np.trace(np.linalg.solve(B, A)) - 2 * d) / d
pair = [skl(Hs[i], Hs[j]) for i in range(len(Hs)) for j in range(i + 1, len(Hs))]
try:                                               # diagnostic only; avgP can be numerically non-PD at kappa ~1e5+ (skban_d100 s2)
    endpt_wh = [float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(H_comb["avgP"]), r["x"] - xbest))) for r in clus]
except np.linalg.LinAlgError:
    endpt_wh = [np.nan]
res = dict(target=name, d=d, seed=seed, K=K, comb=comb,
           bfgs=dict(calls=bfgs_calls, calls_per_run=[r["calls"] for r in RUNS], rounds_per_run=[r["rounds"] for r in RUNS], wall_seq=round(sum(r["wall"] for r in RUNS), 2),
                     wall_par=round(max(r["wall"] for r in RUNS), 2), status=[r["status"] for r in RUNS],
                     iters=[r["iters"] for r in RUNS], n_full=[r.get("n_full") for r in RUNS], f=[round(r["f"], 3) for r in RUNS], n_clus=len(clus),
                     H_minev={kk: v for kk, v in evmin.items()}, pair_skl_med=float(np.median(pair)) if pair else None,
                     endpt_spread_wh=float(np.median(endpt_wh)),
                     q={kk: qual(xbest, v) for kk, v in H_comb.items()}))
print(json.dumps(res["bfgs"]), flush=True)

print("POOLED " + json.dumps(pooled_info), flush=True)
# ================= 2. EL2O from (xbest, H_comb)
def _floor_scaled(C_, rel=1e-12):
    """2026-11-04: eigenvalue floor in the CORRELATION frame (invariant to per-parameter units).  The raw-unit floor
    1e-12 max(w) inflated A_s (var ~5e-21 next to IA var ~10) to ~330 box widths on cs_hsc_y3 -> every EL2O draw out of box."""
    C_ = 0.5 * (C_ + C_.T); D_ = np.sqrt(np.abs(np.diag(C_))) + 1e-300; R_ = C_ / np.outer(D_, D_)
    w_, V_ = np.linalg.eigh(R_); return (V_ * np.maximum(w_, rel * w_.max())) @ V_.T * np.outer(D_, D_)
Hc = _floor_scaled(H_comb[comb])
c_before = NCALL[0]; t1 = time.time()
if os.environ.get("INIT_GENERIC_LAPLACE") == "1":
    # 2026-11-04: the covmat branch's default (INIT_MAP_EL2O=0, full-CMB: EL2O no closer than Laplace) on the generic path: Laplace
    # hand-off from the converged MAP, centre >= 1 sd inside every wall (cs_hsc_y3: IA alpha1/alpha2 MAP on the -6 walls).  No calls.
    sd_ = np.sqrt(np.diag(Hc)); fin_ = np.isfinite(T.lo) & np.isfinite(T.hi) & (T.hi - T.lo > 2 * sd_)
    mu_l = np.where(fin_, np.clip(xbest, T.lo + sd_, T.hi - sd_), xbest)
    R = dict(mu=mu_l, cov=Hc, L=np.linalg.cholesky(Hc), conv=True, calls=0, hist=[], ITER=[], AX=np.zeros((0, d)), AY=np.zeros(0))
    print("INIT: Laplace hand-off from the MAP (generic path, INIT_GENERIC_LAPLACE=1); centre moved inside walls for "
          f"{[T.pnames[i] if hasattr(T, 'pnames') else i for i in np.nonzero(mu_l != xbest)[0]]}", flush=True)
else:
  R = el2o_fit2(lp_batch, xbest.copy(), np.linalg.cholesky(Hc), n_mult=n_mult, max_iter=20, tol=0.01,
              rng=np.random.default_rng(seed + 7000), verbose=False, reuse=True, guard=True, tr_abs=0.1, sig=3.0, revert_frac=0.5)
assert R["calls"] == NCALL[0] - c_before, (R["calls"], NCALL[0] - c_before)
def trace(R, off):
    hs = [h for h in R["hist"] if "fit_r2" in h]
    return [dict(calls=int(off + h["calls"]), **qual(m_, C_)) for h, (m_, C_) in zip(hs, R["ITER"])]
res["el2o"] = dict(calls=int(R["calls"]), total=int(bfgs_calls + R["calls"]), conv=bool(R["conv"]), iters=len(R["hist"]),
                   wall=round(time.time() - t1, 2), q=qual(R["mu"], R["cov"]), trace=trace(R, bfgs_calls))
print(json.dumps({k: v for k, v in res["el2o"].items() if k != "trace"}), flush=True)
X0 = np.clip(R["mu"] + np.random.default_rng(seed).normal(size=(N, d)) @ R["L"].T, T.lo, T.hi)
info = dict(target=name, seed=seed, method=f"bfgs{K}_{comb}+el2o", calls_total=int(bfgs_calls + R["calls"]),
            bfgs_calls=int(bfgs_calls), converged=bool(R["conv"]))
# BFGS FD gradients inside the chi2_.9999 band of the final q (the hand-off band rule) -> surrogate derivative rows
from scipy.stats import chi2 as _c2
_Lq = np.linalg.cholesky(R["cov"]); _mq = np.sum(np.linalg.solve(_Lq, (_Xg - R["mu"]).T) ** 2, 0)
_inb = (_mq <= _c2.ppf(0.9999, d)) & np.isfinite(_Gg).all(1)
info.update(n_grad_rows_inband=int(_inb.sum()))
np.savez(out + "_x0.npz", X0=X0, mean=R["mu"], mode=xbest, cov=R["cov"], init_X=R["AX"], init_Y=R["AY"],
         init_GX=_Xg[_inb], init_GG=_Gg[_inb], info=json.dumps(info))
np.savez(out + "_bfgs_rows.npz", X=np.concatenate(ROWS_X), Y=np.concatenate(ROWS_Y), kind=np.concatenate(ROWS_KIND),
         opt=np.concatenate(ROWS_OPT), xbest=xbest, H=H_comb[comb])

# ================= 3. direct EL2O (matched comparison)
if direct:
    c_before = NCALL[0]; t2 = time.time()
    pd_ = (lambda n_: T.prior_draws(n_, seed + 5)) if hasattr(T, "prior_draws") else None
    R2 = el2o_auto(lp_batch, x0c, s0, np.random.default_rng(seed + 7000), prior_draws=pd_, n_mult=n_mult, max_iter=20, verbose=False)
    res["direct"] = dict(calls=int(NCALL[0] - c_before), conv=bool(R2["conv"]), iters=len(R2["hist"]), wall=round(time.time() - t2, 2),
                         q=qual(R2["mu"], R2["cov"]), trace=trace(R2, R2["init_calls"]))
    print(json.dumps({k: v for k, v in res["direct"].items() if k != "trace"}), flush=True)
# ================= 4. direct=2: EL2O's own objective arbitrates the start (2026-10-22; funnel: the BFGS mode is the neck)
if direct == 2:
    def elbo(R_, n_=256, sd_=seed + 9100):
        Z_ = np.random.default_rng(sd_).standard_normal((n_, d)); X_ = R_["mu"] + Z_ @ R_["L"].T
        lq = -0.5 * np.sum(Z_ ** 2, 1) - np.sum(np.log(np.diag(R_["L"]))) - 0.5 * d * np.log(2 * np.pi)
        w_ = lp_batch(X_) - lq; w_ = np.where(np.isfinite(w_), w_, -1e300)
        return float(np.mean(w_)), float(np.std(w_) / np.sqrt(n_))
    e1, s1 = elbo(R); e2, s2 = elbo(R2)
    pick = "bfgs" if e1 >= e2 else "probe"; Rp = R if pick == "bfgs" else R2
    res["select"] = dict(elbo_bfgs=e1, se_bfgs=s1, elbo_probe=e2, se_probe=s2, pick=pick)
    print(f"SELECT EL2O start by ELBO: bfgs {e1:.2f}+-{s1:.2f}  probe {e2:.2f}+-{s2:.2f} -> {pick}", flush=True)
    X0 = np.clip(Rp["mu"] + np.random.default_rng(seed).normal(size=(N, d)) @ Rp["L"].T, T.lo, T.hi)
    info = dict(target=name, seed=seed, method=f"bfgs{K}_{comb}+el2o|probe+el2o -> {pick}", calls_total=int(NCALL[0]),
                bfgs_calls=int(bfgs_calls), converged=bool(Rp["conv"]), pick=pick)
    np.savez(out + "_x0.npz", X0=X0, mean=Rp["mu"], mode=xbest, cov=Rp["cov"], init_X=np.concatenate([R["AX"], R2["AX"]]),
             init_Y=np.concatenate([R["AY"], R2["AY"]]), info=json.dumps(info))
json.dump(res, open(out + ".json", "w"), default=float)
print("SUMMARY " + json.dumps(dict(target=name, d=d, bfgs_calls=bfgs_calls, bfgs_wall_par=res["bfgs"]["wall_par"],
      q_bfgs=res["bfgs"]["q"][comb], el2o_after_bfgs=res["el2o"]["calls"], total=res["el2o"]["total"], q_final=res["el2o"]["q"],
      direct_calls=res.get("direct", {}).get("calls"), q_direct=res.get("direct", {}).get("q"))), flush=True)
