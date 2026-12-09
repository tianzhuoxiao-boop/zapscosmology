"""Noise-aware trust-region Newton for the MAP (init stage).  Established pieces, with references:

  noise level    ECnoise (More & Wild 2011, SIAM J. Sci. Comput. 33:1292): difference table of f on 9 equally spaced points along a
                 direction.  Made for DETERMINISTIC noise (CAMB: same x -> same value), which repeated evaluations cannot reveal.
  FD steps       central second difference: error h^2 |f''''|/12 + 4 eps/h^2, minimised at h = (48 eps/|f''''|)^1/4 (More & Wild
                 2012, ACM TOMS 38:19); |f''''| measured from the second differences at h and 2h (Richardson).  Steps are capped at
                 0.5 sd of the current frame (locality).
  frame          the FD Hessian is taken along the eigen-directions of the current Hessian estimate, each scaled to its own sd
                 (affine-equivariant FD).  Along the parameter axes, a weak direction of a correlated target sees FD noise
                 eps/h_axis^2, which swamps its curvature (sgauss_d50, kappa 1e4, eps 3e-3: 60 iterations of crawling); in the
                 whitened frame every direction is measured on its own scale.  Fast parameters (exact partials) stay on their axes.
  noise bound    unresolved Hessian eigenvalues: below the expected spectral norm of the FD-noise matrix, 2 max_k (sum_l s_kl^2)^1/2
                 (Bandeira & van Handel 2016, Ann. Prob. 44:2479); they are set to that bound.
  TR subproblem  exact eigen solve, Levenberg shift onto the radius (More & Sorensen 1983), diagonal scaling.
  bounds         projected Newton active set (Bertsekas 1982), open box (a prior edge need not be a valid theory point, sec. 160).
  acceptance     rho = (df + r)/(pred + r), r = 2 sqrt2 eps_f (Sun & Nocedal 2023; Berahas, Byrd & Nocedal 2019); accept rho >= .1,
                 radius x1/4 below .25, x2 above .75 on the boundary (textbook constants).

Engineering choices (2026-11-12 simplification for wall time on a ~255-worker CAMB pool):
  * ONE probe round at the start (probe_steps: ECnoise at two spacings + a second-difference ladder) sets the noise level and the
    slow FD step hz (frame-sd units) for the whole run; no re-probing.  The only adaptation: steps x1/4 when every trial fails.
  * cross terms by the symmetric 2-point stencil: Hessian batch 1 + 2d + |S|(|S|-1) (was 1 + 2d + 2|S|(|S|-1)).
  * the trial radii 2 Delta, Delta, Delta/2, ... (at most 8, down to the FD resolution) go out in ONE round; the largest accepted one
    is taken, so an iteration costs 2 rounds (Hessian, trials).
  * a few runs (2-4) advance in lockstep and share rounds (`drive`, no merging).

A run, and each probe, is a generator: it yields a batch of points and receives (log p, fast partials).
"""
import os, pickle
import numpy as np

EPS = np.finfo(float).eps


def open_box(lo, hi, rel=1e-9):
    w = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
    return np.where(np.isfinite(lo), lo + rel * w, lo), np.where(np.isfinite(hi), hi - rel * w, hi)


def _inside(c, reach, lo, hi):
    """shift centre c so that c +- reach (per axis) stays in the box (where the box is wide enough)."""
    ok = hi - lo > 2.002 * reach
    return np.where(ok, np.clip(c, lo + 1.001 * reach, hi - 1.001 * reach), c)


# ------------------------------------------------------------------ probes (along the columns of a frame matrix D, x units)
def ecnoise(f):
    """More & Wild's ECnoise on rows f (n, m+1) of equally spaced values -> (eps, inform): 1 ok, 2 spacing too small, 3 too large."""
    n, m1 = f.shape; eps = np.zeros(n); inform = np.full(n, 3)
    for r in range(n):
        v = f[r].astype(float).copy()
        if not np.all(np.isfinite(v)):
            continue
        lev, sgn, gam = [], [], 1.0
        for j in range(1, m1):
            v = v[1:] - v[:-1]
            if j == 1 and np.sum(v == 0) >= m1 / 2:
                inform[r] = 2; break
            gam *= 0.5 * j / (2 * j - 1)
            lev.append(np.sqrt(gam * np.mean(v ** 2))); sgn.append(v.min() * v.max() < 0)
        if inform[r] == 2:
            continue
        for k in range(len(lev) - 2):
            L3 = lev[k:k + 3]
            if max(L3) <= 4 * min(L3) and sgn[k]:
                eps[r], inform[r] = lev[k], 1; break
    return eps, inform


def probe_steps(x, D, idx, lo, hi, m=8, spacings=(1e-4, 1e-2), ladder=(1.0, 0.5, 0.25, 0.125)):
    """generator, ONE round: along D[:, k] (k in idx; t in D units) around a common centre c_k:
      noise  ECnoise tables of m+1 points at each spacing; eps_k from the first spacing that resolves (0 if none: callers floor
             at round-off).  Two spacings in the same round replace the old sequential retry.
      f4     second differences D2(h) of log p on the ladder; D2(h) - D2(h/2) = f'''' h^2/16, so |f''''| = 16 |D2(h) - D2(h/2)| / h^2
             from every adjacent pair whose difference exceeds 3 sd of its noise (sd ~ sqrt(6) eps sqrt(1 + 16) / h^2); the largest
             estimate is kept (conservative: the smaller step).  0 = truncation below the noise at every ladder step.
      curv   -D2 at the ladder step with the smallest estimated error f4 h^2/12 + 4 eps/h^2 (positive = concave).
    Cost per direction: len(spacings) (m+1) + 2 len(ladder) points (26 by default).  Returns (eps, f4, curv, info)."""
    K = D.shape[1]; eps = np.zeros(K); f4 = np.zeros(K); curv = np.full(K, np.nan); idx = list(idx)
    t = np.arange(m + 1) - m / 2; lad = np.asarray(ladder, float); ns = len(spacings) * (m + 1)
    reach = max(lad.max(), m / 2 * max(spacings))
    P = []
    for k in idx:
        c = _inside(x, reach * np.abs(D[:, k]), lo, hi)
        P += [c[None] + (t * dl)[:, None] * D[:, k][None] for dl in spacings]
        P += [np.stack([c + h * D[:, k], c - h * D[:, k]]) for h in lad]
    Y, _ = yield np.concatenate(P)
    Y = Y.reshape(len(idx), ns + 2 * len(lad)); fail = 0
    for j, k in enumerate(idx):
        e_, inf = ecnoise(Y[j, :ns].reshape(len(spacings), m + 1)); ok = np.flatnonzero(inf == 1)
        if len(ok): eps[k] = e_[ok[0]]
        else: fail += 1
        f0 = Y[j, m // 2]; L = Y[j, ns:].reshape(len(lad), 2)
        if not np.isfinite(f0):
            continue
        e = max(eps[k], EPS * max(1.0, abs(f0)))
        D2 = np.where(np.all(np.isfinite(L), 1), (L[:, 0] + L[:, 1] - 2 * f0) / lad ** 2, np.nan)
        for i in range(len(lad) - 1):
            dd = abs(D2[i] - D2[i + 1])
            if np.isfinite(dd) and dd > 3 * np.sqrt(6 * 17) * e / lad[i] ** 2:
                f4[k] = max(f4[k], 16 * dd / lad[i] ** 2)
        fin = np.isfinite(D2)
        if fin.any():
            err = np.where(fin, f4[k] * lad ** 2 / 12 + 4 * e / lad ** 2, np.inf); curv[k] = -D2[int(np.argmin(err))]
    return eps, f4, curv, dict(rounds=1, noise_fail=fail)


# ------------------------------------------------------------------ context, frame, Hessian
class Ctx:
    def __init__(self, target, smax, eps_f, dec_tol=0.5, max_it=60, hz=0.5, say=None):
        self.T = target; self.d = target.d; self.lo, self.hi = open_box(target.lo, target.hi)
        self.S, self.F = target.slow_idx, target.fast_idx; self.smax = np.asarray(smax, float)
        bw = np.asarray(target.hi, float) - np.asarray(target.lo, float)      # 2026-12-06: no axis wider than its box sd either
        self.smax = np.where(np.isfinite(bw), np.minimum(self.smax, bw / np.sqrt(12)), self.smax)
        self.hz = float(hz)                        # slow FD step in frame-sd units, from the start probe (probe_steps)
        self.eps_f = float(eps_f); self.r = 2 * np.sqrt(2) * self.eps_f
        self.dec_tol, self.max_it = dec_tol, max_it; self.state = {}
        self.say = say or (lambda *_: None)          # one line per Newton iteration (diagnostics)

    def frame(self, A):
        """M (x = x0 + M z), the block-LDL frame of A = -Hessian.  Fast block: eigenvectors of A_FF scaled to their sd.  Slow
        directions: eigenvectors of the Schur complement A_SS - A_SF A_FF^-1 A_FS (the MARGINAL precision of the slow block) scaled to
        their sd, each carrying the fast shift B = -A_FF^-1 A_FS that keeps the fast block at its conditional optimum.  For a
        quadratic the frame Hessian is then block diagonal, slow directions are measured on their marginal scale, and fast
        directions stay pure fast (their Hessian rows still come from exact partials).  Each sd is capped at the prior scale."""
        d, S, F = self.d, self.S, self.F; M = np.zeros((d, d)); As = 0.5 * (A + A.T)
        def whiten(P, idx):
            w, V = np.linalg.eigh(P); sd = 1 / np.sqrt(np.maximum(np.abs(w), 1e-300)); cap = np.sqrt((V ** 2).T @ self.smax[idx] ** 2)
            return V * np.minimum(sd, cap), w, V
        if len(F):
            LF, wF, VF = whiten(As[np.ix_(F, F)], F); M[np.ix_(F, F)] = LF
            # 2026-12-06: the conditional fast shift B = -A_FF^-1 A_FS uses the SAME width cap as the frame (a fast direction is no
            #   wider than its prior / box sd).  With the raw |eig| pseudo-inverse a nearly flat nuisance (CamSpec n_143x217, curvature
            #   1e-4 of its frame scale) made every slow direction carry a shift of 39 in a parameter whose box is 5 wide
            #   (finit_lcdm5 it 2): 68 of 254 stencil points fell outside the box, all 9 slow steps were shrunk x16 and the Hessian
            #   became noise.  The same inflated reach displaced the stencil centre by 10 frame units in finit_lcdm4.
            capF = np.sqrt((VF ** 2).T @ self.smax[F] ** 2)
            AFFi = (VF / np.maximum(np.abs(wF), 1.0 / np.maximum(capF, 1e-300) ** 2)) @ VF.T
            B = -AFFi @ As[np.ix_(F, S)] if len(S) else np.zeros((len(F), 0))
        if len(S):
            P = As[np.ix_(S, S)] + (As[np.ix_(S, F)] @ B if len(F) else 0.0)
            LS, _, _ = whiten(0.5 * (P + P.T), S); M[np.ix_(S, S)] = LS
            if len(F): M[np.ix_(F, S)] = B @ LS
        return M

    def steps(self, f):
        """steps in frame units: the probed step hz on every direction.  Fast directions difference the JAX partials; those are exact at
        ONE point's CAMB but every stencil point is a different worker's CAMB run, so they carry CAMB noise: a machine-precision step
        (the old (3 eps_mach)^1/3) amplified it into a garbage fast-fast Hessian and a crawling Newton (2026-11-12, CAMB w0wa)."""
        return np.full(self.d, self.hz)

    def noise_bound(self, h, f):
        """expected spectral norm of the FD-noise matrix of the frame Hessian (Bandeira & van Handel): 2 max row norm.
        Entry sd: diagonal sqrt(6) eps/h^2; off-diagonal (symmetric 2-point cross stencil, 10 eps^2 in the numerator) sqrt(10) eps/(2 h_i h_j)."""
        S = self.S
        if not len(S): return 1e-300
        e = max(self.eps_f, EPS * max(1.0, abs(f))) * np.ones(len(S)); hs = h[S]
        M = np.sqrt(10 * np.outer(e, e)) / (2 * np.outer(hs, hs)); np.fill_diagonal(M, np.sqrt(6) * e / hs ** 2)
        return float(2 * np.sqrt(np.max(np.sum(M ** 2, 1))))


def hess_points(ctx, x, M, h):
    S = ctx.S; E = (M * h[None, :]).T                                       # row k = step along frame direction k
    ii, jj = np.triu_indices(len(S), 1); si, sj = S[ii], S[jj]
    reach = np.abs(E).max(0) * (2 if len(si) else 1)
    xc = _inside(x, reach, ctx.lo, ctx.hi)
    C = [xc + E[si] + E[sj], xc - E[si] - E[sj]] if len(si) else []      # symmetric 2-point cross stencil (2 |S|(|S|-1)/2 points)
    return xc, np.concatenate([xc[None], xc + E, xc - E] + C + [np.asarray(x, float)[None]])   # last row: x itself (2026-12-06, hess_parse)


def hess_parse(ctx, x, xc, M, h, Y, G):
    """gradient and -Hessian IN THE FRAME (z units) at x, from stencil values (+ fast partials).  Returns (gz, Az, bad)."""
    d, S, F = ctx.d, ctx.S, ctx.F
    # 2026-12-06: the last stencil row is x itself.  Near prior walls the stencil centre xc is shifted INSIDE the box (by up to the
    #   stencil reach, 1-2 frame-sd), and the gradient at x used to be extrapolated from xc with the measured Hessian.  On the 90-D
    #   LCDM-start run (4 parameters on a wall) that extrapolated gradient was ~5x too small along the accepted steps (trace
    #   finit_lcdm4, it 12: measured gain 5x the prediction at every small radius).  The fast partials are EXACT at any evaluated
    #   point, so the fast gradient is now read at x; only the slow block is still extrapolated.
    Gx = None if G is None else G[-1]; Y = Y[:-1]; G = None if G is None else G[:-1]
    fc, yp, ym = Y[0], Y[1:d + 1], Y[d + 1:2 * d + 1]; Yc = Y[2 * d + 1:]
    bad = ~(np.isfinite(yp) & np.isfinite(ym))
    ii, jj = np.triu_indices(len(S), 1); si, sj = S[ii], S[jj]
    if len(si):
        # 2026-12-06: a non-finite CROSS point is charged to the direction(s) that explain the most bad crosses, not to both partners
        #   of every bad pair.  Before, one bad direction flagged all its partners: on finit_lcdm5 (it 2) all 9 slow directions were
        #   shrunk x16 to 0.016 sd, far below the noise-safe step, and the Hessian became garbage (eig -1e3..5e3, predictions 1e6).
        c2 = Yc.reshape(2, -1); bc = ~np.all(np.isfinite(c2), 0); rem = bc & ~(bad[si] | bad[sj])
        if rem.any():
            cnt = np.zeros(d, int); np.add.at(cnt, si[rem], 1); np.add.at(cnt, sj[rem], 1); bad[cnt == cnt.max()] = True
    if len(F) and G is not None:
        bad |= ~np.all(np.isfinite(G[1:d + 1]) & np.isfinite(G[d + 1:2 * d + 1]), 1)
    if not np.isfinite(fc) or bad.any():
        return None, None, bad
    g = (yp - ym) / (2 * h); A = np.zeros((d, d))
    A[S, S] = -(yp[S] + ym[S] - 2 * fc) / h[S] ** 2
    if len(si):
        # f(+i+j) + f(-i-j) - f(+i) - f(-i) - f(+j) - f(-j) + 2 f0 = 2 h_i h_j f_ij + O(h^4): second-order, like the 4-point form
        A[si, sj] = A[sj, si] = -(c2[0] + c2[1] - yp[si] - ym[si] - yp[sj] - ym[sj] + 2 * fc) / (2 * h[si] * h[sj])
    if len(F):
        MF = M[np.ix_(F, F)]                                                # partials are d/dx_F; d/dz_F = MF^T d/dx_F
        g[F] = G[0] @ MF; HF = (G[1:d + 1] - G[d + 1:2 * d + 1]) / (2 * h[:, None]) @ MF   # (d, |F|): d/dz_k of dlogp/dz_F
        A[F, :] = -HF.T; A[:, F] = -HF; A[np.ix_(F, F)] = -0.5 * (HF[F] + HF[F].T)
    dz = np.linalg.solve(M, x - xc)
    g = g - A @ dz
    if len(F) and Gx is not None and np.all(np.isfinite(Gx)):
        g[F] = Gx @ M[np.ix_(F, F)]
    return g, 0.5 * (A + A.T), None


def floor_eig(Az, lam, S=None):
    """eigenvalues below the noise floor -> the floor.  The FD noise lives on the slow-slow block (fast rows are exact partials), so
    an eigenvalue moves by at most lam |v_S|^2 to first order (v_S = its eigenvector on the slow coordinates)."""
    w, V = np.linalg.eigh(0.5 * (Az + Az.T))
    fl = lam * (np.sum(V[S] ** 2, 0) if S is not None else 1.0); unres = np.abs(w) < fl
    return np.where(unres, np.maximum(fl, 1e-300), w), V, unres


def tr_solve(gu, Au, Delta, free):
    """max g'u - 1/2 u'Au, |u| <= Delta on the free variables.  Returns (u, dec, on_boundary, w)."""
    d = len(gu); u = np.zeros(d)
    if not free.any(): return u, 0.0, False, None
    w, V = np.linalg.eigh(Au[np.ix_(free, free)]); b = V.T @ gu[free]
    mu0 = max(0.0, -w.min()) * (1 + 1e-9) + (1e-12 * np.abs(w).max() if w.min() <= 0 else 0.0)
    step = lambda mu: V @ (b / (w + mu))
    uF = step(mu0); onb = False
    if np.linalg.norm(uF) > Delta:
        a_, b_ = mu0, mu0 + np.linalg.norm(b) / Delta + np.abs(w).max()
        for _ in range(100):
            mid = 0.5 * (a_ + b_); a_, b_ = (mid, b_) if np.linalg.norm(step(mid)) > Delta else (a_, mid)
        uF = step(b_); onb = True
    u[free] = uF
    wa = np.maximum(np.abs(w), 1e-12 * np.abs(w).max())                    # PD repair (|eig|), as the old pnewton (RESULTS 104d): a
    dec = 0.5 * float(np.sum(b ** 2 / wa))                                # noise-level negative eigenvalue must not make dec infinite
    return u, dec, onb, w


def tr_solve_box(gu, Au, Delta, free, ulo, uhi):
    """Box-constrained trust-region step (active set): max g'u - 1/2 u'Au, |u| <= Delta, ulo <= u <= uhi (the box in step units).
    Solve on the free set; every variable whose step leaves the box is fixed AT its bound, the gradient of the rest is updated
    (g - A u_fixed) and the remaining radius shrinks; repeat.  2026-12-05: replaces clip(x + s u): clipping a Newton step is not
    the constrained optimum -- on the 90-D LCDM start (mnu, two foreground amplitudes on the lower edge) the clipped step had a
    non-positive predicted gain, so the radius loop kept ONE trial and the run stalled 118 nats short ("1 radii").
    Returns (u, on_boundary)."""
    d = len(gu); u = np.zeros(d); fr = free.copy(); onb = False
    for _ in range(d + 1):
        if not fr.any(): break
        fx = ~fr; g2 = gu - Au[:, fx] @ u[fx]
        rem = np.sqrt(max(Delta ** 2 - float(u[fx] @ u[fx]), 0.0)) if np.isfinite(Delta) else np.inf
        if rem <= 0: break
        uf, _, on, _ = tr_solve(g2, Au, rem, fr); onb = onb or on
        out = fr & ((uf < ulo) | (uf > uhi))
        if not out.any():
            u[fr] = uf[fr]; break
        # the step to the nearest bound along uf, then fix the variables that hit first (fraction t of the step)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(uf < ulo, ulo / uf, np.where(uf > uhi, uhi / uf, np.inf))
        t = np.where(out, np.clip(t, 0.0, 1.0), np.inf); hit = out & (t <= t[out].min() * (1 + 1e-12))
        u[hit] = np.where(uf[hit] < ulo[hit], ulo[hit], uhi[hit]); fr = fr & ~hit; onb = True
    return u, onb


def laplace_cov(Az, M, lam, cap=None, S=None):
    """x-unit covariance from the frame Hessian, |eig| floored at the noise bound lam (an unresolved curvature is below lam, so its
    variance is at least 1/lam; the narrowest consistent width is the safe start for EL2O, which widens; broad starts blew it up, sec. 113).
    cap: per-axis sd ceiling (the box sd where the box is finite); an axis wider than its cap is scaled down with its correlations kept."""
    w, V, unres = floor_eig(Az, lam, S); var = 1 / np.abs(w)                  # unresolved: 1/lam, the narrowest width the data allow
    C = M @ ((V * var) @ V.T) @ M.T; C = 0.5 * (C + C.T)
    if cap is not None:
        c = np.minimum(1.0, np.asarray(cap, float) / np.sqrt(np.maximum(np.diag(C), 1e-300))); C = C * np.outer(c, c)
    return C, int(unres.sum())


def select_step(ctx, x, M, cands=(0.25, 0.5, 1.0), tol=0.25):
    """generator, ONE round: full FD Hessians at x with every candidate step (frame-sd units, all directions), then the SMALLEST
    step whose Hessian agrees with the next larger one: || W (A_h - A_2h) W ||_2 < tol, W = |A_2h|^(-1/2) (whitened by the larger
    step's curvature, so every direction counts on its own scale -- including the slow degeneracy directions).  None agree -> the
    largest.  Reason (CAMB hess_check 2026-11-12): CAMB's error at the FD scale is far above ECnoise at small spacings, so the step
    is chosen from the Hessians themselves.  Returns (step, info: per-pair disagreement)."""
    hs = [np.full(ctx.d, float(c)) for c in cands]; parts = [hess_points(ctx, x, M, h) for h in hs]
    Y, G = yield np.concatenate([P for _, P in parts])
    A, o = [], 0
    for (xc, P), h in zip(parts, hs):
        n = len(P); _, Az, _ = hess_parse(ctx, x, xc, M, h, Y[o:o + n], None if G is None else G[o:o + n]); o += n; A.append(Az)
    dis = []
    for a, b in zip(A[:-1], A[1:]):
        if a is None or b is None:
            dis.append(np.inf); continue
        w, V = np.linalg.eigh(b); W = V / np.sqrt(np.maximum(np.abs(w), 1e-3 * np.abs(w).max()))
        dis.append(float(np.linalg.norm(W.T @ (a - b) @ W, 2)))
    pick = next((float(c) for c, d_ in zip(cands, dis) if d_ < tol), float(cands[-1]))
    return pick, dict(cands=list(cands), disagreement=dis, tol=tol)


def calib_steps(ctx, x, M, drop=0.5, say=None):
    """generator, ONE wave: the slow FD steps from MEASURED values.  Along each slow frame direction the symmetric drop
    D(t) = f(xc) - (f(xc + t m_k) + f(xc - t m_k)) / 2 is measured on a ladder of t (0.25 .. 32 frame-sd, 3 points per rung, as many rungs as the pool holds); the step is where |D| = 0.5 nat, i.e. ONE MEASURED sd (D = t^2 / 2 for a Gaussian of unit sd).
    Why (2026-12-06, trace finit_lcdm6): the step used to be hz x the frame sd, and the frame is the optimizer's own previous
    Hessian.  Once that Hessian was too stiff along the w0-wa ridge the step fell to ~0.03 true sd, the second difference (1e-3
    nats) to the CAMB roughness, and the next Hessian was noise again (curvature toward the best fit 2232, -54, 919 vs 8 true):
    Newton stopped 1.2 nats short with a 5-nat slope.  A step tied to measured values cannot enter that loop.
    Returns the steps in frame units (len |S|)."""
    S = ctx.S; nS = len(S); pool = int(getattr(ctx.T, "pool", 0) or 0)
    nr = int(np.clip(pool // (3 * nS) if pool else 8, 8, 16)); L = 0.25 * 2.0 ** (np.arange(nr) * 7.0 / (nr - 1))
    D = M[:, S].T                                                            # row k = one frame-sd along slow direction k
    # each (direction, rung) has its OWN centre, shifted inside the box by its reach (a wall -- mnu at 0 -- would otherwise cap
    # every direction that touches the walled parameter at the distance to the wall); the drop of a Gaussian is centre-free
    C = np.stack([_inside(x, t * np.abs(D[k]), ctx.lo, ctx.hi) for k in range(nS) for t in L])
    E = np.stack([t * D[k] for k in range(nS) for t in L])
    P = np.concatenate([C, C + E, C - E]); ok = np.all((P > ctx.lo) & (P < ctx.hi), 1)
    Y, _ = yield np.where(ok[:, None], P, np.asarray(x, float)[None])
    Y = np.where(ok, np.asarray(Y, float), np.nan).reshape(3, nS, nr)
    Dm = Y[0] - 0.5 * (Y[1] + Y[2])                                          # (nS, nr); nan where a point left the box / failed
    h = np.zeros(nS)
    for k in range(nS):
        v = np.flatnonzero(np.isfinite(Dm[k]))
        if not len(v):
            h[k] = ctx.hz; continue
        hit = v[np.abs(Dm[k, v]) >= drop]
        if len(hit):
            j = hit[0]; t = L[j] * np.sqrt(drop / abs(Dm[k, j]))             # quadratic interpolation inside the bracket
            h[k] = max(t, L[j - 1]) if (j > 0 and j - 1 in v) else t
        else:
            h[k] = L[v[-1]]                                                  # flat as far as the box / ladder allows: the largest step
    (say or ctx.say)(f"    step calibration: slow FD steps {np.array2string(h, precision=2, separator=' ')} frame-sd (one measured sd each)")
    return h


def _trace(ctx, rec):
    """2026-12-06: every iterate's point, gradient, Hessian, frame and trial ladder -> ZAPS_INIT_TRACE (pickle, rewritten each record),
    so a stalled run can be diagnosed offline.  Off unless the environment variable names a file."""
    path = os.environ.get("ZAPS_INIT_TRACE")
    if not path: return
    path = f"{path}.d{ctx.d}"
    tr = ctx.__dict__.setdefault("_trace", []); tr.append(rec)
    with open(path + ".tmp", "wb") as f_: pickle.dump(tr, f_)
    os.replace(path + ".tmp", path)


def measure(ctx, x, M, f, hs=1.0, k=None, it=None):
    """generator: gradient and -Hessian in the frame M at x -> (gz, Az, h); gz None if the stencil stayed non-finite.
    ONE routine for every Hessian of the run (2026-12-07): calibrated slow steps (calib_steps, at THIS point in THIS frame), then
    the stencil, shrinking the offending steps down to the noise-optimal floor while points are non-finite.  The init's final
    re-measurement used to reuse the steps of another point / frame with no shrink loop and crashed when the stencil left the box
    (hsc3i: "Hessian at the chosen optimum is not finite")."""
    h = ctx.steps(f) * hs                          # 2026-12-06: fast directions follow the refinement too (their floor is hmin, far above
                                                   # the machine-precision step that made the fast-fast block garbage on 2026-11-12)
    if getattr(ctx, "calib", False) and len(ctx.S):
        h[ctx.S] = (yield from calib_steps(ctx, x, M)) * hs                   # 2026-12-06: slow steps = one MEASURED sd (calib_steps)
    gz, Az_ = None, None
    for _try in range(6):
        xc, P = hess_points(ctx, x, M, h)
        Y, G = yield P
        gz, Az_, bad = hess_parse(ctx, x, xc, M, h, Y, G)
        if gz is not None: break
        _trace(ctx, dict(k=k, it=it, stencil=True, bad=bad.copy(), finite=np.isfinite(np.asarray(Y, float)), P=P.copy(), h=h.copy()))
        hfl = (3 * max(ctx.eps_f, EPS * max(1.0, abs(f)))) ** (1 / 3)            # noise-optimal step: never shrink a stencil below it
        if not np.any(bad & (h > hfl * (1 + 1e-9))): break
        h = np.where(bad, np.maximum(0.5 * h, hfl), h)
    return gz, Az_, h


class Halt(Exception):
    """thrown into a tr_run generator by drive(): stop now and return the current iterate (status 'halted')."""


# ------------------------------------------------------------------ one run
def tr_run(ctx, k, x, f, M):
    """wrapper: tr_run_ with the Halt hook (drive halts the trailing runs once the run holding the best log p has terminated)."""
    st = {}
    try:
        return (yield from tr_run_(ctx, k, x, f, M, st))
    except Halt:
        return dict(x=st.get("x", x), f=float(st.get("f", f)), Az=None, M=st.get("M", M), h=st.get("h"), status="halted", iters=st.get("it", 0),
                    hist=st.get("hist", []), cands=st.get("cands", []))


def tr_run_(ctx, k, x, f, M, st):
    """generator: trust-region Newton from (x, f) in the initial frame M.  Returns a result dict; status:
       dec        PD-repaired Newton decrement < dec_tol (predicted remaining gain; 0.5 nat = the CAMB FD noise floor, RESULTS 104d)
       noise      decrement < 2x its expectation from gradient noise alone (noise-limited, a normal exit)
       gain       the best measured trial gained < dec_tol on two consecutive iterations (a normal exit; flat / box-limited directions)
       resolution no trial step with a measurable predicted gain was accepted, even after shrinking the FD steps to the
                  noise-optimal size (the derivatives cannot be estimated better at this noise level)
       stencil    the Hessian stencil stayed non-finite after shrinking the offending steps twice
       maxit      iteration safeguard"""
    d, lo, hi = ctx.d, ctx.lo, ctx.hi; Delta, status, it, Az, h, hist = None, "maxit", 0, None, None, []; Maz, xaz = M, None; cands = []
    small = 0                                      # consecutive iterations whose best MEASURED trial gained < dec_tol (status 'gain')
    hs = 1.0                                       # FD-step scale: halved when no trial makes measurable progress (model failure), back up on success
    for it in range(1, ctx.max_it + 1):
        st.update(x=x, f=f, M=M, h=h, it=it - 1, hist=hist, cands=cands)   # the state a Halt returns (the last accepted iterate)
        gz, Az_, h = yield from measure(ctx, x, M, f, hs, k, it)
        if gz is None:
            status = "stencil"; break
        Az = Az_; Maz, xaz = M, x; lam = ctx.noise_bound(h, f)
        w, V = np.linalg.eigh(0.5 * (Az + Az.T))
        # Laplace mass of the iterate (2026-12-04): log p + log of the Gaussian volume, -1/2 log det A_x (+ const); -inf at a saddle.
        #   Picks the point whose neighbourhood carries the most probability, not the highest density: on a funnel log p rises down
        #   the neck while the volume shrinks faster (at x = 0 the mass is the MARGINAL log p(v)).
        mass = float(f - 0.5 * np.sum(np.log(w)) + np.linalg.slogdet(M)[1]) if w.min() > 0 else -np.inf
        cands.append(dict(x=x.copy(), f=float(f), Az=Az, M=M, h=h, mass=mass, it=it))
        # Stein typical-set stop (2026-12-04, init.stop=stein): E_p|grad log p|^2 = E_p[-tr Hess log p] (integration by parts), so
        #   R = |g|^2 / (-tr H) ~ 1 on typical points, >> 1 outside, -> 0 at a mode or down a funnel neck.  Measured in the current
        #   frame (affine-invariant up to the frame); the first iterate with R <= 1 is in the typical set: stop there (no concavity
        #   needed -- a funnel's Hessian is indefinite over most of its mass).  Neal d10 offline: every seed gets a run into the body.
        trz = float(np.trace(Az)); R = float(gz @ gz) / trz if trz > 0 else np.inf
        if getattr(ctx, "stein", False) and R <= 1.0:
            ctx.say(f"    run {k} it {it}: STEIN stop R {R:.3g} (log p {f:.6g})"); status = "stein"; break                            # RAW model for the step (as the old newton_tr): flooring
        # weak curvatures at the noise bound shrank ridge steps ~400x on CAMB w0wa (2026-11-12); the trust region guards bad steps
        Mi = np.linalg.inv(M); Ax = Mi.T @ ((V * w) @ V.T) @ Mi; g = Mi.T @ gz            # model in x units
        s = np.sqrt(np.sum(M ** 2, 1))                                        # TR scaling: frame sd per axis
        free = ~(((x <= lo) & (g < 0)) | ((x >= hi) & (g > 0)))
        Au = s[:, None] * Ax * s[None, :]; gu = s * g
        u, dec, onb, wfree = tr_solve(gu, Au, np.inf, free)
        sgz = np.maximum(ctx.eps_f, EPS * max(1.0, abs(f))) / (np.sqrt(2) * h)
        if len(ctx.F): sgz[ctx.F] = 0.0
        Sg = Mi.T @ np.diag(sgz ** 2) @ Mi; Sgu = (s[:, None] * Sg * s[None, :])[np.ix_(free, free)]
        dec_noise = 0.5 * float(np.trace(np.linalg.solve(Au[np.ix_(free, free)], Sgu))) if wfree is not None and wfree.min() > 0 else 0.0
        ctx.state[k] = (x, f, Mi.T @ ((V * np.abs(w)) @ V.T) @ Mi)
        hist.append((it, float(f), float(dec), float(dec_noise)))
        _trace(ctx, dict(k=k, it=it, x=x.copy(), f=float(f), gz=gz, Az=Az, M=M.copy(), h=h.copy(), dec=float(dec), dec_noise=float(dec_noise), free=free.copy()))
        if dec < ctx.dec_tol:
            status = "dec"; break
        if dec < 2 * dec_noise:
            status = "noise"; break
        if Delta is None:
            Delta = float(np.linalg.norm(u)) if (wfree is not None and wfree.min() > 0) else float(np.sqrt(d))   # Newton step only if PD
        floor = ctx.r + 4 * EPS * max(1.0, abs(f))                         # a predicted gain below this is not measurable
        radii, U, ON, Xt = [], [], [], []; r = 2 * Delta
        while len(radii) < 64:                                                 # 2 Delta, Delta, ... down to the measurable floor
            ur, on = tr_solve_box(gu, Au, r, free, (lo - x) / s, (hi - x) / s); xt = np.clip(x + s * ur, lo, hi); ut = (xt - x) / s
            if radii and float(gu @ ut - 0.5 * ut @ Au @ ut) < floor: break
            radii.append(r); Xt.append(xt); U.append(ut); ON.append(on); r *= 0.5
        Xt = np.stack(Xt); Yt, _ = yield Xt
        _trace(ctx, dict(k=k, it=it, trial=True, radii=list(radii), Xt=Xt.copy(), Yt=np.asarray(Yt, float).copy(), pred=[float(gu @ u_ - 0.5 * u_ @ Au @ u_) for u_ in U]))
        acc = None
        for j, (u_, yt) in enumerate(zip(U, Yt)):
            pred = float(gu @ u_ - 0.5 * u_ @ Au @ u_)
            # 2026-12-06: a trial is progress only if its MEASURED gain is above the noise of a difference (ctx.r = 2 sd) and at least
            #   10% of the prediction.  The old test, (gain + r) / (pred + r) >= 0.1, passed every step with pred < 9 r whatever
            #   its gain (0.5 at pred = r, gain 0): the smallest rung of the ladder always "succeeded", so a wrong model was never
            #   re-measured -- the 90-D LCDM-start run crept at +-0.001 nats for 30 iterations with 12 nats still predicted.
            rho = (yt - f) / pred if (np.isfinite(yt) and pred > 0) else -1.0
            if rho >= 0.1 and (yt - f) > ctx.r and (acc is None or yt > Yt[acc[0]]):
                acc = (j, rho, u_)                     # 2026-12-06: the BEST measured trial (all are paid), not the first that passes
        # 2026-12-07 measured-gain stop: dec_tol is the gain we do not care about.  The decrement is the MODEL's claim; the ladder of
        #   trial radii (2 Delta down to the measurable floor, all paid) is the fact.  Two consecutive iterations -- each with its own
        #   freshly measured Hessian -- whose best trial gained < dec_tol: no step this model can propose is worth dec_tol.
        #   HSC Y3 (hsc1/hsc2): 4 of the 6 slow parameters are box-limited (flat, slightly convex: eig -0.35); the PD-repaired
        #   decrement stayed at 1.2 while measured gains were 0.001-0.08 per iteration, for 3-8 iterations per run.
        gbest = max(0.0, float(np.max(np.where(np.isfinite(Yt), Yt, -np.inf)) - f)) if acc is not None else 0.0
        small = small + 1 if gbest < ctx.dec_tol else 0
        if acc is None and small >= 2:
            ctx.say(f"    run {k} it {it}: log p {f:.6g}, no trial accepted; measured gain < {ctx.dec_tol:g} twice (dec {dec:.3g})"); status = "gain"; break
        if acc is None:
            ctx.say(f"    run {k} it {it}: log p {f:.6g}, no trial accepted ({len(radii)} radii from {radii[0]:.3g}) dec {dec:.3g} eig {w.min():.3g}..{w.max():.3g} h x{hs:.2g}")
            hmin = (3 * max(ctx.eps_f, EPS * max(1.0, abs(f)))) ** (1 / 3)    # noise-optimal GRADIENT step at unit third derivative
            if ctx.hz * hs <= hmin * (1 + 1e-9):                               # already at the noise-optimal step: cannot do better
                status = "resolution"; break
            hs = max(0.5 * hs, hmin / ctx.hz); Delta = None; continue         # re-estimate g, A at the same x with smaller steps (>= hmin)
        j, rho, u_ = acc; nu = float(np.linalg.norm(u_))
        ctx.say(f"    run {k} it {it}: log p {f:.6g} -> {float(Yt[j]):.6g} (gain {float(Yt[j]) - f:.3g}) rho {rho:.2f} |u| {nu:.3g} radius {radii[j]:.3g} "
                f"(trial {j + 1}/{len(radii)}) dec {dec:.3g} eig {w.min():.3g}..{w.max():.3g} h x{hs:.2g}")
        # (2026-12-06: the step is no longer raised back after a good trial -- finit_lcdm4 it 20-21: h x0.5 gave 4 good steps, the
        #  rule put it back to x1 and the very next model failed again.  A refined step stays until the run ends.)
        Delta = 0.25 * nu if rho < 0.25 else (2 * radii[j] if (rho > 0.75 and ON[j]) else radii[j])
        if small >= 2:
            # the last sub-tolerance step is NOT taken: x keeps the Hessian just measured at it (no extra round).  Taking it left the
            #   caller to re-measure with the old frame and steps at the new point, where the stencil left the box (hsc3i crashed:
            #   "Hessian at the chosen optimum is not finite"); what is forfeited is < dec_tol by definition.
            ctx.say(f"    run {k} it {it}: measured gain < {ctx.dec_tol:g} twice ({gbest:.3g} now, dec {dec:.3g}); stopping at log p {f:.6g}")
            status = "gain"; break
        x, f = Xt[j], float(Yt[j])
        ctx.__dict__.setdefault("fcur", {})[k] = f     # the halt test compares against the CURRENT log p (ctx.state is one step stale)
        M_new = ctx.frame(Ax); s_new = np.sqrt(np.sum(M_new ** 2, 1))
        Delta *= np.linalg.norm(s * u_ / s_new) / max(nu, 1e-300); M = M_new
    same = xaz is not None and np.array_equal(xaz, x)
    return dict(x=x, f=float(f), Az=Az if same else None, M=Maz if same else M, h=h, status=status, iters=it, hist=hist, cands=cands)


# ------------------------------------------------------------------ lockstep driver
def drive(target, gens, ctx=None, merge=True):
    """advance generators in lockstep: every round concatenates their requests into ONE target evaluation.  Returns
    ({key: return value, None for a run stopped as a duplicate}, [merged keys])."""
    fast = len(target.fast_idx) > 0
    out, pend, merged = {}, {}, []
    for k, g in gens.items():
        try: pend[k] = next(g)
        except StopIteration as e: out[k] = e.value
    while pend:
        keys = list(pend); sizes = [len(pend[k]) for k in keys]; X = np.concatenate([pend[k] for k in keys])
        Y, G = target.fast_grad(X) if fast else (target.logp(X), None)
        off = 0; new = {}
        for k, n in zip(keys, sizes):
            try: new[k] = gens[k].send((Y[off:off + n], None if G is None else G[off:off + n]))
            except StopIteration as e: out[k] = e.value
            off += n
        pend = new
        if ctx is not None and getattr(ctx, "halt", False) and pend:
            # 2026-12-07 (port of the 2026-11-19 halt_trailing rule): once a run has TERMINATED normally at a log p no pending run
            #   has reached, the pending runs are trailing: halt them at their current iterate.  HSC Y3 (hsc1): the best run ended
            #   after 4 iterations; the other two crawled 8 more (gains 0.002-0.07 nats, 1.9 min) and never overtook it.
            done = [r["f"] for r in out.values() if r is not None and r.get("status") in ("dec", "noise", "gain", "stein")]
            if done and all(k_ in ctx.state and max(ctx.state[k_][1], getattr(ctx, "fcur", {}).get(k_, -np.inf)) <= max(done) for k_ in pend):
                for k_ in list(pend):
                    try: gens[k_].throw(Halt())
                    except StopIteration as e: out[k_] = e.value
                    pend.pop(k_, None)
                    ctx.say(f"    run {k_}: halted (trailing the terminated best run, log p {max(done):.6g})")
        if merge and ctx is not None and len(pend) > 1:
            live = [k for k in pend if k in ctx.state]
            for a in live:
                for b in live:
                    if a == b or a in merged or b in merged: continue
                    xa, fa, Aa = ctx.state[a]; xb, fb, _ = ctx.state[b]
                    if fa >= fb and float((xb - xa) @ Aa @ (xb - xa)) < 1.0:
                        merged.append(b); gens[b].close(); pend.pop(b, None); out[b] = None
    return out, merged
