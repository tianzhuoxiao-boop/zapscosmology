"""Trust-region FD Newton for the posterior mode, built for an MPI pool of CAMB evaluations.

Validated on real CAMB (w0wa+mnu, DESI DR2 BAO + lite CMB, 4 Perlmutter nodes, job 61214256): from the LCDM best fit to the
cobaya w0wa+mnu minimum in 2-5 Newton iterations (see the README note on LESSONS references).  Numerically identical to the
validated gradfree_laps/gfl/optim.py (2026-11-12); research-only paths removed.

Pieces (with references):
  noise level    ECnoise (More & Wild 2011) along each slow axis at small spacings.  Used for the noise floors only: CAMB's error
                 at the FD scale is ~1000x larger than ECnoise sees (LESSONS: FD step).
  FD step        chosen from full Hessians at 0.25 / 0.5 / 1 frame-sd (select_step): the smallest step whose Hessian agrees with
                 the next larger one, whitened, in every direction including the slow degeneracy directions.
  frame          FD Hessians are taken along the eigen-directions of the current Hessian estimate, each scaled to its own sd
                 (block-LDL: slow directions on their MARGINAL scale, fast nuisance directions on their own axes).
  Hessian        symmetric 2-point cross stencil on the slow block (1 + 2d + |S|(|S|-1) points); fast rows from exact (JAX)
                 partials, differenced with the same step.
  TR subproblem  exact eigen solve with a Levenberg shift onto the radius (More & Sorensen 1983), RAW Hessian (no flooring).
  bounds         projected Newton active set (Bertsekas 1982) on an open box.
  acceptance     rho = (df + r)/(pred + r), r = 2 sqrt2 eps (Berahas, Byrd & Nocedal 2019); accept rho >= .1.
  stop           PD-repaired Newton decrement (|eigenvalues|) < dec_tol = 0.5 nat: the CAMB FD noise floor.

Every stage is a generator: it yields a batch of points and receives (log p, fast partials), so several runs share one MPI
round (`drive`).  Wall time on a pool = number of rounds x one CAMB evaluation.
"""
import numpy as np

EPS = np.finfo(float).eps


def open_box(lo, hi, rel=1e-9):
    """the box shrunk by rel x width: a prior edge need not be a valid theory point (CAMB fails at mnu = 0 exactly)."""
    w = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
    return np.where(np.isfinite(lo), lo + rel * w, lo), np.where(np.isfinite(hi), hi - rel * w, hi)


def _inside(c, reach, lo, hi):
    """shift centre c so that c +- reach (per axis) stays in the box (where the box is wide enough)."""
    ok = hi - lo > 2.002 * reach
    return np.where(ok, np.clip(c, lo + 1.001 * reach, hi - 1.001 * reach), c)


# ------------------------------------------------------------------ probe (one round at the start)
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
    """generator, ONE round, along the columns D[:, k] (k in idx):
      noise  ECnoise tables of m+1 points at each spacing; eps_k from the first spacing that resolves (0 if none).
      curv   -(second difference) along the axis on a step ladder (the axis scale for the starting frame).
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
    """shared settings of the Newton runs: box, slow (S) / fast (F) indices, prior scales smax, noise level eps_f, FD step hz."""
    def __init__(self, target, smax, eps_f, dec_tol=0.5, max_it=60, hz=0.5, say=None):
        self.d = target.d; self.lo, self.hi = open_box(target.lo, target.hi)
        self.S, self.F = target.slow_idx, target.fast_idx; self.smax = np.asarray(smax, float)
        self.hz = float(hz)                        # FD step in frame-sd units (select_step)
        self.eps_f = float(eps_f); self.r = 2 * np.sqrt(2) * self.eps_f
        self.dec_tol, self.max_it = dec_tol, max_it
        self.say = say or (lambda *_: None)        # one line per Newton iteration
        self.cur = {}                              # run -> current log p (tr_run publishes it; the driver's halt rule reads it)

    def frame(self, A):
        """M (x = x0 + M z), the block-LDL frame of A = -Hessian.  Fast block: eigenvectors of A_FF scaled to their sd.  Slow
        directions: eigenvectors of the Schur complement A_SS - A_SF A_FF^-1 A_FS (the MARGINAL precision of the slow block) scaled to
        their sd, each carrying the fast shift B = -A_FF^-1 A_FS that keeps the fast block at its conditional optimum.  Each sd is
        capped at the prior scale."""
        d, S, F = self.d, self.S, self.F; M = np.zeros((d, d)); As = 0.5 * (A + A.T)
        def whiten(P, idx):
            w, V = np.linalg.eigh(P); sd = 1 / np.sqrt(np.maximum(np.abs(w), 1e-300)); cap = np.sqrt((V ** 2).T @ self.smax[idx] ** 2)
            return V * np.minimum(sd, cap), w, V
        if len(F):
            LF, wF, VF = whiten(As[np.ix_(F, F)], F); M[np.ix_(F, F)] = LF
            AFFi = (VF / np.where(np.abs(wF) > 1e-12 * np.abs(wF).max(), np.abs(wF), np.inf)) @ VF.T   # |eig| pseudo-inverse
            B = -AFFi @ As[np.ix_(F, S)] if len(S) else np.zeros((len(F), 0))
        if len(S):
            P = As[np.ix_(S, S)] + (As[np.ix_(S, F)] @ B if len(F) else 0.0)
            LS, _, _ = whiten(0.5 * (P + P.T), S); M[np.ix_(S, S)] = LS
            if len(F): M[np.ix_(F, S)] = B @ LS
        return M

    def steps(self, f):
        """FD steps in frame units: hz on EVERY direction.  Fast directions difference the JAX partials, which are exact at one
        point's CAMB but come from different workers' CAMB runs, so they need the same step as the values (LESSONS)."""
        return np.full(self.d, self.hz)

    def noise_bound(self, h, f):
        """expected spectral norm of the FD-noise matrix of the frame Hessian (Bandeira & van Handel 2016): 2 max row norm.
        Entry sd: diagonal sqrt(6) eps/h^2; off-diagonal (2-point cross stencil) sqrt(10) eps/(2 h_i h_j)."""
        S = self.S
        if not len(S): return 1e-300
        e = max(self.eps_f, EPS * max(1.0, abs(f))) * np.ones(len(S)); hs = h[S]
        M = np.sqrt(10 * np.outer(e, e)) / (2 * np.outer(hs, hs)); np.fill_diagonal(M, np.sqrt(6) * e / hs ** 2)
        return float(2 * np.sqrt(np.max(np.sum(M ** 2, 1))))


def hess_points(ctx, x, M, h):
    """FD Hessian stencil at x (centre moved inside the box if needed): centre, +-each frame direction, symmetric slow pairs."""
    S = ctx.S; E = (M * h[None, :]).T                                       # row k = step along frame direction k
    ii, jj = np.triu_indices(len(S), 1); si, sj = S[ii], S[jj]
    reach = np.abs(E).max(0) * (2 if len(si) else 1)
    xc = _inside(x, reach, ctx.lo, ctx.hi)
    C = [xc + E[si] + E[sj], xc - E[si] - E[sj]] if len(si) else []
    return xc, np.concatenate([xc[None], xc + E, xc - E] + C)


def hess_parse(ctx, x, xc, M, h, Y, G):
    """gradient and -Hessian IN THE FRAME (z units) at x, from stencil values Y (+ fast partials G).  Returns (gz, Az, bad)."""
    d, S, F = ctx.d, ctx.S, ctx.F
    fc, yp, ym = Y[0], Y[1:d + 1], Y[d + 1:2 * d + 1]; Yc = Y[2 * d + 1:]
    bad = ~(np.isfinite(yp) & np.isfinite(ym))
    ii, jj = np.triu_indices(len(S), 1); si, sj = S[ii], S[jj]
    if len(si):
        c2 = Yc.reshape(2, -1); bc = ~np.all(np.isfinite(c2), 0); bad[si[bc]] = True; bad[sj[bc]] = True
    if len(F) and G is not None:
        bad |= ~np.all(np.isfinite(G[1:d + 1]) & np.isfinite(G[d + 1:2 * d + 1]), 1)
    if not np.isfinite(fc) or bad.any():
        return None, None, bad
    g = (yp - ym) / (2 * h); A = np.zeros((d, d))
    A[S, S] = -(yp[S] + ym[S] - 2 * fc) / h[S] ** 2
    if len(si):
        # f(+i+j) + f(-i-j) - f(+i) - f(-i) - f(+j) - f(-j) + 2 f0 = 2 h_i h_j f_ij + O(h^4)
        A[si, sj] = A[sj, si] = -(c2[0] + c2[1] - yp[si] - ym[si] - yp[sj] - ym[sj] + 2 * fc) / (2 * h[si] * h[sj])
    if len(F):
        MF = M[np.ix_(F, F)]                                                # partials are d/dx_F; d/dz_F = MF^T d/dx_F
        g[F] = G[0] @ MF; HF = (G[1:d + 1] - G[d + 1:2 * d + 1]) / (2 * h[:, None]) @ MF   # (d, |F|): d/dz_k of dlogp/dz_F
        A[F, :] = -HF.T; A[:, F] = -HF; A[np.ix_(F, F)] = -0.5 * (HF[F] + HF[F].T)
    dz = np.linalg.solve(M, x - xc)
    g = g - A @ dz
    return g, 0.5 * (A + A.T), None


def floor_eig(Az, lam, S=None):
    """eigenvalues below the noise floor -> the floor (fast rows are exact partials: the noise lives on the slow block)."""
    w, V = np.linalg.eigh(0.5 * (Az + Az.T))
    fl = lam * (np.sum(V[S] ** 2, 0) if S is not None else 1.0); unres = np.abs(w) < fl
    return np.where(unres, np.maximum(fl, 1e-300), w), V, unres


def tr_solve(gu, Au, Delta, free):
    """max g'u - 1/2 u'Au, |u| <= Delta on the free variables.  Returns (u, dec, on_boundary, w); dec is PD-repaired (|eig|)."""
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
    wa = np.maximum(np.abs(w), 1e-12 * np.abs(w).max())                    # PD repair: a noise-level negative eigenvalue must
    dec = 0.5 * float(np.sum(b ** 2 / wa))                                # not make the decrement infinite
    return u, dec, onb, w


def laplace_cov(Az, M, lam, cap=None, S=None):
    """x-unit covariance from the frame Hessian, |eig| floored at the noise bound lam; cap = per-axis sd ceiling (box sd),
    applied with the correlations kept.  Returns (cov, number of unresolved directions)."""
    w, V, unres = floor_eig(Az, lam, S); var = 1 / np.abs(w)
    C = M @ ((V * var) @ V.T) @ M.T; C = 0.5 * (C + C.T)
    if cap is not None:
        c = np.minimum(1.0, np.asarray(cap, float) / np.sqrt(np.maximum(np.diag(C), 1e-300))); C = C * np.outer(c, c)
    return C, int(unres.sum())


def select_step(ctx, x, M, cands=(0.25, 0.5, 1.0), tol=0.25):
    """generator, ONE round: full FD Hessians at x for each candidate step (frame-sd units, all directions); the SMALLEST step
    whose Hessian agrees with the next larger one, || W (A_h - A_2h) W ||_2 < tol with W = |A_2h|^(-1/2).  None agree -> the
    largest.  Returns (step, info)."""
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


# ------------------------------------------------------------------ one Newton run
def tr_run(ctx, k, x, f, M):
    """generator: trust-region Newton from (x, f) in the initial frame M.  Returns a dict (x, f, Az, M, h, status, iters, hist).
    status: dec (PD-repaired decrement < dec_tol), noise (decrement at its gradient-noise level), resolution (no measurable
    trial step even at the noise-optimal FD step), stencil (non-finite Hessian stencil), maxit, halted (Halt thrown in by the driver:
    the leading run had terminated above this one).  The current log p is published in ctx.cur[k] for the driver's halt rule."""
    st = dict(x=x, f=f, Az=None, h=None, Maz=M, xaz=None, M=M, it=0, status="maxit", hist=[]); ctx.cur[k] = float(f)
    try:
        yield from _tr_iter(ctx, k, x, f, M, st)
    except Halt:
        st["status"] = "halted"
    x, f, Az, h, Maz, xaz, M, it, status, hist = (st[q] for q in ("x", "f", "Az", "h", "Maz", "xaz", "M", "it", "status", "hist"))
    same = xaz is not None and np.array_equal(xaz, x)
    return dict(x=x, f=float(f), Az=Az if same else None, M=Maz if same else M, h=h, status=status, iters=it, hist=hist)


class Halt(Exception):
    """thrown into a tr_run generator by the driver: stop now, return the current point."""


def _tr_iter(ctx, k, x, f, M, st):
    """the Newton iterations of tr_run; all state the return needs is kept in st (so a Halt can return it)."""
    d, lo, hi = ctx.d, ctx.lo, ctx.hi; Delta, hist = None, st["hist"]
    hs = 1.0                                       # FD-step scale: x1/4 when every trial fails, back up on success
    for it in range(1, ctx.max_it + 1):
        st["it"] = it
        h = ctx.steps(f) * hs
        if len(ctx.F): h[ctx.F] = ctx.steps(f)[ctx.F]
        st["h"] = h
        for _try in range(3):
            xc, P = hess_points(ctx, x, M, h)
            Y, G = yield P
            gz, Az_, bad = hess_parse(ctx, x, xc, M, h, Y, G)
            if gz is not None: break
            h = np.where(bad, 0.25 * h, h); st["h"] = h
        else:
            st["status"] = "stencil"; return
        Az = Az_; Maz, xaz = M, x; st.update(Az=Az, h=h, Maz=Maz, xaz=xaz)
        w, V = np.linalg.eigh(0.5 * (Az + Az.T))                            # RAW model for the step (LESSONS: no flooring)
        Mi = np.linalg.inv(M); Ax = Mi.T @ ((V * w) @ V.T) @ Mi; g = Mi.T @ gz
        s = np.sqrt(np.sum(M ** 2, 1))                                        # TR scaling: frame sd per axis
        free = ~(((x <= lo) & (g < 0)) | ((x >= hi) & (g > 0)))
        Au = s[:, None] * Ax * s[None, :]; gu = s * g
        u, dec, onb, wfree = tr_solve(gu, Au, np.inf, free)
        sgz = np.maximum(ctx.eps_f, EPS * max(1.0, abs(f))) / (np.sqrt(2) * h)
        if len(ctx.F): sgz[ctx.F] = 0.0
        Sg = Mi.T @ np.diag(sgz ** 2) @ Mi; Sgu = (s[:, None] * Sg * s[None, :])[np.ix_(free, free)]
        dec_noise = 0.5 * float(np.trace(np.linalg.solve(Au[np.ix_(free, free)], Sgu))) if wfree is not None and wfree.min() > 0 else 0.0
        hist.append((it, float(f), float(dec), float(dec_noise)))
        if dec < ctx.dec_tol:
            st["status"] = "dec"; return
        if dec < 2 * dec_noise:
            st["status"] = "noise"; return
        if Delta is None:
            Delta = float(np.linalg.norm(u)) if (wfree is not None and wfree.min() > 0) else float(np.sqrt(d))   # Newton step only if PD
        floor = ctx.r + 4 * EPS * max(1.0, abs(f))                         # a predicted gain below this is not measurable
        radii, U, ON, Xt = [], [], [], []; r = 2 * Delta
        while len(radii) < 64:                                             # 2 Delta, Delta, ... down to the measurable floor
            ur, _, on, _ = tr_solve(gu, Au, r, free); xt = np.clip(x + s * ur, lo, hi); ut = (xt - x) / s
            if radii and float(gu @ ut - 0.5 * ut @ Au @ ut) < floor: break
            radii.append(r); Xt.append(xt); U.append(ut); ON.append(on); r *= 0.5
        Xt = np.stack(Xt); Yt, _ = yield Xt
        acc = None
        for j, (u_, yt) in enumerate(zip(U, Yt)):
            pred = float(gu @ u_ - 0.5 * u_ @ Au @ u_)
            rho = ((yt - f) + ctx.r) / (pred + ctx.r) if (np.isfinite(yt) and pred > 0) else -1.0
            if rho >= 0.1:
                acc = (j, rho, u_); break
        if acc is None:
            ctx.say(f"    run {k} it {it}: log p {f:.6g}, no trial accepted ({len(radii)} radii from {radii[0]:.3g}) dec {dec:.3g} "
                    f"eig {w.min():.3g}..{w.max():.3g} h x{hs:.2g}")
            hmin = (3 * max(ctx.eps_f, EPS * max(1.0, abs(f)))) ** (1 / 3)    # noise-optimal gradient step
            if ctx.hz * hs <= hmin * (1 + 1e-9):                               # already there: cannot do better
                st["status"] = "resolution"; return
            hs = max(0.25 * hs, hmin / ctx.hz); Delta = None; continue         # same x, smaller steps (>= hmin)
        j, rho, u_ = acc; nu = float(np.linalg.norm(u_))
        ctx.say(f"    run {k} it {it}: log p {f:.6g} -> {float(Yt[j]):.6g} (gain {float(Yt[j]) - f:.3g}) rho {rho:.2f} |u| {nu:.3g} "
                f"radius {radii[j]:.3g} (trial {j + 1}/{len(radii)}) dec {dec:.3g} eig {w.min():.3g}..{w.max():.3g} h x{hs:.2g}")
        if rho > 0.75: hs = min(1.0, 2 * hs)
        Delta = 0.25 * nu if rho < 0.25 else (2 * radii[j] if (rho > 0.75 and ON[j]) else radii[j])
        x, f = Xt[j], float(Yt[j]); ctx.cur[k] = f; st.update(x=x, f=f)
        M_new = ctx.frame(Ax); s_new = np.sqrt(np.sum(M_new ** 2, 1))
        Delta *= np.linalg.norm(s * u_ / s_new) / max(nu, 1e-300); M = M_new; st["M"] = M


# ------------------------------------------------------------------ lockstep driver
def drive(target, gens, halt=None):
    """advance generators in lockstep: every round concatenates their requests into ONE target evaluation (one MPI round).
    halt(done, pending) -> keys of pending generators to stop (Halt is thrown into them; they return their current state).
    Returns {key: generator return value}."""
    fast = len(target.fast_idx) > 0
    out, pend = {}, {}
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
        if halt is not None and pend:
            for k in halt(out, list(pend)):
                try: gens[k].throw(Halt())
                except StopIteration as e: out[k] = e.value; pend.pop(k)
    return out


def drive1(target, gen):
    return drive(target, {0: gen})[0]
