"""Stop rules.  A rule is a class registered by name; the stage calls it and acts on what it returns.

Exploration rules:  rule = EXPLORE_STOPS[name](explorer, **opts);  rule.tick(due) -> None | "stop" | ("T", new_T)
    tick() runs every `diag_every` steps; due = a stop check is due (every `stop_check` calls/chain).
    The explorer exposes its paid measurement history (all per measurement, chains N, directions k):
      X (N,d) states, G (N,k) paid directional derivatives, PD (N,k) surrogate prediction of G before the refit,
      FLO (N,k) numerical floor of that prediction, L (N,k) paid log p at the state, TV (N,) mean paid log p,
      plus calls (per chain), eps_hist, N, d, k.
Production rules:   rule = PRODUCTION_STOPS[name](**opts);  rule.check(chain, t, nchain, seed) -> (stop, info)
To add one: write the class, decorate it with @explore_stop("name") / @production_stop("name"), name it in the config.
"""
import numpy as np
from scipy.stats import norm, chi2

EXPLORE_STOPS, PRODUCTION_STOPS = {}, {}


def explore_stop(name):
    def reg(c):
        EXPLORE_STOPS[name] = c; return c
    return reg


def production_stop(name):
    def reg(c):
        PRODUCTION_STOPS[name] = c; return c
    return reg


# ---------------- shared statistics ----------------
def rridge(C, c):
    dg = np.abs(np.diag(C)); dg = np.where(dg > 0, dg, dg.max() if dg.max() > 0 else 1.0)
    return C + c * np.diag(dg)


def band_lim(VY, d):
    """-log p limit of the typical set: median of the last quarter of paid -log p + chi2_d(.9999)/2"""
    vy = VY[np.isfinite(VY)]; vy = vy[-max(1, len(vy) // 4):]
    return float(np.median(-vy)) + chi2.ppf(0.9999, d) / 2


def d2(Lm, N):
    """shift of the median paid -log p between the last two 25-measurement windows, in IQR units (inf if not enough data)"""
    if len(Lm) < 50:
        return np.inf
    with np.errstate(all="ignore"):
        FL = np.nanmean(np.stack(Lm), 2) if np.ndim(Lm[0]) == 2 else np.stack(Lm)
    w1, w2 = -FL[-50:-25].ravel(), -FL[-25:].ravel(); w1, w2 = w1[np.isfinite(w1)], w2[np.isfinite(w2)]
    if len(w1) < N or len(w2) < N:
        return np.inf
    return float(abs(np.median(w2) - np.median(w1)) / max(np.subtract(*np.percentile(np.r_[w1, w2], [75, 25])), 1e-12))


def preq_gain(G, PD, FLO, t, W, N, B=200):
    """prequential RMS FD error (surrogate before each refit vs the newly paid FDs) over the last W measurements (A) vs the W before (H).
    Returns (gain = q_H - q_A, its chain-bootstrap SE, q_A, numerical floor over A)."""
    def q(G_, P_):
        o = np.isfinite(G_) & np.isfinite(P_)
        return np.sqrt(np.sum((P_ - G_)[o] ** 2) / max(np.sum(G_[o] ** 2), 1e-300)) if o.any() else np.nan
    GA, PA = np.stack(G[t - W:t]), np.stack(PD[t - W:t]); GH, PH = np.stack(G[t - 2 * W:t - W]), np.stack(PD[t - 2 * W:t - W])
    one = lambda ca, ch: q(GH[:, ch], PH[:, ch]) - q(GA[:, ca], PA[:, ca])
    rng = np.random.default_rng(t)
    se = float(np.nanstd([one(rng.integers(0, N, N), rng.integers(0, N, N)) for _ in range(B)]))
    FA = np.stack(FLO[t - W:t]).ravel(); Gr = GA.ravel(); o = np.isfinite(FA) & np.isfinite(Gr)
    qf = float(np.sqrt(np.sum(FA[o] ** 2) / max(np.sum(Gr[o] ** 2), 1e-300))) if o.any() else 0.0
    return float(one(np.arange(N), np.arange(N))), se, q(GA, PA), qf


def _xfit_gw(XA, XH, N, d, rng, B):
    """2026-12-04 cross-fitted mean log width ratio XA vs XH on principal axes: axes from one half of the chains, widths measured on
    the OTHER half, both ways averaged.  Same-window axes are biased narrow (the window's own smallest eigen-directions; at d 90 with
    ~460 effective samples the guard read -0.09 +- 0.004 'narrowing' while independent axes gave +0.02: freal1 checkpoint).
    Returns (growth, chain-bootstrap SE within halves)."""
    h = np.arange(N) % 2 == 0; I0, I1 = np.flatnonzero(h), np.flatnonzero(~h)
    def axes(I):
        return np.linalg.eigh(rridge(np.cov(XA[:, I].reshape(-1, d).T), 1e-12))[1]
    Q0, Q1 = axes(I0), axes(I1)
    def g(Q, ca, ch):
        return np.mean(np.log((XA[:, ca].reshape(-1, d) @ Q).std(0) / (XH[:, ch].reshape(-1, d) @ Q).std(0)))
    est = lambda j0, j1: 0.5 * (g(Q0, j1, j1) + g(Q1, j0, j0))
    bs = [est(rng.choice(I0, len(I0)), rng.choice(I1, len(I1))) for _ in range(B)]
    return float(est(I0, I1)), float(np.std(bs))


def width_growth(X, t, N, d, a=0, B=100):
    """log width growth of the measured states, last quarter vs second quarter of measurements since index a, on the principal
    axes of the recent window; chain bootstrap SE.  (nan, nan) if too few measurements."""
    n = t - a; a0, h0, h1 = a + 3 * n // 4, a + n // 4, a + n // 2
    if h1 - h0 < 2:
        return np.nan, np.nan
    XA, XH = np.stack(X[a0:t]), np.stack(X[h0:h1])
    return _xfit_gw(XA, XH, N, d, np.random.default_rng(t + 1), B)


def width_growth_tau(X, t, N, d, a=0, c=5, B=100):
    """2026-12-04 log width growth between ADJACENT windows of w = ceil(c * tau_x) measurements, tau_x = max Geyer IAT of the chain
    positions on the principal axes (last half of the history since a) -- the slowest direction, not log p.  Chain bootstrap SE.
    Returns (growth, SE, tau_x); growth nan if the history is shorter than 2 w.  Replay (runs_gfl/stop_replay2.py): stops small-C
    pocorosen at its coverage plateau (tC001 1,456, tDA001 1,632, tDA01 1,098 calls/chain), never during tC01's drift, CAMB real3
    at 48; but C=0.1 runs stop early (tR3 178): their expansion is surrogate-learning-limited, not mixing-limited."""
    n = t - a
    if n < 16:
        return np.nan, np.nan, np.nan
    H = np.stack(X[a + n // 2:t]); _, Q = np.linalg.eigh(rridge(np.cov(H.reshape(-1, d).T), 1e-12))
    tx = float(tau_geyer(H @ Q).max()); w = int(np.ceil(c * tx))
    if n < 2 * w:
        return np.nan, np.nan, tx
    XA, XH = np.stack(X[t - w:t]), np.stack(X[t - 2 * w:t - w])
    g, se = _xfit_gw(XA, XH, N, d, np.random.default_rng(t + 3), B)
    return g, se, tx


def axis_drift(X, t, N, d, a=0, B=100):
    """2026-12-01 per-direction stationarity: last quarter (A) vs second quarter (H) of the measurements since a, on the principal
    axes of A.  Per axis: log width ratio and location shift (in H-width units), each over its chain-bootstrap SE.  Returns
    (z_max, axis, 'width'|'loc') -- the WORST direction, so one slow pair among many settled dimensions is not averaged away
    (the aggregate width_growth / summed -log p D2 are).  (0, -1, '') if too few measurements."""
    n = t - a; a0, h0, h1 = a + 3 * n // 4, a + n // 4, a + n // 2
    if h1 - h0 < 2 or t - a0 < 2:
        return 0.0, -1, ""
    XA, XH = np.stack(X[a0:t]), np.stack(X[h0:h1])
    _, Q = np.linalg.eigh(rridge(np.cov(XA.reshape(-1, d).T), 1e-12))
    def st(ca, ch):
        PA, PH = XA[:, ca].reshape(-1, d) @ Q, XH[:, ch].reshape(-1, d) @ Q
        sH = PH.std(0) + 1e-300
        return np.log(PA.std(0) / sH), (PA.mean(0) - PH.mean(0)) / sH
    w0, l0 = st(np.arange(N), np.arange(N))
    rng = np.random.default_rng(t + 7); bw, bl = [], []
    for _ in range(B):
        w_, l_ = st(rng.integers(0, N, N), rng.integers(0, N, N)); bw.append(w_); bl.append(l_)
    zw = np.abs(w0) / (np.std(bw, 0) + 1e-12); zl = np.abs(l0) / (np.std(bl, 0) + 1e-12)
    iw, il = int(np.argmax(zw)), int(np.argmax(zl))
    return (float(zw[iw]), iw, "width") if zw[iw] >= zl[il] else (float(zl[il]), il, "loc")


def axis_drift_tau(X, t, N, d, a=0, c=5, B=100):
    """2026-12-10 per-direction stationarity between ADJACENT windows of w = ceil(c * tau_x) measurements (tau_x as in
    width_growth_tau), on the principal axes of the newer window; chain bootstrap with the same chains in both windows.  The
    history-quarter axis_drift keeps reading 'growing' long after arrival because its older window holds the early narrow cloud
    (DESI DR2 P + BAO with a wide counterterm prior: z 8-13 up to 684 calls/chain, while this test passes from 524,
    where the occupation of the LRG3 b2 shoulder levels off).  Returns (z_max, axis, kind, tau_x); z_max = inf if the history is shorter than 2 w."""
    n = t - a
    if n < 16:
        return np.inf, -1, "", np.nan
    H = np.stack(X[a + n // 2:t]); _, Q = np.linalg.eigh(rridge(np.cov(H.reshape(-1, d).T), 1e-12))
    tx = float(tau_geyer(H @ Q).max()); w = int(np.ceil(c * tx))
    if n < 2 * w:
        return np.inf, -1, "", tx
    XA, XH = np.stack(X[t - w:t]), np.stack(X[t - 2 * w:t - w])
    _, Q = np.linalg.eigh(rridge(np.cov(XA.reshape(-1, d).T), 1e-12))
    def st(ci):
        PA, PH = XA[:, ci].reshape(-1, d) @ Q, XH[:, ci].reshape(-1, d) @ Q
        sH = PH.std(0) + 1e-300
        return np.log(PA.std(0) / sH), (PA.mean(0) - PH.mean(0)) / sH
    w0, l0 = st(np.arange(N))
    rng = np.random.default_rng(t + 11); bw, bl = [], []
    for _ in range(B):
        w_, l_ = st(rng.integers(0, N, N)); bw.append(w_); bl.append(l_)
    zw = np.abs(w0) / (np.std(bw, 0) + 1e-12); zl = np.abs(l0) / (np.std(bl, 0) + 1e-12)
    iw, il = int(np.argmax(zw)), int(np.argmax(zl))
    return (float(zw[iw]), iw, "width", tx) if zw[iw] >= zl[il] else (float(zl[il]), il, "loc", tx)


def axis_equiv(X, t, N, d, n_ref, a=0, c=5, B=100, alpha=0.05):
    """2026-12-10 per-direction stationarity as an EQUIVALENCE test between adjacent windows.  axis_drift_tau asks "is a change
    significant?" and passes when it is not, which fails both ways: short noisy windows pass while the cloud still spreads (DESI DR2
    P + BAO, wide counterterm prior: single passes at 128-432 calls/chain, arrival ~500), and after arrival the worst of 2d noisy
    readings keeps brushing the threshold.  Here a pass needs stationarity to be SHOWN:
      tolerance  what a start ensemble of n_ref chains cannot itself resolve in one direction: log-width zc / sqrt(2 n_ref),
                 location zc / sqrt(n_ref) widths (zc = two-sided Bonferroni level over the 2d tests);
      window     w >= c * tau_x, lengthened until zc * (median bootstrap SE of the log-width change) <= tolerance / 2;
      pass       |change| + zc * SE < tolerance in every direction, for width and location.
    Same statistics and chain bootstrap as axis_drift_tau.  Returns dict(ok, why, w, ug, ul, tw, tl): ug, ul = worst upper bounds."""
    zc = float(norm.ppf(1 - alpha / (4 * d))); tw, tl = zc / np.sqrt(2 * n_ref), zc / np.sqrt(n_ref); n = t - a
    out = dict(ok=False, why="", w=0, ug=np.inf, ul=np.inf, tw=tw, tl=tl)
    if n < 16:
        return dict(out, why="history too short")
    H = np.stack(X[a + n // 2:t]); _, Q = np.linalg.eigh(rridge(np.cov(H.reshape(-1, d).T), 1e-12))
    w = int(np.ceil(c * float(tau_geyer(H @ Q).max())))
    for _ in range(3):
        if n < 2 * w:
            return dict(out, why="history shorter than two windows", w=w)
        XA, XH = np.stack(X[t - w:t]), np.stack(X[t - 2 * w:t - w])
        _, Q = np.linalg.eigh(rridge(np.cov(XA.reshape(-1, d).T), 1e-12))
        def st(ci):
            PA, PH = XA[:, ci].reshape(-1, d) @ Q, XH[:, ci].reshape(-1, d) @ Q
            sH = PH.std(0) + 1e-300
            return np.log(PA.std(0) / sH), (PA.mean(0) - PH.mean(0)) / sH
        g, l = st(np.arange(N)); rng = np.random.default_rng(t + 11); bg, bl = [], []
        for _ in range(B):
            g_, l_ = st(rng.integers(0, N, N)); bg.append(g_); bl.append(l_)
        sg, sl = np.std(bg, 0), np.std(bl, 0); need = (zc * np.median(sg) / (tw / 2)) ** 2
        if need <= 1.0:
            break
        w = int(np.ceil(w * need))
    else:
        return dict(out, why="window cannot resolve the tolerance", w=w)
    ug, ul = float((np.abs(g) + zc * sg).max()), float((np.abs(l) + zc * sl).max())
    return dict(out, ok=bool(ug < tw and ul < tl), w=w, ug=ug, ul=ul)


def radial_tilt(XP, DL, t, N, w, K=20, B=100, seed=0):
    """2026-12-04 tilt guard.  delta = prequential (true - surrogate) log p at the proposals of the last w measurements.  Regress
    the per-bin median delta (K quantile bins of the cloud's own whitened radius^2) on radius^2; tilt = slope x (q99 - q50) of
    radius^2 = log(true/surrogate mass ratio) at the cloud's 99% edge relative to its median.  > 0: the surrogate is too steep at the
    edge (cloud held in).  95% CI by chain bootstrap.  Returns (tilt, lo, hi), nan when too few rows.  pocorosen replay
    (runs_gfl/radial_tilt_replay.py): +10..+400 nats while width/D2/ESS stops fired too early, ~0 once the far tail filled."""
    a = max(0, t - w); P = np.stack(XP[a:t]); D = np.stack(DL[a:t]); n, m, d = P.shape
    if n * m < 10 * K:
        return np.nan, np.nan, np.nan
    Pf = P.reshape(-1, d); ok = np.all(np.isfinite(Pf), 1)
    mu = Pf[ok].mean(0); Si = np.linalg.pinv(np.cov(Pf[ok].T))
    R = np.einsum("tij,jk,tik->ti", P - mu, Si, P - mu); q = np.nanquantile(R, [.5, .99])
    def est(cols):
        Dd, Rr = D[:, cols].ravel(), R[:, cols].ravel(); f = np.isfinite(Dd) & np.isfinite(Rr); Dd, Rr = Dd[f], Rr[f]
        if len(Dd) < 10 * K:
            return np.nan
        e = np.quantile(Rr, np.linspace(0, 1, K + 1)); b = np.clip(np.digitize(Rr, e[1:-1]), 0, K - 1)
        xm = np.array([Rr[b == k].mean() if np.any(b == k) else np.nan for k in range(K)])
        ym = np.array([np.median(Dd[b == k]) if np.any(b == k) else np.nan for k in range(K)]); g = np.isfinite(xm) & np.isfinite(ym)
        return np.polyfit(xm[g], ym[g], 1)[0] * (q[1] - q[0]) if g.sum() >= 3 else np.nan
    rng = np.random.default_rng(seed + 9_100_000 + t)
    e0 = est(np.arange(m)); bs = np.array([est(rng.integers(0, m, m)) for _ in range(B)]); bs = bs[np.isfinite(bs)]
    if not np.isfinite(e0) or len(bs) < B // 2:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(bs, [2.5, 97.5]); return float(e0), float(lo), float(hi)


# ---------------- exploration: plateau (+ anneal guard) ----------------
@explore_stop("plateau")
class Plateau:
    """Stop when (1) the paid -log p is stationary (D2 < d2_thr at 2 consecutive checks; a collapsed step size does not count),
    (2) the prequential force error stopped improving (gain < 2 SE + numerical floor over 2 consecutive windows of
    W = ceil(P / (N k)) measurements, P = number of quadratic coefficients), and (3) the cloud is not significantly widening.
    anneal=True: if (1)+(2) hold but the cloud keeps widening at 2 consecutive evaluations, heat in CESS-1/2 steps
    (dbeta = sqrt(ln 2 / Var log p)) until a rung is stationary and not widening, then cool the same way to T = 1; the plateau
    stop then runs on post-anneal data only."""

    def __init__(self, ex, d2_thr=0.15, anneal=True, axis_check=False, axis_alpha=0.05, d2_tau_c=None, width_tol=None, width_win="quarters", tilt_guard=True, axis_win="quarters", axis_n=None):
        self.ex, self.d2_thr, self.anneal = ex, d2_thr, anneal
        # 2026-12-02 d2_tau_c (None = the fixed 25-measurement D2 windows checked every stop_check calls/chain): D2 windows of
        # w = ceil(c * tau) measurements, tau = Geyer IAT of the per-chain paid log p over the last half of the (post-anneal) history,
        # evaluated every diag tick; stationary = consecutive passes spanning >= w measurements.  Replay (runs_gfl/stop_replay_tau.py):
        # c=5 stops CAMB w0wamnu at 64 calls/chain (vs 202; production from 60 is correct), pocorosen not before its T=1 coverage.
        self.d2_tau_c, self.passes = d2_tau_c, []
        # width_tol (2026-12-02): 'not widening' must be SHOWN: growth + 2 SE < width_tol (equivalence), not just growth - 2 SE <= 0.
        #   tN_poco_s1 (d2_tau_c=5, no anneal) stopped at 106 calls/chain with coverage .49 on growth +.010 +- .012.
        # width_tol="ens" (2026-12-05): tolerance = what the hand-off ensemble can resolve, 1/sqrt(2 n) of a width for n production
        #   chains (n = MPI pool, else 256).  freal4 (d=90, 120 chains) never stopped on growth +.008..+.013 at 3-6 sigma -- widening far
        #   below the start ensemble's own width noise, which production's exact MH + drift test absorb.
        if width_tol == "ens":
            import os
            nt = int(os.environ.get("SLURM_NTASKS", "1")); width_tol = 1.0 / np.sqrt(2.0 * ((nt - 1) if nt > 2 else 256))
        self.width_tol = width_tol
        # width_win='tau_x' (2026-12-04): width growth between adjacent windows of 5 tau_x (width_growth_tau), significance test both
        #   ways (|growth| < 2 SE); width_tol is ignored.  'quarters' = the history-quarter comparison above.
        self.width_win = width_win
        # tilt_guard (2026-12-04): before stopping, the radial tilt of the prequential true - surrogate error over the stationarity
        #   window (w of the D2 check; 25 measurements without d2_tau_c) must not be significantly > 0 (95% lower bound <= 0).
        #   Can only delay a stop.  nan (too few rows) = no veto.
        self.tilt_guard, self.w_last = tilt_guard, 25
        # 2026-12-01 axis_check: also require the WORST principal direction to be stationary (axis_drift z_max <= Bonferroni
        # z_crit over 2d two-sided tests).  The summed -log p (D2) and the axis-averaged width growth miss one slow curved pair
        # among many settled Gaussian dimensions (pr1_d20: replay z_max 6.4-7.0 at the stop vs crit 3.2; rgauss10 1.9 vs 3.0).
        from scipy.stats import norm as _n
        self.axis_check, self.zc = axis_check, float(_n.ppf(1 - axis_alpha / (4 * ex.d)))
        self.axis_win = axis_win                 # "quarters" (axis_drift) | "tau_x" (axis_drift_tau) | "equiv" (axis_equiv, recommended)
        if axis_n is None:                       # "equiv": chains of the production start ensemble = the worker pool, else the explorer's
            import os
            axis_n = max(ex.N, int(os.environ.get("SLURM_NTASKS", "0")) - 1 if getattr(ex.T, "pooled", False) else 0)
        self.axis_n = int(axis_n)
        d, N, k = ex.d, ex.N, ex.k
        self.W = max(1, int(np.ceil((1 + d + d * (d + 1) // 2) / (N * k))))
        self.d2_streak = 0; self.pls = 0; self.plt = -10 ** 9
        self.phase = None; self.beta = 1.0; self.a = 0; self.rd2 = 0; self.blocked = 0; self.t_end = 0; self.pending = False
        self.log = []

    def tick(self, due):
        ex = self.ex; t = len(ex.X); act = None
        fe = np.asarray(ex.eps_hist[-ex.stop_check:]) if ex.eps_hist else np.ones(1)
        stalled = bool(ex.eps_hist) and np.median(fe) < 1e-3 * max(ex.eps_hist)
        if self.d2_tau_c and self.phase in (None, "done"):
            D2, w, tau = self._d2_tau()
            if w < 10 ** 9: self.w_last = w
            if stalled:
                D2 = np.inf
            self.passes = self.passes + [t] if D2 < self.d2_thr else []
            ok = len(self.passes) >= 2 and self.passes[-1] - self.passes[0] >= w
            self.d2_streak = 2 if ok else min(len(self.passes), 1)
            if due or ok:
                ex.say(f"  STOPCHECK calls/chain {ex.calls:.0f}: D2 {D2:.3f} (tau {tau:.1f} meas, window {w}, passes span "
                       f"{self.passes[-1] - self.passes[0] if self.passes else 0}/{w})")
        elif due:
            D2 = d2(ex.L, ex.N)
            if stalled:
                ex.say(f"  EXPLORE_STALLED calls/chain {ex.calls:.0f}: step size collapsed -> D2 not counted"); D2 = np.inf
            self.d2_streak = self.d2_streak + 1 if D2 < self.d2_thr else 0
            ex.say(f"  STOPCHECK calls/chain {ex.calls:.0f}: D2 {D2:.3f} (streak {self.d2_streak})")
        if self.phase in (None, "done") and t - self.t_end >= 2 * self.W and t - self.plt >= self.W:
            self.plt = t
            g, se, qa, qf = preq_gain(ex.G, ex.PD, ex.FLO, t, self.W, ex.N)
            self.pls = self.pls + 1 if g < 2 * se + qf else 0
            if self.d2_streak >= 2 and self.pls >= 2:
                tx = None
                if self.width_win == "tau_x":
                    gw, gs, tx = width_growth_tau(ex.X, t, ex.N, ex.d, a=self.t_end, c=self.d2_tau_c or 5)
                else:
                    gw, gs = width_growth(ex.X, t, ex.N, ex.d, a=self.t_end)
                widening, narrowing = not (gw - 2 * gs <= 0), gw + 2 * gs < 0          # nan (history < 2 w) = keep exploring
                if self.width_tol is not None and self.width_win != "tau_x":              # equivalence both ways: |growth| < tol must be SHOWN
                    widening = not (gw + 2 * gs < self.width_tol); narrowing = not (gw - 2 * gs > -self.width_tol)
                ex.say(f"  PLATEAU calls/chain {ex.calls:.0f}: preq {qa:.3g} (floor {qf:.2g}) gain {g:+.4f} +- {se:.4f} (W {self.W}), "
                       f"width growth {gw:+.4f} +- {gs:.4f}" + (f" (tau_x {tx:.1f} meas)" if tx is not None else ""))
                if narrowing:
                    # 2026-12-03: a significantly SHRINKING cloud is not converged either (tR2_poco_s1 stopped at 650 calls/chain on
                    #   growth -.122 +- .016 with a collapsed step size; coverage .48).  Stationary = neither widening nor narrowing.
                    ex.say(f"  NARROWING calls/chain {ex.calls:.0f}: width growth {gw:+.4f} +- {gs:.4f} -> keep exploring")
                elif not widening:
                    if self.axis_check and self.axis_win == "equiv":
                        r = axis_equiv(ex.X, t, ex.N, ex.d, self.axis_n, a=self.t_end, c=self.d2_tau_c or 5)
                        if not r["ok"]:
                            ex.say(f"  AXIS-EQUIV calls/chain {ex.calls:.0f}: " + (r["why"] if r["why"] else
                                   f"worst direction bound width {r['ug']:.2f} (tol {r['tw']:.2f}) loc {r['ul']:.2f} (tol {r['tl']:.2f}), "
                                   f"window {r['w']} meas") + " -> keep exploring")
                            return None
                        ex.say(f"  AXIS-EQUIV calls/chain {ex.calls:.0f}: stationary in every direction: bound width {r['ug']:.2f} < {r['tw']:.2f}, "
                               f"loc {r['ul']:.2f} < {r['tl']:.2f} (window {r['w']} meas, {self.axis_n} chains)")
                    elif self.axis_check:
                        if self.axis_win == "tau_x":
                            za, ax, kind, _ = axis_drift_tau(ex.X, t, ex.N, ex.d, a=self.t_end, c=self.d2_tau_c or 5)
                        else:
                            za, ax, kind = axis_drift(ex.X, t, ex.N, ex.d, a=self.t_end)
                        if za > self.zc:
                            ex.say(f"  AXIS-DRIFT calls/chain {ex.calls:.0f}: worst direction {ax} ({kind}) z {za:.2f} > {self.zc:.2f} -> keep exploring")
                            return None
                        ex.say(f"  AXIS-CHECK calls/chain {ex.calls:.0f}: worst direction z {za:.2f} <= {self.zc:.2f}")
                    if self.tilt_guard and len(getattr(ex, "DL", [])) >= t:
                        tl, tlo, thi = radial_tilt(ex.XP, ex.DL, t, ex.N, max(self.w_last, 10))
                        if np.isfinite(tlo) and tlo > 0:
                            ex.say(f"  TILT-GUARD calls/chain {ex.calls:.0f}: radial tilt {tl:+.2f} [{tlo:+.2f},{thi:+.2f}] nats > 0 "
                                   f"(window {self.w_last} meas) -> surrogate too steep at the cloud edge, keep exploring")
                            return None
                        ex.say(f"  TILT-CHECK calls/chain {ex.calls:.0f}: radial tilt {tl:+.2f} [{tlo:+.2f},{thi:+.2f}] nats (window {self.w_last} meas)")
                    return "stop"
                elif self.anneal and self.phase is None:
                    self.blocked += 1
                    if self.blocked >= 2:
                        self.phase, self.pending = "heat", True
                        ex.say(f"ANNEAL-GUARD calls/chain {ex.calls:.0f}: stationary + plateaued but widening -> heat until a rung is "
                               "stationary and not widening, then cool to T=1")
            elif self.anneal and self.phase is None:
                self.blocked = 0
        if self.anneal and self.phase in ("heat", "cool") and (due or self.pending):
            act = self._anneal(due)
        return act

    def _d2_tau(self):
        ex = self.ex
        FL = np.stack([np.nanmean(l, 1) if np.ndim(l) == 2 else l for l in ex.L[self.t_end:]]) if len(ex.L) > self.t_end else np.zeros((0, ex.N))
        n = len(FL)
        if n < 16:
            return np.inf, 10 ** 9, np.inf
        h = FL[n // 2:]; h = np.where(np.isfinite(h), h, np.nanmedian(h))
        tau = float(tau_geyer(h[:, :, None]).max()); w = int(np.ceil(self.d2_tau_c * tau))
        if n < 2 * w:
            return np.inf, w, tau
        w1, w2 = -FL[n - 2 * w:n - w].ravel(), -FL[n - w:].ravel(); w1, w2 = w1[np.isfinite(w1)], w2[np.isfinite(w2)]
        if len(w1) < ex.N or len(w2) < ex.N:
            return np.inf, w, tau
        return float(abs(np.median(w2) - np.median(w1)) / max(np.subtract(*np.percentile(np.r_[w1, w2], [75, 25])), 1e-12)), w, tau

    def _anneal(self, due):
        ex = self.ex; go = None
        if self.pending:
            self.pending, go = False, "heat"
        elif due:
            D2r = d2(ex.L[self.a:], ex.N); self.rd2 = self.rd2 + 1 if D2r < self.d2_thr else 0
            gw, gs = width_growth(ex.X, len(ex.X), ex.N, ex.d, a=self.a)
            ex.say(f"  ANNEAL rung T={1 / self.beta:.3f} ({self.phase}): rung D2 {D2r:.3f} (streak {self.rd2}), width growth {gw:+.4f} +- {gs:.4f}")
            if self.rd2 >= 2:
                go = "heat" if (self.phase == "heat" and np.isfinite(gw) and gw - 2 * gs > 0) else "cool"
        if go is None:
            return None
        v = np.concatenate(ex.TV[-25:]); v = v[np.isfinite(v)]
        db = float(np.sqrt(np.log(2) / max(np.var(v), 1e-12))) if len(v) > 2 else np.inf
        b0 = self.beta
        nb = max(b0 - db, 0.5 * b0) if go == "heat" else min(1.0, b0 + db)
        self.phase, self.beta, self.a, self.rd2 = go, nb, len(ex.X), 0
        self.log.append((ex.calls, len(ex.X), go, b0, nb, db))
        ex.say(f"ANNEAL {go.upper()} calls/chain {ex.calls:.0f}: T {1 / b0:.3f} -> {1 / nb:.3f} (dbeta {db:.4f})")
        if go == "cool" and nb >= 1.0:
            self.phase, self.t_end, self.pls, self.plt, self.d2_streak, self.passes = "done", len(ex.X), 0, len(ex.X), 0, []
            ex.say(f"ANNEAL DONE at T=1, calls/chain {ex.calls:.0f}")
        return ("T", 1.0 / nb)


# ---------------- production: ESS lower bound ----------------
def tau_geyer(P):
    """integrated autocorrelation time per coordinate of P (n, m, d): pooled centre, FFT autocovariance averaged over chains,
    Geyer initial positive pairs; tau >= 1."""
    n, m, d = P.shape
    X = P - P.reshape(-1, d).mean(0)
    f = np.fft.rfft(X, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(1) / n
    rho = ac / ac[0]
    tau = np.ones(d)
    for j in range(d):
        s = 0.0
        for k in range(0, n - 1, 2):
            p = rho[k, j] + rho[k + 1, j]
            if p < 0:
                break
            s += p
        tau[j] = max(1.0, 2 * s - 1)
    return tau


def drift_p(W):
    """2026-12-04 start-bias (drift) test for a production window W (n transitions, m chains, d).  Whiten by the pooled covariance;
    features = z_i (location) and z_i^2 - 1 (width) per principal axis.  Compare the pooled mean of each feature between the first and
    second half of the window, with Monte Carlo variance var x tau / (m n_half) per half (tau = Geyer IAT of that feature over the
    whole window).  Stationary chains: each z ~ N(0,1).  Returns the Bonferroni p over the 2d features and the worst |z|."""
    n, m, d = W.shape; h = n // 2
    if h < 4:
        return 0.0, np.inf
    X = W.reshape(-1, d); mu = X.mean(0); w, V = np.linalg.eigh(np.cov(X.T)); w = np.maximum(w, 1e-300)
    Z = (W - mu) @ V / np.sqrt(w); F = np.concatenate([Z, Z ** 2 - 1.0], -1)
    tau = tau_geyer(F); v = F.reshape(-1, 2 * d).var(0)
    A, B = F[:h], F[n - h:]
    z = (B.mean((0, 1)) - A.mean((0, 1))) / np.sqrt(2 * v * tau / (m * h) + 1e-300)
    za = float(np.max(np.abs(z))); return float(min(1.0, 2 * d * 2 * norm.sf(za))), za


@production_stop("ess_lb")
class ESSLowerBound:
    """Stop when the 95% chain-bootstrap lower bound of ESS = m n / tau_max reaches `target` AND the chain means are consistent
    with one stationary distribution (chi2 dispersion test, Bonferroni over d, p >= 0.05).  Checked every `every` transitions
    from `first`; the window starts after burn-in B = max(10, 3 tau_max) of the previous check."""

    def __init__(self, target=1000, every=10, first=20, B=200, min_tau=None, drift=True):
        self.target, self.every, self.first, self.B = target, every, first, B
        # min_tau (2026-12-03): also require the kept window to span min_tau x tau_max per chain.  Without it the ESS target is
        #   met by many short chains (pocorosen: ~5 tau per chain, start bias left; two productions on the same explore data gave
        #   t_rms 1.46 vs .78, low 1% tail .0016 vs .0057 -- tWpc/tWpL_poco_s1).
        self.min_tau = min_tau
        # drift (2026-12-04): also require no start-bias drift inside the kept window -- first vs second half, location + width per
        #   principal axis (drift_p, Bonferroni p >= .05).  Replaces min_tau's fixed 20 tau (a pocorosen-derived constant): replay
        #   (runs_gfl/prod_stop_replay.py) stops CAMB real3/real4 at tx 30 instead of 60-70 (same moments) and pocorosen tH x4 at tx 20
        #   (tails in the perfect-sampler band).  Blind, like every in-window test, to modes slower than the window (tWpc, old recipe).
        self.drift = drift
        self.burn = 10; self.tau = np.nan

    def need(self, nchain):
        """transitions predicted to be needed in total (inf before the first check)"""
        if not np.isfinite(self.tau):
            return np.inf
        return max(10, int(3 * self.tau)) + max(self.target / nchain, self.min_tau or 0) * self.tau

    def check(self, chain, t, nchain, seed):
        if t + 1 < self.first or (t + 1) % self.every:
            return False, None
        W = np.stack(chain[self.burn:t + 1]); n, m, d = W.shape
        tau = tau_geyer(W); tm = float(tau.max()); self.tau = tm
        rng = np.random.default_rng(seed + 7_700_000 + n)
        boot = [tau_geyer(W[:, rng.integers(0, m, m)]).max() for _ in range(self.B)]
        lo = m * n / np.percentile(boot, 97.5)
        cm = W.mean(0); vs = W.reshape(-1, d).var(0)
        z2 = np.sum((cm - cm.mean(0)) ** 2, 0) / (vs * tau / n)
        p = min(1.0, d * float(np.min(chi2.sf(z2, m - 1))))
        dp, dz = drift_p(W) if self.drift else (1.0, 0.0)
        info = dict(burn=self.burn, tx=t + 1, tau=tm, ess=m * n / tm, ess_lo=lo, disp_p=p, drift_p=dp)
        stop = lo >= self.target and p >= 0.05 and dp >= 0.05 and (self.min_tau is None or n >= self.min_tau * tm)
        info["n_over_tau"] = n / tm
        if not stop:
            self.burn = max(10, int(3 * tm))
            if self.burn >= t + 1 - 5:
                self.burn = max(10, (t + 1) // 2)
        return stop, info
