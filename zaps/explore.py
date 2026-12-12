"""Exploration: N isokinetic chains on the surrogate force; every `meas_every` steps each chain pays a central FD along k random
directions (2k true calls, one batch); the surrogate is refit on all paid rows; a stop rule decides when the paid data cover the
typical set.  Port of sparsefd_mclmc.py on the current-recipe path (RESULTS secs. 119-184).

Cosmology (target has fast parameters): the FD directions live in the slow block and every FD leg also returns the exact fast
partials (JAX at cached CAMB), which enter the quadratic as gradient rows (sec. 179/182).
"""
import pickle, os, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp

from .surrogate import Surrogate, CAP, BATCH, rridge
from .dynamics import make_explore_step, laps_eps
from .stops import EXPLORE_STOPS, band_lim

DEFAULTS = dict(log_every=200, nchains=64, k=1, h=0.1, meas_every=5, nsteps=15000, adapt_every=50, mm_tol=0.3, diag_every=20, stop_check=100,
                stop="plateau", stop_opts=dict(d2_thr=0.15, anneal=True), laps_C=0.1, laps_alpha=1.9, eps_up=1.2, eps_cap=1000.0,
                trust=True, reflect=True, width=128, depth=3, wfd=100.0, cg_iters=60, cold_steps=1000, warm_steps=200,
                ckpt_every=600.0, interp_log=False, async_fit=False,
                cont_window=200, cont_lr0=3e-3, cont_decay=0.5, cont_lr_min=1e-5, cont_windows=1, probe_every=0, truth_eval=False, fit_stop="fixed", fresh_steps=10000, fresh_passes=0, fresh_lbfgs=0, fresh_score=0, mlp_f32=False, fresh_lag=0.0, fresh_lag_min=0.0, da=False, fused=True, meas_adapt="fixed", meas_split=0.3, meas_score="chees", da_stage1=False, fit_cont=dict(chunk=100, max_chunks=10, tol=0.02, cut=0.5, lr0=3e-3, lr_min=1e-5))
# fused (2026-12-11): with da_stage1 (eps, metric and momentum frozen inside a window) and no energy trust, a whole measurement
#   window runs as one compiled loop (dynamics.make_explore_step.window); the per-step bookkeeping (eps_hist, hist, metric flag,
#   stop ticks, log lines) is then replayed in the original order, so the result is the same.  Checkpoints are written at window
#   ends only.  Other settings, and fused=False, use the step-at-a-time loop.
# da (2026-12-04): delayed-acceptance (two-stage) correction at each paid measurement: the surrogate segment since the chain's last
#   ACCEPTED measured state xa is a proposal; accept with min(1, exp[(true - sur)(x_new) - (true - sur)(xa)]) (current fit at both
#   points; the true values are the paid FD legs' mean -> 0 extra calls).  Rejected chains return to xa with fresh momentum.  All
#   paid rows still enter the fit; X/TV/L/SV (stop statistics, energy trust) hold the chain STATES after the decision.
# async_fit (2026-12-02): each warm refit runs in a background thread while the next steps and the next FD wave proceed; the
#   dynamics use the previous fit until the wave returns (one measurement stale).  preq/trust are scored after the join, i.e. on the
#   same fit as the synchronous path.  Wall gain = min(fit, wave) per measurement; zero on synthetic targets.
# truth_eval (2026-12-02 diagnostic, synthetic targets with exact draws): every 200 steps and at the end, surrogate force vs the
#   exact gradient at 4000 exact posterior draws, by Mahalanobis-radius quantile (core <50%, shell 50-90%, tail 90-99%, far >99%),
#   and the explored extent along the exact eigen-directions (explored 1%/99% quantiles / exact ones).
# probe_every=K (2026-12-02 diagnostic): every K-th measurement is never trained on (it still enters the hand-off); every 200 steps
#   the log reports the force error on all probe rows so far (clean interpolation over the explored region, incl. forgetting)
#   next to the windowed preq (the error at new points).
# fit_stop="continuous" (2026-12-02): a background thread trains without pause: windows of cont_window AdamW steps (carried
#   state, cosine lr inside each window); the window peak lr resets to cont_lr0 when new rows arrive and is multiplied by cont_decay
#   for every further window on the same rows (floor cont_lr_min).  At each measurement (after its wave) explore takes the latest
#   finished window that includes all rows before that measurement -- so extra windows run in the wave time at no wall cost.
#   The chains move only after cont_windows windows on the newest rows have finished (no stale force: a stale force on pocorosen
#   cost 28% in preq, 2026-12-02); cont_windows stands in, deterministically, for the room a slow (CAMB) wave gives the trainer.
# fit_stop="fresh" (2026-12-02): a background thread repeatedly fits a FRESH net on all rows (all FD rows, value trim kept, no
#   row cap): fresh_steps Adam (cosine from 3e-3) then fresh_lbfgs full-batch L-BFGS, and hands it over.  Explore keeps its quick
#   warm refit, restarted from each handed-over net (all rows, no cap).  Each measurement scores both candidates on the newly paid
#   FD rows before any fit sees them; the dynamics use the one with the lower median error over the last fresh_score measurements.  fresh_score=0 (default since tPxl_poco_s1):
#   no scoring, always the warm-updated net (it was as good or better in every truth check).
#   (Same rows: a fresh long fit is ~7x more accurate than the warm-refit net, which no further training repairs; runs_gfl/converge_check.py.)
# fit_stop: "fixed" = cold_steps / warm_steps cosine fits (default).  "heldout" (2026-12-02, experimental): continuous training --
#   one AdamW state + lr carried across refits; each refit holds out the newest measurement's FD rows, trains 100-step chunks while
#   their relative force error improves > 2%, then one chunk on all rows (Surrogate._train_cont).


class Explorer:
    def __init__(self, target, init, seed=0, say=print, **opts):
        o = {**DEFAULTS, **opts}; o["fit_cont"] = {**DEFAULTS["fit_cont"], **opts.get("fit_cont", {})}; self.o = o; self.say = say
        if o["nchains"] == "auto":   # 2026-12-05 fill the evaluator pool: one wave = N chains x 2k (central FD) evaluations.  64 chains
            #   left 112 of 240 CAMB workers idle all of explore (freal1/2); the plateau window W ~ P/(N k) shrinks with N.
            #   Unpooled (synthetic, jitted) targets: no pool to fill, 64 (the validated default).
            # 2026-12-10: the floor is now whole waves of at least 32 chains (was a flat 64): with 95 workers the old floor gave 64
            #   chains = 128 evaluations = 2 waves at 67% utilisation; 47 chains (one wave) ran 2.75 vs 5.7 s per call per chain on the
            #   DESI full-shape posterior (w6/w7) and w7 matched the 95-chain result.  Pools of >= 64 workers: workers / 2k, one wave.
            pool = int(os.environ.get("SLURM_NTASKS", "0")) - 1 if getattr(target, "pooled", False) else 0
            n1 = max(1, pool // (2 * int(o["k"])))                                          # central FD: 2k calls per chain
            o["nchains"] = n1 * -(-32 // n1) if pool > 0 else 64
        self.T = target; self.d = d = target.d; self.N = N = int(o["nchains"]); self.k = int(o["k"]); self.stop_check = o["stop_check"]
        _pl = int(os.environ.get("SLURM_NTASKS", "0")) - 1 if getattr(target, "pooled", False) else 0
        if _pl > 0:
            _w = N * 2 * self.k; _waves = -(-_w // _pl)
            say(f"POOL explore: {N} chains x {2 * self.k} calls = {_w} evaluations per measurement on {_pl} workers "
                f"({_waves} wave(s), utilisation {_w / (_waves * _pl):.0%})" + ("  WARNING: idle workers" if _w / (_waves * _pl) < 0.9 else ""))
        self.key = jax.random.PRNGKey(seed); self.rng = np.random.default_rng(seed + 5151)
        if o["h"] == "auto":
            # 2026-12-07: FD step from the init's noise probe, h = (3 eps)^(1/3) in metric (sd) units: the noise-optimal central-
            #   difference step at unit third derivative (same rule as the init's gradient step, optim.tr_run hmin).  eps = the
            #   largest probed value noise.  CAMB 1.6e-4 nats -> 0.078; noise-free synthetic 4e-10 -> 0.001.  No probe -> 0.01.
            _e = float((init.get("info") or {}).get("eps_max") or 0.0)
            o["h"] = float((3 * _e) ** (1 / 3)) if _e > 0 else 0.01
            say(f"EXPLORE FD step auto: h = {o['h']:.3g} sd (value noise {_e:.2g} nats)")
        o["h"] = float(o["h"])
        X0 = np.asarray(init["X0"], float)
        if len(X0) < N:                                                    # top up from q, strictly inside the box
            r = np.random.default_rng(seed + 77); L = np.linalg.cholesky(rridge(0.5 * (init["cov"] + init["cov"].T), 1e-12)); extra = []
            while sum(len(e) for e in extra) < N - len(X0):
                Z = init["mean"] + r.normal(size=(N, d)) @ L.T; extra.append(Z[np.all((Z > target.lo) & (Z < target.hi), 1)])
            X0 = np.concatenate([X0] + extra)[:N]
        self.x = X0[:N]
        self.m, self.Lc = np.asarray(init["mean"], float), np.linalg.cholesky(np.asarray(init["cov"], float))
        self.sur = Surrogate(d, init["mean"], init["cov"], width=o["width"], depth=o["depth"], wfd=o["wfd"], cg_iters=o["cg_iters"], f32=o["mlp_f32"])
        self.gy, self.step, self.window = make_explore_step(self.sur.f, d, target.lo, target.hi, reflect=o["reflect"])
        self.fast = target.fast_idx; self.slow = target.slow_idx
        # paid data
        self.VX, self.VY, self.FX, self.FV, self.FG = [], [], [], [], []      # value rows, FD rows
        self.GX, self.GG = [], []                                          # fast-gradient rows
        self.X, self.G, self.PD, self.FLO, self.L, self.TV, self.SV = [], [], [], [], [], [], []   # per measurement (stop rules)
        self.xa = self.tva = self.la = None; self.da_log = []; self.da_dec = []; self.DL, self.XP = [], []                # delayed acceptance: last accepted state per chain
        self.preq = []; self.eps_hist = []; self.calls = 0.0; self.it = 0; self.T_explore = 1.0
        self.eps = 0.01 * np.sqrt(d); self.trust = np.inf; self.mis = np.nan; self.mm_start = 0; self.hist = []
        # meas_adapt="chees_split" (2026-12-05): the measurement window (surrogate steps between paid measurements) adapts like
        #   production's L (chees_split).  A measurement costs 2k calls per chain whatever the window, so the score per measurement
        #   is already per call: half the chains integrate n e^{+s}, half n e^{-s} (the shorter half idles -- no extra calls),
        #   score = DA acceptance prob x ChEES (|z'-m|^2 - |z-m|^2)^2 per half, log n moves along log(score+/score-) with production's
        #   EMA and gain.  Long windows lose DA acceptance (surrogate error grows with segment length), short windows pay for
        #   little travel.  "fixed" = meas_every for every chain (old behaviour).
        #   Adapted quantity = travel per window l = n eps (whitened units), as production adapts L, not the step count: with n
        #   adapted at fixed-step semantics, n and eps fought over the same travel (tMB_poco_s1: n 7->700 while the energy trust
        #   cut eps to 1e-4).  n_i = l_i / eps at window start (wall guard: <= 1000 steps).  Use with trust=false: DA x the
        #   acceptance-weighted score does the trust's job.
        self.logn = float(np.log(o["meas_every"] * self.eps)); self.rn = 0.0; self.n_up = 0; self.n_log = []
        # da_stage1 (2026-12-05): two-stage DA needs stage 1 = MH on the SURROGATE's own energy error accumulated over the segment
        #   (sum dE, MAMS-style; approximate under partial refresh).  Without it a long unadjusted segment can land where the
        #   surrogate itself says log p ~ -1e4, and stage 2 (true vs sur) accepts whenever the surrogate was pessimistic there
        #   (tMC_poco_s1 meas 245: 36/38 far proposals accepted, true log p -11k).
        self.dEs = np.zeros(N); self.eps_seg = self.eps; self._mm_due = False; self.a1_log, self.a2_log = [], []
        #   Stage 1 is exact only for a reversible deterministic segment (MAMS): with da_stage1 each window = full momentum refresh
        #   at its start, no partial refresh inside, eps and metric frozen inside (adapted only at window boundaries).
        #   (tME_poco_s1: per-step partial refresh + per-step eps -> sum dE ~ 0 on a 13k-nat slide; blew up at 250 calls/chain.)
        self.sgn = np.ones(N); self.n_i = np.full(N, int(o["meas_every"])); self.seg_n = int(o["meas_every"])
        self.stop = EXPLORE_STOPS[o["stop"]](self, **o.get("stop_opts", {}))
        self.status = "running"
        self._pool = ThreadPoolExecutor(1) if o["async_fit"] else None; self._pend = None; self.cur = None; self.t_wait = 0.0
        self.cont = o["fit_stop"] == "continuous"
        if self.cont:
            self._cv = threading.Condition(); self._lock = threading.Lock(); self._job = None; self._ver = 0
            self._pub = None; self._tr = None; self._halt = False; self.n_win = 0
        self.fresh = o["fit_stop"] == "fresh"
        if self.fresh:
            self.sur.fd_q = None; self._q0 = (init["mean"], init["cov"])
            self._fcv = threading.Condition(); self._fjob = None; self._fpub = None; self._ftr = None; self._fhalt = False
            self._fused = 0; self.Pf = None; self.Pw = None; self.err_f, self.err_w = [], []; self.fresh_log = []; self.pick = []

    # ---------------- measurement ----------------
    def measure(self, x):
        o, d, N, k, h = self.o, self.d, self.N, self.k, self.o["h"]
        xs = np.array(x)
        if o["reflect"]:                                                   # the FD legs stay inside the box
            for i in range(d):
                mg = 1.01 * h * float(np.linalg.norm(self.Lc[i]))
                if np.isfinite(self.T.lo[i]): xs[:, i] = np.maximum(xs[:, i], self.T.lo[i] + mg)
                if np.isfinite(self.T.hi[i]): xs[:, i] = np.minimum(xs[:, i], self.T.hi[i] - mg)
        self.key, k1, k2 = jax.random.split(self.key, 3)
        S = self.slow                                                      # FD directions: unit in the sampler metric of the slow block
        Lss = np.linalg.cholesky((self.Lc @ self.Lc.T)[np.ix_(S, S)]) if len(self.fast) else self.Lc
        q = np.asarray(jax.random.normal(k1, (N, len(S), k))); q, _ = np.linalg.qr(q); q = np.swapaxes(q, 1, 2)
        v = np.zeros((N, k, d)); v[:, :, S] = q @ Lss.T
        P = np.stack([xs[:, None] + h * v, xs[:, None] - h * v])           # (2, N, k, d): both legs, one batch
        if len(self.fast):
            hn = h * np.sqrt(np.diag(self.Lc @ self.Lc.T))[self.fast]
            lp, Gf = self.T.fast_grad(P.reshape(-1, d), hn)
            ok = np.all(np.isfinite(Gf), 1); self.GX.append(P.reshape(-1, d)[ok]); self.GG.append(Gf[ok])
            lp = lp.reshape(2, N, k)
        else:
            lp = self.T.logp(P)
        g = (lp[0] - lp[1]) / (2 * h)                                      # (N, k) = v . grad log p
        self.calls += 2 * k
        Pseg = self.sur_args() if (self.cur is not None or self.sur.P is not None) else None   # the surrogate this segment ran on
        self._join()                                                       # async: the fit on rows < this measurement
        have = self.sur.P is not None
        Pc, nc = self.sur_args() if have else (None, None)                # the fit the dynamics use (continuous: published)
        sg = lambda f, X: np.asarray(f(Pc, nc, jnp.asarray(X)))
        pd = np.einsum("nkd,nd->nk", v, sg(self.sur.grad_b, xs)) if have else np.full((N, k), np.nan)
        flo = np.einsum("nkd,nd->nk", v, sg(self.sur.floor_grad_b, xs)) if have else np.zeros((N, k))
        sv = sg(self.sur.value_b, xs) if have else np.full(N, np.nan)
        ls = np.stack([lp[0], lp[1]], 1)                                   # (N, 2, k)
        tv = np.nanmean(ls, (1, 2))
        if have and len(self.TV) >= 1:                                     # energy trust: true vs surrogate energy change since last paid state
            dl = (tv - self.TV[-1]) - (sv - sg(self.sur.value_b, self.X[-1]))
            pdm = np.isfinite(tv) & np.isfinite(self.TV[-1])
            self.mis = float(np.mean(dl[pdm] ** 2) / d) if pdm.any() and np.isfinite(dl[pdm]).all() else np.inf
        la = ls.mean(1)
        if o["da"]:                                                        # delayed acceptance (two-stage) on the paid values
            if have and self.xa is not None:
                # stage 2 must use the SAME surrogate as the segment (and stage 1): _join() above may have installed a newer fit.
                #   (2026-12-05: tMD_poco_s1 blew up at long windows with stage 2 on the new fit; fixed windows hid the mismatch.)
                Ps = Pseg if Pseg is not None and Pseg[0] is not None else Pc
                svs = lambda X: np.asarray(self.sur.value_b(Ps[0], Ps[1], jnp.asarray(X)))
                lr = (tv - self.tva) - (svs(xs) - svs(self.xa))
                acc = np.isfinite(lr) & (np.log(self.rng.uniform(size=N)) < np.where(np.isfinite(lr), lr, -np.inf))
                a1 = np.where(np.isfinite(self.dEs), np.exp(np.minimum(-self.dEs, 0.0)), 0.0)   # stage-1 acceptance prob
                self.a1_log.append(float(a1.mean())); self.a2_log.append(float(np.mean(np.where(np.isfinite(lr), np.exp(np.minimum(lr, 0.0)), 0.0))))
                if o["da_stage1"]:
                    acc = acc & (self.rng.uniform(size=N) < a1)
                    # eps for adjusted segments = production's rule: surrogate-only (stage-1) acceptance -> sur_acc_target (0.9),
                    #   same gain.  The LAPS rule is for unadjusted dynamics (its per-step error sums over the segment: tMF acc .2).
                    self.eps = float(np.clip(self.eps_seg * np.exp(0.5 / np.sqrt(1 + len(self.a1_log) / 50) * (a1.mean() - 0.9)), 1e-6, o["eps_cap"]))
                self.da_log.append(float(acc.mean()))
                self.da_dec.append(np.c_[acc, lr, np.sum(np.linalg.solve(self.Lc, (xs - self.m).T) ** 2, 0)])   # per chain: accepted, log ratio, proposal radius^2 (current frame)
                rej = ~acc
                if rej.any():
                    x_new = np.where(rej[:, None], self.xa, np.asarray(self.x)); self.x = x_new
                    for j in range(1, min(len(self.hist), self.seg_n) + 1):   # the rejected segment leaves the history too
                        self.hist[-j] = np.where(rej[:, None], self.xa, self.hist[-j])
                    self.y = np.linalg.solve(self.Lc, (x_new - self.m).T).T
                    self.key, ku = jax.random.split(self.key); u = np.array(jax.random.normal(ku, (N, d)))
                    u /= np.linalg.norm(u, axis=1, keepdims=True); self.u = np.where(rej[:, None], u, self.u)
                    lpn, gn = self.gy(jnp.asarray(self.y), self.frame(), self.sur_args(), self.T_explore)
                    self.lp, self.g = np.asarray(lpn), np.asarray(gn)
                if o["meas_adapt"] == "chees_split" and (self.sgn > 0).any() and (self.sgn < 0).any():
                    al = np.where(np.isfinite(lr), np.exp(np.minimum(lr, 0.0)), 0.0)          # DA acceptance probability
                    if o["da_stage1"]:
                        al = al * a1
                    z0 = np.linalg.solve(self.Lc, (self.xa - self.m).T).T; z1 = np.linalg.solve(self.Lc, (xs - self.m).T).T
                    mc = 0.5 * (z0.mean(0) + (al[:, None] * z1 + (1 - al[:, None]) * z0).mean(0))
                    ch = al * (np.sum((z1 - mc) ** 2, 1) - np.sum((z0 - mc) ** 2, 1)) ** 2
                    if o["meas_score"] == "esjd":                              # squared jump (production's eps criterion): ~l^2, not l^4
                        ch = al * np.sum((z1 - z0) ** 2, 1)
                    r_t = np.log((ch[self.sgn > 0].mean() + 1e-300) / (ch[self.sgn < 0].mean() + 1e-300))
                    self.rn = 0.7 * self.rn + 0.3 * float(np.clip(r_t, -1.0, 1.0))
                    self.logn = float(np.clip(self.logn + 0.5 / np.sqrt(1 + self.n_up / 50) * self.rn, np.log(max(self.eps, 1e-12)),
                                              np.log(100.0 * np.sqrt(d))))            # eps <= l <= production's L cap
                    self.n_up += 1
                xs_s = np.where(acc[:, None], xs, self.xa); tv_s = np.where(acc, tv, self.tva); la_s = np.where(acc[:, None], la, self.la)
                sv_s = np.where(acc, sv, sg(self.sur.value_b, self.xa))
            else:
                xs_s, tv_s, la_s, sv_s = xs, tv, la, sv
            self.xa, self.tva, self.la = xs_s.copy(), tv_s.copy(), la_s.copy()
        else:
            xs_s, tv_s, la_s, sv_s = xs, tv, la, sv
        if have:
            lim = band_lim(np.concatenate(self.VY), d); inb = -tv < lim
            if inb.sum() >= 8:
                self.preq.append(float(np.median(np.linalg.norm(pd - g, axis=1)[inb] / np.linalg.norm(g, axis=1)[inb])))
                if self.fresh and self.o["fresh_score"] > 0 and self.Pf is not None and self.Pw is not None:   # both candidates, on rows neither has seen
                    for (Pa, na), lst in ((self.Pf, self.err_f), (self.Pw, self.err_w)):
                        pa = np.einsum("nkd,nd->nk", v, np.asarray(self.sur.grad_b(Pa, na, jnp.asarray(xs))))
                        lst.append(float(np.median(np.linalg.norm(pa - g, axis=1)[inb] / np.linalg.norm(g, axis=1)[inb])))
        self.VX.append((xs[:, None, None] + h * np.array([1., -1.])[None, :, None, None] * v[:, None]).reshape(-1, d))
        self.VY.append(ls.reshape(-1))
        self.FX.append(np.repeat(xs, k, 0)); self.FV.append(v.reshape(-1, d)); self.FG.append(g.reshape(-1))
        self.DL.append(tv - sv); self.XP.append(xs.copy())                 # prequential true - surrogate at the new proposals (tilt guard)
        self.X.append(xs_s); self.G.append(g); self.PD.append(pd); self.FLO.append(flo); self.L.append(la_s); self.TV.append(tv_s); self.SV.append(sv_s)
        self.refit(k2)

    def _select(self, *arrs):
        """newest 10% of CAP always + a uniform draw from older rows (all rows if they fit)"""
        n = len(arrs[0])
        if n <= CAP:
            return arrs
        nn = CAP // 10; old = np.sort(self.rng.choice(n - nn, CAP - nn, replace=False))
        ix = np.concatenate([old, np.arange(n - nn, n)])
        return tuple(a[ix] for a in arrs)

    def _is_probe(self, j):
        K = self.o["probe_every"]; return K > 0 and j > 0 and j % K == 0

    def refit(self, key):
        keep = [j for j in range(len(self.VX)) if not self._is_probe(j)]
        cat = lambda L: np.concatenate([L[j] for j in keep])
        VX, VY = cat(self.VX), cat(self.VY); ok = np.isfinite(VY); VX, VY = VX[ok], VY[ok]
        FX, FV, FG = cat(self.FX), cat(self.FV), cat(self.FG); ok = np.isfinite(FG)
        FX, FV, FG = FX[ok], FV[ok], FG[ok]
        cold = self.sur.P is None
        if not cold and not self.fresh:
            VX, VY = self._select(VX, VY); FX, FV, FG = self._select(FX, FV, FG)
        GX = np.concatenate(self.GX) if self.GX else None; GG = np.concatenate(self.GG) if self.GG else None
        ho = self.o["fit_stop"] in ("heldout", "heldout_rand") and not cold
        hn = int(np.isfinite(self.FG[-1]).sum()) if ho else 0; hv = 2 * hn
        if ho and self.o["fit_stop"] == "heldout_rand":                    # random FD rows to the end (interpolation score)
            hn = min(512, len(FX) // 10); hv = 0
            pi = self.rng.permutation(len(FX)); FX, FV, FG = FX[pi], FV[pi], FG[pi]
        inn = 0
        if self.o.get("interp_log") and not cold and not ho:                # random FD rows to the end, scored after the fit
            inn = min(256, len(FX) // 20); pi = self.rng.permutation(len(FX)); FX, FV, FG = FX[pi], FV[pi], FG[pi]
        args = (VX, VY, FX, FV, FG, self.m.copy(), self.Lc.copy(), key, self.o["cold_steps"] if cold else self.o["warm_steps"])
        kw = dict(GX=GX, GG=GG, fast_idx=self.fast, cont=self.o["fit_cont"] if ho else None, hold_n=hn, hold_v=hv, interp_n=inn)
        if self.cont and not cold:                                         # hand the rows to the background trainer
            with self._cv:
                self._ver += 1; self._job = (args[:-1], kw, self._ver); self._cv.notify_all()
            if self._tr is None:
                self._tr = threading.Thread(target=self._trainer, daemon=True); self._tr.start()
            self._join(need=self.o["cont_windows"])                        # the chains move on a fit that has seen these rows
        elif self._pool is not None and not cold:
            if self.fresh:                                                 # fresh + async: warm-update the newest fresh net in the
                self._fresh_handover(); self._fresh_after(args, kw)        #   background; rows also go to the fresh trainer
            self._pend = self._pool.submit(self.sur.fit, *args, **kw)
        else:
            if self.fresh and not cold:
                self._fresh_handover()
            self.sur.fit(*args, **kw); self.cur = (self.sur.P, self.sur.norm)
            if self.fresh:
                self._fresh_after(args, kw)

    # ---------------- fit_stop="fresh" ----------------
    def _fresh_handover(self):
        with self._fcv:
            pub = self._fpub
        if pub is not None and pub[2] > self._fused:                       # a new fresh net: it replaces the warm net's history
            self.Pf = pub[0]; self._fused = pub[2]; self.sur.net = self.Pf[0]["net"]; self.err_f, self.err_w = [], []

    def _fresh_after(self, args, kw):
        self.Pw = self.cur
        with self._fcv:                                                    # newest rows for the next fresh fit
            self._fjob = (args[:7], dict(GX=kw["GX"], GG=kw["GG"], fast_idx=kw["fast_idx"])); self._fcv.notify_all()
        if self._ftr is None:
            self._ftr = threading.Thread(target=self._fresh_trainer, daemon=True); self._ftr.start()
        S = self.o["fresh_score"]; use_f = False
        if S > 0 and self.Pf is not None and len(self.err_f) >= 3:
            use_f = np.median(self.err_f[-S:]) < np.median(self.err_w[-S:])
        if use_f:
            self.cur = self.Pf
        self.pick.append(use_f if self.Pf is not None else None)

    def _fresh_trainer(self):
        o = self.o; n = 0
        fs = Surrogate(self.d, self._q0[0], self._q0[1], width=o["width"], depth=o["depth"], wfd=o["wfd"], cg_iters=o["cg_iters"], fd_q=None, f32=o["mlp_f32"])
        while True:
            with self._fcv:
                while self._fjob is None and not self._fhalt:
                    self._fcv.wait()
                if self._fhalt:
                    return
                data, kw = self._fjob; self._fjob = None
            c0 = self.calls
            n += 1; t0 = time.time(); fs.reset_net(4100 + 7919 * n)
            # fresh_passes (2026-12-02): length = passes over the value rows (BATCH per step), floor fresh_steps.  A fixed 10k steps
            #   fell to 83 passes at 123k rows (tail force err .25 vs .11 at 30k steps, converge_check_tW.py).
            steps = max(o["fresh_steps"], int(np.ceil(o["fresh_passes"] * len(data[0]) / BATCH)))
            fs.halt = lambda: self._fhalt                                  # 2026-12-04: explore stopped -> abandon the fit in flight
            if fs.fit(*data, jax.random.PRNGKey(n), 1, **kw, window=dict(lr=3e-3, steps=steps), data_ver=n) is None or self._fhalt:
                return
            ta = time.time() - t0
            tl = fs.polish(o["fresh_lbfgs"]) if o["fresh_lbfgs"] > 0 else 0.0
            # fresh_lag (2026-12-03, CPU emulation on fast hardware): publish a fresh net (and start the next one) only once the
            #   run has paid max(fresh_lag_min, fresh_lag x c0) more calls/chain than at the fit's start c0.  CPU cadence (1 shared
            #   node, fp64): one fit per ~80 calls/chain from 100 to 1,000 (tS from scratch), ~105 at 1,000-1,400 (tSp), ~205 at
            #   2,100-2,900 (tWp) -> max(80, 0.085 c0); a GPU run then sees fresh nets no sooner (in calls) than a CPU run would.
            while (o["fresh_lag"] > 0 or o["fresh_lag_min"] > 0) and self.calls < c0 + max(o["fresh_lag_min"], o["fresh_lag"] * c0) \
                    and not self._fhalt:
                time.sleep(0.05)
            with self._fcv:
                self._fpub = ((fs.P, fs.norm), len(data[2]), n); self.fresh_log.append((len(data[2]), len(data[0]), ta, tl, steps))

    def diag(self):
        pj = [j for j in range(len(self.FX)) if self._is_probe(j)]
        pq = float(np.median(self.preq[-40:])) if self.preq else np.nan
        if not pj:
            return f"preq(last 40) {pq:.3f}, no probes yet"
        X, V, g = (np.concatenate([L[j] for j in pj]) for L in (self.FX, self.FV, self.FG))
        P, nm = self.sur_args(); pd = np.einsum("nd,nd->n", np.asarray(self.sur.grad_b(P, nm, jnp.asarray(X))), V)
        ok = np.isfinite(g) & (np.abs(g) > 0) & np.isfinite(pd); e = np.abs(pd - g)[ok] / np.abs(g)[ok]
        h = len(e) // 2; pe, pe_old, pe_new = np.median(e), np.median(e[:h]) if h else np.nan, np.median(e[h:])
        return (f"preq(last 40) {pq:.3f} | probe err {pe:.3f} (older half {pe_old:.3f}, newer half {pe_new:.3f}, {len(pj)} probes) "
                f"| preq/probe {pq / pe:.2f}" + (f" | windows {self.n_win}, waited {self.t_wait:.0f}s" if self.cont else ""))

    def _trainer(self):
        o = self.o; last, nw = None, 0; key = jax.random.PRNGKey(4242)
        while True:
            with self._cv:
                while self._job is None and not self._halt:
                    self._cv.wait()
                if self._halt:
                    return
                args, kw, ver = self._job
            nw = 0 if ver != last else nw + 1; last = ver
            lr = max(o["cont_lr0"] * o["cont_decay"] ** nw, o["cont_lr_min"]); key, k = jax.random.split(key)
            with self._lock:
                self.sur.fit(*args[:-1], k, o["cont_window"], **kw, window=dict(lr=lr, steps=o["cont_window"]), data_ver=ver)
                pub = (self.sur.P, self.sur.norm, ver)
            with self._cv:
                self._pub = pub + (nw + 1,); self.n_win += 1; self._cv.notify_all()

    def _join(self, need=1):
        if getattr(self, "cont", False) and self._tr is not None:          # continuous: newest window covering every submitted row
            t0 = time.time()                                               #   (need = windows on the newest rows)
            with self._cv:
                while self._pub is None or self._pub[2] < self._ver or (self._pub[2] == self._ver and self._pub[3] < need):
                    self._cv.wait()
                self.cur = self._pub[:2]
            self.t_wait += time.time() - t0
            return
        if self._pend is not None:
            t0 = time.time(); self._pend.result(); self.t_wait += time.time() - t0; self._pend = None
            self.cur = (self.sur.P, self.sur.norm)

    def fit_report(self):
        t = np.array(self.sur.tlog) if self.sur.tlog else np.zeros((0, 4))
        da = (f"DA acc last 20 meas {np.mean(self.da_log[-20:]):.2f} (all {np.mean(self.da_log):.2f}); " if self.da_log else "")
        r = da + (f"fits {len(t)}: quad {t[:, 0].sum():.1f}s floor {t[:, 1].sum():.1f}s mlp {t[:, 2].sum():.1f}s "
             f"(mean MLP steps {t[:, 3].mean() if len(t) else 0:.0f})")
        if self.sur.interp_log:
            il = np.array(self.sur.interp_log[-40:]); pq = np.array(self.preq[-40:]) if self.preq else np.array([np.nan])
            r += f"; INTERP med rel force err (last 40 fits) {np.nanmedian(il):.3f} vs preq {np.nanmedian(pq):.3f}"
        if getattr(self, "fresh", False):
            S = self.o["fresh_score"]; fl = self.fresh_log; pk = [p for p in self.pick if p is not None]
            r += (f"; FRESH fits {len(fl)}" + (f" (last: FD rows {fl[-1][0]}, adam {fl[-1][4] if len(fl[-1]) > 4 else 0} steps {fl[-1][2]:.0f}s, lbfgs {fl[-1][3]:.0f}s)" if fl else "")
                  + f", handed over {self._fused}, fresh picked {sum(pk)}/{len(pk)}"
                  + (f", err last {S}: fresh {np.median(self.err_f[-S:]):.3f} warm {np.median(self.err_w[-S:]):.3f}" if self.err_f else ""))
        if self.sur.heldout_log:
            h = np.array(self.sur.heldout_log[-40:])
            r += (f"; heldout last {len(h)}: chunks {h[:, 0].mean():.1f}, rel force err {np.median(h[:, 1]):.3f} -> {np.median(h[:, 2]):.3f}"
                  f", lr {h[-1, 4]:.2g}")
        return r

    # ---------------- main loop ----------------
    def frame(self):
        return (jnp.asarray(self.m), jnp.asarray(self.Lc))

    def sur_args(self):
        return self.cur if self.cur is not None else (self.sur.P, self.sur.norm)

    def run(self, ckpt=None):
        o, d, N = self.o, self.d, self.N
        if ckpt and os.path.exists(ckpt):
            self.load(ckpt); self.say(f"RESUMED at step {self.it}, {self.calls:.0f} calls/chain")
        else:
            self.measure(self.x)
            self.y = np.linalg.solve(self.Lc, (self.x - self.m).T).T
            self.key, ku = jax.random.split(self.key)
            u = np.asarray(jax.random.normal(ku, (N, d))); self.u = u / np.linalg.norm(u, axis=1, keepdims=True)
            lp, g = self.gy(self.y, self.frame(), self.sur_args(), self.T_explore); self.lp, self.g = np.asarray(lp), np.asarray(g)
            self.last_meas, self.next_check = 0, o["stop_check"]
        t_ck = time.time(); t0 = time.time()
        mbud = o["nsteps"] // o["meas_every"]                                # adaptive windows: the step budget is a measurement budget
        fused = o["fused"] and o["da_stage1"] and not o["trust"] and not getattr(self.stop, "anneal", False)
        while (self.it < o["nsteps"]) if o["meas_adapt"] == "fixed" else (len(self.X) <= mbud):
            if fused:
                if self._run_window(t0):
                    break
                if ckpt and time.time() - t_ck > o["ckpt_every"]:
                    self.save(ckpt); t_ck = time.time()
                continue
            self.it += 1; it = self.it
            Lmom = np.inf if it == 1 or o["da_stage1"] else o["laps_alpha"] * np.sqrt(np.trace(np.atleast_2d(np.cov(self.y.T))))
            eps_step = self.eps_seg if o["da_stage1"] else self.eps
            self.key, ks = jax.random.split(self.key)
            y2, u2, g2, lp2, dE = (np.asarray(a) for a in self.step(self.y, self.u, self.g, self.lp, eps_step, Lmom, self.frame(),
                                                                       self.sur_args(), self.T_explore, ks))
            act = it - self.last_meas <= self.n_i                          # chains past their window idle (no step, not a failure)
            fin = np.isfinite(dE) & np.all(np.isfinite(y2), 1) & np.isfinite(lp2); ok = fin & act
            self.dEs = self.dEs + np.where(ok, dE, np.where(act, np.inf, 0.0))   # stage-1 energy error (a failed step rejects the segment)
            self.y, self.u, self.g, self.lp = (np.where(ok[:, None], y2, self.y), np.where(ok[:, None], u2, self.u),
                                               np.where(ok[:, None], g2, self.g), np.where(ok, lp2, self.lp))
            eps_keep = self.eps
            self.eps, self.eev, self.wanted, _ = laps_eps(eps_step, np.where(ok, dE, 0.0)[act], fin[act], self.y[act], self.g[act], d, o["laps_C"], o["eps_up"],
                                                          o["eps_cap"], self.trust)
            if o["da_stage1"]:
                self.eps = eps_keep                                        # adjusted segments: eps moves only at window boundaries
            self.eps_hist.append(self.eps)
            self.x = self.m + self.y @ self.Lc.T; self.hist.append(self.x.copy())
            if it - self.last_meas == self.seg_n:
                self.measure(self.x); self.last_meas = it
                if o["da_stage1"] and self._mm_due:
                    self.adapt_metric(); self._mm_due = False
                self._new_window()
                if o["trust"]:                                             # energy trust: cap eps by the surrogate's misfit
                    bud = float(np.mean(self.n_i)) * self.wanted
                    if not np.isfinite(self.mis) and self.mis != np.inf or not np.isfinite(bud):
                        self.trust = self.eps
                    elif self.mis <= bud:
                        self.trust = np.inf
                    elif self.mis == np.inf:
                        self.trust = 0.5 * self.eps
                    else:
                        self.trust = max(self.eps * np.sqrt(bud / self.mis), 1e-6)
                    self.eps = min(self.eps, self.trust)
                self._refresh()
            if self._after_step(it, t0):
                break
            if ckpt and time.time() - t_ck > o["ckpt_every"]:
                self.save(ckpt); t_ck = time.time()
        else:
            self.status = "budget"; self.say(f"EXPLORE_UNCONVERGED: {o['nsteps']} steps without the stop rule firing")
        self._join()
        if self.cont and self._tr is not None:
            with self._cv:
                self._halt = True; self._cv.notify_all()
            self._tr.join(); self.sur.P, self.sur.norm = self.cur
        if getattr(self, "fresh", False) and self._ftr is not None:
            with self._fcv:
                self._fhalt = True; self._fjob = None; self._fcv.notify_all()
            tj = time.time(); self._ftr.join()                             # the fit in flight stops at its next 1k-step chunk (fs.halt)
            self.say(f"  fresh trainer stopped in {time.time() - tj:.1f}s")
        if self.o["probe_every"] > 0:
            self.say(f"  DIAG final {self.diag()}")
        self.say(f"  FIT-TIME total {self.fit_report()}, explore wall {time.time() - t0:.0f}s"
                 + (f", waited on async fits {self.t_wait:.0f}s" if self._pool is not None else "")
                 + (f", continuous: {self.n_win} windows, waited {self.t_wait:.0f}s" if self.cont else ""))
        return self.rows()

    def _after_step(self, it, t0):
        """per-step bookkeeping after the state moved (shared by both loops): metric flag, stop tick, log.  True = stop."""
        o = self.o
        if it % o["adapt_every"] == 0:
            if o["da_stage1"]:
                self._mm_due = True                                        # applied at the next window boundary
            else:
                self.adapt_metric()
        if it % o["diag_every"] == 0:
            due = self.calls >= self.next_check
            if due:
                self.next_check += o["stop_check"]
            act = self.stop.tick(due)
            if act == "stop":
                self.status = "stopped"; self.say(f"STOP at step {it}, {self.calls:.0f} calls/chain"); return True
            if isinstance(act, tuple) and act[0] == "T":
                self.T_explore = act[1]; self.trust = np.inf; self.mm_start = len(self.hist); self._refresh()
        if it % o.get("log_every", 200) == 0:
            self.say(f"[explore] it={it} calls/chain={self.calls:.0f} eps={self.eps:.3g} preq={self.preq[-1] if self.preq else np.nan:.3f} "
                     f"T={self.T_explore:.3f} t={time.time() - t0:.0f}s"
                     + (f" travel={np.exp(self.logn):.3g} window={np.mean(self.n_i):.1f} a1 {np.mean(self.a1_log[-20:]):.2f} a2 {np.mean(self.a2_log[-20:]):.2f} (DA acc last 20 {np.mean(self.da_log[-20:]):.2f})" if self.o["meas_adapt"] != "fixed" and self.da_log else ""))
            self.say(f"  FIT-TIME {self.fit_report()}")
            if self.o["probe_every"] > 0:
                self.say(f"  DIAG {self.diag()}")
        return False

    def _run_window(self, t0):
        """the rest of the current measurement window in one compiled loop, then the per-step bookkeeping in step order.
        Only for da_stage1 (Lmom = inf, eps_seg frozen) without trust: per-step laps_eps then only sets fields nothing reads.
        True = the stop rule fired (state rewound to that step)."""
        k0 = self.it - self.last_meas + 1; ns = self.seg_n; n = ns - k0 + 1
        B = 8
        while B < n:
            B *= 2
        args = (jnp.asarray(self.y), jnp.asarray(self.u), jnp.asarray(self.g), jnp.asarray(self.lp), jnp.asarray(self.dEs, float),
                self.eps_seg, np.inf, self.frame(), self.sur_args(), self.T_explore)
        win = lambda m: self.window(*args, self.key, jnp.asarray(self.n_i), k0, k0 + m - 1, B)
        y, u, g, lp, dEs, key, Ys = win(n)
        Ys = np.asarray(Ys); eps = self.eps
        for j in range(n):
            self.it += 1; it = self.it
            self.eps_hist.append(eps)
            x = self.m + Ys[j] @ self.Lc.T; self.hist.append(x.copy())
            if j == n - 1:
                self.y, self.u, self.g, self.lp, self.dEs, self.key = (np.asarray(y), np.asarray(u), np.asarray(g), np.asarray(lp),
                                                                       np.asarray(dEs), key)
                self.x = x
                self.measure(self.x); self.last_meas = it
                if self._mm_due:
                    self.adapt_metric(); self._mm_due = False
                self._new_window(); self._refresh()
            if self._after_step(it, t0):
                if j < n - 1:                                              # stopped inside the window: the state at that step
                    y, u, g, lp, dEs, key, _ = win(j + 1)
                    self.y, self.u, self.g, self.lp, self.dEs, self.key = (np.asarray(y), np.asarray(u), np.asarray(g), np.asarray(lp),
                                                                           np.asarray(dEs), key)
                    self.x = x
                return True
        return False

    def _new_window(self):
        o, N = self.o, self.N
        if o["meas_adapt"] == "chees_split":
            self.sgn = self.rng.permutation(np.resize([1.0, -1.0], N))
            self.n_i = np.clip(np.rint(np.exp(self.logn + o["meas_split"] * self.sgn) / max(self.eps, 1e-12)), 1, 1000).astype(int)
        if o["da_stage1"]:                                                 # MAMS segment: fresh momentum, eps frozen for the window
            self.eps_seg = self.eps
            self.key, ku = jax.random.split(self.key); u = np.array(jax.random.normal(ku, (N, self.d)))
            self.u = u / np.linalg.norm(u, axis=1, keepdims=True)
        else:
            self.n_i = np.full(N, int(o["meas_every"]))
        self.dEs = np.zeros(N)
        self.seg_n = int(self.n_i.max()); self.n_log.append(float(np.exp(self.logn)))   # travel l (chees_split) / log(meas_every eps0) unused (fixed)

    def _refresh(self):
        lp, g = self.gy(self.y, self.frame(), self.sur_args(), self.T_explore); self.lp, self.g = np.asarray(lp), np.asarray(g)

    def adapt_metric(self):
        """mass matrix = covariance over the longest stationary doubling window (>= last 200 steps)"""
        H = self.hist; n = len(H); start, W = max(0, n - 200), 400
        while W <= n:
            A, B = np.stack(H[-W:-W // 2]), np.stack(H[-W // 2:])
            sd = np.concatenate([A, B]).reshape(-1, self.d).std(0)
            if np.max(np.abs(A.reshape(-1, self.d).mean(0) - B.reshape(-1, self.d).mean(0)) / sd) > self.o["mm_tol"]:
                break
            start, W = n - W, 2 * W
        start = max(start, min(self.mm_start, n - 50))
        Hs = np.concatenate(H[start:])
        self.m = Hs.mean(0); self.Lc = np.linalg.cholesky(rridge(np.cov(Hs.T), 1e-6))
        self.y = np.linalg.solve(self.Lc, (self.x - self.m).T).T; self._refresh()
        if len(H) > 2 * 10 ** 4:                                           # keep memory bounded: older steps are never used again
            drop = len(H) - 10 ** 4; self.hist = H[drop:]; self.mm_start = max(0, self.mm_start - drop)

    # ---------------- outputs / checkpoint ----------------
    def rows(self):
        cat = lambda L, w: np.concatenate(L) if L else np.zeros((0,) + w)
        return dict(VX=cat(self.VX, (self.d,)), VY=cat(self.VY, ()), FX=cat(self.FX, (self.d,)), FV=cat(self.FV, (self.d,)),
                    FG=cat(self.FG, ()), FL=np.concatenate([l.reshape(-1) for l in self.L]), k=self.k,
                    GX=cat(self.GX, (self.d,)), GG=cat(self.GG, (len(self.fast),)), fast_idx=self.fast,
                    calls=self.calls * self.N, status=self.status,
                    DA=np.stack(self.da_dec) if getattr(self, "da_dec", None) else np.zeros((0, self.N, 3)),
                    # sur0 (2026-12-04): the surrogate explore ended on -> production runs its first transitions on it while the
                    #   hand-off fit trains in the background (no idle wait).  Only the published fit's params + its build args.
                    sur0=(dict(P=jax.device_get(self.cur[0]), norm=jax.device_get(self.cur[1]), q=self._q0, width=self.o["width"],
                               depth=self.o["depth"], wfd=self.o["wfd"], cg_iters=self.o["cg_iters"], f32=self.o["mlp_f32"])
                          if self.cur is not None and getattr(self, "_q0", None) is not None else None))

    _STATE = ["x", "y", "u", "g", "lp", "m", "Lc", "eps", "trust", "mis", "mm_start", "hist", "VX", "VY", "FX", "FV", "FG", "GX", "GG",
              "X", "G", "PD", "FLO", "L", "TV", "SV", "DL", "XP", "preq", "eps_hist", "calls", "it", "T_explore", "last_meas", "next_check", "key", "rng",
              "logn", "rn", "n_up", "n_log", "sgn", "n_i", "seg_n", "dEs"]

    def save(self, path):
        self._join()
        if getattr(self, "cont", False):
            with self._lock:
                return self._save(path)
        return self._save(path)

    def _save(self, path):
        st = {a: getattr(self, a) for a in self._STATE}
        st["sur"] = {a: getattr(self.sur, a) for a in ("net", "beta_prev", "dbeta", "n_fits", "cg_res", "P", "norm")}
        st["stop"] = {a: v for a, v in vars(self.stop).items() if a != "ex"}
        with open(path + ".tmp", "wb") as f:
            pickle.dump(jax.device_get(st), f, protocol=5)
        os.replace(path + ".tmp", path)

    def load(self, path):
        st = pickle.load(open(path, "rb"))
        for a in self._STATE:
            if a in st:                                                    # checkpoints older than a state field keep its init value
                setattr(self, a, st[a])
        for a, v in st["sur"].items():
            setattr(self.sur, a, v)
        # the rule's options come from THIS run's config, not the checkpoint (a resume with a changed stop_opts must use the new ones)
        cfg = {a: getattr(self.stop, a) for a in ("d2_thr", "anneal", "axis_check", "axis_win", "axis_n", "zc", "d2_tau_c", "width_tol", "width_win", "tilt_guard")
               if hasattr(self.stop, a)}
        for a, v in st["stop"].items():
            setattr(self.stop, a, v)
        for a, v in cfg.items():
            setattr(self.stop, a, v)
