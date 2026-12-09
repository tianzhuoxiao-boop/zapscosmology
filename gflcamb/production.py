"""Production: surrogate trajectories + Metropolis-Hastings on the TRUE log p at the endpoint (one true call per chain per transition).
Port of run_real.py on the default path (RESULTS secs. 122, 168-184).

Frame: x = xm + Lc z with (xm, Sigma) from the hand-off, fixed for the run.
Per transition: fresh unit momentum; per-chain step size eps e^{+-0.3} (ESJD controller); n ~ U{1..2s-1} billiard steps of the
surrogate (exact reflection at the box); accept with log U < Dlog p_true - DK.  Every `refit_every` transitions the surrogate is
refit (warm) on: the hand-off rows (permanent, never trimmed) + the newest 16384 post-MH chain states (+ fast-gradient rows at
every endpoint, cosmology).  The stop rule (default ess_lb) decides when to stop; the kept window starts after its burn-in.

Deliberate differences from run_real.py: no 1024 paid Laplace-ellipse training draws (they were retired by tx ~4); the start
ensemble is paid once (not twice); no throw-away first fit.
"""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp

from .surrogate import Surrogate, BATCH, rridge
from .dynamics import make_billiard_step, ESJDController
from .stops import PRODUCTION_STOPS, tau_geyer

DEFAULTS = dict(transitions=300, max_transitions=1200, steps=10, eps_split=0.3, refit_every=10, max_rows=16384,
                width=128, depth=2, wfd=1.0, cg_iters=60, cold_steps=1000, warm_steps=300,
                stop="ess_lb", stop_opts=dict(target=1000), fast_grad_rows=True,
                L_adapt="none", sur_acc_target=0.9, L_lr=0.05, L_split=0.3, overlap_handoff=True,
                fit_stop="fixed", stop_cold=dict(chunk=2000, max_steps=60000, lr=3e-3, tol=0.02, cut=0.3, max_cuts=2),
                stop_warm=dict(chunk=500, max_steps=6000, lr=1e-3, tol=0.02, cut=0.3, max_cuts=1), cold_holdout=2000,
                async_fit=False, fresh_steps=10000, fresh_passes=0, sur_pick=0, mlp_f32=False)
# fit_stop="fresh" (2026-12-02, from explore tF_poco_s1): all rows (no FD radius filter, no production row cap) and a long cold
#   hand-off fit (fresh_steps, cosine from 3e-3), explore's net (depth 3, wfd 100); warm refits as in "fixed".
# async_fit (2026-12-02): warm refits run in a background thread during the next transition's trajectories + endpoint wave; the
#   new fit is swapped in between transitions (after the wave), so every transition uses one fixed surrogate (MH exact).
# sur_pick (2026-12-03): S > 0 keeps the hand-off net frozen beside the warm-refit chain and scores both, every transition, on the
#   new proposals (paid, not yet trained on by either): acceptance loss mean(1 - exp(-|Dsur - Dlog p_true|)).  After each warm swap
#   the scores restart; once both have S scores on the same transitions, transitions use the lower-mean one (sticky until then).
#   Live tWp explore: the warm-refit net was 3x worse than the untouched fresh net (far tail .8 vs .3).  0 = off (old behaviour).
# fit_stop: "fixed" = cold_steps / warm_steps cosine fits (default recipe).  "heldout" (2026-12-01, experimental): chunked training with
#   reduce-on-plateau, scored on the held-out Dlog p error (what MH sees).  Cold hand-off fit: held out = start ensemble + cold_holdout
#   random hand-off value rows (not trained on).  Warm refit: prequential -- trains on rows up to the previous block, scored on the newest
#   block's proposal endpoints (paid, never trained on); they enter the next refit.
# L_adapt: "none" = the default recipe (per-chain ESJD split on eps, n ~ U{1..2s-1}).
#          "chees" (2026-12-01, experimental): decouple the two jobs.  eps <- integration accuracy only: surrogate-energy acceptance
#          mean(min(1, exp(Dsur - DK))) driven to sur_acc_target (free, no true calls; true-vs-surrogate value error excluded).
#          L <- mixing: ChEES (Hoffman, Radul & Sountsov 2021) gradient from the paid endpoints, Adam in log L.  One COMMON jittered
#          step count per transition, n = max(1, round(h L / eps)), h ~ U(0, 2): no per-chain freezing.


def run_production(target, ho, seed=0, say=print, partial_out=None, **opts):
    o = {**DEFAULTS, **opts}; d = target.d
    rng = np.random.default_rng(seed); key = jax.random.PRNGKey(7 + seed)
    xm = np.asarray(ho["xm"], float); Lc = np.linalg.cholesky(rridge(np.asarray(ho["Sigma"], float), 1e-14)); Li = np.linalg.inv(Lc)
    z = lambda X: (X - xm) @ Li.T
    xof = lambda Z: Z @ Lc.T + xm
    tr = ho["train"]
    fresh = o["fit_stop"] == "fresh"
    if fresh:                                                              # explore's net (tested: tPxl_poco_s1)
        o["depth"], o["wfd"] = 3, float(o.get("wfd_fresh", 100.0))       # 2026-12-07: wfd_fresh = sweep hook (default = explore's 100)
    sur = Surrogate(d, width=o["width"], depth=o["depth"], wfd=o["wfd"], cg_iters=o["cg_iters"], seed_net=4100 + seed, floor=False, f32=o["mlp_f32"],
                    fd_q=None if fresh else 0.98)
    if fresh:
        o["max_rows"] = 10 ** 9; o["cold_steps"] = o["fresh_steps"]
    fast = target.fast_idx if (o["fast_grad_rows"] and len(target.fast_idx)) else np.zeros(0, int)

    # start ensemble: one paid evaluation, chains with a non-finite value dropped
    X = np.asarray(ho["ensemble"], float); c0 = target.calls; tw0 = time.time()
    if len(fast):
        lp, G = target.fast_grad(X); GXp, GGp = [X[np.all(np.isfinite(G), 1)]], [G[np.all(np.isfinite(G), 1)]]
    else:
        lp = target.logp(X); GXp, GGp = [], []
    ok = np.isfinite(lp); X, lp = X[ok], lp[ok]; nchain = len(X)
    say(f"PRODUCTION {nchain} chains (dropped {int((~ok).sum())} non-finite), d={d}, fast-gradient rows: {len(fast) > 0}; "
        f"start-ensemble wave {time.time() - tw0:.1f}s")   # 2026-12-04: real4 spent 72 s before this line (real3 9 s), cause unknown
    VXp, VYp = [X], [lp]                                                   # production value rows (post-MH states), FIFO
    HXb, HYb = [], []                                                      # proposal endpoints per transition (held-out blocks)
    ho_mode = o["fit_stop"] == "heldout"
    def refit(steps, snap):
        nonlocal key
        key, kk = jax.random.split(key)
        VXp, VYp, HXb, HYb, GXp, GGp, X = snap                          # row lists (async: a snapshot taken at submit)
        hold = stop_ = None; tX, tY = tr["X"], tr["Y"]
        if ho_mode and sur.P is None:                                      # cold hand-off fit
            rr = np.random.default_rng(555 + seed); hid = rr.choice(len(tX), size=min(o["cold_holdout"], len(tX) // 10), replace=False)
            msk = np.ones(len(tX), bool); msk[hid] = False
            hold = (np.concatenate([VXp[0], tX[hid]]), np.concatenate([VYp[0], tY[hid]])); tX, tY = tX[msk], tY[msk]
            src_x, src_y = [], []; stop_ = o["stop_cold"]
        elif ho_mode and len(HXb) >= o["refit_every"]:                     # warm: prequential block
            hold = (np.concatenate(HXb[-o["refit_every"]:]), np.concatenate(HYb[-o["refit_every"]:]))
            src_x, src_y = VXp[:-o["refit_every"]], VYp[:-o["refit_every"]]; stop_ = o["stop_warm"]
        else:
            src_x, src_y = VXp, VYp
        PX = np.concatenate(src_x)[-o["max_rows"]:] if src_x else np.zeros((0, d))
        PY = np.concatenate(src_y)[-o["max_rows"]:] if src_y else np.zeros(0)
        VX = np.concatenate([tX, PX]); VY = np.concatenate([tY, PY])
        keep = np.r_[np.ones(len(tX)), np.zeros(len(PX))]
        GXs = [a for a in ([tr.get("GX")] + GXp) if a is not None and len(a)] if len(fast) else []
        GGs = [a for a in ([tr.get("GG")] + GGp) if a is not None and len(a)] if len(fast) else []
        old = sur.P
        sur.fit(VX, VY, tr["DX"], tr["DV"], tr["DG"], xm, Lc, kk, steps,
                GX=np.concatenate(GXs) if GXs else None, GG=np.concatenate(GGs) if GGs else None, fast_idx=fast, keep=keep,
                hold=hold, stop=stop_, say=say)
        Zc = z(X[-256:]); Xc = jnp.asarray(xof(Zc)); v = np.asarray(sur.value_b(sur.P, sur.norm, Xc))
        # 2026-12-05: batched (compiled) values must equal eager per-point values -- catches miscompiled evaluators that return
        #   finite garbage, not only NaN (jax 0.10.2 CPU constant-matrix bug, see Surrogate._build)
        ve = np.array([float(sur.f(sur.P, sur.norm, Xc[i])) for i in (0, len(Xc) // 2, len(Xc) - 1)])
        if np.all(np.isfinite(v)) and not np.allclose(v[[0, len(Xc) // 2, len(Xc) - 1]], ve, rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"SURROGATE_MISCOMPILE: batched {v[[0, len(Xc) // 2, len(Xc) - 1]]} vs eager {ve}")
        if not np.all(np.isfinite(v)):
            if old is None:
                raise RuntimeError("REFIT_FAIL: non-finite surrogate on the first fit")
            sur.P = old; say("  REFIT_REJECTED (non-finite surrogate); keeping the previous fit")
    pool = ThreadPoolExecutor(1) if o["async_fit"] else None; pend = None; t_wait = 0.0
    # fresh_passes (2026-12-03): hand-off fit length = passes over the value rows, floor cold_steps (as explore's fresh fits)
    n0 = max(o["cold_steps"], int(np.ceil(o["fresh_passes"] * len(tr["X"]) / BATCH))) if fresh else o["cold_steps"]
    # overlap_handoff (2026-12-04): with async fits and explore's final surrogate in the hand-off, the hand-off fit trains in the
    #   background while the first transitions run on explore's surrogate (MH on true values either way: only efficiency changes);
    #   swap at the first transition boundary after it finishes.  real4 CAMB: the synchronous fit idled 240 workers for 76 s.
    s0 = ho.get("sur0") if (pool is not None and o["overlap_handoff"]) else None
    t0 = time.time(); snap0 = (list(VXp), list(VYp), list(HXb), list(HYb), list(GXp), list(GGp), X.copy()); pend0 = None
    if s0 is not None:
        pend0 = pool.submit(refit, n0, snap0)
        sp = Surrogate(d, s0["q"][0], s0["q"][1], width=s0["width"], depth=s0["depth"], wfd=s0["wfd"], cg_iters=s0["cg_iters"], fd_q=None, f32=s0["f32"])
        sp.P, sp.norm = s0["P"], tuple(jnp.asarray(a) for a in s0["norm"])
        say(f"  hand-off fit ({len(tr['X'])} value + {len(tr['DX'])} FD rows, {n0} steps) in the background; first transitions on explore's final surrogate")
    else:
        refit(n0, snap0); say(f"  hand-off fit: {len(tr['X'])} value + {len(tr['DX'])} FD rows, {n0} steps in {time.time() - t0:.1f}s")
    Pcur = sur.P if pend0 is None else sp.P                                # the surrogate transitions use; changes only at a swap
    S_pk = int(o["sur_pick"]); Pho, Pw = sur.P, sur.P; e_ho, e_w, use_ho = [], [], False; n_pick = [0, 0]

    vz = lambda P, zz: sur.f(P, sur.norm, jnp.asarray(xm) + jnp.asarray(Lc) @ zz)   # surrogate in z (norm fixed: frame never changes)
    step, vg = make_billiard_step(vz, d, xm, Lc, target.lo, target.hi)
    if pend0 is not None:
        vzp = lambda P, zz: sp.f(P, sp.norm, jnp.asarray(xm) + jnp.asarray(Lc) @ zz)
        step_p, vg_p = make_billiard_step(vzp, d, xm, Lc, target.lo, target.hi)
    ctl = ESJDController(0.5 / np.sqrt(d), o["eps_split"]); stop = PRODUCTION_STOPS[o["stop"]](**o["stop_opts"])
    chees = o["L_adapt"] in ("chees", "chees_split"); csplit = o["L_adapt"] == "chees_split"
    # chees_split (2026-12-01): paired L split.  Half the chains integrate L e^{+L_split}, half L e^{-L_split} (shared jitter draw),
    # per-chain n_i = round(h L_i / eps); chains past n_i are frozen (idle surrogate steps only -- no extra true calls).  Score per half:
    # ChEES = mean alpha (|z'-m|^2 - |z-m|^2)^2; log L moves along log(ChEES+/ChEES-) (EMA, gain .5/sqrt(1+t/50), like the eps ESJD split).
    rL = 0.0
    if chees:
        epsC = 0.5 / np.sqrt(d); logL = np.log(o["steps"] * epsC); am_, av_ = 0.0, 0.0; L_hist = []
    Zc = z(X); chain, acc_hist, eps_hist = [], [], []; info = None; t_start = time.time()
    for t in range(o["max_transitions"]):
        if t >= o["transitions"] and not stop.need(nchain) <= o["max_transitions"]:
            break
        u = rng.normal(size=(nchain, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        if csplit:
            sgL = rng.permutation(np.resize([1.0, -1.0], nchain)); hj = rng.uniform(0.0, 2.0)
            n_i = np.maximum(1, np.rint(hj * np.exp(logL + o["L_split"] * sgL) / epsC)).astype(int); ns = int(n_i.max())
            e = np.full(nchain, epsC); n_ij = jnp.asarray(n_i)
        elif chees:
            hj = rng.uniform(0.0, 2.0); ns = int(max(1, np.rint(hj * np.exp(logL) / epsC))); e = np.full(nchain, epsC)
        else:
            e = ctl.split(rng, nchain); ns = int(rng.integers(1, 2 * o["steps"]))
        stp, vgt = (step_p, vg_p) if pend0 is not None else (step, vg)     # provisional (explore) surrogate until the hand-off fit lands
        P = Pcur; Zj = jnp.asarray(Zc); lp0, g = vgt(P, Zj); U = jnp.asarray(u); ke = np.zeros(nchain); Ej = jnp.asarray(e)
        for k_ in range(ns):
            if csplit:
                Zn, Un, _, gn, dk = stp(P, Zj, U, g, Ej); on = k_ < n_ij
                Zj = jnp.where(on[:, None], Zn, Zj); U = jnp.where(on[:, None], Un, U); g = jnp.where(on[:, None], gn, g)
                ke += np.asarray(jnp.where(on, dk, 0.0))
            else:
                Zj, U, _, g, dk = stp(P, Zj, U, g, Ej); ke += np.asarray(dk)
        Zp = np.asarray(Zj); Xp = xof(Zp)
        if len(fast):
            lpn, Gn = target.fast_grad(Xp); okg = np.all(np.isfinite(Gn), 1); GXp.append(Xp[okg]); GGp.append(Gn[okg])
        else:
            lpn = target.logp(Xp)
        if pend0 is not None and pend0.done():                             # the hand-off fit landed: switch to it
            pend0.result(); pend0 = None; Pcur = Pho = Pw = sur.P
            say(f"  hand-off fit: {len(tr['X'])} value + {len(tr['DX'])} FD rows, {n0} steps in {time.time() - t0:.1f}s (background); switching at tx {t + 1}")
        if pend is not None:                                               # async: swap in the background fit between transitions
            tw = time.time(); pend.result(); t_wait += time.time() - tw; pend = None; Pcur = sur.P
            if S_pk > 0:
                Pw = sur.P; e_ho, e_w = [], []; Pcur = Pho if use_ho else Pw
        okh = np.isfinite(lpn); HXb.append(Xp[okh]); HYb.append(lpn[okh])
        if S_pk > 0 and Pw is not Pho:                                    # score both candidates on these new proposals
            dtrue = lpn - lp; fin = np.isfinite(dtrue)
            for Pc_, lst in ((Pho, e_ho), (Pw, e_w)):
                ds = np.asarray(vg(Pc_, jnp.asarray(Zp))[0]) - np.asarray(vg(Pc_, jnp.asarray(Zc))[0])
                lst.append(float(np.mean(1.0 - np.exp(-np.abs(np.where(fin, ds - dtrue, 0.0))[fin]))) if fin.any() else np.nan)
            if len(e_ho) >= S_pk:
                use_ho = np.nanmean(e_ho[-S_pk:]) < np.nanmean(e_w[-S_pk:])
            Pcur = Pho if use_ho else Pw; n_pick[int(use_ho)] += 1
        delta = lpn - lp - ke
        a = np.log(rng.random(nchain)) < np.where(np.isfinite(delta), delta, -np.inf)
        jump = a * np.sum((Zp - Zc) ** 2, 1)
        if chees:
            eps_used = epsC
            dsur = np.asarray(vgt(P, Zj)[0]) - np.asarray(lp0) - ke               # surrogate-only energy error (integration error)
            asur = float(np.mean(np.minimum(1.0, np.exp(np.where(np.isfinite(dsur), dsur, -np.inf)))))
            epsC = float(np.clip(epsC * np.exp(0.5 / np.sqrt(1 + t / 50) * (asur - o["sur_acc_target"])), 1e-6, 1e3))
            alpha = np.minimum(1.0, np.exp(np.where(np.isfinite(delta), np.minimum(delta, 0.0), -np.inf)))
            m = 0.5 * (Zc.mean(0) + (alpha[:, None] * Zp + (1 - alpha[:, None]) * Zc).mean(0))
            cdiff = np.sum((Zp - m) ** 2, 1) - np.sum((Zc - m) ** 2, 1)
            if csplit:
                ch = alpha * cdiff ** 2
                r_t = np.log((ch[sgL > 0].mean() + 1e-300) / (ch[sgL < 0].mean() + 1e-300))
                rL = 0.7 * rL + 0.3 * float(np.clip(r_t, -1.0, 1.0))
                logL = float(np.clip(logL + 0.5 / np.sqrt(1 + t / 50) * rL, np.log(epsC), np.log(100.0 * np.sqrt(d))))
            else:
                gL = float(np.mean(alpha * cdiff * np.sum((Zp - m) * np.asarray(U), 1))) * ns * eps_used   # d ChEES / d log L
                am_ = 0.9 * am_ + 0.1 * gL; av_ = 0.999 * av_ + 0.001 * gL ** 2
                mh_, vh_ = am_ / (1 - 0.9 ** (t + 1)), av_ / (1 - 0.999 ** (t + 1))
                logL = float(np.clip(logL + o["L_lr"] * mh_ / (np.sqrt(vh_) + 1e-12), np.log(epsC), np.log(100.0 * np.sqrt(d))))
            L_hist.append(np.exp(logL))
        else:
            eps_used = ctl.eps; ctl.update(jump)
        X = np.where(a[:, None], Xp, X); Zc = z(X); lp = np.where(a, lpn, lp)
        acc_hist.append(a.mean()); eps_hist.append(eps_used); chain.append(X.copy())
        say(f"tx {t}: acc {a.mean():.2f} eps {(epsC if chees else ctl.eps):.3g} -2logp/d {np.median(-2 * lp) / d:.3f} nstep {ns}"
            + (f" L {np.exp(logL):.2f} asur {asur:.2f}" if chees else "")
            + (f" | PICK {'handoff' if use_ho else 'warm'} (accloss handoff {np.nanmean(e_ho[-S_pk:]):.3f} warm {np.nanmean(e_w[-S_pk:]):.3f}, n {len(e_ho)})"
               if S_pk > 0 and e_ho else ""))
        stopped, ci = stop.check(chain, t, nchain, seed)
        if ci is not None:
            say(f"  STOP-CHECK tx {ci['tx']}: window [{ci['burn']}, {ci['tx']}) tau_max {ci['tau']:.1f} ESS {ci['ess']:.0f} "
                f"(95% lower {ci['ess_lo']:.0f}, dispersion p {ci['disp_p']:.3f}, drift p {ci.get('drift_p', float('nan')):.3f}, window {ci.get('n_over_tau', float('nan')):.1f} tau)")
            if partial_out:          # 2026-12-04: keep the chain so far (a timeout used to lose every production draw; freal1 90-D)
                np.savez(partial_out, positions=np.stack(chain[ci["burn"]:t + 1]), burn=ci["burn"], tx=t + 1, tau=ci["tau"], ess=ci["ess"],
                         ess_lo=ci["ess_lo"], status="partial")
        if stopped:
            info = ci; chain = chain[ci["burn"]:t + 1]; say(f"PRODUCTION STOP at tx {t + 1}, keeping {len(chain)} tx after burn-in {ci['burn']}"); break
        okr = np.isfinite(lp); VXp.append(X[okr]); VYp.append(lp[okr])
        if (t + 1) % o["refit_every"] == 0 and pend0 is None:               # no warm refit while the hand-off fit is still training
            if pool is not None:                                             # snapshot the row lists; fit in the background
                pend = pool.submit(refit, o["warm_steps"], (list(VXp), list(VYp), list(HXb), list(HYb), list(GXp), list(GGp), X.copy()))
            else:
                refit(o["warm_steps"], (VXp, VYp, HXb, HYb, GXp, GGp, X)); Pcur = sur.P
                if S_pk > 0:
                    Pw = sur.P; e_ho, e_w = [], []; Pcur = Pho if use_ho else Pw
    if pend is not None:
        pend.result()
    if pend0 is not None:
        pend0.result()
    if pool is not None:
        say(f"  async refits: waited {t_wait:.1f}s in total")
    if S_pk > 0:
        say(f"  SUR-PICK: transitions on the hand-off net {n_pick[1]}, on the warm net {n_pick[0]} (scored transitions)")
    status = "converged" if info else "unconverged"
    if info is None:
        say(f"PROD_UNCONVERGED: stop rule never fired in {len(chain)} transitions (second half kept)"); chain = chain[len(chain) // 2:]
    W = np.stack(chain); tf = float(tau_geyer(W).max()) if len(W) >= 20 else np.nan
    am = float(np.mean(acc_hist[-max(10, len(chain) // 2):])); tp = (2 - am) / max(am, 1e-3)
    slow = tf / tp > 5
    say(f"MIX-CHECK: tau_max {tf:.1f} vs independence limit (2-a)/a {tp:.2f} at acc {am:.2f} -> ratio {tf / tp:.1f}"
        + ("  PROD_SLOWMIX (surrogate dynamics are local: slow modes may hide)" if slow else ""))
    return dict(positions=W.reshape(-1, d), final=X, logp=lp, acc=np.asarray(acc_hist), eps=np.asarray(eps_hist), status=status,
                slowmix=bool(slow), stop_info=info or {}, calls=target.calls - c0, wall=time.time() - t_start)
