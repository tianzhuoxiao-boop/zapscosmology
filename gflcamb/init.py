"""Stage 1: find the posterior mode and a Gaussian around it (validated on CAMB, examples/w0wamnu_from_lcdm, jobs 61214256 / 61215598).

  starts   the user's start point(s) (cfg x0), then draws of the yaml's ref distribution: K = 2-4 parallel runs
  probe    ONE round at the best start: noise level (ECnoise) and axis scales                        (newton.probe_steps)
  step     ONE round of full FD Hessians at candidate steps; the smallest stable one                 (newton.select_step)
  Newton   K lockstep trust-region runs, 2 rounds per iteration; stop at PD-repaired decrement < dec_tol (newton.tr_run);
           when the run holding the best log p terminates, the trailing runs are halted (they would only add wall time)
  select   the best log p over all runs
  Laplace  noise-floored, box-capped covariance at the best point                                    (newton.laplace_cov)
  EL2O     box-aware Gaussian fit from the Laplace start (posterior mean / spread, not the mode)     (el2o.el2o)
  hand-off the moments of q truncated to the prior box + n_starts_out draws
Numerically the same as gradfree_laps gfl/init.py:init_tr (2026-11-12 r8), reading its settings from the config.
"""
import numpy as np

from . import newton as NT
from .el2o import el2o as el2o_fit, draw_inbox
from .hessian import final_hessian


def ref_cov_scales(path, target, fallback):
    """per-parameter sd from a reference covariance (cobaya .covmat: '# name1 name2 ...' header + matrix; or .npz with cov +
    pnames), matched by name; parameters it does not list keep `fallback`.  Only the marginal scales are used (axis frame)."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=True); C = np.asarray(z["cov"], float); pn = [str(p) for p in z["pnames"]]
    else:
        pn = open(path).readline().lstrip("#").split(); C = np.loadtxt(path)
    s = np.array(fallback, float)
    for i, p in enumerate(target.names):
        if p in pn:
            s[i] = np.sqrt(C[pn.index(p), pn.index(p)])
    return s


def load_x0(x0, target):
    """start point(s) -> (m, d).  x0: None | list | .npy | .npz with x_opt / x0 / x / mode (+ pnames: matched by name)."""
    if x0 is None:
        return np.zeros((0, target.d))
    if isinstance(x0, str):
        if x0.endswith(".npy"):
            X = np.load(x0)
        else:
            z = np.load(x0, allow_pickle=True); key = next((k for k in ("x_opt", "x0", "x", "mode") if k in z.files), None)
            if key is None:
                raise KeyError(f"{x0}: no x_opt / x0 / x / mode array")
            X = np.atleast_2d(np.asarray(z[key], float))
            if "pnames" in z.files:
                pn = [str(p) for p in z["pnames"]]; miss = [p for p in target.names if p not in pn]
                if miss:
                    raise KeyError(f"{x0}: parameters missing: {miss}")
                X = X[:, [pn.index(p) for p in target.names]]
    else:
        X = np.asarray(x0, float)
    X = np.atleast_2d(np.asarray(X, float)); assert X.shape[1] == target.d, f"x0 has {X.shape[1]} columns, target d={target.d}"
    return X


def run_init(target, cfg, rng, say=print):
    """cfg = the config's `init` section.  Returns dict(X0, mean, cov, mode, logp_mode, info)."""
    c0, r0, w0, b0 = target.calls, target.rounds, target.waves, len(target.batches); d = target.d; S = target.slow_idx
    lo, hi = NT.open_box(target.lo, target.hi)
    D = target.ref_draws(20000, int(rng.integers(1 << 30))); smax = D.std(0)
    draw = lambda k: target.ref_draws(k, int(rng.integers(1 << 30)))
    box_sd = np.where(np.isfinite(target.hi - target.lo), (target.hi - target.lo) / np.sqrt(12), np.inf)
    Pn = max(target.pool_size, 1); rsz = 1 + 2 * d + len(S) * (len(S) - 1)
    K = int(cfg["runs"]) if cfg.get("runs", "auto") != "auto" else min(4, max(2, Pn // rsz))
    U = load_x0(cfg.get("x0"), target); nu = len(U)
    X = np.concatenate([U, draw(max(0, K - nu))])[:max(K, nu)]; f = target.logp(X); tries = 0
    if nu and not np.all(np.isfinite(f[:nu])):
        say(f"  INIT WARNING: {int(np.sum(~np.isfinite(f[:nu])))} of the {nu} given start points have log p = -inf")
    while not np.all(np.isfinite(f[nu:])) and tries < 50:
        bad = np.flatnonzero(~np.isfinite(f)); bad = bad[bad >= nu]; X[bad] = draw(len(bad)); f[bad] = target.logp(X[bad]); tries += 1
    ok = np.isfinite(f); X, f = X[ok], f[ok]
    if not len(X):
        raise RuntimeError("INIT: no finite start")
    kb = int(np.argmax(f)); xb = X[kb]
    eps, f4, curv, pi = NT.drive1(target, NT.probe_steps(xb, np.diag(smax), S, lo, hi))
    eps_f = max(float(eps[S].max(initial=0.0)), NT.EPS * max(1.0, abs(f[kb])))
    conc = np.isfinite(curv) & (curv > 0)
    s_ax = np.where(conc, np.minimum(1.0, 1 / np.sqrt(np.where(conc, curv, 1.0))), 1.0)
    M0 = np.diag(smax * s_ax)
    ctx = NT.Ctx(target, smax, eps_f, dec_tol=float(cfg.get("dec_tol", 0.5)), max_it=int(cfg.get("max_it", 60)), say=say)
    hz, si = NT.drive1(target, NT.select_step(ctx, xb, M0, cands=tuple(cfg.get("step_candidates", (0.25, 0.5, 1.0))),
                                              tol=float(cfg.get("step_tol", 0.25)))); ctx.hz = hz
    say(f"INIT: pool {Pn}, Hessian batch {rsz} -> {len(X)} runs ({nu} given); noise eps median {np.median(eps[S]):.2g} max {eps_f:.2g} nats "
        f"({pi['noise_fail']} directions unmeasurable); FD step {hz:.3g} sd (Hessian disagreement "
        + ", ".join(f"{c:g} vs {2 * c:g}: {d_:.3g}" for c, d_ in zip(si["cands"], si["disagreement"])) + f"; tol {si['tol']:g})")
    def halt(done, pending):                       # the extra runs only guard against a bad start and ride free while the leader
        lead = max(ctx.cur, key=ctx.cur.get)       # runs; once the run holding the best log p has terminated, nobody can show a
        return pending if lead in done else []     # better mode without costing wall time -> stop the rest (2026-11-19)
    res = NT.drive(target, {k: NT.tr_run(ctx, k, X[k], f[k], M0) for k in range(len(X))}, halt=halt if cfg.get("halt_trailing", True) else None)
    runs = [res[k] for k in sorted(res)]
    if not any(r["status"] in ("dec", "noise") for r in runs):
        say("  INIT WARNING: no run converged (dec / noise); using the best endpoint")
    best = max(runs, key=lambda r: r["f"]); fh = {}
    if cfg.get("final_hessian", True):
        # 2026-11-18: the Laplace Hessian is NOT Newton's last one.  Near the CAMB optimum Newton's frame-relative FD step is
        # noise-dominated (narrow frame -> tiny step -> stiff curvature; optimum value biased high).  gflcamb.hessian: fixed
        # reference-scale frame, step per slow axis from ECnoise-vs-Richardson error balance, centre-free stencils, and a
        # second Hessian at 2h* as a stability report.  Newton itself is unchanged.
        Dref = smax if not cfg.get("ref_cov") else ref_cov_scales(cfg["ref_cov"], target, smax)
        FH = NT.drive1(target, final_hessian(best["x"], Dref, S, target.fast_idx, best["f"], ctx.hz, lo=ctx.lo, hi=ctx.hi, say=say))
        if not np.all(np.isfinite(FH["A"])):
            raise RuntimeError(f"INIT: final Hessian not finite at {np.argwhere(~np.isfinite(FH['A']))[:6].tolist()}")
        M = np.diag(Dref); Az = M @ FH["A"] @ M; h = FH["h"]; lam = FH["lam"]
        fh = dict(final_h=(FH["h"] / Dref).tolist(), final_eps=FH["eps"].tolist(), final_nbad=list(FH["nbad"]))
        say("  final Hessian (fixed reference frame): slow steps " + " ".join(f"{target.names[k]} {FH['h'][k] / Dref[k]:.3g}" for k in S)
            + " ref-sd; eps " + " ".join(f"{FH['eps'][k]:.2g}" for k in S))
        if np.all(np.isfinite(FH["A2"])):                                # stability report: conditional widths at h* vs 2h*
            g1 = 1 / np.sqrt(np.abs(np.diag(FH["A"]))); g2 = 1 / np.sqrt(np.abs(np.diag(FH["A2"])))
            say("  stability (cond sd at h* / at 2h*): " + " ".join(f"{target.names[k]} {g1[k] / g2[k]:.3g}" for k in S))
            fh["final_stab"] = (g1 / g2).tolist()
    else:                                                                # pre-2026-11-18 path: Newton's own last Hessian
        M = best["M"]; Az = best["Az"]; h = best["h"]
        if Az is None:                                                   # last Hessian was before the final step: one more round
            def one():
                xc, P = NT.hess_points(ctx, best["x"], M, h); Y, G = yield P
                return NT.hess_parse(ctx, best["x"], xc, M, h, Y, G)
            _, Az, _ = NT.drive1(target, one())
            if Az is None:
                raise RuntimeError("INIT: Hessian at the chosen optimum is not finite")
        lam = ctx.noise_bound(h, best["f"])
    Mi = np.linalg.inv(M)
    for k, r in enumerate(runs):
        dz = Mi @ (r["x"] - best["x"]); dist = float(np.sqrt(max(dz @ Az @ dz, 0.0)))
        say(f"  run {k}: {r['status']} after {r['iters']} iterations, log p {r['f']:.6g} (best - {best['f'] - r['f']:.3g}), distance to best {dist:.2g} sd")
    cov, nun = NT.laplace_cov(Az, M, lam, box_sd, S); mean = best["x"]
    say(f"  Laplace at the best optimum: {nun} unresolved directions (noise bound {lam:.3g})")
    info = dict(runs=len(X), status=[r["status"] for r in runs], iters=[r["iters"] for r in runs], hz=hz, step_disagreement=si["disagreement"],
                eps_max=eps_f, n_unres=nun, map_calls=target.calls - c0, map_waves=target.waves - w0, **fh)
    if cfg.get("el2o", True):
        E = el2o_fit(target.logp, mean, np.linalg.cholesky(cov), lo, hi, np.random.default_rng(int(rng.integers(1 << 30))),
                     n_mult=1.5, round_size=Pn, say=say)
        mean, cov = E["mu"], E["cov"]; info.update(el2o=E["status"], el2o_best_it=E["best_it"], elbo=E["elbo"], elbo_laplace=E["elbo_laplace"])
    if cfg.get("curv_check", False):             # 2026-11-16 patch (see curvature_check); off since 2026-11-18: final_hessian fixes the cause
        cov, ci = curvature_check(target.logp, best["x"], cov, target.proposal, target.lo, target.hi,
                                  tol=float(cfg.get("curv_tol", 2.0)), say=say)
        info.update(ci)
    n = int(cfg.get("n_starts_out", 64)); nm = max(20000, 2000 * d)
    Xm, lz = draw_inbox(mean, np.linalg.cholesky(cov), nm, target.lo, target.hi, np.random.default_rng(int(rng.integers(1 << 30))))
    X0, _ = draw_inbox(mean, np.linalg.cholesky(cov), n, target.lo, target.hi, rng)
    if lz < np.log(0.99) and len(Xm) > 10 * d:
        mean, cov = Xm.mean(0), np.cov(Xm.T); info["truncated_moments"] = float(np.exp(lz))
        say(f"  start moments of q truncated to the box (in-box fraction {np.exp(lz):.3f})")
    if len(X0) < n:
        X0 = np.clip(mean + rng.normal(size=(n, d)) @ np.linalg.cholesky(cov).T, lo, hi)
    info.update(calls=target.calls - c0, rounds=target.rounds - r0, waves=target.waves - w0,
                batch_wall=[[int(a), round(float(b), 3)] for a, b in target.batches[b0:]])
    say(f"INIT: {target.calls - c0} calls in {target.rounds - r0} rounds ({target.waves - w0} waves of {Pn}), log p(mode) {best['f']:.6g}")
    return dict(X0=X0, mean=mean, cov=cov, mode=best["x"], logp_mode=best["f"], info=info)


def curvature_check(logp, x, cov, steps, lo, hi, tol=2.0, say=print, F=None):
    """2026-11-16 guard on the init Gaussian (run pact_lowl_lift_hsc: Newton/EL2O covariance 37x too narrow in A_L, 4-8x in
    logA / omch2, although the mode was right).  At the mode x, one batch of 2d exact log p evaluations at x +- h_i e_i
    (h_i = max(steps_i, the Gaussian's conditional sd), clipped to the box) gives the measured conditional sd
    m_i = h_i / sqrt(-(f+ - 2 f0 + f-)); the Gaussian's is g_i = 1/sqrt(precision_ii).  Where m_i/g_i is outside [1/tol, tol],
    row and column i of cov are rescaled by m_i/g_i (this changes that conditional sd by exactly that factor and keeps the
    correlations).  Directions that are flat/convex (no curvature) or blocked by the box are reported and left as they are.
    Returns (cov, info)."""
    d = len(x); prec = np.linalg.inv(cov); g = 1 / np.sqrt(np.diag(prec))
    h = np.maximum(np.asarray(steps, float), g)
    room = np.minimum(x - lo, hi - x); h = np.where(np.isfinite(room), np.minimum(h, 0.999 * room), h)
    P = np.concatenate([x[None], x + np.diag(h), x - np.diag(h)])
    F = np.asarray(logp(P) if F is None else F, float); f0, fp, fm = F[0], F[1:d + 1], F[d + 1:]
    c = -(fp - 2 * f0 + fm) / h ** 2
    ok = np.isfinite(c) & (c > 0) & (h > 0)
    m = np.where(ok, 1 / np.sqrt(np.where(ok, c, 1.0)), np.nan)
    r = np.where(ok, m / g, 1.0)
    fix = ok & ((r > tol) | (r < 1 / tol))
    # rescale the conditional sd of flagged directions, but do NOT trust the correlations the bad fit produced: damp each flagged
    # row/col of the correlation matrix by 1/sqrt(ratio-mismatch) (ratio 37 -> x0.16), then cap every marginal sd at the uniform
    # box sd (hi-lo)/sqrt(12) (offline test on run A: plain row/col rescaling inflated mnu to 0.23 and HMcode A to 3.7)
    sd0 = np.sqrt(np.diag(cov)); R = cov / np.outer(sd0, sd0)
    # damp only GROSSLY wrong directions (mismatch > 10: their correlations come from a broken fit); moderately off ones keep their
    # correlations (offline test: damping tau x2 / logA x4 destroyed the genuine tau-logA degeneracy, logA sd 0.0017 vs 0.011)
    mis = np.where(fix, np.maximum(r, 1 / r), 1.0); damp = np.where(mis > 10.0, 1 / np.sqrt(mis), 1.0)
    R2 = R * np.outer(damp, damp); np.fill_diagonal(R2, 1.0)
    # conditional sd under R2 for the new marginal sd s: cond_i = s_i / sqrt(Q_ii), Q = inv(R2) -> set s_i = target_cond_i * sqrt(Q_ii)
    Q = np.linalg.inv(R2); tgt = np.where(fix, m, g)
    s_new = np.where(fix, tgt * np.sqrt(np.diag(Q)), sd0)
    box = (hi - lo) / np.sqrt(12.0); s_new = np.where(np.isfinite(box), np.minimum(s_new, box), s_new)
    cov2 = R2 * np.outer(s_new, s_new)
    if np.min(np.linalg.eigvalsh(cov2)) <= 0:                     # safety: fall back to diagonal for flagged rows
        R2[fix, :] = 0; R2[:, fix] = 0; np.fill_diagonal(R2, 1.0); cov2 = R2 * np.outer(s_new, s_new)
    info = dict(curv_ratio=[float(v) for v in r], curv_fixed=[int(i) for i in np.flatnonzero(fix)],
                curv_unmeasured=[int(i) for i in np.flatnonzero(~ok)], curv_logp0=float(f0))
    say(f"  CURVATURE CHECK ({2 * d} evals at the mode): measured/Gaussian conditional sd ratio range "
        f"{np.nanmin(np.where(ok, r, np.nan)):.3g}..{np.nanmax(np.where(ok, r, np.nan)):.3g}; "
        f"{int(fix.sum())} rescaled (tol x{tol:g}), {int((~ok).sum())} unmeasured (flat / at the box)")
    for i in np.flatnonzero(fix):
        say(f"    param {i}: Gaussian conditional sd {g[i]:.3g} -> measured {m[i]:.3g} (x{r[i]:.3g})")
    info["curv_F"] = [float(v) for v in F]
    return cov2, info


def save_explorer_start(res, path):
    """the explorer start file (<P>_x0.npz): start draws, mass matrix and fixed Gaussian, in the research engines' format."""
    d = len(res["mean"])
    np.savez(path, X0=np.asarray(res["X0"]), mean=np.asarray(res["mean"]), mode=np.asarray(res["mode"]), cov=np.asarray(res["cov"]),
             init_X=np.zeros((0, d)), init_Y=np.zeros(0), init_GX=np.zeros((0, d)), init_GG=np.zeros((0, d)), init_GL=np.zeros(0),
             info=np.array("gflcamb.init (Newton + EL2O)"))
