"""Init: best fit (MAP) + a Gaussian start q = N(mean, cov); exploration starts from draws of q, uses cov as its first mass
matrix and log q as the fixed baseline of its surrogate.

Registry: INITS[name](target, rng, **opts) -> dict(X0 (n, d), mean, cov, mode, calls, info).
  tr    noise-aware trust-region Newton + Laplace + box-aware EL2O (default; see init_tr)
  trp   the same on the nuisance profile (experimental; see init_trp)

FD Hessian with fast (cosmology: nuisance) parameters F and slow ones S:
  points x +- h_i e_i for every axis (2d), each returning log p and the exact fast partials G_F
    H[F, i] = (G_F(x + h_i e_i) - G_F(x - h_i e_i)) / 2h_i           (fast rows: from partials)
    H[i, i] = second difference of log p                    i in S
    H[i, j] = 4-point cross stencil of log p                i < j in S   (2 |S|(|S|-1) points)
  -> 1 + 2d + 2|S|(|S|-1) calls instead of 2 d^2 (d = 90, |S| = 9: 325 vs 16200).  No fast parameters -> the plain stencil.
"""
import os, time
import numpy as np
from . import optim as OPT

INITS = {}


def register(name):
    def reg(f):
        INITS[name] = f; return f
    return reg


def floor_corr(C, rel=1e-12):
    """eigenvalue floor in the correlation frame (unit-invariant)"""
    C = 0.5 * (C + C.T); D = np.sqrt(np.abs(np.diag(C))) + 1e-300; R = C / np.outer(D, D)
    w, V = np.linalg.eigh(R); return (V * np.maximum(w, rel * w.max())) @ V.T * np.outer(D, D)



# ====================================================================== noise-aware init (2026-11-06)
def _pool_size(target, pool):
    if pool != "auto":
        return int(pool)
    return max(1, int(os.environ.get("SLURM_NTASKS", "2")) - 1)


def _drive1(target, gen):
    out, _ = OPT.drive(target, {0: gen}, merge=False); return out[0]


def load_x0(x0, target):
    """user start point(s) -> (m, d) array.  x0: None | list (one point or a list of points) | path to .npy / .npz.  An .npz may hold
    'x_opt', 'x0', 'x' or 'mode'; with 'pnames' the values are matched to the target's parameter names (all must be present)."""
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
    X = np.atleast_2d(np.asarray(X, float))
    assert X.shape[1] == target.d, f"x0 has {X.shape[1]} columns, target d={target.d}"
    return X


@register("tr")
def init_tr(target, rng, n=64, dec_tol=0.5, pool="auto", runs="auto", x0=None, el2o="auto", n_mult=1.5, max_it=60, select="logp", stop="dec", fast_fit=False, line_scan=False, step_calib=True, halt_trailing=True, ckpt=None, say=print, **_):
    """2026-11-12 simplified for wall time on the MPI pool:
      starts   K = min(4, max(2, pool // Hessian batch)) runs (or `runs`): the user's x0 points first, then ref/prior draws.
      probe    ONE round at the best start (optim.probe_steps): noise eps and axis scales; then ONE round of full Hessians at candidate
               steps 0.25, 0.5, 1 frame-sd (optim.select_step): the smallest step whose Hessian agrees with the next larger one.
      Newton   K lockstep trust-region Newton runs (2 rounds per iteration: Hessians, trial ladders), no merging.
      select   best log p over all runs (a run's status only says why it stopped); a warning if none converged.
      Laplace  the last Hessian if taken at the chosen point (else one more), eigenvalues floored at the noise bound, axis sd capped
               at the box sd; then box-aware EL2O (el2o: auto = on); moments of q truncated to the box."""
    from .el2o import el2o as el2o_fit, draw_inbox
    c0, r0, w0, b0 = target.calls, target.rounds, target.waves, len(target.batches); d = target.d; S = target.slow_idx
    lo, hi = OPT.open_box(target.lo, target.hi)
    T = target.T
    if hasattr(T, "ref_loc") or not (np.isfinite(target.lo).all() and np.isfinite(target.hi).all()):
        D = T.prior_draws(20000, int(rng.integers(1 << 30))); smax = D.std(0)
        draw = lambda k: T.prior_draws(k, int(rng.integers(1 << 30)))
    else:
        smax = (target.hi - target.lo) / np.sqrt(12)
        draw = lambda k: target.lo + (target.hi - target.lo) * rng.uniform(size=(k, d))
    box_sd = np.where(np.isfinite(target.hi - target.lo), (target.hi - target.lo) / np.sqrt(12), np.inf)
    Pn = _pool_size(target, pool); target.pool = Pn; rsz = 1 + 2 * d + len(S) * (len(S) - 1)
    K = int(runs) if runs != "auto" else min(4, max(2, Pn // rsz))
    # starts: user points, then draws; redraw only non-finite DRAWS (one round per redraw)
    U = load_x0(x0, target); nu = len(U)
    if nu and fast_fit and len(target.fast_idx) and hasattr(T, "lp_nuisfit"):
        # 2026-12-06: fit the fast (nuisance) parameters of each given start at ITS cosmology before anything else: one CAMB call per
        #   start, exact partials at the cached spectra.  A start with unfitted nuisances is ~1500 nats down on the 90-D full-CMB
        #   target (cobaya reference centres at the LCDM cosmology) and the Newton run then spends its iterations, and its walls,
        #   on what one cheap call removes.
        F_ = target.fast_idx; sc_ = np.asarray(T.proposal, float)[F_] if hasattr(T, "proposal") else smax[F_]; t_ = time.time()
        res_ = T.lp_nuisfit(U, F_.tolist(), sc_.tolist(), (0.01 * sc_).tolist(), 1e-3, 400); target.calls += nu; target.rounds += 1; target.waves += 1
        for j_, r_ in enumerate(res_):
            if np.isfinite(r_[0]) and r_[0] > r_[3]:
                U[j_, F_] = r_[1]
            say(f"  INIT start {j_}: nuisance fit log p {r_[3]:.6g} -> {r_[0]:.6g} (gain {r_[0] - r_[3]:.4g}) in {r_[2]} cached evaluations, {r_[5]:.0f}s, converged {r_[4]}")
            target.fast_evals += int(r_[2])
    X = np.concatenate([U, draw(max(0, K - nu))])[:max(K, nu)]; f = target.logp(X); tries = 0
    if nu and not np.all(np.isfinite(f[:nu])):
        say(f"  INIT WARNING: {int(np.sum(~np.isfinite(f[:nu])))} of the {nu} given start points have log p = -inf")
    while not np.all(np.isfinite(f[nu:])) and tries < 50:
        bad = np.flatnonzero(~np.isfinite(f)); bad = bad[bad >= nu]; X[bad] = draw(len(bad)); f[bad] = target.logp(X[bad]); tries += 1
    ok = np.isfinite(f); X, f = X[ok], f[ok]
    if not len(X):
        raise RuntimeError("INIT: no finite start")
    kb = int(np.argmax(f)); xb = X[kb]; D0 = np.diag(smax)
    # one probe round: noise level (ECnoise) and axis scales along the prior/ref axes (axis sd ~ 1/sqrt(curv), <= 1 prior sd)
    eps, f4, curv, pi = _drive1(target, OPT.probe_steps(xb, D0, S, lo, hi))
    eps_f = max(float(eps[S].max(initial=0.0)), OPT.EPS * max(1.0, abs(f[kb])))
    conc = np.isfinite(curv) & (curv > 0)
    s_ax = np.where(conc, np.minimum(1.0, 1 / np.sqrt(np.where(conc, curv, 1.0))), 1.0)       # axis sd in prior-sd units
    M0 = np.diag(smax * s_ax)
    ctx = OPT.Ctx(target, smax, eps_f, dec_tol=dec_tol, max_it=max_it, say=say); ctx.stein = stop == "stein"; ctx.calib = bool(step_calib); ctx.halt = bool(halt_trailing)
    # one step-selection round: full Hessians at the best start for each candidate step; the smallest stable one (optim.select_step)
    hz, si = _drive1(target, OPT.select_step(ctx, xb, M0)); ctx.hz = hz
    say(f"INIT tr: pool {Pn}, Hessian batch {rsz} -> {len(X)} runs ({nu} given); noise eps median {np.median(eps[S]):.2g} max {eps_f:.2g} nats "
        f"({pi['noise_fail']} directions unmeasurable); FD step {hz:.3g} sd (Hessian disagreement "
        + ", ".join(f"{c:g} vs {2 * c:g}: {d_:.3g}" for c, d_ in zip(si["cands"], si["disagreement"])) + f"; tol {si['tol']:g})")
    res, _ = OPT.drive(target, {k: OPT.tr_run(ctx, k, X[k], f[k], M0) for k in range(len(X))}, ctx, merge=False)
    runs_ = [res[k] for k in sorted(res)]
    conv = [r for r in runs_ if r["status"] in ("dec", "noise", "gain")]
    if not conv:
        say("  INIT WARNING: no run converged (dec / noise / gain); using the best endpoint")
    best = max(runs_, key=lambda r: r["f"]); M = best["M"]; Az = best["Az"]; h = best["h"]
    if select == "mass":                # 2026-12-04: the Laplace-mass maximum over ALL iterates of all runs (Hessians already paid)
        C = [c for r in runs_ for c in r["cands"]]; cm = max(C, key=lambda c: c["mass"])
        say(f"  INIT select=mass: best mass at it {cm['it']} (log p {cm['f']:.6g}, mass {cm['mass']:.6g}); "
            f"log-p optimum log p {best['f']:.6g}, mass {max([c['mass'] for c in best['cands']] or [np.nan]):.6g}")
        best = dict(best, x=cm["x"], f=cm["f"]); M, Az, h = cm["M"], cm["Az"], cm["h"]
    if Az is None:                                                       # last Hessian was before the final step: one more round
        _, Az, h = _drive1(target, OPT.measure(ctx, best["x"], M, best["f"]))      # 2026-12-07: the run's own routine (calibrated steps + shrink loop)
        if Az is None:
            raise RuntimeError("INIT: Hessian at the chosen optimum is not finite")
    Mi = np.linalg.inv(M)
    for k, r in enumerate(runs_):
        dz = Mi @ (r["x"] - best["x"]); dist = float(np.sqrt(max(dz @ Az @ dz, 0.0)))
        say(f"  run {k}: {r['status']} after {r['iters']} iterations, log p {r['f']:.6g} (best - {best['f'] - r['f']:.3g}), "
            f"distance to best {dist:.2g} sd")
    lam = ctx.noise_bound(h, best["f"])
    cov, nun = OPT.laplace_cov(Az, M, lam, box_sd, S); mean = best["x"]
    st = [r for r in runs_ if r["status"] == "stein" and r["Az"] is not None]
    if stop == "stein" and st:
        # every run that reached the typical set contributes a share of the starts, each from its own |eig| Laplace (a crossing point
        # is not a mode, and one run can enter deep in a neck: the ensemble pulls it out); no EL2O (local; not defined for a mixture)
        parts = []
        for j, r in enumerate(st):
            Cj, _ = OPT.laplace_cov(r["Az"], r["M"], ctx.noise_bound(r["h"], r["f"]), box_sd, S)
            Xj, _ = draw_inbox(r["x"], np.linalg.cholesky(floor_corr(Cj)), -(-n // len(st)), target.lo, target.hi, rng)
            parts.append(Xj if len(Xj) else r["x"][None])
            say(f"  STEIN start {j}: x[0] {r['x'][0]:+.3g}, log p {r['f']:.6g}, {len(parts[-1])} draws")
        X0 = np.concatenate(parts)[:n]; X0 = X0[rng.permutation(len(X0))]
        mean, cov = X0.mean(0), floor_corr(np.cov(X0.T))
        info = dict(method="tr", stop="stein", runs=len(X), status=[r["status"] for r in runs_], n_stein=len(st), map_calls=target.calls - c0)
        info.update(calls=target.calls - c0, rounds=target.rounds - r0, waves=target.waves - w0)
        say(f"INIT tr (stein): {target.calls - c0} calls, {len(st)} of {len(runs_)} runs in the typical set")
        return dict(X0=X0, mean=mean, cov=cov, mode=max(st, key=lambda r: r["f"])["x"], calls=target.calls - c0, info=info)
    say(f"  Laplace at the best optimum: {nun} unresolved directions (noise bound {lam:.3g})")
    use = True if el2o == "auto" else bool(el2o)        # 2026-11-12: also for cosmology (fast params); CAMB job 61215114: 4 waves, moments 3x closer
    info = dict(method="tr", runs=len(X), status=[r["status"] for r in runs_], eps_max=eps_f, hz=hz, step_disagreement=si["disagreement"], iters=[r["iters"] for r in runs_],
                n_unres=nun, map_calls=target.calls - c0, map_rounds=target.rounds - r0, map_waves=target.waves - w0)
    if line_scan:                                       # 2026-12-06: finite-scale check of the Laplace along the slow principal axes
        mean, cov, ls_ = scan_lines(target.logp, mean, cov, S, lo, hi, say=say); info["line_scan"] = ls_
    if ckpt:                                             # the Newton result, before the Gaussian fit that can be long or fail
        import pickle
        with open(ckpt, "wb") as fh: pickle.dump(dict(mode=best["x"], f=best["f"], mean=mean, cov=cov, Az=Az, M=M, runs=[dict(x=r["x"], f=r["f"], status=r["status"]) for r in runs_]), fh)
        say(f"  Newton result saved to {ckpt}")
    if use:
        E = el2o_fit(target.logp, mean, np.linalg.cholesky(cov), lo, hi, np.random.default_rng(int(rng.integers(1 << 30))),
                     n_mult=n_mult, round_size=Pn, say=say)
        mean, cov = E["mu"], E["cov"]; info.update(el2o=E["status"], el2o_best_it=E["best_it"], elbo=E["elbo"], elbo_laplace=E["elbo_laplace"])
    # hand-off moments = those of the start distribution actually used (q truncated to the box), when truncation matters
    nm = max(20000, 2000 * d); Xm, lz = draw_inbox(mean, np.linalg.cholesky(cov), nm, target.lo, target.hi, np.random.default_rng(int(rng.integers(1 << 30))))
    X0, _ = draw_inbox(mean, np.linalg.cholesky(cov), n, target.lo, target.hi, rng)
    if lz < np.log(0.99) and len(Xm) > 10 * d:
        mean, cov = Xm.mean(0), np.cov(Xm.T); info["truncated_moments"] = float(np.exp(lz))
        say(f"  start moments of q truncated to the box (in-box fraction {np.exp(lz):.3f})")
    if len(X0) < n:
        X0 = np.clip(mean + rng.normal(size=(n, d)) @ np.linalg.cholesky(cov).T, lo, hi)
    info.update(calls=target.calls - c0, rounds=target.rounds - r0, waves=target.waves - w0)
    info["batch_wall"] = [[int(n), round(float(t), 3)] for n, t in target.batches[b0:]]          # measured (rows, seconds) per batch
    say(f"INIT tr: {target.calls - c0} calls in {target.rounds - r0} rounds ({target.waves - w0} waves of {Pn}), log p(MAP) {best['f']:.6g}")
    return dict(X0=X0, mean=mean, cov=cov, mode=best["x"], calls=target.calls - c0, info=info)


# ====================================================================== line scan of the Laplace (2026-12-06)
def scan_lines(logp, mean, cov, S, lo, hi, say=print, ts=(0.5, 1, 2, 3, 4, 6), rounds=2, drop=8.0):
    """Finite-scale check of a Laplace Gaussian along the principal axes of its SLOW marginal (all axes when S covers everything).
    A point Hessian measures curvature at one point; along a flat, non-Gaussian degeneracy (w0-wa: the LCDM-start init sat 2 posterior
    sd from the mean with a width 10x too narrow, finit_lcdm6) that says little about where the mass is.  Each round, ONE wave:
    log p at t = +-ts axis-sd along every axis, the other (fast) parameters following the Gaussian's conditional mean
    C_FS C_SS^-1 ds.  Per axis a least-squares parabola through the points within `drop` nats of the line maximum (a 1-D EL2O) gives
    the centre shift t* and the width factor s; then
        mean += sum_j t*_j sd_j u_j,      cov += sum_j (s_j^2 - 1) sd_j^2 u_j u_j^T,      u_j = (v_j, C_FS C_SS^-1 v_j),
    which rescales the slow marginal along its axes and keeps the regression of the fast parameters on the slow ones and their
    conditional covariance.  A new centre is kept only if its MEASURED log p is not lower (checked in the next wave).
    Limits: |t*| <= the scanned range and s in [1/4, max(ts)] -- nothing is claimed beyond what was evaluated.
    Returns (mean, cov, info)."""
    mean = np.asarray(mean, float).copy(); cov = np.asarray(cov, float).copy(); d = len(mean); S = np.asarray(S, int)
    F = np.setdiff1d(np.arange(d), S); ts = np.asarray(ts, float); T = np.concatenate([-ts[::-1], ts]); info = []
    f0 = float(logp(mean[None])[0]); calls = 1
    for rd in range(rounds):
        w, V = np.linalg.eigh(cov[np.ix_(S, S)]); sd = np.sqrt(np.maximum(w, 1e-300))
        U = np.zeros((len(S), d)); U[:, S] = V.T
        if len(F): U[:, F] = (cov[np.ix_(F, S)] @ np.linalg.solve(cov[np.ix_(S, S)], V)).T
        P = mean[None, None, :] + T[None, :, None] * (sd[:, None] * U)[:, None, :]            # (axes, len(T), d)
        Y = np.asarray(logp(P.reshape(-1, d)), float).reshape(len(S), len(T)) - f0; calls += P.shape[0] * P.shape[1]
        tstar, sfac = np.zeros(len(S)), np.ones(len(S))
        for j in range(len(S)):
            t = np.concatenate([[0.0], T]); y = np.concatenate([[0.0], Y[j]]); ok = np.isfinite(y); ok &= y >= np.max(y[ok]) - drop
            if ok.sum() < 4: continue
            q, b, _ = np.polyfit(t[ok], y[ok], 2); c = -2 * q
            if c <= 1 / ts.max() ** 2:                                   # flatter than the scanned range: as wide as was scanned
                sfac[j] = ts.max(); tstar[j] = float(t[ok][np.argmax(y[ok])])
            else:
                sfac[j] = float(np.clip(1 / np.sqrt(c), 0.25, ts.max())); tstar[j] = float(np.clip(b / c, -ts.max(), ts.max()))
        new = mean + (tstar * sd) @ U; new = np.clip(new, lo, hi); fn = float(logp(new[None])[0]); calls += 1
        moved = np.isfinite(fn) and fn >= f0
        for j in range(len(S)):
            cov += (sfac[j] ** 2 - 1) * sd[j] ** 2 * np.outer(U[j], U[j])
        cov = 0.5 * (cov + cov.T)
        o = np.argsort(-np.abs(np.log(sfac)))[:3]
        say(f"  LINE SCAN round {rd + 1}: centre shift max {np.abs(tstar).max():.2f} sd, log p {f0:.6g} -> {fn:.6g} ({'kept' if moved else 'centre NOT moved'}); "
            f"width factors {sfac.min():.2f}..{sfac.max():.2f} (largest changes on axes with sd factor " + ", ".join(f"{sfac[k]:.2f}" for k in o) + ")")
        info.append(dict(tstar=tstar.tolist(), sfac=sfac.tolist(), f0=f0, fn=fn, moved=bool(moved)))
        if moved: mean, f0 = new, fn
        if np.abs(tstar).max() < 0.25 and np.abs(np.log(sfac)).max() < 0.2: break
    return mean, cov, dict(rounds=info, calls=calls)


# ====================================================================== nuisance-profile init (2026-12-06)
@register("trp")
def init_trp(target, rng, n=64, x0=None, el2o="auto", runs="auto", say=print, inner_gtol=1e-3, inner_maxit=300, **kw):
    """init_tr on the nuisance PROFILE (zaps/profile.py): the trust-region Newton optimises the slow (CAMB) parameters only, each
    evaluation maximising the fast parameters on its worker at the cached spectra.  Then init_tr on the full target from the
    optimum (one run) for the d-dimensional Laplace / EL2O.  Targets without fast parameters or a profile path: plain init_tr."""
    from .profile import ProfiledTarget
    S, F = target.slow_idx, target.fast_idx
    if not len(F) or not len(S) or not hasattr(target.T, "lp_profile"):
        return init_tr(target, rng, n=n, x0=x0, el2o=el2o, runs=runs, say=say, **kw)
    c0, t0 = target.calls, time.time(); T = target.T; U = load_x0(x0, target)
    if not len(U):
        U = np.asarray(T.ref_loc, float)[None] if hasattr(T, "ref_loc") else (0.5 * (target.lo + target.hi))[None]
    sc = np.asarray(T.proposal, float) if hasattr(T, "proposal") else np.asarray(T.prior_draws(20000, 1)).std(0)
    P = ProfiledTarget(target, U[0][F], sc[F], sc[S], gtol=inner_gtol, maxit=inner_maxit, say=say)
    say(f"INIT trp: profile over {len(F)} fast parameters, outer dimension {len(S)}; {len(U)} given start(s)")
    r1 = init_tr(P, rng, n=4, x0=U[:, S], el2o=False, runs=len(U), say=say, **kw)
    xf = P.full(r1["mode"]); ne = sum(i[0] * i[1] for i in P.inner); nr = sum(i[0] for i in P.inner)
    say(f"INIT trp: profile optimum after {target.calls - c0} calls, {time.time() - t0:.0f}s ({ne / max(nr, 1):.0f} cached evaluations per "
        f"call, {sum(i[3] for i in P.inner)} inner solves not converged); status {r1['info'].get('status')}")
    r2 = init_tr(target, rng, n=n, x0=xf[None], el2o=el2o, runs=1, say=say, **kw)
    r2["calls"] = target.calls - c0; r2["info"].update(calls=r2["calls"], profile=dict(calls=r1["calls"], status=r1["info"].get("status"), inner=P.inner))
    return r2
