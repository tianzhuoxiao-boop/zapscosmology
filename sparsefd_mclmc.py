"""Proof of concept: sparse directional FD + accumulated surrogate for MCLMC warmup.

Target: d=30 rotated Gaussian, kappa=100.  Cold ensemble far from the typical
set.  Three gradient sources drive the *same* unadjusted MCLMC warmup
(isokinetic leapfrog, energy-variance step size, ensemble mass matrix):

  exact  : autodiff gradient, charged 1 true call per gradient (idealised)
  fullfd : central FD along all d preconditioned axes, 2d calls per gradient
  sparse : every `meas_every` steps each chain measures k central directional
           FDs (2k calls); all measurements ever taken are pooled and a scalar
           SiLU MLP is refit to them (Sobolev / directional-derivative loss);
           the dynamics run on the surrogate gradient between measurements.

No quadratic mean function on the surrogate -- on a Gaussian that would make it
exact by construction and the test would be uninformative.

Usage: python sparsefd_mclmc.py --method sparse --out runs_sfd/sparse.npz
"""
import argparse, warnings, time, os
if os.environ.get("GFL_MASTER_XLA") and os.environ.get("SLURM_PROCID", "0") == "0":   # 2026-10-31 opt-in: the master rank (rank 0:
    os.environ["XLA_FLAGS"] = os.environ["GFL_MASTER_XLA"]   # all fitting) gets its own XLA threading; workers keep the single-thread flags
# 2026-10-28 wall-time accounting (GFL_TIMING_DETAIL=1 only: extra block_until_ready calls so each part is charged to itself; off = unchanged)
_TIMING = os.environ.get("GFL_TIMING_DETAIL") == "1"; TM = {}
def _tm(k, t_):
    TM[k] = TM.get(k, 0.0) + time.time() - t_; return time.time()
from functools import partial
import numpy as np

def _rridge(C, c):
    """2026-11-04: scale-invariant ridge C + c diag(C) (replaces + c I: an absolute ridge is unit-dependent -- cs_hsc_y3 raw A_s
    var ~2e-19 + 1e-6 I made its mass-matrix sd ~2e6 posterior widths -> energy error 7e6/dim, eps 1e-15, frozen chains)."""
    import numpy as _np
    C = _np.asarray(C); dg = _np.abs(_np.diag(C)); dg = _np.where(dg > 0, dg, max(dg.max(), 1e-300))
    return C + c * _np.diag(dg)
import jax, jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", True)

p = argparse.ArgumentParser()
p.add_argument("--target", default="gauss", help="gauss | pocorosen | bench:<bench_targets name> (prior box start)")
p.add_argument("--method", choices=["exact", "fullfd", "sparse"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--d", type=int, default=None, help="default 30 gauss / 20 pocorosen")
p.add_argument("--kappa", type=float, default=100.0)
p.add_argument("--nchains", type=int, default=64)
p.add_argument("--nsteps", type=int, default=2000)
p.add_argument("--k", type=int, default=4)
p.add_argument("--nuis_fd", type=int, default=0, help="2026-10-30 (sec. 179): 1 = the k random FD directions live in the COSMOLOGY subspace "
               "(--cosmo_idx; same 2k expensive calls per chain), and every FD leg also returns the central-FD partials of the true log p "
               "along every NUISANCE axis at that leg (cached CAMB on its worker: no extra CAMB calls).  They enter the quadratic fit "
               "exactly through sufficient statistics (moments), so the regression system does not grow with them")
p.add_argument("--cosmo_idx", default="0-8", help="sec. 179: indices of the cosmology (CAMB-input) parameters, e.g. 0-8")
p.add_argument("--dirs", choices=["random", "guided", "hessian", "traj"], default="random",
               help="guided: direction 1 = current surrogate gradient (y-space), rest random")
p.add_argument("--window", type=int, default=0, help="fit only the newest W measured points (0 = all)")
p.add_argument("--lam_value", type=float, default=0.0,
               help="weight of the value loss on the FD evaluations themselves (0 = derivative-only)")
p.add_argument("--lam_dir", type=float, default=1.0, help="weight of the directional-derivative loss")
p.add_argument("--save_buffer", type=int, default=0,
               help="1: save the training buffer and held-out trajectory states (y,u) of the last 2 steps")
p.add_argument("--save_hist", type=int, default=0,
               help="1: also save every visited state (all chains, every step, float32) + calls per step")
p.add_argument("--loss", choices=["fd", "joint"], default="fd",
               help="joint: pipeline surrogate (quadratic mean + residual MLP) on paid values + FD rows")
p.add_argument("--stop_arrival", type=int, default=0, help="1: stop at first arrival (|med -logp - truth| < 1)")
p.add_argument("--min_band_states", type=int, default=0,
               help="after arrival keep exploring until this many in-box, in-band measured states exist")
p.add_argument("--stop_prequential", type=float, default=0.0,
               help="after arrival, stop once the surrogate's error on the NEXT paid FD rows (in-band states, "
                    "before refit; median ||pred-g||/||g|| over k dirs, mean of last 5 measurements) < this")
p.add_argument("--adapt", choices=["instant", "original", "laps"], default="laps",
               help="exploration eps/L tuning: instant (old per-step rule) | original (BlackJAX "
                    "mclmc_find_L_and_step_size: damped EEVPD estimator, outlier weights, NaN cap; staged L)")
p.add_argument("--laps_C", type=float, default=0.1, help="laps rule: EEVPD_wanted = C * equi^(3/8)")
p.add_argument("--laps_alpha", type=float, default=1.9, help="laps rule: L = alpha sqrt(trace cov)")
p.add_argument("--trust", type=float, default=1.5, help="original rule: trust_in_estimate")
p.add_argument("--neff", type=float, default=150, help="original rule: num_effective_samples (decay)")
p.add_argument("--l_factor", type=float, default=0.4, help="original rule: stage-3 L factor")
p.add_argument("--l_stationary", type=int, default=400,
               help="original rule: switch L to the ESS refinement once the stationary window >= this")
p.add_argument("--stop_rule", choices=["arrival", "d2d5", "preq", "cost", "doubling", "plateau"], default="arrival",
               help="d2d5: truth-free stop -- energy stationarity D2 < --d2_thr at 2 consecutive checks AND "
                    "held-out-chain FD cross-validation error D5 < --d5_thr (checked every --stop_check calls/chain)")
p.add_argument("--stop_check", type=int, default=100)
p.add_argument("--restart_doubling", type=float, default=0, help="2026-10-25 in-process RESTART at every doubling of calls/chain from this value (e.g. 200 -> 200, 400, 800, ...): cold surrogate refit + reset of the eps force-trust state (sec. 145/146: a separate-process restart unlatched the funnel step size; the cold refit alone did not)")
p.add_argument("--explore_band", choices=["max", "med"], default="max", help="in-band -log p limit inside exploration (trust check, D2/band states, D5): max = best paid value + chi2_d(.9999)/2 (an all-time RECORD: one funnel-neck excursion latched the trust rule at eps0 for the rest of the run, 2026-10-25); med = the hand-off rule (sec. 123): median -log p of the last quarter of paid values + chi2_d(.9999)/2")
p.add_argument("--stop_calls", type=float, default=0, help="CONTROL: >0 = ignore the stop rule (diagnostics/class choice still run) and stop at this many calls/chain")
p.add_argument("--spread_stop", type=int, default=0, help="1: the preq stop also needs the ENSEMBLE SPREAD to be stationary: mean log width "
               "change (logdet C_now - logdet C_prev)/(2d) between consecutive stop-check windows within 2 chain-bootstrap SE, two checks running "
               "(2026-10-24: Laplace-narrow inits on funnel/crosen stopped at D2 arrival while the ensemble was still widening)")
p.add_argument("--d2_thr", type=float, default=0.15)
p.add_argument("--d5_thr", type=float, default=0.15)
p.add_argument("--d5_plateau", type=float, default=0.0, help=">0: also stop when D5 has not improved by this fraction over the last two checks (sec. 120: a quadratic-only surrogate floors above d5_thr)")
p.add_argument("--d5_ens", type=int, default=1, help="D5 cold fit = mean of this many nets (sec. 115)")
p.add_argument("--d5_steps", type=int, default=20000)
p.add_argument("--probe_n", type=int, default=0, help=">0: EVALUATION-ONLY held-out FD probes -- this many (state, random "
               "direction) pairs drawn at off-measurement steps, never trained on; the CURRENT exploration surrogate is scored "
               "on them after every refit (no D5 refit).  Probe calls are counted separately (probe_calls), not in calls, "
               "and use their own RNG: the trajectory is identical to a run without probes")
p.add_argument("--truth_diag", type=int, default=1, help="0: skip the evaluation-only truth/exact-gradient diagnostics during exploration (snapshot scores, held-out sur_err): their wall time is not part of the sampler and real likelihoods have no gradient (2026-10-26 profile: ~1/3 of emulator exploration wall)")
p.add_argument("--preq_pair", type=int, default=0, help="1: EVALUATION-ONLY prequential paired score -- on each NEW paid "
               "batch (before the refit) score the last two surrogates, neither trained on it; their squared-error difference "
               "= the marginal value of the previous batch (+ refit).  Bootstrap over chains; exact-gradient reference")
p.add_argument("--adaptk", type=int, default=0, help="1: probe-controlled FD acquisition -- every chain pays only the first "
               "k_t of the k directions, k_t in --k_levels, set from the smoothed held-out probe error (needs --probe_n)")
p.add_argument("--k_levels", default="4,2,1,0")
p.add_argument("--k0_free", type=int, default=0, help="adaptk: 1 = at k=0 pay NO per-measurement value calls and FREEZE the surrogate "
               "(no new rows -> no refit); D2 is computed on the frozen surrogate's energies at the last 50 measurements' states "
               "(free); at the stop one value call per chain checks the surrogate level at the final states against the paid "
               "in-band rows (|median shift| / IQR < d2_thr), else k -> 1 and exploration continues")
p.add_argument("--k_init", type=int, default=-1, help="FD directions paid from the first (pre-exploration) measurement on "
               "(-1 = k); 0 = the first surrogate is fit on the --pretrain_npz rows only")
p.add_argument("--quad_npz", default="", help="npz with mean, cov (e.g. EL2O): surrogate = log N(x; mean, cov) + the "
               "unchanged joint model fit to the RESIDUAL (values and FD targets minus the Gaussian's); trim still on log p")
p.add_argument("--kctl", choices=["probe", "econ"], default="probe", help="adaptk controller: probe = smoothed absolute "
               "probe error vs --k_thr | econ = prequential VALUE-residual cost-benefit (needs --preq_pair): an FD call is worth it "
               "if it saves >= 1 production call, with the MH acceptance factor 2 Phi(-sigma_delta/sqrt 2) of the value residual")
p.add_argument("--econ_budget", type=float, default=146176, help="econ: planned production MH true calls B (pipeline: 571 tx x 256)")
p.add_argument("--econ_win", type=int, default=4, help="econ: paired batches (at the current k) pooled per decision")
p.add_argument("--k_sched", default="", help="2026-10-27 matched-budget k test: 'calls:k,calls:k' -> paid directions k_t switch to k at "
               "that many calls/chain (needs --k = max k as the buffer and --k_init for the start)")
p.add_argument("--k_after", type=int, default=-1, help=">=0: switch to this k_t at the first exploration measurement")
p.add_argument("--k_thr", type=float, default=0.15, help="adaptk: down when the smoothed probe UPPER CI < thr, up when the "
               "smoothed probe score > thr or the latest lower CI > thr (hysteresis band between the two)")
p.add_argument("--k_smooth", type=int, default=3, help="adaptk: geometric mean over the last this many probe evaluations")
p.add_argument("--k_arrival_guard", type=int, default=0, help="adaptk: 1 = never step k DOWN before the latest D2 "
               "stop check is finite (a stationary window exists = the ensemble has arrived); steps up are unaffected")
p.add_argument("--k_dwell_down", type=int, default=4, help="adaptk: probe evaluations since the last change before a step down")
p.add_argument("--k_dwell_up", type=int, default=2, help="adaptk: ... before a step up")
p.add_argument("--stop_check_steps", type=int, default=0, help=">0: D2/D5 stop checks every this many steps (instead of every "
               "--stop_check calls/chain, which never fires while k_t = 0)")
p.add_argument("--rolling_stop", type=int, default=0, help="2026-11-02: rolling stop evaluated EVERY measurement (no calls, no fit): "
               "D2 < --d2_thr at each of the last --rolling_W measurements AND preq plateau (last-W mean not below the previous-W mean "
               "by > 2 SE) AND last-W preq mean < --rolling_preq_max AND not stalled. 0 off, 1 active (stops), 2 shadow (logs only)")
p.add_argument("--rolling_W", type=int, default=25, help="rolling_stop window in measurements")
p.add_argument("--equiv_stop", type=int, default=0, help="2026-11-13: EQUIVALENCE stop, checked at the diag cadence (no calls, no fit): over the "
               "last doubling of the measurements (A = (t/2, t], H = (t/4, t/2]) D2 < --d2_thr AND the 95%% upper bounds (chain bootstrap) of the "
               "mean drift per principal axis of A (sd_A units) < --equiv_dmu AND of |log width change| < --equiv_dlw; t >= 4 ceil(P/(N k)). "
               "0 off, 1 active, 2 shadow (logs only).  Replay (runs_rollstop/replay_scalefree.py): mnu-family CAMB runs stop at 32-34 of 101 "
               "measurements, at the population quality of the cut-30 hand-off whose production matched the cobaya chain (job 61217135)")
p.add_argument("--equiv_dmu", type=float, default=0.2, help="equiv_stop margin: mean drift over the last doubling, sd units (cut-30 evidence)")
p.add_argument("--equiv_dlw", type=float, default=0.1, help="equiv_stop margin: |log width change| over the last doubling (cut-30 evidence)")
p.add_argument("--rolling_preq_max", type=float, default=float("inf"), help="rolling_stop: optional cap on the last-W mean preq (2026-11-12: default off -- an absolute cap is target-dependent: LiFT mnu sat at preq ~0.35 with a correct posterior; replaced by --rolling_width)")
p.add_argument("--rolling_width", type=int, default=1, help="rolling_stop: 1 = also require NO significant width growth over the last doubling (doubling_diag g < 2 SE; the plateau rule's expansion guard) -- blocks a stop while the population is still widening")
p.add_argument("--probe_refresh_meas", type=int, default=10, help="redraw the probe set every this many measurements ...")
p.add_argument("--probe_shift", type=float, default=0.5, help="... or once the ensemble mean moved this far (current "
               "mass-whitened units) from where the probe set was drawn")
p.add_argument("--hybrid_force", type=int, default=1,
               help="1: at measurement steps replace the surrogate force inside the measured k-dim subspace by "
                    "the paid FD derivatives (no extra calls); the complement stays the surrogate")
p.add_argument("--meas_every", type=int, default=5, help="free surrogate steps per paid measurement; 0 = auto (2026-10-31): after each measurement the next "
               "interval is ceil(meas_c * L / eps) steps clipped to [meas_min, meas_max], i.e. ~one momentum decoherence length, so consecutive "
               "paid states decorrelate (fixed 5 left full_fix1 at lag-1 corr .78, L/eps ~20); the first interval is 5")
p.add_argument("--meas_c", type=float, default=1.0)
p.add_argument("--meas_min", type=int, default=2)
p.add_argument("--meas_max", type=int, default=25)
p.add_argument("--diag_bias", type=int, default=0,
               help="1: log noise-corrected LAPS equipartition bias (surrogate AND true gradient) and the EEVPD of "
                    "one exact-force vs one surrogate test step from the current state (evaluation only, never charged)")
p.add_argument("--placement", choices=["chain", "jitter", "ahead", "forecast", "forecast_maxmin"], default="chain",
               help="where the N measured locations go (mass-whitened y): chain = at the chain positions; jitter = "
                    "chain + isotropic noise of radius D = eps*place_h; ahead = chain + tau D u + lateral noise; "
                    "forecast = a random point along each chain's free surrogate-dynamics forecast of place_h steps; "
                    "forecast_maxmin = greedy maximin over place_cand forecast candidates per chain vs recent FD rows")
p.add_argument("--place_h", type=int, default=0, help="transport horizon in steps (0 = meas_every)")
p.add_argument("--place_cand", type=int, default=8, help="forecast_maxmin: candidates per chain")
p.add_argument("--replay_mix", type=int, default=0, help="1: coverage-preserving replay buffer for the live joint refits "
               "(same sizes CAPR/CAPR, same batch/steps): values 40%% newest paid / 40%% uniform older in-band paid / >=20%% uniform "
               "init (EL2O) rows (they also fill any capacity the paid rows cannot, so early refits = the old window); FD 50%% newest / 50%% uniform older in-band; resampled every refit; measurement 0 unchanged")
p.add_argument("--errgeom", type=int, default=0, help="1: EVALUATION-ONLY -- at every measurement, the fresh surrogate's force "
               "error e = grad_sur - grad_true at the chain positions, in the fixed TRUE-posterior-whitened frame (cov of the truth draws), "
               "saved per measurement as err_E / err_G (N, d) float32 + err_calls; no calls charged")
p.add_argument("--snap_lags", type=int, default=6, help="score surrogate snapshots 1..this measurements later")
p.add_argument("--fit_steps", type=int, default=200)
p.add_argument("--cold_steps", type=int, default=1000, help="joint loss: Adam steps of the FIRST (cold) fit; sec. 115 says ~1e4+")
p.add_argument("--eps_up", type=float, default=3.0, help="laps rule: max eps growth factor per step (P1 test; 3 = BlackJAX)")
p.add_argument("--eps_cap", type=float, default=1e3, help="laps rule: hard eps ceiling (P1 test)")
p.add_argument("--eev_curv", type=int, default=0, help="2026-10-26: scale the laps EEVPD by max(1, beta)^3, beta = true/surrogate curvature along paid displacement segments (needs --dirs traj)")
p.add_argument("--cold_probe", type=int, default=0, help="ORACLE diagnostic: every n measurements, cold-fit on the live rows (not used) and log live vs cold force at the chains")
p.add_argument("--trust_budget_scale", type=float, default=1.0, help="DIAGNOSTIC only: multiply the energy-trust budget (keeps the trust ceiling fixed when laps_C/meas_every are varied)")
p.add_argument("--eev_true", type=int, default=0, help="2026-10-26: scale the laps EEVPD by Var(true)/Var(surrogate) interval energy error (needs --eps_trust 4)")
p.add_argument("--eps_chain", type=int, default=0, help="2026-10-26: per-chain laps step size from each chain's own energy error (log: median)")
p.add_argument("--laps_eev", choices=["var", "max"], default="var", help="laps rule energy-error statistic over chains: var (BlackJAX) or max (worst chain)")
p.add_argument("--eps_replay", default="", help="2026-10-26 ORACLE diagnostic: npz of a sparse run; use its per-step eps trajectory (isolates force from step size)")
p.add_argument("--warm_reparam", type=int, default=0, help="2026-10-26: re-express the warm-started MLP exactly in the new input frame at each refit")
p.add_argument("--explore_da", type=int, default=0, help="2026-10-26 delayed acceptance (Christen-Fox 2nd stage) on consecutive PAID chain "
               "states: accept the surrogate move x_prev -> x with prob min(1, exp(dTrue - dSur)/T), pre-refit surrogate; reject = reset to x_prev, "
               "flip u. Zero extra calls (the FD values at chain states are already paid). Stops surrogate-driven drift into spurious mass")
p.add_argument("--eps_trust", type=int, default=0, help="1: force-trust eps ceiling from the prequential FD error r of each "
               "measurement (truth-free): r > trust_hi or no in-band check -> ceiling eps/2; r > trust_lo -> hold; else free.  "
               "2: same, but shrink only on DEGRADATION (r > max(trust_hi, trust_rise x best r so far)) or no in-band "
               "check, never below the initial eps (v1 froze d=100 at eps 0: a bad-but-stable force must still move)")
p.add_argument("--trust_rise", type=float, default=1.3)
p.add_argument("--diag_jit", type=int, default=1, help="2026-10-28 execution only: jit the eager surrogate value/gradient calls of the "
               "per-measurement diagnostics (prequential rows, energy trust, class score); the integrator is untouched")
p.add_argument("--mlp_async", type=int, default=1, help="2026-10-28 execution only: while the quadratic is the surrogate class (--class_select preq "
               "with net_off), the MLP residual -- used only by the NEXT measurement's prequential class score and as the next warm start -- "
               "trains on a background thread, overlapping the integration steps and the next pool wave (same rows, same key, same result)")
p.add_argument("--warm_steps", type=int, default=200, help="joint loss: Adam steps of each warm refit")
p.add_argument("--net_depth", type=int, default=3, help="joint loss: MLP depth (sec. 115: 2 on Gaussian-like targets)")
p.add_argument("--d5_depth", type=int, default=3, help="D5 cold-fit MLP depth (hand-off spec: 3)")
p.add_argument("--d5_anchor", type=int, default=0, help="1 (needs --quad_npz): D5 fits the residual vs EL2O q (log p - log q, FG - v.grad log q), q added back -- the q-anchored quadratic of sec. 117 in the hand-off spec")
p.add_argument("--auto_class", type=int, default=0, help="1: every D5 check fits the quadratic-only AND the MLP class; the sampler and the hand-off use the quadratic unless the MLP D5 is lower by --auto_margin (sec. 121)")
p.add_argument("--auto_margin", type=float, default=0.1)
p.add_argument("--surrogate", default="quad_mlp", help="exploration surrogate (registry in surrogates.py); quad_mlp = the built-in joint fit")
p.add_argument("--net_off", type=int, default=0, help="joint loss: 1 = no MLP residual, the surrogate is (q +) the quadratic mean only (use with --quad_fd; sec. 120)")
p.add_argument("--quad_fd", type=float, default=0.0, help="joint loss: >0 fits the quadratic mean on value rows AND the paid FD rows (weight of the pooled FD block; sec. 119); 0 = values only (old)")
p.add_argument("--row_select", choices=["newest", "uniform"], default="newest", help="joint loss, warm refits: CAPR-row training window = newest rows (old) | uniform over ALL paid rows + the newest 10%% (sec. 115: never drop old rows)")
p.add_argument("--cold_every", type=int, default=0, help="joint loss: every this many measurements refit from a FRESH net with --cold_steps (sec. 115: the warm live fit lags a cold fit on the same rows 2-3x); 0 = never")
p.add_argument("--trust_lo", type=float, default=0.6)
p.add_argument("--trust_hi", type=float, default=0.8)
p.add_argument("--mm_window", type=int, default=-1,
               help="mass matrix window: W>0 last W steps, 0 recent half, -1 longest stationary")
p.add_argument("--mm_tol", type=float, default=0.3, help="split-half mean shift (in sd) for -1")
p.add_argument("--adapt_every", type=int, default=50)
p.add_argument("--diag_every", type=int, default=20)
p.add_argument("--init_r", type=float, default=10.0, help="init whitened radius / sqrt(d)")
p.add_argument("--x0_npz", default="", help="npz with X0 (nchains, d): replaces the default cold start (its true calls "
                                             "are charged by whoever made it, not here)")
p.add_argument("--x0_disperse", type=float, default=1.0, help="scale the --x0_npz draws about their mean (over-dispersed start)")
p.add_argument("--m0_npz", default="", help="npz with cov (and mean): initial mass matrix M = cov and centre m = mean "
               "(e.g. the EL2O / Laplace fit; no extra true calls).  Replaced at the first mass-matrix update as usual")
p.add_argument("--pretrain_npz", default="", help="npz with init_X, init_Y: already-paid (x, log p) pairs (e.g. EL2O's) kept as "
               "extra VALUE rows in every exploration surrogate fit (the first one before step 1) and saved for the hand-off")
p.add_argument("--h", type=float, default=1e-2, help="FD step in preconditioned units")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ckpt_every", type=float, default=0.0, help="2026-10-29 (sec. 160): exploration checkpoint every this many wall "
               "seconds (at an iteration end; 0 = off).  The whole module state (chains, RNG keys/generators, surrogate, data, adaptation, "
               "stop-rule records) is pickled to <out>_ckpt.pkl; --resume 1 continues the identical trajectory")
p.add_argument("--ckpt_deadline", type=float, default=0.0, help="absolute epoch: checkpoint and exit (code 3) before an iteration "
               "would cross it (2 x the last iteration's wall as margin)")
p.add_argument("--resume", type=int, default=0, help="1: continue from <out>_ckpt.pkl if it exists")
p.add_argument("--quad_solver", choices=["direct", "cg"], default="direct", help="sec. 129: quadratic-mean fit. direct = form "
               "the p x p normal equations from all CAPR rows each refit (O(n p^2), p ~ d^2/2: 16 s/refit at d100); cg = the SAME "
               "weighted least squares solved matrix-free by Jacobi-preconditioned CG warm-started at the previous beta (O(n d^2) per iteration)")
p.add_argument("--cg_iters", type=int, default=60)
p.add_argument("--floor_warm", type=int, default=0, help="2026-10-31: 1 = the plateau rule's numerical-floor PCG starts from the previous "
               "measurement's solution with --cg_iters iterations instead of 4x from zero (GFL_FLOOR_CHECK=1 logs warm vs cold)")
p.add_argument("--class_select", choices=["none", "preq"], default="none", help="sec. 132: retraining-free surrogate class "
               "choice.  The MLP residual is ALWAYS trained (warm); the sampler uses the selected class (start: quadratic).  At each "
               "stop check the window's prequential rows give paired losses quad-only vs quad+MLP; chain-bootstrap 95%% CI of "
               "loss_mlp/loss_quad: switch to the MLP iff the CI lies below 1, back to quad iff above 1.")
p.add_argument("--ess_target", type=float, default=1000, help="sec. 132 --stop_rule cost: production ESS the hand-off must deliver")
p.add_argument("--preq_W", type=int, default=20, help="sec. 132: prequential window (measurements) for --stop_rule preq / --class_select")
p.add_argument("--fit_f32", type=int, default=0, help="sec. 131: train the MLP residual in float32 (net + rows cast inside "
               "the warm refit only; the sampler stays float64).  fitbench: 1.4-1.6 s -> 0.6-0.75 s per 200-step refit")
p.add_argument("--explore_T", type=float, default=1.0, help="sec. 124: the sparse sampler's dynamics follow log p_sur / T "
               "(over-dispersed exploration so the paid rows cover the tails/funnel mouth; production MH at T=1 corrects). "
               "Fitting, FD rows, reporting and stop checks are unchanged.")
p.add_argument("--anneal_guard", type=int, default=0, help="2026-11-03 coverage guard (--stop_rule plateau): when the preq error has "
               "PLATEAUED and D2 is stationary but SIGNIFICANT width growth blocks the stop at 2 consecutive checks (the funnel20 "
               "signature: training data do not cover the posterior), anneal once: HEAT by CESS-1/2 steps (1/T' = 1/T - sqrt(ln2/Var log p), "
               "Var from the paid values of the last 25 measurements) until a rung is D2-stationary (2 rung-local checks) AND not "
               "significantly expanding (= T0), then COOL by CESS-1/2 steps (each rung equilibrated the same way) to T=1, then the "
               "ordinary plateau stop on post-anneal data.  FD acquisition and refits continue throughout; eps trust and the mass-matrix "
               "window restart at every rung.  No resampling (rungs are equilibrated instead; chain identity kept for the bootstraps).")
p.add_argument("--anneal_T0", choices=["stationary", "band", "energy", "veff", "mix", "width"], default="stationary", help="--anneal_guard initial temperature: "
               "stationary = heat until a rung is stationary and not expanding; band = T0 = 1 + chi2_d(.9999)/median(chi2_d), the T at which "
               "the hand-off band edge (--explore_band med: median -log p + chi2_d(.9999)/2) is the TYPICAL (median) energy under the Gaussian "
               "scaling -log p - min ~ T chi2_d/2, so the band edge production relies on gets training rows; reached by CESS-1/2 heating "
               "rungs (each D2-equilibrated), never in one jump; energy = the same principle MEASURED (no Gaussian scaling): heat (smc steps) until "
               "the median PAID -log p of the ensemble reaches the band limit recorded at the trigger (band T0 kept only as an upper bound); "
               "the hot hold then needs rung D2 stationary AND no significant rung width growth (equilibrium in energy and width); veff = the band "
               "principle with the Gaussian form but an EFFECTIVE dimension from the T=1 equilibrium, d_eff = 2 Var(log p) of the paid values of "
               "the last 25 measurements at the trigger: (width = heat by smc steps until exploring is easy: every 50 measurements at the current "
               "T the width growth since the step (expansion_diag, chain bootstrap) is tested: not significant -> T0 (cool); significant but "
               "smaller than at the previous check -> still settling, wait; significant and not shrinking -> stuck, heat one step) (mix = heat by smc steps until EXPLORATION IS EASY: after each step, the across-chain Spearman "
               "correlation of the chains' mean paid -log p over two consecutive 25-measurement windows (the D2 windows) is below 2/sqrt(N), "
               "i.e. chains no longer remember their energy level; that T is T0, then smc cooling; free: paid values only)  T0 = 1 + chi2_d(.9999) / (2 Var log p) (= the band T0 on a Gaussian; no lagging "
               "hot-energy measurement), reached by smc steps, hold as for energy; with "
               "--anneal_sched smc the mass matrix is the importance-weighted ensemble covariance at every step (no stale hot window)")
p.add_argument("--anneal_sched", choices=["equil", "smc", "smcstat"], default="equil", help="--anneal_guard ladder: equil = every rung "
               "D2-equilibrated (lognormal CESS step); smc = SMC steps: dbeta solved EXACTLY from ESS/N = 1/2 of the incremental weights "
               "p^dbeta on the last paid per-chain log p (bisection), systematic resampling, then a mutation of PW measurements (the plateau "
               "window: what the paid rows of one window determine of the quadratic) before the next step; only the hot hold at T0 waits for "
               "rung-D2 stationarity (needs --anneal_T0 band); smcstat = plain ESS-adaptive SMC: T0 fixed by --anneal_T0 (veff/band) at the "
               "trigger, ESS-1/2 steps (exact bisection, systematic resampling, weighted-ensemble metric) up to T0 and back to T=1; at EVERY "
               "temperature (incl. T0) the chains move until the mean paid log p stops changing: mean over the last 25 measurements vs the "
               "previous 25 differs by < 2 SE (SE from per-chain window means); no other holds or tests")
p.add_argument("--anneal_hold_band", type=int, default=0, help="1 (energy/veff T0): the hot hold ALSO ends once the median paid -log p "
               "of the current measurement reaches the band limit recorded at the trigger -- the hold's purpose (band edge typical) is met; "
               "bounds the excursion to the band production needs (a tempered funnel otherwise drifts its v mean by ~(d-1) sigma_v^2 (T-1)/2 "
               "into the mouth and the hold never equilibrates)")
p.add_argument("--reflect", type=int, default=0, help="1: hard prior bounds handled explicitly -- specular reflection of the "
               "dynamics at finite lo/hi, FD measurement states nudged >= h inside (no infeasible point is ever evaluated)")
args = p.parse_args()

if args.target.startswith("bench:"):
    import bench_targets as _BT
    _TB = _BT.build(args.target, verbose=False); args.d = _TB.d
_POOLED = args.target.startswith("bench:") and getattr(_TB, "pooled", False)   # 2026-10-28: host-evaluated target (CAMB pool)
if args.d is None:
    args.d = 30 if args.target == "gauss" else 20
d, N = args.d, args.nchains
key = jax.random.PRNGKey(args.seed)

# ---------------- target ----------------
BOX = 10.0 if args.target == "pocorosen" else np.inf   # prior box (in-band rule)
if args.target.startswith("bench:"):
    # generic benchmark target: untruncated log L for the dynamics, symmetric prior box for the start and the
    # in-band rule; truth draws for evaluation-only diagnostics
    _sym = np.allclose(_TB.lo, -_TB.hi) and np.allclose(_TB.hi, _TB.hi[0])
    assert _sym or args.reflect, "asymmetric prior bounds need --reflect 1"
    BOX = float(_TB.hi[0]) if _sym else np.inf
    if _POOLED:                                   # 2026-10-28: every true call is ONE host batch (MPI pool on CAMB); no analytic gradient
        def logp(x):
            x = jnp.asarray(x)
            return jax.pure_callback(_TB.lp_np, jax.ShapeDtypeStruct(x.shape[:-1], x.dtype), x)
    else:
        logp = jax.jit(jnp.vectorize(_TB.logdensity_jax, signature="(n)->()"))   # 2026-10-26: jit (eager op-by-op dispatch cost ~1 s per batch on the emulator)
    if np.isfinite(BOX):
        X0 = jax.random.uniform(jax.random.PRNGKey(args.seed + 99), (N, d), minval=-BOX, maxval=BOX)
    else:                                         # proper non-box prior: start from prior draws
        X0 = jnp.asarray(_TB.prior_draws(N, args.seed + 99))
    if hasattr(_TB, "exact_draws"):
        XTRUE = _TB.exact_draws(20000, 7)
    else:                                         # evaluation-only diagnostics: offline NUTS reference if present
        import os as _os
        _rf = f"runs_bench/ref_{args.target.split(':')[1]}.npz"
        XTRUE = np.load(_rf)["X"][::7][:20000] if _os.path.exists(_rf) else np.asarray(_TB.prior_draws(20000, 7))
elif args.target == "gauss":
    evals = jnp.geomspace(1.0, args.kappa, d)
    Q, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(1234), (d, d)))
    PREC = Q @ jnp.diag(1 / evals) @ Q.T
    SIG_H = Q @ jnp.diag(jnp.sqrt(evals)) @ Q.T

    def logp(x):                 # x: (..., d)
        return -0.5 * jnp.einsum("...i,ij,...j->...", x, PREC, x)

    # cold init: whitened radius init_r*sqrt(d), isotropic wrong-shaped spread
    k0, k1 = jax.random.split(jax.random.PRNGKey(args.seed + 99))
    w = jax.random.normal(k0, (d,)); w = w / jnp.linalg.norm(w)
    X0 = SIG_H @ (w * args.init_r * np.sqrt(d)) + jax.random.normal(k1, (N, d))
    XTRUE = np.asarray(jax.random.normal(jax.random.PRNGKey(7), (20000, d)) @ SIG_H)
else:
    # pocoMC benchmark (Karamanis+22 eq.18): d/2 bananas, coefficient 10.  The dynamics use
    # the untruncated log L; the U(-10,10) box holds 98.9% of it (1.1% of draws have a
    # coordinate outside), so truth here is the untruncated product of exact bananas.
    def logp(x):
        a_, b_ = x[..., ::2], x[..., 1::2]
        return -jnp.sum(10.0 * (a_ * a_ - b_) ** 2 + (a_ - 1.0) ** 2, -1)

    def true_draws(n, seed):
        r = np.random.default_rng(seed)
        a_ = r.normal(1.0, np.sqrt(0.5), (n, d // 2))
        X = np.empty((n, d)); X[:, ::2] = a_
        X[:, 1::2] = a_ * a_ + r.normal(0.0, np.sqrt(1 / 20), (n, d // 2))
        return X
    # same cold start as pocoMC: draws from the U(-10,10) prior
    X0 = jax.random.uniform(jax.random.PRNGKey(args.seed + 99), (N, d), minval=-10.0, maxval=10.0)
    XTRUE = true_draws(20000, 7)

LO, HI = (np.asarray(_TB.lo, float), np.asarray(_TB.hi, float)) if args.target.startswith("bench:") else (np.full(d, -BOX), np.full(d, BOX))
inbox = lambda X: np.all((X >= LO) & (X <= HI), 1)          # prior box (in-band rule), general lo/hi
BOUNDS = [(i, LO[i], 1.0) for i in range(d) if np.isfinite(LO[i])] + [(i, HI[i], -1.0) for i in range(d) if np.isfinite(HI[i])]
if args.x0_npz:
    _z0f = np.load(args.x0_npz); X0 = np.asarray(_z0f["X0"], float)
    if len(X0) < N and "mean" in _z0f.files and "cov" in _z0f.files:   # 2026-10-30: more chains than init draws -> the rest from the init's
        _rg = np.random.default_rng(args.seed + 77); _L = np.linalg.cholesky(_rridge(0.5 * (_z0f["cov"] + _z0f["cov"].T), 1e-12)); _ex = []
        while len(_ex) < N - len(X0):                                    # own Laplace Gaussian, inside the prior box
            _x = _z0f["mean"] + _L @ _rg.standard_normal(d)
            if np.all((_x > _TB.lo) & (_x < _TB.hi)): _ex.append(_x)
        X0 = np.vstack([X0, np.array(_ex)])
    X0 = jnp.asarray(X0[:N]); assert X0.shape == (N, d), X0.shape
    if args.x0_disperse != 1.0:                   # over-dispersed start (Gelman-Rubin practice): scale the init draws about their mean
        _X0 = np.asarray(X0); _m0 = _X0.mean(0); _X0 = _m0 + args.x0_disperse * (_X0 - _m0)
        _fl = np.isfinite(LO) & np.isfinite(HI); _X0 = np.where(_fl, np.clip(_X0, LO + 1e-6 * (HI - LO), HI - 1e-6 * (HI - LO)), _X0)
        X0 = jnp.asarray(_X0); print(f"X0 over-dispersed x{args.x0_disperse} about the init mean", flush=True)
grad_logp = jax.jit(jax.vmap(jax.grad(lambda x: logp(x))))
ERRG = dict(E=[], G=[], calls=[], k=[])
LT = jnp.asarray(np.linalg.cholesky(np.cov(np.asarray(XTRUE).T)))   # errgeom frame: grad_z = L^T grad_x, x = mu + L z
SIG = jnp.asarray(np.cov(XTRUE.T)) if args.target != "gauss" else SIG_H @ SIG_H
ev_, U_ = jnp.linalg.eigh(SIG)
SIG_H = U_ @ jnp.diag(jnp.sqrt(ev_)) @ U_.T
SIG_IH = U_ @ jnp.diag(1 / jnp.sqrt(ev_)) @ U_.T
if _POOLED:                                         # evaluation-only reference levels: stored with the reference draws (no true calls)
    _rf_ = f"runs_bench/ref_{args.target.split(':')[1]}.npz"; _rz = np.load(_rf_) if os.path.exists(_rf_) else {}   # none: NaN (logs only)
    NLP_TRUE = np.asarray(_rz["nlp"][::7][:20000]) if "nlp" in getattr(_rz, "files", ()) else np.full(len(XTRUE), np.nan)
else:
    NLP_TRUE = -np.asarray(logp(jnp.asarray(XTRUE)))   # typical-set reference for -log p
XHELD = jnp.asarray(XTRUE[:512])                    # held-out points for surrogate accuracy

# ---------------- surrogate MLP ----------------
H = 128
def mlp_init(key):
    ks = jax.random.split(key, 4)
    sizes = [(d, H), (H, H), (H, H), (H, 1)]
    return [(jax.random.normal(k, s) / np.sqrt(s[0]), jnp.zeros(s[1])) for k, s in zip(ks, sizes)]

def mlp_f(params, norm, x):       # scalar surrogate log density
    m, Linv = norm
    z = Linv @ (x - m)
    for W, b in params[:-1]:
        z = jax.nn.silu(z @ W + b)
    W, b = params[-1]
    return (z @ W + b)[0]

if args.loss == "joint":
    import models
    _iu = jnp.triu_indices(d)
    def mlp_f(P, norm, x):
        m_, Li_ = norm
        s_ = (Li_ @ (x - m_) - P["mu"]) / P["sig"]
        q_ = jnp.dot(jnp.concatenate([jnp.ones((1,)), s_, jnp.outer(s_, s_)[_iu]]), P["beta"])
        return P["ys"] * (models._mlp_apply(P["net"], s_, models._ACT["silu"]) + q_) + logq(x)
    if args.quad_npz:                             # fixed Gaussian mean (EL2O's fitted quadratic) under the joint model
        _zq = np.load(args.quad_npz); QMU = np.asarray(_zq["mean"]); QP = np.linalg.inv(np.asarray(_zq["cov"]))
        QMUj, QPj = jnp.asarray(QMU), jnp.asarray(QP)
        logq = lambda x: -0.5 * (x - QMUj) @ QPj @ (x - QMUj)
        logq_np = lambda X: -0.5 * np.einsum("ni,ij,nj->n", X - QMU, QP, X - QMU)
        dlogq_np = lambda X, V: -np.einsum("ni,ij,nj->n", X - QMU, QP, V)          # v . grad log q
    else:
        logq = lambda x: 0.0
        logq_np = lambda X: np.zeros(len(X)); dlogq_np = lambda X, V: np.zeros(len(X))

f_grad = jax.vmap(jax.grad(mlp_f, argnums=2), in_axes=(None, None, 0))
DBETA = [None]
if args.loss == "joint":
    def floor_f(P, norm, x):                     # 2026-10-27: ridge-bias part of the fitted quadratic (numerical floor, --stop_rule plateau)
        m_, Li_ = norm; s_ = (Li_ @ (x - m_) - P["mu"]) / P["sig"]
        return P["ys"] * jnp.dot(jnp.concatenate([jnp.ones((1,)), s_, jnp.outer(s_, s_)[_iu]]), P["dbeta"])
    floor_grad = jax.vmap(jax.grad(floor_f, argnums=2), in_axes=(None, None, 0))
f_val = jax.vmap(mlp_f, in_axes=(None, None, 0))
_f_grad_raw, _f_val_raw = f_grad, f_val             # inside the jitted integrator / losses (their compiled graphs unchanged)
if args.diag_jit:                                   # 2026-10-28 execution only: the eager diagnostic calls (~6 per measurement) were
    f_grad, f_val = jax.jit(f_grad), jax.jit(f_val)  # re-traced and dispatched op by op (~14 ms each); jitted they are bitwise equal
    if args.loss == "joint": floor_grad = jax.jit(floor_grad)   # for a quadratic-only surrogate, ~1e-13 relative with an MLP residual

opt = optax.adam(1e-3)
CAP = (args.nsteps // (args.meas_every or args.meas_min) + 2) * N
BATCH = 1024

def losses(params, norm, xb, vb, gb, sb, lpb):
    gx = _f_grad_raw(params, norm, xb)                    # (B,d)
    pred = jnp.einsum("bkd,bd->bk", vb, gx)
    # 2026-10-27: a likelihood that is -inf/NaN inside the box (e.g. an unphysical region) gives non-finite FD rows;
    # mask them element-wise so they carry zero weight instead of poisoning the fit (unpaid NaN directions too)
    md = jnp.isfinite(gb); gb = jnp.where(md, gb, 0.0)
    l_dir = jnp.sum(jnp.where(md, ((pred - gb) / sb[:, None]) ** 2, 0.0)) / jnp.maximum(md.sum(), 1)
    # value loss on the 2k points x +- h v_j the FD already evaluated (no new calls)
    xq = xb[:, None, None, :] + args.h * jnp.array([1.0, -1.0])[None, :, None, None] * vb[:, None]
    fq = _f_val_raw(params, norm, xq.reshape(-1, d)).reshape(lpb.shape)        # (B,2,k)
    sf = (sb / np.sqrt(d) + 1.0)[:, None, None]      # ~2 nats in the typical set, relative far out
    mv = jnp.isfinite(lpb)
    r = jnp.where(mv, fq - jnp.where(mv, lpb, 0.0), 0.0)
    w = mv / sf ** 2
    c = jax.lax.stop_gradient(jnp.sum(w * r) / jnp.maximum(jnp.sum(w), 1e-300))  # offset profiled out
    l_val = jnp.sum(jnp.where(mv, ((r - c) / sf) ** 2, 0.0)) / jnp.maximum(mv.sum(), 1)
    return l_val, l_dir

def total_loss(params, norm, xb, vb, gb, sb, lpb):
    if args.lam_value == 0:                          # derivative-only: skip the value forward passes
        gx = _f_grad_raw(params, norm, xb); md = jnp.isfinite(gb)
        l_dir = jnp.sum(jnp.where(md, ((jnp.einsum("bkd,bd->bk", vb, gx) - jnp.where(md, gb, 0.0)) / sb[:, None]) ** 2, 0.0)) / jnp.maximum(md.sum(), 1)
        return l_dir, (jnp.nan, l_dir)
    l_val, l_dir = losses(params, norm, xb, vb, gb, sb, lpb)
    return args.lam_value * l_val + args.lam_dir * l_dir, (l_val, l_dir)

@jax.jit
def fit(params, ostate, norm, BX, BV, BG, BS, BLP, nvalid, key):
    def body(i, c):
        params, ostate, key, _ = c
        key, kk = jax.random.split(key)
        lo = jnp.maximum(0, nvalid - args.window) if args.window > 0 else 0
        idx = jax.random.randint(kk, (BATCH,), lo, nvalid)
        (l, aux), g = jax.value_and_grad(total_loss, has_aux=True)(
            params, norm, BX[idx], BV[idx], BG[idx], BS[idx], BLP[idx])
        upd, ostate = opt.update(g, ostate, params)
        return optax.apply_updates(params, upd), ostate, key, jnp.stack(aux)
    params, ostate, _, aux = jax.lax.fori_loop(0, args.fit_steps, body, (params, ostate, key, jnp.zeros(2)))
    return params, ostate, aux

# ---------------- joint fit (pipeline loss), fixed-size buffers so it compiles once ----------------
CAPR = 16384
JN_X, JN_G = [], []                                 # sec. 179: per FD leg: position (d) and true d log p / d x_j for every nuisance axis j
NUIS_LOG = []                                       # sec. 179: (calls, likelihood evaluations, seconds) per measurement
CG_RES = []
P_FULL = [None]                                    # sec. 132: last joint fit WITH the trained MLP residual
_MLP_EX = [None]                                   # --mlp_async: one background thread; P_FULL[0]['net'] may be its Future
def _res(net):                                     # a Future -> its trained net (blocks only if the train is still running)
    return net.result() if hasattr(net, "result") else net
def _full():
    if P_FULL[0] is not None: P_FULL[0]["net"] = _res(P_FULL[0]["net"])
    return P_FULL[0]
JF_PDQ, JF_PDM = [], []                            # prequential directional derivative: quad-only / quad+MLP
JF_SV, JF_TV = [], []                              # sec. 132: prequential surrogate value / paid true value per measured state
COSTLOG = []
_FRAME_PREV = [None]
COLDLOG = []; BETA = [np.nan]
DEACC = [0.0]; KAP = [np.nan]                     # --eev_true: per-chain sum of surrogate dE since the last measurement; true/sur ratio
DA = {"x": None, "tv": None, "rej": None, "n": 0, "nrej": 0}
ANN = dict(phase=None, beta=1.0, a=0, rd2=0, blocked=0, t_end=0, log=[]); MM_START = [0]   # --anneal_guard state
PLS, PLT = [0], [-10 ** 9]; PW = max(1, int(np.ceil((1 + d + d * (d + 1) // 2) / (N * args.k))))   # 2026-10-27 plateau stop state
CLASSLOG = []; PLATEAU = [0]; MIS = [np.nan]; DBL = [0]; FORCE_COLD = [False]; RESTART_NEXT = [args.restart_doubling]; DBLLOG = []; SPREAD = [0, 0]; SPREADLOG = []     # SPREAD = [streak, hist index of the last check]
DIAGLOG = []                                       # sec. 131 cheap_diag per stop check                                        # --quad_solver cg: relative residual per refit
NET_OFF, LAST_OFF = [args.net_off], [args.net_off]     # current surrogate class (sec. 121 --auto_class switches it)
if args.loss == "joint":
    _qf = lambda s_, beta: jnp.dot(jnp.concatenate([jnp.ones((1,)), s_, jnp.outer(s_, s_)[_iu]]), beta)
    _act = models._ACT["silu"]
    def _jloss(net, Sv, rv, sw, Sd, Ws, rd, iv, idd):
        pv = jax.vmap(lambda s_: models._mlp_apply(net, s_, _act))(Sv[iv])
        lv = jnp.sum(sw[iv] * (pv - rv[iv]) ** 2) / (jnp.sum(sw[iv]) + 1e-30)
        dp = jax.vmap(lambda s_, w_: jax.jvp(lambda ss: models._mlp_apply(net, ss, _act), (s_,), (w_,))[1])(Sd[idd], Ws[idd])
        return lv + 1.0 * jnp.mean((dp - rd[idd]) ** 2)          # w_deriv = 1 (pipeline weighting)
    from functools import partial as _partial
    @_partial(jax.jit, static_argnames="steps")
    def _jtrain(net, Sv, rv, sw, Sd, Ws, rd, nv, nd, key, steps):
        opt_ = optax.chain(optax.clip_by_global_norm(10.0),
                           optax.adamw(optax.cosine_decay_schedule(3e-3, steps, alpha=0.02), weight_decay=1e-6))
        def body(c, _):
            p_, s_, k_ = c; k_, k1, k2 = jax.random.split(k_, 3)
            iv = jax.random.randint(k1, (BATCH,), 0, nv); idd = jax.random.randint(k2, (BATCH,), 0, nd)
            g_ = jax.grad(_jloss)(p_, Sv, rv, sw, Sd, Ws, rd, iv, idd); u_, s_ = opt_.update(g_, s_, p_)
            return (optax.apply_updates(p_, u_), s_, k_), None
        return jax.lax.scan(body, (net, opt_.init(net), key), None, length=steps)[0][0]
    @jax.jit
    def _quad_fd_fit(Sv, yc, sw, Sd, Ws, gd, swd, wfd):
        """full quadratic on value rows (weight sw) + directional-derivative rows (weight swd x wfd, rows per
        parameter pooled): the derivative of the quadratic is linear in beta, so each paid FD is one equation"""
        F = jax.vmap(lambda z: jnp.concatenate([jnp.ones((1,)), z, jnp.outer(z, z)[_iu]]))(Sv)
        D = jax.vmap(lambda z, w: jnp.concatenate([jnp.zeros((1,)), w, (jnp.outer(w, z) + jnp.outer(z, w))[_iu]]))(Sd, Ws)
        nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + 1e-30
        A = (F * sw[:, None]).T @ F / nv + wfd * (D * swd[:, None]).T @ D / nd
        b = (F * sw[:, None]).T @ yc / nv + wfd * (D * swd[:, None]).T @ gd / nd
        p_ = F.shape[1]; sc = jnp.mean(jnp.diag(A)) + 1e-30
        hinge = 1e-6                    # no n/p hinge: the FD rows make the system determined (sec. 119)
        beta = jnp.linalg.solve(A + (1e-8 + hinge) * sc * jnp.eye(p_), b)
        return beta, F @ beta
    _qjvp = jax.jit(jax.vmap(lambda s_, w_, b_: jax.jvp(lambda ss: _qf(ss, b_), (s_,), (w_,))[1], in_axes=(0, 0, None)))
    _nq = int(len(_iu[0]))
    def _Bmat(bq):                                  # upper-tri coefficient vector -> d x d upper-triangular matrix
        return jnp.zeros((d, d)).at[_iu].set(bq)
    def _Fv(S, beta):                               # value-feature rows . beta, matrix-free: b0 + s.bl + s^T U s
        U = _Bmat(beta[1 + d:]); return beta[0] + S @ beta[1:1 + d] + jnp.sum((S @ U) * S, 1)
    def _Dv(S, W, beta):                            # derivative-feature rows . beta: w.bl + w^T U s + s^T U w
        U = _Bmat(beta[1 + d:]); return W @ beta[1:1 + d] + jnp.sum((W @ U) * S, 1) + jnp.sum((S @ U) * W, 1)
    def _FTr(S, r):                                 # F^T r: [sum r, S^T r, upper-tri(S^T diag(r) S)]
        M = (S * r[:, None]).T @ S; return jnp.concatenate([jnp.sum(r)[None], S.T @ r, M[_iu]])
    def _DTr(S, W, r):                              # D^T r: [0, W^T r, upper-tri(W^T diag(r) S + S^T diag(r) W)]
        M = (W * r[:, None]).T @ S; return jnp.concatenate([jnp.zeros(1), W.T @ r, (M + M.T)[_iu]])
    def _nuis_terms(NS, aN):
        """sec. 179: the nuisance-gradient rows {(s_i, w_j, g_ij)} enter  sum_i ||W (b + H s_i) - g_i||^2  (W rows = nuisance directions
        in the fit's standardized frame, H = U + U^T) EXACTLY through n, S1 = sum s_i, S2 = sum s_i s_i^T, Gs = sum g_i s_i^T, Gb = sum g_i.
        Returns (A-operator, rhs, Jacobi diagonal) contributions, each row weighted aN (= the per-row FD weight)."""
        Wn, n_, S1, S2, Gs, Gb = NS
        def op(v):
            U = _Bmat(v[1 + d:]); H = U + U.T; u = Wn @ v[1:1 + d]; V = Wn @ H
            Gl = Wn.T @ (jnp.outer(u, S1) + V @ S2)
            return aN * jnp.concatenate([jnp.zeros(1), Wn.T @ (n_ * u + V @ S1), (Gl + Gl.T)[_iu]])
        Gr = Wn.T @ Gs
        rhs = aN * jnp.concatenate([jnp.zeros(1), Wn.T @ Gb, (Gr + Gr.T)[_iu]])
        a_ = jnp.sum(Wn ** 2, 0); dS = jnp.diag(S2)
        dU = (jnp.outer(a_, dS) + jnp.outer(dS, a_) + 2 * (Wn.T @ Wn) * S2)[_iu]
        diag = aN * jnp.concatenate([jnp.zeros(1), n_ * a_, dU])
        return op, rhs, diag
    @_partial(jax.jit, static_argnames="iters")
    def _quad_fd_cg(Sv, yc, sw, Sd, Ws, gd, swd, wfd, beta0, iters, NS):
        """the _quad_fd_fit normal equations A beta = b solved matrix-free (Jacobi-preconditioned CG, warm start)"""
        nN = NS[1] * NS[0].shape[0]                                       # sec. 179: number of nuisance-gradient rows (0 when off)
        nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + nN + 1e-30
        av, ad = sw / nv, wfd * swd / nd
        opN, rhsN, diagN = _nuis_terms(NS, wfd / nd)
        b = _FTr(Sv, av * yc) + _DTr(Sd, Ws, ad * gd) + rhsN
        # Jacobi diagonal of A: value part sum a f_j^2, derivative part sum a d_j^2 (computed in O(n d^2))
        Q2 = ((Sv ** 2) * av[:, None]).T @ (Sv ** 2)                      # sum a s_i^2 s_j^2
        diagq = Q2[_iu]
        Wd = Ws * ad[:, None] ** 0.5; Sdd = Sd * ad[:, None] ** 0.5
        T1 = (Wd ** 2).T @ (Sd ** 2); T2 = (Wd * Sd).T @ (Sdd * Ws)          # sum a (w_i s_j + s_i w_j)^2 = T1 + T1^T + 2 T2
        diagd = (T1 + T1.T + 2 * T2)[_iu]
        Mdiag = jnp.concatenate([jnp.sum(av)[None], (Sv ** 2).T @ av + (Ws ** 2).T @ ad, diagq + diagd]) + diagN
        reg = 1e-8 * jnp.mean(Mdiag) + 1e-30
        Aop = lambda v: _FTr(Sv, av * _Fv(Sv, v)) + _DTr(Sd, Ws, ad * _Dv(Sd, Ws, v)) + opN(v) + reg * v
        Pinv = 1.0 / (Mdiag + reg)
        x = beta0; r = b - Aop(x); z = Pinv * r; p_ = z; rz = r @ z
        def body(c, _):
            x, r, p_, rz = c; Ap = Aop(p_); al = rz / (p_ @ Ap + 1e-300)
            x = x + al * p_; r = r - al * Ap; z = Pinv * r; rz2 = r @ z
            return (x, r, z + rz2 / (rz + 1e-300) * p_, rz2), None
        (x, r, _, _), _ = jax.lax.scan(body, (x, r, p_, rz), None, length=iters)
        return x, _Fv(Sv, x), jnp.linalg.norm(r) / (jnp.linalg.norm(b) + 1e-300)
    @_partial(jax.jit, static_argnames="iters")
    def _quad_floor_cg(Sv, sw, Sd, Ws, swd, wfd, beta, iters, NS, x0=None):
        """2026-10-27 numerical floor of the quadratic fit: its first-order ridge bias db = reg (A + reg I)^-1 beta (same normal-equation
        operator, Jacobi PCG from 0).  Mapped onto newly paid FD rows it is the prediction shift the solver's own regularization causes --
        an improvement in prequential error smaller than this is not resolvable (exact-quadratic targets: preq q / floor = 1.0)."""
        nN = NS[1] * NS[0].shape[0]
        nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + nN + 1e-30
        av, ad = sw / nv, wfd * swd / nd
        opN, _, diagN = _nuis_terms(NS, wfd / nd)
        Q2 = ((Sv ** 2) * av[:, None]).T @ (Sv ** 2); diagq = Q2[_iu]
        Wd = Ws * ad[:, None] ** 0.5; Sdd = Sd * ad[:, None] ** 0.5
        T1 = (Wd ** 2).T @ (Sd ** 2); T2 = (Wd * Sd).T @ (Sdd * Ws); diagd = (T1 + T1.T + 2 * T2)[_iu]
        Mdiag = jnp.concatenate([jnp.sum(av)[None], (Sv ** 2).T @ av + (Ws ** 2).T @ ad, diagq + diagd]) + diagN
        reg = 1e-8 * jnp.mean(Mdiag) + 1e-30
        Aop = lambda v: _FTr(Sv, av * _Fv(Sv, v)) + _DTr(Sd, Ws, ad * _Dv(Sd, Ws, v)) + opN(v) + reg * v
        Pinv = 1.0 / (Mdiag + reg); b = reg * beta
        x = jnp.zeros_like(beta) if x0 is None else x0; r = b - (Aop(x) if x0 is not None else 0.0); z = Pinv * r; p_ = z; rz = r @ z
        def body(c, _):
            x, r, p_, rz = c; Ap = Aop(p_); al = rz / (p_ @ Ap + 1e-300)
            x = x + al * p_; r = r - al * Ap; z = Pinv * r; rz2 = r @ z
            return (x, r, z + rz2 / (rz + 1e-300) * p_, rz2), None
        (x, r, _, _), _ = jax.lax.scan(body, (x, r, p_, rz), None, length=iters)
        return x
    _BETA_PREV = [None]
    _pad = lambda a, n: np.concatenate([a, np.zeros((n - len(a),) + a.shape[1:])]) if len(a) < n else a
    def joint_fit(net, VX, VY, FX, FV, FG, m_, Lc_, key, steps):
        """pipeline surrogate on the most recent CAPR value rows and CAPR FD rows, in the sampler's
        current coordinates; trim 30% lowest log p (weight 0); stats from the kept rows.
        --quad_npz: the model is fit to the residual log p - log q (trim still on log p)."""
        _tj = time.time(); net = _res(net)
        Li_ = np.linalg.inv(np.asarray(Lc_)); m_ = np.asarray(m_)
        VX, VY, FX, FV, FG = VX[-CAPR:], VY[-CAPR:], FX[-CAPR:], FV[-CAPR:], FG[-CAPR:]
        sw = (VY >= np.quantile(VY, 0.3)).astype(float)
        VY, FG = VY - logq_np(VX), FG - dlogq_np(FX, FV)
        Zv = (VX - m_) @ Li_.T
        mu, sig = Zv[sw > 0].mean(0), Zv[sw > 0].std(0) + 1e-12
        ym, ys = VY[sw > 0].mean(), VY[sw > 0].std() + 1e-12
        Sv = (Zv - mu) / sig; yc = (VY - ym) / ys
        if args.warm_reparam and _FRAME_PREV[0] is not None and P_FULL[0] is not None and len(net) > 1:
            # 2026-10-26: the warm-started net was trained on s_old = (Li_old (x - m_old) - mu_old)/sig_old; re-express its first layer
            # in the new standardized frame (s_old = A s_new + c, exact) and its output in the new ys, so the warm start is the SAME
            # function after a mass-matrix / standardization change instead of a scrambled one
            mo_, Lio_ = _FRAME_PREV[0]; Po_ = _full()
            sgo_, muo_ = np.asarray(Po_["sig"]), np.asarray(Po_["mu"])
            A_ = (Lio_ @ np.asarray(Lc_) * sig[None, :]) / sgo_[:, None]
            c_ = (Lio_ @ (m_ + np.asarray(Lc_) @ mu - mo_) - muo_) / sgo_
            W1, b1 = net[0]; WL, bL = net[-1]; r_ = float(Po_["ys"]) / ys
            net = [(jnp.asarray(A_.T) @ W1, jnp.asarray(c_) @ W1 + b1)] + list(net[1:-1]) + [(WL * r_, bL * r_)]
        _FRAME_PREV[0] = (m_, Li_)
        # compiled once: rows zero-padded to CAPR with weight 0 (same normal equations), then the pad is dropped
        nv_ = len(Sv)
        Sd = ((FX - m_) @ Li_.T - mu) / sig; Ws = (FV @ Li_.T) / sig
        if args.quad_fd > 0:                      # sec. 119: the paid FD rows also determine the quadratic
            r2v = np.sum(Sv[sw > 0] ** 2, 1); swd = (np.sum(Sd ** 2, 1) <= np.quantile(r2v, .98)).astype(float)
            if args.nuis_fd and JN_G:            # sec. 179: nuisance-gradient moments in THIS frame (same radius gate as the FD rows)
                XN_, GN_ = np.concatenate(JN_X), np.concatenate(JN_G)                      # (n,d) leg positions, (n,|nui|) d log p / d x_j
                if args.quad_npz:                # the quadratic models log p - log q (as FG - dlogq_np for the FD rows): subtract d log q / d x_j
                    GN_ = GN_ + ((XN_ - QMU) @ QP.T)[:, NUI_IDX]
                SN_ = ((XN_ - m_) @ Li_.T - mu) / sig; gt_ = np.sum(SN_ ** 2, 1) <= np.quantile(r2v, .98); SN_, GN_ = SN_[gt_], GN_[gt_]
                sdn_ = np.sqrt(np.diag(np.asarray(Lc_) @ np.asarray(Lc_).T))[NUI_IDX]     # rows along sd_j e_j (unit in the explorer metric)
                Wn_ = (Li_[:, NUI_IDX] * sdn_[None, :]).T / sig[None, :]                 # (|nui|, d) directions in the standardized frame
                gN_ = GN_ * sdn_[None, :] / ys                                           # targets in the fit's units (as FG / ys)
                NS = tuple(jnp.asarray(a_) for a_ in (Wn_, float(len(SN_)), SN_.sum(0), SN_.T @ SN_, gN_.T @ SN_, gN_.sum(0)))
            else:
                NS = tuple(jnp.asarray(a_) for a_ in (np.zeros((1, d)), 0.0, np.zeros(d), np.zeros((d, d)), np.zeros((1, d)), np.zeros(1)))
            qa = (jnp.asarray(_pad(Sv, CAPR)), jnp.asarray(_pad(yc, CAPR)), jnp.asarray(_pad(sw, CAPR)),
                  jnp.asarray(_pad(Sd, CAPR)), jnp.asarray(_pad(Ws, CAPR)), jnp.asarray(_pad(FG / ys, CAPR)),
                  jnp.asarray(_pad(swd, CAPR)), args.quad_fd)
            if args.quad_solver == "cg":
                b0 = _BETA_PREV[0] if _BETA_PREV[0] is not None else jnp.zeros(1 + d + _nq)
                beta, mh, cg_res = _quad_fd_cg(*qa, b0, iters=args.cg_iters if _BETA_PREV[0] is not None else 4 * args.cg_iters, NS=NS)
                if _TIMING: jax.block_until_ready(beta); _tj = _tm("fit_cg", _tj)
                _BETA_PREV[0] = beta; CG_RES.append(float(cg_res))
                if args.stop_rule == "plateau":
                    warm_ = args.floor_warm and DBETA[0] is not None and DBETA[0].shape == beta.shape and len(CG_RES) > 10   # (d90: warm vs
                    # cold rel 0.3 -> 1e-3 over the first 8 measurements, median 3e-5 after; the floor feeds only the plateau stop)
                    if warm_ and os.environ.get("GFL_FLOOR_CHECK") == "1":                  # accuracy check of the warm start
                        cold_ = _quad_floor_cg(qa[0], qa[2], qa[3], qa[4], qa[6], qa[7], beta, iters=4 * args.cg_iters, NS=NS)
                    DBETA[0] = _quad_floor_cg(qa[0], qa[2], qa[3], qa[4], qa[6], qa[7], beta, NS=NS,
                                              iters=args.cg_iters if warm_ else 4 * args.cg_iters, x0=DBETA[0] if warm_ else None)
                    if warm_ and os.environ.get("GFL_FLOOR_CHECK") == "1":
                        print(f"  FLOORCHECK warm vs cold rel {float(jnp.linalg.norm(DBETA[0] - cold_) / (jnp.linalg.norm(cold_) + 1e-300)):.2e}", flush=True)
                    if _TIMING: jax.block_until_ready(DBETA[0]); _tj = _tm("fit_floor", _tj)
            else:
                beta, mh = _quad_fd_fit(*qa)
        else:
            beta, _, mh = models._quad_mean_fit_jit(jnp.asarray(_pad(Sv, CAPR)), jnp.asarray(_pad(yc, CAPR)),
                                                    jnp.asarray(_pad(sw, CAPR)), 1e-8, d, 1.0, diag=False)
        if _TIMING: jax.block_until_ready((beta, DBETA[0])); _tj = _tm("fit_quad", _tj)   # incl. host prep + row rotation
        rv = yc - np.asarray(mh)[:nv_]
        rd = FG / ys - np.asarray(_qjvp(jnp.asarray(_pad(Sd, CAPR)), jnp.asarray(_pad(Ws, CAPR)), beta))[:len(Sd)]
        nv, nd = len(Sv), len(Sd)
        if NET_OFF[0] and args.class_select != "preq":   # sec. 120: quadratic-only surrogate (the MLP residual is variance-limited at d>=75)
            net = jax.tree_util.tree_map(jnp.zeros_like, net)
        else:
            if args.fit_f32:
                f32 = lambda a: jnp.asarray(a, jnp.float32)
                ins_ = tuple(f32(_pad(a, CAPR)) for a in (Sv, rv, sw, Sd, Ws, rd))
                tr_ = lambda n_=net: jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), _jtrain(
                    jax.tree_util.tree_map(f32, n_), *ins_, nv, nd, key, steps))
            else:
                ins_ = tuple(jnp.asarray(_pad(a, CAPR)) for a in (Sv, rv, sw, Sd, Ws, rd))
                tr_ = lambda n_=net: _jtrain(n_, *ins_, nv, nd, key, steps)
            if args.mlp_async and NET_OFF[0] and args.class_select == "preq":   # off the critical path: the dynamics use zeros
                if _MLP_EX[0] is None:
                    from concurrent.futures import ThreadPoolExecutor; _MLP_EX[0] = ThreadPoolExecutor(1)
                net0_ = jax.tree_util.tree_map(jnp.zeros_like, net)     # from the (ready) warm start, not from the pending train
                net = _MLP_EX[0].submit(lambda: jax.block_until_ready(tr_()))
            else:
                net = tr_()
        if _TIMING and not hasattr(net, "result"): jax.block_until_ready(net); _tj = _tm("fit_mlp", _tj)
        P = dict(net=net, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys))
        if args.stop_rule == "plateau":
            P["dbeta"] = DBETA[0] if DBETA[0] is not None else jnp.zeros_like(beta)
        P_FULL[0] = P                             # sec. 132: both classes' predictions come from this one fit
        if NET_OFF[0] and args.class_select == "preq":
            P = dict(P, net=net0_ if hasattr(net, "result") else jax.tree_util.tree_map(jnp.zeros_like, net))
        return P, (jnp.asarray(m_), jnp.asarray(Li_))

init_net = lambda key: models._mlp_init(key, d, 128, args.net_depth)   # residual params of the built-in surrogate
if args.surrogate != "quad_mlp":                    # exploration surrogate registry (surrogates.py): replaces model, fit and init
    assert args.loss == "joint", "--surrogate needs --loss joint"
    import surrogates
    _ES = surrogates.get_explore(args.surrogate)(dict(d=d, args=args, logq=logq, logq_np=logq_np, dlogq_np=dlogq_np, CAPR=CAPR))
    mlp_f, init_net = _ES["value"], _ES["init"]
    def joint_fit(*a, _f=_ES["fit"]):              # same bookkeeping as the built-in: P_FULL keeps the residual, preq zeroes it
        P, nrm = _f(*a); P_FULL[0] = P
        if NET_OFF[0] and args.class_select == "preq":
            P = dict(P, net=jax.tree_util.tree_map(jnp.zeros_like, P["net"]))
        return P, nrm
    f_grad = _f_grad_raw = jax.vmap(jax.grad(mlp_f, argnums=2), in_axes=(None, None, 0))
    f_val = _f_val_raw = jax.vmap(mlp_f, in_axes=(None, None, 0))
    if args.diag_jit: f_grad, f_val = jax.jit(f_grad), jax.jit(f_val)

# ---------------- MCLMC pieces (in preconditioned coords y, x = m + Lc y) ----------------
def esh(u, g, step):
    gn = jnp.linalg.norm(g, axis=-1, keepdims=True) + 1e-300
    e = g / gn
    ue = jnp.sum(u * e, -1, keepdims=True)
    delta = step * gn / (d - 1)
    zeta = jnp.exp(-delta)
    un = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u
    un = un / jnp.linalg.norm(un, axis=-1, keepdims=True)
    dk = (delta - jnp.log(2.0) + jnp.log(1 + ue + (1 - ue) * zeta ** 2))[..., 0] * (d - 1)
    return un, dk

def make_grad_fn(method):
    """returns gy(y, pre, sur) -> (logp_y, grad_y, true_calls_per_chain)"""
    if method == "exact":
        def gy(y, pre, sur):
            m, Lc = pre
            x = m + y @ Lc.T
            lp, gx = logp(x), grad_logp(x)
            return lp, gx @ Lc, 1
    elif method == "fullfd":
        def gy(y, pre, sur):
            m, Lc = pre
            x = m + y @ Lc.T
            D = args.h * Lc.T                            # rows: h * Lc e_i
            lpp = logp(x[:, None, :] + D[None]); lpm = logp(x[:, None, :] - D[None])
            return 0.5 * (lpp + lpm).mean(-1), (lpp - lpm) / (2 * args.h), 2 * d
    else:
        def gy(y, pre, sur):
            m, Lc = pre
            params, norm = sur
            x = m + y @ Lc.T
            return _f_val_raw(params, norm, x) / args.explore_T, _f_grad_raw(params, norm, x) @ Lc / args.explore_T, 0
    return gy

def build_step(method):
    gy = make_grad_fn(method)
    @jax.jit
    def step(y, u, g, lp, eps, Lmom, pre, sur, key):
        u, dk1 = esh(u, g, eps / 2)
        y2 = y + eps * u
        if args.reflect:                          # specular reflection at each hard bound s*(x_i - b) >= 0, y frame
            for i_, b_, s_ in BOUNDS:
                a_ = s_ * pre[1][i_]; c_ = s_ * (b_ - pre[0][i_])          # a.y >= c
                v_ = y2 @ a_ - c_; n2 = a_ @ a_; out_ = (v_ < 0)[:, None]
                y2 = jnp.where(out_, y2 - 2 * v_[:, None] * a_ / n2, y2)
                u = jnp.where(out_, u - 2 * (u @ a_)[:, None] * a_ / n2, u)
        lp2, g2, _ = gy(y2, pre, sur)
        u, dk2 = esh(u, g2, eps / 2)
        dE = dk1 + dk2 - (lp2 - lp)
        c = jnp.exp(-eps / Lmom)
        z = jax.random.normal(key, u.shape) / np.sqrt(d)
        u = c * u + jnp.sqrt(1 - c ** 2) * z
        u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
        return y2, u, g2, lp2, dE
    return step, jax.jit(gy)

# sparse measurement: k random orthonormal directions in y-space per chain
f_hess = jax.vmap(jax.hessian(mlp_f, argnums=2), in_axes=(None, None, 0))

@jax.jit
def hess_top(params, norm, x, Lc):
    """per chain: eigenvector of the surrogate Hessian (y-space) with the largest |eigenvalue|"""
    Hy = jnp.einsum("ai,nab,bj->nij", Lc, f_hess(params, norm, x), Lc)
    ev, V = jnp.linalg.eigh(Hy)
    j = jnp.argmax(jnp.abs(ev), axis=1)
    return jnp.take_along_axis(V, j[:, None, None] * jnp.ones((1, d, 1), int), 2)[:, :, 0]

@partial(jax.jit, static_argnames="fix")
def measure(x, Lc, gsy, key, fix):
    q = jax.random.normal(key, (N, d, args.k))
    if fix:                                       # QR keeps column 1 = the chosen direction,
        q = q.at[:, :, 0].set(gsy)                # columns 2..k random in its orthogonal complement
    q, _ = jnp.linalg.qr(q)                       # (N,d,k) orthonormal columns
    q = jnp.swapaxes(q, 1, 2)                     # (N,k,d), y-space units
    v = q @ Lc.T                                  # x-space directions
    lpb = logp(jnp.stack([x[:, None, :] + args.h * v, x[:, None, :] - args.h * v]))   # both FD legs in ONE batch (2026-10-28: one pool wave)
    lpp, lpm = lpb[0], lpb[1]
    g = (lpp - lpm) / (2 * args.h)                # = v^T grad_x log p
    gr = g[:, 1:] if args.dirs == "guided" else g        # guided: scale from random dirs; hessian: all k
    s = jnp.sqrt(d / gr.shape[1] * jnp.sum(jnp.where(jnp.isfinite(gr), gr, 0.0) ** 2, -1)) + 1.0   # ~ |grad_y|, loss scale (finite part)
    return v, g, s, jnp.stack([lpp, lpm], 1)        # (N,2,k) values kept for the value loss

def _parse_idx(sx):
    out = []
    for part in sx.split(","):
        a_, _, b_ = part.partition("-"); out += list(range(int(a_), int(b_) + 1)) if b_ else [int(a_)]
    return out
COS_IDX = np.array(_parse_idx(args.cosmo_idx)); NUI_IDX = np.array([i for i in range(d) if i not in set(COS_IDX.tolist())])

def measure_nuis(x, Lc, key):
    """sec. 179: measure() with the k random directions in the COSMOLOGY subspace (orthonormal q in that block, v_c = L_cc q: unit in the
    explorer metric restricted to the block) and the same 2 legs per direction; every leg also returns the central-FD partials of the true
    log p along each nuisance axis (step h sd_j), computed on the worker holding the leg's CAMB.  Returns measure()'s (v, g, s, lpq) and the
    legs' positions + nuisance partials."""
    xs = np.asarray(x, float); Lcn = np.asarray(Lc, float); M_ = Lcn @ Lcn.T
    Lcc = np.linalg.cholesky(M_[np.ix_(COS_IDX, COS_IDX)])
    q = np.asarray(jax.random.normal(key, (N, len(COS_IDX), args.k))); q, _ = np.linalg.qr(q); q = np.swapaxes(q, 1, 2)
    v = np.zeros((N, args.k, d)); v[:, :, COS_IDX] = q @ Lcc.T
    P = np.stack([xs[:, None, :] + args.h * v, xs[:, None, :] - args.h * v])                    # (2,N,k,d)
    hn = args.h * np.sqrt(np.diag(M_))[NUI_IDX]; t_ = time.time()
    if hasattr(_TB, "lp_nuisgrad"):
        lp_, Gn, nev = _TB.lp_nuisgrad(P.reshape(-1, d), NUI_IDX.tolist(), hn.tolist())
    else:                                     # analytic bench targets: the same central FD on the jitted log density
        Pf = P.reshape(-1, d); E_ = np.zeros((len(NUI_IDX), d)); E_[np.arange(len(NUI_IDX)), NUI_IDX] = hn
        lp_ = np.asarray(logp(jnp.asarray(Pf)))
        Gn = (np.asarray(logp(jnp.asarray(Pf[:, None, :] + E_[None]))) - np.asarray(logp(jnp.asarray(Pf[:, None, :] - E_[None])))) / (2 * hn[None])
        nev = Pf.shape[0] * (1 + 2 * len(NUI_IDX))
    NUIS_LOG.append((float(calls), int(nev), time.time() - t_))
    print(f"[nuis_fd] round {len(NUIS_LOG)}: {P.shape[1] * P.shape[2] * 2} legs, {int(nev)} likelihood evaluations, wave {time.time() - t_:.1f} s", flush=True)
    lpb = np.asarray(lp_, float).reshape(2, N, args.k); lpp, lpm = lpb[0], lpb[1]
    g = (lpp - lpm) / (2 * args.h)
    s = np.sqrt(d / args.k * np.sum(np.where(np.isfinite(g), g, 0.0) ** 2, -1)) + 1.0
    return jnp.asarray(v), jnp.asarray(g), jnp.asarray(s), jnp.asarray(np.stack([lpp, lpm], 1)), (P.reshape(-1, d), np.asarray(Gn, float))

# ---------------- diagnostics ----------------
def mass_metrics(M):
    A = SIG_IH @ M @ SIG_IH                       # identity if M == Sigma
    ev = jnp.linalg.eigvalsh(A)
    return float(ev[-1] / ev[0]), float(jnp.linalg.norm(A - jnp.eye(d)) / np.sqrt(d))

def sur_err(sur, X):
    gs = f_grad(*sur, X); gt = grad_logp(X)
    num = jnp.linalg.norm((gs - gt) @ SIG_H, axis=-1)
    den = jnp.linalg.norm(gt @ SIG_H, axis=-1)
    cos = jnp.sum(gs * gt, -1) / (jnp.linalg.norm(gs, axis=-1) * jnp.linalg.norm(gt, axis=-1))
    return float(jnp.median(num / den)), float(jnp.median(cos))

# ---------------- run ----------------
method = args.method
step, gy = build_step(method)
M = jnp.eye(d); m = jnp.zeros(d); Lc = jnp.linalg.cholesky(M)
if args.m0_npz:
    _z0 = np.load(args.m0_npz)
    M = jnp.asarray(_z0["cov"]); m = jnp.asarray(_z0["mean"] if "mean" in _z0.files else _z0["mode"])
    Lc = jnp.linalg.cholesky(M); print(f"initial mass matrix from {args.m0_npz}: cond {float(jnp.linalg.cond(M)):.3g}", flush=True)
pre = (m, Lc)
y = jnp.linalg.solve(Lc, (X0 - m).T).T
key, ku = jax.random.split(key)
u = jax.random.normal(ku, (N, d)); u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
eps, calls, mm_len = 0.1, 0.0, 0
if args.adapt == "laps":
    eps = 0.01 * np.sqrt(d)                       # LAPS initial step size

sur = None
if method == "sparse":
    key, kp = jax.random.split(key)
    params = mlp_init(kp); ostate = opt.init(params)
    BX = jnp.zeros((CAP, d)); BV = jnp.zeros((CAP, args.k, d))
    BG = jnp.zeros((CAP, args.k)); BS = jnp.ones(CAP); BLP = jnp.zeros((CAP, 2, args.k)); nvalid = 0
    fit_aux = np.full(2, np.nan)
    def do_measure(x, key):
        global BX, BV, BG, BS, BLP, nvalid, params, ostate, calls, fit_aux, jnet, norm, nn_steps, nn_time
        _tmeas = time.time()
        k1, k2 = jax.random.split(key)
        if args.reflect:                          # FD stencil x +- h v stays feasible: |v_i| <= |Lc[i]|
            xn = np.array(x)
            for i_, b_, s_ in BOUNDS:
                mg = 1.01 * args.h * float(np.linalg.norm(np.asarray(Lc)[i_]))
                xn[:, i_] = np.maximum(xn[:, i_], b_ + mg) if s_ > 0 else np.minimum(xn[:, i_], b_ - mg)
            x = jnp.asarray(xn)
        fix = args.dirs != "random" and nvalid > 0    # first acquisition: no surrogate yet -> random
        if fix and args.dirs == "traj":          # 2026-10-26: FD along each chain's displacement since its last paid state (y frame)
            dyx_ = jnp.linalg.solve(Lc, (x - jnp.asarray(JF_X[-1][::args.k])).T).T
            gsy = dyx_ + 1e-9 * jax.random.normal(jax.random.fold_in(k1, 7), dyx_.shape)
        elif fix and args.dirs == "guided":
            gsy = f_grad(params, norm, x) @ Lc
        elif fix:
            gsy = hess_top(params, norm, x, Lc)
        else:
            gsy = jnp.zeros((N, d))
        if _TIMING: jax.block_until_ready(gsy); _t = _tm("meas_dirs", _tmeas)
        if args.nuis_fd:                                                         # sec. 179
            v, g, s, lpq, (XL_, GL_) = measure_nuis(x, Lc, k1)
            ok_ = np.all(np.isfinite(GL_), 1); JN_X.append(XL_[ok_]); JN_G.append(GL_[ok_])
        else:
            v, g, s, lpq = measure(x, Lc, gsy, k1, fix)
        LAST_FD[0] = (np.asarray(v), np.asarray(g))
        if _TIMING: jax.block_until_ready(lpq); _t = _tm("meas_logp", _t)
        if args.preq_pair and len(globals().get("SNAPS", [])) >= 2:
            pair_eval(np.asarray(x), np.asarray(v)[:, :KCUR[0]], np.asarray(g)[:, :KCUR[0]], np.asarray(lpq)[:, :, :KCUR[0]])
        sl = slice(nvalid, nvalid + N)
        BX = BX.at[sl].set(x); BV = BV.at[sl].set(v); BG = BG.at[sl].set(g); BS = BS.at[sl].set(s); BLP = BLP.at[sl].set(lpq)
        # only the first KCUR directions are paid (all k unless --adaptk); unpaid values are stored as NaN and masked
        # everywhere -- a missed use shows up as NaN, never as free data
        paid = np.broadcast_to(np.arange(args.k)[None, :] < KCUR[0], (N, args.k))
        nvalid += N; calls += 2 * KCUR[0]
        if args.loss == "joint":
            xs, vs = np.asarray(x), np.asarray(v)                                # (N,d), (N,k,d)
            ls = np.where(paid[:, None, :], np.asarray(lpq), np.nan)             # (N,2,k)
            gp = np.where(paid, np.asarray(g), np.nan)
            pd_all = (np.einsum("nkd,nd->nk", vs, np.asarray(f_grad(params, norm, x))) if JV_Y     # surrogate BEFORE this refit
                      else np.full((N, args.k), np.nan))                                  # (no joint fit yet)
            JF_PD.append(np.where(paid, pd_all, np.nan).reshape(-1))                           # sec. 131: prequential rows
            if args.stop_rule == "plateau":
                fl_ = (np.einsum("nkd,nd->nk", vs, np.asarray(floor_grad(params, norm, x))) if (JV_Y and "dbeta" in params) else np.zeros((N, args.k)))
                JF_FLO.append(np.where(paid, fl_, np.nan).reshape(-1))
            JF_SV.append(np.asarray(f_val(params, norm, x)) if JV_Y else np.full(N, np.nan))  # sec. 132: prequential VALUE at states
            JF_TV.append(np.nanmean(np.where(paid[:, None, :], np.asarray(lpq), np.nan), (1, 2)) if KCUR[0] else np.full(N, np.nan))
            if args.explore_da and KCUR[0]:              # delayed acceptance against each chain's last ACCEPTED paid state
                tv_ = JF_TV[-1]
                if DA["x"] is None or not JV_Y:
                    DA["x"], DA["tv"], DA["rej"] = xs.copy(), tv_.copy(), None
                else:
                    dl_ = ((tv_ - DA["tv"]) - (JF_SV[-1] - np.asarray(f_val(params, norm, jnp.asarray(DA["x"]))))) / args.explore_T
                    pv_ = np.isfinite(DA["tv"])
                    acc_ = ~pv_ | (np.isfinite(dl_) & (np.log(_prng.uniform(size=N)) < np.where(np.isfinite(dl_), dl_, -np.inf)))
                    DA["rej"] = ~acc_; DA["n"] += int(pv_.sum()); DA["nrej"] += int((~acc_).sum())
                    if args.eps_trust == 4:
                        MIS[0] = float(np.mean(dl_[pv_] ** 2) * args.explore_T ** 2 / d) if pv_.any() and np.isfinite(dl_[pv_]).all() else np.inf
                    DA["x"] = np.where(acc_[:, None], xs, DA["x"]); DA["tv"] = np.where(acc_, tv_, DA["tv"])
            elif args.eps_trust == 4 and JV_Y and len(JF_TV) >= 2:   # 2026-10-25 energy trust: surrogate POTENTIAL misfit between this and the
                xp_ = jnp.asarray(JF_X[-1][::args.k])               # previous paid state of each chain, under the surrogate that moved it (pre-refit):
                dl_ = (JF_TV[-1] - JF_TV[-2]) - (JF_SV[-1] - np.asarray(f_val(params, norm, xp_)))   # = true minus surrogate energy change
                pd_ = np.isfinite(JF_TV[-1]) & np.isfinite(JF_TV[-2])                   # paid both times
                MIS[0] = float(np.mean(dl_[pd_] ** 2) / d) if pd_.any() and np.isfinite(dl_[pd_]).all() else np.inf
                if args.eev_true:            # TRUE energy error over the interval = sum of surrogate dE - delta (no calls)
                    et_, es_ = DEACC[0] - dl_, DEACC[0]; ok_ = pd_ & np.isfinite(et_) & np.isfinite(es_)
                    if ok_.sum() > 2 and np.var(es_[ok_]) > 0:
                        KAP[0] = float(np.var(et_[ok_]) / np.var(es_[ok_]))
            if args.eev_curv and args.dirs == "traj" and JV_Y and len(JF_TV) >= 2:
                # 2026-10-26 curvature safeguard: with v = displacement/|dy|, dx = |dy| v and Taylor from x_t back to x_{t-1} gives the TRUE
                # quadratic form along the segment from paid data only: dx'H dx ~ 2 (lp(x_{t-1}) - lp(x_t) + |dy| v.grad lp(x_t)); the same
                # formula on the pre-refit surrogate; beta = regression slope true-on-surrogate (noise in the true side does not bias it)
                xp_ = jnp.asarray(JF_X[-1][::args.k]); dy_ = np.linalg.norm(np.asarray(jnp.linalg.solve(Lc, (jnp.asarray(xs) - xp_).T).T), axis=1)
                qt_ = 2 * (JF_TV[-2] - JF_TV[-1] + dy_ * gp[:, 0])
                qs_ = 2 * (np.asarray(f_val(params, norm, xp_)) - JF_SV[-1] + dy_ * pd_all[:, 0])
                ok_ = np.isfinite(qt_) & np.isfinite(qs_)
                if ok_.sum() > 2 and np.sum(qs_[ok_] ** 2) > 0:
                    BETA[0] = float(np.sum(qt_[ok_] * qs_[ok_]) / np.sum(qs_[ok_] ** 2))
                    KAP[0] = max(1.0, BETA[0]) ** 3      # EEVPD ~ (eps^2 lambda)^3 for the integrator -> curvature ratio cubed
            if args.class_select == "preq":
                if JV_Y and P_FULL[0] is not None:
                    _full(); Pq_ = dict(P_FULL[0], net=jax.tree_util.tree_map(jnp.zeros_like, P_FULL[0]["net"]))
                    pq_all = np.einsum("nkd,nd->nk", vs, np.asarray(f_grad(Pq_, norm, x)))
                    pm_all = np.einsum("nkd,nd->nk", vs, np.asarray(f_grad(P_FULL[0], norm, x)))
                else:
                    pq_all = pm_all = np.full((N, args.k), np.nan)
                JF_PDQ.append(np.where(paid, pq_all, np.nan).reshape(-1)); JF_PDM.append(np.where(paid, pm_all, np.nan).reshape(-1))
            if JV_Y and KCUR[0]:         # prequential check: current surrogate vs the NEW paid FDs
                pd_ = pd_all[:, :KCUR[0]]
                gg_ = gp[:, :KCUR[0]]; lim_ = band_lim(np.concatenate(JV_Y))
                inb = -np.nanmean(ls, (1, 2)) < lim_
                if inb.sum() >= 8:
                    PREQ.append(float(np.median(np.linalg.norm(pd_ - gg_, axis=1)[inb] / np.linalg.norm(gg_, axis=1)[inb])))
            pts = xs[:, None, None, :] + args.h * np.array([1., -1.])[None, :, None, None] * vs[:, None]
            JV_X.append(pts.reshape(-1, d)); JV_Y.append(ls.reshape(-1))         # 2k values / chain (NaN = unpaid)
            JV_P.append(np.broadcast_to(paid[:, None, :], (N, 2, args.k)).reshape(-1))
            JF_X.append(np.repeat(xs, args.k, 0)); JF_V.append(vs.reshape(-1, d))
            fl_ = ls.mean(1)                                                     # (N,k) NaN where unpaid
            if KCUR[0] == 0 and args.adaptk and args.k0_free and nvalid > N:   # k0_free: FREE state level = frozen surrogate,
                fl_[:, 0] = sur_level(xs); JF_S.append(np.ones(N, bool))     # offset-calibrated on paid in-band rows (hand-off
            else:                                                             # ensemble / band cov need a level per state)
                JF_S.append(np.zeros(N, bool))
            if KCUR[0] == 0 and args.adaptk and not args.k0_free:   # stationarity at k=0: 1 counted value call per chain at its state
                fl_[:, 0] = np.asarray(logp(jnp.asarray(xs))); calls += 1         # (D2 / in-band only; not a training row)
                if args.preq_pair and SNAPS:     # sigma_delta of the current surrogate on these fresh values (no extra calls)
                    D0 = fl_[:, :1] - np.asarray(f_val(*SNAPS[-1], jnp.asarray(xs)))[:, None]
                    b0 = _prng.integers(0, N, (400, N))
                    VAL0LOG.append((calls, float(pooled_sd(D0[None])[0]), *np.percentile(pooled_sd(D0[b0]), [5, 95])))
            JF_G.append(gp.reshape(-1)); JF_L.append(fl_.reshape(-1))
            JF_P.append(paid.reshape(-1)); KHIST.append(KCUR[0])
            cold = nvalid == N
            if _TIMING: _t = _tm("meas_book", _t)
            tf = time.time()
            _vp, _fp = np.concatenate(JV_P), np.concatenate(JF_P)
            _vp = _vp & np.isfinite(np.concatenate(JV_Y)); _fp = _fp & np.isfinite(np.concatenate(JF_G))  # 2026-10-27: drop -inf/NaN rows
            _VX, _VY = np.concatenate(JV_X)[_vp], np.concatenate(JV_Y)[_vp]
            _FX, _FV, _FG = np.concatenate(JF_X)[_fp], np.concatenate(JF_V)[_fp], np.concatenate(JF_G)[_fp]
            if args.replay_mix and not cold:     # 40/40/20 values, 50/50 FD (help); older rows only if in band
                _lim = band_lim(_VY); _FL = np.concatenate(JF_L)[_fp]
                def _mix(n_tot, n_rec, old_ok):
                    o = np.nonzero(old_ok)[0]; o = _mixrng.choice(o, min(n_tot - n_rec, len(o)), replace=False)
                    return o, n_tot - len(o)                                  # shortfall of old rows -> more newest rows
                nr_ = int(.4 * CAPR); o_, nr_ = _mix(CAPR - int(.2 * CAPR), nr_, -_VY[:max(len(_VY) - nr_, 0)] < _lim)
                iv_ = np.r_[o_, np.arange(max(len(_VY) - nr_, 0), len(_VY))]
                ne_ = min(len(PRE_Y), CAPR - len(iv_))          # init rows: >= 20%, plus whatever the paid rows cannot fill
                e_ = _mixrng.choice(len(PRE_Y), ne_, replace=False) if ne_ > 0 else np.zeros(0, int)
                nf_ = CAPR // 2; of_, nf_ = _mix(CAPR, nf_, -_FL[:max(len(_FG) - nf_, 0)] < _lim)
                jf_ = np.r_[of_, np.arange(max(len(_FG) - nf_, 0), len(_FG))]
                _VX, _VY = np.concatenate([PRE_X[e_], _VX[iv_]]), np.concatenate([PRE_Y[e_], _VY[iv_]])
                _FX, _FV, _FG = _FX[jf_], _FV[jf_], _FG[jf_]
            elif args.row_select == "uniform" and not cold:   # uniform over all paid rows, newest 10% always in
                def _uni(n_all, n_keep):
                    if n_all <= n_keep:
                        return np.arange(n_all)
                    nn_ = n_keep // 10
                    return np.r_[np.sort(_mixrng.choice(n_all - nn_, n_keep - nn_, replace=False)), np.arange(n_all - nn_, n_all)]
                iv_ = _uni(len(_VY), CAPR - len(PRE_Y)); jf_ = _uni(len(_FG), CAPR - len(PRE_FG))
                _VX, _VY = np.concatenate([PRE_X, _VX[iv_]]), np.concatenate([PRE_Y, _VY[iv_]])
                _FX, _FV, _FG = (np.concatenate([PRE_FX, _FX[jf_]]), np.concatenate([PRE_FV, _FV[jf_]]),
                                 np.concatenate([PRE_FG, _FG[jf_]]))
            else:                                # init rows always kept: newest paid rows fill the rest of CAPR
                if len(PRE_Y):
                    _VX = np.concatenate([PRE_X, _VX[-(CAPR - len(PRE_Y)):]]); _VY = np.concatenate([PRE_Y, _VY[-(CAPR - len(PRE_Y)):]])
                if len(PRE_FG):
                    nk_ = CAPR - len(PRE_FG)
                    _FX, _FV, _FG = (np.concatenate([PRE_FX, _FX[-nk_:]]), np.concatenate([PRE_FV, _FV[-nk_:]]),
                                     np.concatenate([PRE_FG, _FG[-nk_:]]))
            if args.k0_free and KCUR[0] == 0 and not cold:      # frozen surrogate: no new rows, no refit
                return
            switch = LAST_OFF[0] and not NET_OFF[0] and args.class_select != "preq"   # quad-only -> MLP: stored net is zeros
            LAST_OFF[0] = NET_OFF[0]
            recold = cold or switch or (args.cold_every > 0 and len(JF_P) % args.cold_every == 0) or FORCE_COLD[0]; FORCE_COLD[0] = False
            if (recold and not cold) or switch:  # fresh net (new init), full cold schedule
                jnet = init_net(jax.random.fold_in(jax.random.PRNGKey(4100), len(JF_P))); _FRAME_PREV[0] = None
            _tfit = time.time()
            params, norm = joint_fit(jnet, _VX, _VY, _FX, _FV, _FG, m, Lc, k2, args.cold_steps if recold else args.warm_steps)
            if args.nuis_fd: print(f"[nuis_fd] fit {time.time() - _tfit:.1f} s (CG rel residual {CG_RES[-1] if CG_RES else float('nan'):.2e}; preq {PREQ[-1] if PREQ else float('nan'):.3f})", flush=True)
            jax.block_until_ready(params["net"]); jnet = P_FULL[0]["net"] if args.class_select == "preq" else params["net"]
            if _TIMING: _t = _tm("fit_total", _t)
            if args.cold_probe and len(JF_P) % args.cold_probe == 0 and not cold:
                # ORACLE diagnostic (2026-10-26): a COLD fit (fresh net, cold schedule) on exactly the rows the live fit just used, kept OUT of the
                # dynamics (side state saved/restored, separate key) -> live vs cold force vs the true gradient at the current chain positions
                sv_ = (_full(), _BETA_PREV[0], _FRAME_PREV[0], len(CG_RES))
                net0_ = init_net(jax.random.fold_in(jax.random.PRNGKey(9100), len(JF_P))); _FRAME_PREV[0] = None
                pc_, nc_ = joint_fit(net0_, _VX, _VY, _FX, _FV, _FG, m, Lc, jax.random.fold_in(jax.random.PRNGKey(9200), len(JF_P)), args.cold_steps)
                P_FULL[0], _BETA_PREV[0], _FRAME_PREV[0] = sv_[:3]; del CG_RES[sv_[3]:]
                gt_ = np.asarray(grad_logp(x) @ LT)
                def _fq(P_, n_):
                    gs_ = np.asarray(f_grad(P_, n_, x) @ LT)
                    cs_ = np.sum(gs_ * gt_, 1) / (np.linalg.norm(gs_, axis=1) * np.linalg.norm(gt_, axis=1))
                    return np.median(cs_), np.median(np.linalg.norm(gs_ - gt_, axis=1) / np.linalg.norm(gt_, axis=1))
                lc_, lr_ = _fq(params, norm); cc_, cr_ = _fq(pc_, nc_)
                gq_ = lambda P_: dict(P_, net=jax.tree_util.tree_map(jnp.zeros_like, P_["net"]))
                qc_, qr_ = _fq(gq_(pc_), nc_)
                COLDLOG.append((calls, lc_, lr_, cc_, cr_, qc_, qr_))
                print(f"  COLDPROBE calls/chain {calls:.0f}: force at chains (truth-whitened) live cos {lc_:.2f} rel {lr_:.2f} | cold cos {cc_:.2f} rel {cr_:.2f} | cold quad-only cos {qc_:.2f} rel {qr_:.2f}", flush=True)
            nn_steps += args.cold_steps if recold else args.warm_steps; nn_time += time.time() - tf
            return
        # FD-only loss: keep the ACTUAL paid rows too (for the hand-off); the fit itself is unchanged
        xs, vs, ls = np.asarray(x), np.asarray(v), np.asarray(lpq)
        pts = xs[:, None, None, :] + args.h * np.array([1., -1.])[None, :, None, None] * vs[:, None]
        JV_X.append(pts.reshape(-1, d)); JV_Y.append(ls.reshape(-1))
        JF_X.append(np.repeat(xs, args.k, 0)); JF_V.append(vs.reshape(-1, d))
        JF_G.append(np.asarray(g).reshape(-1)); JF_L.append(ls.mean(1).reshape(-1))
        tf = time.time()
        params, ostate, fit_aux = fit(params, ostate, norm, BX, BV, BG, BS, BLP, nvalid, k2)
        fit_aux = np.asarray(fit_aux); jax.block_until_ready(params)
        nn_steps += args.fit_steps; nn_time += time.time() - tf
    norm = (m, jnp.linalg.inv(Lc))
    JV_X, JV_Y, JF_X, JF_V, JF_G, JF_L = [], [], [], [], [], []
    JV_P, JF_P = [], []                           # paid masks (all True unless --adaptk)
    JF_S = []                                     # per measured state: True = its FL level is the k0_free surrogate estimate
    def sur_level(X):
        """frozen surrogate log p at X, shifted onto the paid scale (median residual over the newest in-band paid rows)"""
        VP_ = np.concatenate(JV_P); VX_, VY_ = np.concatenate(JV_X)[VP_], np.concatenate(JV_Y)[VP_]
        ib = -VY_ < band_lim(VY_)
        c = np.median(np.asarray(f_val(params, norm, jnp.asarray(VX_[ib][-8 * N:]))) - VY_[ib][-8 * N:])
        return np.asarray(f_val(params, norm, jnp.asarray(X))) - c
    K_LEVELS = sorted({int(c) for c in args.k_levels.split(",")} | {args.k}, reverse=True)
    KCUR = [args.k if args.k_init < 0 else args.k_init]; KSW = []; KLOG = []; D2LAST = [np.inf]
    KHIST = []                                    # k paid at each measurement                    # (calls/chain, step, k after the decision, smoothed score, upper)
    assert not args.adaptk or (args.loss == "joint" and not args.hybrid_force and args.probe_n > 0
                               and args.stop_check_steps > 0), "--adaptk needs --loss joint --hybrid_force 0 --probe_n --stop_check_steps"
    PREQ = []
    JF_PD = []; JF_FLO = []                        # sec. 131: prequential surrogate directional derivative per paid FD row
    PRE_X, PRE_Y = np.empty((0, d)), np.empty(0)
    if args.pretrain_npz:
        _zp = np.load(args.pretrain_npz); _okp = np.isfinite(_zp["init_Y"])
        PRE_X, PRE_Y = _zp["init_X"][_okp], _zp["init_Y"][_okp]
        if len(PRE_Y) > CAPR // 2:                # keep the newest init rows (later EL2O iterates); half the window stays paid rows
            print(f"pretrain: keeping the newest {CAPR // 2} of {len(PRE_Y)} init rows (window CAPR={CAPR})", flush=True)
            PRE_X, PRE_Y = PRE_X[-(CAPR // 2):], PRE_Y[-(CAPR // 2):]
        print(f"pretrain: {len(PRE_Y)} init (x, log p) rows kept in every exploration fit", flush=True)
    PRE_FX, PRE_FV, PRE_FG = np.empty((0, d)), np.empty((0, d)), np.empty(0)
    if args.pretrain_npz and "init_GX" in _zp.files and len(_zp["init_GX"]):   # 2026-10-22: BFGS FD gradients (already paid)
        _GX, _GG = _zp["init_GX"], _zp["init_GG"]; _ng = max(1, (CAPR // 2) // d)
        if "init_GL" in _zp.files and len(_zp["init_GL"]) == len(_GX) and len(PRE_Y):
            # 2026-10-29 (sec. 161): joint_fit's value trim (log p below the 30% quantile -> weight 0) applied to the init gradients' centres
            # (unknown centre log p -> dropped): the optimiser also paid FD gradients at rejected trial points far down the tails
            # (synthetic: one at log p -947, |grad| 1e5 whitened, wrecked the fit 0.24 -> 2.7e3)
            _kg = np.nan_to_num(_zp["init_GL"], nan=-np.inf) >= np.quantile(PRE_Y, 0.3)
            print(f"pretrain: init gradients kept by the value trim {int(_kg.sum())}/{len(_GX)}", flush=True); _GX, _GG = _GX[_kg], _GG[_kg]
        if len(_GX) > _ng:                                  # uniform subsample of whole gradients (the uniform-history rule)
            _sel = np.sort(np.random.default_rng(args.seed + 8181).choice(len(_GX), _ng, replace=False)); _GX, _GG = _GX[_sel], _GG[_sel]
        PRE_FX = np.repeat(_GX, d, 0); PRE_FV = np.tile(np.eye(d), (len(_GX), 1)); PRE_FG = _GG.reshape(-1)
        print(f"pretrain: {len(_GX)} BFGS FD gradients -> {len(PRE_FG)} derivative rows kept in every exploration fit", flush=True)
    if args.pretrain_npz and "init_FX" in _zp.files and len(_zp["init_FX"]):   # 2026-10-25: directional FD rows paid by an earlier
        _FX, _FV, _FG = _zp["init_FX"], _zp["init_FV"], _zp["init_FG"]         # exploration phase (resumed stage)
        _nf = max(0, CAPR // 2 - len(PRE_FG))
        if len(_FG) > _nf:                                  # uniform subsample (the uniform-history rule)
            _sel = np.sort(np.random.default_rng(args.seed + 8282).choice(len(_FG), _nf, replace=False)); _FX, _FV, _FG = _FX[_sel], _FV[_sel], _FG[_sel]
        PRE_FX, PRE_FV, PRE_FG = np.concatenate([PRE_FX, _FX]), np.concatenate([PRE_FV, _FV]), np.concatenate([PRE_FG, _FG])
        print(f"pretrain: {len(_FG)} earlier-phase directional FD rows kept in every exploration fit", flush=True)
    LAST_FD = [None]

    def hybrid(g_y, Lc_):
        """surrogate force corrected in the measured subspace: g + Q (Q^T Q)^-1 (d - Q^T g), Q = y-space dirs"""
        Vx, Dm = LAST_FD[0]
        Q = np.asarray(Vx) @ np.linalg.inv(np.asarray(Lc_)).T                 # (N,k,d): y = Lc^-1 x directions
        G = np.asarray(g_y)
        r = Dm - np.einsum("nkd,nd->nk", Q, G)
        coef = np.linalg.solve(np.einsum("nkd,njd->nkj", Q, Q), np.nan_to_num(r)[..., None])[..., 0]
        # 2026-10-27: a chain whose measured FD is non-finite (true log p -inf in the stencil) keeps the surrogate force;
        # before, its NaN force made every LAPS step "not ok" -> the SHARED eps halved each step and froze all 64 chains
        coef = np.where(np.isfinite(r).all(1, keepdims=True), coef, 0.0)
        return jnp.asarray(G + np.einsum("nk,nkd->nd", coef, Q))
    from scipy.stats import chi2 as _chi2
    _mixrng = np.random.default_rng(args.seed + 5151)            # replay_mix sampling (no effect on anything else)
    jnet = init_net(jax.random.PRNGKey(4100)) if args.loss == "joint" else None
    nn_steps, nn_time = 0, 0.0
    key, kk = jax.random.split(key)
    do_measure(X0, kk)
    sur = (params, norm)

lp, g, c0 = gy(y, pre, sur); calls += c0
hist = []                                      # x-space states for mass matrix
BIAS_KEYS = ["eq_sur", "eq_sur_nz", "eq_true", "eq_true_nz", "eev_test_sur", "eev_test_true", "n_nan"]
log = {k: [] for k in ["step", "calls", "nlp_med", "nlp_ks", "kappa_M", "frob_M",
                        "eps", "sur_err_true", "sur_cos_true", "sur_err_ens", "l_val", "l_dir",
                        "Lmom", "eev_med", "eev_p90", "w_out", "fd_res", "eevpd_var", "equi"] + BIAS_KEYS}
step_ex, gy_ex = build_step("exact")            # evaluation only (diag_bias)
def equi_stats(y_, g_):
    """LAPS diagonal equipartition bias mean_i (1 - <-y_i g_i>)^2 and its Monte-Carlo noise mean_i Var(y_i g_i)/N"""
    P_ = -np.asarray(y_) * np.asarray(g_)
    return float(np.mean((1.0 - P_.mean(0)) ** 2)), float(np.mean(P_.var(0, ddof=1)) / len(P_))
n_nan = 0
def save():
    final = np.concatenate(hist[-args.nsteps // 4:])       # last quarter, pooled
    np.savez(args.out, **{k: np.array(v) for k, v in log.items()},
             **({"hist": np.array(hist, np.float32), "hist_calls": np.array(hist_calls), "hist_time": np.array(hist_time)} if args.save_hist else {}),
             force_cos=np.array(force_cos), force_rel=np.array(force_rel), force_calls=np.array(force_calls), force_eps=np.array(force_eps),
             **({"err_E": np.array(ERRG["E"]), "err_G": np.array(ERRG["G"]), "err_calls": np.array(ERRG["calls"]),
                 "err_k": np.array(ERRG["k"])} if args.errgeom else {}),
             snaplog=np.array(SNAPLOG), meas_x=np.concatenate(JF_X)[::args.k] if globals().get("JF_X") else np.empty((0, d)),
             final_x=final[::4], nlp_true=NLP_TRUE, x_true=XTRUE, M=np.asarray(M), SIG=np.asarray(SIG),
             args=str(vars(args)))
held_y, held_u = [], []
hist_calls = []; hist_time = []
arr_step = arr_calls = None
from scipy.stats import chi2 as _chi2, norm as _norm
def band_lim(VY):
    """-log p limit of the in-band set from the paid values VY (time-ordered; NaN = unpaid) -- see --explore_band"""
    if args.explore_band == "med":
        vy = VY[np.isfinite(VY)]; vy = vy[-max(1, len(vy) // 4):]
        return float(np.median(-vy)) + _chi2.ppf(0.9999, d) / 2
    return -np.nanmax(VY) + _chi2.ppf(0.9999, d) / 2
def band_states():
    """in-box measured states inside the chi2_d band of the best paid value (= the hand-off rule)"""
    VY = np.concatenate(JV_Y); FX = np.concatenate(JF_X); FL = np.concatenate(JF_L)
    lim = band_lim(VY)
    ok = (-FL < lim) & inbox(FX)
    return len(np.unique(FX[ok], axis=0))
force_cos, force_rel, force_calls, force_eps = [], [], [], []
stop_hist = []                                   # (calls/chain, D2, streak, D5)
RS_STATE = {"n": 0, "nl": -1, "d2": [], "fired": None}
EQ_STATE = {"nl": -1, "fired": None}                          # 2026-11-13 equivalence stop (--equiv_stop)      # 2026-11-02 rolling stop (--rolling_stop)

def cheap_diag(W=20, B=200):
    """sec. 131 retraining-free hand-off diagnostics over the last W measurements (no fit, no calls):
    preq: pooled prequential relative FD error sqrt(sum (pd-g)^2 / sum g^2) (+- chain bootstrap) and the same for the
    previous window; eqT / eqS: max |t| of diag(M_hat)+1 with M_hat = mean(z g u^T) mean(u u^T)^-1 using the TRUE FD
    g / the prequential SURROGATE pd, frame = the previous window's states (sec. 130); Bonferroni z_crit."""
    per = N * args.k; nm = len(JF_PD)
    if nm < 2 * W: return None
    FX_ = np.concatenate(JF_X[-2 * W:]); FV_ = np.concatenate(JF_V[-2 * W:]); FG_ = np.concatenate(JF_G[-2 * W:])
    PD_ = np.concatenate(JF_PD[-2 * W:]); ch_ = np.tile(np.repeat(np.arange(N), args.k), 2 * W)
    old, new = slice(0, W * per), slice(W * per, 2 * W * per)
    So = FX_[old][np.isfinite(FG_[old])]; m_ = So.mean(0); ev, Q = np.linalg.eigh(_rridge(np.cov(So.T), 1e-12))
    X_, V_, G_, P_, c_ = FX_[new], FV_[new], FG_[new], PD_[new], ch_[new]
    ok = np.isfinite(G_) & np.isfinite(P_); X_, V_, G_, P_, c_ = X_[ok], V_[ok], G_[ok], P_[ok], c_[ok]
    Z_ = (X_ - m_) @ Q / np.sqrt(ev); U_ = (V_ @ Q) / np.sqrt(ev)
    Gp, Pp, cp = FG_[old], PD_[old], ch_[old]; okp = np.isfinite(Gp) & np.isfinite(Pp)
    rng_ = np.random.default_rng(len(JF_PD)); groups = [np.where(c_ == c)[0] for c in range(N)]
    def stats(ix):
        A = (Z_[ix] * G_[ix, None]).T @ U_[ix] / len(ix); Ap = (Z_[ix] * P_[ix, None]).T @ U_[ix] / len(ix)
        # 2026-11-02: pinv, not inv -- with FD legs only in the cosmology subspace (nuisance gradients by JAX, nuis_fd 1) U has
        # rank <= len(cosmo_idx) < d and u u^T is exactly singular (Omega_k d=13 crashed here). Identical when invertible;
        # eqT/eqS are diagnostics only (the stop rule uses preq).
        Ui = np.linalg.pinv(U_[ix].T @ U_[ix] / len(ix))
        r = np.sqrt(np.sum((P_[ix] - G_[ix]) ** 2) / np.sum(G_[ix] ** 2))
        return np.diag(A @ Ui) + 1, np.diag(Ap @ Ui) + 1, r
    eT, eS, r0 = stats(np.arange(len(G_)))
    bs = [stats(np.concatenate([groups[c] for c in rng_.integers(0, N, N)])) for _ in range(B)]
    seT = np.std([b[0] for b in bs], 0) + 1e-12; seS = np.std([b[1] for b in bs], 0) + 1e-12; ser = np.std([b[2] for b in bs])
    rprev = np.sqrt(np.sum((Pp[okp] - Gp[okp]) ** 2) / np.sum(Gp[okp] ** 2))
    zc = _norm.ppf(1 - 0.05 / (2 * d))
    return dict(preq=r0, preq_se=ser, preq_prev=rprev, eqT=float(np.max(np.abs(eT / seT))), eqS=float(np.max(np.abs(eS / seS))),
                eqT_rms=float(np.sqrt(np.mean((eT / seT) ** 2))), eqS_rms=float(np.sqrt(np.mean((eS / seS) ** 2))), zc=zc)

def doubling_diag(B=200):
    """2026-10-25 doubling-lag convergence diagnostics (paid rows only, no calls, no fit).  Window A = the last quarter of the
    measurements, H = the second quarter (scale-free: lag t/2, no window constant; a slow power-law approach is invisible to adjacent
    windows -- the sec. 132 preq test stopped pocorosen at its first check while the width kept growing for 10x longer).
    g  = mean over A's principal axes of log(sd_A / sd_H): width growth of the population over the last doubling (coverage);
    dq = prequential rel FD error in H minus in A (> 0 = force learning, < 0 = degradation).  SEs: chain bootstrap (A, H independent)."""
    t = len(JF_X); a0, h0, h1 = 3 * t // 4, t // 4, t // 2
    if h1 - h0 < 2 or len(JF_PD) < t: return None
    def st(a, b): return np.concatenate(JF_X[a:b])[::args.k]
    A, H = st(a0, t), st(h0, h1); chA, chH = np.tile(np.arange(N), t - a0), np.tile(np.arange(N), h1 - h0)
    okA, okH = np.isfinite(A).all(1), np.isfinite(H).all(1)
    ev_, Q_ = np.linalg.eigh(_rridge(np.cov(A[okA].T), 1e-12))
    GA, PA = np.concatenate(JF_G[a0:t]), np.concatenate(JF_PD[a0:t]); GH, PH = np.concatenate(JF_G[h0:h1]), np.concatenate(JF_PD[h0:h1])
    rcA, rcH = np.tile(np.repeat(np.arange(N), args.k), t - a0), np.tile(np.repeat(np.arange(N), args.k), h1 - h0)
    gA, gH = [np.where((chA == c) & okA)[0] for c in range(N)], [np.where((chH == c) & okH)[0] for c in range(N)]
    rA, rH = [np.where(rcA == c)[0] for c in range(N)], [np.where(rcH == c)[0] for c in range(N)]
    def pq(G_, P_):
        o_ = np.isfinite(G_) & np.isfinite(P_); return np.sqrt(np.sum((P_ - G_)[o_] ** 2) / max(np.sum(G_[o_] ** 2), 1e-300))
    def one(ca, chh):
        ia = np.concatenate([gA[c] for c in ca]); ih = np.concatenate([gH[c] for c in chh])
        g_ = np.mean(np.log((A[ia] @ Q_).std(0) / (H[ih] @ Q_).std(0)))
        ja = np.concatenate([rA[c] for c in ca]); jh = np.concatenate([rH[c] for c in chh])
        return g_, pq(GH[jh], PH[jh]) - pq(GA[ja], PA[ja])
    g0, dq0 = one(np.arange(N), np.arange(N)); rng_ = np.random.default_rng(t)
    bs = np.array([one(rng_.integers(0, N, N), rng_.integers(0, N, N)) for _ in range(B)])
    return dict(g=g0, g_se=float(bs[:, 0].std()), dq=dq0, dq_se=float(bs[:, 1].std()), qA=pq(GA, PA), qH=pq(GH, PH))

def plateau_diag(t, W, B=200):
    """2026-10-27 --stop_rule plateau: prequential RMS FD error q (surrogate BEFORE each refit vs the newly paid FDs) over the last
    W measurements (A) vs the previous W (H); W = ceil(P / (N k)) measurements, P = 1 + d + d(d+1)/2 = what their paid derivative rows
    can determine of the quadratic baseline.  Returns Delta = q_H - q_A (> 0 = still learning) and its chain-bootstrap SE."""
    def q_(G_, P_):
        o_ = np.isfinite(G_) & np.isfinite(P_)
        return np.sqrt(np.sum((P_ - G_)[o_] ** 2) / max(np.sum(G_[o_] ** 2), 1e-300)) if o_.any() else np.nan
    GA, PA = np.stack(JF_G[t - W:t]).reshape(W, N, -1), np.stack(JF_PD[t - W:t]).reshape(W, N, -1)
    GH, PH = np.stack(JF_G[t - 2 * W:t - W]).reshape(W, N, -1), np.stack(JF_PD[t - 2 * W:t - W]).reshape(W, N, -1)
    one = lambda ca, ch: q_(GH[:, ch], PH[:, ch]) - q_(GA[:, ca], PA[:, ca])
    rng_ = np.random.default_rng(t)
    bs = [one(rng_.integers(0, N, N), rng_.integers(0, N, N)) for _ in range(B)]
    qf = 0.0
    if args.stop_rule == "plateau" and len(JF_FLO) >= t:      # numerical floor over window A (ridge-bias prediction shift)
        FA = np.stack(JF_FLO[t - W:t]).ravel(); GAr = GA.ravel(); o_ = np.isfinite(FA) & np.isfinite(GAr)
        qf = float(np.sqrt(np.sum(FA[o_] ** 2) / max(np.sum(GAr[o_] ** 2), 1e-300))) if o_.any() else 0.0
    return float(one(np.arange(N), np.arange(N))), float(np.nanstd(bs)), q_(GA, PA), qf

def expansion_diag(t, B=100, a=0):
    """one-sided spatial-progress safeguard: width growth g over the last DOUBLING (last vs second quarter of the measured states, principal
    axes of the recent window, chain bootstrap).  Only a SIGNIFICANT expansion (g - 2 se > 0) blocks the stop -- no equivalence tolerance.
    It cannot see regions no chain has visited (no global-coverage guarantee)."""
    n_ = t - a; a0, h0, h1 = a + 3 * n_ // 4, a + n_ // 4, a + n_ // 2      # a > 0: only measurements since index a (anneal rung)
    if h1 - h0 < 2: return np.nan, np.nan
    XA = np.stack([x_[::args.k] for x_ in JF_X[a0:t]]); XH = np.stack([x_[::args.k] for x_ in JF_X[h0:h1]])
    ev_, Q_ = np.linalg.eigh(_rridge(np.cov(XA.reshape(-1, d).T), 1e-12))
    gw = lambda ca, ch: np.mean(np.log((XA[:, ca].reshape(-1, d) @ Q_).std(0) / (XH[:, ch].reshape(-1, d) @ Q_).std(0)))
    rng_ = np.random.default_rng(t + 1)
    return float(gw(np.arange(N), np.arange(N))), float(np.std([gw(rng_.integers(0, N, N), rng_.integers(0, N, N)) for _ in range(B)]))

def rung_D2(a):
    """--anneal_guard: stop_D2 restricted to the measurements since index a (the current temperature rung)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        FL = np.nanmean(np.concatenate(JF_L[a:]).reshape(-1, N, args.k), 2) if len(JF_L) > a else np.zeros((0, N))
    if len(FL) < 50:
        return np.inf
    w1, w2 = -FL[-50:-25].ravel(), -FL[-25:].ravel(); w1, w2 = w1[np.isfinite(w1)], w2[np.isfinite(w2)]
    if len(w1) < N or len(w2) < N:
        return np.inf
    return float(abs(np.median(w2) - np.median(w1)) / max(np.subtract(*np.percentile(np.r_[w1, w2], [75, 25])), 1e-12))

def cess_dbeta():
    """--anneal_guard: inverse-temperature step with conditional ESS/N = 1/2 for weights p^dbeta under a lognormal model,
    exp(-dbeta^2 Var log p) = 1/2 -> dbeta = sqrt(ln2 / Var log p); Var from the PAID true values of the last 25 measurements"""
    v_ = np.concatenate(JF_TV[-25:]); v_ = v_[np.isfinite(v_)]
    return float(np.sqrt(np.log(2) / max(np.var(v_), 1e-12))) if len(v_) > 2 else np.inf

def ess_dbeta(sign, cap):
    """--anneal_sched smc: |dbeta| <= cap with ESS/N of w = exp(sign * dbeta * l) equal to 1/2 (l = last paid per-chain log p);
    returns (dbeta, ESS/N at it, weights)"""
    l_ = np.asarray(JF_TV[-1], float); ok_ = np.isfinite(l_)
    if ok_.sum() < 2:
        return cap, np.nan, None
    def ew(db):
        a_ = np.where(ok_, sign * db * np.where(ok_, l_, 0.0), -np.inf); w_ = np.exp(a_ - a_.max()); return w_, w_.sum() ** 2 / (len(w_) * (w_ ** 2).sum())
    if ew(cap)[1] >= 0.5:
        w_, e_ = ew(cap); return cap, e_, w_
    lo_, hi_ = 0.0, cap
    for _ in range(60):
        mid_ = 0.5 * (lo_ + hi_); lo_, hi_ = (mid_, hi_) if ew(mid_)[1] >= 0.5 else (lo_, mid_)
    w_, e_ = ew(lo_); return lo_, e_, w_

def systematic(w_, rng_):
    c_ = np.cumsum(w_ / w_.sum()); return np.minimum(np.searchsorted(c_, (rng_.random() + np.arange(len(w_))) / len(w_)), len(w_) - 1)

def inband_states_mask():
    """per-STATE in-band mask on the FD rows (a state's k rows stay together): the state's mean paid
    log p within the chi2_d(0.9999)/2 band of the best paid value, and in the prior box"""
    VY = np.concatenate(JV_Y); FX = np.concatenate(JF_X); FL = np.concatenate(JF_L)
    lim = band_lim(VY)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st = np.nanmean(FL.reshape(-1, args.k), 1)              # mean over the state's PAID rows (NaN: none paid)
        ok_s = (-st < lim) & inbox(FX[::args.k])                # NaN compares False -> unpaid states out of band
    return np.repeat(ok_s, args.k) & np.concatenate(JF_P), lim

def stop_D2():
    """shift of the median paid -log p of measured states between the last two 25-measurement windows"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        FL = np.nanmean(np.concatenate(JF_L).reshape(-1, N, args.k), 2)   # (measurements, chains); NaN: k_t = 0
    if len(FL) < 50:
        return np.inf
    w1, w2 = -FL[-50:-25].ravel(), -FL[-25:].ravel(); w1, w2 = w1[np.isfinite(w1)], w2[np.isfinite(w2)]
    if len(w1) < N or len(w2) < N:                # under one measurement's worth of paid states in a window
        return np.inf
    iqr = np.subtract(*np.percentile(np.r_[w1, w2], [75, 25]))
    return float(abs(np.median(w2) - np.median(w1)) / max(iqr, 1e-12))

def stop_D2_sur():
    """k0_free: D2 on the CURRENT (frozen) surrogate's -log p at the states of the last 50 measurements (no calls)"""
    X_ = np.concatenate(JF_X)[::args.k]
    if len(X_) < 50 * N:
        return np.inf
    e = -np.asarray(f_val(params, norm, jnp.asarray(X_[-50 * N:])))
    w1, w2 = e[:25 * N], e[25 * N:]
    iqr = np.subtract(*np.percentile(e, [75, 25]))
    return float(abs(np.median(w2) - np.median(w1)) / max(iqr, 1e-12))
K0CHECK = []
def k0_final_check(x):
    """k0_free stop gate: N counted value calls at the final states; the surrogate residual level there vs on the newest
    paid in-band value rows.  Returns (pass, stat, sd)"""
    global calls
    lt = np.asarray(logp(jnp.asarray(x))); calls += 1
    ls = np.asarray(f_val(params, norm, jnp.asarray(x)))
    VP_ = np.concatenate(JV_P); VX_, VY_ = np.concatenate(JV_X)[VP_], np.concatenate(JV_Y)[VP_]
    lim = band_lim(VY_); ib = -VY_ < lim
    VX_, VY_ = VX_[ib][-8 * N:], VY_[ib][-8 * N:]
    c = np.median(np.asarray(f_val(params, norm, jnp.asarray(VX_))) - VY_)
    r = ls - lt; iqr = np.subtract(*np.percentile(-lt, [75, 25]))
    stat = float(abs(np.median(r) - c) / max(iqr, 1e-12)); sd = float(np.std(r - c))
    K0CHECK.append((calls, stat, sd, float(np.median(-lt))))
    return stat < args.d2_thr, stat, sd

def stop_D5(net_off=None):
    """held-out-chain cross-validation of the hand-off surrogate on the PAID directional derivatives:
    cold fit (run_real hand-off spec) on 3/4 of the chains' in-band rows, median relative error of the
    predicted k directional derivatives at the held-out quarter's in-band states"""
    import surrogate as S_
    VX, VY = np.concatenate(JV_X), np.concatenate(JV_Y)
    FX, FV, FG = np.concatenate(JF_X), np.concatenate(JF_V), np.concatenate(JF_G)
    bf, lim = inband_states_mask(); bv = (-VY < lim) & inbox(VX) & np.concatenate(JV_P)
    nF, nV = len(FG), len(VY)
    f_chain = (np.arange(nF) % (N * args.k)) // args.k; v_chain = (np.arange(nV) % (N * 2 * args.k)) // (2 * args.k)
    S = np.unique(FX[bf], axis=0)                 # in-band states (== FX[bf][::k] when every row is paid)
    xm_ = VX[bv][np.argmax(VY[bv])]; Lc_ = np.linalg.cholesky(_rridge(np.cov(S.T), 1e-12)); Li_ = np.linalg.inv(Lc_)
    spec = S_.SurrogateSpec(model="mlp", mlp_quad_mean=True, mlp_quad_diag=False, mlp_width=128, mlp_depth=args.d5_depth,
                            mlp_act="silu", mlp_steps=args.d5_steps, mlp_steps_warm=300, mlp_batch=1024,
                            trim_q=0.3, max_points=16384, buffer_blocks=64, seed=0, mlp_ens=args.d5_ens,
                            quad_fd=args.quad_fd, net_off=args.net_off if net_off is None else net_off)
    phi_, m_, np_ = S_.make_feature_fn(spec, d)
    tv, tf = bv & (v_chain % 4 != 0), bf & (f_chain % 4 != 0)
    if len(PRE_Y):                                # init rows (in band) join every training fold, as in the hand-off
        bp_ = (-PRE_Y < lim) & inbox(PRE_X)
        VX, VY = np.concatenate([VX, PRE_X]), np.concatenate([VY, PRE_Y]); tv = np.concatenate([tv, bp_])
    if args.d5_anchor:                            # residual vs q: the fitted quadratic is a correction to EL2O's q
        assert args.quad_npz, "--d5_anchor needs --quad_npz"
        VY = VY - logq_np(VX); FG = FG - dlogq_np(FX, FV)
    sf, _, _ = S_.fit_surrogate(spec, phi_, m_, np_, jnp.asarray((VX[tv] - xm_) @ Li_.T), jnp.asarray(VY[tv]),
                                jnp.asarray((FX[tf] - xm_) @ Li_.T), jnp.asarray(FV[tf] @ Li_.T), jnp.asarray(FG[tf]),
                                warm=None, keep=jnp.ones(int(tv.sum())))
    ho = bf & (f_chain % 4 == 0)
    gz = np.asarray(jax.vmap(jax.grad(lambda q: sf.value(q)))(jnp.asarray((FX[ho] - xm_) @ Li_.T))) @ Li_
    P_ = np.einsum("nd,nd->n", FV[ho], gz); G_ = FG[ho]
    if args.d5_anchor:                            # compare FULL directional derivatives (q part added back)
        dq_ = dlogq_np(FX[ho], FV[ho]); P_, G_ = P_ + dq_, G_ + dq_
    st_ = np.nonzero(ho)[0] // args.k             # per held-out STATE over its paid directions
    _, inv_ = np.unique(st_, return_inverse=True)
    D5_REL[0] = np.sqrt(np.bincount(inv_, (P_ - G_) ** 2) / np.bincount(inv_, G_ ** 2))
    return float(np.median(D5_REL[0]))
next_check, d2_streak = args.stop_check, 0
D5_REL, D5_TIME = [None], []
D5_SEEN = []

# ---------------- held-out FD probes (evaluation only) ----------------
PROBE = dict(X=None, V=None, G=None, mean=None, age=0, need=True, imeas=0)
PROBELOG, probe_calls = [], 0
_prng = np.random.default_rng(args.seed + 7771)
def pooled_rel(E, G):                             # sqrt(sum e^2 / sum g^2): ratio of means, robust to small v.g
    return float(np.sqrt(np.sum(E ** 2) / np.sum(G ** 2)))
def probe_draw(x):
    """probe_n distinct chains at the CURRENT (off-measurement) step, one random y-space unit direction each"""
    global probe_calls
    n_ = _prng.choice(N, args.probe_n, replace=args.probe_n > N)
    q = _prng.normal(size=(args.probe_n, d)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    X_ = np.asarray(x)[n_]; V_ = q @ np.asarray(Lc).T
    G_ = (np.asarray(logp(jnp.asarray(X_ + args.h * V_))) - np.asarray(logp(jnp.asarray(X_ - args.h * V_)))) / (2 * args.h)
    probe_calls += 2 * args.probe_n
    PROBE.update(X=X_, V=V_, G=G_, mean=np.asarray(x).mean(0), age=0, need=False)
PAIRLOG = []                                      # (calls/chain, I, lo, hi, exact I, score new, exact new, s)
VAL0LOG = []                                      # k=0: (calls/chain, sigma_delta of the current surrogate, 5%, 95%)
def resid_sd(Y, X, sp):
    """per-chain (sum delta, sum delta^2, n) of the value residual delta = log p - surrogate on fresh paid values"""
    dl = Y - np.asarray(f_val(*sp, jnp.asarray(X.reshape(-1, d)))).reshape(Y.shape)
    return dl.reshape(N, -1)
def pooled_sd(D, idx=None):                       # centred: a constant offset never reaches the MH ratio
    D = D if idx is None else D[idx]
    return np.sqrt(np.maximum(np.mean(D ** 2, axis=(-2, -1)) - np.mean(D, axis=(-2, -1)) ** 2, 0))
def pair_eval(x, v, g, lv=None):
    """old = SNAPS[-2] (through batch t-2), new = SNAPS[-1] (through t-1), scored on batch t (paid, unseen by both)"""
    if v.shape[1] == 0:
        return
    tq = time.time(); X_ = jnp.asarray(x)
    eo = ((np.einsum("nkd,nd->nk", v, np.asarray(f_grad(*SNAPS[-2], X_))) - g) ** 2).sum(1)    # per chain
    en = ((np.einsum("nkd,nd->nk", v, np.asarray(f_grad(*SNAPS[-1], X_))) - g) ** 2).sum(1)
    G2 = (g ** 2).sum(1)
    I = (eo.sum() - en.sum()) / G2.sum()
    bi = _prng.integers(0, N, (400, N))
    bI = (eo[bi].sum(1) - en[bi].sum(1)) / G2[bi].sum(1)
    tq = time.time() - tq
    Ly = np.asarray(Lc); gt = np.asarray(grad_logp(X_)) @ Ly
    eto = ((np.asarray(f_grad(*SNAPS[-2], X_)) @ Ly - gt) ** 2).sum(1); etn = ((np.asarray(f_grad(*SNAPS[-1], X_)) @ Ly - gt) ** 2).sum(1)
    pts = x[:, None, None, :] + args.h * np.array([1., -1.])[None, :, None, None] * v[:, None]   # (N,2,k,d)
    Do, Dn = resid_sd(lv, pts, SNAPS[-2]), resid_sd(lv, pts, SNAPS[-1])
    so, sn_ = pooled_sd(Do), pooled_sd(Dn); bs = pooled_sd(Do[bi]) - pooled_sd(Dn[bi])          # chain bootstrap
    kp = KHIST[-1] if KHIST else args.k
    PAIRLOG.append((calls, I, *np.percentile(bI, [5, 95]), (eto.sum() - etn.sum()) / (gt ** 2).sum(),
                    np.sqrt(en.sum() / G2.sum()), np.sqrt(etn.sum() / (gt ** 2).sum()), tq,
                    kp, 2 * kp * N, so - sn_, np.std(bs), sn_))   # cols 8-12: k valued, its FD calls, d sigma, sd, sigma new
from scipy.stats import norm as _norm
def dlnalpha_dsigma(sg):                          # -d ln alpha_f / d sigma,  alpha_f = 2 Phi(-sigma / sqrt 2)
    u = max(sg, 1e-12) / np.sqrt(2); return float(_norm.pdf(u) / np.sqrt(2) / max(_norm.cdf(-u), 1e-300))
ECONLOG = []                                      # (calls/chain, k, r per FD call, se, sigma, b_lo, b_hi, decision k)
def econ_control():
    """b = B * (-d ln alpha_f/d sigma) * (d sigma per FD call): down if b_hi < 1, up if b_lo > 1; k=0 safety: restart
    when sigma_delta (free, D2 values) or the absolute probe error rises significantly above its level at the switch"""
    lvl = K_LEVELS.index(KCUR[0]); since = len(KHIST) - (int(KLOG[-1][1]) if KLOG else 0); new = KCUR[0]
    if KCUR[0] == 0:
        ref = KLOG[-1] if KLOG else None
        if ref is not None and len(VAL0LOG) >= 3 and ref[3] == ref[3]:
            V = np.array(VAL0LOG[-3:]); P_ = np.array(PROBELOG[-3:]) if len(PROBELOG) >= 3 else None
            if V[:, 2].mean() > ref[4] or (P_ is not None and np.exp(np.log(P_[:, 4]).mean()) > ref[5]):
                new = K_LEVELS[lvl - 1]
        dec = (np.nan, np.nan, np.nan, np.nan, np.nan)
    else:
        A = np.array([r for r in PAIRLOG if r[8] == KCUR[0]][-args.econ_win:]) if PAIRLOG else np.empty((0, 13))
        if len(A) < args.econ_win or since < args.econ_win + 1:
            return
        r = A[:, 10].sum() / A[:, 9].sum(); se = np.sqrt((A[:, 11] ** 2).sum()) / A[:, 9].sum()
        sg = A[-1, 12]; F = args.econ_budget * dlnalpha_dsigma(sg)
        b_lo, b_hi = F * (r - 1.645 * se), F * (r + 1.645 * se)
        if b_hi < 1 and lvl < len(K_LEVELS) - 1:
            new = K_LEVELS[lvl + 1]
        elif b_lo > 1 and lvl > 0:
            new = K_LEVELS[lvl - 1]
        dec = (r, se, sg, b_lo, b_hi)
    ECONLOG.append((calls, KCUR[0], *dec, new))
    if new != KCUR[0]:
        # reference levels for the k=0 safety: upper sigma_delta (5-95% of the last pair) and upper probe error
        sg_hi = (PAIRLOG[-1][12] + 1.645 * PAIRLOG[-1][11]) if PAIRLOG else np.nan
        pr_hi = np.exp(np.log(np.array(PROBELOG[-3:])[:, 5]).mean()) if len(PROBELOG) >= 3 else np.inf
        print(f"  ECON k {KCUR[0]} -> {new} at calls/chain {calls:.0f}: r {dec[0]:.3g}/FD call +- {dec[1]:.2g}, sigma_delta "
              f"{dec[2]:.4g}, benefit/cost [{dec[3]:.3g}, {dec[4]:.3g}]" if KCUR[0] else
              f"  ECON k 0 -> {new} at calls/chain {calls:.0f}: RESTART (sigma_delta or probe error rose above the switch level)", flush=True)
        KCUR[0] = new
        KLOG.append((calls, len(KHIST), new, sg_hi if new == 0 else np.nan, sg_hi, pr_hi))
def k_control():
    """smoothed probe error -> k_t: up fast when error rises (new regions), down only when confidently low"""
    L_ = np.array(PROBELOG)[-args.k_smooth:]
    S_, U_ = np.exp(np.log(L_[:, 3]).mean()), np.exp(np.log(L_[:, 5]).mean())
    lvl = K_LEVELS.index(KCUR[0]); since = len(PROBELOG) - (KLOG[-1][5] if KLOG else 0)
    new = KCUR[0]
    if since >= args.k_dwell_up and lvl > 0 and (S_ > args.k_thr or PROBELOG[-1][4] > args.k_thr):
        new = K_LEVELS[lvl - 1]
    elif since >= args.k_dwell_down and len(L_) == args.k_smooth and lvl < len(K_LEVELS) - 1 and U_ < args.k_thr \
            and (not args.k_arrival_guard or np.isfinite(D2LAST[0])):
        new = K_LEVELS[lvl + 1]
    if new != KCUR[0]:
        print(f"  K-CONTROL calls/chain {calls:.0f}: k {KCUR[0]} -> {new}  (smoothed probe {S_:.3f}, upper {U_:.3f}, "
              f"latest lower {PROBELOG[-1][4]:.3f})", flush=True)
        KCUR[0] = new
        KLOG.append((calls, len(hist), new, S_, U_, len(PROBELOG)))
def probe_eval(x):
    """score the current exploration surrogate on the probe set; truth references are evaluation-only"""
    tq = time.time()
    P_ = np.einsum("nd,nd->n", PROBE["V"], np.asarray(f_grad(params, norm, jnp.asarray(PROBE["X"]))))
    E_, G_ = P_ - PROBE["G"], PROBE["G"]
    sc = pooled_rel(E_, G_)
    bi = _prng.integers(0, len(G_), (400, len(G_)))
    bs = np.sqrt(np.sum(E_[bi] ** 2, 1) / np.sum(G_[bi] ** 2, 1))
    sc8 = pooled_rel(E_[:8], G_[:8])                       # half budget, same draws
    tq = time.time() - tq
    Ly = np.asarray(Lc)
    def full_err(X_):                                       # exact y-space force error, pooled over states
        gt = np.asarray(grad_logp(jnp.asarray(X_))) @ Ly; gs = np.asarray(f_grad(params, norm, jnp.asarray(X_))) @ Ly
        return pooled_rel(gs - gt, gt), float(np.median(np.linalg.norm(gs - gt, axis=1) / np.linalg.norm(gt, axis=1)))
    tp, _ = full_err(PROBE["X"]); te, te_med = full_err(x)
    PROBELOG.append((calls, PROBE["imeas"], PROBE["age"], sc, *np.percentile(bs, [5, 95]), sc8, tp, te, te_med, tq))

@jax.jit
def force_check(gy_sur, x, Lc):                  # analytic gradient: evaluation only, never charged
    gt = grad_logp(x) @ Lc
    cs = jnp.sum(gy_sur * gt, -1) / (jnp.linalg.norm(gy_sur, axis=-1) * jnp.linalg.norm(gt, axis=-1))
    return cs, jnp.linalg.norm(gy_sur - gt, axis=-1) / jnp.linalg.norm(gt, axis=-1)
PH = args.place_h or args.meas_every or 5
MEAS = [args.meas_every or 5, 0]                  # [current measurement interval in steps, step of the last measurement]
SNAPS, SNAPLOG = [], []                           # frozen surrogates; (calls, lag, cos_med, rel_med, frac cos<.5)
if method == "sparse" and args.preq_pair:
    SNAPS.append(sur)                             # the initial surrogate (pretrain rows + first batch) enters the pairs
if method == "sparse" and args.probe_n:           # BEFORE exploration: probes at the start ensemble, exact over truth draws
    probe_draw(X0); probe_eval(X0)
    _XF = jnp.asarray(XTRUE[:5000]); _gs = np.asarray(f_grad(params, norm, _XF) @ SIG_H); _gt = np.asarray(grad_logp(_XF) @ SIG_H)
    _r = np.linalg.norm(_gs - _gt, axis=1) / np.linalg.norm(_gt, axis=1)
    print(f"INIT surrogate (k_init {KCUR[0]}): probe score {PROBELOG[-1][3]:.4g} [90% {PROBELOG[-1][4]:.4g}, {PROBELOG[-1][5]:.4g}] "
          f"exact@probe states {PROBELOG[-1][7]:.4g}; exact over 5000 posterior draws: pooled "
          f"{np.sqrt(np.sum((_gs - _gt) ** 2) / np.sum(_gt ** 2)):.4g} rel med {np.median(_r):.4g} "
          f"p95 {np.percentile(_r, 95):.4g}; probe calls {probe_calls}", flush=True)
if args.placement != "chain":
    assert not args.hybrid_force, "hybrid force needs FDs at the chain positions: use --hybrid_force 0"

def place(x, y, u, g, lp, eps, Lmom, key):
    """measured locations (x-space, (N,d)) from the current ensemble; never charged (surrogate-only forecast)"""
    if args.placement == "chain" or sur is None:
        return x
    D_ = eps * PH                                 # distance travelled (unit speed in y) before the next refit
    k1, k2, k3 = jax.random.split(key, 3)
    if args.placement == "jitter":
        ys = y + D_ * jax.random.normal(k1, y.shape) / np.sqrt(d)
    elif args.placement == "ahead":
        tau = jax.random.uniform(k1, (N, 1))
        ys = y + tau * D_ * u + 0.3 * D_ * jax.random.normal(k2, y.shape) / np.sqrt(d)
    else:                                         # forecast paths under the CURRENT surrogate (free)
        yy, uu, gg, ll, path = y, u, g, lp, []
        for j in range(PH):
            k3, kj = jax.random.split(k3)
            yy, uu, gg, ll, _ = step(yy, uu, gg, ll, eps, Lmom, pre, sur, kj)
            path.append(np.asarray(yy))
        path = np.stack(path, 1)                  # (N, PH, d)
        ok = np.all(np.isfinite(path), axis=2)
        rng_ = np.random.default_rng(int(jax.random.randint(k1, (), 0, 2 ** 31 - 1)))
        if args.placement == "forecast":
            j = np.array([rng_.choice(np.nonzero(o)[0]) if o.any() else 0 for o in ok])
            ys = np.where(ok[np.arange(N), j][:, None], path[np.arange(N), j], np.asarray(y))
        else:                                     # forecast_maxmin
            C = args.place_cand
            jj = rng_.integers(0, PH, (N, C))
            cand = path[np.arange(N)[:, None], jj] + 0.3 * D_ * rng_.normal(size=(N, C, d)) / np.sqrt(d)
            cand = cand[ok[np.arange(N)[:, None], jj]]
            if len(cand) < N:
                return x
            from scipy.spatial import cKDTree
            old = np.concatenate(JF_X[-64:])[::args.k] if JF_X else np.empty((0, d))   # recent measured states
            oldy = np.linalg.solve(np.asarray(Lc), (old - np.asarray(m)).T).T if len(old) else old
            dmin = cKDTree(oldy).query(cand)[0] if len(oldy) else np.full(len(cand), np.inf)
            pick = []
            for _ in range(N):
                i = int(np.argmax(dmin)); pick.append(i)
                dmin = np.minimum(dmin, np.linalg.norm(cand - cand[i], axis=1))
            ys = cand[pick]
    return m + jnp.asarray(ys) @ Lc.T

def snap_score(x):
    """frozen surrogates from 1..snap_lags measurements ago, scored at the CURRENT chain positions"""
    gt = grad_logp(x) @ Lc
    for lag, sp in enumerate(SNAPS[::-1], 1):
        gs = f_grad(*sp, x) @ Lc
        cs = jnp.sum(gs * gt, -1) / (jnp.linalg.norm(gs, axis=-1) * jnp.linalg.norm(gt, axis=-1))
        re = jnp.linalg.norm(gs - gt, axis=-1) / jnp.linalg.norm(gt, axis=-1)
        SNAPLOG.append((calls, lag, float(jnp.median(cs)), float(jnp.median(re)), float(jnp.mean(cs < .5))))

t0 = time.time()
ad_x = ad_t = 0.0                               # original MCLMC EEVPD running estimator state
ad_decay = (args.neff - 1.0) / (args.neff + 1.0)
eps_max, L_ess, eev_med, eev_p90, w_out = np.inf, None, np.nan, np.nan, np.nan
PREQ = globals().get("PREQ", [])                # (exact/fullfd: no prequential record)
TRUST = [np.inf, len(PREQ), len(PREQ)]          # --eps_trust: (eps ceiling, PREQ length at the last measurement, first exploration PREQ)
EPS0 = eps
EPSV = None                                     # --eps_chain: per-chain step sizes (N,)
EPS_REP = np.load(args.eps_replay)["force_eps"] if args.eps_replay else None
# ---------------- 2026-10-29 (sec. 160) checkpoint / resume: pickle every module global that is data ----------------
import sys, pickle as _pickle, types as _types
CKPT = args.out.replace(".npz", "_ckpt.pkl")
_CKPT_SKIP = {"args", "p", "t0", "_MLP_EX", "_TB", "CKPT", "_CKPT_SKIP", "_CKPT_T", "_IT0", "_it_t", "_it_dt"}
def _ckpt_resolve(v):                              # pending async MLP fits -> their results (they are always blocked on before use)
    if hasattr(v, "result") and callable(getattr(v, "result")) and hasattr(v, "done"): return v.result()
    if isinstance(v, dict): return {k_: _ckpt_resolve(x_) for k_, x_ in v.items()}
    if isinstance(v, list): return [_ckpt_resolve(x_) for x_ in v]
    if type(v) is tuple: return tuple(_ckpt_resolve(x_) for x_ in v)
    return v
def ckpt_save(it_):
    _full(); G = globals(); st, skipped = {}, []
    for k_, v_ in list(G.items()):
        if k_.startswith("__") or k_ in _CKPT_SKIP or isinstance(v_, _types.ModuleType): continue
        if callable(v_) and not isinstance(v_, (np.ndarray, jax.Array)): continue
        v_ = _ckpt_resolve(v_)
        try: _pickle.dumps(v_, protocol=5); st[k_] = v_
        except Exception: skipped.append(k_)
    blob = dict(state=st, it=it_, elapsed=time.time() - t0, skipped=skipped, argv=sys.argv)
    with open(CKPT + ".tmp", "wb") as f_: _pickle.dump(blob, f_, protocol=5)       # one dump: shared references stay shared
    os.replace(CKPT + ".tmp", CKPT)
    print(f"  CKPT it {it_} calls/chain {calls:.0f} -> {CKPT} ({os.path.getsize(CKPT) / 1e6:.1f} MB; not pickled: {skipped})", flush=True)
_IT0 = 0
if args.resume and os.path.exists(CKPT):
    with open(CKPT, "rb") as f_: _blob = _pickle.load(f_)
    globals().update(_blob["state"]); _IT0 = _blob["it"]; t0 = time.time() - _blob["elapsed"]
    print(f"RESUME from {CKPT}: it {_IT0}, calls/chain {calls:.0f}, elapsed {_blob['elapsed']:.0f}s (not restored: {_blob['skipped']})", flush=True)
    del _blob
_CKPT_T = time.time(); _it_dt = 0.0
for it in range(_IT0 + 1, args.nsteps + 1):
    _it_t = time.time()
    if _TIMING:
        if it > 1: _tm("loop_rest", _tl)
        _tl = time.time()
    if args.restart_doubling > 0 and method == "sparse" and calls >= RESTART_NEXT[0]:   # in-process restart (cold refit at the next measurement + trust reset)
        FORCE_COLD[0] = True; TRUST[:] = [np.inf, len(PREQ), len(PREQ)]; RESTART_NEXT[0] *= 2
        print(f"  RESTART at calls/chain {calls:.0f}: cold refit + eps trust reset (eps {eps:.3g}); next at {RESTART_NEXT[0]:.0f}", flush=True)
    if args.adapt == "laps":                     # LAPS phase 1: L = alpha sqrt(d) sqrt(mean var); none on step 1
        Lmom = np.inf if it == 1 else float(args.laps_alpha * jnp.sqrt(jnp.trace(jnp.cov(y.T))))
    elif args.adapt == "original" and L_ess is not None:
        Lmom = L_ess                             # stage 3: ESS-refined L (cloud stationary)
    else:
        trace = jnp.trace(jnp.cov(y.T)) if N > 1 else d
        Lmom = float(jnp.maximum(jnp.sqrt(trace), 5 * eps))   # ensemble-geometry L
    key, ks = jax.random.split(key)
    y2, u2, g2, lp2, dE = step(y, u, g, lp, eps if EPSV is None else jnp.asarray(EPSV)[:, None], Lmom, pre, sur, ks)
    calls += {"exact": 1, "fullfd": 2 * d, "sparse": 0}[method]
    if args.adapt == "instant":
        xi = float(jnp.mean(dE ** 2)) / d
        if not np.isfinite(xi) or not bool(jnp.all(jnp.isfinite(y2))):
            eps *= 0.5; continue                    # reject, shrink
        dEn = np.asarray(dE); eev_med, eev_p90 = np.median(dEn ** 2) / d, np.percentile(dEn ** 2, 90) / d
        y, u, g, lp = y2, u2, g2, lp2
        eps *= float(np.clip((5e-4 / max(xi, 1e-12)) ** (1 / 6), 0.5, 1.5))
    elif args.adapt == "laps":
        # BlackJAX laps_burn_in.Adaptation (laps.py defaults: bias_type=3 equipartition-diagonal,
        # C=0.1): EEVPD = Var_chains(dE)/d of the SURROGATE dynamics; wanted = C equi^(3/8);
        # eps *= clip((wanted/EEVPD)^(1/6), 0.3, 3); any NaN -> x0.5 and those chains revert.
        ok = np.asarray(jnp.isfinite(dE) & jnp.all(jnp.isfinite(y2), axis=1) & jnp.isfinite(lp2))
        if not ok.all():
            n_nan += int((~ok).sum())
            okj = jnp.asarray(ok)
            y2 = jnp.where(okj[:, None], y2, y); g2 = jnp.where(okj[:, None], g2, g)
            lp2 = jnp.where(okj, lp2, lp); u2 = jnp.where(okj[:, None], u2, u); dE = jnp.where(okj, dE, 0.0)
        y, u, g, lp = y2, u2, g2, lp2
        dEn = np.asarray(dE)
        DEACC[0] = DEACC[0] + np.where(ok, dEn, 0.0)
        if args.laps_eev == "max":               # 2026-10-26: control the WORST chain's energy error (integrator stability where curvature peaks)
            EEV = float(np.max((dEn[ok] - np.mean(dEn[ok])) ** 2) / d) if ok.sum() > 1 else np.inf
        else:
            EEV = float(np.var(dEn[ok]) / d) if ok.sum() > 1 else np.inf
        if (args.eev_true or args.eev_curv) and np.isfinite(KAP[0]):  # 2026-10-26: the per-step EEVPD the rule controls, scaled by true/surrogate energy-error
            EEV *= max(1.0, KAP[0])                # variance over the last paid interval (the surrogate is smoother than the target)
        equi = float(np.mean((1.0 - np.mean(-np.asarray(y) * np.asarray(g), 0)) ** 2))
        wanted = args.laps_C * max(equi, 1e-12) ** 0.375
        if args.eps_chain:                       # 2026-10-26 PER-CHAIN step size: same laps rule on each chain's own energy error
            if EPSV is None:                     # (one step's dE_i^2 is chi2_1-like: /exp(E log chi2_1) = /0.2807 makes the
                EPSV = np.full(N, eps)           #  multiplicative log-update unbiased); failing chains halve only their own eps
            xi_ = (dEn - np.mean(dEn[ok])) ** 2 / d / 0.2807
            fv_ = np.where(ok, np.clip((wanted / np.maximum(xi_, 1e-300)) ** (1.0 / 6.0), 0.3, args.eps_up), 0.5)
            EPSV = np.clip(EPSV * fv_, 1e-6, min(args.eps_cap, TRUST[0])); eps = float(np.median(EPSV))
        else:
            f = float(np.clip((wanted / max(EEV, 1e-300)) ** (1.0 / 6.0), 0.3, args.eps_up)) if ok.all() else 0.5
            eps = float(np.clip(eps * f, 1e-6, min(args.eps_cap, TRUST[0])))
        eev_med, eev_p90, w_out = EEV, wanted, equi          # logged as: EEVPD, EEVPD_wanted, equi
    else:
        # original mclmc_find_L_and_step_size EEVPD rule, the 64 chains pooled each step.  dE is the
        # energy error of the SURROGATE dynamics (integrator error only; FD residuals never enter).
        ok = np.asarray(jnp.isfinite(dE) & jnp.all(jnp.isfinite(y2), axis=1) & jnp.isfinite(lp2))
        if not ok.all():                            # per-chain revert; cap eps (handle_nans)
            eps_max = min(eps_max, 0.8 * eps)
            okj = jnp.asarray(ok)
            kf, key = jax.random.split(key)
            uf = jax.random.normal(kf, u.shape); uf = uf / jnp.linalg.norm(uf, axis=-1, keepdims=True)
            y2 = jnp.where(okj[:, None], y2, y); g2 = jnp.where(okj[:, None], g2, g)
            lp2 = jnp.where(okj, lp2, lp); u2 = jnp.where(okj[:, None], u2, uf)
            dE = jnp.where(okj, dE, 0.0)
        dEn = np.asarray(dE)
        xi_i = dEn ** 2 / (d * 5e-4) + 1e-8
        w_i = np.exp(-0.5 * (np.log(xi_i) / (6.0 * args.trust)) ** 2) * ok
        ad_x = ad_decay * ad_x + float(np.sum(w_i * xi_i)) / eps ** 6
        ad_t = ad_decay * ad_t + float(np.sum(w_i))
        eev_med = np.median(dEn[ok] ** 2) / d if ok.any() else np.nan
        eev_p90 = np.percentile(dEn[ok] ** 2, 90) / d if ok.any() else np.nan
        w_out = 1.0 - float(w_i.sum()) / max(ok.sum(), 1)
        y, u, g, lp = y2, u2, g2, lp2
        if ad_t > 0:
            eps = float(min((ad_x / ad_t) ** (-1.0 / 6.0), eps_max))
    if EPS_REP is not None:                     # oracle: replay another run's per-step eps (eps used at step it+1 = its force_eps[it-1])
        eps = float(EPS_REP[min(it, len(EPS_REP)) - 1])
    # mode-independent logging: ensemble EEVPD (Var_chains dE / d) and the LAPS equipartition proxy
    dEf = dEn[np.isfinite(dEn)]
    ev_log = float(np.var(dEf) / d) if len(dEf) > 1 else np.nan
    eq_log = float(np.mean((1.0 - np.mean(-np.asarray(y) * np.asarray(g), 0)) ** 2))
    if method == "sparse":                       # per-chain force quality of the gradient just used
        if _POOLED:                              # no analytic gradient (evaluation-only diagnostic)
            cs = re = np.full(N, np.nan)
        else:
            cs, re = force_check(g, m + y @ Lc.T, Lc)
        force_cos.append(np.asarray(cs, np.float32)); force_rel.append(np.asarray(re, np.float32))
        force_calls.append(calls); force_eps.append(eps)
    else:
        force_eps.append(eps)                    # (oracle: per-step eps of exact runs, for --eps_replay)
    x = m + y @ Lc.T
    hist.append(np.asarray(x)); hist_calls.append(calls); hist_time.append(time.time() - t0)
    if it in (args.nsteps - 2, args.nsteps - 1):
        held_y.append(np.asarray(x)); held_u.append(np.asarray(u))   # x-space; u is pre-independent

    if _TIMING: _tl = _tm("loop_step", _tl)
    _is_meas = it - MEAS[1] == MEAS[0]           # fixed meas_every: same as it % meas_every == 0
    if args.probe_n and method == "sparse" and PROBE["need"] and it - MEAS[1] == 2:
        probe_draw(x)
    if method == "sparse" and _is_meas:
        key, kk, kp_ = jax.random.split(key, 3)
        if SNAPS and args.truth_diag:
            snap_score(x)
        if args.k_after >= 0 and MEAS[1] == 0:
            KCUR[0] = args.k_after
        for cs_, ks_ in ([tuple(map(float, e.split(":"))) for e in args.k_sched.split(",")] if args.k_sched else []):
            if calls >= cs_ and KCUR[0] != int(ks_) and not any(r_[0] == cs_ for r_ in KSW):
                KCUR[0] = int(ks_); KSW.append((cs_, calls)); print(f"  K-SCHED calls/chain {calls:.0f}: k_t -> {KCUR[0]}", flush=True)
        do_measure(place(x, y, u, g, lp, eps, Lmom, kp_), kk)
        sur = (params, norm)
        if _TIMING: _tl = _tm("measure", _tl); TM["n_meas"] = TM.get("n_meas", 0) + 1
        DEACC[0] = np.zeros(N)
        if args.explore_da and DA["rej"] is not None and DA["rej"].any():   # rejected chains return to their last accepted paid state
            rj_ = jnp.asarray(DA["rej"])
            x = jnp.where(rj_[:, None], jnp.asarray(DA["x"]), x); u = jnp.where(rj_[:, None], -u, u)
            y = jnp.linalg.solve(Lc, (x - m).T).T
        if args.explore_da and DA["rej"] is not None:
            DA["rej"] = None
        if args.eps_trust == 4 and KCUR[0]:           # energy trust: the surrogate's potential misfit over one measurement interval may use at most
            bud_ = MEAS[0] * eev_p90 * args.trust_budget_scale   # the integrator's EEVPD budget for those meas_every steps (no levels, no records); misfit ~ eps
            if not (np.isfinite(MIS[0]) or MIS[0] == np.inf) or not np.isfinite(bud_):
                TRUST[0] = eps                         # nothing measured yet: hold
            else:
                TRUST[0] = (np.inf if MIS[0] <= bud_ else 0.5 * eps if not np.isfinite(MIS[0])    # a chain left the support: halve
                            else max(eps * np.sqrt(bud_ / MIS[0]), 1e-6))
            eps = min(eps, TRUST[0])
            if EPSV is not None:
                EPSV = np.minimum(EPSV, TRUST[0])
        elif args.eps_trust == 3 and KCUR[0]:           # 2026-10-25 relative force-trust (no absolute levels, no all-time record):
            ns_ = len(PREQ) - TRUST[2]; W_ = args.preq_W   # shrink when no in-band check OR the new prequential error lies above the
            if len(PREQ) == TRUST[1]:                      # 2-sd predictive band of the last W measurements (a degradation, e.g. chains
                TRUST[0] = max(0.5 * eps, EPS0)            # flung off the data, sec. 117); hold until 3 measurements exist; else free
            elif ns_ < 3:
                TRUST[0] = eps
            else:
                ref_ = np.asarray(PREQ[-min(W_, ns_ - 1) - 1:-1])
                TRUST[0] = max(0.5 * eps, EPS0) if PREQ[-1] > ref_.mean() + 2 * ref_.std() else np.inf
            TRUST[1] = len(PREQ); eps = min(eps, TRUST[0])
        elif args.eps_trust and KCUR[0]:              # force-trust ceiling (RESEARCH_PROGRAM P1)
            bad_ = (len(PREQ) > TRUST[2]) and PREQ[-1] > (args.trust_hi if args.eps_trust == 1 else      # no in-band check yet ->
                max(args.trust_hi, args.trust_rise * min(PREQ[TRUST[2]:])))                             # the shrink branch below
            if len(PREQ) == TRUST[1] or bad_:
                TRUST[0] = 0.5 * eps if args.eps_trust == 1 else max(0.5 * eps, EPS0)   # left the band / force degraded
            elif PREQ[-1] > args.trust_lo:
                TRUST[0] = eps
            else:
                TRUST[0] = np.inf
            TRUST[1] = len(PREQ); eps = min(eps, TRUST[0])
        SNAPS.append(sur); del SNAPS[:-args.snap_lags]
        gt_ = grad_logp(x) @ Lc if args.truth_diag else jnp.ones((N, d)); gs_ = f_grad(*sur, x) @ Lc                 # lag 0: fresh fit at current positions
        cs_ = jnp.sum(gs_ * gt_, -1) / (jnp.linalg.norm(gs_, axis=-1) * jnp.linalg.norm(gt_, axis=-1))
        if args.errgeom:
            ERRG["E"].append(np.asarray((f_grad(*sur, x) - grad_logp(x)) @ LT, np.float32))
            ERRG["G"].append(np.asarray(grad_logp(x) @ LT, np.float32)); ERRG["calls"].append(calls)
            ERRG["k"].append(KCUR[0] if args.adaptk else args.k)
        SNAPLOG.append((calls, 0, float(jnp.median(cs_)),
                        float(jnp.median(jnp.linalg.norm(gs_ - gt_, axis=-1) / jnp.linalg.norm(gt_, axis=-1))),
                        float(jnp.mean(cs_ < .5))))
        lp, g, _ = gy(y, pre, sur)              # refresh force on new surrogate
        if args.hybrid_force:
            g = hybrid(g, Lc)
        if args.probe_n and PROBE["X"] is not None:
            PROBE["age"] += 1; PROBE["imeas"] += 1
            probe_eval(x)
            if args.adaptk and args.kctl == "probe":
                k_control()
        if args.adaptk and args.kctl == "econ":
            econ_control()
            shift = np.linalg.norm(np.linalg.solve(np.asarray(Lc), np.asarray(x).mean(0) - PROBE["mean"]))
            PROBE["need"] = PROBE["age"] >= args.probe_refresh_meas or shift > args.probe_shift

    if it % args.adapt_every == 0 and not (ANN.get("ensM") and len(hist) - MM_START[0] < 50):   # (anneal: ensemble metric until the rung has 50 steps)
        if args.mm_window == 0:                 # old rule: recent half of history
            start = len(hist) // 2
        elif args.mm_window > 0:                # fixed trailing window
            start = max(0, len(hist) - args.mm_window)
        else:                                   # -1: longest stationary window (split-half means)
            start, W = max(0, len(hist) - 200), 400
            while W <= len(hist):
                A_, B_ = np.stack(hist[-W:-W // 2]), np.stack(hist[-W // 2:])
                sd_ = np.concatenate([A_, B_]).reshape(-1, d).std(0)
                if np.max(np.abs(A_.mean((0, 1)) - B_.mean((0, 1))) / sd_) > args.mm_tol:
                    break
                start, W = len(hist) - W, 2 * W
        start = max(start, min(MM_START[0], len(hist) - 50))   # --anneal_guard: mass matrix from the current rung (>= 50 steps)
        H_ = np.concatenate(hist[start:])
        mm_len = len(hist) - start
        if args.adapt == "original" and mm_len >= args.l_stationary:
            # stage 3 (make_adaptation_L): L = l_factor * eps * mean_d(n / ESS_d) over the stationary
            # window, chains pooled (n = chains * steps); only once the cloud is stationary
            from blackjax.diagnostics import effective_sample_size as _ess
            Wn = np.stack(hist[start:]).transpose(1, 0, 2)          # (chains, steps, d)
            essd = np.asarray(_ess(jnp.asarray(Wn)))
            L_ess = float(max(args.l_factor * eps * np.mean(Wn.shape[0] * Wn.shape[1] / essd), eps))
        M = jnp.asarray(_rridge(np.cov(H_.T), 1e-6))
        m = jnp.asarray(H_.mean(0))
        Lc = jnp.linalg.cholesky(M); pre = (m, Lc)
        y = jnp.linalg.solve(Lc, (x - m).T).T     # u stays a unit vector in new y
        if method == "sparse" and args.loss != "joint":
            norm = (m, jnp.linalg.inv(Lc)); sur = (params, norm)
        lp, g, _ = gy(y, pre, sur)              # same point, new coords; no new calls for
        if args.hybrid_force and method == "sparse" and _is_meas:
            g = hybrid(g, Lc)                   # the measurement was at this same point
        # exact/fullfd this is a re-expression of the stored gradient in principle,
        # but we recompute for simplicity and do not charge it.
    if method == "sparse" and _is_meas:
        MEAS[1] = it
        if not args.meas_every and np.isfinite(Lmom) and eps > 0:
            MEAS[0] = int(np.clip(np.ceil(args.meas_c * Lmom / eps), args.meas_min, args.meas_max))

    if it % 250 == 0:
        save()
    if it % args.diag_every == 0:
        nlp = np.full(N, np.nan) if _POOLED else -np.asarray(logp(x))   # evaluation only: never a true call on a pooled target
        kM, fM = mass_metrics(M)
        log["step"].append(it); log["calls"].append(calls)
        log["nlp_med"].append(float(np.median(nlp)))
        log["nlp_ks"].append(float(np.max(np.abs(np.searchsorted(np.sort(nlp), np.sort(NLP_TRUE), "right") / N
                                                 - np.arange(1, len(NLP_TRUE) + 1) / len(NLP_TRUE)))))
        log["kappa_M"].append(kM); log["frob_M"].append(fM); log["eps"].append(eps)
        fdr_ = PREQ[-1] if (method == "sparse" and PREQ) else np.nan
        log["Lmom"].append(Lmom); log["eev_med"].append(eev_med); log["eev_p90"].append(eev_p90)
        log["w_out"].append(w_out); log["fd_res"].append(fdr_)
        log["eevpd_var"].append(ev_log); log["equi"].append(eq_log)
        if args.diag_bias:
            lps_, gs_d, _ = gy(y, pre, sur)                    # pure surrogate force (no hybrid)
            lpt_, gt_d, _ = gy_ex(y, pre, None)                # true force, evaluation only
            e_s, nz_s = equi_stats(y, gs_d); e_t, nz_t = equi_stats(y, gt_d)
            kt_ = jax.random.PRNGKey(it)
            dEs = np.asarray(step(y, u, gs_d, lps_, eps, Lmom, pre, sur, kt_)[4])
            dEt = np.asarray(step_ex(y, u, gt_d, lpt_, eps, Lmom, pre, None, kt_)[4])
            for k_, v_ in zip(BIAS_KEYS, (e_s, nz_s, e_t, nz_t, np.nanvar(dEs) / d, np.nanvar(dEt) / d, n_nan)):
                log[k_].append(float(v_))
        else:
            for k_ in BIAS_KEYS:
                log[k_].append(np.nan)
        if method == "sparse" and args.truth_diag:
            e1, c1 = sur_err(sur, XHELD); e2, _ = sur_err(sur, x)
        else:
            e1 = c1 = e2 = np.nan
        la = fit_aux if method == "sparse" else np.full(2, np.nan)
        log["l_val"].append(float(la[0])); log["l_dir"].append(float(la[1]))
        log["sur_err_true"].append(e1); log["sur_cos_true"].append(c1); log["sur_err_ens"].append(e2)
        arrived = (args.stop_rule == "arrival" and args.stop_arrival
                   and abs(np.median(nlp) - np.median(NLP_TRUE)) < 1)          # truth-based (old rule only)
        if arrived and arr_calls is None:
            arr_step, arr_calls = it, calls
            print(f"ARRIVED at step {it}, {calls:.0f} calls/chain", flush=True)
        stop = False
        due = (it % args.stop_check_steps == 0) if args.stop_check_steps else calls >= next_check
        if args.stop_rule in ("d2d5", "preq", "cost", "doubling", "plateau") and method == "sparse" and due:
            next_check += args.stop_check
            D2 = stop_D2_sur() if (args.k0_free and KCUR[0] == 0) else stop_D2()
            _fe = np.asarray(force_eps[-max(1, args.stop_check):]) if force_eps else np.ones(1)
            if force_eps and np.median(_fe) < 1e-3 * max(force_eps):   # 2026-10-27: step size collapsed -> chains frozen, so D2 ~ 0 is
                print(f"  EXPLORE_STALLED calls/chain {calls:.0f}: median eps {np.median(_fe):.2e} vs max {max(force_eps):.2e}"
                      " -> D2 not counted (frozen chains look stationary)", flush=True); D2 = np.inf   # NOT stationarity
            d2_streak = d2_streak + 1 if D2 < args.d2_thr else 0; D2LAST[0] = D2
            D5 = np.nan
            if d2_streak >= 2 and args.stop_rule == "d2d5":
                tf5 = time.time()
                if args.auto_class:               # sec. 121: held-out D5 of BOTH classes; keep the quadratic unless the MLP is clearly better
                    D5q = stop_D5(1); jax.clear_caches(); D5m = stop_D5(0)
                    prev_ = NET_OFF[0]
                    NET_OFF[0] = int(not (D5m < (1 - args.auto_margin) * D5q)); D5 = D5q if NET_OFF[0] else D5m
                    print(f"  AUTOCLASS D5 quad {D5q:.3f} mlp {D5m:.3f} -> net_off {NET_OFF[0]}", flush=True)
                    if NET_OFF[0] != prev_:       # class switched: the chains have not yet moved under the new force ->
                        d2_streak = 0; D5_SEEN.clear()    # restart the stop streak (au_f20 stopped at the switch check)
                        print("  AUTOCLASS switch: stop streak reset", flush=True)
                else:
                    D5 = stop_D5()
                nn_steps += args.d5_steps; nn_time += time.time() - tf5
                jax.clear_caches()            # sec. 118 bug: D5 refits on growing row counts recompiled and kept every executable (17 GB at d75)
                D5_TIME.append(time.time() - tf5)
            stop_hist.append((calls, D2, d2_streak, D5, len(np.unique(np.nonzero(inband_states_mask()[0])[0] // args.k))))
            cd_ = cheap_diag() if args.loss == "joint" else None
            if cd_ is not None:
                DIAGLOG.append((calls, cd_["preq"], cd_["preq_se"], cd_["preq_prev"], cd_["eqT"], cd_["eqS"], cd_["eqT_rms"], cd_["eqS_rms"], cd_["zc"]))
                print(f"  DIAG calls/chain {calls:.0f}: preq {cd_['preq']:.3f}+-{cd_['preq_se']:.3f} (prev {cd_['preq_prev']:.3f})  "
                      f"eqT max|t| {cd_['eqT']:.1f} rms {cd_['eqT_rms']:.2f}  eqS max|t| {cd_['eqS']:.1f} rms {cd_['eqS_rms']:.2f}  (z_crit {cd_['zc']:.2f})", flush=True)
            print(f"  STOPCHECK calls/chain {calls:.0f}: D2 {D2:.3f} (streak {d2_streak}) D5 {D5:.3f} "
                  f"in-band states {stop_hist[-1][4]}", flush=True)
            if np.isfinite(D5): D5_SEEN.append(D5)
            d5_flat = (args.d5_plateau > 0 and len(D5_SEEN) >= 3 and np.isfinite(D5)
                       and min(D5_SEEN[-2:]) > (1 - args.d5_plateau) * min(D5_SEEN[:-2]))
            if d5_flat:
                print(f"  D5 plateau: last two checks {D5_SEEN[-2]:.3f} {D5_SEEN[-1]:.3f} vs best before {min(D5_SEEN[:-2]):.3f}", flush=True)
            if args.class_select == "preq" and len(JF_PDQ) >= args.preq_W:      # sec. 132: retraining-free class choice
                W_ = args.preq_W; G_ = np.concatenate(JF_G[-W_:]); Q_ = np.concatenate(JF_PDQ[-W_:]); M_ = np.concatenate(JF_PDM[-W_:])
                ch_ = np.tile(np.repeat(np.arange(N), args.k), W_); ok_ = np.isfinite(G_) & np.isfinite(Q_) & np.isfinite(M_)
                if ok_.sum() > 50:
                    sq = np.bincount(ch_[ok_], (Q_[ok_] - G_[ok_]) ** 2, N); sm = np.bincount(ch_[ok_], (M_[ok_] - G_[ok_]) ** 2, N)
                    rb_ = np.random.default_rng(len(JF_PDQ)); bi = rb_.integers(0, N, (500, N))
                    rat = sm.sum() / sq.sum(); lo, hi = np.quantile(sm[bi].sum(1) / sq[bi].sum(1), [.025, .975])
                    old_ = NET_OFF[0]
                    if hi < 1: NET_OFF[0] = 0
                    elif lo > 1: NET_OFF[0] = 1
                    CLASSLOG.append((calls, rat, lo, hi, NET_OFF[0]))
                    print(f"  CLASS calls/chain {calls:.0f}: prequential loss mlp/quad {rat:.3f} [{lo:.3f}, {hi:.3f}] -> "
                          f"{'MLP' if NET_OFF[0] == 0 else 'quad'}{' (SWITCH)' if old_ != NET_OFF[0] else ''}", flush=True)
                    if old_ != NET_OFF[0]: PLATEAU[0] = 0; DBL[0] = 0
            if args.stop_rule == "preq" and cd_ is not None:  # sec. 132: stop at the prequential plateau (no fit)
                dlt = cd_["preq_prev"] - cd_["preq"]; se2 = np.sqrt(2) * cd_["preq_se"]
                PLATEAU[0] = PLATEAU[0] + 1 if dlt < 2 * se2 else 0
                print(f"  PREQ-STOP calls/chain {calls:.0f}: improvement {dlt:+.4f} vs 2 SE {2 * se2:.4f} -> plateau streak {PLATEAU[0]}", flush=True)
            if args.stop_rule == "cost" and len(JF_SV) >= args.preq_W:   # sec. 132: decision-theoretic stop, no fit, no calls
                W_ = args.preq_W; e_ = np.concatenate(JF_TV[-W_:]) - np.concatenate(JF_SV[-W_:]); e_ = e_[np.isfinite(e_)]
                sv_ = float(np.std(e_)) if len(e_) > 20 else np.inf
                a_ = 2 * _norm.cdf(-sv_ / np.sqrt(2)); tau_ = (2 - a_) / max(a_, 1e-3)
                cp_ = args.ess_target * tau_ + 10 * N * 4      # production true calls: ESS x tau + ~10 tx burn-in x 256 chains
                COSTLOG.append((calls, sv_, a_, tau_, cp_))
                gain_ = (COSTLOG[-2][4] - cp_) if len(COSTLOG) >= 2 else np.inf
                spent_ = (calls - COSTLOG[-2][0]) * N if len(COSTLOG) >= 2 else 0.0
                PLATEAU[0] = PLATEAU[0] + 1 if gain_ < spent_ else 0
                print(f"  COST-STOP calls/chain {calls:.0f}: prequential value sd {sv_:.3f} nats -> acc~{a_:.3f} tau~{tau_:.2f} "
                      f"prod~{cp_/1e3:.1f}k; gain since last check {gain_/1e3:+.1f}k vs exploration spent {spent_/1e3:.1f}k -> streak {PLATEAU[0]}", flush=True)
            if args.stop_rule == "cost" and d2_streak >= 2 and PLATEAU[0] >= 2:
                stop = True; arr_calls = arr_calls if arr_calls is not None else calls
            if args.spread_stop:                  # ensemble-spread stationarity (no calls): window since the last check vs the one before
                i1 = len(hist); i0 = SPREAD[1]; ip = max(0, i0 - (i1 - i0)); SPREAD[1] = i1
                if i0 - ip >= 2 and i1 - i0 >= 2:
                    def _win(a, b):
                        st_ = max(1, (b - a) // 40); return np.stack(hist[a:b:st_])        # (steps, N, d)
                    Wp, Wn = _win(ip, i0), _win(i0, i1); dd_ = Wn.shape[2]
                    def _sp(ci):
                        A = Wp[:, ci].reshape(-1, dd_); B_ = Wn[:, ci].reshape(-1, dd_)
                        A = A[np.isfinite(A).all(1)]; B_ = B_[np.isfinite(B_).all(1)]
                        la = np.linalg.slogdet(np.cov(A.T) + 1e-12 * np.eye(dd_))[1]; lb = np.linalg.slogdet(np.cov(B_.T) + 1e-12 * np.eye(dd_))[1]
                        return (lb - la) / (2 * dd_)
                    rs_ = np.random.default_rng(i1); NC_ = Wn.shape[1]
                    sp_ = _sp(np.arange(NC_)); bs_ = np.array([_sp(rs_.integers(0, NC_, NC_)) for _ in range(30)])
                    se_ = float(np.std(bs_)); SPREAD[0] = SPREAD[0] + 1 if abs(sp_) < 2 * se_ else 0
                    SPREADLOG.append((calls, sp_, se_, SPREAD[0]))
                    print(f"  SPREAD-STOP calls/chain {calls:.0f}: mean log width change {sp_:+.4f} vs 2 SE {2 * se_:.4f} -> stationary streak {SPREAD[0]}", flush=True)
            if args.stop_rule == "doubling":     # 2026-10-25: converged = no significant width growth AND no significant force learning over the last doubling
                dd_ = doubling_diag()     # converged = width growth over the last doubling EQUIVALENT to 0 within the production's own sd
                if dd_ is not None:       # resolution 1/sqrt(2 ESS_target) (upper 2-SE bound) AND no significant prequential force DEGRADATION
                    # 2026-10-26 TWO-sided (equivalence = stationary width, sec. 147): a SHRINKING ensemble is not converged (DA test: false stops at g -.4/-.6)
                    cv_ = abs(dd_["g"]) + 2 * dd_["g_se"] < 1 / np.sqrt(2 * args.ess_target) and dd_["dq"] + 2 * dd_["dq_se"] > 0
                    DBL[0] = DBL[0] + 1 if cv_ else 0
                    DBLLOG.append((calls, dd_["g"], dd_["g_se"], dd_["dq"], dd_["dq_se"], dd_["qA"], dd_["qH"], DBL[0]))
                    print(f"  DOUBLING-STOP calls/chain {calls:.0f}: width growth {dd_['g']:+.4f} +- {dd_['g_se']:.4f}, preq {dd_['qH']:.3f} -> {dd_['qA']:.3f} "
                          f"(gain {dd_['dq']:+.4f} +- {dd_['dq_se']:.4f}) -> converged streak {DBL[0]}", flush=True)
                if d2_streak >= 2 and DBL[0] >= 2:
                    stop = True; arr_calls = arr_calls if arr_calls is not None else calls
            if args.stop_rule == "preq" and d2_streak >= 2 and PLATEAU[0] >= 2 and (not args.spread_stop or SPREAD[0] >= 2):
                stop = True; arr_calls = arr_calls if arr_calls is not None else calls
            if args.stop_rule == "d2d5" and d2_streak >= 2 and (D5 < args.d5_thr or d5_flat):
                stop = True; arr_calls = arr_calls if arr_calls is not None else calls
                if args.k0_free and KCUR[0] == 0:
                    ok0, st0, sd0 = k0_final_check(x)
                    print(f"  K0-CHECK calls/chain {calls:.0f}: level shift {st0:.3f} (pass < {args.d2_thr}) residual sd {sd0:.3f} "
                          f"-> {'PASS' if ok0 else 'FAIL: k -> 1'}", flush=True)
                    if not ok0:
                        stop = False; d2_streak = 0; KCUR[0] = 1; KLOG.append((calls, len(hist), 1, np.nan, np.nan, len(PROBELOG)))
        if arr_calls is not None and args.stop_rule == "arrival":
            if args.stop_prequential > 0:
                pq_ = np.mean(PREQ[-5:]) if len(PREQ) >= 5 else np.inf
                stop = pq_ < args.stop_prequential
                if stop or it % (10 * args.diag_every) == 0:
                    print(f"  acquisition: prequential FD rel err (last 5) {pq_:.3f} (stop < {args.stop_prequential}); "
                          f"{band_states()} in-band states, {calls:.0f} calls/chain", flush=True)
            elif args.min_band_states <= 0:
                stop = True
            else:
                nb_ = band_states()
                stop = nb_ >= args.min_band_states
                if stop or it % (10 * args.diag_every) == 0:
                    print(f"  acquisition: {nb_} in-band in-box states (target {args.min_band_states}), "
                          f"{calls:.0f} calls/chain", flush=True)
        if args.stop_rule == "plateau" and method == "sparse" and len(JF_X) - ANN["t_end"] >= 2 * PW and len(JF_X) - PLT[0] >= PW \
                and ANN["phase"] in (None, "done"):
            t_ = len(JF_X); PLT[0] = t_     # evaluated at the diag cadence once >= W new measurements exist (consecutive windows never overlap)
            if True:                            # stop = D2 (2 checks, stall guard) AND no significant preq improvement (2 windows) AND no significant expansion
                dq_, dqs_, qa_, qf_ = plateau_diag(t_, PW); PLS[0] = PLS[0] + 1 if dq_ < 2 * dqs_ + qf_ else 0   # improvement below the floor = none
                if d2_streak >= 2 and PLS[0] >= 2:
                    g_, gs_ = expansion_diag(t_, a=ANN["t_end"])
                    print(f"  PLATEAU-STOP calls/chain {calls:.0f}: preq q {qa_:.3g} (floor {qf_:.2g}) gain {dq_:+.4f} +- {dqs_:.4f} (W {PW}) plateau streak {PLS[0]}, D2 streak {d2_streak}, "
                          f"width growth over the last doubling {g_:+.4f} +- {gs_:.4f} -> {'BLOCKED (significant expansion)' if g_ - 2 * gs_ > 0 else ('BLOCKED (significant contraction after the anneal)' if (ANN['phase'] == 'done' and g_ + 2 * gs_ < 0) else 'STOP')}", flush=True)
                    if ANN["phase"] == "done" and g_ + 2 * gs_ < 0:   # after an anneal the ensemble was perturbed: it must re-settle in BOTH directions
                        pass
                    elif not (g_ - 2 * gs_ > 0):
                        stop = True; arr_calls = arr_calls if arr_calls is not None else calls
                    elif args.anneal_guard and ANN["phase"] is None:      # coverage pathology: plateaued AND stationary yet still expanding
                        ANN["blocked"] += 1
                        if ANN["blocked"] >= 2:
                            ANN["phase"] = "heat"; ANN["pending"] = True
                            ANN["btgt"] = 1.0 / (1.0 + _chi2.ppf(0.9999, d) / _chi2.median(d))
                            ANN["Lband"] = band_lim(np.concatenate(JV_Y))
                            if args.anneal_T0 == "veff":
                                v_ = np.concatenate(JF_TV[-25:]); v_ = v_[np.isfinite(v_)]; V1_ = float(np.var(v_))
                                ANN["btgt"] = 1.0 / (1.0 + _chi2.ppf(0.9999, d) / (2 * max(V1_, 1e-12)))
                                print(f"ANNEAL veff T0 = 1 + chi2_{d}(.9999) / (2 Var log p = {2 * V1_:.1f}) = {1 / ANN['btgt']:.3f}", flush=True)
                            if args.anneal_T0 == "energy":
                                print(f"ANNEAL energy T0: heat until median paid -log p >= band limit {ANN['Lband']:.2f} (upper bound T "
                                      f"{1 / ANN['btgt']:.3f})", flush=True)
                            if args.anneal_T0 == "band":
                                print(f"ANNEAL band T0 target = 1 + chi2_{d}(.9999)/median(chi2_{d}) = {1 / ANN['btgt']:.3f}", flush=True)
                            print(f"ANNEAL-GUARD calls/chain {calls:.0f}: plateau + D2 stationary but significant expansion at 2 consecutive "
                                  f"checks -> coverage issue: annealing (heat until a rung is stationary and not expanding, then cool to T=1)", flush=True)
                elif args.anneal_guard and ANN["phase"] is None:
                    ANN["blocked"] = 0
        if args.anneal_guard and method == "sparse" and ANN["phase"] in ("heat", "cool") and (due or ANN.get("pending") or args.anneal_sched in ("smc", "smcstat")):
            go_ = None
            _smc = args.anneal_sched == "smc" and args.anneal_T0 in ("band", "energy", "veff", "mix", "width")
            if args.anneal_T0 in ("mix", "width"):
                ANN["btgt"] = 0.0                   # no preset target: heating ends on the mixing test
            _hold = ANN["phase"] == "heat" and ANN["beta"] <= ANN.get("btgt", 0) * (1 + 1e-9)
            if args.anneal_sched == "smcstat":
                _smc = True
            if ANN.pop("pending", False):
                go_ = "heat"                      # first heat step from the T=1 ensemble
            elif args.anneal_sched == "smcstat":
                n_ = len(JF_X) - ANN["a"]
                if n_ >= 50 and n_ - ANN.get("wlast", 0) >= 25:   # mean paid log p stationarity at this T (two 25-measurement windows)
                    ANN["wlast"] = n_
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        A_ = np.nanmean(np.stack(JF_TV[-50:-25]), 0); B_ = np.nanmean(np.stack(JF_TV[-25:]), 0)
                    ok_ = np.isfinite(A_) & np.isfinite(B_); dl_ = float(B_[ok_].mean() - A_[ok_].mean())
                    se_ = float(np.sqrt(A_[ok_].var() / ok_.sum() + B_[ok_].var() / ok_.sum()))
                    flat_ = abs(dl_) < 2 * se_
                    if flat_:
                        go_ = "heat" if (ANN["phase"] == "heat" and ANN["beta"] > ANN["btgt"] * (1 + 1e-9)) else "cool"
                    print(f"  ANNEAL rung T={1 / ANN['beta']:.3f} ({ANN['phase']}), {n_} meas: mean log p change {dl_:+.3f} +- {se_:.3f} -> "
                          f"{'stationary: ' + go_ if flat_ else 'still changing: stay'}", flush=True)
            elif _smc and args.anneal_T0 == "width" and ANN["phase"] == "heat":
                n_ = len(JF_X) - ANN["a"]
                if n_ >= 50 and n_ - ANN.get("wlast", 0) >= 50:    # one width test per 50 new measurements at this T
                    ANN["wlast"] = n_; ge_, gse_ = expansion_diag(len(JF_X), a=ANN["a"]); gp_ = ANN.get("gprev")
                    if not (ge_ - 2 * gse_ > 0):
                        go_, why_ = "cool", "no significant expansion: EASY -> T0"
                    elif gp_ is not None and ge_ + 2 * gse_ < gp_:
                        go_, why_ = None, f"expanding but settling (growth fell from {gp_:+.3f}): wait"
                    elif gp_ is None:
                        go_, why_ = None, "expanding (first check at this T): wait one check"
                    else:
                        go_, why_ = "heat", "expanding and not settling: STUCK -> heat"
                    ANN["gprev"] = ge_
                    print(f"  ANNEAL width test T={1 / ANN['beta']:.3f}, {n_} measurements: growth {ge_:+.4f} +- {gse_:.4f} -> {why_}", flush=True)
            elif _smc and args.anneal_T0 == "mix" and ANN["phase"] == "heat":
                if len(JF_X) - ANN["a"] >= 50:    # two D2 windows at this T -> mixing test (paid values only)
                    from scipy.stats import spearmanr as _sp
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        A_ = np.nanmean(np.stack(JF_TV[-50:-25]), 0); B_ = np.nanmean(np.stack(JF_TV[-25:]), 0)
                    ok_ = np.isfinite(A_) & np.isfinite(B_); rho_ = float(_sp(A_[ok_], B_[ok_])[0]) if ok_.sum() > 3 else 1.0
                    easy_ = rho_ < 2 / np.sqrt(ok_.sum())
                    print(f"  ANNEAL mix test T={1 / ANN['beta']:.3f}: energy-rank correlation across 25-measurement windows {rho_:+.3f} "
                          f"(easy < {2 / np.sqrt(ok_.sum()):.3f}) -> {'EASY: T0' if easy_ else 'heat'}", flush=True)
                    go_ = "cool" if easy_ else "heat"
            elif _smc and not _hold:
                if len(JF_X) - ANN["a"] >= PW:    # mutation of PW measurements done -> next SMC step
                    go_ = ANN["phase"]
                    if args.anneal_T0 == "energy" and go_ == "heat":
                        e_ = -np.asarray(JF_TV[-1], float); e_ = e_[np.isfinite(e_)]
                        if len(e_) and np.median(e_) >= ANN["Lband"]:
                            ANN["btgt"] = ANN["beta"]; go_ = None
                            print(f"ANNEAL energy T0 reached: median paid -log p {np.median(e_):.2f} >= band limit {ANN['Lband']:.2f} at "
                                  f"T {1 / ANN['beta']:.3f} -> hot hold until rung equilibrium", flush=True)
            elif not due:
                pass                              # smc hot hold: rung-D2 checks only at the stop-check cadence
            else:
                D2r_ = rung_D2(ANN["a"]); ANN["rd2"] = ANN["rd2"] + 1 if D2r_ < args.d2_thr else 0
                ge_, gse_ = expansion_diag(len(JF_X), a=ANN["a"])
                print(f"  ANNEAL rung T={1 / ANN['beta']:.3f} ({ANN['phase']}): rung D2 {D2r_:.3f} (streak {ANN['rd2']}), rung width growth "
                      f"{ge_:+.4f} +- {gse_:.4f}, {len(JF_X) - ANN['a']} measurements, calls/chain {calls:.0f}", flush=True)
                if args.anneal_hold_band and _hold and args.anneal_T0 in ("energy", "veff"):
                    e_ = -np.asarray(JF_TV[-1], float); e_ = e_[np.isfinite(e_)]
                    if len(e_) and np.median(e_) >= ANN["Lband"]:
                        print(f"  ANNEAL hold over: median paid -log p {np.median(e_):.2f} >= band limit {ANN['Lband']:.2f} (band edge typical)", flush=True)
                        ANN["rd2"] = 2; ge_, gse_ = 0.0, 1.0   # treat as equilibrated for the cool decision below
                if ANN["rd2"] >= 2:
                    if args.anneal_T0 in ("energy", "veff"):    # hold ends at equilibrium: energy (D2) AND width (no significant growth)
                        go_ = "cool" if not (np.isfinite(ge_) and ge_ - 2 * gse_ > 0) else None
                    elif args.anneal_T0 == "band":
                        go_ = "heat" if (ANN["phase"] == "heat" and ANN["beta"] > ANN["btgt"] * (1 + 1e-9)) else "cool"
                    else:
                        go_ = "heat" if (ANN["phase"] == "heat" and np.isfinite(ge_) and ge_ - 2 * gse_ > 0) else "cool"
            if go_ is not None:
                db_ = cess_dbeta(); b0_ = ANN["beta"]; ess_ = np.nan
                if _smc:
                    cap_ = (b0_ - ANN["btgt"]) if go_ == "heat" else (1.0 - b0_)
                    db_, ess_, w_ = ess_dbeta(-1.0 if go_ == "heat" else 1.0, max(cap_, 0.0))
                    if w_ is not None:                 # systematic resampling of the per-chain state (exploration only: no weights kept)
                        xw_ = np.asarray(x); ww_ = w_ / w_.sum(); mw_ = ww_ @ xw_   # importance-weighted ensemble metric at the NEW temperature
                        Cw_ = (xw_ - mw_).T @ ((xw_ - mw_) * ww_[:, None]) / max(1 - (ww_ ** 2).sum(), 1e-12)
                        ix_ = systematic(w_, _prng); nu_ = len(np.unique(ix_))
                        y = y[ix_]; u = u[ix_]; x = m + y @ Lc.T
                        if EPSV is not None: EPSV = np.asarray(EPSV)[ix_]
                        if args.anneal_T0 in ("energy", "veff", "mix", "width") or args.anneal_sched == "smcstat":
                            M = jnp.asarray(_rridge(Cw_, 1e-6)); m = jnp.asarray(mw_); Lc = jnp.linalg.cholesky(M); pre = (m, Lc)
                            y = jnp.linalg.solve(Lc, (x - m).T).T; ANN["ensM"] = True
                            if args.loss != "joint":
                                norm = (m, jnp.linalg.inv(Lc)); sur = (params, norm)
                        print(f"  ANNEAL resample: ESS/N {ess_:.3f}, {nu_} distinct of {N}", flush=True)
                if go_ == "cool" and ANN["phase"] == "heat":
                    print(f"ANNEAL T0 = {1 / b0_:.3f} (hold over: {'D2 + width' if args.anneal_T0 != 'band' else 'D2'} equilibrium) at calls/chain {calls:.0f}", flush=True)
                ANN["phase"] = go_
                if args.anneal_T0 in ("band", "energy", "veff", "mix", "width"):   # heat in CESS steps to the band target, no other cap
                    nb_ = max(b0_ - db_, ANN["btgt"]) if go_ == "heat" else min(1.0, b0_ + db_)
                    if go_ == "heat" and nb_ - ANN["btgt"] < 1e-6 * ANN["btgt"]: nb_ = ANN["btgt"]
                    nb_ = max(nb_, 1e-3)              # numerical floor only (T <= 1000)
                    if go_ == "cool" and 1.0 - nb_ < 1e-6: nb_ = 1.0
                else:
                    nb_ = max(b0_ - db_, 0.5 * b0_) if go_ == "heat" else min(1.0, b0_ + db_)   # heat: at most halve beta per step
                ANN["beta"] = nb_; ANN["a"] = len(JF_X); ANN["rd2"] = 0; MM_START[0] = len(hist); ANN["wlast"] = 0; ANN["gprev"] = None
                TRUST[0] = np.inf; TRUST[1] = TRUST[2] = len(PREQ)             # eps trust restarts on the new rung
                args.explore_T = 1.0 / nb_
                step, gy = build_step(method); lp, g, _ = gy(y, pre, sur)       # dynamics now follow log p_sur / T (re-traced)
                if args.hybrid_force and _is_meas:
                    g = hybrid(g, Lc)
                ANN["log"].append((calls, len(JF_X), go_, b0_, nb_, db_))
                print(f"ANNEAL {go_.upper()} calls/chain {calls:.0f}: T {1 / b0_:.3f} -> {1 / nb_:.3f} (CESS-1/2 dbeta {db_:.4f})", flush=True)
                if go_ == "cool" and nb_ >= 1.0:
                    ANN["phase"] = "done"; ANN["t_end"] = len(JF_X); PLS[0] = 0; PLT[0] = len(JF_X); d2_streak = 0
                    print(f"ANNEAL DONE at T=1, calls/chain {calls:.0f}: ordinary plateau stop on post-anneal data from here", flush=True)
        if args.stop_calls > 0:                   # 2026-10-25 matched-budget CONTROL: ignore the stop rule, stop at a fixed call budget
            stop = calls >= args.stop_calls; arr_calls = calls if stop else arr_calls
        if it % (10 * args.diag_every) == 0 or stop:
            print(f"[{method}] it={it} calls/chain={calls:.0f} -logp med={np.median(nlp):.2f} (truth {np.median(NLP_TRUE):.2f}) "
                  f"kappa(M)={kM:.2f} mmW={mm_len} frob={fM:.3f} eps={eps:.3g} L={Lmom:.3g} me={MEAS[0]} EEVPD={ev_log:.2e} equi={eq_log:.2e} "
                  f"wout={w_out:.2f} FDres={fdr_:.3f} sur_err={e1:.3f}/{e2:.3f} "
                  f"Lval={la[0]:.3g} Ldir={la[1]:.3g} " + (f"DArej={DA['nrej'] / max(DA['n'], 1):.3f} " if args.explore_da else "") + (f"kap={KAP[0]:.3g} beta={BETA[0]:.3g} " if (args.eev_true or args.eev_curv) else "") +
                  f"t={time.time()-t0:.0f}s", flush=True)
        if args.rolling_stop and method == "sparse" and len(JF_L) != RS_STATE["nl"]:   # 2026-11-02: rolling stop, once per new measurement
            RS_STATE["nl"] = len(JF_L)
            # one D2 per MEASUREMENT (several measurements can land between two passes here): D2 at index m uses JF_L[:m],
            # exactly as stop_D2() would have at that measurement (fix 2026-11-02: one value per pass undercounted ~4x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                FLall_ = np.nanmean(np.concatenate(JF_L).reshape(-1, N, args.k), 2) if JF_L else np.zeros((0, N))
            for m_ in range(max(RS_STATE["n"], 0) + 1, len(FLall_) + 1):
                if m_ < 50: RS_STATE["d2"].append(np.inf); continue
                w1_, w2_ = -FLall_[m_ - 50:m_ - 25].ravel(), -FLall_[m_ - 25:m_].ravel(); w1_, w2_ = w1_[np.isfinite(w1_)], w2_[np.isfinite(w2_)]
                if len(w1_) < N or len(w2_) < N: RS_STATE["d2"].append(np.inf); continue
                iq_ = np.subtract(*np.percentile(np.r_[w1_, w2_], [75, 25])); RS_STATE["d2"].append(float(abs(np.median(w2_) - np.median(w1_)) / max(iq_, 1e-12)))
            RS_STATE["n"] = len(FLall_); W_ = args.rolling_W
            if os.environ.get("GFL_RS_DEBUG") and len(RS_STATE["d2"]) % 10 == 0:
                print(f"  RS_DEBUG meas {len(JF_L)} d2_hist {len(RS_STATE['d2'])} last_d2 {RS_STATE['d2'][-1]:.3g} PREQ {len(PREQ)} "
                      f"calls {calls:.0f}", flush=True)
            if len(RS_STATE["d2"]) >= W_ and len(PREQ) >= 2 * W_:
                d2w = np.asarray(RS_STATE["d2"][-W_:]); pa_, pb_ = np.asarray(PREQ[-2 * W_:-W_]), np.asarray(PREQ[-W_:])
                se_ = float(np.sqrt(pa_.var() / W_ + pb_.var() / W_)); _fe = np.asarray(force_eps[-W_:]) if force_eps else np.ones(1)
                stalled_ = bool(force_eps) and np.median(_fe) < 1e-3 * max(force_eps)
                ok_ = bool(np.all(d2w < args.d2_thr) and (pa_.mean() - pb_.mean() < 2 * se_) and pb_.mean() < args.rolling_preq_max and not stalled_)
                wg_ = None
                if ok_ and args.rolling_width:                    # 2026-11-12: expansion guard (no calls, no fit)
                    wg_ = doubling_diag()
                    ok_ = wg_ is not None and wg_["g"] < 2 * wg_["g_se"]
                if ok_ and RS_STATE["fired"] is None:
                    RS_STATE["fired"] = calls
                    print(f"ROLLING-STOP {'(shadow: would stop)' if args.rolling_stop == 2 else ''} step {it}, {calls:.0f} calls/chain: "
                          f"D2 max over last {W_} {d2w.max():.3f} < {args.d2_thr}; preq {pa_.mean():.3f} -> {pb_.mean():.3f} "
                          f"(2 SE {2 * se_:.3f}, cap {args.rolling_preq_max})" + (f"; width growth {wg_['g']:+.4f} +- {wg_['g_se']:.4f}" if wg_ else ""), flush=True)
                if ok_ and args.rolling_stop == 1 and not stop:
                    stop = True; arr_calls = arr_calls if arr_calls is not None else calls
        if args.equiv_stop and method == "sparse" and len(JF_L) != EQ_STATE["nl"] and not stop:   # 2026-11-13: equivalence stop
            EQ_STATE["nl"] = t_ = len(JF_L); P_ = 1 + d + d * (d + 1) // 2; tmin_ = max(8, 4 * int(np.ceil(P_ / (N * args.k))))
            if t_ >= tmin_:
                a0_, h0_ = t_ // 2, t_ // 4
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    FLm_ = np.nanmean(np.concatenate(JF_L).reshape(-1, N, args.k), 2)
                fa_, fh_ = -FLm_[a0_:t_].ravel(), -FLm_[h0_:a0_].ravel(); fa_, fh_ = fa_[np.isfinite(fa_)], fh_[np.isfinite(fh_)]
                iq_ = np.subtract(*np.percentile(np.r_[fa_, fh_], [75, 25])); d2e_ = abs(np.median(fa_) - np.median(fh_)) / max(iq_, 1e-12)
                if d2e_ < args.d2_thr:
                    XA_ = np.stack([np.asarray(x_)[::args.k] for x_ in JF_X[a0_:t_]]); XH_ = np.stack([np.asarray(x_)[::args.k] for x_ in JF_X[h0_:a0_]])
                    _, Qe_ = np.linalg.eigh(np.cov(XA_.reshape(-1, d).T) + 1e-12 * np.eye(d))
                    def _eq(ca, ch):
                        a_, h_ = XA_[:, ca].reshape(-1, d) @ Qe_, XH_[:, ch].reshape(-1, d) @ Qe_
                        a_, h_ = a_[np.isfinite(a_).all(1)], h_[np.isfinite(h_).all(1)]; sa_ = a_.std(0)
                        return np.abs(a_.mean(0) - h_.mean(0)) / sa_, np.abs(np.log(sa_ / h_.std(0)))
                    m0_, w0_ = _eq(np.arange(N), np.arange(N)); rg_ = np.random.default_rng(t_)
                    bs_ = [_eq(rg_.integers(0, N, N), rg_.integers(0, N, N)) for _ in range(100)]
                    mub_ = float(np.max(m0_ + 2 * np.std([b_[0] for b_ in bs_], 0))); wub_ = float(np.max(w0_ + 2 * np.std([b_[1] for b_ in bs_], 0)))
                    if mub_ < args.equiv_dmu and wub_ < args.equiv_dlw and EQ_STATE["fired"] is None:
                        EQ_STATE["fired"] = calls
                        print(f"EQUIV-STOP {'(shadow: would stop)' if args.equiv_stop == 2 else ''} step {it}, measurement {t_}, {calls:.0f} calls/chain: "
                              f"D2 {d2e_:.3f} < {args.d2_thr}; mean-drift ub {mub_:.3f} < {args.equiv_dmu}; |dlog width| ub {wub_:.3f} < {args.equiv_dlw}", flush=True)
                        if args.equiv_stop == 1:
                            stop = True; arr_calls = arr_calls if arr_calls is not None else calls
        if stop:
            if args.rolling_stop == 2 and RS_STATE["fired"] is not None:
                print(f"ROLLING-STOP shadow summary: rolling rule at {RS_STATE['fired']:.0f} calls/chain vs current rule at {calls:.0f}", flush=True)
            print(f"STOP at step {it}, {calls:.0f} calls/chain (arrival {arr_calls:.0f})", flush=True)
            if len(DIAGLOG) >= 2 and all(r_[4] > r_[8] for r_ in DIAGLOG[-2:]):   # truth-free Stein check with paid FDs, two checks running: ensemble not in equilibrium at the stop
                print(f"EXPLORE_NONEQ: eqT max|t| {DIAGLOG[-1][4]:.1f} > z_crit {DIAGLOG[-1][8]:.2f} at the stop (hand-off population "
                      f"likely too narrow/biased; production must mix it out -- expect a large tau / PROD_UNCONVERGED)", flush=True)
            break
    _it_dt = time.time() - _it_t
    if args.ckpt_deadline > 0 and time.time() + 2 * _it_dt > args.ckpt_deadline:
        ckpt_save(it); save(); print(f"CKPT_EXIT at it {it}, {calls:.0f} calls/chain (deadline)", flush=True); _BT.hard_exit(3) if _POOLED else sys.exit(3)   # 2026-11-15: rc 3 survives (no teardown segfault)
    if args.ckpt_every > 0 and time.time() - _CKPT_T > args.ckpt_every:
        ckpt_save(it); _CKPT_T = time.time()
    if os.environ.get("GFL_CKPT_EXIT_AT") and it == int(os.environ["GFL_CKPT_EXIT_AT"]):       # resume test only
        ckpt_save(it); sys.exit(3)
else:
    if args.stop_rule == "plateau" and args.stop_calls <= 0:
        print(f"EXPLORE_UNCONVERGED: budget ({args.nsteps} steps, {calls:.0f} calls/chain) reached before the plateau stop -- "
              f"plateau streak {PLS[0]}, D2 streak {d2_streak} (stagnation: training data may not cover the posterior)", flush=True)
    if args.stop_rule == "doubling" and args.stop_calls <= 0:
        dl_ = DBLLOG[-1] if DBLLOG else (np.nan,) * 8
        print(f"EXPLORE_UNCONVERGED: budget ({args.nsteps} steps, {calls:.0f} calls/chain) reached before the doubling stop -- last check: "
              f"width growth {dl_[1]:+.4f} +- {dl_[2]:.4f}, preq gain {dl_[3]:+.4f} +- {dl_[4]:.4f}, D2 streak {d2_streak} (training data may not cover the posterior)", flush=True)

if _TIMING:
    _nm = max(TM.get("n_meas", 1), 1)
    print("TIMING (s total | s per measurement): " + "  ".join(f"{k_} {v_:.1f}|{v_ / _nm:.3f}" for k_, v_ in TM.items() if k_ != "n_meas")
          + f"  n_meas {_nm}  wall {time.time() - t0:.1f}", flush=True)
save()
if method == "sparse" and _POOLED:              # no analytic gradient: the held-out force check is skipped, the rows are still saved
    cos_ = rel_ = np.full(1, np.nan)
    print(f"FINAL (pooled target, no held-out force check): NN steps {nn_steps} NN time {nn_time:.0f}s; calls/chain {calls:.0f}", flush=True)
elif method == "sparse":
    XF = jnp.asarray(XTRUE[:5000]); gs_ = f_grad(params, norm, XF) @ SIG_H; gt_ = grad_logp(XF) @ SIG_H
    cos_ = np.asarray(jnp.sum(gs_ * gt_, 1) / (jnp.linalg.norm(gs_, axis=1) * jnp.linalg.norm(gt_, axis=1)))
    rel_ = np.asarray(jnp.linalg.norm(gs_ - gt_, axis=1) / jnp.linalg.norm(gt_, axis=1))
    print(f"FINAL held-out force (5000 true draws, truth-whitened): cos med {np.median(cos_):.3f} "
          f"frac<0.5 {np.mean(cos_ < .5):.3f} rel med {np.median(rel_):.3f} p95 {np.percentile(rel_, 95):.2f} "
          f"p99 {np.percentile(rel_, 99):.2f}; NN steps {nn_steps} "
          f"NN time {nn_time:.0f}s; calls/chain {calls:.0f}", flush=True)
if method == "sparse":
    if True:                              # actual paid rows, both losses
        np.savez(args.out.replace(".npz", "_rows.npz"), VX=np.concatenate(JV_X), VY=np.concatenate(JV_Y), PX=PRE_X, PY=PRE_Y,
                 FX=np.concatenate(JF_X), FV=np.concatenate(JF_V), FG=np.concatenate(JF_G),
                 FL=np.concatenate(JF_L), PD=np.concatenate(JF_PD) if JF_PD else np.zeros(0), diaglog=np.array(DIAGLOG), cg_res=np.array(CG_RES), classlog=np.array(CLASSLOG), PFX=PRE_FX, PFV=PRE_FV, PFG=PRE_FG, costlog=np.array(COSTLOG), dbllog=np.array(DBLLOG), SV=np.concatenate(JF_SV) if JF_SV else np.zeros(0), TV=np.concatenate(JF_TV) if JF_TV else np.zeros(0), calls=calls * N, nn_steps=nn_steps, nn_time=nn_time,
                 arr_calls=-1 if arr_calls is None else arr_calls * N, arr_step=-1 if arr_step is None else arr_step,
                 stop_hist=np.array(stop_hist), probelog=np.array(PROBELOG), probe_calls=probe_calls,
                 klog=np.array(KLOG), k0check=np.array(K0CHECK), FL_sur=np.concatenate(JF_S) if JF_S else np.zeros(0, bool), pairlog=np.array(PAIRLOG), econlog=np.array(ECONLOG), val0log=np.array(VAL0LOG), FP=np.concatenate(JF_P), VP=np.concatenate(JV_P), x_true=XTRUE[:5000],
                 d5_rel_last=D5_REL[0] if D5_REL[0] is not None else np.empty(0), d5_time=np.array(D5_TIME),
                 hold_cos=cos_, hold_rel=rel_, anneallog=np.array([r_[:2] + (1 if r_[2] == "heat" else 0,) + r_[3:] for r_ in ANN["log"]]))
if args.save_buffer and method == "sparse":
    np.savez(args.out.replace(".npz", "_buffer.npz"), BX=np.asarray(BX[:nvalid]), BV=np.asarray(BV[:nvalid]),
             BG=np.asarray(BG[:nvalid]), BS=np.asarray(BS[:nvalid]),
             hold_x=np.concatenate(held_y), hold_u=np.concatenate(held_u), m=np.asarray(m), Lc=np.asarray(Lc),
             norm_m=np.asarray(norm[0]), norm_Linv=np.asarray(norm[1]), eps=eps, Lmom=Lmom)
print("saved", args.out)
_BT.hard_exit(0) if _POOLED else None    # 2026-11-15: skip the teardown segfault (job 61370719)
