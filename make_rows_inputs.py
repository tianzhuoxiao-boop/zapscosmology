"""Joint-loss exploration rows (<run>_rows.npz) -> run_real.py inputs, reusing the ACTUAL paid rows.
Value rows: every paid (x +- h v, log p) inside the chi2_d band of the best paid value (+ in-band init rows PX/PY if saved).
FD rows   : every paid (x, v, g) whose state (mean of its two endpoint values) is inside the band.
Ensemble  : 256 farthest-point states among the in-band FD states.  Boot: best point + band cov.
usage: python make_rows_inputs.py <run>_rows.npz <out prefix> [bench name, default pocorosen] [band max|med]"""
import os, sys, numpy as np
from scipy.stats import chi2
import bench_targets as BT
R = np.load(sys.argv[1]); pre = sys.argv[2]
T = BT.build("bench:" + (sys.argv[3] if len(sys.argv) > 3 else "pocorosen"), verbose=False); d = T.d
inbox = lambda X_: np.all((X_ >= T.lo) & (X_ <= T.hi), 1)   # 2026-10-26: general (asymmetric) prior box; was |x| <= hi[0]
BAND = sys.argv[4] if len(sys.argv) > 4 else "max"
if BAND == "med":   # sec. 123: anchor on the TYPICAL set (median -log p of the last quarter of paid values), not the max.
    # On a funnel the max paid log p sits deep in the neck and log p falls (d-1)/2 per unit v, so a band from the max
    # dropped every mouth row (funnel20: kept v <= .76 at q99 of 2.8 paid) and production never learned the mouth.
    vy = R["VY"][np.isfinite(R["VY"])]; vy = vy[-max(1, len(vy) // 4):]   # finite only: k0_free states pay no values
    lim = np.median(-vy) + chi2.ppf(0.9999, d) / 2
else:
    lim = -np.nanmax(R["VY"]) + chi2.ppf(0.9999, d) / 2            # NaN = unpaid (sparsefd --adaptk); never used
bv = (-R["VY"] < lim) & inbox(R["VX"])
if os.environ.get("GFL_ROWS") == "all": bv = np.isfinite(R["VY"]) & inbox(R["VX"])   # 2026-11-05 test: no band on explorer value/FD rows
k = int(np.argmax(np.any(R["FX"] != R["FX"][0], 1)))          # FD rows per state (sparsefd repeats the state k times);
# 2026-10-25: was hard-coded 4 -> with --k 1 (cold_pipe6/7) every band decision averaged 4 DIFFERENT states and the
# ensemble used every 4th state only
with np.errstate(invalid="ignore"):
    import warnings; warnings.simplefilter("ignore", RuntimeWarning)
    st = np.nanmean(R["FL"].reshape(-1, k), 1)                      # per-STATE paid value (k rows stay together)
ok_s = (-st < lim) & inbox(R["FX"][::k])          # same rule as the d2d5 stopping check
bf = np.repeat(ok_s, k) & np.isfinite(R["FG"])                      # paid FD rows only
if os.environ.get("GFL_ROWS") == "all": bf = np.repeat(inbox(R["FX"][::k]), k) & np.isfinite(R["FG"])
S = R["FX"][::k][ok_s]; Ls = st[ok_s]                               # in-band measured states, their PAID log p
C = np.cov(S.T); L = np.linalg.cholesky(C); Sw = np.linalg.solve(L, S.T).T
sel = [int(np.argmax(Ls))]                                          # old seed: the max-density state (funnel: deepest neck -> frozen chain)
if os.environ.get("GFL_ENS") == "fpsmed": sel = [int(np.argmin(np.abs(Ls - np.median(Ls))))]   # 2026-11-05: seed at a TYPICAL state
dm = np.linalg.norm(Sw - Sw[sel[0]], axis=1)
for _ in range(255):
    j = int(np.argmax(dm)); sel.append(j); dm = np.minimum(dm, np.linalg.norm(Sw - Sw[j], axis=1))
TX, TY = R["VX"][bv], R["VY"][bv]
if "PY" in R.files and len(R["PY"]):              # init (e.g. EL2O) rows: already paid (charged with the init), same band
    bp = (-R["PY"] < lim) & inbox(R["PX"])
    TX, TY = np.concatenate([TX, R["PX"][bp]]), np.concatenate([TY, R["PY"][bp]])
    print(f"+ {bp.sum()}/{len(bp)} in-band init rows added to the hand-off value rows")
DX_, DV_, DG_ = R["FX"][bf], R["FV"][bf], R["FG"][bf]
if "PFG" in R.files and len(R["PFG"]):           # BFGS FD gradient rows (already paid, charged with the init): same band
    from numpy.linalg import cholesky as _ch
    _L = _ch(C); _m = np.sum(np.linalg.solve(_L, (R["PFX"] - S.mean(0)).T) ** 2, 0); bpf = _m <= chi2.ppf(0.9999, d)
    DX_, DV_, DG_ = np.concatenate([DX_, R["PFX"][bpf]]), np.concatenate([DV_, R["PFV"][bpf]]), np.concatenate([DG_, R["PFG"][bpf]])
    print(f"+ {bpf.sum()}/{len(bpf)} in-band BFGS derivative rows added to the hand-off FD rows")
np.savez(pre + "_train.npz", X=TX, Y=TY, calls=int(R["calls"]), DX=DX_, DV=DV_, DG=DG_)
if os.environ.get("GFL_ENS", "fps") == "last":   # 2026-11-04: production starts = the explorer's own last measured states (T=1, typical),
    _St = R["FX"][::k][ok_s]          # 2026-11-05: IN-BAND states only (same typical-set band as the rows); unfiltered, funnel20 kept
    _X = _St[-256:]                   # surrogate-optimistic mouth states 20-55 nats past the band -> stuck production chains
    print(f"hand-off ensemble: last {len(_X)} measured states (GFL_ENS=last) instead of 256 farthest-point states")
    np.savez(pre + "_ens.npz", X=_X)   # not the farthest-point design: that picks band EDGES (funnel: every start in the mouth, the
else:                                  # densest neck state as row 0 -> a chain frozen for the whole production)
    np.savez(pre + "_ens.npz", X=S[sel])
np.savez(pre + "_boot.npz", xm=R["VX"][bv][np.argmax(R["VY"][bv])], Sigma=C, gn_iters=0, gn_calls=0, pnames=np.array(T.pnames))
print(f"{sys.argv[1]}: arrival {int(R['arr_calls']):,} calls, total exploration {int(R['calls']):,} calls; {bv.sum()} value rows, {bf.sum()} FD rows, "
      f"{len(S)} in-band states, 256 ensemble")
