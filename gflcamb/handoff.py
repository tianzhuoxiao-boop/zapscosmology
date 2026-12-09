"""Hand-off: from the explorer's paid rows to production inputs.  No true calls.

band     a state is in the typical set if -log p < median(-log p over the last quarter of paid values) + chi2_d(.9999)/2
train    in-band value rows, FD rows at in-band states, fast-gradient rows in band
metric   xm = best in-band paid value row, Sigma = covariance of the in-band measured states
ensemble production start states: 'last' = the last n in-band measured states (default: a sample of the explorer's late cloud,
         no chain frozen at a band edge -- RESULTS sec. 184) or 'fps' = farthest-point design over in-band states (old default).
"""
import numpy as np
from .stops import band_lim


def handoff(rows, target, n="auto", ensemble="last", say=print):
    d, k = target.d, int(rows["k"])
    if n == "auto":                  # 2026-12-05 production chains = MPI pool (one wave per transition, no idle or spill-over workers)
        import os
        pool = int(os.environ.get("SLURM_NTASKS", "0")) - 1 if getattr(target, "pooled", False) else 0
        n = pool if pool > 0 else 256
        say(f"POOL production: {n} chains" + (f" = {pool} workers (one wave per transition)" if pool > 0 else " (unpooled target)"))
    VX, VY, FX, FV, FG, FL = (rows[a] for a in ("VX", "VY", "FX", "FV", "FG", "FL"))
    lim = band_lim(VY, d)
    bv = (-VY < lim) & target.inbox(VX)                                   # NaN fails the comparison
    st = np.nanmean(FL.reshape(-1, k), 1); Xs = FX[::k]
    ok = (-st < lim) & target.inbox(Xs)
    bf = np.repeat(ok, k) & np.isfinite(FG)
    S, Ls = Xs[ok], st[ok]
    C = np.cov(S.T)
    if ensemble == "last":
        E = S[-n:]
    elif ensemble == "fps":
        Lc = np.linalg.cholesky(C); Sw = np.linalg.solve(Lc, S.T).T
        sel = [int(np.argmax(Ls))]; dm = np.sum((Sw - Sw[sel[0]]) ** 2, 1)
        for _ in range(n - 1):
            j = int(np.argmax(dm)); sel.append(j); dm = np.minimum(dm, np.sum((Sw - Sw[j]) ** 2, 1))
        E = S[sel]
    else:
        raise KeyError(f"unknown ensemble {ensemble!r}")
    GX, GG = rows.get("GX"), rows.get("GG")
    if GX is not None and len(GX):
        gin = target.inbox(GX)                                             # gradient rows: in the box (their values are not stored)
        GX, GG = GX[gin], GG[gin]
    say(f"HANDOFF band -log p < {lim:.2f}: {bv.sum()} value rows, {bf.sum()} FD rows, {ok.sum()} in-band states, ensemble {ensemble} {len(E)}")
    return dict(train=dict(X=VX[bv], Y=VY[bv], DX=FX[bf], DV=FV[bf], DG=FG[bf], GX=GX, GG=GG, fast_idx=rows.get("fast_idx")),
                xm=VX[bv][np.argmax(VY[bv])], Sigma=C, ensemble=E, calls=rows["calls"], sur0=rows.get("sur0"))
