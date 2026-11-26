"""Exploration stop rules as pure functions of the paid exploration history (no calls, no fits).

equiv_stop -- the equivalence stop (LESSONS 20).  At measurement t (t >= 4 ceil(P / (N k)), P = 1 + d + d(d+1)/2 = what one
measurement's FD rows can determine of the quadratic baseline), compare the last doubling A = (t/2, t] with H = (t/4, t/2]:
  energy  D2 = |median(-log p)_A - median(-log p)_H| / IQR(A u H) < d2_thr
  mean    95% upper bound (chain bootstrap) of |mean_A - mean_H| per principal axis of A, in sd_A units, < dmu
  width   95% upper bound of |log(sd_A / sd_H)| per principal axis, < dlw
"Not significantly changed" is not enough (short windows have no power: LESSONS 20); the upper bounds must be inside the margins.
The margins (0.2 sd, 0.1 in log width) are what production tolerated in the cut-30 w0wa+mnu run (job 61217135).
The same rule runs inside the research explorer as `sparsefd_mclmc.py --equiv_stop 1`.
"""
import numpy as np


def equiv_check(FL, X, t, d2_thr=0.15, dmu=0.2, dlw=0.1, B=100, seed=None):
    """FL: (M, N) chain log p per measurement; X: (M, N, d) chain states.  Decision at measurement t (1-based count of measurements
    used).  Returns (stop: bool, info: dict)."""
    M, N, d = X.shape; a0, h0 = t // 2, t // 4
    fa, fh = -FL[a0:t].ravel(), -FL[h0:a0].ravel(); fa, fh = fa[np.isfinite(fa)], fh[np.isfinite(fh)]
    iq = np.subtract(*np.percentile(np.r_[fa, fh], [75, 25])); D2 = float(abs(np.median(fa) - np.median(fh)) / max(iq, 1e-12))
    if D2 >= d2_thr:
        return False, dict(t=t, D2=D2)
    A, H = X[a0:t], X[h0:a0]
    _, Q = np.linalg.eigh(np.cov(A.reshape(-1, d).T) + 1e-12 * np.eye(d))
    def st(ca, ch):
        a_, h_ = A[:, ca].reshape(-1, d) @ Q, H[:, ch].reshape(-1, d) @ Q
        a_, h_ = a_[np.isfinite(a_).all(1)], h_[np.isfinite(h_).all(1)]; sa = a_.std(0)
        return np.abs(a_.mean(0) - h_.mean(0)) / sa, np.abs(np.log(sa / h_.std(0)))
    m0, w0 = st(np.arange(N), np.arange(N)); rng = np.random.default_rng(t if seed is None else seed)
    bs = [st(rng.integers(0, N, N), rng.integers(0, N, N)) for _ in range(B)]
    mub = float(np.max(m0 + 2 * np.std([b[0] for b in bs], 0))); wub = float(np.max(w0 + 2 * np.std([b[1] for b in bs], 0)))
    return (mub < dmu and wub < dlw), dict(t=t, D2=D2, mean_drift_ub=mub, log_width_ub=wub)


def t_min(d, N, k=1):
    P = 1 + d + d * (d + 1) // 2
    return max(8, 4 * int(np.ceil(P / (N * k))))


def replay_equiv(rows_npz, N, k=1, every=1, **kw):
    """first measurement at which equiv_check fires on a finished exploration (<P>_rows.npz), checked every `every` measurements
    (the research explorer checks at its diag cadence, every 4 measurements, and its history includes the initial measurement, so
    its checks fall on t = 1, 5, 9, ...: pass every=4).  Returns (t or None, info)."""
    R = np.load(rows_npz, allow_pickle=True); M = len(R["FL"]) // (N * k); d = R["FX"].shape[1]
    FL = np.nanmean(R["FL"][:M * N * k].reshape(M, N, k), 2); X = R["FX"][:M * N * k].reshape(M, N, k, d)[:, :, 0]
    for t in range(t_min(d, N, k), M + 1):
        if (t - 1) % every:
            continue
        ok, info = equiv_check(FL, X, t, **kw)
        if ok:
            return t, info
    return None, {}
