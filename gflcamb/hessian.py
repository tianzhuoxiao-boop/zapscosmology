"""Noise-resolved final Hessian at the optimum (2026-11-18; prototype + CAMB test in gradfree_laps/runs_camb/gfl_init/noise_scale).

Why (job 61553805): near the CAMB optimum Newton's FD Hessian is noise-dominated.  Its step is a fraction of a frame built from the
Hessian itself (narrow frame -> tiny step -> noisy, stiff curvature -> narrow frame), CAMB roughness eps grows with spacing, and
the optimum's own value is biased high (argmax of noisy values, +0.5..1.1e-3 nats), adding 2 delta / h^2 to every 3-point second
difference.  On pact_lowl_lift_hsc the old Laplace slow widths were 0.03-0.47 of the chain's; this one gives 0.93-1.13 (job 61563399).

Method (no tolerances; two rounds; a generator for gflcamb.newton.drive1):
  frame   fixed, independent of the Hessian: per-axis reference scales D (the init's ref-draw sds, or a reference covariance's).
  round 1 along each slow axis k, 9-point equally spaced tables at spacings u_m = 2^-m D_k (m = 0..M-1), nested (shared points
          are evaluated once).  From table m:
            eps_m   ECnoise (More & Wild 2011) at that spacing,
            D2(h)   CENTRE-FREE second difference at h = 2 u_m:  [f(2h) + f(-2h) - f(h) - f(-h)] / (3 h^2) = f'' + (5/12) f'''' h^2,
                    noise sd 2 eps / (3 h^2): the selected optimum's value never enters a derivative.
          truncation at h from the next coarser table (Richardson): D2(2h) - D2(h) = (5/4) f'''' h^2  ->  |D2(2h) - D2(h)| / 3.
          step h* = argmin over valid scales of truncation + noise (both from the Taylor expansion of this stencil).
  round 2 slow-slow cross terms with the centre-free 4-point stencil [f(++) + f(--) - f(+-) - f(-+)] / (4 h_i h_j); fast rows from
          the exact fast partials differenced along each axis (slow axes: round-1 points; fast axes: step hz_fast x D, the
          existing implementation choice); everything at h* AND at 2h* (stability report).
  box     (the OPEN box, newton.open_box: CAMB fails at mnu = 0 exactly) any stencil that would leave it is moved inside along the offending axes, as newton.hess_points does (a moved
          centre is a fresh evaluation).  A slow scale whose table cannot fit in the box at all is not a candidate.
Returns A (= -Hessian, x units) at h* and 2h*, steps, eps, and the slow-block noise bound in the D frame (Bandeira & van Handel:
2 x max row norm of the entry-noise matrix) for newton.laplace_cov's unresolved-direction floor."""
import numpy as np

from .newton import ecnoise

EPS = np.finfo(float).eps


def _ecnoise(row):
    e, inf = ecnoise(np.asarray(row, float)[None]); return float(e[0]), int(inf[0])


def _fit(c, reach, lo, hi):
    """centre coordinate moved so that [c - reach, c + reach] lies in [lo, hi]; None if the box is narrower than 2 reach."""
    a = (lo if lo is not None else -np.inf) + reach; b = (hi if hi is not None else np.inf) - reach
    return None if a > b else float(min(max(c, a), b))


def final_hessian(x, D, S, F, f_ref, hz_fast, lo=None, hi=None, M=7, say=print):
    d = len(x); S = [int(k) for k in S]; F = [int(k) for k in F]; D = np.asarray(D, float)
    L = (lambda k: None if lo is None or not np.isfinite(lo[k]) else lo[k]); H = (lambda k: None if hi is None or not np.isfinite(hi[k]) else hi[k])
    pts, key = [], {}
    def add(z):                                                     # dedupe exact repeats (nested tables share points bit-exactly)
        b = z.tobytes()
        if b not in key: key[b] = len(pts); pts.append(z.copy())
        return key[b]
    add(x)
    # ---------------------------------------------------------------- round 1: nested tables along the slow axes
    tab = {}                                                        # (k, m) -> (centre coordinate, 9 point indices) or None
    for k in S:
        for m in range(M):
            u = 2.0 ** -m * D[k]; c = _fit(x[k], 4 * u, L(k), H(k))
            if c is None: tab[k, m] = None; continue
            idx = []
            for q in range(-4, 5):
                z = x.copy(); z[k] = c + q * u; idx.append(add(z))
            tab[k, m] = (c, idx)
    Y, G = yield np.array(pts)
    if not np.all(np.isfinite(Y)):                                  # 2026-11-19 diagnostic only: dump round-1 stencil when any log p is non-finite
        try:
            import os
            fn = os.environ.get("GFL_HESS_DUMP", "final_hessian_round1_dump.npz")
            np.savez(fn, x=x, D=D, S=np.asarray(S), lo=np.asarray(lo if lo is not None else []), hi=np.asarray(hi if hi is not None else []),
                     pts=np.array(pts), Y=np.asarray(Y), f_ref=f_ref)
            say(f"  final Hessian: {int(np.sum(~np.isfinite(Y)))}/{len(Y)} non-finite log p; stencil dumped to {fn}")
        except Exception as e:
            say(f"  final Hessian: dump failed: {e}")
    choice = {}; h1 = np.zeros(d); eps1 = np.zeros(d)
    for k in S:
        rows = []
        for m in range(M):
            h = 2 * 2.0 ** -m * D[k]
            if tab[k, m] is None:
                rows.append(dict(m=m, h=h, eps=np.nan, inf=3, D2=np.nan)); continue
            T = Y[tab[k, m][1]]
            e, inf = _ecnoise(T) if np.all(np.isfinite(T)) else (np.nan, 3)
            e = max(e, EPS * max(1.0, abs(f_ref))) if inf == 1 else np.nan
            D2 = (T[8] + T[0] - T[6] - T[2]) / (3 * h * h) if np.all(np.isfinite(T[[0, 2, 6, 8]])) else np.nan
            rows.append(dict(m=m, h=h, eps=e, inf=inf, D2=D2))
        best, Eb = None, np.inf
        for m in range(1, M):
            r, rc = rows[m], rows[m - 1]
            if np.isfinite(r["D2"]) and np.isfinite(rc["D2"]) and np.isfinite(r["eps"]):
                E = abs(rc["D2"] - r["D2"]) / 3 + 2 * r["eps"] / (3 * r["h"] ** 2)
                if E < Eb: best, Eb = m, E
        if best is None:                                            # no resolved pair: the finest scale with a finite D2
            fin = [m for m in range(M) if np.isfinite(rows[m]["D2"])]
            best = fin[-1] if fin else None
            say(f"  final Hessian: axis {k}: no noise-resolved scale; " + (f"using scale {best}" if fin else "no finite stencil"))
        choice[k] = dict(m=best, rows=rows, E=Eb)
        if best is not None:
            h1[k] = rows[best]["h"]; eps1[k] = rows[best]["eps"] if np.isfinite(rows[best]["eps"]) else 0.0
    for k in F:
        h1[k] = hz_fast * D[k]
    # ---------------------------------------------------------------- round 2: cross terms + fast axes, at h* and 2h*
    pairs = [(a, b) for ia, a in enumerate(S) for b in S[ia + 1:]]
    sg = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    pts, key = [], {}; plan = {}
    for sc in (1, 2):
        for a, b in pairs:
            ca, cb = _fit(x[a], sc * h1[a], L(a), H(a)), _fit(x[b], sc * h1[b], L(b), H(b))
            if ca is None or cb is None or not (h1[a] > 0 and h1[b] > 0): plan[sc, a, b] = None; continue
            idx = []
            for sa, sb in sg:
                z = x.copy(); z[a] = ca + sa * sc * h1[a]; z[b] = cb + sb * sc * h1[b]; idx.append(add(z))
            plan[sc, a, b] = idx
        for k in F:
            ck = _fit(x[k], sc * h1[k], L(k), H(k))
            if ck is None: plan[sc, k] = None; continue
            idx = []
            for sk in (1, -1):
                z = x.copy(); z[k] = ck + sk * sc * h1[k]; idx.append(add(z))
            plan[sc, k] = idx
    Y2, G2 = yield (np.array(pts) if pts else np.zeros((0, d)))
    out = {}; Fi = {k: i for i, k in enumerate(F)}
    for sc in (1, 2):
        A = np.full((d, d), np.nan); nbad = 0
        for k in S:                                                 # slow diagonal + slow-fast rows from round 1
            m = None if choice[k]["m"] is None else choice[k]["m"] - (sc - 1)
            if m is None or m < 0 or tab[k, m] is None: continue
            idx = tab[k, m][1]; h = 2 * 2.0 ** -m * D[k]
            A[k, k] = -(Y[idx[8]] + Y[idx[0]] - Y[idx[6]] - Y[idx[2]]) / (3 * h * h)
            if len(F) and G is not None:
                A[k, F] = A[F, k] = -(G[idx[6]] - G[idx[2]]) / (2 * h)
        for a, b in pairs:
            idx = plan[sc, a, b]; v = Y2[idx] if idx is not None else np.full(4, np.nan)
            if np.all(np.isfinite(v)):
                A[a, b] = A[b, a] = -(v[0] + v[1] - v[2] - v[3]) / (4 * sc * h1[a] * sc * h1[b])
            else:
                nbad += 1; A[a, b] = A[b, a] = 0.0                  # unmeasurable cross term: no coupling (reported)
        if len(F):
            HF = np.full((len(F), len(F)), np.nan)
            for k in F:
                idx = plan[sc, k]
                if idx is not None: HF[Fi[k]] = -(G2[idx[0]] - G2[idx[1]]) / (2 * sc * h1[k])
            A[np.ix_(F, F)] = 0.5 * (HF + HF.T)
        out[sc] = (A, nbad)
    # slow-block noise bound in the D frame (z = x / D), for newton.laplace_cov's unresolved-direction floor
    hz = np.where(D > 0, h1 / D, 0.0)
    if len(S):
        E = np.zeros((len(S), len(S)))
        for ia, a in enumerate(S):
            for ib, b in enumerate(S):
                if hz[a] > 0 and hz[b] > 0:
                    E[ia, ib] = 2 * eps1[a] / (3 * hz[a] ** 2) if a == b else max(eps1[a], eps1[b]) / (2 * hz[a] * hz[b])
        lam = float(2 * np.sqrt(np.max(np.sum(E ** 2, 1))))
    else:
        lam = 1e-300
    return dict(A=out[1][0], A2=out[2][0], nbad=(out[1][1], out[2][1]), h=h1, eps=eps1, lam=lam, choice=choice)
