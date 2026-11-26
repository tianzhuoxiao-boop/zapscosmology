"""Ensemble Kalman Inversion basin-finder for the d=37 aniso target.

Derivative-free: only forward residual evaluations, J per iteration.  Follows
the user's production implementation (eki_cobaya_bao_sn_act_lens_poolmpi.py):
stochastic EKI in whitened observation space (Gamma = I), solved in the J x J
particle subspace, with Iglesias-style adaptive tempering chosen so the ESS of
w_j = exp(-s Phi_j) stays above ess_frac * J and cumulative temperature -> 1.

    z_j <- z_j - Czr (Crr + alpha I)^-1 (r_j - sqrt(alpha) eta_j)

The target's log density is exactly -0.5 ||r||^2, so a residual evaluation IS a
log-density evaluation: EKI costs J true calls per iteration -- the same price
as one unadjusted LAPS step -- and the log densities it produces come free with
the positions, so the surrogate's first training set costs nothing extra.
"""
import numpy as np
from scipy.linalg import solve_triangular


def residual_fn(t):
    """r(X) with logdensity(x) = -0.5 ||r(x)||^2 (+ const).

    Targets may supply their own `residual`; otherwise the AnisoCurvedBounded
    form is read off the target's attributes."""
    if hasattr(t, "residual"):
        return t.residual
    Ln = np.linalg.cholesky(np.asarray(t.cov_n))
    s1, b, c, wall, sd_y = t.s1, t.b, t.c, t.wall, t.sd_y

    def r(X):
        X = np.asarray(X)
        u, y, nz = X[:, 0], X[:, 1], X[:, 2:]
        w = solve_triangular(Ln, nz.T, lower=True).T          # L^-1 nz
        bar = np.minimum(y - c, 0.0) / (wall * sd_y)
        return np.concatenate([(u / s1)[:, None],
                               (y + b * (u ** 2 - s1 ** 2))[:, None],
                               w, bar[:, None]], axis=1)
    return r


def _adaptive_s(chi2, t, ess_frac):
    phi = 0.5 * np.asarray(chi2)
    phi = phi - phi.min()
    s_max = 1.0 - t
    target = ess_frac * len(phi)

    def ess(s):
        w = np.exp(-s * phi)
        return (w.sum() ** 2) / np.sum(w * w)

    if ess(s_max) >= target:
        return s_max, True
    lo, hi = 0.0, s_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ess(mid) >= target else (lo, mid)
    return max(lo, 1e-10 * s_max), False


def _update(Z, R, alpha, rng, perturb=True):
    J = len(Z)
    Zc = Z - Z.mean(0)
    Rc = R - R.mean(0)
    A = Rc @ Rc.T + alpha * (J - 1) * np.eye(J)
    Innov = R - np.sqrt(alpha) * rng.standard_normal(R.shape) if perturb else R
    W = np.linalg.solve(A, Rc @ Innov.T)
    return Z - W.T @ Zc


def run(target, X0, max_iter, seed=0, ess_frac=0.5, perturb=True, verbose=False,
        keep_snapshots=False):
    """Returns (X, logp, n_calls, history).  Stops at cumulative temperature 1
    or after max_iter iterations, whichever comes first.

    With keep_snapshots, every history entry also carries the ensemble and its
    log densities at that iteration.  Those are ALREADY PAID FOR -- the residual
    evaluation that drives EKI is a log-density evaluation -- so harvesting them
    as surrogate training data costs nothing."""
    r = residual_fn(target)
    rng = np.random.default_rng(20259 + seed)
    Z = np.array(X0, dtype=float)
    calls, tt, hist = 0, 0.0, []
    for it in range(max_iter):
        R = r(Z)
        calls += len(Z)
        chi2 = np.sum(R * R, axis=1)
        hist.append(dict(it=it, t=tt, logp_med=float(np.median(-0.5 * chi2)),
                         calls=calls))
        if keep_snapshots:
            hist[-1]["X"] = Z.copy(); hist[-1]["Y"] = -0.5 * chi2
        if verbose:
            print(f"  eki {it}: t={tt:.4f} logp_med={hist[-1]['logp_med']:.1f}",
                  flush=True)
        if tt >= 1.0:
            break
        s, done = _adaptive_s(chi2, tt, ess_frac)
        Z = _update(Z, R, 1.0 / s, rng, perturb)
        tt += s
        if done:
            R = r(Z); calls += len(Z)
            chi2 = np.sum(R * R, axis=1)
            hist.append(dict(it=it + 1, t=1.0,
                             logp_med=float(np.median(-0.5 * chi2)), calls=calls))
            if keep_snapshots:
                hist[-1]["X"] = Z.copy(); hist[-1]["Y"] = -0.5 * chi2
            break
    R = r(Z)
    return Z, -0.5 * np.sum(R * R, axis=1), calls, hist


def gauss_newton(target, x0, max_iter=40, h=1e-5, seed=0, hscale=None):
    """Finite-difference Levenberg-Marquardt Gauss-Newton to the mode.

    Derivative-free in the same sense as EKI (forward residual evaluations
    only), but 1 + d calls per Jacobian instead of J per EKI iteration: at
    d = 37 a full solve costs ~350 calls against ~14 000 for EKI tempering.
    Returns (x_mode, chi2_min, J, calls, iterations); the Jacobian at the mode
    gives the Laplace covariance (J^T J)^-1 for free.
    """
    r = residual_fn(target)
    x = np.array(x0, dtype=float); d = len(x); calls = 0; lam = 1e-3
    r0 = r(x[None])[0]; calls += 1; c0 = float(r0 @ r0)

    def jac(x, r0):
        # hscale: a per-parameter step scale the CALLER knows (e.g. cobaya's
        # `proposal`).  Without it the step is h(1+|x|), which is meaningless
        # when parameters have wildly different units.
        H = h * (1.0 + np.abs(x)) if hscale is None else h * np.asarray(hscale)
        return ((r(x[None] + np.diag(H)) - r0[None]) / H[:, None]).T     # (m, d)

    it = 0
    for it in range(1, max_iter + 1):
        J = jac(x, r0); calls += d
        g = J.T @ r0; A = J.T @ J
        c1 = c0
        while lam <= 1e8:
            dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            r1 = r((x + dx)[None])[0]; calls += 1; c1 = float(r1 @ r1)
            if c1 < c0:
                break
            lam *= 5.0
        if c1 >= c0:
            break
        rel = (c0 - c1) / max(c0, 1e-30)
        x, r0, c0 = x + dx, r1, c1
        lam = max(lam / 3.0, 1e-6)
        if rel < 1e-7:
            break
    J = jac(x, r0); calls += d
    return x, c0, J, calls, it
