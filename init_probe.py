"""2026-10-28 init q0 for a target whose supplied covmat covers only some parameters (full-CMB: 12 of 90).
For every dimension the covmat FILE does not cover, a 3-point axis probe of the log posterior at the start point gives the
conditional curvature c_i = -d2 log p / dx_i^2 (prior included: log p is the full posterior), so sigma_i = c_i^-1/2.
The width is capped by what the prior alone allows -- a Gaussian prior's sd, a flat prior's sd (width / sqrt 12) -- since data can
only narrow it; a non-positive or non-finite curvature falls back to that cap.  Step h_i = the cap / 2 (a quadratic's second
difference is exact for any h); a point outside the box -> one-sided 3-point stencil.  One batch of <= 2 n + 1 calls."""
import numpy as np


def axis_probe(lp_batch, x0, idx, lo, hi, prior_sd, passes=6):
    """returns (sigma (len idx), cap (len idx), curvature (len idx), calls).  2026-10-28: up to `passes` rounds at a MATCHED step --
    pass 1 at half the prior cap; then a dimension with positive curvature is re-probed at half its measured width, one with
    non-positive curvature (a step into a far tail, e.g. an amplitude in a [0, 1e5] box) at an 8x smaller step."""
    x0 = np.asarray(x0, float); idx = np.asarray(idx, int)
    cap = np.where(np.isfinite(prior_sd[idx]), prior_sd[idx], (hi[idx] - lo[idx]) / np.sqrt(12.0))
    h = 0.5 * cap; calls = 0
    for p_ in range(passes):
        sig, curv, n_ = _axis_probe_once(lp_batch, x0, idx, lo, hi, h.copy()); calls += n_
        ok = np.isfinite(curv) & (curv > 0)
        hn = np.where(ok, 0.5 * np.minimum(1.0 / np.sqrt(np.where(ok, curv, 1.0)), cap), h / 8)
        if p_ > 0 and ok.all() and np.allclose(hn, h, rtol=0.5): break           # step already matched to the width it measures
        h = hn
    sig = np.where(ok, np.minimum(1.0 / np.sqrt(np.where(ok, curv, 1.0)), cap), np.minimum(h, cap))   # still non-positive: the last step
    return sig, cap, curv, calls


def _axis_probe_once(lp_batch, x0, idx, lo, hi, h):
    P, plan = [x0.copy()], []
    for j, i in enumerate(idx):
        if x0[i] - h[j] >= lo[i] and x0[i] + h[j] <= hi[i]:
            a, b = x0.copy(), x0.copy(); a[i] -= h[j]; b[i] += h[j]; plan.append(("c", len(P))); P += [a, b]
        else:                                        # at / near a wall: x0, x0 + s h, x0 + 2 s h, s pointing into the box
            s = 1.0 if x0[i] - h[j] < lo[i] else -1.0
            hh = min(h[j], 0.5 * ((hi[i] - x0[i]) if s > 0 else (x0[i] - lo[i])))
            a, b = x0.copy(), x0.copy(); a[i] += s * hh; b[i] += 2 * s * hh; h[j] = hh; plan.append(("f", len(P))); P += [a, b]
    f = np.asarray(lp_batch(np.array(P)), float); f0 = f[0]
    curv = np.full(len(idx), np.nan)
    for j, (kind, k) in enumerate(plan):
        d2 = (f[k] - 2 * f0 + f[k + 1]) if kind == "c" else (f0 - 2 * f[k] + f[k + 1])
        curv[j] = -d2 / h[j] ** 2
    return None, curv, len(P)


if __name__ == "__main__":                           # self-test on a correlated Gaussian with a flat + a Gaussian prior and a wall
    rng = np.random.default_rng(0); d = 6
    A = rng.normal(size=(d, d)); S = A @ A.T / d + np.diag([0.5, 1, 2, 0.1, 3, 1.0]); Pm = np.linalg.inv(S)
    mu = np.zeros(d); lo, hi = np.full(d, -50.0), np.full(d, 50.0); lo[3] = 0.0     # dim 3: wall at the start point
    psd = np.full(d, np.nan); psd[1] = 0.3                                            # dim 1: Gaussian prior sd 0.3
    lp = lambda X: np.array([-0.5 * (x - mu) @ Pm @ (x - mu) - (0.5 * (x[1] / 0.3) ** 2) for x in X])
    sig, cap, curv, n = axis_probe(lp, mu, np.arange(d), lo, hi, psd)
    exact = 1 / np.sqrt(np.diag(Pm) + np.array([0, 1 / 0.09, 0, 0, 0, 0]))
    print("calls", n); print("probe sigma ", np.round(sig, 4)); print("exact cond. ", np.round(np.minimum(exact, cap), 4))
    assert np.allclose(sig, np.minimum(exact, cap), rtol=1e-6), "probe != exact conditional sd"
    print("self-test OK")
