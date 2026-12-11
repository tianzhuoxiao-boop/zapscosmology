"""Posteriors of the analytically marginalised parameters of a desilike target, reconstructed from a ZAPS chain.

desilike marginalises the parameters that enter the model linearly (with Gaussian priors), so they are not in the chain.
Given the sampled parameters their distribution is an exact Gaussian; this script computes its mean and covariance for
every chain draw and takes one draw from it.  The result, joined to the chain, is a sample of the full posterior.

    python scripts/reconstruct_marginalised.py <target.yaml> <tag>_draws.npz <prefix> <first> <last> <out.npz>

  <target.yaml>   a target file in which the SAME posterior is built with those parameters sampled instead of marginalised
  <prefix>        reconstruct the parameters whose names start with "<prefix>." (for example one tracer: LRG3)
  <first> <last>  range of chain draws, so that many copies can run in parallel on different ranges

Output: rows = [draw index, conditional mean, one conditional draw, conditional sd] for the parameters in `names`.
Cost: (number of reconstructed parameters + 1) evaluations per draw, all at that draw's cached Boltzmann solution.
The first draw prints a check: the gradient at the conditional mean must vanish and the curvature must be positive.
"""
import os, sys, time
import numpy as np
os.environ["ZAPS_POOL"] = "0"
from zaps.desilike_target import DesilikeModel

spec, draws, prefix, i0, i1, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
M = DesilikeModel(spec, verbose=False); Z = np.load(draws, allow_pickle=True); zn = [str(n) for n in Z["names"]]
X = Z["positions"].reshape(-1, len(zn))
lin = [n for n in M.pnames if n not in zn]; A = [n for n in lin if n.startswith(prefix + ".")]
print("RECON model d", M.d, "chain d", len(zn), "linear", len(lin), "of", prefix, A, flush=True)
ia = [M.pnames.index(n) for n in A]; fa = [M.fast_names.index(n) for n in A]; sc = np.asarray(M.ref_scale)[ia]
rng = np.random.default_rng(i0); rows = []
for k in range(i0, min(i1, len(X))):
    t = time.time(); x = np.zeros(M.d)                      # linear parameters at 0; the conditional Gaussian does not depend on this point
    for j, n in enumerate(zn): x[M.pnames.index(n)] = X[k, j]
    _, g0 = M.value_grad(x); g0 = g0[fa]; H = np.zeros((len(A), len(A)))
    for a in range(len(A)):
        y = x.copy(); y[ia[a]] += sc[a]; _, g = M.value_grad(y); H[a] = (g[fa] - g0) / sc[a]
    H = 0.5 * (H + H.T); C = np.linalg.inv(-H); mu = C @ g0
    if k == i0:
        y = x.copy(); y[ia] = mu; _, g = M.value_grad(y)
        print("RECON check |grad at mean| x sd:", float(np.abs(g[fa] * np.sqrt(np.diag(C))).max()),
              "eig(-H) > 0:", bool(np.all(np.linalg.eigvalsh(-H) > 0)), flush=True)
    rows.append(np.concatenate([[k], mu, rng.multivariate_normal(mu, C), np.sqrt(np.diag(C))]))
    if (k - i0) % 10 == 0: print("RECON draw %d: %.1f s" % (k, time.time() - t), flush=True)
    np.savez(out, rows=np.array(rows), names=np.array(A))
print("RECON done", flush=True)
