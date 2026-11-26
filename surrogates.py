"""Production surrogate registry: run_real.py --surrogate <name> picks the fit function (default quad_mlp = current).

A fit function has the signature of surrogate.fit_surrogate:
    fit(spec, phi, m, n_poly, X, Y, D_x=None, D_w=None, D_g=None, warm=None, keep=None, **kw) -> (s, n_val, n_der)
X, Y are paid (position, log p) rows in the sampler's whitened frame; D_x, D_w, D_g are FD directional-derivative rows
(location, direction, d/dt log p); warm is the previous surrogate (warm start) or None.  The returned s must provide
s.value(z): a jax-differentiable log density (the sampler takes jax.grad of it for the force).
To add one: write the function here, decorate it with @register("name"), run with --surrogate name.
"""
_REG = {}


def register(name):
    def reg(f):
        _REG[name] = f
        return f
    return reg


@register("quad_mlp")
def quad_mlp(*a, **kw):
    """Quadratic baseline + MLP residual (net_off picks quad-only / additive), surrogate.fit_surrogate."""
    import surrogate as S
    return S.fit_surrogate(*a, **kw)


def get(name):
    if name not in _REG:
        raise KeyError(f"unknown surrogate {name!r}; registered: {sorted(_REG)}")
    return _REG[name]


# ---------------- exploration surrogates: sparsefd_mclmc.py --surrogate <name> ----------------
# The built-in (quad_mlp: quadratic on value + FD rows by CG, MLP residual, warm reparametrisation) lives inside
# sparsefd_mclmc.py; any other name is built here.  A builder gets ctx = dict(d, args, logq, logq_np, dlogq_np, CAPR)
# (logq = fixed Gaussian from --quad_npz, or 0) and returns dict(value, fit, init):
#   value(P, norm, x)  -> scalar jax log density at one x (the force is jax.grad of it)
#   fit(net, VX, VY, FX, FV, FG, m, Lc, key, steps) -> (P, norm)
#        VX, VY: paid value rows; FX, FV, FG: FD rows (position, direction, d/dt log p); m, Lc: current mass-matrix frame;
#        net: residual params from the previous fit (warm start) or init(); norm is passed back into value
#        P must be a dict with "net" (residual params; zeroing it gives the baseline-only model used by the class
#        selection) and may hold "dbeta" (ridge floor for the plateau stop; omit -> floor 0)
#   init(key) -> fresh residual params (any pytree)
_EXPLORE = {}


def register_explore(name):
    def reg(f):
        _EXPLORE[name] = f
        return f
    return reg


def get_explore(name):
    if name not in _EXPLORE:
        raise KeyError(f"unknown exploration surrogate {name!r}; registered: quad_mlp (built-in), {sorted(_EXPLORE)}")
    return _EXPLORE[name]


@register_explore("quad_value")
def quad_value(ctx):
    """Example: least-squares quadratic on the top-70% value rows only (no FD rows, no residual)."""
    import numpy as np, jax.numpy as jnp
    d, iu = ctx["d"], np.triu_indices(ctx["d"])

    def value(P, norm, x):
        m, Li = norm; s = (Li @ (x - m) - P["mu"]) / P["sig"]
        return P["ys"] * jnp.dot(jnp.concatenate([jnp.ones((1,)), s, jnp.outer(s, s)[iu]]), P["beta"]) + ctx["logq"](x)

    def fit(net, VX, VY, FX, FV, FG, m, Lc, key, steps):
        Li = np.linalg.inv(np.asarray(Lc)); m = np.asarray(m)
        VX, VY = VX[-ctx["CAPR"]:], VY[-ctx["CAPR"]:]
        k = VY >= np.quantile(VY, 0.3)
        Y = VY - ctx["logq_np"](VX); Z = (VX - m) @ Li.T
        mu, sig = Z[k].mean(0), Z[k].std(0) + 1e-12
        ym, ys = Y[k].mean(), Y[k].std() + 1e-12
        S = (Z[k] - mu) / sig
        F = np.concatenate([np.ones((len(S), 1)), S, (S[:, :, None] * S[:, None, :])[:, iu[0], iu[1]]], 1)
        beta = np.linalg.lstsq(F, (Y[k] - ym) / ys, rcond=None)[0]
        P = dict(net=net, beta=jnp.asarray(beta), mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys))
        return P, (jnp.asarray(m), jnp.asarray(Li))

    return dict(value=value, fit=fit, init=lambda key: {"r": jnp.zeros(())})
