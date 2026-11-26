"""MAP method registry for the init stage: MAP_METHOD=<name> python bfgs_init.py ... (config: init.map: name).

Built-ins live in bfgs_init.py (MAP_METHODS: newton, hybrid, scaled, classic, tr_nbfgs, tr_bfgs, tr_newton); any other
name is built here.  A builder gets ctx = dict(ev, fd_grad, lp_batch, lo, hi, d, out) and returns
    method(x0, k, cov0) -> dict(x, f, H, status, iters[, n_full, H_exact])
x = the mode, f = log p there, H = covariance at x (inverse -Hessian; EL2O/Laplace start), status "conv" when converged
(an unconverged run is never handed on as a mode), H_exact = True if H is a fresh full FD Hessian (then it is used
directly instead of the pooled-gradient regression).  cov0 = start metric (covmat branch) or None; k = run index.
Evaluate only via ctx["ev"](X, kind, k) (batched log p; rows are logged and pooled across runs) and
ctx["fd_grad"](x, h, k) (central-FD gradient of log p, 2d calls).
To add one: write a builder here, decorate it with @register_map("name"), run with MAP_METHOD=name.
"""
_REG = {}


def register_map(name):
    def reg(f):
        _REG[name] = f
        return f
    return reg


def get(name):
    if name not in _REG:
        raise KeyError(f"unknown MAP method {name!r}; built-ins are in bfgs_init.MAP_METHODS, registered here: {sorted(_REG)}")
    return _REG[name]


@register_map("scipy_lbfgsb")
def scipy_lbfgsb(ctx):
    """Example: scipy L-BFGS-B on -log p with the pipeline's FD gradients; H = L-BFGS inverse-Hessian estimate."""
    import numpy as np
    from scipy.optimize import minimize
    lo, hi = ctx["lo"], ctx["hi"]
    bounds = [(a if np.isfinite(a) else None, b if np.isfinite(b) else None) for a, b in zip(lo, hi)]

    def method(x0, k, cov0):
        sd = np.sqrt(np.diag(cov0)) if cov0 is not None else np.where(np.isfinite(hi - lo), 0.1 * (hi - lo), 1.0)
        h = 1e-3 * sd
        fg = lambda x: (-float(ctx["ev"](x[None], "map", k)[0]), -ctx["fd_grad"](x, h, k))
        r = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
        return dict(x=r.x, f=-float(r.fun), H=np.asarray(r.hess_inv.todense()), status="conv" if r.success else "fail",
                    iters=int(r.nit))

    return method
