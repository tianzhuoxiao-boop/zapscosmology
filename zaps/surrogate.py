"""Surrogate log density  f(x) = log q(x) + ys * (MLP(s) + phi(s) . beta),   s = (Li (x - m) - mu) / sig.

  log q   fixed Gaussian from the init (mean, cov) -- the model fits the residual log p - log q
  beta    full quadratic in s, weighted least squares on value rows + derivative rows (+ fast-gradient rows),
          Jacobi-preconditioned CG, warm-started (port of sparsefd_mclmc.joint_fit, sec. 119/179)
  MLP     residual on top of the quadratic (d -> width^depth -> 1, SiLU), AdamW, warm-started net
  dbeta   first-order ridge bias of the CG solve = the numerical floor the plateau stop compares against

Paid data ("rows"), all at the TRUE log p:
  values      (X, y)                y = log p(X)
  directional (X, V, g)             g = V . grad log p(X)      (central FD legs)
  fast grads  (X, G) on fast_idx    G = exact partials           (cosmology: JAX autodiff at cached CAMB)
Fast-gradient rows enter the quadratic exactly through moments (the system does not grow); the MLP sees value + FD rows.
"""
from functools import partial
import time
import numpy as np
import jax, jax.numpy as jnp
import optax

CAP = 16384          # rows per block in one fit (values, FD); fixed so the jitted kernels compile once
BATCH = 1024         # MLP minibatch
GBATCH = 1024        # fast-gradient rows per MLP step (2026-12-04)


def mlp_init(key, d, width, depth):
    sizes = [d] + [width] * depth + [1]; ps = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        s = jnp.sqrt(2.0 / (sizes[i] + sizes[i + 1])) * (0.1 if i == len(sizes) - 2 else 1.0)
        ps.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) * s, jnp.zeros((sizes[i + 1],))))
    return ps


def mlp_apply(params, z):
    h = z
    for W, b in params[:-1]:
        h = jax.nn.silu(h @ W + b)
    W, b = params[-1]
    return (h @ W + b)[0]


def _pad(a, n):
    return np.concatenate([a, np.zeros((n - len(a),) + a.shape[1:])]) if len(a) < n else a


def _bucket(n):
    """pad length: CAP, or the next multiple of CAP above (few distinct shapes -> few compilations)"""
    return int(CAP * max(1, -(-n // CAP)))


def rridge(C, c):
    """C + c diag|C| (zero diagonals -> max): scale-invariant ridge."""
    dg = np.abs(np.diag(C)); dg = np.where(dg > 0, dg, dg.max() if dg.max() > 0 else 1.0)
    return C + c * np.diag(dg)


class Surrogate:
    def __init__(self, d, q_mean=None, q_cov=None, width=128, depth=3, wfd=100.0, cg_iters=60, trim=0.3, seed_net=4100,
                 lr=3e-3, mlp=True, floor=True, fd_q=0.98, f32=False):
        self.f32 = f32                       # 2026-12-03: MLP minibatch training in float32 (2.2x on CPU); quad/CG/predictions stay float64
        self.d, self.wfd, self.cg_iters, self.trim, self.mlp, self.floor = d, wfd, cg_iters, trim, mlp, floor
        self.fd_q = fd_q                     # FD/gradient rows kept inside this quantile radius of the value rows (None = keep all)
        self.width, self.depth, self.lr = width, depth, lr
        self.iu = jnp.triu_indices(d); self.nq = int(len(self.iu[0]))
        if q_mean is not None:
            self.qmu = np.asarray(q_mean, float); self.qp = np.linalg.inv(np.asarray(q_cov, float))
        else:
            self.qmu, self.qp = np.zeros(d), np.zeros((d, d))
        self.net = mlp_init(jax.random.PRNGKey(seed_net), d, width, depth)
        self.beta_prev = None; self.dbeta = None; self.n_fits = 0; self.cg_res = []
        self.P = None; self.norm = None; self.heldout_log = []
        self.tlog = []; self.interp_log = []                       # per fit: (t_quad, t_floor, t_mlp, mlp_steps) wall seconds (2026-12-02 instrumentation)
        self.cst = None; self.clr = None     # continuous held-out training (explore fit_stop=heldout): carried AdamW state + lr
        self._build()

    # ---------------- model ----------------
    def _build(self):
        iu, d = self.iu, self.d
        qmu, qp = jnp.asarray(self.qmu), jnp.asarray(self.qp); has_q = bool(np.any(self.qp != 0))
        phi = lambda s: jnp.concatenate([jnp.ones((1,)), s, jnp.outer(s, s)[iu]])

        def f(P, norm, x):
            m, Li = norm; s = (Li @ (x - m) - P["mu"]) / P["sig"]
            v = P["ys"] * (mlp_apply(P["net"], s) + phi(s) @ P["beta"])
            # 2026-12-05: no prior quadratic (q_mean None) -> no term.  jax 0.10.2 CPU miscompiles a batched x @ C @ x with C a
            #   broadcast constant (jnp.zeros/jnp.full): uninitialised memory -> NaN or finite garbage (~1e262) at some batch sizes
            #   (240, 1000; runs_camb/handoff_fit_nan3.py).  freal2 production REFIT_FAIL.  A dense q_cov is computed correctly.
            return v - 0.5 * (x - qmu) @ qp @ (x - qmu) if has_q else v

        def ffloor(P, norm, x):
            m, Li = norm; s = (Li @ (x - m) - P["mu"]) / P["sig"]
            return P["ys"] * phi(s) @ P["dbeta"]
        self.f = f
        self.value_b = jax.jit(jax.vmap(f, in_axes=(None, None, 0)))
        self.grad_b = jax.jit(jax.vmap(jax.grad(f, argnums=2), in_axes=(None, None, 0)))
        self.floor_grad_b = jax.jit(jax.vmap(jax.grad(ffloor, argnums=2), in_axes=(None, None, 0)))
        self._qgrad = jax.jit(jax.vmap(jax.grad(lambda s, b: phi(s) @ b), in_axes=(0, None)))
        self._qjvp = jax.jit(jax.vmap(lambda s, w, b: jax.jvp(lambda ss: phi(ss) @ b, (s,), (w,))[1], in_axes=(0, 0, None)))

        def Bmat(bq): return jnp.zeros((d, d)).at[iu].set(bq)
        def Fv(S, b): U = Bmat(b[1 + d:]); return b[0] + S @ b[1:1 + d] + jnp.sum((S @ U) * S, 1)
        def Dv(S, W, b): U = Bmat(b[1 + d:]); return W @ b[1:1 + d] + jnp.sum((W @ U) * S, 1) + jnp.sum((S @ U) * W, 1)
        def FTr(S, r): M = (S * r[:, None]).T @ S; return jnp.concatenate([jnp.sum(r)[None], S.T @ r, M[iu]])
        def DTr(S, W, r): M = (W * r[:, None]).T @ S; return jnp.concatenate([jnp.zeros(1), W.T @ r, (M + M.T)[iu]])

        def grad_terms(NS, aN):        # fast-gradient rows through moments (sec. 179)
            Wn, n_, S1, S2, Gs, Gb = NS
            def op(v):
                U = Bmat(v[1 + d:]); H = U + U.T; u = Wn @ v[1:1 + d]; V = Wn @ H
                Gl = Wn.T @ (jnp.outer(u, S1) + V @ S2)
                return aN * jnp.concatenate([jnp.zeros(1), Wn.T @ (n_ * u + V @ S1), (Gl + Gl.T)[iu]])
            Gr = Wn.T @ Gs
            rhs = aN * jnp.concatenate([jnp.zeros(1), Wn.T @ Gb, (Gr + Gr.T)[iu]])
            a_ = jnp.sum(Wn ** 2, 0); dS = jnp.diag(S2)
            dU = (jnp.outer(a_, dS) + jnp.outer(dS, a_) + 2 * (Wn.T @ Wn) * S2)[iu]
            return op, rhs, aN * jnp.concatenate([jnp.zeros(1), n_ * a_, dU])

        def system(Sv, sw, Sd, Ws, swd, wfd, NS):
            nN = NS[1] * NS[0].shape[0]
            nv, nd = jnp.sum(sw) + 1e-30, jnp.sum(swd) + nN + 1e-30
            av, ad = sw / nv, wfd * swd / nd
            opN, rhsN, diagN = grad_terms(NS, wfd / nd)
            Q2 = ((Sv ** 2) * av[:, None]).T @ (Sv ** 2)
            Wd = Ws * ad[:, None] ** 0.5; Sdd = Sd * ad[:, None] ** 0.5
            T1 = (Wd ** 2).T @ (Sd ** 2); T2 = (Wd * Sd).T @ (Sdd * Ws)
            Mdiag = jnp.concatenate([jnp.sum(av)[None], (Sv ** 2).T @ av + (Ws ** 2).T @ ad, Q2[iu] + (T1 + T1.T + 2 * T2)[iu]]) + diagN
            reg = 1e-8 * jnp.mean(Mdiag) + 1e-30
            Aop = lambda v: FTr(Sv, av * Fv(Sv, v)) + DTr(Sd, Ws, ad * Dv(Sd, Ws, v)) + opN(v) + reg * v
            return Aop, 1.0 / (Mdiag + reg), reg, av, ad, rhsN

        def pcg(Aop, Pinv, b, x, iters):
            r = b - Aop(x); z = Pinv * r; p = z; rz = r @ z
            tol = 1e-28 * (b @ (Pinv * b)) + 1e-300                         # 2026-12-02: freeze once converged; iterating past
            def body(c, _):                                                #   rz = 0 gave 0/0 = NaN (every cold fit on >~300 rows)
                x, r, p, rz = c; Ap = Aop(p); pAp = p @ Ap; go = (rz > tol) & (pAp > 0)
                al = jnp.where(go, rz / jnp.where(go, pAp, 1.0), 0.0)
                x = x + al * p; r = r - al * Ap; z = Pinv * r; rz2 = r @ z
                bt = jnp.where(go, rz2 / jnp.where(go, rz, 1.0), 0.0)
                return (x, r, jnp.where(go, z + bt * p, p), jnp.where(go, rz2, rz)), None
            (x, r, _, _), _ = jax.lax.scan(body, (x, r, p, rz), None, length=iters)
            return x, jnp.linalg.norm(r) / (jnp.linalg.norm(b) + 1e-300)

        @partial(jax.jit, static_argnames="iters")
        def quad_cg(Sv, yc, sw, Sd, Ws, gd, swd, wfd, b0, iters, NS):
            Aop, Pinv, reg, av, ad, rhsN = system(Sv, sw, Sd, Ws, swd, wfd, NS)
            b = FTr(Sv, av * yc) + DTr(Sd, Ws, ad * gd) + rhsN
            x, res = pcg(Aop, Pinv, b, b0, iters)
            return x, Fv(Sv, x), res

        @partial(jax.jit, static_argnames="iters")
        def floor_cg(Sv, sw, Sd, Ws, swd, wfd, beta, x0, iters, NS):
            Aop, Pinv, reg, _, _, _ = system(Sv, sw, Sd, Ws, swd, wfd, NS)
            return pcg(Aop, Pinv, reg * beta, x0, iters)[0]
        self._quad_cg, self._floor_cg = quad_cg, floor_cg

        # 2026-12-04: + fast-gradient rows.  Before, the nuisance partials (cw/Sg/rg) reached only the quadratic (moments); the MLP
        #   saw values + FD rows only -> at d=90 it memorised the values (held-out 2.26 nats vs quad 1.79; with these rows .36-.67).
        #   Derivative scalars are pooled as in the quadratic's system: every FD scalar and every partial (unit: one posterior-sd step)
        #   counts equally inside the derivative term, whose total weight is unchanged; cw = (FD share, gradient share, n grad rows).
        #   No gradient rows -> cw = (1, 0, 0): the old loss exactly.
        def jloss(net, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, iv, idd, ig):
            pv = jax.vmap(lambda s: mlp_apply(net, s))(Sv[iv])
            lv = jnp.sum(sw[iv] * (pv - rv[iv]) ** 2) / (jnp.sum(sw[iv]) + 1e-30)
            dp = jax.vmap(lambda s, w: jax.jvp(lambda ss: mlp_apply(net, ss), (s,), (w,))[1])(Sd[idd], Ws[idd])
            gp = jax.vmap(jax.grad(lambda ss: mlp_apply(net, ss)))(Sg[ig]) @ Wn.T
            return lv + cw[0] * jnp.mean((dp - rd[idd]) ** 2) + cw[1] * jnp.mean((gp - rg[ig]) ** 2)
        def draw(k, nv, nd, cw, ng_pad):                          # ng_pad static: no gradient rows -> a 1-row dummy, ~free
            k1, k2, k3 = jax.random.split(k, 3)
            return (jax.random.randint(k1, (BATCH,), 0, nv), jax.random.randint(k2, (BATCH,), 0, nd),
                    jax.random.randint(k3, (min(GBATCH, ng_pad),), 0, jnp.maximum(cw[2], 1).astype(jnp.int32)))
        lr = self.lr

        @partial(jax.jit, static_argnames="steps")
        def train(net, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nv, nd, key, steps):
            opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(optax.cosine_decay_schedule(lr, steps, alpha=0.02), weight_decay=1e-6))
            def body(c, _):
                p, s, k = c; k, k1 = jax.random.split(k); iv, idd, ig = draw(k1, nv, nd, cw, Sg.shape[0])
                g = jax.grad(jloss)(p, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, iv, idd, ig); u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s, k), None
            return jax.lax.scan(body, (net, opt.init(net), key), None, length=steps)[0][0]
        self._train = train

        # 2026-12-01 held-out stopping: chunked AdamW at an injected (traced) learning rate, optimizer state carried across chunks
        @partial(jax.jit, static_argnames="steps")
        def train_chunk(net, st, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nv, nd, key, steps):
            opt = optax.chain(optax.clip_by_global_norm(10.0), optax.inject_hyperparams(optax.adamw)(learning_rate=lr, weight_decay=1e-6))
            def body(c, _):
                p, s, k = c; k, k1 = jax.random.split(k); iv, idd, ig = draw(k1, nv, nd, cw, Sg.shape[0])
                g = jax.grad(jloss)(p, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, iv, idd, ig); u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s, k), None
            (p, s, _), _ = jax.lax.scan(body, (net, st, key), None, length=steps)
            return p, s
        def chunk_init(net, lr_):
            opt = optax.chain(optax.clip_by_global_norm(10.0), optax.inject_hyperparams(optax.adamw)(learning_rate=lr_, weight_decay=1e-6))
            return opt.init(net)
        self._train_chunk, self._chunk_init = train_chunk, chunk_init

        # 2026-12-02 continuous training (explore fit_stop=continuous): one window = `steps` AdamW steps with the carried state,
        # lr cosine from lr_peak to 2% of it inside the window
        @partial(jax.jit, static_argnames="steps")
        def train_window(net, st, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nv, nd, key, lr_peak, steps, i0=0, total=None):
            # i0/total (2026-12-04): run steps [i0, i0+steps) of a `total`-step cosine window, carrying the key -> chunks of one
            #   window give the same result as the whole window, and the caller can stop between chunks (halt)
            total = steps if total is None else total
            opt = optax.chain(optax.clip_by_global_norm(10.0), optax.inject_hyperparams(optax.adamw)(learning_rate=lr, weight_decay=1e-6))
            def body(c, i):
                p, s, k = c; k, k1 = jax.random.split(k)
                lr_i = lr_peak * (0.02 + 0.98 * 0.5 * (1 + jnp.cos(jnp.pi * i / total)))
                s = (s[0], s[1]._replace(hyperparams={**s[1].hyperparams, "learning_rate": lr_i}))
                iv, idd, ig = draw(k1, nv, nd, cw, Sg.shape[0])
                g = jax.grad(jloss)(p, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, iv, idd, ig); u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s, k), None
            (p, s, k), _ = jax.lax.scan(body, (net, st, key), i0 + jnp.arange(steps))
            return p, s, k
        self._train_window = train_window

    def _train_heldout(self, net, ins, nv, nd, key, P_of, hold, stop, say=None):
        """Train in chunks; score the held-out Dlog p error (rms over fixed random pairs of held-out points of
        (sur - true)(x2) - (sur - true)(x1)) after each chunk; on < tol relative improvement cut lr by `cut`; stop after
        `max_cuts` cuts or max_steps; return the best net and a log.  hold = (HX, HY) true values never trained on."""
        HX, HY = hold; HXj = jnp.asarray(HX); r = np.random.default_rng(12345)
        i1, i2 = r.integers(len(HX), size=20000), r.integers(len(HX), size=20000)
        def score(nt):
            e = np.asarray(self.value_b(P_of(nt), self.norm_tmp, HXj)) - HY
            de = e[i2] - e[i1]; de = de[np.isfinite(de)]
            return float(np.sqrt(np.mean(de ** 2))) if len(de) else np.inf
        st = self._chunk_init(net, stop["lr"]); lr_ = stop["lr"]; best, best_net, steps, cuts, log = score(net), net, 0, 0, []
        ref = best
        while steps < stop["max_steps"] and cuts <= stop["max_cuts"]:
            st[1].hyperparams["learning_rate"] = jnp.asarray(lr_)
            key, k = jax.random.split(key)
            net, st = self._train_chunk(net, st, *ins, nv, nd, k, stop["chunk"]); steps += stop["chunk"]
            sc = score(net); log.append((steps, lr_, sc))
            if sc < best:
                best_net = net
            if sc < ref * (1 - stop["tol"]):
                ref = sc
            else:
                lr_ *= stop["cut"]; cuts += 1; ref = min(ref, sc)
            best = min(best, sc)
        if say:
            say(f"  heldout fit: {steps} steps, {cuts} lr cuts, held-out rms dDlogp {log[0][2] if log else best:.3f} -> best {best:.3f}"
                f" ({len(HX)} held-out pts)")
        self.heldout_log.append(dict(steps=steps, best=best, log=log))
        return best_net

    # ---------------- fit ----------------
    def logq_np(self, X):
        R = X - self.qmu; return -0.5 * np.einsum("ni,ij,nj->n", R, self.qp, R)

    def fit(self, VX, VY, FX, FV, FG, m, Lc, key, steps, GX=None, GG=None, fast_idx=None, keep=None, hold=None, stop=None, say=None,
            cont=None, hold_n=0, hold_v=None, interp_n=0, window=None, data_ver=None):
        """cont (dict, explore fit_stop=heldout): continuous training -- one AdamW state + lr carried across refits; the newest
        hold_n FD rows (and 2*hold_n value rows, the same legs) are held out; chunks run while the held-out relative force error
        improves by > tol (paired, same rows); then one chunk on all rows so the newest data enter the dynamics now."""
        tq0 = time.time(); FG_raw = np.asarray(FG, float)
        """Refit on the given rows (the caller selects them) in the frame (m, Lc) (x = m + Lc y).  keep = value rows exempt from
        the low-log p trim (they still do not enter the standardisation).  Returns the new params (also kept)."""
        d = self.d
        if window is not None and data_ver is not None and data_ver == getattr(self, "_cver", None):
            return self._fit_window_cached(key, window, tq0)
        Li = np.linalg.inv(np.asarray(Lc)); m = np.asarray(m)
        sw = (VY >= np.quantile(VY, self.trim)).astype(float)                   # drop the lowest 30% log p
        VY = VY - self.logq_np(VX); FG = FG + np.einsum("ni,ij,nj->n", FX - self.qmu, self.qp, FV)   # residual of log q
        Zv = (VX - m) @ Li.T
        mu, sig = Zv[sw > 0].mean(0), Zv[sw > 0].std(0) + 1e-12
        ym, ys = VY[sw > 0].mean(), VY[sw > 0].std() + 1e-12
        Sv = (Zv - mu) / sig; yc = (VY - ym) / ys
        if keep is not None:
            sw = np.maximum(sw, np.asarray(keep, float))
        Sd = ((FX - m) @ Li.T - mu) / sig; Ws = (FV @ Li.T) / sig
        r2 = np.quantile(np.sum(Sv[sw > 0] ** 2, 1), self.fd_q) if self.fd_q is not None else np.inf
        nV, nD = _bucket(len(Sv)), _bucket(len(Sd))
        swd = (np.sum(Sd ** 2, 1) <= r2).astype(float)                          # FD rows inside the value-row radius
        NS = self._grad_moments(GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2)
        qa = tuple(jnp.asarray(_pad(a, nV)) for a in (Sv, yc, sw)) + tuple(jnp.asarray(_pad(a, nD)) for a in (Sd, Ws, FG / ys, swd)) + (self.wfd,)
        cold = self.beta_prev is None
        b0 = jnp.zeros(1 + d + self.nq) if cold else self.beta_prev
        beta, fit_v, res = self._quad_cg(*qa, b0, iters=(4 if cold else 1) * self.cg_iters, NS=NS)
        self.beta_prev = beta; self.cg_res.append(float(res)); beta.block_until_ready(); tq1 = time.time()
        if self.floor:
            warm = self.dbeta is not None and len(self.cg_res) > 10
            self.dbeta = self._floor_cg(qa[0], qa[2], qa[3], qa[4], qa[6], qa[7], beta, self.dbeta if warm else jnp.zeros_like(beta),
                                        iters=(1 if warm else 4) * self.cg_iters, NS=NS)
        if self.dbeta is not None: self.dbeta.block_until_ready()
        tf1 = time.time(); msteps = steps
        if self.mlp:
            rv = yc - np.asarray(fit_v)[:len(Sv)]
            rd = FG / ys - np.asarray(self._qjvp(jnp.asarray(_pad(Sd, nD)), jnp.asarray(_pad(Ws, nD)), beta))[:len(Sd)]
            ins = tuple(jnp.asarray(_pad(a, nV)) for a in (Sv, rv, sw)) + tuple(jnp.asarray(_pad(a, nD)) for a in (Sd, Ws, rd))
            ins = ins + self._grad_rows_mlp(GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2, beta, len(Sd))
            if hold is not None and stop is not None:
                self.norm_tmp = (jnp.asarray(m), jnp.asarray(Li))
                dbz = self.dbeta if self.dbeta is not None else jnp.zeros_like(beta)
                P_of = lambda nt: dict(net=nt, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys), dbeta=dbz)
                self.net = self._train_heldout(self.net, ins, len(Sv), len(Sd), key, P_of, hold, stop, say)
            elif cont is not None and self.P is not None and hold_n > 0 and len(Sd) > 2 * hold_n:
                self.norm_tmp = (jnp.asarray(m), jnp.asarray(Li))
                dbz = self.dbeta if self.dbeta is not None else jnp.zeros_like(beta)
                P_of = lambda nt: dict(net=nt, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys), dbeta=dbz)
                self.net, msteps = self._train_cont(self.net, ins, len(Sv), len(Sd), key, P_of, FX[-hold_n:], FV[-hold_n:],
                                                    FG_raw[-hold_n:], hold_n, cont, 2 * hold_n if hold_v is None else hold_v)
            elif window is not None:                                        # continuous: one window, carried state
                self._cver = data_ver; self._cprep = (ins, len(Sv), len(Sd), beta, mu, sig, ys, m, Li)
                return self._fit_window_cached(key, window, tq0, (tq1 - tq0, tf1 - tq1))
            elif interp_n > 0 and len(Sd) > 4 * interp_n:                  # 2026-12-02: random FD rows (moved to the end) kept out of MLP training
                self.net = self._t64(self._train(self._t32(self.net), *self._t32(ins), len(Sv), len(Sd) - interp_n, key, steps))
                Pn = dict(net=self.net, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys),
                          dbeta=self.dbeta if self.dbeta is not None else jnp.zeros_like(beta))
                pdh = np.einsum("nd,nd->n", np.asarray(self.grad_b(Pn, (jnp.asarray(m), jnp.asarray(Li)), jnp.asarray(FX[-interp_n:]))), FV[-interp_n:])
                gh = FG_raw[-interp_n:]; okh = np.isfinite(gh) & (np.abs(gh) > 0)
                self.interp_log.append(float(np.median(np.abs(pdh - gh)[okh] / np.abs(gh)[okh])) if okh.any() else np.nan)
            else:
                self.net = self._t64(self._train(self._t32(self.net), *self._t32(ins), len(Sv), len(Sd), key, steps))
            net = self.net
        else:
            net = jax.tree_util.tree_map(jnp.zeros_like, self.net)
        self.P = dict(net=net, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys),
                      dbeta=self.dbeta if self.dbeta is not None else jnp.zeros_like(beta))
        self.norm = (jnp.asarray(m), jnp.asarray(Li)); self.n_fits += 1
        jax.block_until_ready(self.P["net"])
        self.tlog.append((tq1 - tq0, tf1 - tq1, time.time() - tf1, msteps if self.mlp else 0))
        return self.P

    def _t32(self, tree):
        """f32: float arrays of a pytree to float32 (no-op otherwise)"""
        if not self.f32:
            return tree
        return jax.tree_util.tree_map(lambda a: a.astype(jnp.float32) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, tree)

    def _t64(self, tree):
        if not self.f32:
            return tree
        return jax.tree_util.tree_map(lambda a: a.astype(jnp.float64) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, tree)

    def reset_net(self, seed):
        """2026-12-02 (explore fit_stop=fresh): a fresh MLP and quadratic state; the jitted trainers are kept (no recompilation)"""
        self.net = mlp_init(jax.random.PRNGKey(seed), self.d, self.width, self.depth)
        self.beta_prev = None; self.dbeta = None; self.cst = None; self._cver = None; self.P = None

    def polish(self, iters):
        """2026-12-02: full-batch L-BFGS on the MLP loss of the cached window data (all rows, no minibatch noise); updates P"""
        ins, nv, nd, beta, mu, sig, ys, m, Li = self._cprep
        if not hasattr(self, "_lbfgs"):
            def loss(net, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nd):
                pv = jax.vmap(lambda s: mlp_apply(net, s))(Sv)
                lv = jnp.sum(sw * (pv - rv) ** 2) / (jnp.sum(sw) + 1e-30)
                dp = jax.vmap(lambda s, w: jax.jvp(lambda ss: mlp_apply(net, ss), (s,), (w,))[1])(Sd, Ws)
                md = (jnp.arange(Sd.shape[0]) < nd).astype(dp.dtype)
                gp = jax.vmap(jax.grad(lambda ss: mlp_apply(net, ss)))(Sg) @ Wn.T
                mg = (jnp.arange(Sg.shape[0]) < cw[2]).astype(gp.dtype)
                return (lv + cw[0] * jnp.sum(md * (dp - rd) ** 2) / nd
                        + cw[1] * jnp.sum(mg[:, None] * (gp - rg) ** 2) / (jnp.maximum(cw[2], 1) * Wn.shape[0]))
            @partial(jax.jit, static_argnames="iters")
            def run(net, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nd, iters):
                f = lambda p: loss(p, Sv, rv, sw, Sd, Ws, rd, Sg, rg, Wn, cw, nd)
                opt = optax.lbfgs(); vg = optax.value_and_grad_from_state(f)
                def body(c, _):
                    p, st = c; v, g = vg(p, state=st)
                    u, st = opt.update(g, st, p, value=v, grad=g, value_fn=f)
                    return (optax.apply_updates(p, u), st), None
                (p, _), _ = jax.lax.scan(body, (net, opt.init(net)), None, length=iters)
                return p, f(p)
            self._lbfgs = run
        t0 = time.time()
        net, lv = self._lbfgs(self.net, *ins, jnp.asarray(float(nd)), iters)
        if bool(jnp.isfinite(lv)):
            self.net = net
        self.P = dict(self.P, net=self.net); jax.block_until_ready(self.P["net"])
        return time.time() - t0

    def _fit_window_cached(self, key, window, tq0, tprep=(0.0, 0.0)):
        ins, nv, nd, beta, mu, sig, ys, m, Li = self._cprep
        if self.cst is None:
            self.cst = self._chunk_init(self._t32(self.net), window["lr"])
        t0 = time.time(); steps = window["steps"]
        halt = getattr(self, "halt", None)                                  # 2026-12-04: callable -> stop between chunks, publish nothing
        if halt is None:
            net, self.cst, _ = self._train_window(self._t32(self.net), self.cst, *self._t32(ins), nv, nd, key, jnp.asarray(window["lr"]), steps)
        else:
            net, ch, i0, a32 = self._t32(self.net), 1000, 0, self._t32(ins)
            while i0 < steps:
                if halt():
                    return None
                c = min(ch, steps - i0)
                net, self.cst, key = self._train_window(net, self.cst, *a32, nv, nd, key, jnp.asarray(window["lr"]), c,
                                                        jnp.asarray(i0, jnp.float32), jnp.asarray(steps, jnp.float32))
                jax.block_until_ready(net); i0 += c
        self.net = self._t64(net)
        self.P = dict(net=self.net, beta=beta, mu=jnp.asarray(mu), sig=jnp.asarray(sig), ys=float(ys),
                      dbeta=self.dbeta if self.dbeta is not None else jnp.zeros_like(beta))
        self.norm = (jnp.asarray(m), jnp.asarray(Li)); self.n_fits += 1
        jax.block_until_ready(self.P["net"])
        self.tlog.append((tprep[0], tprep[1], time.time() - t0, window["steps"]))
        return self.P

    def _train_cont(self, net, ins, nv, nd, key, P_of, HX, HV, Hg, hold_n, c, hv):
        """continuous held-out training (see fit).  lr rule: no gain in the first chunk -> lr *= cut (>= lr_min);
        still gaining at max_chunks -> lr /= cut (<= lr0).  Returns (net, MLP steps)."""
        if self.cst is None:
            self.clr = c["lr0"]; self.cst = self._chunk_init(net, self.clr)
        HXj, HVj, Hg = jnp.asarray(HX), np.asarray(HV), np.asarray(Hg)
        ok = np.isfinite(Hg); den = float(np.sum(Hg[ok] ** 2)) + 1e-300
        def score(nt):
            pd = np.einsum("nd,nd->n", np.asarray(self.grad_b(P_of(nt), self.norm_tmp, HXj)), HVj)
            e = (pd - Hg)[ok]; return float(np.sqrt(np.sum(e ** 2) / den)) if np.all(np.isfinite(e)) else np.inf
        self.cst[1].hyperparams["learning_rate"] = jnp.asarray(self.clr)
        s0 = score(net); best, best_net, n, st = s0, net, 0, self.cst
        while n < c["max_chunks"]:
            key, k = jax.random.split(key)
            net, st = self._train_chunk(net, st, *ins, nv - hv, nd - hold_n, k, c["chunk"]); n += 1
            sc = score(net)
            if sc < best * (1 - c["tol"]):
                best, best_net = sc, net
            else:
                break
        gained = best < s0 * (1 - c["tol"])
        if not gained:
            self.clr = max(self.clr * c["cut"], c["lr_min"])
        elif n == c["max_chunks"] and best_net is net:
            self.clr = min(self.clr / c["cut"], c["lr0"])
        self.cst = st; self.cst[1].hyperparams["learning_rate"] = jnp.asarray(self.clr)
        key, k = jax.random.split(key)                                     # newest rows in, now
        net, self.cst = self._train_chunk(best_net, self.cst, *ins, nv, nd, k, c["chunk"])
        self.heldout_log.append((n, s0, best, score(net), self.clr))
        return net, (n + 1) * c["chunk"]

    def _grad_rows(self, GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2):
        """fast-gradient rows in the standardised frame: S (n, d), gN (n, nf) = residual partials x posterior sd / ys, Wn (nf, d) with
        d(.)/dx_j * sd_j / ys = Wn @ d(.)/ds.  None without rows."""
        if GX is None or len(GX) == 0 or fast_idx is None or len(fast_idx) == 0:
            return None
        fi = np.asarray(fast_idx)
        G = GG + ((GX - self.qmu) @ self.qp.T)[:, fi]                            # residual of log q
        S = ((GX - m) @ Li.T - mu) / sig; keep = (np.sum(S ** 2, 1) <= r2) & np.all(np.isfinite(G), 1)
        S, G = S[keep], G[keep]
        sd = np.sqrt(np.diag(np.asarray(Lc) @ np.asarray(Lc).T))[fi]           # one row per axis, unit in the sampler metric
        return S, G * sd[None, :] / ys, (Li[:, fi] * sd[None, :]).T / sig[None, :]

    def _grad_rows_mlp(self, GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2, beta, nfd):
        """(Sg, rg, Wn, cw) for the MLP loss: rg = gN minus the fitted quadratic's partials (the MLP fits the residual)"""
        R = self._grad_rows(GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2)
        if R is None or len(R[0]) == 0:
            z = np.zeros((1, self.d)); return tuple(jnp.asarray(a) for a in (z, np.zeros((1, 1)), np.zeros((1, self.d)), np.array([1.0, 0.0, 0.0])))
        S, gN, Wn = R; nG = _bucket(len(S))
        rg = gN - np.asarray(self._qgrad(jnp.asarray(S), beta)) @ Wn.T
        nsc = len(S) * Wn.shape[0]; aG = nsc / (nsc + nfd)                     # pooled derivative scalars
        return (jnp.asarray(_pad(S, nG)), jnp.asarray(_pad(rg, nG)), jnp.asarray(Wn), jnp.asarray(np.array([1.0 - aG, aG, float(len(S))])))

    def _grad_moments(self, GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2):
        d = self.d
        if GX is None or len(GX) == 0 or fast_idx is None or len(fast_idx) == 0:
            return tuple(jnp.asarray(a) for a in (np.zeros((1, d)), 0.0, np.zeros(d), np.zeros((d, d)), np.zeros((1, d)), np.zeros(1)))
        S, gN, Wn = self._grad_rows(GX, GG, fast_idx, m, Lc, Li, mu, sig, ys, r2)
        return tuple(jnp.asarray(a) for a in (Wn, float(len(S)), S.sum(0), S.T @ S, gN.T @ S, gN.sum(0)))

    # ---------------- evaluation ----------------
    def value(self, X):
        return np.asarray(self.value_b(self.P, self.norm, jnp.asarray(X)))

    def grad(self, X):
        return np.asarray(self.grad_b(self.P, self.norm, jnp.asarray(X)))

    def floor_grad(self, X):
        return np.asarray(self.floor_grad_b(self.P, self.norm, jnp.asarray(X)))
