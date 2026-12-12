"""Isokinetic (ESH / MCLMC) integrators on a surrogate force, in whitened coordinates y (x = m + Lc y).

explore_step     leapfrog + one-pass specular reflection at the box walls + partial momentum refresh (MCLMC, unadjusted)
billiard_step    leapfrog with an exact specular drift inside the box (production: reversible, volume preserving)
laps_eps         LAPS step-size rule from the energy-error variance per dimension (EEVPD)
esjd_eps         production step-size rule: +-0.3 log-eps split, move eps toward the larger expected squared jump
"""
import numpy as np
import jax, jax.numpy as jnp


def esh(u, g, step, d):
    gn = jnp.linalg.norm(g, axis=-1, keepdims=True) + 1e-300
    e = g / gn; ue = jnp.sum(u * e, -1, keepdims=True)
    delta = step * gn / (d - 1); zeta = jnp.exp(-delta)
    un = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u
    un = un / jnp.linalg.norm(un, axis=-1, keepdims=True)
    dk = (delta - jnp.log(2.0) + jnp.log(1 + ue + (1 - ue) * zeta ** 2))[..., 0] * (d - 1)
    return un, dk


def walls(lo, hi):
    """finite box faces as (i, b, s): constraint s * (x_i - b) >= 0"""
    return [(i, lo[i], 1.0) for i in range(len(lo)) if np.isfinite(lo[i])] + [(i, hi[i], -1.0) for i in range(len(hi)) if np.isfinite(hi[i])]


def make_explore_step(value_fn, d, lo, hi, reflect=True):
    """value_fn(P, norm, x) -> scalar surrogate log density.  Returns jitted
    gy(y, pre, sur, T) -> (lp, grad_y) and step(y, u, g, lp, eps, Lmom, pre, sur, T, key) -> (y, u, g, lp, dE)."""
    W = walls(lo, hi) if reflect else []
    fv = jax.vmap(value_fn, in_axes=(None, None, 0))
    fg = jax.vmap(jax.grad(value_fn, argnums=2), in_axes=(None, None, 0))

    def gy(y, pre, sur, T):
        m, Lc = pre; P, norm = sur; x = m + y @ Lc.T
        return fv(P, norm, x) / T, fg(P, norm, x) @ Lc / T

    def step(y, u, g, lp, eps, Lmom, pre, sur, T, key):
        u, dk1 = esh(u, g, eps / 2, d)
        y2 = y + eps * u
        for i, b, s in W:                                  # specular reflection, one pass over the faces (y frame)
            a = s * pre[1][i]; c = s * (b - pre[0][i])
            v = y2 @ a - c; n2 = a @ a; out = (v < 0)[:, None]
            y2 = jnp.where(out, y2 - 2 * v[:, None] * a / n2, y2)
            u = jnp.where(out, u - 2 * (u @ a)[:, None] * a / n2, u)
        lp2, g2 = gy(y2, pre, sur, T)
        u, dk2 = esh(u, g2, eps / 2, d)
        dE = dk1 + dk2 - (lp2 - lp)
        c = jnp.exp(-eps / Lmom)
        u = c * u + jnp.sqrt(1 - c ** 2) * jax.random.normal(key, u.shape) / np.sqrt(d)
        return y2, u / jnp.linalg.norm(u, axis=-1, keepdims=True), g2, lp2, dE

    def window(y, u, g, lp, dEs, eps, Lmom, pre, sur, T, key, n_i, k0, ns, B):
        """2026-12-11: steps k0..ns of one measurement window in one compiled loop (was one Python-dispatched step at a time:
        15-24% of the exploration wall on CAMB and full-shape runs).  Same per-step logic as Explorer.run: a key split per step,
        chain i active while k <= n_i, a failed active step leaves the state and adds inf to its energy error.  B (static) >= the
        number of steps.  Returns (y, u, g, lp, dEs, key, Ys), Ys = per-step positions in a (B, N, d) buffer.
        Positions, momenta, forces and keys equal the step loop's bit for bit; the energy error can differ in the last bit
        (XLA evaluates dE inside the loop body in a different order), ~1e-14 nats."""
        def body(k, st):
            y, u, g, lp, dEs, key, Ys = st
            key, ks = jax.random.split(key)
            y2, u2, g2, lp2, dE = step(y, u, g, lp, eps, Lmom, pre, sur, T, ks)
            act = k <= n_i
            fin = jnp.isfinite(dE) & jnp.all(jnp.isfinite(y2), 1) & jnp.isfinite(lp2); ok = fin & act
            dEs = dEs + jnp.where(ok, dE, jnp.where(act, jnp.inf, 0.0))
            y, u, g, lp = (jnp.where(ok[:, None], y2, y), jnp.where(ok[:, None], u2, u), jnp.where(ok[:, None], g2, g), jnp.where(ok, lp2, lp))
            return y, u, g, lp, dEs, key, Ys.at[k - k0].set(y)
        return jax.lax.fori_loop(k0, ns + 1, body, (y, u, g, lp, dEs, key, jnp.zeros((B,) + y.shape, y.dtype)))
    return jax.jit(gy), jax.jit(step), jax.jit(window, static_argnums=(14,))


def laps_eps(eps, dE, ok, y, g, d, C=0.1, eps_up=1.2, eps_cap=1000.0, trust=np.inf):
    """LAPS: target EEVPD = C * equi^0.375 (equi = mean (1 - <-y g>)^2 over coordinates); returns (eps, eevpd, wanted, equi)."""
    dE = np.asarray(dE); y = np.asarray(y); g = np.asarray(g)
    eev = np.var(dE[ok]) / d if ok.sum() > 1 else np.inf
    equi = float(np.mean((1 - np.mean(-y * g, 0)) ** 2))
    wanted = C * max(equi, 1e-12) ** 0.375
    f = np.clip((wanted / max(eev, 1e-300)) ** (1 / 6), 0.3, eps_up) if ok.all() else 0.5
    return float(np.clip(eps * f, 1e-6, min(eps_cap, trust))), eev, wanted, equi


def make_billiard_step(value_fn, d, xm, Lc, lo, hi, maxb=32):
    """production integrator in z (x = xm + Lc z), value_fn(params, z).  Returns jitted
    step(params, Z, U, G, eps_vec) -> (Z, U, lp, G, dK), vg(params, Z) -> (lp, G), vmapped over chains, and
    traj(params, Z, U, G, eps_vec, n_i, ns) -> (Z, U, G, sum dK): n_i steps per chain in one compiled loop."""
    W = walls(lo, hi)
    A = jnp.asarray(np.array([s * np.asarray(Lc)[i] for i, b, s in W])) if W else None
    c = jnp.asarray(np.array([s * (b - xm[i]) for i, b, s in W])) if W else None
    vg = jax.value_and_grad(value_fn, argnums=1)

    def first_hit(z, u):
        gap = A @ z - c; au = A @ u
        t = jnp.where(au < -1e-300, gap / jnp.maximum(-au, 1e-300), jnp.inf)
        k = jnp.argmin(t); return k, t[k]

    def drift(z, u, eps):
        if A is None:
            return z + eps * u, u
        # 2026-12-10: early exit instead of always maxb passes.  A pass changes nothing once rem == 0 and no wall lies behind
        #   (t_hit >= 0): it adds 0 * u.  Stopping there gives the same result as the fixed maxb passes; d=90: 38 -> 4 ms per step
        #   with the fused trajectory below.
        def body(st):
            z, u, rem, i, _ = st
            k, tk = first_hit(z, u); hit = tk < rem; dt = jnp.where(hit, tk, rem)
            z = z + dt * u; ak = A[k]
            u = jnp.where(hit, u - 2 * (u @ ak) * ak / (ak @ ak), u)
            rem = rem - dt; _, tn = first_hit(z, u)
            return z, u, rem, i + 1, (rem > 0) | (tn < rem)
        z, u, _, _, _ = jax.lax.while_loop(lambda st: (st[3] < maxb) & st[4], body, (z, u, eps, jnp.int32(0), jnp.bool_(True)))
        return z, u

    def step(P, z, u, g, eps):
        u, k1 = esh(u, g, eps / 2, d)
        z, u = drift(z, u, eps)
        lp, g = vg(P, z)
        u, k2 = esh(u, g, eps / 2, d)
        return z, u, lp, g, k1 + k2
    vstep = jax.vmap(step, in_axes=(None, 0, 0, 0, 0))

    def traj(P, Z, U, G, E, n_i, ns):
        """2026-12-10: a whole transition in one compiled loop (was one Python-dispatched step at a time: ~half of the production
        wall at d=90, freal7 16.8 s per transition against an 8 s CAMB wave).  Chain i takes n_i steps and is frozen after; ns =
        max n_i.  Returns (Z, U, G, sum of kinetic-energy changes)."""
        def body(k, st):
            Z, U, G, ke = st
            Zn, Un, _, Gn, dk = vstep(P, Z, U, G, E); on = k < n_i
            return (jnp.where(on[:, None], Zn, Z), jnp.where(on[:, None], Un, U), jnp.where(on[:, None], Gn, G),
                    ke + jnp.where(on, dk, 0.0))
        return jax.lax.fori_loop(0, ns, body, (Z, U, G, jnp.zeros(Z.shape[0], Z.dtype)))
    return jax.jit(vstep), jax.jit(jax.vmap(vg, in_axes=(None, 0))), jax.jit(traj)


class ESJDController:
    """half the chains at eps e^+a, half at eps e^-a; move log eps toward the side with the larger mean accepted squared jump."""
    def __init__(self, eps0, a=0.3):
        self.eps, self.a, self.r, self.t = eps0, a, 0.0, 0

    def split(self, rng, n):
        self.sgn = rng.permutation(np.resize([1.0, -1.0], n))
        return self.eps * np.exp(self.a * self.sgn)

    def update(self, jump):
        p, q = jump[self.sgn > 0].mean() + 1e-12, jump[self.sgn < 0].mean() + 1e-12
        self.r = 0.7 * self.r + 0.3 * float(np.clip(np.log(p / q), -1, 1))
        self.eps = float(np.clip(self.eps * np.exp(0.5 / np.sqrt(1 + self.t / 50) * self.r), 1e-6, 1e3)); self.t += 1
        return self.eps
