"""CosmoTarget: the posterior of a cobaya yaml as a batched black box for the MPI pool.

  logp(X)        cobaya's exact log posterior for every row (one CAMB run each; -inf outside the prior box or on failure)
  fast_grad(X)   (log p, d log p / d x_fast) for every row: one CAMB run + exact partials for the fast nuisance parameters at that
                 row's cached spectra (JAX autodiff of the likelihoods, worker.py)

Under srun with more than one task, rank 0 returns from the constructor as the driver and every other rank serves evaluations
(pocomc MPIPool) until the driver exits; without srun everything runs in this process.  The slow / fast split, the box and the
reference distribution come from rank 0's own cobaya model, in process (LESSONS 1: never start a cobaya subprocess inside srun).
Workers build their models BEFORE entering the pool loop, concurrently with the master.

Counters: calls (rows evaluated), rounds (batches), waves (ceil(batch / pool) per batch = the wall-time unit), batches ((rows, s)).
Port of gradfree_laps gfl/target.py + bench_targets._cobaya + run_real eval functions (validated CAMB path, 2026-11-12).
"""
import os, sys, time
import numpy as np

from . import worker as W


class CosmoTarget:
    def __init__(self, yaml_file, fast="auto", fast_partials="jax", say=print):
        os.environ["GFLCAMB_YAML"] = os.path.abspath(yaml_file); os.environ["GFLCAMB_FAST_PARTIALS"] = fast_partials
        self.pool = None
        if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1:
            from mpi4py import MPI
            if MPI.COMM_WORLD.Get_rank() > 0:
                try: W.model()                                # build this worker's cobaya model now, in parallel with the master
                except Exception as e: print(f"[gflcamb worker] eager model build failed, lazy on the first task: {e!r}", flush=True)
            from pocomc import MPIPool
            try:
                self.pool = MPIPool(use_dill=True)            # workers block here until the driver closes the pool ...
            except SystemExit:                                # ... then pocomc calls sys.exit(0); interpreter teardown of CAMB/JAX/MPI
                sys.stdout.flush(); sys.stderr.flush()        # segfaults (job 61245982), so leave without teardown
                os._exit(0)
            import atexit; atexit.register(self.pool.close)
        t0 = time.time(); m = W.Cosmo(yaml_file); W.set_model(m) if self.pool is None else None
        self.d, self.names = m.d, list(m.pnames); self.lo, self.hi = m.lo.copy(), m.hi.copy()
        self.ref_loc, self.ref_scale, self.proposal = m.ref_loc.copy(), m.ref_scale.copy(), m.proposal.copy()
        self.slow_idx = m.slow_idx()
        if isinstance(fast, str) and fast == "auto":
            self.fast_idx = np.setdiff1d(np.arange(self.d), self.slow_idx)
        else:
            self.fast_idx = np.array(sorted(self.names.index(n) for n in fast), int); self.slow_idx = np.setdiff1d(np.arange(self.d), self.fast_idx)
        self._m = m if self.pool is None else None            # the master keeps no model under a pool (it never evaluates)
        self.pooled = self.pool is not None; self.pool_size = (self.pool.size if self.pooled else 1)
        self.calls = 0; self.rounds = 0; self.waves = 0; self.batches = []; self.fast_evals = 0
        say(f"TARGET {os.path.basename(yaml_file)}: d={self.d}, slow={[self.names[i] for i in self.slow_idx]}, "
            f"fast={[self.names[i] for i in self.fast_idx]}, pool={self.pool_size} ({time.time() - t0:.0f} s)")

    # -------------------------------------------------------------------------------------------------------------- helpers
    def inbox(self, X):
        X = np.asarray(X); return np.all((X >= self.lo) & (X <= self.hi), -1)

    def ref_draws(self, n, seed):
        """n draws of the yaml's ref distribution, clipped to the box (cobaya's own start distribution)."""
        rng = np.random.default_rng(seed)
        return np.clip(self.ref_loc + self.ref_scale * rng.standard_normal((n, self.d)), self.lo, self.hi)

    def _map(self, fn, tasks):
        return list(self.pool.map(fn, tasks)) if self.pooled else [fn(t) for t in tasks]

    def _count(self, n, dt):
        self.calls += int(n); self.rounds += 1; self.batches.append((int(n), dt))
        self.waves += max(1, -(-int(n) // max(self.pool_size, 1)))

    # ------------------------------------------------------------------------------------------------------------ evaluation
    def logp(self, X):
        X = np.asarray(X, float); sh = X.shape[:-1]; Xf = X.reshape(-1, self.d)
        out = np.full(len(Xf), -np.inf); ok = self.inbox(Xf) & np.all(np.isfinite(Xf), 1); t0 = time.time()
        if ok.any():
            v = np.asarray(self._map(W.eval_logp, list(Xf[ok])), float); out[ok] = np.where(np.isfinite(v), v, -np.inf)
        self._count(len(Xf), time.time() - t0)
        return out.reshape(sh)

    def fast_grad(self, X, h=None):
        """(log p, G) with G[:, j] = d log p / d x_{fast_idx[j]}; h = per-fast-axis step used only by the FD pieces (the tabulated
        Planck low-l A_planck term and the prior), 1e-4 by default as in the validated runs."""
        X = np.asarray(X, float); fi = self.fast_idx
        if fi.size == 0:
            return self.logp(X), np.zeros((len(X), 0))
        h = np.full(fi.size, 1e-4) if h is None else np.broadcast_to(np.asarray(h, float), (fi.size,))
        t0 = time.time(); res = self._map(W.eval_logp_fastgrad, [(x, fi.tolist(), h.tolist()) for x in X])
        self._count(len(X), time.time() - t0); self.fast_evals += int(sum(r[2] for r in res))
        lp = np.array([r[0] for r in res], float); G = np.array([r[1] for r in res], float)
        bad = ~self.inbox(X); lp[bad] = -np.inf; G[bad] = np.nan
        return np.where(np.isfinite(lp), lp, -np.inf), G

    def write_box_cache(self, path):
        """the research engines' box cache (cosmo_yamls/<stem>.params.npz format)."""
        np.savez(path, lo=self.lo, hi=self.hi, proposal=self.proposal, ref_loc=self.ref_loc, ref_scale=self.ref_scale,
                 pnames=np.array(self.names), prior_sd=np.full(self.d, np.nan))

    def close(self):
        if self.pooled:
            self.pool.close()
