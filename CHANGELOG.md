# Changelog

Changes to the public package, newest first. Each entry names the commit that made it; `git show <commit>` gives the
full diff. Dates are when the change was pushed.

## Unreleased (local branch `explore-fused`, not pushed)

- `c092dc7` **Exploration: each measurement window runs as one compiled loop** (default settings; `explore.fused: false`
  restores the step-at-a-time loop). Stepping was 15-24% of exploration wall time in the CAMB and full-shape logs.
  Same algorithm: positions, momenta, forces and random keys equal the old loop bit for bit; the accumulated energy
  error differs by at most 3e-14 nats, so whole runs agree until that last bit changes a decision. The step-ordered
  bookkeeping (stop checks, metric adaptation, log) was checked bit for bit, including a stop inside a window and a resume
  from a mid-window checkpoint. On login with a background fit: 3.6-4.0 against 5.1-9.2 ms per step. Three seeds on a
  synthetic d=25 target: stop points (96-160 calls per chain) and final cloud widths indistinguishable from the old loop.
  Not yet run on compute nodes.

## 2026-12-11

- `816d3e6` **Full-shape example: exploration chains = the default.** `examples/fullshape_desi/run.yaml` set
  `explore.nchains: 120` on 120 workers, i.e. two waves per exploration step; it now uses `auto` (60 chains, one wave per
  step), as the README recommends. Not yet re-run on this example.
- `2c90402` **README: full-shape start-up.** The measured 31-minute run built its workers lazily (first init batch 12 min
  after launch). Workers now build at start-up in parallel (default since `144f434`; 4.5 min on the 25-parameter run), so
  expect about 7 min less. The measured breakdown is kept.

## 2026-12-10

- **Production: each transition's surrogate trajectory runs as one compiled loop**, and the wall reflection exits once
  nothing more can change (it always made 32 passes). Same draws: bitwise identical on a d=12 test with active walls
  (200 chains, 60 transitions). At d=90 a surrogate step went from 37 ms to 4 ms. In the 90-parameter run (freal7)
  trajectories were 43% of production wall time: about 17 min of production becomes about 10 (projected from the
  logged step counts). d=25 full shape: about 9% of production.
- **`explore.nchains: auto` now gives one full wave for any pool of 64 or more workers** (workers / 2). The old floor of
  64 chains made every step two waves below 128 workers, which halves the pace (desilike, 95 workers: 5.7 against
  2.75 s per call per chain). The desilike template no longer has to set it by hand.
- **Unknown stage options are an error at start-up.** `production: n: ...` in the two desilike example configs never did
  anything: production chains are `handoff.n`, by default the worker pool, which is what the validated runs used. Removed.
- The final `MIX-CHECK` uses the stop rule's autocorrelation time. Before, it was skipped (never `SLOWMIX`) whenever
  production kept fewer than 20 transitions, which is the usual case on the 13-15 parameter examples.
- **`scripts/reconstruct_marginalised.py`:** exact posteriors of the parameters desilike marginalises analytically,
  from a ZAPS chain (one conditional Gaussian draw per chain draw).
- **Full-shape example** `examples/fullshape_desi` (DESI members only) with `scripts/launch_perlmutter_desilike.sh`: the
  run files of the validated six-bin P + B + BAO + Lyα + BBN run (35 parameters, 31 min, 0.08 sd from the DESI emcee
  chain). Marked as in testing.
- **desilike template:** the commented stop option now names `axis_win: equiv`, as the README does.
- **Exploration stop for strongly non-Gaussian posteriors: equivalence test** (`axis_check: true, axis_win: equiv`,
  opt-in). Replaces the significance test of `1b4d541` as the recommended setting. A direction now passes only when its
  change between adjacent windows is shown to be below what the start ensemble can resolve. Reason: the significance
  test passed by chance on a cloud that was still spreading (a 47-chain run stopped at 160 calls per chain; the chains
  arrive near 500). Replayed on saved explorations; not yet used in a full run. `axis_win: tau_x` is kept unchanged for
  reproducing earlier runs.
- **README: "How to parallelise: minimise wall time"** replaces the short parallelisation section. Rules and measured
  timings from the BAO + CMB and full-shape runs. The desilike template now uses workers / 2 exploration chains, so each
  exploration step is one wave.
- `0e114b9` **desilike target: cheaper memory clean-up after each call.** Garbage collection every 50th call instead of
  every call; 3.5 s to 2.6 s per evaluation, same log posterior, memory flat.
- `144f434` **desilike target.** Samples a desilike posterior with the exact theory (no emulator); patch for desilike
  2.0.0 in `patches/`; template in `examples/desilike/`.
- `1b4d541` **Exploration stop: per-direction test** (`axis_check: true, axis_win: tau_x`, opt-in), and a resumed
  exploration now takes its stop options from the current run file.

## 2026-12-09

- `514b1f4` README: nuisance pre-fit for many-nuisance posteriors; measured w0wa+mnu timing.
- `c18cc5f` 90-parameter full-CMB w0wa+mnu example.
- `4a3923e` Launcher judges success from the log; measured Omega_k timing.
- Earlier commits: first public version (package, BAO + CMB examples, JAX likelihoods, Perlmutter launcher). See `git log`.
