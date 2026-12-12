# ZAPS: zeroth-order adaptive parallel sampler

ZAPS is a fast sampler for cosmological posteriors defined by a [cobaya](https://cobaya.readthedocs.io) yaml (CAMB +
likelihoods). It uses only posterior values (no gradients of the Boltzmann code), adapts every stage to the posterior and
to the size of the worker pool, and runs on an MPI pool of CPU workers. This repository is its implementation for
cobaya + CAMB. Typical cost on 4 Perlmutter CPU nodes:
10-20 minutes and ~16k CAMB calls for a DESI + CMB posterior, instead of hours of MCMC.

```
cobaya yaml ─> init ─> explore ─> hand-off ─> production ─> posterior draws
```

| stage | what it does |
|---|---|
| **init** | noise-aware trust-region Newton to the best fit, Laplace approximation, EL2O Gaussian fit |
| **explore** | ensemble microcanonical dynamics on a surrogate of log p (quadratic + MLP residual) trained on sparse finite differences of the true posterior |
| **hand-off** | selects the converged part of the exploration as training set and start ensemble |
| **production** | Metropolis-Hastings with surrogate trajectories: every accepted point is an exact cobaya evaluation, so the draws target the exact posterior |

Parameters are split automatically into **slow** ones (inputs of CAMB: finite differences) and **fast** ones (likelihood
nuisances: exact gradients from the JAX likelihoods in `zaps/jaxlikes`, at no extra CAMB call).

## Install

```bash
git clone https://github.com/tianzhuoxiao-boop/zapscosmology.git
```

No build step: the launch script puts the clone on `PYTHONPATH`. You need a Python environment with cobaya, the likelihoods
of your yaml, JAX and MPI, plus CAMB — see [SETUP.md](SETUP.md).

## Quick start (Perlmutter)

```bash
cd zapscosmology
export ZAPS_PYTHON=/path/to/env/bin/python          # the environment's python
export CAMB_PATH=/path/to/CAMB                      # directory that contains camb/ (omit if CAMB is installed in the env)

# 1. once per yaml, on a login node (~1 min): checks that the model loads, writes the parameter caches next to the yaml
PYTHONPATH=$CAMB_PATH:$PWD $ZAPS_PYTHON -m zaps.prepare examples/omegak/cobaya.yaml

# 2. run on 4 CPU nodes
salloc -N 4 -C cpu -q interactive -t 00:30:00 -A <account>
scripts/launch_perlmutter.sh examples/omegak/run.yaml omk1
```

The launcher prints a one-line summary per stage when it finishes; follow a run with
`tail -f examples/omegak/runs/omk1.log`.

At the very end `srun` may print `Segmentation fault` lines for some workers: they crash while the Python interpreter
shuts down (CAMB / JAX / MPI teardown), after all outputs are written. This is harmless; the launcher reports `END <tag> ok`
based on the log.

Output: `examples/omegak/runs/omk1_draws.npz`

```python
import numpy as np
z = np.load("examples/omegak/runs/omk1_draws.npz")
draws, names = z["positions"], list(z["names"])     # (n, d) equally weighted posterior draws; column names
print(str(z["status"]))                              # "converged" when the ESS target was reached
```

For plots, `getdist.MCSamples(samples=draws, names=names)` works directly.

## Examples

| example | model and data | d | CAMB | 4 nodes |
|---|---|---|---|---|
| `examples/omegak` | ΛCDM + Ω_k; DESI DR2 BAO (public) + CMB (Planck low-ℓ, CamSpec-lite, ACT DR6-lite, SPT-3G D1-lite, CMB lensing) | 13 | 2.0 | ~21 min, ~16k calls |
| `examples/w0wamnu` | w0wa + Σm_ν; DESI DR2 BAO + Lyα + the same CMB | 15 | 1.6.7 | 12-14 min, 16-18k calls |
| `examples/w0wamnu_fullcmb` | w0wa + Σm_ν; DESI DR2 BAO + Lyα + full CMB likelihoods (Planck CamSpec NPIPE TTTEEE, ACT DR6 MFLike, SPT-3G D1 multifrequency, low-ℓ, lensing) | 90 | 1.6.7 | ~55 min, ~50k calls |

Each directory holds the cobaya yaml (`cobaya.yaml`) and the run config (`run.yaml`). The two `w0wamnu` examples read the
DESI Lyα BAO likelihood from the DESI collaboration disk at NERSC (DESI members only); `omegak` uses public likelihoods
only. The 90-parameter example has 81 nuisance parameters, all with exact JAX gradients; it takes about one hour, so plan
for a second allocation (rerunning the same command resumes). All use `recombination_model: CosmoRec`, so CAMB must be built with CosmoRec (`setup/build_camb_cosmorec.sh`);
`omegak` is set up for CAMB 2.0, which evaluates faster.

## Your own posterior

1. Write the cobaya yaml as you would for `cobaya-run` (the `sampler` block is ignored). Sampled parameters need a uniform
   (`min`/`max`) or Gaussian (`dist: norm`) prior. Good `ref` values (or a start point) matter: the init is a local optimiser.
2. Write a run config next to it — two lines are enough:
   ```yaml
   yaml: my_model.yaml        # paths are relative to the run config
   out_dir: runs
   ```
   Optional: `init: {x0: start.npz}` with a start point, e.g. the ΛCDM best fit (`.npz` with `x_opt` and `pnames`, a `.npy`,
   or a list). Everything else defaults to `zaps/defaults.yaml`, the settings the examples were validated with.
3. `python -m zaps.prepare my_model.yaml` on a login node, then `scripts/launch_perlmutter.sh my_run.yaml <tag>` in an
   allocation.

Useful options of `zaps.run` (the launcher passes them through):

| option | effect |
|---|---|
| `--seed N` | random seed (default 1) |
| `--set production.stop_opts.target=2000` | override any config value, here the effective sample size (default 1000) |
| `--only init` / `--only init,explore` | run only some stages |

**Resuming.** Each stage writes `<out_dir>/<tag>_<stage>.pkl`, and an existing stage file is loaded instead of recomputed.
Rerunning the same command after a timeout continues where it stopped (exploration checkpoints itself every 10 minutes;
production keeps `<tag>_draws_partial.npz`). Use a new tag for a new run.

**Strongly non-Gaussian posteriors.** The default exploration stop tests the width of the chain cloud averaged over all
directions. A posterior with one long curved or one-sided direction among many well-behaved ones (for example a heavy
shoulder in a bias parameter) can pass that average while the cloud is still spreading along it; production then has to
fill the missing region itself and converges slowly. For such targets add a per-direction test to the run file:

```yaml
explore:
  stop_opts: {d2_thr: 0.15, anneal: false, d2_tau_c: 5, tilt_guard: true, width_tol: ens, axis_check: true, axis_win: equiv}
```

Exploration then stops only once every principal direction of the cloud is *shown* to be stationary between two adjacent
windows: the change in width and position, plus its uncertainty, must be smaller than what the production start
ensemble could resolve (24% in width for 95 chains). The window is at least five autocorrelation times and is lengthened
until the test is that precise, so a short noisy window cannot pass. The log reports each verdict on an `AXIS-EQUIV` line.

- It is off by default: near-Gaussian posteriors do not need it, and it lengthens exploration (on the test below the
  stop comes up to about 190 calls per chain after the chains have arrived).
- A production run that reaches its effective sample size but keeps failing the drift test is the sign it was needed.
- The stop options of a resumed exploration are taken from the current run file, so it can be switched on when resuming.
- Status: developed on one posterior (DESI DR2 power spectrum + BAO with a wide counterterm prior, 25 parameters). Replayed
  on two saved explorations of it (95 and 47 chains), it never stops before the non-Gaussian shoulder is covered. It has not yet been used
  in a full run. `axis_win: tau_x`, the earlier version, passes when a change is merely *not significant*; that can happen
  early by chance and it is kept only so that earlier runs can be reproduced.

## desilike posteriors (full-shape analyses, exact theory)

**Purpose.** `zaps/desilike_target.py` lets ZAPS sample a posterior defined with [desilike](https://github.com/cosmodesi/desilike)
(version 2.0 or later, the JAX version) instead of a cobaya yaml. It is meant for analyses whose theory is a Boltzmann code
followed by a perturbation-theory model, such as galaxy power spectrum and bispectrum fits, when you want to run the
**exact theory without training an emulator**: a new model, a new parameter range or changed priors.

**How it works.**
- The log posterior is desilike's own, evaluated on the MPI workers. Analytically marginalised parameters stay marginalised.
- The parameters the Boltzmann code depends on are the slow ones. For all others (biases, counterterms, stochastic terms)
  the partial derivatives come from JAX autodiff at the cached Boltzmann solution, so a value and its nuisance gradient cost
  one Boltzmann call. No derivative is ever requested from the Boltzmann code.
- Init, exploration and production are the same as for cobaya targets.

**Use.** Copy `examples/desilike/`, put your analysis in `build_posterior.py` (`get_posterior()` returns the desilike
posterior, built with the exact theory), then:

```bash
python -m zaps.prepare examples/desilike/target.yaml          # once, serial: builds the posterior, writes the parameter caches
srun ... python -m zaps.run examples/desilike/run.yaml tag    # same launcher as for cobaya targets
```

**Notes from running it.**
- *Apply the patch.* `patches/desilike-2.0.0-fast-param-jvp.patch` (one file, `desilike/base.py`; apply with `patch -p1` in
  a copy of the installed package and put the copy first on `PYTHONPATH`). Without it the adapter is correct, but tracing
  the nuisance gradient re-traces the theory once per finite-difference stencil point of the Boltzmann parameters, which
  took more than ten minutes per worker on a six-tracer power spectrum + bispectrum posterior. With it, the workers of a
  five-tracer power spectrum posterior build and compile in about two minutes.
- *Memory.* A worker needs several GB (theory tables plus the compiled graph). On Perlmutter CPU nodes we ran 25 workers per
  node with 5 cores each (`OMP_NUM_THREADS=10`), about 6 GB per worker; denser packing is untested.
- *Box.* Give `box:` in the target file a cosmology range in which the Boltzmann code is known to return; the sampler never
  evaluates outside it.
- *Marginalised parameters.* Their posteriors can be reconstructed exactly afterwards: they are Gaussian given the sampled
  parameters, so one conditional draw per chain draw is enough. `scripts/reconstruct_marginalised.py` does this (usage in
  its header). It needs a second target file that builds the same posterior with those parameters sampled, and costs
  (number of reconstructed parameters + 1) evaluations per draw, so run it in parallel over ranges of draws. Used so far on
  one posterior (the six linear parameters of one tracer of a five-tracer power spectrum fit, 2,432 draws).

**Example (in testing).** `examples/fullshape_desi` is the first full-shape posterior we validated: ΛCDM, DESI DR2 power
spectrum + bispectrum + post-reconstruction BAO of six tracer bins, plus Lyα BAO and a BBN prior, with exact CLASS +
folpsEFT. It has 35 sampled parameters (the linear ones are marginalised analytically).

```bash
export DESI_CLUSTERING=/path/to/desi-clustering      # clone of https://github.com/cosmodesi/desi-clustering
export DESILIKE_PATCHED=/path/to/patched-desilike    # directory that contains the patched desilike/ (see "Apply the patch" above)
python -m zaps.prepare examples/fullshape_desi/target.yaml
salloc -N 4 -C cpu -q interactive -t 01:00:00
scripts/launch_perlmutter_desilike.sh examples/fullshape_desi/run.yaml fs1
```

- *Measured:* 31 minutes end to end on 4 nodes (120 workers), 22,295 exact evaluations: init 16 min, exploration 11 min,
  production 3 min. Means agree with the DESI emcee chain of the same posterior (run with emulators) to 0.08 sd.
- *Start-up is now shorter.* In that run the workers built their posterior lazily, on their first task, so the first
  parallel batch of the init came 12 min after launch. Workers now build and compile at start-up, in parallel with the
  driver's nuisance fit (the default, `ZAPS_EAGER_WORKER=1`): on the 25-parameter power spectrum + BAO posterior the first
  batch came 4.5 min after launch. Expect about 7 min less for this example; it has not been re-run.
- *Exploration chains.* The validated run used 120 exploration chains on 120 workers, i.e. two waves per step. The run
  file now uses the default `nchains: auto` (60 chains, one wave per step; see "How to parallelise"), which has not been
  re-run on this example either.
- *Access:* DESI members only. It needs the `desi-clustering` pipeline and the DR2 full-shape data on the DESI disk at NERSC.
- *Status:* one run, one seed. The run files are the ones of that run except for the number of exploration chains; the launcher is the script of that run with the
  local paths removed and has not been re-run in this form. Full-shape support is still being tested, and this is the
  only full-shape configuration we recommend for now.

**Tested on** DESI DR2 full-shape posteriors with CLASS + folpsEFT and no emulator, on 4 Perlmutter CPU nodes (95 to 120 workers,
about 3 s per evaluation): 25 to 35 sampled parameters converged in 23 to 31 minutes end to end. The directory
`examples/desilike/` is a template for your own analysis; `examples/fullshape_desi/` is the runnable case above.

## Many nuisance parameters: fit them first

With tens of nuisance parameters (foregrounds, calibrations, bandpass shifts) a start point that only knows the
cosmology is far from the best fit: in the 90-parameter example the ΛCDM cosmology with all nuisances at their cobaya
reference values sits about 1500 nats below the maximum. Searching for the best fit from there wastes most of the
initialisation on parameters that cost nothing to move.

Set

```yaml
init:
  x0: start_lcdm.npz      # cosmology of your best guess; nuisances can stay at the cobaya reference values
  fast_fit: true
```

and the initialisation first maximises the posterior over the nuisance parameters alone, at the cosmology of the start
point: one CAMB call, then a few hundred evaluations of the likelihoods at the cached spectra with exact JAX gradients
(seconds to a minute). The log line `INIT start 0: nuisance fit log p ... -> ...` reports the gain. The joint best-fit
search over all parameters starts from the fitted point. `examples/w0wamnu_fullcmb/run.yaml` does this; it is not needed
for the 13- and 15-parameter examples, which have 6 nuisances each.

A start file is an `.npz` with `x_opt` (one row, in the order of the sampled parameters) and `pnames`. The simplest way
to make one is to take the cobaya reference point and overwrite the cosmological entries with your best guess.

## How to parallelise: minimise wall time

One rule explains every choice below:

> **wall time = (number of waves) x (time of the slowest evaluation in a wave) + driver work**

Rank 0 is the driver (sampler dynamics and surrogate fits). Every other MPI rank is a **worker** holding one model with
its own Boltzmann code. Each stage sends one batch of points (a "wave") to all workers at once and waits for the
slowest. A single evaluation cannot be made much faster with more threads, so the only real parallelism is *more
evaluations at the same time*, and the only ways to lose time are waves that are not full, waves that are slower than
they need to be, and work between waves.

**1. Give a worker only the threads the theory code can use.** CAMB stops scaling at about 4 threads. Extra threads per
worker are idle cores; more workers are more evaluations per wave.
- BAO + CMB with CAMB: 2 physical cores per worker (`OMP_NUM_THREADS=4`), 64 workers on a 128-core node.
- Full shape with CLASS + folpsEFT through desilike: a worker needs about 6 GB, so 25 workers per node with 5 cores
  each (`OMP_NUM_THREADS=10`). Here memory, not cores, sets the density.

**2. Make every batch exactly one full wave.** The log prints a `POOL` line for each stage with the number of waves and
the utilisation; it should read `1 wave(s)` and close to 100%.
- *Exploration* pays 2 evaluations per chain per step, so the right number of chains is **workers / 2**. With 95 chains on
  95 workers each step is two waves, and the chains advance half as fast for the same wall time (measured: 5.7 s against
  3.1 s per call per chain). More chains give the surrogate more data per step, but exploration is limited by how far the
  chains have travelled, not by data.
- *Production* pays 1 evaluation per chain per transition, so chains = workers (the default).
- `explore.nchains: auto` (the default) uses workers / 2, i.e. one full wave per step (47 chains for 95 workers). Only below
  64 workers does it run several full waves per step, to keep at least 32 chains.

**3. Know what more nodes buy.** Exploration needs a number of calls *per chain* that the posterior sets (about 100 to
300 for the near-Gaussian examples here, about 500 with a long non-Gaussian shoulder). More nodes add chains, not
speed, so they do not shorten exploration. They do shorten production, whose effective sample size per transition grows
with the number of chains, and the init at high dimension, whose finite-difference Hessian is spread over the pool.
Four nodes is the validated size; beyond that the return is mostly in production.

**4. Keep the wave as fast as its slowest worker.** Pin every rank to its own whole cores (the launcher does), never
oversubscribe, and leave memory headroom: one swapping or contended worker delays all the others.

**5. Time one evaluation and look at its parts.** Everything a worker does per call is multiplied by the number of
waves. In the full-shape runs a garbage-collection step after each call cost 0.8 s of 3.5 s without doing anything
useful; removing it took a quarter off every call. Time a new-cosmology call, a same-cosmology call (everything except
the Boltzmann code) and any bookkeeping separately before a long run.

**6. Keep the driver out of the way.** Surrogate fits run in a background thread while the workers evaluate, so they
cost almost no wall time on CPU and a GPU is not needed. The driver keeps its own cores (32 on the first node in the CAMB
layout).

**7. Do the serial work before the allocation.** `python -m zaps.prepare` (model check and parameter caches) runs once
on a login node. Inside the allocation every worker builds and compiles its model in parallel at start-up. Launch
immediately after the allocation is granted; stages checkpoint, so a run that hits the time limit resumes.

**Measured end to end** (Perlmutter CPU nodes, one seed each):

| posterior | parameters | workers | per evaluation | end to end |
|---|---|---|---|---|
| BAO + lite CMB, CAMB (`examples/omegak`, `examples/w0wamnu`) | 13 to 15 | 240 on 4 nodes | CAMB-bound | 12 to 21 min |
| BAO + full CMB likelihoods, CAMB (`examples/w0wamnu_fullcmb`) | 90 | 240 on 4 nodes | CAMB-bound | about 55 min |
| Full shape, CLASS + folpsEFT (desilike) | 25 to 35 | 95 to 120 on 4 nodes | about 3 s | 23 to 31 min |
| The same with a wide counterterm prior (long non-Gaussian shoulder) | 25 | 95 on 4 nodes | about 2.6 s | 56 min |

**Other clusters.** Any launcher works as long as it starts `python -m zaps.run <run.yaml> <tag>` on all ranks under
Slurm `srun` (the pool size is read from `SLURM_NTASKS`), with `OMP_NUM_THREADS` set and ranks pinned to disjoint cores,
e.g. `srun -n 256 -c 4 --cpu-bind=cores python -m zaps.run run.yaml tag`. Without `srun` the same command runs serially
in one process, which is only useful for checks.

## Checking a result

- `<tag>.log` ends with `production converged` when the effective-sample-size target was met; `SLOWMIX` flags slow
  mixing (treat the draws with care and rerun with a larger ESS target).
- The production stage is exact for any surrogate, so a poor surrogate costs acceptance, not correctness. The log
  reports the acceptance rate and the integrated autocorrelation time.
- Independent seeds (`--seed 2`, new tag) should agree within their Monte Carlo error.

## Layout

```
zaps/            the package: run.py (driver), init/optim/el2o, explore, handoff, production, stops, surrogate, dynamics
  cobaya_target.py  cobaya model per MPI rank, pool, nuisance gradients
  desilike_target.py  the same for a desilike posterior (autodiff nuisance gradients)
  jaxlikes/         JAX ports of the CMB likelihoods
  defaults.yaml     every setting and its validated value
examples/           cobaya yamls + run configs; fullshape_desi/ is a desilike full-shape example, desilike/ a template
patches/            patch for desilike 2.0.0 (fast tracing of nuisance gradients)
CHANGELOG.md        what changed, by date, with the commit of each change
scripts/            Perlmutter launchers and CPU pinning (cobaya targets, and *_desilike for desilike targets)
                    reconstruct_marginalised.py: posteriors of desilike's analytically marginalised parameters
setup/              CAMB + CosmoRec build script
```

The JAX likelihoods cover Planck CamSpec NPIPE (full TTTEEE and lite), ACT DR6 (MFLike and lite) and the plik-lite ACT
cut; SPT-3G (candl) is differentiated directly. Nuisance parameters of any other likelihood get finite-difference
gradients at the cached CAMB result, which are still cheap.

Some code comments cite experiment names and section numbers of the research notes this code was distilled from; they
are not needed to use the package.

## License

MIT, see [LICENSE](LICENSE).
