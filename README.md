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
  stop_opts: {d2_thr: 0.15, anneal: false, d2_tau_c: 5, tilt_guard: true, width_tol: ens, axis_check: true, axis_win: tau_x}
```

Exploration then stops only once the worst principal direction is stationary between two adjacent windows of five
autocorrelation times. It is off by default: on near-Gaussian posteriors it is not needed, and it lengthens exploration on
hard ones (the price of covering them). A production run that reaches its effective sample size but keeps failing the
drift test is the sign that this option was needed. The stop options of a resumed exploration are taken from the current
run file, so the option can be switched on when resuming from a checkpoint.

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

## Parallelisation

The cost is the Boltzmann code, so the unit of parallelism is one **worker = one cobaya model with its own CAMB**.
Rank 0 is the driver (sampler dynamics and surrogate fits); every other MPI rank is a worker, and each stage sends one
batch ("wave") of points to all workers at once.

- **Size the pool, not the chains.** The number of exploration chains (workers / 2) and production chains (= workers) is
  derived from the pool, so every wave fills every worker. More nodes means more chains per wave, not faster single
  evaluations. 4 nodes (240 workers) is the validated size.
- **Threads per worker.** CAMB scales poorly beyond ~4 threads, so `launch_perlmutter.sh` gives every worker 2 physical
  cores (4 hardware threads, `OMP_NUM_THREADS=4`): 64 workers on a 128-core node. The first node runs the driver on 32
  cores plus 48 workers.
- **Driver.** Surrogate fits run on the driver in a background thread while the workers evaluate, so they cost little wall
  time on CPU. A GPU is not needed.
- **Other clusters.** Any launcher works as long as it starts `python -m zaps.run <run.yaml> <tag>` on all ranks
  under Slurm `srun` (the pool size is read from `SLURM_NTASKS`), with `OMP_NUM_THREADS` set and ranks pinned to disjoint
  cores, e.g. `srun -n 256 -c 4 --cpu-bind=cores python -m zaps.run run.yaml tag`. Without `srun` the same command
  runs serially in one process, which is only useful for checks.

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
  jaxlikes/         JAX ports of the CMB likelihoods
  defaults.yaml     every setting and its validated value
examples/           cobaya yamls + run configs
scripts/            Perlmutter launcher and CPU pinning
setup/              CAMB + CosmoRec build script
```

The JAX likelihoods cover Planck CamSpec NPIPE (full TTTEEE and lite), ACT DR6 (MFLike and lite) and the plik-lite ACT
cut; SPT-3G (candl) is differentiated directly. Nuisance parameters of any other likelihood get finite-difference
gradients at the cached CAMB result, which are still cheap.

Some code comments cite experiment names and section numbers of the research notes this code was distilled from; they
are not needed to use the package.

## License

MIT, see [LICENSE](LICENSE).
