# gflcamb: gradient-free LAPS

Gradient-free LAPS for cosmology posteriors given as a cobaya yaml (CAMB + likelihoods), on an MPI pool of CPU workers.
No gradients of the theory code are needed: a Newton/EL2O init, sparse finite-difference LAPS exploration with a
quadratic+MLP surrogate, then endpoint Metropolis-Hastings production (every accepted point is an exact CAMB evaluation).

```
cobaya yaml -> [init] Newton + EL2O -> [explore] sparse-FD LAPS -> [handoff] band -> [production] endpoint MH -> samples
```

`python -m gflcamb.pipeline <run.yaml> <tag>` runs all four stages in one allocation; it drives the stage scripts in this
directory (`pipeline.py`, `sparsefd_mclmc.py`, `make_rows_inputs.py`, `run_real.py`). Every setting and its validated value
is in `gflcamb/defaults.yaml` (gflcamb) and `configs/defaults.yaml` (stage scripts); a run yaml states only what differs.

## Requirements (full install: SETUP.md)

- Python env with cobaya (+ the likelihoods in your yaml), numpy, scipy, jax (CPU is enough), blackjax, optax, pocomc, mpi4py.
- CAMB 1.6.7 built with CosmoRec (the validated build); the example yaml uses `path: global`, so put it on `PYTHONPATH`.
- A clone of [jaxlikes](https://github.com/tianzhuoxiao-boop/jaxlikes) (JAX nuisance-parameter gradients of the CMB likelihoods).

```bash
export GFL_PYTHON=/path/to/env/bin/python
export CAMB_PATH=/path/to/CAMB-1.6.7-cosmorec            # dir that contains camb/
export COBAYA_PACKAGES_PATH=/path/to/cobaya-packages
export GFLCAMB_JAXLIKES=/path/to/jaxlikes
```

## Run the example (w0wa + Sigma mnu, DESI DR2 BAO + Lya FS + DES-Dovekie + CMB)

```bash
cd gflcamb
# login node: check the commands each stage will run
$GFL_PYTHON -m gflcamb.pipeline examples/w0wamnu/run.yaml w0wamnu_s1 --dry-run
# 4 CPU nodes, ~25-30 min: the whole pipeline (it launches each stage with srun itself)
salloc -N 4 -C cpu -q interactive -t 00:45:00 -A <account> \
  bash -c "cd $PWD && $GFL_PYTHON -m gflcamb.pipeline examples/w0wamnu/run.yaml w0wamnu_s1"
```

Output: `examples/w0wamnu/runs/w0wamnu_s1_s1.npz`, key `positions` = the posterior samples (columns in the order of the
yaml's sampled params, `pnames`). Rerunning the same command resumes (finished stages are skipped); `--only init` stops
after one stage; `--set production.ess_target=2000` overrides one value.

For your own posterior: copy `examples/w0wamnu/run.yaml`, point `yaml:` at your cobaya yaml (`x0:` is an optional start
point, e.g. a best fit). The first run writes `cosmo_yamls/<stem>.params.npz` (the prior box); delete it if you change
the yaml's params block.

Code comments that cite `LESSONS n`, `RESULTS.md sec. n`, `RESEARCH_PROGRAM` or `runs_*/` scripts point to the research
notebook this code was distilled from; it is not part of this repo and is not needed to run anything.
