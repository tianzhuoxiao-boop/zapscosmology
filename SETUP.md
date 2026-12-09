# Setup (NERSC Perlmutter, CPU nodes)

## 1. Python environment

```bash
module load python PrgEnv-gnu
conda create -n zaps python=3.11 gsl -c conda-forge -y && conda activate zaps

pip install cobaya numpy scipy pyyaml "jax[cpu]" optax pocomc dill
MPICC="cc -shared" pip install --force-reinstall --no-cache-dir --no-binary=mpi4py mpi4py     # mpi4py on Cray MPICH
```

Likelihoods used by the examples:

```bash
pip install candl-like mflike act_dr6_mflike act_dr6_lenslike sacc
pip install git+https://github.com/SouthPoleTelescope/spt_candl_data.git
pip install git+https://github.com/HTJense/camspec_npipe-lite.git
pip install git+https://github.com/ACTCollaboration/DR6-ACT-lite.git
pip install git+https://github.com/qujia7/spt_act_likelihood.git
```

Versions the examples were validated with: Python 3.11, cobaya 3.6.2, jax 0.10.2, optax 0.2.5, numpy 2.4, scipy 1.17,
pocomc 1.2.6, mpi4py 4.1, candl-like 2.2.0, mflike 1.0.2.

## 2. CAMB with CosmoRec

The example yamls use `recombination_model: CosmoRec`, which needs CAMB compiled with CosmoRec (~2 min):

```bash
bash setup/build_camb_cosmorec.sh $SCRATCH/camb2 2.0        # CAMB 2.0   (examples/omegak)
bash setup/build_camb_cosmorec.sh $SCRATCH/camb167          # CAMB 1.6.7 (examples/w0wamnu)
```

Each prints the `CAMB_PATH` to export. A yaml without CosmoRec works with any CAMB (`pip install camb`; leave `CAMB_PATH`
unset).

## 3. Likelihood data

```bash
export COBAYA_PACKAGES_PATH=$SCRATCH/cobaya-packages
cobaya-install examples/omegak/cobaya.yaml -p $COBAYA_PACKAGES_PATH --skip camb
```

For `examples/w0wamnu_fullcmb` run the same `cobaya-install` on its yaml (Planck NPIPE CamSpec and ACT DR6 MFLike data).
The `w0wamnu` examples additionally read the DESI Lyα BAO likelihood from the DESI collaboration disk at NERSC
(`python_path` in their yamls; DESI members only).

## 4. Environment variables

```bash
export ZAPS_PYTHON=$(which python)
export CAMB_PATH=$SCRATCH/camb2/CAMB                 # the CAMB build for the yaml you run
export COBAYA_PACKAGES_PATH=$SCRATCH/cobaya-packages
```

Then follow the Quick start in [README.md](README.md). `python -m zaps.prepare <yaml>` is the installation check: it
builds the model, evaluates the posterior once and reports the slow / fast parameter split.
