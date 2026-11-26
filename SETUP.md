# Setup (NERSC Perlmutter CPU)

1. **Python env + jaxlikes**: follow `SETUP.md` in [jaxlikes](https://github.com/tianzhuoxiao-boop/jaxlikes) (same env; CPU jax is
   enough here), then add `pip install pocomc==1.2.6 mpi4py torch dill`. jaxlikes supplies the JAX nuisance gradients
   (CamSpec, ACT, SPT) used during exploration.
2. **CAMB 1.6.7 + CosmoRec** (the validated theory build, ~2 min, needs `gsl` in the env: `conda install -c conda-forge gsl`):
   ```bash
   module load PrgEnv-gnu
   bash setup/build_camb_cosmorec.sh $SCRATCH/camb167      # prints the CAMB_PATH to export
   ```
3. **Likelihood data**: `cobaya-install examples/w0wamnu/base_mnu_w_wa_baocmb_camb167.yaml -p $COBAYA_PACKAGES_PATH`
   (Planck low-l, ACT DR6, SN). The DESI Lya-FS BAO likelihood, its covmat and the SPT candl index are read from DESI
   CFS paths in that yaml (DESI members only).
4. **Env** (then see README "Run the example"):
   ```bash
   export GFL_PYTHON=$(which python)
   export CAMB_PATH=$SCRATCH/camb167/CAMB
   export COBAYA_PACKAGES_PATH=$SCRATCH/cobaya-packages
   export GFLCAMB_JAXLIKES=/path/to/jaxlikes
   ```
