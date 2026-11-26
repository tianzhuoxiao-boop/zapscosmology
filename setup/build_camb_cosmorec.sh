#!/bin/bash
# Build the validated CAMB 1.6.7 + CosmoRec (the theory code of every gradfree chain).
#   bash setup/build_camb_cosmorec.sh <install_dir>        (needs gfortran >= 9, g++, GSL: `conda install -c conda-forge gsl`)
# Then: export CAMB_PATH=<install_dir>/CAMB      (the gflcamb run puts it first on PYTHONPATH)
# Perlmutter: `module load PrgEnv-gnu` and run inside the conda env that has gsl (it uses $CONDA_PREFIX for GSL).
set -euo pipefail
D=$(realpath -m "${1:?usage: build_camb_cosmorec.sh <install_dir>}"); HERE=$(cd "$(dirname "$0")" && pwd)
GSL=${GSL_PREFIX:-${CONDA_PREFIX:?set GSL_PREFIX or activate the conda env that has gsl}}
mkdir -p "$D"; cd "$D"

# CosmoRec (cmbant fork, commit 0867690) + parser fix
[ -d CosmoRec ] || git clone https://github.com/cmbant/CosmoRec.git
git -C CosmoRec checkout -q 086769055f61ae0c244a53dd381ee65b624d0ac3
git -C CosmoRec apply "$HERE/cosmorec_parser.patch"
sed -i "s|^GSL_INC_PATH = .*|GSL_INC_PATH = $GSL/include|; s|^GSL_LIB_PATH = .*|GSL_LIB_PATH = $GSL/lib|" CosmoRec/Makefile.in

# CAMB 1.6.7 (commit 6c978c7) + CosmoRec.vX runtime-parameter port
[ -d CAMB ] || git clone --recursive https://github.com/cmbant/CAMB.git
git -C CAMB checkout -q 6c978c716e163157c95191ee1c089e8b36c8adb9
git -C CAMB submodule update -q --init --recursive
git -C CAMB apply "$HERE/camb_1.6.7_cosmorec.patch"

cd CAMB/fortran
make python RECOMBINATION_FILES="recfast cosmorec" COSMOREC_PATH="$D/CosmoRec/" \
     GSL_LINK="-L$GSL/lib -Wl,-rpath,$GSL/lib -lgsl -lgslcblas"
cp Releaselib/camblib.so ../camb/
cd "$D"
PYTHONPATH="$D/CAMB" python -c "
import camb; p = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.12, recombination_model='CosmoRec')
print('CAMB', camb.__version__, 'CosmoRec OK, theta* =', camb.get_background(p).get_derived_params()['thetastar'])"
echo "export CAMB_PATH=$D/CAMB"
