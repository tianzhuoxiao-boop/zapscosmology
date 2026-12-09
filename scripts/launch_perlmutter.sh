#!/bin/bash
# Run zaps on every node of the current Slurm allocation (Perlmutter CPU nodes).
#
#   scripts/launch_perlmutter.sh <run.yaml> <tag> [--seed N] [--set a.b=v ...] [--only init,explore]
#
# Layout: node 0 = the driver (32 cores) + 48 CAMB workers; every other node = 64 workers.  Each worker owns 2 cores
# (4 hardware threads, OMP_NUM_THREADS=4) and one cobaya model.  4 nodes -> 240 workers.
# Needs: ZAPS_PYTHON (python of the environment; default `python`), CAMB_PATH (directory that contains camb/) if CAMB is not
# installed in the environment.  Logs: <run.yaml dir>/runs/<tag>.driver.log (everything) and <out_dir>/<tag>.log (summary).
set -u
CFG=$(realpath "${1:?usage: launch_perlmutter.sh <run.yaml> <tag> [options]}"); TAG=${2:?tag}; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd); PY=${ZAPS_PYTHON:-python}
: "${SLURM_JOB_NODELIST:?run this inside a Slurm allocation (salloc / sbatch)}"
export PYTHONPATH=${CAMB_PATH:+$CAMB_PATH:}$REPO${PYTHONPATH:+:$PYTHONPATH}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
LOG=$(dirname "$CFG")/runs; mkdir -p "$LOG"
HF=$LOG/$TAG.hosts; H=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); : > "$HF"
for i in "${!H[@]}"; do n=64; [ "$i" = 0 ] && n=49; for _ in $(seq $n); do echo "${H[$i]}" >> "$HF"; done; done
export SLURM_HOSTFILE=$HF; NR=$(wc -l < "$HF")
echo "START $TAG $(date +%T): ${#H[@]} nodes, $NR ranks ($((NR - 1)) workers); log $LOG/$TAG.driver.log"
srun -n "$NR" --distribution=arbitrary --whole --cpu-bind=none bash "$REPO/scripts/pin_perlmutter.sh" "$PY" -u -m zaps.run "$CFG" "$TAG" "$@" \
    > "$LOG/$TAG.driver.log" 2>&1
rc=$?; grep -E "done:|TOTAL" "$LOG/$TAG.driver.log" | tail -5
# The MPI workers can crash in interpreter teardown (CAMB / JAX / MPI) after every output is written; srun then reports
# segmentation faults and a non-zero code.  Success is judged from the log, not from that exit code.
if grep -q "Traceback" "$LOG/$TAG.driver.log" || ! grep -q "done:" "$LOG/$TAG.driver.log"; then
    echo "END $TAG FAILED (srun rc=$rc) $(date +%T): see $LOG/$TAG.driver.log"; exit 1
fi
echo "END $TAG ok $(date +%T)"; exit 0
