#!/bin/bash
# Run zaps on a desilike target on every node of the current Slurm allocation (Perlmutter CPU nodes).
#
#   scripts/launch_perlmutter_desilike.sh <run.yaml> <tag> [--seed N] [--set a.b=v ...] [--only init,explore]
#
# Layout: node 0 = the driver (32 cores) + 24 workers; every other node = 32 workers.  Each worker owns 4 cores
# (OMP_NUM_THREADS=8) and one desilike posterior with its own Boltzmann code.  4 nodes -> 120 workers.
# Needs: an environment with desilike >= 2.0 and its theory codes already active; ZAPS_PYTHON (default `python`);
# DESILIKE_PATCHED = directory holding the patched copy of desilike (see patches/), put first on PYTHONPATH if set.
# Logs: <run.yaml dir>/runs/<tag>.driver.log (everything) and <out_dir>/<tag>.log (summary).
set -u
CFG=$(realpath "${1:?usage: launch_perlmutter_desilike.sh <run.yaml> <tag> [options]}"); TAG=${2:?tag}; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd); PY=${ZAPS_PYTHON:-python}
: "${SLURM_JOB_NODELIST:?run this inside a Slurm allocation (salloc / sbatch)}"
export PYTHONPATH=${DESILIKE_PATCHED:+$DESILIKE_PATCHED:}$REPO${PYTHONPATH:+:$PYTHONPATH}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
LOG=$(dirname "$CFG")/runs; mkdir -p "$LOG"; cd "$(dirname "$CFG")"
HF=$LOG/$TAG.hosts; H=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); : > "$HF"
for i in "${!H[@]}"; do n=32; [ "$i" = 0 ] && n=25; for _ in $(seq $n); do echo "${H[$i]}" >> "$HF"; done; done
export SLURM_HOSTFILE=$HF; NR=$(wc -l < "$HF")
echo "START $TAG $(date +%T): ${#H[@]} nodes, $NR ranks ($((NR - 1)) workers); log $LOG/$TAG.driver.log"
srun -n "$NR" --distribution=arbitrary --whole --cpu-bind=none bash "$REPO/scripts/pin_perlmutter_desilike.sh" "$PY" -u -m zaps.run "$CFG" "$TAG" "$@" \
    > "$LOG/$TAG.driver.log" 2>&1
rc=$?; grep -E "done:|TOTAL" "$LOG/$TAG.driver.log" | tail -5
# Workers can crash in interpreter teardown after every output is written, so success is judged from the log.
if ! grep -q "production\] done" "$LOG/$TAG.driver.log"; then
    echo "END $TAG not finished (srun rc=$rc) $(date +%T): see $LOG/$TAG.driver.log (rerun the same command to resume)"; exit 1
fi
echo "END $TAG ok $(date +%T)"; exit 0
