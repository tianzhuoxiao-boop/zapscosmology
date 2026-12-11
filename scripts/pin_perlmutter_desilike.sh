#!/bin/bash
# Per-rank CPU pinning for desilike full-shape workers on a Perlmutter CPU node (128 cores, hyperthreads c and c+128),
# used by launch_perlmutter_desilike.sh.  A worker gets 4 cores (8 hardware threads) because it needs about 9 GB.
#   node 0, rank 0 = the driver on cores 0-31;  node 0, rank l = worker on cores 32+4(l-1) .. +3;  other nodes, rank l = cores 4l .. 4l+3
L=$SLURM_LOCALID
if [ "$SLURM_NODEID" = 0 ] && [ "$L" = 0 ]; then C="0-31,128-159"
else
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    if [ "$SLURM_NODEID" = 0 ]; then c=$((32 + 4 * (L - 1))); else c=$((4 * L)); fi
    C="$c-$((c + 3)),$((c + 128))-$((c + 131))"
fi
exec taskset -c $C "$@"
