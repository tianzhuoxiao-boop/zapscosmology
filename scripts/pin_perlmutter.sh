#!/bin/bash
# Per-rank CPU pinning on a Perlmutter CPU node (128 cores, hyperthreads c and c+128), used by launch_perlmutter.sh.
#   node 0, rank 0  = the driver (sampler dynamics, surrogate fits): cores 0-31
#   node 0, rank l  = worker on cores 32+2(l-1), +1        other nodes, rank l = worker on cores 2l, 2l+1
# Workers run JAX single-threaded (the JAX likelihood gradients can stall with unlimited XLA threads); the driver keeps
# multithreaded XLA for its fits.
L=$SLURM_LOCALID
if [ "$SLURM_NODEID" = 0 ] && [ "$L" = 0 ]; then
    C="0-31,128-159"
else
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    if [ "$SLURM_NODEID" = 0 ]; then c=$((32 + 2 * (L - 1))); else c=$((2 * L)); fi
    C="$c,$((c + 1)),$((c + 128)),$((c + 129))"
fi
exec taskset -c $C "$@"
