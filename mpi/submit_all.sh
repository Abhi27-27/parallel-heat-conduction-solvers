#!/bin/bash
# Compile once, then submit one job per grid. All jobs append to results.csv.
set -e
module load compiler/openmpi/4.1.4        # same module as in speedup_job.sh
mpicc -O3 -o jacobi_mpi jacobi_mpi.c -lm

for grid in "41 41" "161 81" "961 161" "961 41"; do
  sbatch speedup_job.sh $grid
done
squeue -u "$USER"
