#!/bin/bash
#SBATCH --job-name=jacobi_su
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --exclusive              # whole node, so no other job disturbs the timings
#SBATCH --time=03:00:00
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err
#
# Runs the Jacobi solver for ONE grid on 1, 2, 4, 8, 16, 32 processes,
# REPS times each, and appends the timings to results.csv.
#
# Usage (from the folder containing jacobi_mpi):
#     sbatch speedup_job.sh 961 161
# or all four grids at once:  ./submit_all.sh

NX=${1:?usage: sbatch speedup_job.sh NX NY}
NY=${2:?usage: sbatch speedup_job.sh NX NY}
NPROCS=${NPROCS:-"1 2 4 8 16 32"}
REPS=${REPS:-3}
MPIRUN_OPTS=${MPIRUN_OPTS:-"--bind-to core"}   # pin each rank to its own core

# same MPI module as used to compile
module load compiler/openmpi/4.1.4

cd "$SLURM_SUBMIT_DIR"
lscpu | head -20
module list 2>&1

[ -f results.csv ] || echo "nx,ny,np,rep,iters,time_s,t_per_iter_s,centre,jobid" > results.csv

for rep in $(seq 1 $REPS); do
  for np in $NPROCS; do
    line=$(mpirun -np "$np" $MPIRUN_OPTS ./jacobi_mpi "$NX" "$NY" | grep '^RESULT')
    if [ -z "$line" ]; then echo "WARNING: run failed for np=$np (see job .err file)" >&2; continue; fi
    echo "$line"
    # RESULT nx=.. ny=.. np=.. iters=.. time=.. t_per_iter=.. err=.. centre=..
    csv=$(echo "$line" | awk '{for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]}
           printf "%s,%s,%s,REP,%s,%s,%s,%s", v["nx"],v["ny"],v["np"],v["iters"],v["time"],v["t_per_iter"],v["centre"]}')
    echo "${csv/REP/$rep},$SLURM_JOB_ID" >> results.csv
  done
done
