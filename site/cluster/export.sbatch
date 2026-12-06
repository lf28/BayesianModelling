#!/bin/bash
# One notebook per array task, submitted by `julia site/build_site.jl --hpc` from ~/BM_site on the cluster.
# Task i exports line i of build/sources.tsv into out/<i>/; the state cache (cache/) is shared, each
# notebook writing its own file named by the hash of its content. out/<i>/DONE marks a notebook exported
# with no errored cells; otherwise out/<i>/FAILED holds the end of the log.
#SBATCH --job-name=bm-export
#SBATCH --partition=small-short,large-short,small-long
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%A_%a.log

cd "$SLURM_SUBMIT_DIR"
i=$SLURM_ARRAY_TASK_ID
nb=$(sed -n "${i}p" build/sources.tsv | cut -f1)
out=out/$i
rm -rf "$out"; mkdir -p "$out" cache
export GKSwstype=100 JULIA_NUM_THREADS=4
echo "task $i: $nb on $(hostname) at $(date)"
start=$(date +%s)
julia +1.13.4 --project=.pluto-env build/worker.jl build "$out" cache "$nb"
n=$(cat "$out/${nb%.jl}.errors" 2>/dev/null || echo -1)
echo "errored cells: $n; took $(( $(date +%s) - start )) s"
if [ "$n" = "0" ]; then touch "$out/DONE"; else tail -60 "logs/${SLURM_ARRAY_JOB_ID}_$i.log" > "$out/FAILED"; fi
