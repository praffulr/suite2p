#!/bin/bash
# Combine the per-variant results of phase1.sbatch into results/phase1/metrics.csv.
# Submitted with --dependency=afterok:<array job id>, so it starts only when every array task has succeeded.
#SBATCH --job-name=exp5_phase1_sum
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=00:15:00
#SBATCH --output=/work/classic/fr_mr926-mr926_workdir/pvsst/logs/phase1_summary_%j.log

WS=/work/classic/fr_mr926-mr926_workdir
cd "$WS/pvsst/2p_classifier" || exit 1
"$WS/envs/pvsst/bin/python" exp5_session_embedding/run_phase1.py --summarize
