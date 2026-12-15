#!/bin/bash
# Experiment 5, phase 1 on NEMO 2: one array task per variant, 1 NVIDIA GPU each (first free of L40S, RTX PRO 6000, H200), seeds 0 1 2, 5 leave-one-mouse-out folds.
# Submit from anywhere:  sbatch /work/classic/fr_mr926-mr926_workdir/pvsst/2p_classifier/exp5_session_embedding/phase1.sbatch
#SBATCH --job-name=exp5_phase1
#SBATCH --partition=l40s,rtx,h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=/work/classic/fr_mr926-mr926_workdir/pvsst/logs/phase1_%A_%a.log

VARIANTS=(session_attn_d64 session_attn_d64_noneu session_attn_d32 session_attn_d128
          session_tcn_d64 session_meanpool_d64 window_avg window_avg_noneu)
WS=/work/classic/fr_mr926-mr926_workdir
cd "$WS/pvsst/2p_classifier" || exit 1
export PYTHONUNBUFFERED=1
echo "host $(hostname)  task $SLURM_ARRAY_TASK_ID  variant ${VARIANTS[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$WS/envs/pvsst/bin/python" exp5_session_embedding/run_phase1.py \
    --variants "${VARIANTS[$SLURM_ARRAY_TASK_ID]}" --seeds 0 1 2
