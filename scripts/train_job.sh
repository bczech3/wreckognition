#!/bin/bash
#SBATCH --job-name=wreckognition
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --account=your_account
#SBATCH --partition=gpu

# Usage:
#   sbatch scripts/train_job.sh configs/localizer_swin.yaml
#   sbatch scripts/train_job.sh configs/localizer_swin.yaml /path/to/last.pt   # resume

CONFIG=${1:?Usage: sbatch train_job.sh <config.yaml> [resume_ckpt]}
RESUME=${2:-}

module load anaconda3
module load cuda/12.1

source activate ~/scratch/envs/wreckognition

cd $SLURM_SUBMIT_DIR

RESUME_FLAG=""
if [ -n "$RESUME" ]; then
    RESUME_FLAG="--resume $RESUME"
fi

echo "Job ID: $SLURM_JOB_ID"
echo "Config: $CONFIG"
echo "Resume: $RESUME"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Start: $(date)"

python train.py --config "$CONFIG" $RESUME_FLAG

echo "End: $(date)"
