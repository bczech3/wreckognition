#!/bin/bash
#SBATCH --job-name=swin_unet
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=dsmith728@gatech.edu

# Load basic environment modules
module load anaconda3

# set the root of your project
export PROJ_PATH="/storage/ice1/7/8/dsmith728/wreckognition"

# set PYTHONPATH to the project root
export PYTHONPATH=$PROJ_PATH

# Create necessary directories
mkdir -p $PROJ_PATH/logs
mkdir -p $PROJ_PATH/outputs/swin_unet


echo "Starting Swin-Unet Training at $(date)"

#run training
$PROJ_PATH/wreckognition_env/bin/python -u $PROJ_PATH/train.py \
    --config_file $PROJ_PATH/configs/config.yaml

echo "Job Finished at $(date)"