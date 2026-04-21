import torch
import torch.nn as nn
import argparse
import yaml

from src.utils.config import Config
from src.training.trainer import Trainer

# example usage:
# python train.py --config_file configs/config.yaml
if __name__ == "__main__":
    # Configuration
    parser = argparse.ArgumentParser(description="Wreckognition trainer")
    parser.add_argument('--config_file', type=str, default='configs/config.yaml', help="path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Load YAML configs
    with open(args.config_file, 'r') as file:
        # config = yaml.safe_load(file)
        config_dict = yaml.safe_load(file)
        config = Config(config_dict=config_dict)
    
    trainer = Trainer(config)
    
    if args.resume:
        trainer.resume()
    
    trainer.train()
    
# Example usage
# sbatch train.sh configs/localizer_swin.yaml
# sbatch train.sh configs/localizer_unet.yaml
# sbatch train.sh configs/damage_swin.yaml
# sbatch train.sh configs/damage_unet.yaml
