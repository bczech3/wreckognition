import torch
import torch.nn as nn
import argparse
import yaml

from src.utils.config import Config
from src.training.SwinTrainer import SwinTrainer

# example usage:
# python train.py --config_file configs/config.yaml
if __name__ == "__main__":
    # Configuration
    parser = argparse.ArgumentParser(description="trainer")
    parser.add_argument('--config_file', type=str, default='configs/config.yaml', help="path to YAML config")
    args = parser.parse_args()

    # Load YAML configs
    with open(args.config_file, 'r') as file:
        config_dict = yaml.safe_load(file)
        config = Config(config_dict=config_dict)
    
    if config.model.lower() == 'swin_unet':
        netTrainer = SwinTrainer(config=config)
        
    netTrainer.train()