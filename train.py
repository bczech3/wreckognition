import argparse
import yaml

from src.training.localizer_trainer import LocalizerTrainer
from src.training.damage_classifier_trainer import DamageClassifierTrainer
from src.models.registry import build_model
from src.models.constants import TaskType

def main():
    parser = argparse.ArgumentParser(description="Wreckognition trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model = build_model(config)
    model_task_type = getattr(model, "task_type", None)
    if model_task_type == TaskType.LOCALIZER:
        trainer = LocalizerTrainer(model, config)
    elif model_task_type == TaskType.DAMAGE_CLASSIFIER:
        trainer = DamageClassifierTrainer(model, config)
    else:
        raise ValueError(f"Model {model.__class__.__name__} does not define a valid 'task_type' attribute.")
    
    if args.resume:
        trainer.resume(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
