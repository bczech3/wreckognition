import argparse
import os
import yaml
from pathlib import Path

from src.training.localizer_trainer import LocalizerTrainer
from src.training.damage_classifier_trainer import DamageClassifierTrainer
from src.models.registry import build_model
from src.models.constants import TaskType

def _load_local_env():
    env_path = Path(__file__).parent / "local.env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    parser = argparse.ArgumentParser(description="Wreckognition trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    _load_local_env()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    data_dir_env = os.environ.get("DATA_DIR")
    if data_dir_env:
        dirs = [d.strip() for d in data_dir_env.split(":") if d.strip()]
        config["data_dir"] = dirs if len(dirs) > 1 else dirs[0]

    trainer = Trainer(config)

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
