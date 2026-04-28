import torch
import torchmetrics
from torch.utils.data import DataLoader

from src.datasets.damage_dataset import XView2DamageDataset
from src.training.base_trainer import BaseTrainer
from src.training.losses import get_loss

class DamageClassifierTrainer(BaseTrainer):
    """Specific trainer logic for 5-class damage segmentation."""
    
    def _setup_metrics(self):
        self.f1_metric = torchmetrics.F1Score(task="multiclass", num_classes=5, average="none", ignore_index=0).to(self.device)

    def _build_datasets(self):
        cfg = self.config
        ds_kwargs = dict(
            data_dir=cfg["data_dir"],
            crop_size=cfg.get("crop_size", 512),
            folds_csv=cfg.get("folds_csv"),
            fold=cfg.get("fold", 0),
            max_samples=cfg.get("max_samples"),
        )
        train_ds = XView2DamageDataset(
            phase="train",
            skip_no_damage_only=cfg.get("skip_no_damage_only", False),
            oversample_damage=cfg.get("oversample_damage", False),
            oversample_factor=cfg.get("oversample_factor", 2),
            **ds_kwargs,
        )
        val_ds = XView2DamageDataset(phase="val", **ds_kwargs)
        return train_ds, val_ds
    
    def _compute_loss(self, outputs, masks):
        return self.criterion(outputs, masks)

    def _update_metrics(self, outputs, masks):
        self.f1_metric.update(outputs, masks)

    def _compute_metrics(self):
        f1s = self.f1_metric.compute()

        # F1 scores for classes 1, 2, 3, 4 (ignoring background 0)
        f1_scores = f1s[1:5]
        if len(f1_scores) > 0:
            harmonic = len(f1_scores) / torch.sum(1.0 / (f1_scores + 1e-6))
            return harmonic.item()
        return 0.0
