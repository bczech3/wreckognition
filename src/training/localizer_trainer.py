import torch
import torchmetrics

from src.datasets.localization_dataset import XView2LocalizationDataset
from src.training.base_trainer import BaseTrainer
from src.training.losses import get_loss

class LocalizerTrainer(BaseTrainer):
    """Specific trainer logic for binary building localization."""
    
    def _setup_metrics(self):
        self.f1_metric = torchmetrics.F1Score(task="binary").to(self.device)

    def _build_datasets(self):
        cfg = self.config
        ds_kwargs = dict(
            data_dir=cfg["data_dir"],
            crop_size=cfg.get("crop_size", 512),
            folds_csv=cfg.get("folds_csv"),
            fold=cfg.get("fold", 0),
            max_samples=cfg.get("max_samples"),
        )
        train_ds = XView2LocalizationDataset(phase="train", **ds_kwargs)
        val_ds = XView2LocalizationDataset(phase="val", **ds_kwargs)
        return train_ds, val_ds

    def _compute_loss(self, outputs, masks):
        return self.criterion(outputs.squeeze(1), masks.float())

    def _update_metrics(self, outputs, masks):
        probs = torch.sigmoid(outputs.squeeze(1))
        self.f1_metric.update(probs, masks)

    def _compute_metrics(self):
        return self.f1_metric.compute().item()
