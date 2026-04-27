import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.datasets.xview_two_stage import XView2LocalizationDataset, XView2DamageDataset
from src.models.localizer import LocalizerSwin
from src.models.localizer_vdurnov import VdurnovLocalizer
from src.models.damage_classifier import DamageSwin, DamageUNet
from src.models.swin_unet import SwinUnet
from src.models.damage_swin_siamese import DamageSwinSiamese
from src.training.losses import get_loss
from src.utils.metrics import localization_f1, damage_f1_per_class, xview2_score


MODEL_REGISTRY = {
    "localizer_swin": LocalizerSwin,
    "localizer_vdurnov": VdurnovLocalizer,
    "damage_swin": DamageSwin,
    "damage_unet": DamageUNet,
    "swin_unet_onestage": SwinUnet,
    "damage_swin_siamese": DamageSwinSiamese,
}


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else
                                   "mps" if torch.backends.mps.is_available() else "cpu")
        self.use_amp = config.get("amp", False) and self.device.type == "cuda"
        self.best_metric = 0.0
        self.start_epoch = 0

        self.output_dir = config.get("checkpoint_dir", "outputs")
        os.makedirs(self.output_dir, exist_ok=True)

        self.stage = config["stage"]
        self.model = self._build_model().to(self.device)
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.criterion = self._build_loss()

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(config["optimizer"]["lr"]),
            weight_decay=float(config["optimizer"].get("weight_decay", 0.01)),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config["epochs"],
            eta_min=float(config["optimizer"].get("min_lr", 1e-7)),
        )
        self.scaler = GradScaler() if self.use_amp else None

        self.log_path = os.path.join(self.output_dir, "training_log.csv")
        self._init_log()

    def _build_model(self):
        model_name = self.config["model"]
        pretrained = self.config.get("pretrained", True)
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
        kwargs = {"pretrained": pretrained}
        if "swin" in model_name:
            kwargs["img_size"] = self.config.get("crop_size", 512)
        elif model_name == "localizer_vdurnov":
            pass  # VdurnovLocalizer only takes pretrained
        return MODEL_REGISTRY[model_name](**kwargs)

    def _build_dataloaders(self):
        cfg = self.config
        ds_kwargs = dict(
            data_dir=cfg["data_dir"],
            crop_size=cfg.get("crop_size", 512),
            folds_csv=cfg.get("folds_csv"),
            fold=cfg.get("fold", 0),
            max_samples=cfg.get("max_samples"),
        )

        if self.stage == 1:
            train_ds = XView2LocalizationDataset(phase="train", **ds_kwargs)
            val_ds = XView2LocalizationDataset(phase="val", **ds_kwargs)
        else:
            train_ds = XView2DamageDataset(
                phase="train",
                skip_no_damage_only=cfg.get("skip_no_damage_only", True),
                **ds_kwargs,
            )
            val_ds = XView2DamageDataset(phase="val", **ds_kwargs)

        bs = cfg.get("batch_size", 8)
        nw = cfg.get("num_workers", 4)

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                  num_workers=nw, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=nw, pin_memory=True)
        return train_loader, val_loader

    def _build_loss(self):
        loss_cfg = self.config.get("loss", {})
        name = loss_cfg.get("name", "bce" if self.stage == 1 else "ce")
        kwargs = {k: v for k, v in loss_cfg.items() if k != "name"}
        return get_loss(name, **kwargs)

    def _init_log(self):
        if self.start_epoch == 0 and not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss", "val_metric", "lr"])

    def train(self):
        epochs = self.config["epochs"]
        print(f"Training on {self.device} | stage={self.stage} | model={self.config['model']} | epochs={epochs}")

        for epoch in range(self.start_epoch, epochs):
            train_loss = self._train_epoch(epoch, epochs)
            val_loss, val_metric = self._validate_epoch()
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                  f"val_metric={val_metric:.4f} | lr={lr:.2e}")

            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                        f"{val_metric:.6f}", f"{lr:.2e}"])

            self._save_checkpoint(epoch, val_metric, "last.pt")
            if val_metric > self.best_metric:
                self.best_metric = val_metric
                self._save_checkpoint(epoch, val_metric, "best.pt")
                print(f"  New best: {val_metric:.4f}")

        print(f"Training complete. Best metric: {self.best_metric:.4f}")
        return self.best_metric

    def _forward_model(self, images):
        # Siamese models take pre and post separately; non-Siamese take the 6ch concat.
        if getattr(self.model, "is_siamese", False):
            return self.model(images[:, :3], images[:, 3:])
        return self.model(images)

    def _train_epoch(self, epoch, total_epochs):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")

        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    outputs = self._forward_model(images)
                    loss = self._compute_loss(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self._forward_model(images)
                loss = self._compute_loss(outputs, masks)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        all_tp, all_fp, all_fn = 0.0, 0.0, 0.0
        damage_accum = {}

        for images, masks in self.val_loader:
            images = images.to(self.device)
            masks = masks.to(self.device)

            outputs = self._forward_model(images)
            loss = self._compute_loss(outputs, masks)
            total_loss += loss.item()

            if self.stage == 1:
                m = localization_f1(outputs.squeeze(1), masks)
                all_tp += m["tp"]
                all_fp += m["fp"]
                all_fn += m["fn"]
            else:
                building_mask = masks > 0
                cls_metrics = damage_f1_per_class(outputs, masks, building_mask)
                for name, vals in cls_metrics.items():
                    if name not in damage_accum:
                        damage_accum[name] = {"tp": 0, "fp": 0, "fn": 0}
                    for k in ("tp", "fp", "fn"):
                        damage_accum[name][k] += vals[k]

        avg_loss = total_loss / max(len(self.val_loader), 1)

        if self.stage == 1:
            f1 = (2 * all_tp) / (2 * all_tp + all_fp + all_fn + 1e-6)
            return avg_loss, f1
        else:
            per_class = {}
            for name, vals in damage_accum.items():
                f1 = (2 * vals["tp"]) / (2 * vals["tp"] + vals["fp"] + vals["fn"] + 1e-6)
                per_class[name] = f1
            if per_class:
                import torch as _t
                vals_t = _t.tensor(list(per_class.values()))
                harmonic = len(vals_t) / _t.sum(1.0 / (vals_t + 1e-6))
                return avg_loss, harmonic.item()
            return avg_loss, 0.0

    def _compute_loss(self, outputs, masks):
        if self.stage == 1:
            return self.criterion(outputs.squeeze(1), masks.float())
        else:
            return self.criterion(outputs, masks)

    def _save_checkpoint(self, epoch, metric, filename):
        path = os.path.join(self.output_dir, filename)
        state = {
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "rng_state": torch.random.get_rng_state(),
            "config": self.config,
        }
        if self.scaler is not None:
            state["scaler_state_dict"] = self.scaler.state_dict()
        torch.save(state, path)

    def resume(self, checkpoint_path):
        print(f"Resuming from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt["epoch"]
        self.best_metric = ckpt.get("best_metric", 0.0)
        if self.scaler is not None and "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "rng_state" in ckpt:
            torch.random.set_rng_state(ckpt["rng_state"])
        print(f"Resumed at epoch {self.start_epoch}, best_metric={self.best_metric:.4f}")
