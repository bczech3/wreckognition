import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
import albumentations as A
from tqdm import tqdm

from src.datasets.load_data import XView2LocalizationDataset, XView2DamageDataset
from src.models.localizer import LocalizerSwin, LocalizerUNet
from src.models.damage_classifier import DamageSwin, DamageUNet
from src.training.losses import get_loss
from src.utils.metrics import localization_f1, damage_f1_per_class, xview2_score


MODEL_REGISTRY = {
    "localizer_swin": LocalizerSwin,
    "localizer_unet": LocalizerUNet,
    "damage_swin": DamageSwin,
    "damage_unet": DamageUNet,
}


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else 
                                   "mps" if torch.backends.mps.is_available() else "cpu")
        self.use_amp = getattr(self.config, "amp", False) and self.device.type == "cuda"
        self.best_metric = 0.0 
        self.start_epoch = 0
        
        # Default output directory if none provided
        # self.output_dir = config.get("checkpoint_dir", "outputs")
        self.output_dir = getattr(config, "checkpoint_dir", "outputs")
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.stage = config.stage
        self.model = self._build_model().to(self.device)


        self.log_path = os.path.join(self.output_dir, "training_log.csv")
        self.scaler = GradScaler() if self.use_amp else None

        # Initialize Data Loaders
        self.train_loader, self.val_loader = self._build_dataloaders()

        self.criterion = self._build_loss().to(self.device)
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(), 
            lr=float(getattr(self.config.optimizer, "lr", 0.00006)),
            weight_decay=float(getattr(self.config.optimizer, "weight_decay", 0.01))
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.epochs,
            eta_min=float(getattr(config.optimizer, "min_lr", 1e-7)),
        )
        

    def _build_model(self):
        model_name = self.config.model
        pretrained = getattr(self.config, "pretrained", True)
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown mode: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
        kwargs = {"pretrained": pretrained}
        if "swin" in model_name:
            kwargs["img_size"] = getattr(self.config, "crop_size", 512)
        return MODEL_REGISTRY[model_name](**kwargs)

    def _build_dataloaders(self):
        cfg = self.config
        ds_kwargs = dict(
            data_dir = cfg.data_dir,
            crop_size = getattr(cfg, "crop_size", 512),
            folds_csv = getattr(cfg, "folds_csv", "folds.csv"), 
            fold = getattr(cfg, "fold", 0),
            max_samples = getattr(cfg, "max_samples", None),
        )
        
        #localization
        if self.stage == 1:
            train_ds = XView2LocalizationDataset(phase="train", **ds_kwargs)
            val_ds = XView2LocalizationDataset(phase="val", **ds_kwargs)
        else:
            train_ds = XView2DamageDataset(phase="train", **ds_kwargs)
            val_ds = XView2DamageDataset(phase="val", **ds_kwargs)

        batch_size = getattr(cfg, "batch_size", 8) 
        num_workers = getattr(cfg, "num_workers", 4)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=True)
        
        return train_loader, val_loader
    
    def _build_loss(self):
        loss_cfg = getattr(self.config, "loss", {})
        name = getattr(loss_cfg, "name", "bce" if self.stage == 1 else "ce")
        kwargs = {k: v for k, v in loss_cfg.items() if k != 'name'}
        return get_loss(name, **kwargs)

    def _init_log(self):
        if self.start_epoch == 0 and not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss", "val_metric", "lr"])

    def train(self):
        epochs = self.config.epochs
        print(f"Training on {self.device} | stage={self.stage} | model={self.config.model} | epoch={epochs}")
        print('New changes included')
        
        suffix = "localizer" if self.stage == 1 else "damage_classifier"
        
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
            
            self._save_checkpoint(epoch, f"last_{suffix}.pth")
            if val_metric > self.best_metric:
                self.best_metric = val_metric
                self._save_checkpoint(epoch, f"best_{suffix}.pth")
                print(f"  New best: {val_metric:.4f}")
                
        print(f"Training complete. Best metric: {self.best_metric:.4f}")
        
    def _train_epoch(self, epoch, total_epochs):
        initial_weights = [p.clone() for p in self.model.parameters()]
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")

        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self._compute_loss(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self._compute_loss(outputs, masks)
                loss.backward()
                self.optimizer.step()

            final_weights = [p.clone() for p in self.model.parameters()]
            weight_diff = sum((initial - final).abs().sum().item() for initial, final in zip(initial_weights, final_weights))
            print(f"Total weight change: {weight_diff}")
            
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
            
            outputs = self.model(images)
            loss = self._compute_loss(outputs, masks)
            total_loss += loss.item()

            if self.stage == 1:
                preds = (outputs.squeeze(1).sigmoid() > 0.5).float()
                
                print(f"Max prediction value: {outputs.sigmoid().max().item()}")
                print(f"Number of pixels > 0.5: {(outputs.sigmoid() > 0.5).sum().item()}")
                
                m = localization_f1(preds, masks.squeeze(1))
                all_tp += m["tp"]
                all_fp += m["fp"]
                all_fn += m["fn"]
            else:
                building_mask = masks > 0
                preds = outputs.argmax(dim=1)
                cls_metrics = damage_f1_per_class(outputs, masks, building_mask) #outputs, masks, building_mask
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
                vals_t = torch.tensor(list(per_class.values()))
                harmonic = len(vals_t) / torch.sum(1.0 / (vals_t + 1e-6))
                return avg_loss, harmonic.item()
            return avg_loss, 0.0
        
    def _compute_loss(self, outputs, masks): #outputs: [B, 1, H, W], masks: [B, 1, H, W]
        print(f'compute_loss outputs.shape: {outputs.shape}')
        print(f'compute_loss masks.shape: {masks.shape}')
        if self.stage == 1:      
            return self.criterion(outputs, masks.float()) #[B, 1, H, W] for both
        else:
            return self.criterion(outputs, masks) #outputs: [B, C, H, W], masks: [B, H, W]
        
    def _save_checkpoint(self, epoch, filename):
        # Save Checkpoint every epoch
        checkpoint_path = os.path.join(self.output_dir, filename)
        
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': self.best_metric,
            'rng_state': torch.random.get_rng_state(),
            'config': self.config,
        }
        
        if self.scaler is not None:
            state["scaler_state_dict"] = self.scaler.state_dict()
    
        torch.save(state, checkpoint_path)
        
    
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