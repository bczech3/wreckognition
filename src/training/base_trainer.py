import os
import csv
from src.training.losses import get_loss
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

class BaseTrainer:
    """Base class for shared training operations (optimizer, logging, saving, epoch loop)."""
    
    def __init__(self, model, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else
                                   "mps" if torch.backends.mps.is_available() else "cpu")
        self.use_amp = config.get("amp", False) and self.device.type == "cuda"
        self.best_metric = 0.0
        self.start_epoch = 0

        self.output_dir = config.get("checkpoint_dir", "outputs")
        os.makedirs(self.output_dir, exist_ok=True)

        self.model = model.to(self.device)
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.criterion = self._build_loss()
        self._setup_metrics()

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

        try:
            self.writer = SummaryWriter(log_dir=os.path.join(self.output_dir, "tb"))
        except ImportError:
            self.writer = None

    def _build_dataloaders(self):
        train_ds, val_ds = self._build_datasets()

        cfg = self.config
        bs = cfg.get("batch_size", 8)
        nw = cfg.get("num_workers", 4)

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                  num_workers=nw, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=nw, pin_memory=True)
        return train_loader, val_loader

    def _build_loss(self):
        loss_cfg = self.config.get("loss", {})
        name = loss_cfg.get("name", "ce")
        kwargs = {k: v for k, v in loss_cfg.items() if k != "name"}
        return get_loss(name, **kwargs)

    def _init_log(self):
        if self.start_epoch == 0 and not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss", "val_metric", "lr"])

    def train(self):
        epochs = self.config["epochs"]
        print(f"Training on {self.device} | model={self.config['model']} | epochs={epochs}")

        for epoch in range(self.start_epoch, epochs):
            train_loss, grad_norm = self._train_epoch(epoch, epochs)
            val_loss, val_metric = self._validate_epoch()
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                  f"val_metric={val_metric:.4f} | lr={lr:.2e} | grad_norm={grad_norm:.3f}")

            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                        f"{val_metric:.6f}", f"{lr:.2e}"])

            if self.writer:
                self.writer.add_scalar("loss/train", train_loss, epoch + 1)
                self.writer.add_scalar("loss/val", val_loss, epoch + 1)
                self.writer.add_scalar("metric/val_f1", val_metric, epoch + 1)
                self.writer.add_scalar("lr", lr, epoch + 1)
                self.writer.add_scalar("grad/global_norm", grad_norm, epoch + 1)
                log_extra = getattr(self, "_log_extra_tb", None)
                if log_extra is not None:
                    log_extra(self.writer, epoch + 1)

            self._save_checkpoint(epoch, val_metric, "last.pt")
            if val_metric > self.best_metric:
                self.best_metric = val_metric
                self._save_checkpoint(epoch, val_metric, "best.pt")
                print(f"  New best: {val_metric:.4f}")

        if self.writer:
            self._log_hparams()
            self.writer.close()

        print(f"Training complete. Best metric: {self.best_metric:.4f}")
        return self.best_metric

    def _train_epoch(self, epoch, total_epochs):
        self.model.train()
        total_loss = 0.0
        total_grad_norm = 0.0
        observe = getattr(self, "_observe_train_batch", None)
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")

        for images, masks in pbar:
            images = images.to(self.device).contiguous()
            masks = masks.to(self.device).contiguous()
            if observe is not None:
                observe(masks)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    outputs = self._forward_model(images)
                    loss = self._compute_loss(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float("inf"))
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self._forward_model(images)
                loss = self._compute_loss(outputs, masks)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float("inf"))
                self.optimizer.step()

            total_loss += loss.item()
            total_grad_norm += grad_norm.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        n = max(len(self.train_loader), 1)
        return total_loss / n, total_grad_norm / n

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

    @torch.no_grad()
    def _validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        self.f1_metric.reset()

        for images, masks in self.val_loader:
            images = images.to(self.device).contiguous()
            masks = masks.to(self.device).contiguous()

            outputs = self._forward_model(images)
            loss = self._compute_loss(outputs, masks)
            total_loss += loss.item()

            self._update_metrics(outputs, masks)

        avg_loss = total_loss / max(len(self.val_loader), 1)
        f1 = self._compute_metrics()
        return avg_loss, f1

    def _forward_model(self, images):
        if getattr(self.model, "is_siamese", False):
            return self.model(images[:, :3], images[:, 3:])
        return self.model(images)

    def _log_hparams(self):
        flat = {}
        def _flatten(prefix, obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _flatten(f"{prefix}.{k}" if prefix else k, v)
            elif isinstance(obj, (int, float, str, bool)):
                flat[prefix] = obj
            elif obj is None:
                flat[prefix] = "None"
            else:
                flat[prefix] = str(obj)
        _flatten("", self.config)
        try:
            self.writer.add_hparams(flat, {"hparam/best_val_f1": float(self.best_metric)})
        except Exception as e:
            print(f"  TB add_hparams failed: {e}")

    # --- Abstract methods to be implemented by child classes ---
    def _build_datasets(self):
        raise NotImplementedError

    def _setup_metrics(self):
        raise NotImplementedError

    def _update_metrics(self, outputs, masks):
        raise NotImplementedError

    def _compute_metrics(self):
        raise NotImplementedError

    def _compute_loss(self, outputs, masks):
        raise NotImplementedError
