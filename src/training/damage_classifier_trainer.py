import torch
import torchmetrics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets.damage_dataset import XView2DamageDataset
from src.training.base_trainer import BaseTrainer

DAMAGE_CLASS_NAMES = ["background", "no_damage", "minor", "major", "destroyed"]
# black, green, yellow, orange, red
DAMAGE_CLASS_COLORS = torch.tensor([
    [0,   0,   0],
    [0,   200, 0],
    [255, 230, 0],
    [255, 140, 0],
    [220, 0,   0],
], dtype=torch.float32) / 255.0
# This subtracts the channel means and divides by the channel stds
# centers/scales pixel values to roughly N(0, 1)
NORM_MEAN = torch.tensor([0.3508, 0.3502, 0.2675]).view(3, 1, 1)
NORM_STD = torch.tensor([0.1167, 0.1057, 0.0959]).view(3, 1, 1)
NUM_VIZ_SAMPLES = 4
VIZ_EVERY = 5


class DamageClassifierTrainer(BaseTrainer):
    """Specific trainer logic for 5-class damage segmentation."""

    def _setup_metrics(self):
        self.f1_metric = torchmetrics.F1Score(
            task="multiclass", num_classes=5, average="none", ignore_index=0
        ).to(self.device)
        self.confmat = torchmetrics.ConfusionMatrix(
            task="multiclass", num_classes=5, normalize="true"
        ).to(self.device)
        self._train_pixel_counts = torch.zeros(5, dtype=torch.long)
        n_val = len(self.val_loader.dataset)
        step = max(1, n_val // NUM_VIZ_SAMPLES)
        self._viz_indices = list(range(0, n_val, step))[:NUM_VIZ_SAMPLES]

    def _build_datasets(self):
        cfg = self.config
        ds_kwargs = dict(
            data_dir=cfg["data_dir"],
            crop_size=cfg.get("crop_size", 512),
            folds_csv=cfg.get("folds_csv"),
            fold=cfg.get("fold", 0),
            max_samples=cfg.get("max_samples"),
            teacher_forcing=cfg.get("teacher_forcing", False),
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
        self.confmat.update(outputs.argmax(dim=1), masks)

    def _compute_metrics(self):
        f1s = self.f1_metric.compute()
        self._last_per_class_f1 = f1s.detach().cpu()
        self._last_confmat = self.confmat.compute().detach().cpu()
        self.confmat.reset()

        f1_scores = f1s[1:5]
        if len(f1_scores) > 0:
            harmonic = len(f1_scores) / torch.sum(1.0 / (f1_scores + 1e-6))
            return harmonic.item()
        return 0.0

    def _observe_train_batch(self, masks):
        counts = torch.bincount(masks.flatten(), minlength=5)
        self._train_pixel_counts += counts.detach().cpu()

    def _log_extra_tb(self, writer, epoch):
        f1s = getattr(self, "_last_per_class_f1", None)
        if f1s is not None:
            for i, name in enumerate(DAMAGE_CLASS_NAMES):
                if i < len(f1s):
                    writer.add_scalar(f"metric/val_f1_{name}", f1s[i].item(), epoch)

        cm = getattr(self, "_last_confmat", None)
        if cm is not None:
            fig = self._render_confmat_figure(cm)
            writer.add_figure("val/confusion_matrix", fig, epoch)
            plt.close(fig)

        total = self._train_pixel_counts.sum().item()
        if total > 0:
            for i, name in enumerate(DAMAGE_CLASS_NAMES):
                writer.add_scalar(
                    f"train/class_frac_{name}",
                    self._train_pixel_counts[i].item() / total,
                    epoch,
                )
        self._train_pixel_counts.zero_()

        if epoch % VIZ_EVERY == 0 and getattr(self.model, "is_siamese", False):
            self._log_visualizations(writer, epoch)

    @staticmethod
    def _render_confmat_figure(cm):
        cm_np = cm.numpy()
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(cm_np, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels(DAMAGE_CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticklabels(DAMAGE_CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
        for i in range(5):
            for j in range(5):
                ax.text(
                    j, i, f"{cm_np[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_np[i, j] > 0.5 else "black", fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        return fig

    @torch.no_grad()
    def _log_visualizations(self, writer, epoch):
        ds = self.val_loader.dataset
        was_training = self.model.training
        self.model.eval()
        cmap = plt.get_cmap("magma")

        pred_rows, diff_rows = [], []
        cos_sims, l2_dists = [], []

        for idx in self._viz_indices:
            image, mask = ds[idx]
            pre = image[:3].unsqueeze(0).to(self.device)
            post = image[3:].unsqueeze(0).to(self.device)
            H, W = image.shape[1], image.shape[2]

            f_pre_stages = self.model.encoder(pre)
            f_post_stages = self.model.encoder(post)

            logits = self.model(pre, post)
            pred = logits.argmax(dim=1).squeeze(0).cpu()

            f_pre_d, f_post_d = f_pre_stages[-1], f_post_stages[-1]
            cos = torch.nn.functional.cosine_similarity(
                f_pre_d.flatten(2), f_post_d.flatten(2), dim=1
            ).mean()
            l2 = (f_pre_d - f_post_d).pow(2).sum(dim=1).sqrt().mean()
            cos_sims.append(cos.item())
            l2_dists.append(l2.item())

            pre_vis = self._denorm(image[:3])
            post_vis = self._denorm(image[3:])
            gt_vis = self._colorize_mask(mask)
            pred_vis = self._colorize_mask(pred)
            pred_rows.append(torch.cat([pre_vis, post_vis, gt_vis, pred_vis], dim=2))

            diff_tiles = [pre_vis]
            for stage in range(4):
                f_p = f_pre_stages[stage].squeeze(0)
                f_q = f_post_stages[stage].squeeze(0)
                diff = (f_p - f_q).abs().mean(dim=0)
                diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-6)
                diff_up = torch.nn.functional.interpolate(
                    diff_norm.unsqueeze(0).unsqueeze(0),
                    size=(H, W), mode="bilinear", align_corners=False,
                ).squeeze().cpu().numpy()
                heat_rgb = torch.from_numpy(cmap(diff_up)[..., :3]).permute(2, 0, 1).float()
                overlay = (0.5 * post_vis + 0.5 * heat_rgb).clamp(0, 1)
                diff_tiles.append(overlay)
            diff_tiles.append(post_vis)
            diff_rows.append(torch.cat(diff_tiles, dim=2))

        if pred_rows:
            writer.add_image("val/predictions", torch.cat(pred_rows, dim=1), epoch)
        if diff_rows:
            writer.add_image("val/feature_diff", torch.cat(diff_rows, dim=1), epoch)
        if cos_sims:
            writer.add_scalar("siamese/feature_cos_sim", float(np.mean(cos_sims)), epoch)
            writer.add_scalar("siamese/feature_l2_dist", float(np.mean(l2_dists)), epoch)

        if was_training:
            self.model.train()

    @staticmethod
    def _denorm(img):
        return (img * NORM_STD + NORM_MEAN).clamp(0, 1)

    @staticmethod
    def _colorize_mask(mask):
        mask = mask.clamp(0, 4).long()
        rgb = DAMAGE_CLASS_COLORS[mask]
        return rgb.permute(2, 0, 1)
