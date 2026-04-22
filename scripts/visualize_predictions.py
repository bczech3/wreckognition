"""
Generate prediction visualization panels for the report.

Usage:
    python scripts/visualize_predictions.py \
        --stage1-ckpt outputs/localizer_swin/best.pt \
        --stage2-ckpt outputs/damage_swin/best.pt \
        --data-dir /path/to/data \
        --output-dir figures/predictions \
        --num-panels 16
"""

import argparse
import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.evaluation.stacked_eval import load_model
from src.datasets.xview_two_stage import XView2DamageDataset


DAMAGE_COLORS = ListedColormap([
    [0, 0, 0],         # 0: background (black)
    [0, 1, 0],         # 1: no-damage (green)
    [1, 1, 0],         # 2: minor (yellow)
    [1, 0.5, 0],       # 3: major (orange)
    [1, 0, 0],         # 4: destroyed (red)
])

DAMAGE_LABELS = ["bg", "no-dmg", "minor", "major", "destroyed"]


@torch.no_grad()
def generate_panels(stage1_ckpt, stage2_ckpt, data_dir, output_dir, num_panels=16, crop_size=512):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    stage1_model, _ = load_model(stage1_ckpt, device)
    stage2_model, _ = load_model(stage2_ckpt, device)

    dataset = XView2DamageDataset(data_dir=data_dir, phase="val", crop_size=crop_size, skip_empty=False)

    os.makedirs(output_dir, exist_ok=True)

    indices = np.linspace(0, len(dataset) - 1, min(num_panels, len(dataset)), dtype=int)

    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        image = image.unsqueeze(0).to(device)

        pre_img = image[:, :3]
        loc_logits = stage1_model(pre_img)
        loc_pred = (torch.sigmoid(loc_logits.squeeze(1)) > 0.5).long()

        dmg_logits = stage2_model(image)
        dmg_pred = torch.argmax(dmg_logits, dim=1)
        dmg_pred = dmg_pred * (loc_pred > 0).long()

        pre_np = image[0, :3].cpu().numpy().transpose(1, 2, 0)
        post_np = image[0, 3:].cpu().numpy().transpose(1, 2, 0)
        pre_np = (pre_np - pre_np.min()) / (pre_np.max() - pre_np.min() + 1e-6)
        post_np = (post_np - post_np.min()) / (post_np.max() - post_np.min() + 1e-6)

        gt_np = mask.cpu().numpy()
        pred_np = dmg_pred[0].cpu().numpy()

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(pre_np)
        axes[0].set_title("Pre-disaster")
        axes[1].imshow(post_np)
        axes[1].set_title("Post-disaster")
        axes[2].imshow(gt_np, cmap=DAMAGE_COLORS, vmin=0, vmax=4, interpolation="nearest")
        axes[2].set_title("Ground Truth")
        axes[3].imshow(pred_np, cmap=DAMAGE_COLORS, vmin=0, vmax=4, interpolation="nearest")
        axes[3].set_title("Prediction")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"panel_{i:03d}.png"), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved {len(indices)} panels to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-ckpt", required=True)
    parser.add_argument("--stage2-ckpt", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="figures/predictions")
    parser.add_argument("--num-panels", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=512)
    args = parser.parse_args()

    generate_panels(
        args.stage1_ckpt, args.stage2_ckpt, args.data_dir,
        args.output_dir, args.num_panels, args.crop_size,
    )


if __name__ == "__main__":
    main()
