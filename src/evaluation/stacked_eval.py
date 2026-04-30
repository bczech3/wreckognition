import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchmetrics

from src.datasets.damage_dataset import XView2DamageDataset
from src.models.registry import load_model_from_checkpoint
from src.utils.metrics import xview2_score


@torch.no_grad()
def stacked_evaluate(stage1_ckpt, stage2_ckpt, data_dir, output_dir,
                     crop_size=512, batch_size=4, num_workers=4, num_panels=16):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    stage1_model, _ = load_model_from_checkpoint(stage1_ckpt, device)
    stage2_model, stage2_config = load_model_from_checkpoint(stage2_ckpt, device)
    
    teacher_forcing = stage2_config.get("teacher_forcing", False)

    dataset = XView2DamageDataset(
        data_dir=data_dir, phase="val", crop_size=crop_size,
        skip_empty=False, teacher_forcing=teacher_forcing
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    loc_f1_metric = torchmetrics.F1Score(task="binary").to(device)
    dmg_f1_metric = torchmetrics.F1Score(task="multiclass", num_classes=5, average="none", ignore_index=0).to(device)
    conf_mat_metric = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=5).to(device)

    os.makedirs(output_dir, exist_ok=True)

    for images, masks in tqdm(loader, desc="Stacked eval"):
        images = images.to(device)
        masks = masks.to(device)

        pre_images = images[:, :3]
        loc_logits = stage1_model(pre_images)
        loc_probs = torch.sigmoid(loc_logits.squeeze(1))
        loc_pred = (loc_probs > 0.5).long()
        
        loc_f1_metric.update(loc_probs, (masks > 0).long())

        # If the damage classifier was trained with teacher forcing, it expects 7 channels.
        # We replace the 7th channel (which contains the GT building mask from the dataset)
        # with our predicted building mask from the localizer.
        if teacher_forcing:
            images[:, 6] = loc_pred.float()

        dmg_logits = stage2_model(images)
        dmg_pred = torch.argmax(dmg_logits, dim=1)
        dmg_pred = dmg_pred * (loc_pred > 0).long()

        dmg_f1_metric.update(dmg_pred, masks)
        conf_mat_metric.update(dmg_pred, masks)

    loc_f1 = loc_f1_metric.compute().item()
    dmg_f1s = dmg_f1_metric.compute()
    confusion = conf_mat_metric.compute().cpu().numpy()

    class_names = ["no-damage", "minor", "major", "destroyed"]
    damage_f1s = {}
    for cls in range(4):
        damage_f1s[class_names[cls]] = dmg_f1s[cls + 1].item()

    score = xview2_score(loc_f1, damage_f1s)

    print(f"\n{'='*50}")
    print(f"Localization F1: {loc_f1:.4f}")
    for name, f1 in damage_f1s.items():
        print(f"  {name} F1: {f1:.4f}")
    print(f"xView2 Score: {score:.4f}")
    print(f"{'='*50}")

    results_path = os.path.join(output_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write(f"Localization F1: {loc_f1:.4f}\n")
        for name, f1v in damage_f1s.items():
            f.write(f"{name} F1: {f1v:.4f}\n")
        f.write(f"xView2 Score: {score:.4f}\n")
        f.write(f"\nConfusion Matrix:\n{confusion}\n")

    np.save(os.path.join(output_dir, "confusion_matrix.npy"), confusion)
    print(f"Results saved to {output_dir}")

    return {"loc_f1": loc_f1, "damage_f1s": damage_f1s, "xview2_score": score, "confusion": confusion}
