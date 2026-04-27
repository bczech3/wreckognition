import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.xview_two_stage import XView2DamageDataset, get_transforms
from src.models.localizer import LocalizerSwin
from src.models.localizer_vdurnov import VdurnovLocalizer
from src.models.damage_classifier import DamageSwin, DamageUNet
from src.models.swin_unet import SwinUnet
from src.models.damage_swin_siamese import DamageSwinSiamese
from src.utils.metrics import xview2_score


MODEL_REGISTRY = {
    "localizer_swin": LocalizerSwin,
    "localizer_vdurnov": VdurnovLocalizer,
    "damage_swin": DamageSwin,
    "damage_unet": DamageUNet,
    "swin_unet_onestage": SwinUnet,
    "damage_swin_siamese": DamageSwinSiamese,
}


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model_name = config["model"]
    model = MODEL_REGISTRY[model_name](pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def stacked_evaluate(stage1_ckpt, stage2_ckpt, data_dir, output_dir,
                     crop_size=512, batch_size=4, num_workers=4, num_panels=16):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    stage1_model, _ = load_model(stage1_ckpt, device)
    stage2_model, _ = load_model(stage2_ckpt, device)

    dataset = XView2DamageDataset(
        data_dir=data_dir, phase="val", crop_size=crop_size,
        skip_empty=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    loc_tp, loc_fp, loc_fn = 0.0, 0.0, 0.0
    dmg_tp = [0.0] * 4
    dmg_fp = [0.0] * 4
    dmg_fn = [0.0] * 4
    confusion = np.zeros((5, 5), dtype=np.int64)

    os.makedirs(output_dir, exist_ok=True)

    for images, masks in tqdm(loader, desc="Stacked eval"):
        images = images.to(device)
        masks = masks.to(device)

        pre_images = images[:, :3]
        loc_logits = stage1_model(pre_images)
        loc_pred = (torch.sigmoid(loc_logits.squeeze(1)) > 0.5).long()

        if getattr(stage2_model, "is_siamese", False):
            dmg_logits = stage2_model(images[:, :3], images[:, 3:])
        else:
            dmg_logits = stage2_model(images)
        dmg_pred = torch.argmax(dmg_logits, dim=1)
        dmg_pred = dmg_pred * (loc_pred > 0).long()

        gt_buildings = (masks > 0).long()
        tp = ((loc_pred == 1) & (gt_buildings == 1)).sum().item()
        fp = ((loc_pred == 1) & (gt_buildings == 0)).sum().item()
        fn = ((loc_pred == 0) & (gt_buildings == 1)).sum().item()
        loc_tp += tp
        loc_fp += fp
        loc_fn += fn

        building_mask = gt_buildings.bool()
        for cls in range(1, 5):
            cls_pred = (dmg_pred == cls) & building_mask
            cls_gt = (masks == cls) & building_mask
            dmg_tp[cls - 1] += (cls_pred & cls_gt).sum().item()
            dmg_fp[cls - 1] += (cls_pred & ~cls_gt).sum().item()
            dmg_fn[cls - 1] += (~cls_pred & cls_gt).sum().item()

        for i in range(5):
            for j in range(5):
                confusion[i, j] += ((masks == i) & (dmg_pred == j)).sum().item()

    loc_f1 = (2 * loc_tp) / (2 * loc_tp + loc_fp + loc_fn + 1e-6)

    class_names = ["no-damage", "minor", "major", "destroyed"]
    damage_f1s = {}
    for cls in range(4):
        f1 = (2 * dmg_tp[cls]) / (2 * dmg_tp[cls] + dmg_fp[cls] + dmg_fn[cls] + 1e-6)
        damage_f1s[class_names[cls]] = f1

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
