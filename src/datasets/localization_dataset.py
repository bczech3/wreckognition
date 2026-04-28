import os
import re
import glob
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class XView2LocalizationDataset(Dataset):
    """Stage 1: pre-disaster image → binary building mask.

    Returns (image[3,H,W], mask[H,W]) where mask is 0=bg, 1=building.
    """

    def __init__(self, data_dir, phase="train", crop_size=512,
                 folds_csv=None, fold=0, max_samples=None):
        self.transforms = get_transforms(phase, crop_size)
        images_dir = os.path.join(data_dir, "images")
        masks_dir = os.path.join(data_dir, "masks")

        pre_masks = sorted(glob.glob(os.path.join(masks_dir, "*_pre_disaster_mask.png")))
        self.samples = []

        valid_ids = None
        if folds_csv is not None and os.path.exists(folds_csv):
            df = pd.read_csv(folds_csv, dtype={"id": str})
            rows_filter = df["fold"] != fold if phase == "train" else df["fold"] == fold
            valid_ids = set(df[rows_filter]["id"].tolist())

        for mask_path in pre_masks:
            fname_base = os.path.basename(mask_path).replace("_mask.png", "")
            img_path = os.path.join(images_dir, fname_base + ".png")
            if not os.path.exists(img_path):
                img_path = os.path.join(images_dir, fname_base + ".tif")
            if not os.path.exists(img_path):
                continue

            if valid_ids is not None:
                tile_id = re.sub(r"_(pre|post)_disaster.*$", "", os.path.basename(img_path))
                if tile_id not in valid_ids:
                    continue

            self.samples.append((img_path, mask_path))

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        print(f"LocalizationDataset ({phase}): {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        mask = (mask > 0).astype(np.uint8)

        augmented = self.transforms(image=image, mask=mask)
        return augmented["image"].float(), augmented["mask"].long()
    
def get_transforms(phase, crop_size=512):
    if phase == "train":
        return A.Compose([
            A.RandomCrop(crop_size, crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.GaussNoise(p=0.2),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=[0.3508, 0.3502, 0.2675],
                        std=[0.1167, 0.1057, 0.0959]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.CenterCrop(crop_size, crop_size),
            A.Normalize(mean=[0.3508, 0.3502, 0.2675],
                        std=[0.1167, 0.1057, 0.0959]),
            ToTensorV2(),
        ])