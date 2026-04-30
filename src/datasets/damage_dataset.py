import os
import glob
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class XView2DamageDataset(Dataset):
    """Stage 2: pre+post concatenated [optionally + building mask] 5-class damage mask.

    Returns (image[6 or 7,H,W], mask[H,W]) where mask values:
    0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed.
    """

    def __init__(self, data_dir, phase="train", crop_size=512,
                 folds_csv=None, fold=0, skip_empty=True,
                 skip_no_damage_only=False,
                 oversample_damage=False, oversample_factor=2,
                 max_samples=None, teacher_forcing=False):
        self.phase = phase
        self.teacher_forcing = teacher_forcing
        self.spatial, self.pixel, self.normalize = get_transforms(phase, crop_size)
        images_dir = os.path.join(data_dir, "images")
        masks_dir = os.path.join(data_dir, "masks")

        valid_ids = None
        if folds_csv is not None and os.path.exists(folds_csv):
            df = pd.read_csv(folds_csv, dtype={"id": str})
            rows_filter = df["fold"] != fold if phase == "train" else df["fold"] == fold
            valid_ids = set(df[rows_filter]["id"].tolist())

        post_masks = sorted(glob.glob(os.path.join(masks_dir, "*_post_disaster_mask.png")))
        self.samples = []
        for mask_path in post_masks:
            base = os.path.basename(mask_path).replace("_post_disaster_mask.png", "")
            pre_img = os.path.join(images_dir, f"{base}_pre_disaster.png")
            post_img = os.path.join(images_dir, f"{base}_post_disaster.png")

            if not os.path.exists(pre_img):
                pre_img = os.path.join(images_dir, f"{base}_pre_disaster.tif")
            if not os.path.exists(post_img):
                post_img = os.path.join(images_dir, f"{base}_post_disaster.tif")

            if not (os.path.exists(pre_img) and os.path.exists(post_img)):
                continue

            if valid_ids is not None and base not in valid_ids:
                continue

            if phase == "train":
                m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                # skip tiles where every pixel is background. No buildings at all. Without this, training is bad.
                if skip_empty and m.max() == 0:
                    continue
                # skip tiles where we have class 1 with intact buildings only.
                # these tiles are also useless. Never sees a damaged pixel and learns nothing about classes 2-4.
                if skip_no_damage_only and m.max() <= 1:
                    continue

            self.samples.append((pre_img, post_img, mask_path))

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        if phase == "train" and oversample_damage and oversample_factor > 1:
            """
            Repeat the sample list oversample_factor times so the model sees each
            damage-containing image multiple times per epoch. 

            Each duplicate is a different experience for the model with augmentations
            random crop, flip, rotate are applied at __getitem__.
            So the same file path appearing twice produces two different 512x512 patches, not the same pixels twice.
            """
            self.samples = self.samples * oversample_factor

        print(f"DamageDataset ({phase}): {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pre_path, post_path, mask_path = self.samples[idx]

        pre = cv2.imread(pre_path, cv2.IMREAD_COLOR)
        pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB)
        post = cv2.imread(post_path, cv2.IMREAD_COLOR)
        post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        spatial = self.spatial(image=pre, image_post=post, mask=mask)
        pre = spatial["image"]
        post = spatial["image_post"]
        mask = spatial["mask"]

        if self.pixel:
            pre = self.pixel(image=pre)["image"]
            post = self.pixel(image=post)["image"]

        pre = self.normalize(image=pre)["image"].float()
        post = self.normalize(image=post)["image"].float()

        if self.teacher_forcing:
            building_mask = (torch.tensor(mask, dtype=torch.float32) > 0).unsqueeze(0)
            image = torch.cat([pre, post, building_mask], dim=0)
        else:
            image = torch.cat([pre, post], dim=0)
            
        return image, torch.tensor(mask, dtype=torch.long)


def get_transforms(phase, crop_size=512):
    if phase == "train":
        spatial = A.Compose([
            A.RandomCrop(crop_size, crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ], additional_targets={"image_post": "image"})
        pixel = A.Compose([
            A.GaussNoise(p=0.2),
            A.RandomBrightnessContrast(p=0.2),
        ])
    else:
        spatial = A.Compose([
            A.CenterCrop(crop_size, crop_size),
        ], additional_targets={"image_post": "image"})
        pixel = None

    normalize = A.Compose([
        A.Normalize(mean=[0.3508, 0.3502, 0.2675],
                    std=[0.1167, 0.1057, 0.0959]),
        ToTensorV2(),
    ])
    return spatial, pixel, normalize