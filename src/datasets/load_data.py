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


def extract_event(filename):
    base = os.path.basename(filename)
    base = re.sub(r"_(pre|post)_disaster.*$", "", base)
    base = re.sub(r"_\d+$", "", base)
    return base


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


def get_damage_transforms(phase, crop_size=512):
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
        # A.Normalize(mean=(0.485, 0.456, 0.406, 0.485, 0.456, 0.406), # Used values from ImageNet
        # std=(0.229, 0.224, 0.225, 0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return spatial, pixel, normalize


class XView2LocalizationDataset(Dataset):
    """Stage 1: pre-disaster image → binary building mask.

    Returns (image[3,H,W], mask[H,W]) where mask is 0=bg, 1=building.
    """

    def __init__(self, data_dir, phase="train", crop_size=512,
                 folds_csv=None, fold=0, events=None, max_samples=None):
        self.transforms = get_transforms(phase, crop_size)
        images_dir = os.path.join(data_dir, "images")
        masks_dir = os.path.join(data_dir, "masks")
        
        pre_masks = sorted(glob.glob(os.path.join(masks_dir, "*_pre_disaster.png"))) #"*_pre_disaster_mask.png"
        self.samples = []

        valid_ids = None
        if folds_csv is not None and os.path.exists(folds_csv):
            df = pd.read_csv(folds_csv, dtype={"id": str})
            df['id'] = df['id'].astype(str).str.strip()
            
            if phase == "train":
                valid_ids = set(df[df["fold"] != fold]["id"].tolist())
            else:
                valid_ids = set(df[df["fold"] == fold]["id"].tolist())

        for mask_path in pre_masks:
            base = os.path.basename(mask_path).replace("_pre_disaster.png", "")
            
            img_path = os.path.join(images_dir, f"{base}_pre_disaster.png")
            if not os.path.exists(img_path):
                img_path = os.path.join(images_dir, f"{base}_pre_disaster.tif")
            if not os.path.exists(img_path):
                print(f'os.path.exists == False')
                print(f'img_path: {img_path}')
                continue

            if events is not None:
                event = extract_event(base)
                if event not in events:
                    print(f'event not in events')
                    print(f'event: {event}')
                    continue

            if valid_ids is not None:
                tile_id = re.sub(r"_(pre|post)_disaster\.png$", "", base)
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
        
        mask[mask==255] = 0
        mask = (mask > 0).astype(np.uint8)

        augmented = self.transforms(image=image, mask=mask)
        mask = augmented["mask"].float().unsqueeze(0)
        return augmented["image"].float(), mask

class XView2LocalizationCropped(Dataset):
    """Stage 1: pre-disaster cropped image -> binary building mask.
    
        Returns (image[3,H,W], mask[H,W]) where mask is 0=bg, 1=building.
    """
    def __init__(self, data_dir, phase="train", crop_size=512,
                 folds_csv=None, fold=0, events=None, max_samples=None):
        
        self.transforms = get_transforms(phase, crop_size)
        images_dir = os.path.join(data_dir, "cropped_images")
        masks_dir = os.path.join(data_dir, "cropped_masks")
        
        # Match all pre-disaster crops
        pre_masks = sorted(glob.glob(os.path.join(masks_dir, "*_pre_disaster_*.png")))
        self.samples = []

        valid_ids = None
        if folds_csv is not None and os.path.exists(folds_csv):
            df = pd.read_csv(folds_csv, dtype={"id": str})
            df['id'] = df['id'].astype(str).str.strip()
            
            if phase == "train":
                valid_ids = set(df[df["fold"] != fold]["id"].tolist())
            else:
                valid_ids = set(df[df["fold"] == fold]["id"].tolist())

        for mask_path in pre_masks:
            mask_filename = os.path.basename(mask_path)
            img_path = os.path.join(images_dir, mask_filename)
            
            if not os.path.exists(img_path):
                print(f'os.path.exists == False')
                print(f'img_path: {img_path}')
                continue

            if events is not None:
                event = extract_event(mask_filename)
                if event not in events:
                    print(f'event not in events')
                    print(f'event: {event}')
                    continue

            # Filtering by tile_id (the base name before the y/x coordinates)
            if valid_ids is not None:
                # Extracts "joplin_0003" from "joplin_0003_pre_disaster_y0_x0.png"
                tile_id = mask_filename.split("_pre_disaster")[0]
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
        
        mask[mask == 255] = 0
        mask = (mask > 0).astype(np.uint8)

        augmented = self.transforms(image=image, mask=mask)
        mask = augmented["mask"].float().unsqueeze(0)    
        return augmented["image"].float(), mask
    
class XView2DamageDataset(Dataset):
    """Stage 2: pre+post concatenated → 5-class damage mask.

    Returns (image[6,H,W], mask[H,W]) where mask values:
    0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed.
    """

    def __init__(self, data_dir, phase="train", crop_size=512,
                 folds_csv=None, fold=0, events=None,
                 skip_empty=True, max_samples=None):
        self.phase = phase
        self.spatial, self.pixel, self.normalize = get_damage_transforms(phase, crop_size)
        images_dir = os.path.join(data_dir, "images")
        masks_dir = os.path.join(data_dir, "masks")

        valid_ids = None
        if folds_csv is not None and os.path.exists(folds_csv):
            df = pd.read_csv(folds_csv, dtype={"id": str})
            df['id'] = df['id'].astype(str).str.strip()
            if phase == "train":
                valid_ids = set(df[df["fold"] != fold]["id"].tolist())
            else:
                valid_ids = set(df[df["fold"] == fold]["id"].tolist())

        post_masks = sorted(glob.glob(os.path.join(masks_dir, "*_post_disaster.png")))  #"*_post_disaster_mask.png"
        self.samples = []
        for mask_path in post_masks:
            base = os.path.basename(mask_path).replace("_post_disaster.png", "")  #"_post_disaster_mask.png"
            
            pre_img = os.path.join(images_dir, f"{base}_pre_disaster.png")
            post_img = os.path.join(images_dir, f"{base}_post_disaster.png")

            if not os.path.exists(pre_img):
                pre_img = os.path.join(images_dir, f"{base}_pre_disaster.tif")
            if not os.path.exists(post_img):
                post_img = os.path.join(images_dir, f"{base}_post_disaster.tif")

            if not (os.path.exists(pre_img) and os.path.exists(post_img)):
                continue

            if events is not None:
                event = extract_event(mask_path)
                if event not in events:
                    continue

            if valid_ids is not None and base not in valid_ids:
                    continue

            if skip_empty and phase == "train":
                m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                if m.max() == 0:
                    continue

            self.samples.append((pre_img, post_img, mask_path))

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        print(f"DamageDataset ({phase}): {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pre_path, post_path, mask_path = self.samples[idx]

        pre = cv2.imread(pre_path, cv2.IMREAD_COLOR) #load image from file
        pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB) #RGB image
        post = cv2.imread(post_path, cv2.IMREAD_COLOR) #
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

        image = torch.cat([pre, post], dim=0)
        return image, torch.tensor(mask, dtype=torch.long)