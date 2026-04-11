import os
import random
import cv2
import numpy as np
import pandas as pd
import torch
from skimage.measure import label
from torch.utils.data import Dataset

# for training. requires image and target masks
class XviewSingleDataset(Dataset):
    def __init__(self, data_path, mode, fold=0, folds_csv='folds.csv', equibatch=False, transforms=None):
        super().__init__()
        # Data path
        # Mode: 'train' or 'val'
        # Fold number for cross-validation 
        # Equibatch sampling for training    
        # data augmentation/transforms                           
        self.data_path = data_path
        self.mode = mode
        self.fold = fold
        self.equibatch = equibatch
        self.transforms = transforms

        # Load folds CSV for train/val split and equibatch grouping
        df = pd.read_csv(folds_csv, dtype={'id': object})
        self.df = df

        if self.mode == "train":
            # Filter IDs based on the fold assigned in folds.csv
            ids = df[df['fold'] != fold]['id'].tolist()
            
            # Categories for Equibatch sampling
            nondamage = df[(df['fold'] != fold) & (df['nondamage'] == True)]['id'].tolist()
            minor = df[(df['fold'] != fold) & (df['minor'] == True)]['id'].tolist()
            major = df[(df['fold'] != fold) & (df['major'] == True)]['id'].tolist()
            destroyed = df[(df['fold'] != fold) & (df['destroyed'] == True)]['id'].tolist()
            empty = df[(df['fold'] != fold) & (df['empty'] == True)]['id'].tolist()

            self.group_names = {
                "nondamage": nondamage,
                "minor": minor,
                "major": major,
                "destroyed": destroyed,
                "unclassified": empty,
            }
            self.group_ids = list(self.group_names.keys())
            
            # If not using equibatch, oversample damaged buildings manually
            if not self.equibatch:
                ids.extend(minor)
                ids.extend(major)
                ids.extend(destroyed)
        else:
            # Validation set: unique IDs from the target fold
            ids = list(set(df[df['fold'] == fold]['id'].tolist()))

        self.names = ids
        
        self.cache = {}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        # Select the file ID
        if self.mode == 'train' and self.equibatch:
            group_id = self.group_ids[idx % len(self.group_ids)]
            name = random.choice(self.group_names[group_id])
        else:
            group_id = "unknown"
            name = self.names[idx]

        # Load images
        pre_img_path = os.path.join(self.data_path, "images", f"{name}_pre_disaster.tif")
        post_img_path = os.path.join(self.data_path, "images", f"{name}_post_disaster.tif")
        
        image_pre = cv2.imread(pre_img_path, cv2.IMREAD_COLOR)[:, :, ::-1] # BGR to RGB
        image_post = cv2.imread(post_img_path, cv2.IMREAD_COLOR)[:, :, ::-1]

        # Load masks
        mask_pre = cv2.imread(os.path.join(self.data_path, "masks", f"{name}_pre_disaster.png"), cv2.IMREAD_GRAYSCALE)
        mask_post = cv2.imread(os.path.join(self.data_path, "masks", f"{name}_post_disaster.png"), cv2.IMREAD_GRAYSCALE)

        # Stack masks for consistent transformation
        mask_stacked = np.stack([mask_pre, mask_post], axis=-1)

        # Apply transforms (Requires 'image1' as additional target)
        sample = self.transforms(image=image_pre, image1=image_post, mask=mask_stacked) 
        
        # Concatenate into 6 channel Tensor (Swin Input)
        # ToTensorV2 converts to (C, H, W), so we concat on dim 0
        combined_image = torch.cat([sample['image'], sample['image1']], dim=0)

        # 7. Prepare Target Masks (One-Hot style for Damage levels)
        # sample['mask'] shape is (H, W, 2) after transform
        mask_data = sample['mask']
        h, w = mask_data.shape[:2]
        
        # Create 5-channel mask: (Background, No-Damage, Minor, Major, Destroyed)
        target_mask = torch.zeros((5, h, w), dtype=torch.float32)
        for i in range(1, 5):
            target_mask[i - 1, mask_data[:, :, 1] == i] = 1
        
        # Add the pre-disaster localization mask to the 5th channel
        target_mask[4] = mask_data[:, :, 0].float() 

        return {
            'image': combined_image,        # (6, H, W)
            'mask': target_mask,            # (5, H, W)
            'img_name': name,
            'original_mask': mask_data[:, :, 1].long() # Helpful for evaluation
        }
        
# for images only. used for generating predictions on new data
class XviewSingleDatasetTest(Dataset):
    def __init__(self, data_path, transforms=None):
        super().__init__()
        self.data_path = data_path
        self.transforms = transforms
        
        # Find all IDs by looking for '_pre_disaster.tif'
        all_files = os.listdir(os.path.join(self.data_path, "images"))
        self.names = sorted(list(set([f.replace('_pre_disaster.tif', '') 
                                     for f in all_files if '_pre_disaster.tif' in f])))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        pre_path = os.path.join(self.data_path, "images", f"{name}_pre_disaster.tif")
        post_path = os.path.join(self.data_path, "images", f"{name}_post_disaster.tif")

        image_pre = cv2.imread(pre_path, cv2.IMREAD_COLOR)[:, :, ::-1]
        image_post = cv2.imread(post_path, cv2.IMREAD_COLOR)[:, :, ::-1]

        # Apply transforms
        sample = self.transforms(image=image_pre, image1=image_post)
        combined_image = torch.cat([sample['image'], sample['image1']], dim=0)

        return {
            'image': combined_image,
            'img_name': name
        }