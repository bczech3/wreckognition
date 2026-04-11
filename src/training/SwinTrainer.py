import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from src.datasets.load_data import XviewSingleDataset
from src.models.swin_unet import SwinUnet 
from src.utils import get_metrics

class SwinTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.best_score = 0.0 #xview2 weighted f1 score
        
        # Default output directory if none provided
        self.output_dir = os.path.join("outputs", 'swin_unet')
        os.makedirs(self.output_dir, exist_ok=True)

        # Transforms
        # We crop the image to 512x512 for memory efficiency on cluster
        # Normalized by values used for ImageNet
        self.transforms = A.Compose([
            A.RandomCrop(512, 512), 
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406, 0.485, 0.456, 0.406), # Used values from ImageNet
                        std=(0.229, 0.224, 0.225, 0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], additional_targets={'image1': 'image'})

        # Initialize Model
        # Output: (Batch, num_classes, 512, 512)
        self.model = SwinUnet(
            in_chans=6, # (Concatenated RGB for before and after images)
            num_classes=5 #(No damage, minor, major, destroyed, localization)
        ).to(self.device)

        # Initialize Data Loaders
        self.train_loader, self.val_loader = self._get_dataloaders()

        # Loss, Optimizer. Maybe LR scheduler in later implementations
        # Maybe look into weighted loss tensors or other loss functions. i.e Focal loss
        # Check loss type from config
        if self.config.loss.type == "BCEWithLogitsLoss":
            self.criterion = nn.BCEWithLogitsLoss()
        elif self.config.loss.type == "CrossEntropyLoss":
            self.criterion = nn.CrossEntropyLoss()

        self.optimizer = AdamW(
            self.model.parameters(), 
            lr=float(self.config.optimizer.lr),
            weight_decay=float(self.config.optimizer.weight_decay)
        )

    # obtain data batches
    def _get_dataloaders(self):
        train_ds = XviewSingleDataset(
            self.config.dataset.root_path, 
            mode="train", 
            fold=0, 
            folds_csv=self.config.dataset.folds_csv,
            equibatch=True, 
            transforms=self.transforms
        )
        
        val_ds = XviewSingleDataset(
            self.config.dataset.root_path, 
            mode="val", 
            fold=0, 
            folds_csv=self.config.dataset.folds_csv,
            transforms=self.transforms
        )

        train_loader = DataLoader(
            train_ds, 
            batch_size=self.config.dataset.batch_size, 
            shuffle=True, 
            num_workers=self.config.dataset.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_ds, 
            batch_size=self.config.dataset.batch_size, 
            shuffle=False, 
            num_workers=self.config.dataset.num_workers,
            pin_memory=True
        )
        return train_loader, val_loader

    def train(self):
        print(f"Starting Training on {self.device}...")
        epochs = self.config.optimizer.epochs
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(device=self.device, dtype=torch.float32)

                self.optimizer.zero_grad()
                outputs = self.model(images)
                
                # Maybe implement a weighted loss function based on the weighted f1 score?
                loss = self.criterion(outputs, masks)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            
            # check score
            val_metrics = self.validate()
            current_score = val_metrics['xview_score']
            
            # save latest model (fallback)
            self.save_checkpoint(epoch, "last_model.pth")
        
            # save best model (based on xview score)
            if current_score > self.best_score:
                self.best_score = current_score
                print(f'New Best Score: {self.best_score:.4f}... Saving model')
                self.save_checkpoint(epoch, "best_model.pth")
            

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        
        metrics = {"xview_score": 0, "IoU": 0, "f1_local": 0, "f1_dmg": 0}
        val_loss = 0
        
        for batch in self.val_loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            val_loss += loss.item()

            m = get_metrics(outputs, masks)
            for key in metrics:
                metrics[key] += m[key]
        
        num_batches = len(self.val_loader)
        avg_metrics = {k: v / num_batches for k, v in metrics.items()}
        avg_metrics['loss'] = val_loss / num_batches
    
        print(f"Validation Loss: {avg_metrics['loss']:.4f}")
        print(f'Localization IoU: {avg_metrics['IoU']:.4f}')
        print(f'xView2 Weighted F1 Score: {avg_metrics['xview_score']:.4f}')
        
        return avg_metrics
        
    def save_checkpoint(self, epoch, filename):
        # Save Checkpoint every epoch
        checkpoint_path = os.path.join(self.output_dir, filename)
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_score': self.best_score
        }, checkpoint_path)
    