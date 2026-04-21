import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import torch.nn.functional as F
import timm
from src.models.localizer import UpBlock

# Damage Assessment Swin
# input: (B, 6, 512, 512)  Concatenated Pre + Post images
# output: (B, 5, 512, 512)  [bg, no-damage, minor, major, destroyed]
class DamageSwin(nn.Module):
    def __init__(self, in_chans=6, num_classes=5, window_size=8, img_size=512, pretrained=True):
        super().__init__()
        
        # Swin Encoder
        # Note: pretrained=False because ImageNet weights don't exist for 6-channel inputs
        self.encoder = timm.create_model(
            'swin_tiny_patch4_window7_224',
            features_only=True,
            img_size=img_size, #512
            in_chans=in_chans,
            window_size=window_size,
            out_indices=(0, 1, 2, 3),
            pretrained=False 
        )
        
        ch = self.encoder.feature_info.channels()

        # Decoder 
        self.up1 = UpBlock(ch[3], ch[2], 384)
        self.up2 = UpBlock(384, ch[1], 192)
        self.up3 = UpBlock(192, ch[0], 96)
        
        # Final Projection
        self.final_upsample = nn.ConvTranspose2d(96, 64, kernel_size=4, stride=4)
        # num_classes=5 for damage levels
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # x: (B, 6, 512, 512)
        features = self.encoder(x)

        processed_features = []
        expected_channels = self.encoder.feature_info.channels()
        
        for i, f in enumerate(features):
            if len(f.shape) == 4 and f.shape[-1] == expected_channels[i]:
                f = f.permute(0, 3, 1, 2).contiguous()
            processed_features.append(f)
        
        s1, s2, s3, s4 = processed_features 
        
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        
        x = self.final_upsample(x)
        return self.final_conv(x) # Returns raw logits for CrossEntropyLoss
    
class DamageUNet(nn.Module):
    """ResNet-34 U-Net baseline for 5-class damage segmentation."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            in_channels=6,
            classes=5,
            encoder_weights="imagenet" if pretrained else None,
        )

    def forward(self, x):
        return self.model(x)