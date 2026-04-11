import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.swin_transformer import SwinTransformer

# Decoder block that upsamples and merges skip connections
class UpBlock(nn.Module):
    """Upsamples and merges skip connections"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch / 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d((in_ch / 2) + skip_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class SwinUnet(nn.Module):
    def __init__(self, in_chans=6, num_classes=5):
        super().__init__()
        
        # Swin Encoder
        # (B, 512, 512, 6) -> 4 maps at 1/4, 1/8, 1/16, 1/32 (128x128, 64x64, 32x32, and 16x16 feature maps)
        # patch_size, embed_dim, depths, num_heads, window_size were inspired from https://arxiv.org/pdf/2105.05537
        self.encoder = SwinTransformer(
            img_size=512, 
            patch_size=4, 
            in_chans=in_chans, # 6 (Concatenate RGB images for before and after picture)
            embed_dim=96, 
            depths=[2, 2, 2, 2], #Number of swin transformer blocks at each stage.
            num_heads=[3, 6, 12, 24], #attention heads 
            window_size=7, 
            out_indices=(0, 1, 2, 3) # for skip connections
        )

        # Decoder 
        # Channels depend on the embed_dim of Swin (96, 192, 384, 768)
        self.up1 = UpBlock(768, 384, 384) #(B, 768, 16, 16) -> (B, 384, 32, 32)
        self.up2 = UpBlock(384, 192, 192) #(B, 384, 32, 32) -> (B, 192, 64, 64)
        self.up3 = UpBlock(192, 96, 96) #(B, 192, 64, 64) -> (B, 96, 128, 128)
        
        # Final Projection
        # Upsample 4x to get back to original resolution (since Swin starts at 4x downsample)
        self.final_upsample = nn.ConvTranspose2d(96, 64, kernel_size=4, stride=4) #(B, 64, 512, 512)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1) #(B, 5, 512, 512)

    def forward(self, x):
        # x: (B, 6, 512, 512)
        
        # Encoder features (Skip connections)
        features = self.encoder(x)
        s1, s2, s3, s4 = features # Resolutions: 1/4, 1/8, 1/16, 1/32
        
        # Decoder path
        x = self.up1(s4, s3) # 1/32 -> 1/16
        x = self.up2(x, s2)  # 1/16 -> 1/8
        x = self.up3(x, s1)  # 1/8 -> 1/4
        
        # Final head
        x = self.final_upsample(x) # 1/4 -> 1/1
        return self.final_conv(x)  # (B, 6, 512, 512)