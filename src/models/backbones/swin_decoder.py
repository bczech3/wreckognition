import torch
import torch.nn as nn


class SwinDecoder(nn.Module):
    """
    A unified U-Net decoder for the Swin Transformer encoder.
    
    This class wraps the sequence of 3 SwinDecoderBlocks, taking the 4 hierarchical 
    feature maps from the Swin encoder (1/4, 1/8, 1/16, 1/32 resolutions) and 
    progressively upsampling and merging them back to a single 1/4 resolution feature map.
    """
    def __init__(self, feature_channels):
        super().__init__()
        ch = feature_channels
        self.up1 = SwinDecoderBlock(ch[3], ch[2], ch[2])
        self.up2 = SwinDecoderBlock(ch[2], ch[1], ch[1])
        self.up3 = SwinDecoderBlock(ch[1], ch[0], ch[0])

    def forward(self, features):
        """
        Args:
            features (tuple or list): The 4 feature maps from the Swin encoder.
        
        Returns:
            torch.Tensor: The merged and upsampled feature map.
        """
        s1, s2, s3, s4 = features
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return x


class SwinDecoderBlock(nn.Module):
    """
    A standard U-Net decoder block tailored for the Swin Transformer encoder.
    
    This block upsamples the incoming lower-resolution feature map by a factor of 2,
    concatenates it with the corresponding high-resolution "skip connection" feature map
    from the encoder, and then passes the combined features through two convolutional layers
    with Batch Normalization and ReLU activation to merge the semantic information.
    
    It includes a safety guard (bilinear interpolation) to handle off-by-one spatial 
    mismatches that can occasionally occur due to the Swin encoder's patch merging mechanics.
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        """
        Args:
            x (torch.Tensor): The lower-resolution feature map coming from the previous decoder block (or the bottleneck).
            skip (torch.Tensor): The high-resolution skip connection feature map from the encoder.
        
        Returns:
            torch.Tensor: The merged and upsampled feature map.
        """
        x = self.upsample(x)
        # Guard against off-by-one spatial mismatches from Swin's patch merging
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)