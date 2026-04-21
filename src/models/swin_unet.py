# One-stage Swin-UNet for xView2 damage classification.
# Architecture originally authored by Dan Smith on the `swin_unet` branch.
# Ported here with two changes:
#   1. Encoder swapped to our SwinEncoder (backbones/swin.py) so we inherit
#      the ImageNet-pretrained loading + 3→6 channel stem inflation.
#   2. Bug fix: `in_ch / 2` (float) → `in_ch // 2` (integer). The original
#      would crash ConvTranspose2d at runtime because it expects int channels.
# Architecture (decoder, skip connections, head) is otherwise preserved verbatim.

import torch
from torch import nn

from src.models.backbones.swin import SwinEncoder


class UpBlock(nn.Module):
    """Upsamples and merges skip connections."""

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
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SwinUnet(nn.Module):
    """One-stage Swin-UNet. Takes 6-channel pre+post concat, outputs 5-class damage logits.

    Input:  [B, 6, H, W]  channels 0-2 = pre-disaster RGB, 3-5 = post-disaster RGB
    Output: [B, 5, H, W]  raw logits for background + 4 damage classes
    """

    def __init__(self, pretrained=True, img_size=512, in_chans=6, num_classes=5):
        super().__init__()
        self.encoder = SwinEncoder(in_chans=in_chans, img_size=img_size, pretrained=pretrained)
        ch = self.encoder.feature_channels  # [96, 192, 384, 768]

        self.up1 = UpBlock(ch[3], ch[2], ch[2])  # 1/32 → 1/16
        self.up2 = UpBlock(ch[2], ch[1], ch[1])  # 1/16 → 1/8
        self.up3 = UpBlock(ch[1], ch[0], ch[0])  # 1/8 → 1/4

        # Swin patch-embed downsamples 4×, so one 4× upsample recovers full resolution.
        self.final_upsample = nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        s1, s2, s3, s4 = self.encoder(x)  # 1/4, 1/8, 1/16, 1/32
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        x = self.final_upsample(x)
        return self.final_conv(x)
