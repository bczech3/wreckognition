import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from src.models.backbones.swin import SwinEncoder


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # bug fix: in_ch // 2 must be integer division. float crashes ConvTranspose2d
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
        # Guard against off-by-one spatial mismatches from Swin's patch merging
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class LocalizerSwin(nn.Module):
    """Swin-Tiny encoder + U-Net decoder for binary building segmentation."""

    def __init__(self, pretrained=True, img_size=512):
        super().__init__()
        self.encoder = SwinEncoder(in_chans=3, img_size=img_size, pretrained=pretrained)
        # [96, 192, 384, 768]
        ch = self.encoder.feature_channels

        self.up1 = UpBlock(ch[3], ch[2], ch[2])
        self.up2 = UpBlock(ch[2], ch[1], ch[1])
        self.up3 = UpBlock(ch[1], ch[0], ch[0])

        # Swin patch embed downsamples 4x before attention, so one 4x upsample recovers full resolution
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # 1/4, 1/8, 1/16, 1/32 resolution
        s1, s2, s3, s4 = self.encoder(x)
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return self.head(self.final_upsample(x))


class LocalizerUNet(nn.Module):
    """ResNet-34 U-Net baseline for binary building segmentation."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            in_channels=3,
            classes=1,
            encoder_weights="imagenet" if pretrained else None,
        )

    def forward(self, x):
        return self.model(x)
