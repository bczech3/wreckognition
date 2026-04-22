import torch.nn as nn
import segmentation_models_pytorch as smp
from src.models.backbones.swin import SwinEncoder
from src.models.localizer import UpBlock


class DamageSwin(nn.Module):
    """Swin-Tiny encoder + U-Net decoder for 5-class damage segmentation.

    Input is pre+post images concatenated channel-wise [B, 6, H, W].
    Output classes: 0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed.
    """

    def __init__(self, pretrained=True, img_size=512):
        super().__init__()
        # Pretrained 3ch weights are inflated to 6ch in SwinEncoder to preserve ImageNet features
        self.encoder = SwinEncoder(in_chans=6, img_size=img_size, pretrained=pretrained)
        ch = self.encoder.feature_channels  # [96, 192, 384, 768]

        self.up1 = UpBlock(ch[3], ch[2], ch[2])
        self.up2 = UpBlock(ch[2], ch[1], ch[1])
        self.up3 = UpBlock(ch[1], ch[0], ch[0])

        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 5, kernel_size=1)

    def forward(self, x):
        s1, s2, s3, s4 = self.encoder(x)
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return self.head(self.final_upsample(x))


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
