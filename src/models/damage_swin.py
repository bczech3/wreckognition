import torch.nn as nn
from src.models.backbones.swin_encoder import SwinEncoder
from src.models.backbones.swin_decoder import SwinDecoder
from src.models.constants import TaskType

class DamageSwin(nn.Module):
    """Swin-Tiny encoder + U-Net decoder for 5-class damage segmentation.

    Input is pre+post images concatenated channel-wise [B, 6, H, W].
    Output classes: 0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed.
    """
    task_type = TaskType.DAMAGE_CLASSIFIER

    def __init__(self, pretrained=True, img_size=512):
        super().__init__()
        # Pretrained 3ch weights are inflated to 6ch in SwinEncoder to preserve ImageNet features
        self.encoder = SwinEncoder(in_chans=6, img_size=img_size, pretrained=pretrained)
        ch = self.encoder.feature_channels

        self.decoder = SwinDecoder(ch)

        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 5, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        x = self.decoder(features)
        return self.head(self.final_upsample(x))
