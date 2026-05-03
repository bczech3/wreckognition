import torch
import torch.nn as nn
from src.models.backbones.swin_encoder_pretrained import SwinEncoderPretrained
from src.models.backbones.swin_encoder import SwinEncoder
from src.models.backbones.swin_decoder import SwinDecoder
from src.models.constants import TaskType


class LocalizerSwin(nn.Module):
    """Swin-Tiny encoder + U-Net decoder for binary building segmentation."""
    task_type = TaskType.LOCALIZER

    def __init__(self, pretrained=True, img_size=512):
        super().__init__()
        self.encoder = SwinEncoderPretrained(in_chans=3, img_size=img_size, pretrained=pretrained) if pretrained else SwinEncoder(in_chans=3, img_size=img_size)
        ch = self.encoder.feature_channels()

        self.decoder = SwinDecoder(ch)
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        x = self.decoder(features)
        return self.head(self.final_upsample(x))


