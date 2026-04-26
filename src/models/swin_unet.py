# One-stage Swin-UNet for xView2 damage classification.
#   1. Encoder swapped to our SwinEncoder (backbones/swin_encoder.py) so we inherit
#      the ImageNet-pretrained loading + 3→6 channel stem inflation.
# Architecture (decoder, skip connections, head) is otherwise preserved verbatim.

import torch
from torch import nn

from src.models.backbones.swin_encoder import SwinEncoder
from src.models.backbones.swin_decoder import SwinDecoder
from src.models.constants import TaskType


class SwinUnet(nn.Module):
    """One-stage Swin-UNet. Takes 6-channel pre+post concat, outputs 5-class damage logits.

    Input:  [B, 6, H, W]  channels 0-2 = pre-disaster RGB, 3-5 = post-disaster RGB
    Output: [B, 5, H, W]  raw logits for background + 4 damage classes
    """
    task_type = TaskType.DAMAGE_CLASSIFIER

    def __init__(self, pretrained=True, img_size=512, in_chans=6, num_classes=5):
        super().__init__()
        self.encoder = SwinEncoder(in_chans=in_chans, img_size=img_size, pretrained=pretrained)
        ch = self.encoder.feature_channels

        self.decoder = SwinDecoder(ch)

        self.final_upsample = nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        x = self.decoder(features)
        x = self.final_upsample(x)
        return self.final_conv(x)
