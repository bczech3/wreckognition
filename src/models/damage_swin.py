import torch.nn as nn
from src.models.backbones.swin_encoder_pretrained import SwinEncoderPretrained
from src.models.backbones.swin_encoder import SwinEncoder
from src.models.backbones.swin_decoder import SwinDecoder
from src.models.constants import TaskType

class DamageSwin(nn.Module):
    """Swin-Tiny encoder + U-Net decoder for 5-class damage segmentation.

    Input is pre+post images concatenated channel-wise [B, 6 or 7, H, W] (optionally including building mask).
    Output classes: 0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed.
    """
    task_type = TaskType.DAMAGE_CLASSIFIER

    def __init__(self, pretrained=True, img_size=512, teacher_forcing=False):
        super().__init__()
        in_chans = 7 if teacher_forcing else 6
        # Pretrained 3ch weights are inflated to 6/7ch in SwinEncoder to preserve ImageNet features
        self.encoder = SwinEncoderPretrained(in_chans=in_chans, img_size=img_size, pretrained=pretrained) if pretrained else SwinEncoder(in_chans=in_chans, img_size=img_size)
        ch = self.encoder.feature_channels()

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
