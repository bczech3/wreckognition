import torch
from torch import nn

from src.models.backbones.swin_encoder_pretrained import SwinEncoderPretrained
from src.models.backbones.swin_encoder import SwinEncoder
from src.models.constants import TaskType


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # Note: decoder is CNN. May be worth trying swin here as well.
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


class DamageSwinSiamese(nn.Module):
    """Siamese Swin-Tiny encoder, FC-Siam-conc fusion, CNN U-Net decoder. 5-class output."""

    task_type = TaskType.DAMAGE_CLASSIFIER
    # a bit hacky. But we do this to feed it two channels of pre and post images instead of one 6 channel input
    is_siamese = True

    def __init__(self, pretrained=True, img_size=512, num_classes=5):
        super().__init__()
        self.encoder = SwinEncoderPretrained(in_chans=3, img_size=img_size, pretrained=pretrained) if pretrained else SwinEncoder(in_chans=3, img_size=img_size)
        ch = self.encoder.feature_channels()  # [96, 192, 384, 768]

        self.up1 = UpBlock(in_ch=2 * ch[3], skip_ch=2 * ch[2], out_ch=ch[2])
        self.up2 = UpBlock(in_ch=ch[2],     skip_ch=2 * ch[1], out_ch=ch[1])
        self.up3 = UpBlock(in_ch=ch[1],     skip_ch=2 * ch[0], out_ch=ch[0])

        self.final_upsample = nn.ConvTranspose2d(ch[0], 64, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, pre, post):
        s_pre = self.encoder(pre)
        s_post = self.encoder(post)

        f1 = torch.cat([s_pre[0], s_post[0]], dim=1)
        f2 = torch.cat([s_pre[1], s_post[1]], dim=1)
        f3 = torch.cat([s_pre[2], s_post[2]], dim=1)
        f4 = torch.cat([s_pre[3], s_post[3]], dim=1)

        x = self.up1(f4, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = self.final_upsample(x)
        return self.final_conv(x)
