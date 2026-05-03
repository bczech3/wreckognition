import torch
import torch.nn as nn
import timm
from src.models.backbones.swin_encoder_base import SwinEncoderBase

class SwinEncoderPretrained(nn.Module, SwinEncoderBase):
    """Multi-scale Swin-Tiny encoder using timm's features_only mode.

    Returns 4 feature maps at 1/4, 1/8, 1/16, 1/32 of input resolution.
    Supports 3-channel (stage-1) and 6-channel (stage-2) inputs.
    For 6-channel input with pretrained weights, duplicates the patch-embed
    conv weights and divides by 2 to preserve activation scale.
    """

    def __init__(self, in_chans=3, img_size=512):
        super().__init__()
        self.encoder = timm.create_model(
            "swin_tiny_patch4_window7_224",
            features_only=True,
            out_indices=(0, 1, 2, 3),
            pretrained=True,
            in_chans=3,
            img_size=img_size,
        )

        if in_chans != 3:
            self._inflate_input_channels(in_chans, self.encoder.patch_embed)
        self._apply_contiguous_hook(self.encoder.patch_embed)

    def forward(self, x):
        features = self.encoder(x)
        return [f.permute(0, 3, 1, 2).contiguous() for f in features]
