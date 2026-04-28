import torch
import torch.nn as nn
import timm


class SwinEncoder(nn.Module):
    """Multi-scale Swin-Tiny encoder using timm's features_only mode.

    Returns 4 feature maps at 1/4, 1/8, 1/16, 1/32 of input resolution.
    Supports 3-channel (stage-1) and 6-channel (stage-2) inputs.
    For 6-channel input with pretrained weights, duplicates the patch-embed
    conv weights and divides by 2 to preserve activation scale.
    """

    def __init__(self, in_chans=3, img_size=512, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model(
            "swin_tiny_patch4_window7_224",
            features_only=True,
            out_indices=(0, 1, 2, 3),
            pretrained=pretrained,
            in_chans=3,
            img_size=img_size,
        )

        if in_chans != 3 and pretrained:
            self._inflate_input_channels(in_chans)
        elif in_chans != 3:
            old_pe = self.encoder.patch_embed.proj
            self.encoder.patch_embed.proj = nn.Conv2d(
                in_chans, old_pe.out_channels,
                kernel_size=old_pe.kernel_size,
                stride=old_pe.stride,
                padding=old_pe.padding,
            )

        self.encoder.patch_embed.proj.register_forward_hook(_ensure_contiguous_backprop)

    def _inflate_input_channels(self, in_chans):
        old_conv = self.encoder.patch_embed.proj
        new_conv = nn.Conv2d(
            in_chans, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
        )
        with torch.no_grad():
            repeats = (in_chans + 2) // 3
            new_weight = old_conv.weight.repeat(1, repeats, 1, 1)[:, :in_chans, :, :]
            new_weight *= 3.0 / in_chans
            new_conv.weight.copy_(new_weight)
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        self.encoder.patch_embed.proj = new_conv

    def forward(self, x):
        features = self.encoder(x)
        return [f.permute(0, 3, 1, 2).contiguous() for f in features]

    @property
    def feature_channels(self):
        return [96, 192, 384, 768]

# To avoid the issue described in https://stackoverflow.com/q/66750391
def _ensure_contiguous_backprop(module, input, output):
    if output.requires_grad:
        output.register_hook(lambda grad: grad.contiguous())
    return output