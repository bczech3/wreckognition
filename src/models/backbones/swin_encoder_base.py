import torch
import torch.nn as nn

class SwinEncoderBase:
    """
    Mixin providing common functionality for different Swin Transformer implementations 
    used as U-Net encoders.
    """

    def _inflate_input_channels(self, in_chans, patch_embed_layer=None):
        """
        Inflates the first convolution's weights from 3 channels to `in_chans`
        by duplicating the RGB weights and scaling them down to preserve activation scale.
        """
        old_conv = patch_embed_layer.proj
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
        patch_embed_layer.proj = new_conv

    def _apply_contiguous_hook(self, patch_embed_layer=None):
        patch_embed_layer.proj.register_forward_hook(_ensure_contiguous_backprop)
    
    def feature_channels(self):
        return [96, 192, 384, 768]


# To avoid the issue described in https://stackoverflow.com/q/66750391
def _ensure_contiguous_backprop(module, input, output):
    if output.requires_grad:
        output.register_hook(lambda grad: grad.contiguous())
    return output
