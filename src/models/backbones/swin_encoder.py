import torch
import torch.nn as nn
from src.models.backbones.microsoft_swin_impl import SwinTransformer
from src.models.backbones.swin_encoder_base import SwinEncoderBase

class SwinEncoder(SwinTransformer, SwinEncoderBase):
    """
    Wraps the official Microsoft SwinTransformer implementation to output
    the 4 hierarchical feature maps.
    """
    def __init__(self, in_chans=3, img_size=512):
        # Initialize the official reference implementation class with
        # parameters matching our pretrained model.
        super().__init__(
            img_size=img_size, patch_size=4, in_chans=3, embed_dim=96,
            depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7
        )
        
        # Inflate input channels if necessary (e.g. 6 or 7 channels for Teacher Forcing)
        if in_chans != 3:
            self._inflate_input_channels(in_chans, self.patch_embed)
            
        self._apply_contiguous_hook(self.patch_embed)
    
        self.out_norms = nn.ModuleList([nn.LayerNorm(ch) for ch in self.feature_channels()])

    def forward(self, x):
        """Overrides the official forward pass to extract intermediate features."""
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        outs = []
        for i, layer in enumerate(self.layers):
            # Pass through the attention blocks of the current stage
            for block in layer.blocks:
                # this block is the figure 3.b of the paper
                x = block(x)

            x_out = self.out_norms[i](x)
            H = self.patch_embed.patches_resolution[0] // (2 ** i)
            W = self.patch_embed.patches_resolution[1] // (2 ** i)
            B, _, C = x_out.shape
            out = x_out.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            outs.append(out)

            # Apply patch merging for the next stage (note wont happen in the first stage)
            if layer.downsample is not None:
                x = layer.downsample(x)

        return outs
