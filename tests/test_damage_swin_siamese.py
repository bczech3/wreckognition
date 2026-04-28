import torch
from src.models.damage_swin_siamese import DamageSwinSiamese


def test_output_shape():
    model = DamageSwinSiamese(pretrained=False)
    pre  = torch.randn(2, 3, 512, 512)
    post = torch.randn(2, 3, 512, 512)
    out  = model(pre, post)
    assert out.shape == (2, 5, 512, 512)
