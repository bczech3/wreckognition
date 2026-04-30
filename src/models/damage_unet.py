import torch.nn as nn
import segmentation_models_pytorch as smp
from src.models.constants import TaskType

class DamageUNet(nn.Module):
    """ResNet-34 U-Net baseline for 5-class damage segmentation."""
    task_type = TaskType.DAMAGE_CLASSIFIER

    def __init__(self, pretrained=True, teacher_forcing=False):
        super().__init__()
        in_channels = 7 if teacher_forcing else 6
        self.model = smp.Unet(
            encoder_name="resnet34",
            in_channels=in_channels,
            classes=5,
            encoder_weights="imagenet" if pretrained else None,
        )

    def forward(self, x):
        return self.model(x)
