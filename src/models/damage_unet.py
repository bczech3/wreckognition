import torch.nn as nn
import segmentation_models_pytorch as smp
from src.models.constants import TaskType

class DamageUNet(nn.Module):
    """ResNet-34 U-Net baseline for 5-class damage segmentation."""
    task_type = TaskType.DAMAGE_CLASSIFIER

    def __init__(self, pretrained=True):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            in_channels=6,
            classes=5,
            encoder_weights="imagenet" if pretrained else None,
        )

    def forward(self, x):
        return self.model(x)
