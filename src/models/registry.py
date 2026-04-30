import torch

from src.models.localizer_swin import LocalizerSwin
from src.models.localizer_vdurnov import VdurnovLocalizer
from src.models.damage_swin import DamageSwin
from src.models.damage_unet import DamageUNet
from src.models.swin_unet import SwinUnet
from src.models.damage_swin_siamese import DamageSwinSiamese

MODEL_REGISTRY = {
    "localizer_swin": LocalizerSwin,
    "localizer_vdurnov": VdurnovLocalizer,
    "damage_swin": DamageSwin,
    "damage_unet": DamageUNet,
    "swin_unet_onestage": SwinUnet,
    "damage_swin_siamese": DamageSwinSiamese,
}

def build_model(config):
    """Instantiate a model from a training configuration dictionary."""
    model_name = config["model"]
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    
    kwargs = {
        "pretrained": config.get("pretrained", True),
        # This is only used for damage classifiers.
        "teacher_forcing": config.get("teacher_forcing", False),
    }
    if "swin" in model_name:
        kwargs["img_size"] = config.get("crop_size", 512)
    elif model_name == "localizer_vdurnov":
        pass  # VdurnovLocalizer only takes pretrained
        
    return MODEL_REGISTRY[model_name](**kwargs)

def load_model_from_checkpoint(checkpoint_path, device):
    """Instantiate a model and load its weights from a saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    
    # We always set pretrained=False when loading from a checkpoint 
    # to avoid downloading ImageNet weights only to overwrite them immediately.
    config["pretrained"] = False
    
    model = build_model(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, config
