import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits).squeeze(1)
            targets_float = targets.float()
            intersection = (probs * targets_float).sum()
            return 1 - (2 * intersection + self.smooth) / (probs.sum() + targets_float.sum() + self.smooth)

        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        if self.ignore_index is not None:
            mask = (targets != self.ignore_index).unsqueeze(1).float()
            probs = probs * mask
            targets_onehot = targets_onehot * mask

        dims = (0, 2, 3)
        intersection = (probs * targets_onehot).sum(dims)
        union = probs.sum(dims) + targets_onehot.sum(dims)
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()
    
class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: [B, H, W]
        # targets: [B, H, W]
        # logits = logits.squeeze(1)
        # targets = targets.squeeze(1)
        
        probs = torch.sigmoid(logits)
        
        # Flatten to compute sum across batch, height, and width
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        
        return 1 - dice


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, ignore_index=-100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none", ignore_index=self.ignore_index)
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce

        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple)):
                alpha = torch.tensor(self.alpha, device=logits.device, dtype=logits.dtype)
            else:
                alpha = self.alpha
            alpha_t = alpha[targets.clamp(0, len(alpha) - 1)]
            valid = targets != self.ignore_index
            focal = focal * alpha_t * valid.float()

        return focal.mean()


class CombinedLoss(nn.Module):
    def __init__(self, pos_weight=1.0, alpha=0.5, class_weights=None, ignore_index=None):
        super().__init__()
        self.alpha = alpha

        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight)) #pos_weight > 1 increases recall, pos_weight < 1 increases precision
        self.dice = BinaryDiceLoss()

    def forward(self, logits, targets):
        logits = logits.squeeze(1) #[B, H, W]
        targets = targets.squeeze(1).float() #[N, H, W]
        
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return (self.alpha * bce_loss) + ((1-self.alpha) * dice_loss)


def get_loss(name, **kwargs):
    losses = {
        "bce": lambda: nn.BCEWithLogitsLoss(),
        "ce": lambda: nn.CrossEntropyLoss(
            weight=torch.tensor(kwargs["class_weights"], dtype=torch.float32) if "class_weights" in kwargs else None,
            ignore_index=kwargs.get("ignore_index", -100),
        ),
        "dice": lambda: DiceLoss(ignore_index=kwargs.get("ignore_index")),
        "focal": lambda: FocalLoss(
            alpha=kwargs.get("alpha"),
            gamma=kwargs.get("gamma", 2.0),
            ignore_index=kwargs.get("ignore_index", -100),
        ),
        "combined": lambda: CombinedLoss(
            alpha=kwargs.get("alpha", 0.5),
            pos_weight=kwargs.get("pos_weight", 1.0),
            class_weights=kwargs.get("class_weights"),
            ignore_index=kwargs.get("ignore_index"),
        ),
    }
    if name not in losses:
        raise ValueError(f"Unknown loss: {name}. Available: {list(losses.keys())}")
    return losses[name]()