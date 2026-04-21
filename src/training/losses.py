import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        
        if logits.shape[1] == 1 and targets.dim() == 3:
            targets = targets.unsqueeze(1)
        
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
    def __init__(self, ce_weight=1.0, dice_weight=1.0, class_weights=None, ignore_index=None):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        ignore = ignore_index if ignore_index is not None else -100

        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.ce = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=ignore)
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits, targets):
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def get_loss(name, **kwargs):
    losses = {
        "bce": lambda: nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(kwargs["pos_weight"], dtype=torch.float32) if "pos_weight" in kwargs else None),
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
            ce_weight=kwargs.get("ce_weight", 1.0),
            dice_weight=kwargs.get("dice_weight", 1.0),
            class_weights=kwargs.get("class_weights"),
            ignore_index=kwargs.get("ignore_index"),
        ),
    }
    if name not in losses:
        raise ValueError(f"Unknown loss: {name}. Available: {list(losses.keys())}")
    return losses[name]()