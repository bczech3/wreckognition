import torch


def localization_f1(pred_mask, gt_mask, threshold=0.5):
    if pred_mask.is_floating_point():
        pred_mask = (torch.sigmoid(pred_mask) > threshold).float()
    pred = pred_mask.float().view(-1)
    gt = gt_mask.float().view(-1)

    tp = (pred * gt).sum()
    fp = (pred * (1 - gt)).sum()
    fn = ((1 - pred) * gt).sum()

    f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    return {"f1": f1.item(), "iou": iou.item(), "tp": tp.item(), "fp": fp.item(), "fn": fn.item()}


def damage_f1_per_class(pred, gt, building_mask=None, num_classes=5):
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    if gt.dim() == 4:
        gt = gt.argmax(dim=1)

    results = {}
    class_names = ["no-damage", "minor", "major", "destroyed"]

    for cls_idx in range(1, num_classes):
        cls_pred = (pred == cls_idx) #(8, 512, 512)
        cls_gt = (gt == cls_idx) #(8, 512, 512)

        if building_mask is not None:
            mask = building_mask.bool()
            cls_pred = cls_pred & mask
            cls_gt = cls_gt & mask

        tp = (cls_pred & cls_gt).sum().float()
        fp = (cls_pred & ~cls_gt).sum().float()
        fn = (~cls_pred & cls_gt).sum().float()

        f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
        name = class_names[cls_idx - 1] if cls_idx <= 4 else f"class_{cls_idx}"
        results[name] = {"f1": f1.item(), "tp": tp.item(), "fp": fp.item(), "fn": fn.item()}

    return results


def xview2_score(loc_f1, damage_f1s):
    f1_values = [v["f1"] if isinstance(v, dict) else v for v in damage_f1s.values()]
    if not f1_values:
        return 0.0

    f1_tensor = torch.tensor(f1_values)
    harmonic = len(f1_values) / torch.sum(1.0 / (f1_tensor + 1e-6))
    score = 0.3 * loc_f1 + 0.7 * harmonic.item()
    return score