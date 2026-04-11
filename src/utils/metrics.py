import torch

# Calculate weightd F1 score
def get_metrics(preds, targets, threshold=0.5):
    """
    preds: (B, 5, H, W) - Logits
    targets: (B, 5, H, W) - Ground Truth
    """
    # Localization logits -> probability distribution. apply threshold
    local_preds = (torch.sigmoid(preds[:, 4, :, :]) > threshold).float()
    local_targets = targets[:, 4, :, :].float()
    
    # Localization IoU and F1 Score
    intersection = (local_preds * local_targets).sum()
    union = local_preds.sum() + local_targets.sum() - intersection
    IoU = intersection/(union + 1e-6)
    
    true_pos = intersection
    false_pos = ((local_preds == 1) & (local_targets == 0)).sum()
    false_neg = ((local_preds == 0) & (local_targets == 1)).sum()
    f1_local = (2 * true_pos) / (2 * true_pos + false_pos + false_neg + 1e-6)
    
    # Damage F1
    damage_preds = torch.argmax(preds[:, 0:4, :, :], dim=1)
    damage_targets = torch.argmax(targets[:, 0:4, :, :], dim=1)
    
    # mask out non-buildings
    building_mask = local_targets == 1
    
    f1_damages = []
    
    # loop over classes
    for cls in range(4): # 0: No-Damage, 1: Minor, 2: Major, 3: Destroyed
        cls_preds = (damage_preds == cls) & building_mask
        cls_targets = (damage_targets == cls) & building_mask
        
        tp_dmg = (cls_preds & cls_targets).sum()
        fp_dmg = (cls_preds & (~cls_targets)).sum()
        fn_dmg = ((~cls_preds) & cls_targets).sum()
        
        f1_dmg = (2 * tp_dmg) / (2 * tp_dmg + fp_dmg + fn_dmg + 1e-6)
        f1_damages.append(f1_dmg)
        
    # Harmonic mean for damage F1 
    # f1_dmg_avg = torch.stack(f1_damages).mean() #arithmetic mean
    f1_dmg_harmonic = len(f1_damages) / torch.sum(1.0 / torch.stack(f1_damages) + 1e-6)
    
    # Total xView2 Score
    total_score = 0.3 * f1_local + 0.7 * f1_dmg_harmonic
    
    return {
        "IoU": IoU.item(),
        "f1_local": f1_local.item(),
        "f1_dmg": f1_dmg_harmonic.item(),
        "xview_score": total_score.item()
    }