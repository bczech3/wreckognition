import torch


def xview2_score(loc_f1, damage_f1s):
    f1_values = [v["f1"] if isinstance(v, dict) else v for v in damage_f1s.values()]
    if not f1_values:
        return 0.0

    f1_tensor = torch.tensor(f1_values)
    harmonic = len(f1_values) / torch.sum(1.0 / (f1_tensor + 1e-6))
    score = 0.3 * loc_f1 + 0.7 * harmonic.item()
    return score
