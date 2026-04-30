import torch


def xview2_score(loc_f1, damage_f1s):
    f1_values = [v["f1"] if isinstance(v, dict) else v for v in damage_f1s.values()]
    if not f1_values:
        return 0.0

    f1_tensor = torch.tensor(f1_values)
    harmonic = len(f1_values) / torch.sum(1.0 / (f1_tensor + 1e-6))
    score = 0.3 * loc_f1 + 0.7 * harmonic.item()
    return score


def damage_mean_f1(damage_f1s):
    # Training-signal alternative to xview2_score: the official harmonic mean
    # collapses to ~0 if any class F1 is 0, freezing the score at 0.3*loc_f1.
    f1_values = [v["f1"] if isinstance(v, dict) else v for v in damage_f1s.values()]
    if not f1_values:
        return 0.0
    return float(sum(f1_values) / len(f1_values))
