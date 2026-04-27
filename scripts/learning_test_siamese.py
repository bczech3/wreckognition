"""Single-batch overfit test for DamageSwinSiamese.

Run from repo root:
    python scripts/learning_test_siamese.py
"""
import sys
import os
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
import matplotlib.pyplot as plt

from src.models.damage_swin_siamese import DamageSwinSiamese


DATA_ROOT = "/Users/dky/omscs/dl/group_prj/tier3"
CROP_SIZE = 256
NUM_CLASSES = 5
N_ITERS = 300
LOG_EVERY = 25
LR = 1e-3
IMAGES_DIR = REPO / "images"
IMAGES_DIR.mkdir(exist_ok=True)
OUTPUT_PLOT = IMAGES_DIR / "overfit_test_loss.png"

# from xview_two_stage.py
NORM_MEAN = np.array([0.3508, 0.3502, 0.2675], dtype=np.float32)
NORM_STD  = np.array([0.1167, 0.1057, 0.0959], dtype=np.float32)

CLASS_WEIGHTS = torch.tensor([0.1, 1.0, 5.0, 5.0, 5.0], dtype=torch.float32)

SCENE_IDS = [
    "joplin-tornado_00000000",
    "woolsey-fire_00000000",
    "nepal-flooding_00000000",
    "pinery-bushfire_00000000",
]


def load_sample(scene_id, crop_size):
    pre_path  = os.path.join(DATA_ROOT, "images", f"{scene_id}_pre_disaster.png")
    post_path = os.path.join(DATA_ROOT, "images", f"{scene_id}_post_disaster.png")
    mask_path = os.path.join(DATA_ROOT, "masks",  f"{scene_id}_post_disaster_mask.png")

    pre  = cv2.imread(pre_path)
    post = cv2.imread(post_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if pre is None or post is None or mask is None:
        raise FileNotFoundError(f"Missing files for {scene_id}")

    pre  = cv2.cvtColor(pre,  cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB)

    pre  = cv2.resize(pre,  (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    post = cv2.resize(post, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (crop_size, crop_size), interpolation=cv2.INTER_NEAREST)

    pre  = (pre.astype(np.float32)  / 255.0 - NORM_MEAN) / NORM_STD
    post = (post.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD

    pre  = torch.from_numpy(pre).permute(2, 0, 1).contiguous()
    post = torch.from_numpy(post).permute(2, 0, 1).contiguous()
    mask = torch.from_numpy(mask.astype(np.int64))

    return pre, post, mask


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("DamageSwinSiamese — Learning correctness tests")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Iterations: {N_ITERS}, lr: {LR}, batch size: {len(SCENE_IDS)}")
    print()

    print("[setup] Loading 4 xBD samples...")
    pres, posts, masks = [], [], []
    for scene_id in SCENE_IDS:
        p, q, m = load_sample(scene_id, CROP_SIZE)
        pres.append(p); posts.append(q); masks.append(m)

        unique, counts = np.unique(m.numpy(), return_counts=True)
        dist = {int(u): int(c) for u, c in zip(unique, counts)}
        total = sum(dist.values())
        cls_str = ", ".join(f"{k}:{100*v/total:.1f}%" for k, v in sorted(dist.items()))
        print(f"  {scene_id:<35} mask classes: {cls_str}")

    pre_b  = torch.stack(pres).to(device)
    post_b = torch.stack(posts).to(device)
    mask_b = torch.stack(masks).to(device)
    print(f"  batch shapes: pre {tuple(pre_b.shape)}, post {tuple(post_b.shape)}, "
          f"mask {tuple(mask_b.shape)}")
    print()

    print("[setup] Constructing DamageSwinSiamese with pretrained weights...")
    model = DamageSwinSiamese(
        pretrained=True, img_size=CROP_SIZE, num_classes=NUM_CLASSES
    ).to(device)
    model.train()
    print(f"  total params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print()

    print(f"[overfit] Training on the same 4 samples for {N_ITERS} iterations...")
    print(f"  {'iter':>5} | {'train_loss':>10} | {'pred class distribution on batch':>40}")
    print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*40}")

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    weights = CLASS_WEIGHTS.to(device)

    losses = []
    for i in range(N_ITERS):
        optimizer.zero_grad()
        logits = model(pre_b, post_b)
        loss = F.cross_entropy(logits, mask_b, weight=weights)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if i % LOG_EVERY == 0 or i == N_ITERS - 1:
            with torch.no_grad():
                preds = torch.argmax(logits, dim=1)
                unique, counts = torch.unique(preds, return_counts=True)
                dist = {int(u): int(c) for u, c in zip(unique.cpu(), counts.cpu())}
                total = sum(dist.values())
                dist_str = ", ".join(f"{k}:{100*v/total:.0f}%" for k, v in sorted(dist.items()))
            print(f"  {i:>5} | {loss.item():>10.4f} | {dist_str:>40}")

    final_loss = losses[-1]
    print()
    print(f"[result] Final loss: {final_loss:.4f}")
    print()

    if final_loss < 0.10:
        print("  PASS — overfit succeeded, architecture is sound.")
        verdict = "PASS"
    elif final_loss < 0.30:
        print("  PASS_SLOW — approaching zero but slowly, run more iters to confirm.")
        verdict = "PASS_SLOW"
    elif final_loss < 0.7:
        print("  WARN — plateaued above zero, possible bug in skip connections or fusion.")
        verdict = "WARN"
    else:
        print("  FAIL — loss did not converge, real architectural bug present.")
        verdict = "FAIL"

    print()
    print("[per-class] IoU on the overfit batch (should all be high after memorization)")
    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(pre_b, post_b), dim=1)
    class_names = ["background", "no-damage", "minor", "major", "destroyed"]
    for c in range(NUM_CLASSES):
        gt = (mask_b == c)
        pr = (preds == c)
        intersection = (gt & pr).sum().item()
        union = (gt | pr).sum().item()
        iou = intersection / max(union, 1)
        n_gt = gt.sum().item()
        if n_gt == 0:
            print(f"  class {c} ({class_names[c]:<12}): N/A (no gt pixels)")
        else:
            print(f"  class {c} ({class_names[c]:<12}): IoU={iou:.3f}  ({n_gt} gt px)")

    print()
    print("[identity] model(post, post) — expect mostly background/no-damage")
    with torch.no_grad():
        identity_preds = torch.argmax(model(post_b, post_b), dim=1)
        identity_preds_2 = torch.argmax(model(post_b, post_b), dim=1)
        unique, counts = torch.unique(identity_preds, return_counts=True)
        total = identity_preds.numel()
    for u, c in zip(unique.cpu(), counts.cpu()):
        u, c = int(u), int(c)
        print(f"  class {u} ({class_names[u]:<12}): {100*c/total:5.2f}%")
    print(f"  deterministic: {torch.equal(identity_preds, identity_preds_2)}")

    print()
    print(f"[plot] Saving loss curve to {OUTPUT_PLOT.relative_to(REPO)}")
    plt.figure(figsize=(8, 4))
    plt.plot(losses, linewidth=1)
    plt.axhline(0.1, color="green", linestyle="--", linewidth=0.7, label="0.10 (excellent)")
    plt.axhline(0.3, color="orange", linestyle="--", linewidth=0.7, label="0.30 (acceptable)")
    plt.axhline(0.7, color="red", linestyle="--", linewidth=0.7, label="0.70 (concerning)")
    plt.xlabel("Iteration")
    plt.ylabel("Cross-entropy loss")
    plt.title(f"DamageSwinSiamese single-batch overfit — final loss: {final_loss:.4f} ({verdict})")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=120)
    print(f"  saved")

    print()
    print("=" * 70)
    print(f"VERDICT: {verdict}")
    print("=" * 70)


if __name__ == "__main__":
    main()
