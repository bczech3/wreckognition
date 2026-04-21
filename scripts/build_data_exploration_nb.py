"""Build notebooks/data_exploration.ipynb — xBD dataset EDA for teammates."""
import json
from pathlib import Path

NB_PATH = Path(__file__).parent.parent / "notebooks" / "data_exploration.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


cells = []

cells.append(md("## 1. Setup"))

cells.append(code("""\
import os, glob, re, cv2, json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap

TIER3 = Path("/Users/dky/omscs/dl/group_prj/tier3")
TRAIN = Path("/Users/dky/omscs/dl/group_prj/train")
HOLD  = Path("/Users/dky/omscs/dl/group_prj/geotiffs/hold")

CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_COLORS = ["black", "green", "yellow", "orange", "red"]
DAMAGE_CMAP = ListedColormap(CLASS_COLORS)

def disaster_of(path):
    # Filename looks like: joplin-tornado_00000000_post_disaster.png
    return Path(path).stem.split("_")[0]

print("Paths:")
for name, p in [("TIER3", TIER3), ("TRAIN", TRAIN), ("HOLD", HOLD)]:
    print(f"  {name}: exists={p.exists()}  path={p}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 2. Dataset inventory

How many tiles per split, how many pre/post pairs, and are they properly paired?
"""))

cells.append(code("""\
def inventory(root, mask_dir="masks", mask_suffix="_mask.png"):
    images = sorted(glob.glob(str(root / "images" / "*.png")))
    labels = sorted(glob.glob(str(root / "labels" / "*.json")))
    masks  = sorted(glob.glob(str(root / mask_dir / f"*{mask_suffix}"))) if (root / mask_dir).exists() else []
    pre  = [p for p in images if "_pre_disaster"  in p]
    post = [p for p in images if "_post_disaster" in p]
    pre_ids  = {Path(p).stem.replace("_pre_disaster",  "") for p in pre}
    post_ids = {Path(p).stem.replace("_post_disaster", "") for p in post}
    unpaired = pre_ids.symmetric_difference(post_ids)
    return {
        "images": len(images), "labels": len(labels), "masks": len(masks),
        "pre": len(pre), "post": len(post), "unpaired": len(unpaired),
        "disasters": sorted({disaster_of(p) for p in pre}),
    }

inv = {
    "tier3": inventory(TIER3),
    "train": inventory(TRAIN, mask_dir="targets", mask_suffix="_target.png"),
    "hold":  inventory(HOLD),
}

print(f"{'Split':<8} {'images':>8} {'labels':>8} {'masks':>8} {'pre':>6} {'post':>6} {'unpaired':>9} {'disasters':>10}")
print("-" * 72)
for split, d in inv.items():
    print(f"{split:<8} {d['images']:>8} {d['labels']:>8} {d['masks']:>8} {d['pre']:>6} {d['post']:>6} {d['unpaired']:>9} {len(d['disasters']):>10}")
print()
print("Disasters by split:")
for split, d in inv.items():
    print(f"  {split}: {d['disasters']}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 3. Per-disaster tile counts (tier3)

Which disasters dominate? A skewed distribution means a random train/val split could accidentally put 80% of one disaster in val — that's why our `folds.csv` is stratified by disaster.
"""))

cells.append(code("""\
tier3_post_images = sorted(glob.glob(str(TIER3 / "images" / "*_post_disaster.png")))
disaster_counts = Counter(disaster_of(p) for p in tier3_post_images)

sorted_disasters = disaster_counts.most_common()

fig, ax = plt.subplots(figsize=(11, 4))
names = [d for d, _ in sorted_disasters]
counts = [c for _, c in sorted_disasters]
bars = ax.bar(names, counts, color='steelblue')
ax.set_ylabel("Tiles (post-disaster)")
ax.set_title(f"Tier3 — tiles per disaster (total {sum(counts)})")
ax.tick_params(axis='x', rotation=45)
for bar, c in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, str(c),
            ha='center', fontsize=8)
plt.tight_layout()
plt.show()

print(f"Max/min disaster size ratio: {max(counts) / min(counts):.1f}x")
print(f"Top-3 disasters are {100 * sum(counts[:3]) / sum(counts):.1f}% of the data")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 4. Image properties

Sample 50 random tiles and confirm the assumptions: all 1024×1024, all 3-channel RGB, all uint8.
Also peek at pixel-intensity stats to catch outlier tiles (extreme darkness/brightness, cloud cover, etc.).
"""))

cells.append(code("""\
rng = np.random.default_rng(42)
sample_paths = rng.choice(tier3_post_images, size=50, replace=False)

shapes, dtypes, means, stds = [], [], [], []
for p in sample_paths:
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    shapes.append(img.shape)
    dtypes.append(img.dtype)
    means.append(img.mean())
    stds.append(img.std())

shape_counter = Counter(shapes)
dtype_counter = Counter(str(d) for d in dtypes)

print("Shape distribution across 50 sampled tiles:")
for s, c in shape_counter.items():
    print(f"  {s}: {c}")
print(f"\\nDtype distribution: {dict(dtype_counter)}")
print(f"\\nPer-tile mean intensity: min={min(means):.1f}  median={np.median(means):.1f}  max={max(means):.1f}")
print(f"Per-tile std intensity:  min={min(stds):.1f}  median={np.median(stds):.1f}  max={max(stds):.1f}")

if min(means) < 30:
    print(f"\\n⚠ Found very dark tile (mean < 30) — may be cloud/shadow")
if max(means) > 220:
    print(f"⚠ Found very bright tile (mean > 220) — may be overexposed")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 5. Pixel-class distribution (tier3 post-disaster masks)

**This is the headline finding.** We scan every post-disaster mask in tier3 and count pixels per class.
Expect to see background dominate by >100×, with the minor/major/destroyed classes being tiny slivers.

This is why vanilla cross-entropy fails on this task and why we need class-weighted CE, Dice, or Focal loss.
"""))

cells.append(code("""\
tier3_post_masks = sorted(glob.glob(str(TIER3 / "masks" / "*_post_disaster_mask.png")))
print(f"Scanning {len(tier3_post_masks)} post-disaster masks in tier3...")

class_totals = np.zeros(5, dtype=np.int64)
per_tile_class_counts = []

for i, mp in enumerate(tier3_post_masks):
    m = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
    counts = np.bincount(m.ravel(), minlength=5)[:5]
    class_totals += counts
    per_tile_class_counts.append(counts)
    if (i + 1) % 1000 == 0:
        print(f"  processed {i+1}/{len(tier3_post_masks)}")

per_tile_class_counts = np.stack(per_tile_class_counts)
total_pixels = class_totals.sum()

print(f"\\nTotal pixels scanned: {total_pixels:,}")
print(f"{'Class':<16} {'Pixels':>14} {'Fraction':>10}")
for i, name in enumerate(CLASS_NAMES):
    frac = class_totals[i] / total_pixels
    print(f"{name:<16} {class_totals[i]:>14,} {100*frac:>9.4f}%")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(CLASS_NAMES, class_totals, color=CLASS_COLORS, edgecolor='black')
axes[0].set_ylabel("Pixel count")
axes[0].set_title("Pixel class distribution (linear)")
axes[0].tick_params(axis='x', rotation=20)

axes[1].bar(CLASS_NAMES, class_totals, color=CLASS_COLORS, edgecolor='black')
axes[1].set_yscale('log')
axes[1].set_ylabel("Pixel count (log scale)")
axes[1].set_title("Pixel class distribution (log) — damage classes visible")
axes[1].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.show()

damage_ratio = class_totals[1] / class_totals[2:].min()
print(f"\\nMost-common to rarest damage class imbalance: {damage_ratio:.0f}×")
print(f"Background to rarest class:                     {class_totals[0] / class_totals[2:].min():.0f}×")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 6. Per-disaster × per-class heatmap

Which disasters contribute which damage classes? This helps us understand *why* certain classes are rare — are they rare everywhere, or concentrated in one disaster?
"""))

cells.append(code("""\
disaster_class_totals = defaultdict(lambda: np.zeros(5, dtype=np.int64))
for mp, counts in zip(tier3_post_masks, per_tile_class_counts):
    disaster_class_totals[disaster_of(mp)] += counts

disasters = sorted(disaster_class_totals.keys())
matrix = np.stack([disaster_class_totals[d] for d in disasters])

row_normed = matrix / matrix.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(14, max(4, 0.35 * len(disasters))))

im0 = axes[0].imshow(np.log10(matrix + 1), aspect='auto', cmap='viridis')
axes[0].set_yticks(range(len(disasters)))
axes[0].set_yticklabels(disasters)
axes[0].set_xticks(range(5))
axes[0].set_xticklabels(CLASS_NAMES, rotation=20)
axes[0].set_title("log10(pixel count) per disaster × class")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(row_normed, aspect='auto', cmap='magma', vmin=0, vmax=1)
axes[1].set_yticks(range(len(disasters)))
axes[1].set_yticklabels(disasters)
axes[1].set_xticks(range(5))
axes[1].set_xticklabels(CLASS_NAMES, rotation=20)
axes[1].set_title("Row-normalized: fraction of each disaster's pixels")
plt.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show()

print("Key observation: look at the right heatmap — which disasters have a meaningful 'destroyed' fraction?")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 7. Per-tile balance — how much damage does each tile actually contain?

A tile with zero building pixels provides no useful damage-classification signal.
A tile with 100% background provides no localization signal either.

What fraction of tiles are "mostly empty"? What fraction have meaningful damage?
"""))

cells.append(code("""\
building_frac = per_tile_class_counts[:, 1:].sum(axis=1) / per_tile_class_counts.sum(axis=1)

damaged_frac = per_tile_class_counts[:, 2:].sum(axis=1) / (per_tile_class_counts[:, 1:].sum(axis=1) + 1e-9)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(building_frac, bins=50, color='steelblue', edgecolor='black')
axes[0].set_xlabel("Fraction of tile pixels that are buildings (any class)")
axes[0].set_ylabel("Tile count")
axes[0].set_title(f"Building coverage per tile\\nmedian={np.median(building_frac):.3f}")
axes[0].set_yscale('log')

axes[1].hist(damaged_frac, bins=50, color='tomato', edgecolor='black')
axes[1].set_xlabel("Fraction of buildings with any damage (minor+major+destroyed)")
axes[1].set_ylabel("Tile count")
axes[1].set_title(f"Damage severity per tile (of buildings present)\\nmedian={np.median(damaged_frac[building_frac > 0.001]):.3f}")
axes[1].set_yscale('log')

plt.tight_layout()
plt.show()

n_zero_buildings = (per_tile_class_counts[:, 1:].sum(axis=1) == 0).sum()
n_mostly_empty   = (building_frac < 0.01).sum()
n_no_damage      = (per_tile_class_counts[:, 2:].sum(axis=1) == 0).sum()
n_any_destroyed  = (per_tile_class_counts[:, 4] > 0).sum()
total = len(per_tile_class_counts)

print(f"Tiles with:")
print(f"  ZERO buildings:        {n_zero_buildings:>5} ({100*n_zero_buildings/total:.1f}%)")
print(f"  <1% building coverage: {n_mostly_empty:>5} ({100*n_mostly_empty/total:.1f}%)")
print(f"  zero damage:           {n_no_damage:>5} ({100*n_no_damage/total:.1f}%)")
print(f"  ANY destroyed pixels:  {n_any_destroyed:>5} ({100*n_any_destroyed/total:.1f}%)")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 8. Building connected-component size distribution

Are buildings mostly tiny (<100 px) or large (>10k px)? This affects:
- Augmentation: if buildings are tiny, random crops can easily remove all of them
- Loss: tiny buildings are disproportionately hurt by Dice loss (small objects contribute less to the numerator)

Sampled on 300 random post-disaster masks (full scan would be slow).
"""))

cells.append(code("""\
rng = np.random.default_rng(42)
sample_masks = rng.choice(tier3_post_masks, size=300, replace=False)

building_sizes = []
for mp in sample_masks:
    m = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
    binary = (m > 0).astype(np.uint8)
    n_comps, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    building_sizes.extend(sizes.tolist())

building_sizes = np.array(building_sizes)
print(f"Sampled {len(building_sizes):,} building components from 300 tiles")
print(f"Size percentiles (pixels):")
for p in [1, 10, 25, 50, 75, 90, 99]:
    print(f"  p{p:<3}: {np.percentile(building_sizes, p):>8.0f}")
print(f"  min:  {building_sizes.min()}")
print(f"  max:  {building_sizes.max()}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(np.log10(building_sizes + 1), bins=60, color='steelblue', edgecolor='black')
ax.set_xlabel("log10(building component size in pixels)")
ax.set_ylabel("Component count")
ax.set_title(f"Building size distribution — {len(building_sizes):,} components from 300 tiles")
for val, label in [(1, '10px'), (2, '100px'), (3, '1000px'), (4, '10000px')]:
    ax.axvline(val, color='red', linestyle='--', alpha=0.3)
    ax.text(val, ax.get_ylim()[1] * 0.9, label, rotation=90, color='red', fontsize=9, alpha=0.6)
plt.tight_layout()
plt.show()
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 9. Outliers — tiles worth filtering or inspecting

These could hurt training (empty tiles add no signal, all-destroyed tiles are unusual). Surface them for manual review.
"""))

cells.append(code("""\
mask_paths_arr = np.array(tier3_post_masks)

zero_bldg_idx = np.where(per_tile_class_counts[:, 1:].sum(axis=1) == 0)[0]
destroyed_dominant_idx = np.where(
    (per_tile_class_counts[:, 4] > 0) &
    (per_tile_class_counts[:, 4] > per_tile_class_counts[:, 1:4].sum(axis=1) * 2)
)[0]
tiny_bldg_idx = np.where(
    (per_tile_class_counts[:, 1:].sum(axis=1) > 0) &
    (per_tile_class_counts[:, 1:].sum(axis=1) < 500)
)[0]

print(f"Zero-building tiles:                {len(zero_bldg_idx):>5}")
print(f"Destroyed-dominant tiles:           {len(destroyed_dominant_idx):>5}")
print(f"Very small building tiles (<500px): {len(tiny_bldg_idx):>5}")

def show_tile_triptych(mask_path, title, ax_row):
    pre  = cv2.imread(str(mask_path).replace("_post_disaster_mask.png", "_pre_disaster.png").replace("masks", "images"))
    post = cv2.imread(str(mask_path).replace("_mask.png", ".png").replace("masks", "images"))
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    for ax, img, sub in zip(ax_row, [pre, post, mask], ["pre", "post", "mask"]):
        if img is None:
            ax.set_title(f"{sub} (missing)")
            ax.axis('off'); continue
        if sub == "mask":
            ax.imshow(img, cmap=DAMAGE_CMAP, vmin=0, vmax=4)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title} — {sub}")
        ax.axis('off')

outlier_groups = [
    ("zero-building",    zero_bldg_idx[:2]),
    ("destroyed-heavy",  destroyed_dominant_idx[:2]),
    ("tiny-building",    tiny_bldg_idx[:2]),
]

rows_with_examples = [(label, idxs) for label, idxs in outlier_groups if len(idxs) > 0]
if rows_with_examples:
    n_rows = sum(len(idxs) for _, idxs in rows_with_examples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    row_i = 0
    for label, idxs in rows_with_examples:
        for idx in idxs:
            show_tile_triptych(mask_paths_arr[idx], label, axes[row_i])
            row_i += 1
    plt.tight_layout()
    plt.show()
else:
    print("No outlier examples to show.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 10. Visual samples — one tile per disaster type

Build a mental model of what each disaster looks like. Notice the visual signature differences:
- **Hurricanes** (florence, harvey, matthew, michael): flooding, wind-scattered debris, mostly "major" damage class
- **Tornadoes** (joplin, moore, tuscaloosa): concentrated destruction along a path
- **Wildfires** (pinery-bushfire, santa-rosa, woolsey): burned footprints, mostly "destroyed" class
- **Volcanoes** (guatemala): ash/lava cover
"""))

cells.append(code("""\
best_per_disaster = {}
for idx, (mp, counts) in enumerate(zip(tier3_post_masks, per_tile_class_counts)):
    d = disaster_of(mp)
    damage = counts[2:].sum()
    if d not in best_per_disaster or damage > best_per_disaster[d][1]:
        best_per_disaster[d] = (idx, damage)

disasters_sorted = sorted(best_per_disaster.keys())
n = len(disasters_sorted)
fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n))
if n == 1:
    axes = axes[None, :]

for row, d in enumerate(disasters_sorted):
    idx = best_per_disaster[d][0]
    mp = mask_paths_arr[idx]
    pre_img_path  = str(mp).replace("_post_disaster_mask.png", "_pre_disaster.png").replace("masks", "images")
    post_img_path = str(mp).replace("_mask.png", ".png").replace("masks", "images")
    pre = cv2.imread(pre_img_path)
    post = cv2.imread(post_img_path)
    mask = cv2.imread(mp, cv2.IMREAD_UNCHANGED)

    axes[row, 0].imshow(cv2.cvtColor(pre, cv2.COLOR_BGR2RGB))
    axes[row, 0].set_title(f"{d}\\npre-disaster")
    axes[row, 0].axis('off')
    axes[row, 1].imshow(cv2.cvtColor(post, cv2.COLOR_BGR2RGB))
    axes[row, 1].set_title("post-disaster")
    axes[row, 1].axis('off')
    axes[row, 2].imshow(mask, cmap=DAMAGE_CMAP, vmin=0, vmax=4)
    axes[row, 2].set_title("damage mask")
    axes[row, 2].axis('off')

plt.tight_layout()
plt.show()
print("(mask legend: black=bg, green=no-damage, yellow=minor, orange=major, red=destroyed)")
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 11. Implications for training

Given what we just saw, here's what the data tells us about *how* to train:

### Loss function
- **Never use vanilla cross-entropy.** Background dominates by 100×+, so unweighted CE will learn to predict background everywhere and call it a day.
- **Class-weighted CE** with weights `[0.1, 1.0, 5.0, 5.0, 5.0]` is a reasonable starting point — upweight the 3 rare damage classes.
- **Dice loss** is scale-invariant to class frequency and should help the rare classes further.
- **Focal loss (γ=2)** down-weights easy (already-correct) pixels, which is most of the background. Try it.
- **CE + Dice combined** is the standard Kaggle-winning recipe.

### Sampling
- A non-trivial fraction of tiles have **zero buildings or zero damage** (see §7). Random sampling wastes effort on them.
- Consider **weighted sampling** that up-samples tiles with destroyed pixels (they're rarest in the per-tile sense, not just pixel sense).

### Cross-validation
- **Stratify by disaster.** A random 80/20 split could put 80% of one disaster in val (see §3).
- Our `folds.csv` is pre-stratified — use it.

### Augmentation
- Building components range from **<10 px** to **>10k px** (see §8). Be careful with random cropping at 512×512 — tiny buildings can disappear entirely.
- Color jitter should be mild — satellite imagery has meaningful absolute color (vegetation health, water vs land), unlike ImageNet.
- H/V flip and 90° rotation are free wins (satellite imagery has no "up").

### Evaluation
- **Do not use overall accuracy** — it'll be ~98% regardless because of background dominance.
- Use per-class F1 and the harmonic mean (our `xview2_score`).
- Report per-disaster F1 breakdown too — some disasters are much harder than others.
"""))

# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 12. Where to dig deeper

Questions this notebook didn't answer but could, with a bit more code:

| Question | How to answer |
|---|---|
| Per-building damage histogram (is the "minor" class underrepresented because minor damage doesn't exist or because annotators rounded to no-damage?) | Parse the JSON polygon labels with per-building `subtype` field |
| Pre/post image registration quality — are they pixel-aligned? | Overlay edge maps from pre and post; compute SSIM |
| Per-disaster image statistics — does the "average" bushfire tile look different from the "average" hurricane tile? | Compute mean/std per disaster and compare |
| Cross-disaster generalization — if we train on everything except pinery-bushfire, does the model generalize to it? | Leave-one-disaster-out CV |
| Building density per tile — sparse rural vs dense urban — does the model fail more on one? | Count components per tile + visualize |
| Temporal lag — post images are taken X days after disaster — does longer lag mean clearer damage? | Parse acquisition dates from JSON metadata |

These are all good follow-up notebooks for whoever takes Track C (analysis).
"""))

# Build the notebook
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(nb, indent=1))
print(f"Wrote {NB_PATH}")
print(f"Cells: {len(cells)} ({sum(1 for c in cells if c['cell_type']=='code')} code, {sum(1 for c in cells if c['cell_type']=='markdown')} md)")
