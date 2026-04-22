"""
Generate segmentation masks from xBD JSON polygon labels.

Converts WKT polygon annotations into pixel-level PNG masks for training.

Outputs two mask types per image:
  - *_pre_disaster_mask.png  : binary localization mask (0=bg, 1=building)
  - *_post_disaster_mask.png : damage classification mask (0=bg, 1=no-dmg, 2=minor, 3=major, 4=destroyed)

Usage:
    python scripts/generate_masks.py --data-dir /path/to/tier3
    python scripts/generate_masks.py --data-dir /path/to/tier1 --workers 8
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool
from PIL import Image, ImageDraw


DAMAGE_TO_VALUE = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
    "un-classified": 1,
}


def parse_wkt_polygon(wkt_str):
    coords_str = wkt_str.replace("POLYGON ((", "").replace("))", "")
    coords = []
    for pair in coords_str.split(", "):
        x, y = pair.strip().split(" ")
        coords.append((float(x), float(y)))
    return coords


def generate_mask_for_label(args):
    label_path, masks_dir = args
    fname = os.path.basename(label_path)

    is_post = "_post_disaster" in fname
    is_pre = "_pre_disaster" in fname
    if not (is_post or is_pre):
        return None

    mask_fname = fname.replace(".json", "_mask.png")
    mask_path = os.path.join(masks_dir, mask_fname)

    if os.path.exists(mask_path):
        return "skip"

    with open(label_path) as f:
        data = json.load(f)

    buildings = data.get("features", {}).get("xy", [])
    mask = Image.new("L", (1024, 1024), 0)
    draw = ImageDraw.Draw(mask)

    for bldg in buildings:
        props = bldg.get("properties", {})
        wkt = bldg.get("wkt", "")
        subtype = props.get("subtype", "un-classified")

        try:
            coords = parse_wkt_polygon(wkt)
        except Exception:
            continue

        if is_pre:
            draw.polygon(coords, fill=1)
        else:
            val = DAMAGE_TO_VALUE.get(subtype, 0)
            if val > 0:
                draw.polygon(coords, fill=val)

    mask.save(mask_path)
    return "ok"


def main():
    parser = argparse.ArgumentParser(description="Generate segmentation masks from xBD labels")
    parser.add_argument("--data-dir", required=True, help="Root data directory containing labels/")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    labels_dir = os.path.join(args.data_dir, "labels")
    masks_dir = os.path.join(args.data_dir, "masks")
    os.makedirs(masks_dir, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(labels_dir, "*.json")))
    print(f"Found {len(label_files):,} label files")
    print(f"Output: {masks_dir}/")

    tasks = [(lf, masks_dir) for lf in label_files]

    with Pool(args.workers) as pool:
        results = list(pool.imap_unordered(generate_mask_for_label, tasks, chunksize=50))

    generated = results.count("ok")
    skipped = results.count("skip")
    errors = len(results) - generated - skipped
    print(f"Generated: {generated:,}, Skipped (existing): {skipped:,}, Errors: {errors}")


if __name__ == "__main__":
    main()
