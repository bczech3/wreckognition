import os
import re
import json
import argparse
import pandas as pd
from sklearn.model_selection import StratifiedKFold


# tile IDs look like: "joplin-tornado_00000000" → disaster="joplin-tornado"
DISASTER_RE = re.compile(r"^(.+)_\d+$")


def disaster_of(tile_id):
    m = DISASTER_RE.match(tile_id)
    return m.group(1) if m else tile_id


def generate_folds(label_dirs, out_csv="folds.csv", num_folds=5):
    if isinstance(label_dirs, str):
        label_dirs = [label_dirs]

    data = []
    for label_dir in label_dirs:
        if not os.path.exists(label_dir):
            print(f"Warning: {label_dir} not found, skipping")
            continue

        json_files = [f for f in os.listdir(label_dir) if f.endswith("_post_disaster.json")]
        print(f"Found {len(json_files)} post-disaster labels in {label_dir}")

        for f in json_files:
            tile_id = f.replace("_post_disaster.json", "")
            full_path = os.path.join(label_dir, f)

            with open(full_path, "r") as j:
                content = json.load(j)

            subtypes = [feat["properties"].get("subtype", "no-damage")
                        for feat in content["features"]["xy"]]

            data.append({
                "id": tile_id,
                "disaster": disaster_of(tile_id),
                "nondamage": "no-damage" in subtypes or "un-classified" in subtypes,
                "minor": "minor-damage" in subtypes,
                "major": "major-damage" in subtypes,
                "destroyed": "destroyed" in subtypes,
                "empty": len(subtypes) == 0,
            })

    if len(data) < num_folds:
        print(f"Error: only {len(data)} samples, need at least {num_folds}")
        return

    df = pd.DataFrame(data)
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["disaster"])):
        df.loc[val_idx, "fold"] = fold_idx

    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} IDs with {num_folds} folds (stratified by disaster) to {out_csv}")

    # Print per-fold disaster distribution to confirm stratification worked
    print("\nPer-fold disaster counts (rows=disaster, cols=fold):")
    pivot = df.pivot_table(index="disaster", columns="fold", values="id",
                           aggfunc="count", fill_value=0)
    pivot["TOTAL"] = pivot.sum(axis=1)
    print(pivot.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate stratified folds for xBD data")
    parser.add_argument("--data-dir", nargs="+", required=True, help="Label directories")
    parser.add_argument("--output", default="folds.csv", help="Output CSV path")
    parser.add_argument("--num-folds", type=int, default=5)
    args = parser.parse_args()

    generate_folds(args.data_dir, args.output, args.num_folds)
