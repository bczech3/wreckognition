import os
import json
import pandas as pd
from sklearn.model_selection import KFold

def generate_detailed_folds(label_dirs, out_csv='folds.csv', num_folds=5):
    data = []
    
    if isinstance(label_dirs, str):
        label_dirs = [label_dirs]

    for label_dir in label_dirs:
        print(f"Scanning directory: {label_dir}")
        if not os.path.exists(label_dir):
            print(f"Warning: Path {label_dir} not found. Skipping...")
            continue
            
        json_files = [f for f in os.listdir(label_dir) if f.endswith('_post_disaster.json')]
        print(f"Found {len(json_files)} files in {label_dir}")
    
        for f in json_files:
            id_name = f.replace('_post_disaster.json', '')
            # We store the full path to the label to read it
            full_path = os.path.join(label_dir, f)
            
            with open(full_path, 'r') as j:
                content = json.load(j)
            
            subtypes = [feat['properties'].get('subtype', 'no-damage') 
                        for feat in content['features']['xy']]
            
            data.append({
                'id': id_name,
                'nondamage': 'no-damage' in subtypes or 'un-classified' in subtypes,
                'minor': 'minor-damage' in subtypes,
                'major': 'major-damage' in subtypes,
                'destroyed': 'destroyed' in subtypes,
                'empty': len(subtypes) == 0
            })

    # ensure there are more data points than number of folds for cross validation
    if len(data) < num_folds:
        print(f"Error: Only found {len(data)} total samples. Cannot create {num_folds} folds.")
        return

    df = pd.DataFrame(data)
    
    # shuffle and split
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    df['fold'] = -1
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(df)):
        df.loc[val_idx, 'fold'] = fold_idx
        
    df.to_csv(out_csv, index=False)
    print(f"Successfully saved {len(df)} IDs to {out_csv}")

# Paths to label directories
training_paths = [
    "D:/geotiffs/tier1/labels",
    "D:/geotiffs/tier3/labels"
]

generate_detailed_folds(training_paths)

# Run this for primary data folder (tier1)
# generate_detailed_folds("D:/test/labels")
# generate_detailed_folds('D:/geotiffs/tier1/labels')
# generate_detailed_folds('D:/geotiffs/tier3/labels') #tier3
# generate_detailed_folds('D:/geotiffs/hold/labels') #hold