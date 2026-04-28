import os
import json
import re
import numpy as np
import cv2
from shapely import wkt
from shapely.geometry import mapping
from skimage.io import imread

DAMAGE_MAP = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4
}

def get_polygons_with_classes(json_path):
    """
    Extracts polygons and their associated damage classification.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    polygons_and_classes = []
    for feat in data['features']['xy']:
        feat_shape = wkt.loads(feat['wkt'])
        coords = np.array(list(mapping(feat_shape)['coordinates'][0]), np.int32)
        
        # Extract damage label
        damage_label = feat['properties'].get('subtype', 'no-damage')
        class_val = DAMAGE_MAP.get(damage_label, 1)
        
        polygons_and_classes.append((coords, class_val))
    return polygons_and_classes

def create_multiclass_mask(image_path, polys_with_classes):
    """
    Creates a single channel mask where pixel values correspond to damage levels.
    """
    img = imread(image_path)
    h, w = img.shape[:2]
    # Use uint8 for 0-255 range
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Draw each polygon with its specific class value
    for poly, class_val in polys_with_classes:
        cv2.fillPoly(mask, [poly], (class_val))
        
    return mask

# Usage
if __name__ == "__main__":
    img_dir = "D:/tier3/tier3/images/"
    json_dir = "D:/tier3/tier3/labels/"
    
    output_dir = "D:/tier3/tier3/masks"
    os.makedirs(output_dir, exist_ok=True)
    
    for img_filename in os.listdir(img_dir):
        img_path = os.path.join(img_dir, img_filename)
        json_filename = img_filename.replace(".png", ".json")
        json_path = os.path.join(json_dir, json_filename)
        
        if not os.path.exists(json_path):
            print(f"Warning: JSON file not found for {img_filename}, skipping.")
            continue
    
        polygons_with_classes = get_polygons_with_classes(json_path)
        mask = create_multiclass_mask(img_path, polygons_with_classes)
        
        save_path = os.path.join(output_dir, img_filename)
        
        # as a precaution
        if "images" not in save_path:
            cv2.imwrite(save_path, mask)
            print(f'Processed: {img_filename}')
        else: 
            print(f'WARNING: "images" in save_path: {save_path}')
        