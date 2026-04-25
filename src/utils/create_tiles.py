import os
import cv2
import numpy as np
from tqdm import tqdm


def create_tiles(image_dir, mask_dir, output_dir, tile_size=512, density_threshold=0.125):
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
    
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    
    for mask_name in tqdm(mask_files):
        mask = cv2.imread(os.path.join(mask_dir, mask_name), cv2.IMREAD_GRAYSCALE)
        
        # Sliding window
        h, w = mask.shape
        for y in range(0, h, tile_size // 2): # Overlap by 50%
            for x in range(0, w, tile_size // 2):
                mask_crop = mask[y:y+tile_size, x:x+tile_size]
                
                # Check density
                if (np.sum(mask_crop > 0) / (tile_size * tile_size)) >= density_threshold:
                    # Save mask and corresponding pre/post images
                    # ... [Insert code to load and save matching images]
                    pass
                
                
create_tiles(image_dir='D:')