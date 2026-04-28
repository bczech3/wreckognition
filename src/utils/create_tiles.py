import os
import cv2
import numpy as np
from tqdm import tqdm

def create_tiles(image_dir, mask_dir, output_dir, tile_size=512, building_threshold=0.1):
    img_output_dir = os.path.join(output_dir, 'cropped_images')
    mask_output_dir = os.path.join(output_dir, 'cropped_masks')
    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(mask_output_dir, exist_ok=True)
    
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    
    for mask_name in tqdm(mask_files):
        mask_path = os.path.join(mask_dir, mask_name)
        img_path = os.path.join(image_dir, mask_name)
        
        # Verify image and mask exists
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
            
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        img = cv2.imread(img_path)
        
        h, w = mask.shape
        # Sliding window 
        for y in range(0, h - tile_size + 1, tile_size): # No overlap for standard grid
            for x in range(0, w - tile_size + 1, tile_size):
                
                mask_crop = mask[y:y+tile_size, x:x+tile_size]
                # map pixel values of 255 to 0 (unclassified to background)
                mask_crop[mask_crop==255] = 0
                
                # Calculate building pixels (anything > 0) vs background
                building_pixels = np.count_nonzero(mask_crop > 0)
                total_pixels = tile_size * tile_size
                
                # Check threshold: building / total >= 0.1
                if (building_pixels / total_pixels) >= building_threshold:
                    img_crop = img[y:y+tile_size, x:x+tile_size]
                    
                    # Generate unique filename for the crop
                    base_name = os.path.splitext(mask_name)[0]
                    crop_name = f"{base_name}_y{y}_x{x}.png"
                    
                    cv2.imwrite(os.path.join(img_output_dir, crop_name), img_crop)
                    cv2.imwrite(os.path.join(mask_output_dir, crop_name), mask_crop)

# Execution
if __name__ == "__main__":
    create_tiles(
        image_dir='D:/tier3/tier3/images', 
        mask_dir='D:/tier3/tier3/masks', 
        output_dir='D:/tier3/tier3'
    )