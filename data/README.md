# Data Directory

This directory is intended for local data and should remain out of version control except for lightweight docs like this file.

Store the preprocessed/organized xBD/xView2 data here.

Data comes from https://xview2.org/download-links
Training data consists of images and target masks from tier1 and tier3 folders.
Models should be evaluated on the hold folder (holdout set).

Here are the steps to obtain the full dataset that's organized and ready for training:
1. Go to URL specified above, download parts 1 through 6
2. Verify file integrity for each downloaded part by using the following command:
    shasum -a 1 FILENAME
3. Merge all .tgz files into one file:
    cat xview2_geotiff.tgz.part-a? > xview2_geotiff.tgz
4. Create destination folder with all data:
    mkdir geotiffs
5. Extract contents of folder into geotiffs folder:
    tar -xvzf xview2_geotiff.tgz -C geotiffs
6. Combine training data by moving Tier1 and Tier3 images and targets (masks) into a single directory (train)
    mkdir -p train/images train/masks
    mv tier1/images/* train/images/
    mv tier3/images/* train/images/
    mv tier1/targets/* train/masks/
    mv tier3/targets/* train/masks/

Here are the steps to obtain the 512x512 crops on the Additional Tier3 dataset:
1. Go to URL specified above, download the additional Tier3 training data (~17.3 GB)
2. Edit directories based on stored location of tier 3 data inside create_masks.py file.
Run create_masks.py to create masked .png images based on the json labels
3. Edit directories based on stored location of data locations inside create_tiles.py file. 
Run create_tiles.py to produce 512x512 crops that meet the 1:10 building-to-background ratio

12,738 files in masks -> 3,100 cropped images/cropped masks.

Inference uses the challenge test set. Simply download the challenge test set (~2.6 GB).