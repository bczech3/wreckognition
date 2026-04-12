# Data Directory

This directory is intended for local data and should remain out of version control except for lightweight docs like this file.

Store the preprocessed/organized xBD/xView2 data here.

Data comes from https://xview2.org/download-links
Training data consists of images and target masks from tier1 and tier3 folders.
Models should be evaluated on the hold folder (holdout set).

Here are the steps to obtain organized data:
1. Go to URL specified above, download parts 1 through 6
2. Verify file integrity for each downloaded part by using the following command:
    shasum -a 1 FILENAME
3. Merge all .tgz files into one file:
    cat xview2_geotiff.tgz.part-a? > xview2_geotiff.tgz
4. Create destination folder with all data:
    mkdir geotiffs
5. Extract contents of folder into geotiffs folder:
    tar -xvzf xview2_geotiff.tgz -C geotiffs

Training data:
1. Combine training data by moving Tier1 and Tier3 images and targets (masks) into a single directory (train)
    mkdir -p train/images train/masks
    mv tier1/images/* train/images/
    mv tier3/images/* train/images/
    mv tier1/targets/* train/masks/
    mv tier3/targets/* train/masks/
2. Create tarball for transfer on local machine
    tar -cvf train.tar /d/xView2/train
3. Send the tarball on local machine, unpack on cluster (from data folder)
    scp train.tar dsmith728@login-ice.pace.gatech.edu:~/scratch/wreckognition/data/
    tar -xvf train.tar
