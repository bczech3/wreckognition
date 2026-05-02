# Localizer Experiments

This README explains the experiment platform in `localizer_experiments.ipynb`.

## Goal

This notebook studies localization with a SWIN-UNet architecture, consisting of a Swin encoder and CNN decoder. The goal of the localizer is to perform binary segmentation to be able to distinguish building pixels from background pixels. Previous experiments yielded low validation f1 scores on the full training set ($<0.1$). However, the full training set has heavy class imbalance ($98.2\% background pixels$). This notebook explores using a more-balanced training dataset, acquired through additional preprocessing on the Tier3 dataset. After training, we explore how well the model generalizes to the challenge test set. 

## Preprocessing
`create_masks.py`: Creates targets/masks based on the tier3 images and labels (json files). <br>
`create_tiles.py`: Divides the 1024x1024 image into four non-overlapping 512x512 quadrants. Only keeps the quadrants that meet the building threshold of 10\%.


Here are the steps to obtain the 512x512 crops on the Additional Tier3 dataset:
Data: https://xview2.org/download-links
1. Go to URL specified above, download the additional Tier3 training data (~17.3 GB)
2. Edit directories based on stored location of tier 3 data inside create_masks.py file.
Run create_masks.py to create masked .png images based on the json labels
3. Edit directories based on stored data locations inside create_tiles.py file. 
Run create_tiles.py to produce 512x512 crops that meet the 10% building percentage.
4. Download the challenge test set (\~2.6 GB) for inference.

12,738 files in masks -> 3,100 cropped images/cropped masks. 

After preprocessing, the dataset contained \~18% building pixels. The challenge test set contains \~6% building pixels.

The images undergo augmentation (normalization, flips, rotations, etc) and are divided into batches before they're fed into the model architecture.

## Swin Forward Pass

The input shape to our forward pass is: <br>
`[B, 3, H, W]`

We used the ```swin_tiny_patch4_window7_224``` pretrained model. The high resolution input flowed through the swin architecture, producing downsampled, multi feature outputs. These outputs were upsampled through a CNN architecture using the encoder feature maps through skip connections.

The output channels after data flows through the architecture is: <br>
`[B, 1, H, W]`

## Loss
This notebook uses a combined loss. I used $\alpha=0.5$, evenly weighing Binary Cross Entropy and Dice loss functions. I used `POS_WEIGHT = 10.0` to more heavily weigh building pixel classification for BCE due to the imbalance. Theoretically, this results in higher recall since the model would produce less false negatives due to the heavier weighing. In a two-stage pipeline, output masks produced from a localizer would be used by the damage classifier in order to know what pixels are buildings, thus knowing which pixels to assess damage on. In this case, a higher recall would be preferred over higher precision because a higher precision would result in buildings pixels being classified as background, making the damage classifiers job more difficult.

$$\text{CombinedLoss} = \alpha \text{BCE} + (1-\alpha)\text{DICE}$$

Intuition:
- Precision- Of all predicted building pixels, how many of them were actually buildings?
- Recall- Of all actual building pixels, how many did we correctly identify?

## Metrics
After training and validation, the model was evaluated to see how it generalizes to the uncropped, 1024x1024 test set. This involves partitioning the 1024x1024 test image inputs into four 512x512 images, normalizing them with ImageNet weights (swin encoder weights were initialized with these weights). The model evaluates all four images, and results are combined to obtain our metrics.

This notebook reports:
- validation loss
- f1 score
- accuracy
- precision
- recall
- confusion matrix

Saved artifacts:
- `config.json`: hyperparameters and data settings
- `history.csv`: epoch-by-epoch metrics
- `summary.json`: best/final metrics
- `training_curves.png`: 
- `best_model.pt`: best model saved, if enabled
- `best_confusion_matrix.npy`: best validation confusion matrix
- `inference.json`: metrics on test set
- `inference_confusion_matrix.npy`: confusion matrix on test set
- `test_qualitative_results.png`: Visual comparison of ground truth masks to model prediction masks on 5 test set examples


## Recommended Experiments/Future Work

```python
MODEL_NAME = "localizer_swin" vs "localizer_unet"
CLASS_WEIGHTS = 1.0 vs vs 10.0 vs 20.0
ALPHA = 0.25 vs 0.50 vs 0.75
```

Additional experiments can explore different combination of loss functions, and varying hyperparameters such as batch size, epochs, learning rate, and weight decay. Another useful preprocessing step could be to include some negative training crops for model exposure ($<10%$ building pixels$), which can help with generalization on the test set. 

## Takeaway
Model performance improved by using targeted image crops. The model generalized well to the test set, achieving an f1 score of 0.757, precision of 0.667, recall of 0.874, and accuracy of 0.967. It makes sense that the encoder will have a hard time learning useful features for a heavily imbalanced dataset, even with the use of weighted loss functions. Based on results, there is good evidence that a Swin-UNet implementation could perform well as a localizer.
