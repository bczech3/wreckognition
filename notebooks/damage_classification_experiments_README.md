# Tile-Level Building Damage Experiments

This README explains the experiment platform in `damage_classification_experiments.ipynb`.

## Goal

The notebook studies damage classification while assuming building localization is already given.

Instead of training a stage-1 localizer, it uses the pre-generated xBD masks in `tier3/masks`:

- `*_pre_disaster_mask.png`: true building mask
- `*_post_disaster_mask.png`: damage class mask

The model still operates like a dense segmentation model, but training and evaluation are building-level:

- one input sample is one tile
- one forward pass predicts dense damage logits for the whole tile
- building masks are used to pool logits for each building/component
- cross entropy is applied once per building label
- validation reports one predicted label per building/component

## Input

Each tile input is:

```text
pre_disaster_rgb + post_disaster_rgb
```

So the tensor shape is:

```text
[B, 6, H, W]
```

where:

- channels `0:3` are normalized pre-disaster RGB
- channels `3:6` are normalized post-disaster RGB
- `H` and `W` are controlled by `IMAGE_SIZE`

The default notebook setting is:

```python
IMAGE_SIZE = 384
BATCH_SIZE = 2
MODEL_NAME = "damage_swin"
```

## Building Instances

The notebook does not parse xBD JSON polygons during training.

Instead, it uses connected components from the pre-generated binary building mask:

```text
tier3/masks/<tile>_pre_disaster_mask.png
```

For each connected component:

1. Treat the component as one building-like instance.
2. Look up pixels in the matching post-disaster damage mask.
3. Assign the component the majority non-background damage label.

Damage classes are mapped to four building-level classes:

```text
0 = no-damage
1 = minor-damage
2 = major-damage
3 = destroyed
```

Note: connected components can merge touching buildings. This is an approximation, but it avoids reparsing polygons and keeps the experiment simple.

## Swin Forward Pass

For `MODEL_NAME = "damage_swin"`, the notebook reuses the project’s existing `DamageSwin` model.

The forward pass is:

```text
input [B, 6, H, W]
  -> Swin-Tiny encoder
  -> U-Net-style decoder
  -> dense logits [B, 5, H, W]
```

The 5 output channels are:

```text
0 = background
1 = no-damage
2 = minor-damage
3 = major-damage
4 = destroyed
```

Because every pooled region is known to be a building, the notebook drops the background channel before building-level pooling:

```python
damage_logits = dense_logits[:, 1:, :, :]
```

So each building receives four class logits.

## Building-Level Logit Pooling

For each tile in the batch:

1. Run the model once to produce dense logits.
2. Resize each component mask to the logits resolution if needed.
3. Average damage logits inside each component mask.

Conceptually:

```text
building_logits = mean(damage_logits[pixels inside building mask])
```

This produces:

```text
[N_buildings_in_batch, 4]
```

where each row is one building/component.

This gives one prediction per building while still letting Swin use full-image context.

## Loss

The notebook uses building-level weighted cross entropy:

```python
criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
loss = criterion(pooled_logits, building_labels)
```

Default weights:

```python
CLASS_WEIGHTS = [1.0, 2.0, 3.0, 4.0]
```

These lightly up-weight rarer/severe damage classes.

The loss is not pixel-level CE. It is CE over pooled building logits.

## Metrics

Validation is also building-level.

For each building/component:

1. Pool logits inside its true building mask.
2. Predict the class with `argmax`.
3. Compare against the majority damage label from the true post-disaster mask.

The notebook reports:

- validation loss
- building-level accuracy
- building-level macro F1
- building-level weighted F1
- confusion matrix

Macro F1 is the main metric to watch because the damage classes are imbalanced.

## Outputs

Each run writes to:

```text
SAVE_ROOT / EXPERIMENT_NAME
```

In Colab, the default root is:

```text
/content/drive/MyDrive/Wreckognition/tile_building_experiments
```

Saved artifacts:

- `config.json`: hyperparameters and data settings
- `history.csv`: epoch-by-epoch metrics
- `summary.json`: best/final metrics
- `best_model.pt`: best checkpoint, if enabled
- `training_curves.png`: loss and validation metrics
- `confusion_matrix.png`: best validation confusion matrix
- `qualitative_building_predictions.png`: visual examples for the report
- `comparison.csv`: aggregate table across saved runs

## Recommended Experiments

Good report-friendly sweeps:

```python
MODEL_NAME = "damage_unet" vs "damage_swin"
IMAGE_SIZE = 256 vs 384 vs 512
MAX_BUILDINGS_PER_TILE = 16 vs 32 vs 64
CLASS_WEIGHTS = [1, 1, 1, 1] vs [1, 2, 3, 4]
MAX_TILES_TRAIN = 80 vs 160 vs 320
```

Suggested story:

> We removed learned localization and used true building masks. We trained dense damage models with building-level supervision by pooling logits over each known building. This keeps full-tile context while enforcing one damage label per building.

## Important Limitations

- Connected components are not exactly polygon instances.
- Touching buildings may be merged into one component.
- Majority voting from the post mask creates component labels and can smooth mixed-label regions.
- Resizing masks to `IMAGE_SIZE` can slightly alter small buildings.
- The model is still dense, so very high `IMAGE_SIZE` values can be slow on Colab.

These limitations are acceptable for a scoped class project, but they should be mentioned in the report.
