# `otuformer downstream detect`

[English](downstream-detect.md) | [中文](downstream-detect.cn.md)

## Purpose

Axis-aligned object detection over OTU-Former SSL spatial features with category-driven whole-insect or named-part vocabulary. The workflow trains an EMA-selected detection head, publishes recoverable boxes and optional overlays, and evaluates saved predictions offline without loading an encoder. It does not predict masks, rotated boxes, tiles, automatic splits, or a task-specific biological switch.

## Examples

```bash
otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --feature-layer-preset distributed4 \
  --feature-fusion multi-scale --detection-level-policy selected --out-dir detect-fit

otuformer downstream detect predict --head detect-fit/head.pth --checkpoint ssl.pth \
  --input-images-dir images --input-data test.csv --out-dir detect-predictions

otuformer downstream detect evaluate --predictions detect-predictions \
  --truth-data test.csv --coco-instances instances.json \
  --assume-annotations-complete --out-dir detect-evaluation

# Resume a paired snapshot and a recoverable partial prediction:
otuformer downstream detect train --resume detect-fit/head_latest.pth --max-epochs 20 \
  --out-dir detect-fit # matching inputs/settings are still required
otuformer downstream detect predict --resume --head detect-fit/head.pth \
  --checkpoint ssl.pth --input-images-dir images --out-dir detect-predictions
```

## Parameters

### `--train-data`

- **Applies to:** `train`
- **Purpose:** Training selection CSV with relative 'image' references and optional 'id', completeness and metadata columns.
- **Type / default / values:** `Path`; required.

### `--val-data`

- **Applies to:** `train`
- **Purpose:** Validation selection CSV using exactly the training category vocabulary and disjoint images/groups.
- **Type / default / values:** `Path`; required.

### `--coco-instances`

- **Applies to:** `train, evaluate`
- **Purpose:** COCO instance JSON supplying declared bbox annotations and named categories for both selections.
- **Type / default / values:** `Path`; required.

### `--categories`

- **Applies to:** `train, predict, evaluate`
- **Purpose:** Repeatable exact COCO category name defining the fitted class vocabulary; omitted selects every declared category in ID order.
- **Type / default / values:** `str`; default `none`.

### `--assume-annotations-complete`

- **Applies to:** `train, evaluate`
- **Purpose:** Confirm selected-category annotations are complete when rows lack annotation_status=complete; explicit partial/unknown rows still fail.
- **Type / default / values:** `bool`; default `false`.

### `--input-bbox-format`

- **Applies to:** `train, evaluate`
- **Purpose:** Declared COCO bbox convention: xywh (default), xyxy or auto with ambiguity checks.
- **Type / default / values:** `str`; default `xywh`.

### `--group-column`

- **Applies to:** `train`
- **Purpose:** Specimen or group CSV column; train/validation groups must be disjoint when supplied.
- **Type / default / values:** `str`; default `none`.

### `--head`

- **Applies to:** `predict`
- **Purpose:** Fitted detection head.pth; its recipe, categories, feature contract and fusion binding are enforced.
- **Type / default / values:** `Path`; required.

### `--input-data`

- **Applies to:** `predict`
- **Purpose:** Optional prediction selection CSV with relative 'image' references; omitted scans --input-images-dir in sorted relative order.
- **Type / default / values:** `Path`; default `none`.

### `--predictions`

- **Applies to:** `evaluate`
- **Purpose:** Saved detection prediction product directory; no encoder or spatial source is opened.
- **Type / default / values:** `Path`; required.

### `--truth-data`

- **Applies to:** `evaluate`
- **Purpose:** Truth selection CSV naming the exact ordered evaluation images.
- **Type / default / values:** `Path`; required.

### `--checkpoint`

- **Applies to:** `train, predict`
- **Purpose:** OTU-Former SSL/checkpoint source. Requires --input-images-dir and excludes --spatial-input.
- **Type / default / values:** `Path`; default `none`.

### `--spatial-input`

- **Applies to:** `train, predict`
- **Purpose:** Completed compatible per-layer spatial product. Excludes --checkpoint and rejects augmentation or encoder tuning.
- **Type / default / values:** `Path`; default `none`.

### `--input-images-dir`

- **Applies to:** `train, predict`
- **Purpose:** Original image root. Required with --checkpoint and for online image preparation.
- **Type / default / values:** `Path`; default `none`.

### `--feature-branch`

- **Applies to:** `train, predict`
- **Purpose:** Checkpoint branch to read: teacher (default) or student.
- **Type / default / values:** `str`; default `teacher`.

### `--feature-layers`

- **Applies to:** `train, predict`
- **Purpose:** Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset.
- **Type / default / values:** `str`; default `none`.

### `--feature-layer-preset`

- **Applies to:** `train, predict`
- **Purpose:** Spatial source preset: last, last4, or distributed4. Mutually exclusive with --feature-layers.
- **Type / default / values:** `str`; default `none`.

### `--feature-norm`

- **Applies to:** `train, predict`
- **Purpose:** Feature normalization: backbone (default) or none.
- **Type / default / values:** `str`; default `backbone`.

### `--feature-aggregation`

- **Applies to:** `train, predict`
- **Purpose:** Fusion aggregation: per-layer, mean, concat, or weighted-sum; compatibility follows the selected fusion mode.
- **Type / default / values:** `str`; default `none`.

### `--feature-fusion`

- **Applies to:** `train, predict`
- **Purpose:** Spatial fusion mode: single-stage (default), same-grid, or multi-scale.
- **Type / default / values:** `str`; default `single-stage`.

### `--extract-size`

- **Applies to:** `train`
- **Purpose:** Network input side or auto; must be accepted by the native patch-grid validator.
- **Type / default / values:** `str`; default `auto`.

### `--detection-level-policy`

- **Applies to:** `train`
- **Purpose:** Detection level reading: all levels, selected stages (default), or budget with deterministic pooling.
- **Type / default / values:** `str`; default `selected`.

### `--detection-levels`

- **Applies to:** `train`
- **Purpose:** Repeatable ordered stage indices; active only with --detection-level-policy selected.
- **Type / default / values:** `int`; default `none`.

### `--detection-token-budget`

- **Applies to:** `train`
- **Purpose:** Total spatial-position budget across selected levels; active only with --detection-level-policy budget.
- **Type / default / values:** `int`; default `4096`.

### `--num-queries`

- **Applies to:** `train`
- **Purpose:** One-to-one query capacity; training one-to-many capacity is fixed at 1500.
- **Type / default / values:** `int`; default `300`.

### `--learn-query-content`, `--no-learn-query-content`

- **Applies to:** `train`
- **Purpose:** Learn query content banks (default) or use selected candidate memory activations as detached content.
- **Type / default / values:** `bool`; default `true`.

### `--learning-rate`

- **Applies to:** `train`
- **Purpose:** AdamW learning rate for the detection head and fusion; finite and positive.
- **Type / default / values:** `float`; default `0.0001`.

### `--weight-decay`

- **Applies to:** `train`
- **Purpose:** AdamW weight decay; finite and nonnegative.
- **Type / default / values:** `float`; default `0.0001`.

### `--max-epochs`

- **Applies to:** `train`
- **Purpose:** Total training epochs including completed epochs on resume; positive.
- **Type / default / values:** `int`; default `50`.

### `--lr-schedule`

- **Applies to:** `train`
- **Purpose:** Shared LR schedule: constant (default) or warmup-cosine.
- **Type / default / values:** `str`; default `constant`.

### `--warmup-epochs`

- **Applies to:** `train`
- **Purpose:** Linear warmup length as a finite fractional epoch count; active only with --lr-schedule cosine.
- **Type / default / values:** `float`; default `0.0`.

### `--trainable-blocks`

- **Applies to:** `train`
- **Purpose:** Tune the last N complete blocks ending at the last consumed source block; 0 freezes the encoder and requires an online checkpoint for positive values.
- **Type / default / values:** `int`; default `0`.

### `--backbone-learning-rate`

- **Applies to:** `train`
- **Purpose:** AdamW learning rate for tuned backbone blocks; defaults to one tenth of --learning-rate and requires positive --trainable-blocks.
- **Type / default / values:** `float`; default `none`.

### `--select-by`

- **Applies to:** `train`
- **Purpose:** Validation selection metric: ap (default) or ap50 using fixed EMA decoding and official COCO bbox AP.
- **Type / default / values:** `str`; default `ap`.

### `--early-stopping-patience`

- **Applies to:** `train`
- **Purpose:** Stop after this many consecutive non-improving validation epochs; omit to disable.
- **Type / default / values:** `int`; default `none`.

### `--save-every-epochs`

- **Applies to:** `train`
- **Purpose:** Periodic snapshot interval in epochs; paired live/EMA snapshots also save every completion.
- **Type / default / values:** `int`; default `10`.

### `--augmentation`

- **Applies to:** `train`
- **Purpose:** Training image augmentation: none (default) or conservative with detection-order flips and photometric factors; requires online checkpoint.
- **Type / default / values:** `str`; default `none`.

### `--long-tail`

- **Applies to:** `train`
- **Purpose:** Long-tail loss weighting: none (default) or cb-drw applied to matched positive VFL terms.
- **Type / default / values:** `str`; default `none`.

### `--drw-start-fraction`

- **Applies to:** `train`
- **Purpose:** Fraction of planned updates before the CB-DRW ramp; requires --long-tail cb-drw.
- **Type / default / values:** `float`; default `0.2`.

### `--drw-ramp-fraction`

- **Applies to:** `train`
- **Purpose:** Fraction of planned updates for the CB-DRW ramp; requires --long-tail cb-drw.
- **Type / default / values:** `float`; default `0.1`.

### `--tta-scales`

- **Applies to:** `predict`
- **Purpose:** Repeatable extra native-patch side lengths for serial multi-scale TTA; duplicates and base size are rejected.
- **Type / default / values:** `int`; default `none`.

### `--min-score`

- **Applies to:** `predict`
- **Purpose:** Inclusive persistence score floor in [0,1]; default 0.001.
- **Type / default / values:** `float`; default `0.001`.

### `--max-detections`

- **Applies to:** `predict, evaluate`
- **Purpose:** Final per-image output cap applied before the category filter; positive integer.
- **Type / default / values:** `int`; default `100`.

### `--nms-iou`

- **Applies to:** `predict`
- **Purpose:** Class-aware hard NMS IoU threshold in [0,1] for multi-scale TTA only.
- **Type / default / values:** `float`; default `0.5`.

### `--save-overlay`

- **Applies to:** `predict`
- **Purpose:** Overlay export: none (default) or color source-coordinate boxes using original RGB.
- **Type / default / values:** `str`; default `none`.

### `--output-bbox-format`

- **Applies to:** `predict`
- **Purpose:** Display box format in detections.csv: xywh (default) or xyxy; canonical COCO output stays xywh.
- **Type / default / values:** `str`; default `xywh`.

### `--score-threshold`

- **Applies to:** `evaluate`
- **Purpose:** Diagnostic operating-point score threshold in [0,1]; never changes official COCO AP or selects a threshold.
- **Type / default / values:** `float`; default `0.5`.

### `--iou-threshold`

- **Applies to:** `evaluate`
- **Purpose:** Diagnostic operating-point IoU threshold in [0,1]; official AP uses COCO 0.50:0.95.
- **Type / default / values:** `float`; default `0.5`.

### `--max-dets`

- **Applies to:** `evaluate`
- **Purpose:** Repeatable official COCO maxDets, three ascending positive integers; omitted defaults to 1,10,100.
- **Type / default / values:** `int`; default `none`.

### `--device`

- **Applies to:** `train, predict`
- **Purpose:** Device request: auto | cpu | cuda | mps. Detection fitting currently requires a resolved CPU device.
- **Type / default / values:** `str`; default `auto`.

### `--batch-size`

- **Applies to:** `train, predict`
- **Purpose:** Training batch size in images; positive.
- **Type / default / values:** `int`; default `32`.

### `--num-workers`

- **Applies to:** `train, predict`
- **Purpose:** Image preparation workers for batched online feature views; nonnegative. Cached spatial products need no image preparation workers.
- **Type / default / values:** `int`; default `4`.

### `--cpus`

- **Applies to:** `train, predict, evaluate`
- **Purpose:** CPU thread budget for numerical operations; separate from image workers.
- **Type / default / values:** `int`; default `8`.

### `--seed`

- **Applies to:** `train, predict`
- **Purpose:** Nonnegative random seed for initialization, ordering, denoising and augmentation.
- **Type / default / values:** `int`; default `42`.

### `--resume`

- **Applies to:** `train, predict`
- **Purpose:** Detection training snapshot to continue; matching source/data/settings are required and --overwrite is incompatible.
- **Type / default / values:** `Path` in `train` (default `none`); `bool` in `predict` (default `false`).

### `--out-dir`

- **Applies to:** `train, predict, evaluate`
- **Purpose:** Output directory for head, snapshots, history, logs and curves.
- **Type / default / values:** `Path`; required.

### `--overwrite`

- **Applies to:** `train, predict, evaluate`
- **Purpose:** Clear an existing non-empty output directory after preflight; incompatible with --resume.
- **Type / default / values:** `bool`; default `false`.

## Inputs

- Training requires explicit train and validation selection CSVs and one matching COCO instance source; every selected image must match a COCO image record and declare completeness, with `confirmed_empty=true` needed for true negatives.
- Online prediction uses one matching checkpoint source plus original image root; compatible fixed spatial products are single-view only and reject augmentation, encoder tuning and TTA.
- Offline evaluation reads only saved predictions plus exact truth CSV and COCO annotations; it never opens an encoder, checkpoint, device runtime, or original RGB.

## Outputs

- Train writes selected EMA `head.pth`, `head_latest.pth`, `history.json`, paired `training_pair.json` and periodic snapshots, plus `logs/epoch_metrics.detect.csv`, `logs/training_curves_detect.pdf` and the operation log.
- Predict writes `prediction_manifest.json`, `images.csv`, `detections.csv`, `coco_results.json`, per-image numeric JSON units and optional `overlay/` PNGs; healthy numeric units are reused on resume.
- Evaluate writes canonical metric CSVs, vector PDF figures, `evaluation.json` and the operation log; plot failure retains numeric evidence with incomplete status.

## Notes

- Official category-aware COCO AP uses bbox area and `maxDets=[1,10,100]` by default; diagnostic score/IoU settings and threshold curves never change official AP or select deployment thresholds.
- Predicted boxes use whole-source geometry and preserve score order through geometry eligibility, top-k cap, source clipping, score floor and post-cap category filtering without replenishment.
- Training fitting and online prediction currently require a resolved CPU device; automatic accelerator selection is refused explicitly rather than silently changed.
