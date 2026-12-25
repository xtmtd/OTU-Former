# otuformer cam

[English](cam.md) | [中文](cam.cn.md)

## Purpose

Generate CAM heatmaps showing which image regions the model uses. Six algorithms are available (Grad-CAM, Grad-CAM++, LayerCAM, Score-CAM, Eigen-CAM, Ablation-CAM), and the overlay is inverted through the same preprocessing the model saw, so the heatmap lines up with the original image.

## Examples

```bash
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/cam
```

```bash
# Basic usage
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/cam

# Use Grad-CAM++ and save raw arrays
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --cam-method gradcampp \
    --save-npy raw \
    --out-dir runs/cam

# Inspect model layer structure first
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --dump-model-structure \
    --out-dir runs/cam
```

## Parameters

### Input and identity

### `--input-images-dir`

- **Purpose:** Directory containing images to generate CAM heatmaps for.
- **Aliases:** `--images-dir`

- **Type / default / values:** `Path`; required.


### `--input-data`

- **Purpose:** Optional CSV with 'image' and 'label' columns. If omitted, all images in --input-images-dir are used. `image` values are text identities: a bare `0001` stays `0001`.
- **Aliases:** `--label-csv`

- **Type / default / values:** `Path`; default `none`.

### Feature source

### `--checkpoint`

- **Purpose:** Path to the OTU-Former checkpoint (.ckpt or .pth).

- **Type / default / values:** `Path`; required.


### `--eval-transform`

- **Purpose:** Evaluation preprocessing protocol: center-crop (Resize + CenterCrop; heatmap confined to the model's field of view) or whole-specimen-pad (aspect-preserving square padding; heatmap covers the whole specimen). Default: center-crop.

- **Type / default / values:** `str`; default `center-crop`. Values: center-crop / whole-specimen-pad.

### Model

### `--arch`

- **Purpose:** Force architecture type (cnn, vit; auto-detected from model name if not set).

- **Type / default / values:** `str`; default `none`. Values: cnn / vit (auto-detected when omitted).


### `--model-name`

- **Purpose:** Fallback timm backbone for checkpoints that record no model name (ref-script fine-tune checkpoints store neither config nor args).

- **Type / default / values:** `str`; default `vit_tiny_patch16_224`.

### CAM generation

### `--cam-method`

- **Purpose:** CAM algorithm: gradcam, gradcampp, layercam, scorecam, eigencam, ablationcam

- **Type / default / values:** `str`; default `gradcam`. Values: gradcam / gradcampp / layercam / scorecam / eigencam / ablationcam.


### `--target-layer-name`

- **Purpose:** Specific model layer for CAM (auto-selected when omitted).

- **Type / default / values:** `str`; default `none`.


### `--image-weight`

- **Purpose:** Blend weight of original image in CAM overlay (0-1).

- **Type / default / values:** `float`; default `0.5`.


### `--max-images`

- **Purpose:** Maximum number of images to process (None = all).

- **Type / default / values:** `int`; default `none`.


### `--cam-batch-size`

- **Purpose:** Batch size for CAM inference.

- **Type / default / values:** `int`; default `32`.

### Runtime and reproducibility

### `--num-workers`

- **Purpose:** Number of dataloader worker processes (reserved).

- **Type / default / values:** `int`; default `4`.


### `--device`

- **Purpose:** Compute device for CAM generation: auto, cpu, cuda, mps.

- **Type / default / values:** `str`; default `auto`. Values: auto / cpu / cuda / mps.

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `cam`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Directory to write CAM visualizations and artifacts.

- **Type / default / values:** `Path`; default `runs/cam`.


### `--fig-format`

- **Purpose:** Output format for CAM figures: png, jpg, pdf.

- **Type / default / values:** `str`; default `png`. Values: png / jpg / pdf.


### `--save-npy`

- **Purpose:** Save CAM arrays: none (default), raw (positive unnormalized CAM), or normalized (per-image min-max [0, 1]).

- **Type / default / values:** `str`; default `none`. Values: none / raw / normalized.


### `--dump-model-structure`

- **Purpose:** Write model layer names to out-dir/model_layers.txt for --target-layer-name reference.

- **Type / default / values:** `bool`; default `false`.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--input-images-dir` holds the images to visualize. Optional `--input-data` with `image` and `label` columns restricts the run; without it every image in the directory is used.

## Outputs

- `figures/` — CAM overlay images
- `cam_summary.csv` — One row per processed image, with the fixed header `image`, `label`, `pred_class`, `pred_prob`, `figure_path`, `cam_array_path` (empty cell when no array was requested). Failed images are reported in the log and get no row; the header does not depend on which images succeeded.
- `arrays/` — CAM arrays, created only for `--save-npy raw` or `--save-npy normalized` (no array is written by default). Saved arrays stay `float32` at model input resolution.
- `model_layers.txt` — Model layer names (with `--dump-model-structure`)

## Notes

Accepts OTU checkpoints and ref-script checkpoints (`ref/ibot20260115.py`); CAM uses the backbone only.

**CAM array semantics**:
- `--save-npy raw` keeps the positive unnormalized CAM magnitude (after ReLU and resize to model resolution). `--save-npy normalized` writes the per-image min-max `[0, 1]` copy, which preserves the previous saved-array semantics. The overlay always uses a separate normalized copy, and pixel-identical PNG output is not a contract.
- Raw magnitudes are comparable only within the same model, target layer, and preprocessing configuration; they are not comparable across backbones, layers, or CAM methods. `eigencam` raw values come from an SVD projection with arbitrary sign and are exported for completeness, but are unsuitable for response-strength statistics.

`cam` and `extract` validate enumerated query parameters natively and reject values outside their choices before any output directory is created.
