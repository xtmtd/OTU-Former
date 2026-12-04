# otuformer downstream segment

[English](downstream-segment.md) | [中文](downstream-segment.cn.md)

## Purpose

Discover class-agnostic foreground with MaskCut-style bounded proposals, or train one frozen-backbone linear head that predicts mutually exclusive pixel classes. Both consumers publish lossless original-coordinate masks, an explicit support pair, scored region RLE and reproducible provenance, and can be evaluated offline without a model.

## Usage

```sh
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
otuformer downstream segment discover --predictions discovery --truth-data test.csv --coco-instances insects.json --annotations-complete --out-dir discovery-eval
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --annotations-complete --categories Head --out-dir fit
otuformer downstream segment semantic predict --head fit/head.pth --spatial-input cache --out-dir predictions
otuformer downstream segment semantic evaluate --predictions predictions --truth-data test.csv --coco-instances parts.json --annotations-complete --out-dir evaluation
```

## Parameters

### `--out-dir`

Run/product directory.


### `--overwrite`

Replace a non-empty output directory.


### `--checkpoint`

SSL checkpoint.


### `--spatial-input`

Completed spatial product.


### `--feature-branch`

SSL branch: teacher (default) or student.

**Default:** `teacher`


### `--feature-layers`

One complete block, e.g. blocks.11. Default: the last.


### `--feature-norm`

backbone (default) or none.

**Default:** `backbone`


### `--extract-size`

auto (checkpoint size) or a positive network size.

**Default:** `auto`


### `--input-images-dir`

Root of original images.


### `--input-data`

CSV selecting images to predict.


### `--predictions`

Existing discovery product for offline evaluation only.


### `--truth-data`

CSV of explicit truth rows; enables evaluation.


### `--coco-instances`

COCO truth masks.


### `--categories`

Reference category for discovery evaluation (exactly one when the source is multi-category).


### `--annotations-complete`

Attest every participating truth list complete for the selected categories.


### `--input-bbox-format`

Declared COCO box convention: xywh (default), xyxy or auto.

**Default:** `xywh`


### `--boundary-tolerance-px`

Boundary matching tolerance in original pixels.


### `--feature-source`

block-grid (default) or attention-k.

**Default:** `block-grid`


### `--max-candidates`

Upper bound on retained candidates.


### `--seed`

Run seed.

**Default:** `42`


### `--device`

auto, cpu, cuda or mps.

**Default:** `auto`


### `--batch-size`

Encoding batch size.

**Default:** `32`


### `--num-workers`

Loader workers (0 = caller loads).

**Default:** `4`


### `--cpus`

Per-stage numerical/postprocessing CPU budget.

**Default:** `8`


### `--save-object-crops`

Write one tight RGBA crop per candidate.


### `--save-masked-image`

Write a transparent foreground cutout.


### `--save-overlay`

Write class/ID overlays for inspection.


### `--output-bbox-format`

Object CSV box columns: xywh (default) or xyxy.

**Default:** `xywh`


### `--train-data`

CSV of supervised training rows.


### `--val-data`

CSV of explicit validation rows (disjoint).


### `--group-column`

CSV column checked for group-disjoint splits.


### `--learning-rate`

AdamW base learning rate.

**Default:** `0.001`


### `--weight-decay`

AdamW weight decay.

**Default:** `0.0001`


### `--max-epochs`

Cumulative epoch target.

**Default:** `50`


### `--early-stopping-patience`

Epochs without improvement before stopping.


### `--lr-schedule`

constant (default) or warmup-cosine.

**Default:** `constant`


### `--warmup-epochs`

Warmup length in epochs (warmup-cosine only).

**Default:** `0.0`


### `--long-tail`

none (default) or ce inverse-sqrt pixel weights.

**Default:** `none`


### `--augmentation`

none (default) or conservative.

**Default:** `none`


### `--save-every-epochs`

Interval for resumable epoch snapshots.

**Default:** `10`


### `--resume`

Verified latest/epoch snapshot to continue.


### `--head`

Fitted head.pth.


### `--inference-mode`

whole (default) or sliding.

**Default:** `whole`


### `--tile-size`

Square tile side in original pixels (sliding only).


### `--tile-overlap`

Sliding overlap in [0,1).

**Default:** `0.25`


### `--connectivity`

Region connectivity: 8 (default) or 4.

**Default:** `8`


## Inputs

- `discover` takes a checkpoint plus original images, or a completed block-grid spatial product; truth evaluation additionally needs a CSV and COCO masks.
- `semantic train` takes a feature source, `--train-data`, `--val-data` and `--coco-instances`; `--categories` is repeatable and omitted means every named class.
- `semantic predict` takes `--head` and a matching feature source; no COCO file is needed.
- `semantic evaluate` takes the saved product, the explicit truth CSV and the COCO masks; it never opens RGB or builds a model.
- A supervised CSV row may name `void_mask`, a single-channel 8-bit PNG relative to that CSV; only 0 and 255 are legal.

## Outputs

- Discovery publishes a binary foreground PNG, candidate RLE with rank-derived scores, counts and diagnostics; with truth it additionally writes `evaluation/`.
- Semantic prediction publishes an integer class PNG, `class_map.json`, scored same-class regions, `per_image.csv`, `objects.csv` and provenance.
- The optional RGB exports are `--save-object-crops`, `--save-masked-image` and `--save-overlay`, all off by default.
- Training writes `head.pth` (portable inference head), `head_latest.pth` (resumable), periodic `head_epoch_NNNN.pth`, `history.csv` and a run marker.

## Notes

- CPU concurrency here is a per-stage numerical/postprocessing budget (`--cpus` defaults to 8); it is not the image-worker process model of `downstream measure`.
- Exit codes are intentional: 0 complete, 1 partial/runtime failure with retry evidence, 2 invalid preflight. `downstream classify` currently maps runtime errors differently.
- A prediction PNG must travel with its support: an unsupported pixel stores fill 0, which is background only where support is true.
- Discovery candidates, semantic regions and physical individuals are different quantities; parts never sum to an insect count.
- A fitted head predicts only at its trained network size; a native-224 checkpoint resampled to 448 records the positional policy in its feature contract.
- Local boundary tolerance is a strict diagnostic, not an empirical quality gate or a calibrated token-span estimate.

## Version Notes

- 2026-12-04: initial `discover` and `semantic train|predict|evaluate` release; discovery defaults and thresholds remain provisional until development evidence is recorded.
