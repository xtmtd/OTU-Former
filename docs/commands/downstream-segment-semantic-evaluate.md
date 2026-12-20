# otuformer downstream segment semantic evaluate

[English](downstream-segment-semantic-evaluate.md) | [中文](downstream-segment-semantic-evaluate.cn.md)

## Purpose

Score a finalized semantic prediction product offline against explicit truth rows. Evaluation builds no model and opens no RGB; missing prediction support or a missing truth image makes formal coverage incomplete instead of shrinking the denominator. Reports separate overlap, boundary quality, distances and count/empty semantics.

## Examples

```sh
# Offline connectivity changes counts only; AP uses the original scored regions
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --connectivity 4 --out-dir tiled-eval
```

Pass the finalized prediction product via `--predictions`, exact truth rows via `--truth-data`, and paired COCO annotations via `--coco-instances`. Offline evaluation rejects checkpoints, caches, feature/runtime encoding options, training options, exports and `--resume`.

## Parameters

### Input and identity

### `--predictions`

- **Purpose:** Finalized prediction product directory for offline evaluation. Discover and semantic evaluation accept a finalized partial product where supported; regions offline evaluation requires a complete region prediction product and rejects partial products. No model is loaded; output must be separate from this product.

For joint discovery use <run>/predictions; for standalone discovery use the run root itself. Edited artifacts with stale or contradictory contents are rejected.

- **Applies to:** `discover`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).

### `--truth-data`

- **Purpose:** Explicit truth CSV with an image column and complete selected-category annotations. For discovery this enables joint evaluation or selects offline evaluation rows.

A truth row without a successful prediction produces incomplete coverage and exit 1, not a reduced-subset aggregate.

- **Applies to:** `discover`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).

### `--coco-instances`

- **Purpose:** COCO instances JSON with two roles: resolves reference annotation mask/box supports for `--reference-data --foreground-source annotation` when inline support is empty, and supplies target truth masks with `--truth-data`. It appears in Input data before task/evaluation options.

Reference lookup matches exact normalized relative CSV `image` keys to COCO `images.file_name` (duplicate normalized COCO image entries reject; no basename fallback), requires a unique concept category from single `--categories`, and uses supplied `annotation_id` (canonical decimal integer strings compare numerically, otherwise exact string) or requires exactly one concept annotation on that image (zero/multiple reject). Inline CSV support takes precedence per row; COCO segmentation supplies mask, COCO `bbox` (xywh) supplies box, and COCO keypoints are unsupported. COCO presence alone for truth does not force annotation reference resolution.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Required with `--truth-data` for paired evaluation; permitted without truth only when resolving reference annotation supports. Reference/target/calibration role overlap still rejects. COCO structural errors reject before output activation.

### `--categories`

- **Purpose:** Repeatable exact category name. Training defaults to all named COCO categories; selecting names defines the model's foreground channels. Discovery accepts exactly one reference class, required for a multi-category source.

Predict defaults to all trained classes. `--categories Head` filters final predictions after full-model competition, sets other class pixels to background and removes their objects; it does not rerun argmax on fewer channels or reduce encoder work. Multiple names are deduplicated in saved schema order. Original class IDs, full class map and support are retained; selected names are recorded in provenance and diagnostics. All exports, region counts and distance groups follow the filtered result. Unknown names fail before output cleanup.

Evaluate defaults to all saved classes; `--categories Head` selects report classes and foreground averages, with original IDs/order. It still loads complete truth and counts Head predictions on another class as false positives and Head truth predicted as another class as false negatives. Per-class overlap, boundary/distance, coverage, COCO AP and region/group counts concern selected classes. `pixel_accuracy` and confusion matrices remain full-schema and use all eligible pixels; the background per-class row also remains global. Foreground error decomposition is selected-versus-rest, so confusion within a multi-class selected set appears in per-class overlap metrics, not this binary foreground decomposition. Explicit `--counts-reference` values must refer to the selected subset, not all classes. Provenance records the report scope; requesting classes removed by predict emits a warning because results then measure the filtered artifact, not the model's original performance for those classes.

Training class IDs are background 0 followed by selected names. Prediction retains the saved schema; it does not infer classes from observed PNG IDs. To inspect Head without losing the other predictions, predict all classes once and pass `--categories Head` only to evaluate.

```bash
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

- **Applies to:** all
- **Type / default / values:** `str`; default `none`: mode-dependent.

### `--assume-annotations-complete`

- **Purpose:** Confirm no selected-category annotations are missing in supervised rows without an explicit status. CSV `annotation_status=complete` is read automatically; explicit partial/unknown status fails supervised training rather than being overridden. In regions evaluation, explicit partial/unknown rows are accepted as annotated-only with background excluded; empty supervised rows still need `confirmed_empty=true`.

The reader automatically validates image/annotation presence, shape and categories, but cannot infer whether a visible object was missed by an annotator. This flag declares completeness rather than filling missing labels. Training needs completeness for both train and validation; pure prediction does not.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `bool`; default `false`.

### `--input-bbox-format`

- **Purpose:** Input COCO box convention: xywh | xyxy | auto. auto requires one uniquely valid interpretation across selected boxes; ambiguous boxes are rejected.

For xywh, values are x, y, width, height; for xyxy they are x0, y0, x1, y1. Converted boxes remain tied to original-image geometry.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `xywh` Values: `xywh | xyxy | auto`.
- **Constraints / effects:** xywh is the COCO default, xyxy uses corner coordinates, auto detects from the file.

### `--group-column`

- **Purpose:** Specimen/group CSV column. Every row needs a non-empty value; train checks group-disjoint splits, while evaluate records group identity only.

Image/content disjointness checks remain mandatory even without this optional group declaration.

- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `str`; default `none`

### Task and algorithm

### `--counts-reference`

- **Purpose:** Truth CSV count column for candidate-component count comparison only; semantics are fixed internally to `candidate-components` (no separate semantics option) and compare retained exported candidate components, never target images, merged concept masks or unverified truth instance counts.

Online inference with `--counts-reference` automatically enables persisted candidate-component export and requires paired truth data. Offline `--predictions` evaluation cannot mutate the input product: it rejects before output activation unless the existing product manifest declares component export and its rows validate; the SQL column must exist in truth data.

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** `--connectivity` controls component partitioning without changing matching or the concept mask. Counts declaration is persisted in manifests/reports with semantics `candidate-components`; any other declaration is rejected.

### `--connectivity`

- **Purpose:** Same-class region connectivity: 4 | 8. Predict uses it when extracting counts and scored regions from the final class PNG. Evaluate inherits the saved setting unless overridden; an override recomputes counts only, while AP still uses the saved scored regions. Neither mode changes class PNGs or pixel metrics.

Offline count recomputation cannot invent probability scores. Pixel metrics and discovery proposal connectivity are independent of this option.

- **Applies to:** `predict`, `evaluate`, `exemplar`
- **Type / default / values:** `int` in `predict` (default `8`); `int` in `evaluate` (default `none`).

### `--boundary-tolerance-px`

- **Purpose:** Positive boundary distance in original pixels for the matched-boundary diagnostics (`boundary_precision`/`recall`/`f1` and `per_image_boundaries.csv`). Omitted: max(1, round-half-up(0.0025 * image diagonal)); local diagnostic independent of COCO mask IoU.

The automatic tolerance varies by image diagonal. A supplied value fixes the same pixel distance for every evaluated image. This tolerance is separate from Boundary IoU, which always uses its own 2%-of-diagonal band (see the metrics note).

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `int`; default `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5)).

### Device and parallelism

### `--cpus`

- **Purpose:** Per-stage CPU threads for PyTorch/BLAS and numerical postprocessing. Default 8; <=0 keeps library defaults. Separate from image-loading --num-workers.

A numerical stage budget does not cap the entire process tree or convert model work into image-worker processes.

- **Applies to:** all
- **Type / default / values:** `int`; default `8`

### Output and safety

### `--out-dir`

- **Purpose:** Output directory for masks, records and the run log. Joint discovery writes predictions/ and evaluation/ children; offline evaluation requires a separate directory.

Choose a new run directory. Training writes heads and recovery state; prediction writes the product; offline evaluation writes reports only.

- **Applies to:** all
- **Type / default / values:** `Path`; required.

### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory after preflight. Inputs are protected; execution failures leave partial output.

Does not bypass input protection or permit evaluation inside its input product. Cannot accompany in-place resume.

- **Applies to:** all
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.

## Inputs

- **Saved prediction product:** `--predictions` must be a finalized prediction directory with manifest, lossless masks, support, RLE and digests; interrupted or edited contradictory products are rejected rather than accepted as complete.
- **Truth selection:** `--truth-data` selects exact evaluation rows with `image`; `--coco-instances` supplies COCO masks. `annotation_status=complete` is read automatically, otherwise supply `--assume-annotations-complete`; `confirmed_empty=true` declares empty rows and `void_mask` marks ignored pixels.
- **Scope:** `--categories` selects report classes/foreground averages while still loading full-schema truth; per-class reports include background plus selected foreground rows. Unknown names fail before cleanup and duplicates resolve in saved schema order.
- **Connectivity and counts:** `--connectivity 4|8` changes only component partitioning and count reports, not original scored regions/AP. `--counts-reference` requires fixed `candidate-components` semantics and exported components in the loaded product.

## Outputs

- Writes `summary.json`, `metrics.csv`, per-image and boundary tables, per-object coverage, COCO/confusion/per-class reports when requested and provenance bound to the prediction manifest under `--out-dir`.
- Reports pixel IoU/Dice, Boundary IoU (2%-of-diagonal inner band), HD95 surface distance and false-negative/false-positive splits per class and image, plus count-kind and empty-image semantics.
- Missing support or truth rows produce an explicit incomplete report with no complete aggregate metrics; failures leave a partial run, never a complete receipt.
- Output evaluation must be separate from its input product; `--overwrite` cannot place evaluation inside the input product.

## Notes

- Formal detection AP defaults retain `maxDets=1,10,100` for report comparison; candidate-component counts remain separate from instance counts and target-image counts.
- `--categories` filters report classes/foreground averages without retraining or renumbering; Head predictions on another class still count as false positives and Head truth predicted as another class as false negatives.
- Incomplete annotation rows are unknown rather than confirmed negatives; in regions only explicit partial/unknown rules apply, while semantic truth requires complete selected-category supervision.
- Evaluation metrics are software-exposed measurements; threshold exchange or nonlinear calibration is not implied.
