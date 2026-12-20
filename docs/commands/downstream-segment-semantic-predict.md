# otuformer downstream segment semantic predict

[English](downstream-segment-semantic-predict.md) | [中文](downstream-segment-semantic-predict.cn.md)

## Purpose

Run a fitted semantic head over selected images and publish a task-owned prediction product with lossless class masks in original-image coordinates, explicit support, scored region RLE and provenance. Prediction restores the fitted feature branch, selector, fusion recipe, norm and network size; it never trains a model.

## Examples

```sh
# Source-space tiles keep the fitted network size and average overlapping logits
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
# Drop low-confidence and tiny regions; rejected pixels become background
otuformer downstream segment semantic predict --head parts-fit/head.pth --spatial-input cache --refine-boundaries none --min-region-score 0.8 --min-region-area-fraction 0.001 --out-dir filtered
```

Provide a fitted `--head` and exactly one matching source (`--checkpoint` with images, or a compatible `--spatial-input` cache). Explicit feature selectors/fusion controls must match the fitted head; omitted values inherit its saved identity.

## Parameters

### Input and identity

### `--head`

- **Purpose:** Inference head.pth from semantic train. Feature identity, class schema and network size must match the source; not a resumable snapshot.

Transport may differ (online versus cache) only when the numerical feature contract remains equivalent.

- **Applies to:** `predict`
- **Type / default / values:** `Path`; required.

### `--input-data`

- **Purpose:** Selection CSV with an image column. Discovery defaults to the truth list when supplied, otherwise all source images; predict defaults to all source images.

An explicit prediction selection may be larger than the truth list. Evaluation still uses exactly the explicit truth rows, never a silently reduced subset.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`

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

### `--checkpoint`

- **Purpose:** OTU-Former SSL checkpoint. Requires --input-images-dir and excludes --spatial-input; offline evaluation takes no model.

Use the SSL teacher/student branch requested below. Pure offline evaluation neither loads nor needs a checkpoint.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none` (unset).

### `--spatial-input`

- **Purpose:** Completed verified spatial block-grid product; excludes --checkpoint. Fixed views support whole-image inference and augmentation none only.

The verified numerical contract must match layer, norm, branch, geometry and positional policy. Storage provenance alone is not a numerical mismatch.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`

### `--feature-branch`

- **Purpose:** Checkpoint branch: teacher (EMA teacher) | student. A cache must match; predict inherits the fitted head setting when omitted.

For prediction an omitted parser default is resolved from the fitted head; explicitly supplying a conflicting branch is rejected.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `teacher` Values: `teacher | student`.

### `--feature-layers`

- **Purpose:** Ordered complete transformer block path(s), e.g. `blocks.2,blocks.11`. Discover accepts exactly one block; semantic train and predict accept multiple sources for fusion. Mutually exclusive with `--feature-layer-preset`. Omitted: last block for train, fitted identity for predict.

Layer numbering follows the selected architecture. Explicit paths record `source_preset=null`, distinct from a preset even when the resolved paths match. A same-width descriptor from a different block is not interchangeable.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`: last complete block for discover/train; predict inherits fitted head. Values: `one or more complete blocks.N`.

### `--feature-layer-preset`

- **Purpose:** Named ordered selection for semantic train and predict: `last`, `last4` or `distributed4`, resolved against actual backbone depth. Mutually exclusive with `--feature-layers`.

Omitted training canonicalizes to `last`; prediction and resume inherit the fitted selector identity. An explicit conflicting preset fails even when both selections resolve to the same paths.

- **Applies to:** `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `last | last4 | distributed4`.

### `--feature-aggregation`

- **Purpose:** Fusion aggregation: `per-layer`, `mean`, `concat` or `weighted-sum`. Multiple-source single-stage fusion defaults to `concat`; single-source single-stage and all same-grid/multi-scale recipes require `per-layer`.

Prediction and resume inherit the fitted recipe; explicit incompatible combinations fail before output activation. Only per-layer raw sources are cached or consumed from explicit spatial products.

- **Applies to:** `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `per-layer | mean | concat | weighted-sum`.

### `--feature-fusion`

- **Purpose:** Spatial fusion route: `single-stage` (default), `same-grid` or `multi-scale` (bounded scales from 4 to 0.5). This is a fusion option, not a head architecture option.

Prediction and resume inherit the fitted recipe; explicit conflicts fail. `same-grid`/`multi-scale` are nonlinear trainable fusion, so using them with a linear head is not a linear probe of frozen raw features. Frozen-backbone runs cache only raw per-layer sources; fitted fusion remains trainable and is saved and selected with the task head.

- **Applies to:** `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none` for discover/train/predict and default `single-stage` for regions. Values: `single-stage | same-grid | multi-scale`.

### `--feature-norm`

- **Purpose:** Feature normalization: backbone | none. backbone applies the checkpoint final norm to block descriptors, never to attention K. Predict inherits the fitted head setting when omitted.

The norm is part of the fitted numerical feature contract, not a display preference.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `backbone` Values: `backbone | none`.

### `--extract-size`

- **Purpose:** Network side length: auto (checkpoint training size) or a positive patch-compatible integer. A cache must match the stored size.

Prediction always uses the fitted head size, so `predict` hides this option and rejects an explicit value instead of silently matching it. This is separate from source-space tile size.

For example, fitting at 448 with native-224 weights records position resampling; prediction must reproduce that contract. This is separate from source-space tile size.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `auto` Values: `auto | positive patch-compatible integer`.

### `--input-images-dir`

- **Purpose:** Root image directory. Required with --checkpoint. CSV image paths are root-relative without basename fallback; with a cache, originals are used only for requested RGB exports.

Do not place output inside this root, even if the selected CSV uses only some images. Offline evaluation uses product identities without RGB decoding.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`

### Task and algorithm

### `--inference-mode`

- **Purpose:** Prediction geometry: whole (one padded whole-image view) | sliding (source-space windows with averaged logits). sliding needs a checkpoint, original RGB and --tile-size.

Neither mode changes the network size stored in the head. Sliding requires checkpoint plus original RGB and a tile size.

- **Applies to:** `predict`
- **Type / default / values:** `str`; default `whole` Values: `whole | sliding`.

### `--tile-size`

- **Purpose:** Positive square window side in original pixels; required only for sliding. Independent of fitted network size; at most 4096 planned windows per image.

Edge windows are anchored to cover the image boundary; support-aware accumulation averages logits, not already discretized labels.

- **Applies to:** `predict`
- **Type / default / values:** `int`; default `none`; required for sliding.

### `--tile-overlap`

- **Purpose:** Sliding window overlap in [0,1); explicitly passing it in whole mode is rejected. Logits are averaged before deriving labels and regions.

The default is inactive in whole mode. An explicit sliding setting is not a region-connectivity control.

- **Applies to:** `predict`
- **Type / default / values:** `float`; default `0.25` Values: `0 <= value < 1`.

### `--connectivity`

- **Purpose:** Same-class region connectivity: 4 | 8. Predict uses it when extracting counts and scored regions from the final class PNG. Evaluate inherits the saved setting unless overridden; an override recomputes counts only, while AP still uses the saved scored regions. Neither mode changes class PNGs or pixel metrics.

Offline count recomputation cannot invent probability scores. Pixel metrics and discovery proposal connectivity are independent of this option.

- **Applies to:** `predict`, `evaluate`, `exemplar`
- **Type / default / values:** `int` in `predict` (default `8`); `int` in `evaluate` (default `none`).

### `--tta-scales`

- **Purpose:** Extra network sizes for multi-scale test-time augmentation; the fitted head size is always included and duplicates are refused. Order is fixed: per-scale logits, per-scale softmax, then a probability average over the scales that support each pixel, then refinement, argmax and region filtering. Logits are never averaged across scales because their magnitudes differ.

Every extra scale must reproduce the fitted contract except size-derived geometry (`input_hw`, `grid_hw`, target positional fields): same checkpoint digest, model, branch, read layer, norm, patch size and interpolation policy. A cache stores one size, so TTA needs online encoding. Sliding TTA budgets 4096 windows per scale and 8192 across all scales per image, checked before any output cleanup, and the refusal names the smallest tile that fits.

- **Applies to:** `predict`
- **Type / default / values:** `int`; default `none` (no test-time augmentation). Values: comma-separated integer scale factors.

### `--refine-boundaries`

- **Purpose:** Boundary refinement is enabled by default before the argmax; use `--refine-boundaries none` to disable it: `guided` filters every class probability channel with a guided filter whose guide is the original RGB luma in `[0, 1]`, radius `max(1, round(0.01 * diagonal))` and `eps = 1e-3`, then clips to `[0, 1]`, renormalizes and takes the argmax inside the prediction support. The filter normalizes over supported, in-frame samples only, so unsupported holes and the canvas frame never leak into valid neighbours.

Because the published labels change, regions, counts, scores, crops and measurement inputs follow the refined mask, and provenance records `refinement = {mode, radius_rule, eps}`. Truth never enters prediction: `void_mask` is supervision input and does not affect the result. Guided refinement needs original pixels: cache prediction must provide `--input-images-dir` with verified originals, or explicitly use `--refine-boundaries none` for cache-only prediction. It is a post-hoc edge prior, not new evidence: on the strongest recorded configuration it moved Boundary IoU from `0.664` to `0.710` and left a weak 224 run almost unchanged.

- **Applies to:** `predict`
- **Type / default / values:** `str`; default `guided` Values: `none | guided`.

### `--min-region-score`

- **Purpose:** Drop predicted same-class regions whose mean class probability is strictly below this value. The score is the mean probability of the region's own class over its pixels, the same value written to `objects.csv`.

Zero keeps every region. A rejected region's pixels become background, so `labels/`, `objects.csv`, counts and crops stay consistent; kept regions are unchanged and renumbered without gaps. This is a post-argmax region filter, not calibrated instance confidence, and it is recorded in `run_provenance.json` and the per-image region diagnostics. Rejected pixels still count as prediction support.

- **Applies to:** `predict`
- **Type / default / values:** `float`; default `0.5` Values: finite `0 <= value <= 1`.

### `--min-region-area-fraction`

- **Purpose:** Drop predicted regions whose area is strictly smaller than this fraction of every source-canvas pixel. Equality is kept.

Zero keeps every region. The fraction replaces the absolute pixel area on purpose: the same value means roughly the same thing across image sizes. Rejected pixels become background exactly as for --min-region-score, and both filters are recorded together.

- **Applies to:** `predict`
- **Type / default / values:** `float`; default `0` (disabled). Values: finite `0 <= value <= 1`.

### Device and parallelism

### `--device`

- **Purpose:** Device: auto | cpu | cuda | mps. Used for the frozen encoder; the linear head and source-space scoring run on CPU. Inactive on pure offline paths.

auto follows the project device-selection policy. Choosing an accelerator does not constitute evidence that its numerical/replay behavior has been accepted. The run log reports `encoder_device` and `head_device` separately: the linear head always trains on CPU, and a spatial cache reports `none (spatial cache)` because no encoder runs.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `auto` Values: `auto | cpu | cuda | mps`.

### `--batch-size`

- **Purpose:** Positive checkpoint encoding batch size. Training uses rows per optimizer update and retains the last incomplete batch; predict batches prepared windows.

It is not an object count or a sliding-window limit. Changing training batch size changes the update schedule and cannot silently reuse an incompatible recovery trajectory.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `int`; default `32`

### `--num-workers`

- **Purpose:** Image/view loader workers (nonnegative); 0 loads synchronously on the caller. Results retain request order; inactive for cached numeric reads and pure offline evaluation.

Workers prepare image views; model encoding stays on the caller. Separate from the numerical thread budget below.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `int`; default `4`

### `--cpus`

- **Purpose:** Per-stage CPU threads for PyTorch/BLAS and numerical postprocessing. Default 8; <=0 keeps library defaults. Separate from image-loading --num-workers.

A numerical stage budget does not cap the entire process tree or convert model work into image-worker processes.

- **Applies to:** all
- **Type / default / values:** `int`; default `8`

### Output and safety

### `--resume`

- **Purpose:** Continue this same request in `--out-dir` using authenticated recovery state; incompatible with `--overwrite` and permits one active writer.

`segment` prediction/evaluation resumes from verified state; training resumes from resumable snapshots. Recovery never reports an incomplete run as complete.

- **Applies to:** `semantic train`, `semantic predict`, `semantic evaluate`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Validates unchanged request/source/condition identity before reuse, rejects changed or foreign state before output activation, and only reuses authenticated completed rows. `--resume` is incompatible with `--overwrite`.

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

### `--save-object-crops`

- **Purpose:** Pass an explicit value: `--save-object-crops separate` saves one tight RGBA PNG per discovery candidate, semantic region, or region cluster component; `--save-object-crops sheet` restores all regions to their original relative positions and crops the collective tight bounding box; `--save-object-crops megacrops --megaregion-distance-px 5` does this separately for each spatial distance group. Omission or `none` disables exports. The former bare flag is rejected. All enabled modes require original RGB; cached sources need --input-images-dir and matching image hashes.

Sheet and megacrops preserve source positions, native RGB and union alpha; they do not rearrange parts, rescale, fill gaps or add labels. A single crop is unchanged; zero regions write no crop. For `group/a.jpg`, sheet writes `crops/group/a.png`, megacrops writes `crops/group/a-megaregion-0001.png` etc., and separate retains `crops/group/a-<object_id>.png`. Each merged export entry retains source offsets and adds `sheet_bbox_xywh` relative to its merged crop; megacrops also records `megaregion_id`. objects.csv retains source offsets and the shared crop path.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | separate | sheet | megacrops`.

### `--megaregion-distance-px`

- **Purpose:** Merge regions across classes if their nearest foreground pixel centres are within the threshold (inclusive), transitively: A near B and B near C forms one group even if A is far from C. A distance of 2 can bridge a one-background-pixel straight gap; 0 only joins overlapping masks. Numerical masks, RLEs, alpha, scores and original counts remain unchanged. Groups may join nearby specimens through intermediate fragments and are not guaranteed insect counts.

Prediction/evaluation `per_image.csv` adds `megaregion_count` and `megaregion_distance_px` next to region/candidate counts. regions JSON records the distance and each group's ID, object IDs and source bbox. Evaluation uses the saved distance (legacy products default to 5.0) and its resolved connectivity; count-reference metrics retain region/candidate counts. Metric CSVs group attributes as identity/coverage, pixel overlap, foreground errors, boundary/distance, counts/empty cases. Names and existing values stay unchanged; confusion axes retain class order.

Candidate overlaps are preserved. Semantic parts are cropped as regions, without treating their sum as a specimen count. Crop mode is recorded in provenance and does not change numerical masks, RLEs, scores or counts. Sheets are inspection exports, not source-coordinate masks or measurement inputs.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `float`; default `5.0` Values: finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none. Values: values:** finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none.

### `--save-masked-image`

- **Purpose:** `none` saves no masked-image export. `black` preserves the original RGB background and paints supported predicted foreground solid black. `binary` shows foreground white and background black without requiring original RGB. `color` paints each class or region cluster with its deterministic class color on a black canvas; background label 0 stays black and `color` needs no original RGB. Unsupported pixels use a gray checkerboard.

Pass the value directly, for example `--save-masked-image color`. This display does not replace the lossless class PNG plus support required for evaluation. Only `black` requires original RGB and cache image identity checks; `binary` and `color` work from cached masks alone.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | black | binary | color`.

### `--save-overlay`

- **Purpose:** `none` saves no overlay. `color` draws class-colored boundaries and object IDs on original RGB. `color-fill` additionally blends each class or cluster with a translucent class-colored fill (alpha 0.45) plus contours and IDs on the original RGB. `monochrome` draws black boundaries with a white outer line and black/white ID labels on the same RGB background.

Pass the value directly, for example `--save-overlay color-fill`. All non-`none` modes require original RGB; cached sources need `--input-images-dir` and matching image bytes. Use class PNG/support for arithmetic; overlays are not calibrated probabilities.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | color | color-fill | monochrome`.

### `--output-bbox-format`

- **Purpose:** Object CSV box columns: xywh | xyxy. Only the CSV representation changes; stored region RLE and COCO boxes keep the product convention.

xywh writes origin and extent; xyxy writes half-open source-coordinate corners.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `xywh` Values: `xywh | xyxy`.

### `--coco-representation`

- **Purpose:** Additive COCO instances export for semantic prediction, discover prediction runs and regions: `merged` | `components` | `both` (default). `both` writes separate `coco_instances.merged.json` and `coco_instances.components.json`; default files use compressed RLE masks and preserve task extension identities. `--coco-mask-format` controls optional polygon compatibility files orthogonally.

The manifest gains authenticated `coco_exports` paths, hashes and counts; historical products without the key remain readable. Offline evaluation leaves reject an explicit value.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `both`. Values: `merged | components | both`.

### `--coco-mask-format`

- **Purpose:** COCO mask encoding for selected exports: `rle` (default, lossless compressed RLE), `polygon` (compatibility polygon lists only), or `both` (separate RLE and polygon files). Default `rle` writes the existing `coco_instances.<representation>.json` files unchanged; polygon files use `coco_instances.<representation>.polygon.json` and manifest export keys `<representation>.polygon`.

Polygon conversion traces deterministic pixel-edge closed rings at integer coordinates in `[0, width] x [0, height]`, preserves task extension identities and scores, and verifies rasterization round-trip against the filled mask. Interior holes are filled deterministically because COCO polygon lists cannot represent holes: filled annotations carry `polygon_fidelity="holes_filled"` and `filled_hole_pixels` extensions with bbox/area recomputed for the filled polygon; polygon file info and manifest records carry `polygon_fidelity="exact_or_holes_filled"`, `hole_annotation_count` and `filled_hole_pixels`. All annotations in one polygon file remain polygon lists (never mixed with RLE), while separate RLE files stay exact and authoritative. Polygon COCO JSON is not LabelMe native format and still needs COCO-to-LabelMe conversion. Offline evaluation leaves reject an explicit value.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `rle`. Values: `rle | polygon | both`.

## Inputs

- **Model and source:** `--head` restores the fitted branch, selector, fusion recipe, norm and network size. Exactly one of `--checkpoint` or `--spatial-input` is required; cached prediction supports whole-image inference only.
- **Target selection:** `--input-data` selects rows with an `image` column; image keys must match cache/product keys exactly. `--categories` filters the full saved class schema to exact names after prediction without renumbering channels.
- **Inference controls:** `--inference-mode sliding` uses `--tile-size`/`--tile-overlap` for source-space tiling; `--tta-scales` averages per-scale softmax probabilities; `--refine-boundaries guided` runs an RGB-luma guided filter and therefore needs original RGB pixels.
- **Region filtering and exports:** `--min-region-score` and `--min-region-area-fraction` drop low-confidence/tiny same-class regions and turn rejected pixels into background so masks, regions, counts and crops agree. `--save-object-crops`, `--save-masked-image` and `--save-overlay` need verified RGB; COCO exports are additive views.

## Outputs

- Publishes a finalized task-owned prediction product under `--out-dir` with lossless class PNGs, explicit support, scored RLE regions, `prediction_manifest.json`, provenance and completion metadata.
- With `--categories Head`, unselected labels are background in published prediction outputs while the full class map and support are preserved; provenance records retained names and filtering scope.
- Prediction journals record `semantic_fusion_binding = {feature, recipe}`; conflicting, old or changed bindings are refused before activation with a fresh-output-directory message.
- RGB inspection exports (`masked/`, `overlay/`, `crops/`) are explicit views only; binary masks do not require RGB, and crop modes need verified RGB.

## Notes

- Head final factors refer to the original patch grid; decoder factors 2x/4x and fusion outputs are resized to the linear grid without unintended second enlargement.
- With a cache, provide verified `--input-images-dir` or explicitly select `--refine-boundaries none`; guided refinement needs original pixels.
- Only explicit `--head-arch linear` runs as a linear probe; saved decoder heads are never reinterpreted as linear heads. Fusion supports `single-stage` fixed `per-layer`/`mean`/`concat`; `same-grid`, `multi-scale` and `weighted-sum` recipes are not silently accepted as linear prediction.
- Never claim optional outputs were generated or combine edited masks with old RLE scores; use a new output directory for changed inputs or recipes.
