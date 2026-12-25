# otuformer downstream segment regions

[English](downstream-segment-regions.md) | [中文](downstream-segment-regions.cn.md)

## Purpose

Cluster frozen patch descriptors or Part-DINO-style regions, fit or reuse cross-image prototypes, and evaluate saved region products offline. Clusters are region groups, not verified anatomical parts; outputs are lossless masks and scored regions in original-image coordinates with explicit support and provenance.

## Examples

```sh
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --out-dir regions-full
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --method part-dino --k 8 --foreground-source alpha --out-dir regions-parts
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --foreground-source coco_truth --coco-foreground masks.json --foreground-categories Head --k 8 --out-dir parts-coco
otuformer downstream segment regions --spatial-input cache --method patch --k 4 --foreground-source full_image --reference-data reference.csv --n-reference 6000 --out-dir regions-fit
otuformer downstream segment regions --spatial-input cache --prototypes regions-fit/prototypes.npz --foreground-source full_image --out-dir regions-reuse
otuformer downstream segment regions --predictions regions-fit --truth-data test.csv --coco-instances parts.json --categories Head --assume-annotations-complete --out-dir regions-eval
```

Replace category names and paths with those present in your complete truth data. Offline evaluation uses `--predictions` and does not load a model.

## Parameters

### Input and identity

### `--input-data`

- **Purpose:** Selection CSV with an image column. Discovery defaults to the truth list when supplied, otherwise all source images; predict defaults to all source images.

An explicit prediction selection may be larger than the truth list. Evaluation still uses exactly the explicit truth rows, never a silently reduced subset.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`


### `--reference-data`

- **Purpose:** Human reference CSV (one row per reference), canonicalized in memory to the frozen manifest identity without hand-writing JSON. Mutually exclusive with `--reference-manifest`; online inference requires exactly one reference source and offline evaluation rejects both.

`--foreground-source` selects annotation supports (inline mask/box/point columns or `--coco-instances` annotation resolution), RGBA alpha, or explicit full-image; plain RGB with no annotation data never silently becomes full-image.

- **Applies to:** `regions`, `exemplar`
- **Format / minimum fields:** CSV requires `image` relative to `--input-images-dir`; optional `id`, `annotation_id`, `species`; inline supports `mask` relative to the CSV, COCO-xywh `box_x`/`box_y`/`box_w`/`box_h`, and `point_x`/`point_y`. Unknown columns, duplicate keys/non-empty annotation IDs, partial support families, unsafe paths and dimension mismatches reject.
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** `--categories` must name exactly one concept. CSV raw bytes/path/source kind and canonical manifest digest join the request/resume binding before preflight; changed CSV bytes or path reject reuse. Reference/target/calibration overlap includes CSV image paths even when `id` aliases them.


### `--n-reference`

- **Purpose:** Absolute number of reference images to sample for cross-image fitting, capped at available rows. Requested and actual counts, seed, selected keys, image digests and foreground identities are recorded in `prototypes.npz` metadata and provenance.

Explicit use requires `--reference-data`; it is inactive for offline evaluation.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `6000`: positive.


### `--prototypes`

- **Purpose:** Explicit saved `prototypes.npz` to load for query assignment. It is never auto-reused from an output directory; omitted method, K, region parameters, feature selectors, normalization, size and fixed fusion recipe inherit artifact metadata, while explicit conflicts fail before output.

Feature identity comparison allows provenance-only `mode` and `product_id` differences; numerical identity, exact single-stage aggregation recipe, output width, region resolution, region parameters and foreground policy must match.

- **Applies to:** `regions`
- **Type / default / values:** `Path`; default `none`


### `--predictions`

- **Purpose:** Finalized prediction product directory for offline evaluation. Discover and semantic evaluation accept a finalized partial product where supported; regions offline evaluation requires a complete region prediction product and rejects partial products. No model is loaded; output must be separate from this product.

For joint discovery use <run>/predictions; for standalone discovery use the run root itself. Edited artifacts with stale or contradictory contents are rejected.

- **Applies to:** `discover`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).

### Feature source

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


### `--feature-norm`

- **Purpose:** Feature normalization: backbone | none. backbone applies the checkpoint final norm to block descriptors, never to attention K. Predict inherits the fitted head setting when omitted.

The norm is part of the fitted numerical feature contract, not a display preference.

- **Applies to:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `backbone` Values: `backbone | none`.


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

### Region discovery

### `--method`

- **Purpose:** Region discovery method: `patch` clusters frozen spatial patch descriptors; `part-dino` generates structure-only RAMP/watershed regions and pools frozen descriptors.

With `--prototypes`, an omitted method inherits the artifact; an explicit conflicting method is rejected before output. Full-image patch clustering is exploratory and is not object discovery; discovered clusters are not anatomical part labels.

- **Applies to:** `regions`
- **Type / default / values:** `str`; default `patch`. Values: `patch | part-dino`.


### `--k`

- **Purpose:** Number of discovered clusters; a fixed convenience default overridable by the user and never inferred from truth.

With `--prototypes`, an omitted value inherits the stored artifact and an explicit conflict is rejected.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `8`: positive.

### Foreground

### `--foreground-source`

- **Purpose:** Select how reference foreground support is derived: `annotation` uses CSV/manifest annotation supports or COCO resolution; `alpha` uses the RGBA alpha channel with shared regions alpha-foreground semantics; `full-image` uses every pixel including background as reference support and still emits a normal pixel mask/derived boxes, reported separately and never coerced to mask.

`auto` (the default) resolves annotation when any CSV support data, non-empty `annotation_id`, or explicit `--support-type` is present; it never falls back to alpha for supplied, partial or ambiguous annotation data. Without those inputs, valid non-empty RGBA alpha resolves `alpha`; plain RGB with no supports rejects and requires explicit `full-image` (background is never guessed). Manifest `auto` requires a unique matching calibration condition; resolved values are persisted, never `auto`.

- **Applies to:** `regions`, `exemplar`
- **Type / default / values:** `str`; default `alpha`. Values: `alpha | coco_truth | full_image | full-image`.
- **Constraints / effects:** `--support-type` is valid only with `foreground_source=annotation`. Explicit `alpha`/`full-image` require empty CSV support columns and reject supplied support data; alpha requires an RGBA image with non-empty foreground (invalid alpha follows the multi-reference removal rule); full-image has no geometry-invalid support. For annotation with no inline support, COCO resolution requires explicit `--support-type mask|box` (point is CSV-only) and `--coco-instances`.


### `--coco-foreground`

- **Purpose:** COCO instances JSON supplying original-space foreground masks for `--foreground-source coco_truth`. Selected category names filter the non-crowd instance union; crowd and ignored regions are never foreground.

The foreground source and its digest/category evidence are recorded as oracle provenance. This option is inactive for other foreground sources and is separate from evaluation truth `--coco-instances`: foreground COCO supplies model-input masks only, while truth COCO supplies evaluation supervision and completeness/void rules.

- **Applies to:** `regions`
- **Type / default / values:** `Path`; default `none`


### `--foreground-categories`

- **Purpose:** Repeatable exact COCO category name used by `--foreground-source coco_truth`; omitted uses all named categories. Unknown names fail before output.

Categories are matched by exact name and recorded in the foreground identity; no implicit category mapping or ignore protocol is applied.

- **Applies to:** `regions`
- **Type / default / values:** `str`; repeatable; default `none`: all named categories.

### Region generation

### `--region-resolution`

- **Purpose:** Part-DINO only (patch clustering records the option but always projects patches in model-view coordinates). Working resolution for Part-DINO-style regions: `model-view` uses the recorded model-view trace view; `original` uses the original source canvas. Original resolution uses the default `--ramp-width 5`, `--watershed-min-distance 2` and `--min-region-area 10` unless explicit pixel values are supplied.

With `--prototypes`, omitted resolution inherits the artifact and explicit conflicts fail before output. Categorical region labels are projected with nearest-neighbor rules, never interpolated.

- **Applies to:** `regions`
- **Type / default / values:** `str`; default `model-view`. Values: `model-view | original`.


### `--ramp-width`

- **Purpose:** Part-DINO only (inactive for patch clustering). RAMP one-dimensional max/min filter width in working pixels (reference default 5). Pixel parameters are literal working-resolution pixels and never silently rescaled; original-resolution fitting uses the default when omitted.

With `--prototypes`, omitted values inherit the stored artifact.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `5`: positive.


### `--watershed-min-distance`

- **Purpose:** Part-DINO only (inactive for patch clustering). Minimum Chebyshev separation between deterministic foreground watershed seeds in working pixels (reference default 2), with the reference border-exclusion and flat-basin handling.

This project-owned foreground-only priority-flood watershed uses entry-time FIFO plateau ties and monotone flood levels. With `--prototypes`, omitted values inherit the stored artifact.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `2`: nonnegative.


### `--min-region-area`

- **Purpose:** Part-DINO only (inactive for patch clustering). Regions smaller than this many working pixels are iteratively absorbed into the adjacent region with nearest unnormalized area-weighted normalized-pixel mean, or removed when no adjacent region exists; 0 disables absorption.

The prototype-fit 999-region safeguard applies only while fitting prototypes; query assignment uses uncapped absorbed regions. With `--prototypes`, omitted values inherit the stored artifact.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `10`: nonnegative.


### `--megaregion-distance-px`

- **Purpose:** Merge regions across classes if their nearest foreground pixel centres are within the threshold (inclusive), transitively: A near B and B near C forms one group even if A is far from C. A distance of 2 can bridge a one-background-pixel straight gap; 0 only joins overlapping masks. Numerical masks, RLEs, alpha, scores and original counts remain unchanged. Groups may join nearby specimens through intermediate fragments and are not guaranteed insect counts.

Prediction/evaluation `per_image.csv` adds `megaregion_count` and `megaregion_distance_px` next to region/candidate counts. regions JSON records the distance and each group's ID, object IDs and source bbox. Evaluation uses the saved distance (legacy products default to 5.0) and its resolved connectivity; count-reference metrics retain region/candidate counts. Metric CSVs group attributes as identity/coverage, pixel overlap, foreground errors, boundary/distance, counts/empty cases. Names and existing values stay unchanged; confusion axes retain class order.

Candidate overlaps are preserved. Semantic parts are cropped as regions, without treating their sum as a specimen count. Crop mode is recorded in provenance and does not change numerical masks, RLEs, scores or counts. Sheets are inspection exports, not source-coordinate masks or measurement inputs.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `float`; default `5.0` Values: finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none. Values: values:** finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none.

### Evaluation and reporting

### `--truth-data`

- **Purpose:** Explicit truth CSV with an image column and complete selected-category annotations. For discovery this enables joint evaluation or selects offline evaluation rows.

A truth row without a successful prediction produces incomplete coverage and exit 1, not a reduced-subset aggregate.

- **Applies to:** `discover`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).


### `--coco-instances`

- **Purpose:** COCO instances JSON with two roles: resolves reference annotation mask/box supports for `--reference-data --foreground-source annotation` when inline support is empty, and supplies target truth masks with `--truth-data`. It appears in Input data before task/evaluation options.

Reference lookup matches exact normalized relative CSV `image` keys to COCO `images.file_name` (duplicate normalized COCO image entries reject; no basename fallback), requires a unique concept category from single `--categories`, and uses supplied `annotation_id` (canonical decimal integer strings compare numerically, otherwise exact string) or requires exactly one concept annotation on that image (zero/multiple reject). Inline CSV support takes precedence per row; COCO segmentation supplies mask, COCO `bbox` (xywh) supplies box, and COCO keypoints are unsupported. COCO presence alone for truth does not force annotation reference resolution.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`.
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

### Runtime and reproducibility

### `--seed`

- **Purpose:** Random seed (nonnegative integer) for ordering and seeded views. Discovery uses deterministic dense-solver orientation and ties.

Training initializes the linear head from the run seed and restores saved RNG state on resume.

- **Applies to:** `discover`, `train`, `regions`
- **Type / default / values:** `int`; default `42`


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

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `regions`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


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


### `--resume`

- **Purpose:** Continue this same request in `--out-dir` using authenticated recovery state; incompatible with `--overwrite` and permits one active writer.

`segment` prediction/evaluation resumes from verified state; training resumes from resumable snapshots. Recovery never reports an incomplete run as complete.

- **Applies to:** `regions`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Validates unchanged request/source/condition identity before reuse, rejects changed or foreign state before output activation, and only reuses authenticated completed rows. `--resume` is incompatible with `--overwrite`.


### `--save-object-crops`

- **Purpose:** Pass an explicit value: `--save-object-crops separate` saves one tight RGBA PNG per discovery candidate, semantic region, or region cluster component; `--save-object-crops sheet` restores all regions to their original relative positions and crops the collective tight bounding box; `--save-object-crops megacrops --megaregion-distance-px 5` does this separately for each spatial distance group. Omission or `none` disables exports. The former bare flag is rejected. All enabled modes require original RGB; cached sources need --input-images-dir and matching image hashes.

Sheet and megacrops preserve source positions, native RGB and union alpha; they do not rearrange parts, rescale, fill gaps or add labels. A single crop is unchanged; zero regions write no crop. For `group/a.jpg`, sheet writes `crops/group/a.png`, megacrops writes `crops/group/a-megaregion-0001.png` etc., and separate retains `crops/group/a-<object_id>.png`. Each merged export entry retains source offsets and adds `sheet_bbox_xywh` relative to its merged crop; megacrops also records `megaregion_id`. objects.csv retains source offsets and the shared crop path.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | separate | sheet | megacrops`.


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

- **Images:** checkpoint runs require `--input-images-dir`; alpha foreground requires original RGBA pixels and is rejected with cache-only spatial input.
- **Reference data:** `--reference-data` selects rows for cross-image prototype fitting; prediction rows remain separate and any overlap is recorded as in-reference rather than independent held-out generalization.
- **Foreground:** `--foreground-source` selects `alpha` (default RGBA), `coco_truth` (`--coco-foreground` plus optional `--foreground-categories`), or `full_image`/`full-image` (patch method only).
- **Truth and saved products:** `--truth-data` with `--coco-instances` supplies evaluation truth; offline `--predictions` accepts only finalized region products.

## Outputs

- **Regions:** writes original-coordinate masks, support, scored region RLE and region metadata for each selected image.
- **Prototype fit:** `--reference-data` writes `prototypes.npz` with reference keys, digests and fitting metadata; reuse requires `--prototypes` explicitly and never auto-reuses an output directory.
- **Evaluation:** fixed summary/metrics/per-image/boundary/coverage reports and provenance; failures leave incomplete runs explicit.
- **Exports:** optional RGB/COCO/crop exports are additive views of the finalized region product.

## Notes

- Part-DINO rejects `full-image`/`full_image` foreground and requires alpha, COCO truth, or a spatial source; patch clustering accepts all supported foreground sources.
- `--watershed-min-distance` and `--min-region-area` affect only Part-DINO postprocessing; omitted prototype values inherit the stored artifact.
- Region clusters are group identities, not anatomical homology claims or instance segmentation.
- Changing foreground, method, `k` or prototype inputs requires a new output directory; `--resume` is incompatible with `--overwrite`.
