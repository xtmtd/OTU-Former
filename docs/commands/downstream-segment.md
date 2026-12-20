# otuformer downstream segment

[English](downstream-segment.md) | [中文](downstream-segment.cn.md)

## Purpose

Discover class-agnostic foreground with MaskCut-style bounded proposals, or fit one frozen-backbone linear head for mutually exclusive pixel classes. Both workflows publish lossless masks in original-image coordinates, explicit prediction support, scored region RLE and enough identity information for offline evaluation.

For unsupervised region discovery, cluster frozen patch descriptors or Part-DINO-style regions without training; clusters are region groups, not verified anatomical parts, and full-image patch mode is exploratory, not object discovery.

Discovery candidates, semantic connected regions and physical specimens are different quantities. The discovery descriptors, orientation and stopping defaults remain provisional until the named real-data development gates are completed. Software checks do not establish model quality, six-object recall or throughput.

## Examples

Choose one leaf. Model-producing/consuming leaves take exactly one checkpoint or completed spatial product; offline evaluation takes a saved prediction product and no model.

```sh
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
otuformer downstream segment discover --predictions discovery --truth-data test.csv --coco-instances insects.json --assume-annotations-complete --out-dir discovery-eval
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir fit
otuformer downstream segment semantic predict --head fit/head.pth --spatial-input cache --refine-boundaries none --out-dir predictions
otuformer downstream segment semantic evaluate --predictions predictions --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir evaluation
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --out-dir regions-full
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --reference-manifest references.json --support-type mask --out-dir exemplar-match
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --reference-manifest references.json --support-type mask --feature-view debiased --basis-artifact basis.npz --out-dir exemplar-debiased
otuformer downstream segment exemplar --predictions exemplar-match --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir exemplar-eval
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --method part-dino --k 8 --foreground-source alpha --out-dir regions-parts
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --foreground-source coco_truth --coco-foreground masks.json --foreground-categories Head --k 8 --out-dir parts-coco
otuformer downstream segment regions --spatial-input cache --method patch --k 4 --foreground-source full_image --reference-data reference.csv --n-reference 6000 --out-dir regions-fit
otuformer downstream segment regions --spatial-input cache --prototypes regions-fit/prototypes.npz --foreground-source full_image --out-dir regions-reuse
otuformer downstream segment regions --predictions regions-fit --truth-data test.csv --coco-instances parts.json --categories Head --assume-annotations-complete --out-dir regions-eval
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --coco-representation merged --out-dir regions-merged
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --coco-mask-format both --out-dir regions-polygon
```

The standalone discovery product is `discovery/`. Adding `--truth-data` switches to joint publication under `<out-dir>/predictions` and `<out-dir>/evaluation`; subsequent offline evaluation must point at that predictions child.

These commands demonstrate the output roots, augmentation/recovery requirements, and separation between source tile size and fitted network size. Replace category names and paths with those present in your own complete truth data.

Exemplar matching consumes one frozen checkpoint or completed spatial product and an explicit frozen reference manifest. It is frozen-feature inference research, not a trained detector or instance segmenter; declared conditions and official-versus-extension methods remain separate. Masks use original-image coordinates; empty final masks report `not_found` with full image support.

```sh
# Joint discovery with a single reference class and RGB inspection exports
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --input-data all.csv --truth-data test.csv --coco-instances insects.json --categories Insect --assume-annotations-complete --save-overlay color --out-dir joint
# Re-evaluate the exact saved joint predictions, without a checkpoint
otuformer downstream segment discover --predictions joint/predictions --truth-data test.csv --coco-instances insects.json --categories Insect --assume-annotations-complete --out-dir joint-offline
# Fit one mutually exclusive parts head using fresh augmented views
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
# Resume verified latest state in place; do not pass --overwrite
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit
# Source-space tiles keep the fitted network size and average overlapping logits
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
# Drop low-confidence and tiny regions; rejected pixels become background
otuformer downstream segment semantic predict --head parts-fit/head.pth --spatial-input cache --refine-boundaries none --min-region-score 0.8 --min-region-area-fraction 0.001 --out-dir filtered
# Offline connectivity changes counts only; AP uses the original scored regions
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --connectivity 4 --out-dir tiled-eval
```

## Parameters

Common options appear once with their applicable leaves; leaf-specific options follow. `discover --predictions` is offline evaluation and does not run the encoder, image workers, discovery algorithm or RGB exports.

### General options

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

### Feature source (discover, train, predict, regions)

### `--checkpoint`

- **Purpose:** OTU-Former SSL checkpoint. Requires --input-images-dir and excludes --spatial-input; offline evaluation takes no model.

Use the SSL teacher/student branch requested below. Pure offline evaluation neither loads nor needs a checkpoint.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `Path`; default `none` (unset).

### `--spatial-input`

- **Purpose:** Completed verified spatial block-grid product; excludes --checkpoint. Fixed views support whole-image inference and augmentation none only.

The verified numerical contract must match layer, norm, branch, geometry and positional policy. Storage provenance alone is not a numerical mismatch.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `Path`; default `none`

### `--feature-branch`

- **Purpose:** Checkpoint branch: teacher (EMA teacher) | student. A cache must match; predict inherits the fitted head setting when omitted.

For prediction an omitted parser default is resolved from the fitted head; explicitly supplying a conflicting branch is rejected.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `teacher` Values: `teacher | student`.

### `--feature-layers`

- **Purpose:** Ordered complete transformer block path(s), e.g. `blocks.2,blocks.11`. Discover accepts exactly one block; semantic train and predict accept multiple sources for fusion. Mutually exclusive with `--feature-layer-preset`. Omitted: last block for train, fitted identity for predict.

Layer numbering follows the selected architecture. Explicit paths record `source_preset=null`, distinct from a preset even when the resolved paths match. A same-width descriptor from a different block is not interchangeable.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `none`: last complete block for discover/train; predict inherits fitted head. Values: `one or more complete blocks.N`.

### `--feature-layer-preset`

- **Purpose:** Named ordered selection for semantic train and predict: `last`, `last4` or `distributed4`, resolved against actual backbone depth. Mutually exclusive with `--feature-layers`.

Omitted training canonicalizes to `last`; prediction and resume inherit the fitted selector identity. An explicit conflicting preset fails even when both selections resolve to the same paths.

- **Applies to:** `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `none`. Values: `last | last4 | distributed4`.

### `--feature-aggregation`

- **Purpose:** Fusion aggregation: `per-layer`, `mean`, `concat` or `weighted-sum`. Multiple-source single-stage fusion defaults to `concat`; single-source single-stage and all same-grid/multi-scale recipes require `per-layer`.

Prediction and resume inherit the fitted recipe; explicit incompatible combinations fail before output activation. Only per-layer raw sources are cached or consumed from explicit spatial products.

- **Applies to:** `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `none`. Values: `per-layer | mean | concat | weighted-sum`.

### `--feature-fusion`

- **Purpose:** Spatial fusion route: `single-stage` (default), `same-grid` or `multi-scale` (bounded scales from 4 to 0.5). This is a fusion option, not a head architecture option.

Prediction and resume inherit the fitted recipe; explicit conflicts fail. `same-grid`/`multi-scale` are nonlinear trainable fusion, so using them with a linear head is not a linear probe of frozen raw features. Frozen-backbone runs cache only raw per-layer sources; fitted fusion remains trainable and is saved and selected with the task head.

- **Applies to:** `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `none` for discover/train/predict and default `single-stage` for regions. Values: `single-stage | same-grid | multi-scale`.

### `--feature-norm`

- **Purpose:** Feature normalization: backbone | none. backbone applies the checkpoint final norm to block descriptors, never to attention K. Predict inherits the fitted head setting when omitted.

The norm is part of the fitted numerical feature contract, not a display preference.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `backbone` Values: `backbone | none`.

### `--extract-size`

- **Purpose:** Network side length: auto (checkpoint training size) or a positive patch-compatible integer. A cache must match the stored size.

Prediction always uses the fitted head size, so `predict` hides this option and rejects an explicit value instead of silently matching it. This is separate from source-space tile size.

For example, fitting at 448 with native-224 weights records position resampling; prediction must reproduce that contract. This is separate from source-space tile size.

- **Applies to:** `discover`, `predict`, `train`, `regions`.
- **Type / default / values:** `str`; default `auto` Values: `auto | positive patch-compatible integer`.

### `--input-images-dir`

- **Purpose:** Root image directory. Required with --checkpoint. CSV image paths are root-relative without basename fallback; with a cache, originals are used only for requested RGB exports.

Do not place output inside this root, even if the selected CSV uses only some images. Offline evaluation uses product identities without RGB decoding.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `Path`; default `none`

### Runtime and reproducibility

### `--seed`

- **Purpose:** Random seed (nonnegative integer) for ordering and seeded views. Discovery uses deterministic dense-solver orientation and ties.

Training initializes the linear head from the run seed and restores saved RNG state on resume.

- **Applies to:** `discover`, `train`, `regions`.
- **Type / default / values:** `int`; default `42`

### `--device`

- **Purpose:** Device: auto | cpu | cuda | mps. Used for the frozen encoder; the linear head and source-space scoring run on CPU. Inactive on pure offline paths.

auto follows the project device-selection policy. Choosing an accelerator does not constitute evidence that its numerical/replay behavior has been accepted. The run log reports `encoder_device` and `head_device` separately: the linear head always trains on CPU, and a spatial cache reports `none (spatial cache)` because no encoder runs.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `str`; default `auto` Values: `auto | cpu | cuda | mps`.

### `--batch-size`

- **Purpose:** Positive checkpoint encoding batch size. Training uses rows per optimizer update and retains the last incomplete batch; predict batches prepared windows.

It is not an object count or a sliding-window limit. Changing training batch size changes the update schedule and cannot silently reuse an incompatible recovery trajectory.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `int`; default `32`

### `--num-workers`

- **Purpose:** Image/view loader workers (nonnegative); 0 loads synchronously on the caller. Results retain request order; inactive for cached numeric reads and pure offline evaluation.

Workers prepare image views; model encoding stays on the caller. Separate from the numerical thread budget below.

- **Applies to:** `discover`, `train`, `predict`, `regions`.
- **Type / default / values:** `int`; default `4`

### `--cpus`

- **Purpose:** Per-stage CPU threads for PyTorch/BLAS and numerical postprocessing. Default 8; <=0 keeps library defaults. Separate from image-loading --num-workers.

A numerical stage budget does not cap the entire process tree or convert model work into image-worker processes.

- **Applies to:** all
- **Type / default / values:** `int`; default `8`

### Shared truth and evaluation options

### `--coco-instances`

- **Purpose:** COCO JSON with original-image instance masks and category names. Required for training and truth evaluation; boxes alone are not pixel supervision.

Selected-category overlap/crowd affects pixel eligibility; formal instance AP retains the original instance protocol. For `regions`, this file is evaluation truth, not model-input foreground; oracle foreground uses `--coco-foreground` with `--foreground-source coco_truth`.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`.
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate`, `train` (required).

### `--categories`

- **Purpose:** Repeatable exact category name. Training defaults to all named COCO categories; selecting names defines the model's foreground channels. Discovery accepts exactly one reference class, required for a multi-category source.

Predict defaults to all trained classes. `--categories Head` filters final predictions after full-model competition, sets other class pixels to background and removes their objects; it does not rerun argmax on fewer channels or reduce encoder work. Multiple names are deduplicated in saved schema order. Original class IDs, full class map and support are retained; selected names are recorded in provenance and diagnostics. All exports, region counts and distance groups follow the filtered result. Unknown names fail before output cleanup.

Evaluate defaults to all saved classes; `--categories Head` selects report classes and foreground averages, with original IDs/order. It still loads complete truth and counts Head predictions on another class as false positives and Head truth predicted as another class as false negatives. Per-class overlap, boundary/distance, coverage, COCO AP and region/group counts concern selected classes. `pixel_accuracy` and confusion matrices remain full-schema and use all eligible pixels; the background per-class row also remains global. Foreground error decomposition is selected-versus-rest, so confusion within a multi-class selected set appears in per-class overlap metrics, not this binary foreground decomposition. Explicit `--counts-reference` values must refer to the selected subset, not all classes. Provenance records the report scope; requesting classes removed by predict emits a warning because results then measure the filtered artifact, not the model's original performance for those classes.

Training class IDs are background 0 followed by selected names. Prediction retains the saved schema; it does not infer classes from observed PNG IDs. To inspect Head without losing the other predictions, predict all classes once and pass `--categories Head` only to evaluate.

```bash
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

- **Applies to:** `discover`, `train`, `predict`, `evaluate`, `regions`.
- **Type / default / values:** `str`; default `none`: mode-dependent.

### `--assume-annotations-complete`

- **Purpose:** Confirm no selected-category annotations are missing in supervised rows without an explicit status. CSV `annotation_status=complete` is read automatically; explicit partial/unknown status fails supervised training rather than being overridden. In regions evaluation, explicit partial/unknown rows are accepted as annotated-only with background excluded; empty supervised rows still need `confirmed_empty=true`.

The reader automatically validates image/annotation presence, shape and categories, but cannot infer whether a visible object was missed by an annotator. This flag declares completeness rather than filling missing labels. Training needs completeness for both train and validation; pure prediction does not.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`.
- **Type / default / values:** `bool`; default `false`.

### `--input-bbox-format`

- **Purpose:** Input COCO box convention: xywh | xyxy | auto. auto requires one uniquely valid interpretation across selected boxes; ambiguous boxes are rejected.

For xywh, values are x, y, width, height; for xyxy they are x0, y0, x1, y1. Converted boxes remain tied to original-image geometry.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`.
- **Type / default / values:** `str`; default `xywh` Values: `xywh | xyxy | auto`.
- **Constraints / effects:** xywh is the COCO default, xyxy uses corner coordinates, auto detects from the file.

### `--predictions`

- **Purpose:** Finalized prediction product directory for offline evaluation. Discover and semantic evaluation accept a finalized partial product where supported; regions offline evaluation requires a complete region prediction product and rejects partial products. No model is loaded; output must be separate from this product.

For joint discovery use <run>/predictions; for standalone discovery use the run root itself. Edited artifacts with stale or contradictory contents are rejected.

- **Applies to:** `discover`, `evaluate`, `regions`.
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).

### `--truth-data`

- **Purpose:** Explicit truth CSV with an image column and complete selected-category annotations. For discovery this enables joint evaluation or selects offline evaluation rows.

A truth row without a successful prediction produces incomplete coverage and exit 1, not a reduced-subset aggregate.

- **Applies to:** `discover`, `evaluate`, `regions`.
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).

### `--group-column`

- **Purpose:** Specimen/group CSV column. Every row needs a non-empty value; train checks group-disjoint splits, while evaluate records group identity only.

Image/content disjointness checks remain mandatory even without this optional group declaration.

- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `str`; default `none`

### `--boundary-tolerance-px`

- **Purpose:** Positive boundary distance in original pixels for the matched-boundary diagnostics (`boundary_precision`/`recall`/`f1` and `per_image_boundaries.csv`). Omitted: max(1, round-half-up(0.0025 * image diagonal)); local diagnostic independent of COCO mask IoU.

The automatic tolerance varies by image diagonal. A supplied value fixes the same pixel distance for every evaluated image. This tolerance is separate from Boundary IoU, which always uses its own 2%-of-diagonal band (see the metrics note).

- **Applies to:** `discover`, `evaluate`
- **Type / default / values:** `int`; default `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5)).

### `--connectivity`

- **Purpose:** Same-class region connectivity: 4 | 8. Predict uses it when extracting counts and scored regions from the final class PNG. Evaluate inherits the saved setting unless overridden; an override recomputes counts only, while AP still uses the saved scored regions. Neither mode changes class PNGs or pixel metrics.

Offline count recomputation cannot invent probability scores. Pixel metrics and discovery proposal connectivity are independent of this option.

- **Applies to:** `predict`, `evaluate`
- **Type / default / values:** `int` in `predict` (default `8`); `int` in `evaluate` (default `none`).

### Shared selection, COCO export (discover, predict, regions) and RGB exports (discover, predict)

### `--input-data`

- **Purpose:** Selection CSV with an image column. Discovery defaults to the truth list when supplied, otherwise all source images; predict defaults to all source images.

An explicit prediction selection may be larger than the truth list. Evaluation still uses exactly the explicit truth rows, never a silently reduced subset.

- **Applies to:** `discover`, `predict`, `regions`.
- **Type / default / values:** `Path`; default `none`

### `--save-object-crops`

- **Purpose:** Pass an explicit value: `--save-object-crops separate` saves one tight RGBA PNG per discovery candidate, semantic region, or region cluster component; `--save-object-crops sheet` restores all regions to their original relative positions and crops the collective tight bounding box; `--save-object-crops megacrops --megaregion-distance-px 5` does this separately for each spatial distance group. Omission or `none` disables exports. The former bare flag is rejected. All enabled modes require original RGB; cached sources need --input-images-dir and matching image hashes.

Sheet and megacrops preserve source positions, native RGB and union alpha; they do not rearrange parts, rescale, fill gaps or add labels. A single crop is unchanged; zero regions write no crop. For `group/a.jpg`, sheet writes `crops/group/a.png`, megacrops writes `crops/group/a-megaregion-0001.png` etc., and separate retains `crops/group/a-<object_id>.png`. Each merged export entry retains source offsets and adds `sheet_bbox_xywh` relative to its merged crop; megacrops also records `megaregion_id`. objects.csv retains source offsets and the shared crop path.

- **Applies to:** `discover`, `predict`, `regions`
- **Type / default / values:** `str`; default `none`. Values: `none | separate | sheet | megacrops`.

### `--megaregion-distance-px`

- **Purpose:** Merge regions across classes if their nearest foreground pixel centres are within the threshold (inclusive), transitively: A near B and B near C forms one group even if A is far from C. A distance of 2 can bridge a one-background-pixel straight gap; 0 only joins overlapping masks. Numerical masks, RLEs, alpha, scores and original counts remain unchanged. Groups may join nearby specimens through intermediate fragments and are not guaranteed insect counts.

Prediction/evaluation `per_image.csv` adds `megaregion_count` and `megaregion_distance_px` next to region/candidate counts. regions JSON records the distance and each group's ID, object IDs and source bbox. Evaluation uses the saved distance (legacy products default to 5.0) and its resolved connectivity; count-reference metrics retain region/candidate counts. Metric CSVs group attributes as identity/coverage, pixel overlap, foreground errors, boundary/distance, counts/empty cases. Names and existing values stay unchanged; confusion axes retain class order.

Candidate overlaps are preserved. Semantic parts are cropped as regions, without treating their sum as a specimen count. Crop mode is recorded in provenance and does not change numerical masks, RLEs, scores or counts. Sheets are inspection exports, not source-coordinate masks or measurement inputs.

- **Applies to:** `discover`, `predict`, `regions`
- **Type / default / values:** `float`; default `5.0` Values: finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none. Values: values:** finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none.

### `--save-masked-image`

- **Purpose:** `none` saves no masked-image export. `black` preserves the original RGB background and paints supported predicted foreground solid black. `binary` shows foreground white and background black without requiring original RGB. `color` paints each class or region cluster with its deterministic class color on a black canvas; background label 0 stays black and `color` needs no original RGB. Unsupported pixels use a gray checkerboard.

Pass the value directly, for example `--save-masked-image color`. This display does not replace the lossless class PNG plus support required for evaluation. Only `black` requires original RGB and cache image identity checks; `binary` and `color` work from cached masks alone.

- **Applies to:** `discover`, `predict`, `regions`
- **Type / default / values:** `str`; default `none`. Values: `none | black | binary | color`.

### `--save-overlay`

- **Purpose:** `none` saves no overlay. `color` draws class-colored boundaries and object IDs on original RGB. `color-fill` additionally blends each class or cluster with a translucent class-colored fill (alpha 0.45) plus contours and IDs on the original RGB. `monochrome` draws black boundaries with a white outer line and black/white ID labels on the same RGB background.

Pass the value directly, for example `--save-overlay color-fill`. All non-`none` modes require original RGB; cached sources need `--input-images-dir` and matching image bytes. Use class PNG/support for arithmetic; overlays are not calibrated probabilities.

- **Applies to:** `discover`, `predict`, `regions`
- **Type / default / values:** `str`; default `none`. Values: `none | color | color-fill | monochrome`.

### `--output-bbox-format`

- **Purpose:** Object CSV box columns: xywh | xyxy. Only the CSV representation changes; stored region RLE and COCO boxes keep the product convention.

xywh writes origin and extent; xyxy writes half-open source-coordinate corners.

- **Applies to:** `discover`, `predict`, `regions`
- **Type / default / values:** `str`; default `xywh` Values: `xywh | xyxy`.

### `--coco-representation`

- **Purpose:** Additive COCO instances export for semantic prediction, discover prediction runs and regions: `merged` | `components` | `both` (default). `both` writes separate `coco_instances.merged.json` and `coco_instances.components.json`; default files use compressed RLE masks and preserve task extension identities. `--coco-mask-format` controls optional polygon compatibility files orthogonally.

The manifest gains authenticated `coco_exports` paths, hashes and counts; historical products without the key remain readable. Offline evaluation leaves reject an explicit value.

- **Applies to:** `discover` (prediction runs), `semantic predict`, `regions`
- **Type / default / values:** `str`; default `both`. Values: `merged | components | both`.

### `--coco-mask-format`

- **Purpose:** COCO mask encoding for selected exports: `rle` (default, lossless compressed RLE), `polygon` (compatibility polygon lists only), or `both` (separate RLE and polygon files). Default `rle` writes the existing `coco_instances.<representation>.json` files unchanged; polygon files use `coco_instances.<representation>.polygon.json` and manifest export keys `<representation>.polygon`.

Polygon conversion traces deterministic pixel-edge closed rings at integer coordinates in `[0, width] x [0, height]`, preserves task extension identities and scores, and verifies rasterization round-trip against the filled mask. Interior holes are filled deterministically because COCO polygon lists cannot represent holes: filled annotations carry `polygon_fidelity="holes_filled"` and `filled_hole_pixels` extensions with bbox/area recomputed for the filled polygon; polygon file info and manifest records carry `polygon_fidelity="exact_or_holes_filled"`, `hole_annotation_count` and `filled_hole_pixels`. All annotations in one polygon file remain polygon lists (never mixed with RLE), while separate RLE files stay exact and authoritative. Polygon COCO JSON is not LabelMe native format and still needs COCO-to-LabelMe conversion. Offline evaluation leaves reject an explicit value.

- **Applies to:** `discover` (prediction runs), `semantic predict`, `regions`
- **Type / default / values:** `str`; default `rle`. Values: `rle | polygon | both`.

### discover

### `--feature-source`

- **Purpose:** Discovery descriptors: block-grid (selected block output) | attention-k (real attention keys before final norm). attention-k requires a checkpoint and excludes cached grids.

Both modes feed the same bounded source-space proposal acceptance path. Defaults remain provisional pending real-data development evidence.

- **Applies to:** `discover`
- **Type / default / values:** `str`; default `block-grid` Values: `block-grid | attention-k`.

### `--max-candidates`

- **Purpose:** Positive retained-candidate cap per image; omitted means uncapped. A cap never forces a detection: zero candidates is valid.

A retained candidate is not necessarily one insect. Resource refusal and solver failure are failures, not valid zero detections.

- **Applies to:** `discover`
- **Type / default / values:** `int`; default `none`: uncapped.

### `--graph-threshold`

- **Purpose:** Cosine similarity must exceed this value to connect graph nodes. Changing it can merge or fragment groups; it is not an object-confidence threshold. Discovery stops when all remaining distinct pairs exceed it, rather than forcing a partition of one homogeneous group.

Explicit use is rejected with `--predictions` offline evaluation. The effective value is saved in per-image policy diagnostics. Textured background can still yield false candidates.

- **Applies to:** `discover` (prediction only)
- **Type / default / values:** `float`; default `0.2` Values: finite `[0,1)`.

### `--min-candidate-area-fraction`

- **Purpose:** Reject a candidate when its supported foreground pixel count divided by the full original image pixel count is strictly below this value. Equality is accepted; 0 disables size filtering.

Rejected candidates consume no ID/cap and suppress no patches; other components can still be tried. This can remove small insects and cannot reject large background regions. Explicit use is inactive for offline evaluation; effective values and rejections are recorded.

- **Applies to:** `discover` (prediction only)
- **Type / default / values:** `float`; default `0` Values: finite `[0,1]`.

### train

### `--train-data`

- **Purpose:** Training CSV with an image column and complete selected-category supervision. Optional void_mask paths are relative to this CSV.

Each selected foreground class must retain an eligible training pixel; otherwise fitting is rejected before replacing output.

- **Applies to:** `train`
- **Type / default / values:** `Path`; required.

### `--val-data`

- **Purpose:** Validation CSV with an image column and complete supervision; image identity/content and optional groups must be disjoint from training.

Model selection uses foreground mIoU, with deterministic tie handling. No configurable monitor or automatic split is introduced.

- **Applies to:** `train`
- **Type / default / values:** `Path`; required.

### `--learning-rate`

- **Purpose:** Positive finite AdamW base learning rate. constant uses it directly; warmup-cosine warms from 0.1x and decays to 0.01x over the recorded update horizon.

The schedule is indexed by actual optimizer updates, not by the number of raw CSV rows.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.001`

### `--weight-decay`

- **Purpose:** Nonnegative finite AdamW weight decay for the linear head; backbone weights stay frozen.

No encoder fine-tuning or additional regularizer is implied.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.0001`

### `--head-arch`

- **Purpose:** Pixel head: `linear` is the 1x1 probe used so far, `decoder` adds a small convolutional decoder that predicts logits at a finer cell than the token grid. The head artifact records the architecture, and a v1 artifact is refused outright — that format break is unconditional. Decoder defaults to upsample 4; select `--head-arch linear` explicitly for a 1x1 probe. Saved head architecture remains authoritative at prediction time.

The decoder is `1x1 -> 64` then bilinear upsampling, two `3x3` layers with GELU and a `1x1` classifier; published masks stay at full source resolution because reconstruction uses `patch / upsample` cells. Cell coverage is recomputed per cell from the realized trace, so a token straddling content and padding gets per-cell fractions rather than a uniform share.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `decoder` Values: `linear | decoder`.

### `--head-upsample`

- **Purpose:** Sub-patch factor: how many cells each token is split into. The patch size must be divisible by the factor. A 4x decoder gives a 2 px cell for patch 8, which is the point of the option; a linear head keeps 1.

A finer cell is a network-input cell: the source-space cell is `patch / upsample` scaled by the image-to-network trace factor, so the effective gain depends on tile size.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `none` (resolved to `4` for a decoder, forced `1` for a linear head). Values: `1`, `2`, `4`.

### `--trainable-blocks`

- **Purpose:** Unfreeze the last N transformer blocks of the selected backbone. Requires `--head-arch decoder` and the last block as the read layer: unfreezing blocks after an intermediate read layer would never reach the loss. Patch embedding, positional embedding, prefix/register tokens and the final norm stay frozen, and online encoding is required because a cache stores features of the unfrozen checkpoint.

Tuned weights are stored in `head.pth` and injected at prediction time, guarded by a tensor digest; resume restores the decoder, the tuned blocks and both optimizer groups.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `0`

### `--backbone-learning-rate`

- **Purpose:** Second AdamW learning rate for the unfrozen blocks, kept lower than the head's rate because a 148-image run overfits quickly. Passing it while `--trainable-blocks` is 0 is rejected rather than silently ignored.

Both rates are recorded in the artifact and the run log alongside the tuned block names, so a resume cannot silently change the split between head and backbone learning.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `none` (0.1 × `--learning-rate` when blocks are tuned). Values: finite, positive.

### `--max-epochs`

- **Purpose:** Positive cumulative epoch target including completed epochs on resume. Increasing it extends the recorded LR trajectory; shortening a saved target is rejected.

Eligibility filtering and batch size determine updates per epoch. A later interruption during an extension must preserve the next absolute update.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `50`

### `--early-stopping-patience`

- **Purpose:** Positive epochs without improved foreground validation mIoU before stopping. Omitted: disabled; model selection always uses foreground mIoU.

Stopping state is saved and restored; resuming does not reset the accumulated non-improvement count.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `none`: disabled.

### `--select-by`

- **Purpose:** Best-epoch metric: foreground validation mIoU, or pooled validation Boundary IoU. Validation always computes both, so `logs/epoch_metrics.segment.csv` and the curves PDF carry `foreground_boundary_iou` either way.

The choice is part of the resume identity, so a resumed run keeps the metric it started with. Boundary-IoU selection is the right choice when the boundary is the deliverable; mIoU remains the default for comparability with earlier runs.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `miou` Values: `miou | boundary-iou`.

### `--lr-schedule`

- **Purpose:** Learning-rate schedule: constant | warmup-cosine. Updates are optimizer steps including the final incomplete batch; resume preserves the recorded trajectory.

Recovery stores the absolute update ledger rather than reconstructing a shorter cosine suffix.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `constant` Values: `constant | warmup-cosine`.
- **Constraints / effects:** constant keeps one learning rate; warmup-cosine ramps up then decays.

### `--warmup-epochs`

- **Purpose:** Nonnegative fractional warmup epochs; warmup-cosine only. Uses floor(updates-per-epoch * warmup-epochs), clipped to the original horizon.

U is the retained-row update count per epoch, not a pixel count or worker count.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.0`

### `--long-tail`

- **Purpose:** Class weighting: none | ce. ce uses inverse-square-root eligible pixel-area weights normalized to mean one; only cross-entropy is weighted, never Dice.

Counts include eligible background where present. A selected foreground class with zero eligible pixels is a preflight error.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: `none | ce`.

### `--boundary-weight`

- **Purpose:** Extra cross-entropy weight on the one-cell inner boundary of the augmented truth view: per-pixel weight `1 + value * band`. Dice, long-tail weighting and the selection metric are unchanged because the loss stays per pixel; the band is one output cell wide, so a 4x decoder gets a four-times narrower band than a linear head.

Weighted cross-entropy is normalized by the summed weights, so class weights and the boundary weight compose instead of double-scaling. The value joins the resume identity; a boundary-weighted run must be resumed with the same weight.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0` (disabled).

### `--augmentation`

- **Purpose:** Training views: none | conservative | native. conservative uses seeded flips and mild RGB photometric changes with shared target geometry; native additionally samples a square crop with side between 0.6x and 1.0x the network input, resizes it to the network size and then applies the same flips, which puts the training scale range around the tile scales used by sliding and TTA. Both augmented modes require fresh RGB and a checkpoint, not a cache.

native clamps the crop to the image's short axis (it never pads), and a view that keeps no eligible supervision falls back to the deterministic base view. Each epoch logs the augmented-foreground rate and the fallback rate, because background-only crops are legal supervision that can still starve foreground updates.

If an augmented view loses all eligible supervision, training falls back to its deterministic base view; this is part of the recorded update contract.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: `none | conservative | native`.

### `--save-every-epochs`

- **Purpose:** Positive interval for head_epoch_NNNN.pth recovery snapshots. Latest is saved every completed epoch; final and early-stop epochs also get a numbered snapshot.

Managed files and temporary paths are checked before in-place append/overwrite; numbered recovery state retains optimizer, LR and RNG information.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `10`

### Automatic training features and recovery

New `--checkpoint` runs with `--trainable-blocks 0` and `--augmentation none` extract the ordered train/validation image union once into a standard per-image spatial product. Extraction uses the requested encoding device, batch size and image workers; fitting uses the disk-backed product with no active encoder. Explicit `--spatial-input`, augmented/tuned runs and legacy snapshots without execution metadata keep their existing routes. Training validation computes the same Boundary IoU counts and best-epoch scores while omitting unused HD95; offline evaluation still computes HD95.

The accepted `<out-dir>/feature_cache/` is retained after training and costs additional disk space. Before activation, extraction uses the sibling `.<out-dir-name>.segment-train-pending/feature_cache/`; keep this directory for interrupted-attempt recovery. Extraction time is separate from epoch time. Every selected payload, including validation, and its independently recomputed logical product ID are checked before logs/output replacement. Invalid supervision preserves previous successful output. A missing cache may be regenerated on resume only after identity and LR-horizon checks; the result must equal the snapshot-pinned logical ID. Relocation or physical repacking with the same verified ID is allowed. A corrupt complete cache refuses rather than silently rebuilding. Prediction with `head.pth` and the original checkpoint does not need this cache.

Before the first **local committed latest/marker pair**, repeat the original command with its original overwrite intent. A fresh attempt restarts from its seed and zero updates; a branch repeats `--resume PARENT_SNAPSHOT` and restores the pinned parent's weights, optimizer, LR, RNG, history and update count. Replacing that parent at the same path refuses. A branch cannot overlap the parent's output, sibling pending directory or lock, or target an ancestor whose recursive overwrite would contain them. If the parent's latest replacement is uncommitted, recover the parent first before branching; numbered or standalone copied snapshots remain supported. An unpaired local latest does not authorize in-place resume. Original-command restart requires matching private evidence that the first marker was never published; a lost marker, missing evidence or ambiguous marker-publication window refuses without cleanup. Once the current attempt commits a valid pair, use `--resume <out-dir>/head_latest.pth`, even if pending cleanup was interrupted. Later replacements retain the previous verified pair until the next pair commits; resume validates that transaction and replays from the last committed epoch, including without numbered snapshots. Keep private recovery files intact.

Every `semantic train` route holds the same sibling OS lock `.<out-dir-name>.segment-train.lock` through staging, activation, training and publication. A live competitor, including explicit spatial training with `--overwrite`, exits busy without changing the destination. After process exit the OS releases the lock; retry can take over. The lock file remains in place. Ownership/request mismatches, symlinks/aliases, unknown staging and user-added files refuse without cleanup; do not edit or mix files into an attempt.

### `--resume`

- **Purpose:** Verified training snapshot, not inference head.pth, or a boolean in-place resume for prediction runs. Matching head_latest.pth may resume training in place without --overwrite; an older numbered snapshot requires a new output directory. In `discover`, `predict` and `regions`, `--resume` continues an interrupted same request in `--out-dir`, reusing verified completed rows and rejecting changed input bindings; it is incompatible with `--overwrite`.

Run marker run_id, latest epoch and snapshot hash bind in-place recovery. Missing identity fields, changed data and a renamed old snapshot are rejected. Prediction resume requires an existing `.batch-resume` journal in `--out-dir`; offline evaluation is inactive.

- **Applies to:** `discover`, `predict`, `train`, `regions`
- **Type / default / values:** `Path` in `train` (default `none`); `bool` in `discover`, `predict`, `regions` (default `false`).
- **Constraints / effects:** Recovery is rejected when the snapshot identity, the required inputs or the immutable fit settings do not match; a larger epoch target, a changed save interval, or branching into a new output directory remain allowed.

### predict

### `--head`

- **Purpose:** Inference head.pth from semantic train. Feature identity, class schema and network size must match the source; not a resumable snapshot.

Transport may differ (online versus cache) only when the numerical feature contract remains equivalent.

- **Applies to:** `predict`
- **Type / default / values:** `Path`; required.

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

### `--refine-boundaries`

- **Purpose:** Boundary refinement is enabled by default before the argmax; use `--refine-boundaries none` to disable it: `guided` filters every class probability channel with a guided filter whose guide is the original RGB luma in `[0, 1]`, radius `max(1, round(0.01 * diagonal))` and `eps = 1e-3`, then clips to `[0, 1]`, renormalizes and takes the argmax inside the prediction support. The filter normalizes over supported, in-frame samples only, so unsupported holes and the canvas frame never leak into valid neighbours.

Because the published labels change, regions, counts, scores, crops and measurement inputs follow the refined mask, and provenance records `refinement = {mode, radius_rule, eps}`. Truth never enters prediction: `void_mask` is supervision input and does not affect the result. Guided refinement needs original pixels: cache prediction must provide `--input-images-dir` with verified originals, or explicitly use `--refine-boundaries none` for cache-only prediction. It is a post-hoc edge prior, not new evidence: on the strongest recorded configuration it moved Boundary IoU from `0.664` to `0.710` and left a weak 224 run almost unchanged.

- **Applies to:** `predict`
- **Type / default / values:** `str`; default `guided` Values: `none | guided`.

### `--tta-scales`

- **Purpose:** Extra network sizes for multi-scale test-time augmentation; the fitted head size is always included and duplicates are refused. Order is fixed: per-scale logits, per-scale softmax, then a probability average over the scales that support each pixel, then refinement, argmax and region filtering. Logits are never averaged across scales because their magnitudes differ.

Every extra scale must reproduce the fitted contract except size-derived geometry (`input_hw`, `grid_hw`, target positional fields): same checkpoint digest, model, branch, read layer, norm, patch size and interpolation policy. A cache stores one size, so TTA needs online encoding. Sliding TTA budgets 4096 windows per scale and 8192 across all scales per image, checked before any output cleanup, and the refusal names the smallest tile that fits.

- **Applies to:** `predict`
- **Type / default / values:** `int`; default `none` (no test-time augmentation). Values: comma-separated integer scale factors.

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

### `--counts-reference`

- **Purpose:** Name a truth CSV column containing finite nonnegative counts with matching semantics, for example `placed_count` on synthetic whole-insect controls.

Discovery compares the **retained candidate count**, even when touching candidates form one union component. Semantic evaluation compares final same-class regions under the selected connectivity; arbitrary part regions must not be interpreted as specimen counts. Missing reference cells are excluded from count metrics and the sample count is reported.

- **Applies to:** `discover`, `semantic evaluate`
- **Type / default / values:** `str`; default `none`

### evaluate

Uses the shared truth and evaluation options above, plus --out-dir, --overwrite and --cpus; no model is loaded.

### regions

The regions leaf consumes shared options above with these mode rules: exactly one of checkpoint/spatial-input for online runs (none with offline `--predictions`); ordered feature layers or a preset, feature branch/norm, extract size and fixed single-stage aggregation/fusion resolve for fitting and are inherited from `--prototypes` when omitted, while learned same-grid/multi-scale/weighted-sum routes are rejected. `--seed`, `--device`, `--num-workers` and `--cpus` control fitting/inference (`--batch-size` is accepted on the shared CLI surface but does not change regions per-row/micro-batch behavior), `--predictions` selects offline evaluation, and truth options (`--truth-data`, `--coco-instances`, `--categories`, `--assume-annotations-complete`, `--input-bbox-format`) apply to same-run or offline evaluation.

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

### `--reference-data`

- **Purpose:** Reference selection CSV for cross-image prototype fitting. Mutually exclusive with `--prototypes`; reference rows are sampled absolutely without replacement and recorded with keys and digests.

Prediction rows remain separate; overlap with reference keys is recorded as in-reference rather than independent held-out generalization.

- **Applies to:** `regions`
- **Type / default / values:** `Path`; default `none`

### `--prototypes`

- **Purpose:** Explicit saved `prototypes.npz` to load for query assignment. It is never auto-reused from an output directory; omitted method, K, region parameters, feature selectors, normalization, size and fixed fusion recipe inherit artifact metadata, while explicit conflicts fail before output.

Feature identity comparison allows provenance-only `mode` and `product_id` differences; numerical identity, exact single-stage aggregation recipe, output width, region resolution, region parameters and foreground policy must match.

- **Applies to:** `regions`
- **Type / default / values:** `Path`; default `none`

### `--n-reference`

- **Purpose:** Absolute number of reference images to sample for cross-image fitting, capped at available rows. Requested and actual counts, seed, selected keys, image digests and foreground identities are recorded in `prototypes.npz` metadata and provenance.

Explicit use requires `--reference-data`; it is inactive for offline evaluation.

- **Applies to:** `regions`
- **Type / default / values:** `int`; default `6000`: positive.

### `--foreground-source`

- **Purpose:** Foreground source: `alpha` uses online original RGBA alpha greater than zero (antialiased pixels included); `coco_truth` uses a non-crowd, non-ignored selected-category union with oracle provenance; `full_image` is allowed only for patch clustering and is recorded explicitly.

Spatial products reject alpha foreground because they store no RGBA pixels. Part-DINO rejects full image foreground. Empty alpha/COCO union fails clearly; for a query image with zero eligible units, the prediction succeeds as all background and is recorded in `zero_unit_keys`. Foreground membership never assigns cluster labels; supported pixels outside foreground receive reserved background label 0.

- **Applies to:** `regions`
- **Type / default / values:** `str`; default `alpha`. Values: `alpha | coco_truth | full_image` (CLI also accepts `full-image`).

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

### exemplar

### `--reference-manifest`

- **Purpose:** Frozen `otuformer.exemplar.references.v1` JSON declaring dataset, exact concept, species condition, ordered references, exclusions and the complete ordered calibration-condition set.

- **Applies to:** `exemplar` inference; required.

- **Type / default / values:** `Path`; default `none`.

### `--support-type`

- **Purpose:** Reference support input: `mask` binary mask path, `box` continuous original-coordinate `box_xyxy`, or `point` original-coordinate `point_xy`.

- **Applies to:** `exemplar` inference; required.

- **Type / default / values:** `str`; default `none`. Values: `mask | box | point`.

### `--reference-mode`

- **Purpose:** `multi-shot` uses the declared ordered reference set as one prompt; `one-shot` runs each manifest reference separately and reports reference-level distribution.

- **Applies to:** `exemplar`.

- **Type / default / values:** `str`; default `multi-shot`. Values: `one-shot | multi-shot`.

### `--fusion-mode`

- **Purpose:** `prototype` is the official INSID3 prototype-averaging route; `score` is the operator-approved OTU-Former arithmetic-mean score-fusion extension, reported separately.

- **Applies to:** `exemplar`.

- **Type / default / values:** `str`; default `prototype`. Values: `prototype | score`.

### `--feature-view`

- **Purpose:** `raw` uses raw channel-normalized spatial features; `debiased` projects off an estimated positional basis and calibrates one shared rank for the declared scope.

- **Applies to:** `exemplar`.

- **Type / default / values:** `str`; default `raw`. Values: `raw | debiased`.

### `--calibration-data`

- **Purpose:** Calibration selection CSV paired with `--calibration-coco-instances`; every selected image needs eligible confirmed-positive exact-concept truth and must be disjoint from references, targets and held-out species.

- **Applies to:** `exemplar` debiased inference; paired with `--calibration-coco-instances`; rejected for raw view.

- **Type / default / values:** `Path`; default `none`.

### `--calibration-coco-instances`

- **Purpose:** COCO instances truth for `--calibration-data`; both calibration options must be supplied together and resolve the manifest concept and dataset.

- **Applies to:** `exemplar` debiased inference; paired with `--calibration-data`; rejected for raw view.

- **Type / default / values:** `Path`; default `none`.

### `--basis-artifact`

- **Purpose:** Compatible `otuformer.exemplar.positional-basis.v1` NPZ for spatial-input debiased inference only; checkpoint debiased inference constructs the basis itself and raw inference rejects basis options.

- **Applies to:** `exemplar` spatial-input debiased inference.

- **Type / default / values:** `Path`; default `none`.

### `--save-basis`

- **Purpose:** Write the computed positional-basis NPZ for checkpoint debiased inference only; incompatible with spatial-input and raw inference and never overwrites an input.

- **Applies to:** `exemplar` checkpoint debiased inference.

- **Type / default / values:** `Path`; default `none`.

### `--export-components`

- **Purpose:** Persist connected candidate components derived from the final merged mask under `predictions/components/`; needed for `--counts-reference`; does not alter matching or the primary mask.

- **Applies to:** `exemplar`.

- **Type / default / values:** `bool`; default `false`.

### `--counts-reference-semantics`

- **Purpose:** Explicit truth-count declaration for `--counts-reference`; only `candidate-components` is accepted and compares retained candidate components, never target images or merged concepts.

- **Applies to:** `exemplar` evaluation with `--counts-reference`.

- **Type / default / values:** `str`; default `none`. Values: `candidate-components`.

## Inputs

- **Online features:** SSL checkpoint plus `--input-images-dir`. Selected images are verified by key, size and content identity. No basename fallback is applied. A supported image suffix with unreadable/corrupt bytes is retained as a keyed prediction failure; unsafe/escaping paths and duplicate identities reject the whole request.
- **Cached features:** a completed spatial product with verified dependency digests, one base view per selected image, explicit geometry, patch support, layer/norm and positional policy. Cache-only numeric consumption needs no RGB. See [extract](extract.md) for spatial production and non-native position resampling.
- **Supervised CSVs:** `image` is required in `train-data`, `val-data`, and `truth-data`. `input-data` is only a prediction selection; it needs no COCO supervision. Image spelling must match the root-relative path or exact cache/product key. Arbitrary metadata columns are retained for identity; `--group-column` names one such non-empty column.
- **Completeness:** CSV `annotation_status=complete` is read automatically; otherwise supply `--assume-annotations-complete` to confirm no selected-category labels are missing. Finding annotations does not prove exhaustive labeling. `partial` and `unlabeled` declarations cannot supervise training; in regions evaluation explicit partial/unknown rows are accepted as annotated-only with background excluded. A row with no annotations requires `confirmed_empty=true` plus completeness; missing annotation is not implicit background.
- **Optional void:** `void_mask` names a single-channel 8-bit PNG relative to its CSV, with original image dimensions and only values 0 (known) and 255 (ignored). Annotation overlap/crowd rules and this custom void determine eligible pixels. Void files are inputs protected from output cleanup.
- **Truth masks:** COCO original dimensions and instance segmentation must match selected images. Category names are exact and unique in the selected schema. Training and validation must be disjoint by keys, file identity and content; declared groups must also be disjoint.
- **Saved predictions:** pass the entire finalized product directory with its manifest, class map, masks, support, RLE and digests. A finalized partial product can be reopened; an interrupted/unfinalized product cannot be presented as complete. Automatic evaluation rejects edited or internally contradictory products rather than accepting a PNG alone.

Minimal supervised CSV with row declarations:

```csv
image,annotation_status,confirmed_empty,void_mask,specimen
nested/a.png,complete,false,void/a.png,specimen-a
nested/empty.png,complete,true,,specimen-b
```

- **Exemplar references:** each manifest reference must resolve under the manifest directory without absolute paths, `.`/`..` escapes, symlink components or targets. Mask/box/point supports rasterize via shared geometry; invalid box/point are `invalid_reference` removable only when another valid reference remains, while a single invalid reference fails before output activation. `--input-data` omitted uses the all-source default before overlap checks; explicit targets must exclude references and calibration images.

## Outputs

**Prediction products** (discover or semantic predict):

- `prediction_manifest.json`: task, finalization status, selected keys and bound artifact identities.
- `class_map.json`: full saved class schema and PNG encoding; 0 is background only where support is true. Foreground IDs use lossless uint8 or uint16 storage, not a colored overlay.
- `labels/<source-stem>.png` and `labels/<source-stem>.support.json`: original-size labels plus the support pair. Unsupported storage zeros are not observed background. With `--min-region-score` or `--min-region-area-fraction`, labels contain only retained regions and rejected pixels are stored as background.
- `regions/<key-id>.json`: candidate/region IDs, class, RLE, tight xywh box, area, score and score basis. Discovery uses deterministic rank scores; semantic regions use final class probabilities, not calibrated instance confidence.
- `per_image.csv` and `objects.csv`: image status/counts and candidate/region rows; requested bbox representation affects only object CSV columns.
- `run_provenance.json` and `logs/downstream-segment-<operation>.log`: numerical/source identity and run lifecycle evidence.
- `retry.csv` on partial prediction: only an `image` column, with the same source-relative spelling, reusable as `--input-data`.
- Optional `crops/`, `masked/`, `overlay/`: RGBA object crops, black/binary displays and color/monochrome outlines enabled by the export options. No automatic previews or extra `exports/` directory are created.

**Training:** `head.pth` is the selected inference head. `head_latest.pth` and `head_epoch_NNNN.pth` contain optimizer, LR ledger, stopping and RNG recovery state. `logs/epoch_metrics.segment.csv` records completed epochs, `logs/training_curves_segment.pdf` plots the same history with the selected epoch marked, `run_marker.json` binds verified latest state and `logs/downstream-segment-train.log` records run identity, restart point and one-line epoch summaries (epoch/updates/LR, CE/Dice/total loss and validation mIoU/mDice/Boundary IoU). `aug_foreground_rate`, `aug_fallback_rate`, `aug_crop_sides` and `eligible_class_pixels` remain in CSV for sampling/foreground/class-coverage diagnosis, not in console epoch summaries. Stage logs clear/redraw active progress bars so messages start on separate lines. Resuming a valid snapshot already at the requested total epochs republishes the selected head without additional updates. A new-directory branch also writes latest/history/marker and can continue from its returned latest snapshot. Do not exchange an inference head and a recovery snapshot. Segment logs and epoch metrics live under `logs/` like the sibling pretrain and downstream classify commands; the previous root `history.csv` and `run.log` names are retired without an alias, so older runs cannot resume in place.

**Progress and results:** interactive terminals show discovery batches, prediction/evaluation images and training epochs/batches/validation. Bars use stderr, are disabled for redirected output and never enter the run log. Each leaf prints `[Info]` result summaries and `[Saved]` actual artifact paths; `logs/downstream-segment-<operation>.log` uses the shared timestamped plain-text TeeLogger, including the version/commit header, a shell-copyable `Command:` with explicit CLI options, Requested/Effective settings, and stdout messages rather than JSON lines. Paths render as strings without Python object representations; runtime training records retain resolved settings, epoch summaries and separate `encoder_device`/`head_device` values. In-place resume appends to the existing log. Training reports best epoch/score, prediction reports image/candidate/region totals, and evaluation reports headline pixel metrics.

The required grayscale files in `labels/` retain numeric class IDs (discovery 0/1) for offline evaluation and numerical measurement; --save-masked-image controls only the optional display in masked/. Request a visible masked image or overlay without rescaling evaluation labels. `--save-masked-image black` saves black foreground on the original RGB background; source transparency is composited on white for masked/overlay inspection only (including palette transparency), while opaque pixels, inference RGB/guided inputs and crop source pixels remain unchanged; `--save-masked-image binary` selects white foreground on black. `--save-overlay monochrome` selects black/white double contours. Both options default to `none` (no export). `segmentation.counts` is compressed COCO RLE, not the object count. New files retain source-relative directories and replace the source extension: `group/a.jpg` becomes `labels/group/a.png`, `regions/group/a.json`, `masked/group/a.png`, `overlay/group/a.png`, or `crops/group/a-candidate-0001.png`. Source image_key remains unchanged. Same-relative-stem collisions such as a.jpg/a.png are rejected before cleanup, including case/Unicode aliases and enabled-mode generated file/directory conflicts. Dynamically added keys are included in the final manifest and must be readable from a complete product. All CSV/manifest/export references use the written paths. Hashes remain integrity metadata; old masks/ products remain readable without migration.

Prediction diagnostics include actual window rectangles, nominal stride and each realized padding/geometry trace. Evaluation adds `per_image_boundaries.csv` with per-class eligible/matched boundary counts, per-image empty flags and the foreground-response rate on explicitly confirmed-empty images.

**Evaluation:** complete reports include `metrics.csv`, `per_class.csv`, `per_image.csv`, `per_object_coverage.csv`, `per_image_boundaries.csv`, raw/normalized `confusion_matrix*.csv`, bounded `confusion.pdf`, `coco_metrics.csv`, `coco_id_map.json` when applicable, `summary.json`, provenance and log. `metrics.csv` carries `foreground_boundary_iou` (pooled), its per-image median, `foreground_hd95_median_px`, and the foreground false-negative/false-positive decomposition with `foreground_fn_share`; `per_class.csv` adds per-class boundary IoU, HD95 and FN/FP; `per_image.csv` adds those per image so the worst images can be ranked. Object coverage counts only supported predictions matching each truth object's class; another foreground class is not correct coverage. Missing truth predictions or unsupported truth pixels produce an incomplete summary rather than formal aggregates over a reduced subset. Incomplete per_image.csv enumerates every missing/coverage_incomplete/available image and pixel gaps; summary.json records missing outputs, coverage_incomplete_images and covered_images. Eligible/supported/missing pixel fields cover every requested image: missing predictions contribute their full eligible truth area; complete images report zero missing. Returned and summary totals use the whole request. Joint discovery keeps this report under `evaluation/` without rewriting prediction status.


**Unsupervised regions:** `otuformer downstream segment regions` writes the current prediction product at the output root (`prediction_manifest.json`, `class_map.json`, `labels/*.png` plus `.support.json`, `regions/*.json`, `objects.csv`, `per_image.csv`) with `task="regions"`, additive `coco_instances.*.json` and authenticated `coco_exports`; cross-image reference fitting also writes `prototypes.npz` (centers float32 plus exact JSON metadata and reference identities), while reuse loads that file and image-local mode writes none. Local class names are `cluster-1`… and cross-image names `cluster-0001`…; COCO uses one `discovered-region` category with `image_local_cluster_id` locally and prototype categories with `prototype_id` cross-image; background 0 is not exported. Region scores are mean assignment cosine shifted by `(mean_cosine + 1) / 2` (not calibrated probabilities). Optional truth evaluation writes Gate A `metrics.csv`, `per_image.csv`, `per_class.csv` and `evaluation_provenance.json`; joint truth runs put them under `evaluation/`. Logs are `logs/downstream-segment-regions.log`; `reference_overlap` and `zero_unit_keys` record in-reference keys and successful all-background queries. Semantic and discover prediction runs also add separate COCO files and hashed `coco_exports` entries; historical products without that manifest key stay readable. With `--coco-mask-format polygon|both`, polygon compatibility files use `coco_instances.<representation>.polygon.json` and `exports` keys `<representation>.polygon`; interior holes are filled deterministically and recorded as polygon fidelity metadata while separate RLE files remain authoritative. Optional region inspection exports write `masked/` (`color` gives a class-colored cluster map on black; `binary`/`color` need no RGB), `overlay/` (`color-fill` gives semi-transparent class fills and contours over original RGB), and `crops/` (one RGBA crop per cluster component in `separate`, or spatial sheets/megacrops). Crops and RGB-dependent overlays or `black` masked images require explicit `--input-images-dir` with a spatial cache.

**Exemplar matching:** writes a task-owned `manifest.json`, `predictions/predictions.jsonl`, `predictions/labels/*.png` and `predictions/support/*.png`, plus optional `predictions/components/`, `predictions/coco/`, `predictions/crops/`, `predictions/masked/` and `predictions/overlay/` payloads. Required row fields include `image_key`, dimensions, mask/support paths, `status` (`found` or `not_found`), nullable `score`/`score_basis` (`max-accepted-cluster-combined` or `candidate-support-fallback`), components, optional exports and diagnostics. Component scores/ranks are nullable and ordered descending by score then stable component ID; fallback components have null score and rank. One-shot runs also persist per-reference masks under `predictions/reference_results/` and report reference-level macro mean, distribution and per-reference metrics; online evaluation runs after prediction finalization and before `.batch-resume/final.json`; a truth row with missing prediction or eligible pixels outside prediction support yields an explicit `incomplete` `summary.json` and omits complete aggregate metrics. Fixed `evaluation/` required files are `summary.json`, `metrics.csv`, `per_image.csv`, `per_image_boundaries.csv`, `per_object_coverage.csv`, `evaluation_provenance.json`, `run_provenance.json`, with optional per-class/confusion and COCO reports; one-shot runs omit aggregate confusion/per-class files and record per-reference confusion/per-class diagnostics in `reference_level`. Evaluation records `prediction_manifest_sha256`, count declaration, truth/prediction image counts, `confirmed_empty_images`, truth concept-instance counts and exported candidate-component counts separately; truth concept union is the primary mask target, while component-to-instance coverage is diagnostic only.

## Notes

### Spatial fusion modes

`semantic train` and `semantic predict` accept ordered multiple block sources; `discover` remains single-source and rejects these options. `--feature-layers` and `--feature-layer-preset` are mutually exclusive. Omitted selectors default to `last` for new training; explicit paths record `source_preset=null`; prediction and resume inherit the fitted selector identity and reject explicit conflicts even when resolved paths coincide.

`--feature-fusion single-stage` aggregates selected layers once before the task head on the original patch grid. One source accepts only `per-layer` (identity). Multiple sources default to `concat` and also accept `mean` (equal-width average) or `weighted-sum` (one learned softmax weight per source, shared across samples, channels and positions, initialized to equal weights). `--feature-aggregation` selects this combination and incompatible values are rejected.

`--feature-fusion same-grid` independently projects each source to width 64 with a 1x1 convolution, starts from the deepest source on the original patch grid, and adds each shallower projection with a residual 3x3 local refinement (`x + conv3x3(GELU(conv3x3(x)))`). It requires at least two equal-width sources and `per-layer` aggregation; output retains the original patch grid.

`--feature-fusion multi-scale` independently projects each source to width 64, assigns target scales from 4 down to 0.5 by shallow-to-deep source rank (for example 4, 2, 1, 0.5 for four sources; rounded integer grid, minimum 1), resizes each projection, and progressively fuses from deepest/coarsest to shallowest/finest with the same residual refinement. The shallowest/finest stage is the output (up to 4x the original patch grid); these constructed scales do not add native backbone detail. It also requires at least two equal-width sources and `per-layer` aggregation.

Head final factors refer to the original patch grid: `linear` outputs the original grid and `decoder` outputs 2x or 4x. C-style 4x multi-scale output is resized to that target (for `linear`, downsampled to the original grid; for `decoder` factor 2, downsampled to 2x; factor 4 omits the equal-size resize), never enlarged to 16x. `same-grid` and `multi-scale` fusion are nonlinear and trainable even with a frozen encoder, so using either with a linear head is not a linear probe of raw frozen features. Fusion parameters are saved with the task head and included in best-state selection; caches store only raw per-layer sources.

### Compatibility and recovery

Semantic training and prediction use the current unversioned `segment-head` and `segment-training-snapshot` structures; historical numbered heads and snapshots are rejected with `retrain with the current version` or `restart training with the current version` and must be retrained. Explicit `--spatial-input` must be a current unversioned per-layer spatial product with recorded `whole-specimen-pad` view metadata, equal widths and exact source identity; fused, L2-normalized, reordered or incomplete products are rejected with `re-extract features` guidance and must be re-extracted. Prediction and resume restore the fitted selector and fusion recipe, and explicit conflicts fail before output activation. Prediction recovery journals bind complete `{feature, recipe}` as `semantic_fusion_binding`; missing or changed bindings refuse before activation and require a fresh output directory. Discover and offline prediction-product evaluation keep their existing contracts.

- **Exemplar matching route and limits:** use the shared regions feature resolver defaults (`teacher`, backbone norm, `single-stage`, fixed `per-layer`/`mean`/`concat`; learned, weighted-sum, `same-grid`, `multi-scale` and `--region-resolution` are rejected). The official route uses raw/debiased channel-L2-normalized features, forward similarity `> 0` with `> 90th percentile` fallback only when empty, backward nearest-reference voting `ceil(S/2)`, raw-space average-linkage cosine agglomeration (`tau=0.6`, distance threshold `0.4`), area-weight times cross-image and intra-image similarity with strict `> 0.2` merge threshold (seed included), bilinear `align_corners=False` finalization with strict `> 0.5` threshold and no CRF; empty final masks are `not_found` with full support. Positional debiasing uses ImageNet-normalized zero input, SVD `U[:, :s]`, numerical rank tolerance `max(D,P)*eps(dtype)*sigma_max`, and candidate ranks `500` (when legal), `floor(D/8)`, `floor(D/4)`, `floor(D/2)`; rank calibration precedence is independent validation, leave-one-reference-out, then explicit uncalibrated single-reference fallback, with scope/condition-set reuse and recorded omissions. Score fusion is non-official and separately identified. Box supports use clipped half-open original pixel centers; point supports map through shared geometry then `floor(value+0.5)` with grid clamping; `--counts-reference` requires `--export-components` and `--counts-reference-semantics candidate-components`. Online resume binds request/reference/calibration source digests, persists authenticated resolved identity, reuses only verified product re-reads, invalidates attached evaluation, and publishes only complete product/evaluation inventories; offline evaluation rejects inference-only options and `--resume`. Optional COCO exports are additive under `predictions/coco/`; crops/masked/overlay need RGB from `--input-images-dir` where applicable. These are frozen-feature research outputs, not detection or instance-segmentation claims.

### Unsupervised region discovery

Patch mode clusters frozen spatial patch descriptors; Part-DINO mode aligns as closely as practical with the paper's structure-only global-prototype configuration (four-orientation grayscale RAMP, foreground-only entry-priority watershed, small-region absorption, cosine average-linkage cap only during prototype fitting, then pooled descriptor clustering). RAMP uses project float64 linear interpolation with forward-replicate/inverse-zero borders; it is a project numeric contract, not OpenCV fixed-point equivalence. Discovered clusters are region groups, not object instances or biological part labels; full-image patch mode may cluster background and is exploratory. Thin structures may be missed by patch centers, unequal image unit counts are not specimen counts, and per-image Hungarian matching is not cross-image semantic consistency.

- **Prototype lifecycle:** single-image mode fits local K-means on eligible units and needs at least K units per image; cross-image mode fits one prototype set from sampled reference rows and predicts queries, capping atomic regions only during fitting; `--prototypes` loads a compatible saved artifact, inherits omitted numerical options and rejects conflicts before output. Query images with zero eligible units succeed as all background (`zero_unit_keys`); local images with fewer than K units are row failures. Reference overlap is recorded as in-reference rather than independent generalization.
- **Evaluation scope:** formal region evaluation covers every truth-valid pixel in its declared population. Complete rows include known background outside void/crowd/conflict; partial/unknown rows are annotated-only and background is not known; an explicit partial/unknown status wins over global attestation. Prediction support must cover every truth-valid pixel or coverage is incomplete without shrinking denominators. NMI/ARI/AMI require at least two pixels, two truth classes and two predicted labels; purity and Hungarian matched IoU/Dice are defined for any positive valid-pixel set, with image-stratified denominators and unmatched slots contributing zero. Pooled local metrics use composite `(image_key, local_label)` identities, cross-image metrics use prototype IDs, and absent/undefined metric cells are empty with reason codes rather than zero.
- **Dependencies and COCO:** COCO truth/foreground and region-semantic-discover exports require the existing optional `annotations` extra (`pycocotools`); missing dependency fails with installation guidance. COCO masks are compressed RLE, never polygonized, and carry deterministic extension identities (`candidate_id`, `component_id`, `image_local_cluster_id`, `prototype_id`). Standard COCO instance AP is not implied for semantic or discovered-region exports.

### General notes

- **Frozen model and loss:** training fits the configured task head (default one 1x1 multiclass linear head) with CE plus Dice, pooling eligible pixels across a minibatch. Selected-category overlap and crowd/void pixels do not become background. Every selected foreground class needs eligible training pixels. Best selection requires supported validation truth and uses the selected validation metric (foreground mIoU by default).
- **Geometry:** view/patch geometry and coverage govern source reconstruction. Neither padding nor unobserved pixels vote as background. Sliding averages supported logits before argmax and extracts same-class connected regions from the final original-size labels; it does not merge already discrete tile counts.
- **Counts:** discovery candidates, semantic regions, pasted objects and physical individuals have different meanings. Named parts do not sum to an insect count. Offline connectivity can recompute region counts but cannot invent probability-derived scores; AP uses saved scored regions.
- **Metrics:** pixel IoU/Dice and local boundary diagnostics use eligible supported pixels. Boundary IoU follows Cheng et al.: the inner band is the mask minus its erosion by 2% of the image diagonal (at least one pixel), and the pooled value sums intersections and unions across classes and images; `boundary_iou_band_px` reports the median band. HD95 is the symmetric 95th-percentile surface distance between those bands, reported as the median over images where it is defined (`foreground_hd95_images`); it is `N/A` when a mask is empty, so compare runs on the same image count. Counts cannot be derived from these values. COCO segmentation AP/AR uses original instances, ranked masks, official crowd/area handling and maxDets=1,10,100. Area bins derive from detection RLE, not a large bounding rectangle. Evaluator-only positive GT IDs are mapped back to original annotation IDs. Empty/unavailable bins are N/A; custom void that makes instance truth unknown makes formal AP N/A rather than a modified protocol.
- **Validation and safety:** validation and identity checks precede destructive output preparation. In-place resume checks the latest marker and every managed write path, including temporaries, epoch metrics, curves and log. Epoch metrics contain only completed epochs; interruptions resume from the last verified complete snapshot, not arbitrary partial optimizer work. Current-format mismatches fail with retrain/restart or re-extract guidance before output mutation. `--early-stopping-patience`, `--save-every-epochs` and `--resume` share the `Validation and checkpoints` panel; there is no separate recovery panel.
- **Failures and exit codes:** 0 complete; 1 partial prediction, incomplete evaluation or post-preflight runtime failure; 2 invalid preflight; 130 interruption. Good predictions survive keyed image failures, which produce a retry list. A joint run stays partial if prediction had errors even when evaluation fully covers a smaller explicit truth list. Interrupted/unfinalized outputs do not claim completion. This mapping differs from downstream classify's current runtime mapping.



### Resume batch inference

Inference-mode `discover` and `semantic predict` accept boolean `--resume`: repeat the original command with the same inputs/options and `--out-dir`, adding `--resume` instead of `--overwrite`. `semantic train --resume SNAPSHOT` is unchanged. Offline `discover --predictions` and `semantic evaluate` do not accept batch resume.

New runs automatically retain private `.batch-resume/` state, costing extra disk space; keep it for recovery. Only one process may write an output directory. Legacy products without this state remain readable/evaluable but cannot be automatically adopted. Current private state is v2 with unit-content checksums; pre-checksum v1 recovery needs a new output directory. Source/checkpoint/head/cache/truth identities, ordered request keys, categories, TTA/refinement, filtering, grouping and export modes must match. Device, encoding batch size, workers and CPU budget may change; no cross-device bitwise guarantee.

Healthy numeric images skip inference. Failed images retry, including originally missing explicitly selected images restored at the same reference: their first fully read bytes become bound once. Already bound bytes cannot be replaced, even after decode failure. Numeric recovery records also pin the source digest they consumed: if both private records are lost, recovery checks the successful image against the manifest authenticated by the previous final receipt. An unverifiable previously published identity requires a new run. A changed request/source fails before output mutation. Final CSVs and manifest are rebuilt in stable requested-image order, ordering dynamic aliases by their original source and then by key, preserving each image's object order even after partial recomputation, without duplicate objects; obsolete retry CSVs are removed once all requests succeed. Joint discovery also binds external void-mask contents, rejecting changed void bytes before writes.

Numeric masks/support/regions and display exports have separate completion records. Missing/corrupt exports are regenerated from healthy saved predictions without encoding. If numeric recomputation changes any of those three digests, all image exports are rebuilt and vanished objects' previously recorded managed exports are removed; unrelated files are retained and excluded from final publication receipts, which check numeric and export bytes against their committed digests and require all reports applicable to the completed evaluation. Crop RGB/alpha/source positions and RGBA inspection backgrounds keep their documented semantics. Interruption in attached discovery evaluation preserves all inference work and retries evaluation. Before joint repair, the old evaluation is marked incomplete and its managed reports are removed; an interrupted rerun cannot leave stale complete metrics, and unrelated files are preserved. Partial requested coverage remains partial, including source-key aliases that do not complete original requested keys.

### How to read the metrics

- **mIoU / mDice (pixels)**: the default working metric and the default `--select-by` basis. Comparable across runs but insensitive to thin structures, because a few legs occupy few pixels.
- **Boundary IoU**: the headline contour metric (2%-of-diagonal inner band, section 12). Prefer it when two runs have close mIoU but different boundaries; the band varies with the diagonal, so cross-resolution comparisons must quote `boundary_iou_band_px`.
- **HD95**: symmetric 95th-percentile band-to-band distance in pixels, i.e. how far the worst 5% of the boundary is. It is the same order of magnitude as the token size, so it answers "how far from pixel accuracy"; it is N/A when one side is empty, so comparisons must match `foreground_hd95_images`.
- **FN / FP / `fn_share`**: error composition. `fn_share` falls as false positives grow, so never read it alone; check absolute FN/FP and foreground precision/recall first to decide whether the model misses or over-covers.
- **AP / AP50**: instance semantics (`coco_metrics.csv`), answering whether detection and ranking hold; the pixel metrics answer how accurate the mask is. AP50 is saturated on this data, so the discrimination comes from AP(0.5:0.95).
- **per_image.csv**: per-image values, for finding the worst images and checking whether an improvement is concentrated; pooled values can be dominated by a few images, so report per-image deltas too.
- **Scope reminders**: `per_object_coverage.csv` is "how much of a truth object is covered" (a recall view), not per-candidate precision; discovery Boundary IoU/HD95 describe the **candidate union**, not individual candidates.
