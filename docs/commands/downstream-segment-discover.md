# otuformer downstream segment discover

[English](downstream-segment-discover.md) | [中文](downstream-segment-discover.cn.md)

## Purpose

Discover class-agnostic foreground candidates with MaskCut-style bounded proposals, or evaluate a saved discovery product offline. Discovery does not fit a semantic model; candidates are scored regions with lossless masks in original-image coordinates and explicit support.

Online prediction with paired truth publishes predictions and evaluation; without paired truth only the discovery product is published.

## Examples

```sh
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
otuformer downstream segment discover --predictions discovery --truth-data test.csv --coco-instances insects.json --assume-annotations-complete --out-dir discovery-eval
# Joint discovery with truth and RGB inspection overlay
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --input-data all.csv --truth-data test.csv --coco-instances insects.json --categories Insect --assume-annotations-complete --save-overlay color --out-dir joint
```

`--input-data` selects target images and is optional; when omitted the all-source default applies before overlap checks. Offline evaluation takes a finalized discovery product under `--predictions` and never loads a checkpoint.

## Parameters

### Input and identity

### `--input-data`

- **Purpose:** Selection CSV with an image column. Discovery defaults to the truth list when supplied, otherwise all source images; predict defaults to all source images.

An explicit prediction selection may be larger than the truth list. Evaluation still uses exactly the explicit truth rows, never a silently reduced subset.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`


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

### Discovery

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

- **Applies to:** `discover`
- **Type / default / values:** `float`; default `0.2` Values: finite `[0,1)`.


### `--min-candidate-area-fraction`

- **Purpose:** Reject a candidate when its supported foreground pixel count divided by the full original image pixel count is strictly below this value. Equality is accepted; 0 disables size filtering.

Rejected candidates consume no ID/cap and suppress no patches; other components can still be tried. This can remove small insects and cannot reject large background regions. Explicit use is inactive for offline evaluation; effective values and rejections are recorded.

- **Applies to:** `discover`
- **Type / default / values:** `float`; default `0` Values: finite `[0,1]`.


### `--megaregion-distance-px`

- **Purpose:** Merge regions across classes if their nearest foreground pixel centres are within the threshold (inclusive), transitively: A near B and B near C forms one group even if A is far from C. A distance of 2 can bridge a one-background-pixel straight gap; 0 only joins overlapping masks. Numerical masks, RLEs, alpha, scores and original counts remain unchanged. Groups may join nearby specimens through intermediate fragments and are not guaranteed insect counts.

Prediction/evaluation `per_image.csv` adds `megaregion_count` and `megaregion_distance_px` next to region/candidate counts. regions JSON records the distance and each group's ID, object IDs and source bbox. Evaluation uses the saved distance (legacy products default to 5.0) and its resolved connectivity; count-reference metrics retain region/candidate counts. Metric CSVs group attributes as identity/coverage, pixel overlap, foreground errors, boundary/distance, counts/empty cases. Names and existing values stay unchanged; confusion axes retain class order.

Candidate overlaps are preserved. Semantic parts are cropped as regions, without treating their sum as a specimen count. Crop mode is recorded in provenance and does not change numerical masks, RLEs, scores or counts. Sheets are inspection exports, not source-coordinate masks or measurement inputs.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `float`; default `5.0` Values: finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none. Values: values:** finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none.

### Evaluation and reporting

### `--boundary-tolerance-px`

- **Purpose:** Positive boundary distance in original pixels for the matched-boundary diagnostics (`boundary_precision`/`recall`/`f1` and `per_image_boundaries.csv`). Omitted: max(1, round-half-up(0.0025 * image diagonal)); local diagnostic independent of COCO mask IoU.

The automatic tolerance varies by image diagonal. A supplied value fixes the same pixel distance for every evaluated image. This tolerance is separate from Boundary IoU, which always uses its own 2%-of-diagonal band (see the metrics note).

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `int`; default `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5)).


### `--counts-reference`

- **Purpose:** Truth CSV count column for candidate-component count comparison only; semantics are fixed internally to `candidate-components` (no separate semantics option) and compare retained exported candidate components, never target images, merged concept masks or unverified truth instance counts.

Online inference with `--counts-reference` automatically enables persisted candidate-component export and requires paired truth data. Offline `--predictions` evaluation cannot mutate the input product: it rejects before output activation unless the existing product manifest declares component export and its rows validate; the SQL column must exist in truth data.

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** `--connectivity` controls component partitioning without changing matching or the concept mask. Counts declaration is persisted in manifests/reports with semantics `candidate-components`; any other declaration is rejected.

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

- **Applies to:** `discover`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--resume`

- **Purpose:** Continue this same request in `--out-dir` using authenticated recovery state; incompatible with `--overwrite` and permits one active writer.

`segment` prediction/evaluation resumes from verified state; training resumes from resumable snapshots. Recovery never reports an incomplete run as complete.

- **Applies to:** `discover`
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

- **Images:** `--input-images-dir` supplies the source root for checkpoint discovery; image keys follow the selected CSV path contract.
- **Selection:** `--input-data` is an optional target selection CSV with an `image` column. `--truth-data` selects evaluation rows and requires paired `--coco-instances`.
- **Truth:** rows require complete selected-category annotations or `annotation_status=complete`/`--assume-annotations-complete`; `confirmed_empty=true` declares an empty row and `void_mask` marks ignored pixels.
- **Saved predictions:** offline evaluation accepts only a finalized discovery product; `--resume` and inference options are rejected.

## Outputs

- **Discovery:** writes lossless foreground candidate masks, support, scored region RLE, `prediction_manifest.json` and provenance to `--out-dir`.
- **Joint mode:** with paired truth, discovery writes `predictions/` and `evaluation/` children; offline evaluation must point at the predictions child and a separate output directory.
- **Evaluation:** writes fixed summary/metrics/per-image/boundary/coverage reports plus provenance; failures leave an incomplete partial run instead of a complete receipt.
- **Exports:** optional crop, masked-image, overlay and COCO files are additive views of the finalized prediction.

## Notes

- Discovery candidates, semantic connected regions and physical specimens are different quantities; full-image patch mode is exploratory, not verified object discovery.
- Candidate scores are matching/proposal scores, not biological confidence or class probabilities.
- Use a new output directory when changing inputs or feature recipes; `--overwrite` is rejected for in-place resume.
- Runtime defaults for seed, workers and batch size are shown by `--help` and recorded in provenance; changing them changes run identity where they affect output.
