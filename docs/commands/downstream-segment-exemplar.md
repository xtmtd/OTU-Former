# otuformer downstream segment exemplar

[English](downstream-segment-exemplar.md) | [中文](downstream-segment-exemplar.cn.md)

## Purpose

Match a reference concept across target images using one frozen checkpoint or completed spatial product and explicit reference input. This is frozen-feature inference research: masks use original-image coordinates, empty final masks report `not_found` with full support, and official prototype averaging versus the separately identified score-fusion extension stay distinct.

### Quick Start

```sh
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --input-data targets.csv --out-dir matching
```

`refs.csv` is a human CSV (one row per reference). For example, a one-row RGBA cutout or explicit mask reference:

```csv
id,image,mask
ref1,refs/ref1.png,masks/ref1.png
```

`--reference-data` and `--reference-manifest` are mutually exclusive; `--categories` names the single concept for `--reference-data`. See the Inputs section for the CSV/COCO/alpha/full-image rules. Advanced frozen manifests, debiased calibration, multi-condition and held-out-species workflows are documented after the basic examples.

## Examples

```sh
# Basic CSV target matching (targets selected by --input-data; references from refs.csv)
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --input-data targets.csv --out-dir matching
# RGBA cutout references resolve alpha automatically; plain RGB requires explicit full-image
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --categories Head --reference-data refs.csv --foreground-source alpha --out-dir exemplar-alpha
# COCO annotations may resolve reference mask/box supports when inline CSV support is empty
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --coco-instances parts.json --support-type mask --out-dir exemplar-coco
# Offline evaluation takes a finalized exemplar product and does not load a model
otuformer downstream segment exemplar --predictions matching --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir matching-eval
```

Advanced/reproducibility examples (optional, not required for the Quick Start):

```sh
# Frozen machine manifest, debiased view, explicit basis artifact and shared calibration inputs
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --reference-manifest references.json --support-type mask --feature-view debiased --basis-artifact basis.npz --calibration-data cal.csv --calibration-coco-instances parts.json --out-dir exemplar-debiased
# One-shot reporting separates each reference and reports macro/diagnostic distributions
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --reference-manifest references.json --support-type box --reference-mode one-shot --out-dir exemplar-oneshot
```

Exemplar matching is frozen-feature inference, not a trained detector or instance segmenter. Declared conditions and official-versus-extension methods remain separate; `not_found` publishes full image support with an empty foreground mask.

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


### `--reference-data`

- **Purpose:** Human reference CSV (one row per reference), canonicalized in memory to the frozen manifest identity without hand-writing JSON. Mutually exclusive with `--reference-manifest`; online inference requires exactly one reference source and offline evaluation rejects both.

`--foreground-source` selects annotation supports (inline mask/box/point columns or `--coco-instances` annotation resolution), RGBA alpha, or explicit full-image; plain RGB with no annotation data never silently becomes full-image.

- **Applies to:** `regions`, `exemplar`
- **Format / minimum fields:** CSV requires `image` relative to `--input-images-dir`; optional `id`, `annotation_id`, `species`; inline supports `mask` relative to the CSV, COCO-xywh `box_x`/`box_y`/`box_w`/`box_h`, and `point_x`/`point_y`. Extra metadata columns such as `label` are ignored; duplicate keys/non-empty annotation IDs, partial support families, unsafe paths and dimension mismatches reject.
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** `--categories` names the single concept when provided; when omitted, a unique category from `--coco-instances` is inferred and required if multiple categories exist. CSV raw bytes/path/source kind and canonical manifest digest join the request/resume binding before preflight; changed CSV bytes or path reject reuse. Reference/target/calibration overlap includes CSV image paths even when `id` aliases them.


### `--reference-manifest`

- **Purpose:** Advanced frozen `otuformer.exemplar.references.v1` JSON manifest for machine workflows and reproducible multi-condition experiments; mutually exclusive with `--reference-data`, required online only when no CSV is supplied, and rejected for offline evaluation.

Old annotation manifests without `foreground_source` remain valid with annotation defaults. Reference `annotation_id` is optional and is not fabricated for image-only/alpha/full-image references; non-empty duplicates reject and unique `image_key` identifies every reference. Non-annotation condition references may omit support fields; mixed manifests use support fields for annotation conditions while alpha/full-image ignore them.

- **Applies to:** `exemplar`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Strict schema/path validation applies: relative paths normalize without symlink/escape, image dimensions must match, and calibration condition sets are complete and ordered. For manifest `auto`, a unique matching condition must exist; old manifests default to annotation, ambiguous manifests require explicit `--foreground-source`.


### `--foreground-source`

- **Purpose:** Select how reference foreground support is derived: `annotation` uses CSV/manifest annotation supports or COCO resolution; `alpha` uses the RGBA alpha channel with shared regions alpha-foreground semantics; `full-image` uses every pixel including background as reference support and still emits a normal pixel mask/derived boxes, reported separately and never coerced to mask.

`auto` (the default) resolves annotation when any CSV support data, non-empty `annotation_id`, or explicit `--support-type` is present; it never falls back to alpha for supplied, partial or ambiguous annotation data. Without those inputs, valid non-empty RGBA alpha resolves `alpha`; otherwise plain RGB resolves annotation from matching `--coco-instances` reference annotations (mask when segmentation is present, else box). Plain RGB with no support/COCO match rejects and requires explicit `full-image` (background is never guessed). Manifest `auto` requires a unique matching calibration condition; resolved values are persisted, never `auto`.

- **Applies to:** `regions`, `exemplar`
- **Type / default / values:** `str`; default `auto`. Values: `auto | annotation | alpha | full-image`.
- **Constraints / effects:** `--support-type` is valid only with `foreground_source=annotation`. Explicit `alpha`/`full-image` require empty CSV support columns and reject supplied support data; alpha requires an RGBA image with non-empty foreground (invalid alpha follows the multi-reference removal rule); full-image has no geometry-invalid support. For annotation with no inline support, `--coco-instances` resolves mask by default when segmentation is present or box when only bbox exists; explicit `--support-type mask|box` remains available (point is CSV-only).


### `--coco-instances`

- **Purpose:** COCO instances JSON with two roles: resolves reference annotation mask/box supports for `--reference-data --foreground-source annotation` when inline support is empty, and supplies target truth masks with `--truth-data`. It appears in Input data before task/evaluation options.

Reference lookup matches exact normalized relative CSV `image` keys to COCO `images.file_name` (duplicate normalized COCO image entries reject; no basename fallback), uses single `--categories` or infers it when COCO has exactly one category, and selects by supplied `annotation_id` (canonical decimal integer strings compare numerically, otherwise exact string) or requires exactly one concept annotation on that image (zero/multiple reject). Inline CSV support takes precedence per row; COCO segmentation supplies mask, COCO `bbox` (xywh) supplies box, and COCO keypoints are unsupported. With auto foreground source and no inline/anonymous annotation selector, matching COCO reference annotations resolve annotation supports by default.

- **Applies to:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Required with `--truth-data` for paired evaluation; permitted without truth only when resolving reference annotation supports. Reference/target/calibration role overlap still rejects. COCO structural errors reject before output activation.


### `--truth-data`

- **Purpose:** Explicit truth CSV with an image column and complete selected-category annotations. For discovery this enables joint evaluation or selects offline evaluation rows.

A truth row without a successful prediction produces incomplete coverage and exit 1, not a reduced-subset aggregate.

- **Applies to:** `discover`, `evaluate`, `regions`, `exemplar`
- **Type / default / values:** `Path` in `discover` (default `none`); `Path` in `evaluate` (required).


### `--categories`

- **Purpose:** Exact concept category name for `--reference-data`. When provided, it must contain exactly one name; when omitted, a unique category in `--coco-instances` is inferred automatically and multiple COCO categories require this option.

For exemplar evaluation, `--categories` selects the report class and must match the exemplar product concept when supplied; record names in saved class/provenance order without renumbering.

- **Applies to:** `exemplar`
- **Type / default / values:** `str`; repeatable; default `none`. Omitted: inferred from a single COCO category for `--reference-data` (or all saved classes for offline evaluation).
- **Constraints / effects:** Unknown names fail before output cleanup; multiple names reject for `--reference-data` concept binding. Selected names are recorded in manifest/provenance; no encoder work is reduced by selecting a subset.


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


### `--basis-artifact`

- **Purpose:** Compatible `otuformer.exemplar.positional-basis.v1` NPZ for spatial-input debiased inference only; checkpoint debiased inference constructs the basis itself and raw inference rejects basis options.

- **Applies to:** `exemplar`

- **Type / default / values:** `Path`; default `none`.

### Exemplar

### `--support-type`

- **Purpose:** Annotation reference support kind: `mask` uses a binary mask path, `box` uses COCO-xywh CSV columns or COCO `bbox` converted to continuous original-coordinate `box_xyxy`, and `point` uses original-coordinate `point_xy` seed tokens (CSV-only).

With CSV annotation data, omission is allowed only when exactly one support family is present; multiple families reject as ambiguous unless the flag selects one. When CSV annotation data is absent and COCO annotations resolve references, omission defaults to mask when segmentation is present and box otherwise; explicit `mask` or `box` can override. Alpha/full-image sources reject this flag.

- **Applies to:** `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `mask | box | point`.
- **Constraints / effects:** Mask rasterization uses the released INSID3 resize/fallback path; box/point geometry follows clipping/rounding and invalid-reference removal rules; point is seed-only and COCO keypoints are unsupported. The selected kind is recorded in the condition/provenance and never silently coerced to another kind.


### `--reference-mode`

- **Purpose:** `multi-shot` uses the declared ordered reference set as one prompt; `one-shot` runs each manifest reference separately and reports reference-level distribution.

- **Applies to:** `exemplar`

- **Type / default / values:** `str`; default `multi-shot`. Values: `one-shot | multi-shot`.


### `--fusion-mode`

- **Purpose:** `prototype` is the official INSID3 prototype-averaging route; `score` is the operator-approved OTU-Former arithmetic-mean score-fusion extension, reported separately.

- **Applies to:** `exemplar`

- **Type / default / values:** `str`; default `prototype`. Values: `prototype | score`.


### `--feature-view`

- **Purpose:** `raw` uses raw channel-normalized spatial features; `debiased` projects off an estimated positional basis and calibrates one shared rank for the declared scope.

- **Applies to:** `exemplar`

- **Type / default / values:** `str`; default `raw`. Values: `raw | debiased`.


### `--calibration-data`

- **Purpose:** Calibration selection CSV paired with `--calibration-coco-instances`; every selected image needs eligible confirmed-positive exact-concept truth and must be disjoint from references, targets and held-out species.

- **Applies to:** `exemplar`

- **Type / default / values:** `Path`; default `none`.


### `--calibration-coco-instances`

- **Purpose:** COCO instances truth for `--calibration-data`; both calibration options must be supplied together and resolve the manifest concept and dataset.

- **Applies to:** `exemplar`

- **Type / default / values:** `Path`; default `none`.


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


### `--connectivity`

- **Purpose:** Same-class region connectivity: 4 | 8. Predict uses it when extracting counts and scored regions from the final class PNG. Evaluate inherits the saved setting unless overridden; an override recomputes counts only, while AP still uses the saved scored regions. Neither mode changes class PNGs or pixel metrics.

Offline count recomputation cannot invent probability scores. Pixel metrics and discovery proposal connectivity are independent of this option.

- **Applies to:** `predict`, `evaluate`, `exemplar`
- **Type / default / values:** `int` in `predict` (default `8`); `int` in `evaluate` (default `none`).


### `--counts-reference`

- **Purpose:** Truth CSV count column for candidate-component count comparison only; semantics are fixed internally to `candidate-components` (no separate semantics option) and compare retained exported candidate components, never target images, merged concept masks or unverified truth instance counts.

Online inference with `--counts-reference` automatically enables persisted candidate-component export and requires paired truth data. Offline `--predictions` evaluation cannot mutate the input product: it rejects before output activation unless the existing product manifest declares component export and its rows validate; the SQL column must exist in truth data.

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** `--connectivity` controls component partitioning without changing matching or the concept mask. Counts declaration is persisted in manifests/reports with semantics `candidate-components`; any other declaration is rejected.

### Runtime and reproducibility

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

- **Applies to:** `exemplar`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Output directory for the product root, tables, payload directories and run log. Paired truth evaluation writes `evaluation/` reports under it; offline evaluation requires a separate directory.

Choose a new run directory. Prediction writes `manifest.json`, `predictions.jsonl`, `per_image.csv`, `objects.csv` and top-level payload directories; offline evaluation writes reports only.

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

- **Applies to:** `exemplar`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Validates unchanged request/source/condition identity before reuse, rejects changed or foreign state before output activation, and only reuses authenticated completed rows. `--resume` is incompatible with `--overwrite`.


### `--save-object-crops`

- **Purpose:** Pass an explicit value: `--save-object-crops separate` saves one tight RGBA PNG per discovery candidate, semantic region, or region cluster component; `--save-object-crops sheet` restores all regions to their original relative positions and crops the collective tight bounding box; `--save-object-crops megacrops --megaregion-distance-px 5` does this separately for each spatial distance group. Omission or `none` disables exports. The former bare flag is rejected. All enabled modes require original RGB; cached sources need --input-images-dir and matching image hashes.

Sheet and megacrops preserve source positions, native RGB and union alpha; they do not rearrange parts, rescale, fill gaps or add labels. A single crop is unchanged; zero regions write no crop. For `group/a.jpg`, sheet writes `crops/group/a.png`, megacrops writes `crops/group/a-megaregion-0001.png` etc., and separate retains `crops/group/a-<object_id>.png`. Each merged export entry retains source offsets and adds `sheet_bbox_xywh` relative to its merged crop; megacrops also records `megaregion_id`. Exemplar `objects.csv` retains source offsets and the shared crop path, and row `exports` plus `per_image.csv` record `crop_count` and exact mask-border `megaregion_count`, including transient crop components when component export is disabled.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | separate | sheet | megacrops`.


### `--save-masked-image`

- **Purpose:** `none` saves no masked-image export. `black` preserves the original RGB background and paints supported predicted foreground solid black. `binary` shows foreground white and background black without requiring original RGB. `color` paints each class or region cluster with its deterministic class color on a black canvas; background label 0 stays black and `color` needs no original RGB. Unsupported pixels use a gray checkerboard.

Pass the value directly, for example `--save-masked-image color`. This display does not replace the lossless class PNG plus recorded support coverage required for evaluation. Only `black` requires original RGB and cache image identity checks; `binary` and `color` work from cached masks alone.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | black | binary | color`.


### `--save-overlay`

- **Purpose:** `none` saves no overlay. `color` draws class-colored boundaries and object IDs on original RGB. `color-fill` additionally blends each class or cluster with a translucent class-colored fill (alpha 0.45) plus contours and IDs on the original RGB. `monochrome` draws black boundaries with a white outer line and black/white ID labels on the same RGB background.

Pass the value directly, for example `--save-overlay color-fill`. All non-`none` modes require original RGB; cached sources need `--input-images-dir` and matching image bytes. Use class PNG/support for arithmetic; overlays are not calibrated probabilities.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | color | color-fill | monochrome`.


### `--save-support`

- **Purpose:** `none` saves no support PNG. `png` saves the 0/255 canvas support image next to its label as `labels/<stem>.support.png`. Support coverage is always encoded in `predictions.jsonl`, `per_image.csv` and product metadata (`support_kind=full_canvas`); omission implies full-canvas support in `none` products, while a manifest declaring `png` requires a validated support PNG for every row and a flat `none` product forbids support PNG paths. `none` avoids writing the default all-white image without changing evaluation coverage.

Pass the value directly, for example `--save-support png`. Offline evaluation rejects an explicit value.

- **Applies to:** `exemplar`
- **Type / default / values:** `str`; default `none`. Values: `none | png`.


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


### `--export-components`

- **Purpose:** Persist connected candidate component regions derived from the final merged mask in row components, `per_image.csv`, `objects.csv`, `regions/<stem>.json` and component COCO exports as an additive view; it does not alter INSID3 matching, scores or the primary mask.

Components are candidate regions, not instances. Online `--counts-reference` automatically enables this export even when the flag is omitted; the flag remains available to export components without requesting counts.

- **Applies to:** `exemplar`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Uses `--connectivity` (`4` or `8`) for partitioning and shared export options for COCO/crop views; exported component scores/ranks are within-export ordering, not probabilities.


### `--save-basis`

- **Purpose:** Write the computed positional-basis NPZ for checkpoint debiased inference only; incompatible with spatial-input and raw inference and never overwrites an input.

- **Applies to:** `exemplar`

- **Type / default / values:** `Path`; default `none`.


## Inputs

- **Reference CSV:** `--reference-data refs.csv` has `image` relative to `--input-images-dir`, optional `id` (defaults to normalized image path), optional `annotation_id`/`species`, inline support columns `mask` (relative to CSV), `box_x`/`box_y`/`box_w`/`box_h` (COCO xywh), `point_x`/`point_y`, or COCO-resolved mask/box annotation support with `--coco-instances` (point is CSV-only). Extra metadata columns such as `label` are ignored; partial support families, duplicate keys/non-empty annotation IDs, unsafe paths and dimension mismatches reject.
- **Foreground source:** `--foreground-source auto|annotation|alpha|full-image` defaults to `auto`: explicit CSV support data, non-empty `annotation_id` or explicit `--support-type` selects annotation and never falls back alpha; valid non-empty RGBA alpha selects alpha only with no annotation inputs; otherwise plain RGB resolves annotation from matching COCO reference annotations (mask if segmentation exists else box), and only rejects requiring explicit `full-image` when no matching COCO support exists (background is never guessed). `full-image` uses all pixels including background, still emits a normal mask/derived boxes, and is reported separately; alpha uses shared regions alpha semantics and is reported as source `alpha`.
- **COCO resolution:** with no inline mask/box support, reused `--coco-instances` matches normalized relative CSV `image` keys to COCO `images.file_name` exactly (duplicate normalized COCO images reject; no basename fallback), uses single `--categories` or infers it when COCO has exactly one category, and selects by normalized `annotation_id` or unique concept annotation on that image (zero/multiple reject); auto annotation resolution defaults to mask when segmentation exists else box. Inline support takes precedence per row; COCO segmentation supplies mask, COCO bbox xywh supplies box.
- **Concept and identity:** `--reference-data` uses `--categories` (exactly one concept) when provided or infers a unique COCO category when omitted; CSV identity defaults `dataset_id` to the resolved input-images directory basename and `species_condition` to `same-species`. Unique `image_key` identifies references; `annotation_id` is optional and never fabricated for image-only/alpha/full-image rows.
- **Advanced manifest:** `--reference-manifest references.json` is the strict `otuformer.exemplar.references.v1` machine contract for reproducible/multi-condition workflows. It uses ordered references (`image_key`, `image`, width/height, optional `annotation_id`/`species`/support fields) and ordered `calibration_conditions` (`foreground_source` optional default annotation, `support_type` only for annotation, `reference_mode`, `fusion_mode`). Old annotation manifests remain compatible; old/new ambiguity requires explicit foreground/support selection. A minimal annotation manifest example:

```json
{
  "schema_version": "otuformer.exemplar.references.v1",
  "dataset_id": "Lucaninae-v2",
  "concept": "Head",
  "species_condition": "same-species",
  "selection": {"rule": "manifest-order"},
  "references": [
    {"image_key": "ref1", "image": "images/ref1.png", "annotation_id": 1, "width": 224, "height": 224, "mask": "masks/ref1.png"}
  ],
  "exclusions": [],
  "calibration_conditions": [{"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}]
}
```

- **Target selection and overlap:** `--input-data` selects target images only; omitted follows the all-source default before overlap checks. References, calibration images and targets must be disjoint by keys/paths; explicit target selection is required when references live in the source set.
- **Calibration and basis (debiased only):** `--calibration-data` must be paired with `--calibration-coco-instances` and contain confirmed-positive exact-concept truth disjoint from references/targets/held-out species. `--basis-artifact` is accepted only for spatial-input debiased inference; checkpoint debiased constructs the basis and may write `--save-basis`. Raw inference rejects basis options. Full-image leave-one-reference-out calibration uses all held-out pixels as truth+eligible (including background) as an explicit all-foreground target recorded in rank-selection provenance; alpha LORO uses the alpha foreground mask; independent validation uses declared calibration truth unchanged.

## Outputs

- **Product root:** `--out-dir` contains `manifest.json` (task type, schema/version, source/feature identity, concept/dataset/condition, reference identities, basis/rank selection, component/count declarations, table/COCO hashes and provenance), `predictions.jsonl`, `per_image.csv`, `objects.csv`, root-level authenticated `coco_instances.*.json` exports, and managed payload directories at the top level: `labels/`, `regions/`, optional `reference_results/` (one-shot), `crops/`, `masked/` and `overlay/`; `labels/<stem>.support.png` is written only with `--save-support png`. `per_image.csv` records component/crop/megaregion counts and `objects.csv` records exported component rows, keeping the same product-table style as other segment leaves; the reader verifies committed table and `coco_exports` digests when present.
- **Reference provenance:** `manifest.json` records reference source kind (`manifest`/`csv`), source path/raw sha256, canonical manifest sha256, identity digest and condition/provenance. CSV mode also snapshots CSV bytes/path before preflight; changed bytes or path reject resume reuse. Resolved foreground source is always canonical (`annotation`/`alpha`/`full-image`), never `auto`.
- **Full-image and alpha:** full-image still emits normal pixel masks and derived box views, recorded/evaluated separately from mask; alpha emits masks with source `alpha`. Empty final masks publish `not_found` with full support and score null; nonempty accepted-cluster masks carry maximum contributing cluster `combined` score (`max-accepted-cluster-combined`), while no-matched-cluster fallback uses null score and `candidate-support-fallback`.
- **Online evaluation:** paired `--truth-data`/`--coco-instances` runs the shared evaluation adapter after prediction finalization and before the final publication receipt; evaluation failure leaves a receipt-less resumable run. Fixed evaluation inventory covers summary/metrics/per-image/boundary/coverage/provenance plus optional COCO/confusion/per-class reports; one-shot reports reference-level macro means/distributions and per-reference diagnostics (aggregate confusion/per-class files omitted).
- **Counts/components:** `--counts-reference` fixes semantics to `candidate-components` and, online, auto-enables persisted component export; offline evaluation accepts counts only when the existing product declares/validates components. `--export-components` remains for explicit component-only export; components are persisted in row components, `per_image.csv`, `objects.csv`, `regions/<stem>.json` and COCO component exports, not a separate components directory.
- **Recovery:** `--resume` continues the same request in `--out-dir`, validates unchanged request/source/CSV bytes/condition/basis identity with one active writer, reuses authenticated rows, invalidates attached evaluation before recomputation, and commits completion only after finalization/evaluation; incompatible with `--overwrite`. Offline evaluation rejects `--resume` and inference options.

- **Console and log:** Persisted run log is `<out-dir>/logs/downstream-segment-exemplar.log` with `Command:`, Requested/Effective settings, started/complete/error stage records; progress bars are terminal-only on stderr and never written to logs. Preflight rejection creates no new log boundary.

## Notes

- **Advanced vs basic:** ordinary use needs `--reference-data`, one model source (`--checkpoint` or `--spatial-input`), target inputs, and `--out-dir`; `--reference-manifest`, debiased calibration/basis, multi-condition and held-out-species workflows are advanced reproducible paths. Raw is the default feature view; scoring is fixed INSID3 prototype averaging (official) or the separately identified arithmetic-mean score-fusion extension.
- **Condition isolation:** mask, box, point, alpha and full-image conditions are recorded and reported separately; box/point/alpha rasterizations are explicit adaptations and never silently reported as annotated mask. Point is seed-only support; COCO keypoints are unsupported.
- **Safety:** input/product paths reject symlink/escape collisions and output cleanup protects inputs; `--overwrite` clears only after preflight and never enables in-place resume. Do not describe reference matching as detection/instance segmentation or biological confidence.
- **Evidence:** software gates verify contracts and fixtures, not real-data quality or accelerator throughput; CUDA/MPS and full benchmark quality remain external checks.
