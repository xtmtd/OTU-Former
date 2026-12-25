# otuformer downstream segment semantic

[English](downstream-segment-semantic.md) | [中文](downstream-segment-semantic.cn.md)

## Purpose

Train, predict or offline-evaluate one frozen-backbone linear or decoder pixel head for mutually exclusive semantic classes (background plus selected names). Training uses explicit selections and validation mIoU or Boundary IoU, writes portable head and recovery snapshots, and fits augmentation/long-tail/fusion only from the explicit contract. Prediction publishes lossless class masks, support, scored regions and provenance; offline evaluation scores a saved product without loading an encoder.

## Examples

```sh
# Train a head and resume verified latest state in place
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit

# Predict with source-space sliding or cached whole-image prediction
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
otuformer downstream segment semantic predict --head parts-fit/head.pth --spatial-input cache --refine-boundaries none --min-region-score 0.8 --min-region-area-fraction 0.001 --out-dir filtered
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only

# Offline evaluation against explicit truth
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir evaluation
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

Training needs paired `--train-data`/`--val-data` selections and exactly one checkpoint or spatial source for online encoding; use `--select-by` and decoder-only `--head-arch`, `--trainable-blocks` and `--backbone-learning-rate` only for decoder training. Prediction requires a fitted `--head` and one matching source; explicit feature selectors/fusion controls must match the fitted head. Offline evaluation builds no model and opens no RGB.

## Parameters

Options are grouped by shared role first, then by the leaf-specific options for `train`, `predict` and `evaluate`.

### Input and identity

### `--coco-instances`

- **Purpose:** COCO instance JSON supplying instance-mask truth and named category vocabulary for the selected semantic images. `train` reads masks for both `--train-data` and `--val-data`; offline `evaluate` reads masks for the exact `--truth-data` rows.

Each selected CSV `image` must resolve to one COCO image record with matching dimensions; duplicate normalized COCO image keys, missing records and dimension conflicts fail before output activation. COCO `segmentation` supplies target masks, named categories define the class vocabulary selected by `--categories`, and crowd/void handling follows the semantic truth reader.

- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Required for `train` and `evaluate`; `predict` does not accept it. Selected categories must exist uniquely in the COCO source, every selected row needs complete selected-category supervision (explicit `annotation_status=complete` or `--assume-annotations-complete`, with `confirmed_empty=true` for empty rows), and structural or annotation errors reject before output cleanup.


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

### Model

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

### Optimization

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
- **Type / default / values:** `int`; default `100`


### `--lr-schedule`

- **Purpose:** Learning-rate schedule: constant | warmup-cosine. Updates are optimizer steps including the final incomplete batch; resume preserves the recorded trajectory.

Recovery stores the absolute update ledger rather than reconstructing a shorter cosine suffix.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `constant` Values: `constant | warmup-cosine`.
- **Constraints / effects:** constant keeps one learning rate; warmup-cosine ramps up then decays.


### `--warmup-epochs`

- **Purpose:** Warmup length in epochs (warmup-cosine only); finite, non-negative and fractional. Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup. Uses floor(updates-per-epoch * warmup-epochs), clipped to the original horizon.

U is the retained-row update count per epoch, not a pixel count or worker count.

- **Applies to:** `train`
- **Type / default / values:** `float`; parser default `0.0`; effective default `3` with warmup-cosine and `0` with constant.
- **Constraints / effects:** An explicit nonzero value with constant is rejected. A resume keeps the saved schedule and warmup and rejects explicit conflicts.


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

### Augmentation

### `--augmentation`

- **Purpose:** Training views: none | conservative | native. conservative uses seeded flips and mild RGB photometric changes with shared target geometry; native additionally samples a square crop with side between 0.6x and 1.0x the network input, resizes it to the network size and then applies the same flips, which puts the training scale range around the tile scales used by sliding and TTA. Both augmented modes require fresh RGB and a checkpoint, not a cache.

native clamps the crop to the image's short axis (it never pads), and a view that keeps no eligible supervision falls back to the deterministic base view. Each epoch logs the augmented-foreground rate and the fallback rate, because background-only crops are legal supervision that can still starve foreground updates.

If an augmented view loses all eligible supervision, training falls back to its deterministic base view; this is part of the recorded update contract.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: `none | conservative | native`.

### Validation and checkpoints

### `--early-stopping-patience`

- **Purpose:** Positive epochs without improved foreground validation mIoU before stopping. Omitted: disabled; model selection always uses foreground mIoU.

Stopping state is saved and restored; resuming does not reset the accumulated non-improvement count.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `none`: disabled.


### `--select-by`

- **Purpose:** Best-epoch metric: foreground validation mIoU, or pooled validation Boundary IoU. Validation always computes both, so `logs/epoch_metrics.segment.csv` and the curves PDF carry `foreground_boundary_iou` either way.

Each completed epoch appends `updates`, head/backbone LR, loss components and validation metrics plus `total_epochs`, `selected_epoch`, `monitor`, `monitor_value`, `best_value`, `elapsed_seconds` and `backbone_lr` (blank without a tuned-block group). The curves PDF plots objective, validation and group-LR panels and marks the published selected epoch with its monitor/value. Logs render the shared started, epoch_complete, selected_best (after selected-head publication) and finished records; unavailable loss/LR values for a zero-update epoch are `n/a`, never zero or a carried previous value.

The choice is part of the resume identity, so a resumed run keeps the metric it started with. Boundary-IoU selection is the right choice when the boundary is the deliverable; mIoU remains the default for comparability with earlier runs.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `miou` Values: `miou | boundary-iou`.


### `--save-every-epochs`

- **Purpose:** Positive interval for head_epoch_NNNN.pth recovery snapshots. Latest is saved every completed epoch; final and early-stop epochs also get a numbered snapshot.

Managed files and temporary paths are checked before in-place append/overwrite; numbered recovery state retains optimizer, LR and RNG information.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `10`

### Inference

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


### `--megaregion-distance-px`

- **Purpose:** Merge regions across classes if their nearest foreground pixel centres are within the threshold (inclusive), transitively: A near B and B near C forms one group even if A is far from C. A distance of 2 can bridge a one-background-pixel straight gap; 0 only joins overlapping masks. Numerical masks, RLEs, alpha, scores and original counts remain unchanged. Groups may join nearby specimens through intermediate fragments and are not guaranteed insect counts.

Prediction/evaluation `per_image.csv` adds `megaregion_count` and `megaregion_distance_px` next to region/candidate counts. regions JSON records the distance and each group's ID, object IDs and source bbox. Evaluation uses the saved distance (legacy products default to 5.0) and its resolved connectivity; count-reference metrics retain region/candidate counts. Metric CSVs group attributes as identity/coverage, pixel overlap, foreground errors, boundary/distance, counts/empty cases. Names and existing values stay unchanged; confusion axes retain class order.

Candidate overlaps are preserved. Semantic parts are cropped as regions, without treating their sum as a specimen count. Crop mode is recorded in provenance and does not change numerical masks, RLEs, scores or counts. Sheets are inspection exports, not source-coordinate masks or measurement inputs.

- **Applies to:** `discover`, `predict`, `regions`, `exemplar`
- **Type / default / values:** `float`; default `5.0` Values: finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none. Values: values:** finite nonnegative float in original-image pixels. This option follows `--save-object-crops` in help/examples but also controls counting when crop export is none.

### Evaluation and reporting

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


### `--boundary-tolerance-px`

- **Purpose:** Positive boundary distance in original pixels for the matched-boundary diagnostics (`boundary_precision`/`recall`/`f1` and `per_image_boundaries.csv`). Omitted: max(1, round-half-up(0.0025 * image diagonal)); local diagnostic independent of COCO mask IoU.

The automatic tolerance varies by image diagonal. A supplied value fixes the same pixel distance for every evaluated image. This tolerance is separate from Boundary IoU, which always uses its own 2%-of-diagonal band (see the metrics note).

- **Applies to:** `discover`, `evaluate`, `exemplar`
- **Type / default / values:** `int`; default `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5)).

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


### `--seed`

- **Purpose:** Random seed (nonnegative integer) for ordering and seeded views. Discovery uses deterministic dense-solver orientation and ties.

Training initializes the linear head from the run seed and restores saved RNG state on resume.

- **Applies to:** `discover`, `train`, `regions`
- **Type / default / values:** `int`; default `42`

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `predict`, `train`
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

- **Purpose:** Training: continue a resumable semantic fit from a matching snapshot path. Prediction: continue this same request in `--out-dir` using authenticated recovery state. Incompatible with `--overwrite` and permits one active writer.

`segment` prediction resumes from verified state; training resumes from resumable snapshots. Recovery never reports an incomplete run as complete.

- **Applies to:** `train`, `predict`
- **Type / default / values:** `Path` in `train` (default `none`); `bool` in `predict` (default `false`).
- **Constraints / effects:** Training validates snapshot identity and matching inputs/settings before output mutation; prediction validates unchanged request/source/condition identity before reuse, rejects changed or foreign state before output activation, and only reuses authenticated completed rows. `--resume` is incompatible with `--overwrite`.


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

- **Training and validation selections:** both CSVs require `image` (relative to `--input-images-dir`), and rows must be disjoint by key, path and content; declared groups must also be disjoint. Class names come from the selected COCO categories.
- **Truth:** `annotation_status=complete` is read automatically; otherwise pass `--assume-annotations-complete` only after confirming no selected-category labels are missing. `confirmed_empty=true` declares an empty row; `void_mask` names a CSV-relative 8-bit single-channel PNG with values 0/255. Crowd and void pixels are ignored.
- **Augmentation and long-tail:** augmentation is opt-in and experimental; cached/spatial sources reject RGB augmentation that cannot be reproduced. Long-tail choices and `--boundary-weight` are explicit training controls, not defaults.
- **Fusion:** feature fusion supports `single-stage` (aggregate layers once), `same-grid` (progressive fusion at the original patch grid) and `multi-scale` (progressive fusion on bounded scales); aggregation supports `per-layer`, `mean`, `concat` or `weighted-sum` in their compatible modes (`weighted-sum` is multi-source single-stage, while single-source single-stage and same-grid/multi-scale require `per-layer`). `same-grid`, `multi-scale` and `weighted-sum` are nonlinear trainable fused paths and are not fixed linear probes of frozen raw features; fitted fusion state is saved with and selected alongside the task head.
- **Model and source:** `--head` restores the fitted branch, selector, fusion recipe, norm and network size. Exactly one of `--checkpoint` or `--spatial-input` is required; cached prediction supports whole-image inference only.
- **Target selection:** `--input-data` selects rows with an `image` column; image keys must match cache/product keys exactly. `--categories` filters the full saved class schema to exact names after prediction without renumbering channels.
- **Inference controls:** `--inference-mode sliding` uses `--tile-size`/`--tile-overlap` for source-space tiling; `--tta-scales` averages per-scale softmax probabilities; `--refine-boundaries guided` runs an RGB-luma guided filter and therefore needs original RGB pixels.
- **Region filtering and exports:** `--min-region-score` and `--min-region-area-fraction` drop low-confidence/tiny same-class regions and turn rejected pixels into background so masks, regions, counts and crops agree. `--save-object-crops`, `--save-masked-image` and `--save-overlay` need verified RGB; COCO exports are additive views.
- **Saved prediction product:** `--predictions` must be a finalized prediction directory with manifest, lossless masks, support, RLE and digests; interrupted or edited contradictory products are rejected rather than accepted as complete.
- **Truth selection:** `--truth-data` selects exact evaluation rows with `image`; `--coco-instances` supplies COCO masks. `annotation_status=complete` is read automatically, otherwise supply `--assume-annotations-complete`; `confirmed_empty=true` declares empty rows and `void_mask` marks ignored pixels.
- **Scope:** `--categories` selects report classes/foreground averages while still loading full-schema truth; per-class reports include background plus selected foreground rows. Unknown names fail before cleanup and duplicates resolve in saved schema order.
- **Connectivity and counts:** `--connectivity 4|8` changes only component partitioning and count reports, not original scored regions/AP. `--counts-reference` requires fixed `candidate-components` semantics and exported components in the loaded product.


## Outputs

- Fits and writes head/fusion state, class map, resumable latest/periodic snapshots (`head_latest.pth`, `save-every-epochs`) and `prediction_manifest.json`/run logs in `--out-dir`.
- `--resume` continues one request, verifies changed feature/void/settings/current-format identity, and republishes best weights at the target epoch without updates; incomplete caches require re-extraction.
- Training logs report `encoder_device` and `head_device` separately; the linear head trains on CPU and a spatial cache runs no encoder.
- In-place resume appends progress outside the log; incompatible outputs fail before cleanup. Failed or interrupted work remains explicit in `retry.csv`/recovery state; training products expose `segment-head`/`segment-training-snapshot` and `semantic_fusion_binding` identities.
- Publishes a finalized task-owned prediction product under `--out-dir` with lossless class PNGs, explicit support, scored RLE regions, `prediction_manifest.json`, provenance and completion metadata.
- With `--categories Head`, unselected labels are background in published prediction outputs while the full class map and support are preserved; provenance records retained names and filtering scope.
- Prediction journals record `semantic_fusion_binding = {feature, recipe}`; conflicting, old or changed bindings are refused before activation with a fresh-output-directory message.
- RGB inspection exports (`masked/`, `overlay/`, `crops/`) are explicit views only; binary masks do not require RGB, and crop modes need verified RGB.
- Writes `summary.json`, `metrics.csv`, per-image and boundary tables, per-object coverage, COCO/confusion/per-class reports when requested and provenance bound to the prediction manifest under `--out-dir`.
- Reports pixel IoU/Dice, Boundary IoU (2%-of-diagonal inner band), HD95 surface distance and false-negative/false-positive splits per class and image, plus count-kind and empty-image semantics.
- Missing support or truth rows produce an explicit incomplete report with no complete aggregate metrics; failures leave a partial run, never a complete receipt.
- Output evaluation must be separate from its input product; `--overwrite` cannot place evaluation inside the input product.


## Notes

- Feature resolution supports complete `--feature-layers` or mutually exclusive `--feature-layer-preset last|last4|distributed4`. Feature fusion supports `single-stage`, `same-grid` and `multi-scale` with compatible aggregation (`per-layer`, `mean`, `concat` or `weighted-sum`); nonlinear fused paths are trained and saved with the task head and are not fixed linear probes of frozen raw features.
- Current segmentation artifacts use the single unversioned `segment-head` and `segment-training-snapshot` structures with ordered source/fusion state (`semantic_fusion_binding`) and reject incompatible `whole-specimen-pad` bindings; historical numbered heads/snapshots are refused with retrain/restart instructions. Changing feature or head versions requires retrain with the current version and re-extract of incompatible caches.
- Calibration/threshold exchange is nonlinear and is not implied; review the metrics guide before comparing runs.
- Use a new output directory when changing the feature recipe or class set; `--overwrite` is incompatible with in-place resume.
- Head final factors refer to the original patch grid; decoder factors 2x/4x and fusion outputs are resized to the linear grid without unintended second enlargement.
- With a cache, provide verified `--input-images-dir` or explicitly select `--refine-boundaries none`; guided refinement needs original pixels.
- Only explicit `--head-arch linear` runs as a linear head; saved decoder heads are never reinterpreted as linear heads. Saved `same-grid`, `multi-scale` or `weighted-sum` recipes are nonlinear trained fusion and are restored as fitted state, not treated as fixed linear probes of frozen raw features.
- Never claim optional outputs were generated or combine edited masks with old RLE scores; use a new output directory for changed inputs or recipes.
- Formal detection AP defaults retain `maxDets=1,10,100` for report comparison; candidate-component counts remain separate from instance counts and target-image counts.
- `--categories` filters report classes/foreground averages without retraining or renumbering; Head predictions on another class still count as false positives and Head truth predicted as another class as false negatives.
- Incomplete annotation rows are unknown rather than confirmed negatives; in regions only explicit partial/unknown rules apply, while semantic truth requires complete selected-category supervision.
- Evaluation metrics are software-exposed measurements; threshold exchange or nonlinear calibration is not implied.
