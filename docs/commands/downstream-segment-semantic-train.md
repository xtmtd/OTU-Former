# otuformer downstream segment semantic train

[English](downstream-segment-semantic-train.md) | [中文](downstream-segment-semantic-train.cn.md)

## Purpose

Train one frozen-backbone linear or decoder pixel head for mutually exclusive semantic classes (background plus selected names). Selection uses foreground validation mIoU or Boundary IoU, writes portable head and recovery snapshots, and fits augmentation/long-tail/fusion settings only from the explicit training contract.

## Examples

```sh
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
# Resume verified latest state in place; do not pass --overwrite
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit
```

Training needs paired `--train-data`/`--val-data` selections and exactly one checkpoint or spatial source for online encoding. Use `--select-by` to choose validation mIoU or Boundary IoU; use `--head-arch decoder`, `--trainable-blocks` and `--backbone-learning-rate` only for decoder training.

## Parameters

### Input and identity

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

### `--resume`

- **Purpose:** Continue this same request in `--out-dir` using authenticated recovery state; incompatible with `--overwrite` and permits one active writer.

`segment` prediction/evaluation resumes from verified state; training resumes from resumable snapshots. Recovery never reports an incomplete run as complete.

- **Applies to:** `semantic train`, `semantic predict`, `semantic evaluate`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Validates unchanged request/source/condition identity before reuse, rejects changed or foreign state before output activation, and only reuses authenticated completed rows. `--resume` is incompatible with `--overwrite`.

### Device and parallelism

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

- **Training and validation selections:** both CSVs require `image` (relative to `--input-images-dir`), and rows must be disjoint by key, path and content; declared groups must also be disjoint. Class names come from the selected COCO categories.
- **Truth:** `annotation_status=complete` is read automatically; otherwise pass `--assume-annotations-complete` only after confirming no selected-category labels are missing. `confirmed_empty=true` declares an empty row; `void_mask` names a CSV-relative 8-bit single-channel PNG with values 0/255. Crowd and void pixels are ignored.
- **Augmentation and long-tail:** augmentation is opt-in and experimental; cached/spatial sources reject RGB augmentation that cannot be reproduced. Long-tail choices and `--boundary-weight` are explicit training controls, not defaults.
- **Fusion:** feature fusion supports `single-stage` with fixed `per-layer`, `mean` or `concat` aggregation; `same-grid`, `multi-scale` and `weighted-sum` are nonlinear/unsupported trainable routes and cannot be claimed as linear probes.

## Outputs

- Fits and writes head/fusion state, class map, resumable latest/periodic snapshots (`head_latest.pth`, `save-every-epochs`) and `prediction_manifest.json`/run logs in `--out-dir`.
- `--resume` continues one request, verifies changed feature/void/settings/current-format identity, and republishes best weights at the target epoch without updates; incomplete caches require re-extraction.
- Training logs report `encoder_device` and `head_device` separately; the linear head trains on CPU and a spatial cache runs no encoder.
- In-place resume appends progress outside the log; incompatible outputs fail before cleanup. Failed or interrupted work remains explicit in `retry.csv`/recovery state; training products expose `segment-head`/`segment-training-snapshot` and `semantic_fusion_binding` identities.

## Notes

- Feature resolution supports complete `--feature-layers` or mutually exclusive `--feature-layer-preset last|last4|distributed4`. `single-stage` is the only supported fusion recipe for this project contract; `same-grid`, `multi-scale` and `weighted-sum` are unsupported and must not be described as fixed linear probes.
- Current segmentation artifacts use the single unversioned `segment-head` and `segment-training-snapshot` structures with ordered source/fusion state (`semantic_fusion_binding`) and reject incompatible `whole-specimen-pad` bindings; historical numbered heads/snapshots are refused with retrain/restart instructions. Changing feature or head versions requires retrain with the current version and re-extract of incompatible caches.
- Calibration/threshold exchange is nonlinear and is not implied; review the metrics guide before comparing runs.
- Use a new output directory when changing the feature recipe or class set; `--overwrite` is incompatible with in-place resume.
