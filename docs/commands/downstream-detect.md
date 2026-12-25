# otuformer downstream detect

[English](downstream-detect.md) | [中文](downstream-detect.cn.md)

## Purpose

Axis-aligned object detection over OTU-Former SSL spatial features with a category-driven whole-insect or named-part vocabulary. The workflow trains an EMA-selected detection head, publishes recoverable boxes and optional overlays, and evaluates saved predictions offline without loading an encoder. It does not predict masks, rotated boxes, tiles, automatic splits, or a task-specific biological switch.

## Examples

```bash
otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --feature-layer-preset distributed4 \
  --feature-fusion multi-scale --detection-level-policy selected --out-dir detect-fit

otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --learn-query-content false --out-dir detect-fit-candidate

otuformer downstream detect predict --head detect-fit/head.pth --checkpoint ssl.pth \
  --input-images-dir images --input-data test.csv --out-dir detect-predictions

otuformer downstream detect evaluate --predictions detect-predictions \
  --truth-data test.csv --coco-instances instances.json \
  --assume-annotations-complete --out-dir detect-evaluation

# Resume a paired snapshot and a recoverable partial prediction:
otuformer downstream detect train --resume detect-fit/head_latest.pth --max-epochs 20 \
  --out-dir detect-fit # matching inputs/settings are still required
otuformer downstream detect predict --resume --head detect-fit/head.pth \
  --checkpoint ssl.pth --input-images-dir images --out-dir detect-predictions
```

## Parameters

Options are grouped by shared role first, then by the leaf-specific options for `train`, `predict` and `evaluate`.

### Input and identity

### `--coco-instances`

- **Purpose:** COCO instance JSON supplying declared bbox annotations and named categories for the selected train/validation rows or evaluation truth rows.
- **Format / minimum fields:** COCO instance JSON with `images`, `annotations` and named `categories`; bbox input follows `--input-bbox-format`.
- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Every selected image must match one COCO image record with matching dimensions; duplicate normalized COCO image keys are rejected. Category IDs are resolved from unique named categories in the JSON.


### `--categories`

- **Purpose:** Repeatable exact category name selecting or restricting the fitted class vocabulary; each leaf uses its role-specific rule.
- **Applies to:** `train`, `predict`, `evaluate`
- **Type / default / values:** `str` repeatable; default `none`.
- **Constraints / effects:** `train` defines the fitted class order and defaults to all named COCO categories in ID order; `predict` filters final boxes after the global cap and inclusive score floor without replenishment and defaults to all classes; `evaluate` must match the saved product vocabulary in order when supplied and defaults to all saved classes.


### `--assume-annotations-complete`

- **Purpose:** Declares that selected-category annotations are complete for supervised rows without an explicit `annotation_status`.
- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** CSV `annotation_status=complete` is accepted automatically; explicit `partial`/`unknown` rows fail and are not overridden by this flag. Annotation presence alone cannot prove completeness.


### `--input-bbox-format`

- **Purpose:** Declares how COCO `bbox` values are interpreted as source-image geometry.
- **Applies to:** `train`, `evaluate`
- **Type / default / values:** `str`; default `xywh`; values: `xywh | xyxy | auto`.
- **Constraints / effects:** `xywh` is `x,y,width,height`; `xyxy` is `x0,y0,x1,y1`; `auto` requires one uniquely valid interpretation across selected boxes and rejects ambiguous inputs without guessing.


### `--train-data`

- **Purpose:** Training selection CSV supplying the training image rows and their declared bbox truth through the COCO source.
- **Format / minimum fields:** CSV with `image` (path relative to the selection or image root); optional `id`, `annotation_status`, `confirmed_empty`, `coco_image_id`, group and metadata columns.
- **Applies to:** `train`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** The CSV must contain `image`; `id`, `annotation_status`, `confirmed_empty`, `coco_image_id` and metadata columns are optional. Rows without `annotation_status` require `--assume-annotations-complete`; empty selected-category rows require `confirmed_empty=true`; declared COCO truth is never replaced by segmentation.


### `--val-data`

- **Purpose:** Validation selection CSV used for fixed EMA decoding and best-epoch selection.
- **Format / minimum fields:** CSV with the same required and optional columns as `--train-data`.
- **Applies to:** `train`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Must use the same category vocabulary as training and be disjoint from training by image identity, image content and supplied groups; every validation row must pass the same completeness rules as training.


### `--group-column`

- **Purpose:** Optional specimen/group metadata column used to enforce disjoint train/validation groups.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** When supplied, every selected row must have a non-empty value in this column and train/validation groups must be disjoint; image/content disjointness is still required without it.


### `--head`

- **Purpose:** Fitted detection `head.pth` used as the inference model and identity boundary.
- **Applies to:** `predict`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** The head must be a selected EMA detection head; its recipe, category map, feature contract, level plan and fusion binding are enforced before inference or output mutation.


### `--input-data`

- **Purpose:** Optional prediction selection CSV naming the image rows to predict.
- **Format / minimum fields:** CSV with `image` (path relative to `--input-images-dir`); optional `id` and metadata columns.
- **Applies to:** `predict`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** When omitted, images under `--input-images-dir` are scanned in sorted relative order; supplied rows require unique image keys and paths contained in the image root.


### `--predictions`

- **Purpose:** Saved detection prediction product directory evaluated offline against explicit truth.
- **Applies to:** `evaluate`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** The product reader strictly validates the manifest, checksums, numeric units, CSV/COCO consistency and request bounds; no encoder, checkpoint or spatial source is opened. Keep `--out-dir` separate from this product.


### `--truth-data`

- **Purpose:** Truth selection CSV selecting the exact ordered images scored in offline evaluation.
- **Format / minimum fields:** CSV with `image` (relative path); optional `id`, `annotation_status`, `confirmed_empty` and metadata columns.
- **Applies to:** `evaluate`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Truth image keys must match the saved product request exactly, including zero-detection images; missing or extra coverage fails instead of shrinking the denominator.

### Feature source

### `--checkpoint`

- **Purpose:** OTU-Former SSL checkpoint used as the online spatial feature source.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Online runs require exactly one of `--checkpoint` or `--spatial-input`, and `--checkpoint` requires `--input-images-dir`; prediction also requires the encoded feature contract to match the fitted head.


### `--spatial-input`

- **Purpose:** Completed spatial-feature product used instead of online checkpoint encoding.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Mutually exclusive with `--checkpoint`; cached views must match the requested features and fitted contract. Fixed spatial inputs reject augmentation, encoder tuning and multi-scale TTA; prediction supports single-view only.


### `--input-images-dir`

- **Purpose:** Root directory of original source images for image loading, online encoding and RGB overlays.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `Path`; default `none`.
- **Constraints / effects:** Required with `--checkpoint` and for online image preparation; prediction also requires it for the image inventory, and RGB overlays from a spatial cache require it.


### `--feature-branch`

- **Purpose:** Selects the SSL checkpoint branch read for spatial features.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `teacher`; values: `teacher | student`.
- **Constraints / effects:** `teacher` reads the EMA teacher branch; `student` reads the student branch. Prediction inherits the fitted head branch when omitted; explicit values must match the fitted head contract.


### `--feature-layers`

- **Purpose:** Ordered complete transformer block paths read as spatial feature sources.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `none`; values: one or more complete `blocks.N` paths, e.g. `blocks.2,blocks.11`.
- **Constraints / effects:** Mutually exclusive with `--feature-layer-preset`. Omitted: last block for train; prediction inherits the fitted head layers. Explicit paths record no preset and explicit conflicts with the fitted head fail.


### `--feature-layer-preset`

- **Purpose:** Named ordered spatial feature-layer selector resolved against the actual backbone depth.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `none`; values: `last | last4 | distributed4`.
- **Constraints / effects:** Mutually exclusive with `--feature-layers`. Omitted train defaults to `last`; prediction inherits the fitted selector identity; explicit conflicting presets fail even when paths resolve identically.


### `--feature-norm`

- **Purpose:** Feature normalization applied to block descriptors.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `backbone`; values: `backbone | none`.
- **Constraints / effects:** `backbone` applies checkpoint final normalization to block descriptors; `none` disables it. Prediction inherits the fitted head setting when omitted; explicit values must match the fitted head contract.


### `--feature-aggregation`

- **Purpose:** Fixed spatial fusion aggregation when compatible with the selected fusion mode.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `none`; values: `per-layer | mean | concat | weighted-sum`.
- **Constraints / effects:** `weighted-sum` requires multi-source single-stage fusion; single-source single-stage and same-grid/multi-scale use `per-layer`; compatibility follows the selected fusion mode. Prediction inherits the fitted recipe when omitted; explicit conflicts fail.


### `--feature-fusion`

- **Purpose:** Spatial fusion route producing the fused levels consumed by the detector.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `single-stage` for train, default `none` for predict; values: `single-stage | same-grid | multi-scale`.
- **Constraints / effects:** `single-stage` aggregates layers once; `same-grid` fuses progressively at the original patch grid; `multi-scale` fuses progressively on bounded scales. Prediction inherits the fitted recipe when omitted; explicit conflicts fail.


### `--extract-size`

- **Purpose:** Network input side length for online checkpoint encoding.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `auto`; values: `auto` or a positive patch-compatible integer.
- **Constraints / effects:** `auto` uses the checkpoint training size; fixed spatial caches must match their stored size. This is separate from source-space tile size, which detection does not expose. This option is train-only: `predict` always uses the fitted head base size and exposes no override; extra predict views use `--tta-scales`.

### Model

### `--detection-level-policy`

- **Purpose:** Selects which fused spatial levels the detector reads.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `selected`; values: `all | selected | budget`.
- **Constraints / effects:** `all` reads every fused level; `selected` uses the ordered `--detection-levels` indices; `budget` adaptively pools levels within `--detection-token-budget` positions. Prediction inherits the fitted plan.


### `--detection-levels`

- **Purpose:** Ordered stage indices selected by the `selected` detection-level policy.
- **Applies to:** `train`
- **Type / default / values:** `int` repeatable; default `none`.
- **Constraints / effects:** Indices are zero-based fused stage positions; explicit values are active only with `--detection-level-policy selected` and are rejected with other policies.


### `--detection-token-budget`

- **Purpose:** Total spatial-position budget across selected levels under the `budget` policy.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `4096`.
- **Constraints / effects:** Must be positive; explicit values are active only with `--detection-level-policy budget` and are rejected with other policies. The budget limits decoder tokens, not the proposal-only inventory.


### `--one-to-one-queries`

- **Purpose:** One-to-one query capacity of the fitted detector head and prediction decoder.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `300`.
- **Constraints / effects:** Must be positive. Inference decodes only one-to-one queries. Feasibility requires enough eligible proposals for the one-to-one target count; infeasible fits fail before output cleanup. Stored in recipe/head identity; rejected on `predict`/`evaluate`. The prior `--num-queries` spelling is removed.


### `--one-to-many-queries`

- **Purpose:** Training-only one-to-many query capacity for the optional hybrid branch.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `0` (branch disabled).
- **Constraints / effects:** Must be a non-negative integer. `0` disables one-to-many query slots, matching, repetition expansion and loss (the fixed history column records a zero contribution); positive values enable the Plain-DETR hybrid branch with six target repetitions and require enough eligible proposals and targets, otherwise the fit fails before output cleanup. Stored in recipe/head identity and rejected on prediction/evaluation.


### `--num-denoising`

- **Purpose:** Contrastive denoising (CDN) query budget for training.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `100`.
- **Constraints / effects:** Must be a non-negative integer. `0` disables CDN construction, outputs and loss (fixed history column records zero); positive values use LightlyTrain's batch-grouped `2*T_max*max(1,floor(num_denoising/T_max))` slot count with label noise 0.5 and box noise 1.0. Stored in recipe/head identity.


### `--rpe-hidden-dim`

- **Purpose:** Hidden width of each decoder layer's x/y linear-RPE MLPs.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `224`.
- **Constraints / effects:** Must be a positive integer; changes head parameter shapes and recipe/snapshot identity. RPE evaluation uses exact per-level x/y axis decomposition with a general fallback; the fitted value is inherited by prediction and rejected as a prediction/evaluation override.


### `--learn-query-content`

- **Purpose:** Selects how query content is initialized in the fitted detector architecture.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `true`; values: `true | false`.
- **Constraints / effects:** `true` uses learned query banks; `false` uses detached selected proposal-memory activations and omits unused learned banks. This is a structural fitted identity: prediction and resume cannot toggle it; the option is train-only.

### Optimization

### `--learning-rate`

- **Purpose:** AdamW learning rate for the detection head and active fusion parameters.
- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.0001`.
- **Constraints / effects:** Must be finite and positive. Tuned backbone blocks use `--backbone-learning-rate`; the resolved schedule uses the shared update ledger and is saved for resume.


### `--weight-decay`

- **Purpose:** AdamW weight decay for the detection head, active fusion and tuned backbone blocks.
- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.0001`.
- **Constraints / effects:** Must be finite and nonnegative; it applies to all optimizer groups without adding hidden bias or normalization no-decay groups.


### `--max-epochs`

- **Purpose:** Total number of training epochs, including already completed epochs on resume.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `50`.
- **Constraints / effects:** Must be positive. On resume this is the total horizon, not additional epochs; changing it is a fit-binding mismatch and is rejected before output mutation.


### `--lr-schedule`

- **Purpose:** Shared learning-rate schedule for all optimizer groups.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `constant`; values: `constant | warmup-cosine`.
- **Constraints / effects:** `constant` holds the initial rate; `warmup-cosine` applies linear warmup from 0.1x then cosine decay on the shared update horizon. `cosine` is accepted as an alias for `warmup-cosine`. A resumed run keeps its saved schedule mode.


### `--warmup-epochs`

- **Purpose:** Warmup length in epochs; finite, non-negative and fractional. Active only with --lr-schedule warmup-cosine (or cosine). Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.
- **Applies to:** `train`
- **Type / default / values:** `float`; parser default `0.0`; effective default `3` with warmup-cosine (or `cosine`) and `0` with constant.
- **Constraints / effects:** Must be finite and nonnegative; active only with `--lr-schedule warmup-cosine` (or its `cosine` alias). Explicit positive warmup with `constant` is rejected; the update horizon caps warmup updates. A resume keeps the saved schedule and warmup and rejects explicit conflicts.


### `--trainable-blocks`

- **Purpose:** Number of trailing complete source transformer blocks tuned online with the detector.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `0`.
- **Constraints / effects:** `0` freezes the encoder; positive values require an online checkpoint and tune the last N blocks ending at the last block actually consumed by the fusion prefix. Fixed spatial inputs reject positive values.


### `--backbone-learning-rate`

- **Purpose:** AdamW learning rate for the tuned backbone suffix when `--trainable-blocks` is positive.
- **Applies to:** `train`
- **Type / default / values:** `float`; default `none`.
- **Constraints / effects:** Must be finite and positive when supplied; omitted defaults to one tenth of `--learning-rate`. Explicit use requires positive `--trainable-blocks`; the resolved value is saved in the run binding.


### `--long-tail`

- **Purpose:** Long-tail loss weighting mode for training.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`; values: `none | cb-drw`.
- **Constraints / effects:** `none` uses unweighted VFL; `cb-drw` applies class-balanced deferred reweighting to matched positive VFL terms only. Negative, box and GIoU terms remain unchanged.


### `--drw-start-fraction`

- **Purpose:** Fraction of planned optimizer updates before the CB-DRW ramp starts.
- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.2`.
- **Constraints / effects:** Must lie in [0,1]; explicit values require `--long-tail cb-drw`; start plus ramp fractions must sum to at most 1.


### `--drw-ramp-fraction`

- **Purpose:** Fraction of planned optimizer updates over which CB-DRW weights ramp in.
- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.1`.
- **Constraints / effects:** Must lie in [0,1]; explicit values require `--long-tail cb-drw`; `0` applies full weights at the start. Start plus ramp fractions must sum to at most 1.

### Augmentation

### `--augmentation`

- **Purpose:** Training image augmentation applied to online detection views.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`; values: `none | conservative`.
- **Constraints / effects:** `none` leaves views unchanged; `conservative` applies detection-order flips and photometric jitter using stable per-row seeds. It requires an online checkpoint; fixed spatial inputs reject it.

### Validation and checkpoints

### `--select-by`

- **Purpose:** Validation metric used to select the best EMA checkpoint epoch.
- **Applies to:** `train`
- **Type / default / values:** `str`; default `ap`; values: `ap | ap50`.
- **Constraints / effects:** `ap` selects official category-aware COCO bbox AP@[0.50:0.95]; `ap50` selects AP50. Validation uses fixed EMA one-to-one decoding with score floor 0, cap 100 and no NMS; exact ties retain the earlier epoch.


### `--early-stopping-patience`

- **Purpose:** Consecutive non-improving validation epochs allowed before training stops.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `none`.
- **Constraints / effects:** Must be a positive integer when supplied; omit to disable early stopping. Patience state is restored from a resumable snapshot.


### `--save-every-epochs`

- **Purpose:** Interval for writing owned periodic snapshot copies alongside the other training artifacts in `--out-dir`.
- **Applies to:** `train`
- **Type / default / values:** `int`; default `10`.
- **Constraints / effects:** Must be positive. The paired `head_latest.pth`/`head.pth` pair still updates every completed epoch; `head_epoch_{epoch:04d}.pth` is written in `--out-dir` only when the completed epoch is divisible by this interval.

### Inference

### `--max-detections`

- **Purpose:** Per-image detection output cap, used as the prediction persistence cap and the diagnostic evaluation cap.
- **Applies to:** `downstream detect predict`
- **Type / default / values:** `int`; default `100`.
- **Constraints / effects:** Must be positive. In `predict` it caps boxes before the category filter without replenishment; in `evaluate` it is diagnostic only and never changes official COCO AP; official `--max-dets` may not exceed it.


### `--tta-scales`

- **Purpose:** Repeatable extra native-patch side lengths for serial multi-scale test-time augmentation.
- **Applies to:** `predict`
- **Type / default / values:** `int` repeatable; default `none`.
- **Constraints / effects:** Finite exact integers in `1..2^31-1` with checked products; duplicates and the fitted base size are rejected before output mutation. Requires an online `--checkpoint`; fixed spatial inputs reject TTA. Each scale keeps the per-view 4096 token budget; there is no aggregate scale-count or work cap.


### `--min-score`

- **Purpose:** Inclusive persistence score floor applied to prediction boxes after source clipping.
- **Applies to:** `predict`
- **Type / default / values:** `float`; default `0.001`.
- **Constraints / effects:** Must lie in [0,1]; boxes with score equal to the floor are retained, and the floor is applied after top-k/source clipping and before post-cap category filtering. It does not alter official evaluation AP.


### `--nms-iou`

- **Purpose:** Class-aware hard NMS IoU threshold used only for multi-scale TTA prediction.
- **Applies to:** `predict`
- **Type / default / values:** `float`; default `0.5`.
- **Constraints / effects:** Must lie in [0,1]; explicit use is rejected when no `--tta-scales` are requested. Single-view prediction applies no NMS.

### Evaluation and reporting

### `--max-detections`

- **Purpose:** Per-image detection output cap, used as the prediction persistence cap and the diagnostic evaluation cap.
- **Applies to:** `downstream detect evaluate`
- **Type / default / values:** `int`; default `100`.
- **Constraints / effects:** Must be positive. In `predict` it caps boxes before the category filter without replenishment; in `evaluate` it is diagnostic only and never changes official COCO AP; official `--max-dets` may not exceed it.


### `--score-threshold`

- **Purpose:** Diagnostic operating-point score threshold for evaluation reports.
- **Applies to:** `evaluate`
- **Type / default / values:** `float`; default `0.5`.
- **Constraints / effects:** Must lie in [0,1]; affects diagnostic counts/confusion/curves only and never changes official COCO AP or selects a deployment threshold.


### `--iou-threshold`

- **Purpose:** Diagnostic operating-point IoU threshold for evaluation reports.
- **Applies to:** `evaluate`
- **Type / default / values:** `float`; default `0.5`.
- **Constraints / effects:** Must lie in [0,1]; affects diagnostic matching only; official COCO AP always evaluates IoU 0.50:0.95.


### `--max-dets`

- **Purpose:** Official COCO maxDets limits reported by evaluation.
- **Applies to:** `evaluate`
- **Type / default / values:** `int` repeatable; default `none`; effective default `1,10,100`.
- **Constraints / effects:** Requires exactly three strictly ascending positive integers; the final value must not exceed `--max-detections`. Standard `1,10,100` keeps keys `AR_1,AR_10,AR_100`; nonstandard limits compute AP/AP50/AP75 and area metrics at the final effective limit and name AR keys by actual limit (`AR_<limit>`, e.g. `AR_1,AR_10,AR_50`), with `official_nonstandard_max_dets=true`. Nonstandard results are not standard-COCO comparable.

### Runtime and reproducibility

### `--device`

- **Purpose:** Device request for online spatial encoding, fitting and prediction.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `str`; default `auto`; values: `auto | cpu | cuda | mps`.
- **Constraints / effects:** `auto` resolves to CUDA, then MPS, then CPU; an explicit `cuda` or `mps` fails before source setup if unavailable. Training and prediction use the resolved device in scratch FP32; accuracy and exact replay are not promised across devices. Offline `evaluate` exposes no device option.


### `--batch-size`

- **Purpose:** Batch size for online spatial encoding/training and batched prediction inference.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `int`; default `4`.
- **Constraints / effects:** Must be positive. `train` uses it for head updates and online feature preparation; combined one-to-many and CDN queries (when enabled) make memory scale with batch size, so lower it if the device runs out of memory. `predict` executes true image batches for source encoding/fusion, model forward and decode with bounded one-batch prefetch across preprocessing; lower it if device memory is insufficient. Request order, per-row failure isolation, resume, logs and artifacts remain unchanged.


### `--num-workers`

- **Purpose:** DataLoader workers for online image loading and preparation.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `int`; default `4`.
- **Constraints / effects:** Must be nonnegative; `0` loads on the caller. `predict` uses workers for image preparation overlapped with the current batch under a bounded prefetch depth; cached spatial inputs need no image-preparation workers.


### `--cpus`

- **Purpose:** CPU thread budget for PyTorch/numerical operations in the command.
- **Applies to:** `train`, `predict`, `evaluate`
- **Type / default / values:** `int`; default `8`.
- **Constraints / effects:** Must be positive; controls numerical library thread pools separately from image-loading `--num-workers` and is not a whole-process CPU-core limit.


### `--seed`

- **Purpose:** Random seed for initialization, ordering, denoising and augmentation, or prediction provenance.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `int`; default `42`.
- **Constraints / effects:** Must be nonnegative. Training seeds initialization, data order, CDN noise, conservative augmentation and records resolved-device RNG replay state; prediction records it for reproducible provenance.

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `predict`, `train`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Directory that owns the command's published artifacts.
- **Applies to:** `train`, `predict`, `evaluate`
- **Type / default / values:** `Path`; required.
- **Constraints / effects:** Must not overlap protected input files or directories. `train` writes head/periodic snapshots/logs/curves; `predict` writes the prediction product; `evaluate` writes reports and must be separate from the prediction product.


### `--overwrite`

- **Purpose:** Replaces an existing non-empty output directory after all preflight validation succeeds.
- **Applies to:** `train`, `predict`, `evaluate`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight failures preserve existing output and create no log. `train`/`predict` reject `--overwrite` with `--resume`; execution failures leave partial output, and no rollback or atomicity is implied.


### `--resume`

- **Purpose:** Training snapshot path continuing a matching fit, or boolean continuation of the same prediction request.
- **Applies to:** `train`, `predict`
- **Type / default / values:** `Path` in `train` (default `none`); `bool` in `predict` (default `false`).
- **Constraints / effects:** In `train`, only the same run's current paired snapshot in its output directory can resume in place, and matching source/data/settings including the resolved device are required; incompatible with `--overwrite`. In `predict`, healthy numeric units are reused and only damaged rows rebuild; single writer only and incompatible with `--overwrite`.


### `--save-overlay`

- **Purpose:** Optional box overlay image export drawn on original RGB pixels.
- **Applies to:** `predict`
- **Type / default / values:** `str`; default `none`; values: `none | color | color-fill | monochrome`.
- **Constraints / effects:** `none` writes no overlay; `color` draws class-colored box contours, `color-fill` adds translucent class-colored fills, and `monochrome` draws black/white double outlines with labels. Files use source-relative names under `overlay/` (for example `nested/image.png` for `nested/image.jpg`) rather than hashed names. Requires original RGB, including when features come from a spatial cache. Export failure marks the invocation partial and removes that row's committed numeric unit so resume retries it.


### `--save-object-crops`

- **Purpose:** Optional box crop export from original RGB pixels.
- **Applies to:** `predict`
- **Type / default / values:** `str`; default `none`; values: `none | separate | sheet`.
- **Constraints / effects:** `separate` writes one clipped RGB crop per detection to `crops/{image_index:04d}-{stem}/{detection_id:04d}-{category}.png`; `sheet` writes one union-box crop per image with detections to `crops/{stem}.png`. Names derive from the source-relative image path and require original RGB. Zero detections produce no crops. Colliding case-insensitive stems or unsafe paths are rejected before output mutation.


### `--save-masked-image`

- **Purpose:** Optional box-masked RGB image export (box regions, not pixel masks).
- **Applies to:** `predict`
- **Type / default / values:** `str`; default `none`; values: `none | black | binary | color`.
- **Constraints / effects:** `black` blanks box interiors on the original RGB image; `binary` draws white boxes on a black background; `color` draws class-colored boxes on a black background. Files use source-relative names under `masked/` and require original RGB for dimensions (and pixels for `black`).


### `--output-bbox-format`

- **Purpose:** Display box format for `detections.csv` in prediction products.
- **Applies to:** `predict`
- **Type / default / values:** `str`; default `xywh`; values: `xywh | xyxy`.
- **Constraints / effects:** Affects only the display columns of `detections.csv`; stored numeric units, `coco_results.json` and `coco_instances.json` always keep canonical `xywh`.


## Inputs

- Training requires explicit train and validation selection CSVs and one matching COCO instance source; every selected image must match a COCO image record and declare complete selected-category annotations, with `confirmed_empty=true` required for rows without selected-category truth. Online training uses exactly one checkpoint source plus the original image root; a compatible fixed spatial product excludes augmentation and encoder tuning.
- Prediction loads images from `--input-images-dir` in the explicit selection order or a sorted relative-path scan, and uses either an online checkpoint plus image root or a compatible fixed spatial product; fixed caches support single-view inference only and reject multi-scale TTA.
- Offline evaluation reads only the saved prediction product, exact truth CSV and COCO annotations; it never opens an encoder, checkpoint, spatial source, device runtime or original RGB.

## Outputs

- Train writes selected-best EMA `head.pth`, latest paired `head_latest.pth`, paired `training_pair.json`, periodic `head_epoch_{epoch:04d}.pth` copies in `--out-dir` on the configured interval, `logs/epoch_metrics.detect.csv`, `logs/training_curves_detect.pdf` and `logs/downstream-detect-train.log`. No `history.json` is written: the completed training pair and epoch CSV are the persisted epoch history. The completed training pair is the authoritative epoch generation: after each epoch it is published first, then the derived CSV is refreshed and atomically replaced. The CSV keeps its existing loss/update/AP/LR/best/elapsed columns and appends `total_epochs`, `selected_epoch`, `monitor`, `monitor_value` and `best_value`; unavailable new cells stay blank, never zero or a repeated previous value. The curve PDF is generated once after a completed fit (including early stop or a resume completing without new epochs), not per epoch, plots objective/validation/group-LR panels and includes a dashed selected-epoch marker with monitor and value. A crash or CSV/plot failure may leave derived diagnostics stale/mixed while the pair remains recoverable; explicit resume/recovery rebuilds or truncates the CSV from the pair history without recomputing metrics, and a completed resume retry regenerates the curve once. Logs render shared started, epoch_complete, selected_best after each successful selected-head publication, and finished records; the per-epoch history table is not printed to the terminal.
- Predict writes `prediction_manifest.json`, `images.csv`, `detections.csv`, `coco_results.json` (flat standard COCO results array), `coco_instances.json` (full COCO-style predictions with `info`, `images`, `categories`, `annotations` for viewing tools), per-image numeric JSON units under `predictions/` (the checksummed recovery/validation evidence), and optional `overlay/`, `crops/` and `masked/` PNG exports; healthy numeric units are reused on resume. Predict logs list top-level files and output directories instead of each per-image numeric unit.
- Evaluate writes canonical metric CSVs, vector PDF figures, `evaluation.json` and `logs/downstream-detect-evaluate.log`; plotting failure removes owned report files, retains numeric evidence and records incomplete status.

## Notes

- Official category-aware COCO AP uses declared bbox area and default `maxDets=[1,10,100]`; nonstandard maxDets use the final effective limit with `AR_<limit>` keys and are marked `official_nonstandard_max_dets=true`; diagnostic score/IoU settings and threshold curves never change official AP or select deployment thresholds. `predict --min-score` is a persistence floor applied before boxes are saved; `evaluate --score-threshold` only filters diagnostic confusion/error tables and cannot recover boxes removed by the predict floor.
- Diagnostic precision/recall are unavailable when their own denominator is zero. F1 is unavailable (`None`) if precision or recall is unavailable, `0` when both are available and sum to zero, and otherwise `2PR/(P+R)` (so perfect available predictions give F1 `1`).
- Single-view prediction keeps all fitted classes through geometry eligibility and global top-k, then source mapping/clipping, inclusive score floor and post-cap category filtering without replenishment. TTA applies per-scale geometry/score floor, class-aware NMS, final cap and then category filtering.
- Default detection recipe uses one-to-one capacity 300, one-to-many capacity 0 (disabled), CDN budget 100, RPE hidden width 224 and learned query content; all four structural sizes are train-only options recorded in fitted identity. Cross-attention uses SDPA with the pinned linear RPE; exact x/y axis decomposition preserves the general per-key results. For frozen online unaugmented training, encoded raw feature grids are cached per fit in CPU memory and reused across epochs; no persistent cache is created.
- Training and online prediction run on the resolved CPU, CUDA or MPS device in scratch FP32; `auto` prefers CUDA, then MPS, then CPU, and explicit unavailable accelerators fail rather than silently switching. CPU exact replay is separate from accelerator runs, and resume across device kinds is rejected. If training is killed or runs out of memory, lower `--batch-size`; combined one-to-many/CDN attention memory scales with batch size when those branches are enabled. Default architecture: learned query content (`--learn-query-content true`) or detached candidate content (`--learn-query-content false`).
- Terminal progress bars are terminal-only and never persisted; progress refresh frames and close/clear writes never add blank lines or progress artifacts to the log. Logs record settings, the resolved device, stage and epoch summaries, selected best changes, failure warnings and saved products.
