# otuformer downstream classify

[English](downstream-classify.md) | [中文](downstream-classify.cn.md)

## Purpose

Identify an image among known classes, compare it with reference specimens, or
withhold an automatic answer when the evidence is weak. Six independent
operations run on frozen features: `train`, `predict`, `retrieve`, `knn`,
`calibrate`, `evaluate`. A classification result, a reference ranking and an
abstention answer different questions, and none of them establishes a novel
species or a new OTU.

Features come from exactly one source per run: an OTU-Former SSL or fine-tune
checkpoint plus images (the final normalized CLS token, with the backbone
frozen), or a precomputed embedding table plus a declared `--feature-id`. The
two modes never mix inside one command.

`downstream` and `downstream classify` are navigation only. Run one leaf:

```bash
otuformer downstream classify train --help
```

Each leaf writes its own `--out-dir`, refuses to clear a directory that holds one
of its own inputs, and logs to `logs/downstream-classify-<operation>.log`.

## Examples

```bash
# One affine head over frozen CLS features, selected by validation accuracy
otuformer downstream classify train \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --train-data train.csv --val-data val.csv \
    --out-dir runs/downstream/train

# Train and resume on the same declared embedding space
otuformer downstream classify train \
    --embeddings train.features.csv --embeddings val.features.csv --feature-id f1 \
    --train-data train.csv --val-data val.csv --max-epochs 50 \
    --out-dir runs/downstream/embedding-train
otuformer downstream classify train \
    --embeddings train.features.csv --embeddings val.features.csv --feature-id f1 \
    --train-data train.csv --val-data val.csv --max-epochs 60 \
    --resume runs/downstream/embedding-train/head_latest.pth \
    --out-dir runs/downstream/embedding-train

# Predict and evaluate against a separate held-out truth selector
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth \
    --embeddings query.features.csv --feature-id f1 \
    --input-data query.csv --out-dir runs/downstream/predict
otuformer downstream classify evaluate \
    --predictions runs/downstream/predict --truth-data test-truth.csv \
    --out-dir runs/downstream/predict-metrics

# Rank reference specimens, then score saved evidence without re-running inference
otuformer downstream classify retrieve \
    --embeddings gallery.features.csv --embeddings query.features.csv --feature-id f1 \
    --gallery-data gallery.csv --query-data query.csv \
    --full-ranking --out-dir runs/downstream/retrieve
otuformer downstream classify evaluate \
    --predictions runs/downstream/retrieve/ranking.csv \
    --query-data query.csv --gallery-data gallery.csv \
    --out-dir runs/downstream/retrieve-metrics
```

```bash
# Reject weak evidence with a manual softmax threshold
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth --embeddings query.features.csv --feature-id f1 \
    --input-data query.csv --reject-max-softmax-threshold 0.8 \
    --out-dir runs/downstream/predict-rejected

# Calibrate a joint AND pair, then apply it
otuformer downstream classify calibrate \
    --head runs/downstream/embedding-train/head.pth --embeddings val.features.csv --embeddings unknown.features.csv --embeddings gallery.features.csv --feature-id f1 \
    --known-data val.csv --unknown-data unknown.csv --gallery-data gallery.csv \
    --score-method both --max-unknown-far 0.05 \
    --out-dir runs/downstream/calibrate
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth --embeddings query.features.csv --embeddings gallery.features.csv --feature-id f1 --input-data query.csv \
    --calibration runs/downstream/calibrate/calibration.json \
    --gallery-data gallery.csv --out-dir runs/downstream/predict-calibrated
```

`calibration.unknown_species` records accepted and total rows for each unknown species at the selected operating point; `calibration.species_equal_unknown_false_acceptance` averages their rates without reselecting thresholds. All score methods warn when the requested cap is finer than the empirical resolution.

Read `calibration.json` before reuse: `protocol` identifies the calibration population, `policy` holds the thresholds or a reject-all rule, `calibration.counts` gives the numerators and denominators, and `calibration.achieved` gives known FRR (rejected / known) and unknown FAR (accepted / unknown). The joint AND policy accepts only when both thresholds pass. Known-only calibration cannot measure unknown FAR.

## Parameters

Options are grouped by what they are for. Every leaf accepts
`--out-dir` and `--overwrite`; `--group-column`, `--seed`, `--device`,
`--batch-size`, `--num-workers`, `--feature-branch` and `--eval-transform`
are shared where they apply. `--group-column NAME` names an explicit specimen
column in the participating selections; without it, specimen disjointness is
recorded as unverified rather than assumed.

### Input and identity

### `--group-column`

- **Purpose:** Name of a column present and non-empty in every participating selection CSV. It is used to check group overlap in addition to exact sample-ID overlap. If omitted, group disjointness is recorded as unverified.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `str`; default `none`.


### `--train-data`

- **Purpose:** Training selection CSV with `image` (or `id` in feature CSV mode) and non-empty `label` values. Supply at least two classes. Labels define the head's classes in first-appearance order. Training and validation must be disjoint by ID and, when supplied, by group.

- **Applies to:** `train`
- **Type / default / values:** `Path`; required.


### `--val-data`

- **Purpose:** Validation selection CSV with `image` (or `id` in feature CSV mode) and non-empty `label` values. It must contain exactly the training classes. Validation selects the best head and supplies the early-stopping metric.

- **Applies to:** `train`
- **Type / default / values:** `Path`; required.


### `--input-data`

- **Purpose:** Prediction selection CSV. It must contain an `image` or explicit `id` column; `label` is optional. IDs must exactly match the supplied feature-table IDs. Without labels, evaluate against a separate truth selection.

- **Applies to:** `predict`
- **Type / default / values:** `Path`; required.


### `--gallery-data`

- **Purpose:** Labeled gallery selection CSV (each row needs an `image` or explicit `id` and non-empty `label`), required for gallery-cosine scoring or a calibration artifact that uses it.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `Path` in `calibrate`, `evaluate`, `predict` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--gallery-data`

- **Purpose:** Gallery selection CSV with `image` or explicit `id`. Gallery and query must be disjoint by sample ID and, when supplied, by group. Labels are optional for ranking. Supply labels in both selections if you plan to score retrieval.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `Path` in `calibrate`, `evaluate`, `predict` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--query-data`

- **Purpose:** Query selection CSV with `image` or explicit `id`. Labels are optional for ranking and can name classes outside the gallery. Supply labels for retrieval evaluation.

- **Applies to:** `evaluate`, `knn`, `retrieve`
- **Type / default / values:** `Path` in `evaluate` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--gallery-data`

- **Purpose:** Labeled gallery selection CSV; each row needs an `image` or explicit `id` and a non-empty `label` for voting.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `Path` in `calibrate`, `evaluate`, `predict` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--query-data`

- **Purpose:** Query selection CSV with `image` or explicit `id`, disjoint from the gallery. Labels are optional unless evaluating kNN results.

- **Applies to:** `evaluate`, `knn`, `retrieve`
- **Type / default / values:** `Path` in `evaluate` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--known-data`

- **Purpose:** Known-calibration selection CSV; each row needs an `image` or explicit `id` and a non-empty `label` belonging to a class in the head.

- **Applies to:** `calibrate`
- **Type / default / values:** `Path`; required.


### `--unknown-data`

- **Purpose:** Optional unknown-calibration selection CSV; it must contain an `image` or explicit `id` column and a non-empty `label` for every row. Its labels must be absent from the head's known classes, and it must be class-disjoint from known calibration data.

- **Applies to:** `calibrate`
- **Type / default / values:** `Path`; default `none`.


### `--gallery-data`

- **Purpose:** Labeled gallery selection CSV required when `--score-method` includes `gallery-cosine`; each row needs an `image` or explicit `id` and non-empty `label`. Its identity is pinned into the artifact.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `Path` in `calibrate`, `evaluate`, `predict` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--predictions`

- **Purpose:** Saved `predictions.csv` or `ranking.csv`, or a run directory containing one. For kNN, pass its `predictions.csv` or its run directory. Keep `evidence.csv` alongside the predictions for compatibility with older kNN artifacts that lack candidate lists.

- **Applies to:** `evaluate`
- **Type / default / values:** `Path`; required.


### `--truth-data`

- **Purpose:** Truth selection CSV with `image` or explicit `id` and a non-empty `label` for each row. Required for classification and rejection evaluation. Truth and saved predictions must have exactly the same sample IDs.

- **Applies to:** `evaluate`
- **Type / default / values:** `Path`; default `none`.


### `--query-data`

- **Purpose:** Original query selection CSV with `image` or explicit `id` and ground-truth labels. Required together with `--gallery-data` for retrieval and kNN evaluation. Query IDs must match the saved results.

- **Applies to:** `evaluate`, `knn`, `retrieve`
- **Type / default / values:** `Path` in `evaluate` (default `none`); `Path` in `knn`, `retrieve` (required).


### `--gallery-data`

- **Purpose:** Original gallery selection CSV with `image` or explicit `id` and labels for scoring. Required together with `--query-data` for retrieval and kNN evaluation. Retrieval denominators and the kNN class vocabulary come from the full gallery.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `Path` in `calibrate`, `evaluate`, `predict` (default `none`); `Path` in `knn`, `retrieve` (required).

### Feature source

### `--checkpoint`

- **Purpose:** Path to an OTU-Former SSL or fine-tune checkpoint whose encoder can provide normalized CLS features. Requires `--input-images-dir`; mutually exclusive with `--embeddings`. Do not pass `--feature-id` in checkpoint mode.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `Path`; default `none`.


### `--embeddings`

- **Purpose:** One or more UTF-8 feature CSVs with an `id` column and finite numeric `dim_0`, `dim_1`, … columns in ascending, gap-free order. Repeat `--embeddings` if needed to cover all selected IDs. Tables must have the same width and IDs must be unique across all tables. Supply `--feature-id` and use `--embeddings` without `--checkpoint` or `--input-images-dir`.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `Path`; default `none`.


### `--feature-id`

- **Purpose:** Non-empty name of the feature space used by every table in the run. Use only with `--embeddings`. For `predict` or `calibrate`, it must match the name used to fit the head. Equal dimensions alone do not establish compatibility.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `str`; default `none`.


### `--input-images-dir`

- **Purpose:** Root image directory. Required with `--checkpoint` and unavailable with `--embeddings`. In checkpoint mode every selection CSV needs an `image` column, even when `id` is present. The image references must resolve under the root.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `Path`; default `none`.


### `--feature-branch`

- **Purpose:** Checkpoint branch to read: the EMA teacher (default) or the student.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `str`; default `teacher`. Values: teacher / student.


### `--eval-transform`

- **Purpose:** Evaluation preprocessing protocol: `center-crop` (Resize + CenterCrop) or `whole-specimen-pad` (aspect-preserving square padding). Applies only to checkpoint mode. Use the same transform when reusing a head trained with checkpoint features.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `str`; default `center-crop`. Values: center-crop / whole-specimen-pad.


### `--readout-artifact`

- **Purpose:** Path to an immutable `otuformer.global-readout` artifact for headless CLS retrieval or kNN. Requires checkpoint-plus-images input and rejects `--embeddings`; the artifact is validated against the loaded encoder/context and the fused vector, not raw CLS width, is used.

- **Applies to:** `knn`, `retrieve`
- **Type / default / values:** `Path`; default `none`.


### `--tta-scales`

- **Purpose:** Repeatable additional absolute square input side lengths for deterministic multi-scale inference. Applies only to online `--checkpoint` encoding; the base size is always encoded first, followed by these unique positive patch-compatible sizes in request order. `retrieve` and `knn` average L2-normalized global descriptors over views with `mean-l2`; `predict` and `calibrate` score each view with the same head and equal-mean fuse probabilities in stable log-probability space (`mean-probability`), while any gallery-cosine descriptor uses `mean-l2`. Pure `--embeddings` prediction, calibration, or ranking does not acquire an effective TTA knob and rejects the option before output mutation. Multi-view results record the applicable `inference_recipe`; mixing recipes, reusing a legacy single-view calibration for multi-view requests, or recovering rows encoded under another recipe rejects before output mutation.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`
- **Type / default / values:** `int` (repeatable); default none (single-view). Values: additional positive patch-compatible square side lengths.


### `--feature-layer-preset`

- **Purpose:** Global CLS source preset for `train`: `last`, `last4`, or `distributed4`. Default is none (omitted); omitted resolves to the default final-CLS path (last + per-layer, no patch). Explicitly passing last selects the same default path. Multi-source presets select global CLS readout mode, require checkpoint-plus-images input, and reject feature-table CSV mode.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: last / last4 / distributed4.


### `--feature-aggregation`

- **Purpose:** How the selected CLS sources combine: `per-layer` (the `last` preset only), `mean`, `concat`, or `weighted-sum`. Multi-source presets require an explicit aggregation; `weighted-sum` stores fitted `layer_weight_logits` owned by the classify fit and rejects feature tables.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: per-layer / mean / concat / weighted-sum.


### `--feature-patch-pool`

- **Purpose:** Append the coverage-weighted final-block patch mean to the CLS vector and select global CLS readout mode. Patch pooling excludes prefix/register tokens, uses exact per-view support, requires checkpoint-plus-images input, and keeps L2 disabled. The first supported candidate is the named CLS preset plus final-block patch pooling; arbitrary layer lists and multi-layer patch fusion are not part of this surface.

- **Applies to:** `train`
- **Type / default / values:** `bool`; default `false`.


### `--head`

- **Purpose:** Linear-head checkpoint from `train`.

- **Applies to:** `calibrate`, `predict`
- **Type / default / values:** `Path`; required.


### `--head`

- **Purpose:** Linear-head checkpoint; a softmax score comes from this head, so a later head change invalidates a softmax threshold.

- **Applies to:** `calibrate`, `predict`
- **Type / default / values:** `Path`; required.

### Optimization

### `--max-epochs`

- **Purpose:** Positive cumulative target for head-training epochs, counting any epochs already completed on resume. The CPU head uses PyTorch `Linear` with bias, cross-entropy and AdamW without extra feature normalization.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `50`.


### `--drw-start-fraction`

- **Purpose:** Start of the CB-DRW ramp as a fraction of planned optimizer updates. Both fractions must be in `[0,1]` and sum to at most 1. Explicit overrides on a fresh run require `--long-tail cb-drw`.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.2`.


### `--drw-ramp-fraction`

- **Purpose:** Length of the CB-DRW ramp as a fraction of planned optimizer updates. Zero applies full weights at the start. Extending a run preserves the original CB-DRW schedule.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.1`.


### `--learning-rate`

- **Purpose:** AdamW learning rate for the linear head. Must be finite and positive.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.001`.


### `--lr-schedule`

- **Purpose:** Learning-rate schedule: constant (default) or warmup-cosine. warmup-cosine warms up linearly from 0.1x then decays on the discrete cosine kernel to 0.01x; the same trajectory applies to both groups. CB-DRW keeps its own horizon. A resumed run keeps its saved mode.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `constant`. Values: constant / warmup-cosine.

- **Constraints / effects:** An explicit switch fails. Extending `--max-epochs` appends an LR segment but leaves the recorded CB-DRW horizon unchanged.


### `--warmup-epochs`

- **Purpose:** Warmup length in epochs for --lr-schedule warmup-cosine; finite, non-negative and fractional. Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.

- **Applies to:** `train`
- **Type / default / values:** `float`; parser default `0.0`; effective default `3` with warmup-cosine and `0` with constant.
- **Constraints / effects:** A resumed run keeps its saved schedule and warmup, rejects an explicit conflict, and never substitutes the new-run default for a saved zero.


### `--trainable-blocks`

- **Purpose:** Train the last N transformer blocks online with the head; 0 (default) keeps the frozen CPU float64 feature path. N > 0 requires --checkpoint with --input-images-dir.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `0`.

- **Constraints / effects:** N > 0 freezes every encoder parameter and then enables only the last N blocks; the whole encoder stays in eval mode, and patch embedding, position/CLS/register parameters, the final norm and any projector stay frozen. Training is float32 on the encoder device over the raw final-normalized CLS readout, with validation re-encoded every epoch. A fixed feature CSV cannot train the backbone, and N is validated during semantic preflight before any cleanup.


### `--backbone-learning-rate`

- **Purpose:** AdamW learning rate for the selected blocks; default 0.1x --learning-rate. Rejected with --trainable-blocks 0.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `none` (0.1x `--learning-rate` when `N > 0`).

- **Constraints / effects:** `--learning-rate` remains the classifier-head rate. A current snapshot continuation inherits the saved trainable scope and rejects changing it. A new run with `N > 0` publishes `encoder.pth` and a head bound to those exact bytes from the same selected epoch; `N = 0` publishes no local encoder and, over a published encoder, binds the head to that unchanged input.


### `--weight-decay`### `--weight-decay`

- **Purpose:** AdamW weight decay for the linear head. Must be finite and non-negative.

- **Applies to:** `train`
- **Type / default / values:** `float`; default `0.0001`.


### `--long-tail`

- **Purpose:** Loss option: ordinary cross-entropy (`none`) or opt-in class-balanced deferred reweighting (`cb-drw`). `cb-drw` reuses the existing effective-number weights, cap and ramp, and records whether the selected checkpoint actually received non-uniform weights (a positive λ with equal class weights is not reweighting), whether any update in the run did, and whether the training counts gave every class the same weight.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`. Values: none / cb-drw.

### Augmentation

### `--augmentation`

- **Purpose:** Checkpoint-image training only: `conservative` or `global-barcode` re-encodes training images with fresh seeded views every epoch (extra backbone work). `none` reuses one deterministic training encode. Validation and inference always use deterministic preprocessing; embedding mode only supports `none`.

- **Applies to:** `train`
- **Type / default / values:** `str`; default `none`.

### Validation and checkpoints

### `--select-by`

- **Purpose:** Best-head and early-stopping metric: `accuracy` (Top-1) or `balanced-accuracy` (mean class recall). Both are recorded; exact ties keep the earlier epoch.
- **Aliases:** `--monitor`

- **Applies to:** `train`
- **Type / default / values:** `str`; default `accuracy`.


### `--early-stopping-patience`

- **Purpose:** Positive number of epochs without improvement before stopping. Omit on a fresh run to disable. After a patience stop, resume requires an explicitly different patience. The new window preserves the best head and training history.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `none`.


### `--save-every-epochs`

- **Purpose:** Save a training snapshot every N epochs. N must be positive. The final epoch is also saved, including on early stop.

- **Applies to:** `train`
- **Type / default / values:** `int`; default `10`.

### Ranking

### `--top-k`

- **Purpose:** Positive ranking depth, capped to the gallery size. Requested and effective values are recorded.

- **Applies to:** `retrieve`
- **Type / default / values:** `int`; default `10`.


### `--full-ranking`

- **Purpose:** Save the complete ranking instead of a bounded depth. Mutually exclusive with an explicit `--top-k`.

- **Applies to:** `retrieve`
- **Type / default / values:** `bool`; default `false`.


### `--k`

- **Purpose:** Positive neighbor count, capped to the gallery size. Classes rank by vote count, then by the similarity of the closest voting neighbor, then by stable class order. Only classes receiving votes are returned.

- **Applies to:** `knn`
- **Type / default / values:** `int`; required.

### Rejection

### `--reject-max-softmax-threshold`

- **Purpose:** Finite manual max-softmax threshold in `[0,1]`. A score equal to the threshold passes. Incompatible with `--calibration`.

- **Applies to:** `predict`
- **Type / default / values:** `float`; default `none`.


### `--reject-gallery-cosine-threshold`

- **Purpose:** Finite manual gallery-cosine threshold in `[-1,1]`. Requires a labeled `--gallery-data` and is incompatible with `--calibration`. When both manual thresholds are supplied, both scores must pass.

- **Applies to:** `predict`
- **Type / default / values:** `float`; default `none`.


### `--calibration`

- **Purpose:** Path to `calibration.json` from `calibrate`. It cannot be combined with manual thresholds and must match the feature space; a softmax artifact must also match the head, while cosine scoring must match the gallery.

- **Applies to:** `predict`
- **Type / default / values:** `Path`; default `none`.

### Calibration

### `--score-method`

- **Purpose:** Score to calibrate. `both` jointly searches a threshold pair and accepts only when both scores pass. `gallery-cosine` and `both` require `--gallery-data`. With any method, supply exactly one of `--max-known-frr` and `--max-unknown-far`.

- **Applies to:** `calibrate`
- **Type / default / values:** `str`; required. Values: max-softmax / gallery-cosine / both.


### `--max-known-frr`

- **Purpose:** Finite known-only cap on empirical known false rejection in `[0,1]`. Exactly one calibration cap is required; with this option, `--unknown-data` must be absent.

- **Applies to:** `calibrate`
- **Type / default / values:** `float`; default `none`.


### `--max-unknown-far`

- **Purpose:** Finite known+unknown cap on empirical unknown false acceptance in `[0,1]`. Exactly one calibration cap is required; this option requires `--unknown-data`.

- **Applies to:** `calibrate`
- **Type / default / values:** `float`; default `none`.

### Runtime and reproducibility

### `--batch-size`

- **Purpose:** Positive integer. Batch size for checkpoint-mode encoding and `train` head updates; in feature-table mode it applies only to `train`.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `int`; default `32`.


### `--num-workers`

- **Purpose:** Non-negative integer number of DataLoader workers used for checkpoint-image loading. Inapplicable to feature-table CSV mode.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `int`; default `4`.


### `--device`

- **Purpose:** Checkpoint image-encoding device: `auto`, `cpu`, `cuda`, or `mps`. `auto` tries CUDA, then MPS, then CPU. Unavailable requested accelerators fall back to CPU and are logged. Head optimization runs on CPU.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `str`; default `auto`.


### `--seed`

- **Purpose:** Random seed, recorded with the run. For `train`, use a non-negative integer.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `int`; default `42`.

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Output directory for this operation. A non-empty directory requires `--overwrite` or verified in-place `train --resume`. Overwrite never clears a directory containing this run’s inputs.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `Path`; required.


### `--overwrite`

- **Purpose:** Replace an existing output directory only after safety and semantic preflight. Once execution starts, artifacts and logs go directly to the final directory. A later failure leaves partial output and no success provenance; it does not restore the old run. Archive old results first if needed.

- **Applies to:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


### `--resume`

- **Purpose:** Resume from a training snapshot, not the inference head. Use only `head_latest.pth` in the same directory, or branch a saved epoch into a new directory. Re-supply matching feature and split inputs. Head-fit settings are inherited. Except for a larger `--max-epochs`, a changed `--save-every-epochs`, or a different patience after patience-stop, fit settings are immutable: do not change the monitor, learning rate, weight decay, seed, batch size, device, long-tail mode, augmentation profile, or CB-DRW fractions. The inherited epoch target can be resumed without `--max-epochs` only while it is still ahead of the saved epoch; after the target is reached, specify a larger target.

- **Applies to:** `knn`, `predict`, `retrieve`, `train`
- **Type / default / values:** `Path` in `train` (default `none`); `bool` in `knn`, `predict`, `retrieve` (default `false`).
- **Constraints / effects:** Recovery is rejected when the snapshot identity, the required inputs or the immutable fit settings do not match; a larger epoch target, a changed save interval, or branching into a new output directory remain allowed.


### `--include-input-column`

- **Purpose:** Repeatable names of columns to copy from the `predict` input or `knn` query selection CSV. Values are joined by exact sample ID and stored with the `input_` prefix. `label` is copied automatically when present; it is not evaluation truth. Each named column must exist, and duplicate or reserved output names are rejected.

- **Applies to:** `knn`, `predict`
- **Type / default / values:** `str`; default `none`.


### `--save-probabilities`

- **Purpose:** `predict` only. Save fused pre-rejection probabilities in `probabilities.csv` and their natural logarithms in `log_probabilities.csv`, including rejected samples. `summary.json` records `probability_columns` and `log_probability_columns` mappings for modeled labels; columns appear in head order. No raw-logit file or `logit_columns` mapping is written. Export size scales with samples × classes.

- **Applies to:** `predict`
- **Type / default / values:** `bool`; default `false`.


## Inputs

Selection CSVs describe which samples to use. Write them in UTF-8 with a header and at least one data row. If the file has an `id` column, every row needs a unique, non-empty `id`. Otherwise, the `image` value is the ID. Supply non-empty `label` values where the parameter requires labels. The `sample` column is metadata.

In checkpoint mode, `image` is always required and resolves against `--input-images-dir`. In feature CSV mode, no images are opened. Every selected ID must match an `id` in the supplied feature CSVs exactly. For example, `beetle.jpg` and `set-a/beetle.jpg` are different IDs.

## Outputs

| Operation | Files |
| --- | --- |
| `train` | `head.pth`, `head_latest.pth`, `head_epoch_NNNN.pth`, `training_run.json`, `validation.json`, `training.json`, `logs/epoch_metrics.classify.csv`, `logs/training_curves_classify.pdf`, `run_provenance.json` |
| `predict` | `predictions.csv`, optional `probabilities.csv` and `log_probabilities.csv`, `summary.json`, `run_provenance.json` |
| `retrieve` | `ranking.csv`, `summary.json`, `run_provenance.json` |
| `knn` | `predictions.csv`, `evidence.csv`, `summary.json`, `run_provenance.json` |
| `calibrate` | `calibration.json`, `run_provenance.json` |
| `evaluate` | `metrics.json`, `metrics.csv`, and where applicable `summary.json`, `per_class.csv`, `confusion.csv`, `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion.pdf`, `per_species.csv`; `run_provenance.json` |

`calibration.json` records known, unknown (when supplied), and gallery (for cosine) role evidence, plus the classification inference recipe it was produced with. Reuse requires the same feature identity and inference recipe, and for cosine the same gallery. A policy using softmax also requires the same head. A legacy artifact without `inference_recipe` remains single-view only and never matches a multi-view request.

`run_provenance.json` reuses the existing envelope: requested options are kept
separate from effective settings, and the `split`, `held_out_test`, `task_head`,
`calibration` and `thresholds` fields are filled when the operation defines them.

### Training diagnostics

`train` appends one row per completed epoch to
`logs/epoch_metrics.classify.csv` and flushes it immediately. The columns are
`epoch`, `mean_loss`, `accuracy`, `balanced_accuracy`,
`mean_class_recall_1_9`, `mean_class_recall_10_19`,
`mean_class_recall_20_plus`, `completed_steps`, `last_lambda`, then
`total_epochs`, `selected_epoch`, `monitor`, `monitor_value`, `best_value`,
`elapsed_seconds`, `head_lr`, `backbone_lr` and `readout_lr`; the epoch rows
are the same records as `validation.json`'s `history`, with `null` there where a
cell is blank. A band is assigned from training counts only, so a band without
validation-supported classes is blank, never a zero. `last_lambda` is the
reweighting coefficient the epoch's last update actually used and is blank for
plain CE. `completed_steps` is the cumulative successful-update count;
`monitor` and `direction=max` describe best-epoch selection, `monitor_value`
is the current validation value, `selected_epoch` and `best_value` are the
best-so-far selection, and group LRs are last-applied values blank for an
absent group or a zero-update epoch. Unavailable values stay blank, never zero
or repeated from an earlier epoch. Logs render the shared started,
epoch_complete, selected_best (after selected-head publication) and finished
records. On normal completion the same history renders
`logs/training_curves_classify.pdf`, with objective, validation metrics and
group-LR panels, marking the published selected epoch with its monitor and
value and showing any reached CB-DRW ramp markers. Logs and completed CSV rows
remain readable after interruption. Resume from the last complete snapshot (not
from the CSV); fewer epochs may have been snapshotted than logged. A CSV alone
never proves the head was finalized.

### Aggregate metrics export

`evaluate` writes `metrics.csv` beside `metrics.json`, with the fixed header
`metric,value,unavailable_reason` and one row per aggregate metric. Classification
reports start with `classes`, `samples`, `known_samples`, `out_of_vocabulary_samples`,
then overall/known Top-1 and Top-5, balanced accuracy, precision, recall, F1, MCC,
rejection rates and per-score AUROC. Additional metrics follow in metric-name order.
`metrics.json` preserves this relative order for available values; a real zero stays `0`. An
applicable aggregate that cannot be computed (for example complete `mAP` from a
truncated ranking) has a blank `value` and the evaluator's reason; per-class,
per-species and free-form diagnostics are not emitted as rows.

## Notes

### Metrics and interpretation

`evaluate` never runs inference and never reselects a model, method or threshold.

### Classification

Top-1, Top-5 (an exact hit among the first up to five
candidates; `predict` saves the head's ordered Top-5 and kNN saves its ranked
candidate labels), balanced accuracy (mean per-class recall), macro-F1, per-class
precision/recall/F1/support and a confusion matrix with true rows and predicted
columns. A truth id without a prediction row, or a prediction id without a truth
row, fails the join instead of scoring a subset. A class with no test support has
unavailable recall and is not counted as a miss; a supported class that is never
predicted keeps F1 = 0, so macro-F1 never rises by dropping it. When a benchmark
uses training-support bands, the bands are fixed before test evaluation.

The `top1_accuracy` and available `top5_accuracy` cover all joined truth rows. `known_samples`, `out_of_vocabulary_samples` and `known_top{1,5}_accuracy` explain the modeled-class denominator. For rejection evaluation, the modeled class inventory comes from `summary.json` (`classes`) or a completed `run_provenance.json` (`task_head.class_order`) whose head identity agrees with the summary when present. If neither provides a trustworthy inventory, known-class metrics, rejection rates and per-score AUROC are unavailable and appear as blank rows with reasons in `metrics.csv`; overall Top-1/Top-5 remain computable. Macro precision/F1, weighted precision/recall/F1 and MCC also use known truth only; undefined MCC is unavailable. `confusion.csv` retains long counts; `confusion_matrix.csv` and `confusion_matrix_normalized.csv` have the same ordered modeled class axes, with row-normalized fractions and blank no-support rows. `confusion.pdf` is a single-page view of that normalized matrix, with true labels on rows, predicted labels on columns and a fixed 0–1 Blues scale. It retains all classes, including more than 50, omits cell numbers and leaves no-support rows blank; large vocabularies produce a larger page. For rejection, these matrices count **candidate** labels before abstention, not `final_label`; the summary reports excluded truth rows and independent rejection metrics.

### Retrieval

Relevance means the same ground-truth species and an eligible
distinct gallery specimen. At each saved depth `k`:

- `Hit@k` — at least one relevant reference in the first `k` (1 or 0 per query);
- `Recall@k` — relevant hits in the first `k` divided by *all* eligible
  relevant references in the pinned gallery;
- `AP@k` — sum of precision at each relevant rank up to `k`, divided by
  `min(k, total eligible relevant references)`; the mean is `mAP@k`.

Worked example, one query, gallery ranks `r1` (relevant), `r2` (relevant),
`x1` (irrelevant), `r3` (relevant), three eligible references:

| k | Hit@k | Recall@k | AP@k |
| --- | --- | --- | --- |
| 1 | 1 | 1/3 | 1/1 ÷ min(1,3) = 1 |
| 2 | 1 | 2/3 | (1/1 + 2/2) ÷ min(2,3) = 1 |
| 4 | 1 | 3/3 | (1/1 + 2/2 + 3/4) ÷ min(4,3) = 0.9167 |

`Hit@k` and `Recall@k` differ as soon as a species has more than one eligible
reference: the first asks *whether*, the second asks *how many*. A truncated
artifact cannot report complete `mAP`, and neither can an uneven one: complete
`mAP` requires every query in the query selection, with ranks contiguous from 1
through the pinned gallery. A query without ranking rows, or a rank gap inside
one query, is rejected. A query with no eligible relevant reference has
unavailable ranking measures — it is counted separately, never scored as zero.
A ranking that names the same gallery id twice for one query, or names a gallery
id absent from the pinned gallery, is rejected: either would break the relevance
denominator. Query-weighted and species-equal means are both reported, with
per-species `mean_AP@k` and its query counts.

### kNN

Scored with the classification metrics above, plus the number of queries
that actually had at least five candidates: a Top-5 over a shorter candidate list
is not the same evidence.

### Rejection

At the applied operating point: sample-weighted unknown false
acceptance, known false rejection and correct known acceptance, each with its
counts and denominators; per-unknown-species and species-equal false acceptance;
and pooled AUROC per active score, with higher scores indicating known. AND has
operating-point metrics but no fused score, so it has no joint AUROC. AUROC and
pooled false acceptance both depend on which unknown species happen to be in the
population, so neither is a guarantee for a future mixture.

### Calibration protocols

*Known only* picks the highest eligible boundary whose
empirical known false rejection stays at or below the cap; it says nothing about
unknown false acceptance. *Known plus unknown* minimises known false rejection
subject to the unknown false-acceptance cap. Boundaries are the sorted distinct
observed scores, taken from the union of the known and unknown calibration rows
when both are supplied (a Cartesian product of each coordinate's union for
`both`), plus one global reject-all policy ranked above every numeric boundary. Reject-all is a policy, not a
sentinel number. The lowest observed threshold accepts every *observed*
calibration row but stays a numeric boundary; unconditional accept-all is never
substituted for it. If the requested cap is finer than `1/n`, the run warns: that
is the empirical resolution, not a sample-size requirement.

- New prediction artifacts encode `top5` / `candidate_labels` as JSON string lists with `candidate_encoding=json`, preserving labels containing `|`. Candidate and Top-5 ordering use the same normalized probability distribution in log space, so deterministic class-order ties are retained even when exported probabilities underflow. Evaluation requires the first listed label to match `candidate`/`predicted`, rejects duplicate/out-of-vocabulary labels, and reconstructs unique candidate ranks when reading legacy kNN neighbor evidence. Missing encoding explicitly means the historical pipe-separated format, which cannot recover embedded delimiters; regenerate such historical predictions.
- Rejection artifacts include complete JSON `threshold_policy` on every row. Offline evaluation requires one method and operating point, valid booleans and finite in-range enabled scores, and verifies decisions and any `final_label` against that policy. Prediction preflight uses the same strict policy parser. Evaluation parses every distinct raw policy text before comparing normalized policies; boolean thresholds are invalid. Legacy rejection CSVs without threshold identity must be regenerated before computing rejection rates. Only enabled scores receive AUROC; an auxiliary softmax column in a cosine-only run is not an enabled score.
- Retrieval and kNN evaluation require nonempty labels for every participating query and gallery row; ordinary unlabeled retrieval remains supported. Per-species tables retain total query counts and report `mean_AP@k`, `recall@k`, and eligible counts at every saved depth. Aggregate metrics include species-equal Recall@k; kNN includes class count, five-candidate count, total queries and `fraction_queries_with_five_candidates`.
- In-place resume verifies the epoch and SHA-256 of the latest published snapshot against `training_run.json`. Renamed older snapshots, mismatches, and legacy run markers without this evidence require a new output directory. A crash between publishing the snapshot and its marker also requires branching to a new directory. Old CSV snapshots may acquire additive source evidence when branching, while original feature hashes, roles, classes and known source conflicts remain checked.
- CSV feature inputs authenticate adjacent extract provenance only when its artifact hash matches the consumed CSV. Conflicting known source properties (checkpoint, consumed branch, preprocessing or feature operations) are rejected, including across head/calibration reuse; different selection CSV bytes alone are not a conflict. Missing, incomplete or unbound source evidence is recorded as `source_verification=user_declared_unverified`; `--feature-id` is then only a user declaration. Actual selected layers are part of source comparison. Fitted PCA and attention pooling remain unverified without bound fitted-parameter identity; operator names alone do not prove equivalence. All CSV-based leaves report this status, and consumed sidecars are protected against output cleanup. Verification requires meaningful typed metadata values; missing or null evidence is unverified. Known source facts from the head, calibration and current input are checked together and retained across resume; an unknown current source cannot hide an existing conflict.
- Checkpoint feature identity records the consumed weight source; requested branches remain in requested settings. Explicitly requesting an absent SSL teacher/student branch fails in this workflow. Legacy commands retain their fallback behavior. An old head recording requested `teacher`/`student` can reuse a non-SSL checkpoint only when its digest matches and the consumed weight layout proves that alias. Without such proof, use the original checkpoint or refit the head; branch checks are not skipped.
- A rejected row keeps its candidate class but has no final known label; it does
  not claim the image belongs to a novel species.
- A cosine threshold may be reused with a different compatible candidate head,
  but it stays bound to the same gallery selection and feature table, feature
  identity and scoring algorithm; pointing `--gallery-data` at another subset of
  the same table invalidates it. A softmax threshold requires the same head. Both
  cases re-report the deployed head's closed-set metrics instead of carrying over
  the calibration run's.
- When cosine scoring is used, whether from a calibration artifact or a manual
  threshold, `predict` records the gallery role it scored against so `evaluate`
  can report overlap between the test rows and that gallery.
- `--train-data` is both the fitted training set and the reference gallery of the
  closed-set train/validation protocol, so `train` takes no `--gallery-data`.
- Conflicting modeled class inventories or head identities in `summary.json` and completed provenance are errors; evaluation does not silently choose one to determine known/unknown populations.
- Both roles having image records enables physical-file alias checks across roles, even with different explicit IDs. Cross-run groups require the same `group_column` namespace. Missing required training, head-selection validation or consumed calibration roles makes overall test independence unverified. ID and group evidence are independent: missing IDs do not suppress known group overlap, and an empty group list cannot verify a nonempty role.
- Overlap is rejected by resolved physical image identity when both roles have image records, by sample id in every required role pair, and by group when
  `--group-column` is supplied. Role records keep the participating ids (and
  explicit groups) so a later run can check them; cross-run groups are compared only within the same `group_column` namespace; a head also stores its
  train/validation roles. Reusing the known validation selection for
  calibration is intentional and recorded, not assumed; it makes the operating
  point optimistic for new known samples. Without a verified group column the
  run only proves ID-level disjointness: a specimen-independent claim needs a
  verified grouping column and a fixed split, which this command does not create.
- `evaluate` compares the truth/query rows with the prior roles recorded beside
  the prediction artifact (head train/validation, gallery, calibration). It
  reports overlap or missing evidence in `held_out_test` and never marks an
  unverified result as independent held-out evidence. Gallery/query overlap and
  unknown/known class overlap stay errors, as does reusing an unknown
  calibration species as unknown test truth. Prior role evidence is used only when
  `run_provenance.json` records a matching SHA-256 for the evaluated CSV. Sorting,
  adding columns, re-exporting or otherwise changing its bytes makes that evidence
  unverified; numerical metrics still use the current CSV.
- In checkpoint mode the recorded feature identity covers the checkpoint content
  hash, branch, backbone, layer/norm contract, effective image size, preprocessing
  and width; a head or cosine threshold pinned to another checkpoint, branch or
  size is rejected instead of applied.
- The gallery identity includes the consumed feature values, so re-extracted or
  edited vectors invalidate a pinned cosine threshold. The binding also includes
  gallery selection-file bytes and row order; calibrated prediction and evaluation
  against recorded gallery evidence require the original selection file byte-for-byte,
  including formatting. Reordering or re-exporting equivalent rows is not accepted.
- Near-duplicate inventory (e.g. dHash) and full pretraining-exposure auditing
  are optional research follow-ups, not CLI prerequisites.

### Resume batch inference

`predict`, `retrieve` and `knn` accept boolean `--resume`. Repeat the original invocation with the same `--out-dir` and add `--resume`; resupply all inputs and analysis options. Do not combine it with `--overwrite`. `train --resume SNAPSHOT` remains a different interface; `calibrate` and `evaluate` do not gain resume.

New inference runs automatically retain private `.batch-resume/` state, including checkpoint feature rows and per-query scores/rankings/votes. Keep it to recover; it occupies additional disk space and is not a public embedding format. Only one writer may use an output directory. Missing/unsupported state in a legacy directory is rejected; start a new output directory rather than assuming existing CSV rows are reusable. Current private recovery format is v2 with unit-content checksums; pre-checksum v1 state requires a new output directory. This does not change published CSV/product schemas.

Resume validates ordered role/sample inventories, source bytes, checkpoint/head, embedding provenance, gallery labels and all analysis/rejection/export options before writing. Device, encoding batch size and worker counts may change; inputs, k/depth and policy may not. Failed encoding/query work is retried, healthy units are reused, and final tables are rebuilt in original order without duplicate rows. Missing/corrupt feature rows are re-encoded; downstream results are recomputed only when their consumed vectors change. A changed gallery invalidates all dependent rankings/votes/cosine decisions. Saved cosine/both calibration is revalidated against repaired gallery values and may refuse recovery; manual thresholds rescore those results. A refused compatibility check leaves the previous run unchanged.

Final head and cosine scoring use one query row at a time on both initial and resumed runs, while image encoding stays batched. This stabilizes repairs on the same numerical backend but can change extremely close ties compared with historical multi-row scoring. Exact kNN class ties still use first class occurrence in the complete gallery. Device changes do not promise bitwise-identical floating-point results.

A directory containing recovery state can be evaluated only after its final publication receipt authenticates all current output files. Both directory and explicit CSV evaluation inputs reject interrupted or edited publication. Resume the original command to rebuild it; do not edit or remove state to bypass this check. Legacy artifacts with no state retain their prior evaluation behavior.
