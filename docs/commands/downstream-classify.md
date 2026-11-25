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

## Usage

```bash
# One affine head over frozen CLS features, selected by validation balanced accuracy
otuformer downstream classify train \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --train-data train.csv --val-data val.csv \
    --out-dir runs/downstream/train

# Closed-set prediction from an embedding table
otuformer downstream classify predict \
    --head runs/downstream/train/head.pt \
    --embeddings embeddings.csv --feature-id lucaninae-v2 \
    --input-data query.csv --out-dir runs/downstream/predict

# Rank reference specimens, then score saved evidence without re-running inference
otuformer downstream classify retrieve \
    --embeddings gallery.csv --embeddings query.csv --feature-id lucaninae-v2 \
    --gallery-data gallery.csv --query-data query.csv \
    --full-ranking --out-dir runs/downstream/retrieve
otuformer downstream classify evaluate \
    --predictions runs/downstream/retrieve/ranking.csv \
    --query-data query.csv --gallery-data gallery.csv \
    --out-dir runs/downstream/retrieve-metrics
```

## Parameters

Options are grouped by what they are for. Every leaf accepts
`--out-dir` and `--overwrite`; `--group-column`, `--seed`, `--device`,
`--batch-size`, `--num-workers`, `--feature-branch` and `--eval-transform`
are shared where they apply. `--group-column NAME` names an explicit specimen
column in the participating selections; without it, specimen disjointness is
recorded as unverified rather than assumed.

### Feature source, shared by `train`, `predict`, `retrieve`, `knn`, `calibrate`

### `--checkpoint`

**Default:** `None`

OTU-Former SSL or fine-tune checkpoint; requires --input-images-dir and is mutually exclusive with --embeddings.

### `--embeddings`

**Default:** `None`

Feature table (id,dim_0,...). Repeat for several files; requires --feature-id. The table binds every role by exact sample id; a basename and a relative path are different ids.

### `--feature-id`

**Default:** `None`

Declared identity shared by every feature table in this run. Two equal widths do not prove equal features, so the same value must be supplied to fit, query, gallery and calibration.

### `--input-images-dir`

**Default:** `None`

Image root for checkpoint mode only; CSV feature mode never reads images.

### `--feature-branch`

**Default:** `teacher` · **Allowed:** teacher / student

Checkpoint branch to read: the EMA teacher (default) or the student.

### `--eval-transform`

**Default:** `center-crop` · **Allowed:** center-crop / whole-specimen-pad

Deterministic evaluation preprocessing for checkpoint mode.

### Runtime options, shared where they apply

### `--batch-size`

**Default:** `32`

Batch size for checkpoint-mode encoding.

### `--num-workers`

**Default:** `4`

DataLoader workers in checkpoint mode; inapplicable to CSV feature mode.

### `--device`

**Default:** `auto`

Compute device; `auto` follows the project device rule.

### `--seed`

**Default:** `42`

Random seed, recorded with the run.

### `--group-column`

**Default:** `None`

Explicit specimen/group column in the participating selections. Without it, specimen disjointness is recorded as unverified.

### `--out-dir`

**Default:** `Required`

Output directory for this operation. An existing non-empty directory needs --overwrite, and --overwrite never clears a directory that holds this run's inputs.

### `--overwrite`

**Default:** `false`

Replace an existing output directory after the input-safety check. Artifacts are
written to a staging directory first, so a run that fails while reading its
inputs leaves the previous output untouched.

### `train`

### `--train-data`

**Default:** `Required`

Training selection. Labeled rows are required; the training labels define the closed-set class vocabulary and its stable order.

### `--val-data`

**Default:** `Required`

Known-validation selection. It must cover the training classes and must not introduce a class the training vocabulary lacks.

### `--max-epochs`

**Default:** `50`

Maximum head epochs. Selection happens after every epoch, so a shorter run simply evaluates fewer candidates.

### `--learning-rate`

**Default:** `0.001`

Learning rate for the linear head. A frozen linear probe is not a fine-tuning recipe, which is why this differs from `otuformer finetune`.

### `--weight-decay`

**Default:** `0.0001`

Weight decay for the linear head.

### `--long-tail`

**Default:** `none` · **Allowed:** none / cb-drw

Loss option: ordinary cross-entropy (`none`) or opt-in class-balanced deferred reweighting (`cb-drw`). `cb-drw` reuses the existing effective-number weights, cap and ramp, and records whether the selected epoch had actually received non-uniform weights.

### `predict`

### `--head`

**Default:** `Required`

Linear-head checkpoint from `train`.

### `--input-data`

**Default:** `Required`

Prediction selection. Labels are optional; without them the artifact still scores against a separate truth selection.

### `--gallery-data`

**Default:** `None`

Labeled reference gallery, required for gallery-cosine scoring or for a calibration artifact that uses it.

### `--reject-max-softmax-threshold`

**Default:** `None`

Manual max-softmax threshold in `[0,1]`. Acceptance is inclusive: a row is accepted when its score is at least the threshold.

### `--reject-gallery-cosine-threshold`

**Default:** `None`

Manual gallery-cosine threshold in `[-1,1]`. Supplying both manual thresholds applies AND: every enabled score must pass.

### `--calibration`

**Default:** `None`

Saved threshold artifact from `calibrate`. It cannot be combined with manual thresholds, and a softmax artifact requires the same head.

### `retrieve`

### `--gallery-data`

**Default:** `Required`

Reference gallery selection. Gallery and query must be disjoint by sample id, and by group when `--group-column` is supplied.

### `--query-data`

**Default:** `Required`

Query selection. Query labels may be absent, or may name classes the gallery does not contain.

### `--top-k`

**Default:** `10`

Requested ranking depth, capped to the gallery size; both requested and effective values are recorded.

### `--full-ranking`

**Default:** `false`

Save the complete ranking instead of a bounded depth. Mutually exclusive with an explicit `--top-k`.

### `knn`

### `--gallery-data`

**Default:** `Required`

Labeled reference gallery for the votes.

### `--query-data`

**Default:** `Required`

Query selection, disjoint from the gallery.

### `--k`

**Default:** `Required`

Requested neighbor count, capped to the gallery size. Classes rank by vote count, then by the similarity of the closest voting neighbor, then by stable class order; zero-vote classes are never padded.

### `calibrate`

### `--head`

**Default:** `Required`

Linear-head checkpoint; a softmax score comes from this head, so a later head change invalidates a softmax threshold.

### `--known-data`

**Default:** `Required`

Known calibration selection.

### `--unknown-data`

**Default:** `None`

Class-disjoint unknown calibration selection. It must not share a species with the known universe.

### `--score-method`

**Default:** `Required` · **Allowed:** max-softmax / gallery-cosine / both

Score to calibrate. `both` jointly searches a threshold pair under AND acceptance; it never composes two independently calibrated thresholds.

### `--max-known-frr`

**Default:** `None`

Known-only cap on empirical known false rejection, a fraction in `[0,1]`. Requires `--unknown-data` to be absent.

### `--max-unknown-far`

**Default:** `None`

Known+unknown cap on empirical unknown false acceptance, a fraction in `[0,1]`. Requires `--unknown-data`.

### `--gallery-data`

**Default:** `None`

Labeled gallery required for cosine scores. Its identity is pinned into the artifact.

### `evaluate`

### `--predictions`

**Default:** `Required`

Saved prediction or evidence artifact (`predictions.csv`, `ranking.csv`, or a run directory). This flag never names a feature table.

### `--truth-data`

**Default:** `None`

Truth selection for classification and rejection metrics. It must match the saved rows by exact sample id.

### `--query-data`

**Default:** `None`

Query selection for retrieval and kNN metrics; supplies the ground-truth species.

### `--gallery-data`

**Default:** `None`

Pinned gallery selection. Relevance denominators come from the whole gallery and truth, not from the returned rows.

## Inputs

Selections are CSV files. Each row names one sample by an explicit `id` column
when present, otherwise by the exact `image` cell. A labeled role (`train`,
`val`, `known`, `unknown`, `truth`) needs a nonempty `label`. A `sample` column
is metadata: it is never an id, a label, or an implicit group.

Checkpoint mode resolves `image` against `--input-images-dir` under the existing
path policy; CSV mode never opens an image. Joins are exact: a basename and a
relative path are different ids, and a table holding two same-named images from
different directories must fail the join rather than guess.

## Outputs

| Operation | Files |
| --- | --- |
| `train` | `head.pt`, `validation.json`, `training.json`, `logs/epoch_metrics.classify.csv`, `logs/training_curves_classify.pdf`, `run_provenance.json` |
| `predict` | `predictions.csv`, `summary.json`, `run_provenance.json` |
| `retrieve` | `ranking.csv`, `summary.json`, `run_provenance.json` |
| `knn` | `predictions.csv`, `evidence.csv`, `summary.json`, `run_provenance.json` |
| `calibrate` | `calibration.json`, `run_provenance.json` |
| `evaluate` | `metrics.json`, `metrics.csv`, `per_class.csv`, `confusion.csv`, `per_species.csv`, `run_provenance.json` |

`run_provenance.json` reuses the existing envelope: requested options are kept
separate from effective settings, and the `split`, `held_out_test`, `task_head`,
`calibration` and `thresholds` fields are filled when the operation defines them.

### Training diagnostics

`train` appends one row per completed epoch to
`logs/epoch_metrics.classify.csv` and flushes it immediately. The columns are
`epoch`, `mean_loss`, `accuracy`, `balanced_accuracy`,
`mean_class_recall_1_9`, `mean_class_recall_10_19`,
`mean_class_recall_20_plus`, `completed_steps` and `last_lambda`; the epoch rows
are the same records as `validation.json`'s `history`, with `null` there where a
cell is blank. A band is assigned from training counts only, so a band without
validation-supported classes is blank, never a zero. `last_lambda` is the
reweighting coefficient the epoch's last update actually used and is blank for
plain CE. On normal completion the same history renders
`logs/training_curves_classify.pdf`, marking the selected epoch rather than the
last one. The CSV is flushed per epoch, but the output directory is staged, so a
run that exits with an error commits no partial CSV; an abruptly killed process
may leave only a staging directory. A CSV alone never proves the head was
finalized.

### Aggregate metrics export

`evaluate` writes `metrics.csv` beside `metrics.json`, with the fixed header
`metric,value,unavailable_reason` and one row per aggregate metric in stable
metric-name order. Values match `metrics.json`; a real zero stays `0`. An
applicable aggregate that cannot be computed (for example complete `mAP` from a
truncated ranking) has a blank `value` and the evaluator's reason; per-class,
per-species and free-form diagnostics are not emitted as rows.

## Examples

```bash
# Reject weak evidence with a manual softmax threshold
otuformer downstream classify predict \
    --head head.pt --embeddings features.csv --feature-id f1 \
    --input-data query.csv --reject-max-softmax-threshold 0.8 \
    --out-dir runs/downstream/predict-rejected

# Calibrate a joint AND pair, then apply it
otuformer downstream classify calibrate \
    --head head.pt --embeddings val.csv --embeddings gallery.csv --feature-id f1 \
    --known-data val.csv --unknown-data unknown.csv --gallery-data gallery.csv \
    --score-method both --max-unknown-far 0.05 \
    --out-dir runs/downstream/calibrate
otuformer downstream classify predict \
    --head head.pt --embeddings query.csv --feature-id f1 --input-data query.csv \
    --calibration runs/downstream/calibrate/calibration.json \
    --gallery-data gallery.csv --out-dir runs/downstream/predict
```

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
unavailable recall and is not counted as a miss. When a benchmark uses
training-support bands, the bands are fixed before test evaluation.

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
artifact cannot report complete `mAP`, and a query with no eligible relevant
reference has unavailable ranking measures — it is counted separately, never
scored as zero. A ranking that names the same gallery id twice for one query, or
names a gallery id absent from the pinned gallery, is rejected: either would
break the relevance denominator. Query-weighted and species-equal means are both
reported, with per-species `mean_AP@k` and its query counts.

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



- A rejected row keeps its candidate class but has no final known label; it does
  not claim the image belongs to a novel species.
- A cosine threshold may be reused with a different compatible candidate head,
  but it stays bound to the same gallery, feature identity and scoring algorithm.
  A softmax threshold requires the same head. Both cases re-report the deployed
  head's closed-set metrics instead of carrying over the calibration run's.
- `--train-data` is both the fitted training set and the reference gallery of the
  closed-set train/validation protocol, so `train` takes no `--gallery-data`.
- Overlap is rejected by sample id in every required role pair, and by group when
  `--group-column` is supplied. Role records keep the participating ids (and
  explicit groups) so a later run can check them; a head also stores its
  train/validation roles. Reusing the known validation selection for
  calibration is intentional and recorded, not assumed; it makes the operating
  point optimistic for new known samples.
- `evaluate` compares the truth/query rows with the prior roles recorded beside
  the prediction artifact (head train/validation, gallery, calibration). It
  reports overlap or missing evidence in `held_out_test` and never marks an
  unverified result as independent held-out evidence. Gallery/query overlap and
  unknown/known class overlap stay errors, as does reusing an unknown
  calibration species as unknown test truth.
- In checkpoint mode the recorded feature identity covers the checkpoint content
  hash, branch, backbone, layer/norm contract, effective image size, preprocessing
  and width; a head or cosine threshold pinned to another checkpoint, branch or
  size is rejected instead of applied.
- The gallery identity includes the consumed feature values, so re-extracted or
  edited vectors invalidate a pinned cosine threshold.
