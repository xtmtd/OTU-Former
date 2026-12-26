# otuformer finetune

[English](finetune.md) | [中文](finetune.cn.md)

## Purpose

Supervised metric-learning fine-tuning of a pretrained backbone with labelled data. `--loss` selects the objective (`arcface`, `supcon`, `subcenter-arcface`, or `subcenter-arcface-compact`) and produces embeddings that separate known species for OTU clustering. A pretrain checkpoint and a labelled CSV are required; an optional extra round can add pseudo-labels for unlabelled images of known species.

## Examples

```bash
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune
```

```bash
otuformer finetune --train-data labels_union.csv --input-images-dir ./images \
    --out-dir runs/finetune --resume runs/finetune/finetune_latest.pth \
    --max-epochs 50
```

```bash
# Basic usage
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune

# Resume training
otuformer finetune \
    --resume runs/finetune/finetune_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune

# Custom parameters
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --model-name vit_small_patch16_224 \
    --augmentation conservative \
    --max-epochs 50 \
    --backbone-learning-rate 3e-4 \
    --freeze-ratio 0.5 \
    --loss arcface \
    --out-dir runs/finetune
```

```bash
# finetune#1 records its expert-manifest and SSL identity for later reuse
otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \
    --out-dir RUN_ROOT/finetune1 --max-epochs 20

# finetune#2: one automatic pseudo round from the same original SSL checkpoint
otuformer finetune --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \
    --pseudo-label-from RUN_ROOT/finetune1/finetune_latest.pth \
    --out-dir RUN_ROOT/finetune2 --max-epochs 20
```

## Parameters

### Input and identity

### `--train-data`

- **Purpose:** CSV with 'image' and 'label' columns. `image` values are text identities: a bare `0001` stays `0001`.

- **Type / default / values:** `Path`; required.


### `--input-images-dir`

- **Purpose:** Root image directory.

- **Type / default / values:** `Path`; required.

### Feature source

### `--checkpoint`

- **Purpose:** Initialization when not using --resume: SSL installs a fresh embedding head; a matching fine-tune head keeps its projector. See --pseudo-label-from for round 2 initialization. Pretrained checkpoint path (typically `runs/pretrain/SSL_latest.pth`); optional in `--pseudo-label-from` mode (where it only relocates the recorded SSL file) and on `--resume`

- **Type / default / values:** `str`; default `none`.


### `--feature-layer-preset`

- **Purpose:** Global CLS source preset: last, last4, or distributed4. Default is none (omitted); omitted resolves to the default final-CLS path (last + per-layer, no patch). Explicitly passing last selects the same default path. Multi-source presets select global CLS readout mode and require checkpoint-plus-images input.

- **Type / default / values:** `str`; default `none`. Values: last / last4 / distributed4.


### `--feature-aggregation`

- **Purpose:** CLS aggregation: per-layer (last only), mean, concat, or weighted-sum (multi-source presets; must be explicit). Multi-source presets require an explicit aggregation; `weighted-sum` adds a fitted readout AdamW group whose LR follows the metric-head LR (or backbone LR when omitted) and uses the same weight decay, update cadence, scalar schedule and CB-DRW reweighting rules.

- **Type / default / values:** `str`; default `none`. Values: per-layer / mean / concat / weighted-sum.


### `--feature-patch-pool`

- **Purpose:** Append the coverage-weighted final-block patch mean to the CLS vector (selects global CLS readout mode). Uses exact per-view support for augmentation and evaluation; no L2 is applied. Metric-head input is the fused vector, distinct from raw CLS and metric embeddings; no claim of threshold compatibility or experimental efficacy is made.

- **Type / default / values:** `bool`; default `false`.

### Model

### `--model-name`

- **Purpose:** timm backbone name for metric-learning encoder.

- **Type / default / values:** `str`; default `vit_tiny_patch16_224`.


### `--metric-embed-dim`

- **Purpose:** Fine-tune embedding dimension (the metric-embedding head output, not the raw CLS dimension). Default: the checkpoint's recorded metric dimension, else the pretrained projector dimension. Fine-tune embedding dimension (metric-embedding head output, not raw CLS). An explicit value resizes the head; it is rejected for a historical `ProjectionHead` checkpoint, whose width is fixed by the pretrained projector

- **Type / default / values:** `int`; default `none`.

### Metric objective

### `--loss`

- **Purpose:** Metric loss: arcface adds an angular margin over class prototypes and is the default for well-separated classes; supcon is supervised contrastive learning over positive/negative pairs, useful when classes overlap; subcenter-arcface keeps several centers per class for high intra-class variance; subcenter-arcface-compact uses a compact center set to cut memory when classes are numerous. Unknown names fail before output setup. On --resume, omit to inherit; explicit conflicts fail.

- **Type / default / values:** `str`; default `arcface`. Values: arcface / supcon / subcenter-arcface / subcenter-arcface-compact.


### `--subcenters`

- **Purpose:** Centers per class (K) for --loss subcenter-arcface or subcenter-arcface-compact: an integer from 2 to 8. arcface and supcon reject this flag.

- **Type / default / values:** `int`; default `2`.


### `--compact-weight`

- **Purpose:** Same-class center-distance hinge weight for --loss subcenter-arcface-compact (cap is fixed at 0.5). Rejected for other loss modes.

- **Type / default / values:** `float`; default `0.1`.


### `--supcon-temperature`

- **Purpose:** Temperature for --loss supcon; must be > 0. Rejected for other loss modes.

- **Type / default / values:** `float`; default `0.07`.


### `--long-tail`

- **Purpose:** Long-tail strategy: none (default) or cb-drw (Class-Balanced Deferred Reweighting over the ArcFace-family cross-entropy term). Rejected for --loss supcon, and must match between pseudo rounds. Long-tail strategy: `none` or `cb-drw` (ArcFace-family only; fixed beta 0.99, cap 3.0, deferred 50%/10%)

- **Type / default / values:** `str`; default `none`. Values: none / cb-drw.

### Pseudo-label round

### `--pseudo-label-from`

- **Purpose:** Completed finetune#1 ArcFace-family checkpoint used to generate one automatic known-class pseudo-label round. Finetune#2 still initializes from the same original SSL checkpoint; in that mode --checkpoint only locates that SSL file if it moved. Omitted experiment options inherit finetune#1 resolved values instead of the new-run defaults; explicit conflicts fail.

- **Type / default / values:** `str`; default `none`.


### `--pseudo-similarity-floor`

- **Purpose:** Uncalibrated winning top-three-mean raw-CLS cosine class score floor in [-1, 1]. This is not a probability. Higher rejects more; lower accepts more. [default: 0.75]

- **Type / default / values:** `float`; default `0.75`.


### `--pseudo-min-gap`

- **Purpose:** Minimum winning-score minus runner-up-score gap in [0, 2]. Higher rejects more ambiguous candidates; lower accepts more. [default: 0.10]

- **Type / default / values:** `float`; default `0.1`.


### `--pseudo-neighbors`

- **Purpose:** Neighbor count k for the asymmetric own-class-excluded mutual-kNN check. Smaller is usually more local and stricter; larger is usually broader and more permissive (data-dependent). [default: 15]

- **Type / default / values:** `int`; default `15`.


### `--pseudo-cap-multiplier`

- **Purpose:** Per-class pseudo-label safety cap multiplier: a class accepts at most min(multiplier * expert_seed_count, absolute_cap) rows after the floor/gap/mutual-kNN rules. Must be >= 1. [default: 3]

- **Type / default / values:** `int`; default `3`.


### `--pseudo-absolute-cap`

- **Purpose:** Absolute per-class pseudo-label cap, applied after the multiplier. Must be >= 1. [default: 50]

- **Type / default / values:** `int`; default `50`.


### `--trace-batch-ids`

- **Purpose:** Opt in to logs/batch_ids.finetune.jsonl, recording the ordered image IDs of every training batch. Can be large; morphology is never read.

- **Type / default / values:** `bool`; default `false`.

### Optimization

### `--max-epochs`

- **Purpose:** Total fine-tuning epochs.
- **Aliases:** `--finetune-epochs`

- **Type / default / values:** `int`; default `20`.


### `--backbone-learning-rate`

- **Purpose:** Learning rate for the fine-tuned backbone.
- **Aliases:** `--finetune-lr`

- **Type / default / values:** `float`; default `0.0001`.


### `--head-learning-rate`

- **Purpose:** Learning rate for the embedding head and, for prototype losses, the classifier; defaults to --backbone-learning-rate.
- **Aliases:** `--metric-head-lr`

- **Type / default / values:** `float`; default `none`.


### `--weight-decay`

- **Purpose:** AdamW weight decay for fine-tuning; pass 0.05 for the legacy script's setting. Fine-tune AdamW weight decay; default `1e-4` is a conservative supervised choice, while `0.05` reproduces the legacy script's setting

- **Type / default / values:** `float`; default `0.0001`.


### `--lr-schedule`

- **Purpose:** Learning-rate schedule: constant (default) or warmup-cosine. constant holds each group's resolved LR; warmup-cosine warms up linearly from 0.1x then decays on the discrete cosine kernel to 0.01x over the planned updates. One multiplier applies to every group, so group ratios are preserved. A resumed run keeps its saved mode.

- **Type / default / values:** `str`; default `constant`. Values: constant / warmup-cosine.

- **Constraints / effects:** An explicit switch fails. Planned updates are epochs x loader updates, and the backbone/head and zero-decay prototype ratios stay fixed. Updates are counted per actual optimizer step: batches skipped by SupCon do not consume LR progress, and an inherited SSL iteration is not LR progress. An extended epoch target appends a segment without altering prior segments or replaying warmup.


### `--warmup-epochs`

- **Purpose:** Warmup length in epochs for --lr-schedule warmup-cosine; finite, non-negative and fractional. Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.

- **Type / default / values:** `float`; parser default `0.0`; effective default `3` with warmup-cosine and `0` with constant.

- **Constraints / effects:** The discrete kernel floors `warmup_epochs x updates_per_epoch` updates, so `0` is cosine decay without warmup; a resume keeps the saved warmup and rejects an explicit conflict.


### `--freeze-ratio`

- **Purpose:** Deprecated: fraction of backbone blocks to freeze (0.0=none, 1.0=all). Prefer --trainable-blocks; passing both is an error. Must match the saved value on --resume. It freezes `floor(blocks x ratio)` blocks and is the only way to resume a checkpoint that recorded no block count.

- **Type / default / values:** `float`; default `0.7`.


### `--trainable-blocks`

- **Purpose:** Train the last N transformer blocks (0=none). Exact alternative to --freeze-ratio. Must match the saved value on --resume. Passing both options is an error, N greater than the backbone's block count is rejected, and a checkpoint that recorded only `--freeze-ratio` cannot be resumed through this option. The default `4` reproduces the historical `--freeze-ratio 0.7` for a 12-block backbone (the earlier default); the two controls only coincide where `N == blocks - floor(blocks x ratio)`, so they are not interchangeable for other backbones or ratios. A resumed checkpoint that recorded no block count keeps its ratio path when neither option is given.

- **Type / default / values:** `int`; default `4`.

### Augmentation

### `--augmentation`

- **Purpose:** Augmentation profile: none or conservative. Default for a new run: none. `conservative` is experimental and not proven superior to `none`. Omit to inherit the saved profile on --resume.

- **Type / default / values:** `str`; default `none`. Values: none / conservative.


### `--orientation-policy`

- **Purpose:** Orientation policy: invariant or sensitive. Default for a new run: sensitive. Affects conservative; a no-op for none. Omit on initialization to inherit the checkpoint policy. Orientation policy: `sensitive` (new-run default) or `invariant`; affects `conservative` only. Omit on `--checkpoint` initialization to inherit the pretraining checkpoint's saved policy; omit on `--resume` to inherit the saved policy

- **Type / default / values:** `str`; default `none`. Values: invariant / sensitive.

### Validation and checkpoints

### `--save-every-epochs`

- **Purpose:** Save checkpoint every N epochs.

- **Type / default / values:** `int`; default `10`.


### `--keep-last-checkpoints`

- **Resume retention:** Future-epoch files from an older branch remain untouched and do not count toward N. The current numbered checkpoint is protected; the directory may contain more than N files.

- **Purpose:** Keep only last N checkpoints.

- **Type / default / values:** `int`; default `10`.

### Evaluation and reporting

### `--log-every-n-steps`

- **Purpose:** Log metrics every N iterations.

- **Type / default / values:** `int`; default `5`.


### `--visualize-data`

- **Purpose:** CSV with an 'image' column and optional 'label' for periodic metrics + UMAP. Without labels, only UMAP is generated. If omitted, --train-data is reused.

- **Type / default / values:** `Path`; default `none`.


### `--extract-size`

- **Purpose:** Image size for periodic metrics/UMAP embedding extraction. 'auto' uses the model's img_size. Common examples: 224, 384, 448 (e.g. 518 for patch-14 models).

- **Type / default / values:** `str`; default `auto`.


### `--metrics-sample-size`

- **Purpose:** Max samples for periodic metrics and UMAP (<=0 means no cap).

Selection happens before any image is decoded: at startup the run snapshots the
ordered evaluation rows, their resolved paths and labels, then keeps the same
seeded, sorted subset this cap always produced. A manifest larger than the cap
is therefore never fully decoded, and a CSV edited mid-run does not change the
live evaluation population; the next invocation (including `--resume`) reads it
again. Every selected path must already be an existing file, and that check
covers the whole manifest, not only the sampled rows.

If the manifest cannot be prepared (missing, malformed, ambiguous or non-file
entries), the run prints one warning, skips periodic embedding evaluation for
this invocation, and keeps training. Each completed epoch still prints its
terminal summary, but `logs/metrics.finetune.csv` receives a combined training
plus embedding row only at a successful evaluation save; no per-epoch
placeholder rows are written. `--disable-embedding-metrics` also skips embedding
evaluation, periodic UMAP and manifest preparation, leaving the metrics CSV
header-only.

- **Type / default / values:** `int`; default `10000`.


### `--umap-n-neighbors`

- **Purpose:** UMAP n_neighbors.

- **Type / default / values:** `int`; default `15`.


### `--umap-min-dist`

- **Purpose:** UMAP min_dist.

- **Type / default / values:** `float`; default `0.1`.


### `--umap-metric`

- **Purpose:** Distance metric for UMAP projection. Common choices: cosine, euclidean.

- **Type / default / values:** `str`; default `cosine`. Values: cosine / euclidean.


### `--visualize-class-number`

- **Purpose:** Max classes to show in UMAP plot.

- **Type / default / values:** `int`; default `20`.


### `--disable-embedding-metrics`

- **Purpose:** Disable periodic embedding metrics + UMAP generation during fine-tuning to reduce runtime overhead.

- **Type / default / values:** `bool`; default `false`.

### Runtime and reproducibility

### `--batch-size`

- **Purpose:** Batch size.

- **Type / default / values:** `int`; default `32`.


### `--num-workers`

- **Purpose:** Training DataLoader workers. Periodic evaluation and UMAP extraction are serial
and ignore this value; the evaluation images are opened in the main process.

- **Type / default / values:** `int`; default `4`.


### `--cpus`

- **Purpose:** CPU threads for PyTorch/MKL.

- **Type / default / values:** `int`; default `8`.


### `--device`

- **Purpose:** Device: auto / cpu / cuda / mps.

On Apple GPUs some antialiased resampling backward kernels are unimplemented in PyTorch. Importing the `otuformer` package sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before PyTorch initialises, which lets those kernels run on the CPU. The switch is latched when the MPS backend starts, so when it takes effect depends on the process: the package can only arm it before that point, and a host that imports `torch` first is too late for the package to help. If such a host exports the variable itself before launching, the fallback does work; the package cannot see that, so it reports the state as unknown rather than claiming protection is missing. A run on MPS warns once when the state is not `ARMED`: `DISABLED` says the variable was switched off explicitly, and `UNKNOWN` says this process cannot confirm that the switch took effect, without claiming the operator failed to set it.

- **Type / default / values:** `str`; default `auto`. Values: auto / cpu / cuda / mps.


### `--seed`

- **Purpose:** Random seed.

- **Type / default / values:** `int`; default `42`.

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `finetune`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/finetune`.


### `--resume`

- **Purpose:** Fine-tune checkpoint path to resume from (restores model/optimizer state; saved optimizer settings override the LR and weight-decay options).

- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** Recovery is rejected when the snapshot identity, the required inputs or the immutable fit settings do not match; a larger epoch target, a changed save interval, or branching into a new output directory remain allowed.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--input-images-dir` is the image root; `--train-data` is a CSV with `image` and `label` columns whose paths are relative to that root. `--visualize-data` is an optional separate CSV for periodic metrics and UMAP.

## Outputs

- `logs/finetune.log` — Run log
- `finetune_latest.pth`, `finetune_epoch_*.pth` — Model checkpoints, written to `--out-dir` (there is no `checkpoints/` subdirectory and no `finetune_best.pth`)
- `logs/metrics.finetune.csv` — Periodic embedding metrics combined with the completed-epoch training summary at each evaluation save
- `logs/instant_metrics.finetune.csv` — Per-iteration training metrics
- `logs/loss_diagnostics.finetune.csv` — Per-epoch v0.8.0 loss diagnostics
- `logs/batch_ids.finetune.jsonl` — Training-batch ID trace (only with `--trace-batch-ids`)
- `logs/training_curves_finetune.pdf` — Training-curve plot
- `logs/umap.train.epoch_<N>.pdf` — Periodic UMAP plots (when not disabled)

Terminal loss reporting: each epoch prints the average total loss. Only the `subcenter-arcface-compact` mode with a non-zero `--compact-weight` also prints `loss split: main=… compact=…`. The existing instant CSV keeps the single total `loss`, and the compact term's own statistics stay in `logs/loss_diagnostics.finetune.csv`. The terminal `epoch_complete` line shows the epoch objective, applicable loss components, semantic optimizer-group LRs (`lr` for a single `legacy_single` group, `backbone_lr`/`head_lr` for `legacy_split`, and `backbone_lr`/`projector_lr`/`prototype_lr`/`readout_lr` according to the resolved layout), update count and elapsed time; monitor/best fields are not applicable and are omitted instead of printed as `n/a`. `logs/metrics.finetune.csv` keeps embedding columns and appends `total_epochs`, `optimizer_update`, `train_loss`, `loss_main`, `loss_compact`, `elapsed_seconds` and the same semantic LR columns. One row is written at each successful evaluation save (default every `--save-every-epochs`, plus the final epoch), combining embedding metrics with that epoch's usable-batch training summary; skipped batches are excluded without inventing loss values and no per-epoch placeholder rows are written. Existing recognized headers migrate while preserving historical cells. On resume, curves show only rows appended by the current invocation and its full-epoch summaries. Existing CSV rows lack durable checkpoint-branch provenance, so prior curves are conservatively omitted with a warning, even for an ordinary sequential resume; raw CSV history is retained unchanged. Missing history is not fabricated from sampled instant rows.

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

## Notes

A separate image-only `--visualize-data` CSV may be used for UMAP; supervised metrics require at least two label classes.

Periodic evaluation is prepared once at startup from the configured manifest and
is not retried at later save epochs. If that preparation fails, the run warns
once and trains without periodic evaluation; repair the CSV or image paths and
start the next invocation (a `--resume` reads the manifest again).

**SSL lineage.** Fine-tune outputs record their own metric
`embedding_head` and, when the source identity is known and anchored by
`ssl_initialization_checkpoint_sha256`, the separate provenance fields
`ssl_source_method`/`ssl_source_head` (for example a DINO-initialized ArcFace
head). These are source lineage only: a fine-tuned checkpoint never declares an
active `ssl_method`, never inherits the DINO prototype/bottleneck head, and never
stores the training objective. Historical fine-tune checkpoints without the pair
stay valid, and a resume preserves whatever its own checkpoint recorded.

To add images to known classes, train with a CSV containing the union of old and
new labeled images, keep the same `--out-dir`, resume from the latest fine-tune
checkpoint, and increase `--max-epochs`:

The resumed CSV must retain exactly the same label set. New classes require a
new fine-tune initialized with `--checkpoint` rather than `--resume`.

**Sparse-label pseudo-label feedback.** One optional round recovers unlabeled
images of known species without a candidate-list input: candidates are discovered
automatically as supported images under `--input-images-dir` minus the expert CSV
references. Use a dedicated data root separate from the run tree
(`DATA_ROOT/dorsal/` vs `RUN_ROOT/finetune1/`); `--out-dir` must not overlap the
image root, and every file-valued input must stay outside `--out-dir`.

- Pseudo mode is ArcFace-family only and one round only; a finetune#2 checkpoint
  cannot seed another round.
- Omitted experiment options inherit finetune#1 resolved values; explicit
  conflicts fail. Finetune#2 always initializes from the same original SSL
  checkpoint; `--checkpoint` in pseudo mode only locates that SSL file after it
  moved (its file SHA-256 must still match).
- Preprocessing is fixed to `center-crop`. Outputs are `pseudo_labels.csv` (one
  diagnostic row per candidate) and `pseudo_summary.json`.
- `--pseudo-similarity-floor` (default 0.75) is an uncalibrated raw-CLS
  top-three-mean cosine class score, not a probability. Higher floor and gap
  reject more; smaller `--pseudo-neighbors` (default 15) is usually more local
  and stricter. Each class additionally accepts at most
  `min(--pseudo-cap-multiplier * expert_seed_count, --pseudo-absolute-cap)`
  rows (defaults 3 and 50) after the three feature rules.
- The diagnostic CSV is not an approval gate; an empty accepted set fails before
  creating the output directory.
- `--long-tail cb-drw` is an independent conventional long-tail option for
  ArcFace-family losses (fixed beta 0.99, cap 3.0, deferred 50%/50%..10%); it must
  match between pseudo rounds.
- `--input-images-dir` must be a real directory tree (directory symlinks are
  not traversed and are reported); explicit `--visualize-data` still works for
  arbitrary UMAP/metric diagnostics.
- Evaluate RUN1 vs RUN2 on held-out images under a separate `HELDOUT_ROOT`:
  `otuformer extract --input-images-dir HELDOUT_ROOT --label-csv HELDOUT.csv`.
  Held-out images left inside the training root would become pseudo candidates.

**Checkpoint handling**:

- `--checkpoint` starts a new run. An SSL pretrain checkpoint installs a fresh embedding head; a fine-tune checkpoint whose head and width match keeps its trained projector. A historical `ProjectionHead` checkpoint keeps its projector, which fixes the embedding width.
- `--resume` restores the saved optimizer state, so `--backbone-learning-rate`, `--head-learning-rate`, and `--weight-decay` have no effect. `--freeze-ratio` must match the saved value.
- Ref-script checkpoints (`ref/ibot20260115.py`) can be read by `extract`, `export`, and `cam`, but cannot be resumed by `finetune`.

**Metric-loss modes (v0.8.0).** `--loss` accepts four explicit supervised
targets, and rejects an unknown name or a setting that does not apply to the
resolved mode before creating any output. ArcFace stays the default and the
v0.8.0 reference loss.

| Mode | Objective |
|------|-----------|
| `arcface` | One angular-margin classifier center per labelled species (default) |
| `supcon` | Single-view supervised contrastive loss over batch-wise image pairs |
| `subcenter-arcface` | K centers per species; a sample approaches its closest center |
| `subcenter-arcface-compact` | Sub-center ArcFace plus a bounded same-class center-distance penalty |

- Classifier centers are **training-only** state: `extract`, `cluster`, and the
  default downstream workflow never read them, and morphology metadata never
  enters training.
- **Raw CLS stays the comparison target.** The loss acts on the fine-tune head
  while the default `extract` vector is the backbone's raw CLS embedding, so a
  lower training loss does not by itself prove better distances. Hold
  `--freeze-ratio`, the backbone and metric-head learning rates, the epoch
  budget, augmentation, the training manifest, batch size, and seed fixed
  across modes. An **open-set** comparison calibrates each loss on held-out
  known species and applies it without retuning to unseen species.
- First-round exploratory settings are SupCon temperature `0.07`, K `2`,
  cosine-distance cap `0.5`, and compact weight `0.1`. They are starting values,
  not validated optima; there is no first-round parameter grid or benchmark
  runner.
- `supcon` skips a batch with no valid positive anchor or no different-species
  pair, reports the skipped batches, and fails the run when a whole epoch is
  unusable instead of saving a checkpoint trained on an empty signal.
- New v0.8.0 checkpoints record the loss name and its effective settings, the
  seed, the source-checkpoint SHA-256 values, `train_manifest_sha256`, the
  optimizer layout, and the prototype weight-decay rule. New v0.8.0 ArcFace
  runs set zero weight decay on the L2-normalized prototypes where v0.7.x
  applied the requested decay (default `1e-4`). Because the forward pass
  normalizes the prototypes, that decay only rescaled their norm, which the
  loss never observes; at the default `--backbone-learning-rate 1e-4` and
  `--weight-decay 1e-4` it is below float32 resolution, so results are
  numerically identical to v0.7.x. A larger learning-rate x weight-decay
  product does change the raw prototype norm, so cross-version checkpoints are
  not guaranteed to be loss-only controlled comparisons. A legacy `--resume`
  keeps its saved optimizer semantics, and resuming an SSL or classifier-free
  initialization checkpoint is rejected.
- `logs/loss_diagnostics.finetune.csv` holds one row per completed epoch
  (usable and skipped batches, valid anchors, margin-satisfied fraction, compact
  hinge activation and penalty, per-class/per-center assignment counts, and
  center-direction cosine). `logs/batch_ids.finetune.jsonl` is written only
  with `--trace-batch-ids`.
- `logs/instant_metrics.finetune.csv` keeps `loss` as the **total** and adds
  `loss_main` and `loss_compact` directly after it. The split columns are filled
  only in `subcenter-arcface-compact` mode with a non-zero `--compact-weight`;
  every other mode leaves them empty rather than writing a fabricated zero.
  Rows written before this change are migrated in place on the next append, with
  the two new cells left empty; `logs/metrics.finetune.csv` (embedding metrics)
  carries the combined training/evaluation summary rows described above. `logs/training_curves_finetune.pdf` draws the same three series in
  the loss panel: total always, main/compact only when those cells carry values.

Augmentation and orientation policy follow the shared [training augmentation contract](training-augmentation.md).

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

## Version Notes

- **v0.9.0** — `--pseudo-label-from` adds one automatic known-class pseudo-label round; `--long-tail` selects the long-tail strategy.
- **v0.8.0** — `--loss` selects `arcface` (default), `supcon`, `subcenter-arcface`, or `subcenter-arcface-compact`, with per-mode parameters and loss diagnostics.
