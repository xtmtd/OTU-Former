# otuformer pretrain

[English](pretrain.md) | [中文](pretrain.cn.md)

## Purpose

Self-supervised contrastive pre-training using a DINO/iBOT-style teacher-student ViT. It trains a student-teacher backbone on global and local crops with a patch-level objective, and requires no labels. The resulting checkpoints initialize `finetune`, or can be passed to `extract` directly.

## Examples

```bash
otuformer pretrain \
    --input-images-dir ./images \
    --out-dir runs/pretrain
```

```bash
otuformer pretrain --train-data images_union.csv --input-images-dir ./images \
    --out-dir runs/pretrain --resume runs/pretrain/SSL_latest.pth --max-epochs 100
```

```bash
# Basic usage
otuformer pretrain \
    --augmentation global-barcode \
    --input-images-dir ./images \
    --out-dir runs/pretrain

# Use CSV to specify training subset
otuformer pretrain \
    --train-data images.csv \
    --input-images-dir ./images \
    --out-dir runs/pretrain

# Custom model and training parameters
otuformer pretrain \
    --input-images-dir ./images \
    --model-name vit_small_patch16_224 \
    --max-epochs 100 \
    --learning-rate 1e-3 \
    --batch-size 64 \
    --out-dir runs/pretrain
```

## Parameters

### Input and identity

### `--train-data`

- **Purpose:** Optional CSV with an 'image' column (paths relative to --input-images-dir). If omitted, all images under --input-images-dir are used recursively. `image` values are text identities: a bare `0001` stays `0001`.

- **Type / default / values:** `Path`; default `none`.


### `--input-images-dir`

- **Purpose:** Root image directory.

- **Type / default / values:** `Path`; required.

### Feature source

### `--init-checkpoint`

- **Purpose:** Start a NEW run from a recognized OTU SSL checkpoint, transferring only the selected backbone branch. Mutually exclusive with --resume; heads, optimizer, schedules and history all start fresh, and the source file is hashed but never modified.

- **Type / default / values:** `str`; default `none` (omitted).


### `--init-source`

- **Purpose:** Branch to transfer from --init-checkpoint: teacher (EMA) or student. The selected branch must exist; the other is never substituted. The chosen branch, file digest and source identity are recorded in `config.pretrain_initialization` and persist on later resumes without reopening the file.

- **Type / default / values:** `str`; default `teacher`. Values: teacher / student.

### Model

### `--model-name`

- **Purpose:** timm backbone name used for student/teacher encoders.

- **Type / default / values:** `str`; default `vit_tiny_patch16_224`.


### `--register-tokens`

- **Purpose:** Register tokens for an eligible single-CLS timm VisionTransformer: 'none' (default), '0' or '4'. 'none' keeps the backbone's own architecture (no registers on a plain ViT, or a native-register model's own count) and is recorded as null in the saved args. An explicit '0' is not the same as 'none': it is rejected on a CLS-free backbone. Explicit values are rejected on native-register backbones.

- **Type / default / values:** `str`; default `none`. Values: none / 0 / 4.


### `--out-dim`

- **Purpose:** SSL projector output dimension D. In relational it is the projection width; in DINO it is the bottleneck width that `--use-projector-output` extracts, never the prototype count K.

The DINO prototype layer is training-only: `--use-projector-output` returns the normalized D-dimensional bottleneck, and the K-dimensional logits are never an extraction output.

Key, target mechanism and KoLeo weight are recorded effective settings. On `--resume` they are inherited when omitted and must match when supplied explicitly; switching EMA/Sinkhorn-Knopp or the KoLeo weight mid-run is rejected, and relational resume keeps the requested dimension instead of inheriting the saved one.

- **Type / default / values:** `int`; default `256`.

### CLS objective

### `--ssl-method`

- **Purpose:** CLS objective for global-to-global and local-to-global pairs: relational (default; weak teacher targets, cross/full pairing) or dino (prototype distillation). Not a complete training recipe. Select --patch-loss independently; both share the encoder and teacher temperature (ibot). On --resume, omit to inherit; switching methods is rejected. The methods are mutually exclusive: a DINO run keeps the two global views and no relational center update, and the `--relational-teacher-views`, `--relational-center-source` and `--relational-pairing` selectors are rejected under `--ssl-method dino`.

- **Type / default / values:** `str`; default `relational`. Values: relational / dino.


### `--lambda-local`

- **Purpose:** Weight for local-crop SSL loss term.

- **Type / default / values:** `float`; default `1.5`.

### Relational targets

### `--relational-teacher-views`

- **Purpose:** Teacher images used for relational target features: weak or ordinary. Effective default for a new run: weak. Omit to inherit the saved value on --resume.

- **Type / default / values:** `str`; default `none` (`null`); effective new-run default `weak`.


### `--relational-center-source`

- **Purpose:** Teacher feature population that updates the running CLS center: weak or ordinary. Omit to inherit the saved value on --resume; a new run defaults to the teacher-view source, and ordinary teacher views require an ordinary center.

- **Type / default / values:** `str`; default `none` (`null`); effective new-run default: the teacher-view source.


### `--relational-pairing`

- **Purpose:** Relational global pairs: cross (A-to-B and B-to-A; new-run default) or full (all four). On --resume, omit to inherit. Replaces the removed disable-cross-view-loss switch.

- **Type / default / values:** `str`; default `none` (`null`); effective new-run default `cross`.


### `--relational-queue-size`

- **Purpose:** Optional relational FIFO capacity, a count of image records (minimum 0). Omit for a new run to keep the batch-only loss; a positive integer keeps the current batch candidates and adds that many recent teacher observations. On --resume, omit to inherit the saved capacity (a checkpoint without queue state stays disabled), and pass the recorded value to confirm it; any other value is rejected. Relational-only: rejected with --ssl-method dino. Enabled runs hash the whole selected dataset before any probe, require one CSV row per in-root image identity, and need a queue-capable version for training resume.

The capacity is fixed for the run: no `auto` mode, no dataset-derived default, no resizing, no age cutoff and no confidence weighting. The current batch, including the aligned-image candidate, always stays first, and every relation has `B + E` candidate columns instead of `B`.

The selection is identity-checked with a SHA-256 manifest digest, so renaming, reordering, adding or removing rows, or changing image bytes invalidates an enabled resume while relocating the image root does not. History is kept across epochs, and paired slot storage is about `2 * M * D * 4` bytes at occupancy `M`.

- **Type / default / values:** `int`; default `none` (`null`); effective new-run default `0` (disabled).

### DINO targets

### `--dino-prototypes`

- **Purpose:** Prototype dictionary size K for --ssl-method dino: any integer >= 2, default 64. Independent of --ibot-prototypes (default 512) and never inferred from image, species or OTU counts; prototype indices are not OTUs. DINO-only: rejected under relational. Not applicable to other methods.

K much larger than 2B is valid, but assignment memory grows with K x 2B and prototype storage with K x D; no automatic memory budget exists. A prototype index is not a species, an anatomical part or an OTU. Explicit use under relational is rejected, including an explicit default value, while an omitted value has no effect there.

- **Type / default / values:** `int`; default `64`. Values: integer >= 2.


### `--dino-centering`

- **Purpose:** DINO teacher-target mechanism: 'ema' (default; exponential moving average center) or 'sinkhorn-knopp' (three fixed iterations of balanced assignment over both teacher global crops, no EMA CLS center). These are alternatives, never two stacked operations. DINO-only and not switchable on resume.

Sinkhorn-Knopp balances soft prototype usage, not species frequencies, and small or homogeneous batches provide limited assignment evidence: uniform identical predictions can look balanced. This option never changes the independent iBOT patch target.

- **Type / default / values:** `str`; default `ema`. Values: ema / sinkhorn-knopp.

### Shared regularization

### `--koleo-weight`

- **Purpose:** Shared relational/DINO KoLeo weight on normalized backbone CLS; finite and >= 0. Default 0 skips neighbor search; batches < 2 skip KoLeo. Experimental: also repels same-species/near-duplicate samples; repeats can dominate. On --resume, omit to inherit; changing the weight requires a new run.

The regularizer applies to both pretrain methods and is chosen independently of `--ssl-method` and `--patch-loss`; it is not a fine-tune feature. It retires the `patch_loss_fraction_of_total` column for the whole run once it is positive, because a signed contribution does not have an ordinary positive loss fraction. A checkpoint records the weight and the three epsilon constants as one four-key bundle: relational writes none of them at weight 0 (absence is its canonical "disabled" encoding, so older readers still accept the file) and all four at a positive weight, while DINO always records all four. Resuming a relational checkpoint that carries no bundle cannot enable KoLeo; start a new run.

- **Type / default / values:** `float`; default `0.0`. Values: finite value >= 0.

### Patch objectives

### `--coordinate-weight`

- **Purpose:** Weight for the cross-view Coordinate consistency term. 0 (default) disables it. Finite and non-negative; fixed for the whole run. A positive weight enables the dense objectives, which add to (never replace) the selected --patch-loss mode. Under the hood it is an ordinary unmasked patch-to-patch `1 - cos` term between mapped view positions plus the dense geometry handoff. Changing the weight on `--resume` is rejected because the recipe identity includes it. Calibrate it against gradient pressure rather than loss magnitude — see "Choosing weights for the dense objectives" under Notes.

- **Type / default / values:** `float`; default `0.0`.


### `--dense-query-points`

- **Purpose:** Upper bound on correspondence query points per image and ordered view pair (1..49). A view with fewer eligible centres uses all of them and consumes no sampling draw, so this is a cap rather than a fixed count. Applies when either `--coordinate-weight` or `--ranking-weight` is positive, including ranking-only runs; an explicit value when both weights are zero is rejected.

- **Type / default / values:** `int`; default `49`. Values: 1.49.


### `--ranking-weight`

- **Purpose:** Weight for the NeCo-style neighbour-ranking term. 0 (default) disables it and imports no optional package. A positive weight enables the ranking objective, which adds to (never replaces) the selected --patch-loss mode and needs the qualified 'ranking' extra. The sorter, its source digests and the reference cap are recorded in the checkpoint, so resume fails if the installed implementation no longer matches. Its measured gradient pressure is much larger than its loss ratio suggests; see "Choosing weights for the dense objectives" under Notes.

- **Type / default / values:** `float`; default `0.0`.


### `--ranking-reference-points`

- **Purpose:** Reference-list size per sample for the ranking objective (2..49). Part of the saved recipe identity, so changing it requires a new run. A sample whose valid pool is smaller than this uses the whole pool and consumes no draw; a pool below two entries makes ranking unavailable for that sample without affecting Coordinate.

- **Type / default / values:** `int`; default `16`. Values: 2.49.


### `--patch-loss`

- **Purpose:** Patch objective: none; consistency (default; visible same-position cosine regression, no input masking); masked-feature (masked input, teacher feature targets chosen by --patch-target-preset, the four trailing blocks by default); or ibot (experimental prototype prediction). Select --ssl-method independently; both share the encoder and teacher temperature (ibot).

- **Type / default / values:** `str`; default `consistency`. Values: none / consistency / masked-feature / ibot.


### `--patch-target-preset`

- **Purpose:** Ordered teacher block sources for masked-feature/ibot: last, last4 (four trailing blocks) or distributed4 (four evenly spaced blocks). Omitted defaults to last4 for masked-feature and last for ibot. Not applicable to none/consistency. `last` is the final complete block (one source, so no mean and no intermediate capture), `last4` the four trailing blocks, and `distributed4` the four blocks at the one-based layers `(k*D+3)//4` for `k = 1..4` of a `D`-block backbone, so `blocks.2, blocks.5, blocks.8, blocks.11` at depth 12. `last4` and `distributed4` need at least four blocks. On `--resume`, omit the option to inherit the saved selection: a record written before this option keeps `last4` for `masked-feature` (`patch_target_layers: 4`) and `last` for `ibot`, and asking for a different preset there starts a conflict instead of changing the recipe. The resolved preset and its ordered block paths are saved in the checkpoint config. The historical `patch_target_layers` marker is written as `4` only for the four-trailing-block recipe (`last4` with masked-feature) and is `null` for every other selection, including `distributed4` and `last`.

- **Type / default / values:** `str`; default unset (resolved per objective). Values: last / last4 / distributed4.


### `--masking-strategy`

- **Purpose:** Masking geometry for masked-feature/ibot only. 'random' samples independent patch positions; 'blockwise' merges bounded rectangular regions; 'hybrid' takes half blockwise and half random positions. Not applicable to none/consistency; the exact geometry limits are documented in this document.

- **Type / default / values:** `str`; default `random`. Values: random / blockwise / hybrid.


### `--mask-ratio`

- **Purpose:** 'auto' or a float in (0, 1). Fraction of patch positions used by the selected patch objective. A new run resolves 'auto' to 0.30 (v0.6.x used a 0.50 default). Used as the visible same-position share for consistency and as the masked student-input fraction for masked-feature/ibot. `auto` or a float in (0, 1). `auto` resolves to 0.30 for a new run (v0.6.x used 0.50); a legacy resume keeps its recorded value (0.50 when absent)

- **Type / default / values:** `str`; default `auto`. Values: auto, or a float in (0, 1).


### `--ibot-prototypes`

- **Purpose:** Prototype dictionary size for the experimental ibot mode: any integer >= 2, default 512. Larger dictionaries suit larger datasets (for example 4096 or 16384); powers of two are a convenient habit, not a requirement. Not applicable to other patch modes.

- **Type / default / values:** `int`; default `512`.


### `--lambda-mask`

- **Purpose:** Weight for the patch-loss term. ibot's cross-entropy is on a different scale from the cosine patch losses, so lower it (for example 0.25-0.5) when using --patch-loss ibot.

- **Type / default / values:** `float`; default `1.0`.

### Optimization

### `--max-epochs`

- **Purpose:** Total SSL pretraining epochs.

- **Type / default / values:** `int`; default `50`.


### `--learning-rate`

- **Purpose:** Base student learning rate; --lr-schedule builds the per-update trajectory from it.
- **Aliases:** `--lr`

- **Type / default / values:** `float`; default `0.0005`.


### `--weight-decay`### `--weight-decay`

- **Purpose:** AdamW weight decay coefficient.

- **Type / default / values:** `float`; default `0.05`.


### `--no-norm-bias-weight-decay`

- **Purpose:** Skip weight decay for biases and normalization affine parameters. Omitted keeps the historical uniform `--weight-decay` on every trainable parameter. Applies to both SSL methods and keeps one joint gradient-norm clipping. Omit to inherit the saved policy on `--resume`; a different requested `--weight-decay` is not applied, and a changed policy is rejected.

Recognized normalization modules are LayerNorm, GroupNorm, BatchNorm, InstanceNorm and RMSNorm where available. Tokens, generic scales and the DINO prototype direction keep decay; the coefficient, the LR and EMA schedules and the clipping threshold are unchanged.

- **Type / default / values:** `bool`; default `false`.


### `--warmup-epochs`

- **Purpose:** Warmup length in epochs before the cosine decay; finite, non-negative and fractional, warmup-cosine only. Omitted resolves to 3 for warmup-cosine and 0 for constant; explicit 0 disables warmup. Converted as floor(warmup_epochs x updates per epoch), so a very small value may warm up for zero updates. An explicit nonzero value is rejected with --lr-schedule constant; a resumed run keeps its saved warmup.

- **Type / default / values:** `float`; parser default `3`; effective default `3` with warmup-cosine and `0` with constant.

- **Constraints / effects:** The converted warmup is capped by the planned update horizon, and a resume replays the saved warmup update count instead of recomputing it; an explicit conflicting warmup is rejected. Momentum and teacher-temperature schedules are unaffected.


### `--lr-schedule`

- **Purpose:** Learning-rate schedule: warmup-cosine (default) or constant. warmup-cosine keeps the historical 0.1x linear warmup and discrete cosine decay to 0.01x; constant holds --learning-rate. Only the student LR changes; momentum and teacher-temperature schedules are unchanged. A resumed run keeps its saved mode.

- **Type / default / values:** `str`; default `warmup-cosine`. Values: warmup-cosine / constant.

- **Constraints / effects:** An explicit schedule switch, or unknown and contradictory saved schedule metadata, fails before any output is written.


### `--teacher-momentum`

- **Purpose:** Initial EMA momentum.

- **Type / default / values:** `float`; default `0.995`.


### `--teacher-momentum-end`

- **Purpose:** Final EMA momentum.

- **Type / default / values:** `float`; default `0.999`.


### `--student-temp`

- **Purpose:** Student temperature.

- **Type / default / values:** `float`; default `0.1`.


### `--teacher-temp-start`

- **Purpose:** Initial teacher temperature. Effective default for a new run: 0.08. Omit to inherit the saved value on --resume. Shared by the global and local relational losses and by ibot target sharpening.

- **Type / default / values:** `float`; default `none` (`null`); effective new-run default `0.08`.


### `--teacher-temp-end`

- **Purpose:** Final teacher temperature. Effective default for a new run: 0.11. Omit to inherit the saved value on --resume.

- **Type / default / values:** `float`; default `none` (`null`); effective new-run default `0.11`.


### `--teacher-temp-warmup-ratio`

- **Purpose:** Fraction of the planned steps spent ramping the teacher temperature from start to end, in the closed range [0, 1]. 0 disables the ramp and 1 leaves no plateau. Omit to inherit the saved value on --resume.

- **Type / default / values:** `float`; default `0.7`.

### Augmentation

### `--augmentation`

- **Purpose:** Augmentation profile: global-barcode, color-robust, or legacy. Default for a new run: global-barcode. Omit to inherit the saved profile on --resume. color-robust may suppress diagnostic color, pattern, or metallic sheen; legacy reproduces 0.2.1 and keeps its historical transforms.

- **Type / default / values:** `str`; default `none`. Values: global-barcode / color-robust / legacy.


### `--orientation-policy`

- **Purpose:** Orientation policy for every global and local view: invariant or sensitive. Default for a new run: sensitive. Omit to inherit the saved policy on --resume. Orientation policy for every global and local view (no transform effect for `legacy`): `sensitive` (new-run default; rotation `[-15°, 15°]`, no horizontal reflection) or `invariant` (opt-in broad rotation and reflection); omit to inherit the saved policy on `--resume`

- **Type / default / values:** `str`; default `none`. Values: invariant / sensitive.


### `--global-crop-size`

- **Purpose:** Global crop resolution. 'auto' resolves to the backbone's native input size on a new run, or the checkpoint's recorded size on --resume. Common examples: 224, 384, 448 (e.g. 518 for patch-14 models).

- **Type / default / values:** `str`; default `auto`. Values: auto, or an integer (common: 224 / 384 / 448; 518 patch-14 only).


### `--local-crop-size`

- **Purpose:** Local crop resolution. Omit to use 96 for a new run or inherit the checkpoint value on --resume. Must be divisible by the backbone patch size (e.g. 98 or 112 for patch-14 models).

- **Type / default / values:** `int`; default `none`. Values: an integer divisible by the patch size.


### `--local-crops`

- **Purpose:** Number of local crops. Omit to use 6 for a new run or inherit the checkpoint value on --resume.

- **Type / default / values:** `int`; default `none`.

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

- **Purpose:** CSV with an 'image' column and optional 'label' for periodic embedding metrics/UMAP. Without labels, only UMAP is generated. If omitted, --train-data is reused when available.

- **Type / default / values:** `Path`; default `none`.


### `--extract-size`

- **Purpose:** Image size for periodic metrics/UMAP embedding extraction. 'auto' uses the model's img_size. Common examples: 224, 384, 448 (e.g. 518 for patch-14 models).

- **Type / default / values:** `str`; default `auto`. Values: auto, or an integer (common: 224 / 384 / 448; 518 patch-14 only).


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
terminal `epoch_complete` summary, but `logs/metrics.pretrain.csv` receives a
combined training plus embedding row only at a successful periodic evaluation
save; no per-epoch placeholder rows are written. `--disable-embedding-metrics`
also skips embedding evaluation, periodic UMAP and manifest preparation, leaving
the metrics CSV header-only.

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

- **Purpose:** Disable periodic embedding metrics + UMAP generation during pretraining to reduce runtime overhead.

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

- **Applies to:** `pretrain`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/pretrain`.


### `--resume`

- **Purpose:** Checkpoint path for resuming interrupted pretraining. The same output directory and the recorded data/settings are required: a changed or missing snapshot is rejected instead of partially restored, and omitted settings inherit the saved values.

- **Type / default / values:** `str`; default `none`.
- **Constraints / effects:** Recovery is rejected when the snapshot identity, the required inputs or the immutable fit settings do not match; a larger epoch target, a changed save interval, or branching into a new output directory remain allowed.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory after preflight. Execution failures leave partial output in place; it cannot be combined with --resume.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--input-images-dir` is the image root; optional `--train-data` is a CSV with an `image` column whose paths are relative to that root. Without `--train-data`, every image under the root is used, and images without a label get a synthetic `NA_<index>` label. `--visualize-data` is an optional separate CSV for periodic metrics and UMAP.

## Outputs

- `logs/pretrain.log` — Run log
- `SSL_latest.pth`, `SSL_epoch_*.pth` — Model checkpoints, written to `--out-dir` (there is no `checkpoints/` subdirectory and no `SSL_best.pth`)
- `logs/metrics.pretrain.csv` — Periodic embedding metrics combined with the completed-epoch training summary at each evaluation save
- `logs/instant_metrics.pretrain.csv` — Per-iteration training metrics
- `logs/training_curves_pretrain.pdf` — Training-curve plot
- `logs/umap.train.epoch_<N>.pdf` — Periodic UMAP plots (when not disabled)

### Instant pretrain metrics

`logs/instant_metrics.pretrain.csv` carries the constant-per-run `ssl_method`, `dino_centering` and `koleo_weight` settings plus the CLS diagnostics, weighted component losses and KoLeo status/counts; its sampled step meaning is unchanged. `logs/metrics.pretrain.csv` keeps its embedding columns and appends training fields (`total_epochs`, `optimizer_update`, `train_loss`, `elapsed_seconds`, and semantic optimizer LR columns: `lr` for one optimizer group or `decay_lr`/`no_decay_lr` for a weight-decay split). One row is written at each successful evaluation save (default every `--save-every-epochs`, plus the final epoch), combining that epoch's embedding metrics with its training summary; there are no per-epoch placeholder rows and no monitor/best columns. `train_loss` is the mean over successfully applied optimizer objectives, not a mean of sampled step rows. Each completed epoch still logs a terminal `epoch_complete` line with the objective, epoch-average `global_loss`/`local_loss`/`mask_loss` (matching the progress-bar components), the final progress-bar cosine similarity (`cos`, relational-only) and teacher EMA momentum (`mom`), semantic LR values and elapsed time; pretrain has no monitor/best fields, so those fields are omitted instead of printed as `n/a`. Pretrain has no best selector; its curve labels the final completed epoch as final/latest and uses full-epoch history for the objective/LR panels. Existing recognized headers migrate while preserving historical cells, mapping old optimizer-group columns to the semantic LR names. On resume, curves show only rows appended by the current invocation and its full-epoch summaries. Existing CSV rows lack durable checkpoint-branch provenance, so prior curves are conservatively omitted with a warning, even for an ordinary sequential resume; raw CSV history is retained unchanged. Missing history is not fabricated from sampled instant rows.

- Blank `ssl_method` on a migrated row means unknown/unrecorded, not "relational": the resumed invocation is never backfilled into historical rows.
- Under a recorded method, a blank inactive setting is N/A (for example `dino_centering` under relational), and the JSON form records `null`, never an observed zero. `koleo_weight` is shared, so every new row records it numerically, including `0`; the KoLeo loss cells stay blank while the regularizer is disabled.
- `teacher_center_norm` and `cosine_similarity` remain relational-only; DINO records `cls_center_norm` (EMA only) and shows `COS=N/A`, while the startup `[Info] Initial cosine similarity` line is still printed for DINO.
- `global_loss_weighted` intentionally equals `global_loss` because there is no global weight, while `local_loss_weighted` includes `lambda_local`.
- `cls_prototype_perplexity` describes the teacher assignment marginals only: Sinkhorn-Knopp partly imposes balance and uniform identical predictions can look balanced, so it is not proof against collapse or evidence of learned morphology.

KoLeo values are signed, so its contribution does not have an ordinary positive loss fraction; once `koleo_weight > 0` the legacy `patch_loss_fraction_of_total` column is recorded as N/A for the whole run, including batches that skip KoLeo as too small. With KoLeo disabled the historical positive-fraction meaning is preserved.

KoLeo statuses are `active`, `disabled` and `skipped` for both methods. A default relational run now writes `koleo_weight=0` with status `disabled` where older rows wrote a blank weight and `not-applicable`; that is an intentional reporting change and historical rows are never rewritten or backfilled. It changes no training numerics and adds no checkpoint keys at weight zero.

A resumed instant-metrics file can contain historical blank-identity rows next to current labeled rows; the CSV retains both, while resumed plots use only the current invocation. External merged analysis must retain those unknown groups (for example `dropna=False`) instead of inferring them, and loss magnitudes are not comparable across methods or target choices as if they measured the same objective.

Older OTU-Former versions may ignore DINO identity and objective state and resume a DINO checkpoint as relational through permissive loading. Resume DINO only with a version that explicitly supports this format; the new loader cannot protect a file opened by older software.

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

## Notes

**Dense objective weights (Coordinate / NeCo-style ranking).** `--coordinate-weight` and
`--ranking-weight` are additive terms on their own scales, so a weight that looks small
can still dominate. **Calibrate on the gradient pressure, not on the loss ratio.** The
loss ratio is a weak proxy: on the measured run below, the
weighted Coordinate loss was only ~6–7% of the existing loss while its gradient took
~9% of the backbone gradient norm, and the weighted ranking loss was ~26% of the
existing loss while its gradient took ~8.5%. Loss magnitude and gradient pressure are
not interchangeable, and neither of them tells you whether the objective helps.

How to measure it yourself: run a short pilot, and compare the gradient norm of the
backbone parameters from each dense term against the gradient norm from the existing
losses, before joint clipping. The normal log does **not** carry that split — cached
scalars cannot be decomposed into per-objective gradients — so it needs a deliberate
diagnostic pass, kept out of production logging.

Measured candidate settings, from a deliberately conservative calibration target of
roughly 8–10% median individual backbone gradient pressure:

| Term | Weight | Median weighted gradient fraction | Weighted loss fraction of existing loss |
| --- | --- | --- | --- |
| `--coordinate-weight` | 1.0 | 9.2% | 6.3–7.0% |
| `--ranking-weight` | 0.5 | 8.5% | 25.4–26.2% |

Those settings are a **bounded candidate, not a recommended default and not an
optimum**: they were frozen before the spatial evaluation, so they are not tuned
against the downstream result. At those weights the observed raw values were
`dense_coordinate_loss_raw` 0.24–0.33 and `dense_ranking_loss_raw` 2.32–2.63 over 21
steps, with `dense_min_rho` 0.65–0.71, `dense_min_norm` 21–38,
`dense_ranking_min_probability` 2.8e-5–2.4e-4 and zero reference shortages.

In current logs, Coordinate `dense_min_norm` is the minimum across selected raw
student-centre norms, raw teacher contributor norms with positive interpolation weight,
and interpolated teacher mixture norms before L2, over contributing rows/pairs. A missing
Coordinate population leaves the cell blank. Ranking projected-space norms use their
own columns. This definition describes current logging; the historical values above
remain bound to their recorded source. Current production throughput has not been
remeasured after the guard changes.

Bound to one measurement, not to "current code". Identity of that measurement:

- **Code**: git HEAD `edf95b4` with the working tree recorded as a 227-file SHA-256
  manifest at measurement time. Numeric modules:
  `dense_geometry.py 07e741cb`, `dense_objective.py 548940aa`,
  `neighbor_ranking.py a66d247f`, `pretrain_loop.py 7bc034d8`,
  `pretrain_recipe.py 03dd64da`, `dense_recipe.py abe20155`,
  `cli/pretrain.py 6403eebac` (first 8 hex of each digest).
- **Data**: `examples/Epidorcus/figs.csv`, SHA-256 `60c56316…`, 230 rows over two
  labels (`Epidorcus_gracilis`, `Epidorcus_tonkinensis`); per-image digests were
  recorded beside the run.
- **Starting weights**: `runs/pretrain/SSL_latest.pth`, SHA-256 `4f4bc3fb…`,
  epoch 49 / iteration 350, `--init-source teacher`.
- **Environment**: torch 2.12.1, MPS, seed 42, 3 epochs / 21 steps, warmup 1,
  `--patch-loss consistency`, `--augmentation global-barcode`,
  `--orientation-policy sensitive`, `--batch-size 32`, 224 px globals, 96 px locals,
  6 local crops, `--dense-query-points 49`, `--ranking-reference-points 16`.
  The exact argv is recorded in the run's `*_invocation.json`.

The **configuration** can be re-run with the command below. It is the joint case
(`1.0` + `0.5`); the Coordinate-only and ranking-only cases differ only in the two
weights:

```bash
otuformer pretrain --train-data examples/Epidorcus/figs.csv \
  --input-images-dir examples/Epidorcus/images --out-dir runs/<your-run> \
  --init-checkpoint runs/pretrain/SSL_latest.pth --init-source teacher \
  --max-epochs 3 --warmup-epochs 1 --patch-loss consistency --batch-size 32 \
  --global-crop-size 224 --local-crop-size 96 --local-crops 6 \
  --augmentation global-barcode --orientation-policy sensitive --seed 42 \
  --device mps --num-workers 4 --cpus 12 --log-every-n-steps 1 \
  --save-every-epochs 3 --keep-last-checkpoints 1 --disable-embedding-metrics \
  --coordinate-weight 1.0 --ranking-weight 0.5 \
  --dense-query-points 49 --ranking-reference-points 16
```

Two limits of that command:

- It reproduces the **configuration**, not the controlled comparison. The original
  experiment isolated the ranking-head initialization with a forked RNG
  (`fork_rng`) so all four cases shared one paired augmentation stream. A plain CLI
  run initializes the head from the live global RNG, so the four cases no longer share
  a byte-identical first batch under the same seed. Reproducing the paired comparison
  needs the experiment driver, not this command.
- The numbers are per-run measurements, not an expectation: the same command on
  another machine/device will differ in timing and may differ slightly in numerics.

The manifest, invocations, per-step CSV/PDF and calibration artifacts are local
runtime products (`runs/` is not shipped). After the measurement the validation and
reporting files changed (strict-recovery checks, the status vocabulary and the PDF
panels); those do not alter the dense objective numerics, but any change to
`dense_geometry.py`, `dense_objective.py` or `neighbor_ranking.py` — or to the caps,
backbone, batch shape or augmentation — invalidates the table and requires a re-measure.

**Check the cost before scaling.** In that same instrumented run, 21 steps took about
18 s for the baseline but 277 s for Coordinate, 424 s for ranking and 477 s for joint —
roughly a 16x/24x/27x step-time increase, which is dominated by the dense path rather
than by the sorter alone. Resolve the dense-path bottleneck before planning a
production-length run, and measure the intended shape rather than extrapolating from
this one.

An enabled run logs `dense_coordinate_loss_raw`, `dense_coordinate_loss_weighted`,
`dense_ranking_loss_raw` and `dense_ranking_loss_weighted` beside `global_loss` in
`logs/instant_metrics.pretrain.csv`, and renders the extra diagnostics page into
`logs/training_curves_pretrain.pdf`. Those surfaces show the dense terms' own scale;
they do not give the per-objective gradient split described above.

**Patch-level objectives (v0.7.0).** `--patch-loss` selects the patch objective:

| `--patch-loss` | Student input | Objective |
|---|---|---|
| `none` | unmasked | no patch objective |
| `consistency` (default) | unmasked | normalized cosine regression at selected visible same-position patches |
| `masked-feature` | masked | continuous masked feature prediction |
| `ibot` (experimental) | masked | prototype-distribution prediction |

`consistency` selects fully visible patch positions, so it is **masked-position
patch consistency**, not masked image modeling: the student still observes every
selected pixel. `masked-feature` (continuous masked feature prediction) and
`ibot` (experimental) replace the selected student patch
embeddings with a learnable mask token before positional encoding, so the
student never sees the selected content while its position is preserved. The
teacher target for masked-feature is the L2-normalized mean of the teacher's
blocks selected by `--patch-target-preset` (the final four by default; with
`last` there is one source, so the mean is that source itself). iBOT
predicts the teacher's centered prototype
distribution
(`--ibot-prototypes`, default 512; any integer >= 2, with larger dictionaries
for larger datasets) with moving-average centering.
`masked-feature` and `ibot` are mutually exclusive and are never combined.

`--masking-strategy` chooses the real-masking geometry for `masked-feature` and
`ibot`; it has no effect for `none` or `consistency`:

- `random` (default) — `round(ratio * N)` unique patch positions, sampled
  independently per sample and per global view.
- `blockwise` — two to four rectangle proposals per round, merged on overlap. A
  legal rectangle has sides of at least two patches, an aspect ratio within
  `[0.5, 2.0]`, and an area of at most `floor(0.20 * N)` patches. Overlap is
  counted once, and the result is trimmed or random-filled to exactly
  `round(ratio * N)` positions. A grid where no legal rectangle fits (for
  example `4 x 4`, whose maximum block area is 3 while a `2 x 2` block needs 4)
  fails before the training loop instead of silently degrading to `random`.
- `hybrid` — exactly `floor(target / 2)` blockwise positions, then random fill
  to the target count.

Every strategy clamps the count to at least one masked and at least one visible
patch.

`--lambda-mask` (default `1.0`) weights the patch loss. iBOT's cross-entropy is
on a different scale from the cosine patch losses, so `--patch-loss ibot` often
needs a lower value (for example `0.25`-`0.5`). Loss values are not comparable
across patch modes.

**Migration notice: `--mask-ratio` now defaults to `auto` and a new run resolves
it to 0.30, where v0.6.x used a 0.50 default.** Resuming a legacy checkpoint
keeps its recorded ratio (0.50 when absent) and cannot switch to
`masked-feature` or `ibot`. For `consistency`, `--mask-ratio` is the visible
same-position share; for `masked-feature`/`ibot` it is the masked student-input
fraction. Explicitly passing an option that the selected mode does not use is
rejected rather than ignored.

**Optional register tokens (v0.10.0).** `--register-tokens` accepts `none` (the default), `0` or `4`
for an eligible single-CLS timm `VisionTransformer`. `4` adds four trainable
registers and migrates the one-CLS pretrained backbone: the register token keeps
its native initialization while every CLS/patch/block weight and position is
preserved. `none` keeps the backbone's own architecture, so a native-register
model keeps its own count; an explicit value on a native-register or CLS-free
backbone is rejected, and DINOv3/Eva backbones are not supported by this option.
Registers are never image patches: `patch-topk`, `attention-pool` extraction,
CAM reshape, and the patch objective all skip every prefix token
(`backbone.num_prefix_tokens`). New attention-pool checkpoints record their patch
policy (`num_prefix_tokens`, `register_tokens`, `prefix_excluded`,
`attention_pooling_type`) and are saved to a policy-tagged sibling, so a pool
trained on a different patch set is never silently reused. ONNX export also
compares CPU FP32 PyTorch against CPU ONNX Runtime on the same input
(`atol=1e-4`, `rtol=1e-3`) and records `validation_status`, `max_abs_diff`, and
the register count in `export_report.json`. A fine-tune run's register layout
is part of the v0.9.0 pseudo-label experiment identity, so finetune#2 must
initialize from a source with the same patch set.

Masked-feature and iBOT add one masked student forward per global view, so
student encoder work grows by roughly 1.65x at the default two-global/six-local
crop layout. Extraction, fine-tuning, CAM, and export are unchanged: the default
path is still the raw CLS token, they never load the training-only patch state,
and they never invoke the mask token, predictor, or iBOT heads. Pretraining and
pretraining resume support standard timm ViT backbones only. v0.7.0 resume is
strict: patch mode, resolved ratio, masking strategy, prototype count, and the
fixed target/center settings must match the checkpoint, and masked-feature/iBOT
checkpoints
must carry their `patch_objective` state. RNG state round-trips for v0.7.0
checkpoints; legacy checkpoints resume best-effort with a warning.

These objectives are self-supervised contextual feature prediction. They do not
by themselves establish anatomical part semantics or dense morphology
supervision, and v0.7.0 makes no dense-representation claim.

When `--visualize-data` has no `label` column, periodic supervised metrics are skipped and UMAP is still generated from the visualization embeddings.

Periodic evaluation is prepared once at startup from the configured manifest and
is not retried at later save epochs. If that preparation fails, the run warns
once and trains without periodic evaluation; repair the CSV or image paths and
start the next invocation (a `--resume` reads the manifest again).

To continue pretraining after adding images, create a CSV containing both old and
new images, keep the same `--out-dir`, pass the latest checkpoint to `--resume`,
and increase `--max-epochs`:

An extended run may use a larger union dataset. A same-plan resume requires the
original DataLoader length. Training on only newly added images is possible but
can forget previously learned data.

**Local-view resume inheritance.** On `--resume`, omitted `--local-crop-size` and `--local-crops` inherit the checkpoint's saved values; explicit conflicting values fail, and changing them requires a new run.

Compatibility is one-directional: this code resumes older checkpoints, but an older trainer reading a new checkpoint ignores `config.relational_target_config` and therefore does not restore the weak/cross recipe. Accepting the file is not evidence the recipe was preserved.

A same-plan resume after an interrupted extension rebuilds the teacher ramp from the rewritten plan length rather than the original one, so the step-wise schedule can differ even though endpoints and recipe are unchanged. Extending a run keeps the inherited final temperature without a new warmup.

**Relational target recipe.** A new run starts from a synchronized student/teacher pair and, by default, uses two independently sampled weak teacher globals for the relational target features, `cross`-only global pairing, and teacher temperatures `0.08` to `0.11`. Resumes restore the saved student/teacher pair without re-synchronizing and inherit the recorded recipe; a changed recipe requires a new run.

Three independent controls select the teacher images that build the targets (`--relational-teacher-views`), the teacher feature population that updates the running CLS center (`--relational-center-source`), and the global view pairs averaged in the loss (`--relational-pairing`). `--relational-teacher-views ordinary` requires `--relational-center-source ordinary`. Omitted values inherit the checkpoint recipe on `--resume`; explicit values that conflict with it fail.

The patch objective keeps the ordinary global views as inputs: at fixed teacher state, ordinary views and masks, the `--patch-loss consistency` and `--patch-loss masked-feature` targets are unchanged by the weak teacher views. That is input-path isolation, not an invariance guarantee — the extra weak crops consume from the same random stream and the shared backbone still updates, so whole training trajectories and patch losses differ. The teacher temperature is shared, so `--patch-loss ibot` target sharpening and the local relational loss follow it too. With weak views enabled and a patch objective active, a step runs four teacher forwards instead of two and one extra weak crop pair per sample, which raises training time and activation memory; `--relational-teacher-views ordinary` keeps the historical two. The `cosine_similarity` instant metric stays the ordinary student-A versus centered ordinary teacher-A cosine.

Staged evaluation: compare the historical target recipe against the combined new default first. The other four combinations are optional diagnostics, not automatic follow-up work; all six use the same synchronized initial encoder pair and therefore cannot measure the initialization change.

| Arm | Options |
| --- | --- |
| Historical target-recipe baseline | `--relational-teacher-views ordinary --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| Combined new recipe | `--relational-teacher-views weak --relational-pairing cross --teacher-temp-start 0.08 --teacher-temp-end 0.11` |
| Weak targets, ordinary center | `--relational-teacher-views weak --relational-center-source ordinary --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| Weak targets and weak center | `--relational-teacher-views weak --relational-center-source weak --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| Pairing only | `--relational-teacher-views ordinary --relational-pairing cross --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| Shared temperature only | `--relational-teacher-views ordinary --relational-pairing full --teacher-temp-start 0.08 --teacher-temp-end 0.11` |

The `0.001..100` band is acceptance policy for a fresh request, not a numerical guarantee and not a resume rule: a checkpoint may record a value outside it (for example `0.0009`), and that value is inherited, re-saved unchanged and accepted as an explicit matching request. What always applies is numerical safety — a positive finite endpoint whose float32 relation-reduction bound fits the run's effective batch. That per-run check can only be confirmed at execution.

Augmentation and orientation policy follow the shared [training augmentation contract](training-augmentation.md). The weakly augmented teacher record keeps the ordinary geometry, disables color jitter, grayscale and Gaussian blur, and records its own normalization, so the recorded transform controls pixels.

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

## Version Notes

- **v0.12.0** — **Breaking new-run recipe.** A fresh run now copies the complete student encoder state into the independently constructed teacher before the first forward, builds relational targets from two weak teacher global views by default, averages `cross`-only global pairs, and ramps the shared teacher temperature `0.08` to `0.11`. `--disable-cross-view-loss` is removed; use `--relational-pairing {cross,full}`. New options: `--relational-teacher-views`, `--relational-center-source`, `--teacher-temp-warmup-ratio` (closed `[0, 1]`, default `0.7`). The five relational/temperature requests default to `null` and resolve to effective new-run values, so `Parameters:` records the request while the resolved recipe is logged separately. Resumes inherit the recorded recipe and reject an explicit conflict; a legacy checkpoint keeps its historical ordinary/full recipe with its own temperatures. Checkpoints gain `config.relational_target_config`; older trainers ignore it, so compatibility is one-directional. The default costs two extra weak crops per sample and, with a patch objective, four teacher forwards per step instead of two. Resuming across SSL methods is rejected before output setup; a payload recording the same method, including a v2/DINO one, resumes normally. The historical target recipe remains expressible for comparison, but the previous independent teacher-projector initialization is no longer reachable.
- **v0.11.2** — The global/local crop-size divisibility checks, the backbone-capability check and the blockwise-grid/patch-count checks now run against the model and sizes the run will actually use, and before any output directory is cleared or any log file is created; `--overwrite` no longer destroys an existing run for those configurations. The checks listed here are the guarantee: `--extract-size` divisibility and dataset/augmentation errors can still fail after output setup. Isolating those preflight probes changed the student initialization a given `--seed` produces relative to v0.11.1: reproduce bit-for-bit only within one version, and compare arms trained under the same version.
- **v0.10.0** — `--register-tokens` accepts `none`, `0`, or `4`; the resolved count is recorded in checkpoints and must match on resume and fine-tuning.
- **v0.7.0** — `--patch-loss` and `--masking-strategy` select the patch objective and its masking geometry; `--mask-ratio` defaults to `auto` and resolves to `0.30` on a new run (v0.6.x used `0.50`).
