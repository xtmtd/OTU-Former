# OTU-Former Toolbox — Design Spec

Date: 2026-03-29

## 1. Overview

OTU-Former is a Python CLI toolbox for image-based biodiversity analysis. It converts standardised specimen images (e.g. dorsal beetle photos) into morphological barcodes (fixed-dimension embeddings) via a trained encoder, clusters them into morphological OTUs (morphOTUs) using UPGMA hierarchical clustering, and produces diversity data (OTU table + abundance + alpha diversity indices).

The toolbox packages an existing research workflow (ref/ibot20260115.py, ref/embeddings_tree20260206.py, ref/GradCam_heatmap.py, ref/diversity_index.txt) into a single installable Python package with a unified CLI.

**Package version:** see `pyproject.toml`

**Python:** ≥ 3.11

**CLI framework:** Typer (with `--install-completion` built-in)

---

## 2. Architecture

### 2.1 Package structure

```text
src/otuformer/
├── cli/          command parsing and workflow orchestration
├── data/         shared input records, readers, validation, and provenance
├── delineation/  clustering, partitioning, annotation, and diversity logic
├── downstream/   downstream classify, measure, and segment workflows
├── embedding/    extraction, evaluation, pseudo-labeling, and similarity
├── spatial/      spatial feature extraction, storage, and evaluation
├── training/     pretraining, fine-tuning, objectives, and reporting
├── utils/        shared I/O, devices, paths, progress, logging, checkpoints
└── vision/       models/features, geometry, CAM, and ONNX export
```

This tree is deliberately directory-level; command-specific references remain
under `docs/commands/` (Section 7). Add a package here only when it exists in
the supported source tree and its responsibility is stable enough to describe.
Do not maintain a file-by-file inventory in this overview.

### 2.2 Layer convention

```
CLI (cli/)  →  workflow orchestration  →  domain packages (data/, delineation/,
downstream/, embedding/, spatial/, training/, vision/)  →  focused shared support (utils/)
```

`cli/` owns argument parsing, command registration, user-facing orchestration,
logging scope, and result presentation. Domain packages own workflow and
scientific behavior; reusable input identity and validation belong in `data/`,
and small demonstrated cross-domain primitives belong in `utils/` only when
that ownership is semantically correct. A downstream workflow may compose
lower-level domain packages, but a lower-level package must not import CLI
parsing or orchestration. Keep intended dependency direction explicit.
Package dependencies should be acyclic; any existing or necessary exception
must be named, justified, and limited to a narrow API rather than treated as a
general layer reversal.

Core modules must remain importable without importing the CLI. This supports
internal composition and possible future Python use, but does not by itself
promise a stable public Python API. The spatial feature-reading design's
[§6.1 narrow API](2026-11-12-spatial-geometry-features-design.md) defines the
supported spatial reader surface; this migration inventory records its
`open_spatial_product` contract as API-01. `ref/` is historical research/reference
material, not an installable package layer or a destination for new supported
runtime code; include it in migration only when an approved supported workflow
consumes a specific artifact or behavior.

### 2.3 Run log contract

Every command records its invocation and its effective settings in
`<out_dir>/logs/<command>.log` before doing any work, and the record has two
separate jobs:

- `Command:` replays the options the user actually typed, so the line can be
  copied and rerun. Different CLI options that feed one core argument are
  replayed as the CLI option (`--disable-embedding-metrics`, not the derived
  `compute_embedding_metrics`), and values are POSIX-shell quoted so a path
  containing spaces survives the copy.
- `Parameters:` records the **requested** values. A keyword option keeps the
  word that was used — `--global-crop-size auto`, `--extract-size auto`, and
  `--register-tokens none` read `"auto"` / `"none"` — and `null` is reserved
  for an option the user did not supply. An internal `None` placeholder that
  means "auto" must never leak into the block, and an option with a keyword
  default is never rendered as `null`.
- A size is recorded in the form the command holds at print time: `pretrain`
  and `finetune` log the parsed integer, while `extract` and `export` log the
  option text as typed (`"224"` stays a string). Both satisfy the contract; only
  the keyword word and the meaning of `null` are normative.
- `finetune` echoes resolved values beyond the request: its loss settings
  (`loss`, `subcenters`, `compact_weight`, `supcon_temperature`) and, on a
  resume or pseudo round, the experiment settings inherited from the source
  configuration (`model_name`, `metric_embed_dim`, `finetune_epochs`,
  `finetune_lr`, `metric_head_lr`, `weight_decay`, `freeze_ratio`,
  `augmentation`, `orientation_policy`, `batch_size`, `seed`). Those rows are
  resolved or inherited rather than requested, so an inherited setting cannot
  be misread as the CLI default; an explicit option always wins.

Values inferred at run time are recorded **after** they are resolved, never
substituted back into `Parameters:`, because a later reader must be able to tell
which settings were requested from which were derived from a checkpoint, a
backbone, or the local machine. The resolved records are `Patch config:`
(`mask_ratio_requested` / `mask_ratio_resolved`), `Augmentation profile:` plus
`Augmentation config:` (resolved sizes, crops, and orientation policy),
`Relational target config:` (the canonical relational bundle, display-only and
never parsed as a training input), `Teacher temperature schedule:` (effective
start, end and warmup ratio — the ratio is schedule provenance and not a bundle
key), `[Info] Auto ... size ...` lines, and `Resolved device:` for the compute
device actually used. The ONNX extraction path has no torch device, so it records the
provider it runs on: `cpu (onnxruntime CPUExecutionProvider)`.

A `Patch config:` line reports every patch option the selected `patch_loss` does
not use as `null` — `masking_strategy` and `ibot_prototypes` under
`consistency`, for example. That `null` means "not applicable to this mode", not
"not supplied", and it is not a `Parameters:` value.

**Optional DINO extension (implemented on branch `OTU-Former-dense`, commit `ae6bde5`; formal acceptance/release not recorded):** the [CLS distillation
design](2026-10-31-otuformer-cls-distillation-design.md) adds a resolved
`SSL config:` record. DINO-only fields are `null` when inactive under relational;
this does not redefine requested `Parameters:` values. Method-dependent resume
inheritance must also be reflected as conditional rules in the static CLI schema
and generated parameter cards, with effective values resolved at runtime.
Requested arguments remain separate from effective SSL config. The proposal
keeps relational `teacher_center_norm` separate from DINO EMA `cls_center_norm`
and adds method/target/KoLeo-weight columns to instant metrics; see it for CSV migration and
missing-value plotting requirements. Unlike persisted patch nulls, inactive
DINO config fields are deliberately omitted from relational checkpoints.

The block is display-only: the argument object handed to the core layer keeps
the normalized form (`None` for `auto`) that resolution and `--resume`
comparisons depend on, and the log never becomes an input to a run. What the
checkpoints store differs per command:

- `pretrain` saves a top-level `args` (the namespace) plus `config`. `args`
  keeps the normalized form for the keyword options (`mask_ratio`,
  `register_tokens`) and for the periodic-evaluation `extract_size`, but the
  trainer writes resolved values back before saving — `global_crop_size`,
  `local_crop_size`, `local_crops`, `augmentation`, and `orientation_policy` — so
  a pretrain checkpoint records what actually ran. An `auto` periodic-evaluation
  size stays `None` in `args`; what it resolved to is recorded only by the
  `[Info] Auto eval crop size from model img_size` log line.
- `finetune` saves no top-level `args`; its `config` carries the resolved model,
  loss, optimizer, and register settings instead.

For a nested CLI path, the log filename replaces the spaces with hyphens:
`otuformer downstream classify predict` logs to
`logs/downstream-classify-predict.log`. The flattened stem is a filename, never a
CLI path, and the space-separated leaf path remains the command identity.
Downstream classification validates inputs before altering the output directory,
then writes logs and artifacts in place. A failure after execution starts may
leave partial output without a success record; it does not roll back overwrite.
The parameter block shows requested values; checkpoint encoding logs requested
and resolved device (including fallback) separately from CPU head optimization.

Nothing outside `cluster` parses the log block, so neither form is a
compatibility surface there; `cluster` is the exception: its `Parameters:` block
is parsed by `annotate`, so its keys and value spelling must stay stable.

---

## 3. Sub-commands

Each sub-command below records its purpose, its outputs, the constraints a later
change must not break, and links to the design document that introduced each
behaviour. Flags, defaults, and allowed values are **not** listed here: they are
owned by the user-facing command documents under `docs/commands/` (Section 7),
while the design docs linked below remain the record of *why* each behaviour
exists.

### 3.1 `pretrain`
SSL self-supervised pre-training (teacher-student self-distillation + patch-level objective).
All parameters migrated from `ref/ibot20260115.py` `get_parser()`, mode=pretrain.

**Outputs:** `SSL_latest.pth` (and epoch checkpoints `SSL_epoch_*.pth`), `metrics.pretrain.csv` (periodic embedding evaluation), `logs/instant_metrics.pretrain.csv` (per-step instant metrics), training curves PDF, log file. When labels are absent or contain fewer than two classes, supervised metric fields remain empty while the epoch row is retained; an image-only visualization CSV still produces UMAP. `--metrics-sample-size` limits both supervised metric and UMAP inputs when positive.

**Key constraints:**
- `--global-crop-size` : `auto` resolves to the backbone's native `default_cfg["input_size"]` on a new run or the checkpoint's recorded size on `--resume`
- On `--resume`, omitted `--local-crop-size` and `--local-crops` inherit the checkpoint's saved values; explicit conflicting values fail, and changing them requires a new run.
- `--mask-ratio` : `auto` resolves to 0.30 on a new run, while v0.6.x defaulted to 0.50; a legacy `--resume` keeps its recorded value or falls back to 0.50
- A new run copies the complete student encoder state into the independently
  constructed teacher before the first forward; resumes restore the saved
  student/teacher pair without re-synchronizing. Marked v2 relational/DINO
  training payloads are rejected before output setup; read-only and downstream
  checkpoint consumers are unaffected.
- `--relational-teacher-views`, `--relational-center-source`,
  `--relational-pairing`, `--teacher-temp-start`, `--teacher-temp-end` and
  `--teacher-temp-warmup-ratio` follow the relational-target contract in
  [the relational pretraining targets design](2026-11-03-relational-pretrain-targets-design.md):
  omitted requests inherit the checkpoint recipe on `--resume`, a new run
  resolves documented defaults, and an explicit value that conflicts with the
  recorded one fails. `cosine_similarity` stays the ordinary student-A versus
  centered ordinary teacher-A cosine.
- `--relational-queue-size` extends that contract with an opt-in, image-keyed
  history of teacher observations. The default stays batch-only (capacity zero);
  an enabled run follows the enabled-only input identity, strict epoch recovery
  and reporting contract in
  [the relational FIFO design](2026-11-10-relational-fifo-design.md). It is a
  bounded extension of the existing relational objective, not a new method, and
  it changes no architecture, default or read-only consumer layout.
- `--patch-loss` : patch-level objective — `none`, `consistency` (default; visible same-position cosine consistency, not input masking), `masked-feature` (A+; continuous masked feature prediction), or `ibot` (experimental prototype prediction)
- `--masking-strategy` : real-masking geometry for `masked-feature`/`ibot` — `random` (default), `blockwise`, or `hybrid`
- `--model-name` : a `vit_*` name alone does not establish compatibility (see Section 4.9)
- Transform-level profile definitions live in [`2026-09-07-otuformer-training-augmentation-design.md`](2026-09-07-otuformer-training-augmentation-design.md).

**Proposed dense extension (2026-11-15):** the [unified Coordinate and NeCo-style ranking design](2026-11-15-otuformer-coordinate-ranking-consistency-design.md) records independently weighted optional objectives, a shared geometry-aware training handoff and backbone-only new-run initialization. It is a draft for review, not implemented flags or a replacement for the existing mutually exclusive patch modes; full-design, plan and execution approvals remain separate.

**Design history:**
[pretrain alignment](2026-03-30-otuformer-pretrain-alignment-design.md),
[v0.6 masked pretraining](2026-09-20-otuformer-masked-pretrain-v070-design.md)
(the v0.7.0 masked patch objectives),
[v0.7.1 CLI and metric corrections](2026-09-21-otuformer-v071-cli-metrics-corrections.md),
[optional register tokens](2026-09-28-otuformer-optional-registers-design.md).

### 3.2 `finetune`
Supervised metric-learning fine-tuning on top of a pretrained checkpoint. ArcFace remains the default; v0.8.0 also implements SupCon, Sub-center ArcFace, and compact Sub-center ArcFace. New runs initialized from SSL checkpoints replace the SSL projector with a compact, unnormalized `backbone_dim -> 512 -> metric_embed_dim` embedding head; the selected loss handles its required normalization.

**Outputs:** `finetune_latest.pth` (and epoch checkpoints `finetune_epoch_*.pth`), `metrics.finetune.csv`, `instant_metrics.csv`, training curves PDF, log file. Pseudo mode additionally writes `pseudo_labels.csv` and `pseudo_summary.json` in the finetune#2 directory. When labels are absent or contain fewer than two classes, supervised metric fields remain empty while the epoch row is retained; an image-only visualization CSV still produces UMAP. `--metrics-sample-size` limits both supervised metric and UMAP inputs when positive.

**Key constraints:**
- Fine-tuning uses separate backbone and metric-head learning rates, defaults to AdamW `weight_decay=1e-4` as a conservative supervised-training choice rather than a full legacy-script reproduction, and does not apply gradient clipping.
- Initialization semantics for `--checkpoint`: an SSL pretrain checkpoint installs a fresh `ArcFaceEmbeddingHead`; a fine-tune checkpoint whose head and width match the head being trained keeps its trained projector; a `ProjectionHead` checkpoint (OTU historical SFT, or `projection_mlp_2048` metadata) keeps its projector and therefore fixes the embedding width.
- `--metric-embed-dim` : An explicit value that conflicts with a `ProjectionHead` checkpoint is rejected, because that projector's output width is fixed by the pretrained weights. On `--resume` the value must match the checkpoint (resizing is only valid for a new `--checkpoint` run).
- `--metric-head-lr` : omitted means inherit `--finetune-lr`. On `--resume`, saved optimizer state takes precedence.
- `--orientation-policy` : when initializing from `--checkpoint`, an omitted value inherits the pretraining checkpoint's saved policy
- Checkpoints record the actual `config.embedding_head` (`arcface_mlp_512` for new runs, `projection_mlp_2048` for runs initialized from a historical SFT checkpoint) and `config.freeze_ratio`. The historical `loss_state_dict` marker is recognized when metadata is absent; missing metadata without fine-tune markers remains valid SSL initialization. On resume, the checkpoint's optimizer state restores its saved parameter-group settings, so CLI LR and weight-decay values are inert, and a changed `--freeze-ratio` is rejected because the optimizer parameter groups depend on it.
- Ref-script checkpoints (`ref/ibot20260115.py`: `model`/`teacher`/`student` weight keys, `projector.<i>` projector naming, an `args` dict instead of `config`, `loss_func.W` classifier) are readable by `extract`, `export`, and `cam`, but cannot be resumed by `finetune` — see 4.8.
- `--long-tail` : CB-DRW applies only to ArcFace-family cross-entropy and must match between pseudo rounds
- The following sparse-label extension is implemented (v0.9.0):
- Without `--pseudo-label-from`, ordinary fine-tune semantics are unchanged. Pseudo mode uses two explicit finetune commands. Omitted experiment options inherit finetune#1 resolved values rather than new-run defaults; explicit conflicts fail. Finetune#2 always initializes from the same original SSL checkpoint, never finetune#1. In pseudo mode the existing `--checkpoint` only locates that SSL file after it has moved, and its file SHA-256 must match. Full rules are specified in [the sparse-label pseudo-feedback design](2026-09-26-otuformer-sparse-label-pseudolabel-design.md).
- New ordinary fine-tune checkpoints add `pseudo_round=0`, the existing expert-manifest hash, original SSL resolved path and file SHA-256, resolved experiment identity, and `pseudo_source_eligible` plus an optional reason. Finetune#2 adds `pseudo_round=1`, pseudo-source SHA-256, authoritative accepted pseudo rows and their hash, rule/preprocessing metadata, counts, and long-tail schedule. These fields are additive; existing model/config keys remain authoritative.

**Design history:**
[v0.8.0 metric losses](2026-09-24-otuformer-metric-loss-v080-design.md),
[v0.9.0 sparse-label pseudo-feedback](2026-09-26-otuformer-sparse-label-pseudolabel-design.md),
[training augmentation](2026-09-07-otuformer-training-augmentation-design.md),
[downstream mask measurement](../../commands/downstream-measure.md)
(the local design record for that delivery is
`2026-11-30-downstream-measurement-design.md`).

### 3.3 `extract`
Extract embeddings from images using a trained checkpoint.

Parameters migrated from `ref/ibot20260115.py` `get_parser()`, mode=extract.

**Batch mode:** When `--input-images-dir` contains subdirectories, each subdirectory is treated as an independent sample set. All embeddings are extracted and merged into a single CSV with a `sample` column recording the source subdirectory. This ensures consistent OTU naming across datasets when feeding into `cluster`.

**Checkpoint formats:** Accepts OTU checkpoints (`model_state_dict`/`teacher`/`student` + `config`) and ref-script checkpoints (`teacher`/`student`/`model` + `args`). The embedding head and embedding dimension are read from `config.embedding_head` when present and otherwise inferred from the projector shapes, so a missing or wrong metadata value cannot cause a silent mis-load. Ref-script **SFT** checkpoints record no `config`/`args`, so they need an explicit `--model-name`.

**Outputs:** `embeddings.csv` (columns: `id`, `sample` (batch only), then embedding dimensions), optional `umap.pdf`, and `metrics.csv` only when at least two label classes are available. Positive `--metrics-sample-size` limits both metric and UMAP inputs; values <=0 disable the cap.

**Key constraints:**
- `--use-projector-output` : use SSL projector output for SSL checkpoints, or the ArcFace embedding for fine-tune checkpoints; recommended for fine-tuned-class retrieval and closed-set clustering
- `--token-mode` : `cls` is raw CLS and remains the comparison baseline for unseen classes, cross-dataset transfer, and general morphology representation
- `--label-csv` : labels enable quality metrics, while image-only input enables unlabeled UMAP. Attention-pool query training still requires `label`.
- `--eval-transform` : `center-crop` | `whole-specimen-pad` [default: center-crop for embeddings, whole-specimen-pad for spatial output; deterministic evaluation preprocessing protocol, applied to extraction and CAM]

**Spatial output (`--output-kind spatial`, Stage 1 delivered):** complete
backbone-block feature grids with realized geometry are written as a separate,
self-contained product (`spatial_manifest.json`, `spatial_index.jsonl`,
`features/`, diagnostics) instead of `embeddings.csv`; see the
[spatial design](2026-11-12-spatial-geometry-features-design.md) for the contract.
Compatibility invariants: the default remains embedding output with its old
selection, metrics and UMAP semantics; `--token-mode` gains no new meaning; a
checkpoint or ONNX embedding run behaves exactly as before; an artifact read
(`--spatial-input`) needs no model and never mutates the source product; and no
spatial option is silently active in embedding mode.

**Design history:**
[v0.7.1 metric corrections](2026-09-21-otuformer-v071-cli-metrics-corrections.md),
[optional register tokens](2026-09-28-otuformer-optional-registers-design.md),
[spatial geometry and feature loop](2026-11-12-spatial-geometry-features-design.md).

**Optional DINO extension (implemented on branch `OTU-Former-dense`, commit `ae6bde5`; formal acceptance/release not recorded):** the
[CLS design](2026-10-31-otuformer-cls-distillation-design.md) keeps default
backbone CLS extraction and uses the normalized bottleneck for
`--use-projector-output`. Its prototype logits and K-dimensional center are
training-only state. The existing projector-width inference describes the
extractable MLP layout, not whether that MLP was trained with relational or DINO
CLS supervision; new SSL identity uses separate `ssl_method`/`ssl_head` metadata.
Fine-tune outputs keep their actual metric `embedding_head` and record known
original SSL lineage in `ssl_source_method`/`ssl_source_head`, independently of
the checkpoint directly loaded for initialization or resume.

### 3.4 `cluster`
Compute pairwise distances, build UPGMA tree, scan partitions.

Parameters migrated from `ref/embeddings_tree20260206.py`:

**Outputs (under `--out-dir`):**
- `upgma.nwk` : Newick tree file
- `distance_stats.json`
- `distance_hist_*.pdf`, `distance_cum_*.pdf` : distribution plots
- `partition_scan.csv` : cluster count vs cutoff
- `partitions/tables/partition_{cutoff}_assignments.csv` : per-sample cluster assignments
- `partitions/tables/partition_{cutoff}_summary.csv` : cluster size summary
- `partitions/upgma_tree_{cutoff}.pdf` : tree + partition bar visualisation
- `metrics.csv` (if `--labels` provided): NMI, ARI, AMI, BCubed-F, V-measure, Silhouette per cutoff
- `intraclass_distances.csv` (if `--labels` provided)

**Key constraints:**
- `--labels` : optional, for partition quality metrics (NMI, ARI, BCubed-F etc.)

**Design history:**
[v0.7.1 metric corrections](2026-09-21-otuformer-v071-cli-metrics-corrections.md),
[output safety and resume](2026-07-18-output-safety-and-resume-design.md).

### 3.5 `annotate`
Write expert taxonomic corrections back into partition assignments.

**Outputs:**
- `partition_{cutoff}_assignments.csv` and `partition_{cutoff}_assignments_changed_only.csv`
- `otu_table.csv`
- `annotation_summary.json` : number of corrections, clusters affected, before/after distribution
- `pairwise_distance_summary_intra-class.csv` and `UPGMA_tree_partitions_annotated.pdf` (only with `--embeddings`)

**Key constraints:**
- IDs present in `corrections` override the cluster assignment in `raw_assignments`
- IDs absent from `corrections` are kept unchanged

**Design history:**
[the annotate design](2026-04-01-annotate-design.md).

### 3.6 `diversity`
Compute alpha diversity indices from a (potentially annotated) partition assignments file.

**Diversity indices computed (per `--min-abundance` threshold):**

| Category     | Indices                                                                  |
|--------------|--------------------------------------------------------------------------|
| Richness     | Richness, Chao1, ACE, Margalef, Menhinick                                |
| Evenness     | Pielou's J, Heip's E                                                     |
| Diversity    | Shannon H', Simpson 1-D, Inverse Simpson 1/D, Fisher's alpha, Brillouin  |
| Dominance    | Berger-Parker                                                            |
| Hill numbers | q=0, q=1, q=2                                                            |
| Morpho tree  | MPD (optional, `--phylo`)                                                |

**Outputs:** `diversity.csv`, `diversity_summary.pdf` (bar charts per index), log file.

**Key constraints:**
- `--phylo` : compute MPD (Morphological Dendrogram Diversity); requires `--tree`
- `--tree` : UPGMA Newick file (required if `--phylo`)
- All diversity calculations in pure Python (scipy/scikit-bio/numpy). No usearch dependency.

**Output format:** Wide table — rows = indices, columns = `min_abundance_0`, `min_abundance_2`, `min_abundance_5` etc.

**Design history:**
[the diversity design](2026-04-01-diversity-design.md).

### 3.7 `cam`
Generate CAM heatmaps for visual explanation of morphological features.

Implementation mirrors `entomokit classify cam` (`/Users/zf/data/coding/entomokit/entomokit/classify/cam.py` and `src/classification/cam.py`), adapted for OTU-Former checkpoints (timm ViT backbone, no AutoGluon).

**Outputs:** Per-image overlay images, `cam_summary.csv`, `model_layers.txt` (if `--dump-model-structure`).

**Key constraints:**
- Heatmaps are overlaid on the full original image via the correct inverse of the selected preprocessing: with `center-crop` the heatmap is confined to the model's field of view using a binary FOV mask (out-of-view pixels are dimmed directly, never routed through the heatmap colormap); with `whole-specimen-pad` the heatmap covers the whole specimen. The figure is a gradient-attribution heatmap of the raw CLS feature (its argmax treated as a pseudo-class), not a verified class-discriminative CAM; that semantic is tracked separately.
- `--eval-transform` : `center-crop` | `whole-specimen-pad` [default: center-crop; deterministic evaluation preprocessing protocol shared with extraction]

**Spatial export (`--output-kind spatial`):** one named output per selected
complete block (`spatial_000`, ...) with a canonical feature contract in the graph
metadata (`otuformer.spatial.v1`), validated for every declared output at batches 1
and 2 against CPU FP32 PyTorch. The embedding graph keeps its single `embedding`
output, `out_dim` report field and tolerance behaviour unchanged; a spatial-only
option is rejected in embedding mode even at its default value.

**Design history:**
[optional register tokens](2026-09-28-otuformer-optional-registers-design.md),
[spatial geometry and feature loop](2026-11-12-spatial-geometry-features-design.md).

### 3.8 `export`
Export encoder + projector to ONNX for deployment.

**Outputs:** `encoder.onnx`, `export_report.json`.

**Key constraints:**
- Always exports encoder + projector only. The projector is rebuilt from the checkpoint's `config.embedding_head`, falling back to the projector shapes, so fine-tune checkpoints with an `ArcFaceEmbeddingHead` export correctly; the ref-script `projector.<i>` naming is normalized on read. Output embedding dimension is read from the checkpoint metadata (set by `--out-dim` or `--metric-embed-dim` at training time) — not hardcoded. A backbone that does not fit the resolved model name raises an error naming whether the conflict is in the checkpoint metadata or in `--model-name`.

**Spatial export (`--output-kind spatial`):** one named output per selected
complete block (`spatial_000`, ...) with a canonical feature contract in the graph
metadata (`otuformer.spatial.v1`), validated for every declared output at batches 1
and 2 against CPU FP32 PyTorch. The embedding graph keeps its single `embedding`
output, `out_dim` report field and tolerance behaviour unchanged; a spatial-only
option is rejected in embedding mode even at its default value.

**Design history:**
[optional register tokens](2026-09-28-otuformer-optional-registers-design.md),
[spatial geometry and feature loop](2026-11-12-spatial-geometry-features-design.md).

### 3.9 `doctor`
Check environment health.

**Checks:** Python version, PyTorch + CUDA/MPS availability, timm, scikit-bio, umap-learn, grad-cam, onnx, key package versions.

## 4. Key Design Decisions

### 4.1 Distance metrics
Both cosine and Euclidean distances support: PCA whitening, k-NN based local scaling (as implemented in `ref/embeddings_tree20260206.py` `apply_local_scaling()`), chunked computation for large datasets. Euclidean distance is sensitive to scale; documentation recommends combining with PCA whitening or L2 normalisation.

### 4.2 Loss registry
`training/loss.py` implements a simple registry pattern:
```python
LOSS_REGISTRY = {"arcface": ArcFaceLoss, ...}
```
The v0.8.0 registry implements ArcFace, SupCon, Sub-center ArcFace, and compact
Sub-center ArcFace with loss-aware CLI validation, batch handling, and
checkpoint/resume compatibility; see [the implemented metric-loss design](2026-09-24-otuformer-metric-loss-v080-design.md). CB-DRW is a later opt-in training strategy over existing ArcFace-family per-row cross-entropy; it is not another registered loss.

### 4.3 Batch extract
Auto-detection logic in `extractor.py`: if `--input-images-dir` contains at least one subdirectory with images, batch mode is activated. All batches share the same checkpoint and `--prefix`, ensuring consistent OTU naming.

### 4.4 OTU naming
`--prefix` flows from `extract` → `cluster` → `diversity`. Default prefix `OTU` produces `OTU1, OTU2, ...`. Custom prefix `Dun2024` produces `Dun2024_1, Dun2024_2, ...`.

### 4.5 Morphological Dendrogram Diversity (MPD)
MPD is computed using `scikit-bio`'s Faith PD infrastructure with the UPGMA tree as input. Output is clearly labelled `MPD (morphological dendrogram diversity, not true phylogenetic diversity)` to avoid misinterpretation.

### 4.6 UPGMA only
NJ tree construction is removed (present in original `embeddings_tree20260206.py`). Only UPGMA is retained.

### 4.7 Export embedding dimension
The ONNX export output dimension is read directly from checkpoint metadata. It is not hardcoded to 256 — it reflects whatever `--out-dim` (pretrain) or `--metric-embed-dim` (finetune) was used.

### 4.8 Checkpoint consumption contract
The three read-only consumers (`extract`, `export`, `cam`) share one resolver, `otuformer.utils.checkpoint.resolve_checkpoint()`, so their format support cannot drift apart. `finetune` deliberately uses its own `_select_finetune_embedding_head()`: it answers a different question — which head the *new* run should train (SSL initialization installs a fresh ArcFace head; an existing fine-tune checkpoint keeps its own) rather than which head a checkpoint contains.

| Consumer | `model_state_dict` | `teacher`/`student` | `model` (ref-script SFT) | `args` (no `config`) | `projector.<i>` naming |
|---|---|---|---|---|---|
| `extract` | yes | yes | yes | yes | yes |
| `export` | yes | yes | yes | yes | yes |
| `cam` | yes | yes | yes | yes | yes |
| `finetune` | init; `--resume` requires it | rejected | rejected, with reason | rejected | rejected |

The embedding head is taken from `config.embedding_head` when present, otherwise inferred from the projector's first linear width (512 → `arcface_mlp_512`, 2048 → `projection_mlp_2048`); any other width is rejected rather than silently mis-loaded. Buffers that do not fit the rebuilt model (the SSL-only `center`) are dropped, and a backbone whose tensors do not fit the resolved model name is rejected with a message that distinguishes a conflict inside the checkpoint metadata (which outranks `--model-name`) from a missing recorded name that `--model-name` must supply.

**Optional DINO extension (implemented on branch `OTU-Former-dense`, commit `ae6bde5`; formal acceptance/release not recorded):**
[CLS design §6](2026-10-31-otuformer-cls-distillation-design.md#6-checkpoints-and-compatibility)
separates SSL method/head identity from `config.embedding_head`, preserving
fine-tune source classification and original-SSL provenance. Active
`ssl_method`/`ssl_head` belong only to SSL payloads; fine-tune outputs record
their metric `embedding_head` and separate `ssl_source_method`/`ssl_source_head`
provenance when known. The width-based rules above remain the legacy
embedding-layout rules; new DINO identity is
validated explicitly. Its normalized bottleneck retains the existing MLP weight
layout; separate `dino_objective` prototype/CLS-center state is loaded strictly
for pretrain resume and ignored by embedding consumers. The active K-dimensional
center never replaces the legacy D-dimensional encoder buffer. DINO bypasses
the legacy center-subtraction/update path and keeps that buffer zero/inactive.
This proposal
also requires fine-tune/pseudo-round identity regressions; it does not claim the
new method is already supported.

Resuming a ref-script checkpoint in `finetune` stays unsupported: its classifier is `loss_func.W`, which is embedding-major and not interchangeable with `ArcFaceLoss.head.weight`. Ref-script **SSL** checkpoints are self-describing (they record `args` with `model_name`/`out_dim`); ref-script **SFT** checkpoints record neither `config` nor `args`, so they require an explicit `--model-name` (`extract`, `export`, and `cam` all expose it).

Finetune#2's accepted pseudo rows and provenance are additive top-level/config payload fields used only by training resume. The shared read-only consumers ignore them and continue to resolve architecture and weights from the existing keys, so `extract`, `export`, and `cam` load finetune#2 checkpoints without schema-specific handling.

### 4.9 Backbone compatibility boundary
OTU-Former does not promise support for every timm backbone or every model whose name starts with `vit_`. Pretraining's masked/student-teacher forward follows timm's standard `VisionTransformer` token and block interfaces; compatibility is determined by the actual implementation and required capabilities, not the model-name prefix. The cached `vit_tiny_patch16_224.augreg_in21k_ft_in1k` is a standard `VisionTransformer` in timm 1.0.27. In the same version, `vit_small_patch16_dinov3.lvd1689m` is implemented as `Eva`, with four native registers and a different positional-embedding/rotary-block interface; it is **not** supported by the current pretraining forward or by the [optional-register design](2026-09-28-otuformer-optional-registers-design.md). Supporting that model requires a separately reviewed Eva/DINOv3 adaptation and end-to-end tests, not a broadened `vit_*` name check. The two cached models do not imply that all models in either family are tested or supported.

### 4.10 Proposed v2 data and provenance foundation

See the [v2 data and provenance design](2026-10-29-otuformer-v2-data-provenance-design.md)
for the proposed S0/data-side S1 foundation of roadmap 4.1/4.8, not this master
design's Sections 4.1/4.8. It is not implemented behavior or full roadmap 4.1/4.8
completion; existing command contracts remain authoritative for legacy execution.
Shared readers serve existing commands; no separate `dataset` command group is added.

The linked design owns the shared ingestion, identity, annotation-validation and
provenance contracts, including reuse by later commands (§1). It separates
[confirmed boundaries from author proposals](2026-10-29-otuformer-v2-data-provenance-design.md#2-decisions-and-approaches),
proposes the [extract integration](2026-10-29-otuformer-v2-data-provenance-design.md#61-a-real-consumer-without-a-new-command-group)
and [additive artifacts](2026-10-29-otuformer-v2-data-provenance-design.md#7-extraction-outputs-and-minimal-provenance),
and owns the detailed validation, compatibility and acceptance requirements.

The draft remains Proposed. Its [scope exclusions and approval gates](2026-10-29-otuformer-v2-data-provenance-design.md#10-documentation-scope-exclusions-and-approval-gates)
apply: document revision or reuse does not approve the design, planning,
implementation, analysis, version changes, or commits.

---

## 5. Dependencies

```toml
[project.dependencies]
typer >= 0.12
torch >= 2.9
timm >= 1.0
torchvision >= 0.24
numpy >= 1.26
pandas >= 2.0
scipy >= 1.12
scikit-learn >= 1.4
scikit-bio >= 0.6
umap-learn >= 0.5
matplotlib >= 3.8
seaborn >= 0.13
grad-cam >= 1.5          # pip install grad-cam; import as pytorch_grad_cam
onnx >= 1.16
onnxruntime >= 1.18      # optional: used for export validation only
tqdm >= 4.66
```

---

## 6. Future Roadmap

- Proposed v2 data/COCO ingestion and provenance foundation: see [the design](2026-10-29-otuformer-v2-data-provenance-design.md) and Section 4.10. Not yet implemented or approved for execution.
- Metric-loss comparisons for morphOTU delineation: see [the v0.8.0 design](2026-09-24-otuformer-metric-loss-v080-design.md). ProxyAnchor remains a possible later experiment, not a v0.8.0 requirement.
- `report` sub-command (HTML/PDF summary of a full analysis run)
- Beta diversity matrix + cross-sample OTU comparison
- CLI conversational workflow Skill: see [the workflow Skill design](2026-09-30-otuformer-workflow-skill-design.md). This is the agent-CLI Skill (`skills/otuformer-workflow/`), distinct from the notebook/Python API work below.
- Python API / skill for notebook-based non-CLI analysis (after interfaces stabilise)

---

## 7. Documentation Conventions

For conventions governing user-facing READMEs, runtime CLI help, and command
manuals under `docs/commands/`, see the [documentation conventions spec](2026-09-29-otuformer-documentation-conventions-design.md). It defines their ownership and bilingual pairing, the boundary between concise help and detailed command references, parameter and example formats, and the related documentation checks. Workflow Skill conventions are specified in the [Workflow Skill design](2026-09-30-otuformer-workflow-skill-design.md).

## 8. Engineering Rules

Short normative rules added after the training modularity work. They describe
how changes are expected to be shaped, not a file map.

1. **Ownership and dependency direction.** The CLI parses arguments and
   orchestrates; domain packages own behavior. Lower-level packages must not
   import CLI parsing/orchestration. Keep package dependencies acyclic and use
   narrow explicit entry points; record and justify necessary cross-domain
   dependencies. `otuformer.training.trainer.run_pretrain` / `run_finetune`
   remain compatibility entry points, not a promise that private helpers are
   supported public APIs. Current exceptions recorded in migration ledger X-01
   are `delineation.annotate → cli.cluster` and `utils.checkpoint →
   training.model`; their correction or explicit exception requires separate
   approval and is outside this architecture-document
   task.
2. **Package and file placement.** Put behavior in the package that owns its
   domain: command parsing/workflow
   presentation in `cli/`; reusable input records, readers, validation and
   provenance in `data/`; clustering, partitioning, annotation and diversity in
   `delineation/`; downstream products in their
   `downstream/{classify,measure,segment}` owner; spatial products in `spatial/`;
   and model/training behavior in `training/`, `embedding/`, or `vision/`
   according to responsibility. Keep `utils/` for small, demonstrated
   cross-domain support with no more specific domain owner. Do not place code
   in `ref/`, or create a new top-level package, `common` module, or generic
   framework as a convenience bucket.
3. **Reuse.** Share demonstrated behavior only when multiple real callers need
   the same semantics and validation/error behavior. Keep method- or task-specific
   state in its domain owner; do not unify coincidentally similar formats or
   introduce hypothetical extension points, a universal training engine, or
   plugin registries.
4. **Configuration and CLI naming.** Keep requested, effective, inherited,
   and inactive settings distinct. Resolve once per invocation and validate
   before any output mutation. A new flag needs a real user decision,
   documented applicability, and explicit recovery semantics. Use named long
   options in `--kebab-case`; do not add single-letter aliases by default. For
   concepts shared across commands, reuse the established spelling by default
   (`--checkpoint`, `--batch-size`, `--num-workers`, `--device`, `--seed`,
   `--out-dir`, `--overwrite`). Prefer a task-specific name over reusing a
   spelling when the concepts differ or reuse would obscure provenance. Within
   a command group, one concept has one name. New defaults and applicability
   must be explicit; do not rename or change historical flags without a separate
   compatibility decision. Each command design specifies exact flags, types,
   defaults, choices, conflicts, and mode applicability; its command document
   and generated `--help` must agree.
5. **Help.** Expose every option and explain command-specific meaning and
   interactions clearly. For an option with the same meaning as an existing one,
   copy its help wording by default; change it only where behavior or applicability
   differs. Include a concise example; keep extended detail in the bilingual
   command manual. The CLI owns declarations, manuals own full prose, README owns
   navigation, and schema/cards derive from runtime truth.
6. **Verification (§8.5).** Choose focused tests by affected behavior while
   iterating; widen at feature and contract boundaries and run the full suite at
   refactor, merge, and release gates. Report exact scope, failures, skips, and
   environment limits. These obligations are mandatory, and their detail lives in
   [the development testing policy](2026-11-07-development-testing-policy.md):
   that document is the single source for impact-based selection, full-regression
   triggers, training-test device boundaries and CPU exceptions, test-helper
   boundaries, and evidence requirements. This design states the obligation and
   links there; feature designs identify their affected behavior and required
   checks without maintaining a competing policy.
7. **Performance.** Establish stage evidence before optimizing. Preserve
   reproducibility and safety, and distinguish startup, first-batch, steady
   state, and evaluation costs. Startup phases log a start before their slow
   operation so silence is never mistaken for a hang.

The full conventions — layer model, language and naming rules, the command
document skeleton, the `--help` boundary, the new-command checklist, and the test
corpus contract — are in
[the documentation conventions design](2026-09-29-otuformer-documentation-conventions-design.md).
