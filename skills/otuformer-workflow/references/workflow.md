# Workflow guidance

Dependency graph (arrows mean "produces input for", not "must run again"):

```text
doctor -> pretrain -> finetune -> extract -> cluster -> annotate (optional)
       -> diversity

checkpoint -> cam / export
exported ONNX -> extract (within the actual CLI contract)
```

Every step: obtain a fresh schema, present the complete parameter card, obtain
approval for that single step, run the approved argv in the verified
environment, inspect exit status, logs, and real artifacts, then report a short
summary plus a recommendation (continue / redo / stop) and keep the task moving
on the user's instruction. Users with compatible artifacts may start at any
stage; validate only the prerequisites of the requested step.

Recommended next step after each command (a recommendation, not an automatic
action; an optional branch may be skipped when the user's goal does not need it):

| After | Recommend | Redo/stop when |
|---|---|---|
| `doctor` | the requested stage, or `pretrain` | dependencies are missing or the device is wrong |
| `pretrain` | `finetune`, or `extract` for an SSL-only comparison | loss/metrics stalled at the start, checkpoint missing |
| `finetune` | `extract` | class balance or metrics look broken, wrong loss mode |
| `extract` | `cluster` | embedding count does not match the images, metrics unusable |
| `cluster` | `annotate` (optional) then `diversity` | no usable cutoff, degenerate partition sizes |
| `annotate` | `diversity` | corrections did not match the partition IDs |
| `diversity` | `cam` / `export`, or wrap up and report | sample column or tree input does not match the data |
| `cam` | `export`, or wrap up | target layer or checkpoint mismatch |
| `export` | `extract` via ONNX, or wrap up | opset/size unusable for the target runtime |

Artifact names below are the documented ones for the installed version. Confirm
the actual files in the run's output directory before reporting success.

## doctor

Environment and dependency health report. No analysis parameters. Its exit code
can be zero while dependencies are missing, so report the actual packages and
available devices. Run it before substantive work in a new conversation or when
the environment is unknown.

## pretrain

SSL self-supervised pre-training (DINO/iBOT-style) that produces a checkpoint for
fine-tuning or direct embedding extraction. Typical artifacts: `SSL_latest.pth`,
`SSL_epoch_*.pth` written to `--out-dir`, plus logs and metrics inside that
directory. `--resume` is supported; combining `--resume` with `--overwrite` is
rejected. Explain possible initial timm weight downloads before approval.

A new run synchronizes the student encoder state into the teacher and, by
default, builds relational targets from two weak teacher global views with
cross pairing and a recorded teacher-temperature range. `--resume` restores
the saved student/teacher pair without re-synchronizing and inherits the recorded
relational recipe, patch settings and temperature schedule: omitted options are
inherited, and an explicit value that conflicts with the recorded one fails
instead of applying the new-run default. Changing the recipe requires a new run.
The `--relational-teacher-views`, `--relational-center-source` and
`--relational-pairing` selectors are independent of the patch objective, which
keeps ordinary global views as its inputs. Use the runtime-derived parameter
cards for the accepted values and declared defaults instead of quoting them here.

`--relational-queue-size` is a default-off extension of the same relational loss:
the batch candidates stay first and a positive capacity adds up to that many
recent teacher observations. Never propose it as a default. Before approving an
enabled run, state the three consequences: startup hashes the whole selected
dataset, queue-enabled input needs one CSV row per in-root image identity
(duplicates, outside-root images and unreadable files are rejected), and an
enabled checkpoint locks the batch size, steps-per-epoch and RNG state, so a
queue-capable version is required for training resume. Discover whether the
installed schema even exposes the option; do not invent it for an older install.

The CLS method is explicit: relational batch-relative distillation is the
documented default, while `--ssl-method dino` adds a DINO-style prototype
objective with `--dino-prototypes` (independent of `--ibot-prototypes`) and
`--dino-centering` (EMA versus Sinkhorn). Present DINO as a default-off
experiment, recommend the EMA baseline first, and state that K x 2B
assignments and K x D prototypes cost memory and that two crops of one image are
not independent specimens. A cross-method resume is rejected, and DINO resumes
only inherit the settings it omits. `--use-projector-output` returns the DINO
bottleneck D, never K prototype logits.

`--koleo-weight` (experimental) is a separate shared regularizer, not
a DINO-only or fine-tune feature: it applies to whichever CLS method is selected
and costs no extra forward pass. Recommending a KoLeo baseline means keeping the
weight at 0 first. A relational resume that records no KoLeo bundle cannot
enable it; start a new run.

Two shared experiment controls apply to both SSL methods and change nothing by
default: `--teacher-temp-warmup-ratio` (fraction of planned steps
for the linear teacher-temperature ramp, counted as `int(total_steps * ratio)`;
not LR warmup and not teacher-parameter EMA) and `--no-norm-bias-weight-decay`
(an opt-in flag, omitted by default, which keeps the historical uniform
`--weight-decay`). Explain that the second option only exempts biases and
normalization affine parameters from decay while the coefficient, schedules and
the single joint clipping stay unchanged. On resume the checkpoint's optimizer
value is authoritative: a different `--weight-decay` is reported but not applied,
and switching the policy is rejected. A checkpoint that records neither field
predates these options: it is assumed to be 0.7/True with a warning, and an
explicit nondefault is rejected, so a run from the temporary hard-coded 0.3
temperature experiment cannot be continued exactly.

`--lr-schedule` selects the student LR trajectory: `warmup-cosine` (the pretrain
default) keeps the historical 0.1x warmup and discrete cosine decay, while
`constant` holds `--learning-rate`; momentum and teacher-temperature schedules
are unchanged either way. `--warmup-epochs` accepts a finite fractional epoch
count (floored to updates, capped by the plan, and legally zero for a tiny
fraction), is rejected with `constant`, and a resumed run replays its saved
warmup and schedule mode.

## finetune

Metric-learning fine-tuning from a pretrained checkpoint. Typical artifacts:
`finetune_latest.pth`, `finetune_epoch_*.pth`, metrics and figures in
`--out-dir`. `--resume` is supported; resume and overwrite conflict. The command
refuses `--overwrite` when an input it must read is reached through a path inside the
output directory, so approval cannot override that: name a different output directory
instead, and never tell the operator the check is a concurrency guard. Loss-specific
options (`--subcenters`, `--compact-weight`, pseudo-label options) apply only to
their own loss modes; omitted options stay omitted so the resumed checkpoint
keeps its recorded settings. Pseudo-label feedback preserves the original SSL
provenance and must not be turned into an automatic multi-round loop.
`--lr-schedule` defaults to `constant`; `warmup-cosine` with fractional
`--warmup-epochs` warms every group from 0.1x before the discrete cosine decay,
so group ratios and the loss/prototype policy are unchanged. A resumed run keeps
its saved mode, and SupCon-skipped batches do not consume LR progress.

Global CLS readouts are opt-in on `finetune` via
`--feature-layer-preset` (`last`, `last4`, `distributed4`),
`--feature-aggregation` and `--feature-patch-pool`.
Omitted settings preserve the default final-CLS path. Multi-source presets or
patch pooling select global CLS readout mode, write an immutable fitted readout
artifact bound to each saved checkpoint, and evaluate metric embeddings from the
fused vector; the supported first-stage candidates are named presets plus
optional final-block patch pooling, not arbitrary layer lists or multi-layer
patch fusion.

## extract

Embedding extraction from images using a checkpoint or an exported ONNX model.
Typical artifacts: `embeddings.csv` (`id` plus `dim_0...`), `metrics.csv` only when
the labels contain at least two classes, and `umap.pdf` when at least ten rows are
evaluated and visualization is not disabled. `id` follows the input path: a
directory scan emits the file's basename, a `--label-csv` selection keeps that row's
original `image` text, and a COCO-only selection emits the root-relative key.
Requires `--checkpoint` or `--onnx-path`; ONNX takes precedence, ignores the
checkpoint/device, and supports only `--token-mode cls` for embedding graphs.
Checkpoint embedding and spatial extraction share `--dump-model-structure`, which
writes `model_layers.txt`; with images it continues extraction, and with no image or
data input it is a CPU-only structure report (no inference, no `embeddings.csv`). Explicit embedding `--feature-layers`
selects complete-block CLS outputs (token zero before prefix removal, no projector),
aggregated by `--feature-aggregation` and ordered by `--feature-norm-order` /
`--feature-l2-normalize-order`; it rejects projector, patch pooling and
attention-pool. ONNX is the same contract fixed at export: a CLS feature graph
must be re-exported when the representation changes, and extraction may only
repeat its exact settings. Several
per-layer outputs write `layers/blocks.<index>/embeddings.csv` with per-table
metrics/UMAP/similarity and one shared image mapping; single, concat and mean keep
`embeddings.csv`. Omission preserves existing behavior.

`--readout-artifact` selects fused global-CLS extraction and writes
`fused_readout.csv` with `output_kind="fused-readout"` provenance; it validates
the immutable artifact against the consumed encoder/context and rejects
feature-table, spatial and classifier-logit uses. A readout ONNX graph discovers
its paired sidecar from `otuformer.global-readout.binding` relative to the graph
directory; moving only the graph fails closed, and retired versioned graphs must
be regenerated in the current unversioned format.

For spatial extraction, `--feature-layers` names real complete blocks (per-layer products remain the only form segmentation consumes; fused spatial products are rejected with a re-extract instruction); the stored
output is one grid per block (`per-layer`) or a single `concat`/`mean` grid of at
least two blocks. All products share one unversioned current contract: the
final outputs are identified as `concat`/`mean`, real sources stay as provenance
and per-source grids are stored only for per-layer outputs. Reads inherit the
sealed representation, so an explicit aggregation/order change is rejected;
diagnostics and correspondence run once per exported representation, PCA/query
maps use the final grid, and attention stays per real source block. Segmentation
accepts legacy-equivalent per-layer products only.

Supplying `--label-csv` or any `--coco-*` option selects the shared v2 data path: the
CSV is parsed once with strict string semantics (literal `NA`, `N/A`, `unknown`, `0`
and leading zeros are preserved), it serves as selector, metadata and label source in
one file, annotation sources stay source-local, and the run adds
`data_records.jsonl`, `data_validation.json` and `run_provenance.json`. One CSV means
one option: there is no separate manifest flag, and a CSV never means two different
things in one run. Call the mode out explicitly in the proposed card: directory
enumeration versus strict CSV parsing.

When images sit in subdirectories below `--input-images-dir`, `embeddings.csv`
also carries a `sample` column inferred from the **first directory level** (or
taken verbatim from a `sample` column in the input CSV). For a demo laid out as
`<label>/<image>`, `sample` therefore equals the label directory name.

`--output-kind spatial` writes a separate product instead of `embeddings.csv`:
complete backbone-block feature grids, the realized geometry, pixel/patch
coverage and validity support, `spatial_results.csv` and
`spatial_diagnostics.json`, sealed by `spatial_manifest.json` and
`spatial_index.jsonl` plus a `run_provenance.json` published last. Three modes
resolve from the request alone: checkpoint (`--checkpoint` + images), spatial ONNX
(`--onnx-path` + images, layers/norm/size fixed by the graph), and read
(`--spatial-input`, no model needed). Spatial image selection is a spatial-only
deviation: with `--label-csv` its rows select in order, otherwise **every**
supported image under the root is scanned recursively, COCO only attaches
annotations, and a directory-derived `sample` is suppressed instead of exported.
Remind the operator that a read-result directory is a report, not a reusable
product. With `--spatial-eval` the run also stores one reference plus eleven
geometric views for at most 100 seeded-sampled images and writes
`spatial_evaluation_plan.json`, `spatial_matches.csv` and `spatial_evaluation.json`;
report PCK at 0.01/0.02/0.05 of the original diagonal with the denominators, never as
an overall quality score, and say that a read run only reproduces the stored plan.
Read metric meanings in the published extract manual
(`https://github.com/xtmtd/OTU-Former/blob/main/docs/commands/extract.md`, with
its `.cn.md` twin): embedding
rates are distinct from spatial diagnostics and correspondence. Match CSV PCK
columns are per-query bits, JSON rates are image macro averages with equal
directions, and quantization can bound strict thresholds. Matched status and
unit norms are not accuracy or anatomical evidence.

## cluster

Partitions embeddings into candidate OTU sets. Typical artifacts:
`UPGMA/partitions/partition_scan.csv`,
`UPGMA/partitions/tables/partition_<cutoff>_assignments.csv`,
`UPGMA/metrics.csv` and `UPGMA/metrics_dashboard.pdf` with `--label-csv`, and
`UPGMA_Cosine.nwk`. Report candidate cutoffs; do not present one partition as
scientifically optimal.

## annotate

Applies a reviewed correction table to a selected partition. Typical artifacts:
`partition_<cutoff>_assignments.csv`, `partition_<cutoff>_assignments_changed_only.csv`,
`otu_table.csv`, `annotation_summary.json`, and (with `--embeddings`)
`pairwise_distance_summary_intra-class.csv` and
`UPGMA_tree_partitions_annotated.pdf`. Correction fields are `id` (or `image`)
plus `cluster`; unmatched or ambiguous IDs must be rejected, not guessed.

## diversity

Diversity indices from assignments or an OTU table. Typical artifacts:
`diversity_indices.csv` (one row per index, one column per `--min-abundance`
threshold), `per-sample/` when a valid sample column exists, and with NJ options
`NJ_OTU.nwk`, `NJ_OTU_bootstrap.nwk`, `NJ_OTU_centroids.csv`. Exactly one of
`--assignments` or `--otu-table-csv` is required; `--embeddings` and the legacy
`--tree` may be combined, with `--embeddings` taking precedence. Label classes
are not ecological sample sets: for an example-style `<label>/<image>` layout the
`sample` column in `embeddings.csv` is that label directory name, so per-sample
diversity separates the two label classes rather than two communities. Confirm
which field actually encodes sampling site or unit before interpreting it.

## cam

Class-activation heatmaps for a checkpoint. Typical artifacts: `figures/`
overlays, `cam_summary.csv`, optional `arrays/` for `--save-npy raw|normalized`,
and `model_layers.txt` with `--dump-model-structure`. Raw-feature gradient CAM is
attribution guidance, not a validated class-discriminative explanation.

## export

`--readout-artifact` exports a global-CLS readout ONNX graph carrying
`otuformer.embedding.features` metadata and the companion
`otuformer.global-readout.binding` binding, with the immutable artifact copied
byte-for-byte into `readouts/` under the export root. Weighted-sum graphs carry
the exact `otuformer_cls_layer_weight_logits` initializer with in-graph softmax;
fixed-aggregation graphs carry no fitted initializer. Moving only the graph
without its sidecar is rejected.

ONNX export from a checkpoint, producing `encoder.onnx` (plus any observed report
files) in `--out-dir`. Confirm the actual opset and image size from the run, and
explain that embedding ONNX extraction supports only `--token-mode cls`; spatial ONNX uses its fixed multi-layer feature contract.

## downstream

Several independent downstream tasks share this navigation group. They never load
a model by themselves, and each has its own output directory and log.

### downstream classify

Frozen-feature image identification, one leaf per step. Confirm the feature
source before proposing anything: `--checkpoint` with `--input-images-dir`
(final normalized CLS) or `--embeddings` tables plus one `--feature-id` shared by
every role. The two modes never mix in one command.

`--checkpoint` accepts an SSL/metric checkpoint or a published `encoder.pth`
final-CLS encoder product. The product has one fixed branch: omit
`--feature-branch` instead of requesting teacher/student, and use it only for
classify train/predict/calibrate/retrieve/knn or raw final-CLS `extract`. It is
rejected by pretrain/finetune initialization, segment, spatial, CAM and ONNX
export. A CSV exported from that encoder does not carry its binding, so it cannot
satisfy a head bound to the encoder bytes.

- `downstream classify train` — CPU AdamW linear head over frozen features,
  selected by validation accuracy by default or macro recall via
  `--monitor balanced-accuracy`. `head.pth` is for inference; `head_latest.pth`
  and `head_epoch_NNNN.pth` are for resume. Checkpoint-image augmentation
  re-encodes training images each epoch; do not propose augmentation in
  embedding mode.
  `--trainable-blocks N` (default 0) trains the last N transformer blocks online
  with the head in float32 on the encoder device; the whole encoder stays in eval
  mode and only those blocks plus the head are trainable, with
  `--backbone-learning-rate` defaulting to 0.1x `--learning-rate` and rejected
  when N is 0. An online run publishes `encoder.pth` plus a `head.pth` bound to
  those bytes from the same selected epoch; N=0 keeps the frozen float64 path
  and, over a published encoder, binds the head to that unchanged input with no
  local copy. `--lr-schedule` is constant (default) or warmup-cosine, with
  fractional `--warmup-epochs` for the latter; the same trajectory applies to both
  groups. Resume keeps the saved mode and trainable scope; legacy versioned
  snapshots must restart training.
  Opt-in global CLS readouts use `--feature-layer-preset`,
  `--feature-aggregation` and `--feature-patch-pool`; default/`last` per-layer
  without patch stays on the default final-CLS path. Readout choices require
  checkpoint plus images, reject `--embeddings`, write a head bound to an
  immutable readout artifact, and use the fused vector (including exact patch
  support) for training and inference. Headless `retrieve`/`knn` accept
  `--readout-artifact` without a classifier head; `predict`/`calibrate` discover
  the artifact from the head binding.
- `downstream classify predict` — applies the head and, only when asked, a
  rejection rule: one manual threshold, both as AND, or a saved `--calibration`
  artifact pinned to the head, feature identity, inference recipe and cosine
  gallery. A rejected row keeps its candidate class but has no final label.
  `--save-probabilities` exports fused pre-rejection probabilities
  (`probabilities.csv`) and natural logs (`log_probabilities.csv`), both one
  column per head class with summary mappings `probability_columns` and
  `log_probability_columns`; no raw-logit product is written. Online
  `--checkpoint` runs accept `--tta-scales`: each view gets the same head and
  equal-mean probability fusion in stable log space (`mean-probability`), with
  candidates/Top-5/max-softmax using the same distribution; gallery descriptors
  use `mean-l2`. `--include-input-column` copies selected metadata for `predict`
  or `knn`, not evaluator truth.
- `downstream classify retrieve` — deterministic cosine ranking of an explicit
  gallery for explicit queries; `--top-k` or `--full-ranking`.
- `downstream classify knn` — equal-vote kNN from the same ranking primitive;
  classes rank by votes, then closest voting neighbour, then stable class order.
- `downstream classify calibrate` — known-only or known+unknown threshold search
  for `max-softmax`, `gallery-cosine`, or a jointly searched `both` pair. It
  warns when the requested cap is finer than the empirical `1/n` resolution.
  Online `--checkpoint` runs accept `--tta-scales` and record the exact
  classification `inference_recipe` (plus `gallery_reduction: mean-l2` for
  cosine); a legacy artifact without a recipe is single-view only, and stale
  recipes, sides, heads or galleries reject before output mutation.
- `downstream classify evaluate` — scores saved evidence only; it accepts
  `--predictions` plus truth selectors and never loads a model, image or feature
  table. Class confusion uses known-truth candidates before abstention; report
  all-row Top-1/5 and known-only rates with their different denominators.

Each leaf writes its own `--out-dir`, refuses to clear a directory holding its own
inputs, and logs to `logs/downstream-classify-<operation>.log`. Overlap is
rejected by sample id in every required role pair, and by group only when
`--group-column` is supplied; without it, specimen disjointness stays unverified.
Missing role evidence is unverified, and reused test sweeps or combined
train/validation/test figures cannot establish independent generalization.

Example: after confirming matching splits, resume only the latest snapshot in
its own output directory, or an earlier snapshot into a fresh sibling:

```bash
otuformer downstream classify train \
    --embeddings train.features.csv --embeddings val.features.csv --feature-id f1 \
    --train-data train.csv --val-data val.csv --max-epochs 60 \
    --resume runs/probe/head_latest.pth --out-dir runs/probe
```

### downstream measure

Deterministic two-dimensional geometry from existing masks. No checkpoint,
feature table or GPU is involved, so never route a measurement request through
`extract` or `classify`; and never propose automatic photograph segmentation
here. Confirm the input mode first: `--coco-instances` with
`--input-images-dir` (optionally `--categories` by exact name), or `--mask-dir`
with `--mask-kind`, where only PNG masks are accepted. RGBA cutouts with a binary
alpha channel use the declared default; a grayscale mask needs `--mask-kind
binary`, and integer ids need `labels`.

- Ask for the measurement target before the first run. The reference axes are
  PCA section-line directions, not anatomical axes, and the `length`/`width`
  aliases are which projection span is greater, not body axes.
- Each section uses its longest single continuous interval for filtering and
  summaries (`--section-interval-policy longest`); `outer-span`
  restores legacy endpoint-to-endpoint length across gaps. Every interval,
  occupied length and outer span remains auditable. This is not anatomical
  interval detection: touching appendages can remain connected, and longest is
  only a geometric heuristic.
- Read overlay panels by printed metrics.csv prefix: original `aN_raw/filtered/screened_*`, explicit derived `aN_joint_raw/filtered/screened_*`. Filtered is continuity only; screened combines enabled continuity/low/high exclusions. Unavailable summaries never fall back to raw; median-nearest lines are representatives, not numerical medians.
- `--section-cross-axis-policy none` skips dual-axis queries; tail screening and plots remain available. Explicit `diagnose` computes original foreground-centre
  support in both directions, without changing original values. `either` keeps
  both-selected support, `both` keeps at-least-one-selected support, exported as
  `aN_joint_*`. Both require longest; outer-span+diagnose reports not applicable.
  No iteration or PCA update. Exact centre diagnosis adds seconds per whole mask
  in the locked sample; coarse public scan spacing does not coarsen this map.
- Low/high valley ratios are separate optional controls in `(0,1)`, both off by
  default. Low proposals use Scott/1.25 KDE; high uses fixed64/128 equal-width smoothed histograms (sigma1/2 nearest, endpoint maxima). Candidates are primary/check proposal union; only stable spatial
  consensus intersection is excluded. Original filtered is continuity-only;
  screened summaries add tails without replacing original values. Keep source
  denominators and continuous original support bounds distinct.
- `diagnostics.png` separates original/joint low/high candidate regions and exact
  support classes; six plots per measured object. Max/median are drawn; min stays
  in data. Display histogram bins (up to 64) do not control low-KDE/high-histogram decisions.
  Optional joint section/interval/support-RLE and tail-run exports follow
  `--save-sections`; regular provenance has aggregate evidence without runs.
- `--section-step-px` trades detail for runtime; coarser steps can miss a narrow
  raw peak and reduce local filter references. Point the operator at
  `--visualise` before changing defaults.
- `--section-filter continuity` flags short local upward excursions
  against a 10% including-sample baseline on the selected interval length, with a `3 x 1.4826 x MAD` threshold and
  a fixed `2 px` floor; runs longer than 5% of the scan-offset span stay
  retained. Say plainly that this is an engineering heuristic, that broad bulges
  can be absorbed into the baseline, and that retained runs do not prove the
  absence of appendages.
- `--axes-file` is the editable correction path: export `axes.csv`, edit one
  object's `override_angle_deg`, and re-supply the file. Blank cells keep PCA.
- `--pixel-size-um` or `--calibration-file` add physical units; they never
  improve pixel geometry, and a mixed-view or mixed-scale summary is not one
  anatomical trait.
- `--skeleton-length` adds a largest-component geodesic path; supply
  `--skeleton-prune-length-px` only when the operator wants reviewed branch
  cleanup, and show the raw and pruned evidence together.
- Read `metrics.csv`, `metrics_summary.csv` and `run_provenance.json` together,
  plus `sections.csv`/`section_intervals.jsonl` only when the run used
  `--save-sections`; they are the largest outputs, so only write them on request. Category coverage
  keeps the pre-filter image denominator; a partial run exits nonzero while
  keeping completed tables, and a failed figure is reported per figure.
- `Head` category masks do not establish a mandible-free head capsule. Report
  whole-mask geometry as mask geometry and mark anatomical head length as
  undefined until a target contour is agreed.

### downstream segment

Two consumers of spatial features with different contracts. Route foreground
questions to `discover` and named-part pixel questions to `semantic`; neither
performs automatic measurement, and a semantic region is not an instance.

- `downstream segment discover` — MaskCut-style bounded candidate discovery from
  one frozen block grid; `--max-candidates` is an upper bound, zero candidates is
  a valid prediction, and candidate scores are rank-derived, not calibrated
  probabilities. It never fits a downstream model. `--predictions` switches to
  offline evaluation of a saved product (no model, no RGB).
- `downstream segment semantic train` — one frozen-backbone task head for mutually
  exclusive pixel classes (background plus selected names). Head selection uses
  foreground validation mIoU or Boundary IoU; augmentation and long-tail weights
  are opt-in. Snapshot resume verifies feature, data, void bytes, settings and
  current-format identity before writing.
- `downstream segment semantic train` and `predict` accept ordered multiple
  source blocks through `--feature-layers` or mutually exclusive
  `--feature-layer-preset last|last4|distributed4`. Fusion is selected by
  `--feature-fusion single-stage|same-grid|multi-scale` (default new training
  `single-stage`) and `--feature-aggregation per-layer|mean|concat|weighted-sum`:
  single-source single-stage is identity `per-layer`, multiple-source
  single-stage defaults to `concat`, and B/C require at least two per-layer
  sources. B/C are nonlinear trainable fusion, so B/C+linear is not a linear
  probe of frozen raw features. Only raw per-layer encoder features are cached
  or read from current per-layer spatial products; frozen-backbone runs still
  train, save and select fitted fusion with the head. Discover remains
  single-layer with no fusion controls.
- `downstream segment semantic train` also takes `--select-by miou|boundary-iou`,
  `--boundary-weight`, `--head-arch decoder` (which upsamples) instead of a linear probe, `--head-upsample` and
  `--trainable-blocks/--backbone-learning-rate` (decoder only, final block among
  selected sources, online encoding). Current segmentation artifacts are the one
  unversioned `segment-head` and `segment-training-snapshot` structures, with
  ordered source identity, fusion recipe/state and paired best head/fusion/backbone
  state. Historical numbered heads/snapshots are refused with retrain/restart
  instructions; incomplete caches require re-extraction.
- `downstream segment semantic predict` — restores the fitted branch, selector
  identity, fusion recipe, norm and network size (an explicit `--extract-size` is
  hidden and rejected); omitted selectors/fusion inherit the fitted recipe and
  explicit conflicts fail before output activation. Head final factors refer to
  the original patch grid: C's 4x fusion output is resized to the linear grid or
  decoder factor 2x/4x without a second 4x enlargement. Whole or bounded sliding
  inference; class PNGs always travel with their prediction support. Prediction
  journals record `semantic_fusion_binding = {feature, recipe}`; old or changed
  bindings are refused before activation with a fresh-output-directory message.
  `--min-region-score` (0 disables it) and `--min-region-area-fraction` drop
  low-probability or tiny same-class regions; rejected region pixels become
  background so labels/, objects.csv, counts and crops stay consistent.
  It also supports `--tta-scales` (per-scale softmax then a probability average over
  supporting scales; 4096 windows per scale, 8192 across scales) and
  `--refine-boundaries guided` (RGB-luma guided filter on class probabilities, needs
  original pixels, changes the published masks). With a cache, provide verified
  `--input-images-dir` or explicitly select `--refine-boundaries none`. Linear probes
  require explicit `--head-arch linear`; saved heads are never reinterpreted as decoders.
Audit-corrected contracts: per-object coverage requires matching-class supported predictions; wrong foreground classes do not count. Incomplete reports enumerate all missing/support-gap images with pixel counts and no reduced-subset scores. Crop name collisions are checked for the enabled mode before cleanup; no-crop runs do not reserve generated crop names. Valid resume at the target total epochs republishes best weights without updates, including latest/history/marker in a new branch that can actually resume. Every requested image has eligible/supported/missing pixel counts; absent predictions contribute their whole eligible area to missing totals. Reject portable case/Unicode path aliases before writes. Dynamically added successful keys join the final manifest and all complete-product keys must read back. Targeted software tests and exposed-set metrics are not final scientific/hardware acceptance.

- `downstream segment semantic evaluate` — model-free offline scoring of a saved
  product against an explicit truth list; missing prediction support makes formal
  coverage incomplete rather than shrinking the denominator. Reports pixel IoU/Dice,
  Boundary IoU (2%-of-diagonal inner band), HD95 surface distance and a
  false-negative/false-positive split, per class and per image, so boundary quality is
  separated from gross over/under-segmentation.

Explain the products before suggesting inspection: required numeric `labels/` PNGs retain
class IDs (discovery 0/1). Only requested displays go to product-root `masked/`,
`overlay/`, `crops/`; no automatic previews or extra exports directory.
`--save-masked-image` paints foreground black on original RGB or writes a binary
mask; binary needs no RGB.
`--save-overlay` draws class contours in color, or black/white double contours with IDs on
RGB. Unsupported display
pixels use a gray checkerboard. Source alpha is retained for masked/overlay displays and composited on white so a black mask remains visible on transparent PNG backgrounds. This display-only treatment does not change inference RGB, guided luma, labels or native crop source pixels. `--save-object-crops` selects separate, sheet or megacrops output. Always pass a value: separate writes one tight RGBA crop per region; sheet unions all regions at original relative positions and takes their tight collective source bbox. `--save-object-crops megacrops --megaregion-distance-px 5` writes one such native-resolution crop per spatial group (distance immediately after crop mode). Groups use inclusive nearest foreground pixel-centre Euclidean distance, across classes and transitively; finite and nonnegative; zero joins overlapping masks only. No pixel rescaling, rearranging, gap filling or numerical mask changes. The old bare flag is rejected. Sheet paths are `crops/<source stem>.png`; megacrops paths append `-megaregion-0001.png` etc. Per-object export entries keep source offsets and add crop-relative `sheet_bbox_xywh`; megacrops adds `megaregion_id`. One object stays pixel-identical; zero objects produce no crop. Enabled crop modes need verified RGB. Prediction/evaluation per_image.csv preserves region_count and adds megaregion_count/megaregion_distance_px; regions JSON records group IDs, members and source bboxes. The distance controls grouping even without crops. Spatial groups can merge neighbouring specimens and are not guaranteed specimen counts; count-reference metrics retain region/candidate semantics. Legacy evaluation defaults to 5 px and uses its resolved connectivity. Evaluation metric CSVs group identity/coverage, overlap, foreground errors, boundaries/distances and counts/empty cases, preserving existing values and confusion axes.
JSON `segmentation.counts` is compressed COCO RLE, not an object count.
New artifact paths retain source-relative directories and replace source extensions
(`group/a.jpg` → `labels/group/a.png`, `masked/group/a.png`, `regions/group/a.json`,
`crops/group/a-candidate-0001.png`). Same-stem and generated-path collisions fail
before output cleanup. image_key/truth inputs do not change; all output references
are synchronized. Old masks/ products remain readable without migration.
labels/ is required for numerical evaluation; --save-masked-image controls only masked/.
Use `per_image.csv`/the manifest to associate artifacts with source images. Never rescale label values or combine edited masks with old RLE scores.
The console and timestamped plain-text TeeLogger log report `[Info]` results
and `[Saved]` actual artifacts, including the version/commit header, shell-copyable
Command with explicit CLI options and Requested/Effective settings. Each leaf writes
`logs/downstream-segment-<operation>.log` like sibling commands; training also writes
`logs/epoch_metrics.segment.csv` and `logs/training_curves_segment.pdf`, so older runs
with root `history.csv`/`run.log` cannot resume in place. Training logs report
`encoder_device` and `head_device` separately: the linear head always trains on CPU,
and a spatial cache runs no encoder. Render paths as
strings, not Python objects; resolved head settings stay visible and epoch summaries use one core-metric line. Augmentation foreground/fallback/crop-side and eligible-class-pixel diagnostics remain in epoch CSV only. In-place resume appends; progress stays on stderr, outside the log, and tqdm clears/redraws bars for stage reports.

Semantic train `--categories` defines model channels. Predict `--categories Head` (repeatable exact saved names) filters after full-model prediction, setting unselected labels to background and dropping objects while preserving full class map, IDs and support. Provenance/diagnostics record retained names and crop/group counts follow filtered outputs. Evaluate `--categories Head` selects report classes/foreground averages but loads full-schema truth; Head predictions on another class still count as FP, Head truth predicted as another class as FN. Per-class reports include the global background row plus selected foreground rows; boundary/coverage/AP/count reports concern selected classes. Pixel accuracy and confusion matrices stay full-schema. Foreground error decomposition is selected-set versus rest; explicit count references must describe that subset. Report provenance records scope and warns about categories removed by prediction. Prefer full prediction and evaluation-only selection for inspection. Omission selects all, duplicate names resolve in saved schema order, unknown names fail before cleanup. Neither selector retrains or renumbers classes. `--max-candidates 1` is an explicit single-object cap, not a calibrated
object-presence test; rank-derived scores cannot serve as confidence thresholds.
`--graph-threshold` changes cosine graph edges,
not object confidence. `--min-candidate-area-fraction`
rejects strictly smaller supported candidate pixels / full source-canvas pixels.
It can remove small insects, not large background. Neither control applies to
offline evaluation. CSV annotation_status=complete is read automatically;
`--assume-annotations-complete` confirms no selected labels are missing for rows
without a status. Annotation presence cannot prove completeness; empty rows still
need confirmed_empty=true. Pure prediction needs no completeness declaration.

CPU cost here is a per-stage numerical/postprocessing budget (`--cpus`), not
measure-style image processes. Partial prediction runs keep successful rows and a
retry CSV and exit 1; invalid preflight exits 2 (classify currently maps runtime
errors differently).

- **`downstream segment regions`**: cluster frozen spatial patch descriptors or discover Part-DINO-style regions without training. Patch mode with `--foreground-source full_image` is exploratory background-sensitive clustering, not object discovery; Part-DINO requires alpha/COCO foreground and explicit RGB for cached features. Discovered clusters are region groups, not anatomical part labels. Use single-image mode by default, `--reference-data` for cross-image prototype fitting, `--prototypes` to reuse a saved artifact, and `--predictions` for offline truth evaluation without a checkpoint. Outputs include the prediction product, optional `prototypes.npz`, additive COCO exports, Gate A evaluation tables, reference-overlap/`zero_unit_keys` provenance and `logs/downstream-segment-regions.log`; `--coco-representation merged|components|both` defaults to separate both files and is inactive for offline evaluation; optional `--coco-mask-format rle|polygon|both` defaults to authoritative RLE and adds pixel-edge polygon compatibility JSON; polygon files fill interior holes deterministically and record fidelity/count metadata while RLE stays exact (polygon JSON still needs COCO-to-LabelMe conversion). Optional inspection exports include `--save-masked-image color` (cluster-colored mask on black, cache-safe), `--save-overlay color-fill` (alpha-blended class fills plus contours; needs original RGB via `--input-images-dir` with a cache), and `--save-object-crops separate|sheet|megacrops` (region components; needs RGB). Part-DINO-only resource options (`--region-resolution`, `--ramp-width`, `--watershed-min-distance`, `--min-region-area`) are inactive for patch clustering; original resolution uses their defaults 5/2/10 when omitted. Online `regions` supports in-place `--resume` (incompatible with `--overwrite`) and shows terminal progress; original resolution defaults to 5/2/10 when omitted. `--coco-foreground`/`--foreground-categories` require `--foreground-source coco_truth`; evaluation truth uses `--coco-instances`. Learned fusion routes are unsupported; optional COCO support needs the `annotations` extra.

- **`downstream segment exemplar`**: frozen-feature exemplar matching for a declared reference concept, with explicit operator design/format approval and separate condition reporting; not object detection or instance segmentation. Mask, box, and positive-point references are separate conditions; targets are RGB-only and exclude reference images, calibration images, and held-out-species references. Use frozen RGB targets for online encoding or a compatible shared spatial cache (debiased cache-only runs need a compatible positional-basis artifact; checkpoint debiased runs build it and may `--save-basis`). The shared regions feature resolver supports only single-stage fixed `per-layer`/`mean`/`concat` aggregation; learned/weighted-sum/same-grid/multi-scale fusion and `--region-resolution` are rejected. Official INSID3 prototype-averaging constants (`tau=0.6`/distance `0.4`, `merge_threshold=0.2`, bilinear `>0.5` finalization, no CRF) and the separately identified operator-approved arithmetic-mean score-fusion extension are fixed; rank calibration precedence is independent validation, leave-one-reference-out, then uncalibrated single-reference fallback with recorded omissions. Outputs include task-owned `manifest.json` and `predictions/` masks/support, optional candidate components/COCO/crops/masked/overlay exports (RGB needed for crops/overlay/black), `--counts-reference` with fixed `candidate-components` semantics (online auto-enables component export; offline requires existing declared components), fixed `evaluation/` reports, and shared `--resume` recovery; invalid box/point supports become `invalid_reference` and are removed only when another valid reference remains; empty final masks are `not_found` with full support; never describe candidate components or concepts as anatomical parts or instances. Human reference use starts from `--reference-data refs.csv` plus one `--categories` concept (auto resolves explicit annotation supports, valid RGBA alpha, or requires explicit `--foreground-source full-image` for plain RGB; never guesses background), with `--reference-manifest` reserved for advanced reproducible manifests. Parameter defaults, choices and help live in the runtime schema and the five leaf manuals `docs/commands/downstream-segment-{discover,semantic,regions,exemplar}.md`.

### downstream detect

Axis-aligned box detection over shared OTU-Former spatial features. Categories
define whole insects or named parts with the same architecture; there is no
`whole-insect`/`parts` task switch, automatic split, sliced detection or mask
output. Confirm the explicit train/validation selections and exact COCO
vocabulary before proposing a fit.

- `downstream detect train` — explicit train/validation selections, one
  `--checkpoint` plus `--input-images-dir` or a compatible per-layer
  `--spatial-input`, and `--coco-instances`. Fixed features reject augmentation
  and `--trainable-blocks`; positive tuned blocks train the last N consumed
  source blocks. The fitted model uses DINOv3-style encoder/decoder geometry,
  candidate content (learned by default or `--learn-query-content false`),
  configurable one-to-one/one-to-many query capacities, CDN and RPE width
  (defaults 300/0/100/224), exact CDN when enabled, gradient clipping, EMA
  selection with RPE axis decomposition and SDPA cross-attention, and paired
  `head.pth`/`head_latest.pth` recovery. `--select-by ap|ap50` uses fixed EMA
  one-to-one decoding with score floor 0, cap 100, no NMS and official COCO
  bbox AP. The completed training pair is authoritative for each epoch;
  `logs/epoch_metrics.detect.csv` is refreshed per completed epoch and
  rebuilt/truncated from the pair on resume/recovery, while
  `logs/training_curves_detect.pdf` is generated once after a completed fit
  (no `history.json`; periodic snapshots are root-level
  `head_epoch_{epoch:04d}.pth`). Curves mark the selected-best epoch with a
  dashed line; logs print `selected_best` once and list saved artifacts. Frozen online unaugmented
  fits cache raw feature grids per fit in CPU memory. Resume only a matching
  snapshot in its paired output directory or branch it into a fresh directory;
  changed data, labels, source or fit controls are refused.
- `downstream detect predict` — restores the fitted head and matching online or
  fixed source (using the fitted base input size; no `--extract-size`
  override, extra sizes use `--tta-scales`), publishes `prediction_manifest.json`,
  `images.csv`, `detections.csv`, flat `coco_results.json`, full
  `coco_instances.json`, checksummed per-image numeric units under
  `predictions/`, and optional source-named `overlay/`, `crops/` and `masked/`
  PNGs (`--save-overlay`, `--save-object-crops`, `--save-masked-image`).
  Single-view order is score cap then source clipping then
  inclusive floor then category filter without replenishment; repeatable
  `--tta-scales` uses per-scale candidates, class-aware NMS, final cap and then
  category filter, with a per-view 4096 token budget and no aggregate work cap.
  `--resume` reuses healthy numeric units and rebuilds only damaged work;
  exclude `--overwrite`. Fixed spatial caches are single-view only.
- `downstream detect evaluate` — offline scoring of saved predictions against
  exact truth and COCO annotations without opening an encoder, checkpoint or
  device runtime. Reports official COCO bbox AP/AP50/AP75, AR and area groups,
  per-class/per-image diagnostics, confusion, errors, PR curves and a 0.00–1.00
  threshold sweep. `score-threshold`/`iou-threshold` and threshold curves are
  diagnostic only and never change official AP or select a deployment threshold;
  unlike `predict --min-score` they cannot recover boxes removed before saving.
  Missing truth or incomplete predictions fail coverage instead of shrinking the
  denominator; unavailable classes/areas stay empty, never zero.

Parameter definitions, types, choices and defaults live in the runtime schema and
the bilingual manual `docs/commands/downstream-detect.md`; do not copy a flag
table into the Skill. Training and online prediction use the resolved CPU, CUDA
or MPS device; `auto` prefers CUDA, then MPS, then CPU, and explicit unavailable
accelerators fail rather than silently switching. CPU exact replay is separate
from accelerator runs and resume across device kinds is rejected. If training
is killed or runs out of memory, lower `--batch-size`; combined one-to-many/CDN
self-attention memory scales with batch size when those branches are enabled.

### Strict deterministic execution

`--deterministic` exists only on leaves that execute a PyTorch model or train one: pretrain, finetune, extract checkpoint-image execution, cam, classify train/predict/retrieve/knn/calibrate, segment discover/regions/exemplar/semantic train/predict, and detect train/predict. It sets strict deterministic PyTorch kernels for that invocation and restores prior process flags on exit; unsupported operations and unmet CUDA `CUBLAS_WORKSPACE_CONFIG` prerequisites fail explicitly, and cached spatial reads, ONNX execution, structure-only reports, offline evaluation and CSV-only classify modes reject it. Ordinary mode remains the default and preserves supported fallbacks; strict mode does not disable random augmentation, promise cross-device replay, add TTA, or give exemplar a decorative seed option. Always show the resolved strict device and any explicit failure instead of silently downgrading.

### Downstream batch inference recovery

For classify predict/retrieve/knn and segment semantic predict/inference discover, repeat the exact original request and `--out-dir` with boolean `--resume`. Exclude `--overwrite`. Keep automatically generated `.batch-resume/`; it consumes disk and is private recovery evidence, not a portable feature format. Legacy products remain readable but cannot be adopted without state; use a new directory. Training still takes `--resume SNAPSHOT`. Segment prediction journals bind complete `{feature, recipe}` as `semantic_fusion_binding`; missing or changed bindings refuse before activation with a fresh-output-directory instruction. Offline discover/evaluate/calibrate do not gain batch resume. No simultaneous writers.

Allow execution device/batch/workers/CPU changes, not source bytes or analysis/export options. Resume skips healthy work and retries missing units. A previously missing explicit segment key may acquire its first source digest after restoration; a bound key cannot change. Segment export-only repair skips encoding; changed numeric-generation digests rebuild that image's exports and remove only obsolete owned files. Attached discovery evaluation can restart without inference.

Classification scores each query with one-row float64 shape on both first run and repair; encoding stays batched. Near ties may differ from historical multi-row scoring. Query feature changes invalidate only that query; gallery changes invalidate all consuming ranking/vote/cosine decisions. Saved cosine/both calibration is checked against repaired full-gallery values before live writes and can refuse recovery; manual policies rescore. kNN ties use full-gallery class order. Journaled classification products need their final authenticated receipt before either directory or explicit CSV evaluation can score them; never advise deleting state to bypass completeness checks.

## update

Environment maintenance, not an analysis step: `update --check` is read-only but
contacts GitHub, and installation requires separate environment-change approval.
Never add `--yes` to bypass consent, and never treat `--check` as an install.
