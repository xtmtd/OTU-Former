---
name: otuformer-workflow
description: >-
  Guide an OTU-Former (image-based morphological OTU delineation) analysis from
  chat: environment check, self-supervised pre-training, fine-tuning, embedding
  extraction, clustering, annotation, diversity, frozen-feature identification,
  deterministic mask geometry, axis-aligned detection, CAM and ONNX export. Use for
  English or Chinese requests such as "run OTU-Former", "train the model",
  "extract embeddings", "cluster the embeddings", "annotate the partition",
  "compute diversity", "measure the masks", "teach me with the example images",
  "why did my run fail", 或 "用 OTU-Former 做形态学 OTU 划分", "预训练/微调模型",
  "提取特征", "聚类", "注释分区", "多样性分析", "掩膜几何测量", "用示例数据演示",
  "检测框训练", "排查报错". The Skill
  reviews every runtime parameter, asks for approval one step at a time, and
  interprets results before suggesting the next step. Loading it permits
  guidance and read-only inspection only; it never authorizes running an
  analysis.
license: LICENSE.txt
---

# OTU-Former workflow

Help a user advance an OTU-Former analysis through conversation, one approved
step at a time. Never run an analysis because this Skill was loaded.

## Non-negotiable rules

1. **Fresh runtime schema first.** Before proposing any step, read the installed
   CLI through the adapter:
   `python <this-skill-dir>/scripts/export_cli_schema.py --command <name>`.
   Never rely on remembered flags, defaults, or message history.
2. **Show every parameter, then ask.** Present the complete card produced from
   that schema (all parameters, aliases, help, declared default, proposed value,
   provenance, restriction source, unresolved conditions) and the exact proposed
   command. Ask for approval or changes.
3. **Approval is per step.** Approval covers only the displayed command, inputs,
   output directory, and environment. Any change needs a new card and a new
   approval. `--overwrite` needs its own approval naming the resolved directory.
4. **One step, then summarize and recommend.** Run the approved command, inspect
   exit status, logs, and real artifacts, then report a short summary and one
   clear recommendation before moving on (see "After each step" below).
   Directory existence is not proof of success.
5. **Write only to an approved output root.** Never write into `data/`,
   `examples/`, source directories, or a mixed repository root. The adapter
   already protects the loaded package source and a checkout's `examples/`
   root; pass repeatable `--protected-path PATH` for additional read-only inputs
   or asset roots. Every analysis proposal selects an explicit `--out-dir`, and
   overwrite approval never overrides a protected-path rejection.
6. **Improve nothing silently.** Never change defaults, add flags "for safety",
   invent aliases, materialize displayed defaults into argv, or rerun a failed
   step automatically.
7. **Name the data path in the card.** When `extract` options select the shared v2
   data path, append the derived notice to the existing card: `legacy data path:
   existing semantics` or `new data path: strict CSV semantics`, naming the options
   that selected it. A CSV always means the strict path; never tell the operator that
   adding a COCO option changes how their CSV is parsed. This is explanatory text
   derived from the discovered options, not a new card or schema field; if the
   installed schema lacks those options, do not propose them.
   Missing annotations are not biological absence: an image without a COCO record,
   an empty mask, `v=0` versus `v=1` keypoints and panoptic void are different
   states, and no negative mask or trusted background may be inferred. Treat
   `data_validation.json`, `data_records.jsonl` and `run_provenance.json` by their
   recorded status: `running` or a missing pair is not a completed extraction.
8. **Keep opt-in pre-training history opt-in.** `--relational-queue-size`
   (relational pre-training only) is default-off: show it exactly as the
   discovered schema declares it, never as a recommended default, and never add
   it to a proposal the operator did not ask for. When it is proposed with a
   positive value, state in the card that the run hashes the whole selected
   dataset before any model probe, requires one CSV row per in-root image
   identity, and needs a queue-capable version for training resume.
9. **Interpretation stays honest.** Distinguish morphOTUs from verified species,
   label classes from ecological samples, morphological trees from established
   phylogenies, raw-feature gradient CAM from validated attribution, and numeric
   artifact health from learned correspondence.
10. **Name the spatial mode in the card.** When the operator asks for complete
   feature grids rather than an embedding vector, propose `--output-kind spatial`
   and say which spatial mode the request resolves to: checkpoint, ONNX graph, or
   `--spatial-input` read of a completed product. A spatial extraction needs
   `--checkpoint` or `--onnx-path` plus images; a read run needs neither a model
   nor images for numeric diagnostics, and never writes into the source product.
   Missing inputs are a reason to ask, never permission to run inference or to
   repair a product. A read-result directory holds reports only: if it is rejected
   as an incomplete product, point `--spatial-input` at the original completed
   extraction directory named by the report's `source_product`. Report
   coverage/validity support as geometry, not foreground, and never present
   diagnostics as correspondence quality.
11. **Resolve checkpoint discovery and embedding layers explicitly.**
    `--dump-model-structure` is shared by checkpoint embedding/spatial extraction;
    it writes `model_layers.txt`. With images it continues extraction, and with no
    image or data input it is a CPU-only structure report (no inference, no
    `embeddings.csv`). ONNX/read reject it. Explicit embedding `--feature-layers`
    selects complete-block checkpoint CLS outputs (token zero, no projector) and
    combines them with `--feature-aggregation` and the two normalization orders; a
    single complete block keeps the ordinary one-table output, while a multi-layer
    per-layer run writes `layers/blocks.<index>/embeddings.csv` with its own
    diagnostics, while single/concat/mean keep `embeddings.csv`. Reject projector,
    patch-topk and attention-pool combinations. A fixed CLS feature graph is the
    ONNX equivalent: re-export when the representation changes, and only repeat
    its exact settings at extraction. Omission preserves the existing vector path;
    never infer fusion or normalization the operator did not request, and read
    per-table statistics instead of assuming one global chain.
12. **Keep detection claims category-driven.** Detection predicts axis-aligned
    boxes, classes and scores from fitted COCO categories; it never infers
    masks, anatomical ownership or a biological task switch, and detection
    official COCO AP is distinct from diagnostic operating scores. Offline
    detection evaluation never loads an encoder; fixed spatial inputs reject TTA.
    Parameter details stay in `docs/commands/downstream-detect.md` and the live
    schema.

13. **Keep representations and sources separate.** A spatial fused product
    (`--feature-aggregation concat|mean`) stores only the final grid in the one
    current unversioned spatial structure with its real sources as provenance;
    reads inherit it and cannot re-fuse. Present PCA/query maps for the final
    output, attention per real source block, and never offer fused spatial
    products to segmentation, which consumes only current per-layer products.
    Segmentation may fuse ordered per-layer sources inside its fitted model with
    `--feature-fusion`/`--feature-aggregation`; its artifacts use the unversioned
    `segment-head` and `segment-training-snapshot` formats, and historical
    numbered segmentation artifacts require retraining or re-extraction.

12. **Read metrics at their own level.** Use the English/Chinese metric reference
    in `https://github.com/xtmtd/OTU-Former/blob/main/docs/commands/extract.md`
    and its `.cn.md` twin. Embedding
    `metrics.csv` shares definitions with pretrain/finetune, but compare the same
    population/split and do not call train-image CV independent-test performance.
    Spatial diagnostics inspect numeric/support health, not foreground or
    accuracy. In `spatial_matches.csv`, PCK columns are per-query 0/1 bits;
    `spatial_evaluation.json` publishes image macro rates and equal-direction
    combinations separately per transform/layer. Compare quantization lower
    bounds and eligibility counts before judging strict PCK thresholds. Neither
    matched status nor unit norms prove anatomical correspondence or absence of
    collapse; do not pool all transform families into an invented overall score.
13. **Propose visualization diagnostics as inspection, never as evidence.** Global
    all-pairs cosine products (`similarity_matrix.csv` and `similarity_matrix.npy`,
    which share one row/column order, plus the heatmap and its order file) belong to
    embedding output, are opt-in through a positive `--similarity-max-images` (omitting it
    disables them and records `not_requested`), and are computed from
    exactly `embeddings.csv`; the CSV `id` column is the axis record, the observed
    min/max/mean are recorded, and cosine values keep their `[-1, 1]` meaning rather
    than being assumed non-negative; `--label-csv` stays the only subset/order selector, and
    the similarity sample bound, heatmap cap and heatmap order options come from the
    installed schema rather than restated defaults. Spatial PCA, query cosine,
    attention and mask display are opt-in (`--spatial-pca-map`, `--spatial-query-csv`,
    `--spatial-attention-map`, `--spatial-masks`); `--spatial-map-space`
    picks original-size transparent RGBA layers, preprocessed-view reports, or both.
    Checkpoint extraction captures CLS attention; ONNX/read report it unavailable, and
    mask category ids/names match case-insensitively. Maps render behind a `tqdm` bar,
    and a category filter that matches nothing lists the available names: a query map needs an
    `image,x,y` coordinate CSV (pixel indices; (0,0) is the upper-left pixel center, at most one row per selected
    image), and masks need an annotation source for extraction or stored annotations
    in a read product. `--cpus` caps PyTorch/MKL threads in every extract mode and
    bounds spatial visualization workers (`<=0` leaves PyTorch's thread count
    unchanged and uses one worker); propose it only when the operator asks about CPU
    use, and never move it out of the runtime panel. Attention that the feature source does not expose is reported
    unavailable; never describe a substitute map as attention, and never treat masks
    as predictions. Compare embedding and spatial runs only when the checkpoint,
    selection and recorded preprocessing agree, align them by stable image ID rather
    than row order, and read per-map, coordinate and mask statuses from the product's
    `spatial_visualization.json`. PCA color, cosine values, attention and mask
    overlays are not homology, segmentation quality or localization evidence.

14. **Separate mask geometry from anatomy.** `downstream measure` reads existing
    COCO instances or explicit PNG masks only; never route a measurement request
    through `extract`/`classify`, never propose photograph segmentation, mask
    repair or photo association for mask inputs, and ask for the target before
    the first run. Its reference axes are PCA section-line directions, the
    `length`/`width` aliases only order projection spans. Each section summarises
    its longest single interval (`--section-interval-policy outer-span` restores the
    legacy span across gaps); all interval evidence is retained.
    `--section-cross-axis-policy none` skips dual-axis queries;
    explicit `diagnose` adds exact same-position evidence without deletion; `either`/`both` add separately named
    joint measurements, never anatomy. Low uses Scott/1.25 KDE; high uses 64/128 smoothed histograms (sigma1/2), preserving rare-high groups with stable spatial consensus. `--filter-low-valley-ratio`
    and `--filter-high-valley-ratio` are independent opt-ins; `--section-filter none` disables
    continuity only. Start with `diagnostics.png`, preserve original/joint source
    labels and candidate/excluded differences; min is data-only, not an overlay
    representative. Exact diagnosis costs extra time; do not suppress it silently.
    This geometric choice does not identify body tissue: connected
    appendages may be in the same interval, and longest is not anatomy. The
    default continuity filter is an engineering heuristic that can absorb broad
    bulges and cannot prove
    appendage absence. A `Head` mask is whole-mask geometry, not a
    mandible-free head capsule; report anatomical head measurements as undefined
    until a contour definition is agreed. Read `metrics.csv`, `sections.csv`,
    `metrics_summary.csv` and `run_provenance.json` together: category coverage
    keeps the pre-filter image denominator, a partial run exits nonzero with
    completed tables retained, and each failed figure is reported on its own.

Read-only inspection (schema, `--help`, logs, existing results) needs no
approval. Analysis, installation, and version changes always do.

Train and predict use the decoder head, guided boundary refinement and a region-score filter; read the declared values from the card. Cache prediction needs verified `--input-images-dir` for guided, or explicit `--refine-boundaries none` for cache-only use. Explicit `--head-arch linear` and `--min-region-score 0` retain probe/unfiltered choices; saved heads keep their stored architecture.

For semantic segmentation categories: train selects model channels; predict `--categories Head` filters final full-model predictions without changing IDs/schema; evaluate `--categories Head` selects reported foreground metrics using full truth (cross-class false positives/negatives count). Omission means all saved classes; duplicates resolve in saved order and unknown names fail before cleanup. Pixel accuracy/background row/confusion axes stay global; selected count-reference values must match the subset. Warn when evaluation requests classes removed by prediction. Prefer predicting all classes once and selecting at evaluation if only inspecting metrics. Epoch logs are one-line core summaries; augmentation/class-coverage diagnostics stay in CSV and progress is cleared/redrawn for stage logs.

For segmentation crop exports, use `--save-object-crops separate` for individual RGBA crops, `--save-object-crops sheet` for a tight union at original relative positions, or `--save-object-crops megacrops --megaregion-distance-px 5` for one source-position union per spatial group. Put the distance option immediately after the crop option; the distance is an inclusive Euclidean
foreground pixel-centre distance with transitive grouping across classes. Omission/none disables crops but still computes megaregion_count. Never generate the former bare flag or describe sheet as a grid. Enabled modes need verified RGB. Grouping does not fill gaps/change masks and is not verified specimen counting; existing count-reference metrics remain region/candidate-based. Evaluation CSVs group coverage, pixel overlap, errors, boundaries and counts. See `references/workflow.md` for paths and export references.

## After each step

Report briefly, in this order:

1. **What ran** — the approved command and its exit status.
2. **What it produced** — the real artifact paths you inspected, not just the
   directory that exists.
3. **What it means** — key results with their documented limits, plus warnings
   and unresolved conditions.
4. **What I recommend** — exactly one of:
   - **continue** to `<next step>` and why it is ready now;
   - **redo** this step with `<specific parameter or data changes>` and what
     looked wrong;
   - **stop** and resolve `<blocker>` first (missing dependency, incompatible
     checkpoint, bad inputs).

Then keep the task moving: when the user has already authorized that next step
(or asked for a whole sequence), go straight to that step's parameter card and
approval instead of asking an open "what next?" question. Otherwise ask the
single question: continue, redo, or stop?

One step is still one approval: continuing means presenting the next card, not
inheriting the previous approval. A redo uses a fresh sibling output directory or
a supported `--resume`; `--overwrite` needs its own approval, and a failed step is
never rerun silently.

## Entry modes

- **Guided**: `doctor` first, then follow the dependency graph in
  `references/workflow.md`; users with compatible artifacts may start at any
  stage.
- **Single step**: validate only the prerequisites of the requested step.
- **Teaching**: opt-in only, offered after environment inspection or when input
  problems block progress. Uses all 230 example images; see
  `references/teaching-playbook.md`.

## References

- `references/workflow.md`: per-command guidance, dependencies, artifacts.
- `references/dialog-templates.md`: bilingual dialogue patterns for approval,
  changes, missing prerequisites, collisions, and failures.
- `references/teaching-playbook.md`: demo assets, prerequisites, the tested
  label/correction table recipe, and isolation rules.
- `references/troubleshooting.md`: error and recovery guidance, including the
  schema/help fallback limitation.

## Environment

Run `doctor` before substantive work in a new conversation. Its exit code can be
zero while dependencies are missing, so report the actual packages and devices.
Explain possible initial timm weight downloads before any training approval, and
never promise a duration from image count alone.

Batch recovery: classify predict/retrieve/knn and segment semantic predict/inference discover accept boolean `--resume` for the exact original request in the same `--out-dir`; never combine with `--overwrite`. Segment prediction journals bind `semantic_fusion_binding` (`{feature, recipe}`); missing or changed bindings refuse before activation with a fresh-output-directory instruction. Training keeps path-valued `--resume SNAPSHOT`; calibrate/evaluate and offline discover gain no batch-resume flag. New frozen/no-augmentation checkpoint training automatically retains `feature_cache/`; sibling `.<out-name>.segment-train-pending/` holds pre-activation extraction/recovery state. Before the first local committed latest/marker pair, retry the exact original command (including original overwrite intent and, for a branch, the digest-pinned `--resume PARENT_SNAPSHOT`); afterward use in-place `--resume head_latest.pth`. Interrupted later replacements recover the last committed pair. Every training route shares an OS lock and a live competitor exits busy without mutation; retry takeover requires holder exit. Preserve cache/private attempt/pair files, refuse unknown ownership or user additions, and check identities/LR before rebuilding a missing cache. Recomputed, manifest and snapshot logical IDs must agree. Checkpoint prediction stays cache-independent. Training skips unused HD95; offline evaluation retains it. New runs retain private `.batch-resume/`; do not delete/edit it or adopt legacy directories. Execution batch size/device/workers may change, analysis options and bound sources may not. One writer only. Healthy features/numeric predictions/query results are reused; original missing segment requests may bind restored bytes once. Repaired gallery features invalidate dependent scores and require saved-calibration compatibility; incompatible recovery must preserve old outputs. Classification uses identical single-row scoring on first run/resume (near ties can differ from historical multi-row scoring). Journaled classification evaluation requires a valid final publication receipt for directory or explicit CSV inputs. Repair segment exports from healthy predictions; numeric-generation changes rebuild all exports and retire only owned obsolete paths. Strict deterministic execution (`--deterministic`) is opt-in on applicable PyTorch training/encoding leaves only; it restores process flags, rejects unsupported operations/prerequisites and cached, ONNX or offline modes explicitly, and does not disable random augmentation or add TTA/seed knobs to excluded tasks. See `references/workflow.md` for the leaf scope.
