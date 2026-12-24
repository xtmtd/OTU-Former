# Global CLS Readout and Patch-Pooling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Read the spec and this plan together.

**Goal:** Add opt-in global CLS source selection, fixed/learned aggregation, optional coverage-weighted final-block patch pooling, versioned v2 contracts and fitted readout artifacts, and reproducible training/resume/inference/extraction/export for `finetune` and `downstream classify train`, without changing legacy final-CLS behavior.

**Architecture:** `vision/features.py` owns the verified feature contract (including the strict v2 CLS contract beside v1), `vision/cls_readout.py` owns source capture, aggregation and the shared fitted-module implementation, `vision/readout_artifact.py` owns the immutable semantic artifact and binding codec, and `vision/geometry.py` owns exact per-view patch support. Classify and finetune each own their training loop, optimizer groups, snapshots, heads/checkpoints and publication; CLI parses and orchestrates. ONNX and image extraction reuse the same contract/artifact readers.

**Tech Stack:** Existing Python >=3.11, PyTorch, timm, Typer, NumPy, pytest. No new dependencies, no version-floor change, no spatial schema change.

**Spec:** [Global CLS Readout and Patch-Pooling Design](../specs/2026-12-15-global-cls-readout-design.md). On 2026-12-15 the operator approved the design's intent, behavior scope, shared training-contract amendment, and the concrete §6.2/§6.3 field/digest/artifact proposals and implementation-plan deltas recorded here. This plan owns file mappings, concrete CLI/optimizer/cache/publication decisions, task order and verification gates; do not duplicate the schema text in code comments or command manuals.

**Status:** Reviewed plan with format/policy proposals approved (2026-12-15); awaiting separate operator authorization to execute. This planning turn authorizes no implementation or commit.

## Approval and Execution Gates

1. **Feature-contract proposal (§6.2): approved 2026-12-15.** The exact CLS contract-v2 fields, strict parser dispatch, v1/v2 decision table, representation descriptor rules, patch-pool coverage semantics and canonical digest are approved as recorded in the design. Task 1 must verify them against the existing parser, export graph metadata and provenance readers; any contradiction stops implementation for owner resolution rather than adding a fallback schema.
2. **Artifact/format proposal (§6.3 and concrete deltas): approved 2026-12-15.** Approved: the readout artifact envelope (including fixed-aggregation artifacts with omitted `fitted_state` and zero-byte-state digest), `fitted_state` hash encoding, semantic `artifact_digest`, immutable naming, relative-path/export-root resolution and reader behavior; finetune versus standalone encoder `feature_context` semantics; classify head `format_version=3` and `training_snapshot_version=3` (including `source_cache_identity`/`best_readout_binding`); finetune checkpoint `readout_binding` and `v2_readout_supcon`/`v2_readout_prototype` optimizer layouts; ONNX companion metadata key `otuformer.global-readout.binding.v1` with byte-for-byte sidecar copy, graph-root binding resolution, deterministic `otuformer_cls_layer_weight_logits` initializer equality and dataflow-use verification; and the `extract` product `fused_readout.csv` with its provenance fields. Any later change requires explicit owner approval.
3. **Operator authorization to execute this plan and its task-by-task commits remains required.** Planning/format approval does not authorize runtime code, experiments, formatting changes, push, tag or release.

If implementation finds a contradiction with the approved contract or an owner document, stop before the affected edit and report instead of implementing a fallback shape.

## Global Constraints

- Follow the [master design §2.2/§3](../specs/2026-03-29-otuformer-design.md), [reusable training contracts](../specs/2026-12-11-reusable-architecture-and-training-contracts-design.md), [artifact compatibility policy](../specs/2026-12-10-artifact-and-table-contracts-design.md), [spatial feature reading §13](../specs/2026-11-12-spatial-geometry-features-design.md), [downstream classification](../specs/2026-11-24-downstream-classification-design.md), [training controls and classify backbone adaptation](../specs/2026-12-13-training-controls-and-classify-backbone-design.md), [testing policy](../specs/2026-11-07-development-testing-policy.md), [documentation conventions](../specs/2026-09-29-otuformer-documentation-conventions-design.md), [run logging](../specs/2026-12-10-cli-output-and-run-logging-design.md), and [workflow Skill owner](../specs/2026-09-30-otuformer-workflow-skill-design.md). Link to owners; do not restate their general rules.
- **Legacy preservation:** default final CLS and explicit `last` + `per-layer` without patch remain CLS contract v1 with the exact existing identity, serialization, head/checkpoint formats and resume behavior. A v1-only reader must reject v2; a v2 reader never infers semantics from width, `feature_id`, filename or missing fields. No spatial product schema changes.
- **Allowed readouts:** `last`/`last4`/`distributed4` source presets from the existing shared resolver in `vision/features.py`; `last` permits only `per-layer`; multi-source presets permit `mean`, `concat`, `weighted-sum`; `patch_pool` is optional for every permitted CLS choice. Reject `last4`/`distributed4` below depth 4 and reject unsupported combinations before output mutation or optimizer restore. `last4` and `distributed4` remain distinct identities even when their paths coincide at depth 4.
- **Normalization:** capture complete-block outputs before `backbone.norm`; apply that norm independently once to each selected CLS source and once to the final-block patch tokens before pooling. Never double-normalize the final block; never conflate final norm with L2. `last`+`per-layer` keeps the v1 final-normalized CLS path exactly. CLS-plus-patch permits only `l2: false` / `l2_order: per-layer`; reject any enabled L2 before output. `norm` is exactly `backbone` for v2; `norm: none` is invalid.
- **Patch pooling:** only spatial patch tokens after the verified prefix/register count; coverage-weighted mean using each patch cell's fractional valid non-padding support from the exact realized transform trace. No foreground masks, approximate center-point tests or evaluation-geometry fallback for training/augmented views. Reject a view/sample with no positive valid support. Capture once per view/branch, preserving the existing forward, gradient, masking/detach and RNG behavior.
- **Deliberate scope boundary:** the research note's §7.3 is background, not a normative requirement. This plan implements the design's selected first-stage candidate: the CLS preset selects the CLS branch's ordered read blocks, the optional patch branch is fixed to a pooled final complete block, and `trainable_blocks` independently selects gradient scope; no multi-layer patch source selection or multi-layer patch weighted sum is added. Clarify this boundary in all user documentation; any broader shared-selection candidate needs a separate design.
- **Version domains are independent:** CLS schema v1/v2, classify head format v1/v2/v3, classify snapshot v1/v2/v3, classify adapted-encoder format, and spatial product v1/v2 do not substitute for one another. Existing v1/v2 formats and readers keep their exact behavior.
- **Input modes:** all v2 readout choices require checkpoint plus images (online encoding). `--embeddings`/feature tables may select only existing single-vector v1 identities. Reject incompatible combinations for every classify leaf and finetune before output mutation.
- **Shared code, task-owned state:** only deterministic semantics and the fitted module implementation are shared. Each workflow owns its fitted `layer_weight_logits`, optimizer state, task head, snapshots and publication. Never infer weights from width or a feature id; never share fitted state across workflows.
- **Placement and dependencies (master design §2.2/§3):** keep all new behavior in existing domain packages; CLI parses/orchestrates and core modules remain importable without CLI. `vision/features.py`, `vision/cls_readout.py`, `vision/readout_artifact.py` and `vision/geometry.py` import neither `training`, `downstream`, `embedding` nor `cli`; `embedding/cls_readout_extractor.py` imports shared vision/data/training helpers but not `downstream` or `cli`; task modules import vision, never the reverse; no cycles. Share behavior only where both real callers need identical semantics; do not add a generic head/trainer framework, wrapper layer or convenience package.
- **Scope limits:** do not change pretraining objectives, segmentation, CAM, spatial products schema, unrelated extract/export legacy routes, defaults or experiments. Do not add arbitrary block lists, projector use in readout, foreground masks, learned patch pooling or cross-task fitted state.
- **Locals and docs:** code, comments, local design/plan text in English. Update English/Chinese command manuals and workflow Skill only when delivered behavior exists. Do not rewrite historical plans or the morphology research note. No new generic head/trainer framework or arbitrary layer lists. Test modules follow the testing policy: no imports from another `test_*.py`; put reusable helpers in the domain's owned support module, and keep exact CPU checks on CPU with the reason beside the device setting.
- **Task commits (operator instruction):** after execution is separately authorized, complete and verify each task, then create exactly one task-sized local Conventional Commit staging explicit paths only. Do not bundle tasks. Any subsequent revision/commit of a completed task requires operator approval before committing. No push, tag, version change, release or plan/design-document commit without approval. A failed or partial task is not committed as complete.
- **Gates:** run only the named files/node IDs below; do not run the full suite, unrelated training suites, performance measurements or experiments without separate permission. Report skipped device/backend paths as unverified.

## Review Focus

1. **Depth-4 identity and invalid depth:** `last4` and `distributed4` resolve to the same `blocks.0..3` at depth 4 but must persist distinct preset identities; depth 3 must fail before output creation, cache population or optimizer restore. Task 1 and Tasks 4/6 test both.
2. **Final-norm count:** the final selected block must not pass through `backbone.norm` twice when the multi-layer capture path is used; `last`+`per-layer` must remain numerically identical to legacy final CLS and patch tokens must receive the norm exactly once before pooling. Task 1 asserts tensor equality and hook invocation counts.
3. **Exact support geometry:** center-crop gives full support; padded/rotated/affine views must use the exact realized trace and fractional patch coverage, with no fallback to evaluation geometry or patch-center sampling. A zero-support sample must fail. Task 3 tests all transform families and RNG/tensor parity.
4. **Frozen/trainable source reuse:** a frozen encoder may cache source vectors by exact view/encoder identity and recompute aggregation each optimizer step; a trainable encoder must re-encode every current view per optimizer step/validation pass. Task 4 spies on encoder calls and weights and proves resuming trainable runs never restores stale sources.
5. **Pairing and missing-state failures:** every v2 head/checkpoint/snapshot/ONNX product must fail closed on missing/mixed/corrupted readout artifacts, wrong run/epoch/update, wrong contract/context, wrong logits length, non-finite tensors, `..`/absolute artifact paths or an interrupted publication. Fixed-aggregation v2 readouts still require a bound artifact whose `fitted_state` is omitted and whose digest is the zero-byte state hash; a missing artifact is rejected. A weighted-sum ONNX graph must contain the exact sidecar `layer_weight_logits` initializer (not a different or rounded copy), use it on the computation path producing every declared output (a correct-but-unused or bypassed initializer fails), and export sidecars are byte-for-byte copies preserving the original run/epoch/update/digests. Tasks 2, 4, 5, 6 and 7 cover these.

## File and Dependency Map

| Owner | Files and responsibility |
|---|---|
| Constants | `src/otuformer/constants.py`: preset/aggregation/format/schema-key constants shared by CLI schema and domain code; no behavior. |
| Shared readout contract | `src/otuformer/vision/features.py`: v1 unchanged; adds `ClsReadoutContract`, descriptors, strict v2 parser/serializer/digest, choice/version resolution next to `FeatureContract`/`resolve_cls_feature_contract`/`cls_feature_contract_sha256`; uses existing verified backbone helpers and `resolve_block_preset`; imports no training/downstream/CLI. |
| Shared readout runtime | `src/otuformer/vision/cls_readout.py` (new): `ClsReadoutSources`, `capture_cls_readout_sources`, `ClsReadout` fitted module; pure deterministic capture/aggregation plus task-owned parameter module. Uses `vision.features` and geometry; imports no training/downstream/CLI. |
| Shared artifact | `src/otuformer/vision/readout_artifact.py` (new): artifact envelope, fitted-state canonicalization/digest, feature-context validation, relative-path binding, atomic reader/writer. Imports contract and geometry, no CLI/training. |
| View support | `src/otuformer/vision/geometry.py`: exact `patch_support_weights` helper next to `pixel_support`/`patch_reduce`; existing geometry semantics unchanged. |
| Support-aware views | `src/otuformer/embedding/record_dataset.py`, `src/otuformer/training/dataset.py`: opt-in support weights/trace path preserving default tensor/label/RNG behavior. |
| Classify training/inference | `src/otuformer/downstream/classify/{features,head,snapshots,commands,context,recovery}.py`: v2 source/cache path, head v3, snapshot v3, optimizer group, publication, all classify leaf validation; `src/otuformer/cli/downstream_classify.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`: options, preflight and schema. |
| Finetune | `src/otuformer/training/{finetune_loop,finetune_support,reporting}.py`, `src/otuformer/cli/finetune.py`, `src/otuformer/cli/constraints.py`: readout-aware forward/loss, optimizer group/layout, checkpoint/resume/binding, metric evaluation. |
| Extraction/export | `src/otuformer/embedding/cls_readout_extractor.py` (new), `src/otuformer/embedding/extractor.py`, `src/otuformer/vision/export.py`, `src/otuformer/cli/{extract,export}.py`: fused-readout extraction and v2 ONNX metadata/parity/readers. |
| Documentation | `docs/commands/{downstream-classify,finetune,extract,export}.{md,cn.md}`, `skills/otuformer-workflow/references/workflow.md` only where fixed final-CLS statements become false; `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py`. |

Dependencies: Task 1 -> Task 2 -> Task 3 -> Tasks 4 and 6; Tasks 4 -> 5; Tasks 1/2/4/6 -> 7; Task 8 follows delivered surfaces; Task 9 closes evidence. Execute sequentially; no concurrent writers. Later tasks touch only listed paths and report earlier defects instead of silently repairing them.

## Bounded In-Repository Inventory

Repeat these bounded searches before each task and record new callers in the task notes; the index may have changed.

- `rg -n "FeatureContract|resolve_cls_feature_contract|cls_feature_contract_sha256|to_cls_json|cls_feature_schema_version|resolve_block_preset|PATCH_BLOCK_PRESETS" src tests`
- `rg -n "FINAL_CLS|_final_cls_features|trainable_blocks|NUMERIC_MODES|training_snapshot_version|HEAD_FORMAT_VERSION|encoder_binding" src/otuformer/downstream/classify src/otuformer/cli/downstream_classify.py tests/downstream`
- `rg -n "MetricDataset|_ConservativeTransform|transform_with_geometry|patch_support|pixel_support|patch_reduce|return_geometry" src/otuformer/training src/otuformer/vision tests`
- `rg -n "finetune_epoch|optimizer_groups|_OPTIMIZER_LAYOUT_GROUPS|metric_head_lr|lr_schedule_state|save_checkpoint" src/otuformer/training/finetune* src/otuformer/cli/finetune.py tests/training`
- `rg -n "otuformer.embedding.features|metadata_props|read_cls_feature_onnx_contract|export_report|use_projector_output|resolve_checkpoint" src/otuformer/vision/export.py src/otuformer/embedding src/otuformer/cli/extract.py src/otuformer/cli/export.py tests/vision/test_export.py tests/spatial/test_spatial_onnx.py`
- `rg -n "feature-aggregation|final CLS|final-cls|token-mode|trainable-blocks|use-projector-output" docs/commands skills tests/docs`

Known starting points: `vision/features.py` v1 contract/resolver/serializer/digest; `vision/geometry.py`/`geometry_support.py` pixel/patch support; `embedding/record_dataset.py::RecordImageDataset`; `training/dataset.py::MetricDataset`, `_ConservativeTransform`, `_SharedEvalView`; `classify/features.py::extract_final_cls`, `online_batches`, `AugmentedImageDataset`; `classify/head.py::fit_linear_head`, `save_head`, `load_head`; `classify/snapshots.py::prepare_resume`, `fit_state_for_version`, `save_snapshot`; `classify/commands.py::run_train`, `_publish_deployment`, and the four inference leaves; `training/finetune_loop.py` forward/save loop; `finetune_support.py` optimizer layouts and LR descriptors; `vision/export.py::_prepare_cls_feature_export`, `_export_cls_features`, `read_cls_feature_onnx_contract`; `embedding/extractor.py::match_onnx_feature_request`, `_extract_with_onnx`; `cli_schema.py` command option lists and exporter tests.

## CLI Surface and Defaults

These names are decided here for both workflows (and reused by extraction/export where noted). Explicit versus omitted is tracked through existing CLI `ParameterSource`/explicit-source machinery; a parser default is never treated as an explicit request.

| Option | Commands | Values and resolved default | Validation |
|---|---|---|---|
| `--feature-layer-preset` | `finetune`, `downstream classify train` | `last|last4|distributed4`; omitted means legacy final CLS (v1). Explicit `last` alone is still v1 when the other two are omitted/`per-layer`/off. | Resolve against actual block depth before output. `last4`/`distributed4` require `D >= 4`. |
| `--feature-aggregation` | same | `per-layer|mean|concat|weighted-sum`; omitted resolves `per-layer` only for legacy/`last`. For `last4`/`distributed4`, aggregation must be explicitly supplied. | Reuses the existing feature option name for the same ordered-combination role (`per-layer|mean|concat`); `weighted-sum` is the training-only learned value. `last` permits only `per-layer`; multi-source presets permit `mean`, `concat`, `weighted-sum`. Reject incompatible pairs before output. |
| `--feature-patch-pool` | same | Boolean flag, default off. | Requires checkpoint+images online path; allowed for every permitted CLS choice; CLS-plus-patch requires L2 disabled. |
| `--readout-artifact` | `downstream classify retrieve`, `downstream classify knn`, `extract`, `export` | Path to an `otuformer.global-readout.v1` artifact. Required for headless v2 classify retrieval/kNN, checkpoint-based v2 `extract`, and v2 ONNX `export`. A v2 ONNX `extract` discovers its paired sidecar from the graph metadata binding relative to the graph's directory; an explicitly supplied path must resolve to that exact artifact. | Reject with `--embeddings`, spatial/legacy-only modes or conflicting head binding. `predict`/`calibrate` discover the artifact from the v2 head's relative binding; no duplicate path option is added there. |

Optional/absent readout settings persist only when the resolved choice uses v2. A v1 default or explicit `last`+`per-layer` run keeps existing v1 saved settings/snapshots/heads unchanged; explicit `mean`/`concat`/`weighted-sum` or `last4`/`distributed4` or patch pooling selects v2 and writes the v2 contract/artifact records.

## Resolved Fusion-Optimizer and Update Policy

This settles the design's fusion-parameter learning contract without adding a new LR flag.

| Workflow | Fitted parameter | Optimizer owner/group | LR and weight decay | Update cadence and schedule interaction | Resume state |
|---|---|---|---|---|---|
| classify | `layer_weight_logits` shape `[n_cls_sources]`, finite canonical `float32`, only for `weighted-sum`; softmax applied at use | New AdamW group `readout` appended after existing `head`/`backbone` groups; existing group names/order for v1/v2 legacy runs unchanged | Base LR = `--learning-rate` (head LR); `weight_decay` = `--weight-decay`; no new CLI option | One update on every successful optimizer step alongside head/selected backbone blocks; existing `--lr-schedule` scalar multiplier applies uniformly through the per-group ledger (new group has its own ledger entry/descriptor); CB-DRW only reweights the loss and never changes cadence or group membership; skipped/empty batches never update | The v3 snapshot stores logits, binding identity and the LR/optimizer group descriptor; resume validates exact group names/order/base LRs before optimizer loading |
| finetune | same canonical `float32` parameter, owned by the metric task | New AdamW group `readout` appended after existing groups; new layout names are `v2_readout_supcon` (3 groups: backbone, projector, readout) and `v2_readout_prototype` (4 groups: backbone, projector, zero-decay prototype, readout) | Base LR = `--metric-head-lr` when supplied, else `--finetune-lr`; `weight_decay` = `--weight-decay` | One update per successful optimizer step; SupCon skipped batches do not update and do not consume LR progress (existing rule); same scalar schedule multiplier/group ledger; CB-DRW reweights CE only | Each saved v2 checkpoint stores the exact current logits + `readout_binding`; resume restores from the bound artifact and validates group layout before loading optimizer state |

In classify's frozen `trainable_blocks=0` v2 path, the affine classifier keeps its historical CPU float64 calculation and the readout group keeps canonical float32 logits on CPU; aggregation casts logits to the feature dtype for the forward pass and backpropagates to the float32 parameter. For `trainable_blocks>0`, all v2 fit parameters run on the resolved device in float32 as the existing online path. Fixed aggregations create no readout parameter and no readout group; their snapshots/checkpoints still create and bind a v2 artifact (omitted `fitted_state`, zero-byte-state SHA-256) because representation identity changed; a missing artifact is rejected.

## Per-View Support and Cache Identity

- `vision/geometry.py::patch_support_weights(trace, *, grid_hw, patch_hw) -> np.ndarray` computes exact per-patch valid support from the realized trace: per-pixel `coverage * validity` intersection with the realized valid/non-padding domain, averaged over each patch cell (`float32`, values in `[0,1]`, shape `[grid_h, grid_w]`). It rejects a trace whose total valid weight is not positive. It does not use foreground masks, patch centers or evaluation geometry as a substitute.
- Support traces come from the same sampled operation path already used by each view: classify eval uses `geometry.build_eval_view`/`_SharedEvalView`, classify augmentation uses `_ConservativeTransform.transform_with_geometry` or `_PretrainViewTransform.transform_with_geometry`; finetune `none` uses the eval trace, `conservative` uses `_ConservativeTransform.transform_with_geometry`. The traced and untraced calls must produce identical tensors and consume identical RNG state. A transform without an exact trace capability is rejected in preflight rather than approximated.
- For `frozen encoder` classify v2, cached source values are per-row post-final-norm CLS source vectors and (when enabled) the post-final-norm coverage-pooled patch vector; aggregation is recomputed with current fusion weights each step/evaluation. The cache identity includes contract digest, encoder bytes/identity, branch, input geometry/preprocessing, augmentation recipe/seed/view epoch, ordered source paths and per-view support-weight digest. Training-augmentation-disabled caches are encoded once; augmentation-enabled training re-encodes the fresh view once per epoch and reuses only within that epoch; validation uses one deterministic extraction per run. No cache tensors are persisted in snapshots: the snapshot records/validates the cache identity metadata and resume recomputes deterministic sources from validated inputs. Trainable encoders (`trainable_blocks>0`) cache nothing and re-encode each current train/validation view with current parameters.

## Field and Producer/Reader Test Map

The exact field names/types are the approved §6.2/§6.3 contract (2026-12-15); the following is the implementation ownership map and prevents silent fields.

| Field group | Producer | Readers/validators | Owning tests |
|---|---|---|---|
| Contract v2 `kind`, `cls_feature_schema_version`, `layers`, `input_hw`, `patch_hw`, `prefix_tokens`, `norm`, `norm_module`, `l2`, `epsilon`, `normalization`, `model_identity`, optional `position` | Task 1 resolver uses existing verified backbone helpers; Tasks 4/6/7 instantiate | Task 1 strict parser; Tasks 2/4/5/6/7 artifact/head/export/extract validation | `tests/vision/test_cls_readout_contract.py` (round-trip, unknown/missing/extra fields, version mismatch, depth/preset paths, norm/L2 errors) |
| Contract v2 `source_preset`, `aggregation`, `norm_order`, `l2_order`, `patch_pool`, `representations` including `cls_layer_slices` | Task 1 resolver; Task 4/6 resolved run settings; Task 7 export/extract metadata | Task 1 strict parser/width/slice validation; Tasks 2/4/5/6/7 readers; Task 7 ONNX reader | `tests/vision/test_cls_readout_contract.py`, `tests/vision/test_cls_readout.py` (widths/slices/order, last+patch and multi+patch, weighted-sum distinct identity) |
| `cls_feature_contract_sha256` (existing v1/v2 dispatch) | Task 1 canonical JSON digest using the existing function/name; Task 2 stores in artifact/binding; Tasks 4/6/7 persist/bind | Task 1 parser reader recomputation; Tasks 2/4/5/6/7 reject mismatch | contract/artifact tests; legacy v1 digest unchanged asserted in Task 4/6 |
| Artifact `format`, `run_id`, `selected_epoch`, `update_count`, `feature_contract`, `feature_contract_sha256`, `feature_context`, `fitted_state`, `fitted_state_sha256`, `artifact_digest` | Task 2 codec; Tasks 4/6/7 boundary builders; Task 4/6 training state; Task 7 extraction/export. Fixed aggregations create the artifact without `fitted_state` and with `fitted_state_sha256 = sha256(b"")`; weighted-sum carries `fitted_state.layer_weight_logits`. | Task 2 validator; Tasks 4/5/6/7 loaders reject unknown format/version, missing/mismatched pair, wrong run/epoch/update, nonfinite/wrong-shape logits, a weighted-sum artifact without logits, a fixed artifact with logits, or hash mismatch | `tests/vision/test_readout_artifact.py` (field set/types, fixed-artifact absent-state/zero-byte hash, weighted-sum state, tensor canonicalization, duplicate/dtype/nonfinite rejection, reserialization stability, mutation changes digest) |
| `feature_context` subkeys `encoder_sha256`, `encoder_format`, `branch`, `input_hw`, `eval_transform`, `patch_hw`, `patch_grid_hw`, `prefix_tokens`, `register_tokens`, `source_checkpoint_sha256`, `adapted_backbone_sha256` | Task 2 shared context builder/validator; Task 4/6 actual-context builders; Task 7 export/extract | Tasks 2/4/5/6/7 compare against actual loaded encoder/checkpoint/preprocessing; reject context mismatch | artifact tests plus classify/finetune/extraction tests for moved-run and changed-encoder/preprocessing rejection |
| `readout_binding` exact fields and relative `artifact_path`; immutable filename; staged publication; ONNX byte-for-byte sidecar copy and export-root resolution; legacy no-binding path | Task 2 binding/name/publish helpers; Task 4 head/snapshot publication; Task 6 finetune checkpoint publication; Task 7 export sidecar binding | Task 2 reader; Tasks 4/5/6/7 loaders; v1/v2 legacy readers keep exact old behavior | artifact tests (traversal/absolute/symlink rejection, moved complete dir, mixed/missing pair, interrupted staging, preserved run/epoch/update/digests) plus workflow publication and ONNX relocation tests |

`feature_context` semantics fixed for implementation: `encoder_sha256`/`encoder_format` identify the actual encoder state fed to the readout at the artifact boundary. For standalone encoder products, they are the file-bytes SHA-256 and format discriminator: classify `trainable_blocks>0` uses the selected `encoder.pth`; classify `trainable_blocks=0` uses the input checkpoint (its final-CLS format discriminator or literal `"legacy-checkpoint"`). Finetune has no separate encoder file and a checkpoint-file digest would be self-referential, so `encoder_sha256` is the canonical sorted tensor-state digest of the selected checkpoint's actual backbone state with `encoder_format="otuformer.backbone-state.v1"`; this is the adapted encoder state used at inference, never the initialization encoder. `source_checkpoint_sha256` is always the initialization source checkpoint file SHA-256 recorded by the workflow. `adapted_backbone_sha256` is the canonical sorted backbone-state digest iff any backbone parameter was trainable (classify `trainable_blocks>0`; finetune with any trainable backbone parameter) and `null` otherwise; for trainable finetune it necessarily equals the embedded `encoder_sha256` while `source_checkpoint_sha256` remains the source lineage. Readers validate every value against the actual loaded model/checkpoint/preprocessing and the contract; provenance-only values must match the checkpoint's recorded provenance, never be guessed.

## Normative Conflict Map

Every conflicting clause named by design §8 is mapped to an approved replacement, an explicit retained exception, or recorded owner approval (2026-12-15).

| Owner clause | Resolution in this plan |
|---|---|
| [Downstream Classification](../specs/2026-11-24-downstream-classification-design.md) §1 exclusion of checkpoint-path multi-layer concatenation and §4.2/§5.1 final-normalized-CLS-only head input | Replaced only for explicit approved CLS v2 readouts selected on the checkpoint+images route; default/explicit-`last` v1 behavior, CSV/head-v1 paths, classifier/metric ownership and distance-threshold warning remain. Head v3/artifact binding is approved (2026-12-15) as recorded in the design/plan. |
| [Training Controls and Classify Backbone](../specs/2026-12-13-training-controls-and-classify-backbone-design.md) non-goal "No classify feature-layer expansion" and final-CLS-only cache/head/product/extraction restrictions | Replaced only for named `last`/`last4`/`distributed4`, defined aggregations and optional patch pooling, which select v2 output; no arbitrary layers, projector, generic head framework or CSV multi-source training. Backbone freeze, LR/schedule/CB-DRW controls, selection/stopping, numeric-mode baseline and v1/v2 legacy snapshots retain their existing rules; new v3 snapshot/head formats are approved (2026-12-15). |
| [Spatial Geometry and Feature Reading](../specs/2026-11-12-spatial-geometry-features-design.md) §13 and the feature-contract owner | Adds only the design-scoped CLS contract-v2 domain (§6.2) and its strict parser/identity/tests; CLS v1 serialization/digest and spatial product schemas v1/v2 are unchanged. Exact v2 fields/digest are approved (2026-12-15) and must be verified against existing readers in Task 1. |
| [Artifact compatibility policy](../specs/2026-12-10-artifact-and-table-contracts-design.md); concrete readout/head/snapshot contracts remain with the global CLS design §6.3 | Adds only the immutable `otuformer.global-readout.v1` artifact, classify head v3/snapshot v3 bindings, finetune bindings, ONNX companion binding/sidecar and `fused_readout.csv` product required by the approved design; no general artifact migration or spatial/table schema change. Exact payloads, versions, publication, provenance and reader rules are approved (2026-12-15). |
| [Reusable Training Contracts](../specs/2026-12-11-reusable-architecture-and-training-contracts-design.md) shared learned-fusion and CLS-plus-pooled-patch clauses | Applied through the shared-amendment scope approved 2026-12-15; general feature-reading, fidelity/resume and optimizer ownership policy is linked, not restated. Task-specific fusion LR/weight-decay/update/schedule/CB-DRW policy is in the table above, not a new shared framework. |
| [Master Design](../specs/2026-03-29-otuformer-design.md) §2.2/§3 and [Testing Policy](../specs/2026-11-07-development-testing-policy.md) | New behavior stays in existing domain packages with acyclic `vision -> (no domain/CLI)`, `training/downstream/embedding -> vision`, `cli -> domain` direction; core modules remain CLI-free. Tests live under their primary domain, use real tiny integrations and CPU-exact/`auto` device rules, and report unverified accelerator/external paths. Documentation updates are limited to delivered command/Skill surfaces. |

## Implementation Tasks

### Task 1: Version the CLS v2 contract and shared readout semantics

**Files:**
- Modify: `src/otuformer/constants.py`
- Modify: `src/otuformer/vision/features.py` (add v2 CLS contract beside v1; v1 behavior unchanged)
- Create: `src/otuformer/vision/cls_readout.py` (runtime capture/aggregation/fitted module)
- Modify: `src/otuformer/vision/geometry.py` (only the new support-weight helper; existing geometry untouched)
- Create: `tests/vision/test_cls_readout_contract.py`, `tests/vision/test_cls_readout.py`
- Test: `tests/spatial/test_spatial_geometry.py` (new support-weight nodes only)

**Interfaces:**
- Produces in `constants.py`: `CLS_READOUT_PRESETS = PATCH_TARGET_PRESETS` (same shared preset tuple, no duplicate authority), `CLS_READOUT_AGGREGATIONS = ("per-layer", "mean", "concat", "weighted-sum")`, `CLS_FEATURE_SCHEMA_VERSION = 2`, `CLS_FEATURE_METADATA_KEYS = ("otuformer.embedding.features.v1", "otuformer.embedding.features.v2")`, `READOUT_ARTIFACT_FORMAT = "otuformer.global-readout.v1"`.
- Produces in `features.py`: `ClsReadoutChoice` (`preset`, `aggregation`, `patch_pool`, `contract_version`); `resolve_cls_readout_choice(preset: str | None, aggregation: str | None, patch_pool: bool = False) -> ClsReadoutChoice`; `ClsReadoutContract` dataclass with `to_cls_json()`, `from_json(payload)`; `resolve_cls_readout_contract(encoder, image_size, choice, *, normalization, model_identity, l2=False, epsilon=1e-12, position=None) -> ClsReadoutContract`; extend existing `cls_feature_contract_sha256(contract: FeatureContract | ClsReadoutContract) -> str` to dispatch by version without changing v1 output.
- Produces in `cls_readout.py`: `ClsReadoutSources` dataclass holding `cls_layers: tuple[Tensor,...]` and `patch_pooled: Tensor | None`; `capture_cls_readout_sources(encoder, contract, images, *, patch_support: Tensor | None) -> ClsReadoutSources`; `ClsReadout(nn.Module)` with constructor `(contract, fitted_state: Mapping[str, Tensor] | None = None)`, `forward(sources) -> Tensor`, `fitted_state() -> dict[str, Tensor]`.
- Produces in `geometry.py`: `patch_support_weights(trace, *, grid_hw, patch_hw) -> np.ndarray`.
- Consumes: existing `vision.features.resolve_block_preset`, `_norm_module`/`_normalizes_last_dim`, `FeatureContract` v1 helpers; existing `geometry.pixel_support` and `geometry_support.patch_reduce`. Do not change `FeatureContract` v1 serialization/digest or spatial schema behavior.

- [ ] **Step 1: Write failing contract and geometry tests**

In `tests/vision/test_cls_readout_contract.py` assert: legacy/omitted choice resolves v1; explicit `last`+`per-layer`+no-patch resolves v1 with the same identity; `last4`/`distributed4` with each multi-source aggregation and patch on/off resolves v2 with exact ordered sources/representations/widths/slices; depth 4 preserves distinct preset identities; depth 3 fails; `last` with `mean`/`concat`/`weighted-sum` or `norm: none` or CLS+patch with L2 fails; strict parser rejects missing/extra/unknown fields, mismatched version/marker, invalid descriptor tokens/sources, non-final patch source, malformed/overlapping/non-covering slices, wrong widths; canonical digest changes only with semantic field changes and is stable across key insertion order/JSON formatting; v1 `FeatureContract` digest/serialization is byte-identical to pre-change fixtures.
In `tests/vision/test_cls_readout.py` use a tiny 12-block ViT-capable test backbone: capture selected blocks before final norm in one forward; final norm called once per selected CLS source and once for patch tokens; `last`+`per-layer` output equals the legacy final-normalized CLS bit-for-bit; `mean` equals per-source normalized mean; `concat` order and channel boundaries; weighted-sum with zero logits equals mean, logits shape/initialization and softmax gradient behavior, distinct identity from mean; patch pooling weights partially covered patches fractionally, spatial-only token selection excludes prefix/registers, pooled patch norm occurs once and is appended after CLS including `last`+patch; zero-support raises; gradients reach selected blocks/final norm/learned logits and frozen inputs still train logits.
In `tests/spatial/test_spatial_geometry.py` add support-weight nodes: center-crop/no padding gives all-ones fractions; pad/affine/rotate/partial coverage matches independently computed exact `coverage * validity` patch averages; zero-support rejected; no center-point approximation.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/vision/test_cls_readout_contract.py tests/vision/test_cls_readout.py tests/spatial/test_spatial_geometry.py`
Expected: FAIL on missing constants/classes/helper; existing geometry nodes still pass.

- [ ] **Step 3: Implement the contract, shared readout and support weights**

Implement the strict v2 dataclass/parser using the existing verified backbone metadata helpers without changing `FeatureContract` v1. Implement source capture with one `backbone` forward, hooking only selected blocks (or an existing equivalent capture path), reading token 0 before prefix removal and final-block spatial tokens after the verified prefix; apply the backbone final norm once per source/token set. Implement `ClsReadout` fixed aggregations and the optional float32 `layer_weight_logits` parameter (softmax over ordered CLS sources only; absent parameter for fixed aggregation and rejected if fitted state is supplied); concatenate pooled patch after the CLS result. Implement `patch_support_weights` with exact realized-trace pixel coverage/validity reduction and positive-total validation. No workflow wiring yet.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/vision/test_cls_readout_contract.py tests/vision/test_cls_readout.py tests/vision/test_block_presets.py tests/spatial/test_spatial_geometry.py tests/spatial/test_spatial_features.py`
Expected: PASS; record device/CPU only. Confirm `vision/cls_readout.py` imports neither training, downstream nor CLI and existing spatial tests prove no schema/default change.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/constants.py src/otuformer/vision/features.py src/otuformer/vision/cls_readout.py src/otuformer/vision/geometry.py tests/vision/test_cls_readout_contract.py tests/vision/test_cls_readout.py tests/spatial/test_spatial_geometry.py
git commit -m "feat(vision): add versioned global CLS readout semantics"
```

### Task 2: Implement the immutable fitted-readout artifact and binding codec

**Files:**
- Create: `src/otuformer/vision/readout_artifact.py`
- Create: `tests/vision/test_readout_artifact.py`

**Interfaces:**
- Produces: `ReadoutArtifact` dataclass (exact §6.3 fields); `build_readout_artifact(contract, *, run_id, selected_epoch, update_count, feature_context, fitted_state) -> ReadoutArtifact`; `validate_readout_artifact_payload(payload, *, expected_contract=None, expected_context=None) -> ReadoutArtifact`; `fitted_state_sha256(fitted_state) -> str`; `backbone_state_sha256(state_dict) -> str`; `artifact_digest(artifact) -> str`; `readout_artifact_filename(artifact) -> str`; `readout_binding(artifact, relative_path: str) -> dict[str, Any]`; `validate_readout_binding(binding, artifact, *, run_root: Path) -> Path`; `save_readout_artifact(run_root, artifact, *, subdir="readouts") -> tuple[Path, dict]` (staged `.part`, reload/validate, atomic replace, return relative path + binding); `load_readout_artifact(run_root, binding, *, expected_venc...)` via explicit keyword validation `expected_contract`, `expected_context` checks.
- Consumes: Task 1 `ClsReadoutContract` from `vision.features`, `ClsReadout.fitted_state()`.
- Contract: exact field set, canonical JSON names/digest, little-endian tensor-record hashing, unknown format/version rejection, relative-path-only resolution from discovered run root, no self-embedded digest, no optimizer tensors. Filename is `readout_<run_id>_e<selected_epoch:04d>_u<update_count>_<artifact_digest>.pth` under `readouts/`; binding stores the normalized relative path (`readouts/<filename>`).

- [ ] **Step 1: Write the failing artifact tests**

Cover: exact envelope/required keys and invalid types; empty fitted state hashes `sha256(b"")`; single/multiple tensor hash deterministic across dict insertion order, canonicalizes noncontiguous/dtype byte order, rejects duplicate names/unsupported dtype/non-finite/wrong shape; changing any bound header field, context field, contract field or fitted tensor changes the correct digest and invalidates old bindings; reserializing the same semantic payload does not change `artifact_digest`; unknown `format`/version and malformed `feature_context` fail before using tensors; relative path traversal (`..`, absolute, backslash/Windows drive, symlink escape) rejected; moving the complete run directory preserves resolution; missing artifact or mismatched `readout_binding` fails; staged write failure leaves no valid target; reader rejects nonfinite logits length not equal to `len(contract.layers)` and learned aggregation with absent state.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/vision/test_readout_artifact.py`
Expected: FAIL with missing module/names.

- [ ] **Step 3: Implement the codec and publication helpers**

Implement the exact §6.3 payload/validation rules and canonical tensor hashing; validate contract/context with the Task 1 parser; keep all tensor values on CPU and clone on read; use the existing atomic-output conventions in the run directory; never create/modify a valid target before staging validation succeeds. Do not add workflow-specific fields or optimizer state.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/vision/test_readout_artifact.py tests/vision/test_cls_readout_contract.py tests/vision/test_cls_readout.py`
Expected: PASS, no file outside listed paths changed.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/vision/readout_artifact.py tests/vision/test_readout_artifact.py
git commit -m "feat(vision): add fitted global readout artifact codec"
```

### Task 3: Carry exact per-view support through image datasets

**Files:**
- Modify: `src/otuformer/embedding/record_dataset.py`, `src/otuformer/training/dataset.py`
- Create: `tests/training/test_readout_support_views.py`
- Test: `tests/downstream/test_downstream_features.py`, `tests/training/test_training_dataset.py`

**Interfaces:**
- Produces: `RecordImageDataset(..., patch_support_spec: tuple[tuple[int, int], tuple[int, int]] | None = None)` where setting it returns support weights alongside the existing fields (`(tensor, output_id, support)` or `(tensor, output_id, sample, support)`; default tuple exactly unchanged); `MetricDataset(..., patch_support_spec=None)` returning `(image, label, support)` when set and `(image, label)` otherwise; support is a CPU float32 tensor converted from Task 1 `patch_support_weights` using the exact trace of that sample's view. `IndexedDataset` forwards the support value without changing its default 2-tuple/3-tuple contract when absent.
- Classify `AugmentedImageDataset`/`online_batches` and finetune dataset paths use these opt-ins only when the resolved contract has `patch_pool`; no support computation for CLS-only readouts.
- Reject unsupported trace-less transforms before data iteration; reject zero-support samples with the original row/image key in the error.

- [ ] **Step 1: Write failing support-view tests**

Test only the image views actually consumed by classify and finetune (no pretrain dataset/CLI change): classify `none` uses the eval center-crop/whole-specimen-pad trace; classify `conservative`/`global-barcode` use `_ConservativeTransform` and the shared `_PretrainViewTransform` class with crop/rotation/flip; finetune `none`/`conservative` use the eval/`_ConservativeTransform` paths. Assert tensor equality and identical RNG state between traced and untraced calls for each consumed view; verify support shape/order and exact coverage values for center-crop, whole-specimen pad, conservative pad/affine/flip/resize and the shared view-transform crop/rotation/flip; verify `patch_support_spec=None` returns historical tuple shapes and adds no tensor/operations; verify DataLoader collation stacks support weights with rows/ids order; verify a trace-less fake transform is rejected and a zero-support sample fails with its image key; verify worker count/seed does not change support or pixels. Do not add or test pretrain workflow files.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest -q tests/training/test_readout_support_views.py tests/downstream/test_downstream_features.py tests/training/test_training_dataset.py`
Expected: FAIL on new option/return shape; existing dataset nodes pass.

- [ ] **Step 3: Implement opt-in traced views**

Use the existing `transform_with_geometry`/`build_eval_view` path (never re-sampling twice) to obtain the trace from the same operation path; compute support weights in the dataset item and return them as plain tensors. Keep default constructor behavior, output tuple shapes, preprocessing order, RNG draws and worker pickling unchanged. Do not add support to legacy extractor paths.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/training/test_readout_support_views.py tests/training/test_training_dataset.py tests/downstream/test_downstream_features.py tests/spatial/test_spatial_geometry.py`
Expected: PASS; record CPU/device result. Check the changed diff preserves exact old tuple behavior when the option is absent.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/embedding/record_dataset.py src/otuformer/training/dataset.py tests/training/test_readout_support_views.py tests/training/test_training_dataset.py tests/downstream/test_downstream_features.py
git commit -m "feat(data): carry exact view support for patch-pool readouts"
```

### Task 4: Add classify v2 readout training, cache, optimizer and snapshots

**Files:**
- Modify: `src/otuformer/downstream/classify/{features,head,snapshots,commands,context}.py`
- Modify: `src/otuformer/cli/downstream_classify.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`
- Modify: `src/otuformer/constants.py` (fit-option/resume option names only)
- Create: `tests/downstream/test_classify_cls_readout_training.py`
- Test: `tests/downstream/test_classify_online_resume.py`, `tests/downstream/test_classify_training_controls.py`, `tests/cli/test_cli_smoke.py`, `tests/cli/test_cli_schema.py`

**Interfaces:**
- CLI `train` adds the three options in the table above; `DOWNSTREAM_FIT_OPTIONS_V2` stays exact for old snapshots; new v2-readout runs use `training_snapshot_version=3` / `cls_feature_schema_version=2` with exact fields including resolved readout choice, contract JSON/digest, `readout_binding`, current/best `layer_weight_logits` when weighted-sum, `best_readout_binding` when a best state exists, and `source_cache_identity` metadata for frozen reuse.
- Produces: `head.py` head `format_version=3` for CLS-v2 readout heads (requires `readout_binding`; keeps `encoder_binding` only for adapted sources; feature identity records contract version/digest/readout descriptor and fused width); `load_head` dispatches v1/v2/v3 and validates the bound artifact/contract/context; `save_head` stages/validates v3 with its binding before publishing.
- Produces in `commands.py`/`features.py`: reusable v2 readout source path `extract_cls_readout_sources(...)` using Task 1 capture and Task 3 support; frozen source cache/recompute policy in the Global Constraints; trainable path re-encodes every current batch/validation pass; publication of immutable readout artifacts and head/snapshot bindings with relative paths.
- Optimizer: `readout` AdamW group as in the policy table; `readout` LR descriptor joins the existing scalar LR ledger; fixed aggregations add no group; CB-DRW math unchanged and skip/empty behavior unchanged.
- Consumes: Task 1 contract/readout, Task 2 artifact codec, Task 3 support views.

- [ ] **Step 1: Write failing training and CLI tests**

Model-free/unit tests: choice/option resolution and explicit-vs-omitted precedence; default omitted and explicit `last`+`per-layer` keep v1 head/snapshot/settings byte-compatible and create no readout artifact/binding; all v2 combinations resolve/validate/depth-check before output; `--embeddings` rejected for any v2 choice before output cleanup; v2 head v3 requires binding, rejects missing/mismatched/moved artifact, wrong run/epoch/update/context and width-only inference; legacy head v1/v2 unchanged; snapshot v3 round-trip and unsupported version rejection.
Training tests with tiny CPU backbones: frozen `trainable_blocks=0` with augmentation none encodes source vectors once per role and recomputes weighted aggregation/updates logits each step; frozen augmentation enabled re-encodes the fresh epoch view once per epoch and reuses within epoch but not across epochs; validation deterministic cache recomputed aggregation with current weights; `trainable_blocks>0` re-encodes every train batch and every validation pass with current encoder, updates only selected blocks + head + readout, and resume restores exact evolving backbone/head/readout/optimizer/RNG before re-encoding (spy on encoder calls and stale-cache rejection); weighted-sum zero initial logits equals mean forward; fixed aggregation has no readout parameter/group but still creates/binds a v2 artifact with absent `fitted_state` and zero-byte-state digest; schedule/LR ledger includes readout group with correct base LR/weight decay, applies scalar schedule, CB-DRW reweighting keeps cadence; snapshot/head best epoch pairing uses the matching readout logits/backbone/artifact for that epoch, not latest; mixed/missing artifact fails closed before optimizer load; `readout_artifact` publication crash leaves no valid pair; `train` records v2 identity and output kind distinctly from task logits.
CLI tests: options exist in help/schema, reach values with explicitness, validate combinations/applicability, resume inherits omitted values and rejects explicit conflicts before output/optimizer, and v1 default command behavior is unchanged.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest -q tests/downstream/test_classify_cls_readout_training.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py`
Expected: FAIL on unknown options/snapshot/head v3 behavior; existing nodes pass.

- [ ] **Step 3: Implement classify v2 training and publication**

Extend `features.py` with the v2 source/cache/extraction path and support-aware batches; extend `head.py` fit/select/save/load with optional `ClsReadout`, selected-epoch logits and v3 binding; extend `snapshots.py` with strict v3 field validation and v2/v1 legacy dispatch; extend `commands.py::run_train/_publish_deployment` to resolve the readout, build the readout optimizer group/LR descriptor, publish immutable artifacts and bind every saved head/snapshot/deployment to the matching state; keep v1 default and legacy CSV/head routes untouched. Add CLI option plumbing/constraints/schema without adding options to legacy heads or `--embeddings` paths.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/downstream/test_classify_cls_readout_training.py tests/downstream/test_classify_online_resume.py tests/downstream/test_classify_training_controls.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/vision/test_readout_artifact.py`
Expected: PASS; report exact device (CPU expected) and any skipped accelerator path. Note any deviations in task notes without committing unlisted files.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/constants.py src/otuformer/downstream/classify/features.py src/otuformer/downstream/classify/head.py src/otuformer/downstream/classify/snapshots.py src/otuformer/downstream/classify/commands.py src/otuformer/downstream/classify/context.py src/otuformer/cli/downstream_classify.py src/otuformer/cli/constraints.py src/otuformer/cli_schema.py tests/downstream/test_classify_cls_readout_training.py tests/downstream/test_classify_online_resume.py tests/downstream/test_classify_training_controls.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py
git commit -m "feat(classify): add versioned global CLS readout training"
```

### Task 5: Validate v2 readout pairing in classify inference leaves

**Files:**
- Modify: `src/otuformer/downstream/classify/{commands,head,context,recovery}.py`
- Modify: `src/otuformer/cli/downstream_classify.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`
- Create: `tests/downstream/test_classify_cls_readout_inference.py`
- Test: `tests/downstream/test_downstream_source_cli.py`, `tests/downstream/test_final_cls_consumers.py`

**Interfaces:**
- `predict`/`calibrate`: head v3's `readout_binding` is resolved from the discovered run root (`--head` parent) and validates head ↔ artifact ↔ contract ↔ encoder/context; explicit `--readout-artifact` is not added there (avoid duplicate path). `retrieve`/`knn`: headless path accepts `--readout-artifact PATH` and validates artifact ↔ contract ↔ encoder/context without requiring a classifier head. `calibrate` also validates any supplied gallery identity.
- Consumes: Task 1 readout, Task 2 artifact reader, Task 4 head v3/publication. V1/v2 legacy inference paths unchanged; v2 inputs that leak into embeddings/feature-table mode are rejected before output.

- [ ] **Step 1: Write failing inference tests**

Test: v2 `predict`/`calibrate` load the bound artifact from a moved complete run directory and produce class scores from the fused input; reject missing/mixed artifact, wrong encoder bytes/context, wrong run/epoch/update, malformed contract, nonfinite/wrong-length logits, old v1/v2 head with v2 semantics, and v2 head with embeddings/feature-table input before output write; `retrieve`/`knn` work headless with `--readout-artifact` (no classifier logits applied) and reject missing artifact/incorrect encoder support; weighted-sum and CLS-plus-patch retrieval use the fused vector, not raw CLS width; `calibrate` rejects mismatched gallery identity; v1 legacy predict/calibrate/retrieve/knn outputs and validation unchanged.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest -q tests/downstream/test_classify_cls_readout_inference.py tests/downstream/test_downstream_source_cli.py tests/downstream/test_final_cls_consumers.py`
Expected: FAIL on missing readout path/options; legacy nodes pass.

- [ ] **Step 3: Implement inference validation and readout inference**

Add `--readout-artifact` only to retrieve/knn CLI and schema/constraints; thread explicit path through leaf validation, reject embeddings/spatial options as applicable; resolve head binding from head run root; build actual feature context from loaded encoder/preprocessing and compare to artifact/contract; construct `ClsReadout` from artifact fitted state (requiring absent state for fixed aggregation and exact logits length for weighted-sum) and compute fused features with Task 3 support traces for eval views; expose/log output kind distinguishing fused vector/classifier scores; retain exact legacy branches for v1/v2.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/downstream/test_classify_cls_readout_inference.py tests/downstream/test_downstream_source_cli.py tests/downstream/test_final_cls_consumers.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py`
Expected: PASS; report device and any skipped paths. Keep output safety checks before any write.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/downstream/classify/commands.py src/otuformer/downstream/classify/head.py src/otuformer/downstream/classify/context.py src/otuformer/downstream/classify/recovery.py src/otuformer/cli/downstream_classify.py src/otuformer/cli/constraints.py src/otuformer/cli_schema.py tests/downstream/test_classify_cls_readout_inference.py tests/downstream/test_downstream_source_cli.py tests/downstream/test_final_cls_consumers.py
git commit -m "feat(classify): validate fitted readouts across inference leaves"
```

### Task 6: Add finetune v2 readout training, checkpoints and resume

**Files:**
- Modify: `src/otuformer/training/{finetune_loop,finetune_support,reporting}.py`, `src/otuformer/cli/finetune.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`, `src/otuformer/constants.py`
- Create: `tests/training/test_finetune_cls_readout.py`
- Test: `tests/training/test_finetune_lr_controls.py`, `tests/training/test_finetune_block_selection.py`, `tests/cli/test_cli_smoke.py`, `tests/cli/test_cli_schema.py`

**Interfaces:**
- `finetune` CLI adds the same three readout options, explicit tracking and resume inheritance; rejects invalid combinations/depth before output/training; v1 default/omitted keeps exact existing behavior.
- `run_finetune` builds `ClsReadout` (Task 1) from the resolved contract, captures sources from the existing model forward/support views (Task 3), feeds the fused vector into the existing metric projector/loss, and preserves encoder/head freeze and gradient rules. Legacy `model(imgs)` CLS/projector behavior stays exact.
- Optimizer layout adds the `readout` group under `v2_readout_supcon` (3 groups) or `v2_readout_prototype` (4 groups) with policy-table LR/decay/update/schedule/CB-DRW behavior; `_finetune_parameter_names`/descriptors include the readout parameter name `readout.layer_weight_logits`; resume validates layout/order/LRs before optimizer load.
- Persists v2 contract/digest/context and publishes immutable readout artifacts with relative bindings for every saved checkpoint/latest/final checkpoint; each checkpoint binds its matching epoch/update readout state and task-head state; v1/v2 legacy checkpoints keep old fields.
- `reporting.py` computes metric embeddings from the fused representation for v2 runs and labels outputs separately from raw CLS/fused readout; no threshold reuse is implied.

- [ ] **Step 1: Write failing finetune tests**

Test: omitted/default and explicit `last`+`per-layer` produce identical tensors/checkpoints/config key set to pre-change behavior; all v2 combinations resolve/validate/depth-check before output; weighted-sum initial zero logits equals mean and gradients reach selected blocks/final norm/logits while frozen blocks stay unchanged; optimizer groups/order/parameter names/LRs/weight decay and scalar LR ledger match the policy table; SupCon skipped batches do not update readout/schedule, CB-DRW weights loss only; patch pooling uses exact support for augmentation/eval and rejects zero support; saved epoch checkpoints bind matching readout artifact and metric state; resume restores logits/optimizer/backbone/projector/loss/readout binding from one snapshot, rejects omitted v2 metadata/conflict/group drift before optimizer loading/output mutation; moving complete run dir preserves binding; reporting metric embeddings use fused vector (spy prohibits raw CLS fallback); legacy training/metric evaluation tests unchanged.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest -q tests/training/test_finetune_cls_readout.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py`
Expected: FAIL on missing options/readout wiring; legacy nodes pass.

- [ ] **Step 3: Implement finetune v2 wiring and publication**

Add readout choice resolution/validation to CLI and `finetune_support`; modify `finetune_loop` to capture sources/fuse before the existing projector/loss and update the optimizer/schedule state; implement v2 layouts/binding fields and staged artifact+checkpoint publication; update metrics/reporting to use the fused embedding only for v2 runs. Preserve existing v1 control paths and legacy checkpoint loading.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/training/test_finetune_cls_readout.py tests/training/test_finetune_lr_controls.py tests/training/test_finetune_block_selection.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/vision/test_readout_artifact.py`
Expected: PASS; record device/skips. Note no metric threshold or quality claim.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/training/finetune_loop.py src/otuformer/training/finetune_support.py src/otuformer/training/reporting.py src/otuformer/cli/finetune.py src/otuformer/cli/constraints.py src/otuformer/cli_schema.py src/otuformer/constants.py tests/training/test_finetune_cls_readout.py tests/training/test_finetune_lr_controls.py tests/training/test_finetune_block_selection.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py
git commit -m "feat(finetune): train and bind versioned CLS readouts"
```

### Task 7: Add fused-readout extraction and v2 ONNX export/read

**Files:**
- Create: `src/otuformer/embedding/cls_readout_extractor.py`
- Modify: `src/otuformer/embedding/extractor.py`, `src/otuformer/vision/export.py`, `src/otuformer/cli/{extract,export}.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`
- Create: `tests/embedding/test_cls_readout_extract.py`, `tests/vision/test_readout_onnx.py`
- Test: `tests/cli/test_cli_smoke.py`, `tests/vision/test_export.py`, `tests/embedding/test_extractor.py`

**Interfaces:**
- `extract`: add `--readout-artifact PATH` (exactly as in the CLI table); requires `--checkpoint` + images, validates artifact↔contract↔encoder/context (or head/checkpoint binding when supplied), computes fused vectors with exact eval-view support, writes a distinct `fused_readout.csv` plus provenance/data records with `output_kind="fused-readout"`, contract/digest/context/artifact_digest; never writes classifier logits; rejects fixed embeddings/feature-table input and spatial modes; finetune metric embedding extraction remains existing projector route and is labeled separately.
- `export`: add `--readout-artifact PATH` selecting v2 CLS graph export; validates artifact/contract/encoder context and emits `otuformer.embedding.features.v2` envelope with exact §6.2 `schema_version=2`, `contract`, `outputs`, `layout="BC"`, plus companion metadata `otuformer.global-readout.binding.v1` carrying the exact §6.3 `readout_binding`. The export copies the validated artifact **byte-for-byte** into the export root at `readouts/<same immutable filename>`; it preserves `run_id`, `selected_epoch`, `update_count`, all semantic digests and fitted state, never creates a new run/artifact or re-wraps/re-digests, and sets the companion binding's `artifact_path` to that normalized path relative to the graph file's directory (the export root). Every v2 export requires a paired artifact: fixed aggregations use an artifact with omitted `fitted_state` and zero-byte-state digest, while weighted-sum requires `layer_weight_logits`. For weighted-sum, the exporter writes the exact `layer_weight_logits` tensor into a deterministic named initializer `otuformer_cls_layer_weight_logits`, uses that initializer as an actual input on the weighted-sum computation path producing every declared output, and performs softmax/weighting in-graph; fixed-aggregation graphs contain no fitted-weight initializer. The metadata/descriptors never encode fitted values; readers verify that the named initializer is a runtime input on a dependency path to every declared output (rejecting a correct-but-unused/bypassed initializer or alternate fitted constant), require exact tensor equality with the sidecar artifact, and validate sidecar artifact digest/fitted-state hash against the companion binding before use. All v2 exports round-trip and validate PyTorch/ONNX parity for batches 1 and 2 with existing tolerances; failure leaves no usable-looking product. Legacy embedding/CLS v1 export metadata and behavior unchanged.
- `embedding/extractor.py`: dispatch disjoint metadata keys v1/v2; validate v2 strict contract/descriptors/output names/widths/layout/binding/sidecar artifact and reject unknown/mixed/conflicting keys. For v2 ONNX extraction, resolve the paired sidecar only from the graph metadata binding relative to the graph file's directory; an explicitly supplied `--readout-artifact` must resolve to that exact bound artifact, never search the original training run directory. Validate artifact↔contract↔context, fitted state identity, and for weighted-sum verify via graph dataflow/reverse reachability that `otuformer_cls_layer_weight_logits` is an actual input on the computation path to every declared output (not merely present) and equals the sidecar logits exactly (fixed graphs reject any fitted-weight initializer); v1 behavior unchanged.
- Consumes: Tasks 1/2 readout/artifact and Task 3 support views; Task 4/6 binding shapes.

- [ ] **Step 1: Write failing extraction/ONNX tests**

Test extraction: v2 classifier encoder + artifact yields `fused_readout.csv` rows/order matching image selection and `output_kind` provenance distinct from metric embedding/classifier logits; moved run directory works; weighted-sum uses fitted weights not mean; CLS-plus-patch support comes from eval-view trace; missing/conflicting artifact, wrong encoder/context, fixed feature table, spatial option, or width-only inference fails before output; v1 extract output unchanged. ONNX tests: v1 metadata/digest unchanged; v2 fixed/weighted-sum/`last`+patch and `last4`/`distributed4`+concat+patch serialize with exact key/envelope/descriptors/widths and round-trip through reader; graph outputs match PyTorch at batch 1/2; companion binding/artifact sidecar required and validated for both fixed (absent `fitted_state`) and weighted-sum artifacts; weighted-sum graph contains exact `otuformer_cls_layer_weight_logits` initializer matching sidecar logits and applying softmax in-graph, while changed/missing/renamed/extra fitted-weight initializers fail (fixed graph rejects fitted-weight initializer); structural tampering where the correct initializer is retained but unused and another constant feeds the output path, or where the named initializer is only in a dead branch, fails the dataflow-use check; export copies artifact byte-for-byte preserving filename/run/epoch/update/digests and never creates a new artifact; moving the complete export directory preserves graph-root sidecar resolution, while moving only the graph, placing sidecar elsewhere, or pointing `--readout-artifact` at the old run directory fails; unknown/mixed keys, wrong output order/shape, missing/escaped sidecar, mismatched fitted state, or v2 read by v1-only path fails; failed export does not publish report/graph/sidecar.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest -q tests/embedding/test_cls_readout_extract.py tests/vision/test_readout_onnx.py tests/cli/test_cli_smoke.py`
Expected: FAIL on missing options/module/metadata; legacy export/extract nodes pass.

- [ ] **Step 3: Implement extraction and ONNX v2 paths**

Implement `cls_readout_extractor.py` as the shared image→fused-vector core, including exact support trace acquisition and artifact/context validation; wire `extract` CLI/core and provenance without changing legacy embedding routes. In `export.py`/`embedding/extractor.py` add strict v2 contract/metadata/binding/sidecar handling, graph dataflow/initializer-use verification (the named readout-weight initializer must be reachable as an input from every declared output, not merely present) and ONNX parity checks; reuse existing ONNX dynamic-batch/output validation and write only after a complete validated export. Update constraints/schema option discovery.

- [ ] **Step 4: Run the task gate**

Run: `python -m pytest -q tests/embedding/test_cls_readout_extract.py tests/vision/test_readout_onnx.py tests/vision/test_export.py tests/embedding/test_extractor.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/spatial/test_spatial_onnx.py`
Expected: PASS on available ONNX runtime/device; record skipped backend/device paths and exact tolerances. Confirm no spatial schema version changed.

- [ ] **Step 5: Commit**

```bash
git add src/otuformer/embedding/cls_readout_extractor.py src/otuformer/embedding/extractor.py src/otuformer/vision/export.py src/otuformer/cli/extract.py src/otuformer/cli/export.py src/otuformer/cli/constraints.py src/otuformer/cli_schema.py tests/embedding/test_cls_readout_extract.py tests/vision/test_readout_onnx.py tests/cli/test_cli_smoke.py tests/vision/test_export.py tests/embedding/test_extractor.py
git commit -m "feat(extract): expose fused readout extraction and v2 ONNX contracts"
```

### Task 8: Document the approved readout surface and close documentation gates

**Files:**
- Modify: `docs/commands/downstream-classify.md`, `docs/commands/downstream-classify.cn.md`, `docs/commands/finetune.md`, `docs/commands/finetune.cn.md`, `docs/commands/extract.md`, `docs/commands/extract.cn.md`, `docs/commands/export.md`, `docs/commands/export.cn.md`, `skills/otuformer-workflow/references/workflow.md` only where it states fixed final-CLS/embedding behavior.
- Test: `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py`

**Interfaces:** Existing documentation contracts and `skills/otuformer-workflow/scripts/export_cli_schema.py`; no runtime change.

- [ ] **Step 1: Write failing documentation assertions**

Add assertions in both languages for: new option names/defaults/decision table (`--feature-layer-preset`, `--feature-aggregation`, `--feature-patch-pool`, `--readout-artifact`); v1 default compatibility and v2 explicit choices; preset/aggregation/patch restrictions and depth requirement; v2 requires checkpoint+images and rejects feature tables; weighted-sum fitted weights and LR/schedule/CB-DRW behavior summarized without duplicating schemas; classify v2 head v3/artifact pairing and headless retrieve/knn artifact; finetune fused metric-head input vs raw CLS/metric embedding; fused-readout extraction vs classifier logits; v2 ONNX metadata key/companion artifact requirement; no claim of experimental efficacy or threshold compatibility. Keep existing bilingual/link checks passing.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py`
Expected: FAIL on missing option/documentation statements and schema/example mismatch.

- [ ] **Step 3: Update the documentation and help text**

Update option tables, Notes and compatibility paragraphs in both command languages; update Skill guidance only where it makes now-false fixed-CLS/final-layer claims; do not paste full contract/artifact schemas or repeat owner policies. Ensure CLI help matches actual parser/schema output. Do not edit historical plans/designs or `ref/`.

- [ ] **Step 4: Run the documentation gate**

Run: `python -m pytest -q tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py`
Expected: PASS, including option coverage, bilingual parity, links and exporter/runtime agreement.

- [ ] **Step 5: Commit**

```bash
git add docs/commands/downstream-classify.md docs/commands/downstream-classify.cn.md docs/commands/finetune.md docs/commands/finetune.cn.md docs/commands/extract.md docs/commands/extract.cn.md docs/commands/export.md docs/commands/export.cn.md skills/otuformer-workflow/references/workflow.md tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py
git commit -m "docs(readout): document versioned global CLS readouts"
```

### Task 9: Integrated acceptance and evidence record

**Files:**
- Create: `tests/vision/test_cls_readout_acceptance.py`
- No runtime/docs change; the plan checkbox/evidence record is updated in the working tree but committed only after operator approval.

**Interfaces:** Only contracts delivered by Tasks 1–8.

- [ ] **Step 1: Write acceptance tests**

- `test_v1_default_and_explicit_last_are_identical`: legacy final CLS classify and finetune paths, contract digest, head/checkpoint fields and outputs are unchanged; no readout artifact/binding appears.
- `test_depth4_presets_keep_distinct_identity_and_depth3_fails`: end-to-end contract persistence/artifact identity distinguishes `last4`/`distributed4` at depth 4 and rejects depth 3 before output.
- `test_cls_plus_patch_support_and_gradients`: end-to-end tiny classify and finetune runs with `last`+patch and multi-source+weighted-sum+patch train/resume/predict/extract with exact support weights, final-norm single application, gradient path, and selected artifact pairing.
- `test_frozen_cache_vs_trainable_reencode_across_resume`: frozen augmented/non-augmented cache identities and trainable re-encoding survive resume without stale vectors; conflicting encoder/context/view identity rejects before optimizer state load.
- `test_classify_v2_journey_and_headless_retrieval`: train → moved run dir → predict/calibrate/retrieve/knn validation; missing/mixed/corrupt artifacts fail closed; v1 heads still load on v1 path.
- `test_finetune_v2_save_resume_and_extraction`: epoch checkpoint + artifact pair, metric evaluation uses fused input, resume matches uninterrupted on CPU exact replay for weighted-sum final logits/loss, extraction writes `fused_readout.csv` distinct from metric embeddings.
- `test_onnx_v2_roundtrip_and_parity`: fixed and weighted-sum+patch v2 graphs round-trip metadata/binding and match PyTorch outputs at batches 1/2; weighted-sum graph initializer matches sidecar logits and altered graph constants reject; a structurally tampered graph retaining the correct initializer but bypassing it with another constant rejects; exported sidecar is byte-identical to the training artifact (run/epoch/update unchanged) and resolves from the moved export root; legacy v1 graph unchanged.

Use CPU with the reason next to exact-equality nodes per testing policy; ordinary integration nodes use `device="auto"` and document resolved hardware/tolerances.

- [ ] **Step 2: Run the acceptance tests**

Run: `python -m pytest -q tests/vision/test_cls_readout_acceptance.py`
Expected: PASS with exact CPU nodes and auto nodes reported by resolved backend; a CPU pass does not certify CUDA/MPS. A genuine failure leaves the task incomplete and is isolated/approved before fixing earlier work.

- [ ] **Step 3: Final scoped evidence**

Run: `python -m pytest -q tests/vision/test_cls_readout_contract.py tests/vision/test_cls_readout.py tests/vision/test_readout_artifact.py tests/vision/test_cls_readout_acceptance.py tests/training/test_readout_support_views.py tests/downstream/test_classify_cls_readout_training.py tests/downstream/test_classify_cls_readout_inference.py tests/training/test_finetune_cls_readout.py tests/embedding/test_cls_readout_extract.py tests/vision/test_readout_onnx.py tests/vision/test_export.py tests/spatial/test_spatial_onnx.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py` and `git diff --check`.
Expected: PASS, clean whitespace; record exact invocation, device, skips and hardware limits. Confirm no dependency-direction reversal and no spatial schema change.

- [ ] **Step 4: Commit the acceptance tests**

```bash
git add tests/vision/test_cls_readout_acceptance.py
git commit -m "test(vision): cover global CLS readout end-to-end"
```

- [ ] **Step 5: Present candidate (no commit)**

Report the nine task commits, implemented presets/aggregations/pooling, resolved CLI defaults, optimizer/cadence/schedule/CB-DRW policy, artifact/head/snapshot versions, gates actually run, and unverified paths (CUDA/MPS, external readers, real-data efficacy, threshold transfer). Leave plan checkboxes/evidence and design status untouched until operator acceptance; further changes to completed tasks and any commit of this plan/design need explicit approval.

## Coverage and Execution Handoff

| Design requirement | Owning tasks |
|---|---|
| §2 goals / §3 non-goals, proper defaults and task-owned state | Constraints; Tasks 1/4/6; Task 9 v1 parity |
| §5.1 ordered presets, depth rule, distinct identities, one forward/gradient | Task 1; Tasks 4/6 tests; Task 9 depth4 node |
| §5.2 CLS processing, mean/concat/weighted-sum, norm once, L2 rules, v1/v2 decision table | Task 1; Task 2 digest; Tasks 4/6/7; Task 9 |
| §5.3 pooled final-block patch, prefix exclusion, coverage-weighted support, no L2 | Task 1 support/readout; Task 3 traces; Tasks 4/6/7; Task 9 |
| §5.4 separate fused readout/task outputs and threshold identity warning | Tasks 4/5/6/7; Task 8 docs; Task 9 journey |
| §6.1 online input applicability and CSV rejection | Constraints; Tasks 4/5/6/7 tests; Task 9 |
| §6.2 fixed contract schema v2, strict parser, metadata keys, digest and version rules | Task 1; Task 2; Task 4/6/7 producers/readers; field map tests |
| §6.3 artifact envelope, fitted-state hash, semantic digest, binding, snapshot pairing, publication/readers | Task 2; Tasks 4/5/6/7; field map + Review Focus 5 |
| §6.1/§6 source caching rules | Constraints; Task 4 spies/resume tests; Task 9 |
| §6 fusion optimizer/LR/decay/schedule/CB-DRW/resume policy | Policy table; Tasks 4/6; Task 9 |
| §7 extraction/export distinction, provenance and reader rejection | Task 7; Task 8 docs; Task 9 |
| §8 owner documents and approvals | Approval and Execution Gates (format/policy approvals recorded 2026-12-15; execution authorization still required); Normative Conflict Map; design link |
| §9 compatibility/documentation surface | Tasks 4/5/6/7/8; Task 9 |
| §10 evaluation criteria | No experiment in this plan; Task 8 wording and Task 9 evidence separation; operator separately authorizes experiments |
| §11 references / §12 approval boundary | Header, prerequisites, Global Constraints |

Before execution: the design, shared amendment and §6.2/§6.3/format proposals are approved (2026-12-15); the operator must still separately authorize execution of this plan. The task commit policy then applies: one local Conventional Commit per completed and verified task, explicit paths only, no push/tag/version/release. This planning turn authorizes no code change and no commit.
