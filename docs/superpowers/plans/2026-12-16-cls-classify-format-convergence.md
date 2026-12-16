# CLS and Classify Format Convergence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the branch-only multi-version dispatch in the global CLS feature/readout path, in spatial products/ONNX metadata, and in `downstream classify` training artifacts, leaving one unversioned current structure per artifact while preserving all currently supported extraction capabilities and readout behavior.

**Architecture:** `vision/features.py` owns one `ClsFeatureContract` schema/parser/serializer used by extraction, export, readout training, and readout artifacts, and one unversioned spatial `FeatureContract` schema. `vision/readout_artifact.py` keeps fitted state and feature-context binding but uses an unversioned kind identifier. `spatial/storage.py` and `vision/export.py` write one unversioned spatial product/ONNX structure. `downstream/classify/` uses one head structure and one training-snapshot structure with optional binding/readout fields instead of numbered formats. Released-version checkpoint compatibility and segmentation formats are untouched.

**Tech Stack:** Existing Python >=3.11, PyTorch, NumPy, Typer, pytest, ONNX dependencies. No new dependency.

**Status:** Operator decisions recorded 2026-12-16; this plan is awaiting execution approval. No commit, push, release, or implementation is authorized by writing this plan.

## Decisions Recorded from Discussion

- **Scope:** Branch-only unreleased formats introduced after the v0.12.1 fork. Keep compatibility with released versions (`v0.7.0`, `v0.8.0`, `v0.12.x`) and their migrations/legacy checkpoint handling.
- **Families converged:** Global CLS feature/readout contract, spatial product/ONNX contract, and `downstream classify` head, snapshot, and fit-option versions. Segmentation formats are unchanged; released-version compatibility is unchanged.
- **Naming:** Single unversioned current structure. Remove version fields, version dispatch, and versioned identifiers from the converged families.
- **Documentation:** Only this new plan document is created. Do not create a design document or rewrite historical design/plan records; record superseded clauses here.
- **CLS semantics:** Preserve all v1 extraction capabilities in the unified schema. Readout-specific restrictions remain validation rules at the readout consumers. Default final-CLS training paths keep their current behavior and do not create readout artifacts/bindings.

## Superseded Clauses

This plan supersedes the following accepted-design statements for the development branch; owner spec files are not edited by this plan:

- `docs/superpowers/specs/2026-12-15-global-cls-readout-design.md` §6.2's version decision table, `cls_feature_schema_version`, v1/v2 key split, and version dispatch; §6.3's versioned artifact/binding identifiers and v1/v2 head/snapshot pairing table; §7 export metadata key versions. The readout semantics and fitted-state/context rules remain.
- `docs/superpowers/specs/2026-12-15-global-cls-readout-design.md` and `docs/superpowers/specs/2026-12-13-training-controls-and-classify-backbone-design.md` clauses defining classify head v1/v2/v3 and snapshot v1/v2/v3 fields; the field meanings remain but become optional parts of one current structure.
- `docs/superpowers/specs/2026-11-12-spatial-geometry-features-design.md` clauses defining per-layer product schema v1 / fused product schema v2, `SPATIAL_PRODUCT_READ_VERSIONS`, version-selected ONNX metadata keys `otuformer.spatial.v1/.v2`, and the rule that per-layer products stay on schema 1. The spatial protocol/report `SPATIAL_SCHEMA_VERSION=1`, support rule, geometry, and storage payload behavior remain.
- `docs/superpowers/specs/2026-12-16-reusable-spatial-feature-fusion-design.md` / its plan references to generic spatial per-layer schema v1 and fused schema v2 (`SPATIAL_PRODUCT_READ_VERSIONS`) are superseded by the unversioned current spatial product structure; the fusion design's own feature/snapshot unversioning direction is unchanged.
- `docs/superpowers/specs/2026-12-10-artifact-and-table-contracts-design.md` X-07 references to `otuformer.global-readout.v1`, `otuformer.global-readout.binding.v1`, v2-only CLS feature readers, and spatial product version dispatch, to the extent they name versioned CLS/spatial identifiers.

## Global Constraints and Non-Goals

- Do not change the spatial protocol/report/query-plan `SPATIAL_SCHEMA_VERSION=1` or policy identifiers (`spatial-geometry-v1`, `conservative-resampling-v1`, coordinate adapter, mask sampling, key rule); only the spatial product/storage format and spatial ONNX metadata become unversioned.
- Do not remove released-version compatibility code or rename single-version identifiers (`otuformer.encoder.final-cls.v1`, `otuformer.backbone-state.v1`, policy/algorithm `-v1` IDs, `schema_version` fields on other artifacts such as query plans, evaluation reports, diagnostics, visualization, data provenance, measurement, and CLI schema).
- Do not change segmentation artifacts or the pending spatial-fusion design's runtime behavior.
- Do not change extraction option names/defaults or CLS readout semantics; only the persisted contract schema/identifiers change.
- Do not add new dependencies, a generic head framework, or a new design document.
- Every reader validates the single current structure before loading tensors or mutating outputs; old versioned payloads fail with an actionable retrain/regenerate error and no compatibility conversion.
- Where this plan references files without `src/otuformer/`, they are relative to that package.

## Target Formats

### Unified CLS Feature Contract (unversioned)

Replace the CLS flavor of `FeatureContract` and `ClsReadoutContract` with one `ClsFeatureContract` in `src/otuformer/vision/features.py`. Serialized keys:

| Field | Rule |
|---|---|
| `kind` | `"cls"` (unversioned type identifier) |
| `layers` | Ordered nonempty list of complete-block source descriptions (`path`, `channels`, `grid_hw` matches the existing layer descriptor shape) |
| `input_hw`, `patch_hw`, `prefix_tokens` | Existing validated values |
| `norm`, `norm_module` | `backbone` or `none`; `norm_module` is the exact module identity for `backbone`, `null` for `none` |
| `l2`, `l2_order`, `epsilon` | Existing v1/v2 meanings; `l2_order` in `per-layer`/`after-aggregation`; `after-aggregation` requires `l2=true` and is valid for `mean`/`concat`/`weighted-sum` (not `per-layer`) |
| `normalization`, `model_identity` | Existing validated mappings |
| `position` | Optional; omitted when absent (existing policy) |
| `source_preset` | `last`, `last4`, `distributed4`, or `null` for an explicit ordered layer selection |
| `aggregation` | `per-layer`, `mean`, `concat`, or `weighted-sum` |
| `norm_order` | `per-layer` or `after-aggregation`; `after-aggregation` is only valid for `mean` and requires an applied backbone norm (`norm=backbone`) |
| `patch_pool` | `null` or the existing exact object (`source`, `token_selection`, `pooling`, `coverage`, `norm`, `norm_order`) |
| `representations` | Ordered list of unified descriptors: `id`, `sources`, `channels`, `grid_hw: null`, `channel_slices`, and optional `cls_layer_slices` (only for the `cls-patch-concat` descriptor) |

Validation preserves the union of current v1 and v2 rules:

- Explicit selection (`source_preset == null`) accepts arbitrary ordered unique complete-block paths and requires aggregation consistency (single layer only `per-layer`; `mean`/`concat`/`weighted-sum` need at least two sources; per-layer has one descriptor per source). Preset selection resolves against actual backbone depth and must match the resolved ordered paths (`last` only with `per-layer`, multi-source presets with `mean`/`concat`/`weighted-sum`; `last4`/`distributed4` remain distinct identities when paths coincide at depth four).
- `weighted-sum` is expressible in the shared schema and remains rejected by extraction/export CLI validation until separately exposed; readout paths accept it where current v2 does.
- `patch_pool` non-null keeps current v2 rules: fixed final-block patch source; `cls-patch-concat` descriptor with `cls_layer_slices` only for `concat`; requires `norm=backbone`, `norm_order=per-layer`, `l2=false`, `l2_order=per-layer`.
- Readout validation remains in readout consumers: `feature_layer_preset` readout resolution requires `norm=backbone`, `norm_order=per-layer`, valid preset/aggregation/patch combinations, and `l2`/`l2_order` rules. The shared contract parser itself does not reject `norm=none` or `after-aggregation` extraction contracts.
- Keep the separate norm and L2 rules explicit: backbone `norm_order=after-aggregation` is `mean`-only and needs `norm=backbone`; `l2_order=after-aggregation` requires enabled L2 and is valid for `mean`, `concat`, and `weighted-sum` (rejected with `per-layer`). `concat` + post-aggregation L2 is a supported extraction/export behavior that must be retained; `weighted-sum` + post-aggregation L2 is a supported readout behavior (`vision/cls_readout.py` applies post-fusion L2) and remains unavailable to extract/export CLI.
- Remove `cls_feature_schema_version` from the contract, identities, reports, checkpoint configs, and validation. `cls_feature_contract_sha256` hashes the unified canonical JSON.
- One CLS descriptor schema replaces the duplicate `RepresentationSpec`/`ClsRepresentationSpec` CLS forms; spatial descriptors keep their current validation.

### ONNX and Readout Artifact Identifiers

- Replace `EMBEDDING_FEATURE_ONNX_METADATA_KEY` and `EMBEDDING_FEATURE_READOUT_ONNX_METADATA_KEY` with one unversioned key `otuformer.embedding.features`.
- CLS feature graph metadata envelope has exactly `contract`, `outputs`, `layout: "BC"` (no `schema_version`). Readout graphs additionally carry `otuformer.global-readout.binding` and copy the fitted readout artifact beside the graph as today.
- Replace `otuformer.global-readout.v1` with `otuformer.global-readout` and `otuformer.global-readout.binding.v1` with `otuformer.global-readout.binding`; artifact fields (`run_id`, `selected_epoch`, `update_count`, `feature_contract`, `feature_contract_sha256`, `feature_context`, `fitted_state` when applicable, `fitted_state_sha256`, `artifact_digest`) and digest rules stay; `feature_contract` now uses the unified contract and `artifact_digest` changes accordingly.
- Readout graph detection in `embedding/extractor.py` uses the presence of the readout binding key rather than a versioned metadata key.
- Add a fail-closed ONNX metadata preflight in `embedding/extractor.py` before generic inference fallback, with explicit routing:
  - First reject retired keys (`otuformer.embedding.features.v1/.v2`, `otuformer.global-readout.binding.v1`, `otuformer.spatial.v1/.v2`), duplicate declarations, or mixed/conflicting old+new keys before InferenceSession or output mutation.
  - Valid current declarations then pass to their strict readers: a graph with `otuformer.embedding.features` alone is a current CLS feature graph (without matching explicit feature options it fails with a usage error, never generic fallback); a graph with `otuformer.embedding.features` plus `otuformer.global-readout.binding` is a readout graph dispatched by the binding key and requires the readout artifact/sidecar (fails with usage/sidecar error before InferenceSession if unavailable); a graph with `otuformer.spatial` is refused by the embedding path with a spatial-path instruction.
  - Only graphs carrying none of these feature/readout/spatial metadata keys keep the released generic legacy embedding inference path. An old readout graph invoked without feature flags or `--readout-artifact` must fail before InferenceSession/output mutation.
- Remove `CLS_FEATURE_SCHEMA_VERSION`, `EMBEDDING_FEATURE_SCHEMA_VERSION`, `CLS_FEATURE_METADATA_KEYS`, and the duplicate metadata-key constants; keep `CLS_READOUT_PRESETS`/`CLS_READOUT_AGGREGATIONS` and the single unversioned identifiers above.

### Unified Spatial Feature Contract and Products (unversioned)

- `FeatureContract.to_json()` (spatial) has one shape for every product: the shared fields (`layers`, `input_hw`, `patch_hw`, `prefix_tokens`, `norm`, `norm_module`, `l2`, `epsilon`, `normalization`, `model_identity`, optional `position`) plus `aggregation`, `norm_order`, `l2_order`, and `representations`. `from_json(payload)` accepts only this exact current shape and no version argument; `FeatureContract.product_version` and the per-layer compact branch are removed.
- Remove `SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION`, `SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION`, `SPATIAL_PRODUCT_READ_VERSIONS`, `require_product_schema_version`, and the `otuformer.spatial.v1/.v2` metadata-key split.
- Spatial product manifests and index entries no longer carry `schema_version`. The manifest stores the unified `feature_contract`; index entries keep the existing fields without the per-entry version. `SpatialWriter` writes one structure for both per-layer and fused products; `SpatialReader` rejects manifests/entries that still carry `schema_version` (or otherwise miss the current fields) with a not-current-format error before using payloads. `logical_id()` hashes the unified contract and entry structure without a `schema_version` field.
- Spatial ONNX graphs use one metadata key, `otuformer.spatial`, with envelope keys exactly `{contract, outputs, layout, per_image_layout}` (no `schema_version`). The spatial export report records that single `metadata_key`, drops `schema_version`, and includes the unified contract. `read_spatial_onnx_contract` validates the single envelope/key/contract directly and rejects old versioned metadata.
- `SPATIAL_SCHEMA_VERSION = 1` remains the protocol/evaluation-report/query-plan schema version; `SPATIAL_PROTOCOL`, `SPATIAL_SUPPORT_VERSION`, `SPATIAL_COORDINATE_ADAPTER`, `SPATIAL_MASK_SAMPLING`, and `SPATIAL_KEY_RULE` remain unchanged. Extract/read run-effective records serialize the unified spatial contract.

### Classify Head (unversioned)

One head payload structure; no `format_version`:

- Required fields: `classes`, `linear` (`weight`, `bias`), `feature_identity`, `settings`, `validation`, plus `fit_roles` as currently written.
- Optional fields: `encoder_binding` (required when `feature_identity.source_kind == "final-cls-encoder"`, forbidden otherwise) and `readout_binding` (required when the feature identity carries a readout contract digest, forbidden otherwise).
- Binding records keep their current field sets; `readout_binding.format` equals the unversioned readout artifact identifier.
- Remove `HEAD_FORMAT_VERSION*` constants and all version dispatch; `load_head`/`peek_head_*` validate the single structure directly. Identity records no longer carry `cls_feature_schema_version`; readout identity is identified by the contract digest (and binding where applicable).

### Classify Training Snapshot (unversioned)

One snapshot payload structure; no `training_snapshot_version`:

- Required top-level fields: `run_id`, `binding`, `settings`, `fit`, `lineage`.
- `settings` records the complete current option set (`DOWNSTREAM_FIT_OPTIONS` union including readout options: `feature_layer_preset`, `feature_aggregation`, `feature_patch_pool`), with readout options `null`/`false` when not in readout mode.
- `fit` always contains the current base fields (former v2 set: `numeric_mode`, `lr_schedule_state`, `augmentation_state`, online backbone/device state when applicable) plus the readout group (`readout`, `best_readout`, `best_completed_steps`, `readout_binding`, `best_readout_binding`, `source_cache_identity`) as a complete set only when the run is in readout mode; absent otherwise. Reject partial/mixed readout groups.
- Remove `SNAPSHOT_VERSION*`, `V1_FIT_FIELDS`/`V2_FIT_FIELDS`/`V3_READOUT_FIT_FIELDS`, `fit_state_for_version`, and all v1 continuation restrictions. `DOWNSTREAM_FIT_OPTIONS_V2`/`_V3` collapse into one `DOWNSTREAM_FIT_OPTIONS`; fresh and resumed runs write/read the same structure.
- Old snapshots carrying `training_snapshot_version` or missing current fields are rejected before optimizer loading or output mutation with a restart-training instruction.
- Rename current readout optimizer layout identifiers from `v2_readout_supcon`/`v2_readout_prototype` to `readout_supcon`/`readout_prototype` in `training/finetune_support.py` and related tests/config validation; old names are rejected.

## Tasks

### Task 1: Implement the unified CLS contract

**Files:** `src/otuformer/vision/features.py`, `src/otuformer/constants.py`; tests `tests/vision/test_cls_readout_contract.py`, `tests/spatial/test_spatial_storage.py` if shared helpers change.

- [ ] Add `ClsFeatureContract` with the fields/validation above and one `to_json`/`from_json` pair; remove `cls_feature_schema_version` and the CLS branches from `FeatureContract`; leave the spatial `FeatureContract` serialization for Task 3 to unify.
- [ ] Unify the resolver path so explicit-layer extraction and preset/readout construction both return `ClsFeatureContract`; keep readout-specific restrictions in the readout resolver/wrappers. Replace `ClsReadoutChoice.contract_version` with a non-version predicate for the default final-CLS choice (derived from preset/aggregation/patch; no version field).
- [ ] Remove `CLS_FEATURE_SCHEMA_VERSION`, `EMBEDDING_FEATURE_SCHEMA_VERSION`, `CLS_FEATURE_METADATA_KEYS`; add/replace unversioned metadata/artifact constants in `constants.py`; update `vision/features.py` `__all__`.
- [ ] Make `cls_feature_contract_sha256` hash the unified canonical JSON only; update existing callers/tests for the new contract field set.
- [ ] Add tests covering unified round trips for: explicit multi-layer `per-layer`, `mean`, `concat`, `norm=none`, `after-aggregation` norm/L2 orders, `l2` enabled, an explicit `concat` + post-aggregation L2 contract/extract/export regression, and a `weighted-sum` + post-aggregation L2 readout-contract regression; preset `last`/`last4`/`distributed4`; `weighted-sum`; `patch_pool` with and without `concat`; invalid combinations and unknown/missing fields.

### Task 2: Update extraction, export, readout artifact, checkpoint and finetune consumers

**Files:** `src/otuformer/embedding/extractor.py`, `src/otuformer/embedding/cls_readout_extractor.py`, `src/otuformer/vision/export.py`, `src/otuformer/vision/readout_artifact.py`, `src/otuformer/vision/cls_readout.py`, `src/otuformer/vision/checkpoint.py`, `src/otuformer/training/finetune_loop.py`, `src/otuformer/training/finetune_support.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli/finetune.py` (only if non-help code uses contract versions).

- [ ] Update extraction/export to build and serialize `ClsFeatureContract`; emit one ONNX metadata key/envelope without `schema_version`; keep explicit feature extraction capabilities and default legacy embedding graph behavior unchanged; drop `cls_feature_schema_version` from effective/report records and provenance.
- [ ] Update readout extraction/export/artifact code to use the unified contract, unversioned artifact/binding identifiers, and unified graph metadata; keep fitted-state validation, initializer equality, sidecar paths, and context checks; detect readout graphs by binding key only after the fail-closed preflight rejects retired/conflicting keys.
- [ ] Add extractor ONNX preflight tests: retired `otuformer.embedding.features.v2` / `otuformer.global-readout.binding.v1` readout graphs fail without feature flags or `--readout-artifact` before InferenceSession/output mutation; mixed/duplicate old+new metadata and conflicting declarations fail; current CLS feature graph without explicit feature options fails with a usage error; current readout graph with valid binding and artifact dispatches successfully (positive current-readout case); current spatial graph is refused by embedding; a genuine released legacy embedding graph with no feature metadata still runs.
- [ ] Update checkpoint/finetune readers/writers to check the unified contract (no version check): `vision/checkpoint.py` fused-width lookup, `finetune_support._declared_readout_width`, `finetune_loop` resume contract check and config fields. Rename readout optimizer layouts to `readout_supcon`/`readout_prototype`.
- [ ] Update readout choice handling in `finetune_loop.py`, `cli/constraints.py`, and `embedding/extractor.py` to use the non-version predicate; default final-CLS training remains without readout artifact/binding.
- [ ] Update tests in `tests/vision/test_readout_artifact.py`, `tests/vision/test_readout_onnx.py`, `tests/vision/test_cls_readout_acceptance.py`, `tests/embedding/test_extractor.py`, `tests/embedding/test_cls_readout_extract.py`, `tests/spatial/test_spatial_export.py` (CLS metadata assertions only), `tests/training/test_finetune_cls_readout.py`, and any helpers that construct old contract payloads.

### Task 3: Unify spatial product structures and ONNX metadata

**Files:** `src/otuformer/vision/features.py`, `src/otuformer/constants.py`, `src/otuformer/vision/export.py`, `src/otuformer/spatial/storage.py`, `src/otuformer/spatial/records.py`, `src/otuformer/spatial/extractor.py`; tests under `tests/spatial/` and any export helpers.

- [ ] Remove the spatial contract version branch and `product_version`; serialize/parse the single current `FeatureContract` shape (including `aggregation`, `norm_order`, `l2_order`, `representations` for every spatial contract) while keeping spatial protocol/report versions unchanged.
- [ ] Remove product `schema_version` fields from spatial manifests/index entries and `logical_id()` payload; update `SpatialWriter`/`SpatialReader` to write/validate the single current structure and reject old versioned products before payload use; remove `require_product_schema_version` and version constants.
- [ ] Replace `otuformer.spatial.v1/.v2` with one `otuformer.spatial` metadata key and envelope without `schema_version` in `vision/export.py`; update spatial export report fields; update `spatial/extractor.py` effective contract serialization; keep query-plan/evaluation `SPATIAL_SCHEMA_VERSION=1` unchanged.
- [ ] Update spatial tests: `tests/spatial/test_spatial_storage.py`, `test_spatial_export.py`, `test_spatial_onnx.py`, `test_spatial_features.py`, `test_spatial_extract.py`, `test_spatial_cli.py`, `test_spatial_diagnostics.py`, `test_spatial_evaluation.py`, `test_spatial_cam_parity.py`, and shared support helpers; replace versioned structure assertions with single-structure round trips and old-format rejection tests.

### Task 4: Unversion classify head, snapshot, and fit options

**Files:** `src/otuformer/downstream/classify/head.py`, `src/otuformer/downstream/classify/snapshots.py`, `src/otuformer/downstream/classify/commands.py`, `src/otuformer/downstream/classify/operations.py`, `src/otuformer/downstream/classify/context.py`, `src/otuformer/downstream/classify/features.py`, `src/otuformer/constants.py`, `src/otuformer/cli/downstream_classify.py` (non-help code).

- [ ] Remove `HEAD_FORMAT_VERSION*`, `format_version` fields/peek version logic, and version branches in `save_head`/`load_head`/`peek_head_format`; validate optional bindings by feature/readout identity presence; remove `cls_feature_schema_version` from identity and head validation.
- [ ] Remove `SNAPSHOT_VERSION*`, versioned field subsets, `fit_state_for_version`, and v1 continuation branches; implement one current snapshot validation/writer with optional complete readout group; collapse `DOWNSTREAM_FIT_OPTIONS_V2`/`V3` into one `DOWNSTREAM_FIT_OPTIONS`.
- [ ] Update `classify/commands.py`, `context.py`, `operations.py`, `features.py` for the single structures and unified contract; remove `readout_mode`/head dispatch based on version fields while preserving the semantic condition for when readout mode applies.
- [ ] Update tests across `tests/downstream/test_classify_training_controls.py`, `test_training_controls_acceptance.py`, `test_final_cls_consumers.py`, `test_classify_cls_readout_training.py`, `test_classify_cls_readout_inference.py`, `test_classify_online_resume.py`, `test_downstream_audit.py`, `test_downstream_audit_followup.py`, `test_downstream_review_roundtrip.py`, `test_downstream_commands.py`, `test_downstream_head.py`; remove obsolete v1/v2/v3 compatibility tests and add rejection tests for old version fields/shapes.

### Task 5: Sync help, command docs, and workflow skill

**Files:** `src/otuformer/cli/finetune.py`, `src/otuformer/cli/downstream_classify.py`, `src/otuformer/cli/extract.py`, `src/otuformer/cli/export.py`; `docs/commands/{finetune,downstream-classify,extract,export}.md` and `.cn.md`; `skills/otuformer-workflow/references/workflow.md` (and `SKILL.md` only if affected wording remains); `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py` as needed.

- [ ] Remove `CLS contract v1/v2`, `legacy final CLS (v1)`, `v2 CLS readout`, `global-readout.v1`, `features.v1/.v2`, `spatial.v1/.v2`, and `cls_feature_schema_version` wording from CLI help and synchronized English/Chinese command docs; describe the single current CLS/spatial contracts and unversioned readout identifiers and the default final-CLS behavior. Keep `spatial-geometry-v1` protocol wording and released-version notes.
- [ ] Update workflow skill text for the unified CLS/readout/spatial identifiers and classify formats.
- [ ] Re-grep `src/`, `docs/commands/`, `skills/`, and `tests/` for removed identifiers/constants to ensure no stale references remain outside `docs/superpowers/` historical records.

### Task 6: Verification and review gate

- [ ] Run focused checks: `pytest tests/vision/test_cls_readout_contract.py tests/vision/test_readout_artifact.py tests/vision/test_readout_onnx.py tests/vision/test_cls_readout_acceptance.py tests/embedding/test_extractor.py tests/embedding/test_cls_readout_extract.py tests/training/test_finetune_cls_readout.py`.
- [ ] Run classify and docs gates: `pytest tests/downstream/test_classify_training_controls.py tests/downstream/test_training_controls_acceptance.py tests/downstream/test_final_cls_consumers.py tests/downstream/test_classify_cls_readout_training.py tests/downstream/test_classify_cls_readout_inference.py tests/downstream/test_classify_online_resume.py tests/downstream/test_downstream_commands.py tests/downstream/test_downstream_head.py tests/downstream/test_downstream_audit.py tests/downstream/test_downstream_audit_followup.py tests/downstream/test_downstream_review_roundtrip.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py`.
- [ ] Run spatial gates: `pytest tests/spatial/test_spatial_storage.py tests/spatial/test_spatial_export.py tests/spatial/test_spatial_onnx.py tests/spatial/test_spatial_features.py tests/spatial/test_spatial_extract.py tests/spatial/test_spatial_cli.py tests/spatial/test_spatial_diagnostics.py tests/spatial/test_spatial_evaluation.py tests/spatial/test_spatial_cam_parity.py`.
- [ ] Run the broader affected CPU gate (vision, embedding, downstream classify-supporting suites, training finetune suites, spatial suites, docs/cli) and report exact pass/skip counts and device limits. Do not claim CUDA/MPS or full-suite verification unless actually run.
- [ ] Final audit: verify no version dispatch/fields remain in the converged families, defaults/help/docs/skill/tests match, and no released-compat or segmentation files changed unintentionally.

## Approval Gate

Execution of Tasks 1–6 requires explicit operator approval of this plan. No commit, push, tag, release, or project version change is authorized here. If implementation discovers a semantic conflict with the unified CLS/spatial schema or classify structure, stop and report it before deviating.
