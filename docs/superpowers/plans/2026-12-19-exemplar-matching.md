# Exemplar-Guided Matching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide an executable, reviewable sequence for implementing the exemplar localization behavior specified in the linked design, under this plan's operator acceptance gates.

**Architecture:** Add an exemplar-owned workflow under `otuformer.downstream.segment` that consumes the shared frozen `regions` feature source and geometry, implements official INSID3 correspondence/clustering/aggregation, and exposes reference-conditioned inference through the segment CLI. The exemplar prediction product and writer are task-owned; they reuse only compatible record primitives and shared metric computations, not the existing `PredictionWriter` task allowlist or a semantic/regions artifact schema. Arithmetic-mean score fusion is a separately identified operator-approved OTU-Former extension.

**Tech Stack:** Python, PyTorch, NumPy, SciPy/scikit-learn where compatible with repository conventions, Typer, existing OTU-Former segment feature/geometry/evaluation helpers, pytest.

**Spec:** [Exemplar-Guided Matching Design](../specs/2026-12-19-exemplar-matching-design.md)

**Status (2026-12-19):** Approved by operator as the implementation plan. This document approval does not itself authorize implementation or the proposed persisted formats; the operator acceptance gates below remain in force.

## Global Constraints

- The linked design and this plan are **approved by the operator on 2026-12-19 as documents**; this approval does not itself authorize implementation or the Task 1/4/5 persisted-format gates.
- No roadmap edit is part of this plan. Exemplar matching is frozen-feature inference research; training-based detection/segmentation or decoder/head work remains a separate design, evidence and operator-approval track.
- Keep existing `downstream segment regions` K-means behavior and product semantics unchanged.
- Use the shared `regions` frozen-feature resolver: teacher branch, backbone norm, single-stage fusion, `per-layer` for one source and `mean`/`concat` for multiple sources. Reject learned, weighted-sum, same-grid, and multi-scale fusion.
- Do not add Part-DINO `--region-resolution` to exemplar matching.
- Official INSID3 uses prototype averaging, forward `sim > 0` with the 90th-percentile empty fallback, backward nearest-token voting at `ceil(S/2)`, average-linkage cosine agglomeration (`tau=0.6`, distance threshold `0.4`), code-authoritative area weighting and strict `combined > 0.2`, bilinear finalization (`align_corners=False`, `>0.5`), and no CRF.
- Arithmetic-mean score fusion is an operator-approved OTU-Former-specific non-official extension; identify it separately in products, reports, and docs.
- Positional basis follows released code: ImageNet-normalized zero input, per-position channel L2 normalization, centered `E ∈ R^{D×P}`, SVD `E=UΣVᵀ`, basis `U[:, :s]`.
- Numerical rank uses `tol = max(D, P) * eps(dtype) * sigma_max`; all candidate ranks must be positive, `< D`, and no greater than this numerical rank.
- Rank candidates are 500 (when feasible), `floor(D/8)`, `floor(D/4)`, and `floor(D/2)`. Select per task/dataset/concept using INSID3-compatible foreground IoU; record calibration method and rank provenance. For one reference without independent validation, use `floor(D/4)` or the smallest valid candidate and mark the result exploratory/uncalibrated.
- Online checkpoint runs construct the basis from the checkpoint feature source. A spatial-cache run that requests debiasing must also receive an explicitly compatible positional-basis artifact; `--checkpoint` and `--spatial-input` remain mutually exclusive under the shared resolver. Reject a missing or mismatched basis before output activation.
- Mask support matches released `load_mask` / `downsample_mask`, including source-to-image nearest resize, image-to-grid bilinear resize, nearest fallback, and foreground-centroid fallback. Box references use continuous half-open `box_xyxy` with pixel-center inclusion and clipping; point references use half-up `floor(value + 0.5)` ties. Box/point rasterization and invalid-reference handling are explicit adaptations.
- Invalid box/point references may be removed only when at least one valid reference remains; reference/target overlap is rejected. A successful empty `not_found` prediction carries full image support.
- Exemplar prediction products own their task type, schema/artifact version, and compatibility policy. Do not use the existing `PredictionWriter` for the new task type unless a separately approved shared-artifact change updates its allowlist and tests; this plan chooses a task-owned writer.
- Reuse shared `ImagePrediction`/`MaskObject` primitives and metric computations only where contracts match. The task-owned reader adapts exemplar products to shared evaluator inputs without claiming the existing shared product reader supports a new task type.
- `--counts-reference` is valid only when candidate-component export is enabled and the operator declares the referenced truth count column to have `candidate-components` semantics. It is an explicit semantic declaration, not an automatic inference from an arbitrary CSV column. Reject any other count semantic.
- User-facing command changes require paired English/Chinese command documentation.
- **Commit gates:** Each implementation task is audited by `reviewer`; only after that task's review is accepted and focused checks pass may that task be committed separately using explicit paths. Do not commit the plan or create an extra integration/final commit until the operator approves after all implementation tasks are complete. No push/release is included.

## Proposed Input and Artifact Contracts (Pending Operator Acceptance)

These are plan proposals, not an approved schema change. Accepting implementation must include these new task-owned formats; no existing product format changes.

### CLI and Request Fields

The new leaf is `otuformer downstream segment exemplar`. Every hyphenated option below maps to its underscored `ExemplarRequest` field. The option order and `rich_help_panel` ownership follow `downstream segment regions`; `--out-dir`, `--overwrite`, and `--resume` use the `regions` order. These are proposed interface decisions, not an approved runtime change.

- **Input data, in order:** `--input-data`, `--predictions`.
- **Feature source, in order:** `--checkpoint`, `--spatial-input`, `--feature-branch` (default `teacher`), `--feature-layers`, `--feature-layer-preset`, `--feature-norm` (default `backbone`), `--feature-aggregation`, `--feature-fusion` (default `single-stage`), `--extract-size` (default `auto`), `--input-images-dir`, `--basis-artifact`.
- **Exemplar, in order:** `--reference-manifest`, `--support-type mask|box|point`, `--reference-mode one-shot|multi-shot` (default `multi-shot`), `--fusion-mode prototype|score` (default `prototype`), `--feature-view raw|debiased` (default `raw`), `--calibration-data`, `--calibration-coco-instances`.
- **Evaluation and reporting, in order:** `--truth-data`, `--coco-instances`, `--categories`, `--assume-annotations-complete`, `--input-bbox-format`, `--boundary-tolerance-px`, `--connectivity 4|8` (default `8`), `--counts-reference`, `--counts-reference-semantics candidate-components`. `--group-column` is not applicable because exemplar has no semantic train/evaluate group-disjoint workflow.
- **Runtime and reproducibility, in order:** `--device`, `--batch-size`, `--num-workers`, `--cpus`. There is no `--seed`: reference selection is frozen by the manifest's recorded seed or deterministic rule, and matching has no other public stochastic operation.
- **Output and safety, in order:** `--out-dir`, `--overwrite`, `--resume`, `--save-object-crops`, `--megaregion-distance-px`, `--save-masked-image`, `--save-overlay`, `--output-bbox-format`, `--coco-representation merged|components|both` (default `both`), `--coco-mask-format rle|polygon|both` (default `rle`), `--export-components`, `--save-basis`.
- `--input-data` and `--input-images-dir` follow the shared path conventions; exactly one of `--checkpoint` or `--spatial-input` is accepted for inference. `--input-data` omitted follows the shared `regions` all-source-images default before overlap checks; because references and calibration images must be disjoint from targets, callers must pass an explicit selection when references or calibration images belong to the source set. Targets require RGB images only and no alpha/COCO foreground. `--reference-manifest PATH` is required for inference. `--basis-artifact PATH` is accepted only for spatial-input/debiased inference; checkpoint/debiased inference constructs the basis and may write it with `--save-basis PATH`. Reject basis options for raw inference, reject `--save-basis` with spatial-input, and expose no manual rank option. Online prediction with paired `--truth-data`/`--coco-instances` finalizes prediction artifacts, runs the exemplar evaluation adapter, and publishes completion only after evaluation succeeds; an evaluation failure leaves a partial/failed resumable run. Without paired truth inputs, no online evaluation runs; use offline `--predictions` evaluation instead.
- Shared COCO exports are supported for the final merged mask and optional candidate components; they are additive views and do not change matching. `--connectivity` controls component partitioning/counts and crop grouping only, never the concept mask or matching scores.
- Optional `--calibration-data PATH` must be paired with `--calibration-coco-instances PATH`; COCO identities must resolve to the manifest dataset and exact concept, with eligible confirmed-positive truth for every selected image. Negative, unknown, missing or incompatible truth is rejected. Calibration images must be disjoint from references, reported targets and held-out species.
- Debiased rank mode resolves as complete calibration pair -> independent validation; absent pair with multiple valid references -> leave-one-reference-out; absent pair with one valid reference -> uncalibrated single-reference fallback. A partial pair is rejected, calibration inputs are rejected for raw-only inference, and all declared calibration conditions are attempted before one rank is frozen for the scope.
- Offline evaluation uses `--predictions`, `--truth-data`, `--coco-instances`, `--categories`, `--assume-annotations-complete`, `--input-bbox-format`, `--boundary-tolerance-px`, `--connectivity`, `--counts-reference`, and `--counts-reference-semantics candidate-components` (count pair only under the component-export/declaration rule); it loads the exemplar product with its task-owned reader and rejects inference-only options (`--checkpoint`, `--spatial-input`, feature-source/runtime encoding options, `--input-data`, `--input-images-dir`, reference/support/fusion/view, `--basis-artifact`, `--save-basis`, `--calibration-*`, `--export-components`, `--save-*`, `--resume`, `--region-resolution`). Count comparison requires exported components in the loaded product.
- Online prediction supports the shared in-place `--resume` journal/recovery contract through a thin task adapter over shared `otuformer.downstream.batch_resume.BatchJournal` primitives (`open`, `bind_source`, `read_unit`, `commit_unit`, `commit_publication`) plus task-owned adapter logic; do not reuse old product-specific segment recovery helpers. It is incompatible with `--overwrite`, permits one active writer, validates unchanged request identity (feature source/feature contract, reference manifest, basis artifact, calibration/rank selection, conditions, target selection, export/COCO settings, implementation identity), binds source-image digests, reuses only rows whose authenticated unit metadata and every managed payload digest validate, invalidates attached evaluation before recomputation, and writes the final publication receipt only after prediction finalization and any online evaluation complete. Missing/malformed/foreign journal state, changed identity or changed source bytes fails before encoder/output activation; partial runs remain resumable and are never reported complete. Offline `--predictions` evaluation rejects `--resume`.
- Do not copy `regions`- or `discover`-specific options such as `--foreground-source`, `--method`, `--k`, `--prototypes`, `--feature-source`, `--max-candidates`, `--reference-data`, `--inference-mode`, `--tile-*`, `--tta-scales`, or `--refine-boundaries`. They have no exemplar meaning.

### Operator Acceptance Gates for Proposed Formats

The manifest, positional-basis NPZ, exemplar prediction product, and recovery/resume binding below are proposed persistent formats. Before Task 1 implementation, the operator must separately accept the positional-basis contract; before Task 4 implementation, the operator must separately accept the reference-manifest/request contract; before Task 5 implementation, the operator must separately accept the exemplar prediction product, export, and recovery/resume binding contract. Until each gate is accepted, the corresponding task stops and no format is written. The field lists are implementation proposals, not approval by inclusion in this document.

### Frozen Reference Manifest

`--reference-manifest` is UTF-8 JSON with `schema_version: "otuformer.exemplar.references.v1"`, `dataset_id`, `concept` (exact COCO category name), `species_condition`, `selection` (seed or deterministic rule), ordered `references`, `exclusions` and `calibration_conditions`.

Each reference declares stable `image_key`, `image` path, `annotation_id`, species identity when required by the declared condition, original `width`/`height`, and available supports: binary `mask` path, original-coordinate `box_xyxy: [x0,y0,x1,y1]`, and/or `point_xy: [x,y]`. Relative input paths are normalized lexically and then resolved; symlink components and symlink targets are rejected, and the resolved target must remain under the manifest directory. Geometry must be finite and image/annotation identities unambiguous. `box_xyxy` uses continuous original-image coordinates and a half-open rectangle `[x0,x1) × [y0,y1)`; `x0 < x1`, `y0 < y1`, and out-of-image coordinates are allowed before clipping to `[0,width] × [0,height]`. Rasterization includes original pixel centers `(x+0.5,y+0.5)` inside the clipped half-open rectangle, then follows the shared image-to-grid transform. A box whose clipped extent has zero area is invalid and produces `invalid_reference`; it is removable only under the multi-reference rule. `point_xy` must be finite and lie in `[0,width) × [0,height)`; map scaled grid coordinates with `floor(value + 0.5)` (round half up, including exact half-grid ties), then clamp to the grid bounds. Out-of-image points are `invalid_reference`. Rasterization is performed by Task 3 and its resolved support geometry/transform identity and hash are recorded in run provenance; the manifest stores source support inputs, not a mutable rasterized mask. An unavailable requested support condition is an input error, not an invented prompt.

`calibration_conditions` is an ordered nonempty list of `{support_type, reference_mode, fusion_mode}` declarations and is the complete calibration set for the scope. Every listed condition with available required annotations is attempted in the same calibration selection; a missing annotation permits omission only when the omission and reason are recorded, and a condition with no valid fold is not silently treated as scored. At least one valid fold must remain or calibration fails. The selected rank is reusable only for the same checkpoint/feature recipe/input-size/task/dataset/concept scope and the same declared calibration-condition set. Products may request a subset after the rank is frozen; a product may not claim this rank for a condition outside that set without a new calibration scope. For leave-one-reference-out, each fold removes its held-out image from every prompt; box/point may be derived only by fixed transforms explicitly recorded in that reference's manifest support metadata. The single rank score accumulates eligible foreground intersection/union across all valid folds and declared conditions, then computes foreground IoU; do not average per-image/per-condition IoUs. Raw comparisons reuse the same frozen rank provenance where applicable but do not run rank calibration.

### Positional Basis Artifact

Basis files are a single NPZ opened with `allow_pickle=False`, containing `vectors` (finite floating `D × max_candidate` orthonormal left singular vectors), `singular_values`, and a UTF-8 JSON `metadata` scalar. Metadata requires `schema_version: "otuformer.exemplar.positional-basis.v1"`, checkpoint content identity/branch, feature identity/recipe, input size/grid, zero-input normalization rule, source snapshot, SVD dtype/settings, numerical-rank tolerance/rank and legal candidate ranks. Validate dimensions, dtype, finiteness, orthonormality, legal candidates and source compatibility before output activation. Reject unknown versions; no legacy migration exists. Rank selection/provenance is separate, so loading a basis does not bypass calibration.

Reject unreadable/malformed input artifacts, paths colliding with inputs/products, and protected output destinations before creating output. All artifact paths use lexical normalization followed by resolved-real-path checks: reject absolute record paths, `.`/`..` escapes, any symlink component or symlink target, and any resolved path outside its declared manifest/product root. Apply the same rule to basis input/output paths and require an existing non-symlink parent. Basis writes use repository atomic-publication conventions; write the temporary file inside the destination directory, recheck real-path containment before replace, reject input/output aliasing and protected destinations, and do not overwrite inputs or create a persistent debiased feature cache.

### Exemplar Prediction Product and Scores

The task-owned product root contains `manifest.json`, `predictions/predictions.jsonl`, `predictions/labels/<stem>.png`, and `predictions/support/<stem>.png`; optional managed component/COCO/crop files remain under `predictions/` subdirectories (`predictions/components/`, `predictions/coco/`, `predictions/crops/`, `predictions/masked/`, `predictions/overlay/`). This layout is required because the shared `BatchJournal.commit_unit` and validation contract permits managed payloads under the existing `predictions/` top-level directory and rejects arbitrary root/masks/supports paths. `manifest.json` requires `task_type: "exemplar"`, `schema_version: "otuformer.segment.exemplar.v1"`, `artifact_version: 1`, source/feature identity, concept/dataset scope, full reference/condition identities, basis/rank selection provenance, component-export setting and count declaration (nullable). Required image record fields are `image_key: str`, `width/height: int`, `mask_path/support_path: str`, `status: "found"|"not_found"`, `score: finite float|null`, `score_basis: str|null`, and `components: list`. Paths are relative to the product root, remain under `predictions/`, contain no symlink component, and are verified on read; dimensions/support values and status/mask consistency are validated. Required condition metadata includes feature view, reference mode, fusion mode, method/version and official-versus-extension identity.

Online evaluation is attached under `evaluation/` with the fixed inventory `summary.json`, `metrics.csv`, `per_image.csv`, `per_image_boundaries.csv`, `per_object_coverage.csv`, `evaluation_provenance.json`, `run_provenance.json`, and optional `coco_id_map.json`/`coco_metrics.csv`/`confusion.pdf`/`confusion_matrix.csv`/`confusion_matrix_normalized.csv`/`per_class.csv`. The evaluator must write an explicit `summary.json` status and an `evaluation_provenance.json` binding to the prediction-manifest digest. Resume invalidation sets summary status to `incomplete` before removing/replacing evaluator-owned files; final publication requires every applicable listed file, matching digests, complete summary, and provenance bound to the final prediction manifest. A failure after prediction finalization leaves the receipt absent and the run resumable.

- Nonempty mask with accepted contributors: `status="found"`, score is maximum accepted contributing cluster `combined`, `score_basis="max-accepted-cluster-combined"`.
- Empty successful prediction: `status="not_found"`, empty foreground, full support, `score=null`, `score_basis=null`, components empty. Never assign a score to an empty mask.
- Nonempty no-matched-cluster fallback: `status="found"`, `score=null`, `score_basis="candidate-support-fallback"`, with fallback reason recorded in diagnostics.
- Exported component fields: stable `component_id`, RLE, `bbox_xywh`, integer `area`, nullable `score`, nullable `rank`, and `score_basis`. Scored components use maximum accepted contributing-cluster score, sort descending (ties by stable component ID), and receive consecutive one-based ranks. Fallback-only components have null score/rank, `score_basis="candidate-support-fallback"`, and follow scored components in stable component order. This is ranking within an export/condition, not a cross-view probability.
- Reuse `ImagePrediction` for label/support arrays. Reuse numeric-score `MaskObject` only for scored objects; a task-owned `ExemplarComponent` record represents nullable-score components. Do not weaken `MaskObject.score`, invent zero/NaN scores, or pass null objects through an incompatible shared primitive. Candidate evaluators consume masks/boxes through an adapter independent of optional ranking scores.
- `--resume` uses a task-owned adapter over the shared `BatchJournal` (`.batch-resume/manifest.json`, source digest records, per-unit records and `.batch-resume/final.json`). The binding uses `operation="exemplar"`, `requested_keys` for ordered target unit keys, and `ids` for the union of target, reference and calibration source identities; a separate canonical `source_roles` value records which IDs belong to each role without changing shared helper semantics. Because `BatchJournal._check_source_key` validates `ids`/`requested_keys`, every target/reference/calibration source key is eligible for `bind_source`, so changed bytes are rejected. It excludes execution-only fields but includes feature/source identity, reference manifest and basis identities, calibration/rank/condition identities, target keys, source-role mapping, export/COCO settings and implementation identity. Per-target units record status, source digest, product payload digests and schema-validating metadata; reuse requires authenticated unit metadata plus successful payload re-read, otherwise the unit is recomputed or the run fails under the shared recovery contract. Resume invalidates attached evaluation before recomputation, preserves verified unrelated rows, rejects foreign/malformed/changed state and source bytes before activation, and writes the final receipt only after all requested prediction rows and online evaluation artifacts are complete. The adapter must call shared journal helpers for atomic records, path confinement, digest verification and publication; it must not define a second journal format. Offline evaluation rejects `--resume`.
- `invalid_reference` is an input failure, never a target prediction row. Record removed invalid references/reasons in the resolved manifest/run provenance. If none remain, fail preflight via `RunOutcome` and normal failure logging without activating a successful prediction product. Do not synthesize target `not_found` rows.

The exemplar reader rejects other task/schema versions and missing required fields, tolerates additive optional fields only within this schema, and never aliases legacy semantic/discovery/regions products. No conversion/migration is introduced. Existing shared readers/writers stay unchanged and reject the exemplar product.

## Review Focus

1. **Tiny or low-resolution feature grids:** near-zero singular values must not yield arbitrary basis directions; test numerical-rank tolerance, candidate filtering, and no-candidate failure.
2. **Reference support becomes empty after mapping:** test mask centroid fallback, box clipping/invalid support, point rounding/clamping, multi-reference invalid-item handling, and reference/target disjointness.
3. **Candidate support is non-empty but the final mask is empty:** test strict seed thresholding and full-support `not_found` publication.
4. **Partial/unknown annotation coverage:** preserve existing truth eligibility/status behavior; do not count unknown rows as confirmed empty.
5. **Multiple references and score-fusion extension:** test majority vote for odd/even reference counts, official prototype averaging, separately identified score fusion, and condition isolation.

---

## File Map

- Create `src/otuformer/downstream/segment/exemplar/positional.py`: basis construction, numerical rank and legal candidate filtering, raw/debiased views, and versioned basis artifact IO/compatibility checks.
- Create `src/otuformer/downstream/segment/exemplar/calibration.py`: task-scoped rank selector and calibration-fold construction; matching is supplied later by the runtime callback.
- Create `src/otuformer/downstream/segment/exemplar/matching.py`: reference support/prototype construction, official correspondence, average-linkage clustering, seed selection and aggregation; isolated score-fusion extension.
- Create `src/otuformer/downstream/segment/exemplar/inputs.py`: request validation, pure `build_exemplar_binding(request, requested_keys, *, implementation_identity) -> Mapping`, reference manifest and count-semantic declarations, feature-recipe resolution, basis-artifact binding, and condition identity.
- Create `src/otuformer/downstream/segment/exemplar/runtime.py`: orchestration through the shared segment feature source and geometry, calibration orchestration, prediction records and task-owned writer.
- Create `src/otuformer/downstream/segment/exemplar/artifacts.py`: fully task-owned exemplar product schema/reader/writer and connected-component/COCO export adaptation using compatible shared primitives; do not call shared `PredictionWriter` or `open_predictions` for the exemplar task type.
- Create `src/otuformer/downstream/segment/exemplar/recovery.py`: thin exemplar adapter over shared `otuformer.downstream.batch_resume.BatchJournal`; do not fork journal serialization, single-writer, digest, path-safety or publication-record logic. Consume Task 4 `build_exemplar_binding` for `BatchJournal.open(... operation="exemplar", binding=...)`, `preflight_resume` for task-owned manifest/source checks plus `BatchJournal.open(... resume=True)`, `prepare_resume` for `BatchJournal.open`/`bind_source` and task-owned evaluation invalidation, `reuse_completed` for `read_unit` plus task-owned product re-read, `invalidate_attached_evaluation` for the fixed `evaluation/` inventory, and `publish_exemplar` for `commit_publication` after product/evaluation digest validation. Do not call old product-specific `segment.recovery.prepare`, `activate`, `reuse`, `finalize`, `publish` or hard-coded invalidation helpers.
- Normative owners to follow: `docs/superpowers/specs/2026-07-18-output-safety-and-resume-design.md`, `docs/superpowers/specs/2026-12-10-artifact-and-table-contracts-design.md`, `docs/superpowers/specs/2026-12-10-cli-output-and-run-logging-design.md`, and `docs/superpowers/specs/2026-11-07-development-testing-policy.md`. The task-owned formats remain subject to the explicit operator gates below.
- Create `src/otuformer/downstream/segment/exemplar/evaluation.py`: concept-union and component-count adapters; load via the exemplar reader, then call compatible shared metric/report helpers.
- Modify `src/otuformer/cli/downstream_segment.py`: register the exemplar leaf without changing existing leaves.
- Create tests under `tests/downstream/segment/exemplar/` for positional, calibration, matching, inputs, runtime, artifacts, CLI, evaluation and end-to-end behavior.
- Modify `docs/commands/downstream-segment.md` and `docs/commands/downstream-segment.cn.md` for the command contract once implementation is approved.
- Modify `skills/otuformer-workflow/references/workflow.md` with conditional exemplar guidance, not a parallel parameter registry; update `tests/docs/test_workflow_skill.py` accordingly. Update paired `README.md` / `README.cn.md` navigation only where the new command changes existing task summaries.

## Task 1: Positional Basis and Versioned Basis Artifact

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/positional.py`
- Test: `tests/downstream/segment/exemplar/test_positional.py`
- Reuse: `src/otuformer/downstream/segment/features.py`

**Interfaces:**
- `build_positional_basis(source, *, image_size) -> PositionalBasis`: compute one SVD and retain the ordered left singular vectors through the largest legal candidate, so calibration can slice every candidate without another encoder/SVD pass.
- `numerical_rank(centered_matrix, *, dtype) -> int`
- `apply_positional_view(features, basis, *, rank) -> Tensor`: use the first `rank` basis columns after checking legality.
- `write_basis(path, basis) -> None` and `load_basis(path, *, expected_feature_identity) -> PositionalBasis`
- A basis is computed once per compatible checkpoint/branch/feature recipe/input-size contract and reused for all references and targets in that run. Its versioned artifact binds zero-input preprocessing, checkpoint and branch, input size/grid, feature identity, source snapshot, SVD dtype/settings, rank tolerance, singular values, numerical rank and available candidate ranks. The run's separate `RankSelection` binds resolved `s` and calibration provenance; a basis artifact never silently supplies a manual rank override.

- [ ] **Step 1: Write basis and artifact tests**
  - Assert per-position channel L2 normalization, centering, `U[:, :s]` orientation and orthonormal columns.
  - Assert the exact numerical-rank tolerance, strict comparison, rank upper bound and candidate rejection.
  - Assert zero input is ImageNet-normalized at the shared feature-module boundary and bypasses only value-changing ordinary RGB preprocessing.
  - Assert basis is computed once and reused across multiple reference/target feature batches under the same contract.
  - Assert basis artifact round-trip under the proposed `otuformer.exemplar.positional-basis.v1` contract, identity match, safe `allow_pickle=False` loading, and rejection of wrong checkpoint/branch/grid/feature recipe/rank metadata, unknown version, nonfinite values or nonorthonormal basis columns. The artifact must contain all legal candidate columns needed by the declared feature contract.
  - Stop at the Task 1 format gate if the operator has not separately accepted the positional-basis proposal; do not write a basis artifact before acceptance.
- [ ] **Step 2: Run tests and observe expected failures**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_positional.py -q`
  - Expected: FAIL because the module is absent.
- [ ] **Step 3: Implement basis, view and artifact IO**
  - Use shared feature reading; add no alternate encoder or raw-feature cache.
  - Implement the released zero-input normalization, feature normalization, centering, SVD and projection order; save only the small positional basis artifact, not a new debiased feature cache.
- [ ] **Step 4: Run focused tests**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_positional.py -q`
  - Expected: PASS.
- [ ] **Step 5: Reviewer audit and task commit**
  - Send reviewer the task files, focused result, numerical-rank self-check and basis compatibility checks. Fix accepted findings and rerun tests before a task-only explicit-path commit.

## Task 2: Task-Scoped Positional Rank Calibration

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/calibration.py`
- Test: `tests/downstream/segment/exemplar/test_calibration.py`
- Reuse: Task 1 candidate/basis interfaces and compatible shared segment evaluator metric computation.

**Interfaces:**
- Types in `calibration.py`: `ValidationSelection` holds ordered image/truth identities and eligibility; `CalibrationCondition` holds support type, reference mode and fusion mode; `CalibrationFold` holds prompt IDs, held-out image/truth IDs and condition identity. `inputs.py` constructs these from the proposed manifest/calibration inputs without reversing dependencies.
- `build_calibration_folds(*, scope, independent_validation: ValidationSelection | None, reference_manifest, conditions: tuple[CalibrationCondition, ...]) -> tuple[CalibrationFold, ...]`: each fold defines ordered prompt IDs, held-out confirmed-positive image/truth IDs, and the predeclared support/fusion conditions.
- `select_rank(candidates, *, scope, folds, reference_count, predict) -> RankSelection`: `predict(rank, fold)` is an injected callable returning original-coordinate prediction/truth/eligibility arrays for shared IoU computation. This task uses deterministic callbacks in tests and does not import the later matching/runtime modules.
- `RankSelection` records selected rank, candidate scores, task/dataset/concept scope, calibration mode (`validation`, `leave-one-reference-out`, or `single-reference-fallback`), excluded calibration image identities, and provenance.
- Candidate score is INSID3-compatible dataset-accumulated foreground IoU per task/dataset/concept scope, using shared eligible-pixel intersection/union computation; no per-image macro and no pooling whole-insect and part tasks.

- [ ] **Step 1: Write calibration selector tests**
  - Independent validation: accumulate eligible foreground intersection/union across every valid fold and declared condition, select highest-IoU candidate and break ties with smaller rank. Include unequal-area folds whose pooled IoU differs from the per-condition mean, pinning the pooled rule.
  - Assert one selection per checkpoint/feature recipe/input size/task/dataset/concept scope, not a combined whole-insect/part score.
  - Leave-one-reference-out: held-out image never appears in its own prompt; use only predeclared available support conditions and fixed, recorded box/point transforms from their declared annotations; omit a condition if its required annotation is absent; exclude every calibration prediction from reported evaluation.
  - Single reference: select `floor(D/4)`, else smallest valid candidate; mark `single-reference-fallback` and exploratory/uncalibrated.
  - Assert negatives/unknowns do not select rank and invalid candidate sets fail explicitly.
- [ ] **Step 2: Run tests and observe expected failures**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_calibration.py -q`
  - Expected: FAIL because selector is absent.
- [ ] **Step 3: Implement calibration selector**
  - Reuse the shared evaluator's eligible-pixel confusion/IoU computation; do not implement a second metric formula.
  - Persist selection mode, per-candidate score, task scope, reference/validation identities and exclusions in rank provenance.
- [ ] **Step 4: Run focused tests**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_calibration.py -q`
  - Expected: PASS.
- [ ] **Step 5: Reviewer audit and task commit**
  - Reviewer checks split leakage, metric accumulation, task scoping and fallback labels; fix accepted findings and rerun before task-only commit.

## Task 3: INSID3 Matching Core

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/matching.py`
- Test: `tests/downstream/segment/exemplar/test_matching.py`
- Reuse: Task 1 feature views; rank selection is orchestrated by Task 4 and is not a dependency of the pure matching core.

**Interfaces:**
- `rasterize_reference_support(image, support, *, support_type, geometry, grid_shape) -> ReferenceSupport`
- `match_target(references, target, *, feature_view, fusion_mode) -> ExemplarMaskResult`
- Result carries candidate support, accepted-cluster labels/scores, final mask, fallback/score basis, and `not_found` state.

- [ ] **Step 1: Write support mapping tests**
  - Pin mask nearest source-to-image, bilinear image-to-grid, nearest fallback and foreground-centroid fallback.
  - Pin continuous original-coordinate `box_xyxy` with half-open `[x0,x1) × [y0,y1)` semantics, original pixel-center inclusion, out-of-image clipping, zero-area invalidation and `invalid_reference` handling.
  - Pin point original-coordinate rescale, `floor(value + 0.5)` round-half-up behavior including exact half-grid ties, bounds clamp and out-of-image rejection.
  - Assert invalid box/point support status and that one invalid reference is removed from a multi-reference prompt only if another valid one remains; a single invalid reference fails.
- [ ] **Step 2: Write correspondence and clustering tests**
  - Assert prototype order, positive forward threshold, 90th-percentile fallback only if empty, nearest-reference backward matching and `ceil(S/2)` votes for odd/even `S`.
  - Assert target clustering uses raw channel-normalized tokens, cosine distance `1-cosine`, average linkage and distance threshold `1-tau`.
- [ ] **Step 3: Write aggregation and score-fusion tests**
  - Assert token-fraction area weights, seed selection, seed area weight one, raw intra-image similarity, debiased cross-image cluster mean and strict `combined > 0.2` including seed.
  - Assert no matched cluster returns candidate support; final empty mask alone determines `not_found`.
  - Assert official prototype averaging and non-official score-fusion calculations remain distinct and separately identified.
- [ ] **Step 4: Run tests and observe expected failures**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_matching.py -q`
  - Expected: FAIL because matching code is absent.
- [ ] **Step 5: Implement the pure matching core**
  - Keep official and extension paths explicit; keep filesystem/CLI/publication out of this module.
- [ ] **Step 6: Run focused tests**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_matching.py -q`
  - Expected: PASS.
- [ ] **Step 7: Reviewer audit and task commit**
  - Reviewer checks code alignment, adaptations and tests; fix accepted findings and rerun before task-only commit.

## Task 4: Request, Manifest, and Runtime

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/inputs.py`
- Create: `src/otuformer/downstream/segment/exemplar/runtime.py`
- Test: `tests/downstream/segment/exemplar/test_inputs.py`
- Test: `tests/downstream/segment/exemplar/test_runtime.py`

**Interfaces:**
- `resolve_exemplar_request(values, explicit_options) -> ExemplarRequest`
- `build_exemplar_binding(request, requested_keys, *, implementation_identity) -> Mapping`: pure builder emitting `operation="exemplar"`, ordered target `requested_keys`, all-role source `ids` (target/reference/calibration union), canonical `source_roles`, normalized non-execution options and implementation identity; no BatchJournal/filesystem I/O and no Task 5 dependency.
- `ExemplarRequest` contains exactly one shared feature source (`checkpoint` or `spatial_input`), optional compatible `basis_artifact`, frozen reference manifest, target selection, support/fusion conditions, rank-selection inputs and output settings.
- `ResumePort`: injected runtime boundary with `preflight(request, binding)`, `reuse_completed(key, ...)`, `record_completed(key, ...)`, `invalidate_evaluation()`, and `publish(complete)` methods; Task 4 tests use a fake port and assert the binding/ordered keys are forwarded. The concrete `BatchJournal` adapter and payload/product checks are Task 5 behavior.
- `run_exemplar(request, *, recovery: ResumePort | None = None) -> RunOutcome`

- [ ] **Step 1: Write request/manifest validation tests**
  - Before implementing or writing a manifest, stop for the Task 4 operator format gate: the operator must separately accept the proposed `otuformer.exemplar.references.v1` manifest/request contract. Until then, tests may validate the proposal but implementation must not publish the format.
  - Cover shared `regions` resolver defaults and accepted fixed aggregations; reject learned/weighted-sum/same-grid/multi-scale fusion and Part-DINO `--region-resolution`.
  - Assert checkpoint and spatial-input remain mutually exclusive.
  - Online debiasing builds a basis from checkpoint; spatial-input debiasing requires `basis_artifact` and rejects missing or incompatible artifacts before output activation. Raw spatial-input inference requires no basis.
  - Assert reference/target overlap rejection, stable ordered manifest identity, per-condition IDs, held-out species exclusion and one-shot iteration over each manifest reference.
  - Assert the exact proposed CLI/request names and reference JSON version; reject partial validation pairs, missing/incompatible/nonpositive truth, reference/calibration/target overlap, held-out species in calibration, and malformed condition sets. Assert validation -> LOO -> single-reference mode precedence, the complete calibration-condition set/omission rules, rank reuse only within the same set and scope, and no calibration inputs in raw-only inference.
  - Assert basis input/output path safety: unreadable/malformed artifact, same input/output path, protected destination, lexical escape, symlink component/target and incompatible feature identity fail before output activation; pin allowed `--basis-artifact`/`--save-basis` source/view combinations.
  - Assert multi-reference invalid-adapted-reference removal proceeds only with at least one valid item; otherwise fail. Single invalid adapted reference fails.
  - Assert `counts_reference` requires component export plus declared `counts_reference_semantics="candidate-components"`; reject missing/different semantics and reject component semantics without component export.
  - Assert omitted `--input-data` follows the all-source default and overlap checks reject references/calibration in the effective target set; explicit selection excludes them.
  - Assert paired `--truth-data`/`--coco-instances` trigger same-run evaluation only as a pair, omitted `--input-data` uses the all-source default, and `build_exemplar_binding` emits `operation="exemplar"`, ordered target `requested_keys`, the target/reference/calibration `ids` union, `source_roles`, normalized non-execution options and implementation identity; assert the injected `ResumePort.preflight(request, binding)` receives that exact binding without filesystem access. Concrete missing/malformed/foreign journal and source-digest checks belong to Task 5.
- [ ] **Step 2: Run parser tests and observe expected failures**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_inputs.py -q`
  - Expected: FAIL because request/manifest types are absent.
- [ ] **Step 3: Implement request/manifest resolution**
  - Reuse shared path safety, feature identity, device/runtime and geometry contracts. Do not make the shared feature resolver accept checkpoint plus spatial input simultaneously.
  - Treat `counts_reference_semantics` as an explicit user declaration; do not infer candidate-count meaning from arbitrary CSV headers. Validate eligible truth count values and persist the column/semantic assertion in provenance.
- [ ] **Step 4: Write runtime orchestration tests**
  - Assert targets require neither alpha nor COCO support, reference images are excluded, and every successful empty `not_found` output has full image support.
  - Assert basis selection/calibration metadata is bound into each run and excluded calibration images are not scored as reported targets. Assert `run_exemplar` builds the canonical binding once with `build_exemplar_binding` and forwards it unchanged to `ResumePort.preflight(request, binding)`; Task 4 does not touch the filesystem journal, reuse payloads or invalidate evaluation files.
- [ ] **Step 5: Implement runtime orchestration**
  - Resolve one source, load/build one compatible basis per run, supply the Task 3 matching core as Task 2's calibration prediction callback, freeze the rank once per task scope, process targets in stable order, map to original coordinates and return shared run outcomes. When supplied, runtime calls `build_exemplar_binding` once and forwards the binding through the injected `ResumePort` boundary for preflight, completed-row decisions, completion recording, evaluation invalidation and publication; it does not import or implement the Task 5 concrete adapter.
- [ ] **Step 6: Run focused tests**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_inputs.py tests/downstream/segment/exemplar/test_runtime.py -q`
  - Expected: PASS.
- [ ] **Step 7: Reviewer audit and task commit**
  - Reviewer checks shared contracts, leakage prevention, basis/cache semantics and count declaration; fix accepted findings and rerun before task-only commit.

## Task 5: Task-Owned Product, CLI, and Count Declaration

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/artifacts.py`
- Create: `src/otuformer/downstream/segment/exemplar/recovery.py`
- Modify: `src/otuformer/cli/downstream_segment.py`
- Test: `tests/downstream/segment/exemplar/test_artifacts.py`
- Test: `tests/downstream/segment/exemplar/test_cli.py`
- Test: `tests/downstream/segment/exemplar/test_recovery.py`

**Interfaces:**
- Exemplar-owned `write_exemplar_product` / `open_exemplar_product`, with explicit task type, product/schema version, full support/status, condition identities, reference/basis/rank provenance, score basis and compatibility policy.
- `preflight_resume(request, binding) -> None`, `prepare_resume(request, binding, observed_source_digests) -> ResumeState`, `reuse_completed(state, key, ...) -> bool`, `invalidate_attached_evaluation(state) -> None`, and `publish_exemplar(state, product_root, *, complete) -> None` in `exemplar/recovery.py`; consume `build_exemplar_binding` from Task 4 `inputs.py` (do not define a second binding producer). `preflight_resume` opens/validates the existing manifest and source records before activation; `prepare_resume` uses `BatchJournal.open`, `bind_source`, and task-owned evaluation invalidation; `reuse_completed` uses `BatchJournal.read_unit` plus a task-owned product re-read; `publish_exemplar` validates the product/evaluation inventory then calls `BatchJournal.commit_publication`. Reuse only these shared BatchJournal primitives; do not call old product-specific `segment.recovery.prepare`, `activate`, `reuse`, `finalize`, `publish` or hard-coded invalidation helpers. Only exemplar stages, unit metadata and product-specific managed-file inventories are task-owned.
- Resume binding excludes execution-only fields but includes canonical feature/source identity, reference-manifest/basis/calibration/rank/condition identities, ordered target keys, export/COCO settings and implementation identity. Resume units bind source digest, schema-validating prediction metadata and every managed payload digest; reuse requires a successful task-owned product re-read. Final publication requires all requested rows, managed files and attached online evaluation artifacts to validate.
- CLI leaf `otuformer downstream segment exemplar`; no use of shared `PredictionWriter` or `open_predictions` for this new task type.
- CLI accepts `--counts-reference` only alongside component export and an explicit `--counts-reference-semantics candidate-components` declaration.

- [ ] **Step 1: Write task-owned artifact tests**
  - Before implementing or writing the product, stop for the Task 5 operator format gate: the operator must separately accept the proposed `otuformer.segment.exemplar.v1` product, component/COCO export, nullable-score, compatibility, and recovery/resume journal contract, including the mixed path rule: unit payloads stay under `predictions/`, while the final publication receipt may inventory the root `manifest.json`, prediction files and `evaluation/` files.
  - Round-trip the proposed `otuformer.segment.exemplar.v1` masks and every required field/type from the accepted product contract, including count declarations and all provenance.
  - In `test_recovery.py`, assert the concrete `BatchJournal` binding uses `operation="exemplar"`, target keys in `requested_keys`, target/reference/calibration source union in `ids`, and `source_roles` metadata; exercise `commit_unit`/`validate` with managed payloads only under `predictions/` and assert a unit payload outside `predictions/` is rejected, while `commit_publication` accepts the root `manifest.json` plus `evaluation/` files in its final inventory.
  - Assert malformed/foreign journal state, changed target/reference/calibration source digests, request binding mismatch, `--resume`/`--overwrite` conflict, and one active writer failure occur before output activation. Assert verified completed-row reuse requires both authenticated unit metadata and successful product re-read.
  - Assert empty `not_found` has full support, null score/basis and no components; nonempty no-matched fallback has null score plus fallback basis; fallback components have null score/rank. Assert descending scored-component ranks, stable ties and separate condition/view provenance.
  - Assert `invalid_reference` is recorded only as input failure/exclusion provenance, never a successful target row. Assert null-score objects use `ExemplarComponent`, not weakened or fabricated numeric `MaskObject` scores.
  - Assert the task-owned reader rejects wrong task/schema versions and follows the declared compatibility policy.
  - Assert old `semantic`/`discovery`/`regions` readers remain unchanged and never accept exemplar products by alias.
- [ ] **Step 2: Implement task-owned artifact writer/reader**
  - Own the exemplar manifest, index, records and paths. Reuse only record primitives/helpers whose contracts match; do not call `PredictionWriter` or register a new type in its allowlist.
  - Preserve merged concept mask by default. Components derive from that mask only and do not change matching. Component score is maximum accepted contributing cluster score; fallback-only mask score is null.
  - Implement the task-owned product journal/recovery adapter in `exemplar/recovery.py` using `BatchJournal.open`, `bind_source`, `read_unit`, `commit_unit`, and `commit_publication`, consuming `build_exemplar_binding` from `inputs.py`; do not duplicate binding logic. Keep request binding, source verification, completed-row/product re-read, evaluation invalidation, finalization and publication orchestration task-owned because old segment recovery helpers assume semantic/regions product schemas. Define only exemplar stage names and payload metadata; do not fork shared journal serialization, digest, path-safety or publication-record serialization. Unit payload paths stay under `predictions/`; `commit_publication` may include the safe root `manifest.json`, prediction files and `evaluation/` files in the final receipt inventory. Include binding/stage metadata in the Task 5 format contract.
- [ ] **Step 3: Write and implement CLI registration tests**
  - Assert every exact option in the accepted CLI contract, including the full `regions`-ordered shared list, default values, panel ownership/order, source/view/mode constraints, paired calibration inputs, reference JSON schema, count declaration combinations, resume/overwrite/single-writer constraints and truth-evaluation pairing; assert compatible shared COCO/component exports and `--connectivity 4|8`, no manual INSID3 constants/rank option and no `--region-resolution`.
  - Assert the explicitly rejected inapplicable-option list and offline evaluation's allowed/rejected option sets: allowed truth/evaluation options including `--counts-reference`/`--counts-reference-semantics` under the declaration rule, rejection of inference-only/feature/basis/save/resume options, and paired truth/count validation. Assert `--connectivity` affects component partition/counts only and shared COCO exports are additive.
  - Assert output protection and invalid requests fail before output activation; the injected port is not required to touch the filesystem in Task 4. Concrete `--resume` creates/opens only the shared `.batch-resume` state and never treats a partial product as complete in Task 5.
- [ ] **Step 4: Register the command**
  - Add only the exemplar leaf in `downstream_segment.py`; preserve all current leaf defaults and behavior.
- [ ] **Step 5: Run focused tests**
  - Run: `python -m pytest tests/downstream/segment/exemplar/test_artifacts.py tests/downstream/segment/exemplar/test_cli.py tests/downstream/segment/exemplar/test_recovery.py tests/downstream/segment/test_segment_cli.py tests/downstream/segment/test_segment_artifacts.py -q`
  - Expected: PASS.
- [ ] **Step 6: Reviewer audit and task commit**
  - Reviewer checks task/schema isolation, BatchJournal primitive reuse without old-product helper misuse, output safety, publication ordering and count declaration; fix accepted findings and rerun before task-only commit.

## Task 6: Shared Metric Adapter, Bilingual Docs, and End-to-End Acceptance

**Files:**
- Create: `src/otuformer/downstream/segment/exemplar/evaluation.py`
- Modify: `src/otuformer/cli/downstream_segment.py` (only if evaluation leaf orchestration needs it)
- Modify: `docs/commands/downstream-segment.md`
- Modify: `docs/commands/downstream-segment.cn.md`
- Modify: `skills/otuformer-workflow/references/workflow.md`
- Modify: `tests/docs/test_workflow_skill.py`
- Modify if navigation/task summaries require it: `README.md` and `README.cn.md` together
- Test: `tests/downstream/segment/exemplar/test_evaluation.py`
- Test: `tests/downstream/segment/exemplar/test_end_to_end.py`

**Interfaces:**
- `evaluate_exemplar_product(product, truth, *, counts_reference, counts_reference_semantics, out_dir) -> ExemplarEvaluation`
- Online evaluation owns the fixed `evaluation/` inventory: required `summary.json`, `metrics.csv`, `per_image.csv`, `per_image_boundaries.csv`, `per_object_coverage.csv`, `evaluation_provenance.json`, `run_provenance.json`; optional `coco_id_map.json`, `coco_metrics.csv`, `confusion.pdf`, `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, and `per_class.csv` are included only when generated. `summary.json` is explicitly `incomplete` during invalidation and `complete` only after all applicable files and prediction-manifest binding validate. `evaluation_provenance.json` records the prediction-manifest digest and count declaration.
- The adapter reads using `open_exemplar_product`, converts concept-union/support/status to the shared evaluator's compatible per-image metric inputs, and calls shared IoU/boundary/support/report helpers directly. Do not pass exemplar task type to the shared product reader/evaluator allowlist.

- [ ] **Step 1: Write evaluator adapter tests**
  - Assert the accepted artifact and CLI contracts are the inputs to this task; do not expand their schemas during evaluation implementation.
  - Assert foreground IoU matches shared `pixel_confusion`/`summarize_confusion` accumulation and boundary values match shared helpers.
  - Assert actual shared report fields (`truth_images`, `prediction_images`, `confirmed_empty_images`) and per-row eligibility/status semantics; no invented status summary fields.
  - Assert truth concept union is the primary mask target; component-to-instance coverage is diagnostic only.
  - Assert count reference is compared only against declared candidate-component count and a comparable truth column; reject every other use.
  - Assert evaluator integration with the fixed `evaluation/` inventory, incomplete-before-recompute invalidation, prediction-manifest digest binding, final receipt digest validation, and failure-after-prediction leaves no complete publication and remains resumable. Concrete BatchJournal binding and path tests belong to Task 5 `test_recovery.py`.
- [ ] **Step 2: Implement evaluator adapter**
  - Reuse shared metric computations and report helpers where contracts match; keep exemplar condition/artifact identity in task-owned report provenance.
- [ ] **Step 3: Add paired English and Chinese command manuals**
  - Document options, official versus non-official route, fixed parameters, feature resolver limits, reference support transforms, rank calibration, basis artifact compatibility, output/status/count semantics, and command examples.
  - Add workflow-skill guidance for approval, RGB targets, frozen references/calibration, cache/basis compatibility, concept/component limitations, shared COCO exports and connectivity; retain manuals/runtime schema as parameter authority. Synchronize paired README navigation only if affected, and assert exemplar guidance in `tests/docs/test_workflow_skill.py`.
  - Update the bilingual manual with every shared and new option, panel/order contract, supported COCO export modes, connectivity semantics, and rejected inapplicable options.
- [ ] **Step 4: Write end-to-end tests**
  - Exercise a tiny deterministic checkpoint-backed run through manifest, basis/rank path, matching, task-owned write/read, shared metric adapter, full-support `not_found` and optional components.
  - Exercise a raw spatial-cache run and a debiased spatial-cache run with compatible basis artifact; assert missing/mismatched basis fails before output activation.
  - Exercise online paired truth evaluation in the lifecycle order prediction finalize -> evaluation -> final publication receipt, including evaluation failure leaving a partial resumable run. Exercise a verified completed-row resume path, changed source/request rejection, malformed/foreign journal rejection and evaluation invalidation; assert offline `--predictions` evaluation rejects inference-only and `--resume` options, and count semantics are recorded.
  - Assert official route and score-fusion extension remain separately identified in product and report metadata.
- [ ] **Step 5: Run focused acceptance and docs checks**
  - Run: `python -m pytest tests/downstream/segment/exemplar tests/downstream/segment/test_segment_features.py tests/downstream/segment/test_segment_evaluation.py tests/downstream/segment/test_segment_prediction.py tests/downstream/segment/test_segment_cli.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py -q`
  - Expected: PASS.
- [ ] **Step 6: Reviewer audit and task commit**
  - Reviewer checks end-to-end behavior, metric reuse, bilingual documentation, and design coverage; fix accepted findings and rerun before task-only commit.

## Final Acceptance and Operator Gate

- After all six task commits pass their reviewer gates, run `python -m pytest tests/downstream/segment tests/docs/test_docs.py tests/docs/test_workflow_skill.py -q` and `git diff --check`; report exact results and unrun accelerator/data-quality checks.
- Request one final reviewer audit of the integrated implementation. If it finds corrections after the six tasks are complete, report them and obtain operator approval before any additional commit, even if a correction relates to an earlier task. Reviewer acceptance alone cannot authorize a post-task commit.
- Do not create any extra integration/final/correction commit, push, tag, release, or change package version without operator approval. Present task commits and evidence to the operator; wait for approval before any additional commit or external action.
- The design and this plan are approved documents (2026-12-19), but this approval does not itself authorize implementation or the proposed persisted formats; implementation begins only after the operator explicitly accepts implementation under the Task 1/4/5 gates.
