# Downstream Classification, Retrieval, and Rejection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task after the operator approves the plan and chooses an execution method. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver an explicit, reproducible frozen-feature image-identification workflow for closed-set linear classification, cosine retrieval, equal-vote kNN, optional open-set rejection, and offline evaluation.

**2026-11-26 follow-up:** Tasks 11–16 record the operator-approved follow-up direction after testing and discussion. They supersede earlier instructions on downstream staging, checkpoint selection, optimizer/augmentation, resumability, and evaluation/reporting artifacts. Tasks 1–10 and their status table are historical; do not replay them or infer approval for the new tasks. This plan update does not authorize product implementation.

**Architecture:** Add one nested `otuformer downstream classify` group, with six executable leaf operations and help-only parents. Keep all classification workflow modules under `otuformer.downstream.classify`; reserve sibling packages for future downstream capabilities and only move proven multi-capability helpers to the namespace root. Reuse existing image/checkpoint/CSV primitives and preserve leaf schema identities. The 2026-11-26 follow-up replaces only the downstream head trainer with AdamW; do not alter finetune's optimizer/loss/resume behavior.

**Tech Stack:** Python, Typer, PyTorch, NumPy, pandas, Pillow, scikit-learn and existing project utilities. No new dependency.

**Spec:** [`docs/superpowers/specs/2026-11-24-downstream-classification-design.md`](../specs/2026-11-24-downstream-classification-design.md)

**Local benchmark record:** `runs/downstream/lucaninae-v2-benchmark.md` (Git-ignored, optional local research context; not expected in a fresh clone or required for software acceptance).

## Global Constraints

- Preserve existing root commands and their behavior. Within `downstream classify`, make only the CLI, artifact and semantic changes explicitly listed in the revised design; keep old inference heads readable and preserve existing option and command keys.
- Keep `SCHEMA_VERSION = 1`; schema keys use full space-separated leaf paths, while executable argv has one token per CLI component.
- Keep `downstream` and `downstream classify` out of executable schema and constraint entries. Register the six runnable leaves with their exact `_CONSTRAINTS` path roles and `_OUTPUT_DIR_COMMANDS` behavior.
- Freeze the OTU-Former backbone; consume final normalized CLS, not the SSL projector or finetune metric projector. Rejection never replaces the linear classifier's candidate label.
- Ordinary CE is default with `--long-tail none`; opt-in `--long-tail cb-drw` uses original training counts and existing effective-number weights/cap/normalization, with a 20% start and 10% ramp default plus explicit fraction overrides. Iterative head fitting uses AdamW; L-BFGS remains a fixed-feature reference experiment, not a public optimizer choice. Image-mode training accepts `--augmentation none|conservative|global-barcode` (default `none`); enabled profiles resample and re-encode train views per epoch while validation remains deterministic. Task 12 adds scoped AdamW resume for the downstream head only. No focal loss, scheduler search, or backbone unfreeze.
- CLI flags use named `--kebab-case` long options and established shared spellings. The approved six-leaf v1 option names, defaults and conflicts are in design §3.1. The operator-approved numeric defaults are `--max-epochs 50`, `--learning-rate 0.001`, and `--weight-decay 0.0001`, recorded in design §3.1; Task 3 uses those values unchanged and changing them needs a new approval.
- CSV joins use exact unique IDs; `sample` is metadata, not an ID, label, or implicit group. Apply design §4.1's role matrix by ID regardless of grouping and by group when `--group-column` is supplied. Without explicit groups, report specimen disjointness as unverified. Do not infer groups, flatten joins, drop paths or open images in embedding-only mode.
- Perform non-mutating preflight before output setup; then write live diagnostics to `--out-dir` and retain partial output on post-preflight failure (Task 11). Use the existing run-provenance envelope with requested parameters separated from effective values. Keep consumed source IDs/hashes and ordered class/score mappings.
- Top-k retrieval is bounded, default 10; kNN requested k is positive and is capped to the gallery size, recording requested/effective values. Apply deterministic tie rules from the design.
- Calibration supports manual prediction thresholds for max softmax, gallery cosine, or both with AND semantics; supplying both manual thresholds requires both conditions to pass. Calibrated `both` jointly searches the two score thresholds on the same calibration data (never combine independently calibrated thresholds). Supports known-only caps on sample-weighted known false rejection and known+unknown caps on sample-weighted unknown false acceptance. `val.unknown.csv` is calibration-only; `test.unknown.csv` is independent evaluation-only. Never tune from either final test partition. Report per-species and species-equal unknown error in addition to sample-weighted values.
- Original CLI option contract (Tasks 1–10; follow-up options and conflicts are specified in the revised design §§3.1–3.2 and 5.1): `train --checkpoint|--embeddings... --feature-id --train-data --val-data --input-images-dir --max-epochs --learning-rate --weight-decay --long-tail`; `predict --head --checkpoint|--embeddings... --feature-id --input-data --reject-max-softmax-threshold --reject-gallery-cosine-threshold --calibration --gallery-data`; `retrieve --gallery-data --query-data --top-k|--full-ranking`; `knn --gallery-data --query-data --k`; `calibrate --head --checkpoint|--embeddings... --feature-id --known-data --unknown-data --score-method --max-known-frr|--max-unknown-far --gallery-data`; `evaluate --predictions PATH` plus task-specific truth selectors. `--embeddings` always means feature tables; `--predictions` means saved prediction/evidence. In the closed-set train/validation protocol, `--train-data` is also the reference gallery, so `train` has no separate `--gallery-data`. All six leaves take `--out-dir`, `--overwrite`, and optional `--group-column NAME` (unset by default; a CSV column name, not a path). Feature-consuming leaves also share `--input-images-dir` (checkpoint mode only), `--batch-size 32`, `--num-workers 4` (image mode only), `--device auto`, and `--seed 42`. See design §3.1 for exact requiredness, default values, modes and conflicts.
- Do not edit the pinned split or source images. A research checkpoint and the local label/near-duplicate review do not gate software acceptance; do not claim independent-species transfer without exposure and specimen evidence.
- Keep implementation/design/plan developer documentation in English; command and README user-facing language follows repository conventions.
- Do not stage, commit, push, change version, tag, or release without separate explicit authorization.

## Review Focus

1. **Schema lookup key versus runnable argv** — a leaf key `downstream classify predict` must render as three argv tokens. Pin with a proposal-card assertion that shell-parsed output contains those three tokens and executes the help smoke path.
2. **Embedding-only selections must not depend on image loading** — pin a feature CSV selection with IDs only and no image root; the same selection fails clearly if a required feature ID is absent.
3. **Tied/extreme rejection scores must not split samples or use unsafe floats** — pin equal scores, the observed numeric minimum, reject-all, exact objective ties, and finite JSON serialization. Unconditional accept-all is not a calibration candidate.
4. **Gallery changes and head changes have different invalidation rules** — pin that cosine calibration permits a compatible new candidate head but rejects changed gallery/feature/scoring identity; softmax calibration rejects a new head.
5. **Long-tail weights must be shown to affect the selected head** — pin a best epoch before the DRW ramp and one after it; record pre-step lambda and post-step count; preserve finetune loss/resume behavior.

---

## Files and ownership map

The exact public flag names, defaults and conflicts are fixed by approved design §3.1. Module names and private helper interfaces remain implementation details; keep files narrow and match existing naming/import patterns when executing.

| File | Responsibility |
| --- | --- |
| `src/otuformer/cli/downstream.py`, `src/otuformer/cli/downstream_classify.py` | Help-only nested group and six leaf callbacks; parse/orchestrate only. |
| `src/otuformer/downstream/classify/data.py` | Validate role selections, IDs, exact CSV feature joins, split/group leakage, image/checkpoint input resolution. |
| `src/otuformer/downstream/classify/features.py` | Frozen checkpoint final-CLS extraction and ordered feature-table batch loading; a small internal train/validation feature reuse path. |
| `src/otuformer/downstream/classify/head.py` | Linear head fit/predict, checkpoint format and compatibility checks. |
| `src/otuformer/downstream/classify/neighbors.py` | Deterministic cosine top-k, full retrieval, equal-vote kNN. |
| `src/otuformer/downstream/classify/rejection.py` | Stable scores, manual/persisted thresholds, known-only and known+unknown calibration policies. |
| `src/otuformer/downstream/classify/evaluation.py` | Offline per-task metric aggregation, per-class/per-species outputs and unavailable reasons. |
| `src/otuformer/downstream/classify/records.py` | Versioned task payloads, provenance-envelope construction and artifact compatibility. |
| `src/otuformer/downstream/classify/commands.py` | Train/predict/calibrate/retrieve/kNN/evaluate orchestration and artifact production. |
| `src/otuformer/downstream/classify/context.py` | Role/feature adapters, consumed identities and persisted role evidence. |
| `src/otuformer/downstream/classify/snapshots.py` | Training snapshot contract, resume validation and atomic snapshot publication. |
| `src/otuformer/downstream/classify/operations.py` | Non-mutating semantic preflight and dispatch across the live-output boundary. |
| `src/otuformer/downstream/classify/artifacts.py` | Atomic CSV/JSON writing and artifact hash records. |
| `src/otuformer/training/finetune_support.py`, `finetune_loop.py` | Extract shared CB-DRW primitives while preserving current callers/defaults/resume. |
| `src/otuformer/cli/main.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py` (schema, launcher and card helpers) | Register groups/leaves; runtime executable schema, argv paths, path roles, constraints and output contract. |
| `src/otuformer/data/reader.py`, `data/provenance.py` | Reuse parser/digest primitives only through downstream's role adapter; preserve extract-specific record output and command identity. |
| `tests/test_downstream_*.py`, `tests/test_training_loss.py` | Focused task behavior, regression and API tests; retain test filenames while updating internal imports to `otuformer.downstream.classify`. |
| `src/otuformer/cli/downstream_support.py` | Import classify orchestration through the new package path; CLI/schema leaf keys remain unchanged. |
| `tests/test_docs.py`, `tests/test_cli_schema.py`, `tests/test_workflow_skill.py` | Additive closed command/manual/schema/card coverage; retain all legacy compatibility assertions. |
| `tests/fixtures/downstream/` | Tiny deterministic images, CSV selections/features, known split, mini gallery, and tiny model checkpoint. No local Lucaninae images. |
| `docs/superpowers/specs/2026-09-29-otuformer-documentation-conventions-design.md`, `docs/superpowers/specs/2026-03-29-otuformer-design.md` | Explicit command-to-manual mapping and nested log-name convention; preserve their broader contracts. |
| `README.md`, `README.cn.md`, `docs/commands/downstream-classify.md`, `.cn.md`, `skills/otuformer-workflow/references/workflow.md`, `skills/otuformer-workflow/SKILL.md` | Navigation, detailed metric semantics, reproducible invocations, nested leaf guidance. |

No edits to `runs/downstream/lucaninae-v2-benchmark.md`, its pinned manifest, or Lucaninae image files are part of software implementation. The ignored benchmark note remains a local experiment record.

## Task 1: Make existing feature and selection contracts consumable

**Files:** Create `src/otuformer/downstream/classify/{__init__,data,features}.py` and `tests/test_downstream_data.py`, `tests/test_downstream_features.py`; use `tests/fixtures/downstream/`; modify reader/provenance only if a small, directly exercised shared primitive is missing.

**Interfaces:** `load_feature_table(path) -> FeatureTable` (ordered IDs, contiguous `dim_0...dim_N`, optional metadata); `validate_selection(rows, *, role, feature_table=None, image_root=None, group_column=None) -> Selection`; `extract_final_cls(checkpoint, selection, *, branch, batch_size, device) -> FeatureTable`. Name concrete dataclasses/fields in code and tests, then use those names consistently in later tasks.

- [ ] **Step 1: Add red tests for embedding CSV and exact joins.** Cover `id,dim_*`, `id,sample,dim_*`; feature order/shape; duplicate IDs and dimensions; missing selected IDs; NaN/Inf; `sample == label` not being used as either ID or feature; different IDs for basename and `species/img.png`; no image root/files in CSV-only mode; and a clear duplicate-basename error for extractor tables that cannot distinguish images from two directories. Parameterize the shared role-overlap checks over design §4.1: shared ID with grouping unset, different IDs with the same explicit group, missing group value, and a valid disjoint pair. Verify that neither a populated `sample` column nor the image reader’s first-directory `sample` fallback supplies an ID or silently enables grouping. Pin missing grouping as unverified, intentional train/gallery and known-validation/calibration reuse, and matching prediction/truth IDs as a join, not a leak. Test persisted prior-role checks in Tasks 5–6.
- [ ] **Step 2: Run only the new data tests.** Run `pytest tests/test_downstream_data.py -q`; verify the new module/contract is absent or failing for the asserted missing cases.
- [ ] **Step 3: Implement selection and feature-table validation.** Reuse strict CSV parsing primitives; never invoke the image resolver for CSV-only mode. Return consumed source path/hash, effective row count and exact ID policy.
- [ ] **Step 4: Add checkpoint-path red tests.** On a tiny supported ViT checkpoint, verify SSL teacher default/explicit student, finetune backbone without metric projector, deterministic eval preprocessing, final normalized CLS, frozen parameters and rejection of unsupported architectures/branches. For parity, extract with `--token-mode cls`, no projector and no `feature_layer` override; join by the fixture's exact exported IDs.
- [ ] **Step 5: Implement frozen final-CLS extraction.** Reuse checkpoint resolution and evaluation transforms; resolve CLS from final normalized backbone features. Preserve ordered sample identity, checkpoint content/branch and preprocessing identity. Fail before outputs if feature contract or ID matching is incompatible.
- [ ] **Step 6: Run focused data/feature and legacy tests.** Run both new tests plus the exact existing final-CLS extraction contract test and the nearest checkpoint-loader tests. Confirm existing extraction defaults and finetune projector outputs are unchanged.
- [ ] **Step 7: Review the task diff and commit the verified task.** Run `git diff --check`, confirm only Task 1 files are staged, then create one English Conventional Commit such as `feat: add downstream feature inputs`. Do not commit if focused tests fail.

## Task 2: Add downstream provenance and the additive nested CLI contract

**Files:** Modify `src/otuformer/cli/{main.py,constraints.py}`, `src/otuformer/cli_schema.py`; create `src/otuformer/cli/{downstream.py,downstream_classify.py}`, `src/otuformer/downstream/classify/records.py`; add `tests/test_downstream_cli.py`; extend `tests/test_cli_schema.py`.

**Interfaces:** Six leaf identities are the full strings `downstream classify train`, `... predict`, `... retrieve`, `... knn`, `... calibrate`, `... evaluate`. Parent groups are help-only. A leaf's constraints and path roles are keyed by that exact string. `build_argv` splits the leaf path to CLI tokens while schema/card lookup keeps the full key.

- [ ] **Step 1: Add red CLI/schema tests.** Assert help-only parents work, each of six leaves resolves, every leaf has named options and required `--out-dir`, root/leaf help is accurate, and legacy paths remain byte-for-byte equivalent at the command-name/option contract level. Assert full-path schema keys exclude both groups; `--command` accepts old commands and quoted full leaf paths but rejects groups with a useful hint.
- [ ] **Step 2: Add red proposal/path tests.** Assert proposal validation reports required `--out-dir`, input image/CSV/checkpoint and output roles per leaf; unregistered constraints still fail; generated card argv is `otuformer downstream classify <leaf>` as separate shell-parsed tokens; path protection is resolved before mutation.
- [ ] **Step 3: Implement help-only nested Typer groups and six thin callbacks.** Callbacks delegate to downstream operations, do not import other command orchestration, and create no artifacts before validation.
- [ ] **Step 4: Register six exact leaf constraints and output roles.** Add leaves only; preserve rejecting behavior for unknown paths and groups.
- [ ] **Step 5: Add leaf-aware schema, argv and card lookup.** Keep schema version and legacy root entries. Schema keys may contain spaces; argv is a sequence of tokens. Verify CLI surface using root help command names while exporting leaf schemas independently.
- [ ] **Step 6: Run targeted CLI/schema tests.** Replace `COMMANDS=10` with the count of executable paths obtained by recursively walking the runtime Click/Typer `root.commands` tree (not the schema exporter or a hard-coded count). In `test_schema_matches_every_runtime_callback`, compare schema keys with that path set and explicitly assert that `downstream` and `downstream classify` are absent. Run the new CLI tests and the affected schema, proposal/card, and legacy launcher checks.
- [ ] **Step 7: Review the task diff and commit the verified task.** Stage only Task 2 files; create one English Conventional Commit such as `feat: register downstream classify commands`. Do not stage a file assigned to another task.

## Task 3: Train, save and reload the frozen linear head with shared CB-DRW

**Files:** Create `src/otuformer/downstream/classify/head.py`; refactor `src/otuformer/training/finetune_support.py` and `finetune_loop.py`; add `tests/test_downstream_head.py`; extend `tests/test_training_loss.py`.

**Interfaces:** `fit_linear_head(train_features, train_labels, val_features, val_labels, settings, *, long_tail='none') -> HeadFitResult`; `save_head(path, result, *, feature_identity, label_schema) -> artifact`; `load_head(path, *, feature_identity) -> Head`. Reuse extracted pure CB-DRW functions without changing the existing finetune defaults or payload. Use the operator-approved defaults (`--max-epochs 50`, `--learning-rate 0.001`, `--weight-decay 0.0001`) recorded in design §3.1; do not introduce separate fit defaults.

- [ ] **Step 1: Add red head tests.** Cover affine shape, fixed class order, validation-selected epoch/balanced-accuracy tie selects earlier epoch, requested/effective settings, head round-trip, incompatible feature identity/order failure, and that no backbone parameter changes.
- [ ] **Step 2: Add/strengthen red shared CB-DRW regression tests.** Assert effective-number weights, cap, ramp, global denominator, pre-step lambda, and post-step update counts at lambda 0, ramp start, interior, and 1; retain current finetune loss/resume expectations.
- [ ] **Step 3: Extract the private CB-DRW arithmetic into a narrowly named training helper.** Keep constants and numeric semantics. Update finetune imports only; add no new flags or checkpoint fields to finetune.
- [ ] **Step 4: Implement the CE-default frozen linear fit.** Validate class support; select by validation balanced accuracy, earlier epoch on exact tie. Save per-epoch validation metrics/support. For CB-DRW, count train rows only, apply existing schedule to unreduced CE, and record selected post-update step plus lambda used at the last successful pre-step.
- [ ] **Step 5: Implement independent head save/load.** Store format version, linear weights/bias, ordered labels, feature identity, selection/split fingerprints and fit parameters. Reject stale or incompatible input before prediction.
- [ ] **Step 6: Run task and regression tests.** Run new head/loss tests, all `tests/test_training_loss.py`, the focused finetune resume/CB-DRW cases, and CLI constraint tests for `--long-tail cb-drw` as applicable.
- [ ] **Step 7: Review the task diff and commit the verified task.** Stage only Task 3 files, verify the finetune compatibility diff, and create one English Conventional Commit such as `feat: train frozen downstream linear heads`.

## Task 4: Implement deterministic gallery retrieval and equal-vote kNN

**Files:** Create `src/otuformer/downstream/classify/neighbors.py`, `tests/test_downstream_neighbors.py`, and `tests/test_downstream_retrieval_evaluation.py`.

**Interfaces:** `rank_gallery(gallery, query, *, requested_k=10, full=False) -> Ranking`; `predict_knn(gallery, query, *, requested_k) -> KNNResult`. Ranking records requested/effective depth and gallery identity; kNN records requested/effective k, candidate list, votes and supporting neighbors.

- [ ] **Step 1: Add red ranking tests.** Cover normalized cosine, exact hand-computed neighbors, deterministic ID tie-breaking, positive k, and gallery-size cap/effective-k recording. Reject gallery/query overlap by ID (and by group when explicitly configured), regardless of labels. Separately verify that retrieval can rank a disjoint query whose label is absent from the gallery class set.
- [ ] **Step 2: Add red kNN tests.** Cover equal votes; tie resolved by closest voting neighbor then stable class order; never pad zero-vote classes; true known class absent from gallery fails a claimed closed-set protocol; variable candidate depth and coverage.
- [ ] **Step 3: Implement the shared exact cosine ranking primitive.** Use one stable ordering for retrieval, kNN and cosine rejection; reject non-finite/zero-norm vectors.
- [ ] **Step 4: Implement equal-vote kNN from the common ranking.** Store enough neighbor and vote evidence for offline evaluation.
- [ ] **Step 5: Run focused neighbor tests.** Run both new test files and confirm existing embedding `Recall@k` tests/outputs are unchanged.
- [ ] **Step 6: Review the task diff and commit the verified task.** Stage only Task 4 files; create one English Conventional Commit such as `feat: add cosine retrieval and knn`.

## Task 5: Implement optional manual and calibrated open-set rejection

**Files:** Create `src/otuformer/downstream/classify/rejection.py`, `tests/test_downstream_rejection.py`; extend `src/otuformer/downstream/classify/records.py` and the relevant predict/calibrate callbacks.

**Interfaces:** `known_score(logits) -> float64[]`; `gallery_score(ranking) -> float64[]`; `calibrate_threshold(known_scores, *, unknown_scores=None, target_rate, mode, species_labels=None) -> Calibration`; `apply_threshold(scores, calibration_or_manual, *, method) -> RejectionResult`. Calibration provenance separates score-source identity, candidate-head identity (when applicable), and gallery/feature/scoring identity.

- [ ] **Step 1: Add red stable-score tests.** Verify float64 max-softmax normalization from finite logits, preserved precision, top-score saturation/distinct-score counts, cosine range and rejection of invalid scores.
- [ ] **Step 2: Add red calibration cases in a hand-computed table.** Cover both protocols with one score and AND: inclusive boundaries, all scores equal, one sample in a population, exact objective ties (including distinct pairs with the same acceptance set), observed minima, reject-all, and insufficient resolution. Pin that known-only with a cap below 1 uses the observed boundary when all scores tie, a cap of 1 permits reject-all and ranks it highest, and known+unknown with one known and one unknown at the same scores and a FAR cap of 0 serializes reject-all. Verify a joint search can differ from composing independent thresholds. Cover §4.1 calibration role overlaps by ID and explicit group and intentional known-validation reuse.
- [ ] **Step 3: Add red artifact compatibility tests.** Softmax calibration rejects a new head. Cosine-only calibration may be reused with a different compatible candidate head but rejects another gallery, feature identity or scoring algorithm. AND artifacts require both score-source identities. Verify that each named manual threshold requires a finite in-range value.
- [ ] **Step 4: Implement deterministic threshold search and serialization.** Use design §5.3's decision table: form observed numeric thresholds (Cartesian pairs for AND) and add one global reject-all; never add unconditional accept-all. For known-only, filter by FRR cap and maximize boundary rank. For known+unknown, filter by FAR cap, then minimize known rejection count, unknown acceptance count, and finally prefer higher boundary rank. Rank numeric values ascending, pairs lexicographically in `(max-softmax, gallery-cosine)` order, and reject-all last/highest. Serialize one threshold, a threshold pair, or a reject-all policy; record counts/denominators, cap and diagnostics.
- [ ] **Step 5: Wire `predict` optional rejection and `calibrate`.** Default prediction stays closed-set. One manual rejection threshold activates its named score; both manual thresholds activate AND; manual thresholds conflict with `--calibration`. `--score-method both` creates a jointly calibrated threshold pair. Keep the linear head's candidate class; on rejection set no final known class but retain candidate, active scores, thresholds, method and decision. Calibration consumes declared validation selections and enforces the available role checks in design §4.1; never tune on final test data or infer split roles from filenames.
- [ ] **Step 6: Run rejection and CLI tests.** Run new rejection tests for max-softmax, gallery-cosine and joint AND (manual and calibrated), the new predict/calibrate CLI tests, and existing output-safety/schema tests.
- [ ] **Step 7: Review the task diff and commit the verified task.** Stage only Task 5 files; create one English Conventional Commit such as `feat: add calibrated open-set rejection`.

## Task 6: Add typed prediction artifacts and offline task metrics

**Files:** Create `src/otuformer/downstream/classify/evaluation.py`, `tests/test_downstream_evaluation.py`; finish `src/otuformer/downstream/classify/records.py` and predict/retrieve/knn/evaluate operation wiring.

**Interfaces:** `evaluate_artifact(prediction_artifact, truth, *, gallery=None, protocol=None) -> Evaluation`; separate payload types for closed labels, rejected labels, rankings and kNN. Evaluator reads saved rows and never loads a model.

- [ ] **Step 1: Add red closed-set tests.** Verify Top-1/Top-5, balanced accuracy, macro-F1, per-class precision/recall/F1/support, true-row confusion matrix, candidate coverage and absent-test-class unavailable reporting.
- [ ] **Step 2: Add red retrieval tests.** Use gallery/query fixture with hand-computed Hit@k, Recall@k denominator from all eligible gallery references, `AP@k / min(k, R)`, truncated-ranking rejection of full mAP, no-relevant-reference counts, query-weighted and species-equal means, and per-query-species `mean_AP@k` with counts.
- [ ] **Step 3: Add red rejection tests.** Verify unknown false acceptance, known false rejection, correct known acceptance, pooled sample AUROC per active score (no joint AUROC for AND), per-unknown-species FAR and species-equal FAR with unavailable reasons. Test held-out checks against saved train, head-selection validation, gallery and calibration role IDs/groups, including unknown species disjointness, diagnostic reuse and missing evidence.
- [ ] **Step 4: Implement offline evaluators and artifact joins.** Require exact unique sample IDs; reject missing/extra predictions, duplicate truth, invalid ranking references, and incompatible class/gallery spaces. Never convert unavailable to zero.
- [ ] **Step 5: Wire operation payloads and persisted evidence.** Reuse `run_provenance.json` envelope and populate relevant split, held-out, task-head, calibration and threshold fields. Keep requested options, effective settings and inapplicable values distinct. Fingerprint each consumed selector and feature table; do not claim image-content checks in CSV-only mode.
- [ ] **Step 6: Run focused offline-evaluation and CLI round trips.** Verify `train → predict → evaluate`, `retrieve → evaluate`, `knn → evaluate`, manual rejection, and each calibration mode followed by predict/evaluate on synthetic fixtures. Do not treat accuracy as software acceptance. Confirm the pinned Lucaninae split and local benchmark record remain untouched.
- [ ] **Step 7: Review the task diff and commit the verified task.** Stage only Task 6 files; create one English Conventional Commit such as `feat: evaluate downstream predictions offline`.

## Task 7: Reconcile documentation, schema, cards and tests

**Files:** Modify `README.md`, `README.cn.md`, `docs/commands/{downstream-classify.md,downstream-classify.cn.md}`, `docs/superpowers/specs/2026-09-29-otuformer-documentation-conventions-design.md`, `docs/superpowers/specs/2026-03-29-otuformer-design.md`, `skills/otuformer-workflow/{SKILL.md,references/workflow.md}` and `tests/{test_docs.py,test_cli_schema.py,test_workflow_skill.py}`.

- [ ] **Step 1: Add red documentation contract tests.** Model root navigation as one `downstream classify` manual mapping to six runnable leaf paths; assert every option appears under the right operation, group headings are not executable cards, and card argv is copyable. Keep `COMMAND_MODULES` and its single-callback helpers for legacy manuals; do not pass the help-only downstream app to them. Map the one `downstream-classify` stem to the `downstream classify` task for README/manual closure and to the six executable paths for parameter coverage. Resolve each leaf from the runtime Click/Typer tree, then compare its option set and help against the corresponding subsection in each language, not a flat union that could hide an option under the wrong leaf. Keep the fixed command-doc skeleton and English/Chinese structure parity (`test_command_doc_pairs_are_well_formed`); do not create six manuals.
- [ ] **Step 2: Add a concise command reference and full manual.** Document each operation, all actual flags, input CSV schemas/joins, output artifacts, validation failures, overwrite/output safety, examples and recovery from stale head/gallery/feature identities. Chinese user-facing copy follows paired-doc conventions.
- [ ] **Step 3: Document metric formulas and interpretations.** Include a worked Hit@k vs. Recall@k example; relevant-gallery denominator and AP@k truncation; complete mAP conditions; per-query species AP/support; kNN candidate-list coverage; class imbalance bands; sample-weighted vs species-equal FAR; known-only vs unknown calibration, manual thresholds, boundary policies and AUROC caveats.
- [ ] **Step 4: Update README, workflow guidance and derived schema/cards.** Use exact leaf paths and operation-specific guidance. Keep only root navigation in the README command table. In `tests/test_workflow_skill.py`, compare workflow headings with runtime root navigation names, mapping the `downstream` root to the single `downstream classify` heading; check all six full leaf paths within that section. Keep the installed schema payload/card checks on executable schema keys (legacy commands plus the six leaves); neither help-only group belongs in that set.
- [ ] **Step 5: Update command-to-manual and nested-log conventions.** Document one manual per task as a one-to-many mapping, full leaf schema keys, split argv tokens, flattened nested log rule, and additive schema v1 leaf entries without changing existing mappings.
- [ ] **Step 6: Run documentation, schema and workflow targeted tests.** Run `tests/test_docs.py`, the affected `tests/test_cli_schema.py` tests (including runtime-derived command count and legacy schema checks), and `tests/test_workflow_skill.py`.
- [ ] **Step 7: Review the task diff and commit the verified documentation task.** Stage only Task 7 docs, cards and tests; create one English Conventional Commit such as `docs: document downstream classification workflows`.

## Task 8: Final focused acceptance, research boundary and audit

**Files:** Modify only fixes uncovered in preceding tasks. Tests: all downstream tests, affected finetune loss tests and relevant CLI/docs tests.

- [ ] **Step 1: Run complete downstream test modules.** Run `pytest tests/test_downstream_*.py -q` and verify all focused cases pass.
- [ ] **Step 2: Run affected compatibility tests.** Run `tests/test_training_loss.py`, focused finetune resume/CB-DRW tests, `tests/test_checkpoint_utils.py`, `tests/test_extractor.py`, CLI constraints/schema/card, docs, and workflow skill suites. Do not run unrelated full-suite work during implementation unless a regression signal or integration gate requires widening.
- [ ] **Step 3: Smoke-test every executable leaf.** On the tiny fixture invoke `train`, `predict`, `retrieve`, `knn`, `calibrate`, and `evaluate` under `otuformer downstream classify`. Invoke `evaluate --predictions PATH` separately in a fresh process with saved evidence and truth only: verify success without access to images, feature tables or checkpoints, and a nonzero exit with no output mutation for mismatched truth IDs. Separately exercise `train → predict → evaluate`, `retrieve → evaluate`, `knn → evaluate`, and `calibrate → predict → evaluate` for both calibration protocols, with single-score and joint AND artifacts. Also exercise `predict → evaluate` for manual softmax, cosine and AND. Record exact commands, outputs, feature modes, and environment limits. Do not use local Lucaninae images for acceptance.
- [ ] **Step 4: Independently inspect artifacts and compatibility.** Recompute tiny fixture scores/metrics from saved rows, verify requested/effective fields, ordered labels, identities and threshold boundaries, confirm existing finetune outputs remain unchanged, and inspect `git diff --check` plus explicit changed paths.
- [ ] **Step 5: Report software acceptance separately from research results.** Mention the local benchmark record only as optional research context if available. The 1,206 dHash candidate inventory, source-label review, taxonomy mapping and checkpoint training-exposure audit remain dataset research work; do not regenerate split or publish open-set quality from it without their separately recorded clearance.

## Task 9: Add downstream epoch diagnostics (follow-up)

**Prerequisites:** Separate execution approval. First resolve and verify the audited training-metric contract gaps in §5.1, including band-level class recall and the distinction between nonzero λ and actual nonuniform weighting. Do not use new plots as evidence that Task 8 passed.

**Files:** Modify `src/otuformer/downstream/classify/head.py` and `src/otuformer/downstream/classify/commands.py`; add a small task-specific reporting module only if needed. Extend `tests/test_downstream_head.py`, `tests/test_downstream_commands.py`, and the bilingual `docs/commands/downstream-classify{,.cn}.md` manuals. Do not change the existing pretrain or finetune reporters, filenames, or CSV schemas.

- [ ] **Step 1: Add focused tests.** With a tiny deterministic selection, hand-check per-band validation recall, an unavailable band, and CE versus CB-DRW epoch fields. Verify one readable CSV row per completed epoch, including if a later epoch is interrupted. Cover a best epoch before the last; assert the plot receives that epoch as its marker and writes a nonempty PDF on success. Round-trip CSV values against `validation.json` history by epoch, including blank vs. `null`, and assert both emitted files are recorded in provenance.
- [ ] **Step 2: Capture and write completed epochs.** Derive the fields from the existing fit/validation results and expose completed epoch records to the train operation so it can append and flush the CSV under `logs/`. Keep the same records for the JSON history; do not change selection or run extra inference. Reuse the repository's CSV/logging conventions rather than `InstantMetricsLogger`'s SSL/metric-learning schema.
- [ ] **Step 3: Render and document the report.** After a successful fit, use existing headless Matplotlib conventions to render the epoch history with the selected-epoch marker. Preserve prior JSON fields and checkpoint compatibility. Document filenames, columns, availability, and the meaning of partial CSV output in both command manuals; do not add options.
- [ ] **Step 4: Verify the follow-up.** Run `pytest tests/test_downstream_head.py tests/test_downstream_commands.py tests/test_docs.py -q` plus `pytest tests/training/test_ssl_metrics.py::test_epoch_and_finetune_headers_remain_unchanged tests/training/test_ssl_metrics.py::test_metric_panels_with_no_data_plot_without_an_empty_legend_warning -q`. Confirm the legacy output names, schemas and reporting code are unchanged. Report the exact checks run; a commit requires separate approval and is not covered by the Task 1–7 authorization.

## Task 10: Export aggregate evaluation metrics as CSV (follow-up)

**Prerequisites:** Separate execution approval and verified offline evaluator correctness (Task 6 and the relevant Task 8 checks). This change exports results; it does not redefine or fix metric calculations.

**Files:** Modify `src/otuformer/downstream/classify/commands.py` and, only as needed to expose aggregate availability, `src/otuformer/downstream/classify/evaluation.py`. Extend `tests/test_downstream_commands.py` and update both `docs/commands/downstream-classify{,.cn}.md` manuals.

- [ ] **Step 1: Add focused output tests.** Run `evaluate` on controlled saved evidence and parse both output files. Assert the exact `metric,value,unavailable_reason` header, unique metric names in stable order, numeric parity with `metrics.json`, numeric zero versus a blank unavailable value, and a reason for an unavailable aggregate such as `mAP` on truncated rankings. Cover at least classification and retrieval, including a depth-specific metric and an unavailable diagnostic that must not become a metric row. Assert the existing detail CSVs and JSON output still work and provenance lists the new file.
- [ ] **Step 2: Export the same evaluated results.** In `run_evaluate`, serialize the aggregate metrics and their unavailable reasons to `metrics.csv` using the existing CSV artifact writer. Use the same evaluator result as `metrics.json`, not a second evaluation or a blind dump of diagnostic keys; keep metric names identical to the available form and exclude per-class/per-species diagnostics. Preserve the existing JSON schema, detailed CSVs, and CLI options.
- [ ] **Step 3: Document and verify.** Add `metrics.csv`, its columns, and blank-value semantics to both manuals. Run `pytest tests/test_downstream_commands.py tests/test_downstream_evaluation.py tests/test_docs.py -q`; report the results and check the diff. A commit requires separate approval and is not covered by the Task 1–7 authorization.

## Execution status (2026-11-25)

The checkboxes above remain the original per-step execution list. This table
records what is actually delivered and verified; it is not research acceptance
and does not close the Task 8 dataset items.

| Scope | State | Evidence |
| --- | --- | --- |
| Tasks 1–7 | Implemented and committed | `ad9e18a`, `9c8eb64`, `d1d954b`, `0e382de`, `14fde0e`, `f5e9ce3`, `6714be4`, with follow-ups `26526f4`, `2b6090f`, `74ff2bc`, `4bccaf2`, `06c1e76`; focused downstream, docs, schema and workflow tests pass |
| Task 8 | Partially verified: software smoke recorded, acceptance boxes intentionally open | 2026-11-25 tiny-fixture smoke: all six leaves, three calibration artifacts (known-only softmax, known-only cosine, known+unknown joint AND), three manual threshold runs, every `evaluate` sequence, a standalone fresh-process `evaluate`, and a mismatched-truth run that exits 2 with the previous output byte-identical. Evidence is the session smoke script and report kept outside this repository; CSV feature mode only; no Lucaninae data and no research acceptance |
| Task 9 | Implemented and committed in `a067bc5`; the plan's focused checks pass | `pytest tests/test_downstream_head.py tests/test_downstream_commands.py tests/test_docs.py -q` plus the two named `tests/training/test_ssl_metrics.py` cases |
| Task 10 | Implemented and committed in `9367e04`; the plan's focused checks pass | `pytest tests/test_downstream_commands.py tests/test_downstream_evaluation.py tests/test_docs.py -q` |
| Post-Task-10 review fixes | Implemented in the working tree, uncommitted at this record | Output staging, checkpoint feature identity, evaluation joins and Top-5, role evidence, calibration candidate union, CB-DRW nonuniform semantics, gallery-selection binding and predict gallery provenance, the macro-F1 zero rule, validation coverage, and retrieval per-query completeness; targeted suites pass |

Task 8 Step 5 research items (dHash inventory, source-label review, taxonomy
mapping, checkpoint training-exposure audit) stay open and are not claimed here.

## 2026-11-26 operator acceptance follow-up

Tasks 11–16 are implemented in the working tree, not committed or released.
The final fixture gates passed: 276 downstream tests (including both fresh-process
input modes), 14 downstream output-safety tests, 63 loss tests, 2 legacy-reporter
checks, and 98 documentation/schema/skill tests. The installed-distribution
check was skipped because it is opt-in. These checks are software evidence,
not independent benchmark or dataset acceptance.

Scope: live CLI parity, head checkpoint lifecycle, optional prediction evidence, and evaluation/reporting clarity. Keep the frozen feature recipe, existing calibration thresholds and ranking math, and legacy entry points. Before making changes, review the current working diff (including the uncommitted review fixes above) and verify that the focused tests for the target modules pass; do not reset those changes. Each task starts with its focused acceptance tests, then implements the contract and runs the named gate. Task 16 synchronizes user-facing guidance with passing runtime behavior.

### Task 11: Preflight and live run output for all leaves

**Files:** `src/otuformer/cli/downstream_support.py`, `downstream_classify.py`, `constraints.py`, `src/otuformer/downstream/classify/{operations,commands,context,features}.py`, existing IO/tee utilities only where a shared contract already fits. Extend `tests/test_downstream_cli.py`, `test_downstream_commands.py`, and `test_output_safety.py`.

- [ ] Test nonempty targets without overwrite, inputs/symlink targets inside the proposed output, malformed selectors, incompatible identities and mismatched truth. For each applicable leaf prove a rejected preflight leaves the previous output byte-identical. Test fresh runs and an overwrite paused during execution: the real log and available metrics are readable before completion. Inject an execution failure after preflight: the log survives, the previous outputs are not restored, and there is no success provenance.
- [ ] Replace whole-run staging with reusable preflight preparation followed by live `--out-dir` setup. Perform cheap checks and semantic input preparation first; defer inference, fitting and search to the execution phase, without rereading or re-encoding data solely for logging. Pass prepared values to the operation. Retain protected-input checks at output setup. Keep user-facing errors and valid exit codes.
- [ ] Use the tee for the replay command, multiline requested parameters, resolved settings and plain stage/completion/error output. Add encoding progress and resolved `auto | cpu | cuda | mps` reporting on the checkpoint path, including fallback, with actual worker/batch settings and elapsed phases. Show usable final artifact paths for every leaf. Defer head-specific logging to Task 12. No new thread flag.
- [ ] Gate: `pytest -q tests/test_downstream_cli.py tests/test_downstream_commands.py tests/test_downstream_features.py`; run the targeted downstream cases in `tests/test_output_safety.py` (`-k downstream`).

### Task 12: Head monitoring, resumable checkpoints and training diagnostics

**Depends on:** Task 11. **Files:** `src/otuformer/downstream/classify/{head,commands,context,records}.py`, downstream CLI/support and constraints. Extend `tests/test_downstream_head.py`, `test_downstream_commands.py`, `test_downstream_cli.py`, and downstream output-safety cases.

- [ ] Before implementation, inspect current downstream call sites and run focused baseline tests. Add a one-step AdamW test against an independent PyTorch AdamW reference (parameters, moments and step count), plus a deterministic tiny separable-set fixture with explicit seed, fit settings and train-accuracy bound. Test monitor-based selection/early-stop using the same metric, earlier-epoch exact ties, 1-based output epoch numbering, CB-DRW schedule boundaries including `T=1`, zero ramp, positive ramp rounded to one index, endpoint at one, and exact first/full-weight update indices; preserve current finetune schedule behavior. Keep an identical-feature fixture to catch spurious class separation; do not add stochastic chance-level tests or a general diagnostic-reporting subsystem.
- [ ] Implement true PyTorch `Linear` + `CrossEntropyLoss` + AdamW updates before building resume snapshots. Preserve the affine bias. Keep v1 features as supplied (final normalized CLS/declared embeddings), with no extra L2 normalization, standardization, PCA or whitening; do not add a train-only preprocessing mode in this task. L-BFGS is historical fixed-feature research only; it is neither a product optimizer nor an implementation control, and no repeatable reference protocol is promised.
- [ ] Implement `--monitor`, `--early-stopping-patience`, `--save-every-epochs`, and configurable CB-DRW fractions; use the selected monitor's value as `best_score` for both best-head selection and patience. Keep early stopping disabled by default. Monitor cannot change on resume. Patience cannot change on ordinary resume; after a patience-stopped snapshot only, an explicit patience change starts a new window, resets only its stale-epoch counter, and retains monitor, best head/score and history. Persist optimizer state, shuffle RNG state, epoch/update position, DRW horizon/index and history; augmented views use run-seed/epoch/sample-ID randomness, not worker-local RNG. For same-horizon CPU resume tests with `num_workers=0`, compare weights/bias, AdamW moments/step, full history, best selection, early-stop state, next minibatch and next update. Assert incompatible resume leaves prior outputs untouched.
- [ ] Implement `--augmentation none|conservative|global-barcode` (default `none`). For `none`, preserve the existing once-extracted/cacheable frozen CLS fit. With enabled image profiles, sample new training views and re-encode them through the frozen backbone each epoch; validation and test always use deterministic transforms, original IDs/labels/groups and original class counts. Derive per-sample views from run seed, epoch and stable sample ID, independent of worker assignment; test identical views with multiple worker counts and after resume. Reject augmentation for embedding-only mode before output mutation. Record each epoch's number of encoded training examples and effective transform. Feature norm/finite checks and class support validation remain preflight; majority/nearest-centroid are test/reference utilities, not a mandatory runtime diagnostic bundle.
- [ ] Implement the best inference-only `head.pth` and atomic `head_latest.pth` / `head_epoch_NNNN.pth` snapshots only after the AdamW and resume contracts pass their unit tests. Persist run identity and state; protect resume inputs; reconcile stale CSV rows; reject `--resume` with `--overwrite`.
- [ ] Gate: `pytest -q tests/test_downstream_head.py tests/test_downstream_commands.py tests/test_downstream_cli.py`; verify the existing pretrain/finetune CSV header and plotting regression cases in `tests/training/test_ssl_metrics.py` (`-k 'epoch_and_finetune_headers_remain_unchanged or metric_panels_with_no_data'`).

### Task 13: Preserve selected input metadata and offer full probabilities

**Depends on:** Task 11. **Files:** `src/otuformer/downstream/classify/{data,commands,artifacts}.py`, downstream CLI and constraints. Extend `tests/test_downstream_data.py`, `test_downstream_commands.py`, and `test_downstream_evaluation.py`.

- [ ] Test labeled/unlabeled selectors, exact ID and order, `input_label`, explicitly requested extra columns, reserved names, and missing column rejection before overwrite. Verify downstream evaluation still joins explicit truth and reads old and enriched prediction CSVs.
- [ ] Add display-only `input_label` and repeatable `--include-input-column` metadata as specified in design §6 to `predict` and `knn`. Add `predict --save-probabilities` as a separate keyed CSV with head-ordered columns and a recorded class mapping. Test default absence, matching IDs, probability sum/order and consistency with `candidate`, `max_softmax` and `top5`, unchanged vectors for rejected samples, and no analogous kNN softmax artifact.
- [ ] Gate: `pytest -q tests/test_downstream_data.py tests/test_downstream_commands.py tests/test_downstream_evaluation.py`.

### Task 14: Explain classification denominators and export both confusion layouts

**Depends on:** Task 11. **Files:** `src/otuformer/downstream/classify/{evaluation,commands}.py`; extend `tests/test_downstream_evaluation.py` and `test_downstream_commands.py`.

- [ ] Use a hand-checkable mixed known/unknown fixture, a known-only fixture, a supported-but-never-predicted class, a zero-support class and degenerate MCC. Assert old all-row Top-1/5 semantics, new known-only numerators/denominators, class aggregation, zero/unavailable distinctions, and parity of `metrics.csv`/`metrics.json`. Add a rejection case that distinguishes candidates from abstentions and verifies FAR/FRR and AUROC stay separate.
- [ ] Derive the known-class metrics and both wide confusion CSVs from the same evaluated rows as the retained long counts. Pin class order, count-cell parity, row normalization, blank unsupported rows and reported excluded counts. Preserve retrieval outputs and existing open-set metrics. Update artifact inventory and diagnostics rather than silently changing an existing file's layout.
- [ ] Gate: `pytest -q tests/test_downstream_evaluation.py tests/test_downstream_commands.py tests/test_downstream_rejection.py`.

### Task 15: Verify real CLI workflows and recovery on fixtures

**Depends on:** Tasks 11–14. **Files:** existing downstream test modules and tiny controlled fixtures only; no Lucaninae inputs in required tests.

- [ ] Run all six leaves through runnable CLI paths as in Task 8, including checkpoint-image and CSV feature cases, latest resume and earlier-snapshot branching, live logs, overwrite failure boundaries, old-head inference and optional probability/metadata outputs. Check the full final file list, success evidence and wide/long matrix agreement. Run `pytest -q tests/test_downstream_{cli,commands,data,features,head,neighbors,rejection,evaluation}.py` and `git diff --check`.
- [ ] Keep benchmark performance separate. Mark the temporary AdamW, L-BFGS, DRW and augmentation sweeps as exploratory: they inspected multiple configurations on the same `test.known.csv`, so those scores are not independent evidence for optimizer or hyperparameter selection. The initial AdamW probe sweep did not use a validation-selected learning rate schedule; the exploratory scores are not a tuned AdamW-vs-L-BFGS comparison. Historical L-BFGS results are optional research evidence without a fixed cross-study protocol, not an implementation control or software regression gate. Reserve a new test split before any confirmatory comparison. Three-seed stability, dHash/near-duplicate inventory, full backbone-exposure auditing, probability calibration diagnostics (NLL/Brier/ECE/temperature scaling), and broader distance/distribution diagnostics are optional research follow-ups, not blockers for software acceptance. Explicit ID and supplied-group disjointness remain required; missing provenance must be reported as unverified, never as independent evidence. The operator's `known.csv` rerun compares 2,692 rows, including 1,719 head-training and 437 head-selection validation rows: Top-1 was 98.44% for the EntomoKit baseline, 89.90% for the frozen SSL CLS probe, and 92.87% for the probe with CB-DRW; macro recall was 96.83%, 73.08%, and 87.59%, respectively. This is not independent test evidence. Recommend, but do not execute as part of software acceptance, a fixed `test.known.csv` comparison of the existing task-trained baseline, SSL CLS probe and finetune CLS probe with checkpoint exposure and grouping checked. No accuracy target or checkpoint choice is authorized.

### Task 16: Synchronize the documentation, skill and CLI schema

**Depends on:** Tasks 11–15. **Files:** this design/plan and the master design (`docs/superpowers/specs/2026-03-29-otuformer-design.md`), related CLI/documentation conventions and local roadmap where they describe the affected contracts; `README.md`, `README.cn.md`; `docs/commands/downstream-classify.md` and `docs/commands/downstream-classify.cn.md`; `skills/otuformer-workflow/SKILL.md` and its `references/{workflow,troubleshooting,dialog-templates,teaching-playbook}.md` where relevant; downstream runtime help, schema/constraints and card tests. Developer design/plan text stays English; user-facing guides follow repository language conventions.

- [ ] Ensure each leaf's `--help` describes use, required combinations, output and relevant settings; list device choices only on the applicable leaves. Synchronize runtime options, conditional constraints, labels and path roles with `src/otuformer/cli_schema.py`, the executable schema and workflow proposal cards; preserve legacy paths and `SCHEMA_VERSION = 1`.
- [ ] Keep both READMEs' command summary and quickstart synchronized. In both manuals, demonstrate checkpoint-image and embedding inputs, train/predict/evaluate and resume, AdamW/monitor/early-stop rules, augmentation profiles and their online re-encoding cost, overwrite/partial-output recovery, metadata and probability choices, and a calibration JSON walkthrough with known/unknown denominators, an AND example and safe artifact reuse. Explain macro recall and the bands, known vs. mixed truth, candidate vs. final label, and the long and two wide confusion layouts. Document explicit ID and supplied-group disjointness as product checks; label dHash/near-duplicate inventory and full pretraining-exposure audits as optional research follow-ups, not product prerequisites. Update the workflow skill entry, examples and troubleshooting so it suggests only runnable commands and warns about non-independent and mismatched inputs.
- [ ] Update master design §2.3 and shared CLI conventions with the downstream preflight/live output and requested/resolved device semantics without changing what other commands promise. Reconcile design/plan/status (and affected roadmap entries) with what actually passed; never describe unimplemented behavior as current. Check help/manual/skill/schema closure and executable card argv with `pytest -q tests/test_docs.py tests/test_cli_schema.py tests/test_workflow_skill.py`; run `git diff --check`.

### Task 17: Isolate the classify package and apply bounded review cleanups

**2026-11-28 authorization:** The operator approved immediate execution of the classify subpackage migration and reasonable nice-to-have fixes. This does not authorize staging, committing, pushing or releasing.

**Files:** Move all existing `src/otuformer/downstream/*.py` implementation modules into `src/otuformer/downstream/classify/`, leaving only the namespace initializer at the parent. Update `src/otuformer/cli/{downstream_classify,downstream_support}.py`, all downstream test imports and this design/plan. Modify `src/otuformer/training/class_weights.py` only to accept precomputed exact fractions while preserving the finetune `fractions=None` path.

- [x] Record the capability boundary and migration map in the design and plan; retain existing test filenames and CLI/schema leaf identities.
- [x] Move the modules with their current uncommitted contents, update both dotted and module-style imports, and verify the eight downstream suites. Do not add legacy import wrappers for these internal modules or speculative shared helpers.
- [x] Simplify the effective `weighted_ce` flag to the existing `use_cb_drw` boolean, unify missing-inventory metric reasons, and construct exact DRW fractions once per fit. Preserve decimal endpoint semantics, numeric metadata and finetune behavior.
- [x] Verify the eight downstream suites plus loss, documentation/schema/workflow and downstream output-safety checks; inspect package contents and run `git diff --check`.

**2026-11-28 migration-revision verification (historical counts, before later review regressions):** `pytest -q tests/test_downstream_{cli,commands,data,features,head,neighbors,rejection,evaluation}.py tests/test_training_loss.py tests/test_docs.py tests/test_cli_schema.py tests/test_workflow_skill.py` passed with **443 passed, 1 skipped** (the opt-in installed-distribution check). `pytest -q tests/test_output_safety.py -k downstream` passed with **14 passed, 49 deselected**. At that migration revision, the eight downstream suites alone passed with **282 passed**, including the fresh-process CLI workflows. These counts describe that revision, not the current tree; later review verification is recorded separately below. Source/test/documentation scans found no references to the former internal module paths. `git diff --check` passed. Wheel building was not run because this environment does not have `hatchling`; no dependency installation or release was performed.

Multi-hop lineage is deferred: the current snapshot records its direct consumed parent as required by the design. Expanding ancestry adds a new artifact contract and is not needed for package isolation. No new provenance field or snapshot version is introduced.

## 2026-11-28 incremental review follow-up

Normalize malformed head metadata and tensors into user-facing input errors before output setup; preserve `FeatureIdentityMismatch` for valid but incompatible heads. Regression cases cover missing metadata, invalid format version, non-tensor weights and duplicate/empty/non-string vocabularies, with byte-preserving overwrite refusal. Keep the existing strict gallery binding and explicitly explain selection bytes, row order and formatting in errors and both manuals rather than weakening existing artifact identities. Document the evaluated CSV hash requirement for using prior-role evidence. Local ignored probe scripts use the migrated import paths; their training sweeps are not rerun. Remove the unused classify `__all__` and obsolete parent-module bytecode.

**Verification at the incremental-review revision (before the strict-type head follow-up):** `pytest -q tests/test_downstream_head.py tests/test_downstream_commands.py tests/test_downstream_rejection.py tests/test_downstream_evaluation.py tests/test_downstream_cli.py tests/test_docs.py` passed with **266 passed**. All three ignored probe scripts parse and their migrated imports resolve without executing a sweep. Obsolete parent-module bytecode is absent and `git diff --check` is clean.

**2026-11-28 strict-type head follow-up:** Require an actual integer format version (excluding booleans) and a list/tuple class inventory; detach valid tensors before NumPy conversion. Regression cases reject fractional/boolean versions and string inventories before overwrite and verify that requires-grad tensors load with unchanged weights and predictions. The checkpoint-boundary exception handler is documented as normalizing input field/type errors. Design §5.3 explicitly pins gallery selection bytes, row order and formatting.

**Verification at this follow-up revision:** `pytest -q tests/test_downstream_{cli,commands,data,features,head,neighbors,rejection,evaluation}.py tests/test_docs.py` passed with **342 passed**, comprising **294 downstream cases** and **48 documentation cases**. The earlier review revision had 290 downstream cases; the four new cases account for the increase. Test counts here are historical revision evidence, not a timeless acceptance requirement.

When separately authorized to commit, stage the explicit `src/otuformer/downstream/` directory including its new `classify/` contents, together with the other reviewed paths. Do not use `git commit -a`: it would omit the currently untracked package files and record only the old tracked deletions. This reminder grants no staging or commit authorization.

### Task 18: Order evaluation metrics and render the normalized confusion PDF

**Operator-approved scope:** Align classification metric display with the supplied baseline's accuracy/precision/recall/F1/MCC grouping, after the four class/sample counts. Generate only one normalized confusion-matrix PDF page. Reference: EntomoKit's `src/classification/evaluator.py` plotting style; retain this project's blank no-support rows, candidate semantics and all modeled classes.

**Files:** `src/otuformer/downstream/classify/{commands,artifacts}.py`, `tests/test_downstream_commands.py`, this design/plan and both command manuals.

- [x] Pin report ordering in CSV and JSON with real CLI output, preserving values and unavailable rows. Give the JSON writer an explicit sorting override only for the ordered metrics output.
- [x] Render `confusion.pdf` with existing headless matplotlib from the same normalized cells as the CSV, fixed 0–1 Blues scale and full labeled axes. Verify saved PDF, no-support masking, candidate semantics, more-than-50-class handling and provenance registration.
- [x] Update both manuals and run affected downstream/report/docs checks; record actual verification. No commit, release or benchmark rerun is authorized.

**Verification at the Task 18 revision:** `pytest -q tests/test_downstream_{cli,commands,data,features,head,neighbors,rejection,evaluation}.py tests/test_docs.py` passed with **344 passed**. Generated 8-class and 51-class sample PDFs each have exactly one page and render successfully through PDFium; the image observation tool did not display pixels, so no visual inspection is claimed. Tests assert normalized cells, complete label axes, no-support masking, fixed color limits, figure cleanup and artifact hash registration. `git diff --check` passed.

## Implementation boundaries

The commit instruction at the end of each Task 1–7 is subject to the following authorization gate.

- Each Task 1–7 ends with passing focused tests and an explicit changed-file review. The commit steps are conditional: apply the operator's separate 2026-11-24 downstream-plan decision (one local task-sized commit per verified Task 1–7, using explicit paths) only after explicit execution approval and only if that authorization can be verified in the operator conversation. If authorization is missing or unclear, stop before staging and ask. If tests fail, fix within the task before progressing without staging or committing.
- This plan text and its approval do not grant execution or commit authority. Later corrections, amendments and audits need separate commit approval. No push, tag, release, version change, or unrelated commit is authorized.
- If an actual code contract differs from this plan, stop at that task, inspect the design and receive approval before broadening scope; do not silently change legacy extraction, finetune, provenance, schema, or command-document behavior.
- The plan does not authorize adding a new dependency, choosing a research checkpoint, training an OTU-Former acceptance model, remediating source labels, replacing pinned splits, committing, pushing, versioning, tagging, or releasing.
