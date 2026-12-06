# Segmentation usability and discovery correction implementation plan

> **For agentic workers:** Use executing-plans in this session. No subagents or commits are authorized by this plan.

**Goal:** Make segment exports understandable, preserve source names, and investigate/correct background re-discovery without changing numerical label meaning.

**Architecture:** Keep ID masks/support/scored RLE as the numerical product. Reuse existing visualization/writer paths for opt-in black/binary masked displays and color/monochrome outlines. Retain source-relative directories and replace original image extensions for new artifacts; required numeric labels/support live in labels/, while legacy masks/ manifests remain readable. Correct discovery only against reproducing fixtures and report remaining scientific limits.

**Tech stack:** Python, NumPy, Pillow, PyTorch, SciPy, Typer, existing pytest fixtures.

**Spec:** `docs/superpowers/specs/2026-12-06-segment-usability-quality-design.md`; base `2026-12-04-downstream-segmentation-design.md`.

## Global constraints

- No full pytest, commit, push, release, installation or overwrite of existing real-data products.
- Numeric masks remain grayscale category IDs. RGB displays never enter scoring/counts.
- Source paths must remain relative, contained, symlink-safe and collision-safe across extensions/directories. Old hash-named products remain readable.
- Candidate rejections consume no cap/ID and suppress no foreground. Do not claim calibrated objectness/absence.
- The operator approved direct masked-image none/black/binary and overlay none/color/monochrome choices (both default none), readable source filenames without filename hashes, and prioritizing stopping over exposing graph/area tuning.

## Review focus

- Same basename in different directories or with different extensions; nested crops and rollback must use actual written paths.
- Cache binary display needs no original RGB; black/overlay/crops do and must verify identity before overwrite.
- Unsupported pixels cannot look like known background; semantic classes must remain distinguishable in color displays.
- Invalid display values must fail before clearing output; both options require a value and default to none.
- Discovery must retain genuine separated objects while refusing repetitive background splits; do not tune defaults on the reported formal truth list.

## Approved revision execution (supersedes preview/filter deferral below)

1. `artifacts.py`, `visualization.py`, `runtime.py`, `test_segment_display.py`: remove automatic preview/legend writer and dead renderer; move optional paths to product-root `masked/`, `overlay/`, `crops/`. Keep old manifest readers unchanged. Update pixel/path/no-RGB/symlink/legacy regressions, observe failures then pass.
2. `discovery.py`, `runtime.py`, `cli/downstream_segment.py`, discovery/display/help tests: add policy `min_candidate_area_fraction: float=0`, CLI `--graph-threshold=0.2`, `--min-candidate-area-fraction=0`; validate finite ranges and inactive offline controls before cleanup. Filter projected support-intersected mask pixels / full source pixel count, strict less-than rejection, no cap/ID/suppression on rejection. Observe failing range/area/retry/default tests then pass.
3. Rename public CLI spelling to `--assume-annotations-complete` (same Python reader field); synchronize examples/help/messages, base/current specs/plans, READMEs and workflow reference. Preserve CSV completeness and empty-row semantics with regression coverage. Run named focused tests and diff checks. No commits.

Ruling: the operator approved all three changes and implementation in the current conversation. No additional design approval is needed. No full-suite run or real-product migration.

## Latest approved naming revision

- [x] `artifacts.py`, display/runtime/review tests: numeric labels/support now live in labels/, all outputs/crops replace the source extension, original image_key and metadata references remain aligned. Reader accepts legacy masks/ and new labels/ paths; existing runs are unchanged.
- [x] `validate_artifact_names` and `_preflight_prediction`: reject duplicate source stems and generated file/parent conflicts before cleanup, using all requested keys. Writer validates requested sets/additions too. Observed red then green a.jpg/a.png, nested sidecar, unchanged sentinel, distinct-directory and legacy-read regressions.
- [x] Current/base docs, paired READMEs/command guides and workflow reference synchronized. Verification: `python -m pytest tests/test_segment_display.py tests/test_segment_artifacts.py tests/test_segment_cli.py tests/test_segment_runtime.py tests/test_segment_acceptance.py tests/test_segment_review_regressions.py tests/test_segment_help.py tests/test_docs.py tests/test_workflow_skill.py -q` — **160 passed, 1 skipped**, 40 third-party pycocotools warnings, 26.09 s. No commit or full pytest.

Ruling: user approved all proposed naming/labels/collision behavior and execution; existing dirty workspace and real products are retained.

## Task 1: Readable paths and display modes

Files: `segment/artifacts.py`, `segment/visualization.py`, `segment/runtime.py`, `cli/downstream_segment.py`; tests `test_segment_artifacts.py`, `test_segment_audit_fixes.py` and CLI/help checks.

Interfaces (operator revision): `save_masked_image='none'|'black'|'binary'` and `save_overlay='none'|'color'|'monochrome'` are direct value options, both default none; remove independent mode parameters. `black` preserves original RGB except supported foreground pixels become black. `binary` displays supported foreground white/background black and unsupported checkerboard without RGB. Color overlay retains the existing class outlines/IDs; monochrome uses white outer and black inner outlines/IDs on original RGB. Operator-approved simplification: no automatic previews or legend. Optional displays go directly under product-root masked/, overlay/, crops/.

- [x] Observe failing tests for mode pixels, RGB requirements, source nesting/extensions, opt-in binary without RGB, old product reading and preflight safety.
- [x] Implement direct-value options, source-relative names, flat optional directories and path validation; remove automatic preview/legend. Keep partial-run evidence under existing lifecycle rather than adding a new rollback mechanism.
- [x] Run focused artifact/runtime/CLI/help tests (2026-12-06; final named gate recorded below).

## Task 2: Discovery stopping and speed

Files: `segment/discovery.py`, reconstruction only if repeated geometry needs sharing; tests `test_segment_discovery.py`, `test_segment_reconstruction.py` and audit regressions.

- [x] Trace normalized-cut orientation/suppression against MaskCut and reproduce smooth-background exhaustion. Generated pure-background grid produced 3 candidates; object-plus-background produced 4 before the correction.
- [x] Observe red background-stop tests, retain existing multi-object/edge-retry regressions; record conservative complete-threshold-graph stopping in the spec.
- [x] Implement the narrow stop and expose validated graph/area controls; preserve cap/duplicate/support and rejection invariants.
- [ ] Deferred: repeated projection geometry/eigen-solve optimization. No projection/solver code changed; stopping already removes unnecessary solves/projections. Numerical-parity evidence is required before a future optimization.
- [x] Focused discovery tests and identical-input timing: first real attention-K grid, CPU8, no exports/evaluation; 7→1 candidates, before warm 0.2276/0.2294/0.2317 s versus after 0.0562/0.0525/0.0520 s. This changes accepted output scope and is not equal-output throughput evidence or scientific acceptance.

## Task 3: Documentation and final verification

Files: current/base design, this/base execution plan, paired READMEs and command guides, workflow skill and references, docs/help/routing tests.

- [x] Synchronize direct-value display options, flat paths without automatic previews, graph/area controls, stopping and --assume-annotations-complete across live help, paired command guides/READMEs, base/current designs/plans and workflow reference.
- [x] Verify named affected tests; evidence below. Existing real discovery product remains unchanged; all changes remain uncommitted.
- [x] Record limits for handoff: no full pytest, real-dataset calibration, throughput/peak-memory acceptance, installation, commit, push or release. No claim that area/graph controls establish object confidence.

## Final revision evidence (2026-12-06)

- `python -m pytest tests/test_segment_acceptance.py tests/test_segment_filter_controls.py tests/test_segment_runtime.py tests/test_segment_discovery.py tests/test_segment_review_regressions.py -q`: **72 passed**, 26 third-party pycocotools warnings, 43.54 s. Acceptance file contains generated fixture end-to-end checks, not scientific acceptance.
- `python -m pytest tests/test_segment_display.py tests/test_segment_filter_controls.py tests/test_segment_artifacts.py tests/test_segment_cli.py tests/test_segment_help.py tests/test_segment_inputs.py tests/test_segment_discovery.py tests/test_segment_prediction.py tests/test_segment_reconstruction.py tests/test_docs.py tests/test_workflow_skill.py -q`: **155 passed, 1 skipped**, 23 third-party pycocotools warnings, 12.03 s.
- Direct export values, omitted none defaults and bare-option refusal; old hash manifests; ID255/65535 preservation; support checkerboard; flat nested exports and symlink refusal; finite filter bounds; saved policy propagation; area equality/retry/cap invariants; CSV completeness/empty precedence all covered.
- Projection/eigenpair optimization remains deferred. Single-image before/after timing above measures fewer accepted candidates, not equal-output solver acceleration. The earlier 230-image product and evaluations were not overwritten.

## Command and settings log alignment follow-up

Operator requested a full four-leaf log check after missing Command and Python PosixPath representations were reported. Root causes: CLI did not forward format_user_command output; stage records used pprint. CLI now passes command_line as lifecycle metadata (not a numeric request field). Log startup prints Command for CLI calls plus Requested/Effective settings using JSON string paths, matching the measure convention. Stage records serialize containers with json.dumps(default=str) and scalars as text. Shared command formatter reads actual long-option names from context so annotations_complete replays as --assume-annotations-complete, not its removed spelling; existing context mocks fall back to derived names. Direct Python calls do not invent a user CLI command.

Red regressions observed for missing Command and PosixPath in runtime parameters. tests/test_segment_logging.py covers all four CLI leaves, offline discovery evaluation, paths with spaces, repeatable categories, boolean assumptions, omitted default flags, parseable requested settings, epoch records, direct runtime paths and in-place resume command append. An earlier output-protection test still used masks/ after the labels/ rename; corrected its fixture path and reran it successfully.

Final named gate: `python -m pytest tests/test_segment_logging.py tests/test_segment_cli.py tests/test_segment_audit_fixes.py tests/test_segment_review_regressions.py tests/test_segment_resume.py tests/test_segment_runtime.py tests/test_segment_help.py tests/test_docs.py tests/test_workflow_skill.py tests/test_cli_smoke.py::test_format_user_command_accepts_foreign_parameter_source tests/test_cli_smoke.py::test_format_user_command_renders_boolean_flags_without_a_value tests/test_cli_smoke.py::test_format_user_command_quotes_values_a_shell_would_split -q` — **161 passed, 1 skipped**, 31 third-party pycocotools warnings, 36.33 s. No full-suite run, real product rewrite or commit.

## Logger consistency and synthetic-stress CSV correction

Operator follow-up: numeric IDs/support are always written (formerly masks/, renamed labels/ by the latest revision); masked/ is opt-in inspection only. Reuse shared TeeLogger for run.log instead of JSON lines. Capture stdout from validated output setup through result/artifact summaries; timestamp and version/commit header match siblings, stderr progress stays out, in-place resume appends. Preserve readable argument/environment and training epoch records through _log_run; direct fit_head calls use a scoped TeeLogger fallback. Lifecycle restores the original stdout and closes the logger on success, failure and interrupt. Remove duplicate explicit summary writes now that stdout is captured.

Red tests observed: successful lifecycle log lacked plain-text start; failure/interrupt log omitted stdout and human-readable status. Final named verification: `python -m pytest tests/test_segment_runtime.py tests/test_segment_resume.py tests/test_segment_review_regressions.py tests/test_segment_audit_fixes.py tests/test_segment_cli.py tests/test_segment_help.py tests/test_docs.py tests/test_workflow_skill.py -q` — **155 passed, 1 skipped**, 31 third-party pycocotools warnings, 30.47 s.

Operator explicitly requested editing `runs/downstream/splits/Epidorcus/segmentation-data/synthetic-stress/figs.csv`: keep original 36 image keys/order; add annotation_status=complete and confirmed_empty=false for 32 annotated rows, true for four unplanted negative controls. Actual load_supervision against images/ and instances.json accepted all 36 rows without a completeness flag. This declaration is operator-authorized, not inferred proof of exhaustive annotation. No discovery command or product overwrite was performed.

## CLI consistency and prediction filters (2026-12-06, operator approved)

Ruling: the operator approved plan B for help panels, the artifact/log rename without legacy compatibility, hidden-and-rejected predict size, and region filters with mask-consistent rejection. The warmup option is unchanged by explicit request.

- [x] `cli/downstream_segment.py`: `early_stopping_patience`, `resume`, `save_every_epochs` moved to `Validation and checkpoints`; `Recovery and safety` removed; predict hides `--extract-size` and adds `--min-region-score` / `--min-region-area-fraction` under `Inference`.
- [x] `segment/runtime.py`: predict rejects an explicit `extract_size` and validates both filter ranges before output cleanup; filters are forwarded to `predict_semantic` and saved as `region_filter` provenance; `run.log` replaced by `logs/downstream-segment-<operation>.log` (path helper, direct-call fallback, artifact summary).
- [x] `segment/head.py`: epoch metrics moved to `logs/epoch_metrics.segment.csv`, `logs/training_curves_segment.pdf` rendered from the same history, managed-write preflight updated, stage record split into `encoder_device`/`head_device`; `features.SegmentFeatureSource.device` exposes the encoder device or `none (spatial cache)`.
- [x] `segment/regions.py`: `filter_regions` clears rejected region pixels to background, renumbers kept regions and measures the area floor against all source pixels; `segment/prediction.py` applies it after argmax and records rejection counts.
- [x] Tests: `test_segment_filter_controls.py` covers filter clearing/renumbering/equality, range rejection, explicit `--extract-size` rejection and end-to-end provenance; `test_segment_help.py` covers the new panel grouping; logging/runtime/head/audit/resume/display regressions updated to the new paths.
- [x] Docs in place (no new files): base and current designs/plans, bilingual `docs/commands/downstream-segment[.cn].md`, both READMEs and the workflow reference.
- [ ] Deferred by operator: discovery/segmentation-quality optimization; no numerical or scientific claim from this revision.

Verification (focused, no full suite, no commit): `python -m pytest tests/test_segment_head.py tests/test_segment_help.py tests/test_segment_filter_controls.py tests/test_segment_runtime.py tests/test_segment_logging.py tests/test_segment_resume.py tests/test_segment_review_regressions.py tests/test_segment_audit_fixes.py tests/test_segment_display.py tests/test_segment_cli.py tests/test_segment_acceptance.py tests/test_segment_artifacts.py tests/test_segment_prediction.py tests/test_segment_inputs.py tests/test_docs.py tests/test_workflow_skill.py -q`.
