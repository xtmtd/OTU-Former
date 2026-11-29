# Extract Feature Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add reproducible global cosine-similarity matrix/heatmap outputs and optional per-image spatial PCA, query-patch cosine, CLS attention, and COCO-mask visualizations to `otuformer extract`.

**Architecture:** Preserve the mutually exclusive embedding and spatial extract output kinds. The embedding path computes its matrix from the exact `embeddings.csv` vectors; the spatial path renders grids during extraction or reads a saved spatial product for features it contains. Keep numeric feature/geometry work in core modules, with the CLI parsing requests, validating modes, dispatching, logging and publishing artifacts.

**Tech Stack:** Python, Typer, NumPy, pandas, PyTorch/timm, Pillow/torchvision, existing spatial product/geometry APIs, pytest, Markdown command docs and the `otuformer-workflow` skill.

**Spec:** `docs/superpowers/specs/2026-11-28-otuformer-extract-visualization-design.md`

## Global Constraints

- Existing extraction defaults and outputs retain their current numerical and layout semantics.
- Embedding and spatial output kinds remain separate; no combined extraction mode is added.
- Global cosine similarity is computed on exactly the vectors and IDs in `embeddings.csv`; no extract top-k output is added.
- `--label-csv` remains the selector; products align by stable image ID, not incidental order or ambiguous basename.
- Spatial PCA is per-image and uses all patch vectors; masks do not change feature values or PCA fitting.
- Spatial outputs are per selected layer; layers are not concatenated.
- Query coordinates are integer original-image pixel indices ((0,0) is the upper-left pixel center), one query point per image, supplied from a protected CSV input.
- Attention is opt-in; unavailable layers are reported without suppressing other maps or extraction, and no substitute signal is labeled attention. Capture uses temporary disk storage and at most `--cpus` queued/running view jobs; temporary grids are removed after use.
- Review regressions cover PCA numerical rank, undefined zero-vector cosine, equivalent COCO polygon/RLE support, duplicate global IDs, per-view coordinate statuses, annotation-size degradation and original-size transparent source PNGs.
- Default COCO mask source is polygon/RLE; bbox is explicit only. Default union includes all valid annotation instances/categories; category filtering is optional. No implicit fallback.
- Mask geometry uses recorded preprocessing and patch-grid geometry; mismatch, invalid geometry, no match, and empty mapped support are distinct outcomes.
- No new dependency is added without approval; reuse dependencies and geometry contracts already present.
- Add/reuse the established `--cpus` option on `extract` for bounded per-image CPU rendering; default it to `12` to match the established pretrain/finetune CPU-thread convention. Do not add a separate worker-count option or parallelize/duplicate model inference.
- Focused verification follows `docs/superpowers/specs/2026-11-07-development-testing-policy.md`; do not run the unrelated full suite during implementation absent a release/refactor gate.
- Only after the operator explicitly approves execution of this plan, the operator authorizes one local commit per completed implementation task using explicit staged paths. Do not bundle unrelated work into a task commit.
- Any follow-up edit or correction after a task commit requires separate operator approval before committing it. No push, version change, tag, or release is authorized. Merely approving the design or reviewing this plan does not authorize execution or commits.

## Review Focus

- A selected set large enough to exceed the all-pairs resource bound must be rejected before dense allocation, without silently changing the matrix population. Test the boundary and one-over-bound case in Task 1.
- Matrix IDs and rows must match the final published `embeddings.csv` exactly. If any published vector is unavailable/non-finite/zero-norm, keep the extraction successful and retain `embeddings.csv`, but mark both similarity products unavailable with the reason; never drop rows or publish a partial matrix. Test the run record and artifact set for an invalid selected row in Task 1.
- New outputs participate in the existing staging/promotion, created-file cleanup and final artifact provenance contract. Test both successful artifact registration and injected failure cleanup in Task 1.
- IDs and row order must remain aligned between the matrix and `embeddings.csv`, including the optional clustered heatmap order. Test tied-distance deterministic behavior and stable tie handling in Task 1.
- The heatmap cap is configurable and defaults to 200 images. Above it, retain the full matrix and skip the heatmap with a recorded count/cap/reason; never display an implicit subset. Test exactly-at-cap and one-over-cap behavior in Task 1.
- A query point near crop/pad boundaries must map to the correct patch or be reported out-of-view, never projected by direct resize. Test asymmetric geometry in Task 2.
- COCO image-size mismatch, malformed segmentation, no matching category, and a valid mask outside the visible field/grid must produce distinct statuses and must not filter the feature map. Test these in Task 2.
- Mask-to-grid mapping must follow the same transform as point mapping, including patch-grid sampling. Test the exact support of an asymmetric mask crossing crop and padded areas in Task 2.
- Attention-unavailable layers must not prevent PCA/similarity maps or invalidate the spatial run. Test mixed available/unavailable layers and all-unavailable in Task 2.
- Parallel rendering must stay bounded, produce deterministic artifact/manifest order, and isolate a failed image/layer from other work. Test under `--cpus 1` and multiple CPU workers in Task 2.

---

## File Map

- Modify `src/otuformer/cli/extract.py` — add options, help panels, mode validation, logging and dispatch only.
- Add `src/otuformer/embedding/similarity.py` — all-pairs cosine matrix and deterministic heatmap ordering/rendering helpers.
- Add `src/otuformer/spatial/visualization.py` — per-image PCA, patch similarity, optional attention rendering and mask-to-grid visualization support; reuse existing readers/geometry rather than duplicating extraction.
- Modify `src/otuformer/spatial/extractor.py` and/or spatial reader entry points only where necessary to expose requested feature/attention/geometry records to visualization.
- Tests: `tests/test_extract_similarity.py`, `tests/test_spatial_visualization.py`, `tests/test_spatial_cli.py`, and `tests/test_cli_schema.py` (follow existing nearby conventions; keep tests grouped with the owning module if repository structure dictates).
- Modify bilingual manuals `docs/commands/extract.md` and `docs/commands/extract.cn.md` — generated-help-matching option reference, mode table, examples and interpretation notes.
- Modify `skills/otuformer-workflow/SKILL.md` and only the relevant reference/schema-generation sources if tests show the workflow skill contains extract-specific cards or mode guidance that must be updated. The runtime schema script should derive flags from CLI; do not duplicate a static flag list unnecessarily.

## Task 1: Global Similarity Matrix and Heatmap

**Files:**
- Create: `src/otuformer/embedding/similarity.py`
- Modify: `src/otuformer/cli/extract.py` (embedding evaluation/visualization options and dispatch)
- Test: `tests/test_extract_similarity.py`, `tests/test_extract_data_cli.py`, `tests/test_cli_schema.py`
- Docs: `docs/commands/extract.md`, `docs/commands/extract.cn.md`

**Interfaces:**
- Consumes: the finalized image-level embedding DataFrame after writing/validation, with one stable `id` and numeric `dim_*` columns per row.
- Produces: `compute_cosine_similarity(frame) -> (ids, matrix)` where `ids` preserve frame order and matrix is finite, symmetric, and includes the diagonal; `write_similarity_outputs(...)` writes ID-addressed matrix data and heatmap plus metadata.

- [ ] Add tests for known cosine values, symmetry, self-similarity, invalid/zero-norm rows, and stable ID/order preservation. Assert that matrix axes exactly match final `embeddings.csv` IDs. With an invalid/unavailable/non-finite/zero-norm selected vector, assert embedding extraction and `embeddings.csv` remain successful, no partial matrix/heatmap is published, and run provenance records similarity as unavailable with a reason.
- [ ] Add a test that exceeding the configured supported sample/resource bound marks similarity unavailable before dense matrix allocation; retain successful embeddings and record selected count, limit and reason. Choose and document the numeric default and whether the bound governs N² values, bytes, or both, based on an explicit conservative memory budget.
- [ ] Add heatmap tests for default input order and opt-in deterministic hierarchical leaf order using cosine distance; assert output order metadata is saved and no label-driven reorder occurs. Include identical vectors and symmetric/tied cosine distances, and pin stable tie behavior (stable input-ID ordering within unresolved tied subtrees) across repeated runs. Test configurable display-cap boundary (default 200) and one-over-cap: render the full ordered set at/below the cap; above it skip the heatmap and record count, cap and reason without selecting a subset.
- [ ] Implement a bounded all-pairs matrix calculation using row normalization and matrix multiplication; validate finite nonzero vectors before allocation.
- [ ] Add CLI controls in the existing **Embedding evaluation and visualization** help panel: heatmap reorder mode (`input` default, `hierarchical` opt-in), configurable heatmap image cap (default `200`), and the explicit supported matrix sample/resource bound. The all-pairs matrix and eligible heatmap are generated by default as approved; do not add a disable flag, second selection input, or top-k option. *(Superseded 2026-11-29: the matrix is opt-in; `--similarity-max-images` defaults to `0` and a positive value enables it with the bound. See Post-review decisions.)*
- [ ] Wire outputs to embedding mode only. Keep spatial mode rejection/ignore behavior explicit and validate conflicting options before output-directory mutation.
- [ ] Integrate the matrix and heatmap as auxiliary products in the existing embedding publication flow: write each to staging, promote only complete products, register every promoted path in the created-file cleanup set, and include each written product in `run_provenance.json` artifacts. On auxiliary failure, remove its staged/promoted partial files, retain valid `embeddings.csv`, mark the affected product unavailable with a reason, and let the embedding run complete under the established record contract. Do not fail a valid embedding extraction solely because similarity cannot be computed or rendered.
- [ ] Add success-path assertions for artifact inventory/path/hash and failure-injection tests for matrix-write, heatmap-render, and promotion failures; assert valid `embeddings.csv` remains published, partial auxiliary files are removed, provenance marks the affected product unavailable, and no artifact record lists absent files.
- [ ] Document files, matrix semantics, resource bound, the `--label-csv` selection behavior, and the distinction from downstream `retrieve` in both command manuals.
- [ ] Run focused tests: `pytest tests/test_extract_similarity.py tests/test_extract_data_cli.py tests/test_cli_schema.py -q`.
- [ ] After the task passes review and focused verification, stage only its explicit changed paths and create one local Conventional Commit for this task. Do not include later corrections without separate approval.

## Task 2: Spatial Maps, Query Coordinates, and COCO Masks

**Files:**
- Create: `src/otuformer/spatial/visualization.py`
- Modify: `src/otuformer/cli/extract.py`, spatial extraction/read orchestration modules only as required
- Test: `tests/test_spatial_visualization.py`, `tests/test_spatial_geometry.py`, `tests/test_spatial_annotations.py`, `tests/test_spatial_cli.py`
- Docs: `docs/commands/extract.md`, `docs/commands/extract.cn.md`

**Interfaces:**
- Consumes: a spatial reader/image extraction result containing stable image ID, HWC patch grid per selected layer, declared norm/layer identity, source-to-view geometry, valid support and original image dimensions; optional coordinate CSV and COCO instances source.
- Produces: per-image/per-layer PCA RGB and query-patch cosine maps, optional CLS-to-patch attention figures/status records, optional mask overlays/region display, and a visualization manifest that records requested/resolved settings, effective `--cpus` policy, and per-product availability in deterministic ID/layer order.

- [ ] Add failing tests for per-image PCA RGB scaling using independent per-component min-max scaling to `[0,1]`; assert a constant component maps to finite `0.5` values in its RGB channel. Include too-few-patch/degenerate cases and assert no PCA fit is changed by a mask.
- [ ] Add failing tests for the coordinate CSV contract `image,x,y` (at most one row per selected image), missing/duplicate/invalid coordinates, asymmetric crop/pad mapping, patch-grid selection, and an out-of-view point; use synthetic geometry with a distinctive marker. Assert the visualization manifest records each image's coordinate status, original coordinate when valid, and resolved patch row/column on success, without copying the whole coordinate CSV.
- [ ] Add failing tests for COCO polygon/RLE default selection, explicit bbox selection, category filtering and all-instance union; assert bbox is not used as a fallback.
- [ ] Add failing tests distinguishing no matching annotation, source dimension mismatch, invalid/out-of-bounds segmentation, and valid mask with empty mapped grid support. Assert geometry-aware mapping handles crop/pad and does not stretch masks to grid size.
- [ ] Add an asymmetric polygon/RLE fixture spanning both crop-discarded and padded regions; assert the exact expected patch-grid support under the declared lattice/sampling rule. Assert empty mapped support is reported and never applied as an all-false filter that hides the full feature map.
- [ ] Add failing tests for optional CLS-to-patch attention: heads averaged, per-layer shape, available/unavailable mixed layers, and all requested layers unavailable while other maps still complete. For saved spatial reads, test that PCA/cosine can run from stored features and attention reports unavailable unless the product actually stores weights.
- [ ] Implement pure numeric/rendering helpers using the project's current spatial grid and geometry contracts. Do not import CLI orchestration into core spatial code.
- [ ] Add `--cpus` to extract's **Runtime and reproducibility** panel with default `12`, following pretrain/finetune. For positive values, set PyTorch CPU threads and use at most that many bounded per-image/layer visualization workers; for `<=0`, leave PyTorch threads unchanged and use one visualization worker. Each job includes feature postprocessing, required COCO polygon/RLE/bbox decoding, mask-to-grid mapping, overlay/filter composition, and figure rendering. Do not parallelize inference. Keep at most the worker limit in flight, bounding retained grids, decoded masks and rendered figures; do not retain an unbounded decoded-mask cache. Assemble output/provenance in deterministic input-ID/layer order.
- [ ] Test `--cpus <= 0` as one visualization worker with PyTorch thread count unchanged, and test `--cpus 1` plus a multi-worker case for identical ordered outputs. Inject one COCO decode or render error for one image/layer and assert other jobs complete and the error is recorded.
- [ ] Expose spatial visualization switches and arguments in a **Spatial visualization** Rich help panel: PCA map toggle, query similarity toggle + coordinate CSV path, attention toggle, optional COCO source/category/mask geometry choice, and overlay/region display choice. Reuse `--cpus` in the existing **Runtime and reproducibility** panel; do not duplicate it in the spatial panel. Exact option names should be selected once, consistently kebab-case, and documented. Keep these spatial visualizations opt-in so the existing spatial extraction/read defaults and costs remain unchanged; query maps also require the coordinate CSV. COCO annotation overlays/filters are opt-in and require an annotation source.
- [ ] Support spatial image extraction and `--spatial-input` artifact reads for PCA/cosine where grids and geometry exist. Attention requires model-exposed weights and is reported unavailable on read unless persisted weights exist. Keep global embedding similarity out of spatial mode.
- [ ] Write visualization provenance and per-map availability/errors without invalidating the source spatial product or masking other map types.
- [ ] Run focused tests: `pytest tests/test_spatial_visualization.py tests/test_spatial_geometry.py tests/test_spatial_annotations.py tests/test_spatial_cli.py -q`.
- [ ] After the task passes review and focused verification, stage only its explicit changed paths and create one local Conventional Commit for this task. Do not include later corrections without separate approval.

## Task 3: CLI Help, Workflow Skill, and End-to-End Contract

**Files:**
- Modify: `src/otuformer/cli/extract.py` only as needed after task integrations
- Modify: `docs/commands/extract.md`, `docs/commands/extract.cn.md`
- Modify: `skills/otuformer-workflow/SKILL.md` and associated reference only if extract mode guidance is incomplete
- Test: `tests/test_cli_schema.py`, `tests/test_cli_smoke.py`, `tests/test_spatial_cli.py`, focused fixture/smoke tests

**Interfaces:**
- Consumes: Task 1 and Task 2 CLI options and output contracts.
- Produces: accurate `otuformer extract --help`, bilingual command docs and workflow guidance that show each new option in its matching panel and explain mode applicability.

- [ ] Add CLI schema/help assertions for exact option names, panel placement, defaults, choices and mode conflicts, including `--cpus` in Runtime and reproducibility (default 12), default-on global all-pairs products and opt-in spatial visualizations.
- [ ] Update bilingual manuals so global options are under embedding evaluation/visualization, spatial options under spatial visualization/storage, and `--cpus` under Runtime and reproducibility; add examples for separate embedding and spatial runs using the same image selection/checkpoint, and a saved spatial read example.
- [ ] Update workflow skill guidance to explain separate output modes, available new diagnostics, required coordinate CSV/COCO inputs, and non-interpretive limits. Do not hard-code defaults that conflict with runtime schema; preserve approval-before-analysis behavior.
- [ ] Add a small end-to-end fixture test covering: embedding CSV -> matrix + heatmap; spatial grid -> PCA + coordinate similarity; optional mask overlay; attention unavailable status; stable ID alignment.
- [ ] Run focused verification for the changed command/docs/skill contracts, including `pytest tests/test_cli_schema.py tests/test_cli_smoke.py tests/test_extract_similarity.py tests/test_spatial_visualization.py tests/test_spatial_cli.py -q` and the repository's bilingual command-doc pairing/structure test.
- [ ] Inspect `otuformer extract --help` and confirm all added options appear in the intended Rich help panel.
- [ ] After the task passes review and focused verification, stage only its explicit changed paths and create one local Conventional Commit for this task. Do not include later corrections without separate approval.

## Plan Self-Review

- Spec coverage: output-mode boundaries and stable-ID alignment (Tasks 1, 2, 3); matrix values/order/reorder/resource bound (Task 1); per-image PCA, query coordinate mapping and layer behavior (Task 2); attention availability semantics (Task 2); COCO sources, union/category behavior and geometry outcomes (Task 2); compatibility/provenance and bilingual docs/workflow (Task 3).
- Geometry risk is pinned by asymmetric synthetic crop/pad tests, not only output-shape assertions.
- Matrix resource bound and remaining option spellings/defaults are implementation choices to record in tests/docs when selected. The heatmap cap defaults to 200 and is user-configurable; coordinate CSV columns are fixed as `image,x,y`; CPU rendering reuses the existing `--cpus` contract.
- This plan does not itself authorize execution or commits. Only a separate explicit approval to execute this plan activates the one-local-commit-per-completed-task authorization above.

## Post-review decisions (2026-11-29)

Approved after the whole-branch review; each has a focused test:

- Matrix output is `similarity_matrix.csv` + `similarity_matrix.npy`; `similarity_ids.csv` is removed (the CSV carries the stable axes). Both files keep `embeddings.csv` row order, and provenance records shape plus observed min/max/mean.
- `--cpus` applies to PyTorch/MKL threads in embedding and spatial modes and bounds spatial visualization workers; the value is logged in every mode (previously silent for embedding).
- The spatial storage, evaluation and visualization options share one help panel, `Spatial output and diagnostics`, placed after `Embedding evaluation and visualization`.
- Spatial plus `--similarity-*` is rejected by the shared `validate_extract_mode_options`, not only by the CLI callback.
- `--spatial-masks` annotates query and attention maps too, each map entry records `mask_status`, and a failed visualization removes its own files.
- Mask value sets come from `otuformer.constants`; heatmap metadata records average linkage over `1 - cosine similarity`.
- (2026-11-29, operator) Similarity diagnostics are opt-in: `--similarity-max-images` defaults to `0` (disabled), a positive value enables the matrix and heatmap and sets the bound, a disabled run records `not_requested` and writes no similarity files, and the heatmap options require a positive value. This supersedes Task 1's "generated by default; do not add a disable flag" step.
- (2026-11-29, operator) Spatial phases report `tqdm` progress (features, evaluation views, diagnostics, map rendering) through the run logger; the log keeps only non-progress lines.
- (2026-11-29, operator) Spatial visualization additions: `--spatial-map-space source|view|both` (source default, warped through the recorded geometry onto the original-image canvas); checkpoint CLS attention capture (heads averaged, verified against the block's CLS output) with ONNX/read unavailable; a `tqdm` rendering progress bar; case-insensitive mask category matching with available names reported.
- (2026-11-29, operator) A checkpoint-only `--dump-model-structure` run is a structure report (no images, no inference, log plus `model_layers.txt`); with images it still continues extraction. This supersedes the spatial design's "not a new image-free/list-only mode" line.
