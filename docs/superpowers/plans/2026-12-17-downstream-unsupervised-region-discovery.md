# Downstream Unsupervised Feature and Region Discovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add frozen-feature patch clustering and Part-DINO-style region discovery under one `otuformer downstream segment regions` command, with optional cross-image prototypes, truth evaluation, and shared lossless COCO instances exports for semantic, discover, and region predictions.

**Architecture:** Keep the new workflow in `otuformer.downstream.segment.region_discovery`. Reuse the current segment feature source, geometry/support rules, `PredictionWriter`, logging lifecycle, COCO annotation reader, and spatial-fusion fixed aggregation components. Add one task-independent COCO serializer in `data/coco_export.py` and task-specific adapters in `downstream/segment/coco_exports.py`. Do not add a training loop, a new task framework, SAM3/TokenCut discovery, or a new dependency.

**Tech Stack:** Existing Python >=3.11, PyTorch, NumPy, SciPy, scikit-learn, Pillow, Typer, pytest and the existing optional `annotations` (`pycocotools`) dependency. No new runtime dependency.

**Spec:** [Downstream Unsupervised Feature and Region Discovery Design](../specs/2026-12-17-downstream-unsupervised-region-discovery-design.md). Read it with the master design and the normative owners linked below before execution.

**Status (2026-12-18):**
- **Implementation and focused verification:** Tasks 1–12 plus the operator-requested follow-ups (polygon compatibility exports, shared region inspection exports, CLI help ordering, relative-root fix, progress, original-resolution defaults, in-place `--resume`, Part-DINO-only labels and foreground/truth diagnostics) are implemented and focused-verified.
- **Commit state:** Tasks 1–10 are committed (`f77b72c` … `d494c45`). On 2026-12-18 the operator explicitly approved committing the reviewed Task 11/12 follow-up change set locally and pushing it to GitHub; those changes are included in this commit and push.
- **Operator acceptance:** Commit/push authorization was granted on 2026-12-18. Final scientific/implementation acceptance remains separate from this operational approval; no tag, release, or package-version change is authorized.

## Commit and Approval Policy

- Plan approval alone does not authorize implementation or commits. Once the operator separately authorizes execution and task-scoped commits, complete each task in order, run its focused verification, and create exactly one task-sized Conventional Commit containing only that task's listed paths. If a task's verification fails, do not commit it; report the blocker.
- Do not combine multiple tasks in one commit. Task-scoped commits do not authorize pushing, tagging, releasing, or changing the package version; those actions still require separate explicit operator authorization.
- After Task 10 is complete, task-scoped commit authorization ends. Any subsequent revision—including review follow-up fixes, cleanup, documentation corrections, or further implementation changes—must not be committed until the operator explicitly approves that post-completion commit.

## Global Constraints

- Command spelling is `otuformer downstream segment regions`. One invocation performs the selected operation; do not add `train`, `predict`, or `evaluate` subcommands.
- Methods are `patch` and `part-dino`; default `K=8`, explicitly overridable, never inferred from truth. Default mode is single-image/local clustering; cross-image mode requires an explicit reference CSV; `--prototypes` loads an explicit saved artifact and never auto-reuses an output directory. Default random seed is 42 and default absolute reference count is `n_reference=6000`; fewer available rows are used and recorded.
- Patch descriptors are L2-normalized before K-means and cosine assignment. For `part-dino`, bilinearly resample to the working resolution and L2-normalize each per-pixel descriptor once before absorption/cap/pooling; absorption/cap compare unnormalized area-weighted means of those normalized pixels; after final region labels, L2-normalize region means before K-means/assignment and L2-normalize fitted centers. Apply the reference `999` atomic-region safeguard only in the prototype-fit phase; query assignment uses uncapped absorbed regions, matching the reference query path.
- Part-DINO reference alignment is the paper's structure-only RAMP path and the repository's global-prototype configuration (`alpha=0.0`, `skip_gradient_merge=True`): four orientations, RAMP width 5 px, seed distance 2 px, small-region threshold 10 px in model-view pixels, forward/inverse rotation border conventions and entry-time plateau watershed ties pinned in tests. Do not add DINO-gradient edge fusion, gradient hierarchy merge, CLS category routing, SAM3, or TokenCut. Original-resolution region generation uses the 5/2/10 defaults when explicit pixel parameters are omitted; Part-DINO-only options are labeled in help and manuals.
- Foreground rules: alpha > 0 from online original RGBA only; COCO non-crowd instance union with optional selected categories and oracle provenance; `full_image` only for patch mode. `--spatial-input` rejects alpha foreground. Empty foreground support fails preflight. Foreground membership is not a cluster label.
- Prediction support is geometric original-canvas support. Supported pixels outside supplied foreground, or outside an eligible patch, receive reserved background label 0; unsupported pixels are fill 0 with support=false. Categorical labels use nearest-neighbor mapping and are never interpolated.
- Features use the current segment feature contract, selectors, branch/norm, input geometry and compatible current spatial products. First implementation accepts fixed single-stage aggregation only: single-source `per-layer`, or multi-source `mean`/`concat`. Reject `weighted-sum`, `same-grid`, and `multi-scale` with an unsupported message; never train or fabricate fusion weights. Bind the exact resolved `SpatialFusionRecipe` and output width in prototype metadata and compatibility checks; same source identity with different aggregation is incompatible.
- COCO export is additive and default for `segment semantic predict`, `segment discover` prediction runs, and `segment regions`: `--coco-representation merged|components|both` defaults to `both`; default `--coco-mask-format rle` writes separate `coco_instances.merged.json` and `coco_instances.components.json` compressed-RLE files and never polygonizes authoritative masks. Explicit `--coco-mask-format polygon|both` may additionally publish deterministic pixel-edge polygon compatibility JSON under the Task 11 contract; polygons fill interior holes deterministically and record fidelity metadata while RLE remains the exact authoritative copy. Keep existing masks, tables, manifests and numerical semantics unchanged.
- Evaluation is optional in the same command or offline through `--predictions`; never fit prototypes or choose K from truth. Reuse annotation completeness, void, crowd, conflict, support-coverage and `confirmed_empty` rules. Undefined metrics follow the Gate A decision table and are unavailable, not zero. Local pooled metrics use composite `(image_key, local_label)` identities; matched metrics use image-stratified Hungarian denominators.
- Follow the normative owners: [testing policy](../specs/2026-11-07-development-testing-policy.md), [CLI output and logging](../specs/2026-12-10-cli-output-and-run-logging-design.md), [artifact/table contracts](../specs/2026-12-10-artifact-and-table-contracts-design.md), [documentation conventions](../specs/2026-09-29-otuformer-documentation-conventions-design.md), [workflow Skill](../specs/2026-09-30-otuformer-workflow-skill-design.md), [spatial fusion](../specs/2026-12-16-reusable-spatial-feature-fusion-design.md), and [spatial geometry](../specs/2026-11-12-spatial-geometry-features-design.md). Online region prediction runs support in-place `--resume` through the shared `.batch-resume` journal and reject `--overwrite`; offline evaluation requires a separate output directory.
- Development docs are English-only. Affected user command manuals are bilingual (`docs/commands/downstream-segment.md` and `.cn.md`). Update the workflow Skill and tests when runtime behavior changes.
- Focused tests are selected by file/node ID under the testing policy. Do not claim full-suite, accelerator, large-data, performance or scientific acceptance without running and reporting it. Do not commit, push, release, or change the version unless the operator explicitly authorizes it.

## Review Focus

1. **Reference-normalization mismatch:** the paper writes the average of normalized pixel features while the reference implementation normalizes region means and fitted centers again. A double-normalization or merge-order bug changes prototypes and labels; Tasks 5–7 pin the exact sufficient-statistics and assignment behavior.
2. **Geometry and support confusion:** foreground masks, geometric prediction support, padded model views, background label 0, and unsupported pixels are different things. A crop/pad or original-resolution run can silently label padding or drop boundary foreground; Tasks 4, 7 and 8 pin nearest categorical mapping, support and coverage.
3. **Prototype/source compatibility:** loading prototypes with an omitted option must inherit the artifact, while explicit conflicts and same-width wrong-checkpoint or wrong-region-parameter inputs must fail before mutation; Tasks 3, 6, 7 and 9 pin these boundaries.
4. **Truth-completeness and evaluation arithmetic:** partial/unknown annotations, known background, crowd/void/conflict pixels, local composite IDs, unmatched Hungarian slots and missing prediction support can silently change denominators; Task 8 pins the exact scopes, counts and unavailable cases.
5. **Additive COCO publication:** default COCO files must not alter existing predictions, duplicate connected components as objects, lose candidate overlap/identity, or publish a complete manifest after an export failure; Tasks 1, 2, 7 and 9 pin deterministic output and failure ordering.

## Artifact Gate A: COCO exports, region products, prototypes and evaluation tables

**Status: APPROVED by operator on 2026-12-18, and amended by operator on 2026-12-18 for Task 11 optional polygon compatibility exports and Task 12 inspection outputs — runtime tasks that change or publish artifacts (Tasks 2, 6, 7, 8, 9, 11 and 12) are authorized under this Gate A. Existing behavior and artifact contracts remain unchanged except for the additive changes specified here; this is authorization to implement, not operator acceptance of the implemented result. The operator granted explicit approval on 2026-12-18 to commit the reviewed change set locally and push it to GitHub; final acceptance remains separate and no tag, release, or version change is authorized.**

### Producers, paths and formats

| Before | After | Confirmed in-repository readers/consumers | Decision |
|---|---|---|---|
| `semantic predict` / `discover` prediction products: existing masks, support JSON, `regions/*.json`, `objects.csv`, `per_image.csv`, `prediction_manifest.json` | Same files and meanings; add root `coco_instances.merged.json` and/or `coco_instances.components.json`, additive `coco_exports` object in `prediction_manifest.json`, and authenticated publication entries | `artifacts.open_predictions`, `recovery.publish`, `batch_resume` journal, `runtime` prediction/offline evaluation, existing segment tests and CLI readers | **Accept additive change** with operator approval. Preserve all existing keys/values and numerical predictions. Existing readers tolerate a missing `coco_exports` key for historical products; new products validate present COCO paths/hashes on open. External readers that reject unknown manifest keys must ignore `coco_exports`; uncertainty is recorded, not assumed compatible. |
| No COCO instance file for semantic/discover/regions | New COCO files with standard `info`, `images`, `annotations`, `categories`; deterministic IDs/order; compressed RLE masks; standard bbox/area; documented extension fields | New `data/coco_export.py` readers/tests and new command docs; no pre-existing in-repository COCO consumer for these products | **Accept new additive files**. No existing file is replaced. |
| No region prediction product | New `regions` product using the current `PredictionWriter` layout (`prediction_manifest.json`, `labels/*.png`, `labels/*.support.json`, `regions/*.json`, `objects.csv`, `per_image.csv`, `class_map.json`) plus `coco_instances.*.json`; `prototypes.npz` only in cross-image fit mode; evaluation files in `evaluation/` or the offline output root | New `region_discovery` runtime, `open_predictions`, new tests and docs | **Accept new artifact family**. No migration of existing files. |
| No prototype artifact | New `prototypes.npz`: exactly `centers` float32 `[K,D]` normalized rows and `metadata` UTF-8 JSON with exact keys `{format, method, k, descriptor, feature_identity, aggregation_recipe, output_width, region_resolution, region_params, foreground_policy, reference, implementation}`; `aggregation_recipe` is the exact `SpatialFusionRecipe.to_json()` object and `output_width` is its positive integer fused width; `format="segment-region-prototypes"`; no pickle | Task 6 loader, Task 7 runtime, new tests | **Accept new artifact**; same source feature identity with a different aggregation recipe/output width is incompatible; no compatibility with unknown arrays/fields. |
| No region evaluation tables | New `evaluation/metrics.csv`, `evaluation/per_image.csv`, `evaluation/per_class.csv`, `evaluation/evaluation_provenance.json` (offline mode writes them at the output root) with the exact schemas below | New region evaluation and docs | **Accept new tables** with fixed columns/order/missing values. |

### External consumer uncertainty decision (2026-12-18)

- **Disposition:** **Accept with documented mitigation and defer external-tool verification.** The additive root `coco_instances.*.json` files and manifest `coco_exports` key are approved for in-repository products; external annotation tools/scripts are not assumed compatible or tested.
- **Recorded uncertainty:** external readers that enumerate every root JSON file may now see additional COCO files; external manifest readers that reject unknown keys may fail on `coco_exports`; polygon compatibility JSON is not a native LabelMe format and still needs conversion; external tools may ignore OTU-Former extension fields/category IDs outside contiguous ranges.
- **Mitigation in this delivery:** existing files/semantics are unchanged and default COCO output remains compressed RLE; `open_predictions`, recovery receipts and resume validation authenticate every listed export; historical manifests without `coco_exports` remain readable; bilingual manuals document exact filenames/keys, polygon-hole fidelity metadata, LabelMe conversion limits and the separation of `--coco-foreground` from `--coco-instances`.
- **Evidence boundary:** external annotation-tool ecosystem compatibility, full project suite, accelerator/real-data scientific quality and large-image rendering performance are unverified and remain deferred; revisit this decision before any external tool integration is promised.

### Exact COCO contract

- `--coco-representation merged|components|both` is accepted by `semantic predict`, `discover` prediction runs, and `regions`; default is `both`. `both` writes exactly `coco_instances.merged.json` and `coco_instances.components.json`. `merged` or `components` writes only the corresponding file. Offline evaluation leaves are not producers and reject an explicit COCO representation option.
- `prediction_manifest.json` gains:
  ```json
  "coco_exports": {
    "representation": "both",
    "exports": {
      "merged": {"path": "coco_instances.merged.json", "sha256": "...", "annotation_count": 1, "category_count": 1},
      "components": {"path": "coco_instances.components.json", "sha256": "...", "annotation_count": 1, "category_count": 1}
    }
  }
  ```
  The object is optional only when reading historical products. New products always include the selected exports and hashes. `open_predictions` validates every listed export path is relative/contained, exists and matches its digest; missing/tampered COCO files fail product opening. `recovery.publish` adds every listed COCO file and digest to the publication receipt (`final.json`); `preflight_resume` checks the managed COCO paths. A generic `batch_resume` path-allowlist change is required only if its journal validation rejects these root files; tests must prove the existing generic journal accepts them or update it in the same task.
- COCO `info` includes `"otuformer": {"format": "otuformer-coco-instances", "task": "...", "representation": "...", "support_manifest": "prediction_manifest.json"}`. Per-image support remains the existing verified `support_path` referenced by the manifest/images; support=0 means unavailable/ignored, support=1 means background/foreground is meaningful.
- Semantic categories preserve the existing class map names/IDs; `merged` is one annotation per image/category, `components` uses the prediction's resolved `--connectivity` and existing connected-region records. Semantic AP is not implied.
- Discover categories use one `foreground-candidate` category. `merged` is one annotation per original candidate, preserving candidate ID, score, score basis and overlap; it is not a union. `components` splits each candidate using 8-connectivity and carries `candidate_id` plus `component_id`.
- Regions categories use stable `cluster-0001` ... `cluster-000K` names in cross-image mode; single-image mode uses one `discovered-region` category and an extension `image_local_cluster_id`. `merged` is one annotation per image/cluster union; `components` uses 8-connectivity. Background label 0 is not exported. Region class-map `source_ids` are the contiguous cluster indices `1..K` (generic cluster identities, not COCO semantic categories).
- Region object/COCO scores are the mean assignment cosine mapped to the existing product range by `score = clip((mean_cosine + 1) / 2, 0, 1)`; `score_basis` is exactly `"mean_cosine_similarity_shifted_0_1"`. This preserves ordering and permits negative cosine values without changing `PredictionProduct.read`'s `[0,1]` contract; it is not a calibrated probability.
- Annotation IDs are contiguous in image-order then category/region order; image IDs follow `requested_keys` order; JSON is deterministic UTF-8. Validation rejects duplicate IDs, unknown references, non-finite/out-of-range scores, invalid RLE size/shape, non-binary masks, inconsistent bbox/area, and polygonization of authoritative masks.

### Partial-product and failure behavior

- Prediction finalization writes `status="complete"` only when every requested row succeeds and `status="partial"` when any requested row fails or is missing. COCO exports include successful rows only in both cases; `coco_exports` is still listed and authenticated for a partial product. A COCO export failure during `finalize` prevents any manifest from being written; per-image files may remain unverified and the command exits nonzero. Offline evaluation rejects a partial prediction product. Same-run evaluation runs only after a complete prediction product; if prediction finalization is partial, evaluation is skipped and the command outcome is partial/nonzero.

### Exact region evaluation table contract

- `metrics.csv`: header exactly `scope,metric,value,valid_images,eligible_pixels,status,reason`; row order is `scope` in `pooled,macro` and, within each scope, `metric` in `nmi,ari,ami,purity,matched_miou,matched_mdice` (12 rows). `value` is empty when unavailable; `status` is `ok`, `unavailable`, or `incomplete`; `reason` is empty for `ok` and a stable code otherwise. Unavailable values are never zero. `eligible_pixels` is the sum of eligible pixels in the contributing images for that scope.
- `per_image.csv`: header exactly `image_key,status,truth_scope,eligible_pixels,covered_pixels,missing_pixels,truth_class_count,predicted_label_count,nmi,ari,ami,purity,matched_miou,matched_mdice,reason`; rows follow the truth selection order. `status` is `ok`, `unavailable`, `incomplete_coverage`, `missing_prediction`, or `error`; `truth_scope` is `complete`, `annotated_only`, `empty_complete`, or `none`; undefined metric cells are empty. For row status `ok`, `reason` is empty if all six metrics are defined or contains deterministic `;`-joined metric-unavailability codes from the table below; for row-level failures it is the single row-level code.
- `per_class.csv`: header exactly `truth_class,support_pixels,valid_images,complete_images,annotated_only_images`; rows follow selected truth category order, with `background` last only when known background is included. Counts are integers; absent classes have zero counts.
- `evaluation_provenance.json`: top-level keys exactly `format,status,reason,truth_data,coco_instances,categories,assume_annotations_complete,row_scopes,prediction_manifest_sha256,prediction_task,prediction_mode,in_reference_keys,support_rule_version,metric_status,coverage`. `format` is `segment-region-evaluation`; `status` is `complete|partial|failed`; `truth_data` and `coco_instances` are `{path,sha256}` objects; `row_scopes` maps each evaluated image key to its truth scope; `metric_status` maps `pooled`/`macro` to `{status,reason}`; `coverage` has `{requested_images,eligible_pixels,covered_pixels,missing_pixels}`. Missing coverage makes `status="partial"`, pooled/macro metrics unavailable/incomplete, and the command exit nonzero without shrinking denominators.

### Metric availability decision table and reason codes

Let `N` be valid eligible pixels in the applicable scope, `T` the number of truth classes present (including known background only when known), and `P` the number of predicted labels present (including background 0 only when present). Apply this table identically to per-image, pooled and macro calculation; do not inherit image-embedding evaluator guards.

| Condition | NMI / ARI / AMI | Purity | matched IoU / Dice | Row/macro behavior |
|---|---|---|---|---|
| Row-level `error`, `missing_prediction`, or `incomplete_coverage` | unavailable | unavailable | unavailable | That image is excluded from macro; pooled/macro status becomes `incomplete`, whole command nonzero |
| `N == 0` | unavailable (`no_valid_pixels`) | unavailable (`no_valid_pixels`) | unavailable (`no_valid_pixels`) | Per-image status `unavailable`; no macro contribution |
| `N > 0` and `N < 2` | unavailable (`few_pixels`) | available | available | Per-image `ok` with `few_pixels` for clustering cells; clustering excluded from macro |
| `N >= 2`, `T < 2` | unavailable (`single_truth_class`) | available | available | Clustering unavailable; purity/matched may contribute to macro |
| `N >= 2`, `P < 2` | unavailable (`single_predicted_label`) | available | available | Clustering unavailable; purity/matched may contribute to macro |
| `N >= 2`, `T >= 2`, `P >= 2` | available | available | available | All six metrics defined |

- `Purity` and `matched_miou`/`matched_mdice` are defined whenever `N > 0`; `matched_miou`/`matched_mdice` use the image-stratified Hungarian denominator even when `T` or `P` is one. Empty-truth confirmed-empty images therefore have `T=1` background if known, purity/matched defined, and NMI/ARI/AMI unavailable with `single_truth_class`; empty pools have `N=0` and all metrics unavailable.
- For `metrics.csv`, `pooled` uses the pooled `N/T/P` condition; `macro` averages only images where that metric has a defined value. `valid_images` is the contributor count (0 produces `status="unavailable"`, reason `no_defined_images`), and `eligible_pixels` is the sum of eligible pixels over those contributors. If any required image is row-level incomplete, pooled and macro rows remain present with `status="incomplete"`, empty `value`, and the highest-priority row reason (`error` > `missing_prediction` > `incomplete_coverage`).
- Metric-level unavailability reason priority is `no_valid_pixels` > `few_pixels` > `single_truth_class` > `single_predicted_label`; per-image `reason` uses the ordered `;`-joined set of applicable codes. `metrics.csv` uses `status` in `ok|unavailable|incomplete` and empty `value` for every non-`ok` case.

## File map and implementation boundaries

| Files | Responsibility |
|---|---|
| Create `src/otuformer/data/coco_export.py` | Task-independent RLE/document builder, validation and atomic COCO JSON writer |
| Create `src/otuformer/downstream/segment/coco_exports.py` | Semantic/discover/region task adapters and manifest export metadata |
| Modify `src/otuformer/downstream/segment/artifacts.py`, `prediction.py`, `runtime.py`, `recovery.py` | Optional `coco_exports` publication/authentication in the existing prediction lifecycle; allow `task="regions"` and read historical manifests without COCO; verify COCO hashes in publication and product opening |
| Create `src/otuformer/downstream/segment/region_discovery/__init__.py` | Internal package boundary |
| Create `.../region_discovery/inputs.py` | Request resolution, option combinations, source/row selection, reference sampling |
| Create `.../region_discovery/masks.py` | Alpha/COCO foreground providers and provenance |
| Create `.../region_discovery/geometry.py` | Working-view RGB/geometry mapping, patch centers, categorical projection, geometric support, normalized feature-band iteration |
| Create `.../region_discovery/part_dino.py` | Project-owned reference-aligned RAMP, foreground-only entry-time priority-flood watershed, small-region absorption, fit-phase 999 cap and streaming region pooling |
| Create `.../region_discovery/clustering.py` | Descriptor normalization, disk-backed descriptor pool, K-means, cosine assignment and prototype `.npz` artifacts |
| Create `.../region_discovery/artifacts.py` | Region `ImagePrediction` construction, shifted scores, cluster records and prototype/COCO publication |
| Create `.../region_discovery/runtime.py` | Region orchestration using existing segment lifecycle/logging and `PredictionWriter` |
| Create `.../region_discovery/evaluation.py` | Truth loader, support coverage, clustering/matched metrics and CSV/provenance publication |
| Modify `src/otuformer/downstream/segment/features.py` | Add `purpose="regions"` current feature-source route for ordered block selectors and compatible caches |
| Modify `src/otuformer/cli/downstream_segment.py` | `regions` command, options, help, schema discovery and `--coco-representation` on existing prediction leaves |
| Create tests under `tests/data/` and `tests/downstream/segment/region_discovery/`; modify existing segment/CLI/docs tests, including `test_segment_batch_resume.py` | Focused unit, real tiny integration, lifecycle, recovery, schema, bilingual docs and Skill gates |
| Update `docs/commands/downstream-segment.md` and `.cn.md`, affected README/help/Skill references | User-facing behavior and artifact interpretation only after runtime behavior exists |

Do not add a new training pipeline or move existing segment trainers. New interfaces below are internal package interfaces, not a promised stable Python API.

---

### Task 1: Shared lossless COCO instances serializer

**Files:**
- Create: `src/otuformer/data/coco_export.py`
- Test: `tests/data/test_coco_export.py`

**Interfaces:**
- Produces `encode_rle_mask(mask: np.ndarray) -> dict[str, Any]`, `build_coco_document(*, images: Sequence[Mapping[str, Any]], categories: Sequence[Mapping[str, Any]], annotations: Sequence[Mapping[str, Any]], info: Mapping[str, Any]) -> dict[str, Any]`, and `write_coco_document(path: Path, document: Mapping[str, Any]) -> dict[str, Any]`.
- Consumes existing `data.masks.require_pycocotools`; does not read prediction files or know semantic/discover/region task semantics.

- [x] **Step 1: Write failing serializer tests**

```python
def test_coco_document_round_trips_rle_without_polygons():
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:4, 2:7] = True
    rle = encode_rle_mask(mask)
    doc = build_coco_document(
        images=[{"id": 1, "file_name": "a.png", "width": 9, "height": 7}],
        categories=[{"id": 1, "name": "thing"}],
        annotations=[{
            "id": 1, "image_id": 1, "category_id": 1,
            "segmentation": rle, "bbox": [2, 1, 5, 3], "area": 15,
            "iscrowd": 0, "score": 0.75, "score_basis": "test",
        }],
        info={"source": "test"},
    )
    assert doc["annotations"][0]["segmentation"] == rle
    assert np.array_equal(decode_instance_mask(doc["annotations"][0], 9, 7).astype(bool), mask)
```

Also test deterministic ordering/bytes, atomic failure leaving no target, and rejection of duplicate IDs, unknown image/category references, invalid RLE dimensions, non-binary masks, negative/non-integer bbox, mismatched area, and non-finite score.

- [x] **Step 2: Run the focused test to confirm failure**

Run: `python -m pytest tests/data/test_coco_export.py -q`
Expected: FAIL because `coco_export` does not exist.

- [x] **Step 3: Implement the serializer and validator**

Use compressed RLE from the existing optional `pycocotools` helper. Validate standard COCO fields, keep extension fields, compute bbox/area from masks in the adapter rather than trusting callers, and write via a temporary file plus `os.replace`. Do not import CLI or model modules.

- [x] **Step 4: Run the focused test to verify pass**

Run: `python -m pytest tests/data/test_coco_export.py -q`
Expected: PASS; if `pycocotools` is unavailable, report the optional-dependency skip/failure rather than claiming pass.

- [x] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/data/coco_export.py tests/data/test_coco_export.py
git commit -m "feat: add lossless COCO instances serializer"
```

---

### Task 2: Shared COCO adapters for semantic and discover predictions

**Files:**
- Create: `src/otuformer/downstream/segment/coco_exports.py`
- Modify: `src/otuformer/downstream/segment/artifacts.py`, `src/otuformer/downstream/segment/prediction.py`, `src/otuformer/downstream/segment/runtime.py`, `src/otuformer/downstream/segment/recovery.py` (and `src/otuformer/downstream/batch_resume.py` only if the generic journal allowlist rejects root COCO files)
- Modify: `src/otuformer/cli/downstream_segment.py`
- Test: `tests/downstream/segment/test_coco_exports.py`; update `test_segment_cli.py`, `test_segment_prediction.py`, `test_segment_discovery.py`, `test_segment_artifacts.py`, `test_segment_batch_resume.py` where product finalization/publication assertions are exact.

**Interfaces:**
- Consumes `encode_rle_mask`, `build_coco_document`, `write_coco_document` from Task 1.
- Produces `publish_coco_exports(root: Path, *, task: str, manifest: Mapping[str, Any], representation: str) -> dict[str, Any]`.
- Extends `PredictionWriter.finalize(..., coco_representation: str = "both")`; manifest gains the Gate A `coco_exports` object only after files are written and hashed.

- [ ] **Step 1: Write failing adapter tests**

Test semantic `merged` (one per image/category), semantic `components` using resolved connectivity, discover `merged` preserving overlapping candidate masks and candidate IDs, discover `components` carrying candidate/component IDs, deterministic IDs/order, both separate files, and manifest hashes. Assert existing prediction masks, numerical labels and existing manifest keys are byte/value unchanged apart from the additive `coco_exports` object. Test that a historical manifest without `coco_exports` still opens offline, and that a COCO write exception prevents a complete manifest/publication receipt. Test that `open_predictions` rejects missing/tampered COCO files for new manifests, that `recovery.publish` includes the COCO files/digests in `.batch-resume/final.json`, that publication fails if a COCO file is altered, and that partial prediction products do not publish as complete.

```python
def test_discover_merged_preserves_candidate_identity_and_overlap(tmp_path):
    # Two retained candidates overlap; merged must emit two annotations, not a union.
    ...
    assert len(doc["annotations"]) == 2
    assert {a["candidate_id"] for a in doc["annotations"]} == {"candidate-0001", "candidate-0002"}
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/test_coco_exports.py -q`
Expected: FAIL because the adapters/finalization option are absent.

- [ ] **Step 3: Implement adapters and lifecycle integration**

Read only already-published labels/support/region records and manifest image order; never recompute model masks or alter numerical outputs. Add `--coco-representation` to `semantic predict` and `discover` prediction runs, reject it on offline evaluation, call the adapter before writing the manifest, and preserve historical product reading. Extend `open_predictions` to validate present `coco_exports` paths/hashes and `recovery.publish`/`preflight_resume` to authenticate and include those files in the publication receipt and managed-path checks. If the optional annotation dependency is missing, fail preflight with the existing actionable message.

- [ ] **Step 4: Run focused tests and affected existing segment tests**

Run:
`python -m pytest tests/data/test_coco_export.py tests/downstream/segment/test_coco_exports.py tests/downstream/segment/test_segment_cli.py tests/downstream/segment/test_segment_prediction.py tests/downstream/segment/test_segment_discovery.py tests/downstream/segment/test_segment_artifacts.py tests/downstream/segment/test_segment_batch_resume.py -q`
Expected: PASS with any unavailable optional-dependency tests reported explicitly.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/coco_exports.py \
  src/otuformer/downstream/segment/artifacts.py src/otuformer/downstream/segment/prediction.py \
  src/otuformer/downstream/segment/runtime.py src/otuformer/downstream/segment/recovery.py \
  src/otuformer/cli/downstream_segment.py \
  tests/downstream/segment/test_coco_exports.py \
  tests/downstream/segment/test_segment_cli.py tests/downstream/segment/test_segment_prediction.py \
  tests/downstream/segment/test_segment_discovery.py tests/downstream/segment/test_segment_artifacts.py \
  tests/downstream/segment/test_segment_batch_resume.py
git commit -m "feat: export COCO instances from segment predictions"
```

---

### Task 3: Region request, selection, source reuse and reference sampling

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/__init__.py`
- Create: `src/otuformer/downstream/segment/region_discovery/inputs.py`
- Modify: `src/otuformer/downstream/segment/features.py`
- Test: `tests/downstream/segment/region_discovery/test_region_inputs.py`, `tests/downstream/segment/test_segment_features.py`
- Support: `tests/downstream/segment/support/segment_regions.py`

**Interfaces:**
- Produces `RegionInputError(ValueError)` and immutable `RegionRequest`:
  ```python
  method: str | None              # patch | part-dino; None only when loading prototypes
  k: int | None                   # None only when loading prototypes
  seed: int
  out_dir: Path; overwrite: bool
  checkpoint: Path | None; spatial_input: Path | None
  input_images_dir: Path | None; input_data: Path | None
  feature_branch: str; feature_layers: str | None; feature_layer_preset: str | None
  feature_norm: str | None; feature_aggregation: str | None; feature_fusion: str | None
  extract_size: str; device: str; batch_size: int; num_workers: int; cpus: int
  foreground_source: str          # alpha | coco_truth | full_image
  foreground_coco: Path | None; foreground_categories: tuple[str, ...]
  region_resolution: str | None  # model-view | original; None inherits prototypes
  ramp_width: int | None; seed_distance: int | None; min_region_area: int | None
  n_reference: int; reference_data: Path | None; prototypes: Path | None
  truth_data: Path | None; coco_instances: Path | None; categories: tuple[str, ...]
  assume_annotations_complete: bool; input_bbox_format: str
  predictions: Path | None; coco_representation: str
  ```
- Produces `resolve_region_request(values: Mapping[str, Any], explicit_options: frozenset[str]) -> RegionRequest`, `load_region_rows(request, *, selection: Path | None, reference: bool) -> tuple[SegmentRow, ...]`, and `sample_reference_rows(rows: Sequence[SegmentRow], n_reference: int, seed: int) -> tuple[tuple[SegmentRow, ...], dict[str, Any]]`.
- Consumes `downstream.segment.features.prepare_source(..., purpose="regions")`, `downstream.segment.inputs.load_prediction_inventory`, and existing segment request/feature vocabulary. Add `purpose="regions"` to `prepare_source` as a region-specific route through the existing semantic-style multi-source selector/current-cache validation, without changing `discover` or `semantic`: it accepts ordered complete blocks/presets, records the current `feature` identity (layers, source widths, norm, input/grid geometry, position, register/prefix, normalization, `eval_transform=whole-specimen-pad`), and accepts only current unversioned per-layer spatial products; reject fused/L2/legacy/missing-view products. Prototype compatibility compares this numerical feature identity, allowing only provenance-only `mode`/`product_id` differences.

- [ ] **Step 1: Write failing request tests**

Cover: `--predictions` offline mode requires truth and forbids checkpoint/spatial/reference/prototype/source options; `--reference-data` and `--prototypes` are exclusive; `--n-reference` requires reference mode; prototype loads keep omitted method/K/region/selector/aggregation/fusion options unresolved for inheritance and reject explicit conflicts; learned fusion values fail with `unsupported`; `part-dino` rejects `full-image` and with `--spatial-input` requires explicit RGB images; `--spatial-input` rejects alpha; COCO foreground and foreground categories validate; original-resolution mode uses default or explicit ramp width, seed distance and minimum area; invalid output/source paths fail before mutation; reference sampling is deterministic, without replacement, and caps at available rows; `prepare_source(purpose="regions")` accepts current per-layer caches and rejects legacy/fused/L2/missing-view caches without changing existing purposes; source feature identity plus exact fixed `SpatialFusionRecipe`/output width are recorded and differing mean vs concat recipes fail before activation.

```python
def test_reference_sampling_is_seeded_and_capped():
    rows = make_rows(5)
    chosen, meta = sample_reference_rows(rows, 20, seed=7)
    assert len(chosen) == 5 and meta["requested"] == 20 and meta["actual"] == 5
    again, _ = sample_reference_rows(rows, 20, seed=7)
    assert [r.image_key for r in chosen] == [r.image_key for r in again]
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_inputs.py -q`
Expected: FAIL because the request module is absent.

- [ ] **Step 3: Implement request resolution and row selection**

Resolve defaults only for modes that fit a model (`patch`, `K=8`, model-view region parameters `5/2/10`, `single-stage`, resolved fixed aggregation); leave prototype-inherited values `None` until Task 6 loads the artifact and resolves omitted selectors/preset/norm/extract-size/aggregation/fusion before `prepare_source`. Resolve fixed aggregation through the existing segment feature vocabulary and reject learned routes before opening output paths. Add `purpose="regions"` to `prepare_source` using the same current multi-source layer/preset resolution, feature identity and cache validation path as semantic features, without importing a semantic head or changing existing purposes. Record the exact `SpatialFusionRecipe` and output width alongside the source identity; use `load_prediction_inventory` for directory/CSV/spatial selections so key, traversal, duplicate and root semantics match existing commands. Keep reference and prediction selections separate and record the exact selected keys and digests.

- [ ] **Step 4: Run the focused tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_inputs.py tests/downstream/segment/test_segment_features.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/__init__.py \
  src/otuformer/downstream/segment/region_discovery/inputs.py \
  src/otuformer/downstream/segment/features.py \
  tests/downstream/segment/region_discovery/test_region_inputs.py \
  tests/downstream/segment/test_segment_features.py \
  tests/downstream/segment/support/segment_regions.py
git commit -m "feat: validate region discovery requests and selections"
```

---

### Task 4: Foreground providers and working-view geometry

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/masks.py`
- Create: `src/otuformer/downstream/segment/region_discovery/geometry.py`
- Test: `tests/downstream/segment/region_discovery/test_foreground_geometry.py`

**Interfaces:**
- Produces `ForegroundSupport(mask: np.ndarray, source: str, identity: Mapping[str, object])` and `ForegroundProvider.prepare(...)` / `provider.load(row: SegmentRow) -> ForegroundSupport`.
- Produces `foreground_on_view(mask, trace) -> np.ndarray`, `prediction_support_from_trace(trace, patch_hw, source_rect=None) -> np.ndarray`, `patch_center_foreground(grid, foreground_view) -> np.ndarray`, `project_patch_labels(labels, grid, foreground=None) -> np.ndarray`, `project_region_labels(labels_view, grid, foreground=None) -> np.ndarray`, `working_hw(grid, *, resolution: str) -> tuple[int, int]`, `FeatureBand(y0, y1, values, valid)`, `iter_working_feature_bands(grid, *, resolution: str, max_band_bytes: int = 64 * 1024 * 1024) -> Iterator[FeatureBand]`, and `working_rgb(row, trace, *, resolution: str, input_images_dir: Path | None) -> np.ndarray` returning float32 RGB `[0,1]` in working-view or original resolution. Each feature band contains L2-normalized per-pixel descriptors shape `(band_h, W, C)` float32 and valid mask `(band_h, W)`; zero/nonfinite eligible pixels fail. Cached Part-DINO requires `input_images_dir` and replays the recorded trace on original RGB; missing RGB is a preflight error.
- Consumes `vision.geometry.warp_categorical`, existing geometry trace replay/apply helpers, `downstream.segment.reconstruction.reconstruct_source`, `SegmentGrid`, `GeometryTrace`, shared image reading and COCO mask decoding.

- [ ] **Step 1: Write failing foreground/geometry tests**

Test alpha > 0 including antialiased pixels; missing alpha/RGBA, empty alpha, `--spatial-input` alpha rejection; COCO non-crowd union, category filtering, crowd/ignore exclusion, empty union failure and oracle provenance; categorical nearest mapping through pad/resize traces; patch-center eligibility; background 0 for supported foreground gaps; support=false outside geometry; categorical region labels never interpolated; model-view feature bands and original-resolution trace-mapped bands agree on a simple identity trace and reproduce a single-band result; per-pixel normalization occurs in `iter_working_feature_bands` (including a scale-sensitive fixture) and zero/nonfinite pixels fail; peak band size respects `max_band_bytes`; `working_rgb` replays resize/pad traces to the model view, returns original RGB for original-resolution mode, and rejects cached Part-DINO without original RGB images.

```python
def test_foreground_projection_keeps_background_separate_from_unsupported():
    # Source has foreground in a padded view; outside-view pixels are unsupported.
    labels = project_patch_labels(patch_labels, grid, foreground=foreground)
    assert np.all(labels[support] >= 0)
    assert np.all(labels[~support] == 0)
    assert np.all(labels[foreground == 0] == 0)
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_foreground_geometry.py -q`
Expected: FAIL because the modules are absent.

- [ ] **Step 3: Implement foreground and geometry helpers**

Use `warp_categorical` for source-to-view masks; use the existing retained-content/support rule for original pixels. Map categorical labels by nearest cell/pixel with deterministic bounds clamping only inside support. `iter_working_feature_bands` streams bounded row bands and returns `(band_h, W, C)` features and valid masks: model-view uses bilinear interpolation with `align_corners=False` then L2-normalizes each pixel immediately; original mode samples each source row band through `reconstruct_source` using the grid coverage and records that geometry policy, avoiding a full H×W×C allocation. `working_rgb` loads original RGB through the shared reader and replays the recorded trace for model-view, or returns original RGB for original-resolution mode; it never uses stored spatial features as image pixels. Preserve provenance for alpha rule, COCO categories/digest, resolution, RGB source and trace.

- [ ] **Step 4: Run the focused tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_foreground_geometry.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/masks.py \
  src/otuformer/downstream/segment/region_discovery/geometry.py \
  tests/downstream/segment/region_discovery/test_foreground_geometry.py
git commit -m "feat: add foreground and region geometry mapping"
```

---

### Task 5: Project-owned Part-DINO-style RAMP, watershed and pooling

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/part_dino.py`
- Test: `tests/downstream/segment/region_discovery/test_part_dino.py`
- Fixture: `tests/fixtures/region_part_dino_ramp_9x13.json` (offline reference numerical fixture; no OpenCV runtime)

**Interfaces:**
- Produces `RegionParams(ramp_width=5, seed_distance=2, min_region_area=10, max_atomic_regions=999)`, `RegionPool(labels, descriptors, region_ids)`, `ramp_contrast(gray, width)`, `watershed_regions(edge, foreground, *, seed_distance)`, `accumulate_region_features(labels, bands) -> tuple[np.ndarray, np.ndarray]`, `absorb_small_regions(labels, sums, counts, min_area) -> np.ndarray`, `cap_atomic_regions(labels, feature_bands_factory, max_regions=999) -> np.ndarray`, `pool_region_features(labels, bands) -> tuple[np.ndarray, tuple[int, ...]]`, and `segment_regions(image_rgb, foreground, *, working_hw, feature_bands_factory, params, apply_atomic_cap: bool) -> RegionPool`. `bands` are `FeatureBand` iterators of L2-normalized pixel descriptors from Task 4; `feature_bands_factory()` returns a fresh iterator when needed. `cap_atomic_regions` recomputes per-component sums/counts from fresh bands after the 4-connected split before any further absorption.
- Consumes SciPy ndimage filtering/rotation/hierarchy/label primitives, NumPy, heapq/stdlib and existing dependencies. No `scikit-image`, OpenCV, or vendored code.

- [ ] **Step 1: Write failing algorithm tests**

Test four-orientation grayscale RAMP on a synthetic step edge and a 9x13 reference numerical fixture pinning forward replicate/inverse zero border conventions; deterministic seeds separated by the configured distance and only inside foreground; fallback single region when no seed exists and a seed for each disconnected foreground component; a plateau fixture pinning entry-time watershed tie semantics to reference basin areas `[18, 15]`; iterative absorption chooses the adjacent region minimizing Euclidean distance between unnormalized area-weighted means of normalized pixels (a scale-sensitive fixture such as A=[10,0], B=[1,0], C=[8,6] selects B after per-pixel normalization), updates area-weighted statistics, and uses reference deterministic ties; no-neighbor small regions are removed; `min_region_area=0` skips absorption; `cap_atomic_regions` covers the >999 path using a small test cap, cosine average-linkage, non-contiguous 4-connected split with a diagonal-region unequal-component-means fixture proving post-split sufficient statistics/target selection, and further smallest-region absorption with deterministic reindexing; pooling L2-normalizes per-pixel descriptors, averages, then L2-normalizes each region mean; no region IDs are bilinearly interpolated; background pixels never receive region labels and foreground flooding never enters background; invalid/empty support fails clearly.

```python
def test_region_pooling_normalizes_after_area_weighted_pooling():
    normalized_band = FeatureBand(
        y0=0, y1=1,
        values=np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32),
        valid=np.ones((1, 2), dtype=bool),
    )
    descriptors, ids = pool_region_features(
        np.array([[1, 1]]), [normalized_band]
    )
    assert ids == (1,)
    assert np.allclose(descriptors[0], [1.0, 0.0])
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_part_dino.py -q`
Expected: FAIL because the module is absent.

- [ ] **Step 3: Implement the reference-aligned structure-only pipeline**

Use the reference RAMP formula: grayscale `0.2989/0.5870/0.1140`, four rotations centered at `(w//2, h//2)` on the same `(h,w)` canvas, forward warp linear with replicate border and inverse warp linear with constant-zero border, high/low 1-D filters with the reference window, magnitude/quality weighting, and min-max normalization. Implement this with NumPy/SciPy primitives and pin a 9x13 reference numerical fixture under `tests/fixtures/`; do not add OpenCV. Use deterministic local-minimum seed selection and a project-owned marker-controlled priority-flood watershed restricted to foreground pixels (4-neighbor adjacency) whose heap priority is `(edge_value, entry_sequence)` with FIFO neighbor insertion: ties settle by time of entry, matching `skimage.segmentation.watershed` plateau propagation, while foreground-only restriction remains an explicit adaptation. Initialize only foreground seeds, never traverse background, assign labels only to foreground pixels, and place one minimum-cost seed in any unseeded connected foreground component. Outside foreground labels are always 0. Implement small-region absorption over 8-neighbor RAG using `sums`/`counts` from normalized pixel bands; compare unnormalized area-weighted means by Euclidean distance, update sufficient statistics after each merge, and use deterministic ties. Apply `cap_atomic_regions` only when `apply_atomic_cap` is true: if regions exceed the cap, build unnormalized region means, run cosine average-linkage `scipy.cluster.hierarchy` clustering to the cap, split non-contiguous groups with 4-connectivity, **recompute sums/counts for the split components from a fresh `feature_bands_factory()` before iterative absorption** (pre-split sums are not valid for components produced by a split), then iteratively absorb the smallest region until at most the cap remain and reindex deterministically; `scipy` is an existing dependency. Finally compute `pool_region_features` from the phase's final labels by L2-normalizing region means. Record `watershed_primitive="foreground-entry-priority-flood-v1"`, `ramp_border_policy="forward-replicate_inverse-zero"`, the phase-specific cap and normalization policy in provenance.

- [ ] **Step 4: Run the focused tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_part_dino.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/part_dino.py \
  tests/downstream/segment/region_discovery/test_part_dino.py \
  tests/fixtures/region_part_dino_ramp_9x13.json
git commit -m "feat: add structure-aware Part-DINO region pipeline"
```

---

### Task 6: Descriptor clustering and prototype artifacts

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/clustering.py`
- Test: `tests/downstream/segment/region_discovery/test_clustering.py`

**Interfaces:**
- Produces `DescriptorPool`, `create_descriptor_pool(path, width)`, `PrototypeArtifact(centers, metadata)`, `normalize_descriptors(values)`, `fit_prototypes(descriptors, *, k, seed) -> np.ndarray`, `assign_descriptors(descriptors, centers) -> tuple[np.ndarray, np.ndarray]`, `save_prototypes(path, artifact)`, `load_prototypes(path)`, and `validate_prototype_compatibility(artifact, *, method, k, feature_identity, aggregation_recipe, output_width, region_resolution, region_params, foreground_policy)`. `DescriptorPool` appends contiguous float32 descriptor rows to a bounded disk-backed `.npy`/memmap file and exposes `array()` as a C-order `np.memmap`; runtime never materializes the full N×D pool in RAM.
- Consumes scikit-learn `MiniBatchKMeans` and `numpy.savez_compressed`/`np.load(allow_pickle=False)`; no pickle.

- [ ] **Step 1: Write failing clustering/prototype tests**

Test normalization and zero/non-finite rejection; deterministic K-means for fixed seed; fewer units than K rejection; empty-cluster rejection; centers are finite, normalized and assigned by cosine to 1-based cluster IDs; local descriptors and region descriptors use their documented normalization; disk-backed descriptor pool appends in bounded chunks, returns a memmap with correct shape/values, and fits the complete pool without subsampling; exact `.npz` round trip with metadata; rejection of missing/extra arrays, wrong dtype/shape, non-finite/zero centers; compatibility rejects changed K/method/region parameters/foreground policy/feature identity/aggregation recipe/output width but accepts provenance-only `mode`/`product_id` differences when all numerical feature fields match.

```python
def test_assign_descriptors_returns_one_based_ids_and_cosine_scores():
    centers = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels, scores = assign_descriptors(np.array([[0.8, 0.6]]), centers)
    assert labels.tolist() == [1]
    assert np.isclose(scores[0], 0.8)
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_clustering.py -q`
Expected: FAIL because the module is absent.

- [ ] **Step 3: Implement K-means and prototype persistence**

Use `MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=min(4096, n_units), max_iter=300)` over the complete normalized pool supplied as a disk-backed memmap, normalize centers after fitting, and reject non-finite/zero norms and empty clusters. Preflight available disk space for the descriptor pool; clean the temporary pool after fit and never silently sample units. The reference code uses `n_init="auto"`; fixed `n_init=10` is recorded as a reproducibility choice and does not change the K-means objective or cosine-assignment step. Store exactly `centers` (float32) and `metadata` (JSON UTF-8) in the `.npz`; validate exact keys and the `segment-region-prototypes` format. Metadata keys are exactly `{format, method, k, descriptor, feature_identity, aggregation_recipe, output_width, region_resolution, region_params, foreground_policy, reference, implementation}` where `aggregation_recipe` is `SpatialFusionRecipe.to_json()`, `output_width` is its positive integer fused width, `foreground_policy` is `masked` or `full_image`, `reference` records `{requested, actual, seed, keys, image_sha256, foreground_identities}` and `implementation` records package version plus algorithm identifiers. Keep reference selection/sample metadata in the artifact for reproducibility without requiring the reference set when loading later.

- [ ] **Step 4: Run the focused tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_clustering.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/clustering.py \
  tests/downstream/segment/region_discovery/test_clustering.py
git commit -m "feat: add region descriptor clustering and prototypes"
```

---

### Task 7: Region discovery runtime and prediction publication

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/artifacts.py`
- Create: `src/otuformer/downstream/segment/region_discovery/runtime.py`
- Modify: `src/otuformer/downstream/segment/artifacts.py` (allow `task="regions"`, read historical products without COCO)
- Test: `tests/downstream/segment/region_discovery/test_region_runtime.py`

**Interfaces:**
- Produces `run_regions(request: RegionRequest, *, command_line: str | None = None, explicit_options: frozenset[str] = frozenset()) -> RunOutcome`.
- Consumes Tasks 2–6, `PredictionWriter`, existing segment lifecycle helpers (`_run_lifecycle("regions")`, `_prepare_out_dir`, `_log_run`, `_report_outputs`), `SegmentFeatureSource.iter_grids`, fixed `vision.spatial_fusion.SpatialFusion` aggregation, and Task 8 evaluation when truth is requested.

- [ ] **Step 1: Write failing runtime tests**

Use the tiny checkpoint/image helpers to verify: single-image patch with full-image, alpha and COCO foreground; single-image Part-DINO with alpha/COCO and model-view plus one explicit original-resolution run; cached spatial-product Part-DINO with explicit original RGB and rejection without RGB; cross-image fit with fewer reference images than requested and saved/reloaded prototypes; explicit prototype option inheritance and conflict rejection, including inherited feature selectors/norm/size and mean-vs-concat recipe; online checkpoint and compatible spatial product paths; layer presets and fixed mean/concat aggregation; learned fusion rejection; reference/prediction overlap recorded as in-reference; query image with zero eligible units is successful all-background with recorded diagnostic; local image with fewer than K eligible units yields a recorded row failure/partial nonzero outcome; row failure yields partial product and nonzero outcome; fit phase applies the 999-region cap while query assignment bypasses it using a small-cap fixture; negative-cosine clusters map to finite `[0,1]` scores accepted by `open_predictions`; labels/support/regions/objects/class map/manifest/COCO/prototypes are published with expected task metadata; COCO export failure prevents a complete manifest; partial prediction skips same-run evaluation.

```python
def test_region_runtime_fit_load_and_overlap_metadata(tmp_path):
    # Fit prototypes from two references and predict the same images.
    outcome = run_regions(request_with_reference_and_overlap)
    manifest = json.loads((tmp_path / "run" / "prediction_manifest.json").read_text())
    assert outcome.status == "complete"
    assert manifest["task"] == "regions"
    assert manifest["provenance"]["reference_overlap"]["in_reference"] == ["a.png"]
    assert (tmp_path / "run" / "prototypes.npz").is_file()
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_runtime.py -q`
Expected: FAIL because the runtime and region writer adapter are absent.

- [ ] **Step 3: Implement the orchestration and region artifact adapter**

Build each `ImagePrediction` with labels (cluster IDs plus background 0), geometric support, one 8-connected `MaskObject` per cluster component, deterministic object IDs, and cluster scores `clip((mean_cosine + 1) / 2, 0, 1)` with `score_basis="mean_cosine_similarity_shifted_0_1"`. Resolve the exact current feature identity and fixed `SpatialFusionRecipe` from request/prototype before source activation, reject learned or mismatched recipes before output mutation, and stream feature bands into region sufficient statistics and disk-backed fit descriptor pools. Use `apply_atomic_cap=True` only for the prototype-fit phase and `False` for query assignment. Reuse `PredictionWriter` with `task="regions"`; class-map names are `cluster-0001`… in cross-image mode and `cluster-1`… for image-local mode; class-map `source_ids` are `1..K`. Publish `prototypes.npz` only for fit mode with the exact recipe/output-width metadata, store its digest in provenance, and record input/feature/mask/geometry/reference/overlap/COCO identities plus `zero_unit_keys` for successful all-background query images. Finalize predictions before optional same-run evaluation; evaluate only a complete prediction product (partial prediction skips evaluation and returns partial/nonzero), and an evaluation failure must not turn a complete prediction manifest into a false completed command result.

- [ ] **Step 4: Run focused runtime tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_runtime.py tests/downstream/segment/region_discovery/test_region_inputs.py tests/downstream/segment/region_discovery/test_foreground_geometry.py tests/downstream/segment/region_discovery/test_part_dino.py tests/downstream/segment/region_discovery/test_clustering.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/artifacts.py \
  src/otuformer/downstream/segment/region_discovery/runtime.py \
  src/otuformer/downstream/segment/artifacts.py \
  tests/downstream/segment/region_discovery/test_region_runtime.py
git commit -m "feat: run region discovery and publish prediction products"
```

---

### Task 8: Optional truth evaluation and offline evaluation

**Files:**
- Create: `src/otuformer/downstream/segment/region_discovery/evaluation.py`
- Test: `tests/downstream/segment/region_discovery/test_region_evaluation.py`

**Interfaces:**
- Produces `load_region_truth(...)`, `clustering_scores(truth, prediction)`, `matched_scores(truth, prediction)`, and `evaluate_regions(*, predictions_root, truth_data, coco_instances, categories, assume_annotations_complete, input_bbox_format, out_dir, in_reference_keys=frozenset()) -> RunOutcome` (the existing segment `RunOutcome` shape; incomplete formal coverage returns `status="partial"` and a nonzero exit code).
- Consumes the verified region product through `open_predictions`, shared COCO decoding/indexing, segment annotation/void/crowd/completeness rules, and metric primitives; never loads an encoder or prototypes.

- [ ] **Step 1: Write failing evaluation tests**

Test complete/partial/unknown rows, `confirmed_empty`, known background vs annotated-only, selected category mapping, void/crowd/different-class conflict exclusion, prediction-support coverage failure (no denominator shrink), the full Gate A metric decision table (`N=0`, one valid pixel, one truth class, one predicted label, background-only/confirmed-empty, empty pool, one-class partition), reason-code priority, mixed per-image availability, macro denominators/no contributors, local composite pooled IDs vs cross-image prototype IDs, background label 0 handling, Hungarian unmatched slots and per-image/pooled image-stratified denominators, in-reference labels, offline mode without checkpoint, rejection of partial prediction products, and the exact Gate A CSV/provenance columns, row order, missing-value cells and statuses.

```python
def test_pooled_matched_denominator_counts_unmatched_image_slots():
    # Image A: 2 truth classes, 8 predicted labels; image B: 1 truth class, 1 label.
    # Each image's Hungarian assignment supplies its matched pair scores; denominator is 8 + 1 = 9.
    result = evaluate_two_images(...)
    assert result["matched_denominator"] == 9
    assert result["matched_miou"] == pytest.approx(sum_matched_iou / 9)
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_evaluation.py -q`
Expected: FAIL because the evaluation module is absent.

- [ ] **Step 3: Implement truth loading, metrics and publication**

Read prediction labels/support and truth masks in original coordinates. Reject a partial prediction product. Treat complete rows as including known background outside void/crowd/conflict; partial/unknown rows as annotated-only and refuse a requested background-inclusive scope unless attested complete; an explicit partial/unknown row status wins over a global attestation. Require geometric support coverage for every truth-valid pixel. Apply the Gate A metric availability table and reason-code priority exactly: NMI/ARI/AMI need `N>=2`, `T>=2`, `P>=2`; Purity and matched IoU/Dice are defined for `N>0`; macro averages only defined image metrics (`no_defined_images` if none); row-level incompleteness makes pooled/macro `incomplete` without shrinking denominators. Write the exact Gate A tables: `metrics.csv` (`scope,metric,value,valid_images,eligible_pixels,status,reason`; 12 ordered rows), `per_image.csv` (`image_key,status,truth_scope,eligible_pixels,covered_pixels,missing_pixels,truth_class_count,predicted_label_count,nmi,ari,ami,purity,matched_miou,matched_mdice,reason`), `per_class.csv` (`truth_class,support_pixels,valid_images,complete_images,annotated_only_images`), and `evaluation_provenance.json` with the exact top-level keys listed in Gate A. Unavailable numeric cells are empty with status/reason; missing coverage makes the overall result `partial`/nonzero without shrinking denominators.

- [ ] **Step 4: Run focused tests to verify pass**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_evaluation.py -q`
Expected: PASS.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/downstream/segment/region_discovery/evaluation.py \
  tests/downstream/segment/region_discovery/test_region_evaluation.py
git commit -m "feat: evaluate unsupervised region discovery predictions"
```

---

### Task 9: CLI command, logging lifecycle and schema/help integration

**Files:**
- Modify: `src/otuformer/cli/downstream_segment.py`
- Test: `tests/downstream/segment/region_discovery/test_region_cli.py`; update `tests/cli/test_cli_schema.py`, `tests/cli/test_cli_smoke.py`, `tests/downstream/segment/test_segment_logging.py` only where the new command/option changes the expected command surface.

**Interfaces:**
- Produces Typer command `regions` under `downstream segment`, registered in the existing schema export; calls `resolve_region_request` then `run_regions`.
- CLI options are exactly: `--method`, `--k`, `--seed`, `--out-dir`, `--overwrite`, `--checkpoint`, `--spatial-input`, `--feature-branch`, `--feature-layers`, `--feature-layer-preset`, `--feature-norm`, `--feature-aggregation`, `--feature-fusion`, `--extract-size`, `--input-images-dir`, `--input-data`, `--reference-data`, `--n-reference`, `--prototypes`, `--foreground-source`, `--coco-foreground`, `--foreground-categories`, `--region-resolution`, `--ramp-width`, `--watershed-min-distance`, `--min-region-area`, `--truth-data`, `--coco-instances`, `--categories`, `--assume-annotations-complete`, `--input-bbox-format`, `--predictions`, `--coco-representation`, `--device`, `--batch-size`, `--num-workers`, `--cpus`. Defaults when fitting are method `patch`, K `8`, seed `42`, `--n-reference 6000`, foreground `alpha`, region resolution `model-view`, RAMP width `5`, seed distance `2`, min region area `10`, feature fusion `single-stage`, input bbox `xywh`, COCO representation `both`; options inherited from `--prototypes` are `None` until artifact resolution.
- Consumes Task 3 request resolution, Task 7 runtime, existing segment logging/lifecycle and `--coco-representation` shared option.

- [ ] **Step 1: Write failing CLI/logging tests**

Check `--help` lists `regions`, all option groups/defaults and the command example; schema export contains the command and options; invalid combinations fail before output/log creation; successful prediction writes `<out-dir>/logs/downstream-segment-regions.log` with timestamped request/effective blocks, one final status and no per-image success spam; `--overwrite` protection and offline separate-output behavior; joint truth evaluation writes prediction product at output root plus `evaluation/`; COCO representation values are validated and inactive offline options are rejected.

```python
def test_regions_help_and_preflight_do_not_mutate_output(tmp_path):
    result = runner.invoke(app, ["downstream", "segment", "regions", "--method", "part-dino", "--foreground-source", "full-image", "--out-dir", str(out)])
    assert result.exit_code != 0
    assert not out.exists()
```

- [ ] **Step 2: Run the focused tests to confirm failure**

Run: `python -m pytest tests/downstream/segment/region_discovery/test_region_cli.py -q`
Expected: FAIL because the CLI leaf is absent.

- [ ] **Step 3: Implement the CLI leaf and lifecycle integration**

Add concise help/panels and a doc URL consistent with `downstream-segment`. Keep heavy imports inside the command/lifecycle path so schema export remains import-light. Map `regions` into the existing `_run`/validation dispatch without changing existing leaves. Ensure failures after run start record stage/error and never print a success status; preserve `KeyboardInterrupt` as interrupted. Use the existing optional-annotation preflight and output safety.

- [ ] **Step 4: Run focused CLI/logging/schema tests**

Run:
`python -m pytest tests/downstream/segment/region_discovery/test_region_cli.py tests/downstream/segment/test_segment_logging.py tests/cli/test_cli_schema.py tests/cli/test_cli_smoke.py -q`
Expected: PASS; if any unrelated schema fixture needs the new command entry, update the expected command inventory explicitly.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add src/otuformer/cli/downstream_segment.py \
  tests/downstream/segment/region_discovery/test_region_cli.py \
  tests/downstream/segment/test_segment_logging.py \
  tests/cli/test_cli_schema.py tests/cli/test_cli_smoke.py
git commit -m "feat: add downstream segment regions command"
```

---

### Task 10: Bilingual manuals, workflow Skill and final focused gate

**Files:**
- Modify: `docs/commands/downstream-segment.md`, `docs/commands/downstream-segment.cn.md`
- Modify: `skills/otuformer-workflow/references/workflow.md` and any command index/reference listed by the Skill tests
- Modify README/help index only if the existing command index names segment leaves
- Test: existing `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py`; no new normative schema duplicated in manuals

**Interfaces:**
- Consumes implemented CLI/help, artifact Gate A paths and Task 8 tables.
- Produces user-facing explanation of single-image/cross-image/prototype/offline modes, foreground and oracle rules, Part-DINO reference alignment/limitations, evaluation scopes/denominators, COCO extension fields and output roots.

- [ ] **Step 1: Update English and Chinese command manuals**

Document examples for: patch full-image; patch/part-dino with alpha; COCO foreground; cross-image reference fit; prototype reuse; offline evaluation; and `--coco-representation`. State exact artifact roots, log path, support/background semantics, reference-overlap marking, unsupported learned fusion, optional annotation dependency, and that clusters are not anatomical part labels. Keep option purpose/type/default/constraints entries consistent with the generated help and the existing manual structure.

- [ ] **Step 2: Update workflow Skill guidance and tests only where behavior is user-visible**

Add the `regions` command, artifact interpretation and evaluation limitations to the workflow reference; do not duplicate the full parameter catalog. State explicitly that full-image patch clustering is exploratory and not object/foreground discovery, and that clusters are not anatomical part labels. Update Skill/doc contract tests and command-card fixtures if required. Do not update roadmap status before verified implementation. Do not edit the master architecture design unless directory-level package ownership changes; this plan adds no new top-level package.

- [ ] **Step 3: Run documentation, help and Skill checks**

Run:
`python -m pytest tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py tests/downstream/segment/test_segment_help.py -q`
Expected: PASS; report any pre-existing failures separately.

- [ ] **Step 4: Run the complete focused region/COCO gate**

Run:
`python -m pytest tests/data/test_coco_export.py tests/downstream/segment/test_coco_exports.py tests/downstream/segment/region_discovery tests/downstream/segment/test_segment_cli.py tests/downstream/segment/test_segment_logging.py tests/downstream/segment/test_segment_artifacts.py tests/downstream/segment/test_segment_batch_resume.py tests/downstream/segment/test_segment_prediction.py tests/downstream/segment/test_segment_discovery.py tests/downstream/segment/test_segment_features.py tests/downstream/segment/test_segment_evaluation.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py -q`
Expected: PASS for executed tests; record device, skips, optional-dependency status and any unrun accelerator/full-suite/real-data scope. Do not claim acceptance beyond this evidence.

- [ ] **Step 5: Commit this task once its verification passes**

```bash
git add docs/commands/downstream-segment.md docs/commands/downstream-segment.cn.md \
  skills/otuformer-workflow/references/workflow.md \
  tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py
git commit -m "docs: document region discovery and COCO exports"
```

After Task 10, stop and report. Any subsequent revision must not be committed until the operator explicitly approves that post-completion commit.

---

### Task 11: Optional polygon COCO compatibility exports

**Authorization and status:** Operator approved adding this option on 2026-12-18 after Task 10. Steps 1–6 are implemented and focused-verified; Step 7 reviewer audit completed with LGTM and the operator explicitly approved local commit and GitHub push on 2026-12-18. Final acceptance remains separate.

**Files:**
- Modify: `src/otuformer/data/coco_export.py`
- Modify: `src/otuformer/downstream/segment/coco_exports.py`
- Modify: `src/otuformer/downstream/segment/artifacts.py`, `src/otuformer/downstream/segment/recovery.py`, `src/otuformer/downstream/segment/runtime.py`, `src/otuformer/downstream/segment/region_discovery/inputs.py`, `src/otuformer/downstream/segment/region_discovery/runtime.py`
- Modify: `src/otuformer/cli/downstream_segment.py`
- Test: `tests/data/test_coco_export.py`, `tests/downstream/segment/test_coco_exports.py`, `tests/downstream/segment/test_segment_cli.py`, `tests/downstream/segment/test_segment_runtime.py` (or existing prediction runtime test file), `tests/downstream/segment/test_segment_artifacts.py`, `tests/downstream/segment/test_segment_batch_resume.py`, `tests/downstream/segment/region_discovery/test_region_inputs.py`, `tests/downstream/segment/region_discovery/test_region_runtime.py`, `tests/downstream/segment/region_discovery/test_region_cli.py`
- Modify docs: `docs/commands/downstream-segment.md`, `docs/commands/downstream-segment.cn.md`, `skills/otuformer-workflow/references/workflow.md`, `tests/docs/test_docs.py`, `tests/downstream/segment/test_segment_help.py` (option count/fixtures as required)

**Interfaces:**
- Produces `encode_polygon_mask(mask: np.ndarray) -> tuple[list[list[int]], int]` in `data/coco_export.py` (polygons plus filled interior-hole pixel count); extends `build_coco_document`/`write_coco_document` validation to accept compressed RLE objects or valid polygon lists without changing existing RLE behavior.
- Extends `publish_coco_exports(root, *, task, manifest, representation="both", mask_format="rle")`; manifest `coco_exports.mask_format` records `rle|polygon|both`; RLE keys stay `merged`/`components`, polygon keys are `merged.polygon`/`components.polygon`; polygon selections record `polygon_fidelity="exact_or_holes_filled"` and per-entry `hole_annotation_count`/`filled_hole_pixels`; historical manifests without `mask_format` remain readable as RLE.
- Adds `--coco-mask-format rle|polygon|both` (default `rle`) to `discover` prediction, `semantic predict` and `regions`; offline evaluation leaves reject explicit values. `PredictionWriter.finalize(..., coco_mask_format="rle")` and `recovery.finalize(..., coco_mask_format="rle")` carry the option to publication.

- [x] **Step 1: Write failing shared polygon tests**

In `tests/data/test_coco_export.py`, test a rectangular mask and a concave/disconnected mask round-trip through `encode_polygon_mask` and `build_coco_document`; assert deterministic pixel-edge polygons, exact rasterization bbox/area, finite/in-bounds coordinate validation, deterministic hole filling with returned filled-pixel count and round-trip verification of the filled mask, empty mask rejection, and rejection of malformed polygon lists. Keep existing RLE tests passing; update the old polygon-rejection assertion to the new valid-polygon contract.

- [x] **Step 2: Implement shared polygon encoder and validator**

Implement project-owned pixel-boundary loop tracing in `data/coco_export.py` using NumPy/Python only (no OpenCV/scikit-image dependency): deterministic right-turn stitching at diagonal vertices, collinear simplification, integer pixel-edge coordinates, 4-connected interior-hole filling with filled-pixel count, and pycocotools rasterization round-trip check against the filled mask. Extend `_validate_document` to validate polygon lists and compute bbox/area from the decoded mask while preserving compressed-RLE validation and deterministic atomic writes.

- [x] **Step 3: Write failing adapter/CLI/runtime tests**

In `tests/downstream/segment/test_coco_exports.py`, test default `rle` output unchanged, polygon output filenames/keys, `both` cross-product with `--coco-representation`, preserved annotation extensions/scores and exact masks, deterministic hole filling with per-annotation/manifest/info fidelity metadata and RLE preservation, context-rich conversion failure before manifest, and tampered/missing polygon export rejection by `open_predictions`, recovery publication and resume checks. Add CLI/runtime tests proving `--coco-mask-format` reaches publication for `semantic predict`, `discover` prediction and `regions`, and that offline leaves reject an explicit value and emit no output.

- [x] **Step 4: Implement adapters, manifest lifecycle and CLI wiring**

Convert only already-published RLE masks/objects to polygons per selected representation; fill interior holes deterministically, update `bbox`/`area` and add per-annotation fidelity extensions when filled, preserve task category/extension/score semantics and deterministic IDs, and keep RLE files exact. Write polygon files separately with `coco_instances.<representation>.polygon.json`; update `coco_exports` fidelity/count metadata and validators/recovery for all keys. Wire the CLI option through request validation, feature/runtime request fields and `finalize`; keep default RLE manifests/files byte-equivalent except for the additive `mask_format` key, and ensure failures prevent manifest finalization.

- [x] **Step 5: Update bilingual manuals, workflow Skill and doc/help tests**

Document `--coco-mask-format` scope/defaults/filenames, exact pixel-edge polygon semantics, deterministic hole filling with fidelity metadata, extension fields, manifest records and the warning that polygon JSON is still not LabelMe native. Update both EN/CN option blocks and examples, workflow Skill guidance, `TASK_MANUALS["downstream-segment"]` option counts/fixtures as required.

- [x] **Step 6: Run focused verification**

Run:
`python -m pytest tests/data/test_coco_export.py tests/downstream/segment/test_coco_exports.py tests/downstream/segment/test_segment_cli.py tests/downstream/segment/test_segment_artifacts.py tests/downstream/segment/test_segment_batch_resume.py tests/downstream/segment/region_discovery/test_region_inputs.py tests/downstream/segment/region_discovery/test_region_runtime.py tests/downstream/segment/region_discovery/test_region_cli.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/downstream/segment/test_segment_help.py tests/cli/test_cli_schema.py -q`

Expected: PASS for executed tests; report any optional-dependency skips or scope limits. Also run the existing focused region/COCO gate if practical.

- [x] **Step 7: Obtain explicit operator commit approval (operator approved local commit and GitHub push on 2026-12-18 after reviewer LGTM)**

Request reviewer review of the working tree. Report verification and open items to the operator. Do not commit until the operator explicitly approves the post-Task-10 commit.

---

### Task 12: Shared inspection exports for region predictions

**Authorization and status:** Operator approved adding the shared inspection exports to `regions` on 2026-12-18, including `color` masked maps, `color-fill` overlays, component-scoped crops and output bbox formatting. Implementation and focused verification are complete, reviewer-audited with LGTM, and the operator explicitly approved local commit and GitHub push on 2026-12-18; final acceptance remains separate.

**Files:**
- Modify: `src/otuformer/downstream/segment/visualization.py`
- Modify: `src/otuformer/downstream/segment/artifacts.py`, `src/otuformer/downstream/segment/runtime.py`, `src/otuformer/downstream/segment/region_discovery/inputs.py`, `src/otuformer/downstream/segment/region_discovery/runtime.py`
- Modify: `src/otuformer/cli/downstream_segment.py`
- Modify: docs/commands/downstream-segment.md, docs/commands/downstream-segment.cn.md, skills/otuformer-workflow/references/workflow.md
- Test: `tests/downstream/segment/test_segment_display.py`, `tests/downstream/segment/region_discovery/test_region_cli.py`, existing help/docs/schema checks

**Interfaces:**
- Extends `render_masked_image` mode `color` (deterministic class palette on black, no RGB needed) and `render_overlay` mode `color-fill` (alpha 0.45 class-colored fill plus existing contours/IDs).
- Adds the five shared export fields to `RegionRequest`, validation/offline-inactive checks, region provenance and `PredictionWriter.add` calls; offline `regions --predictions` rejects explicit values.

- [x] Add color masked and translucent fill overlay modes without changing existing `black`/`binary`/`color`/`monochrome` behavior.
- [x] Add the five export options to `regions` CLI/request/runtime, preflight RGB requirement for spatial caches, and component-scoped crops through existing `PredictionWriter`.
- [x] Add regression tests for distinct class colors, alpha fill, regions inspection exports, cache-only color mask, RGB preflight and offline rejection.
- [x] Update bilingual manuals, workflow Skill and help/schema/docs tests.
- [x] Operator follow-up: add terminal progress, allow original-resolution defaults 5/2/10, add shared in-place `--resume`, label Part-DINO-only options, and clarify foreground vs truth COCO diagnostics.
- [x] Commit after explicit post-Task-10 operator approval (approved 2026-12-18; local commit and GitHub push).

Verification: `python -m pytest tests/downstream/segment/test_segment_display.py tests/downstream/segment/region_discovery/test_region_cli.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/downstream/segment/test_segment_help.py tests/cli/test_cli_schema.py -q` -> 146 docs/help/schema and 36 display/region-CLI tests passed in focused runs (see final report).

### Final working-tree review and delivery state (2026-12-18)

- **Scope reviewed:** 26 modified paths in the reviewed change set: design/plan, bilingual segment manuals, workflow Skill, shared COCO/polygon serializer and adapters, visualization, segment/region CLI/inputs/runtime/recovery, and focused tests. No tracked files were committed, pushed, tagged, released, or version-changed.
- **Final diff review:** Reviewer completed a full audit of the complete 26-path uncommitted diff (runtime/serializer/CLI/display/recovery/tests/docs, not only a delta summary) after the final offline-`--resume` inactivity fix and docs/plan updates: **LGTM — no new blocking issue**. Bookkeeping finding (Task 11 Steps 1–5 checkboxes) reconciled in this plan update. Reviewer confirmed `git diff --check` clean and no untracked files. Software review LGTM is not operator acceptance and grants no commit authorization.
- **Verification evidence:** local focused region/COCO/recovery/help/schema/docs gate **459 passed in 119.71s** after the latest code changes; reviewer independent final combined gate **703 passed in 231.96s** (all region_discovery tests, COCO serializer/adapters, prediction/artifacts/batch recovery/CLI/discover/display/help/input/logging/review regressions, CLI schema/smoke, docs and workflow Skill). Earlier exhaustive 70,156-mask and rendering/recovery probes remain separately scoped reviewer evidence and were not rerun in the final count. A 2-row real Epidorcus evaluation smoke command completed and wrote Gate A evaluation files. These are focused checks, not full-suite or real-data scientific/performance acceptance.
- **Remaining limits:** full repository suite; CUDA/MPS or accelerator-dependent resume reproducibility; empirical large-image polygon/display peak memory/time (polygon tracing remains Python O(HW) per annotation); external COCO/LabelMe-tool compatibility; real-data scientific/quality acceptance; release packaging. Software review LGTM does not imply universal official Part-DINO/OpenCV numerical equivalence.
- **Approval state:** operator approved local commit and GitHub push on 2026-12-18 after reviewer LGTM; this change set is committed and pushed under that authorization. Final scientific/implementation acceptance remains separate; no tag, release, or version change was authorized.
