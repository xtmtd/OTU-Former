# Downstream Unsupervised Feature and Region Discovery Design

Date: 2026-12-17
Status: **Approved by operator on 2026-12-18; amended by operator on 2026-12-18 to add optional polygon COCO compatibility exports.** Implementation proceeds under the associated execution plan, its Commit and Approval Policy, and Artifact Gate A. No push, tag, release, or package-version change is authorized.

## Intent

Add an unsupervised dense-feature discovery workflow that groups frozen OTU-Former spatial features into image regions without part labels. It complements, but does not replace, the existing MaskCut-style `downstream segment discover` object/foreground discovery and supervised `downstream segment semantic` workflow.

The workflow has two initial methods:

1. **Patch-feature clustering:** cluster frozen spatial patch descriptors directly.
2. **Part-DINO-style region aggregation:** generate low-level image-structure regions inside an explicit foreground support, pool frozen spatial descriptors over those regions, then cluster the region descriptors.

Both methods use K-means-based grouping. The first changes neither the pretrained encoder nor its objectives. MPAE remains a possible later trained extension; it is not a v1 requirement.

The design also adds a shared COCO instances JSON exporter and integrates it with `segment semantic predict`, existing `segment discover`, and the new discovery workflow. COCO files supplement existing prediction products; they do not replace per-image products, masks, provenance, recovery records, or task-specific evaluation.

## Goals

- Discover unlabeled patch/region groups from frozen OTU-Former spatial features.
- Support both per-image exploratory clustering and explicit cross-image prototype fitting/reuse.
- Support transparent alpha and explicit COCO masks as foreground support where a method requires it.
- Reuse existing spatial feature selection, fusion, identity, and compatible cache/product contracts.
- Produce original-image-coordinate masks and a standard COCO instances JSON with documented OTU-Former extension fields.
- When truth is supplied, report clustering agreement and diagnostic cluster-to-class matched pixel metrics without using truth to fit clusters.
- Provide a common COCO export interface to existing semantic and object-discovery prediction outputs.

## Non-goals

- Replacing or changing the behavior/defaults of current MaskCut-style `segment discover`.
- Calling full-image patch clustering object, insect, foreground, or panoptic discovery.
- Naming discovered clusters as anatomical parts, asserting homology, or interpreting a cluster ID as a stable biological label.
- Training or fine-tuning the OTU-Former encoder or a discovery head in the first implementation.
- Implementing PartFormer or MPAE in the first implementation. MPAE is a candidate for a later trained extension and would require a separate approved design.
- Adding object detection, supervised instance segmentation, or an automatic `measure` invocation.
- Building a general task/plugin framework or a cross-algorithm benchmark command.

## Why now

The project already has SSL checkpoints, spatial feature extraction and fusion, supervised semantic segmentation, per-image MaskCut-style discovery, offline evaluation, and COCO-compatible per-region RLE records. Local Epidorcus images include SAM3-produced transparent foreground cutouts; Lucaninae-v2 images are RGBA cutouts with transparent pixels, though their segmentation-tool provenance is not recorded. This supports foreground-limited discovery without making SAM3 an algorithm dependency or comparison method.

Available masks and checkpoints are development resources, not evidence that any discovery method is scientifically superior. Existing Epidorcus `test` and `synthetic-stress` data are used repeatedly for convenient development comparisons, not claimed as untouched locked test sets. Lucaninae-v2 part categories are `Head`, `Pronotum`, and `Elytron`; they must not be relabeled as a complete head/thorax/abdomen taxonomy.

## Approaches considered

### A. Frozen patch descriptors only

Cluster selected spatial patch features. This is the smallest training-free dense-feature baseline and can operate on ordinary RGB images, but patch boundaries are fixed by the encoder grid. With a supplied foreground mask, only supported patches participate. Without a mask, all valid image patches may be clustered as an explicitly exploratory **full-image region clustering** mode; background may form clusters.

### B. Frozen features pooled over image-structure regions

Generate atomic regions from low-level image structure, pool the same frozen spatial features within each region, and cluster the pooled descriptors. This follows the central Part-DINO idea of replacing fixed patch units with geometric regions. The paper's RAMP + watershed pipeline is the initial region-generator candidate. It requires an explicit foreground support. The project adaptation uses OTU-Former features and alpha/COCO mask handling; it is not claimed to be a strict reproduction or to inherit paper-reported performance.

### C. Trained part discovery (deferred)

Methods such as MPAE train part descriptors and a masked-restoration discovery model without part labels. This can introduce useful learned structure but is not merely a reuse of OTU-Former's `masked-feature`, coordinate, or ranking objectives. It has separate model, objective, checkpoint, and runtime adaptation costs. Preserve it as a future candidate; do not implement it in this scope.

**Selected approach:** implement A and B as methods of one independent frozen-feature discovery workflow. Keep the current `segment discover` contract intact. Add COCO export as shared behavior with task-specific adapters.

## Command and workflow boundary

Add a single command under the downstream segment family, `otuformer downstream segment regions`. One invocation performs the selected discovery operation and writes its artifacts. It is not split into `train`, `predict`, and `evaluate` commands because the initial methods do not train a task head. The concrete option names and paths are fixed by the implementation plan; they follow the existing `segment` vocabulary and CLI/logging contracts.

- Default mode is **single-image discovery**: each image's clusters are fitted independently and cluster IDs are local to that image.
- Optional **cross-image prototype mode** accepts an explicit reference selection and current prediction selection. It fits K-means prototypes from reference images, predicts current images by assigning their descriptors to the saved prototypes, and saves the prototype artifact.
- A later invocation may load a saved artifact explicitly through `--prototypes PATH`; it must not implicitly reuse an artifact merely because an output directory exists.
- Truth is optional. If supplied, the same invocation evaluates the saved predictions; without truth it produces predictions and COCO exports only.
- Reference/prediction overlap is allowed for exploration. Persist the overlap identity and mark metrics as in-reference/in-sample when applicable; do not present such results as independent generalization.

The command spelling above is agreed; option names, defaults and applicability belong to the implementation plan and must preserve the contract boundaries below.

## Methods and clustering contract

### Patch-feature clustering

- Each selected valid spatial patch descriptor is one clustering unit.
- If a foreground mask is supplied, define patch eligibility by mapping the mask through the recorded image-to-grid geometry and requiring the patch center to lie inside foreground support; exclude other patches from fitting and assignment. Project patch labels back through the same grid geometry to original pixels using nearest categorical mapping and intersect with foreground support. Pixels inside geometric prediction support but outside a supplied foreground mask, or not covered by an eligible patch, receive reserved background label 0. Pixels outside geometric prediction support remain unsupported with storage fill 0; the support companion records geometry support, not foreground membership.
- If no mask is supplied, allow RGB full-image clustering and explicitly record `foreground_source=full_image`. It may cluster background texture and must not be described as object discovery.
- Per-image mode fits K-means on that image's eligible descriptors. Cluster IDs are image-local.
- Cross-image mode fits K-means on eligible reference descriptors and assigns prediction descriptors to the fitted prototypes.

### Part-DINO-style region aggregation

- Require explicit foreground support from alpha or COCO masks.
- Implement the paper's structure-only RAMP + watershed region generator in project code using existing runtime dependencies; do not add a runtime dependency or vendor external code. This matches paper Section 3.1 and the reference repository's global-prototype configuration (`alpha=0.0`, `skip_gradient_merge=True`) rather than its optional DINO-feature-gradient blend or feature-gradient hierarchy merge. Do not add SAM3 or TokenCut foreground generation as an algorithm step.
- Use a project-owned grayscale contrast RAMP over four orientations (0, 45, 90 and 135 degrees), followed by foreground-only marker-controlled priority-flood watershed and iterative small-region absorption. Background pixels never receive region labels. The priority queue orders by edge value then time of entry (FIFO plateau propagation), matching the reference watershed's tie semantics; foreground-only restriction remains a project adaptation. The reference code's structural defaults are a 5-pixel RAMP window, minimum seed distance 2 pixels, and a region-size threshold 10 pixels. Watershed and RAMP operate on the working image resolution; the implementation plan pins the reference forward-warp replicate/inverse-warp zero border conventions, linear interpolation, rotation center/canvas, entry-time plateau watershed fixtures and records that policy. RAMP and watershed pixel parameters are literal pixels of the working resolution, never silently converted when resolution changes.
- Part-DINO RAMP requires working-resolution RGB/gray pixels in addition to features. Online checkpoint runs use the original images and the recorded view trace. A `--spatial-input` run has features only and therefore requires explicit original RGB images (`--input-images-dir`) for Part-DINO, replaying the recorded trace to the model view; reject the combination when those images are absent. Patch runs with a spatial product need RGB only where another rule already requires it. Spatial features alone never fabricate RAMP input.
- Pool region descriptors by bilinearly upsampling the patch feature grid to the working image resolution, **L2-normalizing each per-pixel descriptor once immediately after resampling and before absorption/cap/pooling**, and averaging those normalized descriptor pixels over region pixels. Exclude pixels outside solid foreground support. Absorption and cap compare unnormalized area-weighted means of these already-normalized pixel descriptors; they do not use raw feature-map vectors. After final region labels are fixed, L2-normalize each region mean before K-means and cosine assignment and apply the same normalization to fitted centroids; this is the reference implementation's behavior (`global_kmeans.py`). The paper's Eq. 1 writes the normalized-pixel average; the implementation's second normalization is therefore recorded explicitly as an alignment choice. During micro-region merging, combine area-weighted sufficient statistics or recompute from constituent pixels, never average region means equally.
- Merge a below-threshold region iteratively into its adjacent region with the smallest Euclidean distance between unnormalized area-weighted means of normalized pixels, matching the reference `absorb_small_regions` implementation (deterministic ties). The paper describes DINO cosine similarity here; record that the reference-code Euclidean rule is authoritative for this operation. If no adjacent region exists, remove it rather than inventing a boundary. If no local-minimum seed exists inside nonempty foreground support, use one region covering that support as the reference code does. Setting the size threshold to zero disables small-region merging.
- Apply the reference `999` atomic-region safeguard only in the **prototype-fit phase**: when fitting prototypes from reference images (or the local single-image fit pool), if more than 999 regions remain after absorption, cluster region means with cosine average-linkage to 999 groups, split non-contiguous groups back into connected regions, recompute per-component sufficient statistics from the normalized feature bands (never reuse the pre-split region sums for split components), and iteratively absorb the smallest region until at most 999 remain; reindex deterministically. Query assignment uses the absorbed atomic regions directly and bypasses this cap, matching the reference global-prototype query path (`assign_regions_to_centroids`); query images may consequently have more than 999 region descriptors. Final region descriptors are computed from the phase's resulting regions and L2-normalized. Record the phase-specific cap and path in provenance.
- Cluster pooled region descriptors and assign each region one discovered cluster; categorical region labels are projected by the discrete working-resolution region map, never bilinearly interpolated. Preserve original-image coordinates and geometric prediction support.
- For the existing prediction-product contract, cluster/object scores are the mean assignment cosine mapped deterministically to `[0, 1]` by `(mean_cosine + 1) / 2`; record the mapping in `score_basis` and do not describe it as a calibrated confidence. A cluster with negative mean cosine therefore still has a valid finite product score.
- The initial model-view defaults are four RAMP orientations, RAMP width 5 pixels, watershed seed spacing 2 pixels and micro-region threshold 10 pixels. Original resolution uses these defaults (5/2/10 working-resolution pixels) when explicit pixel values are omitted; Part-DINO-only region options are documented as inactive for patch clustering. These are configurable engineering starting points, not validated insect-domain optima; pixel-valued parameters remain literal working-resolution pixels and are never implicitly rescaled. Region granularity controls atomic-region generation, is distinct from final K, and is independently exposed.
- Default atomic-region generation runs on the encoder/checkpoint model input view. Original-resolution mode generates regions on the original canvas and samples the trace-mapped spatial features with recorded geometry; categorical outputs always map back to original-image coordinates without interpolating region IDs.
- Single-image mode uses the current image's regions as its local prototype pool. This is a project adaptation of the Part-DINO-style method, not the paper's cross-image reference protocol. Cross-image mode follows the reference-set-to-query prototype lifecycle and omits Part-DINO's CLS-based category routing; the caller explicitly selects one reference selection and prototype set per run.

### K-means and prototypes

- Patch descriptors are L2-normalized before clustering. Part-DINO region descriptors are L2-normalized region means as specified above. K-means receives those normalized method-specific descriptors; fitted prototype centers are L2-normalized after fitting, and prediction assignment uses maximum cosine similarity (dot product of normalized descriptor and center). `K` has a fixed convenience default of 8, is explicitly overridable, and is never automatically inferred. K is a discovery granularity, not a claim about the biological number of parts.
- Use a deterministic, memory-conscious Euclidean K-means implementation over the complete eligible unit pool; the implementation plan fixes `n_init`, batch size, empty-cluster and zero-norm-center handling and records implementation version. The fit pool must be written/read through a bounded disk-backed float32 descriptor store and mini-batches must not require a fully materialized in-memory N×D array; never silently sample units or change the objective. Working-resolution feature construction uses bounded row bands so original-resolution Part-DINO never allocates a full H×W×C feature map; region sufficient statistics are streamed by band. Record and fail clearly on disk/resource limits. Document that the K-means objective and cosine assignment are distinct steps; do not claim cosine assignment is identical to Euclidean nearest-centroid assignment.
- A fit pool needs at least K eligible units. Non-finite descriptors or zero-norm normalized descriptors/centers are errors, not silently dropped assignments. Query images with no eligible units produce no discovered foreground region and are recorded explicitly.
- The random reference-image count is an absolute count, matching the official Part-DINO command's `--n_reference` style. Proposed default: 6000 images. If fewer are available, use all available reference images. Record requested and actual counts, selected image identities, and seed. The default 6000 is an engineering convenience drawn from the official example, not a scientific optimum.
- The full set of eligible feature units from selected reference images forms the K-means sample pool; individual units are not image-balanced or weighted in v1. If reference images yield unequal numbers of patches/regions, images with more eligible units consequently contribute more samples. Record that policy in provenance.
- Save prototypes separately with method, descriptor and normalization details, K, source checkpoint/branch, ordered feature selectors, the exact fixed aggregation recipe and output width, image preprocessing/geometry, foreground source/mask identities, region parameters where applicable, reference selection and hashes, requested/actual sample counts, random seed, and implementation identity. Reject incompatible explicit prototype loads before output activation; same source features with a different fixed aggregation recipe (for example `mean` versus `concat`) are incompatible.

## Feature inputs and fusion

Support online checkpoint extraction and compatible existing spatial-feature products. Reuse the shared spatial contracts for complete-block feature selectors/presets, prefix-token exclusion, feature identity, grid geometry, normalization, spatial products, and cache validation.

- Expose the existing `--feature-layers` and `--feature-layer-preset` selection semantics and existing fusion recipes where their inputs are fixed/available.
- First implementation accepts fixed single-stage aggregation only: single-source `per-layer` identity, or multi-source `mean`/`concat`. Learned `weighted-sum`, `same-grid` and `multi-scale` fusion are rejected with a clear unsupported message until a separately approved integration defines fitted-fusion artifact loading that preserves supervised provenance. Never train fusion weights, fabricate defaults or silently fall back to unweighted aggregation.
- Reuse the current segment feature identity, selectors, source compatibility, preprocessing, geometry and spatial-product validation. Add a region-purpose route using the same current multi-source selector/preset and cache validation contract as semantic features, without loading or importing a semantic task head; reject unsupported/mismatched products and mismatched records before output mutation.
- New discovery outputs and prototype files bind the encoder checkpoint, complete ordered feature identity, selectors, fixed aggregation and current spatial geometry/normalization contracts. Width equality alone is not compatibility.

## Foreground mask inputs

Foreground masks are method inputs, not part labels.

- **Alpha:** the workflow reads alpha as foreground only from original RGBA image pixels in an online-checkpoint run. Treat alpha > 0 as foreground and alpha = 0 as not foreground, preserving antialiased boundary pixels; validate shape and require nonempty foreground support. Feature-only `--spatial-input` runs reject alpha foreground even if RGB files exist (`use --coco-foreground` or online encoding). This does not change shared RGB reader semantics. Record the rule and source identity.
- **Feature-only spatial products:** geometric valid-support/coverage metadata is not foreground. Do not infer foreground from geometric feature support, RGB values, alpha or a feature cache.
- **COCO truth masks:** explicitly construct a foreground union from a COCO annotation source. Optional repeatable category selection filters source categories; omitted means all named categories. Use only non-crowd instance masks; crowd and explicit ignore regions are not foreground, and an empty resulting union fails foreground preflight. Record selected categories, source identity/digest and `foreground_source=coco_truth`. This is an oracle condition: single-image and cross-image discovery may use it, but product provenance and metrics must mark it and must not present results as mask-free. Ground-truth masks are never cluster labels during fitting.
- **No foreground mask:** allowed only for patch full-image clustering, represented explicitly as `foreground_source=full_image` (RGB canvas). Part-DINO-style region discovery rejects missing foreground. Do not silently call existing MaskCut discovery to generate a mask.
- Foreground selection restricts clustering; it does not assign semantic meaning to clusters. RGB values remain model input under current reader semantics. Foreground support is converted to the working level with categorical nearest-neighbor geometry so mask labels cannot bleed across boundaries.

## Output products and COCO export

The new workflow writes lossless original-size masks, per-image region/cluster records, a manifest/provenance record, optional clustering evaluation outputs, and standard COCO instances JSON. Preserve existing spatial support and source-relative identity conventions. COCO output is an interoperable export, not a replacement for private recovery/manifests.

### Shared COCO exporter

Add one shared serializer for standard COCO `images`, `annotations`, and `categories` fields, lossless RLE masks, optional polygon compatibility masks, bbox `[x, y, width, height]`, area, image dimensions/identity, deterministic IDs/order, and validation. The default RLE export remains the authoritative prediction representation and never polygonizes masks. It must not alter existing model predictions, masks, scores, or evaluation behavior. Existing `segment semantic predict` and `segment discover` call it to publish COCO JSON by default, alongside current per-image outputs, as explicitly approved in this design. Before runtime changes, the artifact-family migration record required by the artifact/table contract owner must identify exact paths/schema, readers, cleanup/recovery effects, and compatibility risk.

A shared `--coco-representation merged|components|both` control defaults to `both`. When `both` is selected, write separate COCO files for the two representations; never place a merged mask and its component masks in the same annotation collection as if they were independent objects. Semantic prediction components use the prediction's resolved `--connectivity` (default 8); new discovery components use 8-connectivity.

- **Semantic predictions:** `merged` emits one mask per image/category; `components` emits each connected component separately and identifies it as a semantic connected component, not a true instance. Preserve category IDs/names from the prediction class map. Existing semantic pixel evaluation remains authoritative; ordinary COCO instance AP must not be implied by this export.
- **Existing MaskCut discover:** preserve every original candidate identity, score, and overlap. `components` may split each candidate into connected components while carrying its source candidate ID. Do not merge overlapping candidates into one mask under the generic `merged` name; for this task merged representation means the original candidate masks, one annotation per candidate. The task adapter documents that interpretation.
- **New patch/region discovery:** `merged` emits one mask per image and discovered cluster; `components` emits connected components with the same image-local cluster identity. In cross-image mode, categories represent reusable prototype IDs under that prototype artifact. In single-image mode, use one generic `discovered-region` COCO category and store local cluster identity in a documented annotation extension field; do not create global semantic categories from image-local IDs.
- `both` produces separate files for merged and components representations.
- COCO does not represent partial prediction support. Each export therefore includes a deterministic support companion, referenced by the prediction manifest; support=0 means unavailable/ignored, support=1 means predicted background/foreground is meaningful. For full-canvas outputs, the support is full. Consumers that ignore the support companion cannot preserve this distinction.
- COCO export supports documented extension fields for `candidate_id`, `image_local_cluster_id`, `prototype_id`, score basis, and source/provenance where applicable. Standard COCO fields remain valid; extension fields preserve OTU-Former-specific identity.
- Keep PNG class labels and existing region/prediction manifests intact. Standard COCO instance AP is not a valid general measure of unlabeled cluster quality without an explicit truth-object/category correspondence contract.

### Optional polygon COCO compatibility exports

The operator approved adding an explicitly selected polygon compatibility view for tools that accept COCO polygon annotations, without changing the default lossless RLE publication.

- `--coco-mask-format rle|polygon|both` is accepted by `semantic predict`, `discover` prediction runs, and `regions`; default is `rle`. Offline evaluation leaves are not producers and reject an explicit value, just like `--coco-representation`. The option is orthogonal to `--coco-representation merged|components|both`.
- Default `rle` writes the existing `coco_instances.merged.json` / `coco_instances.components.json` files unchanged. Polygon files use `coco_instances.<representation>.polygon.json`; selecting `both` writes both format families as separate files, never mixing RLE and polygon annotations in one document. Existing filenames and RLE payloads are unchanged.
- The shared `data/coco_export.py` module owns generic polygon conversion and validation: `encode_polygon_mask(mask)` traces deterministic pixel-edge closed rings at integer coordinates `[0,width] x [0,height]`, simplifies collinear vertices, emits one polygon part per outer boundary, and returns `(polygons, filled_hole_pixels)`. Interior holes (false pixels not 4-connected to the border) are filled deterministically because standard COCO polygon lists cannot represent holes; empty masks are rejected. The adapter verifies that decoding the generated polygons reproduces the filled mask exactly before publication; mismatch fails with `polygon_roundtrip_mismatch`.
- `build_coco_document` and `write_coco_document` accept either compressed RLE objects or validated polygon lists. Polygon validation requires finite numeric coordinates, even coordinate counts with at least three vertices per part, in-bounds geometry, and decoded bbox/area equal to the document fields. The serializer keeps deterministic ordering/bytes and atomic replacement. Task adapters never recompute model masks; they convert the already-published RLE masks and preserve extension identities, scores, category mapping, support companions, and partial/failed row rules.
- `prediction_manifest.json`'s `coco_exports` gains `mask_format` for new products (`rle`, `polygon`, or `both`). RLE exports keep existing keys `merged`/`components`; polygon exports use `merged.polygon`/`components.polygon` with their own paths, SHA256 digests and counts. Historical manifests lacking `mask_format` remain readable as RLE exports. When polygon format is selected, `coco_exports` records `polygon_fidelity="exact_or_holes_filled"` and each polygon entry records `hole_annotation_count` and `filled_hole_pixels`; polygon file `info.otuformer` records the same fidelity/counts. An annotation whose holes were filled carries extension fields `polygon_fidelity="holes_filled"` and `filled_hole_pixels`, with `bbox`/`area` recomputed for the filled polygon; other polygon annotations contain no added fidelity extension. RLE files remain byte-for-byte their original mask geometry. `open_predictions`, `recovery.publish` and `preflight_resume` authenticate every listed file regardless of format. A polygon conversion or write failure prevents manifest publication; partial prediction products still authenticate exports for successful rows.
- Polygon JSON remains an additive compatibility artifact, not an alternative authoritative mask or evaluation input. Semantic/discover/region labels, support, native `regions/*.json`, RLE exports and numerical behavior remain unchanged.

### Optional inspection exports for region predictions

The operator approved extending the shared segment inspection exports to the `regions` prediction leaf (online local, cross-image and prototype-reuse modes; offline `--predictions` evaluation rejects explicit values), while preserving existing `discover` and `semantic predict` defaults and existing display modes.

- `regions` accepts the shared `--save-object-crops none|separate|sheet|megacrops`, `--megaregion-distance-px` (default 5.0), `--save-masked-image none|black|binary|color`, `--save-overlay none|color|color-fill|monochrome`, and `--output-bbox-format xywh|xyxy` options in `Output and safety`.
- `--save-masked-image color` paints each class or cluster with the existing deterministic class palette on a black canvas (background label 0 black, unsupported checkerboard retained) and needs no original RGB, so it works from a spatial cache. Existing `black` and `binary` semantics are unchanged; only `black` needs original RGB.
- `--save-overlay color-fill` blends each class or cluster over original RGB at alpha 0.45 and then draws the existing class-colored contours and IDs. Existing `color` and `monochrome` semantics are unchanged; all non-`none` overlay modes require original RGB and matching image identity, so cached sources require explicit `--input-images-dir` before output mutation.
- Region crops correspond to existing `MaskObject` identities: one 8-connected cluster component per crop in `separate`; `sheet` and `megacrops` preserve component offsets and union alpha exactly like the shared exporter. Crops and RGB-dependent modes require original RGB; RGB-independent `binary`/`color` masked exports work without images. Export settings are recorded in region provenance and standard manifest `images[].exports` / `objects.csv` fields while masks, RLEs, COCO files, scores and evaluation semantics are unchanged.

## Optional truth and evaluation

Evaluation is optional and runs in the same `regions` command; there is no separate evaluation subcommand in this scope. The command supports both same-run evaluation and offline `--predictions` evaluation of a saved product without rerunning feature extraction or prototype fitting. Evaluation must not fit prototypes or choose K from the truth.

- Support existing COCO polygons and compressed/uncompressed RLE through the shared reader. Reuse segment annotation completeness/void/crowd/ignore and `confirmed_empty` contracts. Partial/unknown rows cannot supply known background, explicit void/crowd/conflict pixels remain excluded, and unanswered completeness never silently turns annotations into complete background.
- Require an explicit truth-category mapping or selected categories when COCO truth has multiple categories. Truth labels are evaluation-only. COCO foreground masks passed as model input are separately marked `coco_truth` oracle, including cross-image mode.
- Formal evaluation covers all truth-valid pixels in the required population: for a declared-complete scope that includes known background; for an explicitly annotated-only/unknown-completeness scope only explicitly labeled pixels (with scope recorded) or background-inclusive evaluation is refused. The evaluation unit is valid pixels in the original-resolution prediction label map and truth-category map. Prediction geometric support must cover every truth-valid pixel; missing support makes formal coverage incomplete rather than shrinking the denominator. Report requested/eligible/covered/missing counts and status.
- Report pooled metrics over all eligible pixels and per-image metrics followed by an unweighted macro average. Per-image undefined cases are unavailable, not silently zero; report valid-image counts, per-class support, eligible support and excluded/void coverage. A per-image metric undefined for that image is excluded from that metric's macro denominator.
- In cross-image prototype mode, pooled clustering metrics use stable prototype IDs. In single-image mode, pooled clustering metrics use composite `(image_key, local_label)` identities so equal numeric local IDs from different images are not conflated; this is a partition over pooled pixels, not directly comparable to cross-image prototype metrics. Per-image macro metrics use image-local labels. Predicted background 0 participates as a label where its supported pixels exist; it is not one of the K discovered clusters.
- Reuse clustering metric primitives where their inputs match: NMI, ARI, AMI and Purity are label-permutation invariant. Do not reuse image-embedding Silhouette semantics as a pixel metric. Pin an explicit availability decision table in the plan/Gate A: NMI/ARI/AMI require at least 2 valid pixels and at least 2 present truth classes and 2 present predicted labels; Purity and matched IoU/Dice are defined for any positive valid-pixel set; unavailable cases are never silently zero. Empty pools, confirmed-empty/background-only rows, one-pixel rows, one-class/one-label partitions, no macro contributors and incomplete coverage each have defined statuses/reasons and macro denominators.
- Known background participates only when the existing annotation-completeness contract declares the relevant image/category scope complete. The truth-class set is the classes with valid support in the evaluation population; background is included only where known under completeness.
- Also report cluster-to-label matched pixel diagnostics (at minimum mIoU and Dice) using one-to-one Hungarian assignment maximizing total IoU. Each image solves its own assignment over truth classes present and predicted labels present (including background 0 when present). Matched pair IoU/Dice is computed on pixel counts; unmatched slots contribute zero. Both per-image and pooled denominators are image-stratified: `per_image = sum(matched IoU_i or Dice_i) / max(truth_classes_i, predicted_labels_i)` and `pooled = sum_i(matched IoU_i or Dice_i) / sum_i max(truth_classes_i, predicted_labels_i)`. A missing cluster/label or truth class adds a zero slot. This is not a single global class mapping. The mapping is post-hoc evaluation only; never apply it to prototype fitting or prediction labels.
- For a prediction selection that overlaps prototype reference images, record and report the overlap and label its metrics `in_reference`/in-sample. Oracle foreground input is a separate explicit condition. Do not describe either condition as independent held-out generalization.
- Generate metrics CSVs and per-image records through task-specific evaluation functions. Do not call all output `coco_metrics.csv` if metrics are clustering/matched-pixel metrics rather than official `COCOeval` metrics.

## Compatibility, safety, and provenance

- Existing `segment discover` and `segment semantic predict` continue writing their current prediction masks, per-image region files, manifests, and metrics. Default COCO export is additive; numerical predictions and existing evaluation semantics remain unchanged. The artifact-family migration inventory and external-consumer compatibility decision are recorded in the plan Artifact Gate A (including the external-consumer uncertainty decision dated 2026-12-18: accept additive change with documented mitigation; defer external-tool verification). Published COCO files are included in the recovery/publication receipt and verified by complete product reads; deletion or tampering is detected, and partial products are not accepted as complete evaluation inputs.
- The new command follows the CLI output/run-logging and artifact/table owners: preflight rejection creates no output or log, persistent records use the established command log path, per-image detail stays in tables/manifests, and no completion receipt is emitted before required COCO/provenance publication succeeds. Online region prediction runs support the shared in-place `--resume` journal contract (incompatible with `--overwrite`; unchanged input binding and reuse of verified completed rows) and show terminal progress for reference fitting and prediction rows; offline evaluation uses a separate output directory.
- New discovery outputs bind input image identities and hashes, feature source/checkpoint identity, layer selection, fusion recipe/artifact, mask source and identity, geometry/resolution mode, method, K, region-generation parameters, prototype identity, reference/query overlap, random seed/sample count, and evaluation truth/completeness settings.
- Validate all source mappings, COCO category selection, image/mask dimensions, feature identities, destination safety, and prototype compatibility before clearing or activating output paths.
- Predictions are lossless and in original coordinates. A discovered cluster is a region group, not an object instance or biological part label. Preserve candidate overlap where it exists.
- COCO annotations and extension IDs are deterministic for a fixed input/configuration. Export failure must not publish a completion receipt that implies the COCO product is complete.

## Documentation and architecture impact

- Add an independent design owner for the new discovery workflow and reference the existing owners for shared training, spatial fusion, artifacts, COCO annotation decoding, output safety, logging, and testing contracts. Do not duplicate those normative policies.
- Extend the master architecture design's downstream ownership description only if its concise directory-level description needs to name the new capability; do not turn it into a file inventory.
- Update both English and Chinese `downstream-segment` command manuals, concise CLI help, README entry points if the command index is affected, and `skills/otuformer-workflow/` plus its tests for the new command and COCO exports only after runtime behavior is implemented. Keep detailed contracts in the command manual and respect the documentation-conventions and workflow-skill owners.
- No dependency addition or external code vendoring is authorized by this design. Implement the RAMP + watershed algorithm from the paper description in project-owned code; verify correctness with synthetic cases. Verify license implications before any future external code reuse.

## Acceptance outline

Implementation planning should include targeted evidence for:

1. Patch mode with and without alpha/COCO support; verify only valid support participates when a mask exists and full-image mode is clearly recorded when absent.
2. Part-DINO-style RAMP/watershed generation with alpha and COCO masks, model-view and original-resolution geometry, micro-region merging, and mapping to original coordinates.
3. Deterministic K-means fitting, absolute `n_reference` sampling (including fewer-than-requested), saved/reloaded prototypes, cosine assignment, compatibility rejection, and recorded reference/query overlap.
4. Online checkpoint and compatible spatial product paths; supported layer selectors/presets and fixed aggregation identities; reject learned fusion routes with an unsupported message rather than fitting or silently changing weights.
5. Optional truth handling, annotation completeness/void semantics, prediction-support coverage, pooled and per-image metrics, NMI/ARI/AMI/Purity, Hungarian matched mIoU/Dice, undefined cases, oracle foreground marking, and in-reference status.
6. COCO validity and deterministic IDs/order for semantic merged/components/both, MaskCut candidates/components, and local/cross-image discovered clusters; ensure two `both` files are separate and current masks/manifests values remain unchanged.
7. Safe output behavior, failure publication and provenance appropriate to the existing artifact contracts; no success receipt if required COCO output is incomplete. Online region prediction runs support shared in-place `--resume`; offline evaluation remains separate.
8. Focused tests and relevant downstream integration gates under the development-testing policy, including CLI schema/help, bilingual manual and workflow Skill checks. Full-suite, accelerator, large-data, performance and scientific-effect evidence must be reported separately; engineering acceptance is not a claim of biological validity.

## Decisions left to implementation planning

- Exact option names and applicability among single-image, cross-image, prototype-load and offline-evaluation modes.
- Exact region option names, original-resolution default-or-explicit pixel parameters, Part-DINO-only option labeling and marker-controlled watershed primitive using existing dependencies.
- Exact filenames, keys and schema-level representation names for the two COCO exports and region prediction manifests.
- K-means implementation details (`n_init`, minibatch/batch mode, empty-cluster and zero-center handling) consistent with existing dependencies and reproducibility needs.
- Resolved before implementation in the plan Artifact Gate A: artifact-family migration inventory and external-consumer uncertainty decision (accept additive files/manifest key with documented mitigation, defer independent external-tool verification).

These are implementation-level decisions unless investigation shows they alter the agreed product boundary, in which case return to the operator before implementation.
