# OTU-Former Extract Feature Visualization Design

Date: 2026-11-28
Status: Historical visualization delivery decisions remain recorded below. The operator approved the **2026-12-12 multi-layer representation amendment** and documentation updates; that amendment is not implemented and does not authorize implementation, schema changes, commits or publication.

## Intent

Extend `otuformer extract` so researchers can inspect the global and spatial features already produced by OTU-Former. The primary purpose is reproducible representation inspection and comparison of checkpoints/layers, not to claim biological homology, part recognition, or segmentation quality from visualizations alone.

The work builds on the existing image-level `embeddings.csv` and spatial feature-grid outputs. It must preserve their current meanings and provenance. The master architecture and product constraints are in the [OTU-Former design](2026-03-29-otuformer-design.md), especially its distinction between global barcode, spatial feature grid, and task outputs, and its warning that visual similarity is not biological interpretation.

## Goals

- In embedding mode, write all-pairs cosine similarity values for the exact image-level vectors written to `embeddings.csv` and render a global cosine similarity heatmap from that matrix.
- In spatial mode, add per-image, per-selected-layer maps from the complete spatial feature grids: PCA RGB maps, query-patch cosine similarity maps, and optional CLS-to-patch attention maps.
- Optionally overlay or restrict displayed spatial maps with COCO annotations, including a default union of all category/instance masks and optional category selection.
- Make feature layer, preprocessing, mask source, coordinate mapping, and ordering reproducible in output provenance.

## Non-goals

- Reimplement downstream query/gallery retrieval in `extract`; use `otuformer downstream classify retrieve` for that workflow.
- Add a universal visualization framework, interactive viewer, patch clustering, cross-image patch matching, or new attention/CAM algorithms.
- Treat attention, PCA color, cosine similarity, or mask overlays as model explanations, segmentation predictions, or evidence of anatomical homology.
- Change training objectives or checkpoint formats. Existing defaults remain unchanged; explicit new representation controls are governed by the approved 2026-12-12 amendment, not by the original visualization-only scope.
- Add global PCA/t-SNE projections or additional dense visualization families in this work.

## Approaches Considered

1. **Focused extract diagnostics (selected).** Add global all-pairs cosine matrix and heatmap, plus spatial PCA, query-patch similarity, and CLS attention maps. Optional COCO masks annotate the resulting spatial displays. This reuses extract's outputs and supports the supplied datasets without introducing a downstream task framework.
2. **Task-oriented mask evaluation.** Build visualizations around part masks and report feature localization/segmentation-style metrics. This would answer a different research question and needs explicit evaluation protocols and claims; it is outside this visualization-only scope.
3. **General visualization platform.** Support many projection, matching, clustering, and interactive modes. This would add broad configuration and interpretation burden before concrete consumers exist, contrary to the master design's instruction not to build empty frameworks.

The focused diagnostics approach was selected to inspect representations and compare runs while retaining the distinction between exploratory visualization and task evidence.

## Output Modes and Sample Alignment

`extract` currently has mutually exclusive embedding and spatial output kinds. This design does not require a combined embedding-plus-spatial extraction mode. Global all-pairs similarity and its heatmap belong to embedding output, where the exact vectors and IDs in `embeddings.csv` are available. PCA, query-patch similarity, and attention maps belong to spatial image extraction or spatial artifact reading, where complete patch grids and layer metadata are available. A saved spatial product may be read to generate PCA and query-patch cosine maps without rerunning the model. CLS attention maps require a model-based spatial extraction that exposes the requested attention weights; a saved spatial product cannot reconstruct them unless a future product version explicitly stores those weights. A spatial product cannot generate the global matrix unless it separately contains the exact embedding vectors, which the current spatial product does not promise.

For comparisons across the two modes, use the same checkpoint, compatible requested image selection (including the same `--label-csv` selection and order), and record each mode's own preprocessing/output provenance. Align products by stable image ID, never by incidental row order or filename basename alone. Each mode remains independently reproducible and may be run separately; equality of checkpoint, image bytes, or preprocessing must be established from provenance rather than assumed. Repeated extraction is intentionally in scope; a combined mode or cross-product runner is not.

## Global Similarity Outputs

- Compute cosine similarity for every pair of rows in the corresponding published embedding table. Current and single-output runs use `embeddings.csv`; the approved 2026-12-12 amendment adds one table and independent matrix/heatmap set per layer for multi-layer `per-layer` output. The compared vectors are exactly those written in that table; no separate feature-source selector is introduced.
- The similarity matrix is opt-in and carries stable image IDs on both axes. It is a symmetric all-pairs matrix, including diagonal self-similarity. `--similarity-max-images` defaults to `0` (disabled); a positive value enables the matrix and heatmap and bounds the selection, and a disabled run records `not_requested` without writing files. Heatmap options require a positive value.
- Render a similarity heatmap from the same matrix when the selected image count is at most 200. Its default ordering is the embedding/input row order. An option enables hierarchical-clustering leaf order based on cosine distance (`1 - cosine similarity`). The chosen linkage/order procedure must be recorded so a display can be reproduced. Reordering is visual only and does not create clusters or morphOTUs. Above the display limit, retain the complete matrix and report the heatmap as skipped; do not subsample or reorder a subset implicitly.
- `--label-csv` already selects the image subset and order for embedding extraction; no additional subset selector is needed. The all-pairs implementation must define an explicit supported sample/resource limit and behavior above it in the implementation plan. The limit must be checked before allocating the dense matrix; never silently downsample or omit matrix rows. The heatmap display cap is 200 images and is separate from matrix generation: above the cap, skip the heatmap and record the selected count, cap and reason while preserving the complete matrix.
- Do not add top-k output to extract. The existing downstream retrieve command already provides query/gallery nearest-neighbor rows; duplicating it would blur the all-pairs diagnostic and retrieval workflows.
- Matrix axes must match every row and ID in the final published `embeddings.csv`. If any published vector is unavailable, non-finite or zero-norm, retain the existing extraction result and `embeddings.csv`, mark the matrix and heatmap unavailable with the reason, and do not publish a partial matrix or silently drop rows. Similarity visualization failure does not turn an otherwise valid embedding extraction into a failed extraction.
- Similarity values are representation similarities, not calibrated probabilities or taxonomic distances.

## Spatial Visualizations

Current behavior and the new default `per-layer` mode produce separate per-image outputs for every requested `--feature-layers` entry. The 2026-12-12 amendment also permits explicit concat/mean: PCA and query similarity then use the single final fused grid, not an implicit per-source visualization. Record each output representation and its complete normalization/aggregation provenance. Omitted feature selection retains the existing spatial default. Attention remains per source block rather than per fused representation.

Use the existing `--cpus` convention to bound CPU work. After model inference has produced the required per-image features/attention, the bounded per-image/layer visualization job includes feature postprocessing, any required COCO polygon/RLE/bbox decoding and mask-to-grid mapping, overlay/filter composition, and figure rendering. The setting also caps PyTorch/MKL CPU threads to avoid nested oversubscription, consistent with existing command semantics. `--cpus <= 0` leaves PyTorch's thread count unchanged under the shared runtime convention and uses one visualization worker. Do not parallelize or duplicate model inference across workers. Keep at most `--cpus` jobs in flight for positive values (one for nonpositive values); retained grids, decoded masks, and rendered figures owned by queued/running jobs must be bounded by that limit, and do not keep an unbounded decoded-mask cache. Collect/publish manifest entries and artifacts in deterministic input-ID/layer order regardless of completion order. A per-image/layer visualization error is recorded and does not cancel independent jobs.

### PCA RGB map

For each image and selected layer, fit PCA to that image's patch feature vectors and map the first three components to RGB over the patch grid. Scale each component independently to `[0, 1]` by min-max scaling within that image/layer; use singular-value numerical rank to exclude absent components and set their RGB channels to `0.5`; rank zero is unavailable. This is a within-image view of local feature variation; colors are not directly comparable across images or independent PCA fits. The PCA fit uses patch features, not a mask-filtered feature set. Masks can overlay the map or restrict which regions are displayed, but must not silently alter PCA values. If a per-image PCA is degenerate, report it and do not emit a misleading map.

### Query-patch cosine similarity map

For each image, accept one query point through a coordinate CSV. Coordinates are integer original-image pixel indices: (0,0) is the center of the upper-left pixel, converted to internal edge coordinates before mapping. Map each point through the actual preprocessing and patch-grid geometry, assign exact internal edges to the patch on their right or below, identify the corresponding patch, and compare its feature vector with every patch in the same image using cosine similarity. Mark the mapped query patch in the output. Missing or invalid coordinates are reported; do not invent a query point. Interactive clicking and multiple query points per image are out of scope.

The coordinate CSV contract is `image,x,y`, with at most one row per selected image. The mapping must account for resize/crop/pad behavior; the red cross denotes the selected query patch, not a training label or model input. The visualization manifest records per image whether the coordinate row was absent, invalid, out of view, or mapped successfully; successful entries include the original coordinate and resolved patch row/column. It need not duplicate the full CSV.

Zero-norm non-query patches have undefined cosine and are transparent, distinct from valid orthogonal patches. Source-space PCA/query/attention PNGs are original-size RGBA layers; query/attention axes and colorbars belong only to view-space reports. Polygon and RLE support use the same COCO raster semantics. Display-only annotation dimension mismatches are reported without suppressing feature extraction.

### CLS-to-patch attention map

Captured attention is spooled to temporary files, loaded only for bounded view jobs and removed afterward; selected layers that cannot expose attention still produce features. Attention maps are opt-in and independently requested; they are not required for PCA or cosine-map generation. For each requested layer, visualize CLS-to-patch attention weights averaged across heads and mapped to that layer's patch grid. Record the layer and head aggregation. This is attention allocation and is not equivalent to CAM, cosine similarity, or causal attribution. CAM remains a separate command using activation/gradient-based algorithms and target layers.

If attention is unavailable for a backbone or selected layer, report that layer's attention map as unavailable and continue producing other requested map types and layers. A source attention map with no visible patch is unavailable rather than an all-transparent PNG; this does not affect captured-weight availability or a requested view-space report. An attention limitation must not fail feature extraction or suppress PCA/similarity maps. If none of the requested layers can provide the requested attention product, the run still completes with an explicit unavailable status rather than writing a substitute signal. Implementation must verify attention semantics and must not label an approximation as attention.

## COCO Mask Behavior

- Masks are optional. Without annotation input, produce feature visualizations without overlays or region filtering.
- Default mask source is polygon/RLE segmentation. Bounding boxes are available only through an explicit source choice; do not silently fall back from absent/invalid segmentation to bbox.
- By default, combine all valid annotation instances/categories for an image into one union mask. An optional category selector filters annotations before the union. Distinguish `no matching annotation` from `invalid source geometry/segmentation` and from `valid mask with empty mapped support`; report each status. For all three, retain the underlying feature visualization when possible and do not silently substitute bbox for segmentation.
- Map source masks onto the displayed feature grid through the same recorded source-to-view geometry used for image preprocessing and the declared patch-grid lattice. Do not resize a source mask directly to the grid when crop/pad geometry exists. Pixels outside the transformed valid image support remain outside the mask. The mask-to-grid sampling rule must be explicit and tested against asymmetric synthetic masks so shifts, crops, and padding cannot pass by visual plausibility alone.
- A source image dimension mismatch against the COCO image record is a geometry error for that annotation: skip its overlay/filter and report; do not stretch the mask to fit. Malformed/out-of-bounds segmentation geometry is invalid and reported separately from no matching annotation. A valid source mask that lies wholly outside the preprocessed field of view, or maps to no feature-grid support, is an empty mapped mask; report it and do not apply it as a filter.
- Support overlay and optional region display/filtering for spatial maps. Filtering controls displayed map regions only; it does not alter extracted features, PCA fitting, cosine values, or attention values.
- Preserve the COCO source role and source-local annotation IDs, annotation-to-image identity and original image geometry. Store the declared dimensions separately from the original COCO fields. Validate COCO image references and segmentation geometry; do not match annotations by basename when that could be ambiguous.
- These masks are annotations, not model predictions. Visualization is not a segmentation metric or a claim that the representation encodes the named part.

## Outputs and Provenance

Keep existing `embeddings.csv`, spatial feature artifacts, and evaluation products backward-compatible. Add clearly named outputs for the global similarity matrix and heatmap, and a spatial visualization directory with per-image/per-layer PCA, similarity, and attention figures. Exact filenames, formats, and whether numeric per-patch maps are also persisted are implementation decisions for the plan.

The matrix and heatmap are opt-in (positive `--similarity-max-images`); a disabled run records `not_requested` and writes no similarity files.

Record enough provenance to identify the checkpoint/model, input selection and stable IDs, embedding kind for the global matrix, feature layers and normalization, preprocessing/input geometry, CPU worker/thread setting, query-coordinate source and mapping, mask annotation file and source/category selection, and heatmap ordering method. For each selected image, record coordinate status and (when mapped) original x/y plus resolved patch row/column; do not duplicate the coordinate CSV. Logs and run records must distinguish requested settings from resolved geometry, following the master design's provenance conventions.

## Compatibility and Interpretation Constraints

- Existing extraction defaults and outputs must retain their current numerical and layout semantics.
- Source layers and aggregation consistently determine the final representations used for spatial PCA and similarity. Attention is tied to the selected real source blocks wherever the backend exposes the specified weights; never synthesize attention from fused features.
- Global matrix rows/columns must align exactly with `embeddings.csv` IDs and row order before optional heatmap reordering.
- Mask failures must not alter feature extraction or silently change the selected geometry source.
- DINOv3-style PCA and similarity maps are inspection techniques. Their visual appearance does not establish semantic localization or cross-image correspondence.

<a id="approved-representation-aware-diagnostics-amendment--2026-12-12"></a>

## Approved representation-aware diagnostics amendment — 2026-12-12

The representation/norm/ONNX authority is [spatial feature design §13](2026-11-12-spatial-geometry-features-design.md#13-approved-multi-layer-cls-and-spatial-representation-amendment--2026-12-12). Shared `--feature-aggregation per-layer|concat|mean` defaults to `per-layer`; concat/mean require at least two distinct resolved source layers, while a single layer uses per-layer. Backbone and L2 positions are independently explicit. This supersedes the original no-fusion visualization restriction only when the new controls are explicitly selected. Alternatives rejected: CLS-only fusion (inconsistent interfaces), mandatory mean/concat (changes existing spatial defaults). No combined embedding/spatial command is added.

- **CLS per-layer:** for multiple layers, consume each `layers/blocks.<index>/embeddings.csv` independently and write its existing matrix/heatmap/order artifacts beside it. `<index>` is the true block index, not selection order: `blocks.11` writes `layers/blocks.11/embeddings.csv`. Do not publish a root substitute embedding table or cross-layer matrix. A single selected layer, concat or mean uses root `embeddings.csv` and ordinary root diagnostics. Metrics/UMAP are likewise representation-specific, using the same image IDs, labels and order.
- **Availability and cost:** keep existing diagnostic defaults and eligibility. UMAP is default-on and controlled by `--disable-umap`; supervised metrics/kNN cross-validation run when labels satisfy existing eligibility rules, with no metric-disable option. These diagnostics repeat for each eligible table; with L independent equal-size layers, these add approximately L times the corresponding single-table work, as does opt-in similarity. Sequential execution limits concurrent auxiliary memory, not total cost, and is not a measured throughput guarantee. Opt-in similarity and existing resource/display caps apply independently to each table. Process representations sequentially, never run different tables' diagnostics concurrently or retain all dense matrices. A failed optional diagnostic records its representation and reason, cleans only its files, and does not suppress valid vectors or unrelated layers. Never drop rows, substitute another layer or silently downsample. Validate requested input controls before output mutation as today.
- **Spatial fused representations:** PCA, query cosine and frozen spatial evaluation consume the actual saved concat/mean grid. Use representation IDs in report entries/filenames, with source layers and effective stages in provenance; a fused ID is not a real block path. Preserve source/view geometry, masks, coordinate statuses, PCA rank rules, matching protocol and CPU/job bounds. `per-layer` retains existing per-layer diagnostics. Saved reads reproduce their sealed representation without reaggregation or normalization.
- **Attention exception:** checkpoint attention remains per actual source block for every aggregation mode, using the existing capture/verification path. Do not concatenate or average attention because features were fused. Attention availability is separate from fused PCA/query/evaluation availability; ONNX/stored reads still report unavailable unless actual weights are exposed/stored. No attention graph export is included.
- **ONNX:** feature processing is fixed at export, including CLS/spatial output names/order and aggregation/norm stages. Extract diagnoses all declared final outputs with the same semantics as checkpoint extraction, not only output zero. It inherits the graph contract and rejects conflicting explicit options. Legacy graphs retain their meaning.
- **Publication:** per-representation auxiliary output statuses and hashes belong to the one run record. Preserve image-level data selection/mapping, sealed spatial identity and source-product immutability. The representation-aware storage/ONNX schema proposal is specified in feature design §13.5 and the standalone plan; approval must cover that proposal before implementation.

The [standalone multi-layer feature plan](../plans/2026-12-12-multilayer-feature-extraction.md) sequences shared representation, extraction/export and diagnostic tasks together. Previous plans remain historical and unchanged. Current manuals/Skill are not edited for an unimplemented design; the task delivering each changed surface updates its corresponding bilingual command reference and runtime-derived guidance. README remains navigation, not a second parameter reference.

## Open Implementation Details

The implementation plan should settle exact option names and applicability, coordinate CSV schema, output formats and filenames, plot sizing/capping behavior, clustering linkage and deterministic tie behavior, COCO polygon/RLE decoding dependencies already available in the project, and how attention weights are exposed by the supported backbone. Per-image CPU visualization work uses the existing `--cpus` setting with bounded concurrency and deterministic output ordering. These details must preserve the decisions above and be covered by focused tests for geometry mapping, IDs/order, mask merging/filtering, degenerate PCA, and deterministic reordering.

## Implementation decisions (2026-11-29)

The plan left filenames and formats open; these are the settled choices, recorded after the operator review:

- **Matrix files.** `similarity_matrix.csv` (an `id` column plus one column per image, 6 decimals) and `similarity_matrix.npy` (float64) share one row/column order. The separate `similarity_ids.csv` was dropped: the CSV is the axis record, and provenance stores both paths, the shape and the observed min/max/mean.
- **Similarity range.** Cosine similarity keeps its `[-1, 1]` meaning; the heatmap colour scale stays fixed there, the observed range is recorded rather than assumed non-negative, and negative values are documented as normal.
- **CPU policy.** `--cpus` (default 12) caps PyTorch/MKL threads in every extraction mode and bounds in-flight spatial visualization jobs; `<=0` leaves PyTorch's thread count unchanged and uses one visualization worker. The value is logged in both modes.
- **Help layout.** The spatial storage, evaluation and visualization options live in one help panel, `Spatial output and diagnostics`, ordered after `Embedding output and evaluation`; shared input/feature/runtime/output panels retain their canonical titles. For this leaf `--model-name` is in Input and identity and `--tta-scales` is in Feature source.
- **Heatmap availability.** At or below 200 images the heatmap renders; above the cap it is skipped with count/cap/reason, and a selection below two images records a skipped heatmap instead of a degenerate 1x1 figure.
- **Attention.** Checkpoint extraction captures CLS-to-patch attention from each selected block's own `qkv`/`q_norm`/`k_norm`/`scale` on the pre-block (post-`norm1`) tokens, averages heads, and verifies the captured row against the block's CLS attention output. ONNX graphs and stored-product reads have no weights and report per-layer `unavailable`; no substitute signal is labeled attention. (Supersedes the earlier "no source exposes weights" note.)
- **Map coordinate frame (2026-11-29, operator).** `--spatial-map-space source|view|both` chooses the canvas: `source` (default) warps each view raster through the recorded geometry onto the original-image canvas (non-view areas transparent) and places mask/query in original-image pixels; `view` keeps the preprocessed square view; `both` writes each figure twice. The feature values and sampling are unchanged.
- **Mask category matching (2026-11-29).** Category ids and names compare case-insensitively, and an unmatched selection reports the available names instead of silently producing no overlay.
- **Progress reporting (2026-11-29).** Spatial feature extraction (`Spatial features`), evaluation-view storage (`Evaluation views`), diagnostics (`Spatial diagnostics`) and map rendering (`Spatial maps`) use the project's `tqdm` convention through the run logger, which routes progress to the terminal and keeps `logs/extract.log` free of progress updates.
- **Mask application.** `--spatial-masks` annotates every rendered map kind (PCA, query cosine, attention); each manifest map entry records its `mask_status`, and a visualization failure removes the files this attempt wrote.
