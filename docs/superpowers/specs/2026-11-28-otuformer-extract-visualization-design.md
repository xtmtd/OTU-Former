# OTU-Former Extract Feature Visualization Design

Date: 2026-11-28
Status: Draft for user approval; implementation is not authorized by this document alone.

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
- Change training objectives, checkpoint formats, existing embedding values, or spatial feature extraction contracts.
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

- Compute cosine similarity for every pair of rows in the current extraction's `embeddings.csv`. The compared vectors are exactly the vectors written there; no separate feature-source selector is introduced for this calculation.
- The similarity matrix is enabled by default and carries stable image IDs on both axes. It is a symmetric all-pairs matrix, including diagonal self-similarity.
- Render a similarity heatmap from the same matrix when the selected image count is at most 200. Its default ordering is the embedding/input row order. An option enables hierarchical-clustering leaf order based on cosine distance (`1 - cosine similarity`). The chosen linkage/order procedure must be recorded so a display can be reproduced. Reordering is visual only and does not create clusters or morphOTUs. Above the display limit, retain the complete matrix and report the heatmap as skipped; do not subsample or reorder a subset implicitly.
- `--label-csv` already selects the image subset and order for embedding extraction; no additional subset selector is needed. The all-pairs implementation must define an explicit supported sample/resource limit and behavior above it in the implementation plan. The limit must be checked before allocating the dense matrix; never silently downsample or omit matrix rows. The heatmap display cap is 200 images and is separate from matrix generation: above the cap, skip the heatmap and record the selected count, cap and reason while preserving the complete matrix.
- Do not add top-k output to extract. The existing downstream retrieve command already provides query/gallery nearest-neighbor rows; duplicating it would blur the all-pairs diagnostic and retrieval workflows.
- Matrix axes must match every row and ID in the final published `embeddings.csv`. If any published vector is unavailable, non-finite or zero-norm, retain the existing extraction result and `embeddings.csv`, mark the matrix and heatmap unavailable with the reason, and do not publish a partial matrix or silently drop rows. Similarity visualization failure does not turn an otherwise valid embedding extraction into a failed extraction.
- Similarity values are representation similarities, not calibrated probabilities or taxonomic distances.

## Spatial Visualizations

Each requested `--feature-layers` entry produces separate per-image outputs. The selected layer and its existing normalization/provenance are recorded. When the option is omitted, use the existing spatial extraction default. Do not concatenate layers for a visualization.

Use the existing `--cpus` convention to bound CPU work. After model inference has produced the required per-image features/attention, the bounded per-image/layer visualization job includes feature postprocessing, any required COCO polygon/RLE/bbox decoding and mask-to-grid mapping, overlay/filter composition, and figure rendering. The setting also caps PyTorch/MKL CPU threads to avoid nested oversubscription, consistent with existing command semantics. `--cpus <= 0` leaves PyTorch's thread count unchanged under the shared runtime convention and uses one visualization worker. Do not parallelize or duplicate model inference across workers. Keep at most `--cpus` jobs in flight for positive values (one for nonpositive values); retained grids, decoded masks, and rendered figures owned by queued/running jobs must be bounded by that limit, and do not keep an unbounded decoded-mask cache. Collect/publish manifest entries and artifacts in deterministic input-ID/layer order regardless of completion order. A per-image/layer visualization error is recorded and does not cancel independent jobs.

### PCA RGB map

For each image and selected layer, fit PCA to that image's patch feature vectors and map the first three components to RGB over the patch grid. Scale each component independently to `[0, 1]` by min-max scaling within that image/layer; if a component is constant, set its entire RGB channel to `0.5` so output remains finite and neutral. This is a within-image view of local feature variation; colors are not directly comparable across images or independent PCA fits. The PCA fit uses patch features, not a mask-filtered feature set. Masks can overlay the map or restrict which regions are displayed, but must not silently alter PCA values. If a per-image PCA is degenerate, report it and do not emit a misleading map.

### Query-patch cosine similarity map

For each image, accept one query point through a coordinate CSV. Coordinates are in original-image pixels, with the origin at the upper-left. Map each point through the actual preprocessing and patch-grid geometry, identify the corresponding patch, and compare its feature vector with every patch in the same image using cosine similarity. Mark the mapped query patch in the output. Missing or invalid coordinates are reported; do not invent a query point. Interactive clicking and multiple query points per image are out of scope.

The coordinate CSV contract is `image,x,y`, with at most one row per selected image. The mapping must account for resize/crop/pad behavior; the red cross denotes the selected query patch, not a training label or model input. The visualization manifest records per image whether the coordinate row was absent, invalid, out of view, or mapped successfully; successful entries include the original coordinate and resolved patch row/column. It need not duplicate the full CSV.

### CLS-to-patch attention map

Attention maps are opt-in and independently requested; they are not required for PCA or cosine-map generation. For each requested layer, visualize CLS-to-patch attention weights averaged across heads and mapped to that layer's patch grid. Record the layer and head aggregation. This is attention allocation and is not equivalent to CAM, cosine similarity, or causal attribution. CAM remains a separate command using activation/gradient-based algorithms and target layers.

If attention is unavailable for a backbone or selected layer, report that layer's attention map as unavailable and continue producing other requested map types and layers. An attention limitation must not fail feature extraction or suppress PCA/similarity maps. If none of the requested layers can provide the requested attention product, the run still completes with an explicit unavailable status rather than writing a substitute signal. Implementation must verify attention semantics and must not label an approximation as attention.

## COCO Mask Behavior

- Masks are optional. Without annotation input, produce feature visualizations without overlays or region filtering.
- Default mask source is polygon/RLE segmentation. Bounding boxes are available only through an explicit source choice; do not silently fall back from absent/invalid segmentation to bbox.
- By default, combine all valid annotation instances/categories for an image into one union mask. An optional category selector filters annotations before the union. Distinguish `no matching annotation` from `invalid source geometry/segmentation` and from `valid mask with empty mapped support`; report each status. For all three, retain the underlying feature visualization when possible and do not silently substitute bbox for segmentation.
- Map source masks onto the displayed feature grid through the same recorded source-to-view geometry used for image preprocessing and the declared patch-grid lattice. Do not resize a source mask directly to the grid when crop/pad geometry exists. Pixels outside the transformed valid image support remain outside the mask. The mask-to-grid sampling rule must be explicit and tested against asymmetric synthetic masks so shifts, crops, and padding cannot pass by visual plausibility alone.
- A source image dimension mismatch against the COCO image record is a geometry error for that annotation: skip its overlay/filter and report; do not stretch the mask to fit. Malformed/out-of-bounds segmentation geometry is invalid and reported separately from no matching annotation. A valid source mask that lies wholly outside the preprocessed field of view, or maps to no feature-grid support, is an empty mapped mask; report it and do not apply it as a filter.
- Support overlay and optional region display/filtering for spatial maps. Filtering controls displayed map regions only; it does not alter extracted features, PCA fitting, cosine values, or attention values.
- Preserve annotation-to-image identity and original image geometry. Validate COCO image references and segmentation geometry; do not match annotations by basename when that could be ambiguous.
- These masks are annotations, not model predictions. Visualization is not a segmentation metric or a claim that the representation encodes the named part.

## Outputs and Provenance

Keep existing `embeddings.csv`, spatial feature artifacts, and evaluation products backward-compatible. Add clearly named outputs for the global similarity matrix and heatmap, and a spatial visualization directory with per-image/per-layer PCA, similarity, and attention figures. Exact filenames, formats, and whether numeric per-patch maps are also persisted are implementation decisions for the plan.

Record enough provenance to identify the checkpoint/model, input selection and stable IDs, embedding kind for the global matrix, feature layers and normalization, preprocessing/input geometry, CPU worker/thread setting, query-coordinate source and mapping, mask annotation file and source/category selection, and heatmap ordering method. For each selected image, record coordinate status and (when mapped) original x/y plus resolved patch row/column; do not duplicate the coordinate CSV. Logs and run records must distinguish requested settings from resolved geometry, following the master design's provenance conventions.

## Compatibility and Interpretation Constraints

- Existing extraction defaults and outputs must retain their current numerical and layout semantics.
- `--feature-layers` selection must consistently select the layers used for spatial PCA and similarity outputs, and for attention wherever the selected backbone/layer exposes the specified attention weights.
- Global matrix rows/columns must align exactly with `embeddings.csv` IDs and row order before optional heatmap reordering.
- Mask failures must not alter feature extraction or silently change the selected geometry source.
- DINOv3-style PCA and similarity maps are inspection techniques. Their visual appearance does not establish semantic localization or cross-image correspondence.

## Open Implementation Details

The implementation plan should settle exact option names and applicability, coordinate CSV schema, output formats and filenames, plot sizing/capping behavior, clustering linkage and deterministic tie behavior, COCO polygon/RLE decoding dependencies already available in the project, and how attention weights are exposed by the supported backbone. Per-image CPU visualization work uses the existing `--cpus` setting with bounded concurrency and deterministic output ordering. These details must preserve the decisions above and be covered by focused tests for geometry mapping, IDs/order, mask merging/filtering, degenerate PCA, and deterministic reordering.
