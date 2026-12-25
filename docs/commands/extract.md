# otuformer extract

[English](extract.md) | [中文](extract.cn.md)

## Purpose

Extract image-level embedding vectors or spatial patch grids from a checkpoint/ONNX graph, or re-read a completed spatial product without inference. Embedding output writes `embeddings.csv` for `cluster`, `diversity`, and `annotate`; spatial output writes geometry, support and diagnostic records. Labels enable embedding-quality metrics; `--spatial-eval` enables same-image geometric correspondence. These measure different abilities.

## Examples

```bash
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/extract
```

| Mode | Minimum inputs | Output |
| --- | --- | --- |
| Embedding (default) | images + checkpoint or embedding ONNX | vectors, optional labelled metrics/UMAP |
| Spatial image extraction | `--output-kind spatial`, images + checkpoint or spatial ONNX | grids, diagnostics, optional frozen correspondence |
| Spatial read | `--output-kind spatial --spatial-input PRODUCT` | reports in a separate directory; no model needed |

```bash
otuformer extract --output-kind spatial --checkpoint model.pt --input-images-dir ./images --spatial-eval --out-dir runs/spatial
otuformer extract --output-kind spatial --spatial-input runs/spatial --spatial-eval --out-dir runs/spatial_report
otuformer extract --checkpoint model.pt --input-images-dir ./images --feature-layers blocks.5 --dump-model-structure --out-dir runs/layer5
```

No input option is required in every mode, so help has no universal required `*`; the mode-specific requirements above are enforced before output cleanup.

```bash
# Using PyTorch checkpoint (CLS token mode)
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/extract

# Using an exported embedding ONNX graph
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --onnx-path runs/export/encoder.onnx \
    --out-dir runs/extract

# Model structure only: no images, no inference
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --dump-model-structure \
    --out-dir runs/layers

# With label CSV in attention-pool mode
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --token-mode attention-pool \
    --out-dir runs/extract
```

```bash
# Global diagnostics for one selection: similarity matrix + heatmap
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --similarity-max-images 2000 \
    --out-dir runs/vectors

# Same checkpoint and selection, spatial maps (separate output kind)
otuformer extract \
    --output-kind spatial \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --coco-instances images/coco_instances.json \
    --spatial-pca-map \
    --spatial-query-csv queries.csv \
    --spatial-masks \
    --out-dir runs/spatial

# Rendered diagnostics from a saved spatial product (no model, no images)
otuformer extract \
    --output-kind spatial \
    --spatial-input runs/spatial \
    --spatial-pca-map \
    --out-dir runs/spatial-visuals
```

`queries.csv` has `image,x,y` rows in original-image pixels, at most one per selected image. Embedding and spatial runs are separate so each keeps its own provenance; compare them only when the checkpoint, selection and recorded preprocessing agree, and align products by stable image ID rather than row order.

<a id="understanding-the-output-metrics"></a>

## Parameters






**Multi-layer embedding outputs.** With explicit feature options a checkpoint
embedding run publishes one table per output representation. A single output,
`concat` or `mean` keeps `embeddings.csv`. Several `per-layer` outputs write
`layers/blocks.<index>/embeddings.csv` in request order, each with its own
`metrics.csv`, `umap.pdf` and similarity products; there is no substitute root
table. `run_provenance.json` records one `feature_outputs` entry per table
(relative path, ordered source blocks, width, effective stages and final-vector
statistics) and one shared image-row mapping. Diagnostics repeat per table, so L
layers cost roughly L times the single-table work; `--disable-umap` applies to
each table independently.

### Input and identity

### `--input-images-dir`

- **Purpose:** Image directory or parent directory. Required for embedding and spatial image extraction; optional in spatial artifact read mode, where it only supplies images for report overlays.

- **Type / default / values:** `Path`; default `none`.


### `--input-data`

- **Purpose:** CSV with a required 'image' column plus optional 'label' and any other metadata. Supplying it selects the shared, strictly validated data path; it is the selector, the metadata source, and the metrics/UMAP label source. In attention-pool mode it must include labels when cached pooling weights are missing. `image` values are text identities, never numbers: a bare `0001` stays `0001` and must not be read as an integer.
- **Aliases:** `--label-csv`

- **Type / default / values:** `Path`; default `none`.


### `--coco-instances`

- **Purpose:** COCO instance annotations (boxes, polygons, RLE).

- **Type / default / values:** `Path`; default `none`.


### `--coco-keypoints`

- **Purpose:** COCO keypoint annotations.

- **Type / default / values:** `Path`; default `none`.


### `--coco-panoptic`

- **Purpose:** COCO panoptic JSON. Requires --panoptic-masks-dir.

- **Type / default / values:** `Path`; default `none`.


### `--panoptic-masks-dir`

- **Purpose:** Root for panoptic segment-ID PNGs, resolved from each annotation's file_name as written. Requires --coco-panoptic.

- **Type / default / values:** `Path`; default `none`.

### Feature source

### `--checkpoint`

- **Purpose:** Pretrain/finetune checkpoint. Image extraction requires a checkpoint or ONNX; spatial read needs neither.

- **Type / default / values:** `Path`; default `none`.


### `--spatial-input`

- **Purpose:** Existing completed spatial product to read. Requires `--output-kind spatial`; no model or images are needed for numeric diagnostics, and the source product is never modified.

- **Type / default / values:** `Path`; default `none`.


### `--feature-layers`

- **Purpose:** Complete backbone blocks, in request order. Omitted means the last complete block. Spatial writes one grid per requested block. Explicit checkpoint embedding selects complete-block CLS features (token zero, before prefix removal, never a projector) and combines them with `--feature-aggregation` and the normalization orders. Multi-layer per-layer embedding writes one table per block under `layers/<block>/embeddings.csv`; single, concat and mean output keep `embeddings.csv`. Omitted feature options keep the legacy embedding path unchanged.

- **Type / default / values:** `str`; default `none` (last complete block when a feature option is explicit).


### `--feature-aggregation`

- **Purpose:** How selected layers become outputs. per-layer keeps one output per complete block; concat joins the channel vectors in request order; mean averages them. concat and mean need at least two distinct resolved blocks, so a single layer uses per-layer. Spatial and feature-aware export use the same choice.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / concat / mean.


### `--feature-norm`

- **Purpose:** Apply the backbone's final norm to each selected block ('backbone') or keep the raw block output ('none'). Applies to spatial grids and explicit complete-block CLS features, following `--feature-norm-order`.

- **Type / default / values:** `str`; default `backbone`. Values: backbone / none.


### `--feature-norm-order`

- **Purpose:** Where the backbone final norm applies. per-layer normalizes each source before aggregation; after-aggregation normalizes the mean output and is only valid with `--feature-aggregation mean`, because concat changes the fixed norm width. Explicitly supplying it while `--feature-norm none` is rejected.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / after-aggregation.


### `--feature-l2-normalize`

- **Purpose:** L2-normalize each channel vector (epsilon 1e-12), independently of the backbone norm and of CAM heatmap min-max scaling. The enabled flag does not make the final vector unit length: per-layer L2 followed by a mean is not normalized again.

- **Type / default / values:** `bool`; default `false`.


### `--feature-l2-normalize-order`

- **Purpose:** Where L2 applies. per-layer normalizes each source before aggregation; after-aggregation normalizes the concat or mean output. Explicitly supplying it while `--feature-l2-normalize` is disabled is rejected.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / after-aggregation.


### `--readout-artifact`

- **Purpose:** Immutable otuformer.global-readout artifact. Requires --checkpoint and image input; writes fused_readout.csv. For fused CLS extraction it also accepts an ONNX graph with a paired sidecar, validates artifact contract/context against the consumed encoder, and writes `output_kind="fused-readout"` provenance. Rejects feature-table or spatial modes and classifier-logit claims. The first supported representation is a named CLS preset plus optional final-block patch pooling; multi-layer patch selection is not included.

- **Type / default / values:** `Path`; default `none`.


### `--feature-branch`

- **Purpose:** Checkpoint branch to read: teacher (default) or student. Omit to keep the teacher branch, which gives better embeddings for downstream analysis (DINO/iBOT convention). No effect on finetune checkpoints.

- **Type / default / values:** `str`; default `teacher`. Values: `teacher`, `student`.


### `--onnx-path`

- **Purpose:** Exported ONNX graph. Embedding: CLS graph output, legacy checkpoint override, or a fixed CLS feature graph that an explicit feature request must match exactly. Spatial: fixed multi-layer contract; cannot combine with checkpoint/model-name/feature-branch/dump overrides. Not used in spatial read. Structure export is rejected; graph feature overrides must exactly match.

- **Type / default / values:** `Path`; default `none`.


### `--extract-size`

- **Purpose:** Resize/crop size for extraction. 'auto' uses the checkpoint's recorded training size. Common examples: 224, 384, 448 (e.g. 518 for patch-14 models). An explicit non-native size for `--output-kind spatial` now adapts the checkpoint's absolute positional lattice once (bicubic, float32) and records the native/target grids and policy in the feature contract; native/auto output and fixed ONNX graphs are unchanged, and unaligned or unverified layouts are still refused.

- **Type / default / values:** `str`; default `auto`. Values: auto, or an integer (common: 224 / 384 / 448; 518 patch-14 only).


### `--tta-scales`

- **Purpose:** Additional absolute square input side lengths for deterministic multi-scale global descriptor extraction. The base size is always encoded first, followed by these values in request order; each value must be unique, positive and divisible by the model patch size. Each view is rebuilt from the decoded source image with the same eval transform, then normalized and mean-L2 fused. PyTorch embedding extraction only; no scales retains single-view output. Each finite nonzero view vector is normalized, equal-mean fused and L2-normalized again (`mean-l2`). Supported for final-CLS, compatible metric embedding and fitted global CLS readout paths; ONNX, spatial output/read, fixed single-view caches and offline/table operations reject it before overwrite. Omitted scales keep existing single-view output and identity unchanged; multi-view output records `inference_recipe` with base size, ordered sizes, `mean-l2` reduction and the named evaluation transform.

- **Type / default / values:** `int` (repeatable); default `[]` (single-view). Values: additional positive patch-compatible square side lengths.


### `--eval-transform`

- **Purpose:** Evaluation preprocessing protocol: center-crop (Resize + CenterCrop) or whole-specimen-pad (aspect-preserving square padding). Default: center-crop for embedding output, whole-specimen-pad for spatial output; an explicit value wins in both modes.

- **Type / default / values:** `str`; default `center-crop` for embedding output, `whole-specimen-pad` for spatial output. Values: center-crop / whole-specimen-pad.


### `--use-projector-output`

- **Purpose:** Use SSL projector output for SSL checkpoints, or the ArcFace embedding for fine-tune checkpoints; useful for fine-tuned-class retrieval and closed-set clustering.

For a DINO SSL checkpoint this option returns the normalized D-dimensional bottleneck; the K-dimensional prototype logits are training-only and are never an extraction output. The default remains the backbone CLS token for both SSL methods, and a fine-tuned checkpoint keeps its metric head width.

- **Type / default / values:** `bool`; default `false`.


### `--token-mode`

- **Purpose:** Embedding token mode. cls=raw CLS token (the comparison baseline for unseen classes, cross-dataset transfer, and general morphology); patch-topk=top-K patch tokens + PCA; attention-pool=learned query pooling over patch tokens.

- **Type / default / values:** `str`; default `cls`. Values: cls / patch-topk / attention-pool.


### `--topk-patches`

- **Purpose:** Top-K patch tokens for patch-topk mode (common: 10/20/30).

- **Type / default / values:** `int`; default `20`.


### `--attention-pooling-type`

- **Purpose:** Attention pooling type: lightweight uses one attention query per class over patch tokens and needs the fewest labelled rows; multihead runs several attention heads for more capacity and needs more rows; gated learns a gate between pooled patch evidence and the CLS token.

- **Type / default / values:** `str`; default `lightweight`. Values: lightweight / multihead / gated.


### `--attention-pooling-epochs`

- **Purpose:** Epochs to finetune attention query when no cached pooling checkpoint is found.

- **Type / default / values:** `int`; default `20`.

### Model

### `--model-name`

- **Purpose:** timm backbone name

- **Type / default / values:** `str`; default `vit_tiny_patch16_224`.

### Evaluation and reporting

### `--spatial-layout`

- **Purpose:** Spatial extraction only. 'per-image' writes one uncompressed NPZ per sample; 'sharded' writes bounded NPY shards. Both share one reader.

- **Type / default / values:** `str`; default `per-image`. Values: per-image / sharded.


### `--spatial-eval`

- **Purpose:** Spatial only: evaluate frozen same-image cross-view correspondence (spatial-geometry-v1). Image mode saves paired views; read mode reuses the saved plan without model inference. A product without paired views cannot be evaluated by inventing missing views.

- **Type / default / values:** `bool`; default `false`.


### `--spatial-eval-sample-size`

- **Purpose:** Spatial evaluation only. Maximum number of deterministically selected images for correspondence. Rejected in read mode; use --input-data there.

- **Type / default / values:** `int`; default `100`.


### `--spatial-pca-map`

- **Purpose:** Spatial only. Per-image, per-selected-layer PCA RGB map of that image's patch features; each component is scaled independently to [0,1].

- **Type / default / values:** `bool`; default `false`.


### `--spatial-query-csv`

- **Purpose:** Spatial only. Coordinate CSV with image,x,y rows (at most one per selected image, integer original-image pixel indices: (0,0) is the center of the upper-left pixel). Requests a query-patch cosine similarity map per image and layer.

- **Type / default / values:** `Path`; default `none`.


### `--spatial-attention-map`

- **Purpose:** Spatial only. CLS-to-patch attention map averaged over heads for each selected layer. Available for checkpoint extraction; ONNX graphs and stored-product reads report it unavailable, and no substitute signal is rendered.

- **Type / default / values:** `bool`; default `false`.


### `--spatial-map-space`

- **Purpose:** Spatial only. Coordinate frame of rendered maps: source renders on the original image canvas through the recorded geometry (outside the view support stays transparent), view renders the preprocessed square view, both writes each figure twice.

- **Type / default / values:** `str`; default `source`. Values: source / view / both.


### `--spatial-masks`

- **Purpose:** Spatial only. Overlay or filter rendered maps with stored COCO annotation masks (union of all valid instances unless categories are selected). Requires an annotation source.

- **Type / default / values:** `bool`; default `false`.


### `--spatial-mask-geometry`

- **Purpose:** Spatial mask source: segmentation (polygon/RLE, default) or bbox. Bbox is never used as a fallback for missing or invalid segmentation.

- **Type / default / values:** `str`; default `segmentation`. Values: segmentation / bbox.


### `--spatial-mask-categories`

- **Purpose:** Optional comma-separated category ids or names; annotations are filtered before the union mask is built.

- **Type / default / values:** `str`; default `none`.


### `--spatial-mask-display`

- **Purpose:** Spatial mask display: overlay outlines the mapped support, filter neutralizes unsupported patches. Neither changes feature values.

- **Type / default / values:** `str`; default `overlay`. Values: overlay / filter.


### `--metrics-sample-size`

- **Purpose:** Max samples for metrics and UMAP evaluation (<=0 means no cap).

- **Type / default / values:** `int`; default `10000`.


### `--umap-n-neighbors`

- **Purpose:** UMAP n_neighbors.

- **Type / default / values:** `int`; default `15`.


### `--umap-min-dist`

- **Purpose:** UMAP min_dist.

- **Type / default / values:** `float`; default `0.1`.


### `--umap-metric`

- **Purpose:** Distance metric for UMAP projection. Common choices: cosine, euclidean.

- **Type / default / values:** `str`; default `cosine`. Values: cosine / euclidean.


### `--visualize-class-number`

- **Purpose:** Max classes to show in UMAP plot.

- **Type / default / values:** `int`; default `20`.


### `--disable-umap`

- **Purpose:** Skip UMAP generation even when --input-data is provided.

- **Type / default / values:** `bool`; default `false`.


### `--similarity-max-images`

- **Purpose:** Embedding only. 0 (default) disables the all-pairs cosine matrix and heatmap; a positive value enables them and bounds the selected image count, checked before allocation. Above the bound both products are unavailable and embeddings.csv is kept.

- **Type / default / values:** `int`; default `0`.


### `--similarity-heatmap-order`

- **Purpose:** Embedding only; requires a positive --similarity-max-images. Heatmap display order: input (embeddings.csv row order) or hierarchical (average-linkage cosine distance). Display only; the matrix values and stored order are unchanged.

- **Type / default / values:** `str`; default `input`. Values: input / hierarchical.


### `--similarity-heatmap-max-images`

- **Purpose:** Embedding only; requires a positive --similarity-max-images. Skip the heatmap above this selected image count; the complete matrix is still written. No subset is ever displayed.

- **Type / default / values:** `int`; default `200`.

### Runtime and reproducibility

### `--batch-size`

- **Purpose:** Batch size.

- **Type / default / values:** `int`; default `32`.


### `--num-workers`

- **Purpose:** DataLoader workers.

- **Type / default / values:** `int`; default `4`.


### `--cpus`

- **Purpose:** CPU threads for PyTorch/MKL in every extraction mode; for spatial output it also bounds the per-image/layer visualization workers. <=0 leaves PyTorch's thread count unchanged and uses one visualization worker.

- **Type / default / values:** `int`; default `8`.


### `--device`

- **Purpose:** Device: auto / cpu / cuda / mps.

- **Type / default / values:** `str`; default `auto`. Values: auto / cpu / cuda / mps.


### `--seed`

- **Purpose:** Random seed.

- **Type / default / values:** `int`; default `42`.

### `--deterministic`

- **Purpose:** Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay. Unavailable values remain absent and normal output-safety rules still apply.

- **Applies to:** `extract`
- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Strict mode changes process-global PyTorch kernel flags only for the invocation and restores them on success or failure; unsupported operations fail explicitly.


### Output and safety

### `--output-kind`

- **Purpose:** Product to write: 'embedding' keeps the existing vector output; 'spatial' writes complete backbone-block feature grids with geometry and diagnostics. No option switches it implicitly.

- **Type / default / values:** `str`; default `embedding`. Values: embedding / spatial.


### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/extract`.


### `--dump-model-structure`

- **Purpose:** Checkpoint structure discovery: write module paths and block eligibility to model_layers.txt. With images it continues extraction; with no image or data input it stops after the report (CPU, no inference). Rejected for ONNX/read. Spatial and embedding-CLS eligibility are listed separately. The selected embedding layer is recorded in effective provenance for CSV/COCO runs.

- **Type / default / values:** `bool`; default `false`.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

Every input this run reads -- the image root, `--input-data`, checkpoint, ONNX graph
and its external tensor files, reusable pooling checkpoints -- is collected before
anything is cleared, and an output directory that would delete one of them is
refused. An ONNX graph whose external-data pointers are ambiguous (duplicate
`location` entries) or that resolve outside the graph directory is rejected, because
readers disagree on which file such a graph reads. Links are followed the way the kernel follows them, including relays and
`..` after a link, so a path entry that cleanup would delete is refused even when the
file itself lives elsewhere.

The two data paths differ in one place, on purpose:

- **Shared path** (`--input-data` or any `--coco-*` option): an output directory that
  contains an input, or that sits inside one, is refused outright.
- **Legacy path** (no CSV, no `--coco-*` option): only deletion is refused. Writing
  `--out-dir` *inside* the image root stays supported, because the run only creates
  files there; an output directory equal to, or containing, the image root is
  refused.

**Concurrency boundary.** The check happens before the directory is cleared, so it is
a local single-process contract: it does not defend against another process modifying
the tree in between (the classic check-then-act window). What the run guarantees is
detection -- after clearing, each protected input must still resolve to the same real
path, and if it does not, the run stops immediately naming that input instead of
continuing on a path that is no longer the checked one.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--input-images-dir` is an image directory, or a parent directory of per-class subdirectories (batch mode). Optional `--input-data` needs an `image` column and accepts an optional `label` column.

## Outputs

- `embeddings.csv` — Embedding vectors: a textual `id` column, then one `dim_0`…`dim_<k>` column per output dimension; `sample` sits directly after `id` when the input metadata supplied it. Rows keep the selected input order and values keep full float precision. Read `id` as text; a bare numeric name is an identity, not a number.
- `metrics.csv` — Quality metrics (when `--input-data` provides at least two classes)
- `umap.pdf` — UMAP visualization (when `--input-data` is provided and not disabled)
- `similarity_matrix.csv` — All-pairs cosine similarity over exactly the published `embeddings.csv` vectors (only when `--similarity-max-images` is positive); the `id` column and the column headers are the stable axes, in `embeddings.csv` row order
- `similarity_matrix.npy` — The same matrix as float64, with rows/columns in `similarity_matrix.csv` order (only when enabled)
- `similarity_heatmap.pdf` — Heatmap of that matrix when enabled, at least two images are selected and the count is at or below the display cap
- `similarity_heatmap_order.csv` — Display order of the heatmap when it is rendered (the matrix itself keeps `embeddings.csv` order)
- `spatial_visualization.json` — Spatial visualization manifest: requested/resolved settings, coordinate and mask status, per-map availability
- `visualizations/` — Per-image/per-view/per-layer PCA, query-similarity and attention figures (spatial output only)

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

## Notes

### Understanding the output metrics

Embedding and spatial evaluation answer different questions. Neither a high score nor a healthy tensor proves anatomical homology or independent-test generalization.

Directory-only embedding runs save structured similarity status in `similarity_status.json`; runs with a selector or COCO source include it in `run_provenance.json`. Duplicate embedding IDs make the matrix unavailable rather than publishing ambiguous axes. Checkpoint attention grids use temporary files between extraction and rendering; only the bounded view jobs load their grids. Models without a CLS token and temporary attention-storage failures report attention unavailable while retaining feature extraction. Query coordinates are parsed from the preflight byte snapshot with whitespace trimmed from header names and duplicate required names rejected before inference, and both input symlink paths and their targets are protected from output cleanup. Attention storage failures retain their actual reason in the visualization manifest. Layer status `available` means at least one captured weight grid exists, not that every map succeeded; `written`, `unavailable`, `failed` count map outputs (including both spaces), and `reasons` retains all distinct map failure reasons.

### Embedding: global cosine similarity

The matrix is opt-in: pass a positive `--similarity-max-images` value to enable it. It is computed from exactly the vectors written to `embeddings.csv`, with one stable `id` per row; it never adds a second feature source or a top-k output. It is symmetric, includes diagonal self-similarity, and keeps the `embeddings.csv` row order even when the heatmap is reordered. Cosine values are representation similarities, not probabilities or taxonomic distances, and are not comparable across checkpoints without recording the same provenance.

The matrix is carried by two files with identical row/column order: `similarity_matrix.csv` (an `id` column plus one column per image) and `similarity_matrix.npy` (float64). The CSV values are written at full float precision, so both files carry the same numbers; round for display only. There is no separate ids file - the CSV is the axis record - and `run_provenance.json` records both paths, the shape and the observed minimum, maximum and mean.

When the option is absent or `0`, the extraction records `not_requested` and writes no similarity files. `--input-data` already selects the image subset and order; there is no second selector. `--similarity-max-images` is checked before allocating the dense matrix: above the bound, the run keeps `embeddings.csv` and records both similarity products as unavailable with the count, bound and reason. It never downsamples rows. `--similarity-heatmap-order hierarchical` only reorders the display using average-linkage cosine distance (`1 - cosine similarity`); ties keep input-ID order, and the saved order file reproduces the figure.

The heatmap is skipped above `--similarity-heatmap-max-images` (default 200) and for fewer than two images, with the count, cap and reason recorded; the full matrix is still written and no subset is shown. If any published vector is unavailable, non-finite or zero-norm, the extraction still succeeds: `embeddings.csv` is kept and both similarity products are marked unavailable instead of being published partially.

Cosine similarity is defined on `[-1, 1]`; the observed range is recorded instead of assuming `[0, 1]`, and the heatmap colour scale stays fixed at `[-1, 1]` so runs remain comparable. Negative values are possible and are not errors.

Global similarity is a diagnostic of global embeddings. Query/gallery nearest neighbours belong to `otuformer downstream classify retrieve`, which also reports per-query rows; `extract` intentionally does not duplicate it.

### Embedding: `metrics.csv`

These are the same metric implementations used by `pretrain` (`logs/metrics.pretrain.csv`) and `finetune` (`logs/metrics.finetune.csv`). Extract uses the selected, optionally subsampled labelled images. Training CSVs also carry epoch/split columns: always compare the same split and evaluation population. `metrics.csv` is written as `metric,value`; a value of `0.8` means 80% for rate metrics.

| Field | Meaning and use | Interpretation |
| --- | --- | --- |
| `Recall@1`, `Recall@5`, `Recall@10` | Fraction of queries with at least one same-label image among the top-k cosine neighbours; the query itself is excluded. Measures retrieval success. | Higher is better, 0–1; singleton-label queries stay in the denominator and cannot succeed. |
| `mAP` | Mean average precision of the full non-self cosine ranking; rewards placing all same-label images early. | Higher is better, 0–1; queries without any other same-label item are excluded. Different denominator from Recall. |
| `kNN_Acc_k1/k5/k20` | Cosine k-nearest-neighbour classification accuracy under stratified cross-validation. | Higher is better, 0–1; tests label neighbourhoods, not an independently held-out backbone. |
| `Linear_Probing_Acc` | Cross-validated logistic-regression accuracy on frozen vectors. | Higher is better, 0–1; tests linear label separation. |
| `Linear_Probing_Balanced_Acc` | Mean per-class recall from the same linear-probe CV pass. | Higher is better, 0–1; more informative with unequal class counts. |
| `NMI` | Normalized mutual information between labels and KMeans assignments. | Higher is better, 0–1. |
| `ARI` / `AMI` | Chance-adjusted pair agreement / mutual information between labels and KMeans assignments. | Higher is better; 1 is perfect, about 0 is chance, negative values are possible. |
| `Purity` | Fraction correct after assigning each KMeans cluster its majority label. | Higher is better, 0–1; depends on the chosen cluster count. |
| `Silhouette_Score` | Cosine cohesion/separation using the true labels, not predicted KMeans labels. | −1 to 1; larger means better separation in this representation, not a universal pass mark. |

KMeans uses L2-normalized vectors and as many clusters as observed label classes. CV uses shuffled stratified folds, seed 42, with `min(5, smallest class count)` folds. Invalid k, singleton classes or degenerate vectors can make a metric unavailable: empty CSV fields are not zero; shared-path provenance distinguishes unavailable from failed. `--metrics-sample-size` changes the scored population; `--disable-umap` disables the plot, not metrics. UMAP is a visualization, not an accuracy score. See [the shared embedding-metric contract](embedding-metrics.md) for availability and version rules. Image-level CV does not guarantee specimen/group-safe holdout; train-split results do not establish test generalization.

### Spatial diagnostics: `spatial_results.csv`

One row is an image × view × layer, including base and stored evaluation views. `spatial_diagnostics.json` holds summaries. These inspect values/support, not matching accuracy.

| Fields | Meaning and use |
| --- | --- |
| `sample_id`, `image_key`, `view_id`, `role`, `layer` | Stable sample identity, view and feature source; group comparisons by these keys. |
| `shape`, `grid_hw`, `dtype` | H×W×C feature shape, H×W patch lattice and stored numeric type. |
| `finite_count`, `nonfinite_count` | Counts of token vectors, not channel scalars. Nonfinite features fail diagnostics rather than becoming a quality score. |
| `zero_count`, `near_zero_norm_count` | Token norms equal to zero / at most 1e−12; flag unusable or nearly unusable vectors. |
| `norm_min`, `norm_mean`, `norm_max` | Token L2 norm statistics. Unit norms are expected when export L2 is enabled and do not prove discriminative features. |
| `channel_variance_mean` | Mean within-token variance over channels; not variance across positions/images and not a collapse test. |
| `coverage_min`, `coverage_mean`, `coverage_full_valid_fraction` | Pixel-level geometric coverage and fraction fully covered. Not foreground occupancy. |
| `pixel_valid_fraction`, `patch_valid_fraction` | Conservative sampling-valid pixels / fully valid patch footprints. Filling/interpolation can reduce support. |
| `support_version` | Version of coverage/validity rules; compare compatible contracts. |

### Spatial feature visualization

Requested maps are rendered after the product is sealed, from stored feature grids, geometry and annotations; no image reading or inference is repeated. Each map is one image × view × selected layer, and `spatial_visualization.json` records requested vs resolved settings, every map's status, the coordinate resolution and the mask outcomes.

- **PCA RGB.** Fitted per image on all of that image's patch vectors, then each of the first three components is min-max scaled to `[0, 1]`. Numerically absent components map to neutral `0.5` channels; numerical rank zero is unavailable. Fewer than three patches or non-finite features are reported degenerate instead of producing a misleading map. Colors are comparable within one fit only, not across images or checkpoints.
- **Query-patch cosine.** `--spatial-query-csv` supplies `image,x,y` as integer original-image pixel indices ((0,0) is the upper-left pixel center), at most one row per selected image. The point is mapped through the stored crop/pad/resize geometry and patch lattice; the manifest records `mapped` with the original coordinate and resolved patch row/column, or `missing`, `invalid`, `out_of_view`. Fractional indices are invalid. An exact patch boundary belongs to the patch on its right or below. Zero-norm non-query patches have undefined cosine and are transparent.
- **Attention.** CLS-to-patch weights averaged over heads, captured from the checkpoint's own attention for the stored base views (verified against the block's CLS attention output). ONNX graphs and stored-product reads report it `unavailable` per layer while other maps complete; no substitute signal is labeled attention. If no patch is visible on the source canvas, that map is `unavailable`; no transparent-only PNG is written. This does not discard captured weights or a requested view-space report.
- **Progress.** The terminal and `logs/extract.log` show the command, requested `Parameters`, then a compact `Resolved` block before work starts. Progress bars for feature extraction, evaluation views, diagnostics and maps are terminal-only. The log ends with saved artifact paths, map counts by status (if requested), and the output directory. Only after the closed log is hashed and `run_provenance.json` is published does the terminal print `Run record saved:`. The full effective configuration is in that record.
- **Coordinate frames.** `--spatial-map-space source` (default) warps each rendered view map onto the original image canvas through the recorded geometry, so non-square images keep their size and mask/query coordinates are original-image pixels; Source PNGs are original-size RGBA layers with transparent invalid regions and no axes or colorbar; query/attention values and mask support use the same source-pixel-to-patch lookup as query selection, retaining exact patch values even at noninteger resize boundaries, undefined cosine support is warped separately from values, and attention mask filtering preserves the unfiltered color scale; `view` keeps the preprocessed square view (query/attention reports include axes and colorbars); `both` writes both files. Maps render behind the shared terminal progress bar; logs stay clean when not on a TTY.
- **Masks.** Optional `--spatial-masks` unions the selected stored annotations into one mask (category ids and names match case-insensitively; an unmatched selection reports the available names), mapped through the same geometry and patch-lattice sampling as points; it annotates every rendered map kind (PCA, query cosine, attention), and each manifest map entry records `mask_status`. Per-annotation entries identify the COCO source role (`source_id`) as well as its local annotation/category IDs. Masks never change feature values or the PCA fit. PCA overlays draw thin outlines at display resolution; scalar-map overlays trace exposed patch-cell edges, including the exact corners of full-canvas and single-patch masks. For display-only masks, each source retains its own dimension declaration even when COCO sources disagree about one image. An annotation with mismatched image dimensions is first checked in its own declared coordinate frame; only valid annotations degrade to unavailable display, while corrupt geometry or panoptic data still fails validation. Default source is polygon/RLE segmentation; `bbox` is explicit only. `no_matching_annotation`, `dimension_mismatch`, `invalid_segmentation` and `empty_mapped_support` are distinct statuses, and an empty mapped mask is never applied as an all-false filter. Filters display only; they are not segmentation predictions.
- **CPU bound.** `--cpus` caps PyTorch/MKL threads in every extraction mode and, for spatial output, the number of in-flight per-image/layer render jobs; `<=0` leaves PyTorch's thread count unchanged and uses one visualization worker. The CPU policy is recorded in the parameter log and the visualization manifest. Model inference is never parallelized, and manifests/artifacts stay in deterministic input-ID/layer order.

### Spatial correspondence: `spatial_matches.csv` and `spatial_evaluation.json`

`spatial_matches.csv` is one query × direction × transform × layer. `image_key`, `pair_id`, `direction`, `layer`, `query_index`, `row`, `column` identify the query. `candidate_count` counts geometrically valid target centres; `invalid_candidate_count` counts unusable candidate features. `match_status=matched` means a usable candidate was found, not that it was correct. `predicted_row/column` locate that candidate; `true_x/y` and `predicted_x/y` are in original-image coordinates.

- `raw_error`: Euclidean distance in original-image pixels; lower is better.
- `normalized_error`: `raw_error / hypot(original_width, original_height)`; lower is better. The denominator is the image diagonal, not the specimen length or bounding box.
- `quantization_error`: minimum normalized error achievable by any valid target grid centre. It is a geometry-only lower bound, not model error; a coarse grid can make strict thresholds impossible.
- `pck_0p01`, `pck_0p02`, `pck_0p05`: **per-query integer bits**, 1 when normalized error ≤ 1%/2%/5%, otherwise 0. Failed queries remain zero in the geometric denominator. Example: error `0.0246` yields `0,0,1`; averaging bits yields a rate, not another integer.

The JSON publishes per-image rates first, then image macro averages per direction and equal-weight bidirectional `combined` rates when both directions exist. Thus `0.64` means 64%; a global CSV-row mean can differ from the published macro average. Families/layers stay separate: there is no pooled overall score. An unavailable no-overlap branch is not zero accuracy. Examine eligibility counts and quantization alongside PCK and error tails; no universal PCK threshold is good for every dataset. Compare identical images, query plans, feature contracts and baselines. Same-image geometric correspondence is not cross-specimen anatomical correspondence, classification or retrieval performance.

Reports include geometric eligibility and overlay status. Optional `spatial_overlays/` figures use bounded flat SHA-256 key names; the figure title/report identifies the image. The reader verifies a payload once per size/mtime/inode identity while per-array digests remain checked; this assumes a read-only source directory, not hostile concurrent rewriting. Candidate geometry is reused within each direction without changing the frozen protocol.

### Additional spatial contracts

**Spatial output (`--output-kind spatial`).**

`--output-kind spatial` keeps the embedding behaviour untouched and writes a
separate product instead of `embeddings.csv`. The same `extract` command runs one
of three spatial modes, resolved from the request only:

| Mode | Required inputs | Behaviour |
| --- | --- | --- |
| Spatial checkpoint | `--checkpoint` + images (optional CSV/COCO) | Read the selected complete blocks in one forward, map geometry and annotations, write diagnostics |
| Spatial ONNX | exported spatial graph + images | Read only the graph-declared layers and contract; the graph fixes model, layers, normalization and size |
| Spatial read | `--spatial-input` | Validate and reopen stored samples; diagnostics or compatible re-evaluation, written to a separate run directory |

- **Representations.** `--feature-layers` names real complete blocks; the output
  is each block's grid (`per-layer`) or the single `concat`/`mean` grid of at least
  two blocks. Fused products are schema 2 with the final outputs identified as
  `concat`/`mean` and the real sources kept as provenance; per-layer products stay
  schema 1. Geometry, support, thresholds, query plans and correspondence
  denominators are unchanged, so diagnostics and evaluation run once per exported
  representation. PCA and query maps use the final grid; checkpoint attention
  stays per real source block (`attention_layers`), and a graph/stored read has no
  attention at all. A stored read inherits the sealed representation and rejects
  any explicit aggregation/order change. Segmentation consumes only
  legacy-equivalent per-layer products.
- **Selection.** With `--input-data`, exactly its rows in CSV order select images.
  Without it, every supported image under the root is scanned recursively, so
  root-level and nested images are both included. COCO sources attach annotations
  and never expand or narrow the set. This is a spatial-only deviation from the
  legacy CSV > COCO > directory selector, which embedding extraction keeps.
- **No inferred groups.** A `sample` value is kept only when the CSV supplies it
  explicitly. Directory-derived `sample` values are suppressed from the index and
  reports, so no specimen grouping is invented.
- **Storage.** `--spatial-layout per-image` is the default; `--spatial-layout sharded`
  writes NPY shards sealed below a fixed uncompressed payload budget. Layouts never
  change a logical array, its order or any diagnostic row.
- **Support records.** Every stored view carries `pixel_geometric_coverage` /
  `pixel_sampling_valid` at the model-input canvas and `geometric_coverage` /
  `patch_sampling_valid` on the patch grid. Coverage is a geometric fraction;
  validity is conservative resampling support. Neither is a foreground or
  anatomical mask.
- **Spatial ONNX.** `--onnx-path` with a spatial graph reads only the outputs and
  contract the graph declares: layers, feature norm, L2 and input size are fixed at
  export, so an explicit conflicting value fails instead of being re-derived, and
  `--model-name`, `--feature-branch` and `--dump-model-structure` are rejected because a
  graph cannot be relabelled, re-weighted or listed. Geometry, coverage and
  diagnostics are produced by the same shared preprocessor, so a graph and a
  checkpoint yield the same logical product for the same images.
- **Read mode is explicit.** Nothing is discovered, resumed, repaired or inferred.
  A read run never mutates the source product, needs no model for numeric
  diagnostics, and rejects extraction overrides (checkpoint, layers, norm, layout,
  size, transform, COCO sources, model name, student weights) before writing.
- **Read results are reports, not products.** A read-result directory holds
  diagnostics for the selected samples; it is not a reusable spatial product. If
  `--spatial-input` rejects it as incomplete, point `--spatial-input` at the original
  completed extraction directory (the one holding `spatial_manifest.json` and
  `spatial_index.jsonl`), as identified by the report's `source_product` provenance.
- **Cost (arithmetic estimate, not a measurement).** Evaluation stores one reference
  plus eleven views per sampled image, so a 14x14 grid with C=192 costs about
  172 MiB per layer for 100 images, and the stored pixel support adds about
  287 MiB at 224x224 views across layers. Sharding changes only the physical
  packaging: it caps each shard below 256 MiB of uncompressed payload and never
  changes a logical array, its order or a diagnostic row.
- **L2 is a representation choice.** `--feature-l2-normalize` records what the grid
  contains; the cosine matcher normalizes after feature sampling anyway, so no current
  spatial score requires a unit-norm export, and raw versus unit exports are distinct
  contracts rather than interchangeable ones.
- **Limitation.** Fully valid patches exclude direct fill contamination, but ViT
  global attention can still propagate influence from invalid tokens.

- **Evaluation (`--spatial-eval`).** With evaluation enabled, the selected images
  (default at most 100, chosen by seeded SHA-256 ranking over the existing `--seed`)
  also store one reference plus eleven geometric views, and the run writes
  `spatial_evaluation_plan.json`, `spatial_matches.csv` and `spatial_evaluation.json`.
  Queries are conservatively valid source patch centres whose mapped point and target
  interpolation support are valid; at most 64 per pair and direction are used, chosen
  by the same seeded ranking, and candidates are **all** valid target centres — no
  label, mask or true-location filter. Scores are cosine matching with PCK at 0.01,
  0.02 and 0.05 of the original-image diagonal, aggregated per image first and then
  macro-averaged per transform, layer and direction with explicit denominators.
  Failed matches (invalid feature, no usable candidate) stay in the PCK denominator
  and are reported with no finite error. In read mode the stored plan is reused: a
  CSV may only restrict it, `--spatial-eval-sample-size` is rejected, and an explicit
  `--seed` must equal the stored plan seed. A product without paired views fails with
  `missing_paired_views` instead of silently skipping the request.

Accepts OTU checkpoints and ref-script checkpoints (`ref/ibot20260115.py`). The embedding head is rebuilt from `config.embedding_head`, falling back to the projector shapes in the weights.

`--input-data` requires an `image` column and accepts an optional `label` column. Image-only input generates UMAP without supervised metrics; attention-pool query training still requires labels.

Embedding-quality metrics use the shared [embedding metrics](embedding-metrics.md) definitions and field names.

`cam` and `extract` validate enumerated query parameters natively and reject values outside their choices before any output directory is created.

**Shared data path (v2).** The options below together select a strictly validated data path that stays compatible with legacy extraction.

Supplying `--input-data` or any `--coco-*` option selects the shared, strictly
validated data path. Supplying none of them keeps the legacy behaviour described
above, including its pandas CSV parsing.

- **Parsing.** The shared path parses the selector once and passes the same records
  to selection, attention-query training, evaluation and provenance. Literal `NA`,
  `N/A`, `unknown`, `0` and leading-zero identifiers are preserved as strings, and
  only an empty cell is missing. There is no separate manifest option: one CSV is
  the selector, the metadata source and the label source.
- **Identity.** The internal key is the normalized POSIX path relative to
  `--input-images-dir`. CSV-selected rows keep their original `image` text as the
  output `id`; rows selected from COCO only use that key. COCO `file_name` values are
  resolved as explicit root-relative paths without the CSV basename fallback.
- **Annotations.** COCO documents are source-local: `instances`, `keypoints` and
  `panoptic` are fixed roles with at most one file each, and a combined
  instance/keypoint document may serve both roles. Category IDs stay source-local and
  never become species labels. Ingesting boxes, polygons, RLE, keypoints and panoptic
  maps is reading and validation only: no detector, head or task prediction runs here.
- **Panoptic roots.** Each annotation's `file_name` is joined to
  `--panoptic-masks-dir` exactly as written. Nothing is prefixed, stripped or
  searched for: a prefixed name needs the parent directory as the root.
- **Mask dependency.** Polygon and RLE decoding need the optional extra:
  `pip install 'otuformer[annotations]'`. Without it, a source that needs it fails
  with installation guidance instead of skipping validation. Panoptic segment-ID
  PNG decoding and its pixel checks use only Pillow and NumPy and need no extra.
- **Validation scope.** Structural problems (types, IDs, references, numeric
  payloads, RLE run totals) are checked for the whole source. Geometry against the
  actual image, decoding and pixel agreement are checked for selected images only;
  unselected files are recorded as not performed, and a well-formed unselected image
  need not exist locally.
- **Missing annotations are not biological absence.** An image absent from a source,
  an image with no annotations, an empty mask, `v=0` versus `v=1` keypoints and
  panoptic void are distinct states. No negative mask or trusted background is
  invented, and custom `ignore`/`unknown` fields are preserved but not interpreted.

The shared path adds three artifacts to `--out-dir`:

| File | Contents |
|---|---|
| `embeddings.csv` | the same embedding columns as the legacy path |
| `data_records.jsonl` | one row per emitted embedding, in embedding order, with `schema_version`, `embedding_row`, `output_id`, `image_key`, dimensions, image SHA-256, metadata and `(source_id, image_id)` references |
| `data_validation.json` | status, scope, counts, methods/tolerances, complete issues and polygon rasterization diagnostics |
| `run_provenance.json` | run status, requested versus effective settings, source identities and hashes, selection and content digests, label schema, metric protocol and produced artifacts |

The `artifacts` list records every file this run produced, with an output-relative
path, byte count and SHA-256. That includes a pooling checkpoint trained here
(`checkpoints/<backbone>.<policy>-<type>_pooling.pth`): it is the only record of which
reusable weights the run generated, and if the run fails before publishing, the
rollback deletes it rather than leaving it unregistered. A pooling checkpoint reused
from disk is an input, so it appears in `used_files` instead and is never deleted.

A pooling checkpoint trained here is published by exclusive creation: an existing
file is never overwritten, and a run that fails at any point after reserving the name
removes the file it created. The guarantee is about the directory entry, not about
partial visibility -- another process reading that path while this run is still
writing can observe an incomplete file. Treat the cache as readable only after the
producing run has returned.

A run writes `run_provenance.json` with status `running` once the output directory
passes safety checks, then `completed`, `failed` or `interrupted`. Validation failure
publishes `data_validation.json` and a failed record but no embedding/mapping pair; a
hard termination can leave `running`, which never means success. Legacy runs without
the new options do not emit these files.
