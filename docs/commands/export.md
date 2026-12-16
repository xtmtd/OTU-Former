# otuformer export

[English](export.md) | [中文](export.cn.md)

## Purpose

Export the encoder and its projector to ONNX for deployment and CPU-accelerated inference. The exported model takes images and returns embedding vectors directly. When ONNX Runtime is installed, the export validates its own numerics against CPU PyTorch at the export size.

## Examples

```bash
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --out-dir runs/export
```

```bash
# Basic usage
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --out-dir runs/export

# Custom image size and opset
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --imgsz 224 \
    --opset 17 \
    --out-dir runs/export
```

## Parameters

#### Input and identity

### `--checkpoint`

- **Purpose:** Checkpoint path.

- **Type / default / values:** `Path`; required.

#### Input and output

### `--output-kind`

- **Purpose:** Graph product: 'embedding' keeps the existing encoder+projector graph with one 'embedding' output; 'spatial' exports one named output per selected complete backbone block plus a fixed feature contract.

- **Type / default / values:** `str`; default `embedding`. Values: embedding / spatial.

#### Model and feature source

### `--feature-layers`

- **Purpose:** Complete backbone blocks, in request order. Spatial: one named grid output per block. Explicit embedding feature controls: complete-block CLS outputs with the fixed aggregation/normalization contract. Omitted: spatial exports the last complete block; embedding keeps the legacy encoder+projector graph unless another feature option is explicit, in which case the last block is used.

- **Type / default / values:** `str`; default `none` (last complete block when a feature option is explicit).

### `--feature-aggregation`

- **Purpose:** How selected layers become graph outputs. per-layer keeps one output per block; concat joins channel vectors in request order; mean averages them. concat and mean need at least two distinct blocks.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / concat / mean.

### `--feature-norm`

- **Purpose:** Apply the backbone's final norm to each exported block ('backbone') or export the raw block output ('none'). Applies to spatial grids and explicit complete-block CLS feature graphs.

- **Type / default / values:** `str`; default `backbone`. Values: backbone / none.

### `--feature-norm-order`

- **Purpose:** Where the backbone final norm applies. per-layer normalizes each source before aggregation; after-aggregation normalizes the mean output and is only valid with --feature-aggregation mean.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / after-aggregation.

### `--feature-l2-normalize`

- **Purpose:** L2-normalize each token or CLS vector after the backbone norm and export that representation.

- **Type / default / values:** `bool`; default `false`.

### `--feature-l2-normalize-order`

- **Purpose:** Where L2 applies. per-layer normalizes each source before aggregation; after-aggregation normalizes the concat or mean output.

- **Type / default / values:** `str`; default `per-layer`. Values: per-layer / after-aggregation.

### `--readout-artifact`

- **Purpose:** Immutable `otuformer.global-readout.v1` artifact selecting a v2 CLS readout ONNX export. Emits metadata key `otuformer.embedding.features.v2` with schema-version 2 envelope and companion binding `otuformer.global-readout.binding.v1`; copies the artifact byte-for-byte into the export root under `readouts/`, requires exact fitted initializer equality for weighted-sum and applies softmax in-graph. Fixed aggregations carry no fitted-weight initializer. Moving only the graph without its sidecar fails closed.

- **Type / default / values:** `Path`; default `none`.

### `--feature-branch`

- **Purpose:** Checkpoint branch to read: teacher (default) or student. Spatial export only: export the student weights; the graph records the weight source it actually used. Rejected for embedding export, whose graph has always exported the teacher/default weights.

- **Type / default / values:** `str`; default `teacher`. Values: `teacher`, `student`.

### `--imgsz`

- **Purpose:** Input image size for ONNX export. 'auto' uses the checkpoint's recorded training size. Common examples: 224, 384, 448 (e.g. 518 for patch-14 models).

- **Type / default / values:** `str`; default `auto`. Values: auto, or an integer (common: 224 / 384 / 448; 518 patch-14 only).

### `--opset`

- **Purpose:** ONNX opset version.

- **Type / default / values:** `int`; default `18`. Values: integer.

### `--model-name`

- **Purpose:** Fallback timm backbone for checkpoints that record no model name (ref-script fine-tune checkpoints store neither config nor args).

- **Type / default / values:** `str`; default `vit_tiny_patch16_224`.

#### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/export`.

### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.

## Inputs

`--checkpoint` is an OTU checkpoint or a ref-script checkpoint (`ref/ibot20260115.py`). The projector is rebuilt from `config.embedding_head`, falling back to the projector shapes recorded in the weights.

## Outputs

- `encoder.onnx` — ONNX encoder model

## Notes

Accepts OTU checkpoints and ref-script checkpoints (`ref/ibot20260115.py`). The projector is rebuilt from `config.embedding_head`, falling back to the projector shapes in the weights. A DINO SSL checkpoint exports the normalized D-dimensional bottleneck: the training-only prototype layers, their target softmax and the K-dimensional CLS center are never part of the graph, so the exported width is D (or the metric width of a fine-tuned descendant), never K.

**CLS feature export (explicit feature options).** Supplying any feature option
on an embedding export writes the fixed CLS feature graph instead of the legacy
encoder+projector graph. Each output is named `embedding_000`, `embedding_001`, ...
in representation order and has shape `[B, C]`; the metadata key
`otuformer.embedding.features.v1` carries schema version 1, the exact output names,
layout `BC` and a complete CLS feature contract with its own
`cls_feature_schema_version: 1`. The export report records that contract and its
SHA-256 digest, the output names and widths, and `out_dim` only when the graph has
one output. Extraction inherits this contract: an explicit option must repeat it
exactly, and a legacy embedding graph never gains CLS identities. Re-export when
the representation changes; no runtime re-fusion or inversion exists.

**Spatial export (`--output-kind spatial`).** The graph holds one named output per
selected complete block (`spatial_000`, `spatial_001`, ...), each BHWC per batch and
HWC per image, plus a canonical feature contract in the graph metadata under
`otuformer.spatial.v1`: schema version, ordered output names, block paths, grid and
channel width, prefix/patch lattice, input size and normalization, feature norm and
L2 with epsilon, and the actual model identity and weight source. The export fixes
the model, layers, normalization and size; a reader compares an explicit request
against that contract instead of guessing from the graph.

Validation is mandatory and covers **every** declared output at batches 1 and 2
against CPU FP32 PyTorch within `atol=1e-4`, `rtol=1e-3`, with per-output max errors
reported. A graph without ONNX Runtime available, without a dynamic batch, or with a
mismatched/missing contract is not a spatial model: the attempt publishes nothing and
the previous graph and report stay in place. Channel width is not the embedding
`out_dim`, and per-image geometry never enters the graph.
