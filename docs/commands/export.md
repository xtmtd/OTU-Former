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

- **Purpose:** Spatial only. Comma-separated backbone-relative complete block paths (for example 'blocks.5,blocks.11'). Omitted: the last complete block.

- **Type / default / values:** `str`; default `none` (last complete block).

### `--feature-norm`

- **Purpose:** Spatial only. Apply the backbone's final norm to each exported block ('backbone') or export the raw block output ('none').

- **Type / default / values:** `str`; default `backbone`. Values: backbone / none.

### `--feature-l2-normalize`

- **Purpose:** Spatial only. L2-normalize each token vector after the backbone norm and export that representation.

- **Type / default / values:** `bool`; default `false`.

### `--feature-branch`

- **Purpose:** Checkpoint branch to read: teacher (default) or student. Same selector as --use-student; supply only one of the two. Spatial export only: export the student weights; the graph records the weight source it actually used. Rejected for embedding export, whose graph has always exported the teacher/default weights.

- **Type / default / values:** `str`; default `teacher`. Values: `teacher`, `student`.

### `--use-student`

- **Purpose:** Spatial export only. Export the student weights; the graph records the weight source it actually used. Rejected for embedding export, whose graph has always exported the teacher/default weights. Legacy boolean equivalent of `--feature-branch student`; an explicit `--feature-branch` cannot be combined with it.

- **Type / default / values:** `bool`; default `false`.

#### Export contract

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
