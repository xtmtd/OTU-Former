# OTU-Former

[中文文档](README.cn.md) | **English**

An image-based morphological OTU (Operational Taxonomic Unit) delineation toolkit. Provides a unified `otuformer` CLI for self-supervised pretraining, supervised metric-learning finetuning, embedding extraction, UPGMA hierarchical clustering, expert-corrected annotation, community diversity analysis, CAM visualization, and ONNX model export.

## Why OTU-Former

Turning specimen photographs into reproducible OTUs usually means stitching an embedding script, a clustering notebook, and a diversity calculation together by hand. OTU-Former packages that path into one command-line workflow:

- **Images in, morphological barcodes out.** The toolkit consumes standardised specimen images and produces morphological barcodes, morphOTUs, and diversity data: a trained encoder turns each image into a fixed-dimension embedding, and every downstream step works on those vectors. It does not assemble reads, call targets, or infer ortholog groups upstream.
- **Traceable steps.** Each command writes its outputs, logs, and resolved parameters into a predictable directory, so a run can be inspected, resumed, or reproduced.
- **Expert corrections are first-class.** `annotate` folds manual OTU corrections back into the partition and reports the intra-class distances they imply.
- **Diversity from morphology.** `diversity` computes alpha diversity, including Faith's PD from an OTU-centroid tree built from the embeddings.

## Workflow Overview

1. **`doctor`** — check the environment and dependencies.
2. **`pretrain`** — self-supervised pretraining; no labels required. Relational CLS distillation is the default, and an optional DINO-style prototype objective adds Sinkhorn-Knopp targets as an explicit experiment (`--ssl-method dino`). The KoLeo regularizer is opt-in for both methods (`--koleo-weight`), disabled by default.
3. **`finetune`** — supervised metric-learning finetuning with a selectable objective.
4. **`extract`** — extract embeddings from images.
5. **`cluster`** — UPGMA hierarchical clustering into morphological OTUs.
6. **`annotate`** — apply expert corrections to the partition.
7. **`diversity`** — compute community alpha diversity indices.

`cam` and `export` are side branches: interpretability heatmaps and ONNX export.

## Requirements

- Python 3.11+
- Operating Systems: macOS, Linux, Windows
- Devices: CPU (required); CUDA GPU / Apple Silicon MPS (optional)

## Installation

Recommended: use an isolated Python environment to avoid dependency conflicts with your system/site-packages. Before installation, clone the repository and enter the project directory:

```bash
git clone https://github.com/xtmtd/OTU-Former.git && cd OTU-Former
```

### Isolated Environment

```bash
# Option 1: conda
conda create -n otuformer python=3.11 -y && conda activate otuformer && pip install -e .
# Option 2: uv + venv
uv venv .venv && source .venv/bin/activate && uv pip install -e .
# Option 3: stdlib venv + pip
python -m venv .venv && source .venv/bin/activate && pip install -e .
```

## Agent Skill (chat-driven workflow)

[`skills/otuformer-workflow/`](skills/otuformer-workflow/SKILL.md) is a portable Skill for agent CLIs; `pip install` does not install it. Register or link it per tool — Pi: `--skill <dir>`, a `skills` entry in `.pi/settings.json`, or `.pi/skills/`/`~/.pi/agent/skills/` ([docs](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/skills.md)); Claude Code: `.claude/skills/<name>/` or `~/.claude/skills/<name>/` ([docs](https://code.claude.com/docs/en/skills)); Codex: a skill directory, or a `[[skills.config]]` entry with `path = ".../SKILL.md"` in `~/.codex/config.toml`, packaged as a skill-only plugin for distribution ([docs](https://developers.openai.com/codex/skills)); OpenCode: `.opencode/skills/<name>/` or `~/.config/opencode/skills/<name>/` ([docs](https://opencode.ai/docs/skills/)).
Per-tool rules differ: Pi and Claude Code load project-level skills only after project trust, and Pi keeps the first skill found on a name collision and warns. A copied Skill must carry `LICENSE.txt` and be given the examples root explicitly. After upgrading `otuformer`, refresh the Skill's prose and scripts; its demo uses all 230 `examples/Epidorcus` images under an approved demo root, never your data silently.

```text
You: run OTU-Former on ./images and tell me what to do next | Bot: doctor -> full parameter card -> your approval -> one step -> results
You: extract embeddings with runs/finetune/finetune_latest.pth | Bot: card -> approval -> runs/extract/embeddings.csv
You: show the 230-image demo, then how far did it get? | Bot: all examples under runs/demo; reads logs/artifacts, then recommends continue / redo / stop
```

## Quick Start

```bash
otuformer doctor
otuformer pretrain --input-images-dir ./images --out-dir runs/pretrain
otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv --input-images-dir ./images --out-dir runs/finetune
otuformer extract --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images --out-dir runs/extract
otuformer cluster --embeddings runs/extract/embeddings.csv --out-dir runs/cluster
```

Every command has its own reference document; see the table below or `otuformer <command> --help`. `extract` defaults to embedding vectors; `--output-kind spatial --spatial-eval` writes patch grids and same-image correspondence, while `--spatial-input PRODUCT` with spatial output reads reports without a model. `--dump-model-structure` writes `model_layers.txt` and continues extraction when images are supplied, or stops after the report for a checkpoint-only structure dump; embedding `--feature-layers blocks.5` selects one final-norm CLS layer, with omission unchanged. See [extract modes and metric interpretation](docs/commands/extract.md#understanding-the-output-metrics) for distinct embedding/spatial metrics and quantization limits. For frozen-feature identification, use `otuformer downstream classify train` with disjoint train/validation selectors, then `predict` and offline `evaluate` on held-out data. See the [checkpoint and embeddings quickstart](docs/commands/downstream-classify.md), including snapshot resume. Batch inference recovery: classify predict/retrieve/knn and segment semantic predict/inference discover accept boolean `--resume` for the same request and output directory, excluding `--overwrite`; new runs retain private `.batch-resume/`, while legacy directories need a new run. Training keeps `--resume SNAPSHOT`.

<a id="doctor-command"></a>
## Doctor Command

Diagnose environment and dependency readiness.

```bash
otuformer doctor
```

The report covers the Python version, the available devices (`cpu`, `cuda`, `mps`), and key package versions with an ok/missing/outdated status.

<a id="update-command"></a>
## Update Command

```bash
otuformer update
otuformer update --check
otuformer update --yes
```

| Option | Meaning |
|--------|---------|
| `--check` | Only show version information. |
| `--yes`, `-y` | Install without prompting. |

Checks published Git tags and installs the latest release only after confirmation.

## Output Safety

Commands refuse a non-empty `--out-dir` by default. Pass `--overwrite` to clear it deliberately; inputs the run reads (image root, `--label-csv`, checkpoint, ONNX graph) stay protected, even when reached through a path inside that directory.
Training `--resume` runs keep and append; `--resume` and `--overwrite` conflict.

## Hugging Face Weights

New pretrain and finetune runs initialize from public timm weights. An
unauthenticated Hugging Face warning is expected when those weights are first
downloaded or absent from the local cache; `HF_TOKEN` is optional and only raises
rate limits. CAM, extract, and export load their supplied local checkpoint and
do not require Hugging Face access.

## Common Behaviours

### Logging

All commands write a log file (`pretrain.log`, `finetune.log`, `extract.log`, `cluster.log`, `annotate.log`, `diversity.log`, `cam.log`, `export.log`, `downstream-classify-<operation>.log`) to the `logs/` subdirectory of the output directory, recording the full command line, a timestamp, all parameter values, and runtime output.
### Graceful Shutdown

Press `Ctrl+C` — the current image finishes before exiting; partial results are saved.

### Device Selection

`--device auto` prefers CUDA, then MPS on Apple Silicon, then CPU. On MPS, importing `otuformer` arms `PYTORCH_ENABLE_MPS_FALLBACK=1` before PyTorch starts, since a few antialiased resampling backward kernels are unimplemented there. A process that imports `torch` first cannot be armed by the package; if it exports the variable itself before launching, the fallback still works, and the package reports the state as unknown rather than as missing.

### Shell Completion

Install shell completion for otuformer:

```bash
otuformer --install-completion
```

Supported shells: bash, zsh, fish

### Version

Current version: `0.12.0`.

Show installed version:

```bash
otuformer --version
otuformer -v
```

## Project Structure

See [`src/otuformer/`](src/otuformer/) for the current package layout and the
[master design](docs/superpowers/specs/2026-03-29-otuformer-design.md) for
architectural responsibilities.

## Commands

| Command | Purpose | Documentation |
|---------|---------|---------------|
| `otuformer doctor` | Diagnose environment and dependency status. | [Doctor](#doctor-command) |
| `otuformer update` | Check for and install the latest published version. | [Update](#update-command) |
| `otuformer pretrain` | Self-supervised contrastive pretraining (DINO/iBOT style). | [docs/commands/pretrain.md](docs/commands/pretrain.md) |
| `otuformer finetune` | Supervised metric-learning finetuning (`--loss` selects the objective). | [docs/commands/finetune.md](docs/commands/finetune.md) |
| `otuformer extract` | Extract image embeddings (ONNX-accelerated). | [docs/commands/extract.md](docs/commands/extract.md) |
| `otuformer cluster` | UPGMA hierarchical clustering into morphological OTUs. | [docs/commands/cluster.md](docs/commands/cluster.md) |
| `otuformer annotate` | Apply expert corrections to produce refined OTU annotations. | [docs/commands/annotate.md](docs/commands/annotate.md) |
| `otuformer diversity` | Compute community alpha diversity indices. | [docs/commands/diversity.md](docs/commands/diversity.md) |
| `otuformer cam` | Generate GradCAM and other heatmaps. | [docs/commands/cam.md](docs/commands/cam.md) |
| `otuformer export` | Export model to ONNX format. | [docs/commands/export.md](docs/commands/export.md) |
| `otuformer downstream classify` | Train or resume an AdamW linear head, predict, retrieve, run kNN, calibrate rejection, or evaluate saved evidence. | [docs/commands/downstream-classify.md](docs/commands/downstream-classify.md) |
| `otuformer downstream measure` | Measure masks and parts: original geometry, optional dual-axis support diagnostics (default `none`), low KDE / rare-high histogram screening, separate joint/tail comparisons, region plots, skeleton paths and calibration. | [docs/commands/downstream-measure.md](docs/commands/downstream-measure.md) |
| `otuformer downstream segment` | Find class-agnostic foreground candidates or train one frozen-backbone linear pixel head, then predict, export and evaluate saved masks offline. | [docs/commands/downstream-segment.md](docs/commands/downstream-segment.md) |

Segmentation defaults to `--head-arch decoder` (upsample 4) for training, and `--refine-boundaries guided --min-region-score 0.5` for prediction. Guided needs original RGB: cache prediction must supply verified `--input-images-dir` or explicitly set `--refine-boundaries none`. Use `--head-arch linear` for a probe and `--min-region-score 0` to disable score filtering. Existing heads keep their stored architecture. Segmentation reports `[Info]` results and `[Saved]` paths on screen and in `logs/downstream-segment-<operation>.log`; training keeps `logs/epoch_metrics.segment.csv` and `logs/training_curves_segment.pdf` beside it, and the log reports `encoder_device` and `head_device` separately because the linear head is CPU-only; required numeric IDs are saved in `labels/`; optional displays live directly in `masked/`, `overlay/`, `crops/`, without duplicate previews. `--save-object-crops none|separate|sheet|megacrops` defaults to none and requires an explicit value: separate keeps one RGBA crop per region, while sheet writes one tight transparent union per source image at original relative positions, and megacrops writes one such crop per distance group (`--save-object-crops megacrops --megaregion-distance-px 5`, default 5 original-image pixels) with native crop pixels; the old bare flag is rejected. Prediction/evaluation `per_image.csv` retains `region_count` and adds `megaregion_count` and `megaregion_distance_px`; groups merge transitively by inclusive nearest foreground pixel-centre distance across classes, without filling gaps or changing masks. Groups are spatial, not verified specimen counts; count-reference metrics keep their original region/candidate meanings. Evaluation CSV attributes are grouped as identity/coverage, pixel overlap, foreground errors, boundary/distance, then counts/empty cases. `predict --categories Head` keeps only final Head predictions while retaining full class IDs/schema; `evaluate --categories Head` reports Head and its foreground averages using full truth (other-class false positives still count). Omission selects all classes; pixel_accuracy/confusion remain global. Epoch console logs are one-line core summaries; augmentation/class-coverage diagnostics stay in the epoch CSV. `--save-masked-image none|black|binary` and `--save-overlay none|color|monochrome` both default to `none`; choose black foreground on RGB, a binary display, or color/black-white contours. Discovery exposes `--graph-threshold` and `--min-candidate-area-fraction`; semantic predict exposes `--min-region-score` and `--min-region-area-fraction` (both default 0) to drop low-probability or tiny regions, with rejected pixels stored as background. `--assume-annotations-complete` confirms no selected labels are missing unless CSV rows already declare completeness. New artifact paths retain source directories and replace source extensions (`group/a.jpg` → `labels/group/a.png`); same-stem collisions fail before cleanup; RLE `counts` is not an object count. See the [segment guide](docs/commands/downstream-segment.md). Two cross-command contracts have their own documents: [Training Augmentation](docs/commands/training-augmentation.md) for the `--augmentation` and `--orientation-policy` behaviour shared by `pretrain` and `finetune`, and [Embedding Metrics](docs/commands/embedding-metrics.md) for the metrics shared by `pretrain`, `finetune`, and `extract`. A new `pretrain` run also starts from a synchronized student/teacher encoder pair and, by default, uses weak teacher global views, `cross` pairing and `0.08`–`0.11` teacher temperatures. That default adds two weak crops per sample and, with a patch objective active, four teacher forwards per step instead of two; `--relational-teacher-views ordinary` restores the historical cost. The relational loss is batch-only unless you opt in with `--relational-queue-size`: a positive capacity keeps recent teacher observations, hashes the selected dataset before startup, and locks the batch size and RNG state on resume, so such checkpoints need a queue-capable version to continue pretraining. Resumes inherit the recorded recipe, so changing it needs a new run. `otuformer extract` also accepts the shared v2 data path (`--label-csv`, `--coco-*`): one strict selector parse plus `data_records.jsonl`, `data_validation.json` and `run_provenance.json` ([details](docs/commands/extract.md)). `--output-kind spatial` writes complete backbone-block feature grids with realized geometry, coverage/validity support and diagnostics as a separate product, and `--spatial-input` reopens a completed product for numeric diagnostics without loading a model or the original images. Embedding output also writes `similarity_matrix.csv`/`.npy` and a heatmap when `--similarity-max-images` is positive (the default `0` disables them); spatial output can render per-image PCA maps, query-patch cosine maps, checkpoint CLS-to-patch attention maps and mask-annotated maps into `visualizations/` (`--spatial-pca-map`, `--spatial-query-csv`, `--spatial-attention-map`, `--spatial-masks`), on the original-image canvas by default or the preprocessed view via `--spatial-map-space`.

## License

From v0.11.0 this project is distributed under the [OTU-Former Research and Commercial Use License Notice](LICENSE): academic, educational, and non-commercial research use is permitted with the notice retained, while commercial use (including enterprise internal use, paid analysis or consulting, and commercial redistribution) requires prior written permission from the copyright holder. This is source-available software, **not OSI-approved open source**; versions published before v0.11.0 remain available under the MIT License.
Outputs you generate (embeddings, OTU/abundance tables, diversity statistics, figures, CAM images) carry no additional restriction from this notice, while checkpoints, exported models, and third-party material keep their own terms.

## Contact

- Email: `xtmtd.zf@gmail.com`

## Citation

If you use OTU-Former in your research, please cite:

```bibtex
@software{otuformer2026,
  author = {Zhang, Feng},
  title = {OTU-Former: Image-based Morphological OTU Delineation Toolkit},
  year = {2026},
  url = {https://github.com/xtmtd/OTU-Former}
}
```

A preprint is available at: https://doi.org/10.64898/2026.04.28.721370
