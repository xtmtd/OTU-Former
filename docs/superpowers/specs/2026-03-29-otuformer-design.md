# OTU-Former Toolbox — Design Spec

Date: 2026-03-29

## 1. Overview

OTU-Former is a Python CLI toolbox for image-based biodiversity analysis. It converts standardised specimen images (e.g. dorsal beetle photos) into morphological barcodes (fixed-dimension embeddings) via a trained encoder, clusters them into morphological OTUs (morphOTUs) using UPGMA hierarchical clustering, and produces diversity data (OTU table + abundance + alpha diversity indices).

The toolbox packages an existing research workflow (ref/ibot20260115.py, ref/embeddings_tree20260206.py, ref/GradCam_heatmap.py, ref/diversity_index.txt) into a single installable Python package with a unified CLI.

**Package version:** see `pyproject.toml`

**Python:** ≥ 3.11

**CLI framework:** Typer (with `--install-completion` built-in)

---

## 2. Architecture

### 2.1 Package structure

```text
src/otuformer/
├── cli/          command parsing and workflow orchestration
├── data/         shared input records, readers, validation, and provenance
├── delineation/  clustering, partitioning, annotation, and diversity logic
├── downstream/   downstream classify, measure, and segment workflows
├── embedding/    extraction, evaluation, pseudo-labeling, and similarity
├── spatial/      spatial feature extraction, storage, and evaluation
├── training/     pretraining, fine-tuning, objectives, and reporting
├── utils/        shared I/O, devices, paths, progress, logging, checkpoints
└── vision/       models/features, geometry, CAM, and ONNX export
```

This tree is deliberately directory-level; command-specific references remain
under `docs/commands/`. Add a package here only when it exists in
the supported source tree and its responsibility is stable enough to describe.
Do not maintain a file-by-file inventory in this overview.

### 2.2 Layer convention

```
CLI (cli/)  →  workflow orchestration  →  domain packages (data/, delineation/,
downstream/, embedding/, spatial/, training/, vision/)  →  focused shared support (utils/)
```

`cli/` owns argument parsing, command registration, user-facing orchestration,
logging scope, and result presentation. Domain packages own workflow and
scientific behavior; reusable input identity and validation belong in `data/`,
and small demonstrated cross-domain primitives belong in `utils/` only when
that ownership is semantically correct. A downstream workflow may compose
lower-level domain packages, but a lower-level package must not import CLI
parsing or orchestration. Keep intended dependency direction explicit.
Package dependencies should be acyclic; any existing or necessary exception
must be named, justified, and limited to a narrow API rather than treated as a
general layer reversal. The migration inventory's [X-01 row](../plans/2026-12-08-project-conventions-and-migration-inventory.md#shared-contract-links)
records that both former reverse edges are resolved: the annotated-UPGMA
helpers moved to `delineation/tree_plot.py`, and the model definitions plus the
model-aware checkpoint half moved to `vision/model.py` and
`vision/checkpoint.py`, so `utils/` imports no domain package.
`training/model.py` remains only as a re-export compatibility surface, and
`trainer.run_pretrain`/`run_finetune` stay explicit compatibility entry points. Runtime dependency constraints are declared
in `pyproject.toml`; the dependency list in the v1 product design is historical.

The v1 command and product-design baseline is recorded in the [v1 product design](2026-03-29-otuformer-v1-product-design.md). Feature-specific relational queue behavior is documented in the [relational FIFO design](2026-11-10-relational-fifo-design.md). A separate [training contracts proposal](2026-12-11-reusable-architecture-and-training-contracts-design.md) is under operator review and is not normative.

Core modules must remain importable without importing the CLI. This supports
internal composition and possible future Python use, but does not by itself
promise a stable public Python API. The spatial feature-reading design's
[§6.1 narrow API](2026-11-12-spatial-geometry-features-design.md) defines the
supported spatial reader surface; this migration inventory records its
`open_spatial_product` contract as API-01. `ref/` is historical research/reference
material, not an installable package layer or a destination for new supported
runtime code; include it in migration only when an approved supported workflow
consumes a specific artifact or behavior.

### 2.3 Normative owners

This master states the project-level architecture and development principles.
Detailed requirements are maintained by their focused owners:

- [Training modularity, CLI help, and verification](2026-11-07-training-modularity-cli-testing-design.md)
- [Development testing policy](2026-11-07-development-testing-policy.md)
- [CLI output and run logging](2026-12-10-cli-output-and-run-logging-design.md)
- [Artifact and table contracts](2026-12-10-artifact-and-table-contracts-design.md)
- [Documentation conventions](2026-09-29-otuformer-documentation-conventions-design.md)
- [Workflow Skill design](2026-09-30-otuformer-workflow-skill-design.md)

The [training contracts proposal](2026-12-11-reusable-architecture-and-training-contracts-design.md)
remains under operator review and is not normative. It does not replace the
accepted training modularity and testing owners above.

## 3. Development Guidance

- **Ownership:** CLI modules parse and orchestrate; domain modules own behavior. Keep dependencies acyclic and lower-level modules independent of CLI orchestration.
- **Placement and reuse:** Put behavior with its domain owner and share it only when real callers need equivalent semantics. Do not create convenience packages or hypothetical frameworks.
- **Compatibility:** Treat user-visible options, recovery behavior, checkpoints, and persisted artifacts as contracts; review changes before altering them.
- **Documentation:** Keep command help concise, maintain bilingual command references, and update user-facing docs when supported workflows change.
- **Verification:** Test affected behavior, broaden checks at integration and contract boundaries, and report skips and environment limits.
- **Performance:** Measure relevant stages before optimizing, preserving reproducibility and recovery behavior.

Detailed rules and procedures are defined by the normative owners in §2.3; do not duplicate them in feature designs.

## 4. Future Roadmap

- Proposed v2 data/COCO ingestion and provenance foundation: see [the design](2026-10-29-otuformer-v2-data-provenance-design.md). Not yet implemented or approved for execution.
- Metric-loss comparisons for morphOTU delineation: see [the v0.8.0 design](2026-09-24-otuformer-metric-loss-v080-design.md). ProxyAnchor remains a possible later experiment, not a v0.8.0 requirement.
- `report` sub-command (HTML/PDF summary of a full analysis run)
- Beta diversity matrix + cross-sample OTU comparison
- CLI conversational workflow Skill: see [the workflow Skill design](2026-09-30-otuformer-workflow-skill-design.md). This is the agent-CLI Skill (`skills/otuformer-workflow/`), distinct from the notebook/Python API work below.
- Python API / skill for notebook-based non-CLI analysis (after interfaces stabilise)
