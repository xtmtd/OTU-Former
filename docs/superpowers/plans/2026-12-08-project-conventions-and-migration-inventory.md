# Project Conventions and Migration Inventory

Status: Draft inventory for operator review. The candidate scope and topic order were explicitly approved by the operator in this conversation on 2026-12-08. The approved proposal was: cover every currently supported or still-called CLI command/workflow across legacy and downstream modules; inventory archived/deprecated material but do not migrate it unless a supported consumer depends on it; first create a repository-wide baseline and prioritize migrations; unify equivalent shared behavior/contracts across modules; and use this sequence: architecture/authority, CLI/help/manuals, logging, formats and shared training artifacts, evidence-backed code ownership/reuse, workflow Skill, test corpus, final acceptance. The operator subsequently clarified and approved the scope interpretation: shared contracts (for example logging, output safety, checkpoint/report formats) are in scope through the command/workflow rows that use them; link each shared contract and its producers/consumers to those rows rather than treating it as a separate scope expansion. Standalone Python APIs are excluded unless documentation or an explicit project commitment establishes them as supported interfaces; any such API discovered during inventory is surfaced for a separate scope decision. Neither approval accepts individual migration rows, authorizes convention implementation/migration, or activates the feature freeze.

Parent plan: [Project Conventions and Full Migration Plan](2026-12-08-project-conventions-and-migration.md).

## Scope and Evidence Boundary

Approved scope: runtime-registered CLI leaves and their reachable workflows, across legacy and downstream modules; their repository-owned command/README documentation, workflow Skill guidance, tests/fixtures/examples/scripts, and outputs/logs/checkpoints written or read by those workflows. Shared contracts are included as linked requirements on every command/workflow row that depends on them, with producer/consumer relationships recorded; do not create independent scope solely because a contract is shared. Archived/deprecated material is inventoried but not migrated unless an in-scope supported workflow consumes it.

Standalone Python APIs not reached by an in-scope CLI workflow are excluded unless repository documentation or an explicit project commitment identifies them as supported interfaces. Surface any such supported API for a separate operator decision before adding a migration row.

Repository evidence can establish in-repository consumers, not the absence of external consumers. For each artifact family, search source, docs, tests, fixtures, examples, Skill references, and repository scripts. Any remaining uncertainty is a decision for the operator; it is not a silent compatibility requirement or a claim that external consumers do not exist.

An approved-scope migration row represents a runtime command leaf/workflow. Link every shared contract/helper to all consuming workflow rows, including producer-consumer pairs; sharedness does not create a separate scope row. A documented standalone Python API requires separate scope approval before it receives a row. A migration batch groups only approved rows governed by one approved contract and is named before edits. Row statuses: `not assessed`, `ready`, `in progress`, `blocked`, `accepted`. `accepted` requires the row's target contract, named focused checks, resolved audit findings, and operator acceptance, including residual external-consumer risk where relevant.

## Runtime Command Inventory

Status: command-tree coverage is verified; per-row output/test evidence below remains a working inventory and must be completed/reviewed before this ledger is accepted for migration planning.

Command tree verification is reproducible from the runtime Typer app registered in `src/otuformer/cli/main.py`. Traverse commands by the `commands` attribute: this installed Typer version exposes nested groups as `TyperGroup`, so relying on `isinstance(cmd, click.Group)` misses the top-level tree.

```bash
python -c $'import sys\nsys.path.insert(0,"src")\nfrom typer.main import get_command\nfrom otuformer.cli.main import app\nroot=get_command(app)\ndef walk(cmd,prefix=()):\n commands=getattr(cmd,"commands",None)\n if commands is None: return []\n out=[]\n for name,child in commands.items():\n  path=prefix+(name,)\n  out.extend(walk(child,path) or [" ".join(path)])\n return out\nleaves=walk(root)\nprint("leaf count:",len(leaves))\nprint("\\n".join(leaves))'
```

Verified output:

```text
leaf count: 21
doctor
pretrain
finetune
extract
cluster
annotate
diversity
cam
export
downstream measure
downstream classify train
downstream classify predict
downstream classify retrieve
downstream classify knn
downstream classify calibrate
downstream classify evaluate
downstream segment discover
downstream segment semantic train
downstream segment semantic predict
downstream segment semantic evaluate
update
```

| ID | Runtime leaf | CLI owner | User-facing reference | Primary package/workflow ownership | Main products/contracts (examples; full schemas remain linked to manuals) | Focused test files |
|---|---|---|---|---|---|---|
| CLI-01 | `doctor` | `src/otuformer/cli/doctor.py` | README `#doctor-command` anchor (en/cn); `tests/test_docs.py::test_every_registered_command_help_links_documentation` | Environment diagnostics | Terminal diagnostics; no run artifacts | `tests/test_cli_startup.py`, `tests/test_cli_smoke.py`, `tests/test_docs.py` |
| CLI-02 | `pretrain` | `src/otuformer/cli/pretrain.py` | `docs/commands/pretrain.md` + `.cn.md` (Inputs/Outputs) | `training/` SSL loops, recipes, objectives, reporting; consumes embedding evaluation | `logs/pretrain.log`, checkpoints, periodic/instant CSV metrics, training/UMAP PDFs; checkpoint, logging, report contracts | `tests/training/test_coordinate_pretrain.py`, `test_dense_pretrain.py`, `test_dino_pretrain.py`, `test_masked_pretrain.py`, `test_pretrain_alignment.py`, `test_pretrain_initialization.py`, `tests/test_cli_smoke.py` |
| CLI-03 | `finetune` | `src/otuformer/cli/finetune.py` | `docs/commands/finetune.md` + `.cn.md` (Inputs/Outputs); augmentation reference | `training/` finetune loop, data, reporting and checkpoint/provenance | `logs/finetune.log`, checkpoints, metrics/loss-diagnostic CSVs, batch-ID JSONL, training/UMAP PDFs; checkpoint, logging, report contracts | `tests/training/test_finetune_provenance.py`, `tests/test_cli_smoke.py`, `tests/test_checkpoint_utils.py` |
| CLI-04 | `extract` | `src/otuformer/cli/extract.py` | `docs/commands/extract.md` + `.cn.md` (Inputs/Outputs); embedding metrics reference | `embedding/`, `data/`, `spatial/` extraction paths | `embeddings.csv`, optional metrics/UMAP/similarity products, spatial manifest/visualizations; CSV and provenance contracts | `tests/test_extract_cleanup_preflight.py`, `test_extract_data_cli.py`, `test_extract_records.py`, `test_extract_similarity.py`, `test_extractor.py`, `test_spatial_extract.py` |
| CLI-05 | `cluster` | `src/otuformer/cli/cluster.py` | `docs/commands/cluster.md` + `.cn.md` (Inputs/Outputs) | `delineation/` distance, tree, partition and output | Newick tree, partition scan/assignment CSVs, metrics CSV/PDFs, `logs/cluster.log`; `annotate` consumes assignments and Parameters block | `tests/test_cluster_plot.py`, `tests/test_distance.py`, `tests/test_partition.py`, `tests/test_tree.py`, `tests/test_cli_annotate.py` |
| CLI-06 | `annotate` | `src/otuformer/cli/annotate.py` | `docs/commands/annotate.md` + `.cn.md` (Inputs/Outputs) | `delineation/annotate.py`; reads cluster run log `Parameters:` block | Corrected assignment/OTU CSVs, annotation summary JSON, optional distance/tree reports; consumes cluster assignment and log contracts | `tests/test_annotate.py`, `tests/test_cli_annotate.py` |
| CLI-07 | `diversity` | `src/otuformer/cli/diversity.py` | `docs/commands/diversity.md` + `.cn.md` (Inputs/Outputs) | `delineation/diversity.py` | `diversity_indices.csv`, per-sample products, optional NJ Newick/centroid CSV; consumes assignments/OTU table and embeddings | `tests/test_diversity.py`, `tests/test_cli_smoke.py` |
| CLI-08 | `cam` | `src/otuformer/cli/cam.py` | `docs/commands/cam.md` + `.cn.md` (Inputs/Outputs) | `vision/cam.py`, feature/geometry helpers | CAM image overlays, summary CSV, optional arrays/model layer listing; consumes image/checkpoint contracts | `tests/test_cam.py`, `tests/test_spatial_cam_parity.py`, `tests/test_cli_smoke.py` |
| CLI-09 | `export` | `src/otuformer/cli/export.py` | `docs/commands/export.md` + `.cn.md` (Inputs/Outputs) | `vision/export.py`, checkpoint compatibility | `encoder.onnx`; consumes OTU/ref-script checkpoint formats | `tests/test_export.py`, `tests/test_checkpoint_utils.py`, `tests/test_cli_smoke.py` |
| CLI-10 | `update` | `src/otuformer/cli/update.py` | README `#update-command` anchor (en/cn); `tests/test_docs.py::test_every_registered_command_help_links_documentation` | Package updater/network/pip subprocess | Package version/install operation; no analysis artifact contract | `tests/test_update.py`, `tests/test_cli_smoke.py`, `tests/test_docs.py` |
| CLI-11 | `downstream measure` | `src/otuformer/cli/downstream_measure.py` | `docs/commands/downstream-measure.md` + `.cn.md` (Inputs/Outputs) | `downstream/measure/`, COCO/data ingestion, geometry and reports | metrics/sections/joint CSV+JSONL, summaries/definitions, optional skeleton; logging/provenance and output-safety contracts | `tests/test_measure_*.py`, `tests/test_data_coco.py`, `test_data_reader.py`, `test_data_masks.py`, `test_data_provenance.py`, `test_output_safety.py` |
| CLI-12 | `downstream classify train` | `src/otuformer/cli/downstream_classify.py` | `docs/commands/downstream-classify.md` + `.cn.md` (Inputs/Outputs) | `downstream/classify/` training | Head checkpoints, training JSON/CSV, curves, run provenance; checkpoint/logging/report contracts | `tests/test_downstream_commands.py`, `test_downstream_head.py`, `test_downstream_batch_resume.py`, `test_downstream_review_roundtrip.py` |
| CLI-13 | `downstream classify predict` | same | same | `downstream/classify/` inference and prediction artifacts | Predictions/probabilities CSV, summary/provenance JSON; consumes trained head and feature/image inputs | `tests/test_downstream_commands.py`, `test_downstream_data.py`, `test_downstream_features.py`, `test_downstream_source_cli.py` |
| CLI-14 | `downstream classify retrieve` | same | same | `downstream/classify/` retrieval | Ranking CSV, summary/provenance JSON; consumes feature/head contracts | `tests/test_downstream_commands.py`, `test_downstream_features.py`, `test_downstream_neighbors.py` |
| CLI-15 | `downstream classify knn` | same | same | `downstream/classify/` kNN evaluation | Predictions/evidence CSV, summary/provenance JSON; consumes feature and label contracts | `tests/test_downstream_commands.py`, `test_downstream_neighbors.py`, `test_downstream_evaluation.py` |
| CLI-16 | `downstream classify calibrate` | same | same | `downstream/classify/` calibration | Calibration/provenance JSON; consumes model/evaluation artifacts | `tests/test_downstream_commands.py`, `test_downstream_calibration_scale.py`, `test_downstream_rejection.py` |
| CLI-17 | `downstream classify evaluate` | same | same | `downstream/classify/` evaluation | Metrics/per-class/confusion CSV+JSON/PDF and provenance; shared classification report schema | `tests/test_downstream_commands.py`, `test_downstream_evaluation.py`, `test_downstream_review_roundtrip.py` |
| CLI-18 | `downstream segment discover` | `src/otuformer/cli/downstream_segment.py` | `docs/commands/downstream-segment.md` + `.cn.md` (Inputs/Outputs) | `downstream/segment/` discovery and inspection outputs | Prediction manifest/class map, labels/support, region JSON, per-image/object CSV, provenance/log; segment artifact contract | `tests/test_segment_discovery.py`, `tests/test_segment_artifacts.py`, `tests/test_segment_cli.py`, `tests/test_segment_runtime.py` |
| CLI-19 | `downstream segment semantic train` | same | same | `downstream/segment/` semantic head training and checkpoint/recovery | Head/latest/epoch checkpoints, epoch metrics/curves, training provenance; checkpoint/recovery and logging contracts | `tests/test_segment_training_review.py`, `tests/test_segment_resume.py`, `tests/test_segment_schedule.py`, `tests/test_segment_head.py`, `tests/test_segment_runtime.py` |
| CLI-20 | `downstream segment semantic predict` | same | same | `downstream/segment/` semantic inference and output artifacts | Finalized prediction products, labels/support, optional crops/masked/overlay, retry CSV, provenance/log | `tests/test_segment_prediction.py`, `tests/test_segment_artifacts.py`, `tests/test_segment_runtime.py`, `tests/test_segment_cli.py` |
| CLI-21 | `downstream segment semantic evaluate` | same | same | `downstream/segment/` semantic metrics/reports | Metrics/per-class/per-image/coverage/boundary CSV, confusion reports, COCO metrics/ID map; report contract | `tests/test_segment_evaluation.py`, `tests/test_segment_metrics.py`, `tests/test_segment_artifacts.py`, `tests/test_segment_runtime.py` |

Correction to initial read-only count: CLI registration contains **21 leaves**, not 20: 10 top-level non-downstream leaves plus 11 downstream leaves (measure 1, classify 6, segment 4). The earlier conversation omitted one segment leaf when counting; runtime tree is authoritative.

## Shared Contract Links

These are cross-cutting requirements linked to the CLI rows below, not independent migration-scope rows. Each applicable CLI row above identifies its primary products and focused tests; shared contract links below identify producer-consumer relationships and tests spanning those rows.

| ID | Contract | Producer / owner evidence | Linked CLI rows (consumers) | Cross-cutting tests / inventory work |
|---|---|---|---|---|
| X-01 | Project architecture and dependency direction | `docs/superpowers/specs/2026-03-29-otuformer-design.md` §§2,8; package dirs include `cli`, `data`, `delineation`, `downstream`, `embedding`, `spatial`, `training`, `utils`, `vision` | CLI-01..CLI-21 and reachable package modules | `tests/test_cli_startup.py`; map concrete imports, ownership and dependency boundaries for linked rows |
| X-02 | CLI/help/manual conventions | `docs/superpowers/specs/2026-09-29-otuformer-documentation-conventions-design.md`; `docs/commands/`; `tests/test_docs.py` | CLI-01..CLI-21, README and workflow Skill | `tests/test_docs.py`, `tests/test_cli_schema.py`, `tests/test_segment_help.py`; map per-command help coverage |
| X-03 | Runtime schema and constraints | `src/otuformer/cli_schema.py`, `src/otuformer/cli/constraints.py`, schema exporter under `skills/otuformer-workflow/scripts/` | CLI-01..CLI-21 options, Skill parameter cards and command manuals | `tests/test_cli_schema.py`, `tests/test_workflow_skill.py`; map schema keys/annotations and validation ownership |
| X-04 | Output directory safety, overwrite and resume | `docs/superpowers/specs/2026-07-18-output-safety-and-resume-design.md`; `src/otuformer/utils/io.py`, command preflight/resume owners | CLI-02..CLI-09, CLI-11..CLI-21 (per-row applicability); CLI-01/10 have no analysis output directory | `tests/test_output_safety.py`, `tests/test_extract_cleanup_preflight.py`, `tests/test_downstream_batch_resume.py`, `tests/test_segment_batch_resume.py`; record per-row safety behavior |
| X-05 | Run logging and configuration provenance | Master design §2.3; `src/otuformer/utils/logging.py`; command-local writers; `cluster` `Parameters:` parsed by `annotate` | CLI-02..CLI-09, CLI-11..CLI-21; producer-consumer pair CLI-05→CLI-06; row applicability to verify | `tests/test_segment_logging.py`, `tests/test_cli_annotate.py`, CLI/output tests; inventory record variants, requested/effective distinctions, timestamps, parser and append behavior; external readers unknown |
| X-06 | Shared analysis/training report formats | `src/otuformer/training/reporting.py`, embedding evaluators, task-local CSV/JSON/PDF writers | CLI-02..CLI-05, CLI-11..CLI-21 where reports are produced; sharedness does not imply identical schema | `tests/test_measure_artifacts.py`, `tests/test_segment_artifacts.py`, `tests/test_downstream_evaluation.py`, training reporting tests; map writers, schemas and readers |
| X-07 | Checkpoint/weight contracts | `src/otuformer/utils/checkpoint.py`, training checkpoint writers, downstream classify/segment checkpoint modules | CLI-02→CLI-03/04/08/09; CLI-12→CLI-13..17; CLI-19→CLI-20/21 and resume | `tests/test_checkpoint_utils.py`, `tests/test_export.py`, `tests/test_downstream_head.py`, `tests/test_segment_head.py`, resume tests; map formats/keys/latest/epoch identity/loaders without unifying unlike payloads |
| X-08 | Data/provenance contracts | `src/otuformer/data/`, `src/otuformer/embedding/record_dataset.py`, downstream data readers and provenance specs | CLI-02..CLI-09, CLI-11..CLI-21 where corresponding input/provenance formats are consumed or written | `tests/test_data_provenance.py`, `tests/test_downstream_data.py`, `tests/test_measure_ingestion.py`, `tests/test_segment_inputs.py`; map identities, manifests, missing-label semantics and validation boundaries |
| X-09 | Workflow Skill contract | `skills/otuformer-workflow/SKILL.md`, references and Skill design | CLI-01..CLI-21 user-guided workflows, schemas, artifacts and docs | `tests/test_workflow_skill.py`; map stale names/fields and preserve explicit approval/no-run-on-load rules |
| X-10 | Testing policy and corpus | `docs/superpowers/specs/2026-11-07-development-testing-policy.md`; `tests/` | CLI-01..CLI-21 focused test links above; discovery in `pyproject.toml` uses `testpaths = ["tests"]` | Existing impact-based policy remains owner. Observed 155 Python test files: 128 at tests root, 26 under `tests/training/`, plus `tests/embedding/__init__.py`; inventory is descriptive, not evidence of redundancy |
| X-11 | User-facing documentation language pairing | `README.md`/`README.cn.md`; `docs/commands/*.md`/`.cn.md`; workflow Skill English-only | CLI-01..CLI-21 public references, workflow guidance and docs/Skill tests | Keep established language split; inventory gaps or structural exceptions without imposing bilingual pairing on Skills |

## Artifact and Consumer Evidence Ledger

Status: preliminary, linked family map. Command manuals and focused test files are now linked per row, but not every artifact schema and repository consumer has been traced from writer to reader. Command rows remain unaccepted until those paths, exact schemas, and test nodes are verified per applicable row.

This is an initial evidence map, not a complete schema inventory. A migration row cannot pass until exact paths/columns/keys, writer, in-repository readers, and focused tests are recorded from its command reference and implementation. “External unknown” means repository search cannot establish whether users/scripts consume the file.

| Family | Examples already documented or observed | Known in-repository consumers | Evidence/tests | External status |
|---|---|---|---|---|
| Run logs | `<out-dir>/logs/<command>.log`; flattened downstream names; parameter/config blocks | `annotate` reads `cluster` Parameters block; Skill reads logs to summarize runs | master design §2.3; `src/otuformer/cli/__init__.py::format_user_command`; annotate tests; segment logging tests | Unknown; operator decision required for changed contracts |
| Training checkpoints | `SSL_latest.pth`, `SSL_epoch_*.pth`, `finetune_latest.pth`, task-specific downstream weights | finetune/extract/CAM/export and train resume; classify/segment prediction/evaluation/resume | checkpoint utility/tests, training tests, downstream checkpoint tests; command manuals | Unknown beyond repo; map per format |
| Embeddings/metrics | `embeddings.csv`, `metrics.csv`, `metrics.pretrain.csv`, `metrics.finetune.csv`, `instant_metrics*.csv`, UMAP/curve PDFs | cluster, annotation, periodic evaluators, Skill; some outputs are report-only | master design §§3.1-3.3; embedding/training reporting tests | Unknown; preserve column semantics unless approved |
| Classical delineation | `diversity_indices.csv`, cluster tree/partition tables and PDFs, `cam_summary.csv`, `encoder.onnx` | annotate consumes cluster partition/log context; diversity consumes assignments or an OTU table; other command products are documented as terminal outputs absent additional consumers | command manuals; delineation/vision code and tests | Unknown |
| Downstream classification | task-specific feature caches, predictions, metrics, calibration/retrieval outputs and checkpoints | classify subcommands and resume/review workflows | `src/otuformer/downstream/classify/`; downstream command manual and tests | Unknown |
| Measurement | `metrics.csv`, `sections.csv`, `metrics_summary.csv`, joint evidence JSONL, visual diagnostics | measurement report/read paths; Skill interprets outputs | measurement design/plan, `tests/test_measure_artifacts.py`, joint integration tests | Unknown |
| Segmentation | prediction/evaluation CSVs, confusion/diagnostic figures, COCO ID maps, crop exports, head checkpoints/snapshots | predict/evaluate/resume and batch recovery | segment recovery/runtime/artifact modules; segment tests | Unknown |
| Provenance/data validation | `data_validation.json`, `data_records.jsonl`, `run_provenance.json`, spatial product metadata | spatial readers, downstream consumers, Skill | workflow Skill; data/spatial tests; provenance design | Unknown |

## Verified Producer-Consumer Links

The following in-repository links are confirmed from command interfaces, implementation references, and workflow guidance. They link existing CLI rows; they are not separate migration rows. This is a minimum verified map, not proof that report-only outputs have no external readers.

| Producer row | Artifact/contract | Consumer row(s) | Evidence and focused tests |
|---|---|---|---|
| CLI-04 extract | `embeddings.csv` (ID plus embedding columns) | CLI-05 cluster; CLI-06 annotate; CLI-07 diversity; CLI-08 CAM where embeddings input is selected; workflow Skill | `src/otuformer/cli/cluster.py`, `annotate.py`, `diversity.py`; `skills/otuformer-workflow/references/workflow.md`; `tests/test_extractor.py`, `tests/test_cluster_plot.py`, `tests/test_annotate.py`, `tests/test_diversity.py` |
| CLI-05 cluster | `UPGMA/partitions/tables/partition_<cutoff>_assignments.csv` and `logs/cluster.log` Parameters block | CLI-06 annotate; CLI-07 diversity (assignments input); workflow Skill | `src/otuformer/delineation/annotate.py`; `src/otuformer/cli/diversity.py`; `tests/test_cli_annotate.py`, `tests/test_annotate.py`, `tests/test_diversity.py` |
| CLI-06 annotate | Corrected assignments / `otu_table.csv` | CLI-07 diversity (assignments or OTU-table input); workflow Skill | `src/otuformer/cli/annotate.py`, `src/otuformer/cli/diversity.py`; `tests/test_annotate.py`, `tests/test_diversity.py` |
| CLI-02 pretrain | `SSL_latest.pth` / epoch checkpoints | CLI-03 finetune, CLI-04 extract, CLI-08 CAM, CLI-09 export; downstream segment feature workflows where documented | `docs/commands/pretrain.md`, `skills/otuformer-workflow/references/workflow.md`; `tests/test_checkpoint_utils.py`, `tests/test_export.py`, `tests/test_cam.py`, `tests/test_extractor.py` |
| CLI-03 finetune | `finetune_latest.pth` / epoch checkpoints | CLI-04 extract, CLI-08 CAM, CLI-09 export | `docs/commands/finetune.md`, checkpoint loaders; `tests/test_checkpoint_utils.py`, `tests/test_export.py`, `tests/test_cam.py`, `tests/test_extractor.py` |
| CLI-12 classify train | `head.pth` and recovery checkpoints | CLI-13 predict, CLI-14 retrieve, CLI-15 knn, CLI-16 calibrate, CLI-17 evaluate; resume | `src/otuformer/cli/downstream_classify.py`, `src/otuformer/downstream/classify/`; `tests/test_downstream_head.py`, `tests/test_downstream_batch_resume.py`, `tests/test_downstream_commands.py` |
| CLI-19 segment semantic train | `head.pth` and recovery checkpoints | CLI-20 predict, CLI-21 evaluate; resume | `src/otuformer/cli/downstream_segment.py`, `src/otuformer/downstream/segment/`; `tests/test_segment_head.py`, `tests/test_segment_resume.py`, `tests/test_segment_prediction.py`, `tests/test_segment_evaluation.py` |
| CLI-04 extract spatial mode | `spatial_visualization.json`, spatial product manifests/records | downstream segment online/cached feature paths where the documented source mode selects cached spatial features | `src/otuformer/spatial/records.py`, `src/otuformer/spatial/storage.py`, `src/otuformer/downstream/segment/`; `tests/test_spatial_extract.py`, `tests/test_segment_features.py` |

## Test Organization Snapshot

Observed from `rg --files tests -g '*.py'` and the current repository tree:

- 155 Python files total: 128 root-level test/helper files, 26 files under `tests/training/`, and `tests/embedding/__init__.py`.
- Root-level families include CLI/docs/startup, shared data readers/provenance, output safety, embedding, delineation, vision/CAM/export, many downstream classify and measurement tests, and a large set of segment tests.
- `tests/training/baseline_readers/` contains a legacy checkpoint reader used by tests; determine whether fixture/tooling or active coverage before considering changes.
- Candidate cleanup is unassessed. Do not delete based on names, age, apparent overlap, or test count; trace behavior/assertions and identify an equivalent replacement first.
- Test path/node IDs are documented as the preferred narrow selection mechanism by the development testing policy. No test-directory reorganization is presumed necessary.

## Proposed Topic and Batch Order

This order follows the operator-approved candidate sequence. Actual batch membership is set from the completed command/artifact rows before any edits.

1. **Architecture and authority:** X-01 insofar as needed to guide in-scope CLI/workflow modules, relevant normative ownership links and master design. Standalone API migration is excluded unless separately approved. No production module moves unless an approved architecture batch has evidence.
2. **CLI/help and command-reference template:** X-02, X-03, CLI-01..CLI-21 docs/help batches. Split by command family when independently reviewable; global corpus validators are their own shared row.
3. **Logging contract:** X-05 plus every logging writer/consumer row. Keep `cluster` and `annotate` in one producer-consumer batch.
4. **Formats and common workflow artifacts:** X-06, X-07, X-08 and only command rows whose equivalent artifact semantics are actually shared. Split pretrain/finetune, embedding, classify, measure and segment batches where contracts differ.
5. **Code ownership/reuse:** X-01 plus specific in-scope modules/callers with proven duplication or dependency violations; do not expand to unrelated package cleanup or unsupported APIs. No-op findings are recorded, not forced into refactoring.
6. **Workflow Skill:** X-09 and relevant references, aligned to accepted CLI/artifact rows; migrate one reference group at a time.
7. **Tests:** X-10; evidence-based test moves/merges/deletions in separate thematic batches. Directory restructuring remains optional and requires a concrete maintenance problem.
8. **Acceptance:** verify every ledger row, run the project-required final gate, then request explicit operator confirmation to lift the feature freeze.

## Decisions Required Before Migration

- Operator review/approval of the completed inventory and batch ordering. Shared contracts remain linked to their consumer rows; any documented standalone supported Python API discovered during inventory requires a separate scope decision.
- Complete per-command artifact tracing from writers through repository readers (including producers/consumers across commands), exact schemas and test-node evidence; the current artifact section is a preliminary family map only.
- Explicit residual-risk decision for output families where external consumers cannot be established from repository evidence; decide per family before changing its path/schema.
- Explicit authorization to begin the first convention topic and migration; only then does the feature freeze begin.
- Each convention/template topic and each migration batch requires separate approval/acceptance as specified in the parent plan.
