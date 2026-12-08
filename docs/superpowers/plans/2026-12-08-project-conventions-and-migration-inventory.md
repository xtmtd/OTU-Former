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

| ID | Runtime leaf | CLI owner | User-facing reference | Primary package/workflow ownership | Test evidence to map during migration |
|---|---|---|---|---|---|
| CLI-01 | `doctor` | `src/otuformer/cli/doctor.py` | README operational section; verify exact anchors | Environment diagnostics | `tests/test_cli_startup.py`, `tests/test_cli_smoke.py`; exact doctor tests to confirm |
| CLI-02 | `pretrain` | `src/otuformer/cli/pretrain.py` | `docs/commands/pretrain.md` + `.cn.md` | `training/` SSL loops, recipes, objectives, reporting; may consume embedding evaluation | `tests/training/*`, CLI smoke/docs, reporting/metrics tests; map exact nodes |
| CLI-03 | `finetune` | `src/otuformer/cli/finetune.py` | `docs/commands/finetune.md` + `.cn.md`; augmentation reference | `training/` finetune loop, data, reporting and checkpoint/provenance | `tests/training/*`, CLI smoke/docs, provenance/reporting tests; map exact nodes |
| CLI-04 | `extract` | `src/otuformer/cli/extract.py` | `docs/commands/extract.md` + `.cn.md`; embedding metrics reference | `embedding/`, `data/`, `spatial/` extraction paths | `tests/test_extract_*.py`, `tests/test_extractor.py`, spatial tests, docs/schema; exact ownership to map |
| CLI-05 | `cluster` | `src/otuformer/cli/cluster.py` | `docs/commands/cluster.md` + `.cn.md` | `delineation/` distance, tree, partition and output | `tests/test_cluster_plot.py`, `tests/test_distance.py`, `tests/test_partition.py`, `tests/test_tree.py`, CLI/docs tests |
| CLI-06 | `annotate` | `src/otuformer/cli/annotate.py` | `docs/commands/annotate.md` + `.cn.md` | `delineation/annotate.py`; reads cluster run log `Parameters:` block | `tests/test_annotate.py`, `tests/test_cli_annotate.py`; cluster-log reader contract tests |
| CLI-07 | `diversity` | `src/otuformer/cli/diversity.py` | `docs/commands/diversity.md` + `.cn.md` | `delineation/diversity.py` | `tests/test_diversity.py`, CLI/docs tests |
| CLI-08 | `cam` | `src/otuformer/cli/cam.py` | `docs/commands/cam.md` + `.cn.md` | `vision/cam.py`, feature/geometry helpers | `tests/test_cam.py`, `tests/test_spatial_cam_parity.py`, CLI/docs tests |
| CLI-09 | `export` | `src/otuformer/cli/export.py` | `docs/commands/export.md` + `.cn.md` | `vision/export.py`, checkpoint compatibility | `tests/test_export.py`, checkpoint tests, CLI/docs tests |
| CLI-10 | `update` | `src/otuformer/cli/update.py` | README operational section; verify exact anchors | Package updater/network/pip subprocess | `tests/test_update.py`, CLI smoke/docs tests |
| CLI-11 | `downstream measure` | `src/otuformer/cli/downstream_measure.py` | `docs/commands/downstream-measure.md` + `.cn.md` | `downstream/measure/`, COCO/data ingestion, geometry and reports | `tests/test_measure_*.py`, data readers, downstream/output safety; map exact nodes |
| CLI-12 | `downstream classify train` | `src/otuformer/cli/downstream_classify.py` | `docs/commands/downstream-classify.md` + `.cn.md` | `downstream/classify/` training | `tests/test_downstream_*.py`, classification acceptance/review tests; map exact nodes |
| CLI-13 | `downstream classify predict` | same | same | `downstream/classify/` inference and prediction artifacts | `tests/test_downstream_*.py`, CLI/source tests; map exact nodes |
| CLI-14 | `downstream classify retrieve` | same | same | `downstream/classify/` retrieval | `tests/test_downstream_*.py`, features/neighbors tests; map exact nodes |
| CLI-15 | `downstream classify knn` | same | same | `downstream/classify/` kNN evaluation | `tests/test_downstream_*.py`, neighbors/evaluation tests; map exact nodes |
| CLI-16 | `downstream classify calibrate` | same | same | `downstream/classify/` calibration | `tests/test_downstream_*.py`, calibration/rejection tests; map exact nodes |
| CLI-17 | `downstream classify evaluate` | same | same | `downstream/classify/` evaluation | `tests/test_downstream_*.py`, evaluation/review tests; map exact nodes |
| CLI-18 | `downstream segment discover` | `src/otuformer/cli/downstream_segment.py` | `docs/commands/downstream-segment.md` + `.cn.md` | `downstream/segment/` discovery and inspection outputs | `tests/test_segment_discovery.py`, artifacts/CLI/runtime tests |
| CLI-19 | `downstream segment semantic train` | same | same | `downstream/segment/` semantic head training and checkpoint/recovery | `tests/test_segment_training_review.py`, `tests/test_segment_resume.py`, schedule/head/runtime tests |
| CLI-20 | `downstream segment semantic predict` | same | same | `downstream/segment/` semantic inference and output artifacts | `tests/test_segment_prediction.py`, `tests/test_segment_artifacts.py`, runtime/CLI tests |
| CLI-21 | `downstream segment semantic evaluate` | same | same | `downstream/segment/` semantic metrics/reports | `tests/test_segment_evaluation.py`, `tests/test_segment_metrics.py`, artifact/runtime tests |

Correction to initial read-only count: CLI registration contains **21 leaves**, not 20: 10 top-level non-downstream leaves plus 11 downstream leaves (measure 1, classify 6, segment 4). The earlier conversation omitted one segment leaf when counting; runtime tree is authoritative.

## Cross-Cutting Contract Inventory

| ID | Contract/module | Current owners/evidence | In-scope consumers and tests | Initial status / required work |
|---|---|---|---|---|
| X-01 | Project architecture and dependency direction | `docs/superpowers/specs/2026-03-29-otuformer-design.md` §§2,8; package dirs include `cli`, `data`, `delineation`, `downstream`, `embedding`, `spatial`, `training`, `utils`, `vision` | In-scope CLI leaves and reachable package modules; standalone package API coverage is proposed expansion | `ready` for proposal within approved CLI/workflow scope; standalone APIs require separate scope approval |
| X-02 | CLI/help/manual conventions | `docs/superpowers/specs/2026-09-29-otuformer-documentation-conventions-design.md` (proposed, 796 lines; contains current skeleton, Version Notes and help rules); `docs/commands/`; `tests/test_docs.py` | CLI-01..CLI-21; README and schema/help tests | `ready` for proposal; resolve conflicts with operator decisions, test corpus discovery and per-command help coverage |
| X-03 | Runtime schema and constraints | `src/otuformer/cli_schema.py`, `src/otuformer/cli/constraints.py`, schema exporter under `skills/otuformer-workflow/scripts/` | CLI options, Skill parameter cards, command manuals | Map schema keys/annotations and validation ownership; preserve executable source of truth |
| X-04 | Output directory safety, overwrite and resume | `docs/superpowers/specs/2026-07-18-output-safety-and-resume-design.md`; `src/otuformer/utils/io.py`, command preflight/resume owners | All output-producing commands; `tests/test_output_safety.py`, extract cleanup, training and downstream resume tests | Preserve validation-before-mutation, explicit overwrite, resume semantics and partial outputs; enumerate per-command adoption |
| X-05 | Run logging and configuration provenance | Master design §2.3; `src/otuformer/utils/logging.py`; command-local writers; `cluster` `Parameters:` parsed by `annotate` | All logging commands; `tests/test_segment_logging.py`, CLI/output tests, annotate/cluster contract | Confirm exact current record variants, requested/effective distinctions, timestamp formats, parser and append behavior; external log readers unknown |
| X-06 | Shared analysis/training report formats | `src/otuformer/training/reporting.py`, embedding evaluators, task-local reporting; CSV/JSON/PDF writers in package | pretrain/finetune/extract and downstream train/predict/evaluate; tests for metrics/artifacts | Inventory each writer, schema and reader; distinguish semantically common metrics from task-specific outputs |
| X-07 | Checkpoint/weight contracts | `src/otuformer/utils/checkpoint.py`, training checkpoint writers, downstream classify/segment checkpoint modules | pretrain→finetune/extract/export and task train→predict/evaluate/resume | Map formats, keys, latest/best/epoch identity, loaders and compatibility tests; do not unify unlike model payloads |
| X-08 | Data/provenance contracts | `src/otuformer/data/`, `src/otuformer/embedding/record_dataset.py`, downstream data readers; provenance design specs | extract, classify, measure, segment and workflow Skill | Map CSV/COCO/mask identities and manifests; preserve missing annotation semantics and validation boundaries |
| X-09 | Workflow Skill contract | `skills/otuformer-workflow/SKILL.md`, `references/{workflow,troubleshooting,dialog-templates,teaching-playbook}.md`; Skill design | all user-guided workflows, CLI schema, artifacts, docs | Map stale names/fields and classify core rules vs task-specific explanations; preserve explicit approval/no-run-on-load rules |
| X-10 | Testing policy and corpus | `docs/superpowers/specs/2026-11-07-development-testing-policy.md`; `tests/` | all modules; test discovery in `pyproject.toml` uses `testpaths = ["tests"]` | Existing impact-based policy remains owner. Observed 155 Python test files: 128 at tests root, 26 under `tests/training/`, plus `tests/embedding/__init__.py`; test total is not evidence of redundancy |
| X-11 | User-facing documentation language pairing | `README.md`/`README.cn.md`; `docs/commands/*.md`/`.cn.md`; workflow Skill is English-only; local superpowers docs English-only | public references, workflow guidance and docs/Skill tests | Keep established language split; inventory gaps or structural exceptions without imposing bilingual pairing on Skills |

## Artifact and Consumer Evidence Ledger

Status: family-level evidence only. This section is not a complete per-writer inventory; the command rows remain unaccepted until paths, schemas, consumers, and test nodes are traced for each applicable row.

This is an initial evidence map, not a complete schema inventory. A migration row cannot pass until exact paths/columns/keys, writer, in-repository readers, and focused tests are recorded from its command reference and implementation. “External unknown” means repository search cannot establish whether users/scripts consume the file.

| Family | Examples already documented or observed | Known in-repository consumers | Evidence/tests | External status |
|---|---|---|---|---|
| Run logs | `<out-dir>/logs/<command>.log`; flattened downstream names; parameter/config blocks | `annotate` reads `cluster` Parameters block; Skill reads logs to summarize runs | master design §2.3; `src/otuformer/cli/__init__.py::format_user_command`; annotate tests; segment logging tests | Unknown; operator decision required for changed contracts |
| Training checkpoints | `SSL_latest.pth`, `SSL_epoch_*.pth`, `finetune_latest.pth`, task-specific downstream weights | finetune/extract/CAM/export and train resume; classify/segment prediction/evaluation/resume | checkpoint utility/tests, training tests, downstream checkpoint tests; command manuals | Unknown beyond repo; map per format |
| Embeddings/metrics | `embeddings.csv`, `metrics.csv`, `metrics.pretrain.csv`, `metrics.finetune.csv`, `instant_metrics*.csv`, UMAP/curve PDFs | cluster, annotation, periodic evaluators, Skill; some outputs are report-only | master design §§3.1-3.3; embedding/training reporting tests | Unknown; preserve column semantics unless approved |
| Classical delineation | `diversity.csv`, cluster tree/partition tables and PDFs, `cam_summary.csv`, `export_report.json` | annotate consumes cluster partition/log context; likely explicit CSV chain from cluster to annotate | command manuals; delineation/vision code and tests | Unknown |
| Downstream classification | task-specific feature caches, predictions, metrics, calibration/retrieval outputs and checkpoints | classify subcommands and resume/review workflows | `src/otuformer/downstream/classify/`; downstream command manual and tests | Unknown |
| Measurement | `metrics.csv`, `sections.csv`, `metrics_summary.csv`, joint evidence JSONL, visual diagnostics | measurement report/read paths; Skill interprets outputs | measurement design/plan, `tests/test_measure_artifacts.py`, joint integration tests | Unknown |
| Segmentation | prediction/evaluation CSVs, confusion/diagnostic figures, COCO ID maps, crop exports, head checkpoints/snapshots | predict/evaluate/resume and batch recovery | segment recovery/runtime/artifact modules; segment tests | Unknown |
| Provenance/data validation | `data_validation.json`, `data_records.jsonl`, `run_provenance.json`, spatial product metadata | spatial readers, downstream consumers, Skill | workflow Skill; data/spatial tests; provenance design | Unknown |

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
- Explicit residual-risk decision for output families where external consumers cannot be established from repository evidence; decide per family before changing its path/schema.
- Explicit authorization to begin the first convention topic and migration; only then does the feature freeze begin.
- Each convention/template topic and each migration batch requires separate approval/acceptance as specified in the parent plan.
