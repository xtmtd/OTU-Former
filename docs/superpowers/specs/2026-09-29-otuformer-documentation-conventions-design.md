# OTU-Former Documentation Conventions — Design

Original date: 2026-09-29
Status: **Current normative owner.** Historical migration and acceptance remain in their plans. The operator approved the integrated downstream parameter-family/template revisions on 2026-12-24 after reviewer verification. Approval of these conventions does not change supported CLI behavior or authorize implementation.
Scope: README, runtime CLI help, and `docs/commands/` manuals. The workflow Skill has its own owner and consumes the approved command contracts rather than defining alternative parameter semantics.

## 1. Purpose and scope

This document is the detailed owner for user-facing README, runtime CLI help,
and `docs/commands/` conventions. The master design states the layer boundaries
and links here; it does not duplicate these templates. Rules are maintained
against the current runtime command tree and focused documentation validation,
not release-specific file counts or one-time migration requirements.

Use concise help, command manuals as the full current contract, consistent
parameter classification and records, and no required version-history section.
Shared implementation modules do not establish shared user semantics by themselves:
this owner standardizes names, explanations and navigation, while training,
inference, artifact and task designs retain their scientific/runtime contracts.

This document does not authorize runtime behavior or CLI changes, help/manual
migration batches, version changes, or releases. Those require the specific
proposals and approvals in the applicable implementation plan. The CSV `image`/`id` rule
below is a target documentation contract; if a runtime reader differs, propose
a separate evidence-backed implementation batch before changing code.

The existing README/commands split, bilingual `.cn.md` pairing, stable published
help URLs, corpus validation, and explicit README exceptions remain in force.
Current compatibility semantics belong beside the parameter or workflow they
affect, not in a required version chronology.

## 2. Layer model and link direction

Documentation has three layers with one owner each. The link direction is fixed
so no layer can become a copy of another:

```text
README.md / README.cn.md
    front page: positioning, installation, quick start, cross-cutting behaviour,
    the command table
        └── links to →  docs/commands/<command>.md (+ .cn.md)
                            user-facing usage: flags, defaults, examples, outputs

docs/superpowers/specs/*.md
    design record: purpose, contracts, invariants, decisions
        └── links to →  further design specs (per-version designs)

docs/superpowers/plans/*.md
    execution plans for multi-step work
```

- **README owns navigation and setup.** It may inline installation and
  operational content (Section 6.2) and must not inline analysis-command
  reference prose.
- **`docs/commands/` owns the analysis-command contract.** Complete parameter
  records and scenario examples live there. README and `--help` provide concise
  entry points, not a second detailed contract. The inline operational
  surfaces for `doctor` and `update` (Section 6.2) are owned by the README, whose
  Update section lists every option the CLI defines, including the `-y` alias of
  `--yes`.
- **Design specs own intent.** They state contracts and link to the per-version
  design that introduced them. They may name flags where a decision or invariant
  requires it — `--mask-ratio auto` resolving to `0.30` is a contract, not a
  default — but they do not duplicate an exhaustive current parameter table.
- **The master design links only to other design specs**, never to
  `docs/commands/`. The reader path from the master design to current flags is
  README → command document, stated once as a sentence in the master design's
  documentation section.

## 3. Language and naming conventions

3.1 **Full bilingual mirror.** Every document under `docs/commands/` has an
English file and a Chinese twin. This is a hard convention for new modules, not
an optional nicety: `docs/commands/<name>.md` requires
`docs/commands/<name>.cn.md` in the same change.

3.2 **Suffix is `.cn.md`** throughout this repository, matching the existing
`README.cn.md`. Do not rename `README.cn.md` and do not adopt phyloAI's `.zh.md`
suffix: the rename would touch `pyproject.toml`, four test files, and external
links, and would fix nothing.

3.3 **Every document opens with a language switch**, immediately after the
title:

```markdown
# otuformer pretrain

[English](pretrain.md) | [中文](pretrain.cn.md)
```

3.4 **Language content split.** The English files carry the full reference. The
Chinese files are a natural Chinese rendering of the same sections in the same
order. Keep literal CLI flags, paths, file names, checkpoint keys, CSV column
names, and code identifiers in English inside the Chinese files, exactly as
`README.cn.md` does today.

3.5 **Section names stay parallel** between the two languages so a diff of a
translated pair is reviewable. Command documents use `Purpose`/`目的`,
`Parameters`/`参数`, `Inputs`/`输入`, `Outputs`/`输出`, `Examples`/`示例`, and
`Notes`/`说明`. There is no separate `Usage` section: concise invocation syntax
and representative runnable scenarios belong together under `Examples`.
`Version Notes` is not a required section; current behavior and compatibility
constraints remain documented where they affect a parameter or workflow. The two
reference documents use additional headings, whose translations are fixed here
so the structure test can normalize both sides instead of guessing at a rendering:

| English | Chinese |
|---|---|
| `Affected Commands` | `适用命令` |
| `Profiles` | `配置` |
| `Orientation Policies` | `朝向策略` |
| `Resume and Inheritance` | `续训与继承` |
| `Metrics` | `指标` |
| `Availability Rules` | `可用性规则` |
| `CSV Fields` | `CSV 字段` |
| `Comparability` | `可比性` |

README headings are fixed here for the same reason: every README section name
appears in both languages below, so the tests can select a parse boundary by the
file's language instead of guessing at a translated heading. Names that already
exist in `README.cn.md` are kept as they are; `Why OTU-Former`, `Workflow
Overview`, `Quick Start`, and `Commands` are new.

| English | Chinese |
|---|---|
| `## Why OTU-Former` | `## 为什么选择 OTU-Former` |
| `## Workflow Overview` | `## 工作流程` |
| `## Requirements` | `## 系统要求` |
| `## Installation` | `## 安装` |
| `## Quick Start` | `## 快速开始` |
| `## Doctor Command` | `## doctor 命令` |
| `## Update Command` | `## update 命令` |
| `## Output Safety` | `## 输出安全` |
| `## Hugging Face Weights` | `## Hugging Face 权重` |
| `## Common Behaviours` | `## 通用行为` |
| `## Project Structure` | `## 项目结构` |
| `## Commands` | `## 命令` |
| `## License` | `## 许可证` |
| `## Contact` | `## 联系方式` |
| `## Citation` | `## 引用` |

3.6 **Name parameters by function and role.** For equivalent functionality, use
§5.1's approved canonical names rather than inventing a command-prefixed synonym.
Use full words such as `learning-rate`; qualify independently controlled
components (`backbone`, `head`). Retain `--cpus` for the command's main CPU
computation and `--num-workers` for image loading/preparation; explain resource
units in help rather than inventing separate names for each implementation.
Keep role-specific input names and distinct contracts separate. Existing
network-size spellings are explicitly retained. The canonical naming table is
the development rule; runtime schema and command manuals still describe the
currently implemented interface. Internal Python identifiers and persisted keys
need not match a new external option spelling; changing them requires separate
scope and compatibility review.

## 4. Command document structure and parameter records

Command documents are the detailed, current user reference. Keep this section
order, omitting sections that genuinely do not apply:

| Section | Content |
|---|---|
| `## Purpose` | What the command or task group does and its important boundary; concise, without repeating the examples. |
| `## Examples` | Copy-pasteable, captioned scenarios and concise invocations covering common workflows and important branches. This replaces the former `Usage` section and stays before Parameters. |
| `## Parameters` | Every applicable runtime option, grouped by executable leaf and functional panel. Use the parameter record below. |
| `## Inputs` | Input roles, selection rules, required files and CSV columns/layouts. Do not duplicate parameter prose verbatim. |
| `## Outputs` | Files/directories, publication and failure/resume behavior where relevant. |
| `## Notes` | Cross-parameter contracts, interpretation limits, compatibility and caveats not clearer beside a single parameter. |
| `## Version Notes` (optional) | Legacy section only; if retained, it appears last. Prefer recording current compatibility behavior beside the parameter or workflow it affects. |

`Purpose`, `Examples`, and `Parameters` are required, in that order. There is no
separate `Usage` section; put concise invocations and scenarios in `Examples`,
immediately after Purpose. Include
`Inputs`, `Outputs`, and `Notes` when they add information not already clear from
the parameter records. Examples should be useful enough for a reader to complete common and
important workflows, but need not enumerate every parameter combination. Avoid
repeating the same invocation in both prose and examples.

### 4.1 Parameter families and panel order

Classify parameters by role, then by scope: project-wide common, workflow-family
shared, or leaf-specific. A repeated option name alone does not establish a
shared contract. Record each leaf's actual type, default, allowed values,
applicability, constraints and effects; values may differ across leaves.

Use these functional families in the same order in CLI help and in the
`Parameters` section when they apply:

1. **Input and identity:** source selectors, files/directories, checkpoints,
   feature tables, image roots, truth/query/gallery roles, annotations and
   selection metadata.
2. **Task and algorithm:** operation-specific model, training, inference,
   evaluation, calibration, geometry and diagnostics controls. Split into only a
   small number of purpose-based groups when that materially improves scanning.
3. **Device and parallelism:** device selection, batch sizing, worker pools and
   CPU thread budgets, with their actual scope made clear.
4. **Output and safety:** output destinations, overwrite, resume/recovery and
   persisted products or export controls.

Omit empty groups. A multi-leaf manual may define a genuinely shared option
once in its functional group, with an explicit Applies to list and every
leaf-specific type, default, mode or effect stated in the record. Put remaining
options under their owning leaves. If the variants cannot be explained clearly
in one record, split them by leaf rather than hiding a difference. Shared sections
and leaf sections together must cover each leaf completely; a cross-page reference
is not a substitute for its parameter record. Cross-cutting reference documents
may explain shared behavior without replacing these command-local records.

**Canonical help panels and order:** Use the following English titles and
relative order across top-level and nested executable commands. Omit empty
panels; do not add ineffective options or training controls to prediction/offline
leaves merely to fill the sequence. `doctor` and `update` may retain their small
unpanelled operational option sets; built-in help/completion controls are outside
this parameter taxonomy.

| Order | Panel title | Ownership |
| --- | --- | --- |
| 1 | `Input and identity` | Dataset/image/table inputs, annotations, IDs, split/group/query/gallery selectors and source-selection metadata |
| 2 | `Feature source` | Checkpoints/initial weights, exported encoders, cached features, readout artifacts, feature branch/layer/pooling/normalization and input encoding/preprocessing settings |
| 3 | `Model` | Model architecture, head/decoder dimensions and structural task-model settings; not optimizer or deployment-output settings |
| 4 | Task-specific algorithm panels | Scientifically distinct objectives, discovery/foreground/region generation, measurement, clustering or other task algorithms; explicit order belongs to the leaf's reviewed layout |
| 5 | `Optimization` | Trainable blocks/freezing, epochs, optimizer/group LRs, schedules, warmup, weight decay and training-only loss weighting policies |
| 6 | `Augmentation` | Training views/crops, augmentation recipe and orientation policy; not inference resize/TTA |
| 7 | `Validation and checkpoints` | Training monitor/selection, early-stopping patience, validation cadence, checkpoint save cadence and retention |
| 8 | `Inference` | Prediction-time recipes, TTA scales and scientific prediction/fusion settings |
| 9 | `Ranking` | Retrieval/kNN ranking, neighbor counts and ranking-score controls |
| 10 | `Rejection` | Prediction acceptance/unknown thresholds and rejection policy |
| 11 | `Calibration` | Classification threshold-fitting targets/protocol; unrelated spatial measurement calibration stays in its task-specific algorithm panel |
| 12 | `Evaluation and reporting` | Evaluation metrics/protocol, reporting/diagnostic sampling and frequency, visualization contents and display settings |
| 13 | `Runtime and reproducibility` | Device, batch size, workers, CPU budgets, seed and applicable strict deterministic execution |
| 14 | `Output and safety` | Output destinations/products/formats, serialization/export switches, overwrite and resume/recovery |

Training follows input/feature/model/task, Optimization, Augmentation, Validation
and checkpoints, optional Evaluation and reporting, Runtime and reproducibility,
Output and safety. Prediction follows input/feature/model/task, Inference,
applicable Ranking/Rejection, optional Evaluation and reporting, runtime, output.
Offline evaluation follows input, applicable task/evaluation controls, runtime,
output. A mixed-purpose leaf uses the same relative order for all applicable
panels; mode applicability is stated on each affected option, not represented by
repeating a panel in a different position. `extract` is an operator-reviewed
exception: shared roles keep their panels above, embedding-mode output and
evaluation controls use `Embedding output and evaluation`, spatial controls use
`Spatial output and diagnostics`, ordered after Feature source; for this leaf
`--model-name` lives in Input and identity and `--tta-scales` in Feature source.
Other commands keep Model and Inference placements for those roles.

Do not use alternate titles such as `Input`, `Input data`, `Input and output`,
`Input, output, and initialization`, `Model and feature source`, `Detection
model`, `Views and augmentation`, `Optimization and teacher`, `Prediction`,
`Safety` or `Recovery and safety` for these common roles. Task-specific algorithm
panels may use precise domain titles; record their per-leaf order explicitly and
keep the same order in help and leaf-local manual sections. They cannot swallow
common-role parameters simply to avoid an applicable common panel. Do not merge
common panels even when one contains only one option; omit only empty ones.

**Parameter placement is semantic, not based on declaration history or name
alone:**

- Put the same role in the same panel across leaves. `--out-dir`, overwrite and
  resume belong at the end in Output and safety; an input image root belongs in
  Input and identity even when encoding uses it. Model initialization checkpoint
  and its weight-source selector belong in Feature source, not recovery/safety.
- Use Feature source for inference input size/transform and feature construction;
  use Augmentation for training crop/view construction. An evaluation-only resize
  used by periodic training diagnostics belongs in Evaluation and reporting;
  document that it does not set training crop size. TTA belongs in Inference.
- Put augmentation/orientation controls in Augmentation on every training leaf;
  optimizer/schedule/teacher update controls in Optimization. Keep scientific
  objective definitions/targets in task algorithm panels, even when a related
  scalar also participates in the objective. An existing objective parameter's
  scientific owner resolves genuinely ambiguous roles in the reviewed layout.
- Put monitor, patience, checkpoint cadence and retention in Validation and
  checkpoints, including final/latest-only trainers without a best monitor.
  Logging frequency and auxiliary metric/UMAP controls belong in Evaluation and
  reporting. Runtime seeds/device/batch/workers do not move into task panels.
- Put product selection, file format and export-only serialization controls in
  Output and safety. Controls changing actual features, scores, regions, boxes
  or masks stay in their feature/task/inference panels, not output merely because
  their results are saved. For example, algorithmic region merging is a task
  control, while saving an overlay is an output-product switch; visualization
  styling belongs in Evaluation and reporting.

Help and its manual use the same functional classification. Shared-first
multi-leaf manuals may document shared options once with explicit applicability
and variants as above; their section structure need not copy each leaf's panels
literally. Preserve the applicable relative panel order inside each leaf and do
not use shared prose to conceal a differently classified option.

### 4.2 Five-field parameter record

Use the following field order for each option. Omit a field only when it does
not apply; do not omit a relevant distinction merely to shorten a block.

```markdown
### `--train-data PATH`

- **Purpose:** Training selection table.
- **Format / minimum fields:** CSV with `image` (or `id` in feature-only mode)
  and non-empty `label`; at least two classes.
- **Applies to:** `train`.
- **Type / default / values:** Path; required.
- **Constraints / effects:** Must satisfy the train/validation identity-disjointness
  contract; affects the classes recorded in the head.
```

The five fields are **Purpose**, **Format / minimum fields**, **Applies to**,
**Type / default / values**, and **Constraints / effects**. State runtime type,
default, choices/range, requiredness and aliases accurately. For a manual owning
one leaf, `Applies to` is unnecessary; for shared parameters in a task manual,
name the leaves explicitly. For options with enumerated algorithm values, give a
brief explanation and typical use for **each value**, not one general sentence
for the option. Keep long mathematical rationale out of the record and link or
explain it in the appropriate detailed contract. Safety, resume, overwrite,
resource and output effects belong in Constraints / effects whenever relevant.

**Effective-value explanation:** Distinguish a parser default from an effective
value inherited from a fitted head, prototype, readout artifact or resume state.
State what omission, explicit `auto`, explicit zero and an explicit conflicting
value mean where they differ. Describe conditional defaults and inactive-option
rejection without advertising proposed values as current behavior. For repeatable
options, show one occurrence per value and define ordering, duplicates and units;
for comma-separated selectors, show the actual accepted syntax instead. Do not
infer that every list-valued parameter uses the same encoding. State whether an
option is hidden, reserved or unsupported in a source mode when that matters.

**Compatibility alias format:** Keep the canonical spelling alone in the
parameter heading. If implemented aliases exist, add one optional metadata line
immediately after Purpose: `- **Aliases:** <old spellings>.` In the Chinese twin
use `- **兼容别名:** <old spellings>。` Omit this line when no aliases exist;
retain the five substantive fields above. Do not append aliases to headings or
scatter them across Type/Constraints fields. List only accepted spellings;
boolean-to-choice legacy selectors need their actual conversion/conflict rules
in Constraints / effects rather than being presented as interchangeable aliases.

### 4.3 CSV identity and image-path contract

Use `image` for the image path relative to the declared image root and `id` for
the stable sample identity. For a command that reads images, a CSV with only
`image` uses that path as the row identity; a CSV with both columns uses `image`
for file resolution and `id` for cross-artifact identity; if only `id` is
provided, it must itself be a valid relative image path and serves as both path
and identity. For feature-only or result-selection workflows that do not read
images, `id` alone may identify rows.

Document required columns by input role and execution mode. For example,
checkpoint-backed image input may require `image`, while feature-table input may
use `id`; label, group, truth, annotation and metadata columns are required only
where their role needs them. Do not describe `image` and `id` as interchangeable
without stating their path and identity semantics.

This is the approved target documentation contract, not a claim that every
runtime reader already implements it. Where runtime behavior differs, record the
affected workflow rows and propose a separate, evidence-backed implementation
batch before changing code. This conventions approval alone does not authorize
that behavior migration.

### 4.4 `Version Notes` policy

`Version Notes` is not a required command/reference section. Git tags/commits and
release records are the history source; do not duplicate them as a per-document
chronology. Do retain any history-derived fact that changes the current contract
(for example a compatibility mode's meaning, a legacy default, or a format
constraint) beside the parameter or workflow it governs, without requiring a
version-note section. Headings do not carry version numbers. The existing
reference documents may keep their current structure until an approved batch
updates them; new or migrated command documents follow this policy.

Cross-cutting contracts may have a reference document of their own rather than
being duplicated across command manuals. The existing augmentation and
embedding-metrics references describe shared behavior for their affected
commands and link back to those manuals. They do not replace the command-local
parameter records or require a fixed section skeleton. Use scenario examples
where useful; `Usage` is omitted in favor of scenario-oriented `Examples`, and
`Version Notes` is not required.

## 5. CLI help conventions

`--help` is a concise entry point to the full command document, not a second
manual. Use this order:

1. **Purpose:** one or two short sentences stating what the command does and its
   important boundary. Do not open with a multi-paragraph workflow tutorial.
2. **Examples:** a small set of representative invocations covering the main
   operation or distinct input modes. Avoid repeating an invocation in the
   purpose text and examples; put detailed scenario coverage in the command
   document.
3. **Documentation pointer:** a stable published URL to the corresponding
   command document, or to the README for the inline `doctor`/`update` entries.
4. **Options:** preserve every runtime option and its automatic type, default,
   required marker and enumerated choices. Order option panels as input and
   identity, task/algorithm, device/parallelism, output/safety; omit empty groups
   and use the canonical common titles, semantic ownership and relative order in
   §4.1. Keep only a few purpose-based subgroups for genuinely task-specific
   algorithms; their reviewed per-leaf sequence is explicit, not declaration-order
   accident.

Keep each option's custom help short and useful. State its purpose; do not repeat
metadata already rendered by the CLI. Add the minimum CSV column requirement
when a user cannot choose a valid input without it. For a non-obvious algorithm
selector, briefly explain **each value** and give a simple typical-use cue; put
full rationale, validation, interactions and examples in the command document.
Keep a short point-of-use warning when omission could lead to data loss, an
unsafe write, invalid recovery, or a materially misleading interpretation.

The commands document is the complete contract. Its parameter record should be
at least as detailed as needed to resolve syntax, defaults, allowed values,
input schema, applicability, constraints and effects; help need not duplicate
that explanation. A help-text change still needs a concrete proposal and focused
rendered-help/schema checks under the parent migration plan; this rule does not
authorize bulk shortening or runtime edits by itself.

### 5.1 Reusable parameter templates

Use these templates for equivalent user roles, not to impose identical algorithms,
defaults or supported modes. Derive current command paths, canonical spellings,
aliases, types and parser defaults from the registered CLI and its schema; verify
effective values, validation and side effects with the owning resolver/runtime.
Do not freeze command counts, shared-option counts or per-leaf defaults here.
The catalog is not a full option inventory: manuals retain complete leaf records.

#### Canonical parameter names

Use the following established spellings for matching roles. Existing aliases
remain compatibility inputs, not additional concepts or a naming pattern for new
options. Consult the current schema for each leaf's accepted aliases; the examples
below are not an exhaustive alias registry. A new name, alias removal or meaning
change still needs its own approved migration.

| Functional role | Canonical name | Compatibility and scope |
| --- | --- | --- |
| Source image root | `--input-images-dir` | CAM retains `--images-dir` as an alias; image/feature/cache requiredness is leaf-specific. |
| Random seed | `--seed` | Cluster retains `--random-state`; state the randomized operation, not a universal exact-replay promise. |
| Total training epochs | `--max-epochs` | Finetune retains `--finetune-epochs`; totals include completed epochs on resume, not additional epochs. |
| Primary learning rate | `--learning-rate` | Pretrain retains `--lr`; name the optimized component rather than assuming it is always a head. |
| Separate backbone rate | `--backbone-learning-rate` | Finetune retains `--finetune-lr`; tuning eligibility, parameter groups and fallback remain task-specific. |
| Separate head rate | `--head-learning-rate` | Finetune retains `--metric-head-lr`; covers its embedding head and applicable classifier, with the documented backbone-rate fallback. Do not duplicate a primary head rate already named `--learning-rate`. |
| Best-epoch metric | `--select-by` | Classify retains `--monitor`; supported metrics, ties, cadence and stopping remain task-owned. No decorative option for final/latest-only trainers. |
| Visualization switch | `--visualize` | Measurement retains `--visualise`; not interchangeable with overlays, crop exports or task-specific visualization controls. |
| General selection CSV | `--input-data` | Extract/CAM retain `--label-csv`; cluster's metrics label CSV still uses `--label-csv`/`--labels` for a different role. |
| Encoder branch | `--feature-branch` | Teacher/student selection where supported. Removed `--use-student` is not an accepted alias; initialization source remains `--init-source`. |
| Support estimation | `--support-replicates`, `--support-mode`, `--subsample-ratio` | Cluster/diversity keep their implemented legacy aliases; retain UPGMA versus NJ products and resampling semantics. |
| Main CPU computation | `--cpus` | Name library threads, thread-pool workers or image worker processes, stage, cap and serial behavior. Not a whole-program core limit. |
| Image preparation/loading | `--num-workers` | Distinct from `--cpus`; name the stage and zero-worker behavior. Reserved options must remain explicitly reserved. |

Retain distinct model roles (`--checkpoint`, `--head`,`--readout-artifact`,
`--init-checkpoint`), data roles (`--train-data`, `--val-data`,
`--truth-data`, `--query-data`, `--gallery-data`, `--known-data`,
`--unknown-data`, `--reference-data`, `--calibration-data`), and output/safety
roles. Retain `--imgsz`, `--extract-size` and crop/tile controls with their
actual meanings; `--cam-batch-size` is not an alias of `--batch-size` and its
current effective cap of 8 must remain explicit in CAM help/manual guidance. Do not
merge `--feature-norm` with `--feature-l2-normalize`, or path-valued training
`--resume` with boolean batch recovery. Shared spellings do not normalize
schemas, scientific behavior, defaults or persisted keys.

#### Shared help and parameter-record templates

Use the short form in help, filling in the actual component/stage and important
warning. Put the full applicability, effective-value and compatibility explanation
in the leaf's five-field manual record. The families below describe reusable
explanations, not a requirement that every listed task expose every option.

| Family / existing names | Reusable short form | Required leaf-specific explanation |
| --- | --- | --- |
| Input roles: `--input-data`, train/val/truth/query/gallery/known/unknown/reference/calibration data | `CSV selecting <role> rows; required fields: <minimum fields>.` | Image path versus stable identity (§4.3), labels/support/group requirements, split overlap rules and whether this role fits, calibrates, predicts or evaluates. Do not use final test rows for selection/calibration by implication. |
| Source alternatives: `--checkpoint`, `--embeddings`, `--spatial-input`, `--feature-id` | `<Online encoder checkpoint / compatible fixed feature product> for <operation>.` | Exact source alternatives, input family, feature identity, image-root needs and source-mode restrictions. Fixed products do not provide online augmentation, backbone gradients or unencoded TTA views. |
| Fitted artifacts: `--head`, `--readout-artifact`, `--prototypes`, `--basis-artifact`, `--reference-manifest` | `Fitted <artifact> used for <operation>.` | Distinct artifact types and pairing/identity constraints; inherited settings and explicit conflicts; whether a file is loaded, fitted or exported. A matching shape/name is not compatibility. |
| Feature selection: `--feature-branch`, `--feature-layers`, `--feature-layer-preset` | `Read <branch / ordered complete-block sources / named source preset> for <representation>.` | Selector syntax, mutual exclusion, block indexing/order, supported presets and omission/inheritance. Do not imply all consumers accept the same selector forms. |
| Feature processing: `--feature-norm`, `--feature-aggregation`, `--feature-patch-pool`, `--feature-fusion` | `<Normalize / aggregate / pool / fuse> <the named representation>.` | Global image vectors versus spatial grids; operation order, allowed combinations, fixed versus learned state and fitted identity. Regions/exemplar fixed-fusion restrictions are not semantic/detect learned-fusion support. |
| Resolution and spatial inference: `--extract-size`, `--inference-mode`, `--tile-size`, `--tile-overlap`, `--tta-scales` where supported | `<Input side / window size / extra inference sides> for <stage>.` | Pixels versus ratios, source versus model coordinates, patch compatibility, base-size inheritance, overlap/duplicate rules, online/cache availability and work limits. Training crops, evaluation extraction, fusion levels and TTA views are different concepts. |
| Training optimization: `--learning-rate`, qualified component rates, `--weight-decay`, `--max-epochs`, `--lr-schedule`, `--warmup-epochs` | `<Rate / decay / schedule / warmup> for <optimized component>.` | Parameter groups/fallbacks, epoch versus update timebase, fractional warmup, active schedules, conditional defaults, planned horizon and saved-state inheritance. Templates do not change the current defaults. |
| Backbone training: `--trainable-blocks` | `Train <task-defined suffix of N transformer blocks>; 0 trains no transformer blocks.` | Suffix endpoint, source reachability, non-block backbone/head trainability, eligible architecture, original-image/online needs and separate LR. Finetune retains trainable non-block parameters at zero; strict downstream freezing is task-specific. Classify frozen CPU and online tuned execution paths need different device descriptions. |
| Augmentation and long tail: `--augmentation`, `--long-tail`, DRW controls | `Training <views / loss weighting>: <each supported value and meaning>.` | Task recipe, geometry/labels, fixed-feature limits and recovery. CB-DRW classification, positive detection VFL weighting and semantic pixel CE weighting are not one loss contract. |
| Validation/saves: `--select-by`, `--early-stopping-patience`, `--save-every-epochs` | `<Monitor / patience / snapshot cadence> for <validation or recovery role>.` | Monitor definition/direction, patience unit, ties/cadence, saved-best versus latest, checkpoint publication and resume. Do not introduce best selection into pretrain/finetune via shared wording. |
| Annotations: `--coco-instances`, `--categories`, `--assume-annotations-complete`, `--input-bbox-format` | `<Truth annotations / exact category selection / completeness assertion / input box format>.` | Truth versus foreground/reference inputs, category names/order/default scope, partial/unknown annotations and override precedence. Annotation presence alone does not establish completeness; input parsing is not output serialization. |
| Foreground/reference/calibration controls | `<Source / support / calibration selection> for <specific task stage>.` | Reference support types, alpha versus annotation/full-image meaning, fitting/calibration scope and matching query conditions. Same flag or value spelling across regions/exemplar is not identical behavior. |
| Scores, thresholds and caps | `<Threshold / cap> applied at <named prediction, ranking or evaluation stage>.` | Inclusive/exclusive boundary, unit, per-image/per-class scope and order versus filtering. Predict-time deletion cannot be recovered by evaluate; diagnostic thresholds/caps do not redefine official AP. `--max-detections` and COCO `--max-dets` are not synonyms. |
| Calibration/rejection: `--calibration`, `--score-method`, rejection thresholds | `<Calibration artifact / score / manual threshold> for <rejection decision>.` | Score direction/range, known/unknown selection roles, manual-versus-fitted interactions, gallery/model/feature identity and applicable inference recipe. Do not imply thresholds transfer across changed representations. |
| Runtime: `--device`, `--batch-size`, `--num-workers`, `--cpus`, `--seed`, `--deterministic` | `<Device / batch size / loading workers / CPU parallelism / seed> for <actual operation>.` / `Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model; fails explicitly on unsupported operations or unmet prerequisites.` | Encoding versus optimization versus report stages, tuned/frozen/fixed paths, caps, reserved options and fallback. State controlled randomness, not a cross-environment bitwise guarantee. Strict determinism is opt-in on applicable PyTorch training/encoding leaves, restores process flags, rejects unsupported cached/table/ONNX/offline modes and does not disable augmentation or add TTA/seed knobs to excluded tasks. |
| Offline evaluation: `--predictions`, `--truth-data` | `Saved <product> to evaluate against <exact truth selection>; no encoder runs.` | Accepted product family, row/coverage matching, required companion evidence and input/output separation. Online options retained in combined-mode leaves must have explicit offline applicability/rejection rules. |
| Output and recovery: `--out-dir`, `--overwrite`, `--resume` | `Directory for <product/report>.` / `Replace existing output after preflight.` / `Continue <training snapshot / same batch request>.` | Cleanup/failure residue, path versus boolean resume, saved configuration, repaired units and incompatible requests. Never promise generic rollback, atomicity or universal checkpoint support. |
| Product selection: `--output-kind` | `Product to write: <each value, contents and typical use>.` | Explain every supported value; extraction and ONNX export have different product contracts. State companion artifacts and feature/format constraints instead of transferring a value's meaning between commands. |
| Export/render controls: `--save-overlay`, `--save-object-crops`, `--save-masked-image`, `--output-bbox-format`, `--coco-representation`, `--coco-mask-format` | `Export <product/representation> in <coordinate/serialization form>.` | Task-specific accepted modes, original-image support, clipping/crop geometry, holes/fidelity and whether controls change scored predictions or presentation only. Box-only detection does not acquire segmentation/mask support through shared export names. |

#### Reuse and semantic boundaries

- Use the same name and reusable explanation only when role, type, applicability,
  units, source-mode effects and omission/inheritance semantics match. Specialize
  the component/stage phrase and constraints; do not copy unrelated choices or
  defaults just because a helper or option name is shared.
- Shared vision, training, input-validation and export behavior belongs to its
  lower-level owner under the master architecture. CLI modules own parsing and
  orchestration. Reuse existing definitions where semantics match, but do not
  import another task's CLI/runtime to obtain help text or add a global option
  registry solely to centralize prose. A local template is sufficient where there
  is real identical reuse; different help can be correct when behavior differs.
- Error messages use the leaf's implemented canonical spelling or unambiguous
  neutral wording. Shared validators accept the necessary naming context without
  importing CLI/schema merely to format an error; preserve input validation.
- Schema identity is command-scoped: use `(command path, parameter name)`, and that
  entry's first option spelling for canonical argv/display. Do not group by an
  internal identifier or flag alone. Help, schema, bilingual records and relevant
  Skill guidance change together only in an approved behavior/help migration.
- Logs/progress, scientific monitor/reproducibility/TTA rules and artifact schemas
  remain with their normative owners. This catalog governs how to explain those
  contracts; it neither approves warmup defaults nor adds TTA/strict-mode support.


### 5.2 Published help URLs

The built wheel packages `src/otuformer` only (`pyproject.toml`
`[tool.hatch.build.targets.wheel]`), so installed users do not have the
repository's `docs/` tree. Use a published URL:

```text
https://github.com/xtmtd/OTU-Former/blob/main/docs/commands/<name>.md
```

Define the base once in `src/otuformer/cli/` and compose per-document URLs from
it. The `main` ref may show documentation newer than the installed package;
pinning a ref from `__version__` remains a separate proposal, not an implicit
requirement.

## 6. Rules for a new CLI command

6.1 **Checklist.** A new command is not complete until all of the following
hold. An internal module with no CLI surface needs no README row and no command
document; document it in the relevant design spec only when it introduces an
architectural contract or user-visible behaviour. Apply this checklist to each
executable leaf, including nested downstream leaves. A navigation group links its
task manuals and does not acquire a synthetic executable parameter set; supported
leaves expose named options rather than positional arguments:

1. **README command table**: ensure the owning task/command has a row linking
   its manual. A new leaf in an existing multi-leaf manual need not add a duplicate
   task row; keep the manual mapping and command-tree closure checks current. No
   per-command reference prose is added to the README.
2. **Bilingual pair**: `docs/commands/<name>.md` and
   `docs/commands/<name>.cn.md`, both created in the same change, both opening
   with the language switch line.
3. **Skeleton**: the Section 4 section order, with the required sections present.
4. **Parameter fidelity**: every applicable flag has a record under its leaf and
   functional group, using the Section 4.2 fields where applicable. The runtime
   CLI is executable truth; structural tests compare documented options against
   it, while defaults/values and prose contracts are reviewed against runtime.
5. **Current contract notes**: preserve compatibility, behavior and format facts
   wherever they affect present use; a version-history section is not required.
6. **Help boundary**: help follows Section 5: concise purpose, representative
   examples, stable pointer, runtime options and short custom explanations.
7. **Design record**: if the module has a design spec, its per-command section
   states purpose, outputs, key constraints, and links to the relevant design
   specs; it does not repeat the flag list.
8. **Test coverage**: the documentation corpus test (Section 7) covers any
   user-visible contract the module introduces.
9. **Structure and pairing**: `test_every_command_doc_has_a_chinese_twin` and
   `test_command_doc_pairs_are_well_formed` pass.
10. **Shared-family review**: compare applicable names, roles, syntax, panels,
    help forms and semantic variants against §§4.1/5.1 before introducing a new
    synonym or copying a parameter bundle. Record the leaf's exact applicable
    panel sequence and common-option placements, including any task-specific
    subgroup order; check both live option metadata and rendered help. Record behavior differences with the
    task owner rather than silently broadening another task's supported modes.

6.2 **README exceptions (setup and operational content).** Installation,
`doctor`, `update`, and the cross-cutting behaviours (Logging, Graceful
Shutdown, Device Selection, Output Safety, Hugging Face weights, Version, Shell
Completion) stay inline in the READMEs. They are read before a run begins, next
to installation, and are short; splitting them into separate documents would add
a navigation hop and two more files without reducing duplication. This is the
only exception, and it covers setup and operational commands only — never the
analysis commands (`pretrain` … `export`).

6.3 **Command-table links.** Each README links to its own language's documents:
`README.md` → `docs/commands/<name>.md`, `README.cn.md` →
`docs/commands/<name>.cn.md`. Cross-language links would drop a Chinese reader
into an English document and make them switch by hand.

For `doctor` and `update`, which stay inline (Section 6.2), both READMEs carry an
explicit HTML anchor above the heading:

```html
<a id="doctor-command"></a>
## Doctor Command
```

so the table can link `#doctor-command` and `#update-command` from either file.
Both files carry both anchors, each immediately above its own second-level
heading, so the English and Chinese headings may differ in wording while the
anchors stay identical.
GitHub's automatic heading slugs are language- and Unicode-dependent —
`## doctor 命令` does not produce `#doctor-command` — so relying on them would
break the Chinese table. This is the repository's first use of intra-README
anchors; the rule is recorded here so it is not mistaken for a broken link. The
link test (Section 7.8) requires every fragment to correspond to an explicit
`<a id>`, so these two anchors are load-bearing rather than decorative.

## 7. Test corpus contract

Documentation assertions currently read `README.md` and `README.cn.md` by name.
Once the reference moves, those assertions would fail for a reason unrelated to
what they check. The replacement is a corpus helper so the assertions keep
testing the content and not the file layout.

7.1 **`tests/support/docs.py` provides the helpers:**

```python
COMMAND_DOCS = ROOT / "docs" / "commands"

def en_docs() -> list[tuple[Path, str]]:
    # README.md plus every command document that is NOT a .cn.md twin
    paths = [ROOT / "README.md"] + [
        p for p in sorted(COMMAND_DOCS.glob("*.md"))
        if not p.name.endswith(".cn.md")
    ]
    return [(p, p.read_text(encoding="utf-8")) for p in paths]

def cn_docs() -> list[tuple[Path, str]]:
    # README.cn.md plus every .cn.md twin
    paths = [ROOT / "README.cn.md"] + sorted(COMMAND_DOCS.glob("*.cn.md"))
    return [(p, p.read_text(encoding="utf-8")) for p in paths]

def all_docs() -> list[tuple[Path, str]]:
    return en_docs() + cn_docs()
```

The `not p.name.endswith(".cn.md")` filter is load-bearing: `*.md` also matches
`*.cn.md`, so without it an English-side assertion could be satisfied by a
Chinese document and would stop testing anything. Each helper returns
`(path, text)` pairs discovered by glob, so a new document is covered
automatically. `all_docs()` is the union of the two sides.

The same module defines the document **sets**, so the closure checks cannot
disagree about what a command document is:

```python
REFERENCE_DOCS = {"training-augmentation", "embedding-metrics"}

def english_doc_names() -> set[str]:
    # name.removesuffix, never Path.stem: Path("pretrain.cn.md").stem is
    # "pretrain.cn", which would leak Chinese twins into a command-name set.
    return {
        p.name.removesuffix(".md")
        for p in COMMAND_DOCS.glob("*.md")
        if not p.name.endswith(".cn.md")
    }

def command_doc_stems() -> set[str]:
    return english_doc_names() - REFERENCE_DOCS
```

`command_doc_stems()` is the single source for `test_command_doc_covers_every_cli_option`
(Section 7.6) and both closure checks ([landing plan §8.4](../plans/2026-09-29-otuformer-documentation-conventions.md#84-test-retargeting)). It is filtered, never
hardcoded: a new command document joins it automatically, and the two reference
documents are excluded because no single command owns them (Section 4.4).

7.2 **Positive assertions move to the relevant side.** An assertion that read
`README.md` becomes an assertion over `en_docs()`; one that read `README.cn.md`
becomes an assertion over `cn_docs()`. Assertions are retargeted, not rewritten:
the strings they check stay identical unless the string itself moved between
documents, in which case only the side changes.

7.3 **Negative assertions run over `all_docs()`.** Statements of the form "the
removed option `--on-empty-pseudo` must not be documented" are the ones most
likely to be reintroduced in a new file, so they must search the whole corpus,
not one side.

7.4 **Bilingual pairing and structure are enforced.**
`test_every_command_doc_has_a_chinese_twin` checks one-to-one `.md`/`.cn.md`
pairing. `test_command_doc_pairs_are_well_formed` checks the language-switch
line, required sections for each document kind, and matching translated section
order. When the Section 4 template changes in an approved batch, update the
validator's required sections and field checks in the same batch.

7.5 **Contract assertions live with the owning document.** Runtime help checks
cover rendered options and concise point-of-use warnings; corpus checks cover
the detailed contract. Update both sides together when an approved batch moves
or changes user-facing content.

7.6 **Option coverage follows executable leaves.** Walk the registered
Click/Typer command tree recursively. Navigation groups are not executable
leaves; top-level callbacks and nested classify/segment/detect leaves all need
coverage under their full command paths. Resolve the owning manual through the
current task/manual mapping, not a filename guessed from the last path component.

Read canonical spellings and aliases from each live parameter's option metadata,
excluding context and built-in help controls. Never derive external spelling from
an internal Python name alone: finetune's internal identifiers intentionally
retain old names, and several leaves accept compatibility aliases. Keep canonical
headings and alias metadata distinct as required by §4.2.

The bidirectional option/manual check detects missing and invented options in both
languages. Structural record/panel checks and manual type/default checks provide
additional coverage; rendered-help checks cover the user's actual presentation.
A four-family rank check alone is insufficient: check exact canonical common
panel titles, each leaf's full applicable panel sequence (including task-specific
subgroups), semantic placement of common-role options, and that no required leaf
is silently omitted. Capture rendered help at a fixed supported width to check
actual panel order, duplicate/missing panels and option visibility; do not rely
only on Python declaration order or a brittle byte-for-byte terminal snapshot.
Manual section/record checks cover the corresponding functional classification
in both languages, allowing the shared-first multi-leaf structure in §4.1.
Tests consume the registered tree and small explicit expected layouts/placements;
this rule does not require a production-wide dynamic option registry or a new
persisted schema field for help grouping.
None of these checks proves the scientific prose, supported source modes,
effective inheritance or cross-option side effects. Review those against the owning implementation and
contract. If argument shapes or command registration change, extend the tests
deliberately rather than weakening coverage to accommodate a missing leaf.

7.7 **Reference documents get literal pair-level checks instead.** A reference
document maps to no single command and carries no `Parameters` section
(Section 4.4), so 7.6 cannot apply. There is no generic "identifier" extraction:
an English/Chinese pair cannot be compared word by word, and backticked spans
include headings and prose. `test_reference_docs_pairs_agree` therefore asserts
explicit literals per document rather than a fuzzy token set.

Both reference documents assert the language-switch line and the normalized
section sequence across the pair (Section 7.4).

`training-augmentation`, where flags are the natural anchor:

- extract `--[a-z0-9-]+` from both files; the English and Chinese flag sets must
  be equal;
- both files must contain the required subset `--augmentation` and
  `--orientation-policy`.

`embedding-metrics`, where the contract is metric names rather than flags. These
identifiers stay in English inside the Chinese document, so one literal set works
on both sides:

```python
required = {
    "pretrain", "finetune", "extract",
    "StratifiedKFold", "kNN_Acc_k1", "Linear_Probing_Acc",
    "Linear_Probing_Balanced_Acc", "mAP", "Recall@k", "Silhouette_Score",
}
```

Two contract points are prose rather than identifiers, so they are asserted per
side with fixed fragments taken from the text this migration moves — not left to
whoever writes the translation:

```python
assert "empty CSV fields" in en_text
assert "not zeros" in en_text
assert "non-query samples" in en_text
assert "singleton" in en_text
assert "denominator" in en_text

assert "空 CSV 字段" in cn_text
assert "而非 0" in cn_text
assert "非查询样本" in cn_text
assert "单例标签" in cn_text
assert "作为分母" in cn_text
```

Every fragment above already occurs in the corresponding README section, so these
assertions constrain the migration instead of inventing new wording.

Because a reference document must not own a parameter table (Section 4.4), the
pair test also asserts the negative: `assert "## Parameters" not in en_text` and
`assert "## 参数" not in cn_text`. Nothing else would notice a reference document
growing a second copy of the flags it shares, which is the one rule the two
reference documents exist to enforce.

Equality is never sufficient on its own — two files that both omit
`--augmentation` would pass it. The assertions are `required <= present` and
`en == cn`, never `present == required`, because examples may legitimately name
other flags. Without the literal sets a reference document could keep its
headings and command names, drop the whole contract, and still pass.

7.8 **Cross-document links are asserted, not merely resolved.** Section 4.4 makes
reference documents reachable from the commands they serve, and the reverse.
Resolve local links and verify the required same-language edges separately;
plain-text command names are not links. The checks have different responsibilities:

- `test_local_document_links_resolve` — for every non-HTTP Markdown link in both
  READMEs and in every `docs/commands/*.md`: split off any `#fragment`; resolve
  the path part against the linking file's own directory, treating an empty path
  as the linking file itself; assert the target file exists; and, when a fragment
  is present, assert the target file contains an explicit `<a id="fragment">`.
  This is what catches a design-spec link left root-relative after its paragraph
  moves into `docs/commands/` ([landing plan §8.2](../plans/2026-09-29-otuformer-documentation-conventions.md#82-document-inventory)). Fragments are matched against
  explicit anchors rather than a reimplementation of GitHub's heading slugs: slug
  rules are language- and Unicode-dependent. The README operational anchors of
  §6.3 and any new fragment targets must remain explicit; do not rely on a fixed
  fragment count.
- `test_reference_links_are_correct` — assert the required edges, same language
  only: `pretrain` and `finetune` link `training-augmentation` and
  `embedding-metrics`; `extract` links `embedding-metrics`; the Chinese files
  link the `.cn.md` targets, not the English ones; and each reference document's
  `Affected Commands` section links back to the affected command documents in its
  own language. A reference document links the command document itself and not a
  `#parameters` fragment: a command document is mostly its `Parameters` section, so
  an extra anchor there would add boilerplate without improving the landing spot.

Without the second check the first is satisfied by any working link, so a
command document could quietly stop linking the contract that governs it.

## 8. Deliberately not done

- **No `CHANGELOG.md`.** Version history lives in git tags and in the per-release
  design specs under `docs/superpowers/specs/`; a third copy would drift. This is
  a standing decision, not an omission.
- **No `docs/commands/` index page.** The README command table is the index.
- **No `.zh.md` migration.** Section 3.2.
- **No bulk help/manual migration is authorized by this convention update.**
  Each implementation batch still needs separate approval.
- **No CI.** The repository has no CI configuration; the test suite remains the
  gate, run manually before the operator commits.
- **No `README.cn.md` rename, no `docs/superpowers` restructuring.** Out of scope
  and unrelated to the problem.

## 9. Validation principles

Use focused checks appropriate to the batch; a conventions update does not
require a full-suite run or authorize a CLI/manual migration. Existing corpus
checks remain responsible for bilingual pairs, required document structure,
README command links, local links and runtime option coverage. Runtime help/schema
is executable truth for names, types, defaults and choices; reviewers verify
parameter prose and effects against the implementation.

For a separately approved help/manual batch, validate the affected leaves and
bilingual files, rendered help, local links, and any changed input/output
contract. Report passed, skipped and failed counts separately, with skip reasons.
A skipped required check is not a pass.

## 10. Decision Record

- On 2026-12-10 the operator approved replacing extract/export `--use-student` with the `--feature-branch teacher|student`
  selector instead of keeping both spellings. Both flags had coexisted as a transitional adapter; the operator judged the doubled
  option confusing. The boolean was removed from both leaves, `resolve_feature_branch()` now takes only the selector, and the
  internal weight-source flag, checkpoints and provenance are unchanged. This is a breaking CLI change: scripts still passing
  `--use-student` exit with click's `No such option`. `normalize_feature_branch()` keeps its old/new conflict guard for schema
  callers, but the schema reports the removed key as `unknown parameter`. The removal is recorded in the Task 3 groundwork list
  of the project conventions plan.

- On reconsideration, the operator approved retaining `--cpus` for main CPU
  computation parallelism and `--num-workers` for image loading/preparation.
  This supersedes the earlier three-way CPU-name split. Explain each command's
  thread/process unit, controlled stage and cap in help; retain current resource
  semantics/defaults and do not promise a whole-program core limit.

- The operator approved the canonical naming targets in §5.1 after cross-leaf
  review, excluding network input-size renaming. Retain `--imgsz` and
  `--extract-size`. This approves development naming guidance and target
  mappings, not runtime migration, old-name removal, compatibility aliases,
  persistence changes or normalized defaults. Execution strategy and boolean
  branch-selector conversion rules remain to be decided before implementation.

- The documentation has three layers with a fixed link direction; the master
  design links to design specs only, and the README links to command documents.
- README is a front page plus setup and operational content; analysis-command
  reference prose lives in `docs/commands/`.
- `doctor` and `update` stay inline in the README next to installation; this is
  the only README exception.
- Documentation is fully bilingual with the `.cn.md` suffix, enforced by a
  pairing test and by a structure test over the pair; `README.cn.md` is not
  renamed. Each README links its own language's documents, and `doctor` /
  `update` use explicit HTML anchors so the anchors work in a Chinese heading.
  README section names come from the Section 3.5 mapping, so a test selects its
  parse boundary by the file's language instead of guessing at a translated
  heading.
- A shared flag is defined once per affected command surface, in that command
  document's `Parameters` section. The two reference documents (augmentation and
  embedding metrics) explain shared behaviour and carry no parameter table.
- The command table sits immediately before `## License`, not at the end of the
  file.
- Headings carry no version numbers. `Version Notes` is not required; current
  compatibility behavior belongs with the parameter or workflow it affects.
- Help is a concise entry point: keep runtime-rendered metadata, short custom
  purpose text, per-value notes for important algorithm choices, necessary
  point-of-use warnings, and a stable detailed-document link.
- Help pointers use a GitHub URL rather than a repository-relative path, because
  the wheel does not ship `docs/`.
- Safety-relevant warnings stay visible in help at the point of use; the
  command document carries the full explanation.
- URL assertions compare whitespace-stripped help output, because Rich wraps a
  long URL mid-word at the default width.
- Help-pointer, command-document, and README-row coverage is registry-driven, so
  a newly registered command fails the suite until it has all three.
- Documentation assertions read a corpus, so file layout changes cannot break
  content tests; negative assertions search the whole corpus, English-side
  helpers exclude `.cn.md`, option coverage is enforced bidirectionally over both
  sides of every `Parameters` list, and the root and per-command help-pointer
  rule is guarded by the extended help tests.
- The README's `Project Structure` links the real package directory, and the
  master design's tree is reduced to directories, because a hand-written
  file-by-file tree had already drifted.
- There is no standalone top-level `evaluate` command. Task-specific offline
  evaluation remains documented under its owning downstream task; do not infer
  absence of those leaves from the top-level command table.
- The README owns the inline `doctor` and `update` surfaces, and lists every
  option the CLI defines for them, including the `-y` alias of `--yes`.
- Local Markdown links must resolve from the linking file's own directory, and
  the command↔reference link edges are asserted per language: a paragraph moved
  into `docs/commands/` has to repoint its relative links. Fragments are matched
  against explicit `<a id>` anchors, never a heading-slug reimplementation, since
  slugs are language-dependent.
- A reference document must not grow a `Parameters` section; the pair test asserts
  its absence, so the single-definition rule of Section 4.1 stays enforced.
- Documentation coverage walks executable leaves recursively, including nested
  downstream tasks, and uses command-scoped option identities. Navigation groups
  are not surrogate commands; supported leaves expose named options.
- Each README's command table is asserted as a complete `command → target`
  mapping, so a wrong-but-existing target (an English row pointing at a `.cn.md`
  document, or `doctor` pointing at `#update-command`) fails.
- No `CHANGELOG.md`; the README command table remains the index. Commit and
  release decisions follow the parent plan and current operator authorization.

## 11. References

- [OTU-Former Toolbox Design](2026-03-29-otuformer-design.md)
- [OTU-Former Optional Register Tokens — Design](2026-09-28-otuformer-optional-registers-design.md)
- [OTU-Former Sparse-Label Fine-Tuning Design](2026-09-26-otuformer-sparse-label-pseudolabel-design.md)
- [OTU-Former v0.8.0 Metric-Loss Design](2026-09-24-otuformer-metric-loss-v080-design.md)
- [OTU-Former Training Augmentation Design](2026-09-07-otuformer-training-augmentation-design.md)
- Sibling project structure: `phyloAI` `README.md` + `docs/commands/*.md`
