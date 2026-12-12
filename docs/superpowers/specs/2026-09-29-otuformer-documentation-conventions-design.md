# OTU-Former Documentation Conventions — Design

Original date: 2026-09-29
Status: **Current owner; Task 3 convention revision in progress.** The first `downstream-classify` heading-level batch is complete and accepted. The revised help/manual conventions and validator alignment are pending focused verification and operator acceptance.
Scope: README, runtime CLI help, and `docs/commands/` manuals. Workflow Skill changes are excluded from Task 3 and reserved for Task 7.

## 1. Purpose and scope

This document is the detailed owner for user-facing README, runtime CLI help,
and `docs/commands/` conventions. The master design states the layer boundaries
and links here; it does not duplicate these templates. Rules are maintained
against the current runtime command tree and focused documentation validation,
not release-specific file counts or one-time migration requirements.

Task 3's approved direction is concise help, command manuals as the full current
contract, consistent parameter classification and records, and no required
version-history section. The workflow Skill is outside Task 3 and remains
assigned to Task 7.

This document does not authorize runtime behavior or CLI changes, help/manual
migration batches, version changes, or releases. Those require the specific
proposals and approvals in the parent migration plan. The CSV `image`/`id` rule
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

Omit empty groups. A multi-leaf manual lists each leaf's applicable options in
full; common options are not replaced with a cross-page reference. Cross-cutting
reference documents may explain shared behavior but do not replace the leaf's
parameter record.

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
   and use only a few purpose-based subgroups inside task/algorithm.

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

Use this catalog when standardizing option names, defaults/choices, panel placement
or custom help. It is based on the 21 registered runtime leaves inspected for
this revision (238 distinct long option names plus `-y`; 239 declared flag spellings across 21 leaves; 65 long names occur in more than one leaf). The
listed defaults and meanings describe the current CLI, not approved target
values. A repeated name is reusable only when its role and behavior match; mark
other occurrences as explicit variants. Commands not named in a template keep
their leaf-specific parameters and use the general rules above.

#### Approved canonical parameter names

These target names are approved for functionally equivalent parameters in new
development and subsequent Task 3 migration proposals. They are not a claim that
the existing CLI already accepts them. Command manuals and runtime schemas must
continue to describe implemented spellings until their migration is completed.
Naming approval does not approve aliases, removal of old spellings, default or
behavior changes, or persisted-field migrations. The parent plan records the
approved preference to retain old spellings wherever feasible; exact alias
sets, exceptions and conversion rules remain batch execution decisions. Apply the same name only to the same functional
role, and preserve each leaf's actual input schema and applicability.

| Functional role | Canonical name | Existing spellings / affected leaves | Required distinction |
|---|---|---|---|
| Source image root | `--input-images-dir` | Replace `cam --images-dir`; retain existing uses elsewhere. | Requiredness and image/feature/cache modes remain leaf-specific. |
| Random seed | `--seed` | Replace `cluster --random-state`; retain existing uses elsewhere. | State the randomized operation; do not change its default or seed algorithm. |
| Total training epochs | `--max-epochs` | Replace `finetune --finetune-epochs`; retain pretrain and downstream training names. | Total includes completed epochs on resume, not additional epochs. |
| Base or primary learning rate | `--learning-rate` | Replace `pretrain --lr`; retain classify/segment primary head rates. | Explain the optimized component; a primary rate does not replace separately controlled component rates. |
| Explicit backbone learning rate | `--backbone-learning-rate` | Replace `finetune --finetune-lr`; retain segment's existing option. | Finetune backbone rate and segment unfrozen-block rate retain their different applicability/defaults. |
| Explicit head learning rate | `--head-learning-rate` | Replace `finetune --metric-head-lr`. | Includes the embedding head and, where applicable, classifier; preserve fallback to the backbone rate. Do not add a second name for a primary head rate already exposed as `--learning-rate`. |
| Best-epoch selection metric | `--select-by` | Replace `downstream classify train --monitor`; retain segment train's name. | Preserve task-specific choices, tie handling and early-stopping behavior. |
| Visualization switch | `--visualize` | Replace `downstream measure --visualise`. | Standardize spelling only; do not merge with `--save-overlay` or role-specific visualization controls. |
| General input selection CSV | `--input-data` | Replace `extract --label-csv` and `cam --label-csv`; retain downstream input-selection names. | Selection and metadata roles remain explicit; cluster's metrics label CSV stays `--label-csv` (existing `--labels` alias is not generalized). |
| Feature checkpoint branch | `--feature-branch` | Replace extract/export `--use-student` with an explicit `teacher`/`student` selector; retain downstream names. | Preserve per-product support and checkpoint-family behavior. A boolean-to-choice conversion needs explicit omission and conflict rules; pretrain initialization remains `--init-source`. |
| Support-estimation replicates | `--support-replicates` | Replace cluster `--num-replicates` and diversity `--nj-bootstrap`. | Zero disables; preserve UPGMA versus NJ outputs and defaults. |
| Support-estimation resampling | `--support-mode` | Retain cluster name; replace diversity `--nj-bootstrap-mode`. | Preserve `subsample` versus `bootstrap` meanings. |
| Support subsampling fraction | `--subsample-ratio` | Retain cluster name; replace diversity `--nj-subsample-ratio`. | Fraction of embedding dimensions; retain mode-specific applicability. |
| Main CPU computation parallelism | `--cpus` (retained) | Pretrain/finetune/extract/segment use numerical-library threads; cluster/diversity use support-estimation thread pools; measurement uses image-level processes. | Explain each leaf's unit, stage, default and cap. This is not a strict whole-program CPU-core limit; loading workers and nested library threads may be separate. |
| Image loading/preparation workers | `--num-workers` (retained) | Existing image-loading/preparation leaves; CAM currently marks it reserved. | Distinct from `--cpus` where both exist. Explain the actual stage and zero-worker behavior where supported; preserve reserved status. |

**Retained names and boundaries:** Do not rename network input-size controls in
this migration: retain `--imgsz`, `--extract-size` and the separate crop/tile
controls with their current roles. Retain `--cam-batch-size` separately from
`--batch-size` (the current CAM CLI caps its effective value at 8). Retain
`--num-workers` for DataLoader workers, including CAM's reserved status;
`--checkpoint`, `--head`, `--init-checkpoint` and `--init-source` for their distinct
model roles; path-valued versus boolean `--resume`; and separate
`--feature-norm` / `--feature-l2-normalize` controls. Existing shared role names
such as `--train-data`, `--val-data`, `--query-data`, `--gallery-data`,
`--truth-data`, `--known-data`, `--unknown-data`, `--visualize-data`,
`--out-dir`, `--overwrite`, `--device` and `--weight-decay` remain unchanged.
Defaults, CSV semantics and persistence contracts are not normalized by naming.

**CPU parallelism guidance:** Keep the existing `--cpus` name across numerical
threads, support-estimation thread pools and image-processing pools. These are
alternative implementations of a command's main CPU parallelism, not a reason
to expose separate names. Keep `--num-workers` independently adjustable for
image loading/preparation where applicable. Help must name the controlled stage
and unit (library threads, thread-pool workers or worker processes), plus any
serial behavior and effective cap needed to choose a value. Do not promise a
whole-program core limit or imply control of nested threads/other pools. Preserve
existing scheduling and defaults; this decision does not introduce a global
resource allocator. More specific controls require a demonstrated need to tune
multiple computation pools independently within one command.

**Learning-rate role guidance:** A primary `--learning-rate` may control the
pretraining model or a downstream task head; help must name the actual component.
An independently adjustable backbone/head rate uses its qualified name. In
finetune, explicitly state that `--head-learning-rate` covers the embedding head
and applicable classifier and defaults to `--backbone-learning-rate`. In
classify/segment training, state that the primary `--learning-rate` is for the
head and explain a separate backbone rate where available. Do not infer
identical optimized components or inheritance behavior from shared spelling.

**Validation and schema guidance:** When reporting renamed options, leaf-specific
errors use the implemented canonical spelling. Shared validators with different
leaf spellings use a leaf-supplied canonical spelling (from the existing runtime
option/schema metadata where available) or unambiguous neutral wording; do not
guess the flag from a preserved internal identifier. Do not import CLI/schema
code into core validators just to format an error. Test the user-visible message
for each affected renamed leaf. Unchanged `--cpus` errors remain valid.

Schema parameter identity is command-scoped: use `(command path, name)` for
internal lookup and the same entry's `opts[0]` for canonical display/argv. Neither
`name` nor `opts[0]` alone establishes cross-command semantic equivalence; compare
role, type, applicability and effects before aggregating parameter families.

#### Global templates

| Template | Current uses / distinctions | Reusable help form |
|---|---|---|
| Output directory `--out-dir` | 19 leaves. Required in downstream leaves; standalone commands have different `runs/<command>` defaults. Some outputs are products, others reports. | `Directory for <product/report>.` Runtime shows requiredness/default. Name the output role; add a safety/overlap constraint only where it differs. |
| Replace output `--overwrite` | 19 leaves, default `False`. Actual cleanup and failure residue differ by command. | `Replace existing output after preflight.` Add the command-specific cleanup/failure boundary; never imply rollback or atomicity generically. |
| Image root `--input-images-dir` | 12 current leaves; CAM currently uses `--images-dir` and targets the canonical name above. Required for image-backed training/extraction; optional or mode-dependent for downstream/cache and measurement workflows. | `Root directory of the source images.` Add when required and the exact mode/CSV column that uses it. |
| Model checkpoint `--checkpoint` | 12 leaves; required in `cam`/`export`, optional in feature-source alternatives, initialization input in `finetune`, resume is a separate option. | `Checkpoint used for <initialize/encode/infer/export>.` State the role, accepted family only when constrained, and source alternatives/conflicts. Never call initialization, inference and resume one contract. |
| Compute device `--device` | 12 leaves; current choices are `auto`, `cpu`, `cuda`, `mps`, usually default `auto`. Downstream linear heads may train on CPU while the device is used only for feature encoding. | `Device for <actual computation>.` Choices/default are runtime-rendered. Name the computation and any different device used by another stage. |
| Encoding batch `--batch-size` | 11 leaves, currently default `32`; scope differs between training updates and feature encoding. | `Batch size for <encoding / head updates / both>.` Keep the scope phrase; runtime renders the value. |
| Loader workers `--num-workers` | 12 leaves, current default `4`; `cam` marks the option reserved, while other commands use it for actual image loading/preparation. | `DataLoader workers for <loading stage>.` A reserved option must say it is reserved and must not borrow the active-worker template. |
| Reproducibility `--seed` | 11 current leaves, current default `42`; cluster's `--random-state` targets the same name; `evaluate` uses it for deterministic reporting rather than model inference. | `Random seed for <randomized operation>.` Add a range only if that leaf enforces one. |
| Main CPU parallelism `--cpus` | 10 leaves; numerical-library threads in pretrain/finetune/extract/segment, support-estimation thread pools in cluster/diversity, image-level processes in measurement; defaults include `1`, `8`, `12`. | `CPU threads for <libraries/operations>.` / `Thread-pool workers for support estimation.` / `Image worker processes; 1 runs serially, capped by selected image count.` Explain the actual stage/unit; preserve scope, default and cap without promising a whole-program CPU limit. |
| Existing-run recovery `--resume` | 9 leaves; path-valued checkpoint in pretrain/finetune/classify-train, boolean continuation in classify inference and segment. Omitted values may inherit saved settings; restrictions vary. | Path form: `Checkpoint for resuming <training run>.` Boolean form: `Continue this same request in <output directory>.` State input resupply, inheritance and overwrite compatibility only as applicable. |
| Selection CSVs | Shared role names include `--train-data`, `--val-data`, `--truth-data`, `--query-data`, `--gallery-data`, `--visualize-data`; schemas vary by workflow and image/feature mode. | `<Role> CSV selecting <rows>. Required columns: <minimum role-specific fields>.` For image-reading workflows, `image` is the image-root-relative path and row identity; with both columns, `image` resolves the file and `id` is stable identity; with only `id`, it must be a valid image-root-relative path and serves as both. In feature-only/result-selection workflows, `id` alone identifies the row and is not interpreted as an image path. Add the exact role-specific label/group/truth fields. |

#### Workflow-local parameter matrix

The matrix groups parameters by shared function across command families. The
name column records current spellings and approved canonical targets from the
table above; target spellings are not current CLI aliases until implemented. Reuse names and help when contracts
match; retain the listed leaf-specific constraints. Runtime-rendered types,
defaults and choices remain authoritative until a separately approved migration.

| Function / roles | Applicable leaves | Current name → approved target / retained name | Reusable help template | Keep explicit |
|---|---|---|---|---|
| Training selection | `pretrain`, `finetune`, `downstream classify train`, `downstream segment semantic train` | `--train-data` → `--train-data`; `--val-data` → `--val-data` | `CSV selecting <training/validation> rows with <required columns>.` | Labels are optional for pretrain; labels define classes for fine-tune/classification; segment uses supervised rows. Classification validation labels must cover training classes; segment validation rows must be disjoint. Image-reading identity follows §4.3, including `id`-only relative image paths. |
| Training duration/saves | Same four training leaves | `--finetune-epochs` → `--max-epochs`; other `--max-epochs` and `--save-every-epochs` retain their names | `Total training epochs, including completed epochs on resume.` / `Save a <checkpoint/recovery snapshot> every N epochs.` | Current total-epoch defaults are 20 for finetune (`--finetune-epochs`) and 50 for the other three leaves; preserve them. Segment calls it a recovery snapshot; retain final-save behavior where applicable. |
| Optimizer | Same four training leaves | `--lr` → `--learning-rate`; `--finetune-lr` → `--backbone-learning-rate`; `--metric-head-lr` → `--head-learning-rate`; existing `--learning-rate`, `--backbone-learning-rate` and `--weight-decay` retain their roles | `AdamW <learning rate/weight decay> for <model component>.` | Distinguish encoder vs head rates. Weight-decay defaults are 0.05 for pretrain and 0.0001 for fine-tune/classification/segment heads; do not silently normalize. |
| Training augmentation / recovery | Same four training leaves | `--augmentation` → `--augmentation`; path-valued `--resume` → `--resume` | `Training augmentation: <value>: <short meaning/use>; ...` / `Checkpoint path for resuming this training run; resupply matching inputs.` | Choices, experimental/cache/checkpoint constraints, snapshot identity, inherited settings and overwrite conflict vary by leaf. Explain every enum value. Boolean inference `--resume` is a different contract and is not included here. |
| Shared training runtime | Same four training leaves | `--batch-size`, `--num-workers`, `--device`, `--seed` keep current names | `Batch size for <head updates / feature encoding / both>.` / `DataLoader workers for <loading stage>.` / `Device for <actual computation>.` / `Random seed.` | Current batch size 32, workers 4, seed 42. Linear heads train on CPU; device selects feature-encoding device. Segment retains `--cpus` for numerical-library threads, separate from image-loading/preparation `--num-workers`. |
| Image-root and model source | `extract`, `cam`, classify `predict`/`retrieve`/`knn`/`calibrate`, segment `discover`/`semantic train`/`semantic predict`; also training leaves | CAM `--images-dir` → `--input-images-dir`; existing `--input-images-dir` and `--checkpoint` retain their names | `Root directory for image paths in the selected rows.` / `Checkpoint used to <initialize / encode / predict / export> for <operation>.` | Requiredness, cache/offline availability, checkpoint family and source alternatives vary. Initialization, inference, export and resume roles must not be conflated. Image IDs follow §4.3. |
| Feature representation / preprocessing | `extract`, `export`, CAM and downstream classify/segment leaves that expose these controls | `--use-student` → `--feature-branch` with the conversion rules above; existing `--feature-branch`, `--feature-layers`, `--feature-norm`, `--extract-size`, `--eval-transform` retain their names | `Feature/preprocessing setting for <operation>; omitted <uses default / inherits fitted-head or checkpoint setting>.` | State choices and explain each value briefly. Predict-time explicit values may have to match the fitted head. `--use-student` is not mechanically equivalent to branch selection; product applicability differs. |
| Feature product selection | `extract`, `export`, segment cache consumers | `--output-kind` → `--output-kind`; `--spatial-input` → `--spatial-input` | `Product to write: <value>: <what it contains and typical use>; ...` / `Completed spatial-feature product used instead of online checkpoint encoding.` | Explain every `--output-kind` value; extract and export produce different product contracts. State mutual exclusion and feature compatibility for spatial input. |
| Feature encoding / inference runtime | `extract`, `cam`, classify `predict`/`retrieve`/`knn`/`calibrate`, segment `discover`/`semantic train`/`semantic predict` | `--batch-size`, `--num-workers`, `--device`, `--seed` keep current names | Reuse global runtime templates, naming the encoded/predicted stage. | Cached input can bypass the encoder; `cam`'s worker option is reserved. Do not describe head training as device-accelerated when the head is CPU-trained. |
| Query / gallery / calibration rows | classify `predict`, `retrieve`, `knn`, `calibrate`, `evaluate` where exposed | `--query-data`, `--gallery-data`, `--known-data`, `--unknown-data` keep role names | `CSV selecting <query/gallery/known/unknown> rows with <required columns>; labels are <required/optional for this operation>.` | State scoring/calibration role and query-gallery ID disjointness where enforced. For image-reading modes follow §4.3; feature-only IDs are identities, not image paths. |
| General input selection | `extract`, `cam`, classify `predict`, segment `discover`/`semantic predict` | extract/CAM `--label-csv` → `--input-data`; existing `--input-data` retained | `CSV selecting input images with <required columns>; optional metadata: <fields>.` | Preserve each reader's current schema and selection behavior. Cluster's metrics-only label CSV keeps its name. Target CSV identity semantics do not independently authorize reader changes. |
| Best-epoch metric | classify `train`, segment `semantic train` | `--monitor` → `--select-by`; existing segment name retained | `Validation metric for best-epoch selection and early stopping: <value>: <meaning>; ...` | Choices, ties, warmup/weighting and early-stopping rules remain task-specific; resume identity is preserved. |
| Support estimation | `cluster`, `diversity` | `--num-replicates` / `--nj-bootstrap` → `--support-replicates`; `--nj-bootstrap-mode` → `--support-mode`; `--nj-subsample-ratio` → `--subsample-ratio`; `--cpus` retained | `Support-estimation replicates; 0 disables.` / `Resampling: subsample (without replacement) or bootstrap (with replacement).` / `Fraction of feature dimensions per subsample.` / `Thread-pool workers for support estimation.` | UPGMA clade support and NJ consensus products differ. Preserve defaults, seed behavior, output names and mode-specific applicability. |
| Saved-product evaluation | classify `evaluate`, segment `semantic evaluate`, offline segment `discover` | `--predictions` → `--predictions`; `--truth-data` → `--truth-data` | `Saved <prediction/ranking> product to evaluate; this mode does not run model inference.` / `CSV selecting the exact truth rows required for <metric/task>.` | State accepted artifact kind, exact truth matching/coverage and required companion evidence. Do not list encoder/checkpoint options for offline evaluation. |
| Report destination / replacement | All product and report leaves; especially saved-product evaluators | `--out-dir`, `--overwrite` keep current names | `Directory for <product/report>.` / `Replace existing output after preflight.` | Evaluation output must be separate from its input product. Describe cleanup and failure residue per leaf; never imply generic rollback/atomicity. |
| Measurement source / workers | `downstream measure` | `--cpus`, `--coco-instances`, `--mask-dir`, `--categories` retain their names | `Choose one input source: <COCO instance masks / explicit mask directory>.` / `Repeatable exact category name; omitted selects <runtime default>.` / `<Operation> worker processes; 1 runs serially.` | State image-root requirements, mask schema, category behavior and worker unit/cap. This budget is image-level process parallelism, distinct from numerical-library threads and support-estimation thread pools. |

This matrix is the reusable help-template source for functionally similar
parameters across workflows, including training, extraction/prediction and
evaluation. It is not a full inventory of leaf-specific algorithm controls;
those remain in command documents. An approved target name still needs an execution batch identifying affected
leaves and compatibility consequences; any default or behavior change needs its
own decision;
this matrix alone authorizes no runtime changes.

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
architectural contract or user-visible behaviour. Under the current
architecture, a top-level command is a single-callback sub-Typer app exposing
named options rather than positional arguments (the corpus tests enforce this):

1. **README command table**: one row added, with a link to the new document. No
   per-command prose is added to the README.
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

7.6 **Option coverage is enforced structurally, not by spot-check.** The
existing `test_command_doc_covers_every_cli_option` checks documented option
sets against the runtime command tree for each bilingual command manual. Extend
it in an approved implementation batch to validate leaf/group coverage and new
parameter-record fields; its current heading check does not prove defaults,
values, prose or effects match runtime.

Reading the headings matters: a flag merely mentioned inside a description would
otherwise be mistaken for a documented option. Real options come from
`mod.app.registered_callback.callback`, with `ctx` excluded, and each remaining
parameter's declared option strings read from its `OptionInfo.param_decls`,
falling back to the kebab-cased parameter name when that tuple is empty. Typer
infers `--foo` from a bare `foo: str = typer.Option(...)`, so a future command that
declares no explicit name would otherwise contribute an empty option set; this
project declares every option explicitly today, but the rule is a standing
convention (Section 6.1). Deriving kebab-case from the name alone is not enough,
because an option may declare an alias: `cluster` declares `--label-csv` together
with `--labels`, and `label_csv -> --label-csv` alone would make the documented
`--labels` look like a flag the CLI does not have.
`--label-csv` / `--labels` is the only such alias in the CLI today, but the rule
must handle aliases rather than the single case. Typer's `--help`,
`--install-completion`, and `--show-completion` are injected by Click and never
appear in the callback signature, so they need no filtering.

The current option-set comparison is bidirectional: a missing runtime option
or a documented non-option fails. It does not validate the full Section 4.2
record.
The two reference documents are excluded because no single command owns them
(Section 4.4); Section 7.7 covers them instead. These tests do not compare
defaults or allowed values; Section 9 states how those are verified. The
introspection follows the existing `_finetune_param_names` precedent in
`tests/test_cli_smoke.py`, and every command is a single-callback Typer app, so
one helper covers all of them.

Two assertions make that architecture explicit rather than assumed, so a future
change fails with a reason instead of silently deriving a wrong option set:
`assert not app.registered_commands`, because a top-level command must be
registered as a sub-Typer app; and `assert isinstance(parameter.default,
OptionInfo)` for every callback parameter, because `ArgumentInfo.param_decls` is
`None` and the kebab-case fallback would otherwise invent a bogus `--path` for a
positional argument. If a positional argument is ever genuinely needed, extend
the skeleton and these rules deliberately rather than loosening the test.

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
That obligation is currently unverified, so a missing link, a wrong-language
target, or plain-text command names would all pass. Two small checks close it:

- `test_local_document_links_resolve` — for every non-HTTP Markdown link in both
  READMEs and in every `docs/commands/*.md`: split off any `#fragment`; resolve
  the path part against the linking file's own directory, treating an empty path
  as the linking file itself; assert the target file exists; and, when a fragment
  is present, assert the target file contains an explicit `<a id="fragment">`.
  This is what catches a design-spec link left root-relative after its paragraph
  moves into `docs/commands/` ([landing plan §8.2](../plans/2026-09-29-otuformer-documentation-conventions.md#82-document-inventory)). Fragments are matched against
  explicit anchors rather than a reimplementation of GitHub's heading slugs: slug
  rules are language- and Unicode-dependent, so a slugifier would give false
  results on the Chinese files. Only two fragments exist in the whole set — the
  `doctor` and `update` README anchors of Section 6.3 — so the strict rule costs
  nothing, and it is what makes those anchors load-bearing rather than
  decorative.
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
- The `evaluate` sub-section is deleted rather than recorded: there is no
  `evaluate` command and no design for one, so the master design does not
  mention it at all.
- The README owns the inline `doctor` and `update` surfaces, and lists every
  option the CLI defines for them, including the `-y` alias of `--yes`.
- Local Markdown links must resolve from the linking file's own directory, and
  the command↔reference link edges are asserted per language: a paragraph moved
  into `docs/commands/` has to repoint its relative links. Fragments are matched
  against explicit `<a id>` anchors, never a heading-slug reimplementation, since
  slugs are language-dependent.
- A reference document must not grow a `Parameters` section; the pair test asserts
  its absence, so the single-definition rule of Section 4.1 stays enforced.
- Top-level commands are single-callback sub-Typer apps exposing named options;
  the documentation tests assert that shape instead of assuming it, so a future
  positional argument fails with an explicit message.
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
