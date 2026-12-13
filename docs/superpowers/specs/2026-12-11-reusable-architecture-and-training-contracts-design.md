# Reusable Training Contracts

**Status: Design of record.** Baseline approved 2026-12-12; Augmentation contracts amendment approved 2026-12-13.

## Purpose and Scope

Use these conventions when adding or changing supported training workflows. The goal is consistent, maintainable development without forcing tasks with different semantics into one implementation. The downstream feature-mode and trainable-block guidance below applies to SSL-initialized downstream workflows; it does not prescribe pretraining behavior or change `finetune`.

The master design remains the concise authority for the project-wide layer model and package placement rules; this document does not restate or supersede those rules. CLI manuals describe user-facing command behavior; they are not alternate policy sources.

## Training Workflow Contracts

### Learning-rate schedules

- A schedule contract includes its value at each boundary, timebase (epoch or optimizer update), warmup interpretation, minimum/terminal value, and resume behavior.
- Reuse a schedule implementation only when these properties match for all callers. Keep separate kernels when they intentionally produce different trajectories or restore state differently.
- Record resolved schedule settings needed to reproduce or resume a run. Reject inactive or contradictory options rather than silently ignoring them.
- A shared name such as `warmup-cosine` does not imply a shared timebase or identical update sequence.

### SSL downstream feature and backbone-training modes

- A downstream task initialized from SSL weights may consume task-compatible online features or compatible fixed features exported by `extract`. These are distinct input paths; neither implies the other is implemented for every task.
- A task documents the feature forms it accepts (for example, image-level CLS embeddings or spatial block grids), supported layer/branch and normalization choices, preprocessing/geometry requirements, and identity checks. A feature's matching width or filename alone does not establish compatibility. Do not require every task to consume every exported form, fuse layers, or treat representations as interchangeable without task-specific evidence.
- For an applicable SSL-initialized downstream workflow that trains the backbone, use the convention `trainable_blocks=N`: the task-owned head/decoder remains trainable and the last N transformer blocks may also be trained; zero means no transformer blocks are trainable. Reject counts greater than the available blocks. This is the default for applicable SSL downstream workflows; a task may document a justified exception when its architecture or method does not fit.
- Fixed-feature training uses the compatible exported representation and trains the task-owned head/decoder without backbone updates. State workflow-specific constraints explicitly, including online versus precomputed extraction, read-layer reachability, task head behavior, and separate optimizer learning rates where applicable.
- Do not infer identical optimization semantics merely because two workflows use the same block count or both consume fixed features.
- For this SSL downstream convention, prefer explicit counts in new interfaces. Retain old controls only as documented compatibility paths with deterministic resolution and resume identity.
- Persist the resolved trainable block set/count or fixed feature identity in new run metadata as applicable. A resumed run must reconstruct the exact trainable parameter set or feature contract before optimizer state is loaded; reject mismatches with an actionable error.
- Arbitrary or non-contiguous layer selection requires a separate task-driven design, including optimizer, checkpoint, and resume semantics; it is not part of this convention.

### Augmentation contracts

**Amendment status:** Approved 2026-12-13.

- Augmentation profiles are task-scoped. Define their expanded geometric/photometric settings and the version or identity needed for reproducibility and recovery; a shared profile name does not establish identical transformations across tasks.
- State the biological invariances explicitly, including view/marker identity, rotation/reflection, diagnostic colors, and specimen retention. Do not infer orientation invariance from a workflow name or add transformations merely to make profiles look consistent.
- Separate stochastic training views from deterministic validation/inference preprocessing. Sharing a contract does not authorize changing a scientific recipe.
- Apply sampled geometry consistently to every coupled input and target: RGB, categorical labels, valid/coverage regions, coordinate traces, and paired views as applicable. Specify interpolation, ignore/padding, and correspondence rules; keep SSL multi-view and weak-teacher details with their recipe owner.
- Image augmentation requires original images and online encoding. Fixed feature tables or caches cannot acquire image-space augmentation after extraction; each workflow states which input paths support it.
- Record seeds, sample/epoch identity, worker behavior, and the RNG state needed for continuation. Configuration traceability is not a promise of bitwise replay across devices or library versions.
- Before optimizer loading or output mutation, reject explicit recipe conflicts and incompatible expanded configurations on resume. Keep initialization and resume inheritance task-specific; do not silently replace historical recipes with a new profile default.

Concrete transforms, supported profiles and task-specific geometry remain with their feature/recipe owners, including the [training augmentation design](2026-09-07-otuformer-training-augmentation-design.md) and [segmentation design](2026-12-04-downstream-segmentation-design.md). This shared contract neither unifies those recipes nor authorizes runtime or persisted-format changes by itself.

### Long-tail handling

- Share class-weight arithmetic when the method, normalization, schedule, and missing-class behavior are identical. Keep one implementation for genuinely shared CB-DRW behavior rather than copying it into each trainer.
- Do not conflate different loss contexts, such as classification CB-DRW and segmentation pixel/class-weighted cross entropy. Each workflow owns its supported methods and applicability constraints.
- Record resolved method parameters and the data counts or other inputs needed to reproduce training and resume consistently.

### Validation, selection, and early stopping

- Each workflow explicitly identifies its validation monitor, optimization direction, selected checkpoint/epoch, and stopping reason.
- Preserve task-specific metrics and selection rules. Do not force unrelated tasks onto a common metric or universal early-stopping policy.
- Represent unavailable metrics distinctly from measured zero, and define what happens when the selected monitor is unavailable.
- If patience-based stopping is supported, document the patience unit, improvement/tie rule, validation cadence, selected-best behavior, and resume state. A flag with the same name is reusable only when those semantics match.

### Evaluation and reporting

- Reuse evaluation, data-manifest, and reporting helpers when both behavior and output contracts match. Keep task-owned reporting when fields, units, missing-value rules, lifecycle, or consumer expectations differ.
- Separate evaluation computation from presentation where both command-line and domain workflows need the same domain result. CLI modules own command orchestration and terminal presentation; domain modules own reusable scientific behavior.
- Treat checkpoint and report formats as compatibility contracts. Any persisted schema change follows the artifact-contract authority and its migration decision; this document does not redefine those schemas.

## Configuration, Checkpoints, and Resume

- New options state applicability and are validated before output creation or destructive overwrite.
- Persist resolved values that affect model structure, trainable parameters, optimizer groups, data identity, schedule progress, validation selection, or loss behavior when needed to reproduce and resume a run.
- A resume must validate identity and parameter-group compatibility before loading optimizer state. Do not rely on a downstream shape/load error to explain configuration drift.
- Legacy configuration without a newer field is interpreted according to the documented legacy behavior; it must not be silently assigned a new default that changes the trainable model or optimizer layout.
- A deprecated option remains deterministic and documented until its removal is separately approved. Conflicting old and new options are rejected unless precedence is explicitly specified.

## Performance

- Establish stage-specific evidence before optimizing. Distinguish startup/model construction, data loading and augmentation, forward/backward training, validation/evaluation, and checkpoint/report writing.
- Record the device/hardware, model, data scale, batch size, workers, warm-up treatment, and steady-state measurements needed to interpret a result.
- Freezing parameters prevents their gradient and optimizer updates; it does not by itself guarantee that the model forward pass or data pipeline is skipped. Diagnose actual stage costs before changing execution paths.
- Performance instrumentation and optimization must preserve scientific behavior, reproducibility, checkpoint/resume semantics, and output safety.

## Relationship to Other Documents

- The master architecture design owns the concise package/layer model, placement rules, and dependency direction; the documentation conventions own README and CLI help. This document does not replace those rules.
- The [spatial feature-reading design](2026-11-12-spatial-geometry-features-design.md) owns spatial feature products. The [artifact and table contracts design, X-06](2026-12-10-artifact-and-table-contracts-design.md#scope-and-existing-owners) covers the embedding artifact family; the [v1 product design](2026-03-29-otuformer-v1-product-design.md#13-extract) records the `embeddings.csv` columns. The [extract command guide](../../commands/extract.md) documents the user-facing command contract. Feature identity requirements are stated in the Training Workflow Contracts above.
- The artifact-contract design owns persisted artifact schemas and compatibility policy.
- The development testing policy owns test selection, regression triggers, device boundaries, and evidence requirements.
- Project plans own task scope, file-level migration proposals, sequencing, approval gates, and acceptance records.
- CLI manuals, README, and workflow Skills describe supported user workflows and options; update them when approved changes alter those surfaces, without copying this normative policy wholesale.
