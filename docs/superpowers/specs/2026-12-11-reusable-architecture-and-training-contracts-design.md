# Reusable Training Contracts

**Status: Proposed for operator review.** This proposal covers shared training behavior only; it does not define module ownership rules, which remain with the accepted [training modularity design](2026-11-07-training-modularity-cli-testing-design.md). It does not prescribe a migration schedule or authorize implementation changes; those belong in the active project plan and the affected feature designs.

## Purpose and Scope

Use these proposed conventions when adding or changing supported training workflows. The goal is consistent, maintainable development without forcing tasks with different semantics into one implementation.

The master design remains the concise authority for the project-wide layer model. Accepted training modularity constraints remain owned by [Training Modularity, CLI Help, and Verification](2026-11-07-training-modularity-cli-testing-design.md); this proposal does not restate or supersede that document. CLI manuals describe user-facing command behavior; they are not alternate policy sources.

## Training Workflow Contracts

### Learning-rate schedules

- A schedule contract includes its value at each boundary, timebase (epoch or optimizer update), warmup interpretation, minimum/terminal value, and resume behavior.
- Reuse a schedule implementation only when these properties match for all callers. Keep separate kernels when they intentionally produce different trajectories or restore state differently.
- Record resolved schedule settings needed to reproduce or resume a run. Reject inactive or contradictory options rather than silently ignoring them.
- A shared name such as `warmup-cosine` does not imply a shared timebase or identical update sequence.

### Trainable backbone blocks

- For workflows that train transformer blocks, the integer convention is `trainable_blocks=N`: the last N transformer blocks are trainable; zero means no transformer blocks are trainable. Reject counts greater than the available blocks.
- State workflow-specific constraints explicitly, including online encoding, read-layer reachability, task head behavior, and separate optimizer learning rates where applicable.
- Do not infer that two workflows have identical optimization semantics merely because they use the same integer block count.
- Prefer explicit counts for new interfaces. Retain old controls only as documented compatibility paths with deterministic resolution and resume identity.
- Persist the resolved trainable block set/count in new run metadata. A resumed run must reconstruct the exact trainable parameter set before optimizer state is loaded; reject mismatches with an actionable error.
- Arbitrary or non-contiguous layer selection requires a separate task-driven design, including optimizer, checkpoint, and resume semantics.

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

- The master architecture design owns the concise package/layer model.
- The accepted training modularity design owns module ownership/reuse, CLI/help constraints, and feature-specific verification requirements; this training-contract proposal does not replace those rules.
- The artifact-contract design owns persisted artifact schemas and compatibility policy.
- The development testing policy owns test selection, regression triggers, device boundaries, and evidence requirements.
- Project plans own task scope, file-level migration proposals, sequencing, approval gates, and acceptance records.
- CLI manuals, README, and workflow Skills describe supported user workflows and options; update them when approved changes alter those surfaces, without copying this normative policy wholesale.
