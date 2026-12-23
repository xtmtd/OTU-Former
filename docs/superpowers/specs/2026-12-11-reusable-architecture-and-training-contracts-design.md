# Reusable Training Contracts

**Status: Design of record.** The baseline was approved on 2026-12-12, the augmentation amendment on 2026-12-13, the shared feature contracts — including preset consistency and block-output source contracts — on 2026-12-14, and the global CLS learned-fusion/pooled-patch amendment on 2026-12-15. The shared multi-level spatial-output and multi-scale inference principles were approved on 2026-12-22; their interfaces, persisted-format details, implementation plan and execution remain separately gated.

## Purpose and Scope

Use these conventions when adding or changing supported training workflows. The shared feature contracts apply wherever `pretrain`, `finetune`, `extract`, or a downstream task reads the corresponding representation. The SSL downstream training conventions apply only to SSL-initialized downstream workflows. Each workflow retains its own objectives, freezing policy, and optimization semantics.

The master design remains the concise authority for the project-wide layer model and package placement rules; this document does not restate or supersede those rules. CLI manuals describe user-facing command behavior; they are not alternate policy sources.

## Shared Feature Contracts

These rules govern features a workflow elects to support. They do not select algorithms, add runtime options, change existing defaults, require every consumer to support every representation, or authorize an implementation or persisted-format change. Existing workflow defaults remain in force.

### Feature sources and readout

- Specify three choices independently. Which outputs are read? How are they combined? Which parameters can the loss update? Reading non-adjacent blocks is compatible with a frozen encoder or a trainable suffix. Training the last four blocks alone implies no four-layer readout.
- Resolve layer selections against the actual backbone depth. Preserve the ordered source identities and their indexing convention. For example, the 3rd, 6th, 9th, and 12th complete blocks of a 12-block ViT are `blocks.2`, `blocks.5`, `blocks.8`, and `blocks.11`. A layer count alone cannot distinguish these from the final four. Define rounding and reject invalid or ambiguous selections before use.
- When workflows adopt the same named layer preset, its meaning must resolve consistently to ordered complete-block sources across those consumers. Each feature or training design owns its applicable preset definitions and resolution rules, and may delegate them to a shared resolver owned by an approved design; a consumer may support only the presets that fit its task. Shared names do not require a new CLI option or change workflow defaults.
- Identify the encoder branch, representation kind, and exact read position. Distinguish a patch embedding from the output of `blocks.0`, a block CLS token from a projected metric embedding, and a spatial grid from prefix tokens. Specify whether the final backbone norm has already run. A new source needs its own supported semantics before it can be selected.
- Reuse the existing block selection, capture, and tensor aggregation behavior in `vision` where the semantics match. A shared block-output source contract identifies the ordered complete-block outputs each caller must capture during its own forward. It does not require a shared capture implementation or lifecycle, and does not define the forward topology, train/eval mode, gradient context, detachment, prefix removal, normalization, or aggregation. Those remain defined by each consumer's approved feature or training contract; capture must preserve them. Prefer one backbone pass per input view and branch for the requested outputs. Preserve the training gradient path, teacher detachment, masking, and separate views required by the objective.

### Fixed aggregation and learned fusion

- Define the ordered inputs, widths, and normalization stages, including whether each operation runs per source or after aggregation. Preserve source order and channel boundaries for concatenation. Require compatible shapes for a mean. A mean cannot supply separate layer inputs to a later decoder.
- Identify the axis of each reduction. Combining layers at each patch position preserves the grid. Pooling positions into an image vector removes that grid. When a workflow uses both, specify their order and the normalization applied to each input and output.
- For spatial features, specify the grid, coordinate frame, valid support, and any alignment or resampling. Block depth and spatial resolution are independent. A decoder that constructs a pyramid from same-grid features must define the geometry of each output scale.
- Distinguish multi-layer reading, cross-layer fusion, multi-level spatial output, and inference over multiple input sizes. A multi-level output declares the selected levels, deterministic order, source/fusion-stage identities, output roles (encoded source, projected source, fused stage or final output), channels, actual grids, coordinate mappings and valid support. A level name alone does not identify its tensor semantics; coordinate mappings reuse the spatial geometry owner's conventions and identify the applicable resampling policy. Reuse matching fusion computation without silently replacing an existing consumer's final-output semantics. Constructed or interpolated levels do not establish newly encoded image detail. The [spatial fusion design](2026-12-16-reusable-spatial-feature-fusion-design.md#multi-level-output-amendment--2026-12-22) owns the approved extension direction; task designs select the levels they consume. This does not require every task to accept multi-level input.
- Distinguish fixed operations such as `per-layer`, `mean`, and `concat` from learned projections or progressive fusion. A learned projection after a fixed concatenation belongs to the fitted model. Identify who owns its weights, training state, and inference path. Reuse of module code across tasks does not imply interchangeable fitted weights. A workflow design that adopts a learned or fused representation defines its task support and operational details; this shared contract does not add runtime options, change defaults, require every consumer to support it, or authorize implementation or persisted-format changes.
- For learned layer weighting, define the ordered sources, weight normalization, and dimensions over which each weight is shared. Inputs must have compatible widths and semantics at combination. The fitted model owns the learned weights; bind them to the ordered source identities and preserve them through training, resume, inference, extraction, and export, including when the encoder is frozen. When multiple workflows use the same readout semantics, they may share the readout implementation, but each workflow owns its fitted weights, optimizer state, task head, and checkpoint lifecycle. A single-source preset uses the existing `per-layer` identity readout and has no learned layer-weighting operation; reject an incompatible preset/aggregation pair rather than silently dropping the requested operation or persisting an ambiguous second identity.
- For global CLS combined with pooled patch features, specify each branch's ordered sources, normalization, pooling axis, output width, and position in the final vector. Preserve branch/channel order in identity and serialization. Remove prefix tokens before patch pooling. Define valid image support, partial-coverage weighting, padding behavior, and empty-support handling. Keep geometric validity distinct from foreground selection. State whether pooling or branch fusion has fitted weights and which fitted model owns them. The resulting representation identity must distinguish it from CLS-only features even when widths happen to match; branch-wise and whole-vector post-fusion normalization are distinct operations and must not share an identity.
- When both online and exported inputs are supported for the same representation, require compatible feature identity and numerical semantics at the point of consumption. Validate preprocessing, checkpoint and branch identity, selected sources, normalization, aggregation, pooling and geometry as applicable. A frozen encoder can still feed a trainable fusion module. A fixed product cannot provide gradients to its source encoder.

### Workflow responsibilities and compatibility

- **Pretraining** owns its teacher targets. Specify the source view and branch, selected positions and layers, aggregation stage, target space, and gradient and update rules. Continuous feature regression and prototype prediction may share source selection. For prototype targets, define where the head, centering, temperature, and probability conversion occur. Averaging features before a nonlinear head, logits, or probabilities gives different objectives. Auxiliary structure supervision needs a separate definition of valid pairs, reduction, and training state.
- **Global tasks** may share CLS readout, layer aggregation, and patch pooling semantics and may reuse readout implementation when behavior matches. Each task owns its fitted fusion parameters and task head. When combining CLS with pooled patches, identify each branch's sources, normalization, output width, and position in the combined vector. Exclude prefix tokens from patch pooling. Define valid image support, padding, partial coverage and empty-support behavior. Distinguish geometric validity from foreground selection and record any required masks or fitted pooling weights.
- `finetune` owns its metric head and the representation used for distance comparisons. Classification owns its classifier and input feature identity. Preserve the distinction between the fused task-head input and each fitted task output in supported extraction, prediction, and export paths. Do not assume distance thresholds transfer to a changed representation.
- **Spatial tasks** own their task heads, prediction geometry, and supervision. Reusable spatial fusion components produce features with declared output geometry and may combine grids once or progressively at one or more resolutions. Share learned components when real consumers require the same semantics; sharing implementation does not imply sharing fitted weights. Task-owned fusion may remain trainable with a frozen encoder, and its fitted state follows the owning model's lifecycle. Keep task-specific heads and output interpretation with their owners. The [reusable spatial feature fusion design](2026-12-16-reusable-spatial-feature-fusion-design.md) records the A/B/C contracts approved on 2026-12-16; implementation and exact persisted-format changes remain subject to separate plan and execution approval.
- Record the resolved feature contract and fitted component identities needed to reconstruct each supported training, validation, prediction, extraction, and export path. For learned or fused global readouts, include ordered sources, processing and normalization stages, aggregation/pooling semantics, output identity, and fitted fusion state as applicable. When a workflow publishes separate fitted readout state and task-head snapshots, each snapshot and the selected deployment head must bind the immutable readout state from the same run and epoch/update; resume and inference validate that pairing before use. Keep training-only targets separate from inference requirements. On resume, validate the resolved sources, processing order, fitted state, and trainable parameter set before optimizer loading or output mutation. Interpret missing historical fields using the original recipe. In particular, the existing `masked-feature` target uses the final four blocks and `ibot` uses the final block. Neither legacy recipe implies a new selection policy.

## Training Workflow Contracts

### Learning-rate schedules

- A schedule contract includes its value at each boundary, timebase (epoch or optimizer update), warmup interpretation, minimum/terminal value, and resume behavior.
- Reuse a schedule implementation only when these properties match for all callers. Keep separate kernels when they intentionally produce different trajectories or restore state differently.
- Record resolved schedule settings needed to reproduce or resume a run. Reject inactive or contradictory options rather than silently ignoring them.
- A shared name such as `warmup-cosine` does not imply a shared timebase or identical update sequence.

### SSL downstream feature and backbone-training modes

- A downstream task initialized from SSL weights may consume task-compatible online features or compatible fixed features exported by `extract`. These are distinct input paths; neither implies the other is implemented for every task.
- A task documents the feature forms it accepts (for example, image-level CLS embeddings or spatial block grids), supported layer/branch and normalization choices, preprocessing/geometry requirements, and identity checks. A feature's matching width or filename alone does not establish compatibility. Do not require every task to consume every exported form, fuse layers, or treat representations as interchangeable without task-specific evidence.
- New SSL-initialized downstream interfaces should express backbone training as an explicit block count (`trainable_blocks=N`) by default. Document any exception required by the task architecture or method. Each workflow defines its own default value for N. Both `downstream classify train` and `downstream segment semantic train` default to `0` (frozen backbone).
- The task head or decoder remains trainable. Zero leaves all transformer blocks frozen. A positive N selects the last N transformer blocks for training. Reject negative counts and counts exceeding the backbone depth.
- Fixed-feature training uses the compatible exported representation and trains the task-owned head/decoder and any supported learned fusion module without backbone updates. State workflow-specific constraints explicitly, including online versus precomputed extraction, read-layer reachability, task head behavior, and separate optimizer learning rates where applicable.
- Do not infer identical optimization semantics merely because two workflows use the same block count or both consume fixed features.
- Retain old controls only as documented compatibility paths with deterministic resolution and resume identity.
- Persist the resolved trainable block set/count or fixed feature identity in new run metadata as applicable. A resumed run must reconstruct the exact trainable parameter set or feature contract before optimizer state is loaded; reject mismatches with an actionable error.
- Arbitrary or non-contiguous **unfreezing** requires a separate task-driven design covering optimizer, checkpoint, and resume semantics. This restriction concerns updates to backbone parameters. Readout follows the shared feature contracts above. Reject configurations where selected outputs leave requested trainable blocks unreachable from the loss.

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

## Shared Spatial Inference Contracts

**Amendment status:** Principles approved 2026-12-22; implementation and exact persisted-format changes require separate design, plan and execution approval.

A **view scale** is an encoder input size, a **fusion level** is a feature/fusion stage within one encoded view, and a **window** is a source-image crop in original coordinates.

- Share view planning, input-size validation, feature-identity checks, geometry and resource-budget calculations where their semantics match. Keep task heads, prediction interpretation, result combination and workflow lifecycle with their owners. Place reusable components below task orchestration; do not make one task's runtime the common library or introduce a generic plugin framework.
- Distinguish a fitted base input size from additional inference sizes and source-image windows. Each adopting task defines supported modes, inheritance, positional adaptation and rejection rules. Validate resolved sizes and windows, including repeated or incompatible requests, before inference or output mutation. Preserve deterministic view order and bounded work; task owners define the applicable budgets and failure policy.
- Across sizes or windows, preserve the fitted encoder/branch, ordered feature sources, normalization, fusion recipe and fitted parameters. Derive each view's actual input/grid geometry, fusion-level geometry and positional metadata from the same declared native lattice and adaptation policy; do not require size-dependent fields to be identical.
- Retain each view's mapping to original-image coordinates and valid support. A feature cache represents only its recorded views; resizing cached activations is not newly encoded image evidence. Require online encoding or explicitly compatible pre-encoded views for additional input sizes or windows.
- Combine predictions only under a task-defined rule in a declared common coordinate frame. Semantic pixel probabilities, detection boxes and instance masks are not interchangeable outputs; query indices are not cross-view object identities. Each task defines how partial or absent valid support affects prediction eligibility, combination, duplicate handling, scoring and uncovered output. Keep probability fusion, duplicate handling, boundary/truncation policy, score interpretation and filtering with their task owners. Sharing view machinery does not authorize changing an existing prediction recipe.
- Record the resolved inference settings and source/model identities needed to reproduce results and validate interrupted recovery under existing output-safety contracts. Persisted schemas and compatibility decisions remain with their artifact owners. Shared principles do not add options, require all commands to adopt TTA/sliding, or authorize model/product migrations.

The [segmentation adoption amendment](2026-12-04-downstream-segmentation-design.md#16-shared-spatial-inference-adoption--2026-12-22) preserves current semantic prediction behavior while adopting matching shared components. The [downstream detection design](2026-12-22-downstream-detection-design.md) is the second consumer and pins the detection-specific adoption of these shared contracts.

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
- The [spatial feature-reading design](2026-11-12-spatial-geometry-features-design.md) owns spatial feature products. The [artifact and table contracts design, X-06](2026-12-10-artifact-and-table-contracts-design.md#scope-and-existing-owners) covers the embedding artifact family; the [v1 product design](2026-03-29-otuformer-v1-product-design.md#13-extract) records the `embeddings.csv` columns. The [extract command guide](../../commands/extract.md) documents the user-facing command contract. The [shared feature contracts](#shared-feature-contracts) define common readout and identity requirements. The [SSL downstream conventions](#ssl-downstream-feature-and-backbone-training-modes) govern backbone updates for applicable tasks.
- The artifact-contract design owns persisted artifact schemas and compatibility policy.
- The development testing policy owns test selection, regression triggers, device boundaries, and evidence requirements.
- Project plans own task scope, file-level migration proposals, sequencing, approval gates, and acceptance records.
- CLI manuals, README, and workflow Skills describe supported user workflows and options; update them when approved changes alter those surfaces, without copying this normative policy wholesale.
