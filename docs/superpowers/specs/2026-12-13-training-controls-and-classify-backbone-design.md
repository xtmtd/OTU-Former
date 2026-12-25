# Training Controls and Classification Backbone Adaptation

**Date:** 2026-12-13

**Status:** Implemented locally (2026-12-13). The operator approved the §6 persisted-format delta and the per-task commit policy, and authorized execution of the [implementation plan](../plans/2026-12-13-training-controls-and-classify-backbone.md). Behavior, formats and file mappings below are now implementation evidence for the named task gates; they are not a release statement. Nothing is pushed, tagged or version-bumped, the full suite was not rerun, and no external-reader, CUDA/MPS-equivalence or generalization claim follows. Operator acceptance of the final candidate remains open.

## 1. Intent and authority

Complete useful controls across pretrain, metric-learning finetune, downstream classify train, and downstream segment semantic train without merging their training loops or scientific recipes. Consistency means explicit, reproducible contracts, not identical optimization behavior for different tasks.

The [master design](2026-03-29-otuformer-design.md) owns architecture and placement. [Reusable training contracts](2026-12-11-reusable-architecture-and-training-contracts-design.md) owns shared training policy. [Artifact contracts](2026-12-10-artifact-and-table-contracts-design.md) governs artifact-specific compatibility review; binary checkpoints remain with their checkpoint/feature owners. [Testing policy](2026-11-07-development-testing-policy.md), [documentation conventions](2026-09-29-otuformer-documentation-conventions-design.md), and [run logging](2026-12-10-cli-output-and-run-logging-design.md) retain their authority.

This topic owns the approved-change proposal, including classify-adapted checkpoint capabilities. Existing behavior remains authoritative until implementation is separately approved and verified.

## 2. Goals, non-goals, and approaches

### Goals

- Offer constant and warmup-cosine learning rates in all four training commands while preserving defaults and historical recovery.
- Add online last-N-block adaptation to classify, aligned with segment's strict trainable-parameter scope and encoder mode.
- Preserve finetune's intentional metric-learning freeze semantics.
- Make augmentation applicability, geometry, identity, and reproducibility explicit without changing recipes.
- Preserve selection, stopping, provenance, output safety, and downstream feature-space identity.

### Non-goals and anti-goals

- No universal Trainer, universal validation metric, or generic augmentation pipeline.
- No new pretrain/finetune validation protocol or early stopping.
- No finetune freeze migration, new freeze-mode flag, progressive unfreezing, arbitrary block lists, or layer-wise LR decay.
- No arbitrary classify feature-layer expansion, projector training, new classifier architecture, or automatic cached/online rerouting. The approved global CLS readout design adds only its named `last`, `last4`, and `distributed4` source presets and defined aggregation/optional patch-pooling combinations.
- No augmentation recipe, biological invariance, or default preprocessing changes.
- No new ONNX, CAM, segmentation, or SSL/metric-training capabilities for the new adapted-encoder product in this topic.
- No claim that parameter freezing saves forward cost, that experiments establish generalization, or that shared names imply identical trajectories.

### Approaches considered

1. **Contracts only:** document differences without closing capability gaps. Lower runtime risk, but does not deliver classify backbone adaptation or missing schedule controls.
2. **Capabilities plus contracts, separate loops (selected):** reuse demonstrated math and equivalent recovery primitives; keep task-specific data flow, objectives, selection, and reporting. This meets the requested functionality without a framework migration.
3. **One training framework and uniform freeze semantics:** rejected. It obscures SSL teacher schedules, metric objectives, fixed-feature training, pixel supervision, and existing recovery contracts.

For classify deployment, an independent adapted encoder plus matched head was selected over embedding backbone deltas inside the head. The latter saves storage but spreads composition logic across feature consumers. For finetune, strict last-N-only and last-N-plus-final-norm were explored and rejected as required migrations; current semantics remain.

## 3. Decision matrix

| Workflow | New-run LR default | Backbone training | Early stopping |
|---|---|---|---|
| pretrain | warmup-cosine, existing default | Existing SSL student/teacher recipe unchanged | Not added |
| finetune | constant, existing trajectory | Last N blocks; non-block backbone parameters retain existing trainability; metric head trainable | Not added |
| classify train | constant | N=0 fully frozen encoder; N>0 only last N blocks trainable; classifier trainable | Existing validation monitor and task-specific rules retained |
| segment semantic train | constant | Existing strict last-N scope and decoder constraints unchanged | Existing selection/stopping retained |

Finetune's N=0 does not mean head-only. Segment's architecture/read-layer/online constraints do not automatically apply to classify: classify already reads final-normalized final CLS and has its own affine classifier.

## 4. Learning-rate controls

### 4.1 Interface and applicability

- All four commands accept `--lr-schedule constant|warmup-cosine`.
- Pretrain keeps its warmup-cosine default and default warmup length of 3 epochs. The new constant choice changes LR only, not teacher momentum or teacher-temperature schedules.
- Finetune and classify add the controls, defaulting to constant and zero warmup; when warmup-cosine is selected with warmup omitted, the shared conditional default resolves 3, while constant resolves 0.
- All four training leaves accept finite nonnegative fractional `--warmup-epochs`. **Amendment (2026-12-13, operator-approved):** pretrain's historical integer input is widened to the same finite nonnegative fractional count; the algorithm never required integers (the kernel already works per update). Defaults are unchanged (pretrain `3` with warmup-cosine, finetune/classify `0` with constant), and the conditional new-run default resolves 3 for omitted warmup-cosine with constant resolving 0; the conversion stays `floor(warmup_epochs x updates per epoch)` capped by the planned horizon, a resume replays the saved warmup update count or saved policy without substituting a new-run default, and momentum/teacher-temperature schedules are unaffected. A fraction small enough to floor to zero updates is a legal, documented result.
- Constant mode rejects explicitly supplied nonzero warmup controls; explicit zero is accepted. Inherited/default values are resolved separately from explicit CLI input: selecting pretrain constant with omitted warmup must not fail because its historical default is 3.
- Warmup-cosine with zero warmup is cosine decay without a warmup phase.
- No min-LR or warmup-start-LR knobs are added.
- Existing LR option names, aliases, and meanings remain. Finetune retains backbone/head controls. Classify `--learning-rate` remains the head LR.

### 4.2 New finetune/classify trajectories

Reuse the existing discrete cosine kernel and equivalent scalar LR-ledger arithmetic while preserving task-owned snapshot envelopes. Sharing arithmetic must not introduce a lower-level dependency on a downstream task or migrate unrelated persisted state.

For base group LR B, planned epochs E, and loader updates per epoch S:

- Planned horizon T = E x S; warmup updates W = min(floor(warmup_epochs x S), T), matching the existing discrete kernel.
- Constant uses B for every update.
- Warmup uses the existing float32 linear sequence from 0.1B to B, followed by the existing discrete cosine toward 0.01B.
- The discrete kernel is the contract, including W=0, W=1, all-warmup plans, short horizons, and repeated boundary values. In particular, the final applied cosine sample need not equal 0.01B. Test these cases; do not silently replace the kernel with an endpoint-inclusive variant.
- Apply the same multiplier to every optimizer group, preserving its resolved backbone/head LR ratio. Loss-prototype groups follow their existing base LR and weight-decay policy.
- Index the schedule immediately before an optimizer update. Finetune batches skipped by SupCon do not consume LR updates; record actual completed updates separately from the nominal loader horizon. Unused planned samples are not retrospectively compressed.
- Preserve existing step counters used for other contracts. Add an explicit LR update index if an inherited iteration counter includes SSL history; do not reinterpret that history as finetune LR progress. A fresh run starts its LR update index at zero even when initialized from a checkpoint carrying a nonzero iteration.

### 4.3 Recovery and independent schedules

Persist schedule kind, kernel version, base group LRs, integer warmup/horizon, update index, applied LR, and segments needed for replay. Validate settings and group identity before optimizer loading or output mutation.

- Same-plan resume reconstructs the same next LR without warmup restart. Reject loader-length drift when it changes the recorded update plan.
- An extended target appends a segment beyond the recorded horizon without altering previous segments. Cosine extension starts from the last scheduled sample at that boundary and approaches the saved target, without a new warmup; constant appends the same constant. An interrupted run first consumes its original remaining segment. Skipped batches do not count as consumed updates.
- Legacy finetune/classify checkpoints without schedule fields retain historical constant LR, group layout, and existing resume controls. Explicit attempts to switch a resumed run to another schedule fail; use a new run.
- Existing pretrain schedule arrays and extension behavior are unchanged in warmup-cosine mode; its new constant path gets explicit saved identity. Existing segment trajectories and recovery remain unchanged.
- LR and CB-DRW have separate state. Classify's recorded original DRW horizon is not recomputed when the LR plan is extended. Preserve finetune's existing restrictions and loss schedules rather than introducing a new extension capability there.
- Changed patience after a classify patience-stop follows the current explicit restart rule; adding LR metadata must not erase or reinterpret this behavior.

## 5. Backbone parameter scope and execution modes

### 5.1 Finetune: retain current semantics

Keep `--trainable-blocks` default 4, legacy `--freeze-ratio`, conflict validation, exact count validation, and resume behavior. Counts control transformer blocks only. Non-block parameters (for example patch embedding, learned prefix/position parameters, final norm) retain existing trainability; the metric embedding head and loss-owned trainable prototypes remain trainable as appropriate to the loss.

Do not add freeze-policy migrations or assign strict downstream semantics to existing integer-count checkpoints. Update help/documentation to distinguish block selection from complete-backbone freezing. Preserve finetune's current model train/eval execution behavior.

### 5.2 Classify: align with segment

Add `--trainable-blocks N`, default 0, and `--backbone-learning-rate`, default 0.1 times head LR when N>0. Reject non-integer/negative/excessive counts; explicit backbone LR is rejected when N=0. Existing head LR remains unchanged.

For N>0 require an encoder checkpoint whose final CLS is readable at the training input size, plus images. This includes existing supported SSL/metric checkpoints and the proposed final-CLS encoder product; it does not require the new product as input. Reject fixed embedding CSV input before creating output. Freeze the entire encoder, then enable only the last N transformer blocks. Patch embedding, prefix/position parameters, final norm, and any projector remain frozen. N=0 freezes all encoder parameters. The approved global CLS v2 readout is a separate trainable consumer component where selected; its parameters and optimizer group do not alter the backbone block-count/freeze rule.

The entire encoder stays in eval mode, including selected blocks. Eval controls dropout/stochastic-depth/buffer behavior, not gradient availability. The classifier trains normally. No cache of evolving encoder features may be reused for training or validation. N=0 preserves the existing precomputed/epoch-augmented frozen-feature behavior.

The legacy/default classify path uses the current raw, final-normalized CLS representation: no projector output, no automatic L2 normalization, no intermediate layers. The approved global CLS v2 path uses its contract-defined per-source backbone final norm and aggregation/patch rules, with extra L2 disabled for CLS-plus-patch. Validation uses deterministic preprocessing and the current epoch's encoder. A fixed final norm can transmit gradients to trainable blocks.

### 5.3 Numeric and device boundary

- N=0 keeps the existing CPU float64 affine-head training path and its feature contract.
- N>0 trains encoder blocks and affine classifier together on the resolved encoder device in float32. No CPU float64 head with cross-device backward is introduced.
- Record effective training dtype/device and parameter groups. CPU/CUDA/MPS use the same intended trainable scope; unsupported operations fail clearly, without silently changing the scientific path.
- Persisted affine weights remain compatible with the established float64 head inference calculation. Converting trained float32 weights to the existing storage/inference form does not claim equivalence to float64 training.
- Preserve cross-entropy, class order/support checks, CB-DRW arithmetic, monitor choices, and strict-improvement/earlier-tie selection. Shared class-weight arithmetic may compute on CPU and transfer resolved values; keep gradients on device.

### 5.4 Selection and stopping

Every epoch's head and backbone form one candidate. Save current state for recovery and best state for deployment; never combine a best head with final-epoch encoder weights. Preserve current task-specific patience cadence, CB-DRW counting eligibility, tie rules, and restart behavior. For N>0 export the best pair even when stopping at the maximum epoch. For N=0 over an adapted source, select the best head while preserving its binding to the unchanged input encoder, whose own adaptation epoch need not equal the new head's selected epoch (§6.3).

## 6. Proposed persisted-format delta — requires explicit written-design approval

### 6.1 Current baseline and compatibility scope

The legacy classify path writes `head.pth` with integer `format_version=1`, containing an affine head, feature identity, validation history, settings, fit roles, and optional CB-DRW record. Its training snapshots use `training_snapshot_version=1` and a single CPU head optimizer group. The approved global CLS v2 path uses separately versioned head/readout bindings and a training snapshot that carries fitted readout state; it must not be encoded as a v1 head or legacy snapshot. Existing classify backbone adaptation snapshots continue using the versioned contracts below and cannot represent new readout fields by pretending to be the old shape.

The existing Torch checkpoint family uses legacy weight/shape inference and, for versioned head artifacts, integer versions. A string `format` discriminator on a Torch encoder product is a **new convention proposed here**, not an existing convention borrowed unchanged from ONNX metadata. New readers continue accepting valid old artifacts; old readers are not claimed to understand new formats or versions. Optional fields are not presumed harmless.

The new product describes a final-CLS representation, not its producer. Classification is its first writer and this topic owns its initial contract. The product name does not authorize finetune/segment/other consumers: capability expansion needs a separate design. Existing SSL, metric-finetune, spatial-product, and ONNX formats remain unchanged except for the explicitly proposed LR metadata additions in §6.5.

### 6.2 New deployment encoder

For N>0, publish `encoder.pth` and `head.pth` selected from the same training epoch. N=0 does not write a new encoder: with an adapted-encoder input it retains a binding to that input (§6.3), otherwise it retains the original head-only contract.

The following envelope is the concrete proposal. Its discriminator is `otuformer.encoder.final-cls.v1`, describing the representation rather than its first producer. This is a Torch payload value, not an ONNX metadata key.

| Field | Meaning |
|---|---|
| `format` | Exact string `otuformer.encoder.final-cls.v1` |
| `backbone_state_dict` | Complete selected backbone parameters/buffers as CPU tensors, **with canonical `backbone.` prefixes**; no projector or loss weights |
| `config` | Required constructor-compatible keys listed below; no `args` or legacy missing-field fallbacks |
| `feature_contract` | For legacy head v1: raw final-normalized final CLS, no projector, no extra L2; feature width and deterministic preprocessing/normalization identity. The approved global CLS readout uses the independent CLS contract-v2 domain and its separately bound fitted-readout artifact. |
| `adaptation` | Producer task `classify`, selected epoch, block names/count, source branch, training dtype, encoder mode `eval`, run identity |
| `source` | Initialization file SHA-256 and validated ancestor lineage; optional `position_history` holds the validated creation-time resampling record (provenance only, never active runtime identity); path informational only |

Construction identity has one namespace, `config`; a competing `architecture` block is not introduced.

| Required field | Contract validated before weight loading |
|---|---|
| `config.model_name` | Nonempty supported architecture; no caller-default fallback; all backbone keys/shapes must agree |
| `config.image_size` | Positive integer equal to feature input size and the stored positional lattice; no implicit 224 fallback |
| `config.register_tokens` | Explicit actual count, including zero; register tensor presence/shape and construction must agree |
| `config.added_register_tokens` | Explicit count consistent with native versus added layout and actual count; absence is not legacy zero |
| `config.position_identity` | Required native-no-op file-state identity for a learned absolute positional lattice; null only without such a tensor |

**Position identity describes the materialized state in this file, not creation history.** After A-to-B resampling, record `policy="native-no-op"`, `native_input_hw=target_input_hw=[B,B]`, equal native/target grids, and verified `prefix_tokens`/`prefix_layout`. Optional `source.position_history` retains validated A-to-B provenance only. A present learned absolute tensor requires a verifiable file-state identity, divisibility, row/prefix layout and channel widths; null does not waive those checks. Do not fabricate an absolute lattice for a backbone without one.

Loading must declare the verified materialized grid and expose only this file-state identity to consumers, without changing tensors or triggering a second interpolation. Existing native-no-op serialization may omit that identity; creation history must never be advertised as an active runtime resampling operation.

For legacy head-v1/adapted-encoder products, `feature_contract` records deterministic preprocessing/RGB normalization, final-CLS readout, width and input size. Require `feature_contract.width` to be a positive non-boolean integer equal to the constructed backbone hidden width, stored token channels and actual final-token norm dimensions. The readout label `backbone.final_norm.cls_token_0` is not a module path. Feature metadata cannot override construction identity: no surrogate `config.augmentation_config`, `args`, `out_dim` or `embedding_head` defaults, conflicting aliases, automatic resizing, or silent repair. Validate every expected backbone key/shape and constructor/feature equality before loading any weights. Global CLS contract v2 is a distinct version domain with the exact fields and reader dispatch owned by the approved global CLS design; it does not change these legacy final-CLS checks.

All keys retain canonical model-relative `backbone.` spelling, including `backbone.reg_token`; reject relative, wrapped, double-prefixed, extra or incomplete tensor maps. New-format dispatch precedes legacy inference, including its missing-projector fallback. Unknown/malformed products fail rather than becoming generic checkpoints. No projector may be serialized, exposed or represented as trained; lineage does not confer an active SSL identity.

### 6.3 Matched head and feature identity

Head version follows the **effective feature-source kind**, not the current run's N:

| Training case | Deployment encoder | Deployment head |
|---|---|---|
| N>0 from any supported checkpoint | New selected `encoder.pth` | Head v2 bound to that file |
| N=0 from a final-CLS encoder product, online | No new encoder copy; retain original input | Head v2 bound to that input file |
| N=0 from existing legacy/SSL/metric checkpoint or declared feature CSV | No new encoder | Existing head v1 source contract |

Head v2 retains affine/selection/CB-DRW content and requires `encoder_binding` with exact keys `sha256`, `format`, `selected_epoch`, `run_id`, identifying the consumed encoder bytes and its adaptation epoch/run. Every adapted-source leaf records `source_kind="final-cls-encoder"` and `branch="final-cls"`. The former is the type discriminator; the latter is a fixed label, not the initialization branch.

Serialize `source_kind` **only when non-None**. Legacy/SSL/metric/declared-CSV records keep their previous key set, preserving old snapshot and calibration compatibility. Compare source kinds symmetrically, including None versus non-None; adapted identities require the explicit value and never participate in legacy branch aliases. Preserve unrelated historical field/branch compatibility without ignoring meaningful identity keys.

A bound head requires verification against the final-CLS product bytes actually consumed, before general feature compatibility checks. Reject v2 with legacy/CSV/absent source, v2 without binding, and v1 with online adapted features; matching width is insufficient. This is a bidirectional rule for every consumer, including calibration and cache/recovery boundaries.

The classifier's `validation.selected_epoch` remains distinct from the bound encoder's adaptation epoch. They must be equal for a newly adapted N>0 deployment pair, but may legitimately differ when N=0 trains a new head over an unchanged adapted input. Label order, width, preprocessing, and byte identity still match. Relocation with identical bytes is allowed; reserialization with different bytes is a new identity. A head v1 cannot masquerade as an online final-CLS-encoder head even when the numeric width matches.

New LR settings belong in resolved settings without pretending to introduce an adapted source for N=0 legacy/CSV input. Reader compatibility with those extra settings must be tested. The explicit CSV route remains the existing declared `--feature-id` contract; it is not automatically upgraded to the online encoder identity or interchangeable with head v2.

Publish only a validated deployment pair; a completion record must not claim a matching pair prematurely. Cross-file publication is not atomic: SHA binding must reject mixed/missing products after interruption, and a verified training snapshot is the recovery authority. N=0 adapted-source heads bind the protected external input, never a stale local encoder.

### 6.4 CLI routing, capabilities, and branch handling

Reuse **`--checkpoint`** for this product; do not add `--encoder`. Update help to describe supported checkpoint kinds and their branch applicability rather than promising every checkpoint contains teacher/student. Existing SSL/metric behavior and legacy alias handling remain unchanged.

| Consumer | Supported route for the final-CLS encoder |
|---|---|
| classify train | `--checkpoint encoder.pth --input-images-dir ...`, existing train/val CSVs, N=0 or N>0 |
| classify predict/calibrate | `--checkpoint encoder.pth --input-images-dir ...`, existing role CSVs and head where required; validate head binding |
| classify retrieve/kNN | Direct `--checkpoint encoder.pth --input-images-dir ...` for all query/gallery roles; no mandatory extract step |
| extract | Existing legacy encoder input: final CLS only, no projector, layer aggregation, or alternate token modes. Global CLS v2 extraction is separately selected through its approved fitted-readout route and is not inferred from a v1 encoder product. |

**Online-only adapted-source integration:** in this topic, using the adapted encoder identity or its v2 backbone-adaptation head for classify train/predict/calibrate/retrieve/kNN requires checkpoint plus images. The existing `extract -> CSV -> classify` large-dataset route and CSV-mode `batch_resume` do **not** carry this adapted identity or satisfy that head binding, even when the CSV came from the exact same encoder. Extract remains supported as a raw final-CLS export for independent analysis; this topic does not attach a verified adapted-encoder binding to its feature-table provenance or add a trusted offline adapter. Arbitrary or extracted CSVs may still use the existing separately declared `--feature-id`/head-v1 workflow, but are not interchangeable with the adapted online head or its calibration/batch-resume artifacts. The approved global CLS readout is a separate v2 contract/artifact path and remains online checkpoint-plus-images; it does not enable CSV consumption. Do not describe this as removing the existing standalone CSV workflow. A bound offline route needs a later explicit contract.

`classify evaluate` loads neither encoder nor head, has no checkpoint/image/branch options, and only scores saved predictions/rankings under its existing rules. Predictions from adapted runs can therefore be evaluated unchanged, without a new encoder-binding gate or the online-input restriction above. Verifying prediction provenance against an encoder/head digest is not added here and would require a separate scope decision.

Allowing another classify run from this product is a proposed narrow capability, not SSL/metric initialization. Resolve that run's N afresh. N=0 trains a new head on the frozen input encoder and writes v2 as above; N>0 produces another fully materialized encoder and v2 head. `encoder.pth` is never an optimizer-resume input.

Keep existing public branch choices. An omitted `--feature-branch` resolves to the single `final-cls` source; an explicitly supplied teacher/student request fails with guidance to omit it. Every supported leaf, including extract and non-CLI entry points, preserves that explicit-versus-omitted distinction; an inherited default string is not an explicit request. Do not invent an EMA branch or new flag. Initialization branch remains provenance only.

Projector extraction, pretrain initialization/resume, metric finetune initialization/resume, segment, spatial extraction, CAM, and ONNX export reject the new format explicitly in this topic. A product-oriented name or successful CLS extraction does not promise interchangeability with these workflows. Additional consumers require separate approval.

Extracted **raw final CLS** must match online classify input for identical images/settings, with no extra classifier normalization. Retrieval/evaluation consumers that require L2 normalization perform it themselves on those matching raw vectors. Existing CSV mode still requires `--feature-id`; do not weaken current identity checks or infer provenance from arbitrary CSVs.

### 6.5 Training snapshots and LR state

#### Snapshot envelopes and progress

Every newly initialized classify backbone-adaptation run in this topic writes `training_snapshot_version=2`, including N=0 constant-mode runs, because new runs record explicit LR mode identity. Runs that also select the global CLS readout use the CLS readout snapshot contract in addition to this backbone/LR snapshot version; the integer snapshot version here does not replace or imply the independent CLS feature-contract version. A run resumed from v1 continues writing v1 snapshots, in-place or into a branched output directory, with its historical constant LR, single head optimizer group and existing settings/state shape. A v1 continuation resolves N=0; explicit N>0 or any explicit `--backbone-learning-rate` is rejected before optimizer loading or output mutation. A v2 resume continues writing v2. No automatic snapshot upgrade, v2 ledger backfill into v1, or mixed-version training lineage is introduced; explicit migration would need a separate design. Preserve v1 loading with documented historical defaults. N>0 v2 snapshots include complete current backbone, best backbone/head, current classifier, optimizer groups, numeric mode, Torch device RNG needed for continuation, sampler RNG, selection/stopping state, feature/data identity, and the LR state described below. N=0 does not duplicate encoder weights; an adapted-source snapshot binds and revalidates its protected external encoder input.

Versioned dispatch verifies parameter names/order, source kind, and mode before optimizer loading. Resume cannot switch N, freeze scope, feature source, dtype path, or original input identity. Keep current in-place, output lineage, patience-restart and save-frequency rules. New classify v2 snapshots also bind the task's expanded augmentation identity and the seed/RNG policy needed for epoch-boundary continuation; reject incompatible recipe identity before optimizer loading or output mutation. V1 retains its historical profile/seed checks and serialized shape; absent expanded metadata does not certify recipe equivalence across code versions.

#### Pretrain: one existing authority

Pretrain's existing top-level `schedule` remains its **sole LR authority**; no `config.lr_schedule_state` is added to pretrain.

| Existing top-level `schedule` field | This proposal |
|---|---|
| `original_max_epochs`, `total_steps`, `steps_per_epoch`, `warmup_steps`, `last_lr`, `final_lr` | Retain names, units and established warmup-cosine reconstruction/extension semantics |
| New `version` | Integer 1 for newly written records; missing means historical unversioned record, not permission to ignore malformed data |
| New `lr_schedule` | `constant` or `warmup-cosine`; missing on historical records means warmup-cosine |

Constant mode records effective warmup zero and final LR equal to base LR, retaining its own mode identity. Existing progress/config remains the reconstruction input; do not copy its trajectory into a second ledger. Reject unknown versions, contradictory mode/values, or inconsistent progress. Historical warmup-cosine arrays and legacy missing-schedule recovery restrictions remain unchanged. Teacher schedules stay independent. Old pretrain readers are not certified for newly written constant-mode records even if they ignore extra keys.

#### Finetune/classify: one scalar ledger core, ordered parameter-group axis

Reuse the existing segment scalar ledger vocabulary and arithmetic per optimizer group, not a renamed vector schema. The scalar core retains exactly the fields below; group identity and consumed progress remain outside it:

| New state field | Type and meaning |
|---|---|
| `version` | Integer 1; unknown/malformed present versions fail |
| `completed_updates` | One nonnegative LR cursor shared by groups; count actual applied optimizer updates, exclude inherited SSL iterations and skipped batches |
| `groups` | Ordered records aligned with optimizer groups; each contains stable `name`, ordered `parameter_names`, positive `base_lr`, and `ledger` |

Finetune writes this state at `config.lr_schedule_state`; classify v2 writes it at `fit.lr_schedule_state`. Do not separately store `planned_epochs`, group LR vectors, or `last_applied_group_lrs`. The last applied LR is derived from each group's ledger at `completed_updates - 1` (none before the first update) and checked against optimizer state. Existing task iteration/DRW counters retain their own meanings and must be consistent where equal, not repurposed as the LR cursor.

Exact scalar ledger mapping, unchanged for every group:

| Scalar core field | Meaning / segment correspondence |
|---|---|
| `schedule`, `kernel_version` | Existing mode and kernel strings (`constant-v1` / `stepwise-cosine-v1`) |
| `updates_per_epoch`, `max_epochs` | Existing nominal loader length and planned epoch target |
| `final_lr` | This group's existing constant LR or cosine target |
| `segments` | Existing ordered scalar segment records below |
| `next_update` | **Exclusive scheduled end**, not the consumed-update cursor; exactly the end of the last segment |

Each segment retains `first_update`, `length`, `kernel`, `start_lr`, `target_lr`, `warmup_epochs`, `start_warmup_value`, and `updates_per_epoch` with their existing scalar meanings. Cosine segments also require integer `warmup_updates`; constant segments retain the current absent-`warmup_updates` representation (effective zero). Thus a segment's `updates_per_epoch` is not omitted merely because it also appears in the core. No group values are inserted into these scalar fields.

Segment's serialized envelope and strict scalar field set remain unchanged. Group boundaries/cursor/epoch plan must agree; scalar start/target/warmup values preserve resolved LR ratios. Require finite values, stable group/parameter ordering, contiguous coverage, epoch-aligned extension and `0 <= completed_updates <= next_update`. A completed horizon requires an allowed extension before another update; shared arithmetic does not widen a task's resume permissions.

Missing finetune/classify LR metadata means historical constant behavior and existing resume restrictions. A present malformed state fails; it is never treated as legacy. The plan supplies example payloads and producer/reader paths using **this mapping**, not new field names or another schema decision.

### 6.6 Snapshot size, managed outputs, and lifecycle

Keep existing `--save-every-epochs` and final/patience-stop snapshot behavior. Each N>0 snapshot contains current plus best backbone state, roughly **twice the backbone tensor storage**, plus head, optimizer moments, RNG and history. Each save writes both `head_epoch_XXXX.pth` and `head_latest.pth`; they are separate files and storage may therefore approach four backbone copies per save, before optimizer state. Historical numbered snapshots accumulate under the current policy; latest is replaced. No new pruning flag or silent checkpoint deletion is added. Document choosing a longer save interval when storage matters; reducing the interval improves recovery at a storage/I/O cost.

Encoder, head and temporary outputs participate in the same owned-output and input-protection rules. Reject unsafe paths/symlinks before writes or cleanup. A partial/stale file is not a valid completed product and must not be reused implicitly; staging mechanics belong in the plan.

- **Fresh run:** reject nonempty output unless overwrite is authorized. Existing overwrite clears the whole checked output directory, including a previous encoder, but must not delete a supplied input or its containing directory.
- **In-place resume:** retain verified-latest/run identity and selective rewrite semantics; source mode and N cannot change. Regenerate only outputs owned by that mode and never advertise a leftover encoder. An N=0 external encoder stays protected outside the run output.
- **Interrupted publication:** reject mixed/missing required deployment files and regenerate from a verified training snapshot. No additional deployment journal or broader deletion permission is introduced.

### Approved global CLS readout amendment

The operator approved the [Global CLS Readout and Patch-Pooling Design](2026-12-15-global-cls-readout-design.md) on 2026-12-15. It is a separate, opt-in classify readout path; it does not change the backbone-adaptation controls, the v1/default final-CLS identity, or the LR/snapshot version meanings in this topic.

- Accept only the approved `last`, `last4`, and `distributed4` source presets and aggregation/patch combinations. Default final CLS and explicit `last` + `per-layer` without patch remain the existing CLS contract v1 path; they do not require a readout artifact or `readout_binding`. Any multi-source preset, weighted-sum, or patch-pooled readout uses the approved CLS contract v2. CLS schema versions are independent of `training_snapshot_version`, head `format_version`, and adapted-encoder `format_version`.
- New v2 choices require checkpoint plus images; reject `--embeddings` before output mutation. Keep v1 CSV/head behavior. The v2 readout cannot be inferred from width, an ID string, or a v1 encoder product.
- In classify training, frozen online encoder with augmentation disabled may cache source vectors and recompute aggregation with current fusion weights; frozen encoder with augmentation re-encodes the train view once per epoch and may reuse within that epoch; trainable encoders re-encode every current view with current parameters. Validation uses deterministic current-encoder features; for a frozen encoder its cached source vectors may be recombined with current weights. Cache identity binds encoder, preprocessing, view and ordered source identity.
- Learned source-weight logits are task-head input parameters owned by the classify fit. The plan must define their optimizer group, LR/weight decay, update cadence, schedule/CB-DRW behavior and resume state. They are distinct from backbone parameters and from stored deployment artifact state.
- V2 `head_epoch_NNNN.pth`, `head_latest.pth`, selected `head.pth`, resume state and any selected adapted backbone must bind one run/epoch/update boundary. Best state pairs with its own immutable fitted readout artifact, never latest weights. Inference verifies head/readout/contract/encoder context; `retrieve`/`knn` validate the fitted readout without requiring the classifier head. Artifact fields, semantic digests, relative-path relocation and reader rules are owned by the global CLS design and the artifact-contract authority.
- Do not add arbitrary layers, projector use, generic head/fusion frameworks, CSV multi-source training, or changes to other task readers through this amendment.

### 6.7 Compatibility limits

The [plan](../plans/2026-12-13-training-controls-and-classify-backbone.md#bounded-in-repository-inventory) owns the bounded reader inventory, source mappings and implementation checks. External readers are unknown. New discriminators/versions require upgraded readers; existing artifacts remain supported. New weights remain binary, not CSV. Reports preserve existing headers/precision by default; table column changes need their own before/after proposal. No silent conversion of old heads or snapshots.

## 7. Augmentation applicability

The [shared augmentation-contract amendment](2026-12-11-reusable-architecture-and-training-contracts-design.md#augmentation-contracts) was approved 2026-12-13. This topic does not duplicate those rules or change recipes. For classify adaptation, reuse existing image transforms, deterministic validation and resume identity; fixed features remain ineligible for image augmentation. No new orientation option is introduced. Concrete profile differences remain with the [augmentation design](2026-09-07-otuformer-training-augmentation-design.md) and task owners.

## 8. Experiment evidence and decision rationale

Exploratory evidence is local and git-ignored, not a portable test fixture:

- `runs/finetune/_analysis/freeze_comparison_20261213/RESULTS.md`: 230 images/two classes, three fresh 10-epoch ArcFace runs. Existing-policy metrics reproduced history; strict/final-norm policies retained saturated scores. This does not establish held-out equivalence.
- `runs/finetuneV2/_analysis/freeze_comparison_20261213/RESULTS.md`: 2,156 images/95 classes; only two new 10-epoch runs. Historical epoch 10 was used without rerunning baseline. Historical/strict/final-norm mAP: 0.884749/0.871267/0.871198; balanced probing: 0.710559/0.682723/0.684185. Clustering metrics did not rank all policies consistently.

Both experiments verified frozen parameters/buffers unchanged. No held-out/multi-seed/other-loss comparison was performed; V2 code-version differences are uncontrolled. The small experiment's late logged gradient-norm plateau remains unexplained; absence of the plateau in V2 does not establish its cause. Do not make its investigation a hidden prerequisite for unrelated schedule/classify work, or claim it has been fixed.

Official ArcFace/SupCon examples train the backbone; they do not require our strict freeze convention. The operator chose to retain current finetune semantics as a task-specific compromise, not because the experiments prove universal superiority.

## 9. Ownership and delivery boundary

This topic owns the proposed behavior/format delta. The master design and its normative owners retain architecture, shared policy, documentation and testing authority. The [implementation plan](../plans/2026-12-13-training-controls-and-classify-backbone.md) owns file mappings, producer/reader inventory, staging mechanics, task order, detailed tests and documentation synchronization; historical completed plans are not implementation evidence for this change.

Delivery includes affected help, bilingual command references, workflow Skill and task-design links, accurately describing online v2 versus independent CSV/head-v1 boundaries. Do not advertise unimplemented capabilities or duplicate general augmentation policy. No new dependencies or generic training/config framework is proposed.

## 10. Acceptance outcomes

Acceptance requires evidence that:

- Schedules reproduce the specified discrete values, group ratios and recovery trajectories without changing teacher, DRW, finetune freeze or existing early-stopping behavior.
- Classify N=0 remains backward compatible; N>0 updates only selected blocks and head in the specified eval/dtype mode, validates with the current encoder and deploys a matched selected pair.
- Old snapshots, heads, calibration and independent CSV workflows remain usable; new identity/binding rules reject incompatible sources in both directions without weakening old checks.
- Products round-trip with validated constructor/feature identity, unchanged materialized positions, no projector fallback and only the approved consumer capabilities. Evaluate retains saved-output-only scoring.
- Recovery preserves current/best state, optimizer/RNG identity and output safety after interruption, without deleting inputs or advertising stale encoders.
- Existing augmentation recipes and affected documentation/help remain consistent with their owners.

The plan defines the concrete fixtures and narrow regression gates. Report device limits and skipped checks; scoped evidence is not full-suite, external-reader or cross-device certification. Review findings must be addressed or explicitly deferred, followed by operator acceptance. Execution and format approval remain separate from this review draft. After execution authorization, each completed verified plan task receives one local commit; subsequent changes require operator approval before commit. No current document commit, push or release is authorized.
