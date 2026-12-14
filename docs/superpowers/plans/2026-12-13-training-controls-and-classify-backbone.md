# Training Controls and Classification Backbone Adaptation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for native execution, or superpowers:subagent-driven-development only after the operator selects delegation. Implement task-by-task; steps use checkboxes. Read the spec and this plan together.

**Goal:** Complete task-specific LR controls and recoverable online classify backbone adaptation while retaining historical training, identity, and artifact contracts.

**Architecture:** Keep four task-owned loops and their scientific recipes. Extract only the equivalent scalar LR ledger into `training/`; keep pure checkpoint validation in `utils/`, model-aware product construction in `vision/`, and classify selection/recovery in `downstream/classify/`. CLI parses explicit options and orchestrates; no lower layer imports CLI or a downstream owner.

**Tech Stack:** Existing Python >=3.11, PyTorch, NumPy, timm, Typer, pytest; no new dependencies or version-floor changes.

**Spec:** [Training controls and classify adaptation](../specs/2026-12-13-training-controls-and-classify-backbone-design.md).

**Status:** Executed locally in task order; per-task gates and evidence are recorded in Task 8. The operator approved the §6 format delta, the per-task commit policy and native execution. Push, tag, version change and release remain unauthorized, and operator acceptance of the final candidate is still open.

## Global Constraints

- Follow the [master design §2.2/§2.3/§3](../specs/2026-03-29-otuformer-design.md), [training contracts](../specs/2026-12-11-reusable-architecture-and-training-contracts-design.md), [artifact contracts](../specs/2026-12-10-artifact-and-table-contracts-design.md), [testing policy](../specs/2026-11-07-development-testing-policy.md), [documentation conventions](../specs/2026-09-29-otuformer-documentation-conventions-design.md), [run logging](../specs/2026-12-10-cli-output-and-run-logging-design.md), and [workflow Skill owner](../specs/2026-09-30-otuformer-workflow-skill-design.md). Link to these owners rather than duplicating their general rules.
- Preserve defaults: pretrain warmup-cosine/warmup 3 epochs; finetune/classify/segment constant. Finetune/classify warmup defaults to 0. All four training leaves accept finite nonnegative fractional `--warmup-epochs` (pretrain amendment approved 2026-12-13); the conversion floors to whole updates and caps at the planned horizon.
- Preserve finetune block-only freeze semantics, default N=4, legacy ratios, loss/prototype groups and resume restrictions. N=0 is not head-only. No new pretrain/finetune early stopping.
- Classify N=0 retains CPU float64 frozen-feature training. N>0 enables only the last N encoder blocks, keeps every encoder module eval, and trains float32 on the encoder device; head LR remains `--learning-rate`, backbone default is 0.1 times head LR.
- Reuse the exact discrete cosine kernel, not an endpoint-inclusive substitute; warmup starts at 0.1B and cosine targets 0.01B. Do not change teacher or CB-DRW trajectories, augmentation pixels, or biological invariances.
- No projector/layer expansion, trusted adapted CSV route, schema conversion of old products, generic Trainer, public Python API promise, new output-table columns, or evaluate provenance gate.
- Local development documents are English. Affected supported user references/help/Skill remain synchronized and bilingual where the existing convention requires it. The shared owner's Augmentation contracts amendment was approved 2026-12-13.
- Only the named files/node IDs below are routine gates. Broader persisted-format regressions or full-suite runs require separate operator permission; report skips and device limits.
- **Task commits (operator instruction):** after separate execution authorization, finish and verify each task, then create one task-sized local Conventional Commit, staging explicit paths only. Do not bundle tasks. Subsequent modifications to a completed task require operator approval before committing; do not amend silently. A failed/partial task is not complete and is not committed as complete. This task-scoped authorization does not permit push/release or a commit of this planning turn.

## Review Focus

1. Old identity records must remain byte-shape compatible when no new source exists: Task 5 tests omit null `source_kind`; Task 6 resumes a historical v1 snapshot and Task 5 reuses a historical calibration artifact.
2. A physically resampled position tensor must not be resampled again on reload: Task 4 checks B-to-B identity/lattice and unchanged tensor bytes, including register/prefix layout.
3. Skipped metric batches and interrupted/extended plans must not replay warmup or shift DRW: Tasks 1–3/6 test independent counters, same next LR, and old-horizon preservation.
4. Wrong-head/wrong-source and implicit branch defaults must fail closed without rejecting legitimate legacy aliases: Task 5 checks both mismatch directions and every adapted leaf's fixed source identity.
5. A crash or hostile output symlink must not publish a silently mixed best pair or delete an input encoder: Task 6 checks fixed deployment staging, random snapshot staging, protected inputs and recovery from latest.

## File and dependency map

| Owner | Files and responsibility |
|---|---|
| Shared training arithmetic | New `src/otuformer/training/lr_ledger.py`: complete scalar dependency closure (constants, field set, integer helper, kernel adapter, validator, builder/index/extension) plus a small ordered-group envelope. `step_schedule.py` remains the numerical kernel; segment snapshots retain only their task envelope and compatibility re-exports for this moved block. |
| Task schedule integration | `cli/pretrain.py`, `training/pretrain_recipe.py`, `training/pretrain_loop.py`; `cli/finetune.py`, `training/finetune_support.py`, `training/finetune_loop.py`. Existing recipe/resume owners remain in place. |
| Final-CLS product | `constants.py`, `utils/checkpoint.py`, `utils/size.py`, `utils/position.py`, `vision/checkpoint.py`: pure discriminator/shape validation versus model construction; no `utils -> vision` edge. |
| Classify features/readers | `downstream/classify/features.py`, `context.py`, `head.py`, `operations.py`, `commands.py`, `recovery.py`, `rejection.py`; `cli/downstream_support.py` carries explicitness. |
| Classify online fit/recovery | Existing `head.py` owns the single classify loop; `features.py` supplies online image batches; `snapshots.py` owns v1/v2 recovery; `commands.py` owns selected product publication. Do not add a universal Trainer or duplicate the whole fit loop. |
| Extract and unsupported readers | `cli/extract.py`, `embedding/extractor.py`, training source preflight, `downstream/segment/features.py`, `spatial/extractor.py::_load_checkpoint_encoder`, `vision/cam.py`, `vision/export.py`: allow only the approved final-CLS route and fail early elsewhere. |
| Output safety | `classify/snapshots.py`, `classify/commands.py`, `classify/artifacts.py`, `cli/downstream_support.py`, existing `utils/io.py`: preserve whole-directory overwrite versus selective in-place resume. No shared support importing classify. |
| Documentation | Task 7 lists exact owners/reference files. No historical completed plan is rewritten as implementation evidence. |

Dependencies: Task 1 -> Tasks 2/3; Task 4 -> Task 5; Tasks 1/5 -> Task 6; Tasks 2/3/6 -> Task 7 -> Task 8. Execute sequentially in this review order, not with concurrent writers. Changes in later dependent tasks are planned first implementation of their listed integration boundaries, not permission to silently repair/commit a completed task's rejected behavior.

## Persisted-format examples and reader inventory

These are review fixtures for the proposed format, not artifacts already supported. Tensor values and digests below are illustrative; executable fixtures must generate real tensors/digests. Binary tensor maps retain insertion order when saved; dictionaries are not positional table schemas. Existing report paths, headers, row order, missing-value rules, units and precision do not change.

### Before/after schedule state

Pretrain retains its top-level owner (example: B=0.001, E=2, S=4, W=4):

```python
# Before: existing checkpoint["schedule"]
{"original_max_epochs": 2, "total_steps": 8, "steps_per_epoch": 4,
 "warmup_steps": 4, "last_lr": 0.001, "final_lr": 0.00001}
# After: same dict plus these two fields; no config.lr_schedule_state
{"version": 1, "lr_schedule": "warmup-cosine",
 "original_max_epochs": 2, "total_steps": 8, "steps_per_epoch": 4,
 "warmup_steps": 4, "last_lr": 0.001, "final_lr": 0.00001}
```

New constant pretrain uses `lr_schedule="constant"`, `warmup_steps=0`, `final_lr=0.001`; its teacher schedules still follow the existing teacher recipe. Historical missing version/mode resolves to historical warmup-cosine, subject to existing missing-schedule resume restrictions.

Finetune formerly had no LR ledger; new finetune adds `config.lr_schedule_state`. New classify v2 puts the same envelope at `fit.lr_schedule_state`:

```python
{"version": 1, "completed_updates": 0, "groups": [
 {"name": "head", "parameter_names": ["head.weight", "head.bias"],
  "base_lr": 0.001,
  "ledger": {"schedule": "warmup-cosine",
   "kernel_version": "stepwise-cosine-v1", "updates_per_epoch": 4,
   "max_epochs": 2, "final_lr": 0.00001, "next_update": 8,
   "segments": [{"first_update": 0, "length": 8,
    "kernel": "stepwise-cosine-v1", "start_lr": 0.001,
    "target_lr": 0.00001, "warmup_epochs": 0.5, "warmup_updates": 2,
    "start_warmup_value": 0.0001, "updates_per_epoch": 4}]}}
]}
```

For constant, use `constant-v1`, `target_lr=start_lr=final_lr=base_lr`, `start_warmup_value=base_lr`, `warmup_epochs=0.0`, and omit segment `warmup_updates`. `next_update` is the exclusive planned end, not `completed_updates`. Group LR after update u is derived from `lr_at(ledger, u)`; no duplicate applied-LR field. Names are `head` for the classify affine group, `backbone` for its selected blocks; finetune keeps existing optimizer groups/order and adds stable labels `group_0`, `group_1`, etc., with canonical names prefixed `encoder.` or `loss.`. Do not change group membership/decay to make naming convenient.

### New encoder and head

Previously N=0 wrote `head.pth` v1 and no standalone encoder. New N>0 writes a complete `encoder.pth` and head v2, both from the selected epoch:

```python
# New encoder.pth (tensor mappings abbreviated, not optional)
{"format": "otuformer.encoder.final-cls.v1",
 "backbone_state_dict": {"backbone.cls_token": cls_tensor,
                         "backbone.pos_embed": positions,
                         # all backbone parameters and buffers, canonical keys
                         "backbone.norm.weight": norm_weight},
 "config": {"model_name": "vit_tiny_patch16_224", "image_size": 224,
            "register_tokens": 0, "added_register_tokens": 0,
            "position_identity": {
             "policy": "native-no-op", "native_input_hw": [224, 224],
             "target_input_hw": [224, 224], "native_grid_hw": [14, 14],
             "target_grid_hw": [14, 14], "prefix_tokens": 1,
             "prefix_layout": "embedded"}},
 "feature_contract": {"width": 192, "image_size": 224,
   "layer": "backbone.final_norm.cls_token_0", "eval_transform": "center-crop",
   "normalization": rgb_normalization_record,
   "norm": "backbone", "l2_normalize": False, "use_projector_output": False},
 "adaptation": {"task": "classify", "selected_epoch": 3, "run_id": run_id,
   "trainable_blocks": 1, "block_names": ["backbone.blocks.11"],
   "source_branch": "teacher", "dtype": "float32", "encoder_mode": "eval"},
 "source": {"sha256": source_digest, "lineage": validated_ancestor_record}}
# Add source.position_history only for validated creation-time position history.
# New head.pth: existing affine/settings/selection/roles content plus:
{"format_version": 2,
 "feature_identity": {**existing_feature_fields,
   "source_kind": "final-cls-encoder", "branch": "final-cls"},
 "encoder_binding": {"sha256": published_encoder_digest,
   "format": "otuformer.encoder.final-cls.v1", "selected_epoch": 3,
   "run_id": run_id}}
```

Use actual validated normalization/configuration rather than assuming all backbones share the example. `feature_contract.width` equals backbone `num_features`, stored token channels and real `backbone.norm.*` dimensions. The synthetic layer label is not a tensor path. Unknown required values/versions fail, not defaults. For a materialized A-to-B lattice, this config describes B-to-B; A-to-B history is provenance only.

N=0 on an adapted input writes a head v2 bound to the unchanged external encoder; its new head epoch may differ from the encoder epoch and no local encoder copy is emitted. N=0 legacy/CSV retains head v1. `source_kind` is omitted when None everywhere, so existing snapshot/calibration dictionaries keep their original key set. SHA binds published file bytes, not a path or reserialized equivalent.

### Classify snapshot before/after

Keep `head_epoch_XXXX.pth` / `head_latest.pth`. Before: top-level `training_snapshot_version=1`, `run_id`, `binding`, `settings`, `fit`, `lineage`; fit contains existing affine/optimizer/RNG/history/selection/stopping state. After: v2 retains those keys and fields and adds:

- `fit.lr_schedule_state`: the ordered-group envelope above.
- `fit.numeric_mode`: `"frozen-cpu-float64"` or `"online-float32"`.
- `fit.augmentation_state`: classify-owned expanded recipe and seed-policy record defined below, required for every v2 mode (including augmentation `none`). Do not add this field to a continued v1 snapshot.
- For N>0 only, `fit.backbone` and `fit.best_backbone`: complete canonical CPU backbone tensor maps; `fit.device_rng`: Torch CPU state plus the active CUDA or MPS device state where applicable. No unneeded CUDA state capture on CPU/MPS.
- An adapted N=0 source binding is carried in `binding.encoder_binding`; N>0 recovery binds the original initialization source/data and restores its current/best tensors. It does not bind to a not-yet-published deployment encoder.
- Existing `completed_steps`, `total_steps`, NumPy `rng`, `linear`, `optimizer`, best head and selection fields retain meanings; `total_steps` remains original DRW horizon. Validate LR cursor separately. New resolved settings include schedule/warmup/N/backbone LR, while legacy missing keys get only documented historical defaults.

Version selection is by training lineage: every fresh classify run writes v2, including frozen constant-mode runs; every continuation of a v1 snapshot writes v1, whether in-place or branched to a new output directory; v2 continuations write v2. Preserve v1's historical constant LR/single group/settings/fit shape without adding an LR ledger or new null identity keys. A v1 continuation always resolves N=0; reject explicit `--trainable-blocks > 0` and any explicit `--backbone-learning-rate` before optimizer/output mutation. Do not map `completed_steps` to a persisted v2 cursor, backfill metadata or upgrade a v1 continuation in this topic. Read both versions by dispatch, but never combine them as one verified latest/run lineage. New v2 records require their mode-specific fields. Old readers are not certified for v2 or new constant pretrain metadata; do not rewrite old files automatically. N>0 current+best plus epoch/latest storage and unchanged retention are documented in the spec.

### Classify augmentation recovery mapping

V2 `fit.augmentation_state` contains exactly `version=1`, `profile`, `config`, `eval_transform`, `image_size`, `seed`, `rng_policy`, and `num_workers`. `config` is the normalized JSON-compatible expansion from classify `augmentation_config(profile, image_size)`; compare its full nested values, not only the profile name. Profile `none` records its explicit non-stochastic config. Seed and effective preprocessing must agree with resolved settings/feature identity. Unknown versions, missing v2 state, or nonfinite/malformed configuration fail.

Use `rng_policy="classify-sample-epoch-sha256-torch-v1"` for the existing per-sample Torch scope: seed from the first eight SHA-256 bytes of UTF-8 JSON `[seed, epoch, selection_id]`, preserving current JSON encoding and byte order, then enter `torch.random.fork_rng(devices=[])`. The next epoch derives from saved `fit.epoch + 1`; ordered IDs/data identity are already bound, and `fit.rng` restores NumPy sampling order. Online model Torch state remains `fit.device_rng`; do not confuse it with per-sample augmentation state.

Loaders are recreated at epoch boundaries with nonpersistent workers; every image's transform randomness is keyed by sample/epoch rather than an advancing worker stream. Therefore no worker RNG snapshot or in-flight prefetch cursor is required for the supported epoch-boundary continuation. Record saved and effective `num_workers`; an explicitly different worker count can retain existing acceptance only if pixel/order parity is demonstrated by the focused test below. An omitted worker option restores the saved value. Do not introduce mid-epoch continuation, a new mutable worker generator, or new transform RNG sources. Such a change would require its own persisted state and contract review.

`prepare_resume` reconstructs the current expanded recipe from inherited settings, compares it and `rng_policy` with saved v2 state, and validates explicit profile/seed/transform conflicts before `optimizer.load_state_dict`, run/log creation or output cleanup. Drift in expanded config fails even when profile and data digest are unchanged. Saved config is evidence to validate, not permission to silently execute a different current recipe. Old v1 continues using existing profile/seed conflict checks; it cannot retrospectively prove expanded recipe identity and must not be rewritten to pretend otherwise.

## Source mappings and implementation safeguards

This section receives implementation detail formerly mixed into design §6. The design remains authoritative for behavior and persisted fields; this plan owns these source mappings, not an alternate schema.

| Contract | Implementation mapping |
|---|---|
| Product discriminator | `constants.py::FINAL_CLS_ENCODER_FORMAT = "otuformer.encoder.final-cls.v1"`; import that one constant at every producer/reader, never treat it as an ONNX metadata key. |
| Constructor metadata | Reuse model construction plus `utils/size.py::resolve_training_image_size`, `utils/checkpoint.py::recorded_register_count` and `vision/checkpoint.py::resolve_register_layout` after strict new-format required-field validation. The new loader explicitly compares `config.added_register_tokens` with the resolved added count; no old reader is assumed to read this new field. Conflicting legacy aliases fail, rather than overriding the one `config` namespace. |
| Canonical state / real norm | Feed the unchanged canonical map to `reject_noncanonical_register_keys` and `_reject_backbone_mismatch` or extracted equivalents, with no relative-key adapter at consumers. Final norm for current ViT models is `backbone.norm.*`, aliased by `_pretrain_final_norm`; never look up `backbone.final_norm.weight` from `CLS_LAYER`. |
| Materialized position grid | Validate through `utils/position.py::validate_position_identity`; explicitly invoke `_declare_target_lattice(backbone, target_hw, target_grid)` or its narrow extracted equivalent even for native-no-op. `adapt_absolute_position` currently returns before that declaration for a native request. After loading unchanged tensors, install `setattr(encoder, POSITION_ATTR, identity)`. Never install `source.position_history` or call A-to-B interpolation again. |
| Early dispatch | The legacy `resolve_checkpoint_embedding_head` infers ProjectionHead when projector tensors are absent; a new-format file never reaches that fallback. Supported readers route to dedicated validation/loading before teacher/student-only guards. A malformed/unknown new format fails rather than re-entering legacy inference. |
| Source comparisons | Add `source_kind` to `FeatureIdentity` and `head.py::IDENTITY_FIELDS`; serialize only non-None values. `_compatible_binding` compares whole dictionaries, and `rejection.py::_require_same` requires every requested key to exist, so unconditional null keys would invalidate old snapshots/calibration. Make source-kind comparison symmetric before permissive old field loops; disable `compatible_legacy_branch` when either side is adapted. Keep other historical comparison semantics. |
| Explicit branch options | Use downstream `ctx.get_parameter_source` via `_explicit` and extract `_cli_explicit_options`, carrying explicitness through core calls. Dispatch before `prepare_encoder`'s old teacher/student guard; default teacher alone is not an explicit request. All adapted prepared metadata uses branch `final-cls` and source kind `final-cls-encoder`. |
| Deployment staging | Switch deployment head v1/v2 from `save_snapshot` random staging to fixed checked `head.pth.part`; encoder uses checked `encoder.pth.part`. Validate both destinations and temporary siblings before writes/cleanup. Stage/validate both, publish encoder then head, completion record last. A stale regular `.part` is discarded/rebuilt only inside a verified overwrite/resume lifecycle. No pair-wide atomicity or new journal is claimed. |
| Training snapshot staging | Keep `save_snapshot`'s same-directory random `NamedTemporaryFile` and `finally` cleanup for epoch/latest training files; validate destination/run directory first, do not mint fixed snapshot `.part` names. |
| Directory lifecycle | Fresh `prepare_output_dir` rejects nonempty output or, with authorized overwrite after protected-input checks, removes the whole directory. In-place resume selectively rewrites verified owned paths. Expand encoder/staging ownership explicitly without deleting protected inputs or trusting filenames alone. |

### Bounded in-repository inventory

Before each task, repeat the relevant bounded search (index may have changed); record new callers in its implementation notes. Starting inventory from `src/otuformer/`:

- Scalar ledger: `downstream/segment/snapshots.py` owns builder/index/extension; `segment/head.py` consumes them. Pretrain schedules are built in `training/pretrain_recipe.py` and consumed in `pretrain_loop.py`.
- Finetune: CLI and direct loop call `finetune_support.preflight_finetune_source`; optimizer layout validation precedes state load.
- Head: `operations.py::prepare`, `commands.py::run_predict/run_calibrate` load heads; `commands.py::run_train` fits/saves; `snapshots.py::_compatible_binding` compares whole identities; `rejection.py::_require_same` validates calibration; `recovery.py` binds batch caches.
- Encoder: `classify/features.py`, `embedding/extractor.py`, `segment/features.py`, `vision/cam.py`, and three `vision/export.py` loader sites call `vision/checkpoint.py::load_checkpoint_encoder`. Pure `resolve_checkpoint*` helpers must not fall through for the new format. Inspect direct resolver calls as well as loader calls.
- CLI explicitness: downstream `_explicit` and extract `_cli_explicit_options` already exist. Default teacher strings are not explicit requests.
- `classify evaluate` only reads predictions/rankings and truth/role selections. It is not an encoder/head consumer; no new binding gate or CLI option belongs there.

Suggested bounded searches: `rg -n 'build_lr_ledger|extend_lr_ledger|lr_at' src/otuformer`; `rg -n 'load_head\(|save_head\(|fit_linear_head\(' src/otuformer/downstream/classify`; `rg -n 'resolve_checkpoint|load_checkpoint_encoder|prepare_pretrain_initialization' src/otuformer`; `rg -n '_compatible_binding|_require_same|source_kind|encoder_binding' src/otuformer/downstream/classify`.

External readers are unknown. Accept new-reader requirements only after format approval; mitigate by retaining old-format readers and default/head-v1 paths. Defer external-reader certification, offline adapted bindings and extra capabilities. No CSV/JSON representation replaces binary weights.

---

## Implementation tasks

### Task 1: Extract the exact scalar ledger and ordered-group LR state

**Files:** Create `src/otuformer/training/lr_ledger.py`, `tests/training/test_lr_ledger.py`; modify `src/otuformer/downstream/segment/snapshots.py`; test `tests/training/test_step_schedule.py`, `tests/downstream/segment/test_segment_schedule.py`.

**Interfaces:** Move `build_lr_ledger(*, schedule: str, base_lr: float, updates_per_epoch: int, max_epochs: int, warmup_epochs: float=0.0) -> dict[str, Any]`, `lr_at(ledger: Mapping[str, Any], update: int) -> float`, and `extend_lr_ledger(ledger: Mapping[str, Any], *, max_epochs: int) -> dict[str, Any]` unchanged to the new owner **together with their complete scalar dependency closure**: `_positive_int`, `_segment_schedule`, `_validate_ledger`, `_LEDGER_FIELDS`, `LR_SCHEDULES`, `COSINE_KERNEL`, and `CONSTANT_KERNEL`. Move their existing definitions/values/signatures and required `Any`/`Mapping`/NumPy imports as one unit; import `cosine_schedule` from `.step_schedule` in the new module. Do not leave helper implementations behind or import segment from training. Segment snapshots keep their task envelope and re-export the moved public names (plus existing private/constant names needed by current callers/tests), preserving `__all__` and exact field validation through the imported implementation; no copied validator or second constant set. Add `build_group_lr_state(groups: Sequence[Mapping[str, Any]], *, schedule: str, updates_per_epoch: int, max_epochs: int, warmup_epochs: float=0.0) -> dict[str, Any]`, `validate_group_lr_state(state: Mapping[str, Any], groups: Sequence[Mapping[str, Any]]) -> None`, `apply_group_lr(state: Mapping[str, Any], optimizer: torch.optim.Optimizer) -> None`, and `extend_group_lr_state(state: Mapping[str, Any], *, max_epochs: int) -> dict[str, Any]`. Group descriptors contain `name`, `parameter_names`, `base_lr` in optimizer order. `apply_group_lr` sets the LR for `completed_updates` without incrementing it; the caller increments only after an actual optimizer step.

- [x] **Red:** Add `test_scalar_ledger_matches_existing_kernel` with exact NumPy array equality against current segment outputs for W=0/1/T, fractional 0.5 epochs, one-update horizon, constant and extension. Add `test_group_cursor_and_layout_are_strict`: ratio 0.1, same next LR after serialization, exclusive end, reordered/missing/duplicate names, nonfinite LR, bool counts, gaps/overlap/unknown keys/version fail. Add `test_extension_preserves_old_prefix` asserting every old LR unchanged and extension has zero warmup. Add `test_scalar_dependency_closure_has_no_reverse_import`: all ten moved scalar symbols resolve to the new owner, segment compatibility exports alias those same objects, and AST imports from `training.lr_ledger` reference neither downstream nor CLI. Preserve the current scalar field set and three constant values exactly. No loss/task identity in this module.
- [x] Run `python -m pytest -q tests/training/test_lr_ledger.py`; observe missing interface failures before implementation.
- [x] **Green:** Move the entire listed scalar dependency closure without rewriting the kernel; add only group-envelope validation/application. Validate cursor range, same group horizons, epoch-aligned extension and applied LR versus optimizer state at recovery boundaries. Keep `next_update` distinct from cursor.
- [x] Run `python -m pytest -q tests/training/test_lr_ledger.py tests/training/test_step_schedule.py tests/downstream/segment/test_segment_schedule.py`; require all pass and unchanged scalar payload fixture keys.
- [x] Inspect `training/lr_ledger.py` imports for no downstream/CLI dependency; commit explicit task paths as `refactor(training): share the exact scalar lr ledger` under the task-commit rule.

### Task 2: Add pretrain constant LR without changing teacher or legacy schedules

**Files:** Modify `src/otuformer/cli/pretrain.py`, `src/otuformer/training/pretrain_recipe.py`, `src/otuformer/training/pretrain_loop.py`; create `tests/training/test_pretrain_lr_controls.py`; test `tests/training/test_dino_resume.py` named nodes below.

**Interfaces:** Retain `_build_pretrain_schedules(args, schedule_state, *, steps_per_epoch, global_step, completed_epochs, original_max_epochs=None, teacher_temp_warmup_ratio=0.7)` and its existing five-tuple return. Add `args.lr_schedule` and explicit-source tracking through current preflight/recipe resolution. Only its top-level `schedule` gains `version=1`, `lr_schedule`; no group ledger or duplicate pretrain LR envelope.

- [x] **Red:** Add `test_default_warmup_cosine_is_unchanged`, `test_constant_changes_only_lr`, `test_constant_omitted_warmup_does_not_use_default_three`, `test_explicit_warmup_with_constant_fails_before_output`, `test_legacy_schedule_resume_and_extension_unchanged`, and `test_unknown_or_conflicting_schedule_fails_before_restore`. Compare momentum/student-temperature/teacher-temperature arrays exactly between modes for identical teacher settings. Assert pretrain warmup stays finitely fractional (integer requests produce identical update counts, a tiny fraction may floor to zero, non-finite/negative/boolean values fail), and no new early-stopping option.
- [x] Run `python -m pytest -q tests/training/test_pretrain_lr_controls.py`; record the intended unsupported-option/metadata failures.
- [x] **Green:** Add `--lr-schedule` with warmup-cosine default. Use existing parameter-source detection to separate omitted default warmup from explicit warmup. Build constant LR arrays and retain existing teacher array construction/extension. Preserve historical resume restrictions and validate mode/version before output/optimizer mutation.
- [x] Run `python -m pytest -q tests/training/test_pretrain_lr_controls.py tests/training/test_dino_resume.py::test_dino_same_plan_resume_matches_uninterrupted tests/training/test_dino_resume.py::test_dino_extension_does_not_reinitialize_or_refreeze`; require pass.
- [x] Commit explicit task paths as `feat(pretrain): support constant learning rates`.

### Task 3: Add finetune update-based LR controls without freeze migration

**Files:** Modify `src/otuformer/cli/finetune.py`, `src/otuformer/training/finetune_support.py`, `src/otuformer/training/finetune_loop.py`; create `tests/training/test_finetune_lr_controls.py`; test `tests/training/test_finetune_block_selection.py`.

**Interfaces:** Retain `run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None)`. Resolve schedule/warmup through that explicit set; persist group state at `config.lr_schedule_state`. Reuse Task 1 APIs and existing `_finetune_optimizer_layout` / `_build_finetune_optimizer_for_layout`, never infer layout from new LR group count. Canonical parameter names are `encoder.<named_parameters name>` / `loss.<named_parameters name>` in existing optimizer order.

- [x] **Red:** Add `test_finetune_default_constant_preserves_group_policy`, `test_supcon_skips_do_not_consume_lr`, `test_ssl_iteration_is_not_lr_progress`, `test_schedule_resume_same_next_lr`, and `test_legacy_resume_keeps_freeze_and_schedule`. Check inherited iteration >0 with fresh LR cursor 0; skipped batch leaves cursor unchanged; backbone/head/prototype ratios and decay unchanged. Explicit constant+warmup, schedule switch, malformed state, group/layout drift and loader drift fail before load/output. Assert current finetune epoch-target restrictions are retained, not extended by a shared helper.
- [x] Run `python -m pytest -q tests/training/test_finetune_lr_controls.py`; observe intended failures.
- [x] **Green:** Add `--lr-schedule constant|warmup-cosine`, fractional `--warmup-epochs` default 0; apply LR immediately before usable optimizer steps, increment cursor afterwards. Record metadata alongside existing config without repurposing iteration/DRW. Preserve `_apply_backbone_freeze`, train/eval behavior, default N=4 and legacy ratios. Historical missing metadata means constant; malformed present metadata never falls back.
- [x] Run `python -m pytest -q tests/training/test_finetune_lr_controls.py tests/training/test_finetune_block_selection.py`; require pass and unchanged trainable parameter sets.
- [x] Commit explicit task paths as `feat(finetune): add recoverable update-based lr schedules`.

### Task 4: Validate and reconstruct the final-CLS encoder product

**Files:** Modify `src/otuformer/constants.py`, `src/otuformer/utils/checkpoint.py`, `src/otuformer/vision/checkpoint.py`, `src/otuformer/utils/size.py`, `src/otuformer/utils/position.py` only where needed for this narrow constructor boundary; create `tests/vision/test_final_cls_encoder.py`; test `tests/vision/test_position_resolution.py` and the exact existing checkpoint nodes listed in the verification step.

**Interfaces:** Define `FINAL_CLS_ENCODER_FORMAT` in constants. In `utils/checkpoint.py` add `validate_final_cls_payload(payload: Mapping[str, Any]) -> dict[str, Any]` (pure structural/tensor metadata checks), `require_final_cls_capability(payload: Mapping[str, Any], capability: str) -> None`, and `final_cls_encoder_binding(payload: Mapping[str, Any], sha256: str) -> dict[str, Any]`. The capability helper is a no-op for existing legacy payloads, validates a recognized new payload before allowing only `classify` or `extract-final-cls`, and rejects unknown product discriminators. It does not change old supported capabilities. In `vision/checkpoint.py` add `load_final_cls_encoder(payload: Mapping[str, Any]) -> torch.nn.Module` and `build_final_cls_payload(encoder: torch.nn.Module, *, config: Mapping[str, Any], feature_contract: Mapping[str, Any], adaptation: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]`. Neither reads file paths or infers a teacher/student. Generic legacy resolution explicitly rejects this discriminator with guidance to use dedicated dispatch; it must not infer a ProjectionHead.

- [x] **Red:** Add `test_final_cls_round_trip_is_backbone_only`, `test_final_cls_rejects_metadata_tensor_disagreement`, `test_materialized_positions_reload_without_resampling`, and `test_final_cls_never_enters_legacy_projector_inference`. Use a tiny real backbone with and without supported registers. Assert exact all-key/shape equality, canonical prefix, width agreement, missing/bool/unknown identity refusal, no random trained projector claim, and metadata rejection before the weight-loader spy fires.
- [x] Run `python -m pytest -q tests/vision/test_final_cls_encoder.py`; observe missing product-dispatch failures.
- [x] **Green:** Pure validation accepts only the spec fields/config mappings and complete canonical backbone maps. Construct using existing model/register helpers with pretrained downloads disabled and preserved RNG. Reuse an internal encoder wrapper only as needed; remove/invalidate projector and SSL-only buffer exposure for this product, never serialize them or advertise their capabilities. Declare the materialized lattice before loading unchanged tensors; install validated B-to-B identity after loading. Capture A-to-B source history separately when present. Do not use legacy config defaults or resampling on reload.
- [x] Run `python -m pytest -q tests/vision/test_final_cls_encoder.py tests/vision/test_position_resolution.py tests/utils/test_checkpoint_utils.py::test_head_is_inferred_from_projector_width_when_metadata_is_absent tests/utils/test_checkpoint_utils.py::test_noncanonical_register_keys_are_rejected tests/utils/test_checkpoint_utils.py::test_resolve_register_layout_follows_the_design_table tests/utils/test_checkpoint_utils.py::test_loader_preserves_python_numpy_and_torch_rng_state`; require no second interpolation, unchanged old missing-projector inference, and no register/RNG regression.
- [x] Commit explicit task paths as `feat(checkpoint): define the final-cls encoder product`.

### Task 5: Wire source identity, head v2, supported readers and rejection gates

**Files:** Modify `src/otuformer/downstream/classify/features.py`, `context.py`, `head.py`, `operations.py`, `commands.py`, `recovery.py`, `rejection.py`; `src/otuformer/cli/downstream_support.py`, `cli/extract.py`, `embedding/extractor.py`; unsupported initialization/read entry points `training/pretrain_init.py`, `training/finetune_support.py`, `downstream/segment/features.py`, `vision/cam.py`, `vision/export.py` and `src/otuformer/spatial/extractor.py::_load_checkpoint_encoder`. Create `tests/downstream/test_final_cls_consumers.py`, `tests/embedding/test_final_cls_extract.py`; reuse existing feature/rejection fixtures without changing their expected semantics.

**Interfaces:** Extend `FeatureIdentity` with `source_kind: str | None=None`, omitted from `as_record` when None. Keep `prepare_encoder(checkpoint, *, branch, eval_transform, model_name, image_size)` compatible and add keyword `branch_explicit: bool=False`; dedicated product dispatch precedes its old branch guard. Prepared adapted identity always has `branch="final-cls"`, `source_kind="final-cls-encoder"`. Extend `save_head(..., *, encoder_binding: Mapping[str, Any] | None=None)` and `load_head(path, *, feature_identity, encoder_binding: Mapping[str, Any] | None=None)`; preserve all old positional/keyword calls. Select head v2 by source kind and require binding; do not derive version from N. Thread the verified binding from consumed bytes through preflight, run and batch-recovery callers. Keep return `LinearHead` and existing v1 inference arithmetic.

- [x] **Red:** Add `test_legacy_identity_key_set_is_unchanged`, `test_old_calibration_remains_usable`, `test_head_binding_rejects_both_source_mismatch_directions`, `test_default_branch_resolves_but_explicit_branch_fails`, `test_every_adapted_leaf_uses_one_identity`, `test_adapted_csv_cannot_reuse_v2_head`, `test_extract_raw_cls_matches_classify`, and `test_unsupported_product_fails_before_output`. Use real file digests; test moved identical bytes versus changed/reserialized bytes and unknown versions. Cover predict/calibrate/retrieve/kNN direct images, extract, direct non-CLI calls, and online batch resume. Legacy aliases still require their existing layout proof.
- [x] Run `python -m pytest -q tests/downstream/test_final_cls_consumers.py tests/embedding/test_final_cls_extract.py`; observe intended failures.
- [x] **Green:** Add dedicated dispatch and explicitness threading using existing helpers. Compare source kind symmetrically including None; validate bound encoder before the general head identity loop. Existing snapshot/calibration identities retain old key sets without weakening comparators. Apply the same source-type check at calibration/cache boundaries so a requested legacy identity cannot silently drop recorded adapted provenance. Preserve independent declared-CSV/v1 behavior. Reject unsupported products at preflight, before overwrite/log mutation. `extract` permits only fixed raw final CLS and does not mint trusted CSV bindings. Do not modify evaluate inference options or add source gates.
- [x] Run `python -m pytest -q tests/downstream/test_final_cls_consumers.py tests/embedding/test_final_cls_extract.py tests/downstream/test_downstream_audit_followup.py::test_old_checkpoint_head_predict_workflow tests/downstream/test_downstream_audit_followup.py::test_old_checkpoint_head_branch_alias_requires_layout_proof tests/downstream/test_downstream_rejection.py`; require pass. Add focused entry-point rejection node IDs to the new parameterized files, not broad export/spatial suites.
- [x] Commit explicit task paths as `feat(classify): bind heads and readers to final-cls encoders`.

### Task 6: Deliver online classify fitting, LR control and safe v2 recovery/publication

**Files:** Modify `src/otuformer/cli/downstream_classify.py`, `cli/downstream_support.py`, `downstream/classify/features.py`, `head.py`, `context.py`, `operations.py`, `snapshots.py`, `commands.py`, `artifacts.py`; touch existing `utils/io.py` only if a missing general safety check is demonstrated by a failing test. Create `tests/downstream/test_classify_training_controls.py`, `tests/downstream/test_classify_online_resume.py`.

**Interfaces:** Add CLI `--lr-schedule`, `--warmup-epochs`, `--trainable-blocks`, `--backbone-learning-rate`. In `features.py` add `online_batches(selection: Selection, indices: Sequence[int], *, image_size: int, augmentation: str, seed: int, epoch: int, batch_size: int, num_workers: int, eval_transform: str) -> Iterable[tuple[torch.Tensor, Sequence[int]]]`: reuse `RecordImageDataset`/`AugmentedImageDataset`, return tensors and original selection indices in requested order, no encoding/detach. Extend `fit_linear_head` with optional keyword `online_encoder: torch.nn.Module | None=None`, `train_batches: Callable[[int, Sequence[int]], Iterable[tuple[torch.Tensor, Sequence[int]]]] | None=None`, `val_batches: Callable[[], Iterable[tuple[torch.Tensor, Sequence[int]]]] | None=None`; existing frozen calls remain valid. Extend `HeadFitResult` with optional `best_backbone: Mapping[str, torch.Tensor] | None=None`. This is the existing classify loop with two explicit input modes, not callbacks implementing different trainers. Keep existing snapshot/epoch callbacks and selection fields.

- [x] **Red:** Add `test_online_updates_only_last_blocks_and_head`, `test_online_validation_uses_current_encoder`, `test_n0_preserves_float64_path`, `test_classify_lr_resume_and_drw_horizon`, `test_v1_snapshot_still_resumes`, `test_snapshot_writer_version_follows_lineage`, `test_v1_continuation_rejects_backbone_controls`, `test_augmentation_recipe_drift_fails_before_restore`, `test_augmented_resume_replays_pixels_and_order`, `test_online_v2_replay_restores_current_and_best`, `test_output_publication_and_input_protection`, and `test_adapted_n0_has_distinct_encoder_epoch`. Use tiny image selections and a small real encoder with `device="auto"` for ordinary training/gradient integration; keep exact CPU replay and N=0 float64 contracts explicitly on CPU, per the testing owner. Record the resolved backend; never install a global tensor device or enable fallback. Assert encoder eval at every forward, final norm passes gradients but is unchanged, selected blocks/head change, excluded parameters/buffers do not, and float32 training exports the established affine inference form. A fixed CSV plus N>0 and inactive explicit controls fail before output. `test_snapshot_writer_version_follows_lineage` parameterizes fresh N=0 constant (v2), fresh N>0 (v2), in-place/branched v1 continuation (v1), and v2 continuation (v2); inspect numbered/latest versions and original v1 settings/fit key sets, and reject a substituted mixed-version latest before mutation. `test_v1_continuation_rejects_backbone_controls` checks omitted/explicit N=0 succeeds while N>0 or explicit backbone LR fails before optimizer load or filesystem mutation. `test_augmentation_recipe_drift_fails_before_restore` keeps profile/data identity unchanged but patches one expanded recipe value; spy on optimizer load and preserve an output sentinel to prove both remain untouched. Test explicit profile/seed/eval-transform conflict and unknown/missing v2 augmentation state too. `test_augmented_resume_replays_pixels_and_order` compares uninterrupted versus epoch-boundary resumed N=0 and N>0 CPU runs, selected sample tensors/order and next update; exercise worker counts 0 and 2, fresh workers and deterministic validation. Worker-count changes must match exact CPU pixels/order or be rejected, never silently accepted.
- [x] Run `python -m pytest -q tests/downstream/test_classify_training_controls.py tests/downstream/test_classify_online_resume.py`; observe intended unsupported mode/snapshot failures.
- [x] **Green — loop:** Resolve strict N/count/device and base-group LR policy before mutation. Reuse the current raw final CLS readout in gradient-enabled training, never `extract_final_cls`'s detached NumPy result. Use the same class order/support, CE/CB-DRW, monitor/tie/patience algorithm with a dtype/device boundary; move resolved class weights to float32 device tensors only for N>0. Recompute validation each epoch with current encoder, deterministic inputs, no feature cache. Apply Task 1 LR immediately before step, update its cursor afterwards; keep original DRW horizon and patience restart behavior. N=0 still uses frozen feature/augmentation callbacks and CPU float64.
- [x] **Green — recovery:** Version-dispatch v1/v2 in `prepare_resume` before optimizer load; validate settings/source/data/group names/order, tensor shapes, finite moments, numeric/device mode and the classify augmentation recovery mapping above. Serialize required v2 `fit.augmentation_state`, validate expanded config against the current builder and restore its saved seed/policy and effective worker settings before constructing any resumed loader; fail before output/log cleanup on recipe drift. No v1 augmentation-state backfill. V1 lacks only documented new defaults, not required historical fields. Current/best backbone are separate CPU copies; capture NumPy plus required Torch RNG and restore before next batch. At an epoch boundary same-plan resumed LR/weights match uninterrupted CPU run; device tests use documented tolerances, not a claim of cross-device replay. An extended classify LR appends segments without altering original DRW horizon. Select the writer version from the source training lineage, not from the mere presence of new CLI defaults: all fresh runs write v2, v1 resumes continue writing v1 and v2 resumes write v2. Preserve v1 constant/one-group settings and fit shape without an LR ledger; do not convert or backfill a v1 continuation. Keep numbered/latest writer versions consistent with that lineage, including a branch into a different output directory. Leave `training_run.json` unchanged: only `run_id` before the first snapshot, then `run_id`, `latest_epoch`, `latest_sha256`; do not add a version key. Resolve version from the digest-verified snapshot payload. The digest already detects replacement, so the marker needs no new schema. Assert these exact marker key sets in `test_snapshot_writer_version_follows_lineage`.
- [x] **Green — publication/safety:** Build selected encoder from `best_backbone`, serialize it to checked `encoder.pth.part`, bind head to those bytes and stage `head.pth.part`, then publish encoder/head and completion record in that order. N=0 adapted input writes v2 bound to its protected external file with no local encoder copy. Use the same fixed staging policy for deployment head v1/v2; snapshot random staging remains unchanged. Validate output destinations/staging and input overlaps before cleanup; preserve whole-directory fresh overwrite versus selective in-place resume. Training snapshots retain random same-directory staging and numbered/latest retention. Inject crashes between pair renames; a mixed head fails SHA validation and recovery rebuilds from verified snapshot. Keep the current run root single-writer assumption; do not introduce a new journal or pruning policy.
- [x] Run `python -m pytest -q tests/downstream/test_classify_training_controls.py tests/downstream/test_classify_online_resume.py tests/downstream/test_downstream_commands.py::test_train_resumes_latest_and_branches_from_earlier_snapshot tests/downstream/test_downstream_commands.py::test_patience_resume_restarts_window_but_preserves_best tests/downstream/test_downstream_commands.py::test_augmented_train_resume_only_reencodes_needed_epochs`. New safety tests cover both deployment `.part` symlinks, snapshot destinations, protected encoder inside overwrite target, stale encoder cleanup, fresh N>0-to-N=0 overwrite and unchanged retention. Require pass before commit.
- [x] Commit explicit task paths as `feat(classify): train and recover selected backbone blocks online`.

### Task 7: Synchronize training/augmentation contracts and supported workflow documentation

**Files:** Modify topic design status only to factual implementation evidence; shared owners `docs/superpowers/specs/2026-12-11-reusable-architecture-and-training-contracts-design.md`, `2026-11-24-downstream-classification-design.md`, `2026-12-04-downstream-segmentation-design.md`, `2026-09-07-otuformer-training-augmentation-design.md`; command pairs `docs/commands/{pretrain,finetune,downstream-classify,downstream-segment,training-augmentation,extract}{,.cn}.md`; `README.md`/`README.cn.md` only where summaries change; `skills/otuformer-workflow/SKILL.md` and its `references/{workflow,teaching-playbook,dialog-templates,troubleshooting}.md` only where affected; CLI help and `tests/cli/test_cli_schema.py`, `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`. Do not add a master file inventory or duplicate topic matrices in the master.

**Interfaces:** Existing CLI/schema exporter and docs contracts; no new runtime API. The exporter uses runtime `src/otuformer/cli_schema.py`, not a second static schema. Inspect with `python skills/otuformer-workflow/scripts/export_cli_schema.py --source-root . --command 'downstream classify train'` and the same command with `'downstream classify evaluate'`; compare option names/defaults to runtime help, without executing training or writing generated artifacts.

- [x] **Red:** Add `tests/downstream/test_downstream_cli.py::test_training_controls_help_and_evaluate_boundary` and focused assertions in the existing docs/schema files for exact defaults, inactive explicit warmup/backbone LR rejection, finetune block-only semantics, online-vs-frozen numeric path, online v2/offline CSV-v1 distinction, snapshot size/retention and supported/rejected routes. The new help test asserts train exposes four new controls and evaluate exposes none of checkpoint/images/head/branch. Run `python -m pytest -q tests/downstream/test_downstream_cli.py::test_training_controls_help_and_evaluate_boundary tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py`; observe missing documentation assertions fail, not syntax/import errors.
- [x] **Green:** Update parameter records/recipes/examples in both command languages; keep development docs English. Apply and link the approved [shared augmentation-contract amendment](../specs/2026-12-11-reusable-architecture-and-training-contracts-design.md#augmentation-contracts); do not recreate the general rules in the topic design or this task. Explain task-specific applicability, existing recipe differences and resume inputs without changing pixels/geometry. Existing finetune/classify conservative and segment native/conservative remain distinct. Do not add orientation controls or claim bitwise replay across devices.
- [x] Run `python -m pytest -q tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py tests/downstream/test_downstream_cli.py::test_training_controls_help_and_evaluate_boundary`. Check bilingual parity, links, no false evaluate options, and schema output from the exporter against actual CLI. Also run the unchanged recipe guards `python -m pytest -q tests/training/test_training_dataset.py::test_conservative_config_has_no_removed_transforms tests/training/test_dense_geometry.py::test_all_augmentation_profiles_trace_parity tests/training/test_pretrain_alignment.py::test_finetune_resume_inherits_and_matches_saved_augmentation tests/downstream/segment/test_segment_features.py::test_prepared_views_replay_the_exact_geometry_and_photometry`. No version bump.
- [x] Commit explicit changed documentation/help/test paths as `docs(training): document schedules and adapted encoder boundaries`.

### Task 8: Integrated acceptance and operator review record

**Files:** Create `tests/downstream/test_training_controls_acceptance.py`; update this plan's checkboxes/evidence and topic status, without rewriting historical completed plans. Modify no runtime code in this task; if an integration bug requires changing completed tasks, report it and obtain approval before committing the follow-up under the operator rule.

**Interfaces:** Only the completed CLI/core/artifact contracts from Tasks 1–7. `evaluate` consumes saved outputs with its existing options and scoring semantics.

- [x] Add `test_training_controls_adapted_encoder_round_trip`: a tiny two-class train/validation image set, N>0 warmup-cosine run interrupted at an epoch boundary, resumed, selected pair loaded by predict/calibrate/retrieve/kNN and raw final-CLS extract. Assert same selected state/next LR against uninterrupted CPU reference, feature parity, SHA binding, no unsupported capabilities, and saved outputs score through unchanged evaluate. Add `test_legacy_training_controls_acceptance` for existing head-v1/CSV flow, old snapshot and old calibration. Earlier tasks already own production red/green cycles: these are new acceptance tests, not a reason to manufacture a failure in working code or valid fixtures.
- [x] Run `python -m pytest -q tests/downstream/test_training_controls_acceptance.py`; require pass. A genuine failure is an integration finding: leave the task incomplete, isolate it with a focused reproducer and obtain approval for the completed-task correction before committing it.
- [x] Run `python -m pytest -q tests/downstream/test_training_controls_acceptance.py::test_training_controls_adapted_encoder_round_trip` with the fixture's explicitly selected CPU continuation reference; its online smoke subcase resolves the testing-policy available backend without changing process-wide device defaults. Record actual device, justified tolerances, skips and hardware limits. Do not run full directories/full suite without separate permission. Re-run only impacted named task files when findings warrant it.
- [x] Run `git diff --check`; check package imports remain CLI-independent and no `utils -> domain`, `training -> downstream` or cycle was introduced. Add `tests/downstream/test_training_controls_acceptance.py::test_training_controls_import_direction` using AST imports for changed modules and a fresh-process core import with CLI imports blocked; assert `utils` imports no domain and `training.lr_ledger` imports neither downstream nor CLI. Inspect the changed dependency subgraph for cycles rather than claiming that this bounded test audits the whole repository. Record task tests and before/after product fixtures, not experiment metrics as acceptance evidence.
- [ ] Present final-candidate diff and evidence to the operator. No independent/subagent review is claimed unless separately authorized and performed. Leave operator acceptance unchecked until actually given; ask before broader format gates. Record any deferred finding with its consequence.
- [x] After this task's tests pass, commit its explicit test/evidence paths as `test(training): cover training controls and adapted encoder acceptance`. Subsequent corrections need operator approval before commit; no push/tag/release.

## Coverage and execution handoff

| Spec requirement | Owning tasks |
|---|---|
| §1–3 architecture/defaults/non-goals | Global constraints; Tasks 1–8 |
| §4 schedules/explicit controls/legacy recovery | Tasks 1–3, 6 |
| §5 freeze/numeric/selection | Tasks 3, 6 |
| §6.1–6.4 encoder/head/identity/CLI/capabilities | Tasks 4–6 |
| §6.5–6.6 snapshots/LR/storage/output lifecycle | Tasks 1–3, 6–7 |
| §6.7 reader inventory/external limits | Tasks 4–5, bounded searches, Task 8 evidence |
| §7 augmentation applicability; shared owner defines general contracts | Tasks 6–7; preserve existing pixel/geometry tests |
| §8 evidence limits | Non-goals; no rerun or anomaly investigation hidden in execution |
| §9 docs ownership and §10 acceptance | Tasks 7–8 and per-task gates |

Before execution: operator reviews this plan and the linked format proposal, explicitly approves implementation scope, and chooses native or delegated execution. The per-task commit policy then applies. Planning itself neither executes a task nor authorizes its document commit. No performance/generalization claim, external-reader certification, CUDA/MPS equivalence or full-suite compatibility follows from the scoped gates.


---

## Execution record (local, 2026-12-13)

Task-scoped commits (local only; no push, tag, release or version change):

| Task | Commit | Message |
|---|---|---|
| 1 | `d3f551d` | `refactor(training): share the exact scalar lr ledger` |
| 2 | `054c8c6` | `feat(pretrain): support constant learning rates` |
| 3 | `b5a6310` | `feat(finetune): add recoverable update-based lr schedules` |
| 4 | `922186c` | `feat(checkpoint): define the final-cls encoder product` |
| 5 | `d65de52` | `feat(classify): bind heads and readers to final-cls encoders` |
| 6 | `2fa2f5e` | `feat(classify): train and recover selected backbone blocks online` |
| 7 | `0ffe3bc` | `docs(training): document schedules and adapted encoder boundaries` |
| 8 | this commit | `test(training): cover training controls and adapted encoder acceptance` |

Verification actually run (device: CPU):

- Task 1: `tests/training/test_lr_ledger.py`, `tests/training/test_step_schedule.py`, `tests/downstream/segment/test_segment_schedule.py` (16 passed); dependency sweep `tests/downstream/segment/test_segment_runtime.py`, `test_segment_training_review.py`, `tests/training/test_training_scheduler.py` (80 passed, 3 skipped).
- Task 2: `tests/training/test_pretrain_lr_controls.py` plus the two named `test_dino_resume.py` nodes (9 passed).
- Task 3: `tests/training/test_finetune_lr_controls.py`, `tests/training/test_finetune_block_selection.py` (20 passed); provenance/lineage sweep (69 passed).
- Task 4: `tests/vision/test_final_cls_encoder.py`, `tests/vision/test_position_resolution.py` and the four named `tests/utils/test_checkpoint_utils.py` nodes (34 passed); full `tests/utils/test_checkpoint_utils.py` plus `tests/vision` (160 passed).
- Task 5: `tests/downstream/test_final_cls_consumers.py`, `tests/embedding/test_final_cls_extract.py`, the two named audit-followup nodes and `tests/downstream/test_downstream_rejection.py` (52 passed); `tests/downstream/test_downstream_commands.py` (80 passed).
- Task 6: `tests/downstream/test_classify_training_controls.py`, `tests/downstream/test_classify_online_resume.py` and the three named `test_downstream_commands.py` nodes (16 passed); full `tests/downstream` (1129 passed, 3 skipped).
- Task 7: `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py`, `tests/downstream/test_downstream_cli.py` (155 passed) plus the four unchanged recipe guards (6 passed).
- Task 8: `tests/downstream/test_training_controls_acceptance.py` (3 passed); `tests/utils`, `tests/vision`, `tests/embedding` (512 passed); `git diff --check` clean.

Known limits of this evidence: CPU-only; no CUDA/MPS run, convergence, memory or wall-clock measurement; no full-suite run; external readers of the new formats are unknown; the version stays `0.12.0`. Deviations from the written plan: none in behavior or format; the plan status line was updated in the Task 7 documentation commit, and worker-count drift on a v2 augmentation resume is rejected outright (the plan allowed acceptance only with demonstrated pixel parity, which is the stricter choice).


### Review follow-up (rounds 2-3, local only)

Seven blocking findings from the independent review were addressed before
acceptance; they are recorded here because they change the evidence scope:

1. Semantic prepare now proves more before any mutation: the serialized
   optimizer groups' applied LRs are compared with the recorded ledger
   (`completed_updates - 1`, or the base at cursor 0) inside `prepare_resume`;
   the saved LR group names/order/base LRs are compared with the effective
   trainable set; the effective (inherited, not raw-default) trainable-block
   count is bounded by the resolved backbone; and the mode-owned deployment
   destinations plus their fixed `.part` siblings are checked for symlinks or
   escapes. The post-load verifier remains as defense in depth.
2. The shared ledger reader now enforces exact non-boolean integer indices,
   finite positive scalars, kernel/schedule consistency, the epoch-horizon
   identity, and one normalized trajectory across groups (schedule, kernel,
   segment boundaries, warmup, and start/target/warmup/final anchors scaled by
   each group's base LR, with float32 tolerance for extension anchors).
3. A v1 continuation rejects an explicit non-constant schedule and any explicit
   warmup; an omitted online run resumes online, while an explicit conflicting
   trainable-block count is still rejected.
4. The published product's preprocessing is enforced: the pure validator limits
   `eval_transform` and requires the exact RGB mean/std record, and the classify
   and extract readers reject a conflicting request or drift against the actual
   builder.
5. Publication interruption is tested by raising at the head-target rename:
   missing and foreign heads are rejected, and a resume from the verified
   `head_latest.pth` republishes a matched pair. This covers deterministic
   boundary injection plus branch recovery from a verified snapshot; it does
   **not** claim in-place repair or a new journal.
6. Operator-approved amendment in the same window: pretrain
   `--warmup-epochs` accepts finite nonnegative fractional epochs (default 3,
   warmup-cosine default, `floor(warmup x updates per epoch)` capped by the
   horizon, saved warmup replayed on resume, teacher/EMA schedules untouched).
7. Documentation/help wording for the new controls was aligned with the
   documentation-conventions owner across pretrain/finetune/classify.

Evidence after the follow-up: `tests/cli`, `tests/downstream`,
`tests/vision`, `tests/embedding`, the checkpoint-utils suite and the four LR
suites in one run = 2004 passed, 3 skipped, CPU only. `git diff --check` clean.
No push, tag, version change or release; operator acceptance remains open.
