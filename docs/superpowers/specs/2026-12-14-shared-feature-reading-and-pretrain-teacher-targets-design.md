# Shared Feature Reading and Pretrain Teacher Targets Design

**Status: Design approved 2026-12-14; preset scope amended 2026-12-14 on operator request (masked-feature may also select `last`); persisted fields approved by the artifact-contract owner 2026-12-14.** The operator approved this written design on 2026-12-14 after confirming the topic scope and preset names in discussion, and separately approved the §7 persisted-field proposal (the exact two field names, their values, and the legacy interpretation) on 2026-12-14. Approval covers the design and that persisted-format delta; it does not authorize experiments or dependency changes.

## 1. Intent

Define shared source identities for selected complete ViT blocks, with each caller capturing those outputs in its own forward, then use them to select patch-level teacher features in `pretrain`. Preserve the existing extract contract and historical pretraining recipes.

The first runtime consumers in this topic are `masked-feature` and `ibot`. `finetune`, downstream classification, semantic segmentation, and other consumers are outside this design's runtime scope. The shared contract may serve them in later, separately approved work.

## 2. Goals

- Reuse the complete-block selection and source-identity semantics already established for multi-layer `extract`.
- Define requested block outputs in a shared order; each caller captures them during its existing forward without repeating the backbone pass or silently detaching tensors.
- Support three named layer presets: `last`, `last4`, and `distributed4`.
- Let `masked-feature` choose `last` (single final block), `last4` (existing
  behavior) or `distributed4`.
- Let `ibot` choose `last` (existing behavior), `last4`, or `distributed4`.
- Preserve each patch objective's own target construction, head, loss, temperature, centering, EMA, and update semantics.
- Preserve legacy resume behavior: an existing `masked-feature` target recorded as four trailing blocks remains `last4`; existing `ibot` remains `last`.
- Record enough resolved source identity to reproduce a new run and validate resume before loading optimizer state or mutating output.

## 3. Non-goals

- Changing relational/DINO global CLS objectives, patch-loss CLI defaults, augmentation, image size, patch size, or teacher/student forward topology.
- Adding finetune/classify/segment multi-layer training or changing extract's existing user-facing behavior and artifacts.
- Adding arbitrary block lists, learned layer weighting, independent predictors per teacher layer, JEM structural loss, Coordinate/ranking changes, or new segmentation decoders.
- Proving that any preset improves morphology. The operator will test after the code is implemented; this design does not include a training experiment.
- Replacing the completed 2026-12-12 multi-layer extraction plan.

## 4. Approaches considered

1. **Keep dedicated pretrain capture and add preset resolution locally.** Small initial diff, but duplicates layer-selection semantics and weakens the shared feature contract.
2. **Reuse the complete extract forward/readout abstraction directly in pretrain.** Superficially maximizes reuse, but extract's inference path does not own masked student forwarding, teacher EMA state, or the gradient contract. Forcing that lifecycle into the extractor would couple unrelated responsibilities.
3. **Share ordered layer resolution and source identity while leaving capture lifecycle and objective behavior with each owner — selected.** Reuse established complete-block paths and source ordering. Extract retains hook-based capture; pretrain captures in its explicit block loop. Both follow the same ordered-source contract without a shared capture implementation. Extract keeps its current numerical/artifact contract; pretrain retains masked inputs, teacher no-grad behavior, and task-specific target construction. This shares source semantics without turning the extractor into a trainer.

## 5. Shared selection and capture contract

### 5.1 Presets and block identity

- Presets resolve against the actual number `D` of complete transformer blocks. Natural layer numbers are one-based in prose; persisted/source paths use the existing zero-based form `blocks.<index>`.
- `last` resolves to block `D`.
- `last4` resolves to blocks `D-3, D-2, D-1, D` and requires `D >= 4`.
- `distributed4` resolves the one-based layer numbers `(k * D + 3) // 4` for `k = 1, 2, 3, 4`, converted to zero-based block paths. For every valid depth `D >= 4`, this yields four ordered blocks; depth below 4 is invalid. Examples: depth 12 -> `blocks.2, blocks.5, blocks.8, blocks.11`; depth 24 -> `blocks.5, blocks.11, blocks.17, blocks.23`.
- Preserve requested/recipe order in capture, aggregation, and metadata. Never infer `distributed4` from a saved layer count of four.
- `last4` continues to mean trailing four complete blocks; it is not a learned range and is independent of `trainable_blocks`.
- `masked-feature` and `ibot` accept the same presets: `last`, `last4`, or `distributed4`. A single-source preset reduces the target operation to one source (no mean) and requests no intermediate capture; `last4` and `distributed4` require `D >= 4`.

### 5.2 Capture behavior

- A shared resolver maps a preset to ordered complete-block paths. Each consumer captures those sources within its own forward implementation: extract uses hooks; pretrain captures in its explicit block loop. A common source-identity contract does not require a shared capture lifecycle.
- Captured values are the block outputs before the backbone's final token normalization. The shared source contract does not prescribe normalization, token removal, layer aggregation, train/eval mode, gradient context, or detachment. Each caller's capture step preserves its existing behavior and applies the processing defined by its own contract. Extraction retains its current normalization pipeline. Pretraining applies its objective-specific normalization; `ibot` with `last` must retain the current effective target without applying final norm twice.
- The caller owns its forward topology and gradient context. The pretraining path captures from its existing masked or unmasked forward as appropriate; it must not add another backbone pass solely to collect intermediates. Do not refactor extract's hook lifecycle to accommodate pretraining.
- Remove all prefix tokens (CLS and registers) only when constructing patch targets. Validate the captured token layout and patch count against the resolved grid before loss calculation.
- Use the existing backbone final norm independently on each selected block output where the target recipe specifies per-layer normalization. Do not route an already final-normalized last-layer tensor through the same norm twice.

### 5.3 Boundary with existing `extract`

- Keep `FeatureContract`, `resolve_feature_layers`, `CLSFeatureForward`, `SpatialFeatureForward`, normalization order, aggregation order, and persisted feature identities as the existing extract authority.
- Add named preset resolution and source-identity helpers only where they preserve those contracts. Sharing a resolver does not require changing extraction hooks. Explicit extraction layer paths and current defaults remain unchanged.
- Pretraining consumes ordered raw block outputs through its training-owned path; it does not request an extract artifact or invoke an inference-only feature-forward object inside the student/teacher loop.

## 6. Pretraining target recipes

### 6.1 `masked-feature`

**Selection choices:** `last` (single final block), `last4` (the existing default), and `distributed4`.

When `last` is selected, capture no intermediate block and use the teacher's
final-normalized last-block patch tokens directly as the per-source vector, i.e.
the same operation with one source instead of four; the L2 normalization,
detachment and masked-position selection below are unchanged.

For each existing teacher global view:

1. Capture the selected ordinary EMA teacher block outputs from the existing teacher forward under `no_grad`.
2. Remove every prefix token from each output.
3. Apply the teacher backbone's final token norm separately to each selected patch vector. This is token-wise; moving prefix removal or masked-row selection across this norm must preserve the same selected values.
4. Average selected patch vectors at each corresponding grid position in the resolved order.
5. L2-normalize the mean, detach it, and use it as the continuous target for the existing masked student predictor at the sampled masked positions.
6. Keep the current cosine regression, loss weighting, mask sampling, and update order.

With `last4`, retain the current source set and target operation order. The implementation must verify numerical parity against the current target path. `distributed4` changes only which four teacher block outputs contribute.

### 6.2 `ibot`

**Selection choices:** `last` (the existing default), `last4`, and `distributed4`.

- `last` retains the current target: final-normalized teacher patch tokens pass through the existing teacher iBOT head; corresponding masked student patches pass through the existing student head. The existing iBOT head begins with LayerNorm, which reduces sensitivity to a uniform scale change in the averaged teacher input; the target's direction and feature distribution can still change, so stability is not implied.
- For `last4` or `distributed4`, remove prefix tokens, apply the teacher backbone final norm to each selected patch vector, and average continuous features position-wise. The current implementation selects masked patch rows before the token-wise final norm; applying that same per-token norm before or after row selection is mathematically equivalent, so parity checks should not treat this ordering alone as a numerical difference. Feed the mean into the existing teacher iBOT head once. Feed the masked student patch tokens from the final student block into the existing student head once.
- Use the existing teacher temperature, student temperature, center, prototype count, cross-entropy, and EMA head update. Update the patch center once per successful step from the teacher logits used to construct that step's targets, following the existing update order.
- Do not average per-layer logits or probability distributions. Applying the nonlinear head before averaging defines a different target and is outside this design.
- The multi-layer target is a testable extension, not a claim that the unchanged final student head and a multi-layer teacher mean will improve or remain equally calibrated. Keep prototype/logit diagnostics and numerical guards intact.

## 7. CLI, configuration, and resume

- Propose one pretraining option, `--patch-target-preset`, with values `last`, `last4`, and `distributed4`. It applies only to `masked-feature` and `ibot`; reject it with `none` or `consistency`, and reject other unsupported mode/preset pairs before creating or overwriting output. Both objectives accept the same presets, including `last`.
- Omission resolves by objective: `masked-feature -> last4`; `ibot -> last`. Existing CLI defaults for patch objective selection are unchanged. The mode selector remains the existing `--patch-loss` option.
- On resume with the option omitted, inherit the saved selection. If a legacy record contains `patch_target_layers: 4` for masked-feature, interpret it as `last4`; a legacy iBOT record without a selection means `last`. An explicit `distributed4` request against either legacy recipe is a conflict and is rejected before checkpoint optimizer state loading or output mutation.
- **Persisted fields (artifact-contract owner approved 2026-12-14):** the old `patch_target_layers` field retains its historical meaning: `4` identifies the masked-feature four-trailing-block target; it remains `null` for iBOT, including multi-layer iBOT. It is written only for that four-trailing-block recipe and is `null` for every other selection (`last`, `distributed4`, and all iBOT recipes), so it never names a source the run did not use; a record whose marker disagrees with its preset is rejected. It is not authoritative for resolving any preset. Add `patch_target_preset` (`last`, `last4`, `distributed4`; null when inapplicable) and `patch_target_block_paths` (ordered, resolved complete-block paths; null when inapplicable) to the effective recipe. The ordered block paths are authoritative for the actual target sources; validate them against the preset and backbone depth. On legacy configs with neither new field, resolve masked-feature `4` as `last4` and iBOT as `last`. Reject partial or contradictory new metadata. Add both new fields to the patch-config read allowlist and resume-comparison set; omission on resume inherits both from the checkpoint, while explicit conflicts fail before optimizer loading or output mutation. The artifact-contract owner approved these exact additions and legacy interpretation on 2026-12-14, before implementation.
- This metadata lets updated readers distinguish the new recipes. Existing older binaries are not guaranteed to reject newer checkpoint configs and may ignore unknown keys; do not claim forward-read compatibility. The supported resume guarantee is for code that implements and validates this contract.
- Save the resolved target selection in `checkpoint["config"]` using the proposed fields above, and include those fields in `_PATCH_CONFIG_KEYS` and `_PATCH_RESUME_COMPARISON_KEYS` so resume reads and compares the recipe. Log the resolved selection in run provenance. `resolve_checkpoint_ssl_identity` is not the mechanism for this patch-target compatibility check. No additional feature table or inference checkpoint output is introduced.

## 8. Documentation and plan impact

If this design is implemented:

- Create one implementation plan for shared source resolution and the pretrain target work.
- Update the 2026-09-20 masked-pretrain design where its fixed-layer statements conflict with this approved contract; keep its historical v0.7 behavior and legacy mapping explicit.
- The shared source identity and caller-owned capture principles are approved as an amendment to the 2026-12-11 reusable training contracts (2026-12-14). Keep them there and do not restate the feature-specific formulas in that document.
- Update both English and Chinese pretrain command references and runtime-derived workflow Skill guidance for the new option. Update README only if the supported workflow navigation needs a new entry; do not duplicate option reference text.
- Do not revise the completed multi-layer extraction plan, feature artifact schemas, extract commands, downstream command manuals, or unrelated plans unless implementation review identifies a concrete contract conflict.

## 9. Acceptance criteria for the future implementation plan

The plan must cover, at minimum:

- Preset resolution at representative depths, ordered paths, small-depth rejection, unknown/malformed identities, and exact legacy behavior.
- Both new target fields are in the patch-config read allowlist and resume-comparison set. Omitted options inherit them; explicit conflicts fail before optimizer loading; legacy configs with neither field map to the preserved recipes; partial metadata is rejected.
- The resolved preset controls capability checks and capture requirements in the preflight probe, actual student/teacher validation, and ordinary teacher forward. `last4` and `distributed4` require intermediate outputs for either objective; `last` requires none, because it reads the final-normalized last-block tokens. Insufficient depth fails before output mutation. Preset selection adds no trainable parameters; optimizer-layout validation only needs to confirm that the parameter groups remain unchanged.
- Shared preset resolution and ordered source identities, while preserving extract's hook capture and pretrain's explicit block-loop capture. Verify source order, caller-owned prefix handling, one-forward behavior, and autograd connectivity when enabled.
- `masked-feature last4` parity with the current target construction, `distributed4` selected-layer target construction, and `last` single-source parity with the final-normalized last-block target, with no intermediate capture for either objective's `last`.
- `ibot last` parity with the current target construction; `last4` and `distributed4` target means pass through one existing teacher head, with center and EMA updates unchanged.
- Resume inheritance and explicit mismatch rejection before optimizer load/output mutation for new and legacy records.
- Targeted documentation/schema checks and an impact-scoped regression gate selected under the testing policy. Training efficacy experiments are deferred until after implementation, as requested.

## 10. Decisions left to implementation design

- Exact resolver/helper names and placement, keeping feature resolution independent of CLI/training orchestration. Preserve extract's hook lifecycle and pretrain's explicit block loop; share only the resolved source identities and their contract.
- The artifact-contract-approved representation of new selection fields alongside legacy `patch_target_layers`; old binaries that ignore unknown checkpoint fields are outside the forward-resume compatibility guarantee.
- Any model-depth preset validation edge cases discovered for supported timm ViTs.
- The final CLI help wording and bilingual examples, consistent with the documentation conventions.

## 11. References

- [Masked pretraining design](2026-09-20-otuformer-masked-pretrain-v070-design.md), including its fixed A+ layer-count statement that this topic proposes to supersede for new runs. The proposed preset-resolution formulas are defined in [§5.1](#51-presets-and-block-identity), not in the shared normative contract.
- [Reusable training contracts](2026-12-11-reusable-architecture-and-training-contracts-design.md).
- [Pretrain preflight contract](2026-11-04-pretrain-preflight-consistency-design.md).
- [Artifact compatibility policy](2026-12-10-artifact-and-table-contracts-design.md); concrete checkpoint and feature schemas remain with their feature-specific owners.
- [Vision feature-reading implementation](../../../src/otuformer/vision/features.py), [pretraining forward](../../../src/otuformer/vision/model.py), [patch configuration/resume resolver](../../../src/otuformer/training/patch_objective.py), and [pretrain preflight](../../../src/otuformer/training/pretrain_recipe.py).
- The completed [multi-layer extraction plan](../plans/2026-12-12-multilayer-feature-extraction.md) is existing implementation evidence, not a plan to reopen.
