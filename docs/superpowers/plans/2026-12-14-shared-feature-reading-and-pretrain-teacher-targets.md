# Shared Feature Reading and Pretrain Teacher Targets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Read the spec and this plan together.

**Goal:** Share ordered complete-block source identities for named layer presets and use them to select `masked-feature` and `ibot` teacher patch targets, keeping each caller's own capture lifecycle, one forward per view, and every historical recipe and legacy resume mapping intact.

**Architecture:** `vision/features.py` owns the pure preset→ordered-`blocks.<i>` resolver next to the existing extract layer authority. `vision/model.py` exposes ordered block capture from its single pretrain forward. `training/patch_objective.py` owns the model-free recipe resolution, legacy mapping and the depth-aware source validation; `training/pretrain_recipe.py` drives preflight; `training/pretrain_loop.py` keeps its explicit block loop and objective math. CLI parses one new option and orchestrates only.

**Tech Stack:** Existing Python >=3.11, PyTorch, timm, Typer, pytest. No new dependencies, no version-floor change, no new persisted artifact.

**Spec:** [Shared feature reading and pretrain teacher targets](../specs/2026-12-14-shared-feature-reading-and-pretrain-teacher-targets-design.md) (§5 presets, §6 recipes, §7 CLI/resume, §9 acceptance criteria).

**Status:** Draft plan awaiting operator approval and review. This planning turn commits nothing: the plan document itself stays uncommitted until the operator approves it. Implementation is not authorized by the design's approval.

## Global Constraints

- Follow the [master design §2.2/§2.3/§3](../specs/2026-03-29-otuformer-design.md), [reusable training contracts](../specs/2026-12-11-reusable-architecture-and-training-contracts-design.md) (shared feature contracts, including the 2026-12-14 block-output source-contract amendment), [artifact contracts X-07](../specs/2026-12-10-artifact-and-table-contracts-design.md#scope-and-existing-owners), [pretrain preflight contract](../specs/2026-11-04-pretrain-preflight-consistency-design.md), [testing policy](../specs/2026-11-07-development-testing-policy.md), [documentation conventions](../specs/2026-09-29-otuformer-documentation-conventions-design.md), [run logging](../specs/2026-12-10-cli-output-and-run-logging-design.md), and [workflow Skill owner](../specs/2026-09-30-otuformer-workflow-skill-design.md). Link to these owners; do not duplicate their general rules.
- Placement follows the master design §2.2/§3: the preset resolver and the block source identity are vision behavior (`vision/features.py`, next to `resolve_feature_layers`), the recipe/persistence rules are training behavior, and `cli/` only parses and orchestrates. The one new import edge is `training -> vision`, the same direction `training/patch_objective.py` already takes for `vision.model`; `vision/features.py` must import neither training nor CLI, so no cycle and no layer reversal is introduced. Core modules stay importable without the CLI.
- Presets resolve against the actual block count `D`: `last` -> `blocks.<D-1>`; `last4` -> `blocks.<D-4>` … `blocks.<D-1>`; `distributed4` -> one-based layers `(k*D+3)//4` for `k=1,2,3,4`, stored as zero-based paths. Depth 12 -> `blocks.2, blocks.5, blocks.8, blocks.11`; depth 24 -> `blocks.5, blocks.11, blocks.17, blocks.23`. `last4`/`distributed4` require `D >= 4`; `last` requires `D >= 1`.
- Preserve request order in capture, aggregation and metadata. Never infer `distributed4` from a saved four-entry layer list; `patch_target_layers: 4` is the historical four-trailing-block marker, written only for `masked-feature` + `last4` and `null` for every other selection, and it is not authoritative for preset resolution.
- `masked-feature` and `ibot` accept the same presets: `last`, `last4` or `distributed4`. `masked-feature` defaults to `last4` and `ibot` to `last`; `last4`/`distributed4` need `D >= 4`, while `last` needs none and captures no intermediate block. No preset applies to `none` or `consistency`.
- Preserve the captured value position: block output **before** the backbone final token norm. Apply `backbone.norm` per selected source only where a recipe specifies it; never route an already final-normalized tensor through the norm again.
- One backbone pass per view and branch. Extraction keeps its hook lifecycle; pretraining keeps its explicit block loop, masked student input, `no_grad` teacher, detachment and EMA/center update order. No second pass may be added to collect intermediates.
- Preset selection adds no trainable parameter and no optimizer group. `_pretrain_optimizer_groups` layout, decay partition and group order are unchanged.
- Resume: both new `config` fields go into `_PATCH_CONFIG_KEYS` and `_PATCH_RESUME_COMPARISON_KEYS`. Omitted options inherit the saved recipe; explicit conflicts and partial/contradictory metadata fail before optimizer state load and before output creation or `--overwrite` cleanup. `resolve_checkpoint_ssl_identity` is not the mechanism for this check and must not be extended for it.
- Out of scope: extract behavior/artifacts, `FeatureContract`, `resolve_feature_layers` semantics, relational/DINO objectives, augmentation pixels, image/patch size, finetune/classify/segment multi-layer training, arbitrary block lists, learned layer weighting, per-layer predictors, training-efficacy experiments.
- Local development documents are English. The pretrain command reference stays synchronized and bilingual. Historical completed plans (`2026-09-20-otuformer-masked-pretrain-v070.md`, `2026-12-12-multilayer-feature-extraction.md`) are evidence and are not rewritten; only the 2026-09-20 *design* gets a dated supersession note.
- **Task commits (operator instruction):** after execution is separately authorized, finish and verify each task, then create exactly one task-sized local Conventional Commit staging explicit paths only. Do not bundle tasks. After the final task, further revisions to completed work need operator approval before committing. No push, tag, version change, release or plan-document commit without approval. A failed or partial task is not complete and is not committed as complete.
- Gates are the named files/node IDs below. Do not run the full suite, unrelated training suites or performance measurements without separate permission. Report unrun device paths as unverified.

## Review Focus

1. Depth 4 is the boundary where `last4` and `distributed4` coincide (`blocks.0..3`); a reader must not "upgrade" them by guessing, depth 3 must fail before output mutation, and a fresh run must persist the **resolved** paths (never the depth-free pending `None`) in its run log and checkpoint. Tasks 1 and 3 test all three.
2. `last4` must be numerically identical to the historical A+ target, including the order of prefix removal, per-source final norm, positional mean and L2 normalization. Task 3 asserts target-tensor equality, not only shapes.
3. iBOT `last` must not start applying `backbone.norm` twice when the multi-layer path is added. Task 3 keeps the old target path byte-identical and asserts it.
4. A legacy checkpoint with only `patch_target_layers: 4` (or an iBOT record with none) must resume under the preserved recipe, while an explicit different preset must fail before output/log creation and optimizer restore. Task 3 covers both directions.
5. Multi-layer iBOT must feed the averaged continuous feature through **one** existing teacher head and update the patch center once per successful step; averaging logits or probabilities is a different objective. Task 3 tallies head calls and center updates.

## File and Dependency Map

| Owner | Files and responsibility |
|---|---|
| Shared preset identity | `src/otuformer/vision/features.py`: pure preset→ordered complete-block path resolver and path→index reader, placed next to `resolve_feature_layers`. No model, no CLI, no training import. |
| Ordered capture | `src/otuformer/vision/model.py`: `forward_pretrain` captures requested block indices from the existing single pass; `validate_pretrain_backbone` keeps its capability/depth role. |
| Recipe, persistence, resume | `src/otuformer/training/patch_objective.py`: preset resolution, applicability, legacy mapping, the two persisted fields, depth-aware source validation. |
| Preflight | `src/otuformer/training/pretrain_recipe.py`: probe-driven capture requirement and depth check for new and resumed runs. |
| Objective wiring | `src/otuformer/training/pretrain_loop.py`: resolved sources drive the teacher capture request, both target recipes and the saved `config`; masked/EMA/center math untouched. |
| CLI | `src/otuformer/cli/pretrain.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`: one option, explicit-source tracking, enum/applicability checks, resume-inherited set. |
| Documentation | `docs/commands/pretrain.md` + `.cn.md`, `docs/superpowers/specs/2026-09-20-otuformer-masked-pretrain-v070-design.md`, `skills/otuformer-workflow/references/workflow.md` (only where it states fixed sources), README only if navigation changes. |

Dependencies: Task 1 -> Task 2 -> Task 3 -> Task 4 -> Task 5. Execute sequentially; no concurrent writers. Later tasks may only touch their listed paths; a defect in an earlier task is reported, not silently repaired.

## Preset Resolution Reference

| Preset | Ordered paths | Minimum depth | Applies to |
|---|---|---|---|
| `last` | `blocks.<D-1>` | 1 | `masked-feature`, `ibot` (default) |
| `last4` | `blocks.<D-4>`, `blocks.<D-3>`, `blocks.<D-2>`, `blocks.<D-1>` | 4 | `masked-feature` (default), `ibot` |
| `distributed4` | `blocks.<(1*D+3)//4-1>`, `blocks.<(2*D+3)//4-1>`, `blocks.<(3*D+3)//4-1>`, `blocks.<(4*D+3)//4-1>` | 4 | `masked-feature`, `ibot` |

## Resume and Legacy Matrix

| Saved recipe | Omitted option resolves to | Explicit same preset | Explicit different preset |
|---|---|---|---|
| `masked-feature` with `patch_target_layers: 4`, no new fields | `last4` | accepted | rejected before output/optimizer (`distributed4` or `last`: either changes the target sources) |
| `ibot` (`patch_target_layers: null`), no new fields | `last` | accepted | rejected before output/optimizer (`last4`, `distributed4`) |
| New record with `patch_target_preset` **and** `patch_target_block_paths` | saved preset and saved paths | accepted | rejected before output/optimizer |
| New record with only one of the two fields, an unknown preset, or paths that contradict preset+depth | — | — | rejected as partial/contradictory metadata |
| `none` / `consistency` record | no preset | explicit option rejected as inapplicable | rejected |

For iBOT `last`, the resolved source identity is still validated: the saved path must be exactly `blocks.<D-1>`, and a record whose preset and paths disagree is rejected as contradictory even though no intermediate capture is requested. "No capture" is a capture decision, never an exemption from source validation.

Persisted additions (X-07 artifact-contract owner approved 2026-12-14): `config["patch_target_preset"]` (`"last"|"last4"|"distributed4"`, `null` when inapplicable) and `config["patch_target_block_paths"]` (ordered `blocks.<i>` list, `null` when inapplicable). `config["patch_target_layers"]` keeps its historical meaning narrowly: `4` only for `masked-feature` + `last4`, `null` for `masked-feature` `last`/`distributed4`, every iBOT recipe, and `none`/`consistency`. Both new fields are written in the same `checkpoint["config"]` dictionary of the existing single `torch.save` call, so they cannot land independently; a torn write produces an unloadable file that the existing resume reader already rejects, not a partial recipe.

## Bounded In-Repository Inventory

Repeat these bounded searches before each task and record new callers in the task notes; the index may have changed.

- `rg -n "patch_target_layers|_PATCH_CONFIG_KEYS|_PATCH_RESUME_COMPARISON_KEYS|_resolve_patch_config" src tests`
- `rg -n "return_intermediates|final_four|require_intermediates|PATCH_TARGET_LAYERS" src tests`
- `rg -n "patch-loss|masked-feature|patch target" docs/commands docs/superpowers/specs skills`

Known starting points: `patch_objective.py` resolution/keys; `pretrain_recipe.py::resolve_pretrain_settings`, `preflight_pretrain_run`, the two strict resume validators that call `_resolve_patch_config(argparse.Namespace(), resume_ckpt)` after building `expected`; `pretrain_loop.py` backbone validation block, teacher ordinary-forward block, patch-loss branches and the checkpoint `config` dict; `cli/pretrain.py` option signature, `explicit_sources`, `argparse.Namespace` construction; `cli/constraints.py::validate_patch_options` and `validate_pretrain_patch_applicability`; `cli_schema.py::_PRETRAIN_RESUME_INHERITED`.

---

## Implementation Tasks

### Task 1: Resolve named presets to ordered complete-block paths

**Files:**
- Modify: `src/otuformer/vision/features.py` (next to `resolve_feature_layers`; no behavior change to existing functions)
- Create: `tests/vision/test_block_presets.py`

**Interfaces:**
- Produces: `PATCH_BLOCK_PRESETS = ("last", "last4", "distributed4")`; `resolve_block_preset(preset: str, depth: int) -> tuple[str, ...]`; `block_indices(paths: Sequence[str]) -> tuple[int, ...]`.
- `block_indices` is a strict, order-preserving path reader only: it accepts any `blocks.<non-negative integer>` path, including non-contiguous ones, and rejects malformed or repeated paths. Preset ordering, uniqueness and depth validity belong to `resolve_block_preset`, never to `block_indices`.
- Consumes: nothing new. Must not import torch models, CLI or training modules; `depth` is a plain integer so callers stay free of a backbone probe.

- [x] **Step 1: Write the failing tests**

Add to `tests/vision/test_block_presets.py`:
- `test_preset_paths_at_representative_depths`: depth 12 gives `last` -> `("blocks.11",)`, `last4` -> `("blocks.8","blocks.9","blocks.10","blocks.11")`, `distributed4` -> `("blocks.2","blocks.5","blocks.8","blocks.11")`; depth 24 -> `distributed4 == ("blocks.5","blocks.11","blocks.17","blocks.23")`; depth 4 -> `last4 == distributed4 == ("blocks.0","blocks.1","blocks.2","blocks.3")`.
- `test_every_supported_depth_yields_four_ordered_blocks`: for `depth` in `range(4, 65)`, `distributed4` returns four strictly increasing distinct indices whose last index is `depth-1`; `last4` likewise; the two tuples are equal only at depth 4.
- `test_small_depth_and_unknown_preset_are_rejected`: depth 3 with `last4` or `distributed4` raises `ValueError` mentioning the minimum depth; depth 0/negative, a boolean depth and a non-integer depth raise; `""`, `"Last"`, `None` and `"blocks.5"` raise mentioning the accepted presets.
- `test_block_indices_parses_only_complete_block_paths`: round-trips `resolve_block_preset` output for all presets, and accepts the deliberately non-contiguous `("blocks.5", "blocks.0")` in the given order, because `distributed4` sources are non-contiguous too; rejects `"blocks"`, `"blocks.x"`, `"block.3"`, `"blocks.-1"`, `"blocks.5.1"`, a duplicate path and non-string entries. Contiguity, ordering and uniqueness of a *preset* stay `resolve_block_preset`'s job.

- [x] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/vision/test_block_presets.py`
Expected: FAIL with import errors for the missing names.

- [x] **Step 3: Implement the resolver**

In `src/otuformer/vision/features.py`, add the three names with a module docstring sentence noting these presets are the shared source identities and that capture stays with each caller. `resolve_block_preset` validates the preset name and integer depth (`isinstance(depth, bool)` rejected), applies the formulas above with integer arithmetic only, and requires `depth >= 4` for `last4`/`distributed4`. `block_indices` parses `blocks.<non-negative int>` strings strictly and returns them in the given order. Do not touch `resolve_feature_layers`, `FeatureContract`, the extraction hooks or any default.

- [x] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest -q tests/vision/test_block_presets.py tests/spatial/test_spatial_features.py`
Expected: PASS, and the unchanged spatial feature suite proves extraction behavior is untouched.

- [x] **Step 5: Commit**

```bash
git add src/otuformer/vision/features.py tests/vision/test_block_presets.py
git commit -m "feat(vision): resolve named complete-block presets"
```

### Task 2: Capture ordered pretrain blocks in the existing single forward

**Files:**
- Modify: `src/otuformer/vision/model.py` (`PretrainForward`, `forward_pretrain`)
- Modify: `src/otuformer/training/pretrain_loop.py` (teacher forward call only, preserving today's behavior)
- Test: `tests/training/test_masked_pretrain.py`

**Interfaces:**
- Produces: `OTUFormerEncoder.forward_pretrain(x, *, mask=None, mask_token=None, capture_blocks: Sequence[int] | None = None) -> PretrainForward` with `PretrainForward.captured: list[torch.Tensor] | None`, holding the requested block outputs in request order and **before** `backbone.norm`.
- Consumes: `PATCH_BLOCK_PRESETS`/`block_indices` from Task 1 only in the loop call site.
- Unchanged: `validate_pretrain_backbone(require_intermediates: bool = False)` keeps its capability and depth-4 check; `PATCH_TARGET_LAYERS` stays defined for the legacy config field and reporting imports.

- [x] **Step 1: Write the failing tests**

In `tests/training/test_masked_pretrain.py`:
- Rename `test_pretrain_forward_returns_grid_and_final_four_from_one_execution` to `test_pretrain_forward_captures_requested_blocks_in_request_order`: call `forward_pretrain(x, mask=..., mask_token=..., capture_blocks=(1, 5, 9, 11))` on a 12-block test backbone and assert `len(out.captured) == 4`, each entry's shape is `(B, prefix + patch_count, hidden)` and that the list equals the raw block outputs recorded by a forward-hook spy on `backbone.blocks[1,5,9,11]`. Assert `capture_blocks=(0,)` returns one entry and `capture_blocks=None` returns `None`.
- `test_pretrain_capture_rejects_unordered_or_out_of_range_blocks`: descending, duplicated, negative and `>= depth` indices, boolean entries and a non-sequence raise `ValueError` naming the depth; the error is raised before any forward (spy on `patch_embed` sees no call).
- `test_pretrain_capture_keeps_autograd_and_reads_masked_input`: with a gradient-enabled encoder, `out.captured[-1].requires_grad` is true and a scalar sum of it backpropagates nonzero gradients to `backbone.blocks[<last captured>]`; with a mask and mask token, the captured last block differs from an unmasked capture while `out.tokens` shapes stay equal.
- `test_pretrain_capture_runs_each_block_once`: a counting wrapper around every block proves each block executes exactly once per `forward_pretrain` call.
- Update the existing `forward_pretrain` spy in the same file (`spy_forward`, currently accepting and forwarding `return_intermediates` around line 1198) together with every assertion that reads its recorded `intermediates` value: it must accept and record `capture_blocks`, otherwise the planned loop change fails with an unexpected keyword argument in a test this task already stages. Leave the `validate_pretrain_backbone` spies in `tests/training/test_masked_pretrain.py` and `tests/cli/test_cli_smoke.py` unchanged, since that signature does not change.

- [x] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/training/test_masked_pretrain.py -k "capture or captures"`
Expected: FAIL on the missing `capture_blocks` keyword and `captured` field.

- [x] **Step 3: Implement ordered capture**

In `src/otuformer/vision/model.py`: replace `final_four` with `captured`, replace the `return_intermediates` flag with `capture_blocks`, validate the request (strictly increasing integers inside `[0, len(backbone.blocks))`, rejecting booleans) before the patch embedding runs, and append `tokens` inside the existing block loop when `index` is requested. Keep the final `backbone.norm`, `projector` and return shape untouched. Update the docstring to say capture happens before the final norm and that the caller owns detachment, prefix removal and aggregation.

In `src/otuformer/training/pretrain_loop.py`, the teacher ordinary forward passes `capture_blocks=block_indices(resolve_block_preset("last4", depth))` when `patch_mode == "masked-feature"` and `None` otherwise, and renames `teacher_final_four` to `teacher_blocks`. This preserves the current sources exactly; the resolved-preset wiring is Task 3.

- [x] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest -q tests/training/test_masked_pretrain.py`
Expected: PASS (including the unchanged masked-feature target tests, which prove parity with the historical capture set).

- [x] **Step 5: Commit**

```bash
git add src/otuformer/vision/model.py src/otuformer/training/pretrain_loop.py tests/training/test_masked_pretrain.py
git commit -m "refactor(vision): capture ordered pretrain blocks in one forward"
```

### Task 3: Select teacher patch targets with the resolved preset

**Files:**
- Modify: `src/otuformer/training/patch_objective.py`, `src/otuformer/training/pretrain_recipe.py`, `src/otuformer/training/pretrain_loop.py`, `src/otuformer/cli/pretrain.py`, `src/otuformer/cli/constraints.py`, `src/otuformer/cli_schema.py`
- Create: `tests/training/test_patch_target_presets.py`
- Test: `tests/training/test_masked_pretrain.py` (new resume/save nodes), `tests/cli/test_cli_smoke.py` (one new node)

**Interfaces:**
- Produces: `PATCH_TARGET_PRESETS` (re-export of `PATCH_BLOCK_PRESETS`) and `resolve_patch_target_sources(patch_config: Mapping[str, object], *, depth: int) -> tuple[str, ...]` in `patch_objective.py`; the function validates mode applicability, resolves the preset with `resolve_block_preset`, and rejects any saved paths that do not equal the resolution. It runs for **every** applicable preset, including iBOT `last`: resolving and validating the source identity is separate from deciding whether intermediate blocks must be captured.
- Produces: `_resolve_patch_config(args, checkpoint, *, depth: int | None = None)`; the effective dict gains `patch_target_preset` and `patch_target_block_paths`. Both names join `_PATCH_CONFIG_KEYS` and `_PATCH_RESUME_COMPARISON_KEYS`.
- Two resolution stages are named explicitly and must not be confused: the depth-free result from `_resolve_patch_config` is a **pending** recipe whose `patch_target_block_paths` is `None` on a fresh run and never persisted; the **authoritative** paths are what `resolve_patch_target_sources` returns once the depth is known, and those are what the run log, saved `args` and `checkpoint["config"]` carry. On resume the depth-free stage inherits the saved paths, and the depth-aware stage re-derives and compares them.
- Produces: CLI `--patch-target-preset` (`last|last4|distributed4`, default omitted) with `args.patch_target_preset` / `args.patch_target_preset_explicit`; `validate_patch_options(patch_loss, masking_strategy, ibot_prototypes, patch_target_preset=None)`; `"patch_target_preset"` in `_PRETRAIN_RESUME_INHERITED`.
- Consumes: Task 1 resolver, Task 2 `capture_blocks`/`captured`.

**Blocked by (satisfied 2026-12-14):** the X-07 artifact-contract owner's approval of the exact two field names, their values and the legacy interpretation. That approval was given on 2026-12-14 and is recorded in the design of record (`7468d40`); at planning time no runtime or test commit was to exist before it.

- [x] **Step 0: Confirm the format approval**

Confirm that the artifact-contract owner approved `patch_target_preset` and `patch_target_block_paths` for `checkpoint["config"]` plus the legacy interpretation in the Resume and Legacy Matrix. Record the approval in this task's notes. If it is missing, stop here and report; do not implement a partial or alternative persisted shape.

- [x] **Step 1: Write the failing tests**

`tests/training/test_patch_target_presets.py`:
- `test_preset_defaults_and_applicability_by_mode`: new-run resolution defaults to `last4` for `masked-feature` and `last` for `ibot`; at the depth-free stage `patch_target_block_paths` is `None` (documented as pending), and after `resolve_patch_target_sources` it is the resolved non-`None` tuple; `masked-feature` + explicit `last` resolves to one source (no mean, no capture); any preset with `none`/`consistency` fails when explicit and stays `None` otherwise; unknown values fail; all failures come from resolution, before any output path exists.
- `test_pending_then_authoritative_resolution_stages`: the pending depth-free dict is not what reaches the checkpoint — spy on the loop's saved `config` and assert it equals `resolve_patch_target_sources(patch_config, depth=depth)`; a fresh run never persists `patch_target_block_paths=None` for `masked-feature`/`ibot`.
- `test_resolve_patch_target_sources_matches_preset_and_depth`: depth 12/24 examples from the reference table; depth 3 with `last4` or `distributed4` raises; a `last` iBOT config resolves to one path; malformed `patch_target_block_paths` and paths contradicting the preset raise. Also assert both new names are present in `_PATCH_CONFIG_KEYS` and `_PATCH_RESUME_COMPARISON_KEYS`, so the read allowlist and the resume comparison cannot drift apart.
- `test_legacy_records_map_to_preserved_recipes`: a `config` with `patch_loss="masked-feature"`, `patch_target_layers=4` and neither new field resolves to `last4`; an `ibot` record with `patch_target_layers=None` resolves to `last`; explicit `last4`/`distributed4` against the iBOT legacy record and explicit `distributed4` against the masked-feature one raise, matching `"Cannot resume"`; explicit `last4` against the masked-feature legacy record is accepted.
- `test_partial_or_contradictory_metadata_is_rejected`: preset without paths, paths without preset, unknown preset string, wrong path cardinality, a `masked-feature` record without the new fields whose `patch_target_layers` is not `4`, a new-format record whose marker disagrees with its preset (both directions), and (with `depth=12`) `last4` paths saved as `blocks.0..3` all raise; `_resolve_patch_config` must not fall back to a default for present-but-broken metadata.
- `test_preset_conflict_on_resume_fails_before_optimizer_and_output`: build a tiny masked-feature checkpoint, then resume with `--patch-target-preset distributed4`; assert the output directory sentinel file is untouched, no optimizer state was loaded (spy on `load_state_dict`) and the error names the field; also assert omitting the option resumes and re-saves `last4`.
- `test_resolved_preset_and_paths_are_saved_in_checkpoint_config`: after one tiny run, `config["patch_target_preset"]` and `config["patch_target_block_paths"]` equal `resolve_patch_target_sources` for that depth (`last4` -> the four trailing paths, non-`None`) while `config["patch_target_layers"]` is `4` for this `last4` run and `null` for iBOT multi-layer. The same values appear in the run log's patch-config line. Both fields are read from the one `checkpoint["config"]` dict, so this test also proves they share the single `torch.save` write; no separate partial-write test is added.
- `test_masked_feature_last4_target_matches_historical_recipe`: on a tiny backbone, the target for `last4` equals, elementwise and exactly, an independently computed historical target (prefix strip -> per-source `backbone.norm` -> positional mean -> L2 normalize) and the loss/params after one step are unchanged versus the pre-change recipe.
- `test_masked_feature_distributed4_target_uses_selected_blocks`: same computation from the `distributed4` sources only, proving the target changes when the preset changes and that the selected block count stays four.
- `test_ibot_last4_and_distributed4_mean_passes_one_teacher_head`: with a 12-block backbone and `last4`/`distributed4`, the teacher head is called once per global view, the center is updated once per successful step, and the teacher logits equal `teacher_ibot_head(mean(per-source final-normed selected patch rows))`; averaging logits would differ, so assert the computed mean path explicitly.
- `test_ibot_last_validates_source_identity_without_capture`: iBOT `last` requests no intermediate capture (`forward_pretrain` called with `capture_blocks=None`), applies the final norm exactly once and reproduces the pre-change target and loss; independently, its resolved path must be exactly `blocks.<D-1>`, and a checkpoint claiming `last` with different saved paths (or `last` metadata beside `distributed4` paths) is rejected as contradictory.
- `test_masked_feature_last_uses_one_source_without_capture`: `masked-feature` + `last` requests no intermediate capture, and its target equals the final-normalized last-block patch rows at the masked positions (one source, so no mean); the saved paths are `["blocks.<D-1>"]` while `patch_target_layers` keeps the historical `4`.
- `test_preset_adds_no_trainable_parameters_or_optimizer_groups`: optimizer group names, order, parameter IDs and counts are identical for `last4`, `distributed4` and `last`.
- `test_preflight_drives_capture_requirement_and_depth_check`: spy on `validate_pretrain_backbone` and assert `require_intermediates` is `True` for `last4`/`distributed4` on either objective, `False` for `last` on either objective and for `none`/`consistency`; a 3-block backbone with `distributed4` fails during preflight with the output directory untouched.

`tests/training/test_masked_pretrain.py`: add `test_checkpoint_config_records_and_inherits_patch_target_preset` covering omitted-on-resume inheritance and the explicit-conflict rejection at the checkpoint-config level.

`tests/cli/test_cli_smoke.py`: add `test_pretrain_patch_target_preset_is_recorded_and_mode_checked` asserting the option reaches `args` with explicitness, is recorded in the saved `config`, and is rejected for `--patch-loss consistency`.

- [x] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/training/test_patch_target_presets.py tests/cli/test_cli_smoke.py -k "patch_target or preset"`
Expected: FAIL on the unknown option and missing resolution keys.

- [x] **Step 3: Implement recipe resolution and legacy mapping**

In `src/otuformer/training/patch_objective.py`:
- Re-export `PATCH_TARGET_PRESETS` from `otuformer.vision.features` and add `resolve_patch_target_sources`.
- Add the preset to `_resolve_new_patch_config` with the mode applicability and defaults above; write `patch_target_layers` as `4` only for `masked-feature` + `last4` and `null` otherwise (the field must never name a recipe the run did not execute), and set the **pending** `patch_target_block_paths=None`, which must never reach a checkpoint: the loop replaces it with the resolved tuple before saving.
- Add a private resolver used by both new and resumed paths that returns `(preset, paths)` under the rules of the Resume and Legacy Matrix, raising on partial or contradictory metadata.
- `_resolve_resumed_patch_config` gains the two merged values (explicit request wins, otherwise inherit/legacy) and passes `depth` through so a known depth resolves the paths for a real comparison; add both keys to `_PATCH_CONFIG_KEYS` and `_PATCH_RESUME_COMPARISON_KEYS`; `_resolve_legacy_patch_config` returns `None`/`None` for both.
- In `src/otuformer/training/pretrain_recipe.py`, pass `depth=len(expected.backbone.blocks)` at both strict resume `_resolve_patch_config(argparse.Namespace(), resume_ckpt)` sites; leave `resolve_pretrain_settings` depth-free.

- [x] **Step 4: Run the resolution tests**

Run: `python -m pytest -q tests/training/test_patch_target_presets.py`
Expected: the resolution/legacy/partial-metadata nodes pass; the objective and preflight nodes still fail.

- [x] **Step 5: Implement preflight and objective wiring**

- `pretrain_recipe.py::preflight_pretrain_run`: compute the preset-driven `require_intermediates`, then call `resolve_patch_target_sources(settings.patch_config, depth=len(probe.backbone.blocks))` for `masked-feature`/`ibot` before the existing early return.
- The strict resume validator uses the same preset-driven `require_intermediates` and the same depth-aware source validation.
- `pretrain_loop.py`: resolve `target_paths`/`target_blocks` once from `patch_config` and the student depth and validate them for every applicable preset, including iBOT `last` (where the resolved path must be `blocks.<D-1>` and the final-token target is used). Derive the capture request separately: `capture_blocks = target_blocks` for `masked-feature`, for iBOT only when the preset is not `last`, otherwise `None`. Use the preset-derived expression for the backbone validation block, pass `capture_blocks` to the ordinary teacher forward, and merge the resolved `patch_target_block_paths` into the local `patch_config` before the existing `log_block("Patch config", …)` provenance line and before the checkpoint `config` dict is built, so the run log, saved `args` and `checkpoint["config"]` agree and no pending `None` is ever persisted.
- `masked-feature`: iterate the captured sources with the existing per-source final norm, masked-row gather, positional mean, L2 normalize and detach. `ibot` multi-layer: per-source final norm, masked-row gather, positional mean, then **one** teacher head call and the existing loss/temperature/center/EMA sequence; `ibot last` keeps the existing final-token path.
- Add a layout guard that every captured tensor has `prefix + patch_count` token columns for the resolved grid, raising before loss computation.

- [x] **Step 6: Implement the CLI surface**

Add the Typer option (`rich_help_panel` matching the patch-objective options, help naming the three values, the per-objective defaults and that it applies only to `masked-feature`/`ibot`), thread it through `explicit_sources`, the `argparse.Namespace`, and `_validate_patch_options`/`constraints.validate_patch_options` plus the schema-path applicability mirror. Add `"patch_target_preset"` to `_PRETRAIN_RESUME_INHERITED`.

- [x] **Step 7: Run the task gate**

Run: `python -m pytest -q tests/training/test_patch_target_presets.py tests/training/test_masked_pretrain.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py`
Expected: PASS. Do not run `tests/docs/` here; Task 4 closes the documentation gate. Record the resolved device (CPU expected) and any skipped accelerator path. Also assert the import direction of the master design §2.2: `vision/features.py` imports neither `training` nor `cli`, `training/patch_objective.py` gains only `vision.features`, and no `utils -> domain` or cycle edge was added (AST import check in the new test module plus a fresh-process core import).

- [x] **Step 8: Commit**

```bash
git add src/otuformer/training/patch_objective.py src/otuformer/training/pretrain_recipe.py src/otuformer/training/pretrain_loop.py src/otuformer/cli/pretrain.py src/otuformer/cli/constraints.py src/otuformer/cli_schema.py tests/training/test_patch_target_presets.py tests/training/test_masked_pretrain.py tests/cli/test_cli_smoke.py
git commit -m "feat(pretrain): select ordered teacher blocks for patch targets"
```

### Task 4: Document the preset and close the documentation gate

**Files:**
- Modify: `docs/commands/pretrain.md`, `docs/commands/pretrain.cn.md`
- Modify: `docs/superpowers/specs/2026-09-20-otuformer-masked-pretrain-v070-design.md` (dated supersession note only; historical v0.7 behavior and the legacy mapping stay explicit)
- Modify: `skills/otuformer-workflow/references/workflow.md` only where it states fixed patch-target sources; `README.md`/`README.cn.md` only if supported-workflow navigation needs a new entry (expected: none)
- Test: `tests/docs/test_docs.py`, `tests/docs/test_workflow_skill.py`, `tests/cli/test_cli_schema.py`

**Interfaces:** Existing documentation contracts and the runtime schema exporter (`python skills/otuformer-workflow/scripts/export_cli_schema.py --source-root . --command 'pretrain'`). No runtime change.

- [x] **Step 1: Write the failing documentation assertions**

Add `tests/docs/test_docs.py::test_pretrain_documents_patch_target_preset`: both languages document the option, all three values, the per-objective defaults, that both objectives accept `last` (single source, no intermediate capture), the legacy resume mapping (`patch_target_layers: 4` -> `last4`, iBOT -> `last`) and the explicit-conflict rejection, and the pair stays structurally consistent with the existing bilingual checks.

- [x] **Step 2: Run it to verify it fails**

Run: `python -m pytest -q tests/docs/test_docs.py::test_pretrain_documents_patch_target_preset tests/docs/test_docs.py::test_command_doc_covers_every_cli_option`
Expected: FAIL on the missing option record and the missing statements.

- [x] **Step 3: Update the documentation**

Add the option to the parameter records and the patch-objective discussion in both command references (replace the "final four block outputs" wording at the `masked-feature`/iBOT paragraphs with the preset description and the new-run default), add a dated supersession note in the 2026-09-20 design's A+ target-depth and iBOT sections pointing to the approved 2026-12-14 design while keeping the v0.7 history and legacy mapping, and touch the workflow Skill reference only where it makes a now-false fixed-source claim. Do not restate the shared contract or the resolver formulas in the command references, and do not edit the 2026-12-12 extraction plan or the 2026-12-14 design.

- [x] **Step 4: Run the documentation gate**

Run: `python -m pytest -q tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/cli/test_cli_schema.py`
Expected: PASS, including option coverage, bilingual parity, links and the exporter/runtime agreement.

- [x] **Step 5: Commit**

```bash
git add docs/commands/pretrain.md docs/commands/pretrain.cn.md docs/superpowers/specs/2026-09-20-otuformer-masked-pretrain-v070-design.md skills/otuformer-workflow/references/workflow.md tests/docs/test_docs.py
git commit -m "docs(pretrain): document patch target presets"
```

### Task 5: Integrated acceptance and evidence record

**Files:**
- Create: `tests/training/test_patch_target_presets_acceptance.py`
- No runtime or documentation change; the plan's checkbox/evidence record is updated in the working tree but committed only after operator approval.

**Interfaces:** Only the contracts delivered by Tasks 1–4: the resolver, `capture_blocks`/`captured`, `resolve_patch_target_sources`, the CLI option and the persisted fields.

- [x] **Step 1: Write the acceptance tests**

- `test_last4_default_matches_historical_recipe_end_to_end`: a tiny masked pretrain run pinned to `device="cpu"`, because its assertions are exact target-tensor, loss and post-step parameter parity; the testing policy keeps exact numerical comparisons explicitly on CPU, so the reason sits next to the device setting. It produces the same target tensors, patch loss and post-step parameters as an explicit reproduction of the historical A+ recipe.
- `test_distributed4_resume_matches_uninterrupted`: two epochs with `--patch-target-preset distributed4`, interrupted at the epoch boundary and resumed with the option omitted; also `device="cpu"` for exact replay (identical mask sequence, next-step parameters and loss versus the uninterrupted reference), and an explicit conflicting preset is still rejected. Assert the saved `patch_target_preset`/`patch_target_block_paths` in both runs.
- `test_multilayer_ibot_updates_center_once_per_step`: an ordinary tiny iBOT training integration run uses `device="auto"` per the testing policy's CUDA→MPS→CPU resolver. Assert the teacher head is called once per view, the center advances once per successful step, teacher EMA and prototype diagnostics stay finite (device-local expected tensors and documented tolerances, not CPU-exact equality), and `config["patch_target_layers"]` remains `None` while the new fields are set.

- [x] **Step 2: Run the acceptance tests**

Run: `python -m pytest -q tests/training/test_patch_target_presets_acceptance.py`
Expected: PASS with the `auto` node on the resolved backend (record it, plus any justified tolerance; if the available backend is CPU-only, say so) and the two exact-replay nodes on CPU. A CPU pass does not certify the accelerator path. A genuine failure is an integration finding: leave the task incomplete, isolate it, and obtain approval before committing a correction to a completed task.

- [x] **Step 3: Final scoped evidence**

Run: `python -m pytest -q tests/vision/test_block_presets.py tests/training/test_patch_target_presets.py tests/training/test_masked_pretrain.py tests/training/test_patch_target_presets_acceptance.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/spatial/test_spatial_features.py` and `git diff --check`.
Expected: PASS, clean whitespace; record the exact invocation, device, skips and hardware limits. Confirm no `utils -> domain`, `training -> downstream` or CLI import was introduced into `vision/` or `training/patch_objective.py`.

- [x] **Step 4: Commit the acceptance tests**

```bash
git add tests/training/test_patch_target_presets_acceptance.py
git commit -m "test(training): cover shared block presets and patch targets"
```

- [x] **Step 5: Present the candidate to the operator (no commit)**

Report the five commits, the resolved source table, the persisted fields, the gates actually run and the unverified paths (CUDA/MPS, external readers of the new checkpoint fields, training efficacy). Leave the plan's checkboxes and the 2026-12-14 design's status untouched until the operator accepts; any later revision of a completed task, and any commit of this plan document, needs explicit approval.

## Coverage and Execution Handoff

| Spec requirement | Owning tasks |
|---|---|
| §5.1 presets, formulas, ordering, small-depth rejection | Task 1; Task 3 (depth-aware use) |
| §5.2 capture before final norm, one forward, caller-owned prefix/gradient/detach | Task 2; Task 3 (prefix removal in targets, no second pass) |
| §5.3 extract contracts untouched | Task 1 (no changes to extract owners; spatial suite gate) |
| §6.1 masked-feature `last`/`last4`/`distributed4` recipes | Task 3 (parity, single-source and selected-source tests), Task 5 |
| §6.2 iBOT `last`/`last4`/`distributed4` recipes, one head, center/EMA unchanged | Task 3, Task 5 |
| §7 CLI option, validation, defaults, legacy resume, persisted fields | Task 3 |
| §7 run provenance and `checkpoint["config"]` | Task 3 |
| §8 command references, masked-pretrain design note, Skill guidance | Task 4 |
| §9 acceptance criteria list | Tasks 1–5 (test names above) |
| §10 implementation choices (names/placement, capture ownership) | Task 1/2 interfaces, Global Constraints |

Before execution: the operator reviews this plan, authorizes implementation scope, and confirms native or delegated execution. The X-07 persisted-field additions were approved on 2026-12-14 (Task 3's blocking prerequisite, recorded in the design and in the execution record below). The per-task commit policy then applies: one local Conventional Commit per completed and verified task, explicit paths only, no push/tag/version/release. This planning turn authorizes no code change and no commit.


---

## Execution record (local, 2026-12-14)

Executed natively in task order; one local commit per task. No push, tag, version change or release. The operator separately approved Task 3's X-07 persisted fields on 2026-12-14 (after this record first asserted the instruction implied it): the design now records that approval, and the code was not reverted. The operator also requested, on 2026-12-14, that `masked-feature` accept the `last` preset like `ibot`; the design was amended first (§5.1/§6.1/§7/§9) and the feature implemented afterwards.

| Task | Commit | Message |
|---|---|---|
| plan | `e6eb262` | `docs(plan): add shared feature reading and pretrain teacher target plan` |
| 1 | `f9ef7cc` | `feat(vision): resolve named complete-block presets` |
| 2 | `cd5ac3a` | `refactor(vision): capture ordered pretrain blocks in one forward` |
| 3 | `bec3865` | `feat(pretrain): select ordered teacher blocks for patch targets` |
| 4 | `64ada1d` | `docs(pretrain): document patch target presets` |
| 5 | `17af186` | `test(training): cover shared block presets and patch targets` |
| review fix | `79a01c1` | `fix(pretrain): reject partial patch target metadata on resume` |
| scope amendment | `1fc6586` | `feat(pretrain): allow the last preset for masked-feature` |
| X-07 record | `7468d40` | `docs(spec): record artifact-contract approval for the patch target fields` |
| design consistency | `0572dcf` | `docs(spec): align cli and acceptance sections with the last preset` |

Deviations from the plan text, recorded rather than silently absorbed:

- `PATCH_TARGET_PRESETS` is defined once in `constants.py` (the CLI schema owner imports `constants`, and pulling `vision.features`/torch into that light path was undesirable); `vision.features.PATCH_BLOCK_PRESETS` is an alias of the same tuple.
- The run-level tests for Task 3 live in `tests/training/test_masked_pretrain.py` (its tiny-run harness) instead of the new module, because the testing policy forbids importing helpers from another `test_*.py` and moving that harness was out of scope. `tests/training/test_patch_target_presets.py` holds the model-free resolution tests plus the import-direction check; the new acceptance module builds its own harness for the same reason.
- Task 5's iBOT integration node runs on CPU with the reason next to the device setting: the run's local-crop geometry needs the antialiased bicubic backward, unimplemented on MPS (the testing policy's documented CPU exception).
- A depth-5 backbone happens to resolve `last4` and `distributed4` to the same four blocks; only depth 4 and 5 coincide, so the tests assert the formulas rather than assuming divergence.

Verification actually run (device: CPU; one full-suite run was not requested):

- `python -m pytest -q tests/vision/test_block_presets.py tests/training/test_patch_target_presets.py tests/training/test_masked_pretrain.py tests/training/test_patch_target_presets_acceptance.py tests/cli/test_cli_smoke.py tests/cli/test_cli_schema.py tests/docs/test_docs.py tests/docs/test_workflow_skill.py tests/spatial/test_spatial_features.py` -> 648 passed.
- Intermediate gates: 35 passed (Task 1), 198 passed (Task 2), 640 passed (Task 3 subset), 81 doc/skill checks plus 46 schema/example checks (Task 4).
- `git diff --check` clean.

Not verified: CUDA/MPS execution (the CPU-only exception above), real-data training efficacy, external readers of the two new checkpoint config fields, and any claim that a preset improves morphology. This record and the checkboxes were not committed; committing them needs operator approval.

Review rounds after the first candidate:

1. Round 1 findings: (a) metadata presence was inferred from values, so a record with both new keys explicitly `null` fell back to the legacy recipe, and a record carrying target metadata without `patch_loss` was silently dropped — fixed in `79a01c1` by key-presence parsing plus two regression tests and a legacy fixture that strips both keys; (b) the X-07 approval was not evidenced — escalated to the operator, who approved on 2026-12-14; the approval is now recorded in the design (`7468d40`).
2. Round 2: the reviewer asked for the amended design's §7/§9 to match the operator's `masked-feature last` amendment — fixed in `0572dcf` (CLI section permits `last`; capture requirement now follows the preset, not the objective; §9 names the single-source parity case). This plan's text was aligned in the same turn (constraints, preset table, legacy matrix, Task 3/4 test lists, coverage table).
3. Pending: the whole-branch verdict after `0572dcf` and this record. This record and the checkboxes above remain uncommitted until the operator approves committing them.

### Operator-found defect after the first candidate (2026-12-14)

The operator ran a real `pretrain --patch-loss masked-feature --patch-target-preset last` and `Patch config` showed `"patch_target_layers": 4` while iBOT showed `null`. The cause was this plan's own instruction to "keep `patch_target_layers` exactly as today", i.e. write `4` for every `masked-feature` run regardless of the resolved preset; the field then named the four-trailing-block recipe for a single-source run. The governing rule is the training contracts' requirement that a persisted resolved value describe what actually ran, plus this design's §7 definition of the marker's meaning.

Fix in `f3cd5e5` (`fix(pretrain): record the historical layer marker only for last4`): the marker is `4` only for `masked-feature` + `last4` and `null` for `masked-feature` `last`/`distributed4`, all iBOT recipes and `none`/`consistency`; resume cross-checks the marker against the saved preset and rejects either mismatch before optimizer load/output mutation; structural tests, run tests, acceptance, both command references, design §7 and the docs assertion were updated. Reviewer verdict: LGTM with no findings, including the depth-4 case where `distributed4` shares `last4`'s paths but records `distributed4`/`null`/`blocks.0..3`.

Same-defect scan (patch fields written into `checkpoint["config"]` plus the pretrain config assembly): `patch_target_layers` was the only field whose value was decided by the objective rather than the resolved recipe; no other field claimed a recipe the run did not use.

Final verification after `f3cd5e5` (CPU): the ten impacted files -> 766 passed; reviewer's focused rerun -> 223 passed; `git diff --check` clean. Still not verified: CUDA/MPS execution, real-data efficacy, external readers of the new fields.
