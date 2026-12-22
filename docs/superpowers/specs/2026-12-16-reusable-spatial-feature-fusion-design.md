# Reusable Spatial Feature Fusion

Date: 2026-12-16

**Status: Approved design and Gate A on 2026-12-16; implementation present in the working tree after operator execution authorization.** The single unversioned current segmentation model/snapshot structure supersedes the earlier numbered interpretation; renewed reviewer audit reached LGTM in round 2/5. The operator approved Gate A after that audit, including the remaining provenance/cache/spatial decisions. There is one current schema per artifact kind, no version dispatch or historical compatibility. This revision aligns the spatial-product references with the current unversioned spatial contract. Runtime implementation and verification evidence are recorded in the implementation plan; reviewer LGTM round 3/5 was reached after closing optimizer-state validation findings; operator authorized the delivery commit and GitHub push on 2026-12-16. No release, tag, project version change, real-data benchmark or scientific comparison was performed.

Implementation evidence (2026-12-16): reusable fusion recipes/components, task-head assembly, multi-source feature transport, current-format model/snapshot validation, optimizer/best-state pairing, CLI options, prediction/TTA/recovery binding and bilingual documentation are implemented. Related focused gate: 225 passed in 53.04s (fusion vision/format/model/multilayer/training/CLI, segment help, docs/workflow/CLI-schema tests); prior impacted gate `tests/vision tests/spatial tests/downstream/segment`: 1210 passed, 3 skipped in 577.80s on CPU (`torch 2.12.1`, `numpy 2.4.6`, CUDA unavailable). Per operator instruction the full suite was not completed. Tiny controlled CPU (1 thread, batch 1, 8x8 source grid, 20 warm iterations) measurements: `single-stage` concat output width 768, 0 fusion parameters, 0.009 ms fusion / 0.633 ms model; weighted sum width 192, 4 parameters, 0.019 / 0.627 ms; `same-grid` width 64, 270,976 parameters, 0.337 / 0.929 ms; `multi-scale` width 64, output grid 32x32, 270,976 parameters, 1.006 / 1.567 ms. These are tiny CPU engineering checks, not hardware/full-data benchmarks or evidence of scientific superiority.

**2026-12-22 amendment status:** The operator approved the direction for shared multi-level spatial output, with detection as its first consumer. The amendment below is design-only: no multi-level API, detection workflow, model-format change or implementation is authorized by this record. The earlier A/B/C implementation evidence does not verify this extension.

## 1. Intent and scope

Implement all three spatial fusion candidates from the [dense morphology discussion, §7.4](../../../ref/morphotu-dense_morphology-20261019.md): A single-stage aggregation, B same-grid progressive fusion, and C lightweight multi-scale progressive fusion. The operator will compare their scientific performance later. A favorable benchmark is not a prerequisite for implementing B or C, and implementation tests must not be presented as evidence of morphological benefit.

Provide reusable model components with complete integration into `downstream segment semantic train` and `semantic predict`, including validation, best selection, caching, checkpointing and resume. Preserve existing default command behavior and numerical recipe; this does not promise old artifact readability.

Non-goals: JEM; changing pretraining objectives or global finetune/classify behavior; extending `segment discover`; new detection/keypoint/matching workflows; raw-image branches; patch-embedding sources; external upsamplers; heterogeneous-width or heterogeneous-grid backbone inputs; arbitrary backbone unfreezing; a generic trainer framework. Reusable implementation does not imply reusable fitted weights or automatic support by every task.

Authority remains with the [master design](2026-03-29-otuformer-design.md), [shared training contracts](2026-12-11-reusable-architecture-and-training-contracts-design.md), [spatial feature design](2026-11-12-spatial-geometry-features-design.md), [segmentation design](2026-12-04-downstream-segmentation-design.md), and artifact/testing/documentation owners referenced there. This document defines the new fusion behavior rather than duplicating their general policies.

## 2. Approaches and agreed choices

The operator selected delivery of A, B and C, rather than delivering only A or making implementation conditional on comparative experiments.

- A combines selected layers once, then uses a task head. It supplies the low-cost reference, including fixed mean/concat and learned weighted sum.
- B projects layers separately and progressively fuses them at the original patch resolution. Its nonlinear local refinement differs from a linear sum of projections.
- C reorganizes same-grid block features onto declared scales and progressively fuses from coarse to fine. These constructed scales are not native backbone resolutions and do not establish newly encoded image detail.

Use a separate `--feature-fusion` option rather than encoding A/B/C as segmentation head architectures. Put reusable fusion components in `vision/`; segmentation owns assembly, supervision, task heads and lifecycle. Do not hide reusable fusion inside the segmentation decoder or create a new convenience package.

The operator approved arbitrary selections of at least two layers for B/C, four-layer presets, bounded C scales, explicit output geometry, lightweight residual convolutional stages, width 64 for segmentation, and compatibility with both existing task-head choices.

## 3. Inputs, layer selection and identity

A fusion input consists of ordered complete-block patch features plus the existing spatial contract: source identities, branch/checkpoint identity, preprocessing and normalization, patch grid, coordinate frame and valid support. Prefix tokens never enter spatial fusion. Inputs have equal channel widths and the same original grid and coordinate frame. Reject unsupported or mismatched inputs before training or output mutation.

- Extend `--feature-layers` to accept ordered multiple complete-block sources using the existing selector syntax.
- Add `--feature-layer-preset` with the same supported preset meanings and resolver as global feature reading: `last`, `last4`, and `distributed4`. Explicit layers and a preset are mutually exclusive.
- Resolve against actual backbone depth. Persist concrete ordered source paths plus the canonical preset name when a preset was selected (null for explicit selection). Follow the existing resolver's depth validation and rounding rules. As in global readout, `last4` and `distributed4` remain distinct requested identities even at depth four, where their resolved paths coincide; do not collapse preset or explicit-selection identity merely because paths match.
- Preserve supplied source order in feature identity and concatenation. B/C derive a separate deterministic deepest-to-shallowest execution mapping from block indices; record it rather than silently changing input identity. Reject duplicates.
- For new training, omitted selectors canonicalize to `source_preset="last"`, identical to explicit `--feature-layer-preset last`. Explicit `--feature-layers blocks.<last>` records `source_preset=null` plus that resolved path, so its requested identity remains distinct despite equal tensors. Prediction and resume inherit the fitted model's selector identity when selectors are omitted; explicit conflicts fail.
- Historical segmentation models/snapshots are rejected by format before identity matching. Do not map a historical `feature.layer` into the new identity or infer missing metadata. Resume and prediction apply inheritance only to supported current-format artifacts.
- Reuse existing capture/normalization/aggregation behavior where semantics match; do not route spatial features through CLS-specific pooling machinery.

Retain only segmentation's existing `--feature-norm` control, applied per source before fusion. Do not add spatial extraction's L2 or normalization-order CLI controls in this topic. New model feature identities explicitly record `norm`, `l2=false`, `norm_order=per-layer` and `l2_order=per-layer`. Validate these fields against explicit spatial products; reject products with L2 enabled or either order other than `per-layer`, even when their width and selected blocks match. The spatial contract parser validates only the one current unversioned structure in `vision/features.py`: it supplies no historical defaults, rejects missing/unknown/versioned fields, and never guesses values for old formats; rejected products must be re-extracted. Preserve default single-layer online values; stricter rejection of incompatible or incompletely identified cache inputs is intentional and must be documented/tested. Old segmentation model/snapshot interpretation is not retained. Do not introduce post-fusion normalization. `--feature-patch-pool` is not added: pooling positions into a global vector destroys the spatial input needed here.

## 4. CLI combination rules

Proposed user-facing fusion values are `single-stage` (A, default), `same-grid` (B), and `multi-scale` (C). These names are builder proposals, not extra operator-selected algorithms.

Add `--feature-aggregation` with existing mathematical meanings:

| Fusion | Supported aggregation | Omitted aggregation |
|---|---|---|
| A, one source | `per-layer` identity | `per-layer` |
| A, multiple sources | `mean`, `concat`, `weighted-sum` | `concat` |
| B/C, at least two sources | `per-layer` | `per-layer` |

Reject incompatible explicit combinations instead of ignoring them. In particular, A does not accept multi-source `per-layer` without a defined combination; B/C do not consume already averaged or concatenated inputs. A single-source weighted sum is rejected rather than creating a meaningless learned identity. Other explicit single-source aggregations are rejected for a unique identity contract, consistent with existing global readout conventions.

The multiple-source A default of concat is a builder proposal: it follows the reference candidate and requires no learned aggregation before the existing projection. It does not affect any old single-source invocation.

`--trainable-blocks` remains independent of readout/fusion. Preserve the default zero. Positive counts require online encoding and the decoder head, following existing task restrictions. Require the selected sources to include the final complete block whenever `--trainable-blocks` is positive, so the loss reaches every requested trainable block; selecting only earlier outputs cannot authorize unreachable suffix parameters. Frozen-backbone mode still trains all fitted fusion and task-head parameters. Cached features cannot update their originating encoder.

## 5. Reusable fusion components

### A: single-stage

`per-layer` on one source is identity. Mean requires compatible inputs. Concat preserves ordered channel slices. Weighted sum uses one scalar logit per source, softmax over sources, shared across samples, channels and positions. Initialize logits equally; this equals mean under identical input preprocessing. Retain gradient flow to source features and logits. Reuse the arithmetic of existing aggregations without coupling the module to CLS-only contracts.

A adds no unnecessary output projection. Its output width is D for identity/mean/weighted sum and N*D for concat; the task head owns its input projection.

### B: same-grid progressive fusion

Independently project each layer to width W using a 1x1 convolution. Start with the deepest projected source. At each shallower source, add its projection to the current feature and apply residual local refinement:

`x -> x + Conv3x3(GELU(Conv3x3(x)))`.

All convolutions preserve spatial dimensions; 3x3 convolutions use padding 1. No BatchNorm, attention or cross-stage parameter tying. Each projection and refinement stage owns independent parameters. Output retains the original patch grid.

### C: multi-scale progressive fusion

Use independent 1x1 projections to W. Assign target scales by shallow-to-deep rank for N >= 2:

`s_i = 4 * 2 ** (-3 * i / (N - 1)), i = 0..N-1`.

Thus N=4 gives 4, 2, 1, 0.5. Resolve each dimension as `max(1, floor(original_dimension * s_i + 0.5))`. Record actual integer grids. Small inputs may give repeated grids; these remain valid stages and do not remove sources or parameters.

Scale rank is determined by actual block depth, not user list position. Keep `layers` and projection indices in user input order. `execution_order` lists those source indices deepest to shallowest; persist `stage_grid_hw` strictly in that same execution order. At execution stage j, pair `stage_grid_hw[j]` with `projections[execution_order[j]]` and that source's tensor. Never index persisted stage grids directly by source index. A diagnostic source-order grid list may be computed for tests but is not a second persisted ordering. Apply the same mapping when loading, resuming and deriving TTA grids.

Resize projected sources to these grids. Begin at the deepest/coarsest source. Resize the current feature to the next shallower source's exact grid, add that projected source, and apply the same residual refinement form as B, with separate fitted parameters. Output is the shallowest/finest grid. Bound the scale range regardless of layer count; never add exponentially larger output scales as more layers are selected.

Use bilinear feature interpolation with `align_corners=False`, explicit target dimensions, and no implicit change of coordinate frame. The output covers the same network-input extent. C is a lightweight DPT-style candidate, not a claim of reproducing a published DPT implementation.

### Shared component boundary

The fusion result declares channel width and output grid/coordinate mapping, with validity/support metadata maintained separately from learned activations. Scaling must use the spatial owner's support rules; categorical labels must never be bilinearly interpolated. Interpolated or convolutionally mixed features do not create new valid image support. Existing supervision and reconstruction eligibility remain authoritative.

No component imports segmentation labels, loss functions, training loops, CLI modules or storage writers. B/C may share small projection/refinement implementation where identical, but neither route shares fitted parameters with the other. Public component constructors accept W; segmentation uses and records W=64 with no new width/depth CLI controls. This is reusable code, not a new stable public Python API commitment.

### Multi-level output amendment — 2026-12-22

**Approved direction.** Extend the shared fusion implementation in `vision/` to expose explicitly selected spatial levels for detection, rather than copying fusion into `downstream detect`. Preserve the existing final-tensor forward and its numerical recipe for current consumers. Detection is the first planned multi-level consumer; semantic segmentation retains its current final-output head. Other consumers adopt multi-level input only through their own task designs. This extends the reusable output boundary, not the original implementation's workflow scope or acceptance evidence.

Reuse the same projections, progressive fusion computation and fitted parameters when final-only and multi-level paths describe the same recipe; do not create a second fitted fusion model merely to expose levels. Identify each returned tensor by source/stage and output role (encoded source, projected source, fused stage or final output), including its read position relative to projection and refinement; a free-text level name is insufficient. For each selected level, declare its deterministic order, channels, actual integer grid, coordinate mapping and valid support under the shared feature contracts. Reuse the [spatial geometry contract](2026-11-12-spatial-geometry-features-design.md): identify source/target extents, grid-centre convention and resampling policy, including `align_corners=False` half-pixel placement for C, so level centres map through the existing view-to-source trace without task-specific reinterpretation. Preserve source order versus execution order and handle repeated rounded grids without losing stage identity. Constructed levels remain resampled views of encoded features, not native higher-resolution image evidence.

**Deferred task-driven details.** The detection design must select the useful levels and their ordering, define attention/position/support consumption and computational limits, and state which existing fusion recipes it supports. Do not fabricate multiple resolutions for a single-stage recipe or force every recipe to return the same number of levels. The finest C grid has sixteen times the original grid's positions at a fourfold side scale; exposing it does not authorize mandatory attention over every position. Exact output interfaces, any additional projections or level selection, model identity fields and artifact compatibility require the approved detection design and implementation plan before code changes.

**Verification required before delivery.** Check final-output parity with the existing path, level identity/order/geometry/support, odd or repeated grids, gradients and shared parameter ownership, variable input sizes, model round trips and resume bindings where applicable. Semantic head assembly, fitted formats and final-output behavior remain unchanged unless a separately approved delta explicitly names them.

The [shared spatial inference contracts](2026-12-11-reusable-architecture-and-training-contracts-design.md#shared-spatial-inference-contracts) govern reusable size/window machinery. Multi-level feature output within a view is distinct from encoding multiple input sizes; this amendment does not define detection TTA result combination.

## 6. Task-head geometry and optimization

Keep `--head-arch decoder|linear` separate from fusion. All A/B/C combinations are supported.

- `--head-upsample` denotes final logits pitch relative to the original patch grid, not a multiplier applied blindly to the fusion result.
- Decoder retains its existing supported factors and default factor 4. The operation graph is always fusion output → decoder 1x1 projection → resize to the exact original-grid-times-factor target → existing two 3x3/GELU stages → classifier. For C+factor2, project at the 4x grid then bilinearly downsample to 2x; for C+factor4, project at 4x and omit the equal-size resize. Do not resize before projection or implement a fractional internal scale factor. A/B keep their original-grid projection then resize to 2x/4x. C at 4x with factor 4 is not enlarged to 16x.
- Linear retains final factor 1: resize fusion features to the original patch grid before the 1x1 classifier. Thus C+linear intentionally reduces C's finest-grid output. Explicit incompatible upsample options retain the existing validation policy.
- Preserve the historical single-layer decoder operation order and numerical behavior. Do not accidentally move its projection, interpolation or activations while generalizing target sizes.
- B/C+linear is not a linear probe of frozen raw backbone features: the fusion module is nonlinear and trainable. Document this explicitly.

Preserve the current linear-head restriction to a frozen backbone. Decoder allows valid trainable suffixes. Fusion parameters join the existing task-head optimizer group (index 0), using its AdamW learning rate, weight decay, schedule and optimizer-update cadence; do not insert a group that shifts the existing backbone group index. The plan must specify deterministic head/fusion parameter ordering for exact optimizer restoration, including current-format snapshots whose fixed fusion has no parameters. No extra fusion-specific optimization options. Backbone parameter groups retain their existing policy. Validation evaluates fusion and head consistently; best selection captures both from the same epoch/update, together with any fitted backbone state.

## 7. Online features, caches and lifecycle

Online mode captures requested block outputs in one encoder pass per input/view while preserving existing augmentation, branch and gradient semantics. Deterministic automatic caching remains eligible only where existing frozen-backbone and augmentation rules permit it. Cache only per-layer source tensors, never fused activations or fitted state: frozen-backbone B/C and weighted-sum still run their trainable fusion forward over cached sources. Extend the current single-layer `cache_training_source` descriptor/writer to the selected per-layer sources.

Explicit spatial products must supply compatible independently recoverable per-layer inputs. A product containing only a mean or another lossy fused output cannot stand in for the original sources. For this first integration, accept the current unversioned `per-layer` spatial product form; identify per-layer versus fused outputs from the current unified feature contract (`aggregation`/representations), not from a version field. Supporting reversible concat products is deferred and does not require changing the current spatial storage structure. Legacy versioned spatial products are rejected by the spatial reader with a regenerate instruction. Require all selected sources and matching preprocessing, geometry, normalization and encoder identity. Do not equate width with compatibility.

Share the same fusion forward between training, validation and prediction. Include fusion parameters once in optimizer groups; restore the exact parameter layout before optimizer loading. Resume validates source/geometry identity, resolved fusion type, stage mapping, widths, scales, aggregation, head geometry and trainable blocks before optimizer state or output changes. Reject explicit conflicts rather than silently using current defaults.

## 8. Persisted formats and compatibility proposal

This feature needs explicit artifact-owner review: the existing single-layer fitted-head and training-snapshot contracts do not describe these components. Approval of generic reuse principles alone is not approval of a format change.

Use one current structure per fitted segmentation model and training snapshot, with non-versioned type identifiers `segment-head` and `segment-training-snapshot`. Do not add schema_version/version fields, numbered variants or version dispatch, including inside the new fusion recipe. The implementation plan fixes the current exact fields before execution authorization. Store the resolved input contract, fusion recipe and state, task-head recipe/state, and fitted backbone linkage where applicable. Snapshot latest/best states bind complete compatible combinations, including `best.fusion` alongside the selected head and tuned-backbone state; no best-head/last-fusion mixing. Validate current identifiers, complete fields, tensor shapes and component consistency directly before loading fitted state or activating output. Report incompatible inputs as not matching the current format, without determining or dispatching a historical version. Format identifiers distinguish artifact kinds, not schema generations. Include optimizer state for all fitted parameters and preserve existing scheduler, RNG, augmentation and recovery semantics.

The operator confirmed a development-time breaking change: no old-model adapters, historical snapshot continuation, automatic promotion or conversion utilities. Old segmentation artifacts remain untouched on disk but cannot be predicted/resumed by the new code; instruct users to retrain with the current version. Caches without required metadata must be re-extracted. Latest-format checkpoint/resume remains fully supported, including best-state pairing and interrupted recovery. Offline reading/evaluation of existing prediction products, the current unversioned generic spatial schema and pretrain/finetune/classify compatibility policies are unchanged by this feature. Semantic prediction recovery journals with the old binding are refused with a fresh-output instruction, never migrated in place.

Before any runtime task, the implementation plan must include an artifact-owner approval record naming the segmentation checkpoint/feature owner, before/after formats, bounded in-repository reader inventory, external-reader uncertainty and explicit accept/mitigate/defer compatibility decisions. Operator confirmation of that specific artifact-family record is required; design approval, reviewer LGTM or a general instruction to execute does not substitute for it. Task-end owner documentation only records an already-approved migration.

The implementation plan must enumerate the exact current structures, validation, affected provenance fields, round-trip/recovery tests and incompatible-input rejection checks; no version-dispatch implementation. If this exposes an unresolved product or irreversible format choice, return it to the operator before execution.

## 9. Documentation and normative impact

- New topic design and, after approval, implementation plan own A/B/C behavior and execution sequencing.
- Amend the segmentation design's single-layer input, decoder geometry, optimization, cache, artifact and recovery restrictions only for this approved scope. Do not silently supersede unrelated discover or prediction-product contracts.
- The operator authorized a narrow clarification of the shared training contracts' existing **Spatial tasks** bullet on 2026-12-16: fusion outputs declare feature geometry, tasks own prediction geometry, reusable implementation does not imply shared fitted weights, and fitted fusion follows the owning model's lifecycle even with a frozen encoder. It links this document explicitly as a proposed design, not as implementation authorization. Keep stage geometry, optimization and matched best-state details in this topic and the segmentation owner; do not duplicate them in the shared principles.
- Update artifact-owner references and exact format records once the format delta is approved. No master architecture rewrite is needed; the existing `vision/` ownership rules suffice.
- Update English/Chinese `downstream-segment` command manuals, affected help, and `skills/otuformer-workflow/` guidance for selectors, combinations, caches, geometry, compatibility and the distinction between linear heads and nonlinear fusion. Developer design/plan documents remain English-only.
- Update the reference memo §7.4/§7.5 status after implementation with verified facts, not before. Existing plans may receive narrow supersession links; do not retroactively rewrite historical acceptance evidence.

## 10. Acceptance evidence

Follow the testing policy and list exact commands in the implementation plan. Required coverage includes:

- source/preset resolution, explicit conflicts, ordering and execution mapping; unchanged omitted-option behavior;
- aggregation math and gradients; uniform weighted-sum/mean equivalence; independent stage parameters;
- B/C shapes for two, three, four and additional sources, odd/small grids, repeated rounded sizes, bounded scales and deterministic geometry;
- usable gradients to every requested trainable parameter; frozen encoder with trainable fusion; invalid reachability and linear-backbone combinations;
- A/B/C with both heads and supported decoder output factors, no accidental 16x output, unchanged default single-source numerical path;
- online/cache parity at equivalent source tensors, cache eligibility, lossy/mismatched cache rejection;
- current-format model round trips/resume, explicit incompatible-input rejection, exact latest/best pairing, interrupted recovery, optimizer and RNG restoration, and fail-before-mutation checks;
- CLI help, bilingual manuals and skill consistency; discover remains unchanged;
- narrow CPU functional/regression gates, followed by affected integration gates. Report device and real-data limitations honestly; no claim of bitwise cross-device replay or scientific superiority.

Measure practical memory/time where available, distinguishing encoder capture, cache storage, fusion and task-head stages. Report A's N*D concat storage and C's finer-grid cost. Do not promise equal capacity or equal compute across routes. In particular, C+decoder at factor 4 performs both fusion refinement and decoder convolutions at the 4x grid and retains the decoder's W-to-W input projection; C+linear reduces that grid to 1x. These combinations are intentional experimental options, not cost-equivalent baselines; removing their stages would be a separate design change. Scientific comparison, device benchmarks and claims about fine morphology remain the operator's later experiments.

## 11. Approval gate

The earlier documentation commit was undone; the operator requested a single unversioned current structure rather than highest-number selection. After renewed reviewer LGTM round 2/5, the operator approved Gate A and authorized a new local documentation commit on 2026-12-16. Revised design/plan and artifact decisions are accepted; obtain separate execution authorization before runtime work. No push, release or project version bump is authorized.
