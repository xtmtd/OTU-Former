# Artifact and Table Contracts Design

**Status:** Normative owner accepted 2026-12-11; historical migration and acceptance remain in the project-conventions plan. The operator agreed the training-metric/curve direction on 2026-12-24 and accepted the substance on follow-up review. The operator approved the integrated wording on 2026-12-24 after reviewer verification; existing artifact contracts remain authoritative until each concrete migration is approved. No checkpoint, feature-identity, calibration or recovery schema delta is approved here.

## Intent

Make important generated data products readable and predictable across OTU-Former modules, so users can inspect them directly and maintainers do not repeatedly invent table conventions. Keep existing consumer contracts safe through evidence-based, artifact-specific migration decisions.

## Goals

- Prefer CSV for important artifacts that are naturally tabular and intended for people to read, filter, or compare.
- Make table schemas and row order deterministic and documented, with stable identities and explicit meanings for units, missing values, and numeric precision.
- Explain complex or non-obvious outputs in the owning command documentation, including links to any auxiliary explanation files the command generates.
- Keep normative guidance concise in the master design while avoiding duplicate per-artifact schemas.

## Non-goals

- Do not convert every output to CSV. Nested, versioned, or structured machine-facing products may remain JSON; plots and other visual products may remain PDF or image formats.
- Do not change existing paths, schemas, scientific meanings, precision, defaults, or reader behavior without an artifact-specific review and approval.
- Do not create an explanation file for every output.
- Do not duplicate full schemas across documents and tests; concrete schemas stay with their task or feature owner.
- Do not migrate all artifact families in one change.

## Approaches Considered

1. **Put all artifact policies and schemas in the master design.** This centralizes lookup but makes the master design a large, frequently edited schema catalog.
2. **Maintain a separate complete catalog of every artifact schema.** This keeps the master design short but duplicates existing module designs, command references, and writer/test contracts.
3. **Layer concise shared policy with artifact-specific ownership (selected).** The master design holds stable project-level principles. This detailed owner holds cross-module rules, applicability guidance, and a compact contract template. Existing module designs and runtime behavior remain the starting point for specific schemas unless ownership is shared or unclear; gaps in the owner map are explicit and tests do not by themselves establish a contract. Command docs use Notes and links for user interpretation.

The operator selected the layered approach. Exact artifact schemas and migrations require artifact-specific proposals and approvals in the applicable implementation plan; historical Task 5 records are not authorization for new migrations.

## Shared Table Policy

- **CSV applicability:** Prefer CSV for important, readable, row-and-column data products. Retain JSON where nested or versioned structure is the better contract, and retain PDF/image products for visualization. Format choice follows purpose and consumers, not a blanket ban on JSON.
- **Deterministic tables:** Define column order and stable row order. Preserve meaningful input or algorithm order where it is part of behavior; otherwise order by documented categories and stable keys. Review any change to an established order as a contract change.
- **Column names and units:** The detailed owner defines shared column-name conventions, including stable identity naming and when unit suffixes are appropriate. Units and precision must be discoverable in the owning documentation; encoding them in a column name is a contract choice and any change to an established name requires artifact-specific review.
- **Missing values:** Do not generalize empty-cell behavior across writers. First verify each writer and its readers/tests; retain existing behavior by default and document missing-value semantics per artifact. In pandas, reading an empty field in an integer column can promote the column to floating point with `NaN`, unless a nullable integer dtype or explicit read policy is used; consumers and tests must account for the actual contract. If a valid empty string must be distinguished from missing, define and test an explicit artifact-specific representation and reader behavior. Do not impose a universal `null` token.
- **Precision:** Preserve precision needed for analysis and machine consumption by default. Any presentation rounding must be explicit, documented with units/precision, and must not silently replace a more precise value where that value is part of the artifact contract.
- **Explanation:** Prefer a concise Note in the relevant command document for non-obvious artifact semantics. New Notes must be synchronized across the bilingual `.md`/`.cn.md` command-document pair and follow the format owned by X-02, the documentation-conventions design. Document and link auxiliary explanatory files when a command already generates them or when an approved artifact proposal demonstrates they are needed; do not require a new explanation file for every artifact.
- **Ownership:** Checkpoint/weight and feature schemas remain with their checkpoint/feature designs; data identity and provenance schemas remain with their data owners; run-log records and lifecycle remain with the CLI output/run-logging owner. Binary artifacts are not conversion targets under the CSV preference. This design is the accepted detailed owner for artifact and table contracts; the master design links to it and carries only short, stable project principles. This owner holds shared contract rules, CSV encoding/delimiter/quoting/line-ending policy, column naming guidance, and a reusable schema template. A CSV dialect becomes normative only after its concrete specification is approved. Keep concrete schemas with their existing module/design/runtime owner unless ownership is shared or unclear. The runtime is the current-behavior baseline; inventory owner-map gaps must be explicit, and tests may assert an approved contract but do not make incidental behavior normative. README, command docs, and workflow Skill link and explain user-relevant facts without duplicating full normative schemas.
  Ownership lookup: [shared training/feature contracts](2026-12-11-reusable-architecture-and-training-contracts-design.md) define common feature semantics; [global CLS readout](2026-12-15-global-cls-readout-design.md) and [training controls](2026-12-13-training-controls-and-classify-backbone-design.md) own their concrete feature/readout and encoder/classify products. [Data and provenance](2026-10-29-otuformer-v2-data-provenance-design.md) owns source identity/run records, [output safety and resume](2026-07-18-output-safety-and-resume-design.md) owns shared output lifecycle boundaries, and [CLI output/run logging](2026-12-10-cli-output-and-run-logging-design.md) owns text records. Other task-specific heads/snapshots remain with their task designs. These links are entry points, not a claim that one owner covers every existing checkpoint; an unmapped concrete artifact blocks its migration until ownership is resolved. Historical X-series migration responsibility and execution evidence stay in the linked project-conventions plan, not a second active schema catalog here.
- **Schema verification:** Tests for an approved artifact contract must assert the relevant serialized headers/keys, column and row order, identity, missing-value semantics, units, and precision where applicable; a test is verification of a decided contract, not a substitute for deciding it.
- **Migration boundaries:** Approve artifact changes individually with before/after path, schema, field and row order, row identity, missing-value behavior, units, precision, semantics, confirmed in-repository readers, bounded search evidence, external-consumer uncertainty, focused checks, alternatives, migration cost, and an explicit accept/mitigate/defer decision for compatibility risk. Additive changes are not presumed compatible.
- **Batches:** Review the policy and detailed-owner text as one documentation batch. Propose and accept runtime artifact changes in separate producer/consumer or artifact-family batches, chosen from inventory evidence. Command docs and tests that are part of a changed artifact family are updated in that family batch. Record justified no-change findings rather than forcing migrations.

## Training Metric Series

- Keep a small task-specific metric vocabulary with the training-contract owner: machine field, display name, definition/split/reduction, unit/range, applicability/missing behavior, producer and authoritative source. Reuse it in log labels, curve legends and command explanation where applicable; do not build a dynamic registry or rename historical machine fields merely to align display text.
- Dense step samples, full-epoch aggregates and validation observations are different series. Preserve their actual step/update/epoch coordinates and sampling cadence. Do not fabricate unsampled values, interpolate absent validation observations as measurements, treat non-finite values as zero or turn sampled minibatch loss into an alleged epoch mean. Display gaps honestly; terminal summaries and curves must agree with the same source values, subject only to explicit display rounding/conversion.

## Training Curves

- The default training report includes the existing main objective, applicable principal validation metrics and actual optimizer-group LR trajectories where available. Put meaningful task loss components and existing health diagnostics in separate panels/pages as needed rather than overlaying incompatible units or adding every metric to one axis. Do not require new costly metrics solely to fill a plot.
- Mark the actual selected checkpoint epoch on epoch-aligned panels when the workflow has a selection rule; label the monitor, direction and selected value in the report. For step-aligned panels, map the selected boundary only from known update coordinates. Final/latest-only pretrain and metric finetune identify the last completed boundary without a fictitious best marker. Never recompute selection by taking an independent plotted-series extremum.
- State score units (fraction versus percent), foreground/all-class scope and AP thresholds in labels or adjacent notes. Display names can become clearer without changing serialized field identity. Charts do not establish new metric definitions or downstream selection policy.
- Keep established metric and training_curves_*.pdf paths under logs/. A uniform conceptual report does not require renaming files or collecting all task artifacts into one new schema. Metrics remain authoritative structured evidence; PDFs are derived presentation. Respect each command's publication and failure policy, avoid torn live report replacement, and distinguish a stale/partial curve from a report covering completed training. Do not report an unwritten PDF as saved.

## Validation and Migration

- Adding epoch aggregates, LR history, monitor metadata, deterministic-mode provenance, descriptor identity or RNG recovery state is an artifact change even if additive. The new plan must enumerate writer/readers, exact before/after schemas, legacy interpretation, compatibility risk and approval. Reuse existing state only when its meaning and recovery boundary suffice; never silently replace historical semantics.
- Test headers/keys and preserved readers for approved changes, numerical correspondence of log/CSV/plot inputs, unit conversion, absent/inactive/non-finite values, actual selection markers, final/latest-only behavior, sparse validation and fresh/resumed history. Use plot-data/artist assertions or a small controlled fixture where sufficient; successful PDF creation alone does not prove semantic correctness.

## Constraints and Open Implementation Choices

- [The project-conventions migration plan](../plans/2026-12-08-project-conventions-and-migration.md) owns historical producer/reader mappings, risk decisions, checks and acceptance. New artifact migrations require their own current proposal and approval; stale inventory paths do not substitute for renewed discovery.
- The migration inventory is a discovery map, not a complete schema contract. Dynamic schemas, unverified writer/reader mappings, external consumers, and ownership gaps must be stated in the artifact-specific proposal rather than silently inferred from listed fragments or existing tests.
- The implementer may choose the detailed owner's exact section layout and schema-template fields, provided they do not broaden scope or change these agreed policies.
- Approval of this policy does not authorize artifact migrations, commits, releases, version changes, or lifting the project feature freeze.
