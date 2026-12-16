# Artifact and Table Contracts Design

**Status:** Accepted as the normative owner on 2026-12-11 by operator confirmation that Task 5 is complete. The policies below were agreed in the 2026-12-10 review and applied to the recorded Task 5 batches. This acceptance does not authorize additional artifact-family migrations or implementation work outside the approved plan.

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
- Do not duplicate full schemas across documents and tests; see Scope and Existing Owners for authority boundaries.
- Do not migrate all artifact families in one change.

## Approaches Considered

1. **Put all artifact policies and schemas in the master design.** This centralizes lookup but makes the master design a large, frequently edited schema catalog.
2. **Maintain a separate complete catalog of every artifact schema.** This keeps the master design short but duplicates existing module designs, command references, and writer/test contracts.
3. **Layer concise shared policy with artifact-specific ownership (selected).** The master design holds stable project-level principles. This detailed owner holds cross-module rules, applicability guidance, and a compact contract template. Existing module designs and runtime behavior remain the starting point for specific schemas unless ownership is shared or unclear; gaps in the owner map are explicit and tests do not by themselves establish a contract. Command docs use Notes and links for user interpretation.

The operator selected the layered approach on 2026-12-10. Exact artifact schemas and migrations remain subject to the Task 5 proposals and approvals in the migration plan.

## Policy Decisions Agreed in Discussion

- **CSV applicability:** Prefer CSV for important, readable, row-and-column data products. Retain JSON where nested or versioned structure is the better contract, and retain PDF/image products for visualization. Format choice follows purpose and consumers, not a blanket ban on JSON.
- **Deterministic tables:** Define column order and stable row order. Preserve meaningful input or algorithm order where it is part of behavior; otherwise order by documented categories and stable keys. Review any change to an established order as a contract change.
- **Column names and units:** The detailed owner defines shared column-name conventions, including stable identity naming and when unit suffixes are appropriate. Units and precision must be discoverable in the owning documentation; encoding them in a column name is a contract choice and any change to an established name requires artifact-specific review.
- **Missing values:** Do not generalize empty-cell behavior across writers. First verify each writer and its readers/tests; retain existing behavior by default and document missing-value semantics per artifact. In pandas, reading an empty field in an integer column can promote the column to floating point with `NaN`, unless a nullable integer dtype or explicit read policy is used; consumers and tests must account for the actual contract. If a valid empty string must be distinguished from missing, define and test an explicit artifact-specific representation and reader behavior. Do not impose a universal `null` token.
- **Precision:** Preserve precision needed for analysis and machine consumption by default. Any presentation rounding must be explicit, documented with units/precision, and must not silently replace a more precise value where that value is part of the artifact contract.
- **Explanation:** Prefer a concise Note in the relevant command document for non-obvious artifact semantics. New Notes must be synchronized across the bilingual `.md`/`.cn.md` command-document pair and follow the format owned by X-02, the documentation-conventions design. Document and link auxiliary explanatory files when a command already generates them or when an approved artifact proposal demonstrates they are needed; do not require a new explanation file for every artifact.
- **Ownership:** This design is the accepted detailed owner for artifact and table contracts; the master design links to it and carries only short, stable project principles. This owner holds shared contract rules, CSV encoding/delimiter/quoting/line-ending policy, column naming guidance, and a reusable schema template. Task 5 Step 2 must specify the CSV dialect before it is normative. Keep concrete schemas with their existing module/design/runtime owner unless ownership is shared or unclear. The runtime is the current-behavior baseline; inventory owner-map gaps must be explicit, and tests may assert an approved contract but do not make incidental behavior normative. README, command docs, and workflow Skill link and explain user-relevant facts without duplicating full normative schemas.
- **Schema verification:** Tests for an approved artifact contract must assert the relevant serialized headers/keys, column and row order, identity, missing-value semantics, units, and precision where applicable; a test is verification of a decided contract, not a substitute for deciding it.
- **Migration boundaries:** Approve artifact changes individually with before/after path, schema, field and row order, row identity, missing-value behavior, units, precision, semantics, confirmed in-repository readers, bounded search evidence, external-consumer uncertainty, focused checks, alternatives, migration cost, and an explicit accept/mitigate/defer decision for compatibility risk. Additive changes are not presumed compatible.
- **Batches:** Review the policy and detailed-owner text as one documentation batch. Propose and accept runtime artifact changes in separate producer/consumer or artifact-family batches, chosen from inventory evidence. Command docs and tests that are part of a changed artifact family are updated in that family batch. Record justified no-change findings rather than forcing migrations.

## Scope and Existing Owners

X-06 defines this topic's artifact-family migration scope. This topic proposes no checkpoint/weight or provenance artifact changes; their existing owners remain unchanged here, and those artifacts may still migrate under their own approved topics. Exact CLI rows and writer/reader paths still require verification before a migration proposal:

- **X-06 shared analysis/training report formats:** training and shared reporting; embedding evaluation outputs such as `embeddings.csv`, `similarity_matrix.csv`, and `data_records.jsonl`; cluster/annotate/diversity; measurement; classify; segmentation; CAM (`cam_summary.csv`); export (`export_report.json`); and spatial products such as `spatial_results.csv` and `spatial_index.jsonl`. These families do not thereby acquire identical schemas.
- **X-07 checkpoint/weight contracts:** binary/versioned checkpoint payloads, weights, keys, latest/epoch identity and loaders remain owned by checkpoint and feature designs. They are inventoried for consumers and compatibility, not candidates for conversion under the CSV preference. The operator-approved global CLS readout design (2026-12-15) adds an artifact-specific X-07 delta: on 2026-12-15 the operator approved its immutable fitted readout artifact, semantic digest, relative path/export-root binding, head/snapshot pairing, fixed-aggregation artifact rule, ONNX companion binding/initializer and versioned reader behavior as recorded in the design and implementation plan. The CLS artifact is v2-only; legacy final-CLS v1 heads/checkpoints acquire no readout artifact or binding, and spatial product versions remain unchanged. The operator-approved reusable spatial fusion design (2026-12-16) adds the next X-07 delta: segmentation has one current unversioned model structure `segment-head` and one current unversioned training snapshot `segment-training-snapshot`, with exact schema allowlists, complete ordered feature identity (`layers`, `source_widths`, selector preset identity), fused state, paired `best.fusion`, optimizer parameter names and deterministic head-then-fusion optimizer order; historical numbered heads/snapshots are rejected with retrain/restart instructions and are untouched on disk. Semantic prediction recovery journals bind complete `{feature, recipe}` as `semantic_fusion_binding` and refuse missing/mismatched old bindings before activation with a fresh-output-directory instruction. The current unversioned generic spatial product schema and offline old prediction-product reading/evaluation are unchanged; automatic caches add `effective.eval_transform="whole-specimen-pad"` to the existing envelope. Exact structures, validation and tests are owned by the 2026-12-16 fusion design and plan.
- **X-08 data/provenance contracts:** input identities, manifests, validation, and provenance formats remain governed by their data/provenance owners. This policy applies only to tabular artifacts within that scope and does not redefine provenance JSON contracts.
- **Run logs:** record shape, lifecycle, and interpretation remain owned by the CLI output and run-logging design; the general table policy does not redefine logs.

## Constraints and Open Implementation Choices

- `docs/superpowers/plans/2026-12-08-project-conventions-and-migration.md` remains authoritative for exact producer/reader paths, per-artifact risk decisions, focused tests, implementation approval, and batch acceptance.
- The migration inventory is a discovery map, not a complete schema contract. Dynamic schemas, unverified writer/reader mappings, external consumers, and ownership gaps must be stated in the artifact-specific proposal rather than silently inferred from listed fragments or existing tests.
- The implementer may choose the detailed owner's exact section layout and schema-template fields, provided they do not broaden scope or change these agreed policies.
- Approval of this policy does not authorize artifact migrations, commits, releases, version changes, or lifting the project feature freeze.
