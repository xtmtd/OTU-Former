# Project Conventions and Full Migration Plan

> **For agentic workers:** Use superpowers:executing-plans only for the currently authorized step. The only step that may begin from approval of this plan is Task 1's read-only inventory. Every later convention, template, and migration batch requires its own explicit approval and acceptance gate; approval of this plan is not execution authorization for them. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate the project's architecture, CLI/documentation, runtime output, training workflow, Skill, and test conventions, then migrate every supported command and workflow to them before authorizing new module development.

**Architecture:** Keep `docs/superpowers/specs/2026-03-29-otuformer-design.md` concise and normative, linking to existing detailed policy/design documents wherever suitable. Revise and consolidate those documents instead of duplicating them; add a focused convention document only for a durable cross-cutting contract that has no suitable current owner. Maintain an auditable module migration inventory. Work serially by convention topic: discuss and obtain explicit operator approval for each detailed convention/template before implementing it; migrate only the modules in that topic, audit and accept that batch, then proceed to the next topic. Preserve scientific behavior and avoid compatibility layers without confirmed consumers.

**Tech Stack:** Markdown documentation, Python CLI/package, Typer, pytest, existing workflow Skill and its references. No new runtime dependency or generalized framework is planned.

**Spec:** This plan is itself the approved migration brief from the conversation; there is no separate design spec.

## Global Constraints

- This is a documentation, architecture-convention, and migration effort, not authorization for new analysis features or commands.
- The feature freeze does not begin merely because this plan is written, reviewed, or approved, nor during Task 1's read-only scoping. It begins only when the operator explicitly authorizes starting convention implementation/migration after reviewing the inventory and approving the first convention topic. From that point, new feature/command development remains frozen until the operator explicitly confirms the lift under Task 9.
- Normative conventions and templates are not implemented from this plan alone: discuss each topic with the operator and obtain explicit approval before changing its durable rule/template.
- A topic's related module migration must not start until its convention/template is approved and implemented. Every batch must list its ledger row IDs before editing, then update each row with owner, changed paths, consumer decision, exact verification evidence, audit findings, and operator acceptance. Stop after the batch for targeted audit and acceptance; do not begin the next batch/topic until accepted.
- Do not batch all convention changes or all module migrations before review. The final full-regression gate supplements, and never replaces, per-topic audit/acceptance.
- During the freeze, defect fixes, security fixes, and changes required to establish or migrate the conventions are allowed.
- Preserve scientific/analysis behavior unless an explicit migration decision says otherwise; do not silently change model semantics, defaults, validation, recovery, or data interpretation.
- The conversation-approved supported surface is the runtime-registered CLI tree and its reachable workflows, plus their repository-owned docs, examples/scripts/Skills, tests/fixtures, and artifacts. Inventory archived/deprecated material separately; do not migrate it unless an in-scope supported workflow consumes it. The operator also explicitly approved one additional contract-inventory row, API-01 `otuformer.spatial.storage.open_spatial_product`, because the spatial design labels it a public surface and an in-scope segment workflow calls it; this does not authorize changing its implementation.
- Shared contracts (such as logging, output safety, checkpoint and reporting formats) are in scope through every CLI/workflow row that uses them; link producer/consumer relationships to those rows rather than creating an independent scope solely because a contract is shared.
- Standalone Python APIs not reached by an in-scope CLI workflow remain excluded unless documentation or an explicit project commitment identifies them as supported interfaces. API-01 `open_spatial_product` is the sole additional contract inventory row, explicitly approved by the operator on 2026-12-09; any further supported API requires a separate scope decision before adding a row.
- An approved-scope CLI migration row is one runtime command leaf/workflow. API-01 is a separate, approved contract-inventory row, not a new CLI workflow or authorization to migrate API implementation. A **batch** groups a small set of approved rows sharing one approved contract and deliverable, named before edits; do not combine independently reviewable rows just for convenience.
- Migrate every in-scope row; a row leaves the plan only through an explicit operator-approved exception recorded in the ledger. External consumers cannot be proven absent by repository search: record search locations and remaining uncertainty per artifact, and ask the operator to explicitly accept residual external-consumer risk or require a compatibility/migration measure before that row passes. Only the operator may accept that residual risk.
- Prefer existing spec/policy owners; avoid duplicate normative rules and avoid a generic framework without demonstrated shared behavior.
- Preserve confirmed consumers. Do not add compatibility shims by default; record actual consumers and choose targeted migration, compatibility, or parallel output explicitly.
- User-facing README and command docs remain bilingual with `.cn.md`; local development docs under `docs/superpowers/` remain English-only.
- Follow `docs/superpowers/specs/2026-11-07-development-testing-policy.md`: use focused tests during module work and widen only at shared-contract and final acceptance boundaries. Do not casually run the full suite during each migration task.
- Do not commit, push, tag, release, or change package version without separate explicit authorization.

## Review Focus

- Existing scripts or Skills may consume historical artifact names/columns not visible from internal imports: inventory repository references, examples, tests, and the Skill before changing files; retain or explicitly migrate every confirmed consumer.
- `annotate` parses the `cluster` log `Parameters:` block: migrate producer, consumer, contract tests, and any stored fixture together.
- Requested, effective, inherited, and inactive settings can be confused by a unified config/log format: test each state distinctly, including keyword options and resume inheritance.
- Partial failures and resume/overwrite behavior can be damaged by output cleanup or new output layout: test preflight-before-mutation, interrupted runs, and retained partial artifacts at each affected contract.
- CSV schemas can silently lose missing-value meaning, identifiers, ordering, or units: pin headers, row identity, null representation, units, and stable sort semantics for every migrated table.

---

## Execution Protocol

Approval of this plan authorizes no migration work. Task 1 begins with read-only inspection only: prepare a candidate supported-scope boundary, module/artifact map, and proposed batch order in the conversation without creating or modifying a file. Present these for operator approval. Only after that approval may the inventory ledger be created and completed. The feature freeze begins later, only when the operator explicitly authorizes convention implementation/migration. Review the completed ledger and proposed ordering with the operator before that authorization. Before each topic Step 2 and every migration batch, its Step 1 proposal must name exact file paths, linked ledger row IDs, accountable owner, in-scope changes, exact focused checks, and objective pass conditions. If paths or checks are not yet knowable, keep the proposal in Step 1 and resolve them before requesting approval; no inferred batch may proceed. For every convention area, submit a concise proposal with examples, affected ledger rows, and documents; wait for explicit approval before changing the normative rule/template. Then migrate one named batch, run focused checks, inspect outputs/diffs, and record row-level evidence and findings. A batch passes only when every included row meets its stated contract, its focused checks pass, audit findings are resolved, and the operator accepts any residual external-consumer risk; a blocker must remain unaccepted. Update each row with changed paths, evidence, findings, and acceptance status, then verify every row assigned to the current topic is either accepted or explicitly blocked with operator-agreed disposition. Obtain operator acceptance before another batch or topic. Break broad areas into smaller batches whenever independently reviewable. At every topic acceptance, explicitly review the freeze and ask the operator to choose continue, narrow/resequence, or pause/stop the remaining migration before proceeding. The plan owner may propose sequencing, but must not silently decide unresolved user-facing contracts.

## Files and Ownership Map

The exact set of normative files is finalized per topic in that task's Step 1 proposal; in particular, Task 4 proposes logging/output owners and Task 5 proposes artifact/table owners. This map is preliminary. Do not create duplicate documents merely to match it.

- `docs/superpowers/specs/2026-03-29-otuformer-design.md`: concise project purpose, package-level architecture/layer and dependency rules, global invariants, pointers to detailed normative owners, and freeze/migration completion rule. Update its architecture tree to include existing `data/`, `spatial/`, and downstream packages accurately.
- `docs/superpowers/specs/2026-09-29-otuformer-documentation-conventions-design.md`: candidate durable CLI/documentation convention owner; revise/retitle only after discussing the topic and receiving explicit approval. Reconcile old rules with approved compact help, command-page parameter template, and version-history policy. Preserve applicable bilingual, source-of-truth, and corpus-testing rules.
- `docs/superpowers/specs/2026-07-18-output-safety-and-resume-design.md` and relevant per-feature specs: retain safety/recovery contracts; link to or incorporate the unified logging/artifact contract without erasing command-specific recovery semantics.
- `docs/superpowers/specs/2026-11-07-development-testing-policy.md`: keep the single detailed testing-policy owner; update only where test inventory/reorganization or migration gates require it.
- `docs/superpowers/specs/2026-11-07-training-modularity-cli-testing-design.md`: retain supported training modularity constraints; reconcile completion/status claims only if implementation inventory establishes an actual discrepancy.
- `docs/superpowers/specs/2026-09-30-otuformer-workflow-skill-design.md`, `skills/otuformer-workflow/SKILL.md`, and `skills/otuformer-workflow/references/*`: reconcile design and live Skill to the command schema, concise docs, unified artifacts, and interpretation limits.
- `README.md`, `README.cn.md`, `docs/commands/*.md`, and paired `.cn.md` files: migrate public-facing descriptions and command references to the final conventions without duplicating long help prose.
- `src/otuformer/cli/*`, `src/otuformer/utils/logging.py`, `src/otuformer/training/reporting.py`, and module owners discovered in Task 1: only modify behavior where needed to implement an agreed output/log contract; keep CLI orchestration and core ownership intact.
- `tests/`: reorganize and prune only from the evidence-backed inventory; keep project test policy and test discovery intact.

## Tasks

### Task 1: Propose Scope, Then Build the Approved Inventory

**Files:**
- Step 1: read-only inspection and candidate scope/order proposal in the conversation; no files created or changed.
- After explicit approval of the candidate scope/order, create: `docs/superpowers/plans/2026-12-08-project-conventions-and-migration-inventory.md` (migration ledger, not a new normative spec)
- Read: CLI registration in `src/otuformer/cli/__init__.py` and `src/otuformer/cli/main.py`; package directories under `src/otuformer/`; current command manuals and bilingual README; workflow Skill/references; all relevant current specs; test tree and `pyproject.toml` pytest configuration.
- Test: none; read-only inventory.

- [x] **Step 1: Inspect read-only and present candidate scope/order.** Enumerate runtime command leaves, shared contracts, relevant package boundaries and evidence sources; present the candidate supported-scope boundary and batch order in the conversation. Do not create or edit the inventory file yet.
- [x] **Step 2: Obtain explicit approval of the candidate scope/order.** Resolve scope questions and present any known external-consumer uncertainty. Wait before writing the ledger.
- [x] **Step 3: Complete the approved migration ledger for operator review.** The inventory records stable IDs for all 21 runtime CLI leaves, scope/owners, documentation, product families, proposed batches, validation candidates, linked contracts, bounded repository-search method/results, producer-consumer evidence, test/helper/normative-source maps, and explicit per-row blockers. It does not claim every output schema or lifecycle assertion is already proven; missing evidence is recorded as a blocker rather than inferred complete.
- [x] **Step 4: Inventory runtime logs/artifacts by writer and consumer.** The inventory links each workflow to documented products and primary writer/owner entry points, records confirmed consumers and direct test evidence where found, and maps lifecycle evidence and gaps. Exact field/column coverage and per-edge assertions remain row-level blockers; external uncertainty is explicit and no absent-consumer inference is made.
- [x] **Step 5: Inventory tests, helpers, and normative statements.** The inventory records test-family ownership and focused candidates, shared fixture consumers, observed source-text/monkeypatch patterns, environment-marker counts, safety/recovery candidates, and the recorded status/authority relationship of relevant specifications and policies. Exact assertion-to-row/helper mapping, skip-to-workflow mapping, and unresolved authority conflicts are called out as blockers; no speculative supersession is asserted.
- [ ] **Step 6: Obtain operator review and disposition.** Confirm every in-scope runtime CLI workflow has a migration row; link shared contracts to applicable rows without separate scope solely because they are shared; include operator-approved API-01 `open_spatial_product`; and record owners, batches, validation criteria, producer-consumer evidence, bounded searches and blockers. Obtain explicit operator review of the evidence boundary and batch order, plus disposition of unresolved risks, before convention work. Delivery is not approval.

**Acceptance:** The first deliverable is a read-only candidate scope/order proposal; it creates no file. After the operator approves that proposal, create the ledger. Deliver the ledger for operator review only when every in-scope runtime CLI workflow has a row with linked evidence, accountable owner, proposed batch and objective pass criteria; approved API-01 `open_spatial_product` has a separate contract-inventory row; shared contracts link to applicable workflow rows and producers/consumers without separate scope rows solely due to sharedness; archive/deprecation and standalone-API searches have bounded results; and known gaps are explicit. Migration-planning acceptance additionally requires the operator to approve the evidence boundary and batch order and disposition residual risks. A migration row is accepted only after its target contract is met, named focused checks pass, audit findings are resolved, and the operator accepts external-consumer residual risk; missing evidence/prerequisites means `blocked`, never complete. External search is bounded to repository source, docs, tests, fixtures, examples, Skills, scripts, and operator-identified consumers; residual uncertainty goes to the operator for risk acceptance or mitigation, not an unbounded search.

### Task 2: Discuss, Approve, and Consolidate Architecture Rules

**Files:**
- Modify: `docs/superpowers/specs/2026-03-29-otuformer-design.md`
- Modify only owners recorded in Task 1's normative-source map and confirmed in this task's Step 1 proposal, starting with `docs/superpowers/specs/2026-11-07-development-testing-policy.md` and `docs/superpowers/specs/2026-11-07-training-modularity-cli-testing-design.md` where needed.
- Test: `tests/test_docs.py` and tests asserting design-policy links/required sections.

- [ ] **Step 1: Present the architecture-rule proposal to the operator.** Give exact proposed files/sections and linked ledger rows; discuss package/module responsibilities, dependency direction, CLI/core boundary, shared-code promotion and file-placement criteria, and historical `ref/` scope. Name focused checks and objective expected results. Do not edit normative documents until this topic is explicitly approved.
- [ ] **Step 2: Write the approved master architecture rules.** State package/module responsibilities, allowed dependency direction, CLI/core boundary, shared-code promotion criteria, file-placement criteria, and prohibited dumping-ground/universal-framework patterns. Include actual package areas and distinguish historical `ref/` material from supported package code.
- [ ] **Step 3: Define authority and conflict handling only for this architecture topic.** The master design owns short global principles and links to the single detailed owner for each policy. Detailed specs own rationale/contracts; command docs own current user-facing CLI facts; runtime schema/CLI owns executable truth; plans own migration actions/status. Do not revise help, logging, artifact, Skill, or test rules under this task; defer those to their approved topics.
- [ ] **Step 4: Audit coverage and present this topic for acceptance.** Run `python -m pytest -q tests/test_docs.py::test_local_document_links_resolve tests/test_docs.py::test_reference_links_are_correct tests/test_cli_startup.py`. Expected: all selected tests pass; every changed architecture rule has one normative owner and all local links resolve. Update linked ledger rows and confirm each is accepted or explicitly blocked with operator-agreed disposition. Stop for operator acceptance and freeze review; do not start Task 3 until accepted.

**Acceptance:** The approved architecture changes have one normative owner per rule; `python -m pytest -q tests/test_docs.py::test_local_document_links_resolve tests/test_docs.py::test_reference_links_are_correct tests/test_cli_startup.py` exits 0; changed rows are operator-accepted or remain blocked with agreed disposition.

### Task 3: Discuss, Approve, and Migrate CLI Help and Command References

**Files:**
- Modify: the existing documentation-conventions spec selected as detailed owner.
- Modify: `README.md`, `README.cn.md`, `docs/commands/*.md`, paired `.cn.md` files as inventory requires.
- Modify: relevant CLI help declarations and `tests/test_docs.py`, `tests/test_cli_smoke.py`, and command-specific help tests where rules require them.

- [ ] **Step 1: Present the CLI/help/manual proposal.** Give exact proposed files/sections and linked ledger rows. Specify help content boundary, examples, parameter template, command-page sections, Usage/Examples distinction, and version-history handling. Name focused validators and expected results; resolve conflicts with the current conventions spec and include the known downstream-classify heading failure as an explicit acceptance item. Wait for explicit approval before editing rules, templates, CLI help, or manuals.
- [ ] **Step 2: Implement the approved convention and focused validators.** Keep compact purpose/examples/options/help pointer and safety warnings. Define a consistent parameter template and corpus-based bilingual/runtime coverage checks.
- [ ] **Step 3: Migrate one explicitly approved command/help batch.** Update only the command manuals and related runtime help named in the agreed batch. The first batch must resolve the inventoried `downstream-classify` heading discrepancy: move `Resume batch inference` under an approved canonical section, or update the canonical validator and bilingual contract together if the approved template keeps a dedicated heading. Preserve command-specific details.
- [ ] **Step 4: Audit and accept the batch.** Run the checks named in the approved Step 1 batch proposal. The first batch must include `python -m pytest -q 'tests/test_docs.py::test_command_doc_pairs_are_well_formed[downstream-classify]'`; expected: it passes after the approved bilingual heading/template correction. For doc-only changes also run `python -m pytest -q tests/test_docs.py`; for cross-command/help/schema changes include runtime CLI discovery and the affected help/schema nodes. Review rendered help, bilingual docs, option coverage, and diff; update linked ledger rows with evidence/status and account for every CLI/help row at topic completion. Stop for operator acceptance and freeze review before another batch/topic.

**Acceptance:** Approved bilingual docs/help and schema checks pass; the named downstream-classify heading node passes; runtime leaves/options match the approved docs; all affected rows are operator-accepted or remain blocked with agreed disposition.

### Task 4: Discuss, Approve, and Migrate the Logging Contract

**Files:**
- Create or revise one detailed logging/output convention owner, selected in Task 4 Step 1 and approved before Step 2 (prefer consolidating in existing output-safety design if it remains a coherent owner; otherwise propose a focused convention spec and link it).
- Modify: `src/otuformer/utils/logging.py`, command logging/reporting owners identified by inventory, and contract tests such as `tests/test_segment_logging.py`, `tests/test_output_safety.py`, and new narrowly scoped tests if needed.

- [ ] **Step 1: Present the logging proposal and sample records.** List exact candidate spec/manual/source/test paths and linked ledger rows. Discuss terminal/persistent output, timestamp/timezone, command/level/stage/event/status/message fields, requested/effective/inherited config, failure/redaction, and serialization. Include simple, training, and `cluster`→`annotate` examples, exact checks and expected results; wait for explicit approval before changing contracts or writers.
- [ ] **Step 2: Specify the approved contract and add focused tests.** Define persisted events, canonical fields/order, config provenance, missing/not-applicable states, progress exclusion, and failure state; test these plus the parser consumer.
- [ ] **Step 3: Migrate one explicitly approved logging batch.** Update only the named writers/readers, preserving output safety and resume behavior.
- [ ] **Step 4: Audit and accept the batch.** Run `python -m pytest -q tests/test_segment_logging.py tests/test_cli_annotate.py tests/test_output_safety.py`. Expected: all selected tests pass; required log events/config states are present, `annotate` still consumes the approved cluster parameter contract, and safety/recovery assertions remain green. Inspect logs and diffs, update linked ledger rows, and account for all assigned log writer/reader/consumer rows. Stop for operator acceptance and freeze review before the next batch/topic.

**Acceptance:** The approved logging focused command exits 0; direct `cluster`→`annotate` parameter consumption and applicable safety/recovery checks pass; changed log rows are operator-accepted or remain blocked with agreed disposition.

### Task 5: Discuss, Approve, and Migrate File Formats and Training Artifacts

**Files:**
- Modify/create a detailed owner for artifact and table contracts, selected in Task 5 Step 1 and approved before Step 2; link it from the master design.
- Modify: exact writer, reader, documentation and test paths named in the approved Task 5 Step 1 proposal; `src/otuformer/training/reporting.py`, training orchestration and downstream report modules are candidates only, not authorization.

- [ ] **Step 1: Present format/artifact proposals with before/after examples.** List exact writer/reader/docs/test paths and linked rows. Include CLI-05 cluster assignments, CLI-06 annotate OTU table and CLI-07 diversity result tables alongside the applicable training/shared artifacts. Show header, row identity, missing-value/null, units and ordering contracts, affected consumers, focused checks, expected results and migration cost. Wait for explicit approval before changing artifact paths or schemas.
- [ ] **Step 2: Specify approved format/artifact contracts.** Define CSV encoding/headers/identity/order/units/missing values/precision and shared train/predict/evaluate semantics; record per-writer paths and confirmed readers.
- [ ] **Step 3: Test and migrate one explicitly approved writer/workflow batch.** Cover schemas, missing values, checkpoint/resume/handoff as applicable; change only the named batch.
- [ ] **Step 4: Audit and accept the batch.** Run the approved artifact-family focused nodes, at minimum `python -m pytest -q tests/test_partition.py tests/test_annotate.py tests/test_diversity.py tests/test_measure_artifacts.py tests/test_segment_artifacts.py tests/test_downstream_evaluation.py`. Expected: all selected tests pass and assert the approved headers/keys, row identity/order, null/missing-value semantics and units for their owned schemas; each changed producer has a direct consumer check where applicable. Inspect written files and consumers, update linked ledger rows and account for all assigned producer/consumer/output rows. Stop for operator acceptance and freeze review before the next batch/topic.

**Acceptance:** The approved writer/consumer schema tests exit 0 and assert the agreed format invariants, including the CLI-05..07 delineation tables; every changed format has its required consumer check; changed rows are operator-accepted or remain blocked with agreed disposition.

### Task 6: Discuss, Approve, and Migrate Reusable Architecture and File Placement

**Files:**
- Modify: exact package paths listed in the approved Task 6 Step 1 proposal, and only where evidence shows a concrete duplicated behavior, invalid dependency direction, misleading ownership, or necessary convention compliance.
- Modify: architecture rules and focused import/ownership tests if an actual invariant needs enforcement.

- [ ] **Step 1: Present evidence for proposed structural changes.** List exact source/test/doc paths and linked rows; cite concrete shared behavior/callers or dependency violations, focused checks and expected results. Obtain explicit approval before code moves.
- [ ] **Step 2: Apply one approved structural change.** Reuse existing owners, avoid generic frameworks, update callers/exports/tests/docs, and preserve validation/error handling.
- [ ] **Step 3: Audit and accept that change.** Run the affected behavior tests and `python -m pytest -q tests/test_cli_startup.py`; expected: all selected tests pass and the runtime CLI imports/discovers with the approved dependency direction. Inspect entry points, update linked ledger rows, and wait for operator acceptance and freeze review before another change. At topic completion account for every architecture/reuse row; record justified no-change findings.

**Acceptance:** Affected behavior tests and `python -m pytest -q tests/test_cli_startup.py` exit 0; the approved dependency/ownership invariant is verified; changed rows are operator-accepted or remain blocked with agreed disposition.

### Task 7: Discuss, Approve, and Migrate Workflow Skill and References

**Files:**
- Modify: `skills/otuformer-workflow/SKILL.md`
- Modify: `skills/otuformer-workflow/references/*.md`
- Modify: `docs/superpowers/specs/2026-09-30-otuformer-workflow-skill-design.md`, `tests/test_workflow_skill.py`, and schema/export tests if affected.

- [ ] **Step 1: Map and present proposed Skill changes.** List exact Skill/reference/spec/test paths and linked rows. Classify approval/safety, generic CLI procedure, and task-specific interpretation rules; identify stale material, focused checks and expected results; obtain explicit approval before editing.
- [ ] **Step 2: Migrate one approved Skill/reference batch.** Keep generic approval/schema/output-protection/reporting rules in the core; update only agreed references.
- [ ] **Step 3: Audit and accept the batch.** Run `python -m pytest -q tests/test_workflow_skill.py tests/test_cli_schema.py tests/test_docs.py` plus checks named in the approved batch proposal. Expected: all selected tests pass, schema export matches the runtime CLI and every changed local link resolves. Inspect links and claims, update linked ledger rows, and account for every Skill/reference row at topic completion. Wait for operator acceptance and freeze review before another batch.

**Acceptance:** `python -m pytest -q tests/test_workflow_skill.py tests/test_cli_schema.py tests/test_docs.py` and named affected checks exit 0; Skill/schema links and claims match accepted contracts; changed rows are operator-accepted or remain blocked with agreed disposition.

### Task 8: Discuss, Approve, and Reorganize the Test Corpus

**Files:**
- Move/modify tests and fixtures under `tests/` based on the Task 1 ownership map.
- Modify: `pyproject.toml` only if a necessary, explicit discovery/configuration change is approved by repository evidence; preserve default full-suite collection.
- Modify: `tests/test_docs.py` or focused inventory checks to validate the new organization.

- [ ] **Step 1: Present target layout and deletion candidates.** List exact test/fixture/config paths and linked rows. Show behavior ownership, replacement evidence, collection check and expected results; before proposing any move/merge of a test module imported by another test, enumerate and list all of its importer paths, distinguishing direct from indirect dependencies. Obtain explicit approval of the organization and each deletion/merge set before editing.
- [ ] **Step 2: Reorganize one approved thematic batch.** Update imports, collection, node IDs, links, scripts, and references. Keep recovery, safety, scientific, and real integration behavior protected unless an equivalent replacement is approved.
- [ ] **Step 3: Audit and accept the batch.** Run moved/changed tests and `python -m pytest --collect-only -q`; expected: changed tests pass, collection exits 0, and collected node IDs match the approved move/merge map with no protected test lost. Compare coverage, review deletion evidence, and update linked ledger rows. Wait for operator acceptance and freeze review before the next batch. Test-directory restructuring is optional: do it only where the inventory demonstrates a concrete navigation, ownership, duplication, or maintenance problem; otherwise retain the current layout and record that decision. At topic completion account for every test/fixture row. After all accepted batches, compare final collection against baseline; collection is not a pass result.

**Acceptance:** Moved/changed tests pass, `python -m pytest --collect-only -q` exits 0, collected node IDs match the approved map without loss of protected coverage, and every importer of moved/merged modules is accounted for in the approved map and updated; changed rows are operator-accepted or remain blocked with agreed disposition.

### Task 9: Complete Migration Acceptance and Lift the Feature Freeze

**Files:**
- Modify: migration ledger from Task 1; final links/status in master design and detailed policies.
- Test: focused verification from each ledger row plus the required final gate.

- [ ] **Step 1: Walk every supported command/workflow row after all per-topic approvals and batch acceptances.** Confirm CLI help/manual, inputs/outputs, logs, artifact contracts, Skill coverage (where relevant), tests, safety/resume semantics, and known consumers meet normative owners. Record exact test commands and results. Expected: every in-scope CLI/API row is accepted or has an operator-approved exception with owner, risk and review condition recorded in the ledger; no unresolved blocker remains. This final pass does not replace incremental audits.
- [ ] **Step 2: Resolve all exceptions.** Every exception must name the differing behavior, reason it cannot yet follow the standard, affected consumers, risk, owner, and a condition/date/event for review. No silent “not migrated” rows.
- [ ] **Step 3: Check generated/public surfaces.** Run `python -m pytest -q tests/test_docs.py tests/test_cli_schema.py tests/test_workflow_skill.py` plus affected module-specific focused nodes. Expected: all selected tests pass; runtime command tree, option coverage, bilingual docs, Skill schema/links and changed artifact/log parsers agree. Add only checks justified by affected shared boundaries; do not infer a full-suite command here.
- [ ] **Step 4: Propose and obtain approval for the final regression gate.** After all incremental acceptances, propose the exact command and scope using `docs/superpowers/specs/2026-11-07-development-testing-policy.md`, including its boundary-specific triggers and required environment/device prerequisites. Wait for explicit operator approval before running it; neither row-focused commands, `tests/test_docs.py`, nor the default full suite is implied as the gate. Report unavailable prerequisites separately and keep final acceptance open if any required prerequisite is unavailable. The approved gate supplements and does not replace, defer, or batch per-topic/per-module audits.
- [ ] **Step 5: Request and record explicit freeze-lift confirmation.** Only after every in-scope ledger row is accepted, no unresolved blocker remains, and the required final gate passes, present the evidence and request the operator's explicit confirmation to lift the freeze. Until that confirmation is received, the freeze remains in effect. Only then update the ledger/master design to record the lift and permit new module development. Do not infer authorization to commit, release, or change versions.

## Plan Self-Review

- **Coverage:** This plan covers master architecture and authority, CLI/help/manuals, logs/config records, structured formats and shared training artifacts, module reuse/file placement, workflow Skill, test organization/pruning, and full supported-module acceptance.
- **Scope discipline:** The plan does not prescribe new product features, universal abstractions, default/behavior changes, blanket compatibility shims, or an arbitrary package-wide rewrite. Structural changes require evidence and behavior tests.
- **Open implementation decisions:** Exact logging serialization (plain structured lines versus JSON Lines/hybrid), detailed normative document ownership, artifact schemas/paths, test target directory names, and migration batch order are selected per topic: Task 4 Step 1 proposes the logging/output owner; Task 5 Step 1 proposes the artifact/table owner. Neither was selected by Task 1.
- **Validation:** Each migration batch gets focused checks and operator audit/acceptance before proceeding. Any broader final gate occurs only after these incremental acceptances; it supplements rather than replaces them.
- **Approval boundaries:** This plan authorizes only read-only scope inspection and preparation of the proposed inventory for review. Creating the ledger file requires approval of its scope/order; every normative topic/template then requires explicit approval before implementation, followed by acceptance of each migrated module batch after targeted audit. Approval of this plan does not authorize production changes or migrations.
