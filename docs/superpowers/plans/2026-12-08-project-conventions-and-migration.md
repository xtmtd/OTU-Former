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
- The conversation-approved supported surface is the runtime-registered CLI tree and its reachable workflows, plus their repository-owned docs, examples/scripts/Skills, tests/fixtures, and artifacts. Inventory archived/deprecated material separately; do not migrate it unless an in-scope supported workflow consumes it.
- Shared contracts (such as logging, output safety, checkpoint and reporting formats) are in scope through every CLI/workflow row that uses them; link producer/consumer relationships to those rows rather than creating an independent scope solely because a contract is shared.
- Standalone Python APIs not reached by an in-scope CLI workflow are excluded unless documentation or an explicit project commitment identifies them as supported interfaces; surface any such API for a separate scope decision before adding a row.
- An approved-scope migration row is one runtime command leaf/workflow. A **batch** groups a small set of approved rows sharing one approved contract and deliverable, named before edits; do not combine independently reviewable rows just for convenience.
- Migrate every in-scope row. External consumers cannot be proven absent by repository search: record search locations and remaining uncertainty per artifact, and ask the operator to explicitly accept residual external-consumer risk or require a compatibility/migration measure before that row passes. Only the operator may accept that residual risk.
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

Approval of this plan authorizes no migration work. Task 1 begins with read-only inspection only: prepare a candidate supported-scope boundary, module/artifact map, and proposed batch order in the conversation without creating or modifying a file. Present these for operator approval. Only after that approval may the inventory ledger be created and completed. The feature freeze begins later, only when the operator explicitly authorizes convention implementation/migration. Review the completed ledger and proposed ordering with the operator before that authorization. Before each batch, name its ledger row IDs, accountable owner, in-scope changes, exact focused checks, and objective pass conditions. For every convention area, submit a concise proposal with examples, affected ledger rows, and documents; wait for explicit approval before changing the normative rule/template. Then migrate one named batch, run focused checks, inspect outputs/diffs, and record row-level evidence and findings. A batch passes only when every included row meets its stated contract, its focused checks pass, audit findings are resolved, and the operator accepts any residual external-consumer risk; a blocker must remain unaccepted. Update each row with changed paths, evidence, findings, and acceptance status, then verify every row assigned to the current topic is either accepted or explicitly blocked with operator-agreed disposition. Obtain operator acceptance before another batch or topic. Break broad areas into smaller batches whenever independently reviewable. The plan owner may propose sequencing, but must not silently decide unresolved user-facing contracts.

## Files and Ownership Map

The exact set of normative files is finalized in Task 1 after checking contents and current cross-links; do not create duplicate documents merely to match this preliminary map.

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

- [ ] **Step 1: Inspect read-only and present candidate scope/order.** Enumerate runtime command leaves, shared contracts, relevant package boundaries and evidence sources; present the candidate supported-scope boundary and batch order in the conversation. Do not create or edit the inventory file yet.
- [ ] **Step 2: Obtain explicit approval of the candidate scope/order.** Resolve scope questions and present any known external-consumer uncertainty. Wait before writing the ledger.
- [ ] **Step 3: Create the approved migration ledger.** Give each row a stable ID; in-scope rationale; command/module owner; current state; target contract; linked docs, artifacts, producers/consumers/tests; external-consumer search scope and uncertainty; proposed batch; validation commands; and status (`not assessed`, `ready`, `in progress`, `blocked`, `accepted`).
- [ ] **Step 4: Inventory runtime logs/artifacts by writer and consumer.** For each workflow list paths, format, writer, reader/consumer, fields/columns, overwrite/resume/failure semantics, and final/intermediate/optional/ephemeral status. Search source, docs, tests, fixtures, examples, Skill references, and scripts; record external uncertainty.
- [ ] **Step 5: Inventory tests, helpers, and normative statements.** Record test ownership, duplication candidates, source-text/monkeypatch coupling, fixtures, environment needs, and protected safety/recovery coverage. Map current specs/policies/docs/Skills to proposed normative owners and mark stale, superseded, binding, or unresolved with evidence.
- [ ] **Step 6: Complete and review the ledger with the operator.** Confirm every in-scope runtime CLI workflow has a migration row; link each shared contract to all applicable workflow rows and record its producers and consumers without creating a separate scope row solely for that contract. Ensure workflow rows have owners/batches/validation/pass criteria, and external uncertainty has bounded evidence plus an explicit risk decision or remains blocked. Obtain operator approval of the completed ledger and batch ordering before convention work.

**Acceptance:** The first deliverable is a read-only candidate scope/order proposal; it creates no file. After the operator approves that proposal, create the ledger. The ledger is accepted for migration planning only when every in-scope runtime CLI workflow has a row with linked evidence, accountable owner, proposed batch, and objective pass criteria; every shared contract is linked to all applicable workflow rows with its producers and consumers recorded, but does not receive a separate scope row solely because it is shared; and the operator approves the completed scope/order. A migration row is accepted only after its target contract is met, named focused checks pass, audit findings are resolved, and the operator accepts external-consumer residual risk; missing evidence/prerequisites means `blocked`, never complete. External search is bounded to repository source, docs, tests, fixtures, examples, Skills, scripts, and operator-identified consumers; residual uncertainty goes to the operator for risk acceptance or mitigation, not an unbounded search.

### Task 2: Discuss, Approve, and Consolidate Architecture Rules

**Files:**
- Modify: `docs/superpowers/specs/2026-03-29-otuformer-design.md`
- Modify only owners identified by Task 1, starting with `docs/superpowers/specs/2026-11-07-development-testing-policy.md` and `docs/superpowers/specs/2026-11-07-training-modularity-cli-testing-design.md` where needed.
- Test: `tests/test_docs.py` and tests asserting design-policy links/required sections.

- [ ] **Step 1: Present the architecture-rule proposal to the operator.** Discuss package/module responsibilities, dependency direction, CLI/core boundary, shared-code promotion and file-placement criteria, and historical `ref/` scope. Do not edit normative documents until this topic is explicitly approved.
- [ ] **Step 2: Write the approved master architecture rules.** State package/module responsibilities, allowed dependency direction, CLI/core boundary, shared-code promotion criteria, file-placement criteria, and prohibited dumping-ground/universal-framework patterns. Include actual package areas and distinguish historical `ref/` material from supported package code.
- [ ] **Step 3: Define authority and conflict handling only for this architecture topic.** The master design owns short global principles and links to the single detailed owner for each policy. Detailed specs own rationale/contracts; command docs own current user-facing CLI facts; runtime schema/CLI owns executable truth; plans own migration actions/status. Do not revise help, logging, artifact, Skill, or test rules under this task; defer those to their approved topics.
- [ ] **Step 4: Audit coverage and present this topic for acceptance.** Run focused documentation/link tests and review the diff against the approved topic. Expected: links resolve and each architecture/global rule has one normative owner. Update linked ledger rows and confirm each is accepted or explicitly blocked with operator-agreed disposition. Stop for operator acceptance; do not start Task 3 until accepted.

### Task 3: Discuss, Approve, and Migrate CLI Help and Command References

**Files:**
- Modify: the existing documentation-conventions spec selected as detailed owner.
- Modify: `README.md`, `README.cn.md`, `docs/commands/*.md`, paired `.cn.md` files as inventory requires.
- Modify: relevant CLI help declarations and `tests/test_docs.py`, `tests/test_cli_smoke.py`, and command-specific help tests where rules require them.

- [ ] **Step 1: Present the CLI/help/manual proposal.** Specify help content boundary, examples, parameter template, command-page sections, Usage/Examples distinction, and version-history handling. Discuss conflicts with the current conventions spec; wait for explicit approval before editing rules, templates, CLI help, or manuals.
- [ ] **Step 2: Implement the approved convention and focused validators.** Keep compact purpose/examples/options/help pointer and safety warnings. Define a consistent parameter template and corpus-based bilingual/runtime coverage checks.
- [ ] **Step 3: Migrate one explicitly approved command/help batch.** Update only the command manuals and related runtime help named in the agreed batch. Preserve command-specific details.
- [ ] **Step 4: Audit and accept the batch.** Run the documentation checks, global CLI discovery/smoke checks for cross-command changes, and help tests for command leaves named in the batch (for example, `tests/test_segment_help.py` only when segment help changes). Review rendered help, bilingual docs, option coverage, and diff; update linked ledger rows with evidence/status and account for every CLI/help row at topic completion. Stop for operator acceptance before another batch/topic.

### Task 4: Discuss, Approve, and Migrate the Logging Contract

**Files:**
- Create or revise one detailed logging/output convention owner, chosen in Task 1 (prefer consolidating in existing output-safety design if it remains a coherent owner; otherwise create a focused convention spec and link it).
- Modify: `src/otuformer/utils/logging.py`, command logging/reporting owners identified by inventory, and contract tests such as `tests/test_segment_logging.py`, `tests/test_output_safety.py`, and new narrowly scoped tests if needed.

- [ ] **Step 1: Present the logging proposal and sample records.** Discuss terminal/persistent output, timestamp/timezone, command/level/stage/event/status/message fields, requested/effective/inherited config, failure/redaction, and serialization. Include simple, training, and `cluster`→`annotate` examples; wait for explicit approval before changing contracts or writers.
- [ ] **Step 2: Specify the approved contract and add focused tests.** Define persisted events, canonical fields/order, config provenance, missing/not-applicable states, progress exclusion, and failure state; test these plus the parser consumer.
- [ ] **Step 3: Migrate one explicitly approved logging batch.** Update only the named writers/readers, preserving output safety and resume behavior.
- [ ] **Step 4: Audit and accept the batch.** Run affected logging/output tests, inspect logs and diffs, update linked ledger rows, and account for all assigned log writer/reader/consumer rows at topic completion. Stop for operator acceptance before the next batch/topic.

### Task 5: Discuss, Approve, and Migrate File Formats and Training Artifacts

**Files:**
- Modify/create detailed owner from Task 1 for artifact and table contracts; link from the master design.
- Modify: training writers and report consumers found in inventory, expected to include `src/otuformer/training/reporting.py`, pretrain/finetune orchestration, downstream train/predict/evaluate reporting, docs, and tests.

- [ ] **Step 1: Present format/artifact proposals with before/after examples.** Show format boundaries, shared training artifact meanings, affected consumers, and migration cost. Wait for explicit approval before changing artifact paths or schemas.
- [ ] **Step 2: Specify approved format/artifact contracts.** Define CSV encoding/headers/identity/order/units/missing values/precision and shared train/predict/evaluate semantics; record per-writer paths and confirmed readers.
- [ ] **Step 3: Test and migrate one explicitly approved writer/workflow batch.** Cover schemas, missing values, checkpoint/resume/handoff as applicable; change only the named batch.
- [ ] **Step 4: Audit and accept the batch.** Run focused tests and inspect files and consumers; update linked ledger rows and account for all assigned producer/consumer/output rows. Stop for operator acceptance before the next batch/topic.

### Task 6: Discuss, Approve, and Migrate Reusable Architecture and File Placement

**Files:**
- Modify: package modules only where Task 1 identifies a concrete duplicated behavior, invalid dependency direction, misleading ownership, or necessary convention compliance.
- Modify: architecture rules and focused import/ownership tests if an actual invariant needs enforcement.

- [ ] **Step 1: Present evidence for proposed structural changes.** Cite concrete shared behavior/callers or dependency violations and obtain explicit approval before code moves.
- [ ] **Step 2: Apply one approved structural change.** Reuse existing owners, avoid generic frameworks, update callers/exports/tests/docs, and preserve validation/error handling.
- [ ] **Step 3: Audit and accept that change.** Run affected behavior and CLI import/startup tests; inspect dependency direction and entry points, update linked ledger rows, and wait for operator acceptance before another change. At topic completion account for every architecture/reuse row; record justified no-change findings.

### Task 7: Discuss, Approve, and Migrate Workflow Skill and References

**Files:**
- Modify: `skills/otuformer-workflow/SKILL.md`
- Modify: `skills/otuformer-workflow/references/*.md`
- Modify: `docs/superpowers/specs/2026-09-30-otuformer-workflow-skill-design.md`, `tests/test_workflow_skill.py`, and schema/export tests if affected.

- [ ] **Step 1: Map and present proposed Skill changes.** Classify approval/safety, generic CLI procedure, and task-specific interpretation rules; identify stale material and obtain explicit approval before editing.
- [ ] **Step 2: Migrate one approved Skill/reference batch.** Keep generic approval/schema/output-protection/reporting rules in the core; update only agreed references.
- [ ] **Step 3: Audit and accept the batch.** Run `python -m pytest tests/test_workflow_skill.py tests/test_cli_schema.py tests/test_docs.py -q` plus affected checks; inspect links and claims, update linked ledger rows, and account for every Skill/reference row at topic completion. Wait for operator acceptance before another batch.

### Task 8: Discuss, Approve, and Reorganize the Test Corpus

**Files:**
- Move/modify tests and fixtures under `tests/` based on the Task 1 ownership map.
- Modify: `pyproject.toml` only if a necessary, explicit discovery/configuration change is approved by repository evidence; preserve default full-suite collection.
- Modify: `tests/test_docs.py` or focused inventory checks to validate the new organization.

- [ ] **Step 1: Present target layout and deletion candidates.** Show behavior ownership and replacement evidence; obtain explicit approval of the organization and each deletion/merge set before editing.
- [ ] **Step 2: Reorganize one approved thematic batch.** Update imports, collection, node IDs, links, scripts, and references. Keep recovery, safety, scientific, and real integration behavior protected unless an equivalent replacement is approved.
- [ ] **Step 3: Audit and accept the batch.** Run moved/changed tests and collection checks; compare coverage, review deletion evidence, and update linked ledger rows. Wait for operator acceptance before the next batch. Test-directory restructuring is optional: do it only where the inventory demonstrates a concrete navigation, ownership, duplication, or maintenance problem; otherwise retain the current layout and record that decision. At topic completion account for every test/fixture row. After all accepted batches, compare final collection against baseline; collection is not a pass result.

### Task 9: Complete Migration Acceptance and Lift the Feature Freeze

**Files:**
- Modify: migration ledger from Task 1; final links/status in master design and detailed policies.
- Test: focused verification from each ledger row plus the required final gate.

- [ ] **Step 1: Walk every supported command/workflow row after all per-topic approvals and batch acceptances.** Confirm CLI help/manual, inputs/outputs, logs, artifact contracts, Skill coverage (where relevant), tests, safety/resume semantics, and known consumers meet normative owners. Record exact test commands and results. This final pass does not replace incremental audits.
- [ ] **Step 2: Resolve all exceptions.** Every exception must name the differing behavior, reason it cannot yet follow the standard, affected consumers, risk, owner, and a condition/date/event for review. No silent “not migrated” rows.
- [ ] **Step 3: Check generated/public surfaces.** Verify runtime CLI tree and option coverage against bilingual docs; verify workflow Skill links/schema export; validate output/log parsers and key schemas; run documentation tests and module-specific focused tests.
- [ ] **Step 4: Run the approved final regression gate after all incremental acceptances.** Follow `docs/superpowers/specs/2026-11-07-development-testing-policy.md`; report environment/device limitations separately. If a required prerequisite is unavailable, final acceptance remains open. This gate does not replace, defer, or batch any per-topic or per-module audit.
- [ ] **Step 5: Request and record explicit freeze-lift confirmation.** Only after every in-scope ledger row is accepted, no unresolved blocker remains, and the required final gate passes, present the evidence and request the operator's explicit confirmation to lift the freeze. Until that confirmation is received, the freeze remains in effect. Only then update the ledger/master design to record the lift and permit new module development. Do not infer authorization to commit, release, or change versions.

## Plan Self-Review

- **Coverage:** This plan covers master architecture and authority, CLI/help/manuals, logs/config records, structured formats and shared training artifacts, module reuse/file placement, workflow Skill, test organization/pruning, and full supported-module acceptance.
- **Scope discipline:** The plan does not prescribe new product features, universal abstractions, default/behavior changes, blanket compatibility shims, or an arbitrary package-wide rewrite. Structural changes require evidence and behavior tests.
- **Open implementation decisions:** Exact logging serialization (plain structured lines versus JSON Lines/hybrid), final normative document ownership, artifact schemas/paths, test target directory names, and migration batch order are evidence-dependent outputs of Tasks 1–5, not silent assumptions.
- **Validation:** Each migration batch gets focused checks and operator audit/acceptance before proceeding. Any broader final gate occurs only after these incremental acceptances; it supplements rather than replaces them.
- **Approval boundaries:** This plan authorizes only read-only scope inspection and preparation of the proposed inventory for review. Creating the ledger file requires approval of its scope/order; every normative topic/template then requires explicit approval before implementation, followed by acceptance of each migrated module batch after targeted audit. Approval of this plan does not authorize production changes or migrations.
