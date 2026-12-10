# CLI Output and Run Logging Design

**Status:** Approved 2026-12-10 as the project's normative owner of CLI output and run logging. Batch 1 (shared logger contract, initially proposed with UTC log-line timestamps) was authorized and implemented; the approved timestamp decision was later amended to local time with an explicit offset. Command-family batches are recorded as historical execution evidence in the migration plan; implementation and test evidence do not imply operator acceptance, which remains pending per batch.

**Coverage:** this document fixes cross-command structure, lifecycle, and failure rules. Per-command metric/summary fields are appended by the approved batch proposals; until a batch's field table is approved and attached, that command's existing log fields remain the contract.

## Intent

Give every supported CLI workflow a predictable screen experience and a useful, compact, durable run log without treating logs as a second metrics database. This contract serves CLI users, maintainers diagnosing runs, and the `otuformer-workflow` Skill inspecting current runs. It consolidates the project-level rules currently spread across master design §2.3, command implementations, manuals, tests, and Skill references.

## Goals

- Make progress, configuration, lifecycle, diagnostics, and final products consistently discoverable.
- Keep progress refreshes and high-volume per-item success chatter out of persistent logs.
- Preserve essential scientific metrics and failure evidence in the existing logs and structured artifacts.
- Keep output-safety and resume guarantees intact, preserve existing log paths, and retain compatibility with historical `cluster.log` files consumed by `annotate`.
- Specify observable behavior so focused tests can enforce it across command families.

## Non-goals

- Do not change scientific behavior, metric definitions, checkpoint cadence, resume semantics, artifact schemas, or CLI defaults as a side effect of output formatting.
- Do not add JSONL, a persistent progress database, a universal event framework, a new global log directory, or per-invocation log filenames.
- Do not move structured products (CSV, JSON manifests, checkpoints, plots, batch identifiers) into `logs/`.
- Do not force `doctor` or `update` to create persistent run logs.

## Approaches considered

1. **Readable text logs plus current structured metrics/artifacts (proposed).** Define one readable line/block convention while leaving dense metrics and per-item detail in their existing CSV/JSON outputs. Lowest migration and duplication cost; structured products remain authoritative for their schemas.
2. **JSONL as the persistent event format.** Easier for generic parsers, but poorer direct readability and a larger producer/consumer migration, including `cluster`→`annotate`.
3. **Text and JSONL side by side.** Serves both readers, but duplicates every event and creates a long-term consistency obligation with no established consumer need.

The proposed choice is approach 1 because the existing CLI and Skill already inspect readable logs and command-specific artifacts.

## Scope and ownership

The proposed contract covers terminal output for all 21 supported CLI leaves and persistent run logs for leaves that create analysis/product output directories. `doctor` and `update` remain terminal-only by default. Preflight rejection remains a concise terminal error and must not create or mutate the output directory merely to write a log. Existing accepted behavior remains authoritative until approval.

This document is the normative owner of that contract. The master design states the project-level invariants and links here. Output-safety/resume designs retain ownership of directory mutation, overwrite, resume, and partial-output safety. Artifact designs retain ownership of CSV/JSON/checkpoint schemas and meaning. Command manuals and the Skill explain user-relevant locations and interpretation; they do not duplicate this full normative contract.

## Locations, names, and run boundaries

- Persist each command's run log at `<out_dir>/logs/<existing-command-log-name>.log`.
- Keep existing names. `downstream classify` flattens to `downstream-classify-<operation>.log`; `downstream segment` uses the established `downstream-segment-<operation>.log` and omits the `semantic` path component. Preserve each established filename rather than assuming every nested CLI segment appears in the name. The filename is not the command identity; the recorded `Command:` remains the replayable CLI invocation.
- Preserve `extract.log` as the shared log for its current extraction modes. Preserve existing per-command append/truncate behavior as determined by the command's output-safety and resume contract; do not introduce a second path or rotate logs as part of this task.
- The run boundary begins only after command-specific validation and output-safety preflight have succeeded and the command deliberately enters its execution/output-preparation phase. A rejected preflight has no run-log segment and must leave the output directory unchanged. Once this boundary begins, failures during log initialization, provenance capture, preparation, execution, artifact publication, or finalization are failures of that invocation; report them to the terminal and, when the log can be opened, persist them there. Do not claim that a run started if no run boundary was successfully written.
- Every invocation that starts persistent logging has a distinct run boundary, including append/resume invocations. Record package version, best-effort project Git commit with dirty-state hint (or `unknown`), and a start timestamp carrying its UTC offset. These are diagnostic provenance hints, not a content hash. Do not dump the environment or arbitrary dependency state under this contract; a feature-specific provenance artifact may define additional fields.
- Approved format (batch 1, amended 2026-12-10 on operator preference): every persisted line starts with `[YYYY-MM-DDTHH:MM:SS±HH:MM] ` — bracket-wrapped ISO 8601 in the machine's local zone carrying its explicit offset, whole seconds, no fractional part, one space after `]`. It applies to event lines, to every line of a multi-line JSON block, and to the provenance header. Progress refreshes and post-close terminal-only messages are neither timestamped nor persisted. Consumers strip the prefix up to the first `"] "` (the rule `delineation.annotate._strip_log_prefix` already follows) and never match the timestamp's digits or offset; historical logs carrying local `[YYYY-MM-DD HH:MM:SS] ` prefixes stay readable. This rule covers log lines only: timestamps inside structured artifacts (for example `run_provenance.json` `started_at`) remain owned by their artifact designs.

## Screen and persistent content

The screen and persistent log should use the same semantic records. The screen may additionally render live progress. Preserve established per-command presentation contracts unless a named migration batch approves a change.

### Multi-line structured blocks

Arguments and configuration are JSON, never Python `repr`. Record shape follows
the record's class, not its size, and this is the default form every family's
batch converges to:

- **Structured record** (dict/list payload): bare `Title:` line, then multi-line
JSON with UTF-8, two-space indentation, double quotes, `sort_keys` ordering and
JSON-compatible path strings. Writers use the shared `log_block(title, payload)`
helper so the shape cannot drift.
- **Scalar record**: `Title: value` on one line, never JSON-wrapped (for example
`Resolved device: cpu` and `Augmentation profile: baseline`).
- **Event record** (`[Info]`, `[Warning]`, `[Stage]`, `[Metrics]`, `[Error]`,
`[Saved]`, `[Phase]`, `[Resume]`, `[UMAP]`): one line, never a multi-line payload
and never a full config dump; keep a summary and let the structured artifact
carry the detail. A generic `key: value` renderer must not flatten a mapping into
the event line: render a mapping as a block, a list as its count, and scalars as
`[Info] key: value`. When a list is reduced to a count, the same record must name
the artifact that holds the per-item detail (for example `prediction_manifest.json`
or `retry.csv`), so a failure is never reduced to an unexplained number.

Titles, keys and consumer semantics stay stable. Deviations from this class rule
are legacy exceptions that the owning family's approved batch converges; they are
not a second contract. The class rule itself, and the batch records that adopted
it, are the approved contract from 2026-12-10: they replace the earlier stance
that whatever shape a writer already emitted was normative. Each converted
record is listed in its batch entry so a reviewer can tell an approved shape
change from drift. Recorded on 2026-12-10: pretrain's six single-line config
records (`Resolved dense config`, `Patch config`, `SSL config`, `Relational target
config`, `Relational queue config`, `Teacher temperature schedule`) and finetune's
`[Info] Effective loss config` became structured blocks. A block title is never
reused for prose: `Resolved:` always carries a JSON block, and a branch with no
resolved configuration emits no `Resolved:` record.

For any proposed block migration, the batch proposal must name the exact existing title(s), producer, consumer, docs, and tests before choosing a target vocabulary. Do not impose a third generic title family. `Parameters:` preserves CLI-facing keyword spellings and its established null semantics; note the finetune exception below rather than interpreting it as request-only. `Requested settings:` / `Effective settings:` preserve their two-part semantics. `Resolved:` is already used by extraction and must retain its command-specific contract. The proposed sparse `Config sources:` block is optional and requires explicit family-level approval; it must not silently replace existing records or invent provenance fields.

`finetune` is an established exception: its `Parameters:` block combines CLI values with effective `loss`, `subcenters`, `compact_weight`, and `supcon_temperature`; for resume/pseudo rounds, inherited settings are substituted into the displayed record. Preserve this behavior unless an explicitly approved finetune batch changes it, and ensure the block or adjacent record makes inheritance distinguishable from CLI defaults. Its resolved loss echo means an inapplicable option can be `null` rather than its parser default.

Established record catalog and value forms (moved here from master design §2.3;
titles and keys unchanged by the block-form rule):

- `Command:` replays the CLI option spelling (`--disable-embedding-metrics`, not the derived `compute_embedding_metrics`) and POSIX-shell quotes values containing spaces.
- Keyword spellings stay CLI-facing: `auto` and `none` are not replaced by resolved values.
- Values keep the form the command holds at print time: `pretrain`/`finetune` log parsed integer sizes, `extract`/`export` log the option text, so `"224"` stays a string.
- Existing resolved records stay as implemented: `Patch config:` (requested/resolved mask ratio), `SSL config:`, `Resolved dense config:`, `Relational target config:`, `Teacher temperature schedule:` (its warmup ratio is schedule provenance, not a bundle key), `Resolved device:`, and augmentation profile/configuration records. The ONNX path records `cpu (onnxruntime CPUExecutionProvider)`.
- `Patch config:` reports options the selected `patch_loss` does not use as `null`, meaning "not applicable", not "not supplied".
- Checkpoint payload and `config` contents are not log records; they are owned by X-07. The finetune echo above is the one established request/resolved mix.

`null`, omission, inactive, and not-applicable have distinct meanings. Preserve each existing record's established meaning and document family-specific differences; never infer one meaning from another record family. Do not add source wrappers around every scalar. Do not dump environment variables or arbitrary internal objects.

### Single-line records

Keep operational events on one timestamped line. Existing labels include `[Info]`, `[Warning]`, `[Stage]`, `[Metrics]`, `[Error]`, `[Saved]`, `[Phase]`, `[Resume]`, and `[UMAP]`; preserve their current meanings unless a named batch approves a grammar change. `[Phase]` is owned by shared `training/runtime.py` and any grammar change belongs to the training batch; `[UMAP]` is extract-only; `[Resume]` spans segment and classify. The list is an observed baseline, not guaranteed exhaustive. Each batch proposal owns the exact current-form table for its writers, including any other labels, maps proposed changes, and adds exact tests before migration; there is no established `[Run]` record.

```text
[Info] Segment train: epoch_complete epoch=3 total=0.2314
[Saved] checkpoint: runs/example/SSL_epoch_0003.pth
```

Record meaningful stage starts before slow work, stage outcomes, warnings/fallbacks, checkpoint save/removal/resume actions, metric summaries, and final status. Preserve command-specific domain terms and units; do not invent or recompute a metric solely for logging.

Current `TeeLogger` writes the approved local-time-with-offset `[YYYY-MM-DDTHH:MM:SS±HH:MM] ` prefix on new lines; earlier lines keep whichever prefix they were written with and stay readable. Keep the timestamp outside the record body so consumers can strip it without changing payloads.

## Progress and metrics

- Progress bars, spinners, ETA/rate refreshes, carriage-return rewrites, and progress-bar postfixes are terminal-only. Emit them only when the existing terminal capability policy allows. Never persist refresh frames or strip an entire mixed write containing useful output as a progress-detection shortcut.
- Propose one concise summary per completed epoch for pretraining/fine-tuning while preserving current output until the migration batch is approved. The proposal must list exact existing fields, source metric artifact, cadence, and tests for each family. Existing domain JSON blocks may be single-line; changing their serialization is an explicit training/extraction migration decision. Preserve method-specific metric semantics and do not fill in inapplicable values with zero.
- Do not mirror routinely sampled per-step metrics to text logs. Keep the existing sampled step metrics in their current metrics CSVs, without changing sampling interval or computation. Record important anomalies or non-routine transitions regardless of routine metric cadence.
- Record evaluation results and best-checkpoint changes when they happen. Metric files remain authoritative for dense metric series.
- The Task 4 command-family proposal must enumerate each command's required epoch/final metric summary fields and already-existing metric file, rather than assuming one metric vocabulary fits all commands. That table is part of this design's coverage: it states field name, meaning, source artifact or resolved record, applicability and null rule, cadence, and exact test node. Attach it to the batch proposal before editing any writer; until then the command's current fields are the contract.

## Warnings, batch outcomes, and failures

- Do not log one success event per image/object/item. The terminal progress view and final aggregate communicate normal batch work; existing manifests/tables remain the per-item source of truth.
- Persist counts and concise causes for skipped, unsupported, failed, or degraded work, and point to the existing manifest/report/table that contains per-item detail. If there is no detail artifact, preserve bounded identifying context and cause in the log; do not silently drop a failure.
- Always record failure stage, status, exception/error category, and concise reason after execution starts. Expected input/validation failures and user interruption stay concise. Unexpected execution exceptions include a traceback in the persistent log. The current supported local CLI configuration has no identified token/password fields; do not add a general redaction framework or emit environment-variable values. If a future in-scope option/config can carry credentials, its batch proposal must define redaction before logging that value. Do not dump arbitrary environment/config state.
- `KeyboardInterrupt` is `interrupted`, not generic `failed`; preserve already completed evidence and do not report success. Keep preflight errors outside the run log when doing so would create/mutate output before validation.
- Catch and classify logging/finalization/publication failures consistently. A finalization or provenance write failure must not leave a prior success line as the apparent final state. Restoration/cleanup failures are reported without masking the primary error.

## Final products and terminal state

For commands whose result is known before log close, record elapsed time, concise command-specific outcome counts/metrics, validated products, and a final run status before closing. Do not write success until that command's finalization, publication, and required provenance checks have succeeded. Where a command publishes its run record (`run_provenance.json` or an equivalent envelope) only after closing/hashing the log, preserve its established ordering and make the post-close confirmation terminal-only.

Status authority: the `status` in a published run record is authoritative for the invocation. A log status line written before close describes only the state then known and must never contradict the published record. When a command publishes no run record, its single final log status line is authoritative.

Failure expression: if log close, hashing, provenance publication, or another finalization step fails, the run is `failed` or `interrupted` — never `completed` — the failure is reported on the terminal, and no success message is printed. When no run record can be published at all, absence of the record plus the terminal failure is the evidence; do not reopen a closed or hashed log to record it, and do not claim success.

- List each primary file artifact by path using one `[Saved]` record per file.
- For high-volume output, record only the relevant directory path; do not recursively enumerate files, scan solely to count them, or add file-count requirements.
- On failure/interruption, distinguish complete products from partial/unverified output. Never label a partial directory as a completed product. Preserve the command's established partial-output and overwrite/resume behavior.
- Persist run outcome and product records before log closure where the established lifecycle permits. Preserve extraction's established sequence where the published record includes the log (the spatial publication path, `include_log=True`): close the log, hash its final bytes into `run_provenance.json`, then print `Run record saved:` to the terminal. Branches that publish a record without hashing the log keep their own established order. That post-close confirmation is explicitly terminal-only; never mutate a log after its bytes have been hashed into provenance.

## Compatibility and migration boundaries

- `annotate` consumes the `Parameters:` JSON block in `cluster.log`. Migrate producer and consumer in the same approved batch and continue to parse historical logs. It reads `distance`, `pca_whitening`, `pca_components`, `local_scaling`, `local_k`, and `local_k_strategy` from the log; embeddings are a separate optional `--embeddings` CLI input, never read from this log. When `--embeddings` is omitted, distance products are skipped. In particular, `local_k=0` means auto-selection and must remain `0` in the consumer input; do not substitute the effective k computed by cluster, because annotate recomputes k for its own ID set. Preserve sufficient request values to reproduce the distance computation. `delineation.annotate.resolve_embeddings_path` currently has no callers; removing or wiring it is a separate decision, not part of Task 4. A direct parser/consumer test must assert the exact logged values and derived result.
- Do not infer absence of external log consumers from repository search. Keep existing paths, names, append semantics, domain keys, and artifact contracts by default. Any proposed break requires a specific compatibility decision at the affected batch gate.
- Existing progress writers that bypass shared `progress()` or use stderr/stdout need explicit review; do not rely solely on character-pattern filtering in `TeeLogger`.

## Proposed Task 4 migration sequence

The migration plan remains authoritative for approval gates and row-level acceptance. The 21 runtime leaves in the inventory define the CLI surface: CLI-01 `doctor`; CLI-02 `pretrain`; CLI-03 `finetune`; CLI-04 `extract`; CLI-05 `cluster`; CLI-06 `annotate`; CLI-07 `diversity`; CLI-08 `cam`; CLI-09 `export`; CLI-10 `update`; CLI-11 `downstream measure`; CLI-12..CLI-17 `downstream classify {train,predict,retrieve,knn,calibrate,evaluate}`; CLI-18 `downstream segment discover`; CLI-19..CLI-21 `downstream segment semantic {train,predict,evaluate}`. Persistent run-log migration covers CLI-02..CLI-09 and CLI-11..CLI-21, with CLI-05→CLI-06 treated as one producer-consumer batch. CLI-01 and CLI-10 receive terminal-output contract review only. The inventory's X-05 row has an appended source-verified writer/reader baseline; it must be reconciled against all source call sites and exact test nodes before Task 4 batch proposals. At minimum, the inventory names shared logging/progress helpers; CLI log writers; downstream measure, segment, and classify lifecycle writers; training display/report writers; embedding/extractor direct progress; all output `logs/*.log` paths (including CLI-04/07/08/11); and the `cluster`→`annotate` reader. Any unenumerated call site or unverified test mapping remains an explicit prerequisite gap. Each batch proposal must enumerate exact ledger paths and tests. Candidate work is serial; each batch requires its exact paths, linked inventory IDs, focused checks, expected assertions, operator approval, and acceptance before the next batch.

1. **Contract and shared logger:** after approving this design, update the master pointer and Task 4 gates; add focused format/timestamp/progress/terminal-lifecycle contract tests and adapt the shared logger only as necessary. Treat timestamp conversion to the approved local-time-with-offset format, new block formats, and writer behavior changes as named contract changes. No whole-project writer migration in this batch unless explicitly listed.
2. **Training and extraction:** `pretrain`, `finetune`, and the multiple `extract` entry points; verify established per-command block titles, request/resolved distinctions, epoch summary fields, checkpoint events, resume append, and progress exclusion. Explicitly decide and test whether single-line domain JSON records move to multi-line form. Preserve extraction's post-close `Run record saved:` sequence after log hashing.
3. **Cluster → annotate producer/consumer pair:** migrate together; test new and legacy parser input, replayable invocation, and stable request-semantic consumer values (`distance`, PCA options and local-scaling options), including `local_k=0` automatic recomputation. Embeddings are a separate optional `--embeddings` CLI input, never read from the log; when omitted, distance products are skipped. `resolve_embeddings_path` is currently uncalled; removing or wiring it is a separate decision, not part of Task 4. Do not drive annotate from the resolved/effective k. Verify final products and error cases.
4. **Other top-level product commands:** `diversity`, `cam`, `export` (and any in-scope writer confirmed by inventory); verify warnings/errors, final products before close, and their output safety.
5. **Downstream classify:** migrate shared classify runner and all six leaves as a family; preserve preflight/output safety, resume append, direct status and artifact records.
6. **Downstream segment and measure:** migrate both domain lifecycles as a batch only if the approved proposal shows their assertions and finalization semantics can be reviewed together; otherwise split into separate segment and measure batches. Verify stderr capture, live events, partial outcomes, finalization and provenance failures, and directory-only batch outputs.
7. **Public guidance and acceptance:** update bilingual README and applicable command manuals plus the workflow Skill/design references to the accepted paths, progress behavior, run states, troubleshooting, and artifact interpretation. Run only the focused documentation/Skill checks named in the approved proposal; do not claim Task 4 complete until every assigned X-05/CLI row is accepted or explicitly blocked by operator-approved disposition.

This numbered sequence is the initial candidate order, not an execution record or authorization; it does not reflect the actual order in which later batches were implemented. The migration plan records historical batch execution, linked CLI/X-05 rows, test evidence, and pending acceptance separately. First extend and audit X-05 writer/reader coverage; inventory row membership and exact path/test lists must then be fixed in the corresponding Task 4 Step 1 proposals before runtime edits.

## Validation design

Use focused tests to pin, at minimum: each existing block title and JSON layout before/after any approved migration; request/resolved/source distinctions and path serialization; the exact `[YYYY-MM-DDTHH:MM:SSZ] ` prefix on event lines and every line of a multi-line block, with historical local-prefix logs still parsed; separate appended run boundaries; no progress refresh leakage under TTY and non-TTY; epoch and domain summary records; expected error, unexpected traceback, and interruption states; the published run record's status remaining authoritative, with no `completed` record, persisted success line, or terminal success after a finalization, log-close, hash, or publication failure; final artifact records before close, with extraction's terminal-only post-close provenance confirmation preserved; no output mutation on preflight rejection; new and legacy `cluster.log` parsing through `annotate`, including the `local_k=0` sentinel and recomputed result; and existing log path/append/overwrite behavior. Select exact test files/nodes per batch under the development testing policy. A command passes only when required assertions execute and pass; skipped required assertions are not acceptance.

## Decisions for the implementer after approval

The implementer may select the smallest shared helper/logger changes that meet these observable contracts, preserve command ownership and output safety, and avoid broad refactoring. The implementer must not infer metric fields, applicability/null semantics, changed filenames, or compatibility policy: resolve those in the row-specific batch proposal and obtain operator approval first.
