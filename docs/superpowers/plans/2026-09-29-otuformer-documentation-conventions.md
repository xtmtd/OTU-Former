# OTU-Former Documentation Conventions — v0.10.1 Landing Plan

Date: 2026-09-29
Status: Historical execution proposal, extracted on 2026-12-05; this move does not authorize execution, version changes, commits or tags.

Source: [Documentation conventions design](../specs/2026-09-29-otuformer-documentation-conventions-design.md).
Standing documentation rules remain in that design. The original section numbers
are retained for historical references; paths in quoted target-document examples
remain relative to those target documents. Only direct design links were rebased.

## 8. Landing plan for v0.10.1

### 8.1 README outline

Both READMEs are cut to this outline, in this order:

1. Title, language switch.
2. One-paragraph positioning.
3. `## Why OTU-Former` — four to five bullets, including the input/output
   boundary: the toolkit consumes standardised specimen images and produces
   morphological barcodes, morphOTUs, and diversity data; it does not assemble
   reads, call targets, or infer ortholog groups upstream.
4. `## Workflow Overview` — the numbered command order with command names. This
   is the early signpost, since the full table sits lower.
5. `## Requirements`.
6. `## Installation` — including the isolated-environment options.
7. `## Quick Start` — the shortest working invocation.
8. `## Doctor Command`, `## Update Command`, `## Output Safety`,
   `## Hugging Face Weights` — inlined per Section 6.2. The Update section lists
   its options (`--check`; `--yes`, `-y`); it currently omits the `-y` alias. The
   first two carry the `<a id="doctor-command">` / `<a id="update-command">`
   anchors of Section 6.3, which both the link test and the Update option check
   rely on.
9. `## Common Behaviours` — Logging, Graceful Shutdown, Device Selection, Shell
   Completion, Version.
10. `## Project Structure` — a pointer to the real directory, not to the
    design's hand-written tree:

    ```markdown
    See [`src/otuformer/`](src/otuformer/) for the current package layout and the
    [master design](docs/superpowers/specs/2026-03-29-otuformer-design.md) for
    architectural responsibilities.
    ```

    The design's Section 2.1 tree is stale today (Section 8.5), so a README
    pointing at it would replace 43 lines of duplication with a wrong answer.
11. `## Commands` — the table, with one row per command, immediately before
    `## License`.
12. `## License`, `## Contact`, `## Citation`.

Everything else moves out. Target length: at most 200 lines per README.

### 8.2 Document inventory

Ten documents, twenty files: eight command documents and two reference
documents, each with a `.cn.md` twin.

| Document | Absorbs |
|---|---|
| `docs/commands/pretrain.md` | README `### Pretrain Command`; pretrain app-help patch-loss summary |
| `docs/commands/finetune.md` | README `### Finetune Command` |
| `docs/commands/extract.md` | README `### Extract Command`; the enumerated-parameter validation note for `extract` |
| `docs/commands/cluster.md` | README `### Cluster Command` |
| `docs/commands/annotate.md` | README `### Annotate Command` |
| `docs/commands/diversity.md` | README `### Diversity Command`; the app-help metric glossary |
| `docs/commands/cam.md` | README `### CAM Command`; the enumerated-parameter validation note for `cam` |
| `docs/commands/export.md` | README `### Export Command` |
| `docs/commands/training-augmentation.md` | README `### Training Augmentation Profiles`; the augmentation contract from both app helps |
| `docs/commands/embedding-metrics.md` | README `### Embedding Metrics (v0.7.1)` |

`### Embedding Metrics (v0.7.1)` is a shared contract, not an `extract` feature.
It states that `pretrain`, `finetune`, and `extract` compute the same metrics
under the same field names, and it defines the CV fold rule, the singleton
conventions for `mAP` and `Recall@k`, the unavailable-field convention, the
cosine `Silhouette_Score`, and the v0.7.1 comparability break. Filing it under
`extract.md` would make `extract` look like the owner of training-time metrics and
would leave `pretrain` users without the shared rules, so it becomes the second
reference document (Section 4.4). `pretrain.md`, `finetune.md`, and `extract.md`
link it from their `Outputs` and `Notes` sections. The one sentence in that
section unrelated to metrics — that `cam` and `extract` validate enumerated query
parameters natively — moves into `cam.md` and `extract.md` `Notes`.

`doctor` and `update` do not get documents (Section 6.2). `## Common Behaviours`
and `## Output Safety` / `## Hugging Face Weights` stay in the READMEs.

A moved paragraph can carry a link that no longer resolves. The augmentation
section's last sentence links the augmentation design spec as
`docs/superpowers/specs/2026-09-07-otuformer-training-augmentation-design.md`,
which is correct from the repository root but resolves to
`docs/commands/docs/superpowers/...` once the paragraph lives in
`docs/commands/`. Repoint it to
`../superpowers/specs/2026-09-07-otuformer-training-augmentation-design.md` in
both language files, and change only the target, not the sentence
(Section 7.8).

### 8.3 Help edits

Exactly three app-level blocks move out, and six cross-references are repointed.
No CLI behaviour, option, or default changes. Help-text edits are limited to the
three block removals, the URL additions and repointing, the `update` example, and
the four approved per-option phrases listed below.

Blocks removed:

| Site | Change |
|---|---|
| `cli/pretrain.py` app help | Remove the `Augmentation contract:` paragraphs; keep purpose, examples, and the `pretrain` and `training-augmentation` pointers. |
| `cli/finetune.py` app help | Remove the `Augmentation contract:` and `Pseudo-label mode:` paragraphs; keep purpose, both examples, and the same two pointers. |
| `cli/diversity.py` app help | Remove the `Metrics:` glossary paragraph; keep input modes, outputs, the example, and the `diversity` pointer. |

URL pointers added (Section 5.5):

| Site | Target |
|---|---|
| `cli/main.py` root app help | the README |
| `cli/doctor.py`, `cli/update.py` app help | the README anchor for that command — `README.md#doctor-command` / `README.md#update-command` (Section 6.3) — not the bare README |
| The eight analysis commands (`pretrain`, `finetune`, `extract`, `cluster`, `annotate`, `diversity`, `cam`, `export`) | their own command document |
| `pretrain`, `finetune` (in addition) | `training-augmentation` |

Every command gets a pointer, not only the three whose blocks are removed.
Today only `pretrain`'s help names the README, and that mention sits inside the
block being deleted; without this step `extract`, `cluster`, `annotate`, `cam`,
and `export` would have no route from `--help` to their documentation at all.

Reference documents are linked from the command documents that share the
contract, not from `--help`: the metrics contract was never in the help, so no
command gains a second URL for it.

`cli/update.py`'s app help is a single purpose line, so it also gains the minimal
example the Section 5.1 rule requires:

```text
Check for published updates and optionally install the latest version.

Quick example:

  otuformer update --check
```

`cli/doctor.py` already carries a `Quick example:` line and needs no change. This
brings the operational commands into line with Section 5.1; it is not a CLI
behaviour change.

Cross-references repointed:

| Site | Change |
|---|---|
| `cli/pretrain.py:31` | `See the pretrain section of the README` → the `pretrain` documentation URL. |
| `cli/pretrain.py:169`, `:179` | `See 'Augmentation contract' above.` → the `training-augmentation` documentation URL. |
| `cli/pretrain.py:228` | `documented in the README.` → the `pretrain` documentation URL. |
| `cli/finetune.py:486`, `:497` | `See 'Augmentation contract' above.` → the `training-augmentation` documentation URL. |

Add the documentation base URL as one module-level constant in
`src/otuformer/cli/` and use it at all pointer sites. No help text changes beyond
those explicitly listed in this section (Section 5.3).

Per Section 5.4, exactly four short phrases are retained in per-option help. This
is an approved edit to per-option help, not an exception discovered during
implementation:

| Option help | Retained phrase |
|---|---|
| `pretrain --augmentation` | `color-robust` may suppress diagnostic colour, pattern, or metallic sheen |
| `pretrain --augmentation` | `legacy` reproduces 0.2.1 |
| `finetune --augmentation` | `conservative` is experimental |
| `finetune --pseudo-label-from` | `Omitted experiment options inherit finetune#1 resolved values.` |

Without these, three existing help tests would fail and the CLI would silently
lose its only warning about `color-robust` and `legacy`. Neither `finetune
--augmentation` nor `finetune --pseudo-label-from` currently carries its phrase,
so both gain one; `pretrain --augmentation` currently refers to the removed block
and is reworded to carry the two phrases instead.

### 8.4 Test retargeting

Eight tests assert README body text and are retargeted per Section 7:

| Test | File | Retarget |
|---|---|---|
| `test_version_documentation_mentions_patch_loss_migration` | `tests/test_version.py` | both sides |
| `test_v080_readmes_state_subcenters_range` | `tests/test_version.py` | `en_docs()` / `cn_docs()` |
| `test_v080_readmes_document_the_metric_loss_modes` | `tests/test_version.py` | both sides |
| `test_v100_readmes_document_optional_registers` | `tests/test_version.py` | both sides |
| `test_v080_readmes_state_raw_cls_open_set_and_training_only_centers` | `tests/test_version.py` | both sides |
| `test_readmes_document_update_and_continued_training` | `tests/test_cli_smoke.py` | both sides; also assert the Update section documents every option string of `update` exactly. Locate the `<a id="update-command"></a>` anchor, consume its immediately
following level-2 heading, and take the body through the next level-2 heading or
end of file — matching the heading *level* but never its localized text, so one
rule serves both languages. Starting the slice at the anchor without consuming
that heading would yield an empty set, because the heading is itself the first
`## ` after the anchor. Then tokenize complete flags with a boundary-safe pattern
such as `(?<![\w-])--?[a-z][a-z0-9-]*` and compare the extracted set to the
`param_decls` of `update`'s callback as a set equality. A substring test cannot do this: `"-y" in "--yes"` is `True`, and a whole-README search is satisfied by the `conda create … -y` line in the Installation section even when `-y` is undocumented (Section 2) |
| `test_readmes_document_v07_patch_loss_contract` | `tests/test_cli_smoke.py` | both sides |
| `test_readmes_document_sparse_label_workflow` | `tests/test_cli_smoke.py` | `all_docs()` for the negative assertions |

Retaining those short phrases (Section 5.4) keeps two help tests passing without
modification: `test_pretrain_help_warns_about_color_robust_and_legacy`
(`diagnostic`, `metallic`, `0.2.1`, `new run`) and
`test_finetune_help_marks_conservative_experimental` (`experimental`,
`new run`). The corpus test additionally asserts the full explanation, so the
contract is covered on both sides rather than only in the document.

Three help tests change:

| Test | Change |
|---|---|
| `test_pretrain_help_defers_the_full_contract_to_the_readme` | Rename; assert the documentation URL instead of the literal `README`. |
| `test_training_help_documents_augmentation_contract` | It asserts `dorsal` / `ventral` / `lateral`, `in-plane`, and `does not guarantee` on `pretrain` / `finetune` help output, and those strings live only in the removed block. Keep the `--augmentation` / `--orientation-policy`, `invariant` / `sensitive`, profile-name, and `default for a new run: ...` assertions in the help test; move the three removed-block assertions to the `training-augmentation` corpus test. |
| `test_finetune_help_documents_pseudo_and_long_tail_options` | Its `assert "omitted experiment options inherit finetune#1" in normalized` depends on that exact substring, case-sensitively, in the removed `Pseudo-label mode:` block. Retaining the phrase as `Omitted experiment options inherit finetune#1 resolved values.` in `--pseudo-label-from` help breaks it twice: the added `the` and the capital `O`. Normalize case and assert the full phrase instead: `normalized = " ".join(result.output.replace("│", " ").split()).lower()` and `assert "omitted experiment options inherit finetune#1 resolved values" in normalized`. Do not tune the help wording to preserve the old substring. |

Adding a URL to `--help` only helps future commands if a test notices its
absence. A static parameter list cannot notice: a new `otuformer foo` would simply
not be in the list. The guard is registry-driven, and closes three gaps at once:

| Test | Change |
|---|---|
| `test_help` | Also assert the root help carries the README URL. |
| `test_every_registered_command_help_links_documentation` (new, `tests/test_docs.py`) | Parameterized over `sorted(group.name for group in app.registered_groups)`, so a newly registered command is swept automatically. Asserts the command's own documentation URL — its command document, or the README anchor for `doctor` / `update` — and, for `pretrain` / `finetune`, the `training-augmentation` URL. |
| `test_command_set_is_closed` (new, `tests/test_docs.py`) | Parse each README's command table — bounded by that file's own Section 3.5 headings, `## Commands` … `## License` in `README.md` and `## 命令` … `## 许可证` in `README.cn.md`, never the `Workflow Overview` list, which also names commands — into a list of `(command, target)` rows. Before building the mapping, assert `len(rows) == len({command for command, _ in rows})`: `dict(rows)` silently drops a repeated command, so a duplicated `pretrain` row would otherwise pass and "one row per command" would go unverified. Then assert the mapping equals the expected one: every analysis command maps to `docs/commands/<name>.md` in `README.md` and to `docs/commands/<name>.cn.md` in `README.cn.md`, while `doctor` and `update` map to `#doctor-command` / `#update-command` in both. Also assert the key set equals `command_doc_stems() \| {"doctor", "update"}` and equals `{group.name for group in app.registered_groups}`. Comparing only the key set plus "the link resolves elsewhere" would pass three wrong tables: `pretrain` → `pretrain.cn.md` in the English README, `finetune` → `pretrain.md`, and `doctor` → `#update-command`. The stems must come from `command_doc_stems()` (Section 7.1): a naive `Path.stem` over `docs/commands/*.md` yields `pretrain.cn`, `training-augmentation`, and `embedding-metrics`, so the assertion would fail on a correct implementation. This protects the other two obligations of a new command — a command document and a correct README row — which nothing else would catch, because `test_command_doc_covers_every_cli_option` is driven by the documents that already exist. |

URL assertions compare whitespace-stripped output. Measured directly against the
Typer/Rich renderer at width 80, the 84-character `training-augmentation` URL
wraps mid-word (`...training-augmentat` / `ion.md`), so a raw
`expected_url in result.output` fails even when the URL is correct, while
`expected_url in "".join(result.output.split())` passes. Every URL assertion —
the new sweep, `test_help`, and the renamed
`test_pretrain_help_defers_the_full_contract_to_the_readme` — uses the compacted
form.

`tests/test_update.py` changes too ([design §9, item 8](../specs/2026-09-29-otuformer-documentation-conventions-design.md#9-verification-and-acceptance)):

| Test | Change |
|---|---|
| `test_update_check_never_runs_pip` | Add `assert f"Current version : {__version__}" in result.output`, importing `__version__` from `otuformer`. Asserting the literal `0.10.1` would add a second place to hand-edit on every bump; `tests/test_version.py` already pins `__version__`, so this test only needs to prove the value is rendered. |

New tests added, all in `tests/test_docs.py`:

- `test_every_command_doc_has_a_chinese_twin` (Section 7.4)
- `test_command_doc_pairs_are_well_formed` (Section 7.4)
- `test_command_doc_covers_every_cli_option` (Section 7.6)
- `test_reference_docs_pairs_agree` (Section 7.7)
- `test_local_document_links_resolve` (Section 7.8)
- `test_reference_links_are_correct` (Section 7.8)
- `test_every_registered_command_help_links_documentation` (this section)
- `test_command_set_is_closed` (this section)

The corpus-based replacements of the assertions moved out of the help tests
(Section 7.5) are retargeted existing assertions, not new coverage, and are not
counted as new tests.

### 8.5 Master design edits

In [2026-03-29-otuformer-design.md](../specs/2026-03-29-otuformer-design.md):

- Drop `(v0.1.0)` from the title. Replace the `**Version:** 0.1.0` line with a
  pointer to `pyproject.toml` as the single source of the package version. A
  living master design cannot carry a version number that individual feature
  designs move past.
- Rewrite each Section 3 sub-section to the template: purpose (one to three
  sentences), `**Outputs:**`, `**Key constraints:**`, and
  `**Design history:**` links to the relevant per-version design specs. The
  exhaustive flag bullet lists are removed from the design and are preserved by
  their new home, the `Parameters` sections in `docs/commands/`.

  This is a deletion and relabelling pass only. No sentence is reworded, no
  contract is reinterpreted, no flag's meaning is restated. Where a flag list is
  deleted, the sentence that carried its *design intent* — an inheritance rule, a
  resolved default such as `--mask-ratio auto` resolving to `0.30` — moves into
  `**Key constraints:**` verbatim. A docs patch must not quietly change what a
  historical design decided.

  `doctor` is the one approved exception to the template. It writes no output
  directory (see the output-safety design); its only output is
  the environment diagnostic printed to the console, which its `**Checks:**`
  line already enumerates, and it owns no design history. Reorganizing the same
  fact into `**Outputs:**`, `**Key constraints:**`, and `**Design history:**`
  fields would add nothing, so it keeps its original two lines.
- Replace the duplicated `### Training augmentation contract` block with a link
  to
  [2026-09-07-otuformer-training-augmentation-design.md](../specs/2026-09-07-otuformer-training-augmentation-design.md).
  The user-facing profile contract lives in
  `docs/commands/training-augmentation.md`, which the README links to; the master
  design links the design spec, not the command document (Section 2).
- Replace Section 2.1's per-file tree with a directory-level tree, because the
  per-file one had drifted in at least seven ways: it listed
  a `cli/` module that does not exist; omitted
  `cli/update.py`, `vision/export.py`, `constants.py`, `utils/device.py`,
  `utils/paths.py`, and `utils/size.py`, which do; and still labelled
  `embedding/pseudo_label.py` as "planned" although it is implemented. A
  file-by-file list in a design document will drift again, so reduce it to:

  ```text
  src/otuformer/
  ├── cli/          command parsing and orchestration
  ├── training/     pretraining and fine-tuning
  ├── embedding/    extraction, evaluation, pseudo-label logic
  ├── delineation/  distances, trees, partitions, diversity
  ├── vision/       CAM generation and ONNX export
  └── utils/        shared I/O, device, path, size, logging, checkpoint helpers
  ```

  This matches the README rule that no document maintains a per-file tree
  (Section 8.1).
- Add a `## 7. Documentation Conventions` section holding only the load-bearing
  rules — three layers with fixed link direction; `docs/commands/` owns the flag
  surface and is bilingual with `.cn.md`; design specs may name the flags a
  decision or invariant requires but do not duplicate exhaustive current
  parameter tables; documentation assertions read the corpus — plus a link to
  this document. The master design does not link to `docs/commands/`
  (Section 2).
- Delete the `evaluate` sub-section from Section 3 and renumber the following
  sub-sections. There is no `evaluate` command and no design for one: the
  embedding-quality evaluation is delivered through `extract`, and its metric
  contract is recorded by the v0.7.1 metric design plus the command reference
  (Section 7). No separate decision entry is kept, so the command cannot
  resurface as a phantom sub-section.

### 8.6 Version bump

Documentation-only patch, semantic versioning: **0.10.1**. No `CHANGELOG.md` is
created ([design §8](../specs/2026-09-29-otuformer-documentation-conventions-design.md#8-deliberately-not-done)).

| File | Change |
|---|---|
| `pyproject.toml` | `version = "0.10.1"` |
| `src/otuformer/__init__.py` | `__version__ = "0.10.1"` |
| `tests/test_version.py` | `assert __version__ == "0.10.1"` |
| `README.md`, `README.cn.md` | the `### Version` line |

No tag is created by this change; the operator tags `v0.10.1` after committing.
