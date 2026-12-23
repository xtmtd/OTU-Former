# Troubleshooting and recovery

Recovery is conversational: report what was observed, keep state in the
conversation and in existing artifacts, and ask before changing anything. There is
no Skill progress database, no automatic rerun, and no implicit cleanup.

## Schema export fails

Read-only inspection may continue, with an explicit limitation:

```text
Parameter source: CLI --help fallback
Complete structured validation: unavailable
```

Do not build a truncated parameter card from memory, and do not treat textual help
as equivalent structured checks. Analysis execution and installation updates stay
blocked until `export_cli_schema.py --command <name>` succeeds again. Diagnose with
`otuformer <command> --help`, the installed package version, and the interpreter
actually used.

## Environment mismatch

The adapter reports the package version, package path, and interpreter that
actually loaded. In proposal mode the launcher is verified separately: a launcher
that reports another version, uses another interpreter, or cannot be inspected
blocks execution instead of being guessed at. Fix the environment (or pass the
matching interpreter/console script) before approving any analysis.

## Doctor reports missing packages

`doctor` can exit zero while dependencies are missing, so read the report instead
of the exit code. Report the actual missing packages and available devices, then
ask whether to install them; installation needs its own approval.

## A step failed

1. Report the exit status, the failing message, and the log path.
2. Do not delete, move, or overwrite the failed output directory.
3. Do not rerun automatically; propose the smallest next action and let the user
   approve it.
4. Prefer a fresh sibling directory for a retry. `--overwrite` requires separate
   approval naming the resolved directory, and supported training `--resume` is the
   only CLI-provided way to continue an existing run.

## Output directory already exists

Non-empty directories are never silently reused. Offer a fresh path, a supported
training `--resume`, or explicit overwrite approval that names the resolved
directory. Never overwrite to get past a compatibility error.

## Downstream classify recovery

Safety and semantic preflight errors leave existing output alone. After execution
starts, `--overwrite` does not restore old results. Inspect the live log and epoch
CSV, but require `run_provenance.json` for a successful result. Resume with matching
splits/features from `head_latest.pth` in place or a complete saved epoch in a new
directory. Never combine resume and overwrite; a patience-stopped snapshot needs
an explicit new patience window. Do not reuse mismatched heads, calibration or
cosine galleries.

## Segment recovery

Segment preflight failures leave the output directory untouched. After execution,
partial prediction products keep every successful image, list failures in
`per_image.csv`, write a `retry.csv` with only the `image` column and exit 1;
re-run the retry list into a new directory (prediction has no in-place resume).
Training resume needs `head_latest.pth` in its own directory plus the run marker;
a snapshot copied or renamed into place is refused. Offline evaluation of a
partial product reports incomplete coverage and no formal aggregates. Edited mask
PNGs invalidate the committed digests and are not evaluated; supply them to
`downstream measure` instead.

## Long runs

Use the agent's existing process support, and verify process/log evidence before
claiming a run started. Progress must come from the current run's logs and
metrics. On resumption, inspect artifacts and ask which run is intended when it is
ambiguous; reuse verified completed results instead of relaunching.

## Checkpoint and resume problems

Resume compatibility, loss applicability, inherited settings, and pseudo-label
source identity are checked by the CLI preflight when the run starts. Report those
errors as they are; do not work around them by materializing defaults, dropping
flags, or re-initializing from unrelated weights.

Relational-specific resume errors name their own cause and are not workarounds:

- `partial relational target metadata` — the checkpoint has one of the new-style
  keys without the complete canonical bundle. It is not a legacy payload; start a
  new run or resume from an intact checkpoint.
- `cannot change SSL method on resume` — the checkpoint records
the other `--ssl-method`. A method switch needs a new run; resuming within the
recorded method stays supported, including a DINO payload.
- `Unsupported SSL head` / `Unsupported SSL method` — the checkpoint's SSL
  identity is missing or unreadable, so neither method can claim it. Start a new
  run or resume from an intact checkpoint.
- `conflicts with the recorded recipe value` — an explicit relational or
  temperature option differs from the checkpoint. A changed training recipe
  requires a new run.
- `weak teacher augmentation config no longer matches` — the recorded weak
  transform is not what this code derives, including when only the recorded
  normalization differs. Resume with the version that produced the record.
- `overflows the float32 teacher relation reduction` — a recorded endpoint is
  numerically unusable at this run's batch size. Increase the temperature in a
  new run; do not bypass the guard.

Queue-enabled pretraining adds its own enabled-only rejections, none of which is a
workaround target:

- `one CSV row per image identity` — two selected rows share one in-root key.
  Remove the duplicate row, or run with `--relational-queue-size 0` and explain
  that this keeps the legacy batch-only input contract.
- `inside the declared image root` / `decodable images` — the enabled input
  contract needs in-root, readable images. Do not move files or edit the CSV
  mid-investigation on the operator's behalf.
- `Cannot change --batch-size` / `Cannot change --relational-queue-size` — an
  enabled queue resume locks the saved recipe. A different recipe needs a new run.
- `truncated history` / `latest successful batch` — the saved queue state is
  incomplete. Do not truncate, resize or silently recreate history; resume from an
  intact checkpoint or start a new run.
- `requires the saved rng_state` / `records no CUDA RNG` — an enabled queue resume
  never substitutes a fresh random sequence. Report it as an unsupported recovery
  target rather than seeding one.

`--disable-cross-view-loss` was removed: use `--relational-pairing` instead. The
internal historical `same` pairing is only ever inherited from a legacy
checkpoint and is not a request value.

## Ambiguous scientific results

Keep the distinctions the project documents: morphOTUs are not verified species,
label classes are not ecological samples, morphological trees are not established
phylogenies, and raw-feature gradient CAM is not validated class-discriminative
attribution. Preserve real metric names and explain their limits rather than
renaming or rounding them.

## Teaching mode limits

Short demonstration training is procedural only and is not evidence of encoder
quality. If the example assets are missing (for example the Skill was copied
outside the repository), ask for the examples root instead of searching or
downloading data.

## Missing polygon/RLE decoder

`mask_decoder_unavailable` (or a message about the optional decoder) means the
`annotations` extra is not installed in the approved interpreter. Installing it is
a separate approval; do not substitute a missing decoder check with a skip, and do
not re-run the extraction before the validation failure is resolved.

## Shared data-path validation failure

A failed shared-path run publishes `data_validation.json` plus a `failed`
`run_provenance.json`, and no embedding/mapping pair. Report the issue codes and the
affected image keys instead of retrying; missing annotations must not be reread as
biological absence, and an `interrupted` or `running` status is never success.

## Spatial product problems

Read `run_provenance.json` first: `status` must be `completed` before a product is
readable, and a `failed`/`interrupted` envelope means stop and report the recorded
reason instead of retrying. A "no completed run envelope" or "manifest/index bytes do
not match" error is a rejected or truncated product, not something to repair in place:
re-extract into a new directory. `--spatial-input` errors about extraction overrides
mean the request tried to relabel stored tensors; drop those options and re-extract if
a different representation is actually wanted. If `--spatial-input` rejects a directory
that looks like output, check whether it is a read-result report (it has
`spatial_results.csv` but no `spatial_manifest.json`); use the original completed
extraction directory named in that report's `source_product`. `--spatial-eval` on a product without paired views fails with
`missing_paired_views`: report that the product stores no evaluation plan instead of
substituting a different check or running a model. A read-mode seed that differs from
the saved plan, or a `--spatial-eval-sample-size` in read mode, is a rejected request
rather than a preference.

## Measurement failures

- Joint support and derived profile have independent statuses: available support
  with an empty/single-pixel derived mask retains valid support counts/RLE.
  outer-span+diagnose is not applicable, not a classification failure.
- `--section-cross-axis-policy none` skips dual-axis queries; explicit diagnose adds computation even without plots. Preserve the feature and
  report measured costs; never silently coarsen centre queries to speed it up.
- High now uses probe-compatible64-bin sigma1 histogram plus128-bin sigma2 check, not global Scott KDE which smoothed away the locked six-scan group. Display bins do not tune this. Inspect separate high density evidence and fixed-resolution agreement.
- For mask-directory inputs, supply one static PNG per mask with a single 13-byte IHDR as its first chunk. Multi-frame PNGs are rejected rather than silently measuring only frame 1.
- PNG labels require original8/16-bit grayscale IDs; packed1/2/4-bit grayscale is rejected before conversion, binary requires original8-bit grayscale. Skeleton category summaries use skeleton_status/skeleton_pruned_status, not section-stage status inference. Near-constant display histograms use one positive-width bin without changing high screening. Metadata any_two_or_more_excluded_count differs from all_three_excluded_count; full_masks lists original/joint section tables separately.
- Near-constant source values can make64/128 high histogram boundaries unrepresentable; only high becomes unavailable (`unrepresentable_histogram_edges`), preserving original/low/continuity. Original16-bit RGBA alpha is rejected before Pillow downcast; use actual8-bit hard-alpha input, never convert implicitly. Inputs/jobs/requested backgrounds are reverified before overwrite, then workers check again.
- Summary tail counts require assessable methods; disabled/unavailable zeros in object action counters are not assessed zeros. Stage summary values require available status. Diagnostic figures carry bounded metadata with object-key joins to full density evidence; distinguish support pixel RLE from tail profile-index runs.
- Raising high ratio to0.9 only relaxes valley depth; fit disagreement (Jaccard<.95), high fraction>.15, boundary/gap/long runs still retain candidates. Ask for an exact object/axis before changing protections. Summary count means finite contributing objects; empty physical rows without calibration and unavailable screened rows are expected. Never fill them with zero. Profile/histogram legends sit below data; overlay captions align to the actual image-panel center.
- If high values remain after enabling the ratio, inspect `high_reason` and both fits: `no_tail` means no eligible split; `primary_only` preserves unconfirmed candidates. High exclusions also require <=15% of finite scans and short internal spatial runs. Do not infer a bug or relax safeguards from zero exclusions alone.
- A tail candidate is not necessarily excluded: one-fit-only, unstable density resolution
  or spatial safeguards preserve candidate flags/runs with no exclusion. Inspect
  original/joint panels separately before adjusting independent low/high ratios.
- `diagnostics.publication.tables` distinguishes provisional committed rows from
  valid published rows. On support corruption, a failed run can retain two
  computed metric rows but only the first valid support record; inspect failure
  object/image keys and stage. Flush/close failure invalidates the affected file,
  keeps unrelated valid artifacts and writes failed terminal provenance where
  possible. Plot-only failures retain valid metrics/RLE and report partial.

- `missing_measure_dependency` means scikit-image is absent: install
  `otuformer[measure]`, and `otuformer[measure,annotations]` when COCO instances
  are read. Never install without approval.
- `output_input_overlap` means `--out-dir` equals, contains or sits inside an
  input directory (symlinks included). Choose a sibling directory; `--overwrite`
  does not lift this check.
- `unsupported_mask_mode` (or `nonbinary_alpha`) means the file encoding does not
  match `--mask-kind`: pass `--mask-kind binary` for a
  0/1 or 0/255 grayscale mask, or `labels` for integer ids. A run where every mask
  fails this way exits 1 and prints the same hint.
- `unknown_category` and `empty_category_selection` are checked against the
  source schema before any output exists. Report the available names from the
  message instead of guessing a category.
- `no measurable objects` is an exit-1 outcome, not a crash: every row is an
  error or a valid unsupported crowd. Read `object_error_rows` and the coverage
  rows in `run_provenance.json` before proposing new options.
- A partial run (exit 1) keeps `metrics.csv` and the other completed tables.
  Failed figures are listed with their reasons; they are never retried silently.
- `SnapshotDriftError` or `input_changed` means an input changed between
  preflight and reading. Re-run from a stable copy instead of mixing bytes.


## Detection failures

- Official COCO AP and diagnostic operating metrics are different quantities. `--score-threshold` and `--iou-threshold` affect only diagnostic matching/counts and threshold curves; they never change official AP or select a deployment threshold.
- Fixed `--spatial-input` detection sources are single-view only: reject `--augmentation`, positive `--trainable-blocks` and `--tta-scales`; choose an online `--checkpoint` plus images when those features are requested.
- Detection train/online predict use `--device auto|cpu|cuda|mps`. `auto` selects CUDA, then MPS, then CPU; explicit unavailable accelerators fail before source setup. The resolved device is recorded and resume across device kinds fails instead of claiming cross-device replay. Training defaults to one-to-one 300, one-to-many 0 (disabled), CDN 100 and RPE hidden 224; use `--one-to-one-queries`, `--one-to-many-queries`, `--num-denoising` and `--rpe-hidden-dim` to adjust. If training is killed or runs out of memory, lower `--batch-size` (combined one-to-many/CDN self-attention memory scales with batch size when enabled). `evaluate` has no device, encoder or checkpoint options and runs offline from saved predictions only.
- Resume binding mismatches (labels, selections, source contract, settings or `run_id`) fail before writing. For an interrupted training pair, resume from the same output directory's `head_latest.pth` so its owned `writing` generation is recovered first; do not bypass the marker.
- Missing truth images or failed prediction units make coverage incomplete/partial, not a reduced denominator. Unavailable classes or area buckets stay empty, never zero; use `--resume` for prediction to retry only failed/damaged units.
- If training curve plotting fails, the completed training pair and `logs/epoch_metrics.detect.csv` remain authoritative (no `history.json` is written); report the run as incomplete, then explicit resume/retry regenerates the curve once from the pair history/CSV without recomputing metrics. CSV is refreshed per completed epoch; the curve PDF is generated once after a completed fit. Progress frames and close/clear writes never produce blank log lines.
- For nonstandard `evaluate --max-dets`, AP/AP50/AP75 and area metrics use the final limit and AR summary keys use actual limits (`AR_<limit>`), with `official_nonstandard_max_dets=true`; standard maxDets keeps `AR_1/AR_10/AR_100`. Diagnostic F1 is `None` when P or R is unavailable, `0` when both are available and sum to zero, otherwise the harmonic mean.
- `predict --min-score` drops boxes before saving; `evaluate --score-threshold` only filters diagnostic tables over saved detections and cannot recover lower-scored boxes. `predict` has no `--extract-size`: it uses the fitted head size; use `--tta-scales` for extra TTA sizes.
- Multi-object or much smaller targets than the training images may be missed even with a correct pipeline; verify training target scale/count before changing score thresholds or recipe parameters.
