# Segmentation output usability and discovery quality

Date: 2026-12-06. Status: operator approved revised layout, filter CLI and completeness naming; implementation in progress. Discovery stopping/performance requires reproducing evidence. Console/artifact reporting is implemented in the working tree.

## Observed problem

The existing downstream segmentation design remains the base contract. The operator's discovery run at `runs/downstream/discover` used teacher attention K from `vit_tiny_patch16_224`, size 224, with all three RGB exports and truth evaluation. Its finalized product contains 230 successful images and 1,785 candidates (median 8, range 3–10). Median union foreground occupies 95.3% of the source canvas; pooled foreground IoU is approximately 0.1908 against the supplied annotations. These are diagnostics of this selected run, not locked development or test evidence. No completeness or independent truth audit was added.

The saved first-candidate prefix has pooled IoU approximately 0.4687; prefixes of two and three have approximately 0.2926 and 0.2323. This supports investigating background acceptance after early candidates, not a universal one-object default. The current algorithm has no calibrated object-presence score: discovery scores are reciprocal ranks. Minimum-area filtering alone cannot reject large background proposals.

`masks/` stores valid grayscale category IDs (discovery 0/1). Typical viewers display ID 1 nearly black. Pure hash filenames obscure original associations, although `per_image.csv` and the manifest retain them. `segmentation.counts` is standard compressed COCO RLE, not a human-readable object count. `exports/masked/` is original RGB with alpha 255 on the predicted foreground union and 0 elsewhere. With a saturated foreground union it resembles the original image.

Semantic prediction shares mask encoding, naming, RLE and RGB exporters. It does not share the normalized-cut candidate loop; semantic counts are same-class connected regions.

## Display approaches

1. **Approved: preserve numeric labels and use opt-in displays.** Keep `labels/` as lossless grayscale IDs (legacy products used masks/). Generate only requested black/binary masked images, color/monochrome overlays and RGBA crops. No automatic previews or legend; unsupported display pixels use a gray checkerboard. Displays never enter scoring, count extraction or measurement.
2. **Replace masks with palette PNGs.** IDs can survive in 8-bit palette indices, but this changes PNG mode and conflicts with the current measure input contract. It also does not cover 16-bit class IDs. This approach is not recommended.
3. **Scale/recolor numeric masks themselves.** Discovery foreground 255 is visible but changes the output-ID contract; semantic colors cannot be used directly as integer labels. This approach is not recommended.

The approved approach avoids duplicate displays without changing scientific data. Binary export needs no original RGB; black and overlays do. Edited displays cannot be imported with old model scores. Historical automatic preview and transparent union-cutout proposals are superseded.

## Approved naming and display interfaces

Latest operator-approved naming: retain source-relative directories but replace the source extension with the output extension. `group/a.jpg` becomes `labels/group/a.png`, `labels/group/a.support.json`, `regions/group/a.json`, `masked/group/a.png`, `overlay/group/a.png`, and `crops/group/a-candidate-0001.png`. Source image_key remains `group/a.jpg`. Numerical labels are required; rename their directory from masks/ to labels/ to distinguish them from optional masked/ displays. Refuse same-relative-stem collisions such as a.jpg plus a.png before clearing output, including collisions with generated sidecars or parent files; do not silently overwrite or add hashes. Keep legacy masks/ products readable through stored manifest paths; never migrate existing runs automatically. Update per_image.csv, manifest, export and objects.csv crop references together; no source/truth identity changes. Hashes remain integrity metadata. Refuse unsafe and symlink-escaping paths before writes.

Operator revision: use direct value options `--save-masked-image none|black|binary` and `--save-overlay none|color|monochrome`, both default none (no export), without separate mode parameters. Black masked-image mode preserves RGB background and paints supported foreground black. Binary uses white foreground/black background without RGB. Monochrome overlay preserves RGB and draws black/white double contours and IDs. Color uses class-colored contours/IDs. These displays replace the previous transparent-cutout interpretation of save-masked-image; object crops remain RGBA. Bare boolean flags and invalid values are rejected before output cleanup. Operator-approved simplification: no automatic previews or legend. Keep required numeric `labels/` and `regions/`; optional displays live directly under `masked/`, `overlay/`, `crops/`. All are inside the product root (`out/predictions/` for joint evaluation, otherwise `out/`). Do not alter existing products. `--save-masked-image none|black|binary` and `--save-overlay none|color|monochrome` default none.

## Verified narrow discovery stopping correction

A generated nonconstant smooth-background grid reproduces three false candidates; an orthogonal object plus that background produces four instead of one. Root cause: weighted normalized cut always has an eigenvector partition, even when every off-diagonal cosine similarity exceeds the policy threshold. The existing constant-similarity check catches only exact degeneracy. Before solving, stop with rejection `unpartitioned_graph` when all distinct remaining node pairs are above `graph_threshold`; no separated threshold groups remain. Preserve weighted affinity, orientation, component retries and multi-object policy. This is a conservative graph-evidence rule, not calibrated foreground/background recognition: textured backgrounds can still contain separated groups. Retain generated smooth-negative, object-plus-background, separated multicandidate and projection-retry regressions. Do not claim real-dataset quality acceptance from these fixtures.

## Approved discovery controls and completeness

Expose `--graph-threshold` (default 0.2, finite [0,1)) and `--min-candidate-area-fraction` (default 0, finite [0,1]). Area fraction is candidate supported source pixels divided by all source-canvas pixels, not graph nodes or bounding-box area. Reject strictly smaller fractions; rejection consumes no ID/cap and suppresses no patches. Record `candidate_too_small` and continue other components. These are graph/size controls, not object confidence or a general background filter. Reject explicit discovery-only controls for offline evaluation before output cleanup.

Rename the public completeness confirmation to `--assume-annotations-complete`; keep internal `annotations_complete` reader/runtime fields for compatibility. Automatically honor per-row CSV `annotation_status=complete`; no inference of exhaustive labeling from annotation presence. Empty rows still need `confirmed_empty=true`. Update current help, command examples and active documentation; no legacy CLI alias.

## Deferred alternatives (historical proposal)

Earlier deferral of graph/area controls is superseded by the approved interfaces above. Retain `--max-candidates` as an explicit cap; single-object users can request 1 without changing multi-object defaults. No reciprocal-rank confidence filter is planned.

Do not add a confidence cutoff on reciprocal-rank scores, silently keep only the largest component, or change default stopping based on the supplied 230-image selection. A new stopping/objectness rule needs a separately specified algorithm and approved development/control scenes, including genuine negatives and multi-object scenes.

## Performance direction

The existing run reports 102.17 seconds end-to-end (approximately 2.25 images/s), including reading, encoding, all RGB exports and evaluation. There are no per-stage timings, so this is not encoder throughput.

A read-only, CPU-budget-8, warm single-image profile at native 224 found approximately 0.237 seconds in discovery, 0.214 in nine source projections; cap 1 took approximately 0.053 seconds. These are one-image profile observations, not a dataset speedup guarantee. First investigate reusing the fixed projection geometry/weights across candidates while preserving support, membership and tie semantics. At higher patch counts, solve only the needed eigenpairs rather than the full eigensystem, with residual/degeneracy/determinism checks and a documented numerical tolerance. Measure before and after on identical inputs and output scope. Do not silently change device, resolution, graph threshold, cap or use approximate/downsampled graphs.

A 512/patch8 view has a 64×64 grid (4096 nodes before padding exclusions), versus 14×14 at 224/patch16. A dense affinity graph scales quadratically in nodes; the current eigensolve is cubic. The current six-float64-pair budget estimate is 768 MiB for 4096 nodes, exceeding the 512 MiB limit when all nodes have support. Preserve the preflight guard. The operator's observation that small/patch8 at 512 gives better results is recorded, but it does not isolate patch count from encoder identity/training. Denser grids reduce spatial sampling loss; interpolation does not add independently observed detail.

## Logging correction already implemented

All four segment lifecycle wrappers report `[Info]` result summaries and `[Saved]` actual files/directories. Training reports selected epoch/score and updates; prediction reports successful images and candidates/regions; evaluation reports headline metrics. The run log now uses the same shared TeeLogger as sibling commands: timestamped plain text, version/commit header, CLI Command using the shared shell-quoting formatter and actual public option spellings, Requested/Effective settings with string paths, stdout capture from output setup through final summaries, append on in-place resume, and restoration/close on errors and interrupts. Progress stays on stderr; no duplicate JSON messages. Do not list thousands of individual crops or print compressed RLE. Structured numerical identity remains in existing provenance/manifest/snapshot products.

## Documentation and verification scope

Synchronize the base design and plan, paired READMEs and command guides, live help/schema and workflow reference. Explain required numeric masks versus opt-in displays, compressed RLE versus object counts, candidate versus semantic region, source-relative naming, explicit controls and uncalibrated limits.

Required focused regressions: opt-in 0/1 binary visibility and color/monochrome contours; no automatic previews; unsupported checkerboard; uint8 ID255 and uint16 ID65535 unchanged; no-RGB cached binary; label/support/RLE parity; old product reopening; path/extension collisions and unsafe names; rejected candidate area does not consume cap; invalid parameters preserve old output; existing projection and graph budget checks; console/log artifact summaries for all four leaves. Use selected generated tests, not a full-suite or scientific run without operator authorization.

## Approved CLI consistency and prediction filters (2026-12-06)

Operator review of the completed segmentation workflow produced seven corrections; all are approved in place of a new design document.

1. **Panels.** `train` groups `--early-stopping-patience`, `--resume` and `--save-every-epochs` under `Validation and checkpoints`, the panel name already used by `downstream classify`; the `Recovery and safety` panel is removed. `--lr-schedule` and `--warmup-epochs` keep their current semantics and help text; the fractional warmup stays because a 148-row / batch-32 head run has only five updates per epoch.
2. **Training artifacts.** Root `history.csv` becomes `logs/epoch_metrics.segment.csv`, and training also renders `logs/training_curves_segment.pdf` (training CE/Dice plus validation mIoU/mDice with the selected epoch marked), matching `logs/epoch_metrics.classify.csv` and `logs/training_curves_classify.pdf`. There is no legacy alias: existing development runs must start a new output directory, which is accepted because the workflow is still pre-release.
3. **Run log location.** Every leaf writes `logs/downstream-segment-<operation>.log` instead of `<out>/run.log`, matching `logs/downstream-classify-<operation>.log` and `logs/downstream-measure.log`. The artifact summary lists `logs` as a directory rather than printing the log file.
4. **Device reporting.** The previous `[Info] device: cpu` line described only the linear head, which is hard-coded to CPU, and was misread as an encoder fallback. Training now reports `encoder_device` (the resolved device, or `none (spatial cache)`) and `head_device` separately. Device selection itself is unchanged; with `--spatial-input` no encoder runs, so `--device` genuinely has no effect there.
5. **Prediction size option.** `semantic predict` always uses the fitted head's network size. The option is hidden in its help and an explicit value is rejected before any output mutation, matching `downstream classify predict`, which has no size option.
6. **Prediction region filters.** New opt-in `--min-region-score` and `--min-region-area-fraction` (both default 0, finite `[0,1]`, strict comparison so equality is kept) drop same-class regions below the mean-class-probability floor or the fraction of all source-canvas pixels. Approved semantics: a rejected region's pixels become background, so `labels/`, `objects.csv`, counts and crops stay consistent; retained regions are unchanged and renumbered without gaps. Filters run after argmax, never smooth the mask, are recorded in `run_provenance.json` and per-image region diagnostics, and do not change prediction support. They are not calibrated instance confidence.
7. **Out of scope.** Discovery stopping/performance and segmentation-quality work (resolution, patch size, sub-patch refinement, comparison with SAM3) remain open; this revision changes CLI surface, artifact locations and reporting only.
