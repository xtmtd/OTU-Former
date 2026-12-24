# `otuformer downstream measure`

[English](downstream-measure.md) | [中文](downstream-measure.cn.md)

## Purpose

Measure two-dimensional geometry from object masks that already exist. The
command needs no backbone, checkpoint, feature extraction, GPU or segmentation
model: it decodes supplied COCO instances or explicit PNG masks, computes region
metrics and two orthogonal families of section profiles, applies an auditable
local-deviation filter, and optionally measures a skeleton main path. It is a
sibling of `downstream classify`, not an option of `extract`.

The reference axes are geometric: PCA directions of the foreground pixel
centres, or a per-object override. They are not anatomical axes, and automatic
orientation does not establish head, tail or homology. Default display aliases
call the greater projection span `length` and the other `width`; the underlying
records keep axis identity, angle and evidence. Section lengths describe the
supplied image plane, not a three-dimensional body dimension, and continuity
filtering flags unusual sections rather than verifying appendages.

## Examples

```bash
otuformer downstream measure --mask-dir MASKS --out-dir OUT [OPTIONS]
otuformer downstream measure --coco-instances INSTANCES --input-images-dir IMAGES --out-dir OUT [OPTIONS]
```

Exactly one input mode is active per run. The command validates the whole input
inventory and every supplied correction file before it creates or clears the
output directory, then writes ordered tables, an optional figure set and one run
record.

```bash
otuformer downstream measure --mask-dir masks --out-dir measured \
  --section-cross-axis-policy diagnose --visualize

# Explicit derived comparison plus independent conservative low-tail screening:
otuformer downstream measure --mask-dir masks --out-dir compared \
  --section-cross-axis-policy both --filter-low-valley-ratio 0.15 \
  --visualize --save-sections
```

Uncalibrated PNG masks with the default continuity filter:

```bash
otuformer downstream measure \
    --mask-dir masks/ \
    --out-dir runs/measure-masks
```

RGBA cutouts measured through their binary alpha channel (the default encoding):

```bash
otuformer downstream measure \
    --mask-dir runs/segment/cutouts/ \
    --out-dir runs/measure-cutouts
```

Multi-category COCO input with calibration and the complete diagnostic set:

```bash
otuformer downstream measure \
    --coco-instances runs/splits/lucaninae/annotations/instances.json \
    --input-images-dir runs/splits/lucaninae/images \
    --categories Head --categories Pronotum \
    --pixel-size-um 0.42 --visualize \
    --out-dir runs/measure-head-pronotum
```

Reusing an exported correction file, disabling filtering and adding a skeleton:

```bash
otuformer downstream measure \
    --mask-dir masks/ --axes-file runs/measure-masks/axes.csv \
    --section-filter none --skeleton-length --cpus 4 \
    --out-dir runs/measure-corrected
```

## Parameters

### Input and identity

### `--input-images-dir`

- **Purpose:** Root directory of the original images. Required with `--coco-instances`, where it
resolves `file_name` references and supplies the optional co-registered
background for figures.

- **Type / default / values:** `Path`; default `none`.


### `--coco-instances`

- **Purpose:** COCO instance annotation file. Every selected annotation must carry a decodable
segmentation mask; declared `area` and `bbox` remain source metadata and never
become measured truth.

- **Type / default / values:** `Path`; default `none`.


### `--categories`

- **Purpose:** Exact COCO category name to measure; repeat the option to select several names.
Validation rejects unknown names, and a filter that selects no annotation is an
input error.

- **Type / default / values:** `str`; repeatable; default `none` (omitted selects every source category).


### `--mask-dir`

- **Purpose:** Directory of existing PNG masks, scanned recursively. JPEG, palette, RGB, soft
alpha and ambiguous layouts are rejected instead of being guessed.

- **Type / default / values:** `Path`; default `none`.


### `--mask-kind`

- **Purpose:** PNG encoding for `--mask-dir`: `alpha` (original8-bit RGBA whose alpha channel is exactly0/1 or
0/255, the usual cutout export), `binary` (one 8-bit grayscale channel holding
0/1 or 0/255) or `labels` (original8/16-bit grayscale integer IDs, one object per nonzero ID). Original1/2/4-bit packed grayscale is rejected before Pillow conversion; it is never expanded into different label IDs. Use a single-frame PNG with one 13-byte `IHDR` as its first chunk. Multi-frame PNGs are rejected, not measured from their first frame. The value must
match the files: an RGBA cutout read as `binary`, or a grayscale mask read as
`alpha`, is rejected per file with an actionable reason. The option is an error
with `--coco-instances`.

- **Type / default / values:** `str`; default `alpha`.

### Sections and filtering

### `--section-step-px`

- **Purpose:** Scan-offset spacing in original-image pixels. Finer steps show narrow detail and
cost runtime and table size; coarser steps can miss a narrow raw peak and reduce
local filter references.

- **Type / default / values:** `float`; default `1.0`.


### `--section-interval-policy`

- **Purpose:** Selects the per-section length used by continuity filtering, raw/filtered
summaries, and position/histogram plots. `longest` uses the longest single
continuous interval on each scan line; `outer-span` reproduces the legacy
first-to-last endpoint distance, including gaps between intervals. All interval
endpoints, `longest_interval_length_px`, occupied length, and outer span are
preserved during calculation and exported in `sections.csv` and
`section_intervals.jsonl` with `--save-sections`. `metrics.csv` records the
policy beside each measured object's summaries, and figures name it explicitly. Equal longest
intervals resolve to the first interval in sorted coordinate order. This is a
geometric convention, not body-interval or anatomical-region detection.

- **Type / default / values:** `str`; default `longest`.


### `--section-cross-axis-policy`

- **Purpose:** `none` (default) skips all dual-axis queries and reports support as disabled; original geometry, independent tail screening and six plots remain available. Explicit `diagnose` classifies original foreground pixel centres by longest-interval support in both axes, without changing original measurements. `either` also measures a derived mask retaining only centres selected by both axes; `both` retains centres selected by at least one axis. Derived `aN_joint_*` fields never replace original geometry, axes, skeleton or raw/continuity statistics. Both directions use the same original mask once; there is no iterative cleaning or anatomical body identification.

`outer-span` with `diagnose` keeps legacy measurements and reports joint support as not applicable; `either/both` require `longest`. Exact centre queries cost extra time even without plots: locked whole-mask examples took about 2.5–4.7 seconds per object on the development machine after optimization, versus roughly 0.07–0.11 seconds for the old numerical baseline. These are sample timings, not a throughput guarantee.

- **Type / default / values:** `str`; default `none`.


### `--filter-low-valley-ratio`

- **Purpose:** Optional low-tail screening threshold, finite in `(0,1)`; disabled by default. Smaller ratios demand deeper density valleys. This control is independent of high-tail and continuity screening. KDE uses Scott bandwidth plus a 1.25-bandwidth check; candidates are the union of proposals, and exclusions require their stable, spatially eligible intersection. Natural taper can still trigger candidates.

- **Type / default / values:** `float`; default `none`.


### `--filter-high-valley-ratio`

- **Purpose:** If64/128 equal-width boundaries cannot be represented (near-constant floating-point values), high alone reports `unrepresentable_histogram_edges` and leaves original/low/continuity evidence unchanged.

High screening preserves rare separated groups using 64 equal-width bins with Gaussian sigma=1 bin and a 128-bin sigma=2 check (nearest boundary mode, explicit endpoint peaks; same physical smoothing scale). Prominence is max(3% smoothed peak count, 0.5); candidates are the union and stable spatial exclusions the intersection. Fixed screen bins are independent of display bins; low screening remains KDE. The locked rare-high example retains its six scans at ratio .15/.30. This is numerical detection, not anatomical validation.

A ratio of0.9 relaxes valley depth only: it does not relax Jaccard>=0.95, cutoff agreement<=5% of observed range, high fraction<=15%, bounded short internal runs, or the rightmost-peak-pair requirement. A visually small internal peak is not necessarily the eligible extreme high group.

Enabling this control does not force an upper-tail deletion. `high_reason=no_tail` means no eligible separated high group; `primary_only` means the primary 64-bin smoothed histogram proposed a group but the 128-bin check did not. Candidates are preserved while exclusions stay empty. Stable proposals must also pass the spatial safeguards (at most 15% of finite scans, short internal runs bounded by finite unflagged neighbors). Inspect per-axis high reason/candidate/excluded counts and both density fits before tuning. Large broad high regions are deliberately not automatically deleted.

Optional independent high-tail valley ratio in `(0,1)`; disabled by default. High candidates must also be small, short and spatially bounded. Broad plateaus or unstable fits remain candidates without exclusion. `--section-filter none` disables continuity only, not explicitly enabled tails or joint support.

Each profile source fits its own pre-screen finite values. High-tail/retained fractions use that source's finite count; the low central fraction uses finite samples inside the original continuous central window. Extra `aN_screened_*` and `aN_joint_screened_*` summaries combine exclusions once; existing filtered fields remain continuity-only.

- **Type / default / values:** `float`; default `none`.


### `--section-filter`

- **Purpose:** `continuity` applies the downward-blind, upward-only short-excursion heuristic
to the policy-selected section length; `none` keeps raw sections only. Raw
evidence is preserved either way.

- **Type / default / values:** `str`; default `continuity`.


### `--filter-window-fraction`

- **Purpose:** Full local-baseline window width as a fraction of the scan-offset support span.
The window is centred on the assessed sample, includes it and is truncated at
profile edges and sampled empty sections.

- **Type / default / values:** `float`; default `0.10`.


### `--filter-mad-multiplier`

- **Purpose:** Upward threshold in scaled median absolute deviations. A section is a candidate
when its selected section length exceeds the including-sample local median by more than
`max(multiplier * 1.4826 * MAD, 2 px)`.

- **Type / default / values:** `float`; default `3.0`.


### `--filter-max-excursion-fraction`

- **Purpose:** Maximum spatial extent of a consecutive candidate run, as a fraction of the
scan-offset support span. It limits how many scan positions are flagged, not the
anatomical length of any appendage.

- **Type / default / values:** `float`; default `0.05`.

### Axes and calibration

### `--axes-file`

- **Purpose:** Per-object angle corrections exported by a previous run. `override_angle_deg` is
written in degrees measured from image +x toward image +y, which is clockwise on
a normal display because y grows downward, and is normalized modulo 180, so
`10`, `190` and `-170` all name the same line; a line has no direction. The angle
fixes the section-line axis 1 and axis 2 is its perpendicular, while scan offsets
still advance along the normal. Blank keeps the automatic PCA direction.

- **Type / default / values:** `Path`; default `none`.


### `--pixel-size-um`

- **Purpose:** Isotropic micrometres per pixel for the current input resolution. Lengths are
multiplied by the scale and areas by its square; angles and ratios are unchanged.

- **Type / default / values:** `float`; default `none`, which leaves objects uncalibrated.


### `--calibration-file`

- **Purpose:** CSV with `image_key,pixel_size_um` rows. A per-image value overrides
`--pixel-size-um`; unknown keys, duplicates and nonpositive values are rejected.

- **Type / default / values:** `Path`; default `none`.

### Skeleton

### `--skeleton-length`

- **Purpose:** Measure a centre-line on the largest 8-connected component of each object:
skeletonize it, build a weighted pixel graph, and take the endpoint pair with the
greatest shortest-path distance. The output reports that path length in pixels
and calibrated units, its straight endpoint chord, the path/chord ratio, endpoint
and junction counts, and the area ignored because it belongs to other components.
It answers "how long and how bent is the thin centre line?", not "how long is the
body": a skeleton can be shorter than the projection span, and loops have no
endpoint pair at all.

- **Type / default / values:** `bool`; default `false`


### `--skeleton-prune-length-px`

- **Purpose:** Short spine-like spurs (a few pixels at a leg tip or a ragged edge) can divert the
geodesic, so this threshold names terminal branches, meaning an endpoint up to its
first junction, whose pixel length is at most the value. All qualifying branches
are removed in one simultaneous pass, junctions are kept, and the main path is
recomputed on the pruned graph. Raw and pruned paths are both reported, so the
effect stays auditable. Supplying it implies `--skeleton-length`.

- **Type / default / values:** `float`; default `none`, which prunes nothing.

### Runtime and reproducibility

### `--cpus`

- **Purpose:** Image-level worker processes, capped by the selected image count. `1` runs
serially in the calling process.

- **Type / default / values:** `int`; default `8`.

### Output and safety

### `--visualize`

- **Purpose:** `diagnostics.png` metadata records methods, controls, counts and overlaps. `any_two_or_more_excluded_count` counts exclusions shared by at least two methods; `all_three_excluded_count` is the three-way intersection. Its object-key join into `diagnostics.section_diagnostics` provides full density/stability evidence; full_masks lists original sections.csv and joint joint_sections.csv separately; optional full masks live in section/tail-run exports.
- **Aliases:** `--visualise`

Profile/histogram symbol and density legends occupy a separate band below the plotting area. Overlay captions are centered under each actual image panel, with independent text space.

`overlay.png` maps panels directly to `metrics.csv`: original row uses `aN_raw_*`, `aN_filtered_*` (continuity only), and `aN_screened_*` (union of enabled continuity/low/high exclusions). Explicit either/both adds a joint row with `aN_joint_raw_*`, `aN_joint_filtered_*`, `aN_joint_screened_*`. Only enabled filtering stages add panels. Each panel prints its field prefixes and max/mean/median/count or unavailable reason; max and median-nearest lines come from that exact source/stage. A median representative need not have the numerical median length. Diagnose reports support without a joint measurement row; none reports disabled support. Geometry/skeleton remain original. Candidate/excluded regions and conflicts remain in `diagnostics.png`.

Write six figures per measured object: overlay, two position profiles, two histograms and `diagnostics.png`. Original curves remain visible. Diagnostics separate original/joint source rows, low/high candidate versus excluded sampled segments and dual-axis support classes. Outer-span dashed measurement spans can cross gaps; only actual foreground intervals receive solid candidate highlighting. Maximum and median representatives remain; minimum markers/text are omitted while minimum data remains exported. Display histograms use up to 64 bins (half the finite sample count for n<128, one for constants), independently of low-KDE/high-histogram decisions. If float rounding duplicates display edges, a single positive-width near-constant display bin preserves every finite count without changing numerical high availability.

- **Type / default / values:** `bool`; default `false`


### `--save-sections`

- **Purpose:** Write `sections.csv`, `section_intervals.jsonl`, `joint_sections.csv`, `joint_intervals.jsonl`, `joint_support.jsonl` and `tail_runs.jsonl`. They are the largest outputs
by far and are only needed for interval-level review, so they stay off by default;
the per-axis summaries in `metrics.csv` and the `--visualize` figures do not depend
on them.

- **Type / default / values:** `bool`; default `false`


### `--out-dir`

- **Purpose:** New run directory. It may not equal, contain or sit inside any input directory,
including through a symlink.

- **Type / default / values:** `Path`; required.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory after preflight succeeds. Execution
failures leave partial output in place.

- **Type / default / values:** `bool`; default `false`
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

- `--mask-dir` mode accepts only PNG files. Each file is one image identity, and
  binary or alpha files hold one object while label files hold one object per
  nonzero id; disconnected regions with the same identity stay one object. The
  default encoding is `alpha`, so a grayscale mask needs `--mask-kind binary`.
- `--coco-instances` mode reads the shared instance source, so identity,
  category-reference and path checks stay source-fatal while segmentation
  problems stay attached to their annotation.
- Crowd annotations keep their source identity but receive no individual
  geometry; they are counted separately and excluded from size summaries.
- Fragmented masks are measured together, with component counts and area
  proportions. By default, section lengths use the longest single interval;
  `outer-span` includes intervening gaps. Neither identifies an anatomical body
  interval.
- View metadata is passed through only when the source declares it; a missing,
  blank, invalid or conflicting value becomes `unknown` with a diagnostic.
- Scale and correction inputs must already match the measured images; no
  resize, perspective or scale-bar inference is performed.

## Outputs

Each measured object has six requested figures. Source-aware diagnostics retain original silhouettes and distinguish numerical candidate/exclusion evidence from anatomical interpretation; numerical minima remain in data only.

With `--visualize`, figures are grouped under
`visualisations/<image-stem>__<12-character-image-key-hash>/`, then by object.
The readable image stem is preserved, including Unicode; unsafe characters are
replaced, and only overlong stems are shortened to the filesystem byte limit.
The hash includes the relative image path and extension, keeping identical
basenames separate. Naming collisions are rejected before output is overwritten.
Existing run directories are not renamed.

- `metrics.csv` holds one row per annotation or label with identity, status,
  region metrics, both axis families, filtered evidence and skeleton fields.
- `sections.csv` holds one row per axis and sampled position, including empty
  scans, decision flags and local baselines; written only with `--save-sections`.
- `section_intervals.jsonl` keeps every foreground interval, its image
  endpoints and the gaps between intervals; written only with `--save-sections`.
- `joint_sections.csv` / `joint_intervals.jsonl` preserve derived scans on the original frame/grid; they are empty for none/diagnose. `joint_support.jsonl` records original-coordinate row RLE and independent support/derived states. Successful support survives derived empty/single-pixel failure. `tail_runs.jsonl` preserves primary/check/candidate/excluded runs independently, including candidates without exclusions. These four files require `--save-sections`.
- `axes.csv` is an editable correction template; re-supply it with
  `--axes-file` to keep or change individual directions. Every angle column,
  including `pca_angle_deg`, uses the same modulo-180 convention from image +x
  toward image +y.
- `metrics_summary.csv` reports category coverage, outcome counters, view and
  scale warnings plus allowlisted scalar statistics per category and unit. It includes all original/joint raw/filtered/screened length statistics, joint support areas, tail candidate/excluded counts and cutoffs, and source/retained sample counts. Each row's `count` is the number of objects contributing finite values (not the sum of scans). Tail diagnostics contribute only for assessable methods; stage values/counts contribute only when that stage is available. Disabled/unavailable object action counts may be0 but never enter those category means. Skeleton raw/pruned values use their own skeleton_status/skeleton_pruned_status, including calibrated copies; the section-stage status rule does not apply to skeleton fields. Disabled/unavailable measurements and uncalibrated physical values are empty; count=0 has no min/max/mean/median. Object IDs, coordinates, vectors and section indices are not pooled category measurements.
- `metric_definitions.csv` names every column, its unit, estimator and
  missing-value rule.
- `skeleton_paths.jsonl` exists only when skeleton measurement was requested,
  and stays empty when no object has a measurable path.
- `logs/downstream-measure.log` and `run_provenance.json` record the requested
  and effective settings, sources, coordinate methods and per-figure outcomes.

Support classification and derived-profile availability are separate. Regular provenance retains aggregate support/tail evidence even without section exports. Saved spools and final artifact hashes use bounded reads. A corrupted support record aborts publication with failed status while preserving prior valid rows and computed counts; a late flush/close error invalidates the affected artifact. `diagnostics.publication` distinguishes provisional commits from valid published rows and retains the failing object identity. Plot-only failures retain valid measurements/RLE and report partial, nonzero outcome.

## Notes

- PCA direction is ambiguous for near-isotropic masks; anisotropy below `0.10`
  is reported and the deterministic `+x` reference is used rather than claiming
  a meaningful axis.
- A whole-mask projection span can exceed every actual section length, and an
  `outer-span` across several intervals includes empty space; interval endpoints,
  longest interval, occupied length and gaps stay in the section artifacts for inspection.
- Filtering is an engineering heuristic, not appendage removal. Broad bulges
  raise the local baseline and may produce no candidates, a continuous
  appendage rarely creates a short excursion, and runs at a profile edge or
  beside unsampled support stay retained as uncertain.
- The `2 px` floor is a selected-section-length amplitude in input pixels. It is not a count
  of scan intervals, so changing `--section-step-px` does not rescale it, while
  the window and run limit follow the object's support span.
- A profile with too little local support reports unavailable filtered
  statistics and a reason instead of zero values; raw values are never erased.
- Category coverage keeps the pre-filter image denominator. An image without
  the category is coverage absence, not a zero-size object or a failed
  measurement.
- Mixed view values and mixed known scales are warned about. Equal units do not
  make a dorsal and a lateral projection the same trait.
- Annotated `Head` masks need not follow a mandible-free head-capsule contour.
  Head geometry here is whole-mask geometry; define the intended target before
  any anatomical interpretation, and treat the result as undefined otherwise.
- Preview with `--visualize` and read the raw and filtered panels together
  before changing filter options; no option combination is a validated
  biological threshold.
- A partial run exits nonzero while keeping completed tables, and a requested
  figure that fails is reported per figure. Section tables are diagnostic
  evidence: keep the default when they are not being read, and add
  `--save-sections` when the interval endpoints matter.
- Do not point `--overwrite` at a directory holding inputs; the command refuses
  an overlapping output even without it.
- A skeleton path is a weighted geodesic through skeleton centres: it can be
  shorter than the projection span, it bends with the shape, and pruning only
  edits that graph, never the mask or the sections.
- No photograph segmentation, mask repair, photo association for mask inputs or
  automatic anatomical naming is performed.

## Version Notes

- First delivery of the command, with the `measure` extra for mask input
  (`otuformer[measure]`) and the existing `annotations` extra for COCO input
  (`otuformer[measure,annotations]`). No earlier behaviour is superseded.
- `--mask-kind` now defaults to `alpha`, matching cutout exports with a binary
  alpha channel; grayscale masks must pass `--mask-kind binary`.
