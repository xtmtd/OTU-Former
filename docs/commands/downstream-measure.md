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

## Usage

```bash
otuformer downstream measure --mask-dir MASKS --out-dir OUT [OPTIONS]
otuformer downstream measure --coco-instances INSTANCES --input-images-dir IMAGES --out-dir OUT [OPTIONS]
```

Exactly one input mode is active per run. The command validates the whole input
inventory and every supplied correction file before it creates or clears the
output directory, then writes ordered tables, an optional figure set and one run
record.

## Parameters

### `--input-images-dir`

Root directory of the original images. Required with `--coco-instances`, where it
resolves `file_name` references and supplies the optional co-registered
background for figures.

**Default:** none.

### `--coco-instances`

COCO instance annotation file. Every selected annotation must carry a decodable
segmentation mask; declared `area` and `bbox` remain source metadata and never
become measured truth.

**Default:** none.

### `--categories`

Exact COCO category name to measure; repeat the option to select several names.
Validation rejects unknown names, and a filter that selects no annotation is an
input error.

**Default:** every source category.

### `--mask-dir`

Directory of existing PNG masks, scanned recursively. JPEG, palette, RGB, soft
alpha and ambiguous layouts are rejected instead of being guessed.

**Default:** none.

### `--mask-kind`

PNG encoding for `--mask-dir`: `alpha` (RGBA whose alpha channel is exactly 0/1 or
0/255, the usual cutout export), `binary` (one 8-bit grayscale channel holding
0/1 or 0/255) or `labels` (integer ids, one object per nonzero id). The value must
match the files: an RGBA cutout read as `binary`, or a grayscale mask read as
`alpha`, is rejected per file with an actionable reason. The option is an error
with `--coco-instances`.

**Default:** `alpha`.

### `--section-step-px`

Scan-offset spacing in original-image pixels. Finer steps show narrow detail and
cost runtime and table size; coarser steps can miss a narrow raw peak and reduce
local filter references.

**Default:** `1.0`.

### `--section-interval-policy`

Selects the per-section length used by continuity filtering, raw/filtered
summaries, and position/histogram plots. `longest` uses the longest single
continuous interval on each scan line; `outer-span` reproduces the legacy
first-to-last endpoint distance, including gaps between intervals. All interval
endpoints, `longest_interval_length_px`, occupied length, and outer span are
preserved during calculation and exported in `sections.csv` and
`section_intervals.jsonl` with `--save-sections`. `metrics.csv` records the
policy beside each measured object's summaries, and figures name it explicitly. Equal longest
intervals resolve to the first interval in sorted coordinate order. This is a
geometric convention, not body-interval or anatomical-region detection.

**Default:** `longest`.

### `--section-filter`

`continuity` applies the downward-blind, upward-only short-excursion heuristic
to the policy-selected section length; `none` keeps raw sections only. Raw
evidence is preserved either way.

**Default:** `continuity`.

### `--filter-window-fraction`

Full local-baseline window width as a fraction of the scan-offset support span.
The window is centred on the assessed sample, includes it and is truncated at
profile edges and sampled empty sections.

**Default:** `0.10`.

### `--filter-mad-multiplier`

Upward threshold in scaled median absolute deviations. A section is a candidate
when its selected section length exceeds the including-sample local median by more than
`max(multiplier * 1.4826 * MAD, 2 px)`.

**Default:** `3.0`.

### `--filter-max-excursion-fraction`

Maximum spatial extent of a consecutive candidate run, as a fraction of the
scan-offset support span. It limits how many scan positions are flagged, not the
anatomical length of any appendage.

**Default:** `0.05`.

### `--axes-file`

Per-object angle corrections exported by a previous run. `override_angle_deg` is
written in degrees measured from image +x toward image +y, which is clockwise on
a normal display because y grows downward, and is normalized modulo 180, so
`10`, `190` and `-170` all name the same line; a line has no direction. The angle
fixes the section-line axis 1 and axis 2 is its perpendicular, while scan offsets
still advance along the normal. Blank keeps the automatic PCA direction.

**Default:** none.

### `--pixel-size-um`

Isotropic micrometres per pixel for the current input resolution. Lengths are
multiplied by the scale and areas by its square; angles and ratios are unchanged.

**Default:** none, which leaves objects uncalibrated.

### `--calibration-file`

CSV with `image_key,pixel_size_um` rows. A per-image value overrides
`--pixel-size-um`; unknown keys, duplicates and nonpositive values are rejected.

**Default:** none.

### `--skeleton-length`

Measure a centre-line on the largest 8-connected component of each object:
skeletonize it, build a weighted pixel graph, and take the endpoint pair with the
greatest shortest-path distance. The output reports that path length in pixels
and calibrated units, its straight endpoint chord, the path/chord ratio, endpoint
and junction counts, and the area ignored because it belongs to other components.
It answers "how long and how bent is the thin centre line?", not "how long is the
body": a skeleton can be shorter than the projection span, and loops have no
endpoint pair at all.

**Default:** off.

### `--skeleton-prune-length-px`

Short spine-like spurs (a few pixels at a leg tip or a ragged edge) can divert the
geodesic, so this threshold names terminal branches, meaning an endpoint up to its
first junction, whose pixel length is at most the value. All qualifying branches
are removed in one simultaneous pass, junctions are kept, and the main path is
recomputed on the pruned graph. Raw and pruned paths are both reported, so the
effect stays auditable. Supplying it implies `--skeleton-length`.

**Default:** none, which prunes nothing.

### `--cpus`

Image-level worker processes, capped by the selected image count. `1` runs
serially in the calling process.

**Default:** `8`.

### `--visualise`

Write the per-object overlay plus unfiltered position profiles and span
histograms. Filtering adds a second, equally scaled overlay panel.

**Default:** off.

### `--save-sections`

Write `sections.csv` and `section_intervals.jsonl`. They are the largest outputs
by far and are only needed for interval-level review, so they stay off by default;
the per-axis summaries in `metrics.csv` and the `--visualise` figures do not depend
on them.

**Default:** off.

### `--out-dir`

New run directory. It may not equal, contain or sit inside any input directory,
including through a symlink.

**Default:** required.

### `--overwrite`

Clear an existing non-empty output directory after preflight succeeds. Execution
failures leave partial output in place.

**Default:** off.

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

With `--visualise`, figures are grouped under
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
- `axes.csv` is an editable correction template; re-supply it with
  `--axes-file` to keep or change individual directions. Every angle column,
  including `pca_angle_deg`, uses the same modulo-180 convention from image +x
  toward image +y.
- `metrics_summary.csv` reports category coverage, outcome counters, view and
  scale warnings plus allowlisted scalar statistics per category and unit.
- `metric_definitions.csv` names every column, its unit, estimator and
  missing-value rule.
- `skeleton_paths.jsonl` exists only when skeleton measurement was requested,
  and stays empty when no object has a measurable path.
- `logs/downstream-measure.log` and `run_provenance.json` record the requested
  and effective settings, sources, coordinate methods and per-figure outcomes.

## Examples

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
    --pixel-size-um 0.42 --visualise \
    --out-dir runs/measure-head-pronotum
```

Reusing an exported correction file, disabling filtering and adding a skeleton:

```bash
otuformer downstream measure \
    --mask-dir masks/ --axes-file runs/measure-masks/axes.csv \
    --section-filter none --skeleton-length --cpus 4 \
    --out-dir runs/measure-corrected
```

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
- Preview with `--visualise` and read the raw and filtered panels together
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
