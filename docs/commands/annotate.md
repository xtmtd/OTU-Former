# otuformer annotate

[English](annotate.md) | [中文](annotate.cn.md)

## Purpose

Apply expert corrections to a partition produced by `cluster` and write them back as refined OTU assignments. Rows listed in the corrections CSV override the original cluster; every other row is kept unchanged. With embeddings it also recomputes intra-class distances and draws an annotated UPGMA tree.

## Examples

```bash
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --out-dir runs/annotate
```

```bash
# Basic usage
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --out-dir runs/annotate

# With embeddings (recompute intra-class distances and annotated UPGMA tree)
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --embeddings runs/extract/embeddings.csv \
    --show-annotation-bar \
    --out-dir runs/annotate
```

## Parameters

### Input and identity

### `--raw-assignments`

- **Purpose:** Raw partition assignment CSV from cluster output: .../UPGMA/partitions/tables/partition_<cutoff>_assignments.csv

- **Type / default / values:** `Path`; required.


### `--corrections`

- **Purpose:** Corrections CSV. Recommended: edit from raw assignments. Minimum required columns: id (or image), cluster.

- **Type / default / values:** `Path`; required.


### `--embeddings`

- **Purpose:** Optional embeddings CSV for distance recomputation. If omitted, both pairwise_distance_summary_intra-class.csv and UPGMA_tree_partitions_annotated.pdf are skipped.

- **Type / default / values:** `Path`; default `none`.

### Evaluation and reporting

### `--support-display-cutoff`

- **Purpose:** Only display bootstrap support labels >= this value in annotated UPGMA PDF.

- **Type / default / values:** `float`; default `50.0`.


### `--figure-width`

- **Purpose:** Optional width (inches) for annotated UPGMA PDF. Height is still driven by tip count.

- **Type / default / values:** `float`; default `none`.


### `--annotate-bar-width`

- **Purpose:** Relative width of corrected OTU color bars in annotated UPGMA PDF.

- **Type / default / values:** `float`; default `0.08`.


### `--show-annotation-bar`

- **Purpose:** Show corrected OTU annotation bars in annotated UPGMA PDF.

- **Type / default / values:** `bool`; default `false`.


### `--show-partitioning-bars`

- **Purpose:** Show partitioning bars in annotated UPGMA PDF.

- **Type / default / values:** `bool`; default `false`.

### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/annotate`.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--raw-assignments` is a raw partition assignment CSV from `cluster`. `--corrections` needs at least `id` (or `image`) plus a corrected cluster column; editing a copy of the raw assignments is recommended. Optional `--embeddings` enables intra-class distance recomputation.

## Outputs

- `partition_<cutoff>_assignments.csv` — Corrected assignments: `id`, `cluster` and, when the input carried it, `sample`; rows keep the input order.
- `partition_<cutoff>_assignments_changed_only.csv` — Changed rows only: `id`[, `sample`], `old_cluster`, `new_cluster`.
- `otu_table.csv` — OTU count table: `sample` plus one column per OTU, ordered `OTU_1`, `OTU_2`, …, `OTU_10` (natural number order), with samples as rows in sorted order.
- `pairwise_distance_summary_intra-class.csv` — Intra-class distance summary (with `--embeddings`): `class`, `n_samples`, `n_pairs`, `mean`, `median`, `std`, `min`, `max`, `q25`, `q75`; a singleton class is listed with empty statistics.
- `UPGMA_tree_partitions_annotated.pdf` — Annotated UPGMA tree (with `--embeddings`)
- `annotation_summary.json` — Correction summary

The `<cutoff>` tag is the cutoff as written by `cluster`: up to six decimals
with trailing zeros removed, so `0.30` appears as `0.3`. When the input has no
`sample` column, `otu_table.csv` labels its single sample row `all_samples` and
the per-class summary uses the cluster name as `class`.
