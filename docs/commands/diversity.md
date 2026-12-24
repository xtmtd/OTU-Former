# otuformer diversity

[English](diversity.md) | [中文](diversity.cn.md)

## Purpose

Compute community alpha diversity from a partition assignment CSV or an OTU table. Richness, Chao1, ACE, Shannon, Simpson, Hill numbers, and Pielou evenness are written for every abundance threshold. Faith's PD is available through `--phylo`, preferably from OTU-centroid embeddings.

## Examples

```bash
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --out-dir runs/diversity
```

```bash
# From partition assignments
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --out-dir runs/diversity

# With Faith's PD from OTU-centroid NJ (recommended)
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --phylo \
    --embeddings runs/extract/embeddings.csv \
    --save-nj-tree \
    --support-replicates 100 \
    --out-dir runs/diversity

# Legacy Faith's PD path from an existing Newick tree
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --phylo \
    --tree runs/cluster/UPGMA/UPGMA_Cosine.nwk \
    --out-dir runs/diversity

# From OTU table
otuformer diversity \
    --otu-table-csv otu_table.csv \
    --out-dir runs/diversity
```

## Parameters

### Input and identity

### `--assignments`

- **Purpose:** Partition assignment CSV (id/image, cluster, optional sample).

- **Type / default / values:** `Path`; default `none`.


### `--otu-table-csv`

- **Purpose:** OTU table CSV (sample column + OTU ID headers).

- **Type / default / values:** `Path`; default `none`.


### `--otu-table-has-header`

- **Purpose:** Force first row of OTU table as header (required if OTU IDs are numeric).

- **Type / default / values:** `bool`; default `false`.


### `--embeddings`

- **Purpose:** embeddings.csv from the extract step. When provided with --phylo, an OTU-centroid NJ tree is built automatically for Faith's PD. Recommended over --tree.

- **Type / default / values:** `Path`; default `none`.


### `--tree`

- **Purpose:** Legacy: Newick tree path for Faith's PD (used when --embeddings is absent).

- **Type / default / values:** `Path`; default `none`.

### Diversity metrics

### `--min-abundance`

- **Purpose:** Comma-separated min abundance thresholds.

- **Type / default / values:** `str`; default `0,2,5`.


### `--phylo`

- **Purpose:** Compute phylogenetic diversity (Faith's PD). Provide --embeddings (recommended, NJ tree built from OTU centroids) or --tree (legacy UPGMA Newick).

- **Type / default / values:** `bool`; default `false`.

### Support estimation

### `--support-replicates`

- **Purpose:** Number of bootstrap replicates for the NJ tree (0 = disabled). Writes annotated consensus Newick to <out-dir>/NJ_OTU_bootstrap.nwk.
- **Aliases:** `--nj-bootstrap`

- **Type / default / values:** `int`; default `0`.


### `--support-mode`

- **Purpose:** Bootstrap mode: 'subsample' (default) or 'bootstrap'.
- **Aliases:** `--nj-bootstrap-mode`

- **Type / default / values:** `str`; default `subsample`. Values: subsample / bootstrap.


### `--subsample-ratio`

- **Purpose:** Fraction of embedding dims per bootstrap replicate (subsample mode).
- **Aliases:** `--nj-subsample-ratio`

- **Type / default / values:** `float`; default `0.8`.

### Runtime and reproducibility

### `--cpus`

- **Purpose:** Thread-pool workers for NJ bootstrap support estimation; 1 runs serially.

- **Type / default / values:** `int`; default `8`.

### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/diversity`.


### `--save-nj-tree`

- **Purpose:** Save the OTU-centroid NJ Newick to <out-dir>/NJ_OTU.nwk.

- **Type / default / values:** `bool`; default `false`.


### `--save-nj-centroids`

- **Purpose:** Save OTU centroid embeddings to <out-dir>/NJ_OTU_centroids.csv.

- **Type / default / values:** `bool`; default `false`.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

Exactly one input mode is required: `--assignments` (partition assignment CSV) or `--otu-table-csv` (sample column plus OTU ID columns). `--phylo` takes optional `--embeddings`; `--tree` is the legacy Faith's PD path used when embeddings are absent. An OTU table cell that is not a number is read as a zero count rather than rejected, so validate a table from another tool before relying on its indices.

## Outputs

- `diversity_indices.csv` — Global diversity indices; one row per index and one column per `--min-abundance` threshold.
- `per-sample/` — Per-sample diversity files (when a valid sample column exists).
- `NJ_OTU.nwk` — OTU-centroid NJ tree (with `--embeddings --save-nj-tree`).
- `NJ_OTU_bootstrap.nwk` — NJ tree with bootstrap support labels (with `--support-replicates > 0`).
- `NJ_OTU_centroids.csv` — OTU centroid embeddings (with `--save-nj-centroids`): `cluster`, `dim_0`, `dim_1`, …; rows follow natural OTU order (`OTU_2` before `OTU_10`), which is also the NJ tip order.

`diversity_indices.csv` and every `per-sample/` file share one layout: a `metric`
column plus one `min_abundance_<n>` column per threshold, in the order the
thresholds were given on the command line (not sorted), and rows in the order the
indices are computed below. Precision is the full float value pandas writes; an
index that cannot be computed is an empty cell, not a missing row.

The definitions of the computed indices are in **Notes** below.

## Notes

**Metrics.** Every index below is written to `diversity_indices.csv`, and per sample to `per-sample/` when sample labels are valid:

- `Richness` — number of unique OTUs.
- `Chao1` — estimated richness (accounts for rare OTUs).
- `ACE` — abundance-based coverage estimator.
- `Shannon` — entropy-based diversity (higher = more diverse).
- `Simpson` — probability two individuals differ (higher = more diverse).
- `Hill_q0`, `Hill_q1`, `Hill_q2` — Hill numbers (richness/evenness/diversity at orders 0, 1, 2).
- `Pielou_J` — evenness (`Shannon / log(richness)`).
- Faith's PD (MPD) — morphological phylogenetic diversity, computed as the sum of branch lengths of the minimal spanning subtree via `scikit-bio` `alpha_diversity('faith_pd')`.
- `MPD_w` — abundance-weighted rooted PD (rPD_w), branches weighted by relative abundance of descending taxa.
- `PD_richness_norm` — Faith's PD divided by species richness (PD per species).
