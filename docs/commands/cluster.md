# otuformer cluster

[English](cluster.md) | [中文](cluster.cn.md)

## Purpose

Cluster embeddings into morphological OTUs (morphOTUs) by UPGMA hierarchical clustering. It builds a pairwise distance matrix, constructs the dendrogram, and partitions it across a scan of distance cutoffs, with optional PCA whitening, local scaling, and bootstrap support estimation.

## Examples

```bash
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --out-dir runs/cluster
```

```bash
# Basic usage
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --out-dir runs/cluster

# With PCA whitening, local scaling, and bootstrap support
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --pca-whitening true \
    --local-scaling true \
    --support-replicates 100 \
    --out-dir runs/cluster

# Custom distance metric and cutoff range
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --distance euclidean \
    --cutoff-min 0.1 \
    --cutoff-max 0.8 \
    --cutoff-step 0.02 \
    --out-dir runs/cluster

# With label CSV for partition quality evaluation
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --label-csv labels.csv \
    --out-dir runs/cluster
```

## Parameters

### Input and identity

### `--embeddings`

- **Purpose:** Embeddings CSV.

- **Type / default / values:** `Path`; required.


### `--label-csv`

- **Purpose:** Optional label CSV for partition metrics (supports id/label or image/label). IDs and labels are read as text, so `01` and `1` are distinct. Embedding IDs must be nonempty and unique. Blank labels are ignored; identical label rows are collapsed, and conflicting labels for one ID are rejected before `--overwrite` can clear an existing report.
- **Aliases:** `--labels`

- **Type / default / values:** `Path`; default `none`.

### Clustering

### `--distance`

- **Purpose:** Distance metric for pairwise matrix: cosine or euclidean.

- **Type / default / values:** `str`; default `cosine`. Values: cosine / euclidean.
- **Constraints / effects:** cosine compares direction and is scale-insensitive; euclidean compares absolute position.


### `--prefix`

- **Purpose:** Cluster prefix used in partition table labels.

- **Type / default / values:** `str`; default `OTU`.


### `--pca-whitening`

- **Purpose:** Enable PCA whitening before distance computation (true/false).

- **Type / default / values:** `str`; default `false`. Values: true / false.


### `--pca-components`

- **Purpose:** PCA components.

- **Type / default / values:** `int`; default `256`.


### `--local-scaling`

- **Purpose:** Enable Mutual-Proximity style local scaling on distance matrix (true/false).

- **Type / default / values:** `str`; default `false`. Values: true / false.


### `--local-k`

- **Purpose:** Fixed k for local scaling (0=auto).

- **Type / default / values:** `int`; default `0`.


### `--local-k-strategy`

- **Purpose:** Auto-k strategy when --local-k=0: adaptive / sqrt / log / fixed.

- **Type / default / values:** `str`; default `adaptive`. Values: `adaptive`, `sqrt`, `log`, `fixed`.


### `--cutoff-min`

- **Purpose:** Minimum cutoff.

- **Type / default / values:** `float`; default `0.05`.


### `--cutoff-max`

- **Purpose:** Maximum cutoff (inclusive).

- **Type / default / values:** `float`; default `1.0`.


### `--cutoff-step`

- **Purpose:** Cutoff step for linear scan when --custom-cutoffs is not provided.

- **Type / default / values:** `float`; default `0.05`.


### `--custom-cutoffs`

- **Purpose:** Comma-separated cutoffs (overrides min/max/step scan).

- **Type / default / values:** `str`; default `none`.

### Support estimation

### `--support-mode`

- **Purpose:** Support estimation mode: subsample (without replacement) or bootstrap (with replacement).

- **Type / default / values:** `str`; default `subsample`. Values: `subsample`, `bootstrap`.


### `--support-replicates`

- **Purpose:** Number of support estimation replicates (0 disables).
- **Aliases:** `--num-replicates`

- **Type / default / values:** `int`; default `0`.


### `--subsample-ratio`

- **Purpose:** Feature fraction for subsample mode (ignored in bootstrap mode).

- **Type / default / values:** `float`; default `0.8`.


### `--support-display-cutoff`

- **Purpose:** Display threshold for support labels on tree visualizations.

- **Type / default / values:** `float`; default `50.0`.


### `--max-distance-pairs`

- **Purpose:** Max pairs to store.

- **Type / default / values:** `int`; default `1000000`.


### `--metrics-sample-size`

- **Purpose:** Max samples for metrics.

- **Type / default / values:** `int`; default `10000`.

### Runtime and reproducibility

### `--cpus`

- **Purpose:** Thread-pool workers for support estimation; 1 runs serially.

- **Type / default / values:** `int`; default `8`.


### `--seed`

- **Purpose:** Random seed.
- **Aliases:** `--random-state`

- **Type / default / values:** `int`; default `42`.

### Output and safety

### `--out-dir`

- **Purpose:** Output directory.

- **Type / default / values:** `Path`; default `runs/cluster`.


### `--save-bootstrap-trees`

- **Purpose:** Save all bootstrap replicate trees to UPGMA/bootstrap_trees.nwk (true/false).

- **Type / default / values:** `str`; default `false`. Values: true / false.


### `--save-distances`

- **Purpose:** Save full pairwise distance matrix to distance_statistics/distance_matrix.csv (true/false).

- **Type / default / values:** `str`; default `false`. Values: true / false.


### `--overwrite`

- **Purpose:** Clear an existing non-empty output directory.

- **Type / default / values:** `bool`; default `false`.
- **Constraints / effects:** Preflight runs before any deletion; execution failures leave partial output in place.


## Inputs

`--embeddings` is an `embeddings.csv` from `extract`. Optional `--label-csv` (alias `--labels`) accepts `id/label` or `image/label` for partition metrics.

## Outputs

- `UPGMA/UPGMA_Cosine.nwk` — Newick format phylogenetic tree
- `UPGMA/partitions/partition_scan.csv` — Threshold scan results
- `UPGMA/partitions/tables/partition_<cutoff>_assignments.csv` — OTU assignments at each cutoff
- `UPGMA/partitions/tables/partition_<cutoff>_summary.csv` — Cluster membership per cutoff
- `UPGMA/partitions/UPGMA_tree_partitions.pdf` — Tree and partition visualization
- `UPGMA/metrics.csv` — Partition quality metrics (when `--label-csv` is provided)
- `UPGMA/metrics_dashboard.pdf` — Metrics dashboard (when `--label-csv` is provided)
- `distance_statistics/distance_stats.csv` — Distance distribution statistics
- `distance_statistics/distance_matrix.csv` — Pairwise distance matrix (with `--save-distances`)
- `distance_statistics/pairwise_distance_summary_intra-class_raw.csv` — Within-class distance summary (when `--label-csv` is provided)
- `distance_statistics/` — Distribution plots

### `<cutoff>` in file names

Cutoffs are written with up to six decimals, trailing zeros removed: `0.30` is
named `0.3`, `0.05` stays `0.05`. Distinct cutoffs that would share a name are
rejected before any partition table is written, so space custom cutoffs at
least `1e-6` apart. Consumers (`annotate`,
`diversity`) read the number back from the name, so any cutoff whose tag is
unique works as an input.

### Assignment and summary tables

`partition_<cutoff>_assignments.csv` has one row per individual:

| Field | Meaning |
| --- | --- |
| `id` | Individual identity from the embeddings table. |
| `cluster` | OTU label, `<prefix>_<n>` numbered by descending cluster size. |
| `sample` | Sample of the individual, present only when `--embeddings` carried a `sample` column. |

Rows follow the cluster order (largest first, ties by first member) and keep the
embeddings row order inside each cluster, so the OTU numbering is reproducible
for the same input but is not an identity across runs with different data.

`partition_<cutoff>_summary.csv` holds `cluster`, `size`, `members` and, when the
embeddings carry samples, `sample` between them. With a sample column there is
one row per cluster and sample, and `size` counts that sample's members only;
`members` lists them separated by `;`.

`partition_scan.csv` holds `threshold` and `clusters` for every scanned cutoff,
sorted by ascending threshold.

### Distance tables

`distance_stats.csv` has one row: `name`, `n_samples`, and `min`, `max`, `mean`,
`std`, `median`, `p01`, `p05`, `p10`, `p25`, `p50`, `p75`, `p90`, `p95`, `p99`
of the upper-triangle pairwise distances. Distances use the selected
`--distance` metric (default cosine): cosine distances are dimensionless and
bounded by `[0, 2]`; euclidean distances are in the embedding space units and
bounded only below by zero. The `name` field carries the metric, for example
`raw_cosine` or `raw_euclidean`.

`distance_matrix.csv` is a square matrix whose row and column labels are the
individual IDs in embeddings order; the leading header cell is empty. The first
column repeats the row labels.

The intra-class summary has one row per label class: `class`, `n_samples`,
`n_pairs`, `mean`, `median`, `std`, `min`, `max`, `q25`, `q75`, sorted by class
label. A class with fewer than two samples is still listed, and its statistics
are empty cells because the values are undefined rather than zero.

### `metrics.csv` fields

`UPGMA/metrics.csv` holds one row per cutoff. The partition columns describe the
metrics linkage rebuilt from the aligned labeled cohort and its seeded
`--metrics-sample-size` subset. `monophyly_proportion` is not a partition
column: it is computed once on the fixed output UPGMA tree and repeated across
rows.

| Field | Definition |
| --- | --- |
| `cutoff` | Distance cutoff of the row. |
| `NMI`, `ARI`, `AMI` | Normalized mutual information, adjusted Rand index and adjusted mutual information against the true labels. |
| `v_measure`, `homogeneity`, `completeness` | V-measure and its homogeneity/completeness components against the true labels. |
| `BCubed_precision`, `BCubed_recall`, `BCubed_fscore` | BCubed precision, recall and their harmonic mean. |
| `purity` | Share of each predicted cluster taken by its majority true species, averaged over individuals. |
| `n_OTUs`, `n_true_species` | Predicted cluster count and true species count. |
| `OTU_species_ratio` | `n_OTUs / n_true_species`. |
| `splitting_index`, `lumping_index` | Mean OTUs per true species and mean true species per OTU. |
| `silhouette_cluster` | Silhouette of the predicted partition in L2-normalised embedding space with cosine distance; sampled from cluster-stratified subsets only when there are more than 5000 individuals and more than 5 clusters. |
| `WSS` | Within-cluster sum of squares in embedding space. |
| `silhouette_species` | Silhouette of the true labels, identical on every row; the column is absent when fewer than two species or one individual is available. |
| `monophyly_proportion` | Share of labeled species whose labeled tips are exactly the labeled descendants of one clade of the fixed output tree. Under partial coverage only labeled tips are scored: an unlabeled tip neither joins nor breaks a species, and a represented singleton species counts as monophyletic. The denominator is the number of species represented by a matched label. Independent of `--metrics-sample-size`, the sampling seed and the cutoff. Empty when no labeled tip is present in the tree. |

A metric that cannot be computed is an empty cell, not a missing column, except
for `silhouette_species` as noted. Precision is the full float value pandas
writes; the dashboard, not the CSV, does any rounding.

This value is a property of the fixed output topology and the labels, not of the
sampled partition tree; see the [workflow execution efficiency design](../superpowers/specs/2026-11-18-workflow-execution-efficiency-design.md)
and its [implementation plan](../superpowers/plans/2026-11-19-workflow-execution-efficiency.md)
(2026-11-19).
