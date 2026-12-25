# otuformer embedding metrics

[English](embedding-metrics.md) | [中文](embedding-metrics.cn.md)

## Purpose

`pretrain`, `finetune`, and `extract` compute the same embedding-quality metrics
under the same field names. This document defines those shared metrics, when each
one is unavailable, where the values are written, and how the definitions changed.

Each affected command documents its own flags and defaults; this document links
to them rather than restating them.

## Affected Commands

| Command | Where the metrics are written | Document |
|---|---|---|
| `otuformer pretrain` | `logs/metrics.pretrain.csv` | [pretrain](pretrain.md) |
| `otuformer finetune` | `logs/metrics.finetune.csv` | [finetune](finetune.md) |
| `otuformer extract` | `metrics.csv` in the output directory | [extract](extract.md) |
| `otuformer cluster` | `UPGMA/metrics.csv` (partition and tree metrics, not the shared fields below) | [cluster](cluster.md) |

## Metrics

- `Linear_Probing_Acc` is the ordinary CV accuracy; `Linear_Probing_Balanced_Acc`
  is the class-balanced accuracy from the same CV pass.
- The historical fields `kNN_Acc_k1`, `kNN_Acc_k5`, and `kNN_Acc_k20` are
  retained.
- `mAP` ranks only non-query samples and excludes queries with no non-self
  relevant item. `Recall@k` intentionally keeps every query in its denominator,
  including singleton labels; the two singleton-query conventions differ on
  purpose for historical comparability.
- `Silhouette_Score` is the cosine silhouette computed against the true labels.

## Availability Rules

- Cross-validated kNN and linear-probe scores share one explicit shuffled
  `StratifiedKFold(shuffle=True, random_state=42)`. The fold count is
  `min(5, smallest class count)`, so a two-class dataset is no longer forced to
  two folds. Every CV metric is unavailable when a class has a single sample.
- A requested `k` larger than the smallest training fold (or than
  `n_samples - 1` for `Recall@k`) is unavailable rather than silently renamed.
- Metrics that cannot be computed are written as empty CSV fields and appear as
  gaps, not zeros, in training plots. Clustering metrics are unavailable when
  there are fewer distinct normalized embeddings than classes, instead of
  fabricating a single cluster.

## CSV Fields

`extract` writes `metrics.csv` when `--label-csv` provides at least two classes.
All three commands use the same embedding field names: `kNN_Acc_k1`, `kNN_Acc_k5`,
`kNN_Acc_k20`, `Linear_Probing_Acc`, `Linear_Probing_Balanced_Acc`, `mAP`,
`Recall@k`, and `Silhouette_Score`. `pretrain` and `finetune` also append the completed-epoch training summary to
each evaluation row in `metrics.<task>.csv`: `total_epochs`, update count,
`train_loss`, elapsed time and semantic optimizer-group LR columns (`lr` for a
single group, `decay_lr`/`no_decay_lr` for a weight-decay split, or the resolved
`backbone_lr`/`head_lr`/`projector_lr`/`prototype_lr`/`readout_lr` names). Rows
are written only at successful evaluation saves (default every 10 epochs plus
the final epoch); embedding evaluations and training summaries share that row,
and no per-epoch placeholder rows or monitor/best columns are written for these
two final/latest-only trainers. When curves are regenerated in an existing
output directory, prior combined rows from `metrics.<task>.csv` are retained
with the current invocation's epoch history; epochs from an earlier
`--disable-embedding-metrics` invocation have no persisted full-epoch CSV
history and are not fabricated from sampled instant rows.

`cluster` also writes a `metrics.csv`, but it is a different product: one row per
cutoff with partition-quality columns and the tree-level `monophyly_proportion`,
which is measured on the fixed output UPGMA tree and is documented in
[cluster](cluster.md). It does not use the shared embedding-metric field names
above.

## Version Notes

- **v0.7.1** — CV fold selection, subsample ordering, `mAP` self-inclusion, and
  unsupported-value handling changed, so older values are not comparable. Field
  names and historical rows stay readable, and a resumed v0.7.0
  `metrics.pretrain.csv`/`metrics.finetune.csv` gains an empty
  `Linear_Probing_Balanced_Acc` column in place.
