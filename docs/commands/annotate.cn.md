# otuformer annotate

[English](annotate.md) | [中文](annotate.cn.md)

## 目的

把专家校正应用到 `cluster` 产出的划分上，回写为精化后的 OTU 分配。校正 CSV 中列出的行会覆盖原 cluster，其余行保持不变。提供嵌入向量时，还会重新计算类内距离并绘制带标注的 UPGMA 树。

## 示例

```bash
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --out-dir runs/annotate
```

```bash
# 基本用法
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --out-dir runs/annotate

# 带嵌入向量（重新计算类内距离与标注 UPGMA 树）
otuformer annotate \
    --raw-assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --corrections corrections.csv \
    --embeddings runs/extract/embeddings.csv \
    --show-annotation-bar \
    --out-dir runs/annotate
```

## 参数

### 输入与标识

### `--raw-assignments`

- **用途:** 来自 cluster 输出的原始分区分配 CSV：.../UPGMA/partitions/tables/partition_<cutoff>_assignments.csv

- **类型/默认值/取值:** `Path`; 必填。


### `--corrections`

- **用途:** 校正 CSV。推荐从原始分配文件开始编辑。最少需要 id（或 image）与 cluster 列。

- **类型/默认值/取值:** `Path`; 必填。


### `--embeddings`

- **用途:** 用于重新计算距离的可选嵌入 CSV。省略时会跳过 pairwise_distance_summary_intra-class.csv 与 UPGMA_tree_partitions_annotated.pdf。

- **类型/默认值/取值:** `Path`; 默认 `none`。

### 评估与报告

### `--support-display-cutoff`

- **用途:** 只在带标注的 UPGMA PDF 中显示 >= 该值的自举支持度标签。

- **类型/默认值/取值:** `float`; 默认 `50.0`。


### `--figure-width`

- **用途:** 带标注 UPGMA PDF 的可选宽度（英寸）。高度仍由末端数量决定。

- **类型/默认值/取值:** `float`; 默认 `none`。


### `--annotate-bar-width`

- **用途:** 带标注 UPGMA PDF 中修正后 OTU 色条的相对宽度。

- **类型/默认值/取值:** `float`; 默认 `0.08`。


### `--show-annotation-bar`

- **用途:** 在带标注的 UPGMA PDF 中显示修正后的 OTU 标注条。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--show-partitioning-bars`

- **用途:** 在带标注的 UPGMA PDF 中显示分区条。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/annotate`。


### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

`--raw-assignments` 是来自 `cluster` 的原始划分分配 CSV。`--corrections` 至少需要 `id`（或 `image`）与修正后的 cluster 列；建议从原始分配副本开始编辑。可选的 `--embeddings` 用于重新计算类内距离。

## 输出

- `partition_<cutoff>_assignments.csv` — 校正后的分配：`id`、`cluster`，输入带 `sample` 时还包含 `sample`；行序保持输入顺序。
- `partition_<cutoff>_assignments_changed_only.csv` — 仅变更行：`id`[, `sample`]、`old_cluster`、`new_cluster`。
- `otu_table.csv` — OTU 计数表：`sample` 加每个 OTU 一列，列序为 `OTU_1`、`OTU_2`、…、`OTU_10`（数字自然序），样本按排序后的顺序作为行。
- `pairwise_distance_summary_intra-class.csv` — 类内距离摘要（提供 `--embeddings` 时）：`class`、`n_samples`、`n_pairs`、`mean`、`median`、`std`、`min`、`max`、`q25`、`q75`；单成员的类仍会列出，统计量为空。
- `UPGMA_tree_partitions_annotated.pdf` — 标注 UPGMA 树（提供 `--embeddings` 时）
- `annotation_summary.json` — 校正摘要

`<cutoff>` 与 `cluster` 写出的一致：最多六位小数并去掉末尾的零，因此 `0.30` 表现为 `0.3`。输入没有 `sample` 列时，`otu_table.csv` 把唯一的样本行标为 `all_samples`，类内摘要的 `class` 使用簇名。
