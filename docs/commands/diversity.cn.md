# otuformer diversity

[English](diversity.md) | [中文](diversity.cn.md)

## 目的

从分区分配 CSV 或 OTU 表计算群落 alpha 多样性。每个丰度阈值都会输出 Richness、Chao1、ACE、Shannon、Simpson、Hill 数与 Pielou 均匀度。Faith's PD 通过 `--phylo` 计算，推荐基于 OTU 质心嵌入。

## 示例

```bash
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --out-dir runs/diversity
```

```bash
# 从分区分配计算
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --out-dir runs/diversity

# 启用 Faith's PD（推荐：内部构建 OTU 质心 NJ 树）
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --phylo \
    --embeddings runs/extract/embeddings.csv \
    --save-nj-tree \
    --support-replicates 100 \
    --out-dir runs/diversity

# 旧方式：基于现有 Newick 树计算 Faith's PD
otuformer diversity \
    --assignments runs/cluster/UPGMA/partitions/tables/partition_0.3_assignments.csv \
    --phylo \
    --tree runs/cluster/UPGMA/UPGMA_Cosine.nwk \
    --out-dir runs/diversity

# 从 OTU 表计算
otuformer diversity \
    --otu-table-csv otu_table.csv \
    --out-dir runs/diversity
```

## 参数

### 输入与标识

### `--assignments`

- **用途:** 分区分配 CSV（id/image、cluster，可选 sample）。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--otu-table-csv`

- **用途:** OTU 表 CSV（样本列 + OTU ID 表头）。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--otu-table-has-header`

- **用途:** 强制将 OTU 表首行作为表头（OTU ID 为数字时必需）。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--embeddings`

- **用途:** 来自 extract 步骤的 embeddings.csv。与 --phylo 一起提供时，会自动构建 OTU 质心 NJ 树用于 Faith's PD。比 --tree 更推荐。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--tree`

- **用途:** 旧方式：用于 Faith's PD 的 Newick 树路径（无 --embeddings 时使用）。

- **类型/默认值/取值:** `Path`; 默认 `none`。

### 多样性指标

### `--min-abundance`

- **用途:** 逗号分隔的最小丰度阈值。

- **类型/默认值/取值:** `str`; 默认 `0,2,5`。


### `--phylo`

- **用途:** 计算系统发育多样性（Faith's PD）。提供 --embeddings（推荐，由 OTU 质心构建 NJ 树）或 --tree（旧 UPGMA Newick）。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 支持度估计

### `--support-replicates`

- **用途:** NJ 树的自助复制次数（0 = 关闭）。将带标注的共识 Newick 写入 <out-dir>/NJ_OTU_bootstrap.nwk。
- **兼容别名:** `--nj-bootstrap`

- **类型/默认值/取值:** `int`; 默认 `0`。


### `--support-mode`

- **用途:** 自助法模式：'subsample'（默认）或 'bootstrap'。
- **兼容别名:** `--nj-bootstrap-mode`

- **类型/默认值/取值:** `str`; 默认 `subsample` · 取值： subsample / bootstrap。


### `--subsample-ratio`

- **用途:** 每个自助复制抽样的嵌入维度比例（subsample 模式）。
- **兼容别名:** `--nj-subsample-ratio`

- **类型/默认值/取值:** `float`; 默认 `0.8`。

### 运行时与可复现性

### `--cpus`

- **用途:** 用于 NJ 自助法支持估计的线程池工作线程数；1 表示串行。

- **类型/默认值/取值:** `int`; 默认 `8`。

### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/diversity`。


### `--save-nj-tree`

- **用途:** 将 OTU 质心 NJ Newick 保存到 <out-dir>/NJ_OTU.nwk。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--save-nj-centroids`

- **用途:** 将 OTU 质心嵌入保存到 <out-dir>/NJ_OTU_centroids.csv。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

必须二选一提供输入：`--assignments`（划分分配 CSV）或 `--otu-table-csv`（样本列加 OTU ID 列）。`--phylo` 可搭配 `--embeddings`；`--tree` 是无嵌入时的旧 Faith's PD 路径。OTU 表中的非数字单元格会被读作计数 0 而非报错，因此其他工具生成的表请先自行校验。

## 输出

- `diversity_indices.csv` — 全局多样性指数；每个指数一行，每个 `--min-abundance` 阈值一列。
- `per-sample/` — 按样本输出的多样性文件（存在有效 sample 列时）。
- `NJ_OTU.nwk` — OTU 质心 NJ 树（配合 `--embeddings --save-nj-tree`）。
- `NJ_OTU_bootstrap.nwk` — 带自举支持度标注的 NJ 树（配合 `--support-replicates > 0`）。
- `NJ_OTU_centroids.csv` — OTU 质心嵌入（配合 `--save-nj-centroids`）：`cluster`、`dim_0`、`dim_1`、…；行序为 OTU 标签的自然序（`OTU_2` 在 `OTU_10` 之前），这也是 NJ 树尖端的顺序。

`diversity_indices.csv` 与每个 `per-sample/` 文件布局一致：一个 `metric` 列，加每个阈值一列 `min_abundance_<n>`，列序即命令行给出的阈值顺序（不重新排序），行序即下文指标的计顺序。精度为 pandas 写出的完整浮点值；无法计算的指数写为空单元格而非缺行。

各指标的定义见下方**说明**。

## 说明

**指标。** 下列指数写入 `diversity_indices.csv`；当样本标签有效时，还会按样本写入 `per-sample/`：

- `Richness` — 唯一 OTU 数。
- `Chao1` — 估计丰富度（考虑稀有 OTU）。
- `ACE` — 基于丰度的覆盖度估计量。
- `Shannon` — 基于熵的多样性（越高越多样）。
- `Simpson` — 两个个体属于不同 OTU 的概率（越高越多样）。
- `Hill_q0`、`Hill_q1`、`Hill_q2` — Hill 数（0、1、2 阶的丰富度/均匀度/多样性）。
- `Pielou_J` — 均匀度（`Shannon / log(richness)`）。
- Faith's PD (MPD) — 形态学系统发育多样性，通过 `scikit-bio` 的 `alpha_diversity('faith_pd')` 计算最小生成子树的枝长之和。
- `MPD_w` — 丰度加权的有根 PD（rPD_w），枝长按下行类群的相对丰度加权。
- `PD_richness_norm` — Faith's PD 除以物种丰富度（每个物种的 PD）。
