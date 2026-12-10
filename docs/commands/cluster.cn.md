# otuformer cluster

[English](cluster.md) | [中文](cluster.cn.md)

## 目的

通过 UPGMA 层次聚类把嵌入向量划分为形态学 OTU（morphOTU）。它构建两两距离矩阵、生成树状图，并在距离 cutoff 扫描过程中完成划分，可选启用 PCA 白化、局部缩放与 bootstrap 支持度估计。

## 示例

```bash
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --out-dir runs/cluster
```

```bash
# 基本用法
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --out-dir runs/cluster

# 启用 PCA 白化、局部缩放与 Bootstrap 支持率
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --pca-whitening true \
    --local-scaling true \
    --support-replicates 100 \
    --out-dir runs/cluster

# 自定义距离度量与 cutoff 范围
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --distance euclidean \
    --cutoff-min 0.1 \
    --cutoff-max 0.8 \
    --cutoff-step 0.02 \
    --out-dir runs/cluster

# 带标签 CSV 用于划分质量评估
otuformer cluster \
    --embeddings runs/extract/embeddings.csv \
    --label-csv labels.csv \
    --out-dir runs/cluster
```

## 参数

#### 输入与标识

### `--embeddings`

- **用途:** 嵌入 CSV。

- **类型/默认值/取值:** `Path`; 必填。

### `--label-csv`

- **用途:** 用于划分质量评估的可选标签 CSV（支持 id/label 或 image/label）。ID 和标签按文本读取，因此 `01` 与 `1` 不同。嵌入 ID 必须非空且唯一。空标签不参与评估；相同的标签行会去重，同一 ID 对应冲突标签时会在 `--overwrite` 清理旧报告前报错。
- **兼容别名:** `--labels`

- **类型/默认值/取值:** `Path`; 默认 `none`。

#### 聚类

### `--distance`

- **用途:** 两两距离矩阵的距离度量：cosine 或 euclidean。

- **类型/默认值/取值:** `str`; 默认 `cosine` · 取值： cosine / euclidean。
- **约束/影响:** cosine 比较方向且与尺度无关；euclidean 比较绝对位置。

### `--prefix`

- **用途:** 用于分区表标签的 cluster 前缀。

- **类型/默认值/取值:** `str`; 默认 `OTU`。

### `--pca-whitening`

- **用途:** 在计算距离前启用 PCA 白化（true/false）。

- **类型/默认值/取值:** `str`; 默认 `false` · 取值： true / false。

### `--pca-components`

- **用途:** PCA 主成分数。

- **类型/默认值/取值:** `int`; 默认 `256`。

### `--local-scaling`

- **用途:** 在距离矩阵上启用 Mutual-Proximity 风格的局部缩放（true/false）。

- **类型/默认值/取值:** `str`; 默认 `false` · 取值： true / false。

### `--local-k`

- **用途:** 局部缩放的固定 k（0=自动）。

- **类型/默认值/取值:** `int`; 默认 `0`。

### `--local-k-strategy`

- **用途:** --local-k=0 时的自动 k 策略：adaptive / sqrt / log / fixed。

- **类型/默认值/取值:** `str`; 默认 `adaptive` · 取值： adaptive / sqrt / log / fixed. 取值：`adaptive`, `sqrt`, `log`, `fixed`。

### `--cutoff-min`

- **用途:** 最小 cutoff。

- **类型/默认值/取值:** `float`; 默认 `0.05`。

### `--cutoff-max`

- **用途:** 最大 cutoff（含）。

- **类型/默认值/取值:** `float`; 默认 `1.0`。

### `--cutoff-step`

- **用途:** 未提供 --custom-cutoffs 时线性扫描的 cutoff 步长。

- **类型/默认值/取值:** `float`; 默认 `0.05`。

### `--custom-cutoffs`

- **用途:** 逗号分隔的 cutoff（覆盖 min/max/step 扫描）。

- **类型/默认值/取值:** `str`; 默认 `none`。

#### 支持度估计

### `--support-mode`

- **用途:** 支持度估计模式：subsample（不放回）或 bootstrap（放回）。

- **类型/默认值/取值:** `str`; 默认 `subsample` · 取值： subsample / bootstrap. 取值：`subsample`, `bootstrap`。

### `--support-replicates`

- **用途:** 支持度估计的重复次数（0 表示关闭）。
- **兼容别名:** `--num-replicates`

- **类型/默认值/取值:** `int`; 默认 `0`。

### `--subsample-ratio`

- **用途:** subsample 模式的特征比例（bootstrap 模式下忽略）。

- **类型/默认值/取值:** `float`; 默认 `0.8`。

### `--support-display-cutoff`

- **用途:** 树可视化中支持度标签的显示阈值。

- **类型/默认值/取值:** `float`; 默认 `50.0`。

### `--max-distance-pairs`

- **用途:** 最多存储的距离对数。

- **类型/默认值/取值:** `int`; 默认 `1000000`。

### `--metrics-sample-size`

- **用途:** 指标计算的最大样本数。

- **类型/默认值/取值:** `int`; 默认 `10000`。

#### 运行时与可复现性

### `--cpus`

- **用途:** 用于支持估计的线程池工作线程数；1 表示串行。

- **类型/默认值/取值:** `int`; 默认 `8`。

### `--seed`

- **用途:** 随机种子。
- **兼容别名:** `--random-state`

- **类型/默认值/取值:** `int`; 默认 `42`。

#### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/cluster`。

### `--save-bootstrap-trees`

- **用途:** 将所有自举复制树保存到 UPGMA/bootstrap_trees.nwk（true/false）。

- **类型/默认值/取值:** `str`; 默认 `false` · 取值： true / false。

### `--save-distances`

- **用途:** 将完整两两距离矩阵保存到 distance_statistics/distance_matrix.csv（true/false）。

- **类型/默认值/取值:** `str`; 默认 `false` · 取值： true / false。

### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。

## 输入

`--embeddings` 是 `extract` 产出的 `embeddings.csv`。可选的 `--label-csv`（别名 `--labels`）接受 `id/label` 或 `image/label`，用于划分质量评估。

## 输出

- `UPGMA/UPGMA_Cosine.nwk` — Newick 格式系统发育树
- `UPGMA/partitions/partition_scan.csv` — 阈值扫描结果
- `UPGMA/partitions/tables/partition_<cutoff>_assignments.csv` — 各阈值下的 OTU 分配
- `UPGMA/partitions/UPGMA_tree_partitions.pdf` — 树与分区可视化
- `UPGMA/metrics.csv` — 分区质量指标（提供 `--label-csv` 时）
- `UPGMA/metrics_dashboard.pdf` — 指标面板（提供 `--label-csv` 时）
- `distance_statistics/` — 距离统计与分布图

### `metrics.csv` 字段

`UPGMA/metrics.csv` 每个 cutoff 一行。分区列描述的是基于对齐后带标签队列（及其带种子的 `--metrics-sample-size` 子集）重建的指标树。`monophyly_proportion` 不是分区列：它在固定的输出 UPGMA 树上计算一次，并在所有行中重复。

| 字段 | 定义 |
| --- | --- |
| `monophyly_proportion` | 带标签物种中，其带标签叶恰好构成固定输出树某一演化支的全部带标签后代的物种占比。标签不完整时只评估带标签的叶：未标注的叶既不会并入也不会拆散某个物种，被表示的单一物种仍计为单系。分母为被匹配标签表示的物种数。与 `--metrics-sample-size`、抽样种子和 cutoff 无关。 |

该值是固定输出拓扑与标签的属性，而不是抽样分区树的属性；参见[工作流执行效率设计](../superpowers/specs/2026-11-18-workflow-execution-efficiency-design.md)及其[实施计划](../superpowers/plans/2026-11-19-workflow-execution-efficiency.md)（2026-11-19）。
