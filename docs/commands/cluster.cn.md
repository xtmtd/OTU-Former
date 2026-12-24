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

### 输入与标识

### `--embeddings`

- **用途:** 嵌入 CSV。

- **类型/默认值/取值:** `Path`; 必填。


### `--label-csv`

- **用途:** 用于划分质量评估的可选标签 CSV（支持 id/label 或 image/label）。ID 和标签按文本读取，因此 `01` 与 `1` 不同。嵌入 ID 必须非空且唯一。空标签不参与评估；相同的标签行会去重，同一 ID 对应冲突标签时会在 `--overwrite` 清理旧报告前报错。
- **兼容别名:** `--labels`

- **类型/默认值/取值:** `Path`; 默认 `none`。

### 聚类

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

### 支持度估计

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

### 运行时与可复现性

### `--cpus`

- **用途:** 用于支持估计的线程池工作线程数；1 表示串行。

- **类型/默认值/取值:** `int`; 默认 `8`。


### `--seed`

- **用途:** 随机种子。
- **兼容别名:** `--random-state`

- **类型/默认值/取值:** `int`; 默认 `42`。

### 输出与安全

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
- `UPGMA/partitions/tables/partition_<cutoff>_summary.csv` — 各阈值下的簇成员摘要
- `UPGMA/partitions/UPGMA_tree_partitions.pdf` — 树与分区可视化
- `UPGMA/metrics.csv` — 分区质量指标（提供 `--label-csv` 时）
- `UPGMA/metrics_dashboard.pdf` — 指标面板（提供 `--label-csv` 时）
- `distance_statistics/distance_stats.csv` — 距离分布统计
- `distance_statistics/distance_matrix.csv` — 成对距离矩阵（配合 `--save-distances`）
- `distance_statistics/pairwise_distance_summary_intra-class_raw.csv` — 类内距离摘要（提供 `--label-csv` 时）
- `distance_statistics/` — 分布图

### 文件名中的 `<cutoff>`

cutoff 最多保留六位小数并去掉末尾的零：`0.30` 记为 `0.3`，`0.05` 仍为 `0.05`。会共用文件名的不同 cutoff 会在写出任何分区表之前被拒绝，因此自定义 cutoff 至少间隔 `1e-6`。下游（`annotate`、`diversity`）会从文件名读回该数值，只要 tag 唯一即可作为输入。

### 分配表与摘要表

`partition_<cutoff>_assignments.csv` 每个个体一行：

| 字段 | 含义 |
| --- | --- |
| `id` | 来自嵌入表的个体标识。 |
| `cluster` | OTU 标签，格式为 `<prefix>_<n>`，按簇大小降序编号。 |
| `sample` | 该个体所属样本；仅当 `--embeddings` 带 `sample` 列时存在。 |

行序先按簇（最大的在前，同大小按首个成员），簇内保持嵌入表行序；因此同一输入下 OTU 编号可复现，但不同数据的多次运行之间它不是稳定身份。

`partition_<cutoff>_summary.csv` 含 `cluster`、`size`、`members`，当嵌入表带样本时还有 `sample`（位于二者之间）。带样本列时每个“簇×样本”一行，`size` 只统计该样本内的成员数，`members` 用 `;` 连接。

`partition_scan.csv` 含每个扫描阈值的 `threshold` 与 `clusters`，按阈值升序排列。

### 距离表

`distance_stats.csv` 只有一行：`name`、`n_samples`，以及上三角成对距离的 `min`、`max`、`mean`、`std`、`median`、`p01`、`p05`、`p10`、`p25`、`p50`、`p75`、`p90`、`p95`、`p99`。距离使用 `--distance` 选择的度量（默认余弦）：余弦距离无量纲、范围 `[0, 2]`；欧氏距离使用嵌入空间单位，仅以 0 为下界。`name` 字段给出度量，例如 `raw_cosine` 或 `raw_euclidean`。

`distance_matrix.csv` 是方阵，行、列标签均为嵌入表顺序的个体 ID，左上角表头为空，第一列重复行标签。

类内距离摘要每个标签类一行：`class`、`n_samples`、`n_pairs`、`mean`、`median`、`std`、`min`、`max`、`q25`、`q75`，按类标签排序。样本数少于 2 的类仍会列出，其统计量为空单元格，因为这些值未定义而非等于零。

### `metrics.csv` 字段

`UPGMA/metrics.csv` 每个 cutoff 一行。分区列描述的是基于对齐后带标签队列（及其带种子的 `--metrics-sample-size` 子集）重建的指标树。`monophyly_proportion` 不是分区列：它在固定的输出 UPGMA 树上计算一次，并在所有行中重复。

| 字段 | 定义 |
| --- | --- |
| `cutoff` | 该行对应的距离阈值。 |
| `NMI`、`ARI`、`AMI` | 相对真实标签的归一化互信息、调整兰德指数、调整互信息。 |
| `v_measure`、`homogeneity`、`completeness` | 相对真实标签的 V-measure 及其同质性/完整性分量。 |
| `BCubed_precision`、`BCubed_recall`、`BCubed_fscore` | BCubed 精确率、召回率及其调和平均。 |
| `purity` | 每个预测簇中被多数真实物种占据的比例，按个体平均。 |
| `n_OTUs`、`n_true_species` | 预测簇数与真实物种数。 |
| `OTU_species_ratio` | `n_OTUs / n_true_species`。 |
| `splitting_index`、`lumping_index` | 每个真实物种的平均 OTU 数、每个 OTU 的平均真实物种数。 |
| `silhouette_cluster` | 在 L2 归一化嵌入空间以余弦距离计算的预测分区轮廓系数；仅当个体超过 5000 且簇超过 5 时，才从按簇分层抽样的子集计算。 |
| `WSS` | 嵌入空间中的簇内平方和。 |
| `silhouette_species` | 真实标签的轮廓系数，各行相同；可用物种少于 2 或个体不足时该列不存在。 |
| `monophyly_proportion` | 带标签物种中，其带标签叶恰好构成固定输出树某一演化支的全部带标签后代的物种占比。标签不完整时只评估带标签的叶：未标注的叶既不会并入也不会拆散某个物种，被表示的单一物种仍计为单系。分母为被匹配标签表示的物种数。与 `--metrics-sample-size`、抽样种子和 cutoff 无关。树中没有带标签叶时为空。 |

无法计算的指标写为空单元格而非缺列（`silhouette_species` 例外，见上）。精度为 pandas 写出的完整浮点值；取整只发生在指标面板图中，不发生在 CSV 里。

该值是固定输出拓扑与标签的属性，而不是抽样分区树的属性；参见[工作流执行效率设计](../superpowers/specs/2026-11-18-workflow-execution-efficiency-design.md)及其[实施计划](../superpowers/plans/2026-11-19-workflow-execution-efficiency.md)（2026-11-19）。
