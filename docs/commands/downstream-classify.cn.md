# otuformer downstream classify

[English](downstream-classify.md) | [中文](downstream-classify.cn.md)

## 目的

在已知类别中鉴定一张图像、把它与参考标本比对，或在证据不足时拒绝自动回答。六个独立操作都运行在冻结特征上：`train`、`predict`、`retrieve`、`knn`、`calibrate`、`evaluate`。分类结果、参考排序与拒判回答的是不同问题，任何一项都不等于确认新物种或新 OTU。

每次运行只用一种特征来源：OTU-Former SSL 或微调 checkpoint 加图像（读取最终归一化 CLS，backbone 冻结），或者预计算嵌入表加显式声明的 `--feature-id`。两种模式不会在同一条命令里混用。

`downstream` 与 `downstream classify` 只是导航层。请运行具体叶子：

```bash
otuformer downstream classify train --help
```

每个叶子写入自己的 `--out-dir`，拒绝清空包含本次输入的目录，并记录到 `logs/downstream-classify-<operation>.log`。

## 用法

```bash
# One affine head over frozen CLS features, selected by validation balanced accuracy
otuformer downstream classify train \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --train-data train.csv --val-data val.csv \
    --out-dir runs/downstream/train

# Closed-set prediction from an embedding table
otuformer downstream classify predict \
    --head runs/downstream/train/head.pt \
    --embeddings embeddings.csv --feature-id lucaninae-v2 \
    --input-data query.csv --out-dir runs/downstream/predict

# Rank reference specimens, then score saved evidence without re-running inference
otuformer downstream classify retrieve \
    --embeddings gallery.csv --embeddings query.csv --feature-id lucaninae-v2 \
    --gallery-data gallery.csv --query-data query.csv \
    --full-ranking --out-dir runs/downstream/retrieve
otuformer downstream classify evaluate \
    --predictions runs/downstream/retrieve/ranking.csv \
    --query-data query.csv --gallery-data gallery.csv \
    --out-dir runs/downstream/retrieve-metrics
```

## 参数

参数按用途分组。每个叶子都接受 `--out-dir` 与 `--overwrite`；`--group-column`、`--seed`、`--device`、`--batch-size`、`--num-workers`、`--feature-branch`、`--eval-transform` 在适用的地方共享。`--group-column NAME` 指定参与选择中的显式标本列；未提供时，标本互斥记为未验证，而不是默认成立。

### 特征来源（`train`、`predict`、`retrieve`、`knn`、`calibrate` 共享）

### `--checkpoint`

**默认值：** `无`

OTU-Former SSL 或微调 checkpoint；需要 --input-images-dir，与 --embeddings 互斥。

### `--embeddings`

**默认值：** `无`

特征表（id,dim_0,...）。可为多个文件重复提供，需要 --feature-id。表按精确样本 id 绑定每个角色；文件名与相对路径是不同的 id。

### `--feature-id`

**默认值：** `无`

本次运行所有特征表共享的声明式身份。宽度相同并不证明特征等价，因此拟合、查询、参考库与校准必须提供同一个值。

### `--input-images-dir`

**默认值：** `无`

仅用于 checkpoint 模式的图像根目录；CSV 特征模式从不读取图像。

### `--feature-branch`

**Default:** `teacher` · **允许值：** teacher / student

读取的 checkpoint 分支：EMA 教师（默认）或学生。

### `--eval-transform`

**Default:** `center-crop` · **允许值：** center-crop / whole-specimen-pad

checkpoint 模式使用的确定性评估预处理。

### 运行时参数（适用的叶子共享）

### `--batch-size`

**Default:** `32`

checkpoint 模式编码的批大小。

### `--num-workers`

**Default:** `4`

checkpoint 模式的 DataLoader 线程数；CSV 特征模式下不适用。

### `--device`

**Default:** `auto`

计算设备；`auto` 遵循项目设备选择规则。

### `--seed`

**Default:** `42`

随机种子，随运行记录。

### `--group-column`

**默认值：** `无`

参与选择中的显式标本/分组列。未提供时，标本互斥记为未验证。

### `--out-dir`

**默认值：** `必填`

本操作的输出目录。已存在的非空目录需要 --overwrite，而 --overwrite 绝不会清空包含本次输入的目录。

### `--overwrite`

**默认值：** `false`

在输入安全检查之后替换已有输出目录。

### `train`

### `--train-data`

**默认值：** `必填`

训练选择。必须含标签行；训练标签定义闭集类别词表及其稳定顺序。

### `--val-data`

**默认值：** `必填`

已知验证选择。它必须覆盖训练类别，且不得引入训练词表中没有的类别。

### `--max-epochs`

**Default:** `50`

线性头的最大训练轮数。每轮结束后都会评估，因此更短的运行只是评估更少的候选。

### `--learning-rate`

**Default:** `0.001`

线性头的学习率。冻结线性探针不是微调配方，因此与 `otuformer finetune` 不同。

### `--weight-decay`

**Default:** `0.0001`

线性头的权重衰减。

### `--long-tail`

**Default:** `none` · **允许值：** none / cb-drw

损失选项：普通交叉熵（`none`）或显式启用的类别平衡延迟重加权（`cb-drw`）。`cb-drw` 复用既有的有效数量权重、上限与斜坡，并记录选中的轮次是否真的收到过非均匀权重。

### `predict`

### `--head`

**默认值：** `必填`

`train` 生成的线性头 checkpoint。

### `--input-data`

**默认值：** `必填`

预测选择。标签可选；没有标签时，产物仍可对照单独的真值选择评价。

### `--gallery-data`

**默认值：** `无`

带标签的参考库；gallery-cosine 打分或使用该分数的校准产物需要它。

### `--reject-max-softmax-threshold`

**默认值：** `无`

手动 max-softmax 阈值，范围 `[0,1]`。接受判定含等号：分数不低于阈值即接受。

### `--reject-gallery-cosine-threshold`

**默认值：** `无`

手动 gallery-cosine 阈值，范围 `[-1,1]`。同时给出两个手动阈值即按 AND 判定：启用的每个分数都必须通过。

### `--calibration`

**默认值：** `无`

`calibrate` 保存的阈值产物。它不能与手动阈值同时使用，softmax 产物还要求同一个线性头。

### `retrieve`

### `--gallery-data`

**默认值：** `必填`

参考库选择。参考库与查询必须按样本 id 互斥；提供 `--group-column` 时还要按分组互斥。

### `--query-data`

**默认值：** `必填`

查询选择。查询标签可以缺省，也可以包含参考库没有的类别。

### `--top-k`

**Default:** `10`

请求的排序深度，会被截断到参考库大小；请求值与实际值都会被记录。

### `--full-ranking`

**默认值：** `false`

保存完整排序而不是有界深度。与显式 `--top-k` 互斥。

### `knn`

### `--gallery-data`

**默认值：** `必填`

kNN 投票用的带标签参考库。

### `--query-data`

**默认值：** `必填`

查询选择，与参考库互斥。

### `--k`

**默认值：** `必填`

请求的近邻数量，会被截断到参考库大小。类别先按票数、再按最近的有效近邻相似度、最后按稳定类别顺序排序；零票类别绝不会补位。

### `calibrate`

### `--head`

**默认值：** `必填`

线性头 checkpoint；softmax 分数来自该头，因此之后更换线性头会使 softmax 阈值失效。

### `--known-data`

**默认值：** `必填`

已知校准选择。

### `--unknown-data`

**默认值：** `无`

类别互斥的未知校准选择，不得与已知类别集合共享物种。

### `--score-method`

**默认值：** `必填` · **允许值：** max-softmax / gallery-cosine / both

要校准的分数。`both` 在 AND 接受下联合搜索阈值对，绝不会拼接两个独立校准的阈值。

### `--max-known-frr`

**默认值：** `无`

仅已知校准的经验已知误拒上限，`[0,1]` 内的小数。要求不提供 `--unknown-data`。

### `--max-unknown-far`

**默认值：** `无`

已知+未知校准的经验未知误收上限，`[0,1]` 内的小数。需要 `--unknown-data`。

### `--gallery-data`

**默认值：** `无`

余弦分数所需的带标签参考库；其身份会写入产物。

### `evaluate`

### `--predictions`

**默认值：** `必填`

已保存的预测或证据产物（`predictions.csv`、`ranking.csv` 或运行目录）。该参数绝不指代特征表。

### `--truth-data`

**默认值：** `无`

分类与拒判指标使用的真值选择，必须与已保存行按精确样本 id 匹配。

### `--query-data`

**默认值：** `无`

检索与 kNN 指标使用的查询选择，提供真值物种。

### `--gallery-data`

**默认值：** `无`

固定的参考库选择。相关性分母来自完整参考库与真值，而不是返回的行。

## 输入

选择文件是 CSV。每行用一个显式 `id` 列（存在时）或精确的 `image` 单元格命名样本。带标签的角色（`train`、`val`、`known`、`unknown`、`truth`）需要非空 `label`。`sample` 列只是元数据：它既不是 id，也不是标签，更不是隐式分组。

checkpoint 模式按既有路径策略把 `image` 解析到 `--input-images-dir` 下；CSV 模式从不打开图像。关联是精确的：文件名与相对路径是不同的 id，含两个不同目录下同名图像的表必须让关联失败，而不是猜测。

## 输出

| Operation | Files |
| --- | --- |
| `train` | `head.pt`, `validation.json`, `training.json`, `run_provenance.json` |
| `predict` | `predictions.csv`, `summary.json`, `run_provenance.json` |
| `retrieve` | `ranking.csv`, `summary.json`, `run_provenance.json` |
| `knn` | `predictions.csv`, `evidence.csv`, `summary.json`, `run_provenance.json` |
| `calibrate` | `calibration.json`, `run_provenance.json` |
| `evaluate` | `metrics.json`, `per_class.csv`, `confusion.csv`, `per_species.csv`, `run_provenance.json` |

`run_provenance.json` 复用既有信封：请求参数与实际生效设置分开保存，并在操作定义时填充 `split`、`held_out_test`、`task_head`、`calibration` 与 `thresholds` 字段。

## 示例

```bash
# Reject weak evidence with a manual softmax threshold
otuformer downstream classify predict \
    --head head.pt --embeddings features.csv --feature-id f1 \
    --input-data query.csv --reject-max-softmax-threshold 0.8 \
    --out-dir runs/downstream/predict-rejected

# Calibrate a joint AND pair, then apply it
otuformer downstream classify calibrate \
    --head head.pt --embeddings val.csv --embeddings gallery.csv --feature-id f1 \
    --known-data val.csv --unknown-data unknown.csv --gallery-data gallery.csv \
    --score-method both --max-unknown-far 0.05 \
    --out-dir runs/downstream/calibrate
otuformer downstream classify predict \
    --head head.pt --embeddings query.csv --feature-id f1 --input-data query.csv \
    --calibration runs/downstream/calibrate/calibration.json \
    --gallery-data gallery.csv --out-dir runs/downstream/predict
```

## 说明

### 指标与解读
`evaluate` 从不运行推理，也不会重新选择模型、方法或阈值。

### 分类

 Top-1, Top-5 (an exact hit among the first up to five
candidates; reported only when the artifact carries a candidate list), balanced
accuracy (mean per-class recall), macro-F1, per-class precision/recall/F1/support
and a confusion matrix with true rows and predicted columns. A class with no test
support has unavailable recall and is not counted as a miss. When a benchmark
uses training-support bands, the bands are fixed before test evaluation.

### 检索

 Relevance means the same ground-truth species and an eligible
distinct gallery specimen. At each saved depth `k`:

- `Hit@k` — 前 `k` 中至少有一个相关参考（每个查询为 1 或 0）；
- `Recall@k` — 前 `k` 中命中的相关参考数除以固定参考库中*全部*合格相关参考数；
- `AP@k` — 截至 `k` 每个相关名次上的精确率之和，除以 `min(k, 合格相关参考总数)`；其均值即 `mAP@k`。

示例：一个查询，参考库排序为 `r1`（相关）、`r2`（相关）、`x1`（不相关）、`r3`（相关），共三个合格参考：

| k | Hit@k | Recall@k | AP@k |
| --- | --- | --- | --- |
| 1 | 1 | 1/3 | 1/1 ÷ min(1,3) = 1 |
| 2 | 1 | 2/3 | (1/1 + 2/2) ÷ min(2,3) = 1 |
| 4 | 1 | 3/3 | (1/1 + 2/2 + 3/4) ÷ min(4,3) = 0.9167 |

只要某物种有多于一个合格参考，`Hit@k` 与 `Recall@k` 就会不同：前者问*有没有*，后者问*有多少*。被截断的产物无法报告完整 `mAP`；没有合格相关参考的查询其排序指标不可用——单独计数，绝不计为零。查询加权与物种等权均值都会报告，并附逐物种 `mean_AP@k` 与其查询数。

### kNN

 Scored with the classification metrics above, plus the number of queries
that actually had at least five candidates: a Top-5 over a shorter candidate list
is not the same evidence.

### 拒判

 At the applied operating point: sample-weighted unknown false
acceptance, known false rejection and correct known acceptance, each with its
counts and denominators; per-unknown-species and species-equal false acceptance;
and pooled AUROC per active score, with higher scores indicating known. AND has
operating-point metrics but no fused score, so it has no joint AUROC. AUROC and
pooled false acceptance both depend on which unknown species happen to be in the
population, so neither is a guarantee for a future mixture.

### 校准协议

 *Known only* picks the highest eligible boundary whose
empirical known false rejection stays at or below the cap; it says nothing about
unknown false acceptance. *Known plus unknown* minimises known false rejection
subject to the unknown false-acceptance cap. Boundaries are the sorted distinct
observed scores (a Cartesian product for `both`), plus one global reject-all
policy ranked above every numeric boundary. Reject-all is a policy, not a
sentinel number. The lowest observed threshold accepts every *observed*
calibration row but stays a numeric boundary; unconditional accept-all is never
substituted for it. If the requested cap is finer than `1/n`, the run warns: that
is the empirical resolution, not a sample-size requirement.



- 被拒判的行保留候选类别，但没有最终已知标签；它不声称图像属于新物种。
- 余弦阈值可以在兼容的不同候选头下复用，但仍绑定同一个参考库、特征身份与打分算法。softmax 阈值要求同一个线性头。两种情况都会重新报告实际部署头的闭集指标，而不是沿用校准运行的结果。
- `--train-data` 既是拟合训练集，也是闭集训练/验证协议中的参考库，因此 `train` 不需要 `--gallery-data`。
- 每个必需的角色对都会按样本 id 拒绝重叠；提供 `--group-column` 时还会按分组拒绝。把已知验证选择复用于校准是有意为之并会被记录；这会让工作点对新的已知样本偏乐观。

## 版本注记

- 首次发布：`otuformer downstream classify` 下的六个叶子，schema 版本 1，使用完整空格分隔的叶子键，并采用增量手册映射，保持所有既有命令路径不变。