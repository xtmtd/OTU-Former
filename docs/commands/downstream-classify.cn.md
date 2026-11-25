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
# 在冻结 CLS 特征上训练一个仿射头，按验证集平衡准确率选模
otuformer downstream classify train \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --train-data train.csv --val-data val.csv \
    --out-dir runs/downstream/train

# 用嵌入表做闭集预测
otuformer downstream classify predict \
    --head runs/downstream/train/head.pt \
    --embeddings embeddings.csv --feature-id lucaninae-v2 \
    --input-data query.csv --out-dir runs/downstream/predict

# 排序参考标本，再对已保存证据打分（不重跑推理）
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

在输入安全检查之后替换已有输出目录。产物先写入暂存目录，因此读取输入阶段失败的运行不会改动已有输出。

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
| `train` | `head.pt`, `validation.json`, `training.json`, `logs/epoch_metrics.classify.csv`, `logs/training_curves_classify.pdf`, `run_provenance.json` |
| `predict` | `predictions.csv`, `summary.json`, `run_provenance.json` |
| `retrieve` | `ranking.csv`, `summary.json`, `run_provenance.json` |
| `knn` | `predictions.csv`, `evidence.csv`, `summary.json`, `run_provenance.json` |
| `calibrate` | `calibration.json`, `run_provenance.json` |
| `evaluate` | `metrics.json`, `metrics.csv`, `per_class.csv`, `confusion.csv`, `per_species.csv`, `run_provenance.json` |

`run_provenance.json` 复用既有信封：请求参数与实际生效设置分开保存，并在操作定义时填充 `split`、`held_out_test`、`task_head`、`calibration` 与 `thresholds` 字段。

### 训练诊断

`train` 为每个完成的轮次向 `logs/epoch_metrics.classify.csv` 追加一行并立即落盘。列为 `epoch`、`mean_loss`、`accuracy`、`balanced_accuracy`、`mean_class_recall_1_9`、`mean_class_recall_10_19`、`mean_class_recall_20_plus`、`completed_steps` 与 `last_lambda`；这些轮次记录与 `validation.json` 的 `history` 相同，其中的不可用值写作 `null`。分档只按训练计数划分，因此没有验证支撑类的分档留空，绝不计为零。`last_lambda` 是该轮最后一次更新实际使用的重加权系数，普通交叉熵留空。正常完成后，同一份历史会渲染为 `logs/training_curves_classify.pdf`，并标记被选中的轮次而不是最后一轮。CSV 按轮次落盘，但输出目录采用暂存机制，因此以错误退出的运行不会提交部分 CSV；进程被强行杀死时可能只留下暂存目录。CSV 本身从不能证明线性头已经定稿。

### 汇总指标导出

`evaluate` 在 `metrics.json` 旁写出 `metrics.csv`，固定表头为 `metric,value,unavailable_reason`，每个汇总指标一行，按指标名稳定排序。数值与 `metrics.json` 一致；真实的零写作 `0`。无法计算的适用汇总指标（例如截断排序上的完整 `mAP`）`value` 留空并给出评估器的原因；逐类、逐物种与自由文本诊断不会作为行输出。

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

Top-1、Top-5（前五个实际候选中是否命中；`predict` 会保存线性头的有序 Top-5，kNN 保存它的候选类别顺序）、平衡准确率（各类召回均值）、macro-F1、逐类 precision/recall/F1/support，以及行为真值、列为预测的混淆矩阵。真值中缺少预测行、或预测行缺少真值行都会让连接失败，而不是只给子集计分。没有测试支撑的类别召回记为不可用，且不计为漏判。基准若使用训练支撑分档，分档必须在测试评价之前固定。

### 检索

相关性指同一真值物种且为不同的合格参考标本。在每个已保存深度 `k` 上：

- `Hit@k` — 前 `k` 中至少有一个相关参考（每个查询为 1 或 0）；
- `Recall@k` — 前 `k` 中命中的相关参考数除以固定参考库中*全部*合格相关参考数；
- `AP@k` — 截至 `k` 每个相关名次上的精确率之和，除以 `min(k, 合格相关参考总数)`；其均值即 `mAP@k`。

示例：一个查询，参考库排序为 `r1`（相关）、`r2`（相关）、`x1`（不相关）、`r3`（相关），共三个合格参考：

| k | Hit@k | Recall@k | AP@k |
| --- | --- | --- | --- |
| 1 | 1 | 1/3 | 1/1 ÷ min(1,3) = 1 |
| 2 | 1 | 2/3 | (1/1 + 2/2) ÷ min(2,3) = 1 |
| 4 | 1 | 3/3 | (1/1 + 2/2 + 3/4) ÷ min(4,3) = 0.9167 |

只要某物种有多于一个合格参考，`Hit@k` 与 `Recall@k` 就会不同：前者问*有没有*，后者问*有多少*。被截断的产物无法报告完整 `mAP`；没有合格相关参考的查询其排序指标不可用——单独计数，绝不计为零。同一查询重复列出同一个参考库 id，或列出不在固定参考库中的 id，都会被拒绝：两者都会破坏相关性分母。查询加权与物种等权均值都会报告，并附逐物种 `mean_AP@k` 与其查询数。

### kNN

用上面的分类指标评价，并额外报告真正拥有至少五个候选的查询数：更短候选列表上的 Top-5 不是同等证据。

### 拒判

在应用的工作点上报告：样本加权的未知误收、已知误拒、以及正确的已知接受，各自带计数与分母；逐未知物种与物种等权的误收；以及每个启用分数的汇总 AUROC（分数越高代表已知）。AND 只有工作点指标、没有融合分数，因此没有联合 AUROC。AUROC 与汇总误收都取决于群体里恰有哪些未知物种，二者都不是对未来混合分布的保证。

### 校准协议

*仅已知*在最保守且经验已知误拒不超过上限的可用边界中取最高者；它对未知误收不作任何陈述。*已知加未知*在未知误收上限约束下最小化已知误拒。边界是排序后的观测分数值；在已知与未知校准行都提供时取其并集（`both` 为两个坐标各自并集的笛卡尔积），再加上一个排在所有数值边界之后的全局 reject-all 策略。reject-all 是一种策略，不是哨兵数值。最低观测阈值接受所有*已观测*校准行，但它仍是数值边界；绝不会用无条件 accept-all 代替它。如果请求的上限比 `1/n` 更细，运行会给出警告：那是经验分辨率，不是样本量要求。



- 被拒判的行保留候选类别，但没有最终已知标签；它不声称图像属于新物种。
- 余弦阈值可以在兼容的不同候选头下复用，但仍绑定同一个参考库、特征身份与打分算法。softmax 阈值要求同一个线性头。两种情况都会重新报告实际部署头的闭集指标，而不是沿用校准运行的结果。
- `--train-data` 既是拟合训练集，也是闭集训练/验证协议中的参考库，因此 `train` 不需要 `--gallery-data`。
- 每个必需的角色对都会按样本 id 拒绝重叠；提供 `--group-column` 时还会按分组拒绝。角色记录会保存参与样本 id（以及显式分组）供后续核对；线性头也会保存其训练/验证角色。把已知验证选择复用于校准是有意为之并会被记录，而不是默认假定；这会让工作点对新的已知样本偏乐观。
- `evaluate` 会把真值/查询行与预测产物旁记录的先前角色（头的训练/验证、参考库、校准）作比较，在 `held_out_test` 中报告重叠或缺少证据，绝不把未经验证的结果标为独立留出证据。参考库/查询重叠以及未知/已知类别重叠仍然是错误；把已用于校准的未知物种当作未知测试真值同样是错误。
- checkpoint 模式下记录的特征身份覆盖 checkpoint 内容哈希、分支、骨干、层与归一化约定、有效图像尺寸、预处理与宽度；绑定到其它 checkpoint、分支或尺寸的线性头或余弦阈值会被拒绝，而不是照常应用。
- 参考库身份包含实际消费的特征值，因此重新提取或修改过的向量会让已固定的余弦阈值失效。
