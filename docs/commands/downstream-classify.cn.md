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

## 示例

```bash
# 在冻结 CLS 特征上训练一个仿射头，按验证集准确率选模
otuformer downstream classify train \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --train-data train.csv --val-data val.csv \
    --out-dir runs/downstream/train

# 在同一声明的嵌入空间上训练和续训
otuformer downstream classify train \
    --embeddings train.features.csv --embeddings val.features.csv --feature-id f1 \
    --train-data train.csv --val-data val.csv --max-epochs 50 \
    --out-dir runs/downstream/embedding-train
otuformer downstream classify train \
    --embeddings train.features.csv --embeddings val.features.csv --feature-id f1 \
    --train-data train.csv --val-data val.csv --max-epochs 60 \
    --resume runs/downstream/embedding-train/head_latest.pth \
    --out-dir runs/downstream/embedding-train

# 用嵌入表预测，并与独立留出的真值清单比较
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth \
    --embeddings query.features.csv --feature-id f1 \
    --input-data query.csv --out-dir runs/downstream/predict
otuformer downstream classify evaluate \
    --predictions runs/downstream/predict --truth-data test-truth.csv \
    --out-dir runs/downstream/predict-metrics

# 排序参考标本，再对已保存证据打分（不重跑推理）
otuformer downstream classify retrieve \
    --embeddings gallery.features.csv --embeddings query.features.csv --feature-id f1 \
    --gallery-data gallery.csv --query-data query.csv \
    --full-ranking --out-dir runs/downstream/retrieve
otuformer downstream classify evaluate \
    --predictions runs/downstream/retrieve/ranking.csv \
    --query-data query.csv --gallery-data gallery.csv \
    --out-dir runs/downstream/retrieve-metrics
```

```bash
# 用手动 softmax 阈值拒判弱证据
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth --embeddings query.features.csv --feature-id f1 \
    --input-data query.csv --reject-max-softmax-threshold 0.8 \
    --out-dir runs/downstream/predict-rejected

# 校准联合 AND 阈值，再应用校准产物
otuformer downstream classify calibrate \
    --head runs/downstream/embedding-train/head.pth --embeddings val.features.csv --embeddings unknown.features.csv --embeddings gallery.features.csv --feature-id f1 \
    --known-data val.csv --unknown-data unknown.csv --gallery-data gallery.csv \
    --score-method both --max-unknown-far 0.05 \
    --out-dir runs/downstream/calibrate
otuformer downstream classify predict \
    --head runs/downstream/embedding-train/head.pth --embeddings query.features.csv --embeddings gallery.features.csv --feature-id f1 --input-data query.csv \
    --calibration runs/downstream/calibrate/calibration.json \
    --gallery-data gallery.csv --out-dir runs/downstream/predict-calibrated
```

`calibration.unknown_species` 记录已选操作点下每个未知物种的接受数与总数；`calibration.species_equal_unknown_false_acceptance` 对这些物种的 FAR 等权平均，不重新选阈值。所有分数方法都会在目标上限细于经验分辨率时发出警告。

复用前先读 `calibration.json`：`protocol` 指明校准使用哪些样本，`policy` 记录阈值或全部拒判规则，`calibration.counts` 给出分子和分母，`calibration.achieved` 给出已知误拒率（被拒的已知样本 / 已知样本）和未知误接受率（被接受的未知样本 / 未知样本）。联合 AND 要求两项都通过。仅用已知样本校准不能测量未知 FAR。

## 参数

参数按用途分组。每个叶子都接受 `--out-dir` 与 `--overwrite`；`--group-column`、`--seed`、`--device`、`--batch-size`、`--num-workers`、`--feature-branch`、`--eval-transform` 在适用的地方共享。`--group-column NAME` 指定参与选择中的显式标本列；未提供时，标本互斥记为未验证，而不是默认成立。

### 输入与标识

### `--group-column`

- **用途:** 参与的每份选择 CSV 中都必须存在且每行非空的标本/分组列名。用于检查分组重叠；未提供时，分组互斥记录为未验证。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `str`; 默认 `none`。


### `--train-data`

- **用途:** 训练选择 CSV，必须有 `image` 列（特征 CSV 模式可用 `id`）和非空 `label`。至少提供两个类别。类别按照标签首次出现的顺序确定。训练和验证的样本 ID 必须互斥，指定分组时分组也必须互斥。

- **适用:** `train`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--val-data`

- **用途:** 验证选择 CSV，必须有 `image` 列（特征 CSV 模式可用 `id`）和非空 `label`。验证集的类别必须与训练集完全一致。验证集用于选出最佳线性头，并计算早停指标。

- **适用:** `train`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--input-data`

- **用途:** 预测选择 CSV。必须包含 `image` 或显式 `id` 列；`label` 可选。ID 必须与特征表中的 ID 精确匹配。未提供标签时，可在评估时另给真值选择。

- **适用:** `predict`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--gallery-data`

- **用途:** 带标签的参考库选择 CSV；每行必须有 `image` 或显式 `id` 和非空 `label`。gallery-cosine 打分或使用该分数的校准产物需要它。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `calibrate`、`evaluate`、`predict` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--gallery-data`

- **用途:** 参考库选择 CSV，必须有 `image` 或显式 `id`。参考库和查询的样本 ID 必须互斥，指定分组时分组也必须互斥。只做排序时可省略标签。若需评估检索结果，请为两份选择 CSV 提供标签。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `calibrate`、`evaluate`、`predict` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--query-data`

- **用途:** 查询选择 CSV，必须有 `image` 或显式 `id`。只做排序时可省略标签，标签也可属于参考库之外的类别。评估检索结果时请提供标签。

- **适用:** `evaluate`, `knn`, `retrieve`
- **类型/默认值/取值:** `evaluate` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--gallery-data`

- **用途:** kNN 投票用的带标签参考库 CSV；每行必须有 `image` 或显式 `id` 和非空 `label`。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `calibrate`、`evaluate`、`predict` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--query-data`

- **用途:** 查询选择 CSV，必须有 `image` 或显式 `id`，且与参考库互斥。只有评估 kNN 结果时才需要标签。

- **适用:** `evaluate`, `knn`, `retrieve`
- **类型/默认值/取值:** `evaluate` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--known-data`

- **用途:** 已知校准选择 CSV；每行必须有 `image` 或显式 `id` 和非空 `label`，且标签必须属于头部已知类别。

- **适用:** `calibrate`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--unknown-data`

- **用途:** 可选的未知校准选择 CSV；必须包含 `image` 或显式 `id` 列，且每行 `label` 非空。标签不得属于头部已知类别，也不得与已知校准类别重叠。

- **适用:** `calibrate`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--gallery-data`

- **用途:** 当 `--score-method` 包含 `gallery-cosine` 时必须提供带标签参考库 CSV；每行必须有 `image` 或显式 `id` 和非空 `label`。其身份会写入产物。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `calibrate`、`evaluate`、`predict` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--predictions`

- **用途:** 已保存的 `predictions.csv` 或 `ranking.csv`，也可传入包含对应文件的运行目录。评估 kNN 时，传入其 `predictions.csv` 或运行目录。若旧版 kNN 预测缺少候选类别列表，请将 `evidence.csv` 保留在预测文件旁。

- **适用:** `evaluate`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--truth-data`

- **用途:** 真值选择 CSV，必须有 `image` 或显式 `id`，且每行 `label` 非空。分类和拒判评估必填。真值与已保存的预测必须具有完全相同的样本 ID。

- **适用:** `evaluate`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--query-data`

- **用途:** 原始查询选择 CSV，必须有 `image` 或显式 `id` 以及真值标签。评估检索和 kNN 时，须与 `--gallery-data` 一起提供。查询 ID 必须与已保存结果一致。

- **适用:** `evaluate`, `knn`, `retrieve`
- **类型/默认值/取值:** `evaluate` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。


### `--gallery-data`

- **用途:** 原始参考库选择 CSV，须有 `image` 或显式 `id` 以及评分所需的标签。评估检索和 kNN 时，须与 `--query-data` 一起提供。检索分母和 kNN 类别词表由完整参考库确定。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `calibrate`、`evaluate`、`predict` 为 `Path`（默认 `none`）；`knn`、`retrieve` 为 `Path`（必填）。

### 特征来源

### `--checkpoint`

- **用途:** OTU-Former SSL 或微调 checkpoint 路径，用于提取归一化 CLS 特征。需要 `--input-images-dir`，与 `--embeddings` 互斥。checkpoint 模式不要传 `--feature-id`。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--embeddings`

- **用途:** 一个或多个 UTF-8 特征 CSV。每份必须有 `id` 列和按升序连续排列的有限数值列 `dim_0`、`dim_1` 等。需要多个文件覆盖所有选中 ID 时，重复传入 `--embeddings`。各表维数必须一致，ID 在所有表中必须唯一。须提供 `--feature-id`，不能同时传入 `--checkpoint` 或 `--input-images-dir`。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--feature-id`

- **用途:** 本次运行所有表共用的非空特征空间名称。仅用于 `--embeddings` 模式。`predict` 和 `calibrate` 须使用训练线性头时声明的名称。维数相同不足以证明特征兼容。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `str`; 默认 `none`。


### `--input-images-dir`

- **用途:** 图像根目录。使用 `--checkpoint` 时必填，使用 `--embeddings` 时不接受此参数。checkpoint 模式下，每份选择 CSV 都必须有 `image` 列，即使已经包含 `id` 列。图像引用必须能在该目录下解析。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--feature-branch`

- **用途:** 读取的 checkpoint 分支：EMA 教师（默认）或学生。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `str`; 默认 `teacher` · 取值： teacher / student。


### `--eval-transform`

- **用途:** 评估预处理方式。`center-crop` 先缩放再中心裁剪，`whole-specimen-pad` 保持宽高比并填充为正方形。仅适用于 checkpoint 模式。复用以 checkpoint 特征训练的线性头时，使用训练时相同的预处理方式。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `str`; 默认 `center-crop` · 取值： center-crop / whole-specimen-pad。


### `--readout-artifact`

- **用途:** 无分类头 CLS 检索或 kNN 使用的不可变 `otuformer.global-readout` artifact 路径。要求 checkpoint 加图像输入并拒绝 `--embeddings`；artifact 会与实际加载的 encoder/上下文校验，并使用融合向量而非原始 CLS 宽度。

- **适用于:** `knn`, `retrieve`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--tta-scales`

- **用途:** 可重复的额外绝对方形输入边长，用于确定性的多尺度推断。仅适用于在线 `--checkpoint` 编码；基础尺寸总是首先编码，随后按请求顺序编码这些唯一、为正且符合 patch 的尺寸。`retrieve` 与 `knn` 对各视图的 L2 归一化全局描述子做等权 `mean-l2` 平均；`predict` 与 `calibrate` 用同一线性头分别评分各视图，并在稳定对数概率空间做等权概率融合（`mean-probability`），其中 gallery-cosine 的描述子仍使用 `mean-l2`。纯 `--embeddings` 预测、校准或排序不提供实际生效的 TTA 开关，并会在输出变更前拒绝该选项。多视图结果记录适用的 `inference_recipe`；混用配方、把旧单视图校准用于多视图请求，或恢复由其它配方编码的行时，都会在输出变更前拒绝。

- **适用于:** `calibrate`, `knn`, `predict`, `retrieve`
- **类型/默认值/取值:** `int`（可重复）; 默认 `none`（单视图）· 取值： 额外的正数且符合 patch 的方形边长。


### `--feature-layer-preset`

- **用途:** `train` 的全局 CLS 来源预设：`last`、`last4` 或 `distributed4`。默认值为 `none`（省略）；省略时会解析为默认最终 CLS 路径（`last` + `per-layer`，无 patch）。显式传入 `last` 选择同一个默认路径。多源预设会选择全局 CLS readout 模式，要求 checkpoint 加图像输入，并拒绝特征表 CSV 模式。

- **适用于:** `train`
- **类型/默认值/取值:** `str`; 默认 `none` · 取值： last / last4 / distributed4。


### `--feature-aggregation`

- **用途:** 选定 CLS 来源的聚合方式：`per-layer`（只允许 `last`）、`mean`、`concat` 或 `weighted-sum`。多源预设必须显式给出聚合；`weighted-sum` 保存归 classify 拟合所有的 `layer_weight_logits`，并拒绝特征表。

- **适用于:** `train`
- **类型/默认值/取值:** `str`; 默认 `none` · 取值： per-layer / mean / concat / weighted-sum。


### `--feature-patch-pool`

- **用途:** 将按覆盖率加权的最后完整块 patch 均值追加到 CLS 向量，并选择全局 CLS readout 模式。patch pooling 排除前缀/register token，使用每视图精确支撑，要求 checkpoint 加图像输入，且禁用 L2。当前仅支持指定 CLS 预设加最终块 patch pooling；任意层列表和多层 patch 融合不在此接口范围内。

- **适用于:** `train`
- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--head`

- **用途:** `train` 生成的线性头 checkpoint。

- **适用:** `calibrate`, `predict`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--head`

- **用途:** 线性头 checkpoint；softmax 分数来自该头，因此之后更换线性头会使 softmax 阈值失效。

- **适用:** `calibrate`, `predict`
- **类型/默认值/取值:** `Path`; 默认 `必填`。

### 优化

### `--max-epochs`

- **用途:** 线性头训练的累计目标轮数，须为正整数，续训时包含已完成轮数。训练在 CPU 上使用带偏置的 PyTorch `Linear`、交叉熵和 AdamW，不额外归一化特征。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `50`。


### `--drw-start-fraction`

- **用途:** CB-DRW 开始爬坡的位置，占计划优化器更新步数的比例。两个比例均须在 `[0,1]` 内，且总和不能超过 1。新运行中显式设置任一比例时须指定 `--long-tail cb-drw`。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.2`。


### `--drw-ramp-fraction`

- **用途:** CB-DRW 爬坡时长，占计划优化器更新步数的比例。为零时在爬坡起点直接应用完整权重。延长训练会沿用原有的 CB-DRW 调度。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--learning-rate`

- **用途:** 线性头的 AdamW 学习率，须为有限正数。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.001`。


### `--lr-schedule`

- **用途:** 学习率调度：constant（默认）或 warmup-cosine。warmup-cosine 从 0.1x 线性 warmup，再按离散 cosine 核衰减到 0.01x；两个分组使用同一轨迹。CB-DRW 保留自己的 horizon。续跑保持已保存的模式。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `constant` · 取值： constant / warmup-cosine。

- **约束/影响:** 显式切换会失败。扩大 `--max-epochs` 会追加学习率区段，但已记录的 CB-DRW horizon 不变。


### `--warmup-epochs`

- **用途:** `--lr-schedule warmup-cosine` 的 warmup 长度（epoch），允许有限非负小数。省略时 warmup-cosine 解析为 3、constant 解析为 0；显式 0 关闭 warmup。与 `constant` 同时给出显式非零值会被拒绝。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 解析器默认 `0.0`；有效默认 warmup-cosine 为 `3`，constant 为 `0`。
- **约束/影响:** 续跑保持已保存的调度与 warmup，拒绝显式冲突，不会用新运行默认值覆盖已保存的 0。


### `--trainable-blocks`

- **用途:** 在线训练最后 N 个 Transformer block 与头；0（默认）保持冻结的 CPU float64 特征路径。N > 0 需要 `--checkpoint` 与 `--input-images-dir`。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `0`。

- **约束/影响:** N > 0 先冻结编码器全部参数，再只启用最后 N 个 block；整个编码器保持 eval 模式，patch embedding、position/CLS/register 参数、final norm 与 projector 保持冻结。训练在编码器设备上以 float32 使用 final-normalized CLS 原始读出，验证每个 epoch 重新编码。固定特征 CSV 不能训练骨干网络；N 在语义预检阶段、任何清理之前验证。


### `--backbone-learning-rate`

- **用途:** 选中 block 的 AdamW 学习率；默认为 `--learning-rate` 的 0.1 倍。与 `--trainable-blocks 0` 同时给出会被拒绝。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `none`（`N > 0` 时为 `--learning-rate` 的 0.1 倍）。

- **约束/影响:** `--learning-rate` 仍是分类头学习率。当前快照续跑会继承已保存的可训练范围并拒绝更改它。`N > 0` 的新运行发布 `encoder.pth` 以及与这些字节绑定、同一选中 epoch 的 head；`N = 0` 不发布本地编码器副本，若输入本身是发布的编码器，则头部绑定该不变的输入文件。


### `--weight-decay`### `--weight-decay`

- **用途:** 线性头的 AdamW 权重衰减，须为有限非负数。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.0001`。


### `--long-tail`

- **用途:** 损失选项：普通交叉熵（`none`）或显式启用的类别平衡延迟重加权（`cb-drw`）。`cb-drw` 复用既有的有效数量权重、上限与斜坡，并记录选中的 checkpoint 是否真的收到过非均匀权重（类别权重相等时即使 λ 为正也不构成重加权）、整个运行中是否有更新使用过非均匀权重，以及训练计数是否让每个类别得到相同权重。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `none` · 取值： none / cb-drw。

### 数据增强

### `--augmentation`

- **用途:** 仅适用于 checkpoint 图像训练：`conservative` 或 `global-barcode` 每轮以新采样的确定性随机视图重新编码训练图像，因此增加骨干计算量。`none` 只做一次确定性训练编码。验证与推理始终用确定性预处理；嵌入模式只支持 `none`。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `none`。

### 验证与检查点

### `--select-by`

- **用途:** 选最佳头与早停共用的验证指标：`accuracy`（Top-1）或 `balanced-accuracy`（类别平均召回）。两者均记录；同分保留更早的轮次。
- **兼容别名:** `--monitor`

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `accuracy`。


### `--early-stopping-patience`

- **用途:** 连续多少轮未改善后停止，须为正整数。新运行省略此项即禁用早停。因早停而结束后续训时，须显式指定不同的等待轮数。重新计数时保留最佳线性头和训练历史。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `none`。


### `--save-every-epochs`

- **用途:** 每 N 轮保存训练快照，N 须为正整数。最后一轮也会保存，包括提前停止的情况。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `10`。

### 排序

### `--top-k`

- **用途:** 排序深度，须为正整数，实际深度最多为参考库大小。请求值和实际值均会记录。

- **适用:** `retrieve`
- **类型/默认值/取值:** `int`; 默认 `10`。


### `--full-ranking`

- **用途:** 保存完整排序而不是有界深度。与显式 `--top-k` 互斥。

- **适用:** `retrieve`
- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--k`

- **用途:** 近邻数，须为正整数，实际数量最多为参考库大小。类别先按票数、再按最近投票近邻的相似度、最后按稳定类别顺序排序。只返回获得票数的类别。

- **适用:** `knn`
- **类型/默认值/取值:** `int`; 默认 `必填`。

### 拒识

### `--reject-max-softmax-threshold`

- **用途:** 手动 max-softmax 阈值，有限值范围 `[0,1]`。接受判定含等号：分数不低于阈值即接受。不能与 `--calibration` 同时使用。

- **适用:** `predict`
- **类型/默认值/取值:** `float`; 默认 `none`。


### `--reject-gallery-cosine-threshold`

- **用途:** 手动 gallery-cosine 阈值，有限值范围 `[-1,1]`，并需要带标签的 `--gallery-data`。同时给出两个手动阈值即按 AND 判定：启用的每个分数都必须通过。不能与 `--calibration` 同时使用。

- **适用:** `predict`
- **类型/默认值/取值:** `float`; 默认 `none`。


### `--calibration`

- **用途:** `calibrate` 保存的 `calibration.json` 路径。不能与手动阈值同时使用。特征空间必须匹配，使用 softmax 时还须匹配线性头，使用余弦分数时还须匹配参考库。

- **适用:** `predict`
- **类型/默认值/取值:** `Path`; 默认 `none`。

### 校准

### `--score-method`

- **用途:** 要校准的分数。`both` 联合搜索一对阈值，两项分数都通过才接受。`gallery-cosine` 和 `both` 需要 `--gallery-data`。无论使用哪种分数，都须在 `--max-known-frr` 和 `--max-unknown-far` 中恰选一项。

- **适用:** `calibrate`
- **类型/默认值/取值:** `str`; 默认 `必填` · 取值： max-softmax / gallery-cosine / both。


### `--max-known-frr`

- **用途:** 仅已知校准的经验已知误拒上限，有限值范围 `[0,1]`。必须且只能在两个 cap 中选择此项；不得提供 `--unknown-data`。

- **适用:** `calibrate`
- **类型/默认值/取值:** `float`; 默认 `none`。


### `--max-unknown-far`

- **用途:** 已知+未知校准的经验未知误收上限，有限值范围 `[0,1]`。必须且只能在两个 cap 中选择此项，并需提供 `--unknown-data`。

- **适用:** `calibrate`
- **类型/默认值/取值:** `float`; 默认 `none`。

### 运行时与可复现性

### `--batch-size`

- **用途:** 正整数。用于 checkpoint 模式编码和 `train` 线性头更新；特征表模式只用于训练更新。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `int`; 默认 `32`。


### `--num-workers`

- **用途:** 非负整数，checkpoint 图像加载所用的 DataLoader worker 数；特征表 CSV 模式不适用。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `int`; 默认 `4`。


### `--device`

- **用途:** checkpoint 图像编码设备：`auto`、`cpu`、`cuda` 或 `mps`。`auto` 依次尝试 CUDA、MPS 和 CPU；请求的加速设备不可用时回退到 CPU 并记录。线性头始终在 CPU 优化。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `str`; 默认 `auto`。


### `--seed`

- **用途:** 随机种子，随运行记录。`train` 要求使用非负整数。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `int`; 默认 `42`。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `calibrate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 本操作的输出目录。非空目录需要 `--overwrite` 或通过核验的原地 `train --resume`。覆盖不会清空包含本次输入的目录。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `Path`; 默认 `必填`。


### `--overwrite`

- **用途:** 安全和语义预检通过后才替换已有输出目录。一旦开始执行，日志和产物直接写入正式目录。执行期失败会保留部分产物、不写成功 provenance，也不会恢复旧运行；如需保留旧结果请先归档。

- **适用:** `calibrate`, `evaluate`, `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


### `--resume`

- **用途:** 使用训练快照而非推理头。原地续训只允许 `head_latest.pth`，较早快照应分支到新目录。重新提供匹配的特征和划分输入；训练设置从快照继承。除更大的 `--max-epochs`、变更 `--save-every-epochs`，或因 patience 停止后指定不同 patience 外，其余拟合设置不可更改：包括 monitor、学习率、权重衰减、随机种子、批大小、设备、长尾模式、增强档及 CB-DRW 比例。省略 `--max-epochs` 仅在快照目标仍大于已完成轮数时可继续继承；达到目标后必须显式指定更大的目标。

- **适用:** `knn`, `predict`, `retrieve`, `train`
- **类型/默认值/取值:** `train` 为 `Path`（默认 `none`）；`knn`、`predict`、`retrieve` 为 `bool`（默认 `false`）。
- **约束/影响:** 当快照身份、必需输入或不可变的拟合设置不一致时会拒绝恢复；允许提高 epoch 目标、修改保存间隔，或分支到新的输出目录。


### `--include-input-column`

- **用途:** 可重复指定要从 `predict` 输入或 `knn` 查询选择 CSV 中复制的列名。按精确样本 ID 关联，以 `input_` 为前缀写出。有 `label` 列时自动复制为 `input_label`；它不作为评估真值。列必须存在；缺失列或重复/保留的输出列名会被拒绝。

- **适用:** `knn`, `predict`
- **类型/默认值/取值:** `str`; 默认 `none`。


### `--save-probabilities`

- **用途:** 仅 `predict` 支持。`probabilities.csv` 保存拒判前的融合概率，`log_probabilities.csv` 保存其自然对数，均包含被拒样本。`summary.json` 记录 `probability_columns` 与 `log_probability_columns` 的类别到列名映射；列按线性头类别顺序。不会写出原始 logits 文件或 `logit_columns` 映射。输出大小随样本数 × 类别数增长。

- **适用:** `predict`
- **类型/默认值/取值:** `bool`; 默认 `false`。


## 输入

选择 CSV 指定要使用哪些样本。文件须采用 UTF-8 编码，包含表头和至少一行数据。有 `id` 列时，每行的 `id` 必须非空且唯一。否则，使用 `image` 的值作为 ID。参数要求标签时，请为每行提供非空 `label`。`sample` 列只用于记录元数据。

checkpoint 模式始终要求 `image` 列，图像引用按 `--input-images-dir` 解析。特征 CSV 模式不会打开图像。每个选中的 ID 都必须与所提供特征 CSV 中的 `id` 精确匹配。例如，`beetle.jpg` 和 `set-a/beetle.jpg` 是不同的 ID。

## 输出

| Operation | Files |
| --- | --- |
| `train` | `head.pth`, `head_latest.pth`, `head_epoch_NNNN.pth`, `training_run.json`, `validation.json`, `training.json`, `logs/epoch_metrics.classify.csv`, `logs/training_curves_classify.pdf`, `run_provenance.json` |
| `predict` | `predictions.csv`、可选的 `probabilities.csv` 与 `log_probabilities.csv`、`summary.json`, `run_provenance.json` |
| `retrieve` | `ranking.csv`, `summary.json`, `run_provenance.json` |
| `knn` | `predictions.csv`, `evidence.csv`, `summary.json`, `run_provenance.json` |
| `calibrate` | `calibration.json`, `run_provenance.json` |
| `evaluate` | `metrics.json`、`metrics.csv`，以及适用时的 `summary.json`、`per_class.csv`、`confusion.csv`、`confusion_matrix.csv`、`confusion_matrix_normalized.csv`、`confusion.pdf`、`per_species.csv`；`run_provenance.json` |

`calibration.json` 记录已知、未知（提供时）与参考库（余弦模式）的角色证据，以及产生它的分类推断配方。复用时特征身份和推断配方必须一致；使用余弦分数时还须使用同一参考库，使用 softmax 时还须使用同一线性头。没有 `inference_recipe` 的旧校准仅可按单视图解释，不能通配多视图请求。

`run_provenance.json` 复用既有信封：请求参数与实际生效设置分开保存，并在操作定义时填充 `split`、`held_out_test`、`task_head`、`calibration` 与 `thresholds` 字段。

### 训练诊断

`train` 为每个完成的轮次向 `logs/epoch_metrics.classify.csv` 追加一行并立即落盘。列为 `epoch`、`mean_loss`、`accuracy`、`balanced_accuracy`、`mean_class_recall_1_9`、`mean_class_recall_10_19`、`mean_class_recall_20_plus`、`completed_steps`、`last_lambda`，随后为 `total_epochs`、`selected_epoch`、`monitor`、`monitor_value`、`best_value`、`elapsed_seconds`、`head_lr`、`backbone_lr` 与 `readout_lr`；这些轮次记录与 `validation.json` 的 `history` 相同，其中的不可用值写作 `null`。分档只按训练计数划分，因此没有验证支撑类的分档留空，绝不计为零。`last_lambda` 是该轮最后一次更新实际使用的重加权系数，普通交叉熵留空。`completed_steps` 是累计成功更新数；`monitor` 与 `direction=max` 描述最佳轮次选择，`monitor_value` 是当前验证值，`selected_epoch` 与 `best_value` 是截至该轮的最佳选择，分组 LR 是最后实际应用值，缺失分组或零更新轮次留空。不可用值留空，绝不计为零或复用上一轮。日志渲染共享的 started、epoch_complete、selected_best（在选中头发布成功后）与 finished 记录。正常完成后，同一份历史会渲染为 `logs/training_curves_classify.pdf`，含目标、验证指标与分组 LR 面板，并标记已发布的选中轮次及其 monitor 与数值，也会标记已达到的 CB-DRW 爬坡节点。中断后日志及已完成的 CSV 行仍可查看；从最后一份完整快照续训，不从 CSV 续训，快照保存的轮数可能少于日志轮数。CSV 不能证明线性头已定稿。

### 汇总指标导出

`evaluate` 在 `metrics.json` 旁写出 `metrics.csv`，固定表头为 `metric,value,unavailable_reason`，每个汇总指标一行。分类报告先列 `classes`、`samples`、`known_samples`、`out_of_vocabulary_samples`，然后依次列整体/已知类 Top-1 与 Top-5、平衡准确率、precision、recall、F1、MCC、拒判率和逐分数 AUROC；其余指标按名称排序。`metrics.json` 中可用指标保持相同的相对顺序；真实的零写作 `0`。无法计算的适用汇总指标（例如截断排序上的完整 `mAP`）`value` 留空并给出评估器的原因；逐类、逐物种与自由文本诊断不会作为行输出。

## 说明

### 指标与解读

`evaluate` 从不运行推理，也不会重新选择模型、方法或阈值。

### 分类

Top-1、Top-5（前五个实际候选中是否命中；`predict` 会保存线性头的有序 Top-5，kNN 保存它的候选类别顺序）、平衡准确率（各类召回均值）、macro-F1、逐类 precision/recall/F1/support，以及行为真值、列为预测的混淆矩阵。真值中缺少预测行、或预测行缺少真值行都会让连接失败，而不是只给子集计分。没有测试支撑的类别召回记为不可用，且不计为漏判；有测试支撑但从未被预测的类别 F1 记为 0，因此 macro-F1 不会因丢掉该类而虚高。基准若使用训练支撑分档，分档必须在测试评价之前固定。

`top1_accuracy` 与可用的 `top5_accuracy` 以全部关联的真值行计；`known_samples`、`out_of_vocabulary_samples` 以及 `known_top{1,5}_accuracy` 则解释已知类分母。拒判评估的类别清单来自 `summary.json` 的 `classes`，或来自已完成且头身份与 summary（若存在）一致的 `run_provenance.json` 中的 `task_head.class_order`。如果两者都无法提供可信类别清单，已知类指标、拒判率和逐分数 AUROC 会标为不可用，并在 `metrics.csv` 中留空值和原因；整体 Top-1/Top-5 仍可计算。宏 precision/F1、加权 precision/recall/F1 与 MCC 只使用已知真值；未定义的 MCC 记为不可用。`confusion.csv` 保持长表计数；`confusion_matrix.csv` 与 `confusion_matrix_normalized.csv` 使用相同的有序类别轴，归一化表按行除以实际类别样本数，无支撑的行留空。`confusion.pdf` 是同一归一化矩阵的单页图，行为真值、列为预测，使用固定 0–1 的 Blues 色标；保留全部类别（包括超过 50 类），不逐格标数字，无支撑行留白，类别多时页面也会增大。拒判评估的矩阵用拒判前的 **candidate**，不是 `final_label`；摘要报告排除样本数及独立的拒判指标。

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

只要某物种有多于一个合格参考，`Hit@k` 与 `Recall@k` 就会不同：前者问*有没有*，后者问*有多少*。被截断的产物无法报告完整 `mAP`；深度不齐的产物也不能：完整 `mAP` 要求查询选择中的每个查询都存在，且 rank 从 1 起连续覆盖到固定参考库。缺少整条查询的排名行，或单个查询内部 rank 有空缺，都会被拒绝。没有合格相关参考的查询其排序指标不可用——单独计数，绝不计为零。同一查询重复列出同一个参考库 id，或列出不在固定参考库中的 id，都会被拒绝：两者都会破坏相关性分母。查询加权与物种等权均值都会报告，并附逐物种 `mean_AP@k` 与其查询数。

### kNN

用上面的分类指标评价，并额外报告真正拥有至少五个候选的查询数：更短候选列表上的 Top-5 不是同等证据。

### 拒判

在应用的工作点上报告：样本加权的未知误收、已知误拒、以及正确的已知接受，各自带计数与分母；逐未知物种与物种等权的误收；以及每个启用分数的汇总 AUROC（分数越高代表已知）。AND 只有工作点指标、没有融合分数，因此没有联合 AUROC。AUROC 与汇总误收都取决于群体里恰有哪些未知物种，二者都不是对未来混合分布的保证。

### 校准协议

*仅已知*在最保守且经验已知误拒不超过上限的可用边界中取最高者；它对未知误收不作任何陈述。*已知加未知*在未知误收上限约束下最小化已知误拒。边界是排序后的观测分数值；在已知与未知校准行都提供时取其并集（`both` 为两个坐标各自并集的笛卡尔积），再加上一个排在所有数值边界之后的全局 reject-all 策略。reject-all 是一种策略，不是哨兵数值。最低观测阈值接受所有*已观测*校准行，但它仍是数值边界；绝不会用无条件 accept-all 代替它。如果请求的上限比 `1/n` 更细，运行会给出警告：那是经验分辨率，不是样本量要求。

- 新预测的 `top5`／`candidate_labels` 使用 JSON 字符串列表，并写入 `candidate_encoding=json`，可保留含 `|` 的类别名。候选和 Top-5 都按同一份归一化概率分布在对数域排序，因而在导出概率下溢时仍保留稳定的类别顺序平局规则。评估要求第一候选与 `candidate`／`predicted` 一致，并拒绝重复或词表外候选；读取旧 kNN 邻居证据时先还原唯一候选排名。缺少编码字段时明确按旧的竖线分隔格式读取；旧格式无法恢复类别名内部的分隔符，这类预测应重新生成。
- 拒判产物逐行记录完整 JSON `threshold_policy`。离线评估要求方法和操作点一致、布尔值合法、启用分数有限且在范围内，并核对接受决定和提供的 `final_label` 与策略是否一致。预测 preflight 使用同一个严格策略解析入口。评估先严格解析每种不同的原始策略文本，再比较规范化结果；布尔阈值非法。缺少阈值身份的旧拒判 CSV 须重新生成，才能计算拒判率。仅为实际启用的分数报告 AUROC；cosine-only 中的辅助 softmax 列不算启用。
- 检索和 kNN 评估要求全部参与的 query 和 gallery 行都有非空标签；普通无标签检索仍可用。逐物种表保留 query 总数，并按每个深度报告 `mean_AP@k`、`recall@k` 和有效 query 数；汇总增加物种等权 Recall@k。kNN 报告类别数、五候选 query 数、query 总数及 `fraction_queries_with_five_candidates`。
- 原地恢复会核对 `training_run.json` 中最新已发布快照的 epoch 和 SHA-256。早期快照改名、身份不符或旧标记缺少这些证据时，须恢复到新目录。快照发布后、标记更新前发生中断时，也须分支到新目录。旧 CSV 快照分支时可增加来源证据，但仍核对原始特征哈希、角色、类别和已知来源冲突。
- CSV 特征只在相邻 extract 记录的产物哈希匹配实际消费 CSV 时信任其来源。已知 checkpoint、实际分支、预处理或特征操作冲突时拒绝混用，也检查 head／校准复用；不同选择的 CSV 字节不同本身不是冲突。来源缺失、不完整或无法绑定时记录 `source_verification=user_declared_unverified`，此时 `--feature-id` 仅为用户声明。实际选择层也参与来源比较；拟合 PCA 和 attention pooling 在缺少拟合参数身份绑定时保持未验证，算子名本身不能证明等价。所有 CSV 叶子都报告此状态，实际消费的来源文件也受输出清理保护。已验证要求元数据具有有效的类型和值，缺失或 null 证据均为未验证。head、校准与当前输入的已知来源事实统一检查，续训会保留旧事实；当前来源未知不能掩盖已有冲突。
- checkpoint 特征身份记录实际消费的权重来源，请求分支保留在 requested 设置中。本工作流显式请求不存在的 SSL teacher／student 分支时会失败，不改变旧命令的回退语义。旧 head 若记录请求值 `teacher`／`student`，仅在 checkpoint 摘要相同、实际非 SSL 权重布局能证明该别名时兼容；不能证明时须使用原 checkpoint 或重训 head，不跳过分支检查。
- `summary.json` 与已完成 provenance 的类别清单或 head 身份冲突时会报错，不静默选择其中一份决定已知／未知分母。
- 两个角色都有图像记录时额外检查物理文件身份，防止不同显式 ID 指向同图。跨运行 group 只在 `group_column` 命名空间一致时比较；缺少训练、选模验证或已用校准角色的证据时，整体测试独立性标为未验证。ID 和 group 独立判定：缺 ID 不抑制已知 group 重叠，空 group 清单不能验证非空角色。
- 被拒判的行保留候选类别，但没有最终已知标签；它不声称图像属于新物种。
- 余弦阈值可以在兼容的不同候选头下复用，但仍绑定同一个参考库选择与特征表、特征身份及打分算法；把 `--gallery-data` 指向同一张表的另一个子集会使其失效。softmax 阈值要求同一个线性头。两种情况都会重新报告实际部署头的闭集指标，而不是沿用校准运行的结果。
- 只要用到余弦打分（校准产物或手动阈值），`predict` 都会记录它所依据的参考库角色，使 `evaluate` 能报告测试行与该参考库的重叠。
- `--train-data` 既是拟合训练集，也是闭集训练/验证协议中的参考库，因此 `train` 不需要 `--gallery-data`。
- 每个必需的角色对都会按样本 id 拒绝重叠；提供 `--group-column` 时还会按分组拒绝。角色记录会保存参与样本 id（以及显式分组）供后续核对；线性头也会保存其训练/验证角色。把已知验证选择复用于校准是有意为之并会被记录，而不是默认假定；这会让工作点对新的已知样本偏乐观。没有经过核实的分组列时，运行只能证明 id 层面不重叠：声称标本级独立评估需要经过核实的分组列与固定 split，而本命令不会生成 split。
- `evaluate` 会把真值/查询行与预测产物旁记录的先前角色（头的训练/验证、参考库、校准）作比较，在 `held_out_test` 中报告重叠或缺少证据，绝不把未经验证的结果标为独立留出证据。参考库/查询重叠以及未知/已知类别重叠仍然是错误；把已用于校准的未知物种当作未知测试真值同样是错误。只有 `run_provenance.json` 记录的被评估 CSV 的 SHA-256 与磁盘文件一致时，才使用先前角色证据；排序、加列、另存或其他字节改动都会使该证据降级为未验证，数值指标仍按当前 CSV 计算。
- checkpoint 模式下记录的特征身份覆盖 checkpoint 内容哈希、分支、骨干、层与归一化约定、有效图像尺寸、预处理与宽度；绑定到其它 checkpoint、分支或尺寸的线性头或余弦阈值会被拒绝，而不是照常应用。
- 参考库身份包含实际消费的特征值，因此重新提取或修改过的向量会让已固定的余弦阈值失效。绑定还包括参考库选择文件的字节和行序；应用校准产物预测、以及使用运行记录的参考库证据评估时，必须提供逐字节一致的原选择文件（包括格式）。仅重排行序或重新导出等价内容也不接受。
- 近重复样本排查（例如 dHash）和完整的预训练暴露审计是可选研究工作，不是 CLI 的前置条件。

### 批量推理续跑

`predict`、`retrieve` 和 `knn` 支持布尔 `--resume`。重复原命令，提供相同 `--out-dir`、原输入和全部分析参数，再添加 `--resume`；不能同时使用 `--overwrite`。训练仍是 `train --resume SNAPSHOT`；`calibrate` 和 `evaluate` 没有新增续跑参数。

新推理运行自动保留私有 `.batch-resume/`，保存 checkpoint 特征行及逐查询分数、排名和投票证据，会增加磁盘占用。保留它才能恢复；它不是公共特征格式。同一输出目录只支持一个写入进程。旧目录没有可识别恢复状态时会拒绝续跑，需要使用新输出目录。当前私有恢复格式为带单元内容校验的 v2；旧 v1 状态需使用新输出目录，公开 CSV/产物格式不变。

写入前校验有序角色/样本名单、源文件字节、checkpoint/head、特征 CSV 及来源、完整 gallery 标签和分析/拒识/导出选项。可更换设备、编码批大小和 worker 数，不能更换输入、k/深度或拒识规则。重试失败项、复用健康单元，按原顺序重建结果表，避免重复行。损坏特征行会重算；其实际值变化才使依赖结果失效。gallery 变化会使所有依赖它的排名、投票和余弦决定失效。保存的 cosine/both 校准需对修复后的完整 gallery 再验证，不兼容时拒绝恢复并保留原运行；手动阈值则重算受影响结果。

首跑和恢复的最终 head/余弦评分均逐行计算，图片编码仍可分批；这保证相同数值后端的补算形状一致，但极接近平票时可能与历史多行评分不同。kNN 精确平票仍按类别在完整 gallery 中首次出现的顺序裁决。更换设备不保证浮点逐位相同。

含恢复状态的目录必须由最终发布凭据认证当前全部结果文件后才能评价。传目录或显式 CSV 都会拒绝发布中断或被编辑的结果；应续跑原命令修复，不要删除状态绕过检查。没有恢复状态的旧产物保留原评价行为。
