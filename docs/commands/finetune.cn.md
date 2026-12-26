# otuformer finetune

[English](finetune.md) | [中文](finetune.cn.md)

## 目的

用带标签数据对预训练骨干网络做监督度量学习微调。`--loss` 选择目标函数（`arcface`、`supcon`、`subcenter-arcface` 或 `subcenter-arcface-compact`），产出能把已知物种分开、供 OTU 聚类使用的嵌入向量。需要预训练检查点与带标签 CSV；可选的一轮额外流程可为同一批已知物种的未标注图像补充伪标签。

## 示例

```bash
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune
```

```bash
otuformer finetune --train-data labels_union.csv --input-images-dir ./images \
    --out-dir runs/finetune --resume runs/finetune/finetune_latest.pth \
    --max-epochs 50
```

```bash
# 基本用法
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune

# 恢复训练
otuformer finetune \
    --resume runs/finetune/finetune_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --out-dir runs/finetune

# 自定义参数
otuformer finetune \
    --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv \
    --input-images-dir ./images \
    --model-name vit_small_patch16_224 \
    --augmentation conservative \
    --max-epochs 50 \
    --backbone-learning-rate 3e-4 \
    --freeze-ratio 0.5 \
    --loss arcface \
    --out-dir runs/finetune
```

```bash
# finetune#1 记录专家清单与 SSL 身份，供后续复用
otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \
    --out-dir RUN_ROOT/finetune1 --max-epochs 20

# finetune#2：从同一原始 SSL 检查点出发的一轮自动伪标签
otuformer finetune --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \
    --pseudo-label-from RUN_ROOT/finetune1/finetune_latest.pth \
    --out-dir RUN_ROOT/finetune2 --max-epochs 20
```

## 参数

### 输入与标识

### `--train-data`

- **用途:** 含 'image' 与 'label' 列的 CSV。`image` 是文本身份：裸写 `0001` 仍是 `0001`。

- **类型/默认值/取值:** `Path`; 必填。


### `--input-images-dir`

- **用途:** 图像根目录。

- **类型/默认值/取值:** `Path`; 必填。

### 特征来源

### `--checkpoint`

- **用途:** 未设置 --resume 时使用的初始化检查点。SSL 预训练检查点会安装全新的嵌入头；头部匹配的微调检查点保留其已训练的投影头。 预训练检查点路径（通常为 `runs/pretrain/SSL_latest.pth`）；在 `--pseudo-label-from` 模式（仅用于定位已记录的 SSL 文件）与 `--resume` 下均可省略

- **类型/默认值/取值:** `str`; 默认 `none`。


### `--feature-layer-preset`

- **用途:** 全局 CLS 来源预设：`last`、`last4` 或 `distributed4`。默认值为 `none`（省略）；省略时会解析为默认最终 CLS 路径（`last` + `per-layer`，无 patch）。显式传入 `last` 选择同一个默认路径。多源预设选择全局 CLS readout 模式，并要求 checkpoint 加图像输入。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： last / last4 / distributed4。


### `--feature-aggregation`

- **用途:** CLS 聚合方式：`per-layer`（仅 last）、`mean`、`concat` 或 `weighted-sum`。多源预设必须显式给出聚合；`weighted-sum` 增加一个拟合 readout AdamW 组，其学习率跟随 metric-head 学习率（省略时跟随 backbone 学习率），并沿用相同权重衰减、更新节奏、标量调度与 CB-DRW 重加权规则。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： per-layer / mean / concat / weighted-sum。


### `--feature-patch-pool`

- **用途:** 将按覆盖率加权的最后完整块 patch 均值追加到 CLS 向量，并选择全局 CLS readout 模式。增强与评估视图均使用精确支撑，且不应用 L2。metric-head 输入是融合向量，与原始 CLS 和 metric embedding 区分；不对阈值兼容性或实验效果作任何承诺。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 模型

### `--model-name`

- **用途:** 度量学习编码器的 timm 骨干网络名称。

- **类型/默认值/取值:** `str`; 默认 `vit_tiny_patch16_224`。


### `--metric-embed-dim`

- **用途:** 微调嵌入维度（度量嵌入头的输出，而非原始 CLS 维度）。默认：检查点记录的度量维度，否则为预训练投影头维度。 微调嵌入维度（度量嵌入头输出，非原始 CLS）。显式传值会重建该头；对历史 `ProjectionHead` 检查点会报错，其宽度由预训练投影器固定

- **类型/默认值/取值:** `int`; 默认 `none`。

### 度量目标

### `--loss`

- **用途:** 度量损失：arcface 在类原型上加入角度间隔，是类别分离良好时的默认选择；supcon 在正负对上做监督对比学习，适合类别重叠；subcenter-arcface 每类保留多个中心，适合类内方差大；subcenter-arcface-compact 使用紧凑中心集，在类别很多时降低内存。未知名称在准备输出前即失败。--resume 时省略表示继承；显式冲突会失败。

- **类型/默认值/取值:** `str`; 默认 `arcface` · 取值： arcface / supcon / subcenter-arcface / subcenter-arcface-compact。


### `--subcenters`

- **用途:** --loss subcenter-arcface 或 subcenter-arcface-compact 的每类中心数（K）：2 到 8 的整数。arcface 与 supcon 会拒绝该 flag。

- **类型/默认值/取值:** `int`; 默认 `2`。


### `--compact-weight`

- **用途:** --loss subcenter-arcface-compact 的同类别中心距离 hinge 权重（上限固定为 0.5）。其他损失模式会拒绝该项。

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--supcon-temperature`

- **用途:** --loss supcon 的温度；必须 > 0。其他损失模式会拒绝该项。

- **类型/默认值/取值:** `float`; 默认 `0.07`。


### `--long-tail`

- **用途:** 长尾策略：none（默认）或 cb-drw（对 ArcFace 族交叉熵项使用 Class-Balanced Deferred Reweighting）。--loss supcon 时会被拒绝，且伪标签各轮之间必须一致。 长尾策略：`none` 或 `cb-drw`（仅 ArcFace 家族；beta 0.99、cap 3.0、50% 起 10% 斜坡）

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： none / cb-drw。

### 伪标签轮次

### `--pseudo-label-from`

- **用途:** 已完成 finetune#1 的 ArcFace 族检查点，用于生成一轮自动的已知类别伪标签。finetune#2 仍从同一个原始 SSL 检查点初始化；在该模式下 --checkpoint 只用于在该 SSL 文件移动后定位它。省略的实验类参数继承 finetune#1 的解析值而非新运行默认值；显式冲突会报错。

- **类型/默认值/取值:** `str`; 默认 `none`。


### `--pseudo-similarity-floor`

- **用途:** 未校准的胜出前三均值原始 CLS 余弦类别分数下限，取值 [-1, 1]。这不是概率。越高拒绝越多；越低接受越多。[默认: 0.75]

- **类型/默认值/取值:** `float`; 默认 `0.75`。


### `--pseudo-min-gap`

- **用途:** 胜出分数与次高分数之差的下限，取值 [0, 2]。越高越会拒绝模糊候选；越低接受越多。[默认: 0.10]

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--pseudo-neighbors`

- **用途:** 非对称、排除自身类别的 mutual-kNN 检查的邻居数 k。越小通常越局部、越严格；越大通常越宽泛、越宽松（取决于数据）。[默认: 15]

- **类型/默认值/取值:** `int`; 默认 `15`。


### `--pseudo-cap-multiplier`

- **用途:** 每类伪标签安全上限乘数：在 floor/gap/mutual-kNN 规则之后，每类最多接受 min(乘数 * 专家种子数, 绝对上限) 行。必须 >= 1。[默认: 3]

- **类型/默认值/取值:** `int`; 默认 `3`。


### `--pseudo-absolute-cap`

- **用途:** 乘数之后应用的每类伪标签绝对上限。必须 >= 1。[默认: 50]

- **类型/默认值/取值:** `int`; 默认 `50`。


### `--trace-batch-ids`

- **用途:** 选择写入 logs/batch_ids.finetune.jsonl，记录每个训练批次的图像 ID 顺序。文件可能很大；不会读取形态学信息。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 优化

### `--max-epochs`

- **用途:** 微调总 epoch 数。
- **兼容别名:** `--finetune-epochs`

- **类型/默认值/取值:** `int`; 默认 `20`。


### `--backbone-learning-rate`

- **用途:** 微调骨干网络的学习率。
- **兼容别名:** `--finetune-lr`

- **类型/默认值/取值:** `float`; 默认 `0.0001`。


### `--head-learning-rate`

- **用途:** 嵌入头（以及原型损失下分类器）的学习率；默认取 --backbone-learning-rate。
- **兼容别名:** `--metric-head-lr`

- **类型/默认值/取值:** `float`; 默认 `none`。


### `--weight-decay`

- **用途:** 微调的 AdamW 权重衰减；使用旧脚本设置时传 0.05。 微调使用的 AdamW weight decay；默认 `1e-4` 是保守的监督训练选择，传 `0.05` 可复现旧脚本设置

- **类型/默认值/取值:** `float`; 默认 `0.0001`。


### `--lr-schedule`

- **用途:** 学习率调度：constant（默认）或 warmup-cosine。constant 保持每个分组解析出的学习率；warmup-cosine 从 0.1x 线性 warmup，再按计划更新数用离散 cosine 核衰减到 0.01x。所有分组使用同一乘子，因此分组比例保持不变。续跑保持已保存的模式。

- **类型/默认值/取值:** `str`; 默认 `constant` · 取值： constant / warmup-cosine。

- **约束/影响:** 显式切换会失败。计划更新数是 epoch 数乘每 epoch 更新数，backbone/head 与零权重衰减 prototype 的比例固定。更新只按真实优化步骤计数：SupCon 跳过的 batch 不消耗学习率进度，继承的 SSL iteration 也不是学习率进度。扩大 epoch 目标会追加区段，既不改变已有区段也不会重放 warmup。


### `--warmup-epochs`

- **用途:** `--lr-schedule warmup-cosine` 的 warmup 长度（epoch），允许有限非负小数。省略时 warmup-cosine 解析为 3、constant 解析为 0；显式 0 关闭 warmup。与 `constant` 同时给出显式非零值会被拒绝。

- **类型/默认值/取值:** `float`; 解析器默认 `0.0`；有效默认 warmup-cosine 为 `3`，constant 为 `0`。

- **约束/影响:** 离散核按 `warmup_epochs x 每 epoch 更新数` 向下取整，因此 `0` 表示没有 warmup 的 cosine 衰减；续跑保持已保存的 warmup，显式冲突值会被拒绝。


### `--freeze-ratio`

- **用途:** 已弃用：被冻结的骨干网络块比例（0.0=不冻结，1.0=全部），按 `floor(块数 x 比例)` 计算。请优先使用 `--trainable-blocks`；同时给出两者会报错。--resume 时必须与已保存值一致，且只有它能恢复未记录块数的检查点。

- **类型/默认值/取值:** `float`; 默认 `0.7`。


### `--trainable-blocks`

- **用途:** 训练最后 N 个 transformer 块（0=不训练），是已弃用的 `--freeze-ratio` 的精确替代。同时给出两者会报错；N 大于骨干网络块数时会被拒绝。`--resume` 时必须与已保存值一致；只记录了 `--freeze-ratio` 的检查点不能用该选项恢复。默认 `4` 在 12 层骨干上等价于历史上的 `--freeze-ratio 0.7`（旧默认值）；两者仅在 `N == 块数 - floor(块数 x 比例)` 时等价，换骨干或其他比例并不通用。恢复未记录块数的检查点时，两个选项都不给则沿用该检查点的比例路径。

- **类型/默认值/取值:** `int`; 默认 `4`。

### 数据增强

### `--augmentation`

- **用途:** 数据增强配置：none 或 conservative。新运行默认 none。`conservative` 为实验性，尚无证据优于 `none`。省略则在 --resume 时继承已保存的配置。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： none / conservative。


### `--orientation-policy`

- **用途:** 方向策略：invariant 或 sensitive。新运行默认 sensitive。影响 conservative；对 none 不生效。初始化时省略则继承检查点的策略。 方向策略：`sensitive`（新运行默认）或 `invariant`；仅影响 `conservative`。`--checkpoint` 初始化时省略则继承预训练 checkpoint 的策略；`--resume` 时省略则继承已保存策略

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： invariant / sensitive。

### 验证与检查点

### `--save-every-epochs`

- **用途:** 每 N 个 epoch 保存一次检查点。

- **类型/默认值/取值:** `int`; 默认 `10`。


### `--keep-last-checkpoints`

- **恢复保留规则：** 旧分支中高于当前 epoch 的文件保持不变且不占 N 个名额，保护本次新发布的编号 checkpoint；目录实际文件数可能超过 N。

- **用途:** 仅保留最后 N 个检查点。

- **类型/默认值/取值:** `int`; 默认 `10`。

### 评估与报告

### `--log-every-n-steps`

- **用途:** 每 N 次迭代记录一次指标。

- **类型/默认值/取值:** `int`; 默认 `5`。


### `--visualize-data`

- **用途:** 含 'image' 列与可选 'label' 列的 CSV，用于周期性指标与 UMAP。无标签时只生成 UMAP。省略时复用 --train-data。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--extract-size`

- **用途:** 周期性指标与 UMAP 嵌入提取的图像尺寸。'auto' 使用模型的 img_size。常见取值：224、384、448（例如 patch-14 模型用 518）。

- **类型/默认值/取值:** `str`; 默认 `auto`。


### `--metrics-sample-size`

- **用途:** 周期性指标与 UMAP 的最大样本数（<=0 表示不设上限）。

抽样在解码任何图像之前完成：启动时冻结评估行的顺序、解析后的路径与标签，再沿用原有的带种子、排序后的子集规则。因此大于上限的清单不会被完整解码，运行中修改 CSV 也不会改变本次评估的样本集合；下一次调用（包括 `--resume`）会重新读取。所有选中的路径必须已经是存在的文件，且该校验覆盖整份清单，而不只是抽样后的行。

如果清单无法准备（缺失、格式错误、引用歧义或不是文件），运行只打印一条警告，本次调用跳过周期性嵌入评估并继续训练。每个完成的 epoch 仍会打印终端摘要，但 `logs/metrics.finetune.csv` 只在成功的评估保存时写入一行合并的训练与嵌入指标；不再写每轮占位行。`--disable-embedding-metrics` 也会跳过嵌入评估、周期 UMAP 与清单准备，此时指标 CSV 只保留表头。

- **类型/默认值/取值:** `int`; 默认 `10000`。


### `--umap-n-neighbors`

- **用途:** UMAP n_neighbors。

- **类型/默认值/取值:** `int`; 默认 `15`。


### `--umap-min-dist`

- **用途:** UMAP min_dist。

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--umap-metric`

- **用途:** UMAP 投影的距离度量。常见选择：cosine、euclidean。

- **类型/默认值/取值:** `str`; 默认 `cosine` · 取值： cosine / euclidean。


### `--visualize-class-number`

- **用途:** UMAP 图中显示的最大类别数。

- **类型/默认值/取值:** `int`; 默认 `20`。


### `--disable-embedding-metrics`

- **用途:** 微调期间关闭周期性嵌入指标与 UMAP 生成，以减少运行时开销。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 运行时与可复现性

### `--batch-size`

- **用途:** 批量大小。

- **类型/默认值/取值:** `int`; 默认 `32`。


### `--num-workers`

- **用途:** 训练 DataLoader 的工作线程数。周期性评估与 UMAP 提取是串行的，忽略该值；评估图像在主进程中打开。

- **类型/默认值/取值:** `int`; 默认 `4`。


### `--cpus`

- **用途:** PyTorch/MKL 使用的 CPU 线程数。

- **类型/默认值/取值:** `int`; 默认 `8`。


### `--device`

- **用途:** 设备：auto / cpu / cuda / mps。

在 Apple GPU 上，PyTorch 未实现部分抗锯齿重采样反向算子。导入 `otuformer` 包会在 PyTorch 初始化之前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，使这些算子回落到 CPU 运行。该开关在 MPS 后端启动时锁定，何时生效取决于进程：包只能在那一刻之前设置它，宿主进程若先导入 `torch`，包就来得太晚。若这类宿主自己在启动前导出该变量，回退实际可以生效；包看不到这一点，因此把状态报告为未知，而不会声称未受保护。在 MPS 上运行时，只要状态不是 `ARMED` 就会警告一次：`DISABLED` 提示变量被显式关闭，`UNKNOWN` 提示本进程无法确认开关是否生效，而不会断言操作者没有设置。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto / cpu / cuda / mps。


### `--seed`

- **用途:** 随机种子。

- **类型/默认值/取值:** `int`; 默认 `42`。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `finetune`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/finetune`。


### `--resume`

- **用途:** 用于恢复的微调检查点路径（恢复模型/优化器状态；已保存的优化器设置会覆盖学习率与权重衰减选项）。

- **类型/默认值/取值:** `str`; 默认 `none`。
- **约束/影响:** 当快照身份、必需输入或不可变的拟合设置不一致时会拒绝恢复；允许提高 epoch 目标、修改保存间隔，或分支到新的输出目录。


### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

`--input-images-dir` 是图像根目录；`--train-data` 是含 `image` 与 `label` 列的 CSV，路径相对于该根目录。`--visualize-data` 是可选的独立 CSV，用于周期性指标与 UMAP。

## 输出

- `logs/finetune.log` — 运行日志
- `finetune_latest.pth`、`finetune_epoch_*.pth` — 模型检查点，写入 `--out-dir` 根目录（不存在 `checkpoints/` 子目录，也没有 `finetune_best.pth`）
- `logs/metrics.finetune.csv` — 每次评估保存时合并写入的周期嵌入指标与完成 epoch 训练摘要
- `logs/instant_metrics.finetune.csv` — 每次迭代的训练指标
- `logs/loss_diagnostics.finetune.csv` — v0.8.0 每轮损失诊断
- `logs/batch_ids.finetune.jsonl` — 训练批次 ID 轨迹（仅当传入 `--trace-batch-ids`）
- `logs/training_curves_finetune.pdf` — 训练曲线图
- `logs/umap.train.epoch_<N>.pdf` — 周期 UMAP 图（未禁用时）

终端损失报告：每个 epoch 打印平均总损失。仅当 `subcenter-arcface-compact` 模式且 `--compact-weight` 非零时，才额外打印 `loss split: main=… compact=…`。既有即时 CSV 只保留总 `loss` 列，compact 项自身的统计仍在 `logs/loss_diagnostics.finetune.csv` 中。终端 `epoch_complete` 行显示该 epoch 目标、适用的损失分量、语义化优化器分组学习率（单一 `legacy_single` 组为 `lr`，`legacy_split` 为 `backbone_lr`/`head_lr`，其余布局按解析结果使用 `backbone_lr`/`projector_lr`/`prototype_lr`/`readout_lr`）、更新数与耗时；不适用时不打印 monitor/best 的 `n/a` 字段。`logs/metrics.finetune.csv` 保留嵌入列并追加 `total_epochs`、`optimizer_update`、`train_loss`、`loss_main`、`loss_compact`、`elapsed_seconds` 及同名语义化学习率列。每次成功的评估保存只写一行（默认每 `--save-every-epochs`，另加最后 epoch），合并嵌入指标与该 epoch 的可用批次训练摘要；跳过批次不计入且不编造损失值，不再写每轮占位行。已识别的旧表头会迁移并保留历史单元格。恢复训练时，曲线仅展示本次调用新追加的数据与本次完整 epoch 摘要。既有 CSV 行缺少可持久验证的 checkpoint 分支来源，因此即使是正常顺序恢复，也会提示并保守省略旧曲线；原始 CSV 历史保持不变，不用采样即时行伪造缺失历史。

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

## 说明

单独的、仅含图像的 `--visualize-data` CSV 可用于 UMAP；监督指标至少需要两个标签类别。

周期性评估在启动时依据配置的清单准备一次，后续保存 epoch 不会重试。若准备失败，运行只警告一次并在没有周期性评估的情况下继续训练；修复 CSV 或图像路径后，在下一次调用（`--resume` 会重新读取清单）中生效。

**SSL 来源谱系。** 微调输出记录自身的度量 `embedding_head`，并在来源身份已知且有 `ssl_initialization_checkpoint_sha256` 锚定时，单独记录 `ssl_source_method`/`ssl_source_head` 来源字段（例如由 DINO 初始化的 ArcFace 头）。这些字段只表示来源谱系：微调检查点从不声明活动的 `ssl_method`，从不继承 DINO 的原型/瓶颈头，也不保存训练目标状态。缺少该字段对的历史微调检查点仍然有效，续跑会保留其自身检查点中的记录。

如需为已有类别加入新图像，请使用同时包含旧图和新图标注的 CSV，保持相同的
`--out-dir`，从最新微调 checkpoint 使用 `--resume`，并增加
`--max-epochs`：

恢复时 CSV 必须保留完全相同的标签集合。增加新类别时，应使用
`--checkpoint` 新建微调，而不能使用 `--resume`。

**稀疏标签伪标签反馈。** 可选一轮，自动回收已知物种的未标注图像，无需候选清单输入：候选图是 `--input-images-dir` 下受支持图像减去专家 CSV 引用后的集合。请使用与 run 树分离的专用数据根（`DATA_ROOT/dorsal/` 与 `RUN_ROOT/finetune1/`）；`--out-dir` 不得与图像根重叠，所有文件型输入都必须位于 `--out-dir` 之外。

- 伪标签仅支持 ArcFace 家族损失且仅一轮；finetune#2 检查点不能再作为伪标签来源。
- 省略的实验类选项继承 finetune#1 的解析值，显式冲突会报错。finetune#2 始终从同一原始 SSL 检查点初始化；伪标签模式下 `--checkpoint` 仅用于 SSL 文件迁移后的定位（文件 SHA-256 必须一致）。
- 预处理固定为 `center-crop`；输出 `pseudo_labels.csv`（每个候选一行诊断）与 `pseudo_summary.json`。
- `--pseudo-similarity-floor`（默认 0.75）是未经校准的 raw-CLS 前三均值余弦类别分数，不是概率；floor 与 gap 越大越严格，`--pseudo-neighbors`（默认 15）越小通常越局部、越严格。每个类在三关之后最多接受 `min(--pseudo-cap-multiplier * 专家种子数, --pseudo-absolute-cap)` 行（默认 3 与 50）。
- 诊断 CSV 不是人工审批环节；接受集为空时会在创建输出目录前失败。
- `--long-tail cb-drw` 是独立的长尾选项（仅 ArcFace 家族，beta 0.99、cap 3.0、50% 起、10% 斜坡），两轮之间必须一致。
- `--input-images-dir` 必须是真实目录树（不遍历目录符号链接，并在 summary 中报告）；显式 `--visualize-data` 仍可用于任意 UMAP/指标诊断。
- RUN1/RUN2 对比请使用独立 `HELDOUT_ROOT`：`otuformer extract --input-images-dir HELDOUT_ROOT --label-csv HELDOUT.csv`；留在训练根内的留出图像会成为伪标签候选。

**检查点处理**：

- `--checkpoint` 开启新运行。SSL 预训练检查点会安装全新的嵌入头；头类型与宽度都匹配的微调检查点会保留已训练的投影器。历史 `ProjectionHead` 检查点保留其投影器，因此嵌入宽度由它决定。
- `--resume` 会恢复保存的优化器状态，因此 `--backbone-learning-rate`、`--head-learning-rate`、`--weight-decay` 不生效。`--freeze-ratio` 必须与保存值一致。
- 旧脚本检查点（`ref/ibot20260115.py`）可被 `extract`、`export`、`cam` 读取，但不能被 `finetune` 续训。

**度量损失模式（v0.8.0）。** `--loss` 接受四种显式监督目标；未知名称或与解析出的模式不匹配的设置会在创建任何输出之前报错。ArcFace 仍是默认值，也是 v0.8.0 的参考损失。

| 模式 | 目标 |
|------|------|
| `arcface` | 每个已标注物种一个角度间隔分类中心（默认） |
| `supcon` | 单视图监督对比损失，基于批内图像对 |
| `subcenter-arcface` | 每个物种 K 个中心；样本靠近最近的中心 |
| `subcenter-arcface-compact` | 子中心 ArcFace 加同类别中心距离上限惩罚 |

- 分类中心是**仅训练期**状态：`extract`、`cluster` 及默认下游流程都不会读取它们，形态学元数据也从不进入训练。
- **原始 CLS 仍是对比目标。** 损失作用于微调头，而默认 `extract` 向量是骨干网络的原始 CLS 嵌入，因此训练损失更低并不能单独证明距离更好。跨模式比较应固定 `--freeze-ratio`、骨干与微调头学习率、轮数、数据增强、训练清单、批量大小和随机种子。**开集**比较需要在留出的已知物种上标定每种损失，再不重新调参地应用于未见物种。
- 首轮探索性设置：SupCon 温度 `0.07`、K `2`、余弦距离上限 `0.5`、compact 权重 `0.1`。这些是起始值，不是已验证的最优值；首轮不设参数网格，也不包含 benchmark runner。
- `supcon` 会跳过没有有效正样本或没有不同物种负样本的批次并报告跳过数量；若整个 epoch 都不可用则直接失败，而不是在空信号上保存 checkpoint。
- 新的 v0.8.0 checkpoint 会记录损失名称及其有效设置、随机种子、源 checkpoint 的 SHA-256、`train_manifest_sha256`、优化器布局与原型 weight decay 规则。新的 v0.8.0 ArcFace 运行对前向中 L2 归一化的原型使用**零 weight decay**，而 v0.7.x 会施加请求的 decay（默认 `1e-4`）。由于前向会归一化原型，该 decay 只缩放其范数，而损失不观测范数；在默认 `--backbone-learning-rate 1e-4` 与 `--weight-decay 1e-4` 下，每步缩放低于 float32 分辨率，因此结果与 v0.7.x 数值完全一致。只有当学习率 × weight decay 的乘积更大时，原始原型范数才会改变并扰动轨迹，因此跨版本 checkpoint 不保证是仅损失不同的对照比较。旧 checkpoint 使用 `--resume` 会保留其保存的优化器语义；对 SSL 或无分类器的初始化 checkpoint 使用 `--resume` 会被拒绝。
- `logs/loss_diagnostics.finetune.csv` 每个完成的 epoch 记录一行（可用/跳过批次数、有效锚点数、满足间隔的比例、compact hinge 激活比例与惩罚、每类每中心的分配计数、中心方向余弦）。`logs/batch_ids.finetune.jsonl` 仅在 `--trace-batch-ids` 时写出。
- `logs/instant_metrics.finetune.csv` 的 `loss` 仍是**总损失**，并在其后新增 `loss_main` 与 `loss_compact` 两列：仅在 `subcenter-arcface-compact` 模式且 `--compact-weight` 非零时填写，其它模式留空单元格而不是写 0。本变更之前写下的行会在下次追加时就地迁移，两个新单元格留空；`logs/metrics.finetune.csv`（嵌入指标）按上文所述写入合并的训练/评估摘要行。`logs/training_curves_finetune.pdf` 的损失面板同步画这三条线：总损失始终有，main/compact 仅当对应单元格有值时出现。

数据增强与方向策略遵循共享的 [训练数据增强契约](training-augmentation.cn.md)。

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

## 版本注记

- **v0.9.0** — `--pseudo-label-from` 增加一轮自动的已知类别伪标签；`--long-tail` 选择长尾策略。
- **v0.8.0** — `--loss` 选择 `arcface`（默认）、`supcon`、`subcenter-arcface` 或 `subcenter-arcface-compact`，并带有各自的参数与损失诊断。
