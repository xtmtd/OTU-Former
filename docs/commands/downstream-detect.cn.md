# otuformer downstream detect

[English](downstream-detect.md) | [中文](downstream-detect.cn.md)

## 目的

基于 OTU-Former SSL 空间特征的轴对齐目标检测，使用类别驱动的整虫或指定部位词表。工作流训练 EMA 选择的检测头，发布可恢复框与可选叠加图，并在不加载编码器的情况下离线评估已保存预测。它不预测 mask、旋转框、切片、自动划分或特定生物学任务开关。

## 示例

```bash
otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --feature-layer-preset distributed4 \
  --feature-fusion multi-scale --detection-level-policy selected --out-dir detect-fit

otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --learn-query-content false --out-dir detect-fit-candidate

otuformer downstream detect predict --head detect-fit/head.pth --checkpoint ssl.pth \
  --input-images-dir images --input-data test.csv --out-dir detect-predictions

otuformer downstream detect evaluate --predictions detect-predictions \
  --truth-data test.csv --coco-instances instances.json \
  --assume-annotations-complete --out-dir detect-evaluation

# 续训成对快照和可恢复的部分预测：
otuformer downstream detect train --resume detect-fit/head_latest.pth --max-epochs 20 \
  --out-dir detect-fit # 仍需匹配的输入与设置
otuformer downstream detect predict --resume --head detect-fit/head.pth \
  --checkpoint ssl.pth --input-images-dir images --out-dir detect-predictions
```

## 参数

参数先按共享角色归类，再按 `train`、`predict` 与 `evaluate` 特有的选项归类。

### 输入与标识

### `--coco-instances`

- **用途:** COCO 实例 JSON，为训练/验证选择行或评估真值行提供声明的 bbox 标注与类别名称。
- **格式/最少字段:** 含 `images`、`annotations` 与命名 `categories` 的 COCO 实例 JSON；bbox 输入解释遵循 `--input-bbox-format`。
- **适用命令:** `train`, `evaluate`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 每张所选图像必须匹配唯一 COCO 图像记录且尺寸一致；重复规范化 COCO 图像键会被拒绝。类别 ID 从 JSON 中的唯一类别名称解析。


### `--categories`

- **用途:** 可重复的精确类别名称，用于选择或限制拟合类别词表；各叶子使用自身角色规则。
- **适用命令:** `train`, `predict`, `evaluate`
- **类型/默认值/取值:** `str` 可重复；默认 `none`。
- **约束/影响:** `train` 定义拟合类别顺序，省略时按 COCO ID 顺序使用全部命名类别；`predict` 在全局上限与包含式分数下限之后过滤最终框且不补位，省略时保留全部类别；`evaluate` 提供时必须按顺序匹配保存产品的类别词表，省略时使用全部已保存类别。


### `--assume-annotations-complete`

- **用途:** 声明没有显式 `annotation_status` 的监督行对所选类别标注完整。
- **适用命令:** `train`, `evaluate`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** CSV 中 `annotation_status=complete` 会自动通过；显式 `partial`/`unknown` 行仍会失败，不会被本开关覆盖。仅凭存在标注不能证明完整性。


### `--input-bbox-format`

- **用途:** 声明如何将 COCO `bbox` 值解释为源图像几何。
- **适用命令:** `train`, `evaluate`
- **类型/默认值/取值:** `str`；默认 `xywh`；取值：`xywh | xyxy | auto`。
- **约束/影响:** `xywh` 为 `x,y,width,height`；`xyxy` 为 `x0,y0,x1,y1`；`auto` 要求所有所选框存在唯一有效解释，歧义输入会拒绝而不猜测。


### `--train-data`

- **用途:** 训练选择 CSV，提供训练图像行，并通过 COCO 来源提供声明的 bbox 真值。
- **格式/最少字段:** 含 `image` 的 CSV（相对选择文件或图像根目录的路径）；可选 `id`、`annotation_status`、`confirmed_empty`、`coco_image_id`、分组及元数据列。
- **适用命令:** `train`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** CSV 必须含 `image` 列；`id`、`annotation_status`、`confirmed_empty`、`coco_image_id` 及元数据列可选。缺少 `annotation_status` 的行需要 `--assume-annotations-complete`；所选类别无标注的图像需要 `confirmed_empty=true`；声明式 COCO 真值不会用 segmentation 替代。


### `--val-data`

- **用途:** 验证选择 CSV，用于固定 EMA 解码与最佳轮次选择。
- **格式/最少字段:** 与 `--train-data` 必需列和可选列相同的 CSV。
- **适用命令:** `train`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 必须使用与训练相同的类别词表，并在图像身份、图像内容以及提供的分组上与训练互斥；每张验证图像均须满足与训练相同的完整性规则。


### `--group-column`

- **用途:** 可选标本/分组元数据列，用于要求训练/验证分组互斥。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `none`。
- **约束/影响:** 提供时，每张所选行该列必须非空且训练/验证分组互斥；不提供时仍必须满足图像/内容互斥。


### `--head`

- **用途:** 已拟合的检测 `head.pth`，作为推理模型与身份边界。
- **适用命令:** `predict`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 必须为选中的 EMA 检测头；推理或输出变更前会强制校验其配方、类别映射、特征契约、层级计划与融合绑定。


### `--input-data`

- **用途:** 可选预测选择 CSV，指定要预测的图像行。
- **格式/最少字段:** 含 `image` 的 CSV（相对 `--input-images-dir` 的路径）；可选 `id` 及元数据列。
- **适用命令:** `predict`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 省略时按排序后的相对路径扫描 `--input-images-dir` 下的图像；提供时要求唯一图像键且路径位于图像根目录内。


### `--predictions`

- **用途:** 已保存检测预测产品目录，与显式真值进行离线评估。
- **适用命令:** `evaluate`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 产品读取器严格校验 manifest、校验和、数值单元、CSV/COCO 一致性及请求边界；不会打开编码器、检查点或空间来源。`--out-dir` 必须与该产品分离。


### `--truth-data`

- **用途:** 真值选择 CSV，选择离线评估所用的精确有序图像。
- **格式/最少字段:** 含 `image` 的 CSV（相对路径）；可选 `id`、`annotation_status`、`confirmed_empty` 与元数据列。
- **适用命令:** `evaluate`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 真值图像键必须与保存产品请求完全一致，包括零检测图像；缺失或多余覆盖会失败，不会缩小分母。

### 特征来源

### `--checkpoint`

- **用途:** OTU-Former SSL 检查点，作为在线空间特征来源。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 在线运行必须恰好提供 `--checkpoint` 或 `--spatial-input` 之一，且 `--checkpoint` 需要 `--input-images-dir`；预测还要求编码特征契约与已拟合头匹配。


### `--spatial-input`

- **用途:** 已完成的空间特征产品，用于替代在线检查点编码。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 与 `--checkpoint` 互斥；缓存视图必须匹配请求特征与拟合契约。固定空间输入拒绝图像增强、编码器调参与多尺度 TTA；预测仅支持单视图。


### `--input-images-dir`

- **用途:** 原始图像根目录，用于图像加载、在线编码与 RGB 叠加图。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 配合 `--checkpoint` 以及在线图像准备时必需；预测加载图像清单时也必需；从空间缓存导出 RGB 叠加图时同样需要。


### `--feature-branch`

- **用途:** 选择读取的空间特征 SSL 检查点分支。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `teacher`；取值：`teacher | student`。
- **约束/影响:** `teacher` 读取 EMA 教师分支；`student` 读取学生分支。预测省略时继承拟合头的分支；显式值必须与拟合头契约匹配。


### `--feature-layers`

- **用途:** 按顺序读取的完整 transformer block 路径，作为空间特征来源。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：一个或多个完整 `blocks.N` 路径，例如 `blocks.2,blocks.11`。
- **约束/影响:** 与 `--feature-layer-preset` 互斥。省略时训练使用最后一个 block，预测继承拟合头的层；显式路径不记录 preset，且与拟合头显式冲突时失败。


### `--feature-layer-preset`

- **用途:** 命名有序空间特征层选择器，按实际 backbone 深度解析。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`last | last4 | distributed4`。
- **约束/影响:** 与 `--feature-layers` 互斥。训练省略时默认 `last`；预测继承拟合选择器身份；即使解析路径相同，显式冲突 preset 也会失败。


### `--feature-norm`

- **用途:** 应用于 block 描述符的特征归一化。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `backbone`；取值：`backbone | none`。
- **约束/影响:** `backbone` 对 block 描述符应用检查点最终归一化；`none` 关闭。预测省略时继承拟合头设置；显式值必须与拟合头契约匹配。


### `--feature-aggregation`

- **用途:** 在与所选融合模式兼容时使用的固定空间融合聚合方式。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`per-layer | mean | concat | weighted-sum`。
- **约束/影响:** `weighted-sum` 需要多源 single-stage 融合；单源 single-stage 与 same-grid/multi-scale 使用 `per-layer`；兼容性由所选融合模式决定。预测省略时继承拟合配方；显式冲突会失败。


### `--feature-fusion`

- **用途:** 生成检测器所用融合空间层级的空间融合路线。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；训练默认 `single-stage`，预测默认 `none`；取值：`single-stage | same-grid | multi-scale`。
- **约束/影响:** `single-stage` 一次性聚合各层；`same-grid` 在原始 patch 网格上渐进融合；`multi-scale` 在有界尺度上渐进融合。预测省略时继承拟合配方；显式冲突会失败。


### `--extract-size`

- **用途:** 在线检查点编码的网络输入边长。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `auto`；取值：`auto` 或正且与 patch 兼容的整数。
- **约束/影响:** `auto` 使用检查点训练尺寸；固定空间缓存必须匹配其保存尺寸。它与源空间 tile 大小不同，检测不提供切片选项。该选项仅用于 `train`：`predict` 始终使用拟合头的基础尺寸且不提供覆盖；预测的额外尺度请使用 `--tta-scales`。

### 模型

### `--detection-level-policy`

- **用途:** 选择检测器读取哪些融合空间层级。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `selected`；取值：`all | selected | budget`。
- **约束/影响:** `all` 读取全部融合层级；`selected` 使用有序 `--detection-levels` 索引；`budget` 在 `--detection-token-budget` 位置预算内自适应池化层级。预测继承拟合计划。


### `--detection-levels`

- **用途:** `selected` 检测层级策略所选择的有序阶段索引。
- **适用命令:** `train`
- **类型/默认值/取值:** `int` 可重复；默认 `none`。
- **约束/影响:** 索引为从 0 开始的融合阶段位置；显式值仅在 `--detection-level-policy selected` 下有效，与其他策略一起使用会拒绝。


### `--detection-token-budget`

- **用途:** `budget` 策略下所选层级的总空间位置预算。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `4096`。
- **约束/影响:** 必须为正；显式值仅在 `--detection-level-policy budget` 下有效，与其他策略一起使用会拒绝。该预算限制解码器 token，不限制仅 proposal 的候选清单。


### `--one-to-one-queries`

- **用途:** 拟合检测头与预测解码器的一对一 query 容量。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `300`。
- **约束/影响:** 必须为正。推理只解码一对一 query。可行性要求足够的合格候选支撑一对一目标数；不可行拟合在输出清理前失败。写入配方/检测头身份；在 `predict`/`evaluate` 上拒绝。旧的 `--num-queries` 拼写已移除。


### `--one-to-many-queries`

- **用途:** 可选混合分支的训练期一对多 query 容量。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `0`（关闭分支）。
- **约束/影响:** 必须为非负整数。`0` 关闭一对多 query 槽位、匹配、重复展开与损失（固定历史列记为 0 贡献）；正值启用 Plain-DETR 混合分支的六次目标重复，并要求足够的合格候选与目标，否则在输出清理前失败。写入配方/检测头身份并在预测/评估时拒绝。


### `--num-denoising`

- **用途:** 训练期对比去噪（CDN）query 预算。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `100`。
- **约束/影响:** 必须为非负整数。`0` 关闭 CDN 构建、输出与损失（固定历史列记为 0）；正值使用 LightlyTrain 的批次分组 `2*T_max*max(1,floor(num_denoising/T_max))` 槽位数，标签噪声 0.5、框噪声 1.0。写入配方/检测头身份。


### `--rpe-hidden-dim`

- **用途:** 每个解码器层 x/y 线性 RPE MLP 的隐藏宽度。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `224`。
- **约束/影响:** 必须为正整数；改变检测头参数形状与配方/快照身份。RPE 使用精确的逐层 x/y 轴分解并提供通用回退；拟合值由预测继承，预测/评估时拒绝覆盖。


### `--learn-query-content`

- **用途:** 选择拟合检测器架构中 query 内容的初始化来源。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `true`；取值：`true | false`。
- **约束/影响:** `true` 使用学习到的 query bank；`false` 使用分离的已选 proposal-memory 激活，并省略未使用的内容 bank。该选项是拟合结构身份：预测与续训不能切换；只适用于训练。

### 优化

### `--learning-rate`

- **用途:** 检测头与活动融合参数的 AdamW 学习率。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；默认 `0.0001`。
- **约束/影响:** 必须有限且为正。调参 backbone block 使用 `--backbone-learning-rate`；解析后的调度使用共享 update ledger 并随快照保存用于续训。


### `--weight-decay`

- **用途:** 检测头、活动融合与调参 backbone block 的 AdamW 权重衰减。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；默认 `0.0001`。
- **约束/影响:** 必须有限且非负；应用于所有优化器分组，不会隐式添加 bias 或归一化无衰减分组。


### `--max-epochs`

- **用途:** 训练总轮数，续训时包含已完成的轮次。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `50`。
- **约束/影响:** 必须为正。续训时表示总训练周期，而不是追加轮数；修改该值与拟合绑定不匹配，会在输出变更前拒绝。


### `--lr-schedule`

- **用途:** 所有优化器分组共享的学习率调度。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `constant`；取值：`constant | warmup-cosine`。
- **约束/影响:** `constant` 保持初始学习率；`warmup-cosine` 从 0.1x 线性预热后在共享更新周期上余弦衰减。`cosine` 可作为 `warmup-cosine` 别名。续训保持已保存的调度模式。


### `--warmup-epochs`

- **用途:** warmup-cosine 调度的线性预热长度，以小数轮数表示。省略时 warmup-cosine 解析为 3、constant 解析为 0；显式 0 关闭 warmup。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；解析器默认 `0.0`；有效默认 warmup-cosine（或 `cosine`）为 `3`，constant 为 `0`。
- **约束/影响:** 必须有限且非负；仅与 `--lr-schedule warmup-cosine`（或其别名 `cosine`）一起有效。显式正值配合 `constant` 会拒绝；更新周期会限制预热更新数。续跑保持已保存的调度与 warmup，并拒绝显式冲突。


### `--trainable-blocks`

- **用途:** 随检测器在线调参的末尾完整源 transformer block 数量。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `0`。
- **约束/影响:** `0` 冻结编码器；正值需要在线检查点，并调参截止到融合前缀实际消费的最后一个 block 的末尾 N 个 block。固定空间输入拒绝正值。


### `--backbone-learning-rate`

- **用途:** `--trainable-blocks` 为正时用于调参 backbone 后缀的 AdamW 学习率。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；默认 `none`。
- **约束/影响:** 提供时必须有限且为正；省略时默认为 `--learning-rate` 的十分之一。显式使用要求 `--trainable-blocks` 为正；解析值保存在运行绑定中。


### `--long-tail`

- **用途:** 训练使用的长尾损失加权模式。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`none | cb-drw`。
- **约束/影响:** `none` 使用未加权 VFL；`cb-drw` 仅对匹配正样本 VFL 项应用类别平衡延迟重加权。负样本、框与 GIoU 项保持不变。


### `--drw-start-fraction`

- **用途:** CB-DRW 斜坡开始前占计划优化器更新数的比例。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；默认 `0.2`。
- **约束/影响:** 必须位于 [0,1]；显式值要求 `--long-tail cb-drw`；start 与 ramp 比例之和不得超过 1。


### `--drw-ramp-fraction`

- **用途:** CB-DRW 权重渐入所占计划优化器更新数的比例。
- **适用命令:** `train`
- **类型/默认值/取值:** `float`；默认 `0.1`。
- **约束/影响:** 必须位于 [0,1]；显式值要求 `--long-tail cb-drw`；`0` 表示开始时即应用完整权重。start 与 ramp 比例之和不得超过 1。

### 数据增强

### `--augmentation`

- **用途:** 应用于在线检测视图的训练图像增强。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`none | conservative`。
- **约束/影响:** `none` 不改变视图；`conservative` 使用稳定逐行种子执行检测顺序翻转与光度扰动。它需要在线检查点；固定空间输入会拒绝。

### 验证与检查点

### `--select-by`

- **用途:** 用于选择最佳 EMA 检查点轮次的验证指标。
- **适用命令:** `train`
- **类型/默认值/取值:** `str`；默认 `ap`；取值：`ap | ap50`。
- **约束/影响:** `ap` 选择官方类别感知 COCO bbox AP@[0.50:0.95]；`ap50` 选择 AP50。验证使用固定 EMA 一对一解码、分数下限 0、上限 100 且无 NMS；完全并列时保留较早轮次。


### `--early-stopping-patience`

- **用途:** 训练停止前允许的连续未提升验证轮数。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `none`。
- **约束/影响:** 提供时必须为正整数；省略表示关闭早停。续训快照会恢复 patience 状态。


### `--save-every-epochs`

- **用途:** 在 `--out-dir` 中与其他训练产物一起写出所属周期快照副本的间隔。
- **适用命令:** `train`
- **类型/默认值/取值:** `int`；默认 `10`。
- **约束/影响:** 必须为正。成对的 `head_latest.pth`/`head.pth` 仍会在每个完成轮次更新；仅当完成轮次可被该间隔整除时才在 `--out-dir` 中写出 `head_epoch_{epoch:04d}.pth`。

### 推理

### `--max-detections`

- **用途:** 每图检测输出上限，用作预测持久化上限与诊断评估上限。
- **适用命令:** `predict`, `evaluate`
- **类型/默认值/取值:** `int`；默认 `100`。
- **约束/影响:** 必须为正。`predict` 中在类别过滤之前截断框且不补位；`evaluate` 中仅为诊断上限，不改变官方 COCO AP；官方 `--max-dets` 不得超过该值。


### `--tta-scales`

- **用途:** 可重复的额外原生 patch 边长，用于串行多尺度测试时增强。
- **适用命令:** `predict`
- **类型/默认值/取值:** `int` 可重复；默认 `none`。
- **约束/影响:** 取 1..2^31-1 内有限精确整数并验证乘积；重复值与拟合基础尺寸会在输出变更前拒绝。需要在线 `--checkpoint`；固定空间输入拒绝 TTA。每个尺度保持单视图 4096 token 预算；不设总尺度数或总工作量上限。


### `--min-score`

- **用途:** 在源裁剪后应用于预测框的包含式持久化分数下限。
- **适用命令:** `predict`
- **类型/默认值/取值:** `float`；默认 `0.001`。
- **约束/影响:** 必须位于 [0,1]；分数等于下限的框会保留；下限在 top-k/源裁剪之后、上限后类别过滤之前应用。它不改变官方评估 AP。


### `--nms-iou`

- **用途:** 仅用于多尺度 TTA 预测的类别感知硬 NMS IoU 阈值。
- **适用命令:** `predict`
- **类型/默认值/取值:** `float`；默认 `0.5`。
- **约束/影响:** 必须位于 [0,1]；未请求 `--tta-scales` 时显式使用会拒绝。单视图预测不应用 NMS。

### 评估与报告

### `--max-detections`

- **用途:** 每图检测输出上限，用作预测持久化上限与诊断评估上限。
- **适用命令:** `predict`, `evaluate`
- **类型/默认值/取值:** `int`；默认 `100`。
- **约束/影响:** 必须为正。`predict` 中在类别过滤之前截断框且不补位；`evaluate` 中仅为诊断上限，不改变官方 COCO AP；官方 `--max-dets` 不得超过该值。


### `--score-threshold`

- **用途:** 评估报告使用的诊断工作点分数阈值。
- **适用命令:** `evaluate`
- **类型/默认值/取值:** `float`；默认 `0.5`。
- **约束/影响:** 必须位于 [0,1]；仅影响诊断计数/混淆/曲线，不改变官方 COCO AP，也不选择部署阈值。


### `--iou-threshold`

- **用途:** 评估报告使用的诊断工作点 IoU 阈值。
- **适用命令:** `evaluate`
- **类型/默认值/取值:** `float`；默认 `0.5`。
- **约束/影响:** 必须位于 [0,1]；仅影响诊断匹配；官方 COCO AP 始终评估 IoU 0.50:0.95。


### `--max-dets`

- **用途:** 评估报告的官方 COCO maxDets 限制。
- **适用命令:** `evaluate`
- **类型/默认值/取值:** `int` 可重复；默认 `none`；实际默认 `1,10,100`。
- **约束/影响:** 必须为三个严格递增正整数；最后一个值不得超过 `--max-detections`。标准 `1,10,100` 保持字段 `AR_1,AR_10,AR_100`；非标准限制在最终生效限制上计算 AP/AP50/AP75 与面积指标，并按实际限制命名 AR 字段（`AR_<limit>`，例如 `AR_1,AR_10,AR_50`），同时记录 `official_nonstandard_max_dets=true`。非标准结果不可与标准 COCO 直接比较。

### 运行时与可复现性

### `--device`

- **用途:** 在线空间编码、训练与预测的设备请求。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `str`；默认 `auto`；取值：`auto | cpu | cuda | mps`。
- **约束/影响:** `auto` 依次解析为 CUDA、MPS、CPU；显式 `cuda` 或 `mps` 不可用时会在来源初始化前失败。训练与预测在解析设备上以 scratch FP32 运行；不承诺跨设备精度或逐位重放。离线 `evaluate` 不提供设备选项。


### `--batch-size`

- **用途:** 在线空间编码/训练以及预测推理的批量大小。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `int`；默认 `4`。
- **约束/影响:** 必须为正。`train` 用于 head 更新与在线特征准备；启用一对多与 CDN query 时，合并后内存随 batch size 增长，设备内存不足时请调小。`predict` 以真实图像批次执行来源编码/融合、模型前向与 decode，并在预处理侧维持有界的一个批次预取；设备内存不足时请调小。请求顺序、逐行失败隔离、续跑、日志与产物保持不变。


### `--num-workers`

- **用途:** 在线图像加载与准备使用的 DataLoader worker 数。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `int`；默认 `4`。
- **约束/影响:** 必须非负；`0` 表示在调用线程加载。`predict` 在固定预取深度下使用 worker 准备图像，与当前批次计算重叠执行；固定空间缓存输入无需图像准备 worker。


### `--cpus`

- **用途:** 命令中 PyTorch/数值运算使用的 CPU 线程预算。
- **适用命令:** `train`, `predict`, `evaluate`
- **类型/默认值/取值:** `int`；默认 `8`。
- **约束/影响:** 必须为正；独立于图像加载 `--num-workers` 控制数值库线程池，不是整个进程的 CPU 核心硬上限。


### `--seed`

- **用途:** 用于初始化、顺序、去噪与增强的随机种子，或预测溯源种子。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `int`；默认 `42`。
- **约束/影响:** 必须非负。训练用于初始化、数据顺序、CDN 噪声与 conservative 增强，并记录解析设备的 RNG 续跑状态；预测记录用于可复现溯源。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用命令:** `predict`, `train`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 保存该命令发布产物的输出目录。
- **适用命令:** `train`, `predict`, `evaluate`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 不得与受保护输入文件或目录重叠。`train` 写出头/周期快照/日志/曲线；`predict` 写出预测产品；`evaluate` 写出报告且必须与预测产品分离。


### `--overwrite`

- **用途:** 在所有预检成功后替换已有非空输出目录。
- **适用命令:** `train`, `predict`, `evaluate`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** 预检失败会保留旧输出且不创建日志。`train`/`predict` 中 `--overwrite` 与 `--resume` 互斥；执行失败会留下部分输出，不承诺回滚或原子性。


### `--resume`

- **用途:** 用于续训匹配拟合的训练快照路径，或同一预测请求的布尔续跑开关。
- **适用命令:** `train`, `predict`
- **类型/默认值/取值:** `Path`（`train`，默认 `none`）；`bool`（`predict`，默认 `false`）。
- **约束/影响:** `train` 中只能原地续训同一运行输出目录内当前成对快照，且必须提供匹配来源/数据/设置（包含解析设备）；不能与 `--overwrite` 同用。`predict` 中复用健康数值单元，仅重建受损行；只允许单写入者，不能与 `--overwrite` 同用。


### `--save-overlay`

- **用途:** 可选的框叠加图导出，绘制在原始 RGB 像素上。
- **适用命令:** `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`none | color | color-fill | monochrome`。
- **约束/影响:** `none` 不写叠加图；`color` 绘制类别着色框轮廓，`color-fill` 增加半透明类别填充，`monochrome` 绘制黑白双轮廓并带标签。文件按源相对路径命名放在 `overlay/` 下（例如 `nested/image.jpg` 对应 `nested/image.png`），不再使用哈希文件名。需要原始 RGB（包括特征来自空间缓存时）。导出失败会将本次调用标为 partial 并移除该行已提交数值单元，使续跑可重试。


### `--save-object-crops`

- **用途:** 可选的原始 RGB 框裁剪导出。
- **适用命令:** `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`none | separate | sheet`。
- **约束/影响:** `separate` 为每个检测写出一个裁剪后的 RGB 小图到 `crops/{image_index:04d}-{stem}/{detection_id:04d}-{category}.png`；`sheet` 为每个有检测的图像写出一个包含全部检测框的并集裁剪图到 `crops/{stem}.png`。名称来自源相对路径，需要原始 RGB。零检测不产生裁剪图。大小写不敏感的冲突名称或不安全路径会在输出变更前被拒绝。


### `--save-masked-image`

- **用途:** 可选的框掩膜 RGB 图导出（按检测框区域，不是像素掩码）。
- **适用命令:** `predict`
- **类型/默认值/取值:** `str`；默认 `none`；取值：`none | black | binary | color`。
- **约束/影响:** `black` 在原始 RGB 图像上将框内部涂黑；`binary` 在黑色背景上绘制白色框；`color` 在黑色背景上绘制类别色框。文件按源相对路径放在 `masked/` 下，需要原始 RGB 提供尺寸（`black` 还需要原始像素）。


### `--output-bbox-format`

- **用途:** 预测产品 `detections.csv` 中显示框的格式。
- **适用命令:** `predict`
- **类型/默认值/取值:** `str`；默认 `xywh`；取值：`xywh | xyxy`。
- **约束/影响:** 仅影响 `detections.csv` 的显示列；保存的数值单元、`coco_results.json` 与 `coco_instances.json` 始终保持规范 `xywh`。


## 输入

- 训练需要显式训练与验证选择 CSV 以及一个匹配的 COCO 实例来源；每张所选图像必须匹配 COCO 图像记录并声明所选类别标注完整，无真值的行还需要 `confirmed_empty=true`。在线训练使用恰好一个检查点来源加原始图像根目录；兼容的固定空间产品拒绝图像增强与编码器调参。
- 预测按显式选择顺序或排序相对路径扫描，从 `--input-images-dir` 加载图像，并使用在线检查点加图像根目录或兼容的固定空间产品；固定缓存仅支持单视图推理并拒绝多尺度 TTA。
- 离线评估只读取已保存预测产品、精确真值 CSV 与 COCO 标注；不会打开编码器、检查点、空间来源、设备运行时或原始 RGB。

## 输出

- 训练写出选中最佳 EMA `head.pth`、最新成对 `head_latest.pth`、成对 `training_pair.json`、按配置间隔在 `--out-dir` 中写出的周期 `head_epoch_{epoch:04d}.pth`、`logs/epoch_metrics.detect.csv`、`logs/training_curves_detect.pdf` 与 `logs/downstream-detect-train.log`，不再写出 `history.json`：完成的训练对与 epoch CSV 是持久化的轮次历史。完成的训练对是权威 epoch 代次：每轮先发布训练对，再刷新并逐文件替换派生的 CSV。CSV 保留既有 loss/update/AP/LR/best/elapsed 列并追加 `total_epochs`、`selected_epoch`、`monitor`、`monitor_value` 与 `best_value`；不可用的新单元格留空，绝不计为零或复用上一轮值。曲线 PDF 仅在训练完成（含早停或无新轮次的续训完成）后生成一次，不再每个 epoch 生成，绘制目标/验证/分组 LR 面板并在选中轮次处带含 monitor 与数值的虚线标记。崩溃或 CSV/绘图失败可能让派生诊断陈旧/混合，但训练对仍可恢复；显式续训/恢复会从训练对 history 重建或截断 CSV 而不重新计算指标，完成后的续训重试会再生成一次曲线。日志渲染共享的 started、epoch_complete、每次选中头发布成功后的 selected_best 与 finished 记录；不再向终端打印逐 epoch 历史表。
- 预测写出 `prediction_manifest.json`、`images.csv`、`detections.csv`、`coco_results.json`（标准扁平 COCO 结果数组）、`coco_instances.json`（含 `info`、`images`、`categories`、`annotations` 的完整 COCO 风格预测，供可视化工具使用）、`predictions/` 下每图数值 JSON 单元（用于校验与恢复的带校验和证据），以及可选的 `overlay/`、`crops/`、`masked/` PNG 导出；续跑复用健康数值单元。预测日志只列出顶层文件与输出目录，不再逐个列出每图数值单元。
- 评估写出规范指标 CSV、矢量 PDF 图、`evaluation.json` 与 `logs/downstream-detect-evaluate.log`；绘图失败会移除所属报告文件、保留数值证据并记录 incomplete 状态。

## 说明

- 官方类别感知 COCO AP 使用声明 bbox 面积与默认 `maxDets=[1,10,100]`；非标准 maxDets 使用最终生效限制并以 `AR_<limit>` 命名、标记 `official_nonstandard_max_dets=true`；诊断分数/IoU 设置和阈值曲线不改变官方 AP，也不选择部署阈值。`predict --min-score` 是保存前的持久化下限；`evaluate --score-threshold` 只过滤诊断混淆/错误表，无法找回被预测下限删除的框。
- 诊断 precision/recall 在各自分母为零时不可用。F1 在 precision 或 recall 不可用时为 `None`，两者可用且之和为 0 时为 `0`，否则为 `2PR/(P+R)`（因此可用的完美预测 F1 为 `1`）。
- 单视图预测先保留全部拟合类别并经过几何资格与全局 top-k，再进行源映射/裁剪、包含式分数下限与上限后类别过滤且不补位。TTA 依次应用逐尺度几何/分数下限、类别感知 NMS、最终上限与类别过滤。
- 默认检测配方为一对一容量 300、一对多容量 0（关闭）、CDN 预算 100、RPE 隐藏宽度 224 与学习 query 内容；四个结构尺寸均为仅训练选项并记入拟合身份。交叉注意力使用带固定线性 RPE 的 SDPA；精确 x/y 轴分解保持与通用逐 key 路径等价的结果。冻结在线、无增强训练会在单次拟合的 CPU 内存中缓存编码后的原始特征网格并在 epoch 间复用；不创建持久化缓存。
- 训练与在线预测在解析出的 CPU、CUDA 或 MPS 设备上以 scratch FP32 运行；`auto` 依次优先 CUDA、MPS、CPU，显式不可用的加速器会失败而不会静默切换。CPU 精确重放与加速器运行分开说明，跨设备类型续训会被拒绝。若训练被系统终止或内存不足，请调小 `--batch-size`；启用一对多/CDN 分支时合并注意力内存随 batch size 增长。默认架构为学习 query 内容（`--learn-query-content true`）或分离候选内容（`--learn-query-content false`）。
- 终端进度条仅在终端显示且不会写入日志；进度刷新帧及关闭/清除输出不会在日志中产生空行或进度伪影。日志记录设置、解析设备、阶段与 epoch 摘要、最优权重变更、失败告警与已保存产物。
