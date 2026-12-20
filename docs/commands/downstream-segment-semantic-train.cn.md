# otuformer downstream segment semantic train

[English](downstream-segment-semantic-train.md) | [中文](downstream-segment-semantic-train.cn.md)

## 目的

训练一个冻结 backbone 的线性或 decoder 像素 head，用于互斥语义类别（背景加所选名称）。通过前景验证 mIoU 或 Boundary IoU 选择最佳 head，写出可移植 head 与恢复快照，并只按显式训练契约拟合增广、长尾与融合设置。

## 示例

```sh
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
# 原地续训已校验的最新状态；不要同时传 --overwrite
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit
```

训练需要成对的 `--train-data`/`--val-data` 选择，以及恰好一个 checkpoint 或 spatial 来源用于在线编码。用 `--select-by` 选择验证 mIoU 或 Boundary IoU；`--head-arch decoder`、`--trainable-blocks` 和 `--backbone-learning-rate` 只用于 decoder 训练。

## 参数

### 数据输入与身份

### `--train-data`

- **用途:** 含 image 列的训练监督 CSV。每图必须满足所选类别完整性声明；void_mask 相对当前 CSV 解析。全 ignore 或无有效 loss 像素的行被排除并记录。

每个所选前景类须有有效训练像素，否则在替换输出前拒绝。

- **适用:** `train`
- **类型/默认值/取值:** `Path`; 必填。

### `--val-data`

- **用途:** 含 image 列的独立验证 CSV；图像 key、文件身份及内容不能与训练重叠。有 group-column 时还必须 group 不相交。所有验证真值像素必须有预测支持才能选 best。

best 用 foreground mIoU 和确定 tie 处理；无可配置 monitor 或自动划分。

- **适用:** `train`
- **类型/默认值/取值:** `Path`; 必填。

### `--coco-instances`

- **用途:** COCO instances JSON，具有两种角色：当行内 support 为空时为 `--reference-data --foreground-source annotation` 解析参考 mask/box 注释，以及配合 `--truth-data` 提供目标真值 mask。它位于 Input data 面板，排在任务/评价选项之前。

参考查找将规范化相对 CSV `image` 键与 COCO `images.file_name` 精确匹配（重复规范化 COCO 图片条目拒绝，不做 basename 回退），要求单个 `--categories` 提供唯一 concept 类别，并使用提供的 `annotation_id`（规范十进制整数字符串按数值比较，否则精确字符串）或要求该图片恰好有一个 concept 注释（零个/多个都拒绝）。行内 CSV support 逐行优先；COCO segmentation 提供 mask，COCO `bbox`（xywh）提供 box，COCO keypoints 不支持。仅为 truth 提供 COCO 不会强制参考 annotation 解析。

- **适用:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** 配对评价时必须与 `--truth-data` 一起提供；没有 truth 时只允许用于解析参考 annotation support。参考/目标/校准角色重叠仍拒绝。COCO 结构错误在输出激活前拒绝。

### `--categories`

- **用途:** 可重复的精确类别名。train 默认所有有名字的 COCO 类别，指定类别决定模型前景输出通道。discover 只接受一个参考类别，多类别 COCO 必须指定一个。

predict 默认全部训练类别。`--categories Head` 在完整模型分类后筛选输出：其他类别像素置背景并删除其对象，不是删除通道后重新 argmax，也不会减少编码器计算。重复名称去重并按保存的 schema 顺序处理；保留原类别 ID、完整类别表和 support，provenance/diagnostics 记录所保留类别。显示、裁剪、region 计数及距离分组均基于筛选结果。未知类别在清理旧输出前拒绝。

evaluate 默认全部保存类别；`--categories Head` 选择报告类别及前景均值，保留原 ID/顺序。仍读取完整真值：把其他类别预测成 Head 计 Head 误检，把 Head 预测成其他类别计 Head 漏检。逐类重叠、边界/距离、覆盖、COCO AP、region/group 计数仅涵盖所选类别。`pixel_accuracy` 与混淆矩阵仍基于完整 schema 和全部有效像素，逐类表的背景行也保持全局定义。前景错误分解为“所选集合 vs 其余类别”，所选集合内部互相混淆会影响逐类重叠指标，不计入这一二元前景分解。显式 `--counts-reference` 必须是所选子集计数，而非全部类别计数。provenance 记录报告范围；若请求评估已被 predict 删除的类别，会警告这些结果衡量的是筛选后的产物，并非模型原始能力。

训练 ID 为背景 0 加所选类别顺序；预测沿用完整 schema，不从 PNG 已出现 ID 反推类别。若只想查看 Head 指标且保留其他类别结果，先预测全部类别，再仅给 evaluate 传 `--categories Head`。

```bash
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

- **适用:** all
- **类型/默认值/取值:** `str`; 默认 `none`: mode-dependent。

### `--assume-annotations-complete`

- **用途:** 确认未显式填写状态的监督行，对所选类别没有漏标。自动读取 CSV `annotation_status=complete`；显式 partial/unknown 状态不会被开关覆盖，监督训练中会失败。regions 评价中显式 partial/unknown 行作为 annotated-only 接受并排除背景；完全无 annotation 的监督行仍需 `confirmed_empty=true`。

程序自动核验图像/标注是否存在、尺寸与类别是否匹配，但无法判断可见对象是否漏标。此开关是完整性声明，不会补标签；train 和 val 均需满足，纯预测不需要。

- **适用:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `bool`; 默认 `false`。

### `--input-bbox-format`

- **用途:** 可选 xywh、xyxy、auto，声明 COCO 输入 bbox 的解释。auto 只有在所选框能唯一确定解释时才成功；歧义拒绝，不默猜。输入格式不改变输出 CSV 的格式选项。

xywh 为 x,y,width,height；xyxy 为 x0,y0,x1,y1，仍使用原图坐标。

- **适用:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `xywh`。 取值： `xywh | xyxy | auto`。
- **约束/影响:** xywh 为 COCO 默认，xyxy 使用角点坐标，auto 从文件自动判断。

### `--group-column`

- **用途:** 指定 specimen/group 元数据列时，每张参与清单都必须有该列且每行非空。train 验证 group disjoint；evaluate 只记录该身份。省略时不能宣称已验证 group 不相交。

省略 group 时图像/内容不相交检查仍必需。

- **适用:** `train`, `evaluate`
- **类型/默认值/取值:** `str`; 默认 `none`。

### `--checkpoint`

- **用途:** OTU-Former SSL checkpoint，与 --spatial-input 二选一；必须提供 --input-images-dir。联合评价复用本次预测，不再运行一次模型；纯离线评价不接收模型。

读取所选 SSL 分支；纯离线评价不需要 checkpoint。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`；默认 `none`（未设置）。

### `--spatial-input`

- **用途:** 已完成并通过完整性验证的 spatial block-grid 产品，与 --checkpoint 互斥。只保存固定整图视图，不支持 attention-k、sliding 或 conservative 增广。数值消费不需要原始 RGB；导出 RGB 时才需要原图。

数值契约涵盖 layer、norm、branch、geometry、positional policy；仅存储来源不同不构成数值不匹配。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`; 默认 `none`。

### `--feature-branch`

- **用途:** 可选 teacher（EMA teacher）或 student；缓存中的分支必须匹配。predict 未显式指定时继承 head 的设置；显式值必须匹配。

predict 区分省略和显式设置；显式不匹配会拒绝。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `teacher`。 取值： `teacher | student`。

### `--feature-layers`

- **用途:** 有序完整 transformer block 路径，如 `blocks.2,blocks.11`。discover 只接受一个 block；semantic train/predict 可为融合选择多层来源。与 `--feature-layer-preset` 互斥。省略时 train 用最后一层，predict 继承拟合身份。

层编号取决于架构。显式路径记录 `source_preset=null`，即使解析出的路径相同也与预设身份不同。同通道数的不同 block 描述子不能互换。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`: discover/train 用最后一层，predict 继承拟合 head。 取值： `one or more complete blocks.N`。

### `--feature-layer-preset`

- **用途:** semantic train/predict 的命名有序选择：`last`、`last4` 或 `distributed4`，按实际 backbone 深度解析。与 `--feature-layers` 互斥。

训练省略时规范化为 `last`；预测与续训继承拟合的选择身份。显式冲突预设即使解析路径相同也会拒绝。

- **适用:** `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `last | last4 | distributed4`。

### `--feature-aggregation`

- **用途:** 融合聚合方式：`per-layer`、`mean`、`concat` 或 `weighted-sum`。多源 single-stage 默认 `concat`；单源 single-stage 与所有 same-grid/multi-scale 配方要求 `per-layer`。

预测与续训继承拟合配方；显式不兼容组合在激活输出前拒绝。缓存或显式 spatial 产品只消费原始 per-layer 来源。

- **适用:** `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `per-layer | mean | concat | weighted-sum`。

### `--feature-fusion`

- **用途:** 空间融合路线：`single-stage`（默认）、`same-grid` 或 `multi-scale`（尺度限定在 4 到 0.5）。它是融合选项，不是 head 架构选项。

预测与续训继承拟合配方；显式冲突失败。`same-grid`/`multi-scale` 是非线性可训练融合，因此它们配 linear head 不是冻结原始特征的线性探针。冻结 backbone 运行只缓存原始 per-layer 来源；拟合融合参数保持可训练，并与任务 head 一起保存和选择。

- **适用:** `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`（discover/train/predict）或 `single-stage`（regions）。取值：`single-stage | same-grid | multi-scale`。

### `--feature-norm`

- **用途:** 可选 backbone 或 none。backbone 对 block 描述子应用 checkpoint 的 final norm；attention K 不应用 final norm。predict 省略时继承 head 的设置。

norm 属于拟合数值契约，不是显示选项。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `backbone`。 取值： `backbone | none`。

### `--extract-size`

- **用途:** auto 使用 checkpoint 的训练尺寸，或指定兼容 patch 的正整数网络边长；不改变输出原图坐标。缓存显式尺寸必须匹配。

predict 始终使用 head 记录的尺寸，因此该选项在 predict 中隐藏；显式传入会被拒绝，而不是静默按 head 尺寸对齐。这与 tile-size 独立。

native-224 权重在 448 拟合记录 position resampling，预测须复现。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `auto`。 取值： `auto | positive patch-compatible integer`。

### `--input-images-dir`

- **用途:** 原图根目录；checkpoint 路径必需。CSV image 按此根目录相对路径解析，不做 basename 回退。缓存只做数值计算时无需原图，RGB 导出必须提供并核验图像 hash。

即使只选择少量图片，输出也不能位于整个原图根目录；离线评价不解码 RGB。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`; 默认 `none`。

### 任务配置与算法

### `--learning-rate`

- **用途:** 正的有限 AdamW 基准学习率。constant 直接使用它；warmup-cosine 从 0.1 倍 warmup，原 horizon 衰减到 0.01 倍。优化器只更新线性 head，encoder 保持冻结。

schedule 按实际 optimizer updates 索引，不按原始 CSV 行数。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.001`。

### `--weight-decay`

- **用途:** 非负有限 AdamW weight decay，只用于 linear head 参数。改变它属于训练数值设置变化，不能不加校验续用不匹配 snapshot。

该设置不启用 encoder 微调或其它正则项。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.0001`。

### `--head-arch`

- **用途:** 像素 head：`linear` 是沿用至今的 1×1 探针，`decoder` 增加一个小的卷积解码器，在比 token 网格更细的单元上预测 logits。head 产物记录该架构，v1 产物一律拒收——这个格式破坏无条件生效。decoder 默认 upsample 为 4；需要 1×1 探针时显式指定 `--head-arch linear`。预测仍以保存的 head 架构为准。

解码器为 `1×1 -> 64`、双线性上采样、两层 `3×3` 加 GELU、`1×1` 分类；发布掩膜仍是原图分辨率，因为重建使用 `patch / upsample` 单元。子格覆盖率由 realized trace 逐格重算，跨内容与 padding 的 token 得到逐格比例而非均分值。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `decoder`。 取值： `linear | decoder`。

### `--head-upsample`

- **用途:** 子格倍数：每个 token 拆成多少格。patch 尺寸必须能被它整除。4× decoder 在 patch 8 下给出 2 px 单元，这正是该选项的目的；linear head 保持 1。

更细的单元是**网络输入**单元：原图空间的单元为 `patch / upsample` 乘以图像到网络的 trace 缩放系数，因此实际收益取决于 tile 尺寸。

- **适用:** `train`
- **类型/默认值/取值:** `int`；默认 `none`（decoder 解析为 `4`，线性头固定为 `1`）。取值：`1`、`2`、`4`。

### `--trainable-blocks`

- **用途:** 解冻所选 backbone 的最后 N 个 transformer block。要求 `--head-arch decoder` 且读取层必须是最后一层：如果读取中间层，被解冻的后续 block 永远拿不到梯度。patch embedding、位置编码、prefix/register token 与 final norm 保持冻结，且必须在线编码，因为 cache 存的是未微调 checkpoint 的特征。

微调权重保存在 `head.pth` 中，预测时注入并由张量摘要校验；续训同时恢复 decoder、微调 block 与两组优化器状态。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `0`。

### `--backbone-learning-rate`

- **用途:** 被解冻 block 的第二个 AdamW 学习率，低于 head 的学习率，因为 148 张图的训练很快过拟合。在 `--trainable-blocks` 为 0 时传入会被拒绝，而不是静默忽略。

两个学习率与微调 block 名称一起写入产物和 run 日志，因此续训无法偷偷改变 head 与 backbone 的速率分配。

- **适用:** `train`
- **类型/默认值/取值:** `float`；默认 `none`（微调块时取 0.1 × `--learning-rate`）。取值：有限正数。

### `--max-epochs`

- **用途:** 正整数累计 epoch 目标，resume 时包含已完成 epoch；不能缩短已有轨迹。增加目标会保留原 LR 前缀并追加延长段，而不是重新启动 warmup。

有效行和 batch-size 决定 updates；延长后再次中断仍保留下一绝对 update。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `50`。

### `--early-stopping-patience`

- **用途:** 正整数，在 foreground validation mIoU 不再改善这么多个完整 epoch 后停止。省略则禁用；best 选择指标固定，不另设 monitor。停止的最后 epoch 仍保存恢复快照。

不改善计数保存和恢复，resume 不清零。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `none`: disabled。

### `--select-by`

- **用途:** 最佳轮次指标：默认用前景验证 mIoU，可改为汇总验证 Boundary IoU。两者都会计算，因此 `logs/epoch_metrics.segment.csv` 与曲线 PDF 始终含 `foreground_boundary_iou`。

该选择属于续训身份，续训沿用它。边界是交付目标时选 Boundary IoU；要与历史 run 可比则保持 mIoU 默认。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `miou`。 取值： `miou | boundary-iou`。

### `--lr-schedule`

- **用途:** 可选 constant 或 warmup-cosine。按 optimizer step 索引，包括末尾不足一批的更新；原始 horizon 是 ceil(有效训练行数 / batch-size) × max-epochs。

恢复保存绝对 ledger，不重建缩短后的 cosine 后缀。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `constant`。 取值： `constant | warmup-cosine`。
- **约束/影响:** constant 保持单一学习率；warmup-cosine 先升后余弦衰减。

### `--warmup-epochs`

- **用途:** 非负有限数，可为小数，只适用于 warmup-cosine。warmup 更新数为 floor(U × warmup-epochs)，限制到原始 horizon；constant 下非零值拒绝。

U 为有效训练行决定的每 epoch 更新数，不是像素或 worker 数。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0.0`。

### `--long-tail`

- **用途:** 可选 none 或 ce；ce 对有效训练像素面积计数取平方根倒数，并在有支持类别上归一到均值 1。只加权 CE，不加权 Dice，不按 annotation 个数加权。

有有效背景时也计数；所选前景类有效像素为零即预检错误。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `none | ce`。

### `--boundary-weight`

- **用途:** 在增广视图真值的单格内边界上给交叉熵加权：逐像素权重 `1 + value * band`。Dice、长尾加权与选模指标不变，因为损失仍是逐像素的；带宽为一个输出格，因此 4× decoder 的带宽只有 linear head 的四分之一。

加权交叉熵按权重和归一化，类别权重与边界权重是组合关系而非叠加。该值属于续训身份，加权 run 必须用同一权重续训。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 默认 `0`（关闭）。

### `--augmentation`

- **用途:** 可选 none、conservative 或 native。conservative 是 seeded 翻转与轻度 RGB photometric 增广，target 共用 geometry trace；native 额外随机裁剪边长为网络输入 0.6–1.0 倍的方形区域，缩放到网络尺寸后再做相同翻转，使训练尺度覆盖滑动与 TTA 用到的 tile 尺度。两种增广都只能用 checkpoint 加原图，不能用固定 cache。

native 的裁剪边长超过图像短轴时截断到画布，不引入 padding，因此被 padding 的像素不会被当成背景。

视图丢失全部监督时回退确定性 base view；每个 epoch 记录增广后前景比例、每类可用像素、回退率与实际裁剪边长，因为纯背景 crop 是合法监督，但在 148 张图、每轮 5 次更新的预算下仍可能挤占前景更新。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `none | conservative | native`。

### `--save-every-epochs`

- **用途:** 正整数 numbered recovery snapshot 间隔。每个完整 epoch 写 latest；周期、正常终点及 early stop 终点还写 head_epoch_NNNN.pth。head.pth 始终是推理 best head，而非恢复材料。

原地写前检查文件及临时路径；numbered snapshot 保留 optimizer、LR、RNG。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `10`。

### `--resume`

- **用途:** 在 `--out-dir` 中利用已认证恢复状态继续同一请求；与 `--overwrite` 不兼容，且只允许一个写者。

`segment` 预测/评价从已校验状态恢复；训练从可恢复快照恢复。恢复绝不把未完成运行报告为 complete。

- **适用:** `semantic train`, `semantic predict`, `semantic evaluate`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 复用前校验请求/来源/条件身份不变，在输出激活前拒绝改变或外来状态，并只复用已认证的完成行。`--resume` 与 `--overwrite` 不兼容。

### 设备选择与并行

### `--seed`

- **用途:** 非负整数随机种子，用于训练排序与逐图增广；discovery 的 dense solver 使用确定的朝向与 tie 规则。相同 seed 不承诺不同数值后端的特征向量逐位一致。

head 用运行 seed 初始化；resume 恢复保存 RNG 状态。

- **适用:** `discover`, `train`, `regions`
- **类型/默认值/取值:** `int`; 默认 `42`。

### `--device`

- **用途:** 可选 auto、cpu、cuda、mps；用于冻结 encoder。linear head 和原空间数值评价使用 CPU。纯离线评价不接收 device；缓存数值读取不运行 encoder。

auto 遵循项目 device 策略；选 accelerator 不意味其数值或 replay 已验收。日志分行记录 `encoder_device` 与 `head_device`：linear head 始终在 CPU 训练，使用空间缓存时 encoder 记为 `none (spatial cache)`。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `auto`。 取值： `auto | cpu | cuda | mps`。

### `--batch-size`

- **用途:** 正整数。discover 为在线编码批次；train 为每次 optimizer update 的行数且保留末尾不足一批；predict 为准备好的窗口编码批次。固定缓存读取是 lazy per-image。

它不是对象数或窗口上限；训练 batch-size 改变更新轨迹，不可静默复用不兼容恢复状态。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `int`; 默认 `32`。

### `--num-workers`

- **用途:** 非负整数图像/视图加载 worker 数；0 在调用者同步加载。并行加载按请求顺序返回，并保持 seeded RGB 与 geometry 一致；纯离线评价不适用。

worker 只准备视图，模型编码仍在调用者，与数值线程预算独立。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `int`; 默认 `4`。

### `--cpus`

- **用途:** PyTorch/BLAS 和数值后处理的每阶段 CPU 线程预算，<=0 保持库默认。它不是 downstream measure 的图像 worker 进程数，也不等于 num-workers；离线评价仍使用它。

该预算不限制整个进程树，也不把模型工作变成图像 worker 进程。

- **适用:** all
- **类型/默认值/取值:** `int`; 默认 `8`。

### 结果输出与安全

### `--out-dir`

- **用途:** 目录必须与所有输入文件、原图根目录及产品依赖分离。discover 无 truth 时直接发布到此目录；有 truth 时分别写入 predictions/ 与 evaluation/。train 保存 head 和恢复材料，predict 保存预测产品，evaluate 只保存报告。

训练写 head 和恢复状态，预测写产品，离线评价只写报告；独立运行选择新目录。

- **适用:** all
- **类型/默认值/取值:** `Path`; 必填。

### `--overwrite`

- **用途:** 预检通过后清空已有非空输出目录；不会绕过输入保护。运行失败仍可能留下部分输出。原地 resume 不允许同时传入此标志。

不能绕过输入保护，也不能在输入产品内评价；原地 resume 不能同用。

- **适用:** all
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。

## 输入

- **训练与验证选择：** 两个 CSV 都需要 `image`（相对 `--input-images-dir`），行必须按 key、路径和内容不重叠；声明的 group 也必须不重叠。类别名来自所选 COCO 类别。
- **真值：** 自动读取 `annotation_status=complete`；否则只有在确认没有缺失所选类别标注后才传 `--assume-annotations-complete`。`confirmed_empty=true` 声明空行；`void_mask` 指向相对 CSV 的 8-bit 单通道 PNG，值只能是 0/255。Crowd 与 void 像素被忽略。
- **增广与长尾：** 增广是可选实验性功能；缓存/spatial 来源拒绝无法复现的 RGB 增广。长尾选择与 `--boundary-weight` 是显式训练控制，不是默认值。
- **融合：** feature fusion 支持 `single-stage` 搭配固定 `per-layer`、`mean` 或 `concat` 聚合；`same-grid`、`multi-scale` 和 `weighted-sum` 是非线性/不支持的 trainable 路线，不能声称为线性 probe。

## 输出

- 在 `--out-dir` 拟合并写出 head/fusion 状态、class map、可恢复最新/周期快照（`head_latest.pth`、`save-every-epochs`）以及 `prediction_manifest.json`/运行日志。
- `--resume` 继续同一请求，校验特征/void/设置/当前格式身份变化，并在目标 epoch 无更新地重新发布最佳权重；不完整缓存需要重新提取。
- 训练日志分别报告 `encoder_device` 与 `head_device`；线性 head 在 CPU 训练，spatial 缓存不运行 encoder。
- 原地续训在日志外追加进度；不兼容输出在清理前拒绝。失败或中断工作显式留在 `retry.csv`/恢复状态中；训练产品暴露 `segment-head`/`segment-training-snapshot` 与 `semantic_fusion_binding` 身份。

## 说明

- 特征解析支持完整 `--feature-layers` 或互斥的 `--feature-layer-preset last|last4|distributed4`。`single-stage` 是本项目契约唯一支持的融合配方；`same-grid`、`multi-scale` 和 `weighted-sum` 不支持，不能描述为固定线性 probe。
- 当前分割 artifact 使用单一未编号的 `segment-head` 与 `segment-training-snapshot` 结构，携带有序 source/fusion 状态（`semantic_fusion_binding`）并拒绝不兼容的 `whole-specimen-pad` 绑定；历史编号 head/snapshot 被拒绝并提示 retrain/restart。更改 feature 或 head 版本需要重新训练（retrain with the current version）并重新提取不兼容缓存。
- 不隐含标定/阈值迁移等非线性操作；比较运行前先查看指标指南。
- 更改 feature recipe 或类别集合时使用新输出目录；`--overwrite` 不能与原地续训同用。
