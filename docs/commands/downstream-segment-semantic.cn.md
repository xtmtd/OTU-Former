# otuformer downstream segment semantic

[English](downstream-segment-semantic.md) | [中文](downstream-segment-semantic.cn.md)

## 目的

训练、预测或离线评估一个冻结骨干的线性或 decoder 像素头，用于互斥语义类别（背景加所选名称）。训练使用显式选择与验证 mIoU 或 Boundary IoU，写出可移植 head 与恢复快照，并只按显式契约拟合增强、长尾与融合设置。预测发布无损类别 mask、support、带分数区域与 provenance；离线评估在不加载编码器的情况下评估已保存产品。

## 示例

```sh
# 训练 head 并原地续训已验证的最新状态
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit

# 预测：源空间滑动或缓存整图预测
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
otuformer downstream segment semantic predict --head parts-fit/head.pth --spatial-input cache --refine-boundaries none --min-region-score 0.8 --min-region-area-fraction 0.001 --out-dir filtered
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only

# 对照显式真值离线评估
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir evaluation
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

训练需要成对的 `--train-data`/`--val-data` 选择，以及恰好一个 checkpoint 或 spatial 来源用于在线编码；仅在 decoder 训练时使用 `--select-by`、`--head-arch`、`--trainable-blocks` 与 `--backbone-learning-rate`。预测需要已拟合 `--head` 与一个匹配来源；显式特征选择器/融合控制必须与已拟合 head 匹配。离线评估不构建模型，也不读取 RGB。

## 参数

参数先按共享角色归类，再按 `train`、`predict` 与 `evaluate` 特有的选项归类。

### 输入与标识

### `--coco-instances`

- **用途:** COCO 实例 JSON，为所选语义图像提供实例 mask 真值与命名类别词表。`train` 为 `--train-data` 与 `--val-data` 读取 mask；离线 `evaluate` 为精确 `--truth-data` 行读取 mask。

每张所选 CSV `image` 必须解析到唯一 COCO 图像记录且尺寸一致；重复规范化 COCO 图像键、缺失记录和尺寸冲突会在输出激活前失败。COCO `segmentation` 提供目标 mask，命名类别定义由 `--categories` 选择的类别词表，crowd/void 处理遵循语义真值读取器。

- **适用:** `train`, `evaluate`
- **类型/默认值/取值:** `Path`；必填。
- **约束/影响:** `train` 与 `evaluate` 必需；`predict` 不接受该选项。所选类别必须在 COCO 来源中唯一存在，每张所选图像需要完整所选类别监督（显式 `annotation_status=complete` 或 `--assume-annotations-complete`，空行需要 `confirmed_empty=true`），结构与标注错误在输出清理前拒绝。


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


### `--head`

- **用途:** semantic train 产出的推理 head.pth。提供匹配的 checkpoint 或 cache；未显式指定的 layer、norm、branch、网络尺寸继承 head，显式冲突拒绝。无需 COCO；不用于 resume。

online/cache 来源可不同，数值特征契约须等价。

- **适用:** `predict`
- **类型/默认值/取值:** `Path`; 必填。


### `--input-data`

- **用途:** 含 image 列的预测选择 CSV；路径规则与原图根目录或缓存索引一致。discover 若省略且存在 truth-data，则只预测 truth 清单；没有 truth 时使用整个来源。predict 省略时使用整个来源。

预测清单可大于 truth 清单，但评价只用明确 truth 行，不静默缩小分母。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--predictions`

- **用途:** 已 finalized 的预测产品根目录。discover/semantic evaluate 在支持时接受 finalized partial 产品；regions 离线评价要求完整 region 预测产品并拒绝 partial 产品。discover 离线模式用它替代 checkpoint/cache，必须另外给 truth-data 与 coco-instances。evaluate 必须提供它。输出目录不得位于输入产品内。

联合 discovery 指向 <run>/predictions，独立 discovery 指向 run 根目录；内容矛盾的编辑产品被拒绝。

- **适用:** `discover`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。


### `--truth-data`

- **用途:** 含 image 列的显式真值清单。discover 提供它就启用联合评价；离线 discover 和 semantic evaluate 必需。完整性声明、COCO 关联及 void 规则与训练一致。

缺少成功预测会产生 incomplete/exit 1，不发布缩小子集聚合。

- **适用:** `discover`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。

### 特征来源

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

### 模型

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

### 优化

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
- **类型/默认值/取值:** `int`; 默认 `100`。


### `--lr-schedule`

- **用途:** 可选 constant 或 warmup-cosine。按 optimizer step 索引，包括末尾不足一批的更新；原始 horizon 是 ceil(有效训练行数 / batch-size) × max-epochs。

恢复保存绝对 ledger，不重建缩短后的 cosine 后缀。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `constant`。 取值： `constant | warmup-cosine`。
- **约束/影响:** constant 保持单一学习率；warmup-cosine 先升后余弦衰减。


### `--warmup-epochs`

- **用途:** 非负有限小数，可为小数，只适用于 warmup-cosine。省略时 warmup-cosine 解析为 3、constant 解析为 0；显式 0 关闭 warmup。warmup 更新数为 floor(U × warmup-epochs)，限制到原始 horizon。

U 为有效训练行决定的每 epoch 更新数，不是像素或 worker 数。

- **适用:** `train`
- **类型/默认值/取值:** `float`; 解析器默认 `0.0`；有效默认 warmup-cosine 为 `3`，constant 为 `0`。
- **约束/影响:** constant 下显式非零值会被拒绝；续跑保持已保存的调度与 warmup，并拒绝显式冲突。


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

### 数据增强

### `--augmentation`

- **用途:** 可选 none、conservative 或 native。conservative 是 seeded 翻转与轻度 RGB photometric 增广，target 共用 geometry trace；native 额外随机裁剪边长为网络输入 0.6–1.0 倍的方形区域，缩放到网络尺寸后再做相同翻转，使训练尺度覆盖滑动与 TTA 用到的 tile 尺度。两种增广都只能用 checkpoint 加原图，不能用固定 cache。

native 的裁剪边长超过图像短轴时截断到画布，不引入 padding，因此被 padding 的像素不会被当成背景。

视图丢失全部监督时回退确定性 base view；每个 epoch 记录增广后前景比例、每类可用像素、回退率与实际裁剪边长，因为纯背景 crop 是合法监督，但在 148 张图、每轮 5 次更新的预算下仍可能挤占前景更新。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `none | conservative | native`。

### 验证与检查点

### `--early-stopping-patience`

- **用途:** 正整数，在 foreground validation mIoU 不再改善这么多个完整 epoch 后停止。省略则禁用；best 选择指标固定，不另设 monitor。停止的最后 epoch 仍保存恢复快照。

不改善计数保存和恢复，resume 不清零。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `none`: disabled。


### `--select-by`

- **用途:** 最佳轮次指标：默认用前景验证 mIoU，可改为汇总验证 Boundary IoU。两者都会计算，因此 `logs/epoch_metrics.segment.csv` 与曲线 PDF 始终含 `foreground_boundary_iou`。

每个完成的轮次追加 `updates`、头/骨干 LR、损失分量与验证指标，以及 `total_epochs`、`selected_epoch`、`monitor`、`monitor_value`、`best_value`、`elapsed_seconds` 与 `backbone_lr`（无训练块分组时留空）。曲线 PDF 绘制目标、验证与分组 LR 面板，并标记已发布的选中轮次及其 monitor/数值。日志渲染共享的 started、epoch_complete、selected_best（在选中头发布成功后）与 finished 记录；零更新轮次的不可用损失/LR 为 `n/a`，绝不计为零或沿用上一轮值。

该选择属于续训身份，续训沿用它。边界是交付目标时选 Boundary IoU；要与历史 run 可比则保持 mIoU 默认。

- **适用:** `train`
- **类型/默认值/取值:** `str`; 默认 `miou`。 取值： `miou | boundary-iou`。


### `--save-every-epochs`

- **用途:** 正整数 numbered recovery snapshot 间隔。每个完整 epoch 写 latest；周期、正常终点及 early stop 终点还写 head_epoch_NNNN.pth。head.pth 始终是推理 best head，而非恢复材料。

原地写前检查文件及临时路径；numbered snapshot 保留 optimizer、LR、RNG。

- **适用:** `train`
- **类型/默认值/取值:** `int`; 默认 `10`。

### 推理

### `--inference-mode`

- **用途:** 可选 whole 或 sliding。whole 使用一个整图 pad/resize 视图；sliding 在原图坐标规划窗口并平均重叠 logits，再确定 class labels 和 regions。缓存只支持 whole。

两种模式不改变 head 网络尺寸；sliding 必须提供 checkpoint、原图、tile-size。

- **适用:** `predict`
- **类型/默认值/取值:** `str`; 默认 `whole`。 取值： `whole | sliding`。


### `--tile-size`

- **用途:** 正整数原图像素窗口边长，仅 sliding 使用；独立于 head 网络输入尺寸。规划数量超过 4096 时在分配窗口前拒绝，可增大 tile 或降低 overlap。

边缘窗口覆盖图像边界；按 support 平均 logits，不平均离散标签。

- **适用:** `predict`
- **类型/默认值/取值:** `int`; 默认 `none`; required for sliding。


### `--tile-overlap`

- **用途:** sliding 窗口重叠比例，有限值且在 [0,1)；whole 中显式传入它会拒绝。stride=max(1,floor(tile-size × (1-overlap)))，过密窗口仍受 4096 上限约束。

whole 的默认值不生效；sliding overlap 不控制 region connectivity。

- **适用:** `predict`
- **类型/默认值/取值:** `float`; 默认 `0.25`。 取值： `0 <= value < 1`。


### `--tta-scales`

- **用途:** 多尺度 TTA 的额外网络尺寸；始终包含 head 的拟合尺寸，重复值拒绝。顺序固定：逐尺度 logits → 逐尺度 softmax → 在支持该像素的尺度上平均概率 → 可选精化 → argmax → 区域过滤。跨尺度不平均 logits，因为量级不同。

每个额外尺度必须复现拟合契约（尺寸派生的 `input_hw`、`grid_hw`、目标位置字段除外）：相同 checkpoint 摘要、模型、分支、读取层、norm、patch 尺寸与插值策略。cache 只存一个尺寸，因此 TTA 必须在线编码。滑窗 TTA 每尺度 4096 窗口、单图跨尺度合计 8192，均在清理输出前校验，拒绝时给出满足预算的最小 tile。

- **适用:** `predict`
- **类型/默认值/取值:** `int`；默认 `none`（不做测试时增强）。取值：逗号分隔的整数缩放系数。


### `--refine-boundaries`

- **用途:** 默认在 argmax 前启用边界精化，可用 `--refine-boundaries none` 关闭：`guided` 用原图亮度（归一化到 `[0,1]`）引导滤波每个类别概率通道，半径 `max(1, round(0.01 × 对角线))`、`eps = 1e-3`，随后 clip 到 `[0,1]`、跨类归一化并在预测 support 内取 argmax。滤波只在支持且画内的样本上归一化，因此孔洞与画框不会渗入邻近有效像素。

因为发布标签改变，区域、计数、分数、裁图与测量输入都跟随精化后的掩膜，provenance 记录 `refinement = {mode, radius_rule, eps}`。预测从不读取真值：`void_mask` 属监督输入，不影响结果。guided 需要原图像素：cache 预测必须提供 `--input-images-dir` 并校验原图，或显式使用 `--refine-boundaries none` 进行纯缓存预测。它是后验边缘先验而非新证据：在最强已记录配置上 Boundary IoU 从 `0.664` 升到 `0.710`，弱 224 run 几乎不变。

- **适用:** `predict`
- **类型/默认值/取值:** `str`; 默认 `guided`。 取值： `none | guided`。


### `--min-region-score`

- **用途:** 丢弃平均类别概率严格低于该值的同类别区域。分数是该区域像素上其所属类别的平均概率，与 `objects.csv` 的 `score` 一致。

0 表示不过滤。被丢弃区域的像素归为背景，因此 `labels/`、`objects.csv`、计数与 crops 保持一致；保留区域不变，仅重编号且不留空号。这是 argmax 之后的区域过滤，不是标定过的实例置信度；设置值写入 `run_provenance.json` 与逐图 region 诊断。被丢弃像素仍属于预测 support。

- **适用:** `predict`
- **类型/默认值/取值:** `float`; 默认 `0.5`。 取值： 有限 `0 <= value <= 1`。


### `--min-region-area-fraction`

- **用途:** 丢弃面积严格小于“该比例 × 原图画布全部像素”的区域；相等保留。

0 表示不过滤。用比例而不是绝对像素面积，因为同一取值在不同图像尺寸下含义相近。被丢弃像素与 `--min-region-score` 同样归为背景，两个阈值一同记录。

- **适用:** `predict`
- **类型/默认值/取值:** `float`; 默认 `0`（关闭）。 取值： 有限 `0 <= value <= 1`。


### `--megaregion-distance-px`

- **用途:** 按最近前景像素中心的欧氏距离跨类别融合，包含阈值边界，并允许传递合并：A 接近 B、B 接近 C 时三者归为一组。距离 2 可跨过直线上的一个背景像素；0 仅合并重叠 mask。不改数值 mask、RLE、透明度、分数或原始计数。碎片链可能将相邻虫子合并，因此不保证等于真实虫子数。

预测/评估 `per_image.csv` 在 region/candidate 计数旁新增 `megaregion_count` 和 `megaregion_distance_px`。regions JSON 记录阈值及每组 ID、成员对象 ID、原图 bbox。评估使用产物保存的距离（旧产物默认 5.0）及评估所用 connectivity，现有 count-reference 指标继续使用 region/candidate 数。指标 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类；已有指标名与数值不变，混淆矩阵仍按类别顺序。

保留候选重叠；semantic 部位按 region 裁剪，不以总数解释 specimen 数。模式记录在 provenance 中，不改变数值 mask、RLE、分数或计数。拼图仅用于查看，不能当作原图坐标掩膜或测量输入。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `float`; 默认 `5.0`。取值： 有限非负浮点数，单位为原图像素。帮助与示例中紧跟 `--save-object-crops`；即使 crop 为 none，也控制分组计数。

### 评估与报告

### `--connectivity`

- **用途:** 可选 4 或 8。predict 从最终原图 class PNG 提取同类 connected regions，改变 counts 与有分数的 region 列表，不改 PNG。evaluate 省略时沿用产品设置；override 只重算 counts，AP 仍使用保存的 scored regions。

离线重算 count 不创造概率分数；pixel metrics 和 discovery proposal connectivity 独立。

- **适用:** `predict`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `predict` 为 `int`（默认 `8`）；`evaluate` 为 `int`（默认 `none`）。


### `--counts-reference`

- **用途:** 真值 CSV 的计数列，仅用于 candidate-component 计数比较；语义内部固定为 `candidate-components`（没有单独语义选项），比较保留的已导出 candidate components，不得比较目标图片数、合并 concept mask 或未经验证的真值实例数。

在线推理提供 `--counts-reference` 会自动启用持久化 candidate-component 导出并需要配对真值数据。离线 `--predictions` 评价不能修改输入产品：除非已有产品 manifest 声明 component 导出且所有行校验通过，否则在输出激活前拒绝；真值数据必须包含该计数列。

- **适用:** `discover`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `str`；默认 `none`。
- **约束/影响:** `--connectivity` 只控制组件划分，不改变匹配或概念 mask。计数声明以语义 `candidate-components` 写入 manifest/报告；任何其他声明都拒绝。


### `--boundary-tolerance-px`

- **用途:** 原图像素单位的正整数边界匹配容差，用于 `boundary_precision`/`recall`/`f1` 与 `per_image_boundaries.csv`；省略时每张图取 max(1, floor(0.0025 × 对角线 + 0.5))。这是严格局部诊断，与 COCO 实例匹配 IoU 阈值无关。

自动值随每图对角线变化；显式值为所有图固定相同像素距离。该容差与 Boundary IoU 无关，后者固定使用自身 2% 对角线的带宽（见指标说明）。

- **适用:** `discover`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `int`; 默认 `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5))。

### 运行时与可复现性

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


### `--seed`

- **用途:** 非负整数随机种子，用于训练排序与逐图增广；discovery 的 dense solver 使用确定的朝向与 tie 规则。相同 seed 不承诺不同数值后端的特征向量逐位一致。

head 用运行 seed 初始化；resume 恢复保存 RNG 状态。

- **适用:** `discover`, `train`, `regions`
- **类型/默认值/取值:** `int`; 默认 `42`。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `predict`, `train`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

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


### `--resume`

- **用途:** 训练：从匹配快照路径继续可恢复的语义拟合。预测：在 `--out-dir` 中使用已认证恢复状态继续同一请求。不能与 `--overwrite` 同用，且只允许单个活动写入者。

`segment` 预测从已验证状态续跑；训练从可恢复快照续跑。恢复过程不会把未完成运行报告为完成。

- **适用:** `train`, `predict`
- **类型/默认值/取值:** `Path`（`train`，默认 `none`）；`bool`（`predict`，默认 `false`）。
- **约束/影响:** 训练在输出变更前校验快照身份与匹配输入/设置；预测在复用前校验请求/来源/条件身份未变，拒绝变化或外来状态，并只复用已认证完成行。`--resume` 不能与 `--overwrite` 同时使用。


### `--save-object-crops`

- **用途:** 必须显式传值：`--save-object-crops separate` 为每个 discovery candidate、semantic region 或 region cluster 连通组件独立保存 tight RGBA PNG；`--save-object-crops sheet` 按原图相对位置合并全部 region 并取联合紧边界；`--save-object-crops megacrops --megaregion-distance-px 5` 对每个距离分组分别这样导出。省略或 none 不导出，旧的裸参数写法会报错。所有启用模式均需要原始 RGB；缓存模式必须配 --input-images-dir 并通过图像 hash 校验。

sheet 与 megacrops 保留原图相对位置、RGB 原始像素和 mask 并集透明度，不重新排列、不缩放、不填缝、不加文字。一个 region 保持原裁剪，没有 region 时不生成图片。`group/a.jpg` 的 sheet 为 `crops/group/a.png`，megacrops 为 `crops/group/a-megaregion-0001.png` 等，separate 仍为 `crops/group/a-<object_id>.png`。合并导出条目保留原图偏移，`sheet_bbox_xywh` 表示对象在合并裁剪中的位置；megacrops 还记录 `megaregion_id`。objects.csv 保留原图偏移和共享裁剪路径。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | separate | sheet | megacrops`。


### `--save-masked-image`

- **用途:** `none` 不保存该导出；`black` 保留原 RGB 背景，将有 support 的预测前景涂成纯黑；`binary` 显示白前景、黑背景，无需原 RGB；`color` 在黑色画布上用确定性类别颜色绘制每个 class 或 region cluster，背景标签 0 保持黑色，且无需原 RGB。无 support 区域以灰色棋盘标记。

直接指定取值，如 `--save-masked-image color`。检查图不能替代评价必需的 class PNG 与 support；只有 `black` 需要原 RGB 并在缓存模式下核验图像身份，`binary` 与 `color` 仅凭缓存 mask 即可生成。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | black | binary | color`。


### `--save-overlay`

- **用途:** `none` 不保存 overlay；`color` 在原 RGB 上绘制类别彩色边界与对象 ID；`color-fill` 额外叠加 alpha 0.45 的半透明类别颜色填充，并绘制轮廓与 ID；`monochrome` 保留原 RGB 背景，绘制黑色边界、白色外线和黑白对象标记。

直接指定取值，如 `--save-overlay color-fill`。所有非 `none` 模式都需要原 RGB；缓存来源必须提供 `--input-images-dir` 且图像字节身份一致。数值计算用 class PNG/support，overlay 不是校准概率。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | color | color-fill | monochrome`。


### `--output-bbox-format`

- **用途:** 可选 xywh、xyxy；仅改变 objects.csv 中的 bbox 列。内部区域 RLE、面积及 COCO 相关框保持产品约定，不改变 mask 或模型。

xywh 写起点与宽高；xyxy 写半开源坐标边界。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `xywh`。 取值： `xywh | xyxy`。


### `--coco-representation`

- **用途:** 为 semantic predict、discover 预测运行与 regions 提供附加 COCO instances 导出：`merged` | `components` | `both`（默认）。`both` 写出独立 `coco_instances.merged.json` 与 `coco_instances.components.json`；默认文件使用压缩 RLE 掩码并保留任务扩展身份。`--coco-mask-format` 正交控制可选 polygon 兼容文件。

manifest 增加带摘要的 `coco_exports` 路径、哈希与计数；没有该键的历史产物仍可读。离线评价叶显式传值会被拒绝。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `both`。取值: `merged | components | both`。


### `--coco-mask-format`

- **用途:** 所选导出的 COCO 掩码编码：`rle`（默认，无损压缩 RLE）、`polygon`（仅兼容 polygon 列表）或 `both`（分开的 RLE 与 polygon 文件）。默认 `rle` 保持现有 `coco_instances.<representation>.json` 不变；polygon 文件为 `coco_instances.<representation>.polygon.json`，manifest 导出键为 `<representation>.polygon`。

polygon 转换在 `[0, width] x [0, height]` 内追踪确定性的整数像素边界闭环，保留任务扩展身份与分数，并验证栅格化对填充后掩码的往返一致性。由于 COCO polygon 列表无法表达孔洞，内部孔洞会被确定性填平：发生填充的 annotation 带 `polygon_fidelity="holes_filled"` 与 `filled_hole_pixels` 扩展，bbox/area 按填充后 polygon 重算；polygon 文件 info 与 manifest 记录 `polygon_fidelity="exact_or_holes_filled"`、`hole_annotation_count` 与 `filled_hole_pixels`。同一 polygon 文件中所有 annotation 始终为 polygon 列表，绝不与 RLE 混合；分开的 RLE 文件保持精确且权威。polygon COCO JSON 不是 LabelMe 原生格式，仍需 COCO→LabelMe 转换。离线评价叶拒绝显式传值。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `rle`。取值: `rle | polygon | both`。


## 输入

- **训练与验证选择：** 两个 CSV 都需要 `image`（相对 `--input-images-dir`），行必须按 key、路径和内容不重叠；声明的 group 也必须不重叠。类别名来自所选 COCO 类别。
- **真值：** 自动读取 `annotation_status=complete`；否则只有在确认没有缺失所选类别标注后才传 `--assume-annotations-complete`。`confirmed_empty=true` 声明空行；`void_mask` 指向相对 CSV 的 8-bit 单通道 PNG，值只能是 0/255。Crowd 与 void 像素被忽略。
- **增广与长尾：** 增广是可选实验性功能；缓存/spatial 来源拒绝无法复现的 RGB 增广。长尾选择与 `--boundary-weight` 是显式训练控制，不是默认值。
- **融合：** feature fusion 支持 `single-stage`（一次性聚合各层）、`same-grid`（在原始 patch 网格上渐进融合）和 `multi-scale`（在有界尺度上渐进融合）；聚合方式在其兼容模式下支持 `per-layer`、`mean`、`concat` 或 `weighted-sum`（`weighted-sum` 用于多源 single-stage，单源 single-stage 与 same-grid/multi-scale 要求 `per-layer`）。`same-grid`、`multi-scale` 与 `weighted-sum` 是非线性可训练融合路径，不是冻结原始特征的固定线性 probe；拟合融合状态随任务 head 一起保存和选择。
- **模型与来源：** `--head` 恢复拟合的 branch、selector、融合配方、norm 与网络尺寸。需要恰好一个 `--checkpoint` 或 `--spatial-input`；缓存预测只支持整图推理。
- **目标选择：** `--input-data` 选择带 `image` 列的行；图片键必须与缓存/产品键精确匹配。`--categories` 在预测后把完整保存类别 schema 过滤为精确名称而不重编号通道。
- **推理控制：** `--inference-mode sliding` 使用 `--tile-size`/`--tile-overlap` 进行源空间 tiling；`--tta-scales` 平均逐尺度 softmax 概率；`--refine-boundaries guided` 运行 RGB-luma guided filter，因此需要原始 RGB 像素。
- **区域过滤与导出：** `--min-region-score` 与 `--min-region-area-fraction` 丢弃低置信度/过小同类别区域并将被拒像素变为背景，使 mask、区域、计数与 crop 保持一致。`--save-object-crops`、`--save-masked-image` 与 `--save-overlay` 需要已验证 RGB；COCO 导出是附加视图。
- **已保存预测产品：** `--predictions` 必须是带 manifest、无损 mask、support、RLE 与摘要的最终预测目录；中断或内部矛盾的编辑产品被拒绝，不会当作完整产品接受。
- **真值选择：** `--truth-data` 选择带 `image` 的精确评价行；`--coco-instances` 提供 COCO mask。自动读取 `annotation_status=complete`，否则提供 `--assume-annotations-complete`；`confirmed_empty=true` 声明空行，`void_mask` 标记忽略像素。
- **范围：** `--categories` 选择报告类别/前景平均，同时仍加载完整 schema 真值；per-class 报告包含背景加所选前景行。未知名称在清理前拒绝，重复名称按保存 schema 顺序解析。
- **Connectivity 与计数：** `--connectivity 4|8` 只改组件划分与计数报告，不改原始打分区域/AP。`--counts-reference` 要求固定 `candidate-components` 语义以及已加载产品中导出的组件。


## 输出

- 在 `--out-dir` 拟合并写出 head/fusion 状态、class map、可恢复最新/周期快照（`head_latest.pth`、`save-every-epochs`）以及 `prediction_manifest.json`/运行日志。
- `--resume` 继续同一请求，校验特征/void/设置/当前格式身份变化，并在目标 epoch 无更新地重新发布最佳权重；不完整缓存需要重新提取。
- 训练日志分别报告 `encoder_device` 与 `head_device`；线性 head 在 CPU 训练，spatial 缓存不运行 encoder。
- 原地续训在日志外追加进度；不兼容输出在清理前拒绝。失败或中断工作显式留在 `retry.csv`/恢复状态中；训练产品暴露 `segment-head`/`segment-training-snapshot` 与 `semantic_fusion_binding` 身份。
- 在 `--out-dir` 发布最终化任务自有预测产品，包含无损类别 PNG、显式 support、带分数 RLE 区域、`prediction_manifest.json`、provenance 与完成元数据。
- 使用 `--categories Head` 时，未选标签在发布预测输出中成为背景，同时保留完整 class map 与 support；provenance 记录保留名称与过滤范围。
- 预测 journal 记录 `semantic_fusion_binding = {feature, recipe}`；冲突、旧或改变的绑定在激活前拒绝并提示使用新输出目录。
- RGB 检查导出（`masked/`、`overlay/`、`crops/`）只是显式视图；二进制 mask 不需要 RGB，crop 模式需要已验证 RGB。
- 在 `--out-dir` 写入 `summary.json`、`metrics.csv`、逐图与边界表、逐对象覆盖、请求时的 COCO/混淆/per-class 报告，以及与预测 manifest 绑定的 provenance。
- 按类别和图片报告像素 IoU/Dice、Boundary IoU（对角线 2% 内带）、HD95 表面距离与 false-negative/false-positive 拆分，并给出计数类型与空图语义。
- 缺少 support 或真值行会产生显式不完整报告且不提供完整汇总指标；失败留下部分运行，绝不报告完整 receipt。
- 输出评价目录必须与输入产品分离；`--overwrite` 不允许把评价写入输入产品内部。


## 说明

- 特征解析支持完整 `--feature-layers` 或互斥的 `--feature-layer-preset last|last4|distributed4`。特征融合支持 `single-stage`、`same-grid` 与 `multi-scale` 及其兼容聚合方式（`per-layer`、`mean`、`concat` 或 `weighted-sum`）；非线性融合路径随任务 head 训练并保存，不是冻结原始特征的固定线性 probe。
- 当前分割 artifact 使用单一未编号的 `segment-head` 与 `segment-training-snapshot` 结构，携带有序 source/fusion 状态（`semantic_fusion_binding`）并拒绝不兼容的 `whole-specimen-pad` 绑定；历史编号 head/snapshot 被拒绝并提示 retrain/restart。更改 feature 或 head 版本需要重新训练（retrain with the current version）并重新提取不兼容缓存。
- 不隐含标定/阈值迁移等非线性操作；比较运行前先查看指标指南。
- 更改 feature recipe 或类别集合时使用新输出目录；`--overwrite` 不能与原地续训同用。
- Head 最终因子基于原始 patch grid；decoder 因子 2x/4x 与 fusion 输出缩放到线性 grid，不会意外二次放大。
- 使用缓存时提供已验证的 `--input-images-dir` 或显式选择 `--refine-boundaries none`；guided refinement 需要原始像素。
- 只有显式 `--head-arch linear` 作为线性 head 运行；保存的 decoder head 绝不被重新解释为线性 head。保存的 `same-grid`、`multi-scale` 或 `weighted-sum` 配方属于非线性可训练融合，会作为拟合状态恢复，而不是当作冻结原始特征的固定线性 probe。
- 不要声称生成了未请求的可选输出或把编辑过的 mask 与旧 RLE 分数组合；更改输入或配方时使用新输出目录。
- 正式检测 AP 默认保留 `maxDets=1,10,100` 以保持报告可比；候选组件计数仍与实例计数、目标图片计数分开。
- `--categories` 过滤报告类别/前景平均但不重训也不重编号；Head 预测成另一类别仍计为 false positive，Head 真值预测成另一类别计为 false negative。
- 不完整标注行是 unknown 而非确认负例；只有显式 partial/unknown 规则适用于对应局部场景，semantic 真值仍要求完整所选类别监督。
- 评价指标是软件暴露的测量；不隐含阈值迁移或非线性标定。
