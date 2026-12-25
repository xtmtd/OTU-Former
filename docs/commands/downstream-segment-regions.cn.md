# otuformer downstream segment regions

[English](downstream-segment-regions.md) | [中文](downstream-segment-regions.cn.md)

## 目的

聚类冻结 patch 描述子或 Part-DINO 风格区域，拟合/复用跨图 prototype，并离线评价已保存区域产品。聚类是区域组，不是已验证解剖部件；输出为原图坐标无损 mask 与带分数区域，并带显式 support 与 provenance。

## 示例

```sh
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --out-dir regions-full
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --method part-dino --k 8 --foreground-source alpha --out-dir regions-parts
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --foreground-source coco_truth --coco-foreground masks.json --foreground-categories Head --k 8 --out-dir parts-coco
otuformer downstream segment regions --spatial-input cache --method patch --k 4 --foreground-source full_image --reference-data reference.csv --n-reference 6000 --out-dir regions-fit
otuformer downstream segment regions --spatial-input cache --prototypes regions-fit/prototypes.npz --foreground-source full_image --out-dir regions-reuse
otuformer downstream segment regions --predictions regions-fit --truth-data test.csv --coco-instances parts.json --categories Head --assume-annotations-complete --out-dir regions-eval
```

请将类别名与路径替换为完整真值数据中的值。离线评价使用 `--predictions`，不加载模型。

## 参数

### 输入与标识

### `--input-data`

- **用途:** 含 image 列的预测选择 CSV；路径规则与原图根目录或缓存索引一致。discover 若省略且存在 truth-data，则只预测 truth 清单；没有 truth 时使用整个来源。predict 省略时使用整个来源。

预测清单可大于 truth 清单，但评价只用明确 truth 行，不静默缩小分母。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--reference-data`

- **用途:** 面向人的参考 CSV（每行一个参考），在内存中规范化为已冻结的 manifest 身份，无需手写 JSON。与 `--reference-manifest` 互斥；在线推理必须且只能提供一个参考来源，离线评价两者都拒绝。

`--foreground-source` 选择 annotation support（行内 mask/box/point 列或 `--coco-instances` 注释解析）、RGBA alpha，或显式 full-image；普通 RGB 且无标注数据绝不会静默变成 full-image。

- **适用:** `regions`, `exemplar`
- **格式/最少字段:** CSV 必须有 `image`（相对 `--input-images-dir`）；可选 `id`、`annotation_id`、`species`；行内 support 为相对 CSV 的 `mask`、COCO xywh 的 `box_x`/`box_y`/`box_w`/`box_h`、`point_x`/`point_y`。未知列、重复键/非空 annotation ID、部分 support 列族、不安全路径和尺寸不匹配都拒绝。
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** `--categories` 必须恰好给出一个 concept。CSV 原始字节/路径/来源类型和规范化 manifest 摘要都会在 preflight 前进入请求/恢复绑定；CSV 字节或路径改变会拒绝复用。即使 `id` 是别名，参考/目标/校准重叠检查也包含 CSV 图片路径。


### `--n-reference`

- **用途:** 跨图拟合要采样的参考图像绝对数量，可少于请求但不超过可用行；请求与实际数量、seed、选择 key、图像摘要和前景身份记录于 `prototypes.npz` 元数据与 provenance。

显式使用需要 `--reference-data`；离线评价中非激活。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `6000`：正整数。


### `--prototypes`

- **用途:** 显式加载保存的 `prototypes.npz` 用于查询分配；绝不从输出目录自动复用。省略的 method、K、区域参数、特征选择器、归一化、尺寸与固定融合配方从产物元数据继承，显式冲突在输出前失败。

特征身份比较允许仅来源性 `mode` 与 `product_id` 差异；数值身份、精确 single-stage 聚合配方、输出宽度、区域分辨率、区域参数与前景策略必须一致。

- **适用:** `regions`
- **类型/默认值/取值:** `Path`; 默认 `none`


### `--predictions`

- **用途:** 已 finalized 的预测产品根目录。discover/semantic evaluate 在支持时接受 finalized partial 产品；regions 离线评价要求完整 region 预测产品并拒绝 partial 产品。discover 离线模式用它替代 checkpoint/cache，必须另外给 truth-data 与 coco-instances。evaluate 必须提供它。输出目录不得位于输入产品内。

联合 discovery 指向 <run>/predictions，独立 discovery 指向 run 根目录；内容矛盾的编辑产品被拒绝。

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


### `--feature-norm`

- **用途:** 可选 backbone 或 none。backbone 对 block 描述子应用 checkpoint 的 final norm；attention K 不应用 final norm。predict 省略时继承 head 的设置。

norm 属于拟合数值契约，不是显示选项。

- **适用:** `discover`, `train`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `backbone`。 取值： `backbone | none`。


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

### 区域发现

### `--method`

- **用途:** 区域发现方法：`patch` 对冻结空间 patch 描述子聚类；`part-dino` 生成仅结构 RAMP/watershed 区域并池化冻结描述子。

使用 `--prototypes` 时，省略的 method 继承产物，显式冲突在输出前拒绝。全图 patch 聚类仅属探索，不是目标发现；发现的 cluster 不是解剖部位标签。

- **适用:** `regions`
- **类型/默认值/取值:** `str`; 默认 `patch`。取值: `patch | part-dino`。


### `--k`

- **用途:** 发现的 cluster 数；固定的便捷默认值，可覆盖但绝不从真值推断。

使用 `--prototypes` 时，省略值继承保存产物，显式冲突会被拒绝。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `8`：正整数。

### 前景

### `--foreground-source`

- **用途:** 选择参考前景 support 的生成方式：`annotation` 使用 CSV/manifest 标注 support 或 COCO 解析；`alpha` 使用 RGBA alpha 通道并复用 regions 的共享 alpha 前景语义；`full-image` 将包含背景的整图作为参考 support，仍输出正常像素 mask/派生框，单独报告且绝不冒充 mask。

`auto`（默认）在存在任意 CSV support 数据、非空 `annotation_id` 或显式 `--support-type` 时解析为 annotation，绝不对已提供、部分或歧义标注数据回退 alpha。没有这些输入时，有效非空 RGBA alpha 解析为 `alpha`；普通 RGB 且无 support 会拒绝并要求显式 `full-image`（绝不猜测背景）。manifest 的 `auto` 必须匹配唯一校准条件；解析后的值被持久化，绝不持久化 `auto`。

- **适用:** `regions`, `exemplar`
- **类型/默认值/取值:** `str`；默认 `alpha`。取值：`alpha | coco_truth | full_image | full-image`。
- **约束/影响:** `--support-type` 只允许用于 `foreground_source=annotation`。显式 `alpha`/`full-image` 要求 CSV support 列全空并拒绝任何 support 数据；alpha 需要非空 RGBA 前景（无效 alpha 遵循多参考移除规则）；full-image 没有几何无效 support。annotation 且无行内 support 进行 COCO 解析时必须显式给出 `--support-type mask|box`（point 仅 CSV）和 `--coco-instances`。


### `--coco-foreground`

- **用途:** 为 `--foreground-source coco_truth` 提供原坐标前景掩码的 COCO instances JSON。所选类别名过滤非 crowd 实例并集；crowd 与 ignore 区域永不成为前景。

前景来源及其摘要/类别证据记录为 oracle provenance；其他前景来源中非激活，并与评价真值 `--coco-instances` 分离：foreground COCO 仅提供模型输入掩码，truth COCO 提供评价监督以及完整性/void 规则。

- **适用:** `regions`
- **类型/默认值/取值:** `Path`; 默认 `none`


### `--foreground-categories`

- **用途:** `--foreground-source coco_truth` 使用的可重复精确 COCO 类别名；省略使用全部有名字类别。未知名称在输出前失败。

类别按精确名称匹配并记录于前景身份；不应用隐式类别映射或 ignore 协议。

- **适用:** `regions`
- **类型/默认值/取值:** `str`; 可重复; 默认 `none`：全部有名字类别。

### 区域生成

### `--region-resolution`

- **用途:** 仅用于 Part-DINO（patch 聚类会记录该参数，但始终按 model-view 坐标投影 patch）。Part-DINO 风格区域的工作分辨率：`model-view` 使用记录的模型视图 trace view；`original` 使用原始画布。original 分辨率默认使用 `--ramp-width 5`、`--watershed-min-distance 2` 与 `--min-region-area 10`，除非显式提供像素参数。

使用 `--prototypes` 时，省略分辨率继承产物，显式冲突在输出前失败。类别区域标签按最近邻投影，不做插值。

- **适用:** `regions`
- **类型/默认值/取值:** `str`; 默认 `model-view`。取值: `model-view | original`。


### `--ramp-width`

- **用途:** 仅用于 Part-DINO（patch 聚类中不生效）。工作像素中的 RAMP 一维最大/最小值滤波宽度（参考默认 5）。像素参数为工作分辨率字面像素，绝不静默缩放；original 分辨率拟合省略时使用默认值。

使用 `--prototypes` 时，省略值继承保存产物。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `5`：正整数。


### `--watershed-min-distance`

- **用途:** 仅用于 Part-DINO（patch 聚类中不生效）。工作像素中确定性前景 watershed 种子的最小 Chebyshev 间距（参考默认 2），并采用参考的边界排除与平坦盆地处理。

本项目自有的仅前景 priority-flood watershed 使用 entry-time FIFO plateau tie 与单调水位。使用 `--prototypes` 时省略值继承保存产物。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `2`：非负整数。


### `--min-region-area`

- **用途:** 仅用于 Part-DINO（patch 聚类中不生效）。小于该工作像素数的区域被迭代吸收到相邻区域（按归一化像素未归一化面积加权均值的最近欧氏距离），无相邻区域则移除；0 禁用吸收。

999 区域上限仅在拟合 prototype 阶段生效；查询分配直接使用未设上限的吸收后区域。使用 `--prototypes` 时省略值继承保存产物。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `10`：非负整数。


### `--megaregion-distance-px`

- **用途:** 按最近前景像素中心的欧氏距离跨类别融合，包含阈值边界，并允许传递合并：A 接近 B、B 接近 C 时三者归为一组。距离 2 可跨过直线上的一个背景像素；0 仅合并重叠 mask。不改数值 mask、RLE、透明度、分数或原始计数。碎片链可能将相邻虫子合并，因此不保证等于真实虫子数。

预测/评估 `per_image.csv` 在 region/candidate 计数旁新增 `megaregion_count` 和 `megaregion_distance_px`。regions JSON 记录阈值及每组 ID、成员对象 ID、原图 bbox。评估使用产物保存的距离（旧产物默认 5.0）及评估所用 connectivity，现有 count-reference 指标继续使用 region/candidate 数。指标 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类；已有指标名与数值不变，混淆矩阵仍按类别顺序。

保留候选重叠；semantic 部位按 region 裁剪，不以总数解释 specimen 数。模式记录在 provenance 中，不改变数值 mask、RLE、分数或计数。拼图仅用于查看，不能当作原图坐标掩膜或测量输入。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `float`; 默认 `5.0`。取值： 有限非负浮点数，单位为原图像素。帮助与示例中紧跟 `--save-object-crops`；即使 crop 为 none，也控制分组计数。

### 评估与报告

### `--truth-data`

- **用途:** 含 image 列的显式真值清单。discover 提供它就启用联合评价；离线 discover 和 semantic evaluate 必需。完整性声明、COCO 关联及 void 规则与训练一致。

缺少成功预测会产生 incomplete/exit 1，不发布缩小子集聚合。

- **适用:** `discover`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。


### `--coco-instances`

- **用途:** COCO instances JSON，具有两种角色：当行内 support 为空时为 `--reference-data --foreground-source annotation` 解析参考 mask/box 注释，以及配合 `--truth-data` 提供目标真值 mask。它位于 Input data 面板，排在任务/评价选项之前。

参考查找将规范化相对 CSV `image` 键与 COCO `images.file_name` 精确匹配（重复规范化 COCO 图片条目拒绝，不做 basename 回退），要求单个 `--categories` 提供唯一 concept 类别，并使用提供的 `annotation_id`（规范十进制整数字符串按数值比较，否则精确字符串）或要求该图片恰好有一个 concept 注释（零个/多个都拒绝）。行内 CSV support 逐行优先；COCO segmentation 提供 mask，COCO `bbox`（xywh）提供 box，COCO keypoints 不支持。仅为 truth 提供 COCO 不会强制参考 annotation 解析。

- **适用:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`；默认 `none`。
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

### 运行时与可复现性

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

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `regions`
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

- **用途:** 在 `--out-dir` 中利用已认证恢复状态继续同一请求；与 `--overwrite` 不兼容，且只允许一个写者。

`segment` 预测/评价从已校验状态恢复；训练从可恢复快照恢复。恢复绝不把未完成运行报告为 complete。

- **适用:** `regions`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** 复用前校验请求/来源/条件身份不变，在输出激活前拒绝改变或外来状态，并只复用已认证的完成行。`--resume` 与 `--overwrite` 不兼容。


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

- **图片：** checkpoint 运行需要 `--input-images-dir`；alpha 前景需要原始 RGBA 像素，缓存-only spatial 输入会被拒绝。
- **参考数据：** `--reference-data` 选择跨图 prototype 拟合行；预测行保持分离，任何重叠都会记录为 in-reference，而非独立 held-out 泛化。
- **前景：** `--foreground-source` 选择 `alpha`（默认 RGBA）、`coco_truth`（`--coco-foreground` 及可选 `--foreground-categories`）或 `full_image`/`full-image`（仅 patch 方法）。
- **真值与已保存产品：** `--truth-data` 与 `--coco-instances` 提供评价真值；离线 `--predictions` 只接受最终 region 产品。

## 输出

- **Regions：** 为每张选中图片写入原图坐标 mask、support、带分数区域 RLE 与区域元数据。
- **Prototype 拟合：** `--reference-data` 写入含 reference key、摘要与拟合元数据的 `prototypes.npz`；复用必须显式传 `--prototypes`，绝不自动复用输出目录。
- **评价：** 固定 summary/metrics/逐图/边界/覆盖报告及 provenance；失败留下显式不完整运行。
- **导出：** 可选 RGB/COCO/crop 导出是最终 region 产品的附加视图。

## 说明

- Part-DINO 拒绝 `full-image`/`full_image` 前景，需要 alpha、COCO truth 或 spatial 来源；patch 聚类接受所有支持的前景来源。
- `--watershed-min-distance` 与 `--min-region-area` 只影响 Part-DINO 后处理；省略 prototype 值时继承已保存 artifact。
- 区域聚类是组身份，不是解剖同源断言或实例分割。
- 更改 foreground、method、`k` 或 prototype 输入需要新输出目录；`--resume` 不能与 `--overwrite` 同用。
