# otuformer downstream segment exemplar

[English](downstream-segment-exemplar.md) | [中文](downstream-segment-exemplar.cn.md)

## 目的

使用一个冻结 checkpoint 或完成的 spatial 产品与显式参考输入，在目标图片中匹配参考概念。这是冻结特征推理研究：mask 使用原图坐标，空的最终 mask 报告 `not_found` 且使用完整 support，官方 prototype averaging 与单独标识的 score-fusion 扩展保持分离。

### 快速开始

```sh
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --input-data targets.csv --out-dir matching
```

`refs.csv` 是人类可读 CSV（每行一个参考）。例如一行 RGBA cutout 或显式 mask 参考：

```csv
id,image,mask
ref1,refs/ref1.png,masks/ref1.png
```

`--reference-data` 与 `--reference-manifest` 互斥；`--categories` 为 `--reference-data` 指定唯一 concept。CSV/COCO/alpha/full-image 规则见输入部分。高级冻结 manifest、去偏校准、多条件和 held-out-species 流程放在基础示例之后。

## 示例

```sh
# 基础 CSV 目标匹配（目标由 --input-data 选择；参考来自 refs.csv）
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --input-data targets.csv --out-dir matching
# RGBA cutout 参考自动解析 alpha；普通 RGB 需要显式 full-image
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --categories Head --reference-data refs.csv --foreground-source alpha --out-dir exemplar-alpha
# 行内 CSV support 为空时可由 COCO 注释解析参考 mask/box
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --coco-instances parts.json --support-type mask --out-dir exemplar-coco
# 离线评价读取最终 exemplar 产品，不加载模型
otuformer downstream segment exemplar --predictions matching --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir matching-eval
```

高级/可复现示例（可选，不是快速开始必需）：

```sh
# 冻结机器 manifest、去偏视图、显式 basis artifact 与共享校准输入
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --reference-manifest references.json --support-type mask --feature-view debiased --basis-artifact basis.npz --calibration-data cal.csv --calibration-coco-instances parts.json --out-dir exemplar-debiased
# One-shot 报告拆分每个参考并给出宏平均/诊断分布
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --reference-manifest references.json --support-type box --reference-mode one-shot --out-dir exemplar-oneshot
```

Exemplar 匹配是冻结特征推理，不是训练检测器或实例分割器。声明条件与官方/扩展方法保持分离；`not_found` 发布完整图片 support 和空前景 mask。

## 参数

### 输入与标识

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


### `--reference-data`

- **用途:** 面向人的参考 CSV（每行一个参考），在内存中规范化为已冻结的 manifest 身份，无需手写 JSON。与 `--reference-manifest` 互斥；在线推理必须且只能提供一个参考来源，离线评价两者都拒绝。

`--foreground-source` 选择 annotation support（行内 mask/box/point 列或 `--coco-instances` 注释解析）、RGBA alpha，或显式 full-image；普通 RGB 且无标注数据绝不会静默变成 full-image。

- **适用:** `regions`, `exemplar`
- **格式/最少字段:** CSV 必须有 `image`（相对 `--input-images-dir`）；可选 `id`、`annotation_id`、`species`；行内 support 为相对 CSV 的 `mask`、COCO xywh 的 `box_x`/`box_y`/`box_w`/`box_h`、`point_x`/`point_y`。`label` 等额外元数据列会被忽略；重复键/非空 annotation ID、部分 support 列族、不安全路径和尺寸不匹配都拒绝。
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 提供 `--categories` 时它是唯一 concept；省略时从 `--coco-instances` 的唯一类别推断，若存在多个类别则必须提供。CSV 原始字节/路径/来源类型和规范化 manifest 摘要都会在 preflight 前进入请求/恢复绑定；CSV 字节或路径改变会拒绝复用。即使 `id` 是别名，参考/目标/校准重叠检查也包含 CSV 图片路径。


### `--reference-manifest`

- **用途:** 高级的冻结 `otuformer.exemplar.references.v1` JSON manifest，用于机器流程和可复现多条件实验；与 `--reference-data` 互斥，只有不提供 CSV 的在线推理才必需，离线评价拒绝。

缺少 `foreground_source` 的旧 annotation manifest 仍以 annotation 默认值兼容。参考 `annotation_id` 可选，纯图片/alpha/full-image 参考不会伪造该字段；非空重复拒绝，唯一 `image_key` 标识每个参考。非 annotation 条件参考可省略 support 字段；混合 manifest 为 annotation 条件保留 support 字段，alpha/full-image 忽略它们。

- **适用:** `exemplar`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 严格校验 schema/路径：相对路径规范化且禁止符号链接/越界，图片尺寸必须匹配，校准条件集合必须完整有序。manifest 的 `auto` 必须存在唯一匹配条件；旧 manifest 默认 annotation，有歧义时必须显式 `--foreground-source`。


### `--foreground-source`

- **用途:** 选择参考前景 support 的生成方式：`annotation` 使用 CSV/manifest 标注 support 或 COCO 解析；`alpha` 使用 RGBA alpha 通道并复用 regions 的共享 alpha 前景语义；`full-image` 将包含背景的整图作为参考 support，仍输出正常像素 mask/派生框，单独报告且绝不冒充 mask。

`auto`（默认）在存在任意 CSV support 数据、非空 `annotation_id` 或显式 `--support-type` 时解析为 annotation，绝不对已提供、部分或歧义标注数据回退 alpha。没有这些输入时，有效非空 RGBA alpha 解析为 `alpha`；否则普通 RGB 会从匹配的 `--coco-instances` 参考注释解析 annotation（有 segmentation 用 mask，否则用 box）。普通 RGB 且无 support/COCO 匹配才拒绝并要求显式 `full-image`（绝不猜测背景）。manifest 的 `auto` 必须匹配唯一校准条件；解析后的值被持久化，绝不持久化 `auto`。

- **适用:** `regions`, `exemplar`
- **类型/默认值/取值:** `str`；默认 `auto`。取值：`auto | annotation | alpha | full-image`。
- **约束/影响:** `--support-type` 只允许用于 `foreground_source=annotation`。显式 `alpha`/`full-image` 要求 CSV support 列全空并拒绝任何 support 数据；alpha 需要非空 RGBA 前景（无效 alpha 遵循多参考移除规则）；full-image 没有几何无效 support。annotation 且无行内 support 时，`--coco-instances` 会在存在 segmentation 时默认解析 mask，否则解析 box；仍可显式传 `--support-type mask|box`（point 仅 CSV）。


### `--coco-instances`

- **用途:** COCO instances JSON，具有两种角色：当行内 support 为空时为 `--reference-data --foreground-source annotation` 解析参考 mask/box 注释，以及配合 `--truth-data` 提供目标真值 mask。它位于 Input data 面板，排在任务/评价选项之前。

参考查找将规范化相对 CSV `image` 键与 COCO `images.file_name` 精确匹配（重复规范化 COCO 图片条目拒绝，不做 basename 回退），使用单个 `--categories` 或在 COCO 只有一个类别时推断它，并按提供的 `annotation_id`（规范十进制整数字符串按数值比较，否则精确字符串）或要求该图片恰好有一个 concept 注释（零个/多个都拒绝）选择。行内 CSV support 逐行优先；COCO segmentation 提供 mask，COCO `bbox`（xywh）提供 box，COCO keypoints 不支持。auto 前景来源且无行内 support/annotation selector 时，匹配的 COCO 参考注释默认解析为 annotation support。

- **适用:** `discover`, `train`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `Path`；默认 `none`。
- **约束/影响:** 配对评价时必须与 `--truth-data` 一起提供；没有 truth 时只允许用于解析参考 annotation support。参考/目标/校准角色重叠仍拒绝。COCO 结构错误在输出激活前拒绝。


### `--truth-data`

- **用途:** 含 image 列的显式真值清单。discover 提供它就启用联合评价；离线 discover 和 semantic evaluate 必需。完整性声明、COCO 关联及 void 规则与训练一致。

缺少成功预测会产生 incomplete/exit 1，不发布缩小子集聚合。

- **适用:** `discover`, `evaluate`, `regions`, `exemplar`
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。


### `--categories`

- **用途:** `--reference-data` 的精确 concept 类别名。提供时必须恰好包含一个名称；省略时会自动从 `--coco-instances` 的唯一类别推断，COCO 存在多个类别时必须提供该参数。

Exemplar 评价中 `--categories` 选择报告类别；提供时必须匹配 exemplar 产品 concept；名称按保存的 class/provenance 顺序记录且不重编号。

- **适用:** `exemplar`
- **类型/默认值/取值:** `str`；可重复；默认 `none`。省略：`--reference-data` 从唯一 COCO 类别推断（离线评价则使用全部已保存类别）。
- **约束/影响:** 未知名称在清理输出前拒绝；`--reference-data` concept 绑定不接受多个名称。所选名称写入 manifest/provenance；选择子集不会减少 encoder 计算。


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


### `--basis-artifact`

- **目的：** 仅用于空间输入去偏推理的兼容 `otuformer.exemplar.positional-basis.v1` NPZ；检查点去偏推理自行构建基，原始推理拒绝基相关选项。

- **适用于：** `exemplar` 空间输入去偏推理。

- **类型/默认值/取值:** `Path`；默认 `none`。

### 示例

### `--support-type`

- **用途:** annotation 参考 support 类型：`mask` 使用二进制 mask 路径，`box` 使用 COCO-xywh CSV 列或 COCO `bbox` 转换为连续原图坐标 `box_xyxy`，`point` 使用原图坐标 `point_xy` 种子 token（仅 CSV）。

CSV annotation 数据可在只存在一个 support 列族时省略此参数；多个列族会造成歧义，除非显式选择。没有 CSV annotation 数据而由 COCO 注释解析参考时，省略本参数会在存在 segmentation 时默认 mask，否则默认 box；仍可显式传 `mask` 或 `box` 覆盖。alpha/full-image 来源拒绝该参数。

- **适用:** `exemplar`
- **类型/默认值/取值:** `str`；默认 `none`。取值：`mask | box | point`。
- **约束/影响:** Mask 栅格化遵循已发布的 INSID3 resize/fallback 路径；box/point 几何遵循裁剪/取整与无效参考移除规则；point 只是种子且不支持 COCO keypoints。选中的类型写入条件/provenance，绝不静默转换成其他类型。


### `--reference-mode`

- **目的：** `multi-shot` 使用声明的有序参考集合作为单个提示；`one-shot` 分别运行每个清单参考并报告参考级分布。

- **适用于：** `exemplar`。

- **类型/默认值/取值:** `str`；默认 `multi-shot`。取值：`one-shot | multi-shot`。


### `--fusion-mode`

- **目的：** `prototype` 是官方 INSID3 原型平均路线；`score` 是经操作者批准的 OTU-Former 算术平均分数融合扩展，单独标注。

- **适用于：** `exemplar`。

- **类型/默认值/取值:** `str`；默认 `prototype`。取值：`prototype | score`。


### `--feature-view`

- **目的：** `raw` 使用原始通道归一化空间特征；`debiased` 投影到估计位置基的正交补并按声明范围校准单一共享秩。

- **适用于：** `exemplar`。

- **类型/默认值/取值:** `str`；默认 `raw`。取值：`raw | debiased`。


### `--calibration-data`

- **目的：** 校准选择 CSV，必须与 `--calibration-coco-instances` 配对；每个选中图像都需要合格的确认正例精确类别真值，且必须与参考、目标和留出物种不重叠。

- **适用于：** `exemplar` 去偏推理；与 `--calibration-coco-instances` 配对；原始视图拒绝。

- **类型/默认值/取值:** `Path`；默认 `none`。


### `--calibration-coco-instances`

- **目的：** `--calibration-data` 的 COCO 实例真值；两个校准选项必须同时提供，并解析清单的类别概念和数据集。

- **适用于：** `exemplar` 去偏推理；与 `--calibration-data` 配对；原始视图拒绝。

- **类型/默认值/取值:** `Path`；默认 `none`。


### `--megaregion-distance-px`

- **用途:** 按最近前景像素中心的欧氏距离跨类别融合，包含阈值边界，并允许传递合并：A 接近 B、B 接近 C 时三者归为一组。距离 2 可跨过直线上的一个背景像素；0 仅合并重叠 mask。不改数值 mask、RLE、透明度、分数或原始计数。碎片链可能将相邻虫子合并，因此不保证等于真实虫子数。

预测/评估 `per_image.csv` 在 region/candidate 计数旁新增 `megaregion_count` 和 `megaregion_distance_px`。regions JSON 记录阈值及每组 ID、成员对象 ID、原图 bbox。评估使用产物保存的距离（旧产物默认 5.0）及评估所用 connectivity，现有 count-reference 指标继续使用 region/candidate 数。指标 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类；已有指标名与数值不变，混淆矩阵仍按类别顺序。

保留候选重叠；semantic 部位按 region 裁剪，不以总数解释 specimen 数。模式记录在 provenance 中，不改变数值 mask、RLE、分数或计数。拼图仅用于查看，不能当作原图坐标掩膜或测量输入。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `float`; 默认 `5.0`。取值： 有限非负浮点数，单位为原图像素。帮助与示例中紧跟 `--save-object-crops`；即使 crop 为 none，也控制分组计数。

### 评估与报告

### `--boundary-tolerance-px`

- **用途:** 原图像素单位的正整数边界匹配容差，用于 `boundary_precision`/`recall`/`f1` 与 `per_image_boundaries.csv`；省略时每张图取 max(1, floor(0.0025 × 对角线 + 0.5))。这是严格局部诊断，与 COCO 实例匹配 IoU 阈值无关。

自动值随每图对角线变化；显式值为所有图固定相同像素距离。该容差与 Boundary IoU 无关，后者固定使用自身 2% 对角线的带宽（见指标说明）。

- **适用:** `discover`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `int`; 默认 `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5))。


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

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `exemplar`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 目录必须与所有输入文件、原图根目录及产品依赖分离。exemplar 直接把产物根目录、表格与 payload 目录发布到此目录，有配对 truth 时在其下写入 evaluation/ 报告；离线评价要求独立目录。

exemplar 预测写入 `manifest.json`、`predictions.jsonl`、`per_image.csv`、`objects.csv` 及顶层 payload 目录；离线评价只写报告。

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

- **适用:** `exemplar`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** 复用前校验请求/来源/条件身份不变，在输出激活前拒绝改变或外来状态，并只复用已认证的完成行。`--resume` 与 `--overwrite` 不兼容。


### `--save-object-crops`

- **用途:** 必须显式传值：`--save-object-crops separate` 为每个 discovery candidate、semantic region 或 region cluster 连通组件独立保存 tight RGBA PNG；`--save-object-crops sheet` 按原图相对位置合并全部 region 并取联合紧边界；`--save-object-crops megacrops --megaregion-distance-px 5` 对每个距离分组分别这样导出。省略或 none 不导出，旧的裸参数写法会报错。所有启用模式均需要原始 RGB；缓存模式必须配 --input-images-dir 并通过图像 hash 校验。

sheet 与 megacrops 保留原图相对位置、RGB 原始像素和 mask 并集透明度，不重新排列、不缩放、不填缝、不加文字。一个 region 保持原裁剪，没有 region 时不生成图片。`group/a.jpg` 的 sheet 为 `crops/group/a.png`，megacrops 为 `crops/group/a-megaregion-0001.png` 等，separate 仍为 `crops/group/a-<object_id>.png`。合并导出条目保留原图偏移，`sheet_bbox_xywh` 表示对象在合并裁剪中的位置；megacrops 还记录 `megaregion_id`。objects.csv 保留原图偏移和共享裁剪路径；行 `exports` 与 `per_image.csv` 记录 `crop_count` 和精确的 mask-border `megaregion_count`，即使关闭组件持久化也包含临时裁剪组件。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | separate | sheet | megacrops`。


### `--save-masked-image`

- **用途:** `none` 不保存该导出；`black` 保留原 RGB 背景，将有 support 的预测前景涂成纯黑；`binary` 显示白前景、黑背景，无需原 RGB；`color` 在黑色画布上用确定性类别颜色绘制每个 class 或 region cluster，背景标签 0 保持黑色，且无需原 RGB。无 support 区域以灰色棋盘标记。

直接指定取值，如 `--save-masked-image color`。检查图不能替代评价必需的 class PNG 与记录在案的 support 覆盖；只有 `black` 需要原 RGB 并在缓存模式下核验图像身份，`binary` 与 `color` 仅凭缓存 mask 即可生成。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | black | binary | color`。


### `--save-overlay`

- **用途:** `none` 不保存 overlay；`color` 在原 RGB 上绘制类别彩色边界与对象 ID；`color-fill` 额外叠加 alpha 0.45 的半透明类别颜色填充，并绘制轮廓与 ID；`monochrome` 保留原 RGB 背景，绘制黑色边界、白色外线和黑白对象标记。

直接指定取值，如 `--save-overlay color-fill`。所有非 `none` 模式都需要原 RGB；缓存来源必须提供 `--input-images-dir` 且图像字节身份一致。数值计算用 class PNG/support，overlay 不是校准概率。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | color | color-fill | monochrome`。


### `--save-support`

- **用途:** `none` 不保存 support PNG。`png` 在对应 label 旁保存 0/255 全画布 support 图：`labels/<stem>.support.png`。support 覆盖语义始终编码在 `predictions.jsonl`、`per_image.csv` 和产物元数据中（`support_kind=full_canvas`）；`none` 产物中省略文件按全画布 support 处理，声明 `png` 的 manifest 要求每行都有通过校验的 support PNG，而 flat `none` 产物禁止 support PNG 路径。`none` 避免写出默认全白图，也不改变评价覆盖。

直接指定取值，如 `--save-support png`。离线评价拒绝显式传值。

- **适用:** `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | png`。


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


### `--export-components`

- **用途:** 将最终合并 mask 派生的连通候选组件持久化到行 components、`per_image.csv`、`objects.csv`、`regions/<stem>.json` 和组件 COCO 导出中，作为附加视图；不改变 INSID3 匹配、分数或主 mask。

组件是候选区域而非实例。在线 `--counts-reference` 即使省略本标志也会自动启用该导出；本标志仍可用于不请求计数时显式导出组件。

- **适用:** `exemplar`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** 使用 `--connectivity`（`4` 或 `8`）划分组件，并使用共享导出选项生成 COCO/裁剪视图；导出组件的分数/排名只是单次导出内排序，不是概率。


### `--save-basis`

- **目的：** 仅用于检查点去偏推理写出计算得到的位置基 NPZ；与空间输入和原始推理不兼容，且不得覆盖输入。

- **适用于：** `exemplar` 检查点去偏推理。

- **类型/默认值/取值:** `Path`；默认 `none`。


## 输入

- **参考 CSV：** `--reference-data refs.csv` 的 `image` 相对 `--input-images-dir`，可选 `id`（默认规范化图片路径）、`annotation_id`/`species`，行内 support 列为 `mask`（相对 CSV）、`box_x`/`box_y`/`box_w`/`box_h`（COCO xywh）、`point_x`/`point_y`，或在行内 support 为空时通过 `--coco-instances` 解析 COCO mask/box 注释（point 仅 CSV）。`label` 等额外元数据列会被忽略；部分 support 列族、重复键/非空 annotation ID、不安全路径与尺寸不匹配都拒绝。
- **前景来源：** `--foreground-source auto|annotation|alpha|full-image` 默认 `auto`：显式 CSV support 数据、非空 `annotation_id` 或显式 `--support-type` 选择 annotation，绝不对已提供/部分/歧义标注回退 alpha；只有没有任何 annotation 输入时有效非空 RGBA alpha 才选择 alpha；否则普通 RGB 从匹配的 COCO 参考注释解析 annotation（有 segmentation 用 mask，否则 box），只有无匹配 COCO support 时才拒绝并要求显式 `full-image`（绝不猜测背景）。`full-image` 使用包含背景的全部像素，仍输出正常 mask/派生框并单独报告；alpha 复用 regions alpha 语义并记录来源 `alpha`。
- **COCO 解析：** 没有行内 mask/box support 时，复用 `--coco-instances` 将规范化相对 CSV `image` 键与 COCO `images.file_name` 精确匹配（重复规范化 COCO 图片拒绝；无 basename 回退），使用单个 `--categories` 或在 COCO 只有一个类别时推断它，并按规范化 `annotation_id` 或该图片唯一 concept 注释选择（零个/多个拒绝）；auto annotation 解析有 segmentation 时默认 mask，否则 box。行内 support 逐行优先；COCO segmentation 提供 mask，COCO bbox xywh 提供 box。
- **Concept 与身份：** 提供 `--categories` 时 `--reference-data` 使用该唯一 concept，省略时从唯一 COCO 类别推断；CSV 身份默认 `dataset_id` 为解析后的输入图片目录 basename，`species_condition` 为 `same-species`。唯一 `image_key` 标识参考；`annotation_id` 可选，纯图片/alpha/full-image 行不伪造。
- **高级 manifest：** `--reference-manifest references.json` 是用于可复现/多条件流程的严格 `otuformer.exemplar.references.v1` 机器契约。它包含有序 references（`image_key`、`image`、width/height、可选 `annotation_id`/`species`/support 字段）与有序 `calibration_conditions`（`foreground_source` 可选默认 annotation，`support_type` 仅 annotation 使用，`reference_mode`、`fusion_mode`）。旧 annotation manifest 保持兼容；新旧条件歧义要求显式 foreground/support 选择。最小 annotation manifest 示例：

```json
{
  "schema_version": "otuformer.exemplar.references.v1",
  "dataset_id": "Lucaninae-v2",
  "concept": "Head",
  "species_condition": "same-species",
  "selection": {"rule": "manifest-order"},
  "references": [
    {"image_key": "ref1", "image": "images/ref1.png", "annotation_id": 1, "width": 224, "height": 224, "mask": "masks/ref1.png"}
  ],
  "exclusions": [],
  "calibration_conditions": [{"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}]
}
```

- **目标选择与重叠：** `--input-data` 只选择目标图片；省略时在重叠检查前使用全源默认。参考、校准图片与目标按 key/路径不得重叠；参考属于源集合时必须显式选择目标。
- **校准与 basis（仅 debiased）：** `--calibration-data` 必须与 `--calibration-coco-instances` 成对，并包含与参考/目标/held-out species 不重叠的 confirmed-positive 精确 concept 真值。`--basis-artifact` 只接受用于 spatial-input debiased 推理；checkpoint debiased 构造 basis 并可用 `--save-basis` 写出。Raw 推理拒绝 basis 选项。Full-image 的 leave-one-reference-out 校准使用整张 held-out 图片所有像素 truth+eligible（含背景），作为记录在 rank-selection provenance 中的显式全前景目标；alpha LORO 使用 alpha 前景 mask；独立 validation 使用声明的校准真值不变。

## 输出

- **产品根目录：** `--out-dir` 包含 `manifest.json`（任务类型、schema/版本、来源/特征身份、concept/dataset/条件、参考身份、basis/rank 选择、组件/计数声明、表格/COCO 哈希与 provenance）、`predictions.jsonl`、`per_image.csv`、`objects.csv`、根目录带认证的 `coco_instances.*.json` 导出，以及顶层托管 payload 目录：`labels/`、`regions/`、可选 `reference_results/`（one-shot）、`crops/`、`masked/` 与 `overlay/`；只有传入 `--save-support png` 时才写出 `labels/<stem>.support.png`。`per_image.csv` 记录组件/裁剪/megaregion 计数，`objects.csv` 记录导出的组件行，保持与其它 segment 叶一致的产品表格风格；读取时校验已提交的表格与 `coco_exports` 摘要。
- **参考 provenance：** `manifest.json` 记录参考来源类型（`manifest`/`csv`）、来源路径/原始 sha256、规范化 manifest sha256、身份摘要与条件/provenance。CSV 模式还在 preflight 前快照原始字节/路径；字节或路径改变会拒绝恢复复用。解析后的 foreground source 始终规范化保存（`annotation`/`alpha`/`full-image`），绝不保存 `auto`。
- **Full-image 与 alpha：** full-image 仍输出正常像素 mask 与派生 box 视图，作为单独条件记录/评价而非 mask；alpha 输出 mask 并记录来源 `alpha`。空最终 mask 发布 `not_found` 且完整 support、score 为空；非空 accepted-cluster mask 携带最大贡献 cluster `combined` 分数（`max-accepted-cluster-combined`），而无匹配 cluster 的 fallback 使用空分数与 `candidate-support-fallback`。
- **在线评价：** 配对 `--truth-data`/`--coco-instances` 在预测最终化后、最终 publication receipt 前运行共享评价适配器；评价失败留下无 receipt 的可恢复运行。固定评价清单包含 summary/metrics/逐图/边界/覆盖/provenance 及可选 COCO/混淆/per-class 报告；one-shot 报告 reference-level 宏平均/分布和逐参考诊断（省略汇总混淆/per-class 文件）。
- **计数/组件：** `--counts-reference` 固定语义为 `candidate-components`，在线时自动启用持久化组件导出；离线评价只有在已有产品声明并校验组件时才接受计数。`--export-components` 仍用于只导出组件而不请求计数；组件持久化在行 components、`per_image.csv`、`objects.csv`、`regions/<stem>.json` 与组件 COCO 导出中，不单独创建 components 目录。
- **恢复：** `--resume` 在 `--out-dir` 继续同一请求，以单写者校验请求/来源/CSV 字节/条件/basis 身份不变，复用已认证行，重算前使附加评价失效，并只有在最终化和评价后提交完成；与 `--overwrite` 不兼容。离线评价拒绝 `--resume` 与推理选项。

- **控制台与日志：** 持久化运行日志位于 `<out-dir>/logs/downstream-segment-exemplar.log`，包含 `Command:`、Requested/Effective settings、started/complete/error 阶段记录；进度条仅在 stderr 终端显示，绝不写入日志。预检拒绝不会创建新的日志边界。

## 说明

- **高级与基础：** 普通使用只需要 `--reference-data`、一个模型来源（`--checkpoint` 或 `--spatial-input`）、目标输入和 `--out-dir`；`--reference-manifest`、debiased 校准/basis、多条件与 held-out-species 流程属于高级可复现路径。Raw 是默认 feature view；打分固定为 INSID3 prototype averaging（官方）或单独标识的 arithmetic-mean score-fusion 扩展。
- **条件隔离：** mask、box、point、alpha 与 full-image 条件分别记录和报告；box/point/alpha 栅格化是显式适配，绝不静默报告为标注 mask。Point 只是种子 support；不支持 COCO keypoints。
- **安全：** 输入/产品路径拒绝符号链接/越界冲突，输出清理保护输入；`--overwrite` 只在预检后清空且不允许原地续训。不要把参考匹配描述为检测/实例分割或生物置信度。
- **证据：** 软件门禁验证契约与 fixture，不验证真实数据质量或加速器吞吐；CUDA/MPS 与完整基准质量仍需外部检查。
