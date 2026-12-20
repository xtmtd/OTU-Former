# otuformer downstream segment

[English](downstream-segment.md) | [中文](downstream-segment.cn.md)

## 目的

通过 MaskCut 风格的有界提案发现与类别无关的前景，或在冻结 backbone 上拟合一个预测互斥像素类别的线性 head。两条工作流均发布原图坐标下的无损 mask、显式预测 support、带分数的区域 RLE，以及支持离线评价的身份信息。

Discovery candidate、semantic connected region 与真实个体数是不同概念。discovery 描述子、朝向与停止规则的默认设置仍待指定真实数据开发门槛验证。软件检查不代表模型质量、六对象召回或吞吐量验收。

无监督区域发现对冻结 patch 描述子或 Part-DINO 风格区域聚类，无需训练；cluster 是区域分组，不是经验证的解剖部位，全图 patch 模式仅为探索，不是目标发现。

## 示例

选择一个 leaf。需要模型的 leaf 在 checkpoint 与已完成 spatial 产品中二选一；离线评价使用已保存预测产品，不加载模型。

```sh
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
otuformer downstream segment discover --predictions discovery --truth-data test.csv --coco-instances insects.json --assume-annotations-complete --out-dir discovery-eval
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir fit
otuformer downstream segment semantic predict --head fit/head.pth --spatial-input cache --refine-boundaries none --out-dir predictions
otuformer downstream segment semantic evaluate --predictions predictions --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir evaluation
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --out-dir regions-full
otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --reference-manifest references.json --support-type mask --out-dir exemplar-match
otuformer downstream segment exemplar --spatial-input cache --input-images-dir images --reference-manifest references.json --support-type mask --feature-view debiased --basis-artifact basis.npz --out-dir exemplar-debiased
otuformer downstream segment exemplar --predictions exemplar-match --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --out-dir exemplar-eval
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --method part-dino --k 8 --foreground-source alpha --out-dir regions-parts
otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --foreground-source coco_truth --coco-foreground masks.json --foreground-categories Head --k 8 --out-dir parts-coco
otuformer downstream segment regions --spatial-input cache --method patch --k 4 --foreground-source full_image --reference-data reference.csv --n-reference 6000 --out-dir regions-fit
otuformer downstream segment regions --spatial-input cache --prototypes regions-fit/prototypes.npz --foreground-source full_image --out-dir regions-reuse
otuformer downstream segment regions --predictions regions-fit --truth-data test.csv --coco-instances parts.json --categories Head --assume-annotations-complete --out-dir regions-eval
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --coco-representation merged --out-dir regions-merged
otuformer downstream segment regions --spatial-input cache --method patch --k 1 --foreground-source full-image --coco-mask-format both --out-dir regions-polygon
```

独立 discovery 直接把产品发布到 `discovery/`。加入 `--truth-data` 后，联合运行分别写入 `<out-dir>/predictions` 与 `<out-dir>/evaluation`；后续离线评价应指向 predictions 子目录。

以下示例展示输出根目录、增广/恢复要求，以及原图 tile 边长与已拟合网络尺寸的区别。请用自己完整真值中的类别名和路径替换占位内容。

```sh
# Joint discovery with a single reference class and RGB inspection exports
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --input-data all.csv --truth-data test.csv --coco-instances insects.json --categories Insect --assume-annotations-complete --save-overlay color --out-dir joint
# Re-evaluate the exact saved joint predictions, without a checkpoint
otuformer downstream segment discover --predictions joint/predictions --truth-data test.csv --coco-instances insects.json --categories Insect --assume-annotations-complete --out-dir joint-offline
# Fit one mutually exclusive parts head using fresh augmented views
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --out-dir parts-fit
# Resume verified latest state in place; do not pass --overwrite
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --categories Head --categories Pronotum --assume-annotations-complete --augmentation conservative --lr-schedule warmup-cosine --warmup-epochs 2 --long-tail ce --resume parts-fit/head_latest.pth --max-epochs 80 --out-dir parts-fit
# Source-space tiles keep the fitted network size and average overlapping logits
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
# Offline connectivity changes counts only; AP uses the original scored regions
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --connectivity 4 --out-dir tiled-eval
```

Exemplar 匹配使用一个冻结检查点或完成的稀疏特征产品以及显式冻结参考清单。它属于冻结特征推理研究，不是训练检测器或实例分割器；声明条件与官方/扩展方法保持分离。掩码使用原图坐标；最终空掩码报告 `not_found` 并提供全图支持。

## 参数

通用参数集中列出，各参数块注明适用 leaf；后面分别列出 discover、train、predict 的差异参数。`discover --predictions` 为离线评价，不运行 encoder、worker、discovery 算法或 RGB 导出。

### 通用参数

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

### 特征来源（discover、train、predict、regions）

### `--checkpoint`

- **用途:** OTU-Former SSL checkpoint，与 --spatial-input 二选一；必须提供 --input-images-dir。联合评价复用本次预测，不再运行一次模型；纯离线评价不接收模型。

读取所选 SSL 分支；纯离线评价不需要 checkpoint。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `Path`；默认 `none`（未设置）。

### `--spatial-input`

- **用途:** 已完成并通过完整性验证的 spatial block-grid 产品，与 --checkpoint 互斥。只保存固定整图视图，不支持 attention-k、sliding 或 conservative 增广。数值消费不需要原始 RGB；导出 RGB 时才需要原图。

数值契约涵盖 layer、norm、branch、geometry、positional policy；仅存储来源不同不构成数值不匹配。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `Path`; 默认 `none`。

### `--feature-branch`

- **用途:** 可选 teacher（EMA teacher）或 student；缓存中的分支必须匹配。predict 未显式指定时继承 head 的设置；显式值必须匹配。

predict 区分省略和显式设置；显式不匹配会拒绝。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `teacher`。 取值： `teacher | student`。

### `--feature-layers`

- **用途:** 有序完整 transformer block 路径，如 `blocks.2,blocks.11`。discover 只接受一个 block；semantic train/predict 可为融合选择多层来源。与 `--feature-layer-preset` 互斥。省略时 train 用最后一层，predict 继承拟合身份。

层编号取决于架构。显式路径记录 `source_preset=null`，即使解析出的路径相同也与预设身份不同。同通道数的不同 block 描述子不能互换。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `none`: discover/train 用最后一层，predict 继承拟合 head。 取值： `one or more complete blocks.N`。

### `--feature-layer-preset`

- **用途:** semantic train/predict 的命名有序选择：`last`、`last4` 或 `distributed4`，按实际 backbone 深度解析。与 `--feature-layers` 互斥。

训练省略时规范化为 `last`；预测与续训继承拟合的选择身份。显式冲突预设即使解析路径相同也会拒绝。

- **适用:** `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `last | last4 | distributed4`。

### `--feature-aggregation`

- **用途:** 融合聚合方式：`per-layer`、`mean`、`concat` 或 `weighted-sum`。多源 single-stage 默认 `concat`；单源 single-stage 与所有 same-grid/multi-scale 配方要求 `per-layer`。

预测与续训继承拟合配方；显式不兼容组合在激活输出前拒绝。缓存或显式 spatial 产品只消费原始 per-layer 来源。

- **适用:** `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `none`。 取值： `per-layer | mean | concat | weighted-sum`。

### `--feature-fusion`

- **用途:** 空间融合路线：`single-stage`（默认）、`same-grid` 或 `multi-scale`（尺度限定在 4 到 0.5）。它是融合选项，不是 head 架构选项。

预测与续训继承拟合配方；显式冲突失败。`same-grid`/`multi-scale` 是非线性可训练融合，因此它们配 linear head 不是冻结原始特征的线性探针。冻结 backbone 运行只缓存原始 per-layer 来源；拟合融合参数保持可训练，并与任务 head 一起保存和选择。

- **适用:** `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `none`（discover/train/predict）或 `single-stage`（regions）。取值：`single-stage | same-grid | multi-scale`。

### `--feature-norm`

- **用途:** 可选 backbone 或 none。backbone 对 block 描述子应用 checkpoint 的 final norm；attention K 不应用 final norm。predict 省略时继承 head 的设置。

norm 属于拟合数值契约，不是显示选项。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `backbone`。 取值： `backbone | none`。

### `--extract-size`

- **用途:** auto 使用 checkpoint 的训练尺寸，或指定兼容 patch 的正整数网络边长；不改变输出原图坐标。缓存显式尺寸必须匹配。

predict 始终使用 head 记录的尺寸，因此该选项在 predict 中隐藏；显式传入会被拒绝，而不是静默按 head 尺寸对齐。这与 tile-size 独立。

native-224 权重在 448 拟合记录 position resampling，预测须复现。

- **适用:** `discover`、`predict`、`train`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `auto`。 取值： `auto | positive patch-compatible integer`。

### `--input-images-dir`

- **用途:** 原图根目录；checkpoint 路径必需。CSV image 按此根目录相对路径解析，不做 basename 回退。缓存只做数值计算时无需原图，RGB 导出必须提供并核验图像 hash。

即使只选择少量图片，输出也不能位于整个原图根目录；离线评价不解码 RGB。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `Path`; 默认 `none`。

### 运行与复现

### `--seed`

- **用途:** 非负整数随机种子，用于训练排序与逐图增广；discovery 的 dense solver 使用确定的朝向与 tie 规则。相同 seed 不承诺不同数值后端的特征向量逐位一致。

head 用运行 seed 初始化；resume 恢复保存 RNG 状态。

- **适用:** `discover`, `train`、`regions`.
- **类型/默认值/取值:** `int`; 默认 `42`。

### `--device`

- **用途:** 可选 auto、cpu、cuda、mps；用于冻结 encoder。linear head 和原空间数值评价使用 CPU。纯离线评价不接收 device；缓存数值读取不运行 encoder。

auto 遵循项目 device 策略；选 accelerator 不意味其数值或 replay 已验收。日志分行记录 `encoder_device` 与 `head_device`：linear head 始终在 CPU 训练，使用空间缓存时 encoder 记为 `none (spatial cache)`。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `auto`。 取值： `auto | cpu | cuda | mps`。

### `--batch-size`

- **用途:** 正整数。discover 为在线编码批次；train 为每次 optimizer update 的行数且保留末尾不足一批；predict 为准备好的窗口编码批次。固定缓存读取是 lazy per-image。

它不是对象数或窗口上限；训练 batch-size 改变更新轨迹，不可静默复用不兼容恢复状态。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `int`; 默认 `32`。

### `--num-workers`

- **用途:** 非负整数图像/视图加载 worker 数；0 在调用者同步加载。并行加载按请求顺序返回，并保持 seeded RGB 与 geometry 一致；纯离线评价不适用。

worker 只准备视图，模型编码仍在调用者，与数值线程预算独立。

- **适用:** `discover`, `train`, `predict`、`regions`.
- **类型/默认值/取值:** `int`; 默认 `4`。

### `--cpus`

- **用途:** PyTorch/BLAS 和数值后处理的每阶段 CPU 线程预算，<=0 保持库默认。它不是 downstream measure 的图像 worker 进程数，也不等于 num-workers；离线评价仍使用它。

该预算不限制整个进程树，也不把模型工作变成图像 worker 进程。

- **适用:** all
- **类型/默认值/取值:** `int`; 默认 `8`。

### 共享真值与评价参数

### `--coco-instances`

- **用途:** 带原图尺寸、实例 segmentation 和类别名的 COCO JSON。bbox 不能替代像素真值；COCO file_name 与选择路径必须精确关联。预测本身不需要 COCO。

所选 overlap/crowd 影响像素 eligibility，正式实例 AP 保留原始实例协议。对 `regions`，此文件是评价真值而非模型输入前景；oracle 前景应使用 `--coco-foreground` 配合 `--foreground-source coco_truth`。

- **适用:** `discover`, `train`, `evaluate`、`regions`.
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate`、`train` 为 `Path`（必填）。

### `--categories`

- **用途:** 可重复的精确类别名。train 默认所有有名字的 COCO 类别，指定类别决定模型前景输出通道。discover 只接受一个参考类别，多类别 COCO 必须指定一个。

predict 默认全部训练类别。`--categories Head` 在完整模型分类后筛选输出：其他类别像素置背景并删除其对象，不是删除通道后重新 argmax，也不会减少编码器计算。重复名称去重并按保存的 schema 顺序处理；保留原类别 ID、完整类别表和 support，provenance/diagnostics 记录所保留类别。显示、裁剪、region 计数及距离分组均基于筛选结果。未知类别在清理旧输出前拒绝。

evaluate 默认全部保存类别；`--categories Head` 选择报告类别及前景均值，保留原 ID/顺序。仍读取完整真值：把其他类别预测成 Head 计 Head 误检，把 Head 预测成其他类别计 Head 漏检。逐类重叠、边界/距离、覆盖、COCO AP、region/group 计数仅涵盖所选类别。`pixel_accuracy` 与混淆矩阵仍基于完整 schema 和全部有效像素，逐类表的背景行也保持全局定义。前景错误分解为“所选集合 vs 其余类别”，所选集合内部互相混淆会影响逐类重叠指标，不计入这一二元前景分解。显式 `--counts-reference` 必须是所选子集计数，而非全部类别计数。provenance 记录报告范围；若请求评估已被 predict 删除的类别，会警告这些结果衡量的是筛选后的产物，并非模型原始能力。

训练 ID 为背景 0 加所选类别顺序；预测沿用完整 schema，不从 PNG 已出现 ID 反推类别。若只想查看 Head 指标且保留其他类别结果，先预测全部类别，再仅给 evaluate 传 `--categories Head`。

```bash
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --categories Head --out-dir head-only
otuformer downstream segment semantic evaluate --predictions head-only --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --categories Head --out-dir head-eval
```

- **适用:** `discover`, `train`, `predict`, `evaluate`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `none`: mode-dependent。

### `--assume-annotations-complete`

- **用途:** 确认未显式填写状态的监督行，对所选类别没有漏标。自动读取 CSV `annotation_status=complete`；显式 partial/unknown 状态不会被开关覆盖，监督训练中会失败。regions 评价中显式 partial/unknown 行作为 annotated-only 接受并排除背景；完全无 annotation 的监督行仍需 `confirmed_empty=true`。

程序自动核验图像/标注是否存在、尺寸与类别是否匹配，但无法判断可见对象是否漏标。此开关是完整性声明，不会补标签；train 和 val 均需满足，纯预测不需要。

- **适用:** `discover`, `train`, `evaluate`、`regions`.
- **类型/默认值/取值:** `bool`; 默认 `false`。

### `--input-bbox-format`

- **用途:** 可选 xywh、xyxy、auto，声明 COCO 输入 bbox 的解释。auto 只有在所选框能唯一确定解释时才成功；歧义拒绝，不默猜。输入格式不改变输出 CSV 的格式选项。

xywh 为 x,y,width,height；xyxy 为 x0,y0,x1,y1，仍使用原图坐标。

- **适用:** `discover`, `train`, `evaluate`、`regions`.
- **类型/默认值/取值:** `str`; 默认 `xywh`。 取值： `xywh | xyxy | auto`。
- **约束/影响:** xywh 为 COCO 默认，xyxy 使用角点坐标，auto 从文件自动判断。

### `--predictions`

- **用途:** 已 finalized 的预测产品根目录。discover/semantic evaluate 在支持时接受 finalized partial 产品；regions 离线评价要求完整 region 预测产品并拒绝 partial 产品。discover 离线模式用它替代 checkpoint/cache，必须另外给 truth-data 与 coco-instances。evaluate 必须提供它。输出目录不得位于输入产品内。

联合 discovery 指向 <run>/predictions，独立 discovery 指向 run 根目录；内容矛盾的编辑产品被拒绝。

- **适用:** `discover`, `evaluate`、`regions`.
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。

### `--truth-data`

- **用途:** 含 image 列的显式真值清单。discover 提供它就启用联合评价；离线 discover 和 semantic evaluate 必需。完整性声明、COCO 关联及 void 规则与训练一致。

缺少成功预测会产生 incomplete/exit 1，不发布缩小子集聚合。

- **适用:** `discover`, `evaluate`、`regions`.
- **类型/默认值/取值:** `discover` 为 `Path`（默认 `none`）；`evaluate` 为 `Path`（必填）。

### `--group-column`

- **用途:** 指定 specimen/group 元数据列时，每张参与清单都必须有该列且每行非空。train 验证 group disjoint；evaluate 只记录该身份。省略时不能宣称已验证 group 不相交。

省略 group 时图像/内容不相交检查仍必需。

- **适用:** `train`, `evaluate`
- **类型/默认值/取值:** `str`; 默认 `none`。

### `--boundary-tolerance-px`

- **用途:** 原图像素单位的正整数边界匹配容差，用于 `boundary_precision`/`recall`/`f1` 与 `per_image_boundaries.csv`；省略时每张图取 max(1, floor(0.0025 × 对角线 + 0.5))。这是严格局部诊断，与 COCO 实例匹配 IoU 阈值无关。

自动值随每图对角线变化；显式值为所有图固定相同像素距离。该容差与 Boundary IoU 无关，后者固定使用自身 2% 对角线的带宽（见指标说明）。

- **适用:** `discover`, `evaluate`
- **类型/默认值/取值:** `int`; 默认 `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5))。

### `--connectivity`

- **用途:** 可选 4 或 8。predict 从最终原图 class PNG 提取同类 connected regions，改变 counts 与有分数的 region 列表，不改 PNG。evaluate 省略时沿用产品设置；override 只重算 counts，AP 仍使用保存的 scored regions。

离线重算 count 不创造概率分数；pixel metrics 和 discovery proposal connectivity 独立。

- **适用:** `predict`, `evaluate`
- **类型/默认值/取值:** `predict` 为 `int`（默认 `8`）；`evaluate` 为 `int`（默认 `none`）。

### 共享选择、COCO 导出（discover、predict、regions）与 RGB 导出参数（discover、predict）

### `--input-data`

- **用途:** 含 image 列的预测选择 CSV；路径规则与原图根目录或缓存索引一致。discover 若省略且存在 truth-data，则只预测 truth 清单；没有 truth 时使用整个来源。predict 省略时使用整个来源。

预测清单可大于 truth 清单，但评价只用明确 truth 行，不静默缩小分母。

- **适用:** `discover`, `predict`、`regions`.
- **类型/默认值/取值:** `Path`; 默认 `none`。

### `--save-object-crops`

- **用途:** 必须显式传值：`--save-object-crops separate` 为每个 discovery candidate、semantic region 或 region cluster 连通组件独立保存 tight RGBA PNG；`--save-object-crops sheet` 按原图相对位置合并全部 region 并取联合紧边界；`--save-object-crops megacrops --megaregion-distance-px 5` 对每个距离分组分别这样导出。省略或 none 不导出，旧的裸参数写法会报错。所有启用模式均需要原始 RGB；缓存模式必须配 --input-images-dir 并通过图像 hash 校验。

sheet 与 megacrops 保留原图相对位置、RGB 原始像素和 mask 并集透明度，不重新排列、不缩放、不填缝、不加文字。一个 region 保持原裁剪，没有 region 时不生成图片。`group/a.jpg` 的 sheet 为 `crops/group/a.png`，megacrops 为 `crops/group/a-megaregion-0001.png` 等，separate 仍为 `crops/group/a-<object_id>.png`。合并导出条目保留原图偏移，`sheet_bbox_xywh` 表示对象在合并裁剪中的位置；megacrops 还记录 `megaregion_id`。objects.csv 保留原图偏移和共享裁剪路径。

- **适用:** `discover`, `predict`, `regions`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | separate | sheet | megacrops`。

### `--megaregion-distance-px`

- **用途:** 按最近前景像素中心的欧氏距离跨类别融合，包含阈值边界，并允许传递合并：A 接近 B、B 接近 C 时三者归为一组。距离 2 可跨过直线上的一个背景像素；0 仅合并重叠 mask。不改数值 mask、RLE、透明度、分数或原始计数。碎片链可能将相邻虫子合并，因此不保证等于真实虫子数。

预测/评估 `per_image.csv` 在 region/candidate 计数旁新增 `megaregion_count` 和 `megaregion_distance_px`。regions JSON 记录阈值及每组 ID、成员对象 ID、原图 bbox。评估使用产物保存的距离（旧产物默认 5.0）及评估所用 connectivity，现有 count-reference 指标继续使用 region/candidate 数。指标 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类；已有指标名与数值不变，混淆矩阵仍按类别顺序。

保留候选重叠；semantic 部位按 region 裁剪，不以总数解释 specimen 数。模式记录在 provenance 中，不改变数值 mask、RLE、分数或计数。拼图仅用于查看，不能当作原图坐标掩膜或测量输入。

- **适用:** `discover`, `predict`, `regions`
- **类型/默认值/取值:** `float`; 默认 `5.0`。取值： 有限非负浮点数，单位为原图像素。帮助与示例中紧跟 `--save-object-crops`；即使 crop 为 none，也控制分组计数。

### `--save-masked-image`

- **用途:** `none` 不保存该导出；`black` 保留原 RGB 背景，将有 support 的预测前景涂成纯黑；`binary` 显示白前景、黑背景，无需原 RGB；`color` 在黑色画布上用确定性类别颜色绘制每个 class 或 region cluster，背景标签 0 保持黑色，且无需原 RGB。无 support 区域以灰色棋盘标记。

直接指定取值，如 `--save-masked-image color`。检查图不能替代评价必需的 class PNG 与 support；只有 `black` 需要原 RGB 并在缓存模式下核验图像身份，`binary` 与 `color` 仅凭缓存 mask 即可生成。

- **适用:** `discover`, `predict`, `regions`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | black | binary | color`。

### `--save-overlay`

- **用途:** `none` 不保存 overlay；`color` 在原 RGB 上绘制类别彩色边界与对象 ID；`color-fill` 额外叠加 alpha 0.45 的半透明类别颜色填充，并绘制轮廓与 ID；`monochrome` 保留原 RGB 背景，绘制黑色边界、白色外线和黑白对象标记。

直接指定取值，如 `--save-overlay color-fill`。所有非 `none` 模式都需要原 RGB；缓存来源必须提供 `--input-images-dir` 且图像字节身份一致。数值计算用 class PNG/support，overlay 不是校准概率。

- **适用:** `discover`, `predict`, `regions`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | color | color-fill | monochrome`。

### `--output-bbox-format`

- **用途:** 可选 xywh、xyxy；仅改变 objects.csv 中的 bbox 列。内部区域 RLE、面积及 COCO 相关框保持产品约定，不改变 mask 或模型。

xywh 写起点与宽高；xyxy 写半开源坐标边界。

- **适用:** `discover`, `predict`, `regions`
- **类型/默认值/取值:** `str`; 默认 `xywh`。 取值： `xywh | xyxy`。

### `--coco-representation`

- **用途:** 为 semantic predict、discover 预测运行与 regions 提供附加 COCO instances 导出：`merged` | `components` | `both`（默认）。`both` 写出独立 `coco_instances.merged.json` 与 `coco_instances.components.json`；默认文件使用压缩 RLE 掩码并保留任务扩展身份。`--coco-mask-format` 正交控制可选 polygon 兼容文件。

manifest 增加带摘要的 `coco_exports` 路径、哈希与计数；没有该键的历史产物仍可读。离线评价叶显式传值会被拒绝。

- **适用:** `discover`（预测运行）、`semantic predict`、`regions`
- **类型/默认值/取值:** `str`; 默认 `both`。取值: `merged | components | both`。

### `--coco-mask-format`

- **用途:** 所选导出的 COCO 掩码编码：`rle`（默认，无损压缩 RLE）、`polygon`（仅兼容 polygon 列表）或 `both`（分开的 RLE 与 polygon 文件）。默认 `rle` 保持现有 `coco_instances.<representation>.json` 不变；polygon 文件为 `coco_instances.<representation>.polygon.json`，manifest 导出键为 `<representation>.polygon`。

polygon 转换在 `[0, width] x [0, height]` 内追踪确定性的整数像素边界闭环，保留任务扩展身份与分数，并验证栅格化对填充后掩码的往返一致性。由于 COCO polygon 列表无法表达孔洞，内部孔洞会被确定性填平：发生填充的 annotation 带 `polygon_fidelity="holes_filled"` 与 `filled_hole_pixels` 扩展，bbox/area 按填充后 polygon 重算；polygon 文件 info 与 manifest 记录 `polygon_fidelity="exact_or_holes_filled"`、`hole_annotation_count` 与 `filled_hole_pixels`。同一 polygon 文件中所有 annotation 始终为 polygon 列表，绝不与 RLE 混合；分开的 RLE 文件保持精确且权威。polygon COCO JSON 不是 LabelMe 原生格式，仍需 COCO→LabelMe 转换。离线评价叶拒绝显式传值。

- **适用:** `discover`（预测运行）、`semantic predict`、`regions`
- **类型/默认值/取值:** `str`; 默认 `rle`。取值: `rle | polygon | both`。

### discover

### `--feature-source`

- **用途:** 可选 block-grid（所选 block 描述子）或 attention-k（真实注意力 K，在 final norm 之前）。attention-k 只支持在线 checkpoint；不是 head 输出，也不是用 block 描述子冒充的 K。

两种描述子共用有界源空间提案验收；真实数据开发证据完成前默认值仍属临时。

- **适用:** `discover`
- **类型/默认值/取值:** `str`; 默认 `block-grid`。 取值： `block-grid | attention-k`。

### `--max-candidates`

- **用途:** 每图保留候选数的正整数上限；省略则不设用户上限，由停止规则终止。cap=1 也不强制正例，零候选是有效预测；被拒提案不占名额。

候选不保证对应一只虫；资源拒绝与 solver failure 不能伪装成有效零检出。

- **适用:** `discover`
- **类型/默认值/取值:** `int`; 默认 `none`: uncapped。

### `--graph-threshold`

- **用途:** 节点余弦相似度必须超过此值才建立图连接。调整可能使分组合并或碎裂，不是对象置信度阈值。剩余节点两两相似度均超过阈值时停止，避免对同质组强行切分。

使用 `--predictions` 离线评价时禁止显式指定。实际取值写入逐图策略诊断；复杂纹理背景仍可能产生误检。

- **适用:** `discover`（仅预测）
- **类型/默认值/取值:** `float`; 默认 `0.2`。取值： 有限数值 `[0,1)`。

### `--min-candidate-area-fraction`

- **用途:** 候选有 support 的前景像素数除以完整原图像素数，严格小于此值时拒绝。等于阈值时保留；0 关闭面积过滤。

拒绝项不占候选 ID/名额、不抑制 patch，仍可尝试其它分量。可能误删小昆虫，不能排除大块背景。离线评价禁止显式指定；保存实际策略值及拒绝记录。

- **适用:** `discover`（仅预测）
- **类型/默认值/取值:** `float`; 默认 `0`。取值： 有限数值 `[0,1]`。

### train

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

### 自动训练特征与恢复

新的 `--checkpoint` 训练在 `--trainable-blocks 0` 且 `--augmentation none` 时，将有序 train/val 图像并集一次性提取为标准逐图 spatial 产品。提取使用请求的编码设备、batch size 与图像 workers；后续 head 训练从磁盘读取，不保留活动 encoder。显式 `--spatial-input`、增强/微调训练及没有 execution 元数据的旧快照保留原路径。训练验证维持相同 Boundary IoU 计数与 best 选择，跳过未使用的 HD95；离线 evaluate 仍计算 HD95。

接受后的 `<out-dir>/feature_cache/` 在训练完成后保留，占用额外磁盘。激活输出前使用同级 `.<out-dir-name>.segment-train-pending/feature_cache/`，中断后请保留它用于恢复。提取耗时与 epoch 耗时分开。所有选中载荷（包括验证集）及独立重算的逻辑产品 ID 均在修改日志/输出前验证；无效监督不会替换旧成功结果。resume 缺失缓存时，先检查身份和 LR horizon，再重建；重建 ID 必须等于快照固定的 ID。路径迁移或物理重排可保持同一逻辑 ID。完整但损坏的缓存直接拒绝，不静默重建。`head.pth` 配原 checkpoint 推理不依赖缓存。

首组**本次训练的本地 latest/marker 提交成功前**，重复原命令并保留原 overwrite 意图。新训练从固定 seed、零更新重启；分支保留 `--resume PARENT_SNAPSHOT`，恢复固定父快照的权重、优化器、LR、RNG、历史和更新数。同路径父快照被替换会拒绝。分支不得与父输出、同级 pending 目录或锁重叠，也不能把递归覆盖目标设为包含这些路径的祖先目录。父 latest 替换尚未提交时，须先恢复父运行再建分支；编号或独立复制快照仍受支持。只有 latest、没有配套 marker 时不能原地 resume。原命令重启须有匹配的私有证据证明首个 marker 从未发布；marker 丢失、证据缺失或发布窗口不明确均只读拒绝，不清理状态。本次训练已有合法提交后，使用 `--resume <out-dir>/head_latest.pth`，即使 pending 清理被中断。后续替换在新组提交前保留上一合法组；resume 验证事务并从最后提交的 epoch 重放，不要求编号快照。请保留私有恢复文件。

所有 `semantic train` 路径共用同级 OS 锁 `.<out-dir-name>.segment-train.lock`，覆盖提取、激活、训练和发布。活动竞争者（包括显式 spatial 加 `--overwrite`）报 busy，目录字节保持不变；进程退出后 OS 释放锁，可重试接管。锁文件保留原位。身份/所有权不匹配、符号链接或别名、未知暂存目录及用户混入文件均拒绝且不清理；不要手工修改恢复材料。

### `--resume`

- **用途:** 经验证的完整训练 snapshot（不是推理 head.pth），或预测运行的布尔原地续跑。匹配 marker 的 head_latest.pth 可在原目录继续训练，不能同时 overwrite；旧 numbered snapshot 只能写新目录。在 `discover`、`predict` 与 `regions` 中，`--resume` 在原 `--out-dir` 续跑同一请求，复用已验证完成的行并拒绝输入绑定变化；不可与 `--overwrite` 同时使用。

marker run_id、latest epoch 与 hash 绑定原地恢复；身份缺失、数据变更或旧快照改名均拒绝。预测续跑要求 `--out-dir` 已有 `.batch-resume` journal；离线评价中不生效。

- **适用:** `discover`、`predict`、`train`、`regions`
- **类型/默认值/取值:** `train` 为 `Path`（默认 `none`）；`discover`、`predict`、`regions` 为 `bool`（默认 `false`）。
- **约束/影响:** 当快照身份、必需输入或不可变的拟合设置不一致时会拒绝恢复；允许提高 epoch 目标、修改保存间隔，或分支到新的输出目录。

### predict

### `--head`

- **用途:** semantic train 产出的推理 head.pth。提供匹配的 checkpoint 或 cache；未显式指定的 layer、norm、branch、网络尺寸继承 head，显式冲突拒绝。无需 COCO；不用于 resume。

online/cache 来源可不同，数值特征契约须等价。

- **适用:** `predict`
- **类型/默认值/取值:** `Path`; 必填。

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

### `--refine-boundaries`

- **用途:** 默认在 argmax 前启用边界精化，可用 `--refine-boundaries none` 关闭：`guided` 用原图亮度（归一化到 `[0,1]`）引导滤波每个类别概率通道，半径 `max(1, round(0.01 × 对角线))`、`eps = 1e-3`，随后 clip 到 `[0,1]`、跨类归一化并在预测 support 内取 argmax。滤波只在支持且画内的样本上归一化，因此孔洞与画框不会渗入邻近有效像素。

因为发布标签改变，区域、计数、分数、裁图与测量输入都跟随精化后的掩膜，provenance 记录 `refinement = {mode, radius_rule, eps}`。预测从不读取真值：`void_mask` 属监督输入，不影响结果。guided 需要原图像素：cache 预测必须提供 `--input-images-dir` 并校验原图，或显式使用 `--refine-boundaries none` 进行纯缓存预测。它是后验边缘先验而非新证据：在最强已记录配置上 Boundary IoU 从 `0.664` 升到 `0.710`，弱 224 run 几乎不变。

- **适用:** `predict`
- **类型/默认值/取值:** `str`; 默认 `guided`。 取值： `none | guided`。

### `--tta-scales`

- **用途:** 多尺度 TTA 的额外网络尺寸；始终包含 head 的拟合尺寸，重复值拒绝。顺序固定：逐尺度 logits → 逐尺度 softmax → 在支持该像素的尺度上平均概率 → 可选精化 → argmax → 区域过滤。跨尺度不平均 logits，因为量级不同。

每个额外尺度必须复现拟合契约（尺寸派生的 `input_hw`、`grid_hw`、目标位置字段除外）：相同 checkpoint 摘要、模型、分支、读取层、norm、patch 尺寸与插值策略。cache 只存一个尺寸，因此 TTA 必须在线编码。滑窗 TTA 每尺度 4096 窗口、单图跨尺度合计 8192，均在清理输出前校验，拒绝时给出满足预算的最小 tile。

- **适用:** `predict`
- **类型/默认值/取值:** `int`；默认 `none`（不做测试时增强）。取值：逗号分隔的整数缩放系数。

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

### `--counts-reference`

- **用途:** 指定真值 CSV 中具有匹配语义的有限非负计数列，例如合成整虫对照的 `placed_count`。

发现评估比较**保留候选数**，即使接触候选在并集里连成一个区域。语义评估比较所选连通性下的同类区域数；不能把任意部件区域数解释为虫体数。缺失参考值的行不进入计数指标，报告会记录实际样本数。

- **适用:** `discover`、`semantic evaluate`
- **类型/默认值/取值:** `str`; 默认 `none`。

### evaluate

使用上述共享真值与评价参数，以及 --out-dir、--overwrite 和 --cpus；不加载模型。

### regions

regions 叶按以下模式规则使用上方共享选项：在线运行恰好一个 checkpoint/spatial-input（离线 `--predictions` 不用）；有序特征层或 preset、feature branch/norm、extract size 与固定 single-stage 聚合/融合在拟合时解析，省略时从 `--prototypes` 继承，learned same-grid/multi-scale/weighted-sum 路线被拒绝。`--seed`、`--device`、`--num-workers` 与 `--cpus` 控制拟合/推理（`--batch-size` 在共享 CLI 上接受，但不改变 regions 逐行/微批行为），`--predictions` 选择离线评价，真值选项（`--truth-data`、`--coco-instances`、`--categories`、`--assume-annotations-complete`、`--input-bbox-format`）适用于同次或离线评价。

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

### `--reference-data`

- **用途:** 跨图 prototype 拟合的参考选择 CSV。与 `--prototypes` 互斥；参考行绝对数量无放回采样并按 key、摘要记录。

预测行保持分离；与参考 key 重叠会标记为 in-reference，而非独立留出泛化。

- **适用:** `regions`
- **类型/默认值/取值:** `Path`; 默认 `none`

### `--prototypes`

- **用途:** 显式加载保存的 `prototypes.npz` 用于查询分配；绝不从输出目录自动复用。省略的 method、K、区域参数、特征选择器、归一化、尺寸与固定融合配方从产物元数据继承，显式冲突在输出前失败。

特征身份比较允许仅来源性 `mode` 与 `product_id` 差异；数值身份、精确 single-stage 聚合配方、输出宽度、区域分辨率、区域参数与前景策略必须一致。

- **适用:** `regions`
- **类型/默认值/取值:** `Path`; 默认 `none`

### `--n-reference`

- **用途:** 跨图拟合要采样的参考图像绝对数量，可少于请求但不超过可用行；请求与实际数量、seed、选择 key、图像摘要和前景身份记录于 `prototypes.npz` 元数据与 provenance。

显式使用需要 `--reference-data`；离线评价中非激活。

- **适用:** `regions`
- **类型/默认值/取值:** `int`; 默认 `6000`：正整数。

### `--foreground-source`

- **用途:** 前景来源：`alpha` 使用在线原始 RGBA 中大于 0 的 alpha（包括抗锯齿像素）；`coco_truth` 使用非 crowd、非 ignore 的所选类别并集并记录 oracle provenance；`full_image` 仅允许 patch 聚类且明确记录。

空间产物无 RGBA 像素，拒绝 alpha 前景。Part-DINO 拒绝全图前景。空 alpha/COCO 并集明确失败；零可用单元的查询图像按全背景成功并记录于 `zero_unit_keys`。前景成员资格绝不赋 cluster 标签；前景外受支持像素为保留背景标签 0。

- **适用:** `regions`
- **类型/默认值/取值:** `str`; 默认 `alpha`。取值: `alpha | coco_truth | full_image`（CLI 同时接受 `full-image`）。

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

### exemplar

### `--reference-manifest`

- **目的：** 冻结的 `otuformer.exemplar.references.v1` JSON，声明数据集、精确类别概念、物种条件、有序参考、排除项和完整有序的校准条件集合。

- **适用于：** `exemplar` 推理；必填。

- **类型/默认值/取值:** `Path`；默认 `none`。

### `--support-type`

- **目的：** 参考支持输入：`mask` 二值掩码路径、`box` 连续原图坐标 `box_xyxy` 或 `point` 原图坐标 `point_xy`。

- **适用于：** `exemplar` 推理；必填。

- **类型/默认值/取值:** `str`；默认 `none`。取值：`mask | box | point`。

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

### `--basis-artifact`

- **目的：** 仅用于空间输入去偏推理的兼容 `otuformer.exemplar.positional-basis.v1` NPZ；检查点去偏推理自行构建基，原始推理拒绝基相关选项。

- **适用于：** `exemplar` 空间输入去偏推理。

- **类型/默认值/取值:** `Path`；默认 `none`。

### `--save-basis`

- **目的：** 仅用于检查点去偏推理写出计算得到的位置基 NPZ；与空间输入和原始推理不兼容，且不得覆盖输入。

- **适用于：** `exemplar` 检查点去偏推理。

- **类型/默认值/取值:** `Path`；默认 `none`。

### `--export-components`

- **目的：** 从最终合并掩码导出连通的候选组件到 `predictions/components/`；`--counts-reference` 需要它；不改变匹配或主掩码。

- **适用于：** `exemplar`。

- **类型/默认值/取值:** `bool`；默认 `false`。

### `--counts-reference-semantics`

- **目的：** `--counts-reference` 的显式真值计数声明；仅接受 `candidate-components`，比较保留的候选组件数，不比较目标图像数或合并概念数。

- **适用于：** `exemplar` 带 `--counts-reference` 的评价。

- **类型/默认值/取值:** `str`；默认 `none`。取值：`candidate-components`。

## 输入

- **在线特征：** SSL checkpoint 加 `--input-images-dir`。按 image key、尺寸及内容身份核验，不做 basename 回退。预测中不可读或字节损坏的受支持后缀图像保留为逐图失败；不安全/越界路径、重复身份则拒绝整个请求。
- **缓存特征：** 已完成的 spatial 产品，依赖 digest、每图一个 base view、geometry、patch support、layer/norm 和 positional policy 均需验证。纯数值消费不需要 RGB。缓存生产及非原生尺寸 positional resampling 见 [extract](extract.cn.md)。
- **监督 CSV：** train-data、val-data、truth-data 必须有 `image`；input-data 只是预测选择，不要求 COCO。路径须匹配根目录相对路径或精确 cache/product key。任意元数据列可纳入身份；group-column 指定其中一列并要求所有行非空。
- **完整性：** 自动读取逐行 `annotation_status=complete`；否则通过 `--assume-annotations-complete` 确认所选类别无漏标。检测到 annotation 并不代表标注完整。partial、unlabeled 不可用于训练监督；regions 评价中显式 partial/unknown 行作为 annotated-only 接受并排除背景。完全无 annotation 的行还需 confirmed_empty=true，未标注不能自动视作背景。
- **可选 void：** void_mask 指向相对当前 CSV 的单通道 8-bit PNG，尺寸与原图一致，只允许 0（已知）和 255（忽略）。实例重叠、crowd 及 custom void 决定有效像素。void 文件属于受清理保护的输入。
- **真值 mask：** COCO 原图尺寸与实例 segmentation 必须匹配选择图像，所选类别名精确且唯一。训练和验证的 key、文件身份和内容必须不相交；声明 group 时也须 group 不相交。
- **保存产品：** 必须携带整个 finalized 目录及 manifest、class map、mask、support、RLE 和 digest。finalized partial 可重开；中断/未 finalized 不能宣称完成。自动评价拒绝被编辑或内部矛盾的产品，不能只提供 PNG。

带逐行声明的最小监督 CSV：

```csv
image,annotation_status,confirmed_empty,void_mask,specimen
nested/a.png,complete,false,void/a.png,specimen-a
nested/empty.png,complete,true,,specimen-b
```

- **Exemplar 参考：** 清单中每个参考必须在清单目录下解析，禁止绝对路径、`.`/`..` 逃逸以及符号链接组件或目标。掩码/框/点支持经由共享几何栅格化；无效框/点记为 `invalid_reference`，仅当仍有其他有效参考时才可移除，单个无效参考在输出激活前失败。省略 `--input-data` 时在重叠检查前使用全源默认选择；显式目标必须排除参考和校准图像。

## 输出

**预测产品**（discover 或 semantic predict）：

- `prediction_manifest.json`：task、finalization status、选择 keys 与绑定的 artifact 身份。
- `class_map.json`：完整类别表与 PNG 编码；只有 support=true 时 0 才是背景。前景 ID 以无损 uint8 或 uint16 存储，不是可视化颜色。
- `labels/<来源去扩展名路径>.png` 与 `labels/<来源去扩展名路径>.support.json`：原图 labels 和 support 配对。无支持像素的存储 0 不代表已观察背景。
- `regions/<key-id>.json`：candidate/region ID、类别、RLE、tight xywh bbox、面积、score 与 score basis。discovery 是确定性排名分数，semantic 是最终类概率均值，都不是已校准的实例置信度。
- `per_image.csv` 与 `objects.csv`：逐图状态/计数与候选/区域行；请求的 bbox 表达只改变 object CSV 列。
- `run_provenance.json`、`logs/downstream-segment-<operation>.log`：数值/来源身份与生命周期证据。
- 部分预测的 `retry.csv`：只有 image 列，保留原来源相对路径，可直接复用为 input-data。
- 可选 `crops/`、`masked/`、`overlay/`：按导出选项生成的 RGBA 对象裁剪、纯黑/二值显示图和彩色/黑白轮廓；不自动生成 preview，也不再套 `exports/` 目录。

**训练：** head.pth 是 best 推理 head；head_latest.pth、head_epoch_NNNN.pth 包含 optimizer、LR ledger、stopping 和 RNG 恢复状态。`logs/epoch_metrics.segment.csv` 记录完整 epoch，`logs/training_curves_segment.pdf` 绘制同一历史并标出所选轮次，run_marker.json 绑定可验证 latest，`logs/downstream-segment-train.log` 记录身份、恢复起点和每轮一行摘要（epoch/updates/LR、CE/Dice/total loss、验证 mIoU/mDice/Boundary IoU）。`aug_foreground_rate`、`aug_fallback_rate`、`aug_crop_sides`、`eligible_class_pixels` 用于诊断采样、前景覆盖、回退及类别监督覆盖，继续保留在 CSV，不逐轮打印到屏幕。阶段日志输出时清除并重绘活动进度条，让消息另起一行。有效快照已达到请求的总轮数时，恢复会直接发布保存的最佳 head，不增加更新；分支到新目录也会写出 latest/history/marker，且可从返回的 latest 继续恢复。推理 head 和恢复 snapshot 不可互换。segment 的日志与逐轮指标和 pretrain／downstream classify 一样位于 `logs/`；旧的根目录 `history.csv` 与 `run.log` 名称已弃用且不提供别名，旧 run 不能原地续训。

**进度与结果：** 交互终端显示发现批次、预测／评估图像和训练轮次／批次／验证进度。进度条写到 stderr，重定向时关闭，不进入 run 日志。各叶命令通过 `[Info]` 输出结果摘要，通过 `[Saved]` 列出实际产物路径；`logs/downstream-segment-<operation>.log` 使用共享 TeeLogger 的带时间戳纯文本格式，包含版本/提交头、可复制执行的 `Command:`（显式 CLI 选项）、Requested/Effective settings 及 stdout 消息，不再逐行保存 JSON。路径显示为字符串，不含 Python 对象表示；训练记录保留实际解析的设置、逐轮摘要以及分开的 `encoder_device`／`head_device`；原地续训追加日志。训练报告最佳轮次／分数，预测报告图像与候选／区域数量，评估报告主要像素指标。

`labels/` 始终保存数值类别 ID（discovery 为 0/1），用于离线评价和数值测量；--save-masked-image 仅控制 masked/ 显示图；需要看图时选择 masked 或 overlay 导出，不要缩放评价标签。`--save-masked-image black` 保留原 RGB 背景、将前景涂黑；透明源图（包括调色板透明度）仅在 masked/overlay 显示时合成白底，不改变不透明像素、推理 RGB/guided 输入或 crop 原始像素；`--save-masked-image binary` 选择白前景黑背景。`--save-overlay monochrome` 选择黑白双线轮廓。两项均默认 `none`，即不导出。区域 JSON 的 `segmentation.counts` 是压缩 COCO RLE，不是对象数。新文件保留来源相对目录并替换原扩展名：`group/a.jpg` 对应 `labels/group/a.png`、`regions/group/a.json`、`masked/group/a.png`、`overlay/group/a.png` 或 `crops/group/a-candidate-0001.png`，来源 image_key 不变。同相对路径下 a.jpg/a.png、大小写/Unicode 别名及启用模式的生成文件/目录冲突在清理输出前拒绝。动态成功加入的图片也进入最终清单，complete 产品必须能逐图回读。CSV、manifest、导出引用同步保存实际路径。哈希仍用于完整性校验，旧 masks/ 产物无需迁移仍可读取。

预测诊断记录实际窗口矩形、名义 stride 和每个窗口的 padding／几何 trace。评估新增 `per_image_boundaries.csv`，记录每图每类边界样本和命中数，并输出空图标志及显式确认空图的前景响应率。

**评价：** 完整报告包括 metrics.csv、per_class.csv、per_image.csv、per_object_coverage.csv、per_image_boundaries.csv、原始/归一化 confusion_matrix*.csv、有界 confusion.pdf、coco_metrics.csv、适用时的 coco_id_map.json、summary.json、provenance 与 log。`metrics.csv` 含 `foreground_boundary_iou`（汇总）、其逐图中位数、`foreground_hd95_median_px`，以及前景 FN/FP 分解与 `foreground_fn_share`；`per_class.csv` 增加每类 Boundary IoU、HD95 与 FN/FP；`per_image.csv` 同时给出逐图值，便于排序最差图像。对象覆盖率仅计算与该真值对象同类别且有支持的预测，其他前景类别不算正确覆盖。缺失 truth 预测或真值像素无支持时输出 incomplete 摘要，不对缩小子集发布正式聚合。incomplete 的 per_image.csv 列出全部 missing/coverage_incomplete/available 图片及像素缺口；summary.json 记录缺失输出、coverage_incomplete_images 和 covered_images。每张请求图片均有 eligible/supported/missing 像素值：无预测图将全部有效真值面积计为缺失，完整图缺失为 0；返回值与 summary 总数均覆盖整份请求。联合 discovery 的报告位于 evaluation/，不改写预测状态。


**无监督 regions：** `otuformer downstream segment regions` 在输出根目录写出现有 prediction 产物（`prediction_manifest.json`、`class_map.json`、`labels/*.png` 与 `.support.json`、`regions/*.json`、`objects.csv`、`per_image.csv`），`task="regions"`，并附加 `coco_instances.*.json` 及带摘要认证的 `coco_exports`；跨图参考拟合额外写出 `prototypes.npz`（float32 centers 与精确 JSON 元数据及参考身份），复用加载该文件，单图模式不写。单图类别名为 `cluster-1`…，跨图为 `cluster-0001`…；COCO 单图使用一个 `discovered-region` 类别与 `image_local_cluster_id`，跨图使用 prototype 类别与 `prototype_id`；背景 0 不导出。区域分数是平均分配余弦经 `(mean_cosine + 1) / 2` 平移，不是校准概率。可选真值评价写出 Gate A 的 `metrics.csv`、`per_image.csv`、`per_class.csv` 与 `evaluation_provenance.json`；联合真值运行放在 `evaluation/`。日志为 `logs/downstream-segment-regions.log`；`reference_overlap` 与 `zero_unit_keys` 记录 in-reference key 与成功全背景查询。semantic/discover 预测运行也附加分开的 COCO 文件与带哈希 `coco_exports`；无该键的历史产物仍可读。使用 `--coco-mask-format polygon|both` 时，polygon 兼容文件为 `coco_instances.<representation>.polygon.json`，`exports` 键为 `<representation>.polygon`；内部孔洞会被确定性填平并记录 polygon fidelity 元数据，分开的 RLE 文件仍保持权威精确。可选 region 检查导出写出 `masked/`（`color` 为黑底类别彩色 cluster 图，`binary`/`color` 不需 RGB）、`overlay/`（`color-fill` 在原 RGB 上叠加半透明类别颜色与轮廓）和 `crops/`（`separate` 每个 cluster 连通组件一个 RGBA crop，或空间 sheet/megacrops）。crops 及依赖 RGB 的 overlay 或 `black` masked 图在 spatial cache 模式下必须显式提供 `--input-images-dir`。

**Exemplar 匹配：** 写出任务自有的 `manifest.json`、`predictions/predictions.jsonl`、`predictions/labels/*.png` 与 `predictions/support/*.png`，以及可选 `predictions/components/`、`predictions/coco/`、`predictions/crops/`、`predictions/masked/`、`predictions/overlay/` 载荷。必需行字段包括 `image_key`、尺寸、掩码/支持路径、`status`（`found` 或 `not_found`）、可空的 `score`/`score_basis`（`max-accepted-cluster-combined` 或 `candidate-support-fallback`）、组件、可选导出和诊断。组件分数/排名可空，按分数降序再按稳定组件 ID 排序；回退组件分数和排名为空。one-shot 运行还会在 `predictions/reference_results/` 下保存逐参考掩码，并报告参考级宏平均、分布和逐参考指标；在线评价在预测定稿后、写入 `.batch-resume/final.json` 前运行；缺少预测或预测支持未覆盖合格像素的真值行会产生显式 `incomplete` 的 `summary.json` 并省略完整汇总指标。固定 `evaluation/` 必需文件为 `summary.json`、`metrics.csv`、`per_image.csv`、`per_image_boundaries.csv`、`per_object_coverage.csv`、`evaluation_provenance.json`、`run_provenance.json`，可选 per-class/混淆和 COCO 报告；one-shot 运行省略汇总混淆/per-class 文件，并在 `reference_level` 中记录逐参考混淆/per-class 诊断。评价分别记录 `prediction_manifest_sha256`、计数声明、真值/预测图像数、`confirmed_empty_images`、真值概念实例数和导出的候选组件数；真值概念并集是主要掩码目标，组件到实例覆盖仅作诊断。

## 说明

### 空间融合方式

`semantic train` 与 `semantic predict` 接受有序多层 block 来源；`discover` 仍是单源并拒绝这些选项。`--feature-layers` 与 `--feature-layer-preset` 互斥。训练省略选择时默认 `last`；显式路径记录 `source_preset=null`；预测与续训继承拟合选择身份，显式冲突即使解析路径相同也拒绝。

`--feature-fusion single-stage` 在原始 patch 网格上、任务 head 之前一次性聚合所选层。单源只接受 `per-layer`（恒等）；多源默认 `concat`，也接受 `mean`（等宽平均）或 `weighted-sum`（每个来源一个学习的 softmax 权重，跨样本、通道和位置共享，初始相等）。`--feature-aggregation` 选择该组合，不兼容值会被拒绝。

`--feature-fusion same-grid` 用 1x1 卷积分别把每个来源投影到宽度 64，从最深层开始在原始 patch 网格上逐步加入更浅层投影，并在每次加入后应用残差 3x3 局部细化（`x + conv3x3(GELU(conv3x3(x)))`）。它要求至少两个等宽来源和 `per-layer` 聚合，输出保持原始 patch 网格。

`--feature-fusion multi-scale` 同样用 1x1 卷积分别投影到宽度 64，按浅到深来源排名分配从 4 递减到 0.5 的目标尺度（四个来源例如 4、2、1、0.5；网格四舍五入为整数且至少为 1），将各投影 resize 到目标网格，并从最深/最粗到最浅/最细使用相同残差细化逐级融合。输出为最浅/最细一级（最高为原始 patch 网格的 4 倍）；这些构造尺度不会增加 backbone 原生细节。它同样要求至少两个等宽来源和 `per-layer` 聚合。

head 的最终因子始终相对原始 patch 网格：`linear` 输出原始网格，`decoder` 输出 2x 或 4x。多尺度的 4x 输出会 resize 到该目标（`linear` 下采样回原始网格；`decoder` 2x 下采样到 2x，4x 跳过等尺寸 resize），不会放大到 16x。`same-grid` 与 `multi-scale` 即使冻结 encoder 也是非线性可训练融合，因此它们配 linear head 不是冻结原始特征的线性探针。融合参数与任务 head 一起保存并参与最佳状态选择；缓存只保存原始 per-layer 来源。

### 兼容性与恢复

semantic 训练与预测使用当前无版本的 `segment-head` 与 `segment-training-snapshot` 结构；历史编号 head/snapshot 会被拒绝并提示 `retrain with the current version` 或 `restart training with the current version`，需用当前版本重新训练。显式 `--spatial-input` 必须是当前无版本 per-layer spatial 产品，带有记录的 `whole-specimen-pad` 视图元数据、等宽来源和精确来源身份；融合、启用 L2、重排或元数据不完整的产品会被拒绝并提示 `re-extract features`，需重新提取。预测与续训恢复拟合的选择与融合配方，显式冲突在激活输出前失败。预测恢复日志把完整 `{feature, recipe}` 绑定为 `semantic_fusion_binding`；缺失或变化会在激活前拒绝并要求使用新输出目录。discover 与离线预测产品评价保持原有契约。

- **Exemplar 匹配路线与边界：** 使用共享 regions 特征解析器默认值（`teacher`、backbone 归一化、`single-stage`、固定 `per-layer`/`mean`/`concat`；拒绝学习型、`weighted-sum`、`same-grid`、`multi-scale` 和 `--region-resolution`）。官方路线使用原始/去偏通道 L2 归一化特征，前向相似度 `> 0` 仅在为空时回退到 `> 90 分位`，后向最近参考投票 `ceil(S/2)`，原始空间平均连接余弦聚合（`tau=0.6`，距离阈值 `0.4`），面积权重乘以跨图与图内相似度并严格 `> 0.2` 合并阈值（包含种子），双线性 `align_corners=False` 定稿并严格 `> 0.5` 阈值且不使用 CRF；最终空掩码报告 `not_found` 并提供全图支持。位置去偏使用 ImageNet 归一化零输入、SVD `U[:, :s]`、数值秩容差 `max(D,P)*eps(dtype)*sigma_max`，候选秩为 `500`（合法时）、`floor(D/8)`、`floor(D/4)`、`floor(D/2)`；秩校准优先级为独立验证、留一参考、单参考显式未校准回退，并记录范围/条件集复用与省略原因。分数融合是非官方扩展并单独标识。框支持使用裁剪后的半开原图像素中心；点支持经共享几何映射后按 `floor(value+0.5)` 取整并夹取网格范围；`--counts-reference` 需要 `--export-components` 与 `--counts-reference-semantics candidate-components`。在线续跑绑定请求/参考/校准源摘要，持久化认证的已解析身份，仅复用经产品重读验证的行，失效已附加评价，并只在产品与评价清单完整后发布；离线评价拒绝推理专用选项与 `--resume`。可选 COCO 导出附加写入 `predictions/coco/`；裁剪/掩码图/叠加图在需要时从 `--input-images-dir` 读取 RGB。这些都是冻结特征研究输出，不构成检测或实例分割声明。

### 无监督区域发现

patch 模式对冻结空间 patch 描述子聚类；Part-DINO 模式尽量贴近论文仅结构全局 prototype 配置（四方向灰度 RAMP、仅前景 entry-priority watershed、小区域吸收、仅在 prototype 拟合阶段的 cosine average-linkage 上限，然后池化描述子聚类）。RAMP 使用项目自有 float64 线性插值与 forward-replicate/inverse-zero 边界，是项目数值契约，不是 OpenCV 定点等价。发现的 cluster 是区域分组，不是目标实例或生物部位标签；全图 patch 模式可能聚类背景，仅为探索。细长结构可能落在 patch 中心之外；图像可用单元数不等同标本计数，逐图 Hungarian 匹配不能证明跨图语义一致。

- **Prototype 生命周期：** 单图模式在可用单元上拟合局部 K-means，每图至少需要 K 个单元；跨图模式从采样参考行拟合一套 prototype 后预测查询，仅在拟合阶段施加原子区域上限；`--prototypes` 加载兼容保存产物，省略数值选项从产物继承，显式冲突在输出前拒绝。零可用单元的查询图像按全背景成功（`zero_unit_keys`）；局部图少于 K 个单元记为行失败。参考重叠记录为 in-reference，不代表独立泛化。
- **评价范围：** 正式区域评价覆盖所声明总体中的每个真值有效像素。complete 行包含 void/crowd/conflict 之外的已知背景；partial/unknown 行仅为 annotated-only，背景未知；显式 partial/unknown 状态优先于全局声明。预测 support 必须覆盖每个真值有效像素，否则覆盖不完整且不缩小分母。NMI/ARI/AMI 要求至少两个像素、两个真值类别与两个预测标签；purity 与 Hungarian matched IoU/Dice 对任意正有效像素集有定义，使用按图分层分母且未匹配槽贡献 0。局部 pooled 指标使用复合 `(image_key, local_label)` 身份，跨图使用 prototype ID，未定义单元格为空并带原因码而非 0。
- **依赖与 COCO：** COCO 真值/前景与语义/发现/区域导出需要现有可选 `annotations` extra（`pycocotools`）；缺失依赖按安装指引失败。COCO 掩码为压缩 RLE，绝不多边形化，并带确定性扩展身份（`candidate_id`、`component_id`、`image_local_cluster_id`、`prototype_id`）。语义或发现区域导出不代表标准 COCO 实例 AP。

### 通用说明

- **冻结模型与 loss：** 训练拟合配置的任务 head（默认一个 1x1 多类 linear head），使用 CE+Dice，minibatch 内合并有效像素。所选类别 overlap、crowd/void 不变成背景。每个前景类别须有训练像素。best 需要验证真值有预测支持，并采用所选验证指标（默认 foreground mIoU）。
- **几何：** view/patch geometry 与 coverage 控制源空间重建，padding 和未观察像素不投票为背景。sliding 先平均有支持的 logits，再 argmax，并从最终原图 labels 提取同类 region；不直接相加 tile 离散计数。
- **计数：** discovery candidates、semantic regions、粘贴对象和真实个体不同，解剖部位不能相加当虫数。离线 connectivity 可重算 counts，不能创造概率分数；AP 使用已保存 scored regions。
- **指标：** pixel IoU/Dice 与局部 boundary 诊断使用有效且有支持像素。Boundary IoU 按 Cheng et al.：内边界带 = mask 减去其被 2% 对角线（至少 1 像素）腐蚀的结果；汇总值对所有类别与图像累积交集/并集，`boundary_iou_band_px` 给出带宽中位数。HD95 是两侧边界带之间对称的第 95 百分位表面距离，取已定义图像的中位数（`foreground_hd95_images`）；单侧为空时为 N/A，比较时需同图数。这些值不用于推导计数。COCO segmentation AP/AR 使用原始实例、排名 mask、官方 crowd/area 规则及 maxDets=1,10,100。检测面积分组来自 RLE 而非大 bbox。评价内部正 GT ID 有持久原 annotation ID 映射。空/不可用分组为 N/A；custom void 使实例真值未知时正式 AP 为 N/A，不篡改协议。
- **验证与安全：** 输入/身份校验先于破坏性输出准备。原地恢复检查 marker 和所有受管写路径，含临时文件、逐轮指标、曲线和 log。逐轮指标只含完整 epoch；中断从最后完整且可验证 snapshot 继续，不恢复任意半步 optimizer 状态。当前格式不匹配会在写输出前失败并给出重新训练/续训或重新提取提示。`--early-stopping-patience`、`--save-every-epochs` 与 `--resume` 同属 `Validation and checkpoints` 面板，不再有独立的 recovery 面板。
- **失败与退出码：** 0 完成；1 部分预测、评价 incomplete 或预检后的运行失败；2 无效预检；130 中断。逐图失败保留成功产品和 retry。即使较小 truth 清单评价覆盖完整，只要联合预测有错误，整个 run 仍为 partial。中断/未 finalized 不宣称完成；此映射与 classify 当前运行异常映射不同。



### 批量推理续跑

推理模式的 `discover` 和 `semantic predict` 支持布尔 `--resume`：重复原命令，提供相同输入、分析参数和 `--out-dir`，添加 `--resume`，不要同时用 `--overwrite`。训练仍是 `semantic train --resume SNAPSHOT`；离线 `discover --predictions` 和 `semantic evaluate` 不支持批量续跑。

新运行自动保留私有 `.batch-resume/` 状态，会增加磁盘占用；保留它才能恢复。同一目录只允许一个写入进程。没有该状态的旧产物仍能读取和评价，但不能自动接续。当前私有状态为带单元内容校验的 v2，旧 v1 状态需要使用新输出目录。源图/checkpoint/head/cache/真值身份、有序请求键、类别、TTA/细化、过滤、分组和导出模式必须匹配。允许更换设备、编码批大小、worker 和 CPU 预算，不保证跨设备逐位一致。

健康数值预测跳过推理，失败图片重试。显式选择的图片首次缺失时，可补回到原引用位置，首次完整读到的字节只绑定一次；已经绑定的字节即使曾解码失败，也不能替换。数值恢复记录也保存实际消费的源摘要：绑定文件丢失时先核对该记录；若两份私有记录均丢失，须核对前次最终回执认证的清单。已发布图片的身份无法验证时需启动新运行。请求或已绑定字节变化时在写输出前拒绝。最终按原请求图片顺序重建 CSV 和清单，动态别名按原请求源顺序、再按别名键排列，同图对象顺序不变，即使部分重算也不重复或打乱对象；全部成功后移除过期 retry.csv。联合 discovery 还绑定外部 void-mask 的内容，字节变化时在写入前拒绝。

mask/support/regions 与显示导出分开记录。仅导出缺失或损坏时，从健康预测补图而不重复编码；数值重算导致三项摘要任一变化时，重建该图全部导出，清理已记录且已消失对象的受管文件，保留无关文件；最终发布回执只认证正式产物、已登记导出和受管评价报告，逐项核对数值文件和导出文件的既有摘要，并要求本次评价应生成的报告齐全。裁图 RGB/alpha/源位置和 RGBA 检查图背景语义不变。discover 附带评价中断后复用推理结果并重试评价。联合修复开始前先把旧评价标为 incomplete 并移除受管报告，避免中断后留下 complete 的过期指标；无关文件保留。原请求未完成仍保持 partial，包括仅生成动态别名但未完成原请求键的情况。

### 指标怎么用

- **mIoU / mDice（像素）**：默认工作指标，也是 `--select-by` 的默认选模依据；跨 run 可比，但对细结构不敏感，因为少数细腿只占很少像素。
- **Boundary IoU**：轮廓质量的主指标（2% 对角线内边界带，见 §12）。当两个 run 的 mIoU 接近但边界不同时以它为准；带宽随对角线变化，跨分辨率比较要看 `boundary_iou_band_px`。
- **HD95**：以像素为单位的对称 95 百分位带间距离，等于"最差的 5% 边界差多少像素"。它与 token 尺寸同量级，适合回答"离像素级还差多远"；单侧为空时为 N/A，比较时必须对齐 `foreground_hd95_images`。
- **FN / FP / `fn_share`**：错误构成。`fn_share` 会随 FP 增长而下降，永远不要单独读它；先看绝对 FN/FP 与前景 precision/recall，再判断是漏还是多。
- **AP / AP50**：实例口径（`coco_metrics.csv`），回答"检测与排序是否成立"；像素指标回答"掩膜有多准"。AP50 在本数据上已饱和，区分力来自 AP(0.5:0.95)。
- **per_image.csv**：逐图值，用来找最差的图与判断改善是否集中；汇总值可能被少数图主导，报告时应给逐图差值。
- **口径提醒**：`per_object_coverage.csv` 是"真值目标被覆盖多少"（召回视角），不是逐候选精度；discover 的 Boundary IoU/HD95 是**候选并集**轮廓，不是单候选质量。
