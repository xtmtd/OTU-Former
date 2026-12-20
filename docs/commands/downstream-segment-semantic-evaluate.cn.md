# otuformer downstream segment semantic evaluate

[English](downstream-segment-semantic-evaluate.md) | [中文](downstream-segment-semantic-evaluate.cn.md)

## 目的

离线读取最终 semantic 预测产品，并对照显式真值行评分。评价不构建模型、不打开 RGB；缺少预测 support 或缺少真值图片会使正式覆盖不完整，而不是缩小分母。报告将重叠、边界质量、距离与计数/空图语义分开。

## 示例

```sh
# 离线 connectivity 只改计数；AP 仍用原始打分的区域
otuformer downstream segment semantic evaluate --predictions tiled --truth-data test.csv --coco-instances parts.json --assume-annotations-complete --connectivity 4 --out-dir tiled-eval
```

通过 `--predictions` 传入最终预测产品，通过 `--truth-data` 传入精确真值行，并通过 `--coco-instances` 传入配对 COCO 注释。离线评价拒绝 checkpoint、缓存、feature/运行编码选项、训练选项、导出与 `--resume`。

## 参数

### 数据输入与身份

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

### 任务配置与算法

### `--counts-reference`

- **用途:** 真值 CSV 的计数列，仅用于 candidate-component 计数比较；语义内部固定为 `candidate-components`（没有单独语义选项），比较保留的已导出 candidate components，不得比较目标图片数、合并 concept mask 或未经验证的真值实例数。

在线推理提供 `--counts-reference` 会自动启用持久化 candidate-component 导出并需要配对真值数据。离线 `--predictions` 评价不能修改输入产品：除非已有产品 manifest 声明 component 导出且所有行校验通过，否则在输出激活前拒绝；真值数据必须包含该计数列。

- **适用:** `discover`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `str`；默认 `none`。
- **约束/影响:** `--connectivity` 只控制组件划分，不改变匹配或概念 mask。计数声明以语义 `candidate-components` 写入 manifest/报告；任何其他声明都拒绝。

### `--connectivity`

- **用途:** 可选 4 或 8。predict 从最终原图 class PNG 提取同类 connected regions，改变 counts 与有分数的 region 列表，不改 PNG。evaluate 省略时沿用产品设置；override 只重算 counts，AP 仍使用保存的 scored regions。

离线重算 count 不创造概率分数；pixel metrics 和 discovery proposal connectivity 独立。

- **适用:** `predict`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `predict` 为 `int`（默认 `8`）；`evaluate` 为 `int`（默认 `none`）。

### `--boundary-tolerance-px`

- **用途:** 原图像素单位的正整数边界匹配容差，用于 `boundary_precision`/`recall`/`f1` 与 `per_image_boundaries.csv`；省略时每张图取 max(1, floor(0.0025 × 对角线 + 0.5))。这是严格局部诊断，与 COCO 实例匹配 IoU 阈值无关。

自动值随每图对角线变化；显式值为所有图固定相同像素距离。该容差与 Boundary IoU 无关，后者固定使用自身 2% 对角线的带宽（见指标说明）。

- **适用:** `discover`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `int`; 默认 `none`: max(1, floor(0.0025 * hypot(W,H) + 0.5))。

### 设备选择与并行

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

- **已保存预测产品：** `--predictions` 必须是带 manifest、无损 mask、support、RLE 与摘要的最终预测目录；中断或内部矛盾的编辑产品被拒绝，不会当作完整产品接受。
- **真值选择：** `--truth-data` 选择带 `image` 的精确评价行；`--coco-instances` 提供 COCO mask。自动读取 `annotation_status=complete`，否则提供 `--assume-annotations-complete`；`confirmed_empty=true` 声明空行，`void_mask` 标记忽略像素。
- **范围：** `--categories` 选择报告类别/前景平均，同时仍加载完整 schema 真值；per-class 报告包含背景加所选前景行。未知名称在清理前拒绝，重复名称按保存 schema 顺序解析。
- **Connectivity 与计数：** `--connectivity 4|8` 只改组件划分与计数报告，不改原始打分区域/AP。`--counts-reference` 要求固定 `candidate-components` 语义以及已加载产品中导出的组件。

## 输出

- 在 `--out-dir` 写入 `summary.json`、`metrics.csv`、逐图与边界表、逐对象覆盖、请求时的 COCO/混淆/per-class 报告，以及与预测 manifest 绑定的 provenance。
- 按类别和图片报告像素 IoU/Dice、Boundary IoU（对角线 2% 内带）、HD95 表面距离与 false-negative/false-positive 拆分，并给出计数类型与空图语义。
- 缺少 support 或真值行会产生显式不完整报告且不提供完整汇总指标；失败留下部分运行，绝不报告完整 receipt。
- 输出评价目录必须与输入产品分离；`--overwrite` 不允许把评价写入输入产品内部。

## 说明

- 正式检测 AP 默认保留 `maxDets=1,10,100` 以保持报告可比；候选组件计数仍与实例计数、目标图片计数分开。
- `--categories` 过滤报告类别/前景平均但不重训也不重编号；Head 预测成另一类别仍计为 false positive，Head 真值预测成另一类别计为 false negative。
- 不完整标注行是 unknown 而非确认负例；只有显式 partial/unknown 规则适用于对应局部场景，semantic 真值仍要求完整所选类别监督。
- 评价指标是软件暴露的测量；不隐含阈值迁移或非线性标定。
