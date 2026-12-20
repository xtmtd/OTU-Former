# otuformer downstream segment semantic predict

[English](downstream-segment-semantic-predict.md) | [中文](downstream-segment-semantic-predict.cn.md)

## 目的

在选中图片上运行已拟合 semantic head，并发布任务自有预测产品：原图坐标无损类别 mask、显式 support、带分数区域 RLE 与 provenance。预测恢复拟合的 feature branch、selector、融合配方、norm 与网络尺寸；它绝不训练模型。

## 示例

```sh
# 源空间 tile 保持拟合网络尺寸并平均重叠 logits
otuformer downstream segment semantic predict --head parts-fit/head.pth --checkpoint ssl.pth --input-images-dir images --input-data test.csv --inference-mode sliding --tile-size 1024 --tile-overlap 0.25 --save-object-crops separate --out-dir tiled
# 丢弃低置信度与过小区域；被拒像素变成背景
otuformer downstream segment semantic predict --head parts-fit/head.pth --spatial-input cache --refine-boundaries none --min-region-score 0.8 --min-region-area-fraction 0.001 --out-dir filtered
```

提供已拟合的 `--head` 与恰好一个匹配来源（`--checkpoint` 加图片，或兼容 `--spatial-input` 缓存）。显式 feature selector/fusion 控制必须匹配已拟合 head；省略值继承其保存身份。

## 参数

### 数据输入与身份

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

### `--connectivity`

- **用途:** 可选 4 或 8。predict 从最终原图 class PNG 提取同类 connected regions，改变 counts 与有分数的 region 列表，不改 PNG。evaluate 省略时沿用产品设置；override 只重算 counts，AP 仍使用保存的 scored regions。

离线重算 count 不创造概率分数；pixel metrics 和 discovery proposal connectivity 独立。

- **适用:** `predict`, `evaluate`, `exemplar`
- **类型/默认值/取值:** `predict` 为 `int`（默认 `8`）；`evaluate` 为 `int`（默认 `none`）。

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

### 设备选择与并行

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

### `--resume`

- **用途:** 在 `--out-dir` 中利用已认证恢复状态继续同一请求；与 `--overwrite` 不兼容，且只允许一个写者。

`segment` 预测/评价从已校验状态恢复；训练从可恢复快照恢复。恢复绝不把未完成运行报告为 complete。

- **适用:** `semantic train`, `semantic predict`, `semantic evaluate`
- **类型/默认值/取值:** `bool`；默认 `false`。
- **约束/影响:** 复用前校验请求/来源/条件身份不变，在输出激活前拒绝改变或外来状态，并只复用已认证的完成行。`--resume` 与 `--overwrite` 不兼容。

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

### `--save-object-crops`

- **用途:** 必须显式传值：`--save-object-crops separate` 为每个 discovery candidate、semantic region 或 region cluster 连通组件独立保存 tight RGBA PNG；`--save-object-crops sheet` 按原图相对位置合并全部 region 并取联合紧边界；`--save-object-crops megacrops --megaregion-distance-px 5` 对每个距离分组分别这样导出。省略或 none 不导出，旧的裸参数写法会报错。所有启用模式均需要原始 RGB；缓存模式必须配 --input-images-dir 并通过图像 hash 校验。

sheet 与 megacrops 保留原图相对位置、RGB 原始像素和 mask 并集透明度，不重新排列、不缩放、不填缝、不加文字。一个 region 保持原裁剪，没有 region 时不生成图片。`group/a.jpg` 的 sheet 为 `crops/group/a.png`，megacrops 为 `crops/group/a-megaregion-0001.png` 等，separate 仍为 `crops/group/a-<object_id>.png`。合并导出条目保留原图偏移，`sheet_bbox_xywh` 表示对象在合并裁剪中的位置；megacrops 还记录 `megaregion_id`。objects.csv 保留原图偏移和共享裁剪路径。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `str`; 默认 `none`。取值： `none | separate | sheet | megacrops`。

### `--megaregion-distance-px`

- **用途:** 按最近前景像素中心的欧氏距离跨类别融合，包含阈值边界，并允许传递合并：A 接近 B、B 接近 C 时三者归为一组。距离 2 可跨过直线上的一个背景像素；0 仅合并重叠 mask。不改数值 mask、RLE、透明度、分数或原始计数。碎片链可能将相邻虫子合并，因此不保证等于真实虫子数。

预测/评估 `per_image.csv` 在 region/candidate 计数旁新增 `megaregion_count` 和 `megaregion_distance_px`。regions JSON 记录阈值及每组 ID、成员对象 ID、原图 bbox。评估使用产物保存的距离（旧产物默认 5.0）及评估所用 connectivity，现有 count-reference 指标继续使用 region/candidate 数。指标 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类；已有指标名与数值不变，混淆矩阵仍按类别顺序。

保留候选重叠；semantic 部位按 region 裁剪，不以总数解释 specimen 数。模式记录在 provenance 中，不改变数值 mask、RLE、分数或计数。拼图仅用于查看，不能当作原图坐标掩膜或测量输入。

- **适用:** `discover`, `predict`, `regions`, `exemplar`
- **类型/默认值/取值:** `float`; 默认 `5.0`。取值： 有限非负浮点数，单位为原图像素。帮助与示例中紧跟 `--save-object-crops`；即使 crop 为 none，也控制分组计数。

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

- **模型与来源：** `--head` 恢复拟合的 branch、selector、融合配方、norm 与网络尺寸。需要恰好一个 `--checkpoint` 或 `--spatial-input`；缓存预测只支持整图推理。
- **目标选择：** `--input-data` 选择带 `image` 列的行；图片键必须与缓存/产品键精确匹配。`--categories` 在预测后把完整保存类别 schema 过滤为精确名称而不重编号通道。
- **推理控制：** `--inference-mode sliding` 使用 `--tile-size`/`--tile-overlap` 进行源空间 tiling；`--tta-scales` 平均逐尺度 softmax 概率；`--refine-boundaries guided` 运行 RGB-luma guided filter，因此需要原始 RGB 像素。
- **区域过滤与导出：** `--min-region-score` 与 `--min-region-area-fraction` 丢弃低置信度/过小同类别区域并将被拒像素变为背景，使 mask、区域、计数与 crop 保持一致。`--save-object-crops`、`--save-masked-image` 与 `--save-overlay` 需要已验证 RGB；COCO 导出是附加视图。

## 输出

- 在 `--out-dir` 发布最终化任务自有预测产品，包含无损类别 PNG、显式 support、带分数 RLE 区域、`prediction_manifest.json`、provenance 与完成元数据。
- 使用 `--categories Head` 时，未选标签在发布预测输出中成为背景，同时保留完整 class map 与 support；provenance 记录保留名称与过滤范围。
- 预测 journal 记录 `semantic_fusion_binding = {feature, recipe}`；冲突、旧或改变的绑定在激活前拒绝并提示使用新输出目录。
- RGB 检查导出（`masked/`、`overlay/`、`crops/`）只是显式视图；二进制 mask 不需要 RGB，crop 模式需要已验证 RGB。

## 说明

- Head 最终因子基于原始 patch grid；decoder 因子 2x/4x 与 fusion 输出缩放到线性 grid，不会意外二次放大。
- 使用缓存时提供已验证的 `--input-images-dir` 或显式选择 `--refine-boundaries none`；guided refinement 需要原始像素。
- 只有显式 `--head-arch linear` 作为线性 probe 运行；保存的 decoder head 绝不被重新解释为线性 head。Fusion 支持 `single-stage` 固定 `per-layer`/`mean`/`concat`；`same-grid`、`multi-scale` 与 `weighted-sum` 配方不会被静默当作线性预测接受。
- 不要声称生成了未请求的可选输出或把编辑过的 mask 与旧 RLE 分数组合；更改输入或配方时使用新输出目录。
