# `otuformer downstream detect`（目标检测）

[English](downstream-detect.md) | [中文](downstream-detect.cn.md)

## 目的

基于 OTU-Former SSL 空间特征的轴对齐目标检测，类别词表驱动整虫或指定部位，不包含生物学任务开关。工作流训练 EMA 选择的检测头、发布可恢复框与可选叠加图，并离线评估已保存预测，无需加载编码器。不预测 mask、旋转框、切片、自动划分或拆分生成。

## 示例

```bash
otuformer downstream detect train --checkpoint ssl.pth --input-images-dir images \
  --train-data train.csv --val-data val.csv --coco-instances instances.json \
  --assume-annotations-complete --feature-layer-preset distributed4 \
  --feature-fusion multi-scale --detection-level-policy selected --out-dir detect-fit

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

### `--train-data`

- **适用命令：** `train`
- **用途：** 训练选择 CSV，使用相对 `image` 路径，可含 `id`、完整性状态与分组列。
- **类型/默认值/取值:** `Path`；必填.

### `--val-data`

- **适用命令：** `train`
- **用途：** 验证选择 CSV，类别词表必须与训练一致，图像、内容和分组与训练互斥。
- **类型/默认值/取值:** `Path`；必填.

### `--coco-instances`

- **适用命令：** `train、evaluate`
- **用途：** COCO 实例 JSON，为选择和评估提供声明的 bbox 真值与类别名称。
- **类型/默认值/取值:** `Path`；必填.

### `--categories`

- **适用命令：** `train、predict、evaluate`
- **用途：** 可重复的精确类别名称：训练时定义拟合类别；预测时在全局上限与分数下限之后过滤且不补位；评估时必须匹配保存的产品类别词表。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--assume-annotations-complete`

- **适用命令：** `train、evaluate`
- **用途：** 当行缺少 `annotation_status=complete` 时确认所选类别标注完整；显式 partial/unknown 行仍会失败。
- **类型/默认值/取值:** `bool`；默认 `false`.

### `--input-bbox-format`

- **适用命令：** `train、evaluate`
- **用途：** 声明的 COCO bbox 约定：`xywh`（默认）、`xyxy` 或带歧义检查的 `auto`。
- **类型/默认值/取值:** `str`；默认 `xywh`.

### `--group-column`

- **适用命令：** `train`
- **用途：** 可选标本或分组列；训练/验证在提供时要求分组互斥，缺失分组不能证明独立性。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--head`

- **适用命令：** `predict`
- **用途：** 已拟合的检测头 `head.pth`；强制校验其配方、类别、特征契约与融合绑定。
- **类型/默认值/取值:** `Path`；必填.

### `--input-data`

- **适用命令：** `predict`
- **用途：** 可选预测选择 CSV，包含相对 `image` 路径；省略时按排序后的相对路径扫描 `--input-images-dir`。
- **类型/默认值/取值:** `Path`；默认 `none`.

### `--predictions`

- **适用命令：** `evaluate`
- **用途：** 已保存检测预测产品目录；离线评估不打开编码器或空间来源。
- **类型/默认值/取值:** `Path`；必填.

### `--truth-data`

- **适用命令：** `evaluate`
- **用途：** 真值选择 CSV，列出精确有序的评估图像。
- **类型/默认值/取值:** `Path`；必填.

### `--checkpoint`

- **适用命令：** `train、predict`
- **用途：** OTU-Former SSL 或检查点来源；需要 `--input-images-dir`，不能与 `--spatial-input` 同时使用。
- **类型/默认值/取值:** `Path`；默认 `none`.

### `--spatial-input`

- **适用命令：** `train、predict`
- **用途：** 已完成且兼容的逐层空间产品；拒绝图像增强、编码器调参和 TTA，且需要匹配在线来源或特征契约。
- **类型/默认值/取值:** `Path`；默认 `none`.

### `--input-images-dir`

- **适用命令：** `train、predict`
- **用途：** 原始图像根目录；在线编码必需，预测时用于读取图像清单和叠加 RGB。
- **类型/默认值/取值:** `Path`；默认 `none`.

### `--feature-branch`

- **适用命令：** `train、predict`
- **用途：** 检查点分支：teacher（默认）或 student；预测时必须与拟合头契约匹配。
- **类型/默认值/取值:** `str`；默认 `teacher`.

### `--feature-layers`

- **适用命令：** `train、predict`
- **用途：** 有序完整 transformer 块路径，例如 blocks.2,blocks.11；与预置互斥。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--feature-layer-preset`

- **适用命令：** `train、predict`
- **用途：** 空间来源预置：last、last4 或 distributed4；与显式层列表互斥。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--feature-norm`

- **适用命令：** `train、predict`
- **用途：** 特征归一化：backbone（默认）或 none。
- **类型/默认值/取值:** `str`；默认 `backbone`.

### `--feature-aggregation`

- **适用命令：** `train、predict`
- **用途：** 空间融合聚合：per-layer、mean、concat 或 weighted-sum；需与融合模式和来源数兼容。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--feature-fusion`

- **适用命令：** `train、predict`
- **用途：** 空间融合模式：single-stage（默认）、same-grid 或 multi-scale；预测时覆盖必须匹配拟合头配方。
- **类型/默认值/取值:** `str`；默认 `single-stage`.

### `--extract-size`

- **适用命令：** `train`
- **用途：** 网络输入边长或 auto；必须通过原生 patch 网格校验；预测继承拟合头尺寸而不接受覆盖。
- **类型/默认值/取值:** `str`；默认 `auto`.

### `--detection-level-policy`

- **适用命令：** `train`
- **用途：** 检测层读取策略：all（全部层）、selected（默认选中层）或 budget（确定性预算池化）。
- **类型/默认值/取值:** `str`；默认 `selected`.

### `--detection-levels`

- **适用命令：** `train`
- **用途：** 可重复的有序阶段索引；仅在 `--detection-level-policy selected` 时有效。
- **类型/默认值/取值:** `int`；默认 `none`.

### `--detection-token-budget`

- **适用命令：** `train`
- **用途：** 选中层的空间位置总预算；仅在 `--detection-level-policy budget` 时有效。
- **类型/默认值/取值:** `int`；默认 `4096`.

### `--num-queries`

- **适用命令：** `train`
- **用途：** 一对一查询容量；训练一对一多分支容量固定为 1500。
- **类型/默认值/取值:** `int`；默认 `300`.

### `--learn-query-content`, `--no-learn-query-content`

- **适用命令：** `train`
- **用途：** 学习查询内容库（默认）或使用选中的候选特征作为脱离梯度的查询内容。
- **类型/默认值/取值:** `bool`；默认 `true`.

### `--learning-rate`

- **适用命令：** `train`
- **用途：** 检测头与融合的 AdamW 学习率；有限且为正。
- **类型/默认值/取值:** `float`；默认 `0.0001`.

### `--weight-decay`

- **适用命令：** `train`
- **用途：** AdamW 权重衰减；有限且非负。
- **类型/默认值/取值:** `float`；默认 `0.0001`.

### `--max-epochs`

- **适用命令：** `train`
- **用途：** 包含续训已完成轮次的总训练轮数；正整数。
- **类型/默认值/取值:** `int`；默认 `50`.

### `--lr-schedule`

- **适用命令：** `train`
- **用途：** 共享学习率日程：constant（默认）或 warmup-cosine。
- **类型/默认值/取值:** `str`；默认 `constant`.

### `--warmup-epochs`

- **适用命令：** `train`
- **用途：** 线性预热长度，以有限小数轮数表示；仅与 cosine 日程一起使用。
- **类型/默认值/取值:** `float`；默认 `0.0`.

### `--trainable-blocks`

- **适用命令：** `train`
- **用途：** 训练以最后消费来源块结尾的后 N 个完整块；0 冻结编码器，正数需要在线检查点。
- **类型/默认值/取值:** `int`；默认 `0`.

### `--backbone-learning-rate`

- **适用命令：** `train`
- **用途：** 可训练骨干块的学习率；省略时为一成检测头学习率，且需要正 trainable-blocks。
- **类型/默认值/取值:** `float`；默认 `none`.

### `--select-by`

- **适用命令：** `train`
- **用途：** 验证选择指标：ap（默认）或 ap50，使用固定 EMA 解码与官方 COCO bbox AP。
- **类型/默认值/取值:** `str`；默认 `ap`.

### `--early-stopping-patience`

- **适用命令：** `train`
- **用途：** 连续多少个验证未提升轮次后停止；省略表示关闭。
- **类型/默认值/取值:** `int`；默认 `none`.

### `--save-every-epochs`

- **适用命令：** `train`
- **用途：** 周期快照间隔轮数；每个完成轮次也会写出成对实时/EMA 快照。
- **类型/默认值/取值:** `int`；默认 `10`.

### `--augmentation`

- **适用命令：** `train`
- **用途：** 训练图像增强：none（默认）或 conservative（检测顺序翻转与光度系数）；需要在线检查点。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--long-tail`

- **适用命令：** `train`
- **用途：** 长尾损失加权：none（默认）或 cb-drw，仅作用于匹配正样本 VFL 项。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--drw-start-fraction`

- **适用命令：** `train`
- **用途：** CB-DRW 斜坡前占计划更新数的比例；需要 `--long-tail cb-drw`。
- **类型/默认值/取值:** `float`；默认 `0.2`.

### `--drw-ramp-fraction`

- **适用命令：** `train`
- **用途：** CB-DRW 斜坡占计划更新数的比例；需要 `--long-tail cb-drw`。
- **类型/默认值/取值:** `float`；默认 `0.1`.

### `--tta-scales`

- **适用命令：** `predict`
- **用途：** 可重复的额外原生 patch 边长，用于串行多尺度 TTA；拒绝重复与基础尺寸。
- **类型/默认值/取值:** `int`；默认 `none`.

### `--min-score`

- **适用命令：** `predict`
- **用途：** 包含式持久化分数下限，范围 [0,1]，默认 0.001。
- **类型/默认值/取值:** `float`；默认 `0.001`.

### `--max-detections`

- **适用命令：** `predict、evaluate`
- **用途：** 每图最终输出上限，在类别过滤之前应用；正整数。
- **类型/默认值/取值:** `int`；默认 `100`.

### `--nms-iou`

- **适用命令：** `predict`
- **用途：** 多尺度 TTA 的类别感知硬 NMS IoU 阈值，范围 [0,1]。
- **类型/默认值/取值:** `float`；默认 `0.5`.

### `--save-overlay`

- **适用命令：** `predict`
- **用途：** 叠加图导出：none（默认）或 color，使用原始 RGB 绘制源坐标框。
- **类型/默认值/取值:** `str`；默认 `none`.

### `--output-bbox-format`

- **适用命令：** `predict`
- **用途：** `detections.csv` 显示框格式：xywh（默认）或 xyxy；规范 COCO 输出保持 xywh。
- **类型/默认值/取值:** `str`；默认 `xywh`.

### `--score-threshold`

- **适用命令：** `evaluate`
- **用途：** 诊断工作点分数阈值，范围 [0,1]；不改变官方 AP，也不选择阈值。
- **类型/默认值/取值:** `float`；默认 `0.5`.

### `--iou-threshold`

- **适用命令：** `evaluate`
- **用途：** 诊断工作点 IoU 阈值，范围 [0,1]；官方 AP 使用 COCO 0.50:0.95。
- **类型/默认值/取值:** `float`；默认 `0.5`.

### `--max-dets`

- **适用命令：** `evaluate`
- **用途：** 可重复的官方 COCO maxDets，三个严格递增正整数；省略默认 1,10,100，且最后值不超过预测上限。
- **类型/默认值/取值:** `int`；默认 `none`.

### `--device`

- **适用命令：** `train、predict`
- **用途：** 设备请求：auto、cpu、cuda 或 mps；当前检测训练与在线预测要求解析为 CPU。
- **类型/默认值/取值:** `str`；默认 `auto`.

### `--batch-size`

- **适用命令：** `train、predict`
- **用途：** 训练批量或预测记录的批量参数；正整数。
- **类型/默认值/取值:** `int`；默认 `32`.

### `--num-workers`

- **适用命令：** `train、predict`
- **用途：** 批量在线特征视图的图像准备 worker 数；非负整数。固定空间产品无需图像准备 worker。
- **类型/默认值/取值:** `int`；默认 `4`.

### `--cpus`

- **适用命令：** `train、predict、evaluate`
- **用途：** 数值运算 CPU 线程预算；正整数，独立于图像 worker。
- **类型/默认值/取值:** `int`；默认 `8`.

### `--seed`

- **适用命令：** `train、predict`
- **用途：** 非负随机种子，用于初始化、顺序、去噪与增强。
- **类型/默认值/取值:** `int`；默认 `42`.

### `--resume`

- **适用命令：** `train、predict`
- **用途：** 训练时指向检测训练快照并验证绑定；预测时为布尔续跑开关并复用健康数值单元；均不能与 overwrite 同用。
- **类型/默认值/取值:** `Path`（叶子 `train` (默认 `none`); `bool`（叶子 `predict` (默认 `false`).

### `--out-dir`

- **适用命令：** `train、predict、evaluate`
- **用途：** 输出目录：训练头/快照/日志/曲线、预测产品、或离线评估报告。
- **类型/默认值/取值:** `Path`；必填.

### `--overwrite`

- **适用命令：** `train、predict、evaluate`
- **用途：** 预检后清空已有非空输出目录；与 resume 互斥。
- **类型/默认值/取值:** `bool`；默认 `false`.

## 输入

- 训练需要显式训练与验证选择 CSV 以及一个匹配的 COCO 实例来源；每张选择图像必须匹配 COCO 图像记录并声明完整性，真正负样本还需 `confirmed_empty=true`。
- 在线预测使用一个匹配检查点来源和原始图像根目录；兼容的固定空间产品仅支持单视图，并拒绝增强、编码器调参和 TTA。
- 离线评估只读取已保存预测、精确真值 CSV 与 COCO 标注；不会打开编码器、检查点、设备运行时或原始 RGB。

## 输出

- 训练写出选中 EMA `head.pth`、`head_latest.pth`、`history.json`、成对 `training_pair.json` 与周期快照，以及 `logs/epoch_metrics.detect.csv`、`logs/training_curves_detect.pdf` 和操作日志。
- 预测写出 `prediction_manifest.json`、`images.csv`、`detections.csv`、`coco_results.json`、每图数值 JSON 单元和可选 `overlay/` PNG；续跑复用健康数值单元。
- 评估写出规范指标 CSV、矢量 PDF 图、`evaluation.json` 和操作日志；绘图失败保留数值证据并标记 incomplete 状态。

## 说明

- 官方类别感知 COCO AP 默认使用 bbox 面积和 `maxDets=[1,10,100]`；诊断分数/IoU 设置和阈值曲线不改变官方 AP，也不选择部署阈值。
- 预测框使用整图源几何，依次经过几何资格、top-k 上限、源裁剪、分数下限与上限后类别过滤且不补位，保持分数顺序。
- 当前检测训练和在线预测要求解析为 CPU 设备；自动加速器选择会被明确拒绝而不是静默切换。
