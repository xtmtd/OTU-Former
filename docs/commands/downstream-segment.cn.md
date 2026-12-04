# otuformer downstream segment

[English](downstream-segment.md) | [中文](downstream-segment.cn.md)

## Purpose

用 MaskCut 风格的有界候选发现与类别无关的前景，或训练一个冻结骨干的线性头来预测互斥像素类别。两种消费者都发布原坐标无损掩膜、显式支撑对、带分数的区域 RLE 与可复现来源记录，并可在没有模型的情况下离线评估。

## Usage

```sh
otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
otuformer downstream segment discover --predictions discovery --truth-data test.csv --coco-instances insects.json --annotations-complete --out-dir discovery-eval
otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances parts.json --annotations-complete --categories Head --out-dir fit
otuformer downstream segment semantic predict --head fit/head.pth --spatial-input cache --out-dir predictions
otuformer downstream segment semantic evaluate --predictions predictions --truth-data test.csv --coco-instances parts.json --annotations-complete --out-dir evaluation
```

## Parameters

### `--out-dir`

本次运行的输出目录；预测产品与评估报告分别发布在各自的根目录下。


### `--overwrite`

允许替换已存在的非空输出目录；运行输入始终受保护。


### `--checkpoint`

SSL 检查点；与 --spatial-input 二选一。


### `--spatial-input`

已完成的空间特征产品；与 --checkpoint 二选一，模型/特征契约必须一致。


### `--feature-branch`

SSL 分支：teacher（默认）或 student；不会静默替换。

**默认值：** `teacher`


### `--feature-layers`

一个完整 block，例如 blocks.11；默认最后一个完整 block，拒绝列表。


### `--feature-norm`

block 网格的归一化：backbone（默认）或 none；注意力 K 永远不加最终 norm。

**默认值：** `backbone`


### `--extract-size`

auto（使用检查点尺寸）或正整数网络尺寸；显式非原生尺寸走 G0 位置重采样。

**默认值：** `auto`


### `--input-images-dir`

原始图像根目录；在线编码必需，缓存导出的 RGB 也用它。


### `--input-data`

选择要预测图像的 CSV；省略时预测目录或缓存的全部图像。


### `--predictions`

既有预测产品目录；离线评估只读它，不需要模型。


### `--truth-data`

显式真值行 CSV；只有它定义的图像进入评估。


### `--coco-instances`

COCO 像素真值；训练、评估与发现评估都必需。


### `--categories`

可重复的精确 COCO 类别名；省略时选择全部具名类别。


### `--annotations-complete`

一次性声明所有参与的有监督列表对所选类别完整；不适用于仅预测列表。


### `--input-bbox-format`

声明的 COCO 框约定：xywh（默认）、半开 xyxy 或 auto。

**默认值：** `xywh`


### `--boundary-tolerance-px`

原图像素中的边界匹配容差；默认按图像对角线计算。


### `--feature-source`

描述子来源：block-grid（默认）或 attention-k（真实注意力键）。

**默认值：** `block-grid`


### `--max-candidates`

候选上限，只是上界；不会为了凑数强行输出候选。


### `--seed`

运行随机种子。

**默认值：** `42`


### `--device`

auto、cpu、cuda 或 mps；仅编码器使用。

**默认值：** `auto`


### `--batch-size`

编码/窗口批次大小。

**默认值：** `32`


### `--num-workers`

数据加载进程数；0 表示调用方同步加载。

**默认值：** `4`


### `--cpus`

每个阶段的数值/后处理 CPU 预算；不是模型副本数。

**默认值：** `8`


### `--save-object-crops`

为每个对象写一张紧凑 RGBA 裁剪图。


### `--save-masked-image`

写一张原尺寸透明前景抠图。


### `--save-overlay`

把类别颜色与对象编号绘制在原图上，便于发现漏检。


### `--output-bbox-format`

objects.csv 的框列：xywh（默认）或 xyxy；COCO JSON 始终 xywh。

**默认值：** `xywh`


### `--train-data`

有监督训练行 CSV；必须与验证行身份互斥。


### `--val-data`

显式验证行 CSV；用于选择 head，同样需要完整性声明。


### `--group-column`

CSV 中的分组列；训练与验证按组互斥检查。


### `--learning-rate`

AdamW 基础学习率。

**默认值：** `0.001`


### `--weight-decay`

AdamW 权重衰减。

**默认值：** `0.0001`


### `--max-epochs`

累计训练轮数目标；续训扩展只追加在既有轨迹之后。

**默认值：** `50`


### `--early-stopping-patience`

选择指标连续若干轮未提升则停止；省略即关闭。


### `--lr-schedule`

constant（默认）或 warmup-cosine。

**默认值：** `constant`


### `--warmup-epochs`

以轮数表示的 warmup 长度；仅 warmup-cosine 可用。

**默认值：** `0.0`


### `--long-tail`

none（默认）或 ce：按像素面积倒平方根加权，仅作用于 CE。

**默认值：** `none`


### `--augmentation`

none（默认）或 conservative：翻转与轻度光度变化，保持整只标本。

**默认值：** `none`


### `--save-every-epochs`

可续训周期快照的间隔轮数。

**默认值：** `10`


### `--resume`

经验证的 latest 或周期快照；在同一目录续训。


### `--head`

已拟合的 head.pth；恢复类别、层、norm 与网络尺寸契约。


### `--inference-mode`

whole（默认）或 sliding；发现始终是整图。

**默认值：** `whole`


### `--tile-size`

滑窗方形边长（原图像素）；仅滑动预测需要。


### `--tile-overlap`

滑窗重叠率，范围 [0,1)，默认 0.25。

**默认值：** `0.25`


### `--connectivity`

同类别区域连通性：8（默认）或 4；不改变标签与像素指标。

**默认值：** `8`


## Inputs

- `discover` 接受检查点加原始图像，或已完成的 block-grid 空间产品；带真值评估时还需要 CSV 与 COCO 掩膜。
- `semantic train` 接受特征来源、`--train-data`、`--val-data` 与 `--coco-instances`；`--categories` 可重复，省略表示全部具名类别。
- `semantic predict` 接受 `--head` 与匹配的特征来源，不需要 COCO 文件。
- `semantic evaluate` 接受已保存产品、显式真值 CSV 与 COCO 掩膜；它从不打开 RGB，也不构建模型。
- 有监督 CSV 行可以用 `void_mask` 指定相对该 CSV 的单通道 8 位 PNG；只允许 0 与 255。

## Outputs

- 发现输出二值前景 PNG、按排名给分的候选 RLE、计数与诊断；带真值时另写 `evaluation/`。
- 语义预测输出整数类别 PNG、`class_map.json`、带分数的同类区域、`per_image.csv`、`objects.csv` 与来源记录。
- 可选 RGB 导出为 `--save-object-crops`、`--save-masked-image` 与 `--save-overlay`，默认全部关闭。
- 训练输出 `head.pth`（可移植推理头）、`head_latest.pth`（可续训）、周期性 `head_epoch_NNNN.pth`、`history.csv` 与运行标记。

## Notes

- 这里的 CPU 并发是每个阶段的数值/后处理预算（`--cpus` 默认 8），不是 `downstream measure` 的图像进程模型。
- 退出码是有意区分：0 完成，1 部分/运行时失败并保留重试证据，2 预检无效。`downstream classify` 当前对运行时错误采用不同映射。
- 预测 PNG 必须与支撑一起流转：不支持像素写填充 0，只有支撑为真时 0 才表示背景。
- 发现候选、语义区域与真实个体是不同量；部位从不累加为昆虫数。
- 拟合头只在其训练网络尺寸上预测；原生 224 检查点重采样到 448 时会把位置策略记录进特征契约。
- 局部边界容差是严格诊断，不是经验质量门槛，也不是校准过的 token 跨度估计。

## Version Notes

- 2026-12-04：首次发布 `discover` 与 `semantic train|predict|evaluate`；在开发证据记录之前，发现默认值与阈值仍是暂定值。
