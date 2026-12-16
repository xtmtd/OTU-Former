# otuformer export

[English](export.md) | [中文](export.cn.md)

## 目的

把编码器与投影头导出为 ONNX，用于部署与 CPU 加速推理。导出的模型直接以图像为输入、输出嵌入向量。安装 ONNX Runtime 时，导出过程会在导出尺寸上用 CPU PyTorch 校验数值一致性。

## 示例

```bash
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --out-dir runs/export
```

```bash
# 基本用法
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --out-dir runs/export

# 自定义图像尺寸与 opset
otuformer export \
    --checkpoint runs/finetune/finetune_latest.pth \
    --imgsz 224 \
    --opset 17 \
    --out-dir runs/export
```

## 参数

#### 输入与标识

### `--checkpoint`

- **用途:** 检查点路径。

- **类型/默认值/取值:** `Path`; 必填。

#### 输入与输出

### `--output-kind`

- **用途:** 图产物类型：`embedding` 保持既有的 encoder+projector 图与单个 `embedding` 输出；`spatial` 为每个选定的完整 backbone 块导出一个具名输出，并附固定特征契约。

- **类型/默认值/取值:** `str`; 默认 `embedding` · 取值： embedding / spatial。

#### 模型与特征来源

### `--feature-layers`

- **用途:** 完整 backbone 块，保留请求顺序。空间导出为每个块一份命名网格输出。显式 embedding 特征选项导出完整块 CLS 输出，并固定聚合与归一化契约。省略时空间导出取最后一个完整块；embedding 在没有任何其它特征选项时保留既有 encoder+projector 图，否则取最后一个完整块。

- **类型/默认值/取值:** `str`; 默认 `none`（显式特征选项时取最后一个完整块）。

### `--feature-aggregation`

- **用途:** 选定层如何变成图输出。per-layer 每个块一份输出；concat 按请求顺序拼接通道向量；mean 取算术平均。concat／mean 需要至少两个不同的块。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / concat / mean。

### `--feature-norm`

- **用途:** 对每个导出块施加 backbone 最终归一化（`backbone`），或导出原始块输出（`none`）。适用于空间网格与显式完整块 CLS 特征图。

- **类型/默认值/取值:** `str`; 默认 `backbone` · 取值： backbone / none。

### `--feature-norm-order`

- **用途:** backbone 最终归一化的位置。per-layer 在聚合前逐源归一化；after-aggregation 只对 mean 输出归一化，且必须配合 `--feature-aggregation mean`。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / after-aggregation。

### `--feature-l2-normalize`

- **用途:** 在 backbone 归一化之后对每个 token 或 CLS 向量做 L2 归一化，并导出该表示。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### `--feature-l2-normalize-order`

- **用途:** L2 的位置。per-layer 在聚合前逐源归一化；after-aggregation 对 concat 或 mean 输出归一化。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / after-aggregation。

### `--readout-artifact`

- **用途:** 选择 v2 CLS readout ONNX 导出的不可变 `otuformer.global-readout.v1` artifact。写出元数据键 `otuformer.embedding.features.v2`（schema 版本 2 信封）与伴随绑定 `otuformer.global-readout.binding.v1`；将 artifact 原样逐字节复制到导出根目录 `readouts/` 下，weighted-sum 要求初始值精确一致并在图内执行 softmax。固定聚合不带拟合权重初始化器。只移动图而不带 sidecar 会直接失败。

- **类型/默认值/取值:** `Path`; 默认 `none`。

### `--feature-branch`

- **用途:** 读取的检查点分支：teacher（默认）或 student。仅空间导出：导出学生权重；图中记录实际使用的权重来源。嵌入导出拒绝学生分支，因为该图一直导出教师/默认权重。

- **类型/默认值/取值:** `str`；默认 `teacher`。取值：`teacher`、`student`。

### `--imgsz`

- **用途:** ONNX 导出的输入图像尺寸。'auto' 使用检查点记录的训练尺寸。常见取值：224、384、448（例如 patch-14 模型用 518）。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto，或整数（常用：224 / 384 / 448；518 仅适用于 patch-14）。

### `--opset`

- **用途:** ONNX opset 版本。

- **类型/默认值/取值:** `int`; 默认 `18` · 取值： 整数。

### `--model-name`

- **用途:** 检查点未记录模型名时的回退 timm 骨干网络（ref 脚本微调检查点既不记录 config 也不记录 args）。

- **类型/默认值/取值:** `str`; 默认 `vit_tiny_patch16_224`。

#### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/export`。

### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。

## 输入

`--checkpoint` 是 OTU 检查点或 ref 脚本检查点（`ref/ibot20260115.py`）。投影头由 `config.embedding_head` 重建，缺失时回退到权重中记录的投影头形状。

## 输出

- `encoder.onnx` — ONNX 编码器模型

## 说明

可读取 OTU 检查点与旧脚本检查点（`ref/ibot20260115.py`）。投影器优先按 `config.embedding_head` 重建，缺失时按权重中的投影器形状推断。DINO 的 SSL 检查点导出归一化后的 D 维瓶颈：仅用于训练的原型层、其目标 softmax 以及 K 维 CLS 中心都不会出现在计算图中，因此导出宽度是 D（或微调后代的度量宽度），绝不会是 K。

**CLS 特征导出（显式特征选项）。** embedding 导出只要给出任一特征选项，就写固定 CLS 特征图，而不是既有 encoder+projector 图。输出按表示顺序命名为 `embedding_000`、`embedding_001` …，形状 `[B, C]`；元数据键 `otuformer.embedding.features.v1` 携带 schema 版本 1、精确输出名、布局 `BC` 以及带 `cls_feature_schema_version: 1` 的完整 CLS 特征契约。导出报告记录该契约及其 SHA-256、输出名与宽度，仅在单输出时给 `out_dim`。提取继承该契约：显式选项必须完全一致，legacy embedding 图不会获得 CLS 身份。表示改变时重新导出，运行期不做再融合或反演。

**空间导出（`--output-kind spatial`）。** 图中为每个选定的完整块提供一个具名输出
（`spatial_000`、`spatial_001`……），按批为 BHWC、按图为 HWC，并在图元数据
`otuformer.spatial.v1` 中携带规范化特征契约：模式版本、输出名顺序、块路径、网格与
通道宽度、前缀/patch 栅格、输入尺寸与归一化、特征归一化与 L2（含 epsilon），以及
实际模型身份与权重来源。导出即固定模型、层、归一化与尺寸；读取方用该契约校验显式请求，
而不是从图里猜测。

校验是强制的，覆盖**每一个**声明输出，并在 batch 1 与 2 上与 CPU FP32 PyTorch 比较，
容差为 `atol=1e-4`、`rtol=1e-3`，并逐输出报告最大误差。缺少 ONNX Runtime、动态批维
缺失、契约缺失或不匹配的图都不是空间模型：该次尝试不发布任何文件，先前的图与报告保持
原样。通道宽度不是嵌入的 `out_dim`，逐图几何永不进入图。
