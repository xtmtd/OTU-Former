# otuformer cam

[English](cam.md) | [中文](cam.cn.md)

## 目的

生成 CAM 热图，显示模型关注图像的哪些区域。提供六种算法（Grad-CAM、Grad-CAM++、LayerCAM、Score-CAM、Eigen-CAM、Ablation-CAM），并与模型所见相同的预处理做逆变换后叠加，使热图与原始图像对齐。

## 示例

```bash
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/cam
```

```bash
# 基本用法
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/cam

# 使用 Grad-CAM++ 并保存原始数组
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --cam-method gradcampp \
    --save-npy raw \
    --out-dir runs/cam

# 先查看模型层结构
otuformer cam \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --dump-model-structure \
    --out-dir runs/cam
```

## 参数

### 输入与标识

### `--input-images-dir`

- **用途:** 用于生成 CAM 热图的图像目录。
- **兼容别名:** `--images-dir`

- **类型/默认值/取值:** `Path`; 必填。


### `--input-data`

- **用途:** 含 'image' 与 'label' 列的可选 CSV。省略时使用 --input-images-dir 下的全部图像。
- **兼容别名:** `--label-csv`

- **类型/默认值/取值:** `Path`; 默认 `none`。

### 特征来源

### `--checkpoint`

- **用途:** OTU-Former 检查点路径（.ckpt 或 .pth）。

- **类型/默认值/取值:** `Path`; 必填。


### `--eval-transform`

- **用途:** 评估预处理协议：center-crop（Resize + CenterCrop；热图限于模型视野）或 whole-specimen-pad（保持宽高比的方形填充；热图覆盖整个标本）。默认：center-crop。

- **类型/默认值/取值:** `str`; 默认 `center-crop` · 取值： center-crop / whole-specimen-pad。

### 模型

### `--arch`

- **用途:** 强制架构类型（cnn、vit；未指定时根据模型名自动检测）。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： cnn / vit（省略时自动检测）。


### `--model-name`

- **用途:** 检查点未记录模型名时的回退 timm 骨干网络（ref 脚本微调检查点既不记录 config 也不记录 args）。

- **类型/默认值/取值:** `str`; 默认 `vit_tiny_patch16_224`。

### CAM 生成

### `--cam-method`

- **用途:** CAM 算法：gradcam、gradcampp、layercam、scorecam、eigencam、ablationcam。

- **类型/默认值/取值:** `str`; 默认 `gradcam` · 取值： gradcam / gradcampp / layercam / scorecam / eigencam / ablationcam。


### `--target-layer-name`

- **用途:** CAM 使用的具体模型层（省略时自动选择）。

- **类型/默认值/取值:** `str`; 默认 `none`。


### `--image-weight`

- **用途:** CAM 叠加图中原图的混合权重（0-1）。

- **类型/默认值/取值:** `float`; 默认 `0.5`。


### `--max-images`

- **用途:** 最多处理的图像数量（None = 全部）。

- **类型/默认值/取值:** `int`; 默认 `none`。


### `--cam-batch-size`

- **用途:** CAM 推理的批量大小。

- **类型/默认值/取值:** `int`; 默认 `32`。

### 运行时与可复现性

### `--num-workers`

- **用途:** dataloader 工作进程数（保留）。

- **类型/默认值/取值:** `int`; 默认 `4`。


### `--device`

- **用途:** CAM 生成的计算设备：auto、cpu、cuda、mps。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto / cpu / cuda / mps。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `cam`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 写入 CAM 可视化与产物的目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/cam`。


### `--fig-format`

- **用途:** CAM 图输出格式：png、jpg、pdf。

- **类型/默认值/取值:** `str`; 默认 `png` · 取值： png / jpg / pdf。


### `--save-npy`

- **用途:** 保存 CAM 数组：none（默认）、raw（正向未归一化 CAM）或 normalized（逐图 min-max [0, 1]）。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： none / raw / normalized。


### `--dump-model-structure`

- **用途:** 将模型层名写入 out-dir/model_layers.txt，供 --target-layer-name 参考。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

`--input-images-dir` 存放要可视化的图像。可选的 `--input-data`（含 `image` 与 `label` 列）限定处理范围；不提供时使用目录下全部图像。`image` 是文本身份：裸写 `0001` 仍是 `0001`。

## 输出

- `figures/` — CAM 叠加图像
- `cam_summary.csv` — 每张处理成功的图像一行，表头固定为 `image`、`label`、`pred_class`、`pred_prob`、`figure_path`、`cam_array_path`（未请求数组时为空单元格）。失败图像只记入日志、不占行；表头不随成功与否变化。
- `arrays/` — CAM 数组，仅在 `--save-npy raw` 或 `--save-npy normalized` 时生成（默认不写任何数组）。保存的数组为模型输入分辨率的 `float32`。
- `model_layers.txt` — 模型层名称（使用 `--dump-model-structure` 时）

## 说明

可读取 OTU 检查点与旧脚本检查点（`ref/ibot20260115.py`）；CAM 只使用 backbone。

**CAM 数组语义**：
- `--save-npy raw` 保留 ReLU 后、缩放到模型分辨率后的正值未归一化 CAM 幅值（在逐图 min-max 归一化之前）；`--save-npy normalized` 写入逐图 min-max `[0, 1]` 副本，与旧版本的保存数组语义一致。叠加图始终使用独立的归一化副本，PNG 像素级一致不是契约。
- raw 幅值仅在同一模型、同一目标层、同一预处理配置内可比，不适用于跨 backbone、跨层或跨 CAM 方法比较。`eigencam` 的 raw 数值来自符号任意的 SVD 投影，为完整性而导出，但不适合用于响应强度统计。

`cam` 与 `extract` 使用原生校验：在创建任何输出目录之前，对枚举取值之外的输入直接拒绝。
