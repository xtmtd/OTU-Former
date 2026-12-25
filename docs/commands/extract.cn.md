# otuformer extract

[English](extract.md) | [中文](extract.cn.md)

## 目的

从检查点／ONNX 图提取图像级嵌入或空间 patch 网格，也可在不推理的情况下重读已完成的空间产物。embedding 写出供 `cluster`、`diversity`、`annotate` 使用的 `embeddings.csv`；spatial 写出几何、support 和诊断。有标签时计算嵌入指标；`--spatial-eval` 评价同图几何对应。两者衡量的能力不同。

## 示例

```bash
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/extract
```

| 模式 | 最小输入 | 输出 |
| --- | --- | --- |
| Embedding（默认） | 图像＋checkpoint 或 embedding ONNX | 向量、可选标签指标／UMAP |
| Spatial 图像提取 | `--output-kind spatial`、图像＋checkpoint 或 spatial ONNX | 网格、诊断、可选冻结对应评价 |
| Spatial 读取 | `--output-kind spatial --spatial-input PRODUCT` | 独立目录中的报告，不需要模型 |

```bash
otuformer extract --output-kind spatial --checkpoint model.pt --input-images-dir ./images --spatial-eval --out-dir runs/spatial
otuformer extract --output-kind spatial --spatial-input runs/spatial --spatial-eval --out-dir runs/spatial_report
otuformer extract --checkpoint model.pt --input-images-dir ./images --feature-layers blocks.5 --dump-model-structure --out-dir runs/layer5
```

没有所有模式共同必需的输入选项，所以 help 不显示统一的必填 `*`；程序会在清理输出前校验各模式的条件要求。

```bash
# 使用 PyTorch 检查点（CLS token 模式）
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --out-dir runs/extract

# 使用已导出的 embedding ONNX 图
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --onnx-path runs/export/encoder.onnx \
    --out-dir runs/extract

# 仅解构模型结构：不需要图像，也不做推理
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --dump-model-structure \
    --out-dir runs/layers

# 带标签 CSV 的 attention-pool 模式
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --token-mode attention-pool \
    --out-dir runs/extract
```

```bash
# 同一选择上的全局诊断：相似度矩阵 + 热图
otuformer extract \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --similarity-max-images 2000 \
    --out-dir runs/vectors

# 同一 checkpoint 与选择，spatial 图（独立输出类型）
otuformer extract \
    --output-kind spatial \
    --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images \
    --input-data labels.csv \
    --coco-instances images/coco_instances.json \
    --spatial-pca-map \
    --spatial-query-csv queries.csv \
    --spatial-masks \
    --out-dir runs/spatial

# 从已保存 spatial 产物渲染诊断（无需模型与图像）
otuformer extract \
    --output-kind spatial \
    --spatial-input runs/spatial \
    --spatial-pca-map \
    --out-dir runs/spatial-visuals
```

`queries.csv` 使用原图像素坐标的 `image,x,y` 行，每个选中图像最多一行。embedding 与 spatial 分开运行，各自保留 provenance；只有在 checkpoint、选择与记录的预处理一致时才比较两者，并按稳定图像 ID 对齐产物，而不是按行顺序。

<a id="如何理解输出指标"></a>

## 参数






**多层 embedding 输出。** 显式特征选项下，checkpoint embedding 每种输出表示写一张表。单层、`concat` 或 `mean` 仍写 `embeddings.csv`；多个 `per-layer` 输出按请求顺序写 `layers/blocks.<index>/embeddings.csv`，各自带 `metrics.csv`、`umap.pdf` 与相似度产物，不会伪造根目录表。`run_provenance.json` 为每张表记录一条 `feature_outputs`（相对路径、有序源块、宽度、生效阶段与最终向量统计），并共用一份图像-行映射。诊断按表重复，因此 L 层约等于单表工作量的 L 倍；`--disable-umap` 对每张表独立生效。

### 输入与标识

### `--input-images-dir`

- **用途:** 图像目录或父目录。嵌入与空间图像抽取必填；空间产物读取模式可省略，此时它只用于报告叠加的图像。

- **类型/默认值/取值:** `Path`；默认 `none`。


### `--input-data`

- **用途:** 含必需 `image` 列及可选 `label` 与其他元数据的 CSV。提供该选项即启用共享的严格校验数据路径：一个文件同时是选择器、元数据来源与指标/UMAP 的标签来源。仅 image 时生成 UMAP，不计算监督指标；attention-pool 训练仍需要 `label`，也可由缓存的 pooling 权重替代。`image` 是文本身份，绝不能当数字读：裸写 `0001` 仍是 `0001`。
- **兼容别名:** `--label-csv`

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--coco-instances`

- **用途:** v2 共享数据路径：COCO 实例标注（box、polygon、RLE）。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--coco-keypoints`

- **用途:** v2 共享数据路径：COCO 关键点标注。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--coco-panoptic`

- **用途:** v2 共享数据路径：COCO panoptic JSON，需同时提供 `--panoptic-masks-dir`。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--panoptic-masks-dir`

- **用途:** panoptic segment-ID PNG 的根目录；按标注中的 `file_name` 原样解析。需同时提供 `--coco-panoptic`。

- **类型/默认值/取值:** `Path`; 默认 `none`。

### 特征来源

### `--checkpoint`

- **用途:** 预训练／微调检查点。图像提取需要 checkpoint 或 ONNX；空间产物读取两者都不需要。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--spatial-input`

- **用途:** 要读取的既有已完成空间产物。需要 `--output-kind spatial`；数值诊断不需要模型或图像，且源产物永不被修改。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--feature-layers`

- **用途:** 完整 backbone 块，保留请求顺序；省略时取最后一个完整块。Spatial 为每个选定块写一份网格。Checkpoint embedding 显式选层时提取完整块 CLS 特征（第零个 token，移除前缀之前，永不使用 projector），并与 `--feature-aggregation` 和各归一化位置组合。多层 per-layer 会在 `layers/<block>/embeddings.csv` 下为每个块写一张表；单层、concat 和 mean 仍写 `embeddings.csv`。省略全部特征选项时既有 embedding 路径完全不变。

- **类型/默认值/取值:** `str`; 默认 `none`（显式特征选项时取最后一个完整块）。


### `--feature-aggregation`

- **用途:** 选定层如何变成输出。per-layer 每个完整块一份输出；concat 按请求顺序拼接通道向量；mean 取算术平均。concat／mean 需要至少两个不同的已解析块，单层只能用 per-layer。Spatial 与 feature-aware 导出使用同一选择。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / concat / mean。


### `--feature-norm`

- **用途:** 对每个选定块施加 backbone 最终归一化（`backbone`），或保留原始块输出（`none`）。适用于空间网格与显式完整块 CLS 特征，并按 `--feature-norm-order` 决定位置。

- **类型/默认值/取值:** `str`; 默认 `backbone` · 取值： backbone / none。


### `--feature-norm-order`

- **用途:** backbone 最终归一化的位置。per-layer 在聚合前逐源归一化；after-aggregation 只对 mean 输出归一化，因为 concat 改变了固定宽度，不能套用原 norm。`--feature-norm none` 时显式给出该选项会被拒绝。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / after-aggregation。


### `--feature-l2-normalize`

- **用途:** 对每个通道向量做 L2 归一化（epsilon 1e-12），与 backbone 归一化、CAM 热图 min-max 缩放无关。开启该标志并不意味着最终向量是单位长度：逐层 L2 后再取平均不会再归一化。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--feature-l2-normalize-order`

- **用途:** L2 的位置。per-layer 在聚合前逐源归一化；after-aggregation 对 concat 或 mean 输出归一化。`--feature-l2-normalize` 关闭时显式给出该选项会被拒绝。

- **类型/默认值/取值:** `str`; 默认 `per-layer` · 取值： per-layer / after-aggregation。


### `--readout-artifact`

- **用途:** 融合 CLS 提取使用的不可变 `otuformer.global-readout` artifact。需要 `--checkpoint` 加图像输入（或带配对 sidecar 的 ONNX 图），会校验 artifact 契约/上下文与实际 encoder 一致，并写出 `fused_readout.csv` 与 `output_kind="fused-readout"` 溯源。拒绝特征表或空间模式，也不声称输出分类器 logits。当前仅支持指定 CLS 预设加可选最终块 patch pooling；不包含多层 patch 选择。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--feature-branch`

- **用途:** 读取的检查点分支：teacher（默认）或 student。省略时保持教师分支，其对下游分析给出更好的嵌入（DINO/iBOT 惯例）。对微调检查点无影响。

- **类型/默认值/取值:** `str`；默认 `teacher`。取值：`teacher`、`student`。


### `--onnx-path`

- **用途:** ONNX Runtime 模型来源。Embedding 读取固定 CLS 图输出、保留旧的 checkpoint 覆盖行为，或读取固定 CLS 特征图——显式特征请求必须与图契约完全一致。Spatial 按图声明的多层／norm／尺寸契约读取，拒绝 checkpoint／model-name／feature-branch／dump 覆盖，只接受与图契约完全匹配的其他显式值。结构导出会被拒绝；空间产物读取拒绝 ONNX 输入。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--extract-size`

- **用途:** 提取的缩放/裁剪尺寸。'auto' 使用检查点记录的训练尺寸。常见取值：224、384、448（例如 patch-14 模型用 518）。对 `--output-kind spatial` 显式指定非原生尺寸时，现在会一次性重采样检查点的绝对位置格点（bicubic、float32），并在特征契约中记录原生/目标网格与策略；原生/auto 输出与固定 ONNX 图保持不变，未对齐或无法验证的布局仍会被拒绝。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto，或整数（常用：224 / 384 / 448；518 仅适用于 patch-14）。


### `--tta-scales`

- **用途:** 可重复的额外绝对方形输入边长，用于确定性的多尺度全局描述子提取。基础尺寸总是首先编码，随后按请求顺序编码这些取值；每个取值必须唯一、为正且可被模型 patch 尺寸整除。每个视图都从解码后的源图像使用同一评估预处理重新构建，然后各有限非零向量做 L2 归一化、等权平均融合并再次 L2 归一化（`mean-l2`）。仅支持 PyTorch 的 `--output-kind embedding` 提取（包括 final-CLS、兼容的度量嵌入和已拟合全局 CLS readout 路径）；ONNX、spatial 输出/读取、固定单视图缓存以及离线/特征表操作会在覆盖前拒绝。省略尺度时保持现有单视图输出与身份不变；多视图输出记录包含基础尺寸、有序尺寸、`mean-l2` 归约与命名评估预处理的 `inference_recipe`。

- **类型/默认值/取值:** `int`（可重复）; 默认 `[]`（单视图）· 取值： 额外的正数且符合 patch 的方形边长。


### `--eval-transform`

- **用途:** 评估预处理协议：center-crop（Resize + CenterCrop）或 whole-specimen-pad（保持宽高比的方形填充）。默认：嵌入输出用 center-crop，空间输出用 whole-specimen-pad；两种模式下显式指定都以请求为准。

- **类型/默认值/取值:** `str`; 默认 嵌入输出为 `center-crop`，空间输出为 `whole-specimen-pad` · 取值： center-crop / whole-specimen-pad。


### `--use-projector-output`

- **用途:** 对 SSL 检查点使用 SSL 投影头输出；对微调检查点使用 ArcFace 嵌入。适用于微调类别的检索与闭集聚类。

对 DINO 的 SSL 检查点，该选项返回归一化后的 D 维瓶颈；K 维原型 logits 仅用于训练，从不作为提取输出。两种 SSL 方法的默认输出仍是骨干 CLS，微调检查点则保持其度量头宽度。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--token-mode`

- **用途:** 嵌入 token 模式。cls=原始 CLS token（未见类别、跨数据集迁移与一般形态学的比较基线）；patch-topk=top-K patch token + PCA；attention-pool=对 patch token 的学习式查询池化。

- **类型/默认值/取值:** `str`; 默认 `cls` · 取值： cls / patch-topk / attention-pool。


### `--topk-patches`

- **用途:** patch-topk 模式的 top-K patch token（常用：10/20/30）。

- **类型/默认值/取值:** `int`; 默认 `20`。


### `--attention-pooling-type`

- **用途:** 注意力池化类型：lightweight 为每类在 patch token 上用一个注意力查询，所需标注行数最少；multihead 使用多个注意力头、容量更大但需要更多行；gated 学习池化 patch 证据与 CLS token 之间的门控。

- **类型/默认值/取值:** `str`; 默认 `lightweight` · 取值： lightweight / multihead / gated。


### `--attention-pooling-epochs`

- **用途:** 未找到缓存的 pooling 检查点时的 attention 查询微调轮数。

- **类型/默认值/取值:** `int`; 默认 `20`。

### 模型

### `--model-name`

- **用途:** timm 骨干网络。 timm 骨干网络名称

- **类型/默认值/取值:** `str`; 默认 `vit_tiny_patch16_224`。

### 评估与报告

### `--spatial-layout`

- **用途:** 仅空间抽取。`per-image` 为每个样本写一个未压缩 NPZ；`sharded` 写有上界的 NPY 分片。两者共用同一个读取器。

- **类型/默认值/取值:** `str`; 默认 `per-image` · 取值： per-image / sharded。


### `--spatial-eval`

- **用途:** 仅 spatial：启用冻结的同图跨视图对应（`spatial-geometry-v1`）。图像提取保存配对视图与查询计划；读取模式复用已保存计划，不做模型推理。缺少配对视图的产物不能通过补推理参与评价。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--spatial-eval-sample-size`

- **用途:** 仅空间评测。用于对应的按确定性规则抽取的最大图像数。读取模式拒绝该选项；请改用 `--input-data`。

- **类型/默认值/取值:** `int`; 默认 `100`。


### `--spatial-pca-map`

- **用途:** 仅 spatial 输出。对每个图像、每个选中层，用该图像的 patch 特征拟合 PCA 并输出 RGB 图；每个分量独立缩放到 [0,1]。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--spatial-query-csv`

- **用途:** 仅 spatial 输出。坐标 CSV，列为 image,x,y（每个选中图像最多一行，使用原图整数像素索引，(0,0) 表示左上像素中心）。为每个图像与层请求查询 patch 余弦相似度图。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--spatial-attention-map`

- **用途:** 仅 spatial 输出。每个选中层的 CLS-to-patch 注意力图，先对各 head 取平均；checkpoint 抽取可用（来自模型自身注意力）；ONNX 与已存储产物读取会报告不可用，且不会渲染替代信号。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--spatial-map-space`

- **用途:** 仅 spatial 输出。渲染图的坐标空间：source 按记录几何画在原图画布上（视图支持之外保持透明），view 画在预处理后的方形视图上，both 每个图写两份。

- **类型/默认值/取值:** `str`; 默认 `source` · 取值： source / view / both。


### `--spatial-masks`

- **用途:** 仅 spatial 输出。用已存储的 COCO 标注 mask 叠加或过滤渲染图（默认取全部有效实例的并集，可按类别筛选）。需要标注来源。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--spatial-mask-geometry`

- **用途:** mask 来源：segmentation（多边形/RLE，默认）或 bbox。segmentation 缺失或无效时绝不回退到 bbox。

- **类型/默认值/取值:** `str`; 默认 `segmentation` · 取值： segmentation / bbox。


### `--spatial-mask-categories`

- **用途:** 可选，逗号分隔的类别 id 或名称；在构建并集 mask 之前先筛选标注。

- **类型/默认值/取值:** `str`; 默认 `none`。


### `--spatial-mask-display`

- **用途:** mask 显示方式：overlay 勾出映射支持区域，filter 把不支持区域置灰。两者都不改变特征值。

- **类型/默认值/取值:** `str`; 默认 `overlay` · 取值： overlay / filter。


### `--metrics-sample-size`

- **用途:** 指标与 UMAP 评估的最大样本数（<=0 表示不设上限）。

- **类型/默认值/取值:** `int`; 默认 `10000`。


### `--umap-n-neighbors`

- **用途:** UMAP n_neighbors。

- **类型/默认值/取值:** `int`; 默认 `15`。


### `--umap-min-dist`

- **用途:** UMAP min_dist。

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--umap-metric`

- **用途:** UMAP 投影的距离度量。常见选择：cosine、euclidean。

- **类型/默认值/取值:** `str`; 默认 `cosine` · 取值： cosine / euclidean。


### `--visualize-class-number`

- **用途:** UMAP 图中显示的最大类别数。

- **类型/默认值/取值:** `int`; 默认 `20`。


### `--disable-umap`

- **用途:** 即使提供了 --input-data 也跳过 UMAP 生成。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--similarity-max-images`

- **用途:** 仅 embedding 输出。0（默认）关闭全对余弦矩阵与热图；正数开启它们并限制选择图像数，在分配密集矩阵前检查。超过上限时矩阵与热图标记为不可用，`embeddings.csv` 仍然保留。

- **类型/默认值/取值:** `int`; 默认 `0`。


### `--similarity-heatmap-order`

- **用途:** 仅 embedding 输出；需要正的 `--similarity-max-images`。热图显示顺序：input（`embeddings.csv` 行顺序）或 hierarchical（平均连接法余弦距离）。仅影响显示；矩阵数值与保存顺序不变。

- **类型/默认值/取值:** `str`; 默认 `input` · 取值： input / hierarchical。


### `--similarity-heatmap-max-images`

- **用途:** 仅 embedding 输出；需要正的 `--similarity-max-images`。选择图像数超过该值时跳过热图；完整矩阵仍会写出，从不显示子集。

- **类型/默认值/取值:** `int`; 默认 `200`。

### 运行时与可复现性

### `--batch-size`

- **用途:** 批量大小。

- **类型/默认值/取值:** `int`; 默认 `32`。


### `--num-workers`

- **用途:** DataLoader 工作线程数。

- **类型/默认值/取值:** `int`; 默认 `4`。


### `--cpus`

- **用途:** 所有抽取模式的 PyTorch/MKL CPU 线程数；spatial 输出时它同时限制每图像/层的可视化 worker 数。`<=0` 时保持 PyTorch 自己的线程数不变，并使用一个可视化 worker。

- **类型/默认值/取值:** `int`; 默认 `8`。


### `--device`

- **用途:** 设备：auto / cpu / cuda / mps。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto / cpu / cuda / mps。


### `--seed`

- **用途:** 随机种子。

- **类型/默认值/取值:** `int`; 默认 `42`。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `extract`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--output-kind`

- **用途:** 要写出的产物：`embedding` 保持既有向量输出；`spatial` 写出完整的 backbone 块特征网格，并附带几何与诊断。任何选项都不会隐式切换它。

- **类型/默认值/取值:** `str`; 默认 `embedding` · 取值： embedding / spatial。


### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/extract`。


### `--dump-model-structure`

- **用途:** Checkpoint 结构发现：把模块路径与 block 可选用性写入 model_layers.txt。给出图像时继续抽取；没有任何图像或数据输入时，写完报告即结束（CPU，不推理）。ONNX 与空间读取显式拒绝。spatial 与 embedding-CLS 可用性分列列出。CSV／COCO 路径的有效 provenance 会记录 embedding 所选层。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--overwrite`

- **用途:** 清空已存在的非空输出目录。

本次运行读取的每个输入——图像根、`--input-data`、checkpoint、ONNX 图及其外置张量文件、
可复用的 pooling 检查点——在清理任何内容之前先收集完毕；如果清空输出目录会删掉其中之一，
就直接拒绝。ONNX 图的外置数据指针如果含义不唯一（重复的 `location` 条目），或解析到图目录
之外，都会被拒绝：不同读取器对这种图会读到不同文件。链接按内核语义跟随，包括转接链接与链接之后的 `..`，因此即使文件本身在别处，
只要清理会删掉路径上的一级目录项，也会被拒绝。

两条数据路径在一处规则上不同，这是有意保留的：

- **共享路径**（提供 `--input-data` 或任一 `--coco-*`）：输出目录包含输入、或位于输入内部，
  一律拒绝。
- **legacy 路径**（既无 CSV 也无 `--coco-*`）：只拒绝“删除”方向。`--out-dir` 位于图像根
  **内部**仍然支持（运行只在那里创建文件）；输出目录等于图像根、或包含图像根时拒绝。

**并发边界。** 检查发生在清空之前，因此这是本地单进程契约：它不防御另一个进程在检查与
清空之间改动目录树（经典的 check-then-act 窗口）。运行保证的是**可检测**——清空之后，
每个受保护输入必须仍解析到同一个真实路径；若不是，运行立即停止并指名该输入，而不是沿着
已经不再等于被检查路径的入口继续。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

`--input-images-dir` 是图像目录，或各类别子目录的父目录（批处理模式）。可选的 `--input-data` 需要 `image` 列，可含 `label` 列。

## 输出

- `embeddings.csv` — 嵌入向量：文本型 `id` 列，随后是每个输出维度一列 `dim_0`…`dim_<k>`；输入元数据提供样本时，`sample` 紧跟在 `id` 之后。行序保持选定的输入顺序，数值保持完整浮点精度。读取 `id` 时必须按文本处理：纯数字名称是身份标识，不是数值。
- `metrics.csv` — 质量指标（`--input-data` 至少包含两个类别时）
- `umap.pdf` — UMAP 可视化（提供 `--input-data`、未禁用且抽样后至少有 10 个样本时）
- `similarity_matrix.csv` — 对已发布 `embeddings.csv` 向量计算的全对余弦相似度矩阵（仅当 `--similarity-max-images` 为正时）；`id` 列与各列标题即稳定轴，顺序与 `embeddings.csv` 一致
- `similarity_matrix.npy` — 同一矩阵的 float64 版本，行列顺序与 `similarity_matrix.csv` 相同（仅当启用时）
- `similarity_heatmap.pdf` — 启用后、至少选中两个图像且不超过显示上限时的矩阵热图
- `similarity_heatmap_order.csv` — 热图实际渲染时的显示顺序（矩阵本身仍保持 `embeddings.csv` 顺序）
- `spatial_visualization.json` — spatial 可视化清单：请求/解析设置、坐标与 mask 状态、各图可用性
- `visualizations/` — 按图像/视图/层输出的 PCA、查询相似度与注意力图（仅 spatial 输出）

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

## 说明

### 如何理解输出指标

Embedding 与 spatial 评价回答不同问题。分数高或张量数值健康，都不等于证明了解剖同源性或独立测试集泛化。

仅目录选择的 embedding 运行把结构化相似度状态保存到 `similarity_status.json`；使用 selector 或 COCO 的运行将其写入 `run_provenance.json`。重复的 embedding ID 会使矩阵不可用，避免发布有歧义的轴标签。checkpoint attention 网格在抽取与渲染之间存入临时文件，只有有界的视图任务才加载对应网格。无 CLS token 的模型或 attention 临时存储失败会报告注意力不可用，同时保留特征抽取。查询坐标从预检时的字节快照解析，表头名称统一去除前后空格，归一化后重复的必需列名会在推理前拒绝，输入符号链接路径及其目标均受输出清理保护。attention 存储失败的实际原因会保留在可视化清单中。层状态 `available` 表示至少存在一份捕获权重，不保证每张图成功；`written`、`unavailable`、`failed` 统计输出图数量（包括两种空间），`reasons` 保留各个不同的图失败原因。

### Embedding：全局余弦相似度

矩阵是可选诊断：传入正的 `--similarity-max-images` 才会计算。它由写入 `embeddings.csv` 的同一批向量计算，行使用同样的稳定 `id`；不引入第二个特征来源，也不提供 top-k 输出。矩阵对称、包含对角线自相似，并始终保持 `embeddings.csv` 行序（热图重排只影响显示）。余弦值是表征相似度，不是概率或分类学距离；没有一致的 provenance 时，不同 checkpoint 之间不可直接比较。

矩阵由两个行列顺序完全一致的文件承载：`similarity_matrix.csv`（`id` 列 + 每个图像一列）与 `similarity_matrix.npy`（float64）。CSV 以完整浮点精度写出，两个文件承载相同数值；只在展示时取整。不再单独生成 ids 文件——CSV 就是轴记录——`run_provenance.json` 记录两个路径、形状以及观测到的最小/最大/均值。

未提供或为 `0` 时，运行记录 `not_requested`，不写任何相似度文件。`--input-data` 已经决定选择的图像子集与顺序，不再提供第二个选择器。`--similarity-max-images` 在分配密集矩阵之前检查：超过上限时本次运行仍保留 `embeddings.csv`，并把两个相似度产物标记为不可用，记录图像数、上限与原因，绝不下采样行。`--similarity-heatmap-order hierarchical` 仅用平均连接法余弦距离（`1 - cosine similarity`）重排显示；并列项保持输入 ID 顺序，保存的顺序文件可复现该图。

选择图像数超过 `--similarity-heatmap-max-images`（默认 200）或少于两个图像时跳过热图，并记录图像数、上限与原因；完整矩阵仍会写出，不显示任何子集。若任一已发布向量不可用、非有限或零范数，抽取仍然成功：保留 `embeddings.csv`，两个相似度产物标记为不可用，而不是部分发布。

余弦相似度定义在 `[-1, 1]`；记录观测范围而不是假定 `[0, 1]`，热图颜色固定为 `[-1, 1]` 以便不同运行比较。负值是可能且正常的，不是错误。

全局相似度是全局 embedding 的诊断手段。查询/库近邻属于 `otuformer downstream classify retrieve`（它按查询输出近邻行）；`extract` 有意不重复该工作流。

### Embedding：`metrics.csv`

指标实现与 `pretrain` 的 `logs/metrics.pretrain.csv`、`finetune` 的 `logs/metrics.finetune.csv` 共用。Extract 评价选中且可选抽样后的有标签图像；训练 CSV 还包含 epoch／split，比较时必须对齐 split 和样本群体。`metrics.csv` 是 `metric,value` 两列；比例值 `0.8` 表示 80%。

| 字段 | 含义与用途 | 如何判断 |
| --- | --- | --- |
| `Recall@1`、`Recall@5`、`Recall@10` | 排除查询自身后，余弦相似度前 k 个邻居中至少有一个同标签图像的查询比例；衡量检索成功率。 | 0–1，越高越好；只有一个样本的标签仍计入分母且无法成功。 |
| `mAP` | 全部非自身候选排序的平均精度均值，奖励将所有同标签图像排在前面。 | 0–1，越高越好；没有其他同标签项的查询被排除，分母与 Recall 不同。 |
| `kNN_Acc_k1/k5/k20` | 分层交叉验证下的余弦 k 近邻分类准确率。 | 0–1，越高越好；评价标签邻域，不代表 backbone 的独立测试泛化。 |
| `Linear_Probing_Acc` | 冻结向量上逻辑回归的交叉验证准确率。 | 0–1，越高越好；衡量线性标签可分性。 |
| `Linear_Probing_Balanced_Acc` | 同一次线性探测中各类别 recall 的均值。 | 0–1，越高越好；类别数量不均衡时更有参考价值。 |
| `NMI` | 真实标签与 KMeans 分配之间的归一化互信息。 | 0–1，越高越好。 |
| `ARI`／`AMI` | 经随机机会校正的配对一致性／互信息。 | 越高越好；1 完全一致，约 0 相当于随机，可为负。 |
| `Purity` | 每个 KMeans 簇采用多数标签后的正确样本比例。 | 0–1，越高越好；受指定簇数影响。 |
| `Silhouette_Score` | 以真实标签分组、余弦距离计算的簇内紧致／簇间分离程度；不是按预测簇计算。 | −1 到 1，较大表示分离较好，没有通用及格线。 |

KMeans 输入 L2 归一化向量，簇数等于观察到的标签类别数。CV 使用 seed 42 的打乱分层折，折数为 `min(5, 最小类样本数)`。k 不合法、类别仅一个样本或向量退化等可使指标不可用：CSV 空值不等于零；共享路径 provenance 区分 unavailable 和 failed。`--metrics-sample-size` 会改变评价样本；`--disable-umap` 只关闭图，不关闭指标。UMAP 是可视化，不是准确率。可用性和版本规则见[共享嵌入指标](embedding-metrics.cn.md)。图像级 CV 不保证按标本／分组隔离，train split 结果也不是测试集泛化证据。

### Spatial 诊断：`spatial_results.csv`

每行对应一张图像 × 一个视图 × 一层，包括 base 和已保存的评价视图；`spatial_diagnostics.json` 提供汇总。这里检查数值与 support，不是匹配准确率。

| 字段 | 含义与用途 |
| --- | --- |
| `sample_id`、`image_key`、`view_id`、`role`、`layer` | 稳定样本身份、视图与特征来源；按这些键对齐比较。 |
| `shape`、`grid_hw`、`dtype` | H×W×C 特征形状、H×W patch 网格和保存的数据类型。 |
| `finite_count`、`nonfinite_count` | 有限／非有限 token 向量数，不是通道标量数；出现非有限特征会使诊断失败。 |
| `zero_count`、`near_zero_norm_count` | 范数为零／不超过 1e−12 的 token 数，用于发现不可用或接近不可用的向量。 |
| `norm_min`、`norm_mean`、`norm_max` | token L2 范数统计；开启导出 L2 后约等于 1 是预期现象，不证明区分力。 |
| `channel_variance_mean` | token 内部跨通道方差的均值，不是跨位置／跨图片方差，不能单独检测特征塌缩。 |
| `coverage_min`、`coverage_mean`、`coverage_full_valid_fraction` | 像素级几何覆盖及完全覆盖比例，不是前景比例。 |
| `pixel_valid_fraction`、`patch_valid_fraction` | 保守采样有效像素／整个 footprint 有效的 patch 比例；填充、插值会减少 support。 |
| `support_version` | 覆盖／有效性规则版本，应按兼容契约比较。 |

### Spatial 特征可视化

请求的图在产物封装完成之后渲染，只使用已存储的特征网格、几何与标注；不重复读图，也不重复推理。每张图对应一个图像 × 视图 × 选中层，`spatial_visualization.json` 记录请求值与解析值、每张图的状态、坐标解析结果和 mask 结果。

- **PCA RGB。** 对每个图像的全部 patch 向量拟合，然后把前三个分量各自 min-max 缩放到 `[0, 1]`；数值秩判定为缺失的分量固定为中性的 `0.5` 通道；数值秩为零时报告不可用。patch 少于 3 个或特征非有限时报退化，不输出误导性图。颜色只在同一次拟合内可比，不能跨图像或 checkpoint 比较。
- **查询 patch 余弦。** `--spatial-query-csv` 提供原图整数像素索引（(0,0) 为左上像素中心）的 `image,x,y`，每个选中图像最多一行。坐标经已存储的 crop/pad/resize 几何与 patch 网格映射；清单记录 `mapped`（原始坐标与解析出的 patch 行列）或 `missing`、`invalid`、`out_of_view`。小数索引无效。点恰好落在 patch 边界时，取右侧或下侧的 patch。非查询 patch 为零向量时余弦未定义，以透明区域显示。
- **注意力。** CLS-to-patch 权重按 head 平均，来自 checkpoint 自身的注意力（已与 block 的 CLS 注意力输出对照验证），覆盖已存储的 base 视图；ONNX 与已存储产物读取按层报告 `unavailable`，其余图仍会完成；不会把替代信号标成注意力。若原图画布上没有可见 patch，该图记为 `unavailable`，不写全透明 PNG；已捕获的权重和请求的 view 报告不受影响。
- **进度。** 终端和 `logs/extract.log` 先显示命令与请求参数 `Parameters`，再在执行前显示精简的实际配置 `Resolved`。特征抽取、评估视图、诊断和绘图的进度条只在终端显示。日志末尾列出已保存的产物路径、按状态统计的图数（如请求绘图）和输出目录。关闭日志并计算其哈希、成功发布 `run_provenance.json` 后，终端才提示 `Run record saved:`；完整实际配置保存在该记录中。
- **坐标空间。** `--spatial-map-space source`（默认）按记录几何把每张视图图映射回原图画布，非方形图像保持原尺寸，mask 与查询点使用原图坐标；source PNG 是原图尺寸的 RGBA 图层，无效区域透明，不含坐标轴或色条；查询、attention 数值及 mask 支持共用查询点的原图像素到 patch 索引规则，在非整数缩放边界也保留实际 patch 值，未定义余弦的支持遮罩与数值分开映射，attention mask 过滤沿用未过滤时的色阶；`view` 保留预处理后的方形视图（查询与注意力报告图含坐标轴和色条）；`both` 两种都写。渲染时使用共享终端进度条；非 TTY 时自动静默。
- **Mask。** 可选 `--spatial-masks` 把选中的已存储标注合并为一个 mask（类别 id 与名称大小写不敏感；未命中时会列出可用名称），并与坐标映射共享同一几何和 patch 网格采样规则；它会标注每一类已渲染的图（PCA、查询余弦、注意力），清单中每张图都记录 `mask_status`。逐条标注记录包含 COCO 来源角色 `source_id`，用来区分不同来源中的同名局部标注 ID 和类别 ID。mask 不改变特征值或 PCA 拟合。PCA overlay 在显示分辨率上画细轮廓；标量图描绘 patch 单元外露边，全画布和单 patch mask 的四角也精确对齐。display-only mask 保留各来源自己的尺寸声明，即使多个 COCO 来源对同一图片声明不同尺寸。图像尺寸不符的标注先在其声明坐标系内验证；只有合法标注才降级为显示不可用，损坏的几何或 panoptic 数据仍会校验失败。默认来源是多边形/RLE segmentation；`bbox` 只能显式选择。`no_matching_annotation`、`dimension_mismatch`、`invalid_segmentation`、`empty_mapped_support` 是四种不同状态，空的映射 mask 绝不当成全 False 过滤器使用。过滤只影响显示，不是分割预测。
- **CPU 上限。** `--cpus` 在所有抽取模式限制 PyTorch/MKL 线程数，并在 spatial 输出时限制并发的每图像/层渲染任务；`<=0` 保持 PyTorch 自己的线程数不变并使用一个可视化 worker。CPU 策略同时记录在参数日志与可视化清单里。模型推理从不并行，清单与产物按输入 ID/层顺序确定。

### Spatial 对应：`spatial_matches.csv` 与 `spatial_evaluation.json`

`spatial_matches.csv` 每行是一条查询 × 方向 × 变换 × 层。`image_key`、`pair_id`、`direction`、`layer`、`query_index`、`row`、`column` 标识查询；`candidate_count` 为几何有效候选中心数，`invalid_candidate_count` 为其中特征不可用的数量。`match_status=matched` 只表示找到可用候选，不代表正确。`predicted_row/column` 是候选网格位置，`true_x/y`、`predicted_x/y` 是原图坐标。

- `raw_error`：原图像素单位的欧氏距离，越低越好。
- `normalized_error`：`raw_error / hypot(原图宽, 原图高)`，越低越好；分母是图像对角线，不是标本长度或包围框。
- `quantization_error`：全部有效目标网格中心能达到的最小归一化误差，是纯几何下限，不是模型误差；粗网格可使严格阈值无法达到。
- `pck_0p01`、`pck_0p02`、`pck_0p05`：**逐查询整数标记**，误差不超过 1%／2%／5% 为 1，否则为 0。匹配失败仍以零计入几何分母。例如误差 `0.0246` 对应 `0,0,1`；对标记求平均才得到比例。

JSON 先逐图计算，再按方向对图像做宏平均；两个方向都可用时 `combined` 等权平均。因此 `0.64` 表示 64%；整个 CSV 按行求平均可能与正式宏平均不同。变换／层分别报告，不发布跨变换总分；no-overlap 不可用分支也不等于准确率为零。结合 eligibility、量化下限和大误差尾部解释 PCK，没有通用及格线。比较时固定图像、查询计划、特征契约与基线。同图几何对应不是跨标本解剖对应，也不能代替分类／检索评价。

报告还给出几何 eligibility 和叠加图状态。可选 `spatial_overlays/` 使用固定长度的 SHA-256 键名；图标题／报告标识原图。读取器按 size／mtime／inode 身份验证一次 payload，各数组摘要仍逐次检查；这一优化假定源目录只读，不用于抵御恶意并发重写。匹配复用每个方向的固定候选几何，不改变冻结协议。

### 其他空间契约

**空间产物（`--output-kind spatial`）。**

`--output-kind spatial` 完全不改动嵌入行为，而是写出独立产物，替代 `embeddings.csv`。同一个
`extract` 命令只依据请求本身解析出三种空间模式之一：

| 模式 | 必需输入 | 行为 |
| --- | --- | --- |
| 空间检查点 | `--checkpoint` + 图像（可选 CSV/COCO） | 单次前向读取所选完整块，映射几何与标注，写出诊断 |
| 空间 ONNX | 已导出的空间图 + 图像 | 只读图声明的层与契约；模型、层、归一化与尺寸由图固定 |
| 空间读取 | `--spatial-input` | 校验并重开已存样本；诊断或兼容的重评测写入独立运行目录 |

- **表示。** `--feature-layers` 指向真实完整块；输出是每个块的网格（`per-layer`），或至少两个块的单一 `concat`／`mean` 网格。融合产物为 schema 2，最终输出以 `concat`／`mean` 标识，真实来源仅作溯源；per-layer 产物仍为 schema 1。几何、支撑、阈值、查询计划与对应分母保持不变，因此诊断与评估按每个导出表示各跑一次。PCA／查询图使用最终网格；checkpoint attention 仍按真实源块记录（`attention_layers`），图与存储读取没有 attention。读取继承封存表示，拒绝任何显式聚合／顺序改动。分割只消费 legacy 等价的 per-layer 产物。
- **选择。** 提供 `--input-data` 时，严格按其行的 CSV 顺序选择图像。未提供时递归扫描根目录下
  所有受支持图像，因此根目录与嵌套图像都会被包含。COCO 源只挂接标注，绝不扩大或收窄集合。
  这是空间模式相对 legacy“CSV > COCO > 目录”选择器的专属偏离，嵌入抽取保持不变。
- **不推断分组。** 只有 CSV 显式提供的 `sample` 才会保留。由目录推断出的 `sample` 会从索引
  与报告中抑制，因此不会凭空造出标本分组。
- **存储。** 默认 `--spatial-layout per-image`；`--spatial-layout sharded` 写出于固定未压缩
  载荷预算内封口的 NPY 分片。布局绝不改变逻辑数组、顺序或任何诊断行。
- **支撑记录。** 每个存储视图在模型输入画布上携带 `pixel_geometric_coverage` /
  `pixel_sampling_valid`，在 patch 网格上携带 `geometric_coverage` / `patch_sampling_valid`。
  覆盖率是几何比例，有效性是保守重采样支撑。两者都不是前景或解剖掩码。
- **空间 ONNX。** 使用空间图时 `--onnx-path` 只读取图声明的输出与契约：层、特征归一化、L2
  与输入尺寸在导出时即已固定，因此显式冲突值会直接失败而不会被重新推导；`--model-name`、
  `--feature-branch`、`--dump-model-structure` 一律拒绝，因为图无法被改名、换权重或列层。几何、
  覆盖与诊断由同一套共享预处理产生，因此对同一批图像，图与检查点得到的逻辑产物一致。
- **读取是显式的。** 不做自动发现、续跑、修补或推断。读取运行永不修改源产物，数值诊断不需要
  模型，并在写出前拒绝抽取类覆盖选项（检查点、层、归一化、布局、尺寸、变换、COCO 源、模型名、
  学生权重）。
- **读取结果是报告，不是产物。** 读取结果目录只保存所选样本的诊断；它不是可复用的空间产物。
  如果 `--spatial-input` 判定它不完整，请把 `--spatial-input` 指向原始的已完成抽取目录
  （含 `spatial_manifest.json` 与 `spatial_index.jsonl` 的那个），该目录由报告的
  `source_product` 溯源信息指明。
- **成本（算术估算，非实测）。** 评测会为每张抽样图像存下一个参考视图加十一个变换视图：14x14 网格、
  C=192 时，100 张图像每层约 172 MiB；224x224 视图下，存储的像素支撑在跨层共享后约 287 MiB。
  分片只改变物理打包方式：每个分片未压缩载荷上限 256 MiB，绝不改变逻辑数组、顺序或任何诊断行。
- **L2 是表示选择。** `--feature-l2-normalize` 记录网格里装的是什么；余弦匹配在特征采样之后总会归一化，
  因此当前空间没有任何评分必须依赖单位范数导出，原始导出与单位化导出是两个不同的契约，不可互换。
- **限制。** 完全有效的 patch 排除了直接的填充污染，但 ViT 的全局注意力仍可能把无效 token 的
  影响传播进来。

- **评测（`--spatial-eval`）。** 启用评测时，被选中的图像（默认最多 100 张，按既有 `--seed`
  以 SHA-256 排序确定性抽取）会额外存下一个参考视图与十一个几何视图，并写出
  `spatial_evaluation_plan.json`、`spatial_matches.csv` 与 `spatial_evaluation.json`。查询取自
  保守有效的源 patch 中心，其映射点与目标插值支撑都必须有效；每个 pair、每个方向最多 64 个，
  用同一套带种子的排序选出，候选集是**全部**有效目标中心——不使用标签、掩码或真值位置做筛选。
  评分为余弦匹配，PCK 阈值为原图对角线的 0.01、0.02、0.05，先按图像聚合再按变换/层/方向做
  宏平均，并明确给出分母。失败匹配（特征无效、无可用候选）仍计入 PCK 分母，且不产生有限误差。
  读取模式复用已存计划：CSV 只能收窄、`--spatial-eval-sample-size` 被拒绝、显式 `--seed` 必须等于
  计划中的种子；产物若无配对视图会以 `missing_paired_views` 报错，而不是静默跳过请求。

可读取 OTU 检查点与旧脚本检查点（`ref/ibot20260115.py`）。嵌入头优先按 `config.embedding_head` 重建，缺失时按权重中的投影器形状推断。

`--input-data` 需要 `image` 列，并接受可选的 `label` 列。仅提供图像时仍会生成 UMAP，但不产出监督指标；attention-pool 查询训练仍然需要 `label`。

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

`cam` 与 `extract` 使用原生校验：在创建任何输出目录之前，对枚举取值之外的输入直接拒绝。

**共享数据路径（v2）。** 下列选项共同启用严格校验的数据路径，并与旧提取行为保持兼容。

提供 `--input-data` 或任一 `--coco-*` 选项即切换到共享的严格校验数据路径；一个都不
提供时（仅目录枚举），保持上面描述的旧行为（包括其 pandas CSV 解析方式）。

- **解析。** 共享路径只解析一次选择器，同一份记录供选择、attention-query 训练、评价
  与 provenance 使用。字面量 `NA`、`N/A`、`unknown`、`0` 与前导零标识符按字符串保留，
  只有空单元格才算缺失。
- **身份。** 内部键是相对 `--input-images-dir` 的规范化 POSIX 路径。CSV 选中的行
  沿用原始 `image` 文本作为输出 `id`；仅由 COCO 选中的行使用该键。COCO 的
  `file_name` 按显式相对根路径解析，不做 CSV 的 basename 回退。
- **标注。** COCO 文档按来源独立：`instances`、`keypoints`、`panoptic` 是固定角色，
  每个角色最多一个文件；同一个文件可同时用于实例与关键点角色。类别 ID 只在来源内
  有效，不会变成物种标签。摄入 box、polygon、RLE、keypoint 与 panoptic 只做读取
  与校验，不训练检测器、head 或任务预测。
- **panoptic 根目录。** 每个标注的 `file_name` 按原样拼接到 `--panoptic-masks-dir`。
  不自动加前缀、不自动剥前缀、不搜索备用目录：带前缀的名字需要把父目录作为根。
- **掩码依赖。** polygon 与 RLE 解码需要可选依赖：
  `pip install 'otuformer[annotations]'`。缺失时，需要它的来源会直接报错并给出安装
  指引，而不是跳过校验。panoptic 的 segment-ID PNG 解码与像素校验只依赖 Pillow 与
  NumPy，不需要该可选依赖。
- **校验范围。** 结构性问题（类型、ID、引用、数值负载、RLE 总长度）对整份来源检查；
  与真实图像相关的几何、解码与像素一致性只对选中图像检查；未选中的文件记为“未执行”，
  且格式正确但未被选中的图像不必在本地存在。
- **缺标注不等于生物学缺失。** 图像不在某来源中、图像存在但无标注、空掩码、关键点
  `v=0` 与 `v=1`、panoptic void 是彼此不同的状态；不生成负掩码，也不把未标注像素当作
  可信背景。自定义 `ignore`／`unknown` 字段原样保留但不作解释。

共享路径在 `--out-dir` 下新增三个产物：

| 文件 | 内容 |
|---|---|
| `embeddings.csv` | 与旧路径相同的 embedding 列 |
| `data_records.jsonl` | 每个输出向量一行，按 embedding 顺序，含 `schema_version`、`embedding_row`、`output_id`、`image_key`、尺寸、图像 SHA-256、元数据与 `(source_id, image_id)` 引用 |
| `data_validation.json` | 状态、范围、计数、方法与容差、完整 issue 与 polygon 栅格化诊断 |
| `run_provenance.json` | 运行状态、请求与实际设置、来源身份与哈希、选择与内容摘要、标签 schema、指标协议与产物清单 |

`artifacts` 列表记录本次运行产生的每个文件，含输出内相对路径、字节数与 SHA-256。其中
包括本次训练出的 pooling 检查点（`checkpoints/<backbone>.<policy>-<type>_pooling.pth`）：
它是"本次生成了哪份可复用权重"的唯一记录；若运行在发布前失败，回滚会删除它，而不是留下
未登记的文件。从磁盘复用的 pooling 检查点属于输入，出现在 `used_files` 中，且永远不会被删除。

本次训练出的 pooling 检查点用独占创建发布：绝不覆盖已存在的文件；占位之后任何一步失败，
都会删除本次创建的那个文件。该保证针对目录项，不针对可见性——另一个进程在本运行仍在写入
时读取该路径，可能看到不完整的文件。请只在产出方运行返回之后再读取该缓存。

输出目录通过安全检查后，运行先写入状态为 `running` 的 `run_provenance.json`，随后写
`completed`、`failed` 或 `interrupted`。校验失败只发布 `data_validation.json` 与失败
记录，不发布 embedding/映射对；硬中断可能留下 `running`，它永远不代表成功。不带新
选项的旧运行不会生成这些文件。
